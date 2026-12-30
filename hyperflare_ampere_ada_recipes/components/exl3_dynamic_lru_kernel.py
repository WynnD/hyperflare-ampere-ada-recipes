# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SMEM-indexed 1-CTA CuTe DSL Dynamic-LRU routing and eviction kernel.

Implements 1-CTA (128-thread) shared-memory-indexed Dynamic-LRU lookup,
hit-touch-first timestamp update, and parallel argmin eviction in CuTe DSL:
- Parallel Pass 1 touches all resident hits in O(1) per route.
- Zero-miss fast path skips eviction and writes back updated timestamps only.
- Miss path executes a parallel 128-thread argmin over ``slot_last_used`` with
  exact lowest-slot tie-breaking, matching ``_lru_route_and_evict_kernel``
  bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_INF64 = 9223372036854775807
_MAX_LRU_SMEM_BYTES = 49_152


@dataclass(frozen=True)
class DynamicLRUKernelCompileResult:
    """Compiled 1-CTA Dynamic-LRU route/evict kernel paired with static geometry."""

    compiled: object
    tk: int
    top_k: int
    num_experts: int
    capacity: int
    has_valid_tokens: bool


class DynamicLRURouteEvictKernel:
    """1-CTA (128-thread) SMEM-indexed Dynamic-LRU lookup, hit-touch-first, and eviction."""

    def __init__(
        self,
        *,
        tk: int,
        top_k: int,
        num_experts: int,
        capacity: int,
        has_valid_tokens: bool,
    ) -> None:
        if (
            tk <= 0
            or top_k <= 0
            or tk % top_k != 0
            or num_experts <= 0
            or not (1 <= capacity <= num_experts)
            or capacity < min(tk, num_experts)
        ):
            raise ValueError(
                f"invalid DynamicLRURouteEvictKernel geometry: tk={tk}, top_k={top_k}, "
                f"num_experts={num_experts}, capacity={capacity}"
            )
        def _a16(n: int) -> int:
            return (n + 15) & ~15

        smem_bytes = (
            _a16(4 * int(num_experts))
            + _a16(4 * int(capacity))
            + _a16(8 * int(capacity))
            + 2072
        )
        if smem_bytes > _MAX_LRU_SMEM_BYTES:
            raise ValueError(
                f"DynamicLRURouteEvictKernel static SMEM ({smem_bytes} B) exceeds "
                f"{_MAX_LRU_SMEM_BYTES} B for num_experts={num_experts}, capacity={capacity}"
            )
        self.tk = int(tk)
        self.top_k = int(top_k)
        self.num_experts = int(num_experts)
        self.capacity = int(capacity)
        self.has_valid_tokens = bool(has_valid_tokens)

    @cute.jit
    def __call__(
        self,
        topk_ids_ptr: cute.Pointer,
        num_valid_ptr: cute.Pointer,
        eid_to_slot_ptr: cute.Pointer,
        slot_to_eid_ptr: cute.Pointer,
        slot_last_used_ptr: cute.Pointer,
        lru_clock_ptr: cute.Pointer,
        stats_ptr: cute.Pointer,
        mapped_ids_ptr: cute.Pointer,
        miss_eids_ptr: cute.Pointer,
        miss_slots_ptr: cute.Pointer,
        miss_count_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk_ids_ptr,
            num_valid_ptr,
            eid_to_slot_ptr,
            slot_to_eid_ptr,
            slot_last_used_ptr,
            lru_clock_ptr,
            stats_ptr,
            mapped_ids_ptr,
            miss_eids_ptr,
            miss_slots_ptr,
            miss_count_ptr,
        ).launch(
            grid=(1, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids_ptr: cute.Pointer,
        num_valid_ptr: cute.Pointer,
        eid_to_slot_ptr: cute.Pointer,
        slot_to_eid_ptr: cute.Pointer,
        slot_last_used_ptr: cute.Pointer,
        lru_clock_ptr: cute.Pointer,
        stats_ptr: cute.Pointer,
        mapped_ids_ptr: cute.Pointer,
        miss_eids_ptr: cute.Pointer,
        miss_slots_ptr: cute.Pointer,
        miss_count_ptr: cute.Pointer,
    ):
        tid, _, _ = cute.arch.thread_idx()
        tid_i = Int32(tid)

        smem = cutlass.memory.SmemAllocator()
        smem_e2s = smem.allocate_tensor(
            Int32, cute.make_layout((self.num_experts,)), byte_alignment=16
        )
        smem_s2e = smem.allocate_tensor(
            Int32, cute.make_layout((self.capacity,)), byte_alignment=16
        )
        smem_ts = smem.allocate_tensor(
            Int64, cute.make_layout((self.capacity,)), byte_alignment=16
        )
        smem_min_ts = smem.allocate_tensor(
            Int64, cute.make_layout((128,)), byte_alignment=16
        )
        smem_min_slot = smem.allocate_tensor(
            Int32, cute.make_layout((128,)), byte_alignment=16
        )
        smem_valid_cnt = smem.allocate_tensor(
            Int32, cute.make_layout((128,)), byte_alignment=16
        )
        # ctrl: [0]=n_valid, [1]=any_miss, [2]=miss_n
        smem_ctrl = smem.allocate_tensor(
            Int32, cute.make_layout((4,)), byte_alignment=16
        )
        smem_clock = smem.allocate_tensor(
            Int64, cute.make_layout((1,)), byte_alignment=16
        )

        # 1. Coalesced load of LRU directory into SMEM.
        e_idx = tid_i
        while e_idx < Int32(self.num_experts):
            smem_e2s[e_idx] = eid_to_slot_ptr[Int64(e_idx)]
            e_idx = e_idx + Int32(128)

        s_idx = tid_i
        while s_idx < Int32(self.capacity):
            smem_s2e[s_idx] = slot_to_eid_ptr[Int64(s_idx)]
            smem_ts[s_idx] = slot_last_used_ptr[Int64(s_idx)]
            s_idx = s_idx + Int32(128)

        if tid_i == Int32(0):
            smem_clock[0] = lru_clock_ptr[Int64(0)] + Int64(1)
            if cutlass.const_expr(self.has_valid_tokens):
                smem_ctrl[0] = num_valid_ptr[Int64(0)]
            else:
                smem_ctrl[0] = Int32(self.tk // self.top_k)
            smem_ctrl[1] = Int32(0)
            smem_ctrl[2] = Int32(0)
        cute.arch.sync_threads()

        n_valid = smem_ctrl[0]
        clock = smem_clock[0]

        # 2. Parallel Pass 1: touch all resident hits first (anti-race invariant)
        #    and write mapped_ids for hits and invalid/masked entries.
        my_valid = Int32(0)
        r_idx = tid_i
        while r_idx < Int32(self.tk):
            row = r_idx // Int32(self.top_k)
            if row >= n_valid:
                mapped_ids_ptr[Int64(r_idx)] = Int32(-1)
            else:
                eid = topk_ids_ptr[Int64(r_idx)]
                if (eid < Int32(0)) | (eid >= Int32(self.num_experts)):
                    mapped_ids_ptr[Int64(r_idx)] = Int32(-1)
                else:
                    my_valid = my_valid + Int32(1)
                    slot = smem_e2s[eid]
                    if slot >= Int32(0):
                        smem_ts[slot] = clock
                        mapped_ids_ptr[Int64(r_idx)] = slot
                    else:
                        smem_ctrl[1] = Int32(1)
            r_idx = r_idx + Int32(128)

        smem_valid_cnt[tid_i] = my_valid
        cute.arch.sync_threads()

        for rs in cutlass.range_constexpr(7):
            step = 64 >> rs
            if tid_i < Int32(step):
                smem_valid_cnt[tid_i] = smem_valid_cnt[tid_i] + smem_valid_cnt[
                    tid_i + Int32(step)
                ]
            cute.arch.sync_threads()

        total_valid = Int64(smem_valid_cnt[0])
        any_miss = smem_ctrl[1]

        # 3a. Fast path (0 misses): write back timestamps and stats only.
        if any_miss == Int32(0):
            s_wr = tid_i
            while s_wr < Int32(self.capacity):
                slot_last_used_ptr[Int64(s_wr)] = smem_ts[s_wr]
                s_wr = s_wr + Int32(128)
            if tid_i == Int32(0):
                lru_clock_ptr[Int64(0)] = clock
                miss_count_ptr[Int64(0)] = Int32(0)
                stats_ptr[Int64(0)] = stats_ptr[Int64(0)] + total_valid
        else:
            # 3b. Miss path: process routes in exact index order with parallel 128-thread argmin.
            i = Int32(0)
            while i < Int32(self.tk):
                row = i // Int32(self.top_k)
                if row < n_valid:
                    eid = topk_ids_ptr[Int64(i)]
                    if (eid >= Int32(0)) & (eid < Int32(self.num_experts)):
                        slot = smem_e2s[eid]
                        if slot < Int32(0):
                            best_ts = Int64(_INF64)
                            best_slot = Int32(self.capacity)
                            sc = tid_i
                            while sc < Int32(self.capacity):
                                cand_ts = smem_ts[sc]
                                if (cand_ts < best_ts) | (
                                    (cand_ts == best_ts) & (sc < best_slot)
                                ):
                                    best_ts = cand_ts
                                    best_slot = sc
                                sc = sc + Int32(128)
                            smem_min_ts[tid_i] = best_ts
                            smem_min_slot[tid_i] = best_slot
                            cute.arch.sync_threads()

                            for rs in cutlass.range_constexpr(7):
                                step = 64 >> rs
                                if tid_i < Int32(step):
                                    ots = smem_min_ts[tid_i + Int32(step)]
                                    osl = smem_min_slot[tid_i + Int32(step)]
                                    cts = smem_min_ts[tid_i]
                                    csl = smem_min_slot[tid_i]
                                    if (ots < cts) | ((ots == cts) & (osl < csl)):
                                        smem_min_ts[tid_i] = ots
                                        smem_min_slot[tid_i] = osl
                                cute.arch.sync_threads()

                            if tid_i == Int32(0):
                                victim = smem_min_slot[0]
                                old_eid = smem_s2e[victim]
                                if (old_eid >= Int32(0)) & (
                                    old_eid < Int32(self.num_experts)
                                ):
                                    smem_e2s[old_eid] = Int32(-1)
                                smem_e2s[eid] = victim
                                smem_s2e[victim] = eid
                                smem_ts[victim] = clock
                                miss_n = smem_ctrl[2]
                                miss_eids_ptr[Int64(miss_n)] = eid
                                miss_slots_ptr[Int64(miss_n)] = victim
                                mapped_ids_ptr[Int64(i)] = victim
                                smem_ctrl[2] = miss_n + Int32(1)
                            cute.arch.sync_threads()
                        else:
                            if tid_i == Int32(0):
                                mapped_ids_ptr[Int64(i)] = slot
                i = i + Int32(1)

            cute.arch.sync_threads()
            e_wr = tid_i
            while e_wr < Int32(self.num_experts):
                eid_to_slot_ptr[Int64(e_wr)] = smem_e2s[e_wr]
                e_wr = e_wr + Int32(128)
            s_wr = tid_i
            while s_wr < Int32(self.capacity):
                slot_to_eid_ptr[Int64(s_wr)] = smem_s2e[s_wr]
                slot_last_used_ptr[Int64(s_wr)] = smem_ts[s_wr]
                s_wr = s_wr + Int32(128)
            if tid_i == Int32(0):
                miss_n_final = smem_ctrl[2]
                lru_clock_ptr[Int64(0)] = clock
                miss_count_ptr[Int64(0)] = miss_n_final
                stats_ptr[Int64(0)] = stats_ptr[Int64(0)] + total_valid
                stats_ptr[Int64(1)] = stats_ptr[Int64(1)] + Int64(miss_n_final)


@program_cache(scope="process")
def compile_dynamic_lru_route_evict(
    *,
    tk: int,
    top_k: int,
    num_experts: int,
    capacity: int,
    has_valid_tokens: bool,
    device_index: int,
) -> DynamicLRUKernelCompileResult:
    """Compile and cache ``DynamicLRURouteEvictKernel`` for one decode geometry."""
    entry = DynamicLRURouteEvictKernel(
        tk=tk,
        top_k=top_k,
        num_experts=num_experts,
        capacity=capacity,
        has_valid_tokens=has_valid_tokens,
    )
    cache_key = (
        "dynamic_lru_route_evict",
        int(tk),
        int(top_k),
        int(num_experts),
        int(capacity),
        bool(has_valid_tokens),
        int(device_index),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    p_i32 = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_i64 = make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8)
    with torch.cuda.device(int(device_index)):
        compiled = compile_cute(
            entry,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i64,
            p_i64,
            p_i64,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.dynamic_lru_route_evict",
                1,
                (int(tk), int(top_k), int(num_experts), int(capacity), bool(has_valid_tokens)),
            ),
        )
    result = DynamicLRUKernelCompileResult(
        compiled=compiled,
        tk=int(tk),
        top_k=int(top_k),
        num_experts=int(num_experts),
        capacity=int(capacity),
        has_valid_tokens=bool(has_valid_tokens),
    )
    return attach_programs(result, (compiled,))


def run_dynamic_lru_route_evict(
    *,
    topk_ids: torch.Tensor,
    num_valid_tokens: torch.Tensor,
    eid_to_slot: torch.Tensor,
    slot_to_eid: torch.Tensor,
    slot_last_used: torch.Tensor,
    lru_clock: torch.Tensor,
    stats: torch.Tensor,
    mapped_ids: torch.Tensor,
    miss_eids: torch.Tensor,
    miss_slots: torch.Tensor,
    miss_count: torch.Tensor,
    compiled: DynamicLRUKernelCompileResult,
    stream: cuda.CUstream | None = None,
) -> None:
    """Launch ``DynamicLRURouteEvictKernel`` on the active CUDA stream."""
    if not topk_ids.is_cuda:
        raise ValueError(f"run_dynamic_lru_route_evict requires CUDA tensors, got {topk_ids.device}")
    dev = topk_ids.device
    all_tensors = (
        num_valid_tokens,
        eid_to_slot,
        slot_to_eid,
        slot_last_used,
        lru_clock,
        stats,
        mapped_ids,
        miss_eids,
        miss_slots,
        miss_count,
    )
    if any(t.device != dev for t in all_tensors):
        raise ValueError("run_dynamic_lru_route_evict requires all tensors on the same CUDA device")
    if (
        topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
        or topk_ids.numel() < compiled.tk
        or int(topk_ids.data_ptr()) % 4 != 0
    ):
        raise ValueError(
            f"run_dynamic_lru_route_evict requires 4B-aligned contiguous int32 topk_ids with >= {compiled.tk} elems"
        )
    max_misses = min(compiled.tk, compiled.capacity)
    for name, tensor, dtype, min_elems, align_bytes in (
        ("num_valid_tokens", num_valid_tokens, torch.int32, 1, 4),
        ("eid_to_slot", eid_to_slot, torch.int32, compiled.num_experts, 4),
        ("slot_to_eid", slot_to_eid, torch.int32, compiled.capacity, 4),
        ("slot_last_used", slot_last_used, torch.int64, compiled.capacity, 8),
        ("lru_clock", lru_clock, torch.int64, 1, 8),
        ("stats", stats, torch.int64, 2, 8),
        ("mapped_ids", mapped_ids, torch.int32, compiled.tk, 4),
        ("miss_eids", miss_eids, torch.int32, max_misses, 4),
        ("miss_slots", miss_slots, torch.int32, max_misses, 4),
        ("miss_count", miss_count, torch.int32, 1, 4),
    ):
        if (
            tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.numel() < min_elems
            or int(tensor.data_ptr()) % align_bytes != 0
        ):
            raise ValueError(
                f"run_dynamic_lru_route_evict: {name} must be {align_bytes}B-aligned contiguous {dtype} "
                f"with >= {min_elems} elems, got {tensor.dtype} shape={tuple(tensor.shape)}"
            )
    with torch.cuda.device(dev):
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            compiled.compiled,
            (
                make_ptr(Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, num_valid_tokens.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, eid_to_slot.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, slot_to_eid.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int64, slot_last_used.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
                make_ptr(Int64, lru_clock.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
                make_ptr(Int64, stats.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
                make_ptr(Int32, mapped_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, miss_eids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, miss_slots.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, miss_count.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                cu_stream,
            ),
        )


__all__ = [
    "DynamicLRUKernelCompileResult",
    "DynamicLRURouteEvictKernel",
    "compile_dynamic_lru_route_evict",
    "run_dynamic_lru_route_evict",
]
