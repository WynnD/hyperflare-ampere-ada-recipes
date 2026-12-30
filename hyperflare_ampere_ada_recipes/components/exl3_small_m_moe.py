# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-kernel Ampere/Ada small-M (T <= 16) fused EXL3 MUL1 MoE pipeline.

Executes routed clamped-ReLU^2 and SwiGLU EXL3 MoE without route packing or
M=16 padding using two fused kernels:

1. ``EXL3MoESmallMW1BridgeKernel`` / ``EXL3MoESmallMSwiGLUW13BridgeKernel``:
   - Grid: ``(T * top_k, I // 128, 1)``.
   - Parallel upfront ``had_pre`` computing ``hidden[tok] * w1_suh[e] -> H128``
     into ``smem_x`` with vectorized 64-bit loads and a single ``sync_threads()``.
   - Two-stage 16-byte coalesced ``cp.async.cg.shared.global`` over 8 N-tiles (128 cols).
   - Native ``m16n8k16`` FP16 Tensor Core accumulation.
   - Fused post-W1 ``H128 * w1_svh[e] -> clamped_relu2(scale) (BF16 rounded) -> * w2_suh[e] -> pre-W2 H128``
     written directly to ``w2_in[flat_row, :]`` (FP16).

2. ``EXL3MoESmallMW2ReduceKernel``:
   - Grid: ``(T * top_k, H // 128, split_k)`` reading pre-rotated ``w2_in[flat_row, :]``.
   - Two-stage 16-byte coalesced ``cp.async`` over 8 N-tiles (128 cols) with split-K parallelism.
   - Because H128 is linear, each ``(route, sk)`` CTA fuses post-W2
     ``H128 * w2_svh[e] * topk_weights[flat_row]`` and writes an FP32 partial into L2.
   - Deterministic ``atom.acq_rel.gpu.global.add`` last-CTA reduction across
     ``top_k * split_k`` sums all partials in L2, auto-resets the counter to 0,
     and writes final BF16/FP16 ``output``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.atomics import (
    atom_add_acq_rel_gpu_u32,
    ld_shared_f32,
    ld_shared_u32,
    st_shared_f32,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    ld_global_nc_u32,
    ld_global_v4_f32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_f32,
)
from b12x._lib.intrinsics.mma import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2, pack_f32x2_to_half2
from b12x._lib.intrinsics.trellis import (
    packed_dequant_mul1_stream_to_half2x4,
    trellis_align_stream_u32x2,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.trellis_ring import (
    trellis256_half_lane_geom_bits,
    trellis256_half_lane_geom_pair,
)

from .exl3_small_m_gemv import (
    _SM8X_MAX_SHARED_BYTES,
    _TRELLIS_PAYLOAD_DTYPES,
    _funnel256,
    _is_half_bit_mul1,
    _mul1_half_bits,
    _normalize_mul1_bits,
    _packed_dequant_mul1_to_half2x4,
    _trellis256_lane_geom_bits,
)
from .hadamard import (
    _clamped_relu2_bf16,
    _load4_f32,
    _silu_mul_bf16,
    _validate_cuda_tensor,
    _wht128_warp,
)

_NUM_STAGES = 2
_MOE_SMALL_M_COUNTERS_CONSTANT = "ampere_ada.moe.exl3_small_m_counters"


@dataclass(frozen=True)
class MoESmallMW1CompileResult:
    """Compiled small-M MoE W1+bridge kernel paired with its launch-contract metadata."""

    compiled: object
    size_k: int
    size_n: int
    top_k: int
    bits: int | float
    in_dtype_name: str
    warps_k: int

    @property
    def expert_trellis_bytes(self) -> int:
        half_bits = _mul1_half_bits(self.bits)
        return (self.size_k // 16) * (self.size_n // 16) * (4 * half_bits) * 4


@dataclass(frozen=True)
class MoESmallMSwiGLUW13CompileResult:
    """Compiled small-M SwiGLU MoE W13+bridge kernel paired with its launch-contract metadata."""

    compiled: object
    size_k: int
    size_n: int
    top_k: int
    gate_bits: int | float
    up_bits: int | float
    in_dtype_name: str
    warps_k: int
    split_k: int

    @property
    def gate_expert_trellis_bytes(self) -> int:
        half_bits = _mul1_half_bits(self.gate_bits)
        return (self.size_k // 16) * (self.size_n // 16) * (4 * half_bits) * 4

    @property
    def up_expert_trellis_bytes(self) -> int:
        half_bits = _mul1_half_bits(self.up_bits)
        return (self.size_k // 16) * (self.size_n // 16) * (4 * half_bits) * 4

    def required_partials_elements(self, num_flat_rows: int) -> int:
        if self.split_k <= 1:
            return 128
        return int(num_flat_rows) * self.split_k * 2 * self.size_n


@dataclass(frozen=True)
class MoESmallMW2CompileResult:
    """Compiled small-M MoE W2+reduce kernel paired with its launch-contract metadata."""

    compiled: object
    size_k: int
    size_n: int
    top_k: int
    bits: int | float
    out_dtype_name: str
    warps_k: int
    split_k: int
    use_active_counts: bool = False

    @property
    def expert_trellis_bytes(self) -> int:
        half_bits = _mul1_half_bits(self.bits)
        return (self.size_k // 16) * (self.size_n // 16) * (4 * half_bits) * 4


def get_moe_small_m_counters(
    device: torch.device,
    scratch: torch.Tensor | None = None,
    min_slots: int = 1024,
) -> torch.Tensor:
    """Return a zero-initialized uint32 counter buffer via ``b12x._lib.device_constants``.

    Counters are auto-reset by the last arriving CTA and keyed by ``(device, bucket)``
    for sequential single-stream launches. Pass a dedicated zero-initialized
    ``counters`` tensor directly to :func:`run_moe_small_m` for concurrent
    multi-stream launches.
    """
    del scratch
    from b12x._lib.device_constants import get_device_constant

    needed = max(1024, int(min_slots))
    bucket = 1 << (needed - 1).bit_length()
    return get_device_constant(
        _MOE_SMALL_M_COUNTERS_CONSTANT,
        device,
        lambda dev, alloc: alloc((bucket,), dtype=torch.uint32, device=dev).zero_(),
        key=(bucket,),
    )


def choose_moe_small_m_schedule(
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    sms: int,
) -> tuple[int, int, int]:
    """Return ``(w1_warps_k, w2_warps_k, w2_split_k)`` scaled to CTA occupancy and SMs."""
    if int(tokens) <= 0 or int(top_k) <= 0:
        raise ValueError(
            f"tokens and top_k must be positive, got tokens={tokens}, top_k={top_k}"
        )
    if (
        int(hidden_size) <= 0
        or int(intermediate_size) <= 0
        or int(hidden_size) % 128 != 0
        or int(intermediate_size) % 128 != 0
    ):
        raise ValueError(
            f"hidden_size and intermediate_size must be positive multiples of 128, "
            f"got hidden_size={hidden_size}, intermediate_size={intermediate_size}"
        )
    k_tiles = int(intermediate_size) // 16
    base_ctas = int(tokens) * int(top_k) * (int(hidden_size) // 128)
    sm_count = max(1, int(sms))
    w1_warps_k = 4
    w2_warps_k = 4
    if base_ctas <= 7 * sm_count and k_tiles % 4 == 0 and (k_tiles // 4) >= 16:
        w2_split_k = 4
    elif base_ctas <= 16 * sm_count and k_tiles % 2 == 0 and (k_tiles // 2) >= 16:
        w2_split_k = 2
    else:
        w2_split_k = 1
    return w1_warps_k, w2_warps_k, w2_split_k


def choose_moe_small_m_swiglu_schedule(
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    sms: int,
) -> tuple[int, int, int, int]:
    """Return ``(w13_warps_k, w13_split_k, w2_warps_k, w2_split_k)`` for SwiGLU small-M MoE."""
    w1_warps_k, w2_warps_k, w2_split_k = choose_moe_small_m_schedule(
        tokens, hidden_size, intermediate_size, top_k, sms
    )
    del w1_warps_k
    k128_chunks = int(hidden_size) // 128
    n_blocks = int(intermediate_size) // 128
    base_w13_ctas = int(tokens) * int(top_k) * n_blocks
    sm_count = max(1, int(sms))
    w13_warps_k = 4
    if base_w13_ctas <= 8 * sm_count and k128_chunks >= 8:
        w13_split_k = 4
    elif base_w13_ctas <= 16 * sm_count and k128_chunks >= 4:
        w13_split_k = 2
    else:
        w13_split_k = 1
    return w13_warps_k, w13_split_k, w2_warps_k, w2_split_k


def moe_small_m_swiglu_w13_shared_memory_bytes(
    *,
    size_k: int,
    gate_bits: int | float,
    up_bits: int | float,
    warps_k: int = 4,
    split_k: int = 1,
) -> int:
    """Return total CTA shared memory bytes required by ``EXL3MoESmallMSwiGLUW13BridgeKernel``."""
    gate_half = _mul1_half_bits(gate_bits)
    up_half = _mul1_half_bits(up_bits)
    block8_u32 = 8 * 4 * max(gate_half, up_half)
    w_pool_u32 = int(warps_k) * _NUM_STAGES * block8_u32
    red_pool_u32 = int(warps_k) * 128
    union_pool_u32 = max(w_pool_u32, red_pool_u32)
    k128_chunks = int(size_k) // 128
    max_c_per_split = (k128_chunks + int(split_k) - 1) // int(split_k)
    smem_x_u32 = max_c_per_split * 64
    extra_u32 = 128 if int(split_k) == 1 else 4
    return (union_pool_u32 + smem_x_u32 + extra_u32) * 4


def moe_small_m_swiglu_w13_partials_elements(
    *,
    num_flat_rows: int,
    intermediate_size: int,
    split_k: int,
) -> int:
    """Number of float32 elements required in ``w13_partials`` for split-K SwiGLU W13."""
    if int(split_k) <= 1:
        return 128
    return int(num_flat_rows) * int(split_k) * 2 * int(intermediate_size)


def moe_small_m_w1_shared_memory_bytes(
    *,
    size_k: int,
    bits: int | float,
    warps_k: int = 4,
) -> int:
    """Return total CTA shared memory bytes required by ``EXL3MoESmallMW1BridgeKernel``."""
    half_bits = _mul1_half_bits(bits)
    block8_u32 = 8 * 4 * half_bits
    w_pool_u32 = int(warps_k) * _NUM_STAGES * block8_u32
    red_pool_u32 = int(warps_k) * 128
    union_pool_u32 = max(w_pool_u32, red_pool_u32)
    smem_x_u32 = int(size_k) // 2
    return (union_pool_u32 + smem_x_u32) * 4


def moe_small_m_w2_shared_memory_bytes(
    *,
    bits: int | float,
    warps_k: int = 4,
) -> int:
    """Return total CTA shared memory bytes required by ``EXL3MoESmallMW2ReduceKernel``."""
    half_bits = _mul1_half_bits(bits)
    block8_u32 = 8 * 4 * half_bits
    w_pool_u32 = int(warps_k) * _NUM_STAGES * block8_u32
    red_pool_u32 = int(warps_k) * 128
    union_pool_u32 = max(w_pool_u32, red_pool_u32)
    return (union_pool_u32 + 4) * 4


class EXL3MoESmallMW1BridgeKernel:
    """Fused pre-W1 H128 + W1 EXL3 MUL1 GEMV + post-W1 H128 * w1_svh -> clamped_relu2 -> * w2_suh -> pre-W2 H128."""

    def __init__(
        self,
        *,
        size_k: int,
        size_n: int,
        top_k: int,
        bits: int | float,
        in_is_bf16: bool = True,
        warps_k: int = 4,
    ):
        if size_k <= 0 or size_n <= 0 or size_k % 128 != 0 or size_n % 128 != 0:
            raise ValueError(
                f"K and N must be positive multiples of 128, got K={size_k}, N={size_n}"
            )
        if warps_k not in (2, 4, 8):
            raise ValueError(f"warps_k must be 2, 4, or 8, got {warps_k}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.top_k = int(top_k)
        self.bits = _normalize_mul1_bits(bits)
        self.half_bits = _mul1_half_bits(self.bits)
        self.is_half_bit = _is_half_bit_mul1(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.block8_u32 = 8 * self.tile_u32
        self.block8_v4 = self.block8_u32 // 4
        self.in_is_bf16 = bool(in_is_bf16)
        self.warps_k = int(warps_k)
        self.k128_chunks = self.size_k // 128
        self.k_tiles = self.size_k // 16
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // 128
        self.w_pool_u32 = self.warps_k * _NUM_STAGES * self.block8_u32
        self.red_pool_u32 = self.warps_k * 128
        self.union_pool_u32 = max(self.w_pool_u32, self.red_pool_u32)
        self.smem_x_u32 = self.size_k // 2  # entire rotated FP16 vector [K]
        self.shared_memory_bytes = (self.union_pool_u32 + self.smem_x_u32) * 4
        if self.shared_memory_bytes > _SM8X_MAX_SHARED_BYTES:
            raise ValueError(
                f"EXL3MoESmallMW1BridgeKernel shared memory {self.shared_memory_bytes} "
                f"exceeds {_SM8X_MAX_SHARED_BYTES} bytes (K={self.size_k}, bits={self.bits}, warps_k={self.warps_k})"
            )

    @cute.jit
    def __call__(
        self,
        hidden_ptr: Int64,  # [T, K] bf16 or fp16
        w1_suh_ptr: Int64,  # [E, K] fp16
        w1_trellis_ptr: Int64,  # [E, K//16, N//16, tile_u32] uint32
        w1_svh_ptr: Int64,  # [E, N] fp16
        w2_suh_ptr: Int64,  # [E, N] fp16
        topk_ids: cute.Pointer,  # [T * top_k] int32
        out_ptr: Int64,  # [T * top_k, N] fp16 (w2_in)
        num_flat_rows: Int32,
        num_experts: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hidden_ptr,
            w1_suh_ptr,
            w1_trellis_ptr,
            w1_svh_ptr,
            w2_suh_ptr,
            topk_ids,
            out_ptr,
            num_experts,
            clamp_scale,
            inv_clamp_scale,
        ).launch(
            grid=(num_flat_rows, self.n_blocks, 1),
            block=(self.warps_k * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_cp_async_8tiles(
        self,
        smem_stage_u32: Int32,
        gmem_row_base: Int64,
        lane: Int32,
    ):
        iters = (self.block8_v4 + 31) // 32
        for i in cutlass.range_constexpr(iters):
            v_idx = Int32(i * 32) + lane
            if cutlass.const_expr((i + 1) * 32 <= self.block8_v4):
                off = v_idx * Int32(16)
                cp_async4_shared_global(
                    smem_stage_u32 + off, gmem_row_base + Int64(off)
                )
            else:
                if v_idx < Int32(self.block8_v4):
                    off = v_idx * Int32(16)
                    cp_async4_shared_global(
                        smem_stage_u32 + off, gmem_row_base + Int64(off)
                    )

    @cute.kernel
    def kernel(
        self,
        hidden_ptr: Int64,
        w1_suh_ptr: Int64,
        w1_trellis_ptr: Int64,
        w1_svh_ptr: Int64,
        w2_suh_ptr: Int64,
        topk_ids: cute.Pointer,
        out_ptr: Int64,
        num_experts: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
    ):
        flat_row, n_block, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        n_block = Int32(n_block)
        flat_row = Int32(flat_row)
        tid = Int32(tid)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        expert = Int32(topk_ids[flat_row])
        col_base = n_block * Int32(128) + lane * Int32(4)
        out_addr = out_ptr + (
            Int64(flat_row) * Int64(self.size_n) + Int64(col_base)
        ) * Int64(2)

        if expert < Int32(0) or expert >= num_experts:
            if warp == Int32(0):
                st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
        else:
            tok = flat_row // Int32(self.top_k)

            smem = cutlass.memory.SmemAllocator()
            smem_union = smem.allocate_tensor(
                Uint32, cute.make_layout((self.union_pool_u32,)), byte_alignment=16
            )
            smem_x = smem.allocate_tensor(
                Uint32, cute.make_layout((self.smem_x_u32,)), byte_alignment=16
            )
            smem_union_base = shared_ptr_to_u32(smem_union.iterator)
            smem_x_base = shared_ptr_to_u32(smem_x.iterator)
            stage_w_stride_bytes = Int32(self.block8_u32 * 4)
            warp_w_stride_bytes = Int32(_NUM_STAGES * self.block8_u32 * 4)
            my_w_base = smem_union_base + warp * warp_w_stride_bytes

            k_tile_stride_bytes = Int64(self.n_tiles) * Int64(self.tile_u32) * Int64(4)
            expert_stride_bytes = Int64(self.k_tiles) * k_tile_stride_bytes
            exp_trellis_base = (
                w1_trellis_ptr
                + Int64(expert) * expert_stride_bytes
                + Int64(n_block * Int32(8)) * Int64(self.tile_u32) * Int64(4)
            )

            # Issue first weight cp.async stage before upfront had_pre to overlap DRAM latency with H128.
            kt0 = warp
            if kt0 < Int32(self.k_tiles):
                self._issue_cp_async_8tiles(
                    my_w_base,
                    exp_trellis_base + Int64(kt0) * k_tile_stride_bytes,
                    lane,
                )
            cute.arch.cp_async_commit_group()

            # Parallel upfront had_pre across all warps_k warps into smem_x[size_k].
            hidden_row_addr = hidden_ptr + Int64(tok) * Int64(self.size_k) * Int64(2)
            suh_row_addr = w1_suh_ptr + Int64(expert) * Int64(self.size_k) * Int64(2)
            c = warp
            while c < Int32(self.k128_chunks):
                k_col = c * Int32(128) + lane * Int32(4)
                x0, x1, x2, x3 = _load4_f32(
                    hidden_row_addr + Int64(k_col) * Int64(2), self.in_is_bf16
                )
                s0, s1, s2_h, s3 = _load4_f32(
                    suh_row_addr + Int64(k_col) * Int64(2), False
                )
                h0, h1, h2, h3 = _wht128_warp(
                    x0 * s0, x1 * s1, x2 * s2_h, x3 * s3, lane
                )
                sx = smem_x_base + k_col * Int32(2)
                st_shared_u32(sx, pack_f32x2_to_half2(h0, h1))
                st_shared_u32(sx + Int32(4), pack_f32x2_to_half2(h2, h3))
                c = c + Int32(self.warps_k)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.is_half_bit and self.half_bits in (3, 5)):
                ia, ib, s2 = trellis256_half_lane_geom_pair(lane, self.half_bits)
                early_shift = s2 + Int32(2 * self.half_bits)
            elif cutlass.const_expr(self.is_half_bit):
                ib0, ib1, sb = trellis256_half_lane_geom_bits(lane, 0, self.half_bits)
                ia0, ia1, sa = trellis256_half_lane_geom_bits(lane, 4, self.half_bits)
            elif cutlass.const_expr(self.bits <= 4):
                ia, ib, s2, _ = _trellis256_lane_geom_bits(lane, 0, 8, int(self.bits))
            elif cutlass.const_expr(self.bits == 5):
                ib0, ib1, sb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
                ia0, ia1, sa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
            else:
                i0, i2, s2, delta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
                i1 = i0 + Int32(1)
                i1 = i1 - Int32(self.tile_u32) * (i1 >= Int32(self.tile_u32)).to(Int32)

            acc = cute.make_rmem_tensor((8, 4), Float32)
            for jj in cutlass.range_constexpr(8):
                acc[jj, 0] = Float32(0.0)
                acc[jj, 1] = Float32(0.0)
                acc[jj, 2] = Float32(0.0)
                acc[jj, 3] = Float32(0.0)

            x_valid = gid == Int32(0)
            x_t4_off = t4 * Int32(4)

            # Barrier-free 2-stage pipelined K-loop
            stage = Int32(0)
            kt = warp
            while kt < Int32(self.k_tiles):
                next_stage = stage ^ Int32(1)
                kt_next = kt + Int32(self.warps_k)
                if kt_next < Int32(self.k_tiles):
                    self._issue_cp_async_8tiles(
                        my_w_base + next_stage * stage_w_stride_bytes,
                        exp_trellis_base + Int64(kt_next) * k_tile_stride_bytes,
                        lane,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

                a0 = Uint32(0)
                a1 = Uint32(0)
                if x_valid:
                    xs = smem_x_base + kt * Int32(32) + x_t4_off
                    a0 = ld_shared_u32(xs)
                    a1 = ld_shared_u32(xs + Int32(16))

                cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                for jj in cutlass.range_constexpr(8):
                    t_s_base = cur_smem_w + Int32(jj * self.tile_u32 * 4)
                    if cutlass.const_expr(
                        self.is_half_bit and self.half_bits in (3, 5)
                    ):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, early_shift)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.is_half_bit):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits <= 4):
                        va = ld_shared_u32(t_s_base + ia * Int32(4))
                        vb = ld_shared_u32(t_s_base + ib * Int32(4))
                        wa = _funnel256(va, vb, s2)
                        wb = _funnel256(va, vb, s2 + Int32(4 * int(self.bits)))
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                            wa, wb, self.bits
                        )
                    elif cutlass.const_expr(self.bits == 5):
                        vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, sb)
                        wa = _funnel256(va0, va1, sa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, 5)
                    else:
                        z0 = ld_shared_u32(t_s_base + i0 * Int32(4))
                        z1 = ld_shared_u32(t_s_base + i1 * Int32(4))
                        z2 = ld_shared_u32(t_s_base + i2 * Int32(4))
                        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
                        o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(
                            wa, wb, 6
                        )

                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj, 0],
                        acc[jj, 1],
                        acc[jj, 2],
                        acc[jj, 3],
                        o0,
                        o2,
                        o1,
                        o3,
                        a0,
                        a1,
                    )
                    acc[jj, 0] = d0
                    acc[jj, 1] = d1
                    acc[jj, 2] = d2
                    acc[jj, 3] = d3

                stage = next_stage
                kt = kt_next

            cute.arch.sync_threads()

            if t4 == Int32(0):
                red_my_base = smem_union_base + warp * Int32(128 * 4)
                for jj in cutlass.range_constexpr(8):
                    st_shared_f32(
                        red_my_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0]
                    )
                    st_shared_f32(
                        red_my_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 2]
                    )
            cute.arch.sync_threads()

            if warp == Int32(0):
                c0 = lane * Int32(4)
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps_k):
                    rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                    v0 = v0 + ld_shared_f32(rbase + Int32(0))
                    v1 = v1 + ld_shared_f32(rbase + Int32(4))
                    v2 = v2 + ld_shared_f32(rbase + Int32(8))
                    v3 = v3 + ld_shared_f32(rbase + Int32(12))

                b0, b1, b2, b3 = _wht128_warp(v0, v1, v2, v3, lane)
                s_off = (Int64(expert) * Int64(self.size_n) + Int64(col_base)) * Int64(
                    2
                )
                sv0, sv1, sv2, sv3 = _load4_f32(w1_svh_ptr + s_off, False)
                su0, su1, su2, su3 = _load4_f32(w2_suh_ptr + s_off, False)

                x0 = b0 * sv0
                x1 = b1 * sv1
                x2 = b2 * sv2
                x3 = b3 * sv3
                r0 = _clamped_relu2_bf16(x0, clamp_scale, inv_clamp_scale)
                r1 = _clamped_relu2_bf16(x1, clamp_scale, inv_clamp_scale)
                r2 = _clamped_relu2_bf16(x2, clamp_scale, inv_clamp_scale)
                r3 = _clamped_relu2_bf16(x3, clamp_scale, inv_clamp_scale)

                u0 = r0 * su0
                u1 = r1 * su1
                u2 = r2 * su2
                u3 = r3 * su3

                e0, e1, e2, e3 = _wht128_warp(u0, u1, u2, u3, lane)
                st_global_v2_u32(
                    out_addr, pack_f32x2_to_half2(e0, e1), pack_f32x2_to_half2(e2, e3)
                )


class EXL3MoESmallMSwiGLUW13BridgeKernel:
    """Fused pre-W13 H128 + gate/up EXL3 MUL1 GEMV (with optional split-K) + SiLU(gate)*up -> pre-W2 H128.

    Reuses a single 32-register FP32 accumulator tile across the ``gate`` and ``up`` passes
    to cut register pressure vs dual-accumulator designs, and supports cross-CTA ``split_k``
    with deterministic L2 reduction and auto-resetting counters for CUDA graph replay.
    """

    def __init__(
        self,
        *,
        size_k: int,
        size_n: int,
        top_k: int,
        gate_bits: int | float,
        up_bits: int | float,
        in_is_bf16: bool = True,
        warps_k: int = 4,
        split_k: int = 1,
    ):
        if size_k <= 0 or size_n <= 0 or size_k % 128 != 0 or size_n % 128 != 0:
            raise ValueError(
                f"K and N must be positive multiples of 128, got K={size_k}, N={size_n}"
            )
        if warps_k not in (2, 4, 8):
            raise ValueError(f"warps_k must be 2, 4, or 8, got {warps_k}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if split_k < 1 or split_k > (size_k // 128):
            raise ValueError(
                f"split_k must be in 1..{size_k // 128}, got split_k={split_k}"
            )
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.top_k = int(top_k)
        self.gate_bits = _normalize_mul1_bits(gate_bits)
        self.up_bits = _normalize_mul1_bits(up_bits)
        self.gate_half_bits = _mul1_half_bits(self.gate_bits)
        self.up_half_bits = _mul1_half_bits(self.up_bits)
        self.gate_is_half_bit = _is_half_bit_mul1(self.gate_bits)
        self.up_is_half_bit = _is_half_bit_mul1(self.up_bits)
        self.gate_tile_u32 = 4 * self.gate_half_bits
        self.up_tile_u32 = 4 * self.up_half_bits
        self.gate_block8_u32 = 8 * self.gate_tile_u32
        self.up_block8_u32 = 8 * self.up_tile_u32
        self.gate_block8_v4 = self.gate_block8_u32 // 4
        self.up_block8_v4 = self.up_block8_u32 // 4
        self.block8_u32 = max(self.gate_block8_u32, self.up_block8_u32)
        self.in_is_bf16 = bool(in_is_bf16)
        self.warps_k = int(warps_k)
        self.split_k = int(split_k)
        self.k128_chunks = self.size_k // 128
        self.max_c_per_split = (self.k128_chunks + self.split_k - 1) // self.split_k
        self.k_tiles = self.size_k // 16
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // 128
        self.w_pool_u32 = self.warps_k * _NUM_STAGES * self.block8_u32
        self.red_pool_u32 = self.warps_k * 128
        self.union_pool_u32 = max(self.w_pool_u32, self.red_pool_u32)
        self.smem_x_u32 = self.max_c_per_split * 64
        self.extra_u32 = 128 if self.split_k == 1 else 4
        self.shared_memory_bytes = (
            self.union_pool_u32 + self.smem_x_u32 + self.extra_u32
        ) * 4
        if self.shared_memory_bytes > _SM8X_MAX_SHARED_BYTES:
            raise ValueError(
                f"EXL3MoESmallMSwiGLUW13BridgeKernel shared memory {self.shared_memory_bytes} "
                f"exceeds {_SM8X_MAX_SHARED_BYTES} bytes (K={self.size_k}, N={self.size_n}, "
                f"gate_bits={self.gate_bits}, up_bits={self.up_bits}, warps_k={self.warps_k}, "
                f"split_k={self.split_k})"
            )

    @cute.jit
    def __call__(
        self,
        hidden_ptr: Int64,
        w_gate_suh_ptr: Int64,
        w_gate_trellis_ptr: Int64,
        w_gate_svh_ptr: Int64,
        w_up_suh_ptr: Int64,
        w_up_trellis_ptr: Int64,
        w_up_svh_ptr: Int64,
        w_down_suh_ptr: Int64,
        topk_ids: cute.Pointer,
        out_ptr: Int64,
        partials_ptr: Int64,
        counters_ptr: Int64,
        num_flat_rows: Int32,
        num_experts: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hidden_ptr,
            w_gate_suh_ptr,
            w_gate_trellis_ptr,
            w_gate_svh_ptr,
            w_up_suh_ptr,
            w_up_trellis_ptr,
            w_up_svh_ptr,
            w_down_suh_ptr,
            topk_ids,
            out_ptr,
            partials_ptr,
            counters_ptr,
            num_experts,
        ).launch(
            grid=(num_flat_rows, self.n_blocks, self.split_k),
            block=(self.warps_k * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_cp_async_8tiles_v4(
        self,
        smem_stage_u32: Int32,
        gmem_row_base: Int64,
        lane: Int32,
        block8_v4: cutlass.Constexpr[int],
    ):
        iters = (block8_v4 + 31) // 32
        for i in cutlass.range_constexpr(iters):
            v_idx = Int32(i * 32) + lane
            if cutlass.const_expr((i + 1) * 32 <= block8_v4):
                off = v_idx * Int32(16)
                cp_async4_shared_global(
                    smem_stage_u32 + off, gmem_row_base + Int64(off)
                )
            else:
                if v_idx < Int32(block8_v4):
                    off = v_idx * Int32(16)
                    cp_async4_shared_global(
                        smem_stage_u32 + off, gmem_row_base + Int64(off)
                    )

    @cute.kernel
    def kernel(
        self,
        hidden_ptr: Int64,
        w_gate_suh_ptr: Int64,
        w_gate_trellis_ptr: Int64,
        w_gate_svh_ptr: Int64,
        w_up_suh_ptr: Int64,
        w_up_trellis_ptr: Int64,
        w_up_svh_ptr: Int64,
        w_down_suh_ptr: Int64,
        topk_ids: cute.Pointer,
        out_ptr: Int64,
        partials_ptr: Int64,
        counters_ptr: Int64,
        num_experts: Int32,
    ):
        flat_row, n_block, sk = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        flat_row = Int32(flat_row)
        n_block = Int32(n_block)
        sk = Int32(sk)
        tid = Int32(tid)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        expert = Int32(topk_ids[flat_row])
        if expert >= Int32(0) and expert < num_experts:
            tok = flat_row // Int32(self.top_k)
            col_base = n_block * Int32(128) + lane * Int32(4)
            out_addr = out_ptr + (
                Int64(flat_row) * Int64(self.size_n) + Int64(col_base)
            ) * Int64(2)

            c_start = (Int32(self.k128_chunks) * sk) // Int32(self.split_k)
            c_end = (Int32(self.k128_chunks) * (sk + Int32(1))) // Int32(self.split_k)
            kt_start = c_start * Int32(8)
            kt_end = c_end * Int32(8)

            smem = cutlass.memory.SmemAllocator()
            smem_union = smem.allocate_tensor(
                Uint32, cute.make_layout((self.union_pool_u32,)), byte_alignment=16
            )
            smem_x = smem.allocate_tensor(
                Uint32, cute.make_layout((self.smem_x_u32,)), byte_alignment=16
            )
            smem_extra = smem.allocate_tensor(
                Uint32, cute.make_layout((self.extra_u32,)), byte_alignment=16
            )
            smem_union_base = shared_ptr_to_u32(smem_union.iterator)
            smem_x_base = shared_ptr_to_u32(smem_x.iterator)
            smem_extra_base = shared_ptr_to_u32(smem_extra.iterator)
            stage_w_stride_bytes = Int32(self.block8_u32 * 4)
            warp_w_stride_bytes = Int32(_NUM_STAGES * self.block8_u32 * 4)
            my_w_base = smem_union_base + warp * warp_w_stride_bytes

            hidden_row_addr = hidden_ptr + Int64(tok) * Int64(self.size_k) * Int64(2)
            x_valid = gid == Int32(0)
            x_t4_off = t4 * Int32(4)

            if cutlass.const_expr(self.split_k > 1):
                slot_idx = flat_row * Int32(self.n_blocks) + n_block
                part_block_base = partials_ptr + Int64(slot_idx) * Int64(
                    self.split_k * 256
                ) * Int64(4)
                part_my_gate = part_block_base + (
                    Int64(sk) * Int64(256) + Int64(lane * Int32(4))
                ) * Int64(4)
                part_my_up = part_block_base + (
                    Int64(sk) * Int64(256) + Int64(128) + Int64(lane * Int32(4))
                ) * Int64(4)

            # ---- Phase 1: Gate projection ----
            gate_k_tile_stride_bytes = (
                Int64(self.n_tiles) * Int64(self.gate_tile_u32) * Int64(4)
            )
            gate_exp_base = (
                w_gate_trellis_ptr
                + Int64(expert) * Int64(self.k_tiles) * gate_k_tile_stride_bytes
                + Int64(n_block * Int32(8)) * Int64(self.gate_tile_u32) * Int64(4)
            )

            kt0 = kt_start + warp
            if kt0 < kt_end:
                self._issue_cp_async_8tiles_v4(
                    my_w_base,
                    gate_exp_base + Int64(kt0) * gate_k_tile_stride_bytes,
                    lane,
                    self.gate_block8_v4,
                )
            cute.arch.cp_async_commit_group()

            gate_suh_row_addr = w_gate_suh_ptr + Int64(expert) * Int64(
                self.size_k
            ) * Int64(2)
            c = c_start + warp
            while c < c_end:
                k_col = c * Int32(128) + lane * Int32(4)
                x0, x1, x2, x3 = _load4_f32(
                    hidden_row_addr + Int64(k_col) * Int64(2), self.in_is_bf16
                )
                s0, s1, s2_h, s3 = _load4_f32(
                    gate_suh_row_addr + Int64(k_col) * Int64(2), False
                )
                h0, h1, h2, h3 = _wht128_warp(
                    x0 * s0, x1 * s1, x2 * s2_h, x3 * s3, lane
                )
                sx = smem_x_base + ((c - c_start) * Int32(128) + lane * Int32(4)) * Int32(2)
                st_shared_u32(sx, pack_f32x2_to_half2(h0, h1))
                st_shared_u32(sx + Int32(4), pack_f32x2_to_half2(h2, h3))
                c = c + Int32(self.warps_k)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.gate_is_half_bit and self.gate_half_bits in (3, 5)):
                gia, gib, gs2 = trellis256_half_lane_geom_pair(lane, self.gate_half_bits)
                gate_early_shift = gs2 + Int32(2 * self.gate_half_bits)
            elif cutlass.const_expr(self.gate_is_half_bit):
                gib0, gib1, gsb = trellis256_half_lane_geom_bits(lane, 0, self.gate_half_bits)
                gia0, gia1, gsa = trellis256_half_lane_geom_bits(lane, 4, self.gate_half_bits)
            elif cutlass.const_expr(self.gate_bits <= 4):
                gia, gib, gs2, _ = _trellis256_lane_geom_bits(lane, 0, 8, int(self.gate_bits))
            elif cutlass.const_expr(self.gate_bits == 5):
                gib0, gib1, gsb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
                gia0, gia1, gsa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
            else:
                gi0, gi2, gs2, gdelta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
                gi1 = gi0 + Int32(1)
                gi1 = gi1 - Int32(self.gate_tile_u32) * (gi1 >= Int32(self.gate_tile_u32)).to(Int32)

            acc = cute.make_rmem_tensor((8, 4), Float32)
            for jj in cutlass.range_constexpr(8):
                acc[jj, 0] = Float32(0.0)
                acc[jj, 1] = Float32(0.0)
                acc[jj, 2] = Float32(0.0)
                acc[jj, 3] = Float32(0.0)

            stage = Int32(0)
            kt = kt0
            while kt < kt_end:
                next_stage = stage ^ Int32(1)
                kt_next = kt + Int32(self.warps_k)
                if kt_next < kt_end:
                    self._issue_cp_async_8tiles_v4(
                        my_w_base + next_stage * stage_w_stride_bytes,
                        gate_exp_base + Int64(kt_next) * gate_k_tile_stride_bytes,
                        lane,
                        self.gate_block8_v4,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

                a0 = Uint32(0)
                a1 = Uint32(0)
                if x_valid:
                    xs = smem_x_base + (kt - kt_start) * Int32(32) + x_t4_off
                    a0 = ld_shared_u32(xs)
                    a1 = ld_shared_u32(xs + Int32(16))

                cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                for jj in cutlass.range_constexpr(8):
                    t_s_base = cur_smem_w + Int32(jj * self.gate_tile_u32 * 4)
                    if cutlass.const_expr(self.gate_is_half_bit and self.gate_half_bits in (3, 5)):
                        va = ld_shared_u32(t_s_base + gia * Int32(4))
                        vb = ld_shared_u32(t_s_base + gib * Int32(4))
                        wa = _funnel256(va, vb, gs2)
                        wb = _funnel256(va, vb, gate_early_shift)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.gate_bits)
                    elif cutlass.const_expr(self.gate_is_half_bit):
                        vb0 = ld_shared_u32(t_s_base + gib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + gib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + gia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + gia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, gsb)
                        wa = _funnel256(va0, va1, gsa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.gate_bits)
                    elif cutlass.const_expr(self.gate_bits <= 4):
                        va = ld_shared_u32(t_s_base + gia * Int32(4))
                        vb = ld_shared_u32(t_s_base + gib * Int32(4))
                        wa = _funnel256(va, vb, gs2)
                        wb = _funnel256(va, vb, gs2 + Int32(4 * int(self.gate_bits)))
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.gate_bits)
                    elif cutlass.const_expr(self.gate_bits == 5):
                        vb0 = ld_shared_u32(t_s_base + gib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + gib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + gia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + gia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, gsb)
                        wa = _funnel256(va0, va1, gsa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, 5)
                    else:
                        z0 = ld_shared_u32(t_s_base + gi0 * Int32(4))
                        z1 = ld_shared_u32(t_s_base + gi1 * Int32(4))
                        z2 = ld_shared_u32(t_s_base + gi2 * Int32(4))
                        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, gs2, gdelta)
                        o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(wa, wb, 6)

                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj, 0], acc[jj, 1], acc[jj, 2], acc[jj, 3],
                        o0, o2, o1, o3, a0, a1,
                    )
                    acc[jj, 0] = d0
                    acc[jj, 1] = d1
                    acc[jj, 2] = d2
                    acc[jj, 3] = d3

                stage = next_stage
                kt = kt_next

            cute.arch.sync_threads()
            if t4 == Int32(0):
                red_my_base = smem_union_base + warp * Int32(128 * 4)
                for jj in cutlass.range_constexpr(8):
                    st_shared_f32(red_my_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0])
                    st_shared_f32(red_my_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 2])
            cute.arch.sync_threads()

            if warp == Int32(0):
                c0 = lane * Int32(4)
                gv0 = Float32(0.0)
                gv1 = Float32(0.0)
                gv2 = Float32(0.0)
                gv3 = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps_k):
                    rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                    gv0 = gv0 + ld_shared_f32(rbase + Int32(0))
                    gv1 = gv1 + ld_shared_f32(rbase + Int32(4))
                    gv2 = gv2 + ld_shared_f32(rbase + Int32(8))
                    gv3 = gv3 + ld_shared_f32(rbase + Int32(12))
                if cutlass.const_expr(self.split_k == 1):
                    gout = smem_extra_base + c0 * Int32(4)
                    st_shared_f32(gout + Int32(0), gv0)
                    st_shared_f32(gout + Int32(4), gv1)
                    st_shared_f32(gout + Int32(8), gv2)
                    st_shared_f32(gout + Int32(12), gv3)
                else:
                    st_global_v4_f32(part_my_gate, gv0, gv1, gv2, gv3)
            cute.arch.sync_threads()

            # ---- Phase 2: Up projection (reusing acc + smem_union + smem_x) ----
            up_k_tile_stride_bytes = (
                Int64(self.n_tiles) * Int64(self.up_tile_u32) * Int64(4)
            )
            up_exp_base = (
                w_up_trellis_ptr
                + Int64(expert) * Int64(self.k_tiles) * up_k_tile_stride_bytes
                + Int64(n_block * Int32(8)) * Int64(self.up_tile_u32) * Int64(4)
            )

            if kt0 < kt_end:
                self._issue_cp_async_8tiles_v4(
                    my_w_base,
                    up_exp_base + Int64(kt0) * up_k_tile_stride_bytes,
                    lane,
                    self.up_block8_v4,
                )
            cute.arch.cp_async_commit_group()

            up_suh_row_addr = w_up_suh_ptr + Int64(expert) * Int64(
                self.size_k
            ) * Int64(2)
            c = c_start + warp
            while c < c_end:
                k_col = c * Int32(128) + lane * Int32(4)
                x0, x1, x2, x3 = _load4_f32(
                    hidden_row_addr + Int64(k_col) * Int64(2), self.in_is_bf16
                )
                s0, s1, s2_h, s3 = _load4_f32(
                    up_suh_row_addr + Int64(k_col) * Int64(2), False
                )
                h0, h1, h2, h3 = _wht128_warp(
                    x0 * s0, x1 * s1, x2 * s2_h, x3 * s3, lane
                )
                sx = smem_x_base + ((c - c_start) * Int32(128) + lane * Int32(4)) * Int32(2)
                st_shared_u32(sx, pack_f32x2_to_half2(h0, h1))
                st_shared_u32(sx + Int32(4), pack_f32x2_to_half2(h2, h3))
                c = c + Int32(self.warps_k)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.up_is_half_bit and self.up_half_bits in (3, 5)):
                uia, uib, us2 = trellis256_half_lane_geom_pair(lane, self.up_half_bits)
                up_early_shift = us2 + Int32(2 * self.up_half_bits)
            elif cutlass.const_expr(self.up_is_half_bit):
                uib0, uib1, usb = trellis256_half_lane_geom_bits(lane, 0, self.up_half_bits)
                uia0, uia1, usa = trellis256_half_lane_geom_bits(lane, 4, self.up_half_bits)
            elif cutlass.const_expr(self.up_bits <= 4):
                uia, uib, us2, _ = _trellis256_lane_geom_bits(lane, 0, 8, int(self.up_bits))
            elif cutlass.const_expr(self.up_bits == 5):
                uib0, uib1, usb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
                uia0, uia1, usa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
            else:
                ui0, ui2, us2, udelta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
                ui1 = ui0 + Int32(1)
                ui1 = ui1 - Int32(self.up_tile_u32) * (ui1 >= Int32(self.up_tile_u32)).to(Int32)

            for jj in cutlass.range_constexpr(8):
                acc[jj, 0] = Float32(0.0)
                acc[jj, 1] = Float32(0.0)
                acc[jj, 2] = Float32(0.0)
                acc[jj, 3] = Float32(0.0)

            stage = Int32(0)
            kt = kt0
            while kt < kt_end:
                next_stage = stage ^ Int32(1)
                kt_next = kt + Int32(self.warps_k)
                if kt_next < kt_end:
                    self._issue_cp_async_8tiles_v4(
                        my_w_base + next_stage * stage_w_stride_bytes,
                        up_exp_base + Int64(kt_next) * up_k_tile_stride_bytes,
                        lane,
                        self.up_block8_v4,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

                a0 = Uint32(0)
                a1 = Uint32(0)
                if x_valid:
                    xs = smem_x_base + (kt - kt_start) * Int32(32) + x_t4_off
                    a0 = ld_shared_u32(xs)
                    a1 = ld_shared_u32(xs + Int32(16))

                cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                for jj in cutlass.range_constexpr(8):
                    t_s_base = cur_smem_w + Int32(jj * self.up_tile_u32 * 4)
                    if cutlass.const_expr(self.up_is_half_bit and self.up_half_bits in (3, 5)):
                        va = ld_shared_u32(t_s_base + uia * Int32(4))
                        vb = ld_shared_u32(t_s_base + uib * Int32(4))
                        wa = _funnel256(va, vb, us2)
                        wb = _funnel256(va, vb, up_early_shift)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.up_bits)
                    elif cutlass.const_expr(self.up_is_half_bit):
                        vb0 = ld_shared_u32(t_s_base + uib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + uib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + uia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + uia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, usb)
                        wa = _funnel256(va0, va1, usa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.up_bits)
                    elif cutlass.const_expr(self.up_bits <= 4):
                        va = ld_shared_u32(t_s_base + uia * Int32(4))
                        vb = ld_shared_u32(t_s_base + uib * Int32(4))
                        wa = _funnel256(va, vb, us2)
                        wb = _funnel256(va, vb, us2 + Int32(4 * int(self.up_bits)))
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.up_bits)
                    elif cutlass.const_expr(self.up_bits == 5):
                        vb0 = ld_shared_u32(t_s_base + uib0 * Int32(4))
                        vb1 = ld_shared_u32(t_s_base + uib1 * Int32(4))
                        va0 = ld_shared_u32(t_s_base + uia0 * Int32(4))
                        va1 = ld_shared_u32(t_s_base + uia1 * Int32(4))
                        wb = _funnel256(vb0, vb1, usb)
                        wa = _funnel256(va0, va1, usa)
                        o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, 5)
                    else:
                        z0 = ld_shared_u32(t_s_base + ui0 * Int32(4))
                        z1 = ld_shared_u32(t_s_base + ui1 * Int32(4))
                        z2 = ld_shared_u32(t_s_base + ui2 * Int32(4))
                        wa, wb = trellis_align_stream_u32x2(z0, z1, z2, us2, udelta)
                        o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(wa, wb, 6)

                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj, 0], acc[jj, 1], acc[jj, 2], acc[jj, 3],
                        o0, o2, o1, o3, a0, a1,
                    )
                    acc[jj, 0] = d0
                    acc[jj, 1] = d1
                    acc[jj, 2] = d2
                    acc[jj, 3] = d3

                stage = next_stage
                kt = kt_next

            cute.arch.sync_threads()
            if t4 == Int32(0):
                red_my_base = smem_union_base + warp * Int32(128 * 4)
                for jj in cutlass.range_constexpr(8):
                    st_shared_f32(red_my_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0])
                    st_shared_f32(red_my_base + (Int32(jj * 16 + 8) + gid) * Int32(4), acc[jj, 2])
            cute.arch.sync_threads()

            if cutlass.const_expr(self.split_k == 1):
                if warp == Int32(0):
                    c0 = lane * Int32(4)
                    uv0 = Float32(0.0)
                    uv1 = Float32(0.0)
                    uv2 = Float32(0.0)
                    uv3 = Float32(0.0)
                    for w in cutlass.range_constexpr(self.warps_k):
                        rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                        uv0 = uv0 + ld_shared_f32(rbase + Int32(0))
                        uv1 = uv1 + ld_shared_f32(rbase + Int32(4))
                        uv2 = uv2 + ld_shared_f32(rbase + Int32(8))
                        uv3 = uv3 + ld_shared_f32(rbase + Int32(12))
                    gout = smem_extra_base + c0 * Int32(4)
                    gv0 = ld_shared_f32(gout + Int32(0))
                    gv1 = ld_shared_f32(gout + Int32(4))
                    gv2 = ld_shared_f32(gout + Int32(8))
                    gv3 = ld_shared_f32(gout + Int32(12))
                    gb0, gb1, gb2, gb3 = _wht128_warp(gv0, gv1, gv2, gv3, lane)
                    ub0, ub1, ub2, ub3 = _wht128_warp(uv0, uv1, uv2, uv3, lane)
                    s_off = (Int64(expert) * Int64(self.size_n) + Int64(col_base)) * Int64(2)
                    gs0, gs1, gs2_v, gs3 = _load4_f32(w_gate_svh_ptr + s_off, False)
                    us0, us1, us2_v, us3 = _load4_f32(w_up_svh_ptr + s_off, False)
                    a_0 = _silu_mul_bf16(gb0 * gs0, ub0 * us0)
                    a_1 = _silu_mul_bf16(gb1 * gs1, ub1 * us1)
                    a_2 = _silu_mul_bf16(gb2 * gs2_v, ub2 * us2_v)
                    a_3 = _silu_mul_bf16(gb3 * gs3, ub3 * us3)
                    ds0, ds1, ds2, ds3 = _load4_f32(w_down_suh_ptr + s_off, False)
                    e0, e1, e2, e3 = _wht128_warp(a_0 * ds0, a_1 * ds1, a_2 * ds2, a_3 * ds3, lane)
                    st_global_v2_u32(
                        out_addr, pack_f32x2_to_half2(e0, e1), pack_f32x2_to_half2(e2, e3)
                    )
            else:
                if warp == Int32(0):
                    c0 = lane * Int32(4)
                    uv0 = Float32(0.0)
                    uv1 = Float32(0.0)
                    uv2 = Float32(0.0)
                    uv3 = Float32(0.0)
                    for w in cutlass.range_constexpr(self.warps_k):
                        rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                        uv0 = uv0 + ld_shared_f32(rbase + Int32(0))
                        uv1 = uv1 + ld_shared_f32(rbase + Int32(4))
                        uv2 = uv2 + ld_shared_f32(rbase + Int32(8))
                        uv3 = uv3 + ld_shared_f32(rbase + Int32(12))
                    st_global_v4_f32(part_my_up, uv0, uv1, uv2, uv3)

                cute.arch.sync_threads()
                if tid == Int32(0):
                    cnt_addr = counters_ptr + Int64(slot_idx) * Int64(4)
                    old = atom_add_acq_rel_gpu_u32(cnt_addr, Uint32(1))
                    is_last = Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                    if is_last == Uint32(1):
                        st_global_u32(cnt_addr, Uint32(0))
                    st_shared_u32(smem_extra_base, is_last)
                cute.arch.sync_threads()

                if ld_shared_u32(smem_extra_base) == Uint32(1) and warp == Int32(0):
                    c0 = lane * Int32(4)
                    gv0 = Float32(0.0)
                    gv1 = Float32(0.0)
                    gv2 = Float32(0.0)
                    gv3 = Float32(0.0)
                    uv0 = Float32(0.0)
                    uv1 = Float32(0.0)
                    uv2 = Float32(0.0)
                    uv3 = Float32(0.0)
                    for ks in cutlass.range_constexpr(self.split_k):
                        pg = part_block_base + (Int64(ks) * Int64(256) + Int64(c0)) * Int64(4)
                        pu = part_block_base + (Int64(ks) * Int64(256) + Int64(128) + Int64(c0)) * Int64(4)
                        qg0, qg1, qg2, qg3 = ld_global_v4_f32(pg)
                        qu0, qu1, qu2, qu3 = ld_global_v4_f32(pu)
                        gv0 = gv0 + qg0
                        gv1 = gv1 + qg1
                        gv2 = gv2 + qg2
                        gv3 = gv3 + qg3
                        uv0 = uv0 + qu0
                        uv1 = uv1 + qu1
                        uv2 = uv2 + qu2
                        uv3 = uv3 + qu3
                    gb0, gb1, gb2, gb3 = _wht128_warp(gv0, gv1, gv2, gv3, lane)
                    ub0, ub1, ub2, ub3 = _wht128_warp(uv0, uv1, uv2, uv3, lane)
                    s_off = (Int64(expert) * Int64(self.size_n) + Int64(col_base)) * Int64(2)
                    gs0, gs1, gs2_v, gs3 = _load4_f32(w_gate_svh_ptr + s_off, False)
                    us0, us1, us2_v, us3 = _load4_f32(w_up_svh_ptr + s_off, False)
                    a_0 = _silu_mul_bf16(gb0 * gs0, ub0 * us0)
                    a_1 = _silu_mul_bf16(gb1 * gs1, ub1 * us1)
                    a_2 = _silu_mul_bf16(gb2 * gs2_v, ub2 * us2_v)
                    a_3 = _silu_mul_bf16(gb3 * gs3, ub3 * us3)
                    ds0, ds1, ds2, ds3 = _load4_f32(w_down_suh_ptr + s_off, False)
                    e0, e1, e2, e3 = _wht128_warp(a_0 * ds0, a_1 * ds1, a_2 * ds2, a_3 * ds3, lane)
                    st_global_v2_u32(
                        out_addr, pack_f32x2_to_half2(e0, e1), pack_f32x2_to_half2(e2, e3)
                    )


class EXL3MoESmallMW2ReduceKernel:
    """Fused W2 EXL3 MUL1 GEMV (pre-rotated input) + split-K + post-W2 H128 * w2_svh * topk_weight + deterministic reduce."""

    def __init__(
        self,
        *,
        size_k: int,
        size_n: int,
        top_k: int,
        bits: int | float,
        out_is_bf16: bool = True,
        warps_k: int = 4,
        split_k: int = 1,
        use_active_counts: bool = False,
    ):
        if size_k <= 0 or size_n <= 0 or size_k % 16 != 0 or size_n % 128 != 0:
            raise ValueError(
                f"W2 requires positive K % 16 == 0 and N % 128 == 0, got K={size_k}, N={size_n}"
            )
        if warps_k not in (2, 4, 8):
            raise ValueError(f"warps_k must be 2, 4, or 8, got {warps_k}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if split_k <= 0 or (size_k // 16) % split_k != 0:
            raise ValueError(
                f"split_k must divide K//16 ({size_k // 16}), got split_k={split_k}"
            )
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.top_k = int(top_k)
        self.bits = _normalize_mul1_bits(bits)
        self.half_bits = _mul1_half_bits(self.bits)
        self.is_half_bit = _is_half_bit_mul1(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.block8_u32 = 8 * self.tile_u32
        self.block8_v4 = self.block8_u32 // 4
        self.out_is_bf16 = bool(out_is_bf16)
        self.warps_k = int(warps_k)
        self.split_k = int(split_k)
        self.use_active_counts = bool(use_active_counts)
        self.total_partials = self.top_k * self.split_k
        self.k_tiles = self.size_k // 16
        self.k_tiles_per_split = self.k_tiles // self.split_k
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // 128
        self.w_pool_u32 = self.warps_k * _NUM_STAGES * self.block8_u32
        self.red_pool_u32 = self.warps_k * 128
        self.union_pool_u32 = max(self.w_pool_u32, self.red_pool_u32)
        self.shared_memory_bytes = (self.union_pool_u32 + 4) * 4
        if self.shared_memory_bytes > _SM8X_MAX_SHARED_BYTES:
            raise ValueError(
                f"EXL3MoESmallMW2ReduceKernel shared memory {self.shared_memory_bytes} "
                f"exceeds {_SM8X_MAX_SHARED_BYTES} bytes"
            )

    @cute.jit
    def __call__(
        self,
        w2_in_ptr: Int64,  # [T * top_k, K] fp16 (pre-rotated by H128)
        w2_trellis_ptr: Int64,  # [E, K//16, N//16, tile_u32] uint32
        w2_svh_ptr: Int64,  # [E, N] fp16
        topk_ids: cute.Pointer,  # [T * top_k] int32
        topk_weights: cute.Pointer,  # [T * top_k] float32
        out_ptr: Int64,  # [T, N] bf16 or fp16
        partials_ptr: Int64,  # [T * top_k * split_k, N] float32
        counters_ptr: Int64,  # [T * n_blocks] uint32 (zero-init, auto-reset)
        token_active_counts: cute.Pointer,  # [T] int32 (used only when use_active_counts=True)
        num_flat_rows: Int32,
        num_experts: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_in_ptr,
            w2_trellis_ptr,
            w2_svh_ptr,
            topk_ids,
            topk_weights,
            out_ptr,
            partials_ptr,
            counters_ptr,
            token_active_counts,
            num_experts,
        ).launch(
            grid=(num_flat_rows, self.n_blocks, self.split_k),
            block=(self.warps_k * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_cp_async_8tiles(
        self,
        smem_stage_u32: Int32,
        gmem_row_base: Int64,
        lane: Int32,
    ):
        iters = (self.block8_v4 + 31) // 32
        for i in cutlass.range_constexpr(iters):
            v_idx = Int32(i * 32) + lane
            if cutlass.const_expr((i + 1) * 32 <= self.block8_v4):
                off = v_idx * Int32(16)
                cp_async4_shared_global(
                    smem_stage_u32 + off, gmem_row_base + Int64(off)
                )
            else:
                if v_idx < Int32(self.block8_v4):
                    off = v_idx * Int32(16)
                    cp_async4_shared_global(
                        smem_stage_u32 + off, gmem_row_base + Int64(off)
                    )

    @cute.kernel
    def kernel(
        self,
        w2_in_ptr: Int64,
        w2_trellis_ptr: Int64,
        w2_svh_ptr: Int64,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        out_ptr: Int64,
        partials_ptr: Int64,
        counters_ptr: Int64,
        token_active_counts: cute.Pointer,
        num_experts: Int32,
    ):
        flat_row, n_block, sk = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        n_block = Int32(n_block)
        flat_row = Int32(flat_row)
        sk = Int32(sk)
        tid = Int32(tid)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        tok = flat_row // Int32(self.top_k)
        expert = Int32(topk_ids[flat_row])
        col_base = n_block * Int32(128) + lane * Int32(4)

        active_count = Int32(self.top_k)
        should_run = Int32(1)
        if cutlass.const_expr(self.use_active_counts):
            active_count = Int32(0)
            tok_route_base = tok * Int32(self.top_k)
            for r in cutlass.range_constexpr(self.top_k):
                r_exp = Int32(topk_ids[tok_route_base + Int32(r)])
                if r_exp >= Int32(0) and r_exp < num_experts:
                    active_count = active_count + Int32(1)
            if active_count <= Int32(0):
                if (
                    (flat_row == tok_route_base)
                    and (sk == Int32(0))
                    and (warp == Int32(0))
                ):
                    out_addr = out_ptr + (
                        Int64(tok) * Int64(self.size_n) + Int64(col_base)
                    ) * Int64(2)
                    st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
                should_run = Int32(0)
            elif expert < Int32(0) or expert >= num_experts:
                should_run = Int32(0)

        if should_run == Int32(1):
            smem = cutlass.memory.SmemAllocator()
            smem_union = smem.allocate_tensor(
                Uint32, cute.make_layout((self.union_pool_u32,)), byte_alignment=16
            )
            smem_flag = smem.allocate_tensor(
                Int32, cute.make_layout((4,)), byte_alignment=16
            )

            part_row = flat_row * Int32(self.split_k) + sk
            part_my_addr = partials_ptr + (
                Int64(part_row) * Int64(self.size_n) + Int64(col_base)
            ) * Int64(4)

            if expert < Int32(0) or expert >= num_experts:
                if warp == Int32(0):
                    st_global_v4_f32(
                        part_my_addr,
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
            else:
                smem_union_base = shared_ptr_to_u32(smem_union.iterator)
                stage_w_stride_bytes = Int32(self.block8_u32 * 4)
                warp_w_stride_bytes = Int32(_NUM_STAGES * self.block8_u32 * 4)
                my_w_base = smem_union_base + warp * warp_w_stride_bytes

                if cutlass.const_expr(self.is_half_bit and self.half_bits in (3, 5)):
                    ia, ib, s2 = trellis256_half_lane_geom_pair(lane, self.half_bits)
                    early_shift = s2 + Int32(2 * self.half_bits)
                elif cutlass.const_expr(self.is_half_bit):
                    ib0, ib1, sb = trellis256_half_lane_geom_bits(
                        lane, 0, self.half_bits
                    )
                    ia0, ia1, sa = trellis256_half_lane_geom_bits(
                        lane, 4, self.half_bits
                    )
                elif cutlass.const_expr(self.bits <= 4):
                    ia, ib, s2, _ = _trellis256_lane_geom_bits(
                        lane, 0, 8, int(self.bits)
                    )
                elif cutlass.const_expr(self.bits == 5):
                    ib0, ib1, sb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
                    ia0, ia1, sa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
                else:
                    i0, i2, s2, delta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
                    i1 = i0 + Int32(1)
                    i1 = i1 - Int32(self.tile_u32) * (i1 >= Int32(self.tile_u32)).to(
                        Int32
                    )

                acc = cute.make_rmem_tensor((8, 4), Float32)
                for jj in cutlass.range_constexpr(8):
                    acc[jj, 0] = Float32(0.0)
                    acc[jj, 1] = Float32(0.0)
                    acc[jj, 2] = Float32(0.0)
                    acc[jj, 3] = Float32(0.0)

                k_tile_stride_bytes = (
                    Int64(self.n_tiles) * Int64(self.tile_u32) * Int64(4)
                )
                expert_stride_bytes = Int64(self.k_tiles) * k_tile_stride_bytes
                exp_trellis_base = (
                    w2_trellis_ptr
                    + Int64(expert) * expert_stride_bytes
                    + Int64(n_block * Int32(8)) * Int64(self.tile_u32) * Int64(4)
                )
                x_row_base = (
                    w2_in_ptr
                    + Int64(flat_row) * Int64(self.size_k) * Int64(2)
                    + Int64(t4) * Int64(4)
                )
                x_valid = gid == Int32(0)

                kt_start = sk * Int32(self.k_tiles_per_split)
                kt_end = kt_start + Int32(self.k_tiles_per_split)

                kt0 = kt_start + warp
                if kt0 < kt_end:
                    self._issue_cp_async_8tiles(
                        my_w_base,
                        exp_trellis_base + Int64(kt0) * k_tile_stride_bytes,
                        lane,
                    )
                cute.arch.cp_async_commit_group()

                stage = Int32(0)
                kt = kt0
                while kt < kt_end:
                    next_stage = stage ^ Int32(1)
                    kt_next = kt + Int32(self.warps_k)
                    if kt_next < kt_end:
                        self._issue_cp_async_8tiles(
                            my_w_base + next_stage * stage_w_stride_bytes,
                            exp_trellis_base + Int64(kt_next) * k_tile_stride_bytes,
                            lane,
                        )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)

                    a0 = Uint32(0)
                    a1 = Uint32(0)
                    if x_valid:
                        xa = x_row_base + Int64(kt) * Int64(32)
                        a0 = ld_global_nc_u32(xa)
                        a1 = ld_global_nc_u32(xa + Int64(16))

                    cur_smem_w = my_w_base + stage * stage_w_stride_bytes
                    for jj in cutlass.range_constexpr(8):
                        t_s_base = cur_smem_w + Int32(jj * self.tile_u32 * 4)
                        if cutlass.const_expr(
                            self.is_half_bit and self.half_bits in (3, 5)
                        ):
                            va = ld_shared_u32(t_s_base + ia * Int32(4))
                            vb = ld_shared_u32(t_s_base + ib * Int32(4))
                            wa = _funnel256(va, vb, s2)
                            wb = _funnel256(va, vb, early_shift)
                            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                                wa, wb, self.bits
                            )
                        elif cutlass.const_expr(self.is_half_bit):
                            vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                            vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                            va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                            va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                            wb = _funnel256(vb0, vb1, sb)
                            wa = _funnel256(va0, va1, sa)
                            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                                wa, wb, self.bits
                            )
                        elif cutlass.const_expr(self.bits <= 4):
                            va = ld_shared_u32(t_s_base + ia * Int32(4))
                            vb = ld_shared_u32(t_s_base + ib * Int32(4))
                            wa = _funnel256(va, vb, s2)
                            wb = _funnel256(va, vb, s2 + Int32(4 * int(self.bits)))
                            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                                wa, wb, self.bits
                            )
                        elif cutlass.const_expr(self.bits == 5):
                            vb0 = ld_shared_u32(t_s_base + ib0 * Int32(4))
                            vb1 = ld_shared_u32(t_s_base + ib1 * Int32(4))
                            va0 = ld_shared_u32(t_s_base + ia0 * Int32(4))
                            va1 = ld_shared_u32(t_s_base + ia1 * Int32(4))
                            wb = _funnel256(vb0, vb1, sb)
                            wa = _funnel256(va0, va1, sa)
                            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, 5)
                        else:
                            z0 = ld_shared_u32(t_s_base + i0 * Int32(4))
                            z1 = ld_shared_u32(t_s_base + i1 * Int32(4))
                            z2 = ld_shared_u32(t_s_base + i2 * Int32(4))
                            wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
                            o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(
                                wa, wb, 6
                            )

                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj, 0],
                            acc[jj, 1],
                            acc[jj, 2],
                            acc[jj, 3],
                            o0,
                            o2,
                            o1,
                            o3,
                            a0,
                            a1,
                        )
                        acc[jj, 0] = d0
                        acc[jj, 1] = d1
                        acc[jj, 2] = d2
                        acc[jj, 3] = d3

                    stage = next_stage
                    kt = kt_next

                cute.arch.sync_threads()

                if t4 == Int32(0):
                    red_my_base = smem_union_base + warp * Int32(128 * 4)
                    for jj in cutlass.range_constexpr(8):
                        st_shared_f32(
                            red_my_base + (Int32(jj * 16) + gid) * Int32(4), acc[jj, 0]
                        )
                        st_shared_f32(
                            red_my_base + (Int32(jj * 16 + 8) + gid) * Int32(4),
                            acc[jj, 2],
                        )
                cute.arch.sync_threads()

                if warp == Int32(0):
                    c0 = lane * Int32(4)
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    for w in cutlass.range_constexpr(self.warps_k):
                        rbase = smem_union_base + Int32(w * 128 * 4) + c0 * Int32(4)
                        v0 = v0 + ld_shared_f32(rbase + Int32(0))
                        v1 = v1 + ld_shared_f32(rbase + Int32(4))
                        v2 = v2 + ld_shared_f32(rbase + Int32(8))
                        v3 = v3 + ld_shared_f32(rbase + Int32(12))
                    b0, b1, b2, b3 = _wht128_warp(v0, v1, v2, v3, lane)
                    w_val = Float32(topk_weights[flat_row])
                    s_off = (
                        Int64(expert) * Int64(self.size_n) + Int64(col_base)
                    ) * Int64(2)
                    sv0, sv1, sv2, sv3 = _load4_f32(w2_svh_ptr + s_off, False)
                    st_global_v4_f32(
                        part_my_addr,
                        b0 * sv0 * w_val,
                        b1 * sv1 * w_val,
                        b2 * sv2 * w_val,
                        b3 * sv3 * w_val,
                    )

            # Deterministic last-CTA reduction across active partials for (tok, n_block)
            cute.arch.sync_threads()
            if tid == Int32(0):
                cnt_idx = tok * Int32(self.n_blocks) + n_block
                cnt_addr = counters_ptr + Int64(cnt_idx) * Int64(4)
                old = atom_add_acq_rel_gpu_u32(cnt_addr, Uint32(1))
                expected = active_count * Int32(self.split_k)
                is_last = (
                    Int32(1) if old == Uint32(expected - Int32(1)) else Int32(0)
                )
                if is_last == Int32(1):
                    st_global_u32(cnt_addr, Uint32(0))
                smem_flag[0] = is_last
            cute.arch.sync_threads()

            if smem_flag[0] == Int32(1) and warp == Int32(0):
                s0 = Float32(0.0)
                s1 = Float32(0.0)
                s2_v = Float32(0.0)
                s3 = Float32(0.0)
                tok_part_base = tok * Int32(self.total_partials)
                if cutlass.const_expr(self.use_active_counts):
                    tok_route_base = tok * Int32(self.top_k)
                    for r in cutlass.range_constexpr(self.top_k):
                        r_exp = Int32(topk_ids[tok_route_base + Int32(r)])
                        if r_exp >= Int32(0) and r_exp < num_experts:
                            for ks in cutlass.range_constexpr(self.split_k):
                                paddr = partials_ptr + (
                                    Int64(
                                        tok_part_base
                                        + Int32(r * self.split_k + ks)
                                    )
                                    * Int64(self.size_n)
                                    + Int64(col_base)
                                ) * Int64(4)
                                q0, q1, q2, q3 = ld_global_v4_f32(paddr)
                                s0 = s0 + q0
                                s1 = s1 + q1
                                s2_v = s2_v + q2
                                s3 = s3 + q3
                else:
                    for k in cutlass.range_constexpr(self.total_partials):
                        paddr = partials_ptr + (
                            Int64(tok_part_base + Int32(k)) * Int64(self.size_n)
                            + Int64(col_base)
                        ) * Int64(4)
                        q0, q1, q2, q3 = ld_global_v4_f32(paddr)
                        s0 = s0 + q0
                        s1 = s1 + q1
                        s2_v = s2_v + q2
                        s3 = s3 + q3
                out_addr = out_ptr + (
                    Int64(tok) * Int64(self.size_n) + Int64(col_base)
                ) * Int64(2)
                if cutlass.const_expr(self.out_is_bf16):
                    st_global_v2_u32(
                        out_addr,
                        pack_f32x2_to_bfloat2(s0, s1),
                        pack_f32x2_to_bfloat2(s2_v, s3),
                    )
                else:
                    st_global_v2_u32(
                        out_addr,
                        pack_f32x2_to_half2(s0, s1),
                        pack_f32x2_to_half2(s2_v, s3),
                    )


@program_cache(scope="process")
def compile_moe_small_m_w1_bridge(
    size_k: int,
    size_n: int,
    top_k: int,
    bits: int | float,
    in_dtype_name: str,
    device_ordinal: int,
    warps_k: int = 4,
):
    """Compile and cache one small-M EXL3 MoE W1+bridge kernel specialization."""
    canonical_bits = _normalize_mul1_bits(bits)
    in_is_bf16 = in_dtype_name == "bfloat16"
    entry = EXL3MoESmallMW1BridgeKernel(
        size_k=size_k,
        size_n=size_n,
        top_k=top_k,
        bits=canonical_bits,
        in_is_bf16=in_is_bf16,
        warps_k=warps_k,
    )
    cache_key = (
        "moe_small_m_w1_v2",
        size_k,
        size_n,
        top_k,
        canonical_bits,
        in_dtype_name,
        warps_k,
        device_ordinal,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_ordinal):
        compiled = compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(16),
            Int32(1),
            Int32(1),
            Float32(16.0),
            Float32(1.0 / 16.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.exl3_small_m_w1_bridge",
                2,
                (size_k, size_n, top_k, canonical_bits, in_dtype_name, warps_k),
            ),
        )
    result = MoESmallMW1CompileResult(
        compiled=compiled,
        size_k=int(size_k),
        size_n=int(size_n),
        top_k=int(top_k),
        bits=canonical_bits,
        in_dtype_name=in_dtype_name,
        warps_k=int(warps_k),
    )
    return attach_programs(result, compiled)


@program_cache(scope="process")
def compile_moe_small_m_swiglu_w13_bridge(
    size_k: int,
    size_n: int,
    top_k: int,
    gate_bits: int | float,
    up_bits: int | float,
    in_dtype_name: str,
    device_ordinal: int,
    warps_k: int = 4,
    split_k: int = 1,
):
    """Compile and cache one small-M SwiGLU EXL3 MoE W13+bridge kernel specialization."""
    canonical_gate = _normalize_mul1_bits(gate_bits)
    canonical_up = _normalize_mul1_bits(up_bits)
    in_is_bf16 = in_dtype_name == "bfloat16"
    entry = EXL3MoESmallMSwiGLUW13BridgeKernel(
        size_k=size_k,
        size_n=size_n,
        top_k=top_k,
        gate_bits=canonical_gate,
        up_bits=canonical_up,
        in_is_bf16=in_is_bf16,
        warps_k=warps_k,
        split_k=split_k,
    )
    cache_key = (
        "moe_small_m_swiglu_w13_v1",
        size_k,
        size_n,
        top_k,
        canonical_gate,
        canonical_up,
        in_dtype_name,
        warps_k,
        split_k,
        device_ordinal,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_ordinal):
        compiled = compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.exl3_small_m_swiglu_w13_bridge",
                1,
                (
                    size_k,
                    size_n,
                    top_k,
                    canonical_gate,
                    canonical_up,
                    in_dtype_name,
                    warps_k,
                    split_k,
                ),
            ),
        )
    result = MoESmallMSwiGLUW13CompileResult(
        compiled=compiled,
        size_k=int(size_k),
        size_n=int(size_n),
        top_k=int(top_k),
        gate_bits=canonical_gate,
        up_bits=canonical_up,
        in_dtype_name=in_dtype_name,
        warps_k=int(warps_k),
        split_k=int(split_k),
    )
    return attach_programs(result, compiled)


@program_cache(scope="process")
def compile_moe_small_m_w2_reduce(
    size_k: int,
    size_n: int,
    top_k: int,
    bits: int | float,
    out_dtype_name: str,
    device_ordinal: int,
    warps_k: int = 4,
    split_k: int = 1,
    use_active_counts: bool = False,
):
    """Compile and cache one small-M EXL3 MoE W2+reduce kernel specialization."""
    canonical_bits = _normalize_mul1_bits(bits)
    out_is_bf16 = out_dtype_name == "bfloat16"
    entry = EXL3MoESmallMW2ReduceKernel(
        size_k=size_k,
        size_n=size_n,
        top_k=top_k,
        bits=canonical_bits,
        out_is_bf16=out_is_bf16,
        warps_k=warps_k,
        split_k=split_k,
        use_active_counts=use_active_counts,
    )
    cache_key = (
        "moe_small_m_w2_v4",
        size_k,
        size_n,
        top_k,
        canonical_bits,
        out_dtype_name,
        warps_k,
        split_k,
        bool(use_active_counts),
        device_ordinal,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_ordinal):
        compiled = compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.exl3_small_m_w2_reduce",
                4,
                (
                    size_k,
                    size_n,
                    top_k,
                    canonical_bits,
                    out_dtype_name,
                    warps_k,
                    split_k,
                    bool(use_active_counts),
                ),
            ),
        )
    result = MoESmallMW2CompileResult(
        compiled=compiled,
        size_k=int(size_k),
        size_n=int(size_n),
        top_k=int(top_k),
        bits=canonical_bits,
        out_dtype_name=out_dtype_name,
        warps_k=int(warps_k),
        split_k=int(split_k),
        use_active_counts=bool(use_active_counts),
    )
    return attach_programs(result, compiled)


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise TypeError(f"unsupported exl3_small_m_moe dtype name {name!r}")


def run_moe_small_m(
    *,
    hidden: torch.Tensor,
    w1_suh: torch.Tensor,
    w1_trellis: torch.Tensor,
    w1_svh: torch.Tensor,
    w2_suh: torch.Tensor,
    w2_trellis: torch.Tensor,
    w2_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w2_in: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    output: torch.Tensor,
    clamp_scale: float,
    w1_compiled: MoESmallMW1CompileResult,
    w2_compiled: MoESmallMW2CompileResult,
    token_active_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute the two-kernel fused small-M EXL3 MoE pipeline."""
    if not isinstance(w1_compiled, MoESmallMW1CompileResult):
        raise TypeError(
            "run_moe_small_m requires w1_compiled to be MoESmallMW1CompileResult, "
            f"got {type(w1_compiled).__name__}"
        )
    if not isinstance(w2_compiled, MoESmallMW2CompileResult):
        raise TypeError(
            "run_moe_small_m requires w2_compiled to be MoESmallMW2CompileResult, "
            f"got {type(w2_compiled).__name__}"
        )
    _validate_cuda_tensor(hidden, name="run_moe_small_m hidden", align_bytes=8)
    dev = hidden.device
    for name, tensor, align in (
        ("w1_suh", w1_suh, 8),
        ("w1_trellis", w1_trellis, 16),
        ("w1_svh", w1_svh, 8),
        ("w2_suh", w2_suh, 8),
        ("w2_trellis", w2_trellis, 16),
        ("w2_svh", w2_svh, 8),
        ("topk_ids", topk_ids, 4),
        ("topk_weights", topk_weights, 4),
        ("w2_in", w2_in, 8),
        ("partials", partials, 16),
        ("counters", counters, 4),
        ("output", output, 8),
    ):
        _validate_cuda_tensor(
            tensor, name=f"run_moe_small_m {name}", device=dev, align_bytes=align
        )
    if hidden.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"run_moe_small_m hidden must be fp16 or bf16, got {hidden.dtype}"
        )
    if output.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"run_moe_small_m output must be fp16 or bf16, got {output.dtype}"
        )
    expected_in_dtype = _dtype_from_name(w1_compiled.in_dtype_name)
    expected_out_dtype = _dtype_from_name(w2_compiled.out_dtype_name)
    if hidden.dtype != expected_in_dtype:
        raise TypeError(
            f"run_moe_small_m hidden dtype {hidden.dtype} does not match compiled W1 dtype {expected_in_dtype}"
        )
    if output.dtype != expected_out_dtype:
        raise TypeError(
            f"run_moe_small_m output dtype {output.dtype} does not match compiled W2 dtype {expected_out_dtype}"
        )
    for name, scale in (
        ("w1_suh", w1_suh),
        ("w1_svh", w1_svh),
        ("w2_suh", w2_suh),
        ("w2_svh", w2_svh),
    ):
        if scale.dtype != torch.float16:
            raise TypeError(
                f"run_moe_small_m {name} must be float16, got {scale.dtype}"
            )
    for name, trellis in (("w1_trellis", w1_trellis), ("w2_trellis", w2_trellis)):
        if trellis.dtype not in _TRELLIS_PAYLOAD_DTYPES:
            raise TypeError(
                f"run_moe_small_m {name} must be int16/uint16/int32/uint32, got {trellis.dtype}"
            )
    if topk_ids.dtype != torch.int32:
        raise TypeError(f"run_moe_small_m topk_ids must be int32, got {topk_ids.dtype}")
    if topk_weights.dtype != torch.float32:
        raise TypeError(
            f"run_moe_small_m topk_weights must be float32, got {topk_weights.dtype}"
        )
    if w2_in.dtype != torch.float16:
        raise TypeError(f"run_moe_small_m w2_in must be float16, got {w2_in.dtype}")
    if partials.dtype != torch.float32:
        raise TypeError(
            f"run_moe_small_m partials must be float32, got {partials.dtype}"
        )
    if counters.dtype != torch.uint32:
        raise TypeError(
            f"run_moe_small_m counters must be uint32, got {counters.dtype}"
        )
    if hidden.ndim != 2 or tuple(output.shape) != tuple(hidden.shape):
        raise ValueError(
            f"run_moe_small_m requires matching 2D hidden and output, "
            f"got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
        )
    num_tokens, hidden_size = (int(v) for v in hidden.shape)
    if hidden_size <= 0 or hidden_size % 128 != 0:
        raise ValueError(
            f"run_moe_small_m requires positive hidden_size % 128 == 0, got {hidden_size}"
        )
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != num_tokens
        or int(topk_ids.shape[1]) <= 0
        or tuple(topk_weights.shape) != tuple(topk_ids.shape)
    ):
        raise ValueError(
            f"run_moe_small_m requires matching [T, top_k] topk_ids and topk_weights for T={num_tokens}"
        )
    top_k = int(topk_ids.shape[1])
    num_flat = int(topk_ids.numel())
    if (
        w2_in.ndim != 2
        or int(w2_in.shape[0]) != num_flat
        or int(w2_in.shape[1]) <= 0
        or int(w2_in.shape[1]) % 128 != 0
    ):
        raise ValueError(
            f"run_moe_small_m w2_in must have shape [{num_flat}, I] with positive I % 128 == 0, "
            f"got {tuple(w2_in.shape)}"
        )
    inter_size = int(w2_in.shape[1])
    if (
        w1_compiled.size_k != hidden_size
        or w1_compiled.size_n != inter_size
        or w1_compiled.top_k != top_k
    ):
        raise ValueError(
            f"run_moe_small_m W1 launch shape (K={hidden_size}, N={inter_size}, top_k={top_k}) "
            f"does not match compiled specialization (K={w1_compiled.size_k}, N={w1_compiled.size_n}, "
            f"top_k={w1_compiled.top_k})"
        )
    if (
        w2_compiled.size_k != inter_size
        or w2_compiled.size_n != hidden_size
        or w2_compiled.top_k != top_k
    ):
        raise ValueError(
            f"run_moe_small_m W2 launch shape (K={inter_size}, N={hidden_size}, top_k={top_k}) "
            f"does not match compiled specialization (K={w2_compiled.size_k}, N={w2_compiled.size_n}, "
            f"top_k={w2_compiled.top_k})"
        )
    if w1_suh.ndim != 2 or int(w1_suh.shape[0]) <= 0:
        raise ValueError(
            f"run_moe_small_m w1_suh must have shape [E, {hidden_size}] with E > 0, got {tuple(w1_suh.shape)}"
        )
    num_experts = int(w1_suh.shape[0])
    for name, scale, expected_shape in (
        ("w1_suh", w1_suh, (num_experts, hidden_size)),
        ("w1_svh", w1_svh, (num_experts, inter_size)),
        ("w2_suh", w2_suh, (num_experts, inter_size)),
        ("w2_svh", w2_svh, (num_experts, hidden_size)),
    ):
        if tuple(scale.shape) != expected_shape:
            raise ValueError(
                f"run_moe_small_m {name} must have shape {expected_shape}, got {tuple(scale.shape)}"
            )
    for name, trellis, expert_bytes in (
        ("w1_trellis", w1_trellis, w1_compiled.expert_trellis_bytes),
        ("w2_trellis", w2_trellis, w2_compiled.expert_trellis_bytes),
    ):
        if trellis.ndim < 1 or int(trellis.shape[0]) != num_experts:
            raise ValueError(
                f"run_moe_small_m {name} must have leading expert dim E={num_experts}, "
                f"got {tuple(trellis.shape)}"
            )
        expected_bytes = num_experts * expert_bytes
        actual_bytes = int(trellis.numel()) * int(trellis.element_size())
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"run_moe_small_m {name} has {actual_bytes} bytes, expected {expected_bytes} bytes "
                f"for E={num_experts}"
            )
    required_partials = num_flat * w2_compiled.split_k * hidden_size
    if partials.numel() < required_partials:
        raise ValueError(
            f"run_moe_small_m partials needs >= {required_partials} elements "
            f"(num_flat={num_flat}, split_k={w2_compiled.split_k}, H={hidden_size}), "
            f"got {partials.numel()}"
        )
    min_counters = num_tokens * (hidden_size // 128)
    if counters.numel() < min_counters:
        raise ValueError(
            f"run_moe_small_m counters needs >= {min_counters} elements, got {counters.numel()}"
        )
    cs = float(clamp_scale)
    if not math.isfinite(cs) or cs <= 0.0:
        raise ValueError(
            f"clamp_scale must be finite and positive, got {clamp_scale!r}"
        )
    if num_tokens == 0 or num_flat == 0:
        return output
    if w2_compiled.use_active_counts:
        if token_active_counts is None:
            raise ValueError(
                "run_moe_small_m requires token_active_counts when w2_compiled.use_active_counts is True"
            )
        _validate_cuda_tensor(
            token_active_counts,
            name="run_moe_small_m token_active_counts",
            device=dev,
            align_bytes=4,
        )
        if token_active_counts.dtype != torch.int32 or token_active_counts.numel() < num_tokens:
            raise ValueError(
                f"run_moe_small_m token_active_counts must be int32 with >= {num_tokens} elements"
            )
        counts_ptr = make_ptr(
            Int32, token_active_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        )
    else:
        counts_ptr = make_ptr(
            Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        )
    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        run_compiled(
            w1_compiled.compiled,
            (
                Int64(hidden.data_ptr()),
                Int64(w1_suh.data_ptr()),
                Int64(w1_trellis.data_ptr()),
                Int64(w1_svh.data_ptr()),
                Int64(w2_suh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int64(w2_in.data_ptr()),
                Int32(num_flat),
                Int32(num_experts),
                Float32(cs),
                Float32(1.0 / cs),
                stream,
            ),
        )
        run_compiled(
            w2_compiled.compiled,
            (
                Int64(w2_in.data_ptr()),
                Int64(w2_trellis.data_ptr()),
                Int64(w2_svh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int64(output.data_ptr()),
                Int64(partials.data_ptr()),
                Int64(counters.data_ptr()),
                counts_ptr,
                Int32(num_flat),
                Int32(num_experts),
                stream,
            ),
        )
        return output


def run_moe_small_m_swiglu(
    *,
    hidden: torch.Tensor,
    w_gate_suh: torch.Tensor,
    w_gate_trellis: torch.Tensor,
    w_gate_svh: torch.Tensor,
    w_up_suh: torch.Tensor,
    w_up_trellis: torch.Tensor,
    w_up_svh: torch.Tensor,
    w_down_suh: torch.Tensor,
    w_down_trellis: torch.Tensor,
    w_down_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w2_in: torch.Tensor,
    partials: torch.Tensor,
    counters: torch.Tensor,
    output: torch.Tensor,
    w13_compiled: MoESmallMSwiGLUW13CompileResult,
    w2_compiled: MoESmallMW2CompileResult,
    w13_partials: torch.Tensor | None = None,
    w13_counters: torch.Tensor | None = None,
    token_active_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute the two-kernel fused small-M SwiGLU EXL3 MoE pipeline."""
    if not isinstance(w13_compiled, MoESmallMSwiGLUW13CompileResult):
        raise TypeError(
            "run_moe_small_m_swiglu requires w13_compiled to be MoESmallMSwiGLUW13CompileResult, "
            f"got {type(w13_compiled).__name__}"
        )
    if not isinstance(w2_compiled, MoESmallMW2CompileResult):
        raise TypeError(
            "run_moe_small_m_swiglu requires w2_compiled to be MoESmallMW2CompileResult, "
            f"got {type(w2_compiled).__name__}"
        )
    _validate_cuda_tensor(hidden, name="run_moe_small_m_swiglu hidden", align_bytes=8)
    dev = hidden.device
    for name, tensor, align in (
        ("w_gate_suh", w_gate_suh, 8),
        ("w_gate_trellis", w_gate_trellis, 16),
        ("w_gate_svh", w_gate_svh, 8),
        ("w_up_suh", w_up_suh, 8),
        ("w_up_trellis", w_up_trellis, 16),
        ("w_up_svh", w_up_svh, 8),
        ("w_down_suh", w_down_suh, 8),
        ("w_down_trellis", w_down_trellis, 16),
        ("w_down_svh", w_down_svh, 8),
        ("topk_ids", topk_ids, 4),
        ("topk_weights", topk_weights, 4),
        ("w2_in", w2_in, 8),
        ("partials", partials, 16),
        ("counters", counters, 4),
        ("output", output, 8),
    ):
        _validate_cuda_tensor(
            tensor, name=f"run_moe_small_m_swiglu {name}", device=dev, align_bytes=align
        )
    expected_in_dtype = _dtype_from_name(w13_compiled.in_dtype_name)
    expected_out_dtype = _dtype_from_name(w2_compiled.out_dtype_name)
    if hidden.dtype != expected_in_dtype:
        raise TypeError(
            f"run_moe_small_m_swiglu hidden dtype {hidden.dtype} != {expected_in_dtype}"
        )
    if output.dtype != expected_out_dtype:
        raise TypeError(
            f"run_moe_small_m_swiglu output dtype {output.dtype} != {expected_out_dtype}"
        )
    for name, scale in (
        ("w_gate_suh", w_gate_suh),
        ("w_gate_svh", w_gate_svh),
        ("w_up_suh", w_up_suh),
        ("w_up_svh", w_up_svh),
        ("w_down_suh", w_down_suh),
        ("w_down_svh", w_down_svh),
    ):
        if scale.dtype != torch.float16:
            raise TypeError(
                f"run_moe_small_m_swiglu {name} must be float16, got {scale.dtype}"
            )
    for name, trellis in (
        ("w_gate_trellis", w_gate_trellis),
        ("w_up_trellis", w_up_trellis),
        ("w_down_trellis", w_down_trellis),
    ):
        if trellis.dtype not in _TRELLIS_PAYLOAD_DTYPES:
            raise TypeError(
                f"run_moe_small_m_swiglu {name} unsupported dtype {trellis.dtype}"
            )
    if topk_ids.dtype != torch.int32 or topk_weights.dtype != torch.float32:
        raise TypeError("run_moe_small_m_swiglu requires int32 topk_ids and float32 topk_weights")
    if w2_in.dtype != torch.float16 or partials.dtype != torch.float32 or counters.dtype != torch.uint32:
        raise TypeError("run_moe_small_m_swiglu requires fp16 w2_in, fp32 partials, uint32 counters")
    if hidden.ndim != 2 or tuple(output.shape) != tuple(hidden.shape):
        raise ValueError(
            f"run_moe_small_m_swiglu requires matching 2D hidden and output, "
            f"got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
        )
    num_tokens, hidden_size = (int(v) for v in hidden.shape)
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != num_tokens
        or int(topk_ids.shape[1]) <= 0
        or tuple(topk_weights.shape) != tuple(topk_ids.shape)
    ):
        raise ValueError(
            f"run_moe_small_m_swiglu requires matching [T, top_k] topk_ids and topk_weights for T={num_tokens}"
        )
    top_k = int(topk_ids.shape[1])
    num_flat = int(topk_ids.numel())
    inter_size = int(w2_in.shape[1])
    if (
        w2_in.ndim != 2
        or int(w2_in.shape[0]) != num_flat
        or inter_size <= 0
        or inter_size % 128 != 0
    ):
        raise ValueError(
            f"run_moe_small_m_swiglu w2_in must have shape [{num_flat}, I] with I % 128 == 0, got {tuple(w2_in.shape)}"
        )
    if (
        w13_compiled.size_k != hidden_size
        or w13_compiled.size_n != inter_size
        or w13_compiled.top_k != top_k
        or w2_compiled.size_k != inter_size
        or w2_compiled.size_n != hidden_size
        or w2_compiled.top_k != top_k
    ):
        raise ValueError(
            f"run_moe_small_m_swiglu shape mismatch: launch (H={hidden_size}, I={inter_size}, K={top_k}) "
            f"vs compiled W13=({w13_compiled.size_k}, {w13_compiled.size_n}, {w13_compiled.top_k}), "
            f"W2=({w2_compiled.size_k}, {w2_compiled.size_n}, {w2_compiled.top_k})"
        )
    if w_gate_suh.ndim != 2 or int(w_gate_suh.shape[0]) <= 0:
        raise ValueError(
            f"run_moe_small_m_swiglu w_gate_suh must be 2D with positive num_experts, got {tuple(w_gate_suh.shape)}"
        )
    num_experts = int(w_gate_suh.shape[0])
    for name, scale, expected_shape in (
        ("w_gate_suh", w_gate_suh, (num_experts, hidden_size)),
        ("w_gate_svh", w_gate_svh, (num_experts, inter_size)),
        ("w_up_suh", w_up_suh, (num_experts, hidden_size)),
        ("w_up_svh", w_up_svh, (num_experts, inter_size)),
        ("w_down_suh", w_down_suh, (num_experts, inter_size)),
        ("w_down_svh", w_down_svh, (num_experts, hidden_size)),
    ):
        if tuple(scale.shape) != expected_shape:
            raise ValueError(
                f"run_moe_small_m_swiglu {name} must have shape {expected_shape}, got {tuple(scale.shape)}"
            )
    for name, trellis, exp_bytes in (
        ("w_gate_trellis", w_gate_trellis, w13_compiled.gate_expert_trellis_bytes),
        ("w_up_trellis", w_up_trellis, w13_compiled.up_expert_trellis_bytes),
        ("w_down_trellis", w_down_trellis, w2_compiled.expert_trellis_bytes),
    ):
        actual_bytes = int(trellis.numel()) * int(trellis.element_size())
        expected_bytes = num_experts * exp_bytes
        if trellis.ndim < 1 or int(trellis.shape[0]) != num_experts or actual_bytes != expected_bytes:
            raise ValueError(
                f"run_moe_small_m_swiglu {name} expected {expected_bytes} bytes for E={num_experts}, got {actual_bytes}"
            )
    w13_part = partials if w13_partials is None else w13_partials
    w13_cnt = counters if w13_counters is None else w13_counters
    _validate_cuda_tensor(w13_part, name="run_moe_small_m_swiglu w13_partials", device=dev, align_bytes=16)
    _validate_cuda_tensor(w13_cnt, name="run_moe_small_m_swiglu w13_counters", device=dev, align_bytes=4)
    req_w13_part = w13_compiled.required_partials_elements(num_flat)
    if w13_part.dtype != torch.float32 or w13_part.numel() < req_w13_part:
        raise ValueError(
            f"run_moe_small_m_swiglu w13_partials needs >= {req_w13_part} float32 elements, got {w13_part.numel()}"
        )
    req_w13_cnt = num_flat * (inter_size // 128) if w13_compiled.split_k > 1 else 1
    if w13_cnt.dtype != torch.uint32 or w13_cnt.numel() < req_w13_cnt:
        raise ValueError(
            f"run_moe_small_m_swiglu w13_counters needs >= {req_w13_cnt} uint32 elements, got {w13_cnt.numel()}"
        )
    required_partials = num_flat * w2_compiled.split_k * hidden_size
    if partials.numel() < required_partials:
        raise ValueError(
            f"run_moe_small_m_swiglu partials needs >= {required_partials} elements, got {partials.numel()}"
        )
    min_counters = num_tokens * (hidden_size // 128)
    if counters.numel() < min_counters:
        raise ValueError(
            f"run_moe_small_m_swiglu counters needs >= {min_counters} elements, got {counters.numel()}"
        )
    if w2_compiled.use_active_counts:
        if token_active_counts is None:
            raise ValueError(
                "run_moe_small_m_swiglu requires token_active_counts when w2_compiled.use_active_counts is True"
            )
        _validate_cuda_tensor(
            token_active_counts,
            name="run_moe_small_m_swiglu token_active_counts",
            device=dev,
            align_bytes=4,
        )
        if token_active_counts.dtype != torch.int32 or token_active_counts.numel() < num_tokens:
            raise ValueError(
                f"run_moe_small_m_swiglu token_active_counts must be int32 with >= {num_tokens} elements"
            )
        counts_ptr = make_ptr(
            Int32, token_active_counts.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        )
    else:
        counts_ptr = make_ptr(
            Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        )
    if num_tokens == 0 or num_flat == 0:
        return output
    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        run_compiled(
            w13_compiled.compiled,
            (
                Int64(hidden.data_ptr()),
                Int64(w_gate_suh.data_ptr()),
                Int64(w_gate_trellis.data_ptr()),
                Int64(w_gate_svh.data_ptr()),
                Int64(w_up_suh.data_ptr()),
                Int64(w_up_trellis.data_ptr()),
                Int64(w_up_svh.data_ptr()),
                Int64(w_down_suh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int64(w2_in.data_ptr()),
                Int64(w13_part.data_ptr()),
                Int64(w13_cnt.data_ptr()),
                Int32(num_flat),
                Int32(num_experts),
                stream,
            ),
        )
        run_compiled(
            w2_compiled.compiled,
            (
                Int64(w2_in.data_ptr()),
                Int64(w_down_trellis.data_ptr()),
                Int64(w_down_svh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    topk_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int64(output.data_ptr()),
                Int64(partials.data_ptr()),
                Int64(counters.data_ptr()),
                counts_ptr,
                Int32(num_flat),
                Int32(num_experts),
                stream,
            ),
        )
        return output


__all__ = [
    "EXL3MoESmallMSwiGLUW13BridgeKernel",
    "EXL3MoESmallMW1BridgeKernel",
    "EXL3MoESmallMW2ReduceKernel",
    "MoESmallMSwiGLUW13CompileResult",
    "MoESmallMW1CompileResult",
    "MoESmallMW2CompileResult",
    "choose_moe_small_m_schedule",
    "choose_moe_small_m_swiglu_schedule",
    "compile_moe_small_m_swiglu_w13_bridge",
    "compile_moe_small_m_w1_bridge",
    "compile_moe_small_m_w2_reduce",
    "get_moe_small_m_counters",
    "moe_small_m_swiglu_w13_partials_elements",
    "moe_small_m_swiglu_w13_shared_memory_bytes",
    "moe_small_m_w1_shared_memory_bytes",
    "moe_small_m_w2_shared_memory_bytes",
    "run_moe_small_m",
    "run_moe_small_m_swiglu",
]
