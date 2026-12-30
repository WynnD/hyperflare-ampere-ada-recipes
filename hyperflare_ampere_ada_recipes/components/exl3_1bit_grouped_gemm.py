# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone Ampere/Ada EXL3 MUL1 grouped-by-expert Tensor Core GEMM (1..6 bpw).

Implements ``EXL3Mul1GroupedGemmKernel`` matching the exact
``pack_topk_routes_by_expert(..., moe_block_size=32)`` route-packing contract
across all nine EXL3 MUL1 bitrates ``(1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)``:
- Tile shape ``BM=32, BN=128, BK=64`` (4 warps: 1 M-warp x 4 N-warps, each
  warp computing 32 M-rows x 32 N-cols = 2 N-tiles, 16 accumulator registers
  per thread).
- 2-stage ``cp.async.cg.shared.global`` pipeline for both XOR-swizzled FP16
  activations and packed MUL1 trellis weights (``10.125..20.125 KiB`` SMEM
  across ``1..6`` bpw = 4..8 CTAs/SM on SM86/SM89) with precomputed B-load
  coordinates and register-cached A row pointers across K-chunks.
- Bank-conflict-free ``ldmatrix.sync.aligned.m8n8.x4.shared.b16`` activation
  loads feeding native FP16-accumulating
  ``mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`` Tensor Cores (note:
  IEEE-754 FP16 accumulation overflows to +-Inf above ``65504.0`` and can
  produce NaN, so inputs must be magnitude-bounded) with per-8-row dead M-group
  skipping via ``vote.sync.ballot.b32``.
- 2D hardware-scheduled CTA grid ``(n_blocks, min(max_m_blocks, 65535))`` so
  uneven sparse expert blocks load-balance across SMs without persistent-CTA
  tail skew, and a single-pass 8 KiB ``[32, 128]`` FP16 shared-memory epilogue
  with coalesced 128-bit global stores.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    shared_ptr_to_u32,
)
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

from .exl3_dequant_gemm import _st_global_v4_u32
from .exl3_small_m_gemv import (
    _funnel256,
    _is_half_bit_mul1,
    _mul1_half_bits,
    _normalize_mul1_bits,
    _packed_dequant_mul1_to_half2x4,
    _trellis256_lane_geom_bits,
)

_BM = 32
_BN = 128
_BK = 64
_WARPS = 4
_MAX_GRID_Y = 65535
_MUL1_GROUPED_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
_STAGE_A_U32 = _BM * (_BK // 2)  # 32 * 32 = 1024 uint32 = 4096 bytes
_EPILOGUE_F16_SMEM_U32 = _BM * (_BN // 2)  # 32 * 64 = 2048 uint32 = 8192 bytes


@dsl_user_op
def _f16_mma_rhs_fragments_as_mma_a_m16n8k16_f16(
    d0: Uint32,
    d1: Uint32,
    b0_0: Uint32,
    b1_0: Uint32,
    b0_1: Uint32,
    b1_1: Uint32,
    a0: Uint32,
    a1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """FP16-accumulating MMA (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(b0_0).ir_value(loc=loc, ip=ip),
            Uint32(b1_0).ir_value(loc=loc, ip=ip),
            Uint32(b0_1).ir_value(loc=loc, ip=ip),
            Uint32(b1_1).ir_value(loc=loc, ip=ip),
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(d0).ir_value(loc=loc, ip=ip),
            Uint32(d1).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
        {$0, $1},
        {$2, $3, $4, $5},
        {$6, $7},
        {$8, $9};
        """,
        "=r,=r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    r1 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    return Uint32(r0), Uint32(r1)


@dsl_user_op
def _ldmatrix_x4(addr: Int32, *, loc=None, ip=None):
    """Warp-wide ``ldmatrix.sync.aligned.m8n8.x4.shared.b16`` loading four 8x8 fp16 fragments."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_half2_split_rows(
    addr_r0: Int32, addr_r1: Int32, packed_half2: Uint32, *, loc=None, ip=None
):
    """Unpack a packed half2 register and store lo to ``addr_r0`` and hi to ``addr_r1``."""
    llvm.inline_asm(
        None,
        [
            Int32(addr_r0).ir_value(loc=loc, ip=ip),
            Int32(addr_r1).ir_value(loc=loc, ip=ip),
            Uint32(packed_half2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            st.shared.b16 [$0], h0;
            st.shared.b16 [$1], h1;
        }
        """,
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None):
    """Emit a 128-bit shared memory load of four uint32 registers."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ballot_sync_i32(pred_i32: Int32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide ballot over ``pred_i32 != 0`` across all 32 lanes."""
    res = llvm.inline_asm(
        T.i32(),
        [Int32(pred_i32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p;
            setp.ne.s32 p, $1, 0;
            vote.sync.ballot.b32 $0, p, 0xffffffff;
        }
        """,
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dataclass(frozen=True)
class Mul1GroupedGemmCompileResult:
    """Compiled EXL3 MUL1 grouped-by-expert GEMM kernel paired with static shape metadata."""

    compiled: object
    size_k: int
    size_n: int
    num_experts: int
    max_m_blocks: int
    bits: int | float = 1
    half_bits: int = 2


OneBitGroupedGemmCompileResult = Mul1GroupedGemmCompileResult


class EXL3Mul1GroupedGemmKernel:
    """Grouped-by-expert EXL3 MUL1 Tensor Core GEMM (``BM=32, BN=128, BK=64``) for 1..6 bpw."""

    def __init__(
        self,
        *,
        size_k: int,
        size_n: int,
        num_experts: int,
        max_m_blocks: int,
        bits: int | float = 1,
        max_persistent_ctas: int | None = None,
    ) -> None:
        del max_persistent_ctas
        if size_k <= 0 or size_k % _BK != 0:
            raise ValueError(f"size_k must be a positive multiple of {_BK}, got {size_k}")
        if size_n <= 0 or size_n % _BN != 0:
            raise ValueError(f"size_n must be a positive multiple of {_BN}, got {size_n}")
        if num_experts <= 0 or max_m_blocks <= 0:
            raise ValueError(
                f"num_experts ({num_experts}) and max_m_blocks ({max_m_blocks}) must be positive"
            )
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.num_experts = int(num_experts)
        self.max_m_blocks = int(max_m_blocks)
        self.bits = _normalize_mul1_bits(bits)
        self.half_bits = _mul1_half_bits(self.bits)
        self.is_half_bit = _is_half_bit_mul1(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.block8_u32 = 8 * self.tile_u32
        self.block8_v4 = self.block8_u32 // 4
        self.stage_b_u32 = 4 * self.block8_u32
        self.stage_b_v4 = self.stage_b_u32 // 4
        self.mainloop_smem_u32 = 2 * (_STAGE_A_U32 + self.stage_b_u32)
        self.union_smem_u32 = max(self.mainloop_smem_u32, _EPILOGUE_F16_SMEM_U32)
        self.k_chunks = self.size_k // _BK
        self.k_tiles = self.size_k // 16
        self.n_tiles = self.size_n // 16
        self.n_blocks = self.size_n // _BN
        self.grid_y = min(self.max_m_blocks, _MAX_GRID_Y)
        self.shared_memory_bytes = (self.union_smem_u32 + _BM) * 4

    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        b_ptr: Int64,
        c_ptr: Int64,
        sorted_idx_ptr: cute.Pointer,
        expert_ids_ptr: cute.Pointer,
        num_post_ptr: cute.Pointer,
        num_valid_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_ptr,
            b_ptr,
            c_ptr,
            sorted_idx_ptr,
            expert_ids_ptr,
            num_post_ptr,
            num_valid_rows,
        ).launch(
            grid=(self.n_blocks, self.grid_y, 1),
            block=(_WARPS * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _load_stage(
        self,
        smem_a_stage: Int32,
        smem_b_stage: Int32,
        a_base_0: Int64,
        a_base_1: Int64,
        a_valid_0: Int32,
        a_valid_1: Int32,
        b_expert_n_base: Int64,
        k_chunk: Int32,
        a_smem_off_0: Int32,
        b_k_0: Int32,
        b_v_0: Int32,
        b_k_1: Int32,
        b_v_1: Int32,
        b_k_2: Int32,
        b_v_2: Int32,
        tid: Int32,
        k_tile_stride_bytes: Int64,
    ):
        k_byte_off = Int64(k_chunk) * Int64(_BK * 2)

        # Load A tile: 32 rows x 64 fp16 (128B/row) = 256 x 16B transfers (2 per thread).
        # Row a_row_id + 16 shares the same low 3 bits as a_row_id, so the XOR swizzle matches.
        if a_valid_0 != Int32(0):
            cp_async4_shared_global(smem_a_stage + a_smem_off_0, a_base_0 + k_byte_off)
        else:
            st_shared_u32(smem_a_stage + a_smem_off_0 + Int32(0), Uint32(0))
            st_shared_u32(smem_a_stage + a_smem_off_0 + Int32(4), Uint32(0))
            st_shared_u32(smem_a_stage + a_smem_off_0 + Int32(8), Uint32(0))
            st_shared_u32(smem_a_stage + a_smem_off_0 + Int32(12), Uint32(0))

        a_smem_off_1 = a_smem_off_0 + Int32(16 * 128)
        if a_valid_1 != Int32(0):
            cp_async4_shared_global(smem_a_stage + a_smem_off_1, a_base_1 + k_byte_off)
        else:
            st_shared_u32(smem_a_stage + a_smem_off_1 + Int32(0), Uint32(0))
            st_shared_u32(smem_a_stage + a_smem_off_1 + Int32(4), Uint32(0))
            st_shared_u32(smem_a_stage + a_smem_off_1 + Int32(8), Uint32(0))
            st_shared_u32(smem_a_stage + a_smem_off_1 + Int32(12), Uint32(0))

        # Load B tile: 4 k16 rows x 8 N-tiles x tile_u32 u32 = stage_b_v4 x 16B transfers (64..384).
        kt_base = k_chunk * Int32(4)
        if cutlass.const_expr(self.stage_b_v4 >= 128):
            cp_async4_shared_global(
                smem_b_stage + tid * Int32(16),
                b_expert_n_base
                + Int64(kt_base + b_k_0) * k_tile_stride_bytes
                + Int64(b_v_0 * Int32(16)),
            )
        else:
            if tid < Int32(self.stage_b_v4):
                cp_async4_shared_global(
                    smem_b_stage + tid * Int32(16),
                    b_expert_n_base
                    + Int64(kt_base + b_k_0) * k_tile_stride_bytes
                    + Int64(b_v_0 * Int32(16)),
                )

        if cutlass.const_expr(self.stage_b_v4 > 128):
            v1 = tid + Int32(128)
            if cutlass.const_expr(self.stage_b_v4 >= 256):
                cp_async4_shared_global(
                    smem_b_stage + v1 * Int32(16),
                    b_expert_n_base
                    + Int64(kt_base + b_k_1) * k_tile_stride_bytes
                    + Int64(b_v_1 * Int32(16)),
                )
            else:
                if v1 < Int32(self.stage_b_v4):
                    cp_async4_shared_global(
                        smem_b_stage + v1 * Int32(16),
                        b_expert_n_base
                        + Int64(kt_base + b_k_1) * k_tile_stride_bytes
                        + Int64(b_v_1 * Int32(16)),
                    )

        if cutlass.const_expr(self.stage_b_v4 > 256):
            v2 = tid + Int32(256)
            if cutlass.const_expr(self.stage_b_v4 >= 384):
                cp_async4_shared_global(
                    smem_b_stage + v2 * Int32(16),
                    b_expert_n_base
                    + Int64(kt_base + b_k_2) * k_tile_stride_bytes
                    + Int64(b_v_2 * Int32(16)),
                )
            else:
                if v2 < Int32(self.stage_b_v4):
                    cp_async4_shared_global(
                        smem_b_stage + v2 * Int32(16),
                        b_expert_n_base
                        + Int64(kt_base + b_k_2) * k_tile_stride_bytes
                        + Int64(b_v_2 * Int32(16)),
                    )

    @cute.jit
    def _run_m_block(
        self,
        m_block: Int32,
        n_block: Int32,
        tid_i: Int32,
        warp_n: Int32,
        lane: Int32,
        gid: Int32,
        t4: Int32,
        a_row_id: Int32,
        a_smem_off_0: Int32,
        a_vec_byte_off: Int64,
        a_row_stride_bytes: Int64,
        b_k_0: Int32,
        b_v_0: Int32,
        b_k_1: Int32,
        b_v_1: Int32,
        b_k_2: Int32,
        b_v_2: Int32,
        ldm_row_0: Int32,
        ldm_row_2: Int32,
        ldm_khalf: Int32,
        smem_base: Int32,
        smem_a_base: Int32,
        smem_b_base: Int32,
        stage_a_bytes: Int32,
        stage_b_bytes: Int32,
        k_tile_stride_bytes: Int64,
        expert_stride_bytes: Int64,
        a_ptr: Int64,
        b_ptr: Int64,
        c_ptr: Int64,
        sorted_idx_ptr: cute.Pointer,
        expert_ids_ptr: cute.Pointer,
        smem_rows: cute.Tensor,
        num_valid_rows: Int32,
    ):
        expert_id = expert_ids_ptr[Int64(m_block)]
        if (expert_id >= Int32(0)) & (expert_id < Int32(self.num_experts)):
            if tid_i < Int32(_BM):
                smem_rows[tid_i] = sorted_idx_ptr[
                    Int64(m_block) * Int64(_BM) + Int64(tid_i)
                ]
            cute.arch.sync_threads()

            # Warp-uniform activity mask across the 32 rows of this M-block.
            lane_row = smem_rows[lane]
            lane_valid = (
                Int32(1)
                if ((lane_row >= Int32(0)) & (lane_row < num_valid_rows))
                else Int32(0)
            )
            valid_mask = _ballot_sync_i32(lane_valid)
            if valid_mask != Uint32(0):
                m0_act = (valid_mask & Uint32(0x000000FF)) != Uint32(0)
                m1_act = (valid_mask & Uint32(0x0000FF00)) != Uint32(0)
                m2_act = (valid_mask & Uint32(0x00FF0000)) != Uint32(0)
                m3_act = (valid_mask & Uint32(0xFF000000)) != Uint32(0)
                m01_act = m0_act | m1_act
                m23_act = m2_act | m3_act

                r0 = smem_rows[a_row_id]
                r1 = smem_rows[a_row_id + Int32(16)]
                a_valid_0 = (
                    Int32(1) if ((r0 >= Int32(0)) & (r0 < num_valid_rows)) else Int32(0)
                )
                a_valid_1 = (
                    Int32(1) if ((r1 >= Int32(0)) & (r1 < num_valid_rows)) else Int32(0)
                )
                a_base_0 = a_ptr + Int64(r0) * a_row_stride_bytes + a_vec_byte_off
                a_base_1 = a_ptr + Int64(r1) * a_row_stride_bytes + a_vec_byte_off

                b_expert_n_base = (
                    b_ptr
                    + Int64(expert_id) * expert_stride_bytes
                    + Int64(n_block) * Int64(self.block8_u32 * 4)
                )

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
                    s2_hi = s2 + Int32(4 * int(self.bits))
                elif cutlass.const_expr(self.bits == 5):
                    ib0, ib1, sb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
                    ia0, ia1, sa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
                else:
                    i0, i2, s2, delta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
                    i1 = i0 + Int32(1)
                    i1 = i1 - Int32(self.tile_u32) * (
                        i1 >= Int32(self.tile_u32)
                    ).to(Int32)

                # 4 M-groups (32 rows) x 2 N-tiles (32 cols) x 2 half2 = 16 regs/thread.
                acc0 = cute.make_rmem_tensor((2, 2), Uint32)
                acc1 = cute.make_rmem_tensor((2, 2), Uint32)
                acc2 = cute.make_rmem_tensor((2, 2), Uint32)
                acc3 = cute.make_rmem_tensor((2, 2), Uint32)
                for jj in cutlass.range_constexpr(2):
                    acc0[jj, 0] = Uint32(0)
                    acc0[jj, 1] = Uint32(0)
                    acc1[jj, 0] = Uint32(0)
                    acc1[jj, 1] = Uint32(0)
                    acc2[jj, 0] = Uint32(0)
                    acc2[jj, 1] = Uint32(0)
                    acc3[jj, 0] = Uint32(0)
                    acc3[jj, 1] = Uint32(0)

                # Prime stage 0.
                self._load_stage(
                    smem_a_base,
                    smem_b_base,
                    a_base_0,
                    a_base_1,
                    a_valid_0,
                    a_valid_1,
                    b_expert_n_base,
                    Int32(0),
                    a_smem_off_0,
                    b_k_0,
                    b_v_0,
                    b_k_1,
                    b_v_1,
                    b_k_2,
                    b_v_2,
                    tid_i,
                    k_tile_stride_bytes,
                )
                cute.arch.cp_async_commit_group()

                stage = Int32(0)
                kc = Int32(0)
                while kc < Int32(self.k_chunks):
                    next_stage = stage ^ Int32(1)
                    if kc + Int32(1) < Int32(self.k_chunks):
                        self._load_stage(
                            smem_a_base + next_stage * stage_a_bytes,
                            smem_b_base + next_stage * stage_b_bytes,
                            a_base_0,
                            a_base_1,
                            a_valid_0,
                            a_valid_1,
                            b_expert_n_base,
                            kc + Int32(1),
                            a_smem_off_0,
                            b_k_0,
                            b_v_0,
                            b_k_1,
                            b_v_1,
                            b_k_2,
                            b_v_2,
                            tid_i,
                            k_tile_stride_bytes,
                        )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    cur_a = smem_a_base + stage * stage_a_bytes
                    cur_b = smem_b_base + stage * stage_b_bytes

                    for k_sub in cutlass.range_constexpr(4):
                        k_vec = Int32(k_sub * 2) + ldm_khalf
                        a0_0 = Uint32(0)
                        a1_0 = Uint32(0)
                        a0_1 = Uint32(0)
                        a1_1 = Uint32(0)
                        if m01_act:
                            sw0 = k_vec ^ (ldm_row_0 & Int32(7))
                            a0_0, a1_0, a0_1, a1_1 = _ldmatrix_x4(
                                cur_a + (ldm_row_0 * Int32(8) + sw0) * Int32(16)
                            )

                        a0_2 = Uint32(0)
                        a1_2 = Uint32(0)
                        a0_3 = Uint32(0)
                        a1_3 = Uint32(0)
                        if m23_act:
                            sw2 = k_vec ^ (ldm_row_2 & Int32(7))
                            a0_2, a1_2, a0_3, a1_3 = _ldmatrix_x4(
                                cur_a + (ldm_row_2 * Int32(8) + sw2) * Int32(16)
                            )

                        b_row_base = cur_b + Int32(k_sub * self.block8_u32 * 4)
                        for jj in cutlass.range_constexpr(2):
                            tile_idx_n = warp_n * Int32(2) + Int32(jj)
                            t_s_base = b_row_base + tile_idx_n * Int32(
                                self.tile_u32 * 4
                            )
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
                                wb = _funnel256(va, vb, s2_hi)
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
                                o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(
                                    wa, wb, 5
                                )
                            else:
                                z0 = ld_shared_u32(t_s_base + i0 * Int32(4))
                                z1 = ld_shared_u32(t_s_base + i1 * Int32(4))
                                z2 = ld_shared_u32(t_s_base + i2 * Int32(4))
                                wa, wb = trellis_align_stream_u32x2(
                                    z0, z1, z2, s2, delta
                                )
                                o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(
                                    wa, wb, 6
                                )

                            if m0_act:
                                d0, d1 = _f16_mma_rhs_fragments_as_mma_a_m16n8k16_f16(
                                    acc0[jj, 0],
                                    acc0[jj, 1],
                                    o0,
                                    o2,
                                    o1,
                                    o3,
                                    a0_0,
                                    a1_0,
                                )
                                acc0[jj, 0], acc0[jj, 1] = d0, d1

                            if m1_act:
                                e0, e1 = _f16_mma_rhs_fragments_as_mma_a_m16n8k16_f16(
                                    acc1[jj, 0],
                                    acc1[jj, 1],
                                    o0,
                                    o2,
                                    o1,
                                    o3,
                                    a0_1,
                                    a1_1,
                                )
                                acc1[jj, 0], acc1[jj, 1] = e0, e1

                            if m2_act:
                                f0, f1 = _f16_mma_rhs_fragments_as_mma_a_m16n8k16_f16(
                                    acc2[jj, 0],
                                    acc2[jj, 1],
                                    o0,
                                    o2,
                                    o1,
                                    o3,
                                    a0_2,
                                    a1_2,
                                )
                                acc2[jj, 0], acc2[jj, 1] = f0, f1

                            if m3_act:
                                g0, g1 = _f16_mma_rhs_fragments_as_mma_a_m16n8k16_f16(
                                    acc3[jj, 0],
                                    acc3[jj, 1],
                                    o0,
                                    o2,
                                    o1,
                                    o3,
                                    a0_3,
                                    a1_3,
                                )
                                acc3[jj, 0], acc3[jj, 1] = g0, g1

                    cute.arch.sync_threads()
                    stage = next_stage
                    kc = kc + Int32(1)

                # Single-pass [32, 128] FP16 epilogue reusing smem_union (8 KiB <= mainloop).
                m0 = t4 * Int32(2)
                m1 = m0 + Int32(1)
                warp_col_base = warp_n * Int32(32)
                for jj in cutlass.range_constexpr(2):
                    c_lo = warp_col_base + Int32(jj * 16) + gid
                    c_hi = c_lo + Int32(8)
                    if m0_act:
                        _st_shared_half2_split_rows(
                            smem_base + (m0 * Int32(_BN) + c_lo) * Int32(2),
                            smem_base + (m1 * Int32(_BN) + c_lo) * Int32(2),
                            acc0[jj, 0],
                        )
                        _st_shared_half2_split_rows(
                            smem_base + (m0 * Int32(_BN) + c_hi) * Int32(2),
                            smem_base + (m1 * Int32(_BN) + c_hi) * Int32(2),
                            acc0[jj, 1],
                        )
                    if m1_act:
                        _st_shared_half2_split_rows(
                            smem_base + ((m0 + Int32(8)) * Int32(_BN) + c_lo) * Int32(2),
                            smem_base + ((m1 + Int32(8)) * Int32(_BN) + c_lo) * Int32(2),
                            acc1[jj, 0],
                        )
                        _st_shared_half2_split_rows(
                            smem_base + ((m0 + Int32(8)) * Int32(_BN) + c_hi) * Int32(2),
                            smem_base + ((m1 + Int32(8)) * Int32(_BN) + c_hi) * Int32(2),
                            acc1[jj, 1],
                        )
                    if m2_act:
                        _st_shared_half2_split_rows(
                            smem_base + ((m0 + Int32(16)) * Int32(_BN) + c_lo) * Int32(2),
                            smem_base + ((m1 + Int32(16)) * Int32(_BN) + c_lo) * Int32(2),
                            acc2[jj, 0],
                        )
                        _st_shared_half2_split_rows(
                            smem_base + ((m0 + Int32(16)) * Int32(_BN) + c_hi) * Int32(2),
                            smem_base + ((m1 + Int32(16)) * Int32(_BN) + c_hi) * Int32(2),
                            acc2[jj, 1],
                        )
                    if m3_act:
                        _st_shared_half2_split_rows(
                            smem_base + ((m0 + Int32(24)) * Int32(_BN) + c_lo) * Int32(2),
                            smem_base + ((m1 + Int32(24)) * Int32(_BN) + c_lo) * Int32(2),
                            acc3[jj, 0],
                        )
                        _st_shared_half2_split_rows(
                            smem_base + ((m0 + Int32(24)) * Int32(_BN) + c_hi) * Int32(2),
                            smem_base + ((m1 + Int32(24)) * Int32(_BN) + c_hi) * Int32(2),
                            acc3[jj, 1],
                        )

                cute.arch.sync_threads()

                # 16 threads per row (16 x 16B = 256B = 128 fp16 cols) x 4 rows/thread.
                e_row_base = tid_i >> Int32(4)
                e_vec = tid_i & Int32(15)
                col_n_base = n_block * Int32(_BN)
                vec_byte_off = e_vec * Int32(16)
                for r_it in cutlass.range_constexpr(4):
                    row_local = Int32(r_it * 8) + e_row_base
                    out_row_idx = smem_rows[row_local]
                    if (out_row_idx >= Int32(0)) & (out_row_idx < num_valid_rows):
                        v0, v1, v2, v3 = _ld_shared_v4_u32(
                            smem_base + row_local * Int32(_BN * 2) + vec_byte_off
                        )
                        row_gmem = (
                            c_ptr
                            + (
                                Int64(out_row_idx) * Int64(self.size_n)
                                + Int64(col_n_base)
                            )
                            * Int64(2)
                            + Int64(vec_byte_off)
                        )
                        _st_global_v4_u32(row_gmem, v0, v1, v2, v3)

    @cute.kernel
    def kernel(
        self,
        a_ptr: Int64,
        b_ptr: Int64,
        c_ptr: Int64,
        sorted_idx_ptr: cute.Pointer,
        expert_ids_ptr: cute.Pointer,
        num_post_ptr: cute.Pointer,
        num_valid_rows: Int32,
    ):
        n_block_u, m_block_u, _ = cute.arch.block_idx()
        num_active_blocks = (num_post_ptr[Int64(0)] + Int32(_BM - 1)) >> Int32(5)
        if num_active_blocks > Int32(self.max_m_blocks):
            num_active_blocks = Int32(self.max_m_blocks)

        m_block = Int32(m_block_u)
        if m_block < num_active_blocks:
            n_block = Int32(n_block_u)
            tid, _, _ = cute.arch.thread_idx()
            tid_i = Int32(tid)

            smem = cutlass.memory.SmemAllocator()
            smem_union = smem.allocate_tensor(
                Uint32, cute.make_layout((self.union_smem_u32,)), byte_alignment=16
            )
            smem_rows = smem.allocate_tensor(
                Int32, cute.make_layout((_BM,)), byte_alignment=16
            )

            warp_n = tid_i >> Int32(5)
            lane = tid_i & Int32(31)
            gid = lane >> Int32(2)
            t4 = lane & Int32(3)

            a_row_id = tid_i >> Int32(3)
            a_vec_id = tid_i & Int32(7)
            a_swiz_0 = a_vec_id ^ (a_row_id & Int32(7))
            a_smem_off_0 = (a_row_id * Int32(8) + a_swiz_0) * Int32(16)

            b_k_0 = tid_i // Int32(self.block8_v4)
            b_v_0 = tid_i - b_k_0 * Int32(self.block8_v4)
            b_k_1 = Int32(0)
            b_v_1 = Int32(0)
            if cutlass.const_expr(self.stage_b_v4 > 128):
                b_k_1 = (tid_i + Int32(128)) // Int32(self.block8_v4)
                b_v_1 = (tid_i + Int32(128)) - b_k_1 * Int32(self.block8_v4)
            b_k_2 = Int32(0)
            b_v_2 = Int32(0)
            if cutlass.const_expr(self.stage_b_v4 > 256):
                b_k_2 = (tid_i + Int32(256)) // Int32(self.block8_v4)
                b_v_2 = (tid_i + Int32(256)) - b_k_2 * Int32(self.block8_v4)

            ldm_row_0 = ((lane >> Int32(4)) * Int32(8)) + (lane & Int32(7))
            ldm_row_2 = ldm_row_0 + Int32(16)
            ldm_khalf = (lane >> Int32(3)) & Int32(1)

            smem_base = shared_ptr_to_u32(smem_union.iterator)
            stage_a_bytes = Int32(_STAGE_A_U32 * 4)
            stage_b_bytes = Int32(self.stage_b_u32 * 4)
            smem_a_base = smem_base
            smem_b_base = smem_base + Int32(2) * stage_a_bytes

            k_tile_stride_bytes = Int64(self.n_tiles) * Int64(self.tile_u32 * 4)
            expert_stride_bytes = Int64(self.k_tiles) * k_tile_stride_bytes
            a_row_stride_bytes = Int64(self.size_k) * Int64(2)
            a_vec_byte_off = Int64(a_vec_id * 16)

            if cutlass.const_expr(self.max_m_blocks <= _MAX_GRID_Y):
                self._run_m_block(
                    m_block,
                    n_block,
                    tid_i,
                    warp_n,
                    lane,
                    gid,
                    t4,
                    a_row_id,
                    a_smem_off_0,
                    a_vec_byte_off,
                    a_row_stride_bytes,
                    b_k_0,
                    b_v_0,
                    b_k_1,
                    b_v_1,
                    b_k_2,
                    b_v_2,
                    ldm_row_0,
                    ldm_row_2,
                    ldm_khalf,
                    smem_base,
                    smem_a_base,
                    smem_b_base,
                    stage_a_bytes,
                    stage_b_bytes,
                    k_tile_stride_bytes,
                    expert_stride_bytes,
                    a_ptr,
                    b_ptr,
                    c_ptr,
                    sorted_idx_ptr,
                    expert_ids_ptr,
                    smem_rows,
                    num_valid_rows,
                )
            else:
                while m_block < num_active_blocks:
                    self._run_m_block(
                        m_block,
                        n_block,
                        tid_i,
                        warp_n,
                        lane,
                        gid,
                        t4,
                        a_row_id,
                        a_smem_off_0,
                        a_vec_byte_off,
                        a_row_stride_bytes,
                        b_k_0,
                        b_v_0,
                        b_k_1,
                        b_v_1,
                        b_k_2,
                        b_v_2,
                        ldm_row_0,
                        ldm_row_2,
                        ldm_khalf,
                        smem_base,
                        smem_a_base,
                        smem_b_base,
                        stage_a_bytes,
                        stage_b_bytes,
                        k_tile_stride_bytes,
                        expert_stride_bytes,
                        a_ptr,
                        b_ptr,
                        c_ptr,
                        sorted_idx_ptr,
                        expert_ids_ptr,
                        smem_rows,
                        num_valid_rows,
                    )
                    cute.arch.sync_threads()
                    m_block = m_block + Int32(self.grid_y)


EXL3OneBitGroupedGemmKernel = EXL3Mul1GroupedGemmKernel


@program_cache(scope="preparation")
def compile_exl3_mul1_grouped_gemm(
    size_k: int,
    size_n: int,
    num_experts: int,
    max_m_blocks: int,
    bits: int | float,
    device_index: int,
    sms: int | None = None,
) -> Mul1GroupedGemmCompileResult:
    """Compile and cache ``EXL3Mul1GroupedGemmKernel`` for one static shape and bitrate."""
    del sms
    canon_bits = _normalize_mul1_bits(bits)
    kernel = EXL3Mul1GroupedGemmKernel(
        size_k=size_k,
        size_n=size_n,
        num_experts=num_experts,
        max_m_blocks=max_m_blocks,
        bits=canon_bits,
    )
    cache_key = (
        int(size_k),
        int(size_n),
        int(num_experts),
        int(max_m_blocks),
        canon_bits,
        int(device_index),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    p_i32 = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with torch.cuda.device(int(device_index)):
        compiled = compile_cute(
            kernel,
            Int64(16),
            Int64(16),
            Int64(16),
            p_i32,
            p_i32,
            p_i32,
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.exl3_mul1_grouped_gemm",
                2,
                (
                    int(size_k),
                    int(size_n),
                    int(num_experts),
                    int(max_m_blocks),
                    str(canon_bits),
                ),
            ),
        )
    result = Mul1GroupedGemmCompileResult(
        compiled=compiled,
        size_k=int(size_k),
        size_n=int(size_n),
        num_experts=int(num_experts),
        max_m_blocks=int(max_m_blocks),
        bits=canon_bits,
        half_bits=kernel.half_bits,
    )
    return attach_programs(result, (compiled,))


def compile_exl3_1bit_grouped_gemm(
    size_k: int,
    size_n: int,
    num_experts: int,
    max_m_blocks: int,
    device_index: int,
) -> Mul1GroupedGemmCompileResult:
    """Backward-compatible wrapper compiling ``EXL3Mul1GroupedGemmKernel`` for 1-bit."""
    return compile_exl3_mul1_grouped_gemm(
        size_k=size_k,
        size_n=size_n,
        num_experts=num_experts,
        max_m_blocks=max_m_blocks,
        bits=1,
        device_index=device_index,
    )


def run_exl3_mul1_grouped_gemm(
    *,
    a: torch.Tensor,
    b_trellis: torch.Tensor,
    c: torch.Tensor,
    sorted_idx: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post: torch.Tensor,
    compiled: Mul1GroupedGemmCompileResult,
    stream: cuda.CUstream | None = None,
) -> torch.Tensor:
    """Launch a compiled ``EXL3Mul1GroupedGemmKernel`` into ``c``."""
    if not a.is_cuda:
        raise ValueError(f"exl3_mul1_grouped_gemm requires CUDA tensors, got {a.device}")
    dev = a.device
    if any(
        t.device != dev
        for t in (b_trellis, c, sorted_idx, expert_ids, num_post)
    ):
        raise ValueError("exl3_mul1_grouped_gemm requires all tensors on the same CUDA device")
    if (
        a.ndim != 2
        or int(a.shape[1]) != compiled.size_k
        or a.dtype != torch.float16
        or not a.is_contiguous()
        or int(a.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"exl3_mul1_grouped_gemm requires contiguous 16B-aligned float16 a [rows, {compiled.size_k}], "
            f"got {a.dtype} {tuple(a.shape)}"
        )
    if (
        c.ndim != 2
        or int(c.shape[0]) != int(a.shape[0])
        or int(c.shape[1]) != compiled.size_n
        or c.dtype != torch.float16
        or not c.is_contiguous()
        or int(c.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"exl3_mul1_grouped_gemm requires contiguous 16B-aligned float16 c [{a.shape[0]}, {compiled.size_n}], "
            f"got {c.dtype} {tuple(c.shape)}"
        )
    expected_b = (
        compiled.num_experts,
        compiled.size_k // 16,
        compiled.size_n // 16,
        8 * compiled.half_bits,
    )
    if (
        tuple(b_trellis.shape) != expected_b
        or b_trellis.dtype != torch.int16
        or not b_trellis.is_contiguous()
        or int(b_trellis.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"exl3_mul1_grouped_gemm requires contiguous 16B-aligned int16 b_trellis {expected_b}, "
            f"got {b_trellis.dtype} {tuple(b_trellis.shape)}"
        )
    if (
        sorted_idx.dtype != torch.int32
        or not sorted_idx.is_contiguous()
        or sorted_idx.numel() < compiled.max_m_blocks * _BM
        or expert_ids.dtype != torch.int32
        or not expert_ids.is_contiguous()
        or expert_ids.numel() < compiled.max_m_blocks
        or num_post.dtype != torch.int32
        or not num_post.is_contiguous()
        or num_post.numel() < 1
    ):
        raise ValueError(
            "exl3_mul1_grouped_gemm requires contiguous int32 route metadata covering max_m_blocks"
        )
    p_sorted = make_ptr(
        Int32, sorted_idx.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
    )
    p_experts = make_ptr(
        Int32, expert_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
    )
    p_num_post = make_ptr(
        Int32, num_post.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
    )
    with torch.cuda.device(dev):
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            compiled.compiled,
            (
                Int64(a.data_ptr()),
                Int64(b_trellis.data_ptr()),
                Int64(c.data_ptr()),
                p_sorted,
                p_experts,
                p_num_post,
                Int32(int(a.shape[0])),
                cu_stream,
            ),
        )
    return c


run_exl3_1bit_grouped_gemm = run_exl3_mul1_grouped_gemm


__all__ = [
    "EXL3Mul1GroupedGemmKernel",
    "EXL3OneBitGroupedGemmKernel",
    "Mul1GroupedGemmCompileResult",
    "OneBitGroupedGemmCompileResult",
    "_BM",
    "_MUL1_GROUPED_BITS",
    "compile_exl3_1bit_grouped_gemm",
    "compile_exl3_mul1_grouped_gemm",
    "run_exl3_1bit_grouped_gemm",
    "run_exl3_mul1_grouped_gemm",
]
