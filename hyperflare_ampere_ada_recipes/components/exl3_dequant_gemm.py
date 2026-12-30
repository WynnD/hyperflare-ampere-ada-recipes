# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ampere/Ada EXL3 MUL1 trellis-to-FP16 dequantizer for large-M cuBLAS dense GEMM.

At large batch/prefill sizes (``M >= 128``), dense EXL3 projections are
compute-bound rather than weight-bandwidth-bound. Dequantizing a compact
EXL3 MUL1 trellis ``[K // 16, N // 16, 8 * 2 * bits]`` into a shared FP16
``[N, K]`` scratch buffer (``~50-90 us`` at HBM write speed) and executing
cuBLAS FP16 TN GEMM (``torch.mm(x_rot, w_nk.t(), out=gemm_output)``) achieves
~2.3-3.2x higher throughput than on-the-fly W4A16 trellis GEMM on SM86.

Layout contract:
- Input ``trellis``: contiguous ``int16`` ``[K // 16, N // 16, 8 * half_bits]``
  (``K % 64 == 0``, ``N % 16 == 0``), MUL1 codebook, bitrate in
  ``(1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)``.
- Output ``out_nk``: contiguous ``float16`` ``[N, K]`` row-major, matching the
  exact unrotated trellis weight matrix so ``(X @ diag(suh) @ H128) @ out_nk.T``
  followed by ``H128 @ diag(svh)`` equals ``TrellisProjection``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.memory import shared_ptr_to_u32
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
    _funnel256,
    _is_half_bit_mul1,
    _mul1_half_bits,
    _normalize_mul1_bits,
    _packed_dequant_mul1_to_half2x4,
    _trellis256_lane_geom_bits,
)


@dsl_user_op
def _st_global_v4_u32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    """Emit a 128-bit coalesced global store of four uint32 registers."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dataclass(frozen=True)
class DequantCompileResult:
    """Compiled EXL3 MUL1 dequant-to-FP16 kernel with static shape metadata."""

    compiled: object
    size_k: int
    size_n: int
    bits: int | float


class EXL3Mul1DequantToF16Kernel:
    """CuTe DSL kernel dequantizing EXL3 MUL1 ``[K//16, N//16, 8*2*bits]`` -> FP16 ``[N, K]``."""

    def __init__(self, *, size_k: int, size_n: int, bits: int | float) -> None:
        if size_k <= 0 or size_k % 64 != 0:
            raise ValueError(f"size_k must be a positive multiple of 64, got {size_k}")
        if size_n <= 0 or size_n % 16 != 0:
            raise ValueError(f"size_n must be a positive multiple of 16, got {size_n}")
        self.size_k = int(size_k)
        self.size_n = int(size_n)
        self.bits = _normalize_mul1_bits(bits)
        self.half_bits = _mul1_half_bits(self.bits)
        self.is_half_bit = _is_half_bit_mul1(self.bits)
        self.tile_u32 = 4 * self.half_bits
        self.k_tiles = self.size_k // 16
        self.k_blocks = self.size_k // 64
        self.n_tiles = self.size_n // 16

    @cute.jit
    def __call__(
        self,
        trellis_ptr: cute.Pointer,
        out_ptr: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(trellis_ptr, out_ptr).launch(
            grid=(self.n_tiles, self.k_blocks, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        trellis_ptr: cute.Pointer,
        out_ptr: Int64,
    ):
        n_tile, k_block, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tid_i = Int32(tid)
        warp = tid_i >> Int32(5)
        lane = tid_i & Int32(31)
        gid = lane >> Int32(2)
        t4 = lane & Int32(3)

        smem = cutlass.memory.SmemAllocator()
        smem_w = smem.allocate_tensor(
            Uint32, cute.make_layout((4, self.tile_u32)), byte_alignment=16
        )
        smem_out = smem.allocate_tensor(
            Uint32, cute.make_layout((16, 32)), byte_alignment=16
        )

        smem_w_base = shared_ptr_to_u32(smem_w.iterator)
        smem_out_base = shared_ptr_to_u32(smem_out.iterator)
        my_w_base = smem_w_base + warp * Int32(self.tile_u32 * 4)

        k_tile = Int32(k_block) * Int32(4) + warp
        tile_base = (Int64(k_tile) * Int64(self.n_tiles) + Int64(n_tile)) * Int64(
            self.tile_u32
        )
        for ld_i in cutlass.range_constexpr((self.tile_u32 + 31) // 32):
            u_idx = Int32(ld_i * 32) + lane
            if cutlass.const_expr((ld_i + 1) * 32 <= self.tile_u32):
                st_shared_u32(
                    my_w_base + u_idx * Int32(4), trellis_ptr[tile_base + Int64(u_idx)]
                )
            else:
                if u_idx < Int32(self.tile_u32):
                    st_shared_u32(
                        my_w_base + u_idx * Int32(4),
                        trellis_ptr[tile_base + Int64(u_idx)],
                    )
        cute.arch.sync_threads()

        # Decode 16x16 trellis tile -> 4 half2 fragments per lane matching m16n8k16 row-major [N, K].
        if cutlass.const_expr(self.is_half_bit and self.half_bits in (3, 5)):
            ia, ib, s2 = trellis256_half_lane_geom_pair(lane, self.half_bits)
            early_shift = s2 + Int32(2 * self.half_bits)
            va = ld_shared_u32(my_w_base + ia * Int32(4))
            vb = ld_shared_u32(my_w_base + ib * Int32(4))
            wa = _funnel256(va, vb, s2)
            wb = _funnel256(va, vb, early_shift)
            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.bits)
        elif cutlass.const_expr(self.is_half_bit):
            ib0, ib1, sb = trellis256_half_lane_geom_bits(lane, 0, self.half_bits)
            ia0, ia1, sa = trellis256_half_lane_geom_bits(lane, 4, self.half_bits)
            vb0 = ld_shared_u32(my_w_base + ib0 * Int32(4))
            vb1 = ld_shared_u32(my_w_base + ib1 * Int32(4))
            va0 = ld_shared_u32(my_w_base + ia0 * Int32(4))
            va1 = ld_shared_u32(my_w_base + ia1 * Int32(4))
            wb = _funnel256(vb0, vb1, sb)
            wa = _funnel256(va0, va1, sa)
            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.bits)
        elif cutlass.const_expr(self.bits <= 4):
            ia, ib, s2, _ = _trellis256_lane_geom_bits(lane, 0, 8, int(self.bits))
            va = ld_shared_u32(my_w_base + ia * Int32(4))
            vb = ld_shared_u32(my_w_base + ib * Int32(4))
            wa = _funnel256(va, vb, s2)
            wb = _funnel256(va, vb, s2 + Int32(4 * int(self.bits)))
            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, self.bits)
        elif cutlass.const_expr(self.bits == 5):
            ib0, ib1, sb, _ = _trellis256_lane_geom_bits(lane, 0, 4, 5)
            ia0, ia1, sa, _ = _trellis256_lane_geom_bits(lane, 4, 4, 5)
            vb0 = ld_shared_u32(my_w_base + ib0 * Int32(4))
            vb1 = ld_shared_u32(my_w_base + ib1 * Int32(4))
            va0 = ld_shared_u32(my_w_base + ia0 * Int32(4))
            va1 = ld_shared_u32(my_w_base + ia1 * Int32(4))
            wb = _funnel256(vb0, vb1, sb)
            wa = _funnel256(va0, va1, sa)
            o0, o1, o2, o3 = _packed_dequant_mul1_to_half2x4(wa, wb, 5)
        else:
            i0, i2, s2, delta = _trellis256_lane_geom_bits(lane, 0, 8, 6)
            i1 = i0 + Int32(1)
            i1 = i1 - Int32(self.tile_u32) * (i1 >= Int32(self.tile_u32)).to(Int32)
            z0 = ld_shared_u32(my_w_base + i0 * Int32(4))
            z1 = ld_shared_u32(my_w_base + i1 * Int32(4))
            z2 = ld_shared_u32(my_w_base + i2 * Int32(4))
            wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
            o0, o1, o2, o3 = packed_dequant_mul1_stream_to_half2x4(wa, wb, 6)

        col_lo = warp * Int32(8) + t4
        col_hi = col_lo + Int32(4)
        st_shared_u32(smem_out_base + (gid * Int32(32) + col_lo) * Int32(4), o0)
        st_shared_u32(smem_out_base + (gid * Int32(32) + col_hi) * Int32(4), o1)
        st_shared_u32(
            smem_out_base + ((gid + Int32(8)) * Int32(32) + col_lo) * Int32(4), o2
        )
        st_shared_u32(
            smem_out_base + ((gid + Int32(8)) * Int32(32) + col_hi) * Int32(4), o3
        )
        cute.arch.sync_threads()

        # Coalesced 128-bit store: 16 rows x 8 uint4 (128B/row) = 128 threads.
        row = tid_i >> Int32(3)
        vec = tid_i & Int32(7)
        s_off = (row * Int32(32) + vec * Int32(4)) * Int32(4)
        v0 = ld_shared_u32(smem_out_base + s_off)
        v1 = ld_shared_u32(smem_out_base + s_off + Int32(4))
        v2 = ld_shared_u32(smem_out_base + s_off + Int32(8))
        v3 = ld_shared_u32(smem_out_base + s_off + Int32(12))
        dst_addr = (
            out_ptr
            + (
                Int64(Int32(n_tile) * Int32(16) + row) * Int64(self.size_k)
                + Int64(Int32(k_block) * Int32(64) + vec * Int32(8))
            )
            * Int64(2)
        )
        _st_global_v4_u32(dst_addr, v0, v1, v2, v3)


@program_cache(scope="process")
def compile_exl3_mul1_dequant_to_f16(
    *,
    size_k: int,
    size_n: int,
    bits: int | float,
    device_index: int,
) -> DequantCompileResult:
    """Compile and cache ``EXL3Mul1DequantToF16Kernel`` for ``(size_k, size_n, bits)``."""
    canonical_bits = _normalize_mul1_bits(bits)
    entry = EXL3Mul1DequantToF16Kernel(
        size_k=size_k, size_n=size_n, bits=canonical_bits
    )
    cache_key = ("exl3_mul1_dequant_f16", size_k, size_n, canonical_bits, device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        compiled = compile_cute(
            entry,
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int64(16),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.exl3_mul1_dequant_f16",
                1,
                (size_k, size_n, canonical_bits),
            ),
        )
    result = DequantCompileResult(
        compiled=compiled,
        size_k=int(size_k),
        size_n=int(size_n),
        bits=canonical_bits,
    )
    attach_programs(result, (compiled,))
    return result


def run_exl3_mul1_dequant_to_f16(
    trellis: torch.Tensor,
    out_nk: torch.Tensor,
    *,
    compiled: DequantCompileResult,
    stream: cuda.CUstream | None = None,
) -> torch.Tensor:
    """Dequantize EXL3 MUL1 ``trellis`` into contiguous FP16 ``out_nk [N, K]``."""
    if trellis.device != out_nk.device or trellis.device.type != "cuda":
        raise ValueError("run_exl3_mul1_dequant_to_f16 requires CUDA tensors on one device")
    if out_nk.dtype != torch.float16 or not out_nk.is_contiguous():
        raise ValueError(
            f"run_exl3_mul1_dequant_to_f16 requires contiguous float16 out_nk, got {out_nk.dtype}"
        )
    if tuple(out_nk.shape) != (compiled.size_n, compiled.size_k):
        raise ValueError(
            f"out_nk shape {tuple(out_nk.shape)} != expected {(compiled.size_n, compiled.size_k)}"
        )
    if not trellis.is_contiguous() or int(trellis.data_ptr()) % 16 != 0:
        raise ValueError("trellis must be contiguous and 16-byte aligned")
    expected_bytes = (
        (compiled.size_k // 16)
        * (compiled.size_n // 16)
        * 4
        * _mul1_half_bits(compiled.bits)
        * 4
    )
    if int(trellis.numel()) * int(trellis.element_size()) != expected_bytes:
        raise ValueError(
            f"trellis byte size {int(trellis.numel()) * int(trellis.element_size())} "
            f"!= expected {expected_bytes} for K={compiled.size_k}, N={compiled.size_n}, "
            f"bits={compiled.bits}"
        )
    if int(out_nk.data_ptr()) % 16 != 0:
        raise ValueError("out_nk must be 16-byte aligned")
    with torch.cuda.device(trellis.device):
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            compiled.compiled,
            (
                make_ptr(Uint32, trellis.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                Int64(out_nk.data_ptr()),
                cu_stream,
            ),
        )
    return out_nk


__all__ = [
    "DequantCompileResult",
    "EXL3Mul1DequantToF16Kernel",
    "compile_exl3_mul1_dequant_to_f16",
    "run_exl3_mul1_dequant_to_f16",
]
