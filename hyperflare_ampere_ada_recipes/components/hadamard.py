# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 128-point Walsh-Hadamard transform kernels for EXL3 rotations."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.conversion import round_satfinite_bf16_f32
from b12x._lib.intrinsics.memory import ld_global_nc_v2_u32, st_global_v2_u32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2, pack_f32x2_to_half2
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)


def _cutlass_dtype(dtype: torch.dtype, *, name: str = "tensor"):
    if dtype == torch.float16:
        return Float16, "float16"
    if dtype == torch.bfloat16:
        return BFloat16, "bfloat16"
    raise TypeError(f"{name} supports float16 and bfloat16, got {dtype}")


def _validate_cuda_tensor(
    tensor: object,
    *,
    name: str,
    device: torch.device | None = None,
    align_bytes: int = 8,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got device={tensor.device}")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if align_bytes > 1 and int(tensor.data_ptr()) % align_bytes != 0:
        raise ValueError(
            f"{name} must be {align_bytes}-byte aligned for vectorized access, "
            f"got data_ptr={tensor.data_ptr():#x}"
        )
    return tensor


@dsl_user_op
def _unpack_f16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    )


@dsl_user_op
def _unpack_bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    )


@cute.jit
def _load4_f32(base_addr: Int64, is_bf16: cutlass.Constexpr[bool]):
    w0, w1 = ld_global_nc_v2_u32(base_addr)
    if cutlass.const_expr(is_bf16):
        v0, v1 = _unpack_bf16x2_to_f32x2(w0)
        v2, v3 = _unpack_bf16x2_to_f32x2(w1)
    else:
        v0, v1 = _unpack_f16x2_to_f32x2(w0)
        v2, v3 = _unpack_f16x2_to_f32x2(w1)
    return v0, v1, v2, v3


@cute.jit
def _store4_f32(
    base_addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    is_bf16: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(is_bf16):
        st_global_v2_u32(
            base_addr,
            pack_f32x2_to_bfloat2(v0, v1),
            pack_f32x2_to_bfloat2(v2, v3),
        )
    else:
        st_global_v2_u32(
            base_addr,
            pack_f32x2_to_half2(v0, v1),
            pack_f32x2_to_half2(v2, v3),
        )


@cute.jit
def _wht128_body(v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32):
    a0, a1, a2, a3 = v0 + v1, v0 - v1, v2 + v3, v2 - v3
    b0, b1, b2, b3 = a0 + a2, a1 + a3, a0 - a2, a1 - a3
    for stage in cutlass.range_constexpr(5):
        mask = 1 << stage
        p0 = cute.arch.shuffle_sync_bfly(b0, offset=mask)
        p1 = cute.arch.shuffle_sync_bfly(b1, offset=mask)
        p2 = cute.arch.shuffle_sync_bfly(b2, offset=mask)
        p3 = cute.arch.shuffle_sync_bfly(b3, offset=mask)
        neg = (lane & Int32(mask)) != Int32(0)
        b0 = p0 - b0 if neg else b0 + p0
        b1 = p1 - b1 if neg else b1 + p1
        b2 = p2 - b2 if neg else b2 + p2
        b3 = p3 - b3 if neg else b3 + p3
    return b0, b1, b2, b3


@cute.jit
def _wht128_warp(v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32):
    """Apply an orthonormal 128-point Walsh-Hadamard transform across one warp."""
    b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
    inv = Float32(_INV_SQRT_128)
    return b0 * inv, b1 * inv, b2 * inv, b3 * inv


@cute.jit
def _clamped_relu2_bf16(
    x: Float32, clamp_scale: Float32, inv_clamp_scale: Float32
) -> Float32:
    """Tanh-clamped squared ReLU matching BF16 ``clamped_relu2`` semantics.

    Computes ``round_bf16(fmax(round_bf16(scale * tanh(x / scale)), 0.0) ** 2)``,
    matching ``torch.relu((scale * torch.tanh(x / scale)).to(bf16)).square()``.
    """
    out = Float32(0.0)
    if x > Float32(0.0):
        clamped = round_satfinite_bf16_f32(
            clamp_scale * cute.math.tanh(x * inv_clamp_scale, fastmath=False)
        )
        out = round_satfinite_bf16_f32(clamped * clamped)
    return out


@cute.jit
def _silu_mul_bf16(g: Float32, u: Float32) -> Float32:
    """Gated SiLU activation with one BF16 rounding.

    Computes ``round_bf16((g / (1 + exp(-g))) * u)`` in FP32 and returns the
    rounded value widened back to FP32, matching Qwen3.8 SwiGLU semantics.
    """
    sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g, fastmath=False))
    return round_satfinite_bf16_f32(g * sig * u)


class Hadamard128Kernel:
    """Vectorized 64-bit load/store warp-shuffle 128-point orthonormal WHT."""

    def __init__(
        self,
        in_dtype,
        out_dtype,
        scale_dtype,
        has_pre: bool,
        has_post: bool,
        warps_per_cta: int = 4,
    ):
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.scale_dtype = scale_dtype
        self.in_is_bf16 = in_dtype is BFloat16
        self.out_is_bf16 = out_dtype is BFloat16
        self.scale_is_bf16 = scale_dtype is BFloat16
        self.has_pre = bool(has_pre)
        self.has_post = bool(has_post)
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        pre_scale: Int64,
        post_scale: Int64,
        num_chunks: Int32,
        chunks_per_row: Int32,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp, out, pre_scale, post_scale, num_chunks, chunks_per_row, scale
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        pre_scale: Int64,
        post_scale: Int64,
        num_chunks: Int32,
        chunks_per_row: Int32,
        scale: Float32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < num_chunks:
            base_bytes = (Int64(chunk) * Int64(128) + Int64(lane * 4)) * Int64(2)
            col_bytes = Int64((chunk % chunks_per_row) * 128 + lane * 4) * Int64(2)
            v0, v1, v2, v3 = _load4_f32(inp + base_bytes, self.in_is_bf16)
            if cutlass.const_expr(self.has_pre):
                s0, s1, s2, s3 = _load4_f32(pre_scale + col_bytes, self.scale_is_bf16)
                v0 = v0 * s0
                v1 = v1 * s1
                v2 = v2 * s2
                v3 = v3 * s3

            b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
            factor = Float32(_INV_SQRT_128) * scale
            b0 = b0 * factor
            b1 = b1 * factor
            b2 = b2 * factor
            b3 = b3 * factor
            if cutlass.const_expr(self.has_post):
                p0, p1, p2, p3 = _load4_f32(post_scale + col_bytes, self.scale_is_bf16)
                b0 = b0 * p0
                b1 = b1 * p1
                b2 = b2 * p2
                b3 = b3 * p3

            _store4_f32(out + base_bytes, b0, b1, b2, b3, self.out_is_bf16)


@program_cache(scope="process")
def _compile_hadamard_128(
    in_dtype_name: str,
    out_dtype_name: str,
    scale_dtype_name: str,
    has_pre: bool,
    has_post: bool,
    device_index: int,
):
    dtype_map = {"float16": Float16, "bfloat16": BFloat16}
    in_dt = dtype_map[in_dtype_name]
    out_dt = dtype_map[out_dtype_name]
    sc_dt = dtype_map[scale_dtype_name]
    entry = Hadamard128Kernel(in_dt, out_dt, sc_dt, has_pre, has_post)
    cache_key = (
        in_dtype_name,
        out_dtype_name,
        scale_dtype_name,
        has_pre,
        has_post,
        device_index,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(1),
            Int32(1),
            Float32(1.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.hadamard_128",
                1,
                (in_dtype_name, out_dtype_name, scale_dtype_name, has_pre, has_post),
            ),
        )


def had_r_128(
    inp: torch.Tensor,
    out: torch.Tensor,
    pre_scale: torch.Tensor | None = None,
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Apply orthonormal 128-point Walsh-Hadamard transform with optional pre/post scale vectors."""
    _validate_cuda_tensor(inp, name="had_r_128 inp", align_bytes=8)
    _validate_cuda_tensor(out, name="had_r_128 out", device=inp.device, align_bytes=8)
    if inp.ndim < 1 or inp.shape[-1] % 128 != 0:
        raise ValueError(
            f"had_r_128 requires last dim divisible by 128, got {tuple(inp.shape)}"
        )
    if tuple(out.shape) != tuple(inp.shape):
        raise ValueError(
            f"had_r_128 requires out.shape == inp.shape, got out={tuple(out.shape)} vs inp={tuple(inp.shape)}"
        )
    _, in_name = _cutlass_dtype(inp.dtype, name="had_r_128 inp")
    _, out_name = _cutlass_dtype(out.dtype, name="had_r_128 out")
    width = int(inp.shape[-1])
    pre_sc_name: str | None = None
    post_sc_name: str | None = None
    if pre_scale is not None:
        _validate_cuda_tensor(
            pre_scale, name="had_r_128 pre_scale", device=inp.device, align_bytes=8
        )
        if tuple(pre_scale.shape) != (width,):
            raise ValueError(
                f"had_r_128 pre_scale must have shape {(width,)}, got {tuple(pre_scale.shape)}"
            )
        _, pre_sc_name = _cutlass_dtype(pre_scale.dtype, name="had_r_128 pre_scale")
    if post_scale is not None:
        _validate_cuda_tensor(
            post_scale, name="had_r_128 post_scale", device=inp.device, align_bytes=8
        )
        if tuple(post_scale.shape) != (width,):
            raise ValueError(
                f"had_r_128 post_scale must have shape {(width,)}, got {tuple(post_scale.shape)}"
            )
        _, post_sc_name = _cutlass_dtype(post_scale.dtype, name="had_r_128 post_scale")
    if (
        pre_sc_name is not None
        and post_sc_name is not None
        and pre_sc_name != post_sc_name
    ):
        raise TypeError(
            "had_r_128 requires matching pre_scale and post_scale dtypes, "
            f"got {pre_scale.dtype} and {post_scale.dtype}"
        )
    if inp.numel() == 0:
        return
    sc_name = (
        pre_sc_name
        if pre_sc_name is not None
        else (post_sc_name if post_sc_name is not None else in_name)
    )
    ref_scale = (
        pre_scale
        if pre_scale is not None
        else (post_scale if post_scale is not None else inp)
    )
    with torch.cuda.device(inp.device):
        compiled = _compile_hadamard_128(
            in_name,
            out_name,
            sc_name,
            pre_scale is not None,
            post_scale is not None,
            inp.device.index,
        )
        num_chunks = inp.numel() // 128
        chunks_per_row = width // 128
        pre_addr = Int64((pre_scale if pre_scale is not None else ref_scale).data_ptr())
        post_addr = Int64(
            (post_scale if post_scale is not None else ref_scale).data_ptr()
        )
        run_compiled(
            compiled,
            (
                Int64(inp.data_ptr()),
                Int64(out.data_ptr()),
                pre_addr,
                post_addr,
                Int32(num_chunks),
                Int32(chunks_per_row),
                Float32(float(scale)),
                current_cuda_stream(),
            ),
        )


had_r_128._supports_mixed_dtype = True


class Hadamard128ExpertPreKernel:
    """Gather token row, multiply by per-expert ``suh[e]``, and apply H128 into FP16 ``[T * top_k, K]``."""

    def __init__(
        self,
        in_dtype,
        top_k: int,
        warps_per_cta: int = 4,
        *,
        zero_invalid: bool = True,
    ):
        self.in_dtype = in_dtype
        self.in_is_bf16 = in_dtype is BFloat16
        self.top_k = int(top_k)
        self.warps_per_cta = int(warps_per_cta)
        self.zero_invalid = bool(zero_invalid)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        suh: Int64,
        topk_ids: cute.Pointer,
        num_tokens: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_tokens * Int32(self.top_k) * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp, out, suh, topk_ids, total_chunks, chunks_per_row, num_experts
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        suh: Int64,
        topk_ids: cute.Pointer,
        total_chunks: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            flat_row = chunk // chunks_per_row
            chunk_in_row = chunk - flat_row * chunks_per_row
            tok = flat_row // Int32(self.top_k)
            expert = Int32(topk_ids[flat_row])
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            out_addr = out + Int64(flat_row) * width_bytes + col_bytes
            if expert < Int32(0) or expert >= num_experts:
                if cutlass.const_expr(self.zero_invalid):
                    st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
            else:
                v0, v1, v2, v3 = _load4_f32(
                    inp + Int64(tok) * width_bytes + col_bytes, self.in_is_bf16
                )
                s0, s1, s2, s3 = _load4_f32(
                    suh + Int64(expert) * width_bytes + col_bytes, False
                )
                b0, b1, b2, b3 = _wht128_body(v0 * s0, v1 * s1, v2 * s2, v3 * s3, lane)
                f = Float32(_INV_SQRT_128)
                _store4_f32(out_addr, b0 * f, b1 * f, b2 * f, b3 * f, False)


class Hadamard128ExpertClampedRelu2BridgeKernel:
    """Fused post-W1 H128 * ``w1_svh`` -> ``clamped_relu2`` -> * ``w2_suh`` -> pre-W2 H128."""

    def __init__(self, warps_per_cta: int = 4):
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        w1_svh: Int64,
        w2_suh: Int64,
        topk_ids: cute.Pointer,
        num_flat_rows: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_flat_rows * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp,
            out,
            w1_svh,
            w2_suh,
            topk_ids,
            total_chunks,
            chunks_per_row,
            num_experts,
            clamp_scale,
            inv_clamp_scale,
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        w1_svh: Int64,
        w2_suh: Int64,
        topk_ids: cute.Pointer,
        total_chunks: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            flat_row = chunk // chunks_per_row
            chunk_in_row = chunk - flat_row * chunks_per_row
            expert = Int32(topk_ids[flat_row])
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            base_bytes = Int64(flat_row) * width_bytes + col_bytes
            if expert < Int32(0) or expert >= num_experts:
                st_global_v2_u32(out + base_bytes, Uint32(0), Uint32(0))
            else:
                v0, v1, v2, v3 = _load4_f32(inp + base_bytes, False)
                b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
                f = Float32(_INV_SQRT_128)
                s_bytes = Int64(expert) * width_bytes + col_bytes
                sv0, sv1, sv2, sv3 = _load4_f32(w1_svh + s_bytes, False)
                x0, x1, x2, x3 = b0 * f * sv0, b1 * f * sv1, b2 * f * sv2, b3 * f * sv3
                r0 = _clamped_relu2_bf16(x0, clamp_scale, inv_clamp_scale)
                r1 = _clamped_relu2_bf16(x1, clamp_scale, inv_clamp_scale)
                r2 = _clamped_relu2_bf16(x2, clamp_scale, inv_clamp_scale)
                r3 = _clamped_relu2_bf16(x3, clamp_scale, inv_clamp_scale)
                su0, su1, su2, su3 = _load4_f32(w2_suh + s_bytes, False)
                u0 = r0 * su0
                u1 = r1 * su1
                u2 = r2 * su2
                u3 = r3 * su3
                e0, e1, e2, e3 = _wht128_body(u0, u1, u2, u3, lane)
                _store4_f32(out + base_bytes, e0 * f, e1 * f, e2 * f, e3 * f, False)


class Hadamard128ExpertSwiGLUBridgeKernel:
    """Fused post-W13 H128 * ``{gate,up}_svh`` -> ``silu(gate) * up`` (BF16) -> * ``down_suh`` -> pre-W2 H128."""

    def __init__(self, warps_per_cta: int = 4, *, zero_invalid: bool = True):
        self.warps_per_cta = int(warps_per_cta)
        self.zero_invalid = bool(zero_invalid)

    @cute.jit
    def __call__(
        self,
        gate_in: Int64,
        up_in: Int64,
        gate_svh: Int64,
        up_svh: Int64,
        down_suh: Int64,
        expert_ids: cute.Pointer,
        out: Int64,
        num_flat_rows: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_flat_rows * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            gate_in,
            up_in,
            gate_svh,
            up_svh,
            down_suh,
            expert_ids,
            out,
            total_chunks,
            chunks_per_row,
            num_experts,
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        gate_in: Int64,
        up_in: Int64,
        gate_svh: Int64,
        up_svh: Int64,
        down_suh: Int64,
        expert_ids: cute.Pointer,
        out: Int64,
        total_chunks: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            flat_row = chunk // chunks_per_row
            chunk_in_row = chunk - flat_row * chunks_per_row
            expert = Int32(expert_ids[flat_row])
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            base_bytes = Int64(flat_row) * width_bytes + col_bytes
            if expert < Int32(0) or expert >= num_experts:
                if cutlass.const_expr(self.zero_invalid):
                    st_global_v2_u32(out + base_bytes, Uint32(0), Uint32(0))
            else:
                gv0, gv1, gv2, gv3 = _load4_f32(gate_in + base_bytes, False)
                gb0, gb1, gb2, gb3 = _wht128_warp(gv0, gv1, gv2, gv3, lane)
                uv0, uv1, uv2, uv3 = _load4_f32(up_in + base_bytes, False)
                ub0, ub1, ub2, ub3 = _wht128_warp(uv0, uv1, uv2, uv3, lane)
                s_bytes = Int64(expert) * width_bytes + col_bytes
                gs0, gs1, gs2, gs3 = _load4_f32(gate_svh + s_bytes, False)
                us0, us1, us2, us3 = _load4_f32(up_svh + s_bytes, False)
                a0 = _silu_mul_bf16(gb0 * gs0, ub0 * us0)
                a1 = _silu_mul_bf16(gb1 * gs1, ub1 * us1)
                a2 = _silu_mul_bf16(gb2 * gs2, ub2 * us2)
                a3 = _silu_mul_bf16(gb3 * gs3, ub3 * us3)
                su0, su1, su2, su3 = _load4_f32(down_suh + s_bytes, False)
                e0, e1, e2, e3 = _wht128_warp(
                    a0 * su0, a1 * su1, a2 * su2, a3 * su3, lane
                )
                _store4_f32(out + base_bytes, e0, e1, e2, e3, False)


class Hadamard128ExpertPostReduceKernel:
    """Fused post-W2 H128 * ``w2_svh[e]`` * ``topk_weights[t, k]`` summed over ``k`` into BF16/FP16 ``[T, K]``."""

    def __init__(self, out_dtype, top_k: int, warps_per_cta: int = 4):
        self.out_dtype = out_dtype
        self.out_is_bf16 = out_dtype is BFloat16
        self.top_k = int(top_k)
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        inp: Int64,
        out: Int64,
        w2_svh: Int64,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        num_tokens: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
        stream: cuda.CUstream,
    ):
        total_chunks = num_tokens * chunks_per_row
        grid_x = (total_chunks + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            inp,
            out,
            w2_svh,
            topk_ids,
            topk_weights,
            total_chunks,
            chunks_per_row,
            num_experts,
        ).launch(
            grid=(grid_x, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        inp: Int64,
        out: Int64,
        w2_svh: Int64,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        total_chunks: Int32,
        chunks_per_row: Int32,
        num_experts: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        chunk = Int32(cta_x) * Int32(self.warps_per_cta) + warp
        if chunk < total_chunks:
            tok = chunk // chunks_per_row
            chunk_in_row = chunk - tok * chunks_per_row
            width_bytes = Int64(chunks_per_row) * Int64(256)
            col_bytes = Int64(chunk_in_row * 128 + lane * 4) * Int64(2)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            f = Float32(_INV_SQRT_128)
            for k in cutlass.range_constexpr(self.top_k):
                flat_row = tok * Int32(self.top_k) + Int32(k)
                expert = Int32(topk_ids[flat_row])
                if expert >= Int32(0) and expert < num_experts:
                    w_val = Float32(topk_weights[flat_row]) * f
                    v0, v1, v2, v3 = _load4_f32(
                        inp + Int64(flat_row) * width_bytes + col_bytes, False
                    )
                    b0, b1, b2, b3 = _wht128_body(v0, v1, v2, v3, lane)
                    s0, s1, s2, s3 = _load4_f32(
                        w2_svh + Int64(expert) * width_bytes + col_bytes, False
                    )
                    acc0 = acc0 + b0 * s0 * w_val
                    acc1 = acc1 + b1 * s1 * w_val
                    acc2 = acc2 + b2 * s2 * w_val
                    acc3 = acc3 + b3 * s3 * w_val
            _store4_f32(
                out + Int64(tok) * width_bytes + col_bytes,
                acc0,
                acc1,
                acc2,
                acc3,
                self.out_is_bf16,
            )


@program_cache(scope="process")
def _compile_expert_pre(
    in_dtype_name: str,
    top_k: int,
    device_index: int,
    zero_invalid: bool = True,
):
    in_dt = Float16 if in_dtype_name == "float16" else BFloat16
    entry = Hadamard128ExpertPreKernel(in_dt, top_k, zero_invalid=zero_invalid)
    cache_key = ("expert_pre", in_dtype_name, top_k, bool(zero_invalid), device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.hadamard_128_expert_pre",
                3,
                (in_dtype_name, top_k, bool(zero_invalid)),
            ),
        )


@program_cache(scope="process")
def _compile_expert_bridge(device_index: int):
    entry = Hadamard128ExpertClampedRelu2BridgeKernel()
    cache_key = ("expert_bridge", device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(16.0),
            Float32(1.0 / 16.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.hadamard_128_expert_bridge", 2, ()
            ),
        )


@program_cache(scope="process")
def _compile_expert_swiglu_bridge(device_index: int, zero_invalid: bool = True):
    entry = Hadamard128ExpertSwiGLUBridgeKernel(zero_invalid=zero_invalid)
    cache_key = ("expert_swiglu_bridge", bool(zero_invalid), device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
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
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.hadamard_128_expert_swiglu_bridge",
                2,
                (bool(zero_invalid),),
            ),
        )


@program_cache(scope="process")
def _compile_expert_post_reduce(out_dtype_name: str, top_k: int, device_index: int):
    out_dt = Float16 if out_dtype_name == "float16" else BFloat16
    entry = Hadamard128ExpertPostReduceKernel(out_dt, top_k)
    cache_key = ("expert_post_reduce", out_dtype_name, top_k, device_index)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=cache_key)
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            Int64(16),
            Int64(16),
            Int64(16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "ampere_ada.hadamard_128_expert_post_reduce",
                2,
                (out_dtype_name, top_k),
            ),
        )


def had_r_128_expert_pre(
    inp: torch.Tensor,
    out: torch.Tensor,
    suh: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    zero_invalid: bool = True,
) -> None:
    """Gather token activations by routed expert, scale by ``suh[e]``, and apply H128 into FP16."""
    _validate_cuda_tensor(inp, name="had_r_128_expert_pre inp", align_bytes=8)
    _validate_cuda_tensor(
        out, name="had_r_128_expert_pre out", device=inp.device, align_bytes=8
    )
    _validate_cuda_tensor(
        suh, name="had_r_128_expert_pre suh", device=inp.device, align_bytes=8
    )
    _validate_cuda_tensor(
        topk_ids,
        name="had_r_128_expert_pre topk_ids",
        device=inp.device,
        align_bytes=4,
    )
    _, in_name = _cutlass_dtype(inp.dtype, name="had_r_128_expert_pre inp")
    if out.dtype != torch.float16:
        raise TypeError(f"had_r_128_expert_pre out must be float16, got {out.dtype}")
    if suh.dtype != torch.float16:
        raise TypeError(f"had_r_128_expert_pre suh must be float16, got {suh.dtype}")
    if topk_ids.dtype != torch.int32:
        raise TypeError(
            f"had_r_128_expert_pre topk_ids must be int32, got {topk_ids.dtype}"
        )
    if inp.ndim != 2 or inp.shape[1] % 128 != 0:
        raise ValueError(
            f"had_r_128_expert_pre requires 2D inp with K % 128 == 0, got {tuple(inp.shape)}"
        )
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != inp.shape[0]
        or topk_ids.shape[1] <= 0
    ):
        raise ValueError(
            f"had_r_128_expert_pre topk_ids must have shape [T, top_k] matching T={inp.shape[0]}, "
            f"got {tuple(topk_ids.shape)}"
        )
    top_k = int(topk_ids.shape[1])
    if tuple(out.shape) != (int(inp.shape[0]) * top_k, int(inp.shape[1])):
        raise ValueError(
            f"had_r_128_expert_pre out must have shape {(int(inp.shape[0]) * top_k, int(inp.shape[1]))}, "
            f"got {tuple(out.shape)}"
        )
    if suh.ndim != 2 or suh.shape[1] != inp.shape[1]:
        raise ValueError(
            f"had_r_128_expert_pre suh must have shape [E, {inp.shape[1]}], got {tuple(suh.shape)}"
        )
    if inp.numel() == 0:
        return
    with torch.cuda.device(inp.device):
        compiled = _compile_expert_pre(
            in_name, top_k, inp.device.index, bool(zero_invalid)
        )
        run_compiled(
            compiled,
            (
                Int64(inp.data_ptr()),
                Int64(out.data_ptr()),
                Int64(suh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(inp.shape[0]),
                Int32(inp.shape[1] // 128),
                Int32(suh.shape[0]),
                current_cuda_stream(),
            ),
        )


def had_r_128_expert_clamped_relu2_bridge(
    inp: torch.Tensor,
    out: torch.Tensor,
    w1_svh: torch.Tensor,
    w2_suh: torch.Tensor,
    topk_ids: torch.Tensor,
    clamp_scale: float = 16.0,
) -> None:
    """Apply post-W1 H128, ``w1_svh``, BF16-rounded clamped squared ReLU, ``w2_suh``, and pre-W2 H128."""
    _validate_cuda_tensor(
        inp, name="had_r_128_expert_clamped_relu2_bridge inp", align_bytes=8
    )
    _validate_cuda_tensor(
        out,
        name="had_r_128_expert_clamped_relu2_bridge out",
        device=inp.device,
        align_bytes=8,
    )
    _validate_cuda_tensor(
        w1_svh,
        name="had_r_128_expert_clamped_relu2_bridge w1_svh",
        device=inp.device,
        align_bytes=8,
    )
    _validate_cuda_tensor(
        w2_suh,
        name="had_r_128_expert_clamped_relu2_bridge w2_suh",
        device=inp.device,
        align_bytes=8,
    )
    _validate_cuda_tensor(
        topk_ids,
        name="had_r_128_expert_clamped_relu2_bridge topk_ids",
        device=inp.device,
        align_bytes=4,
    )
    if (
        inp.dtype != torch.float16
        or out.dtype != torch.float16
        or w1_svh.dtype != torch.float16
        or w2_suh.dtype != torch.float16
    ):
        raise TypeError(
            "had_r_128_expert_clamped_relu2_bridge requires float16 inp, out, w1_svh, and w2_suh"
        )
    if topk_ids.dtype != torch.int32:
        raise TypeError(
            f"had_r_128_expert_clamped_relu2_bridge topk_ids must be int32, got {topk_ids.dtype}"
        )
    if inp.ndim != 2 or inp.shape[1] % 128 != 0 or tuple(out.shape) != tuple(inp.shape):
        raise ValueError(
            f"had_r_128_expert_clamped_relu2_bridge requires matching 2D [flat_rows, I] "
            f"with I % 128 == 0, got inp={tuple(inp.shape)} out={tuple(out.shape)}"
        )
    if (
        w1_svh.ndim != 2
        or w2_suh.ndim != 2
        or tuple(w1_svh.shape) != tuple(w2_suh.shape)
        or w1_svh.shape[1] != inp.shape[1]
    ):
        raise ValueError(
            f"had_r_128_expert_clamped_relu2_bridge requires w1_svh and w2_suh of shape [E, {inp.shape[1]}], "
            f"got w1_svh={tuple(w1_svh.shape)} w2_suh={tuple(w2_suh.shape)}"
        )
    if int(topk_ids.numel()) != int(inp.shape[0]):
        raise ValueError(
            f"had_r_128_expert_clamped_relu2_bridge topk_ids numel ({topk_ids.numel()}) "
            f"must match inp rows ({inp.shape[0]})"
        )
    cs = float(clamp_scale)
    if not math.isfinite(cs) or cs <= 0.0:
        raise ValueError(
            f"clamp_scale must be finite and positive, got {clamp_scale!r}"
        )
    if inp.numel() == 0:
        return
    with torch.cuda.device(inp.device):
        compiled = _compile_expert_bridge(inp.device.index)
        run_compiled(
            compiled,
            (
                Int64(inp.data_ptr()),
                Int64(out.data_ptr()),
                Int64(w1_svh.data_ptr()),
                Int64(w2_suh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(inp.shape[0]),
                Int32(inp.shape[1] // 128),
                Int32(w1_svh.shape[0]),
                Float32(cs),
                Float32(1.0 / cs),
                current_cuda_stream(),
            ),
        )


def had_r_128_expert_swiglu_bridge(
    gate_in: torch.Tensor,
    up_in: torch.Tensor,
    out: torch.Tensor,
    gate_svh: torch.Tensor,
    up_svh: torch.Tensor,
    down_suh: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    zero_invalid: bool = True,
) -> None:
    """Apply post-W13 H128, ``silu(gate) * up`` (BF16 rounded), and pre-W2 H128 in one kernel."""
    _validate_cuda_tensor(
        gate_in, name="had_r_128_expert_swiglu_bridge gate_in", align_bytes=8
    )
    dev = gate_in.device
    for name, tensor, align in (
        ("up_in", up_in, 8),
        ("out", out, 8),
        ("gate_svh", gate_svh, 8),
        ("up_svh", up_svh, 8),
        ("down_suh", down_suh, 8),
        ("topk_ids", topk_ids, 4),
    ):
        _validate_cuda_tensor(
            tensor,
            name=f"had_r_128_expert_swiglu_bridge {name}",
            device=dev,
            align_bytes=align,
        )
    for name, tensor in (
        ("gate_in", gate_in),
        ("up_in", up_in),
        ("out", out),
        ("gate_svh", gate_svh),
        ("up_svh", up_svh),
        ("down_suh", down_suh),
    ):
        if tensor.dtype != torch.float16:
            raise TypeError(
                f"had_r_128_expert_swiglu_bridge {name} must be float16, got {tensor.dtype}"
            )
    if topk_ids.dtype != torch.int32:
        raise TypeError(
            f"had_r_128_expert_swiglu_bridge topk_ids must be int32, got {topk_ids.dtype}"
        )
    if (
        gate_in.ndim != 2
        or gate_in.shape[1] % 128 != 0
        or tuple(up_in.shape) != tuple(gate_in.shape)
        or tuple(out.shape) != tuple(gate_in.shape)
    ):
        raise ValueError(
            f"had_r_128_expert_swiglu_bridge requires matching 2D [T*K, I] gate_in/up_in/out with I % 128 == 0, "
            f"got gate_in={tuple(gate_in.shape)} up_in={tuple(up_in.shape)} out={tuple(out.shape)}"
        )
    if topk_ids.numel() != gate_in.shape[0]:
        raise ValueError(
            f"had_r_128_expert_swiglu_bridge topk_ids numel {topk_ids.numel()} != {gate_in.shape[0]}"
        )
    if (
        gate_svh.ndim != 2
        or gate_svh.shape[1] != gate_in.shape[1]
        or tuple(up_svh.shape) != tuple(gate_svh.shape)
        or tuple(down_suh.shape) != tuple(gate_svh.shape)
    ):
        raise ValueError(
            f"had_r_128_expert_swiglu_bridge scales must share [E, {gate_in.shape[1]}], "
            f"got gate_svh={tuple(gate_svh.shape)} up_svh={tuple(up_svh.shape)} down_suh={tuple(down_suh.shape)}"
        )
    if gate_in.numel() == 0:
        return
    with torch.cuda.device(dev):
        compiled = _compile_expert_swiglu_bridge(dev.index, bool(zero_invalid))
        run_compiled(
            compiled,
            (
                Int64(gate_in.data_ptr()),
                Int64(up_in.data_ptr()),
                Int64(gate_svh.data_ptr()),
                Int64(up_svh.data_ptr()),
                Int64(down_suh.data_ptr()),
                make_ptr(
                    Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int64(out.data_ptr()),
                Int32(gate_in.shape[0]),
                Int32(gate_in.shape[1] // 128),
                Int32(gate_svh.shape[0]),
                current_cuda_stream(),
            ),
        )


def had_r_128_expert_post_reduce(
    inp: torch.Tensor,
    out: torch.Tensor,
    w2_svh: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> None:
    """Apply post-W2 H128, scale by ``w2_svh[e]`` and routing weight, and sum over ``top_k``."""
    _validate_cuda_tensor(inp, name="had_r_128_expert_post_reduce inp", align_bytes=8)
    _validate_cuda_tensor(
        out, name="had_r_128_expert_post_reduce out", device=inp.device, align_bytes=8
    )
    _validate_cuda_tensor(
        w2_svh,
        name="had_r_128_expert_post_reduce w2_svh",
        device=inp.device,
        align_bytes=8,
    )
    _validate_cuda_tensor(
        topk_ids,
        name="had_r_128_expert_post_reduce topk_ids",
        device=inp.device,
        align_bytes=4,
    )
    _validate_cuda_tensor(
        topk_weights,
        name="had_r_128_expert_post_reduce topk_weights",
        device=inp.device,
        align_bytes=4,
    )
    if inp.dtype != torch.float16 or w2_svh.dtype != torch.float16:
        raise TypeError("had_r_128_expert_post_reduce requires float16 inp and w2_svh")
    _, out_name = _cutlass_dtype(out.dtype, name="had_r_128_expert_post_reduce out")
    if topk_ids.dtype != torch.int32:
        raise TypeError(
            f"had_r_128_expert_post_reduce topk_ids must be int32, got {topk_ids.dtype}"
        )
    if topk_weights.dtype != torch.float32:
        raise TypeError(
            f"had_r_128_expert_post_reduce topk_weights must be float32, got {topk_weights.dtype}"
        )
    if out.ndim != 2 or out.shape[1] % 128 != 0:
        raise ValueError(
            f"had_r_128_expert_post_reduce requires 2D out with H % 128 == 0, got {tuple(out.shape)}"
        )
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != out.shape[0]
        or topk_ids.shape[1] <= 0
        or tuple(topk_weights.shape) != tuple(topk_ids.shape)
    ):
        raise ValueError(
            f"had_r_128_expert_post_reduce requires matching [T, top_k] topk_ids and topk_weights "
            f"for T={out.shape[0]}, got ids={tuple(topk_ids.shape)} weights={tuple(topk_weights.shape)}"
        )
    top_k = int(topk_ids.shape[1])
    if tuple(inp.shape) != (int(out.shape[0]) * top_k, int(out.shape[1])):
        raise ValueError(
            f"had_r_128_expert_post_reduce inp must have shape {(int(out.shape[0]) * top_k, int(out.shape[1]))}, "
            f"got {tuple(inp.shape)}"
        )
    if w2_svh.ndim != 2 or w2_svh.shape[1] != out.shape[1]:
        raise ValueError(
            f"had_r_128_expert_post_reduce w2_svh must have shape [E, {out.shape[1]}], got {tuple(w2_svh.shape)}"
        )
    if out.numel() == 0:
        return
    with torch.cuda.device(inp.device):
        compiled = _compile_expert_post_reduce(out_name, top_k, inp.device.index)
        run_compiled(
            compiled,
            (
                Int64(inp.data_ptr()),
                Int64(out.data_ptr()),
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
                Int32(out.shape[0]),
                Int32(out.shape[1] // 128),
                Int32(w2_svh.shape[0]),
                current_cuda_stream(),
            ),
        )


def precompile_hadamard_128(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    *,
    has_pre: bool,
    has_post: bool,
    device: torch.device,
) -> None:
    """Precompile the ``had_r_128`` CuTe kernel for a specific dtype/scale signature."""
    _, in_name = _cutlass_dtype(in_dtype, name="precompile_hadamard_128 in_dtype")
    _, out_name = _cutlass_dtype(out_dtype, name="precompile_hadamard_128 out_dtype")
    _, sc_name = _cutlass_dtype(scale_dtype, name="precompile_hadamard_128 scale_dtype")
    _compile_hadamard_128(
        in_name,
        out_name,
        sc_name,
        bool(has_pre),
        bool(has_post),
        int(device.index if device.index is not None else torch.cuda.current_device()),
    )


def precompile_hadamard_128_expert(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    top_k: int,
    *,
    device: torch.device,
    swiglu: bool = False,
    zero_invalid: bool = True,
) -> None:
    """Precompile the three expert Hadamard kernels for a given dtype/top-k signature."""
    _, in_name = _cutlass_dtype(in_dtype, name="precompile_hadamard_128_expert in_dtype")
    _, out_name = _cutlass_dtype(out_dtype, name="precompile_hadamard_128_expert out_dtype")
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    _compile_expert_pre(in_name, int(top_k), idx, bool(zero_invalid))
    if swiglu:
        _compile_expert_swiglu_bridge(idx, bool(zero_invalid))
    else:
        _compile_expert_bridge(idx)
    _compile_expert_post_reduce(out_name, int(top_k), idx)


__all__ = [
    "_clamped_relu2_bf16",
    "_load4_f32",
    "_silu_mul_bf16",
    "_validate_cuda_tensor",
    "_wht128_warp",
    "had_r_128",
    "had_r_128_expert_clamped_relu2_bridge",
    "had_r_128_expert_post_reduce",
    "had_r_128_expert_pre",
    "had_r_128_expert_swiglu_bridge",
    "precompile_hadamard_128",
    "precompile_hadamard_128_expert",
]
