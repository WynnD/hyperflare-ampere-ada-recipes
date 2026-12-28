# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused Ampere/Ada Triton kernels for Muse Glimmer 1.5 30B decoder operations.

Every kernel preserves the exact FP32-accumulation / BF16-rounding contract of
HuggingFace's ``MuseGlimmerTextDecoderLayer`` (centered ``(1 + weight)`` RMSNorm,
QK-RMSNorm with ``qk_scale_factor``, NeoX split-half RoPE, FP8 E4M3FN / BF16
paged KV cache write, sigmoid attention gating, SwiGLU, and softcapped logits)
while collapsing per-layer eager PyTorch ops into single CUDA-graph-safe launches.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from hyperflare_ampere_ada_recipes.components.flashinfer_attention import _fp32_to_e4m3fn_u8


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x,
    stride_out,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    CENTERED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    normed = x * tl.rsqrt(var + eps)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if CENTERED:
            normed = normed * (1.0 + w)
        else:
            normed = normed * w
    tl.store(out_ptr + row * stride_out + cols, normed.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_postnorm_add_prenorm_kernel(
    y_ptr,
    res_ptr,
    post_w_ptr,
    pre_w_ptr,
    res_out_ptr,
    norm_out_ptr,
    stride_y,
    stride_res,
    stride_res_out,
    stride_norm_out,
    N,
    post_eps,
    pre_eps,
    HAS_PRENORM: tl.constexpr,
    PRE_CENTERED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    y = tl.load(y_ptr + row * stride_y + cols, mask=mask, other=0.0).to(tl.float32)
    post_w = tl.load(post_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var1 = tl.sum(y * y, axis=0) / N
    post_bf16 = (y * tl.rsqrt(var1 + post_eps) * (1.0 + post_w)).to(tl.bfloat16)

    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.bfloat16)
    res_new = (res.to(tl.float32) + post_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(res_out_ptr + row * stride_res_out + cols, res_new, mask=mask)

    if HAS_PRENORM:
        r_f = res_new.to(tl.float32)
        pre_w = tl.load(pre_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var2 = tl.sum(r_f * r_f, axis=0) / N
        scale2 = (1.0 + pre_w) if PRE_CENTERED else pre_w
        normed = (r_f * tl.rsqrt(var2 + pre_eps) * scale2).to(tl.bfloat16)
        tl.store(norm_out_ptr + row * stride_norm_out + cols, normed, mask=mask)


@triton.jit
def _fused_qk_norm_rope_kv_kernel(
    q_in_ptr,
    k_in_ptr,
    v_in_ptr,
    q_out_ptr,
    k_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    cos_ptr,
    sin_ptr,
    stride_qin_t,
    stride_kin_t,
    stride_vin_t,
    stride_qout_t,
    stride_kout_t,
    stride_kc_p,
    stride_kc_t,
    stride_kc_h,
    stride_vc_p,
    stride_vc_t,
    stride_vc_h,
    eps,
    q_scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    IS_FP8_KV: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head_id = tl.program_id(1)
    half = tl.arange(0, HALF_DIM).to(tl.int64)

    if head_id < NUM_Q_HEADS:
        base_in = q_in_ptr + tok * stride_qin_t + head_id.to(tl.int64) * HEAD_DIM
        lo = tl.load(base_in + half).to(tl.float32)
        hi = tl.load(base_in + HALF_DIM + half).to(tl.float32)
        var = (tl.sum(lo * lo, axis=0) + tl.sum(hi * hi, axis=0)) / HEAD_DIM
        inv = tl.rsqrt(var + eps)
        # Match HF: (qk_norm(q) -> bf16) * q_scale -> bf16, then RoPE in bf16.
        lo_n = ((lo * inv).to(tl.bfloat16).to(tl.float32) * q_scale).to(tl.bfloat16).to(tl.float32)
        hi_n = ((hi * inv).to(tl.bfloat16).to(tl.float32) * q_scale).to(tl.bfloat16).to(tl.float32)
        if HAS_ROPE:
            c = tl.load(cos_ptr + tok * HALF_DIM + half).to(tl.bfloat16).to(tl.float32)
            s = tl.load(sin_ptr + tok * HALF_DIM + half).to(tl.bfloat16).to(tl.float32)
            o_lo = (lo_n * c - hi_n * s).to(tl.bfloat16)
            o_hi = (hi_n * c + lo_n * s).to(tl.bfloat16)
        else:
            o_lo = lo_n.to(tl.bfloat16)
            o_hi = hi_n.to(tl.bfloat16)
        base_out = q_out_ptr + tok * stride_qout_t + head_id.to(tl.int64) * HEAD_DIM
        tl.store(base_out + half, o_lo)
        tl.store(base_out + HALF_DIM + half, o_hi)
    else:
        kv_h = (head_id - NUM_Q_HEADS).to(tl.int64)
        base_k = k_in_ptr + tok * stride_kin_t + kv_h * HEAD_DIM
        lo = tl.load(base_k + half).to(tl.float32)
        hi = tl.load(base_k + HALF_DIM + half).to(tl.float32)
        var = (tl.sum(lo * lo, axis=0) + tl.sum(hi * hi, axis=0)) / HEAD_DIM
        inv = tl.rsqrt(var + eps)
        lo_n = (lo * inv).to(tl.bfloat16).to(tl.float32)
        hi_n = (hi * inv).to(tl.bfloat16).to(tl.float32)
        if HAS_ROPE:
            c = tl.load(cos_ptr + tok * HALF_DIM + half).to(tl.bfloat16).to(tl.float32)
            s = tl.load(sin_ptr + tok * HALF_DIM + half).to(tl.bfloat16).to(tl.float32)
            k_lo = (lo_n * c - hi_n * s).to(tl.bfloat16)
            k_hi = (hi_n * c + lo_n * s).to(tl.bfloat16)
        else:
            k_lo = lo_n.to(tl.bfloat16)
            k_hi = hi_n.to(tl.bfloat16)

        if WRITE_CACHE:
            slot = tl.load(slots_ptr + tok).to(tl.int64)
            if slot < 0:
                return
            page = slot // PAGE_SIZE
            off = slot % PAGE_SIZE
            kc_base = k_cache_ptr + page * stride_kc_p + off * stride_kc_t + kv_h * stride_kc_h
            vc_base = v_cache_ptr + page * stride_vc_p + off * stride_vc_t + kv_h * stride_vc_h
            base_v = v_in_ptr + tok * stride_vin_t + kv_h * HEAD_DIM
            v_lo = tl.load(base_v + half)
            v_hi = tl.load(base_v + HALF_DIM + half)
            if IS_FP8_KV:
                tl.store(kc_base + half, _fp32_to_e4m3fn_u8(k_lo.to(tl.float32)))
                tl.store(kc_base + HALF_DIM + half, _fp32_to_e4m3fn_u8(k_hi.to(tl.float32)))
                tl.store(vc_base + half, _fp32_to_e4m3fn_u8(v_lo.to(tl.float32)))
                tl.store(vc_base + HALF_DIM + half, _fp32_to_e4m3fn_u8(v_hi.to(tl.float32)))
            else:
                tl.store(kc_base + half, k_lo.to(k_cache_ptr.dtype.element_ty))
                tl.store(kc_base + HALF_DIM + half, k_hi.to(k_cache_ptr.dtype.element_ty))
                tl.store(vc_base + half, v_lo.to(v_cache_ptr.dtype.element_ty))
                tl.store(vc_base + HALF_DIM + half, v_hi.to(v_cache_ptr.dtype.element_ty))
        else:
            base_out = k_out_ptr + tok * stride_kout_t + kv_h * HEAD_DIM
            tl.store(base_out + half, k_lo)
            tl.store(base_out + HALF_DIM + half, k_hi)


@triton.jit
def _fused_sigmoid_gate_kernel(
    attended_ptr,
    gate_ptr,
    out_ptr,
    stride_a_r,
    stride_g_r,
    stride_o_r,
    cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < cols
    a = tl.load(attended_ptr + row * stride_a_r + col, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + row * stride_g_r + col, mask=mask, other=0.0).to(tl.float32)
    out = (a * tl.sigmoid(g)).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_o_r + col, out, mask=mask)


@triton.jit
def _fused_silu_mul_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    stride_g_r,
    stride_u_r,
    stride_o_r,
    cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < cols
    g = tl.load(gate_ptr + row * stride_g_r + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u_r + col, mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(out_ptr + row * stride_o_r + col, out, mask=mask)


@triton.jit
def _fused_softcap_slice_kernel(
    raw_ptr,
    out_ptr,
    stride_raw_r,
    stride_out_r,
    vocab,
    inv_scale,
    softcap,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < vocab
    val = tl.load(raw_ptr + row * stride_raw_r + col, mask=mask, other=0.0).to(tl.float32)
    capped = libdevice.tanh(val * inv_scale) * softcap
    tl.store(out_ptr + row * stride_out_r + col, capped.to(tl.bfloat16), mask=mask)


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out: torch.Tensor,
    *,
    centered: bool = False,
) -> torch.Tensor:
    """Apply Muse Glimmer RMSNorm or centered ``(1 + weight)`` RMSNorm into ``out``."""
    x2 = x.reshape(-1, x.shape[-1])
    out2 = out.reshape(-1, out.shape[-1])
    rows, n = int(x2.shape[0]), int(x2.shape[1])
    if rows == 0:
        return out
    if not x2.is_cuda:
        xf = x2.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))
        if weight is not None:
            normed = normed * ((1.0 + weight.float()) if centered else weight.float())
        out2.copy_(normed.to(out2.dtype))
        return out
    block_n = triton.next_power_of_2(n)
    w_arg = x2 if weight is None else weight
    _rmsnorm_kernel[(rows,)](
        x2,
        w_arg,
        out2,
        x2.stride(0),
        out2.stride(0),
        n,
        float(eps),
        HAS_WEIGHT=weight is not None,
        CENTERED=centered,
        BLOCK_N=block_n,
        num_warps=8 if block_n >= 4096 else 4,
    )
    return out


def fused_postnorm_add_prenorm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor | None,
    *,
    post_eps: float,
    pre_eps: float,
    residual_out: torch.Tensor,
    normed_out: torch.Tensor | None,
    pre_centered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``residual_out = residual + centered_rmsnorm(y)`` and optional next ``pre_norm(residual_out)``."""
    y2 = y.reshape(-1, y.shape[-1])
    r2 = residual.reshape(-1, residual.shape[-1])
    ro2 = residual_out.reshape(-1, residual_out.shape[-1])
    rows, n = int(y2.shape[0]), int(y2.shape[1])
    if rows == 0:
        return residual_out, normed_out
    if not y2.is_cuda:
        yf = y2.float()
        post = (yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + float(post_eps)) * (1.0 + post_weight.float())).to(
            torch.bfloat16
        )
        res_new = (r2.to(torch.bfloat16) + post).to(torch.bfloat16)
        ro2.copy_(res_new)
        if pre_weight is not None and normed_out is not None:
            rf = res_new.float()
            scale = (1.0 + pre_weight.float()) if pre_centered else pre_weight.float()
            normed = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + float(pre_eps)) * scale).to(torch.bfloat16)
            normed_out.reshape(-1, n).copy_(normed)
        return residual_out, normed_out
    block_n = triton.next_power_of_2(n)
    has_pre = pre_weight is not None and normed_out is not None
    no2 = ro2 if not has_pre else normed_out.reshape(-1, n)
    pw_arg = post_weight if not has_pre else pre_weight
    _fused_postnorm_add_prenorm_kernel[(rows,)](
        y2,
        r2,
        post_weight,
        pw_arg,
        ro2,
        no2,
        y2.stride(0),
        r2.stride(0),
        ro2.stride(0),
        no2.stride(0),
        n,
        float(post_eps),
        float(pre_eps),
        HAS_PRENORM=has_pre,
        PRE_CENTERED=pre_centered,
        BLOCK_N=block_n,
        num_warps=8 if block_n >= 4096 else 4,
    )
    return residual_out, normed_out


def fused_qk_norm_rope_kv_write(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_out: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slots: torch.Tensor | None = None,
    page_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused Q/K RMSNorm + query scaling + optional NeoX RoPE + optional paged KV write."""
    tokens = int(q_in.shape[0])
    if tokens == 0:
        return q_out, k_out
    write_cache = k_cache is not None and v_cache is not None and slots is not None
    has_rope = cos is not None and sin is not None
    if not write_cache and k_out is None:
        raise ValueError("fused_qk_norm_rope_kv_write requires either (k_cache, v_cache, slots) or k_out")
    if write_cache:
        if slots.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"fused_qk_norm_rope_kv_write slots must be int32/int64, got {slots.dtype}")
        if k_cache.dtype != v_cache.dtype:
            raise ValueError(
                f"fused_qk_norm_rope_kv_write requires matching k_cache/v_cache dtypes, "
                f"got {k_cache.dtype} vs {v_cache.dtype}"
            )
    if has_rope:
        cos = cos.contiguous()
        sin = sin.contiguous()

    if not q_in.is_cuda:
        q3 = q_in.reshape(tokens, num_q_heads, head_dim)
        k3 = k_in.reshape(tokens, num_kv_heads, head_dim)
        qf = q3.float()
        qn = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + float(eps))).to(torch.bfloat16) * float(q_scale)
        qn = qn.to(torch.bfloat16)
        kf = k3.float()
        kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + float(eps))).to(torch.bfloat16)
        if has_rope:
            half = head_dim // 2
            c = cos.to(torch.bfloat16)[:, None, :]
            s = sin.to(torch.bfloat16)[:, None, :]
            qn = torch.cat((qn[..., :half] * c - qn[..., half:] * s, qn[..., half:] * c + qn[..., :half] * s), dim=-1)
            kn = torch.cat((kn[..., :half] * c - kn[..., half:] * s, kn[..., half:] * c + kn[..., :half] * s), dim=-1)
        q_out.copy_(qn)
        if write_cache:
            v3 = v_in.reshape(tokens, num_kv_heads, head_dim)
            for t in range(tokens):
                slot = int(slots[t].item())
                if slot < 0:
                    continue
                p, o = divmod(slot, page_size)
                k_val = kn[t].float().clamp(-448.0, 448.0).to(k_cache.dtype) if k_cache.dtype == torch.float8_e4m3fn else kn[t].to(k_cache.dtype)
                v_val = v3[t].float().clamp(-448.0, 448.0).to(v_cache.dtype) if v_cache.dtype == torch.float8_e4m3fn else v3[t].to(v_cache.dtype)
                k_cache[p, o].copy_(k_val)
                v_cache[p, o].copy_(v_val)
        else:
            k_out.copy_(kn)
        return q_out, k_out

    is_fp8 = write_cache and k_cache.dtype == torch.float8_e4m3fn
    kc_arg = k_cache.view(torch.uint8) if is_fp8 else (k_cache if write_cache else q_out)
    vc_arg = v_cache.view(torch.uint8) if is_fp8 else (v_cache if write_cache else q_out)
    kout_arg = q_out if write_cache else k_out
    slots_arg = slots if write_cache else q_out
    cos_arg = cos if has_rope else q_out
    sin_arg = sin if has_rope else q_out
    kc_s0, kc_s1, kc_s2 = (kc_arg.stride(0), kc_arg.stride(1), kc_arg.stride(2)) if write_cache else (0, 0, 0)
    vc_s0, vc_s1, vc_s2 = (vc_arg.stride(0), vc_arg.stride(1), vc_arg.stride(2)) if write_cache else (0, 0, 0)
    kout_s0 = 0 if write_cache else kout_arg.stride(0)

    _fused_qk_norm_rope_kv_kernel[(tokens, num_q_heads + num_kv_heads)](
        q_in,
        k_in,
        v_in,
        q_out,
        kout_arg,
        kc_arg,
        vc_arg,
        slots_arg,
        cos_arg,
        sin_arg,
        q_in.stride(0),
        k_in.stride(0),
        v_in.stride(0),
        q_out.stride(0),
        kout_s0,
        kc_s0,
        kc_s1,
        kc_s2,
        vc_s0,
        vc_s1,
        vc_s2,
        float(eps),
        float(q_scale),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        PAGE_SIZE=page_size,
        HAS_ROPE=has_rope,
        WRITE_CACHE=write_cache,
        IS_FP8_KV=is_fp8,
        num_warps=2,
    )
    return q_out, k_out


def fused_sigmoid_gate(attended: torch.Tensor, gate: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Compute ``out = (attended * sigmoid(gate)).to(bfloat16)`` in one 2D strided launch."""
    rows = int(out.shape[0])
    cols = int(out.shape[1])
    if rows == 0 or cols == 0:
        return out
    a2 = attended.reshape(rows, cols)
    g2 = gate.reshape(rows, cols) if gate.ndim != 2 else gate
    if not a2.is_cuda:
        out.copy_((a2.float() * torch.sigmoid(g2.float())).to(torch.bfloat16))
        return out
    block = 1024
    _fused_sigmoid_gate_kernel[(rows, triton.cdiv(cols, block))](
        a2, g2, out, a2.stride(0), g2.stride(0), out.stride(0), cols, BLOCK_SIZE=block, num_warps=4
    )
    return out


def fused_silu_mul(gate: torch.Tensor, up: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Compute ``out = (silu(gate) * up).to(bfloat16)`` in one 2D strided launch."""
    rows = int(out.shape[0])
    cols = int(out.shape[1])
    if rows == 0 or cols == 0:
        return out
    if not gate.is_cuda:
        out.copy_((torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16))
        return out
    block = 1024
    _fused_silu_mul_kernel[(rows, triton.cdiv(cols, block))](
        gate, up, out, gate.stride(0), up.stride(0), out.stride(0), cols, BLOCK_SIZE=block, num_warps=4
    )
    return out


def fused_softcap_slice(
    raw_logits: torch.Tensor,
    out: torch.Tensor,
    *,
    output_multiplier: float,
    softcap: float,
) -> torch.Tensor:
    """Slice ``raw_logits[:, :vocab]`` and apply ``tanh(x * output_multiplier / softcap) * softcap``."""
    rows, vocab = int(out.shape[0]), int(out.shape[1])
    if rows == 0 or vocab == 0:
        return out
    inv_scale = float(output_multiplier) / float(softcap)
    if not raw_logits.is_cuda:
        out.copy_((torch.tanh(raw_logits[:rows, :vocab].float() * inv_scale) * float(softcap)).to(torch.bfloat16))
        return out
    block = 1024
    _fused_softcap_slice_kernel[(rows, triton.cdiv(vocab, block))](
        raw_logits,
        out,
        raw_logits.stride(0),
        out.stride(0),
        vocab,
        inv_scale,
        float(softcap),
        BLOCK_SIZE=block,
        num_warps=4,
    )
    return out
