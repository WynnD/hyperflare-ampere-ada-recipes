# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Headwise RMS normalization and NeoX rotary embeddings into caller-owned storage."""

from __future__ import annotations

import contextlib
import math

import torch
import triton
import triton.language as tl


def _launch_device_context(device: torch.device):
    return (
        torch.cuda.device(device)
        if device.type == "cuda" and torch.cuda.is_available()
        else contextlib.nullcontext()
    )


@triton.jit
def _norm_rope(
    source,
    weight,
    cosine,
    sine,
    output,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    OUT_TOKEN_STRIDE: tl.constexpr,
    OUT_HEAD_STRIDE: tl.constexpr,
    ROTARY: tl.constexpr,
    COS_STRIDE: tl.constexpr,
    SIN_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.arange(0, WIDTH)
    rows64 = rows.to(tl.int64)
    token64 = rows64 // HEADS
    head64 = rows64 % HEADS
    cols64 = columns.to(tl.int64)
    row_mask = rows[:, None] < ROWS
    values = tl.load(
        source + token64[:, None] * TOKEN_STRIDE + head64[:, None] * HEAD_STRIDE + cols64[None, :],
        row_mask,
        0,
    ).to(tl.float32)
    gains = tl.load(weight + cols64).to(tl.float32) + 1.0
    inverse = tl.rsqrt(tl.sum(values * values, 1) / WIDTH + EPS)
    normalized = (values * inverse[:, None] * gains[None, :]).to(tl.bfloat16).to(tl.float32)
    partner_columns = tl.where(
        columns < ROTARY // 2, columns + ROTARY // 2, columns - ROTARY // 2
    )
    partner_columns = tl.where(columns < ROTARY, partner_columns, columns)
    partners = tl.gather(
        normalized, tl.broadcast_to(partner_columns[None, :], (BLOCK_ROWS, WIDTH)), 1
    )
    partners = tl.where(columns[None, :] < ROTARY // 2, -partners, partners)
    valid = row_mask & (columns[None, :] < ROTARY)
    cos = tl.load(cosine + token64[:, None] * COS_STRIDE + cols64[None, :], valid, 0).to(
        tl.float32
    )
    sin = tl.load(sine + token64[:, None] * SIN_STRIDE + cols64[None, :], valid, 0).to(
        tl.float32
    )
    left = (normalized * cos).to(tl.bfloat16).to(tl.float32)
    right = (partners * sin).to(tl.bfloat16).to(tl.float32)
    rotated = (left + right).to(tl.bfloat16).to(tl.float32)
    result = tl.where(columns[None, :] < ROTARY, rotated, normalized)
    tl.store(
        output
        + token64[:, None] * OUT_TOKEN_STRIDE
        + head64[:, None] * OUT_HEAD_STRIDE
        + cols64[None, :],
        result,
        row_mask,
    )


def head_norm_rope(
    source: torch.Tensor,
    weight: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    output: torch.Tensor,
    *,
    eps: float,
) -> None:
    """Write BF16-rounded headwise RMSNorm and partial NeoX RoPE into ``output``."""
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f"head_norm_rope requires finite nonnegative eps, got {eps!r}")
    if (
        source.ndim != 3
        or output.shape != source.shape
        or source.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or source.stride(2) != 1
        or output.stride(2) != 1
    ):
        raise ValueError(
            "head_norm_rope requires matching 3D BF16 source and output with unit inner stride"
        )
    tokens, heads, head_dim = source.shape
    if heads <= 0 or head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(
            f"head_norm_rope requires positive heads and power-of-two head_dim, got ({heads}, {head_dim})"
        )
    if (
        weight.shape != (head_dim,)
        or not weight.is_contiguous()
        or weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            f"head_norm_rope weight must be contiguous 1D BF16/FP32 of length {head_dim}"
        )
    if (
        cosine.ndim != 2
        or sine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] != tokens
        or not 0 < cosine.shape[1] <= head_dim
        or cosine.shape[1] % 2 != 0
        or cosine.stride(1) != 1
        or sine.stride(1) != 1
        or cosine.dtype not in (torch.bfloat16, torch.float32)
        or sine.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            "head_norm_rope cosine and sine must be [tokens, rotary_dim] BF16/FP32 with even rotary_dim <= head_dim"
        )
    device = source.device
    if not source.is_cuda or any(
        t.device != device for t in (weight, cosine, sine, output)
    ):
        raise ValueError("head_norm_rope requires all operands on the same CUDA device")
    if tokens == 0:
        return
    with _launch_device_context(device):
        torch.library.wrap_triton(_norm_rope)[(triton.cdiv(tokens * heads, 4),)](
            source,
            weight,
            cosine,
            sine,
            output,
            tokens * heads,
            heads,
            head_dim,
            source.stride(0),
            source.stride(1),
            output.stride(0),
            output.stride(1),
            cosine.shape[-1],
            cosine.stride(0),
            sine.stride(0),
            float(eps),
            4,
            num_warps=4,
            enable_fp_fusion=False,
        )


__all__ = ["head_norm_rope"]
