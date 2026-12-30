# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 small-M (M <= 16) fused hyperconnection gate kernel.

Stock ``b12x.gemm.hyperconnection_gate`` targets SM120/SM121 only. On SM86/SM89,
falling back to cuBLAS ``torch.mm`` + a separate Triton reduction kernel pays an
extra ``[M, 4*H]`` workspace round-trip and a second kernel launch per
hyperconnection mixer (113 mixers per Qwen3.8 step).

``_hc_gate_fused_small_m_kernel`` computes ``mean_s(bf16(bf16(sigmoid(bf16(src @ W_s^T))) * norm_s))``
in a single Triton launch using Tensor Core tiles, hoisting ``SOURCE`` loads
across all 4 streams when ``S == 4``, matching cuBLAS + Triton within 1 BF16
ULP while eliminating the intermediate workspace traffic and second launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_SMALL_M_BF16 = 16
_SM8X_CCS = ((8, 0), (8, 6), (8, 9))


def is_sm8x_device(device: torch.device) -> bool:
    """Return True when ``device`` is an Ampere/Ada SM80/SM86/SM89 CUDA device."""
    if device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[:2] in _SM8X_CCS


@triton.jit
def _hc_gate_fused_small_m_kernel(
    SOURCE,
    WEIGHT,
    NORM,
    OUT,
    M: tl.constexpr,
    RANK: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused small-M hyperconnection gate: ``mean_s(bf16(bf16(sigmoid(bf16(src @ W_s^T))) * norm_s))``."""
    tl.static_assert(M <= BM)
    tl.static_assert(S >= 1)
    pid_h = tl.program_id(0)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    m_offs = tl.arange(0, BM)
    m_mask = m_offs < M

    if S == 4:
        l0 = tl.zeros((BM, BLOCK_H), dtype=tl.float32)
        l1 = tl.zeros((BM, BLOCK_H), dtype=tl.float32)
        l2 = tl.zeros((BM, BLOCK_H), dtype=tl.float32)
        l3 = tl.zeros((BM, BLOCK_H), dtype=tl.float32)
        w0_base = (0 * H + h_offs).to(tl.int64) * RANK
        w1_base = (1 * H + h_offs).to(tl.int64) * RANK
        w2_base = (2 * H + h_offs).to(tl.int64) * RANK
        w3_base = (3 * H + h_offs).to(tl.int64) * RANK
        for k_start in tl.static_range(0, RANK, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < RANK
            x_ptrs = SOURCE + m_offs[:, None].to(tl.int64) * RANK + k_offs[None, :]
            x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_mask = k_mask[:, None] & h_mask[None, :]
            w0 = tl.load(WEIGHT + w0_base[None, :] + k_offs[:, None], mask=w_mask, other=0.0)
            l0 = tl.dot(x, w0, l0, out_dtype=tl.float32)
            w1 = tl.load(WEIGHT + w1_base[None, :] + k_offs[:, None], mask=w_mask, other=0.0)
            l1 = tl.dot(x, w1, l1, out_dtype=tl.float32)
            w2 = tl.load(WEIGHT + w2_base[None, :] + k_offs[:, None], mask=w_mask, other=0.0)
            l2 = tl.dot(x, w2, l2, out_dtype=tl.float32)
            w3 = tl.load(WEIGHT + w3_base[None, :] + k_offs[:, None], mask=w_mask, other=0.0)
            l3 = tl.dot(x, w3, l3, out_dtype=tl.float32)

        norm_row = m_offs[:, None].to(tl.int64) * (4 * H)
        nm_mask = m_mask[:, None] & h_mask[None, :]
        g0 = tl.sigmoid(l0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        n0 = tl.load(NORM + norm_row + (0 * H + h_offs)[None, :], mask=nm_mask, other=0.0).to(tl.float32)
        acc_out = (g0 * n0).to(tl.bfloat16).to(tl.float32)

        g1 = tl.sigmoid(l1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        n1 = tl.load(NORM + norm_row + (1 * H + h_offs)[None, :], mask=nm_mask, other=0.0).to(tl.float32)
        acc_out += (g1 * n1).to(tl.bfloat16).to(tl.float32)

        g2 = tl.sigmoid(l2.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        n2 = tl.load(NORM + norm_row + (2 * H + h_offs)[None, :], mask=nm_mask, other=0.0).to(tl.float32)
        acc_out += (g2 * n2).to(tl.bfloat16).to(tl.float32)

        g3 = tl.sigmoid(l3.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        n3 = tl.load(NORM + norm_row + (3 * H + h_offs)[None, :], mask=nm_mask, other=0.0).to(tl.float32)
        acc_out += (g3 * n3).to(tl.bfloat16).to(tl.float32)
    else:
        acc_out = tl.zeros((BM, BLOCK_H), dtype=tl.float32)
        for s in tl.static_range(S):
            logits = tl.zeros((BM, BLOCK_H), dtype=tl.float32)
            w_row_base = (s * H + h_offs).to(tl.int64) * RANK
            for k_start in tl.static_range(0, RANK, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < RANK
                x_ptrs = SOURCE + m_offs[:, None].to(tl.int64) * RANK + k_offs[None, :]
                x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                w_ptrs = WEIGHT + w_row_base[None, :] + k_offs[:, None]
                w = tl.load(w_ptrs, mask=k_mask[:, None] & h_mask[None, :], other=0.0)
                logits = tl.dot(x, w, logits, out_dtype=tl.float32)

            logits_bf16 = logits.to(tl.bfloat16).to(tl.float32)
            gate = tl.sigmoid(logits_bf16).to(tl.bfloat16).to(tl.float32)
            norm_ptrs = NORM + m_offs[:, None].to(tl.int64) * (S * H) + (s * H + h_offs)[None, :]
            norm_val = tl.load(norm_ptrs, mask=m_mask[:, None] & h_mask[None, :], other=0.0).to(
                tl.float32
            )
            acc_out += (gate * norm_val).to(tl.bfloat16).to(tl.float32)

    out_val = (acc_out * (1.0 / S)).to(tl.bfloat16)
    out_ptrs = OUT + m_offs[:, None].to(tl.int64) * H + h_offs[None, :]
    tl.store(out_ptrs, out_val, mask=m_mask[:, None] & h_mask[None, :])


__all__ = [
    "_MAX_SMALL_M_BF16",
    "_hc_gate_fused_small_m_kernel",
    "is_sm8x_device",
]
