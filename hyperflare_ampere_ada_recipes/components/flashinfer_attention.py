# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe FlashInfer FA2 paged and ragged attention for SM80/SM86/SM89.

Provides reusable Ampere (`SM80`, `SM86`) and Ada (`SM89`) attention operators
backed by FlashInfer's FA2 backend with GPU-side Triton planners so variable
sequence lengths, page tables, and inactive rows execute inside static Helios
CUDA graphs with zero host synchronization or runtime allocation:

- ``paged_kv_write``: Triton KV-cache scatter kernel that skips negative slots
  so inactive rows never mutate cached KV state.
- ``FlashInferFA2Workspace``: shared persistent FlashInfer float/int workspace
  and CSR scratch buffers reused sequentially across captured graphs and layers.
- ``FlashInferFA2PagedAttention``: paged prefill/decode FA2 wrapper with
  GPU-side split-KV binary search and optional sliding-window attention.
- ``FlashInferFA2RaggedAttention``: ragged self-attention FA2 wrapper with
  GPU-side planner for non-paged prefill and vision towers.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Sequence
import weakref

import torch
import triton
import triton.language as tl

from .capabilities import require_ampere_or_ada

_ALLOWED_Q_DTYPES = (torch.bfloat16, torch.float16)
_ALLOWED_KV_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_INT32_MAX = 2_147_483_647


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@dataclass(frozen=True)
class FA2AttentionConfig:
    """Validated geometric and dtype contract for a FlashInfer FA2 operator."""

    num_qo_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    max_tokens: int
    batch_size: int
    q_dtype: torch.dtype = torch.bfloat16
    kv_dtype: torch.dtype = torch.bfloat16
    page_size: int | None = None
    max_pages: int | None = None
    causal: bool = True
    window_left: int = -1
    sm_scale: float | None = None

    @property
    def gqa_group(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    @property
    def resolved_sm_scale(self) -> float:
        return (1.0 / math.sqrt(self.head_dim_qk)) if self.sm_scale is None else float(self.sm_scale)


def validate_fa2_attention_config(
    config: FA2AttentionConfig,
    *,
    paged: bool,
    capability: tuple[int, int] | None = None,
) -> FA2AttentionConfig:
    """Fail-closed validation of FA2 geometry, dtypes, and SM80/SM86/SM89 capability."""
    if capability is not None:
        require_ampere_or_ada(capability, context="FlashInfer FA2 attention")
    if config.num_qo_heads <= 0 or config.num_kv_heads <= 0:
        raise ValueError("num_qo_heads and num_kv_heads must be positive integers")
    if config.num_qo_heads % config.num_kv_heads != 0:
        raise ValueError(
            f"num_qo_heads ({config.num_qo_heads}) must be divisible by num_kv_heads ({config.num_kv_heads})"
        )
    if config.head_dim_qk not in _SUPPORTED_HEAD_DIMS or config.head_dim_vo not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim_qk ({config.head_dim_qk}) and head_dim_vo ({config.head_dim_vo}) "
            f"must be in {_SUPPORTED_HEAD_DIMS}"
        )
    if config.max_tokens <= 0 or config.batch_size <= 0:
        raise ValueError("max_tokens and batch_size must be positive integers")
    if config.q_dtype not in _ALLOWED_Q_DTYPES:
        raise ValueError(f"unsupported query dtype {config.q_dtype}; expected one of {_ALLOWED_Q_DTYPES}")
    if config.kv_dtype not in _ALLOWED_KV_DTYPES:
        raise ValueError(f"unsupported KV dtype {config.kv_dtype}; expected one of {_ALLOWED_KV_DTYPES}")
    if config.window_left < -1:
        raise ValueError(f"window_left must be >= -1, got {config.window_left}")
    if config.sm_scale is not None and (not math.isfinite(config.sm_scale) or config.sm_scale <= 0.0):
        raise ValueError(f"sm_scale must be a finite positive float, got {config.sm_scale!r}")
    if paged:
        if config.page_size is None or not _is_power_of_two(config.page_size):
            raise ValueError(f"paged FA2 requires power-of-two page_size > 0, got {config.page_size!r}")
        if config.max_pages is None or config.max_pages <= 0:
            raise ValueError(f"paged FA2 requires max_pages > 0, got {config.max_pages!r}")
    return config


@dataclass(frozen=True)
class FA2PagedPlanResult:
    """Reference CPU output matching ``_flashinfer_fa2_device_plan_kernel``."""

    qo_indptr: tuple[int, ...]
    kv_indptr: tuple[int, ...]
    kv_indices: tuple[int, ...]
    kv_last_len: tuple[int, ...]
    request_indices: tuple[int, ...]
    qo_tile_indices: tuple[int, ...]
    kv_tile_indices: tuple[int, ...]
    o_indptr: tuple[int, ...]
    merge_indptr: tuple[int, ...]
    valid_mask: tuple[int, ...]
    kv_chunk_size: int
    total_num_rows: int


def compute_fa2_paged_plan_reference(
    page_table: Sequence[Sequence[int]],
    cache_seqlens: Sequence[int],
    cu_seqlens_q: Sequence[int],
    *,
    page_size: int,
    gqa_group: int,
    cta_tile_q: int,
    padded_batch_size: int,
    total_num_rows: int,
    window_left: int = -1,
    split_kv: bool = False,
) -> FA2PagedPlanResult:
    """CPU reference of the GPU-side FlashInfer FA2 paged attention planner.

    Matches the exact inactive-row handling, sliding-window effective page
    bound, split-KV binary search, and CTA schedule computed by
    ``_flashinfer_fa2_device_plan_kernel``.
    """
    batch_size = len(cache_seqlens)
    if len(page_table) != batch_size or len(cu_seqlens_q) != batch_size + 1:
        raise ValueError("mismatched batch_size across page_table, cache_seqlens, and cu_seqlens_q")

    qo_indptr = [int(x) for x in cu_seqlens_q]
    actual_total_rows = qo_indptr[batch_size]

    kv_indptr = [0] * (batch_size + 1)
    kv_indices: list[int] = []
    kv_last_len = [0] * batch_size
    max_eff_kv = 1

    for b in range(batch_size):
        seqlen = int(cache_seqlens[b])
        q_len = qo_indptr[b + 1] - qo_indptr[b]
        if seqlen > 0 and q_len > 0:
            n_pages = (seqlen + page_size - 1) // page_size
            last_len = ((seqlen - 1) % page_size) + 1
            for p in range(n_pages):
                kv_indices.append(int(page_table[b][p]))
        else:
            n_pages = 0
            last_len = 0
        kv_indptr[b + 1] = len(kv_indices)
        kv_last_len[b] = last_len
        if window_left >= 0:
            win_pages = (window_left + cta_tile_q + page_size - 1) // page_size
            eff = min(win_pages, n_pages)
        else:
            eff = n_pages
        max_eff_kv = max(max_eff_kv, eff)

    kv_chunk_pages = 1
    if split_kv:
        min_chunk = max(128 // page_size, 1)
        lo = min_chunk
        hi = max(max_eff_kv, min_chunk)
        for _ in range(16):
            mid = (lo + hi) // 2
            total_ctas = 0
            for b in range(batch_size):
                q_len = qo_indptr[b + 1] - qo_indptr[b]
                n_pages = kv_indptr[b + 1] - kv_indptr[b]
                if q_len > 0 and n_pages > 0:
                    if window_left >= 0:
                        win_pages = (window_left + cta_tile_q + page_size - 1) // page_size
                        eff = min(win_pages, n_pages)
                    else:
                        eff = n_pages
                    eff = max(eff, 1)
                    num_tiles_q = (q_len * gqa_group + cta_tile_q - 1) // cta_tile_q
                    num_chunks = (eff + mid - 1) // mid
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= padded_batch_size:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk_pages = hi
        kv_chunk_size = kv_chunk_pages * page_size
    else:
        kv_chunk_size = _INT32_MAX

    req_idx = [0] * padded_batch_size
    qo_tile = [0] * padded_batch_size
    kv_tile = [0] * padded_batch_size
    o_indptr = [0] * (batch_size + 1)
    merge_indptr = [0] * (total_num_rows + 1) if split_kv else []

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    for b in range(batch_size):
        q_len = qo_indptr[b + 1] - qo_indptr[b]
        n_pages = kv_indptr[b + 1] - kv_indptr[b]
        has_work = q_len > 0 and n_pages > 0
        if has_work:
            if window_left >= 0:
                win_pages = (window_left + cta_tile_q + page_size - 1) // page_size
                eff = min(win_pages, n_pages)
            else:
                eff = n_pages
            eff = max(eff, 1)
            num_tiles_q = (q_len * gqa_group + cta_tile_q - 1) // cta_tile_q
            num_chunks = (eff + kv_chunk_pages - 1) // kv_chunk_pages if split_kv else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                if cta_cursor >= padded_batch_size:
                    raise ValueError(
                        f"CTA count exceeded padded_batch_size ({padded_batch_size}) for request {b}"
                    )
                req_idx[cta_cursor] = b
                qo_tile[cta_cursor] = qt
                kv_tile[cta_cursor] = kt
                cta_cursor += 1
        if split_kv:
            for _ in range(q_len):
                o_cursor += num_chunks
                row_cursor += 1
                if row_cursor <= total_num_rows:
                    merge_indptr[row_cursor] = o_cursor
        else:
            o_cursor += q_len if has_work else 0
        o_indptr[b + 1] = o_cursor

    if split_kv:
        while row_cursor < total_num_rows:
            row_cursor += 1
            merge_indptr[row_cursor] = o_cursor

    valid_mask = tuple(1 if i < cta_cursor else 0 for i in range(padded_batch_size))
    return FA2PagedPlanResult(
        qo_indptr=tuple(qo_indptr),
        kv_indptr=tuple(kv_indptr),
        kv_indices=tuple(kv_indices),
        kv_last_len=tuple(kv_last_len),
        request_indices=tuple(req_idx),
        qo_tile_indices=tuple(qo_tile),
        kv_tile_indices=tuple(kv_tile),
        o_indptr=tuple(o_indptr),
        merge_indptr=tuple(merge_indptr),
        valid_mask=valid_mask,
        kv_chunk_size=kv_chunk_size,
        total_num_rows=actual_total_rows,
    )


@triton.jit
def _fp32_to_e4m3fn_u8(x):
    """Bit-exact RNE conversion from FP32 to IEEE E4M3FN (uint8), clamped to [-448, 448].

    Runs purely in FP32/INT32 ALU instructions so SM80/SM86 (where Triton rejects
    native ``fp8e4nv`` pointers) and SM89 execute the same zero-allocation path.
    """
    x_clean = tl.where(x == x, x, 0.0)
    x_clamped = tl.clamp(x_clean, -448.0, 448.0)
    bits = x_clamped.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    abs_bits = bits & 0x7FFFFFFF
    abs_f = abs_bits.to(tl.float32, bitcast=True)
    # Adding 2^14 aligns the FP32 ULP to 2^-9 (E4M3FN smallest subnormal) with hardware RNE.
    sub_u8 = (abs_f + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    lsb = (abs_bits >> 20) & 1
    norm_u8 = ((abs_bits + 0x7FFFF + lsb) >> 20) - 960
    mag = tl.where(abs_bits < 0x3C800000, sub_u8, norm_u8)
    return (sign | mag).to(tl.uint8)


@triton.jit
def _kv_write_kernel(
    key_ptr,
    value_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slots_ptr,
    stride_k_t,
    stride_k_h,
    stride_k_d,
    stride_v_t,
    stride_v_h,
    stride_v_d,
    stride_kc_p,
    stride_kc_t,
    stride_kc_h,
    stride_kc_d,
    stride_vc_p,
    stride_vc_t,
    stride_vc_h,
    stride_vc_d,
    NUM_KV_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    IS_FP8_KV: tl.constexpr = False,
):
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    page = slot // PAGE_SIZE
    off = slot % PAGE_SIZE
    offs_dk = tl.arange(0, D_K).to(tl.int64)
    offs_dv = tl.arange(0, D_V).to(tl.int64)
    for h in range(NUM_KV_HEADS):
        k_val = tl.load(key_ptr + tok * stride_k_t + h * stride_k_h + offs_dk * stride_k_d)
        if IS_FP8_KV:
            k_out = _fp32_to_e4m3fn_u8(k_val.to(tl.float32))
        else:
            k_out = k_val.to(k_cache_ptr.dtype.element_ty)
        tl.store(
            k_cache_ptr + page * stride_kc_p + off * stride_kc_t + h * stride_kc_h + offs_dk * stride_kc_d,
            k_out,
        )
        v_val = tl.load(value_ptr + tok * stride_v_t + h * stride_v_h + offs_dv * stride_v_d)
        if IS_FP8_KV:
            v_out = _fp32_to_e4m3fn_u8(v_val.to(tl.float32))
        else:
            v_out = v_val.to(v_cache_ptr.dtype.element_ty)
        tl.store(
            v_cache_ptr + page * stride_vc_p + off * stride_vc_t + h * stride_vc_h + offs_dv * stride_vc_d,
            v_out,
        )


def paged_kv_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter ``(tokens, kv_heads, head_dim)`` K/V tensors into NHD paged caches.

    Accepts ``int32`` or ``int64`` ``slot_mapping`` indices and performs 64-bit
    cache-offset arithmetic so large strided views do not overflow signed
    32-bit offsets. Tokens with ``slot_mapping[i] < 0`` are skipped without
    mutating KV storage. Values written to ``float8_e4m3fn`` caches are clamped
    to ``[-448.0, 448.0]`` and bit-exact RNE packed via ``uint8`` views so
    SM80/SM86 (where Triton rejects ``fp8e4nv`` pointers) and SM89 work
    without temporary GPU allocations.
    """
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must be 3D tensors [num_tokens, num_kv_heads, head_dim]")
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("k_cache and v_cache must be 4D NHD tensors [num_pages, page_size, num_kv_heads, head_dim]")
    if k_cache.dtype != v_cache.dtype:
        raise ValueError(f"k_cache dtype ({k_cache.dtype}) and v_cache dtype ({v_cache.dtype}) must match")
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != key.shape[0]:
        raise ValueError("slot_mapping must be 1D with length equal to key.shape[0]")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slot_mapping must have dtype int32 or int64, got {slot_mapping.dtype}")
    num_tokens, num_kv_heads, d_k = key.shape
    d_v = value.shape[2]
    if value.shape[0] != num_tokens or value.shape[1] != num_kv_heads:
        raise ValueError("key and value must match on [num_tokens, num_kv_heads]")
    if k_cache.shape[2] != num_kv_heads or k_cache.shape[3] != d_k:
        raise ValueError("k_cache head count and head_dim must match key")
    if v_cache.shape[2] != num_kv_heads or v_cache.shape[3] != d_v or v_cache.shape[1] != k_cache.shape[1]:
        raise ValueError("v_cache layout must match value and k_cache page_size")
    if not (_is_power_of_two(d_k) and _is_power_of_two(d_v)):
        raise ValueError(f"paged_kv_write requires power-of-two head dims, got d_k={d_k}, d_v={d_v}")
    if num_tokens == 0:
        return
    is_fp8_kv = k_cache.dtype == torch.float8_e4m3fn
    k_dst = k_cache.view(torch.uint8) if is_fp8_kv else k_cache
    v_dst = v_cache.view(torch.uint8) if is_fp8_kv else v_cache
    page_size = k_dst.shape[1]
    torch.library.wrap_triton(_kv_write_kernel)[(num_tokens,)](
        key,
        value,
        k_dst,
        v_dst,
        slot_mapping,
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        k_dst.stride(0),
        k_dst.stride(1),
        k_dst.stride(2),
        k_dst.stride(3),
        v_dst.stride(0),
        v_dst.stride(1),
        v_dst.stride(2),
        v_dst.stride(3),
        NUM_KV_HEADS=num_kv_heads,
        PAGE_SIZE=page_size,
        D_K=d_k,
        D_V=d_v,
        IS_FP8_KV=is_fp8_kv,
        num_warps=4,
    )


@triton.jit
def _flashinfer_fa2_device_plan_kernel(
    pt_ptr,
    seqlens_ptr,
    cu_ptr,
    stride_pt_b,
    stride_pt_p,
    qo_indptr_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_len_ptr,
    req_idx_ptr,
    qo_tile_ptr,
    kv_tile_ptr,
    o_indptr_ptr,
    kv_chunk_ptr,
    total_rows_ptr,
    merge_indptr_ptr,
    valid_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    PADDED_BATCH_SIZE: tl.constexpr,
    TOTAL_NUM_ROWS: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    for b in range(BATCH_SIZE + 1):
        tl.store(qo_indptr_ptr + b, tl.load(cu_ptr + b))
    actual_total_rows = tl.load(cu_ptr + BATCH_SIZE)
    tl.store(total_rows_ptr, actual_total_rows)

    kv_cursor = 0
    max_eff_kv = 1
    tl.store(kv_indptr_ptr + 0, 0)
    for b in range(BATCH_SIZE):
        seqlen = tl.load(seqlens_ptr + b)
        q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        if (seqlen > 0) & (q_len > 0):
            n_pages = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE
            last_len = ((seqlen - 1) % PAGE_SIZE) + 1
        else:
            n_pages = 0
            last_len = 0
        for p in range(n_pages):
            page_id = tl.load(pt_ptr + b * stride_pt_b + p * stride_pt_p)
            tl.store(kv_indices_ptr + kv_cursor + p, page_id)
        kv_cursor += n_pages
        tl.store(kv_indptr_ptr + b + 1, kv_cursor)
        tl.store(kv_last_len_ptr + b, last_len)
        if WINDOW_LEFT >= 0:
            win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
            eff = tl.minimum(win_pages, n_pages)
        else:
            eff = n_pages
        max_eff_kv = tl.maximum(max_eff_kv, eff)

    kv_chunk_pages = 1
    if SPLIT_KV:
        min_chunk = tl.maximum(128 // PAGE_SIZE, 1)
        lo = min_chunk
        hi = tl.maximum(max_eff_kv, min_chunk)
        for _ in range(16):
            mid = (lo + hi) // 2
            total_ctas = 0
            for b in range(BATCH_SIZE):
                q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
                n_pages = tl.load(kv_indptr_ptr + b + 1) - tl.load(kv_indptr_ptr + b)
                if (q_len > 0) & (n_pages > 0):
                    if WINDOW_LEFT >= 0:
                        win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
                        eff = tl.minimum(win_pages, n_pages)
                    else:
                        eff = n_pages
                    eff = tl.maximum(eff, 1)
                    num_tiles_q = (q_len * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
                    num_chunks = (eff + mid - 1) // mid
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= PADDED_BATCH_SIZE:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk_pages = hi
        tl.store(kv_chunk_ptr, kv_chunk_pages * PAGE_SIZE)
    else:
        tl.store(kv_chunk_ptr, 2147483647)

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    tl.store(o_indptr_ptr + 0, 0)
    if SPLIT_KV:
        tl.store(merge_indptr_ptr + 0, 0)

    for b in range(BATCH_SIZE):
        q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        n_pages = tl.load(kv_indptr_ptr + b + 1) - tl.load(kv_indptr_ptr + b)
        has_work = (q_len > 0) & (n_pages > 0)
        if has_work:
            if WINDOW_LEFT >= 0:
                win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
                eff = tl.minimum(win_pages, n_pages)
            else:
                eff = n_pages
            eff = tl.maximum(eff, 1)
            num_tiles_q = (q_len * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
            num_chunks = (eff + kv_chunk_pages - 1) // kv_chunk_pages if SPLIT_KV else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                tl.store(req_idx_ptr + cta_cursor, b)
                tl.store(qo_tile_ptr + cta_cursor, qt)
                tl.store(kv_tile_ptr + cta_cursor, kt)
                cta_cursor += 1
        if SPLIT_KV:
            for _ in range(q_len):
                o_cursor += num_chunks
                row_cursor += 1
                tl.store(merge_indptr_ptr + row_cursor, o_cursor)
        else:
            o_cursor += q_len if has_work else 0
        tl.store(o_indptr_ptr + b + 1, o_cursor)

    if SPLIT_KV:
        while row_cursor < TOTAL_NUM_ROWS:
            row_cursor += 1
            tl.store(merge_indptr_ptr + row_cursor, o_cursor)

    for i in range(PADDED_BATCH_SIZE):
        tl.store(valid_mask_ptr + i, (i < cta_cursor).to(tl.uint8))


@triton.jit
def _flashinfer_fa2_ragged_device_plan_kernel(
    cu_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    req_idx_ptr,
    qo_tile_ptr,
    kv_tile_ptr,
    o_indptr_ptr,
    kv_chunk_ptr,
    total_rows_ptr,
    merge_indptr_ptr,
    valid_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    PADDED_BATCH_SIZE: tl.constexpr,
    TOTAL_NUM_ROWS: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    for b in range(BATCH_SIZE + 1):
        val = tl.load(cu_ptr + b)
        tl.store(qo_indptr_ptr + b, val)
        tl.store(kv_indptr_ptr + b, val)
    actual_total_rows = tl.load(cu_ptr + BATCH_SIZE)
    tl.store(total_rows_ptr, actual_total_rows)

    max_kv = 1
    for b in range(BATCH_SIZE):
        seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        max_kv = tl.maximum(max_kv, seq)

    kv_chunk = 2147483647
    if SPLIT_KV:
        min_chunk = 128
        lo = 1
        hi = tl.maximum((max_kv + min_chunk - 1) // min_chunk, 1)
        for _ in range(16):
            mid = (lo + hi) // 2
            chunk_toks = mid * min_chunk
            total_ctas = 0
            for b in range(BATCH_SIZE):
                seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
                if seq > 0:
                    num_tiles_q = (seq * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
                    num_chunks = (seq + chunk_toks - 1) // chunk_toks
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= PADDED_BATCH_SIZE:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk = hi * min_chunk
        tl.store(kv_chunk_ptr, kv_chunk)
    else:
        tl.store(kv_chunk_ptr, 2147483647)

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    tl.store(o_indptr_ptr + 0, 0)
    if SPLIT_KV:
        tl.store(merge_indptr_ptr + 0, 0)

    for b in range(BATCH_SIZE):
        seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        if seq > 0:
            num_tiles_q = (seq * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
            num_chunks = (seq + kv_chunk - 1) // kv_chunk if SPLIT_KV else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                tl.store(req_idx_ptr + cta_cursor, b)
                tl.store(qo_tile_ptr + cta_cursor, qt)
                tl.store(kv_tile_ptr + cta_cursor, kt)
                cta_cursor += 1
        if SPLIT_KV:
            for _ in range(seq):
                o_cursor += num_chunks
                row_cursor += 1
                tl.store(merge_indptr_ptr + row_cursor, o_cursor)
        else:
            o_cursor += seq
        tl.store(o_indptr_ptr + b + 1, o_cursor)

    if SPLIT_KV:
        while row_cursor < TOTAL_NUM_ROWS:
            row_cursor += 1
            tl.store(merge_indptr_ptr + row_cursor, o_cursor)

    for i in range(PADDED_BATCH_SIZE):
        tl.store(valid_mask_ptr + i, (i < cta_cursor).to(tl.uint8))


class FlashInferFA2Workspace:
    """Shared persistent FlashInfer workspace reused sequentially across captured graphs and layers."""

    def __init__(
        self,
        device: torch.device,
        *,
        float_bytes: int = 32 << 20,
        int_bytes: int = 8 << 20,
    ) -> None:
        from ignition.preparation.persistent import persistent_empty

        if float_bytes <= 0 or int_bytes <= 0:
            raise ValueError("FlashInfer workspace sizes must be positive")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            require_ampere_or_ada(
                torch.cuda.get_device_capability(self.device),
                context="FlashInferFA2Workspace",
            )
        self.float_buf = persistent_empty((float_bytes,), torch.uint8, self.device)
        self.int_buf = persistent_empty((int_bytes,), torch.uint8, self.device)
        self._csr_cache: dict[
            tuple[int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._wrapper_keys: dict[tuple, int] = {}
        self._wrapper_slots: dict[int, tuple] = {}
        self._pinned_int_mirror: torch.Tensor | None = None

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        csr = tuple(t for bufs in self._csr_cache.values() for t in bufs)
        return (self.float_buf, self.int_buf, *csr)

    def wrapper_slot(self, kind: str, key: tuple) -> tuple[int, tuple]:
        """Return the slot and identity of the next wrapper of ``kind`` with configuration ``key``.

        The slot derives from the kind, the configuration, and how many
        wrappers with the same kind and configuration this workspace has
        already committed. It does not depend on a heap address, on wrappers
        of other configurations, or on earlier workspaces, so a later
        preparation with the same configuration reuses the same slots and its
        compiled forwards. Call ``commit_wrapper_slot`` once the wrapper is
        registered; a registration that fails leaves the count unchanged.
        """
        built = self._wrapper_keys.get((kind, key), 0)
        identity = (kind, key, built)
        digest = hashlib.blake2b(repr(identity).encode("utf-8"), digest_size=8).digest()
        # A positive int64 that never equals zero.
        slot = (int.from_bytes(digest, "big") >> 3) | (1 << 61)
        prior = self._wrapper_slots.setdefault(slot, identity)
        if prior != identity:
            raise RuntimeError(f"FlashInfer FA2 wrapper slot collision for {identity!r}")
        return slot, identity

    def commit_wrapper_slot(self, identity: tuple) -> None:
        """Count a wrapper whose slot was registered under ``identity``."""
        kind, key, built = identity
        self._wrapper_keys[(kind, key)] = built + 1

    def pinned_int_mirror(self) -> torch.Tensor:
        """Return one host mirror of the int workspace, pinned on CUDA, shared by every wrapper."""
        if self._pinned_int_mirror is None:
            self._pinned_int_mirror = torch.empty(
                self.int_buf.shape,
                dtype=self.int_buf.dtype,
                device="cpu",
                pin_memory=self.device.type == "cuda",
            )
        return self._pinned_int_mirror

    def csr_buffers(
        self,
        batch_size: int,
        max_pages: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from ignition.preparation.persistent import persistent_empty

        if batch_size <= 0 or max_pages <= 0:
            raise ValueError("batch_size and max_pages must be positive")
        key = (int(batch_size), int(max_pages))
        bufs = self._csr_cache.get(key)
        if bufs is None:
            bufs = (
                persistent_empty((batch_size + 1,), torch.int32, self.device),
                persistent_empty((batch_size + 1,), torch.int32, self.device),
                persistent_empty((max(1, batch_size * max_pages),), torch.int32, self.device),
                persistent_empty((batch_size,), torch.int32, self.device),
            )
            self._csr_cache[key] = bufs
        return bufs


# A compiled forward names its FA2 wrapper by an integer slot, never by ``id(wrapper)``.
# Dynamo specializes this attribute into a static guard and bakes it into the traced graph
# as the ``wrapper_id`` argument of the ``ampere_ada::flashinfer_fa2_*`` custom ops. Ignition
# compiles each forward once and restores the saved artifact on other ranks and later
# launches, so a heap address (which differs per rank and per process) fails the guard at
# load. ``FlashInferFA2Workspace.wrapper_slot`` derives a slot from the wrapper kind and
# configuration; each rank builds the same configurations and binds the same slot to its
# own wrapper.
_FLASHINFER_PAGED_WRAPPERS: dict[int, object] = {}
_FLASHINFER_RAGGED_WRAPPERS: dict[int, object] = {}
_FLASHINFER_PAGED_OWNERS: dict[int, weakref.ref] = {}
_FLASHINFER_RAGGED_OWNERS: dict[int, weakref.ref] = {}


def _register_wrapper(
    registry: dict[int, object],
    owners: dict[int, weakref.ref],
    workspace: FlashInferFA2Workspace,
    slot: int,
    identity: tuple,
    owner: object,
    wrapper: object,
) -> None:
    """Bind ``slot`` to ``wrapper`` and count it under ``identity``.

    A slot already bound by a live attention object of another workspace is
    refused, so a compiled forward of that workspace keeps its own wrapper.
    """
    prior = owners.get(slot)
    if prior is not None:
        live = prior()
        if live is not None and live is not owner:
            raise RuntimeError(
                f"two live FA2 attention objects bind wrapper slot {slot}"
            )
    registry[slot] = wrapper
    owners[slot] = weakref.ref(owner)
    workspace.commit_wrapper_slot(identity)


def _release_wrapper(
    registry: dict[int, object], owners: dict[int, weakref.ref], slot: int, wrapper: object
) -> None:
    """Forget ``slot`` unless a younger wrapper of the same configuration has taken it."""
    if registry.get(slot) is wrapper:
        del registry[slot]
        del owners[slot]


@torch.library.custom_op("ampere_ada::flashinfer_fa2_run", mutates_args=("output", "float_buf"))
def _op_flashinfer_fa2_run(
    wrapper_id: int,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
) -> None:
    _FLASHINFER_PAGED_WRAPPERS[wrapper_id].run(q, (k_cache, v_cache), out=output)


@_op_flashinfer_fa2_run.register_fake
def _fake_flashinfer_fa2_run(
    wrapper_id, q, k_cache, v_cache, output, int_buf, float_buf, qo_indptr, kv_indptr, kv_indices, kv_last_len,
):
    del wrapper_id, q, k_cache, v_cache, output, int_buf, float_buf, qo_indptr, kv_indptr, kv_indices, kv_last_len


@torch.library.custom_op("ampere_ada::flashinfer_fa2_run_lse", mutates_args=("output", "lse", "float_buf"))
def _op_flashinfer_fa2_run_lse(
    wrapper_id: int,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
) -> None:
    _FLASHINFER_PAGED_WRAPPERS[wrapper_id].run(
        q, (k_cache, v_cache), out=output, lse=lse, return_lse=True,
    )


@_op_flashinfer_fa2_run_lse.register_fake
def _fake_flashinfer_fa2_run_lse(
    wrapper_id, q, k_cache, v_cache, output, lse, int_buf, float_buf, qo_indptr, kv_indptr, kv_indices, kv_last_len,
):
    del wrapper_id, q, k_cache, v_cache, output, lse, int_buf, float_buf, qo_indptr, kv_indptr, kv_indices, kv_last_len


@torch.library.custom_op("ampere_ada::flashinfer_fa2_ragged_run", mutates_args=("output", "float_buf"))
def _op_flashinfer_fa2_ragged_run(
    wrapper_id: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
) -> None:
    _FLASHINFER_RAGGED_WRAPPERS[wrapper_id].run(q, k, v, out=output)


@_op_flashinfer_fa2_ragged_run.register_fake
def _fake_flashinfer_fa2_ragged_run(
    wrapper_id, q, k, v, output, int_buf, float_buf, qo_indptr, kv_indptr,
):
    del wrapper_id, q, k, v, output, int_buf, float_buf, qo_indptr, kv_indptr


def _unpack_plan_info(plan_info: Sequence[int]) -> tuple[int, ...]:
    plan = tuple(int(x) for x in plan_info)
    if len(plan) != 15:
        raise RuntimeError(
            f"unexpected FlashInfer FA2 _plan_info length {len(plan)}; expected 15 fields"
        )
    return plan


class FlashInferFA2PagedAttention:
    """CUDA-graph-safe FlashInfer FA2 paged attention for SM80, SM86, and SM89."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        page_size: int,
        max_tokens: int,
        batch_size: int,
        max_pages: int,
        workspace: FlashInferFA2Workspace,
        k_cache_sample: torch.Tensor,
        v_cache_sample: torch.Tensor,
        q_dtype: torch.dtype = torch.bfloat16,
        kv_dtype: torch.dtype = torch.bfloat16,
        causal: bool = True,
        window_left: int = -1,
        sm_scale: float | None = None,
        disable_split_kv: bool | None = None,
    ) -> None:
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        capability = (
            torch.cuda.get_device_capability(workspace.device)
            if workspace.device.type == "cuda"
            else None
        )
        cfg = validate_fa2_attention_config(
            FA2AttentionConfig(
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                page_size=page_size,
                max_tokens=max_tokens,
                batch_size=batch_size,
                max_pages=max_pages,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                causal=causal,
                window_left=window_left,
                sm_scale=sm_scale,
            ),
            paged=True,
            capability=capability,
        )
        self.config = cfg
        self.num_qo_heads = cfg.num_qo_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim_qk = cfg.head_dim_qk
        self.head_dim_vo = cfg.head_dim_vo
        self.page_size = page_size
        self.max_tokens = cfg.max_tokens
        self.batch_size = cfg.batch_size
        self.max_pages = max_pages
        self.causal = cfg.causal
        self.window_left = cfg.window_left
        self.sm_scale = cfg.resolved_sm_scale
        self.disable_split_kv = (max_tokens >= 256) if disable_split_kv is None else bool(disable_split_kv)
        self.device = workspace.device

        qo_buf, kv_indptr_buf, kv_indices_buf, kv_last_len_buf = workspace.csr_buffers(batch_size, max_pages)
        self.qo_indptr_buf = qo_buf
        self.paged_kv_indptr_buf = kv_indptr_buf
        self.paged_kv_indices_buf = kv_indices_buf
        self.paged_kv_last_page_len_buf = kv_last_len_buf

        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            workspace.float_buf,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=qo_buf,
            paged_kv_indptr_buf=kv_indptr_buf,
            paged_kv_indices_buf=kv_indices_buf,
            paged_kv_last_page_len_buf=kv_last_len_buf,
            backend="fa2",
        )
        # Share one int workspace across every wrapper. FlashInfer plans from a pinned
        # host copy of that buffer, so rebind through its API and then point every
        # wrapper at one shared host copy instead of keeping one per wrapper.
        self.wrapper.reset_workspace_buffer(workspace.float_buf, workspace.int_buf)
        self.wrapper._pin_memory_int_workspace_buffer = workspace.pinned_int_mirror()

        qo_h = torch.zeros(batch_size + 1, dtype=torch.int32)
        qo_h[1:] = max_tokens
        dummy_pages = min(max_pages, 32)
        kv_indptr_h = torch.arange(batch_size + 1, dtype=torch.int32) * dummy_pages
        kv_indices_h = torch.zeros(max(1, batch_size * dummy_pages), dtype=torch.int32)
        kv_last_h = torch.full((batch_size,), page_size, dtype=torch.int32)

        self._int_buf = self.wrapper._int_workspace_buffer
        self._float_buf = workspace.float_buf
        self._check_workspace_capacity(
            qo_h, kv_indptr_h, kv_indices_h, kv_last_h,
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo, page_size=page_size, causal=causal, window_left=window_left,
        )

        self.wrapper.plan(
            qo_h,
            kv_indptr_h,
            kv_indices_h,
            kv_last_h,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            page_size=page_size,
            causal=causal,
            window_left=window_left,
            sm_scale=self.sm_scale,
            q_data_type=q_dtype,
            kv_data_type=kv_dtype,
            o_data_type=q_dtype,
            disable_split_kv=self.disable_split_kv,
        )
        (
            self.padded_batch_size,
            self.total_num_rows,
            self.total_num_rows_offset,
            self.cta_tile_q,
            self.request_indices_offset,
            self.qo_tile_indices_offset,
            self.kv_tile_indices_offset,
            self.merge_indptr_offset,
            self.o_indptr_offset,
            self.kv_chunk_size_ptr_offset,
            self.v_offset,
            self.s_offset,
            self.block_valid_mask_offset,
            self.enable_cuda_graph,
            self.split_kv,
        ) = _unpack_plan_info(self.wrapper._plan_info)

        int_end = max(
            self.request_indices_offset + 4 * self.padded_batch_size,
            self.qo_tile_indices_offset + 4 * self.padded_batch_size,
            self.kv_tile_indices_offset + 4 * self.padded_batch_size,
            self.o_indptr_offset + 4 * (self.batch_size + 1),
            self.kv_chunk_size_ptr_offset + 4,
            self.total_num_rows_offset + 4,
            self.block_valid_mask_offset + self.padded_batch_size,
            (self.merge_indptr_offset + 4 * (self.total_num_rows + 1)) if self.split_kv else 0,
        )
        if int_end > self._int_buf.nbytes:
            raise ValueError(
                f"FlashInfer FA2 int workspace requires {int_end} bytes, got {self._int_buf.nbytes}"
            )

        q_warm = torch.zeros((max_tokens, num_qo_heads, head_dim_qk), dtype=q_dtype, device=self.device)
        o_warm = torch.zeros((max_tokens, num_qo_heads, head_dim_vo), dtype=q_dtype, device=self.device)
        self.wrapper.run(q_warm, (k_cache_sample, v_cache_sample), out=o_warm)
        torch.cuda.synchronize(self.device)
        self._wrapper_id, identity = workspace.wrapper_slot(
            "paged",
            (
                self.num_qo_heads, self.num_kv_heads, self.head_dim_qk, self.head_dim_vo,
                self.page_size, self.max_tokens, self.batch_size, self.max_pages,
                self.config.q_dtype, self.config.kv_dtype, self.causal, self.window_left,
                self.sm_scale, self.disable_split_kv,
            ),
        )
        _register_wrapper(
            _FLASHINFER_PAGED_WRAPPERS, _FLASHINFER_PAGED_OWNERS, workspace,
            self._wrapper_id, identity, self, self.wrapper,
        )
        weakref.finalize(
            self, _release_wrapper, _FLASHINFER_PAGED_WRAPPERS, _FLASHINFER_PAGED_OWNERS,
            self._wrapper_id, self.wrapper,
        )

    def _check_workspace_capacity(self, qo_indptr, kv_indptr, kv_indices, kv_last_len, **geometry):
        """Fail closed when the shared workspace is smaller than the pinned plan needs.

        The CUDA-graph plan fixes the padded batch and row capacities, so a plan
        computed for the same dummy batch bounds every replayed plan. A missing
        or unsupported ``workspace_size`` API is rejected because the capacity
        cannot be verified.
        """
        query = getattr(self.wrapper, "workspace_size", None)
        if not callable(query):
            raise ValueError(
                "FlashInfer FA2 workspace_size is unavailable; cannot verify shared workspace capacity"
            )
        try:
            float_bytes, int_bytes = query(
                qo_indptr, kv_indptr, kv_indices, kv_last_len,
                sm_scale=self.sm_scale, q_data_type=self.config.q_dtype,
                kv_data_type=self.config.kv_dtype, o_data_type=self.config.q_dtype,
                disable_split_kv=self.disable_split_kv, **geometry,
            )
        except NotImplementedError as error:
            raise ValueError(
                "FlashInfer FA2 workspace_size is unsupported for this plan; cannot verify "
                "shared workspace capacity"
            ) from error
        if int_bytes > self._int_buf.nbytes or float_bytes > self._float_buf.nbytes:
            raise ValueError(
                f"FlashInfer FA2 plan needs {float_bytes} float and {int_bytes} int workspace bytes, "
                f"got {self._float_buf.nbytes} and {self._int_buf.nbytes}"
            )

    def plan_device(
        self,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
    ) -> None:
        ib = self._int_buf
        req_idx = ib[self.request_indices_offset : self.request_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        qo_tile = ib[self.qo_tile_indices_offset : self.qo_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        kv_tile = ib[self.kv_tile_indices_offset : self.kv_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        o_indptr = ib[self.o_indptr_offset : self.o_indptr_offset + 4 * (self.batch_size + 1)].view(torch.int32)
        kv_chunk = ib[self.kv_chunk_size_ptr_offset : self.kv_chunk_size_ptr_offset + 4].view(torch.int32)
        total_rows = ib[self.total_num_rows_offset : self.total_num_rows_offset + 4].view(torch.int32)
        valid_mask = ib[self.block_valid_mask_offset : self.block_valid_mask_offset + self.padded_batch_size]
        merge_indptr = (
            ib[self.merge_indptr_offset : self.merge_indptr_offset + 4 * (self.total_num_rows + 1)].view(torch.int32)
            if self.split_kv
            else o_indptr
        )
        torch.library.wrap_triton(_flashinfer_fa2_device_plan_kernel)[(1,)](
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            page_table.stride(0),
            page_table.stride(1),
            self.qo_indptr_buf,
            self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf,
            self.paged_kv_last_page_len_buf,
            req_idx,
            qo_tile,
            kv_tile,
            o_indptr,
            kv_chunk,
            total_rows,
            merge_indptr,
            valid_mask,
            BATCH_SIZE=self.batch_size,
            PAGE_SIZE=self.page_size,
            GQA_GROUP=self.num_qo_heads // self.num_kv_heads,
            CTA_TILE_Q=self.cta_tile_q,
            PADDED_BATCH_SIZE=self.padded_batch_size,
            TOTAL_NUM_ROWS=self.total_num_rows,
            WINDOW_LEFT=self.window_left,
            SPLIT_KV=bool(self.split_kv),
            num_warps=1,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        *,
        lse: torch.Tensor | None = None,
        already_planned: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not already_planned:
            self.plan_device(page_table, cache_seqlens, cu_seqlens_q)
        if lse is not None:
            _op_flashinfer_fa2_run_lse(
                self._wrapper_id,
                q,
                k_cache,
                v_cache,
                output,
                lse,
                self._int_buf,
                self._float_buf,
                self.qo_indptr_buf,
                self.paged_kv_indptr_buf,
                self.paged_kv_indices_buf,
                self.paged_kv_last_page_len_buf,
            )
            return output, lse
        _op_flashinfer_fa2_run(
            self._wrapper_id,
            q,
            k_cache,
            v_cache,
            output,
            self._int_buf,
            self._float_buf,
            self.qo_indptr_buf,
            self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf,
            self.paged_kv_last_page_len_buf,
        )
        return output


class FlashInferFA2RaggedAttention:
    """CUDA-graph-safe FlashInfer FA2 ragged attention for SM80, SM86, and SM89."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_tokens: int,
        workspace: FlashInferFA2Workspace,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        causal: bool = False,
        sm_scale: float | None = None,
        disable_split_kv: bool = True,
    ) -> None:
        from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper
        from ignition.preparation.persistent import persistent_empty

        capability = (
            torch.cuda.get_device_capability(workspace.device)
            if workspace.device.type == "cuda"
            else None
        )
        cfg = validate_fa2_attention_config(
            FA2AttentionConfig(
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
                max_tokens=max_tokens,
                batch_size=batch_size,
                q_dtype=dtype,
                kv_dtype=dtype,
                causal=causal,
                sm_scale=sm_scale,
            ),
            paged=False,
            capability=capability,
        )
        self.config = cfg
        self.num_qo_heads = cfg.num_qo_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = head_dim
        self.max_tokens = cfg.max_tokens
        self.batch_size = cfg.batch_size
        self.causal = cfg.causal
        self.sm_scale = cfg.resolved_sm_scale
        self.disable_split_kv = bool(disable_split_kv)
        self.device = workspace.device

        self.qo_indptr_buf = persistent_empty((batch_size + 1,), torch.int32, self.device)
        self.kv_indptr_buf = persistent_empty((batch_size + 1,), torch.int32, self.device)
        self.wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            workspace.float_buf,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=self.qo_indptr_buf,
            kv_indptr_buf=self.kv_indptr_buf,
            backend="fa2",
        )
        # See the paged attention for the shared int workspace and host copy.
        self.wrapper.reset_workspace_buffer(workspace.float_buf, workspace.int_buf)
        self.wrapper._pin_memory_int_workspace_buffer = workspace.pinned_int_mirror()

        cu_h = torch.zeros(batch_size + 1, dtype=torch.int32)
        cu_h[1:] = max_tokens
        self.wrapper.plan(
            cu_h,
            cu_h,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            causal=causal,
            sm_scale=self.sm_scale,
            q_data_type=dtype,
            kv_data_type=dtype,
            o_data_type=dtype,
            disable_split_kv=bool(disable_split_kv),
        )
        (
            self.padded_batch_size,
            self.total_num_rows,
            self.total_num_rows_offset,
            self.cta_tile_q,
            self.request_indices_offset,
            self.qo_tile_indices_offset,
            self.kv_tile_indices_offset,
            self.merge_indptr_offset,
            self.o_indptr_offset,
            self.kv_chunk_size_ptr_offset,
            self.v_offset,
            self.s_offset,
            self.block_valid_mask_offset,
            self.enable_cuda_graph,
            self.split_kv,
        ) = _unpack_plan_info(self.wrapper._plan_info)

        self._int_buf = self.wrapper._int_workspace_buffer
        self._float_buf = workspace.float_buf
        int_end = max(
            self.request_indices_offset + 4 * self.padded_batch_size,
            self.qo_tile_indices_offset + 4 * self.padded_batch_size,
            self.kv_tile_indices_offset + 4 * self.padded_batch_size,
            self.o_indptr_offset + 4 * (self.batch_size + 1),
            self.kv_chunk_size_ptr_offset + 4,
            self.total_num_rows_offset + 4,
            self.block_valid_mask_offset + self.padded_batch_size,
            (self.merge_indptr_offset + 4 * (self.total_num_rows + 1)) if self.split_kv else 0,
        )
        if int_end > self._int_buf.nbytes:
            raise ValueError(
                f"FlashInfer FA2 ragged int workspace requires {int_end} bytes, got {self._int_buf.nbytes}"
            )

        q_warm = torch.zeros((max_tokens, num_qo_heads, head_dim), dtype=dtype, device=self.device)
        k_warm = torch.zeros((max_tokens, num_kv_heads, head_dim), dtype=dtype, device=self.device)
        v_warm = torch.zeros((max_tokens, num_kv_heads, head_dim), dtype=dtype, device=self.device)
        o_warm = torch.zeros((max_tokens, num_qo_heads, head_dim), dtype=dtype, device=self.device)
        self.wrapper.run(q_warm, k_warm, v_warm, out=o_warm)
        torch.cuda.synchronize(self.device)
        self._wrapper_id, identity = workspace.wrapper_slot(
            "ragged",
            (
                self.num_qo_heads, self.num_kv_heads, self.head_dim, self.max_tokens,
                self.batch_size, self.config.q_dtype, self.causal, self.sm_scale,
                self.disable_split_kv,
            ),
        )
        _register_wrapper(
            _FLASHINFER_RAGGED_WRAPPERS, _FLASHINFER_RAGGED_OWNERS, workspace,
            self._wrapper_id, identity, self, self.wrapper,
        )
        weakref.finalize(
            self, _release_wrapper, _FLASHINFER_RAGGED_WRAPPERS, _FLASHINFER_RAGGED_OWNERS,
            self._wrapper_id, self.wrapper,
        )

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.qo_indptr_buf, self.kv_indptr_buf)

    def plan_device(self, cu_seqlens: torch.Tensor) -> None:
        ib = self._int_buf
        req_idx = ib[self.request_indices_offset : self.request_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        qo_tile = ib[self.qo_tile_indices_offset : self.qo_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        kv_tile = ib[self.kv_tile_indices_offset : self.kv_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        o_indptr = ib[self.o_indptr_offset : self.o_indptr_offset + 4 * (self.batch_size + 1)].view(torch.int32)
        kv_chunk = ib[self.kv_chunk_size_ptr_offset : self.kv_chunk_size_ptr_offset + 4].view(torch.int32)
        total_rows = ib[self.total_num_rows_offset : self.total_num_rows_offset + 4].view(torch.int32)
        valid_mask = ib[self.block_valid_mask_offset : self.block_valid_mask_offset + self.padded_batch_size]
        merge_indptr = (
            ib[self.merge_indptr_offset : self.merge_indptr_offset + 4 * (self.total_num_rows + 1)].view(torch.int32)
            if self.split_kv
            else o_indptr
        )
        torch.library.wrap_triton(_flashinfer_fa2_ragged_device_plan_kernel)[(1,)](
            cu_seqlens,
            self.qo_indptr_buf,
            self.kv_indptr_buf,
            req_idx,
            qo_tile,
            kv_tile,
            o_indptr,
            kv_chunk,
            total_rows,
            merge_indptr,
            valid_mask,
            BATCH_SIZE=self.batch_size,
            GQA_GROUP=self.num_qo_heads // self.num_kv_heads,
            CTA_TILE_Q=self.cta_tile_q,
            PADDED_BATCH_SIZE=self.padded_batch_size,
            TOTAL_NUM_ROWS=self.total_num_rows,
            SPLIT_KV=bool(self.split_kv),
            num_warps=1,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        output: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> torch.Tensor:
        if not already_planned:
            self.plan_device(cu_seqlens)
        _op_flashinfer_fa2_ragged_run(
            self._wrapper_id,
            q,
            k,
            v,
            output,
            self._int_buf,
            self._float_buf,
            self.qo_indptr_buf,
            self.kv_indptr_buf,
        )
        return output
