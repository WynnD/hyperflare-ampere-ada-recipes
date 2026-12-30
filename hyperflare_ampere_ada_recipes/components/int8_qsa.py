# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged symmetric per-token per-head INT8 KV cache write and sparse GQA kernels for Qwen3.8 QSA.

Stores every QSA page (64 tokens, ``head_dim=256``) in packed per-token per-head symmetric
INT8 + FP32 scale layout (``[pages, kv_heads, 16640] uint8`` for K and ``[pages, kv_heads, 16640] uint8``
for V — ``66,560`` bytes per page for K+V at ``kv_heads=2`` vs ``131,072`` bytes in BF16, a
``1.97x`` reduction on K+V and ``1.91x`` total QSA page reduction including the ``4,096``-byte
BF16 compressed-key selector).

Every token is written directly into its target 64-token page in a single pass with no
residual BF16 tail buffers, 7-bit signed mantissa precision (finer than FP8 E4M3's 3-bit
mantissa), and no native FP8 hardware dependency on SM80/SM86 Ampere or SM89 Ada GPUs.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, warmup_triton

INT8_QSA_PAGE_SIZE = 64
INT8_QSA_HEAD_DIM = 256
INT8_QSA_INDEX_HEAD_DIM = 128

# Exact per-head byte layout inside each 64-token packed page (256-byte aligned total = 16,640 bytes):
#   [0 .. 16384)       codes    [64, 256] int8     (256 bytes/token, 128-byte aligned rows)
#   [16384 .. 16640)   scales   [64]      float32  (4 bytes/token, 256-byte aligned)
INT8_QSA_CODES_OFFSET = 0
INT8_QSA_SCALES_OFFSET = INT8_QSA_PAGE_SIZE * INT8_QSA_HEAD_DIM  # 16384
INT8_QSA_HEAD_BYTES = INT8_QSA_SCALES_OFFSET + INT8_QSA_PAGE_SIZE * 4  # 16640

BLOCK_N = 32
SPLIT_ROWS = 128
PARTIAL_ROWS = 256
_ATTN_CONFIG = triton.Config({}, num_warps=4, num_stages=1)
_MERGE_CONFIG = triton.Config({}, num_warps=8, num_stages=1)


def int8_qsa_page_bytes(kv_heads: int = 2) -> int:
    """Return packed bytes per layer for one 64-token INT8 K (or V) page."""
    return int(kv_heads) * INT8_QSA_HEAD_BYTES


def int8_qsa_total_layer_page_bytes(kv_heads: int = 2) -> int:
    """Return total bytes per layer per 64-token page (packed K + packed V + BF16 selector)."""
    return 2 * int8_qsa_page_bytes(kv_heads) + 16 * INT8_QSA_INDEX_HEAD_DIM * 2


def splits_for(rows: int) -> int:
    """Programs per row and KV head: 64 at <=4 rows, halving as rows double."""
    if not 0 < rows <= SPLIT_ROWS:
        return 1
    return max(2, 256 // triton.next_power_of_2(max(rows, 4)))


# ---------------------------------------------------------------------------
# Single-pass symmetric per-token per-head INT8 paged KV write kernel
# ---------------------------------------------------------------------------


@triton.jit
def _int8_qsa_write_kernel(
    Key,
    Value,
    MainKCache,
    MainVCache,
    SlotMapping,
    key_row_stride,
    key_head_stride,
    val_row_stride,
    val_head_stride,
    main_k_page_stride,
    main_k_head_stride,
    main_v_page_stride,
    main_v_head_stride,
    slot_capacity,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALES_OFFSET: tl.constexpr,
):
    """Quantize and scatter each active token's K or V head vector into INT8 + FP32 scale pages."""
    row = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1).to(tl.int64)
    slot = tl.load(SlotMapping + row).to(tl.int64)
    if (slot < 0) | (slot >= slot_capacity):
        return

    page = slot // 64
    offset = slot % 64
    dims = tl.arange(0, HEAD_DIM).to(tl.int64)
    is_v = hk >= KV_HEADS
    head = tl.where(is_v, hk - KV_HEADS, hk)

    if is_v:
        x = tl.load(Value + row * val_row_stride + head * val_head_stride + dims).to(tl.float32)
    else:
        x = tl.load(Key + row * key_row_stride + head * key_head_stride + dims).to(tl.float32)

    amax = tl.max(tl.abs(x), axis=0)
    scale = amax / 127.0
    safe_scale = tl.where(scale > 0.0, scale, 1.0)
    q = tl.where(
        scale > 0.0,
        tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(tl.div_rn(x, safe_scale)), -127.0), 127.0),
        0.0,
    ).to(tl.int8)

    if is_v:
        dst_base = MainVCache + page * main_v_page_stride + head * main_v_head_stride
        tl.store(dst_base.to(tl.pointer_type(tl.int8)) + offset * HEAD_DIM + dims, q)
        tl.store((dst_base + SCALES_OFFSET).to(tl.pointer_type(tl.float32)) + offset, scale)
    else:
        dst_base = MainKCache + page * main_k_page_stride + head * main_k_head_stride
        tl.store(dst_base.to(tl.pointer_type(tl.int8)) + offset * HEAD_DIM + dims, q)
        tl.store((dst_base + SCALES_OFFSET).to(tl.pointer_type(tl.float32)) + offset, scale)


def int8_qsa_write(
    key: torch.Tensor,
    value: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    *,
    slot_mapping: torch.Tensor,
) -> None:
    """Write BF16 keys and values directly into paged INT8 + FP32 scale QSA buffers."""
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError(f"int8_qsa_write expects matching [tokens, kv_heads, 256] tensors, got {key.shape} and {value.shape}")
    tokens, kv_heads, head_dim = key.shape
    if head_dim != INT8_QSA_HEAD_DIM:
        raise ValueError(f"int8_qsa_write requires head_dim={INT8_QSA_HEAD_DIM}, got {head_dim}")
    if (
        main_k_cache.ndim != 3
        or main_v_cache.shape != main_k_cache.shape
        or main_k_cache.dtype != torch.uint8
        or main_v_cache.dtype != torch.uint8
        or main_k_cache.shape[1] != kv_heads
        or main_k_cache.shape[2] != INT8_QSA_HEAD_BYTES
    ):
        raise ValueError(
            f"int8_qsa_write expects uint8 caches of shape [pages, {kv_heads}, {INT8_QSA_HEAD_BYTES}], "
            f"got {tuple(main_k_cache.shape)} ({main_k_cache.dtype}) and {tuple(main_v_cache.shape)} ({main_v_cache.dtype})"
        )
    if key.stride(2) != 1 or value.stride(2) != 1 or main_k_cache.stride(2) != 1 or main_v_cache.stride(2) != 1:
        raise ValueError("int8_qsa_write requires unit trailing stride on key, value, and KV cache buffers")
    if (
        int(main_k_cache.data_ptr()) % 4 != 0
        or int(main_v_cache.data_ptr()) % 4 != 0
        or main_k_cache.stride(0) % 4 != 0
        or main_k_cache.stride(1) % 4 != 0
        or main_v_cache.stride(0) % 4 != 0
        or main_v_cache.stride(1) % 4 != 0
    ):
        raise ValueError("int8_qsa_write requires 4-byte aligned KV cache pointers and page/head strides")
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != tokens or not slot_mapping.is_contiguous():
        raise ValueError(f"slot_mapping must be contiguous with shape ({tokens},), got {tuple(slot_mapping.shape)}")
    dev = key.device
    if not dev.type == "cuda" or any(t.device != dev for t in (value, main_k_cache, main_v_cache, slot_mapping)):
        raise ValueError("int8_qsa_write requires all tensors on the same CUDA device")
    if tokens == 0:
        return

    write_fn = torch.library.wrap_triton(_int8_qsa_write_kernel)
    with torch.cuda.device(dev):
        write_fn[(tokens, kv_heads * 2)](
            key,
            value,
            main_k_cache,
            main_v_cache,
            slot_mapping,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            main_k_cache.stride(0),
            main_k_cache.stride(1),
            main_v_cache.stride(0),
            main_v_cache.stride(1),
            int(main_k_cache.shape[0]) * INT8_QSA_PAGE_SIZE,
            KV_HEADS=kv_heads,
            HEAD_DIM=head_dim,
            SCALES_OFFSET=INT8_QSA_SCALES_OFFSET,
            num_warps=4,
        )


# ---------------------------------------------------------------------------
# Fused on-the-fly INT8 sparse paged GQA kernels
# ---------------------------------------------------------------------------


@triton.autotune(configs=[_ATTN_CONFIG], key=[])
@triton.jit
def _sparse_paged_gqa_int8(
    Query,
    MainKCache,
    MainVCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    Output,
    query_row_stride,
    main_k_page_stride,
    main_k_head_stride,
    main_v_page_stride,
    main_v_head_stride,
    selected_row_stride,
    table_row_stride,
    output_row_stride,
    max_batch,
    num_pages,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALES_OFFSET: tl.constexpr,
):
    """Single-pass sparse paged GQA over per-token INT8 + FP32 scale pages."""
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    request = tl.load(Requests + row).to(tl.int64)

    heads = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM).to(tl.int64)
    first_head = kv_head * GROUP
    if (request < 0) | (request >= max_batch):
        tl.store(
            Output + row * output_row_stride + (first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
            tl.zeros((BLOCK_M, HEAD_DIM), dtype=Output.dtype.element_ty),
            mask=heads[:, None] < GROUP,
        )
        return

    query_position = tl.load(Positions + row).to(tl.int64)
    columns = tl.arange(0, BLOCK_N)
    query = tl.load(
        Query + row * query_row_stride + (first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
        mask=heads[:, None] < GROUP,
        other=0.0,
    )
    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    for tile in range(0, WIDTH, BLOCK_N):
        column = tile + columns
        position = tl.load(
            Selected + row * selected_row_stride + column,
            mask=column < WIDTH,
            other=-1,
        ).to(tl.int64)
        safe = tl.maximum(position, 0)
        logical_page = safe // 64
        valid = (position >= 0) & (position <= query_position) & (logical_page < TABLE_WIDTH)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            page = tl.load(
                BlockTable + request * table_row_stride + tl.minimum(logical_page, TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid &= (page >= 0) & (page < num_pages)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                page = tl.where(valid, page, 0)
                offset = safe % 64

                # Load INT8 keys [BLOCK_N, HEAD_DIM] coalesced along HEAD_DIM and transpose for dot.
                # Every int8 value in [-127, 127] converts to BF16 bit-exact; applying
                # k_scales after tl.dot avoids scaling a [BLOCK_N, 256] register tile.
                k_page_base = page * main_k_page_stride + kv_head * main_k_head_stride
                k_i8 = tl.load(
                    (MainKCache + k_page_base[:, None]).to(tl.pointer_type(tl.int8))
                    + offset[:, None] * HEAD_DIM
                    + dims[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                k_scales = tl.load(
                    (MainKCache + k_page_base + SCALES_OFFSET).to(tl.pointer_type(tl.float32)) + offset,
                    mask=valid,
                    other=0.0,
                )
                scores = tl.dot(query, tl.trans(k_i8.to(query.dtype))) * (k_scales[None, :] * SCALE_LOG2)
                scores = tl.where(valid[None, :], scores, -1.0e20)

                following = tl.maximum(maximum, tl.max(scores, axis=1))
                alpha = tl.math.exp2(maximum - following)
                probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)

                # Load INT8 values [BLOCK_N, HEAD_DIM] and per-token FP32 scales [BLOCK_N].
                # Absorbing v_scales into probabilities before tl.dot avoids scaling [32, 256].
                v_page_base = page * main_v_page_stride + kv_head * main_v_head_stride
                v_i8 = tl.load(
                    (MainVCache + v_page_base[:, None]).to(tl.pointer_type(tl.int8))
                    + offset[:, None] * HEAD_DIM
                    + dims[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                v_scales = tl.load(
                    (MainVCache + v_page_base + SCALES_OFFSET).to(tl.pointer_type(tl.float32)) + offset,
                    mask=valid,
                    other=0.0,
                )
                scaled_probs = (probabilities * v_scales[None, :]).to(query.dtype)
                accumulator = accumulator * alpha[:, None] + tl.dot(scaled_probs, v_i8.to(query.dtype))
                normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
                maximum = following

    output = tl.where((normalizer > 0)[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    tl.store(
        Output + row * output_row_stride + (first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
        output.to(Output.dtype.element_ty),
        mask=heads[:, None] < GROUP,
    )


@triton.autotune(configs=[_ATTN_CONFIG], key=[])
@triton.jit
def _sparse_paged_gqa_int8_split(
    Query,
    MainKCache,
    MainVCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    PartialOut,
    PartialLse,
    query_row_stride,
    main_k_page_stride,
    main_k_head_stride,
    main_v_page_stride,
    main_v_head_stride,
    selected_row_stride,
    table_row_stride,
    max_batch,
    num_pages,
    SCALE_LOG2: tl.constexpr,
    WIDTH: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALES_OFFSET: tl.constexpr,
):
    """Split-K sparse paged GQA over per-token INT8 + FP32 scale pages."""
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2).to(tl.int64)
    request = tl.load(Requests + row).to(tl.int64)

    heads = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM).to(tl.int64)
    first_head = kv_head * GROUP
    if (request < 0) | (request >= max_batch):
        partial = split * ROWS + row
        tl.store(
            PartialOut + (partial * Q_HEADS + first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
            tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32),
            mask=heads[:, None] < GROUP,
        )
        tl.store(
            PartialLse + partial * Q_HEADS + first_head + heads,
            tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32),
            mask=heads < GROUP,
        )
        return

    query_position = tl.load(Positions + row).to(tl.int64)
    columns = tl.arange(0, BLOCK_N)
    query = tl.load(
        Query + row * query_row_stride + (first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
        mask=heads[:, None] < GROUP,
        other=0.0,
    )
    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    for tile in range(split, tl.cdiv(WIDTH, BLOCK_N), SPLITS):
        column = tile * BLOCK_N + columns
        position = tl.load(
            Selected + row * selected_row_stride + column,
            mask=column < WIDTH,
            other=-1,
        ).to(tl.int64)
        safe = tl.maximum(position, 0)
        logical_page = safe // 64
        valid = (position >= 0) & (position <= query_position) & (logical_page < TABLE_WIDTH)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            page = tl.load(
                BlockTable + request * table_row_stride + tl.minimum(logical_page, TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid &= (page >= 0) & (page < num_pages)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                page = tl.where(valid, page, 0)
                offset = safe % 64

                k_page_base = page * main_k_page_stride + kv_head * main_k_head_stride
                k_i8 = tl.load(
                    (MainKCache + k_page_base[:, None]).to(tl.pointer_type(tl.int8))
                    + offset[:, None] * HEAD_DIM
                    + dims[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                k_scales = tl.load(
                    (MainKCache + k_page_base + SCALES_OFFSET).to(tl.pointer_type(tl.float32)) + offset,
                    mask=valid,
                    other=0.0,
                )
                scores = tl.dot(query, tl.trans(k_i8.to(query.dtype))) * (k_scales[None, :] * SCALE_LOG2)
                scores = tl.where(valid[None, :], scores, -1.0e20)

                following = tl.maximum(maximum, tl.max(scores, axis=1))
                alpha = tl.math.exp2(maximum - following)
                probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)

                v_page_base = page * main_v_page_stride + kv_head * main_v_head_stride
                v_i8 = tl.load(
                    (MainVCache + v_page_base[:, None]).to(tl.pointer_type(tl.int8))
                    + offset[:, None] * HEAD_DIM
                    + dims[None, :],
                    mask=valid[:, None],
                    other=0,
                )
                v_scales = tl.load(
                    (MainVCache + v_page_base + SCALES_OFFSET).to(tl.pointer_type(tl.float32)) + offset,
                    mask=valid,
                    other=0.0,
                )
                scaled_probs = (probabilities * v_scales[None, :]).to(query.dtype)
                accumulator = accumulator * alpha[:, None] + tl.dot(scaled_probs, v_i8.to(query.dtype))
                normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
                maximum = following

    attended = normalizer > 0
    lse = tl.where(attended, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
    output = tl.where(attended[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    partial = split * ROWS + row
    tl.store(
        PartialOut + (partial * Q_HEADS + first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
        output,
        mask=heads[:, None] < GROUP,
    )
    tl.store(PartialLse + partial * Q_HEADS + first_head + heads, lse, mask=heads < GROUP)


@triton.autotune(configs=[_MERGE_CONFIG], key=[])
@triton.jit
def _merge_splits(
    PartialOut,
    PartialLse,
    Output,
    output_row_stride,
    HEAD_DIM: tl.constexpr,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    splits = tl.arange(0, SPLITS).to(tl.int64)
    dims = tl.arange(0, HEAD_DIM).to(tl.int64)
    partials = splits * ROWS + row
    lse = tl.load(PartialLse + partials * Q_HEADS + head)
    top = tl.max(lse, axis=0)
    weights = tl.where(top > -float("inf"), tl.math.exp2(lse - top), 0.0)
    denominator = tl.sum(weights, axis=0)
    values = tl.load(PartialOut + (partials[:, None] * Q_HEADS + head) * HEAD_DIM + dims[None, :])
    merged = tl.sum(values * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        Output + row * output_row_stride + head * HEAD_DIM + dims,
        merged.to(Output.dtype.element_ty),
    )


class PreparedInt8SparseAttention:
    """Attend BF16 queries over QSA-selected positions of per-token INT8 + FP32 scale pages."""

    def __init__(
        self,
        query: torch.Tensor,
        main_k_cache: torch.Tensor,
        main_v_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        partial: torch.Tensor | None = None,
        partial_lse: torch.Tensor | None = None,
    ):
        rows, q_heads, head_dim = query.shape
        kv_heads = int(main_k_cache.shape[1])
        if head_dim != INT8_QSA_HEAD_DIM:
            raise ValueError(f"PreparedInt8SparseAttention requires head_dim={INT8_QSA_HEAD_DIM}, got {head_dim}")
        if query.dtype != torch.bfloat16:
            raise ValueError(
                f"PreparedInt8SparseAttention requires bfloat16 query to avoid FP16 scale underflow, got {query.dtype}"
            )
        if q_heads % kv_heads != 0:
            raise ValueError(f"q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})")
        if (
            main_k_cache.ndim != 3
            or main_v_cache.shape != main_k_cache.shape
            or main_k_cache.dtype != torch.uint8
            or main_v_cache.dtype != torch.uint8
            or main_k_cache.shape[2] != INT8_QSA_HEAD_BYTES
            or main_k_cache.stride(2) != 1
            or main_v_cache.stride(2) != 1
        ):
            raise ValueError(
                f"PreparedInt8SparseAttention expects unit-stride uint8 caches of shape [pages, {kv_heads}, {INT8_QSA_HEAD_BYTES}]"
            )
        if main_k_cache.is_cuda and (
            int(main_k_cache.data_ptr()) % 4 != 0
            or int(main_v_cache.data_ptr()) % 4 != 0
            or main_k_cache.stride(0) % 4 != 0
            or main_k_cache.stride(1) % 4 != 0
            or main_v_cache.stride(0) % 4 != 0
            or main_v_cache.stride(1) % 4 != 0
        ):
            raise ValueError(
                "PreparedInt8SparseAttention requires 4-byte aligned KV cache pointers and page/head strides"
            )
        if query.stride()[1:] != (head_dim, 1):
            raise ValueError(f"query must have contiguous [q_heads, head_dim] trailing layout, got stride {query.stride()}")
        if output.shape != query.shape or output.stride()[1:] != (head_dim, 1):
            raise ValueError(f"output must match query shape {tuple(query.shape)} with contiguous trailing layout")
        if selected.ndim != 2 or selected.shape[0] != rows or selected.stride(1) != 1:
            raise ValueError("selected must have shape [rows, width] with unit trailing stride")
        if block_table.ndim != 2 or block_table.stride(1) != 1:
            raise ValueError("block_table must have shape [batch, table_width] with unit trailing stride")
        if requests.ndim != 1 or requests.shape[0] != rows or not requests.is_contiguous():
            raise ValueError("requests must be contiguous with shape [rows]")
        if positions.ndim != 1 or positions.shape[0] != rows or not positions.is_contiguous():
            raise ValueError("positions must be contiguous with shape [rows]")
        if partial is not None and (
            partial.dtype != torch.float32
            or not partial.is_contiguous()
            or partial.shape[1:] != (q_heads, head_dim)
        ):
            raise ValueError(f"partial must be contiguous float32 with trailing shape ({q_heads}, {head_dim})")
        if partial_lse is not None and (
            partial_lse.dtype != torch.float32
            or not partial_lse.is_contiguous()
            or partial_lse.shape[1:] != (q_heads,)
        ):
            raise ValueError(f"partial_lse must be contiguous float32 with trailing shape ({q_heads},)")
        self.rows = rows
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.group = q_heads // kv_heads
        self.block_m = max(16, triton.next_power_of_2(self.group))
        self.width = int(selected.shape[1])
        self.table_width = int(block_table.shape[1])
        self.scale_log2 = (1.0 / math.sqrt(head_dim)) * math.log2(math.e)
        self.splits = splits_for(rows)
        self.output = output
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)

        if self.splits > 1:
            needed = self.splits * rows
            if partial is None or partial.shape[0] < needed:
                partial = torch.empty((needed, q_heads, head_dim), dtype=torch.float32, device=query.device)
            if partial_lse is None or partial_lse.shape[0] < needed:
                partial_lse = torch.empty((needed, q_heads), dtype=torch.float32, device=query.device)
            self.partial = partial[:needed]
            self.partial_lse = partial_lse[:needed]
            self.partial_shape = (needed, q_heads, head_dim)
            self.lse_shape = (needed, q_heads)
        else:
            self.partial = None
            self.partial_lse = None
            self.partial_shape = None
            self.lse_shape = None

        self._common_meta = dict(
            SCALE_LOG2=self.scale_log2,
            WIDTH=self.width,
            TABLE_WIDTH=self.table_width,
            GROUP=self.group,
            HEAD_DIM=head_dim,
            BLOCK_M=self.block_m,
            BLOCK_N=BLOCK_N,
            SCALES_OFFSET=INT8_QSA_SCALES_OFFSET,
        )
        self._warm(query, main_k_cache, main_v_cache, selected, block_table, requests, positions, output)

    def _warm(self, query, k_cache, v_cache, selected, block_table, requests, positions, output):
        max_batch = int(block_table.shape[0])
        num_pages = int(k_cache.shape[0])
        with torch.cuda.device(query.device):
            if self.splits > 1:
                self._compiled_split = warmup_triton(
                    _sparse_paged_gqa_int8_split.fn,
                    (
                        query, k_cache, v_cache, selected, block_table, requests, positions,
                        self.partial, self.partial_lse,
                        query.stride(0), k_cache.stride(0), k_cache.stride(1),
                        v_cache.stride(0), v_cache.stride(1),
                        selected.stride(0), block_table.stride(0),
                        max_batch, num_pages,
                    ),
                    (self.rows, self.kv_heads, self.splits),
                    num_warps=_ATTN_CONFIG.num_warps,
                    num_stages=_ATTN_CONFIG.num_stages,
                    Q_HEADS=self.q_heads,
                    ROWS=self.rows,
                    SPLITS=self.splits,
                    **self._common_meta,
                )
                self._compiled_merge = warmup_triton(
                    _merge_splits.fn,
                    (self.partial, self.partial_lse, output, output.stride(0)),
                    (self.rows, self.q_heads, 1),
                    num_warps=_MERGE_CONFIG.num_warps,
                    num_stages=_MERGE_CONFIG.num_stages,
                    HEAD_DIM=self.head_dim,
                    Q_HEADS=self.q_heads,
                    ROWS=self.rows,
                    SPLITS=self.splits,
                )
                self._compiled_full = None
            else:
                self._compiled_full = warmup_triton(
                    _sparse_paged_gqa_int8.fn,
                    (
                        query, k_cache, v_cache, selected, block_table, requests, positions, output,
                        query.stride(0), k_cache.stride(0), k_cache.stride(1),
                        v_cache.stride(0), v_cache.stride(1),
                        selected.stride(0), block_table.stride(0), output.stride(0),
                        max_batch, num_pages,
                    ),
                    (self.rows, self.kv_heads, 1),
                    num_warps=_ATTN_CONFIG.num_warps,
                    num_stages=_ATTN_CONFIG.num_stages,
                    **self._common_meta,
                )
                self._compiled_split = None
                self._compiled_merge = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_compiled_split"] = None
        state["_compiled_merge"] = None
        state["_compiled_full"] = None
        return state

    def functional(self, *, session=None):
        del session
        self.output = None
        self.partial = None
        self.partial_lse = None
        return self

    def __call__(
        self,
        main_k_cache: torch.Tensor,
        main_v_cache: torch.Tensor,
        *,
        query: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode

        tracing = torch.compiler.is_compiling() or get_proxy_mode() is not None
        if (
            tuple(query.shape) != (self.rows, self.q_heads, self.head_dim)
            or query.dtype != torch.bfloat16
            or not query.is_cuda
            or query.stride()[1:] != (self.head_dim, 1)
            or tuple(selected.shape) != (self.rows, self.width)
            or selected.stride(1) != 1
            or block_table.ndim != 2
            or int(block_table.shape[1]) != self.table_width
            or block_table.stride(1) != 1
            or tuple(requests.shape) != (self.rows,)
            or not requests.is_contiguous()
            or tuple(positions.shape) != (self.rows,)
            or not positions.is_contiguous()
            or main_k_cache.ndim != 3
            or main_v_cache.shape != main_k_cache.shape
            or main_k_cache.dtype != torch.uint8
            or main_v_cache.dtype != torch.uint8
            or int(main_k_cache.shape[1]) != self.kv_heads
            or int(main_k_cache.shape[2]) != INT8_QSA_HEAD_BYTES
            or main_k_cache.stride(2) != 1
            or main_v_cache.stride(2) != 1
            or any(
                t.device != query.device
                for t in (main_k_cache, main_v_cache, selected, block_table, requests, positions)
            )
            or int(main_k_cache.data_ptr()) % 4 != 0
            or int(main_v_cache.data_ptr()) % 4 != 0
            or main_k_cache.stride(0) % 4 != 0
            or main_k_cache.stride(1) % 4 != 0
            or main_v_cache.stride(0) % 4 != 0
            or main_v_cache.stride(1) % 4 != 0
        ):
            raise ValueError(
                f"PreparedInt8SparseAttention runtime input contract mismatch for "
                f"rows={self.rows}, q_heads={self.q_heads}, kv_heads={self.kv_heads}, "
                f"width={self.width}, table_width={self.table_width}"
            )
        out = self.output
        if out is None:
            shape, stride, dtype = self.output_layout
            out = torch.empty_strided(shape, stride, dtype=dtype, device=query.device)
        if self.rows == 0:
            return out
        max_batch = int(block_table.shape[0])
        num_pages = int(main_k_cache.shape[0])
        with torch.cuda.device(query.device):
            if self.splits > 1:
                partial = (
                    self.partial
                    if self.partial is not None
                    else torch.empty(self.partial_shape, dtype=torch.float32, device=query.device)
                )
                partial_lse = (
                    self.partial_lse
                    if self.partial_lse is not None
                    else torch.empty(self.lse_shape, dtype=torch.float32, device=query.device)
                )
                compiled_split = None if tracing else self._compiled_split
                compiled_merge = None if tracing else self._compiled_merge
                launch_triton(
                    _sparse_paged_gqa_int8_split,
                    compiled_split,
                    (
                        query, main_k_cache, main_v_cache, selected, block_table, requests, positions,
                        partial, partial_lse,
                        query.stride(0), main_k_cache.stride(0), main_k_cache.stride(1),
                        main_v_cache.stride(0), main_v_cache.stride(1),
                        selected.stride(0), block_table.stride(0),
                        max_batch, num_pages,
                    ),
                    (self.rows, self.kv_heads, self.splits),
                    Q_HEADS=self.q_heads,
                    ROWS=self.rows,
                    SPLITS=self.splits,
                    **self._common_meta,
                )
                launch_triton(
                    _merge_splits,
                    compiled_merge,
                    (partial, partial_lse, out, out.stride(0)),
                    (self.rows, self.q_heads, 1),
                    HEAD_DIM=self.head_dim,
                    Q_HEADS=self.q_heads,
                    ROWS=self.rows,
                    SPLITS=self.splits,
                )
            else:
                compiled_full = None if tracing else self._compiled_full
                launch_triton(
                    _sparse_paged_gqa_int8,
                    compiled_full,
                    (
                        query, main_k_cache, main_v_cache, selected, block_table, requests, positions, out,
                        query.stride(0), main_k_cache.stride(0), main_k_cache.stride(1),
                        main_v_cache.stride(0), main_v_cache.stride(1),
                        selected.stride(0), block_table.stride(0), out.stride(0),
                        max_batch, num_pages,
                    ),
                    (self.rows, self.kv_heads, 1),
                    **self._common_meta,
                )
        return out


__all__ = [
    "INT8_QSA_CODES_OFFSET",
    "INT8_QSA_HEAD_BYTES",
    "INT8_QSA_HEAD_DIM",
    "INT8_QSA_PAGE_SIZE",
    "INT8_QSA_SCALES_OFFSET",
    "PARTIAL_ROWS",
    "PreparedInt8SparseAttention",
    "SPLIT_ROWS",
    "int8_qsa_page_bytes",
    "int8_qsa_total_layer_page_bytes",
    "int8_qsa_write",
]
