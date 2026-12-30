# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone SM80/SM86/SM89 BF16 Triton sparse paged GQA over QSA-selected positions."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, warmup_triton

BLOCK_N = 32
SPLIT_ROWS = 128
PARTIAL_ROWS = 256
_ATTN_CONFIG = triton.Config({}, num_warps=4, num_stages=1)
_MERGE_CONFIG = triton.Config({}, num_warps=4, num_stages=1)


def splits_for(rows: int) -> int:
    """Programs per row and KV head: 64 at <=4 rows, halving as rows double."""
    if not 0 < rows <= SPLIT_ROWS:
        return 1
    return max(2, 256 // triton.next_power_of_2(max(rows, 4)))


@triton.autotune(configs=[_ATTN_CONFIG], key=[])
@triton.jit
def _sparse_paged_gqa(
    Query,
    KeyCache,
    ValueCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    Output,
    query_row_stride,
    key_page_stride,
    key_token_stride,
    value_page_stride,
    value_token_stride,
    selected_row_stride,
    table_row_stride,
    output_row_stride,
    max_batch,
    num_pages,
    SCALE_LOG2: tl.constexpr,
    KV_HEAD_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass sparse paged GQA over BF16 paged KV cache."""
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

    for tile in range(0, tl.cdiv(WIDTH, BLOCK_N)):
        column = tile * BLOCK_N + columns
        position = tl.load(
            Selected + row * selected_row_stride + column,
            mask=column < WIDTH,
            other=-1,
        ).to(tl.int64)
        safe = tl.maximum(position, 0)
        logical_page = safe // PAGE_SIZE
        valid = (position >= 0) & (position <= query_position) & (logical_page < TABLE_WIDTH)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            page = tl.load(
                BlockTable
                + request * table_row_stride
                + tl.minimum(logical_page, TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid &= (page >= 0) & (page < num_pages)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                page = tl.where(valid, page, 0)
                offset = (safe % PAGE_SIZE).to(tl.int64)
                keys = tl.load(
                    KeyCache
                    + page[None, :] * key_page_stride
                    + offset[None, :] * key_token_stride
                    + kv_head * KV_HEAD_STRIDE
                    + dims[:, None],
                    mask=valid[None, :],
                    other=0.0,
                ).to(query.dtype)
                values = tl.load(
                    ValueCache
                    + page[:, None] * value_page_stride
                    + offset[:, None] * value_token_stride
                    + kv_head * KV_HEAD_STRIDE
                    + dims[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(query.dtype)
                scores = tl.dot(query, keys) * SCALE_LOG2
                scores = tl.where(valid[None, :], scores, -1.0e20)
                following = tl.maximum(maximum, tl.max(scores, axis=1))
                alpha = tl.math.exp2(maximum - following)
                probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)
                accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(values.dtype), values)
                normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
                maximum = following

    output = tl.where(normalizer[:, None] > 0, accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    tl.store(
        Output + row * output_row_stride + (first_head + heads[:, None]) * HEAD_DIM + dims[None, :],
        output.to(Output.dtype.element_ty),
        mask=heads[:, None] < GROUP,
    )


@triton.autotune(configs=[_ATTN_CONFIG], key=[])
@triton.jit
def _sparse_paged_gqa_split(
    Query,
    KeyCache,
    ValueCache,
    Selected,
    BlockTable,
    Requests,
    Positions,
    PartialOut,
    PartialLse,
    query_row_stride,
    key_page_stride,
    key_token_stride,
    value_page_stride,
    value_token_stride,
    selected_row_stride,
    table_row_stride,
    max_batch,
    num_pages,
    SCALE_LOG2: tl.constexpr,
    KV_HEAD_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Split-K sparse paged GQA over BF16 paged KV cache."""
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
        logical_page = safe // PAGE_SIZE
        valid = (position >= 0) & (position <= query_position) & (logical_page < TABLE_WIDTH)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            page = tl.load(
                BlockTable
                + request * table_row_stride
                + tl.minimum(logical_page, TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            ).to(tl.int64)
            valid &= (page >= 0) & (page < num_pages)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                page = tl.where(valid, page, 0)
                offset = (safe % PAGE_SIZE).to(tl.int64)
                keys = tl.load(
                    KeyCache
                    + page[None, :] * key_page_stride
                    + offset[None, :] * key_token_stride
                    + kv_head * KV_HEAD_STRIDE
                    + dims[:, None],
                    mask=valid[None, :],
                    other=0.0,
                ).to(query.dtype)
                values = tl.load(
                    ValueCache
                    + page[:, None] * value_page_stride
                    + offset[:, None] * value_token_stride
                    + kv_head * KV_HEAD_STRIDE
                    + dims[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(query.dtype)
                scores = tl.dot(query, keys) * SCALE_LOG2
                scores = tl.where(valid[None, :], scores, -1.0e20)
                following = tl.maximum(maximum, tl.max(scores, axis=1))
                alpha = tl.math.exp2(maximum - following)
                probabilities = tl.where(valid[None, :], tl.math.exp2(scores - following[:, None]), 0.0)
                accumulator = accumulator * alpha[:, None] + tl.dot(probabilities.to(values.dtype), values)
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


class PreparedBF16SparseAttentionSM8x:
    """SM80/SM86/SM89 CUDA-graph-safe BF16 Triton sparse paged GQA over QSA-selected positions."""

    def __init__(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        partial: torch.Tensor | None = None,
        partial_lse: torch.Tensor | None = None,
    ) -> None:
        rows, q_heads, head_dim = query.shape
        _, page_size, kv_heads, cache_dim = key_cache.shape
        if cache_dim != head_dim or value_cache.shape != key_cache.shape or q_heads % kv_heads != 0:
            raise ValueError(
                f"incompatible sparse GQA shapes: query={tuple(query.shape)}, "
                f"key_cache={tuple(key_cache.shape)}, value_cache={tuple(value_cache.shape)}"
            )
        if query.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
            raise ValueError("PreparedBF16SparseAttentionSM8x requires BF16 query and output")
        if key_cache.dtype != torch.bfloat16 or value_cache.dtype != torch.bfloat16:
            raise ValueError("PreparedBF16SparseAttentionSM8x requires BF16 key_cache and value_cache")
        if query.stride()[1:] != (head_dim, 1) or output.shape != query.shape or output.stride()[1:] != (head_dim, 1):
            raise ValueError("query and output must have matching shape and contiguous trailing layout")
        if key_cache.stride()[2:] != (head_dim, 1) or value_cache.stride()[2:] != (head_dim, 1):
            raise ValueError("key_cache and value_cache must have contiguous [kv_heads, head_dim] layout")
        if selected.ndim != 2 or selected.shape[0] != rows or selected.stride(1) != 1:
            raise ValueError("selected must have shape [rows, width] with unit trailing stride")
        if block_table.ndim != 2 or block_table.stride(1) != 1:
            raise ValueError("block_table must have shape [batch, table_width] with unit trailing stride")
        if requests.ndim != 1 or requests.shape[0] != rows or not requests.is_contiguous():
            raise ValueError("requests must be contiguous with shape [rows]")
        if positions.ndim != 1 or positions.shape[0] != rows or not positions.is_contiguous():
            raise ValueError("positions must be contiguous with shape [rows]")
        if not query.is_cuda or any(
            t.device != query.device
            for t in (key_cache, value_cache, selected, block_table, requests, positions, output)
        ):
            raise ValueError("PreparedBF16SparseAttentionSM8x requires all operands on the same CUDA device")
        if partial is not None and (
            partial.dtype != torch.float32
            or not partial.is_contiguous()
            or partial.shape[1:] != (q_heads, head_dim)
            or partial.device != query.device
        ):
            raise ValueError(f"partial must be contiguous float32 with trailing shape ({q_heads}, {head_dim}) on {query.device}")
        if partial_lse is not None and (
            partial_lse.dtype != torch.float32
            or not partial_lse.is_contiguous()
            or partial_lse.shape[1:] != (q_heads,)
            or partial_lse.device != query.device
        ):
            raise ValueError(f"partial_lse must be contiguous float32 with trailing shape ({q_heads},) on {query.device}")

        self.rows = int(rows)
        self.q_heads = int(q_heads)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.group = self.q_heads // self.kv_heads
        self.width = int(selected.shape[1])
        self.table_width = int(block_table.shape[1])
        self.splits = splits_for(self.rows)
        self.output = output
        self._device = query.device

        self._options: dict[str, object] = {
            "KV_HEAD_STRIDE": self.head_dim,
            "WIDTH": self.width,
            "PAGE_SIZE": self.page_size,
            "TABLE_WIDTH": self.table_width,
            "GROUP": self.group,
            "HEAD_DIM": self.head_dim,
            "BLOCK_M": max(16, triton.next_power_of_2(self.group)),
            "BLOCK_N": BLOCK_N,
            "SCALE_LOG2": (1.0 / math.sqrt(self.head_dim)) * math.log2(math.e),
        }
        max_batch = int(block_table.shape[0])
        num_pages = int(key_cache.shape[0])

        with torch.cuda.device(self._device):
            if self.splits > 1:
                needed = self.splits * self.rows
                if partial is None or partial.shape[0] < needed:
                    partial = torch.empty((needed, self.q_heads, self.head_dim), dtype=torch.float32, device=query.device)
                if partial_lse is None or partial_lse.shape[0] < needed:
                    partial_lse = torch.empty((needed, self.q_heads), dtype=torch.float32, device=query.device)
                self.partial: torch.Tensor | None = partial[:needed]
                self.partial_lse: torch.Tensor | None = partial_lse[:needed]
                self._options.update(Q_HEADS=self.q_heads, ROWS=self.rows, SPLITS=self.splits)
                self._grid = (self.rows, self.kv_heads, self.splits)
                self._merge_grid = (self.rows, self.q_heads, 1)
                self._merge_options = {
                    "HEAD_DIM": self.head_dim,
                    "Q_HEADS": self.q_heads,
                    "ROWS": self.rows,
                    "SPLITS": self.splits,
                }
                self._compiled = warmup_triton(
                    _sparse_paged_gqa_split.fn,
                    (
                        query,
                        key_cache,
                        value_cache,
                        selected,
                        block_table,
                        requests,
                        positions,
                        self.partial,
                        self.partial_lse,
                        query.stride(0),
                        key_cache.stride(0),
                        key_cache.stride(1),
                        value_cache.stride(0),
                        value_cache.stride(1),
                        selected.stride(0),
                        block_table.stride(0),
                        max_batch,
                        num_pages,
                    ),
                    self._grid,
                    num_warps=_ATTN_CONFIG.num_warps,
                    num_stages=_ATTN_CONFIG.num_stages,
                    **self._options,
                )
                self._compiled_merge = warmup_triton(
                    _merge_splits.fn,
                    (self.partial, self.partial_lse, output, output.stride(0)),
                    self._merge_grid,
                    num_warps=_MERGE_CONFIG.num_warps,
                    num_stages=_MERGE_CONFIG.num_stages,
                    **self._merge_options,
                )
            else:
                self.partial = None
                self.partial_lse = None
                self._grid = (self.rows, self.kv_heads, 1)
                self._merge_grid = None
                self._merge_options = None
                self._compiled_merge = None
                self._compiled = warmup_triton(
                    _sparse_paged_gqa.fn,
                    (
                        query,
                        key_cache,
                        value_cache,
                        selected,
                        block_table,
                        requests,
                        positions,
                        output,
                        query.stride(0),
                        key_cache.stride(0),
                        key_cache.stride(1),
                        value_cache.stride(0),
                        value_cache.stride(1),
                        selected.stride(0),
                        block_table.stride(0),
                        output.stride(0),
                        max_batch,
                        num_pages,
                    ),
                    self._grid,
                    num_warps=_ATTN_CONFIG.num_warps,
                    num_stages=_ATTN_CONFIG.num_stages,
                    **self._options,
                )

    def __call__(
        self,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        *,
        query: torch.Tensor,
        selected: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst = self.output if output is None else output
        if (
            tuple(query.shape) != (self.rows, self.q_heads, self.head_dim)
            or query.dtype != torch.bfloat16
            or query.stride()[1:] != (self.head_dim, 1)
            or tuple(dst.shape) != (self.rows, self.q_heads, self.head_dim)
            or dst.dtype != torch.bfloat16
            or dst.stride()[1:] != (self.head_dim, 1)
            or key_cache.ndim != 4
            or value_cache.shape != key_cache.shape
            or key_cache.dtype != torch.bfloat16
            or value_cache.dtype != torch.bfloat16
            or key_cache.shape[1:] != (self.page_size, self.kv_heads, self.head_dim)
            or key_cache.stride()[2:] != (self.head_dim, 1)
            or value_cache.stride()[2:] != (self.head_dim, 1)
            or tuple(selected.shape) != (self.rows, self.width)
            or selected.stride(1) != 1
            or block_table.ndim != 2
            or int(block_table.shape[1]) != self.table_width
            or block_table.stride(1) != 1
            or tuple(requests.shape) != (self.rows,)
            or not requests.is_contiguous()
            or tuple(positions.shape) != (self.rows,)
            or not positions.is_contiguous()
            or any(
                t.device != self._device
                for t in (query, key_cache, value_cache, selected, block_table, requests, positions, dst)
            )
        ):
            raise ValueError(
                f"PreparedBF16SparseAttentionSM8x runtime contract mismatch for "
                f"rows={self.rows}, q_heads={self.q_heads}, kv_heads={self.kv_heads}"
            )
        if self.rows == 0:
            return dst
        max_batch = int(block_table.shape[0])
        num_pages = int(key_cache.shape[0])
        with torch.cuda.device(self._device):
            if self.splits > 1:
                assert self.partial is not None and self.partial_lse is not None
                assert self._merge_grid is not None and self._merge_options is not None
                launch_triton(
                    _sparse_paged_gqa_split,
                    self._compiled,
                    (
                        query,
                        key_cache,
                        value_cache,
                        selected,
                        block_table,
                        requests,
                        positions,
                        self.partial,
                        self.partial_lse,
                        query.stride(0),
                        key_cache.stride(0),
                        key_cache.stride(1),
                        value_cache.stride(0),
                        value_cache.stride(1),
                        selected.stride(0),
                        block_table.stride(0),
                        max_batch,
                        num_pages,
                    ),
                    self._grid,
                    **self._options,
                )
                launch_triton(
                    _merge_splits,
                    self._compiled_merge,
                    (self.partial, self.partial_lse, dst, dst.stride(0)),
                    self._merge_grid,
                    **self._merge_options,
                )
            else:
                launch_triton(
                    _sparse_paged_gqa,
                    self._compiled,
                    (
                        query,
                        key_cache,
                        value_cache,
                        selected,
                        block_table,
                        requests,
                        positions,
                        dst,
                        query.stride(0),
                        key_cache.stride(0),
                        key_cache.stride(1),
                        value_cache.stride(0),
                        value_cache.stride(1),
                        selected.stride(0),
                        block_table.stride(0),
                        dst.stride(0),
                        max_batch,
                        num_pages,
                    ),
                    self._grid,
                    **self._options,
                )
        return dst


@triton.jit
def _bf16_paged_kv_write_kernel(
    Key,
    Value,
    KCache,
    VCache,
    SlotMapping,
    key_row_stride,
    key_head_stride,
    val_row_stride,
    val_head_stride,
    k_page_stride,
    k_tok_stride,
    k_head_stride,
    v_page_stride,
    v_tok_stride,
    v_head_stride,
    slot_capacity,
    PAGE_SIZE: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Scatter BF16 keys and values into paged ``[pages, page_size, kv_heads, head_dim]`` caches."""
    row = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1).to(tl.int64)
    slot = tl.load(SlotMapping + row).to(tl.int64)
    if (slot < 0) | (slot >= slot_capacity):
        return
    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    dims = tl.arange(0, HEAD_DIM).to(tl.int64)
    is_v = hk >= KV_HEADS
    head = tl.where(is_v, hk - KV_HEADS, hk)
    if is_v:
        x = tl.load(Value + row * val_row_stride + head * val_head_stride + dims)
        tl.store(
            VCache + page * v_page_stride + offset * v_tok_stride + head * v_head_stride + dims,
            x,
        )
    else:
        x = tl.load(Key + row * key_row_stride + head * key_head_stride + dims)
        tl.store(
            KCache + page * k_page_stride + offset * k_tok_stride + head * k_head_stride + dims,
            x,
        )


def bf16_paged_kv_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    slot_mapping: torch.Tensor,
) -> None:
    """Write BF16 keys and values into paged ``[pages, page_size, kv_heads, head_dim]`` caches."""
    if key.ndim != 3 or value.shape != key.shape or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise ValueError(
            f"bf16_paged_kv_write expects matching 3D BF16 key and value, got {tuple(key.shape)} ({key.dtype}) and {tuple(value.shape)} ({value.dtype})"
        )
    tokens, kv_heads, head_dim = key.shape
    if key.stride(2) != 1 or value.stride(2) != 1:
        raise ValueError("bf16_paged_kv_write requires unit trailing stride on key and value")
    if (
        k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or k_cache.shape[2:] != (kv_heads, head_dim)
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
    ):
        raise ValueError(
            f"bf16_paged_kv_write expects matching 4D BF16 [pages, page_size, {kv_heads}, {head_dim}] caches"
        )
    if slot_mapping.ndim != 1 or slot_mapping.shape[0] != tokens or not slot_mapping.is_contiguous():
        raise ValueError(f"slot_mapping must be contiguous 1D of length {tokens}, got {tuple(slot_mapping.shape)}")
    dev = key.device
    if not key.is_cuda or any(t.device != dev for t in (value, k_cache, v_cache, slot_mapping)):
        raise ValueError("bf16_paged_kv_write requires all operands on the same CUDA device")
    if tokens == 0:
        return
    page_size = int(k_cache.shape[1])
    slot_capacity = int(k_cache.shape[0]) * page_size
    write_fn = torch.library.wrap_triton(_bf16_paged_kv_write_kernel)
    with torch.cuda.device(dev):
        write_fn[(tokens, kv_heads * 2)](
            key,
            value,
            k_cache,
            v_cache,
            slot_mapping,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            slot_capacity,
            PAGE_SIZE=page_size,
            KV_HEADS=kv_heads,
            HEAD_DIM=head_dim,
            num_warps=4,
        )


__all__ = [
    "BLOCK_N",
    "PARTIAL_ROWS",
    "PreparedBF16SparseAttentionSM8x",
    "SPLIT_ROWS",
    "bf16_paged_kv_write",
    "splits_for",
]
