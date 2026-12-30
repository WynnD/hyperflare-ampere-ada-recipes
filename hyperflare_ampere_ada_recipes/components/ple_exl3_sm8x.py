# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone SM80/SM86/SM89 Triton PLE n-gram hashing and EXL3 4-bit row dequantization."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from ignition.components.ngram_delivery import publish_requests
from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness
from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _request_ids_kernel(
    query_start_loc_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    request_ids_ptr,
    MAX_TOKENS: tl.constexpr,
    MAX_SEQS: tl.constexpr,
):
    token = tl.program_id(0)
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    raw_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    bounded_seqs = tl.minimum(tl.maximum(raw_seqs, 0), MAX_SEQS)
    live = (token < num_tokens) & (num_tokens <= MAX_TOKENS) & (bounded_seqs > 0)

    low = tl.zeros((), tl.int32)
    high = tl.maximum(bounded_seqs, 1)
    while low + 1 < high:
        middle = (low + high) // 2
        start = tl.load(query_start_loc_ptr + middle, mask=live, other=0).to(tl.int32)
        low = tl.where(start <= token, middle, low)
        high = tl.where(start <= token, high, middle)
    seq_start = tl.load(query_start_loc_ptr + low, mask=live, other=0).to(tl.int32)
    seq_end = tl.load(query_start_loc_ptr + low + 1, mask=live, other=0).to(tl.int32)
    in_seq = live & (token >= seq_start) & (token < seq_end)
    request = tl.where(in_seq, low, -1)
    tl.store(request_ids_ptr + token, request)


@triton.jit
def _source_token(
    token_ids_ptr,
    committed_history_ptr,
    query_start,
    request,
    query_relative,
    relative_position,
    eos_token_id,
    live,
    MAX_ORDER: tl.constexpr,
):
    source_relative = query_relative + relative_position
    from_query = source_relative >= 0
    query_index = query_start + source_relative
    history_index = (MAX_ORDER - 1) + source_relative
    query_value = tl.load(
        token_ids_ptr + query_index.to(tl.int64),
        mask=live & from_query,
        other=eos_token_id,
    ).to(tl.int64)
    history_offset = request.to(tl.int64) * (MAX_ORDER - 1) + history_index.to(tl.int64)
    history_value = tl.load(
        committed_history_ptr + history_offset,
        mask=live & ~from_query & (history_index >= 0),
        other=eos_token_id,
    ).to(tl.int64)
    return tl.where(from_query, query_value, history_value)


@triton.jit
def _hash_ids_kernel(
    token_ids_ptr,
    query_start_loc_ptr,
    committed_history_ptr,
    num_tokens_ptr,
    request_ids_ptr,
    multipliers_ptr,
    prime_sizes_ptr,
    table_offsets_ptr,
    out_ptr,
    eos_token_id,
    MAX_TOKENS: tl.constexpr,
    MAX_ORDER: tl.constexpr,
    HEADS_PER_ORDER: tl.constexpr,
    HEAD_COUNT: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    request = tl.load(request_ids_ptr + token).to(tl.int32)
    live = (token < num_tokens) & (num_tokens <= MAX_TOKENS) & (request >= 0)
    query_start = tl.load(query_start_loc_ptr + request, mask=live, other=0).to(tl.int32)
    query_relative = token - query_start
    order = head // HEADS_PER_ORDER + 2
    mixed = tl.zeros((), tl.int64)

    for position in tl.static_range(0, MAX_ORDER):
        in_order = position < order
        distance_from_current = position
        relative_position = -distance_from_current
        value = _source_token(
            token_ids_ptr,
            committed_history_ptr,
            query_start,
            request,
            query_relative,
            relative_position,
            eos_token_id,
            live & in_order,
            MAX_ORDER=MAX_ORDER,
        )
        bounded = tl.full((), True, tl.int1)
        for back in tl.static_range(1, MAX_ORDER):
            boundary_value = _source_token(
                token_ids_ptr,
                committed_history_ptr,
                query_start,
                request,
                query_relative,
                -back,
                eos_token_id,
                live & in_order & (back < distance_from_current),
                MAX_ORDER=MAX_ORDER,
            )
            is_boundary = (back < distance_from_current) & (boundary_value == eos_token_id)
            bounded &= ~is_boundary
        effective = tl.where(bounded, value, eos_token_id).to(tl.int64)
        multiplier = tl.load(multipliers_ptr + position, mask=in_order, other=1).to(tl.int64)
        product = effective * multiplier
        mixed ^= tl.where(in_order, product, 0)

    prime = tl.load(prime_sizes_ptr + head).to(tl.int64)
    table_offset = tl.load(table_offsets_ptr + head).to(tl.int64)
    remainder = mixed % prime
    remainder = tl.where(remainder < 0, remainder + prime, remainder)
    embedding_id = table_offset + remainder
    output_offset = token.to(tl.int64) * HEAD_COUNT + head
    tl.store(out_ptr + output_offset, tl.where(live, embedding_id, -1))


@triton.jit
def _dequantize_exl3_ngram_4bit_kernel(
    packed_ptr,
    head_bias_ptr,
    ids_ptr,
    num_tokens_ptr,
    out_ptr,
    MAX_TOKENS: tl.constexpr,
    HEAD_COUNT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Dequantize staged ExLlamaV3 K=4 MUL1 n-gram rows ``[tokens * HEAD_COUNT, 41] int16`` to BF16."""
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    p = tl.arange(0, BLOCK_D)
    mask = p < HEAD_DIM

    num_tokens = tl.load(num_tokens_ptr).to(tl.int64)
    token_live = (token < num_tokens) & (num_tokens >= 0) & (num_tokens <= MAX_TOKENS)
    row_idx = token * HEAD_COUNT + head
    emb_id = tl.load(ids_ptr + row_idx, mask=token_live, other=-1).to(tl.int64)
    live = token_live & (emb_id >= 0)

    out_base = out_ptr + token * (HEAD_COUNT * HEAD_DIM) + head * HEAD_DIM
    if not live:
        tl.store(out_base + p, tl.zeros((BLOCK_D,), dtype=tl.bfloat16), mask=mask)
        return

    row_base = packed_ptr + row_idx * WORDS
    scale = tl.load(row_base).to(tl.float16, bitcast=True).to(tl.float32)

    state = tl.zeros((BLOCK_D,), dtype=tl.uint32)
    for shift in tl.static_range(0, 4):
        src_p = (p - shift + HEAD_DIM) % HEAD_DIM
        word_idx = 1 + (src_p // 4)
        nib_shift = ((src_p & 3) * 4).to(tl.uint32)
        w_u32 = tl.load(row_base + word_idx, mask=mask, other=0).to(tl.uint16, bitcast=True).to(tl.uint32)
        nib = (w_u32 >> nib_shift) & 0xF
        state = state | (nib << (4 * shift))

    prod = (state * tl.full((), 0x83DCD12D, dtype=tl.uint32))
    bsum = (
        (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF)
    )
    val_f16 = ((1024 + bsum.to(tl.int32)).to(tl.float32) * 0.00676727294921875 - 10.3828125).to(tl.float16)
    bias = tl.load(head_bias_ptr + head * HEAD_DIM + p, mask=mask, other=0.0).to(tl.float32)
    val = (val_f16.to(tl.float32) * scale + bias).to(tl.bfloat16)
    tl.store(out_base + p, val, mask=mask)


def dequantize_exl3_ngram_4bit_reference(
    packed: torch.Tensor,
    head_bias: torch.Tensor,
    *,
    head_dim: int = 160,
) -> torch.Tensor:
    """Reference PyTorch dequantization for ExLlamaV3 K=4 MUL1 n-gram rows."""
    scale = packed[..., 0].contiguous().view(torch.float16).to(torch.float32)
    words_i64 = packed.to(torch.int64) & 0xFFFF
    positions = torch.arange(head_dim, dtype=torch.int64, device=packed.device)
    nibbles = (words_i64[..., 1 + (positions >> 2)] >> ((positions & 3) * 4)) & 0xF
    state = torch.zeros_like(nibbles)
    for shift in range(4):
        state = state | (torch.roll(nibbles, shifts=shift, dims=-1) << (4 * shift))
    prod = (state * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (
        (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF)
    )
    val_f16 = ((1024 + bsum).to(torch.float32) * 0.00676727294921875 + (-10.3828125)).to(torch.float16)
    values = val_f16.to(torch.float32) * scale.unsqueeze(-1) + head_bias.to(torch.float32)
    return values.to(torch.bfloat16)


class PreparedPLELookupEXL3:
    """Standalone SM80/SM86/SM89 CUDA-graph-safe EXL3 4-bit PLE hash, publish, wait, and dequant."""

    def __init__(
        self,
        table: Any,
        metadata: Any,
        output: torch.Tensor,
        *,
        barrier: Any = None,
    ) -> None:
        self.table = table
        self.metadata = metadata
        self.output = output
        self.tokens = int(output.shape[0])
        self.head_count = int(table.head_count)
        self.head_dim = int(table.head_dim)
        self.max_order = int(table.max_order)
        self.heads_per_order = int(table.heads_per_order)
        self.eos_token_id = int(table.eos_token_id)
        self.words = 1 + self.head_dim // 4
        self.block_d = triton.next_power_of_2(self.head_dim)
        self.device = output.device
        self.max_seqs = int(metadata.query_start_loc.shape[0]) - 1
        if self.max_seqs <= 0:
            raise ValueError("PreparedPLELookupEXL3 requires query_start_loc length >= 2")
        if self.tokens > int(table.hashes.shape[0]) or self.tokens * self.head_count > int(table.weights.shape[0]):
            raise ValueError(
                f"PreparedPLELookupEXL3 tokens ({self.tokens}) exceeds PLE table staging capacity "
                f"(hashes={table.hashes.shape[0]}, weights={table.weights.shape[0]})"
            )
        if (
            output.ndim != 2
            or tuple(output.shape) != (self.tokens, self.head_count * self.head_dim)
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
        ):
            raise ValueError(
                f"PreparedPLELookupEXL3 output must be contiguous BF16 ({self.tokens}, {self.head_count * self.head_dim})"
            )

        self.ids = table.hashes[: self.tokens]
        self.requests = torch.empty((self.tokens,), dtype=torch.int32, device=self.device)
        self.weights_i16 = table.weights[: self.tokens * self.head_count].view(torch.int16).view(
            self.tokens * self.head_count, self.words
        )
        self.head_bias = table.scale
        self.mailbox = table.mailbox.device_view
        self.sequence = table.sequence
        self.handle = table.ready.cuda_event
        self.wait = PreparedReadinessWait(table.timings, 0, barrier=barrier)

        self._req_grid = (self.tokens, 1, 1)
        self._req_opts = dict(MAX_TOKENS=self.tokens, MAX_SEQS=self.max_seqs, num_warps=4)
        self._hash_grid = (self.tokens, self.head_count, 1)
        self._hash_opts = dict(
            MAX_TOKENS=self.tokens,
            MAX_ORDER=self.max_order,
            HEADS_PER_ORDER=self.heads_per_order,
            HEAD_COUNT=self.head_count,
            num_warps=4,
        )
        self._dequant_grid = (self.tokens, self.head_count, 1)
        self._dequant_opts = dict(
            MAX_TOKENS=self.tokens,
            HEAD_COUNT=self.head_count,
            HEAD_DIM=self.head_dim,
            WORDS=self.words,
            BLOCK_D=self.block_d,
            num_warps=4,
        )
        with torch.cuda.device(self.device):
            self._req_compiled = prepare_triton(
                _request_ids_kernel,
                (metadata.query_start_loc, metadata.num_seqs, metadata.num_tokens, self.requests),
                self._req_grid,
                **self._req_opts,
            ).compiled
            self._hash_compiled = prepare_triton(
                _hash_ids_kernel,
                (
                    metadata.token_ids,
                    metadata.query_start_loc,
                    metadata.committed_history,
                    metadata.num_tokens,
                    self.requests,
                    table.multipliers,
                    table.prime_sizes,
                    table.table_offsets,
                    self.ids,
                    self.eos_token_id,
                ),
                self._hash_grid,
                **self._hash_opts,
            ).compiled
            self._dequant_compiled = prepare_triton(
                _dequantize_exl3_ngram_4bit_kernel,
                (
                    self.weights_i16,
                    self.head_bias,
                    self.ids,
                    metadata.num_tokens,
                    output,
                ),
                self._dequant_grid,
                **self._dequant_opts,
            ).compiled

    def compute_hashes(self, metadata: Any | None = None) -> torch.Tensor:
        """Compute EOS-bounded n-gram row IDs into ``self.ids``."""
        m = self.metadata if metadata is None else metadata
        with torch.cuda.device(self.device):
            launch_triton(
                _request_ids_kernel,
                self._req_compiled,
                (m.query_start_loc, m.num_seqs, m.num_tokens, self.requests),
                self._req_grid,
                **self._req_opts,
            )
            launch_triton(
                _hash_ids_kernel,
                self._hash_compiled,
                (
                    m.token_ids,
                    m.query_start_loc,
                    m.committed_history,
                    m.num_tokens,
                    self.requests,
                    self.table.multipliers,
                    self.table.prime_sizes,
                    self.table.table_offsets,
                    self.ids,
                    self.eos_token_id,
                ),
                self._hash_grid,
                **self._hash_opts,
            )
        return self.ids

    def publish(self, metadata: Any | None = None) -> None:
        """Hash current token window and publish row IDs to the host io_uring mailbox."""
        self.compute_hashes(metadata)
        publish_requests(self.ids, self.mailbox, self.sequence)

    def dequantize(self, metadata: Any | None = None, *, output: torch.Tensor | None = None) -> torch.Tensor:
        """Dequantize staged EXL3 4-bit rows into ``output`` (without waiting on external event)."""
        m = self.metadata if metadata is None else metadata
        dst = self.output if output is None else output
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.head_count * self.head_dim)
            or dst.dtype != torch.bfloat16
            or not dst.is_contiguous()
            or dst.device != self.device
        ):
            raise ValueError(
                f"PreparedPLELookupEXL3 dequantize output must be contiguous BF16 "
                f"({self.tokens}, {self.head_count * self.head_dim}) on {self.device}"
            )
        with torch.cuda.device(self.device):
            launch_triton(
                _dequantize_exl3_ngram_4bit_kernel,
                self._dequant_compiled,
                (self.weights_i16, self.head_bias, self.ids, m.num_tokens, dst),
                self._dequant_grid,
                **self._dequant_opts,
            )
        return dst

    def __call__(
        self,
        source: torch.Tensor,
        metadata: Any | None = None,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        barrier_input, barrier_output = self.wait.operands(source)
        wait_for_readiness(
            source,
            self.handle,
            self.wait.timings.timestamps,
            self.wait.timings.frame,
            0,
            barrier_input,
            barrier_output,
            self.wait.handle,
        )
        return self.dequantize(metadata, output=output)


__all__ = [
    "PreparedPLELookupEXL3",
    "dequantize_exl3_ngram_4bit_reference",
]
