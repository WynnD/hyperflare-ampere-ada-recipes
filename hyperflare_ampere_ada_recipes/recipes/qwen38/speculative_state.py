# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-width TP=1 target verification metadata and accepted hybrid checkpoints."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.components.capacity import BATCH_CAPACITIES

from hyperflare_ampere_ada_recipes.components.recurrent import DeltaMetadata
from hyperflare_ampere_ada_recipes.components.token_state import PreparedTokenState

from .attention import QSAMetadata
from .decoder_state import compile_kernel
from .ple import PLEMetadata


@triton.jit
def _validate_round(
    Slots,
    Epochs,
    Live,
    Generation,
    Status,
    Error,
    Pending,
    Consumed,
    Limits,
    LIMITED: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    CONTEXT: tl.constexpr,
    CONSUMED_STRIDE: tl.constexpr,
    SLOTS: tl.constexpr = 4,
):
    slot = tl.program_id(0)
    rows = tl.arange(0, SLOTS)
    live = tl.load(Live)
    in_rows = (rows < ROWS) & (rows < live)
    match = in_rows & (tl.load(Slots + rows, in_rows, other=-1) == slot)
    match &= tl.load(Epochs + rows, in_rows, other=-1) == tl.load(Generation + slot)
    count = tl.sum(match.to(tl.int32), 0)
    if (count > 0) & (tl.load(Status + slot) == 1):
        position = tl.load(Consumed + slot * CONSUMED_STRIDE)
        valid = (count == 1) & (live <= ROWS)
        length = WIDTH
        total_tokens = live * WIDTH
        if LIMITED:
            row_limits = tl.load(Limits + rows, in_rows, other=0)
            length = tl.sum(tl.where(match, row_limits, 0), 0)
            total_tokens = tl.sum(tl.where(in_rows, row_limits, 0), 0)
        valid &= (length >= 1) & (length <= WIDTH) & (total_tokens <= TOKENS)
        valid &= (position >= 0) & (position + length <= CONTEXT) & (tl.load(Pending + slot) >= 0)
        if not valid:
            tl.store(Status + slot, 3)
            tl.store(Error + slot, 34)


@triton.jit
def _verification_metadata(
    Slots,
    Live,
    Active,
    Positions,
    Pending,
    Candidates,
    PreviousAccepted,
    Delta,
    Tokens,
    Cu,
    ConvSlots,
    Fresh,
    StateIndices,
    Accepted,
    NumSeqs,
    NumTokens,
    RequestIds,
    QueryPositions,
    Rope,
    SequenceLengths,
    SlotMapping,
    PhysicalPages,
    PackedPages,
    Limits,
    StateRows,
    RawSlots,
    LIMITED: tl.constexpr,
    ROWS: tl.constexpr,
    ROWS_P2: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    CANDIDATE_STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    DELTA_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOTS: tl.constexpr = 4,
    PLE_PAD_ID: tl.constexpr = 248044,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    live = tl.minimum(tl.load(Live), ROWS)
    active = (row < live) & (tl.load(Active + row) != 0) & (slot >= 0) & (slot < SLOTS)

    rows_vec = tl.arange(0, ROWS_P2)
    r_in = rows_vec < ROWS
    r_live = r_in & (rows_vec < live)
    r_slot = tl.load(Slots + rows_vec, r_in, other=-1)
    r_active = r_live & (tl.load(Active + rows_vec, r_in, other=0) != 0) & (r_slot >= 0) & (r_slot < SLOTS)
    if LIMITED:
        r_lim = tl.load(Limits + rows_vec, r_in, other=0)
    else:
        r_lim = tl.full((ROWS_P2,), WIDTH, tl.int32)
    r_lim = tl.minimum(tl.maximum(r_lim, 0), WIDTH)
    r_len = tl.where(r_active, r_lim, 0)
    r_ends = tl.cumsum(r_len, 0)
    total = tl.minimum(tl.max(tl.where(r_in, r_ends, 0), 0), TOKENS)
    raw_end = tl.sum(tl.where(rows_vec == row, r_ends, 0), 0)
    own_len = tl.sum(tl.where(rows_vec == row, r_len, 0), 0)
    start = tl.minimum(raw_end - own_len, TOKENS)
    length = tl.minimum(own_len, TOKENS - start)

    position = tl.load(Positions + row)
    model_slot = tl.load(StateRows + slot * 8, active, other=-1)
    tl.store(Cu + row, start)
    if row == 0:
        tl.store(Cu + ROWS, total)
        tl.store(NumSeqs, live)
        tl.store(NumTokens, total)
    tl.store(ConvSlots + row, model_slot)
    tl.store(RawSlots + row, tl.where(active, slot + 1, -1))
    tl.store(Fresh + row, False)
    previous = tl.load(PreviousAccepted + slot, active, other=1)
    tl.store(Accepted + row, previous)
    columns = tl.arange(0, 8)
    indices = tl.where(columns == 0, tl.load(StateRows + slot * 8, active, other=0), 0)
    tl.store(StateIndices + row * 8 + columns, tl.where(active, indices, 0))
    tl.store(SequenceLengths + row, tl.where(active, position + length, 0))
    offsets = tl.arange(0, triton.next_power_of_2(WIDTH))
    in_context = active & (offsets < length) & (start + offsets < TOKENS)
    token = tl.load(Candidates + row * CANDIDATE_STRIDE + offsets, in_context, other=PLE_PAD_ID)
    token = tl.where(offsets == 0, tl.load(Pending + row), token)
    tl.store(Tokens + start + offsets, token, in_context)
    logical = position + offsets
    page = tl.load(PhysicalPages + slot * PAGES + logical // 64, in_context, other=-1)
    tl.store(RequestIds + start + offsets, row, in_context)
    tl.store(QueryPositions + start + offsets, logical, in_context)
    tl.store(SlotMapping + start + offsets, page * 64 + logical % 64, in_context)
    delta = tl.load(Delta + model_slot * DELTA_STRIDE, active, other=0)
    for axis in tl.static_range(3):
        tl.store(Rope + (start + offsets) * 3 + axis, logical + delta, in_context)
    for block in range(tl.cdiv(PAGES, BLOCK)):
        page_indices = block * BLOCK + tl.arange(0, BLOCK)
        pages = tl.load(PhysicalPages + slot * PAGES + page_indices, active & (page_indices < PAGES), other=-1)
        tl.store(PackedPages + row * PAGES + page_indices, pages, page_indices < PAGES)


@triton.jit
def _commit_hidden(
    Hidden,
    Residual,
    SavedHidden,
    SavedResidual,
    Rope,
    SavedRope,
    Slots,
    Count,
    PreviousAccepted,
    StateRows,
    Cu,
    Consumed,
    SavedConsumed,
    MemoryCapacity,
    TOKENS: tl.constexpr,
    HS: tl.constexpr,
    RS: tl.constexpr,
    RPS: tl.constexpr,
    CS: tl.constexpr,
    SCS: tl.constexpr,
    BLOCK: tl.constexpr,
    SLOTS: tl.constexpr = 4,
    HIDDEN: tl.constexpr = 2560,
    RESIDUAL: tl.constexpr = 10240,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot, count = tl.load(Slots + row), tl.load(Count + row)
    state_row = tl.load(StateRows + slot * 8, (slot >= 0) & (slot < SLOTS), other=0)
    offset = tl.load(Cu + row).to(tl.int64) + count - 1
    active = (count > 0) & (slot >= 0) & (slot < SLOTS) & (offset >= 0) & (offset < TOKENS)
    channel = tile * BLOCK + tl.arange(0, BLOCK)
    residual = tl.load(Residual + offset * RESIDUAL + channel, active & (channel < RESIDUAL), other=0)
    tl.store(SavedResidual + state_row * RS + channel, residual, active & (channel < RESIDUAL))
    hidden = tl.load(Hidden + offset * HIDDEN + channel, active & (channel < HIDDEN), other=0)
    tl.store(SavedHidden + state_row * HS + channel, hidden, active & (channel < HIDDEN))
    if tile == 0:
        tl.store(PreviousAccepted + slot, count, active)
        axes = tl.arange(0, 4)
        rope = tl.load(Rope + offset * 3 + axes, active & (axes < 3), other=-1)
        tl.store(SavedRope + state_row * RPS + axes, rope, active & (axes < 3))
        state_cap = tl.load(MemoryCapacity)
        save_cursor = active & (state_row > 0) & (state_row < state_cap)
        consumed_val = tl.load(Consumed + slot * CS, save_cursor, other=0)
        tl.store(SavedConsumed + state_row * SCS, consumed_val, save_cursor)


class PreparedVerificationState:
    """Bind speculative verification metadata resuming from each request's live state row."""

    def __init__(
        self,
        inputs,
        requests,
        pool,
        candidates: torch.Tensor,
        previous_accepted: torch.Tensor,
        *,
        width: int,
        rows: int,
        token_limits=None,
        target_token_capacity: int | None = None,
        ple_pad_id: int | None = None,
    ) -> None:
        if type(width) is not int or not 1 <= width <= 8 or (rows not in BATCH_CAPACITIES or rows > requests.capacity):
            raise ValueError("verification requires width 1 through 8 and a prepared batch within request capacity")
        if candidates.dtype != torch.int64 or candidates.shape != (requests.capacity, 8):
            raise ValueError("verification candidates require int64 [capacity,8]")
        tokens = rows * width if target_token_capacity is None else target_token_capacity
        if type(tokens) is not int or not rows <= tokens <= rows * width:
            raise ValueError("packed verification token capacity must lie within [rows, rows * width]")
        self.inputs, self.requests, self.pool = inputs, requests, pool
        self.tokens, self.rows, self.mode, self.width = tokens, rows, "decode", width
        self.previous_accepted = previous_accepted
        self.ple_pad_id = int(getattr(pool, "ple_pad_id", 248044) if ple_pad_id is None else ple_pad_id)
        device = inputs.token_ids.device
        self.token_ids = torch.full((self.tokens,), self.ple_pad_id, dtype=torch.int64, device=device)
        self.gdn = DeltaMetadata.allocate(rows, device, verification_columns=8)
        q = QSAMetadata.allocate(tokens=self.tokens, batch=rows, context=inputs.page_tables.shape[1] * 64, device=device)
        self.qsa = QSAMetadata(
            q.main_block_table,
            q.main_block_table,
            q.raw_state_slot_ids,
            q.request_ids,
            q.query_positions,
            q.rope_positions,
            q.sequence_lengths,
            self.gdn.query_start_loc,
            self.gdn.accepted_tokens,
            q.is_prefilling,
            q.slot_mapping,
        )
        self.token_state = PreparedTokenState(
            requests,
            self.token_ids,
            self.gdn.query_start_loc,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            history=requests.ple_history,
            history_pad_id=self.ple_pad_id,
        )
        self.token_state.prepare()
        self.ple = PLEMetadata(
            self.token_ids,
            self.gdn.query_start_loc,
            self.token_state.history,
            self.gdn.convolution_slots,
            self.gdn.fresh,
            self.gdn.accepted_tokens,
            self.gdn.num_seqs,
            self.gdn.num_tokens,
        )
        self._validate = compile_kernel(
            _validate_round,
            (
                inputs.row_slot_ids,
                inputs.row_generations,
                inputs.live_rows,
                requests.generation,
                requests.status,
                requests.error_code,
                requests.pending_token,
                requests.consumed_tokens,
                inputs.query_lengths if token_limits is None else token_limits,
                token_limits is not None,
                rows,
                width,
                self.tokens,
                inputs.page_tables.shape[1] * 64,
                requests.consumed_tokens.stride(0),
                requests.capacity,
            ),
            (requests.capacity, 1, 1),
        )
        g, q, t = self.gdn, self.qsa, self.token_state
        self._metadata = compile_kernel(
            _verification_metadata,
            (
                inputs.row_slot_ids,
                inputs.live_rows,
                t.active,
                t.positions,
                t.pending_tokens,
                candidates,
                previous_accepted,
                pool.rope_delta,
                self.token_ids,
                g.query_start_loc,
                g.convolution_slots,
                g.fresh,
                g.state_indices,
                g.accepted_tokens,
                g.num_seqs,
                g.num_tokens,
                q.request_ids,
                q.query_positions,
                q.rope_positions,
                q.sequence_lengths,
                q.slot_mapping,
                inputs.page_tables,
                q.main_block_table,
                inputs.query_lengths if token_limits is None else token_limits,
                inputs.request_state_rows,
                q.raw_state_slot_ids,
                token_limits is not None,
                rows,
                triton.next_power_of_2(rows),
                width,
                self.tokens,
                candidates.stride(0),
                inputs.page_tables.shape[1],
                pool.rope_delta.stride(0),
                128,
                requests.capacity,
                self.ple_pad_id,
            ),
            (rows, 1, 1),
        )
        self._commit = []

    def prepare_commit(self, emitted_count, residual, hidden) -> None:
        pool, slots = self.pool, self.inputs.row_slot_ids
        g = pool.layout.geometry
        self._commit = []
        saved_residual = pool.reserved_region("target_residual")
        saved_rope = pool.reserved_region("target_residual_position")
        saved_consumed = pool.reserved_region("consumed_tokens")
        self._commit.append(
            compile_kernel(
                _commit_hidden,
                (
                    hidden,
                    residual,
                    pool.last_hidden,
                    saved_residual,
                    self.qsa.rope_positions,
                    saved_rope,
                    slots,
                    emitted_count,
                    self.previous_accepted,
                    self.inputs.request_state_rows,
                    self.gdn.query_start_loc,
                    self.requests.consumed_tokens,
                    saved_consumed,
                    pool.memory_capacity,
                    self.tokens,
                    pool.last_hidden.stride(0),
                    saved_residual.stride(0),
                    saved_rope.stride(0),
                    self.requests.consumed_tokens.stride(0),
                    saved_consumed.stride(0),
                    1024,
                    self.requests.capacity,
                    g.hidden_size,
                    g.residual_width,
                ),
                (self.rows, triton.cdiv(g.residual_width, 1024), 1),
            )
        )

    def begin(self) -> None:
        self._validate()
        self.token_state.gather()
        self.token_ids.fill_(self.ple_pad_id)
        self.qsa.request_ids.fill_(-1)
        self.qsa.query_positions.fill_(-1)
        self.qsa.rope_positions.fill_(-1)
        self.qsa.slot_mapping.fill_(-1)
        self._metadata()

    def commit(self) -> None:
        for operation in self._commit:
            operation()


__all__ = ["PreparedVerificationState"]
