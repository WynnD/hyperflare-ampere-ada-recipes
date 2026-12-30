# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured TP=1 MTP proposals, target verification, and commit rounds for Qwen3.8."""

from __future__ import annotations

from typing import Any

import torch

from ignition.components.state import gather_rows
from ignition.preparation.scratch import bind_scratch

from hyperflare_ampere_ada_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_ampere_ada_recipes.components.gdn_recovery import GDNLayerRecords, PreparedGDNCommit
from hyperflare_ampere_ada_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)

from .decoder import PreparedDecoder
from .draft_state import DRAFT_RAW_FIELDS, DraftMetadata
from .mtp import MTPScratch, PreparedMTP
from .speculative_state import PreparedVerificationState


def slice_draft_probabilities(
    backing: torch.Tensor,
    batch: int,
    effective_width: int,
) -> torch.Tensor:
    """Return a contiguous ``(batch, max(1, effective_width - 1), vocab)`` view into ``backing``."""
    if backing.ndim != 3:
        raise ValueError(f"draft probability backing must be 3D, got shape {tuple(backing.shape)}")
    if not backing.is_contiguous():
        raise ValueError("draft probability backing must be contiguous")
    cols = max(1, int(effective_width) - 1)
    vocab = int(backing.shape[2])
    elems = int(batch) * cols * vocab
    if int(batch) <= 0 or elems > backing.numel():
        raise ValueError(
            f"requested draft probabilities {(int(batch), cols, vocab)} exceed backing {tuple(backing.shape)}"
        )
    return backing.reshape(-1)[:elems].view(int(batch), cols, vocab)


class SpeculativePreparation:
    """Shared persistent owners for all TP=1 speculative graph capacities."""

    def __init__(
        self,
        *,
        weights,
        mtp_weights,
        pool,
        requests,
        inputs,
        scratch,
        workspaces,
        rotary,
        cache,
        table,
        session,
        completion,
        frame,
        sequence,
        context: int,
        prefill_capacity: int,
        max_cache_pages: int,
        verification_width: int = 8,
        sampling_workspace=None,
        max_packed_tokens: int | None = None,
        selector_scratch: Any = None,
    ) -> None:
        self.weights = weights
        self.mtp_weights = mtp_weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.scratch = scratch
        self.workspaces = workspaces
        self.rotary = rotary
        self.cache = cache
        self.table = table
        self.session = session
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.context = int(context)
        self.max_cache_pages = int(max_cache_pages)
        self.geometry = g = pool.layout.geometry
        self.mtp_layer_idx = g.mtp_layer_idx
        self.residual_width = g.residual_width
        device = pool.backing.device
        if type(verification_width) is not int or not 1 <= verification_width <= 8:
            raise ValueError("verification width must be between one and eight")
        self.verification_width = verification_width
        self.sampling_workspace = sampling_workspace
        self.selector_scratch = selector_scratch

        b, w = requests.capacity, verification_width
        residual_tokens = b * w if max_packed_tokens is None else max(b, int(max_packed_tokens))
        self.verification_residual = torch.zeros(
            (residual_tokens, g.residual_width), dtype=torch.bfloat16, device=device
        )
        self.mtp_scratch = MTPScratch.allocate(
            prefill_capacity,
            requests.capacity,
            device,
            hyperconnection_lowrank=int(mtp_weights.final_hc.input_mix_weight_down.weight.shape[0]),
            geometry=g,
            int8_kv=bool(getattr(cache[g.mtp_layer_idx], "int8_kv", False)),
        )
        self.feedback_hidden = self.mtp_scratch.hyperconnection.normalized
        self.prefill_residual = scratch.residual
        self.raw_backup = {name: torch.empty_like(getattr(cache[g.mtp_layer_idx], name)) for name in DRAFT_RAW_FIELDS}
        self.previous_accepted = torch.ones(requests.capacity, dtype=torch.int32, device=device)
        self.candidates = torch.zeros((requests.capacity, 8), dtype=torch.int64, device=device)
        self.draft_probabilities = torch.zeros(
            (b, max(1, w - 1), requests.vocab_size),
            dtype=torch.float32,
            device=device,
        )
        self.draft_tables = torch.full((requests.capacity, context // 64), -1, dtype=torch.int32, device=device)
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_rng_generation = torch.zeros(requests.capacity, dtype=torch.int64, device=device)
        self.draft_rng_offset = torch.zeros(requests.capacity, dtype=torch.int64, device=device)

        heads = next(iter(pool.gdn.values())).recurrent.shape[1] if pool.gdn else 0
        self.gdn_records = (
            GDNLayerRecords.allocate(
                pool.gdn, requests.capacity, device, key_heads=g.linear_num_key_heads, value_heads=heads
            )
            if pool.gdn
            else None
        )
        self.owners: list[Any] = []
        self.decoders: list[Any] = []
        self.mtp_modules: list[PreparedMTP] = []

    def draft_metadata(self, tokens: int, rows: int) -> DraftMetadata:
        return DraftMetadata(
            tokens=tokens,
            rows=rows,
            context=self.context,
            device=self.pool.backing.device,
            hidden=self.feedback_hidden[:tokens],
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {"draft_page_tables": self.draft_tables}

    def mtp(self, metadata: DraftMetadata, name: str, *, cache_only: bool = False) -> PreparedMTP:
        module = PreparedMTP(
            self.mtp_weights,
            self.mtp_scratch.rows(metadata.tokens, metadata.rows),
            metadata.token_ids,
            metadata.hidden,
            self.cache[self.mtp_layer_idx],
            metadata.qsa,
            self.rotary,
            self.workspaces,
            output_indices=metadata.output_indices,
            session=self.session,
            name=name,
            draft_tokens=7,
            max_cache_pages=self.max_cache_pages,
            cache_only=cache_only,
            selector_scratch=self.selector_scratch,
        )
        self.mtp_modules.append(module)
        return module

    def prefill(self, decoder: PreparedDecoder, name: str) -> PreparedPrefillAbsorption:
        op = PreparedPrefillAbsorption(self, decoder, name)
        self.owners.append(op)
        return op

    def round(self, batch: int, width: int, name: str, *, target_token_capacity: int | None = None) -> PreparedSpeculativeRound:
        op = PreparedSpeculativeRound(
            self, batch, width, name, decoder_factory=PreparedDecoder, target_token_capacity=target_token_capacity
        )
        self.owners.append(op)
        return op

    def rebind_pages_for_preparation(self, cache) -> None:
        self.cache = cache
        for decoder in self.decoders:
            decoder.rebind_pages_for_preparation(cache)
        for module in self.mtp_modules:
            module.rebind_pages_for_preparation(cache[self.mtp_layer_idx])


class PreparedPrefillAbsorption:
    """Absorb P-1 target-derived pairs into the MTP KV cache during prefill."""

    def __init__(self, owner: SpeculativePreparation, decoder: PreparedDecoder, name: str) -> None:
        self.owner = owner
        self.decoder = decoder
        tokens = decoder.state.tokens
        device = owner.pool.backing.device
        self.metadata = owner.draft_metadata(tokens, 1)
        self.mtp = owner.mtp(self.metadata, f"{name}.mtp_absorb", cache_only=True)
        self.target_residual = owner.prefill_residual[:tokens]
        decoder.residual_output = self.target_residual
        self.previous = torch.zeros((1, owner.residual_width), dtype=torch.bfloat16, device=device)
        self.previous_rope = torch.zeros((1, 3), dtype=torch.int64, device=device)
        self.indices = torch.arange(tokens, device=device)

    def __call__(self) -> None:
        o, decoder = self.owner, self.decoder
        slots = o.inputs.row_slot_ids[:1]
        safe = slots.long().clamp(0, o.requests.capacity - 1)
        before = o.requests.consumed_tokens[safe].clone()
        state_rows = o.inputs.request_state_rows[safe, 0]
        gather_rows(o.pool.reserved_region("target_residual"), state_rows, self.previous)
        gather_rows(o.pool.reserved_region("target_residual_position"), state_rows, self.previous_rope)

        decoder()

        active = decoder.state.token_state.active.bool()
        length = (decoder.state.gdn.query_start_loc[1:] - decoder.state.gdn.query_start_loc[:-1]).long()
        shift = (before == 0).long()
        idx = (self.indices + shift[0]).clamp_max(self.indices.numel() - 1)
        hidden = self.target_residual[(idx - 1).clamp_min(0)]
        rope = decoder.state.qsa.rope_positions[(idx - 1).clamp_min(0)]
        first = (self.indices == 0) & (before[0] > 0)
        hidden = torch.where(first[:, None], self.previous, hidden)
        rope = torch.where(first[:, None], self.previous_rope, rope)
        lengths = torch.where(active, (length - shift).clamp_min(0), 0)
        self.metadata.set(
            slots,
            lengths,
            (before - 1).clamp_min(0),
            decoder.state.ple.token_ids[idx],
            hidden,
            rope,
            o.draft_tables,
            capacity=self.indices.numel(),
        )
        self.mtp(
            self.metadata.token_ids,
            self.metadata.hidden,
            self.metadata.qsa,
            self.metadata.output_indices,
        )


class PreparedSpeculativeRound:
    """Single CUDA-graph-capturable MTP draft + target verify + stochastic accept + commit round."""

    def __init__(
        self,
        owner: SpeculativePreparation,
        batch: int,
        width: int,
        name: str,
        *,
        decoder_factory,
        target_token_capacity: int | None = None,
    ) -> None:
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        if not 1 <= width <= owner.verification_width:
            raise ValueError("round exceeds prepared verification scratch capacity")
        tokens = batch * width if target_token_capacity is None else int(target_token_capacity)
        if not batch <= tokens <= batch * width:
            raise ValueError("packed verification capacity must lie in [batch, batch * width]")
        self.target_token_capacity = tokens
        self.effective_width = min(width, tokens)
        self.use_compact_logits = batch > 1
        device = owner.pool.backing.device

        self.token_limits = owner.inputs.query_lengths[:batch]
        self.state = PreparedVerificationState(
            owner.inputs,
            owner.requests,
            owner.pool,
            owner.candidates,
            owner.previous_accepted,
            width=width,
            rows=batch,
            token_limits=self.token_limits,
            target_token_capacity=tokens,
        )
        scratch = owner.scratch.rows(tokens, tokens)
        self.target_residual = owner.verification_residual[:tokens]
        self.decoder = decoder_factory(
            owner.weights,
            scratch,
            self.state,
            owner.cache,
            owner.rotary,
            owner.table,
            owner.workspaces,
            owner.completion,
            owner.frame,
            owner.sequence,
            session=owner.session,
            name=f"{name}.target",
            max_cache_pages=owner.max_cache_pages,
            residual_output=self.target_residual,
            verification=True,
            gdn_records=owner.gdn_records if width > 1 else None,
            gdn_in_place=width == 1 and owner.gdn_records is not None,
            selector_scratch=owner.selector_scratch,
        )
        owner.decoders.append(self.decoder)

        self.draft_metadata = owner.draft_metadata(batch, batch)
        self.draft = owner.mtp(self.draft_metadata, f"{name}.draft") if self.effective_width > 1 else None
        self.absorb_metadata = owner.draft_metadata(tokens, batch)
        self.absorb = owner.mtp(self.absorb_metadata, f"{name}.absorb", cache_only=True)

        self.previous = torch.zeros((batch, owner.residual_width), dtype=torch.bfloat16, device=device)
        self.previous_rope = torch.zeros((batch, 3), dtype=torch.int64, device=device)
        self.rope_delta = torch.zeros((batch,), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((batch, max(1, self.effective_width - 1)), dtype=torch.int64, device=device)
        self.draft_probabilities = slice_draft_probabilities(
            owner.draft_probabilities, batch, self.effective_width
        )
        self.draft_valid = torch.zeros((batch, max(1, self.effective_width - 1)), dtype=torch.bool, device=device)
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(self.effective_width, device=device)
        self.seed = torch.zeros(batch, dtype=torch.int64, device=device)
        self.offset = torch.zeros(batch, dtype=torch.int64, device=device)
        self.sampled = torch.zeros(batch, dtype=torch.int64, device=device)
        self.name = name
        self.operations: Any = None
        self.gdn_commit: PreparedGDNCommit | None = None

    def prepare(self) -> None:
        if self.operations is not None:
            return
        o, b, w, ew = self.owner, self.batch, self.width, self.effective_width
        device = o.pool.backing.device
        slots, epochs = o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b]
        if self.use_compact_logits:
            logits_example = self.decoder.scratch.logits
            tokens_example = torch.zeros((b, ew), dtype=torch.int64, device=device)
            compact_kwargs = {
                "sample_indices": torch.zeros((b * ew,), dtype=torch.int64, device=device),
                "batch": b,
                "width": ew,
            }
        else:
            logits_example = self.decoder.scratch.logits.view(b, ew, -1)
            tokens_example = self.state.token_ids.view(b, ew)
            compact_kwargs = {}

        target = PreparedSpeculativeDistributions(
            logits_example,
            o.requests,
            slots,
            epochs,
            o.inputs.live_rows,
            self.drafts[:, : ew - 1],
            token_limits=self.token_limits,
            **compact_kwargs,
            row_offsets=self.state.gdn.query_start_loc[:b],
            grammar_delivery=False,
        )
        proposals = tuple(
            PreparedDraftDistribution(
                self.draft.scratch.logits.view(b, 1, -1),
                o.requests,
                slots,
                epochs,
                o.inputs.live_rows,
                self.drafts[:, : ew - 1],
                prefix_offset=index,
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
            )
            for index in range(ew - 1)
        )
        target.prepare()
        for proposal in proposals:
            proposal.prepare()
        verify = PreparedStochasticVerification(
            self.draft_probabilities[:, : ew - 1],
            self.drafts[:, : ew - 1],
            target.probabilities,
            o.requests,
            slots,
            epochs,
            o.inputs.live_rows,
            rng=o.rng,
            draft_valid=self.draft_valid[:, : ew - 1],
            target_valid=target.valid,
            token_limits=self.token_limits,
            consume_inputs=True,
            inplace_mask=True,
        )
        verify.prepare()
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            tokens_example,
            slots,
            epochs,
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=logits_example,
            compact_logits=self.use_compact_logits,
            rng=o.rng,
            draft_context_lag=1,
            token_limits=self.token_limits,
            verification_width=w,
            grammar_delivery=False,
        )
        commit.prepare()
        self.emitted_count = torch.zeros((b,), dtype=torch.int32, device=device)
        self.state.prepare_commit(self.emitted_count, self.target_residual, self.decoder.scratch.hidden)
        if o.gdn_records is not None and w > 1:
            heads = o.gdn_records.delta.shape[2]
            self.gdn_commit = PreparedGDNCommit(
                o.pool.backing,
                {layer: st.recurrent for layer, st in o.pool.gdn.items()},
                o.gdn_records,
                self.state.gdn,
                self.emitted_count,
                key_heads=o.geometry.linear_num_key_heads,
                value_heads=heads,
            )
        target.functional(session=o.session, dynamic_inputs=False)
        for proposal in proposals:
            proposal.functional(session=o.session, dynamic_inputs=False)
        verify.functional(session=o.session, dynamic_inputs=False)
        commit.functional(session=o.session, dynamic_inputs=False)
        self.operations = (target, proposals, verify, commit)

    def __call__(self) -> None:
        assert self.operations is not None
        o, b, ew = self.owner, self.batch, self.effective_width
        target, proposals, verify, commit = self.operations
        slots = o.inputs.row_slot_ids[:b]
        safe = slots.long().clamp(0, o.requests.capacity - 1)
        active = (
            (self.rows < o.inputs.live_rows[0])
            & (slots >= 0)
            & (slots < o.requests.capacity)
            & (o.requests.generation[safe] == o.inputs.row_generations[:b])
            & (o.requests.status[safe] == 1)
        )
        before = o.requests.consumed_tokens[safe].clone()
        pending = o.requests.pending_token[safe].clone()
        gather_rows(o.pool.reserved_region("target_residual"), o.inputs.request_state_rows[safe, 0], self.previous)
        gather_rows(
            o.pool.reserved_region("target_residual_position"),
            o.inputs.request_state_rows[safe, 0],
            self.previous_rope,
        )
        delta = gather_rows(o.pool.reserved_region("rope_delta"), o.inputs.request_state_rows[safe, 0], self.rope_delta)

        mtp_state = o.cache[o.mtp_layer_idx]
        for fname in DRAFT_RAW_FIELDS:
            o.raw_backup[fname].copy_(getattr(mtp_state, fname))

        self.drafts.zero_()
        self.draft_valid.zero_()
        base_offset = torch.where(
            o.draft_rng_generation[safe] == o.requests.generation[safe],
            o.draft_rng_offset[safe],
            0,
        )
        self.seed.copy_(o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN)

        draft_result = None
        for index, proposal in enumerate(proposals):
            assert self.draft is not None
            hidden = self.previous if index == 0 else draft_result.residual[self.draft_metadata.output_indices]
            tokens = pending if index == 0 else self.drafts[:, index - 1]
            rope = self.previous_rope if index == 0 else (before + index - 1 + delta)[:, None].expand(-1, 3)
            draft_active = active & (index < self.token_limits - 1)
            self.draft_metadata.set(
                slots, draft_active.long(), before - 1 + index, tokens, hidden, rope, o.draft_tables, capacity=1
            )
            draft_result = self.draft(
                self.draft_metadata.token_ids,
                self.draft_metadata.hidden,
                self.draft_metadata.qsa,
                self.draft_metadata.output_indices,
            )
            assert draft_result is not None
            self.offset.copy_(base_offset + 4 * index)
            proposal_scratch = bind_scratch(proposal.layout, device=slots.device)
            probs = proposal.run(
                proposal_scratch,
                draft_result.logits.view(b, 1, -1),
                candidates=self.drafts[:, : ew - 1],
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
                slots=slots,
                generations=o.inputs.row_generations[:b],
                live_rows=o.inputs.live_rows,
            )
            self.draft_probabilities[:, index].copy_(probs[:, 0])
            self.drafts[:, index].copy_(self.sampled)
            self.draft_valid[:, index].copy_(proposal_scratch["valid"][:, 0])

        if ew > 1:
            slot_ids = torch.arange(o.requests.capacity, device=slots.device)
            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_rng_offset.copy_(torch.where(matched, base + 4 * (ew - 1), o.draft_rng_offset))
            o.draft_rng_generation.copy_(torch.where(matched, o.requests.generation, o.draft_rng_generation))
            self.drafts[:, : ew - 1].masked_fill_(self.columns[None, :-1] >= self.token_limits[:, None] - 1, 0)

        o.candidates[:b].zero_()
        o.candidates[:b, 0].copy_(pending)
        if ew > 1:
            o.candidates[:b, 1:ew].copy_(self.drafts[:, : ew - 1])

        self.decoder()

        cu_i32 = self.state.gdn.query_start_loc[:b]
        raw_idx = cu_i32.long()[:, None] + self.columns[None, :]
        idx = raw_idx.clamp(0, self.target_token_capacity - 1)
        tokens_bw = self.state.ple.token_ids[idx]

        target_scratch = bind_scratch(target.layout, device=slots.device)
        target_logits = self.decoder.scratch.logits if self.use_compact_logits else self.decoder.scratch.logits.view(b, ew, -1)
        sample_indices = raw_idx.reshape(-1) if self.use_compact_logits else None
        target_probs = target.run(
            target_scratch,
            target_logits,
            candidates=self.drafts[:, : ew - 1],
            slots=slots,
            generations=o.inputs.row_generations[:b],
            live_rows=o.inputs.live_rows,
            token_limits=self.token_limits,
            sample_indices=sample_indices,
        )
        verify_scratch = bind_scratch(
            PreparedStochasticVerification.scratch_layout(b, ew, o.requests.vocab_size, consume_inputs=True),
            device=slots.device,
        )
        acceptance = verify.run(
            verify_scratch,
            self.draft_probabilities[:, : ew - 1],
            target_probs,
            target_scratch["valid"],
            consume_inputs=True,
            drafts=self.drafts[:, : ew - 1],
            draft_valid=self.draft_valid[:, : ew - 1],
            slots=slots,
            generations=o.inputs.row_generations[:b],
            live_rows=o.inputs.live_rows,
            token_limits=self.token_limits,
        )
        committed = commit(
            target_logits,
            acceptance=acceptance,
            inputs=tokens_bw,
            slots=slots,
            generations=o.inputs.row_generations[:b],
            live_rows=o.inputs.live_rows,
            token_limits=self.token_limits,
            sample_indices=sample_indices,
        )
        self.emitted_count.copy_(committed.emitted_count)
        self.state.commit()
        if self.gdn_commit is not None:
            self.gdn_commit()

        for fname in DRAFT_RAW_FIELDS:
            getattr(mtp_state, fname).copy_(o.raw_backup[fname])

        residual_bw = self.target_residual[idx]
        rope_bw = self.state.qsa.rope_positions[idx]
        absorb_hidden = torch.cat((self.previous[:, None, :], residual_bw[:, :-1]), dim=1)
        absorb_rope = torch.cat((self.previous_rope[:, None, :], rope_bw[:, :-1]), dim=1)
        self.absorb_metadata.set(
            slots,
            committed.emitted_count.long(),
            before - 1,
            tokens_bw,
            absorb_hidden,
            absorb_rope,
            o.draft_tables,
            capacity=ew,
        )
        self.absorb(
            self.absorb_metadata.token_ids,
            self.absorb_metadata.hidden,
            self.absorb_metadata.qsa,
            self.absorb_metadata.output_indices,
        )


__all__ = [
    "PreparedPrefillAbsorption",
    "PreparedSpeculativeRound",
    "SpeculativePreparation",
    "slice_draft_probabilities",
]
