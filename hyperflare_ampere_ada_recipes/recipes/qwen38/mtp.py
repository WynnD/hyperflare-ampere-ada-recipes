# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone TP=1 SM80/SM86/SM89 Qwen3.8 MTP feedback and single-layer speculative drafter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
import triton
import triton.language as tl

from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton

from hyperflare_ampere_ada_recipes.components.embedding import PreparedEmbedding
from hyperflare_ampere_ada_recipes.components.hyperconnection import (
    HyperconnectionScratch,
    PreparedHyperconnection,
)
from hyperflare_ampere_ada_recipes.components.linear import prepare_projection

from .attention import PreparedAttention, QSAMetadata, QSAScratch, QSAState, RotaryTables
from .geometry import QWEN38_GEOMETRY, QwenGeometry
from .moe import PreparedQwenMoE, QwenMoeScratch
from .mtp_weights import MTPWeights


@triton.jit
def _gemma_rmsnorm_bf16_kernel(
    X,
    W,
    OUT,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute ``bf16(x * rsqrt(mean(x^2) + eps) * (1 + w))`` over each row."""
    row = tl.program_id(0).to(tl.int64)
    sum_sq = tl.zeros((), dtype=tl.float32)
    for start in tl.static_range(0, WIDTH, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < WIDTH
        x = tl.load(X + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(sum_sq / float(WIDTH) + EPS)
    for start in tl.static_range(0, WIDTH, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < WIDTH
        x = tl.load(X + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * inv_rms * (1.0 + w)).to(tl.bfloat16)
        tl.store(OUT + row * WIDTH + cols, y, mask=mask)


@dataclass(frozen=True)
class MTPOutput:
    """Outputs produced by one MTP draft pass."""

    residual: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor


torch.utils._pytree.register_dataclass(MTPOutput)


@dataclass(frozen=True)
class MTPScratch:
    """Caller-owned scratch for MTP feedback, QSA, MoE, and LM head."""

    embedding_ids: torch.Tensor
    embedding: torch.Tensor
    residual: torch.Tensor
    hidden: torch.Tensor
    selected_hidden: torch.Tensor
    logits: torch.Tensor
    hyperconnection: HyperconnectionScratch
    qsa: QSAScratch
    moe: QwenMoeScratch
    feedback_tok_norm: torch.Tensor
    feedback_state_norm: torch.Tensor
    feedback_tok_proj: torch.Tensor
    feedback_state_proj: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        output_rows: int,
        device: torch.device,
        *,
        hyperconnection_lowrank: int | None = None,
        geometry: QwenGeometry = QWEN38_GEOMETRY,
        int8_kv: bool = False,
    ) -> MTPScratch:
        if type(tokens) is not int or type(output_rows) is not int or not 0 < output_rows <= tokens:
            raise ValueError("MTP requires positive output rows no greater than token capacity")
        g = geometry
        hidden, residual, vocab = g.hidden_size, g.residual_width, g.vocab_size
        streams = residual // hidden
        lowrank = g.hc_lowrank if hyperconnection_lowrank is None else hyperconnection_lowrank

        def zeros(rows: int, width: int) -> torch.Tensor:
            return torch.zeros((rows, width), dtype=torch.bfloat16, device=device)

        ids = torch.zeros(tokens, dtype=torch.int64, device=device)
        embedding, residual_buf, hidden_buf = zeros(tokens, hidden), zeros(tokens, residual), zeros(tokens, hidden)
        selected, logits = zeros(output_rows, hidden), zeros(output_rows, vocab)
        block_input, block_output = zeros(tokens, hidden), zeros(tokens, hidden)
        projected = zeros(tokens, (lowrank + 4 + 63) // 64 * 64)
        qsa = QSAScratch.allocate(
            tokens,
            device,
            output=block_output,
            q_heads=g.num_attention_heads,
            kv_heads=g.num_key_value_heads,
            hidden_size=hidden,
            int8_kv=int8_kv,
        )
        moe = QwenMoeScratch.allocate(
            tokens,
            device,
            intermediate=g.moe_intermediate_size,
            hidden_size=hidden,
            num_experts=g.num_experts,
            top_k=g.num_experts_per_tok,
            output=block_output,
        )
        hc = HyperconnectionScratch.allocate(
            tokens,
            device,
            projected=projected,
            block_input=block_input,
            lowrank=lowrank,
            hidden_size=hidden,
        )
        feedback_tok_norm = zeros(tokens, hidden)
        feedback_state_norm = zeros(tokens, residual)
        feedback_tok_proj = zeros(tokens, hidden)
        feedback_state_proj = zeros(tokens * streams, hidden)
        return cls(
            ids,
            embedding,
            residual_buf,
            hidden_buf,
            selected,
            logits,
            hc,
            qsa,
            moe,
            feedback_tok_norm,
            feedback_state_norm,
            feedback_tok_proj,
            feedback_state_proj,
        )

    def rows(self, tokens: int, output_rows: int) -> MTPScratch:
        if (
            type(tokens) is not int
            or type(output_rows) is not int
            or not 0 < output_rows <= min(tokens, self.logits.shape[0])
            or not tokens <= self.residual.shape[0]
        ):
            raise ValueError("MTP view exceeds persistent token/output capacity")
        streams = self.residual.shape[1] // self.embedding.shape[1]
        return MTPScratch(
            self.embedding_ids[:tokens],
            self.embedding[:tokens],
            self.residual[:tokens],
            self.hidden[:tokens],
            self.selected_hidden[:output_rows],
            self.logits[:output_rows],
            self.hyperconnection.rows(tokens),
            self.qsa.rows(tokens),
            self.moe.rows(tokens),
            self.feedback_tok_norm[:tokens],
            self.feedback_state_norm[:tokens],
            self.feedback_tok_proj[:tokens],
            self.feedback_state_proj[: tokens * streams],
        )


class PreparedMTPFeedback:
    """SM80/SM86/SM89 CUDA-graph-safe MTP feedback matching ``b12x.sequence.mtp_feedback``."""

    def __init__(
        self,
        token_norm_weight: torch.Tensor,
        state_norm_weight: torch.Tensor,
        embedding_fc_weight: torch.Tensor,
        hidden_fc_weight: torch.Tensor,
        *,
        tokens: int,
        hidden_size: int = 2560,
        streams: int = 4,
        eps: float = 1e-6,
        device: torch.device | None = None,
        tok_norm_buf: torch.Tensor | None = None,
        state_norm_buf: torch.Tensor | None = None,
        tok_proj_buf: torch.Tensor | None = None,
        state_proj_buf: torch.Tensor | None = None,
    ) -> None:
        self.tokens = int(tokens)
        self.hidden_size = int(hidden_size)
        self.streams = int(streams)
        self.eps = float(eps)
        self.device = token_norm_weight.device if device is None else device
        self.token_norm_weight = token_norm_weight
        self.state_norm_weight = state_norm_weight
        self.embedding_fc_weight = embedding_fc_weight
        self.hidden_fc_weight = hidden_fc_weight

        self._tok_norm_buf = (
            torch.empty((self.tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if tok_norm_buf is None
            else tok_norm_buf
        )
        self._state_norm_buf = (
            torch.empty(
                (self.tokens, self.streams * self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if state_norm_buf is None
            else state_norm_buf
        )
        self._tok_proj_buf = (
            torch.empty((self.tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if tok_proj_buf is None
            else tok_proj_buf
        )
        self._state_proj_buf = (
            torch.empty(
                (self.tokens * self.streams, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if state_proj_buf is None
            else state_proj_buf
        )

        block = 1024
        self._tok_grid = (self.tokens, 1, 1)
        self._tok_opts = dict(WIDTH=self.hidden_size, EPS=self.eps, BLOCK=block, num_warps=4)
        with torch.cuda.device(self.device):
            self._tok_compiled = prepare_triton(
                _gemma_rmsnorm_bf16_kernel,
                (self._tok_norm_buf, self.token_norm_weight, self._tok_norm_buf),
                self._tok_grid,
                **self._tok_opts,
            ).compiled

            self._state_grid = (self.tokens, 1, 1)
            self._state_opts = dict(
                WIDTH=self.streams * self.hidden_size, EPS=self.eps, BLOCK=block, num_warps=4
            )
            self._state_compiled = prepare_triton(
                _gemma_rmsnorm_bf16_kernel,
                (self._state_norm_buf, self.state_norm_weight, self._state_norm_buf),
                self._state_grid,
                **self._state_opts,
            ).compiled

    def __call__(
        self,
        token_embedding: torch.Tensor,
        multi_state: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_embedding.shape != (self.tokens, self.hidden_size):
            raise ValueError(
                f"PreparedMTPFeedback expects token_embedding ({self.tokens}, {self.hidden_size}), "
                f"got {tuple(token_embedding.shape)}"
            )
        flat_state = multi_state.reshape(self.tokens, self.streams * self.hidden_size)
        dst = (
            torch.empty(
                (self.tokens, self.streams, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if out is None
            else out.view(self.tokens, self.streams, self.hidden_size)
        )
        with torch.no_grad(), torch.cuda.device(self.device):
            launch_triton(
                _gemma_rmsnorm_bf16_kernel,
                self._tok_compiled,
                (token_embedding.contiguous(), self.token_norm_weight, self._tok_norm_buf),
                self._tok_grid,
                **self._tok_opts,
            )
            launch_triton(
                _gemma_rmsnorm_bf16_kernel,
                self._state_compiled,
                (flat_state.contiguous(), self.state_norm_weight, self._state_norm_buf),
                self._state_grid,
                **self._state_opts,
            )
            torch.mm(
                self._tok_norm_buf,
                self.embedding_fc_weight.t(),
                out=self._tok_proj_buf,
            )
            torch.mm(
                self._state_norm_buf.view(self.tokens * self.streams, self.hidden_size),
                self.hidden_fc_weight.t(),
                out=self._state_proj_buf,
            )
            torch.add(
                self._state_proj_buf.view(self.tokens, self.streams, self.hidden_size),
                self._tok_proj_buf.unsqueeze(1),
                out=dst,
            )
        return dst if out is None else out


class PreparedMTP:
    """TP=1 SM80/SM86/SM89 single-layer MTP drafter for absorption and recursive proposals."""

    def __init__(
        self,
        weights: MTPWeights,
        scratch: MTPScratch,
        token_ids: torch.Tensor,
        target_hidden: torch.Tensor,
        qsa_state: QSAState,
        metadata: QSAMetadata,
        rotary: RotaryTables,
        workspace: ScratchArena | torch.Tensor | None,
        *,
        output_indices: torch.Tensor,
        session: Any,
        name: str,
        draft_tokens: int = 7,
        max_cache_pages: int | None = None,
        cache_only: bool = False,
        selector_scratch: Any = None,
    ) -> None:
        tokens = int(scratch.residual.shape[0])
        hidden_size = int(scratch.embedding.shape[1])
        self.tokens = tokens
        self.hidden_size = hidden_size
        self.cache_only = bool(cache_only)
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.output = MTPOutput(scratch.residual, scratch.hidden, scratch.logits)

        self.embedding = PreparedEmbedding(
            weights.embedding,
            scratch.embedding_ids,
            scratch.embedding,
            session=session,
            name=f"{name}.embedding",
        )
        self.feedback = PreparedMTPFeedback(
            weights.pre_fc_norm_embedding,
            weights.pre_fc_norm_hidden,
            weights.fc_embedding,
            weights.fc_hidden,
            tokens=tokens,
            hidden_size=hidden_size,
            eps=weights.rms_norm_eps,
            device=scratch.residual.device,
            tok_norm_buf=scratch.feedback_tok_norm,
            state_norm_buf=scratch.feedback_state_norm,
            tok_proj_buf=scratch.feedback_tok_proj,
            state_proj_buf=scratch.feedback_state_proj,
        )
        self.attn_hc = PreparedHyperconnection(
            weights.attn_hc,
            scratch.hyperconnection,
            priming_state=scratch.residual,
            session=session,
            name=f"{name}.attn_hc",
        )
        self.attention = PreparedAttention(
            weights.attention_weights,
            scratch.hyperconnection.block_input,
            scratch.qsa,
            qsa_state,
            metadata,
            rotary,
            session=session,
            name=f"{name}.qsa",
            draft_tokens=draft_tokens,
            workspace=workspace,
            projection_workspace=workspace,
            max_cache_pages=max_cache_pages,
            cache_only=cache_only,
            rms_norm_eps=weights.rms_norm_eps,
            zero_centered=True,
            selector_scratch=selector_scratch,
        )
        self.mlp_hc: PreparedHyperconnection | None = None
        self.moe: PreparedQwenMoE | None = None
        self.final_mixer: PreparedHyperconnection | None = None
        self.lm_head: Any = None
        if not cache_only:
            self.mlp_hc = PreparedHyperconnection(
                weights.mlp_hc,
                scratch.hyperconnection,
                priming_state=scratch.residual,
                session=session,
                name=f"{name}.mlp_hc",
            )
            self.attn_hc.prepare_combine_norm(
                self.mlp_hc,
                priming_state=scratch.residual,
                session=session,
                name=f"{name}.attn_combine_norm",
            )
            self.moe = PreparedQwenMoE(
                scratch.hyperconnection.block_input,
                weights.moe,
                session=session,
                name=f"{name}.moe",
                scratch=scratch.moe,
                workspace=workspace,
                projection_workspace=workspace,
                top_k=int(scratch.moe.router.ids.shape[1]),
            )
            self.final_mixer = PreparedHyperconnection(
                weights.final_hc,
                replace(scratch.hyperconnection, block_input=scratch.hidden),
                priming_state=scratch.residual,
                session=session,
                name=f"{name}.final_mixer",
            )
            self.lm_head = prepare_projection(
                scratch.selected_hidden,
                weights.lm_head,
                scratch.logits,
                session=session,
                name=f"{name}.lm_head",
                workspace=workspace,
            )

    def rebind_pages_for_preparation(self, state: QSAState) -> None:
        self.attention.rebind_pages_for_preparation(state)

    def __call__(
        self,
        token_ids: torch.Tensor,
        target_hidden: torch.Tensor,
        metadata: QSAMetadata,
        output_indices: torch.Tensor,
    ) -> MTPOutput | None:
        active = metadata.request_ids >= 0
        self.scratch.embedding_ids.copy_(torch.where(active, token_ids, 0))
        emb = self.embedding(token_ids=self.scratch.embedding_ids)
        self.feedback(emb, target_hidden, out=self.scratch.residual)
        self.scratch.residual.masked_fill_(~active[:, None], 0)

        mixed, injection = self.attn_hc.mix(self.scratch.residual)
        block = self.attention(mixed, metadata)
        if self.cache_only:
            return None

        assert self.mlp_hc is not None and self.moe is not None
        assert self.final_mixer is not None and self.lm_head is not None
        assert block is not None
        self.attn_hc.combine_norm(self.scratch.residual, block, injection)
        mixed_mlp, injection_mlp = self.mlp_hc.mix(
            self.scratch.residual, normalized=self.scratch.hyperconnection.normalized
        )
        moe_out = self.moe(mixed_mlp)
        self.mlp_hc.combine(self.scratch.residual, moe_out, injection_mlp)
        self.scratch.residual.masked_fill_(~active[:, None], 0)
        hidden, _ = self.final_mixer.mix(self.scratch.residual)
        self.scratch.hidden.copy_(hidden)
        torch.index_select(self.scratch.hidden, 0, output_indices, out=self.scratch.selected_hidden)
        self.lm_head(self.scratch.selected_hidden, output=self.scratch.logits)
        return self.output


__all__ = [
    "MTPOutput",
    "MTPScratch",
    "PreparedMTP",
    "PreparedMTPFeedback",
]
