# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone TP=1 SM80/SM86/SM89 Qwen3.8-Flash-Next decoder weights, scratch, and execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from typing import Any

import torch

from ignition.components.sampling import PreparedCompletion, PreparedSampling
from ignition.preparation.persistent import persistent_cat
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_ampere_ada_recipes.components.embedding import PreparedEmbedding
from hyperflare_ampere_ada_recipes.components.gated_delta import GDNScratch, PreparedGDN
from hyperflare_ampere_ada_recipes.components.hyperconnection import (
    HyperconnectionScratch,
    PreparedHyperconnection,
)
from hyperflare_ampere_ada_recipes.components.linear import GroupedLinearWeights, prepare_projection

from .attention import PreparedAttention, QSAScratch, QSAState, RotaryTables
from .checkpoint import CheckpointManifest
from .checkpoint_schema import TEXT_PREFIX
from .geometry import QWEN38_GEOMETRY, QwenGeometry
from .moe import PreparedQwenMoE, QwenMoeScratch
from .mtp_weights import HyperconnectionModule, load_hyperconnection_module
from .ple import PLEScratch, PLETable, PreparedPLE
from .weights import QwenMoeWeights, QwenWeightLoader


@dataclass(frozen=True)
class _WeightModule:
    """Dataclass weight holder visible to ``declared_views``."""

    weight: torch.Tensor


@dataclass(frozen=True)
class _NormWeightModule:
    """Dataclass RMSNorm weight holder visible to ``declared_views``."""

    weight: torch.Tensor
    eps: float = 1e-6


@dataclass(frozen=True)
class _GDNNormModule:
    """Dataclass GDN output-norm holder visible to ``declared_views``."""

    weight: torch.Tensor
    variance_epsilon: float = 1e-6
    activation: str = "silu"


@weight_container(("conv1d", "A_log", "dt_bias", "norm"))
@dataclass(frozen=True)
class GDNLayerModule:
    """Loaded TP=1 GDN convolution, decay, and output-norm weights for one layer."""

    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_dim: int
    conv1d: _WeightModule
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    norm: _GDNNormModule


@weight_container(("conv1d", "norm_key", "norm_query", "norm_conv"))
@dataclass(frozen=True)
class PLELayerModule:
    """Loaded TP=1 PLE convolution and RMSNorm weights for layer 1."""

    hidden_size: int
    conv1d: _WeightModule
    norm_key: _NormWeightModule
    norm_query: _NormWeightModule
    norm_conv: _NormWeightModule


@weight_container(("attn_hc", "mlp_hc", "attention", "gdn_module", "moe"))
@dataclass(frozen=True)
class DecoderLayerWeights:
    """Loaded TP=1 weights for one Qwen3.8 decoder layer (GDN or QSA + MoE)."""

    layer_index: int
    is_qsa: bool
    attn_hc: HyperconnectionModule
    mlp_hc: HyperconnectionModule
    attention: Mapping[str, Any]
    gdn_module: GDNLayerModule | None
    moe: QwenMoeWeights


@weight_container(("module", "projections"))
@dataclass(frozen=True)
class PLEWeights:
    """Loaded TP=1 weights for layer-1 Per-Layer Embedding (PLE)."""

    module: PLELayerModule
    projections: dict[str, torch.Tensor]


@weight_container(("embed_tokens", "lm_head", "layers", "final_hc", "ple"))
@dataclass(frozen=True)
class ModelWeights:
    """Loaded TP=1 weights for Qwen3.8-Flash-Next (no transformers meta tree required)."""

    geometry: QwenGeometry
    embed_tokens: Any
    lm_head: Any
    final_hc: HyperconnectionModule
    layers: tuple[DecoderLayerWeights, ...]
    ple: PLEWeights | None
    device_bytes: int = 0
    mapped_host_bytes: int = 0

    @classmethod
    def load(
        cls,
        manifest: CheckpointManifest,
        device: torch.device | str = "cuda:0",
        *,
        host_allocator=None,
        exl3_host_cold_experts: int = 0,
        exl3_dynamic_lru_capacity: int = 0,
        exl3_expert_stats: str | None = None,
        max_lru_tokens: int = 16,
    ) -> ModelWeights:
        g = manifest.geometry
        eps = float(getattr(g, "rms_norm_eps", 1e-6))
        raw_config = json.loads((manifest.snapshot / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw_config.get("text_config", raw_config)
        output_gate_type = str(text_cfg.get("output_gate_type") or text_cfg.get("hidden_act") or "silu")
        with QwenWeightLoader(
            manifest,
            device=device,
            host_allocator=host_allocator,
            exl3_host_cold_experts=exl3_host_cold_experts,
            exl3_dynamic_lru_capacity=exl3_dynamic_lru_capacity,
            exl3_expert_stats=exl3_expert_stats,
            max_lru_tokens=max_lru_tokens,
        ) as loader:
            embed_tokens = loader.load_embedding(f"{TEXT_PREFIX}.embed_tokens", stream_to_host=True)
            lm_head = loader.load_linear("lm_head")
            final_hc = load_hyperconnection_module(
                loader, f"{TEXT_PREFIX}.hyper_connection_mixer", has_inject=False, eps=eps
            )

            layers: list[DecoderLayerWeights] = []
            for idx in range(g.num_hidden_layers):
                prefix = f"{TEXT_PREFIX}.layers.{idx}"
                attn_hc = load_hyperconnection_module(
                    loader, f"{prefix}.attn_hyper_connection", has_inject=True, eps=eps
                )
                mlp_hc = load_hyperconnection_module(
                    loader, f"{prefix}.mlp_hyper_connection", has_inject=True, eps=eps
                )
                is_qsa = idx % 4 == 3
                if is_qsa:
                    ap = f"{prefix}.self_attn"
                    attn_w: dict[str, Any] = {
                        "q_proj": loader.load_linear(f"{ap}.q_proj"),
                        "k_proj": loader.load_linear(f"{ap}.k_proj"),
                        "v_proj": loader.load_linear(f"{ap}.v_proj"),
                        "o_proj": loader.load_linear(f"{ap}.o_proj"),
                        "indexer.index_qk_proj": loader.load_tensor(f"{ap}.indexer.index_qk_proj.weight"),
                        "q_norm": loader.load_tensor(f"{ap}.q_norm.weight"),
                        "k_norm": loader.load_tensor(f"{ap}.k_norm.weight"),
                        "indexer.q_layernorm": loader.load_tensor(f"{ap}.indexer.q_layernorm.weight"),
                        "indexer.k_layernorm": loader.load_tensor(f"{ap}.indexer.k_layernorm.weight"),
                    }
                    gdn_mod = None
                else:
                    ap = f"{prefix}.linear_attn"
                    in_qkv = loader.load_linear(f"{ap}.in_proj_qkv")
                    in_z = loader.load_linear(f"{ap}.in_proj_z")
                    in_b = loader.load_tensor(f"{ap}.in_proj_b.weight", temporary=True)
                    in_a = loader.load_tensor(f"{ap}.in_proj_a.weight", temporary=True)
                    in_ba_persistent = persistent_cat((in_b, in_a), dim=0)
                    record_numeric_tensor(in_ba_persistent)
                    loader.device_bytes += int(in_ba_persistent.nbytes)
                    del in_b, in_a
                    out_p = loader.load_linear(f"{ap}.out_proj")
                    attn_w = {
                        "in_proj_qkvz": GroupedLinearWeights(
                            parts=(in_qkv, in_z),
                            widths=(
                                int(in_qkv.shape[0]) if isinstance(in_qkv, torch.Tensor) else int(in_qkv.out_features),
                                int(in_z.shape[0]) if isinstance(in_z, torch.Tensor) else int(in_z.out_features),
                            ),
                        ),
                        "in_proj_ba": in_ba_persistent,
                        "out_proj": out_p,
                    }
                    gdn_mod = GDNLayerModule(
                        num_k_heads=g.linear_num_key_heads,
                        num_v_heads=g.linear_num_value_heads,
                        head_k_dim=128,
                        head_v_dim=128,
                        conv_dim=g.gdn_conv_dim,
                        conv1d=_WeightModule(weight=loader.load_tensor(f"{ap}.conv1d.weight")),
                        A_log=loader.load_tensor(f"{ap}.A_log", dtype=torch.float32),
                        dt_bias=loader.load_tensor(f"{ap}.dt_bias"),
                        norm=_GDNNormModule(
                            weight=loader.load_tensor(f"{ap}.norm.weight"),
                            variance_epsilon=eps,
                            activation=output_gate_type,
                        ),
                    )
                moe = loader.load_moe(idx)
                layers.append(
                    DecoderLayerWeights(
                        layer_index=idx,
                        is_qsa=is_qsa,
                        attn_hc=attn_hc,
                        mlp_hc=mlp_hc,
                        attention=attn_w,
                        gdn_module=gdn_mod,
                        moe=moe,
                    )
                )

            ple_prefix = f"{TEXT_PREFIX}.layers.1.ple"
            ple_w: PLEWeights | None = None
            if loader.has_tensor(f"{ple_prefix}.conv1d.weight"):
                ple_mod = PLELayerModule(
                    hidden_size=g.hidden_size,
                    conv1d=_WeightModule(weight=loader.load_tensor(f"{ple_prefix}.conv1d.weight")),
                    norm_key=_NormWeightModule(
                        weight=loader.load_tensor(f"{ple_prefix}.norm_key.weight"), eps=eps
                    ),
                    norm_query=_NormWeightModule(
                        weight=loader.load_tensor(f"{ple_prefix}.norm_query.weight"), eps=eps
                    ),
                    norm_conv=_NormWeightModule(
                        weight=loader.load_tensor(f"{ple_prefix}.norm_conv.weight"), eps=eps
                    ),
                )
                ple_proj = {
                    "key_proj": loader.load_tensor(f"{ple_prefix}.key_proj.weight"),
                    "value_proj": loader.load_tensor(f"{ple_prefix}.value_proj.weight"),
                }
                ple_w = PLEWeights(module=ple_mod, projections=ple_proj)

            return cls(
                geometry=g,
                embed_tokens=embed_tokens,
                lm_head=lm_head,
                final_hc=final_hc,
                layers=tuple(layers),
                ple=ple_w,
                device_bytes=loader.device_bytes,
                mapped_host_bytes=loader.mapped_host_bytes,
            )

    def dynamic_lru_expert_weights(self) -> tuple[Any, ...]:
        """Return all ``EXL3DynamicLRUSwiGLURoutedExpertsWeight`` instances across layers."""
        from hyperflare_ampere_ada_recipes.components.exl3 import (
            EXL3MixedRateSwiGLURoutedExpertsWeight,
        )
        from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
            EXL3DynamicLRUSwiGLURoutedExpertsWeight,
        )

        found: list[Any] = []
        for layer in self.layers:
            exp = layer.moe.experts
            if isinstance(exp, EXL3DynamicLRUSwiGLURoutedExpertsWeight):
                found.append(exp)
            elif isinstance(exp, EXL3MixedRateSwiGLURoutedExpertsWeight):
                for bucket in exp.buckets:
                    if isinstance(bucket, EXL3DynamicLRUSwiGLURoutedExpertsWeight):
                        found.append(bucket)
        return tuple(found)


@dataclass(frozen=True)
class DecoderScratch:
    """Caller-owned scratch shared across all 48 serialized Qwen3.8 layers."""

    embedding: torch.Tensor
    residual: torch.Tensor
    hidden: torch.Tensor
    sample_hidden: torch.Tensor
    logits: torch.Tensor
    hyperconnection: HyperconnectionScratch
    gdn: GDNScratch
    qsa: QSAScratch
    moe: QwenMoeScratch
    ple: PLEScratch

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sample_rows: int,
        device: torch.device,
        *,
        geometry: QwenGeometry = QWEN38_GEOMETRY,
        int8_kv: bool = False,
    ) -> DecoderScratch:
        if tokens <= 0 or not 0 < sample_rows <= tokens:
            raise ValueError("DecoderScratch requires 0 < sample_rows <= tokens")
        g = geometry
        hidden, residual, vocab = g.hidden_size, g.residual_width, g.vocab_size

        def zeros(rows: int, width: int) -> torch.Tensor:
            return torch.zeros((rows, width), dtype=torch.bfloat16, device=device)

        embedding = zeros(tokens, hidden)
        residual_buf = zeros(tokens, residual)
        hidden_buf = zeros(tokens, hidden)
        sample_hidden = zeros(sample_rows, hidden)
        logits = zeros(sample_rows, vocab)
        block_input = zeros(tokens, hidden)
        block_output = zeros(tokens, hidden)
        projected = zeros(tokens, (g.hc_lowrank + 4 + 63) // 64 * 64)

        hc = HyperconnectionScratch.allocate(
            tokens,
            device,
            projected=projected,
            block_input=block_input,
            lowrank=g.hc_lowrank,
            hidden_size=hidden,
        )
        gdn = GDNScratch.allocate(
            tokens,
            device,
            output=block_output,
            key_heads=g.linear_num_key_heads,
            value_heads=g.linear_num_value_heads,
            hidden_size=hidden,
        )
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
        ple = PLEScratch.allocate(tokens, device, hidden_size=hidden)
        return cls(embedding, residual_buf, hidden_buf, sample_hidden, logits, hc, gdn, qsa, moe, ple)

    def rows(self, tokens: int, sample_rows: int) -> DecoderScratch:
        if not 0 < sample_rows <= min(tokens, self.logits.shape[0]) or tokens > self.residual.shape[0]:
            raise ValueError("DecoderScratch view exceeds persistent token/sample capacity")
        return DecoderScratch(
            self.embedding[:tokens],
            self.residual[:tokens],
            self.hidden[:tokens],
            self.sample_hidden[:sample_rows],
            self.logits[:sample_rows],
            self.hyperconnection.rows(tokens),
            self.gdn.rows(tokens),
            self.qsa.rows(tokens),
            self.moe.rows(tokens),
            PLEScratch(*(getattr(self.ple, f)[:tokens] for f in self.ple.__dataclass_fields__)),
        )


class PreparedDecoder:
    """TP=1 SM80/SM86/SM89 full Qwen3.8-Flash-Next decoder graph (prefill, decode, or verification)."""

    def __init__(
        self,
        weights: ModelWeights,
        scratch: DecoderScratch,
        state: Any,
        cache: Mapping[int, QSAState],
        rotary: RotaryTables,
        ple_table: PLETable | None,
        workspaces: ScratchArena | torch.Tensor | None,
        completion: Any = None,
        frame: torch.Tensor | None = None,
        sequence: torch.Tensor | None = None,
        *,
        session: Any,
        name: str,
        max_cache_pages: int | None = None,
        sample: bool = True,
        verification: bool = False,
        residual_output: torch.Tensor | None = None,
        gdn_records: Any = None,
        gdn_in_place: bool = False,
        sampling_workspace=None,
        selector_scratch: Any = None,
    ) -> None:
        self.weights = weights
        self.geometry = weights.geometry
        self.scratch = scratch
        self.state = state
        self.tokens = int(scratch.residual.shape[0])
        self.sample = bool(sample)
        self.verification = bool(verification)
        self.residual_output = residual_output
        self.gdn_records = gdn_records

        self.embedding = PreparedEmbedding(
            weights.embed_tokens,
            state.ple.token_ids,
            scratch.embedding,
            session=session,
            name=f"{name}.embedding",
            num_rows=state.gdn.num_tokens,
        )

        self.layers: list[tuple[PreparedHyperconnection, Any, PreparedHyperconnection, PreparedQwenMoE]] = []
        self.qsa_layers: list[PreparedAttention] = []
        block_input = scratch.hyperconnection.block_input
        for lw in weights.layers:
            l_name = f"{name}.layer{lw.layer_index}"
            attn_hc = PreparedHyperconnection(
                lw.attn_hc,
                scratch.hyperconnection,
                priming_state=scratch.residual,
                session=session,
                name=f"{l_name}.attn_hc",
            )
            if lw.is_qsa:
                attention: Any = PreparedAttention(
                    lw.attention,
                    block_input,
                    scratch.qsa,
                    cache[lw.layer_index],
                    state.qsa,
                    rotary,
                    session=session,
                    name=f"{l_name}.qsa",
                    draft_tokens=7 if state.pool.layout.speculative_tokens else 0,
                    workspace=workspaces,
                    projection_workspace=workspaces,
                    max_cache_pages=max_cache_pages,
                    rms_norm_eps=float(getattr(self.geometry, "rms_norm_eps", 1e-6)),
                    zero_centered=True,
                    selector_scratch=selector_scratch,
                )
                self.qsa_layers.append(attention)
            else:
                attention = PreparedGDN(
                    lw.gdn_module,
                    lw.attention,
                    block_input,
                    scratch.gdn,
                    state.pool.gdn[lw.layer_index],
                    state.gdn,
                    mode=state.mode,
                    session=session,
                    name=f"{l_name}.gdn",
                    workspace=workspaces,
                    projection_workspace=workspaces,
                    records=None if gdn_records is None else gdn_records[lw.layer_index],
                    in_place=gdn_in_place,
                )
            mlp_hc = PreparedHyperconnection(
                lw.mlp_hc,
                scratch.hyperconnection,
                priming_state=scratch.residual,
                session=session,
                name=f"{l_name}.mlp_hc",
            )
            attn_hc.prepare_combine_norm(
                mlp_hc,
                priming_state=scratch.residual,
                session=session,
                name=f"{l_name}.attn_combine_norm",
            )
            moe = PreparedQwenMoE(
                block_input,
                lw.moe,
                session=session,
                name=f"{l_name}.moe",
                scratch=scratch.moe,
                workspace=workspaces,
                projection_workspace=workspaces,
                top_k=self.geometry.num_experts_per_tok,
            )
            self.layers.append((attn_hc, attention, mlp_hc, moe))

        # Collect all staged-prefill Dynamic-LRU MoE ops in execution order and
        # assign alternating double-buffer slots with 2-ahead prefetch links.
        staged_ops: list[Any] = []
        for _, _, _, moe_op in self.layers:
            staged_ops.extend(moe_op.dynamic_lru_prefill_ops())
        self._staged_prefill_ops: tuple[Any, ...] = tuple(staged_ops)
        for idx, op in enumerate(self._staged_prefill_ops):
            next_op = self._staged_prefill_ops[idx + 2] if idx + 2 < len(self._staged_prefill_ops) else None
            op.set_stage_schedule(slot=idx & 1, next_op=next_op, next_wait_free=True)

        self.ple: PreparedPLE | None = None
        if weights.ple is not None and len(self.layers) > 1:
            self.ple = PreparedPLE(
                weights.ple.module,
                weights.ple.projections,
                scratch.residual,
                scratch.ple,
                state.pool.ple_convolution,
                state.ple,
                ple_table,
                mode=state.mode,
                session=session,
                name=f"{name}.ple",
                workspace=workspaces,
            )

        # Fuse mlp_hc.combine with the next layer's attn_hc.grouped_rmsnorm.
        # When PLE is active at layer 1, layer 0's residual is modified by PLE
        # before layer 1's attn_hc, so fusion starts at layer 1.
        mlp_fuse_start = 1 if self.ple is not None else 0
        for idx in range(mlp_fuse_start, len(self.layers) - 1):
            _, _, mlp_hc_cur, _ = self.layers[idx]
            next_attn_hc, _, _, _ = self.layers[idx + 1]
            mlp_hc_cur.prepare_combine_norm(
                next_attn_hc,
                priming_state=scratch.residual,
                session=session,
                name=f"{name}.layer{idx}.mlp_combine_norm",
            )

        self.final_mixer: PreparedHyperconnection | None = None
        self.lm_head: Any = None
        self.sampler: PreparedSampling | None = None
        self.completion_recorder: PreparedCompletion | None = None
        if self.sample:
            self.final_mixer = PreparedHyperconnection(
                weights.final_hc,
                replace(scratch.hyperconnection, block_input=scratch.hidden),
                priming_state=scratch.residual,
                session=session,
                name=f"{name}.final_mixer",
            )
            if self.layers:
                self.layers[-1][2].prepare_combine_norm(
                    self.final_mixer,
                    priming_state=scratch.residual,
                    session=session,
                    name=f"{name}.layer{len(self.layers) - 1}.mlp_combine_norm",
                )
            if not self.verification:
                state.prepare_hidden(scratch.hidden, scratch.sample_hidden)
                state.prepare_residual(scratch.residual)
            self.lm_head = prepare_projection(
                scratch.sample_hidden if not self.verification else scratch.hidden,
                weights.lm_head,
                scratch.logits,
                session=session,
                name=f"{name}.lm_head",
                workspace=workspaces,
            )
            if not self.verification and completion is not None and frame is not None and sequence is not None:
                rows = int(scratch.logits.shape[0])
                self.sampler = PreparedSampling(
                    scratch.logits,
                    state.requests,
                    state.inputs.row_slot_ids[:rows],
                    state.inputs.row_generations[:rows],
                    state.inputs.live_rows,
                    completion,
                    frame,
                    sequence,
                    sample_enabled=state.inputs.sample_enabled[:rows],
                    workspace=sampling_workspace,
                    grammar_delivery=False,
                )
                self.sampler.prepare()
        else:
            state.prepare_rope_delta()
            state.prepare_residual(scratch.residual)
            if (
                not self.verification
                and completion is not None
                and frame is not None
                and sequence is not None
            ):
                self.completion_recorder = PreparedCompletion(
                    state.requests,
                    state.inputs.row_slot_ids[: state.rows],
                    state.inputs.row_generations[: state.rows],
                    state.inputs.live_rows,
                    completion,
                    frame,
                    sequence,
                )
                self.completion_recorder.prepare()

    def rebind_pages_for_preparation(self, cache: Mapping[int, QSAState]) -> None:
        for lw, qsa_op in zip(
            (lw for lw in self.weights.layers if lw.is_qsa),
            self.qsa_layers,
            strict=True,
        ):
            qsa_op.rebind_pages_for_preparation(cache[lw.layer_index])

    def forward_body(self, *, ple_embedding: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run embedding -> 48 layers (with PLE at layer 1) -> optional final_mixer -> logits."""
        if len(self._staged_prefill_ops) >= 1:
            self._staged_prefill_ops[0].prefetch_async(slot=0, wait_free=False)
        if len(self._staged_prefill_ops) >= 2:
            self._staged_prefill_ops[1].prefetch_async(slot=1, wait_free=False)

        if self.ple is not None and ple_embedding is None:
            self.ple.publish(self.state.ple)

        emb = self.embedding(token_ids=self.state.ple.token_ids, num_rows=self.state.gdn.num_tokens)
        self.scratch.residual.view(self.tokens, 4, self.geometry.hidden_size).copy_(emb[:, None, :])

        next_normalized: torch.Tensor | None = None
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            if index == 1 and self.ple is not None:
                self.ple.add_to_residual(
                    self.scratch.residual,
                    self.state.ple,
                    embedding=ple_embedding,
                    output=self.scratch.residual,
                )
                next_normalized = None
            mixed, injection = attn_hc.mix(
                self.scratch.residual, normalized=next_normalized
            )
            if index % 4 == 3:
                block = attention(mixed, self.state.qsa)
            else:
                block = attention(mixed)
            assert block is not None
            attn_hc.combine_norm(self.scratch.residual, block, injection)
            mixed_mlp, injection_mlp = mlp_hc.mix(
                self.scratch.residual, normalized=self.scratch.hyperconnection.normalized
            )
            moe_out = moe(mixed_mlp, num_valid_tokens=self.state.gdn.num_tokens)
            if mlp_hc.following is not None:
                mlp_hc.combine_norm(self.scratch.residual, moe_out, injection_mlp)
                next_normalized = self.scratch.hyperconnection.normalized
            else:
                mlp_hc.combine(self.scratch.residual, moe_out, injection_mlp)
                next_normalized = None

        if self._staged_prefill_ops:
            self._staged_prefill_ops[-1].join_copy_stream()

        if self.residual_output is not None and self.residual_output.data_ptr() != self.scratch.residual.data_ptr():
            self.residual_output.copy_(self.scratch.residual)

        if not self.sample:
            return self.scratch.residual, None

        assert self.final_mixer is not None and self.lm_head is not None
        hidden, _ = self.final_mixer.mix(
            self.scratch.residual, normalized=next_normalized
        )
        self.scratch.hidden.copy_(hidden)
        return self.scratch.residual, self.scratch.hidden

    def __call__(self) -> None:
        self.state.begin()
        _, hidden = self.forward_body()
        if not self.sample:
            self.state.finish(has_hidden=False)
            if self.completion_recorder is not None:
                self.completion_recorder()
            return
        if self.verification:
            assert hidden is not None and self.lm_head is not None
            self.lm_head(hidden, output=self.scratch.logits)
            return
        self.state.finish(has_hidden=True)
        assert self.lm_head is not None
        self.lm_head(self.scratch.sample_hidden, output=self.scratch.logits)
        if self.sampler is not None:
            self.sampler()


__all__ = [
    "DecoderLayerWeights",
    "DecoderScratch",
    "GDNLayerModule",
    "ModelWeights",
    "PLELayerModule",
    "PLEWeights",
    "PreparedDecoder",
]
