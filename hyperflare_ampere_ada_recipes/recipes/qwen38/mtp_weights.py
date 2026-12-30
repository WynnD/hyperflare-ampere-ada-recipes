# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone TP=1 EXL3 MUL1 / BF16 weight loader for the Qwen3.8 single MTP layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ignition.preparation.rebuild_manifest import weight_container

from .checkpoint import CheckpointManifest
from .weights import QwenMoeWeights, QwenWeightLoader


class _WeightHolder(torch.nn.Module):
    """Minimal parameter holder compatible with PreparedHyperconnection and PreparedPLE."""

    def __init__(self, weight: torch.Tensor, *, eps: float | None = None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        if eps is not None:
            self.eps = float(eps)


class HyperconnectionModule(torch.nn.Module):
    """Lightweight standalone hyperconnection parameter holder (no transformers dependency)."""

    def __init__(
        self,
        *,
        hc_norm: torch.Tensor,
        down: torch.Tensor,
        up: torch.Tensor,
        inject: torch.Tensor | None = None,
        eps: float = 1e-6,
        hc_count: int = 4,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hc_norm.shape[0]) // self.hc_count
        self.hc_norm = _WeightHolder(hc_norm, eps=eps)
        self.input_mix_weight_down = _WeightHolder(down)
        self.input_mix_weight_up = _WeightHolder(up)
        self.block_inject_weight = None if inject is None else _WeightHolder(inject)


def load_hyperconnection_module(
    loader: QwenWeightLoader,
    prefix: str,
    *,
    has_inject: bool = True,
    eps: float = 1e-6,
) -> HyperconnectionModule:
    """Load one hyperconnection mixer (hc_norm, down, up, optional block_inject_weight)."""
    from hyperflare_ampere_ada_recipes.components.hyperconnection import packed_down_projection

    hc_norm = loader.load_tensor(f"{prefix}.hc_norm.weight")
    will_pack = has_inject and loader.has_tensor(f"{prefix}.block_inject_weight.weight")
    down = loader.load_tensor(f"{prefix}.input_mix_weight_down.weight", temporary=will_pack)
    up = loader.load_tensor(f"{prefix}.input_mix_weight_up.weight")
    inject = (
        loader.load_tensor(f"{prefix}.block_inject_weight.weight", temporary=True)
        if will_pack
        else None
    )
    mod = HyperconnectionModule(hc_norm=hc_norm, down=down, up=up, inject=inject, eps=eps)
    packed_down_projection(mod)
    return mod


@weight_container(
    (
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "fc_embedding",
        "fc_hidden",
        "attn_hc",
        "mlp_hc",
        "final_hc",
        "attn_q_proj",
        "attn_k_proj",
        "attn_v_proj",
        "attn_o_proj",
        "attn_q_norm",
        "attn_k_norm",
        "indexer_qk_proj",
        "indexer_q_norm",
        "indexer_k_norm",
        "moe",
    )
)
@dataclass(frozen=True)
class MTPWeights:
    """Loaded TP=1 weights for Qwen3.8's single-layer MTP speculative drafter."""

    pre_fc_norm_embedding: torch.Tensor
    pre_fc_norm_hidden: torch.Tensor
    fc_embedding: torch.Tensor
    fc_hidden: torch.Tensor
    attn_hc: HyperconnectionModule
    mlp_hc: HyperconnectionModule
    final_hc: HyperconnectionModule
    attn_q_proj: Any
    attn_k_proj: Any
    attn_v_proj: Any
    attn_o_proj: Any
    attn_q_norm: torch.Tensor
    attn_k_norm: torch.Tensor
    indexer_qk_proj: torch.Tensor
    indexer_q_norm: torch.Tensor
    indexer_k_norm: torch.Tensor
    moe: QwenMoeWeights
    embedding: Any = None
    lm_head: Any = None
    rms_norm_eps: float = 1e-6

    @property
    def attention_weights(self) -> dict[str, Any]:
        return {
            "q_proj": self.attn_q_proj,
            "k_proj": self.attn_k_proj,
            "v_proj": self.attn_v_proj,
            "o_proj": self.attn_o_proj,
            "indexer.index_qk_proj": self.indexer_qk_proj,
            "q_norm": self.attn_q_norm,
            "k_norm": self.attn_k_norm,
            "indexer.q_layernorm": self.indexer_q_norm,
            "indexer.k_layernorm": self.indexer_k_norm,
        }


def load_mtp_weights(
    manifest: CheckpointManifest,
    *,
    device: torch.device | str = "cuda:0",
    embedding: Any = None,
    lm_head: Any = None,
    host_allocator=None,
) -> MTPWeights:
    """Load the checkpoint's single MTP drafter layer (BF16/EXL3 attention + EXL3 MoE)."""
    eps = float(getattr(manifest.geometry, "rms_norm_eps", 1e-6))
    with QwenWeightLoader(manifest, device=device, host_allocator=host_allocator) as loader:
        layer_prefix = "mtp.layers.0"
        attn_prefix = f"{layer_prefix}.self_attn"
        mlp_prefix = f"{layer_prefix}.mlp"
        attn_hc = load_hyperconnection_module(loader, f"{layer_prefix}.attn_hyper_connection", has_inject=True, eps=eps)
        mlp_hc = load_hyperconnection_module(loader, f"{layer_prefix}.mlp_hyper_connection", has_inject=True, eps=eps)
        final_hc = load_hyperconnection_module(loader, "mtp.hyper_connection_mixer", has_inject=False, eps=eps)
        moe = loader.load_moe_prefix(mlp_prefix)
        return MTPWeights(
            pre_fc_norm_embedding=loader.load_tensor("mtp.pre_fc_norm_embedding.weight"),
            pre_fc_norm_hidden=loader.load_tensor("mtp.pre_fc_norm_hidden.weight"),
            fc_embedding=loader.load_tensor("mtp.fc_embedding.weight"),
            fc_hidden=loader.load_tensor("mtp.fc_hidden.weight"),
            attn_hc=attn_hc,
            mlp_hc=mlp_hc,
            final_hc=final_hc,
            attn_q_proj=loader.load_linear(f"{attn_prefix}.q_proj"),
            attn_k_proj=loader.load_linear(f"{attn_prefix}.k_proj"),
            attn_v_proj=loader.load_linear(f"{attn_prefix}.v_proj"),
            attn_o_proj=loader.load_linear(f"{attn_prefix}.o_proj"),
            attn_q_norm=loader.load_tensor(f"{attn_prefix}.q_norm.weight"),
            attn_k_norm=loader.load_tensor(f"{attn_prefix}.k_norm.weight"),
            indexer_qk_proj=loader.load_tensor(f"{attn_prefix}.indexer.index_qk_proj.weight"),
            indexer_q_norm=loader.load_tensor(f"{attn_prefix}.indexer.q_layernorm.weight"),
            indexer_k_norm=loader.load_tensor(f"{attn_prefix}.indexer.k_layernorm.weight"),
            moe=moe,
            embedding=embedding,
            lm_head=lm_head,
            rms_norm_eps=eps,
        )


__all__ = [
    "HyperconnectionModule",
    "MTPWeights",
    "load_hyperconnection_module",
    "load_mtp_weights",
]
