# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline recipe declaration, checkpoints, and memory costs for Muse Glimmer 1.5 30B on SM80/SM86/SM89."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters
from ignition.planning import ENGINE_CAPABILITIES
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_ampere_ada_recipes.components.capabilities import AMPERE_ADA_CAPABILITIES
from hyperflare_ampere_ada_recipes.parameters import KvCacheDtypeParameters
from .config import ModelConfig, PAGE_TOKENS

# Official Meta QAD INT4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-INT4, shards 1-3 = LM).
_INT4_TEXT_BYTES = 14_364_880_008
_INT4_STORED_BYTES = 16_020_236_592
# Delta from packed INT4 (gs=256 + FP16 scale/offset) to resident BF16 [202048, 6656] lookup table.
_INT4_EMBEDDING_EXPANSION = 202048 * 6656 * 2 - (202048 * (6656 // 2) + 2 * 202048 * (6656 // 256) * 2)

# Official Meta QAD NVFP4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-NVFP4, shards 1-4 = LM).
_NVFP4_TEXT_BYTES = 15_670_316_280
_NVFP4_STORED_BYTES = 17_401_429_896
_NVFP4_EMBEDDING_EXPANSION = 202048 * 6656 * (32 - 9) // 16 - 4

# BF16 default rank costs (13 global KV layers x 128 tokens x 2 KV heads x 128 dim x 2 planes x 2 B = 1,703,936 B;
# 39 circular SWA-2048 layers + 13 partial pages + last_hidden + consumed_tokens aligned to 1 MiB = 80 MiB).
_BF16_RANKS = MappingProxyType({
    1: RankCosts(80 << 20, 1_703_936, 2 << 30),
})
_BF16_TO_FP8_COSTS = {
    (80 << 20, 1_703_936): (40 << 20, 851_968),
}

# Advertise every SM80/SM86/SM89 capability supported by the active Ignition build.
_PREPARATION_CAPABILITIES = tuple(
    capability for capability in AMPERE_ADA_CAPABILITIES if capability in ENGINE_CAPABILITIES
)


def _glimmer_fp8_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Map declared BF16 rank costs to exact Ada SM89 FP8 KV costs."""
    mapped = _BF16_TO_FP8_COSTS.get((costs.state_row_bytes, costs.page_bytes))
    if mapped is not None:
        return mapped
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(
            f"--kv-cache-dtype fp8 requires positive BF16 rank costs for {context.alias}"
        )
    return costs.state_row_bytes // 2, costs.page_bytes // 2


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    """Preparation parameters for Muse Glimmer 1.5 30B language-model serving on Ampere/Ada."""

    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="bf16",
        supported_dtypes=("bf16", "fp8"),
        fp8_rank_costs_fn=_glimmer_fp8_rank_costs,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.world_size is not None and context.world_size > 1:
            raise UsageError(
                "Muse Glimmer on Ampere/Ada supports TP=1 only; "
                f"got --tensor-parallel {context.world_size}"
            )

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if (
            context.world_size == 1
            and context.gpus
            and min(gpu.total_bytes for gpu in context.gpus) <= (36 << 30)
        ):
            headroom_bytes = min(headroom_bytes, 384 << 20)
        return super().adjust_headroom_bytes(headroom_bytes, context)


def inspect_replacement(metadata, replacement: Checkpoint) -> Checkpoint | None:
    """Inspect a local or Hub replacement checkpoint directory for Muse Glimmer 1.5 30B."""
    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw.get("text_config"), dict):
        return None
    try:
        cfg = ModelConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if cfg.weights_format == "int4":
        return replace(
            replacement,
            stored_bytes=_INT4_STORED_BYTES,
            device_bytes=_INT4_TEXT_BYTES,
            draft_bytes=0,
            expansion_bytes=_INT4_EMBEDDING_EXPANSION,
            ranks=_BF16_RANKS,
            plain_ranks=_BF16_RANKS,
        )
    return replace(
        replacement,
        stored_bytes=_NVFP4_STORED_BYTES,
        device_bytes=_NVFP4_TEXT_BYTES,
        draft_bytes=0,
        expansion_bytes=_NVFP4_EMBEDDING_EXPANSION,
        ranks=_BF16_RANKS,
        plain_ranks=_BF16_RANKS,
    )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .bootstrap import PreparationConfig, prepare as prepare_single

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Muse Glimmer on Ampere/Ada requires single-GPU TP=1 preparation")
    config = PreparationConfig(
        devices=(0,),
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
    )
    return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="muse_glimmer",
    served_model_name="Muse-Glimmer-1.5-30B-INT4",
    # https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#recommended-sampling-settings
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64),
    prepare=prepare,
    usage=usage,
    preparation_capabilities=_PREPARATION_CAPABILITIES,
    inspect_replacement=inspect_replacement,
    checkpoints=(
        Checkpoint(
            alias="muse-glimmer-1.5-30b-int4",
            repository="meta-models/Muse-Glimmer-1.5-30B-INT4",
            revision="a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_INT4_STORED_BYTES,
            draft_bytes=0,
            device_bytes=_INT4_TEXT_BYTES,
            expansion_bytes=_INT4_EMBEDDING_EXPANSION,
            served_model_name="Muse-Glimmer-1.5-30B-INT4",
        ),
        Checkpoint(
            alias="muse-glimmer-1.5-30b-nvfp4",
            repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            revision="10be8b0abc62ea899ac715f7d9ad29517b203604",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=_NVFP4_STORED_BYTES,
            draft_bytes=0,
            device_bytes=_NVFP4_TEXT_BYTES,
            expansion_bytes=_NVFP4_EMBEDDING_EXPANSION,
            served_model_name="Muse-Glimmer-1.5-30B-NVFP4",
        ),
    ),
    context=262_144,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=2048,
    ),
    ranks=_BF16_RANKS,
    plain_ranks=_BF16_RANKS,
)
