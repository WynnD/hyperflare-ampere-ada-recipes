# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline recipe declaration, EXL3 byte estimation, and parameters for Qwen3.8 Flash Next on SM80/SM86/SM89."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import file_digest
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.components.capacity import batch_capacities, parallel_speculative_shapes
from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    explicit_flags_from_args,
    param,
)
from ignition.planning import ENGINE_CAPABILITIES
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_ampere_ada_recipes.components.capabilities import AMPERE_ADA_CAPABILITIES

from .exl3 import estimate_qwen38_exl3_bytes, is_exl3_quantization, validate_qwen38_exl3_config
from .geometry import QWEN38_GEOMETRY, QwenGeometry, geometry_for_config

# Target Qwen3.8-Flash-Next (48 layers: 36 GDN + 12 QSA, H=2560, 512 experts, top_k=10, MTP-1).
_PAGE_TOKENS = 64
_TARGET_QSA_LAYERS = 12
_MTP_QSA_LAYERS = 1
_KV_HEADS = 2
_HEAD_DIM = 256
_INDEXER_KV_HEADS = 1
_INDEXER_HEAD_DIM = 128

# Per-layer 64-token page bytes:
# - BF16 KV: 2 (K+V) * 64 * 2 * 256 * 2 B = 131,072 B + compressed selector keys (16 * 128 * 2 = 4,096 B)
# - INT8 KV: 2 (K+V) * 2 * 16,640 B = 66,560 B + compressed selector keys (16 * 128 * 2 = 4,096 B)
# MTP QSA layer remains BF16 even when target QSA layers use INT8 KV.
_BF16_PAGE_LAYER_BYTES = 135_168
_INT8_PAGE_LAYER_BYTES = 70_656

# Exact per-request continuation state row bytes from HybridStateLayout.build(speculative_tokens, int8_kv).
_PLAIN_BF16_STATE_ROW_BYTES = 117_291_776
_PLAIN_INT8_STATE_ROW_BYTES = 116_517_632
_SPECULATIVE_BF16_STATE_ROW_BYTES = 122_932_224
_SPECULATIVE_INT8_STATE_ROW_BYTES = 122_158_080

# Published community EXL3 MUL1 1.32bpw QAD checkpoint (BF16 embed_tokens mapped in pinned host RAM).
_EXL3_132_REPO = "WynnD/Qwen3.8-Flash-Next-exl3-1.32bpw-v2-EidoCal-QAD"
_EXL3_132_REVISION = "f0111c3286d1deca4ff52fd85c137f12bd10e26e"
_EXL3_132_SERVED_NAME = "Qwen3.8-Flash-Next-exl3-1.32bpw-v2-EidoCal-QAD"
_EXL3_132_STORED_BYTES = 52_892_316_324
_EXL3_132_DEVICE_BYTES = 24_819_181_568
_EXL3_132_MAPPED_HOST_BYTES = 1_271_398_400
_EXL3_132_DRAFT_BYTES = 662_826_496

# Published community EXL3 MUL1 2.00bpw OPD+QAD checkpoint (uniform 2.00bpw routed experts, 6.0bpw dense/head).
_EXL3_200_REPO = "WynnD/Qwen3.8-Flash-Next-exl3-2.00bpw-v3-OPD-QAD"
_EXL3_200_REVISION = "355a1fd31d75bc3ed3356256eefd2930baa10437"
_EXL3_200_SERVED_NAME = "Qwen3.8-Flash-Next-exl3-2.00bpw-v3-OPD-QAD"
_EXL3_200_STORED_BYTES = 63_603_253_924
_EXL3_200_DEVICE_BYTES = 35_530_119_168
_EXL3_200_MAPPED_HOST_BYTES = 1_271_398_400
_EXL3_200_DRAFT_BYTES = 662_826_496

# Approximate resident non-routed device weights (5.0 bpw dense backbone + lm_head + BF16 norms/routers/HC/shared experts).
_EXL3_NON_ROUTED_DEVICE_BYTES = 4_500_000_000

# Static scratch, workspace, and CUDA graph overhead for TP=1 SM8x EXL3 Qwen3.8-Flash-Next.
_EXL3_GRAPH_BASE_BYTES = 256 << 20
_EXL3_PREFILL_TOKEN_SCRATCH_BYTES = 524_288
_EXL3_DECODE_ROW_SCRATCH_BYTES = 8 << 20
_EXL3_SPEC_VERIFY_TOKEN_SCRATCH_BYTES = 8 << 20

_LOW_VRAM_HEADROOM_MAX_BYTES = 36 << 30
_LOW_VRAM_HEADROOM_BYTES = 384 << 20
_LOW_VRAM_DEFAULT_PREFILL_CHUNK = 512
_LARGE_VRAM_DEFAULT_PREFILL_CHUNK = 2048

_PREPARATION_CAPABILITIES = tuple(
    capability for capability in AMPERE_ADA_CAPABILITIES if capability in ENGINE_CAPABILITIES
)


def estimate_qwen38_exl3_graph_bytes(
    *,
    prefill_chunk: int,
    max_concurrency: int,
    draft_tokens: int,
    speculative_token_capacity: int = 64,
) -> int:
    """Estimate static scratch, workspace, and CUDA graph VRAM bytes for TP=1 Qwen3.8 EXL3."""
    total = (
        _EXL3_GRAPH_BASE_BYTES
        + prefill_chunk * _EXL3_PREFILL_TOKEN_SCRATCH_BYTES
        + max_concurrency * _EXL3_DECODE_ROW_SCRATCH_BYTES
    )
    if draft_tokens > 0:
        max_verify_tokens = min(max_concurrency * (draft_tokens + 1), speculative_token_capacity)
        total += max_verify_tokens * _EXL3_SPEC_VERIFY_TOKEN_SCRATCH_BYTES
    return total


def _rank_costs(
    *,
    prefill_chunk: int,
    max_concurrency: int,
    draft_tokens: int,
    int8_kv: bool,
    speculative_token_capacity: int = 64,
) -> RankCosts:
    speculating = draft_tokens > 0
    target_layer_bytes = _INT8_PAGE_LAYER_BYTES if int8_kv else _BF16_PAGE_LAYER_BYTES
    page_bytes = _TARGET_QSA_LAYERS * target_layer_bytes + (
        _MTP_QSA_LAYERS * _BF16_PAGE_LAYER_BYTES if speculating else 0
    )
    if speculating:
        state_row_bytes = (
            _SPECULATIVE_INT8_STATE_ROW_BYTES if int8_kv else _SPECULATIVE_BF16_STATE_ROW_BYTES
        )
    else:
        state_row_bytes = (
            _PLAIN_INT8_STATE_ROW_BYTES if int8_kv else _PLAIN_BF16_STATE_ROW_BYTES
        )
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=page_bytes,
        graph_bytes=estimate_qwen38_exl3_graph_bytes(
            prefill_chunk=prefill_chunk,
            max_concurrency=max_concurrency,
            draft_tokens=draft_tokens,
            speculative_token_capacity=speculative_token_capacity,
        ),
        vision_bytes=0,
        vision_slot_bytes=0,
    )


def max_lru_tokens(
    max_concurrency: int,
    speculation: SpeculationParameters | None,
) -> int:
    """Return the largest prepared decode or speculative graph token count <= 16."""
    candidates = [b for b in batch_capacities(int(max_concurrency)) if b <= 16]
    if speculation is not None and int(speculation.draft_tokens) > 0:
        token_cap = speculation.effective_token_capacity(int(max_concurrency))
        graph_budget = speculation.effective_graph_budget(int(max_concurrency))
        for _, _, packed in parallel_speculative_shapes(
            int(max_concurrency),
            speculation.widths,
            token_cap,
            graph_budget,
            fixed_width=speculation.fixed_width,
        ):
            if 0 < packed <= 16:
                candidates.append(int(packed))
    return max(candidates, default=1)


def _is_low_vram_discrete_gpus(gpus: tuple[Any, ...]) -> bool:
    return bool(gpus) and all(
        not bool(getattr(gpu, "integrated", False))
        and int(getattr(gpu, "total_bytes", 0)) <= _LOW_VRAM_HEADROOM_MAX_BYTES
        for gpu in gpus
    )


def _checkpoint_has_mtp(checkpoint: Checkpoint | None) -> bool:
    return checkpoint is None or checkpoint.draft_bytes > 0


@dataclass(frozen=True)
class Qwen38Parameters(RecipeParameters):
    """Preparation parameters for TP=1 Qwen3.8-Flash-Next EXL3 serving on SM80/SM86/SM89."""

    language_model_only: bool = param(
        True,
        flag="--language-model-only",
        group="capacity and compression",
        boolean_optional=True,
        manifest_key="language_model_only",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="export the language model only (Ampere/Ada EXL3 currently supports text-only export)",
        status_label=lambda v: "language model only" if v else "multimodal",
    )
    int8_kv: bool = param(
        False,
        flag="--int8-kv",
        group="capacity and compression",
        boolean_optional=True,
        manifest_key="int8_kv",
        scope=ParameterScope.DEPLOYMENT,
        default_label="disabled",
        help=(
            "store target QSA KV cache in symmetric per-token per-head INT8 + FP32 scale pages "
            "(~1.8x smaller than BF16 on SM80/SM86/SM89)"
        ),
        status_label=lambda v: "INT8 QSA KV" if v else None,
    )
    exl3_host_cold_experts: int = param(
        0,
        flag="--exl3-host-cold-experts",
        group="capacity and compression",
        manifest_key="exl3_host_cold_experts",
        scope=ParameterScope.DEPLOYMENT,
        help=(
            "number of coldest lowest-bitrate routed experts per layer to map into pinned host RAM "
            "via zero-copy PCIe (0 keeps all experts in VRAM)"
        ),
        status_label=lambda v: f"{v} host-cold experts/layer" if v > 0 else None,
    )
    exl3_dynamic_lru_capacity: int = param(
        0,
        flag="--exl3-dynamic-lru-capacity",
        group="capacity and compression",
        manifest_key="exl3_dynamic_lru_capacity",
        scope=ParameterScope.DEPLOYMENT,
        help=(
            "resident VRAM expert slots per MoE layer managed by GPU-native Dynamic-LRU cache "
            "over mapped host RAM (0 disables Dynamic-LRU; mutually exclusive with --exl3-host-cold-experts)"
        ),
        status_label=lambda v: f"Dynamic-LRU {v}/512 experts/layer" if v > 0 else None,
    )
    exl3_expert_stats: str | None = param(
        None,
        flag="--exl3-expert-stats",
        group="capacity and compression",
        scope=ParameterScope.DEPLOYMENT,
        help="path to a safetensors file with per-layer expert hit counts for cold-expert or Dynamic-LRU seeding",
    )

    def resolve(
        self,
        args: Any,
        configuration: Any,
        alias: str,
        context: ParameterContext,
    ) -> Qwen38Parameters:
        resolved = super().resolve(args, configuration, alias, context)
        explicit_flags = explicit_flags_from_args(args)

        if "--language-model-only" not in explicit_flags and not resolved.language_model_only:
            resolved = replace(resolved, language_model_only=True)

        if "--prefill-chunk-size" not in explicit_flags and context.gpus:
            target_chunk = (
                _LOW_VRAM_DEFAULT_PREFILL_CHUNK
                if _is_low_vram_discrete_gpus(context.gpus)
                else _LARGE_VRAM_DEFAULT_PREFILL_CHUNK
            )
            if resolved.prefill_chunk != target_chunk:
                resolved = replace(resolved, prefill_chunk=target_chunk)

        if not _checkpoint_has_mtp(context.checkpoint):
            if resolved.speculation is not None and resolved.speculation.draft_tokens > 0:
                if "--mtp-draft-tokens" in explicit_flags:
                    raise UsageError(
                        f"{alias}: checkpoint contains no MTP drafter weights; "
                        "pass --mtp-draft-tokens 0 or --no-mtp"
                    )
                resolved = replace(
                    resolved,
                    speculation=replace(resolved.speculation, draft_tokens=0, mtp_only=False),
                )
        return resolved

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not self.language_model_only:
            raise UsageError(
                "qwen3.8-flash on Ampere/Ada currently supports --language-model-only; "
                "multimodal vision export is not yet implemented"
            )
        if self.exl3_host_cold_experts < 0 or self.exl3_host_cold_experts >= 512:
            raise UsageError(
                f"--exl3-host-cold-experts must be in [0, 511], got {self.exl3_host_cold_experts}"
            )
        if self.exl3_dynamic_lru_capacity < 0 or self.exl3_dynamic_lru_capacity >= 512:
            raise UsageError(
                f"--exl3-dynamic-lru-capacity must be in [0, 511], got {self.exl3_dynamic_lru_capacity}"
            )
        if self.exl3_dynamic_lru_capacity > 0 and self.exl3_host_cold_experts > 0:
            raise UsageError(
                "--exl3-dynamic-lru-capacity and --exl3-host-cold-experts are mutually exclusive"
            )
        if context.world_size is not None and context.world_size != 1:
            raise UsageError(
                "qwen3.8-flash on Ampere/Ada currently supports TP=1 (1 GPU) only; "
                f"got --tensor-parallel {context.world_size}"
            )
        if (
            not _checkpoint_has_mtp(context.checkpoint)
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
        ):
            raise UsageError(
                f"{context.alias}: checkpoint contains no MTP drafter weights; "
                "pass --mtp-draft-tokens 0 or --no-mtp"
            )
        if self.exl3_dynamic_lru_capacity > 0:
            # Decode LRU runs only for graphs with tokens <= 16 (larger graphs default to staged prefill).
            draft_tokens = 0 if self.speculation is None else int(self.speculation.draft_tokens)
            lru_tokens = max_lru_tokens(int(self.max_concurrency), self.speculation)
            min_lru_cap = min(lru_tokens * QWEN38_GEOMETRY.num_experts_per_tok, QWEN38_GEOMETRY.num_experts)
            if self.exl3_dynamic_lru_capacity < min_lru_cap:
                raise UsageError(
                    f"--exl3-dynamic-lru-capacity ({self.exl3_dynamic_lru_capacity}) must be >= "
                    f"{min_lru_cap} for max_concurrency={self.max_concurrency}, draft_tokens={draft_tokens}"
                )
        if self.exl3_expert_stats is not None:
            if self.exl3_host_cold_experts <= 0 and self.exl3_dynamic_lru_capacity <= 0:
                raise UsageError(
                    "--exl3-expert-stats requires --exl3-host-cold-experts > 0 "
                    "or --exl3-dynamic-lru-capacity > 0"
                )
            stats_path = Path(self.exl3_expert_stats).expanduser()
            if not stats_path.is_file():
                raise UsageError(f"--exl3-expert-stats file not found: {stats_path}")
        if context.gpus:
            if len(context.gpus) != 1:
                raise UsageError("qwen3.8-flash on Ampere/Ada currently supports TP=1 (1 GPU) only")
            if not all(gpu.capability in AMPERE_ADA_CAPABILITIES for gpu in context.gpus):
                raise UsageError(
                    "qwen3.8-flash Ampere/Ada recipe requires SM80, SM86, or SM89 GPUs"
                )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        spec = self.speculation
        draft_tokens = 0 if spec is None else int(spec.draft_tokens)
        spec_cap = 0 if spec is None else spec.effective_token_capacity(int(self.max_concurrency))
        return _rank_costs(
            prefill_chunk=int(self.prefill_chunk),
            max_concurrency=int(self.max_concurrency),
            draft_tokens=draft_tokens,
            int8_kv=bool(self.int8_kv),
            speculative_token_capacity=spec_cap,
        )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if (
            self.speculation is not None
            and self.speculation.draft_tokens == 0
            and context.checkpoint is not None
            and context.checkpoint.draft_bytes > 0
        ):
            weights_bytes = max(1, weights_bytes - context.checkpoint.draft_bytes)
        g = QWEN38_GEOMETRY
        est_layers = max(1, g.num_hidden_layers - 2)
        if self.exl3_host_cold_experts > 0:
            cold_trellis_bytes = (
                est_layers
                * self.exl3_host_cold_experts
                * 3
                * (g.hidden_size * g.moe_intermediate_size // 8)
            )
            weights_bytes = max(1, weights_bytes - cold_trellis_bytes)
        elif 0 < self.exl3_dynamic_lru_capacity < g.num_experts:
            offloaded = g.num_experts - self.exl3_dynamic_lru_capacity
            cold_1bit_bytes = (
                est_layers
                * offloaded
                * 3
                * (g.hidden_size * g.moe_intermediate_size // 8)
            )
            draft_active = (
                context.checkpoint.draft_bytes
                if (
                    context.checkpoint is not None
                    and context.checkpoint.draft_bytes > 0
                    and (self.speculation is None or self.speculation.draft_tokens > 0)
                )
                else 0
            )
            routed_pool_est = max(0, weights_bytes - draft_active - _EXL3_NON_ROUTED_DEVICE_BYTES)
            proportional_bytes = int(routed_pool_est * (offloaded / g.num_experts))
            weights_bytes = max(1, weights_bytes - max(cold_1bit_bytes, proportional_bytes))
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext):
        entries = list(super().manifest_parameters(context))
        if (
            self.exl3_host_cold_experts > 0 or self.exl3_dynamic_lru_capacity > 0
        ) and self.exl3_expert_stats is not None:
            stats_path = Path(self.exl3_expert_stats).expanduser()
            try:
                with stats_path.open("rb") as handle:
                    digest = file_digest(handle, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --exl3-expert-stats file {stats_path}: {exc}") from exc
            entries.append(("qwen38.exl3_expert_stats_sha256", ParameterScope.TARGET_WEIGHT, digest))
        return entries

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if _is_low_vram_discrete_gpus(context.gpus):
            headroom_bytes = min(headroom_bytes, _LOW_VRAM_HEADROOM_BYTES)
        return super().adjust_headroom_bytes(headroom_bytes, context)


def _replacement_served_name(root: Path, replacement: Checkpoint) -> str:
    """Derive the API served model name for an unregistered EXL3 replacement checkpoint."""
    repo = replacement.repository.strip().rstrip("/\\")
    if repo:
        candidate = repo.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if candidate and candidate not in {".", ".."}:
            return candidate
    if root.name and root.name not in {".", ".."}:
        return root.name
    return replacement.served_model_name


def inspect_replacement(metadata: Any, replacement: Checkpoint) -> Checkpoint:
    """Inspect a local Qwen3.8-Flash-Next EXL3 MUL1 checkpoint directory without CUDA."""
    root = Path(metadata).expanduser().resolve()
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        raise UsageError(f"{root}: missing config.json")
    raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not is_exl3_quantization(raw_config.get("quantization_config")):
        raise UsageError(
            f"{root}: Ampere/Ada qwen3.8-flash recipe requires an EXL3 MUL1 checkpoint"
        )
    validate_qwen38_exl3_config(raw_config)
    geometry: QwenGeometry = geometry_for_config(raw_config)
    sizes = estimate_qwen38_exl3_bytes(root, raw_config=raw_config)
    text_cfg = raw_config.get("text_config", raw_config)
    has_mtp = sizes.draft_bytes > 0 and int(text_cfg.get("mtp_num_hidden_layers", 1)) > 0
    max_pos = geometry.max_position_embeddings
    ckpt_context = (
        min(262_144, (int(max_pos) // _PAGE_TOKENS) * _PAGE_TOKENS)
        if max_pos >= _PAGE_TOKENS
        else 262_144
    )
    ranks = MappingProxyType(
        {
            1: _rank_costs(
                prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
                max_concurrency=2,
                draft_tokens=5 if has_mtp else 0,
                int8_kv=False,
            )
        }
    )
    plain_ranks = MappingProxyType(
        {
            1: _rank_costs(
                prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
                max_concurrency=2,
                draft_tokens=0,
                int8_kv=False,
            )
        }
    )
    return replace(
        replacement,
        stored_bytes=sizes.total_stored_bytes,
        device_bytes=sizes.device_bytes,
        draft_bytes=sizes.draft_bytes,
        expansion_bytes=0,
        context=ckpt_context,
        ranks=ranks,
        plain_ranks=plain_ranks,
        mapped_host_bytes=sizes.mapped_host_bytes,
        served_model_name=_replacement_served_name(root, replacement),
    )


def prepare(
    snapshot: Path,
    plan: Any,
    *,
    compile_forwards: bool = True,
    kernel_cache: Any = None,
    progress: Any = None,
    retain_graphs: bool = False,
    core_storage: Any = None,
    ranks: Any = None,
) -> Any:
    """Lazy runtime preparation entrypoint for Qwen3.8-Flash-Next on SM80/SM86/SM89."""
    from .bootstrap import PreparationConfig, prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen3.8 on Ampere/Ada requires single-GPU TP=1 preparation")
    params: Qwen38Parameters = plan.parameters
    config = PreparationConfig(
        devices=(0,),
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        int8_kv=bool(params.int8_kv),
        exl3_host_cold_experts=int(params.exl3_host_cold_experts),
        exl3_dynamic_lru_capacity=int(params.exl3_dynamic_lru_capacity),
        exl3_expert_stats=params.exl3_expert_stats,
    )
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
        core_storage=core_storage,
    )


def usage(prepared: Any) -> tuple[RankUsage, ...]:
    """Report resident GPU and host memory usage after preparation."""
    report = prepared.memory_report
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in report.get("ranks", (report,))
    )


_DEFAULT_PARAMETERS = Qwen38Parameters(
    prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
    max_concurrency=2,
    max_concurrency_limit=16,
    language_model_only=True,
    speculation=SpeculationParameters(
        draft_tokens=5,
        max_draft_tokens=7,
        token_capacity=64,
    ),
)

_DEFAULT_RANKS = MappingProxyType(
    {
        1: _rank_costs(
            prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
            max_concurrency=2,
            draft_tokens=5,
            int8_kv=False,
        )
    }
)
_DEFAULT_PLAIN_RANKS = MappingProxyType(
    {
        1: _rank_costs(
            prefill_chunk=_LOW_VRAM_DEFAULT_PREFILL_CHUNK,
            max_concurrency=2,
            draft_tokens=0,
            int8_kv=False,
        )
    }
)

RECIPE = Recipe(
    name="qwen3.8-flash",
    served_model_name=_EXL3_132_SERVED_NAME,
    mapped_host_name="PLE table and host-mapped weights",
    prepare=prepare,
    usage=usage,
    preparation_capabilities=_PREPARATION_CAPABILITIES,
    inspect_replacement=inspect_replacement,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        ranges={"presence_penalty": SamplingRange(0.0, 2.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-flash-exl3",
            repository=_EXL3_132_REPO,
            revision=_EXL3_132_REVISION,
            architecture="Qwen4ExpForConditionalGeneration",
            stored_bytes=_EXL3_132_STORED_BYTES,
            device_bytes=_EXL3_132_DEVICE_BYTES,
            mapped_host_bytes=_EXL3_132_MAPPED_HOST_BYTES,
            draft_bytes=_EXL3_132_DRAFT_BYTES,
            ranks=_DEFAULT_RANKS,
            plain_ranks=_DEFAULT_PLAIN_RANKS,
            served_model_name=_EXL3_132_SERVED_NAME,
        ),
        Checkpoint(
            alias="qwen3.8-flash-exl3-2.00bpw",
            repository=_EXL3_200_REPO,
            revision=_EXL3_200_REVISION,
            architecture="Qwen4ExpForConditionalGeneration",
            stored_bytes=_EXL3_200_STORED_BYTES,
            device_bytes=_EXL3_200_DEVICE_BYTES,
            mapped_host_bytes=_EXL3_200_MAPPED_HOST_BYTES,
            draft_bytes=_EXL3_200_DRAFT_BYTES,
            ranks=_DEFAULT_RANKS,
            plain_ranks=_DEFAULT_PLAIN_RANKS,
            served_model_name=_EXL3_200_SERVED_NAME,
        ),
    ),
    context=262_144,
    page_tokens=_PAGE_TOKENS,
    verification_rows=0,
    ranks=_DEFAULT_RANKS,
    plain_ranks=_DEFAULT_PLAIN_RANKS,
    parameters=_DEFAULT_PARAMETERS,
)


__all__ = [
    "RECIPE",
    "Qwen38Parameters",
    "estimate_qwen38_exl3_graph_bytes",
    "inspect_replacement",
    "max_lru_tokens",
    "prepare",
    "usage",
]
