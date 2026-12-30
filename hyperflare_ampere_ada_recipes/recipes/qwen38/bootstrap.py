# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone TP=1 SM80/SM86/SM89 Qwen3.8-Flash-Next graph preparation and export bootstrap."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from ignition.components.capacity import (
    batch_capacities,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.readiness import ReadinessTimings
from ignition.components.sampling import AdmissionBuffers
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.contract import history_region
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation.graphs import capture_capabilities
from ignition.preparation.host_memory import release_unused, tuning_growth_bytes_override
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_ampere_ada_recipes.components.capabilities import require_ampere_or_ada
from hyperflare_ampere_ada_recipes.components.exl3 import (
    exl3_disposable_tensors,
    release_exl3_session_state,
)
from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
    exl3_dynamic_lru_disposable_tensors,
    release_exl3_dynamic_lru_session_state,
)
from hyperflare_ampere_ada_recipes.components.hyperconnection import (
    hyperconnection_disposable_tensors,
    release_hyperconnection_session_state,
)
from hyperflare_ampere_ada_recipes.components.qsa_sm8x import QSASelectorScratch
from hyperflare_ampere_ada_recipes.components.recurrent import register_benchmark_state

from .attention import QSAState, RotaryTables
from .checkpoint import CheckpointManifest, frontend_asset_path, inspect_qwen38_checkpoint
from .checkpoint_schema import FRONTEND_SHA256
from .contract import prepare as prepare_contract
from .decoder import DecoderScratch, ModelWeights, PreparedDecoder
from .decoder_state import DecoderInputs, PreparedDecoderState, PreparedResume
from .export import disposable_ranges
from .geometry import QWEN38_GEOMETRY, QwenGeometry
from .maintenance import PreparedMaintenance
from .mtp_weights import MTPWeights, load_mtp_weights
from .ple import PLETable
from .recipe import Qwen38Parameters, RECIPE, max_lru_tokens
from .sampling import DeviceRequestState
from .speculative_model import SpeculativePreparation
from .state import HybridStateLayout, HybridStatePool, StateTransferMetadata

_LOW_VRAM_THRESHOLD_BYTES = 36 << 30


class _SessionCleanup:
    def __init__(self, session: RecordedPreparationSession) -> None:
        self._session = session

    def close(self) -> None:
        release_exl3_session_state(self._session)
        release_exl3_dynamic_lru_session_state(self._session)
        release_hyperconnection_session_state(self._session)
        self._session.close()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation configuration for TP=1 SM80/SM86/SM89 Qwen3.8-Flash-Next EXL3 graphs."""

    parameters: Qwen38Parameters = field(default_factory=lambda: RECIPE.parameters)
    devices: tuple[int, ...] = (0,)
    int8_kv: bool = False
    exl3_host_cold_experts: int = 0
    exl3_dynamic_lru_capacity: int = 0
    exl3_expert_stats: str | None = None
    pages: int | None = None
    geometry: QwenGeometry = QWEN38_GEOMETRY

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None and int(self.parameters.speculation.draft_tokens) > 0

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.mtp:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def completion_token_capacity(self) -> int:
        if not self.mtp:
            return 1
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)

    @property
    def preparation_pages(self) -> int:
        if self.pages is not None:
            return int(self.pages)
        slots = request_capacity(self.max_active)
        return (self.prefill_chunk_size + 63) // 64 + 2 * slots

    def __post_init__(self) -> None:
        if len(self.devices) != 1 or self.devices[0] < 0:
            raise ValueError("Qwen3.8 Ampere/Ada preparation requires a single local GPU (TP=1)")
        request_capacity(self.max_active)
        if not 64 <= self.context <= self.geometry.max_position_embeddings or self.context % 64:
            raise ValueError("context must be 64-aligned within max_position_embeddings")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill_chunk_size must be 64-aligned and <= context")


def _qwen4_template_asset(source: bytes) -> dict[str, str]:
    """Convert Qwen3.8/Qwen4 chat templates for MiniJinja by dropping generation tags and marking turns."""
    for opening, closing in (
        (b"{%- generation -%}", b"{%- endgeneration -%}"),
        (b"{%- generation %}", b"{%- endgeneration %}"),
    ):
        if opening in source or closing in source:
            if source.count(opening) != 1 or source.count(closing) != 1:
                raise ValueError("Qwen chat template must contain balanced generation span tags")
            source = source.replace(opening, b"").replace(closing, b"")
    system_end = b"{{- '<|im_end|>\\n' -}}"
    ns_anchor = b"{%- set ns = namespace("
    if system_end in source:
        first_pos = source.index(system_end) + len(system_end)
    elif ns_anchor in source:
        first_pos = source.index(ns_anchor)
    else:
        raise ValueError("Qwen chat template missing system header end marker")
    source = source[:first_pos] + b"{%- mark -%}" + source[first_pos:]
    loop_anchor = next(
        (tok for tok in (b"{%- for message in messages -%}", b"{%- for message in messages %}") if tok in source),
        None,
    )
    if loop_anchor is None:
        raise ValueError("Qwen chat template missing message render loop")
    loop_start = source.index(loop_anchor)
    add_gen = next(
        (
            tok
            for tok in (b"{%- if add_generation_prompt -%}", b"{%- if add_generation_prompt %}")
            if tok in source[loop_start:]
        ),
        None,
    )
    if add_gen is None:
        raise ValueError("Qwen chat template missing add_generation_prompt block")
    add_gen_pos = source.index(add_gen, loop_start)
    endfor = next(
        (tok for tok in (b"{%- endfor -%}", b"{%- endfor %}") if tok in source[loop_start:add_gen_pos]),
        None,
    )
    if endfor is None:
        raise ValueError("Qwen chat template missing message loop endfor marker")
    endfor_pos = source.rindex(endfor, loop_start, add_gen_pos)
    source = source[:endfor_pos] + b"{%- mark -%}" + source[endfor_pos:]
    return {"text": source.decode("utf-8"), "sha256": hashlib.sha256(source).hexdigest()}


def _identity(manifest: CheckpointManifest, config: PreparationConfig) -> str:
    payload = {
        "recipe": "qwen3.8-flash.ampere-ada.tp1.v1",
        "config_sha256": manifest.metadata_sha256.get("config.json", ""),
        "int8_kv": bool(config.int8_kv),
        "exl3_host_cold_experts": int(config.exl3_host_cold_experts),
        "exl3_dynamic_lru_capacity": int(config.exl3_dynamic_lru_capacity),
        "mtp": bool(config.mtp),
        "prefill_chunk": int(config.prefill_chunk_size),
        "max_active": int(config.max_active),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@torch.no_grad()
@with_autotune_effort
def prepare_model(
    snapshot: str | Path,
    config: PreparationConfig | None = None,
    *,
    progress: Any = None,
    kernel_cache: Any = None,
    retain_graphs: bool = False,
    core_storage: Any = None,
) -> PreparedModel:
    """Prepare and capture TP=1 SM80/SM86/SM89 Qwen3.8-Flash-Next EXL3 serving graphs."""
    cfg = PreparationConfig() if config is None else config
    kernel_cache = cfg.kernel_cache if kernel_cache is None else kernel_cache
    retain_graphs = bool(retain_graphs or cfg.retain_graphs)
    snap = Path(snapshot).expanduser().resolve()
    device = torch.device("cuda", cfg.devices[0])
    torch.cuda.set_device(device)
    require_ampere_or_ada(
        torch.cuda.get_device_capability(device),
        context="Qwen3.8 Ampere/Ada preparation",
    )

    session: RecordedPreparationSession | None = None
    table: PLETable | None = None
    graphs: dict[str, Any] = {}
    try:
        with capture_capabilities(cfg.preparation_capabilities):
            with phase(progress, "Inspect checkpoint"):
                manifest = inspect_qwen38_checkpoint(snap)
            g = manifest.geometry
            raw_config = json.loads((manifest.snapshot / "config.json").read_text(encoding="utf-8"))
            text_cfg = raw_config.get("text_config", raw_config)
            has_mtp = bool(
                cfg.mtp
                and int(text_cfg.get("mtp_num_hidden_layers", 1)) > 0
                and any(k.startswith("mtp.") for k in manifest.tensors)
            )
            spec_tokens = 7 if has_mtp else 0
            host_alloc = None if core_storage is None else core_storage.host_allocate
            lru_tokens = max_lru_tokens(
                cfg.max_active,
                cfg.parameters.speculation if has_mtp else None,
            )

            with phase(progress, "Load weights"):
                weights = ModelWeights.load(
                    manifest,
                    device,
                    host_allocator=host_alloc,
                    exl3_host_cold_experts=cfg.exl3_host_cold_experts,
                    exl3_dynamic_lru_capacity=cfg.exl3_dynamic_lru_capacity,
                    exl3_expert_stats=cfg.exl3_expert_stats,
                    max_lru_tokens=lru_tokens,
                )
                mtp_weights: MTPWeights | None = (
                    load_mtp_weights(
                        manifest,
                        device=device,
                        embedding=weights.embed_tokens,
                        lm_head=weights.lm_head,
                        host_allocator=host_alloc,
                    )
                    if has_mtp
                    else None
                )
            release_unused()

            slots = request_capacity(cfg.max_active)
            prefill_sizes = prefill_capacities(cfg.prefill_chunk_size)
            max_packed = (
                max((packed for _, _, packed in cfg.speculative_round_shapes), default=0)
                if has_mtp
                else 0
            )
            max_sample_rows = max(slots, max_packed)
            max_tokens = max(cfg.prefill_chunk_size, max_sample_rows)
            table = PLETable.load(
                manifest,
                device,
                tokens=max_tokens,
                progress=progress,
                host_allocator=host_alloc,
            )
            ple_pad_id = table.eos_token_id

            with phase(progress, "Allocate model state"):
                layout = HybridStateLayout.build(
                    speculative_tokens=spec_tokens,
                    geometry=g,
                    kv_dtype=torch.bfloat16,
                    int8_kv=cfg.int8_kv,
                )
                snapshots = layout.snapshot_capacity(cfg.snapshot_budget_bytes)
                state_rows = snapshots + slots
                state_maximum = torch.cuda.mem_get_info(device)[1] // layout.row_bytes
                prep_state_rows = min(state_rows + 1, max(slots + 3, 2 * slots + 2))
                state = HybridStatePool.allocate(
                    state_rows + 1,
                    device,
                    speculative_tokens=spec_tokens,
                    storage=core_storage,
                    backed_slots=prep_state_rows if core_storage is not None else None,
                    maximum_rows=state_maximum,
                    geometry=g,
                    kv_dtype=torch.bfloat16,
                    int8_kv=cfg.int8_kv,
                    ple_pad_id=ple_pad_id,
                )
                requests = DeviceRequestState.allocate(
                    device,
                    vocab_size=g.vocab_size,
                    capacity=slots,
                    ple_pad_id=ple_pad_id,
                )
                inputs = DecoderInputs.allocate(
                    device,
                    context=cfg.context,
                    tokens=cfg.prefill_chunk_size,
                    capacity=slots,
                    vision=False,
                    ple_pad_id=ple_pad_id,
                )
                admission = AdmissionBuffers.allocate(device, capacity=slots, vocab_size=g.vocab_size)
                transfer = StateTransferMetadata.allocate(slots, device)
                completion = CompletionOutputs.allocate(
                    (2, slots, VECTOR_TOKENS_FIELD + cfg.completion_token_capacity),
                    device=device,
                )
                frame = torch.zeros(1, dtype=torch.int32, device=device)
                sequence = torch.zeros(1, dtype=torch.int64, device=device)
                table.sequence = sequence
                table.timings = ReadinessTimings.allocate(frame, 1)
                rotary = RotaryTables.allocate(raw_config, capacity=cfg.context, device=device)

                page_capacity = cfg.preparation_pages
                planned_pages = max(page_capacity, cfg.context // 64 * slots)
                cache_layers = (*g.qsa_layers, *(() if not has_mtp else (g.mtp_layer_idx,)))
                cache: dict[int, QSAState] = {
                    layer: QSAState.allocate(
                        pages=page_capacity,
                        slots=slots + 1,
                        device=device,
                        page_size=64,
                        draft_tokens=spec_tokens,
                        kv_heads=g.num_key_value_heads,
                        int8_kv=cfg.int8_kv and layer != g.mtp_layer_idx,
                    )
                    for layer in cache_layers
                }

            session = RecordedPreparationSession(
                device=device,
                checkpoint=_identity(manifest, cfg),
                workload_schema="qwen38.ampere-ada.tp1",
                numerical_policy="default",
                autotune_effort=cfg.autotune_effort,
                headroom_bytes=cfg.headroom_bytes,
                benchmark_storage=core_storage,
                compile_workers=cfg.compile_workers,
                tuning_replica=cfg.tuning_replica,
                lock_gpu_clocks=cfg.lock_gpu_clocks,
            )
            if state.gdn:
                register_benchmark_state(
                    session,
                    next(iter(state.gdn.values())).recurrent,
                    storage=state.backing,
                    restore=state.reset_for_preparation,
                    backed_slots=state.backed_slots,
                )
            workspaces = ScratchArena(device)
            scratch = DecoderScratch.allocate(
                max_tokens,
                max_sample_rows,
                device,
                geometry=g,
                int8_kv=cfg.int8_kv,
            )
            selector_scratch = QSASelectorScratch.allocate(
                max_tokens,
                max_groups=cfg.context // 4,
                device=device,
            )

            speculation: SpeculativePreparation | None = None
            if has_mtp and mtp_weights is not None:
                speculation = SpeculativePreparation(
                    weights=weights,
                    mtp_weights=mtp_weights,
                    pool=state,
                    requests=requests,
                    inputs=inputs,
                    scratch=scratch,
                    workspaces=workspaces,
                    rotary=rotary,
                    cache=cache,
                    table=table,
                    session=session,
                    completion=completion,
                    frame=frame,
                    sequence=sequence,
                    context=cfg.context,
                    prefill_capacity=max_tokens,
                    max_cache_pages=planned_pages,
                    verification_width=max(cfg.speculative_widths, default=6),
                    max_packed_tokens=max_packed,
                    selector_scratch=selector_scratch,
                )

            functions: dict[str, Any] = {}
            signatures: dict[str, GraphSignature] = {}
            decoders: list[PreparedDecoder] = []
            owners: list[Any] = []

            def add_graph(
                name: str,
                fn: Any,
                kind: str,
                batch: int,
                tokens: int,
                input_fields: tuple[str, ...],
                *,
                speculation_enabled: bool | None = None,
                packed_token_capacity: int = 0,
            ) -> None:
                functions[name] = fn
                signatures[name] = GraphSignature(
                    kind,
                    batch,
                    tokens,
                    tuple(input_fields),
                    speculation_enabled=speculation_enabled,
                    packed_token_capacity=packed_token_capacity,
                )

            forward_fields = tuple(inputs.buffers().keys()) + (
                ("draft_page_tables",) if has_mtp else ()
            )
            plain_forward_fields = tuple(inputs.buffers().keys())
            state_fields = tuple(
                f"state_{fname}" for fname in transfer.__dataclass_fields__ if fname != "errors"
            )
            admission_fields = tuple(admission.__dataclass_fields__)

            graph_modes = serving_modes(has_mtp, bool(cfg.mtp_only) if has_mtp else False)
            prev_accepted = None if speculation is None else speculation.previous_accepted
            with phase(progress, "Construct graph catalog"):
                for enabled in graph_modes:
                    suffix = "-no-mtp" if has_mtp and not enabled else ""
                    mode_fields = forward_fields if enabled else plain_forward_fields
                    for chunk in prefill_sizes:
                        for graph_kind, sample in (("prefill", False), ("terminal_prefill", True)):
                            gname = f"{graph_kind}{chunk}{suffix}"
                            p_state = PreparedDecoderState(
                                inputs,
                                requests,
                                state,
                                tokens=chunk,
                                rows=1,
                                mode="prefill",
                                maintain_draft_state=enabled and has_mtp,
                                previous_accepted=prev_accepted,
                                ple_pad_id=ple_pad_id,
                            )
                            dec = PreparedDecoder(
                                weights,
                                scratch.rows(chunk, 1),
                                p_state,
                                cache,
                                rotary,
                                table,
                                workspaces,
                                completion,
                                frame,
                                sequence,
                                session=session,
                                name=gname,
                                max_cache_pages=planned_pages,
                                sample=sample,
                                selector_scratch=selector_scratch,
                            )
                            decoders.append(dec)
                            op = (
                                speculation.prefill(dec, gname)
                                if (enabled and speculation is not None)
                                else dec
                            )
                            add_graph(
                                gname,
                                op,
                                graph_kind,
                                1,
                                chunk,
                                mode_fields,
                                speculation_enabled=enabled,
                            )

                    if not enabled:
                        for b in batch_capacities(cfg.max_active):
                            d_state = PreparedDecoderState(
                                inputs,
                                requests,
                                state,
                                tokens=b,
                                rows=b,
                                mode="decode",
                                maintain_draft_state=False,
                                previous_accepted=prev_accepted,
                                ple_pad_id=ple_pad_id,
                            )
                            d_dec = PreparedDecoder(
                                weights,
                                scratch.rows(b, b),
                                d_state,
                                cache,
                                rotary,
                                table,
                                workspaces,
                                completion,
                                frame,
                                sequence,
                                session=session,
                                name=f"decode{b}",
                                max_cache_pages=planned_pages,
                                sample=True,
                                selector_scratch=selector_scratch,
                            )
                            decoders.append(d_dec)
                            add_graph(
                                f"decode{b}",
                                d_dec,
                                "decode",
                                b,
                                1,
                                plain_forward_fields,
                                speculation_enabled=False,
                            )

                    qsa_list = tuple(cache[idx] for idx in g.qsa_layers)
                    for b in batch_capacities(cfg.max_active):
                        rname = f"resume{b}{suffix}"
                        res = PreparedResume(
                            inputs,
                            requests,
                            state,
                            scratch.sample_hidden[:b],
                            scratch.logits[:b],
                            weights.lm_head,
                            completion,
                            frame,
                            sequence,
                            session=session,
                            name=rname,
                            workspace=workspaces,
                        )
                        owners.append(res)
                        add_graph(
                            rname,
                            res,
                            "resume",
                            b,
                            1,
                            mode_fields,
                            speculation_enabled=enabled,
                        )

                        for mode in ("init", "restore", "snapshot"):
                            mname = f"{mode}{b}{suffix}"
                            maint = PreparedMaintenance(
                                mode,
                                requests,
                                state,
                                transfer,
                                completion,
                                frame,
                                sequence,
                                admission_buffers=None if mode == "snapshot" else admission,
                                forward_inputs=inputs,
                                qsa_states=qsa_list,
                                capacity=b,
                                speculation=speculation if enabled else None,
                                previous_accepted=prev_accepted,
                            )
                            maint.prepare()
                            owners.append(maint)
                            m_fields = state_fields + (
                                mode_fields
                                if mode == "snapshot"
                                else ("request_state_rows", *admission_fields)
                            )
                            if mode == "restore":
                                m_fields += (
                                    "page_tables",
                                    *(("draft_page_tables",) if enabled else ()),
                                )
                            add_graph(
                                mname,
                                maint,
                                mode,
                                b,
                                1,
                                m_fields,
                                speculation_enabled=enabled,
                            )

                if speculation is not None and True in graph_modes:
                    for b, w, packed in cfg.speculative_round_shapes:
                        name = f"speculative{b}x{w}p{packed}" if w > 1 else f"speculative{b}x{w}"
                        rnd = speculation.round(b, w, name, target_token_capacity=packed)
                        rnd.prepare()
                        add_graph(
                            name,
                            rnd,
                            "speculative",
                            b,
                            w,
                            forward_fields,
                            speculation_enabled=True,
                            packed_token_capacity=packed,
                        )

            session.register_scratch(workspaces)
            low_vram = int(torch.cuda.get_device_properties(device).total_memory) <= _LOW_VRAM_THRESHOLD_BYTES
            if low_vram:
                gc.collect()
                torch.cuda.empty_cache()
            growth_scope = tuning_growth_bytes_override(256 << 20) if low_vram else nullcontext()
            with phase(progress, "Prepare and tune kernels") as stage, growth_scope:
                tuning = session.tune(show_progress=progress is not None, console=stage.console)
            workspaces.release_preparation()

            stream = torch.cuda.Stream(device=device)
            graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
            final_cache: dict[int, QSAState] | None = None

            def materialize_cache() -> None:
                nonlocal final_cache
                with phase(progress, "Allocate preparation KV cache"):
                    if core_storage is not None:
                        final_cache = {
                            idx: val.resize_pages_for_preparation(
                                planned_pages,
                                storage=core_storage,
                                prefix=f"kv-{idx}-",
                                backed_pages=page_capacity,
                            )
                            for idx, val in cache.items()
                        }
                    else:
                        final_cache = {
                            idx: val.resize_pages_for_preparation(page_capacity)
                            for idx, val in cache.items()
                        }
                    for dec in decoders:
                        dec.rebind_pages_for_preparation(final_cache)
                    if speculation is not None:
                        speculation.rebind_pages_for_preparation(final_cache)
                    for own in owners:
                        if isinstance(own, PreparedMaintenance):
                            own.rebind_pages_for_preparation(final_cache)
                    state.memory_capacity[1] = page_capacity

            captured, compiled = capture_forwards(
                functions,
                signatures,
                session=session,
                device=device,
                stream=stream,
                pool=graph_pool,
                compile_decoder=False,
                materialize=materialize_cache,
                progress=progress,
                label="Prepare serving graphs",
                cache_root=kernel_cache,
                retain_graphs=retain_graphs,
                warmup_storage=core_storage,
            )
            graphs.update(captured)
            session.freeze()
            state.reset_for_preparation()

            dynamic_lru_weights = weights.dynamic_lru_expert_weights()
            for lru_w in dynamic_lru_weights:
                lru_w.reset_empty()

            buffers: dict[str, torch.Tensor] = {
                **inputs.buffers(),
                **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                **{f"state_{name}": getattr(transfer, name) for name in transfer.__dataclass_fields__},
                **completion.buffers(),
                **table.buffers(),
                "frame_index": frame,
                "submission_sequence": sequence,
                "sampling_grammar_mask": requests.grammar_mask,
                "state_pool": state.backing,
                "memory_capacity": state.memory_capacity,
                "request_pending_token": requests.pending_token,
            }
            if speculation is not None:
                buffers.update(speculation.buffers())

            active_cache = final_cache if final_cache is not None else cache
            cache_regions = [
                history_region(
                    buffers,
                    f"cache.{layer}.{fname}",
                    getattr(val, fname),
                    contract_proto.PAGED_KEY_VALUE,
                    tokens_per_record=4 if fname == "compressed_k_cache" else 1,
                )
                for layer, val in active_cache.items()
                for fname in ("main_k_cache", "main_v_cache", "compressed_k_cache")
            ]

            tokenizer_path = frontend_asset_path(manifest.snapshot, "tokenizer.json")
            template_bytes = frontend_asset_path(manifest.snapshot, "chat_template.jinja").read_bytes()
            if (
                g.strict_frontend_hashes
                and manifest.metadata_sha256.get("chat_template.jinja")
                == FRONTEND_SHA256["chat_template.jinja"]
            ):
                chat_template_asset = annotated_template_asset(
                    template_bytes, Path(__file__).with_name("assets") / "chat_template.patch.json"
                )
            else:
                chat_template_asset = _qwen4_template_asset(template_bytes)
            server_config = {
                "model_id": snap.name,
                "identity": _identity(manifest, cfg),
                "max_sequence_tokens": cfg.context,
                "prefill_chunk_size": cfg.prefill_chunk_size,
                "pages": page_capacity,
                "state_rows": state_rows,
                "snapshots": snapshots,
                "page_tokens": 64,
                "frontend": prepare_frontend(manifest.snapshot, eos_token_ids=[248046, 248044]),
                "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
                "model_contract": prepare_contract(
                    signatures,
                    buffers,
                    state,
                    image_slots=0,
                    page_tokens=64,
                    draft_lag=1 if has_mtp else None,
                    embedding_tables=(0,),
                    regions=cache_regions,
                ),
                "assets": {
                    "tokenizer": {
                        "path": str(tokenizer_path.resolve()),
                        "sha256": manifest.metadata_sha256["tokenizer.json"],
                    },
                    "chat_template": chat_template_asset,
                },
            }
            if speculation is not None:
                captured_widths = tuple(sorted({w for _, w, _ in cfg.speculative_round_shapes}))
                server_config.update(
                    speculative_widths=captured_widths,
                    speculative_token_capacity=speculative_token_capacity(
                        cfg.max_active,
                        max(captured_widths),
                        cfg.speculative_token_capacity,
                    ),
                    speculative_fixed_width=cfg.speculative_fixed_width,
                )

            free_b, total_b = torch.cuda.mem_get_info(device)
            memory_report = {
                "weights_bytes": weights.device_bytes,
                "mapped_host_bytes": weights.mapped_host_bytes,
                "hybrid_state_bytes": state.backing.nbytes,
                "pages": page_capacity,
                "free_device_bytes": free_b,
                "total_device_bytes": total_b,
                "graphs": len(graphs),
                "tuning": tuning,
                "int8_kv": cfg.int8_kv,
                "exl3_host_cold_experts": cfg.exl3_host_cold_experts,
                "exl3_dynamic_lru_capacity": cfg.exl3_dynamic_lru_capacity,
            }

            spec_disposable: list[Any] = []
            if speculation is not None:
                spec_disposable.extend(
                    (
                        speculation.verification_residual,
                        speculation.mtp_scratch,
                        speculation.draft_probabilities,
                        speculation.raw_backup,
                        speculation.gdn_records,
                    )
                )
            disposable = (
                workspaces.tensor,
                scratch,
                selector_scratch,
                *spec_disposable,
                *exl3_disposable_tensors(session),
                *exl3_dynamic_lru_disposable_tensors(session),
                *hyperconnection_disposable_tensors(session),
                *(t for lru_w in dynamic_lru_weights for t in lru_w.disposable_vram_tensors()),
            )
            zero_ranges = (
                *disposable_ranges(cache=active_cache),
                *storage_ranges(disposable),
                *completion.zero_ranges(),
                *storage_ranges(table.buffers()),
            )
            mtp_declared = (
                replace(mtp_weights, embedding=None, lm_head=None)
                if mtp_weights is not None
                else None
            )
            rebuild_weights = declare_weights(
                {"weights": weights, "mtp": mtp_declared},
                components={
                    "embed_tokens": "embedding",
                    "lm_head": "head",
                    "final_hc": "hyper-connection",
                    "ple": "ple",
                    "mtp": "mtp",
                },
                layers=("layers",),
            )
            return PreparedModel(
                rebuild_weights=rebuild_weights,
                device=device.index,
                max_active=cfg.max_active,
                graphs=graphs,
                buffers=buffers,
                signatures=signatures,
                export_zero_ranges=zero_ranges,
                export_events=table.events(),
                core_data=table,
                resources=(
                    weights,
                    mtp_weights,
                    table,
                    session,
                    state,
                    requests,
                    inputs,
                    workspaces,
                    selector_scratch,
                    rotary,
                    cache,
                    final_cache,
                    admission,
                    transfer,
                    functions,
                    compiled,
                    decoders,
                    owners,
                    stream,
                    graph_pool,
                    speculation,
                ),
                server_config=server_config,
                memory_report=memory_report,
                session=session,
                close_resources=(table, _SessionCleanup(session)),
            )
    except BaseException:
        torch.cuda.synchronize(device)
        if graphs:
            reset_captured_graphs(graphs.values())
        if session is not None:
            release_exl3_session_state(session)
            release_exl3_dynamic_lru_session_state(session)
            release_hyperconnection_session_state(session)
            session.close()
        if table is not None:
            table.close()
        raise


__all__ = [
    "PreparationConfig",
    "prepare_model",
]
