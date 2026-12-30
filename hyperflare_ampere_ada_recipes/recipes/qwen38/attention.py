# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP=1 SM80/SM86/SM89 Qwen3.8 sparse attention (QSA) with paired K+V EXL3 GEMV."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from b12x.attention import qsa
from b12x.preparation import PreparationSession

from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.scratch import ScratchArena

from hyperflare_ampere_ada_recipes.components.head_norm_rope import head_norm_rope
from hyperflare_ampere_ada_recipes.components.int8_qsa import (
    INT8_QSA_HEAD_BYTES,
    PreparedInt8SparseAttention,
    int8_qsa_write,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    GroupedLinearWeights,
    prepare_paired_projection,
    prepare_projection,
)
from hyperflare_ampere_ada_recipes.components.qsa_output_gate import qsa_gate_mask
from hyperflare_ampere_ada_recipes.components.qsa_sm8x import (
    PreparedQSASelectorSM8x,
    QSASelectorScratch,
)
from hyperflare_ampere_ada_recipes.components.sparse_attention_sm8x import (
    PARTIAL_ROWS,
    PreparedBF16SparseAttentionSM8x,
    bf16_paged_kv_write,
)


@dataclass(frozen=True)
class RotaryTables:
    """Precomputed 3-axis interleaved MRoPE cos/sin tables for Qwen3.8 (head_dim=256, rotary=64)."""

    cos: torch.Tensor
    sin: torch.Tensor
    axes: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config: Any | None,
        capacity: int,
        device: torch.device,
    ) -> RotaryTables:
        if capacity <= 0:
            raise ValueError("rotary position capacity must be positive")
        if config is None:
            head_dim = 256
            rope: Mapping[str, Any] = {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": (11, 11, 10),
            }
        else:
            head_dim = int(getattr(config, "head_dim", 256))
            rope = getattr(config, "rope_parameters", None) or {
                "rope_type": "default",
                "rope_theta": int(getattr(config, "rope_theta", 10000000)),
                "partial_rotary_factor": float(getattr(config, "partial_rotary_factor", 0.25)),
                "mrope_section": tuple(getattr(config, "mrope_section", (11, 11, 10))),
            }
        if (
            head_dim != 256
            or float(rope["partial_rotary_factor"]) != 0.25
            or tuple(rope["mrope_section"]) != (11, 11, 10)
            or int(rope["rope_theta"]) != 10000000
        ):
            raise ValueError("Qwen rotary geometry differs from the checkpoint contract")

        kind = str(rope.get("rope_type", "default"))
        scale: float | None = None
        if kind == "default":
            inverse = (
                1.0 / (float(rope["rope_theta"]) ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
            ).to(device)
        elif kind == "yarn":
            from transformers import PretrainedConfig
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            canonical = PretrainedConfig(
                rope_parameters={k: v for k, v in rope.items() if not k.startswith("mrope_")},
                head_dim=head_dim,
                hidden_size=head_dim,
                num_attention_heads=1,
                max_position_embeddings=int(rope["original_max_position_embeddings"]),
            )
            inverse, scale = ROPE_INIT_FUNCTIONS["yarn"](canonical, device=device)
        else:
            raise ValueError(f"Qwen rotary tables do not implement rope_type {kind!r}")

        frequency = torch.arange(capacity, device=device, dtype=torch.float32)[:, None] * inverse
        axes = persistent_zeros((32,), dtype=torch.int64, device=device)
        axes[1:33:3] = 1
        axes[2:30:3] = 2
        cos = persistent_empty(frequency.shape, dtype=torch.float32, device=device)
        sin = persistent_empty(frequency.shape, dtype=torch.float32, device=device)
        torch.cos(frequency, out=cos)
        torch.sin(frequency, out=sin)
        if scale is not None:
            cos.mul_(float(scale))
            sin.mul_(float(scale))
        return cls(cos=cos, sin=sin, axes=axes)

    def gather(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather BF16 ``[tokens, 64]`` cos/sin pairs for 3-axis MRoPE positions."""
        rows = positions.clamp(0, self.cos.shape[0] - 1).index_select(1, self.axes)
        columns = torch.arange(32, device=positions.device)
        cos = self.cos[rows, columns]
        sin = self.sin[rows, columns]
        return torch.cat((cos, cos), -1).bfloat16(), torch.cat((sin, sin), -1).bfloat16()


@dataclass(frozen=True)
class QSAState:
    """Paged KV and compressed-key selector state for one Qwen3.8 QSA layer."""

    main_k_cache: torch.Tensor
    main_v_cache: torch.Tensor
    compressed_k_cache: torch.Tensor
    raw_k_ring: torch.Tensor
    raw_logical_positions: torch.Tensor
    raw_rope_positions: torch.Tensor
    raw_interval_start_positions: torch.Tensor
    int8_kv: bool = False

    @classmethod
    def allocate(
        cls,
        *,
        pages: int,
        slots: int,
        device: torch.device,
        page_size: int = 64,
        draft_tokens: int = 0,
        kv_heads: int = 2,
        int8_kv: bool = False,
        kv_dtype: torch.dtype | None = None,
    ) -> QSAState:
        if pages <= 0 or slots <= 0:
            raise ValueError("QSA page and state capacities must be positive")
        if kv_dtype is None:
            kv_dtype = torch.bfloat16
        geometry = qsa.cache_requirements(
            main_page_size=page_size,
            position_axes=3,
            kv_heads=kv_heads,
            max_speculative_tokens=draft_tokens,
            kv_dtype=torch.bfloat16 if int8_kv else kv_dtype,
        )

        def zeros(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(shape, device=device, dtype=dtype)

        def invalid(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.full(shape, -1, device=device, dtype=torch.int64)

        if int8_kv:
            if page_size != 64:
                raise ValueError(f"INT8 QSA requires 64-token pages, got {page_size}")
            return cls(
                main_k_cache=zeros((pages, kv_heads, INT8_QSA_HEAD_BYTES), torch.uint8),
                main_v_cache=zeros((pages, kv_heads, INT8_QSA_HEAD_BYTES), torch.uint8),
                compressed_k_cache=zeros((pages, *geometry.compressed_page_shape)),
                raw_k_ring=zeros((slots, *geometry.raw_k_ring_shape)),
                raw_logical_positions=invalid((slots, *geometry.raw_logical_positions_shape)),
                raw_rope_positions=invalid((slots, *geometry.raw_rope_positions_shape)),
                raw_interval_start_positions=invalid((slots,)),
                int8_kv=True,
            )
        return cls(
            main_k_cache=zeros((pages, *geometry.main_k_page_shape), geometry.kv_dtype),
            main_v_cache=zeros((pages, *geometry.main_v_page_shape), geometry.kv_dtype),
            compressed_k_cache=zeros((pages, *geometry.compressed_page_shape)),
            raw_k_ring=zeros((slots, *geometry.raw_k_ring_shape)),
            raw_logical_positions=invalid((slots, *geometry.raw_logical_positions_shape)),
            raw_rope_positions=invalid((slots, *geometry.raw_rope_positions_shape)),
            raw_interval_start_positions=invalid((slots,)),
            int8_kv=False,
        )

    def resize_pages_for_preparation(
        self,
        pages: int,
        *,
        metadata_mode: Any = None,
        storage: Any = None,
        prefix: str = "",
        backed_pages: int | None = None,
    ) -> QSAState:
        """Allocate final page pools while retaining fixed raw selector slots."""
        if type(pages) is not int or pages <= 0:
            raise ValueError("QSA page capacity must be positive")

        def pages_like(value: torch.Tensor, name: str, **options: Any) -> torch.Tensor:
            if metadata_mode is not None:
                from ignition.preparation.deferred import deferred_tensor

                return deferred_tensor(
                    (pages, *value.shape[1:]),
                    dtype=value.dtype,
                    device=value.device,
                    mode=metadata_mode,
                )
            if storage is not None:
                return storage.device_allocate(
                    prefix + name,
                    (pages, *value.shape[1:]),
                    value.dtype,
                    group="KV_PAGES",
                    maximum=pages,
                    units=backed_pages,
                    **options,
                )
            return torch.zeros((pages, *value.shape[1:]), dtype=value.dtype, device=value.device)

        return type(self)(
            main_k_cache=pages_like(self.main_k_cache, "key"),
            main_v_cache=pages_like(self.main_v_cache, "value"),
            compressed_k_cache=pages_like(self.compressed_k_cache, "selector", pin_in_device=True),
            raw_k_ring=self.raw_k_ring,
            raw_logical_positions=self.raw_logical_positions,
            raw_rope_positions=self.raw_rope_positions,
            raw_interval_start_positions=self.raw_interval_start_positions,
            int8_kv=self.int8_kv,
        )


@dataclass(frozen=True)
class QSAMetadata:
    """Per-step request, page-table, MRoPE, and slot-mapping metadata for QSA."""

    main_block_table: torch.Tensor
    compressed_block_table: torch.Tensor
    raw_state_slot_ids: torch.Tensor
    request_ids: torch.Tensor
    query_positions: torch.Tensor
    rope_positions: torch.Tensor
    sequence_lengths: torch.Tensor
    query_start_loc: torch.Tensor
    num_accepted_tokens: torch.Tensor
    is_prefilling: torch.Tensor
    slot_mapping: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        tokens: int,
        batch: int,
        context: int,
        device: torch.device,
        page_size: int = 64,
    ) -> QSAMetadata:
        if tokens < batch or min(batch, context) <= 0 or context % page_size:
            raise ValueError("QSA requires positive, page-aligned capacity and tokens >= batch")

        def full(shape: tuple[int, ...], value: int = -1, dtype: torch.dtype = torch.int64) -> torch.Tensor:
            return torch.full(shape, value, dtype=dtype, device=device)

        return cls(
            main_block_table=full((batch, context // page_size), dtype=torch.int32),
            compressed_block_table=full((batch, context // page_size), dtype=torch.int32),
            raw_state_slot_ids=full((batch,)),
            request_ids=full((tokens,)),
            query_positions=full((tokens,)),
            rope_positions=full((tokens, 3)),
            sequence_lengths=full((batch,), 0, torch.int32),
            query_start_loc=full((batch + 1,), 0, torch.int32),
            num_accepted_tokens=full((batch,), 0, torch.int32),
            is_prefilling=full((batch,), False, torch.bool),
            slot_mapping=full((tokens,)),
        )


@dataclass(frozen=True)
class QSAScratch:
    """Caller-owned scratch with separate contiguous ``projected_q``, ``projected_k``, ``projected_v``."""

    projected_q: torch.Tensor
    projected_k: torch.Tensor
    projected_v: torch.Tensor
    projected_index: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    attended: torch.Tensor
    selected_positions: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    partial: torch.Tensor
    partial_lse: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        output: torch.Tensor | None = None,
        q_heads: int = 24,
        kv_heads: int = 2,
        hidden_size: int = 2560,
        int8_kv: bool = False,
    ) -> QSAScratch:
        del int8_kv
        if tokens <= 0:
            raise ValueError("QSA token capacity must be positive")

        def zeros(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(shape, device=device, dtype=dtype)

        q_width = q_heads * 512
        kv_width = kv_heads * 256
        return cls(
            projected_q=zeros(tokens, q_width),
            projected_k=zeros(tokens, kv_width),
            projected_v=zeros(tokens, kv_width),
            projected_index=zeros(tokens, 640),
            query=zeros(tokens, q_heads, 256),
            key=zeros(tokens, kv_heads, 256),
            attended=zeros(tokens, q_heads, 256),
            selected_positions=zeros(tokens, 2051, dtype=torch.int32).fill_(-1),
            gated=zeros(tokens, q_heads * 256),
            output=zeros(tokens, hidden_size) if output is None else output,
            partial=zeros(PARTIAL_ROWS, q_heads, 256, dtype=torch.float32),
            partial_lse=zeros(PARTIAL_ROWS, q_heads, dtype=torch.float32),
        )

    def rows(self, tokens: int) -> QSAScratch:
        whole = ("partial", "partial_lse")
        return QSAScratch(
            *(
                getattr(self, field)[: None if field in whole else tokens]
                for field in self.__dataclass_fields__
            )
        )


def _extract_qkv_weights(weights: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """Extract ``(q_weight, k_weight, v_weight)`` from separate keys or a 3-part GroupedLinearWeights."""
    if "q_proj" in weights and "k_proj" in weights and "v_proj" in weights:
        return weights["q_proj"], weights["k_proj"], weights["v_proj"]
    qkv = weights.get("qkv_proj")
    if isinstance(qkv, GroupedLinearWeights) and len(qkv.parts) == 3:
        return qkv.parts[0], qkv.parts[1], qkv.parts[2]
    raise KeyError(
        "PreparedAttention requires either ('q_proj', 'k_proj', 'v_proj') or a 3-part "
        "GroupedLinearWeights under 'qkv_proj'"
    )


def _resolve_norm_weights(
    module: Any | None,
    weights: Mapping[str, Any],
    *,
    rms_norm_eps: float | None,
    zero_centered: bool | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Resolve persistent contiguous Q/K/index norm weights and eps from ``weights`` or ``module``."""
    if module is not None:
        q_norm_raw = module.q_norm.weight.detach().to(device=device)
        k_norm_raw = module.k_norm.weight.detach().to(device=device)
        idx_q_raw = module.indexer.q_layernorm.weight.detach().to(device=device)
        idx_k_raw = module.indexer.k_layernorm.weight.detach().to(device=device)
        eps = float(module.q_norm.eps if rms_norm_eps is None else rms_norm_eps)
        if zero_centered is None:
            zc = not isinstance(module.q_norm, torch.nn.RMSNorm)
        else:
            zc = bool(zero_centered)
    else:
        q_norm_raw = weights["q_norm"].detach().to(device=device)
        k_norm_raw = weights["k_norm"].detach().to(device=device)
        idx_q_raw = weights["indexer.q_layernorm"].detach().to(device=device)
        idx_k_raw = weights["indexer.k_layernorm"].detach().to(device=device)
        eps = float(1e-6 if rms_norm_eps is None else rms_norm_eps)
        zc = True if zero_centered is None else bool(zero_centered)

    # head_norm_rope adds 1.0 to the weight; subtract 1.0 once for non-zero-centered norms.
    if not zc:
        q_norm_raw = (q_norm_raw.float() - 1.0).to(q_norm_raw.dtype)
        k_norm_raw = (k_norm_raw.float() - 1.0).to(k_norm_raw.dtype)

    return (
        persistent_copy(q_norm_raw.contiguous()),
        persistent_copy(k_norm_raw.contiguous()),
        persistent_copy(idx_q_raw.float().contiguous()),
        persistent_copy(idx_k_raw.float().contiguous()),
        eps,
    )


class PreparedAttention:
    """TP=1 SM80/SM86/SM89 Qwen3.8 QSA wiring ``PairedTrellisProjection`` + standalone SM8x QSA."""

    def __init__(
        self,
        weights: Mapping[str, Any],
        source: torch.Tensor,
        scratch: QSAScratch,
        state: QSAState,
        metadata: QSAMetadata,
        rotary: RotaryTables,
        *,
        session: PreparationSession,
        name: str,
        module: Any | None = None,
        draft_tokens: int = 0,
        workspace: ScratchArena | torch.Tensor | None = None,
        projection_workspace: ScratchArena | torch.Tensor | None = None,
        max_cache_pages: int | None = None,
        cache_only: bool = False,
        rms_norm_eps: float | None = None,
        zero_centered: bool | None = None,
        selector_scratch: QSASelectorScratch | None = None,
    ) -> None:
        del workspace
        self.q_heads = int(scratch.query.shape[1])
        self.kv_heads = int(scratch.key.shape[1])
        self.tokens = int(source.shape[0])
        self.cache_only = bool(cache_only)
        self.scratch = scratch
        self.state = state
        self.metadata = metadata
        self.rotary = rotary

        if source.shape != scratch.output.shape or source.dtype != torch.bfloat16:
            raise ValueError(f"QSA source must match BF16 {tuple(scratch.output.shape)} output")
        if bool((metadata.request_ids != -1).any().item()) or bool((metadata.slot_mapping != -1).any().item()):
            raise ValueError("QSA preparation requires inactive request and cache-write rows")

        (
            self.q_norm_weight,
            self.k_norm_weight,
            self.index_q_norm_weight,
            self.index_k_norm_weight,
            self.rms_norm_eps,
        ) = _resolve_norm_weights(
            module,
            weights,
            rms_norm_eps=rms_norm_eps,
            zero_centered=zero_centered,
            device=source.device,
        )

        is_int8_kv = bool(getattr(state, "int8_kv", False))
        batch, table_width = metadata.main_block_table.shape
        page_size = 64 if is_int8_kv else int(state.main_k_cache.shape[1])
        context = int(table_width * page_size)
        cache_pages = int(state.main_k_cache.shape[0]) if max_cache_pages is None else int(max_cache_pages)
        if cache_pages < int(state.main_k_cache.shape[0]):
            raise ValueError("planned QSA page capacity must cover the bound page pools")
        if rotary.cos.shape[0] < context:
            raise ValueError("rotary table capacity must cover the admitted context")
        self.cache_page_capacity = cache_pages

        q_weight, k_weight, v_weight = _extract_qkv_weights(weights)
        index_weight = weights["indexer.index_qk_proj"]

        self.q_proj: Any = None
        if not self.cache_only:
            self.q_proj = prepare_projection(
                source,
                q_weight,
                scratch.projected_q,
                session=session,
                name=f"{name}.q_proj",
                workspace=projection_workspace,
            )
        self.paired_kv = prepare_paired_projection(
            source,
            k_weight,
            v_weight,
            scratch.projected_k,
            scratch.projected_v,
            session=session,
            name=f"{name}.kv_proj",
            workspace=projection_workspace,
        )
        self.index_proj = prepare_projection(
            source,
            index_weight,
            scratch.projected_index,
            session=session,
            name=f"{name}.indexer.index_qk_proj",
            workspace=projection_workspace,
        )
        self.o_proj: Any = None
        if not self.cache_only:
            self.o_proj = prepare_projection(
                scratch.gated,
                weights["o_proj"],
                scratch.output,
                session=session,
                name=f"{name}.o_proj",
                workspace=projection_workspace,
            )

        self.index_query = scratch.projected_index[:, :512].view(self.tokens, 4, 128)
        self.index_key = scratch.projected_index[:, 512:]

        # Use qsa.Caps purely as a geometry descriptor for PreparedQSASelectorSM8x.
        self.caps = qsa.Caps(
            device=source.device,
            max_batch=int(batch),
            kv_dtype=torch.bfloat16,
            max_raw_state_slots=int(state.raw_k_ring.shape[0]),
            max_q_rows=self.tokens,
            max_seq_len=context,
            num_main_cache_pages=cache_pages,
            num_compressed_cache_pages=cache_pages,
            main_page_size=page_size,
            compressed_page_size=page_size // 4,
            max_speculative_tokens=int(draft_tokens),
            position_axes=3,
            q_heads=self.q_heads,
            kv_heads=self.kv_heads,
            mrope_sections=(11, 11, 10),
            mrope_interleaved=True,
            rms_norm_eps=self.rms_norm_eps,
            selected_forward_fp8=False,
        )
        self.selector = PreparedQSASelectorSM8x(
            self.caps,
            source.device,
            scratch=selector_scratch,
            cache_only=self.cache_only,
        )
        self.selector.warmup(
            index_query=self.index_query,
            raw_index_key=self.index_key,
            request_ids=metadata.request_ids,
            query_positions=metadata.query_positions,
            rope_positions=metadata.rope_positions,
            sequence_lengths=metadata.sequence_lengths,
            query_start_loc=metadata.query_start_loc,
            is_prefilling=metadata.is_prefilling,
            raw_state_slot_ids=metadata.raw_state_slot_ids,
            raw_k_ring=state.raw_k_ring,
            raw_logical_positions=state.raw_logical_positions,
            raw_rope_positions=state.raw_rope_positions,
            raw_interval_start_positions=state.raw_interval_start_positions,
            compressed_k_cache=state.compressed_k_cache,
            compressed_block_table=metadata.compressed_block_table,
            index_q_norm_weight=self.index_q_norm_weight,
            index_k_norm_weight=self.index_k_norm_weight,
            rope_cos=rotary.cos,
            rope_sin=rotary.sin,
            selected_positions=scratch.selected_positions,
            cache_only=self.cache_only,
        )

        self.k_descale = (
            weights["k_scale"]
            if "k_scale" in weights
            else persistent_copy(torch.ones(1, dtype=torch.float32, device=source.device))
        )
        self.v_descale = (
            weights["v_scale"]
            if "v_scale" in weights
            else persistent_copy(torch.ones(1, dtype=torch.float32, device=source.device))
        )

        # Pre-compile head_norm_rope and qsa_gate_mask Triton kernels before graph capture.
        cos_warm, sin_warm = rotary.gather(metadata.rope_positions)
        k_warm = scratch.projected_k.view(self.tokens, self.kv_heads, 256)
        head_norm_rope(k_warm, self.k_norm_weight, cos_warm, sin_warm, scratch.key, eps=self.rms_norm_eps)
        if not self.cache_only:
            q_warm = scratch.projected_q.view(self.tokens, self.q_heads, 2, 256)[:, :, 0, :]
            head_norm_rope(
                q_warm, self.q_norm_weight, cos_warm, sin_warm, scratch.query, eps=self.rms_norm_eps
            )
            qsa_gate_mask(
                scratch.attended,
                scratch.projected_q,
                metadata.request_ids,
                q_heads=self.q_heads,
                head_dim=256,
                out=scratch.gated,
            )

        if not is_int8_kv:
            # Pre-compile bf16_paged_kv_write on inactive slots before graph capture.
            bf16_paged_kv_write(
                scratch.key,
                scratch.projected_v.view(self.tokens, self.kv_heads, 256),
                state.main_k_cache,
                state.main_v_cache,
                slot_mapping=metadata.slot_mapping,
            )
        else:
            # Pre-compile int8_qsa_write on inactive slots before graph capture.
            int8_qsa_write(
                scratch.key,
                scratch.projected_v.view(self.tokens, self.kv_heads, 256),
                state.main_k_cache,
                state.main_v_cache,
                slot_mapping=metadata.slot_mapping,
            )

        self.sparse_attn: PreparedBF16SparseAttentionSM8x | PreparedInt8SparseAttention | None = None
        if not self.cache_only:
            if is_int8_kv:
                self.sparse_attn = PreparedInt8SparseAttention(
                    scratch.query,
                    state.main_k_cache,
                    state.main_v_cache,
                    scratch.selected_positions,
                    metadata.main_block_table,
                    metadata.request_ids,
                    metadata.query_positions,
                    scratch.attended,
                    partial=scratch.partial,
                    partial_lse=scratch.partial_lse,
                )
            else:
                self.sparse_attn = PreparedBF16SparseAttentionSM8x(
                    scratch.query,
                    state.main_k_cache,
                    state.main_v_cache,
                    scratch.selected_positions,
                    metadata.main_block_table,
                    metadata.request_ids,
                    metadata.query_positions,
                    scratch.attended,
                    partial=scratch.partial,
                    partial_lse=scratch.partial_lse,
                )

    def rebind_pages_for_preparation(self, state: QSAState) -> None:
        """Replace only cache page pools before final CUDA graph capture."""
        if state.main_k_cache.shape[0] > self.cache_page_capacity:
            raise ValueError("replacement cache exceeds prepared QSA page capacity")
        for field in (
            "raw_k_ring",
            "raw_logical_positions",
            "raw_rope_positions",
            "raw_interval_start_positions",
        ):
            if getattr(state, field).data_ptr() != getattr(self.state, field).data_ptr():
                raise ValueError("page rebinding must preserve raw selector state storage")
        if bool(state.int8_kv) != bool(self.state.int8_kv):
            raise ValueError("page rebinding must preserve KV cache mode")
        for field in ("main_k_cache", "main_v_cache", "compressed_k_cache"):
            before, after = getattr(self.state, field), getattr(state, field)
            if (
                before.shape[1:] != after.shape[1:]
                or before.stride() != after.stride()
                or before.dtype != after.dtype
                or before.device != after.device
            ):
                raise ValueError("page rebinding must preserve the prepared cache ABI")
        self.state = state

    def __call__(
        self,
        source: torch.Tensor,
        metadata: QSAMetadata | None = None,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        meta = self.metadata if metadata is None else metadata
        self.index_proj(source, output=self.scratch.projected_index)
        self.paired_kv(
            source,
            output_a=self.scratch.projected_k,
            output_b=self.scratch.projected_v,
        )
        cos, sin = self.rotary.gather(meta.rope_positions)
        k_view = self.scratch.projected_k.view(self.tokens, self.kv_heads, 256)
        v_view = self.scratch.projected_v.view(self.tokens, self.kv_heads, 256)
        head_norm_rope(k_view, self.k_norm_weight, cos, sin, self.scratch.key, eps=self.rms_norm_eps)

        if not self.cache_only:
            assert self.q_proj is not None
            self.q_proj(source, output=self.scratch.projected_q)
            q_view = self.scratch.projected_q.view(self.tokens, self.q_heads, 2, 256)[:, :, 0, :]
            head_norm_rope(
                q_view, self.q_norm_weight, cos, sin, self.scratch.query, eps=self.rms_norm_eps
            )

        if self.state.int8_kv:
            int8_qsa_write(
                self.scratch.key,
                v_view,
                self.state.main_k_cache,
                self.state.main_v_cache,
                slot_mapping=meta.slot_mapping,
            )
        else:
            bf16_paged_kv_write(
                self.scratch.key,
                v_view,
                self.state.main_k_cache,
                self.state.main_v_cache,
                slot_mapping=meta.slot_mapping,
            )

        self.selector.run(
            index_query=self.index_query,
            raw_index_key=self.index_key,
            request_ids=meta.request_ids,
            query_positions=meta.query_positions,
            rope_positions=meta.rope_positions,
            sequence_lengths=meta.sequence_lengths,
            query_start_loc=meta.query_start_loc,
            is_prefilling=meta.is_prefilling,
            raw_state_slot_ids=meta.raw_state_slot_ids,
            raw_k_ring=self.state.raw_k_ring,
            raw_logical_positions=self.state.raw_logical_positions,
            raw_rope_positions=self.state.raw_rope_positions,
            raw_interval_start_positions=self.state.raw_interval_start_positions,
            compressed_k_cache=self.state.compressed_k_cache,
            compressed_block_table=meta.compressed_block_table,
            index_q_norm_weight=self.index_q_norm_weight,
            index_k_norm_weight=self.index_k_norm_weight,
            rope_cos=self.rotary.cos,
            rope_sin=self.rotary.sin,
            selected_positions=self.scratch.selected_positions,
            cache_only=self.cache_only,
        )
        if self.cache_only:
            return None

        assert self.sparse_attn is not None
        self.sparse_attn(
            self.state.main_k_cache,
            self.state.main_v_cache,
            query=self.scratch.query,
            selected=self.scratch.selected_positions,
            block_table=meta.main_block_table,
            requests=meta.request_ids,
            positions=meta.query_positions,
        )

        gated = qsa_gate_mask(
            self.scratch.attended,
            self.scratch.projected_q,
            meta.request_ids,
            q_heads=self.q_heads,
            head_dim=256,
            out=self.scratch.gated,
        )
        dst = self.scratch.output if output is None else output
        assert self.o_proj is not None
        self.o_proj(gated, output=dst)
        if getattr(self.o_proj, "bias", None) is not None:
            dst.masked_fill_((meta.request_ids < 0)[:, None], 0)
        return dst


__all__ = [
    "PreparedAttention",
    "QSAMetadata",
    "QSAScratch",
    "QSAState",
    "RotaryTables",
]
