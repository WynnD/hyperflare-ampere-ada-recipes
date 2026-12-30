# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone TP=1 EXL3 MUL1 safetensors weight loader for Qwen3.8-Flash-Next on SM80/SM86/SM89."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from safetensors import safe_open
import torch

from ignition.preparation.persistent import (
    persistent_cat,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3_DENSE_BITS,
    EXL3_EXPERT_BITS,
    EXL3EmbeddingWeight,
    EXL3MixedRateSwiGLURoutedExpertsWeight,
    EXL3SwiGLURoutedExpertsWeight,
    EXL3TrellisWeight,
    exl3_bits_from_trellis,
    retained_storage_context,
    validate_mul1_sentinel,
)
from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
    DynamicLRUExpertCacheState,
    EXL3DynamicLRUSwiGLURoutedExpertsWeight,
)
from hyperflare_ampere_ada_recipes.components.linear import GroupedLinearWeights

from .checkpoint import CheckpointManifest
from .checkpoint_schema import TEXT_PREFIX
from .geometry import QwenGeometry


def _load_expert_hit_counts(stats_path: str | Path) -> torch.Tensor:
    """Load per-layer per-expert routing hit counts from a safetensors stats file."""
    path = Path(stats_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"expert stats file not found: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        for preferred in ("expert_counts", "hit_counts", "counts"):
            if preferred in keys:
                return fh.get_tensor(preferred).to(torch.float64)
        if len(keys) == 1:
            return fh.get_tensor(keys[0]).to(torch.float64)
    raise ValueError(f"{path}: could not identify expert hit-count tensor among keys {keys!r}")


@weight_container(("gate_up", "down", "gate"))
@dataclass(frozen=True)
class SharedExpertWeights:
    """Shared SwiGLU expert weights (EXL3 or BF16)."""

    gate_up: GroupedLinearWeights | torch.Tensor
    down: EXL3TrellisWeight | torch.Tensor
    gate: torch.Tensor


@weight_container(("router", "experts", "shared", "packed_router_gate"))
@dataclass(frozen=True)
class QwenMoeWeights:
    """Routed + shared MoE weights for one Qwen3.8 decoder or MTP layer."""

    router: torch.Tensor
    experts: (
        EXL3SwiGLURoutedExpertsWeight
        | EXL3MixedRateSwiGLURoutedExpertsWeight
        | EXL3DynamicLRUSwiGLURoutedExpertsWeight
    )
    shared: SharedExpertWeights
    packed_router_gate: torch.Tensor | None = None


class QwenWeightLoader:
    """TP=1 streaming safetensors loader for Qwen3.8-Flash-Next EXL3 MUL1 checkpoints."""

    def __init__(
        self,
        manifest: CheckpointManifest,
        *,
        device: torch.device | str = "cuda:0",
        host_allocator: Callable[[str, tuple[int, ...], torch.dtype], Any] | None = None,
        exl3_host_cold_experts: int = 0,
        exl3_dynamic_lru_capacity: int = 0,
        exl3_expert_stats: str | None = None,
        max_lru_tokens: int = 16,
    ) -> None:
        self.manifest = manifest
        self.geometry: QwenGeometry = manifest.geometry
        self.device = torch.device(device)
        self.host_allocator = host_allocator
        self.exl3_host_cold_experts = int(exl3_host_cold_experts)
        self.exl3_dynamic_lru_capacity = int(exl3_dynamic_lru_capacity)
        self.max_lru_tokens = max(1, int(max_lru_tokens))
        self.exl3_expert_hit_counts: torch.Tensor | None = (
            _load_expert_hit_counts(exl3_expert_stats) if exl3_expert_stats is not None else None
        )
        self.mapped_host_bytes = 0
        self.device_bytes = 0
        self._stack: ExitStack | None = None
        self._shards: dict[str, Any] = {}

    def __enter__(self) -> QwenWeightLoader:
        self._stack = ExitStack()
        self._shards = {}
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._stack is not None:
            self._stack.close()
        self._stack = None
        self._shards = {}

    def _require_open(self) -> None:
        if self._stack is None:
            raise RuntimeError("QwenWeightLoader must be used inside a 'with' context")

    def has_tensor(self, name: str) -> bool:
        return name in self.manifest.tensors

    def _read_cpu(self, name: str) -> torch.Tensor:
        self._require_open()
        entry = self.manifest.tensors.get(name)
        if entry is None:
            raise KeyError(f"tensor not found in checkpoint manifest: {name}")
        shard_path = str(self.manifest.snapshot / entry.shard)
        handle = self._shards.get(shard_path)
        if handle is None:
            assert self._stack is not None
            handle = self._stack.enter_context(safe_open(shard_path, framework="pt", device="cpu"))
            self._shards[shard_path] = handle
        return handle.get_tensor(name)

    def load_tensor(
        self,
        name: str,
        *,
        dtype: torch.dtype | None = None,
        temporary: bool = False,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Load one checkpoint tensor into persistent (or temporary) GPU storage."""
        cpu = self._read_cpu(name)
        if dtype is not None and cpu.dtype != dtype:
            cpu = cpu.to(dtype)
        elif dtype is None and cpu.dtype == torch.float16:
            cpu = cpu.to(torch.bfloat16)
        target_dev = self.device if device is None else torch.device(device)
        if temporary or target_dev.type == "cpu":
            return cpu.to(target_dev).contiguous()
        out = persistent_empty(tuple(cpu.shape), dtype=cpu.dtype, device=target_dev)
        out.copy_(cpu, non_blocking=True)
        record_numeric_tensor(out)
        self.device_bytes += int(out.nbytes)
        return out

    def load_tensors(
        self,
        names: Sequence[str],
        *,
        dtype: torch.dtype | None = None,
        temporary: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        return tuple(self.load_tensor(n, dtype=dtype, temporary=temporary) for n in names)

    def load_embedding(
        self,
        prefix: str = f"{TEXT_PREFIX}.embed_tokens",
        *,
        stream_to_host: bool = True,
    ) -> EXL3EmbeddingWeight | torch.Tensor:
        """Load token embeddings (EXL3 4-bit row table, pinned host BF16, or GPU BF16)."""
        if self.has_tensor(f"{prefix}.trellis"):
            trellis = self.load_tensor(f"{prefix}.trellis", dtype=torch.int16)
            signs = self.load_tensor(f"{prefix}.signs", dtype=torch.float16)
            if self.has_tensor(f"{prefix}.mul1"):
                validate_mul1_sentinel(self._read_cpu(f"{prefix}.mul1"), name=f"{prefix}.mul1")
            return EXL3EmbeddingWeight(
                trellis=trellis,
                signs=signs,
                vocab_size=int(self.geometry.vocab_size),
                hidden_size=int(self.geometry.hidden_size),
            )

        weight_name = f"{prefix}.weight"
        cpu = self._read_cpu(weight_name)
        if cpu.dtype == torch.float16:
            cpu = cpu.to(torch.bfloat16)
        if stream_to_host and self.host_allocator is not None:
            reg = self.host_allocator(weight_name, tuple(cpu.shape), cpu.dtype)
            reg.host_view.copy_(cpu)
            self.mapped_host_bytes += int(reg.nbytes)
            record_numeric_tensor(reg.device_view)
            return reg.device_view
        return self.load_tensor(weight_name)

    def load_linear(
        self,
        prefix: str,
        *,
        temporary: bool = False,
    ) -> EXL3TrellisWeight | torch.Tensor:
        """Load one dense projection as ``EXL3TrellisWeight`` or BF16 ``torch.Tensor``."""
        trellis_name = f"{prefix}.trellis"
        if self.has_tensor(trellis_name):
            trellis = self.load_tensor(trellis_name, dtype=torch.int16, temporary=temporary)
            suh = self.load_tensor(f"{prefix}.suh", dtype=torch.float16, temporary=temporary)
            svh = self.load_tensor(f"{prefix}.svh", dtype=torch.float16, temporary=temporary)
            if self.has_tensor(f"{prefix}.mul1"):
                validate_mul1_sentinel(self._read_cpu(f"{prefix}.mul1"), name=f"{prefix}.mul1")
            bits = exl3_bits_from_trellis(
                tuple(trellis.shape), name=trellis_name, allowed=EXL3_DENSE_BITS
            )
            in_features = int(suh.shape[0])
            out_features = int(svh.shape[0])
            return EXL3TrellisWeight(
                trellis=trellis,
                suh=suh,
                svh=svh,
                bits=bits,
                in_features=in_features,
                out_features=out_features,
                codebook="mul1",
            )
        return self.load_tensor(f"{prefix}.weight", temporary=temporary)

    def load_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        temporary: bool = False,
    ) -> GroupedLinearWeights | torch.Tensor:
        """Load a group of projections sharing an input; keeps EXL3 parts pairable."""
        parts = tuple(self.load_linear(p, temporary=temporary) for p in prefixes)
        if all(isinstance(p, torch.Tensor) for p in parts):
            if temporary:
                return torch.cat(parts, dim=0).contiguous()
            return persistent_cat(parts, dim=0)
        widths = tuple(
            int(p.shape[0]) if isinstance(p, torch.Tensor) else int(p.out_features)
            for p in parts
        )
        return GroupedLinearWeights(parts=parts, widths=widths)

    def load_shared_expert(
        self, prefix: str, *, gate: torch.Tensor | None = None
    ) -> SharedExpertWeights:
        """Load shared SwiGLU expert weights under ``prefix`` (e.g. ``...layers.L.mlp``)."""
        gate_up = self.load_linear_group(
            (f"{prefix}.shared_expert.gate_proj", f"{prefix}.shared_expert.up_proj")
        )
        down = self.load_linear(f"{prefix}.shared_expert.down_proj")
        gate_w = self.load_tensor(f"{prefix}.shared_expert_gate.weight") if gate is None else gate
        return SharedExpertWeights(gate_up=gate_up, down=down, gate=gate_w)

    def load_exl3_swiglu_experts(
        self,
        prefix: str,
        expert_ids: Sequence[int] | None = None,
        *,
        temporary: bool = False,
    ) -> (
        EXL3SwiGLURoutedExpertsWeight
        | EXL3MixedRateSwiGLURoutedExpertsWeight
        | EXL3DynamicLRUSwiGLURoutedExpertsWeight
    ):
        """Load routed EXL3 MUL1 SwiGLU experts with optional cold-expert host mapping."""
        self._require_open()
        ids = (
            tuple(range(self.geometry.num_experts))
            if expert_ids is None
            else tuple(int(e) for e in expert_ids)
        )
        if not ids:
            raise ValueError(f"{prefix}: routed experts require at least one expert id")

        projections = ("gate_proj", "up_proj", "down_proj")
        rate_groups: dict[tuple[int | float, int | float, int | float], list[tuple[int, int]]] = {}
        for local_i, expert in enumerate(ids):
            trip_list: list[int | float] = []
            for proj in projections:
                tname = f"{prefix}.{expert}.{proj}.trellis"
                entry = self.manifest.tensors.get(tname)
                if entry is None:
                    raise KeyError(f"{tname}: required EXL3 expert tensor is missing")
                trip_list.append(
                    exl3_bits_from_trellis(
                        tuple(entry.shape), name=tname, allowed=EXL3_EXPERT_BITS
                    )
                )
            trip = (trip_list[0], trip_list[1], trip_list[2])
            rate_groups.setdefault(trip, []).append((local_i, expert))

        def _load_bucket(
            sub_ids: Sequence[int],
            *,
            packed_scales: dict[tuple[str, str], torch.Tensor] | None = None,
            packed_offset: int = 0,
            mapped_host: bool = False,
            host_tag: str = "cold_host",
        ) -> EXL3SwiGLURoutedExpertsWeight:
            count = len(sub_ids)
            e0 = sub_ids[0]
            shapes: dict[tuple[str, str], tuple[int, ...]] = {}
            bits: dict[str, int | float] = {}
            for proj in projections:
                t_entry = self.manifest.tensors[f"{prefix}.{e0}.{proj}.trellis"]
                shapes[proj, "trellis"] = tuple(t_entry.shape)
                bits[proj] = exl3_bits_from_trellis(
                    tuple(t_entry.shape),
                    name=f"{prefix}.{e0}.{proj}.trellis",
                    allowed=EXL3_EXPERT_BITS,
                )
                for suf in ("suh", "svh"):
                    shapes[proj, suf] = tuple(self.manifest.tensors[f"{prefix}.{e0}.{proj}.{suf}"].shape)

            alloc = torch.empty if temporary else persistent_empty
            tensors: dict[tuple[str, str], torch.Tensor] = {}
            host_regions: dict[str, Any] = {}
            for proj in projections:
                if mapped_host and self.host_allocator is not None and not temporary:
                    reg = self.host_allocator(
                        f"{prefix}.{host_tag}.{proj}.trellis",
                        (count, *shapes[proj, "trellis"]),
                        torch.int16,
                    )
                    host_regions[proj] = reg
                    tensors[proj, "trellis"] = reg.device_view
                    self.mapped_host_bytes += int(reg.nbytes)
                else:
                    t_buf = alloc(
                        (count, *shapes[proj, "trellis"]), dtype=torch.int16, device=self.device
                    )
                    tensors[proj, "trellis"] = t_buf
                    if not temporary:
                        self.device_bytes += int(t_buf.nbytes)
                for suf in ("suh", "svh"):
                    if packed_scales is not None:
                        tensors[proj, suf] = packed_scales[proj, suf][
                            packed_offset : packed_offset + count
                        ]
                    else:
                        s_buf = alloc(
                            (count, *shapes[proj, suf]), dtype=torch.float16, device=self.device
                        )
                        tensors[proj, suf] = s_buf
                        if not temporary:
                            self.device_bytes += int(s_buf.nbytes)

            for idx, expert in enumerate(sub_ids):
                for proj in projections:
                    base = f"{prefix}.{expert}.{proj}"
                    t_cpu = self._read_cpu(f"{base}.trellis")
                    if t_cpu.dtype != torch.int16:
                        t_cpu = t_cpu.to(torch.int16)
                    if proj in host_regions:
                        host_regions[proj].host_view[idx].copy_(t_cpu)
                    else:
                        tensors[proj, "trellis"][idx].copy_(t_cpu, non_blocking=True)
                    if self.has_tensor(f"{base}.mul1"):
                        validate_mul1_sentinel(self._read_cpu(f"{base}.mul1"), name=f"{base}.mul1")
                    for suf in ("suh", "svh"):
                        s_cpu = self._read_cpu(f"{base}.{suf}").to(torch.float16)
                        tensors[proj, suf][idx].copy_(s_cpu, non_blocking=True)

            if not temporary:
                for proj in projections:
                    record_numeric_tensor(tensors[proj, "trellis"])
                    if packed_scales is None:
                        record_numeric_tensor(tensors[proj, "suh"])
                        record_numeric_tensor(tensors[proj, "svh"])

            return EXL3SwiGLURoutedExpertsWeight(
                gate_trellis=tensors["gate_proj", "trellis"],
                gate_suh=tensors["gate_proj", "suh"],
                gate_svh=tensors["gate_proj", "svh"],
                up_trellis=tensors["up_proj", "trellis"],
                up_suh=tensors["up_proj", "suh"],
                up_svh=tensors["up_proj", "svh"],
                down_trellis=tensors["down_proj", "trellis"],
                down_suh=tensors["down_proj", "suh"],
                down_svh=tensors["down_proj", "svh"],
                gate_bits=bits["gate_proj"],
                up_bits=bits["up_proj"],
                down_bits=bits["down_proj"],
                num_experts=count,
                hidden_size=int(self.geometry.hidden_size),
                intermediate_size=int(self.geometry.moe_intermediate_size),
                codebook="mul1",
            )

        def _load_dynamic_lru_bucket(
            sub_ids: Sequence[int],
            *,
            capacity: int,
            initial_local_slots: Sequence[int] | None = None,
            tag: str = "lru",
            packed_scales: dict[tuple[str, str], torch.Tensor] | None = None,
            packed_offset: int = 0,
        ) -> EXL3DynamicLRUSwiGLURoutedExpertsWeight:
            count = len(sub_ids)
            e0 = sub_ids[0]
            shapes: dict[tuple[str, str], tuple[int, ...]] = {}
            bits: dict[str, int | float] = {}
            for proj in projections:
                t_entry = self.manifest.tensors[f"{prefix}.{e0}.{proj}.trellis"]
                shapes[proj, "trellis"] = tuple(t_entry.shape)
                bits[proj] = exl3_bits_from_trellis(
                    tuple(t_entry.shape),
                    name=f"{prefix}.{e0}.{proj}.trellis",
                    allowed=EXL3_EXPERT_BITS,
                )
                for suf in ("suh", "svh"):
                    shapes[proj, suf] = tuple(
                        self.manifest.tensors[f"{prefix}.{e0}.{proj}.{suf}"].shape
                    )

            assert self.host_allocator is not None
            host_tensors: dict[tuple[str, str], torch.Tensor] = {}
            host_regions: dict[str, Any] = {}
            for proj in projections:
                reg = self.host_allocator(
                    f"{prefix}.{tag}_host.{proj}.trellis",
                    (count, *shapes[proj, "trellis"]),
                    torch.int16,
                )
                host_regions[proj] = reg
                host_tensors[proj, "trellis"] = reg.device_view
                self.mapped_host_bytes += int(reg.nbytes)
                for suf in ("suh", "svh"):
                    if packed_scales is not None:
                        host_tensors[proj, suf] = packed_scales[proj, suf][
                            packed_offset : packed_offset + count
                        ]
                    else:
                        s_buf = persistent_empty(
                            (count, *shapes[proj, suf]), dtype=torch.float16, device=self.device
                        )
                        host_tensors[proj, suf] = s_buf
                        self.device_bytes += int(s_buf.nbytes)

            for idx, expert in enumerate(sub_ids):
                for proj in projections:
                    base = f"{prefix}.{expert}.{proj}"
                    t_cpu = self._read_cpu(f"{base}.trellis")
                    if t_cpu.dtype != torch.int16:
                        t_cpu = t_cpu.to(torch.int16)
                    host_regions[proj].host_view[idx].copy_(t_cpu)
                    if self.has_tensor(f"{base}.mul1"):
                        validate_mul1_sentinel(self._read_cpu(f"{base}.mul1"), name=f"{base}.mul1")
                    for suf in ("suh", "svh"):
                        s_cpu = self._read_cpu(f"{base}.{suf}").to(torch.float16)
                        host_tensors[proj, suf][idx].copy_(s_cpu, non_blocking=True)

            for proj in projections:
                record_numeric_tensor(host_tensors[proj, "trellis"])
                if packed_scales is None:
                    record_numeric_tensor(host_tensors[proj, "suh"])
                    record_numeric_tensor(host_tensors[proj, "svh"])

            host_weights = EXL3SwiGLURoutedExpertsWeight(
                gate_trellis=host_tensors["gate_proj", "trellis"],
                gate_suh=host_tensors["gate_proj", "suh"],
                gate_svh=host_tensors["gate_proj", "svh"],
                up_trellis=host_tensors["up_proj", "trellis"],
                up_suh=host_tensors["up_proj", "suh"],
                up_svh=host_tensors["up_proj", "svh"],
                down_trellis=host_tensors["down_proj", "trellis"],
                down_suh=host_tensors["down_proj", "suh"],
                down_svh=host_tensors["down_proj", "svh"],
                gate_bits=bits["gate_proj"],
                up_bits=bits["up_proj"],
                down_bits=bits["down_proj"],
                num_experts=count,
                hidden_size=int(self.geometry.hidden_size),
                intermediate_size=int(self.geometry.moe_intermediate_size),
                codebook="mul1",
            )

            with retained_storage_context():
                vram_pool = EXL3SwiGLURoutedExpertsWeight(
                    gate_trellis=torch.empty(
                        (capacity, *shapes["gate_proj", "trellis"]),
                        dtype=torch.int16,
                        device=self.device,
                    ),
                    gate_suh=torch.empty(
                        (capacity, *shapes["gate_proj", "suh"]),
                        dtype=torch.float16,
                        device=self.device,
                    ),
                    gate_svh=torch.empty(
                        (capacity, *shapes["gate_proj", "svh"]),
                        dtype=torch.float16,
                        device=self.device,
                    ),
                    up_trellis=torch.empty(
                        (capacity, *shapes["up_proj", "trellis"]),
                        dtype=torch.int16,
                        device=self.device,
                    ),
                    up_suh=torch.empty(
                        (capacity, *shapes["up_proj", "suh"]),
                        dtype=torch.float16,
                        device=self.device,
                    ),
                    up_svh=torch.empty(
                        (capacity, *shapes["up_proj", "svh"]),
                        dtype=torch.float16,
                        device=self.device,
                    ),
                    down_trellis=torch.empty(
                        (capacity, *shapes["down_proj", "trellis"]),
                        dtype=torch.int16,
                        device=self.device,
                    ),
                    down_suh=torch.empty(
                        (capacity, *shapes["down_proj", "suh"]),
                        dtype=torch.float16,
                        device=self.device,
                    ),
                    down_svh=torch.empty(
                        (capacity, *shapes["down_proj", "svh"]),
                        dtype=torch.float16,
                        device=self.device,
                    ),
                    gate_bits=bits["gate_proj"],
                    up_bits=bits["up_proj"],
                    down_bits=bits["down_proj"],
                    num_experts=capacity,
                    hidden_size=int(self.geometry.hidden_size),
                    intermediate_size=int(self.geometry.moe_intermediate_size),
                    codebook="mul1",
                )
            for field in (
                "gate_trellis",
                "gate_suh",
                "gate_svh",
                "up_trellis",
                "up_suh",
                "up_svh",
                "down_trellis",
                "down_suh",
                "down_svh",
            ):
                self.device_bytes += int(getattr(vram_pool, field).nbytes)

            lru_state = DynamicLRUExpertCacheState.allocate(count, capacity, self.device)
            for s_t in (
                lru_state.eid_to_slot,
                lru_state.slot_to_eid,
                lru_state.slot_last_used,
                lru_state.lru_clock,
                lru_state.stats,
            ):
                self.device_bytes += int(s_t.nbytes)
            weight = EXL3DynamicLRUSwiGLURoutedExpertsWeight(
                host_weights=host_weights,
                vram_pool=vram_pool,
                lru_state=lru_state,
                capacity=capacity,
            )
            weight.seed_slots(initial_eids=initial_local_slots)
            return weight

        layer_match = re.search(r"\.layers\.(\d+)\.mlp\.experts$", prefix)
        layer_idx = int(layer_match.group(1)) if layer_match is not None else None
        sorted_trips = sorted(rate_groups.keys(), key=lambda t: (sum(t), t))
        row_hits = (
            self.exl3_expert_hit_counts[layer_idx]
            if (
                self.exl3_expert_hit_counts is not None
                and layer_idx is not None
                and layer_idx < self.exl3_expert_hit_counts.shape[0]
            )
            else None
        )

        # Dynamic-LRU path (uniform or mixed-rate layers).
        if (
            0 < self.exl3_dynamic_lru_capacity < len(ids)
            and not temporary
            and layer_idx is not None
        ):
            if self.host_allocator is None:
                raise ValueError(
                    f"exl3_dynamic_lru_capacity={self.exl3_dynamic_lru_capacity} requires a "
                    f"mapped host_allocator for layer {layer_idx}"
                )
            min_bucket_lru_cap = self.max_lru_tokens * int(self.geometry.num_experts_per_tok)
            if len(sorted_trips) == 1:
                required_cap = min(len(ids), min_bucket_lru_cap)
                if self.exl3_dynamic_lru_capacity < required_cap:
                    raise ValueError(
                        f"exl3_dynamic_lru_capacity ({self.exl3_dynamic_lru_capacity}) must be "
                        f">= min(num_experts, max_lru_tokens * num_experts_per_tok) ({required_cap}) "
                        f"for uniform layer {layer_idx}"
                    )
                seed_eids: list[int] | None = None
                if row_hits is not None:
                    ranked = sorted(
                        range(len(ids)),
                        key=lambda i: (-float(row_hits[ids[i]].item()), i),
                    )
                    seed_eids = ranked[: self.exl3_dynamic_lru_capacity]
                return _load_dynamic_lru_bucket(
                    ids,
                    capacity=self.exl3_dynamic_lru_capacity,
                    initial_local_slots=seed_eids,
                    tag="dynamic_lru",
                )

            # Mixed-rate layer: convert eligible lowest-bitrate rate groups into
            # Dynamic-LRU buckets (cap >= min(len(members), min_bucket_lru_cap) so
            # T<=max_lru_tokens decode never collides in-batch), keeping smaller
            # groups resident in VRAM and statically host-offloading any overflow.
            remaining = len(ids) - self.exl3_dynamic_lru_capacity
            mixed_plan: list[tuple[list[tuple[int, int]], bool, int]] = []
            # Tuple: (members, is_mapped_host, lru_capacity [0 = static])
            for trip in sorted_trips:
                members = list(rate_groups[trip])
                min_cap_b = min(len(members), min_bucket_lru_cap)
                if remaining > 0 and len(members) > min_cap_b:
                    take = min(remaining, len(members) - min_cap_b)
                    cap_b = len(members) - take
                    mixed_plan.append((members, False, cap_b))
                    remaining -= take
                else:
                    mixed_plan.append((members, False, 0))

            if remaining > 0:
                # Spill remaining slots statically from lowest-bitrate static buckets.
                updated_plan: list[tuple[list[tuple[int, int]], bool, int]] = []
                for members, is_host, lru_cap in mixed_plan:
                    if remaining <= 0 or lru_cap > 0 or is_host:
                        updated_plan.append((members, is_host, lru_cap))
                        continue
                    ordered = list(members)
                    if row_hits is not None:
                        ordered.sort(key=lambda item: (float(row_hits[item[1]].item()), item[1]))
                    else:
                        ordered.sort(key=lambda item: item[1])
                    take = min(remaining, len(ordered))
                    cold_part = sorted(ordered[:take], key=lambda item: item[0])
                    hot_part = sorted(ordered[take:], key=lambda item: item[0])
                    if hot_part:
                        updated_plan.append((hot_part, False, 0))
                    if cold_part:
                        updated_plan.append((cold_part, True, 0))
                    remaining -= take
                mixed_plan = updated_plan

            if remaining > 0:
                # If tight VRAM capacity still exceeds what static buckets could cover,
                # convert lowest-bitrate Dynamic-LRU buckets to static hot/cold splits
                # so the exact requested resident expert budget is honored.
                converted_plan: list[tuple[list[tuple[int, int]], bool, int]] = []
                for members, is_host, lru_cap in mixed_plan:
                    if remaining <= 0 or lru_cap <= 0:
                        converted_plan.append((members, is_host, lru_cap))
                        continue
                    # Currently occupies `lru_cap` VRAM slots; static offload can free up to `lru_cap`.
                    take = min(remaining, lru_cap)
                    keep_vram = lru_cap - take
                    ordered = list(members)
                    if row_hits is not None:
                        ordered.sort(key=lambda item: (float(row_hits[item[1]].item()), item[1]))
                    else:
                        ordered.sort(key=lambda item: item[1])
                    cold_count = len(ordered) - keep_vram
                    cold_part = sorted(ordered[:cold_count], key=lambda item: item[0])
                    hot_part = sorted(ordered[cold_count:], key=lambda item: item[0])
                    if hot_part:
                        converted_plan.append((hot_part, False, 0))
                    if cold_part:
                        converted_plan.append((cold_part, True, 0))
                    remaining -= take
                mixed_plan = converted_plan

            if remaining > 0:
                raise ValueError(
                    f"layer {layer_idx}: unable to satisfy exl3_dynamic_lru_capacity="
                    f"{self.exl3_dynamic_lru_capacity} ({remaining} expert slots unoffloaded)"
                )

            total_experts = len(ids)
            e2b_list = [0] * total_experts
            e2s_list = [0] * total_experts
            e2p_list = [0] * total_experts

            packed_scales: dict[tuple[str, str], torch.Tensor] = {}
            e0_global = ids[0]
            for proj in projections:
                for suf in ("suh", "svh"):
                    tail_shape = tuple(
                        self.manifest.tensors[f"{prefix}.{e0_global}.{proj}.{suf}"].shape
                    )
                    buf = persistent_empty(
                        (total_experts, *tail_shape), dtype=torch.float16, device=self.device
                    )
                    packed_scales[proj, suf] = buf
                    record_numeric_tensor(buf)
                    self.device_bytes += int(buf.nbytes)

            bucket_weights: list[Any] = []
            packed_offset = 0
            for b_idx, (members, is_mapped_host, lru_cap) in enumerate(mixed_plan):
                sub_ids = tuple(expert for _, expert in members)
                for slot_i, (local_i, _expert) in enumerate(members):
                    e2b_list[local_i] = b_idx
                    e2s_list[local_i] = slot_i
                    e2p_list[local_i] = packed_offset + slot_i
                if lru_cap > 0:
                    seed_local: list[int] | None = None
                    if row_hits is not None:
                        ranked = sorted(
                            range(len(sub_ids)),
                            key=lambda i: (-float(row_hits[sub_ids[i]].item()), i),
                        )
                        seed_local = ranked[:lru_cap]
                    bucket_weights.append(
                        _load_dynamic_lru_bucket(
                            sub_ids,
                            capacity=lru_cap,
                            initial_local_slots=seed_local,
                            tag=f"dynamic_lru_b{b_idx}",
                            packed_scales=packed_scales,
                            packed_offset=packed_offset,
                        )
                    )
                else:
                    bucket_weights.append(
                        _load_bucket(
                            sub_ids,
                            packed_scales=packed_scales,
                            packed_offset=packed_offset,
                            mapped_host=is_mapped_host,
                            host_tag=f"cold_host_b{b_idx}",
                        )
                    )
                packed_offset += len(sub_ids)

            e2b = persistent_copy(torch.tensor(e2b_list, dtype=torch.int32).to(self.device))
            e2s = persistent_copy(torch.tensor(e2s_list, dtype=torch.int32).to(self.device))
            e2p = persistent_copy(torch.tensor(e2p_list, dtype=torch.int32).to(self.device))
            for t in (e2b, e2s, e2p):
                record_numeric_tensor(t)
                self.device_bytes += int(t.nbytes)
            return EXL3MixedRateSwiGLURoutedExpertsWeight(
                buckets=tuple(bucket_weights),
                expert_to_bucket=e2b,
                expert_to_slot=e2s,
                num_experts=total_experts,
                hidden_size=int(self.geometry.hidden_size),
                intermediate_size=int(self.geometry.moe_intermediate_size),
                codebook="mul1",
                expert_to_packed=e2p,
                packed_gate_suh=packed_scales["gate_proj", "suh"],
                packed_gate_svh=packed_scales["gate_proj", "svh"],
                packed_up_suh=packed_scales["up_proj", "suh"],
                packed_up_svh=packed_scales["up_proj", "svh"],
                packed_down_suh=packed_scales["down_proj", "suh"],
                packed_down_svh=packed_scales["down_proj", "svh"],
            )

        bucket_plan: list[tuple[list[tuple[int, int]], bool]] = []
        if (
            self.exl3_host_cold_experts > 0
            and not temporary
            and layer_idx is not None
        ):
            if self.host_allocator is None:
                raise ValueError(
                    f"exl3_host_cold_experts={self.exl3_host_cold_experts} requires a "
                    f"mapped host_allocator for layer {layer_idx}"
                )
            remaining = min(self.exl3_host_cold_experts, max(0, len(ids) - 1))
            vram_buckets: list[tuple[list[tuple[int, int]], bool]] = []
            host_buckets: list[tuple[list[tuple[int, int]], bool]] = []
            for trip in sorted_trips:
                members = list(rate_groups[trip])
                if remaining <= 0:
                    vram_buckets.append((members, False))
                    continue
                if row_hits is not None:
                    members.sort(key=lambda item: (float(row_hits[item[1]].item()), item[1]))
                else:
                    members.sort(key=lambda item: item[1])
                take = min(remaining, len(members))
                cold_part = sorted(members[:take], key=lambda item: item[0])
                hot_part = sorted(members[take:], key=lambda item: item[0])
                if hot_part:
                    vram_buckets.append((hot_part, False))
                if cold_part:
                    host_buckets.append((cold_part, True))
                remaining -= take
            bucket_plan = vram_buckets + host_buckets

        if not bucket_plan:
            bucket_plan = [(rate_groups[trip], False) for trip in sorted_trips]

        if len(bucket_plan) == 1 and not bucket_plan[0][1]:
            return _load_bucket(ids)

        total_experts = len(ids)
        e2b_list = [0] * total_experts
        e2s_list = [0] * total_experts
        e2p_list = [0] * total_experts

        scale_alloc = torch.empty if temporary else persistent_empty
        packed_scales: dict[tuple[str, str], torch.Tensor] = {}
        e0_global = ids[0]
        for proj in projections:
            for suf in ("suh", "svh"):
                tail_shape = tuple(self.manifest.tensors[f"{prefix}.{e0_global}.{proj}.{suf}"].shape)
                buf = scale_alloc((total_experts, *tail_shape), dtype=torch.float16, device=self.device)
                packed_scales[proj, suf] = buf
                if not temporary:
                    record_numeric_tensor(buf)
                    self.device_bytes += int(buf.nbytes)

        bucket_weights: list[EXL3SwiGLURoutedExpertsWeight] = []
        packed_offset = 0
        for b_idx, (members, is_mapped_host) in enumerate(bucket_plan):
            sub_ids = tuple(expert for _, expert in members)
            for slot_i, (local_i, _expert) in enumerate(members):
                e2b_list[local_i] = b_idx
                e2s_list[local_i] = slot_i
                e2p_list[local_i] = packed_offset + slot_i
            bucket_weights.append(
                _load_bucket(
                    sub_ids,
                    packed_scales=packed_scales,
                    packed_offset=packed_offset,
                    mapped_host=is_mapped_host,
                )
            )
            packed_offset += len(sub_ids)

        e2b_cpu = torch.tensor(e2b_list, dtype=torch.int32)
        e2s_cpu = torch.tensor(e2s_list, dtype=torch.int32)
        e2p_cpu = torch.tensor(e2p_list, dtype=torch.int32)
        if temporary:
            e2b, e2s, e2p = e2b_cpu.to(self.device), e2s_cpu.to(self.device), e2p_cpu.to(self.device)
        else:
            e2b = persistent_copy(e2b_cpu.to(self.device))
            e2s = persistent_copy(e2s_cpu.to(self.device))
            e2p = persistent_copy(e2p_cpu.to(self.device))
            for t in (e2b, e2s, e2p):
                record_numeric_tensor(t)
                self.device_bytes += int(t.nbytes)

        return EXL3MixedRateSwiGLURoutedExpertsWeight(
            buckets=tuple(bucket_weights),
            expert_to_bucket=e2b,
            expert_to_slot=e2s,
            num_experts=total_experts,
            hidden_size=int(self.geometry.hidden_size),
            intermediate_size=int(self.geometry.moe_intermediate_size),
            codebook="mul1",
            expert_to_packed=e2p,
            packed_gate_suh=packed_scales["gate_proj", "suh"],
            packed_gate_svh=packed_scales["gate_proj", "svh"],
            packed_up_suh=packed_scales["up_proj", "suh"],
            packed_up_svh=packed_scales["up_proj", "svh"],
            packed_down_suh=packed_scales["down_proj", "suh"],
            packed_down_svh=packed_scales["down_proj", "svh"],
        )

    def load_moe_prefix(self, prefix: str) -> QwenMoeWeights:
        """Load router, routed EXL3 experts, and shared expert weights under ``prefix``."""
        router_tmp = self.load_tensor(f"{prefix}.gate.weight", temporary=True)
        shared_gate_tmp = self.load_tensor(f"{prefix}.shared_expert_gate.weight", temporary=True)
        num_experts = int(router_tmp.shape[0])
        hidden = int(router_tmp.shape[1])
        padded_rows = ((num_experts + 1 + 15) // 16) * 16
        packed = persistent_zeros(
            (padded_rows, hidden), dtype=router_tmp.dtype, device=self.device
        )
        with torch.no_grad():
            packed[:num_experts].copy_(router_tmp)
            packed[num_experts : num_experts + 1].copy_(shared_gate_tmp)
        record_numeric_tensor(packed)
        self.device_bytes += int(packed.nbytes)
        del router_tmp, shared_gate_tmp
        shared = self.load_shared_expert(prefix, gate=packed[num_experts : num_experts + 1])
        experts = self.load_exl3_swiglu_experts(f"{prefix}.experts")
        return QwenMoeWeights(
            router=packed[:num_experts],
            experts=experts,
            shared=shared,
            packed_router_gate=packed,
        )

    def load_moe(self, layer: int) -> QwenMoeWeights:
        """Load router, routed EXL3 experts, and shared expert weights for ``layer``."""
        return self.load_moe_prefix(f"{TEXT_PREFIX}.layers.{layer}.mlp")


__all__ = [
    "QwenMoeWeights",
    "QwenWeightLoader",
    "SharedExpertWeights",
]
