# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone TP=1 SM80/SM86/SM89 Per-Layer Embedding (PLE) table, EXL3 lookup, and convolution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import json
import math
from typing import Any

from safetensors import safe_open
import torch
from b12x.preparation import PreparationSession
from b12x.sequence import short_conv
from b12x.sequence.short_conv import short_conv_out

from ignition.preparation.persistent import persistent_empty
from ignition.progress import phase

from hyperflare_ampere_ada_recipes.components.linear import UnquantizedProjection
from hyperflare_ampere_ada_recipes.components.ple_exl3_sm8x import PreparedPLELookupEXL3
from hyperflare_ampere_ada_recipes.components.recurrent import prepare_sequence_binding

from .checkpoint import CheckpointManifest
from .checkpoint_schema import PLE_PREFIX, TEXT_PREFIX

PLE_LAYER_PREFIX = f"{TEXT_PREFIX}.layers.1.ple"
TABLE_ROWS = 320_001_536
ROWS_PER_PLANE = 2_500_012


def resolve_ple_eos_token_id(text_cfg: Mapping[str, Any], *, default: int = 248044) -> int:
    """Resolve the PLE pad/EOS token ID from ``text_config``, handling null and list values."""
    eos = text_cfg.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0] if eos else None
    return default if eos is None else int(eos)


def _read_small(manifest: CheckpointManifest, name: str) -> torch.Tensor:
    entry = manifest.tensors.get(name)
    if entry is None:
        raise KeyError(f"PLE metadata tensor missing from checkpoint: {name}")
    shard_path = manifest.snapshot / entry.shard
    with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
        return fh.get_tensor(name)


@dataclass
class PLETable:
    """Host-backed EXL3 4-bit PLE n-gram embedding table descriptor for TP=1 SM80/SM86/SM89."""

    config: dict[str, Any]
    head_count: int
    head_dim: int
    embedding_dim: int
    max_order: int
    heads_per_order: int
    eos_token_id: int
    padded_vocab_size: int
    multipliers: torch.Tensor
    prime_sizes: torch.Tensor
    table_offsets: torch.Tensor
    multipliers_list: list[int]
    prime_sizes_list: list[int]
    table_offsets_list: list[int]
    scale: torch.Tensor
    weights: torch.Tensor
    hashes: torch.Tensor
    mailbox: Any
    ready: Any
    sources: tuple[tuple[Any, ...], ...]
    sequence: torch.Tensor | None = None
    timings: Any = None
    allow_bf16_norms: bool = True

    @classmethod
    def load(
        cls,
        manifest: CheckpointManifest,
        device: torch.device | str,
        *,
        tokens: int,
        progress: Any = None,
        host_allocator: Any = None,
    ) -> PLETable:
        from ignition.preparation.runtime_core import FileSource
        from ignition.preparation.storage_views import MappedHostAllocation

        dev = torch.device(device)
        g = manifest.geometry
        raw_config = json.loads((manifest.snapshot / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw_config.get("text_config", raw_config)
        eos_id = resolve_ple_eos_token_id(text_cfg)
        max_order = int(text_cfg.get("ngram_size", 3))
        heads_per_order = int(text_cfg.get("heads_per_ngram", 8))
        head_count = (max_order - 1) * heads_per_order
        embedding_dim = int(text_cfg.get("ple_embed_dim", 2560))
        head_dim = embedding_dim // head_count

        prime_sizes_cpu = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.head_vocab_sizes").to(torch.int64)
        table_offsets_cpu = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.head_offsets").to(torch.int64)
        multipliers_cpu = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.layer_multipliers").to(torch.int64)
        if multipliers_cpu.ndim == 2:
            multipliers_cpu = multipliers_cpu[0]
        head_bias_cpu = _read_small(manifest, f"{PLE_PREFIX}.ngram_embedding.head_bias")
        if (
            head_bias_cpu.dtype != torch.float16
            or tuple(head_bias_cpu.shape) != (head_count, head_dim)
            or not bool(torch.isfinite(head_bias_cpu).all())
        ):
            raise ValueError(
                f"EXL3 PLE head_bias must be a finite FP16 [{head_count}, {head_dim}] tensor"
            )

        words = 1 + head_dim // 4
        row_bytes = words * 2
        table_bytes = g.ple_table_rows * row_bytes
        padded_vocab_size = int(g.ple_table_rows)

        plane: list[Any] = []
        with phase(progress, "Prepare embedding tables") as stage:
            for shard in range(g.ple_table_planes):
                name = f"{PLE_PREFIX}.ngram_embedding.shard_{shard}.trellis"
                meta = manifest.tensors[name]
                if meta.shape != (g.ple_rows_per_plane, words) or meta.dtype != "I16":
                    raise ValueError(f"{name}: invalid EXL3 PLE table geometry {meta.shape} {meta.dtype}")
                plane.append(FileSource(manifest.snapshot / meta.shard, meta.offset, meta.nbytes))

            shape = (tokens * head_count + 1,)
            mailbox = (
                MappedHostAllocation(shape, torch.int64, dev)
                if host_allocator is None
                else host_allocator("ple_requests", shape, torch.int64)
            )
            try:
                mailbox.host_view.zero_()
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(dev))
                weights_buf = torch.zeros((tokens * head_count, row_bytes), dtype=torch.uint8, device=dev)
                hashes_buf = torch.full((tokens, head_count), -1, dtype=torch.int64, device=dev)
                scale_gpu = persistent_empty(head_bias_cpu.shape, head_bias_cpu.dtype, dev).copy_(head_bias_cpu)
                mult_gpu = persistent_empty(multipliers_cpu.shape, torch.int64, dev).copy_(multipliers_cpu)
                primes_gpu = persistent_empty(prime_sizes_cpu.shape, torch.int64, dev).copy_(prime_sizes_cpu)
                offsets_gpu = persistent_empty(table_offsets_cpu.shape, torch.int64, dev).copy_(table_offsets_cpu)
                table = cls(
                    config=text_cfg,
                    head_count=head_count,
                    head_dim=head_dim,
                    embedding_dim=embedding_dim,
                    max_order=max_order,
                    heads_per_order=heads_per_order,
                    eos_token_id=eos_id,
                    padded_vocab_size=padded_vocab_size,
                    multipliers=mult_gpu,
                    prime_sizes=primes_gpu,
                    table_offsets=offsets_gpu,
                    multipliers_list=[int(x) for x in multipliers_cpu.tolist()],
                    prime_sizes_list=[int(x) for x in prime_sizes_cpu.tolist()],
                    table_offsets_list=[int(x) for x in table_offsets_cpu.tolist()],
                    scale=scale_gpu,
                    weights=weights_buf,
                    hashes=hashes_buf,
                    mailbox=mailbox,
                    ready=ready,
                    sources=(tuple(plane),),
                    allow_bf16_norms=True,
                )
            except BaseException:
                mailbox.close()
                raise
            stage.update(f"{table_bytes / (1 << 30):.1f} GiB table")
        return table

    def buffers(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "ple_weights": self.weights,
            "ple_hashes": self.hashes,
            "ple_requests": self.mailbox.device_view,
        }
        if self.timings is not None:
            out.update(self.timings.buffers())
        return out

    def events(self) -> dict[str, int]:
        return {"ple_ready": self.ready.cuda_event}

    def export_metadata(self) -> dict[str, Any]:
        """Describe compact hash geometry and checkpoint spans for native publication."""
        hashes = {
            "method": "EOS_XOR_MODULO",
            "orders": [
                order
                for order in range(2, self.max_order + 1)
                for _ in range(self.heads_per_order)
            ],
            "multipliers": list(self.multipliers_list),
            "primes": list(self.prime_sizes_list),
            "offsets": list(self.table_offsets_list),
        }
        table = {
            "layer": 1,
            "rows": self.padded_vocab_size,
            "embedding_width": self.head_dim,
            "scale_block": 0,
            "encoding": "EXL3_NGRAM_4BIT",
            "weight_buffer": "ple_weights",
            "scale_buffer": "",
            "hash_buffer": "ple_hashes",
            "ready_event": "ple_ready",
            "request_buffer": "ple_requests",
            "global_scale": 0.0,
            "hash": hashes,
            "weights": [
                {"path": str(source.path), "offset": source.offset, "nbytes": source.nbytes}
                for source in self.sources[0]
            ],
        }
        return {
            "pad_token_id": self.eos_token_id,
            "compressed_vocabulary": int(self.config["vocab_size"]),
            "tables": [table],
        }

    def close(self) -> None:
        if self.mailbox is not None:
            self.mailbox.close()


@dataclass(frozen=True)
class PLEMetadata:
    """Fixed device inputs for packed n-gram lookup and PLE convolution history."""

    token_ids: torch.Tensor
    query_start_loc: torch.Tensor
    committed_history: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        sequences: int,
        device: torch.device,
        *,
        eos_token_id: int = 248044,
    ) -> PLEMetadata:
        if any(type(v) is not int or v <= 0 for v in (tokens, sequences)):
            raise ValueError("PLE token and sequence capacities must be positive")
        return cls(
            torch.full((tokens,), eos_token_id, dtype=torch.int64, device=device),
            torch.zeros((sequences + 1,), dtype=torch.int32, device=device),
            torch.full((sequences, 2), eos_token_id, dtype=torch.int64, device=device),
            torch.full((sequences,), -1, dtype=torch.int64, device=device),
            torch.zeros((sequences,), dtype=torch.bool, device=device),
            torch.ones((sequences,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class PLEScratch:
    """Caller-owned scratch tensors for PLE lookup, gating, and convolution."""

    embedding: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    gated: torch.Tensor
    normalized: torch.Tensor
    convolved: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, device: torch.device, *, hidden_size: int = 2560) -> PLEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("PLE token capacity must be positive")
        residual = 4 * hidden_size
        return cls(
            *(
                torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                for width in (hidden_size, residual, hidden_size, residual, residual, residual, residual)
            )
        )


def allocate_convolution_state(
    slots: int,
    device: torch.device,
    *,
    speculative_tokens: int = 0,
    hidden_size: int = 2560,
) -> torch.Tensor:
    """Allocate persistent PLE dilated short-conv state ``[slots, 4*H, 9 + speculative_tokens]``."""
    if type(slots) is not int or slots <= 0 or type(speculative_tokens) is not int or speculative_tokens < 0:
        raise ValueError("PLE needs positive state capacity and nonnegative speculative capacity")
    return torch.zeros(
        (slots, 4 * hidden_size, 9 + speculative_tokens), dtype=torch.bfloat16, device=device
    )


def _group_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, hidden_size: int) -> torch.Tensor:
    rows = x.shape[0]
    x4 = x.view(rows, 4, hidden_size).float()
    inv = torch.rsqrt(x4.pow(2).mean(dim=-1, keepdim=True) + eps)
    gain = (1.0 + weight.float()).view(1, 4, hidden_size)
    return (x4 * inv * gain).to(torch.bfloat16).view(rows, 4 * hidden_size)


class PreparedPLEConvolution:
    """Standalone TP=1 SM80/SM86/SM89 dilated kernel-4 PLE short convolution."""

    def __init__(
        self,
        module: Any,
        scratch: PLEScratch,
        convolution_state: torch.Tensor,
        metadata: PLEMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace=None,
    ) -> None:
        self.module = module
        self.scratch = scratch
        self.state = convolution_state
        self.metadata = metadata
        self.mode = mode
        self.tokens = int(scratch.normalized.shape[0])
        self.residual_width = int(scratch.normalized.shape[1])
        self.device = scratch.normalized.device
        sequences = int(metadata.query_start_loc.numel()) - 1
        self.conv_weight = module.conv1d.weight.squeeze(1)
        args = {
            "x": scratch.normalized,
            "conv_weight": self.conv_weight,
            "query_start_loc": metadata.query_start_loc,
            "state_slot_ids": metadata.convolution_slots,
            "state_is_fresh": metadata.fresh,
            "num_accepted_tokens": metadata.accepted_tokens,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "conv_state": convolution_state,
            "out": scratch.convolved,
        }
        self.plan = short_conv.plan(
            short_conv.Caps(
                device=self.device,
                mode=mode,
                channels=self.residual_width,
                kernel_size=4,
                dilation=3,
                max_tokens=self.tokens,
                max_seqs=sequences,
                max_state_slots=int(convolution_state.shape[0]),
                max_speculative_tokens=int(convolution_state.shape[2]) - 9,
            ),
            invocation=short_conv.invocation_from_tensors(**args),
        )
        self.binding = prepare_sequence_binding(
            self.plan,
            args,
            session=session,
            name=f"{name}.convolution",
            public_bind=short_conv.bind,
            mode=mode,
            bind_plan=True,
            workspace=workspace,
            set_binding=lambda binding: setattr(self, "binding", binding),
        )

    def __call__(self, normalized: torch.Tensor | None = None) -> torch.Tensor:
        if normalized is not None and normalized.data_ptr() != self.scratch.normalized.data_ptr():
            self.scratch.normalized.copy_(normalized)
        short_conv.run(self.binding)
        return self.scratch.convolved


class PreparedPLE:
    """TP=1 SM80/SM86/SM89 Per-Layer Embedding gating, dilated convolution, and residual injection."""

    def __init__(
        self,
        module: Any,
        projections: dict[str, torch.Tensor],
        source: torch.Tensor,
        scratch: PLEScratch,
        convolution_state: torch.Tensor,
        metadata: PLEMetadata,
        table: PLETable | None,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        workspace=None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError("PLE graph mode must be decode or prefill")
        self.module = module
        self.table = table
        self.scratch = scratch
        self.metadata = metadata
        self.mode = mode
        self.state = convolution_state
        self.hidden_size = int(module.hidden_size)
        self.residual_width = 4 * self.hidden_size
        self.tokens = int(source.shape[0])
        self.device = source.device
        if math.prod(source.shape[1:]) != self.residual_width:
            raise ValueError(f"PLE source must have width {self.residual_width}")
        for f, width in zip(
            fields(scratch),
            (
                self.hidden_size,
                self.residual_width,
                self.hidden_size,
                self.residual_width,
                self.residual_width,
                self.residual_width,
                self.residual_width,
            ),
            strict=True,
        ):
            t = getattr(scratch, f.name)
            if tuple(t.shape) != (self.tokens, width):
                raise ValueError(f"PLE scratch {f.name} has incompatible shape {tuple(t.shape)}")

        sequences = int(metadata.query_start_loc.numel()) - 1
        self._token_rows = torch.arange(self.tokens, dtype=torch.int32, device=self.device).view(-1, 1)
        self._sequence_rows = torch.arange(sequences, dtype=torch.int32, device=self.device).view(1, -1)

        self.embedding_lookup: PreparedPLELookupEXL3 | None = None
        if table is not None:
            self.embedding_lookup = PreparedPLELookupEXL3(
                table,
                metadata,
                scratch.embedding,
                barrier=None,
            )

        self.key_projection = UnquantizedProjection(
            scratch.embedding,
            projections["key_proj"],
            scratch.key,
            session=session,
            name=f"{name}.key",
        )
        self.value_projection = UnquantizedProjection(
            scratch.embedding,
            projections["value_proj"],
            scratch.value,
            session=session,
            name=f"{name}.value",
        )
        self.convolution = PreparedPLEConvolution(
            module,
            scratch,
            convolution_state,
            metadata,
            mode=mode,
            session=session,
            name=name,
            workspace=workspace,
        )

    def publish(self, metadata: PLEMetadata | None = None) -> None:
        if self.embedding_lookup is not None:
            self.embedding_lookup.publish(self.metadata if metadata is None else metadata)

    def _compute_contribution(
        self,
        residual: torch.Tensor,
        metadata: PLEMetadata | None = None,
        *,
        embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = self.metadata if metadata is None else metadata
        if embedding is not None:
            emb = embedding
        elif self.embedding_lookup is not None:
            emb = self.embedding_lookup(residual, meta)
        else:
            emb = self.scratch.embedding

        key = self.key_projection(emb, output=self.scratch.key)
        val = self.value_projection(emb, output=self.scratch.value)
        res_2d = residual.view(self.tokens, self.residual_width)

        norm_k = _group_rmsnorm(
            key, self.module.norm_key.weight, float(self.module.norm_key.eps), self.hidden_size
        ).view(self.tokens, 4, self.hidden_size)
        norm_q = _group_rmsnorm(
            res_2d, self.module.norm_query.weight, float(self.module.norm_query.eps), self.hidden_size
        ).view(self.tokens, 4, self.hidden_size)

        # Exact Qwen3.8 PLE gate: signed sqrt(max(|dot / sqrt(H)|, 1e-6)) -> sigmoid.
        gate = (norm_k * norm_q).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * val.unsqueeze(1)).flatten(1)
        normalized = _group_rmsnorm(
            gated, self.module.norm_conv.weight, float(self.module.norm_conv.eps), self.hidden_size
        )

        live = (
            (self._token_rows >= meta.query_start_loc[:-1].view(1, -1))
            & (self._token_rows < meta.query_start_loc[1:].view(1, -1))
            & (self._sequence_rows < meta.num_seqs)
            & (meta.convolution_slots.view(1, -1) >= 0)
            & (self._token_rows < meta.num_tokens)
        ).any(dim=1, keepdim=True)
        self.scratch.gated.copy_(gated.masked_fill(~live, 0))
        self.scratch.normalized.copy_(normalized.masked_fill(~live, 0))
        convolved = self.convolution()
        return self.scratch.gated + convolved

    def add_to_residual(
        self,
        residual: torch.Tensor,
        metadata: PLEMetadata | None = None,
        *,
        embedding: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``residual + gated + convolved`` (the full Qwen3.8 PLE layer-1 update)."""
        contrib = self._compute_contribution(residual, metadata, embedding=embedding)
        res_2d = residual.view(self.tokens, self.residual_width)
        dst = self.scratch.output if output is None else output.view(self.tokens, self.residual_width)
        torch.add(res_2d, contrib, out=dst)
        return dst if output is None else output

    def __call__(
        self,
        residual: torch.Tensor,
        metadata: PLEMetadata | None = None,
        *,
        embedding: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``gated + convolved`` (or write into ``output`` if provided)."""
        contrib = self._compute_contribution(residual, metadata, embedding=embedding)
        if output is not None:
            output.view(self.tokens, self.residual_width).copy_(contrib)
            return output
        return contrib


__all__ = [
    "PLEMetadata",
    "PLEScratch",
    "PLETable",
    "PLE_LAYER_PREFIX",
    "PreparedPLE",
    "PreparedPLEConvolution",
    "ROWS_PER_PLANE",
    "TABLE_ROWS",
    "allocate_convolution_state",
    "resolve_ple_eos_token_id",
    "short_conv_out",
]
