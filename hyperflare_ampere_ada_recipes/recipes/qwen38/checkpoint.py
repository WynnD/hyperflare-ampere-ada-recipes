# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-Flash-Next EXL3 MUL1 checkpoint validation before SM80/SM86/SM89 weight preparation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import MappingProxyType

from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    TensorMetadata,
    _inspect_indexed_checkpoint,
    _parse_json,
    _read_header,
)

from . import checkpoint_schema as qwen38
from .exl3 import (
    EXL3_DENSE_BITS,
    EXL3_EXPERT_BITS,
    exl3_bits_from_trellis,
    is_exl3_quantization,
)
from .geometry import QWEN38_GEOMETRY, QwenGeometry, geometry_for_config


def is_exl3_checkpoint(config: Mapping) -> bool:
    """Return True when config.json declares an EXL3 MUL1 quantization scheme."""
    return is_exl3_quantization(config.get("quantization_config"))


def _validate_exl3_config(config: Mapping, geometry: QwenGeometry) -> None:
    quant = config.get("quantization_config")
    if not isinstance(quant, Mapping):
        raise CheckpointError("missing quantization_config")
    codebook = quant.get("codebook", "mul1")
    if not isinstance(codebook, str) or codebook.strip().lower() != "mul1":
        raise CheckpointError(
            f"quantization_config.codebook: Qwen3.8 EXL3 supports the mul1 codebook only, got {codebook!r}"
        )
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise CheckpointError("missing text_config")
    for field, value in geometry.text_geometry.items():
        if field == "ple_embedding_dtype":
            continue
        if field == "mtp_num_hidden_layers":
            mtp_layers = text.get(field, 0)
            if type(mtp_layers) is not int or mtp_layers not in (0, 1):
                raise CheckpointError(
                    f"text_config.{field}: expected 0 or 1, got {mtp_layers!r}"
                )
            continue
        if text.get(field) != value:
            raise CheckpointError(
                f"text_config.{field}: expected {value!r}, got {text.get(field)!r}"
            )
    vision = config.get("vision_config")
    if vision is not None:
        if not isinstance(vision, dict):
            raise CheckpointError("vision_config: expected mapping")
        for field, value in geometry.vision_geometry.items():
            if vision.get(field) != value:
                raise CheckpointError(
                    f"vision_config.{field}: expected {value!r}, got {vision.get(field)!r}"
                )
    serving_context(text, geometry)
    expected_layers = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(geometry.num_hidden_layers)
    ]
    if text.get("layer_types") != expected_layers:
        raise CheckpointError(
            f"text_config.layer_types: expected {len(geometry.gdn_layers)} GDN and "
            f"{len(geometry.qsa_layers)} interleaved sparse-attention layers"
        )


def _validate_exl3_tensors(
    tensors: Mapping[str, TensorMetadata],
    geometry: QwenGeometry = QWEN38_GEOMETRY,
    *,
    require_ngram: bool = False,
) -> None:
    """Validate the required EXL3 MUL1 tensor inventory and trellis invariants."""

    def require(
        name: str,
        dtype: str | tuple[str, ...] | None = None,
        ndim: int | None = None,
    ) -> TensorMetadata:
        tensor = tensors.get(name)
        if tensor is None:
            raise CheckpointError(f"missing required EXL3 tensor: {name}")
        if dtype is not None:
            dtype_ok = tensor.dtype in dtype if isinstance(dtype, tuple) else tensor.dtype == dtype
            if not dtype_ok:
                raise CheckpointError(f"{name}: expected {dtype}, got {tensor.dtype}")
        if ndim is not None and len(tensor.shape) != ndim:
            raise CheckpointError(f"{name}: expected {ndim}D tensor, got shape {tensor.shape}")
        return tensor

    def require_linear(prefix: str) -> None:
        trellis_name = f"{prefix}.trellis"
        if trellis_name in tensors:
            trellis = require(trellis_name, "I16", 3)
            exl3_bits_from_trellis(trellis.shape, name=trellis_name, allowed=EXL3_DENSE_BITS)
            require(f"{prefix}.suh", "F16", 1)
            require(f"{prefix}.svh", "F16", 1)
        else:
            require(f"{prefix}.weight", ("BF16", "F16"), 2)

    def require_hc(prefix: str, *, has_inject: bool) -> None:
        require(f"{prefix}.hc_norm.weight", ("F32", "BF16", "F16"), 1)
        require(f"{prefix}.input_mix_weight_down.weight", ("BF16", "F16"), 2)
        require(f"{prefix}.input_mix_weight_up.weight", ("BF16", "F16"), 2)
        if has_inject:
            require(f"{prefix}.block_inject_weight.weight", ("BF16", "F16"), 2)

    def require_moe(prefix: str) -> None:
        require(f"{prefix}.gate.weight", ("BF16", "F16"), 2)
        require(f"{prefix}.shared_expert_gate.weight", ("BF16", "F16"), 2)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            require_linear(f"{prefix}.shared_expert.{proj}")
        experts = f"{prefix}.experts"
        for expert in range(geometry.num_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                base = f"{experts}.{expert}.{proj}"
                trellis = require(f"{base}.trellis", "I16", 3)
                exl3_bits_from_trellis(
                    trellis.shape, name=f"{base}.trellis", allowed=EXL3_EXPERT_BITS
                )
                require(f"{base}.suh", "F16", 1)
                require(f"{base}.svh", "F16", 1)

    embed = f"{qwen38.TEXT_PREFIX}.embed_tokens"
    if f"{embed}.trellis" in tensors:
        require(f"{embed}.trellis", "I16", 2)
        signs = require(f"{embed}.signs", "F16", 2)
        if signs.shape[1] != 256:
            raise CheckpointError(f"{embed}.signs: expected width 256, got {signs.shape}")
        if tensors[f"{embed}.trellis"].shape[1] % signs.shape[0]:
            raise CheckpointError(
                f"{embed}.trellis: row width is not divisible by {signs.shape[0]} groups"
            )
    else:
        require(f"{embed}.weight", ("BF16", "F16"), 2)

    require_linear("lm_head")
    if "lm_head.trellis" in tensors:
        require("lm_head.mul1")
    require_hc(f"{qwen38.TEXT_PREFIX}.hyper_connection_mixer", has_inject=False)

    for layer in range(geometry.num_hidden_layers):
        prefix = f"{qwen38.TEXT_PREFIX}.layers.{layer}"
        require_hc(f"{prefix}.attn_hyper_connection", has_inject=True)
        require_hc(f"{prefix}.mlp_hyper_connection", has_inject=True)
        if layer % 4 == 3:
            ap = f"{prefix}.self_attn"
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                require_linear(f"{ap}.{proj}")
            require(f"{ap}.indexer.index_qk_proj.weight", ("BF16", "F16"), 2)
            require(f"{ap}.q_norm.weight", ("BF16", "F16", "F32"), 1)
            require(f"{ap}.k_norm.weight", ("BF16", "F16", "F32"), 1)
            require(f"{ap}.indexer.q_layernorm.weight", ("BF16", "F16", "F32"), 1)
            require(f"{ap}.indexer.k_layernorm.weight", ("BF16", "F16", "F32"), 1)
        else:
            ap = f"{prefix}.linear_attn"
            for proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
                require_linear(f"{ap}.{proj}")
            require(f"{ap}.in_proj_a.weight", ("BF16", "F16"), 2)
            require(f"{ap}.in_proj_b.weight", ("BF16", "F16"), 2)
            require(f"{ap}.conv1d.weight", ("BF16", "F16"), 3)
            require(f"{ap}.A_log", ("F32", "BF16", "F16"), 1)
            require(f"{ap}.dt_bias", ("BF16", "F16", "F32"), 1)
            require(f"{ap}.norm.weight", ("BF16", "F16", "F32"), 1)
        require_moe(f"{prefix}.mlp")

    ple_prefix = f"{qwen38.TEXT_PREFIX}.layers.1.ple"
    has_ple_layer = f"{ple_prefix}.conv1d.weight" in tensors
    if require_ngram or has_ple_layer:
        require(f"{ple_prefix}.conv1d.weight", ("BF16", "F16"), 3)
        require(f"{ple_prefix}.key_proj.weight", ("BF16", "F16"), 2)
        require(f"{ple_prefix}.value_proj.weight", ("BF16", "F16"), 2)
        for norm in ("norm_key", "norm_query", "norm_conv"):
            require(f"{ple_prefix}.{norm}.weight", ("F32", "BF16", "F16"), 1)
        ngram = f"{qwen38.PLE_PREFIX}.ngram_embedding"
        require(f"{ngram}.head_vocab_sizes", ("I64", "I32"), 1)
        require(f"{ngram}.head_offsets", ("I64", "I32"), 1)
        require(f"{ngram}.layer_multipliers", ("I64", "I32"))
        head_bias = require(f"{ngram}.head_bias", "F16", 2)
        if tuple(head_bias.shape) != (16, geometry.ple_embedding_width):
            raise CheckpointError(
                f"{ngram}.head_bias: expected shape (16, {geometry.ple_embedding_width}), got {head_bias.shape}"
            )
        for shard in range(geometry.ple_table_planes):
            name = f"{ngram}.shard_{shard}.trellis"
            trellis = require(name, "I16", 2)
            if trellis.shape[1] != 41:
                raise CheckpointError(
                    f"{name}: expected row width 41 int16 words, got {trellis.shape}"
                )

    if any(k.startswith("mtp.") for k in tensors):
        require("mtp.pre_fc_norm_embedding.weight", ("BF16", "F16", "F32"), 1)
        require("mtp.pre_fc_norm_hidden.weight", ("BF16", "F16", "F32"), 1)
        require("mtp.fc_embedding.weight", ("BF16", "F16"), 2)
        require("mtp.fc_hidden.weight", ("BF16", "F16"), 2)
        require_hc("mtp.hyper_connection_mixer", has_inject=False)
        require_hc("mtp.layers.0.attn_hyper_connection", has_inject=True)
        require_hc("mtp.layers.0.mlp_hyper_connection", has_inject=True)
        mtp_attn = "mtp.layers.0.self_attn"
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            require_linear(f"{mtp_attn}.{proj}")
        require(f"{mtp_attn}.indexer.index_qk_proj.weight", ("BF16", "F16"), 2)
        require(f"{mtp_attn}.q_norm.weight", ("BF16", "F16", "F32"), 1)
        require(f"{mtp_attn}.k_norm.weight", ("BF16", "F16", "F32"), 1)
        require(f"{mtp_attn}.indexer.q_layernorm.weight", ("BF16", "F16", "F32"), 1)
        require(f"{mtp_attn}.indexer.k_layernorm.weight", ("BF16", "F16", "F32"), 1)
        require_moe("mtp.layers.0.mlp")


def frontend_asset_path(snapshot: Path, name: str) -> Path:
    """Resolve a frontend asset from the snapshot root or its tokenizer-compat subdirectory."""
    direct = snapshot / name
    if direct.exists():
        return direct
    compat = snapshot / "tokenizer-compat" / name
    if compat.exists():
        return compat
    return direct


@dataclass(frozen=True, slots=True)
class CheckpointManifest(IndexedCheckpoint):
    metadata_sha256: Mapping[str, str]
    headers_sha256: str
    generation_config: Mapping
    geometry: QwenGeometry = QWEN38_GEOMETRY
    quantized_layers: Mapping[str, Mapping[str, object]] | None = None
    strict_frontend_hashes: bool | None = None

    def to_dict(self) -> dict:
        geometry = self.geometry
        quantized = (
            self.quantized_layers
            if self.quantized_layers is not None
            else {"__exl3__": {"quant_algo": "EXL3", "codebook": "mul1"}}
        )
        sizes = Counter()
        counts = Counter()
        for tensor in self.tensors.values():
            sizes[tensor.component] += tensor.nbytes
            counts[tensor.component] += 1
        gpu_bytes = sum(sizes[key] for key in ("decoder_experts", "decoder_other", "vision"))
        frontend_assets = {
            name: {
                "path": str(frontend_asset_path(self.snapshot, name)),
                "sha256": self.metadata_sha256[name],
            }
            for name in qwen38.FRONTEND_SHA256
            if name in self.metadata_sha256
        }
        return {
            "model_id": self.snapshot.name,
            "architecture": geometry.architecture,
            "snapshot": str(self.snapshot),
            "validation": {
                "tensor_payloads_read": False,
                "tensor_payloads_verified": False,
                "checks": [
                    "config",
                    "generation_config",
                    "quantization_map",
                    "tensor_names",
                    "shapes",
                    "dtypes",
                    "file_ranges",
                    "index_coverage",
                    "header_fingerprints",
                    "frontend_asset_fingerprints",
                ],
                "unverified": [
                    "tensor_values",
                    "scale_values",
                    "ple_hash_constants",
                    "inference_correctness",
                ],
            },
            "metadata_sha256": dict(self.metadata_sha256),
            "frontend_assets": frontend_assets,
            "headers_sha256": self.headers_sha256,
            "tensor_count": len(self.tensors),
            "shard_count": len(self.shards),
            "payload_bytes": sum(sizes.values()),
            "gpu_stored_bytes": gpu_bytes,
            "ngram_stored_bytes": sizes["ple_tables"],
            "excluded_stored_bytes": sizes["mtp"],
            "components": {
                key: {"tensor_count": counts[key], "stored_bytes": sizes[key]}
                for key in sorted(sizes)
            },
            "geometry": {
                "text": dict(geometry.text_geometry),
                "vision": dict(geometry.vision_geometry),
                "gdn_layers": list(geometry.gdn_layers),
                "sparse_attention_layers": list(geometry.qsa_layers),
            },
            "quantization": {
                "module_counts": dict(
                    Counter(entry["quant_algo"] for entry in quantized.values())
                ),
            },
            "ple": {
                "prefix": qwen38.PLE_PREFIX,
                "table_planes": geometry.ple_table_planes,
                "rows_per_plane": geometry.ple_rows_per_plane,
                "logical_embedding_width": geometry.ple_embedding_width,
            },
            "generation_config": dict(self.generation_config),
            "shards": [
                {
                    "path": shard.path,
                    "file_size": shard.file_size,
                    "header_size": shard.header_size,
                    "header_sha256": shard.header_sha256,
                    "tensor_count": shard.tensor_count,
                }
                for shard in self.shards
            ],
        }


def serving_context(text: dict, geometry: QwenGeometry = QWEN38_GEOMETRY) -> int:
    """The context a text configuration's rotary parameters serve: native, or YaRN `factor` times native."""
    native = geometry.max_position_embeddings
    rope = text.get("rope_parameters")
    if not isinstance(rope, dict):
        raise CheckpointError("text_config.rope_parameters: missing")
    for field, value in qwen38.ROPE_GEOMETRY.items():
        if rope.get(field) != value:
            raise CheckpointError(
                f"text_config.rope_parameters.{field}: expected {value!r}, got {rope.get(field)!r}"
            )
    kind = rope.get("rope_type")
    scaling = set(rope) - set(qwen38.ROPE_GEOMETRY) - {"rope_type"}
    if kind == "default":
        if scaling:
            raise CheckpointError(
                f"text_config.rope_parameters.{min(scaling)}: not a default rope parameter"
            )
        return native
    if kind != "yarn":
        raise CheckpointError(
            f"text_config.rope_parameters.rope_type: expected 'default' or 'yarn', got {kind!r}"
        )
    if scaling - qwen38.YARN_KEYS:
        raise CheckpointError(
            f"text_config.rope_parameters.{min(scaling - qwen38.YARN_KEYS)}: not a YaRN rope parameter"
        )
    if rope.get("original_max_position_embeddings") != native:
        raise CheckpointError(
            "text_config.rope_parameters.original_max_position_embeddings: expected "
            f"{native!r}, got {rope.get('original_max_position_embeddings')!r}"
        )
    factor = rope.get("factor")
    context = factor * native if type(factor) in (int, float) and math.isfinite(factor) else 0
    if context != int(context) or context % 64 or not native < context <= qwen38.MAX_SCALED_CONTEXT:
        raise CheckpointError(
            f"text_config.rope_parameters.factor: {factor!r} must extend {native:,} tokens to a 64-aligned"
            f" context of at most {qwen38.MAX_SCALED_CONTEXT:,}"
        )
    return int(context)


def _validate_config_and_quantization(config: dict) -> tuple[QwenGeometry, dict[str, dict]]:
    try:
        geometry = geometry_for_config(config)
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc
    if not is_exl3_checkpoint(config):
        raise CheckpointError(
            "Qwen3.8 Ampere/Ada recipe supports EXL3 MUL1 checkpoints only "
            "(quantization_config.quant_method='exl3', codebook='mul1')"
        )
    _validate_exl3_config(config, geometry)
    return geometry, {"__exl3__": {"quant_algo": "EXL3", "codebook": "mul1"}}


def _validate_config(config: dict) -> QwenGeometry:
    return _validate_config_and_quantization(config)[0]


def _inspect_frontend_assets(
    snapshot: Path,
    geometry: QwenGeometry = QWEN38_GEOMETRY,
    *,
    strict_frontend_hashes: bool = False,
) -> dict[str, str]:
    del geometry
    fingerprints: dict[str, str] = {}
    for name in qwen38.REQUIRED_TEXT_FRONTEND_FILES:
        path = snapshot / name if strict_frontend_hashes else frontend_asset_path(snapshot, name)
        if not path.is_file():
            raise CheckpointError(f"missing required frontend asset: {name}")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if strict_frontend_hashes and digest != qwen38.FRONTEND_SHA256[name]:
            raise CheckpointError(f"{name}: SHA256 does not match pinned frontend asset")
        fingerprints[name] = digest
    for name in qwen38.OPTIONAL_FRONTEND_FILES:
        path = snapshot / name if strict_frontend_hashes else frontend_asset_path(snapshot, name)
        if path.is_file():
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            fingerprints[name] = digest
    return fingerprints


def inspect_qwen38_checkpoint(snapshot: str | Path) -> CheckpointManifest:
    """Validate EXL3 MUL1 Qwen3.8 geometry, frontend assets, and shard headers without reading payloads."""
    snapshot = Path(snapshot).expanduser().absolute()
    metadata: dict[str, str] = {}

    def read_json(name: str):
        raw = (snapshot / name).read_bytes()
        metadata[name] = hashlib.sha256(raw).hexdigest()
        return _parse_json(raw, name)

    config = read_json("config.json")
    geometry, quantized = _validate_config_and_quantization(config)
    metadata.update(
        _inspect_frontend_assets(snapshot, geometry, strict_frontend_hashes=False)
    )
    index = read_json("model.safetensors.index.json")
    generation = read_json("generation_config.json")
    indexed = _inspect_indexed_checkpoint(snapshot, index)
    tensors = dict(indexed.tensors)
    shards = list(indexed.shards)
    ngram_path = snapshot / "ngram_embedding.safetensors"
    require_ngram = ngram_path.is_file()
    if require_ngram:
        ngram_shard, ngram_tensors = _read_header(ngram_path, "ngram_embedding.safetensors")
        duplicate = tensors.keys() & ngram_tensors.keys()
        if duplicate:
            raise CheckpointError(f"duplicate tensor across shards: {min(duplicate)}")
        tensors.update(ngram_tensors)
        shards.append(ngram_shard)
    tensors_view = MappingProxyType(tensors)
    shards_tuple = tuple(shards)
    _validate_exl3_tensors(tensors_view, geometry, require_ngram=require_ngram)
    header_digest = hashlib.sha256()
    for shard in shards_tuple:
        header_digest.update(shard.path.encode() + b"\0" + bytes.fromhex(shard.header_sha256))
    return CheckpointManifest(
        snapshot,
        tensors_view,
        shards_tuple,
        MappingProxyType(metadata),
        header_digest.hexdigest(),
        MappingProxyType(generation),
        geometry,
        quantized_layers=MappingProxyType(quantized),
        strict_frontend_hashes=False,
    )
