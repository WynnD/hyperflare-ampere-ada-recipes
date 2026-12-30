# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-Flash-Next (qwen4_exp) EXL3 MUL1 checkpoint byte estimation and SM80/SM86/SM89 helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

EXL3_EXPERT_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
EXL3_DENSE_BITS: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)


def is_exl3_quantization(quant: object) -> bool:
    """Return whether a checkpoint ``quantization_config`` declares EXL3 weights."""
    return (
        isinstance(quant, Mapping)
        and str(quant.get("quant_method", "")).strip().lower() == "exl3"
    )


def exl3_bits_from_trellis(
    shape: tuple[int, ...],
    *,
    name: str = "trellis",
    allowed: tuple[int | float, ...] = EXL3_DENSE_BITS,
) -> int | float:
    """Validate and return canonical EXL3 MUL1 bitrate from a 3D int16 trellis shape."""
    if len(shape) != 3:
        raise ValueError(f"{name}: expected 3D EXL3 trellis shape, got {tuple(shape)}")
    last = int(shape[2])
    if last <= 0 or last % 8 != 0:
        raise ValueError(f"{name}: invalid EXL3 trellis width {last}; expected positive multiple of 8")
    half_bits = last // 8
    canonical: int | float = half_bits // 2 if half_bits % 2 == 0 else half_bits / 2.0
    if canonical not in allowed:
        raise ValueError(f"{name}: unsupported EXL3 bitrate {canonical}; expected one of {allowed}")
    return canonical

_SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class Qwen38EXL3Bytes:
    """Resident VRAM vs. host/CPU byte breakdown for a HF Qwen3.8-Flash-Next EXL3 checkpoint."""

    backbone_bytes: int
    draft_bytes: int
    vision_bytes: int
    ple_bytes: int
    embed_bytes: int
    total_stored_bytes: int
    stream_embed: bool = True
    vision_on_cpu: bool = True

    @property
    def device_bytes(self) -> int:
        total = self.backbone_bytes + self.draft_bytes
        if not self.stream_embed:
            total += self.embed_bytes
        if not self.vision_on_cpu:
            total += self.vision_bytes
        return total

    @property
    def mapped_host_bytes(self) -> int:
        return self.embed_bytes if self.stream_embed else 0

    @property
    def host_bytes(self) -> int:
        return self.ple_bytes + self.mapped_host_bytes


def validate_qwen38_exl3_config(raw_config: Mapping[str, Any]) -> None:
    """Validate that ``config.json`` is a Qwen4Exp EXL3 MUL1 checkpoint."""
    archs = raw_config.get("architectures") or ()
    if "Qwen4ExpForConditionalGeneration" not in archs and "Qwen4ExpForCausalLM" not in archs:
        raise ValueError(f"expected Qwen4Exp architecture, got {archs!r}")
    quant = raw_config.get("quantization_config")
    if not is_exl3_quantization(quant):
        raise ValueError("expected quantization_config with quant_method='exl3'")
    codebook = quant.get("codebook", "mul1")
    if not isinstance(codebook, str) or codebook.strip().lower() != "mul1":
        raise ValueError(f"unsupported EXL3 codebook {codebook!r}; expected 'mul1'")


def estimate_qwen38_exl3_bytes(
    snapshot_dir: Path,
    *,
    raw_config: Mapping[str, Any] | None = None,
    stream_embed: bool = True,
    vision_on_cpu: bool = True,
) -> Qwen38EXL3Bytes:
    """Compute exact VRAM vs. CPU/host byte breakdown from Qwen3.8-Flash-Next EXL3 safetensors headers."""
    root = Path(snapshot_dir)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"{root}: missing model.safetensors.index.json for EXL3 checkpoint")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index, Mapping):
        raise ValueError(f"{root}: model.safetensors.index.json must contain a JSON object")
    weight_map = index.get("weight_map")
    shards = sorted(set(weight_map.values())) if isinstance(weight_map, Mapping) and weight_map else []

    ple_external = root / "ngram_embedding.safetensors"
    ple_bytes = ple_external.stat().st_size if ple_external.is_file() else 0

    if shards and all((root / shard).is_file() for shard in shards):
        backbone_bytes = 0
        draft_bytes = 0
        vision_bytes = 0
        embed_bytes = 0
        total_stored = ple_bytes
        for shard in shards:
            shard_path = root / shard
            with shard_path.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hdr_len))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                itemsize = _SAFETENSORS_DTYPE_SIZES.get(meta["dtype"], 2)
                numel = 1
                for dim in meta["shape"]:
                    numel *= int(dim)
                nbytes = numel * itemsize
                total_stored += nbytes
                if name.endswith(".mul1"):
                    continue
                if name.endswith(".trellis") and ".mlp.experts." in name and len(meta["shape"]) == 3:
                    bits = meta["shape"][2] / 16.0
                    canonical = int(bits) if bits.is_integer() else bits
                    if canonical not in EXL3_EXPERT_BITS:
                        raise ValueError(
                            f"{name}: unsupported Qwen3.8 EXL3 expert bitrate {bits}; "
                            f"expected one of {EXL3_EXPERT_BITS}"
                        )
                if name.startswith("model.visual."):
                    vision_bytes += nbytes
                elif name.startswith("mtp."):
                    draft_bytes += nbytes
                elif ".ple.ple_embedding." in name:
                    ple_bytes += nbytes
                elif name == "model.language_model.embed_tokens.weight":
                    embed_bytes += nbytes
                else:
                    backbone_bytes += nbytes
        return Qwen38EXL3Bytes(
            backbone_bytes=backbone_bytes,
            draft_bytes=draft_bytes,
            vision_bytes=vision_bytes,
            ple_bytes=ple_bytes,
            embed_bytes=embed_bytes,
            total_stored_bytes=total_stored,
            stream_embed=stream_embed,
            vision_on_cpu=vision_on_cpu,
        )

    meta = index.get("metadata")
    total_size = meta.get("total_size") if isinstance(meta, Mapping) else None
    if not isinstance(total_size, int) or isinstance(total_size, bool) or total_size <= 0:
        raise ValueError(
            f"{root}: safetensors shards are not locally present and "
            "model.safetensors.index.json lacks a valid metadata.total_size"
        )
    if raw_config is None:
        cfg_path = root / "config.json"
        if cfg_path.is_file():
            raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    vision_bytes = 561_280_768 if (raw_config and raw_config.get("vision_config")) else 0
    has_dense_embed = isinstance(weight_map, Mapping) and (
        "model.language_model.embed_tokens.weight" in weight_map
    )
    embed_bytes = 1_271_398_400 if has_dense_embed else 0
    draft_bytes = (
        662_826_496
        if (isinstance(weight_map, Mapping) and any(k.startswith("mtp.") for k in weight_map))
        else 0
    )
    backbone_bytes = max(0, total_size - vision_bytes - embed_bytes - draft_bytes)
    return Qwen38EXL3Bytes(
        backbone_bytes=backbone_bytes,
        draft_bytes=draft_bytes,
        vision_bytes=vision_bytes,
        ple_bytes=ple_bytes,
        embed_bytes=embed_bytes,
        total_stored_bytes=total_size + ple_bytes,
        stream_embed=stream_embed,
        vision_on_cpu=vision_on_cpu,
    )


__all__ = [
    "Qwen38EXL3Bytes",
    "estimate_qwen38_exl3_bytes",
    "EXL3_DENSE_BITS",
    "EXL3_EXPERT_BITS",
    "exl3_bits_from_trellis",
    "is_exl3_quantization",
    "validate_qwen38_exl3_config",
]
