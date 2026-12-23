# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe routed MoE components for Ampere (SM80/SM86) and Ada (SM89).

Provides reusable routed-expert execution backed by ``humming-kernels``
(``GemmType.INDEXED``) for Ampere (W4A16/W8A16/W8A8/W4A8/MXFP4/NVFP4) and Ada
(plus native FP8 E4M3/E5M2) checkpoints, alongside an unquantized BF16/FP16
cuBLAS path and a GPU-side Triton token-to-expert routing packer that operates
with zero host synchronization and skips inactive rows cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import triton
import triton.language as tl

from .capabilities import require_ampere_or_ada
from .linear import _normalize_humming_schemas_and_tensors

_DENSE_DTYPES = (torch.bfloat16, torch.float16)
_DEFAULT_MOE_LOCK_ELEMENTS = 131_072


def max_padded_moe_tokens(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    block_size: int,
) -> int:
    """Return the fixed worst-case padded M dimension for block-aligned routed MoE."""
    if num_tokens <= 0 or top_k <= 0 or num_experts <= 0 or block_size <= 0:
        raise ValueError(
            "num_tokens, top_k, num_experts, and block_size must all be positive integers"
        )
    raw = num_tokens * top_k + num_experts * (block_size - 1)
    return ((raw + block_size - 1) // block_size) * block_size


@dataclass(frozen=True)
class MoERoutingReference:
    """CPU reference output matching Humming's ``GemmType.INDEXED`` routing contract."""

    sorted_ids: tuple[int, ...]
    expert_ids: tuple[int, ...]
    num_tokens_padded: int


def align_moe_routes_reference(
    topk_ids: Sequence[Sequence[int]],
    *,
    num_experts: int,
    block_size: int,
) -> MoERoutingReference:
    """Pure-Python reference for GPU-side MoE route alignment.

    Valid routes ``0 <= eid < num_experts`` are grouped by expert in stable
    token-slot order and padded per expert to a multiple of ``block_size`` with
    the sentinel ``num_tokens * top_k``. Out-of-range or negative ``eid``
    entries (inactive rows) are ignored and contribute zero padded blocks.
    """
    if num_experts <= 0 or block_size <= 0:
        raise ValueError("num_experts and block_size must be positive integers")
    num_tokens = len(topk_ids)
    if num_tokens == 0:
        return MoERoutingReference(sorted_ids=(), expert_ids=(), num_tokens_padded=0)
    top_k = len(topk_ids[0])
    if top_k <= 0 or any(len(row) != top_k for row in topk_ids):
        raise ValueError("topk_ids must be a non-empty rectangular [num_tokens, top_k] table")

    total_slots = num_tokens * top_k
    max_padded = max_padded_moe_tokens(
        num_tokens=num_tokens,
        top_k=top_k,
        num_experts=num_experts,
        block_size=block_size,
    )
    buckets: list[list[int]] = [[] for _ in range(num_experts)]
    for t, row in enumerate(topk_ids):
        for k, raw_eid in enumerate(row):
            eid = int(raw_eid)
            if 0 <= eid < num_experts:
                buckets[eid].append(t * top_k + k)

    sorted_ids = [total_slots] * max_padded
    expert_ids = [0] * (max_padded // block_size)
    cursor = 0
    block_cursor = 0
    for eid in range(num_experts):
        entries = buckets[eid]
        if not entries:
            continue
        blocks = (len(entries) + block_size - 1) // block_size
        for i, flat_slot in enumerate(entries):
            sorted_ids[cursor + i] = flat_slot
        for _ in range(blocks):
            expert_ids[block_cursor] = eid
            block_cursor += 1
        cursor += blocks * block_size

    return MoERoutingReference(
        sorted_ids=tuple(sorted_ids),
        expert_ids=tuple(expert_ids),
        num_tokens_padded=cursor,
    )


@triton.jit
def _align_moe_routes_kernel(
    topk_ptr,
    counts_ptr,
    offsets_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_padded_ptr,
    TOTAL_SLOTS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_PADDED: tl.constexpr,
):
    # Single-CTA deterministic router packer with zero host synchronization.
    for e in range(NUM_EXPERTS):
        tl.store(counts_ptr + e, 0)

    for s in range(TOTAL_SLOTS):
        eid = tl.load(topk_ptr + s)
        if (eid >= 0) & (eid < NUM_EXPERTS):
            prev = tl.load(counts_ptr + eid)
            tl.store(counts_ptr + eid, prev + 1)

    for i in range(MAX_PADDED):
        tl.store(sorted_ids_ptr + i, TOTAL_SLOTS)

    cursor = 0
    block_cursor = 0
    for e in range(NUM_EXPERTS):
        cnt = tl.load(counts_ptr + e)
        tl.store(offsets_ptr + e, cursor)
        if cnt > 0:
            blocks = (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE
            for _ in range(blocks):
                tl.store(expert_ids_ptr + block_cursor, e)
                block_cursor += 1
            cursor += blocks * BLOCK_SIZE

    tl.store(num_tokens_padded_ptr, cursor)

    for s in range(TOTAL_SLOTS):
        eid = tl.load(topk_ptr + s)
        if (eid >= 0) & (eid < NUM_EXPERTS):
            pos = tl.load(offsets_ptr + eid)
            tl.store(sorted_ids_ptr + pos, s)
            tl.store(offsets_ptr + eid, pos + 1)


class MoERoutingScratch:
    """Fixed-address persistent scratch buffers for CUDA-graph-safe MoE route packing."""

    def __init__(
        self,
        *,
        num_tokens: int,
        top_k: int,
        num_experts: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        from ignition.preparation.persistent import persistent_empty

        self.num_tokens = int(num_tokens)
        self.top_k = int(top_k)
        self.num_experts = int(num_experts)
        self.block_size = int(block_size)
        self.max_padded = max_padded_moe_tokens(
            num_tokens=self.num_tokens,
            top_k=self.top_k,
            num_experts=self.num_experts,
            block_size=self.block_size,
        )
        self.device = torch.device(device)
        if self.device.type == "cuda":
            self.sorted_ids = persistent_empty((self.max_padded,), torch.int32, self.device)
            self.expert_ids = persistent_empty((self.max_padded // self.block_size,), torch.int32, self.device)
            self.num_tokens_padded = persistent_empty((), torch.int32, self.device)
            self._counts = persistent_empty((self.num_experts,), torch.int32, self.device)
            self._offsets = persistent_empty((self.num_experts,), torch.int32, self.device)
        else:
            self.sorted_ids = torch.empty((self.max_padded,), dtype=torch.int32, device=self.device)
            self.expert_ids = torch.empty((self.max_padded // self.block_size,), dtype=torch.int32, device=self.device)
            self.num_tokens_padded = torch.empty((), dtype=torch.int32, device=self.device)
            self._counts = torch.empty((self.num_experts,), dtype=torch.int32, device=self.device)
            self._offsets = torch.empty((self.num_experts,), dtype=torch.int32, device=self.device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.sorted_ids, self.expert_ids, self.num_tokens_padded, self._counts, self._offsets)

    def pack(self, topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack ``[num_tokens, top_k]`` int32 expert indices on GPU without host sync."""
        if topk_ids.ndim != 2 or tuple(topk_ids.shape) != (self.num_tokens, self.top_k):
            raise ValueError(
                f"MoERoutingScratch expected topk_ids shape ({self.num_tokens}, {self.top_k}), "
                f"got {tuple(topk_ids.shape)}"
            )
        if topk_ids.dtype != torch.int32 or topk_ids.device != self.device:
            raise ValueError(
                f"MoERoutingScratch expected int32 tensor on {self.device}, "
                f"got ({topk_ids.dtype}, {topk_ids.device})"
            )
        flat = topk_ids.contiguous().view(-1)
        torch.library.wrap_triton(_align_moe_routes_kernel)[(1,)](
            flat,
            self._counts,
            self._offsets,
            self.sorted_ids,
            self.expert_ids,
            self.num_tokens_padded,
            TOTAL_SLOTS=self.num_tokens * self.top_k,
            NUM_EXPERTS=self.num_experts,
            BLOCK_SIZE=self.block_size,
            MAX_PADDED=self.max_padded,
            num_warps=1,
        )
        return self.sorted_ids, self.expert_ids, self.num_tokens_padded


def resolve_indexed_block_m(tuning_config: dict[str, Any] | list[Any], *, shape_m: int) -> int:
    """Resolve Humming's ``block_shape[0]`` for a given ``shape_m`` from a tuning config."""
    if shape_m <= 0:
        raise ValueError(f"shape_m must be positive, got {shape_m}")
    if isinstance(tuning_config, dict):
        block_shape = tuning_config.get("block_shape")
        if not block_shape or int(block_shape[0]) <= 0:
            raise ValueError(f"tuning_config missing valid block_shape: {tuning_config!r}")
        return int(block_shape[0])
    if isinstance(tuning_config, list):
        for interval in tuning_config:
            lo, hi, cfg = interval
            if int(lo) < shape_m <= int(hi):
                return int(cfg["block_shape"][0])
        if tuning_config:
            return int(tuning_config[-1][2]["block_shape"][0])
    raise ValueError(f"could not resolve block_m from tuning_config {tuning_config!r}")


@dataclass(frozen=True)
class DenseMoEWeight:
    """Unquantized BF16/FP16 routed expert weight ``[num_experts, out_features, in_features]``."""

    weight: torch.Tensor
    bias: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.weight.ndim != 3:
            raise ValueError(
                f"DenseMoEWeight expects 3D [num_experts, out, in] weight, got {tuple(self.weight.shape)}"
            )
        if self.weight.dtype not in _DENSE_DTYPES:
            raise ValueError(f"DenseMoEWeight expects dtype in {_DENSE_DTYPES}, got {self.weight.dtype}")
        if any(dim <= 0 for dim in self.weight.shape):
            raise ValueError(f"DenseMoEWeight dimensions must be positive, got {tuple(self.weight.shape)}")
        if self.bias is not None:
            expected_bias = (self.weight.shape[0], self.weight.shape[1])
            if tuple(self.bias.shape) != expected_bias or self.bias.dtype != self.weight.dtype:
                raise ValueError(
                    f"DenseMoEWeight bias must match ({expected_bias}, {self.weight.dtype})"
                )

    @property
    def num_experts(self) -> int:
        return int(self.weight.shape[0])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[2])

    @property
    def dtype(self) -> torch.dtype:
        return self.weight.dtype


@dataclass(frozen=True)
class HummingMoEWeight:
    """Quantized routed-expert checkpoint tensors and schema targeting ``humming-kernels``."""

    num_experts: int
    shape_n: int
    shape_k: int
    weight: torch.Tensor
    weight_scale: torch.Tensor
    weight_schema: Any
    input_schema: Any | None = None
    weight_scale_2: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    input_scale: torch.Tensor | None = None
    input_scale_2: torch.Tensor | None = None
    torch_dtype: torch.dtype = torch.bfloat16
    pad_n_to_multiple: int = 1
    pad_k_to_multiple: int = 1
    hadamard_block_size: int | None = None
    already_transformed: bool = False

    def __post_init__(self) -> None:
        if self.num_experts <= 0 or self.shape_n <= 0 or self.shape_k <= 0:
            raise ValueError(
                f"HummingMoEWeight requires positive (num_experts, shape_n, shape_k), "
                f"got ({self.num_experts}, {self.shape_n}, {self.shape_k})"
            )
        if self.torch_dtype not in _DENSE_DTYPES:
            raise ValueError(
                f"HummingMoEWeight torch_dtype must be in {_DENSE_DTYPES}, got {self.torch_dtype}"
            )
        if self.pad_n_to_multiple <= 0 or self.pad_k_to_multiple <= 0:
            raise ValueError("pad_n_to_multiple and pad_k_to_multiple must be positive integers")

    def raw_tensors(self) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {
            "weight": self.weight,
            "weight_scale": self.weight_scale,
        }
        for name in ("weight_scale_2", "zero_point", "bias", "input_scale", "input_scale_2"):
            value = getattr(self, name)
            if value is not None:
                tensors[name] = value
        return tensors


class PreparedDenseMoE:
    """Unquantized BF16/FP16 routed expert GEMM with inactive-row zeroing and caller-owned output."""

    def __init__(self, weight: DenseMoEWeight, *, persist: bool = True) -> None:
        if not isinstance(weight, DenseMoEWeight):
            raise TypeError(f"expected DenseMoEWeight, got {type(weight).__name__}")
        self.num_experts = weight.num_experts
        self.out_features = weight.out_features
        self.in_features = weight.in_features
        self.dtype = weight.dtype
        self.device = weight.weight.device
        if self.device.type == "cuda":
            require_ampere_or_ada(
                torch.cuda.get_device_capability(self.device),
                context="PreparedDenseMoE",
            )
        w = weight.weight.detach().contiguous()
        b = None if weight.bias is None else weight.bias.detach().contiguous()
        if persist and self.device.type == "cuda":
            from ignition.preparation.persistent import persistent_copy

            self.weight = persistent_copy(w)
            self.bias = None if b is None else persistent_copy(b)
        else:
            self.weight = w
            self.bias = b

    def __call__(
        self,
        source: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``[num_tokens, in_features]`` or ``[num_tokens, top_k, in_features]`` per route."""
        if topk_ids.ndim != 2:
            raise ValueError(f"PreparedDenseMoE expects 2D topk_ids [num_tokens, top_k], got {tuple(topk_ids.shape)}")
        num_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        if source.ndim == 2:
            if tuple(source.shape) != (num_tokens, self.in_features):
                raise ValueError("2D source must have shape [num_tokens, in_features]")
            x_expanded = source.unsqueeze(1).expand(num_tokens, top_k, self.in_features)
        elif source.ndim == 3:
            if tuple(source.shape) != (num_tokens, top_k, self.in_features):
                raise ValueError("3D source must have shape [num_tokens, top_k, in_features]")
            x_expanded = source
        else:
            raise ValueError(f"PreparedDenseMoE expects 2D or 3D source, got {source.ndim}D")

        if source.dtype != self.dtype or source.device != self.device:
            raise ValueError(
                f"PreparedDenseMoE expected ({self.dtype}, {self.device}), got ({source.dtype}, {source.device})"
            )
        expected_shape = (num_tokens, top_k, self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(f"PreparedDenseMoE output must match ({expected_shape}, {self.dtype}, {self.device})")
            out = output
        if num_tokens == 0 or top_k == 0:
            return out

        valid = (topk_ids >= 0) & (topk_ids < self.num_experts)
        safe_ids = topk_ids.clamp(0, self.num_experts - 1).long().reshape(-1)
        w_sel = self.weight.index_select(0, safe_ids)
        x_flat = x_expanded.reshape(-1, 1, self.in_features)
        y = torch.bmm(x_flat, w_sel.transpose(1, 2)).squeeze(1)
        if self.bias is not None:
            y = y + self.bias.index_select(0, safe_ids)
        y = y.view(num_tokens, top_k, self.out_features)
        y = torch.where(valid.unsqueeze(-1), y, torch.zeros_like(y))
        out.copy_(y)
        return out


class PreparedHummingMoE:
    """CUDA-graph-safe ``humming-kernels`` routed expert GEMM (``GemmType.INDEXED``) for SM8x."""

    def __init__(
        self,
        weight: HummingMoEWeight,
        *,
        max_tokens: int,
        top_k: int,
        device: torch.device | None = None,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        tuning_config: dict[str, Any] | None = None,
        locks: torch.Tensor | None = None,
        lock_elements: int = _DEFAULT_MOE_LOCK_ELEMENTS,
        warmup: bool = True,
    ) -> None:
        from humming.config import ComputeConfig, GemmType
        from humming.kernel.humming import HummingKernel
        from humming.tune import get_heuristics_class
        from ignition.preparation.persistent import persistent_copy, persistent_empty

        if not isinstance(weight, HummingMoEWeight):
            raise TypeError(f"expected HummingMoEWeight, got {type(weight).__name__}")
        if max_tokens <= 0 or top_k <= 0:
            raise ValueError("max_tokens and top_k must be positive integers")

        target_device = torch.device(weight.weight.device if device is None else device)
        if target_device.type != "cuda":
            raise ValueError(f"PreparedHummingMoE requires a CUDA device, got {target_device}")
        capability = require_ampere_or_ada(
            torch.cuda.get_device_capability(target_device),
            context="PreparedHummingMoE",
        )
        raw_tensors = {
            k: v.to(device=target_device) for k, v in weight.raw_tensors().items()
        }
        layer_config, transformed = _normalize_humming_schemas_and_tensors(
            shape_n=weight.shape_n,
            shape_k=weight.shape_k,
            weight_schema=weight.weight_schema,
            input_schema=weight.input_schema,
            raw_tensors=raw_tensors,
            num_experts=weight.num_experts,
            pad_n_to_multiple=weight.pad_n_to_multiple,
            pad_k_to_multiple=weight.pad_k_to_multiple,
            has_bias=weight.bias is not None,
            torch_dtype=weight.torch_dtype,
            device=target_device,
            capability=capability,
            already_transformed=weight.already_transformed,
            context="PreparedHummingMoE",
        )

        self.device = target_device
        self.capability = capability
        self.num_experts = int(weight.num_experts)
        self.in_features = int(weight.shape_k)
        self.out_features = int(weight.shape_n)
        self.max_tokens = int(max_tokens)
        self.top_k = int(top_k)
        self.dtype = weight.torch_dtype
        self.hadamard_block_size = weight.hadamard_block_size
        self.layer_config = layer_config
        self.layer_config_str = layer_config.to_str()

        self.weight = persistent_copy(transformed["weight"].contiguous())
        self.weight_scale = persistent_copy(transformed["weight_scale"].contiguous())
        self.weight_scale_2 = (
            None if transformed.get("weight_scale_2") is None
            else persistent_copy(transformed["weight_scale_2"].contiguous())
        )
        self.zero_point = (
            None if transformed.get("zero_point") is None
            else persistent_copy(transformed["zero_point"].contiguous())
        )
        self.bias = (
            None if transformed.get("bias") is None
            else persistent_copy(transformed["bias"].contiguous())
        )
        self.input_scale = (
            None if transformed.get("input_scale") is None
            else persistent_copy(transformed["input_scale"].contiguous())
        )
        self.input_scale_2 = (
            None if transformed.get("input_scale_2") is None
            else persistent_copy(transformed["input_scale_2"].contiguous())
        )

        compute_cfg = ComputeConfig(
            use_f16_accum=bool(use_f16_accum),
            use_batch_invariant=bool(use_batch_invariant),
            use_m_major_input_scale=bool(use_m_major_input_scale),
            gemm_type=GemmType.INDEXED,
        )
        self.compute_config = compute_cfg
        self.compute_config_str = compute_cfg.to_str()
        self.use_m_major_input_scale = bool(use_m_major_input_scale)

        # Pin a single SM8x tuning config for this fixed captured shape so
        # MoERoutingScratch's block_m matches the compiled cubin unconditionally.
        if tuning_config is None:
            heuristics = get_heuristics_class(target_device)
            resolved_tuning = heuristics.get_config(
                layer_config=layer_config,
                shape_m=max_tokens * top_k,
                use_f16_accum=compute_cfg.use_f16_accum,
                use_batch_invariant=compute_cfg.use_batch_invariant,
                gemm_type=GemmType.INDEXED,
                use_m_major_input_scale=compute_cfg.use_m_major_input_scale,
            )
        else:
            resolved_tuning = dict(tuning_config)
        self.tuning_config = resolved_tuning
        self.block_size_m = resolve_indexed_block_m(resolved_tuning, shape_m=max_tokens * top_k)
        self._prepared_configs = HummingKernel.prepare_kernels(
            self.layer_config_str,
            self.compute_config_str,
            resolved_tuning,
            device=target_device,
        )

        if locks is not None:
            if locks.dtype != torch.int32 or locks.device != target_device:
                raise ValueError("PreparedHummingMoE locks must be an int32 tensor on the target CUDA device")
            self.locks = locks
            self._owns_locks = False
        else:
            if lock_elements <= 0:
                raise ValueError("lock_elements must be positive")
            self.locks = persistent_empty((lock_elements,), torch.int32, target_device)
            self.locks.zero_()
            self._owns_locks = True

        if warmup:
            routing = MoERoutingScratch(
                num_tokens=max_tokens,
                top_k=top_k,
                num_experts=self.num_experts,
                block_size=self.block_size_m,
                device=target_device,
            )
            warm_topk = torch.zeros((max_tokens, top_k), dtype=torch.int32, device=target_device)
            sorted_ids, expert_ids, num_padded = routing.pack(warm_topk)
            x_warm = torch.zeros((max_tokens, self.in_features), dtype=self.dtype, device=target_device)
            o_warm = torch.zeros((max_tokens * top_k, self.out_features), dtype=self.dtype, device=target_device)
            self(
                x_warm,
                sorted_ids=sorted_ids,
                expert_ids=expert_ids,
                num_tokens_padded=num_padded,
                top_k=top_k,
                output=o_warm,
            )
            torch.cuda.synchronize(target_device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.locks,) if self._owns_locks else ()

    def __call__(
        self,
        source: torch.Tensor,
        *,
        sorted_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_padded: torch.Tensor,
        top_k: int | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute indexed MoE GEMM into ``[source.shape[0] * effective_top_k, out_features]``."""
        from humming.forward import may_process_input
        from humming.ops.launcher import launch_kernel

        effective_top_k = self.top_k if top_k is None else int(top_k)
        if effective_top_k <= 0:
            raise ValueError(f"top_k must be positive, got {effective_top_k}")
        if source.ndim != 2 or source.shape[1] != self.in_features:
            raise ValueError(
                f"PreparedHummingMoE expected 2D source [rows, {self.in_features}], got {tuple(source.shape)}"
            )
        if source.device != self.device:
            raise ValueError(f"PreparedHummingMoE expected device {self.device}, got {source.device}")
        if not source.is_contiguous():
            raise ValueError("PreparedHummingMoE requires contiguous input storage")

        expected_shape = (source.shape[0] * effective_top_k, self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(
                    f"PreparedHummingMoE output must match ({expected_shape}, {self.dtype}, {self.device})"
                )
            if not output.is_contiguous():
                raise ValueError("PreparedHummingMoE requires contiguous output storage")
            out = output
        if source.shape[0] == 0:
            return out

        x2d = source
        input_scale = self.input_scale
        input_scale_2 = self.input_scale_2
        should_quantize = self.layer_config.input_quant_mode.should_quantize
        is_quantized_input = x2d.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        should_transform = self.hadamard_block_size is not None and self.hadamard_block_size > 1
        if not is_quantized_input and (should_quantize or should_transform):
            group_scales = input_scale if self.layer_config.input_quant_mode.has_group_scale else None
            token_scales = input_scale_2 if self.layer_config.input_quant_mode.has_secondary_scale else input_scale
            x2d, group_scales, token_scales = may_process_input(
                self.layer_config,
                x2d,
                group_scales=group_scales,
                token_scales=token_scales,
                hadamard_block_size=self.hadamard_block_size,
                m_major_scale=self.use_m_major_input_scale,
                use_pdl=False,
            )
            input_scale = group_scales if self.layer_config.input_quant_mode.has_group_scale else token_scales
            input_scale_2 = token_scales if self.layer_config.input_quant_mode.has_secondary_scale else None

        launch_kernel(
            configs=self._prepared_configs,
            inputs=x2d,
            weight=self.weight,
            weight_scale=self.weight_scale,
            weight_scale_2=self.weight_scale_2,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            zero_point=self.zero_point,
            bias=self.bias,
            outputs=out,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            locks=self.locks,
            top_k=effective_top_k,
        )
        return out
