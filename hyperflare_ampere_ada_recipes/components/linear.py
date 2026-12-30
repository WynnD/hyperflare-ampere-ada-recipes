# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe linear projections for Ampere (SM80/SM86) and Ada (SM89).

Provides reusable prepared linear operators backed by cuBLAS/cuBLASLt for
unquantized BF16/FP16 weights and by ``humming-kernels`` for Ampere
(W4A16/W8A16/W8A8/W4A8/MXFP4/NVFP4) and Ada (plus native FP8 E4M3/E5M2)
quantized weights:

- ``DenseLinearWeight`` / ``PreparedDenseLinear``: pre-transposed persistent
  BF16/FP16 projections dispatched with zero runtime allocation into
  caller-owned output buffers.
- ``HummingLinearWeight`` / ``PreparedHummingLinear``: ``humming-kernels``
  projections whose weight repacking, SM8x heuristic selection, cubin
  compilation, and persistent split-K/stream-K lock allocation finish during
  preparation before CUDA graph capture.
- ``prepare_linear``: unified factory dispatching by weight representation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ignition.preparation.rebuild_manifest import weight_container

from .capabilities import require_ampere_or_ada, sm_version, supports_native_fp8

_DENSE_DTYPES = (torch.bfloat16, torch.float16)
_FP8_HUMMING_DTYPE_STRS = frozenset({"float8e4m3", "float8e5m2"})
_DEFAULT_LOCK_ELEMENTS = 131_072


@weight_container(("weight", "bias"))
@dataclass(frozen=True)
class DenseLinearWeight:
    """Unquantized BF16/FP16 linear weight ``[out_features, in_features]`` with optional bias."""

    weight: torch.Tensor
    bias: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.weight.ndim != 2:
            raise ValueError(f"DenseLinearWeight expects 2D [out, in] weight, got shape {tuple(self.weight.shape)}")
        if self.weight.dtype not in _DENSE_DTYPES:
            raise ValueError(
                f"DenseLinearWeight expects dtype in {_DENSE_DTYPES}, got {self.weight.dtype}"
            )
        if self.weight.shape[0] <= 0 or self.weight.shape[1] <= 0:
            raise ValueError(f"DenseLinearWeight dimensions must be positive, got {tuple(self.weight.shape)}")
        if self.bias is not None:
            if self.bias.ndim != 1 or self.bias.shape[0] != self.weight.shape[0]:
                raise ValueError(
                    f"DenseLinearWeight bias must have shape ({self.weight.shape[0]},), got {tuple(self.bias.shape)}"
                )
            if self.bias.dtype != self.weight.dtype:
                raise ValueError(
                    f"DenseLinearWeight bias dtype {self.bias.dtype} must match weight dtype {self.weight.dtype}"
                )

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def dtype(self) -> torch.dtype:
        return self.weight.dtype


@dataclass(frozen=True)
class HummingLinearWeight:
    """Quantized linear checkpoint tensors and schema targeting ``humming-kernels``."""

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
        if self.shape_n <= 0 or self.shape_k <= 0:
            raise ValueError(
                f"HummingLinearWeight shape_n and shape_k must be positive, got ({self.shape_n}, {self.shape_k})"
            )
        if self.torch_dtype not in _DENSE_DTYPES:
            raise ValueError(
                f"HummingLinearWeight torch_dtype must be in {_DENSE_DTYPES}, got {self.torch_dtype}"
            )
        if self.pad_n_to_multiple <= 0 or self.pad_k_to_multiple <= 0:
            raise ValueError("pad_n_to_multiple and pad_k_to_multiple must be positive integers")
        if self.hadamard_block_size is not None and (
            self.hadamard_block_size <= 0 or (self.hadamard_block_size & (self.hadamard_block_size - 1)) != 0
        ):
            raise ValueError(
                f"hadamard_block_size must be a positive power of two, got {self.hadamard_block_size!r}"
            )
        if self.bias is not None and (self.bias.ndim != 1 or self.bias.shape[0] != self.shape_n):
            raise ValueError(
                f"HummingLinearWeight bias must have shape ({self.shape_n},), got {tuple(self.bias.shape)}"
            )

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


def validate_humming_capability_contract(
    *,
    a_dtype_str: str,
    b_dtype_str: str,
    c_dtype_str: str,
    shape_n: int,
    shape_k: int,
    capability: tuple[int, int],
    context: str = "Humming GEMM",
) -> None:
    """Validate that a Humming layer precision contract is legal on the target SM80/SM86/SM89 GPU."""
    cap = require_ampere_or_ada(capability, context=context)
    if shape_n <= 0 or shape_k <= 0:
        raise ValueError(f"{context}: shape_n ({shape_n}) and shape_k ({shape_k}) must be positive")
    if c_dtype_str not in ("bfloat16", "float16"):
        raise ValueError(f"{context}: output dtype must be bfloat16 or float16, got {c_dtype_str!r}")
    if a_dtype_str in _FP8_HUMMING_DTYPE_STRS and not supports_native_fp8(cap):
        raise ValueError(
            f"{context}: native FP8 activation dtype {a_dtype_str!r} requires Ada SM89, "
            f"got Ampere SM{cap[0]}{cap[1]}"
        )
    if not b_dtype_str:
        raise ValueError(f"{context}: weight dtype must be non-empty")


@weight_container(("weight_t", "bias"))
class PreparedDenseLinear:
    """CUDA-graph-safe cuBLAS/cuBLASLt BF16/FP16 linear projection into caller-owned output."""

    def __init__(
        self,
        weight: DenseLinearWeight | torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        persist: bool = True,
    ) -> None:
        if isinstance(weight, torch.Tensor):
            spec = DenseLinearWeight(weight=weight, bias=bias)
        elif isinstance(weight, DenseLinearWeight):
            if bias is not None and weight.bias is not None:
                raise ValueError("bias provided both on DenseLinearWeight and as an argument")
            spec = DenseLinearWeight(weight=weight.weight, bias=bias if bias is not None else weight.bias)
        else:
            raise TypeError(f"expected DenseLinearWeight or torch.Tensor, got {type(weight).__name__}")

        self.in_features = spec.in_features
        self.out_features = spec.out_features
        self.dtype = spec.dtype
        self.device = spec.weight.device
        if self.device.type == "cuda":
            require_ampere_or_ada(
                torch.cuda.get_device_capability(self.device),
                context="PreparedDenseLinear",
            )

        weight_t = spec.weight.detach().t().contiguous()
        bias_t = None if spec.bias is None else spec.bias.detach().contiguous()
        if persist and self.device.type == "cuda":
            from ignition.preparation.persistent import persistent_copy

            self.weight_t = persistent_copy(weight_t)
            self.bias = None if bias_t is None else persistent_copy(bias_t)
        else:
            self.weight_t = weight_t
            self.bias = bias_t

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        if source.ndim < 2 or source.shape[-1] != self.in_features:
            raise ValueError(
                f"PreparedDenseLinear expected input [..., {self.in_features}], got {tuple(source.shape)}"
            )
        if source.dtype != self.dtype or source.device != self.device:
            raise ValueError(
                f"PreparedDenseLinear expected ({self.dtype}, {self.device}), got ({source.dtype}, {source.device})"
            )
        x2d = source.reshape(-1, self.in_features)
        expected_shape = (*source.shape[:-1], self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(
                    f"PreparedDenseLinear output must match ({expected_shape}, {self.dtype}, {self.device})"
                )
            if not output.is_contiguous():
                raise ValueError("PreparedDenseLinear requires contiguous output storage")
            out = output
        out2d = out.view(-1, self.out_features)
        if out2d.shape[0] == 0:
            return out
        if self.bias is None:
            torch.mm(x2d, self.weight_t, out=out2d)
        else:
            torch.addmm(self.bias, x2d, self.weight_t, out=out2d)
        return out


def _normalize_humming_schemas_and_tensors(
    *,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any | None,
    raw_tensors: dict[str, torch.Tensor],
    num_experts: int | None,
    pad_n_to_multiple: int,
    pad_k_to_multiple: int,
    has_bias: bool,
    torch_dtype: torch.dtype,
    device: torch.device,
    capability: tuple[int, int],
    already_transformed: bool,
    context: str,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Convert checkpoint schema/tensors to Humming layout, validate capability, and repack."""
    from humming.schema import BaseInputSchema, BaseWeightSchema, HummingInputSchema, HummingWeightSchema
    from humming.transform import (
        prepare_fp16_e8m0_scale,
        prepare_layer_config,
        transform_humming_tensors,
    )

    w_schema = BaseWeightSchema.from_dict(weight_schema) if isinstance(weight_schema, Mapping) else weight_schema
    if input_schema is None:
        i_schema: Any = HummingInputSchema()
    elif isinstance(input_schema, Mapping):
        i_schema = BaseInputSchema.from_dict(input_schema)
    else:
        i_schema = input_schema

    tensors = dict(raw_tensors)
    if not already_transformed:
        humming_in_schema = i_schema.to_humming_schema(torch_dtype)
        input_dtype = humming_in_schema.a_dtype
        convert_symmetric_integer = input_dtype is None or input_dtype.is_floating_point_type
        if not isinstance(w_schema, HummingWeightSchema):
            w_schema, weight_tensors = w_schema.convert_humming(
                tensors=tensors,
                shape_n_stacks=[shape_n],
                shape_k_stacks=[shape_k],
                param_dtype=torch_dtype,
                num_experts=num_experts,
                device=device,
                convert_symmetric_integer=convert_symmetric_integer,
                allow_inplace=False,
            )
            tensors = {**tensors, **weight_tensors}
        if not isinstance(i_schema, HummingInputSchema):
            i_schema, input_tensors = i_schema.convert_humming(
                tensors=tensors,
                shape_n_stacks=[shape_n],
                shape_k_stacks=[shape_k],
                param_dtype=torch_dtype,
                num_experts=num_experts,
                device=device,
                allow_inplace=False,
            )
            tensors = {**tensors, **input_tensors}
        if convert_symmetric_integer:
            w_schema, sym_tensors = w_schema.convert_symmetric_integer_weight(
                tensors, allow_inplace=False
            )
            tensors = {**tensors, **sym_tensors}

    layer_config = prepare_layer_config(
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=w_schema,
        input_schema=i_schema,
        num_experts=num_experts,
        pad_n_to_multiple=pad_n_to_multiple,
        pad_k_to_multiple=pad_k_to_multiple,
        has_bias=has_bias,
        torch_dtype=torch_dtype,
        device=device,
        tensors=tensors,
        allow_inplace=False,
    )
    validate_humming_capability_contract(
        a_dtype_str=layer_config.a_dtype.dtype_str,
        b_dtype_str=layer_config.b_dtype.dtype_str,
        c_dtype_str=layer_config.c_dtype.dtype_str,
        shape_n=layer_config.shape_n,
        shape_k=layer_config.shape_k,
        capability=capability,
        context=context,
    )
    if layer_config.sm_version is not None and int(layer_config.sm_version) != sm_version(capability):
        raise ValueError(
            f"{context}: sm_version {layer_config.sm_version} does not match device SM{capability[0]}{capability[1]}"
        )

    if not already_transformed:
        layer_config, tensors = prepare_fp16_e8m0_scale(layer_config, tensors)
        tensors = transform_humming_tensors(
            layer_config,
            tensors,
            already_padded=False,
            allow_inplace=False,
        )
    return layer_config, tensors


@weight_container(
    ("weight", "weight_scale", "weight_scale_2", "zero_point", "bias", "input_scale", "input_scale_2")
)
class PreparedHummingLinear:
    """CUDA-graph-safe ``humming-kernels`` dense linear projection for SM80, SM86, and SM89."""

    def __init__(
        self,
        weight: HummingLinearWeight,
        *,
        device: torch.device | None = None,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        use_m_major_input_scale: bool = False,
        tuning_config: dict[str, Any] | list[Any] | None = None,
        locks: torch.Tensor | None = None,
        lock_elements: int = _DEFAULT_LOCK_ELEMENTS,
        warmup_tokens: int = 1,
    ) -> None:
        from humming.config import ComputeConfig, GemmType
        from humming.kernel.humming import HummingKernel
        from humming.tune import get_heuristics_config
        from ignition.preparation.persistent import persistent_copy, persistent_empty

        if not isinstance(weight, HummingLinearWeight):
            raise TypeError(f"expected HummingLinearWeight, got {type(weight).__name__}")
        target_device = torch.device(weight.weight.device if device is None else device)
        if target_device.type != "cuda":
            raise ValueError(f"PreparedHummingLinear requires a CUDA device, got {target_device}")

        capability = require_ampere_or_ada(
            torch.cuda.get_device_capability(target_device),
            context="PreparedHummingLinear",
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
            num_experts=None,
            pad_n_to_multiple=weight.pad_n_to_multiple,
            pad_k_to_multiple=weight.pad_k_to_multiple,
            has_bias=weight.bias is not None,
            torch_dtype=weight.torch_dtype,
            device=target_device,
            capability=capability,
            already_transformed=weight.already_transformed,
            context="PreparedHummingLinear",
        )

        self.device = target_device
        self.capability = capability
        self.in_features = int(weight.shape_k)
        self.out_features = int(weight.shape_n)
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
            gemm_type=GemmType.DENSE,
        )
        self.compute_config = compute_cfg
        self.compute_config_str = compute_cfg.to_str()
        self.use_m_major_input_scale = bool(use_m_major_input_scale)

        if tuning_config is None:
            resolved_tuning = get_heuristics_config(
                layer_config=layer_config,
                use_f16_accum=compute_cfg.use_f16_accum,
                use_batch_invariant=compute_cfg.use_batch_invariant,
                use_m_major_input_scale=compute_cfg.use_m_major_input_scale,
                gemm_type=GemmType.DENSE,
                device=target_device,
            )
        else:
            resolved_tuning = tuning_config
        self.tuning_config = resolved_tuning
        self._prepared_configs = HummingKernel.prepare_kernels(
            self.layer_config_str,
            self.compute_config_str,
            resolved_tuning,
            device=target_device,
        )

        if locks is not None:
            if locks.dtype != torch.int32 or locks.device != target_device:
                raise ValueError("PreparedHummingLinear locks must be an int32 tensor on the target CUDA device")
            self.locks = locks
            self._owns_locks = False
        else:
            if lock_elements <= 0:
                raise ValueError("lock_elements must be positive")
            self.locks = persistent_empty((lock_elements,), torch.int32, target_device)
            self.locks.zero_()
            self._owns_locks = True

        if warmup_tokens > 0:
            x_warm = torch.zeros((warmup_tokens, self.in_features), dtype=self.dtype, device=target_device)
            o_warm = torch.zeros((warmup_tokens, self.out_features), dtype=self.dtype, device=target_device)
            self(x_warm, output=o_warm)
            torch.cuda.synchronize(target_device)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.locks,) if self._owns_locks else ()

    def __call__(self, source: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        from humming.forward import may_process_input
        from humming.ops.launcher import launch_kernel

        if source.ndim < 2 or source.shape[-1] != self.in_features:
            raise ValueError(
                f"PreparedHummingLinear expected input [..., {self.in_features}], got {tuple(source.shape)}"
            )
        if source.device != self.device:
            raise ValueError(
                f"PreparedHummingLinear expected device {self.device}, got {source.device}"
            )
        if not source.is_contiguous():
            raise ValueError("PreparedHummingLinear requires contiguous input storage")
        x2d = source.view(-1, self.in_features)
        expected_shape = (*source.shape[:-1], self.out_features)
        if output is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=self.device)
        else:
            if tuple(output.shape) != expected_shape or output.dtype != self.dtype or output.device != self.device:
                raise ValueError(
                    f"PreparedHummingLinear output must match ({expected_shape}, {self.dtype}, {self.device})"
                )
            if not output.is_contiguous():
                raise ValueError("PreparedHummingLinear requires contiguous output storage")
            out = output
        out2d = out.view(-1, self.out_features)
        if out2d.shape[0] == 0:
            return out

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
            outputs=out2d,
            locks=self.locks,
        )
        return out


def prepare_linear(
    weight: DenseLinearWeight | HummingLinearWeight | torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    **kwargs: Any,
) -> PreparedDenseLinear | PreparedHummingLinear:
    """Prepare a cuBLAS dense linear or ``humming-kernels`` quantized linear projection."""
    if isinstance(weight, HummingLinearWeight):
        if bias is not None:
            raise ValueError("pass bias on HummingLinearWeight rather than as a separate keyword")
        return PreparedHummingLinear(weight, **kwargs)
    if isinstance(weight, (DenseLinearWeight, torch.Tensor)):
        return PreparedDenseLinear(weight, bias=bias, **kwargs)
    raise TypeError(
        f"unsupported linear weight type {type(weight).__name__}; expected torch.Tensor, "
        "DenseLinearWeight, or HummingLinearWeight"
    )


@weight_container(("parts",))
@dataclass(frozen=True)
class GroupedLinearWeights:
    """Concatenated linear projection stored as separate part weights with output widths."""

    parts: tuple[Any, ...]
    widths: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.parts or len(self.parts) != len(self.widths):
            raise ValueError("GroupedLinearWeights requires non-empty matching parts and widths")
        if any(type(w) is not int or w <= 0 for w in self.widths):
            raise ValueError(f"GroupedLinearWeights widths must be positive ints, got {self.widths!r}")

    @property
    def out_features(self) -> int:
        return sum(self.widths)

    @property
    def in_features(self) -> int:
        first = self.parts[0]
        if isinstance(first, torch.Tensor):
            return int(first.shape[1])
        return int(first.in_features)


class UnquantizedProjection:
    """CUDA-graph-safe BF16/FP32 unquantized projection backed by cuBLAS ``torch.mm``."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        *,
        session: Any,
        name: str,
        bias: torch.Tensor | None = None,
        alpha: float = 1.0,
    ) -> None:
        del session, name
        if any(t.dtype not in (torch.bfloat16, torch.float32) for t in (source, weight, output)):
            raise TypeError("unquantized projections require BF16 or FP32 operands")
        if output.ndim < 2 or output.stride(-1) != 1:
            raise ValueError("unquantized projection output must be at least 2D with unit inner stride")
        try:
            output.view(-1, output.shape[-1])
        except RuntimeError as exc:
            raise ValueError(
                "unquantized projection output leading dimensions must be view-flattenable into 2D"
            ) from exc
        self.alpha = float(alpha)
        self._device = source.device
        self.weight = weight
        self.bias = bias
        self.output: torch.Tensor | None = output
        self._output_shape = tuple(output.shape)
        self._output_stride = tuple(output.stride())
        self._output_dtype = output.dtype

    def functional(self, *, session: Any) -> UnquantizedProjection:
        del session
        self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        encoded_bases=None,
    ) -> torch.Tensor:
        del encoded_bases
        dst = output
        if dst is None:
            dst = (
                self.output
                if self.output is not None
                else torch.empty_strided(
                    self._output_shape,
                    self._output_stride,
                    dtype=self._output_dtype,
                    device=source.device,
                )
            )
        if dst.ndim < 2 or dst.stride(-1) != 1:
            raise ValueError("unquantized projection output must be at least 2D with unit inner stride")
        try:
            dst2d = dst.view(-1, dst.shape[-1])
        except RuntimeError as exc:
            raise ValueError(
                "unquantized projection output leading dimensions must be view-flattenable into 2D"
            ) from exc
        src2d = source.reshape(-1, source.shape[-1])
        with torch.no_grad():
            if self.bias is not None:
                torch.addmm(self.bias, src2d, self.weight.t(), alpha=self.alpha, out=dst2d)
            elif self.alpha == 1.0:
                torch.mm(src2d, self.weight.t(), out=dst2d)
            else:
                torch.mm(src2d, self.weight.t(), out=dst2d)
                dst2d.mul_(self.alpha)
        return dst


class _PairedSeparateProjection:
    """Fallback paired projection executing two independent prepared projections."""

    def __init__(self, proj_a: Any, proj_b: Any) -> None:
        self.proj_a = proj_a
        self.proj_b = proj_b

    def functional(self, *, session: Any) -> _PairedSeparateProjection:
        self.proj_a.functional(session=session)
        self.proj_b.functional(session=session)
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        output_a: torch.Tensor | None = None,
        output_b: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_a = self.proj_a(source, output=output_a)
        out_b = self.proj_b(source, output=output_b)
        return out_a, out_b


class _GroupedProjection:
    """Grouped projection writing each part into its output column slice."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: GroupedLinearWeights,
        output: torch.Tensor,
        *,
        session: Any,
        name: str,
        workspace: Any = None,
    ) -> None:
        from .exl3 import EXL3TrellisWeight, PairedTrellisProjection, get_paired_staging

        self.widths = weight.widths
        self.output: torch.Tensor | None = output
        self._output_shape = tuple(output.shape)
        self._output_dtype = output.dtype
        self._device = source.device
        self._session = session
        self._workspace = workspace
        self._paired: PairedTrellisProjection | None = None
        self._paired_direct_slice: bool = False
        self._paired_parts_idx: tuple[int, int] | None = None
        self.parts: list[tuple[int, int, Any]] = []

        # Fuse two leading same-bitrate EXL3 parts only when the small-M paired kernel applies (rows <= 16).
        rows = int(source.shape[0])
        if (
            1 <= rows <= 16
            and len(weight.parts) == 2
            and isinstance(weight.parts[0], EXL3TrellisWeight)
            and isinstance(weight.parts[1], EXL3TrellisWeight)
            and weight.parts[0].bits == weight.parts[1].bits
        ):
            w0, w1 = weight.widths
            can_direct_slice = (
                rows == 1
                and output.is_contiguous()
                and int(output.data_ptr()) % 16 == 0
                and (w0 * output.element_size()) % 16 == 0
            )
            self._paired_direct_slice = can_direct_slice
            if can_direct_slice:
                out_a = output[:, :w0]
                out_b = output[:, w0 : w0 + w1]
            else:
                out_a, out_b = get_paired_staging(
                    session,
                    output.device,
                    output.dtype,
                    rows,
                    w0,
                    w1,
                    workspace=workspace,
                )
            self._paired = PairedTrellisProjection(
                source,
                weight.parts[0],
                weight.parts[1],
                out_a,
                out_b,
                session=session,
                name=f"{name}.paired",
                workspace=workspace,
            )
            self._paired_parts_idx = (0, 1)
            return

        offset = 0
        for idx, (part_w, width) in enumerate(zip(weight.parts, weight.widths, strict=True)):
            col_slice = output[:, offset : offset + width]
            proj = prepare_projection(
                source,
                part_w,
                col_slice,
                session=session,
                name=f"{name}.part{idx}",
                workspace=workspace,
            )
            self.parts.append((offset, offset + width, proj))
            offset += width

    def functional(self, *, session: Any) -> _GroupedProjection:
        if self._paired is not None:
            self._paired.functional(session=session)
        for _, _, proj in self.parts:
            proj.functional(session=session)
        self.output = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        encoded_bases=None,
    ) -> torch.Tensor:
        del encoded_bases
        dst = output
        if dst is None:
            dst = (
                self.output
                if self.output is not None
                else torch.empty(self._output_shape, dtype=self._output_dtype, device=source.device)
            )
        if self._paired is not None:
            w0, w1 = self.widths
            if self._paired_direct_slice:
                self._paired(source, output_a=dst[:, :w0], output_b=dst[:, w0 : w0 + w1])
            else:
                from .exl3 import get_paired_staging

                buf_a, buf_b = get_paired_staging(
                    self._session,
                    dst.device,
                    dst.dtype,
                    int(source.shape[0]),
                    w0,
                    w1,
                    workspace=self._workspace,
                )
                out_a, out_b = self._paired(source, output_a=buf_a, output_b=buf_b)
                dst[:, :w0].copy_(out_a)
                dst[:, w0 : w0 + w1].copy_(out_b)
            return dst
        for start, end, proj in self.parts:
            proj(source, output=dst[:, start:end])
        return dst


def prepare_paired_projection(
    source: torch.Tensor,
    weight_a: Any,
    weight_b: Any,
    output_a: torch.Tensor,
    output_b: torch.Tensor,
    *,
    session: Any,
    name: str,
    workspace: Any = None,
) -> Any:
    """Prepare two projections sharing ``source`` into disjoint contiguous outputs.

    Uses ``PairedTrellisProjection`` when both weights are ``EXL3TrellisWeight``
    and falls back to two independent projections otherwise.
    """
    from .exl3 import EXL3TrellisWeight, PairedTrellisProjection

    if isinstance(weight_a, EXL3TrellisWeight) and isinstance(weight_b, EXL3TrellisWeight):
        return PairedTrellisProjection(
            source,
            weight_a,
            weight_b,
            output_a,
            output_b,
            session=session,
            name=name,
            workspace=workspace,
        )
    proj_a = prepare_projection(
        source, weight_a, output_a, session=session, name=f"{name}.a", workspace=workspace
    )
    proj_b = prepare_projection(
        source, weight_b, output_b, session=session, name=f"{name}.b", workspace=workspace
    )
    return _PairedSeparateProjection(proj_a, proj_b)


def prepare_projection(
    source: torch.Tensor,
    weight: Any,
    output: torch.Tensor,
    *,
    session: Any,
    name: str,
    workspace: Any = None,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    activation_mode: str = "auto",
) -> Any:
    """Prepare an EXL3, grouped, or unquantized BF16/FP32 projection for SM80/SM86/SM89."""
    del activation_mode
    from .exl3 import EXL3TrellisWeight, TrellisProjection

    if isinstance(weight, EXL3TrellisWeight):
        if bias is not None or alpha != 1.0:
            raise ValueError("EXL3 TrellisProjection does not support bias or non-unit alpha")
        return TrellisProjection(
            source, weight, output, session=session, name=name, workspace=workspace
        )
    if isinstance(weight, GroupedLinearWeights):
        if bias is not None or alpha != 1.0:
            raise ValueError("GroupedLinearWeights does not support bias or non-unit alpha")
        return _GroupedProjection(
            source, weight, output, session=session, name=name, workspace=workspace
        )
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(
            source, weight, output, session=session, name=name, bias=bias, alpha=alpha
        )
    raise TypeError(
        f"unsupported projection weight type {type(weight).__name__}; expected EXL3TrellisWeight, "
        "GroupedLinearWeights, or torch.Tensor"
    )
