# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared 4-stream hyperconnection mixing and residual injection for SM80/SM86/SM89.

Wraps ``b12x.norm.hyperconnection`` for grouped RMSNorm, scaled SiLU, and
residual combine/combine_norm, with SM8x fused Triton small-M and BF16 cuBLAS
large-M gate projections for single-GPU (TP=1) Ampere and Ada execution with
caller-owned scratch and zero runtime allocations during CUDA graph replay.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.norm.hyperconnection import api as hc
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import declare, register_finalizer

from .bf16_gemv_sm8x import (
    _MAX_SMALL_M_BF16,
    _hc_gate_fused_small_m_kernel,
    is_sm8x_device,
)
from .linear import UnquantizedProjection


def hyperconnection_disposable_tensors(session: object | None) -> tuple[torch.Tensor, ...]:
    """Return any session-owned disposable hyperconnection scratch buffers."""
    del session
    return ()


def release_hyperconnection_session_state(session: object | None) -> None:
    """Release any session-owned hyperconnection scratch state."""
    del session


@triton.jit
def _hc_gate_mean_bf16_kernel(
    LOGITS,
    NORM,
    OUT,
    H: tl.constexpr,
    S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute ``mean_s(bf16(bf16(sigmoid(logits_s)) * norm_s))`` across ``S`` streams."""
    m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h < H
    base = m * (S * H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for s in tl.static_range(S):
        offs = base + s * H + h
        logits_val = tl.load(LOGITS + offs, mask=mask, other=0.0).to(tl.float32)
        norm_val = tl.load(NORM + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.sigmoid(logits_val).to(tl.bfloat16).to(tl.float32)
        acc += (gate * norm_val).to(tl.bfloat16).to(tl.float32)
    out = (acc * (1.0 / S)).to(tl.bfloat16)
    tl.store(OUT + m * H + h, out, mask=mask)


def normalization_gain(module: torch.nn.Module) -> torch.Tensor:
    """Retain one FP32 ``1 + weight`` gain tensor for every prepared use of an immutable mixer."""
    gain = getattr(module, "_flare_norm_gain", None)
    if gain is None:
        gain = persistent_copy((1.0 + module.hc_norm.weight.detach().float()).contiguous())
        record_numeric_tensor(gain)
        if isinstance(module, torch.nn.Module):
            module.register_parameter(
                "_flare_norm_gain", torch.nn.Parameter(gain, requires_grad=False)
            )
            gain = module._flare_norm_gain
        else:
            module._flare_norm_gain = gain
    return gain


def packed_down_projection(module: torch.nn.Module) -> torch.Tensor:
    """Pack ``input_mix_weight_down`` and ``block_inject_weight`` into one 64-row-aligned tensor."""
    if module.block_inject_weight is None:
        return module.input_mix_weight_down.weight
    packed = getattr(module, "packed_down_injection", None)
    if packed is None:
        down = module.input_mix_weight_down.weight
        injection = module.block_inject_weight.weight
        rows = down.shape[0] + injection.shape[0]
        packed = persistent_zeros(
            ((rows + 63) // 64 * 64, down.shape[1]),
            dtype=down.dtype,
            device=down.device,
        )
        with torch.no_grad():
            packed[: down.shape[0]].copy_(down)
            packed[down.shape[0] : rows].copy_(injection)
        record_numeric_tensor(packed)
        module.input_mix_weight_down.weight = torch.nn.Parameter(
            packed[: down.shape[0]], requires_grad=False
        )
        module.block_inject_weight.weight = torch.nn.Parameter(
            packed[down.shape[0] : rows], requires_grad=False
        )
        module.register_buffer("packed_down_injection", packed, persistent=False)
    return packed


@dataclass(frozen=True)
class HyperconnectionScratch:
    """Shared activations and transient storage for serialized hyperconnection mixers."""

    normalized: torch.Tensor
    projected_down: torch.Tensor
    bottleneck: torch.Tensor
    gate_workspace: torch.Tensor
    injection_logits: torch.Tensor
    block_input: torch.Tensor
    down_and_injection: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        projected: torch.Tensor | None = None,
        block_input: torch.Tensor | None = None,
        lowrank: int = 320,
        hidden_size: int = 2560,
    ) -> HyperconnectionScratch:
        if tokens <= 0:
            raise ValueError("hyperconnection token capacity must be positive")
        if hidden_size not in (2048, 2560):
            raise ValueError("Qwen hyperconnection hidden_size must be 2048 or 2560")
        residual_width = 4 * hidden_size

        def _zeros(width: int) -> torch.Tensor:
            return torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)

        normalized = _zeros(residual_width)
        if projected is None:
            projected = _zeros((lowrank + 4 + 63) // 64 * 64)
        bottleneck = _zeros(lowrank)
        gate_workspace = _zeros(residual_width)
        if block_input is None:
            block_input = _zeros(hidden_size)
        return cls(
            normalized=normalized,
            projected_down=projected[:, :lowrank],
            bottleneck=bottleneck,
            gate_workspace=gate_workspace,
            injection_logits=projected[:, lowrank : lowrank + 4],
            block_input=block_input,
            down_and_injection=projected,
        )

    def rows(self, tokens: int) -> HyperconnectionScratch:
        if not 0 < tokens <= self.normalized.shape[0]:
            raise ValueError("hyperconnection rows exceed scratch capacity")
        return HyperconnectionScratch(
            *(getattr(self, field)[:tokens] for field in self.__dataclass_fields__)
        )

    def priming_arguments(self, source: torch.Tensor, norm_gain: torch.Tensor):
        """Return non-overlapping priming operands for ``b12x.norm.hyperconnection``."""
        if (
            source.shape != self.normalized.shape
            or source.stride() != self.normalized.stride()
            or source.dtype != torch.bfloat16
            or source.device != self.normalized.device
            or not source.is_contiguous()
        ):
            raise ValueError(
                "hyperconnection priming source must match normalized shape, stride, dtype and device"
            )
        start, end = source.data_ptr(), source.data_ptr() + source.nbytes

        def _overlaps(tensor: torch.Tensor | None) -> bool:
            if tensor is None:
                return False
            extent = (
                1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
            ) * tensor.element_size()
            return tensor.numel() > 0 and start < tensor.data_ptr() + extent and tensor.data_ptr() < end

        if any(_overlaps(getattr(self, field)) for field in self.__dataclass_fields__):
            raise ValueError(
                "hyperconnection priming source requires storage separate from scratch outputs"
            )
        return {
            "grouped_rmsnorm": (source, norm_gain, self.normalized),
            "scaled_silu": (self.projected_down, self.bottleneck),
            "combine": (source, self.block_input, self.injection_logits, self.normalized),
        }


class PreparedHyperconnectionGate:
    """Standalone SM80/SM86/SM89 cuBLAS + fused Triton hyperconnection gate operator."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        normalized: torch.Tensor,
        output: torch.Tensor,
        workspace: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
    ) -> None:
        del name
        rows, rank = int(source.shape[0]), int(source.shape[1])
        hidden = int(output.shape[1])
        streams, remainder = divmod(int(normalized.shape[1]), hidden)
        if remainder != 0:
            raise ValueError("normalized width must contain complete residual streams")
        if tuple(weight.shape) != (streams * hidden, rank):
            raise ValueError(
                f"hyperconnection gate weight must have shape ({streams * hidden}, {rank}), "
                f"got {tuple(weight.shape)}"
            )
        if tuple(workspace.shape) != (rows, streams * hidden):
            raise ValueError(
                f"hyperconnection gate workspace must have shape ({rows}, {streams * hidden}), "
                f"got {tuple(workspace.shape)}"
            )
        self.weight = weight
        self.output: torch.Tensor | None = output
        self.workspace: torch.Tensor | None = workspace
        self.output_shape = tuple(output.shape)
        self.workspace_shape = tuple(workspace.shape)
        self.rows, self.rank, self.hidden, self.streams = rows, rank, hidden, streams
        self._device = source.device
        self._use_fused_small_m = (
            1 <= rows <= _MAX_SMALL_M_BF16
            and is_sm8x_device(source.device)
            and source.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and normalized.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and source.is_contiguous()
            and weight.is_contiguous()
            and normalized.is_contiguous()
            and output.is_contiguous()
            and int(source.data_ptr()) % 16 == 0
            and int(weight.data_ptr()) % 16 == 0
            and int(normalized.data_ptr()) % 16 == 0
            and int(output.data_ptr()) % 16 == 0
            and rank % 64 == 0
        )
        with torch.cuda.device(self._device):
            if self._use_fused_small_m:
                block_h = 32
                block_k = 128 if (streams == 4 and rank >= 128) else 64
                stages = 2 if streams == 4 else 3
                self._grid = (triton.cdiv(hidden, block_h), 1, 1)
                self._opts = dict(
                    M=rows,
                    RANK=rank,
                    H=hidden,
                    S=streams,
                    BM=16,
                    BLOCK_H=block_h,
                    BLOCK_K=block_k,
                    num_warps=4,
                    num_stages=stages,
                )
                self._compiled = prepare_triton(
                    _hc_gate_fused_small_m_kernel,
                    (source, weight, normalized, output),
                    self._grid,
                    **self._opts,
                ).compiled
            else:
                block_h = 256
                self._grid = (rows, triton.cdiv(hidden, block_h), 1)
                self._opts = dict(H=hidden, S=streams, BLOCK_H=block_h, num_warps=4)
                self._compiled = prepare_triton(
                    _hc_gate_mean_bf16_kernel,
                    (workspace, normalized, output),
                    self._grid,
                    **self._opts,
                ).compiled

    def functional(self, *, session: PreparationSession) -> PreparedHyperconnectionGate:
        del session
        self.output = None
        self.workspace = None
        return self

    def __call__(
        self,
        source: torch.Tensor,
        normalized: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        workspace: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst = (
            out
            if out is not None
            else (
                self.output
                if self.output is not None
                else torch.empty(
                    self.output_shape, dtype=normalized.dtype, device=normalized.device
                )
            )
        )
        if tuple(source.shape) != (self.rows, self.rank):
            raise ValueError(
                f"PreparedHyperconnectionGate expected source shape {(self.rows, self.rank)}, "
                f"got {tuple(source.shape)}"
            )
        if tuple(normalized.shape) != (self.rows, self.streams * self.hidden):
            raise ValueError(
                "PreparedHyperconnectionGate expected normalized shape "
                f"{(self.rows, self.streams * self.hidden)}, got {tuple(normalized.shape)}"
            )
        if tuple(dst.shape) != (self.rows, self.hidden):
            raise ValueError(
                f"PreparedHyperconnectionGate expected output shape {(self.rows, self.hidden)}, "
                f"got {tuple(dst.shape)}"
            )
        if self._use_fused_small_m:
            for tname, tensor in (("source", source), ("normalized", normalized), ("output", dst)):
                if (
                    tensor.dtype != torch.bfloat16
                    or not tensor.is_contiguous()
                    or int(tensor.data_ptr()) % 16 != 0
                ):
                    raise ValueError(
                        f"PreparedHyperconnectionGate fused path requires contiguous 16B-aligned "
                        f"bfloat16 {tname}"
                    )
            with torch.cuda.device(self._device):
                launch_triton(
                    _hc_gate_fused_small_m_kernel,
                    self._compiled,
                    (source, self.weight, normalized, dst),
                    self._grid,
                    **self._opts,
                )
            return dst
        ws = (
            workspace
            if workspace is not None
            else (
                self.workspace
                if self.workspace is not None
                else torch.empty(
                    self.workspace_shape, dtype=normalized.dtype, device=normalized.device
                )
            )
        )
        if not ws.is_contiguous() or not normalized.is_contiguous() or not dst.is_contiguous():
            raise ValueError(
                "PreparedHyperconnectionGate requires contiguous workspace, normalized, and output"
            )
        with torch.cuda.device(self._device):
            with torch.no_grad():
                torch.mm(source, self.weight.t(), out=ws)
            launch_triton(
                _hc_gate_mean_bf16_kernel,
                self._compiled,
                (ws, normalized, dst),
                self._grid,
                **self._opts,
            )
        return dst


class _HyperconnectionBenchmarkInputs:
    """Private finite activations with the canonical RMS normalization gain."""

    def __init__(self, operation: str, arguments: tuple[torch.Tensor, ...]) -> None:
        weight_index = {"grouped_rmsnorm": 1, "combine_norm": 3}.get(operation)
        output_count = 2 if operation == "combine_norm" else 1
        self.arguments = tuple(
            value
            if index == weight_index
            else torch.empty_strided(
                value.shape, value.stride(), dtype=value.dtype, device=value.device
            )
            for index, value in enumerate(arguments)
        )
        generator = torch.Generator(device="cpu").manual_seed(65537)
        self.inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, target in enumerate(self.arguments[:-output_count]):
            if index == weight_index:
                continue
            fixture = torch.randn(target.shape, generator=generator)
            self.inputs.append((target, fixture.to(device=target.device, dtype=target.dtype)))
        for output in self.arguments[-output_count:]:
            output.zero_()
        self.output = (
            self.arguments[-output_count:] if output_count == 2 else self.arguments[-1]
        )

    def produce(self) -> None:
        for target, fixture in self.inputs:
            target.copy_(fixture)


def _hc_benchmark_call(
    state,
    *,
    operation: str,
    arguments: tuple[torch.Tensor, ...],
    kwargs: dict[str, object],
) -> PreparedCall:
    operands = _HyperconnectionBenchmarkInputs(operation, arguments)
    return PreparedCall(
        run=lambda: state.launch(*operands.arguments, **kwargs),
        output=operands.output,
        produce=operands.produce,
        owners=(operands,),
    )


class PreparedHyperconnection:
    """TP=1 SM80/SM86/SM89 prepared 4-stream hyperconnection mixer and residual combiner."""

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: HyperconnectionScratch,
        *,
        priming_state: torch.Tensor,
        session: PreparationSession,
        name: str,
    ) -> None:
        if module.hc_count != 4 or module.hidden_size not in (2048, 2560):
            raise ValueError("Qwen hyperconnection requires four streams of width 2048 or 2560")
        self._module = module
        self.hidden_size = int(module.hidden_size)
        self.residual_width = 4 * self.hidden_size
        self.scratch: HyperconnectionScratch | None = scratch
        self.eps = float(module.hc_norm.eps)
        self.norm_gain = normalization_gain(module)
        device = scratch.normalized.device
        if self.norm_gain.device != device or device.type != "cuda":
            raise ValueError("hyperconnection weights and scratch must share a CUDA device")
        if tuple(self.norm_gain.shape) != (self.residual_width,):
            raise ValueError(f"hyperconnection norm weight must have {self.residual_width} elements")
        self.tokens = int(scratch.normalized.shape[0])
        self.lowrank = int(module.input_mix_weight_down.weight.shape[0])
        if scratch.bottleneck.shape[1] != self.lowrank:
            raise ValueError("hyperconnection weights and scratch have different lowrank widths")
        self.has_injection = module.block_inject_weight is not None
        self.following: PreparedHyperconnection | None = None

        caps = hc.Caps(
            device=device,
            max_tokens=self.tokens,
            hidden_size=self.hidden_size,
            streams=4,
            lowrank=self.lowrank,
        )
        self.plans: dict[str, object] = {}
        self.bindings: dict[str, object] = {}
        priming_arguments = scratch.priming_arguments(priming_state, self.norm_gain)
        invocations: dict[str, dict[str, object]] = {
            "grouped_rmsnorm": {"eps": self.eps, "zero_centered": False, "weight_dtype": "float32"},
            "scaled_silu": {},
        }
        if self.has_injection:
            invocations["combine"] = {"output_mode": "provided"}
        for operation, options in invocations.items():
            plan = hc.plan(caps, invocation=FrozenMapping({"operation": operation, **options}))
            arguments = priming_arguments[operation]
            kwargs = {"eps": self.eps} if operation == "grouped_rmsnorm" else {}
            def _prepare_hc(state, args=arguments, kw=kwargs):
                return PreparedCall(run=lambda: state.launch(*args, **kw))

            declare(
                session,
                (
                    plan.request(
                        name=f"{name}.{operation}",
                        prepare_call=_prepare_hc,
                        benchmark_call=lambda state, op=operation, args=arguments, kw=kwargs: _hc_benchmark_call(
                            state, operation=op, arguments=args, kwargs=kw
                        ),
                    ),
                ),
            )
            self.plans[operation] = plan
            if operation == "combine":
                continue

            def _finalize(op=operation, selected_plan=plan):
                if self.scratch is not None:
                    self.bindings[op] = hc.bind(
                        selected_plan,
                        tokens=self.tokens,
                        normalized=self.scratch.normalized,
                        bottleneck=self.scratch.bottleneck,
                        block_input=self.scratch.block_input,
                    )

            register_finalizer(session, _finalize)

        self.injection = None if not self.has_injection else scratch.injection_logits
        down_output = scratch.projected_down if not self.has_injection else scratch.down_and_injection
        self.down = UnquantizedProjection(
            scratch.normalized,
            packed_down_projection(module),
            down_output,
            session=session,
            name=f"{name}.down",
        )
        self.gate = PreparedHyperconnectionGate(
            scratch.bottleneck,
            module.input_mix_weight_up.weight,
            scratch.normalized,
            scratch.block_input,
            scratch.gate_workspace,
            session=session,
            name=f"{name}.gate",
        )

    def prepare_combine_norm(
        self,
        following: PreparedHyperconnection,
        *,
        priming_state: torch.Tensor,
        session: PreparationSession,
        name: str,
        tokens: int | None = None,
    ) -> None:
        """Prepare fused ``combine_norm`` feeding directly into ``following``."""
        if not self.has_injection:
            raise ValueError("combine_norm requires a mixer with block_inject_weight")
        assert self.scratch is not None and following.scratch is not None
        combine_tokens = self.tokens if tokens is None else int(tokens)
        self.following = following
        device = self.norm_gain.device
        caps = hc.Caps(
            device=device,
            max_tokens=combine_tokens,
            hidden_size=self.hidden_size,
            streams=4,
            lowrank=self.lowrank,
        )
        plan = hc.plan(
            caps,
            invocation=FrozenMapping(
                {
                    "operation": "combine_norm",
                    "eps": following.eps,
                    "zero_centered": False,
                    "weight_dtype": "float32",
                    "output_mode": "provided",
                }
            ),
        )
        arguments = (
            priming_state[:combine_tokens],
            self.scratch.block_input[:combine_tokens],
            self.scratch.injection_logits[:combine_tokens],
            following.norm_gain,
            self.scratch.gate_workspace[:combine_tokens],
            following.scratch.normalized[:combine_tokens],
        )
        kwargs = {"eps": following.eps}
        def _prepare_cn(state):
            return PreparedCall(run=lambda: state.launch(*arguments, **kwargs))

        declare(
            session,
            (
                plan.request(
                    name=name,
                    prepare_call=_prepare_cn,
                    benchmark_call=lambda state, args=arguments, kw=kwargs: _hc_benchmark_call(
                        state, operation="combine_norm", arguments=args, kwargs=kw
                    ),
                ),
            ),
        )
        self.plans["combine_norm"] = plan

    def functional(self, *, session: PreparationSession) -> PreparedHyperconnection:
        self.down.functional(session=session)
        self.gate.functional(session=session)

        def _clear() -> None:
            self.bindings.clear()
            self.scratch = None
            self.injection = None
            self._module = None

        register_finalizer(session, _clear)
        return self

    def mix_runtime(
        self,
        residual: torch.Tensor,
        normalized: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run grouped RMSNorm, down projection, scaled SiLU, and gate mix."""
        if normalized is None:
            normalized = (
                self.scratch.normalized
                if self.scratch is not None
                else torch.empty(
                    (self.tokens, self.residual_width),
                    dtype=torch.bfloat16,
                    device=residual.device,
                )
            )
            torch.ops.b12x.hyperconnection_grouped_rmsnorm(
                residual,
                self.norm_gain,
                normalized,
                float(self.eps),
                self.plans["grouped_rmsnorm"].handle,
                False,
            )
        projected = self.down(normalized)
        injection = projected[:, self.lowrank : self.lowrank + 4] if self.has_injection else None
        bottleneck = (
            self.scratch.bottleneck
            if self.scratch is not None
            else torch.empty(
                (self.tokens, self.lowrank),
                dtype=torch.bfloat16,
                device=residual.device,
            )
        )
        torch.ops.b12x.hyperconnection_scaled_silu(
            projected[:, : self.lowrank],
            bottleneck,
            self.plans["scaled_silu"].handle,
        )
        mixed = self.gate(bottleneck, normalized)
        return mixed, injection

    def combine_runtime(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject ``block_output`` into the 4-stream ``residual`` state."""
        combined = torch.empty_like(residual) if out is None else out
        return hc.run_combine(
            residual, block_output, injection, plan=self.plans["combine"], out=combined
        )

    def combine_norm_runtime(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        *,
        out_combined: torch.Tensor | None = None,
        out_normalized: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inject ``block_output`` and compute grouped RMSNorm for ``self.following``."""
        assert self.following is not None
        combined = torch.empty_like(residual) if out_combined is None else out_combined
        normalized = torch.empty_like(residual) if out_normalized is None else out_normalized
        return hc.run_combine_norm(
            residual,
            block_output,
            injection,
            self.following.norm_gain,
            eps=self.following.eps,
            zero_centered=False,
            plan=self.plans["combine_norm"],
            out=(combined, normalized),
        )

    def mix(
        self,
        residual: torch.Tensor,
        *,
        normalized: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run grouped RMSNorm, down projection, scaled SiLU, and gate mix using scratch."""
        return self.mix_runtime(residual, normalized=normalized)

    def combine(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject ``block_output`` into ``residual`` in-place (or into ``out``)."""
        return self.combine_runtime(
            residual, block_output, injection, out=residual if out is None else out
        )

    def combine_norm(
        self,
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        *,
        out_combined: torch.Tensor | None = None,
        out_normalized: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inject ``block_output`` in-place and normalize for ``self.following`` into scratch."""
        norm_out = (
            out_normalized
            if out_normalized is not None
            else (
                self.following.scratch.normalized
                if (self.following is not None and self.following.scratch is not None)
                else (self.scratch.normalized if self.scratch is not None else None)
            )
        )
        return self.combine_norm_runtime(
            residual,
            block_output,
            injection,
            out_combined=residual if out_combined is None else out_combined,
            out_normalized=norm_out,
        )


__all__ = [
    "HyperconnectionScratch",
    "PreparedHyperconnection",
    "PreparedHyperconnectionGate",
    "hyperconnection_disposable_tensors",
    "normalization_gain",
    "packed_down_projection",
    "release_hyperconnection_session_state",
]
