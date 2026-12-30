# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP=1 SM80/SM86/SM89 Qwen3.8 routed EXL3 SwiGLU experts and paired shared expert."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from b12x.preparation import PreparationSession
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton

from hyperflare_ampere_ada_recipes.components.exl3 import (
    EXL3MixedRateSwiGLURoutedExpertsWeight,
    EXL3SwiGLURoutedExpertsWeight,
    EXL3TrellisWeight,
    PreparedEXL3MixedRateSwiGLURoutedExperts,
    PreparedEXL3SwiGLURoutedExperts,
)
from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
    EXL3DynamicLRUSwiGLURoutedExpertsWeight,
    PreparedEXL3DynamicLRUSwiGLURoutedExperts,
)
from hyperflare_ampere_ada_recipes.components.linear import (
    GroupedLinearWeights,
    UnquantizedProjection,
    prepare_paired_projection,
    prepare_projection,
)

from .weights import QwenMoeWeights, SharedExpertWeights


@triton.jit
def _swiglu_separate_bf16_kernel(
    GATE,
    UP,
    OUT,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute ``bf16(silu(gate) * up)`` from separate contiguous ``gate`` and ``up`` tensors."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    offs = row * INTER + cols
    g = tl.load(GATE + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(UP + offs, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    out = (g * sig * u).to(tl.bfloat16)
    tl.store(OUT + offs, out, mask=mask)


@triton.jit
def _softmax_topk_renorm_bf16_kernel(
    LOGITS,
    OUT_IDS,
    OUT_WTS,
    NUM_VALID_PTR,
    NUM_EXPERTS: tl.constexpr,
    LOGITS_STRIDE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_VALID_COUNT: tl.constexpr,
):
    """Fused FP32 softmax + top-K selection + renormalization for MoE routing.

    Matches ``torch.softmax(logits.float(), -1)`` -> ``torch.topk(..., largest=True,
    sorted=True)`` (lowest index wins ties) -> divide by ``sum.clamp_min(1e-20)``.
    Inactive rows (``row >= *NUM_VALID_PTR``) receive ``ids = -1`` and ``wts = 0.0``.
    """
    row = tl.program_id(0).to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K
    out_base = row * TOP_K

    if HAS_VALID_COUNT:
        n_valid = tl.load(NUM_VALID_PTR).to(tl.int64)
        if row >= n_valid:
            tl.store(OUT_IDS + out_base + k_offs, tl.full((BLOCK_K,), -1, dtype=tl.int32), mask=k_mask)
            tl.store(OUT_WTS + out_base + k_offs, tl.zeros((BLOCK_K,), dtype=tl.float32), mask=k_mask)
            return

    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < NUM_EXPERTS
    logits = tl.load(
        LOGITS + row * LOGITS_STRIDE + e_offs,
        mask=e_mask,
        other=-float("inf"),
    ).to(tl.float32)
    max_val = tl.max(logits, axis=0)
    exps = tl.where(e_mask, tl.exp(logits - max_val), 0.0)
    denom = tl.sum(exps, axis=0)
    probs = tl.where(e_mask, exps / denom, -1.0)

    id_vec = tl.full((BLOCK_K,), -1, dtype=tl.int32)
    w_vec = tl.zeros((BLOCK_K,), dtype=tl.float32)
    top_sum = tl.zeros((), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best_val = tl.max(probs, axis=0)
        is_best = (probs == best_val) & e_mask
        best_idx = tl.min(tl.where(is_best, e_offs, NUM_EXPERTS), axis=0)
        valid_idx = best_idx < NUM_EXPERTS
        sel_idx = tl.where(valid_idx, best_idx.to(tl.int32), -1)
        sel_val = tl.where(valid_idx, best_val, 0.0)
        id_vec = tl.where(k_offs == k, sel_idx, id_vec)
        w_vec = tl.where(k_offs == k, sel_val, w_vec)
        top_sum += sel_val
        probs = tl.where(e_offs == best_idx, -1.0, probs)

    inv_sum = 1.0 / tl.maximum(top_sum, 1e-20)
    tl.store(OUT_IDS + out_base + k_offs, id_vec, mask=k_mask)
    tl.store(OUT_WTS + out_base + k_offs, w_vec * inv_sum, mask=k_mask)


@triton.jit
def _combine_routed_shared_bf16_kernel(
    ROUTED,
    SHARED,
    GATE_LOGIT,
    OUT,
    HIDDEN: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute ``routed + bf16(sigmoid(gate_logit)) * shared`` into ``OUT``."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    offs = row * HIDDEN + cols
    g_raw = tl.load(GATE_LOGIT + row * GATE_STRIDE).to(tl.float32)
    g = (1.0 / (1.0 + tl.exp(-g_raw))).to(tl.bfloat16).to(tl.float32)
    r = tl.load(ROUTED + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(SHARED + offs, mask=mask, other=0.0).to(tl.float32)
    out = (r + (g * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + offs, out, mask=mask)


@dataclass(frozen=True)
class RouterScratch:
    """Caller-owned routing output buffers for ``top_k`` expert selection."""

    ids: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        top_k: int = 10,
    ) -> RouterScratch:
        if tokens <= 0 or top_k <= 0:
            raise ValueError("router capacity and top_k must be positive")
        return cls(
            ids=torch.zeros((tokens, top_k), dtype=torch.int32, device=device),
            weights=torch.zeros((tokens, top_k), dtype=torch.float32, device=device),
        )

    def rows(self, tokens: int) -> RouterScratch:
        return RouterScratch(self.ids[:tokens], self.weights[:tokens])


@dataclass(frozen=True)
class SharedExpertScratch:
    """Caller-owned shared expert scratch with separate contiguous ``gate`` and ``up`` buffers."""

    gate: torch.Tensor
    up: torch.Tensor
    gate_up_concat: torch.Tensor
    intermediate: torch.Tensor
    projected: torch.Tensor
    gate_logits: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        intermediate: int = 640,
        hidden_size: int = 2560,
    ) -> SharedExpertScratch:
        if tokens <= 0:
            raise ValueError("shared expert capacity must be positive")
        return cls(
            gate=torch.zeros((tokens, intermediate), dtype=torch.bfloat16, device=device),
            up=torch.zeros((tokens, intermediate), dtype=torch.bfloat16, device=device),
            gate_up_concat=torch.zeros((tokens, 2 * intermediate), dtype=torch.bfloat16, device=device),
            intermediate=torch.zeros((tokens, intermediate), dtype=torch.bfloat16, device=device),
            projected=torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=device),
            gate_logits=torch.zeros((tokens, 1), dtype=torch.bfloat16, device=device),
            output=torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=device),
        )

    def rows(self, tokens: int) -> SharedExpertScratch:
        if not 0 < tokens <= self.gate.shape[0]:
            raise ValueError("shared expert rows exceed scratch capacity")
        return SharedExpertScratch(
            *(getattr(self, field)[:tokens] for field in self.__dataclass_fields__)
        )


@dataclass(frozen=True)
class QwenMoeScratch:
    """Caller-owned scratch for routed and shared MoE execution."""

    router_and_gate_logits: torch.Tensor
    router_logits: torch.Tensor
    router: RouterScratch
    routed_output: torch.Tensor
    output: torch.Tensor
    shared: SharedExpertScratch

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        intermediate: int = 640,
        hidden_size: int = 2560,
        num_experts: int = 512,
        top_k: int = 10,
        output: torch.Tensor | None = None,
    ) -> QwenMoeScratch:
        if tokens <= 0:
            raise ValueError("MoE capacity must be positive")
        padded_router_rows = ((num_experts + 1 + 15) // 16) * 16
        router_and_gate = torch.zeros(
            (tokens, padded_router_rows), dtype=torch.bfloat16, device=device
        )
        return cls(
            router_and_gate_logits=router_and_gate,
            router_logits=router_and_gate[:, :num_experts],
            router=RouterScratch.allocate(tokens, device, top_k=top_k),
            routed_output=torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=device),
            output=(
                torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=device)
                if output is None
                else output
            ),
            shared=SharedExpertScratch.allocate(
                tokens, device, intermediate=intermediate, hidden_size=hidden_size
            ),
        )

    def rows(self, tokens: int) -> QwenMoeScratch:
        if not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("MoE rows exceed scratch capacity")
        return QwenMoeScratch(
            self.router_and_gate_logits[:tokens],
            self.router_logits[:tokens],
            self.router.rows(tokens),
            self.routed_output[:tokens],
            self.output[:tokens],
            self.shared.rows(tokens),
        )


class PreparedSharedExpert:
    """TP=1 SM80/SM86/SM89 shared SwiGLU expert wiring ``PairedTrellisProjection`` for ``gate+up``."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: SharedExpertWeights,
        *,
        session: PreparationSession,
        name: str,
        scratch: SharedExpertScratch | None = None,
        projection_workspace: ScratchArena | torch.Tensor | None = None,
        compute_gate: bool = True,
    ) -> None:
        self.tokens = int(source.shape[0])
        self.hidden_size = int(source.shape[1])
        self.device = source.device
        self.intermediate = (
            int(weights.down.shape[1])
            if isinstance(weights.down, torch.Tensor)
            else int(weights.down.in_features)
        )
        self.scratch = (
            SharedExpertScratch.allocate(
                self.tokens,
                source.device,
                intermediate=self.intermediate,
                hidden_size=self.hidden_size,
            )
            if scratch is None
            else scratch.rows(self.tokens)
        )

        self.paired_gate_up: Any = None
        self.gate_up_proj: Any = None
        self._gate_up_concat_buf: torch.Tensor | None = None
        if (
            isinstance(weights.gate_up, GroupedLinearWeights)
            and len(weights.gate_up.parts) == 2
            and isinstance(weights.gate_up.parts[0], EXL3TrellisWeight)
            and isinstance(weights.gate_up.parts[1], EXL3TrellisWeight)
        ):
            self.paired_gate_up = prepare_paired_projection(
                source,
                weights.gate_up.parts[0],
                weights.gate_up.parts[1],
                self.scratch.gate,
                self.scratch.up,
                session=session,
                name=f"{name}.gate_up",
                workspace=projection_workspace,
            )
        else:
            self._gate_up_concat_buf = self.scratch.gate_up_concat
            self.gate_up_proj = prepare_projection(
                source,
                weights.gate_up,
                self._gate_up_concat_buf,
                session=session,
                name=f"{name}.gate_up",
                workspace=projection_workspace,
            )

        self.down_proj = prepare_projection(
            self.scratch.intermediate,
            weights.down,
            self.scratch.projected,
            session=session,
            name=f"{name}.down",
            workspace=projection_workspace,
        )
        self.gate_proj: UnquantizedProjection | None = (
            UnquantizedProjection(
                source,
                weights.gate,
                self.scratch.gate_logits,
                session=session,
                name=f"{name}.shared_gate",
            )
            if compute_gate
            else None
        )
        block = 256
        self._swiglu_grid = (self.tokens, triton.cdiv(self.intermediate, block), 1)
        self._swiglu_opts = dict(INTER=self.intermediate, BLOCK=block, num_warps=4)
        with torch.cuda.device(self.device):
            self._swiglu_compiled = prepare_triton(
                _swiglu_separate_bf16_kernel,
                (self.scratch.gate, self.scratch.up, self.scratch.intermediate),
                self._swiglu_grid,
                **self._swiglu_opts,
            ).compiled

    def __call__(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.paired_gate_up is not None:
            self.paired_gate_up(source, output_a=self.scratch.gate, output_b=self.scratch.up)
        else:
            assert self.gate_up_proj is not None and self._gate_up_concat_buf is not None
            self.gate_up_proj(source, output=self._gate_up_concat_buf)
            self.scratch.gate.copy_(self._gate_up_concat_buf[:, : self.intermediate])
            self.scratch.up.copy_(self._gate_up_concat_buf[:, self.intermediate :])
        with torch.cuda.device(self.device):
            launch_triton(
                _swiglu_separate_bf16_kernel,
                self._swiglu_compiled,
                (self.scratch.gate, self.scratch.up, self.scratch.intermediate),
                self._swiglu_grid,
                **self._swiglu_opts,
            )
        self.down_proj(self.scratch.intermediate, output=self.scratch.projected)
        if self.gate_proj is not None:
            self.gate_proj(source, output=self.scratch.gate_logits)
        return self.scratch.projected, self.scratch.gate_logits


class PreparedQwenMoE:
    """TP=1 SM80/SM86/SM89 Qwen3.8 MoE combining batched mixed-rate EXL3 routed + paired shared experts."""

    def __init__(
        self,
        source: torch.Tensor,
        weights: QwenMoeWeights,
        *,
        session: PreparationSession,
        name: str,
        scratch: QwenMoeScratch | None = None,
        workspace: ScratchArena | torch.Tensor | None = None,
        projection_workspace: ScratchArena | torch.Tensor | None = None,
        top_k: int = 10,
        reserve_sms: int = 0,
    ) -> None:
        self.tokens = int(source.shape[0])
        self.hidden_size = int(source.shape[1])
        self.device = source.device
        self.num_experts = int(weights.router.shape[0])
        self.top_k = int(top_k)
        self.scratch = (
            QwenMoeScratch.allocate(
                self.tokens,
                source.device,
                intermediate=int(weights.experts.intermediate_size),
                hidden_size=self.hidden_size,
                num_experts=self.num_experts,
                top_k=self.top_k,
            )
            if scratch is None
            else scratch.rows(self.tokens)
        )
        self._use_packed_router_gate = (
            weights.packed_router_gate is not None
            and tuple(weights.packed_router_gate.shape)
            == (int(self.scratch.router_and_gate_logits.shape[1]), self.hidden_size)
        )
        if self._use_packed_router_gate:
            assert weights.packed_router_gate is not None
            self.router_proj = UnquantizedProjection(
                source,
                weights.packed_router_gate,
                self.scratch.router_and_gate_logits,
                session=session,
                name=f"{name}.router_and_gate",
            )
            self._router_logits_buf = self.scratch.router_logits
            self._packed_gate_logits: torch.Tensor | None = (
                self.scratch.router_and_gate_logits[:, self.num_experts : self.num_experts + 1]
            )
        else:
            self._router_logits_buf = self.scratch.router_logits
            self.router_proj = UnquantizedProjection(
                source,
                weights.router,
                self._router_logits_buf,
                session=session,
                name=f"{name}.router",
            )
            self._packed_gate_logits = None
        self.shared = PreparedSharedExpert(
            source,
            weights.shared,
            session=session,
            name=f"{name}.shared",
            scratch=self.scratch.shared,
            projection_workspace=projection_workspace,
            compute_gate=not self._use_packed_router_gate,
        )
        if isinstance(weights.experts, EXL3MixedRateSwiGLURoutedExpertsWeight):
            self.experts: Any = PreparedEXL3MixedRateSwiGLURoutedExperts(
                source,
                weights.experts,
                self.scratch.router.ids,
                self.scratch.router.weights,
                self.scratch.routed_output,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
                reserve_sms=reserve_sms,
            )
        elif isinstance(weights.experts, EXL3DynamicLRUSwiGLURoutedExpertsWeight):
            self.experts = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
                source,
                weights.experts,
                self.scratch.router.ids,
                self.scratch.router.weights,
                self.scratch.routed_output,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
                reserve_sms=reserve_sms,
            )
        elif isinstance(weights.experts, EXL3SwiGLURoutedExpertsWeight):
            self.experts = PreparedEXL3SwiGLURoutedExperts(
                source,
                weights.experts,
                self.scratch.router.ids,
                self.scratch.router.weights,
                self.scratch.routed_output,
                session=session,
                name=f"{name}.experts",
                workspace=workspace,
                reserve_sms=reserve_sms,
            )
        else:
            raise TypeError(f"unsupported Qwen3.8 routed experts weight type: {type(weights.experts).__name__}")

        block_e = max(16, int(triton.next_power_of_2(self.num_experts)))
        block_k = max(16, int(triton.next_power_of_2(self.top_k)))
        logits_stride = int(self._router_logits_buf.stride(0))
        self._route_grid = (self.tokens, 1, 1)
        self._route_opts_all = dict(
            NUM_EXPERTS=self.num_experts,
            LOGITS_STRIDE=logits_stride,
            BLOCK_E=block_e,
            TOP_K=self.top_k,
            BLOCK_K=block_k,
            HAS_VALID_COUNT=False,
            num_warps=4,
        )
        self._route_opts_masked = dict(
            NUM_EXPERTS=self.num_experts,
            LOGITS_STRIDE=logits_stride,
            BLOCK_E=block_e,
            TOP_K=self.top_k,
            BLOCK_K=block_k,
            HAS_VALID_COUNT=True,
            num_warps=4,
        )
        dummy_valid = self.scratch.router.ids.reshape(-1)[:1]
        gate_logits_buf = (
            self._packed_gate_logits
            if self._packed_gate_logits is not None
            else self.scratch.shared.gate_logits
        )
        block = 256
        self._combine_grid = (self.tokens, triton.cdiv(self.hidden_size, block), 1)
        self._combine_opts = dict(
            HIDDEN=self.hidden_size,
            GATE_STRIDE=int(gate_logits_buf.stride(0)),
            BLOCK=block,
            num_warps=4,
        )
        with torch.cuda.device(self.device):
            self._route_compiled_all = prepare_triton(
                _softmax_topk_renorm_bf16_kernel,
                (
                    self._router_logits_buf,
                    self.scratch.router.ids,
                    self.scratch.router.weights,
                    dummy_valid,
                ),
                self._route_grid,
                **self._route_opts_all,
            ).compiled
            self._route_compiled_masked = prepare_triton(
                _softmax_topk_renorm_bf16_kernel,
                (
                    self._router_logits_buf,
                    self.scratch.router.ids,
                    self.scratch.router.weights,
                    dummy_valid,
                ),
                self._route_grid,
                **self._route_opts_masked,
            ).compiled
            self._combine_compiled = prepare_triton(
                _combine_routed_shared_bf16_kernel,
                (
                    self.scratch.routed_output,
                    self.scratch.shared.projected,
                    gate_logits_buf,
                    self.scratch.output,
                ),
                self._combine_grid,
                **self._combine_opts,
            ).compiled

    def dynamic_lru_prefill_ops(self) -> tuple[Any, ...]:
        """Return staged-prefill Dynamic-LRU MoE ops in execution order for this layer."""
        if getattr(self.experts, "is_staged_prefill", False):
            return (self.experts,)
        getter = getattr(self.experts, "dynamic_lru_prefill_ops", None)
        if callable(getter):
            return tuple(getter())
        return ()

    def _route_topk(
        self,
        logits: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.cuda.device(self.device):
            if num_valid_tokens is None:
                launch_triton(
                    _softmax_topk_renorm_bf16_kernel,
                    self._route_compiled_all,
                    (
                        logits,
                        self.scratch.router.ids,
                        self.scratch.router.weights,
                        self.scratch.router.ids,
                    ),
                    self._route_grid,
                    **self._route_opts_all,
                )
            else:
                if num_valid_tokens.dtype != torch.int32:
                    raise ValueError(
                        f"PreparedQwenMoE num_valid_tokens must be int32, got {num_valid_tokens.dtype}"
                    )
                launch_triton(
                    _softmax_topk_renorm_bf16_kernel,
                    self._route_compiled_masked,
                    (
                        logits,
                        self.scratch.router.ids,
                        self.scratch.router.weights,
                        num_valid_tokens,
                    ),
                    self._route_grid,
                    **self._route_opts_masked,
                )
        return self.scratch.router.ids, self.scratch.router.weights

    def __call__(
        self,
        source: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst = self.scratch.output if output is None else output
        if self._use_packed_router_gate:
            self.router_proj(source, output=self.scratch.router_and_gate_logits)
        else:
            self.router_proj(source, output=self._router_logits_buf)
        ids, wts = self._route_topk(self._router_logits_buf, num_valid_tokens=num_valid_tokens)
        if getattr(self.experts, "supports_async_decode_overlap", False):
            if num_valid_tokens is not None and num_valid_tokens.dtype != torch.int32:
                raise ValueError(
                    f"PreparedQwenMoE num_valid_tokens must be int32, got {num_valid_tokens.dtype}"
                )
            self.experts.begin_async_decode_overlap(ids, wts, num_valid_tokens=num_valid_tokens)
            shared_proj, shared_gate = self.shared(source)
            self.experts.run_static_decode_buckets(source, num_valid_tokens=num_valid_tokens)
            self.experts.finish_async_decode_overlap(
                source, wts, output=self.scratch.routed_output
            )
        else:
            self.experts(source, ids, wts, output=self.scratch.routed_output)
            shared_proj, shared_gate = self.shared(source)
        gate_logits = (
            self._packed_gate_logits if self._packed_gate_logits is not None else shared_gate
        )
        direct_dst = dst.is_contiguous() and int(dst.data_ptr()) % 16 == 0
        combine_dst = dst if direct_dst else self.scratch.output
        with torch.cuda.device(self.device):
            launch_triton(
                _combine_routed_shared_bf16_kernel,
                self._combine_compiled,
                (self.scratch.routed_output, shared_proj, gate_logits, combine_dst),
                self._combine_grid,
                **self._combine_opts,
            )
        if not direct_dst:
            dst.copy_(combine_dst)
        return dst


__all__ = [
    "PreparedQwenMoE",
    "PreparedSharedExpert",
    "QwenMoeScratch",
    "RouterScratch",
    "SharedExpertScratch",
]
