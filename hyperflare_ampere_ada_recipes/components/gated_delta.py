# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen GDN projections, convolution, recurrence, and output gating for SM80/SM86/SM89.

Uses ``b12x.sequence.{short_conv, gdn_decode, gdn_prefill}`` and
``components.gated_norm.PreparedGatedRMSNorm`` for single-GPU (TP=1) Ampere and
Ada execution. When ``in_proj_qkv`` and ``in_proj_z`` are EXL3 MUL1 weights
(passed either separately or as a 2-part ``GroupedLinearWeights``), dispatches
them through ``PairedTrellisProjection`` directly into separate contiguous
``projected_qkv`` and ``z`` scratch buffers with zero copy overhead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import itertools
from types import SimpleNamespace
from typing import Any
import weakref

import torch
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, short_conv
from b12x.sequence.gdn_decode import gdn_decode_out
from b12x.sequence.short_conv import short_conv_out
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import declare, register_finalizer

from . import gdn_prefill_sm8x
from .exl3 import EXL3TrellisWeight
from .gated_norm import PreparedGatedRMSNorm
from .gdn_prefill_sm8x import gdn_prefill_out
from .gdn_recovery import GDNRecords, PreparedRecoveredRecurrence
from .linear import (
    GroupedLinearWeights,
    UnquantizedProjection,
    prepare_paired_projection,
    prepare_projection,
)
from .recurrent import DeltaMetadata, DeltaState, prepare_sequence_binding

QKVZBA_ROW_ALIGNMENT = 32

_FUSED_OWNERS: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
_FUSED_HANDLES = itertools.count()


@torch.library.custom_op(
    "flare::gdn_record_fused",
    mutates_args=("output", "delta", "keys", "decay", "convolution_state", "q_norm"),
)
def _record_gdn_fused(
    reads: list[torch.Tensor],
    recurrent_state: torch.Tensor,
    output: torch.Tensor,
    delta: torch.Tensor,
    keys: torch.Tensor,
    decay: torch.Tensor,
    convolution_state: torch.Tensor,
    q_norm: torch.Tensor | None,
    handle: int,
) -> None:
    """Run short convolution, scalar-GDN recovery verification, and gated RMSNorm in one launch."""
    _FUSED_OWNERS[handle].run_fused_verify(
        reads,
        recurrent_state,
        output,
        delta,
        keys,
        decay,
        convolution_state,
        q_norm=q_norm,
    )


@_record_gdn_fused.register_fake
def _fake_record_gdn_fused(
    reads,
    recurrent_state,
    output,
    delta,
    keys,
    decay,
    convolution_state,
    q_norm,
    handle,
):
    pass


def _register_fused_verify(owner: Any) -> int:
    handle = next(_FUSED_HANDLES)
    _FUSED_OWNERS[handle] = owner
    return handle


@dataclass(frozen=True)
class GDNState(DeltaState):
    """Persistent chronological convolution history and transposed FP32 recurrence.

    Recurrence slots have shape ``[slot, value_heads, 128, 128]``.
    Slot zero is reserved as the recurrence null index. Fresh decode slots must
    be zeroed by cache maintenance before replay; prefill selects null initial
    state through metadata. Convolution fresh flags discard prior history.
    """

    @classmethod
    def allocate(
        cls,
        slots: int,
        device: torch.device,
        *,
        speculative_tokens: int = 0,
        world_size: int = 1,
        key_heads: int = 16,
        value_heads: int = 48,
    ) -> GDNState:
        if key_heads <= 0 or value_heads <= 0 or key_heads % world_size or value_heads % world_size:
            raise ValueError("GDN head counts must be positive multiples of world_size")
        local_k, local_v = key_heads // world_size, value_heads // world_size
        return super().allocate(
            slots,
            device,
            heads=local_v,
            channels=(2 * local_k + local_v) * 128,
            speculative_tokens=speculative_tokens,
        )


@dataclass(frozen=True)
class GDNScratch:
    """Caller-owned graph operands reusable across serialized decoder layers."""

    projected_qkv: torch.Tensor
    convolved_qkv: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    recurrence: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    projected_qkvz: torch.Tensor | None
    projected_ba: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        world_size: int = 1,
        hidden_size: int = 2560,
        key_heads: int = 16,
        value_heads: int = 48,
        buffers=None,
        output: torch.Tensor | None = None,
        separate_qkv_z: bool = True,
    ) -> GDNScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("GDN token capacity must be positive")
        if key_heads <= 0 or value_heads <= 0 or key_heads % world_size or value_heads % world_size:
            raise ValueError("GDN head counts must be positive multiples of world_size")
        local_k, local_v = key_heads // world_size, value_heads // world_size
        conv_dim = (2 * local_k + local_v) * 128
        v_dim = local_v * 128
        qkvz_dim = conv_dim + v_dim
        ba_dim = 2 * local_v

        def _zeros(width: int) -> torch.Tensor:
            return (
                torch.zeros((tokens, width), device=device, dtype=torch.bfloat16)
                if buffers is None
                else buffers.zeros((tokens, width), torch.bfloat16)
            )

        if separate_qkv_z:
            projected_qkv = _zeros(conv_dim)
            z = _zeros(v_dim)
            projected_qkvz = None
        else:
            projected_qkvz = _zeros(qkvz_dim)
            projected_qkv = projected_qkvz[:, :conv_dim]
            z = projected_qkvz[:, conv_dim:]
        ba = _zeros(ba_dim)
        convolved = _zeros(conv_dim)
        recurrence = _zeros(v_dim)
        gated = _zeros(v_dim)
        out_buf = _zeros(hidden_size) if output is None else output
        return cls(
            projected_qkv=projected_qkv,
            convolved_qkv=convolved,
            z=z,
            a=ba[:, local_v:],
            b=ba[:, :local_v],
            recurrence=recurrence,
            gated=gated,
            output=out_buf,
            projected_qkvz=projected_qkvz,
            projected_ba=ba,
        )

    def rows(self, tokens: int) -> GDNScratch:
        if type(tokens) is not int or not 0 < tokens <= self.projected_qkv.shape[0]:
            raise ValueError("GDN rows exceed scratch capacity")
        return GDNScratch(
            *(
                None if (val := getattr(self, f.name)) is None else val[:tokens]
                for f in fields(self)
            )
        )


def _validate_geometry(module: torch.nn.Module) -> None:
    key_heads = getattr(module, "num_k_heads", None)
    value_heads = getattr(module, "num_v_heads", None)
    if (
        type(key_heads) is not int
        or type(value_heads) is not int
        or key_heads <= 0
        or value_heads <= 0
        or value_heads % key_heads != 0
    ):
        raise ValueError(
            "GDN geometry requires positive key/value head counts with value_heads divisible by key_heads"
        )
    required = {
        "head_k_dim": 128,
        "head_v_dim": 128,
        "conv_dim": (2 * key_heads + value_heads) * 128,
    }
    if any(getattr(module, attr, None) != expected for attr, expected in required.items()):
        raise ValueError("GDN requires head_k_dim=128, head_v_dim=128, and matching conv_dim")
    if getattr(module.norm, "activation", "silu") not in ("silu", "swish", "sigmoid"):
        raise ValueError("GDN output norm requires SiLU or sigmoid activation")


def _extract_paired_qkv_z_weights(
    projections: Mapping[str, Any],
) -> tuple[Any, Any] | None:
    """Return ``(w_qkv, w_z)`` when ``projections`` exposes separate or 2-part EXL3 QKV and Z weights."""
    if "in_proj_qkv" in projections and "in_proj_z" in projections:
        return projections["in_proj_qkv"], projections["in_proj_z"]
    qkvz = projections.get("in_proj_qkvz")
    if (
        isinstance(qkvz, GroupedLinearWeights)
        and len(qkvz.parts) == 2
        and isinstance(qkvz.parts[0], EXL3TrellisWeight)
        and isinstance(qkvz.parts[1], EXL3TrellisWeight)
    ):
        return qkvz.parts[0], qkvz.parts[1]
    return None


class PreparedGDN:
    """TP=1 SM80/SM86/SM89 prepared Gated Delta Net linear-attention layer."""

    def __init__(
        self,
        module: torch.nn.Module,
        projections: Mapping[str, Any],
        source: torch.Tensor,
        scratch: GDNScratch,
        state: GDNState,
        metadata: DeltaMetadata,
        *,
        mode: str,
        session: PreparationSession,
        name: str,
        checkpoint_export: bool = False,
        workspace: ScratchArena | torch.Tensor | None = None,
        projection_workspace: ScratchArena | torch.Tensor | None = None,
        records: GDNRecords | None = None,
        in_place: bool = False,
        gdn_buffers=None,
        prepare_projections: bool = True,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"unsupported GDN mode {mode!r}; expected 'decode' or 'prefill'")
        if checkpoint_export and mode != "prefill":
            raise ValueError("GDN checkpoint export is only supported in prefill mode")
        _validate_geometry(module)
        self.module = module
        self.mode = mode
        self.state = state
        self.metadata: DeltaMetadata | None = metadata
        self.scratch: GDNScratch | None = scratch
        self._binding_workspace = workspace
        self.device = source.device
        self.tokens = int(source.shape[0])
        self.key_heads = int(module.num_k_heads)
        self.value_heads = int(module.num_v_heads)
        self.conv_dim = int(module.conv_dim)
        self.v_dim = self.value_heads * 128
        self.qkvz_dim = self.conv_dim + self.v_dim
        self.ba_dim = 2 * self.value_heads
        self.sequences = int(metadata.convolution_slots.shape[0])
        columns = int(metadata.state_indices.shape[1])
        self.speculative_tokens = int(state.convolution.shape[2]) - 3

        self.paired_qkv_z: Any = None
        self.fused_qkvz = False
        self.projections: dict[str, Any] = {}
        if prepare_projections:
            pair = _extract_paired_qkv_z_weights(projections)
            if pair is not None and scratch.projected_qkv.is_contiguous() and scratch.z.is_contiguous():
                w_qkv, w_z = pair
                self.paired_qkv_z = prepare_paired_projection(
                    source,
                    w_qkv,
                    w_z,
                    scratch.projected_qkv,
                    scratch.z,
                    session=session,
                    name=f"{name}.in_proj_qkv_z",
                    workspace=projection_workspace,
                )
            elif "in_proj_qkvz" in projections:
                self.fused_qkvz = True
                if scratch.projected_qkvz is None:
                    raise ValueError("fused in_proj_qkvz requires GDNScratch.projected_qkvz")
                self.projections["in_proj_qkvz"] = prepare_projection(
                    source,
                    projections["in_proj_qkvz"],
                    scratch.projected_qkvz,
                    session=session,
                    name=f"{name}.in_proj_qkvz",
                    workspace=projection_workspace,
                )
            else:
                self.projections["in_proj_qkv"] = prepare_projection(
                    source,
                    projections["in_proj_qkv"],
                    scratch.projected_qkv,
                    session=session,
                    name=f"{name}.in_proj_qkv",
                    workspace=projection_workspace,
                )
                self.projections["in_proj_z"] = prepare_projection(
                    source,
                    projections["in_proj_z"],
                    scratch.z,
                    session=session,
                    name=f"{name}.in_proj_z",
                    workspace=projection_workspace,
                )

            in_proj_ba = projections.get("in_proj_ba")
            if in_proj_ba is None:
                in_proj_ba = torch.cat(
                    (projections["in_proj_b"], projections["in_proj_a"]), dim=0
                ).contiguous()
            self.projections["in_proj_ba"] = UnquantizedProjection(
                source,
                in_proj_ba,
                scratch.projected_ba,
                session=session,
                name=f"{name}.in_proj_ba",
            )
            self.projections["out_proj"] = prepare_projection(
                scratch.gated,
                projections["out_proj"],
                scratch.output,
                session=session,
                name=f"{name}.out_proj",
                workspace=projection_workspace,
            )

        self.conv_weight = module.conv1d.weight.squeeze(1)
        conv_args = {
            "x": scratch.projected_qkv,
            "conv_weight": self.conv_weight,
            "query_start_loc": metadata.query_start_loc,
            "state_slot_ids": metadata.convolution_slots,
            "state_is_fresh": metadata.fresh,
            "num_accepted_tokens": metadata.accepted_tokens,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "conv_state": state.convolution,
            "out": scratch.convolved_qkv,
        }
        conv_caps = short_conv.Caps(
            device=self.device,
            mode=mode,
            channels=self.conv_dim,
            kernel_size=4,
            max_tokens=self.tokens,
            max_seqs=self.sequences,
            max_state_slots=int(state.convolution.shape[0]),
            max_speculative_tokens=self.speculative_tokens,
        )
        self.conv_plan = short_conv.plan(
            conv_caps,
            invocation=short_conv.invocation_from_tensors(**conv_args),
        )
        self.fused_verify_plan = None
        self.fused_verify = None
        self._fused_verify_examples = None
        self._fused_verify_q_norm_spec = None
        self._fused_verify_q_norm = None
        self._bound_records = None
        use_b12x_fused_verify = (
            mode == "decode"
            and records is not None
            and self.speculative_tokens >= 1
            and columns <= 8
            and columns <= records.delta.shape[2] <= 16
        )
        fused_convolution = (
            not use_b12x_fused_verify
            and mode == "decode"
            and records is not None
            and metadata.state_indices.shape[1] > 1
        )
        self.conv_binding = None
        if use_b12x_fused_verify:
            gdn_query = gdn_decode.GdnQuery(
                gate_activation=module.norm.activation,
                qk_l2norm=True,
                state_dtype="float32",
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                max_seqs=self.sequences,
                max_tokens=self.tokens,
                state_index_columns=columns,
                max_state_slots=int(state.recurrent.shape[0]),
                null_state_index=0,
                decay_mode="scalar_gdn",
                a_log_dtype=str(module.A_log.dtype).removeprefix("torch."),
                dt_bias_dtype=str(module.dt_bias.dtype).removeprefix("torch."),
                norm_weight_dtype=str(module.norm.weight.dtype).removeprefix("torch."),
                state_indices_dtype=str(metadata.state_indices.dtype).removeprefix("torch."),
            )
            self.fused_verify_plan = gdn_decode.plan_kda_fused_verify(
                gdn_query,
                self.conv_plan,
                conv_weight=self.conv_weight,
                norm_weight=module.norm.weight,
                conv_state=state.convolution,
                decay_mode="scalar_gdn",
                round_normalized=True,
                record_width=int(records.delta.shape[2]),
            )
            declare(
                session,
                (
                    self.fused_verify_plan.request(
                        name=f"{name}.fused_verify",
                        prepare_call=lambda _state: PreparedCall(run=lambda: None),
                    ),
                ),
            )
            self._fused_verify_examples = (
                SimpleNamespace(
                    a=scratch.a,
                    b=scratch.b,
                    A_log=module.A_log,
                    dt_bias=module.dt_bias,
                    recurrent_state=state.recurrent,
                    query_start_loc=metadata.query_start_loc,
                    num_accepted_tokens=metadata.accepted_tokens,
                    state_indices=metadata.state_indices,
                    num_seqs=metadata.num_seqs,
                    num_tokens=metadata.num_tokens,
                    output=scratch.gated.view(self.tokens, self.value_heads, 128),
                    z=scratch.z.view(self.tokens, self.value_heads, 128),
                    norm_weight=module.norm.weight,
                    delta_cache=records.delta,
                    keys_cache=records.keys,
                    decay_cache=records.decay,
                ),
                SimpleNamespace(
                    x=scratch.projected_qkv,
                    conv_weight=self.conv_weight,
                    state_slot_ids=metadata.convolution_slots,
                    state_is_fresh=metadata.fresh,
                    num_accepted_tokens=metadata.accepted_tokens,
                    conv_state=state.convolution,
                    query_start_loc=metadata.query_start_loc,
                    num_seqs=metadata.num_seqs,
                    num_tokens=metadata.num_tokens,
                ),
            )
            self._bound_records = records
            self.fused_handle = _register_fused_verify(self)
            register_finalizer(session, self._finalize_fused_verify, workspace=workspace)
            self.conv_plan = None
        elif fused_convolution:
            self.conv_plan = None
        else:
            self.conv_binding = prepare_sequence_binding(
                self.conv_plan,
                conv_args,
                session=session,
                name=f"{name}.short_conv",
                public_bind=short_conv.bind,
                bind_plan=True,
                workspace=workspace,
                mode=mode,
                set_binding=lambda binding: setattr(self, "conv_binding", binding),
            )

        common = {
            "A_log": module.A_log,
            "dt_bias": module.dt_bias,
            "recurrent_state": state.recurrent,
            "num_seqs": metadata.num_seqs,
            "num_tokens": metadata.num_tokens,
            "output": (scratch.gated if mode == "decode" else scratch.recurrence).view(
                self.tokens, self.value_heads, 128
            ),
            "a": scratch.a,
            "b": scratch.b,
        }
        self.recovered: PreparedRecoveredRecurrence | None = None
        self.recurrent_plan = None
        self.recurrent_binding = None
        self.workspace = None
        if use_b12x_fused_verify:
            pass
        elif mode == "decode" and (records is not None or in_place):
            self.recovered = PreparedRecoveredRecurrence(
                mixed_qkv=scratch.convolved_qkv,
                a=scratch.a,
                b=scratch.b,
                A_log=module.A_log,
                dt_bias=module.dt_bias,
                state=state.recurrent,
                metadata=metadata,
                output=scratch.recurrence,
                records=records,
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                convolution=conv_args if fused_convolution else None,
                buffers=gdn_buffers,
            )
        elif mode == "decode":
            caps = gdn_decode.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=int(state.recurrent.shape[0]),
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                state_index_columns=columns,
                state_dtype=torch.float32,
                gate_activation=module.norm.activation,
                null_state_index=0,
            )
            args = dict(
                **common,
                mixed_qkv=scratch.convolved_qkv,
                z=scratch.z.view(self.tokens, self.value_heads, 128),
                norm_weight=module.norm.weight,
                query_start_loc=metadata.query_start_loc,
                num_accepted_tokens=metadata.accepted_tokens,
                state_indices=metadata.state_indices,
            )
            self.recurrent_plan = gdn_decode.plan(
                caps,
                invocation=gdn_decode.invocation_from_tensors(caps, **args),
            )
            operation = gdn_decode
        else:
            q_dim = self.key_heads * 128
            q_view = scratch.convolved_qkv[:, :q_dim].view(self.tokens, self.key_heads, 128)
            k_view = scratch.convolved_qkv[:, q_dim : 2 * q_dim].view(
                self.tokens, self.key_heads, 128
            )
            v_view = scratch.convolved_qkv[:, 2 * q_dim :].view(
                self.tokens, self.value_heads, 128
            )
            caps = gdn_prefill_sm8x.Caps(
                device=self.device,
                max_tokens=self.tokens,
                max_seqs=self.sequences,
                max_state_slots=int(state.recurrent.shape[0]),
                key_heads=self.key_heads,
                value_heads=self.value_heads,
                qk_l2norm=True,
                checkpoint_export=checkpoint_export,
                null_state_index=0,
            )
            args = dict(
                **common,
                q=q_view,
                k=k_view,
                v=v_view,
                cu_seqlens=metadata.query_start_loc,
                initial_state_indices=metadata.initial_state_indices,
                final_state_indices=metadata.final_state_indices,
                checkpoint_state_indices=metadata.checkpoint_state_indices,
                checkpoint_offsets=metadata.checkpoint_offsets,
            )
            self.recurrent_plan = gdn_prefill_sm8x.plan(
                caps,
                invocation=gdn_prefill_sm8x.invocation_from_tensors(**args),
            )
            operation = gdn_prefill_sm8x

        def _set_recurrent_binding(binding):
            self.recurrent_binding = binding
            self.workspace = binding.scratch

        if self.recovered is None and self.fused_verify_plan is None:
            self.recurrent_binding = prepare_sequence_binding(
                self.recurrent_plan,
                args,
                session=session,
                name=f"{name}.{mode}",
                public_bind=operation.bind,
                workspace=workspace,
                mode=mode,
                set_binding=_set_recurrent_binding,
                run_options={"eps": module.norm.variance_epsilon} if mode == "decode" else None,
            )

        if mode != "decode" or self.recovered is not None:
            self.output_norm = PreparedGatedRMSNorm(
                scratch.recurrence.view(self.tokens, self.value_heads, 128),
                scratch.z.view(self.tokens, self.value_heads, 128),
                module.norm.weight,
                scratch.gated.view(self.tokens, self.value_heads, 128),
                metadata.num_tokens,
                eps=module.norm.variance_epsilon,
                round_normalized=True,
                activation=module.norm.activation,
            )

    def _finalize_fused_verify(self) -> None:
        if self.fused_verify_plan is not None and self._fused_verify_examples is not None:
            binding_ns, conv_ns = self._fused_verify_examples
            self._fused_verify_q_norm_spec = next(
                (
                    spec
                    for spec in self.fused_verify_plan.scratch_specs()
                    if spec.name == "q_norm_scratch"
                ),
                None,
            )
            if (
                self._fused_verify_q_norm_spec is not None
                and not getattr(self, "_functional_requested", False)
            ):
                if isinstance(self._binding_workspace, ScratchArena):
                    (self._fused_verify_q_norm,) = self._binding_workspace.views(
                        (
                            self._fused_verify_q_norm_spec.shape,
                            self._fused_verify_q_norm_spec.dtype,
                        )
                    )
                else:
                    self._fused_verify_q_norm = torch.empty(
                        self._fused_verify_q_norm_spec.shape,
                        dtype=self._fused_verify_q_norm_spec.dtype,
                        device=self._fused_verify_q_norm_spec.device,
                    )
            self.fused_verify = gdn_decode.prepare_kda_fused_verify(
                binding_ns,
                conv_ns,
                retain_examples=False,
                plan=self.fused_verify_plan,
                decay_mode="scalar_gdn",
                round_normalized=True,
            )
            self._fused_verify_examples = None

    def run_fused_verify(
        self,
        reads,
        recurrent_state,
        output,
        delta,
        keys,
        decay,
        convolution_state,
        *,
        q_norm=None,
    ) -> None:
        (
            projected,
            a,
            b,
            z,
            A_log,
            dt_bias,
            norm_weight,
            conv_weight,
            query_start_loc,
            convolution_slots,
            fresh,
            accepted_tokens,
            state_indices,
            num_seqs,
            num_tokens,
        ) = reads
        binding = SimpleNamespace(
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            query_start_loc=query_start_loc,
            num_accepted_tokens=accepted_tokens,
            state_indices=state_indices,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=output,
            z=z,
            norm_weight=norm_weight,
            delta_cache=delta,
            keys_cache=keys,
            decay_cache=decay,
            q_norm_scratch=q_norm,
        )
        convolution = SimpleNamespace(
            x=projected,
            conv_weight=conv_weight,
            state_slot_ids=convolution_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=accepted_tokens,
            conv_state=convolution_state,
            query_start_loc=query_start_loc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
        )
        self.fused_verify.run_dynamic(
            binding,
            convolution,
            scale=128 ** -0.5,
            eps=self.module.norm.variance_epsilon,
        )

    def functional(self, *, session: PreparationSession, dynamic_metadata: bool = False) -> PreparedGDN:
        if getattr(self, "_functional_requested", False):
            return self
        self._functional_requested = True
        self._dynamic_metadata = dynamic_metadata
        self._functional_ready = False
        if self.paired_qkv_z is not None:
            self.paired_qkv_z.functional(session=session)
        for proj in self.projections.values():
            proj.functional(session=session)
        if self.recovered is not None:
            self.recovered.functional(dynamic_metadata=dynamic_metadata)
        if hasattr(self, "output_norm"):
            self.output_norm.functional(session=session, dynamic_live=dynamic_metadata)
        register_finalizer(session, self._finalize_functional, workspace=self._binding_workspace)
        return self

    def _finalize_functional(self) -> None:
        if getattr(self, "fused_verify_plan", None) is not None and self.fused_verify is None:
            self._finalize_fused_verify()
        if self.conv_binding is not None:
            self.convolution_scratch = tuple(
                (tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.conv_binding.gathered_state, self.conv_binding.request_ids)
            )
        if self.recovered is None and self.mode == "prefill" and self.recurrent_binding is not None:
            scratch = self.recurrent_binding.scratch
            self.recurrence_scratch = (tuple(scratch.shape), tuple(scratch.stride()), scratch.dtype)
        self.conv_binding = None
        self.recurrent_binding = None
        self.scratch = None
        self.workspace = None
        self._binding_workspace = None
        self._fused_verify_examples = None
        self._fused_verify_q_norm = None
        self._bound_records = None
        if getattr(self, "_dynamic_metadata", False):
            self.metadata = None
        self._functional_ready = True

    def _functional_sequence(self, projected, z, a, b, *, records=None, metadata=None):
        runtime_metadata = metadata
        metadata = self.metadata if metadata is None else metadata
        if metadata is None:
            raise ValueError("functional GDN requires metadata at invocation")
        state, module = self.state, self.module
        if self.fused_verify is not None:
            if records is None:
                raise ValueError("functional GDN fused verification requires correction records")
            gated = torch.empty(
                (self.tokens, self.value_heads, 128), dtype=torch.bfloat16, device=projected.device
            )
            q_norm_spec = self._fused_verify_q_norm_spec
            q_norm = (
                torch.empty(q_norm_spec.shape, dtype=q_norm_spec.dtype, device=projected.device)
                if q_norm_spec is not None
                else None
            )
            _record_gdn_fused(
                [
                    projected,
                    a,
                    b,
                    z.view_as(gated),
                    module.A_log,
                    module.dt_bias,
                    module.norm.weight,
                    self.conv_weight,
                    metadata.query_start_loc,
                    metadata.convolution_slots,
                    metadata.fresh,
                    metadata.accepted_tokens,
                    metadata.state_indices,
                    metadata.num_seqs,
                    metadata.num_tokens,
                ],
                state.recurrent,
                gated,
                records.delta,
                records.keys,
                records.decay,
                state.convolution,
                q_norm,
                self.fused_handle,
            )
            return gated.view(self.tokens, -1)
        if records is not None and self.recovered is None:
            raise ValueError("GDN correction records require a prepared verification recurrence")
        convolved = torch.empty(
            (self.tokens, self.conv_dim), dtype=torch.bfloat16, device=projected.device
        )
        if self.conv_plan is not None:
            gathered, request_ids = (
                torch.empty_strided(shape, stride, dtype=dtype, device=projected.device)
                for shape, stride, dtype in self.convolution_scratch
            )
            short_conv_out(
                projected,
                self.conv_weight,
                metadata.query_start_loc,
                metadata.convolution_slots,
                metadata.fresh,
                metadata.accepted_tokens,
                metadata.fresh,
                metadata.num_seqs,
                metadata.num_tokens,
                state.convolution,
                convolved,
                gathered,
                request_ids,
                None,
                self.conv_plan.handle,
            )
        if self.recovered is not None:
            recurrence = self.recovered(
                convolved, a, b, projected=projected, records=records, metadata=runtime_metadata
            )
        elif self.mode == "decode":
            gated = torch.empty(
                (self.tokens, self.value_heads, 128), dtype=torch.bfloat16, device=projected.device
            )
            gdn_decode_out(
                convolved,
                a,
                b,
                z.view_as(gated),
                module.A_log,
                module.dt_bias,
                module.norm.weight,
                state.recurrent,
                metadata.query_start_loc,
                metadata.accepted_tokens,
                metadata.state_indices,
                metadata.num_seqs,
                metadata.num_tokens,
                gated,
                module.norm.variance_epsilon,
                128 ** -0.5,
                0.0,
                self.recurrent_plan.handle,
            )
            return gated.view(self.tokens, -1)
        else:
            shape, stride, dtype = self.recurrence_scratch
            scratch_buf = torch.empty_strided(shape, stride, dtype=dtype, device=projected.device)
            recurrence = torch.empty(
                (self.tokens, self.value_heads, 128),
                dtype=torch.bfloat16,
                device=projected.device,
            )
            q_dim = self.key_heads * 128
            q_view = convolved[:, :q_dim].view(self.tokens, self.key_heads, 128)
            k_view = convolved[:, q_dim : 2 * q_dim].view(self.tokens, self.key_heads, 128)
            v_view = convolved[:, 2 * q_dim :].view(self.tokens, self.value_heads, 128)
            gdn_prefill_out(
                scratch_buf,
                q_view,
                k_view,
                v_view,
                a,
                b,
                module.A_log,
                module.dt_bias,
                state.recurrent,
                metadata.query_start_loc,
                metadata.initial_state_indices,
                metadata.final_state_indices,
                metadata.checkpoint_state_indices,
                metadata.checkpoint_offsets,
                metadata.num_seqs,
                metadata.num_tokens,
                recurrence,
                self.recurrent_plan.handle,
                128 ** -0.5,
                1e-6,
                None,
                None,
            )
        recurrence = recurrence.view(self.tokens, self.value_heads, 128)
        gated = self.output_norm(recurrence, z.view_as(recurrence), live=metadata.num_tokens)
        return (recurrence if gated is None else gated).view(self.tokens, -1)

    def __call__(
        self,
        source: torch.Tensor,
        *,
        records=None,
        metadata: DeltaMetadata | None = None,
    ) -> torch.Tensor:
        if getattr(self, "_functional_requested", False):
            if not self._functional_ready:
                raise RuntimeError("functional GDN requires completed sequence binding finalization")
            if self.paired_qkv_z is not None:
                projected, z = self.paired_qkv_z(source)
            elif self.fused_qkvz:
                qkvz = self.projections["in_proj_qkvz"](source)
                projected, z = qkvz.split((self.conv_dim, self.v_dim), dim=-1)
            else:
                projected = self.projections["in_proj_qkv"](source)
                z = self.projections["in_proj_z"](source)
            ba = self.projections["in_proj_ba"](source)
            b, a = ba.chunk(2, dim=-1)
            gated = self._functional_sequence(projected, z, a, b, records=records, metadata=metadata)
            return self.projections["out_proj"](gated)

        if records is not None or metadata is not None:
            raise ValueError("runtime GDN operands require functional execution")
        assert self.scratch is not None
        scratch = self.scratch
        if self.paired_qkv_z is not None:
            self.paired_qkv_z(source, output_a=scratch.projected_qkv, output_b=scratch.z)
        elif self.fused_qkvz:
            self.projections["in_proj_qkvz"](source)
        else:
            self.projections["in_proj_qkv"](source)
            self.projections["in_proj_z"](source)
        self.projections["in_proj_ba"](source)
        self.run_sequence()
        return self.projections["out_proj"](scratch.gated)

    def run_sequence(self) -> None:
        assert self.scratch is not None and self.metadata is not None
        scratch = self.scratch
        if self.fused_verify is not None:
            assert self._bound_records is not None
            self.run_fused_verify(
                [
                    scratch.projected_qkv,
                    scratch.a,
                    scratch.b,
                    scratch.z.view(self.tokens, self.value_heads, 128),
                    self.module.A_log,
                    self.module.dt_bias,
                    self.module.norm.weight,
                    self.conv_weight,
                    self.metadata.query_start_loc,
                    self.metadata.convolution_slots,
                    self.metadata.fresh,
                    self.metadata.accepted_tokens,
                    self.metadata.state_indices,
                    self.metadata.num_seqs,
                    self.metadata.num_tokens,
                ],
                self.state.recurrent,
                scratch.gated.view(self.tokens, self.value_heads, 128),
                self._bound_records.delta,
                self._bound_records.keys,
                self._bound_records.decay,
                self.state.convolution,
                q_norm=self._fused_verify_q_norm,
            )
            return
        if self.conv_binding is not None:
            short_conv.run(self.conv_binding)
        if self.recovered is not None:
            self.recovered()
            self.output_norm()
        elif self.mode == "decode":
            gdn_decode.run(self.recurrent_binding, eps=self.module.norm.variance_epsilon)
        else:
            gdn_prefill_sm8x.run(self.recurrent_binding)
            self.output_norm()


__all__ = ["GDNScratch", "GDNState", "PreparedGDN", "QKVZBA_ROW_ALIGNMENT"]
