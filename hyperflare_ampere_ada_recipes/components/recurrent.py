# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared fixed-address metadata and preparation for recurrent sequence kernels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer


@triton.jit
def _commit_convolution(Backing, Offsets, Rows, Counts, STRIDE: tl.constexpr,
                        CHANNELS: tl.constexpr, COLUMNS: tl.constexpr, BLOCK: tl.constexpr):
    layer, row, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(Counts + row)
    state = tl.load(Rows + row).to(tl.int64)
    channel = tile * BLOCK + tl.arange(0, BLOCK)
    live = (count > 1) & (state > 0) & (channel < CHANNELS)
    base = Backing + state * STRIDE + tl.load(Offsets + layer) + channel * COLUMNS
    first = tl.load(base + count - 1, live, other=0)
    second = tl.load(base + count, live, other=0)
    third = tl.load(base + count + 1, live, other=0)
    tl.store(base, first, live)
    tl.store(base + 1, second, live)
    tl.store(base + 2, third, live)


@dataclass(frozen=True)
class DeltaState:
    """Chronological BF16 convolution history and FP32 value-by-key recurrence."""

    convolution: torch.Tensor
    recurrent: torch.Tensor

    @classmethod
    def allocate(cls, slots, device, *, heads, channels, speculative_tokens=0):
        if type(slots) is not int or slots < 2:
            raise ValueError("delta state requires a null slot and at least one live state slot")
        if any(type(value) is not int or value <= 0 for value in (heads, channels)):
            raise ValueError("delta state requires positive head and convolution channel counts")
        if type(speculative_tokens) is not int or not 0 <= speculative_tokens <= 7:
            raise ValueError("delta state supports zero through seven speculative tokens")
        return cls(
            torch.zeros((slots, channels, 3 + speculative_tokens), dtype=torch.bfloat16, device=device),
            torch.zeros((slots, heads, 128, 128), dtype=torch.float32, device=device),
        )


@dataclass(frozen=True)
class DeltaMetadata:
    """Fixed-address device metadata updated by the native scheduler.

    Decode consumes ``state_indices[:, accepted_tokens - 1]`` and writes each
    query token's checkpoint to its corresponding column. Prefill uses explicit
    initial/final indices and can export a checkpoint at a multiple of 16 tokens.
    Live nonnegative slots must be unique and in range. Counts and packed query
    boundaries must fit their buffer capacities. These are scheduler invariants.
    """

    query_start_loc: torch.Tensor
    convolution_slots: torch.Tensor
    fresh: torch.Tensor
    accepted_tokens: torch.Tensor
    state_indices: torch.Tensor
    initial_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    checkpoint_state_indices: torch.Tensor
    checkpoint_offsets: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor

    @classmethod
    def allocate(
        cls, sequences: int, device: torch.device, *, verification_columns: int = 1
    ) -> DeltaMetadata:
        if type(sequences) is not int or sequences <= 0:
            raise ValueError("delta sequence capacity must be positive")
        if type(verification_columns) is not int or not 1 <= verification_columns < 1 << 31:
            raise ValueError("delta verification columns must be positive Int32 token lengths")

        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((sequences + 1,)),
            torch.full((sequences,), -1, dtype=torch.int64, device=device),
            zeros((sequences,), torch.bool),
            torch.ones(sequences, dtype=torch.int32, device=device),
            zeros((sequences, verification_columns), torch.int64),
            zeros((sequences,), torch.int64),
            zeros((sequences,), torch.int64),
            zeros((sequences,), torch.int64),
            zeros((sequences,)),
            zeros((1,)),
            zeros((1,)),
        )


class BenchmarkStateArena:
    """One full-stride semantic-state arena reused by serialized trials."""

    def __init__(
        self,
        template: torch.Tensor,
        *,
        storage: torch.Tensor | None = None,
        backed_slots: int | None = None,
    ):
        self.nbytes = template.shape[0] * template.stride(0) * template.element_size()
        self.backed_slots = (
            int(template.shape[0]) if backed_slots is None else int(backed_slots)
        )
        if self.backed_slots < 0 or self.backed_slots > int(template.shape[0]):
            raise ValueError("backed_slots must lie within template slot extent")
        self.borrowed_nbytes = 0 if storage is None else self.nbytes
        self.allocated_nbytes = self.nbytes - self.borrowed_nbytes
        if storage is None:
            storage = torch.empty(self.nbytes, dtype=torch.uint8, device=template.device)
        elif (
            not isinstance(storage, torch.Tensor)
            or storage.dtype != torch.uint8
            or not storage.is_contiguous()
            or storage.nbytes != self.nbytes
            or storage.device != template.device
        ):
            raise ValueError(
                "borrowed recurrent arena requires contiguous uint8 storage with the exact extent and device"
            )
        self.storage = storage.view(-1)

    def view(self, template: torch.Tensor) -> torch.Tensor:
        if (
            template.device != self.storage.device
            or template.shape[0] * template.stride(0) * template.element_size() != self.nbytes
        ):
            raise ValueError("benchmark state shape/device differs from its strided arena")
        extent = sum(
            (size - 1) * stride for size, stride in zip(template.shape, template.stride())
        ) + 1
        if extent * template.element_size() > self.nbytes:
            raise ValueError("benchmark state view exceeds its strided arena")
        return self.storage.view(template.dtype).as_strided(template.shape, template.stride())


def _benchmark_state_key(template: torch.Tensor) -> tuple[object, ...]:
    return (
        "delta_state",
        str(template.device),
        int(template.shape[0]),
        int(template.stride(0) * template.element_size()),
    )


def register_benchmark_state(
    session,
    template: torch.Tensor,
    *,
    storage: torch.Tensor,
    restore,
    backed_slots: int | None = None,
) -> None:
    """Borrow an unused hybrid pool during tuning and restore it before capture."""
    from ignition.preparation.tuning import RecordedPreparationSession

    if not isinstance(session, RecordedPreparationSession):
        raise TypeError("borrowing recurrent state requires RecordedPreparationSession")
    arena = BenchmarkStateArena(template, storage=storage, backed_slots=backed_slots)
    session.register_benchmark_resource(
        _benchmark_state_key(template),
        arena,
        restore=restore,
    )


def _strided_empty(template: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(
        template.shape, template.stride(), dtype=template.dtype, device=template.device
    )


def _packed_qkv(original: dict[str, torch.Tensor]):
    tensors = tuple(original[name] for name in ("q", "k", "v"))
    if len({tensor.untyped_storage().data_ptr() for tensor in tensors}) != 1:
        raise ValueError("recurrent prefill benchmark requires packed QKV storage")
    first = min(tensor.storage_offset() for tensor in tensors)
    end = max(
        tensor.storage_offset()
        + 1
        + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        for tensor in tensors
    )
    storage = torch.empty(end - first, dtype=tensors[0].dtype, device=tensors[0].device)
    views = {
        name: storage.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset() - first)
        for name, tensor in zip(("q", "k", "v"), tensors)
    }
    return storage, views


class RecurrentBenchmarkInputs:
    """Active recurrence and convolution operands with serving tensor layouts."""

    def __init__(self, original, *, mode, arena):
        self.mode, self.arena = mode, arena
        self.state_name = "conv_state" if "conv_state" in original else "recurrent_state"
        self.output_name = "out" if "out" in original else "output"
        immutable = {
            "A_log",
            "A",
            "D",
            "dt_bias",
            "norm_weight",
            "conv_weight",
            "conv_bias",
            "correction_cache",
            "kg_cache",
        }
        self.recording = "correction_cache" in original
        self.packed_source, packed_views = (
            _packed_qkv(original) if "q" in original else (None, {})
        )
        self.args = {}
        for name, value in original.items():
            if name in immutable:
                self.args[name] = value
            elif value is None:
                self.args[name] = None
            elif name == self.state_name:
                self.args[name] = arena.view(value)
            elif name in packed_views:
                self.args[name] = packed_views[name]
            else:
                self.args[name] = _strided_empty(value)
        self.state = self.args[self.state_name]
        source_name = (
            "x" if "x" in original else "mixed_qkv" if "mixed_qkv" in original else "q"
        )
        self.tokens = original[source_name].shape[0]
        self.sequences = (
            original.get("query_start_loc", original.get("cu_seqlens")).numel() - 1
        )
        self.live_sequences = min(self.tokens, self.sequences)
        quotient, remainder = divmod(self.tokens, self.live_sequences)
        self.lengths = tuple(
            quotient + (index < remainder) for index in range(self.live_sequences)
        )
        columns = (
            original["state_indices"].shape[1] if "state_indices" in original else 1
        )
        # Padded verification columns address the null row; only live checkpoints need storage.
        widths = (
            self.lengths
            if "state_indices" in original and not self.recording
            else (1,) * self.live_sequences
        )
        if max(widths) > columns:
            raise ValueError("benchmark sequence length exceeds its state-index columns")
        self.live_slots, self.state_rows = [], 1
        for width in widths:
            self.live_slots.append(self.state_rows)
            self.state_rows += width
        self.live_slots = tuple(self.live_slots)
        if mode == "prefill" and "checkpoint_state_indices" in original:
            self.state_rows += self.live_sequences
        max_slots = min(int(self.state.shape[0]), int(arena.backed_slots))
        if self.state_rows > max_slots:
            raise ValueError("benchmark state pool cannot hold live and checkpoint slots")
        generator = torch.Generator(device="cpu").manual_seed(104729)
        initial = torch.randn(
            (self.state_rows, *self.state.shape[1:]), generator=generator
        ) * 0.1
        initial[0].zero_()
        self.initial_state = initial.to(device=self.state.device, dtype=self.state.dtype)
        self.sources = {}
        self.packed_fixture = None
        if self.packed_source is not None:
            value = torch.randn(self.packed_source.shape, generator=generator) * 0.1
            self.packed_fixture = value.to(
                device=self.packed_source.device, dtype=self.packed_source.dtype
            )
        for name, target in self.args.items():
            if name in immutable or name == self.state_name or target is None:
                continue
            if (
                target.is_floating_point()
                and name != self.output_name
                and name not in packed_views
            ):
                value = torch.randn(tuple(target.shape), generator=generator) * 0.1
                self.sources[name] = value.to(device=target.device, dtype=target.dtype)
            target.zero_()
        self._metadata(columns)
        self._owned_tensors = (
            self.initial_state,
            self.packed_source,
            self.packed_fixture,
            *self.sources.values(),
            *(
                value
                for name, value in self.args.items()
                if name not in immutable and name != self.state_name and value is not None
            ),
        )

    @property
    def producers(self):
        # Trial calls retain these bound methods; the fixture must not retain itself.
        fresh = (False, True) if self.mode == "prefill" else (False,)
        return tuple(partial(self.produce, value) for value in fresh)

    @property
    def nbytes(self):
        storage = {
            (value.device, value.untyped_storage().data_ptr()): value.untyped_storage()
            for value in self._owned_tensors
            if value is not None
        }
        return sum(value.nbytes() for value in storage.values())

    def _metadata(self, columns):
        a = self.args
        if a.get("num_tokens") is not None:
            a["num_tokens"].fill_(self.tokens)
        if a.get("num_seqs") is not None:
            a["num_seqs"].fill_(self.live_sequences)
        bounds = a.get("query_start_loc")
        if bounds is None:
            bounds = a.get("cu_seqlens")
        if bounds is not None:
            bounds.fill_(self.tokens)
            bounds[0] = 0
        offset = 0
        for row, length in enumerate(self.lengths):
            offset += length
            if bounds is not None:
                bounds[row + 1] = offset
            if a.get("state_slot_ids") is not None:
                a["state_slot_ids"][row] = self.live_slots[row]
            if a.get("state_indices") is not None:
                for column in range(columns):
                    a["state_indices"][row, column] = (
                        0
                        if column >= length or (self.recording and column)
                        else self.live_slots[row] + column
                    )
            if a.get("final_state_indices") is not None:
                a["final_state_indices"][row] = self.live_slots[row]
            if a.get("checkpoint_offsets") is not None:
                boundary = length // 64 * 64
                a["checkpoint_offsets"][row] = boundary
                if a.get("checkpoint_state_indices") is not None:
                    a["checkpoint_state_indices"][row] = (
                        self.live_sequences + 1 + row if boundary else 0
                    )
        if a.get("num_accepted_tokens") is not None:
            a["num_accepted_tokens"].fill_(1)
        if (
            a.get("state_slot_ids") is not None
            and self.live_sequences < self.sequences
        ):
            a["state_slot_ids"][self.live_sequences:].fill_(-1)

    def reset(self):
        self.state[: self.state_rows].copy_(self.initial_state)
        output = self.args.get(self.output_name)
        if output is not None:
            output.zero_()

    def produce(self, fresh):
        if self.packed_source is not None:
            self.packed_source.copy_(self.packed_fixture)
        for name, value in self.sources.items():
            self.args[name].copy_(value)
        state_is_fresh = self.args.get("state_is_fresh")
        if state_is_fresh is not None:
            state_is_fresh.fill_(fresh)
        initial_state_indices = self.args.get("initial_state_indices")
        if initial_state_indices is not None:
            initial_state_indices.zero_()
            if not fresh:
                for row, slot in enumerate(self.live_slots):
                    initial_state_indices[row] = slot


def _recurrent_benchmark_call(
    prepared,
    *,
    arguments,
    session,
    name,
    mode,
    scratch_specs,
    workspace,
    run_options,
    binding_plan=None,
    bind_method="bind",
):
    template = (
        arguments["conv_state"] if binding_plan is not None else arguments["recurrent_state"]
    )
    key = _benchmark_state_key(template)

    def create_inputs():
        arena = benchmark_resource(session, key, lambda: BenchmarkStateArena(template))
        return RecurrentBenchmarkInputs(arguments, mode=mode, arena=arena)

    operands = benchmark_resource(session, ("delta_inputs", name), create_inputs)
    scratch = planned_scratch(scratch_specs(prepared), workspace)
    binding = getattr(prepared, bind_method)(
        scratch=scratch,
        **operands.args,
        **({"plan": binding_plan} if binding_plan is not None else {}),
    )
    producers = operands.producers
    return PreparedCall(
        run=lambda: prepared.run(binding, **run_options),
        output=operands.args[operands.output_name],
        produce=producers[0],
        benchmark_producers=producers,
        reset=operands.reset,
        restore=operands.reset,
        owners=(operands, scratch, binding),
    )


def prepare_sequence_binding(
    plan, args, *, session, name, public_bind, mode, set_binding,
    bind_plan=False, workspace=None, run_options=None, bind_method="bind",
):
    run_options = {} if run_options is None else dict(run_options)

    def selected_scratch(specs):
        return planned_scratch(specs, workspace)

    def candidate_specs(prepared):
        return plan.scratch_specs() if bind_plan else prepared.layout.scratch_specs()

    def prepare_call(prepared):
        scratch = selected_scratch(candidate_specs(prepared))
        binding = getattr(prepared, bind_method)(scratch=scratch, **args, **({"plan": plan} if bind_plan else {}))
        return PreparedCall(run=lambda: prepared.run(binding, **run_options), owners=prime_owners(workspace, scratch, binding))

    def benchmark_call(prepared):
        return _recurrent_benchmark_call(
            prepared,
            arguments=args,
            session=session,
            name=name,
            mode=mode,
            scratch_specs=candidate_specs,
            workspace=workspace,
            run_options=run_options,
            binding_plan=plan if bind_plan else None,
            bind_method=bind_method,
        )

    declare(
        session,
        (
            plan.request(
                name=name,
                prepare_call=prepare_call,
                benchmark_call=benchmark_call,
            ),
        ),
    )
    selected = None

    def finalize():
        nonlocal selected
        scratch = selected_scratch(plan.scratch_specs())
        selected = public_bind(plan, scratch=scratch, **args)
        set_binding(selected)

    register_finalizer(session, finalize, workspace=workspace)
    return selected




def run_short_conv(plan, *, scratch, x, conv_weight, query_start_loc, state_slot_ids,
                   state_is_fresh, num_accepted_tokens, num_seqs, num_tokens,
                   conv_state, out, request_is_prefill=None, conv_bias=None):
    """Run a prepared short convolution with compiler-owned operand views."""
    from b12x.preparation import SCRATCH_ALIGN_BYTES, align_up
    from b12x.preparation.types import require_prepared
    from b12x.sequence.short_conv import short_conv_out as _pipeline

    state = require_prepared(plan, "sequence.short_conv", x.device)
    query = state.query
    ids_offset = align_up(query.max_seqs * query.channels * query.state_length * 2,
                          SCRATCH_ALIGN_BYTES)
    gathered_bytes = query.max_seqs * query.channels * query.state_length * 2
    gathered_state = scratch[:gathered_bytes].view(torch.bfloat16).view(
        query.max_seqs, query.channels, query.state_length)
    request_ids = scratch[ids_offset:ids_offset + query.max_tokens * 4].view(torch.int32)
    if request_is_prefill is None:
        request_is_prefill = state_is_fresh
    _pipeline(x, conv_weight, query_start_loc, state_slot_ids, state_is_fresh,
              num_accepted_tokens, request_is_prefill, num_seqs, num_tokens,
              conv_state, out, gathered_state, request_ids, conv_bias, plan.handle)
    return out


__all__ = [
    "BenchmarkStateArena",
    "DeltaMetadata",
    "DeltaState",
    "RecurrentBenchmarkInputs",
    "prepare_sequence_binding",
    "register_benchmark_state",
    "run_short_conv",
]
