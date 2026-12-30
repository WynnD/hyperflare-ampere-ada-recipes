# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation and replay contracts for Mistral 5 GDP short convolution."""

import os
from types import SimpleNamespace
from weakref import ref

import pytest


def _case(device, mode, tokens, sequences, speculative, *, channels=128, slots=5):
    import torch
    from b12x.sequence import short_conv
    from hyperflare_ampere_ada_recipes.recipes.mistral5.gdp import GDPMetadata

    def tensor(*shape):
        return torch.full(shape, 0.25, device=device, dtype=torch.bfloat16)

    meta = GDPMetadata.allocate(sequences, device)
    state = tensor(slots, channels + 16, 3 + speculative)
    args = dict(
        x=tensor(tokens, channels + 1536)[:, :channels],
        conv_weight=tensor(channels, 4),
        query_start_loc=meta.query_start_loc,
        state_slot_ids=meta.state_slot_ids,
        state_is_fresh=meta.state_is_fresh,
        num_accepted_tokens=meta.num_accepted_tokens,
        num_seqs=meta.num_seqs,
        num_tokens=meta.num_tokens,
        conv_state=state[:, :channels],
        out=tensor(tokens, channels),
    )
    caps = short_conv.Caps(
        device=device, mode=mode, channels=channels, kernel_size=4, max_tokens=tokens,
        max_seqs=sequences, max_state_slots=slots, max_speculative_tokens=speculative,
        round_before_silu=False,
    )
    return short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**args)), args, state


@pytest.mark.parametrize("mode,tokens,sequences,speculative,offsets", [
    ("prefill", 256, 1, 3, [0, 256]),
    ("prefill", 7, 3, 0, [0, 3, 5, 7]),
    ("prefill", 2, 3, 0, [0, 1, 2, 2]),
    ("decode", 2, 2, 0, [0, 1, 2]),
    ("decode", 2, 2, 3, [0, 1, 2]),
    ("decode", 8, 2, 3, [0, 4, 8]),
])
def test_short_conv_benchmark(monkeypatch, mode, tokens, sequences, speculative, offsets):
    import torch
    from b12x.preparation import scratch_buffer_spec
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_ampere_ada_recipes.recipes.mistral5 import gdp

    plan, args, state = _case("cpu", mode, tokens, sequences, speculative)
    originals = {key: value.clone() for key, value in args.items()}
    requests, selected = [], []
    arena = ScratchArena("cpu", overlap=False)
    spec = scratch_buffer_spec("short_conv", nbytes=4096, device=arena.device)
    monkeypatch.setattr(type(plan), "scratch_specs", lambda self: (spec,))
    monkeypatch.setattr(gdp, "declare", lambda session, batch: requests.extend(batch))
    monkeypatch.setattr(gdp.short_conv, "bind", lambda plan, **kwargs: SimpleNamespace(**kwargs))
    gdp._prepare_short_conv_binding(
        plan, args, session=None, name="gdp.short_conv", workspace=arena, set_binding=selected.append,
    )
    request, = requests
    live = min(tokens, sequences)

    def run(binding):
        binding.conv_state[1 : live + 1].fill_(float("nan"))
        return binding.out.fill_(1)

    candidate = SimpleNamespace(bind=lambda **kwargs: SimpleNamespace(**kwargs), run=run)
    call = request.benchmark_call(candidate)
    binding = call.owners[-1]
    assert binding.plan is plan and binding.scratch.data_ptr() == arena.tensor.data_ptr()
    assert binding.x.stride() == args["x"].stride()
    assert binding.conv_state is args["conv_state"] and binding.conv_weight is args["conv_weight"]
    assert binding.out is call.output
    assert binding.query_start_loc.tolist() == offsets
    assert binding.state_slot_ids.tolist() == list(range(1, live + 1)) + [-1] * (sequences - live)
    assert binding.num_tokens.item() == tokens and binding.num_seqs.item() == live
    assert binding.num_accepted_tokens.tolist() == [1] * sequences
    assert call.produce is call.benchmark_producers[0]
    assert len(call.benchmark_producers) == (2 if mode == "prefill" else 1)
    for index, produce in enumerate(call.benchmark_producers):
        call.reset()
        produce()
        assert binding.state_is_fresh.tolist() == [bool(index)] * live + [False] * (sequences - live)
        assert not call.output.count_nonzero()
        for value in (binding.x, binding.conv_state[1 : live + 1]):
            assert value.isfinite().all() and value.float().std() > 0
        if index == 0:
            source, initial = binding.x.clone(), state.clone()
        assert torch.equal(source, binding.x) and torch.equal(initial, state)
        assert call.invoke() is call.output
        binding.x.fill_(float("nan"))
    # A second candidate can prime before the first candidate's restore hook.
    peer = request.benchmark_call(candidate)
    peer.reset()
    peer.produce()
    assert torch.equal(state, initial)
    peer.invoke()
    call.restore()
    peer.restore()
    assert (state == 0.25).all()
    assert all(torch.equal(value, originals[key]) for key, value in args.items())
    disposable = ref(binding.x)
    del call, binding, peer, produce
    assert disposable() is None
    arena.reserve(8192)
    arena.finalize()
    assert selected[-1].scratch.data_ptr() == arena.tensor.data_ptr()
    assert all(getattr(selected[-1], key) is value for key, value in args.items())


@pytest.mark.parametrize("tokens,slots,reason", [(2, 1, "null slot"), (3, 3, "decode width")])
def test_short_conv_invalid_benchmark(monkeypatch, tokens, slots, reason):
    from hyperflare_ampere_ada_recipes.recipes.mistral5 import gdp

    plan, args, state = _case("cpu", "decode", tokens, 2, 0, slots=slots)
    requests = []
    monkeypatch.setattr(gdp, "declare", lambda session, batch: requests.extend(batch))
    monkeypatch.setattr(gdp, "register_finalizer", lambda *args, **kwargs: None)
    gdp._prepare_short_conv_binding(
        plan, args, session=None, name="gdp.short_conv", workspace=None, set_binding=None,
    )
    with pytest.raises(ValueError, match=reason):
        requests[0].benchmark_call(None)
    assert (state == 0.25).all()


@pytest.mark.parametrize("mode,tokens,sequences,speculative,effort,source", [
    ("prefill", 256, 1, 3, "default", "tuned"),
    ("decode", 2, 2, 0, "default", "tuned"),
    ("decode", 2, 2, 3, "default", "fixed"),
    ("decode", 8, 2, 3, "default", "fixed"),
    ("decode", 8, 2, 3, "audit", "tuned"),
])
def test_short_conv_selection_cuda(tmp_path, mode, tokens, sequences, speculative, effort, source):
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 for GDP short convolution selection and replay")
    import torch
    from b12x.preparation import autotune_effort
    from b12x.sequence import short_conv
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_ampere_ada_recipes.components.capabilities import is_ampere_or_ada
    from hyperflare_ampere_ada_recipes.recipes.mistral5.gdp import _prepare_short_conv_binding

    device = torch.device("cuda", 0)
    if not torch.cuda.is_available() or not is_ampere_or_ada(torch.cuda.get_device_capability(device)):
        pytest.skip("requires SM80/SM86/SM89")
    name = f"{mode}{tokens}.block0.gdp.short_conv"
    # The plan captures the candidate search space when the query is constructed.
    with autotune_effort(effort):
        plan, args, state = _case(device, mode, tokens, sequences, speculative, channels=16896)
    arena = ScratchArena(device, overlap=False)
    selected = []
    with RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="short_conv", numerical_policy="default",
        compile_workers=2, autotune_effort=effort,
    ) as session:
        session.cache_dir = tmp_path
        session.register_scratch(arena)
        _prepare_short_conv_binding(
            plan, args, session=session, name=name, workspace=arena, set_binding=selected.append,
        )
        report = session.tune()
        assert plan.selection.source == source
        if source == "fixed":
            assert report["benchmarked_candidates"] == 0
        else:
            assert report["benchmarked_candidates"] > 1
        binding, = selected
        assert binding.scratch.data_ptr() == arena.tensor.data_ptr()
        assert all(getattr(binding, key) is value for key, value in args.items())
        assert (state == 0.25).all() and (binding.out == 0.25).all()
        assert binding.num_seqs.item() == binding.num_tokens.item() == 0

        # Warm and capture with inactive metadata. Replay a single packed request,
        # leaving one decode row inactive and a partial final prefill tile.
        short_conv.run(binding)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            short_conv.run(binding)
        length = tokens - 1 if mode == "prefill" else tokens // sequences
        binding.x.normal_(std=0.2)
        binding.conv_weight.normal_(std=0.2)
        binding.query_start_loc[1:].fill_(length)
        binding.num_tokens.fill_(length)
        binding.num_seqs.fill_(1)
        binding.state_slot_ids[0] = 2
        for fresh in (True, False):
            binding.state_is_fresh[0] = fresh
            state.normal_(std=0.2)
            expected = state.clone()
            row = expected[2, :binding.x.shape[1]]
            history = row[:, :3].T.clone()
            if fresh:
                history.zero_()
            packed = torch.cat((history, binding.x[:length]))
            windows = packed.float().unfold(0, 4, 1)
            reference = torch.nn.functional.silu((windows * binding.conv_weight.float()).sum(-1))
            row.zero_()
            if mode == "prefill":
                row[:, :3].copy_(packed[-3:].T)
            else:
                row[:, :length + 2].copy_(packed[1:].T)

            binding.scratch.fill_(255)
            binding.out.fill_(float("nan"))
            before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == before
            torch.testing.assert_close(binding.out[:length].float(), reference, atol=2e-4, rtol=0.005)
            assert not binding.out[length:].count_nonzero()
            assert torch.equal(state, expected)
