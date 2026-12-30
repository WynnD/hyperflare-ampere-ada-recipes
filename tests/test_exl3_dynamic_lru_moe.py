# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU contract tests and opt-in SM8x CUDA tests for Dynamic-LRU EXL3 SwiGLU MoE."""

from __future__ import annotations

import os

import pytest


def _require_sm8x_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run SM8x CUDA tests")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cc = torch.cuda.get_device_capability(0)
    if cc not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"test requires SM80/SM86/SM89, found SM{cc[0]}{cc[1]}")
    return torch


def test_offline_validate_dynamic_lru_config_contracts():
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        validate_dynamic_lru_config,
    )

    # Valid Qwen3.8-Flash-Next 2.0 bpw decode / MTP / prefill configurations.
    assert validate_dynamic_lru_config(
        num_experts=512,
        capacity=256,
        hidden_size=2560,
        intermediate_size=640,
        gate_bits=2,
        up_bits=2,
        down_bits=2,
        tokens=1,
        top_k=10,
    ) == (2, 2, 2)
    assert validate_dynamic_lru_config(
        num_experts=512,
        capacity=160,
        hidden_size=2560,
        intermediate_size=640,
        gate_bits=2,
        up_bits=2,
        down_bits=2,
        tokens=16,
        top_k=10,
    ) == (2, 2, 2)
    # Prefill (T > 16) allows capacity < T * K because it does not evict per-batch.
    assert validate_dynamic_lru_config(
        num_experts=512,
        capacity=256,
        hidden_size=2560,
        intermediate_size=640,
        gate_bits=2,
        up_bits=2,
        down_bits=2,
        tokens=2048,
        top_k=10,
    ) == (2, 2, 2)

    # Fail-closed checks.
    with pytest.raises(ValueError, match="capacity"):
        validate_dynamic_lru_config(
            num_experts=512,
            capacity=0,
            hidden_size=2560,
            intermediate_size=640,
            gate_bits=2,
            up_bits=2,
            down_bits=2,
        )
    with pytest.raises(ValueError, match="capacity"):
        validate_dynamic_lru_config(
            num_experts=512,
            capacity=513,
            hidden_size=2560,
            intermediate_size=640,
            gate_bits=2,
            up_bits=2,
            down_bits=2,
        )
    with pytest.raises(ValueError, match="register-resident LRU limit"):
        validate_dynamic_lru_config(
            num_experts=2048,
            capacity=256,
            hidden_size=2560,
            intermediate_size=640,
            gate_bits=2,
            up_bits=2,
            down_bits=2,
        )
    with pytest.raises(ValueError, match="multiples of 128"):
        validate_dynamic_lru_config(
            num_experts=64,
            capacity=32,
            hidden_size=2500,
            intermediate_size=640,
            gate_bits=2,
            up_bits=2,
            down_bits=2,
        )
    with pytest.raises(ValueError, match="mul1"):
        validate_dynamic_lru_config(
            num_experts=64,
            capacity=32,
            hidden_size=2560,
            intermediate_size=640,
            gate_bits=2,
            up_bits=2,
            down_bits=2,
            codebook="mcg",
        )
    with pytest.raises(ValueError, match="in-batch eviction collisions"):
        validate_dynamic_lru_config(
            num_experts=512,
            capacity=39,
            hidden_size=2560,
            intermediate_size=640,
            gate_bits=2,
            up_bits=2,
            down_bits=2,
            tokens=4,
            top_k=10,
        )


def test_validate_fill_tuning_params_rejects_invalid():
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        _validate_fill_tuning_params,
    )

    with pytest.raises(ValueError, match="fill_blocks_per_expert"):
        _validate_fill_tuning_params(
            fill_blocks_per_expert=0,
            fill_block_i64=1024,
            fill_num_warps=4,
            name="test",
        )
    with pytest.raises(ValueError, match="fill_block_i64"):
        _validate_fill_tuning_params(
            fill_blocks_per_expert=8,
            fill_block_i64=300,
            fill_num_warps=4,
            name="test",
        )
    with pytest.raises(ValueError, match="fill_num_warps"):
        _validate_fill_tuning_params(
            fill_blocks_per_expert=8,
            fill_block_i64=1024,
            fill_num_warps=3,
            name="test",
        )
    _validate_fill_tuning_params(
        fill_blocks_per_expert=8,
        fill_block_i64=1024,
        fill_num_warps=4,
        name="test",
    )


def test_prefill_pool_dtype_isolation_and_session_release():
    torch = pytest.importorskip("torch")

    from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        _SESSION_STATES,
        _get_prefill_pool,
    )

    class _Session:
        pass

    session = _Session()
    device = torch.device("cuda", 0)
    pool_i32_f32 = _get_prefill_pool(
        session, device, None, ids_dtype=torch.int32, wts_dtype=torch.float32
    )
    pool_i32_f16 = _get_prefill_pool(
        session, device, None, ids_dtype=torch.int32, wts_dtype=torch.float16
    )
    pool_i64_f32 = _get_prefill_pool(
        session, device, None, ids_dtype=torch.int64, wts_dtype=torch.float32
    )
    assert len({id(pool_i32_f32), id(pool_i32_f16), id(pool_i64_f32)}) == 3
    assert (
        _get_prefill_pool(
            session, device, None, ids_dtype=torch.int32, wts_dtype=torch.float32
        )
        is pool_i32_f32
    )

    pool = pool_i32_f32
    pool.device = torch.device("cpu")
    pool.reserve(
        tk=24,
        out_elems=64,
        ids_dtype=torch.int32,
        wts_dtype=torch.float32,
        out_dtype=torch.bfloat16,
        needs_split=True,
    )
    pool.ensure_allocated()
    assert pool.host_ids is not None and pool.host_ids.device.type == "cpu"
    assert pool.host_ids.dtype == torch.int32
    assert pool.host_weights is not None and pool.host_weights.dtype == torch.float32
    assert pool.vram_ids is not None and pool.vram_ids.device.type == "cpu"
    assert pool.vram_weights is not None and pool.vram_weights.dtype == torch.float32
    assert pool.valid_ids is not None and pool.valid_ids.dtype == torch.int32
    assert torch.bfloat16 in pool._vram_out_by_dtype
    assert pool._vram_out_by_dtype[torch.bfloat16].device.type == "cpu"

    release_exl3_session_state(session)
    assert session not in _SESSION_STATES
    assert pool.host_ids is None
    assert pool.host_weights is None
    assert pool.vram_ids is None
    assert pool.vram_weights is None
    assert pool.valid_ids is None
    assert pool.vram_out is None
    assert pool._vram_out_by_dtype == {}
    assert pool._max_tk == 0
    assert pool._max_out_elems == 0
    assert pool._needs_split is False


def _assert_lru_bijection(lru_state, capacity: int, num_experts: int) -> None:
    e2s = lru_state.eid_to_slot.detach().cpu().tolist()
    s2e = lru_state.slot_to_eid.detach().cpu().tolist()
    assert len(e2s) == num_experts
    assert len(s2e) == capacity
    seen_eids: set[int] = set()
    for slot, eid in enumerate(s2e):
        if eid >= 0:
            assert 0 <= eid < num_experts
            assert eid not in seen_eids, f"duplicate expert {eid} in slot_to_eid"
            seen_eids.add(eid)
            assert e2s[eid] == slot, f"bijection broken: e2s[{eid}]={e2s[eid]} != {slot}"
    for eid, slot in enumerate(e2s):
        if slot >= 0:
            assert 0 <= slot < capacity
            assert s2e[slot] == eid, f"bijection broken: s2e[{slot}]={s2e[slot]} != {eid}"
            assert eid in seen_eids


def _make_synthetic_cpu_experts(
    torch, *, num_experts: int, hidden: int, inter: int, bits: int | float = 2, seed: int = 123
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    half_bits = int(round(bits * 2))
    g_tr = torch.randint(
        -32768,
        32767,
        (num_experts, hidden // 16, inter // 16, 8 * half_bits),
        dtype=torch.int16,
        generator=gen,
    )
    u_tr = torch.randint(
        -32768,
        32767,
        (num_experts, hidden // 16, inter // 16, 8 * half_bits),
        dtype=torch.int16,
        generator=gen,
    )
    d_tr = torch.randint(
        -32768,
        32767,
        (num_experts, inter // 16, hidden // 16, 8 * half_bits),
        dtype=torch.int16,
        generator=gen,
    )
    g_suh = torch.where(torch.rand((num_experts, hidden), generator=gen) > 0.5, 1.0, -1.0).to(
        torch.float16
    )
    g_svh = (torch.randn((num_experts, inter), generator=gen) * 0.05).to(torch.float16)
    u_suh = torch.where(torch.rand((num_experts, hidden), generator=gen) > 0.5, 1.0, -1.0).to(
        torch.float16
    )
    u_svh = (torch.randn((num_experts, inter), generator=gen) * 0.05).to(torch.float16)
    d_suh = torch.where(torch.rand((num_experts, inter), generator=gen) > 0.5, 1.0, -1.0).to(
        torch.float16
    )
    d_svh = (torch.randn((num_experts, hidden), generator=gen) * 0.05).to(torch.float16)
    return dict(
        gate_trellis=g_tr,
        gate_suh=g_suh,
        gate_svh=g_svh,
        up_trellis=u_tr,
        up_suh=u_suh,
        up_svh=u_svh,
        down_trellis=d_tr,
        down_suh=d_suh,
        down_svh=d_svh,
    )


def _make_vram_ref_weight(torch, cpu_tensors: dict, *, bits: int | float, hidden: int, inter: int, device):
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3SwiGLURoutedExpertsWeight

    return EXL3SwiGLURoutedExpertsWeight(
        gate_trellis=cpu_tensors["gate_trellis"].to(device),
        gate_suh=cpu_tensors["gate_suh"].to(device),
        gate_svh=cpu_tensors["gate_svh"].to(device),
        up_trellis=cpu_tensors["up_trellis"].to(device),
        up_suh=cpu_tensors["up_suh"].to(device),
        up_svh=cpu_tensors["up_svh"].to(device),
        down_trellis=cpu_tensors["down_trellis"].to(device),
        down_suh=cpu_tensors["down_suh"].to(device),
        down_svh=cpu_tensors["down_svh"].to(device),
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        num_experts=int(cpu_tensors["gate_trellis"].shape[0]),
        hidden_size=hidden,
        intermediate_size=inter,
        codebook="mul1",
    )


@pytest.mark.parametrize("tokens,capacity", [(1, 32), (4, 64), (12, 128)])
def test_sm8x_dynamic_lru_bit_exact_parity_mapped_host(tokens: int, capacity: int):
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda", 0)
    num_experts, hidden, inter, top_k, bits = 512, 2560, 640, 10, 2
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=101 + tokens
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen_init = torch.Generator(device="cpu").manual_seed(900 + tokens)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen_init).to(device)
    ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=device)
    wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    out_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_lru = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    session = PreparationSession()
    try:
        op_ref = PreparedEXL3SwiGLURoutedExperts(
            x, ref_w, ids, wts, out_ref, session=session, name="ref"
        )
        op_lru = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x, lru_w, ids, wts, out_lru, session=session, name="lru"
        )
        op_ref._finalize()
        op_lru._finalize()

        gen = torch.Generator(device="cpu").manual_seed(999 + tokens)
        for step in range(16):
            x.copy_(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen))
            # Force heavy misses + duplicate experts across tokens within the same batch.
            step_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen)
            if tokens > 1:
                step_ids[1, :3] = step_ids[0, :3]  # duplicate routes inside batch
            ids.copy_(step_ids)
            step_w = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
            wts.copy_(step_w)

            out_ref.fill_(float("nan"))
            out_lru.fill_(float("nan"))
            op_ref(x, ids, wts, output=out_ref)
            op_lru(x, ids, wts, output=out_lru)
            torch.cuda.synchronize(device)

            max_diff = (out_ref - out_lru).abs().max().item()
            assert max_diff == 0.0, f"step {step} (T={tokens}, cap={capacity}): max_diff={max_diff}"
            _assert_lru_bijection(lru_w.lru_state, capacity, num_experts)

        routes, misses = lru_w.lru_state.snapshot_stats()
        assert routes == 16 * tokens * top_k
        assert misses > 0
    finally:
        release_exl3_session_state(session)
        for alloc in lru_w.host_allocations:
            alloc.close()


def test_sm8x_dynamic_lru_cuda_graph_64_step_replay():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda", 0)
    num_experts, hidden, inter, tokens, top_k, capacity, bits = 512, 2560, 640, 4, 10, 64, 2
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=777
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen_init = torch.Generator(device="cpu").manual_seed(900 + tokens)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen_init).to(device)
    ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=device)
    wts = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    out_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_lru = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    session = PreparationSession()
    try:
        op_ref = PreparedEXL3SwiGLURoutedExperts(
            x, ref_w, ids, wts, out_ref, session=session, name="ref"
        )
        op_lru = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x, lru_w, ids, wts, out_lru, session=session, name="lru"
        )
        op_ref._finalize()
        op_lru._finalize()

        # Warmup outside capture.
        op_lru(x, ids, wts, output=out_lru)
        torch.cuda.synchronize(device)
        lru_w.seed_slots()
        torch.cuda.synchronize(device)

        # Capture the entire Dynamic-LRU + PCIe fill + EXL3 SwiGLU MoE in a CUDA graph.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op_lru(x, ids, wts, output=out_lru)
        torch.cuda.synchronize(device)

        # Reset state cleanly after capture warmup, then replay 64 steps.
        lru_w.seed_slots()
        torch.cuda.synchronize(device)

        gen = torch.Generator(device="cpu").manual_seed(2026)
        for step in range(64):
            x.copy_(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen))
            step_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen)
            ids.copy_(step_ids)
            wts.copy_(torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1))

            op_ref(x, ids, wts, output=out_ref)
            graph.replay()
            torch.cuda.synchronize(device)

            max_diff = (out_ref - out_lru).abs().max().item()
            assert max_diff == 0.0, f"CUDA graph replay step {step}: max_diff={max_diff}"
            _assert_lru_bijection(lru_w.lru_state, capacity, num_experts)

        routes, misses = lru_w.lru_state.snapshot_stats()
        assert routes == 64 * tokens * top_k
        assert misses > 0
    finally:
        release_exl3_session_state(session)
        for alloc in lru_w.host_allocations:
            alloc.close()


def test_sm8x_dynamic_lru_masked_routes_functional_and_strided():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda", 0)
    num_experts, hidden, inter, tokens, top_k, capacity, bits = 128, 2560, 640, 4, 10, 48, 2
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=55
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen_masked = torch.Generator(device="cpu").manual_seed(555)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen_masked).to(device)
    ids = torch.full((tokens, top_k), -1, dtype=torch.int32, device=device)
    wts = torch.zeros((tokens, top_k), dtype=torch.float32, device=device)
    # Row 0: duplicate cold expert 100 across multiple routes + masked -1 + OOB 999.
    ids[0, 0] = 100
    ids[0, 1] = 100
    ids[0, 2] = 101
    ids[0, 3] = -1
    ids[0, 4] = 999
    wts[0, :3] = torch.tensor([0.3, 0.3, 0.4], device=device)
    # Row 1: all masked (-1).
    # Row 2: valid routes, but will be masked out by num_valid_tokens=2.
    ids[2, :] = torch.arange(110, 120, dtype=torch.int32, device=device)
    wts[2, :] = 0.1
    # Row 3: masked out by num_valid_tokens=2.
    ids[3, :] = torch.arange(90, 100, dtype=torch.int32, device=device)
    wts[3, :] = 0.1

    # Poisoned NaN contiguous output buffers (run_moe_small_m_swiglu requires contiguous output).
    out_ref = torch.full((tokens, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    out_lru = torch.full((tokens, hidden), float("nan"), dtype=torch.bfloat16, device=device)

    session = PreparationSession()
    try:
        op_ref = PreparedEXL3SwiGLURoutedExperts(
            x, ref_w, ids, wts, out_ref, session=session, name="ref"
        ).functional(session=session)
        op_lru = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x, lru_w, ids, wts, out_lru, session=session, name="lru"
        ).functional(session=session)
        op_ref._finalize()
        op_lru._finalize()

        n_valid = torch.tensor([2], dtype=torch.int32, device=device)
        # Reference expects pre-masked IDs for rows >= n_valid.
        ref_ids = ids.clone()
        ref_wts = wts.clone()
        ref_ids[2:, :] = -1
        ref_wts[2:, :] = 0.0
        ref_ids[0, 4] = -1

        op_ref(x, ref_ids, ref_wts, output=out_ref)
        op_lru(x, ids, wts, output=out_lru, num_valid_tokens=n_valid)
        torch.cuda.synchronize(device)

        assert (out_ref - out_lru).abs().max().item() == 0.0
        assert (out_lru[1].abs().max().item() == 0.0)
        assert (out_lru[2].abs().max().item() == 0.0)
        assert (out_lru[3].abs().max().item() == 0.0)
        _assert_lru_bijection(lru_w.lru_state, capacity, num_experts)

        # Duplicate cold expert 100 must count as only 1 miss, plus expert 101 = 2 misses total.
        routes, misses = lru_w.lru_state.snapshot_stats()
        assert routes == 3, f"expected 3 valid routes, got {routes}"
        assert misses == 2, f"expected 2 unique misses (100, 101), got {misses}"

        # num_valid_tokens validation must fail closed on wrong device / dtype / empty.
        with pytest.raises(ValueError, match="num_valid_tokens"):
            op_lru(x, ids, wts, output=out_lru, num_valid_tokens=torch.tensor([2], dtype=torch.int32))
        with pytest.raises(ValueError, match="num_valid_tokens"):
            op_lru(
                x, ids, wts, output=out_lru, num_valid_tokens=torch.tensor([2], dtype=torch.int64, device=device)
            )
    finally:
        release_exl3_session_state(session)
        lru_w.close()


@pytest.mark.parametrize("prefill_mode", ["split", "host_direct"])
@pytest.mark.parametrize("tokens", [64, 512])
def test_sm8x_dynamic_lru_prefill_parity_and_lru_immutability(prefill_mode: str, tokens: int):
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda", 0)
    num_experts, hidden, inter, top_k, capacity, bits = 512, 2560, 640, 10, 256, 2
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=314 + tokens
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(42 + tokens)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    out_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_lru = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    # Snapshot LRU state before prefill.
    e2s_before = lru_w.lru_state.eid_to_slot.clone()
    s2e_before = lru_w.lru_state.slot_to_eid.clone()
    ts_before = lru_w.lru_state.slot_last_used.clone()
    clk_before = lru_w.lru_state.lru_clock.clone()
    stats_before = lru_w.lru_state.stats.clone()

    session = PreparationSession()
    try:
        op_ref = PreparedEXL3SwiGLURoutedExperts(
            x, ref_w, ids, wts, out_ref, session=session, name="ref"
        )
        op_lru = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x,
            lru_w,
            ids,
            wts,
            out_lru,
            session=session,
            name="lru",
            prefill_mode=prefill_mode,
        )
        op_ref._finalize()
        op_lru._finalize()

        op_ref(x, ids, wts, output=out_ref)
        op_lru(x, ids, wts, output=out_lru)
        torch.cuda.synchronize(device)

        # Verify parity.
        a = out_ref.float().reshape(-1)
        b = out_lru.float().reshape(-1)
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        max_diff = (a - b).abs().max().item()
        assert cos > 0.9999, f"prefill {prefill_mode} T={tokens}: cos={cos}, max_diff={max_diff}"
        if prefill_mode == "host_direct":
            assert max_diff == 0.0, f"host_direct prefill should be bit-exact, got {max_diff}"

        # Verify num_valid_tokens masking works identically in both split and host_direct modes.
        if tokens == 64:
            n_val = torch.tensor([32], dtype=torch.int32, device=device)
            out_lru.fill_(float("nan"))
            op_lru(x, ids, wts, output=out_lru, num_valid_tokens=n_val)
            torch.cuda.synchronize(device)
            assert out_lru[32:].abs().max().item() == 0.0
            a_m = out_ref[:32].float().reshape(-1)
            b_m = out_lru[:32].float().reshape(-1)
            assert torch.nn.functional.cosine_similarity(a_m, b_m, dim=0).item() > 0.9999

        # Verify LRU state was NOT mutated by prefill.
        assert torch.equal(lru_w.lru_state.eid_to_slot, e2s_before)
        assert torch.equal(lru_w.lru_state.slot_to_eid, s2e_before)
        assert torch.equal(lru_w.lru_state.slot_last_used, ts_before)
        assert torch.equal(lru_w.lru_state.lru_clock, clk_before)
        assert torch.equal(lru_w.lru_state.stats, stats_before)
    finally:
        release_exl3_session_state(session)
        for alloc in lru_w.host_allocations:
            alloc.close()


def test_sm8x_dynamic_lru_cold_start_reset_empty_prefill_and_decode():
    """Verify export-style reset_empty() + zeroed vram_pool works on split prefill -> decode -> prefill."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
        exl3_dynamic_lru_disposable_tensors,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    hidden, inter, num_experts, cap, top_k, bits = 256, 128, 32, 20, 4, 2
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=314
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=cap,
        device=device,
        use_mapped_host=True,
    )

    for t in lru_w.disposable_vram_tensors():
        t.zero_()
    lru_w.reset_empty()

    gen = torch.Generator(device="cpu").manual_seed(315)
    x_pf = torch.randn((32, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids_pf = torch.randint(0, num_experts, (32, top_k), dtype=torch.int32, generator=gen).to(device)
    wts_pf = torch.softmax(torch.randn((32, top_k), generator=gen), dim=-1).to(device)

    x_dec = torch.randn((4, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids_dec = torch.randint(0, num_experts, (4, top_k), dtype=torch.int32, generator=gen).to(device)
    wts_dec = torch.softmax(torch.randn((4, top_k), generator=gen), dim=-1).to(device)

    out_ref_pf = torch.empty_like(x_pf)
    out_lru_pf = torch.empty_like(x_pf)
    out_ref_dec = torch.empty_like(x_dec)
    out_lru_dec = torch.empty_like(x_dec)

    session = PreparationSession()
    try:
        op_ref_pf = PreparedEXL3SwiGLURoutedExperts(
            x_pf, ref_w, ids_pf, wts_pf, out_ref_pf, session=session, name="ref_pf"
        )
        op_lru_pf = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x_pf, lru_w, ids_pf, wts_pf, out_lru_pf, session=session, name="lru_pf"
        )
        op_ref_dec = PreparedEXL3SwiGLURoutedExperts(
            x_dec, ref_w, ids_dec, wts_dec, out_ref_dec, session=session, name="ref_dec"
        )
        op_lru_dec = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x_dec, lru_w, ids_dec, wts_dec, out_lru_dec, session=session, name="lru_dec"
        )
        for op in (op_ref_pf, op_lru_pf, op_ref_dec, op_lru_dec):
            op._finalize()

        assert len(exl3_dynamic_lru_disposable_tensors(session)) >= 10

        op_ref_pf(x_pf, ids_pf, wts_pf, output=out_ref_pf)
        op_lru_pf(x_pf, ids_pf, wts_pf, output=out_lru_pf)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_lru_pf).all()
        cos1 = torch.nn.functional.cosine_similarity(
            out_ref_pf.float().reshape(-1), out_lru_pf.float().reshape(-1), dim=0
        ).item()
        assert cos1 > 0.9999, f"cold-start prefill cos={cos1}"

        op_ref_dec(x_dec, ids_dec, wts_dec, output=out_ref_dec)
        op_lru_dec(x_dec, ids_dec, wts_dec, output=out_lru_dec)
        torch.cuda.synchronize(device)
        assert torch.equal(out_lru_dec, out_ref_dec)
        assert (lru_w.lru_state.eid_to_slot >= 0).sum().item() > 0

        op_lru_pf(x_pf, ids_pf, wts_pf, output=out_lru_pf)
        torch.cuda.synchronize(device)
        cos2 = torch.nn.functional.cosine_similarity(
            out_ref_pf.float().reshape(-1), out_lru_pf.float().reshape(-1), dim=0
        ).item()
        assert cos2 > 0.9999, f"warm split prefill cos={cos2}"
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        lru_w.close()


def test_sm8x_dynamic_lru_split_prefill_rebinds_stale_pool_views():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda:0")
    hidden, inter, num_experts, capacity, top_k, bits = 256, 128, 32, 16, 4, 2
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=901
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(902)
    x32 = torch.randn((32, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids32 = torch.randint(0, num_experts, (32, top_k), dtype=torch.int32, generator=gen).to(device)
    wts32 = torch.softmax(torch.randn((32, top_k), generator=gen), dim=-1).to(device)
    x96 = torch.randn((96, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids96 = torch.randint(0, num_experts, (96, top_k), dtype=torch.int32, generator=gen).to(device)
    wts96 = torch.softmax(torch.randn((96, top_k), generator=gen), dim=-1).to(device)
    out_ref = torch.empty_like(x32)
    out_small = torch.empty_like(x32)
    out_standalone = torch.empty_like(x32)
    out_large = torch.empty_like(x96)

    session = PreparationSession()
    standalone_session = PreparationSession()
    try:
        op_ref = PreparedEXL3SwiGLURoutedExperts(
            x32, ref_w, ids32, wts32, out_ref, session=session, name="ref_split32"
        )
        op_small = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x32,
            lru_w,
            ids32,
            wts32,
            out_small,
            session=session,
            name="lru_split32",
            prefill_mode="split",
        )
        op_large = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x96,
            lru_w,
            ids96,
            wts96,
            out_large,
            session=session,
            name="lru_split96",
            prefill_mode="split",
        )
        assert op_small._views_stale()
        op_ref._finalize()
        op_small(x32, ids32, wts32, output=out_small)

        op_standalone = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x32,
            lru_w,
            ids32,
            wts32,
            out_standalone,
            session=standalone_session,
            name="lru_split32_standalone",
            prefill_mode="split",
        )
        op_standalone._finalize()
        op_ref(x32, ids32, wts32, output=out_ref)
        op_standalone(x32, ids32, wts32, output=out_standalone)
        torch.cuda.synchronize(device)

        max_diff = (out_small - out_standalone).abs().max().item()
        assert max_diff == 0.0, f"stale pool view rebound output changed: max_diff={max_diff}"
        cos = torch.nn.functional.cosine_similarity(
            out_ref.float().reshape(-1), out_small.float().reshape(-1), dim=0
        ).item()
        ref_max_diff = (out_ref.float() - out_small.float()).abs().max().item()
        assert cos > 0.9999, f"split prefill vs ref cos={cos}, max_diff={ref_max_diff}"
        assert ref_max_diff <= 0.25, f"split prefill vs ref max_diff={ref_max_diff}"
        assert op_large._prefill_pool is op_small._prefill_pool
    finally:
        release_exl3_session_state(session)
        release_exl3_session_state(standalone_session)
        lru_w.close()


def test_sm8x_dynamic_lru_split_prefill_strided_dst():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda:0")
    hidden, inter, num_experts, capacity, top_k, bits, tokens = 256, 128, 32, 16, 4, 2, 32
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=911
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(912)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    out_contig = torch.empty_like(x)

    session = PreparationSession()
    try:
        op_lru = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x,
            lru_w,
            ids,
            wts,
            out_contig,
            session=session,
            name="lru_split_strided",
            prefill_mode="split",
        )
        op_lru._finalize()
        buf = torch.full((tokens, hidden * 2), float("nan"), dtype=torch.bfloat16, device=device)
        dst = buf[:, ::2]
        assert not dst.is_contiguous()

        op_lru(x, ids, wts, output=out_contig)
        op_lru(x, ids, wts, output=dst)
        torch.cuda.synchronize(device)

        max_diff = (out_contig - dst).abs().max().item()
        assert max_diff == 0.0, f"strided dst split prefill max_diff={max_diff}"
        assert torch.isnan(buf[:, 1::2]).all()
    finally:
        release_exl3_session_state(session)
        lru_w.close()


def test_sm8x_dynamic_lru_rejects_int64_and_noncontiguous_decode_ids():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
    )

    device = torch.device("cuda:0")
    hidden, inter, num_experts, capacity, top_k, bits, tokens = 256, 128, 32, 20, 4, 2, 4
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=921
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(922)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    out = torch.empty_like(x)
    ids_nc_base = torch.randint(
        0, num_experts, (tokens, top_k * 2), dtype=torch.int32, generator=gen
    ).to(device)
    ids_nc = ids_nc_base[:, ::2]
    assert not ids_nc.is_contiguous()

    session = PreparationSession()
    try:
        with pytest.raises(ValueError, match="topk_ids must be int32"):
            PreparedEXL3DynamicLRUSwiGLURoutedExperts(
                x,
                lru_w,
                ids.to(torch.int64),
                wts,
                out,
                session=session,
                name="lru_i64",
            )
        with pytest.raises(ValueError, match="decode topk_ids must be contiguous"):
            PreparedEXL3DynamicLRUSwiGLURoutedExperts(
                x,
                lru_w,
                ids_nc,
                wts,
                out,
                session=session,
                name="lru_nc_init",
            )
        op = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x,
            lru_w,
            ids,
            wts,
            out,
            session=session,
            name="lru_decode_ok",
        )
        op._finalize()
        with pytest.raises(ValueError, match="decode topk_ids must be contiguous"):
            op(x, ids_nc, wts, output=out)
    finally:
        release_exl3_session_state(session)
        lru_w.close()


def test_sm8x_mixed_rate_with_dynamic_lru_bucket_decode_prefill_and_graph():
    """Verify MixedRateSwiGLU combining a static VRAM bucket + a Dynamic-LRU bucket."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        build_dynamic_lru_swiglu_experts,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    hidden, inter, top_k = 256, 128, 4
    c0 = _make_synthetic_cpu_experts(torch, num_experts=16, hidden=hidden, inter=inter, bits=2, seed=501)
    b0_ref = _make_vram_ref_weight(torch, c0, bits=2, hidden=hidden, inter=inter, device=device)
    c1 = _make_synthetic_cpu_experts(torch, num_experts=32, hidden=hidden, inter=inter, bits=1.5, seed=502)
    b1_ref = _make_vram_ref_weight(torch, c1, bits=1.5, hidden=hidden, inter=inter, device=device)
    b1_lru = build_dynamic_lru_swiglu_experts(
        **c1,
        gate_bits=1.5,
        up_bits=1.5,
        down_bits=1.5,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=24,
        device=device,
        use_mapped_host=True,
    )

    total_e = 48
    e2b = torch.tensor([0] * 16 + [1] * 32, dtype=torch.int32, device=device)
    e2s = torch.tensor(list(range(16)) + list(range(32)), dtype=torch.int32, device=device)
    w_ref = EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=(b0_ref, b1_ref),
        expert_to_bucket=e2b,
        expert_to_slot=e2s,
        num_experts=total_e,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    w_lru = EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=(b0_ref, b1_lru),
        expert_to_bucket=e2b,
        expert_to_slot=e2s,
        num_experts=total_e,
        hidden_size=hidden,
        intermediate_size=inter,
    )

    session = PreparationSession()
    try:
        for tokens in (1, 6, 32):
            gen = torch.Generator(device="cpu").manual_seed(600 + tokens)
            x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
            ids = torch.randint(0, total_e, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
            wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
            out_ref = torch.empty_like(x)
            out_lru = torch.empty_like(x)

            op_ref = PreparedEXL3MixedRateSwiGLURoutedExperts(
                x, w_ref, ids, wts, out_ref, session=session, name=f"ref_t{tokens}"
            )
            op_lru = PreparedEXL3MixedRateSwiGLURoutedExperts(
                x, w_lru, ids, wts, out_lru, session=session, name=f"lru_t{tokens}"
            )
            op_ref._finalize()
            op_lru._finalize()

            op_ref(x, ids, wts, output=out_ref)
            op_lru(x, ids, wts, output=out_lru)
            torch.cuda.synchronize(device)

            if tokens <= 16:
                assert torch.equal(out_lru, out_ref), f"mixed-rate LRU T={tokens} not bit-exact!"
                if tokens == 6:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        op_lru(x, ids, wts, output=out_lru)
                    out_lru.zero_()
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.equal(out_lru, out_ref)
            else:
                cos = torch.nn.functional.cosine_similarity(
                    out_ref.float().reshape(-1), out_lru.float().reshape(-1), dim=0
                ).item()
                assert cos > 0.9999, f"mixed-rate LRU prefill T={tokens} cos={cos}"
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        b1_lru.close()


def test_sm8x_dynamic_lru_staged_prefill_cold_start_and_steady_state():
    """Verify staged prefill cold-start warm-fill, steady-state LRU immutability, and masking."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
        exl3_dynamic_lru_disposable_tensors,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    hidden, inter, num_experts, cap, top_k, bits, tokens = 256, 128, 48, 30, 4, 2, 64
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=701
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=cap,
        device=device,
        use_mapped_host=True,
    )
    # Simulate cold start after export_zero_ranges + reset_empty().
    for t in lru_w.disposable_vram_tensors():
        t.zero_()
    lru_w.reset_empty()

    gen = torch.Generator(device="cpu").manual_seed(702)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    out_ref = torch.empty_like(x)
    out_staged = torch.empty_like(x)

    session = PreparationSession()
    try:
        op_ref = PreparedEXL3SwiGLURoutedExperts(
            x, ref_w, ids, wts, out_ref, session=session, name="ref_staged"
        )
        op_staged = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x,
            lru_w,
            ids,
            wts,
            out_staged,
            session=session,
            name="lru_staged",
            prefill_mode="auto",
        )
        assert op_staged.is_staged_prefill
        op_ref._finalize()
        op_staged._finalize()

        # Disposable tensors must include both stage slabs and metadata buffers.
        disposable = exl3_dynamic_lru_disposable_tensors(session)
        assert len(disposable) >= 14

        # Call 1 (cold start): warm-fills all `cap` empty VRAM slots and stages N_COLD experts.
        op_ref(x, ids, wts, output=out_ref)
        op_staged(x, ids, wts, output=out_staged)
        torch.cuda.synchronize(device)

        cos1 = torch.nn.functional.cosine_similarity(
            out_ref.float().reshape(-1), out_staged.float().reshape(-1), dim=0
        ).item()
        assert cos1 > 0.9999, f"cold-start staged prefill cos={cos1}"
        _assert_lru_bijection(lru_w.lru_state, cap, num_experts)
        assert (lru_w.lru_state.slot_to_eid >= 0).sum().item() == cap

        # Snapshot steady-state LRU directory; subsequent staged prefills must NOT mutate it.
        e2s_before = lru_w.lru_state.eid_to_slot.clone()
        s2e_before = lru_w.lru_state.slot_to_eid.clone()
        ts_before = lru_w.lru_state.slot_last_used.clone()
        clk_before = lru_w.lru_state.lru_clock.clone()
        stats_before = lru_w.lru_state.stats.clone()

        # Call 2 (steady state) with num_valid_tokens masking.
        n_val = torch.tensor([40], dtype=torch.int32, device=device)
        out_staged.fill_(float("nan"))
        op_staged(x, ids, wts, output=out_staged, num_valid_tokens=n_val)
        torch.cuda.synchronize(device)

        assert out_staged[40:].abs().max().item() == 0.0
        cos2 = torch.nn.functional.cosine_similarity(
            out_ref[:40].float().reshape(-1), out_staged[:40].float().reshape(-1), dim=0
        ).item()
        assert cos2 > 0.9999, f"steady-state masked staged prefill cos={cos2}"
        assert torch.equal(lru_w.lru_state.eid_to_slot, e2s_before)
        assert torch.equal(lru_w.lru_state.slot_to_eid, s2e_before)
        assert torch.equal(lru_w.lru_state.slot_last_used, ts_before)
        assert torch.equal(lru_w.lru_state.lru_clock, clk_before)
        assert torch.equal(lru_w.lru_state.stats, stats_before)

        # Call 3 (partial-empty cold start): preserve existing timestamps, fill empty slots with ts=0.
        half = cap // 2
        lru_w.seed_slots(list(range(half)))
        ts_seeded = lru_w.lru_state.slot_last_used[:half].clone()
        op_staged(x, ids, wts, output=out_staged)
        torch.cuda.synchronize(device)
        _assert_lru_bijection(lru_w.lru_state, cap, num_experts)
        assert (lru_w.lru_state.slot_to_eid >= 0).sum().item() == cap
        assert torch.equal(lru_w.lru_state.slot_last_used[:half], ts_seeded)
        assert (lru_w.lru_state.slot_last_used[half:] == 0).all()
        cos3 = torch.nn.functional.cosine_similarity(
            out_ref.float().reshape(-1), out_staged.float().reshape(-1), dim=0
        ).item()
        assert cos3 > 0.9999, f"partial-empty staged prefill cos={cos3}"
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        lru_w.close()


def test_sm8x_dynamic_lru_staged_prefill_slab_growth_rebind():
    """Verify staged prefill slab reallocation rebinds earlier smaller ops cleanly."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    hidden, inter, top_k, tokens = 256, 128, 4, 64
    c_small = _make_synthetic_cpu_experts(
        torch, num_experts=32, hidden=hidden, inter=inter, bits=1.5, seed=751
    )
    c_large = _make_synthetic_cpu_experts(
        torch, num_experts=64, hidden=hidden, inter=inter, bits=2, seed=752
    )
    ref_small = _make_vram_ref_weight(
        torch, c_small, bits=1.5, hidden=hidden, inter=inter, device=device
    )
    ref_large = _make_vram_ref_weight(
        torch, c_large, bits=2, hidden=hidden, inter=inter, device=device
    )
    w_small = build_dynamic_lru_swiglu_experts(
        **c_small,
        gate_bits=1.5,
        up_bits=1.5,
        down_bits=1.5,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=24,
        device=device,
        use_mapped_host=True,
    )
    w_large = build_dynamic_lru_swiglu_experts(
        **c_large,
        gate_bits=2,
        up_bits=2,
        down_bits=2,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=32,
        device=device,
        use_mapped_host=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(753)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids_s = torch.randint(0, 32, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    ids_l = torch.randint(0, 64, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    out_ref_s = torch.empty_like(x)
    out_ref_l = torch.empty_like(x)
    out_lru_s = torch.empty_like(x)
    out_lru_l = torch.empty_like(x)

    session = PreparationSession()
    try:
        op_ref_s = PreparedEXL3SwiGLURoutedExperts(
            x, ref_small, ids_s, wts, out_ref_s, session=session, name="ref_s"
        )
        op_ref_l = PreparedEXL3SwiGLURoutedExperts(
            x, ref_large, ids_l, wts, out_ref_l, session=session, name="ref_l"
        )
        # Prepare smaller staged op first, then larger staged op to force slab reallocation.
        op_lru_s = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x, w_small, ids_s, wts, out_lru_s, session=session, name="lru_s", prefill_mode="staged"
        )
        old_slab_ptr = op_lru_s._stage_slab_ptrs[0]
        op_lru_l = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x, w_large, ids_l, wts, out_lru_l, session=session, name="lru_l", prefill_mode="staged"
        )
        assert op_lru_l._stage_slab_ptrs[0] != old_slab_ptr
        assert op_lru_s._views_stale()

        op_lru_s.set_stage_schedule(slot=0, next_op=op_lru_l, next_wait_free=False)
        op_lru_l.set_stage_schedule(slot=1, next_op=None, next_wait_free=True)
        for op in (op_ref_s, op_ref_l, op_lru_s, op_lru_l):
            op._finalize()
        assert not op_lru_s._views_stale()

        op_ref_s(x, ids_s, wts, output=out_ref_s)
        op_ref_l(x, ids_l, wts, output=out_ref_l)
        op_lru_s.prefetch_async(slot=0, wait_free=False)
        op_lru_s(x, ids_s, wts, output=out_lru_s)
        op_lru_l(x, ids_l, wts, output=out_lru_l)
        op_lru_l.join_copy_stream()
        torch.cuda.synchronize(device)

        cos_s = torch.nn.functional.cosine_similarity(
            out_ref_s.float().reshape(-1), out_lru_s.float().reshape(-1), dim=0
        ).item()
        cos_l = torch.nn.functional.cosine_similarity(
            out_ref_l.float().reshape(-1), out_lru_l.float().reshape(-1), dim=0
        ).item()
        assert cos_s > 0.9999, f"rebound small staged op cos={cos_s}"
        assert cos_l > 0.9999, f"large staged op cos={cos_l}"
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        w_small.close()
        w_large.close()


def test_sm8x_dynamic_lru_layer_ahead_pipelined_cuda_graph():
    """Verify 4-layer double-buffered layer-ahead staged prefill captured in a single CUDA graph."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    num_layers = 4
    hidden, inter, num_experts, cap, top_k, bits, tokens = 256, 128, 48, 28, 4, 2, 64

    ref_weights = []
    lru_weights = []
    for layer in range(num_layers):
        cpu_t = _make_synthetic_cpu_experts(
            torch,
            num_experts=num_experts,
            hidden=hidden,
            inter=inter,
            bits=bits,
            seed=800 + layer,
        )
        ref_weights.append(
            _make_vram_ref_weight(
                torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
            )
        )
        lru_weights.append(
            build_dynamic_lru_swiglu_experts(
                **cpu_t,
                gate_bits=bits,
                up_bits=bits,
                down_bits=bits,
                hidden_size=hidden,
                intermediate_size=inter,
                capacity=cap,
                device=device,
                use_mapped_host=True,
            )
        )

    init_gen = torch.Generator(device="cpu").manual_seed(899)
    x_in = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=init_gen).to(device)
    ids_list = [
        torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=init_gen).to(device)
        for _ in range(num_layers)
    ]
    wts_list = [
        torch.softmax(torch.randn((tokens, top_k), generator=init_gen), dim=-1).to(device)
        for _ in range(num_layers)
    ]
    outs_ref = [torch.empty_like(x_in) for _ in range(num_layers)]
    outs_lru = [torch.empty_like(x_in) for _ in range(num_layers)]

    session = PreparationSession()
    try:
        ref_ops = [
            PreparedEXL3SwiGLURoutedExperts(
                x_in,
                ref_weights[i],
                ids_list[i],
                wts_list[i],
                outs_ref[i],
                session=session,
                name=f"ref_l{i}",
            )
            for i in range(num_layers)
        ]
        lru_ops = [
            PreparedEXL3DynamicLRUSwiGLURoutedExperts(
                x_in,
                lru_weights[i],
                ids_list[i],
                wts_list[i],
                outs_lru[i],
                session=session,
                name=f"lru_l{i}",
                prefill_mode="staged",
            )
            for i in range(num_layers)
        ]
        for i, op in enumerate(lru_ops):
            next_op = lru_ops[i + 1] if i + 1 < num_layers else None
            op.set_stage_schedule(slot=i & 1, next_op=next_op, next_wait_free=(i >= 1))
        for op in (*ref_ops, *lru_ops):
            op._finalize()

        def run_pipelined():
            lru_ops[0].prefetch_async(slot=0, wait_free=False)
            for i, op in enumerate(lru_ops):
                op(x_in, ids_list[i], wts_list[i], output=outs_lru[i])
            lru_ops[-1].join_copy_stream()

        # Warmup outside capture.
        run_pipelined()
        torch.cuda.synchronize(device)

        # Snapshot steady-state LRU directories before CUDA graph capture + 3 replays.
        snaps = [
            (
                w.lru_state.eid_to_slot.clone(),
                w.lru_state.slot_to_eid.clone(),
                w.lru_state.slot_last_used.clone(),
                w.lru_state.lru_clock.clone(),
                w.lru_state.stats.clone(),
            )
            for w in lru_weights
        ]

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_pipelined()
        torch.cuda.synchronize(device)

        gen = torch.Generator(device="cpu").manual_seed(900)
        for rep in range(3):
            x_in.copy_(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen))
            for i in range(num_layers):
                ids_list[i].copy_(
                    torch.randint(
                        0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen
                    )
                )
                wts_list[i].copy_(
                    torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1)
                )
            for i, op in enumerate(ref_ops):
                op(x_in, ids_list[i], wts_list[i], output=outs_ref[i])
            for o in outs_lru:
                o.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)

            for i in range(num_layers):
                assert outs_ref[i].abs().max().item() > 1e-3
                cos = torch.nn.functional.cosine_similarity(
                    outs_ref[i].float().reshape(-1),
                    outs_lru[i].float().reshape(-1),
                    dim=0,
                ).item()
                assert cos > 0.9999, f"pipelined CUDA graph replay {rep} layer {i}: cos={cos}"

        for i, w in enumerate(lru_weights):
            e2s, s2e, ts, clk, st = snaps[i]
            assert torch.equal(w.lru_state.eid_to_slot, e2s)
            assert torch.equal(w.lru_state.slot_to_eid, s2e)
            assert torch.equal(w.lru_state.slot_last_used, ts)
            assert torch.equal(w.lru_state.lru_clock, clk)
            assert torch.equal(w.lru_state.stats, st)
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        for w in lru_weights:
            w.close()


def test_sm8x_dynamic_lru_hoisted_2lru_2ahead_and_fail_closed():
    """Verify hoisted mixed-rate prefill with 2 Dynamic-LRU + 1 static bucket, 2-ahead CUDA graph, and 1-ahead fail-closed."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        build_dynamic_lru_swiglu_experts,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    hidden, inter, top_k, tokens = 256, 256, 2, 48
    # 2 layers, each with 1 static bucket (4 experts, 2-bit) + 2 Dynamic-LRU buckets (8 experts @ cap=4 each, 1.5-bit and 1-bit).
    e_s, e_l0, e_l1 = 4, 8, 8
    total_e = e_s + e_l0 + e_l1

    layers_ref = []
    layers_mix = []
    lru_to_close = []
    for li in range(2):
        c_s = _make_synthetic_cpu_experts(torch, num_experts=e_s, hidden=hidden, inter=inter, bits=2, seed=1100 + li * 10)
        c_l0 = _make_synthetic_cpu_experts(torch, num_experts=e_l0, hidden=hidden, inter=inter, bits=1.5, seed=1101 + li * 10)
        c_l1 = _make_synthetic_cpu_experts(torch, num_experts=e_l1, hidden=hidden, inter=inter, bits=1, seed=1102 + li * 10)
        b_static = _make_vram_ref_weight(torch, c_s, bits=2, hidden=hidden, inter=inter, device=device)
        b_l0_ref = _make_vram_ref_weight(torch, c_l0, bits=1.5, hidden=hidden, inter=inter, device=device)
        b_l1_ref = _make_vram_ref_weight(torch, c_l1, bits=1, hidden=hidden, inter=inter, device=device)

        lru0 = build_dynamic_lru_swiglu_experts(
            **c_l0,
            gate_bits=1.5, up_bits=1.5, down_bits=1.5, hidden_size=hidden, intermediate_size=inter,
            capacity=4, device=device, use_mapped_host=True,
        )
        lru1 = build_dynamic_lru_swiglu_experts(
            **c_l1,
            gate_bits=1, up_bits=1, down_bits=1, hidden_size=hidden, intermediate_size=inter,
            capacity=4, device=device, use_mapped_host=True,
        )
        lru_to_close.extend([lru0, lru1])
        e2b = torch.tensor([0] * e_s + [1] * e_l0 + [2] * e_l1, dtype=torch.int32, device=device)
        e2s = torch.tensor(list(range(e_s)) + list(range(e_l0)) + list(range(e_l1)), dtype=torch.int32, device=device)
        e2p = torch.arange(total_e, dtype=torch.int32, device=device)
        packed = dict(
            expert_to_packed=e2p,
            packed_gate_suh=torch.cat([b_static.gate_suh, b_l0_ref.gate_suh, b_l1_ref.gate_suh], dim=0).contiguous(),
            packed_gate_svh=torch.cat([b_static.gate_svh, b_l0_ref.gate_svh, b_l1_ref.gate_svh], dim=0).contiguous(),
            packed_up_suh=torch.cat([b_static.up_suh, b_l0_ref.up_suh, b_l1_ref.up_suh], dim=0).contiguous(),
            packed_up_svh=torch.cat([b_static.up_svh, b_l0_ref.up_svh, b_l1_ref.up_svh], dim=0).contiguous(),
            packed_down_suh=torch.cat([b_static.down_suh, b_l0_ref.down_suh, b_l1_ref.down_suh], dim=0).contiguous(),
            packed_down_svh=torch.cat([b_static.down_svh, b_l0_ref.down_svh, b_l1_ref.down_svh], dim=0).contiguous(),
        )
        layers_ref.append(EXL3MixedRateSwiGLURoutedExpertsWeight(
            buckets=(b_static, b_l0_ref, b_l1_ref), expert_to_bucket=e2b, expert_to_slot=e2s,
            num_experts=total_e, hidden_size=hidden, intermediate_size=inter, codebook="mul1", **packed,
        ))
        layers_mix.append(EXL3MixedRateSwiGLURoutedExpertsWeight(
            buckets=(b_static, lru0, lru1), expert_to_bucket=e2b, expert_to_slot=e2s,
            num_experts=total_e, hidden_size=hidden, intermediate_size=inter, codebook="mul1", **packed,
        ))

    gen = torch.Generator(device="cpu").manual_seed(1200)
    x = (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen) * 0.1).to(device)
    ids_list = [torch.randint(0, total_e, (tokens, top_k), dtype=torch.int32, generator=gen).to(device) for _ in range(2)]
    wts_list = [torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device) for _ in range(2)]
    outs_ref = [torch.empty_like(x) for _ in range(2)]
    outs_mix = [torch.empty_like(x) for _ in range(2)]

    session = PreparationSession()
    try:
        ref_ops = [
            PreparedEXL3MixedRateSwiGLURoutedExperts(x, layers_ref[i], ids_list[i], wts_list[i], outs_ref[i], session=session, name=f"ref_2lru_{i}")
            for i in range(2)
        ]
        mix_ops = [
            PreparedEXL3MixedRateSwiGLURoutedExperts(x, layers_mix[i], ids_list[i], wts_list[i], outs_mix[i], session=session, name=f"mix_2lru_{i}")
            for i in range(2)
        ]
        for op in (*ref_ops, *mix_ops):
            assert op._hoist_hadamard is True
            op._finalize()

        # Verify 1-ahead scheduling on a hoisted mixed-rate op fails closed.
        staged_ops = [s for op in mix_ops for s in op.dynamic_lru_prefill_ops()]
        assert len(staged_ops) == 4
        staged_ops[0].set_stage_schedule(slot=0, next_op=staged_ops[1], next_wait_free=False)
        with pytest.raises(ValueError, match="2-ahead slot-matched"):
            mix_ops[0](x, ids_list[0], wts_list[0], output=outs_mix[0])

        # Configure proper 2-ahead schedule across all 4 staged ops (slots 0,1,0,1).
        for idx, sop in enumerate(staged_ops):
            nxt = staged_ops[idx + 2] if idx + 2 < len(staged_ops) else None
            sop.set_stage_schedule(slot=idx & 1, next_op=nxt, next_wait_free=True)

        def run_2ahead():
            staged_ops[0].prefetch_async(0, wait_free=False)
            staged_ops[1].prefetch_async(1, wait_free=False)
            for i, op in enumerate(mix_ops):
                op(x, ids_list[i], wts_list[i], output=outs_mix[i])
            staged_ops[-1].join_copy_stream()

        run_2ahead()
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_2ahead()

        for i, op in enumerate(ref_ops):
            op(x, ids_list[i], wts_list[i], output=outs_ref[i])
        for o in outs_mix:
            o.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)

        for i in range(2):
            assert torch.isfinite(outs_mix[i]).all()
            cos = torch.nn.functional.cosine_similarity(
                outs_ref[i].float().reshape(-1), outs_mix[i].float().reshape(-1), dim=0
            ).item()
            rel_l2 = (outs_ref[i].float() - outs_mix[i].float()).norm().item() / max(outs_ref[i].float().norm().item(), 1e-6)
            assert cos > 0.999 and rel_l2 < 0.02, f"hoisted 2-LRU layer {i}: cos={cos}, rel_l2={rel_l2}"
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        for w in lru_to_close:
            w.close()


def test_sm8x_dynamic_lru_async_decode_overlap_and_valid_tokens_masking():
    """Verify async decode PCIe overlap + num_valid_tokens masking prevents stale output and counter desync."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        build_dynamic_lru_swiglu_experts,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda:0")
    hidden, inter, top_k, tokens = 256, 256, 2, 6
    e_s, e_l = 4, 16
    total_e = e_s + e_l
    cap = 12  # >= tokens * top_k = 12

    c_s = _make_synthetic_cpu_experts(torch, num_experts=e_s, hidden=hidden, inter=inter, bits=2, seed=1300)
    c_l = _make_synthetic_cpu_experts(torch, num_experts=e_l, hidden=hidden, inter=inter, bits=1.5, seed=1301)
    b_static = _make_vram_ref_weight(torch, c_s, bits=2, hidden=hidden, inter=inter, device=device)
    b_lru_ref = _make_vram_ref_weight(torch, c_l, bits=1.5, hidden=hidden, inter=inter, device=device)
    lru_w = build_dynamic_lru_swiglu_experts(
        **c_l,
        gate_bits=1.5, up_bits=1.5, down_bits=1.5, hidden_size=hidden, intermediate_size=inter,
        capacity=cap, device=device, use_mapped_host=True,
    )
    e2b = torch.tensor([0] * e_s + [1] * e_l, dtype=torch.int32, device=device)
    e2s = torch.tensor(list(range(e_s)) + list(range(e_l)), dtype=torch.int32, device=device)
    ref_w = EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=(b_static, b_lru_ref), expert_to_bucket=e2b, expert_to_slot=e2s,
        num_experts=total_e, hidden_size=hidden, intermediate_size=inter, codebook="mul1",
    )
    mix_w = EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=(b_static, lru_w), expert_to_bucket=e2b, expert_to_slot=e2s,
        num_experts=total_e, hidden_size=hidden, intermediate_size=inter, codebook="mul1",
    )

    gen = torch.Generator(device="cpu").manual_seed(1310)
    x = (torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen) * 0.1).to(device)
    # Intentionally leave UNMASKED valid expert IDs in padded rows [4..5] while num_valid_tokens = [4].
    ids = torch.randint(0, total_e, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    n_valid = torch.tensor([4], dtype=torch.int32, device=device)
    out_ref = torch.empty_like(x)
    out_ov = torch.empty_like(x)

    session = PreparationSession()
    try:
        ref_op = PreparedEXL3MixedRateSwiGLURoutedExperts(x, ref_w, ids, wts, out_ref, session=session, name="ref_ov")
        ov_op = PreparedEXL3MixedRateSwiGLURoutedExperts(x, mix_w, ids, wts, out_ov, session=session, name="mix_ov")
        assert ov_op.supports_async_decode_overlap is True
        ref_op._finalize()
        ov_op._finalize()

        def run_overlap():
            ov_op.begin_async_decode_overlap(ids, wts, num_valid_tokens=n_valid)
            ov_op.run_static_decode_buckets(x, num_valid_tokens=n_valid)
            ov_op.finish_async_decode_overlap(x, wts, output=out_ov)

        run_overlap()
        torch.cuda.synchronize(device)
        lru_w.seed_slots()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_overlap()

        # Run 4 replays with different unmasked padded IDs to prove zero stale output and zero counter corruption.
        for step in range(4):
            x.copy_(torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen) * 0.1)
            ids.copy_(torch.randint(0, total_e, (tokens, top_k), dtype=torch.int32, generator=gen))
            wts.copy_(torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1))
            ids_masked = ids.clone()
            ids_masked[4:, :] = -1
            out_ref.fill_(float("nan"))
            out_ov.fill_(float("nan"))
            ref_op(x, ids_masked, wts, output=out_ref)
            g.replay()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out_ov).all(), f"step {step}: non-finite output"
            assert (out_ov[4:] == 0).all(), f"step {step}: padded rows not zeroed"
            torch.testing.assert_close(out_ov[:4], out_ref[:4], atol=1e-2, rtol=1e-2)
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        lru_w.close()


def test_sm8x_dynamic_lru_decode_when_tk_exceeds_capacity():
    """Verify CuTe LRU decode handles num_experts == capacity < tokens * top_k."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dynamic_lru_moe import (
        PreparedEXL3DynamicLRUSwiGLURoutedExperts,
        build_dynamic_lru_swiglu_experts,
        release_exl3_dynamic_lru_session_state,
    )

    device = torch.device("cuda", 0)
    num_experts, capacity, hidden, inter, tokens, top_k, bits = 32, 32, 2560, 640, 8, 8, 2
    assert tokens * top_k > capacity
    cpu_t = _make_synthetic_cpu_experts(
        torch, num_experts=num_experts, hidden=hidden, inter=inter, bits=bits, seed=1401
    )
    ref_w = _make_vram_ref_weight(
        torch, cpu_t, bits=bits, hidden=hidden, inter=inter, device=device
    )
    lru_w = build_dynamic_lru_swiglu_experts(
        **cpu_t,
        gate_bits=bits,
        up_bits=bits,
        down_bits=bits,
        hidden_size=hidden,
        intermediate_size=inter,
        capacity=capacity,
        device=device,
        use_mapped_host=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(1402)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((tokens, top_k), generator=gen), dim=-1).to(device)
    out_ref = torch.full((tokens, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    out_lru = torch.full((tokens, hidden), float("nan"), dtype=torch.bfloat16, device=device)

    session = PreparationSession()
    try:
        lru_w.reset_empty()
        op_ref = PreparedEXL3SwiGLURoutedExperts(x, ref_w, ids, wts, out_ref, session=session, name="ref_tk_gt_cap")
        op_lru = PreparedEXL3DynamicLRUSwiGLURoutedExperts(
            x, lru_w, ids, wts, out_lru, session=session, name="lru_tk_gt_cap"
        )
        op_ref._finalize()
        op_lru._finalize()

        op_ref(x, ids, wts, output=out_ref)
        op_lru(x, ids, wts, output=out_lru)
        torch.cuda.synchronize(device)
        assert (out_ref - out_lru).abs().max().item() == 0.0
        _assert_lru_bijection(lru_w.lru_state, capacity, num_experts)
    finally:
        release_exl3_dynamic_lru_session_state(session)
        release_exl3_session_state(session)
        lru_w.close()
