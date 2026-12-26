# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in SM80/SM86/SM89 CUDA parity and CUDA-graph replay tests.

Skipped unless ``FLARE_RUN_CUDA_TESTS=1`` is set on an Ampere (SM80/SM86) or
Ada Lovelace (SM89) GPU. Imports PyTorch lazily so offline CPU test collection
does not load ``torch``.
"""

from __future__ import annotations

import os

import pytest

from hyperflare_ampere_ada_recipes.components.capabilities import is_ampere_or_ada


def _require_sm8x_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run SM80/SM86/SM89 CUDA parity tests")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    device = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(device)
    if not is_ampere_or_ada(cap):
        pytest.skip(f"requires SM80/SM86/SM89 GPU, found SM{cap[0]}{cap[1]}")
    return device


def _sdpa_reference(q, k, v, *, causal: bool):
    import torch

    gqa = q.shape[1] // k.shape[1]
    k_rep = k.repeat_interleave(gqa, dim=1)
    v_rep = v.repeat_interleave(gqa, dim=1)
    qt = q.transpose(0, 1).unsqueeze(0).float()
    kt = k_rep.transpose(0, 1).unsqueeze(0).float()
    vt = v_rep.transpose(0, 1).unsqueeze(0).float()
    if causal and q.shape[0] != k.shape[0]:
        q_pos = torch.arange(k.shape[0] - q.shape[0], k.shape[0], device=q.device).unsqueeze(1)
        k_pos = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos
        out = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, is_causal=causal)
    return out.squeeze(0).transpose(0, 1).to(q.dtype)


def test_paged_kv_write_skips_negative_slots_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import paged_kv_write

    k_cache = torch.full((4, 16, 4, 64), -3.0, dtype=torch.bfloat16, device=device)
    v_cache = torch.full((4, 16, 4, 64), -5.0, dtype=torch.bfloat16, device=device)
    key = torch.randn((3, 4, 64), dtype=torch.bfloat16, device=device)
    val = torch.randn((3, 4, 64), dtype=torch.bfloat16, device=device)
    slots = torch.tensor([17, -1, 35], dtype=torch.int32, device=device)

    paged_kv_write(key, val, k_cache, v_cache, slots)
    torch.testing.assert_close(k_cache[1, 1], key[0])
    torch.testing.assert_close(v_cache[2, 3], val[2])
    assert torch.all(k_cache[0] == -3.0)
    assert torch.all(v_cache[0] == -5.0)


def test_flashinfer_fa2_paged_and_ragged_graph_replay_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        FlashInferFA2PagedAttention,
        FlashInferFA2RaggedAttention,
        FlashInferFA2Workspace,
    )

    torch.manual_seed(42)
    ws = FlashInferFA2Workspace(device)

    page_size = 16
    num_qo_heads, num_kv_heads, head_dim = 8, 2, 128
    k_cache = torch.randn((16, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_cache = torch.randn((16, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    paged_attn = FlashInferFA2PagedAttention(
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_tokens=4,
        batch_size=2,
        max_pages=8,
        workspace=ws,
        k_cache_sample=k_cache,
        v_cache_sample=v_cache,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        causal=True,
    )

    q = torch.randn((4, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device)
    out = torch.zeros_like(q)
    page_table = torch.tensor([[0, 1, 2, 3, 0, 0, 0, 0], [4, 5, 6, 7, 0, 0, 0, 0]], dtype=torch.int32, device=device)
    seqlens = torch.tensor([20, 0], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 2, 2], dtype=torch.int32, device=device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paged_attn(q, k_cache, v_cache, page_table, seqlens, cu_q, out)

    graph.replay()
    k_seq0 = k_cache[page_table[0, :2]].reshape(-1, num_kv_heads, head_dim)[:20]
    v_seq0 = v_cache[page_table[0, :2]].reshape(-1, num_kv_heads, head_dim)[:20]
    ref0 = _sdpa_reference(q[:2], k_seq0, v_seq0, causal=True)
    torch.testing.assert_close(out[:2], ref0, atol=2e-2, rtol=2e-2)

    seqlens.copy_(torch.tensor([20, 18], dtype=torch.int32, device=device))
    cu_q.copy_(torch.tensor([0, 2, 4], dtype=torch.int32, device=device))
    graph.replay()
    k_seq1 = k_cache[page_table[1, :2]].reshape(-1, num_kv_heads, head_dim)[:18]
    v_seq1 = v_cache[page_table[1, :2]].reshape(-1, num_kv_heads, head_dim)[:18]
    ref1 = _sdpa_reference(q[2:4], k_seq1, v_seq1, causal=True)
    torch.testing.assert_close(out[2:4], ref1, atol=2e-2, rtol=2e-2)

    ragged = FlashInferFA2RaggedAttention(
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_tokens=12,
        batch_size=2,
        dtype=torch.bfloat16,
        workspace=ws,
        causal=False,
    )
    rq = torch.randn((12, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device)
    rk = torch.randn((12, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    rv = torch.randn((12, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    ro = torch.zeros_like(rq)
    rcu = torch.tensor([0, 7, 12], dtype=torch.int32, device=device)
    ragged(rq, rk, rv, rcu, ro)
    torch.testing.assert_close(ro[:7], _sdpa_reference(rq[:7], rk[:7], rv[:7], causal=False), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ro[7:12], _sdpa_reference(rq[7:12], rk[7:12], rv[7:12], causal=False), atol=2e-2, rtol=2e-2)


def test_prepared_dense_and_humming_linear_graph_replay_cuda():
    device = _require_sm8x_cuda()
    import torch
    from humming import dtypes
    from humming.ops.weight import pack_weight, quant_weight
    from humming.schema import HummingWeightSchema
    from hyperflare_ampere_ada_recipes.components.linear import (
        DenseLinearWeight,
        HummingLinearWeight,
        PreparedDenseLinear,
        PreparedHummingLinear,
    )

    torch.manual_seed(7)

    w_dense = torch.randn((256, 512), dtype=torch.bfloat16, device=device)
    b_dense = torch.randn((256,), dtype=torch.bfloat16, device=device)
    dense_op = PreparedDenseLinear(DenseLinearWeight(w_dense, b_dense))
    x = torch.randn((8, 512), dtype=torch.bfloat16, device=device)
    out = torch.empty((8, 256), dtype=torch.bfloat16, device=device)
    # Warm up cuBLAS handle before entering CUDA graph capture.
    dense_op(x, output=out)
    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dense_op(x, output=out)
    g.replay()
    torch.testing.assert_close(out, torch.nn.functional.linear(x, w_dense, b_dense), atol=2e-2, rtol=2e-2)

    w_ref = torch.randn((256, 512), dtype=torch.bfloat16, device=device)
    q_int, w_scale, _ = quant_weight(
        w_ref,
        source_dtype_str="bfloat16",
        target_dtype_str="int4",
        group_size=128,
        has_scale=True,
        use_e8m0_scale=False,
        has_zero_point=False,
        is_fp_zero_point=False,
    )
    packed = pack_weight(q_int, num_bits=4)
    schema = HummingWeightSchema(
        b_dtype=dtypes.int4,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    humming_op = PreparedHummingLinear(
        HummingLinearWeight(
            shape_n=256,
            shape_k=512,
            weight=packed,
            weight_scale=w_scale.to(torch.bfloat16),
            weight_schema=schema,
            torch_dtype=torch.bfloat16,
        ),
        device=device,
        warmup_tokens=8,
    )
    h_out = torch.empty((8, 256), dtype=torch.bfloat16, device=device)
    hg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(hg):
        humming_op(x, output=h_out)
    hg.replay()
    assert torch.isfinite(h_out).all()


def test_moe_routing_triton_matches_reference_and_humming_moe_cuda():
    device = _require_sm8x_cuda()
    import torch
    from humming import dtypes
    from humming.ops.weight import pack_weight, quant_weight
    from humming.schema import HummingWeightSchema
    from hyperflare_ampere_ada_recipes.components.moe import (
        HummingMoEWeight,
        MoERoutingScratch,
        PreparedHummingMoE,
        align_moe_routes_reference,
    )

    torch.manual_seed(11)

    topk_list = [[2, 0], [-1, -1], [0, 3], [1, 2]]
    topk = torch.tensor(topk_list, dtype=torch.int32, device=device)
    scratch = MoERoutingScratch(num_tokens=4, top_k=2, num_experts=4, block_size=16, device=device)
    sorted_ids, expert_ids, num_padded = scratch.pack(topk)
    ref = align_moe_routes_reference(topk_list, num_experts=4, block_size=16)

    n_pad = int(num_padded.item())
    assert n_pad == ref.num_tokens_padded
    assert sorted_ids[:n_pad].cpu().tolist() == list(ref.sorted_ids[:n_pad])
    assert expert_ids[: n_pad // 16].cpu().tolist() == list(ref.expert_ids[: n_pad // 16])

    num_experts, shape_n, shape_k = 4, 256, 512
    w_ref = torch.randn((num_experts, shape_n, shape_k), dtype=torch.bfloat16, device=device)
    q_int, w_scale, _ = quant_weight(
        w_ref,
        source_dtype_str="bfloat16",
        target_dtype_str="int4",
        group_size=128,
        has_scale=True,
        use_e8m0_scale=False,
        has_zero_point=False,
        is_fp_zero_point=False,
    )
    packed = pack_weight(q_int, num_bits=4)
    schema = HummingWeightSchema(
        b_dtype=dtypes.int4,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )
    moe_op = PreparedHummingMoE(
        HummingMoEWeight(
            num_experts=num_experts,
            shape_n=shape_n,
            shape_k=shape_k,
            weight=packed,
            weight_scale=w_scale.to(torch.bfloat16),
            weight_schema=schema,
            torch_dtype=torch.bfloat16,
        ),
        max_tokens=4,
        top_k=2,
        device=device,
    )
    routing = MoERoutingScratch(
        num_tokens=4,
        top_k=2,
        num_experts=num_experts,
        block_size=moe_op.block_size_m,
        device=device,
    )
    x = torch.randn((4, shape_k), dtype=torch.bfloat16, device=device)
    out = torch.empty((8, shape_n), dtype=torch.bfloat16, device=device)
    s_ids, e_ids, n_pad_t = routing.pack(topk)
    moe_op(x, sorted_ids=s_ids, expert_ids=e_ids, num_tokens_padded=n_pad_t, output=out)
    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_ids, e_ids, n_pad_t = routing.pack(topk)
        moe_op(x, sorted_ids=s_ids, expert_ids=e_ids, num_tokens_padded=n_pad_t, output=out)
    g.replay()
    assert torch.isfinite(out).all()


def test_paged_kv_write_and_fa2_fp8_e4m3fn_cuda():
    device = _require_sm8x_cuda()
    import torch
    from hyperflare_ampere_ada_recipes.components.flashinfer_attention import (
        FlashInferFA2PagedAttention,
        FlashInferFA2Workspace,
        paged_kv_write,
    )

    torch.manual_seed(17)
    page_size = 16
    k_cache = torch.zeros((4, page_size, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.zeros((4, page_size, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    key = torch.randn((24, 2, 256), dtype=torch.bfloat16, device=device) * 0.5
    val = torch.randn((24, 2, 256), dtype=torch.bfloat16, device=device) * 0.5
    key[0, 0, 0] = 600.0
    key[0, 0, 1] = -600.0
    val[0, 0, 0] = 0.0025
    val[0, 0, 1] = -0.0025
    slots = torch.arange(24, dtype=torch.int32, device=device)
    slots[3] = -1

    paged_kv_write(key, val, k_cache, v_cache, slots)
    assert torch.isfinite(k_cache.float()).all()
    assert torch.isfinite(v_cache.float()).all()
    expected_k = key.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    expected_v = val.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(k_cache[0, 0].view(torch.uint8), expected_k[0])
    assert torch.equal(v_cache[0, 0].view(torch.uint8), expected_v[0])
    assert torch.all(k_cache[0, 3].view(torch.uint8) == 0)

    ws = FlashInferFA2Workspace(device)
    attn = FlashInferFA2PagedAttention(
        num_qo_heads=32,
        num_kv_heads=2,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=page_size,
        max_tokens=4,
        batch_size=1,
        max_pages=4,
        workspace=ws,
        k_cache_sample=k_cache,
        v_cache_sample=v_cache,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        causal=True,
    )
    q = torch.randn((4, 32, 256), dtype=torch.bfloat16, device=device) * 0.5
    out = torch.zeros_like(q)
    pt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    sl = torch.tensor([24], dtype=torch.int32, device=device)
    cuq = torch.tensor([0, 4], dtype=torch.int32, device=device)
    attn(q, k_cache, v_cache, pt, sl, cuq, out)
    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn(q, k_cache, v_cache, pt, sl, cuq, out)
    g.replay()
    torch.cuda.synchronize(device)
    k_seq = k_cache[:2].reshape(-1, 2, 256)[:24].to(torch.bfloat16)
    v_seq = v_cache[:2].reshape(-1, 2, 256)[:24].to(torch.bfloat16)
    ref = _sdpa_reference(q, k_seq, v_seq, causal=True)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
