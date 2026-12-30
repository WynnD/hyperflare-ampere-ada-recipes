# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 CUDA parity and CUDA-graph tests for standalone Qwen3.8 layer modules."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest


def _require_sm8x_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run SM8x CUDA tests")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cc = torch.cuda.get_device_capability(0)
    if cc not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"requires SM80/SM86/SM89 GPU, got {cc}")
    return torch


def _make_exl3_weight(torch, k: int, n: int, bits: int | float, device):
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight

    half_bits = int(round(bits * 2))
    trellis = torch.randint(
        -32768,
        32767,
        (k // 16, n // 16, 8 * half_bits),
        dtype=torch.int16,
        device=device,
    )
    suh = torch.where(torch.rand((k,), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = torch.where(torch.rand((n,), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    return EXL3TrellisWeight(trellis, suh, svh, bits, k, n)


def _make_mixed_rate_experts(
    torch,
    *,
    hidden: int,
    inter: int,
    bucket_specs: tuple[tuple[int, int | float, int | float, int | float], ...],
    device,
):
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        EXL3SwiGLURoutedExpertsWeight,
    )

    total_experts = sum(spec[0] for spec in bucket_specs)
    packed_gate_suh = torch.where(
        torch.rand((total_experts, hidden), device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16)
    packed_gate_svh = torch.where(
        torch.rand((total_experts, inter), device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16)
    packed_up_suh = torch.where(
        torch.rand((total_experts, hidden), device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16)
    packed_up_svh = torch.where(
        torch.rand((total_experts, inter), device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16)
    packed_down_suh = torch.where(
        torch.rand((total_experts, inter), device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16)
    packed_down_svh = torch.where(
        torch.rand((total_experts, hidden), device=device) > 0.5, 1.0, -1.0
    ).to(torch.float16)

    buckets = []
    e2b = []
    e2s = []
    e2p = []
    offset = 0
    for b_idx, (count, g_bits, u_bits, d_bits) in enumerate(bucket_specs):
        g_hb = int(round(g_bits * 2))
        u_hb = int(round(u_bits * 2))
        d_hb = int(round(d_bits * 2))
        b_weight = EXL3SwiGLURoutedExpertsWeight(
            gate_trellis=torch.randint(
                -32768, 32767, (count, hidden // 16, inter // 16, 8 * g_hb), dtype=torch.int16, device=device
            ),
            gate_suh=packed_gate_suh[offset : offset + count],
            gate_svh=packed_gate_svh[offset : offset + count],
            up_trellis=torch.randint(
                -32768, 32767, (count, hidden // 16, inter // 16, 8 * u_hb), dtype=torch.int16, device=device
            ),
            up_suh=packed_up_suh[offset : offset + count],
            up_svh=packed_up_svh[offset : offset + count],
            down_trellis=torch.randint(
                -32768, 32767, (count, inter // 16, hidden // 16, 8 * d_hb), dtype=torch.int16, device=device
            ),
            down_suh=packed_down_suh[offset : offset + count],
            down_svh=packed_down_svh[offset : offset + count],
            gate_bits=g_bits,
            up_bits=u_bits,
            down_bits=d_bits,
            num_experts=count,
            hidden_size=hidden,
            intermediate_size=inter,
        )
        buckets.append(b_weight)
        for slot in range(count):
            e2b.append(b_idx)
            e2s.append(slot)
            e2p.append(offset + slot)
        offset += count

    return EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=tuple(buckets),
        expert_to_bucket=torch.tensor(e2b, dtype=torch.int32, device=device),
        expert_to_slot=torch.tensor(e2s, dtype=torch.int32, device=device),
        num_experts=total_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        expert_to_packed=torch.tensor(e2p, dtype=torch.int32, device=device),
        packed_gate_suh=packed_gate_suh,
        packed_gate_svh=packed_gate_svh,
        packed_up_suh=packed_up_suh,
        packed_up_svh=packed_up_svh,
        packed_down_suh=packed_down_suh,
        packed_down_svh=packed_down_svh,
    )


def test_sm8x_prepared_qwen_moe_mixed_rate_and_paired_shared_parity_and_graph():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PairedTrellisProjection,
        TrellisProjection,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.linear import GroupedLinearWeights
    from hyperflare_ampere_ada_recipes.recipes.qwen38.moe import PreparedQwenMoE, QwenMoeScratch
    from hyperflare_ampere_ada_recipes.recipes.qwen38.weights import (
        QwenMoeWeights,
        SharedExpertWeights,
    )
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(101)
    hidden, inter, top_k = 512, 256, 4
    # 4 mixed-rate buckets mimicking Qwen3.8-Flash-Next 1.32bpw
    bucket_specs = ((8, 1, 1, 1), (8, 1.5, 1.5, 1.5), (8, 2, 2, 2), (8, 2.5, 2.5, 2.5))
    num_experts = sum(s[0] for s in bucket_specs)

    experts_w = _make_mixed_rate_experts(
        torch, hidden=hidden, inter=inter, bucket_specs=bucket_specs, device=device
    )
    router_w = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device) * 0.05
    sh_gate_w = _make_exl3_weight(torch, hidden, inter, 5, device)
    sh_up_w = _make_exl3_weight(torch, hidden, inter, 5, device)
    sh_down_w = _make_exl3_weight(torch, inter, hidden, 5, device)
    sh_gate_logit_w = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.05

    moe_w = QwenMoeWeights(
        router=router_w,
        experts=experts_w,
        shared=SharedExpertWeights(
            gate_up=GroupedLinearWeights(parts=(sh_gate_w, sh_up_w), widths=(inter, inter)),
            down=sh_down_w,
            gate=sh_gate_logit_w,
        ),
    )

    for tokens in (1, 6, 12, 24):
        with RecordedPreparationSession(
            device=device,
            checkpoint="test",
            workload_schema="test",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            try:
                x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.05
                scratch = QwenMoeScratch.allocate(
                    tokens,
                    device,
                    intermediate=inter,
                    hidden_size=hidden,
                    num_experts=num_experts,
                    top_k=top_k,
                )
                moe = PreparedQwenMoE(
                    x,
                    moe_w,
                    session=session,
                    name=f"test_moe_t{tokens}",
                    scratch=scratch,
                    top_k=top_k,
                )
                assert isinstance(moe.shared.paired_gate_up, PairedTrellisProjection)

                # Reference separate projections for shared expert gate/up/down
                ref_gate_out = torch.empty((tokens, inter), dtype=torch.bfloat16, device=device)
                ref_up_out = torch.empty((tokens, inter), dtype=torch.bfloat16, device=device)
                ref_down_out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                ref_gate_p = TrellisProjection(x, sh_gate_w, ref_gate_out, session=session, name=f"ref_g_{tokens}")
                ref_up_p = TrellisProjection(x, sh_up_w, ref_up_out, session=session, name=f"ref_u_{tokens}")
                ref_down_p = TrellisProjection(ref_gate_out, sh_down_w, ref_down_out, session=session, name=f"ref_d_{tokens}")

                out = moe(x)
                assert torch.isfinite(out).all()

                # Recompute reference shared expert + combine with routed output
                g = ref_gate_p(x, output=ref_gate_out)
                u = ref_up_p(x, output=ref_up_out)
                torch.testing.assert_close(moe.shared.scratch.gate, g, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(moe.shared.scratch.up, u, atol=1e-2, rtol=1e-2)
                inter_ref = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16)
                sh_ref = ref_down_p(inter_ref, output=ref_down_out)
                sh_sig = torch.sigmoid((x @ sh_gate_logit_w.t()).float()).to(torch.bfloat16)
                expected = (
                    moe.scratch.routed_output.float() + (sh_sig.float() * sh_ref.float()).to(torch.bfloat16).float()
                ).to(torch.bfloat16)
                torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)

                # CUDA graph capture + replay at T=6
                if tokens == 6:
                    x_static = x.clone()
                    out_static = torch.empty_like(out)
                    moe(x_static, output=out_static)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        moe(x_static, output=out_static)
                    x2 = torch.randn_like(x) * 0.05
                    eager_out2 = moe(x2).clone()
                    x_static.copy_(x2)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    torch.testing.assert_close(out_static, eager_out2, atol=0.0, rtol=0.0)
            finally:
                release_exl3_session_state(session)


def test_sm8x_prepared_attention_paired_kv_parity_and_graph():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PairedTrellisProjection,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.attention import (
        PreparedAttention,
        QSAMetadata,
        QSAScratch,
        QSAState,
        RotaryTables,
    )
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(202)
    hidden = 512
    q_heads, kv_heads = 4, 2
    q_width = q_heads * 512
    kv_width = kv_heads * 256

    w_q = _make_exl3_weight(torch, hidden, q_width, 5, device)
    w_k = _make_exl3_weight(torch, hidden, kv_width, 5, device)
    w_v = _make_exl3_weight(torch, hidden, kv_width, 5, device)
    w_o = _make_exl3_weight(torch, q_heads * 256, hidden, 5, device)
    w_index = torch.randn((640, hidden), dtype=torch.bfloat16, device=device) * 0.05
    q_norm = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.1
    k_norm = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.1
    idx_q_norm = torch.ones((128,), dtype=torch.float32, device=device)
    idx_k_norm = torch.ones((128,), dtype=torch.float32, device=device)

    weights = {
        "q_proj": w_q,
        "k_proj": w_k,
        "v_proj": w_v,
        "o_proj": w_o,
        "indexer.index_qk_proj": w_index,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "indexer.q_layernorm": idx_q_norm,
        "indexer.k_layernorm": idx_k_norm,
    }
    rotary = RotaryTables.allocate(None, capacity=512, device=device)

    for tokens in (1, 6, 12, 32):
        with RecordedPreparationSession(
            device=device,
            checkpoint="test",
            workload_schema="test",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            try:
                batch = 2 if tokens >= 6 else 1
                x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.05
                state = QSAState.allocate(
                    pages=16,
                    slots=4,
                    device=device,
                    page_size=64,
                    draft_tokens=5,
                    kv_heads=kv_heads,
                    int8_kv=False,
                )
                meta = QSAMetadata.allocate(
                    tokens=tokens, batch=batch, context=256, device=device, page_size=64
                )
                scratch = QSAScratch.allocate(
                    tokens, device, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden
                )
                attn = PreparedAttention(
                    weights,
                    x,
                    scratch,
                    state,
                    meta,
                    rotary,
                    session=session,
                    name=f"test_qsa_t{tokens}",
                    draft_tokens=5,
                )
                assert isinstance(attn.paired_kv, PairedTrellisProjection)

                # Populate active metadata (leave last row inactive for tokens >= 6 to test masking)
                active = tokens - 1 if tokens >= 6 else tokens
                meta.main_block_table[0, 0] = 0
                meta.compressed_block_table[0, 0] = 0
                meta.raw_state_slot_ids[0] = 0
                meta.request_ids.fill_(-1)
                meta.request_ids[:active] = 0
                meta.query_positions.fill_(-1)
                meta.query_positions[:active] = torch.arange(active, dtype=torch.int64, device=device)
                meta.rope_positions.fill_(-1)
                meta.rope_positions[:active] = (
                    torch.arange(active, dtype=torch.int64, device=device)[:, None].expand(active, 3)
                )
                meta.slot_mapping.fill_(-1)
                meta.slot_mapping[:active] = torch.arange(active, dtype=torch.int64, device=device)
                meta.sequence_lengths.zero_()
                meta.sequence_lengths[0] = active
                meta.query_start_loc.zero_()
                meta.query_start_loc[1:] = active
                meta.num_accepted_tokens.zero_()
                meta.is_prefilling.zero_()
                meta.is_prefilling[0] = tokens >= 32

                out = attn(x)
                assert out is not None
                assert torch.isfinite(out).all()
                assert out[:active].abs().max().item() > 0.0
                if active < tokens:
                    assert (out[active:] == 0).all(), "inactive QSA rows must be exact zero"

                # Direct parity check of PreparedBF16SparseAttentionSM8x vs b12x reference
                from b12x.attention.qsa.reference import sparse_paged_gqa_reference

                ref_att = sparse_paged_gqa_reference(
                    scratch.query,
                    state.main_k_cache,
                    state.main_v_cache,
                    meta.main_block_table,
                    meta.request_ids,
                    scratch.selected_positions,
                    meta.query_positions,
                )
                torch.testing.assert_close(
                    scratch.attended[:active], ref_att[:active], atol=2e-2, rtol=2e-2
                )

                # CUDA graph capture + replay at T=6
                if tokens == 6:
                    x_static = x.clone()
                    out_static = torch.empty_like(out)
                    attn(x_static, output=out_static)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        attn(x_static, output=out_static)
                    x2 = torch.randn_like(x) * 0.05
                    eager_out2 = attn(x2).clone()
                    x_static.copy_(x2)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    torch.testing.assert_close(out_static, eager_out2, atol=0.0, rtol=0.0)
            finally:
                release_exl3_session_state(session)

    # Also verify INT8 KV mode end-to-end at T=6 with CUDA graph replay
    with RecordedPreparationSession(
        device=device,
        checkpoint="test",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        try:
            tokens = 6
            x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.05
            state = QSAState.allocate(
                pages=16,
                slots=4,
                device=device,
                page_size=64,
                draft_tokens=5,
                kv_heads=kv_heads,
                int8_kv=True,
            )
            meta = QSAMetadata.allocate(
                tokens=tokens, batch=2, context=256, device=device, page_size=64
            )
            scratch = QSAScratch.allocate(
                tokens, device, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden, int8_kv=True
            )
            attn_i8 = PreparedAttention(
                weights,
                x,
                scratch,
                state,
                meta,
                rotary,
                session=session,
                name="test_qsa_int8_t6",
                draft_tokens=5,
            )
            assert isinstance(attn_i8.paired_kv, PairedTrellisProjection)
            meta.main_block_table[0, 0] = 0
            meta.compressed_block_table[0, 0] = 0
            meta.raw_state_slot_ids[0] = 0
            meta.request_ids.fill_(-1)
            meta.request_ids[:5] = 0
            meta.query_positions.fill_(-1)
            meta.query_positions[:5] = torch.arange(5, dtype=torch.int64, device=device)
            meta.rope_positions.fill_(-1)
            meta.rope_positions[:5] = (
                torch.arange(5, dtype=torch.int64, device=device)[:, None].expand(5, 3)
            )
            meta.slot_mapping.fill_(-1)
            meta.slot_mapping[:5] = torch.arange(5, dtype=torch.int64, device=device)
            meta.sequence_lengths.zero_()
            meta.sequence_lengths[0] = 5
            meta.query_start_loc.zero_()
            meta.query_start_loc[1:] = 5

            out_i8 = attn_i8(x)
            assert out_i8 is not None
            assert torch.isfinite(out_i8).all()
            assert out_i8[:5].abs().max().item() > 0.0
            assert (out_i8[5:] == 0).all()

            x_static = x.clone()
            out_static = torch.empty_like(out_i8)
            attn_i8(x_static, output=out_static)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                attn_i8(x_static, output=out_static)
            x2 = torch.randn_like(x) * 0.05
            eager2 = attn_i8(x2).clone()
            x_static.copy_(x2)
            graph.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_static, eager2, atol=0.0, rtol=0.0)
        finally:
            release_exl3_session_state(session)


def test_sm8x_int8_qsa_numerical_parity_split_and_prefill():
    """Verify numerical parity of both _sparse_paged_gqa_int8_split (rows=6) and _sparse_paged_gqa_int8 (rows=144)."""
    import math

    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.int8_qsa import (
        INT8_QSA_HEAD_BYTES,
        INT8_QSA_HEAD_DIM,
        PreparedInt8SparseAttention,
        int8_qsa_write,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(707)
    q_heads, kv_heads, head_dim = 16, 2, INT8_QSA_HEAD_DIM
    group = q_heads // kv_heads
    num_pages, kv_len, width = 8, 96, 64

    k_bf16 = (torch.randn((kv_len, kv_heads, head_dim), dtype=torch.bfloat16, generator=gen) * 0.25).to(device)
    v_bf16 = (torch.randn((kv_len, kv_heads, head_dim), dtype=torch.bfloat16, generator=gen) * 0.25).to(device)
    main_k_i8 = torch.zeros((num_pages, kv_heads, INT8_QSA_HEAD_BYTES), dtype=torch.uint8, device=device)
    main_v_i8 = torch.zeros((num_pages, kv_heads, INT8_QSA_HEAD_BYTES), dtype=torch.uint8, device=device)

    slots = torch.arange(kv_len, dtype=torch.int64, device=device)
    int8_qsa_write(k_bf16, v_bf16, main_k_i8, main_v_i8, slot_mapping=slots)

    # Selected tokens are [0..width-1] for every valid row, so BF16 reference is exact SDPA over k_bf16[:width], v_bf16[:width].
    k_sel = k_bf16[:width].float()  # [width, kv_heads, D]
    v_sel = v_bf16[:width].float()

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(1, num_pages)
    for rows, valid_rows in ((6, 5), (144, 136)):
        q = (torch.randn((rows, q_heads, head_dim), dtype=torch.bfloat16, generator=gen) * 0.25).to(device)
        sel = torch.arange(width, dtype=torch.int32, device=device).unsqueeze(0).expand(rows, width).contiguous()
        reqs = torch.full((rows,), -1, dtype=torch.int32, device=device)
        reqs[:valid_rows] = 0
        pos = torch.full((rows,), -1, dtype=torch.int32, device=device)
        pos[:valid_rows] = kv_len - 1
        out = torch.full_like(q, float("nan"))

        op = PreparedInt8SparseAttention(
            q, main_k_i8, main_v_i8, sel, block_table, reqs, pos, out
        )
        assert (op.splits > 1) == (rows <= 128)
        op(main_k_i8, main_v_i8, query=q, selected=sel, block_table=block_table, requests=reqs, positions=pos)

        q_v = q[:valid_rows].float().view(valid_rows, kv_heads, group, head_dim)
        scores = torch.einsum("rkgd,wkd->rkgw", q_v, k_sel) / math.sqrt(head_dim)
        probs = torch.softmax(scores, dim=-1)
        ref = torch.einsum("rkgw,wkd->rkgd", probs, v_sel).reshape(valid_rows, q_heads, head_dim)
        torch.cuda.synchronize(device)

        assert torch.isfinite(out).all()
        assert (out[valid_rows:] == 0).all()
        cos = torch.nn.functional.cosine_similarity(
            ref.reshape(-1), out[:valid_rows].float().reshape(-1), dim=0
        ).item()
        rel_l2 = (ref - out[:valid_rows].float()).norm().item() / max(ref.norm().item(), 1e-6)
        assert cos > 0.999 and rel_l2 < 0.03, f"rows={rows}: cos={cos}, rel_l2={rel_l2}"


def test_sm8x_prepared_mtp_feedback_parity_and_graph():
    torch = _require_sm8x_cuda()
    from b12x.sequence.mtp_feedback.reference import feedback as ref_feedback

    from hyperflare_ampere_ada_recipes.recipes.qwen38.mtp import PreparedMTPFeedback

    device = torch.device("cuda:0")
    torch.manual_seed(303)
    hidden, streams, eps = 2560, 4, 1e-6

    tok_norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.1
    state_norm_w = torch.randn((streams * hidden,), dtype=torch.bfloat16, device=device) * 0.1
    emb_fc_w = torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.02
    hid_fc_w = torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.02

    for tokens in (1, 6, 32):
        tok_emb = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1
        multi_state = torch.randn((tokens, streams, hidden), dtype=torch.bfloat16, device=device) * 0.1

        fb = PreparedMTPFeedback(
            tok_norm_w,
            state_norm_w,
            emb_fc_w,
            hid_fc_w,
            tokens=tokens,
            hidden_size=hidden,
            streams=streams,
            eps=eps,
            device=device,
        )
        out = fb(tok_emb, multi_state)
        ref = ref_feedback(
            tok_emb,
            multi_state,
            tok_norm_w,
            state_norm_w,
            emb_fc_w,
            hid_fc_w,
            eps=eps,
        )
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        if tokens == 6:
            tok_static = tok_emb.clone()
            st_static = multi_state.clone()
            out_static = torch.empty_like(out)
            fb(tok_static, st_static, out=out_static)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fb(tok_static, st_static, out=out_static)
            tok2 = torch.randn_like(tok_emb) * 0.1
            st2 = torch.randn_like(multi_state) * 0.1
            eager2 = fb(tok2, st2).clone()
            tok_static.copy_(tok2)
            st_static.copy_(st2)
            graph.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_static, eager2, atol=0.0, rtol=0.0)


def test_sm8x_prepared_ple_conv_and_layer_graph():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.recipes.qwen38.ple import (
        PLEMetadata,
        PLEScratch,
        PreparedPLE,
        allocate_convolution_state,
    )
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(404)
    hidden = 256
    residual_width = 4 * hidden

    mod = SimpleNamespace(
        hidden_size=hidden,
        conv1d=SimpleNamespace(
            weight=torch.randn((residual_width, 1, 4), dtype=torch.bfloat16, device=device) * 0.05
        ),
        norm_key=SimpleNamespace(weight=torch.zeros((residual_width,), dtype=torch.bfloat16, device=device), eps=1e-6),
        norm_query=SimpleNamespace(weight=torch.zeros((residual_width,), dtype=torch.bfloat16, device=device), eps=1e-6),
        norm_conv=SimpleNamespace(weight=torch.zeros((residual_width,), dtype=torch.bfloat16, device=device), eps=1e-6),
    )
    projections = {
        "key_proj": torch.randn((residual_width, hidden), dtype=torch.bfloat16, device=device) * 0.05,
        "value_proj": torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.05,
    }

    for tokens, mode in ((1, "decode"), (6, "decode"), (16, "prefill")):
        with RecordedPreparationSession(
            device=device,
            checkpoint="test",
            workload_schema="test",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            residual = torch.randn((tokens, residual_width), dtype=torch.bfloat16, device=device) * 0.1
            emb = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1
            scratch = PLEScratch.allocate(tokens, device, hidden_size=hidden)
            spec_toks = 5 if (mode == "decode" and tokens > 1) else 0
            conv_state = allocate_convolution_state(
                4, device, speculative_tokens=spec_toks, hidden_size=hidden
            )
            meta = PLEMetadata.allocate(tokens, sequences=2, device=device)
            ple = PreparedPLE(
                mod,
                projections,
                residual,
                scratch,
                conv_state,
                meta,
                table=None,
                mode=mode,
                session=session,
                name=f"test_ple_{mode}_{tokens}",
            )
            session.tune()

            meta.query_start_loc.zero_()
            meta.query_start_loc[1] = tokens
            meta.query_start_loc[2] = tokens
            meta.convolution_slots[0] = 0
            meta.fresh[0] = True
            meta.accepted_tokens[0] = tokens
            meta.num_seqs[0] = 1
            meta.num_tokens[0] = tokens

            out = ple.add_to_residual(residual, embedding=emb)
            assert tuple(out.shape) == (tokens, residual_width)
            assert torch.isfinite(out).all()
            assert (out - residual).abs().max().item() > 0.0

            # Verify exact signed-sqrt gate + gated + convolved math
            import math
            key_ref = (emb @ projections["key_proj"].t()).view(tokens, 4, hidden).float()
            val_ref = (emb @ projections["value_proj"].t()).float()
            q_ref = residual.view(tokens, 4, hidden).float()
            k_norm = (key_ref * torch.rsqrt(key_ref.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            q_norm = (q_ref * torch.rsqrt(q_ref.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            g_ref = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
            g_ref = g_ref.abs().clamp_min(1e-6).sqrt() * g_ref.sign()
            gated_ref = (torch.sigmoid(g_ref) * val_ref.to(torch.bfloat16).unsqueeze(1)).flatten(1)
            torch.testing.assert_close(ple.scratch.gated, gated_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(out, residual + ple.scratch.gated + ple.scratch.convolved, atol=2e-2, rtol=2e-2)

            if mode == "decode" and tokens == 6:
                res_static = residual.clone()
                emb_static = emb.clone()
                out_static = torch.empty_like(out)
                meta.fresh[0] = False
                ple.add_to_residual(res_static, embedding=emb_static, output=out_static)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    ple.add_to_residual(res_static, embedding=emb_static, output=out_static)
                # Replay with identical state snapshot to verify exact match
                state_snap = conv_state.clone()
                res2 = torch.randn_like(residual) * 0.1
                emb2 = torch.randn_like(emb) * 0.1
                eager2 = ple.add_to_residual(res2, embedding=emb2).clone()
                conv_state.copy_(state_snap)
                res_static.copy_(res2)
                emb_static.copy_(emb2)
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_static, eager2, atol=0.0, rtol=0.0)


def test_sm8x_ple_exl3_hash_and_dequant_parity_and_graph():
    torch = _require_sm8x_cuda()
    from b12x.sequence.ple_hash import reference as ple_hash_ref
    from ignition.components.readiness import ReadinessTimings

    from hyperflare_ampere_ada_recipes.components.ple_exl3_sm8x import (
        PreparedPLELookupEXL3,
        dequantize_exl3_ngram_4bit_reference,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.ple import PLEMetadata

    device = torch.device("cuda:0")
    torch.manual_seed(505)
    tokens, seqs, head_count, head_dim = 6, 2, 16, 160
    words = 1 + head_dim // 4
    eos = 248044

    multipliers = torch.tensor([1000003, 1000033, 1000037], dtype=torch.int64, device=device)
    primes = torch.tensor([100003 + 2 * i for i in range(head_count)], dtype=torch.int64, device=device)
    offsets = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.int64, device=device), primes[:-1])), dim=0)
    head_bias = torch.randn((head_count, head_dim), dtype=torch.float16, device=device) * 0.1

    packed_i16 = torch.randint(-32768, 32767, (tokens * head_count, words), dtype=torch.int16, device=device)
    # Set sane finite FP16 scales in word 0
    scales_f16 = (torch.rand((tokens * head_count,), dtype=torch.float16, device=device) * 0.5 + 0.05)
    packed_i16[:, 0] = scales_f16.view(torch.int16)

    weights_u8 = packed_i16.view(torch.uint8).contiguous()
    hashes = torch.full((tokens, head_count), -1, dtype=torch.int64, device=device)
    mailbox = SimpleNamespace(device_view=torch.zeros((tokens * head_count + 1,), dtype=torch.int64, device=device))
    ready = torch.cuda.Event(external=True)
    ready.record(torch.cuda.current_stream(device))
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    table = SimpleNamespace(
        head_count=head_count,
        head_dim=head_dim,
        max_order=3,
        heads_per_order=8,
        eos_token_id=eos,
        multipliers=multipliers,
        prime_sizes=primes,
        table_offsets=offsets,
        scale=head_bias,
        weights=weights_u8,
        hashes=hashes,
        mailbox=mailbox,
        sequence=torch.ones((1,), dtype=torch.int64, device=device),
        ready=ready,
        timings=ReadinessTimings.allocate(frame, 1),
    )

    meta = PLEMetadata.allocate(tokens, seqs, device, eos_token_id=eos)
    meta.token_ids.copy_(torch.tensor([10, 20, 30, 40, eos, 50], dtype=torch.int64, device=device))
    meta.query_start_loc.copy_(torch.tensor([0, 3, 5], dtype=torch.int32, device=device))
    meta.committed_history.copy_(torch.tensor([[1, 2], [3, eos]], dtype=torch.int64, device=device))
    meta.num_seqs.fill_(2)
    meta.num_tokens.fill_(5)

    out = torch.empty((tokens, head_count * head_dim), dtype=torch.bfloat16, device=device)
    lookup = PreparedPLELookupEXL3(table, meta, out)
    got_ids = lookup.compute_hashes(meta)

    ref_ids = ple_hash_ref.ple_hash_packed_reference(
        meta.token_ids[:5],
        meta.query_start_loc,
        meta.committed_history,
        eos_token_id=eos,
        multipliers=multipliers,
        prime_sizes=primes,
        table_offsets=offsets,
        heads_per_order=8,
    )
    torch.testing.assert_close(got_ids[:5], ref_ids, atol=0, rtol=0)
    assert (got_ids[5] == -1).all()

    got_emb = lookup.dequantize(meta, output=out)
    ref_emb = dequantize_exl3_ngram_4bit_reference(
        packed_i16.view(tokens, head_count, words),
        head_bias.unsqueeze(0),
        head_dim=head_dim,
    ).reshape(tokens, head_count * head_dim)
    torch.testing.assert_close(got_emb[:5], ref_emb[:5], atol=0.0, rtol=0.0)
    assert (got_emb[5] == 0).all()

    # CUDA graph replay check
    out_static = torch.empty_like(out)
    lookup.compute_hashes(meta)
    lookup.dequantize(meta, output=out_static)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lookup.compute_hashes(meta)
        lookup.dequantize(meta, output=out_static)
    out_static.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_static, got_emb, atol=0.0, rtol=0.0)


def test_sm8x_prepared_embedding_bf16_and_exl3():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.embedding import PreparedEmbedding
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3EmbeddingWeight

    device = torch.device("cuda:0")
    torch.manual_seed(606)
    vocab, hidden, rows = 1024, 512, 8
    weight = torch.randn((vocab, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.tensor([5, 100, 999, 0, 42, -1, 7, 8], dtype=torch.int64, device=device)
    num_rows = torch.tensor([6], dtype=torch.int32, device=device)
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    emb = PreparedEmbedding(weight, ids, out, session=None, name="test_emb", num_rows=num_rows)
    got = emb()
    torch.testing.assert_close(got[:5], weight[ids[:5]], atol=0.0, rtol=0.0)
    assert (got[5:] == 0).all()

    out_g = torch.empty_like(out)
    emb(output=out_g)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        emb(output=out_g)
    out_g.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_g, got, atol=0.0, rtol=0.0)

    # EXL3 4-bit embedding weight + output= forwarding
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state

    words_per_row = hidden // 4
    exl3_trellis = torch.randint(-32768, 32767, (vocab, words_per_row), dtype=torch.int16, device=device)
    exl3_signs = torch.where(torch.rand((hidden // 256, 256), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    exl3_w = EXL3EmbeddingWeight(trellis=exl3_trellis, signs=exl3_signs, vocab_size=vocab, hidden_size=hidden)
    exl3_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    session = PreparationSession()
    try:
        exl3_emb = PreparedEmbedding(exl3_w, ids, exl3_out, session=session, name="test_emb_exl3")
        valid_ids = torch.tensor([5, 100, 999, 0, 42, 1, 7, 8], dtype=torch.int64, device=device)
        got_exl3 = exl3_emb(token_ids=valid_ids).clone()
        custom_out = torch.full_like(exl3_out, float("nan"))
        got_exl3_fwd = exl3_emb(token_ids=valid_ids, output=custom_out)
        torch.cuda.synchronize(device)
        assert got_exl3_fwd.data_ptr() == custom_out.data_ptr()
        assert torch.isfinite(custom_out).all() and custom_out.abs().max().item() > 0.0
        torch.testing.assert_close(custom_out, got_exl3, atol=0.0, rtol=0.0)
    finally:
        release_exl3_session_state(session)
        session.close()


def test_sm8x_mini_qwen38_decoder_prefill_decode_and_graph():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state
    from hyperflare_ampere_ada_recipes.components.linear import GroupedLinearWeights
    from hyperflare_ampere_ada_recipes.recipes.qwen38.attention import QSAState, RotaryTables
    from hyperflare_ampere_ada_recipes.recipes.qwen38.decoder import (
        DecoderLayerWeights,
        DecoderScratch,
        ModelWeights,
        PLEWeights,
        PreparedDecoder,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.decoder_state import (
        DecoderInputs,
        PreparedDecoderState,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.mtp import MTPScratch, PreparedMTP
    from hyperflare_ampere_ada_recipes.recipes.qwen38.mtp_weights import (
        HyperconnectionModule,
        MTPWeights,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_ampere_ada_recipes.recipes.qwen38.state import HybridStatePool
    from hyperflare_ampere_ada_recipes.recipes.qwen38.weights import (
        QwenMoeWeights,
        SharedExpertWeights,
    )
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(707)

    # 4-layer synthetic Qwen3.8 (3 GDN + 1 QSA + PLE at layer 1 + MTP-1), H=2048 (supported by b12x HC)
    from dataclasses import replace as dc_replace
    from hyperflare_ampere_ada_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY

    g = dc_replace(
        QWEN38_GEOMETRY,
        name="mini_qwen38",
        num_hidden_layers=4,
        hidden_size=2048,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_experts=16,
        num_experts_per_tok=4,
        vocab_size=256,
        hc_lowrank=64,
    )
    rms_eps = 1e-6
    h = g.hidden_size
    rw = g.residual_width

    def make_hc(has_inject: bool = True) -> HyperconnectionModule:
        from hyperflare_ampere_ada_recipes.components.hyperconnection import packed_down_projection

        mod = HyperconnectionModule(
            hc_norm=torch.zeros((rw,), dtype=torch.bfloat16, device=device),
            down=torch.randn((g.hc_lowrank, rw), dtype=torch.bfloat16, device=device) * 0.01,
            up=torch.randn((rw, g.hc_lowrank), dtype=torch.bfloat16, device=device) * 0.01,
            inject=torch.randn((4, rw), dtype=torch.bfloat16, device=device) * 0.01 if has_inject else None,
            eps=rms_eps,
        )
        packed_down_projection(mod)
        return mod

    def make_moe() -> QwenMoeWeights:
        return QwenMoeWeights(
            router=torch.randn((g.num_experts, h), dtype=torch.bfloat16, device=device) * 0.02,
            experts=_make_mixed_rate_experts(
                torch,
                hidden=h,
                inter=g.moe_intermediate_size,
                bucket_specs=((4, 1, 1, 1), (4, 1.5, 1.5, 1.5), (4, 2, 2, 2), (4, 2.5, 2.5, 2.5)),
                device=device,
            ),
            shared=SharedExpertWeights(
                gate_up=GroupedLinearWeights(
                    parts=(
                        _make_exl3_weight(torch, h, g.moe_intermediate_size, 5, device),
                        _make_exl3_weight(torch, h, g.moe_intermediate_size, 5, device),
                    ),
                    widths=(g.moe_intermediate_size, g.moe_intermediate_size),
                ),
                down=_make_exl3_weight(torch, g.moe_intermediate_size, h, 5, device),
                gate=torch.randn((1, h), dtype=torch.bfloat16, device=device) * 0.02,
            ),
        )

    layers = []
    for idx in range(g.num_hidden_layers):
        is_qsa = idx % 4 == 3
        if is_qsa:
            attn_w = {
                "q_proj": _make_exl3_weight(torch, h, g.num_attention_heads * 512, 5, device),
                "k_proj": _make_exl3_weight(torch, h, g.num_key_value_heads * 256, 5, device),
                "v_proj": _make_exl3_weight(torch, h, g.num_key_value_heads * 256, 5, device),
                "o_proj": _make_exl3_weight(torch, g.num_attention_heads * 256, h, 5, device),
                "indexer.index_qk_proj": torch.randn((640, h), dtype=torch.bfloat16, device=device) * 0.02,
                "q_norm": torch.zeros((256,), dtype=torch.bfloat16, device=device),
                "k_norm": torch.zeros((256,), dtype=torch.bfloat16, device=device),
                "indexer.q_layernorm": torch.ones((128,), dtype=torch.float32, device=device),
                "indexer.k_layernorm": torch.ones((128,), dtype=torch.float32, device=device),
            }
            gdn_mod = None
        else:
            conv_dim = g.gdn_conv_dim
            v_dim = g.gdn_v_dim
            w_qkv = _make_exl3_weight(torch, h, conv_dim, 5, device)
            w_z = _make_exl3_weight(torch, h, v_dim, 5, device)
            attn_w = {
                "in_proj_qkvz": GroupedLinearWeights(parts=(w_qkv, w_z), widths=(conv_dim, v_dim)),
                "in_proj_ba": torch.randn((2 * g.linear_num_value_heads, h), dtype=torch.bfloat16, device=device) * 0.02,
                "out_proj": _make_exl3_weight(torch, v_dim, h, 5, device),
            }
            gdn_mod = SimpleNamespace(
                num_k_heads=g.linear_num_key_heads,
                num_v_heads=g.linear_num_value_heads,
                head_k_dim=128,
                head_v_dim=128,
                conv_dim=conv_dim,
                conv1d=SimpleNamespace(weight=torch.randn((conv_dim, 1, 4), dtype=torch.bfloat16, device=device) * 0.05),
                A_log=torch.randn((g.linear_num_value_heads,), dtype=torch.float32, device=device) * 0.1,
                dt_bias=torch.randn((g.linear_num_value_heads,), dtype=torch.bfloat16, device=device) * 0.1,
                norm=SimpleNamespace(
                    weight=torch.ones((128,), dtype=torch.bfloat16, device=device),
                    variance_epsilon=rms_eps,
                    activation="silu",
                ),
            )
        layers.append(
            DecoderLayerWeights(
                layer_index=idx,
                is_qsa=is_qsa,
                attn_hc=make_hc(True),
                mlp_hc=make_hc(True),
                attention=attn_w,
                gdn_module=gdn_mod,
                moe=make_moe(),
            )
        )

    ple_w = PLEWeights(
        module=SimpleNamespace(
            hidden_size=h,
            conv1d=SimpleNamespace(weight=torch.randn((rw, 1, 4), dtype=torch.bfloat16, device=device) * 0.02),
            norm_key=SimpleNamespace(weight=torch.zeros((rw,), dtype=torch.bfloat16, device=device), eps=rms_eps),
            norm_query=SimpleNamespace(weight=torch.zeros((rw,), dtype=torch.bfloat16, device=device), eps=rms_eps),
            norm_conv=SimpleNamespace(weight=torch.zeros((rw,), dtype=torch.bfloat16, device=device), eps=rms_eps),
        ),
        projections={
            "key_proj": torch.randn((rw, h), dtype=torch.bfloat16, device=device) * 0.02,
            "value_proj": torch.randn((h, h), dtype=torch.bfloat16, device=device) * 0.02,
        },
    )
    embed_w = torch.randn((g.vocab_size, h), dtype=torch.bfloat16, device=device) * 0.05
    lm_head_w = torch.randn((g.vocab_size, h), dtype=torch.bfloat16, device=device) * 0.02
    model_w = ModelWeights(
        geometry=g,
        embed_tokens=embed_w,
        lm_head=lm_head_w,
        final_hc=make_hc(False),
        layers=tuple(layers),
        ple=ple_w,
    )
    mtp_w = MTPWeights(
        pre_fc_norm_embedding=torch.zeros((h,), dtype=torch.bfloat16, device=device),
        pre_fc_norm_hidden=torch.zeros((rw,), dtype=torch.bfloat16, device=device),
        fc_embedding=torch.randn((h, h), dtype=torch.bfloat16, device=device) * 0.02,
        fc_hidden=torch.randn((h, h), dtype=torch.bfloat16, device=device) * 0.02,
        attn_hc=make_hc(True),
        mlp_hc=make_hc(True),
        final_hc=make_hc(False),
        attn_q_proj=_make_exl3_weight(torch, h, g.num_attention_heads * 512, 5, device),
        attn_k_proj=_make_exl3_weight(torch, h, g.num_key_value_heads * 256, 5, device),
        attn_v_proj=_make_exl3_weight(torch, h, g.num_key_value_heads * 256, 5, device),
        attn_o_proj=_make_exl3_weight(torch, g.num_attention_heads * 256, h, 5, device),
        attn_q_norm=torch.zeros((256,), dtype=torch.bfloat16, device=device),
        attn_k_norm=torch.zeros((256,), dtype=torch.bfloat16, device=device),
        indexer_qk_proj=torch.randn((640, h), dtype=torch.bfloat16, device=device) * 0.02,
        indexer_q_norm=torch.ones((128,), dtype=torch.float32, device=device),
        indexer_k_norm=torch.ones((128,), dtype=torch.float32, device=device),
        moe=make_moe(),
        embedding=embed_w,
        lm_head=lm_head_w,
        rms_norm_eps=rms_eps,
    )

    with RecordedPreparationSession(
        device=device,
        checkpoint="test_mini_qwen38",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        try:
            pool = HybridStatePool.allocate(6, device, speculative_tokens=5, geometry=g, kv_dtype=torch.bfloat16)
            requests = DeviceRequestState.allocate(
                device,
                vocab_size=g.vocab_size,
                consumed_tokens=pool.consumed_tokens[1:5, 0],
                ple_history=pool.ple_history[1:5],
                capacity=4,
            )
            inputs = DecoderInputs.allocate(device, context=256, tokens=16, capacity=4, vision=False)
            rotary = RotaryTables.allocate(None, capacity=256, device=device)
            cache = {
                3: QSAState.allocate(pages=8, slots=5, device=device, page_size=64, draft_tokens=5, kv_heads=2),
                4: QSAState.allocate(pages=8, slots=5, device=device, page_size=64, draft_tokens=5, kv_heads=2),
            }
            scratch = DecoderScratch.allocate(16, 4, device, geometry=g)

            p_state = PreparedDecoderState(inputs, requests, pool, tokens=16, rows=1, mode="prefill")
            p_dec = PreparedDecoder(
                model_w, scratch.rows(16, 1), p_state, cache, rotary, None, None,
                session=session, name="mini_prefill16", sample=True,
            )
            d_state = PreparedDecoderState(inputs, requests, pool, tokens=2, rows=2, mode="decode")
            d_dec = PreparedDecoder(
                model_w, scratch.rows(2, 2), d_state, cache, rotary, None, None,
                session=session, name="mini_decode2", sample=True,
            )
            mtp_scratch = MTPScratch.allocate(2, 1, device, hyperconnection_lowrank=g.hc_lowrank, geometry=g)
            mtp_qsa_meta = d_state.qsa
            mtp_out_idx = torch.zeros((1,), dtype=torch.int64, device=device)
            mtp_mod = PreparedMTP(
                mtp_w,
                mtp_scratch.rows(2, 1),
                torch.zeros((2,), dtype=torch.int64, device=device),
                torch.zeros((2, rw), dtype=torch.bfloat16, device=device),
                cache[4],
                mtp_qsa_meta,
                rotary,
                None,
                output_indices=mtp_out_idx,
                session=session,
                name="mini_mtp",
            )
            session.tune()

            # 1) Prefill 16 tokens on slot 0
            p_state.gdn.query_start_loc.copy_(torch.tensor([0, 16], dtype=torch.int32, device=device))
            p_state.gdn.convolution_slots.fill_(1)
            p_state.gdn.fresh.fill_(True)
            p_state.gdn.initial_state_indices.fill_(0)
            p_state.gdn.final_state_indices.fill_(1)
            p_state.gdn.num_seqs.fill_(1)
            p_state.gdn.num_tokens.fill_(16)
            p_state.ple.token_ids.copy_(torch.arange(16, dtype=torch.int64, device=device))
            p_state.qsa.main_block_table[0, 0] = 0
            p_state.qsa.raw_state_slot_ids[0] = 1
            p_state.qsa.request_ids.fill_(0)
            p_state.qsa.query_positions.copy_(torch.arange(16, dtype=torch.int64, device=device))
            p_state.qsa.rope_positions.copy_(torch.arange(16, dtype=torch.int64, device=device)[:, None].expand(16, 3))
            p_state.qsa.slot_mapping.copy_(torch.arange(16, dtype=torch.int64, device=device))
            p_state.qsa.sequence_lengths.fill_(16)
            p_state.qsa.is_prefilling.fill_(True)

            ple_emb16 = torch.randn((16, h), dtype=torch.bfloat16, device=device) * 0.05
            res16, hid16 = p_dec.forward_body(ple_embedding=ple_emb16)
            assert hid16 is not None and torch.isfinite(res16).all() and torch.isfinite(hid16).all()

            # 2) Decode 2 tokens + CUDA graph capture/replay
            d_state.gdn.query_start_loc.copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device=device))
            d_state.gdn.convolution_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
            d_state.gdn.fresh.zero_()
            d_state.gdn.state_indices[:, 0] = torch.tensor([1, 2], dtype=torch.int64, device=device)
            d_state.gdn.num_seqs.fill_(2)
            d_state.gdn.num_tokens.fill_(2)
            d_state.ple.token_ids.copy_(torch.tensor([20, 21], dtype=torch.int64, device=device))
            d_state.qsa.main_block_table[0, 0] = 0
            d_state.qsa.main_block_table[1, 0] = 1
            d_state.qsa.raw_state_slot_ids.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
            d_state.qsa.request_ids.copy_(torch.tensor([0, 1], dtype=torch.int64, device=device))
            d_state.qsa.query_positions.copy_(torch.tensor([16, 0], dtype=torch.int64, device=device))
            d_state.qsa.rope_positions[0].fill_(16)
            d_state.qsa.rope_positions[1].fill_(0)
            d_state.qsa.slot_mapping.copy_(torch.tensor([16, 64], dtype=torch.int64, device=device))
            d_state.qsa.sequence_lengths.copy_(torch.tensor([17, 1], dtype=torch.int32, device=device))
            d_state.qsa.is_prefilling.zero_()

            ple_emb2 = torch.randn((2, h), dtype=torch.bfloat16, device=device) * 0.05
            res2, hid2 = d_dec.forward_body(ple_embedding=ple_emb2)
            assert hid2 is not None and torch.isfinite(hid2).all()

            # 3) MTP draft step
            mtp_out = mtp_mod(
                torch.tensor([20, 21], dtype=torch.int64, device=device),
                res2.clone(),
                d_state.qsa,
                mtp_out_idx,
            )
            assert mtp_out is not None and torch.isfinite(mtp_out.logits).all()

            # 4) CUDA graph capture + replay for decode from identical state snapshot
            snap_backing = pool.backing.clone()
            snap_qsa = {
                k: (
                    v.main_k_cache.clone(),
                    v.main_v_cache.clone(),
                    v.compressed_k_cache.clone(),
                    v.raw_k_ring.clone(),
                    v.raw_logical_positions.clone(),
                    v.raw_rope_positions.clone(),
                    v.raw_interval_start_positions.clone(),
                )
                for k, v in cache.items()
            }

            def _restore_snap() -> None:
                pool.backing.copy_(snap_backing)
                for k, v in cache.items():
                    mk, mv, ck, rk, rl, rr, ra = snap_qsa[k]
                    v.main_k_cache.copy_(mk)
                    v.main_v_cache.copy_(mv)
                    v.compressed_k_cache.copy_(ck)
                    v.raw_k_ring.copy_(rk)
                    v.raw_logical_positions.copy_(rl)
                    v.raw_rope_positions.copy_(rr)
                    v.raw_interval_start_positions.copy_(ra)

            _, hid_eager = d_dec.forward_body(ple_embedding=ple_emb2)
            assert hid_eager is not None
            hid_eager = hid_eager.clone()
            _restore_snap()
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                d_dec.forward_body(ple_embedding=ple_emb2)
            _restore_snap()
            d_dec.scratch.hidden.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(d_dec.scratch.hidden, hid_eager)
        finally:
            release_exl3_session_state(session)


def test_sm8x_gdn_sigmoid_output_gate_parity():
    """Verify PreparedGDN supports Qwen3.8 sigmoid output_gate_type in prefill and fused-verify decode."""
    torch = _require_sm8x_cuda()
    import torch.nn.functional as F
    from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state
    from hyperflare_ampere_ada_recipes.components.gated_delta import (
        GDNScratch,
        GDNState,
        PreparedGDN,
    )
    from hyperflare_ampere_ada_recipes.components.gdn_recovery import GDNLayerRecords
    from hyperflare_ampere_ada_recipes.components.recurrent import DeltaMetadata
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(808)
    hidden_size = 512
    k_heads, v_heads = 2, 4
    conv_dim = (2 * k_heads + v_heads) * 128
    v_dim = v_heads * 128
    ba_dim = 2 * v_heads
    eps = 1e-6

    conv_w = torch.randn((conv_dim, 1, 4), dtype=torch.bfloat16, device=device) * 0.1
    a_log = torch.randn((v_heads,), dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn((v_heads,), dtype=torch.bfloat16, device=device) * 0.1
    norm_w = (torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
    w_qkv = torch.randn((conv_dim, hidden_size), dtype=torch.bfloat16, device=device) * 0.04
    w_z = torch.randn((v_dim, hidden_size), dtype=torch.bfloat16, device=device) * 0.04
    w_ba = torch.randn((ba_dim, hidden_size), dtype=torch.bfloat16, device=device) * 0.04
    w_out = torch.randn((hidden_size, v_dim), dtype=torch.bfloat16, device=device) * 0.04

    def _make_mod(activation: str):
        return SimpleNamespace(
            num_k_heads=k_heads,
            num_v_heads=v_heads,
            head_k_dim=128,
            head_v_dim=128,
            conv_dim=conv_dim,
            conv1d=SimpleNamespace(weight=conv_w),
            A_log=a_log,
            dt_bias=dt_bias,
            norm=SimpleNamespace(weight=norm_w, variance_epsilon=eps, activation=activation),
        )

    def _ref_gdn_sigmoid(x_in: torch.Tensor) -> torch.Tensor:
        t = x_in.shape[0]
        qkv = F.linear(x_in, w_qkv).float()
        z = F.linear(x_in, w_z).view(t, v_heads, 128)
        ba = F.linear(x_in, w_ba).float()
        b_in, a_in = ba[:, :v_heads], ba[:, v_heads:]
        padded = F.pad(qkv.t().unsqueeze(0), (3, 0))
        conv = F.silu(F.conv1d(padded, conv_w.float(), groups=conv_dim))[0].t()
        k_dim = k_heads * 128
        q = conv[:, :k_dim].view(t, k_heads, 128)
        k = conv[:, k_dim : 2 * k_dim].view(t, k_heads, 128)
        v = conv[:, 2 * k_dim :].view(t, v_heads, 128)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (128 ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        rep = v_heads // k_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
        g_decay = torch.exp(-torch.exp(a_log)[None, :] * F.softplus(a_in + dt_bias.float()[None, :]))
        beta = torch.sigmoid(b_in).to(torch.bfloat16).float()
        s = torch.zeros((v_heads, 128, 128), dtype=torch.float32, device=device)
        outs = []
        for step in range(t):
            s = s * g_decay[step][:, None, None]
            sk = torch.einsum("hvk,hk->hv", s, k[step])
            delta = (v[step] - sk) * beta[step][:, None]
            s = s + delta[:, :, None] * k[step][:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", s, q[step]))
        rec = torch.stack(outs, dim=0).to(torch.bfloat16).float()
        inv_rms = torch.rsqrt(rec.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (rec * inv_rms).to(torch.bfloat16).float() * norm_w.float()[None, None, :]
        gated = (normed * torch.sigmoid(z.float())).to(torch.bfloat16).reshape(t, v_dim)
        return F.linear(gated, w_out)

    projections = {
        "in_proj_qkv": w_qkv,
        "in_proj_z": w_z,
        "in_proj_ba": w_ba,
        "out_proj": w_out,
    }

    # 1) Prefill mode (T=12) + verify sigmoid != silu
    x_pf = torch.randn((12, hidden_size), dtype=torch.bfloat16, device=device) * 0.1
    ref_pf = _ref_gdn_sigmoid(x_pf)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test_gdn_sigmoid_pf",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        try:
            st_sig = GDNState.allocate(4, device, key_heads=k_heads, value_heads=v_heads)
            st_silu = GDNState.allocate(4, device, key_heads=k_heads, value_heads=v_heads)
            meta = DeltaMetadata.allocate(1, device)
            meta.query_start_loc.copy_(torch.tensor([0, 12], dtype=torch.int32, device=device))
            meta.convolution_slots.fill_(1)
            meta.fresh.fill_(True)
            meta.accepted_tokens.fill_(1)
            meta.initial_state_indices.fill_(0)
            meta.final_state_indices.fill_(1)
            meta.num_seqs.fill_(1)
            meta.num_tokens.fill_(12)

            sc_sig = GDNScratch.allocate(12, device, hidden_size=hidden_size, key_heads=k_heads, value_heads=v_heads)
            sc_silu = GDNScratch.allocate(12, device, hidden_size=hidden_size, key_heads=k_heads, value_heads=v_heads)
            gdn_sig = PreparedGDN(
                _make_mod("sigmoid"), projections, x_pf, sc_sig, st_sig, meta,
                mode="prefill", session=session, name="gdn_sig_pf",
            )
            gdn_silu = PreparedGDN(
                _make_mod("silu"), projections, x_pf, sc_silu, st_silu, meta,
                mode="prefill", session=session, name="gdn_silu_pf",
            )
            session.tune()
            st_sig.convolution.zero_()
            st_sig.recurrent.zero_()
            st_silu.convolution.zero_()
            st_silu.recurrent.zero_()
            y_sig = gdn_sig(x_pf).clone()
            y_silu = gdn_silu(x_pf).clone()
            torch.cuda.synchronize(device)
            assert torch.isfinite(y_sig).all()
            torch.testing.assert_close(y_sig, ref_pf, atol=3e-2, rtol=3e-2)
            assert (y_sig - y_silu).abs().max().item() > 1e-2
        finally:
            release_exl3_session_state(session)

    # 2) Decode fused-verify mode (T=6, speculative records)
    x_dec = torch.randn((6, hidden_size), dtype=torch.bfloat16, device=device) * 0.1
    ref_dec = _ref_gdn_sigmoid(x_dec)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test_gdn_sigmoid_dec",
        workload_schema="test",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        try:
            st_dec = GDNState.allocate(
                4, device, speculative_tokens=7, key_heads=k_heads, value_heads=v_heads
            )
            recs = GDNLayerRecords.allocate(
                {0: st_dec}, rows=1, device=device, key_heads=k_heads, value_heads=v_heads
            )
            meta = DeltaMetadata.allocate(1, device, verification_columns=8)
            meta.query_start_loc.copy_(torch.tensor([0, 6], dtype=torch.int32, device=device))
            meta.convolution_slots.fill_(1)
            meta.fresh.fill_(True)
            meta.accepted_tokens.fill_(1)
            meta.state_indices.zero_()
            meta.state_indices[0, 0] = 1
            meta.num_seqs.fill_(1)
            meta.num_tokens.fill_(6)

            sc_dec = GDNScratch.allocate(6, device, hidden_size=hidden_size, key_heads=k_heads, value_heads=v_heads)
            gdn_dec = PreparedGDN(
                _make_mod("sigmoid"), projections, x_dec, sc_dec, st_dec, meta,
                mode="decode", session=session, name="gdn_sig_dec", records=recs[0],
            )
            session.tune()
            st_dec.convolution.zero_()
            st_dec.recurrent.zero_()
            y_dec = gdn_dec(x_dec).clone()
            torch.cuda.synchronize(device)
            assert torch.isfinite(y_dec).all()
            torch.testing.assert_close(y_dec, ref_dec, atol=3e-2, rtol=3e-2)
        finally:
            release_exl3_session_state(session)


def test_sm8x_state_begin_resets_metadata_and_rope_clamps():
    """Verify begin() clears stale/OOB QSA metadata and RotaryTables.gather clamps OOB positions."""
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.recipes.qwen38.attention import RotaryTables
    from hyperflare_ampere_ada_recipes.recipes.qwen38.decoder_state import (
        DecoderInputs,
        PreparedDecoderState,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.geometry import QwenGeometry
    from hyperflare_ampere_ada_recipes.recipes.qwen38.sampling import DeviceRequestState
    from hyperflare_ampere_ada_recipes.recipes.qwen38.speculative_state import (
        PreparedVerificationState,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.state import HybridStatePool

    device = torch.device("cuda:0")
    g = QwenGeometry(
        name="mini_reset",
        architecture="Qwen4ExpForConditionalGeneration",
        model_type="qwen4_exp",
        text_model_type="qwen4_exp_text",
        vision_model_type="qwen4_exp_vision",
        hidden_size=256,
        vocab_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=64,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
        ple_embed_dim=256,
        ple_table_planes=1,
        ple_rows_per_plane=16,
        ple_base_table_size=16,
        ple_table_alignment=16,
        vision_out_hidden_size=256,
        valid_vocab_size=256,
    )
    pool = HybridStatePool.allocate(6, device, speculative_tokens=7, geometry=g, kv_dtype=torch.bfloat16)
    requests = DeviceRequestState.allocate(
        device,
        vocab_size=g.vocab_size,
        consumed_tokens=pool.consumed_tokens[1:3, 0],
        ple_history=pool.ple_history[1:3],
        capacity=2,
    )
    inputs = DecoderInputs.allocate(device, context=256, tokens=64, capacity=2, vision=False)
    rotary = RotaryTables.allocate(None, capacity=256, device=device)

    # Activate slot 0 with 16 tokens in a 64-token prefill state
    requests.status[0] = 1
    requests.generation[0] = 1
    requests.consumed_tokens[0] = 0
    requests.pending_token[0] = -1
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 1
    inputs.live_rows[0] = 1
    inputs.query_lengths[0] = 16
    inputs.request_state_rows[0, 0] = 1
    inputs.page_tables[0, 0] = 0

    p_state = PreparedDecoderState(inputs, requests, pool, tokens=64, rows=1, mode="prefill")
    # Pre-pollute all QSA metadata with out-of-bounds garbage
    p_state.qsa.request_ids.fill_(999)
    p_state.qsa.query_positions.fill_(999_999_999)
    p_state.qsa.rope_positions.fill_(999_999_999)
    p_state.qsa.slot_mapping.fill_(999_999_999)

    p_state.begin()
    torch.cuda.synchronize(device)
    assert (p_state.qsa.request_ids[:16] == 0).all()
    assert (p_state.qsa.request_ids[16:] == -1).all()
    assert (p_state.qsa.query_positions[16:] == -1).all()
    assert (p_state.qsa.rope_positions[16:] == -1).all()
    assert (p_state.qsa.slot_mapping[16:] == -1).all()
    cos, sin = rotary.gather(p_state.qsa.rope_positions)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()

    # Verify RotaryTables.gather directly clamps out-of-bounds positive and negative positions
    oob = torch.tensor([[-5, 0, 999_999_999], [255, 256, 10**9]], dtype=torch.int64, device=device)
    cos_oob, sin_oob = rotary.gather(oob)
    torch.cuda.synchronize(device)
    assert torch.isfinite(cos_oob).all() and torch.isfinite(sin_oob).all()

    # Verify PreparedVerificationState.begin() also resets trailing rows
    requests.consumed_tokens[0] = 16
    requests.pending_token[0] = 7
    inputs.query_lengths[0] = 3
    inputs.query_lengths[1] = 0
    candidates = torch.zeros((2, 8), dtype=torch.int64, device=device)
    prev_acc = torch.ones((2,), dtype=torch.int32, device=device)
    v_state = PreparedVerificationState(
        inputs, requests, pool, candidates, prev_acc, width=6, rows=2,
        token_limits=inputs.query_lengths[:2], target_token_capacity=12,
    )
    v_state.token_ids.fill_(999)
    v_state.qsa.request_ids.fill_(999)
    v_state.qsa.query_positions.fill_(999_999_999)
    v_state.qsa.rope_positions.fill_(999_999_999)
    v_state.qsa.slot_mapping.fill_(999_999_999)

    v_state.begin()
    torch.cuda.synchronize(device)
    assert (v_state.token_ids[3:] == 248044).all()
    assert (v_state.qsa.request_ids[:3] == 0).all()
    assert (v_state.qsa.request_ids[3:] == -1).all()
    assert (v_state.qsa.rope_positions[3:] == -1).all()
    assert (v_state.qsa.slot_mapping[3:] == -1).all()
    cos_v, sin_v = rotary.gather(v_state.qsa.rope_positions)
    assert torch.isfinite(cos_v).all() and torch.isfinite(sin_v).all()


def test_sm8x_exl3_1bit_grouped_and_mixed_hoisted_prefill_parity_and_graph():
    """Verify 1-bit grouped-by-expert MoE GEMM & hoisted mixed-rate (1b + 1.5b) prefill parity + graph replay."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        EXL3SwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        PreparedEXL3SwiGLURoutedExperts,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_moe import (
        choose_moe_small_m_swiglu_schedule,
        compile_moe_small_m_swiglu_w13_bridge,
        compile_moe_small_m_w2_reduce,
        moe_small_m_swiglu_w13_partials_elements,
        run_moe_small_m_swiglu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(707)
    tokens, top_k, hidden, inter = 64, 4, 256, 128
    e0, e1 = 6, 4
    total_e = e0 + e1

    def _mk_signs(n, d):
        return (torch.randint(0, 2, (n, d), device=device, dtype=torch.int8) * 2 - 1).to(
            torch.float16
        )

    def _mk_bucket(n, bits):
        tile_i16 = int(round(16 * bits))
        return EXL3SwiGLURoutedExpertsWeight(
            gate_trellis=torch.randint(-32768, 32767, (n, hidden // 16, inter // 16, tile_i16), dtype=torch.int16, device=device),
            gate_suh=_mk_signs(n, hidden),
            gate_svh=_mk_signs(n, inter),
            up_trellis=torch.randint(-32768, 32767, (n, hidden // 16, inter // 16, tile_i16), dtype=torch.int16, device=device),
            up_suh=_mk_signs(n, hidden),
            up_svh=_mk_signs(n, inter),
            down_trellis=torch.randint(-32768, 32767, (n, inter // 16, hidden // 16, tile_i16), dtype=torch.int16, device=device),
            down_suh=_mk_signs(n, inter),
            down_svh=_mk_signs(n, hidden),
            gate_bits=bits,
            up_bits=bits,
            down_bits=bits,
            num_experts=n,
            hidden_size=hidden,
            intermediate_size=inter,
        )

    b0 = _mk_bucket(e0, 1)
    b1 = _mk_bucket(e1, 1.5)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.05
    ids = torch.randint(0, e0, (tokens, top_k), dtype=torch.int32, device=device)
    ids[-4:, :] = -1
    wts = torch.softmax(torch.randn((tokens, top_k), dtype=torch.float32, device=device), dim=-1)
    wts[-4:, :] = 0.0

    # 1) Uniform 1-bit bucket parity vs exl3_small_m_moe reference + CUDA graph replay
    session = PreparationSession()
    try:
        out_grouped = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        op = PreparedEXL3SwiGLURoutedExperts(
            x, b0, ids, wts, out_grouped, session=session, name="test_1bit_grouped"
        )
        assert not op._use_small_m
        assert op._gate_1bit is not None and op._up_1bit is not None and op._down_1bit is not None
        op(x, ids, wts, output=out_grouped)
        torch.cuda.synchronize(device)

        out_ref = torch.empty_like(out_grouped)
        sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        w13_wk, w13_sk, w2_wk, w2_sk = choose_moe_small_m_swiglu_schedule(
            tokens=tokens, hidden_size=hidden, intermediate_size=inter, top_k=top_k, sms=sms
        )
        w13_c = compile_moe_small_m_swiglu_w13_bridge(
            hidden, inter, top_k, 1, 1, "bfloat16", 0, warps_k=w13_wk, split_k=w13_sk
        )
        w2_c = compile_moe_small_m_w2_reduce(
            inter, hidden, top_k, 1, "bfloat16", 0, warps_k=w2_wk, split_k=w2_sk
        )
        w2_in = torch.empty((tokens * top_k, inter), dtype=torch.float16, device=device)
        partials = torch.empty(
            (
                max(
                    moe_small_m_swiglu_w13_partials_elements(
                        num_flat_rows=tokens * top_k, intermediate_size=inter, split_k=w13_sk
                    ),
                    tokens * top_k * w2_sk * hidden,
                ),
            ),
            dtype=torch.float32,
            device=device,
        )
        counters = torch.zeros((4096,), dtype=torch.uint32, device=device)
        w13_counters = torch.zeros((16384,), dtype=torch.uint32, device=device)
        run_moe_small_m_swiglu(
            hidden=x,
            w_gate_suh=b0.gate_suh,
            w_gate_trellis=b0.gate_trellis,
            w_gate_svh=b0.gate_svh,
            w_up_suh=b0.up_suh,
            w_up_trellis=b0.up_trellis,
            w_up_svh=b0.up_svh,
            w_down_suh=b0.down_suh,
            w_down_trellis=b0.down_trellis,
            w_down_svh=b0.down_svh,
            topk_ids=ids,
            topk_weights=wts,
            w2_in=w2_in,
            partials=partials,
            counters=counters,
            output=out_ref,
            w13_compiled=w13_c,
            w2_compiled=w2_c,
            w13_partials=partials,
            w13_counters=w13_counters,
        )
        torch.cuda.synchronize(device)
        cos = torch.nn.functional.cosine_similarity(
            out_grouped[:-4].float().flatten(), out_ref[:-4].float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, f"1-bit grouped cosine parity too low: {cos}"
        assert (out_grouped[-4:] == 0).all(), "padded -1 routes must produce exact zero"

        # CUDA graph capture + replay
        x_s, ids_s, wts_s = x.clone(), ids.clone(), wts.clone()
        out_s = torch.empty_like(out_grouped)
        op(x_s, ids_s, wts_s, output=out_s)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op(x_s, ids_s, wts_s, output=out_s)
        x2 = torch.randn_like(x) * 0.05
        eager2 = op(x2, ids, wts, output=torch.empty_like(out_s)).clone()
        x_s.copy_(x2)
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_s, eager2, atol=0.0, rtol=0.0)

        # 2) Mixed-rate (1-bit + 1.5-bit) hoisted Hadamard prefill path
        e2b = torch.tensor([0] * e0 + [1] * e1, dtype=torch.int32, device=device)
        e2s = torch.tensor(list(range(e0)) + list(range(e1)), dtype=torch.int32, device=device)
        e2p = torch.arange(total_e, dtype=torch.int32, device=device)
        mixed_w = EXL3MixedRateSwiGLURoutedExpertsWeight(
            buckets=(b0, b1),
            expert_to_bucket=e2b,
            expert_to_slot=e2s,
            num_experts=total_e,
            hidden_size=hidden,
            intermediate_size=inter,
            codebook="mul1",
            expert_to_packed=e2p,
            packed_gate_suh=torch.cat([b0.gate_suh, b1.gate_suh], dim=0).contiguous(),
            packed_gate_svh=torch.cat([b0.gate_svh, b1.gate_svh], dim=0).contiguous(),
            packed_up_suh=torch.cat([b0.up_suh, b1.up_suh], dim=0).contiguous(),
            packed_up_svh=torch.cat([b0.up_svh, b1.up_svh], dim=0).contiguous(),
            packed_down_suh=torch.cat([b0.down_suh, b1.down_suh], dim=0).contiguous(),
            packed_down_svh=torch.cat([b0.down_svh, b1.down_svh], dim=0).contiguous(),
        )
        ids_m = torch.randint(0, total_e, (tokens, top_k), dtype=torch.int32, device=device)
        ids_m[-4:, :] = -1
        out_m = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        mixed_op = PreparedEXL3MixedRateSwiGLURoutedExperts(
            x, mixed_w, ids_m, wts, out_m, session=session, name="test_mixed_1b_1p5b_hoisted"
        )
        assert mixed_op._hoist_hadamard, "1-bit + 1.5-bit prefill must enable hoisted Hadamard"
        mixed_op(x, ids_m, wts, output=out_m)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_m).all()
        assert out_m[:-4].abs().max().item() > 0.0
        assert (out_m[-4:] == 0).all()

        # Verify numerical parity against executing each bucket independently (bucket 0 + bucket 1).
        ids_b0 = torch.where((ids_m >= 0) & (ids_m < e0), ids_m, torch.full_like(ids_m, -1))
        ids_b1 = torch.where(ids_m >= e0, ids_m - e0, torch.full_like(ids_m, -1))
        out_b0 = torch.empty_like(out_m)
        out_b1 = torch.empty_like(out_m)
        op_b0 = PreparedEXL3SwiGLURoutedExperts(x, b0, ids_b0, wts, out_b0, session=session, name="ref_b0")
        op_b1 = PreparedEXL3SwiGLURoutedExperts(x, b1, ids_b1, wts, out_b1, session=session, name="ref_b1")
        op_b0(x, ids_b0, wts, output=out_b0)
        op_b1(x, ids_b1, wts, output=out_b1)
        torch.cuda.synchronize(device)
        ref_m = (out_b0.float() + out_b1.float()).to(torch.bfloat16)
        cos_m = torch.nn.functional.cosine_similarity(
            out_m[:-4].float().reshape(-1), ref_m[:-4].float().reshape(-1), dim=0
        ).item()
        rel_m = (out_m[:-4].float() - ref_m[:-4].float()).norm().item() / max(
            ref_m[:-4].float().norm().item(), 1e-6
        )
        assert cos_m > 0.999 and rel_m < 0.03, f"mixed hoisted parity: cos={cos_m}, rel={rel_m}"

        out_m_graph = torch.full_like(out_m, float("nan"))
        gm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gm):
            mixed_op(x, ids_m, wts, output=out_m_graph)
        out_m_graph.fill_(float("nan"))
        gm.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out_m, out_m_graph)
    finally:
        release_exl3_session_state(session)


def test_sm8x_fused_moe_router_parity_and_strided_masking():
    """Verify fused Triton MoE router parity on contiguous & strided [T, 528] logits with masking."""
    torch = _require_sm8x_cuda()
    from ignition.preparation.triton import launch_triton, prepare_triton

    from hyperflare_ampere_ada_recipes.recipes.qwen38.moe import _softmax_topk_renorm_bf16_kernel

    device = torch.device("cuda:0")
    torch.manual_seed(808)
    for tokens, stride_cols in ((1, 512), (6, 528), (12, 528), (64, 528)):
        full = torch.randn((tokens, stride_cols), dtype=torch.bfloat16, device=device)
        logits = full[:, :512]
        out_ids = torch.empty((tokens, 10), dtype=torch.int32, device=device)
        out_wts = torch.empty((tokens, 10), dtype=torch.float32, device=device)
        valid = torch.tensor([max(1, tokens - 2)], dtype=torch.int32, device=device)
        for has_valid in (False, True):
            opts = dict(
                NUM_EXPERTS=512,
                LOGITS_STRIDE=int(logits.stride(0)),
                BLOCK_E=512,
                TOP_K=10,
                BLOCK_K=16,
                HAS_VALID_COUNT=has_valid,
                num_warps=4,
            )
            c = prepare_triton(
                _softmax_topk_renorm_bf16_kernel,
                (logits, out_ids, out_wts, valid),
                (tokens, 1, 1),
                **opts,
            ).compiled
            launch_triton(
                _softmax_topk_renorm_bf16_kernel,
                c,
                (logits, out_ids, out_wts, valid),
                (tokens, 1, 1),
                **opts,
            )
            torch.cuda.synchronize(device)
            probs = torch.softmax(logits.float(), dim=-1)
            ref_w, ref_i = torch.topk(probs, 10, dim=-1, largest=True, sorted=True)
            ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            ref_i = ref_i.to(torch.int32)
            if has_valid:
                row_idx = torch.arange(tokens, device=device, dtype=torch.int32)
                vmask = (row_idx < valid.reshape(1)).unsqueeze(-1)
                ref_i = torch.where(vmask, ref_i, torch.full_like(ref_i, -1))
                ref_w = torch.where(vmask, ref_w, torch.zeros_like(ref_w))
            torch.testing.assert_close(out_wts, ref_w, atol=1e-5, rtol=1e-5)
            # Active rows: selected ids must achieve identical probabilities (allowing tie-break diff)
            active = int(valid.item()) if has_valid else tokens
            for r in range(active):
                torch.testing.assert_close(
                    probs[r, out_ids[r].long()], probs[r, ref_i[r].long()], atol=0.0, rtol=0.0
                )
            if has_valid and active < tokens:
                assert (out_ids[active:] == -1).all()
                assert (out_wts[active:] == 0).all()


def test_sm8x_fused_hc_gate_small_m_parity_and_graph():
    """Verify fused small-M PreparedHyperconnectionGate matches cuBLAS+Triton bit-for-bit + graph replay."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.hyperconnection import (
        PreparedHyperconnectionGate,
        _hc_gate_mean_bf16_kernel,
        release_hyperconnection_session_state,
    )
    from ignition.preparation.triton import launch_triton, prepare_triton

    device = torch.device("cuda:0")
    torch.manual_seed(909)
    rank, hidden, streams = 320, 2560, 4
    weight = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05
    session = PreparationSession()
    try:
        for rows in (1, 6, 12):
            src = torch.randn((rows, rank), dtype=torch.bfloat16, device=device)
            norm = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device)
            ws = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)
            out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

            gate = PreparedHyperconnectionGate(
                src, weight, norm, out, ws, session=session, name=f"test_hc_gate_m{rows}"
            )
            assert gate._use_fused_small_m
            gate(src, norm, out=out)

            # Reference cuBLAS + _hc_gate_mean_bf16_kernel
            ref_ws = torch.mm(src, weight.t())
            ref_out = torch.empty_like(out)
            ref_opts = dict(H=hidden, S=streams, BLOCK_H=256, num_warps=4)
            ref_grid = (rows, (hidden + 255) // 256, 1)
            ref_c = prepare_triton(
                _hc_gate_mean_bf16_kernel, (ref_ws, norm, ref_out), ref_grid, **ref_opts
            ).compiled
            launch_triton(
                _hc_gate_mean_bf16_kernel, ref_c, (ref_ws, norm, ref_out), ref_grid, **ref_opts
            )
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

            if rows == 6:
                src_s, norm_s, out_s = src.clone(), norm.clone(), torch.empty_like(out)
                gate(src_s, norm_s, out=out_s)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gate(src_s, norm_s, out=out_s)
                src2 = torch.randn_like(src)
                norm2 = torch.randn_like(norm)
                eager2 = gate(src2, norm2, out=torch.empty_like(out_s)).clone()
                src_s.copy_(src2)
                norm_s.copy_(norm2)
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_s, eager2, atol=0.0, rtol=0.0)
    finally:
        release_hyperconnection_session_state(session)
        session.close()


def test_sm8x_packed_router_shared_gate_moe_parity():
    """Verify PreparedQwenMoE packed 16-aligned router+shared_gate matches unpacked reference."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3SwiGLURoutedExpertsWeight,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.moe import PreparedQwenMoE
    from hyperflare_ampere_ada_recipes.recipes.qwen38.weights import (
        QwenMoeWeights,
        SharedExpertWeights,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(1010)
    tokens, hidden, inter, num_experts, top_k = 6, 256, 128, 32, 4
    padded_rows = ((num_experts + 1 + 15) // 16) * 16

    def _mk_signs(n, d):
        return (torch.randint(0, 2, (n, d), device=device, dtype=torch.int8) * 2 - 1).to(
            torch.float16
        )

    experts = EXL3SwiGLURoutedExpertsWeight(
        gate_trellis=torch.randint(-32768, 32767, (num_experts, hidden // 16, inter // 16, 16), dtype=torch.int16, device=device),
        gate_suh=_mk_signs(num_experts, hidden),
        gate_svh=_mk_signs(num_experts, inter),
        up_trellis=torch.randint(-32768, 32767, (num_experts, hidden // 16, inter // 16, 16), dtype=torch.int16, device=device),
        up_suh=_mk_signs(num_experts, hidden),
        up_svh=_mk_signs(num_experts, inter),
        down_trellis=torch.randint(-32768, 32767, (num_experts, inter // 16, hidden // 16, 16), dtype=torch.int16, device=device),
        down_suh=_mk_signs(num_experts, inter),
        down_svh=_mk_signs(num_experts, hidden),
        gate_bits=1,
        up_bits=1,
        down_bits=1,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
    )
    router_w = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device) * 0.05
    shared_gate_w = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.05
    packed = torch.zeros((padded_rows, hidden), dtype=torch.bfloat16, device=device)
    packed[:num_experts].copy_(router_w)
    packed[num_experts : num_experts + 1].copy_(shared_gate_w)

    shared_gate_up = torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.05
    shared_down = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.05

    w_unpacked = QwenMoeWeights(
        router=router_w,
        experts=experts,
        shared=SharedExpertWeights(gate_up=shared_gate_up, down=shared_down, gate=shared_gate_w),
    )
    w_packed = QwenMoeWeights(
        router=packed[:num_experts],
        experts=experts,
        shared=SharedExpertWeights(
            gate_up=shared_gate_up, down=shared_down, gate=packed[num_experts : num_experts + 1]
        ),
        packed_router_gate=packed,
    )

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.05
    valid = torch.tensor([4], dtype=torch.int32, device=device)
    session = PreparationSession()
    try:
        moe_u = PreparedQwenMoE(x, w_unpacked, session=session, name="moe_unpacked", top_k=top_k)
        moe_p = PreparedQwenMoE(x, w_packed, session=session, name="moe_packed", top_k=top_k)
        assert moe_u.shared.gate_proj is not None
        assert moe_p._use_packed_router_gate and moe_p.shared.gate_proj is None
        out_u = moe_u(x, num_valid_tokens=valid).clone()
        out_p = moe_p(x, num_valid_tokens=valid).clone()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_p, out_u, atol=2e-2, rtol=2e-2)
    finally:
        release_exl3_session_state(session)


def test_gdn_prefill_sm8x_qwen38_multiseq_multiwindow_and_cuda_graph():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence.gdn_prefill import reference as gdn_ref

    from hyperflare_ampere_ada_recipes.components import gdn_prefill_sm8x

    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    kh, vh, tokens = 16, 48, 512
    cu_list = [0, 0, 173, tokens]
    max_seqs = len(cu_list) - 1
    q = torch.randn((tokens, kh, 128), dtype=torch.bfloat16, device=device) * 0.25
    k = torch.randn((tokens, kh, 128), dtype=torch.bfloat16, device=device) * 0.25
    v = torch.randn((tokens, vh, 128), dtype=torch.bfloat16, device=device) * 0.25
    a = torch.randn((tokens, vh), dtype=torch.bfloat16, device=device) * 0.3
    b = torch.randn((tokens, vh), dtype=torch.bfloat16, device=device) * 0.3
    a_log = torch.empty((vh,), dtype=torch.float32, device=device).uniform_(-7.125, 5.062)
    dt_bias = torch.empty((vh,), dtype=torch.bfloat16, device=device).uniform_(-11.438, 2.531)

    state_init = torch.zeros((6, vh, 128, 128), dtype=torch.float32, device=device)
    state_init[1].normal_(0.0, 0.05)
    state_init[2].normal_(0.0, 0.05)
    cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=device)
    init_idx = torch.tensor([1, 0, 2], dtype=torch.int32, device=device)
    final_idx = torch.tensor([3, 4, 5], dtype=torch.int32, device=device)
    ckpt_idx = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    ckpt_off = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    num_seqs = torch.tensor([max_seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)

    state_ref = state_init.clone()
    out_ref = gdn_ref.prefill_gdn(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state_ref,
        cu_seqlens,
        init_idx,
        final_idx,
        ckpt_idx,
        ckpt_off,
        num_seqs,
        num_tokens,
        null_state_index=0,
        qk_l2norm=True,
    )

    # Verify default single-window config + CUDA graph capture/replay AND multi-window config.
    for tag, override in (
        ("default", None),
        (
            "multiwindow",
            gdn_prefill_sm8x.GdnPrefillConfig(
                backend="cutedsl", v_split=128, k_split=1, stages=2, window_tiles=8
            ),
        ),
    ):
        state_got = state_init.clone()
        out_got = torch.zeros((tokens, vh, 128), dtype=torch.bfloat16, device=device)
        caps = gdn_prefill_sm8x.Caps(
            device=device,
            max_tokens=tokens,
            max_seqs=max_seqs,
            max_state_slots=6,
            key_heads=kh,
            value_heads=vh,
            qk_l2norm=True,
            checkpoint_export=False,
            null_state_index=0,
        )
        args = dict(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state_got,
            cu_seqlens=cu_seqlens,
            initial_state_indices=init_idx,
            final_state_indices=final_idx,
            checkpoint_state_indices=ckpt_idx,
            checkpoint_offsets=ckpt_off,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out_got,
        )
        p = gdn_prefill_sm8x.plan(
            caps,
            invocation=gdn_prefill_sm8x.invocation_from_tensors(**args),
            override=override,
        )
        sess = PreparationSession(autotune=False)
        try:
            sess.prepare(
                (p.request(name=f"test_qwen38_{tag}", prepare_call=lambda _s: PreparedCall(run=lambda: None)),)
            )
            sp = p.scratch_specs()[0]
            scratch = torch.empty(sp.shape, dtype=sp.dtype, device=device)
            binding = gdn_prefill_sm8x.bind(p, scratch=scratch, **args)
            gdn_prefill_sm8x.run(binding)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out_got).all() and torch.isfinite(state_got).all()
            torch.testing.assert_close(out_got.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
            for s in (3, 4, 5):
                torch.testing.assert_close(state_got[s], state_ref[s], atol=5e-3, rtol=5e-3)

            if tag == "default":
                out_eager = out_got.clone()
                state_eager = state_got.clone()
                state_got.copy_(state_init)
                out_got.zero_()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gdn_prefill_sm8x.run(binding)
                state_got.copy_(state_init)
                out_got.zero_()
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.equal(out_got, out_eager)
                assert torch.equal(state_got, state_eager)
        finally:
            sess.close()


def test_sm8x_hyperconnection_gate_large_m_bf16_and_alignment_fallback():
    """Verify pure-BF16 large-M PreparedHyperconnectionGate parity, graph replay, and misaligned small-M fallback."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from ignition.preparation.triton import launch_triton, prepare_triton

    from hyperflare_ampere_ada_recipes.components.hyperconnection import (
        PreparedHyperconnectionGate,
        _hc_gate_mean_bf16_kernel,
        hyperconnection_disposable_tensors,
        release_hyperconnection_session_state,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(1404)
    rows, rank, hidden, streams = 256, 320, 2560, 4
    src = (torch.randn((rows, rank), dtype=torch.bfloat16, generator=gen) * 0.1).to(device)
    weight = (torch.randn((streams * hidden, rank), dtype=torch.bfloat16, generator=gen) * 0.05).to(device)
    norm = (torch.randn((rows, streams * hidden), dtype=torch.bfloat16, generator=gen) * 0.1).to(device)
    ws = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)
    out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    session = PreparationSession()
    try:
        gate = PreparedHyperconnectionGate(
            src, weight, norm, out, ws, session=session, name="test_hc_gate_large_m"
        )
        assert not hasattr(gate, "_use_fp16_large_m")
        assert hyperconnection_disposable_tensors(session) == ()
        gate(src, norm, out=out)

        ref_ws = torch.mm(src, weight.t())
        ref_out = torch.empty_like(out)
        ref_opts = dict(H=hidden, S=streams, BLOCK_H=256, num_warps=4)
        ref_grid = (rows, (hidden + 255) // 256, 1)
        ref_c = prepare_triton(
            _hc_gate_mean_bf16_kernel, (ref_ws, norm, ref_out), ref_grid, **ref_opts
        ).compiled
        launch_triton(
            _hc_gate_mean_bf16_kernel, ref_c, (ref_ws, norm, ref_out), ref_grid, **ref_opts
        )
        torch.cuda.synchronize(device)

        cos = torch.nn.functional.cosine_similarity(
            ref_out.float().reshape(-1), out.float().reshape(-1), dim=0
        ).item()
        rel_l2 = (ref_out.float() - out.float()).norm().item() / max(ref_out.float().norm().item(), 1e-6)
        assert cos > 0.99999 and rel_l2 < 1e-3, f"large-M hc gate: cos={cos}, rel_l2={rel_l2}"

        out_g = torch.full_like(out, float("nan"))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gate(src, norm, out=out_g)
        out_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out, out_g)

        # Small-M 16B-misaligned source falls back to pure BF16 at preparation time,
        # and fused small-M gate fails closed if given a misaligned runtime tensor.
        sm_rows = 4
        sm_src = src[:sm_rows].contiguous()
        sm_norm = norm[:sm_rows].contiguous()
        sm_ws = ws[:sm_rows].contiguous()
        sm_out = torch.empty((sm_rows, hidden), dtype=torch.bfloat16, device=device)
        sm_gate = PreparedHyperconnectionGate(
            sm_src, weight, sm_norm, sm_out, sm_ws, session=session, name="test_hc_gate_small_m"
        )
        # Construct an explicitly 2B-shifted (non-16B-aligned) contiguous view on a 1D flat buffer.
        flat_buf = torch.zeros((sm_rows * rank + 1,), dtype=torch.bfloat16, device=device)
        flat_buf[1:].copy_(sm_src.reshape(-1))
        unaligned_src = flat_buf[1:].view(sm_rows, rank)
        assert unaligned_src.data_ptr() % 16 != 0
        out_aligned = sm_gate(sm_src, sm_norm, out=sm_out.clone()).clone()
        if sm_gate._use_fused_small_m:
            with pytest.raises(ValueError, match="16B-aligned"):
                sm_gate(unaligned_src, sm_norm, out=sm_out.clone())
        unaligned_gate = PreparedHyperconnectionGate(
            unaligned_src, weight, sm_norm, sm_out, sm_ws, session=session, name="test_hc_gate_unaligned"
        )
        assert not unaligned_gate._use_fused_small_m
        out_unaligned = unaligned_gate(unaligned_src, sm_norm, out=sm_out.clone()).clone()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_unaligned, out_aligned, atol=2e-2, rtol=2e-2)
    finally:
        release_hyperconnection_session_state(session)
        assert hyperconnection_disposable_tensors(session) == ()


def test_sm8x_ple_padded_tail_and_decoder_previous_accepted_reset():
    """Verify PLE padded tail bounds (num_seqs < max_seqs) and PreparedDecoderState previous_accepted load/reset."""
    torch = _require_sm8x_cuda()
    from ignition.components.readiness import ReadinessTimings

    from hyperflare_ampere_ada_recipes.components.ple_exl3_sm8x import PreparedPLELookupEXL3
    from hyperflare_ampere_ada_recipes.recipes.qwen38.decoder_state import (
        DecoderInputs,
        PreparedDecoderState,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.ple import PLEMetadata
    from hyperflare_ampere_ada_recipes.recipes.qwen38.sampling import (
        DeviceRequestState,
        RequestAdmission,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.state import HybridStatePool

    device = torch.device("cuda:0")
    torch.manual_seed(1409)
    tokens, max_seqs, head_count, head_dim = 8, 4, 16, 160
    words = 1 + head_dim // 4
    eos = 248044
    multipliers = torch.tensor([1000003, 1000033, 1000037], dtype=torch.int64, device=device)
    primes = torch.tensor([100003 + 2 * i for i in range(head_count)], dtype=torch.int64, device=device)
    offsets = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.int64, device=device), primes[:-1])), dim=0)
    head_bias = torch.zeros((head_count, head_dim), dtype=torch.float16, device=device)
    weights_u8 = torch.zeros((tokens * head_count, words * 2), dtype=torch.uint8, device=device)
    hashes = torch.full((tokens, head_count), -1, dtype=torch.int64, device=device)
    mailbox = SimpleNamespace(device_view=torch.zeros((tokens * head_count + 1,), dtype=torch.int64, device=device))
    ready = torch.cuda.Event(external=True)
    ready.record(torch.cuda.current_stream(device))
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    table = SimpleNamespace(
        head_count=head_count,
        head_dim=head_dim,
        max_order=3,
        heads_per_order=8,
        eos_token_id=eos,
        multipliers=multipliers,
        prime_sizes=primes,
        table_offsets=offsets,
        scale=head_bias,
        weights=weights_u8,
        hashes=hashes,
        mailbox=mailbox,
        sequence=torch.ones((1,), dtype=torch.int64, device=device),
        ready=ready,
        timings=ReadinessTimings.allocate(frame, 1),
    )

    meta = PLEMetadata.allocate(tokens, max_seqs, device, eos_token_id=eos)
    meta.token_ids.copy_(torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int64, device=device))
    # Only 1 live sequence covering [0, 3); trailing query_start_loc has stale values [3, 3, 3, 3].
    meta.query_start_loc.copy_(torch.tensor([0, 3, 3, 3, 3], dtype=torch.int32, device=device))
    meta.num_seqs.fill_(1)
    meta.num_tokens.fill_(3)
    out = torch.empty((tokens, head_count * head_dim), dtype=torch.bfloat16, device=device)
    lookup = PreparedPLELookupEXL3(table, meta, out)
    got_ids = lookup.compute_hashes(meta)
    torch.cuda.synchronize(device)
    assert (got_ids[:3] >= 0).all()
    assert (got_ids[3:] == -1).all()

    # PreparedDecoderState previous_accepted load (position > 0) + reset to 1 on finish()
    pool = HybridStatePool.allocate(4, device, speculative_tokens=7)
    requests = DeviceRequestState.allocate(device, vocab_size=248320, capacity=2)
    inputs = DecoderInputs.allocate(device, context=128, tokens=64, capacity=2)
    prev_accepted = torch.tensor([5, 3], dtype=torch.int32, device=device)
    requests.admit(0, RequestAdmission(generation=1, seed=7, temperature=1.0), [10, 20], consumed_tokens=2)
    requests.pending_token[0] = 30
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = requests.generation[0]
    inputs.live_rows[0] = 1
    inputs.request_state_rows[0, 0] = 1
    inputs.page_tables[0, 0] = 0

    d_state = PreparedDecoderState(
        inputs, requests, pool, tokens=2, rows=2, mode="decode", previous_accepted=prev_accepted
    )
    d_state.begin()
    torch.cuda.synchronize(device)
    assert int(d_state.gdn.accepted_tokens[0].item()) == 5
    assert int(d_state.gdn.accepted_tokens[1].item()) == 1
    d_state.finish(has_hidden=False)
    torch.cuda.synchronize(device)
    # Active slot 0 resets to 1 and commits consumed_tokens to state_pool (draft_cursor).
    assert int(prev_accepted[0].item()) == 1
    assert int(prev_accepted[1].item()) == 3
    assert int(requests.consumed_tokens[0].item()) == 3
    assert int(pool.consumed_tokens[1, 0].item()) == 3

    # Verify PreparedVerificationState.commit() also commits updated consumed_tokens to state_pool.
    from hyperflare_ampere_ada_recipes.recipes.qwen38.speculative_state import (
        PreparedVerificationState,
    )

    candidates = torch.zeros((2, 8), dtype=torch.int64, device=device)
    requests.pending_token[0] = 40
    inputs.query_lengths[0] = 4
    inputs.query_lengths[1] = 0
    v_state = PreparedVerificationState(
        inputs, requests, pool, candidates, prev_accepted, width=6, rows=2,
        token_limits=inputs.query_lengths[:2], target_token_capacity=12,
    )
    emitted = torch.tensor([3, 0], dtype=torch.int32, device=device)
    v_res = torch.zeros((12, pool.layout.geometry.residual_width), dtype=torch.bfloat16, device=device)
    v_hid = torch.zeros((12, pool.layout.geometry.hidden_size), dtype=torch.bfloat16, device=device)
    v_state.prepare_commit(emitted, v_res, v_hid)
    v_state.begin()
    requests.consumed_tokens[0] = 6
    v_state.commit()
    torch.cuda.synchronize(device)
    assert int(prev_accepted[0].item()) == 3
    assert int(pool.consumed_tokens[1, 0].item()) == 6
