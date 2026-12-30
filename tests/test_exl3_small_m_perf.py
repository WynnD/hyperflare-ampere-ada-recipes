# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit and opt-in SM80/SM86/SM89 CUDA tests for small-M EXL3 GEMV/MoE and SwiGLU dispatchers."""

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


def test_offline_small_m_gemv_m16_smem_and_schedule():
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        _MAX_SMALL_M_ROWS,
        _MUL1_SMALL_M_BITS,
        _SM8X_MAX_SHARED_BYTES,
        select_small_m_config,
        small_m_gemv_shared_memory_bytes,
    )

    assert _MAX_SMALL_M_ROWS == 16
    for m_rows in (1, 2, 6, 8, 9, 12, 16):
        for bits in _MUL1_SMALL_M_BITS:
            wk, sk = select_small_m_config(
                m_rows=m_rows, size_k=2560, size_n=10240, bits=bits, sm_count=82
            )
            assert wk in (4, 8)
            if m_rows > 2:
                assert wk == 4
            assert sk >= 1
            smem = small_m_gemv_shared_memory_bytes(
                m_rows=m_rows, size_k=2560, size_n=10240, bits=bits, sm_count=82
            )
            assert smem <= _SM8X_MAX_SHARED_BYTES, (
                f"SMEM {smem} > {_SM8X_MAX_SHARED_BYTES} for M={m_rows}, bits={bits}"
            )


def test_offline_swiglu_moe_schedule_and_smem():
    from hyperflare_ampere_ada_recipes.components.exl3 import _MAX_SMALL_M_MOE_TOKENS
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        _MUL1_SMALL_M_BITS,
        _SM8X_MAX_SHARED_BYTES,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_moe import (
        choose_moe_small_m_swiglu_schedule,
        moe_small_m_swiglu_w13_partials_elements,
        moe_small_m_swiglu_w13_shared_memory_bytes,
        moe_small_m_w2_shared_memory_bytes,
    )

    assert _MAX_SMALL_M_MOE_TOKENS == 16
    for tokens in (1, 3, 6, 8, 12, 16):
        w13_wk, w13_sk, w2_wk, w2_sk = choose_moe_small_m_swiglu_schedule(
            tokens=tokens, hidden_size=2560, intermediate_size=640, top_k=10, sms=82
        )
        assert w13_wk == 4
        assert w13_sk in (1, 2, 4)
        assert w2_wk == 4
        assert w2_sk in (1, 2, 4)
        if tokens <= 12:
            assert w13_sk == 4
        assert moe_small_m_swiglu_w13_partials_elements(
            num_flat_rows=tokens * 10, intermediate_size=640, split_k=w13_sk
        ) == (128 if w13_sk <= 1 else tokens * 10 * w13_sk * 2 * 640)
        for bits in _MUL1_SMALL_M_BITS:
            s_w13 = moe_small_m_swiglu_w13_shared_memory_bytes(
                size_k=2560,
                gate_bits=bits,
                up_bits=bits,
                warps_k=w13_wk,
                split_k=w13_sk,
            )
            s_w2 = moe_small_m_w2_shared_memory_bytes(bits=bits, warps_k=w2_wk)
            assert s_w13 <= _SM8X_MAX_SHARED_BYTES
            assert s_w2 <= _SM8X_MAX_SHARED_BYTES


def _make_dense_weight(torch, k: int, n: int, bits: int | float, device):
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight

    half_bits = int(round(bits * 2))
    trellis = torch.randint(
        -32768, 32767, (k // 16, n // 16, 8 * half_bits), dtype=torch.int16, device=device
    )
    suh = torch.where(torch.rand(k, device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = torch.where(torch.rand(n, device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    return EXL3TrellisWeight(
        trellis=trellis, suh=suh, svh=svh, bits=bits, in_features=k, out_features=n
    )


def test_sm8x_dense_small_m_gemv_m9_to_m16_parity_and_graph():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PairedTrellisProjection,
        TrellisProjection,
        dequantize_exl3_trellis_to_bf16,
        release_exl3_session_state,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(17)
    k, na, nb = 512, 256, 384
    wa = _make_dense_weight(torch, k, na, 5, device)
    wb = _make_dense_weight(torch, k, nb, 5, device)
    ref_wa = dequantize_exl3_trellis_to_bf16(wa).float()
    ref_wb = dequantize_exl3_trellis_to_bf16(wb).float()

    session = PreparationSession()
    try:
        for dtype in (torch.bfloat16, torch.float16):
            for m in (1, 8, 9, 12, 16):
                x = torch.randn((m, k), dtype=dtype, device=device) * 0.1
                out_single = torch.empty((m, na), dtype=dtype, device=device)
                proj = TrellisProjection(
                    x, wa, out_single, session=session, name=f"single_{dtype}_{m}"
                )
                assert proj._use_small_m
                proj._finalize()
                y = proj(x)
                ref_a = (x.float() @ ref_wa.t()).to(dtype)
                torch.testing.assert_close(y, ref_a, atol=5e-2, rtol=5e-2)

                oa = torch.empty((m, na), dtype=dtype, device=device)
                ob = torch.empty((m, nb), dtype=dtype, device=device)
                paired = PairedTrellisProjection(
                    x, wa, wb, oa, ob, session=session, name=f"paired_{dtype}_{m}"
                )
                assert paired._use_paired_small_m
                paired._finalize()
                ya, yb = paired(x)
                ref_b = (x.float() @ ref_wb.t()).to(dtype)
                torch.testing.assert_close(ya, ref_a, atol=5e-2, rtol=5e-2)
                torch.testing.assert_close(yb, ref_b, atol=5e-2, rtol=5e-2)

                if m == 12 and dtype is torch.bfloat16:
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        paired(x, output_a=oa, output_b=ob)
                    oa.zero_()
                    ob.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(oa, ya, atol=0.0, rtol=0.0)
                    torch.testing.assert_close(ob, yb, atol=0.0, rtol=0.0)
                    assert paired._pool.small_m_counters is not None
                    assert (
                        paired._pool.small_m_counters.view(torch.int32).max().item()
                        == 0
                    )

        # Also verify half-bit (1.5) and max-SMEM (6-bit) at M=16
        for extra_bits in (1.5, 6):
            we = _make_dense_weight(torch, k, na, extra_bits, device)
            ref_we = dequantize_exl3_trellis_to_bf16(we).float()
            xe = torch.randn((16, k), dtype=torch.bfloat16, device=device) * 0.1
            oe = torch.empty((16, na), dtype=torch.bfloat16, device=device)
            pe = TrellisProjection(
                xe, we, oe, session=session, name=f"single_b{extra_bits}_m16"
            )
            assert pe._use_small_m
            pe._finalize()
            ye = pe(xe)
            ref_e = (xe.float() @ ref_we.t()).to(torch.bfloat16)
            torch.testing.assert_close(ye, ref_e, atol=5e-2, rtol=5e-2)
    finally:
        release_exl3_session_state(session)


def test_sm8x_hadamard_swiglu_bridge_parity():
    torch = _require_sm8x_cuda()
    import torch.nn.functional as F
    from hyperflare_ampere_ada_recipes.components.hadamard import (
        had_r_128,
        had_r_128_expert_swiglu_bridge,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(23)
    e, tk, inter = 6, 16, 256
    gate_in = torch.randn((tk, inter), dtype=torch.float16, device=device) * 0.25
    up_in = torch.randn((tk, inter), dtype=torch.float16, device=device) * 0.25
    gate_svh = torch.where(torch.rand((e, inter), device=device) > 0.5, 1.0, -1.0).to(
        torch.float16
    )
    up_svh = torch.where(torch.rand((e, inter), device=device) > 0.5, 1.0, -1.0).to(
        torch.float16
    )
    down_suh = torch.where(torch.rand((e, inter), device=device) > 0.5, 1.0, -1.0).to(
        torch.float16
    )
    topk_ids = torch.tensor(
        [0, 1, -1, 5, 6, 2, 3, -1, 4, 0, 1, 2, 3, 4, 5, 99],
        dtype=torch.int32,
        device=device,
    )
    out = torch.full((tk, inter), 7.0, dtype=torch.float16, device=device)
    had_r_128_expert_swiglu_bridge(
        gate_in, up_in, out, gate_svh, up_svh, down_suh, topk_ids
    )
    torch.cuda.synchronize()

    ref = torch.zeros_like(out)
    for r in range(tk):
        eid = int(topk_ids[r].item())
        if 0 <= eid < e:
            g = torch.empty((1, inter), dtype=torch.float16, device=device)
            u = torch.empty((1, inter), dtype=torch.float16, device=device)
            had_r_128(gate_in[r : r + 1], g, post_scale=gate_svh[eid])
            had_r_128(up_in[r : r + 1], u, post_scale=up_svh[eid])
            act = (F.silu(g.float()) * u.float()).to(torch.bfloat16).to(torch.float16)
            had_r_128(act, ref[r : r + 1], pre_scale=down_suh[eid])
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    # Invalid routes (-1 and >= e) must be exact zeros
    for r in (2, 4, 7, 15):
        assert torch.all(out[r] == 0.0)


def _make_swiglu_bucket(
    torch, num_experts: int, h: int, inter: int, g_bits, u_bits, d_bits, device
):
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3SwiGLURoutedExpertsWeight,
    )

    def mk_tr(k, n, b):
        hb = int(round(b * 2))
        return torch.randint(
            -32768, 32767, (num_experts, k // 16, n // 16, 8 * hb),
            dtype=torch.int16, device=device,
        )

    def mk_s(d):
        return torch.where(
            torch.rand((num_experts, d), device=device) > 0.5, 1.0, -1.0
        ).to(torch.float16)

    return EXL3SwiGLURoutedExpertsWeight(
        gate_trellis=mk_tr(h, inter, g_bits),
        gate_suh=mk_s(h),
        gate_svh=mk_s(inter),
        up_trellis=mk_tr(h, inter, u_bits),
        up_suh=mk_s(h),
        up_svh=mk_s(inter),
        down_trellis=mk_tr(inter, h, d_bits),
        down_suh=mk_s(inter),
        down_svh=mk_s(h),
        gate_bits=g_bits,
        up_bits=u_bits,
        down_bits=d_bits,
        num_experts=num_experts,
        hidden_size=h,
        intermediate_size=inter,
    )


def _swiglu_reference_from_weights(torch, hidden, topk_ids, topk_weights, mixed_w):
    import torch.nn.functional as F
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight
    from hyperflare_ampere_ada_recipes.components.exl3_small_m_gemv import (
        compile_small_m_gemv,
        run_small_m_gemv,
    )

    device = hidden.device
    dev_idx = device.index or 0
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    t_dim, h_dim = hidden.shape
    inter = mixed_w.intermediate_size
    out_f32 = torch.zeros((t_dim, h_dim), dtype=torch.float32, device=device)
    e2b = mixed_w.expert_to_bucket.tolist()
    e2s = mixed_w.expert_to_slot.tolist()

    compiled_cache: dict[tuple[int, int, float | int], object] = {}

    def _proj1(x_row, trellis, suh, svh, bits, k_dim, n_dim):
        key = (k_dim, n_dim, bits)
        comp = compiled_cache.get(key)
        if comp is None:
            comp = compile_small_m_gemv(
                1, k_dim, n_dim, bits, "bfloat16", "bfloat16", sm_count, dev_idx
            )
            compiled_cache[key] = comp
        out_buf = torch.empty((1, n_dim), dtype=torch.bfloat16, device=device)
        partials = torch.empty(
            (comp.required_partials_elements,), dtype=torch.float32, device=device
        )
        counters = torch.zeros(
            (n_dim // 128,),
            dtype=torch.uint32,
            device=device,
        )
        w = EXL3TrellisWeight(trellis, suh, svh, bits, k_dim, n_dim)
        run_small_m_gemv(
            x_row,
            w,
            compiled=comp,
            partials=partials,
            counters=counters,
            output=out_buf,
        )
        return out_buf

    for t in range(t_dim):
        x_row = hidden[t : t + 1].contiguous()
        for r in range(topk_ids.shape[1]):
            eid = int(topk_ids[t, r].item())
            if not (0 <= eid < mixed_w.num_experts):
                continue
            b_idx = e2b[eid]
            slot = e2s[eid]
            bw = mixed_w.buckets[b_idx]
            if not (0 <= slot < bw.num_experts):
                continue
            g = _proj1(
                x_row, bw.gate_trellis[slot], bw.gate_suh[slot], bw.gate_svh[slot],
                bw.gate_bits, h_dim, inter,
            ).float()
            u = _proj1(
                x_row, bw.up_trellis[slot], bw.up_suh[slot], bw.up_svh[slot],
                bw.up_bits, h_dim, inter,
            ).float()
            act = (F.silu(g) * u).to(torch.bfloat16)
            y = _proj1(
                act, bw.down_trellis[slot], bw.down_suh[slot], bw.down_svh[slot],
                bw.down_bits, inter, h_dim,
            ).float()
            out_f32[t] += y.squeeze(0) * float(topk_weights[t, r].item())
    return out_f32.to(hidden.dtype)


def test_sm8x_mixed_rate_swiglu_moe_batched_graph_poison_and_prefill():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        exl3_disposable_tensors,
        release_exl3_session_state,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(31)
    h, inter, top_k = 512, 256, 6
    # 4 buckets: (1.0,1.0,1.5), (1.5,1.5,1.5), (1.0,1.0,1.0), (1.5,1.5,1.5 empty/cold)
    b0 = _make_swiglu_bucket(torch, 4, h, inter, 1, 1, 1.5, device)
    b1 = _make_swiglu_bucket(torch, 4, h, inter, 1.5, 1.5, 1.5, device)
    b2 = _make_swiglu_bucket(torch, 4, h, inter, 1, 1, 1, device)
    b3 = _make_swiglu_bucket(torch, 4, h, inter, 1.5, 1.5, 1.5, device)
    num_experts = 16
    e2b = torch.tensor([0]*4 + [1]*4 + [2]*4 + [3]*4, dtype=torch.int32, device=device)
    e2s = torch.tensor(list(range(4))*4, dtype=torch.int32, device=device)
    mixed_w = EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=(b0, b1, b2, b3),
        expert_to_bucket=e2b,
        expert_to_slot=e2s,
        num_experts=num_experts,
        hidden_size=h,
        intermediate_size=inter,
    )

    session = PreparationSession()
    try:
        # Test small-M batched decode at T=1, 6, 12, 16 + non-hoisted 1-bit prefill at T=24
        for tokens in (1, 6, 12, 16, 24):
            hidden = torch.randn((tokens, h), dtype=torch.bfloat16, device=device) * 0.05
            # Leave bucket 3 empty on purpose, and mask last token completely when tokens >= 6
            topk_ids = torch.randint(0, 12, (tokens, top_k), dtype=torch.int32, device=device)
            topk_w = torch.softmax(
                torch.randn((tokens, top_k), dtype=torch.float32, device=device), dim=-1
            )
            if tokens >= 6:
                topk_ids[-1, :] = -1
                topk_w[-1, :] = 0.0
                topk_ids[0, -1] = 999  # out-of-range invalid route

            # Preserve inputs before preparation (W4A16 prep may zero bound buffers)
            saved_h = hidden.clone()
            saved_ids = topk_ids.clone()
            saved_w = topk_w.clone()

            out = torch.empty((tokens, h), dtype=torch.bfloat16, device=device)
            op = PreparedEXL3MixedRateSwiGLURoutedExperts(
                hidden, mixed_w, topk_ids, topk_w, out,
                session=session, name=f"swiglu_t{tokens}",
            )
            assert op._use_batched_small_m == (tokens <= 16)
            op._finalize()

            # Restore preserved inputs, poison destination & disposable scratch
            hidden.copy_(saved_h)
            topk_ids.copy_(saved_ids)
            topk_w.copy_(saved_w)
            out.fill_(float("nan"))
            for t_disp in exl3_disposable_tensors(session):
                if t_disp is not op._pool.small_m_counters and t_disp is not op._pool.w13_counters and t_disp is not op._pool.locks:
                    if t_disp.is_floating_point():
                        t_disp.fill_(float("nan"))

            y = op(hidden, topk_ids, topk_w, output=out)
            torch.cuda.synchronize()

            ref = _swiglu_reference_from_weights(torch, saved_h, saved_ids, saved_w, mixed_w)
            assert torch.isfinite(y).all()
            if tokens >= 6:
                assert torch.all(y[-1] == 0.0), "masked row must be exact zero"
            denom = max(1.0, ref.float().abs().max().item())
            max_err = (y.float() - ref.float()).abs().max().item()
            assert max_err / denom < 0.05, f"T={tokens}: max_err={max_err}, denom={denom}"

            # Check strided non-contiguous output override + CUDA graph capture/replay on T=12
            if tokens == 12:
                strided_backing = torch.full((tokens, h * 2), 9.0, dtype=torch.bfloat16, device=device)
                strided_out = strided_backing[:, :h]
                assert not strided_out.is_contiguous()
                op(hidden, topk_ids, topk_w, output=strided_out)
                torch.cuda.synchronize()
                torch.testing.assert_close(strided_out, y, atol=0.0, rtol=0.0)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    op(hidden, topk_ids, topk_w, output=out)
                out.zero_()
                g.replay()
                g.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out, y, atol=0.0, rtol=0.0)
                assert op._pool.small_m_counters.view(torch.int32).max().item() == 0
                if op._pool.w13_counters is not None:
                    assert op._pool.w13_counters.view(torch.int32).max().item() == 0
    finally:
        release_exl3_session_state(session)


def test_sm8x_mixed_rate_swiglu_hoisted_w4a16_prefill():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        release_exl3_session_state,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(41)
    h, inter, top_k, tokens = 512, 256, 4, 24
    b0 = _make_swiglu_bucket(torch, 4, h, inter, 1.5, 1.5, 1.5, device)
    b1 = _make_swiglu_bucket(torch, 4, h, inter, 2, 2, 2, device)
    e2b = torch.tensor([0]*4 + [1]*4, dtype=torch.int32, device=device)
    e2s = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=device)
    e2p = torch.arange(8, dtype=torch.int32, device=device)
    mixed_w = EXL3MixedRateSwiGLURoutedExpertsWeight(
        buckets=(b0, b1),
        expert_to_bucket=e2b,
        expert_to_slot=e2s,
        num_experts=8,
        hidden_size=h,
        intermediate_size=inter,
        expert_to_packed=e2p,
        packed_gate_suh=torch.cat([b0.gate_suh, b1.gate_suh], dim=0).contiguous(),
        packed_gate_svh=torch.cat([b0.gate_svh, b1.gate_svh], dim=0).contiguous(),
        packed_up_suh=torch.cat([b0.up_suh, b1.up_suh], dim=0).contiguous(),
        packed_up_svh=torch.cat([b0.up_svh, b1.up_svh], dim=0).contiguous(),
        packed_down_suh=torch.cat([b0.down_suh, b1.down_suh], dim=0).contiguous(),
        packed_down_svh=torch.cat([b0.down_svh, b1.down_svh], dim=0).contiguous(),
    )

    session = PreparationSession()
    try:
        hidden = torch.randn((tokens, h), dtype=torch.bfloat16, device=device) * 0.05
        topk_ids = torch.randint(0, 8, (tokens, top_k), dtype=torch.int32, device=device)
        topk_w = torch.softmax(
            torch.randn((tokens, top_k), dtype=torch.float32, device=device), dim=-1
        )
        saved_h, saved_ids, saved_w = hidden.clone(), topk_ids.clone(), topk_w.clone()
        out = torch.empty((tokens, h), dtype=torch.bfloat16, device=device)
        op = PreparedEXL3MixedRateSwiGLURoutedExperts(
            hidden, mixed_w, topk_ids, topk_w, out, session=session, name="swiglu_hoisted"
        )
        assert op._hoist_hadamard
        op._finalize()
        # _finalize must not mutate caller inputs
        torch.testing.assert_close(hidden, saved_h, atol=0.0, rtol=0.0)
        torch.testing.assert_close(topk_ids, saved_ids, atol=0.0, rtol=0.0)
        torch.testing.assert_close(topk_w, saved_w, atol=0.0, rtol=0.0)
        out.fill_(float("nan"))
        y = op(hidden, topk_ids, topk_w, output=out)
        torch.cuda.synchronize()
        ref = _swiglu_reference_from_weights(torch, saved_h, saved_ids, saved_w, mixed_w)
        assert torch.isfinite(y).all()
        denom = max(1.0, ref.float().abs().max().item())
        max_err = (y.float() - ref.float()).abs().max().item()
        assert max_err / denom < 0.05
    finally:
        release_exl3_session_state(session)


def test_sm8x_swiglu_moe_splitk_asymmetric_and_strided_dst():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        EXL3MixedRateSwiGLURoutedExpertsWeight,
        PreparedEXL3MixedRateSwiGLURoutedExperts,
        release_exl3_session_state,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(53)
    session = PreparationSession()
    try:
        # Case A: h=1024 (w13_split_k=4), asymmetric gate/up bits (1.5 vs 2), strided dst
        # Case B: h=256 (w13_split_k=1, SMEM smem_extra gate-pass)
        for h, inter, expected_sk in ((1024, 256, 4), (256, 256, 1)):
            tokens, top_k = 6, 4
            b0 = _make_swiglu_bucket(torch, 4, h, inter, 1.5, 2, 1.5, device)
            b1 = _make_swiglu_bucket(torch, 4, h, inter, 1, 1.5, 1, device)
            e2b = torch.tensor([0] * 4 + [1] * 4, dtype=torch.int32, device=device)
            e2s = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=device)
            mixed_w = EXL3MixedRateSwiGLURoutedExpertsWeight(
                buckets=(b0, b1),
                expert_to_bucket=e2b,
                expert_to_slot=e2s,
                num_experts=8,
                hidden_size=h,
                intermediate_size=inter,
            )
            hidden = torch.randn((tokens, h), dtype=torch.bfloat16, device=device) * 0.05
            topk_ids = torch.randint(0, 8, (tokens, top_k), dtype=torch.int32, device=device)
            topk_w = torch.softmax(
                torch.randn((tokens, top_k), dtype=torch.float32, device=device), dim=-1
            )
            out_pad = torch.full((tokens, h + 16), float("nan"), dtype=torch.bfloat16, device=device)
            out_strided = out_pad[:, :h]
            assert not out_strided.is_contiguous()

            op = PreparedEXL3MixedRateSwiGLURoutedExperts(
                hidden, mixed_w, topk_ids, topk_w, out_strided,
                session=session, name=f"swiglu_sk{expected_sk}",
            )
            assert op._use_batched_small_m
            assert op._bucket_ops[0]._small_m_w13_sk == expected_sk
            op._finalize()
            y = op(hidden, topk_ids, topk_w, output=out_strided)
            torch.cuda.synchronize()
            ref = _swiglu_reference_from_weights(torch, hidden, topk_ids, topk_w, mixed_w)
            assert torch.isfinite(y).all()
            denom = max(1.0, ref.float().abs().max().item())
            max_err = (y.float() - ref.float()).abs().max().item()
            assert max_err / denom < 0.05, f"h={h} sk={expected_sk} err={max_err}/{denom}"
            if op._pool.w13_counters is not None:
                assert int(op._pool.w13_counters.view(torch.int32).max().item()) == 0
            if op._pool.small_m_counters is not None:
                assert int(op._pool.small_m_counters.view(torch.int32).max().item()) == 0
    finally:
        release_exl3_session_state(session)
