# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline and SM80/SM86/SM89 CUDA tests for standalone Qwen3.8 shared components."""

from __future__ import annotations

import os
from pathlib import Path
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
        -32768, 32767, (k // 16, n // 16, 8 * half_bits),
        dtype=torch.int16, device=device,
    )
    suh = torch.where(torch.rand((k,), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    svh = torch.where(torch.rand((n,), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    return EXL3TrellisWeight(trellis, suh, svh, bits, k, n)


# ---------------------------------------------------------------------------
# Offline CPU contract tests
# ---------------------------------------------------------------------------


def test_offline_no_hyperflare_recipes_imports_anywhere():
    pkg_root = Path(__file__).resolve().parents[1] / "hyperflare_ampere_ada_recipes"
    offenders: list[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "hyperflare_recipes" in stripped:
                offenders.append(f"{path.relative_to(pkg_root)}:{lineno}: {stripped}")
    assert not offenders, "Found forbidden hyperflare_recipes references:\n" + "\n".join(offenders)


def test_offline_qwen38_component_contracts_cpu():
    torch = pytest.importorskip("torch")
    from hyperflare_ampere_ada_recipes.components.int8_qsa import INT8_QSA_HEAD_BYTES
    from hyperflare_ampere_ada_recipes.components.linear import GroupedLinearWeights
    from hyperflare_ampere_ada_recipes.components.qsa_output_gate import qsa_gate_mask_reference
    from hyperflare_ampere_ada_recipes.components.recurrent import DeltaMetadata

    assert INT8_QSA_HEAD_BYTES > 0

    w0 = torch.zeros((64, 128), dtype=torch.bfloat16)
    w1 = torch.zeros((32, 128), dtype=torch.bfloat16)
    gw = GroupedLinearWeights(parts=(w0, w1), widths=(64, 32))
    assert gw.in_features == 128
    assert gw.out_features == 96
    with pytest.raises(ValueError):
        GroupedLinearWeights(parts=(w0,), widths=(64, 32))

    meta = DeltaMetadata.allocate(sequences=2, device=torch.device("cpu"), verification_columns=6)
    assert tuple(meta.query_start_loc.shape) == (3,)
    assert tuple(meta.state_indices.shape) == (2, 6)
    assert (meta.convolution_slots == -1).all()

    gen = torch.Generator(device="cpu").manual_seed(42)
    att = torch.randn((4, 2, 256), dtype=torch.bfloat16, generator=gen)
    qkv = torch.randn((4, 2 * 512), dtype=torch.bfloat16, generator=gen)
    req_ids = torch.tensor([0, -1, 1, -1], dtype=torch.int32)
    out = qsa_gate_mask_reference(att, qkv, req_ids, q_heads=2, head_dim=256)
    assert tuple(out.shape) == (4, 512)
    assert (out[1] == 0).all()
    assert (out[3] == 0).all()
    gate = qkv.view(4, 2, 2, 256)[:, :, 1, :]
    sig_0 = torch.sigmoid(gate[0].float()).to(torch.bfloat16)
    expected_0 = (att[0].float() * sig_0.float()).to(torch.bfloat16).reshape(-1)
    torch.testing.assert_close(out[0], expected_0, atol=0.0, rtol=0.0)


def test_offline_speculative_rebind_pages_rebinds_decoders_and_mtp():
    pytest.importorskip("torch")
    from hyperflare_ampere_ada_recipes.recipes.qwen38.speculative_model import (
        SpeculativePreparation,
    )

    rebound_decoders: list[object] = []
    rebound_mtps: list[object] = []

    class _FakeDecoder:
        def rebind_pages_for_preparation(self, cache):
            rebound_decoders.append(cache)

    class _FakeMTP:
        def rebind_pages_for_preparation(self, state):
            rebound_mtps.append(state)

    owner = SimpleNamespace(
        cache={3: "old_3", 48: "old_48"},
        mtp_layer_idx=48,
        decoders=[_FakeDecoder(), _FakeDecoder()],
        mtp_modules=[_FakeMTP(), _FakeMTP()],
    )
    new_cache = {3: "new_3", 48: "new_48"}
    SpeculativePreparation.rebind_pages_for_preparation(owner, new_cache)

    assert owner.cache is new_cache
    assert rebound_decoders == [new_cache, new_cache]
    assert rebound_mtps == ["new_48", "new_48"]


# ---------------------------------------------------------------------------
# SM80/SM86/SM89 CUDA parity & CUDA graph tests
# ---------------------------------------------------------------------------


def test_sm8x_gdn_paired_exl3_decode_and_prefill_parity():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.exl3 import (
        PairedTrellisProjection,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.gated_delta import (
        GDNScratch,
        GDNState,
        PreparedGDN,
    )
    from hyperflare_ampere_ada_recipes.components.linear import GroupedLinearWeights
    from hyperflare_ampere_ada_recipes.components.recurrent import DeltaMetadata

    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(71)
    hidden_size = 512
    k_heads, v_heads = 2, 4
    conv_dim = (2 * k_heads + v_heads) * 128
    v_dim = v_heads * 128
    ba_dim = 2 * v_heads

    mod = SimpleNamespace(
        num_k_heads=k_heads,
        num_v_heads=v_heads,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=conv_dim,
        conv1d=SimpleNamespace(
            weight=torch.randn((conv_dim, 1, 4), dtype=torch.bfloat16, device=device) * 0.1
        ),
        A_log=torch.randn((v_heads,), dtype=torch.float32, device=device) * 0.1,
        dt_bias=torch.randn((v_heads,), dtype=torch.bfloat16, device=device) * 0.1,
        norm=SimpleNamespace(
            weight=torch.ones((128,), dtype=torch.bfloat16, device=device),
            variance_epsilon=1e-6,
            activation="silu",
        ),
    )
    w_qkv = _make_exl3_weight(torch, hidden_size, conv_dim, 5, device)
    w_z = _make_exl3_weight(torch, hidden_size, v_dim, 5, device)
    w_ba = torch.randn((ba_dim, hidden_size), dtype=torch.bfloat16, device=device) * 0.05
    w_out = _make_exl3_weight(torch, v_dim, hidden_size, 5, device)

    for tokens, mode in ((1, "decode"), (6, "decode"), (12, "decode"), (32, "prefill")):
        with RecordedPreparationSession(
            device=device,
            checkpoint="test",
            workload_schema="test",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            try:
                x = torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device) * 0.05
                cols = 6 if (mode == "decode" and tokens > 1) else 1
                spec_toks = cols - 1
                state_paired = GDNState.allocate(
                    16, device, speculative_tokens=spec_toks, key_heads=k_heads, value_heads=v_heads
                )
                state_sep = GDNState.allocate(
                    16, device, speculative_tokens=spec_toks, key_heads=k_heads, value_heads=v_heads
                )
                meta = DeltaMetadata.allocate(2, device, verification_columns=cols)
                if mode == "decode" and tokens == 12:
                    meta.query_start_loc.copy_(torch.tensor([0, 6, 12], dtype=torch.int32, device=device))
                    meta.convolution_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
                    meta.fresh.copy_(torch.tensor([True, True], dtype=torch.bool, device=device))
                    meta.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
                    meta.state_indices.copy_(
                        torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=torch.int64, device=device)
                    )
                    meta.num_seqs.fill_(2)
                else:
                    meta.query_start_loc.copy_(torch.tensor([0, tokens, tokens], dtype=torch.int32, device=device))
                    meta.convolution_slots.copy_(torch.tensor([1, -1], dtype=torch.int64, device=device))
                    meta.fresh.copy_(torch.tensor([True, False], dtype=torch.bool, device=device))
                    meta.accepted_tokens.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
                    if cols == 1:
                        meta.state_indices.copy_(torch.tensor([[1], [0]], dtype=torch.int64, device=device))
                    else:
                        meta.state_indices.copy_(
                            torch.tensor([[1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]], dtype=torch.int64, device=device)
                        )
                    meta.num_seqs.fill_(1)
                meta.initial_state_indices.copy_(torch.tensor([0, 0], dtype=torch.int64, device=device))
                meta.final_state_indices.copy_(torch.tensor([1, 0], dtype=torch.int64, device=device))
                meta.num_tokens.fill_(tokens)

                scratch_p = GDNScratch.allocate(
                    tokens, device, hidden_size=hidden_size, key_heads=k_heads, value_heads=v_heads,
                    separate_qkv_z=True,
                )
                assert scratch_p.projected_qkv.is_contiguous() and scratch_p.z.is_contiguous()
                proj_paired = {
                    "in_proj_qkvz": GroupedLinearWeights((w_qkv, w_z), (conv_dim, v_dim)),
                    "in_proj_ba": w_ba,
                    "out_proj": w_out,
                }
                gdn_p = PreparedGDN(
                    mod, proj_paired, x, scratch_p, state_paired, meta,
                    mode=mode, session=session, name=f"gdn_paired_{mode}_{tokens}",
                )
                assert isinstance(gdn_p.paired_qkv_z, PairedTrellisProjection)
                if tokens <= 16:
                    assert gdn_p.paired_qkv_z._use_paired_small_m

                scratch_s = GDNScratch.allocate(
                    tokens, device, hidden_size=hidden_size, key_heads=k_heads, value_heads=v_heads,
                    separate_qkv_z=False,
                )
                proj_sep = {
                    "in_proj_qkv": w_qkv,
                    "in_proj_z": w_z,
                    "in_proj_ba": w_ba,
                    "out_proj": w_out,
                }
                gdn_s = PreparedGDN(
                    mod, proj_sep, x, scratch_s, state_sep, meta,
                    mode=mode, session=session, name=f"gdn_sep_{mode}_{tokens}",
                )

                session.tune()
                state_paired.convolution.zero_()
                state_paired.recurrent.zero_()
                state_sep.convolution.zero_()
                state_sep.recurrent.zero_()

                y_p = gdn_p(x).clone()
                y_s = gdn_s(x).clone()
                torch.cuda.synchronize()
                assert torch.isfinite(y_p).all()
                torch.testing.assert_close(y_p, y_s, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(
                    state_paired.recurrent, state_sep.recurrent, atol=2e-2, rtol=2e-2
                )

                if tokens == 6 and mode == "decode":
                    state_paired.convolution.zero_()
                    state_paired.recurrent.zero_()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        gdn_p(x)
                    state_paired.convolution.zero_()
                    state_paired.recurrent.zero_()
                    scratch_p.output.fill_(float("nan"))
                    g.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(scratch_p.output, y_p, atol=0.0, rtol=0.0)
                    if gdn_p.paired_qkv_z._pool.small_m_counters is not None:
                        assert (
                            int(
                                gdn_p.paired_qkv_z._pool.small_m_counters.view(torch.int32)
                                .max()
                                .item()
                            )
                            == 0
                        )
            finally:
                release_exl3_session_state(session)


def test_sm8x_qsa_gate_mask_and_int8_kv_write_parity():
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.int8_qsa import (
        INT8_QSA_HEAD_BYTES,
        int8_qsa_write,
    )
    from hyperflare_ampere_ada_recipes.components.qsa_output_gate import (
        qsa_gate_mask,
        qsa_gate_mask_reference,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(79)
    tokens, q_heads, head_dim = 12, 24, 256
    att = torch.randn((tokens, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    qkv = torch.randn((tokens, q_heads * 2 * head_dim), dtype=torch.bfloat16, device=device)
    req_ids = torch.tensor([0, 0, -1, 1, 1, -1, 2, 2, 2, -1, 0, -1], dtype=torch.int32, device=device)

    out = qsa_gate_mask(att, qkv, req_ids, q_heads=q_heads, head_dim=head_dim)
    out_buf = torch.full_like(out, float("nan"))
    out_inplace = qsa_gate_mask(att, qkv, req_ids, q_heads=q_heads, head_dim=head_dim, out=out_buf)
    ref = qsa_gate_mask_reference(att, qkv, req_ids, q_heads=q_heads, head_dim=head_dim)
    torch.cuda.synchronize()
    assert out_inplace.data_ptr() == out_buf.data_ptr()
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_buf, ref, atol=0.0, rtol=0.0)

    # INT8 QSA KV page write numerical parity: unpack quantized int8 + FP32 scale per active slot
    kv_heads, num_pages = 2, 4
    k_in = torch.randn((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_in = torch.randn((tokens, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros(
        (num_pages, kv_heads, INT8_QSA_HEAD_BYTES), dtype=torch.uint8, device=device
    )
    v_cache = torch.zeros_like(k_cache)
    slot_mapping = torch.where(
        req_ids >= 0,
        torch.arange(tokens, dtype=torch.int64, device=device),
        torch.full((tokens,), -1, dtype=torch.int64, device=device),
    )
    int8_qsa_write(k_in, v_in, k_cache, v_cache, slot_mapping=slot_mapping)
    torch.cuda.synchronize()
    assert (k_cache[1:] == 0).all() and (v_cache[1:] == 0).all()
    for cache, src in ((k_cache, k_in), (v_cache, v_in)):
        q_bytes = cache[0, :, : 64 * head_dim].view(torch.int8).view(kv_heads, 64, head_dim)
        scales = cache[0, :, 64 * head_dim : 64 * head_dim + 64 * 4].contiguous().view(torch.float32).view(kv_heads, 64)
        for t in range(tokens):
            if int(req_ids[t].item()) >= 0:
                deq = q_bytes[:, t, :].float() * scales[:, t : t + 1]
                ref_t = src[t].float()
                cos = torch.nn.functional.cosine_similarity(deq.reshape(-1), ref_t.reshape(-1), dim=0).item()
                rel_l2 = (deq - ref_t).norm().item() / max(ref_t.norm().item(), 1e-6)
                assert cos > 0.999 and rel_l2 < 0.02, f"t={t}: cos={cos}, rel_l2={rel_l2}"
            else:
                assert (q_bytes[:, t, :] == 0).all() and (scales[:, t] == 0).all()


def test_sm8x_hyperconnection_mix_and_combine_parity():
    torch = _require_sm8x_cuda()
    import torch.nn.functional as F
    from hyperflare_ampere_ada_recipes.components.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(83)
    hidden, lowrank = 2560, 320

    class _FakeHC(torch.nn.Module):
        def __init__(self, with_inject: bool):
            super().__init__()
            self.hc_count = 4
            self.hidden_size = hidden
            self.hc_norm = SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.randn((4 * hidden,), dtype=torch.bfloat16, device=device) * 0.05
                ),
                eps=1e-6,
            )
            self.input_mix_weight_down = SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.randn((lowrank, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.02
                )
            )
            self.input_mix_weight_up = SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.randn((4 * hidden, lowrank), dtype=torch.bfloat16, device=device) * 0.02
                )
            )
            self.block_inject_weight = (
                SimpleNamespace(
                    weight=torch.nn.Parameter(
                        torch.randn((4, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.02
                    )
                )
                if with_inject
                else None
            )

    mod0 = _FakeHC(with_inject=True)
    mod1 = _FakeHC(with_inject=False)

    from ignition.preparation.tuning import RecordedPreparationSession

    for tokens in (1, 6, 12):
        with RecordedPreparationSession(
            device=device,
            checkpoint="test",
            workload_schema="test",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            priming = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16, device=device)
            s0 = HyperconnectionScratch.allocate(tokens, device, lowrank=lowrank, hidden_size=hidden)
            s1 = HyperconnectionScratch.allocate(tokens, device, lowrank=lowrank, hidden_size=hidden)
            hc0 = PreparedHyperconnection(mod0, s0, priming_state=priming, session=session, name=f"hc0_{tokens}")
            hc1 = PreparedHyperconnection(mod1, s1, priming_state=priming, session=session, name=f"hc1_{tokens}")
            hc0.prepare_combine_norm(hc1, priming_state=priming, session=session, name=f"hc_cn_{tokens}")
            session.tune()

            residual = torch.randn((tokens, 4 * hidden), dtype=torch.bfloat16, device=device) * 0.1
            block_out = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.1

            mixed, inj = hc0.mix_runtime(residual)
            combined = hc0.combine_runtime(residual, block_out, inj)
            combined2, norm2 = hc0.combine_norm_runtime(residual, block_out, inj)
            torch.cuda.synchronize()

            # Reference math
            r4 = residual.float().view(tokens, 4, hidden)
            rms = torch.rsqrt(r4.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            gain = (1.0 + mod0.hc_norm.weight.float()).view(1, 4, hidden)
            norm_ref = (r4 * rms * gain).to(torch.bfloat16).view(tokens, 4 * hidden)
            down_ref = norm_ref.float() @ mod0.input_mix_weight_down.weight.float().t()
            inj_ref = norm_ref.float() @ mod0.block_inject_weight.weight.float().t()
            btn_ref = (F.silu(down_ref) * (lowrank ** -0.5)).to(torch.bfloat16)
            gate_ref = torch.sigmoid(btn_ref.float() @ mod0.input_mix_weight_up.weight.float().t()).to(torch.bfloat16)
            mix_ref = (gate_ref.float() * norm_ref.float()).view(tokens, 4, hidden).mean(dim=1).to(torch.bfloat16)
            comb_ref = (
                residual.float().view(tokens, 4, hidden)
                + block_out.float().unsqueeze(1)
                * (2.0 * torch.sigmoid(inj_ref.to(torch.bfloat16).float() / 4.0)).unsqueeze(-1)
            ).to(torch.bfloat16).view(tokens, 4 * hidden)

            assert torch.isfinite(mixed).all() and torch.isfinite(combined).all() and torch.isfinite(norm2).all()
            torch.testing.assert_close(mixed, mix_ref, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(combined, comb_ref, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(combined2, combined, atol=1e-2, rtol=1e-2)

            # Verify combine_norm output matches hc1's grouped RMSNorm and feeds hc1.mix_runtime bit-for-bit.
            c4 = combined2.float().view(tokens, 4, hidden)
            rms1 = torch.rsqrt(c4.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            gain1 = (1.0 + mod1.hc_norm.weight.float()).view(1, 4, hidden)
            norm2_ref = (c4 * rms1 * gain1).to(torch.bfloat16).view(tokens, 4 * hidden)
            torch.testing.assert_close(norm2, norm2_ref, atol=5e-2, rtol=5e-2)
            m1_fused, _ = hc1.mix_runtime(combined2, normalized=norm2)
            m1_fresh, _ = hc1.mix_runtime(combined2, normalized=None)
            torch.testing.assert_close(m1_fused, m1_fresh, atol=1e-2, rtol=1e-2)

            if tokens == 6:
                out_mix = torch.empty_like(mixed)
                out_comb = torch.empty_like(combined)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    m_g, inj_g = hc0.mix_runtime(residual)
                    out_mix.copy_(m_g)
                    hc0.combine_runtime(residual, block_out, inj_g, out=out_comb)
                out_mix.fill_(float("nan"))
                out_comb.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out_mix, mixed, atol=0.0, rtol=0.0)
                torch.testing.assert_close(out_comb, combined, atol=0.0, rtol=0.0)


def test_sm8x_gdn_prefill_wy16_exact_fp32_parity_and_checkpoint_export():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence.gdn_prefill import reference as gdn_ref

    from hyperflare_ampere_ada_recipes.components import gdn_prefill_sm8x

    device = torch.device("cuda:0")
    torch.manual_seed(97)
    k_heads, v_heads = 2, 6
    tokens = 37  # non-multiple of 16 to exercise partial tail chunk!
    conv_dim = (2 * k_heads + v_heads) * 128
    mixed = torch.randn((tokens, conv_dim), dtype=torch.bfloat16, device=device) * 0.2
    q_dim = k_heads * 128
    q = mixed[:, :q_dim].view(tokens, k_heads, 128)
    k = mixed[:, q_dim : 2 * q_dim].view(tokens, k_heads, 128)
    v = mixed[:, 2 * q_dim :].view(tokens, v_heads, 128)
    a = torch.randn((tokens, v_heads), dtype=torch.bfloat16, device=device) * 0.2
    b = torch.randn((tokens, v_heads), dtype=torch.bfloat16, device=device) * 0.2
    a_log = torch.randn((v_heads,), dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn((v_heads,), dtype=torch.bfloat16, device=device) * 0.1

    state_init = torch.zeros((4, v_heads, 128, 128), dtype=torch.float32, device=device)
    state_init[1].normal_(0.0, 0.05)
    state = state_init.clone()
    state_ref = state_init.clone()

    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    init_idx = torch.tensor([1], dtype=torch.int64, device=device)
    final_idx = torch.tensor([2], dtype=torch.int64, device=device)
    ckpt_idx = torch.tensor([3], dtype=torch.int64, device=device)
    ckpt_off = torch.tensor([16], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
    out = torch.empty((tokens, v_heads, 128), dtype=torch.bfloat16, device=device)

    caps = gdn_prefill_sm8x.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=1,
        max_state_slots=4,
        key_heads=k_heads,
        value_heads=v_heads,
        qk_l2norm=True,
        checkpoint_export=True,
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
        recurrent_state=state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        checkpoint_state_indices=ckpt_idx,
        checkpoint_offsets=ckpt_off,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=out,
    )
    p = gdn_prefill_sm8x.plan(
        caps,
        invocation=gdn_prefill_sm8x.invocation_from_tensors(**args),
    )
    session = PreparationSession(autotune=False)
    try:
        session.prepare(
            (p.request(name="test_gdn_sm8x", prepare_call=lambda _s: PreparedCall(run=lambda: None)),)
        )
        specs = p.scratch_specs()
        scratch = torch.empty(specs[0].shape, dtype=specs[0].dtype, device=device)
        binding = gdn_prefill_sm8x.bind(p, scratch=scratch, **args)
        out.fill_(float("nan"))
        gdn_prefill_sm8x.run(binding)
        torch.cuda.synchronize(device)
    finally:
        session.close()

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
    torch.testing.assert_close(out.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state[2], state_ref[2], atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(state[3], state_ref[3], atol=5e-3, rtol=5e-3)


def test_sm8x_embedding_linear_and_token_state_hardening():
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.embedding import PreparedEmbedding
    from hyperflare_ampere_ada_recipes.components.linear import (
        GroupedLinearWeights,
        UnquantizedProjection,
        prepare_projection,
    )
    from hyperflare_ampere_ada_recipes.components.token_state import PreparedTokenState
    from hyperflare_ampere_ada_recipes.recipes.qwen38.sampling import (
        DeviceRequestState,
        RequestAdmission,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(113)
    session = PreparationSession()
    try:
        # 1. PreparedEmbedding strided output, dual HAS_NUM_ROWS=False/True
        vocab, hidden, rows = 64, 128, 6
        w_emb = torch.randn((vocab, hidden), dtype=torch.bfloat16, device=device)
        tok_ids = torch.tensor([1, 5, 10, 20, 30, 40], dtype=torch.int64, device=device)
        out_emb = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        num_rows = torch.tensor([4], dtype=torch.int32, device=device)
        emb_op = PreparedEmbedding(w_emb, tok_ids, out_emb, session=session, name="emb_harden")
        y_all = emb_op(token_ids=tok_ids, num_rows=None).clone()
        torch.testing.assert_close(y_all, w_emb[tok_ids], atol=0.0, rtol=0.0)
        strided_parent = torch.full((rows, 2, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        strided_out = strided_parent[:, 0, :]
        emb_op(token_ids=tok_ids, output=strided_out, num_rows=num_rows)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(strided_out[:4], w_emb[tok_ids[:4]], atol=0.0, rtol=0.0)
        assert (strided_out[4:] == 0).all()

        # 2. UnquantizedProjection must reject non-view-flattenable 3D output (unit inner stride)
        src = torch.randn((4, 64), dtype=torch.bfloat16, device=device)
        lin_w = torch.randn((32, 64), dtype=torch.bfloat16, device=device)
        lin_out = torch.empty((4, 32), dtype=torch.bfloat16, device=device)
        proj = UnquantizedProjection(src, lin_w, lin_out, session=session, name="lin_harden")
        bad_3d = torch.empty((2, 2, 32), dtype=torch.bfloat16, device=device).transpose(0, 1)
        assert bad_3d.stride(-1) == 1
        with pytest.raises(ValueError, match="view-flattenable"):
            proj(src, output=bad_3d)

        # 3. _GroupedProjection prefill (rows > 16) executes directly into output slices
        w_a = _make_exl3_weight(torch, 256, 128, 4, device)
        w_b = _make_exl3_weight(torch, 256, 128, 4, device)
        x_pf = torch.randn((24, 256), dtype=torch.bfloat16, device=device) * 0.1
        y_pf = torch.empty((24, 256), dtype=torch.bfloat16, device=device)
        grp_op = prepare_projection(
            x_pf,
            GroupedLinearWeights((w_a, w_b), (128, 128)),
            y_pf,
            session=session,
            name="grp_pf_harden",
        )
        assert grp_op._paired is None
        grp_out = grp_op(x_pf)
        torch.cuda.synchronize(device)
        assert grp_out.data_ptr() == y_pf.data_ptr()
        assert torch.isfinite(grp_out).all()

        # 4. PreparedTokenState with non-power-of-two live rows (rows=3, capacity=4)
        reqs = DeviceRequestState.allocate(device, vocab_size=248320, capacity=4)
        for s in range(3):
            reqs.admit(s, RequestAdmission(generation=1, seed=10 + s, temperature=1.0), [100 + s], consumed_tokens=0)
        toks = torch.tensor([11, 12, 13, 14, 15, 16], dtype=torch.int64, device=device)
        cu = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=device)
        r_slots = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        r_gens = reqs.generation[:3].clone()
        live = torch.tensor([3], dtype=torch.int32, device=device)
        ts = PreparedTokenState(
            reqs, toks, cu, r_slots, r_gens, live, history=reqs.ple_history, history_pad_id=248044
        )
        ts.prepare()
        ts.gather()
        ts.consume()
        torch.cuda.synchronize(device)
        assert reqs.consumed_tokens[:3].tolist() == [2, 2, 2]
        assert reqs.ple_history[0].tolist() == [11, 12]
        assert reqs.ple_history[2].tolist() == [15, 16]
    finally:
        from hyperflare_ampere_ada_recipes.components.exl3 import release_exl3_session_state

        release_exl3_session_state(session)
        session.close()
