# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM8x CUDA parity, CUDA-graph, and disposable-storage tests for EXL3 dequant+cuBLAS GEMM."""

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


def _make_dense_weight(torch, *, k: int, n: int, bits: int | float, device, seed: int = 17):
    from hyperflare_ampere_ada_recipes.components.exl3 import EXL3TrellisWeight

    gen = torch.Generator(device="cpu").manual_seed(seed)
    half_bits = int(round(bits * 2))
    trellis = torch.randint(
        -32768,
        32767,
        (k // 16, n // 16, 8 * half_bits),
        dtype=torch.int16,
        generator=gen,
    ).to(device)
    suh = torch.where(torch.rand((k,), generator=gen) > 0.5, 1.0, -1.0).to(
        dtype=torch.float16, device=device
    )
    svh = (torch.randn((n,), generator=gen) * 0.05).to(dtype=torch.float16, device=device)
    return EXL3TrellisWeight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        bits=bits,
        in_features=k,
        out_features=n,
        codebook="mul1",
    )


@pytest.mark.parametrize("bits", [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6])
def test_sm8x_exl3_mul1_dequant_to_f16_all_bitrates_parity(bits: int | float):
    """Verify EXL3Mul1DequantToF16Kernel matches small-M fused GEMV across all MUL1 bitrates."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        TrellisProjection,
        release_exl3_session_state,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dequant_gemm import (
        compile_exl3_mul1_dequant_to_f16,
        run_exl3_mul1_dequant_to_f16,
    )
    from hyperflare_ampere_ada_recipes.components.hadamard import had_r_128

    device = torch.device("cuda:0")
    k, n, m = 256, 256, 8
    w = _make_dense_weight(torch, k=k, n=n, bits=bits, device=device, seed=100 + int(bits * 10))
    gen = torch.Generator(device="cpu").manual_seed(200 + int(bits * 10))
    x = torch.randn((m, k), dtype=torch.bfloat16, generator=gen).to(device)
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    session = PreparationSession()
    try:
        proj_ref = TrellisProjection(x, w, out_ref, session=session, name="ref_small_m")
        assert proj_ref._use_small_m
        proj_ref._finalize()
        proj_ref(x, output=out_ref)

        w_nk = torch.empty((n, k), dtype=torch.float16, device=device)
        compiled = compile_exl3_mul1_dequant_to_f16(
            size_k=k, size_n=n, bits=bits, device_index=0
        )
        run_exl3_mul1_dequant_to_f16(w.trellis, w_nk, compiled=compiled)

        x_rot = torch.empty((m, k), dtype=torch.float16, device=device)
        gemm_out = torch.empty((m, n), dtype=torch.float16, device=device)
        out_dq = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        had_r_128(x, x_rot, w.suh, None, 1.0)
        torch.mm(x_rot, w_nk.t(), out=gemm_out)
        had_r_128(gemm_out, out_dq, None, w.svh, 1.0)
        torch.cuda.synchronize(device)

        cos = torch.nn.functional.cosine_similarity(
            out_ref.float().reshape(-1), out_dq.float().reshape(-1), dim=0
        ).item()
        rel_l2 = (out_ref.float() - out_dq.float()).norm().item() / max(
            out_ref.float().norm().item(), 1e-6
        )
        max_diff = (out_ref.float() - out_dq.float()).abs().max().item()
        assert cos > 0.9999 and rel_l2 < 0.01, f"bits={bits}: cos={cos}, rel_l2={rel_l2}, max_diff={max_diff}"
    finally:
        release_exl3_session_state(session)


def test_sm8x_trellis_projection_dequant_cublas_cuda_graph_and_strided():
    """Verify TrellisProjection large-M dequant+cuBLAS path parity, CUDA graph, and strided output."""
    torch = _require_sm8x_cuda()
    from b12x.preparation import PreparationSession

    from hyperflare_ampere_ada_recipes.components.exl3 import (
        TrellisProjection,
        exl3_disposable_tensors,
        release_exl3_session_state,
    )

    device = torch.device("cuda:0")
    k, n, m, bits = 2560, 640, 256, 5
    w = _make_dense_weight(torch, k=k, n=n, bits=bits, device=device, seed=303)
    gen = torch.Generator(device="cpu").manual_seed(304)
    x = torch.randn((m, k), dtype=torch.bfloat16, generator=gen).to(device)
    out_contig = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_wide = torch.empty((m, 2 * n), dtype=torch.bfloat16, device=device)
    out_strided = out_wide[:, :n]

    session = PreparationSession()
    try:
        proj = TrellisProjection(x, w, out_contig, session=session, name="dq_contig")
        proj_strided = TrellisProjection(
            x, w, out_strided, session=session, name="dq_strided"
        )
        assert proj._use_dequant_gemm
        assert proj_strided._use_dequant_gemm
        proj._finalize()
        proj_strided._finalize()

        # Pool's dequant_f16 buffer must be exposed in exl3_disposable_tensors.
        disposable_ptrs = {t.untyped_storage().data_ptr() for t in exl3_disposable_tensors(session)}
        assert proj._pool.dequant_f16 is not None
        assert proj._pool.dequant_f16.untyped_storage().data_ptr() in disposable_ptrs

        # Compare first 8 rows against small-M reference.
        out_ref8 = torch.empty((8, n), dtype=torch.bfloat16, device=device)
        proj_ref8 = TrellisProjection(x[:8], w, out_ref8, session=session, name="ref8")
        proj_ref8._finalize()
        proj_ref8(x[:8], output=out_ref8)

        # Warmup + CUDA graph capture + replay for both contiguous and strided outputs.
        proj(x, output=out_contig)
        proj_strided(x, output=out_strided)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            proj(x, output=out_contig)
            proj_strided(x, output=out_strided)

        out_contig.fill_(float("nan"))
        out_strided.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)

        assert torch.equal(out_contig, out_strided)
        cos = torch.nn.functional.cosine_similarity(
            out_ref8.float().reshape(-1), out_contig[:8].float().reshape(-1), dim=0
        ).item()
        rel_l2 = (out_ref8.float() - out_contig[:8].float()).norm().item() / max(
            out_ref8.float().norm().item(), 1e-6
        )
        assert cos > 0.9999 and rel_l2 < 0.01, (
            f"TrellisProjection dequant+cuBLAS vs small-M ref cos={cos}, rel_l2={rel_l2}"
        )
    finally:
        release_exl3_session_state(session)
