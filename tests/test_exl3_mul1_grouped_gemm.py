# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM8x CUDA parity and CUDA-graph tests for all-bitrate EXL3Mul1GroupedGemmKernel."""

from __future__ import annotations

import os
import pytest


def _require_sm8x_cuda():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run SM8x CUDA tests")
    torch = pytest.importorskip("torch")

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cc = torch.cuda.get_device_capability(0)
    if cc[:2] not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip(f"SM8x CUDA device required, got sm_{cc[0]}{cc[1]}")
    return torch


@pytest.mark.parametrize("bits", [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6])
def test_sm8x_exl3_mul1_grouped_gemm_all_bitrates_parity(bits):
    """Verify FP16-accum BM=32 EXL3Mul1GroupedGemmKernel matches FP32 dequant ref on all 9 MUL1 bitrates."""
    torch = _require_sm8x_cuda()
    from b12x.moe._shared.kernels.w4a16.kernel.execution import pack_topk_routes_by_expert
    from hyperflare_ampere_ada_recipes.components.exl3_1bit_grouped_gemm import (
        compile_exl3_mul1_grouped_gemm,
        run_exl3_mul1_grouped_gemm,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dequant_gemm import (
        compile_exl3_mul1_dequant_to_f16,
        run_exl3_mul1_dequant_to_f16,
    )

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(1000 + int(round(bits * 10)))
    num_experts, size_k, size_n = 16, 256, 256
    half_bits = int(round(bits * 2))

    # Mix sparse tail blocks (1..31 rows) and multi-block dense experts (33..70 rows)
    # to exercise per-8-row dead M-group skipping and multi-block routing.
    route_list: list[int] = []
    for e in range(num_experts):
        count = (e * 5) % 70 + 1
        route_list.extend([e] * count)
    tk = len(route_list)
    ids = torch.tensor(route_list, dtype=torch.int32, device=dev).view(tk, 1)

    a = (torch.randn((tk, size_k), dtype=torch.float16, generator=gen) * 0.1).to(dev).contiguous()
    b = (
        torch.randint(
            -32768,
            32767,
            (num_experts, size_k // 16, size_n // 16, 8 * half_bits),
            dtype=torch.int16,
            generator=gen,
        )
        .to(dev)
        .contiguous()
    )

    max_m_blocks = (tk + 31) // 32 + num_experts
    sorted_idx = torch.empty(max_m_blocks * 32, dtype=torch.int32, device=dev)
    expert_ids = torch.empty(max_m_blocks, dtype=torch.int32, device=dev)
    num_post = torch.empty(1, dtype=torch.int32, device=dev)
    expert_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=dev)
    expert_counts = torch.empty(num_experts, dtype=torch.int32, device=dev)
    pack_topk_routes_by_expert(
        ids,
        32,
        num_experts,
        packed_route_indices=sorted_idx,
        block_expert_ids=expert_ids,
        packed_route_count=num_post,
        expert_offsets=expert_offsets,
        expert_counts=expert_counts,
    )

    c = torch.zeros((tk, size_n), dtype=torch.float16, device=dev)
    compiled = compile_exl3_mul1_grouped_gemm(
        size_k=size_k,
        size_n=size_n,
        num_experts=num_experts,
        max_m_blocks=max_m_blocks,
        bits=bits,
        device_index=0,
    )
    run_exl3_mul1_grouped_gemm(
        a=a,
        b_trellis=b,
        c=c,
        sorted_idx=sorted_idx,
        expert_ids=expert_ids,
        num_post=num_post,
        compiled=compiled,
    )
    torch.cuda.synchronize(dev)

    dq_comp = compile_exl3_mul1_dequant_to_f16(
        size_k=size_k, size_n=size_n, bits=bits, device_index=0
    )
    w_nk = torch.empty((size_n, size_k), dtype=torch.float16, device=dev)
    cos_min = 1.0
    rel_l2_max = 0.0
    for e in range(num_experts):
        rows_e = (ids[:, 0] == e).nonzero(as_tuple=False).squeeze(-1)
        run_exl3_mul1_dequant_to_f16(trellis=b[e], out_nk=w_nk, compiled=dq_comp)
        ref = a[rows_e].float() @ w_nk.float().t()
        got = c[rows_e].float()
        cos = torch.nn.functional.cosine_similarity(
            ref.reshape(1, -1), got.reshape(1, -1)
        ).item()
        rel_l2 = (ref - got).norm().item() / max(ref.norm().item(), 1e-6)
        cos_min = min(cos_min, cos)
        rel_l2_max = max(rel_l2_max, rel_l2)
    assert cos_min > 0.9995, f"bits={bits}: cos_min={cos_min}"
    assert rel_l2_max < 0.02, f"bits={bits}: rel_l2_max={rel_l2_max}"


def test_sm8x_exl3_mul1_grouped_gemm_cuda_graph_qwen38_shape():
    """Verify CUDA graph capture/replay on Qwen3.8-Flash-Next 1.5-bit (2560->640) shape."""
    torch = _require_sm8x_cuda()
    from b12x.moe._shared.kernels.w4a16.kernel.execution import pack_topk_routes_by_expert
    from hyperflare_ampere_ada_recipes.components.exl3_1bit_grouped_gemm import (
        compile_exl3_mul1_grouped_gemm,
        run_exl3_mul1_grouped_gemm,
    )

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(2026)
    num_experts, size_k, size_n, tk = 32, 2560, 640, 1024
    bits = 1.5
    half_bits = 3
    a = (torch.randn((tk, size_k), dtype=torch.float16, generator=gen) * 0.1).to(dev).contiguous()
    b = (
        torch.randint(
            -32768, 32767, (num_experts, size_k // 16, size_n // 16, 8 * half_bits),
            dtype=torch.int16, generator=gen,
        )
        .to(dev)
        .contiguous()
    )
    ids = torch.randint(0, num_experts, (tk, 1), dtype=torch.int32, generator=gen).to(dev)
    max_m_blocks = (tk + 31) // 32 + num_experts
    sorted_idx = torch.empty(max_m_blocks * 32, dtype=torch.int32, device=dev)
    expert_ids = torch.empty(max_m_blocks, dtype=torch.int32, device=dev)
    num_post = torch.empty(1, dtype=torch.int32, device=dev)
    expert_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=dev)
    expert_counts = torch.empty(num_experts, dtype=torch.int32, device=dev)
    pack_topk_routes_by_expert(
        ids, 32, num_experts,
        packed_route_indices=sorted_idx, block_expert_ids=expert_ids,
        packed_route_count=num_post, expert_offsets=expert_offsets, expert_counts=expert_counts,
    )
    compiled = compile_exl3_mul1_grouped_gemm(size_k, size_n, num_experts, max_m_blocks, bits, 0)
    c_eager = torch.zeros((tk, size_n), dtype=torch.float16, device=dev)
    c_graph = torch.zeros((tk, size_n), dtype=torch.float16, device=dev)
    run_exl3_mul1_grouped_gemm(
        a=a, b_trellis=b, c=c_eager, sorted_idx=sorted_idx,
        expert_ids=expert_ids, num_post=num_post, compiled=compiled,
    )
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_exl3_mul1_grouped_gemm(
            a=a, b_trellis=b, c=c_graph, sorted_idx=sorted_idx,
            expert_ids=expert_ids, num_post=num_post, compiled=compiled,
        )
    c_graph.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(c_eager, c_graph)


def test_sm8x_exl3_mul1_grouped_gemm_zero_active_blocks():
    """Verify num_post == 0 leaves output untouched without out-of-bounds accesses."""
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.exl3_1bit_grouped_gemm import (
        compile_exl3_mul1_grouped_gemm,
        run_exl3_mul1_grouped_gemm,
    )

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(3031)
    num_experts, size_k, size_n, tk = 8, 256, 256, 64
    max_m_blocks = 16
    a = torch.randn((tk, size_k), dtype=torch.float16, generator=gen).to(dev).contiguous()
    b = (
        torch.randint(
            -32768, 32767, (num_experts, size_k // 16, size_n // 16, 16),
            dtype=torch.int16, generator=gen,
        )
        .to(dev)
        .contiguous()
    )
    sorted_idx = torch.full((max_m_blocks * 32,), -1, dtype=torch.int32, device=dev)
    expert_ids = torch.full((max_m_blocks,), -1, dtype=torch.int32, device=dev)
    num_post = torch.zeros((1,), dtype=torch.int32, device=dev)
    sentinel = torch.full((tk, size_n), 3.25, dtype=torch.float16, device=dev)
    c = sentinel.clone()

    compiled = compile_exl3_mul1_grouped_gemm(size_k, size_n, num_experts, max_m_blocks, 1, 0)
    run_exl3_mul1_grouped_gemm(
        a=a, b_trellis=b, c=c, sorted_idx=sorted_idx,
        expert_ids=expert_ids, num_post=num_post, compiled=compiled,
    )
    torch.cuda.synchronize(dev)
    assert torch.equal(c, sentinel)

    # Also exercise active blocks with expert_id < 0 (block 0) and valid_mask == 0 (block 1).
    num_post_active = torch.tensor([64], dtype=torch.int32, device=dev)
    expert_ids_mixed = torch.full((max_m_blocks,), -1, dtype=torch.int32, device=dev)
    expert_ids_mixed[1] = 0
    run_exl3_mul1_grouped_gemm(
        a=a, b_trellis=b, c=c, sorted_idx=sorted_idx,
        expert_ids=expert_ids_mixed, num_post=num_post_active, compiled=compiled,
    )
    torch.cuda.synchronize(dev)
    assert torch.equal(c, sentinel)


def test_sm8x_exl3_mul1_grouped_gemm_grid_stride_over_65535():
    """Verify the max_m_blocks > 65535 grid-stride while-loop path compiles and matches parity."""
    torch = _require_sm8x_cuda()
    from hyperflare_ampere_ada_recipes.components.exl3_1bit_grouped_gemm import (
        compile_exl3_mul1_grouped_gemm,
        run_exl3_mul1_grouped_gemm,
    )
    from hyperflare_ampere_ada_recipes.components.exl3_dequant_gemm import (
        compile_exl3_mul1_dequant_to_f16,
        run_exl3_mul1_dequant_to_f16,
    )

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(4041)
    num_experts, size_k, size_n, tk = 4, 128, 128, 32
    max_m_blocks = 65540
    a = (torch.randn((tk, size_k), dtype=torch.float16, generator=gen) * 0.1).to(dev).contiguous()
    b = (
        torch.randint(
            -32768, 32767, (num_experts, size_k // 16, size_n // 16, 16),
            dtype=torch.int16, generator=gen,
        )
        .to(dev)
        .contiguous()
    )
    sorted_idx = torch.full((max_m_blocks * 32,), -1, dtype=torch.int32, device=dev)
    expert_ids = torch.full((max_m_blocks,), -1, dtype=torch.int32, device=dev)
    # Place active block at index 65537 (executed only on the 2nd iteration of the grid-stride loop).
    target_blk = 65537
    sorted_idx[target_blk * 32 : target_blk * 32 + tk] = torch.arange(tk, dtype=torch.int32, device=dev)
    expert_ids[target_blk] = 2
    num_post = torch.tensor([(target_blk + 1) * 32], dtype=torch.int32, device=dev)

    c = torch.full((tk, size_n), float("nan"), dtype=torch.float16, device=dev)
    compiled = compile_exl3_mul1_grouped_gemm(size_k, size_n, num_experts, max_m_blocks, 1, 0)
    run_exl3_mul1_grouped_gemm(
        a=a, b_trellis=b, c=c, sorted_idx=sorted_idx,
        expert_ids=expert_ids, num_post=num_post, compiled=compiled,
    )
    torch.cuda.synchronize(dev)

    dq_comp = compile_exl3_mul1_dequant_to_f16(size_k=size_k, size_n=size_n, bits=1, device_index=0)
    w_nk = torch.empty((size_n, size_k), dtype=torch.float16, device=dev)
    run_exl3_mul1_dequant_to_f16(trellis=b[2], out_nk=w_nk, compiled=dq_comp)
    ref = a.float() @ w_nk.float().t()
    got = c.float()
    assert torch.isfinite(got).all()
    cos = torch.nn.functional.cosine_similarity(ref.reshape(1, -1), got.reshape(1, -1)).item()
    rel_l2 = (ref - got).norm().item() / max(ref.norm().item(), 1e-6)
    assert cos > 0.9995 and rel_l2 < 0.02, f"grid_stride>65535: cos={cos}, rel_l2={rel_l2}"
