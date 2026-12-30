# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline declaration, geometry, parameter, contract, and EXL3 byte estimation tests for Qwen3.8."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters


def _sample_qwen38_config() -> dict:
    layer_types = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)
    ]
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "bits": 1.32,
            "head_bits": 5.0,
            "dense_bits": 5.0,
            "mtp_bits": 1.5,
        },
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "layer_types": layer_types,
            "full_attention_interval": 4,
            "head_dim": 256,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "hc_count": 4,
            "hc_lowrank": 320,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 20000000,
            "make_ngram_vocab_size_divisible_by": 128,
            "split_ngram_parts": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "mtp_num_hidden_layers": 1,
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "num_hidden_layers": 1,
                "rope_theta": 10000000,
            },
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        },
    }


def test_qwen38_offline_import_isolation():
    """Verify qwen38 declaration modules and registry import without runtime GPU libraries."""
    code = """
import sys
for blocked in (
    "torch",
    "triton",
    "flashinfer",
    "b12x",
    "cuda",
    "cutlass",
    "humming",
    "humming_kernels",
    "hyperflare_recipes",
):
    sys.modules[blocked] = None

import hyperflare_ampere_ada_recipes.recipes as reg
import hyperflare_ampere_ada_recipes.recipes.qwen38.recipe as q_recipe
import hyperflare_ampere_ada_recipes.recipes.qwen38.exl3 as q_exl3
import hyperflare_ampere_ada_recipes.recipes.qwen38.geometry as q_geom
import hyperflare_ampere_ada_recipes.recipes.qwen38.checkpoint_schema as q_schema

names = [r.name for r in reg.recipes()]
assert "qwen3.8-flash" in names, names
assert q_recipe.RECIPE.name == "qwen3.8-flash"
assert q_recipe.RECIPE.sampling_defaults.temperature == 1.0
assert q_recipe.RECIPE.sampling_defaults.top_p == 0.95
assert q_recipe.RECIPE.sampling_defaults.top_k == 20
assert q_recipe.RECIPE.sampling_defaults.presence_penalty == 0.0
assert "presence_penalty" in q_recipe.RECIPE.sampling_defaults.ranges
assert 1 in q_exl3.EXL3_EXPERT_BITS
assert 7 not in q_exl3.EXL3_DENSE_BITS
assert q_geom.QwenGeometry is not None
assert q_schema.ARCHITECTURE == "Qwen4ExpForConditionalGeneration"
"""
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Offline import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_qwen38_geometry_and_exl3_validation(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.qwen38.exl3 import (
        estimate_qwen38_exl3_bytes,
        validate_qwen38_exl3_config,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.geometry import geometry_for_config

    cfg = _sample_qwen38_config()
    validate_qwen38_exl3_config(cfg)
    geom = geometry_for_config(cfg)
    assert geom.num_hidden_layers == 48
    assert geom.hidden_size == 2560
    assert geom.num_experts == 512
    assert geom.num_experts_per_tok == 10
    assert geom.moe_intermediate_size == 640
    assert geom.hc_count == 4
    assert geom.ple_embed_dim == 2560
    assert len(geom.qsa_layers) == 12
    assert len(geom.gdn_layers) == 36

    bad_cfg = dict(cfg, quantization_config={"quant_method": "exl3", "codebook": "mcg"})
    with pytest.raises(ValueError, match="mul1"):
        validate_qwen38_exl3_config(bad_cfg)

    # Synthetic EXL3 index metadata byte estimation
    tmp = tmp_path / "test_qwen38_exl3_meta"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 25_000_000_000},
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                    "mtp.layers.0.mlp.gate.weight": "model-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    sizes = estimate_qwen38_exl3_bytes(tmp, raw_config=cfg)
    assert sizes.device_bytes > 0
    assert sizes.draft_bytes > 0
    assert sizes.mapped_host_bytes == sizes.embed_bytes
    assert sizes.host_bytes >= sizes.embed_bytes


def test_qwen38_parameters_validation(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.qwen38.recipe import RECIPE, Qwen38Parameters

    gpu86 = SimpleNamespace(capability=(8, 6), total_bytes=24 << 30, integrated=False)
    ctx_ok = ParameterContext(gpus=(gpu86,))
    stats_file = tmp_path / "stats.safetensors"
    stats_file.write_bytes(b"placeholder")

    p = Qwen38Parameters(
        language_model_only=True,
        int8_kv=True,
        exl3_host_cold_experts=100,
        exl3_expert_stats=str(stats_file),
    )
    p.validate(ctx_ok)

    with pytest.raises(UsageError, match="language-model-only"):
        Qwen38Parameters(language_model_only=False).validate(ctx_ok)

    with pytest.raises(UsageError, match="exl3-host-cold-experts"):
        Qwen38Parameters(language_model_only=True, exl3_host_cold_experts=512).validate(ctx_ok)

    with pytest.raises(UsageError, match="exl3-expert-stats"):
        Qwen38Parameters(
            language_model_only=True, exl3_host_cold_experts=0, exl3_expert_stats=str(stats_file)
        ).validate(ctx_ok)

    with pytest.raises(UsageError, match="TP=1"):
        Qwen38Parameters(language_model_only=True).validate(
            ParameterContext(gpus=(gpu86, gpu86))
        )

    # Offline world_size > 1 must fail closed even when gpus=()
    with pytest.raises(UsageError, match="TP=1"):
        Qwen38Parameters(language_model_only=True).validate(
            ParameterContext(gpus=(), world_size=2)
        )

    # MTP-less checkpoint must reject draft_tokens > 0 in validate()
    no_mtp_ckpt = replace(RECIPE.checkpoints[0], draft_bytes=0)
    with pytest.raises(UsageError, match="MTP drafter weights"):
        Qwen38Parameters(
            language_model_only=True,
            speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=64),
        ).validate(ParameterContext(gpus=(gpu86,), checkpoint=no_mtp_ckpt))


def test_qwen38_ignition_cli_hooks(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.qwen38.recipe import (
        RECIPE,
        Qwen38Parameters,
        inspect_replacement,
        usage,
    )

    cfg = _sample_qwen38_config()
    ckpt_dir = tmp_path / "Qwen3.8-Flash-Next-EXL3-Test"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 25_000_000_000},
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                    "mtp.layers.0.mlp.gate.weight": "model-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    base_ckpt = RECIPE.checkpoints[0]
    local_replacement = replace(base_ckpt, repository=str(ckpt_dir))
    replaced = inspect_replacement(ckpt_dir, local_replacement)
    assert replaced.served_model_name == ckpt_dir.name
    assert replaced.device_bytes > 0
    assert replaced.expansion_bytes == 0
    assert replaced.context == 262_144

    hf_replacement = replace(base_ckpt, repository="WynnD/Qwen3.8-Flash-Next-Custom-EXL3")
    replaced_hf = inspect_replacement(ckpt_dir, hf_replacement)
    assert replaced_hf.served_model_name == "Qwen3.8-Flash-Next-Custom-EXL3"

    # usage() reads prepared.memory_report
    rep = usage(SimpleNamespace(memory_report={"pages": 64, "free_device_bytes": 1 << 30}))
    assert len(rep) == 1
    assert rep[0].pages == 64
    assert rep[0].free_bytes == (1 << 30)

    # adjust_weights_bytes + adjust_headroom_bytes + manifest_parameters
    gpu86 = SimpleNamespace(capability=(8, 6), total_bytes=24 << 30, integrated=False)
    ctx = ParameterContext(gpus=(gpu86,), checkpoint=base_ckpt)
    stats_file = tmp_path / "stats.safetensors"
    stats_file.write_bytes(b"expert-stats-payload")
    p = Qwen38Parameters(
        language_model_only=True,
        exl3_host_cold_experts=100,
        exl3_expert_stats=str(stats_file),
    )
    adjusted = p.adjust_weights_bytes(24_800_000_000, ctx)
    assert adjusted < 24_800_000_000
    assert p.adjust_headroom_bytes(2 << 30, ctx) == 384 << 20
    manifest_keys = [k for k, _, _ in p.manifest_parameters(ctx)]
    assert "qwen38.exl3_expert_stats_sha256" in manifest_keys


def test_offline_qwen38_dynamic_lru_parameters_validation(tmp_path: Path):
    from hyperflare_ampere_ada_recipes.recipes.qwen38.recipe import (
        Qwen38Parameters,
        max_lru_tokens,
    )

    ctx = ParameterContext(gpus=(), checkpoint=None)
    stats_file = tmp_path / "stats.safetensors"
    stats_file.write_bytes(b"placeholder")

    p_ok = Qwen38Parameters(
        exl3_dynamic_lru_capacity=320,
        exl3_expert_stats=str(stats_file),
        max_concurrency=2,
    )
    p_ok.validate(ctx)
    assert p_ok.adjust_weights_bytes(24_800_000_000, ctx) < 24_800_000_000

    with pytest.raises(UsageError, match="mutually exclusive"):
        Qwen38Parameters(
            exl3_host_cold_experts=100,
            exl3_dynamic_lru_capacity=412,
        ).validate(ctx)

    with pytest.raises(UsageError, match="must be >="):
        Qwen38Parameters(
            exl3_dynamic_lru_capacity=16,
            max_concurrency=2,
        ).validate(ctx)

    # C=4, draft_tokens=5 produces packed speculative width 12 <= 16 -> min_lru_cap = 120.
    spec5 = SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=64)
    assert max_lru_tokens(4, spec5) == 12
    Qwen38Parameters(
        max_concurrency=4,
        speculation=spec5,
        exl3_dynamic_lru_capacity=120,
    ).validate(ctx)
    with pytest.raises(UsageError, match="must be >= 120"):
        Qwen38Parameters(
            max_concurrency=4,
            speculation=spec5,
            exl3_dynamic_lru_capacity=119,
        ).validate(ctx)


def test_offline_qwen38_rank_costs_exact_layout_and_planning_fit():
    torch = pytest.importorskip("torch")
    from ignition.planning import Gpu, fit

    from hyperflare_ampere_ada_recipes.recipes.qwen38.attention import QSAState
    from hyperflare_ampere_ada_recipes.recipes.qwen38.recipe import RECIPE, Qwen38Parameters
    from hyperflare_ampere_ada_recipes.recipes.qwen38.state import HybridStateLayout

    # Exact state_row_bytes and page_bytes parity with HybridStateLayout and QSAState
    for spec_tokens, int8_kv, draft_tokens in (
        (0, False, 0),
        (0, True, 0),
        (7, False, 5),
        (7, True, 5),
    ):
        layout = HybridStateLayout.build(speculative_tokens=spec_tokens, int8_kv=int8_kv)
        target_qsa = QSAState.allocate(
            pages=1, slots=1, device=torch.device("cpu"), draft_tokens=spec_tokens, int8_kv=int8_kv
        )
        target_page_bytes = (
            target_qsa.main_k_cache.nbytes
            + target_qsa.main_v_cache.nbytes
            + target_qsa.compressed_k_cache.nbytes
        )
        mtp_qsa = QSAState.allocate(
            pages=1, slots=1, device=torch.device("cpu"), draft_tokens=spec_tokens, int8_kv=False
        )
        mtp_page_bytes = (
            mtp_qsa.main_k_cache.nbytes
            + mtp_qsa.main_v_cache.nbytes
            + mtp_qsa.compressed_k_cache.nbytes
        )
        expected_page_bytes = 12 * target_page_bytes + (mtp_page_bytes if draft_tokens > 0 else 0)
        params = Qwen38Parameters(
            prefill_chunk=512,
            max_concurrency=2,
            int8_kv=int8_kv,
            speculation=SpeculationParameters(
                draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=64
            ),
        )
        costs = params.adjust_rank_costs(RECIPE.ranks[1], ParameterContext(gpus=()))
        assert costs.state_row_bytes == layout.row_bytes
        assert costs.page_bytes == expected_page_bytes
        if not int8_kv:
            ref_costs = RECIPE.ranks[1] if draft_tokens > 0 else RECIPE.plain_ranks[1]
            assert costs.state_row_bytes == ref_costs.state_row_bytes
            assert costs.page_bytes == ref_costs.page_bytes

    ckpt = RECIPE.checkpoints[0]
    a100 = Gpu(0, "A100-SXM4-80GB", "gpu-a100", 80 << 30, 79 << 30, (8, 0))
    rtx3090 = Gpu(0, "RTX 3090", "gpu-3090", 24 << 30, 23 << 30, (8, 6))
    l40s = Gpu(0, "L40S", "gpu-l40s", 48 << 30, 47 << 30, (8, 9))

    plan_sm80 = fit(RECIPE, ckpt, (a100,), parameters=RECIPE.parameters)
    assert plan_sm80.world_size == 1 and plan_sm80.pages > 0

    plan_sm89 = fit(RECIPE, ckpt, (l40s,), parameters=RECIPE.parameters)
    assert plan_sm89.world_size == 1 and plan_sm89.pages > 0

    params_sm86 = replace(
        RECIPE.parameters,
        int8_kv=True,
        exl3_dynamic_lru_capacity=320,
    )
    plan_sm86 = fit(RECIPE, ckpt, (rtx3090,), parameters=params_sm86)
    assert plan_sm86.world_size == 1 and plan_sm86.pages > 0


def test_offline_qwen38_dynamic_lru_high_bpw_planning_fit():
    from ignition.planning import Gpu, fit

    from hyperflare_ampere_ada_recipes.recipes.qwen38.recipe import RECIPE, Qwen38Parameters

    ckpt_2bpw = replace(
        RECIPE.checkpoints[0],
        device_bytes=35_530_119_168,
        draft_bytes=662_826_496,
        stored_bytes=63_603_253_924,
    )
    rtx3090 = Gpu(0, "RTX 3090", "gpu-3090", 24 << 30, 23 << 30, (8, 6))
    ctx = ParameterContext(gpus=(rtx3090,), checkpoint=ckpt_2bpw)

    params_2bpw = Qwen38Parameters(
        int8_kv=True,
        exl3_dynamic_lru_capacity=224,
        prefill_chunk=2048,
        max_concurrency=2,
    )
    adjusted = params_2bpw.adjust_weights_bytes(ckpt_2bpw.device_bytes, ctx)
    old_1bit_adjusted = 35_530_119_168 - 46 * 288 * 3 * (2560 * 640 // 8)
    assert adjusted < 20 << 30
    assert (17 << 30) <= adjusted < (18 << 30)
    assert adjusted == 18_448_517_040
    assert adjusted < old_1bit_adjusted

    for int8_kv in (True, False):
        params = Qwen38Parameters(
            int8_kv=int8_kv,
            exl3_dynamic_lru_capacity=224,
            prefill_chunk=2048,
            max_concurrency=2,
        )
        plan = fit(RECIPE, ckpt_2bpw, (rtx3090,), parameters=params)
        assert plan.world_size == 1 and plan.pages > 0

    no_mtp_params = Qwen38Parameters(
        int8_kv=True,
        exl3_dynamic_lru_capacity=224,
        prefill_chunk=2048,
        max_concurrency=2,
        speculation=SpeculationParameters(
            draft_tokens=0, max_draft_tokens=7, token_capacity=64
        ),
    )
    with_mtp_params = replace(
        no_mtp_params,
        speculation=SpeculationParameters(
            draft_tokens=5, max_draft_tokens=7, token_capacity=64
        ),
    )
    adjusted_no_mtp = no_mtp_params.adjust_weights_bytes(ckpt_2bpw.device_bytes, ctx)
    adjusted_with_mtp = with_mtp_params.adjust_weights_bytes(ckpt_2bpw.device_bytes, ctx)
    assert adjusted_no_mtp < adjusted_with_mtp
    assert adjusted_with_mtp - adjusted_no_mtp == ckpt_2bpw.draft_bytes


def test_offline_qwen38_200bpw_checkpoint_registration_and_fit():
    from ignition.planning import Gpu, fit

    from hyperflare_ampere_ada_recipes.recipes.qwen38.recipe import RECIPE, Qwen38Parameters

    ckpt_200 = next(
        c for c in RECIPE.checkpoints if c.alias == "qwen3.8-flash-exl3-2.00bpw"
    )
    assert ckpt_200.repository == "WynnD/Qwen3.8-Flash-Next-exl3-2.00bpw-v3-OPD-QAD"
    assert ckpt_200.revision == "355a1fd31d75bc3ed3356256eefd2930baa10437"
    assert (
        ckpt_200.served_model_name
        == "Qwen3.8-Flash-Next-exl3-2.00bpw-v3-OPD-QAD"
    )
    assert ckpt_200.stored_bytes == 63_603_253_924
    assert ckpt_200.device_bytes == 35_530_119_168
    assert ckpt_200.mapped_host_bytes == 1_271_398_400
    assert ckpt_200.draft_bytes == 662_826_496

    rtx3090 = Gpu(0, "RTX 3090", "gpu-3090", 24 << 30, 23 << 30, (8, 6))
    plan = fit(
        RECIPE,
        ckpt_200,
        (rtx3090,),
        parameters=Qwen38Parameters(
            int8_kv=True,
            exl3_dynamic_lru_capacity=224,
            prefill_chunk=2048,
            max_concurrency=2,
        ),
    )
    assert plan.world_size == 1 and plan.pages > 0


def test_offline_qwen38_contract_template_and_decoder_inputs():
    torch = pytest.importorskip("torch")
    from ignition.preparation.execution import GraphSignature

    from hyperflare_ampere_ada_recipes.recipes.qwen38.bootstrap import _qwen4_template_asset
    from hyperflare_ampere_ada_recipes.recipes.qwen38.contract import prepare as prepare_contract
    from hyperflare_ampere_ada_recipes.recipes.qwen38.decoder_state import DecoderInputs
    from hyperflare_ampere_ada_recipes.recipes.qwen38.state import HybridStatePool

    # Non-power-of-two capacity (6 is in BATCH_CAPACITIES but invalid for Triton SLOTS) must fail.
    with pytest.raises(ValueError, match="power of two"):
        DecoderInputs.allocate(torch.device("cpu"), context=128, tokens=64, capacity=6)

    # Contract preparation with and without draft_lag
    pool = HybridStatePool.allocate(4, torch.device("cpu"), speculative_tokens=7)
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.full((2,), -1, dtype=torch.int64),
        "page_tables": torch.full((2, 2), -1, dtype=torch.int32),
        "draft_page_tables": torch.full((2, 2), -1, dtype=torch.int32),
        "row_slot_ids": torch.full((2,), -1, dtype=torch.int32),
        "row_generations": torch.zeros((2,), dtype=torch.int64),
        "live_rows": torch.zeros((1,), dtype=torch.int32),
        "query_lengths": torch.zeros((2,), dtype=torch.int32),
        "token_ids": torch.full((64,), 248044, dtype=torch.int64),
        "request_state_rows": torch.zeros((2, 8), dtype=torch.int64),
        "sample_enabled": torch.zeros((2,), dtype=torch.int32),
        "prefill_row": torch.full((1,), -1, dtype=torch.int32),
    }
    sigs = {
        "prefill64": GraphSignature(
            "prefill", 1, 64, ("row_slot_ids", "row_generations", "live_rows", "query_lengths", "token_ids", "page_tables", "request_state_rows", "prefill_row", "draft_page_tables"),
            speculation_enabled=True,
        ),
        "decode2": GraphSignature(
            "decode", 2, 1, ("row_slot_ids", "row_generations", "live_rows", "page_tables", "request_state_rows", "sample_enabled"),
            speculation_enabled=False,
        ),
    }
    contract_spec = prepare_contract(
        sigs, buffers, pool, image_slots=0, page_tokens=64, draft_lag=1, embedding_tables=(0,)
    )
    assert contract_spec["vocabulary"] == 248320
    assert len(contract_spec["cache"]["page_tables"]) == 2
    graph_names = {g["graph"] for g in contract_spec["graphs"]}
    assert "prefill64" in graph_names and "decode2" in graph_names

    plain_buffers = {k: v for k, v in buffers.items() if k != "draft_page_tables"}
    plain_sigs = {"decode2": sigs["decode2"]}
    contract_plain = prepare_contract(
        plain_sigs, plain_buffers, pool, image_slots=0, page_tokens=64, draft_lag=None
    )
    assert len(contract_plain["cache"]["page_tables"]) == 1

    # _qwen4_template_asset drops generation tags and inserts two turn markers
    sample_tmpl = (
        b"{{- '<|im_start|>system\\n' -}}{{- '<|im_end|>\\n' -}}"
        b"{%- for message in messages -%}"
        b"{%- generation -%}{{ message.content }}{%- endgeneration -%}"
        b"{%- endfor -%}"
        b"{%- if add_generation_prompt -%}<|im_start|>assistant\\n{%- endif -%}"
    )
    asset = _qwen4_template_asset(sample_tmpl)
    assert "{%- generation -%}" not in asset["text"]
    assert asset["text"].count("{%- mark -%}") == 2
    assert len(asset["sha256"]) == 64

    patch_path = (
        Path(__file__).resolve().parents[1]
        / "hyperflare_ampere_ada_recipes"
        / "recipes"
        / "qwen38"
        / "assets"
        / "chat_template.patch.json"
    )
    patch_meta = json.loads(patch_path.read_text(encoding="utf-8"))
    assert len(patch_meta["insertions"]) == 2

    # Verify production resolve_ple_eos_token_id handles null, empty list, list, and int.
    from hyperflare_ampere_ada_recipes.recipes.qwen38.ple import resolve_ple_eos_token_id

    for raw_eos, expected_eos in ((None, 248044), ([], 248044), ([248046, 248044], 248046), (248044, 248044)):
        assert resolve_ple_eos_token_id({"eos_token_id": raw_eos}) == expected_eos
    assert resolve_ple_eos_token_id({}) == 248044


def test_offline_qwen38_declared_views_includes_gdn_ple_and_hc_gain():
    torch = pytest.importorskip("torch")
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views

    from hyperflare_ampere_ada_recipes.components.hyperconnection import normalization_gain
    from hyperflare_ampere_ada_recipes.recipes.qwen38.decoder import (
        DecoderLayerWeights,
        GDNLayerModule,
        ModelWeights,
        PLELayerModule,
        PLEWeights,
        _GDNNormModule,
        _NormWeightModule,
        _WeightModule,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
    from hyperflare_ampere_ada_recipes.recipes.qwen38.mtp_weights import HyperconnectionModule
    from hyperflare_ampere_ada_recipes.recipes.qwen38.weights import (
        QwenMoeWeights,
        SharedExpertWeights,
    )

    h = 32
    hc = HyperconnectionModule(
        hc_norm=torch.zeros((4 * h,), dtype=torch.float32),
        down=torch.zeros((16, 4 * h), dtype=torch.bfloat16),
        up=torch.zeros((4 * h, 16), dtype=torch.bfloat16),
        inject=torch.zeros((4, 4 * h), dtype=torch.bfloat16),
    )
    gain = normalization_gain(hc)

    gdn_conv = torch.zeros((16, 1, 4), dtype=torch.bfloat16)
    gdn_a_log = torch.zeros((4,), dtype=torch.float32)
    gdn_dt = torch.zeros((4,), dtype=torch.bfloat16)
    gdn_norm = torch.zeros((128,), dtype=torch.bfloat16)
    gdn_mod = GDNLayerModule(
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=128,
        head_v_dim=128,
        conv_dim=16,
        conv1d=_WeightModule(weight=gdn_conv),
        A_log=gdn_a_log,
        dt_bias=gdn_dt,
        norm=_GDNNormModule(weight=gdn_norm),
    )
    moe = QwenMoeWeights(
        router=torch.zeros((4, h), dtype=torch.bfloat16),
        experts=torch.zeros((4, h, h), dtype=torch.bfloat16),
        shared=SharedExpertWeights(
            gate_up=torch.zeros((2 * h, h), dtype=torch.bfloat16),
            down=torch.zeros((h, h), dtype=torch.bfloat16),
            gate=torch.zeros((1, h), dtype=torch.bfloat16),
        ),
    )
    layer0 = DecoderLayerWeights(
        layer_index=0,
        is_qsa=False,
        attn_hc=hc,
        mlp_hc=hc,
        attention={"in_proj_ba": torch.zeros((8, h), dtype=torch.bfloat16)},
        gdn_module=gdn_mod,
        moe=moe,
    )
    ple_conv = torch.zeros((4 * h, 1, 4), dtype=torch.bfloat16)
    ple_nk = torch.zeros((4 * h,), dtype=torch.bfloat16)
    ple_nq = torch.zeros((4 * h,), dtype=torch.bfloat16)
    ple_nc = torch.zeros((4 * h,), dtype=torch.bfloat16)
    ple = PLEWeights(
        module=PLELayerModule(
            hidden_size=h,
            conv1d=_WeightModule(weight=ple_conv),
            norm_key=_NormWeightModule(weight=ple_nk),
            norm_query=_NormWeightModule(weight=ple_nq),
            norm_conv=_NormWeightModule(weight=ple_nc),
        ),
        projections={"key_proj": torch.zeros((4 * h, h), dtype=torch.bfloat16)},
    )
    weights = ModelWeights(
        geometry=QWEN38_GEOMETRY,
        embed_tokens=torch.zeros((16, h), dtype=torch.bfloat16),
        lm_head=torch.zeros((16, h), dtype=torch.bfloat16),
        final_hc=hc,
        layers=(layer0,),
        ple=ple,
    )
    declared = declare_weights(
        {"weights": weights},
        components={
            "embed_tokens": "embedding",
            "lm_head": "head",
            "final_hc": "hyper-connection",
            "ple": "ple",
        },
        layers=("layers",),
    )
    ptrs = {t.data_ptr() for _, _, t, _, _ in declared_views(declared)}
    for required in (gain, gdn_conv, gdn_a_log, gdn_dt, gdn_norm, ple_conv, ple_nk, ple_nq, ple_nc):
        assert required.data_ptr() in ptrs


def test_offline_qwen38_slice_draft_probabilities_contiguous():
    torch = pytest.importorskip("torch")
    from ignition.components.capacity import parallel_speculative_shapes

    from hyperflare_ampere_ada_recipes.recipes.qwen38.speculative_model import (
        slice_draft_probabilities,
    )

    backing = torch.zeros((4, 7, 256), dtype=torch.float32)
    backing_ptr = backing.untyped_storage().data_ptr()

    cases = [(1, 1), (2, 1), (1, 2), (1, 4), (1, 6), (2, 4), (2, 6)]
    cases.extend(
        (b, min(w, packed))
        for b, w, packed in parallel_speculative_shapes(2, (1, 6), 64, 8)
    )

    for b, ew in cases:
        view = slice_draft_probabilities(backing, b, ew)
        assert view.shape == (b, max(1, ew - 1), 256)
        assert view.is_contiguous()
        assert view.untyped_storage().data_ptr() == backing_ptr
        verify_slice = view[:, : ew - 1]
        assert verify_slice.shape == (b, ew - 1, 256)
        assert verify_slice.is_contiguous()

    with pytest.raises(ValueError):
        slice_draft_probabilities(backing, 8, 6)
    with pytest.raises(ValueError):
        slice_draft_probabilities(backing.transpose(0, 1), 1, 2)


def test_offline_recurrent_and_hc_benchmark_producers():
    torch = pytest.importorskip("torch")
    from hyperflare_ampere_ada_recipes.components.hyperconnection import (
        _HyperconnectionBenchmarkInputs,
    )
    from hyperflare_ampere_ada_recipes.components.recurrent import (
        BenchmarkStateArena,
        RecurrentBenchmarkInputs,
        _benchmark_state_key,
    )
    from hyperflare_ampere_ada_recipes.recipes.qwen38.state import HybridStatePool

    pool = HybridStatePool.allocate(8, torch.device("cpu"), speculative_tokens=7)
    assert _benchmark_state_key(pool.gdn[0].convolution) == _benchmark_state_key(
        pool.gdn[0].recurrent
    )
    arena = BenchmarkStateArena(
        pool.gdn[0].recurrent, storage=pool.backing, backed_slots=5
    )
    assert arena.allocated_nbytes == 0
    assert arena.borrowed_nbytes == pool.backing.nbytes

    q_dim = 16 * 128
    value_dim = 48 * 128
    qkv = torch.zeros(
        (64, 2 * q_dim + value_dim), dtype=torch.bfloat16
    )
    q = qkv[:, :q_dim].view(64, 16, 128)
    k = qkv[:, q_dim : 2 * q_dim].view(64, 16, 128)
    v = qkv[:, 2 * q_dim :].view(64, 48, 128)
    args = {
        "q": q,
        "k": k,
        "v": v,
        "a": torch.zeros((64, 48), dtype=torch.bfloat16),
        "b": torch.zeros((64, 48), dtype=torch.bfloat16),
        "A_log": torch.zeros((48,), dtype=torch.float32),
        "dt_bias": torch.zeros((48,), dtype=torch.bfloat16),
        "recurrent_state": pool.gdn[0].recurrent,
        "cu_seqlens": torch.zeros((2,), dtype=torch.int32),
        "initial_state_indices": torch.zeros((1,), dtype=torch.int64),
        "final_state_indices": torch.zeros((1,), dtype=torch.int64),
        "checkpoint_state_indices": torch.zeros((1,), dtype=torch.int64),
        "checkpoint_offsets": torch.zeros((1,), dtype=torch.int32),
        "num_seqs": torch.zeros((1,), dtype=torch.int32),
        "num_tokens": torch.zeros((1,), dtype=torch.int32),
        "output": torch.zeros((64, 48, 128), dtype=torch.bfloat16),
    }
    pool.backing[5:].fill_(0x5A)
    inputs = RecurrentBenchmarkInputs(args, mode="prefill", arena=arena)
    assert len(inputs.producers) == 2
    inputs.reset()
    inputs.producers[0]()
    inputs.producers[1]()
    for tensor in (
        inputs.args["q"],
        inputs.args["k"],
        inputs.args["v"],
        inputs.args["a"],
        inputs.args["b"],
    ):
        assert torch.isfinite(tensor).all()
        assert tensor.count_nonzero() > 0
    assert pool.backing[5:].eq(0x5A).all()
    with pytest.raises(ValueError, match="benchmark state pool cannot hold"):
        small_arena = BenchmarkStateArena(
            pool.gdn[0].recurrent, storage=pool.backing, backed_slots=2
        )
        RecurrentBenchmarkInputs(args, mode="prefill", arena=small_arena)

    tokens, hidden, streams, lowrank = 4, 16, 4, 8
    residual_width = streams * hidden
    weight = torch.linspace(0.5, 1.5, residual_width, dtype=torch.float32)
    hc_cases = {
        "grouped_rmsnorm": (
            (
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
                weight,
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
            ),
            1,
            (0,),
        ),
        "scaled_silu": (
            (
                torch.zeros((tokens, lowrank), dtype=torch.bfloat16),
                torch.zeros((tokens, lowrank), dtype=torch.bfloat16),
            ),
            None,
            (0,),
        ),
        "combine": (
            (
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
                torch.zeros((tokens, hidden), dtype=torch.bfloat16),
                torch.zeros((tokens, 4), dtype=torch.bfloat16),
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
            ),
            None,
            (0, 1, 2),
        ),
        "combine_norm": (
            (
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
                torch.zeros((tokens, hidden), dtype=torch.bfloat16),
                torch.zeros((tokens, 4), dtype=torch.bfloat16),
                weight,
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
                torch.zeros((tokens, residual_width), dtype=torch.bfloat16),
            ),
            3,
            (0, 1, 2),
        ),
    }
    for operation, (arguments, weight_index, input_indices) in hc_cases.items():
        fixture = _HyperconnectionBenchmarkInputs(operation, arguments)
        fixture.produce()
        for index in input_indices:
            target = fixture.arguments[index]
            assert torch.isfinite(target).all()
            assert target.count_nonzero() > 0
        if weight_index is not None:
            assert fixture.arguments[weight_index] is arguments[weight_index]
        for output in (
            fixture.output if isinstance(fixture.output, tuple) else (fixture.output,)
        ):
            assert not output.count_nonzero()
