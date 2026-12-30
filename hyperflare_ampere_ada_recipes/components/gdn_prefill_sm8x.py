# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM86/SM89 CuTe-DSL chunked WY Gated Delta Net (GDN) prefill.

Implements the three-stage chunk-16 scalar-decay delta-rule prefill pipeline
(``_PrologueKernel``, ``_PrepareKernel``, ``_RecurrenceKernel``) in
SM80-compatible PTX for Ampere and Ada GPUs against stock
``flashinfer``/``b12x``:

- ``_PrologueKernel`` (1 CTA): builds banded 16-token tile tables and window
  boundaries from device ``cu_seqlens`` and ``num_seqs`` with zero host sync.
- ``_PrepareKernel`` (grid ``(heads, window_tiles)``): L2-normalizes 16-token
  Q/K tiles in FP32, computes scalar decay and post-sigmoid beta in FP32,
  evaluates ``K @ K^T`` and ``Q @ K^T`` on BF16 Tensor Cores, and computes
  the exact FP32 block-16 triangular inverse ``(I + L)^{-1}``.
- ``_RecurrenceKernel`` (grid ``(heads * (128 // v_split), recurrence_rows)``):
  walks each sequence's chunk tiles with FP32 master state ``S [128, 128]``
  and BF16 shadow resident in registers, streaming prepared records and V
  tiles through a multi-stage ``cp.async.cg`` + SM80 ``mbarrier`` shared-memory
  pipeline and transposing BF16 outputs via scalar shared stores.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import (
    atomic_add_shared_i32,
    ld_shared_f32,
    ld_shared_v4_f32,
    st_shared_u32,
    st_shared_v4_f32,
)
from b12x._lib.intrinsics.memory import (
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    Plan,
    TuningContract,
)
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence._shared.delta_prefill.contract import HEAD_DIM
from b12x.sequence._shared.delta_prefill.preparation import (
    _PARAMETER_FIELDS,
    invocation_from_tensors,
)
from b12x.sequence._shared.delta_prefill.workspace import (
    WorkspaceRecord as REC,
    recurrence_shared_bytes,
)
from b12x.sequence.gdn_prefill._impl import (
    Binding,
    Caps,
    _Layout,
    _bind,
    _check_run_scalars,
    _materialize_layout,
    _query,
    staging_memory,
)
from b12x.sequence.gdn_prefill._tuning import (
    BACKEND,
    CHUNK_TOKENS,
    K_SPLIT_CHOICES,
    SEGMENT_CHOICES,
    STAGE_CHOICES,
    V_SPLIT_CHOICES,
    GdnPrefillConfig,
    GdnPrefillQuery,
    WorkspaceRecord,
    _KEY_FIELDS,
    _encode_query,
    _validate_query,
    default_window_tiles,
    tiles_capacity,
)

COMPONENT_ID = "sequence.gdn_prefill_sm8x"

_HEAD_DIM = HEAD_DIM
_CHUNK = CHUNK_TOKENS
_PROLOGUE_THREADS = 256
_PREPARE_THREADS = 128
_LOG2E = 1.4426950408889634
_V_PREFETCH_TILES = 6
_CONVERGENCE_TOKENS = 128

DEFAULT_WINDOW_BYTES_BUDGET = 36 << 20
SM86_WINDOW_BYTES_BUDGET = 4 << 20

_PROLOGUE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_PREPARE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_RECURRENCE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_PROLOGUE_CACHE)
register_program_cache(_PREPARE_CACHE)
register_program_cache(_RECURRENCE_CACHE)


_SM80_SHARED_MEMORY_LIMIT = 166_912
_SM86_SM89_SHARED_MEMORY_LIMIT = 101_376


def _sm8x_shared_memory_limit(device: DeviceIdentity | None) -> int:
    if device is not None and device.compute_capability == (8, 0):
        return _SM80_SHARED_MEMORY_LIMIT
    return _SM86_SM89_SHARED_MEMORY_LIMIT


def _default_config_sm8x(
    query: GdnPrefillQuery,
    device: DeviceIdentity | None,
) -> GdnPrefillConfig:
    """Default SM80/SM86/SM89 sequential GDN prefill configuration.

    Measured on SM86 (RTX 3090, 82 SMs, Qwen3.8-Flash-Next T=512 KH=16 VH=48): ``v_split=128,
    k_split=1, stages=3`` with a single window covering the 512-token chunk
    achieves 133.7 us/layer (4.81 ms across 36 layers) by running 48 CTAs in
    one wave with zero prepared-tile re-reads and zero mid-sequence FP32 state
    spills. Window tiles are capped by a 36 MiB workspace budget so very large
    planned token capacities stay bounded.
    """
    smem_limit = _sm8x_shared_memory_limit(device)
    window_tiles = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=DEFAULT_WINDOW_BYTES_BUDGET,
    )
    v_split = 128 if query.heads >= 32 else 64
    stages = (
        3
        if recurrence_shared_bytes(v_split, 1, 3, window_tiles) <= smem_limit
        else 2
    )
    return GdnPrefillConfig(
        backend=BACKEND,
        v_split=v_split,
        k_split=1,
        stages=stages,
        window_tiles=window_tiles,
        algorithm="sequential",
        segment_tokens=256,
    )


def _prologue_shared_bytes(max_seqs: int, tiles_cap: int) -> int:
    def _a16(n: int) -> int:
        return (n + 15) & ~15

    band_entries = int(tiles_cap) + 2
    return (
        _a16(4 * int(max_seqs))
        + 4 * _a16(4 * band_entries)
        + _a16(4 * (_PROLOGUE_THREADS + 1))
    )


def _validate_query_sm8x(
    query: GdnPrefillQuery,
    device: DeviceIdentity | None,
) -> None:
    _validate_query(query, device)
    if query.intermediate_dtype != "bfloat16":
        raise ValueError(
            "SM8x GDN prefill requires intermediate_dtype='bfloat16', "
            f"got {query.intermediate_dtype!r}"
        )
    smem_limit = _sm8x_shared_memory_limit(device)
    prologue_smem = _prologue_shared_bytes(
        query.max_seqs, tiles_capacity(query.max_tokens, query.max_seqs)
    )
    if prologue_smem > smem_limit:
        raise ValueError(
            f"SM8x GDN prefill prologue SMEM ({prologue_smem} B) exceeds device "
            f"opt-in limit ({smem_limit} B) for max_tokens={query.max_tokens}, "
            f"max_seqs={query.max_seqs}"
        )


def _validate_config_sm8x(
    query: GdnPrefillQuery,
    config: GdnPrefillConfig,
    device: DeviceIdentity | None,
) -> None:
    if config.algorithm != "sequential":
        raise ValueError(
            f"SM8x GDN prefill supports only algorithm='sequential', got {config.algorithm!r}"
        )
    if query.recurrence_policy == "sequential_k1" and config.k_split != 1:
        raise ValueError(
            "recurrence_policy='sequential_k1' requires sequential algorithm and k_split=1"
        )
    if config.backend != BACKEND:
        raise ValueError(f"unsupported sequence.gdn_prefill backend {config.backend!r}")
    if config.v_split not in V_SPLIT_CHOICES:
        raise ValueError(
            f"unsupported sequence.gdn_prefill v_split {config.v_split!r}; expected one of {V_SPLIT_CHOICES}"
        )
    if config.k_split not in K_SPLIT_CHOICES:
        raise ValueError(
            f"unsupported sequence.gdn_prefill k_split {config.k_split!r}; expected one of {K_SPLIT_CHOICES}"
        )
    if config.stages not in STAGE_CHOICES:
        raise ValueError(
            f"unsupported sequence.gdn_prefill stages {config.stages!r}; expected one of {STAGE_CHOICES}"
        )
    if 2 * config.v_split * config.k_split + 32 > 1024:
        raise ValueError("sequence.gdn_prefill v_split x k_split exceeds the thread limit")
    if isinstance(config.window_tiles, bool) or int(config.window_tiles) < 1:
        raise ValueError("sequence.gdn_prefill window_tiles must be a positive integer")
    if config.segment_tokens not in SEGMENT_CHOICES:
        raise ValueError(f"segment_tokens must be one of {SEGMENT_CHOICES}")
    smem_limit = _sm8x_shared_memory_limit(device)
    needed = recurrence_shared_bytes(
        config.v_split,
        config.k_split,
        config.stages,
        config.window_tiles,
    )
    if needed > smem_limit:
        arch = (
            f"SM{device.compute_capability[0]}{device.compute_capability[1]}"
            if device is not None
            else "SM86/SM89"
        )
        raise ValueError(
            f"SM8x GDN prefill recurrence requires {needed} shared-memory bytes; "
            f"{arch} permits {smem_limit}"
        )


def _window_tiles_candidates_sm8x(
    query: GdnPrefillQuery,
    device: DeviceIdentity | None,
) -> tuple[int, ...]:
    smem_limit = _sm8x_shared_memory_limit(device)
    capacity = tiles_capacity(query.max_tokens, query.max_seqs)
    default = _default_config_sm8x(query, device)
    candidates = {
        capacity,
        -(-capacity // 2),
        -(-capacity // 4),
        default.window_tiles,
        default_window_tiles(
            query.heads,
            query.max_tokens,
            query.max_seqs,
            window_bytes_budget=SM86_WINDOW_BYTES_BUDGET,
        ),
    }
    legal = tuple(
        sorted(
            window
            for window in candidates
            if 1 <= window <= capacity
            and recurrence_shared_bytes(min(V_SPLIT_CHOICES), 1, 2, window) <= smem_limit
        )
    )
    return legal or (default.window_tiles,)


def _tuning_parameters_sm8x(
    query: GdnPrefillQuery,
    device: DeviceIdentity | None,
):
    return {
        "backend": (BACKEND,),
        "algorithm": ("sequential",),
        "v_split": V_SPLIT_CHOICES,
        "k_split": (1,) if query.recurrence_policy == "sequential_k1" else K_SPLIT_CHOICES,
        "stages": (2, 3),
        "segment_tokens": (256,),
        "window_tiles": _window_tiles_candidates_sm8x(query, device),
    }


TUNING = TuningContract(
    component_id=COMPONENT_ID,
    query_schema_version=24,
    config_schema_version=22,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset(
        {
            "backend",
            "v_split",
            "k_split",
            "stages",
            "window_tiles",
            "algorithm",
            "segment_tokens",
        }
    ),
    encode_query=_encode_query,
    encode_config=GdnPrefillConfig.to_dict,
    decode_config=GdnPrefillConfig.from_config,
    validate_query=_validate_query_sm8x,
    validate_config=_validate_config_sm8x,
    default_config=_default_config_sm8x,
    knobs=(
        Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="algorithm", values=("sequential",), binding=ParameterBinding.COMPILE),
        Knob(name="v_split", values=V_SPLIT_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="k_split", values=K_SPLIT_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="stages", values=STAGE_CHOICES, binding=ParameterBinding.COMPILE),
        Knob(name="segment_tokens", values=(256,), binding=ParameterBinding.COMPILE),
        Knob(name="window_tiles", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=1,
    parameters=_tuning_parameters_sm8x,
)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _ld_global_cs_v2_f32(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Load two contiguous FP32 state elements with cache-streaming priority."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_v2_f32(addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None):
    """Store two contiguous FP32 state elements with cache-streaming priority."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cs_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Scalar fallback for cache-streaming FP32 state loads on 4-byte-aligned addresses."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_v2_f32(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Load two contiguous FP32 state elements with default L2 caching."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
    """Scalar fallback for cache-streaming FP32 state stores on 4-byte-aligned addresses."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_bits(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def _exp2_approx_ftz_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    """Approximate base-two exponential with subnormal results flushed to zero."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_16_zfill(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    """16-byte ``cp.async.cg`` that zero-fills the bytes past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v2_f32(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive fp32 values from a shared-memory byte address."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack a bf16x2 register into (low element, high element) fp32 values."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_bf16(smem_addr: Int32, value: BFloat16, *, loc=None, ip=None):
    """Store one BF16 to shared memory at a 32-bit byte address."""
    bits = llvm.bitcast(
        T.i16(), BFloat16(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), bits],
        "st.shared.b16 [$0], $1;",
        "r,h",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_init_sm80(mbar_addr: Int32, count: Int32, *, loc=None, ip=None):
    """SM80+ ``mbarrier.init.shared.b64``."""
    llvm.inline_asm(
        None,
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared.b64 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_arrive_sm80(mbar_addr: Int32, *, loc=None, ip=None):
    """SM80+ ``mbarrier.arrive.shared.b64``."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 state; mbarrier.arrive.shared.b64 state, [$0]; }",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_test_wait_sm80(
    mbar_addr: Int32, phase: Int32, *, loc=None, ip=None
) -> Int32:
    """SM80+ ``mbarrier.test_wait.parity.shared.b64`` returning 1 when complete, 0 otherwise."""
    res = llvm.inline_asm(
        T.i32(),
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [$1], $2; selp.s32 $0, 1, 0, p; }",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _ld_acquire_gpu_i32(gmem_addr: Int64, *, loc=None, ip=None) -> Int32:
    """GPU-scope acquire load of one int32."""
    result = llvm.inline_asm(
        T.i32(),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.b32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def _st_release_gpu_i32(gmem_addr: Int64, value: Int32, *, loc=None, ip=None):
    """GPU-scope release store of one int32."""
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_mbarrier_arrive_noinc(mbar_addr: Int32, *, loc=None, ip=None):
    """Arrive on ``mbar`` once every prior cp.async of this thread has landed.

    The arrival is one of the barrier's expected arrivals (``.noinc``), so the
    barrier must be initialized with a count that includes it.
    """
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2(gmem_addr: Int64, *, loc=None, ip=None):
    """Prefetch the L2 line holding ``gmem_addr``."""
    llvm.inline_asm(
        None,
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _nanosleep(nanoseconds: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(nanoseconds).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pointer_address(ptr: cute.Pointer, offset, *, loc=None, ip=None) -> Int64:
    """Return the global address of ``ptr[offset]`` as an Int64."""
    element = ptr + offset
    return Int64(llvm.ptrtoint(T.i64(), element.llvm_ptr, loc=loc, ip=ip))


def _numeric_type(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float32:
        return Float32
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    if dtype == torch.int8:
        return cutlass.Int8
    raise TypeError(f"unsupported Delta-rule prefill dtype {dtype}")


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8)
    )


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


class _PrologueKernel:
    """Clear the ready flags and build the banded tile tables in one CTA.

    Tiles are laid out in bands: band ``l`` holds local tile ``l`` of every
    sequence that has one, ordered by sequence rank (longest sequence first,
    ties by sequence index). Consecutive tile positions therefore interleave
    the live sequences, so a window of positions advances every sequence at
    once. The kernel produces ``band_base[l]`` (first position of band ``l``,
    with ``band_base[l + 1] - band_base[l]`` sequences in the band),
    ``sorted_seq[rank]``, ``rank_of[seq]``, and per position ``pos_seq`` and
    ``pos_local`` (``pos_seq`` is -1 past the live tiles).
    """

    def __init__(
        self,
        *,
        max_seqs: int,
        tiles_capacity: int,
        window_tiles: int,
        max_windows: int,
        flag_count: int,
    ) -> None:
        self.max_seqs = int(max_seqs)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.max_windows = int(max_windows)
        self.flag_count = int(flag_count)
        self.seq_block = (self.max_seqs + _PROLOGUE_THREADS - 1) // _PROLOGUE_THREADS
        # Band tables have tiles_capacity + 2 entries (bands 0..tiles_capacity
        # plus the total).
        self.band_entries = self.tiles_capacity + 2
        self.band_block = (
            self.band_entries + _PROLOGUE_THREADS - 1
        ) // _PROLOGUE_THREADS
        prologue_smem = _prologue_shared_bytes(self.max_seqs, self.tiles_capacity)
        if prologue_smem > 166_912:
            raise ValueError(
                f"_PrologueKernel SMEM ({prologue_smem} B) exceeds maximum SM8x opt-in limit"
            )

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        ready: cute.Pointer,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cu_seqlens,
            num_seqs,
            band_base,
            sorted_seq,
            rank_of,
            pos_seq,
            pos_local,
            window_table,
            ready,
            seq_capacity,
        ).launch(grid=(1, 1, 1), block=(_PROLOGUE_THREADS, 1, 1), stream=stream)

    @cute.jit
    def _exclusive_scan(
        self, values: cute.Tensor, block_sums: cute.Tensor, thread: Int32, length: Int32
    ) -> Int32:
        """In-place exclusive prefix scan of ``values[0:length]``; returns the total.

        Each thread scans one contiguous block of ``band_block`` entries, the
        block totals are scanned across the CTA, and the block offsets are
        applied. The caller must synchronize before reading the result.
        """
        running = Int32(0)
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                current = values[index]
                values[index] = running
                running += current
        block_sums[thread] = running
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(8):
            distance = Int32(1 << step)
            addend = Int32(0)
            if thread >= distance:
                addend = block_sums[thread - distance]
            cute.arch.sync_threads()
            block_sums[thread] = block_sums[thread] + addend
            cute.arch.sync_threads()
        offset = block_sums[thread] - running
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                values[index] = values[index] + offset
        total = block_sums[Int32(_PROLOGUE_THREADS - 1)]
        cute.arch.sync_threads()
        return total

    @cute.kernel
    def kernel(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        ready: cute.Pointer,
        seq_capacity: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        allocator = cutlass.utils.SmemAllocator()
        counts = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.max_seqs,), stride=(1,)),
            byte_alignment=16,
        )
        # hist[c]: sequences with c tiles; becomes its exclusive prefix.
        hist = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        # more[l]: sequences with more than l tiles; bands becomes band_base.
        more = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        bands = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        cursor = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        block_sums = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((_PROLOGUE_THREADS + 1,), stride=(1,)),
            byte_alignment=16,
        )
        # Ready flags of both workspace ring slots start clear every run so a
        # recurrence launch can only match flags published by this run.
        position = thread
        while position < Int32(self.flag_count):
            ready[position] = Int32(0)
            position += Int32(_PROLOGUE_THREADS)
        entry = thread
        while entry < Int32(self.band_entries):
            hist[entry] = Int32(0)
            cursor[entry] = Int32(0)
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        live_seqs = num_seqs[Int32(0)].to(Int32)
        bounded_seqs = cutlass.max(
            Int32(0),
            cutlass.min(live_seqs, cutlass.min(seq_capacity, Int32(self.max_seqs))),
        )

        # Per-sequence pass: tile counts and the tile-count histogram.
        seq = thread
        while seq < Int32(self.max_seqs):
            count = Int32(0)
            if seq < bounded_seqs:
                start = cu_seqlens[seq].to(Int32)
                end = cu_seqlens[seq + Int32(1)].to(Int32)
                length = cutlass.max(Int32(0), end - start)
                count = cutlass.min(
                    (length + Int32(_CHUNK - 1)) // Int32(_CHUNK),
                    Int32(self.tiles_capacity),
                )
                cute.arch.atomic_add(hist.iterator + count, Int32(1))
            counts[seq] = count
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        # more[l] = sequences with more than l tiles = live - prefix(hist)[l + 1].
        self._exclusive_scan(hist, block_sums, thread, Int32(self.tiles_capacity + 1))
        entry = thread
        while entry < Int32(self.band_entries):
            value = Int32(0)
            if entry < Int32(self.tiles_capacity):
                value = bounded_seqs - hist[entry + Int32(1)]
            more[entry] = value
            bands[entry] = value
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()
        # bands[l] = first position of band l; bands[tiles_capacity + 1] = total.
        total_tiles = self._exclusive_scan(
            bands, block_sums, thread, Int32(self.band_entries)
        )
        entry = thread
        while entry < Int32(self.band_entries):
            band_base[entry] = bands[entry]
            entry += Int32(_PROLOGUE_THREADS)

        # Ranks: sequences with more tiles first, ties in arrival order.
        seq = thread
        while seq < bounded_seqs:
            count = counts[seq]
            rank = more[count] + cute.arch.atomic_add(cursor.iterator + count, Int32(1))
            rank_of[seq] = rank
            sorted_seq[rank] = seq
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        # Per window: the band holding its first position and that position's
        # rank within the band.
        window = thread
        while window < Int32(self.max_windows):
            window_begin = window * Int32(self.window_tiles)
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= window_begin:
                    low = mid
                else:
                    high = mid
            window_table[window * Int32(2)] = low
            window_table[window * Int32(2) + Int32(1)] = window_begin - bands[low]
            window += Int32(_PROLOGUE_THREADS)
        # Position tables (binary search of the band) and the unused tail.
        bounded_tiles = cutlass.min(total_tiles, Int32(self.tiles_capacity))
        tile = thread
        while tile < bounded_tiles:
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= tile:
                    low = mid
                else:
                    high = mid
            pos_seq[tile] = sorted_seq[tile - bands[low]]
            pos_local[tile] = low
            tile += Int32(_PROLOGUE_THREADS)
        tile = bounded_tiles + thread
        while tile < Int32(self.tiles_capacity):
            pos_seq[tile] = Int32(-1)
            tile += Int32(_PROLOGUE_THREADS)


class _PrepareKernel:
    """Per (tile, head): gates, norms, decayed operands, WY inverse, Mqk."""

    def __init__(
        self,
        *,
        heads: int,
        key_heads: int,
        is_gdn: bool,
        tiles_capacity: int,
        window_tiles: int,
        qk_l2norm: bool,
        a_log_type: type[cutlass.Numeric],
        dt_bias_type: type[cutlass.Numeric],
        ring_qkv: bool = False,
        linear_workspace: bool = False,
    ) -> None:
        self.ring_qkv = bool(ring_qkv)
        self.heads = int(heads)
        self.head_ratio = int(heads) // int(key_heads)
        self.is_gdn = bool(is_gdn)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        if not 1 <= self.window_tiles <= 65535:
            raise ValueError(
                f"delta prefill prepare grid.y requires 1 <= window_tiles <= 65535, got {self.window_tiles}"
            )
        self.qk_l2norm = bool(qk_l2norm)
        self.a_log_type = a_log_type
        self.dt_bias_type = dt_bias_type
        self.linear_workspace = bool(linear_workspace)

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        raw_g: cute.Pointer,
        raw_beta: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ready: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        q_stride: Int64,
        k_stride: Int64,
        g_stride: Int64,
        beta_token_stride: Int64,
        beta_head_stride: Int64,
        scale: Float32,
        gate_scale: Float32,
        eps: Float32,
        window: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            cu_seqlens,
            pos_seq,
            pos_local,
            ready,
            ws_bf16,
            ws_f32,
            q_stride,
            k_stride,
            g_stride,
            beta_token_stride,
            beta_head_stride,
            scale,
            gate_scale,
            eps,
            window,
        ).launch(
            grid=(self.heads, self.window_tiles, 1),
            block=(_PREPARE_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        raw_g: cute.Pointer,
        raw_beta: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ready: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        q_stride: Int64,
        k_stride: Int64,
        g_stride: Int64,
        beta_token_stride: Int64,
        beta_head_stride: Int64,
        scale: Float32,
        gate_scale: Float32,
        eps: Float32,
        window: Int32,
    ):
        head, local_tile, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        local_tile = Int32(local_tile)
        tile = window * Int32(self.window_tiles) + local_tile
        head = Int32(head)
        column = Int32(thread)
        warp = column // Int32(32)
        lane = Int32(cute.arch.lane_idx())
        seq = Int32(-1)
        local = Int32(0)
        if tile < Int32(self.tiles_capacity):
            seq = pos_seq[tile].to(Int32)
            local = pos_local[tile].to(Int32)
        if seq >= Int32(0):
            allocator = cutlass.utils.SmemAllocator()
            tile_elements = _CHUNK * _HEAD_DIM
            s_part = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((2 * _CHUNK,), stride=(1,)),
                byte_alignment=16,
            )
            s_beta = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((_CHUNK,), stride=(1,)),
                byte_alignment=16,
            )
            s_finite = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((_PREPARE_THREADS // 32,), stride=(1,)),
                byte_alignment=16,
            )
            if cutlass.const_expr(self.is_gdn):
                s_gate = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((2 * _CHUNK,), stride=(1,)),
                    byte_alignment=16,
                )
                s_factors = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((4 * _CHUNK,), stride=(1,)),
                    byte_alignment=16,
                )
            # Raw q, k, g rows. Once the gate loop has consumed them, their
            # regions hold the swizzled q~ and k~ tiles and the transposed
            # k_inv tile for the tensor-core products.
            s_raw = allocator.allocate_tensor(
                element_type=BFloat16,
                layout=cute.make_layout(
                    ((2 if self.is_gdn else 3) * tile_elements,), stride=(1,)
                ),
                byte_alignment=128,
            )
            s_squares = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((4 * _CHUNK * _CHUNK,), stride=(1,)),
                byte_alignment=128,
            )
            square_layout = cute.make_layout((_CHUNK * _CHUNK,), stride=(1,))
            squares = s_squares.iterator
            s_p = cute.make_tensor(squares, square_layout)
            s_p2 = cute.make_tensor(squares + _CHUNK * _CHUNK, square_layout)
            s_inv = cute.make_tensor(squares + 2 * _CHUNK * _CHUNK, square_layout)
            s_inv2 = cute.make_tensor(squares + 3 * _CHUNK * _CHUNK, square_layout)
            s_kr = cute.recast_tensor(s_squares, BFloat16)
            kr_smem_addr = shared_ptr_to_u32(s_squares.iterator)

            start = cu_seqlens[seq].to(Int32) + local * Int32(_CHUNK)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            rows = cutlass.min(Int32(_CHUNK), end - start)
            head_elements = (head // Int32(self.head_ratio)).to(Int64) * Int64(
                _HEAD_DIM
            )

            # Stage the raw rows: 16 rows x 16 chunks of 16 bytes per tensor,
            # zero-filled past the sequence tail. Q and K are XOR-swizzled on
            # load so each thread updates s_raw[physical] in place without
            # caching 16 rows of Q/K in registers.
            raw_addr = shared_ptr_to_u32(s_raw.iterator)
            for item in cutlass.range_constexpr(4 if self.is_gdn else 6):
                chunk = column + Int32(item * _PREPARE_THREADS)
                tensor_index = chunk // Int32(256)
                local_chunk = chunk % Int32(256)
                row = local_chunk // Int32(16)
                col_chunk = local_chunk % Int32(16)
                live_row = cutlass.min(row, cutlass.max(rows - Int32(1), Int32(0)))
                if cutlass.const_expr(self.ring_qkv):
                    prep_ring = (window & Int32(1)) * Int32(
                        self.window_tiles
                    ) + local_tile
                    token = (prep_ring * Int32(_CHUNK) + live_row).to(Int64)
                else:
                    token = (start + live_row).to(Int64)
                src_bytes = Int32(16)
                if row >= rows:
                    src_bytes = Int32(0)
                col_elements = (col_chunk * Int32(8)).to(Int64)
                swizzled_chunk = (
                    tensor_index * Int32(256)
                    + row * Int32(16)
                    + (col_chunk ^ (row & Int32(7)))
                )
                if tensor_index == Int32(0):
                    _cp_async_16_zfill(
                        raw_addr + swizzled_chunk * Int32(16),
                        _pointer_address(
                            q, token * q_stride + head_elements + col_elements
                        ),
                        src_bytes,
                    )
                elif tensor_index == Int32(1):
                    _cp_async_16_zfill(
                        raw_addr + swizzled_chunk * Int32(16),
                        _pointer_address(
                            k, token * k_stride + head_elements + col_elements
                        ),
                        src_bytes,
                    )
                elif cutlass.const_expr(not self.is_gdn):
                    _cp_async_16_zfill(
                        raw_addr + chunk * Int32(16),
                        _pointer_address(
                            raw_g, token * g_stride + head_elements + col_elements
                        ),
                        src_bytes,
                    )
            cute.arch.cp_async_commit_group()
            # Parameter and beta loads overlap the staging copies.
            rate = cute.math.exp(Float32(A_log[head]), fastmath=False)
            if cutlass.const_expr(self.is_gdn):
                bias = Float32(dt_bias[head])
                if column < Int32(_CHUNK):
                    log_decay = Float32(0.0)
                    if column < rows:
                        offset = (start + column).to(Int64) * g_stride + head.to(Int64)
                        a = Float32(raw_g[offset]) + bias
                        softplus = a
                        if a <= Float32(20.0):
                            softplus = cute.math.log1p(
                                cute.math.exp(a, fastmath=False),
                                fastmath=False,
                            )
                        log_decay = -rate * softplus * Float32(_LOG2E)
                    s_gate[column] = log_decay
            else:
                bias = Float32(dt_bias[head * Int32(_HEAD_DIM) + column])
            beta_raw = Float32(0.0)
            if column < rows:
                beta_offset = (start + column).to(Int64) * beta_token_stride + head.to(
                    Int64
                ) * beta_head_stride
                beta_raw = Float32(raw_beta[beta_offset])
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            # Row sums of squares: eight lanes per row, sixteen strided elements each.
            sum_row = column >> Int32(3)
            sum_part = column & Int32(7)
            q_sq = Float32(0.0)
            k_sq = Float32(0.0)
            for item in cutlass.range_constexpr(_HEAD_DIM // 8):
                element = (
                    sum_row * Int32(_HEAD_DIM)
                    + (Int32(item) ^ (sum_row & Int32(7))) * Int32(8)
                    + sum_part
                )
                q_value = Float32(s_raw[element])
                k_value = Float32(s_raw[Int32(tile_elements) + element])
                q_sq += q_value * q_value
                k_sq += k_value * k_value
            q_sq = warp_reduce(q_sq, _add, 8)
            k_sq = warp_reduce(k_sq, _add, 8)
            if sum_part == Int32(0):
                rinv_q, rinv_k = Float32(1.0), Float32(1.0)
                if cutlass.const_expr(self.qk_l2norm):
                    rinv_q = cute.math.rsqrt(q_sq + eps, fastmath=False)
                    rinv_k = cute.math.rsqrt(k_sq + eps, fastmath=False)
                s_part[sum_row] = rinv_q
                s_part[Int32(_CHUNK) + sum_row] = rinv_k
                if cutlass.const_expr(self.is_gdn):
                    prefix, suffix = Float32(0.0), Float32(0.0)
                    for t in cutlass.range_constexpr(_CHUNK):
                        if Int32(t) <= sum_row:
                            prefix += s_gate[Int32(t)]
                    for t in cutlass.range_constexpr(_CHUNK - 1, -1, -1):
                        if Int32(t) > sum_row:
                            suffix += s_gate[Int32(t)]
                    s_factors[sum_row] = rinv_q
                    s_factors[Int32(_CHUNK) + sum_row] = rinv_k
                    s_factors[Int32(2 * _CHUNK) + sum_row] = _exp2_approx_ftz_f32(
                        prefix
                    )
                    s_factors[Int32(3 * _CHUNK) + sum_row] = _exp2_approx_ftz_f32(
                        suffix
                    )

            if cutlass.const_expr(not self.is_gdn):
                g_cum = cute.make_rmem_tensor((_CHUNK,), Float32)
                running = Float32(0.0)
                for t in cutlass.range_constexpr(_CHUNK):
                    g2 = Float32(0.0)
                    if Int32(t) < rows:
                        g_value = Float32(
                            s_raw[Int32(2 * tile_elements + t * _HEAD_DIM) + column]
                        )
                        z = rate * (g_value + bias)
                        sigmoid = cute.arch.rcp_approx(
                            Float32(1.0) + _exp2_approx_ftz_f32(-z * Float32(_LOG2E))
                        )
                        g2 = gate_scale * sigmoid
                    running += g2
                    g_cum[t] = running
            if column < Int32(_CHUNK):
                beta = Float32(0.0)
                if column < rows:
                    beta = cute.arch.rcp_approx(
                        Float32(1.0) + _exp2_approx_ftz_f32(-beta_raw * Float32(_LOG2E))
                    )
                    if cutlass.const_expr(self.is_gdn):
                        beta = Float32(BFloat16(beta))
                s_beta[column] = beta
            cute.arch.sync_threads()

            ring_index = (
                tile
                if cutlass.const_expr(self.linear_workspace)
                else (window & Int32(1)) * Int32(self.window_tiles) + local_tile
            )
            record = ring_index.to(Int64) * Int64(self.heads) + head.to(Int64)
            rec_bf16 = record * Int64(REC.BYTES // 2)
            rec_f32 = record * Int64(REC.BYTES // 4)
            q_base = rec_bf16 + Int64(REC.Q_TILDE // 2)
            k_base = rec_bf16 + Int64(REC.K_TILDE // 2)
            kr_base = rec_bf16 + Int64(REC.K_R // 2)
            if cutlass.const_expr(self.is_gdn):
                lambda_c = s_factors[Int32(3 * _CHUNK - 1)]
            else:
                last = g_cum[_CHUNK - 1]
                lambda_c = _exp2_approx_ftz_f32(last)
            ws_f32[rec_f32 + Int64(REC.LAMBDA_C // 4) + column.to(Int64)] = lambda_c
            beta_value = s_beta[column % Int32(_CHUNK)]
            summary_finite = (
                (lambda_c > Float32(float("-inf")))
                & (lambda_c < Float32(float("inf")))
                & (beta_value > Float32(float("-inf")))
                & (beta_value < Float32(float("inf")))
            )
            if column < Int32(_CHUNK):
                ws_f32[rec_f32 + Int64(REC.BETA // 4) + column.to(Int64)] = s_beta[
                    column
                ]
            for t in cutlass.range_constexpr(_CHUNK):
                physical = Int32(t * _HEAD_DIM) + (
                    (((column >> Int32(3)) ^ Int32(t & 7)) << Int32(3))
                    | (column & Int32(7))
                )
                q_raw = Float32(0.0)
                k_raw = Float32(0.0)
                if Int32(t) < rows:
                    q_raw = Float32(s_raw[physical])
                    k_raw = Float32(s_raw[Int32(tile_elements) + physical])
                if cutlass.const_expr(self.is_gdn):
                    rinv_q = s_factors[Int32(t)]
                    rinv_k = s_factors[Int32(_CHUNK + t)]
                    lam = s_factors[Int32(2 * _CHUNK + t)]
                    lam_r = s_factors[Int32(3 * _CHUNK + t)]
                else:
                    rinv_q = s_part[Int32(t)]
                    rinv_k = s_part[Int32(_CHUNK + t)]
                    lam = _exp2_approx_ftz_f32(g_cum[t])
                    lam_inv = _exp2_approx_ftz_f32(-g_cum[t])
                    lam_r = _exp2_approx_ftz_f32(last - g_cum[t])
                    k_inv = BFloat16(k_raw * rinv_k * lam_inv)
                q_tilde = BFloat16(q_raw * rinv_q * lam * scale)
                k_tilde = BFloat16(k_raw * rinv_k * lam)
                k_r = BFloat16(k_raw * rinv_k * lam_r)
                summary_finite = (
                    summary_finite
                    & (Float32(k_tilde) > Float32(float("-inf")))
                    & (Float32(k_tilde) < Float32(float("inf")))
                    & (Float32(k_r) > Float32(float("-inf")))
                    & (Float32(k_r) < Float32(float("inf")))
                )
                if cutlass.const_expr(self.is_gdn):
                    s_raw[physical] = BFloat16(q_raw * rinv_q)
                    s_raw[Int32(tile_elements) + physical] = BFloat16(k_raw * rinv_k)
                    ws_bf16[q_base + physical.to(Int64)] = q_tilde
                    ws_bf16[k_base + physical.to(Int64)] = k_tilde
                    ws_bf16[kr_base + physical.to(Int64)] = k_r
                else:
                    s_raw[physical] = q_tilde
                    s_raw[Int32(tile_elements) + physical] = k_tilde
                    s_raw[
                        Int32(2 * tile_elements) + column * Int32(_CHUNK) + Int32(t)
                    ] = k_inv
                    s_kr[physical] = k_r
            cute.arch.sync_threads()
            if cutlass.const_expr(not self.is_gdn):
                # Coalesced 128-bit stores for the three swizzled [16 x 128] bf16 tiles.
                for entry in cutlass.range_constexpr(2):
                    chunk = column + Int32(entry * _PREPARE_THREADS)
                    byte_off = chunk * Int32(16)
                    elem_off = (chunk * Int32(8)).to(Int64)
                    c0, c1, c2, c3 = ld_shared_v4_u32(raw_addr + byte_off)
                    st_global_v4_u32(
                        _pointer_address(ws_bf16, q_base + elem_off),
                        c0,
                        c1,
                        c2,
                        c3,
                    )
                    c0, c1, c2, c3 = ld_shared_v4_u32(
                        raw_addr + Int32(tile_elements * 2) + byte_off
                    )
                    st_global_v4_u32(
                        _pointer_address(ws_bf16, k_base + elem_off),
                        c0,
                        c1,
                        c2,
                        c3,
                    )
                    c0, c1, c2, c3 = ld_shared_v4_u32(kr_smem_addr + byte_off)
                    st_global_v4_u32(
                        _pointer_address(ws_bf16, kr_base + elem_off),
                        c0,
                        c1,
                        c2,
                        c3,
                    )
                cute.arch.sync_threads()

            # L = beta_i <k~_i, k_inv_j> (j < i) on warp 0 and Mqk = <q~_i, k_inv_j>
            # (j <= i) on warp 1, each one m16n16k128 tensor-core product.
            if warp < Int32(2):
                a_base = raw_addr + Int32(tile_elements * 2)
                if warp == Int32(1):
                    a_base = raw_addr
                b_base = raw_addr + Int32(2 * tile_elements * 2)
                gid = lane >> Int32(2)
                tid = lane & Int32(3)
                matrix = lane >> Int32(3)
                matrix_row = lane & Int32(7)
                a_row = (matrix & Int32(1)) * Int32(8) + matrix_row
                prod = cute.make_rmem_tensor((2, 4), Float32)
                for half in cutlass.range_constexpr(2):
                    for item in cutlass.range_constexpr(4):
                        prod[half, item] = Float32(0.0)
                for kb in cutlass.range_constexpr(8):
                    a_chunk = (Int32(kb * 2) + (matrix >> Int32(1))) ^ (
                        a_row & Int32(7)
                    )
                    a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                        a_base + a_row * Int32(256) + a_chunk * Int32(16)
                    )
                    if cutlass.const_expr(self.is_gdn):
                        b_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
                        b_chunk = (Int32(kb * 2) + (matrix & Int32(1))) ^ (
                            b_row & Int32(7)
                        )
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                            raw_addr
                            + Int32(tile_elements * 2)
                            + b_row * Int32(256)
                            + b_chunk * Int32(16)
                        )
                    else:
                        b_row = (
                            Int32(kb * 16) + (matrix & Int32(1)) * Int32(8) + matrix_row
                        )
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_trans_b16(
                            b_base
                            + b_row * Int32(32)
                            + (matrix >> Int32(1)) * Int32(16)
                        )
                    prod[0, 0], prod[0, 1], prod[0, 2], prod[0, 3] = (
                        bf16_mma_m16n8k16_f32(
                            prod[0, 0],
                            prod[0, 1],
                            prod[0, 2],
                            prod[0, 3],
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                        )
                    )
                    prod[1, 0], prod[1, 1], prod[1, 2], prod[1, 3] = (
                        bf16_mma_m16n8k16_f32(
                            prod[1, 0],
                            prod[1, 1],
                            prod[1, 2],
                            prod[1, 3],
                            a0,
                            a1,
                            a2,
                            a3,
                            b2,
                            b3,
                        )
                    )
                for half in cutlass.range_constexpr(2):
                    for item in cutlass.range_constexpr(4):
                        row_i = gid + Int32((item >> 1) * 8)
                        col_j = Int32(half * 8) + tid * Int32(2) + Int32(item & 1)
                        index = row_i * Int32(_CHUNK) + col_j
                        value = prod[half, item]
                        if cutlass.const_expr(self.is_gdn):
                            # Sum intervals directly: strong earlier decay must not
                            # erase a later gate through prefix subtraction.
                            log_interval = Float32(0.0)
                            for t in cutlass.range_constexpr(_CHUNK):
                                if (Int32(t) > col_j) & (Int32(t) <= row_i):
                                    log_interval += s_gate[Int32(t)]
                            value *= _exp2_approx_ftz_f32(log_interval)
                            if warp == Int32(1):
                                value *= scale
                        if warp == Int32(0):
                            lower = Float32(0.0)
                            if col_j < row_i:
                                lower = s_beta[row_i] * value
                            identity = Float32(0.0)
                            if col_j == row_i:
                                identity = Float32(1.0)
                            s_p[index] = lower
                            s_inv[index] = identity - lower
                        else:
                            mqk = Float32(0.0)
                            if col_j <= row_i:
                                mqk = value
                            ws_bf16[
                                rec_bf16 + Int64(REC.MQK // 2) + index.to(Int64)
                            ] = BFloat16(mqk)
            cute.arch.sync_threads()

            # Neumann series: INV = (I - L)(I + L^2)(I + L^4)(I + L^8).
            # Ping-pong (s_p, s_inv) <-> (s_p2, s_inv2) to avoid copy loops and
            # save three CTA barriers while keeping inner products fully unrolled.
            for step in cutlass.range_constexpr(3):
                p_src = s_p if (step % 2 == 0) else s_p2
                p_dst = s_p2 if (step % 2 == 0) else s_p
                inv_src = s_inv if (step % 2 == 0) else s_inv2
                inv_dst = s_inv2 if (step % 2 == 0) else s_inv
                for entry in cutlass.range_constexpr(2):
                    index = column + Int32(entry * _PREPARE_THREADS)
                    row = index // Int32(_CHUNK)
                    col = index % Int32(_CHUNK)
                    acc = Float32(0.0)
                    for j in cutlass.range_constexpr(_CHUNK):
                        acc += (
                            p_src[row * Int32(_CHUNK) + Int32(j)]
                            * p_src[Int32(j * _CHUNK) + col]
                        )
                    p_dst[index] = acc
                cute.arch.sync_threads()
                for entry in cutlass.range_constexpr(2):
                    index = column + Int32(entry * _PREPARE_THREADS)
                    row = index // Int32(_CHUNK)
                    col = index % Int32(_CHUNK)
                    acc = inv_src[index]
                    for j in cutlass.range_constexpr(_CHUNK):
                        acc += (
                            inv_src[row * Int32(_CHUNK) + Int32(j)]
                            * p_dst[Int32(j * _CHUNK) + col]
                        )
                    inv_dst[index] = acc
                cute.arch.sync_threads()
            for entry in cutlass.range_constexpr(2):
                index = column + Int32(entry * _PREPARE_THREADS)
                inverse = BFloat16(s_inv2[index])
                ws_bf16[rec_bf16 + Int64(REC.INV // 2) + index.to(Int64)] = inverse
                summary_finite = (
                    summary_finite
                    & (Float32(inverse) > Float32(float("-inf")))
                    & (Float32(inverse) < Float32(float("inf")))
                )
            warp_finite = cute.arch.vote_all_sync(summary_finite)
            if lane == Int32(0):
                s_finite[warp] = warp_finite.to(Float32)
            # Publish the record: every thread's stores are ordered before the
            # barrier, and the fence makes them visible at GPU scope before
            # the release store of the flag.
            cute.arch.sync_threads()
            if column == Int32(0):
                all_finite = Float32(1.0)
                for w in cutlass.range_constexpr(_PREPARE_THREADS // 32):
                    all_finite *= s_finite[Int32(w)]
                ws_f32[rec_f32 + Int64(REC.SUMMARY_FINITE // 4)] = all_finite
                cute.arch.fence_acq_rel_gpu()
                ready_value = (
                    Int32(1)
                    if cutlass.const_expr(self.linear_workspace)
                    else window + Int32(1)
                )
                _st_release_gpu_i32(_pointer_address(ready, record), ready_value)


class _RecurrenceKernel:
    """Per (window, sequence, head, value split): walk the tiles with the state in registers.

    A CTA holds ``v_split`` rows of the transposed state for one head. Its MMA
    warps form ``v_split // 16`` row groups of ``k_split`` warps; each warp owns
    ``128 // k_split`` key columns of its group's sixteen rows as fp32 m16n8
    accumulator fragments plus a bf16 shadow packed as k16 A fragments. Every
    per-tile product reuses the previous accumulator as the next A operand; the
    two products that contract over the key axis are reduced across the
    group's warps through shared memory when ``k_split > 1``. One producer warp
    streams the prepared tiles through a ``stages``-deep shared-memory ring
    with cp.async and SM80 mbarriers, so the MMA warps never wait on loads
    or on a CTA-wide barrier inside the tile loop.

    One launch covers one window of ``window_tiles`` consecutive banded tile
    positions (see the prologue), so every live sequence advances in every
    window. CTA row ``by`` maps to one sequence rank with positions in the
    window; a sequence that began in an earlier window resumes from its final
    state slot, and one that continues past the window leaves its running
    state there. Empty sequences copy initial to final in window 0. The
    producer polls the per-tile ready flags of the prepare kernel, so the two
    kernels of a window overlap.

    Parallel modes are 1: local state, 2: transfer matrix, 3: both summaries,
    4: local state and output with a convergence checkpoint, and 5: output
    correction from the propagated incoming state. Mode 5 reuses a suffix
    only after every FP32 state bit in that value group matches mode 4.
    """

    def __init__(
        self,
        *,
        heads: int,
        tiles_capacity: int,
        window_tiles: int,
        rows: int,
        seq_capacity: int,
        v_split: int,
        k_split: int,
        stages: int,
        checkpoint_export: bool,
        null_state_index: int | None,
        index_type: type[cutlass.Numeric],
        summary_mode: int = 0,
        max_sequence_tiles: int = 0,
        is_gdn: bool = False,
        ring_qkv: bool = False,
        ring_out: bool = False,
        linear_workspace: bool = False,
    ) -> None:
        self.ring_qkv = bool(ring_qkv)
        self.ring_out = bool(ring_out)
        self.heads = int(heads)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.rows = int(rows)
        self.seq_capacity = int(seq_capacity)
        self.band_tiles = min(
            int(window_tiles), int(max_sequence_tiles) or int(window_tiles)
        )
        self.v_split = int(v_split)
        self.k_split = int(k_split)
        self.stages = int(stages)
        if self.stages < 2:
            raise ValueError("the recurrence pipeline needs at least two stages")
        if self.k_split not in (1, 2, 4):
            raise ValueError("k_split must be 1, 2, or 4")
        self.splits = (_HEAD_DIM // self.v_split) * (2 if summary_mode == 3 else 1)
        self.row_groups = self.v_split // 16
        self.mma_warps = self.row_groups * self.k_split
        self.mma_threads = 32 * self.mma_warps
        self.threads = self.mma_threads + 32
        self.cols = _HEAD_DIM // self.k_split
        self.kb_steps = self.cols // 16
        self.nb_blocks = self.cols // 8
        self.checkpoint_export = bool(checkpoint_export)
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)
        self.index_type = index_type
        self.v_chunks_per_row = self.v_split // 8
        self.summary_mode = int(summary_mode)
        if self.k_split > 1 and self.summary_mode in (1, 2, 3):
            raise ValueError(
                f"_RecurrenceKernel does not support k_split={self.k_split} with "
                f"summary_mode={self.summary_mode}"
            )
        self.is_gdn = bool(is_gdn)
        self.linear_workspace = bool(linear_workspace)
        self.record_skip = REC.K_TILDE if summary_mode in (1, 2, 3) else 0
        self.min_blocks = (
            3
            if is_gdn
            and summary_mode in (0, 4, 5)
            and max_sequence_tiles
            and (v_split, k_split, stages) == (64, 1, 2)
            and 3 * recurrence_shared_bytes(v_split, k_split, stages, self.band_tiles) <= 100 * 1024
            else 0
        )

    @cute.jit
    def __call__(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ready: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        final_stride: Int64,
        window: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            v,
            cu_seqlens,
            band_base,
            sorted_seq,
            window_table,
            initial_indices,
            final_indices,
            checkpoint_indices,
            checkpoint_offsets,
            num_seqs,
            ready,
            ws,
            recurrent_state,
            output,
            v_stride,
            out_stride,
            slot_stride,
            final_stride,
            window,
        ).launch(
            grid=(self.heads * self.splits, self.rows, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
        )

    @cute.jit
    def _is_null(self, slot: Int64) -> cutlass.Boolean:
        result = slot != slot
        if cutlass.const_expr(self.has_null):
            result = slot == Int64(self.null_state_index)
        return result

    @cute.jit
    def _store_state(
        self,
        target: cute.Pointer,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        col_base: Int32,
        tid: Int32,
        *,
        streaming: cutlass.Constexpr[bool] = False,
    ):
        base_elem = base + col_base.to(Int64)
        base_addr = target.toint() + base_elem * Int64(4)
        aligned = (base_addr & Int64(7)) == Int64(0)
        if aligned:
            for nb in cutlass.range_constexpr(self.nb_blocks):
                kcol = Int32(nb * 8) + tid * Int32(2)
                off0 = row0.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                off1 = row1.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                if cutlass.const_expr(streaming):
                    _st_global_cs_v2_f32(
                        base_addr + off0 * Int64(4), acc[nb, 0], acc[nb, 1]
                    )
                    _st_global_cs_v2_f32(
                        base_addr + off1 * Int64(4), acc[nb, 2], acc[nb, 3]
                    )
                else:
                    st_global_v2_f32(
                        base_addr + off0 * Int64(4), acc[nb, 0], acc[nb, 1]
                    )
                    st_global_v2_f32(
                        base_addr + off1 * Int64(4), acc[nb, 2], acc[nb, 3]
                    )
        else:
            for nb in cutlass.range_constexpr(self.nb_blocks):
                kcol = Int32(nb * 8) + tid * Int32(2)
                off0 = row0.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                off1 = row1.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                if cutlass.const_expr(streaming):
                    _st_global_cs_f32(base_addr + off0 * Int64(4), acc[nb, 0])
                    _st_global_cs_f32(
                        base_addr + (off0 + Int64(1)) * Int64(4), acc[nb, 1]
                    )
                    _st_global_cs_f32(base_addr + off1 * Int64(4), acc[nb, 2])
                    _st_global_cs_f32(
                        base_addr + (off1 + Int64(1)) * Int64(4), acc[nb, 3]
                    )
                else:
                    offset0 = base_elem + off0
                    offset1 = base_elem + off1
                    target[offset0] = acc[nb, 0]
                    target[offset0 + Int64(1)] = acc[nb, 1]
                    target[offset1] = acc[nb, 2]
                    target[offset1 + Int64(1)] = acc[nb, 3]

    @cute.jit
    def _load_state(
        self,
        source: cute.Pointer,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        col_base: Int32,
        tid: Int32,
        *,
        streaming: cutlass.Constexpr[bool] = False,
    ):
        base_elem = base + col_base.to(Int64)
        base_addr = source.toint() + base_elem * Int64(4)
        aligned = (base_addr & Int64(7)) == Int64(0)
        if aligned:
            for nb in cutlass.range_constexpr(self.nb_blocks):
                kcol = Int32(nb * 8) + tid * Int32(2)
                off0 = row0.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                off1 = row1.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                if cutlass.const_expr(streaming):
                    v0, v1 = _ld_global_cs_v2_f32(base_addr + off0 * Int64(4))
                    v2, v3 = _ld_global_cs_v2_f32(base_addr + off1 * Int64(4))
                else:
                    v0, v1 = _ld_global_v2_f32(base_addr + off0 * Int64(4))
                    v2, v3 = _ld_global_v2_f32(base_addr + off1 * Int64(4))
                acc[nb, 0] = v0
                acc[nb, 1] = v1
                acc[nb, 2] = v2
                acc[nb, 3] = v3
        else:
            for nb in cutlass.range_constexpr(self.nb_blocks):
                kcol = Int32(nb * 8) + tid * Int32(2)
                off0 = row0.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                off1 = row1.to(Int64) * Int64(_HEAD_DIM) + kcol.to(Int64)
                if cutlass.const_expr(streaming):
                    acc[nb, 0] = _ld_global_cs_f32(base_addr + off0 * Int64(4))
                    acc[nb, 1] = _ld_global_cs_f32(
                        base_addr + (off0 + Int64(1)) * Int64(4)
                    )
                    acc[nb, 2] = _ld_global_cs_f32(base_addr + off1 * Int64(4))
                    acc[nb, 3] = _ld_global_cs_f32(
                        base_addr + (off1 + Int64(1)) * Int64(4)
                    )
                else:
                    offset0 = base_elem + off0
                    offset1 = base_elem + off1
                    acc[nb, 0] = Float32(source[offset0])
                    acc[nb, 1] = Float32(source[offset0 + Int64(1)])
                    acc[nb, 2] = Float32(source[offset1])
                    acc[nb, 3] = Float32(source[offset1 + Int64(1)])

    @cute.jit
    def _refresh_shadow(self, acc: cute.Tensor, shadow: cute.Tensor):
        for kb in cutlass.range_constexpr(self.kb_steps):
            shadow[kb, 0] = pack_f32x2_to_bfloat2(acc[2 * kb, 0], acc[2 * kb, 1])
            shadow[kb, 1] = pack_f32x2_to_bfloat2(acc[2 * kb, 2], acc[2 * kb, 3])
            shadow[kb, 2] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 0], acc[2 * kb + 1, 1]
            )
            shadow[kb, 3] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 2], acc[2 * kb + 1, 3]
            )

    @cute.jit
    def _issue_tile(
        self,
        ws: cute.Pointer,
        v: cute.Pointer,
        stage_addr: Int32,
        ring_index: Int32,
        head: Int32,
        token_base: Int32,
        rows_live: Int32,
        head_elements: Int64,
        split_elements: Int64,
        v_stride: Int64,
        full_bar_u32: Int32,
        lane: Int32,
        zero_values: cutlass.Boolean,
    ):
        """Issue ``cp.async.cg`` copies of ring record ``ring_index`` and its value rows.

        All 32 lanes copy their share of the ``[16 x v_split]`` value rows
        (zero-filled past live rows) and the prepared workspace record into
        shared memory, then execute ``cp.async.mbarrier.arrive.noinc`` on
        ``full_bar`` (initialized with arrival count 32) so the stage becomes
        ready as soon as every lane's asynchronous transfers land.
        """
        vd = self.v_split
        record = ring_index.to(Int64) * Int64(self.heads) + head.to(Int64)
        record_base = record * Int64(REC.BYTES)
        chunks_per_row = vd // 8
        v_addr = stage_addr + Int32(REC.V - self.record_skip)
        for item in cutlass.range_constexpr((_CHUNK * chunks_per_row) // 32):
            chunk = lane + Int32(item * 32)
            row = chunk // Int32(chunks_per_row)
            col8 = chunk % Int32(chunks_per_row)
            src_bytes = Int32(16)
            if row >= rows_live:
                src_bytes = Int32(0)
            if cutlass.const_expr(self.summary_mode == 2):
                src_bytes = Int32(0)
            if cutlass.const_expr(self.summary_mode == 3):
                if zero_values:
                    src_bytes = Int32(0)
            live_row = cutlass.min(row, cutlass.max(rows_live - Int32(1), Int32(0)))
            v_tok = (
                (ring_index * Int32(_CHUNK) + live_row).to(Int64)
                if cutlass.const_expr(self.ring_qkv)
                else (token_base + live_row).to(Int64)
            )
            element = (
                v_tok * v_stride
                + head_elements
                + split_elements
                + (col8 * Int32(8)).to(Int64)
            )
            dst = (
                v_addr
                + (col8 >> Int32(1)) * Int32(512)
                + row * Int32(32)
                + (col8 & Int32(1)) * Int32(16)
            )
            _cp_async_16_zfill(dst, _pointer_address(v, element), src_bytes)
        rec_chunks = (REC.HEAD_BYTES - self.record_skip) // 16
        ws_src_base = record_base + Int64(self.record_skip)
        for item in cutlass.range_constexpr((rec_chunks + 31) // 32):
            chunk = lane + Int32(item * 32)
            if chunk < Int32(rec_chunks):
                off = chunk * Int32(16)
                _cp_async_16_zfill(
                    stage_addr + off,
                    _pointer_address(ws, ws_src_base + off.to(Int64)),
                    Int32(16),
                )
        _cp_async_mbarrier_arrive_noinc(full_bar_u32)

    @cute.jit
    def _group_reduce(
        self,
        partial: cute.Tensor,
        red_addr: Int32,
        group: Int32,
        kq: Int32,
        lane: Int32,
    ):
        """Sum a [16 x 16] fp32 fragment across the group's warps."""
        slot = (group * Int32(self.k_split) + kq) * Int32(256) + lane * Int32(8)
        mine = red_addr + slot * Int32(4)
        st_shared_v4_f32(
            mine, partial[0, 0], partial[0, 1], partial[0, 2], partial[0, 3]
        )
        st_shared_v4_f32(
            mine + Int32(16), partial[1, 0], partial[1, 1], partial[1, 2], partial[1, 3]
        )
        cute.arch.barrier(barrier_id=1, number_of_threads=self.mma_threads)
        for other in cutlass.range_constexpr(self.k_split):
            if Int32(other) != kq:
                theirs = red_addr + (
                    (group * Int32(self.k_split) + Int32(other)) * Int32(256)
                    + lane * Int32(8)
                ) * Int32(4)
                a0, a1, a2, a3 = ld_shared_v4_f32(theirs)
                b0, b1, b2, b3 = ld_shared_v4_f32(theirs + Int32(16))
                partial[0, 0] += a0
                partial[0, 1] += a1
                partial[0, 2] += a2
                partial[0, 3] += a3
                partial[1, 0] += b0
                partial[1, 1] += b1
                partial[1, 2] += b2
                partial[1, 3] += b3

    @cute.kernel
    def kernel(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ready: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        final_stride: Int64,
        window: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        head = Int32(bx) // Int32(self.splits)
        split = Int32(bx) % Int32(self.splits)
        summary_local = cutlass.Boolean(False)
        if cutlass.const_expr(self.summary_mode == 3):
            summary_local = split >= Int32(self.splits // 2)
            split = split % Int32(self.splits // 2)
        warp = thread // Int32(32)
        lane = Int32(cute.arch.lane_idx())
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)
        is_producer = warp == Int32(self.mma_warps)
        group = cutlass.min(warp, Int32(self.mma_warps - 1)) // Int32(self.k_split)
        kq = cutlass.min(warp, Int32(self.mma_warps - 1)) % Int32(self.k_split)
        col_base = kq * Int32(self.cols)
        chunk_base = kq * Int32(self.nb_blocks)
        group_lead = kq == Int32(0)
        if cutlass.const_expr(self.k_split == 1):
            group_lead = cutlass.Boolean(True)
        live_seqs = cutlass.min(
            cutlass.max(num_seqs[Int32(0)].to(Int32), Int32(0)),
            Int32(self.seq_capacity),
        )
        vd = self.v_split
        window_begin = window * Int32(self.window_tiles)
        window_end = window_begin + Int32(self.window_tiles)
        total_tiles = band_base[Int32(self.tiles_capacity + 1)].to(Int32)
        tiled_seqs = band_base[Int32(1)].to(Int32)
        # The band holding the window's first position and the rank of
        # that position within it (from the prologue's window table).
        # Rows first cover the ranks from there to the end of that band,
        # then the ranks before it, which reach the window in the next
        # band.
        band_a = window_table[window * Int32(2)].to(Int32)
        first_rank = window_table[window * Int32(2) + Int32(1)].to(Int32)
        seg1 = band_base[band_a + Int32(1)].to(Int32) - window_begin
        if window_begin >= total_tiles:
            first_rank = Int32(0)
            seg1 = Int32(0)
        rank = Int32(-1)
        l_begin = Int32(0)
        if Int32(by) < seg1:
            rank = first_rank + Int32(by)
            l_begin = band_a
        elif Int32(by) - seg1 < first_rank:
            rank = Int32(by) - seg1
            l_begin = band_a + Int32(1)
        seq = Int32(0)
        start = Int32(0)
        end = Int32(0)
        tiles_s = Int32(0)
        l_end = Int32(0)
        if rank >= Int32(0):
            seq = sorted_seq[rank].to(Int32)
            start = cu_seqlens[seq].to(Int32)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            tiles_s = cutlass.min(
                (cutlass.max(Int32(0), end - start) + Int32(_CHUNK - 1))
                // Int32(_CHUNK),
                Int32(self.tiles_capacity),
            )
            l_begin = cutlass.min(l_begin, tiles_s)
        stage_bytes = REC.V - self.record_skip + vd * 32
        allocator = cutlass.utils.SmemAllocator()
        # Band positions of this CTA's local tiles l_begin .. l_begin + WT.
        s_band = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_tiles + 1,), stride=(1,)),
            byte_alignment=16,
        )
        s_stage = allocator.allocate_tensor(
            element_type=cutlass.Int8,
            layout=cute.make_layout((self.stages * stage_bytes,), stride=(1,)),
            byte_alignment=128,
        )
        out_addr = Int32(0)
        if cutlass.const_expr(not self.is_gdn):
            s_out = allocator.allocate_tensor(
                element_type=BFloat16,
                layout=cute.make_layout((_CHUNK * vd,), stride=(1,)),
                byte_alignment=128,
            )
            out_addr = shared_ptr_to_u32(s_out.iterator)
        # Cross-warp reduction buffers, only with a key split.
        s_red = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (2 * self.mma_warps * 256 if self.k_split > 1 else 4,), stride=(1,)
            ),
            byte_alignment=128,
        )
        mbar = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((2 * self.stages,), stride=(1,)),
            byte_alignment=8,
        )
        stage_base = shared_ptr_to_u32(s_stage.iterator)
        red_base = shared_ptr_to_u32(s_red.iterator)
        red_a = red_base
        red_c = red_base + Int32(self.mma_warps * 256 * 4)
        full_bar = mbar.iterator
        empty_bar = mbar.iterator + self.stages
        finished_addr = Int32(0)
        if cutlass.const_expr(self.summary_mode in (2, 3, 5) and self.k_split == 1):
            finished_count = allocator.allocate_tensor(
                element_type=Int32,
                layout=cute.make_layout((1,), stride=(1,)),
                byte_alignment=4,
            )
            finished_addr = shared_ptr_to_u32(finished_count.iterator)
            if thread == Int32(0):
                finished_count[Int32(0)] = Int32(0)
        if thread == Int32(0):
            for stage_index in cutlass.range_constexpr(self.stages):
                _mbarrier_init_sm80(
                    shared_ptr_to_u32(full_bar + stage_index), Int32(32)
                )
                _mbarrier_init_sm80(
                    shared_ptr_to_u32(empty_bar + stage_index), Int32(self.mma_warps)
                )
        if rank >= Int32(0):
            entry = thread
            while entry < Int32(self.band_tiles + 1):
                band = cutlass.min(l_begin + entry, Int32(self.tiles_capacity + 1))
                s_band[entry] = band_base[band].to(Int32)
                entry += Int32(self.threads)
        cute.arch.sync_threads()
        # Last local tile of this window: the first band whose position
        # reaches the window end (at most WT bands lie in a window).
        l_end = l_begin
        if rank >= Int32(0):
            # Smallest staged entry whose position reaches the window end;
            # entries past the sequence's tiles are excluded by the clamp.
            span = cutlass.min(tiles_s - l_begin, Int32(self.band_tiles))
            low = Int32(0)
            high = span
            while high > low:
                mid = (low + high) >> Int32(1)
                if s_band[mid] + rank >= window_end:
                    high = mid
                else:
                    low = mid + Int32(1)
            l_end = l_begin + low
        has_tiles = l_end > l_begin
        if cutlass.const_expr(self.summary_mode != 0):
            has_tiles = has_tiles & (final_indices[seq] != Int32(0))

        head_elements = head.to(Int64) * Int64(_HEAD_DIM)
        split_elements = (split * Int32(vd)).to(Int64)
        v_chunks = self.v_chunks_per_row
        ring_base = (
            rank
            if cutlass.const_expr(self.linear_workspace)
            else (window & Int32(1)) * Int32(self.window_tiles) - window_begin + rank
        )
        expected_flag = (
            Int32(1) if cutlass.const_expr(self.linear_workspace) else window + Int32(1)
        )
        head_base = head.to(Int64) * Int64(_HEAD_DIM * _HEAD_DIM)

        if is_producer:
            # Producer: refill ring stages as they free up, once the
            # prepare kernel has published the tile. Lane 0 waits and
            # polls; every lane then issues its share of the copies.
            prod_phase = Int32(1)
            count = Int32(0)
            if has_tiles:
                can_terminate = cutlass.Boolean(False)
                if cutlass.const_expr(self.summary_mode == 5):
                    can_terminate = cutlass.Boolean(True)
                if cutlass.const_expr(
                    self.summary_mode in (2, 3) and self.k_split == 1
                ):
                    if not summary_local:
                        can_terminate = cutlass.Boolean(True)
                        item = lane
                        while item < l_end - l_begin:
                            record_index = (ring_base + s_band[item]).to(Int64) * Int64(
                                self.heads
                            ) + head.to(Int64)
                            finite_address = _pointer_address(
                                ws,
                                record_index * Int64(REC.BYTES)
                                + Int64(REC.SUMMARY_FINITE),
                            )
                            can_terminate = can_terminate & (
                                _ld_acquire_gpu_i32(finite_address) == Int32(0x3F800000)
                            )
                            item += Int32(32)
                        can_terminate = cute.arch.vote_all_sync(can_terminate)
                # The flag of the next tile is read right after the copies
                # of the current one are issued, so its latency overlaps the
                # wait for a free stage; a stale value falls back to a spin.
                seen = Int32(0)
                if lane == Int32(0):
                    first_flag = _pointer_address(
                        ready,
                        (ring_base + s_band[Int32(0)]).to(Int64) * Int64(self.heads)
                        + head.to(Int64),
                    )
                    seen = _ld_acquire_gpu_i32(first_flag)
                step = Int32(0)
                skip_copy = cutlass.Boolean(False)
                while (step < l_end - l_begin) & (not skip_copy):
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    ring_index = ring_base + s_band[step]
                    if lane == Int32(0):
                        empty_u32 = shared_ptr_to_u32(empty_bar + stage)
                        while _mbarrier_test_wait_sm80(empty_u32, prod_phase) == Int32(0):
                            pass
                    if lane == Int32(0):
                        flag = _pointer_address(
                            ready,
                            ring_index.to(Int64) * Int64(self.heads) + head.to(Int64),
                        )
                        while seen != expected_flag:
                            _nanosleep(Int32(128))
                            seen = _ld_acquire_gpu_i32(flag)
                        cute.arch.fence_acq_rel_cta()
                    cute.arch.sync_warp()
                    token_base = start + local * Int32(_CHUNK)
                    rows_live = cutlass.min(Int32(_CHUNK), end - token_base)
                    skip_copy = cutlass.Boolean(False)
                    if cutlass.const_expr(
                        self.summary_mode in (2, 3, 5) and self.k_split == 1
                    ):
                        if can_terminate:
                            finished_warps = Int32(0)
                            if lane == Int32(0):
                                finished_warps = atomic_add_shared_i32(
                                    finished_addr, Int32(0)
                                )
                            finished_warps = cute.arch.shuffle_sync(
                                finished_warps, Int32(0)
                            )
                            skip_copy = finished_warps == Int32(self.mma_warps)
                    if skip_copy:
                        # Consumers drain issued stages before this termination marker.
                        if lane == Int32(0):
                            st_shared_u32(
                                stage_base
                                + stage * Int32(stage_bytes)
                                + Int32(REC.SUMMARY_FINITE - self.record_skip),
                                Uint32(0x40000000),
                            )
                        cute.arch.sync_warp()
                        _mbarrier_arrive_sm80(shared_ptr_to_u32(full_bar + stage))
                    else:
                        self._issue_tile(
                            ws,
                            v,
                            stage_base + stage * Int32(stage_bytes),
                            ring_index,
                            head,
                            token_base,
                            rows_live,
                            head_elements,
                            split_elements,
                            v_stride,
                            shared_ptr_to_u32(full_bar + stage),
                            lane,
                            ~summary_local,
                        )
                    if lane == Int32(0):
                        if step + Int32(1) < l_end - l_begin:
                            next_flag = _pointer_address(
                                ready,
                                (ring_base + s_band[step + Int32(1)]).to(Int64)
                                * Int64(self.heads)
                                + head.to(Int64),
                            )
                            seen = _ld_acquire_gpu_i32(next_flag)
                    # Warm L2 with the value rows of a tile a few steps
                    # ahead: one lane per row, one line per v_split * 2 bytes.
                    ahead = local + Int32(_V_PREFETCH_TILES)
                    prefetch_values = cutlass.Boolean(True)
                    if cutlass.const_expr(self.summary_mode == 2):
                        prefetch_values = cutlass.Boolean(False)
                    if cutlass.const_expr(self.summary_mode == 3):
                        prefetch_values = summary_local
                    # Ring-indexed QKV only keeps two windows live, so linear
                    # lookahead (start + ahead * 16) would prefetch past the ring.
                    if (
                        cutlass.const_expr(not self.ring_qkv)
                        and (ahead < l_end) & prefetch_values
                    ):
                        if lane < Int32(_CHUNK):
                            row_token = start + ahead * Int32(_CHUNK) + lane
                            if row_token < end:
                                line = (
                                    row_token.to(Int64) * v_stride
                                    + head_elements
                                    + split_elements
                                )
                                for part in cutlass.range_constexpr(
                                    max(1, (self.v_split * 2) // 128)
                                ):
                                    _prefetch_l2(
                                        _pointer_address(v, line + Int64(part * 64))
                                    )
                    if stage == Int32(self.stages - 1):
                        prod_phase = prod_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)
        else:
            # State fragments: rows row0/row1, columns col_base.. of this head.
            row_local0 = group * Int32(16) + gid
            row0 = split * Int32(vd) + row_local0
            row1 = row0 + Int32(8)
            acc = cute.make_rmem_tensor((self.nb_blocks, 4), Float32)
            shadow = cute.make_rmem_tensor((self.kb_steps, 4), Uint32)
            parts = cute.make_rmem_tensor((4, 4), Float32)
            bfrag = cute.make_rmem_tensor((self.kb_steps, 4), Uint32)
            lam = cute.make_rmem_tensor((self.nb_blocks, 2), Float32)
            vp = cute.make_rmem_tensor((2, 4), Float32)
            u = cute.make_rmem_tensor((2, 4), Float32)
            out = cute.make_rmem_tensor((2, 4), Float32)
            cons_phase = Int32(0)
            count = Int32(0)
            if has_tiles:
                initial = Int64(initial_indices[seq])
                zero_state = cutlass.Boolean(False)
                zero_announced = cutlass.Boolean(False)
                converged = cutlass.Boolean(False)
                final = Int64(final_indices[seq.to(Int64) * final_stride])
                if cutlass.const_expr(self.summary_mode == 3):
                    if summary_local:
                        initial = Int64(0)
                        final += Int64(self.rows)
                checkpoint = Int64(checkpoint_indices[seq])
                offset = checkpoint_offsets[seq].to(Int32)
                for nb in cutlass.range_constexpr(self.nb_blocks):
                    acc[nb, 0] = Float32(0.0)
                    acc[nb, 1] = Float32(0.0)
                    acc[nb, 2] = Float32(0.0)
                    acc[nb, 3] = Float32(0.0)
                if l_begin == Int32(0):
                    if not self._is_null(initial):
                        self._load_state(
                            recurrent_state,
                            acc,
                            initial * slot_stride + head_base,
                            row0,
                            row1,
                            col_base,
                            tid,
                            streaming=(self.summary_mode == 0),
                        )
                else:
                    # Resume the running state left in the final slot.
                    self._load_state(
                        recurrent_state,
                        acc,
                        final * slot_stride + head_base,
                        row0,
                        row1,
                        col_base,
                        tid,
                        streaming=False,
                    )
                self._refresh_shadow(acc, shadow)
                # The guard is load-bearing: although the loop trip count is
                # zero when has_tiles is False, keeping the branch outside the
                # loop allows the compiler to schedule the steady-state loop
                # body without an extra prologue/epilogue path.
                if has_tiles:
                    step = Int32(0)
                    stop_summary = cutlass.Boolean(False)
                    while (step < l_end - l_begin) & (not stop_summary):
                        local = l_begin + step
                        stage = count % Int32(self.stages)
                        token_base = start + local * Int32(_CHUNK)
                        rows_live = cutlass.min(Int32(_CHUNK), end - token_base)
                        full_u32 = shared_ptr_to_u32(full_bar + stage)
                        if lane == Int32(0):
                            while _mbarrier_test_wait_sm80(full_u32, cons_phase) == Int32(0):
                                pass
                        cute.arch.sync_warp()
                        stage_addr = stage_base + stage * Int32(stage_bytes)
                        qt_addr = stage_addr + Int32(REC.Q_TILDE - self.record_skip)
                        kt_addr = stage_addr + Int32(REC.K_TILDE - self.record_skip)
                        kr_addr = stage_addr + Int32(REC.K_R - self.record_skip)
                        inv_addr = stage_addr + Int32(REC.INV - self.record_skip)
                        mqk_addr = stage_addr + Int32(REC.MQK - self.record_skip)
                        lam_addr = stage_addr + Int32(REC.LAMBDA_C - self.record_skip)
                        beta_addr = stage_addr + Int32(REC.BETA - self.record_skip)
                        v_addr = stage_addr + Int32(REC.V - self.record_skip)

                        do_math = cutlass.Boolean(True)
                        stop_summary = cutlass.Boolean(False)
                        if cutlass.const_expr(self.summary_mode == 5):
                            marker = ld_shared_f32(
                                stage_addr + Int32(REC.SUMMARY_FINITE)
                            )
                            stop_summary = marker == Float32(2.0)
                            do_math = ~converged
                        if cutlass.const_expr(
                            self.summary_mode in (2, 3) and self.k_split == 1
                        ):
                            if not summary_local:
                                finite = ld_shared_f32(
                                    stage_addr
                                    + Int32(REC.SUMMARY_FINITE - self.record_skip)
                                )
                                stop_summary = finite == Float32(2.0)
                                do_math = ~(
                                    zero_state
                                    & ((finite == Float32(1.0)) | stop_summary)
                                )
                        if do_math:
                            zero_state = cutlass.Boolean(False)
                            # Phase A: partial v'^T over this warp's key columns.
                            # Four accumulator chains retain their reduction order.
                            tok_a = (matrix >> Int32(1)) * Int32(8) + matrix_row
                            for chain in cutlass.range_constexpr(4):
                                for item in cutlass.range_constexpr(4):
                                    parts[chain, item] = Float32(0.0)
                            for operand_group in cutlass.range_constexpr(
                                self.kb_steps // 2
                            ):
                                for kb in cutlass.range_constexpr(
                                    2 * operand_group, 2 * operand_group + 2
                                ):
                                    logical_chunk = (
                                        chunk_base + Int32(kb * 2) + (matrix & Int32(1))
                                    )
                                    physical = logical_chunk ^ (tok_a & Int32(7))
                                    (
                                        bfrag[kb % 2, 0],
                                        bfrag[kb % 2, 1],
                                        bfrag[kb % 2, 2],
                                        bfrag[kb % 2, 3],
                                    ) = ldmatrix_m8n8x4_b16(
                                        kt_addr
                                        + tok_a * Int32(256)
                                        + physical * Int32(16)
                                    )
                                for kb in cutlass.range_constexpr(
                                    2 * operand_group, 2 * operand_group + 2
                                ):
                                    for half in cutlass.range_constexpr(2):
                                        chain = 2 * (kb % 2) + half
                                        (
                                            parts[chain, 0],
                                            parts[chain, 1],
                                            parts[chain, 2],
                                            parts[chain, 3],
                                        ) = bf16_mma_m16n8k16_f32(
                                            parts[chain, 0],
                                            parts[chain, 1],
                                            parts[chain, 2],
                                            parts[chain, 3],
                                            shadow[kb, 0],
                                            shadow[kb, 1],
                                            shadow[kb, 2],
                                            shadow[kb, 3],
                                            bfrag[kb % 2, 2 * half],
                                            bfrag[kb % 2, 2 * half + 1],
                                        )
                            for half in cutlass.range_constexpr(2):
                                for item in cutlass.range_constexpr(4):
                                    vp[half, item] = (
                                        parts[half, item] + parts[2 + half, item]
                                    )
                            if cutlass.const_expr(self.k_split > 1):
                                self._group_reduce(vp, red_a, group, kq, lane)
                            # v^T in accumulator layout: one transposed ldmatrix of the
                            # group's sixteen value columns (rows tok, cols v).
                            v_tok = (matrix & Int32(1)) * Int32(8) + matrix_row
                            r0, r1, r2, r3 = ldmatrix_m8n8x4_trans_b16(
                                v_addr
                                + group * Int32(512)
                                + v_tok * Int32(32)
                                + (matrix >> Int32(1)) * Int32(16)
                            )
                            beta_lo = beta_addr + tid * Int32(8)
                            beta00, beta01 = _ld_shared_v2_f32(beta_lo)
                            beta10, beta11 = _ld_shared_v2_f32(beta_lo + Int32(32))
                            square_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
                            square_addr = square_row * Int32(32) + (
                                matrix & Int32(1)
                            ) * Int32(16)
                            inv0, inv1, inv2, inv3 = ldmatrix_m8n8x4_b16(
                                inv_addr + square_addr
                            )
                            v00, v01 = _bf16x2_to_f32x2(r0)
                            v10, v11 = _bf16x2_to_f32x2(r1)
                            v02, v03 = _bf16x2_to_f32x2(r2)
                            v12, v13 = _bf16x2_to_f32x2(r3)
                            vp[0, 0] = (v00 - vp[0, 0]) * beta00
                            vp[0, 1] = (v01 - vp[0, 1]) * beta01
                            vp[0, 2] = (v02 - vp[0, 2]) * beta00
                            vp[0, 3] = (v03 - vp[0, 3]) * beta01
                            vp[1, 0] = (v10 - vp[1, 0]) * beta10
                            vp[1, 1] = (v11 - vp[1, 1]) * beta11
                            vp[1, 2] = (v12 - vp[1, 2]) * beta10
                            vp[1, 3] = (v13 - vp[1, 3]) * beta11
                            a_vp0 = pack_f32x2_to_bfloat2(vp[0, 0], vp[0, 1])
                            a_vp1 = pack_f32x2_to_bfloat2(vp[0, 2], vp[0, 3])
                            a_vp2 = pack_f32x2_to_bfloat2(vp[1, 0], vp[1, 1])
                            a_vp3 = pack_f32x2_to_bfloat2(vp[1, 2], vp[1, 3])

                            # Phase B: U^T = v'^T INV^T (every warp of the group).
                            u[0, 0], u[0, 1], u[0, 2], u[0, 3] = bf16_mma_m16n8k16_f32(
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                a_vp0,
                                a_vp1,
                                a_vp2,
                                a_vp3,
                                inv0,
                                inv1,
                            )
                            u[1, 0], u[1, 1], u[1, 2], u[1, 3] = bf16_mma_m16n8k16_f32(
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                a_vp0,
                                a_vp1,
                                a_vp2,
                                a_vp3,
                                inv2,
                                inv3,
                            )
                            a_u0 = pack_f32x2_to_bfloat2(u[0, 0], u[0, 1])
                            a_u1 = pack_f32x2_to_bfloat2(u[0, 2], u[0, 3])
                            a_u2 = pack_f32x2_to_bfloat2(u[1, 0], u[1, 1])
                            a_u3 = pack_f32x2_to_bfloat2(u[1, 2], u[1, 3])

                            # Phase C: out^T = U^T Mqk^T + S^T q~^T over this warp's
                            # columns. The U^T Mqk^T product seeds two of the four
                            # chains (kq == 0 only); the rest is as in phase A.
                            if cutlass.const_expr(self.summary_mode in (0, 4, 5)):
                                for chain in cutlass.range_constexpr(4):
                                    for item in cutlass.range_constexpr(4):
                                        parts[chain, item] = Float32(0.0)
                                if group_lead:
                                    b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                                        mqk_addr + square_addr
                                    )
                                    (
                                        parts[0, 0],
                                        parts[0, 1],
                                        parts[0, 2],
                                        parts[0, 3],
                                    ) = bf16_mma_m16n8k16_f32(
                                        Float32(0.0),
                                        Float32(0.0),
                                        Float32(0.0),
                                        Float32(0.0),
                                        a_u0,
                                        a_u1,
                                        a_u2,
                                        a_u3,
                                        b0,
                                        b1,
                                    )
                                    (
                                        parts[1, 0],
                                        parts[1, 1],
                                        parts[1, 2],
                                        parts[1, 3],
                                    ) = bf16_mma_m16n8k16_f32(
                                        Float32(0.0),
                                        Float32(0.0),
                                        Float32(0.0),
                                        Float32(0.0),
                                        a_u0,
                                        a_u1,
                                        a_u2,
                                        a_u3,
                                        b2,
                                        b3,
                                    )
                                for operand_group in cutlass.range_constexpr(
                                    self.kb_steps // 2
                                ):
                                    for kb in cutlass.range_constexpr(
                                        2 * operand_group, 2 * operand_group + 2
                                    ):
                                        logical_chunk = (
                                            chunk_base
                                            + Int32(kb * 2)
                                            + (matrix & Int32(1))
                                        )
                                        physical = logical_chunk ^ (tok_a & Int32(7))
                                        (
                                            bfrag[kb % 2, 0],
                                            bfrag[kb % 2, 1],
                                            bfrag[kb % 2, 2],
                                            bfrag[kb % 2, 3],
                                        ) = ldmatrix_m8n8x4_b16(
                                            qt_addr
                                            + tok_a * Int32(256)
                                            + physical * Int32(16)
                                        )
                                    for kb in cutlass.range_constexpr(
                                        2 * operand_group, 2 * operand_group + 2
                                    ):
                                        for half in cutlass.range_constexpr(2):
                                            chain = 2 * (kb % 2) + half
                                            (
                                                parts[chain, 0],
                                                parts[chain, 1],
                                                parts[chain, 2],
                                                parts[chain, 3],
                                            ) = bf16_mma_m16n8k16_f32(
                                                parts[chain, 0],
                                                parts[chain, 1],
                                                parts[chain, 2],
                                                parts[chain, 3],
                                                shadow[kb, 0],
                                                shadow[kb, 1],
                                                shadow[kb, 2],
                                                shadow[kb, 3],
                                                bfrag[kb % 2, 2 * half],
                                                bfrag[kb % 2, 2 * half + 1],
                                            )
                                for half in cutlass.range_constexpr(2):
                                    for item in cutlass.range_constexpr(4):
                                        out[half, item] = (
                                            parts[half, item] + parts[2 + half, item]
                                        )
                                if cutlass.const_expr(self.k_split > 1):
                                    self._group_reduce(out, red_c, group, kq, lane)
                                if group_lead:
                                    # Phase A has consumed this group's V tile; reuse it for output.
                                    # Transpose the 16x16 BF16 output tile through shared memory
                                    # using SM80 scalar shared stores.
                                    pair_r = (lane & Int32(3)) * Int32(2)
                                    col_g = lane >> Int32(2)
                                    if cutlass.const_expr(self.is_gdn):
                                        sm80_base = v_addr + group * Int32(512)
                                        row_bytes = Int32(32)
                                        c0_off = col_g * Int32(2)
                                        c1_off = (col_g + Int32(8)) * Int32(2)
                                    else:
                                        sm80_base = out_addr
                                        row_bytes = Int32(vd * 2)
                                        c0_off = (group * Int32(16) + col_g) * Int32(2)
                                        c1_off = (group * Int32(16) + col_g + Int32(8)) * Int32(2)
                                    _st_shared_bf16(
                                        sm80_base + pair_r * row_bytes + c0_off,
                                        BFloat16(out[0, 0]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + (pair_r + Int32(1)) * row_bytes + c0_off,
                                        BFloat16(out[0, 1]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + pair_r * row_bytes + c1_off,
                                        BFloat16(out[0, 2]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + (pair_r + Int32(1)) * row_bytes + c1_off,
                                        BFloat16(out[0, 3]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + (pair_r + Int32(8)) * row_bytes + c0_off,
                                        BFloat16(out[1, 0]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + (pair_r + Int32(9)) * row_bytes + c0_off,
                                        BFloat16(out[1, 1]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + (pair_r + Int32(8)) * row_bytes + c1_off,
                                        BFloat16(out[1, 2]),
                                    )
                                    _st_shared_bf16(
                                        sm80_base + (pair_r + Int32(9)) * row_bytes + c1_off,
                                        BFloat16(out[1, 3]),
                                    )
                                    cute.arch.sync_warp()
                                    store_row = lane >> Int32(1)
                                    store_chunk = group * Int32(2) + (lane & Int32(1))
                                    if store_row < rows_live:
                                        output_copy_addr = (
                                            v_addr
                                            + group * Int32(512)
                                            + store_row * Int32(32)
                                            + (lane & Int32(1)) * Int32(16)
                                        )
                                        if cutlass.const_expr(not self.is_gdn):
                                            output_copy_addr = out_addr + (
                                                store_row * Int32(v_chunks)
                                                + store_chunk
                                            ) * Int32(16)
                                        c0, c1, c2, c3 = ld_shared_v4_u32(
                                            output_copy_addr
                                        )
                                        o_tok = (
                                            (
                                                (ring_base + s_band[step])
                                                * Int32(_CHUNK)
                                                + store_row
                                            ).to(Int64)
                                            if cutlass.const_expr(self.ring_out)
                                            else (token_base + store_row).to(Int64)
                                        )
                                        element = (
                                            o_tok * out_stride
                                            + head_elements
                                            + split_elements
                                            + (store_chunk * Int32(8)).to(Int64)
                                        )
                                        st_global_v4_u32(
                                            _pointer_address(output, element),
                                            c0,
                                            c1,
                                            c2,
                                            c3,
                                        )

                            # Phase D: S^T <- S^T * lambda_c[k] + U^T k_r over this warp's columns.
                            tok_d = (matrix & Int32(1)) * Int32(8) + matrix_row
                            for pair in cutlass.range_constexpr(self.nb_blocks // 2):
                                logical_chunk = (
                                    chunk_base + Int32(pair * 2) + (matrix >> Int32(1))
                                )
                                physical = logical_chunk ^ (tok_d & Int32(7))
                                (
                                    bfrag[pair, 0],
                                    bfrag[pair, 1],
                                    bfrag[pair, 2],
                                    bfrag[pair, 3],
                                ) = ldmatrix_m8n8x4_trans_b16(
                                    kr_addr + tok_d * Int32(256) + physical * Int32(16)
                                )
                            scalar_lambda = Float32(0.0)
                            if cutlass.const_expr(self.is_gdn):
                                scalar_lambda = ld_shared_f32(lam_addr)
                            else:
                                for nb in cutlass.range_constexpr(self.nb_blocks):
                                    kcol = col_base + Int32(nb * 8) + tid * Int32(2)
                                    lam[nb, 0], lam[nb, 1] = _ld_shared_v2_f32(
                                        lam_addr + kcol * Int32(4)
                                    )
                            # Pair p: scale its two blocks, issue their MMAs, then
                            # refresh the shadow of pair p - 2 (whose MMAs are done).
                            pairs = self.nb_blocks // 2
                            for pair in cutlass.range_constexpr(pairs):
                                for nb in cutlass.range_constexpr(
                                    2 * pair, 2 * pair + 2
                                ):
                                    lambda0, lambda1 = scalar_lambda, scalar_lambda
                                    if cutlass.const_expr(not self.is_gdn):
                                        lambda0, lambda1 = lam[nb, 0], lam[nb, 1]
                                    acc[nb, 0] = acc[nb, 0] * lambda0
                                    acc[nb, 1] = acc[nb, 1] * lambda1
                                    acc[nb, 2] = acc[nb, 2] * lambda0
                                    acc[nb, 3] = acc[nb, 3] * lambda1
                                (
                                    acc[2 * pair, 0],
                                    acc[2 * pair, 1],
                                    acc[2 * pair, 2],
                                    acc[2 * pair, 3],
                                ) = bf16_mma_m16n8k16_f32(
                                    acc[2 * pair, 0],
                                    acc[2 * pair, 1],
                                    acc[2 * pair, 2],
                                    acc[2 * pair, 3],
                                    a_u0,
                                    a_u1,
                                    a_u2,
                                    a_u3,
                                    bfrag[pair, 0],
                                    bfrag[pair, 1],
                                )
                                (
                                    acc[2 * pair + 1, 0],
                                    acc[2 * pair + 1, 1],
                                    acc[2 * pair + 1, 2],
                                    acc[2 * pair + 1, 3],
                                ) = bf16_mma_m16n8k16_f32(
                                    acc[2 * pair + 1, 0],
                                    acc[2 * pair + 1, 1],
                                    acc[2 * pair + 1, 2],
                                    acc[2 * pair + 1, 3],
                                    a_u0,
                                    a_u1,
                                    a_u2,
                                    a_u3,
                                    bfrag[pair, 2],
                                    bfrag[pair, 3],
                                )
                                if cutlass.const_expr(pair >= 2):
                                    done = pair - 2
                                    shadow[done, 0] = pack_f32x2_to_bfloat2(
                                        acc[2 * done, 0], acc[2 * done, 1]
                                    )
                                    shadow[done, 1] = pack_f32x2_to_bfloat2(
                                        acc[2 * done, 2], acc[2 * done, 3]
                                    )
                                    shadow[done, 2] = pack_f32x2_to_bfloat2(
                                        acc[2 * done + 1, 0], acc[2 * done + 1, 1]
                                    )
                                    shadow[done, 3] = pack_f32x2_to_bfloat2(
                                        acc[2 * done + 1, 2], acc[2 * done + 1, 3]
                                    )
                            for done in cutlass.range_constexpr(
                                max(0, pairs - 2), pairs
                            ):
                                shadow[done, 0] = pack_f32x2_to_bfloat2(
                                    acc[2 * done, 0], acc[2 * done, 1]
                                )
                                shadow[done, 1] = pack_f32x2_to_bfloat2(
                                    acc[2 * done, 2], acc[2 * done, 3]
                                )
                                shadow[done, 2] = pack_f32x2_to_bfloat2(
                                    acc[2 * done + 1, 0], acc[2 * done + 1, 1]
                                )
                                shadow[done, 3] = pack_f32x2_to_bfloat2(
                                    acc[2 * done + 1, 2], acc[2 * done + 1, 3]
                                )
                            if cutlass.const_expr(
                                self.summary_mode in (2, 3) and self.k_split == 1
                            ):
                                if (not summary_local) & (
                                    (step & Int32(1)) == Int32(1)
                                ):
                                    all_zero = cutlass.Boolean(True)
                                    for nb in cutlass.range_constexpr(self.nb_blocks):
                                        for item in cutlass.range_constexpr(4):
                                            all_zero = all_zero & (
                                                acc[nb, item] == Float32(0.0)
                                            )
                                    zero_state = cute.arch.vote_all_sync(all_zero)
                            if cutlass.const_expr(self.summary_mode in (4, 5)):
                                if local == Int32(_CONVERGENCE_TOKENS // _CHUNK - 1):
                                    probe_slot = Int64(2 + 3 * self.rows) + seq.to(
                                        Int64
                                    )
                                    if cutlass.const_expr(self.summary_mode == 4):
                                        self._store_state(
                                            recurrent_state,
                                            acc,
                                            probe_slot * slot_stride + head_base,
                                            row0,
                                            row1,
                                            col_base,
                                            tid,
                                            streaming=False,
                                        )
                                    else:
                                        equal = cutlass.Boolean(True)
                                        for nb in cutlass.range_constexpr(
                                            self.nb_blocks
                                        ):
                                            col = (
                                                col_base
                                                + Int32(nb * 8)
                                                + tid * Int32(2)
                                            )
                                            for item in cutlass.range_constexpr(4):
                                                row = row0 if item < 2 else row1
                                                address = (
                                                    probe_slot * slot_stride
                                                    + head_base
                                                    + row.to(Int64) * Int64(_HEAD_DIM)
                                                    + col.to(Int64)
                                                    + Int64(item % 2)
                                                )
                                                value = Float32(
                                                    recurrent_state[address]
                                                )
                                                equal = equal & (
                                                    _f32_bits(acc[nb, item])
                                                    == _f32_bits(value)
                                                )
                                        converged = cute.arch.vote_all_sync(equal)
                                        if converged:
                                            if lane == Int32(0):
                                                atomic_add_shared_i32(
                                                    finished_addr, Int32(1)
                                                )
                        if cutlass.const_expr(
                            self.summary_mode in (2, 3) and self.k_split == 1
                        ):
                            if (not summary_local) & zero_state & (not zero_announced):
                                if lane == Int32(0):
                                    atomic_add_shared_i32(finished_addr, Int32(1))
                                zero_announced = cutlass.Boolean(True)
                        cute.arch.sync_warp()
                        if lane == Int32(0):
                            _mbarrier_arrive_sm80(shared_ptr_to_u32(empty_bar + stage))
                        if stage == Int32(self.stages - 1):
                            cons_phase = cons_phase ^ Int32(1)
                        count += Int32(1)
                        step += Int32(1)

                        if cutlass.const_expr(self.checkpoint_export):
                            if (
                                (offset > Int32(0))
                                & ((local + Int32(1)) * Int32(_CHUNK) == offset)
                                & (not converged)
                            ):
                                if not self._is_null(checkpoint):
                                    self._store_state(
                                        recurrent_state,
                                        acc,
                                        checkpoint * slot_stride + head_base,
                                        row0,
                                        row1,
                                        col_base,
                                        tid,
                                        streaming=(self.summary_mode == 0),
                                    )
                    # Final state, or the running state for the next window.
                    if cutlass.const_expr(self.summary_mode == 5):
                        if converged:
                            local_slot = Int64(2 + self.rows) + seq.to(Int64)
                            self._load_state(
                                recurrent_state,
                                acc,
                                local_slot * slot_stride + head_base,
                                row0,
                                row1,
                                col_base,
                                tid,
                                streaming=True,
                            )
                    if not self._is_null(final):
                        self._store_state(
                            recurrent_state,
                            acc,
                            final * slot_stride + head_base,
                            row0,
                            row1,
                            col_base,
                            tid,
                            streaming=(
                                self.summary_mode == 0
                                and self.tiles_capacity <= self.window_tiles
                            ),
                        )
            # Empty sequences (ranks past the tiled ones) copy initial to
            # final in window 0.
            if window == Int32(0):
                empty_rank = tiled_seqs + Int32(by)
                while empty_rank < live_seqs:
                    empty_seq = sorted_seq[empty_rank].to(Int32)
                    empty_initial = Int64(initial_indices[empty_seq])
                    empty_final = Int64(
                        final_indices[empty_seq.to(Int64) * final_stride]
                    )
                    if not self._is_null(empty_final):
                        for nb in cutlass.range_constexpr(self.nb_blocks):
                            acc[nb, 0] = Float32(0.0)
                            acc[nb, 1] = Float32(0.0)
                            acc[nb, 2] = Float32(0.0)
                            acc[nb, 3] = Float32(0.0)
                        if not self._is_null(empty_initial):
                            self._load_state(
                                recurrent_state,
                                acc,
                                empty_initial * slot_stride + head_base,
                                row0,
                                row1,
                                col_base,
                                tid,
                                streaming=(self.summary_mode == 0),
                            )
                        self._store_state(
                            recurrent_state,
                            acc,
                            empty_final * slot_stride + head_base,
                            row0,
                            row1,
                            col_base,
                            tid,
                            streaming=(self.summary_mode == 0),
                        )
                    empty_rank += Int32(self.rows)



def _caps_from_query(query: GdnPrefillQuery, ordinal: int) -> Caps:
    return Caps(
        device=torch.device("cuda", ordinal),
        max_tokens=query.max_tokens,
        max_seqs=query.max_seqs,
        max_state_slots=query.max_state_slots,
        key_heads=query.key_heads,
        value_heads=query.value_heads,
        head_dim=query.head_dim,
        model_dtype=getattr(torch, query.model_dtype),
        state_dtype=getattr(torch, query.state_dtype),
        intermediate_dtype=getattr(torch, query.intermediate_dtype),
        qk_l2norm=query.qk_l2norm,
        checkpoint_export=query.checkpoint_export,
        recurrence_policy=query.recurrence_policy,
        null_state_index=query.null_state_index,
    )


def compile_prefill_kernels(
    layout: _Layout,
    query: GdnPrefillQuery,
    ordinal: int,
) -> tuple[Callable[..., None], Callable[..., None], Callable[..., None]]:
    """Compile and cache SM8x GDN prefill prologue, prepare, and recurrence kernels."""
    caps = layout.caps
    a_log_dtype = getattr(torch, query.a_log_dtype)
    dt_bias_dtype = getattr(torch, query.dt_bias_dtype)
    idx_dtype = getattr(torch, query.state_indices_dtype)
    a_log_type = _numeric_type(a_log_dtype)
    dt_bias_type = _numeric_type(dt_bias_dtype)
    idx_type = _numeric_type(idx_dtype)
    linear_workspace = bool(getattr(layout, "linear_workspace", False))

    with torch.cuda.device(ordinal):
        # 1. Prologue
        flag_count = (
            caps.tiles_capacity * caps.heads
            if linear_workspace
            else layout.workspace_windows * layout.window_tiles * caps.heads
        )
        p_key = (
            "prologue",
            caps.max_seqs,
            caps.tiles_capacity,
            layout.window_tiles,
            layout.max_windows,
            flag_count,
            linear_workspace,
        )
        p_cache = (ordinal, *p_key)
        prologue_fn = _PROLOGUE_CACHE.get(p_cache)
        if prologue_fn is None:
            pk = _PrologueKernel(
                max_seqs=caps.max_seqs,
                tiles_capacity=caps.tiles_capacity,
                window_tiles=layout.window_tiles,
                max_windows=layout.max_windows,
                flag_count=flag_count,
            )
            raise_if_kernel_resolution_frozen("cute.compile", target=pk, cache_key=p_cache)
            raw_p = b12x_compile(
                pk,
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_prefill_sm8x.prologue", 1, p_key
                ),
            )

            def launch_prologue(active: Binding) -> None:
                run_compiled(
                    raw_p,
                    (
                        _pointer(active.cu_seqlens, Int32),
                        _pointer(active.num_seqs, Int32),
                        _pointer(active.band_base, Int32),
                        _pointer(active.sorted_seq, Int32),
                        _pointer(active.rank_of, Int32),
                        _pointer(active.pos_seq, Int32),
                        _pointer(active.pos_local, Int32),
                        _pointer(active.window_table, Int32),
                        _pointer(active.ready_flags, Int32),
                        Int32(active.seq_capacity),
                        current_cuda_stream(),
                    ),
                )

            attach_programs(launch_prologue, raw_p)
            _PROLOGUE_CACHE[p_cache] = launch_prologue
            prologue_fn = launch_prologue

        # 2. Prepare
        prep_key = (
            "prepare",
            caps.is_gdn,
            caps.key_heads,
            caps.heads,
            caps.tiles_capacity,
            layout.window_tiles,
            caps.qk_l2norm,
            query.a_log_dtype,
            query.dt_bias_dtype,
            linear_workspace,
        )
        prep_cache = (ordinal, *prep_key)
        prepare_fn = _PREPARE_CACHE.get(prep_cache)
        if prepare_fn is None:
            prepk = _PrepareKernel(
                heads=caps.heads,
                key_heads=caps.key_heads,
                is_gdn=caps.is_gdn,
                tiles_capacity=caps.tiles_capacity,
                window_tiles=layout.window_tiles,
                qk_l2norm=caps.qk_l2norm,
                a_log_type=a_log_type,
                dt_bias_type=dt_bias_type,
                ring_qkv=False,
                linear_workspace=linear_workspace,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=prepk, cache_key=prep_cache
            )
            raw_prep = b12x_compile(
                prepk,
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                _fake_pointer(a_log_type),
                _fake_pointer(dt_bias_type),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(BFloat16),
                _fake_pointer(Float32),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Float32(1.0),
                Float32(1.0),
                Float32(1.0),
                Int32(0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_prefill_sm8x.prepare", 1, prep_key
                ),
            )

            def launch_prepare(
                active: Binding,
                *,
                scale: float,
                gate_scale: float,
                eps: float,
                window: int,
            ) -> None:
                run_compiled(
                    raw_prep,
                    (
                        _pointer(active.q, BFloat16),
                        _pointer(active.k, BFloat16),
                        _pointer(active.raw_g, BFloat16),
                        _pointer(active.raw_beta, BFloat16),
                        _pointer(active.A_log, a_log_type),
                        _pointer(active.dt_bias, dt_bias_type),
                        _pointer(active.cu_seqlens, Int32),
                        _pointer(active.pos_seq, Int32),
                        _pointer(active.pos_local, Int32),
                        _pointer(active.ready_flags, Int32),
                        _pointer(active.ws.view(torch.bfloat16), BFloat16),
                        _pointer(active.ws.view(torch.float32), Float32),
                        Int64(active.q.stride(0)),
                        Int64(active.k.stride(0)),
                        Int64(active.raw_g.stride(0)),
                        Int64(active.raw_beta.stride(0)),
                        Int64(active.raw_beta.stride(1)),
                        Float32(scale),
                        Float32(gate_scale),
                        Float32(eps),
                        Int32(int(window)),
                        current_cuda_stream(),
                    ),
                )

            attach_programs(launch_prepare, raw_prep)
            _PREPARE_CACHE[prep_cache] = launch_prepare
            prepare_fn = launch_prepare

        # 3. Recurrence
        rec_key = (
            "recurrence",
            caps.heads,
            caps.tiles_capacity,
            layout.window_tiles,
            layout.max_windows,
            layout.recurrence_rows,
            caps.max_seqs,
            layout.v_split,
            layout.k_split,
            layout.stages,
            caps.checkpoint_export,
            caps.null_state_index,
            query.state_indices_dtype,
            caps.is_gdn,
            linear_workspace,
            layout.max_sequence_tiles,
        )
        rec_cache = (ordinal, *rec_key)
        recurrence_fn = _RECURRENCE_CACHE.get(rec_cache)
        if recurrence_fn is None:
            rk = _RecurrenceKernel(
                heads=caps.heads,
                tiles_capacity=caps.tiles_capacity,
                window_tiles=layout.window_tiles,
                rows=layout.recurrence_rows,
                seq_capacity=caps.max_seqs,
                v_split=layout.v_split,
                k_split=layout.k_split,
                stages=layout.stages,
                checkpoint_export=caps.checkpoint_export,
                null_state_index=caps.null_state_index,
                index_type=idx_type,
                summary_mode=0,
                max_sequence_tiles=layout.max_sequence_tiles,
                is_gdn=caps.is_gdn,
                ring_qkv=False,
                ring_out=False,
                linear_workspace=linear_workspace,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=rk, cache_key=rec_cache
            )
            raw_rec = b12x_compile(
                rk,
                _fake_pointer(BFloat16),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(idx_type),
                _fake_pointer(idx_type),
                _fake_pointer(idx_type),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                _fake_pointer(cutlass.Int8),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int32(0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdn_prefill_sm8x.recurrence", 2, rec_key
                ),
            )

            def launch_recurrence(active: Binding, *, window: int) -> None:
                run_compiled(
                    raw_rec,
                    (
                        _pointer(active.v, BFloat16),
                        _pointer(active.cu_seqlens, Int32),
                        _pointer(active.band_base, Int32),
                        _pointer(active.sorted_seq, Int32),
                        _pointer(active.window_table, Int32),
                        _pointer(active.initial_state_indices, idx_type),
                        _pointer(active.final_state_indices, idx_type),
                        _pointer(active.checkpoint_state_indices, idx_type),
                        _pointer(active.checkpoint_offsets, Int32),
                        _pointer(active.num_seqs, Int32),
                        _pointer(active.ready_flags, Int32),
                        _pointer(active.ws.view(torch.int8), cutlass.Int8),
                        _pointer(active.recurrent_state, Float32),
                        _pointer(active.output, BFloat16),
                        Int64(active.v.stride(0)),
                        Int64(active.output.stride(0)),
                        Int64(active.recurrent_state.stride(0)),
                        Int64(active.final_state_indices.stride(0)),
                        Int32(int(window)),
                        current_cuda_stream(),
                    ),
                )

            attach_programs(launch_recurrence, raw_rec)
            _RECURRENCE_CACHE[rec_cache] = launch_recurrence
            recurrence_fn = launch_recurrence

    return (prologue_fn, prepare_fn, recurrence_fn)


def run_prefill(
    binding: Binding,
    *,
    programs: tuple[Callable[..., None], Callable[..., None], Callable[..., None]],
    scale: float,
    eps: float,
    windows: int,
) -> None:
    """Execute prologue, then prepare and recurrence per window on the current stream."""
    prologue, prepare, recurrence = programs
    with torch.cuda.device(binding.output.device):
        prologue(binding)
        for window in range(windows):
            prepare(
                binding,
                scale=scale,
                gate_scale=0.0,
                eps=eps,
                window=window,
            )
            recurrence(binding, window=window)


@program_cache(scope="preparation")
def compile_prefill(query_payload, config_payload, ordinal: int) -> tuple:
    query = GdnPrefillQuery(**dict(query_payload))
    config = GdnPrefillConfig.from_config(FrozenMapping(config_payload))
    caps = _caps_from_query(query, ordinal)
    layout = _materialize_layout(caps, config)
    with torch.cuda.device(ordinal):
        return compile_prefill_kernels(layout, query, ordinal)


@dataclass(frozen=True)
class _GdnPrefillSm8xState:
    query: GdnPrefillQuery
    layout: _Layout
    programs: tuple
    parameter_dtypes: tuple[torch.dtype, torch.dtype, torch.dtype]

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _check(self, binding: Binding) -> None:
        if binding._state is not self.layout:
            raise ValueError("GDN prefill binding belongs to another prepared layout")
        actual = (
            binding.A_log.dtype,
            binding.dt_bias.dtype,
            binding.initial_state_indices.dtype,
        )
        if actual != self.parameter_dtypes:
            raise ValueError("GDN prefill parameter/index dtypes differ from preparation")
        for tname, tensor in (
            ("q", binding.q),
            ("k", binding.k),
            ("v", binding.v),
            ("output", binding.output),
        ):
            if tensor.is_cuda and (
                int(tensor.data_ptr()) % 16 != 0 or int(tensor.stride(0)) % 8 != 0
            ):
                raise ValueError(
                    f"SM8x GDN prefill requires 16-byte aligned {tname} pointer and row stride "
                    f"(got ptr%16={int(tensor.data_ptr()) % 16}, stride0={int(tensor.stride(0))})"
                )

    def bind(self, **kwargs) -> Binding:
        binding = _bind(self.layout, **kwargs)
        self._check(binding)
        return binding

    def run(
        self,
        binding: Binding,
        *,
        scale: float | None = None,
        eps: float = 1e-6,
        max_live_tokens: int | None = None,
        max_live_seqs: int | None = None,
    ) -> torch.Tensor:
        self._check(binding)
        scale_val, eps_val = _check_run_scalars(scale, eps)
        windows = self.layout.launched_windows(max_live_tokens, max_live_seqs)
        run_prefill(
            binding,
            programs=self.programs,
            scale=scale_val,
            eps=eps_val,
            windows=windows,
        )
        return binding.output


@torch.library.custom_op(
    "flare_sm8x::gdn_prefill",
    mutates_args=("scratch", "recurrent_state", "output"),
)
def gdn_prefill_out(
    scratch: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    scale: float,
    eps: float,
    max_live_tokens: int | None,
    max_live_seqs: int | None,
) -> None:
    p = plan_from_handle(plan_handle)
    state = require_prepared(p, COMPONENT_ID, q.device)
    binding = state.bind(
        _plan=p,
        scratch=scratch,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
    )
    state.run(
        binding,
        scale=scale,
        eps=eps,
        max_live_tokens=max_live_tokens,
        max_live_seqs=max_live_seqs,
    )


@gdn_prefill_out.register_fake
def _fake_gdn_prefill_out(
    scratch,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    recurrent_state,
    cu_seqlens,
    initial_state_indices,
    final_state_indices,
    checkpoint_state_indices,
    checkpoint_offsets,
    num_seqs,
    num_tokens,
    output,
    plan_handle,
    scale,
    eps,
    max_live_tokens,
    max_live_seqs,
) -> None:
    pass


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: GdnPrefillConfig | None = None,
) -> Plan:
    """Declare SM80/SM86/SM89 GDN prefill without compiling or allocating GPU storage."""
    if not isinstance(caps, Caps):
        raise TypeError("caps must be gdn_prefill_sm8x.Caps")
    if caps.intermediate_dtype != torch.bfloat16:
        raise ValueError(
            "SM8x GDN prefill requires intermediate_dtype=torch.bfloat16, "
            f"got {caps.intermediate_dtype}"
        )
    inv = FrozenMapping(invocation)
    if set(inv) - _PARAMETER_FIELDS:
        raise ValueError("unknown GDN prefill invocation metadata")
    query = _query(caps, inv)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "hyperflare_ampere_ada_recipes.components.gdn_prefill_sm8x:compile_prefill",
                replace(query, autotune_effort="default").to_dict(),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        layout = _materialize_layout(caps, config)
        staging = staging_memory(caps)
        return MemoryRequirements(
            scratch=layout.scratch_specs(),
            persistent=staging.persistent,
        )

    def materialize(selection, device):
        config = selection.config
        layout = _materialize_layout(caps, config)
        programs = compile_prefill(
            replace(query, autotune_effort="default").to_dict(),
            TUNING.encode_config(config),
            device.ordinal,
        )
        load_programs(programs)
        return _GdnPrefillSm8xState(
            query=query,
            layout=layout,
            programs=programs,
            parameter_dtypes=(
                getattr(torch, query.a_log_dtype),
                getattr(torch, query.dt_bias_dtype),
                getattr(torch, query.state_indices_dtype),
            ),
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=inv,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


def bind(prepared_plan: Plan, **kwargs) -> Binding:
    """Bind caller tensors to a prepared SM8x GDN prefill plan."""
    state = require_prepared(prepared_plan, COMPONENT_ID)
    return state.bind(_plan=prepared_plan, **kwargs)


def run(
    binding: Binding,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    max_live_tokens: int | None = None,
    max_live_seqs: int | None = None,
) -> torch.Tensor:
    """Run prepared SM80/SM86/SM89 chunked WY GDN prefill; CUDA-graph capture safe."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be gdn_prefill_sm8x.Binding")
    state = require_prepared(binding.plan, COMPONENT_ID, binding.output.device)
    state._check(binding)
    scale_val, eps_val = _check_run_scalars(scale, eps)
    state.layout.launched_windows(max_live_tokens, max_live_seqs)
    gdn_prefill_out(
        binding.scratch,
        binding.q,
        binding.k,
        binding.v,
        binding.a,
        binding.b,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.cu_seqlens,
        binding.initial_state_indices,
        binding.final_state_indices,
        binding.checkpoint_state_indices,
        binding.checkpoint_offsets,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        binding.plan.handle,
        scale_val,
        eps_val,
        max_live_tokens,
        max_live_seqs,
    )
    return binding.output


def clear_caches() -> None:
    """Clear in-process SM8x GDN prefill kernel caches."""
    _PROLOGUE_CACHE.clear()
    _PREPARE_CACHE.clear()
    _RECURRENCE_CACHE.clear()


__all__ = [
    "BACKEND",
    "Binding",
    "CHUNK_TOKENS",
    "COMPONENT_ID",
    "Caps",
    "DEFAULT_WINDOW_BYTES_BUDGET",
    "GdnPrefillConfig",
    "GdnPrefillQuery",
    "HEAD_DIM",
    "K_SPLIT_CHOICES",
    "Plan",
    "SM86_WINDOW_BYTES_BUDGET",
    "STAGE_CHOICES",
    "TUNING",
    "V_SPLIT_CHOICES",
    "WorkspaceRecord",
    "bind",
    "clear_caches",
    "compile_prefill",
    "compile_prefill_kernels",
    "default_window_tiles",
    "gdn_prefill_out",
    "invocation_from_tensors",
    "plan",
    "recurrence_shared_bytes",
    "run",
    "run_prefill",
    "staging_memory",
    "tiles_capacity",
]
