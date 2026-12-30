# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU-native, CUDA-graph-safe Dynamic-LRU EXL3 MUL1 SwiGLU routed MoE pool.

This component keeps all ``E`` uniform-bitrate EXL3 MUL1 experts in CUDA-mapped
pinned host memory (``MappedHostAllocation.device_view``) while maintaining a
GPU-resident VRAM cache of ``capacity`` expert slots (``1 <= capacity <= E``)
and a tiny (~6 KiB) GPU-resident LRU directory per layer.

Execution paths:

- **Decode / MTP (``tokens <= 16``):** 100% GPU-native and CUDA-graph-safe
  with zero Python control flow and zero host synchronization:
  1. ``DynamicLRURouteEvictKernel`` (1-CTA CuTe DSL SMEM-indexed kernel on
     SM80/SM86/SM89 for ``num_experts <= 2048, capacity <= 1024``, with
     ``_lru_route_and_evict_kernel`` Triton fallback otherwise): touches all
     resident hits first (anti-race invariant preventing in-batch eviction),
     selects oldest LRU victims via 64-bit monotonic timestamps for unique
     misses, updates ``eid_to_slot`` / ``slot_to_eid`` / ``slot_last_used``,
     and emits ``mapped_slot_ids`` + ``(miss_eids, miss_slots, miss_count)``.
  2. ``_pcie_fill_missed_experts_kernel`` (fixed grid): early-exits when
     ``miss_idx >= miss_count[0]`` (<1 us on 0-miss layers); otherwise copies
     missed experts' trellises from CUDA-mapped pinned host RAM into
     ``vram_pool`` slots and copies master scale vectors from VRAM.
  3. Unmodified :class:`PreparedEXL3SwiGLURoutedExperts` executing fused
     2-kernel SM80/SM86/SM89 ``exl3_small_m_moe`` on ``vram_pool``.

- **Prefill (``tokens > 16``):** executes without thrashing the decode LRU cache:
  - ``"staged"`` (default when ``capacity < num_experts``): double-buffered
    layer-ahead async VRAM staging. A 1-CTA planner on ``copy_stream`` fills
    any empty ``vram_pool`` slots on cold start (and leaves ``lru_state``
    strictly read-only once full), then a persistent 12-CTA Triton copy kernel
    streams the exact ``E - capacity`` cold experts sequentially over PCIe 4.0
    into one of two shared VRAM stage slabs while the main stream computes the
    previous layer at full HBM bandwidth.
  - ``"split"``: partitions routes read-only via ``eid_to_slot`` into
    VRAM-resident routes (run on ``vram_pool`` at full VRAM bandwidth) and
    cold routes (run on ``host_weights`` over PCIe), accumulating in FP32.
  - ``"host_direct"``: runs a single ``PreparedEXL3SwiGLURoutedExperts``
    directly over ``host_weights`` (all ``E`` experts).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
import weakref

import torch
import triton
import triton.language as tl

from .exl3 import (
    EXL3_EXPERT_BITS,
    EXL3SwiGLURoutedExpertsWeight,
    PreparedEXL3SwiGLURoutedExperts,
    _MAX_SMALL_M_MOE_TOKENS,
    _normalize_exl3_bits,
    retained_storage_context,
)

try:
    from ignition.preparation.rebuild_manifest import weight_container
except Exception:  # pragma: no cover - offline CPU unit tests without ignition
    def weight_container(_fields: tuple[str, ...]):
        def _wrap(cls):
            return cls

        return _wrap


_MAX_REGISTER_LRU_EXPERTS = 1024
_DEFAULT_FILL_BLOCKS_PER_EXPERT = 8
_DEFAULT_FILL_BLOCK_I64 = 1024
_DEFAULT_FILL_NUM_WARPS = 4
_STAGE_SLAB_ALIGN_BYTES = 256
_DEFAULT_STAGE_COPY_CTAS = 12
_DEFAULT_STAGE_COPY_BLOCK_I64 = 1024
_DEFAULT_STAGE_COPY_NUM_WARPS = 4


def _align_up(n: int, align: int = _STAGE_SLAB_ALIGN_BYTES) -> int:
    return (int(n) + align - 1) & ~(align - 1)


def _stage_slab_required_bytes(
    hw: EXL3SwiGLURoutedExpertsWeight, n_cold: int
) -> int:
    """Return the flat uint8 byte size needed to hold ``n_cold`` staged experts."""
    off = 0
    for field in (
        "gate_trellis",
        "up_trellis",
        "down_trellis",
        "gate_suh",
        "gate_svh",
        "up_suh",
        "up_svh",
        "down_suh",
        "down_svh",
    ):
        t = getattr(hw, field)
        per_expert_elems = 1
        for dim in t.shape[1:]:
            per_expert_elems *= int(dim)
        nbytes = int(n_cold) * per_expert_elems * int(t.element_size())
        off = _align_up(off + nbytes)
    return off


class _DynamicLRUPrefillStagePool:
    """Double-buffered VRAM slab pool + side copy stream for staged EXL3 prefill."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._max_slab_bytes = 0
        self._max_num_experts = 0
        self._max_capacity = 0
        self._max_n_cold = 0
        self.slabs: tuple[torch.Tensor, torch.Tensor] | None = None
        self.stage_eids: tuple[torch.Tensor, torch.Tensor] | None = None
        self.eid_to_stage: tuple[torch.Tensor, torch.Tensor] | None = None
        self.fill_vram_eids: tuple[torch.Tensor, torch.Tensor] | None = None
        self.fill_vram_slots: tuple[torch.Tensor, torch.Tensor] | None = None
        self.fill_vram_count: tuple[torch.Tensor, torch.Tensor] | None = None
        self.copy_stream = torch.cuda.Stream(device=device)
        self.events_ready = (torch.cuda.Event(), torch.cuda.Event())
        self.events_free = (torch.cuda.Event(), torch.cuda.Event())

    def reserve(
        self,
        *,
        slab_bytes: int,
        num_experts: int,
        capacity: int,
        n_cold: int,
    ) -> None:
        self._max_slab_bytes = max(self._max_slab_bytes, int(slab_bytes))
        self._max_num_experts = max(self._max_num_experts, int(num_experts))
        self._max_capacity = max(self._max_capacity, int(capacity))
        self._max_n_cold = max(self._max_n_cold, int(n_cold))

    def ensure_allocated(self) -> None:
        if self._max_slab_bytes <= 0:
            return
        with retained_storage_context():
            if self.slabs is None or self.slabs[0].numel() < self._max_slab_bytes:
                self.slabs = (
                    torch.empty((self._max_slab_bytes,), dtype=torch.uint8, device=self.device),
                    torch.empty((self._max_slab_bytes,), dtype=torch.uint8, device=self.device),
                )
            if self.stage_eids is None or self.stage_eids[0].numel() < self._max_n_cold:
                self.stage_eids = (
                    torch.empty((self._max_n_cold,), dtype=torch.int32, device=self.device),
                    torch.empty((self._max_n_cold,), dtype=torch.int32, device=self.device),
                )
            if self.eid_to_stage is None or self.eid_to_stage[0].numel() < self._max_num_experts:
                self.eid_to_stage = (
                    torch.full((self._max_num_experts,), -1, dtype=torch.int32, device=self.device),
                    torch.full((self._max_num_experts,), -1, dtype=torch.int32, device=self.device),
                )
            if self.fill_vram_eids is None or self.fill_vram_eids[0].numel() < self._max_capacity:
                self.fill_vram_eids = (
                    torch.empty((self._max_capacity,), dtype=torch.int32, device=self.device),
                    torch.empty((self._max_capacity,), dtype=torch.int32, device=self.device),
                )
                self.fill_vram_slots = (
                    torch.empty((self._max_capacity,), dtype=torch.int32, device=self.device),
                    torch.empty((self._max_capacity,), dtype=torch.int32, device=self.device),
                )
            if self.fill_vram_count is None:
                self.fill_vram_count = (
                    torch.zeros((1,), dtype=torch.int32, device=self.device),
                    torch.zeros((1,), dtype=torch.int32, device=self.device),
                )

    def stage_weight_views(
        self,
        slot: int,
        hw: EXL3SwiGLURoutedExpertsWeight,
        n_cold: int,
    ) -> EXL3SwiGLURoutedExpertsWeight:
        """Return zero-copy ``EXL3SwiGLURoutedExpertsWeight`` views sliced from ``slabs[slot]``."""
        self.ensure_allocated()
        assert self.slabs is not None
        slab = self.slabs[int(slot)]
        views: dict[str, torch.Tensor] = {}
        off = 0
        for field in (
            "gate_trellis",
            "up_trellis",
            "down_trellis",
            "gate_suh",
            "gate_svh",
            "up_suh",
            "up_svh",
            "down_suh",
            "down_svh",
        ):
            t = getattr(hw, field)
            shape = (int(n_cold), *(int(d) for d in t.shape[1:]))
            numel = 1
            for dim in shape:
                numel *= dim
            nbytes = numel * int(t.element_size())
            views[field] = slab[off : off + nbytes].view(t.dtype).view(shape)
            off = _align_up(off + nbytes)
        return EXL3SwiGLURoutedExpertsWeight(
            gate_trellis=views["gate_trellis"],
            gate_suh=views["gate_suh"],
            gate_svh=views["gate_svh"],
            up_trellis=views["up_trellis"],
            up_suh=views["up_suh"],
            up_svh=views["up_svh"],
            down_trellis=views["down_trellis"],
            down_suh=views["down_suh"],
            down_svh=views["down_svh"],
            gate_bits=hw.gate_bits,
            up_bits=hw.up_bits,
            down_bits=hw.down_bits,
            num_experts=int(n_cold),
            hidden_size=hw.hidden_size,
            intermediate_size=hw.intermediate_size,
            codebook=hw.codebook,
        )

    def disposable_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for pair in (
            self.slabs,
            self.stage_eids,
            self.eid_to_stage,
            self.fill_vram_eids,
            self.fill_vram_slots,
            self.fill_vram_count,
        ):
            if pair is not None:
                out.extend(pair)
        return tuple(out)

    def release(self) -> None:
        self.slabs = None
        self.stage_eids = None
        self.eid_to_stage = None
        self.fill_vram_eids = None
        self.fill_vram_slots = None
        self.fill_vram_count = None


class _DynamicLRUPrefillPool:
    """Session-shared prefill route/output scratch pool (reused across all layers)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._max_tk = 0
        self._max_out_elems = 0
        self._ids_dtype: torch.dtype | None = None
        self._wts_dtype: torch.dtype | None = None
        self._out_dtype: torch.dtype | None = None
        self._needs_split = False
        self._vram_out_by_dtype: dict[torch.dtype, torch.Tensor] = {}
        self.vram_ids: torch.Tensor | None = None
        self.vram_weights: torch.Tensor | None = None
        self.host_ids: torch.Tensor | None = None
        self.host_weights: torch.Tensor | None = None
        self.valid_ids: torch.Tensor | None = None
        self.vram_out: torch.Tensor | None = None

    def reserve(
        self,
        *,
        tk: int,
        out_elems: int,
        ids_dtype: torch.dtype,
        wts_dtype: torch.dtype,
        out_dtype: torch.dtype,
        needs_split: bool,
    ) -> None:
        self._max_tk = max(self._max_tk, int(tk))
        self._max_out_elems = max(self._max_out_elems, int(out_elems))
        self._ids_dtype = ids_dtype
        self._wts_dtype = wts_dtype
        self._out_dtype = out_dtype
        self._needs_split = self._needs_split or bool(needs_split)

    def ensure_allocated(self, out_dtype: torch.dtype | None = None) -> None:
        if self._max_tk <= 0:
            return
        assert self._ids_dtype is not None and self._wts_dtype is not None and self._out_dtype is not None
        dtype = self._out_dtype if out_dtype is None else out_dtype
        with retained_storage_context():
            if (
                self.host_ids is None
                or self.host_ids.numel() < self._max_tk
                or self.host_ids.dtype != self._ids_dtype
                or self.host_weights is None
                or self.host_weights.dtype != self._wts_dtype
            ):
                self.host_ids = torch.empty((self._max_tk,), dtype=self._ids_dtype, device=self.device)
                self.host_weights = torch.empty((self._max_tk,), dtype=self._wts_dtype, device=self.device)
            if self._needs_split:
                if (
                    self.vram_ids is None
                    or self.vram_ids.numel() < self._max_tk
                    or self.vram_ids.dtype != self._ids_dtype
                    or self.vram_weights is None
                    or self.vram_weights.dtype != self._wts_dtype
                ):
                    self.vram_ids = torch.empty((self._max_tk,), dtype=self._ids_dtype, device=self.device)
                    self.vram_weights = torch.empty((self._max_tk,), dtype=self._wts_dtype, device=self.device)
                if (
                    self.valid_ids is None
                    or self.valid_ids.numel() < self._max_tk
                    or self.valid_ids.dtype != self._ids_dtype
                ):
                    self.valid_ids = torch.empty((self._max_tk,), dtype=self._ids_dtype, device=self.device)
                if self._max_out_elems > 0:
                    v_out = self._vram_out_by_dtype.get(dtype)
                    if v_out is None or v_out.numel() < self._max_out_elems:
                        v_out = torch.empty((self._max_out_elems,), dtype=dtype, device=self.device)
                        self._vram_out_by_dtype[dtype] = v_out
                    self.vram_out = v_out

    def staging_out_buffer(self, dtype: torch.dtype) -> torch.Tensor:
        self.ensure_allocated(dtype)
        return self._vram_out_by_dtype[dtype]

    def disposable_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for t in (self.vram_ids, self.vram_weights, self.host_ids, self.host_weights, self.valid_ids):
            if t is not None:
                out.append(t)
        out.extend(self._vram_out_by_dtype.values())
        return tuple(out)

    def release(self) -> None:
        self.vram_ids = None
        self.vram_weights = None
        self.host_ids = None
        self.host_weights = None
        self.valid_ids = None
        self.vram_out = None
        self._vram_out_by_dtype.clear()
        self._max_tk = 0
        self._max_out_elems = 0
        self._needs_split = False


class _DynamicLRUSessionState:
    """Session-owned Dynamic-LRU prefill pools and workspace references."""

    def __init__(self) -> None:
        self._workspaces: dict[int, Any] = {}
        self._pools: dict[
            tuple[int, int, torch.dtype, torch.dtype], _DynamicLRUPrefillPool
        ] = {}
        self._stage_pools: dict[tuple[int, int], _DynamicLRUPrefillStagePool] = {}
        self._decode_copy_streams: dict[int, torch.cuda.Stream] = {}
        self._decode_scratch: list[torch.Tensor] = []

    def decode_copy_stream(self, device: torch.device) -> torch.cuda.Stream:
        dev = _indexed_cuda_device(device)
        idx = int(dev.index)
        stream = self._decode_copy_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=dev)
            self._decode_copy_streams[idx] = stream
        return stream

    def pool(
        self,
        device: torch.device,
        workspace: Any,
        *,
        ids_dtype: torch.dtype,
        wts_dtype: torch.dtype,
    ) -> _DynamicLRUPrefillPool:
        dev = _indexed_cuda_device(device)
        ws_key = 0 if workspace is None else id(workspace)
        if workspace is not None:
            self._workspaces[ws_key] = workspace
        key = (int(dev.index), ws_key, ids_dtype, wts_dtype)
        pool = self._pools.get(key)
        if pool is None:
            pool = _DynamicLRUPrefillPool(dev)
            self._pools[key] = pool
        return pool

    def stage_pool(self, device: torch.device, workspace: Any) -> _DynamicLRUPrefillStagePool:
        dev = _indexed_cuda_device(device)
        ws_key = 0 if workspace is None else id(workspace)
        if workspace is not None:
            self._workspaces[ws_key] = workspace
        key = (int(dev.index), ws_key)
        spool = self._stage_pools.get(key)
        if spool is None:
            spool = _DynamicLRUPrefillStagePool(dev)
            self._stage_pools[key] = spool
        return spool

    def record_decode_scratch(self, tensors: Sequence[torch.Tensor]) -> None:
        self._decode_scratch.extend(tensors)

    def disposable_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for pool in self._pools.values():
            out.extend(pool.disposable_tensors())
        for spool in self._stage_pools.values():
            out.extend(spool.disposable_tensors())
        out.extend(self._decode_scratch)
        return tuple(out)

    def release(self) -> None:
        for pool in self._pools.values():
            pool.release()
        for spool in self._stage_pools.values():
            spool.release()
        self._pools.clear()
        self._stage_pools.clear()
        self._decode_copy_streams.clear()
        self._workspaces.clear()
        self._decode_scratch.clear()


_SESSION_STATES: weakref.WeakKeyDictionary[Any, _DynamicLRUSessionState] = (
    weakref.WeakKeyDictionary()
)


def _get_session_state(session: Any) -> _DynamicLRUSessionState | None:
    if session is None:
        return None
    state = _SESSION_STATES.get(session)
    if state is None:
        state = _DynamicLRUSessionState()
        _SESSION_STATES[session] = state
    return state


def _record_decode_scratch(session: Any, tensors: Sequence[torch.Tensor]) -> None:
    state = _get_session_state(session)
    if state is not None:
        state.record_decode_scratch(tensors)


def exl3_dynamic_lru_disposable_tensors(session: Any) -> tuple[torch.Tensor, ...]:
    """Return all session-owned Dynamic-LRU scratch buffers for ``export_zero_ranges``."""
    state = _SESSION_STATES.get(session) if session is not None else None
    return () if state is None else state.disposable_tensors()


def release_exl3_dynamic_lru_session_state(session: Any) -> None:
    """Release all session-owned Dynamic-LRU prefill pools and decode scratch tracking."""
    if session is None:
        return
    try:
        state = _SESSION_STATES.pop(session, None)
    except TypeError:
        return
    if state is not None:
        state.release()


def _get_prefill_pool(
    session: Any,
    device: torch.device,
    workspace: Any,
    *,
    ids_dtype: torch.dtype,
    wts_dtype: torch.dtype,
) -> _DynamicLRUPrefillPool:
    state = _get_session_state(session)
    if state is None:
        return _DynamicLRUPrefillPool(_indexed_cuda_device(device))
    return state.pool(device, workspace, ids_dtype=ids_dtype, wts_dtype=wts_dtype)


def _get_stage_pool(
    session: Any, device: torch.device, workspace: Any
) -> _DynamicLRUPrefillStagePool:
    state = _get_session_state(session)
    if state is None:
        return _DynamicLRUPrefillStagePool(_indexed_cuda_device(device))
    return state.stage_pool(device, workspace)


def _get_decode_copy_stream(session: Any, device: torch.device) -> torch.cuda.Stream:
    state = _get_session_state(session)
    if state is None:
        return torch.cuda.Stream(device=_indexed_cuda_device(device))
    return state.decode_copy_stream(device)


def _validate_num_valid_tokens(
    num_valid_tokens: torch.Tensor,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if not isinstance(num_valid_tokens, torch.Tensor):
        raise ValueError(
            f"{name}: num_valid_tokens must be a torch.Tensor, got {type(num_valid_tokens).__name__}"
        )
    if num_valid_tokens.device != device:
        raise ValueError(
            f"{name}: num_valid_tokens must be on {device}, got {num_valid_tokens.device}"
        )
    if num_valid_tokens.dtype != torch.int32:
        raise ValueError(
            f"{name}: num_valid_tokens must have dtype torch.int32, got {num_valid_tokens.dtype}"
        )
    if num_valid_tokens.numel() < 1:
        raise ValueError(f"{name}: num_valid_tokens must have at least 1 element")
    return num_valid_tokens


def _indexed_cuda_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Dynamic-LRU EXL3 MoE requires a CUDA device, got {dev}")
    if dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def allocate_mapped_host_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
    *,
    write_combined: bool = True,
) -> Any:
    """Allocate a CUDA-mapped pinned host buffer returning a ``MappedHostAllocation``.

    The returned object exposes ``.host_view`` (CPU tensor) and ``.device_view``
    (CUDA tensor aliasing the mapped host memory). Callers MUST retain a
    reference to the returned allocation for as long as ``.device_view`` is used.
    """
    from ignition.preparation.storage_views import MappedHostAllocation

    dev = _indexed_cuda_device(device)
    return MappedHostAllocation(
        tuple(int(d) for d in shape),
        dtype,
        dev,
        write_combined=write_combined,
    )


def validate_dynamic_lru_config(
    *,
    num_experts: int,
    capacity: int,
    hidden_size: int,
    intermediate_size: int,
    gate_bits: int | float,
    up_bits: int | float,
    down_bits: int | float,
    codebook: str = "mul1",
    tokens: int | None = None,
    top_k: int | None = None,
    name: str = "dynamic_lru_moe",
) -> tuple[int | float, int | float, int | float]:
    """Validate uniform-bitrate Dynamic-LRU EXL3 MoE geometry and fail closed."""
    if int(num_experts) <= 0:
        raise ValueError(f"{name}: num_experts must be positive, got {num_experts}")
    if int(num_experts) > _MAX_REGISTER_LRU_EXPERTS:
        raise ValueError(
            f"{name}: num_experts={num_experts} exceeds register-resident LRU limit "
            f"{_MAX_REGISTER_LRU_EXPERTS}"
        )
    if not (1 <= int(capacity) <= int(num_experts)):
        raise ValueError(
            f"{name}: capacity must satisfy 1 <= capacity <= num_experts ({num_experts}), "
            f"got {capacity}"
        )
    if (
        int(hidden_size) <= 0
        or int(intermediate_size) <= 0
        or int(hidden_size) % 128 != 0
        or int(intermediate_size) % 128 != 0
    ):
        raise ValueError(
            f"{name}: hidden_size ({hidden_size}) and intermediate_size "
            f"({intermediate_size}) must be positive multiples of 128"
        )
    if str(codebook).strip().lower() != "mul1":
        raise ValueError(
            f"{name}: Dynamic-LRU EXL3 MoE requires codebook='mul1', got {codebook!r}"
        )
    g_bits = _normalize_exl3_bits(gate_bits, allowed=EXL3_EXPERT_BITS)
    u_bits = _normalize_exl3_bits(up_bits, allowed=EXL3_EXPERT_BITS)
    d_bits = _normalize_exl3_bits(down_bits, allowed=EXL3_EXPERT_BITS)

    if tokens is not None or top_k is not None:
        if tokens is None or top_k is None or int(tokens) <= 0 or int(top_k) <= 0:
            raise ValueError(
                f"{name}: tokens ({tokens}) and top_k ({top_k}) must both be positive"
            )
        if int(tokens) <= _MAX_SMALL_M_MOE_TOKENS:
            min_required = min(int(tokens) * int(top_k), int(num_experts))
            if int(capacity) < min_required:
                raise ValueError(
                    f"{name}: decode/MTP capacity ({capacity}) must be >= "
                    f"min(tokens * top_k, num_experts) ({min_required}) to guarantee "
                    f"zero in-batch eviction collisions"
                )
    return g_bits, u_bits, d_bits


def _validate_weight_pair(
    host_weights: EXL3SwiGLURoutedExpertsWeight,
    vram_pool: EXL3SwiGLURoutedExpertsWeight,
    lru_state: DynamicLRUExpertCacheState,
    capacity: int,
    *,
    name: str = "EXL3DynamicLRUSwiGLURoutedExpertsWeight",
) -> None:
    validate_dynamic_lru_config(
        num_experts=host_weights.num_experts,
        capacity=capacity,
        hidden_size=host_weights.hidden_size,
        intermediate_size=host_weights.intermediate_size,
        gate_bits=host_weights.gate_bits,
        up_bits=host_weights.up_bits,
        down_bits=host_weights.down_bits,
        codebook=host_weights.codebook,
        name=name,
    )
    if vram_pool.num_experts != capacity:
        raise ValueError(
            f"{name}: vram_pool.num_experts ({vram_pool.num_experts}) must match "
            f"capacity ({capacity})"
        )
    if (
        vram_pool.hidden_size != host_weights.hidden_size
        or vram_pool.intermediate_size != host_weights.intermediate_size
        or vram_pool.gate_bits != host_weights.gate_bits
        or vram_pool.up_bits != host_weights.up_bits
        or vram_pool.down_bits != host_weights.down_bits
        or str(vram_pool.codebook).strip().lower()
        != str(host_weights.codebook).strip().lower()
    ):
        raise ValueError(
            f"{name}: host_weights and vram_pool must share identical dimensions, "
            f"uniform bitrates, and codebook"
        )
    dev = host_weights.device
    if vram_pool.device != dev or lru_state.eid_to_slot.device != dev:
        raise ValueError(
            f"{name}: host_weights ({dev}), vram_pool ({vram_pool.device}), and "
            f"lru_state ({lru_state.eid_to_slot.device}) must share one CUDA device"
        )
    for field in (
        "gate_trellis",
        "up_trellis",
        "down_trellis",
        "gate_suh",
        "gate_svh",
        "up_suh",
        "up_svh",
        "down_suh",
        "down_svh",
    ):
        h_t = getattr(host_weights, field)
        v_t = getattr(vram_pool, field)
        if not h_t.is_contiguous() or not v_t.is_contiguous():
            raise ValueError(f"{name}: {field} must be contiguous on host_weights and vram_pool")
        if h_t.dtype != v_t.dtype:
            raise ValueError(
                f"{name}: {field} dtype mismatch: host={h_t.dtype}, vram={v_t.dtype}"
            )
        if tuple(h_t.shape[1:]) != tuple(v_t.shape[1:]):
            raise ValueError(
                f"{name}: {field} trailing shape mismatch: host={tuple(h_t.shape)}, "
                f"vram={tuple(v_t.shape)}"
            )
        if h_t.shape[0] != host_weights.num_experts or v_t.shape[0] != capacity:
            raise ValueError(
                f"{name}: {field} leading dim mismatch: host={h_t.shape[0]} "
                f"(expected {host_weights.num_experts}), vram={v_t.shape[0]} "
                f"(expected {capacity})"
            )
        if field.endswith("_trellis"):
            expert_nbytes = int(v_t[0].numel() * v_t.element_size())
            if expert_nbytes % 8 != 0:
                raise ValueError(
                    f"{name}: {field} per-expert byte size ({expert_nbytes}) must be divisible by 8"
                )
    if (
        tuple(lru_state.eid_to_slot.shape) != (host_weights.num_experts,)
        or lru_state.eid_to_slot.dtype != torch.int32
    ):
        raise ValueError(
            f"{name}: eid_to_slot must be int32[{host_weights.num_experts}], "
            f"got {lru_state.eid_to_slot.dtype}{tuple(lru_state.eid_to_slot.shape)}"
        )
    if (
        tuple(lru_state.slot_to_eid.shape) != (capacity,)
        or lru_state.slot_to_eid.dtype != torch.int32
    ):
        raise ValueError(
            f"{name}: slot_to_eid must be int32[{capacity}], "
            f"got {lru_state.slot_to_eid.dtype}{tuple(lru_state.slot_to_eid.shape)}"
        )
    if (
        tuple(lru_state.slot_last_used.shape) != (capacity,)
        or lru_state.slot_last_used.dtype != torch.int64
    ):
        raise ValueError(
            f"{name}: slot_last_used must be int64[{capacity}], "
            f"got {lru_state.slot_last_used.dtype}{tuple(lru_state.slot_last_used.shape)}"
        )
    if tuple(lru_state.lru_clock.shape) != (1,) or lru_state.lru_clock.dtype != torch.int64:
        raise ValueError(
            f"{name}: lru_clock must be int64[1], "
            f"got {lru_state.lru_clock.dtype}{tuple(lru_state.lru_clock.shape)}"
        )
    if tuple(lru_state.stats.shape) != (2,) or lru_state.stats.dtype != torch.int64:
        raise ValueError(
            f"{name}: stats must be int64[2], "
            f"got {lru_state.stats.dtype}{tuple(lru_state.stats.shape)}"
        )


def _validate_fill_tuning_params(
    *,
    fill_blocks_per_expert: int,
    fill_block_i64: int,
    fill_num_warps: int,
    name: str,
) -> None:
    """Validate Dynamic-LRU decode PCIe fill launch parameters and fail closed."""
    if fill_blocks_per_expert < 1:
        raise ValueError(
            f"{name}: fill_blocks_per_expert must be >= 1, got {fill_blocks_per_expert}"
        )
    if fill_block_i64 < 1 or (fill_block_i64 & (fill_block_i64 - 1)) != 0:
        raise ValueError(
            f"{name}: fill_block_i64 must be a positive power of two, got {fill_block_i64}"
        )
    if fill_num_warps < 1 or (fill_num_warps & (fill_num_warps - 1)) != 0:
        raise ValueError(
            f"{name}: fill_num_warps must be a positive power of two, got {fill_num_warps}"
        )


@dataclass(frozen=True)
class DynamicLRUExpertCacheState:
    """GPU-resident mutable LRU directory for one MoE layer (~6 KiB)."""

    eid_to_slot: torch.Tensor  # [E] int32
    slot_to_eid: torch.Tensor  # [cap] int32
    slot_last_used: torch.Tensor  # [cap] int64
    lru_clock: torch.Tensor  # [1] int64
    stats: torch.Tensor  # [2] int64: [total_valid_routes, total_misses]

    @classmethod
    def allocate(
        cls,
        num_experts: int,
        capacity: int,
        device: torch.device | str,
    ) -> DynamicLRUExpertCacheState:
        dev = _indexed_cuda_device(device)
        with retained_storage_context():
            eid_to_slot = torch.full((num_experts,), -1, dtype=torch.int32, device=dev)
            slot_to_eid = torch.full((capacity,), -1, dtype=torch.int32, device=dev)
            slot_last_used = torch.zeros((capacity,), dtype=torch.int64, device=dev)
            lru_clock = torch.zeros((1,), dtype=torch.int64, device=dev)
            stats = torch.zeros((2,), dtype=torch.int64, device=dev)
        return cls(
            eid_to_slot=eid_to_slot,
            slot_to_eid=slot_to_eid,
            slot_last_used=slot_last_used,
            lru_clock=lru_clock,
            stats=stats,
        )

    def reset_stats(self) -> None:
        self.stats.zero_()

    def snapshot_stats(self) -> tuple[int, int]:
        """Return ``(total_valid_routes, total_misses)`` (host sync; call outside graph)."""
        vals = self.stats.detach().cpu().tolist()
        return int(vals[0]), int(vals[1])

    def hit_rate(self) -> float:
        routes, misses = self.snapshot_stats()
        if routes <= 0:
            return 1.0
        return float(routes - misses) / float(routes)


@weight_container(("host_weights",))
@dataclass(frozen=True)
class EXL3DynamicLRUSwiGLURoutedExpertsWeight:
    """Uniform-bitrate EXL3 SwiGLU MoE backed by mapped host RAM + GPU-native LRU VRAM pool."""

    host_weights: EXL3SwiGLURoutedExpertsWeight
    vram_pool: EXL3SwiGLURoutedExpertsWeight
    lru_state: DynamicLRUExpertCacheState
    capacity: int
    host_allocations: tuple[Any, ...] = ()

    def close(self) -> None:
        """Release locally-owned MappedHostAllocation buffers (call outside CUDA graph)."""
        for alloc in self.host_allocations:
            close_fn = getattr(alloc, "close", None)
            if callable(close_fn):
                close_fn()

    @property
    def num_experts(self) -> int:
        return self.host_weights.num_experts

    @property
    def hidden_size(self) -> int:
        return self.host_weights.hidden_size

    @property
    def intermediate_size(self) -> int:
        return self.host_weights.intermediate_size

    @property
    def gate_bits(self) -> int | float:
        return self.host_weights.gate_bits

    @property
    def up_bits(self) -> int | float:
        return self.host_weights.up_bits

    @property
    def down_bits(self) -> int | float:
        return self.host_weights.down_bits

    @property
    def codebook(self) -> str:
        return self.host_weights.codebook

    @property
    def device(self) -> torch.device:
        return self.host_weights.device

    def seed_slots(self, initial_eids: Sequence[int] | None = None) -> None:
        """Populate ``vram_pool`` slots and reset ``lru_state`` (outside CUDA graph)."""
        e = self.num_experts
        cap = self.capacity
        if initial_eids is None:
            seed = list(range(cap))
        else:
            seed = [int(x) for x in initial_eids]
            if len(seed) > cap:
                raise ValueError(
                    f"seed_slots received {len(seed)} experts > capacity {cap}"
                )
            if len(set(seed)) != len(seed):
                raise ValueError("seed_slots received duplicate expert IDs")
            if any(x < 0 or x >= e for x in seed):
                raise ValueError(f"seed_slots expert IDs must be in [0, {e})")

        e2s = torch.full((e,), -1, dtype=torch.int32)
        s2e = torch.full((cap,), -1, dtype=torch.int32)
        ts = torch.zeros((cap,), dtype=torch.int64)
        for slot_idx, eid in enumerate(seed):
            e2s[eid] = slot_idx
            s2e[slot_idx] = eid
            # Give earlier-listed (hotter) seed experts higher timestamps so
            # less-hot seed experts are evicted first.
            ts[slot_idx] = len(seed) - slot_idx

        self.lru_state.eid_to_slot.copy_(e2s, non_blocking=True)
        self.lru_state.slot_to_eid.copy_(s2e, non_blocking=True)
        self.lru_state.slot_last_used.copy_(ts, non_blocking=True)
        self.lru_state.lru_clock.fill_(len(seed))
        self.lru_state.stats.zero_()

        if seed:
            idx_t = torch.tensor(seed, dtype=torch.long, device=self.device)
            n = len(seed)
            for field in (
                "gate_trellis",
                "up_trellis",
                "down_trellis",
                "gate_suh",
                "gate_svh",
                "up_suh",
                "up_svh",
                "down_suh",
                "down_svh",
            ):
                src = getattr(self.host_weights, field)
                dst = getattr(self.vram_pool, field)
                dst[:n].copy_(src.index_select(0, idx_t))

    def reset_empty(self) -> None:
        """Reset ``lru_state`` to all-empty (all ``-1``) for clean cold-start export."""
        self.lru_state.eid_to_slot.fill_(-1)
        self.lru_state.slot_to_eid.fill_(-1)
        self.lru_state.slot_last_used.zero_()
        self.lru_state.lru_clock.zero_()
        self.lru_state.stats.zero_()

    def disposable_vram_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return the ``vram_pool`` cache tensors for ``export_zero_ranges``."""
        vp = self.vram_pool
        return (
            vp.gate_trellis,
            vp.gate_suh,
            vp.gate_svh,
            vp.up_trellis,
            vp.up_suh,
            vp.up_svh,
            vp.down_trellis,
            vp.down_suh,
            vp.down_svh,
        )


def build_dynamic_lru_swiglu_experts(
    *,
    gate_trellis: torch.Tensor,
    gate_suh: torch.Tensor,
    gate_svh: torch.Tensor,
    up_trellis: torch.Tensor,
    up_suh: torch.Tensor,
    up_svh: torch.Tensor,
    down_trellis: torch.Tensor,
    down_suh: torch.Tensor,
    down_svh: torch.Tensor,
    gate_bits: int | float,
    up_bits: int | float,
    down_bits: int | float,
    hidden_size: int,
    intermediate_size: int,
    capacity: int,
    device: torch.device | str,
    codebook: str = "mul1",
    initial_eids: Sequence[int] | None = None,
    use_mapped_host: bool = True,
    write_combined: bool = True,
    host_allocator: Any = None,
    persistent_scales: bool = False,
    name: str = "dynamic_lru_moe",
) -> EXL3DynamicLRUSwiGLURoutedExpertsWeight:
    """Build an ``EXL3DynamicLRUSwiGLURoutedExpertsWeight`` from CPU or CUDA tensors.

    When ``use_mapped_host=True``, trellises are placed in CUDA-mapped pinned
    host RAM (using ``host_allocator`` if provided, else ``MappedHostAllocation``)
    while master scale vectors (``suh``/``svh``) and the ``capacity``-slot
    ``vram_pool`` live in VRAM.
    """
    dev = _indexed_cuda_device(device)
    num_experts = int(gate_trellis.shape[0])
    g_bits, u_bits, d_bits = validate_dynamic_lru_config(
        num_experts=num_experts,
        capacity=capacity,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        gate_bits=gate_bits,
        up_bits=up_bits,
        down_bits=down_bits,
        codebook=codebook,
        name=name,
    )

    owned_allocs: list[Any] = []
    try:
        host_trellises: dict[str, torch.Tensor] = {}
        for pname, tensor in (
            ("gate_proj", gate_trellis),
            ("up_proj", up_trellis),
            ("down_proj", down_trellis),
        ):
            t_i16 = tensor.contiguous()
            if t_i16.dtype != torch.int16:
                raise ValueError(f"{name}: {pname}.trellis must be int16, got {t_i16.dtype}")
            if use_mapped_host:
                if host_allocator is not None:
                    reg = host_allocator(
                        f"{name}.host.{pname}.trellis", tuple(t_i16.shape), torch.int16
                    )
                else:
                    reg = allocate_mapped_host_tensor(
                        tuple(t_i16.shape),
                        torch.int16,
                        dev,
                        write_combined=write_combined,
                    )
                    owned_allocs.append(reg)
                reg.host_view.copy_(t_i16.cpu() if t_i16.is_cuda else t_i16)
                host_trellises[pname] = reg.device_view
            else:
                host_trellises[pname] = t_i16.to(device=dev, non_blocking=True).contiguous()

        def _to_vram_f16(t: torch.Tensor) -> torch.Tensor:
            if persistent_scales:
                from ignition.preparation.persistent import persistent_empty
                from ignition.preparation.tensor_metadata import record_numeric_tensor

                buf = persistent_empty(tuple(t.shape), dtype=torch.float16, device=dev)
                buf.copy_(t.to(dtype=torch.float16), non_blocking=True)
                record_numeric_tensor(buf)
                return buf
            return t.to(device=dev, dtype=torch.float16, non_blocking=True).contiguous()

        if persistent_scales:
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            for ht in host_trellises.values():
                record_numeric_tensor(ht)

        host_weights = EXL3SwiGLURoutedExpertsWeight(
            gate_trellis=host_trellises["gate_proj"],
            gate_suh=_to_vram_f16(gate_suh),
            gate_svh=_to_vram_f16(gate_svh),
            up_trellis=host_trellises["up_proj"],
            up_suh=_to_vram_f16(up_suh),
            up_svh=_to_vram_f16(up_svh),
            down_trellis=host_trellises["down_proj"],
            down_suh=_to_vram_f16(down_suh),
            down_svh=_to_vram_f16(down_svh),
            gate_bits=g_bits,
            up_bits=u_bits,
            down_bits=d_bits,
            num_experts=num_experts,
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            codebook="mul1",
        )

        with retained_storage_context():
            vram_pool = EXL3SwiGLURoutedExpertsWeight(
                gate_trellis=torch.empty(
                    (capacity, *host_weights.gate_trellis.shape[1:]),
                    dtype=torch.int16,
                    device=dev,
                ),
                gate_suh=torch.empty(
                    (capacity, *host_weights.gate_suh.shape[1:]),
                    dtype=torch.float16,
                    device=dev,
                ),
                gate_svh=torch.empty(
                    (capacity, *host_weights.gate_svh.shape[1:]),
                    dtype=torch.float16,
                    device=dev,
                ),
                up_trellis=torch.empty(
                    (capacity, *host_weights.up_trellis.shape[1:]),
                    dtype=torch.int16,
                    device=dev,
                ),
                up_suh=torch.empty(
                    (capacity, *host_weights.up_suh.shape[1:]),
                    dtype=torch.float16,
                    device=dev,
                ),
                up_svh=torch.empty(
                    (capacity, *host_weights.up_svh.shape[1:]),
                    dtype=torch.float16,
                    device=dev,
                ),
                down_trellis=torch.empty(
                    (capacity, *host_weights.down_trellis.shape[1:]),
                    dtype=torch.int16,
                    device=dev,
                ),
                down_suh=torch.empty(
                    (capacity, *host_weights.down_suh.shape[1:]),
                    dtype=torch.float16,
                    device=dev,
                ),
                down_svh=torch.empty(
                    (capacity, *host_weights.down_svh.shape[1:]),
                    dtype=torch.float16,
                    device=dev,
                ),
                gate_bits=g_bits,
                up_bits=u_bits,
                down_bits=d_bits,
                num_experts=int(capacity),
                hidden_size=int(hidden_size),
                intermediate_size=int(intermediate_size),
                codebook="mul1",
            )

        lru_state = DynamicLRUExpertCacheState.allocate(num_experts, capacity, dev)
        weight = EXL3DynamicLRUSwiGLURoutedExpertsWeight(
            host_weights=host_weights,
            vram_pool=vram_pool,
            lru_state=lru_state,
            capacity=int(capacity),
            host_allocations=tuple(owned_allocs),
        )
        _validate_weight_pair(host_weights, vram_pool, lru_state, int(capacity), name=name)
        weight.seed_slots(initial_eids=initial_eids)
        return weight
    except Exception:
        for alloc in owned_allocs:
            close_fn = getattr(alloc, "close", None)
            if callable(close_fn):
                close_fn()
        raise


@triton.jit
def _lru_route_and_evict_kernel(
    TOPK_IDS,
    NUM_VALID_TOKENS,
    EID_TO_SLOT,
    SLOT_TO_EID,
    SLOT_LAST_USED,
    LRU_CLOCK,
    STATS,
    MAPPED_IDS,
    MISS_EIDS,
    MISS_SLOTS,
    MISS_COUNT,
    TK: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    E_POW2: tl.constexpr,
    CAP: tl.constexpr,
    CAP_POW2: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
):
    """Single-CTA register-resident LRU lookup, hit-touch-first, and eviction."""
    e_offs = tl.arange(0, E_POW2)
    e_mask = e_offs < NUM_EXPERTS
    s_offs = tl.arange(0, CAP_POW2)
    s_mask = s_offs < CAP

    inf64 = tl.full((), 4611686018427387903, tl.int64)
    neg1 = tl.full((), -1, tl.int32)
    cap_delta = tl.full((), 1073741823, tl.int64)

    e2s = tl.load(EID_TO_SLOT + e_offs, mask=e_mask, other=-1)
    s2e = tl.load(SLOT_TO_EID + s_offs, mask=s_mask, other=-1)
    ts = tl.load(SLOT_LAST_USED + s_offs, mask=s_mask, other=inf64)

    clock = tl.load(LRU_CLOCK) + 1
    if HAS_VALID_TOKENS:
        n_valid = tl.load(NUM_VALID_TOKENS).to(tl.int32)
    else:
        n_valid = tl.full((), TK // TOP_K, tl.int32)

    # Pass 1: Touch all resident hits in this batch FIRST so no active expert
    # in the current batch can ever be selected as an eviction victim.
    for i in range(TK):
        row = i // TOP_K
        if row < n_valid:
            eid = tl.load(TOPK_IDS + i).to(tl.int32)
            if (eid >= 0) & (eid < NUM_EXPERTS):
                slot = tl.sum(tl.where(e_offs == eid, e2s, 0), axis=0)
                if slot >= 0:
                    ts = tl.where(s_offs == slot, clock, ts)

    # Pass 2: Map hits and allocate oldest LRU victim slots for unique misses.
    miss_n = tl.full((), 0, tl.int32)
    valid_routes = tl.full((), 0, tl.int64)
    for i in range(TK):
        row = i // TOP_K
        if row >= n_valid:
            tl.store(MAPPED_IDS + i, neg1)
        else:
            eid = tl.load(TOPK_IDS + i).to(tl.int32)
            if (eid < 0) | (eid >= NUM_EXPERTS):
                tl.store(MAPPED_IDS + i, neg1)
            else:
                valid_routes = valid_routes + 1
                slot = tl.sum(tl.where(e_offs == eid, e2s, 0), axis=0)
                if slot >= 0:
                    tl.store(MAPPED_IDS + i, slot)
                else:
                    base_ts = tl.min(ts, axis=0)
                    delta64 = ts - base_ts
                    delta32 = tl.minimum(delta64, cap_delta).to(tl.int32)
                    delta32 = tl.where(s_mask, delta32, 2147483647)
                    victim = tl.argmin(delta32, axis=0).to(tl.int32)
                    old_eid = tl.sum(tl.where(s_offs == victim, s2e, 0), axis=0)
                    e2s = tl.where(e_offs == old_eid, -1, e2s)
                    e2s = tl.where(e_offs == eid, victim, e2s)
                    s2e = tl.where(s_offs == victim, eid, s2e)
                    ts = tl.where(s_offs == victim, clock, ts)
                    tl.store(MISS_EIDS + miss_n, eid)
                    tl.store(MISS_SLOTS + miss_n, victim)
                    tl.store(MAPPED_IDS + i, victim)
                    miss_n = miss_n + 1

    tl.store(EID_TO_SLOT + e_offs, e2s, mask=e_mask)
    tl.store(SLOT_TO_EID + s_offs, s2e, mask=s_mask)
    tl.store(SLOT_LAST_USED + s_offs, ts, mask=s_mask)
    tl.store(LRU_CLOCK, clock)
    tl.store(MISS_COUNT, miss_n)
    s0 = tl.load(STATS + 0)
    s1 = tl.load(STATS + 1)
    tl.store(STATS + 0, s0 + valid_routes)
    tl.store(STATS + 1, s1 + miss_n.to(tl.int64))


@triton.jit
def _pcie_fill_missed_experts_kernel(
    MISS_EIDS,
    MISS_SLOTS,
    MISS_COUNT,
    HOST_GATE,
    VRAM_GATE,
    HOST_UP,
    VRAM_UP,
    HOST_DOWN,
    VRAM_DOWN,
    HOST_GATE_SUH,
    VRAM_GATE_SUH,
    HOST_GATE_SVH,
    VRAM_GATE_SVH,
    HOST_UP_SUH,
    VRAM_UP_SUH,
    HOST_UP_SVH,
    VRAM_UP_SVH,
    HOST_DOWN_SUH,
    VRAM_DOWN_SUH,
    HOST_DOWN_SVH,
    VRAM_DOWN_SVH,
    GATE_ELEMS: tl.constexpr,
    UP_ELEMS: tl.constexpr,
    DOWN_ELEMS: tl.constexpr,
    HIDDEN_I64: tl.constexpr,
    INTER_I64: tl.constexpr,
    BLOCKS_PER_EXPERT: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    """Fixed-grid CUDA-graph-safe zero-copy PCIe fill for missed experts."""
    miss_idx = tl.program_id(0)
    n_miss = tl.load(MISS_COUNT)
    if miss_idx >= n_miss:
        return

    blk = tl.program_id(1)
    eid = tl.load(MISS_EIDS + miss_idx).to(tl.int64)
    slot = tl.load(MISS_SLOTS + miss_idx).to(tl.int64)

    stride = BLOCKS_PER_EXPERT * BLOCK_ELEMS
    lanes = tl.arange(0, BLOCK_ELEMS)

    # Copy gate trellis
    g_src = HOST_GATE + eid * GATE_ELEMS
    g_dst = VRAM_GATE + slot * GATE_ELEMS
    for off in range(blk * BLOCK_ELEMS, GATE_ELEMS, stride):
        idx = off + lanes
        m = idx < GATE_ELEMS
        val = tl.load(g_src + idx, mask=m)
        tl.store(g_dst + idx, val, mask=m)

    # Copy up trellis
    u_src = HOST_UP + eid * UP_ELEMS
    u_dst = VRAM_UP + slot * UP_ELEMS
    for off in range(blk * BLOCK_ELEMS, UP_ELEMS, stride):
        idx = off + lanes
        m = idx < UP_ELEMS
        val = tl.load(u_src + idx, mask=m)
        tl.store(u_dst + idx, val, mask=m)

    # Copy down trellis
    d_src = HOST_DOWN + eid * DOWN_ELEMS
    d_dst = VRAM_DOWN + slot * DOWN_ELEMS
    for off in range(blk * BLOCK_ELEMS, DOWN_ELEMS, stride):
        idx = off + lanes
        m = idx < DOWN_ELEMS
        val = tl.load(d_src + idx, mask=m)
        tl.store(d_dst + idx, val, mask=m)

    # Block 0 copies the 6 tiny VRAM scale vectors (total ~19 KiB for H=2560, I=640).
    if blk == 0:
        s_lanes = tl.arange(0, SCALE_BLOCK)
        for off in range(0, HIDDEN_I64, SCALE_BLOCK):
            idx = off + s_lanes
            m = idx < HIDDEN_I64
            tl.store(
                VRAM_GATE_SUH + slot * HIDDEN_I64 + idx,
                tl.load(HOST_GATE_SUH + eid * HIDDEN_I64 + idx, mask=m),
                mask=m,
            )
            tl.store(
                VRAM_UP_SUH + slot * HIDDEN_I64 + idx,
                tl.load(HOST_UP_SUH + eid * HIDDEN_I64 + idx, mask=m),
                mask=m,
            )
            tl.store(
                VRAM_DOWN_SVH + slot * HIDDEN_I64 + idx,
                tl.load(HOST_DOWN_SVH + eid * HIDDEN_I64 + idx, mask=m),
                mask=m,
            )
        for off in range(0, INTER_I64, SCALE_BLOCK):
            idx = off + s_lanes
            m = idx < INTER_I64
            tl.store(
                VRAM_GATE_SVH + slot * INTER_I64 + idx,
                tl.load(HOST_GATE_SVH + eid * INTER_I64 + idx, mask=m),
                mask=m,
            )
            tl.store(
                VRAM_UP_SVH + slot * INTER_I64 + idx,
                tl.load(HOST_UP_SVH + eid * INTER_I64 + idx, mask=m),
                mask=m,
            )
            tl.store(
                VRAM_DOWN_SUH + slot * INTER_I64 + idx,
                tl.load(HOST_DOWN_SUH + eid * INTER_I64 + idx, mask=m),
                mask=m,
            )


@triton.jit
def _plan_prefill_stage_kernel(
    EID_TO_SLOT,
    SLOT_TO_EID,
    SLOT_LAST_USED,
    STAGE_EIDS,
    EID_TO_STAGE,
    FILL_VRAM_EIDS,
    FILL_VRAM_SLOTS,
    FILL_VRAM_COUNT,
    NUM_EXPERTS: tl.constexpr,
    E_POW2: tl.constexpr,
    CAP: tl.constexpr,
    CAP_POW2: tl.constexpr,
    N_COLD: tl.constexpr,
):
    """Single-CTA prefill stage planner with cold-start empty-slot warm-fill.

    If ``slot_to_eid`` contains empty ``-1`` slots (cold start after
    ``reset_empty()``), assigns unmapped experts into those empty VRAM slots
    with ``slot_last_used = 0`` and emits them to ``(FILL_VRAM_EIDS,
    FILL_VRAM_SLOTS, FILL_VRAM_COUNT)``. Once all ``CAP`` VRAM slots are full,
    ``lru_state`` is strictly read-only and the remaining ``N_COLD = E - CAP``
    unmapped experts are emitted to ``STAGE_EIDS`` and ``EID_TO_STAGE``.
    """
    e_offs = tl.arange(0, E_POW2)
    e_mask = e_offs < NUM_EXPERTS
    s_offs = tl.arange(0, CAP_POW2)
    s_mask = s_offs < CAP

    e2s = tl.load(EID_TO_SLOT + e_offs, mask=e_mask, other=-1)
    s2e = tl.load(SLOT_TO_EID + s_offs, mask=s_mask, other=-1)
    has_empty = tl.sum(tl.where(s_mask & (s2e < 0), 1, 0), axis=0)

    e2stage = tl.full((E_POW2,), -1, tl.int32)
    fill_n = tl.full((), 0, tl.int32)
    stage_n = tl.full((), 0, tl.int32)

    if has_empty > 0:
        ts = tl.load(SLOT_LAST_USED + s_offs, mask=s_mask, other=0)
        zero64 = tl.full((), 0, tl.int64)
        for eid in range(NUM_EXPERTS):
            slot = tl.sum(tl.where(e_offs == eid, e2s, 0), axis=0)
            if slot < 0:
                empty_slot = tl.min(tl.where(s_mask & (s2e < 0), s_offs, CAP), axis=0).to(tl.int32)
                if empty_slot < CAP:
                    e2s = tl.where(e_offs == eid, empty_slot, e2s)
                    s2e = tl.where(s_offs == empty_slot, eid, s2e)
                    ts = tl.where(s_offs == empty_slot, zero64, ts)
                    tl.store(FILL_VRAM_EIDS + fill_n, eid)
                    tl.store(FILL_VRAM_SLOTS + fill_n, empty_slot)
                    fill_n = fill_n + 1
                else:
                    if stage_n < N_COLD:
                        tl.store(STAGE_EIDS + stage_n, eid)
                        e2stage = tl.where(e_offs == eid, stage_n, e2stage)
                        stage_n = stage_n + 1
        tl.store(EID_TO_SLOT + e_offs, e2s, mask=e_mask)
        tl.store(SLOT_TO_EID + s_offs, s2e, mask=s_mask)
        tl.store(SLOT_LAST_USED + s_offs, ts, mask=s_mask)
    else:
        for eid in range(NUM_EXPERTS):
            slot = tl.sum(tl.where(e_offs == eid, e2s, 0), axis=0)
            if slot < 0:
                if stage_n < N_COLD:
                    tl.store(STAGE_EIDS + stage_n, eid)
                    e2stage = tl.where(e_offs == eid, stage_n, e2stage)
                    stage_n = stage_n + 1

    tl.store(EID_TO_STAGE + e_offs, e2stage, mask=e_mask)
    tl.store(FILL_VRAM_COUNT, fill_n)


@triton.jit
def _copy_prefill_stage_kernel(
    FILL_VRAM_EIDS,
    FILL_VRAM_SLOTS,
    FILL_VRAM_COUNT,
    STAGE_EIDS,
    HOST_GATE,
    VRAM_GATE,
    STAGE_GATE,
    HOST_UP,
    VRAM_UP,
    STAGE_UP,
    HOST_DOWN,
    VRAM_DOWN,
    STAGE_DOWN,
    HOST_GATE_SUH,
    VRAM_GATE_SUH,
    STAGE_GATE_SUH,
    HOST_GATE_SVH,
    VRAM_GATE_SVH,
    STAGE_GATE_SVH,
    HOST_UP_SUH,
    VRAM_UP_SUH,
    STAGE_UP_SUH,
    HOST_UP_SVH,
    VRAM_UP_SVH,
    STAGE_UP_SVH,
    HOST_DOWN_SUH,
    VRAM_DOWN_SUH,
    STAGE_DOWN_SUH,
    HOST_DOWN_SVH,
    VRAM_DOWN_SVH,
    STAGE_DOWN_SVH,
    N_COLD: tl.constexpr,
    GATE_ELEMS: tl.constexpr,
    UP_ELEMS: tl.constexpr,
    DOWN_ELEMS: tl.constexpr,
    HIDDEN_I64: tl.constexpr,
    INTER_I64: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
):
    """Persistent 12-CTA PCIe copy kernel filling empty VRAM slots + stage slab."""
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_ELEMS)
    s_lanes = tl.arange(0, SCALE_BLOCK)
    stride = NUM_CTAS * BLOCK_ELEMS

    # 1. Cold-start warm-fill into vram_pool (skipped in steady state when n_fill == 0).
    n_fill = tl.load(FILL_VRAM_COUNT)
    for f_idx in range(0, n_fill):
        eid = tl.load(FILL_VRAM_EIDS + f_idx).to(tl.int64)
        slot = tl.load(FILL_VRAM_SLOTS + f_idx).to(tl.int64)
        for off in range(pid * BLOCK_ELEMS, GATE_ELEMS, stride):
            idx = off + lanes
            m = idx < GATE_ELEMS
            tl.store(
                VRAM_GATE + slot * GATE_ELEMS + idx,
                tl.load(HOST_GATE + eid * GATE_ELEMS + idx, mask=m),
                mask=m,
            )
        for off in range(pid * BLOCK_ELEMS, UP_ELEMS, stride):
            idx = off + lanes
            m = idx < UP_ELEMS
            tl.store(
                VRAM_UP + slot * UP_ELEMS + idx,
                tl.load(HOST_UP + eid * UP_ELEMS + idx, mask=m),
                mask=m,
            )
        for off in range(pid * BLOCK_ELEMS, DOWN_ELEMS, stride):
            idx = off + lanes
            m = idx < DOWN_ELEMS
            tl.store(
                VRAM_DOWN + slot * DOWN_ELEMS + idx,
                tl.load(HOST_DOWN + eid * DOWN_ELEMS + idx, mask=m),
                mask=m,
            )
        if pid == (f_idx % NUM_CTAS):
            for off in range(0, HIDDEN_I64, SCALE_BLOCK):
                idx = off + s_lanes
                m = idx < HIDDEN_I64
                tl.store(
                    VRAM_GATE_SUH + slot * HIDDEN_I64 + idx,
                    tl.load(HOST_GATE_SUH + eid * HIDDEN_I64 + idx, mask=m),
                    mask=m,
                )
                tl.store(
                    VRAM_UP_SUH + slot * HIDDEN_I64 + idx,
                    tl.load(HOST_UP_SUH + eid * HIDDEN_I64 + idx, mask=m),
                    mask=m,
                )
                tl.store(
                    VRAM_DOWN_SVH + slot * HIDDEN_I64 + idx,
                    tl.load(HOST_DOWN_SVH + eid * HIDDEN_I64 + idx, mask=m),
                    mask=m,
                )
            for off in range(0, INTER_I64, SCALE_BLOCK):
                idx = off + s_lanes
                m = idx < INTER_I64
                tl.store(
                    VRAM_GATE_SVH + slot * INTER_I64 + idx,
                    tl.load(HOST_GATE_SVH + eid * INTER_I64 + idx, mask=m),
                    mask=m,
                )
                tl.store(
                    VRAM_UP_SVH + slot * INTER_I64 + idx,
                    tl.load(HOST_UP_SVH + eid * INTER_I64 + idx, mask=m),
                    mask=m,
                )
                tl.store(
                    VRAM_DOWN_SUH + slot * INTER_I64 + idx,
                    tl.load(HOST_DOWN_SUH + eid * INTER_I64 + idx, mask=m),
                    mask=m,
                )

    # 2. Copy exact N_COLD cold expert trellises into stage_buf[slot]
    # (unified prefill Hadamard reads host_weights.{suh,svh} directly from VRAM).
    zero64 = tl.full((), 0, tl.int64)
    for s_idx in range(0, N_COLD):
        eid = tl.load(STAGE_EIDS + s_idx).to(tl.int64)
        dst_s = zero64 + s_idx
        for off in range(pid * BLOCK_ELEMS, GATE_ELEMS, stride):
            idx = off + lanes
            m = idx < GATE_ELEMS
            tl.store(
                STAGE_GATE + dst_s * GATE_ELEMS + idx,
                tl.load(HOST_GATE + eid * GATE_ELEMS + idx, mask=m),
                mask=m,
            )
        for off in range(pid * BLOCK_ELEMS, UP_ELEMS, stride):
            idx = off + lanes
            m = idx < UP_ELEMS
            tl.store(
                STAGE_UP + dst_s * UP_ELEMS + idx,
                tl.load(HOST_UP + eid * UP_ELEMS + idx, mask=m),
                mask=m,
            )
        for off in range(pid * BLOCK_ELEMS, DOWN_ELEMS, stride):
            idx = off + lanes
            m = idx < DOWN_ELEMS
            tl.store(
                STAGE_DOWN + dst_s * DOWN_ELEMS + idx,
                tl.load(HOST_DOWN + eid * DOWN_ELEMS + idx, mask=m),
                mask=m,
            )


@triton.jit
def _split_routes_vram_vs_stage_kernel(
    TOPK_IDS,
    TOPK_WEIGHTS,
    NUM_VALID_TOKENS,
    EID_TO_SLOT,
    EID_TO_STAGE,
    VRAM_IDS,
    VRAM_WEIGHTS,
    STAGE_IDS,
    STAGE_WEIGHTS,
    VALID_IDS,
    N_ELEMS: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partition prefill routes into VRAM-resident slots, staged VRAM slots, and valid expert IDs."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS

    if HAS_VALID_TOKENS:
        n_valid = tl.load(NUM_VALID_TOKENS).to(tl.int32)
        row_ok = (offs // TOP_K) < n_valid
    else:
        row_ok = mask

    eid = tl.load(TOPK_IDS + offs, mask=mask, other=-1).to(tl.int32)
    w = tl.load(TOPK_WEIGHTS + offs, mask=mask, other=0.0)
    valid = mask & row_ok & (eid >= 0) & (eid < NUM_EXPERTS)
    safe_eid = tl.where(valid, eid, 0)
    slot = tl.load(EID_TO_SLOT + safe_eid, mask=valid, other=-1)

    in_vram = valid & (slot >= 0)
    in_stage = valid & (slot < 0)
    stage_slot = tl.load(EID_TO_STAGE + safe_eid, mask=in_stage, other=-1)

    neg1 = tl.full((BLOCK,), -1, tl.int32)
    zero_w = tl.zeros((BLOCK,), dtype=w.dtype)

    tl.store(
        VRAM_IDS + offs,
        tl.where(in_vram, slot, neg1).to(VRAM_IDS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        VRAM_WEIGHTS + offs,
        tl.where(in_vram, w, zero_w).to(VRAM_WEIGHTS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        STAGE_IDS + offs,
        tl.where(in_stage, stage_slot, neg1).to(STAGE_IDS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        STAGE_WEIGHTS + offs,
        tl.where(in_stage, w, zero_w).to(STAGE_WEIGHTS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        VALID_IDS + offs,
        tl.where(valid, eid, neg1).to(VALID_IDS.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _split_routes_vram_vs_host_kernel(
    TOPK_IDS,
    TOPK_WEIGHTS,
    NUM_VALID_TOKENS,
    EID_TO_SLOT,
    VRAM_IDS,
    VRAM_WEIGHTS,
    HOST_IDS,
    HOST_WEIGHTS,
    VALID_IDS,
    N_ELEMS: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Read-only route partition for prefill: resident -> VRAM pool, cold -> host, plus valid expert IDs."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS

    if HAS_VALID_TOKENS:
        n_valid = tl.load(NUM_VALID_TOKENS).to(tl.int32)
        row_ok = (offs // TOP_K) < n_valid
    else:
        row_ok = mask

    eid = tl.load(TOPK_IDS + offs, mask=mask, other=-1).to(tl.int32)
    w = tl.load(TOPK_WEIGHTS + offs, mask=mask, other=0.0)
    valid = mask & row_ok & (eid >= 0) & (eid < NUM_EXPERTS)
    safe_eid = tl.where(valid, eid, 0)
    slot = tl.load(EID_TO_SLOT + safe_eid, mask=valid, other=-1)

    in_vram = valid & (slot >= 0)
    in_host = valid & (slot < 0)

    neg1 = tl.full((BLOCK,), -1, tl.int32)
    zero_w = tl.zeros((BLOCK,), dtype=w.dtype)

    tl.store(
        VRAM_IDS + offs,
        tl.where(in_vram, slot, neg1).to(VRAM_IDS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        VRAM_WEIGHTS + offs,
        tl.where(in_vram, w, zero_w).to(VRAM_WEIGHTS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        HOST_IDS + offs,
        tl.where(in_host, eid, neg1).to(HOST_IDS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        HOST_WEIGHTS + offs,
        tl.where(in_host, w, zero_w).to(HOST_WEIGHTS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        VALID_IDS + offs,
        tl.where(valid, eid, neg1).to(VALID_IDS.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _mask_routes_valid_tokens_kernel(
    TOPK_IDS,
    TOPK_WEIGHTS,
    NUM_VALID_TOKENS,
    OUT_IDS,
    OUT_WEIGHTS,
    N_ELEMS: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Mask padded rows (>= num_valid_tokens) and OOB expert IDs for host_direct prefill."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS
    n_valid = tl.load(NUM_VALID_TOKENS).to(tl.int32)
    row_ok = (offs // TOP_K) < n_valid
    eid = tl.load(TOPK_IDS + offs, mask=mask, other=-1).to(tl.int32)
    w = tl.load(TOPK_WEIGHTS + offs, mask=mask, other=0.0)
    valid = mask & row_ok & (eid >= 0) & (eid < NUM_EXPERTS)
    neg1 = tl.full((BLOCK,), -1, tl.int32)
    zero_w = tl.zeros((BLOCK,), dtype=w.dtype)
    tl.store(
        OUT_IDS + offs,
        tl.where(valid, eid, neg1).to(OUT_IDS.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        OUT_WEIGHTS + offs,
        tl.where(valid, w, zero_w).to(OUT_WEIGHTS.dtype.element_ty),
        mask=mask,
    )


class PreparedEXL3DynamicLRUSwiGLURoutedExperts:
    """Prepared CUDA-graph-safe Dynamic-LRU EXL3 SwiGLU routed MoE pipeline.

    Drop-in replacement for :class:`PreparedEXL3SwiGLURoutedExperts` in
    ``PreparedQwenMoE``.
    """

    def __init__(
        self,
        hidden: torch.Tensor,
        weights: EXL3DynamicLRUSwiGLURoutedExpertsWeight,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: Any,
        name: str,
        workspace: Any = None,
        reserve_sms: int = 0,
        use_active_counts: bool = False,
        prefill_mode: Literal["auto", "staged", "split", "host_direct"] = "auto",
        fill_blocks_per_expert: int = _DEFAULT_FILL_BLOCKS_PER_EXPERT,
        fill_block_i64: int = _DEFAULT_FILL_BLOCK_I64,
        fill_num_warps: int = _DEFAULT_FILL_NUM_WARPS,
        route_bucket_base: int | None = None,
        default_stage_slot: int = 0,
    ) -> None:
        from ignition.preparation.triton import prepare_triton
        from ignition.preparation.tuning import register_finalizer

        if (
            hidden.ndim != 2
            or output.shape != hidden.shape
            or hidden.shape[1] != weights.hidden_size
        ):
            raise ValueError(
                f"{name}: requires matching 2D [T, {weights.hidden_size}] hidden and output, "
                f"got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if (
            topk_ids.ndim != 2
            or topk_ids.shape[0] != hidden.shape[0]
            or topk_weights.shape != topk_ids.shape
        ):
            raise ValueError(
                f"{name}: requires [T, K] topk_ids and topk_weights matching "
                f"T={hidden.shape[0]}, got ids={tuple(topk_ids.shape)} "
                f"weights={tuple(topk_weights.shape)}"
            )
        if topk_ids.dtype != torch.int32:
            raise ValueError(f"{name}: topk_ids must be int32, got {topk_ids.dtype}")
        if (
            output.device != hidden.device
            or topk_ids.device != hidden.device
            or topk_weights.device != hidden.device
            or weights.device != hidden.device
        ):
            raise ValueError(f"{name}: all tensors and weights must share one CUDA device")
        if prefill_mode not in ("auto", "staged", "split", "host_direct"):
            raise ValueError(
                f"{name}: unsupported prefill_mode={prefill_mode!r}; expected 'auto', 'staged', 'split', or 'host_direct'"
            )
        if prefill_mode == "staged" and int(weights.capacity) >= int(weights.num_experts):
            raise ValueError(
                f"{name}: prefill_mode='staged' requires capacity < num_experts "
                f"(got capacity={weights.capacity}, num_experts={weights.num_experts})"
            )
        _validate_fill_tuning_params(
            fill_blocks_per_expert=fill_blocks_per_expert,
            fill_block_i64=fill_block_i64,
            fill_num_warps=fill_num_warps,
            name=name,
        )

        self.name = name
        self.device = hidden.device
        self.tokens = int(hidden.shape[0])
        self.hidden_size = int(weights.hidden_size)
        self.intermediate_size = int(weights.intermediate_size)
        self.num_experts = int(weights.num_experts)
        self.capacity = int(weights.capacity)
        self.top_k = int(topk_ids.shape[1])
        self.tk = self.tokens * self.top_k

        _validate_weight_pair(
            weights.host_weights,
            weights.vram_pool,
            weights.lru_state,
            self.capacity,
            name=name,
        )
        validate_dynamic_lru_config(
            num_experts=self.num_experts,
            capacity=self.capacity,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            gate_bits=weights.gate_bits,
            up_bits=weights.up_bits,
            down_bits=weights.down_bits,
            codebook=weights.codebook,
            tokens=self.tokens,
            top_k=self.top_k,
            name=name,
        )

        self.hidden_dtype = hidden.dtype
        self.output_dtype = output.dtype
        self.topk_ids_dtype = topk_ids.dtype
        self.topk_weights_dtype = topk_weights.dtype
        self.weights = weights
        self.hidden: torch.Tensor | None = hidden
        self.topk_ids: torch.Tensor | None = topk_ids
        self.topk_weights: torch.Tensor | None = topk_weights
        self.output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        self._is_decode_lru = self.tokens <= _MAX_SMALL_M_MOE_TOKENS
        if self._is_decode_lru and not topk_ids.is_contiguous():
            raise ValueError(f"{name}: decode topk_ids must be contiguous")
        if prefill_mode == "auto":
            self._prefill_mode: Literal["staged", "split", "host_direct"] = (
                "staged" if self.capacity < self.num_experts else "split"
            )
        else:
            self._prefill_mode = prefill_mode
        self._is_staged_prefill = (not self._is_decode_lru) and (self._prefill_mode == "staged")
        self._stage_pool: _DynamicLRUPrefillStagePool | None = None
        self._staged_ops: tuple[PreparedEXL3SwiGLURoutedExperts, PreparedEXL3SwiGLURoutedExperts] | None = None
        self._stage_slot: int = int(default_stage_slot) & 1
        self._default_stage_slot: int = int(default_stage_slot) & 1
        self._stage_next_op: PreparedEXL3DynamicLRUSwiGLURoutedExperts | None = None
        self._stage_next_wait_free: bool = True
        self._stage_pipelined: bool = False
        self._hoist_cold_op: PreparedEXL3SwiGLURoutedExperts | None = None
        self._hoist_release_slot: int | None = None
        self._decode_copy_stream: torch.cuda.Stream | None = None
        self._ev_decode_lru_done: torch.cuda.Event | None = None
        self._ev_decode_fill_done: torch.cuda.Event | None = None

        # Dummy 1-element tensor for HAS_VALID_TOKENS=False Triton specialization.
        with retained_storage_context():
            self._dummy_valid_tokens = torch.tensor(
                [self.tokens], dtype=torch.int32, device=self.device
            )

        if self._is_decode_lru:
            self._decode_copy_stream = _get_decode_copy_stream(session, self.device)
            self._ev_decode_lru_done = torch.cuda.Event()
            self._ev_decode_fill_done = torch.cuda.Event()
            self._max_misses = min(self.tk, self.capacity)
            with retained_storage_context():
                self._mapped_slot_ids = torch.empty(
                    (self.tokens, self.top_k), dtype=torch.int32, device=self.device
                )
                self._miss_eids = torch.empty(
                    (self._max_misses,), dtype=torch.int32, device=self.device
                )
                self._miss_slots = torch.empty(
                    (self._max_misses,), dtype=torch.int32, device=self.device
                )
                self._miss_count = torch.zeros(
                    (1,), dtype=torch.int32, device=self.device
                )
            _record_decode_scratch(
                session,
                (
                    self._mapped_slot_ids,
                    self._miss_eids,
                    self._miss_slots,
                    self._miss_count,
                ),
            )

            # Prepare 1-CTA LRU kernel (CuTe SMEM-indexed on SM80/SM86/SM89 for int32 topk_ids,
            # Triton fallback otherwise).
            props = torch.cuda.get_device_properties(self.device)
            cc = (int(props.major), int(props.minor))
            self._use_cute_lru = cc in ((8, 0), (8, 6), (8, 9)) and self.topk_ids_dtype == torch.int32
            if self._use_cute_lru:
                from .exl3_dynamic_lru_kernel import compile_dynamic_lru_route_evict

                dev_idx = int(
                    self.device.index
                    if self.device.index is not None
                    else torch.cuda.current_device()
                )
                self._cute_lru_no_valid = compile_dynamic_lru_route_evict(
                    tk=self.tk,
                    top_k=self.top_k,
                    num_experts=self.num_experts,
                    capacity=self.capacity,
                    has_valid_tokens=False,
                    device_index=dev_idx,
                )
                self._cute_lru_with_valid = compile_dynamic_lru_route_evict(
                    tk=self.tk,
                    top_k=self.top_k,
                    num_experts=self.num_experts,
                    capacity=self.capacity,
                    has_valid_tokens=True,
                    device_index=dev_idx,
                )
            else:
                e_pow2 = max(16, int(triton.next_power_of_2(self.num_experts)))
                cap_pow2 = max(16, int(triton.next_power_of_2(self.capacity)))
                self._lru_grid = (1, 1, 1)
                base_lru_opts = dict(
                    TK=self.tk,
                    TOP_K=self.top_k,
                    NUM_EXPERTS=self.num_experts,
                    E_POW2=e_pow2,
                    CAP=self.capacity,
                    CAP_POW2=cap_pow2,
                    num_warps=4,
                )
                self._lru_opts_no_valid = dict(base_lru_opts, HAS_VALID_TOKENS=False)
                self._lru_opts_with_valid = dict(base_lru_opts, HAS_VALID_TOKENS=True)
                lru_args = (
                    topk_ids,
                    self._dummy_valid_tokens,
                    weights.lru_state.eid_to_slot,
                    weights.lru_state.slot_to_eid,
                    weights.lru_state.slot_last_used,
                    weights.lru_state.lru_clock,
                    weights.lru_state.stats,
                    self._mapped_slot_ids,
                    self._miss_eids,
                    self._miss_slots,
                    self._miss_count,
                )
                self._lru_compiled_no_valid = prepare_triton(
                    _lru_route_and_evict_kernel,
                    lru_args,
                    self._lru_grid,
                    **self._lru_opts_no_valid,
                ).compiled
                self._lru_compiled_with_valid = prepare_triton(
                    _lru_route_and_evict_kernel,
                    lru_args,
                    self._lru_grid,
                    **self._lru_opts_with_valid,
                ).compiled

            # Prepare flat int64 views for coalesced zero-copy PCIe fill.
            hw = weights.host_weights
            vp = weights.vram_pool
            self._host_gate_i64 = hw.gate_trellis.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_gate_i64 = vp.gate_trellis.view(torch.int64).reshape(self.capacity, -1)
            self._host_up_i64 = hw.up_trellis.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_up_i64 = vp.up_trellis.view(torch.int64).reshape(self.capacity, -1)
            self._host_down_i64 = hw.down_trellis.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_down_i64 = vp.down_trellis.view(torch.int64).reshape(self.capacity, -1)
            self._host_gate_suh_i64 = hw.gate_suh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_gate_suh_i64 = vp.gate_suh.view(torch.int64).reshape(self.capacity, -1)
            self._host_gate_svh_i64 = hw.gate_svh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_gate_svh_i64 = vp.gate_svh.view(torch.int64).reshape(self.capacity, -1)
            self._host_up_suh_i64 = hw.up_suh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_up_suh_i64 = vp.up_suh.view(torch.int64).reshape(self.capacity, -1)
            self._host_up_svh_i64 = hw.up_svh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_up_svh_i64 = vp.up_svh.view(torch.int64).reshape(self.capacity, -1)
            self._host_down_suh_i64 = hw.down_suh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_down_suh_i64 = vp.down_suh.view(torch.int64).reshape(self.capacity, -1)
            self._host_down_svh_i64 = hw.down_svh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_down_svh_i64 = vp.down_svh.view(torch.int64).reshape(self.capacity, -1)

            self._fill_grid = (self._max_misses, int(fill_blocks_per_expert), 1)
            self._fill_opts = dict(
                GATE_ELEMS=int(self._vram_gate_i64.shape[1]),
                UP_ELEMS=int(self._vram_up_i64.shape[1]),
                DOWN_ELEMS=int(self._vram_down_i64.shape[1]),
                HIDDEN_I64=int(self._vram_gate_suh_i64.shape[1]),
                INTER_I64=int(self._vram_gate_svh_i64.shape[1]),
                BLOCKS_PER_EXPERT=int(fill_blocks_per_expert),
                BLOCK_ELEMS=int(fill_block_i64),
                SCALE_BLOCK=256,
                num_warps=int(fill_num_warps),
            )
            self._fill_args = (
                self._miss_eids,
                self._miss_slots,
                self._miss_count,
                self._host_gate_i64,
                self._vram_gate_i64,
                self._host_up_i64,
                self._vram_up_i64,
                self._host_down_i64,
                self._vram_down_i64,
                self._host_gate_suh_i64,
                self._vram_gate_suh_i64,
                self._host_gate_svh_i64,
                self._vram_gate_svh_i64,
                self._host_up_suh_i64,
                self._vram_up_suh_i64,
                self._host_up_svh_i64,
                self._vram_up_svh_i64,
                self._host_down_suh_i64,
                self._vram_down_suh_i64,
                self._host_down_svh_i64,
                self._vram_down_svh_i64,
            )
            self._fill_compiled = prepare_triton(
                _pcie_fill_missed_experts_kernel,
                self._fill_args,
                self._fill_grid,
                **self._fill_opts,
            ).compiled

            # Inner small-M MoE executes directly on the VRAM slot pool.
            self._vram_op = PreparedEXL3SwiGLURoutedExperts(
                hidden,
                weights.vram_pool,
                self._mapped_slot_ids,
                topk_weights,
                output,
                session=session,
                name=f"{name}.vram_pool",
                workspace=workspace,
                reserve_sms=reserve_sms,
                use_active_counts=use_active_counts,
            )
            self._host_op = None
            return

        # Prefill path (T > 16): zero LRU thrash, session-shared scratch pool.
        self._prefill_pool = _get_prefill_pool(
            session,
            self.device,
            workspace,
            ids_dtype=topk_ids.dtype,
            wts_dtype=topk_weights.dtype,
        )
        self._prefill_pool.reserve(
            tk=self.tk,
            out_elems=self.tokens * self.hidden_size,
            ids_dtype=topk_ids.dtype,
            wts_dtype=topk_weights.dtype,
            out_dtype=self.output_dtype,
            needs_split=(self._prefill_mode in ("split", "staged")),
        )
        self._prefill_pool.ensure_allocated()

        block = 256
        self._split_grid = (triton.cdiv(self.tk, block), 1, 1)
        if self._prefill_mode == "host_direct":
            self._vram_op = None
            assert (
                self._prefill_pool.host_ids is not None
                and self._prefill_pool.host_weights is not None
            )
            self._host_ids = self._prefill_pool.host_ids[: self.tk].view(self.tokens, self.top_k)
            self._host_weights = self._prefill_pool.host_weights[: self.tk].view(
                self.tokens, self.top_k
            )
            self._mask_opts = dict(
                N_ELEMS=self.tk,
                TOP_K=self.top_k,
                NUM_EXPERTS=self.num_experts,
                BLOCK=block,
                num_warps=4,
            )
            self._mask_compiled = prepare_triton(
                _mask_routes_valid_tokens_kernel,
                (
                    topk_ids,
                    topk_weights,
                    self._dummy_valid_tokens,
                    self._host_ids,
                    self._host_weights,
                ),
                self._split_grid,
                **self._mask_opts,
            ).compiled
            self._host_op = PreparedEXL3SwiGLURoutedExperts(
                hidden,
                weights.host_weights,
                topk_ids,
                topk_weights,
                output,
                session=session,
                name=f"{name}.host_direct",
                workspace=workspace,
                reserve_sms=reserve_sms,
                route_bucket_idx=route_bucket_base,
            )
            if session is not None:
                register_finalizer(session, self._finalize)
            return

        # Shared route/output scratch for both "staged" and "split" prefill.
        assert (
            self._prefill_pool.vram_ids is not None
            and self._prefill_pool.vram_weights is not None
            and self._prefill_pool.host_ids is not None
            and self._prefill_pool.host_weights is not None
            and self._prefill_pool.valid_ids is not None
        )
        self._vram_ids = self._prefill_pool.vram_ids[: self.tk].view(self.tokens, self.top_k)
        self._vram_weights = self._prefill_pool.vram_weights[: self.tk].view(
            self.tokens, self.top_k
        )
        self._host_ids = self._prefill_pool.host_ids[: self.tk].view(self.tokens, self.top_k)
        self._host_weights = self._prefill_pool.host_weights[: self.tk].view(
            self.tokens, self.top_k
        )
        self._valid_ids = self._prefill_pool.valid_ids[: self.tk].view(self.tokens, self.top_k)
        v_out_buf = self._prefill_pool.staging_out_buffer(self.output_dtype)
        self._staging_out = v_out_buf[: self.tokens * self.hidden_size].view(
            self.tokens, self.hidden_size
        )

        vram_route_idx = 0 if route_bucket_base is None else int(route_bucket_base)
        cold_route_idx = 1 if route_bucket_base is None else int(route_bucket_base) + 1
        self._vram_op = PreparedEXL3SwiGLURoutedExperts(
            hidden,
            weights.vram_pool,
            self._vram_ids,
            self._vram_weights,
            output,
            session=session,
            name=f"{name}.prefill_vram",
            workspace=workspace,
            reserve_sms=reserve_sms,
            route_bucket_idx=vram_route_idx,
        )
        if self._vram_op._use_small_m:
            raise ValueError(
                f"{name}: unified Dynamic-LRU prefill requires grouped W4A16/1-bit "
                f"backend for tokens={self.tokens}, got small-M fallback"
            )

        if self._prefill_mode == "staged":
            self._host_op = None
            self._n_cold = self.num_experts - self.capacity
            hw = weights.host_weights
            vp = weights.vram_pool
            slab_bytes = _stage_slab_required_bytes(hw, self._n_cold)
            self._stage_pool = _get_stage_pool(session, self.device, workspace)
            self._stage_pool.reserve(
                slab_bytes=slab_bytes,
                num_experts=self.num_experts,
                capacity=self.capacity,
                n_cold=self._n_cold,
            )
            self._stage_pool.ensure_allocated()

            # Flat int64 views for host_weights and vram_pool.
            self._host_gate_i64 = hw.gate_trellis.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_gate_i64 = vp.gate_trellis.view(torch.int64).reshape(self.capacity, -1)
            self._host_up_i64 = hw.up_trellis.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_up_i64 = vp.up_trellis.view(torch.int64).reshape(self.capacity, -1)
            self._host_down_i64 = hw.down_trellis.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_down_i64 = vp.down_trellis.view(torch.int64).reshape(self.capacity, -1)
            self._host_gate_suh_i64 = hw.gate_suh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_gate_suh_i64 = vp.gate_suh.view(torch.int64).reshape(self.capacity, -1)
            self._host_gate_svh_i64 = hw.gate_svh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_gate_svh_i64 = vp.gate_svh.view(torch.int64).reshape(self.capacity, -1)
            self._host_up_suh_i64 = hw.up_suh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_up_suh_i64 = vp.up_suh.view(torch.int64).reshape(self.capacity, -1)
            self._host_up_svh_i64 = hw.up_svh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_up_svh_i64 = vp.up_svh.view(torch.int64).reshape(self.capacity, -1)
            self._host_down_suh_i64 = hw.down_suh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_down_suh_i64 = vp.down_suh.view(torch.int64).reshape(self.capacity, -1)
            self._host_down_svh_i64 = hw.down_svh.view(torch.int64).reshape(self.num_experts, -1)
            self._vram_down_svh_i64 = vp.down_svh.view(torch.int64).reshape(self.capacity, -1)

            stage_w0 = self._stage_pool.stage_weight_views(0, hw, self._n_cold)
            stage_w1 = self._stage_pool.stage_weight_views(1, hw, self._n_cold)
            self._staged_ops = (
                PreparedEXL3SwiGLURoutedExperts(
                    hidden,
                    stage_w0,
                    self._host_ids,
                    self._host_weights,
                    output,
                    session=session,
                    name=f"{name}.prefill_stage0",
                    workspace=workspace,
                    reserve_sms=reserve_sms,
                    route_bucket_idx=cold_route_idx,
                ),
                PreparedEXL3SwiGLURoutedExperts(
                    hidden,
                    stage_w1,
                    self._host_ids,
                    self._host_weights,
                    output,
                    session=session,
                    name=f"{name}.prefill_stage1",
                    workspace=workspace,
                    reserve_sms=reserve_sms,
                    route_bucket_idx=cold_route_idx,
                ),
            )
            self._bind_stage_views(stage_w0, stage_w1)

            e_pow2 = max(16, int(triton.next_power_of_2(self.num_experts)))
            cap_pow2 = max(16, int(triton.next_power_of_2(self.capacity)))
            self._stage_plan_grid = (1, 1, 1)
            self._stage_plan_opts = dict(
                NUM_EXPERTS=self.num_experts,
                E_POW2=e_pow2,
                CAP=self.capacity,
                CAP_POW2=cap_pow2,
                N_COLD=self._n_cold,
                num_warps=4,
            )
            self._stage_plan_compiled = prepare_triton(
                _plan_prefill_stage_kernel,
                (
                    weights.lru_state.eid_to_slot,
                    weights.lru_state.slot_to_eid,
                    weights.lru_state.slot_last_used,
                    self._stage_eids[0],
                    self._eid_to_stage[0],
                    self._fill_vram_eids[0],
                    self._fill_vram_slots[0],
                    self._fill_vram_count[0],
                ),
                self._stage_plan_grid,
                **self._stage_plan_opts,
            ).compiled

            self._stage_copy_grid = (_DEFAULT_STAGE_COPY_CTAS, 1, 1)
            self._stage_copy_opts = dict(
                N_COLD=self._n_cold,
                GATE_ELEMS=int(self._vram_gate_i64.shape[1]),
                UP_ELEMS=int(self._vram_up_i64.shape[1]),
                DOWN_ELEMS=int(self._vram_down_i64.shape[1]),
                HIDDEN_I64=int(self._vram_gate_suh_i64.shape[1]),
                INTER_I64=int(self._vram_gate_svh_i64.shape[1]),
                NUM_CTAS=_DEFAULT_STAGE_COPY_CTAS,
                BLOCK_ELEMS=_DEFAULT_STAGE_COPY_BLOCK_I64,
                SCALE_BLOCK=256,
                num_warps=_DEFAULT_STAGE_COPY_NUM_WARPS,
            )
            self._stage_copy_compiled = prepare_triton(
                _copy_prefill_stage_kernel,
                self._stage_copy_args[0],
                self._stage_copy_grid,
                **self._stage_copy_opts,
            ).compiled

            base_split_opts = dict(
                N_ELEMS=self.tk,
                TOP_K=self.top_k,
                NUM_EXPERTS=self.num_experts,
                BLOCK=block,
                num_warps=4,
            )
            self._split_opts_no_valid = dict(base_split_opts, HAS_VALID_TOKENS=False)
            self._split_opts_with_valid = dict(base_split_opts, HAS_VALID_TOKENS=True)
            stage_split_args = (
                topk_ids,
                topk_weights,
                self._dummy_valid_tokens,
                weights.lru_state.eid_to_slot,
                self._eid_to_stage[0],
                self._vram_ids,
                self._vram_weights,
                self._host_ids,
                self._host_weights,
                self._valid_ids,
            )
            self._split_compiled_no_valid = prepare_triton(
                _split_routes_vram_vs_stage_kernel,
                stage_split_args,
                self._split_grid,
                **self._split_opts_no_valid,
            ).compiled
            self._split_compiled_with_valid = prepare_triton(
                _split_routes_vram_vs_stage_kernel,
                stage_split_args,
                self._split_grid,
                **self._split_opts_with_valid,
            ).compiled

            if session is not None:
                register_finalizer(session, self._finalize)
            return

        # Unstaged split prefill: partition resident vs cold routes without touching LRU.
        base_split_opts = dict(
            N_ELEMS=self.tk,
            TOP_K=self.top_k,
            NUM_EXPERTS=self.num_experts,
            BLOCK=block,
            num_warps=4,
        )
        self._split_opts_no_valid = dict(base_split_opts, HAS_VALID_TOKENS=False)
        self._split_opts_with_valid = dict(base_split_opts, HAS_VALID_TOKENS=True)
        split_args = (
            topk_ids,
            topk_weights,
            self._dummy_valid_tokens,
            weights.lru_state.eid_to_slot,
            self._vram_ids,
            self._vram_weights,
            self._host_ids,
            self._host_weights,
            self._valid_ids,
        )
        self._split_compiled_no_valid = prepare_triton(
            _split_routes_vram_vs_host_kernel,
            split_args,
            self._split_grid,
            **self._split_opts_no_valid,
        ).compiled
        self._split_compiled_with_valid = prepare_triton(
            _split_routes_vram_vs_host_kernel,
            split_args,
            self._split_grid,
            **self._split_opts_with_valid,
        ).compiled

        self._host_op = PreparedEXL3SwiGLURoutedExperts(
            hidden,
            weights.host_weights,
            self._host_ids,
            self._host_weights,
            output,
            session=session,
            name=f"{name}.prefill_host",
            workspace=workspace,
            reserve_sms=reserve_sms,
            route_bucket_idx=cold_route_idx,
        )
        if session is not None:
            register_finalizer(session, self._finalize)

    @property
    def is_staged_prefill(self) -> bool:
        return self._is_staged_prefill

    @property
    def supports_async_decode_overlap(self) -> bool:
        return self._is_decode_lru

    def launch_decode_route_and_async_fill(
        self,
        ids: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        """Run LRU route/evict on main_stream and queue PCIe fill on decode copy_stream."""
        from ignition.preparation.triton import launch_triton

        assert (
            self._is_decode_lru
            and self._decode_copy_stream is not None
            and self._ev_decode_lru_done is not None
            and self._ev_decode_fill_done is not None
        )
        if num_valid_tokens is not None:
            _validate_num_valid_tokens(num_valid_tokens, self.device, self.name)
        if self._views_stale():
            self._finalize()

        if not ids.is_contiguous():
            raise ValueError(f"{self.name}: decode topk_ids must be contiguous")
        ids_c = ids
        if self._use_cute_lru:
            from .exl3_dynamic_lru_kernel import run_dynamic_lru_route_evict

            if num_valid_tokens is not None:
                c_compiled = self._cute_lru_with_valid
                n_val = num_valid_tokens
            else:
                c_compiled = self._cute_lru_no_valid
                n_val = self._dummy_valid_tokens
            run_dynamic_lru_route_evict(
                topk_ids=ids_c,
                num_valid_tokens=n_val,
                eid_to_slot=self.weights.lru_state.eid_to_slot,
                slot_to_eid=self.weights.lru_state.slot_to_eid,
                slot_last_used=self.weights.lru_state.slot_last_used,
                lru_clock=self.weights.lru_state.lru_clock,
                stats=self.weights.lru_state.stats,
                mapped_ids=self._mapped_slot_ids,
                miss_eids=self._miss_eids,
                miss_slots=self._miss_slots,
                miss_count=self._miss_count,
                compiled=c_compiled,
            )
        else:
            if num_valid_tokens is not None:
                compiled = self._lru_compiled_with_valid
                opts = self._lru_opts_with_valid
                n_val = num_valid_tokens
            else:
                compiled = self._lru_compiled_no_valid
                opts = self._lru_opts_no_valid
                n_val = self._dummy_valid_tokens
            with torch.cuda.device(self.device):
                launch_triton(
                    _lru_route_and_evict_kernel,
                    compiled,
                    (
                        ids_c,
                        n_val,
                        self.weights.lru_state.eid_to_slot,
                        self.weights.lru_state.slot_to_eid,
                        self.weights.lru_state.slot_last_used,
                        self.weights.lru_state.lru_clock,
                        self.weights.lru_state.stats,
                        self._mapped_slot_ids,
                        self._miss_eids,
                        self._miss_slots,
                        self._miss_count,
                    ),
                    self._lru_grid,
                    **opts,
                )

        main_stream = torch.cuda.current_stream(self.device)
        copy_stream = self._decode_copy_stream
        self._ev_decode_lru_done.record(main_stream)
        copy_stream.wait_event(self._ev_decode_lru_done)
        with torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
            launch_triton(
                _pcie_fill_missed_experts_kernel,
                self._fill_compiled,
                self._fill_args,
                self._fill_grid,
                **self._fill_opts,
            )
            self._ev_decode_fill_done.record(copy_stream)

    def launch_decode_vram_compute(
        self,
        x: torch.Tensor,
        wts: torch.Tensor,
        dst: torch.Tensor,
        *,
        token_active_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Wait for async decode PCIe fill and execute the VRAM small-M MoE kernel."""
        assert (
            self._is_decode_lru
            and self._vram_op is not None
            and self._ev_decode_fill_done is not None
        )
        main_stream = torch.cuda.current_stream(self.device)
        main_stream.wait_event(self._ev_decode_fill_done)
        return self._vram_op(
            x,
            self._mapped_slot_ids,
            wts,
            output=dst,
            token_active_counts=token_active_counts,
        )

    def begin_async_decode_overlap(
        self,
        ids: torch.Tensor,
        wts: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        del wts
        self.launch_decode_route_and_async_fill(ids, num_valid_tokens=num_valid_tokens)

    def run_static_decode_buckets(
        self,
        x: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        del x, num_valid_tokens

    def finish_async_decode_overlap(
        self,
        x: torch.Tensor,
        wts: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output
        return self.launch_decode_vram_compute(x, wts, dst)

    def prepare_hoisted_prefill(
        self,
        bucket_ids: torch.Tensor,
        bucket_weights: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        stream,
    ) -> None:
        """Prepare VRAM and cold/staged route metadata for a hoisted mixed-rate prefill pass."""
        from ignition.preparation.triton import launch_triton

        assert not self._is_decode_lru
        if num_valid_tokens is not None:
            _validate_num_valid_tokens(num_valid_tokens, self.device, self.name)
        if self._views_stale():
            self._finalize()
        ids_c = bucket_ids if bucket_ids.is_contiguous() else bucket_ids.contiguous()
        wts_c = bucket_weights if bucket_weights.is_contiguous() else bucket_weights.contiguous()

        if self._prefill_mode == "host_direct":
            assert self._host_op is not None
            if num_valid_tokens is not None:
                launch_triton(
                    _mask_routes_valid_tokens_kernel,
                    self._mask_compiled,
                    (ids_c, wts_c, num_valid_tokens, self._host_ids, self._host_weights),
                    self._split_grid,
                    **self._mask_opts,
                )
                self._host_op.pack_routes(self._host_ids, stream)
            else:
                self._host_op.pack_routes(ids_c, stream)
            self._hoist_cold_op = self._host_op
            self._hoist_release_slot = None
            return

        if self._is_staged_prefill:
            assert (
                self._vram_op is not None
                and self._staged_ops is not None
                and self._stage_pool is not None
            )
            slot = self._stage_slot if self._stage_pipelined else self._default_stage_slot
            if (
                self._stage_pipelined
                and self._stage_next_op is not None
                and self._stage_next_op._stage_slot != slot
            ):
                raise ValueError(
                    "hoisted mixed-rate staged prefill requires 2-ahead slot-matched "
                    "scheduling (next_op._stage_slot == slot)"
                )
            if not self._stage_pipelined:
                self.prefetch_async(slot, wait_free=False)
            main_stream = torch.cuda.current_stream(self.device)
            main_stream.wait_event(self._stage_pool.events_ready[slot])
            if num_valid_tokens is not None:
                s_compiled = self._split_compiled_with_valid
                s_opts = self._split_opts_with_valid
                n_val = num_valid_tokens
            else:
                s_compiled = self._split_compiled_no_valid
                s_opts = self._split_opts_no_valid
                n_val = self._dummy_valid_tokens
            launch_triton(
                _split_routes_vram_vs_stage_kernel,
                s_compiled,
                (
                    ids_c,
                    wts_c,
                    n_val,
                    self.weights.lru_state.eid_to_slot,
                    self._eid_to_stage[slot],
                    self._vram_ids,
                    self._vram_weights,
                    self._host_ids,
                    self._host_weights,
                    self._valid_ids,
                ),
                self._split_grid,
                **s_opts,
            )
            cold_op = self._staged_ops[slot]
            self._vram_op.pack_routes(self._vram_ids, stream)
            cold_op.pack_routes(self._host_ids, stream)
            self._hoist_cold_op = cold_op
            self._hoist_release_slot = slot
            return

        assert self._vram_op is not None and self._host_op is not None
        if num_valid_tokens is not None:
            s_compiled = self._split_compiled_with_valid
            s_opts = self._split_opts_with_valid
            n_val = num_valid_tokens
        else:
            s_compiled = self._split_compiled_no_valid
            s_opts = self._split_opts_no_valid
            n_val = self._dummy_valid_tokens
        launch_triton(
            _split_routes_vram_vs_host_kernel,
            s_compiled,
            (
                ids_c,
                wts_c,
                n_val,
                self.weights.lru_state.eid_to_slot,
                self._vram_ids,
                self._vram_weights,
                self._host_ids,
                self._host_weights,
                self._valid_ids,
            ),
            self._split_grid,
            **s_opts,
        )
        self._vram_op.pack_routes(self._vram_ids, stream)
        self._host_op.pack_routes(self._host_ids, stream)
        self._hoist_cold_op = self._host_op
        self._hoist_release_slot = None

    def launch_gate(self, p_pre, p_gate_out, stream) -> None:
        if self._vram_op is not None:
            self._vram_op.launch_gate(p_pre, p_gate_out, stream)
        assert self._hoist_cold_op is not None
        self._hoist_cold_op.launch_gate(p_pre, p_gate_out, stream)

    def launch_up(self, p_pre, p_up_out, stream) -> None:
        if self._vram_op is not None:
            self._vram_op.launch_up(p_pre, p_up_out, stream)
        assert self._hoist_cold_op is not None
        self._hoist_cold_op.launch_up(p_pre, p_up_out, stream)

    def launch_down(self, p_w2_in, p_w2_out, stream) -> None:
        if self._vram_op is not None:
            self._vram_op.launch_down(p_w2_in, p_w2_out, stream)
        assert self._hoist_cold_op is not None
        self._hoist_cold_op.launch_down(p_w2_in, p_w2_out, stream)
        if self._hoist_release_slot is not None and self._stage_pool is not None:
            slot = self._hoist_release_slot
            main_stream = torch.cuda.current_stream(self.device)
            self._stage_pool.events_free[slot].record(main_stream)
            if (
                self._stage_pipelined
                and self._stage_next_op is not None
                and self._stage_next_op._stage_slot == slot
            ):
                self._stage_next_op.prefetch_async(
                    slot, wait_free=self._stage_next_wait_free
                )

    def set_stage_schedule(
        self,
        slot: int,
        next_op: PreparedEXL3DynamicLRUSwiGLURoutedExperts | None,
        *,
        next_wait_free: bool = True,
    ) -> None:
        """Assign this op's double-buffer slot and next layer-ahead prefetch target."""
        if not self._is_staged_prefill:
            return
        if next_op is not None and next_op._stage_pool is not self._stage_pool:
            raise ValueError(
                f"{self.name}: pipelined next_op {next_op.name!r} must share the same stage pool"
            )
        self._stage_slot = int(slot) & 1
        self._stage_next_op = next_op
        self._stage_next_wait_free = bool(next_wait_free)
        self._stage_pipelined = True

    def _bind_stage_views(
        self,
        stage_w0: EXL3SwiGLURoutedExpertsWeight,
        stage_w1: EXL3SwiGLURoutedExpertsWeight,
    ) -> None:
        assert self._stage_pool is not None
        assert (
            self._stage_pool.slabs is not None
            and self._stage_pool.stage_eids is not None
            and self._stage_pool.eid_to_stage is not None
            and self._stage_pool.fill_vram_eids is not None
            and self._stage_pool.fill_vram_slots is not None
            and self._stage_pool.fill_vram_count is not None
        )
        self._stage_slab_ptrs = (
            self._stage_pool.slabs[0].untyped_storage().data_ptr(),
            self._stage_pool.slabs[1].untyped_storage().data_ptr(),
        )
        self._stage_eids = (
            self._stage_pool.stage_eids[0][: self._n_cold],
            self._stage_pool.stage_eids[1][: self._n_cold],
        )
        self._eid_to_stage = (
            self._stage_pool.eid_to_stage[0][: self.num_experts],
            self._stage_pool.eid_to_stage[1][: self.num_experts],
        )
        self._fill_vram_eids = (
            self._stage_pool.fill_vram_eids[0][: self.capacity],
            self._stage_pool.fill_vram_eids[1][: self.capacity],
        )
        self._fill_vram_slots = (
            self._stage_pool.fill_vram_slots[0][: self.capacity],
            self._stage_pool.fill_vram_slots[1][: self.capacity],
        )
        self._fill_vram_count = self._stage_pool.fill_vram_count

        copy_args = []
        for s_idx, sw in enumerate((stage_w0, stage_w1)):
            copy_args.append(
                (
                    self._fill_vram_eids[s_idx],
                    self._fill_vram_slots[s_idx],
                    self._fill_vram_count[s_idx],
                    self._stage_eids[s_idx],
                    self._host_gate_i64,
                    self._vram_gate_i64,
                    sw.gate_trellis.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_up_i64,
                    self._vram_up_i64,
                    sw.up_trellis.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_down_i64,
                    self._vram_down_i64,
                    sw.down_trellis.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_gate_suh_i64,
                    self._vram_gate_suh_i64,
                    sw.gate_suh.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_gate_svh_i64,
                    self._vram_gate_svh_i64,
                    sw.gate_svh.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_up_suh_i64,
                    self._vram_up_suh_i64,
                    sw.up_suh.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_up_svh_i64,
                    self._vram_up_svh_i64,
                    sw.up_svh.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_down_suh_i64,
                    self._vram_down_suh_i64,
                    sw.down_suh.view(torch.int64).reshape(self._n_cold, -1),
                    self._host_down_svh_i64,
                    self._vram_down_svh_i64,
                    sw.down_svh.view(torch.int64).reshape(self._n_cold, -1),
                )
            )
        self._stage_copy_args = (copy_args[0], copy_args[1])

    def prefetch_async(self, slot: int, *, wait_free: bool = True) -> None:
        """Schedule cold-expert PCIe copy for this op into ``slot`` on ``copy_stream``."""
        if not self._is_staged_prefill:
            return
        from ignition.preparation.triton import launch_triton

        if self._views_stale():
            self._finalize()
        assert self._stage_pool is not None
        s = int(slot) & 1
        main_stream = torch.cuda.current_stream(self.device)
        copy_stream = self._stage_pool.copy_stream
        ev_free = self._stage_pool.events_free[s]
        ev_ready = self._stage_pool.events_ready[s]

        # When wait_free=False (first use of this slot in a forward / graph),
        # record ev_free on main_stream right now so copy_stream forks cleanly
        # from main_stream inside CUDA graph capture.
        if not wait_free:
            ev_free.record(main_stream)
        copy_stream.wait_event(ev_free)

        with torch.cuda.stream(copy_stream):
            launch_triton(
                _plan_prefill_stage_kernel,
                self._stage_plan_compiled,
                (
                    self.weights.lru_state.eid_to_slot,
                    self.weights.lru_state.slot_to_eid,
                    self.weights.lru_state.slot_last_used,
                    self._stage_eids[s],
                    self._eid_to_stage[s],
                    self._fill_vram_eids[s],
                    self._fill_vram_slots[s],
                    self._fill_vram_count[s],
                ),
                self._stage_plan_grid,
                **self._stage_plan_opts,
            )
            launch_triton(
                _copy_prefill_stage_kernel,
                self._stage_copy_compiled,
                self._stage_copy_args[s],
                self._stage_copy_grid,
                **self._stage_copy_opts,
            )
            ev_ready.record(copy_stream)

    def join_copy_stream(self) -> None:
        """Join ``copy_stream`` back onto the active stream (safe for CUDA graph capture end)."""
        if not self._is_staged_prefill or self._stage_pool is None:
            return
        main_stream = torch.cuda.current_stream(self.device)
        copy_stream = self._stage_pool.copy_stream
        ev = self._stage_pool.events_ready[self._stage_slot]
        ev.record(copy_stream)
        main_stream.wait_event(ev)

    def _bind_prefill_views(self) -> None:
        if self._is_decode_lru:
            return
        self._prefill_pool.ensure_allocated(self.output_dtype)
        assert (
            self._prefill_pool.host_ids is not None
            and self._prefill_pool.host_weights is not None
        )
        self._host_ids = self._prefill_pool.host_ids[: self.tk].view(self.tokens, self.top_k)
        self._host_weights = self._prefill_pool.host_weights[: self.tk].view(
            self.tokens, self.top_k
        )
        if self._prefill_mode in ("split", "staged"):
            v_out_buf = self._prefill_pool.staging_out_buffer(self.output_dtype)
            assert (
                self._prefill_pool.vram_ids is not None
                and self._prefill_pool.vram_weights is not None
                and self._prefill_pool.valid_ids is not None
            )
            self._vram_ids = self._prefill_pool.vram_ids[: self.tk].view(self.tokens, self.top_k)
            self._vram_weights = self._prefill_pool.vram_weights[: self.tk].view(
                self.tokens, self.top_k
            )
            self._valid_ids = self._prefill_pool.valid_ids[: self.tk].view(
                self.tokens, self.top_k
            )
            self._staging_out = v_out_buf[: self.tokens * self.hidden_size].view(
                self.tokens, self.hidden_size
            )
        if self._is_staged_prefill:
            assert self._stage_pool is not None and self._staged_ops is not None
            self._stage_pool.ensure_allocated()
            hw = self.weights.host_weights
            stage_w0 = self._stage_pool.stage_weight_views(0, hw, self._n_cold)
            stage_w1 = self._stage_pool.stage_weight_views(1, hw, self._n_cold)
            self._staged_ops[0].rebind_weights(stage_w0)
            self._staged_ops[1].rebind_weights(stage_w1)
            self._bind_stage_views(stage_w0, stage_w1)

    def _views_stale(self) -> bool:
        if not self._is_decode_lru:
            pool = self._prefill_pool
            if (
                pool.host_ids is None
                or pool.host_weights is None
                or self._host_ids.untyped_storage().data_ptr()
                != pool.host_ids.untyped_storage().data_ptr()
                or self._host_weights.untyped_storage().data_ptr()
                != pool.host_weights.untyped_storage().data_ptr()
            ):
                return True
            if self._prefill_mode in ("split", "staged"):
                v_out = pool._vram_out_by_dtype.get(self.output_dtype)
                if (
                    pool.vram_ids is None
                    or pool.vram_weights is None
                    or pool.valid_ids is None
                    or v_out is None
                    or self._vram_ids.untyped_storage().data_ptr()
                    != pool.vram_ids.untyped_storage().data_ptr()
                    or self._vram_weights.untyped_storage().data_ptr()
                    != pool.vram_weights.untyped_storage().data_ptr()
                    or self._valid_ids.untyped_storage().data_ptr()
                    != pool.valid_ids.untyped_storage().data_ptr()
                    or self._staging_out.untyped_storage().data_ptr()
                    != v_out.untyped_storage().data_ptr()
                ):
                    return True
            if self._is_staged_prefill:
                sp = self._stage_pool
                if (
                    sp is None
                    or sp.slabs is None
                    or sp.stage_eids is None
                    or sp.eid_to_stage is None
                    or sp.fill_vram_eids is None
                    or sp.fill_vram_slots is None
                    or sp.fill_vram_count is None
                ):
                    return True
                for s in (0, 1):
                    if (
                        self._stage_slab_ptrs[s] != sp.slabs[s].untyped_storage().data_ptr()
                        or self._stage_eids[s].untyped_storage().data_ptr()
                        != sp.stage_eids[s].untyped_storage().data_ptr()
                        or self._eid_to_stage[s].untyped_storage().data_ptr()
                        != sp.eid_to_stage[s].untyped_storage().data_ptr()
                        or self._fill_vram_eids[s].untyped_storage().data_ptr()
                        != sp.fill_vram_eids[s].untyped_storage().data_ptr()
                        or self._fill_vram_slots[s].untyped_storage().data_ptr()
                        != sp.fill_vram_slots[s].untyped_storage().data_ptr()
                        or self._fill_vram_count[s].untyped_storage().data_ptr()
                        != sp.fill_vram_count[s].untyped_storage().data_ptr()
                    ):
                        return True
        if self._vram_op is not None and self._vram_op._views_stale():
            return True
        if self._host_op is not None and self._host_op._views_stale():
            return True
        if self._staged_ops is not None:
            if self._staged_ops[0]._views_stale() or self._staged_ops[1]._views_stale():
                return True
        return False

    def _finalize(self) -> None:
        self._bind_prefill_views()
        if self._vram_op is not None:
            self._vram_op._finalize()
        if self._host_op is not None:
            self._host_op._finalize()
        if self._staged_ops is not None:
            self._staged_ops[0]._finalize()
            self._staged_ops[1]._finalize()

    def functional(
        self, *, session: Any
    ) -> PreparedEXL3DynamicLRUSwiGLURoutedExperts:
        if self._vram_op is not None:
            self._vram_op.functional(session=session)
        if self._host_op is not None:
            self._host_op.functional(session=session)
        if self._staged_ops is not None:
            self._staged_ops[0].functional(session=session)
            self._staged_ops[1].functional(session=session)
        if self.output is not None:
            self._output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.hidden = self.topk_ids = self.topk_weights = self.output = None
        return self

    def _run_unified_split_prefill(
        self,
        x: torch.Tensor,
        wts: torch.Tensor,
        dst: torch.Tensor,
        cold_op: PreparedEXL3SwiGLURoutedExperts,
        *,
        release_stage_slot: int | None = None,
        main_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Execute a single unified Hadamard pass across ``_vram_op`` and ``cold_op``."""
        import cutlass
        import cutlass.cute as cute
        from b12x._lib.utils.device import current_cuda_stream
        from b12x._lib.utils.pointers import make_ptr
        from .hadamard import (
            had_r_128_expert_post_reduce,
            had_r_128_expert_pre,
            had_r_128_expert_swiglu_bridge,
        )

        assert self._vram_op is not None
        assert (
            self._vram_op._pre_in is not None
            and self._vram_op._w1_out is not None
            and self._vram_op._w1_up_out is not None
            and self._vram_op._w2_in is not None
            and self._vram_op._w2_out is not None
        )
        hw = self.weights.host_weights
        with torch.cuda.device(self.device):
            stream = current_cuda_stream()

            self._vram_op.pack_routes(self._vram_ids, stream)
            cold_op.pack_routes(self._host_ids, stream)

        p_pre = make_ptr(
            cutlass.Float16,
            self._vram_op._pre_in.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_gate_out = make_ptr(
            cutlass.Float16,
            self._vram_op._w1_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_up_out = make_ptr(
            cutlass.Float16,
            self._vram_op._w1_up_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_w2_in = make_ptr(
            cutlass.Float16,
            self._vram_op._w2_in.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        p_w2_out = make_ptr(
            cutlass.Float16,
            self._vram_op._w2_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )

        had_r_128_expert_pre(
            x, self._vram_op._pre_in, hw.gate_suh, self._valid_ids, zero_invalid=False
        )
        self._vram_op.launch_gate(p_pre, p_gate_out, stream)
        cold_op.launch_gate(p_pre, p_gate_out, stream)

        had_r_128_expert_pre(
            x, self._vram_op._pre_in, hw.up_suh, self._valid_ids, zero_invalid=False
        )
        self._vram_op.launch_up(p_pre, p_up_out, stream)
        cold_op.launch_up(p_pre, p_up_out, stream)

        had_r_128_expert_swiglu_bridge(
            self._vram_op._w1_out,
            self._vram_op._w1_up_out,
            self._vram_op._w2_in,
            hw.gate_svh,
            hw.up_svh,
            hw.down_suh,
            self._valid_ids,
            zero_invalid=False,
        )
        self._vram_op.launch_down(p_w2_in, p_w2_out, stream)
        cold_op.launch_down(p_w2_in, p_w2_out, stream)

        if release_stage_slot is not None and self._stage_pool is not None and main_stream is not None:
            self._stage_pool.events_free[release_stage_slot].record(main_stream)
            if (
                self._stage_pipelined
                and self._stage_next_op is not None
                and self._stage_next_op._stage_slot == release_stage_slot
            ):
                self._stage_next_op.prefetch_async(
                    release_stage_slot, wait_free=self._stage_next_wait_free
                )

        direct_dst = dst.is_contiguous() and int(dst.data_ptr()) % 8 == 0
        target = dst if direct_dst else self._staging_out
        had_r_128_expert_post_reduce(
            self._vram_op._w2_out, target, hw.down_svh, self._valid_ids, wts
        )
        if not direct_dst:
            dst.copy_(target)
        return dst

    def __call__(
        self,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        token_active_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from ignition.preparation.triton import launch_triton

        x = self.hidden if hidden is None else hidden
        ids = self.topk_ids if topk_ids is None else topk_ids
        wts = self.topk_weights if topk_weights is None else topk_weights
        assert x is not None and ids is not None and wts is not None
        if self.output is None:
            assert self._output_layout is not None
            shape, stride, dtype = self._output_layout
            dst = (
                torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                if output is None
                else output
            )
        else:
            dst = self.output if output is None else output

        if (
            x.ndim != 2
            or tuple(x.shape) != (self.tokens, self.hidden_size)
            or x.dtype != self.hidden_dtype
            or x.device != self.device
        ):
            raise ValueError(
                f"{self.name}: expects {self.hidden_dtype} {(self.tokens, self.hidden_size)} "
                f"hidden on {self.device}, got {x.dtype} {tuple(x.shape)} on {x.device}"
            )
        if (
            ids.ndim != 2
            or tuple(ids.shape) != (self.tokens, self.top_k)
            or ids.dtype != self.topk_ids_dtype
            or ids.device != self.device
        ):
            raise ValueError(
                f"{self.name}: expects {self.topk_ids_dtype} {(self.tokens, self.top_k)} "
                f"topk_ids on {self.device}, got {ids.dtype} {tuple(ids.shape)} on {ids.device}"
            )
        if (
            wts.ndim != 2
            or tuple(wts.shape) != (self.tokens, self.top_k)
            or wts.dtype != self.topk_weights_dtype
            or wts.device != self.device
        ):
            raise ValueError(
                f"{self.name}: expects {self.topk_weights_dtype} {(self.tokens, self.top_k)} "
                f"topk_weights on {self.device}, got {wts.dtype} {tuple(wts.shape)} on {wts.device}"
            )
        if (
            dst.ndim != 2
            or tuple(dst.shape) != (self.tokens, self.hidden_size)
            or dst.dtype != self.output_dtype
            or dst.device != self.device
        ):
            raise ValueError(
                f"{self.name}: expects {self.output_dtype} {(self.tokens, self.hidden_size)} "
                f"output on {self.device}, got {dst.dtype} {tuple(dst.shape)} on {dst.device}"
            )

        if num_valid_tokens is not None:
            _validate_num_valid_tokens(num_valid_tokens, self.device, self.name)

        if self._views_stale():
            self._finalize()

        if self._is_decode_lru:
            assert self._vram_op is not None
            if not ids.is_contiguous():
                raise ValueError(f"{self.name}: decode topk_ids must be contiguous")
            ids_c = ids
            if self._use_cute_lru:
                from .exl3_dynamic_lru_kernel import run_dynamic_lru_route_evict

                if num_valid_tokens is not None:
                    c_compiled = self._cute_lru_with_valid
                    n_val = num_valid_tokens
                else:
                    c_compiled = self._cute_lru_no_valid
                    n_val = self._dummy_valid_tokens
                run_dynamic_lru_route_evict(
                    topk_ids=ids_c,
                    num_valid_tokens=n_val,
                    eid_to_slot=self.weights.lru_state.eid_to_slot,
                    slot_to_eid=self.weights.lru_state.slot_to_eid,
                    slot_last_used=self.weights.lru_state.slot_last_used,
                    lru_clock=self.weights.lru_state.lru_clock,
                    stats=self.weights.lru_state.stats,
                    mapped_ids=self._mapped_slot_ids,
                    miss_eids=self._miss_eids,
                    miss_slots=self._miss_slots,
                    miss_count=self._miss_count,
                    compiled=c_compiled,
                )
            else:
                if num_valid_tokens is not None:
                    compiled = self._lru_compiled_with_valid
                    opts = self._lru_opts_with_valid
                    n_val = num_valid_tokens
                else:
                    compiled = self._lru_compiled_no_valid
                    opts = self._lru_opts_no_valid
                    n_val = self._dummy_valid_tokens

                launch_triton(
                    _lru_route_and_evict_kernel,
                    compiled,
                    (
                        ids_c,
                        n_val,
                        self.weights.lru_state.eid_to_slot,
                        self.weights.lru_state.slot_to_eid,
                        self.weights.lru_state.slot_last_used,
                        self.weights.lru_state.lru_clock,
                        self.weights.lru_state.stats,
                        self._mapped_slot_ids,
                        self._miss_eids,
                        self._miss_slots,
                        self._miss_count,
                    ),
                    self._lru_grid,
                    **opts,
                )
            launch_triton(
                _pcie_fill_missed_experts_kernel,
                self._fill_compiled,
                self._fill_args,
                self._fill_grid,
                **self._fill_opts,
            )
            return self._vram_op(
                x,
                self._mapped_slot_ids,
                wts,
                output=dst,
                token_active_counts=token_active_counts,
            )

        # Prefill path (T > 16): zero LRU thrash.
        if self._prefill_mode == "host_direct":
            assert self._host_op is not None
            if num_valid_tokens is not None:
                ids_c = ids if ids.is_contiguous() else ids.contiguous()
                wts_c = wts if wts.is_contiguous() else wts.contiguous()
                launch_triton(
                    _mask_routes_valid_tokens_kernel,
                    self._mask_compiled,
                    (ids_c, wts_c, num_valid_tokens, self._host_ids, self._host_weights),
                    self._split_grid,
                    **self._mask_opts,
                )
                return self._host_op(x, self._host_ids, self._host_weights, output=dst)
            return self._host_op(x, ids, wts, output=dst)

        if self._is_staged_prefill:
            assert (
                self._vram_op is not None
                and self._staged_ops is not None
                and self._stage_pool is not None
            )
            slot = self._stage_slot if self._stage_pipelined else self._default_stage_slot
            if not self._stage_pipelined:
                self.prefetch_async(slot, wait_free=False)
            main_stream = torch.cuda.current_stream(self.device)
            main_stream.wait_event(self._stage_pool.events_ready[slot])
            if (
                self._stage_pipelined
                and self._stage_next_op is not None
                and self._stage_next_op._stage_slot != slot
            ):
                self._stage_next_op.prefetch_async(
                    self._stage_next_op._stage_slot,
                    wait_free=self._stage_next_wait_free,
                )

            ids_c = ids if ids.is_contiguous() else ids.contiguous()
            wts_c = wts if wts.is_contiguous() else wts.contiguous()
            if num_valid_tokens is not None:
                s_compiled = self._split_compiled_with_valid
                s_opts = self._split_opts_with_valid
                n_val = num_valid_tokens
            else:
                s_compiled = self._split_compiled_no_valid
                s_opts = self._split_opts_no_valid
                n_val = self._dummy_valid_tokens

            launch_triton(
                _split_routes_vram_vs_stage_kernel,
                s_compiled,
                (
                    ids_c,
                    wts_c,
                    n_val,
                    self.weights.lru_state.eid_to_slot,
                    self._eid_to_stage[slot],
                    self._vram_ids,
                    self._vram_weights,
                    self._host_ids,
                    self._host_weights,
                    self._valid_ids,
                ),
                self._split_grid,
                **s_opts,
            )
            return self._run_unified_split_prefill(
                x,
                wts_c,
                dst,
                self._staged_ops[slot],
                release_stage_slot=slot,
                main_stream=main_stream,
            )

        assert self._vram_op is not None and self._host_op is not None
        ids_c = ids if ids.is_contiguous() else ids.contiguous()
        wts_c = wts if wts.is_contiguous() else wts.contiguous()
        if num_valid_tokens is not None:
            s_compiled = self._split_compiled_with_valid
            s_opts = self._split_opts_with_valid
            n_val = num_valid_tokens
        else:
            s_compiled = self._split_compiled_no_valid
            s_opts = self._split_opts_no_valid
            n_val = self._dummy_valid_tokens

        launch_triton(
            _split_routes_vram_vs_host_kernel,
            s_compiled,
            (
                ids_c,
                wts_c,
                n_val,
                self.weights.lru_state.eid_to_slot,
                self._vram_ids,
                self._vram_weights,
                self._host_ids,
                self._host_weights,
                self._valid_ids,
            ),
            self._split_grid,
            **s_opts,
        )
        return self._run_unified_split_prefill(x, wts_c, dst, self._host_op)


__all__ = [
    "DynamicLRUExpertCacheState",
    "EXL3DynamicLRUSwiGLURoutedExpertsWeight",
    "PreparedEXL3DynamicLRUSwiGLURoutedExperts",
    "allocate_mapped_host_tensor",
    "build_dynamic_lru_swiglu_experts",
    "exl3_dynamic_lru_disposable_tensors",
    "release_exl3_dynamic_lru_session_state",
    "validate_dynamic_lru_config",
]
