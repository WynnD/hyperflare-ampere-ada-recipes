# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone SM80/SM86/SM89 QSA selector wrapping stock flashinfer Triton and CuTe DSL selector kernels."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from b12x.attention.qsa import _kernels as qsa_kernels

_MAX_WORKSPACE_Q_ROWS = 512
_MAX_SCORE_CHUNK_GROUPS = 65536
_DEFAULT_SCORE_WORKSPACE_BYTES = 32 * 1024 * 1024


def _score_workspace_geometry(
    work_rows: int,
    group_budget: int,
    max_groups: int,
    ws_bytes: int,
) -> tuple[int, int, int]:
    score_width_limit = max(1, ws_bytes // (work_rows * 4))
    score_width_limit = min(score_width_limit, group_budget + _MAX_SCORE_CHUNK_GROUPS)
    if max_groups <= score_width_limit:
        score_chunk_groups = max_groups
        score_workspace_width = max_groups
    else:
        score_chunk_groups = score_width_limit - group_budget
        if score_chunk_groups <= 0:
            raise ValueError("QSA score workspace cannot hold one top-k carry row")
        score_workspace_width = group_budget + score_chunk_groups
    num_score_chunks = math.ceil(max_groups / score_chunk_groups)
    return score_chunk_groups, score_workspace_width, num_score_chunks


@dataclass(frozen=True)
class QSASelectorScratch:
    """Shared static scratch buffers for serialized ``PreparedQSASelectorSM8x`` instances."""

    prepared_query: torch.Tensor
    scores: torch.Tensor
    eligible_counts: torch.Tensor
    merge_lengths: torch.Tensor
    topk_values: torch.Tensor
    topk_ids: torch.Tensor
    topk_values_b: torch.Tensor
    topk_ids_b: torch.Tensor
    tie_counts: torch.Tensor
    greater_counts: torch.Tensor
    greater_totals: torch.Tensor
    thresholds: torch.Tensor
    stable_values: torch.Tensor
    stable_ids: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_q_rows: int,
        *,
        max_groups: int,
        device: torch.device,
        index_heads: int = 4,
        index_head_dim: int = 128,
        group_budget: int = 512,
        score_workspace_bytes: int = _DEFAULT_SCORE_WORKSPACE_BYTES,
    ) -> QSASelectorScratch:
        work_rows = min(int(max_q_rows), _MAX_WORKSPACE_Q_ROWS)
        _, score_width, _ = _score_workspace_geometry(
            work_rows, int(group_budget), int(max_groups), int(score_workspace_bytes)
        )
        return cls(
            prepared_query=torch.empty(
                (work_rows, int(index_heads), int(index_head_dim)), dtype=torch.bfloat16, device=device
            ),
            scores=torch.empty((work_rows, score_width), dtype=torch.float32, device=device),
            eligible_counts=torch.zeros((work_rows,), dtype=torch.int32, device=device),
            merge_lengths=torch.zeros((work_rows,), dtype=torch.int32, device=device),
            topk_values=torch.empty((int(max_q_rows), int(group_budget)), dtype=torch.float32, device=device),
            topk_ids=torch.empty((int(max_q_rows), int(group_budget)), dtype=torch.int32, device=device),
            topk_values_b=torch.empty((work_rows, int(group_budget)), dtype=torch.float32, device=device),
            topk_ids_b=torch.empty((work_rows, int(group_budget)), dtype=torch.int32, device=device),
            tie_counts=torch.zeros((work_rows,), dtype=torch.int32, device=device),
            greater_counts=torch.zeros((work_rows,), dtype=torch.int32, device=device),
            greater_totals=torch.zeros((work_rows,), dtype=torch.int32, device=device),
            thresholds=torch.zeros((work_rows,), dtype=torch.float32, device=device),
            stable_values=torch.empty((work_rows, int(group_budget)), dtype=torch.float32, device=device),
            stable_ids=torch.empty((work_rows, int(group_budget)), dtype=torch.int32, device=device),
        )


class PreparedQSASelectorSM8x:
    """SM80/SM86/SM89 CUDA-graph-safe QSA compressed-key ring updater and top-K selector."""

    def __init__(
        self,
        caps: Any,
        device: torch.device,
        *,
        score_workspace_bytes: int | None = None,
        scratch: QSASelectorScratch | None = None,
        cache_only: bool = False,
    ) -> None:
        self.caps = caps
        self.device = torch.device(device)
        self.max_q_rows = int(caps.max_q_rows)
        self.work_rows = min(self.max_q_rows, _MAX_WORKSPACE_Q_ROWS)
        self.group_budget = int(caps.group_budget)
        self.max_groups = int(caps.max_groups)
        self.sm_count = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        self._support: dict[str, object] | None = None

        if cache_only and scratch is None:
            self.score_chunk_groups = 0
            self.score_workspace_width = 0
            self.num_score_chunks = 0
            self.prepared_query = None
            self.scores = None
            self.eligible_counts = None
            self.merge_lengths = None
            self.topk_values = None
            self.topk_ids = None
            self.topk_values_b = None
            self.topk_ids_b = None
            self.tie_counts = None
            self.greater_counts = None
            self.greater_totals = None
            self.thresholds = None
            self.stable_values = None
            self.stable_ids = None
            return

        if scratch is not None:
            ws_width = int(scratch.scores.shape[1])
            if self.max_groups <= ws_width:
                self.score_chunk_groups = self.max_groups
                self.score_workspace_width = self.max_groups
            else:
                self.score_chunk_groups = ws_width - self.group_budget
                if self.score_chunk_groups <= 0:
                    raise ValueError("shared QSASelectorScratch scores width too small for group_budget")
                self.score_workspace_width = self.group_budget + self.score_chunk_groups
            self.num_score_chunks = math.ceil(self.max_groups / self.score_chunk_groups)
            self.prepared_query = scratch.prepared_query[: self.work_rows]
            self.scores = scratch.scores[: self.work_rows, : self.score_workspace_width]
            self.eligible_counts = scratch.eligible_counts[: self.work_rows]
            self.merge_lengths = scratch.merge_lengths[: self.work_rows]
            self.topk_values = scratch.topk_values[: self.max_q_rows]
            self.topk_ids = scratch.topk_ids[: self.max_q_rows]
            self.topk_values_b = scratch.topk_values_b[: self.work_rows]
            self.topk_ids_b = scratch.topk_ids_b[: self.work_rows]
            self.tie_counts = scratch.tie_counts[: self.work_rows]
            self.greater_counts = scratch.greater_counts[: self.work_rows]
            self.greater_totals = scratch.greater_totals[: self.work_rows]
            self.thresholds = scratch.thresholds[: self.work_rows]
            self.stable_values = scratch.stable_values[: self.work_rows]
            self.stable_ids = scratch.stable_ids[: self.work_rows]
        else:
            ws_bytes = (
                _DEFAULT_SCORE_WORKSPACE_BYTES
                if score_workspace_bytes is None
                else int(score_workspace_bytes)
            )
            (
                self.score_chunk_groups,
                self.score_workspace_width,
                self.num_score_chunks,
            ) = _score_workspace_geometry(self.work_rows, self.group_budget, self.max_groups, ws_bytes)
            own = QSASelectorScratch.allocate(
                self.max_q_rows,
                max_groups=self.max_groups,
                device=self.device,
                index_heads=int(caps.index_heads),
                index_head_dim=int(caps.index_head_dim),
                group_budget=self.group_budget,
                score_workspace_bytes=ws_bytes,
            )
            self.prepared_query = own.prepared_query
            self.scores = own.scores
            self.eligible_counts = own.eligible_counts
            self.merge_lengths = own.merge_lengths
            self.topk_values = own.topk_values
            self.topk_ids = own.topk_ids
            self.topk_values_b = own.topk_values_b
            self.topk_ids_b = own.topk_ids_b
            self.tie_counts = own.tie_counts
            self.greater_counts = own.greater_counts
            self.greater_totals = own.greater_totals
            self.thresholds = own.thresholds
            self.stable_values = own.stable_values
            self.stable_ids = own.stable_ids

    def run(
        self,
        *,
        index_query: torch.Tensor,
        raw_index_key: torch.Tensor,
        request_ids: torch.Tensor,
        query_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        is_prefilling: torch.Tensor,
        raw_state_slot_ids: torch.Tensor,
        raw_k_ring: torch.Tensor,
        raw_logical_positions: torch.Tensor,
        raw_rope_positions: torch.Tensor,
        raw_interval_start_positions: torch.Tensor,
        compressed_k_cache: torch.Tensor,
        compressed_block_table: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        index_k_norm_weight: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        selected_positions: torch.Tensor,
        cache_only: bool = False,
    ) -> None:
        support = self._support
        with torch.cuda.device(self.device):
            self._run_on_device(
                support=support,
                index_query=index_query,
                raw_index_key=raw_index_key,
                request_ids=request_ids,
                query_positions=query_positions,
                rope_positions=rope_positions,
                sequence_lengths=sequence_lengths,
                query_start_loc=query_start_loc,
                is_prefilling=is_prefilling,
                raw_state_slot_ids=raw_state_slot_ids,
                raw_k_ring=raw_k_ring,
                raw_logical_positions=raw_logical_positions,
                raw_rope_positions=raw_rope_positions,
                raw_interval_start_positions=raw_interval_start_positions,
                compressed_k_cache=compressed_k_cache,
                compressed_block_table=compressed_block_table,
                index_q_norm_weight=index_q_norm_weight,
                index_k_norm_weight=index_k_norm_weight,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                selected_positions=selected_positions,
                cache_only=cache_only,
            )

    def _run_on_device(
        self,
        *,
        support: Any,
        index_query: torch.Tensor,
        raw_index_key: torch.Tensor,
        request_ids: torch.Tensor,
        query_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        query_start_loc: torch.Tensor,
        is_prefilling: torch.Tensor,
        raw_state_slot_ids: torch.Tensor,
        raw_k_ring: torch.Tensor,
        raw_logical_positions: torch.Tensor,
        raw_rope_positions: torch.Tensor,
        raw_interval_start_positions: torch.Tensor,
        compressed_k_cache: torch.Tensor,
        compressed_block_table: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        index_k_norm_weight: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        selected_positions: torch.Tensor,
        cache_only: bool = False,
    ) -> None:
        qsa_kernels.launch_compress_completed_groups(
            raw_index_key=raw_index_key,
            query_positions=query_positions,
            rope_positions=rope_positions,
            request_ids=request_ids,
            query_start_loc=query_start_loc,
            raw_state_slot_ids=raw_state_slot_ids,
            raw_k_ring=raw_k_ring,
            raw_logical_positions=raw_logical_positions,
            raw_rope_positions=raw_rope_positions,
            key_norm_weight=index_k_norm_weight,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            compressed_cache=compressed_k_cache,
            compressed_block_table=compressed_block_table,
            caps=self.caps,
            _prepared=support,
        )
        qsa_kernels.launch_commit_raw_ring(
            raw_index_key=raw_index_key,
            query_positions=query_positions,
            rope_positions=rope_positions,
            request_ids=request_ids,
            query_start_loc=query_start_loc,
            sequence_lengths=sequence_lengths,
            is_prefilling=is_prefilling,
            raw_state_slot_ids=raw_state_slot_ids,
            raw_k_ring=raw_k_ring,
            raw_logical_positions=raw_logical_positions,
            raw_rope_positions=raw_rope_positions,
            raw_interval_start_positions=raw_interval_start_positions,
            caps=self.caps,
            _prepared=support,
        )
        if cache_only:
            return

        assert self.prepared_query is not None and self.scores is not None
        assert self.eligible_counts is not None and self.merge_lengths is not None
        assert self.topk_values is not None and self.topk_ids is not None
        assert self.topk_values_b is not None and self.topk_ids_b is not None
        assert self.tie_counts is not None and self.greater_counts is not None
        assert self.greater_totals is not None and self.thresholds is not None
        assert self.stable_values is not None and self.stable_ids is not None

        rows = int(request_ids.shape[0])
        for row_offset in range(0, rows, self.work_rows):
            chunk_rows = min(self.work_rows, rows - row_offset)
            row_slice = slice(row_offset, row_offset + chunk_rows)
            chunk_request_ids = request_ids[row_slice]
            chunk_positions = query_positions[row_slice]
            chunk_rope = rope_positions[row_slice]
            chunk_prepared = self.prepared_query[:chunk_rows]
            chunk_scores = self.scores[:chunk_rows]
            chunk_eligible = self.eligible_counts[:chunk_rows]
            chunk_merge_lengths = self.merge_lengths[:chunk_rows]
            chunk_topk_values = self.topk_values[row_slice]
            chunk_topk_ids = self.topk_ids[row_slice]
            chunk_topk_values_b = self.topk_values_b[:chunk_rows]
            chunk_topk_ids_b = self.topk_ids_b[:chunk_rows]
            chunk_tie_counts = self.tie_counts[:chunk_rows]
            chunk_greater_counts = self.greater_counts[:chunk_rows]
            chunk_greater_totals = self.greater_totals[:chunk_rows]
            chunk_thresholds = self.thresholds[:chunk_rows]
            chunk_stable_values = self.stable_values[:chunk_rows]
            chunk_stable_ids = self.stable_ids[:chunk_rows]

            qsa_kernels.launch_prepare_index_query(
                index_query=index_query[row_slice],
                request_ids=chunk_request_ids,
                norm_weight=index_q_norm_weight,
                rope_positions=chunk_rope,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                prepared_query=chunk_prepared,
                caps=self.caps,
                _prepared=support,
            )

            for score_chunk in range(self.num_score_chunks):
                group_offset = score_chunk * self.score_chunk_groups
                group_count = min(self.score_chunk_groups, self.max_groups - group_offset)
                if group_offset:
                    qsa_kernels.launch_stage_topk_carry(
                        prior_values=chunk_topk_values,
                        eligible_counts=chunk_eligible,
                        scores=chunk_scores,
                        group_offset=group_offset,
                        group_budget=self.group_budget,
                        skip_empty_merge=True,
                        sm_count=self.sm_count,
                        _prepared=support,
                    )
                qsa_kernels.launch_score_representatives_tiled(
                    prepared_query=chunk_prepared,
                    query_positions=chunk_positions,
                    request_ids=chunk_request_ids,
                    sequence_lengths=sequence_lengths,
                    compressed_cache=compressed_k_cache,
                    compressed_block_table=compressed_block_table,
                    scores=chunk_scores,
                    eligible_counts=chunk_eligible,
                    merge_lengths=chunk_merge_lengths,
                    group_offset=group_offset,
                    group_count=group_count,
                    caps=self.caps,
                    reuse_eligible=bool(group_offset),
                    skip_empty_merge=bool(group_offset),
                    sm_count=self.sm_count,
                    _prepared=support,
                )
                qsa_kernels.launch_topk_groups(
                    scores=chunk_scores,
                    eligible_counts=chunk_merge_lengths,
                    topk_values=chunk_topk_values_b,
                    topk_group_ids=chunk_topk_ids_b,
                    group_budget=self.group_budget,
                    skip_negative_lengths=bool(group_offset),
                    sm_count=self.sm_count,
                    _prepared=support,
                )
                qsa_kernels.launch_stabilize_topk(
                    scores=chunk_scores,
                    merge_lengths=chunk_merge_lengths,
                    prior_ids=chunk_topk_ids,
                    eligible_counts=chunk_eligible,
                    topk_values=chunk_topk_values,
                    topk_group_ids=chunk_topk_ids,
                    radix_topk_values=chunk_topk_values_b,
                    tie_counts=chunk_tie_counts,
                    greater_counts=chunk_greater_counts,
                    stable_values=chunk_stable_values,
                    stable_ids=chunk_stable_ids,
                    thresholds=chunk_thresholds,
                    greater_totals=chunk_greater_totals,
                    group_offset=group_offset,
                    group_budget=self.group_budget,
                    sm_count=self.sm_count,
                    _prepared=support,
                )

            qsa_kernels.launch_expand_selected_groups(
                topk_group_ids=chunk_topk_ids,
                eligible_counts=chunk_eligible,
                query_positions=chunk_positions,
                selected_positions=selected_positions[row_slice],
                caps=self.caps,
                _prepared=support,
            )

    def warmup(self, **kwargs: Any) -> None:
        """Pre-compile all selector kernels on inactive rows before CUDA graph capture."""
        warm_kwargs = dict(kwargs)
        req_ids = warm_kwargs["request_ids"]
        full_rows = int(req_ids.shape[0])
        inactive_req = torch.full_like(req_ids, -1)
        warm_kwargs["request_ids"] = inactive_req
        with torch.cuda.device(self.device):
            self.run(**warm_kwargs)
            if not warm_kwargs.get("cache_only", False) and full_rows > 1:
                # Warm distinct b12x row-dispatch buckets (<= self.work_rows) without mutating live caches.
                buckets = sorted(
                    {
                        r
                        for r in (1, 16, 64, 128, 256, 384, min(full_rows, self.work_rows))
                        if 1 <= r < full_rows
                    }
                )
                for r in buckets:
                    sub = dict(warm_kwargs)
                    sub["index_query"] = warm_kwargs["index_query"][:r]
                    sub["raw_index_key"] = warm_kwargs["raw_index_key"][:r]
                    sub["request_ids"] = inactive_req[:r]
                    sub["query_positions"] = warm_kwargs["query_positions"][:r]
                    sub["rope_positions"] = warm_kwargs["rope_positions"][:r]
                    sub["selected_positions"] = warm_kwargs["selected_positions"][:r]
                    self.run(**sub)
            torch.cuda.synchronize(self.device)


__all__ = [
    "PreparedQSASelectorSM8x",
    "QSASelectorScratch",
]
