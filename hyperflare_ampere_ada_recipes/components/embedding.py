# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone SM80/SM86/SM89 CUDA-graph-safe embedding lookup (EXL3 4-bit and BF16)."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from ignition.preparation.triton import launch_triton, prepare_triton

from .exl3 import EXL3EmbeddingWeight, PreparedEXL3Embedding


@triton.jit
def _bf16_embedding_gather_kernel(
    WEIGHT,
    IDS,
    NUM_ROWS,
    OUT,
    WEIGHT_ROW_STRIDE,
    OUT_ROW_STRIDE,
    VOCAB: tl.constexpr,
    HIDDEN: tl.constexpr,
    HAS_NUM_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather BF16 rows by token ID with inactive/out-of-range row zeroing."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = (tile * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = cols < HIDDEN
    out_offs = row * OUT_ROW_STRIDE + cols

    live = tl.full((), True, tl.int1)
    if HAS_NUM_ROWS:
        live = row < tl.load(NUM_ROWS).to(tl.int64)
    tok = tl.load(IDS + row, mask=live, other=-1).to(tl.int64)
    valid = live & (tok >= 0) & (tok < VOCAB)
    if not valid:
        tl.store(OUT + out_offs, tl.zeros((BLOCK,), dtype=tl.bfloat16), mask=mask)
        return
    vals = tl.load(WEIGHT + tok * WEIGHT_ROW_STRIDE + cols, mask=mask, other=0.0)
    tl.store(OUT + out_offs, vals, mask=mask)


class PreparedEmbedding:
    """Unified prepared token embedding lookup supporting VRAM BF16 tensors,
    CUDA device views over mapped-host BF16 allocations, and EXL3 4-bit tables.
    """

    def __init__(
        self,
        weight: EXL3EmbeddingWeight | torch.Tensor,
        ids: torch.Tensor,
        output: torch.Tensor,
        *,
        session: Any,
        name: str,
        num_rows: torch.Tensor | None = None,
    ) -> None:
        self.weight = weight
        self.ids = ids
        self.output: torch.Tensor | None = output
        self.num_rows = num_rows
        self._output_layout = (tuple(output.shape), tuple(output.stride()), output.dtype)

        if isinstance(weight, EXL3EmbeddingWeight):
            self._exl3: PreparedEXL3Embedding | None = PreparedEXL3Embedding(
                weight, ids, output, session=session, name=name, num_rows=num_rows
            )
            self._compiled_all = None
            self._compiled_masked = None
            return

        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise TypeError("PreparedEmbedding expects EXL3EmbeddingWeight or 2D BF16 torch.Tensor")
        if not weight.is_cuda or not output.is_cuda or not ids.is_cuda:
            raise ValueError("PreparedEmbedding requires CUDA tensors")
        device = weight.device
        if output.device != device or ids.device != device:
            raise ValueError("PreparedEmbedding weight, ids, and output must share one CUDA device")
        if num_rows is not None and num_rows.device != device:
            raise ValueError("PreparedEmbedding num_rows must reside on the same CUDA device")
        if weight.stride(1) != 1:
            raise ValueError("PreparedEmbedding weight must have unit inner stride")
        if output.ndim != 2 or int(output.shape[1]) != int(weight.shape[1]) or output.dtype != torch.bfloat16 or output.stride(1) != 1:
            raise ValueError(
                f"PreparedEmbedding output must be 2D BF16 [rows, {weight.shape[1]}] with unit inner stride"
            )
        if ids.ndim != 1 or int(ids.shape[0]) != int(output.shape[0]) or not ids.is_contiguous():
            raise ValueError(
                f"PreparedEmbedding ids must be contiguous 1D of length {output.shape[0]}"
            )
        self._exl3 = None
        self._device = device
        self._vocab = int(weight.shape[0])
        self._hidden = int(weight.shape[1])
        self._rows = int(output.shape[0])
        self._dummy_num_rows = torch.zeros((1,), dtype=torch.int32, device=device)
        block = 256
        self._grid = (self._rows, triton.cdiv(self._hidden, block), 1)
        self._base_opts = dict(
            VOCAB=self._vocab,
            HIDDEN=self._hidden,
            BLOCK=block,
            num_warps=4,
        )
        nr_probe = num_rows if num_rows is not None else self._dummy_num_rows
        with torch.cuda.device(device):
            self._compiled_all = prepare_triton(
                _bf16_embedding_gather_kernel,
                (
                    weight,
                    ids,
                    nr_probe,
                    output,
                    weight.stride(0),
                    output.stride(0),
                ),
                self._grid,
                HAS_NUM_ROWS=False,
                **self._base_opts,
            ).compiled
            self._compiled_masked = prepare_triton(
                _bf16_embedding_gather_kernel,
                (
                    weight,
                    ids,
                    nr_probe,
                    output,
                    weight.stride(0),
                    output.stride(0),
                ),
                self._grid,
                HAS_NUM_ROWS=True,
                **self._base_opts,
            ).compiled

    def functional(self, *, session: Any, dynamic_inputs: bool = False) -> PreparedEmbedding:
        if self._exl3 is not None:
            self._exl3.functional(session=session, dynamic_inputs=dynamic_inputs)
            if self.output is not None:
                self.output = None
            if dynamic_inputs:
                self.ids = self.num_rows = None
            return self
        self.output = None
        if dynamic_inputs:
            self.ids = self.num_rows = None
        return self

    def __call__(
        self,
        ids: torch.Tensor | None = None,
        *,
        token_ids: torch.Tensor | None = None,
        num_rows: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._exl3 is not None:
            return self._exl3(ids, token_ids=token_ids, num_rows=num_rows, output=output)
        if token_ids is not None:
            if ids is not None:
                raise ValueError("embedding token IDs must be supplied once")
            ids = token_ids
        src_ids = self.ids if ids is None else ids
        if src_ids is None:
            raise ValueError("PreparedEmbedding requires token ids")
        if src_ids.ndim != 1 or int(src_ids.shape[0]) != self._rows or not src_ids.is_contiguous():
            raise ValueError(f"PreparedEmbedding ids must be contiguous 1D of length {self._rows}")
        if src_ids.device != self._device:
            raise ValueError("PreparedEmbedding ids must reside on the prepared CUDA device")
        src_num_rows = self.num_rows if num_rows is None else num_rows
        if src_num_rows is not None and src_num_rows.device != self._device:
            raise ValueError("PreparedEmbedding num_rows must reside on the prepared CUDA device")
        dst = output if output is not None else self.output
        if dst is None:
            shape, stride, dtype = self._output_layout
            dst = torch.empty_strided(shape, stride, dtype=dtype, device=self._device)
        else:
            if (
                dst.ndim != 2
                or tuple(dst.shape) != (self._rows, self._hidden)
                or dst.dtype != torch.bfloat16
                or dst.stride(1) != 1
                or dst.device != self._device
            ):
                raise ValueError(
                    f"PreparedEmbedding output must be BF16 ({self._rows}, {self._hidden}) with unit inner stride on {self._device}"
                )
        assert isinstance(self.weight, torch.Tensor)
        has_num_rows = src_num_rows is not None
        compiled = self._compiled_masked if has_num_rows else self._compiled_all
        with torch.cuda.device(self._device):
            launch_triton(
                _bf16_embedding_gather_kernel,
                compiled,
                (
                    self.weight,
                    src_ids,
                    src_num_rows if has_num_rows else self._dummy_num_rows,
                    dst,
                    self.weight.stride(0),
                    dst.stride(0),
                ),
                self._grid,
                HAS_NUM_ROWS=has_num_rows,
                **self._base_opts,
            )
        return dst


__all__ = [
    "PreparedEmbedding",
]
