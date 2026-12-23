# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-importable `ParameterGroup` definitions shared across Ampere/Ada recipes.

Keep this module free of PyTorch, Triton, FlashInfer, and CUDA imports so CLI
help, checkpoint resolution, and memory planning run without a GPU runtime.
"""

from __future__ import annotations

from ignition.parameters import ParameterGroup  # noqa: F401
