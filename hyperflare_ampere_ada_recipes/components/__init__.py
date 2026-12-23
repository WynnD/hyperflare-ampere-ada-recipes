# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable CUDA-graph-safe SM80/SM86/SM89 (Ampere and Ada) model components.

Keep this package initializer free of PyTorch, Triton, FlashInfer, Humming, and
CUDA imports so offline recipe declarations and CLI commands do not load GPU
runtimes on import. Import concrete GPU operator modules explicitly (for
example ``from hyperflare_ampere_ada_recipes.components.flashinfer_attention import ...``).
"""

from .capabilities import (
    ADA_CAPABILITIES,
    AMPERE_ADA_CAPABILITIES,
    AMPERE_CAPABILITIES,
    is_ampere_or_ada,
    normalize_capability,
    require_ampere_or_ada,
    sm_version,
    supports_native_fp8,
)

__all__ = [
    "ADA_CAPABILITIES",
    "AMPERE_ADA_CAPABILITIES",
    "AMPERE_CAPABILITIES",
    "is_ampere_or_ada",
    "normalize_capability",
    "require_ampere_or_ada",
    "sm_version",
    "supports_native_fp8",
]
