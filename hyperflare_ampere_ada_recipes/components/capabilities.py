# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline-safe NVIDIA Ampere (SM80/SM86) and Ada Lovelace (SM89) capability helpers.

Keep this module free of PyTorch, Triton, FlashInfer, and CUDA imports so
declaration modules (`recipe.py`, `parameters.py`, and registries) can import
capability constants and validation helpers without initializing a GPU runtime.
"""

from __future__ import annotations

AMPERE_CAPABILITIES: tuple[tuple[int, int], ...] = ((8, 0), (8, 6))
ADA_CAPABILITIES: tuple[tuple[int, int], ...] = ((8, 9),)
AMPERE_ADA_CAPABILITIES: tuple[tuple[int, int], ...] = (
    *AMPERE_CAPABILITIES,
    *ADA_CAPABILITIES,
)


def normalize_capability(capability: tuple[int, int]) -> tuple[int, int]:
    """Validate and return a ``(major, minor)`` CUDA compute capability tuple."""
    if (
        not isinstance(capability, tuple)
        or len(capability) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in capability)
    ):
        raise ValueError(
            f"expected (major, minor) integer compute capability tuple, got {capability!r}"
        )
    return (int(capability[0]), int(capability[1]))


def sm_version(capability: tuple[int, int]) -> int:
    """Convert ``(major, minor)`` into a packed integer SM version (for example, ``(8, 6) -> 86``)."""
    major, minor = normalize_capability(capability)
    return major * 10 + minor


def is_ampere_or_ada(capability: tuple[int, int]) -> bool:
    """Return whether ``capability`` is a supported Ampere (SM80/SM86) or Ada (SM89) target."""
    return normalize_capability(capability) in AMPERE_ADA_CAPABILITIES


def require_ampere_or_ada(capability: tuple[int, int], *, context: str = "operator") -> tuple[int, int]:
    """Validate that ``capability`` is SM80, SM86, or SM89, raising ``ValueError`` otherwise."""
    cap = normalize_capability(capability)
    if cap not in AMPERE_ADA_CAPABILITIES:
        supported = ", ".join(f"SM{m}{n}" for m, n in AMPERE_ADA_CAPABILITIES)
        raise ValueError(
            f"{context} requires {supported}, got SM{cap[0]}{cap[1]}"
        )
    return cap


def supports_native_fp8(capability: tuple[int, int]) -> bool:
    """Return whether ``capability`` supports native FP8 Tensor Core execution (Ada SM89)."""
    return require_ampere_or_ada(capability, context="FP8 capability check") in ADA_CAPABILITIES
