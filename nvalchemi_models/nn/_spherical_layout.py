# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Private spherical-degree validation and index layout helpers."""

from __future__ import annotations

import torch


def validate_degrees(lmax: int, mmax: int | None = None) -> None:
    """Validate a nonnegative maximum degree and optional order bound."""
    if lmax < 0:
        raise ValueError("lmax must be non-negative")
    if mmax is not None and not 0 <= mmax <= lmax:
        raise ValueError("mmax must be between 0 and lmax")


def degree_indices(lmax: int) -> torch.Tensor:
    """Return degree labels in degree-major real harmonic component order."""
    return torch.tensor(
        [degree for degree in range(lmax + 1) for _ in range(2 * degree + 1)],
        dtype=torch.int32,
    )
