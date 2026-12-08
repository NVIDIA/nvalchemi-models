# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal FastF32 helpers backed by six BF16 tensor-core products.

Linear helpers are resolved lazily to defer PyTorch operator registration.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nvalchemi_models._kernels.fastf32.linear import (
        FastF32Linear,
        GroupedLinearPath,
        PreparedGroupedLinear,
        prepare_block_diagonal_linear,
        prepare_dense_linear,
        prepare_grouped_linear,
    )

__all__ = (
    "FastF32Linear",
    "GroupedLinearPath",
    "PreparedGroupedLinear",
    "prepare_block_diagonal_linear",
    "prepare_dense_linear",
    "prepare_grouped_linear",
)


def __getattr__(name: str) -> Any:
    """Resolve the ready-made linear API without importing optional GPU code."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("nvalchemi_models._kernels.fastf32.linear"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy names in interactive discovery."""
    return sorted((*globals(), *__all__))
