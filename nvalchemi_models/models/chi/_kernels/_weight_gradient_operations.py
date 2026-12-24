# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weight-gradient kernel: its registry spec and entry rows (imported by the weight-gradient route)."""

from __future__ import annotations

from nvalchemi_models.models.chi._kernels._layout import register_entries
from nvalchemi_models.models.chi._kernels._operations import (
    _HOPPER_AMPERE,
    CuteSpec,
    register_specs,
)

__all__ = ["WEIGHT_GRADIENT_ENTRIES", "WEIGHT_GRADIENT_SPEC"]

WEIGHT_GRADIENT_SPEC = CuteSpec(
    "weight_gradient_fast",
    "weight_gradient_fast",
    "entry.py",
    "weight gradient of a linear layer: fp32 operands split on chip into two bf16 pieces, three products",
    extra_capabilities=_HOPPER_AMPERE,
)

WEIGHT_GRADIENT_ENTRIES: dict[tuple[str, str], str] = {
    ("sm100", "weight_gradient_fast"): "entry.py::run",
    ("sm90", "weight_gradient_fast"): "entry.py::run",
    ("sm80", "weight_gradient_fast"): "entry.py::run",
}

register_specs((WEIGHT_GRADIENT_SPEC,))
register_entries(WEIGHT_GRADIENT_ENTRIES)
