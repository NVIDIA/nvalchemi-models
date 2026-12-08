# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible distance VJP for the five UMA-S radial branches."""

from __future__ import annotations

import torch
from torch import Tensor  # Runtime custom-op schemas resolve this annotation.


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_radial_tangent_dot", mutates_args=(), device_types="cuda"
)
def radial_tangent_dot(gradients: list[Tensor], tangents: list[Tensor]) -> Tensor:
    """Return one distance cotangent per edge."""
    from .common.radial_tangent_dot import run_radial_tangent_dot  # noqa: PLC0415

    return run_radial_tangent_dot(gradients, tangents)


@radial_tangent_dot.register_fake
def _fake_radial_tangent_dot(gradients, tangents):
    return gradients[0].new_empty((gradients[0].shape[0],))
