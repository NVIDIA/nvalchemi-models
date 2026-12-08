# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared cuEq dispatch for MACE FastF32 symmetric contractions."""

from .custom_ops import (
    fastf32_uniform_1d,
    register_uniform_1d_plan,
)
from .plan import PreparedUniform1DPlan, prepare_uniform_1d_plan

__all__ = (
    "PreparedUniform1DPlan",
    "fastf32_uniform_1d",
    "prepare_uniform_1d_plan",
    "register_uniform_1d_plan",
)
