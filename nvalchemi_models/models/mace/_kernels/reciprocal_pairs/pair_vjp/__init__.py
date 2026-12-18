# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-driven direct pair-weight VJP for pair-major MACE graphs."""

from .custom_ops import (
    PAIRS_PER_CTA_BY_DESCRIPTOR,
    pair_weight_vjp_descriptor,
)
from .specs import (
    DESCRIPTOR_SPECS,
    LAYER_SPECS,
    derive_and_validate_spec,
    descriptor_spec,
    layer_spec,
)

__all__ = (
    "DESCRIPTOR_SPECS",
    "LAYER_SPECS",
    "PAIRS_PER_CTA_BY_DESCRIPTOR",
    "descriptor_spec",
    "derive_and_validate_spec",
    "layer_spec",
    "pair_weight_vjp_descriptor",
)
