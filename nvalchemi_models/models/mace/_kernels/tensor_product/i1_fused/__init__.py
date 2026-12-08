# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict-FP32 fused tensor-product forward for MACE interaction 1."""

from .custom_ops import i1_fused_pair_feature_forward

FORWARD_BACKEND = "mace_i1_fused_pair_feature_forward_fp32_sm90"

__all__ = (
    "FORWARD_BACKEND",
    "i1_fused_pair_feature_forward",
)
