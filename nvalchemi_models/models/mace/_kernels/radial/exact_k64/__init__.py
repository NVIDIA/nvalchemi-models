# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-qualified MACE exact-K64 BF16x6 forward and dX kernels."""

from .plan import (
    BACKEND,
    BACKEND_SM80,
    BACKEND_SM90,
    INPUT_WIDTH,
    SUPPORTED_OUTPUT_WIDTHS,
    ExactK64RuntimeInfo,
    PreparedExactK64Projection,
    prepare_exact_k64_projection,
)

__all__ = (
    "BACKEND",
    "BACKEND_SM80",
    "BACKEND_SM90",
    "INPUT_WIDTH",
    "SUPPORTED_OUTPUT_WIDTHS",
    "ExactK64RuntimeInfo",
    "PreparedExactK64Projection",
    "prepare_exact_k64_projection",
)
