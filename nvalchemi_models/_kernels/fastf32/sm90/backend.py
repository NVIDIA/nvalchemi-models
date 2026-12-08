# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SM90 FastF32 backend declaration."""

from __future__ import annotations

from nvalchemi_models._kernels.fastf32.linear._backend_contract import BackendSpec
from nvalchemi_models._kernels.fastf32.registry import SM90

BACKEND = BackendSpec(
    name="sm90",
    capability=SM90,
    grouped_gemm_module=("nvalchemi_models._kernels.fastf32.sm90.grouped_gemm"),
    grouped_gemm_runtime_name="bf16x6_grouped_rs_bn128",
    persistent_cta_caps=((32, 4), (64, 4)),
)

__all__ = ("BACKEND",)
