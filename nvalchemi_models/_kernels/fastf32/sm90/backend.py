# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SM90 FastF32 backend declaration."""

from __future__ import annotations

from nvalchemi_models._kernels.fastf32._backend_contract import GemmBackendSpec
from nvalchemi_models._kernels.fastf32.linear._backend_contract import BackendSpec
from nvalchemi_models._kernels.fastf32.registry import SM90

GROUPED_GEMM = BackendSpec(
    name="sm90",
    capability=SM90,
    grouped_gemm_module=("nvalchemi_models._kernels.fastf32.sm90.grouped_gemm"),
    grouped_gemm_runtime_name="bf16x6_grouped_rs_bn128",
    persistent_cta_caps=((32, 4), (64, 4)),
)

FP16X3_GEMM = GemmBackendSpec(
    name="fp16x3_wgmma_sm90",
    capability=SM90,
    module="nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3",
    entry="gemm_fp16x3_wgmma",
    gated="nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3_swiglu",
)

__all__ = ("GROUPED_GEMM", "FP16X3_GEMM")
