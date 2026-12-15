# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SM80 FastF32 backend declaration."""

from __future__ import annotations

from nvalchemi_models._kernels.fastf32._backend_contract import GemmBackendSpec
from nvalchemi_models._kernels.fastf32.linear._backend_contract import BackendSpec
from nvalchemi_models._kernels.fastf32.registry import SM80

GROUPED_GEMM = BackendSpec(
    name="sm80",
    capability=SM80,
    grouped_gemm_module=("nvalchemi_models._kernels.fastf32.sm80.grouped_gemm"),
    grouped_gemm_runtime_name="bf16x6_grouped_sm80_hmma_cpasync_bn128",
    persistent_cta_caps=((32, 2), (64, 1)),
)

FP16X3_GEMM = GemmBackendSpec(
    name="fp16x3_mma_sm80",
    capability=SM80,
    module="nvalchemi_models._kernels.fastf32.common.mma_fp16x3",
    entry="gemm_fp16x3_mma",
    gated="nvalchemi_models._kernels.fastf32.common.mma_fp16x3_swiglu",
)

__all__ = ("GROUPED_GEMM", "FP16X3_GEMM")
