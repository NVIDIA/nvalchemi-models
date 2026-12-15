# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PET kernel selection for SM120."""

from nvalchemi_models.models.pet._kernels._attention_backend import AttentionBackend

ATTENTION_BACKEND = AttentionBackend(
    name="fused_attention_sm120",
    capability=(12, 0),
    module="nvalchemi_models.models.pet._kernels.common.attention.runtime",
    core_maths=("fp32", "fp16x3"),
    default_gemm="fp16x3",
    opt_in="PET_DEV_FP16X3_SM120",
)
