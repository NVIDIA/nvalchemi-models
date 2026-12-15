# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PET kernel selection and FastF32 (BF16x6) GEMM tuning for SM80.

Block K=32 with two CTAs per SM is fastest or tied across the measured
PET shapes. Block K=64 permits only one CTA per SM on this architecture.
"""

from nvalchemi_models.models.pet._kernels._attention_backend import AttentionBackend

BF16X6_OPTIONS: dict[str, int] = {
    "block_k": 32,
    "forward_cta_cap_per_sm": 2,
    "backward_cta_cap_per_sm": 2,
}

ATTENTION_BACKEND = AttentionBackend(
    name="fused_attention_sm80",
    capability=(8, 0),
    module="nvalchemi_models.models.pet._kernels.common.attention.runtime",
    core_maths=("fp32", "fp16x3"),
    default_gemm="fp16x3",
)
