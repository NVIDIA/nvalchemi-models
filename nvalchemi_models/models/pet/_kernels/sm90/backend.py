# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declare the SM90 attention runtime and PET's BF16x6 tuning.

The optimized PET preset selects FP16x3 in ``prepare_optimized_pet()``.
``BF16X6_OPTIONS`` applies when the model selects BF16x6. A K tile of 64
with up to two thread blocks per SM improved throughput on the PET shapes
measured by ``benchmarks/gemm_shapes.py``.
"""

from nvalchemi_models.models.pet._kernels._attention_backend import AttentionBackend

BF16X6_OPTIONS: dict[str, int] = {
    "block_k": 64,
    "forward_cta_cap_per_sm": 2,
    "backward_cta_cap_per_sm": 2,
}

ATTENTION_BACKEND = AttentionBackend(
    name="fused_attention_sm90",
    capability=(9, 0),
    module="nvalchemi_models.models.pet._kernels.sm90.attention.runtime",
    core_maths=("fp32", "fp16x3", "bf16x6"),
    default_gemm="fp16x3",
)
