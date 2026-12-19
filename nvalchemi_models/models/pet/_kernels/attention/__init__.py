# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run frozen PET attention for each atom and its neighbors on CUDA.

``FusedPETAttention`` runs the QKV projection, attention core, and output
projection as separate kernels. The projections support FP32, FP16x3, and
BF16x6. The attention core has its own arithmetic setting. See
``FusedPETAttention.from_attention()`` for options and defaults.

Use ``apply_fused_attention()`` to replace the attention layers in a frozen
model. ``_ops`` prepares projection plans and defines the PyTorch custom ops
and their backward rules. ``_backends`` selects the CUDA attention
implementation. The CuTe kernels live in ``../common/attention`` and
``../sm90/attention``.
"""

from nvalchemi_models.models.pet._kernels.attention._ops import (
    attention_unsupported_reason,
    core_math_unsupported_reason,
    split_pet_attention,
    split_pet_attention_dx,
    split_pet_attention_residual,
    split_pet_attention_residual_dx,
)
from nvalchemi_models.models.pet._kernels.attention.module import (
    FusedPETAttention,
    apply_fused_attention,
)

__all__ = (
    "FusedPETAttention",
    "apply_fused_attention",
    "core_math_unsupported_reason",
    "attention_unsupported_reason",
    "split_pet_attention",
    "split_pet_attention_dx",
    "split_pet_attention_residual",
    "split_pet_attention_residual_dx",
)
