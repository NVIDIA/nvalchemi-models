# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two-launch SM80 MACE radial-chain operators."""

from .custom_ops import hidden_radial_chain, hidden_radial_chain_dx

BACKEND = "mace_hidden_radial_chain_bf16x6_hmma_cpasync_sm80"
BACKWARD_BACKEND = "mace_hidden_radial_chain_dx_bf16x6_hmma_cpasync_sm80"
FORWARD_BACKEND = "mace_hidden_radial_chain_forward_bf16x6_hmma_cpasync_sm80"

__all__ = (
    "BACKEND",
    "BACKWARD_BACKEND",
    "FORWARD_BACKEND",
    "hidden_radial_chain",
    "hidden_radial_chain_dx",
)
