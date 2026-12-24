# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Learnable cutoff envelope adapted from FairChem's polynomial envelope.

Origin: FairChem release ``fairchem_core-2.22.0``,
commit ``bb0a062a9a08d8b3ad3995aca5b9765e07804990``,
``src/fairchem/core/models/uma/nn/radial.py::PolynomialEnvelope``.
Only the ``forward(d_scaled)`` call shape and the masked return for ``d_scaled >= 1`` are
inherited; Chi replaces the polynomial with the learnable ``(1 - x^alpha)^beta`` envelope and
its softplus-clamped exponents. The original FairChem portions remain MIT; NVIDIA
modifications are licensed under ``Apache-2.0``. The inherited MIT license is reproduced in
``.licenses/FairChem-MIT.txt``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inverse_softplus(x: float) -> float:
    """Inverse of softplus: returns y such that softplus(y) = x."""
    return math.log(math.exp(x) - 1.0)


class LearnableEnvelope(torch.nn.Module):
    """Parametric envelope env(x) = (1 - x^α)^β mapping [0,1] → [1,0].

    Learnable α controls plateau length near 1; β controls smoothness at cutoff.
    """

    def __init__(
        self,
        alpha_init: float = 7.5,
        beta_init: float = 5.0,
        min_value: float = 3.0,
        max_value: float = 9.0,
        learnable: bool = True,
    ) -> None:
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value
        # Learnable exponents avoid a fused fixed-pow kernel. learnable=False
        # pins alpha/beta as buffers so they never enter the optimizer.
        raw_alpha = torch.tensor([_inverse_softplus(alpha_init)])
        raw_beta = torch.tensor([_inverse_softplus(beta_init)])
        if learnable:
            self.raw_alpha_cutoff = nn.Parameter(raw_alpha)
            self.raw_beta_cutoff = nn.Parameter(raw_beta)
        else:
            self.register_buffer("raw_alpha_cutoff", raw_alpha)
            self.register_buffer("raw_beta_cutoff", raw_beta)

    def forward(self, d_scaled: torch.Tensor) -> torch.Tensor:
        alpha = F.softplus(self.raw_alpha_cutoff).clamp(min=self.min_value, max=self.max_value)
        beta = F.softplus(self.raw_beta_cutoff).clamp(min=self.min_value, max=self.max_value)
        inner = (1.0 - d_scaled.pow(alpha)).clamp(min=0.0)
        env_val = inner.pow(beta)
        return torch.where(d_scaled < 1.0, env_val, torch.zeros_like(env_val))
