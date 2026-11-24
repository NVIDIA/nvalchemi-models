# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversions between total charge/spin and alpha/beta channels."""

from __future__ import annotations

import torch

__all__ = ("charge_spin_to_alpha_beta", "alpha_beta_to_charge_spin")


def charge_spin_to_alpha_beta(
    total_charge: torch.Tensor,
    total_spin: torch.Tensor,
) -> torch.Tensor:
    """Convert total charge and spin targets to alpha and beta channels.

    Parameters
    ----------
    total_charge : torch.Tensor
        Per-graph total charges with shape ``(B,)``.
    total_spin : torch.Tensor
        Per-graph spin charges with shape ``(B,)``.

    Returns
    -------
    torch.Tensor
        Alpha and beta targets with shape ``(B, 2)`` in that order.
    """
    return torch.stack(
        (0.5 * (total_charge + total_spin), 0.5 * (total_charge - total_spin)), dim=-1
    )


def alpha_beta_to_charge_spin(channels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert alpha/beta atom channels to total and spin charge channels.

    Parameters
    ----------
    channels : torch.Tensor
        Per-atom alpha and beta channels with shape ``(N, 2)``.

    Returns
    -------
    tuple of torch.Tensor
        Per-atom total charge ``alpha + beta`` and spin charge ``alpha - beta``,
        each with shape ``(N,)``.
    """
    return channels.sum(dim=-1), channels[:, 0] - channels[:, 1]
