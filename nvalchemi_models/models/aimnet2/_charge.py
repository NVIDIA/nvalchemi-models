# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using AIMNetCentral source as an implementation reference:
# https://github.com/isayevlab/aimnetcentral
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""Topology-neutral charge-channel constraints and transforms."""

from __future__ import annotations

import torch
from torch import nn

from nvalchemi_models.nn._graph import scatter_sum

__all__ = (
    "NSE",
    "nse",
)


def nse(
    targets: torch.Tensor,
    unconstrained: torch.Tensor,
    flexibility: torch.Tensor,
    molecule_index: torch.Tensor,
    *,
    epsilon: float = 1.0e-6,
) -> torch.Tensor:
    """Apply a regularized correction toward requested graph-level channels.

    AIMNetCentral's neural spin-charge equilibration (NSE) updates each atom's
    unconstrained channel value by its squared flexibility-weighted share of
    the graph-level residual. The module is topology-neutral: it only requires
    per-atom graph indices and supports one charge channel or two spin-polarized
    channels.

    Parameters
    ----------
    targets : torch.Tensor
        Requested channel totals with shape ``(B, C)``.
    unconstrained, flexibility : torch.Tensor
        Per-atom channel values and unconstrained flexibility logits, both
        with shape ``(N, C)``.
    molecule_index : torch.Tensor
        Per-atom graph assignment with shape ``(N,)``.
    epsilon : float, optional
        Denominator regularization added to graph flexibility sums.

    Returns
    -------
    torch.Tensor, shape (N, C)
        Per-atom channels after the regularized graph-residual correction.

    Notes
    -----
    The denominator includes ``epsilon``, so graph totals need not equal
    ``targets`` exactly. Graphs with zero flexibility retain their
    unconstrained channel values.
    """
    num_graphs = targets.shape[0]
    accumulation_dtype = torch.float64 if unconstrained.dtype == torch.float64 else torch.float32
    values = unconstrained.to(accumulation_dtype)
    flexibility_squared = flexibility.square().to(accumulation_dtype)
    # Keep reductions separate to avoid a compiled buffer-reuse error with the
    # packed cat/chunk formulation.
    target_values = targets.to(accumulation_dtype)
    if num_graphs == 1 and accumulation_dtype == torch.float32:
        # All atoms belong to graph zero. Broadcast its totals so both the
        # forward and the backward reduce along the atom axis. Gathering a
        # repeated graph index would scatter-add every gradient into one row.
        graph_residual = target_values - values.sum(dim=0, keepdim=True)
        graph_flexibility = flexibility_squared.sum(dim=0, keepdim=True)
    else:
        unconstrained_sum = scatter_sum(values, molecule_index, num_graphs)
        flexibility_sum = scatter_sum(flexibility_squared, molecule_index, num_graphs)
        graph_flexibility = torch.index_select(flexibility_sum, 0, molecule_index)
        graph_residual = torch.index_select(target_values - unconstrained_sum, 0, molecule_index)
    weights = flexibility_squared / (graph_flexibility + epsilon)
    return (values + weights * graph_residual).to(unconstrained.dtype)


class NSE(nn.Module):
    """Module wrapper around :func:`nse` with a fixed regularization value.

    Parameters
    ----------
    epsilon : float, optional
        Denominator regularization added to graph flexibility sums.
        Defaults to ``1e-6``.
    """

    def __init__(self, *, epsilon: float = 1.0e-6) -> None:
        """Initialize the denominator regularization for graph corrections."""
        super().__init__()
        self.epsilon = epsilon

    def forward(
        self,
        targets: torch.Tensor,
        unconstrained: torch.Tensor,
        flexibility: torch.Tensor,
        molecule_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the regularized graph-residual correction to per-atom channels.

        Parameters
        ----------
        targets : torch.Tensor, shape (B, C)
            Requested total for each graph and charge channel.
        unconstrained : torch.Tensor, shape (N, C)
            Per-atom channel values before graph conservation correction.
        flexibility : torch.Tensor, shape (N, C)
            Per-atom flexibility logits used to distribute each graph residual.
        molecule_index : torch.Tensor, shape (N,)
            Graph index for each atom.

        Returns
        -------
        torch.Tensor, shape (N, C)
            Per-atom channels after the regularized graph-residual correction.
        """
        return nse(
            targets,
            unconstrained,
            flexibility,
            molecule_index,
            epsilon=self.epsilon,
        )
