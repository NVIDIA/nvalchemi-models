# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using AIMNetCentral source as an implementation reference:
# https://github.com/isayevlab/aimnetcentral
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""AIMNet2-specific short-range Coulomb correction."""

from __future__ import annotations

import torch
from torch import nn

from nvalchemi_models.nn._radial.cutoffs import exponential_cutoff
from nvalchemi_models.nn._radial.protocols import CutoffFunction
from nvalchemi_models.nn._units import BOHR_TO_ANGSTROM, HARTREE_TO_EV


def short_range_coulomb_pair_energies(
    charge_products: torch.Tensor,
    distances: torch.Tensor,
    cutoff: torch.Tensor,
    cutoff_function: CutoffFunction = exponential_cutoff,
) -> torch.Tensor:
    """Evaluate cutoff-screened Coulomb pair terms.

    Parameters
    ----------
    charge_products : torch.Tensor
        Pairwise charge products.
    distances : torch.Tensor
        Pair distances in angstrom.
    cutoff : torch.Tensor
        Positive screening cutoff radius.
    cutoff_function : callable, optional
        Envelope receiving ``(distances, cutoff)``. Default is
        :func:`~nvalchemi_models.nn._radial.cutoffs.exponential_cutoff`.

    Returns
    -------
    torch.Tensor
        Screened ordered-pair energies with the broadcast shape of the inputs.

    Notes
    -----
    The ``0.5 * HARTREE_TO_EV * BOHR_TO_ANGSTROM`` factor is part of the
    ordered-neighbor convention. Callers sum these terms directly over each
    central atom's neighbors; they must not apply a second half factor.

    Zero distances are intentionally not regularized and therefore produce an
    infinite or undefined result.
    """
    return (
        0.5
        * HARTREE_TO_EV
        * BOHR_TO_ANGSTROM
        * charge_products
        * cutoff_function(distances, cutoff)
        / distances
    )


class ShortRangeCoulomb(nn.Module):
    """State-owning screened Coulomb potential with a configurable envelope.

    Parameters
    ----------
    cutoff : float
        Positive screening cutoff radius.
    dtype : torch.dtype, optional
        Cutoff-buffer dtype. Default is ``torch.float32``.
    cutoff_function : callable, optional
        Envelope receiving ``(distances, cutoff)``. Default is
        :func:`~nvalchemi_models.nn._radial.cutoffs.exponential_cutoff`.

    Notes
    -----
    Coincident atoms are not regularized. The module propagates ``inf`` or
    ``nan`` from the Coulomb division; callers that need geometry diagnostics
    must handle those values at their own boundary.
    """

    def __init__(
        self,
        cutoff: float,
        *,
        dtype: torch.dtype = torch.float32,
        cutoff_function: CutoffFunction = exponential_cutoff,
    ) -> None:
        """Initialize the potential with a persistent screening cutoff.

        Parameters
        ----------
        cutoff : float
            Positive screening cutoff radius.
        dtype : torch.dtype, optional
            Cutoff-buffer dtype. Default is ``torch.float32``.
        cutoff_function : callable, optional
            Envelope receiving ``(distances, cutoff)``. Default is
            :func:`~nvalchemi_models.nn._radial.cutoffs.exponential_cutoff`.
        """
        super().__init__()
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=dtype))
        self.cutoff_function = cutoff_function

    def forward(self, charge_products: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate short-range Coulomb terms.

        Parameters
        ----------
        charge_products : torch.Tensor
            Pairwise charge products.
        distances : torch.Tensor
            Pair distances in angstrom.

        Returns
        -------
        torch.Tensor
            Screened ordered-pair energies. Coincident atoms produce an
            unregularized non-finite value.
        """
        return short_range_coulomb_pair_energies(
            charge_products,
            distances,
            self.cutoff,
            self.cutoff_function,
        )
