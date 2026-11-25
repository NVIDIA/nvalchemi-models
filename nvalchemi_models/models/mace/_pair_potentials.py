# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using MACE source as an implementation reference:
# https://github.com/ACEsuit/mace
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""MACE-specific pair-potential envelopes."""

from __future__ import annotations

import torch
from torch import nn

from nvalchemi_models.nn._elements import COVALENT_RADII
from nvalchemi_models.nn._radial.cutoffs import polynomial_cutoff


class CovalentRadiiPolynomialEnvelope(nn.Module):
    """Apply the MACE ZBL polynomial envelope from source-compatible buffers.

    Parameters
    ----------
    order : int
        Polynomial cutoff order.
    dtype : torch.dtype
        Floating-point dtype for the covalent-radii buffer.
    """

    def __init__(self, order: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.register_buffer("p", torch.tensor(order, dtype=torch.int32))
        self.register_buffer("covalent_radii", torch.tensor(COVALENT_RADII, dtype=dtype))

    def forward(
        self,
        distances: torch.Tensor,
        z_sender: torch.Tensor,
        z_receiver: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate one envelope factor per directed edge.

        Parameters
        ----------
        distances : torch.Tensor, shape (E,)
            Pair distances.
        z_sender : torch.Tensor, shape (E,)
            Atomic numbers at edge senders.
        z_receiver : torch.Tensor, shape (E,)
            Atomic numbers at edge receivers.

        Returns
        -------
        torch.Tensor, shape (E,)
            Polynomial cutoff factors using the sum of the endpoint radii.
        """
        if z_sender.dtype in (torch.uint8, torch.int8, torch.int16):
            z_sender = z_sender.to(dtype=torch.int32)
        if z_receiver.dtype in (torch.uint8, torch.int8, torch.int16):
            z_receiver = z_receiver.to(dtype=torch.int32)
        radii = self.covalent_radii.to(dtype=distances.dtype)
        cutoff = torch.index_select(radii, 0, z_sender) + torch.index_select(radii, 0, z_receiver)
        return polynomial_cutoff(distances, cutoff, self.p)
