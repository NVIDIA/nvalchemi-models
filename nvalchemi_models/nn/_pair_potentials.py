# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General atomwise pair potentials for atomistic models."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from nvalchemi_models.nn._graph import scatter_sum
from nvalchemi_models.nn._units import BOHR_TO_ANGSTROM, HARTREE_TO_EV

__all__ = ("ZBLRepulsion",)

Envelope = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
_SCREENING_ANGSTROM_PER_BOHR = 0.529


class ZBLRepulsion(nn.Module):
    """Ziegler-Biersack-Littmark repulsion reduced onto receiver atoms.

    Each directed edge contributes half of its pair energy to its receiver,
    so reciprocal edges count each physical pair once after reduction.

    Parameters
    ----------
    envelope : callable or None, optional
        Function ``envelope(distances, z_sender, z_receiver)`` returning one
        cutoff factor per edge. ``None`` applies no cutoff.
    scale : float, optional
        Multiplier applied to the four ZBL screening coefficients.
    dtype : torch.dtype, optional
        Floating-point dtype for stored coefficients.
    """

    def __init__(
        self,
        *,
        envelope: Envelope | None = None,
        scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.envelope = envelope
        self.register_buffer(
            "c",
            torch.tensor([0.1818, 0.5099, 0.2802, 0.02817], dtype=dtype) * float(scale),
        )
        self.register_buffer("a_exp", torch.tensor(0.300, dtype=dtype))
        self.register_buffer("a_prefactor", torch.tensor(0.4543, dtype=dtype))

    def forward(
        self,
        distances: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Compute directed-edge ZBL energies and sum them onto receivers.

        Parameters
        ----------
        distances : torch.Tensor, shape (E,)
            Pair distances in angstrom.
        atomic_numbers : torch.Tensor, shape (N,)
            Integer atomic numbers.
        edge_index : torch.Tensor, shape (2, E)
            Sender and receiver indices.

        Returns
        -------
        torch.Tensor, shape (N,)
            Per-atom repulsion energies.
        """
        if distances.ndim != 1:
            raise ValueError("distances must have shape (num_edges,)")
        if edge_index.ndim != 2 or edge_index.shape != (2, distances.shape[0]):
            raise ValueError("edge_index must have shape (2, num_edges)")
        if atomic_numbers.ndim != 1:
            raise ValueError("atomic_numbers must have shape (num_nodes,)")
        if atomic_numbers.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("atomic_numbers must use an integer dtype")
        sender, receiver = edge_index
        z_sender = torch.index_select(atomic_numbers, 0, sender)
        z_receiver = torch.index_select(atomic_numbers, 0, receiver)
        z_sender_value = z_sender.to(dtype=distances.dtype)
        z_receiver_value = z_receiver.to(dtype=distances.dtype)
        screening_length = (
            self.a_prefactor.to(distances.dtype)
            * _SCREENING_ANGSTROM_PER_BOHR
            / (
                torch.pow(z_sender_value, self.a_exp.to(distances.dtype))
                + torch.pow(z_receiver_value, self.a_exp.to(distances.dtype))
            )
        )
        distance_over_screening_length = distances / screening_length
        screening = (
            self.c[0].to(distances.dtype) * torch.exp(-3.2 * distance_over_screening_length)
            + self.c[1].to(distances.dtype) * torch.exp(-0.9423 * distance_over_screening_length)
            + self.c[2].to(distances.dtype) * torch.exp(-0.4028 * distance_over_screening_length)
            + self.c[3].to(distances.dtype) * torch.exp(-0.2016 * distance_over_screening_length)
        )
        pair_energy = (
            0.5
            * HARTREE_TO_EV
            * BOHR_TO_ANGSTROM
            * z_sender_value
            * z_receiver_value
            * screening
            / distances
        )
        if self.envelope is not None:
            factors = self.envelope(distances, z_sender, z_receiver)
            if factors.shape != distances.shape:
                raise ValueError("envelope must return one value per edge")
            pair_energy = pair_energy * factors
        return scatter_sum(pair_energy.unsqueeze(-1), receiver, atomic_numbers.shape[0]).squeeze(-1)
