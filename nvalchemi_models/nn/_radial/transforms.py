# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distance reparametrizations for radial models.

Transforms in this module are generic numerical mappings from physical edge
distances to radial-basis coordinates; they do not define model readout policy.

The element-aware Agnesi mapping follows the MACE reference convention
(mace/modules/radial.py, comparison release 0.3.16), which cites the radial
transformations in "ACEpotentials.jl: A Julia implementation of the atomic
cluster expansion", J. Chem. Phys. 159, 164101 (2023),
https://doi.org/10.1063/5.0158783. Covalent-radius data are credited in
nvalchemi_models.nn._elements.
"""

import torch
from torch import nn

from nvalchemi_models.nn._elements import COVALENT_RADII

__all__ = ("agnesi_transform", "AgnesiTransform")


def agnesi_transform(
    distances: torch.Tensor,
    atomic_numbers: torch.Tensor,
    edge_index: torch.Tensor,
    q: torch.Tensor,
    p: torch.Tensor,
    a: torch.Tensor,
    covalent_radii: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the element-aware Agnesi distance reparametrization.

    Parameters
    ----------
    distances : torch.Tensor
        Edge distances with shape ``(num_edges, 1)``.
    atomic_numbers : torch.Tensor
        Atomic-number vocabulary indexed by nodes, shape ``(num_nodes,)``.
    edge_index : torch.Tensor
        Directed sender/receiver indices with shape ``(2, num_edges)``.
    q, p, a : torch.Tensor
        Scalar Agnesi shape parameters.
    covalent_radii : torch.Tensor
        Covalent radii indexed by atomic number.

    Returns
    -------
    torch.Tensor
        Reparametrized distances with shape ``(num_edges, 1)``.
    """
    sender, receiver = edge_index
    z_u = torch.index_select(atomic_numbers, 0, sender)
    z_v = torch.index_select(atomic_numbers, 0, receiver)
    r0 = 0.5 * (
        torch.index_select(covalent_radii, 0, z_u) + torch.index_select(covalent_radii, 0, z_v)
    ).unsqueeze(-1)
    scaled = distances / r0
    return (1 + a * torch.pow(scaled, q) / (1 + torch.pow(scaled, q - p))).reciprocal()


class AgnesiTransform(nn.Module):
    """State-owning element-aware Agnesi distance transform.

    Parameters
    ----------
    q, p, a : float, optional
        Agnesi shape parameters. Defaults define the canonical transform.
    dtype : torch.dtype, optional
        Persistent-buffer dtype. Default is ``torch.float32``.
    """

    def __init__(
        self,
        q: float = 0.9183,
        p: float = 4.5791,
        a: float = 1.0805,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initialize shape parameters and covalent-radii data.

        Parameters
        ----------
        q, p, a : float, optional
            Agnesi shape parameters. Defaults define the canonical transform.
        dtype : torch.dtype, optional
            Persistent-buffer dtype. Default is ``torch.float32``.
        """
        super().__init__()
        self.register_buffer("q", torch.tensor(q, dtype=dtype))
        self.register_buffer("p", torch.tensor(p, dtype=dtype))
        self.register_buffer("a", torch.tensor(a, dtype=dtype))
        self.register_buffer("covalent_radii", torch.tensor(COVALENT_RADII, dtype=dtype))

    def forward(
        self, distances: torch.Tensor, atomic_numbers: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Transform edge distances with the configured covalent-radius table.

        Parameters
        ----------
        distances : torch.Tensor
            Edge distances with shape ``(num_edges, 1)``.
        atomic_numbers : torch.Tensor
            Atomic numbers indexed by node.
        edge_index : torch.Tensor
            Directed sender/receiver indices.

        Returns
        -------
        torch.Tensor
            Reparametrized distances with shape ``(num_edges, 1)``.
        """
        return agnesi_transform(
            distances,
            atomic_numbers,
            edge_index,
            self.q,
            self.p,
            self.a,
            self.covalent_radii,
        )
