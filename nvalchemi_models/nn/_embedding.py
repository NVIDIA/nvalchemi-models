# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Learned categorical embeddings for compact species indices."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ("SpeciesEmbedding",)


class SpeciesEmbedding(nn.Module):
    """Trainable scalar table selected by compact int32 species indices.

    The output is ``weight[species_indices] / sqrt(num_species)``. The row
    count includes any reserved checkpoint row in the configured table.

    Parameters
    ----------
    num_species : int
        Number of rows in the species table.
    output_width : int
        Number of learned scalar features per species.
    """

    def __init__(self, *, num_species: int, output_width: int) -> None:
        super().__init__()
        self.num_species = num_species
        self.output_width = output_width
        self.weight = nn.Parameter(torch.empty(num_species, output_width))
        self.output_scale = num_species**-0.5
        nn.init.normal_(self.weight)

    def forward(self, species_indices: torch.Tensor) -> torch.Tensor:
        """Select learned rows without materializing one-hot features.

        Parameters
        ----------
        species_indices : torch.Tensor
            Compact species indices with shape ``(N,)`` and dtype
            ``torch.int32``.

        Returns
        -------
        torch.Tensor
            Scaled scalar embeddings with shape ``(N, output_width)``.
        """
        return F.embedding(species_indices, self.weight) * self.output_scale
