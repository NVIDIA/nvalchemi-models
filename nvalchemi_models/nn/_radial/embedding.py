# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composable radial feature embeddings.

The module separates radial-basis evaluation, optional element-aware distance
transforms, and cutoff application so model families can reuse the numerical
pieces without sharing model-specific policy.
"""

from typing import Any

import torch
from torch import nn

from nvalchemi_models.nn._radial.protocols import RadialBasis

__all__ = ("RadialEmbedding",)


class RadialEmbedding(nn.Module):
    """Compose a radial basis, cutoff envelope, and optional transform.

    Parameters
    ----------
    basis : torch.nn.Module
        Module mapping transformed distances to radial features.
    cutoff : torch.nn.Module
        Module mapping original distances to a scalar envelope.
    transform : torch.nn.Module | None, optional
        Module mapping ``(distances, *transform_args)`` to transformed
        distances. Default is ``None``.
    apply_cutoff : bool, optional
        Whether to multiply the basis features by the envelope. If ``False``,
        the un-applied envelope is returned separately. Default is ``True``.
    """

    def __init__(
        self,
        basis: RadialBasis,
        cutoff: nn.Module,
        *,
        transform: nn.Module | None = None,
        apply_cutoff: bool = True,
    ) -> None:
        """Initialize the compositional radial embedding.

        Parameters
        ----------
        basis : torch.nn.Module
            Module mapping transformed distances to radial features.
        cutoff : torch.nn.Module
            Module mapping original distances to a scalar envelope.
        transform : torch.nn.Module or None, optional
            Module mapping ``(distances, *transform_args)`` to transformed
            distances. Default is ``None``.
        apply_cutoff : bool, optional
            Whether to multiply basis features by the envelope. Default is
            ``True``.
        """
        super().__init__()
        self.basis = basis
        self.cutoff = cutoff
        self.transform = transform
        self.apply_cutoff = apply_cutoff

    def forward(
        self, distances: torch.Tensor, *transform_args: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluate the composed radial embedding.

        Parameters
        ----------
        distances : torch.Tensor
            Original edge distances.
        *transform_args : Any
            Additional positional arguments consumed by ``transform``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None]
            Basis features and ``None`` when the cutoff was applied, otherwise
            the separate cutoff envelope.
        """
        envelope = self.cutoff(distances)
        transformed = (
            distances if self.transform is None else self.transform(distances, *transform_args)
        )
        features = self.basis(transformed)
        if self.apply_cutoff:
            while envelope.ndim < features.ndim:
                envelope = envelope.unsqueeze(-1)
            return features * envelope, None
        return features, envelope
