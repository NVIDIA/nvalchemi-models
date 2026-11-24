# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Radial basis functions and their state-owning PyTorch modules.

The shifted-Gaussian helpers construct uniformly spaced parameters. The Bessel
helpers support both fixed and trainable frequency coefficients without
changing the evaluated mathematical basis.
"""

import math
from collections.abc import Sequence
from typing import Literal

import torch
from torch import nn

from nvalchemi_models.nn._radial._gaussian import (
    resolve_shifted_gaussian_parameters,
    shifted_gaussian_basis,
)

__all__ = ("ShiftedGaussianBasis", "bessel_basis", "BesselBasis")


class ShiftedGaussianBasis(nn.Module):
    """State-owning shifted-Gaussian radial basis.

    Parameters
    ----------
    centers : torch.Tensor
        Center positions with shape ``(num_basis,)``.
    width : torch.Tensor
        Scalar or per-basis Gaussian width stored as a module buffer.
    persistent : bool, default True
        Whether centers and width are included in the module state dict.
    """

    def __init__(
        self,
        centers: torch.Tensor,
        width: torch.Tensor,
        *,
        persistent: bool = True,
    ) -> None:
        """Store explicit center and width values as buffers."""
        super().__init__()
        self.register_buffer("centers", centers.detach().clone(), persistent=persistent)
        self.register_buffer("width", width.detach().clone(), persistent=persistent)

    @classmethod
    def from_uniform_interval(
        cls,
        start: float,
        cutoff: float,
        num_basis: int,
        *,
        centers: torch.Tensor | Sequence[float] | None = None,
        width: torch.Tensor | float | None = None,
        endpoint: Literal["exclude", "include"] = "exclude",
        width_coefficient: float = 1.0,
        persistent: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> "ShiftedGaussianBasis":
        """Build a basis from explicit or uniformly inferred parameters.

        Parameters
        ----------
        start : float
            Lower radial-bound value used for inferred parameters.
        cutoff : float
            Exclusive upper radial bound used for inferred parameters.
        num_basis : int
            Number of shifted Gaussian features.
        centers : torch.Tensor | Sequence[float] | None, optional
            Explicit centers. ``None`` selects the uniform construction.
        width : torch.Tensor | float | None, optional
            Explicit width. ``None`` selects the uniform-basis width rule.
        endpoint : {"exclude", "include"}, default="exclude"
            Whether inferred centers include the upper endpoint. The legacy
            default excludes it.
        width_coefficient : float, default=1.0
            Positive multiplier in the inverse-square spacing width rule.
        persistent : bool, default=True
            Whether centers and width appear in the module state dict.
        dtype : torch.dtype, optional
            Buffer dtype. Default is ``torch.float32``.
        device : torch.device | str | None, optional
            Buffer device. Default is ``None``.

        Returns
        -------
        ShiftedGaussianBasis
            Basis initialized with the resolved persistent parameters.
        """
        resolved_centers, resolved_width = resolve_shifted_gaussian_parameters(
            start,
            cutoff,
            num_basis,
            centers=centers,
            width=width,
            endpoint=endpoint,
            width_coefficient=width_coefficient,
            dtype=dtype,
            device=device,
        )
        return cls(resolved_centers, resolved_width, persistent=persistent)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate shifted-Gaussian features.

        Parameters
        ----------
        distances : torch.Tensor
            Distances with arbitrary leading shape.

        Returns
        -------
        torch.Tensor
            Features with shape ``(*distances.shape, num_basis)``.
        """
        return shifted_gaussian_basis(distances, self.centers, self.width)


def bessel_basis(
    distances: torch.Tensor, frequencies: torch.Tensor, prefactor: torch.Tensor
) -> torch.Tensor:
    """Evaluate a radial Bessel expansion with explicit coefficients.

    Parameters
    ----------
    distances : torch.Tensor
        Distances with arbitrary leading shape.
    frequencies : torch.Tensor
        Bessel frequencies with shape ``(num_basis,)``.
    prefactor : torch.Tensor
        Scalar output normalization.

    Returns
    -------
    torch.Tensor
        Bessel features with shape ``(*distances.shape, num_basis)``.
    """
    return prefactor * frequencies * torch.sinc(frequencies * distances.unsqueeze(-1) / torch.pi)


class BesselBasis(nn.Module):
    """State-owning radial Bessel basis with optional trainable frequencies.

    Parameters
    ----------
    cutoff : float
        Radial cutoff used to initialize frequencies.
    num_basis : int, optional
        Number of Bessel frequencies. Default is ``8``.
    trainable : bool, optional
        Whether frequencies are a parameter rather than a persistent buffer.
    prefactor : float | None, optional
        Explicit output normalization. ``None`` uses ``sqrt(2 / cutoff)``.
    dtype : torch.dtype, optional
        Coefficient dtype. Default is ``torch.float32``.
    """

    def __init__(
        self,
        cutoff: float,
        num_basis: int = 8,
        *,
        trainable: bool = False,
        prefactor: float | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Initialize fixed or trainable Bessel frequency coefficients.

        Parameters
        ----------
        cutoff : float
            Radial cutoff used to initialize frequencies.
        num_basis : int, optional
            Number of Bessel frequencies. Default is ``8``.
        trainable : bool, optional
            Whether frequencies are a parameter rather than a persistent buffer.
        prefactor : float or None, optional
            Explicit output normalization. ``None`` uses ``sqrt(2 / cutoff)``.
        dtype : torch.dtype, optional
            Coefficient dtype. Default is ``torch.float32``.
        """
        super().__init__()
        frequencies = torch.arange(1, num_basis + 1, dtype=dtype) * (math.pi / cutoff)
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=dtype))
        self.register_buffer(
            "prefactor",
            torch.tensor(math.sqrt(2.0 / cutoff) if prefactor is None else prefactor, dtype=dtype),
        )
        if trainable:
            self.frequencies = nn.Parameter(frequencies)
        else:
            self.register_buffer("frequencies", frequencies)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Evaluate Bessel features.

        Parameters
        ----------
        distances : torch.Tensor
            Distance tensor with shape ``(...,)`` or ``(..., 1)``.

        Returns
        -------
        torch.Tensor
            Features with shape ``(..., num_basis)``.
        """
        if distances.ndim > 1 and distances.shape[-1] == 1:
            distances = distances.squeeze(-1)
        return bessel_basis(distances, self.frequencies, self.prefactor)
