# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public structural contracts for composable radial components.

These protocols deliberately describe behavior rather than impose inheritance.
Built-in :class:`torch.nn.Module` implementations and lightweight external
callables can therefore compose with the same radial and pair-potential APIs.
"""

from typing import Protocol

import torch

__all__ = ("CutoffFunction", "RadialBasis")


class RadialBasis(Protocol):
    """Protocol for a radial basis that expands distances into feature channels."""

    def __call__(self, distances: torch.Tensor) -> torch.Tensor:
        """Expand distances into radial features.

        Parameters
        ----------
        distances : torch.Tensor
            Distances at which to evaluate the basis.

        Returns
        -------
        torch.Tensor
            Radial features whose leading dimensions match ``distances``.
        """


class CutoffFunction(Protocol):
    """Protocol for a radial cutoff function with an externally supplied radius."""

    def __call__(self, distances: torch.Tensor, cutoff: torch.Tensor) -> torch.Tensor:
        """Evaluate one cutoff envelope.

        Parameters
        ----------
        distances : torch.Tensor
            Distances at which to evaluate the envelope.
        cutoff : torch.Tensor
            Broadcastable outer cutoff radius.

        Returns
        -------
        torch.Tensor
            Envelope values with the same shape as ``distances``.
        """
