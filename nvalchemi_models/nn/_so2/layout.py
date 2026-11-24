# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense real-harmonic degree to order layout conversion."""

from __future__ import annotations

import torch
from torch import nn

from nvalchemi_models.nn._spherical_layout import validate_degrees

__all__ = ("DegreeToOrderLayout",)


class DegreeToOrderLayout(nn.Module):
    """Reorder full degree-major real harmonics into rectangular M-major layout.

    A degree-major input has shape ``[..., (lmax+1)**2]`` and orders each
    degree by ``m=-l,...,+l`` about the Y axis. ``to_m`` maps it to shape
    ``[..., sum(2*min(l,mmax)+1 for l in 0..lmax)]``. The M-major result
    groups ``m=0`` first, then for each positive ``m`` groups real ``+m`` and
    imaginary ``-m`` components across increasing degrees. When ``mmax`` is
    smaller than ``lmax``, columns for excluded components are omitted.

    Parameters
    ----------
    lmax : int
        Maximum spherical degree, supported for any non-negative degree.
    mmax : int
        Maximum retained absolute order, constrained to ``0 <= mmax <= lmax``.

    Attributes
    ----------
    to_m : torch.Tensor
        Non-persistent projection matrix from degree-major to retained M-major
        coefficients.
    m_size : tuple of int
        Number of retained coefficients for each non-negative order.
    """

    def __init__(self, lmax: int, mmax: int) -> None:
        super().__init__()
        validate_degrees(lmax, mmax)
        self.lmax = lmax
        self.mmax = mmax

        ordered_indices: list[int] = []
        sizes: list[int] = []
        for order in range(mmax + 1):
            by_degree = [degree * degree + degree + order for degree in range(order, lmax + 1)]
            sizes.append(len(by_degree))
            ordered_indices.extend(by_degree)
            if order:
                ordered_indices.extend(
                    degree * degree + degree - order for degree in range(order, lmax + 1)
                )

        indices = torch.tensor(ordered_indices, dtype=torch.int32)
        to_m = torch.zeros((indices.numel(), (lmax + 1) ** 2), dtype=torch.float32)
        rows = torch.arange(indices.numel(), dtype=torch.int32)
        to_m[rows, indices] = 1.0
        self.register_buffer("to_m", to_m, persistent=False)
        self.register_buffer("_indices", indices, persistent=False)
        self.m_size = tuple(sizes)
