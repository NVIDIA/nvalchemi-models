# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared deterministic geometries used by repository tools."""

from __future__ import annotations

from typing import NamedTuple

import torch


class PeriodicGeometry(NamedTuple):
    """One periodic geometry with a row-vector lattice basis."""

    atomic_numbers: torch.Tensor
    positions: torch.Tensor
    cell: torch.Tensor


_ALPHA_QUARTZ_LATTICE = (
    (4.9137, 0.0, 0.0),
    (-2.45685, 4.255385, 0.0),
    (0.0, 0.0, 5.4047),
)
_ALPHA_QUARTZ_FRACTIONAL_COORDINATES = (
    (0.5303, 0.0, 0.0),
    (0.0, 0.5303, 1.0 / 3.0),
    (0.4697, 0.4697, 2.0 / 3.0),
    (0.5867, 0.7328, 0.8812),
    (0.2672, 0.8539, 0.21453333333333324),
    (0.1461, 0.4133, 0.5478666666666667),
    (0.8539, 0.2672, 0.11880000000000002),
    (0.4133, 0.1461, 0.7854666666666667),
    (0.7328, 0.5867, 0.4521333333333333),
)
_ALPHA_QUARTZ_ATOMIC_NUMBERS = (14, 14, 14, 8, 8, 8, 8, 8, 8)


def alpha_quartz_primitive(*, device: torch.device, dtype: torch.dtype) -> PeriodicGeometry:
    """Materialize the fixed nine-atom alpha-quartz primitive cell.

    Parameters
    ----------
    device : torch.device
        Device for the cell, coordinates, and atomic numbers.
    dtype : torch.dtype
        Floating-point dtype for cell and Cartesian position tensors.

    Returns
    -------
    PeriodicGeometry
        Atomic numbers with shape ``(9,)``, Cartesian positions with shape
        ``(9, 3)``, and the row-vector cell with shape ``(3, 3)``.
    """
    cell = torch.tensor(_ALPHA_QUARTZ_LATTICE, device=device, dtype=dtype)
    fractional = torch.tensor(_ALPHA_QUARTZ_FRACTIONAL_COORDINATES, device=device, dtype=dtype)
    return PeriodicGeometry(
        atomic_numbers=torch.tensor(_ALPHA_QUARTZ_ATOMIC_NUMBERS, device=device, dtype=torch.int32),
        positions=fractional @ cell,
        cell=cell,
    )
