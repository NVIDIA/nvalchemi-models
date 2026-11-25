# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed periodic systems shared by native and isolated upstream E2E routes."""

from __future__ import annotations

from typing import NamedTuple

import torch

if __package__:
    from ._workloads import alpha_quartz_primitive
else:
    from _workloads import alpha_quartz_primitive


class PeriodicSystem(NamedTuple):
    """One fixed periodic system expressed with fractional coordinates."""

    atomic_numbers: tuple[int, ...]
    fractional_positions: tuple[tuple[float, float, float], ...]
    cell: tuple[tuple[float, float, float], ...]


_SYSTEMS = (
    PeriodicSystem(
        atomic_numbers=(14, 14, 8, 8, 8, 8),
        fractional_positions=(
            (0.12, 0.16, 0.21),
            (0.62, 0.54, 0.67),
            (0.31, 0.19, 0.32),
            (0.10, 0.70, 0.58),
            (0.74, 0.61, 0.79),
            (0.49, 0.87, 0.13),
        ),
        cell=((9.1, 0.0, 0.0), (1.1, 8.6, 0.0), (-0.3, 0.7, 10.2)),
    ),
)


def systems_as_tensors(
    *, device: torch.device, dtype: torch.dtype
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    """Materialize the fixed alpha-quartz systems as tensor triples.

    Parameters
    ----------
    device : torch.device
        Device on which positions, cells, and atomic numbers are allocated.
    dtype : torch.dtype
        Floating-point dtype used for Cartesian positions and cells.

    Returns
    -------
    tuple of (torch.Tensor, torch.Tensor, torch.Tensor)
        Atomic numbers, Cartesian positions, and cell for the ambient primitive
        followed by the fixed six-atom periodic test system.
    """
    primitive = alpha_quartz_primitive(device=device, dtype=dtype)
    result = [(primitive.atomic_numbers, primitive.positions, primitive.cell)]
    for system in _SYSTEMS:
        cell = torch.tensor(system.cell, dtype=dtype, device=device)
        fractional = torch.tensor(system.fractional_positions, dtype=dtype, device=device)
        result.append(
            (
                torch.tensor(system.atomic_numbers, dtype=torch.int32, device=device),
                fractional @ cell,
                cell,
            )
        )
    return tuple(result)
