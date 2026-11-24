# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable literal graph scenarios shared by family and runtime tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphScenario:
    """Immutable literal atoms, batching, cells, and directed edges for one scenario."""

    name: str
    atomic_numbers: tuple[int, ...]
    positions: tuple[tuple[float, float, float], ...]
    batch_idx: tuple[int, ...]
    batch_ptr: tuple[int, ...]
    edge_pairs: tuple[tuple[int, int], ...]
    cells: tuple[tuple[tuple[float, float, float], ...], ...]
    lattice_shifts: tuple[tuple[int, int, int], ...]
    cartesian_shifts: tuple[tuple[float, float, float], ...]
    edge_weights: tuple[float, ...]
    charge: tuple[float, ...] = (0.35, -0.2, 0.0)
    spin: tuple[float, ...] = (0.15, 0.3, 0.0)


PERIODIC_THREE_SYSTEMS = GraphScenario(
    name="three_systems_off_axis_periodic",
    atomic_numbers=(1, 8, 8, 1, 8, 1),
    positions=(
        (0.2, -0.3, 0.1),
        (1.1, 0.25, -0.15),
        (-0.4, 0.6, 0.2),
        (0.45, 1.3, -0.1),
        (1.25, 0.95, 0.55),
        (-0.7, -0.2, 0.8),
    ),
    batch_idx=(0, 0, 1, 1, 1, 2),
    batch_ptr=(0, 2, 5, 6),
    edge_pairs=((0, 1), (0, 1), (1, 0), (2, 3), (3, 2), (3, 4), (4, 3)),
    cells=(
        ((5.0, 0.2, 0.0), (0.0, 4.0, 0.1), (0.0, 0.0, 3.0)),
        ((4.0, 0.0, 0.1), (0.3, 3.0, 0.0), (0.0, 0.0, 2.0)),
        ((2.5, 0.0, 0.0), (0.0, 3.5, 0.2), (0.1, 0.0, 4.5)),
    ),
    lattice_shifts=(
        (0, 0, 0),
        (0, 1, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
    ),
    cartesian_shifts=(
        (0.0, 0.0, 0.0),
        (0.2, -0.4, 0.1),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.3, -0.1, 0.2),
        (-0.3, 0.1, -0.2),
    ),
    edge_weights=(0.7, 1.1, 1.3, 0.9, 1.4, 1.7, 0.6),
)


DERIVATIVE_VALUE_SCENARIO = GraphScenario(
    name="asymmetric_three_atom_derivative_values",
    atomic_numbers=(1, 8, 1),
    positions=((0.2, 0.3, 0.4), (2.7, 0.8, 0.65), (1.1, 1.6, 1.3)),
    batch_idx=(0, 0, 0),
    batch_ptr=(0, 3),
    edge_pairs=((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)),
    cells=(((3.2, 0.2, 0.1), (0.1, 3.7, 0.3), (0.2, 0.1, 4.1)),),
    lattice_shifts=(
        (-1, 0, 0),
        (0, 0, 0),
        (1, 0, 0),
        (1, 0, 0),
        (0, 0, 0),
        (-1, 0, 0),
    ),
    cartesian_shifts=((0.0, 0.0, 0.0),) * 6,
    edge_weights=(1.0,) * 6,
    charge=(0.0,),
    spin=(0.0,),
)
