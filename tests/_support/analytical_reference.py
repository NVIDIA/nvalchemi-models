# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent closed-form references for the analytical runtime fixture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .family import GeometryInputMode
from .scenarios import GraphScenario


@dataclass(frozen=True)
class AnalyticalReference:
    """Outputs and parameter coefficients computed directly from scenario literals."""

    energy: torch.Tensor
    forces: torch.Tensor
    stress: torch.Tensor
    energy_coefficients: torch.Tensor
    force_coefficients: torch.Tensor
    stress_coefficients: torch.Tensor
    unsymmetrized_stress: torch.Tensor


_A = ((1.5, 0.25, -0.15), (0.25, 0.9, 0.2), (-0.15, 0.2, 1.2))


def _add(left: tuple[float, float, float], right: tuple[float, float, float]):
    """Add two three-dimensional vectors componentwise."""
    return tuple(x + y for x, y in zip(left, right, strict=True))


def _sub(left: tuple[float, float, float], right: tuple[float, float, float]):
    """Subtract the right vector from the left componentwise."""
    return tuple(x - y for x, y in zip(left, right, strict=True))


def _matvec(vector: tuple[float, float, float]):
    """Apply the literal reference quadratic-form matrix to one vector."""
    return tuple(sum(_A[i][j] * vector[j] for j in range(3)) for i in range(3))


def reference(
    scenario: GraphScenario,
    geometry_mode: GeometryInputMode,
    *,
    a: float = 0.7,
    b: float = 0.04,
    c: float = 0.2,
) -> AnalyticalReference:
    """Compute E/F/stress without production geometry, scatter, or autograd helpers."""
    systems = len(scenario.batch_ptr) - 1
    atoms = len(scenario.atomic_numbers)
    energy_coeff = [[0.0] * systems for _ in range(3)]
    force_coeff = [[[0.0] * 3 for _ in range(atoms)] for _ in range(2)]
    stress_coeff = [[[[0.0] * 3 for _ in range(3)] for _ in range(systems)] for _ in range(2)]
    unsym_stress_coeff = [[[[0.0] * 3 for _ in range(3)] for _ in range(systems)] for _ in range(2)]
    cell_volumes = []
    for cell in scenario.cells:
        determinant = (
            cell[0][0] * (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1])
            - cell[0][1] * (cell[1][0] * cell[2][2] - cell[1][2] * cell[2][0])
            + cell[0][2] * (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0])
        )
        cell_volumes.append(abs(determinant))

    for atom, system in enumerate(scenario.batch_idx):
        energy_coeff[2][system] += 1.0

    for edge, (sender, receiver) in enumerate(scenario.edge_pairs):
        system = scenario.batch_idx[sender]
        sender_position = scenario.positions[sender]
        receiver_position = scenario.positions[receiver]
        if geometry_mode == "cartesian_shifts":
            shift = scenario.cartesian_shifts[edge]
        else:
            lattice = scenario.lattice_shifts[edge]
            cell = scenario.cells[system]
            shift = tuple(sum(lattice[k] * cell[k][axis] for k in range(3)) for axis in range(3))
        vector = _add(_sub(receiver_position, sender_position), shift)
        distance = sum(component * component for component in vector) ** 0.5
        matrix_vector = _matvec(vector)
        weight = scenario.edge_weights[edge]
        energy_coeff[0][system] += (
            weight * 0.5 * sum(vector[i] * matrix_vector[i] for i in range(3))
        )
        energy_coeff[1][system] += weight * 0.25 * distance**4
        gradient_a = tuple(weight * value for value in matrix_vector)
        gradient_b = tuple(weight * distance**2 * value for value in vector)
        for atom, sign in ((sender, 1.0), (receiver, -1.0)):
            for axis in range(3):
                force_coeff[0][atom][axis] += sign * gradient_a[axis]
                force_coeff[1][atom][axis] += sign * gradient_b[axis]
        for parameter, gradient in enumerate((gradient_a, gradient_b)):
            for row in range(3):
                for column in range(3):
                    unsym_stress_coeff[parameter][system][row][column] += (
                        vector[row] * gradient[column] / cell_volumes[system]
                    )
                    symmetric = 0.5 * (
                        vector[row] * gradient[column] + gradient[row] * vector[column]
                    )
                    stress_coeff[parameter][system][row][column] += symmetric / cell_volumes[system]

    energy_coeff_tensor = torch.tensor(energy_coeff, dtype=torch.float64)
    force_coeff_tensor = torch.tensor(force_coeff, dtype=torch.float64)
    stress_coeff_tensor = torch.tensor(stress_coeff, dtype=torch.float64)
    unsym_stress_coeff_tensor = torch.tensor(unsym_stress_coeff, dtype=torch.float64)
    energy = a * energy_coeff_tensor[0] + b * energy_coeff_tensor[1] + c * energy_coeff_tensor[2]
    forces = a * force_coeff_tensor[0] + b * force_coeff_tensor[1]
    stress = a * stress_coeff_tensor[0] + b * stress_coeff_tensor[1]
    unsymmetrized_stress = a * unsym_stress_coeff_tensor[0] + b * unsym_stress_coeff_tensor[1]
    return AnalyticalReference(
        energy=energy,
        forces=forces,
        stress=stress,
        energy_coefficients=energy_coeff_tensor,
        force_coefficients=force_coeff_tensor,
        stress_coefficients=stress_coeff_tensor,
        unsymmetrized_stress=unsymmetrized_stress,
    )


def squared_loss_parameter_gradient(
    reference_value: AnalyticalReference,
    output: Literal["energy", "forces", "stress"],
    target: torch.Tensor,
) -> torch.Tensor:
    """Differentiate a requested-output squared loss by explicit contractions."""
    if output == "energy":
        values = reference_value.energy_coefficients
    elif output == "forces":
        values = torch.cat(
            (
                reference_value.force_coefficients,
                torch.zeros_like(reference_value.force_coefficients[:1]),
            ),
            dim=0,
        )
        values = values.reshape(3, -1)
    else:
        values = torch.cat(
            (
                reference_value.stress_coefficients,
                torch.zeros_like(reference_value.stress_coefficients[:1]),
            ),
            dim=0,
        )
        values = values.reshape(3, -1)
    actual = {
        "energy": reference_value.energy,
        "forces": reference_value.forces,
        "stress": reference_value.stress,
    }[output].reshape(-1)
    return 2.0 * values @ (actual - target.reshape(-1))
