# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SevenNet test adapter using the retained three-interaction profile."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel

from ..family import (
    FamilyCapabilities,
    FamilyCase,
    GeometryInputMode,
    LogicalScenario,
    encode_coo_batch,
)


def _config() -> SevenNetConfig:
    """Return the compact three-interaction SevenNet lifecycle configuration."""
    return SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4, num_interactions=3)


def _make_model(device: torch.device, validate_inputs: bool) -> SevenNetModel:
    """Construct SevenNet on the requested device with the supplied validation policy."""
    return SevenNetModel(_config(), device=device, validate_inputs=validate_inputs)


def _encode(
    scenario: LogicalScenario, device: torch.device, geometry_mode: GeometryInputMode
) -> dict[str, torch.Tensor]:
    """Encode a logical scenario in SevenNet's canonical COO input layout.

    Edge-vector batches omit optional distances so derived runner geometry
    remains connected to the live vectors. The prepared SevenNet core computes
    vector norms when distances are absent.
    """
    batch = encode_coo_batch(scenario, device, geometry_mode)
    if geometry_mode == "edge_vectors":
        batch.pop("positions")
        batch.pop("edge_distances")
    return batch


def _evaluate_energy(model: Any, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Prepare and return SevenNet total energy for a raw-reference call."""
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _ = coo_geometry(batch, mode=mode)
    return model(inputs)["energy"].reshape(-1)


def _evaluate_outputs(model: Any, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    """Prepare a raw batch and return the full direct SevenNet output mapping."""
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _ = coo_geometry(batch, mode=mode)
    return model(inputs)


CASE = FamilyCase(
    name="sevennet",
    model_factory=_make_model,
    encoder=_encode,
    energy_evaluator=_evaluate_energy,
    capabilities=FamilyCapabilities(
        layout="coo",
        supports_cpu_construction=True,
        geometry_modes=("lattice_shifts", "cartesian_shifts", "edge_vectors"),
        extra_outputs=("atomic_energies",),
    ),
    output_evaluator=_evaluate_outputs,
)
