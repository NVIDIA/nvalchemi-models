# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE test adapter using the retained tiny lifecycle profile."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace import MACEConfig, MACEModel

from ..family import (
    FamilyCapabilities,
    FamilyCase,
    GeometryInputMode,
    LogicalScenario,
    encode_coo_batch,
)


def _config() -> MACEConfig:
    """Return the tiny one-interaction MACE lifecycle configuration."""
    return MACEConfig(
        atomic_numbers=(1, 8),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )


def _make_model(device: torch.device, validate_inputs: bool) -> MACEModel:
    """Construct MACE on the requested device with the supplied validation policy."""
    return MACEModel(_config(), device=device, validate_inputs=validate_inputs)


def _encode(
    scenario: LogicalScenario, device: torch.device, geometry_mode: GeometryInputMode
) -> dict[str, torch.Tensor]:
    """Encode one raw geometry batch with canonical ``[2,E]`` COO indices.

    Independent-edge inputs omit coordinates and optional cached distances so
    shared derivative runners create their own geometry targets.
    """
    batch = encode_coo_batch(scenario, device, geometry_mode)
    if geometry_mode == "edge_vectors":
        batch.pop("positions")
        batch.pop("edge_distances")
    return batch


def _evaluate_energy(model: Any, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Prepare raw COO geometry and return the direct MACE total energy."""
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _geometry = coo_geometry(batch, mode=mode)
    return model(inputs)["energy"].reshape(-1)


def _evaluate_outputs(model: Any, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    """Prepare raw COO geometry and return both direct MACE energy outputs."""
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _geometry = coo_geometry(batch, mode=mode)
    return model(inputs)


CASE = FamilyCase(
    name="mace",
    model_factory=_make_model,
    encoder=_encode,
    energy_evaluator=_evaluate_energy,
    capabilities=FamilyCapabilities(
        layout="coo",
        supports_cpu_construction=False,
        geometry_modes=("lattice_shifts", "cartesian_shifts", "edge_vectors"),
        extra_outputs=("atomic_energies",),
    ),
    output_evaluator=_evaluate_outputs,
)
