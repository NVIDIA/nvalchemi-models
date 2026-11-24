# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UMA test adapter using the tiny public task and conditioning profile."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.uma import UMAConfig, UMAModel

from ..family import (
    FamilyCapabilities,
    FamilyCase,
    GeometryInputMode,
    LogicalScenario,
    encode_coo_batch,
)


def _config() -> UMAConfig:
    """Return the small two-task UMA configuration used by lifecycle tests."""
    return UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=1,
        mmax=1,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        charge_balanced_channels=(0, 1, 2),
        mole_dropout=0.0,
        composition_dropout=0.0,
        random_gamma=False,
        task_names=("task-a", "task-b"),
        conditioning_slots=("slot-a", "slot-b"),
        public_to_conditioning=(0, 1),
        readout_slots=("readout-a", "readout-b"),
        public_to_readout=(0, 1),
        energy_scale=(1.0, 1.0),
        system_energy_offset=(0.0, 0.5),
        default_charge=(0, 0),
        default_spin_multiplicity=(1, 1),
    )


def _make_model(device: torch.device, validate_inputs: bool) -> UMAModel:
    """Construct UMA on the requested device with the supplied validation policy."""
    return UMAModel(_config(), device=device, validate_inputs=validate_inputs)


def _encode(
    scenario: LogicalScenario, device: torch.device, geometry_mode: GeometryInputMode
) -> dict[str, torch.Tensor]:
    """Encode a logical scenario and add neutral UMA conditioning tensors."""
    batch = encode_coo_batch(scenario, device, geometry_mode)
    if geometry_mode == "edge_vectors":
        batch.pop("positions")
        batch.pop("edge_distances")
    system_count = batch["batch_ptr"].shape[0] - 1
    batch.update(
        charge=torch.zeros(system_count, dtype=torch.int32, device=device),
        spin=torch.zeros(system_count, dtype=torch.int32, device=device),
        task_index=torch.tensor(0, dtype=torch.int32, device=device),
    )
    return batch


def _evaluate_energy(model: Any, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return UMA total energy for the independent raw-output reference."""
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _geometry = coo_geometry(batch, mode=mode)
    return model(inputs)["energy"].reshape(-1)


def _evaluate_outputs(model: Any, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    """Return both direct UMA energy outputs from a raw-geometry reference batch."""
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _geometry = coo_geometry(batch, mode=mode)
    return model(inputs)


CASE = FamilyCase(
    name="uma",
    model_factory=_make_model,
    encoder=_encode,
    energy_evaluator=_evaluate_energy,
    capabilities=FamilyCapabilities(
        layout="coo",
        supports_cpu_construction=True,
        geometry_modes=("lattice_shifts", "cartesian_shifts", "edge_vectors"),
        conditioning=("charge", "spin", "task_index"),
        extra_outputs=("atomic_energies",),
    ),
    output_evaluator=_evaluate_outputs,
)
