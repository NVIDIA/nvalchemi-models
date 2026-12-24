# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi test adapter using a tiny random two-layer profile and the reference run.

Chi is graph-free: it builds its own periodic image lists from positions,
cells and periodic flags, so the adapter encodes no neighbor input. Forces are
direct outputs of the model, and the model is inference only. A call runs the
canonical torch path, on CPU like the other families.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from nvalchemi_models.models.chi import ChiConfig, ChiModel
from nvalchemi_models.models.chi._settings import ChiSettings
from nvalchemi_models.models.chi.checkpoint import ChiServing

from ..family import (
    FamilyCapabilities,
    FamilyCase,
    GeometryInputMode,
    LogicalScenario,
    encode_graph_free_batch,
)

_IDENTITY_STATS = {"tiny": {"mean": 0.0, "std": 1.0}}


def _config() -> ChiConfig:
    """Return the tiny one-dataset direct energy-force Chi configuration."""
    normalizer = {
        "transform": "linear",
        "default_dataset": "tiny",
        "dataset_stats": _IDENTITY_STATS,
    }
    heads = {
        "ef_stack": {
            "kind": "stacked_direct_energy_force",
            "slots": [
                {
                    "energy_task": "energy",
                    "forces_task": "forces",
                    "energy_normalizer": normalizer,
                    "forces_normalizer": normalizer,
                }
            ],
        }
    }
    settings = ChiSettings(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=16,
        linear_bias_min_value=-23.0,
        lattice_max_neighbors=512,
        envelope_cutoff_max=6.0,
        disp_rbf_count=8,
        max_num_elements=20,
        learnable_cutoff_init=5.0,
        num_datasets_for_embedding=1,
        regress_forces=True,
        regress_stress=False,
        direct_forces=True,
        dataset_list=["tiny"],
        max_atoms_per_pack=64,
        rms_norm_eps=1e-6,
        use_compile=False,
        head_intermediate_scale=2.0,
        head_cutoff_caps=[6.0, 12.0],
        embed_cutoff_caps=[6.0, 12.0],
        heads=heads,
    )
    return settings.construction


def _make_model(device: torch.device, validate_inputs: bool) -> ChiModel:
    """Construct Chi on the requested device with the supplied validation policy."""
    return ChiModel(
        _config(),
        serving=ChiServing(high_precision=True),
        device=device,
        validate_inputs=validate_inputs,
    )


def _encode(
    scenario: LogicalScenario, device: torch.device, geometry_mode: GeometryInputMode
) -> dict[str, torch.Tensor]:
    """Encode a logical scenario graph-free and add neutral Chi conditioning."""
    batch = encode_graph_free_batch(scenario, device, geometry_mode)
    system_count = batch["batch_ptr"].shape[0] - 1
    batch.update(
        charge=torch.zeros(system_count, dtype=torch.int32, device=device),
        spin=torch.zeros(system_count, dtype=torch.int32, device=device),
    )
    return batch


def _evaluate_outputs(model: Any, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    """Return Chi's direct energy and force outputs from one prepared mapping."""
    return model(batch)


def _evaluate_energy(model: Any, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return Chi total energy for the raw-output reference."""
    return _evaluate_outputs(model, batch)["energy"].reshape(-1)


CASE = FamilyCase(
    name="chi",
    model_factory=_make_model,
    encoder=_encode,
    energy_evaluator=_evaluate_energy,
    capabilities=FamilyCapabilities(
        layout="graph_free",
        supports_cpu_construction=True,
        geometry_modes=("positions_cell",),
        conditioning=("charge", "spin"),
        extra_outputs=("forces",),
        runner_factories=("predictor",),
        derivatives="direct",
    ),
    output_evaluator=_evaluate_outputs,
)
