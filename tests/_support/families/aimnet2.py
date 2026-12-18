# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIMNet2 test adapter using the three-interaction lifecycle profile."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import pytest
import torch

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models.aimnet2 import AIMNet2Config, AIMNet2Model
from nvalchemi_models.models.aimnet2._cute import _dispatch
from nvalchemi_models.models.aimnet2._cute._dispatch import InferenceRoute
from nvalchemi_models.potentials import PotentialRequest

from ..family import (
    FamilyCapabilities,
    FamilyCase,
    GeometryInputMode,
    LogicalScenario,
    encode_matrix_batch,
)


def _config() -> AIMNet2Config:
    """Return the tiny three-interaction AIMNet2 lifecycle configuration."""
    return AIMNet2Config(
        variant="aimnet2-nse",
        atomic_numbers=(1, 8),
        element_table_size=16,
        cutoff=3.0,
        short_range_coulomb_cutoff=2.5,
        radial_start=0.5,
        num_radial_basis=2,
        feature_channels=2,
        num_vector_combinations=1,
        interaction_mlp_hidden_channels=((4,), (4,), (4,)),
        aim_channels=3,
        readout_mlp_hidden_channels=(2,),
    )


def _make_model(device: torch.device, validate_inputs: bool) -> AIMNet2Model:
    """Construct AIMNet2 on the requested device with the supplied validation policy."""
    return AIMNet2Model(_config(), device=device, validate_inputs=validate_inputs)


def make_optimized_aimnet2(
    device: torch.device,
    *,
    variant: Literal["aimnet2", "aimnet2-nse"] = "aimnet2-nse",
    atomic_numbers: tuple[int, ...] = (1, 6, 8),
    validate_inputs: bool = False,
) -> AIMNet2Model:
    """Construct an eval model sized like the released AIMNet2 checkpoints."""
    config = AIMNet2Config(variant=variant, atomic_numbers=atomic_numbers)
    return AIMNet2Model(config, device=device, validate_inputs=validate_inputs).eval()


def require_optimized_aimnet2(
    device: torch.device,
    *,
    variant: Literal["aimnet2", "aimnet2-nse"],
    device_name: str | None = None,
) -> InferenceRoute:
    """Skip only unsupported CUDA hardware and require the route on supported hardware."""
    properties = torch.cuda.get_device_properties(device)
    capability = (properties.major, properties.minor)
    supported = {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)}
    if capability not in supported:
        pytest.skip(f"AIMNet2 CuTe does not support CUDA capability {capability}")
    if (
        properties.name.casefold() == "nvidia h100 80gb hbm3"
        and properties.multi_processor_count != 132
    ):
        pytest.skip("AIMNet2's H100 80GB HBM3 CuTe route requires 132 SMs")

    name = properties.name if device_name is None else device_name
    route = _dispatch.select_route(
        name,
        capability,
        1 if variant == "aimnet2" else 2,
        multiprocessor_count=properties.multi_processor_count,
    )
    assert route is not None, f"missing expected {variant} CuTe route for {name} {capability}"
    return route


def canonical_aimnet2_outputs(
    model: AIMNet2Model, batch: Mapping[str, torch.Tensor], request: PotentialRequest
) -> dict[str, torch.Tensor]:
    """Evaluate canonical eager derivatives independently of predictor routing."""
    inputs, geometry = matrix_geometry(
        batch, forces=request.requires("forces"), stress=request.requires("stress")
    )
    outputs = resolve_outputs(model(inputs), geometry, request, spec=model.spec, create_graph=False)
    return {name: value.detach() for name, value in outputs.items()}


def _encode(
    scenario: LogicalScenario, device: torch.device, geometry_mode: GeometryInputMode
) -> dict[str, torch.Tensor]:
    """Encode one logical scenario as a canonical AIMNet2 matrix batch."""
    return encode_matrix_batch(scenario, device, geometry_mode)


def _evaluate_outputs(model: Any, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Evaluate AIMNet2 outputs after the shared matrix-geometry preparation."""
    inputs, _geometry = matrix_geometry(batch, validate_inputs=model.validate_inputs)
    outputs = model(inputs)
    return {
        "energy": outputs["energy"].squeeze(-1),
        "charges": outputs["charges"],
        "spin_charges": outputs["spin_charges"],
    }


def _evaluate_energy(model: Any, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return total AIMNet2 energy for the independent raw-output reference."""
    return _evaluate_outputs(model, batch)["energy"]


CASE = FamilyCase(
    name="aimnet2",
    model_factory=_make_model,
    encoder=_encode,
    energy_evaluator=_evaluate_energy,
    capabilities=FamilyCapabilities(
        layout="matrix",
        supports_cpu_construction=True,
        geometry_modes=("lattice_shifts", "cartesian_shifts"),
        conditioning=("charge", "spin"),
        extra_outputs=("charges", "spin_charges"),
    ),
    output_evaluator=_evaluate_outputs,
)
