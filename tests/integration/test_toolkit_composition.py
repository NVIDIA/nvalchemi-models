# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public composition, ownership, pipeline, and actual physics acceptance checks."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
from torch import nn

pytest.importorskip("nvalchemi")

from nvalchemi.data import Batch
from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper

from examples.toolkit_wrappers import (
    CombinedCalculation,
    D3Contribution,
    EwaldContribution,
    SevenNetWrapper,
    ToolkitCombinedWrapper,
    make_toolkit_pipeline_runner,
    prepare_physics_inputs,
)
from examples.toolkit_wrappers._common import _toolkit_inputs
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry, matrix_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import DirectOutput, ForcesFromEnergy, TensorSpec
from tests._support.families import AIMNET2
from tests._support.family_test_data import TWO_ATOM_PERIODIC, family_params
from tests.integration.test_toolkit_examples import (
    _TOY_MODEL_TYPES,
    _to_toolkit,
    _toy_data,
    _toy_native,
)

REQUEST = PotentialRequest(("energy", "forces", "stress"))
# Toolkit oracles adapt public neighbor inputs; graph-free families have none.
_NEIGHBOR_FAMILY_CASES = family_params(neighbor_inputs=True, mark_cuda=False)
_TRAINING_NEIGHBOR_FAMILY_CASES = family_params(
    "training", neighbor_inputs=True, autograd_derivatives=True, mark_cuda=False
)


class _ChargedNative(_TOY_MODEL_TYPES["sevennet"]):
    """Small declared model for an independent analytic charge-response check."""

    def __init__(self):
        super().__init__()
        outputs = dict(self.spec.outputs)
        outputs["charges"] = DirectOutput(
            tensor=TensorSpec(shape="[N]", native_dtype=torch.float32, quantity="charge", unit="e")
        )
        self._spec = replace(self.spec, outputs=outputs)

    def forward(self, inputs, *, halo=None):
        del halo
        squared = inputs["edge_vectors"].square().sum(-1)
        source = inputs["edge_index"][0].long()
        atom = squared.new_zeros(inputs["batch_idx"].shape[0]).index_add(0, source, squared)
        signs = torch.where(torch.arange(atom.shape[0], device=atom.device) % 2 == 0, 1, -1)
        energy = (
            atom.new_zeros(inputs["batch_ptr"].shape[0] - 1).index_add(
                0, inputs["batch_idx"].long(), atom
            )
            * self.scale
        )
        return {"energy": energy[:, None], "charges": self.scale * atom * signs}


class _DirectForceNative(_TOY_MODEL_TYPES["sevennet"]):
    """Expose a direct force output for inference-mode composition checks."""

    def __init__(self):
        super().__init__()
        outputs = dict(self.spec.outputs)
        outputs["forces"] = DirectOutput(
            tensor=TensorSpec(
                shape="[N,3]", native_dtype=torch.float32, quantity="force", unit="eV/Angstrom"
            )
        )
        self._spec = replace(self.spec, outputs=outputs)

    def forward(self, inputs, *, halo=None):
        outputs = super().forward(inputs, halo=halo)
        outputs["forces"] = inputs["edge_vectors"].new_zeros((inputs["batch_idx"].shape[0], 3))
        return outputs


class _ChargeEnergy(nn.Module):
    def forward(self, batch, geometry, outputs):
        del batch
        distance = torch.linalg.vector_norm(geometry.positions[1] - geometry.positions[0])
        return {"energy": (outputs["charges"][0] * outputs["charges"][1] / distance).reshape(1, 1)}


class _FixedPair(nn.Module):
    fixed = True

    def __init__(self):
        super().__init__()
        self.register_buffer("strength", torch.tensor(0.13))

    def forward(self, batch, geometry, outputs):
        del batch, outputs
        delta = geometry.positions[1] - geometry.positions[0]
        distance = torch.linalg.vector_norm(delta)
        derivative = 4 * self.strength * distance**3
        pair_force = derivative * delta / distance
        volume = torch.linalg.det(geometry.cell[0]).abs()
        return {
            "energy": (self.strength * distance**4).reshape(1, 1),
            "forces": torch.stack((pair_force, -pair_force)),
            "stress": (derivative * torch.outer(delta, delta) / distance / volume)[None],
        }


def _batch(native):
    data = _toy_data()
    data.positions = torch.tensor(((0.0, 0.0, 0.0), (1.2, 0.0, 0.0)))
    return _toolkit_inputs(native, data, "coo")


def _loss(outputs):
    # Explicit total-property targets; no broadcast against [B] energy labels.
    return (
        (outputs["energy"] - 0.2).square().mean()
        + (outputs["forces"] - 0.1).square().mean()
        + (outputs["stress"] - 0.01).square().mean()
    )


@pytest.mark.parametrize("compiled", (False, True), ids=("eager", "fullgraph"))
def test_charge_response_hybrid_outputs_and_mixed_parameter_gradient(compiled):
    """Discriminate missing charge response and duplicated fixed derivatives."""
    native = _ChargedNative().eval()
    fixed = _FixedPair()
    calculation = CombinedCalculation(
        native, REQUEST, terms=(_ChargeEnergy(), fixed), training=True
    ).eval()
    batch = _batch(native)
    runner = compile_calculation(calculation, batch, fullgraph=True) if compiled else calculation
    outputs = runner(batch)
    theta = native.scale.detach().clone().requires_grad_()
    distance = torch.tensor(1.2)
    strength = fixed.strength
    energy = 2 * theta * distance**2 - theta**2 * distance**3 + strength * distance**4
    radial = 4 * theta * distance - 3 * theta**2 * distance**2 + 4 * strength * distance**3
    forces = torch.stack(
        (
            torch.stack((radial, radial * 0, radial * 0)),
            torch.stack((-radial, radial * 0, radial * 0)),
        )
    )
    stress = radial.new_zeros((1, 3, 3))
    stress[0, 0, 0] = radial * distance / 512.0
    expected = {"energy": energy.reshape(1, 1), "forces": forces, "stress": stress}
    for name in REQUEST.outputs:
        torch.testing.assert_close(outputs[name], expected[name], rtol=3e-5, atol=3e-6)
    (actual_gradient,) = torch.autograd.grad(_loss(outputs), native.scale)
    (expected_gradient,) = torch.autograd.grad(_loss(expected), theta)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-5, atol=3e-6)
    assert tuple(outputs) == tuple(sorted(REQUEST.outputs))
    assert not native.training


def test_specialized_rejection_live_optimizer_identity_and_staleness():
    native = _toy_native().eval()
    specialized = prepare_execution(native, state="specialized")
    with pytest.raises(ValueError, match="require live execution"):
        SevenNetWrapper(native, execution=specialized)
    with pytest.raises(ValueError, match="require live execution"):
        CombinedCalculation(native, REQUEST, execution=specialized, training=True)
    execution = prepare_execution(native, state="live")
    calculation = CombinedCalculation(native, REQUEST, execution=execution, training=True)
    wrapper = ToolkitCombinedWrapper(calculation)
    assert list(wrapper.parameters()) == list(native.parameters())
    assert len([key for key in wrapper.state_dict() if key.endswith("scale")]) == 1
    optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.01)
    before = native.scale.detach().clone()
    _loss(wrapper(_toy_data())).backward()
    optimizer.step()
    assert not torch.equal(before, native.scale)
    native.train()
    with pytest.raises(RuntimeError, match="changed"):
        wrapper(_toy_data())


def test_pipeline_final_validation_and_graph_retention_with_eval_native_layers():
    native = _toy_native().eval()
    wrapper = SevenNetWrapper(native, active_outputs=("energy",))
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=True)])
    pipeline.model_config.active_outputs = set(REQUEST.outputs)
    runner = make_toolkit_pipeline_runner(pipeline, REQUEST, training=True)
    assert pipeline.training and not native.training
    result = runner(_toy_data())
    _loss(result).backward()
    assert native.scale.grad is not None and native.scale.grad.abs() > 0
    assert not native.training
    pipeline.model_config.active_outputs = {"energy"}
    with pytest.raises(ValueError, match="final active outputs"):
        runner(_toy_data())
    assert pipeline.model_config.active_outputs == {"energy"}
    pipeline.model_config.active_outputs = set(REQUEST.outputs)
    native.canonical_derivatives = replace(
        native.canonical_derivatives, input_adjoints=False, force_stress_parameter_gradients=False
    )
    with pytest.raises(ValueError, match="input derivatives"):
        runner(_toy_data())


@pytest.mark.parametrize("derivative", ("forces", "stress"))
@pytest.mark.parametrize("phase", ("setup", "dispatch"))
def test_direct_group_rejects_models_steps_missing_final_derivatives(derivative, phase):
    request = PotentialRequest(("energy", derivative))
    first = SevenNetWrapper(_toy_native().eval(), active_outputs=request.outputs)
    second = SevenNetWrapper(
        _toy_native().eval(),
        active_outputs=request.outputs if phase == "dispatch" else ("energy",),
    )
    pipeline = PipelineModelWrapper(
        groups=[PipelineGroup(steps=[first, second], use_autograd=False)]
    )
    if phase == "setup":
        with pytest.raises(ValueError, match="direct-group Models steps must request"):
            make_toolkit_pipeline_runner(pipeline, request)
    else:
        runner = make_toolkit_pipeline_runner(pipeline, request)
        result = runner(_toy_data())
        expected = first(_toy_data())
        for name in request.outputs:
            torch.testing.assert_close(result[name], 2 * expected[name])
        second.model_config.active_outputs = {"energy"}
        with pytest.raises(ValueError, match="direct-group Models steps must request"):
            runner(_toy_data())
    assert second.model_config.active_outputs == {"energy"}
    assert pipeline.model_config.active_outputs == request.outputs


def test_pipeline_training_preconditions_and_detached_evaluation():
    native = _toy_native().eval()
    wrapper = SevenNetWrapper(native, active_outputs=("energy",))
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=True)])
    pipeline.model_config.active_outputs = set(REQUEST.outputs)
    with torch.no_grad(), pytest.raises(ValueError, match="globally enabled"):
        make_toolkit_pipeline_runner(pipeline, REQUEST, training=True)
    pipeline.eval()
    with pytest.raises(ValueError, match="training pipeline"):
        make_toolkit_pipeline_runner(pipeline, REQUEST, training=True)
    result = make_toolkit_pipeline_runner(pipeline, REQUEST)(_toy_data())
    assert all(not value.requires_grad for value in result.values())


def test_complete_adapter_direct_group_and_changed_requests():
    calculation = CombinedCalculation(_toy_native().eval(), REQUEST, training=True)
    wrapper = ToolkitCombinedWrapper(calculation)
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=True)])
    with pytest.raises(ValueError, match="requires a direct group"):
        make_toolkit_pipeline_runner(pipeline, REQUEST, training=True)
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=False)])
    result = make_toolkit_pipeline_runner(pipeline, REQUEST, training=True)(_toy_data())
    _loss(result).backward()
    assert calculation.native.scale.grad is not None
    wrapper.model_config.active_outputs = {"energy"}
    with pytest.raises(ValueError, match="outputs changed"):
        wrapper(_toy_data())


def test_combined_calculation_inference_guard_matches_autograd_requirements():
    direct_native = _DirectForceNative().eval()
    direct = CombinedCalculation(direct_native, PotentialRequest(("energy", "forces")))
    energy_only = CombinedCalculation(_toy_native().eval(), PotentialRequest(("energy",)))
    with torch.inference_mode():
        direct_outputs = direct(_batch(direct_native))
        energy_outputs = energy_only(_batch(energy_only.native))

    assert direct_outputs["forces"].shape == (2, 3)
    assert energy_outputs["energy"].shape == (1, 1)

    derived = CombinedCalculation(_toy_native().eval(), PotentialRequest(("energy", "forces")))
    with (
        torch.inference_mode(),
        pytest.raises(RuntimeError, match="Energy-derived outputs and training require autograd"),
    ):
        derived({})

    training = CombinedCalculation(
        _toy_native().eval(), PotentialRequest(("energy",)), training=True
    )
    with (
        torch.inference_mode(),
        pytest.raises(RuntimeError, match="Energy-derived outputs and training require autograd"),
    ):
        training({})


def test_complete_calculation_admits_alternate_sources_and_contributions():
    class Alternate(_TOY_MODEL_TYPES["sevennet"]):
        def __init__(self):
            super().__init__()
            outputs = dict(self.spec.outputs)
            outputs["learned_energy"] = outputs["energy"]
            outputs["extra_force"] = DirectOutput(
                tensor=TensorSpec(
                    shape="[N,3]", native_dtype=torch.float32, quantity="force", unit="eV/Angstrom"
                )
            )
            outputs["forces"] = ForcesFromEnergy(
                source="learned_energy", contribution="extra_force"
            )
            self._spec = replace(self.spec, outputs=outputs)

        def forward(self, inputs, *, halo=None):
            energy = super().forward(inputs, halo=halo)["energy"]
            return {
                "energy": energy + 1.0,
                "learned_energy": energy,
                "extra_force": energy.new_full((inputs["batch_idx"].shape[0], 3), 0.2),
            }

    native = Alternate().eval()
    request = PotentialRequest(("energy", "forces"))
    with pytest.raises(ValueError, match="ToolkitCombinedWrapper"):
        SevenNetWrapper(native)
    calculation = CombinedCalculation(native, request, training=True)
    batch = _batch(native)
    result = calculation(batch)
    inputs, geometry = coo_geometry(batch, forces=True)
    expected = resolve_outputs(
        native(inputs), geometry, request, spec=native.spec, create_graph=True
    )
    for name in request.outputs:
        torch.testing.assert_close(result[name], expected[name])
    _loss({**result, "stress": result["energy"].new_zeros((1, 3, 3))}).backward()
    assert native.scale.grad is not None


def test_final_derivative_validation_runs_when_children_are_energy_only():
    native = _toy_native().eval()
    native.canonical_derivatives = replace(
        native.canonical_derivatives, input_adjoints=False, force_stress_parameter_gradients=False
    )
    wrapper = SevenNetWrapper(native, active_outputs=("energy",))
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=True)])
    pipeline.model_config.active_outputs = set(REQUEST.outputs)
    with pytest.raises(ValueError, match="input derivatives"):
        make_toolkit_pipeline_runner(pipeline, REQUEST)
    assert wrapper.model_config.active_outputs == {"energy"}


def test_actual_ewald_cpu_fullgraph_retains_charge_cell_and_parameter_response(
    tmp_path, monkeypatch
):
    """Check actual Ops with float32 native charges and float64 physics kernels."""
    wp = pytest.importorskip("warp")
    pytest.importorskip("nvalchemiops")
    from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
        generate_ewald_miller_indices,
    )

    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "warp"))
    native = _ChargedNative().eval()
    batch = prepare_physics_inputs(_batch(native))
    # Retain additional images beyond Ewald's cutoff in the shared source.
    batch["physics_neighbor_matrix"] = torch.tensor([[1, 1], [0, 0]], dtype=torch.int32)
    batch["physics_neighbor_matrix_shifts"] = torch.tensor(
        [[[0, 0, 0], [-1, 0, 0]], [[0, 0, 0], [1, 0, 0]]], dtype=torch.int32
    )
    miller = generate_ewald_miller_indices(batch["cell"], 1.0, miller_bounds=(1, 1, 1))
    term = EwaldContribution(torch.tensor([0.4]), miller, cutoff=3.0, max_atoms_per_system=2)
    calculation = CombinedCalculation(native, REQUEST, terms=(term,), training=True)
    eager = calculation(batch)
    (expected,) = torch.autograd.grad(_loss(eager), native.scale)
    assert torch.isfinite(expected) and expected.abs() > 0
    assert eager["forces"].dtype == eager["stress"].dtype == torch.float32

    # Independent finite differences include q(R), and strain changes both R
    # and the live cell used to regenerate Cartesian reciprocal vectors.
    energy_only = CombinedCalculation(native, PotentialRequest(("energy",)), terms=(term,))
    step = 1e-3
    displaced = []
    strained = []
    for sign in (-1, 1):
        shifted = dict(batch)
        shifted["positions"] = batch["positions"].clone()
        shifted["positions"][1, 0] += sign * step
        displaced.append(energy_only(shifted)["energy"].item())
        deformed = dict(batch)
        transform = torch.diag(torch.tensor([1 + sign * step, 1.0, 1.0]))
        deformed["positions"] = batch["positions"] @ transform
        deformed["cell"] = batch["cell"] @ transform
        strained.append(energy_only(deformed)["energy"].item())
    torch.testing.assert_close(
        eager["forces"][1, 0],
        torch.tensor(-(displaced[1] - displaced[0]) / (2 * step)),
        rtol=3e-3,
        atol=3e-3,
    )
    torch.testing.assert_close(
        eager["stress"][0, 0, 0],
        torch.tensor((strained[1] - strained[0]) / (2 * step)) / torch.linalg.det(batch["cell"][0]),
        rtol=3e-3,
        atol=3e-4,
    )
    compiled = compile_calculation(calculation, batch, fullgraph=True)
    actual = compiled(batch)
    (gradient,) = torch.autograd.grad(_loss(actual), native.scale)
    for name in REQUEST.outputs:
        torch.testing.assert_close(actual[name], eager[name], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gradient, expected, rtol=1e-4, atol=1e-5)


def test_actual_ewald_and_d3_shared_cutoffs_match_separate_topologies(tmp_path, monkeypatch):
    """A longer D3 source must not add pairs to the Ewald real-space sum."""
    wp = pytest.importorskip("warp")
    pytest.importorskip("nvalchemiops")
    from nvalchemi.models.dftd3 import DFTD3ModelWrapper
    from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
        generate_ewald_miller_indices,
    )

    param_file = os.environ.get("NVALCHEMI_TOOLKIT_D3_PARAMETERS")
    if not param_file:
        pytest.skip("set NVALCHEMI_TOOLKIT_D3_PARAMETERS to actual Toolkit D3 parameters")
    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "warp"))
    native = _ChargedNative().eval()
    batch = prepare_physics_inputs(_batch(native))
    batch["cell"] = torch.diag(torch.tensor([5.2, 12.0, 12.0]))[None]
    batch["physics_neighbor_matrix"] = torch.tensor([[1, 1, 1, 2], [0, 0, 0, 2]], dtype=torch.int32)
    batch["physics_neighbor_matrix_shifts"] = torch.tensor(
        [
            [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [9, 7, 0]],
            [[1, 0, 0], [0, 0, 0], [-1, 0, 0], [-9, -7, 0]],
        ],
        dtype=torch.int32,
    )
    separate = dict(batch)
    separate["physics_neighbor_matrix"] = torch.tensor(
        [[2, 1, 2, 2], [2, 0, 2, 2]], dtype=torch.int32
    )
    separate["physics_neighbor_matrix_shifts"] = torch.zeros((2, 4, 3), dtype=torch.int32)
    d3_separate = dict(batch)
    d3_separate["physics_neighbor_matrix"] = torch.tensor(
        [[1, 1, 2, 2], [0, 0, 2, 2]], dtype=torch.int32
    )
    d3_separate["physics_neighbor_matrix_shifts"] = batch["physics_neighbor_matrix_shifts"].clone()
    d3_separate["physics_neighbor_matrix_shifts"][:, 2:] = 0
    miller = generate_ewald_miller_indices(batch["cell"], 1.0, miller_bounds=(1, 1, 1))
    ewald = EwaldContribution(torch.tensor([0.4]), miller, cutoff=3.0, max_atoms_per_system=2)
    d3 = D3Contribution(
        DFTD3ModelWrapper(
            a1=0.4, a2=4.5, s8=1.0, k1=0.5, cutoff=5.0, auto_download=False, param_file=param_file
        )
    )
    inputs, geometry = coo_geometry(batch, forces=True, stress=True)
    raw = native(inputs)
    shared_energy = ewald(batch, geometry, raw)["energy"]
    separate_energy = ewald(separate, geometry, raw)["energy"]
    torch.testing.assert_close(shared_energy, separate_energy)
    variables = (raw["charges"], geometry.positions, geometry.cell)
    shared_gradients = torch.autograd.grad(shared_energy.sum(), variables, retain_graph=True)
    separate_gradients = torch.autograd.grad(separate_energy.sum(), variables, retain_graph=True)
    for shared, reference in zip(shared_gradients, separate_gradients, strict=True):
        torch.testing.assert_close(shared, reference)
    reference = resolve_outputs(
        {**raw, "energy": raw["energy"] + separate_energy.to(raw["energy"])},
        geometry,
        REQUEST,
        spec=native.spec,
        create_graph=True,
    )
    fixed = d3(d3_separate, geometry, raw)
    shared_fixed = d3(batch, geometry, raw)
    for name in REQUEST.outputs:
        torch.testing.assert_close(shared_fixed[name], fixed[name])
    reference = {
        name: reference[name] + fixed[name].to(reference[name]) for name in REQUEST.outputs
    }
    actual = CombinedCalculation(native, REQUEST, terms=(ewald, d3), training=True)(batch)
    for name in REQUEST.outputs:
        torch.testing.assert_close(actual[name], reference[name], rtol=1e-5, atol=1e-5)
    (expected,) = torch.autograd.grad(_loss(reference), native.scale)
    (observed,) = torch.autograd.grad(_loss(actual), native.scale)
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-5)


def _physics_toolkit_batch(case, tensors, physics_inputs):
    toolkit_batch = Batch.from_data_list([_to_toolkit(case, tensors)])
    matrix = physics_inputs["physics_neighbor_matrix"]
    fields = {
        "neighbor_matrix": matrix,
        "num_neighbors": (matrix < tensors["positions"].shape[0]).sum(1).int(),
        "neighbor_matrix_shifts": physics_inputs["physics_neighbor_matrix_shifts"],
    }
    for name, value in fields.items():
        toolkit_batch.add_key(name, [value], level="node", overwrite=True)
    return toolkit_batch


@pytest.mark.parametrize("case", _NEIGHBOR_FAMILY_CASES, ids=lambda case: case.name)
def test_physics_oracle_batch_preserves_atom_field_levels(case):
    tensors = case.encode(TWO_ATOM_PERIODIC, torch.device("cpu"), "lattice_shifts")
    physics_inputs = prepare_physics_inputs(tensors)
    batch = _physics_toolkit_batch(case, tensors, physics_inputs)
    restored = batch.clone().get_data(0)
    for name, expected in {
        "neighbor_matrix": physics_inputs["physics_neighbor_matrix"],
        "num_neighbors": torch.tensor([1, 1], dtype=torch.int32),
        "neighbor_matrix_shifts": physics_inputs["physics_neighbor_matrix_shifts"],
    }.items():
        torch.testing.assert_close(getattr(batch, name), expected)
        torch.testing.assert_close(getattr(restored, name), expected)
    assert batch.num_graphs == 1
    assert batch.num_nodes == 2


@pytest.mark.cuda
@pytest.mark.parametrize("case", _TRAINING_NEIGHBOR_FAMILY_CASES, ids=lambda case: case.name)
def test_actual_d3_all_families_compiled_training(case):
    """Qualify actual Toolkit/Ops D3 on COO and matrix native adaptations."""
    from nvalchemi.models.dftd3 import DFTD3ModelWrapper

    param_file = os.environ.get("NVALCHEMI_TOOLKIT_D3_PARAMETERS")
    if not param_file:
        pytest.fail("set NVALCHEMI_TOOLKIT_D3_PARAMETERS to actual Toolkit D3 parameters")
    torch.manual_seed(31)
    device = torch.device("cuda")
    native = case.make_model(device, validate_inputs=False).eval()
    tensors = case.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    d3 = DFTD3ModelWrapper(
        a1=0.4, a2=4.5, s8=1.0, cutoff=3.0, auto_download=False, param_file=param_file
    ).to(device)
    calculation = CombinedCalculation(native, REQUEST, terms=(D3Contribution(d3),), training=True)
    batch = prepare_physics_inputs(tensors)
    eager = calculation(batch)
    toolkit_batch = _physics_toolkit_batch(case, tensors, batch)
    d3.model_config.active_outputs = {"energy", "forces", "stress"}
    physics = d3(toolkit_batch)
    native_result = CombinedCalculation(native, REQUEST, training=True)(tensors)
    ordinary = {
        name: native_result[name] + physics[name].to(native_result[name])
        for name in REQUEST.outputs
    }
    for name in REQUEST.outputs:
        torch.testing.assert_close(eager[name], ordinary[name], rtol=5e-4, atol=5e-5)
    parameters = tuple(p for p in native.parameters() if p.requires_grad)
    ordinary_gradients = torch.autograd.grad(_loss(ordinary), parameters, allow_unused=True)
    eager_gradients = torch.autograd.grad(_loss(eager), parameters, allow_unused=True)
    for actual, expected in zip(eager_gradients, ordinary_gradients, strict=True):
        assert (actual is None) == (expected is None)
        if actual is not None:
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
    compiled = compile_calculation(calculation, batch, fullgraph=True)
    compiled_outputs = compiled(batch)
    compiled_gradients = torch.autograd.grad(_loss(compiled_outputs), parameters, allow_unused=True)
    for name in REQUEST.outputs:
        torch.testing.assert_close(compiled_outputs[name], eager[name], rtol=5e-4, atol=5e-5)
    for actual, expected in zip(compiled_gradients, eager_gradients, strict=True):
        assert (actual is None) == (expected is None)
        if actual is not None:
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


@pytest.mark.cuda
def test_actual_aimnet_coulomb_d3_charge_response_and_fullgraph_training():
    """Keep actual AIM short-range subtraction and full Ewald geometry/charge paths."""
    from nvalchemi.models.dftd3 import DFTD3ModelWrapper
    from nvalchemi.models.ewald import EwaldModelWrapper
    from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
        generate_ewald_miller_indices,
    )
    from nvalchemiops.torch.interactions.electrostatics.parameters import estimate_ewald_parameters

    torch.manual_seed(32)
    native = AIMNET2.make_model(torch.device("cuda"), validate_inputs=False).eval()
    tensors = AIMNET2.encode(TWO_ATOM_PERIODIC, torch.device("cuda"), "lattice_shifts")
    params = estimate_ewald_parameters(tensors["positions"], tensors["cell"], accuracy=1e-5)
    miller = generate_ewald_miller_indices(tensors["cell"], params.reciprocal_space_cutoff)
    term = EwaldContribution(params.alpha, miller, cutoff=3.0, max_atoms_per_system=2)
    param_file = os.environ.get("NVALCHEMI_TOOLKIT_D3_PARAMETERS")
    if not param_file:
        pytest.fail("set NVALCHEMI_TOOLKIT_D3_PARAMETERS to actual Toolkit D3 parameters")
    d3 = DFTD3ModelWrapper(
        a1=0.4, a2=4.5, s8=1.0, cutoff=3.0, auto_download=False, param_file=param_file
    ).to("cuda")
    calculation = CombinedCalculation(
        native, REQUEST, terms=(term, D3Contribution(d3)), training=True
    )
    batch = prepare_physics_inputs(tensors)
    actual = calculation(batch)
    inputs, geometry = matrix_geometry(tensors, forces=True, stress=True)
    raw = native(inputs)
    toolkit_batch = _physics_toolkit_batch(AIMNET2, tensors, batch)
    toolkit_batch.positions = geometry.positions
    toolkit_batch.cell = geometry.cell
    object.__setattr__(toolkit_batch, "charges", raw["charges"])
    ewald = EwaldModelWrapper(cutoff=3.0, accuracy=1e-5, hybrid_forces=False).to("cuda")
    ewald.model_config.active_outputs = {"energy"}
    coulomb = ewald(toolkit_batch)["energy"]
    oracle = resolve_outputs(
        {**raw, "energy": raw["energy"] + coulomb},
        geometry,
        REQUEST,
        spec=native.spec,
        create_graph=True,
    )
    d3.model_config.active_outputs = {"energy", "forces", "stress"}
    fixed = d3(toolkit_batch)
    oracle = {name: oracle[name] + fixed[name].to(oracle[name]) for name in REQUEST.outputs}
    for name in REQUEST.outputs:
        torch.testing.assert_close(actual[name], oracle[name], rtol=5e-4, atol=5e-5)
    parameters = tuple(p for p in native.parameters() if p.requires_grad)
    expected_gradients = torch.autograd.grad(_loss(oracle), parameters, allow_unused=True)
    eager_gradients = torch.autograd.grad(_loss(actual), parameters, allow_unused=True)
    compiled = compile_calculation(calculation, batch, fullgraph=True)
    result = compiled(batch)
    gradients = torch.autograd.grad(_loss(result), parameters, allow_unused=True)
    assert any(g is not None and g.abs().max() > 0 for g in gradients)
    for actual_set in (eager_gradients, gradients):
        for observed, expected in zip(actual_set, expected_gradients, strict=True):
            assert (observed is None) == (expected is None)
            if observed is not None:
                torch.testing.assert_close(observed, expected, rtol=2e-3, atol=2e-4)


def test_pipeline_energy_training_intent_is_independent_of_create_graph_and_mode():
    native = _toy_native().eval()
    native.canonical_derivatives = replace(
        native.canonical_derivatives,
        parameter_gradients=False,
        force_stress_parameter_gradients=False,
    )
    wrapper = SevenNetWrapper(native, active_outputs=("energy",))
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper], use_autograd=True)])
    request = PotentialRequest(("energy",))
    with pytest.raises(ValueError, match="parameter gradients"):
        make_toolkit_pipeline_runner(pipeline, request, training=True)
    assert not native.training and native.scale.requires_grad


def test_pipeline_rejects_split_charge_response_and_final_stress_without_valid_cells():
    producer = SevenNetWrapper(_ChargedNative().eval(), active_outputs=("energy", "charges"))
    consumer = SevenNetWrapper(_toy_native().eval(), active_outputs=("energy",))
    consumer.model_config.required_inputs = frozenset({"charges"})
    pipeline = PipelineModelWrapper(
        groups=[
            PipelineGroup(steps=[producer], use_autograd=True),
            PipelineGroup(steps=[consumer], use_autograd=True),
        ]
    )
    pipeline.model_config.active_outputs = set(REQUEST.outputs)
    with pytest.raises(ValueError, match="share an autograd group"):
        make_toolkit_pipeline_runner(pipeline, REQUEST)
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[producer], use_autograd=True)])
    pipeline.model_config.active_outputs = set(REQUEST.outputs)
    run = make_toolkit_pipeline_runner(pipeline, REQUEST)
    data = _toy_data()
    data.cell = torch.zeros_like(data.cell)
    data.pbc = torch.zeros_like(data.pbc)
    with pytest.raises(ValueError, match="positive-volume"):
        run(data)


def test_complete_adapter_rejects_additional_energy_steps_and_preserves_final_pbc_mask():
    native = _toy_native().eval()
    calculation = CombinedCalculation(native, REQUEST)
    wrapper = ToolkitCombinedWrapper(calculation)
    extra = SevenNetWrapper(_toy_native().eval(), active_outputs=("energy",))
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper, extra])])
    with pytest.raises(ValueError, match="all energy terms inside"):
        make_toolkit_pipeline_runner(pipeline, REQUEST)
    pipeline = PipelineModelWrapper(groups=[PipelineGroup(steps=[wrapper])]).eval()
    data = _toy_data()
    data.pbc = torch.zeros_like(data.pbc)
    result = make_toolkit_pipeline_runner(pipeline, REQUEST)(data)
    torch.testing.assert_close(result["stress"], torch.zeros_like(result["stress"]))
    assert all(not value.requires_grad for value in result.values())


def test_physics_coo_and_matrix_adaptations_preserve_counted_prefixes_and_shifts():
    native = _toy_native().eval()
    batch = _batch(native)
    batch["edge_shifts"] = torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32)
    coo = prepare_physics_inputs(batch)
    torch.testing.assert_close(
        coo["physics_neighbor_matrix"], torch.tensor([[1], [0]], dtype=torch.int32)
    )
    torch.testing.assert_close(coo["physics_neighbor_matrix_shifts"], batch["edge_shifts"][:, None])
    matrix = {
        "atomic_numbers": batch["atomic_numbers"],
        "neighbor_matrix": torch.tensor([[1, -1], [0, 999]], dtype=torch.int32),
        "num_neighbors": torch.ones(2, dtype=torch.int32),
    }
    padded = prepare_physics_inputs(matrix)
    torch.testing.assert_close(
        padded["physics_neighbor_matrix"], torch.tensor([[1, 2], [0, 2]], dtype=torch.int32)
    )
    assert padded["physics_neighbor_matrix_shifts"].shape == (2, 2, 3)


def test_fixed_contributions_cast_explicitly_and_energy_broadcasts_are_rejected():
    class DoubleFixed(_FixedPair):
        def forward(self, batch, geometry, outputs):
            return {
                name: value.double()
                for name, value in super().forward(batch, geometry, outputs).items()
            }

    native = _ChargedNative().eval()
    calculation = CombinedCalculation(native, REQUEST, terms=(DoubleFixed(),), training=True)
    result = calculation(_batch(native))
    assert result["forces"].dtype == result["stress"].dtype == torch.float32
    _loss(result).backward()
    assert native.scale.grad is not None and native.scale.grad.abs() > 0

    class WrongShape(nn.Module):
        def forward(self, batch, geometry, outputs):
            return {"energy": outputs["energy"].reshape(-1)}

    calculation = CombinedCalculation(native, REQUEST, terms=(WrongShape(),))
    with pytest.raises(ValueError, match=r"shape \[B,1\]"):
        calculation(_batch(native))


@pytest.mark.parametrize(("family", "layout"), (("sevennet", "coo"), ("aimnet2", "matrix")))
def test_complete_toolkit_adapter_keeps_physics_neighbors_outside_native_cutoff(family, layout):
    native = _toy_native(family, layout).eval()
    fixed = _FixedPair()
    fixed.cutoff = 5.0
    calculation = CombinedCalculation(native, REQUEST, terms=(fixed,))
    data = _toy_data(family=family, layout=layout)
    data.positions = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    result = ToolkitCombinedWrapper(calculation)(data)
    offset = 0.25 if family == "sevennet" else 0.0
    torch.testing.assert_close(result["energy"], torch.tensor([[offset + 0.13 * 4**4]]))
    torch.testing.assert_close(result["forces"][0, 0], torch.tensor(4 * 0.13 * 4**3))
    # Eager cutoff adaptation did not mutate the caller's full source.
    assert (
        data.neighbor_list.shape[0] == 2
        if layout == "coo"
        else torch.equal(data.num_neighbors, torch.ones(2, dtype=torch.int32))
    )
