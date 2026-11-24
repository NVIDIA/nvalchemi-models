# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit output resolution and supplied-distance graph diagnostics."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import derive, resolve_outputs
from nvalchemi_models.geometry import GeometryContext, coo_geometry, matrix_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import DirectOutput, ForcesFromEnergy, StressFromEnergy, TensorSpec
from tests._support.model_api import batch, spec, tensor


def test_direct_only_outputs_need_no_energy_cell_or_derivative_target() -> None:
    geometry = GeometryContext._reporting(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 1, 2], dtype=torch.int32),
        pbc=torch.tensor([[False, False, False], [True, False, False]]),
    )
    specification = spec(
        {
            "forces": DirectOutput(tensor=tensor("[N,3]", "forces", "eV/Angstrom")),
            "stress": DirectOutput(tensor=tensor("[B,3,3]", "stress", "eV/Angstrom^3")),
        }
    )
    force, stress = (
        torch.full((2, 3), 17.0, requires_grad=True),
        torch.full((2, 3, 3), 9.0, requires_grad=True),
    )
    result = resolve_outputs(
        {"forces": force, "stress": stress},
        geometry,
        PotentialRequest(("stress", "forces")),
        spec=specification,
        create_graph=False,
    )
    assert tuple(result) == ("forces", "stress")
    assert result["forces"] is force
    assert torch.count_nonzero(result["stress"][0]) == 0
    torch.testing.assert_close(result["stress"][1], stress[1])
    result["stress"].sum().backward()
    assert stress.grad[0].count_nonzero() == 0
    assert stress.grad[1].sum() == 9


def test_direct_forces_do_not_fall_back_to_present_energy_while_stress_is_derived() -> None:
    _, geometry = coo_geometry(batch(), stress=True)
    specification = spec(
        {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": DirectOutput(tensor=tensor("[N,3]", "forces", "eV/Angstrom")),
            "stress": StressFromEnergy(),
        }
    )
    forces = torch.full((2, 3), 19.0)
    energy = geometry.positions.square().sum().reshape(1, 1)
    result = resolve_outputs(
        {"energy": energy, "forces": forces},
        geometry,
        PotentialRequest(("forces", "stress")),
        spec=specification,
        create_graph=True,
    )
    assert result["forces"] is forces
    assert result["stress"].abs().sum() > 0
    with pytest.raises(KeyError, match="forces"):
        resolve_outputs(
            {"energy": energy},
            geometry,
            PotentialRequest(("forces",)),
            spec=specification,
            create_graph=False,
        )


def test_contributed_derivatives_add_final_unit_contributions_once_then_mask() -> None:
    data = batch(trailing=True)
    data["pbc"] = torch.tensor([[True, False, False], [False, False, False]])
    _, geometry = coo_geometry(data, forces=True, stress=True)
    specification = spec(
        {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(contribution="force_delta"),
            "stress": StressFromEnergy(contribution="stress_delta"),
            "force_delta": DirectOutput(tensor=tensor("[N,3]", "forces", "eV/Angstrom")),
            "stress_delta": DirectOutput(tensor=tensor("[B,3,3]", "stress", "eV/Angstrom^3")),
        }
    )
    energy = torch.stack((geometry.positions.square().sum(), geometry.cell[1].sum() * 0)).reshape(
        2, 1
    )
    expected = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    force_delta, stress_delta = torch.full((2, 3), 0.4), torch.full((2, 3, 3), 0.7)
    result = resolve_outputs(
        {"energy": energy, "force_delta": force_delta, "stress_delta": stress_delta},
        geometry,
        PotentialRequest(("forces", "stress")),
        spec=specification,
        create_graph=True,
    )
    torch.testing.assert_close(result["forces"], expected["forces"] + force_delta)
    torch.testing.assert_close(result["stress"][0], expected["stress"][0] + stress_delta[0])
    assert result["stress"][1].count_nonzero() == 0


def test_distinct_energy_sources_retain_shared_graph_through_final_derivative_group() -> None:
    _, geometry = coo_geometry(batch(), forces=True, stress=True)
    common = geometry.positions.square().sum() + geometry.cell.square().sum()
    force_energy, stress_energy = common.reshape(1, 1), (2 * common).reshape(1, 1)
    specification = spec(
        {
            "first": DirectOutput(tensor=tensor("[B,1]")),
            "second": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(source="first"),
            "stress": StressFromEnergy(source="second"),
        }
    )
    expected_force = -2 * geometry.positions
    result = resolve_outputs(
        {"first": force_energy, "second": stress_energy},
        geometry,
        PotentialRequest(("forces", "stress")),
        spec=specification,
        create_graph=False,
    )
    torch.testing.assert_close(result["forces"], expected_force)
    assert result["stress"].abs().sum() > 0
    with pytest.raises(RuntimeError, match="second time"):
        torch.autograd.grad(common, (geometry._position_target,))


def test_explicit_retention_allows_later_queries_without_touching_grad_fields() -> None:
    _, geometry = coo_geometry(batch(), forces=True)
    energy = geometry.positions.square().sum().reshape(1, 1)
    first = derive(
        energy, geometry, forces=True, stress=False, create_graph=False, retain_graph=True
    )
    second = derive(energy, geometry, forces=True, stress=False, create_graph=False)
    torch.testing.assert_close(first["forces"], second["forces"])
    assert geometry._position_target.grad is None


@pytest.mark.parametrize(
    "kind", ["correct", "sibling", "detached", "leaf", "zero_gradient", "force_only"]
)
@pytest.mark.parametrize("selected", [("forces",), ("stress",), ("forces", "stress")])
def test_supplied_distance_values_and_each_requested_target_are_checked(kind, selected) -> None:
    data = batch()
    data["positions"].requires_grad_()
    inputs, geometry = coo_geometry(data, forces=True, stress=True)
    distance = inputs["edge_vectors"].norm(dim=-1)
    if kind == "correct":
        supplied = distance
    elif kind == "sibling":
        r = geometry.positions
        d = r[1] - r[0] + geometry.cell[0, 0]
        supplied = torch.stack((d.norm(), (-d).norm()))
    elif kind == "detached":
        supplied = distance.detach()
    elif kind == "leaf":
        supplied = distance.detach().requires_grad_()
    elif kind == "zero_gradient":
        supplied = distance.detach() + distance * 0
    else:
        d = data["positions"][1] - data["positions"][0] + data["cell"][0, 0]
        supplied = torch.stack((d.norm(), (-d).norm()))
    inputs["edge_distances"] = supplied
    energy = supplied.square().sum().reshape(1, 1)
    valid = kind in {"correct", "sibling"} or (kind == "force_only" and selected == ("forces",))
    if valid:
        result = resolve_outputs(
            {"energy": energy},
            geometry,
            PotentialRequest(selected),
            spec=spec(),
            create_graph=True,
            inputs=inputs,
            validate_inputs=True,
        )
        assert all(torch.isfinite(value).all() for value in result.values())
        assert data["positions"].grad is None
    else:
        with pytest.raises(ValueError, match="supplied-distance graph"):
            resolve_outputs(
                {"energy": energy},
                geometry,
                PotentialRequest(selected),
                spec=spec(),
                create_graph=True,
                inputs=inputs,
                validate_inputs=True,
            )


def test_matrix_distance_diagnostics_ignore_padding_and_accept_empty_edges() -> None:
    data = batch()
    data.pop("edge_index")
    data.pop("edge_shifts")
    data["neighbor_matrix"] = torch.tensor([[1, 999], [0, -999]], dtype=torch.int32)
    data["num_neighbors"] = torch.tensor([1, 1], dtype=torch.int32)
    inputs, geometry = matrix_geometry(data, forces=True, stress=True)
    valid = torch.tensor([[True, False], [True, False]])
    inputs["matrix_distances"] = torch.where(
        valid, inputs["matrix_vectors"].norm(dim=-1), float("nan")
    )
    energy = torch.where(valid, inputs["matrix_distances"], 0).square().sum().reshape(1, 1)
    result = resolve_outputs(
        {"energy": energy},
        geometry,
        PotentialRequest(("forces", "stress")),
        spec=spec(),
        create_graph=False,
        inputs=inputs,
        validate_inputs=True,
    )
    assert all(torch.isfinite(value).all() for value in result.values())
    data = batch()
    data["edge_index"] = torch.empty(2, 0, dtype=torch.int32)
    data["edge_shifts"] = torch.empty(0, 3, dtype=torch.int32)
    inputs, geometry = coo_geometry(data, forces=True)
    inputs["edge_distances"] = torch.empty(0)
    result = resolve_outputs(
        {"energy": torch.ones(1, 1)},
        geometry,
        PotentialRequest(("forces",)),
        spec=spec(),
        create_graph=True,
        inputs=inputs,
        validate_inputs=True,
    )
    assert result["forces"].count_nonzero() == 0


def test_independent_distance_connectivity_and_caller_vector_graph() -> None:
    data = batch()
    data.pop("positions")
    data.pop("edge_shifts")
    root = torch.tensor(
        [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], dtype=torch.float64, requires_grad=True
    )
    original = root * 2
    data["edge_vectors"] = original
    inputs, geometry = coo_geometry(data, mode="independent_edges", forces=True, stress=True)
    assert geometry._edge_target is original
    inputs["edge_distances"] = original.norm(dim=-1).float()
    energy = inputs["edge_distances"].square().sum().reshape(1, 1)
    result = resolve_outputs(
        {"energy": energy},
        geometry,
        PotentialRequest(("forces", "stress")),
        spec=spec(),
        create_graph=True,
        inputs=inputs,
        validate_inputs=True,
    )
    (gradient,) = torch.autograd.grad(sum(x.square().sum() for x in result.values()), (root,))
    assert gradient.dtype == torch.float64 and gradient.abs().sum() > 0


@pytest.mark.parametrize("case", ["unknown", "missing", "broadcast", "no_inputs", "wrong_distance"])
def test_resolution_errors_are_explicit(case) -> None:
    inputs, geometry = coo_geometry(batch(trailing=True), forces=True)
    energy = inputs["edge_vectors"].square().sum().expand(2, 1)
    outputs, request = {"energy": energy}, PotentialRequest(("forces",))
    kwargs = {}
    if case == "unknown":
        request = PotentialRequest(("unknown",))
    elif case == "missing":
        outputs = {}
    elif case == "broadcast":
        outputs["energy"] = energy.expand(2, 2)
    elif case == "no_inputs":
        kwargs = {"validate_inputs": True}
    else:
        inputs["edge_distances"] = torch.ones(2)
        kwargs = {"validate_inputs": True, "inputs": inputs}
    with pytest.raises((KeyError, ValueError)):
        resolve_outputs(outputs, geometry, request, spec=spec(), create_graph=False, **kwargs)


def test_bad_contribution_is_rejected_before_consuming_shared_energy_graph() -> None:
    _, geometry = coo_geometry(batch(), forces=True)
    energy = geometry.positions.square().sum().reshape(1, 1)
    specification = spec(
        {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(contribution="delta"),
            "delta": DirectOutput(tensor=tensor("[N,3]", "forces", "eV/Angstrom")),
        }
    )
    with pytest.raises(ValueError, match="contribution"):
        resolve_outputs(
            {"energy": energy, "delta": torch.zeros(1, 3)},
            geometry,
            PotentialRequest(("forces",)),
            spec=specification,
            create_graph=False,
        )
    # The failed request leaves the graph available for a corrected request.
    result = resolve_outputs(
        {"energy": energy, "delta": torch.zeros(2, 3)},
        geometry,
        PotentialRequest(("forces",)),
        spec=specification,
        create_graph=False,
    )
    torch.testing.assert_close(result["forces"], -2 * geometry.positions)


def test_explicit_float32_contribution_cast_preserves_parameter_gradients() -> None:
    _, geometry = coo_geometry(batch(), forces=True, stress=True)
    specification = spec(
        {
            "energy": DirectOutput(
                tensor=TensorSpec(
                    shape="[B,1]", native_dtype=torch.float64, quantity="energy", unit="eV"
                )
            ),
            "forces": ForcesFromEnergy(contribution="force_term"),
            "stress": StressFromEnergy(contribution="stress_term"),
            "force_term": DirectOutput(tensor=tensor("[N,3]", "forces", "eV/Angstrom")),
            "stress_term": DirectOutput(tensor=tensor("[B,3,3]", "stress", "eV/Angstrom^3")),
        }
    )
    energy = geometry.positions.square().sum().reshape(1, 1).double()
    parameter = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    raw = {
        "energy": energy,
        "force_term": parameter.expand(2, 3),
        "stress_term": (2 * parameter).expand(1, 3, 3),
    }
    request = PotentialRequest(("energy", "forces", "stress"))
    with pytest.raises(ValueError, match="contribution.*dtype"):
        resolve_outputs(raw, geometry, request, spec=specification, create_graph=True)
    assembled = {key: value if key == "energy" else value.float() for key, value in raw.items()}
    result = resolve_outputs(assembled, geometry, request, spec=specification, create_graph=True)
    assert result["energy"] is energy and result["energy"].dtype == torch.float64
    assert result["forces"].dtype == result["stress"].dtype == torch.float32
    # The direct terms enter exactly once, and the explicit cast keeps their
    # chain rule back to the float64 source parameter.
    base = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    torch.testing.assert_close(result["forces"], base["forces"] + parameter.float())
    torch.testing.assert_close(result["stress"], base["stress"] + 2 * parameter.float())
    loss = result["forces"].square().sum() + result["stress"].square().sum()
    (gradient,) = torch.autograd.grad(loss, parameter)
    expected = 2 * result["forces"].sum().double() + 4 * result["stress"].sum().double()
    assert gradient.dtype == torch.float64
    torch.testing.assert_close(gradient, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("retain_graph", [None, False, True])
def test_grouped_source_lifetime_follows_final_retention_policy(create_graph, retain_graph) -> None:
    _, geometry = coo_geometry(batch(), forces=True, stress=True)
    common = geometry.positions.square().sum() + geometry.cell.square().sum()
    raw = {"force_energy": common.reshape(1, 1), "stress_energy": (2 * common).reshape(1, 1)}
    specification = spec(
        {
            "force_energy": DirectOutput(tensor=tensor("[B,1]")),
            "stress_energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(source="force_energy"),
            "stress": StressFromEnergy(source="stress_energy"),
        }
    )
    result = resolve_outputs(
        raw,
        geometry,
        PotentialRequest(("stress", "forces")),
        spec=specification,
        create_graph=create_graph,
        retain_graph=retain_graph,
    )
    assert tuple(result) == ("forces", "stress")
    assert all(value.requires_grad == create_graph for value in result.values())
    retained = create_graph if retain_graph is None else retain_graph
    if retained:
        (later,) = torch.autograd.grad(common, geometry.positions)
        torch.testing.assert_close(later, 2 * geometry.positions)
    else:
        with pytest.raises(RuntimeError, match="second time"):
            torch.autograd.grad(common, geometry.positions)


def test_resolver_rejects_energy_dtype_mismatching_declaration_before_differentiation() -> None:
    _, geometry = coo_geometry(batch(), forces=True)
    energy = geometry.positions.square().sum().reshape(1, 1).double()
    with pytest.raises(ValueError, match="energy source.*declared dtype"):
        resolve_outputs(
            {"energy": energy},
            geometry,
            PotentialRequest(("forces",)),
            spec=spec(),
            create_graph=False,
        )
    result = derive(energy, geometry, forces=True, stress=False, create_graph=False)
    torch.testing.assert_close(result["forces"], -2 * geometry.positions)


@pytest.mark.parametrize("selected", [("forces",), ("stress",), ("forces", "stress")])
@pytest.mark.parametrize("validate_inputs", [False, True])
@pytest.mark.parametrize(
    ("context", "enabled"),
    [
        (torch.no_grad, False),
        (lambda: torch.set_grad_enabled(False), False),
        (torch.inference_mode, False),
        (torch.inference_mode, True),
    ],
    ids=["no_grad", "set_grad_disabled", "inference", "inference_enable_grad"],
)
def test_derived_resolution_requires_grad_context_before_diagnostics(
    selected, validate_inputs, context, enabled
) -> None:
    inputs, geometry = coo_geometry(batch(), forces=True, stress=True)
    energy = geometry.positions.square().sum().reshape(1, 1)
    with context(), torch.set_grad_enabled(enabled):
        message = (
            "Energy-derived outputs do not support torch.inference_mode"
            if context is torch.inference_mode
            else "Gradient recording is disabled"
        )
        with pytest.raises(RuntimeError, match=message):
            resolve_outputs(
                {"energy": energy},
                geometry,
                PotentialRequest(selected),
                spec=spec(),
                create_graph=True,
                inputs=inputs,
                validate_inputs=validate_inputs,
            )


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_direct_resolution_and_empty_derivation_do_not_require_grad_context(context) -> None:
    _, geometry = coo_geometry(batch())
    outputs = {
        "energy": torch.ones(1, 1),
        "forces": torch.ones(2, 3),
        "stress": torch.ones(1, 3, 3),
    }
    specification = spec(
        {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": DirectOutput(tensor=tensor("[N,3]", "force", "eV/Angstrom")),
            "stress": DirectOutput(tensor=tensor("[B,3,3]", "stress", "eV/Angstrom^3")),
        }
    )
    with context():
        result = resolve_outputs(
            outputs,
            geometry,
            PotentialRequest(tuple(outputs)),
            spec=specification,
            create_graph=False,
            validate_inputs=True,
        )
        assert (
            derive(outputs["energy"], geometry, forces=False, stress=False, create_graph=False)
            == {}
        )
    for name, value in outputs.items():
        assert result[name] is value
