# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-neutral private COO geometry invariants and numerical derivatives."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import derive
from nvalchemi_models.geometry import _coo_geometry, coo_geometry
from nvalchemi_models.runners import _core_inputs
from tests.contracts.test_prepared_execution import _GeometryToyModel


def _batch(systems: int = 1, *, empty_edges: bool = False) -> dict[str, torch.Tensor]:
    """Use binary-exact float64 coordinates, distinct triclinic cells and self-images."""
    positions = torch.tensor([[0.25, -0.5, 0.125], [1.0, 0.25, -0.25]], dtype=torch.float64)
    cell = torch.tensor(
        [[2.0, 0.25, -0.125], [0.5, 2.5, 0.25], [-0.25, 0.125, 3.0]],
        dtype=torch.float64,
    )
    edges = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.int32)
    shifts = torch.tensor([[1, -1, 0], [0, 1, -1], [0, -1, 1], [-1, 0, 1]], dtype=torch.int32)
    data = {
        "atomic_numbers": torch.ones(2 * systems, dtype=torch.int32),
        "batch_idx": torch.arange(systems, dtype=torch.int32).repeat_interleave(2),
        "batch_ptr": torch.arange(systems + 1, dtype=torch.int32) * 2,
        "positions": torch.cat([positions + i * 0.5 for i in range(systems)]),
        "cell": torch.stack([cell * (1 + i * 0.25) for i in range(systems)]),
        "pbc": torch.ones(systems, 3, dtype=torch.bool),
        "edge_index": torch.cat([edges + 2 * i for i in range(systems)], dim=1),
        "edge_shifts": shifts.repeat(systems, 1),
    }
    if empty_edges:
        data["edge_index"] = torch.empty(2, 0, dtype=torch.int32)
        data["edge_shifts"] = torch.empty(0, 3, dtype=torch.int32)
    return data


def _private_geometry(data, *, forces=False, stress=False, single_system=True):
    return _coo_geometry(
        data,
        mode="positions",
        forces=forces,
        stress=stress,
        validate_inputs=False,
        single_system=single_system,
        edge_derivatives=True,
        position_cell_stress=False,
    )


class _HookModel(_GeometryToyModel):
    """Exercise the real shared runner's private geometry-hook boundary."""

    def _prepare_optimized_geometry(self, batch, *, forces, stress, diagnostics):
        return _coo_geometry(
            batch,
            mode="positions",
            forces=forces,
            stress=stress,
            validate_inputs=diagnostics,
            single_system=batch["batch_ptr"].shape[0] == 2,
            edge_derivatives=True,
            position_cell_stress=False,
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("mode", ["positions", "independent_edges"])
def test_single_system_flag_rejects_multiple_systems_without_reading_values(device, mode):
    data = _batch(2)
    if mode == "independent_edges":
        inputs, _ = coo_geometry(data)
        data.pop("positions")
        data.pop("edge_shifts")
        data["edge_vectors"] = inputs["edge_vectors"]
    data = {name: value.to(device) for name, value in data.items()}
    with pytest.raises(ValueError, match="single_system.*(one system|B.?=.?1)"):
        _coo_geometry(
            data,
            mode=mode,
            forces=False,
            stress=False,
            validate_inputs=False,
            single_system=True,
            edge_derivatives=True,
            position_cell_stress=False,
        )


@pytest.mark.parametrize("via_runner", [False, True], ids=["helper", "runner-hook"])
def test_energy_only_private_geometry_preserves_outer_position_and_cell_graph(via_runner):
    data = _batch()
    position_source = data["positions"].clone().requires_grad_()
    cell_source = data["cell"].clone().requires_grad_()
    data["positions"] = position_source * 1.5
    data["cell"] = cell_source * 0.75
    model = _HookModel()
    if via_runner:
        actual, _ = _core_inputs(
            model,
            model.spec,
            data,
            forces=False,
            stress=False,
            diagnostics=False,
            layout="coo",
            geometry_mode="positions",
            detach_geometry=False,
            optimized_geometry=True,
        )
    else:
        actual, _ = _private_geometry(data)
    canonical, _ = coo_geometry(data)
    targets = (position_source, cell_source)
    actual_energy = model.scale * actual["edge_vectors"].double().pow(4).sum()
    expected_energy = model.scale * canonical["edge_vectors"].double().pow(4).sum()
    actual_gradients = torch.autograd.grad(
        actual_energy, targets, allow_unused=True, retain_graph=True
    )
    expected_gradients = torch.autograd.grad(expected_energy, targets)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        assert actual_gradient is not None, "energy-only geometry detached an outer target"
        assert expected_gradient.count_nonzero() > 0
        torch.testing.assert_close(actual_gradient, expected_gradient)


def _energy(vectors, data):
    """A float64 anisotropic nonlinear toy energy, independent of any model family."""
    vectors = vectors.double()
    radius_squared = vectors.square().sum(-1)
    direction = vectors.new_tensor([0.25, -0.5, 0.75])
    per_edge = (
        0.5 * radius_squared + radius_squared.square() / 32 + (vectors @ direction).square() / 8
    )
    groups = data["batch_idx"][data["edge_index"][0].long()].long()
    return vectors.new_zeros((data["batch_ptr"].shape[0] - 1,)).index_add(0, groups, per_edge)[
        :, None
    ]


def _reference_energy(data, positions, strain):
    """Construct physical float64 geometry without production geometry helpers."""
    deformation = torch.eye(3, dtype=torch.float64) + (strain + strain.mT) / 2
    positions = (positions[:, None, :] @ deformation[data["batch_idx"].long()]).squeeze(1)
    cells = data["cell"] @ deformation
    source, destination = data["edge_index"].long()
    edge_cells = cells[data["batch_idx"][source].long()]
    image_displacement = (data["edge_shifts"].double()[:, None, :] @ edge_cells).squeeze(1)
    vectors = positions[destination] - positions[source] + image_displacement
    return _energy(vectors, data)


def _float64_reference(data):
    positions = data["positions"].clone().requires_grad_()
    strain = torch.zeros_like(data["cell"], requires_grad=True)
    energy = _reference_energy(data, positions, strain)
    position_gradient, strain_gradient = torch.autograd.grad(energy.sum(), (positions, strain))
    volume = torch.linalg.det(data["cell"]).abs()[:, None, None]
    return energy.detach(), {"forces": -position_gradient, "stress": strain_gradient / volume}


@pytest.mark.parametrize("systems", [1, 2])
def test_energy_only_runner_hook_preserves_outer_force_and_strain_targets(systems):
    data = _batch(systems)
    canonical_inputs, outer_geometry = coo_geometry(data, forces=True, stress=True)
    outer_data = {**data, "positions": outer_geometry.positions, "cell": outer_geometry.cell}
    model = _HookModel()
    private_inputs, _ = _core_inputs(
        model,
        model.spec,
        outer_data,
        forces=False,
        stress=False,
        diagnostics=False,
        layout="coo",
        geometry_mode="positions",
        detach_geometry=False,
        optimized_geometry=True,
    )
    actual = derive(
        _energy(private_inputs["edge_vectors"], data),
        outer_geometry,
        forces=True,
        stress=True,
        create_graph=False,
        retain_graph=True,
    )
    expected = derive(
        _energy(canonical_inputs["edge_vectors"], data),
        outer_geometry,
        forces=True,
        stress=True,
        create_graph=False,
    )
    for name in ("forces", "stress"):
        assert expected[name].count_nonzero() > 0
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("systems", "single_system", "empty_edges"),
    [(1, True, False), (1, False, False), (2, False, False), (1, True, True), (2, False, True)],
    ids=["single", "single-fallback", "multi-fallback", "empty-single", "empty-multi"],
)
@pytest.mark.parametrize(("forces", "stress"), [(True, False), (False, True), (True, True)])
def test_private_edge_derivatives_match_canonical_and_float64_physical_reference(
    systems, single_system, empty_edges, forces, stress
):
    data = _batch(systems, empty_edges=empty_edges)
    expected_energy, expected = _float64_reference(data)
    canonical_inputs, canonical_geometry = coo_geometry(data, forces=forces, stress=stress)
    private_inputs, private_geometry = _private_geometry(
        data, forces=forces, stress=stress, single_system=single_system
    )
    assert private_geometry.mode == "independent_edges"
    assert private_geometry._edge_target.is_leaf
    assert private_geometry._position_target is private_geometry._strain_target is None
    canonical_energy = _energy(canonical_inputs["edge_vectors"], data)
    private_energy = _energy(private_inputs["edge_vectors"], data)
    # The fixture is exactly representable in forward float32 geometry. Energy
    # arithmetic is float64 on every route; only public derivative outputs are float32.
    torch.testing.assert_close(canonical_energy, expected_energy, rtol=0, atol=0)
    torch.testing.assert_close(private_energy, expected_energy, rtol=0, atol=0)
    canonical = derive(
        canonical_energy, canonical_geometry, forces=forces, stress=stress, create_graph=False
    )
    actual = derive(
        private_energy, private_geometry, forces=forces, stress=stress, create_graph=False
    )
    assert (
        actual.keys()
        == canonical.keys()
        == {name for name, requested in (("forces", forces), ("stress", stress)) if requested}
    )
    for name in actual:
        assert actual[name].dtype == torch.float32
        torch.testing.assert_close(actual[name], canonical[name], rtol=2e-6, atol=1e-6)
        torch.testing.assert_close(actual[name].double(), expected[name], rtol=2e-6, atol=1e-6)
        if empty_edges:
            assert actual[name].count_nonzero() == 0


@pytest.mark.parametrize(("systems", "single_system"), [(1, True), (1, False), (2, False)])
def test_private_force_sign_and_stress_volume_match_float64_centered_differences(
    systems, single_system
):
    data = _batch(systems)
    inputs, geometry = _private_geometry(
        data, forces=True, stress=True, single_system=single_system
    )
    actual = derive(
        _energy(inputs["edge_vectors"], data),
        geometry,
        forces=True,
        stress=True,
        create_graph=False,
    )
    positions = data["positions"]
    strain = torch.zeros_like(data["cell"])
    step = 1e-5
    numerical_forces = torch.empty_like(positions)
    for atom in range(positions.shape[0]):
        for axis in range(3):
            delta = torch.zeros_like(positions)
            delta[atom, axis] = step
            difference = (
                _reference_energy(data, positions + delta, strain).sum()
                - _reference_energy(data, positions - delta, strain).sum()
            ) / (2 * step)
            numerical_forces[atom, axis] = -difference
    torch.testing.assert_close(actual["forces"].double(), numerical_forces, rtol=2e-6, atol=1e-6)
    volumes = torch.linalg.det(data["cell"]).abs()
    numerical_stress = torch.empty_like(strain)
    for system in range(systems):
        for row in range(3):
            for column in range(3):
                delta = torch.zeros_like(strain)
                delta[system, row, column] = step
                difference = (
                    _reference_energy(data, positions, strain + delta).sum()
                    - _reference_energy(data, positions, strain - delta).sum()
                ) / (2 * step)
                numerical_stress[system, row, column] = difference / volumes[system]
    torch.testing.assert_close(actual["stress"].double(), numerical_stress, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(actual["stress"], actual["stress"].mT, rtol=0, atol=0)
