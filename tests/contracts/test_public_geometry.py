# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public geometry signs, physical derivatives and caller-owned graph contracts."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import derive, resolve_outputs
from nvalchemi_models.geometry import coo_geometry, matrix_geometry
from nvalchemi_models.potentials import PotentialRequest
from tests._support.model_api import batch, spec


@pytest.mark.parametrize("layout", ["coo", "matrix", "independent"])
def test_quadratic_pair_force_sign_symmetric_virial_and_mixed_parameter_gradient(layout) -> None:
    data = batch(trailing=True)
    weight = torch.tensor(0.7, requires_grad=True)
    expected_d = data["positions"][1] - data["positions"][0] + data["cell"][0, 0]
    if layout == "matrix":
        data.pop("edge_index")
        data.pop("edge_shifts")
        data["neighbor_matrix"] = torch.tensor([[1, 999, -99], [0, -99, 999]], dtype=torch.int32)
        data["num_neighbors"] = torch.tensor([1, 1], dtype=torch.int32)
        data["neighbor_matrix_shifts"] = torch.tensor(
            [[[1, 0, 0], [999, 0, 0], [-999, 0, 0]], [[-1, 0, 0], [999, 0, 0], [-999, 0, 0]]],
            dtype=torch.int32,
        )
        # Integer garbage and floating NaNs are both ignored in padded slots.
        inputs, geometry = matrix_geometry(data, forces=True, stress=True, validate_inputs=True)
        vectors = inputs["matrix_vectors"][:, 0]
        assert torch.count_nonzero(inputs["matrix_vectors"][:, 1:]) == 0
    elif layout == "independent":
        data.pop("positions")
        data.pop("edge_shifts")
        data["edge_vectors"] = torch.stack((expected_d, -expected_d)).requires_grad_(True)
        inputs, geometry = coo_geometry(
            data, mode="independent_edges", forces=True, stress=True, validate_inputs=True
        )
        vectors = inputs["edge_vectors"]
        assert geometry.cell is not None
    else:
        inputs, geometry = coo_geometry(data, forces=True, stress=True, validate_inputs=True)
        vectors = inputs["edge_vectors"]
    torch.testing.assert_close(vectors, torch.stack((expected_d, -expected_d)))
    energy = torch.stack((weight * vectors.square().sum(), weight * 0)).reshape(2, 1)
    result = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    expected_forces = torch.stack((4 * weight * expected_d, -4 * weight * expected_d))
    expected_stress = torch.stack(
        (
            4 * weight * torch.outer(expected_d, expected_d) / torch.det(data["cell"][0]).abs(),
            torch.zeros(3, 3),
        )
    )
    torch.testing.assert_close(result["forces"], expected_forces)
    torch.testing.assert_close(result["stress"], expected_stress)
    (actual,) = torch.autograd.grad(
        sum(value.square().sum() for value in result.values()), (weight,)
    )
    (reference,) = torch.autograd.grad(
        expected_forces.square().sum() + expected_stress.square().sum(), (weight,)
    )
    torch.testing.assert_close(actual, reference)


def test_nonleaf_float64_positions_cell_and_extra_energy_without_edges() -> None:
    source = torch.tensor([[0.2, 0.4, -0.1]], dtype=torch.float64, requires_grad=True)
    cell_source = torch.tensor(
        [[[2.0, 0.3, 0.1], [0.2, 2.5, 0.4], [0.1, 0.2, 3.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    position = source * 1.4 + 0.2
    cell = cell_source * 1.1
    data = {
        "positions": position,
        "cell": cell,
        "atomic_numbers": torch.tensor([1], dtype=torch.int32),
        "batch_idx": torch.tensor([0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1], dtype=torch.int32),
        "edge_index": torch.empty(2, 0, dtype=torch.int32),
    }
    a, b = torch.tensor(0.7, requires_grad=True), torch.tensor(0.3, requires_grad=True)
    inputs, geometry = coo_geometry(data, forces=True, stress=True)
    assert geometry._position_target is position
    assert (
        geometry.positions.dtype
        == geometry.cell.dtype
        == geometry._strain_target.dtype
        == torch.float32
    )
    assert not inputs["edge_vectors"].numel()
    energy = (a * geometry.positions.square().sum() + b * geometry.cell.square().sum()).reshape(
        1, 1
    )
    result = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    r64, c64 = position, cell
    expected_force = -2 * a.double() * r64
    expected_stress = (
        2 * a.double() * torch.einsum("ni,nj->ij", r64, r64) + 2 * b.double() * (c64.mT @ c64)[0]
    ) / torch.det(c64)[0].abs()
    assert result["forces"].dtype == result["stress"].dtype == torch.float32
    torch.testing.assert_close(result["forces"].double(), expected_force, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(
        result["stress"].double(), expected_stress[None], rtol=2e-6, atol=1e-7
    )
    loss = result["forces"].square().sum() + result["stress"].square().sum()
    reference_loss = expected_force.square().sum() + expected_stress.square().sum()
    actual = torch.autograd.grad(loss, (source, cell_source, a, b), retain_graph=True)
    expected = torch.autograd.grad(reference_loss, (source, cell_source, a, b))
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=3e-6, atol=1e-6)
    assert actual[0].dtype == actual[1].dtype == torch.float64
    assert source.grad is cell_source.grad is a.grad is b.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_original_coordinate_target_counts_correct_sibling_branch(dtype: torch.dtype) -> None:
    data = batch(dtype=dtype)
    root = data["positions"].clone().requires_grad_()
    original = root * 2
    data["positions"] = original
    _, geometry = coo_geometry(data, forces=True)
    assert geometry._position_target is original
    energy = (geometry.positions.square().sum() + 3 * original.square().sum()).reshape(1, 1)
    value = derive(energy, geometry, forces=True, stress=False, create_graph=True)["forces"]
    torch.testing.assert_close(value.double(), (-8 * original).double())
    (chain,) = torch.autograd.grad(value.sum(), (root,))
    torch.testing.assert_close(chain, torch.full_like(root, -16))


@pytest.mark.parametrize("kind", ["constant", "parameter", "linear"])
def test_degenerate_derivatives_keep_zero_loss_parameter_connections(kind: str) -> None:
    data = batch()
    parameter = torch.tensor(0.7, requires_grad=True)
    _, geometry = coo_geometry(data, forces=True, stress=True)
    if kind == "constant":
        energy = torch.ones(1, 1)
    elif kind == "parameter":
        energy = parameter.reshape(1, 1)
    else:
        energy = (parameter * geometry.positions.sum()).reshape(1, 1)
    result = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    loss = sum(value.square().sum() for value in result.values())
    targets = (
        (geometry._position_target,)
        if kind == "constant"
        else (parameter, geometry._position_target)
    )
    gradients = torch.autograd.grad(loss, targets)
    assert all(torch.isfinite(value).all() for value in gradients)
    if kind in {"constant", "parameter"}:
        assert all(torch.count_nonzero(value) == 0 for value in gradients)
    else:
        assert gradients[0].abs() > 0


def test_mixed_pbc_mask_once_safe_volume_partial_tensor_and_stress_gradients() -> None:
    cells = torch.stack((torch.zeros(3, 3), torch.eye(3) * 2, torch.eye(3) * 3)).requires_grad_()
    data = {
        "atomic_numbers": torch.empty(0, dtype=torch.int32),
        "batch_idx": torch.empty(0, dtype=torch.int32),
        "batch_ptr": torch.zeros(4, dtype=torch.int32),
        "positions": torch.empty(0, 3),
        "edge_index": torch.empty(2, 0, dtype=torch.int32),
        "cell": cells,
        "pbc": torch.tensor([[False, False, False], [True, False, False], [True, True, True]]),
    }
    _, geometry = coo_geometry(data, stress=True)
    direction = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    energy = (geometry.cell * direction).sum((1, 2))[:, None]
    raw = derive(energy, geometry, forces=False, stress=True, create_graph=True)
    expected = raw["stress"].clone()
    result = resolve_outputs(
        {"energy": energy}, geometry, PotentialRequest(("stress",)), spec=spec(), create_graph=True
    )["stress"]
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result[0]) == 0
    torch.testing.assert_close(result[1:], expected[1:])
    assert result[1, 0, 1].abs() > 0 and result[1, 1, 2].abs() > 0
    (gradient,) = torch.autograd.grad(result.square().sum(), (cells,))
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[0]) == 0


@pytest.mark.parametrize("pbc", [None, torch.tensor([[True, False, False]])])
def test_invalid_unmasked_volume_rejected_even_with_no_edges(pbc) -> None:
    data = batch()
    data["cell"] = torch.zeros(1, 3, 3)
    if pbc is not None:
        data["pbc"] = pbc
    _, geometry = coo_geometry(data, stress=True)
    with pytest.raises(ValueError, match="volume"):
        derive(torch.ones(1, 1), geometry, forces=False, stress=True, create_graph=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_geometry_does_not_mutate_nongrad_callers_and_uses_owned_force_target(
    dtype: torch.dtype,
) -> None:
    data = batch(dtype=dtype)
    position = data["positions"]
    before = position.clone()
    _, geometry = coo_geometry(data, forces=True)
    target = geometry._position_target
    assert target is not None and target is not position
    assert target.dtype is torch.float32 and target.requires_grad and target.is_leaf
    assert target.data_ptr() != position.data_ptr()
    assert not position.requires_grad
    torch.testing.assert_close(position, before)
    (gradient,) = torch.autograd.grad(target.square().sum(), (target,))
    torch.testing.assert_close(gradient, 2 * target)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["positions", "independent_edges"])
def test_owned_low_precision_force_targets_match_explicit_float32(dtype, mode) -> None:
    source = batch()
    if mode == "positions":
        source["positions"] = source["positions"].to(dtype)
        reference = dict(source)
        reference["positions"] = source["positions"].to(torch.float32)
        prepared, geometry = coo_geometry(source, forces=True, stress=True)
        reference_inputs, reference_geometry = coo_geometry(reference, forces=True, stress=True)
        energy = (0.37 * prepared["edge_vectors"].square().sum()).reshape(1, 1)
        reference_energy = (0.37 * reference_inputs["edge_vectors"].square().sum()).reshape(1, 1)
    else:
        vectors, _ = coo_geometry(source)
        source.pop("positions")
        source.pop("edge_shifts")
        source["edge_vectors"] = vectors["edge_vectors"].to(dtype)
        reference = dict(source)
        reference["edge_vectors"] = source["edge_vectors"].to(torch.float32)
        prepared, geometry = coo_geometry(
            source, mode="independent_edges", forces=True, stress=True
        )
        reference_inputs, reference_geometry = coo_geometry(
            reference, mode="independent_edges", forces=True, stress=True
        )
        energy = (0.37 * prepared["edge_vectors"].square().sum()).reshape(1, 1)
        reference_energy = (0.37 * reference_inputs["edge_vectors"].square().sum()).reshape(1, 1)

    target = geometry._position_target if mode == "positions" else geometry._edge_target
    reference_target = (
        reference_geometry._position_target
        if mode == "positions"
        else reference_geometry._edge_target
    )
    assert target is not None and target.dtype is torch.float32 and target.requires_grad
    assert reference_target is not None
    actual = derive(
        energy,
        geometry,
        forces=True,
        stress=True,
        create_graph=False,
    )
    expected = derive(
        reference_energy,
        reference_geometry,
        forces=True,
        stress=True,
        create_graph=False,
    )
    assert actual.keys() == expected.keys() == {"forces", "stress"}
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "case", ["mixed", "lattice_without_cell", "cartesian_with_cell", "bad_batch", "cross_system"]
)
def test_geometry_rejects_ambiguous_or_invalid_inputs(case) -> None:
    data = batch()
    if case == "mixed":
        data["edge_vectors"] = torch.zeros(2, 3)
    elif case == "lattice_without_cell":
        data.pop("cell")
    elif case == "cartesian_with_cell":
        data["edge_shifts"] = data["edge_shifts"].float()
    elif case == "bad_batch":
        data["batch_ptr"] = torch.tensor([0, 1], dtype=torch.int32)
    else:
        data["batch_ptr"] = torch.tensor([0, 1, 2], dtype=torch.int32)
        data["batch_idx"] = torch.tensor([0, 1], dtype=torch.int32)
        data["cell"] = data["cell"].expand(2, 3, 3)
    with pytest.raises(ValueError):
        coo_geometry(data, validate_inputs=True)


def test_matrix_padding_nan_shifts_empty_and_singleton_geometry() -> None:
    for n, k in ((0, 3), (1, 0), (1, 2)):
        data = {
            "atomic_numbers": torch.ones(n, dtype=torch.int32),
            "batch_idx": torch.zeros(n, dtype=torch.int32),
            "batch_ptr": torch.tensor([0, n, n], dtype=torch.int32),
            "positions": torch.zeros(n, 3),
            "neighbor_matrix": torch.full((n, k), 999, dtype=torch.int32),
            "num_neighbors": torch.zeros(n, dtype=torch.int32),
            "neighbor_matrix_shifts": torch.full((n, k, 3), float("nan")),
        }
        inputs, geometry = matrix_geometry(data, forces=True, validate_inputs=True)
        assert inputs["matrix_vectors"].shape == (n, k, 3)
        assert torch.isfinite(inputs["matrix_vectors"]).all()
        result = derive(
            inputs["matrix_vectors"].square().sum().expand(2, 1),
            geometry,
            forces=True,
            stress=False,
            create_graph=True,
        )
        assert result["forces"].shape == (n, 3)
        assert torch.count_nonzero(result["forces"]) == 0


def test_matrix_single_system_repeated_shift_stress_matches_direct_reference() -> None:
    n = 60_000
    cell = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    lattice_shift = torch.tensor([0, 0, 1], dtype=torch.int32)
    vector_gradient = torch.tensor([0.001, -0.0701, 0.023], dtype=torch.float32)
    data = {
        "atomic_numbers": torch.ones(n, dtype=torch.int32),
        "batch_idx": torch.zeros(n, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, n], dtype=torch.int32),
        "positions": torch.zeros(n, 3),
        "cell": cell,
        "neighbor_matrix": torch.arange(n, dtype=torch.int32)[:, None],
        "num_neighbors": torch.ones(n, dtype=torch.int32),
        "neighbor_matrix_shifts": lattice_shift.expand(n, 1, 3),
    }
    inputs, geometry = matrix_geometry(data, stress=True)
    energy = (inputs["matrix_vectors"] * vector_gradient).sum().reshape(1, 1) / n
    actual = derive(energy, geometry, forces=False, stress=True, create_graph=False)["stress"]

    shifted_vector = lattice_shift.double() @ cell[0].double()
    virial = shifted_vector[:, None] * vector_gradient.double()[None, :]
    expected = ((virial + virial.mT) * 0.5 / torch.linalg.det(cell[0].double()).abs())[None]
    torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=1e-6)


def test_nonleaf_periodic_pair_preserves_chain_gradients_and_absolute_volume() -> None:
    data = batch(dtype=torch.float64)
    source = data["positions"].clone().requires_grad_()
    cell_source = data["cell"].clone().requires_grad_()
    data["positions"] = source * 1.5
    # Reverse handedness to distinguish absolute volume from signed determinant.
    data["cell"] = cell_source * torch.tensor([[[-1.0], [1.0], [1.0]]], dtype=torch.float64)
    inputs, geometry = coo_geometry(data, forces=True, stress=True)
    energy = inputs["edge_vectors"].square().sum().reshape(1, 1)
    result = derive(energy, geometry, forces=True, stress=True, create_graph=True)
    d = data["positions"][1] - data["positions"][0] + data["cell"][0, 0]
    force = torch.stack((4 * d, -4 * d))
    stress = 4 * torch.outer(d, d)[None] / torch.det(data["cell"]).abs()[:, None, None]
    torch.testing.assert_close(result["forces"].double(), force, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(result["stress"].double(), stress, rtol=2e-6, atol=1e-6)
    actual = torch.autograd.grad(
        sum(value.square().sum() for value in result.values()),
        (source, cell_source),
        retain_graph=True,
    )
    expected = torch.autograd.grad(
        force.square().sum() + stress.square().sum(), (source, cell_source)
    )
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=3e-6, atol=2e-5)


def test_cartesian_shift_without_cell_and_matrix_prefix_validation() -> None:
    data = batch()
    shift = data["edge_shifts"].float() @ data["cell"][0]
    data["edge_shifts"] = shift
    data.pop("cell")
    inputs, _ = coo_geometry(data, forces=True, validate_inputs=True)
    expected = data["positions"][1] - data["positions"][0] + shift[0]
    torch.testing.assert_close(inputs["edge_vectors"][0], expected)
    with pytest.raises(ValueError, match="stress requires cell"):
        coo_geometry(data, stress=True)
    data.pop("edge_shifts")
    data.pop("edge_index")
    data["neighbor_matrix"] = torch.tensor([[1, -1], [0, -1]], dtype=torch.int32)
    data["num_neighbors"] = torch.tensor([2, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="valid neighbor_matrix"):
        matrix_geometry(data, validate_inputs=True)
    data["num_neighbors"] = torch.tensor([3, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="num_neighbors"):
        matrix_geometry(data, validate_inputs=True)


@pytest.mark.parametrize("mode", ["positions", "independent_edges"])
def test_coo_sources_are_sorted_without_reordering_destinations_or_aligned_fields(mode) -> None:
    data = batch()
    # Multiple images permit arbitrary destination order within one source.
    data["edge_index"] = torch.tensor([[0, 0, 1, 1], [1, 0, 1, 0]], dtype=torch.int32)
    data["edge_shifts"] = torch.tensor(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]], dtype=torch.int32
    )
    data["edge_weights"] = torch.tensor([2.0, 3.0, 5.0, 7.0])
    expected = (
        data["positions"][data["edge_index"][1]]
        - data["positions"][data["edge_index"][0]]
        + data["edge_shifts"].float() @ data["cell"][0]
    )
    if mode == "independent_edges":
        data.pop("positions")
        data.pop("edge_shifts")
        data["edge_vectors"] = expected
        data["edge_distances"] = expected.norm(dim=-1)
    inputs, geometry = coo_geometry(data, mode=mode, validate_inputs=True)
    assert geometry.edge_index is data["edge_index"]
    assert inputs["edge_weights"] is data["edge_weights"]
    torch.testing.assert_close(inputs["edge_vectors"], expected)
    if mode == "independent_edges":
        torch.testing.assert_close(inputs["edge_distances"], expected.norm(dim=-1))

    permutation = torch.tensor([2, 0, 3, 1])
    unsorted = {
        **data,
        "edge_index": data["edge_index"][:, permutation],
        "edge_weights": data["edge_weights"][permutation],
    }
    for name in ("edge_shifts", "edge_vectors", "edge_distances"):
        if name in data:
            unsorted[name] = data[name][permutation]
    with pytest.raises(ValueError, match="source.*nondecreasing"):
        coo_geometry(unsorted, mode=mode, validate_inputs=True)
    # Disabling diagnostics performs no repair of the unsupported ordering.
    unchecked, unchecked_geometry = coo_geometry(unsorted, mode=mode)
    assert unchecked_geometry.edge_index is unsorted["edge_index"]
    torch.testing.assert_close(unchecked["edge_vectors"], expected[permutation])
    torch.testing.assert_close(unchecked["edge_weights"], data["edge_weights"][permutation])


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.uint8, torch.int32, torch.int64])
@pytest.mark.parametrize("layout", ["coo", "matrix", "independent_edges"])
def test_integer_helper_inputs_keep_geometry_and_derivatives(dtype, layout) -> None:
    data = batch()
    if layout == "matrix":
        data.pop("edge_index")
        data.pop("edge_shifts")
        data["neighbor_matrix"] = torch.tensor([[1], [0]], dtype=torch.int32)
        data["num_neighbors"] = torch.ones(2, dtype=torch.int32)
        factory = matrix_geometry
        kwargs = {}
    else:
        if layout == "independent_edges":
            data.pop("positions")
            data.pop("edge_shifts")
            data["edge_vectors"] = torch.tensor([[1.0, 0.3, 0.2], [-1.0, -0.3, -0.2]])
        factory = coo_geometry
        kwargs = {"mode": "independent_edges" if layout == "independent_edges" else "positions"}
    reference_inputs, reference_geometry = factory(data, forces=True, stress=True, **kwargs)
    # Negative image shifts remain signed; the index tensors alone vary here.
    small = {
        key: value.to(dtype)
        if key
        in {
            "atomic_numbers",
            "batch_idx",
            "batch_ptr",
            "edge_index",
            "neighbor_matrix",
            "num_neighbors",
        }
        else value
        for key, value in data.items()
    }
    inputs, geometry = factory(small, forces=True, stress=True, validate_inputs=True, **kwargs)
    vectors = "matrix_vectors" if layout == "matrix" else "edge_vectors"
    actual = derive(
        inputs[vectors].square().sum().reshape(1, 1),
        geometry,
        forces=True,
        stress=True,
        create_graph=True,
    )
    expected = derive(
        reference_inputs[vectors].square().sum().reshape(1, 1),
        reference_geometry,
        forces=True,
        stress=True,
        create_graph=True,
    )
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name])


def test_matrix_neighbor_prefix_order_is_arbitrary_and_aligned() -> None:
    data = {
        "atomic_numbers": torch.ones(3, dtype=torch.int32),
        "batch_idx": torch.zeros(3, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.2, 0.3], [0.3, 1.0, 0.4]]),
        "neighbor_matrix": torch.tensor([[2, 1, 99], [2, 0, 99], [1, 0, 99]], dtype=torch.int32),
        "num_neighbors": torch.full((3,), 2, dtype=torch.int32),
        "neighbor_matrix_shifts": torch.tensor(
            [[[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [float("nan"), 0.0, 0.0]]] * 3
        ),
    }
    inputs, _ = matrix_geometry(data, validate_inputs=True)
    expected = (
        data["positions"][data["neighbor_matrix"][:, :2]]
        - data["positions"][:, None]
        + data["neighbor_matrix_shifts"][:, :2]
    )
    torch.testing.assert_close(inputs["matrix_vectors"][:, :2], expected)
    assert inputs["matrix_vectors"][:, 2].count_nonzero() == 0


@pytest.mark.parametrize("layout", ["coo", "matrix", "independent", "optimized_coo"])
@pytest.mark.parametrize(("forces", "stress"), [(False, False), (True, False), (False, True)])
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
def test_geometry_derivative_requests_require_grad_context(
    layout, forces, stress, validate_inputs, context, enabled
) -> None:
    data = batch()
    kwargs = {}
    factory = coo_geometry
    if layout == "matrix":
        data.pop("edge_index")
        data.pop("edge_shifts")
        data["neighbor_matrix"] = torch.tensor([[1], [0]], dtype=torch.int32)
        data["num_neighbors"] = torch.ones(2, dtype=torch.int32)
        factory = matrix_geometry
    elif layout == "independent":
        inputs, _ = coo_geometry(data)
        data.pop("positions")
        data.pop("edge_shifts")
        data["edge_vectors"] = inputs["edge_vectors"]
        kwargs["mode"] = "independent_edges"
    elif layout == "optimized_coo":
        from nvalchemi_models.geometry import _coo_geometry

        factory = _coo_geometry
        kwargs.update(mode="positions", single_system=True, edge_derivatives=True)
    with context(), torch.set_grad_enabled(enabled):
        if forces or stress:
            message = (
                "Energy-derived outputs do not support torch.inference_mode"
                if context is torch.inference_mode
                else "Gradient recording is disabled"
            )
            with pytest.raises(RuntimeError, match=message):
                factory(
                    data, forces=forces, stress=stress, validate_inputs=validate_inputs, **kwargs
                )
        else:
            inputs, _ = factory(
                data, forces=False, stress=False, validate_inputs=validate_inputs, **kwargs
            )
            assert torch.isfinite(
                inputs["matrix_vectors" if layout == "matrix" else "edge_vectors"]
            ).all()
