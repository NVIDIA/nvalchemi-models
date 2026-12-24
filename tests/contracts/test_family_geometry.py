# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw public geometry and precision contracts shared by model families."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from nvalchemi_models import runners as shared_runners
from nvalchemi_models.geometry import coo_geometry, matrix_geometry
from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import MACE, SEVENNET, UMA
from tests._support.family_runtime import (
    assert_batch_unchanged,
    compare_outputs,
    compare_parameter_gradients,
    snapshot_batch,
)
from tests._support.family_test_data import (
    family_batch,
    family_params,
    float32_geometry_batch,
    float64_geometry_batch,
    mixed_geometry_batch,
)
from tests._support.scenarios import (
    DERIVATIVE_VALUE_SCENARIO,
    PERIODIC_THREE_SYSTEMS,
    GraphScenario,
)

_UMA_TWO_ATOM_SCENARIO = GraphScenario(
    name="two_atom_periodic_unique_edge_targets",
    atomic_numbers=(1, 8),
    positions=((0.2, -0.3, 0.1), (1.1, 0.25, -0.15)),
    batch_idx=(0, 0),
    batch_ptr=(0, 2),
    edge_pairs=((0, 1), (1, 0)),
    cells=(((4.0, 0.2, 0.0), (0.0, 3.7, 0.1), (0.0, 0.0, 4.1)),),
    lattice_shifts=((1, 0, 0), (-1, 0, 0)),
    cartesian_shifts=((0.2, -0.1, 0.05), (-0.2, 0.1, -0.05)),
    edge_weights=(1.0, 1.0),
    charge=(0.0,),
    spin=(0.0,),
)

_GEOMETRY_FIELDS = frozenset(
    {
        "positions",
        "cell",
        "edge_shifts",
        "neighbor_matrix_shifts",
        "edge_vectors",
        "edge_distances",
        "matrix_vectors",
        "matrix_distances",
    }
)
_CPU_SUPPORTED_CASES = family_params("predictor", "training", cpu_only=True)


def _geometry_variants(
    case, device: torch.device, scenario=PERIODIC_THREE_SYSTEMS
) -> tuple[dict[str, torch.Tensor], ...]:
    return tuple(
        case.encode(scenario, device, geometry_mode)
        for geometry_mode in case.capabilities.geometry_modes
    )


def test_matrix_geometry_treats_out_of_range_neighbor_indices_as_padding() -> None:
    long_range_neighbors = torch.tensor([[2**32 + 1], [-(2**32)]], dtype=torch.int64)
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "neighbor_matrix": long_range_neighbors,
        "num_neighbors": torch.ones(2, dtype=torch.int32),
    }

    inputs, geometry = matrix_geometry(batch, forces=True)

    torch.testing.assert_close(inputs["neighbor_matrix"], torch.full((2, 1), 2, dtype=torch.int64))
    torch.testing.assert_close(inputs["matrix_vectors"], torch.zeros((2, 1, 3)))
    torch.testing.assert_close(batch["neighbor_matrix"], long_range_neighbors)
    assert geometry._position_target is not None
    gradient = torch.autograd.grad(inputs["matrix_vectors"].sum(), geometry._position_target)[0]
    torch.testing.assert_close(gradient, torch.zeros_like(gradient))
    with pytest.raises(ValueError, match="valid neighbor_matrix entries must lie in \\[0,N\\)"):
        matrix_geometry(batch, validate_inputs=True)


@pytest.mark.parametrize(
    "case,device",
    [
        pytest.param(MACE, "cuda", marks=pytest.mark.cuda, id="mace"),
        pytest.param(SEVENNET, "cpu", id="sevennet"),
        pytest.param(UMA, "cpu", id="uma"),
    ],
)
def test_prepared_coo_validation_checks_sources_without_sorting_destinations(
    case, device, naive_sevennet_backend: None
) -> None:
    del naive_sevennet_backend
    device = torch.device(device)
    model = case.make_model(device, validate_inputs=True)
    data = case.encode(DERIVATIVE_VALUE_SCENARIO, device, "lattice_shifts")
    inputs, _ = coo_geometry(data)
    # Reverse destinations within each source, preserving every aligned field.
    within_source = torch.tensor([1, 0, 3, 2, 5, 4], device=device)
    inputs["edge_index"] = inputs["edge_index"][:, within_source]
    inputs["edge_vectors"] = inputs["edge_vectors"][within_source]
    model.validate_prepared_inputs(inputs, check_values=True)
    reverse_sources = torch.arange(5, -1, -1, device=device)
    inputs["edge_index"] = inputs["edge_index"][:, reverse_sources]
    inputs["edge_vectors"] = inputs["edge_vectors"][reverse_sources]
    snapshot = {key: value.clone() for key, value in inputs.items()}
    with pytest.raises(ValueError, match="source.*nondecreasing"):
        model.validate_prepared_inputs(inputs, check_values=True)
    model.validate_prepared_inputs(inputs, check_values=False)
    for key, value in inputs.items():
        torch.testing.assert_close(value, snapshot[key])


def _with_geometry_precision(
    batch: dict[str, torch.Tensor], *, mixed: bool
) -> dict[str, torch.Tensor]:
    floating_index = 0
    result = dict(batch)
    for name, value in batch.items():
        if name in _GEOMETRY_FIELDS and value.is_floating_point():
            dtype = (
                (torch.float64, torch.float16, torch.bfloat16)[floating_index % 3]
                if mixed
                else torch.float64
            )
            result[name] = value.detach().to(dtype).requires_grad_(True)
            floating_index += 1
    return result


def _explicit_float32_geometry(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().float().requires_grad_(True)
        if name in _GEOMETRY_FIELDS and value.is_floating_point()
        else value
        for name, value in batch.items()
    }


def _raw_energy(case, model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return case.evaluate_energy(model, batch)


def _check_raw_geometry_precision(
    case, device: torch.device, *, scenario: GraphScenario | None = None
) -> None:
    model = case.make_model(device, validate_inputs=True)
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if scenario is None:
        scenario = (
            _UMA_TWO_ATOM_SCENARIO
            if case is UMA and device.type == "cuda"
            else PERIODIC_THREE_SYSTEMS
        )
    # Use unique edge targets and two atoms per graph for UMA's exact comparison.
    # This limits graph aggregation to two contributors while retaining nonzero
    # position, periodic-cell/shift and vector derivatives.
    for geometry_mode, variant in zip(
        case.capabilities.geometry_modes,
        _geometry_variants(case, device, scenario),
        strict=True,
    ):
        for mixed in (False, True):
            batch = _with_geometry_precision(variant, mixed=mixed)
            reference = _explicit_float32_geometry(batch)
            batch_snapshot = snapshot_batch(batch)
            geometry_names = [
                name
                for name, value in batch.items()
                if name in _GEOMETRY_FIELDS and value.is_floating_point()
            ]
            original = {name: value.detach().clone() for name, value in batch.items()}
            expected_energy = _raw_energy(case, model, reference)
            expected_gradients = torch.autograd.grad(
                expected_energy.sum(),
                (*parameters, *(reference[name] for name in geometry_names)),
                allow_unused=True,
            )
            energy = _raw_energy(case, model, batch)
            gradients = torch.autograd.grad(
                energy.sum(),
                (*parameters, *(batch[name] for name in geometry_names)),
                allow_unused=True,
            )
            assert energy.dtype == torch.float64
            torch.testing.assert_close(energy, expected_energy, rtol=0, atol=0)
            for observed, expected in zip(gradients, expected_gradients, strict=True):
                if expected is None:
                    assert observed is None
                else:
                    assert observed is not None
                    torch.testing.assert_close(
                        observed, expected.to(observed.dtype), rtol=1e-6, atol=1e-8
                    )
            if scenario is _UMA_TWO_ATOM_SCENARIO:
                geometry_gradients = gradients[len(parameters) :]
                active_geometry = {
                    name
                    for name, gradient in zip(geometry_names, geometry_gradients, strict=True)
                    if gradient is not None and torch.count_nonzero(gradient)
                }
                required_geometry = {
                    "lattice_shifts": {"positions", "cell"},
                    "cartesian_shifts": {"positions", "edge_shifts"},
                    "edge_vectors": {"edge_vectors"},
                }[geometry_mode]
                assert required_geometry <= active_geometry
            assert any(
                gradient is not None and torch.count_nonzero(gradient)
                for gradient in gradients[: len(parameters)]
            )
            for name, value in batch.items():
                assert value.dtype == original[name].dtype
                assert torch.equal(value, original[name])
            assert_batch_unchanged(batch, batch_snapshot)


def _stub_compilation_with_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CPU boundary assertions independent of compiler tracing."""

    def identity(runner: Callable[..., Any], *_args: Any, **_kwargs: Any) -> Callable[..., Any]:
        return runner

    monkeypatch.setattr(shared_runners, "create_compiled_runner", identity)
    monkeypatch.setattr(shared_runners, "compile_calculation", identity)


@pytest.mark.parametrize(
    "case",
    (SEVENNET, UMA),
    ids=lambda case: case.name,
)
def test_raw_geometry_normalizes_to_float32_with_cpu_gradient_parity(
    case, naive_sevennet_backend: None
) -> None:
    del naive_sevennet_backend
    _check_raw_geometry_precision(case, torch.device("cpu"))
    if case is UMA:
        _check_raw_geometry_precision(case, torch.device("cpu"), scenario=_UMA_TWO_ATOM_SCENARIO)


@pytest.mark.parametrize("case", (SEVENNET, UMA), ids=lambda case: case.name)
@pytest.mark.parametrize("geometry_mode", ("lattice_shifts", "cartesian_shifts", "edge_vectors"))
@pytest.mark.parametrize(
    "compile_derivatives", (False, True), ids=("derivatives-outside", "derivatives-compiled")
)
def test_graph_predictor_normalizes_factory_geometry_on_cpu(
    case,
    geometry_mode: str,
    compile_derivatives: bool,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    device = torch.device("cpu")
    batch = case.encode(PERIODIC_THREE_SYSTEMS, device, geometry_mode)
    wide = float64_geometry_batch(batch)
    mixed = mixed_geometry_batch(batch)
    request = PotentialRequest(
        ("energy", "forces", "stress") if "cell" in batch else ("energy", "forces")
    )
    model = case.make_model(device, validate_inputs=True).eval()
    if geometry_mode == "edge_vectors":
        with pytest.raises(ValueError, match="edge_vectors must use native dtype"):
            model.make_predictor(
                wide,
                request,
                compile_derivatives=compile_derivatives,
                auto_convert_inputs=True,
            )
        with pytest.raises(ValueError, match="edge_vectors must use native dtype"):
            model.make_training_runner(wide, request, auto_convert_inputs=True)
        wide = dict(batch)
        mixed = dict(batch)
    factory_seed = mixed if compile_derivatives else wide
    geometry_snapshots = {
        "wide": snapshot_batch(wide),
        "mixed": snapshot_batch(mixed),
    }
    predictor = model.make_predictor(
        factory_seed,
        request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )
    for input_name, input_batch in (("wide", wide), ("mixed", mixed)):
        assert_batch_unchanged(input_batch, geometry_snapshots[input_name])

    for input_name, input_batch in (("wide", wide), ("mixed", mixed)):
        reference = float32_geometry_batch(input_batch)
        expected = predictor(reference)
        actual = predictor(input_batch)
        compare_outputs(actual, expected)
        assert all(not value.requires_grad and value.grad_fn is None for value in actual.values())
        assert actual["forces"].dtype is torch.float32
        if "stress" in request.outputs:
            assert actual["stress"].dtype is torch.float32
        assert_batch_unchanged(input_batch, geometry_snapshots[input_name])


@pytest.mark.parametrize("case", (SEVENNET, UMA), ids=lambda case: case.name)
@pytest.mark.parametrize("geometry_mode", ("lattice_shifts", "cartesian_shifts", "edge_vectors"))
def test_graph_training_normalizes_factory_geometry_on_cpu(
    case,
    geometry_mode: str,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    device = torch.device("cpu")
    batch = case.encode(PERIODIC_THREE_SYSTEMS, device, geometry_mode)
    wide = float64_geometry_batch(batch)
    mixed = mixed_geometry_batch(batch)
    if geometry_mode == "edge_vectors":
        wide = dict(batch)
        mixed = dict(batch)
    geometry_snapshots = {
        "wide": snapshot_batch(wide),
        "mixed": snapshot_batch(mixed),
    }
    request = PotentialRequest(
        ("energy", "forces", "stress") if "cell" in batch else ("energy", "forces")
    )
    model = case.make_model(device, validate_inputs=True).eval()
    runner = model.make_training_runner(mixed, request, auto_convert_inputs=True)
    for input_name, input_batch in (("wide", wide), ("mixed", mixed)):
        assert_batch_unchanged(input_batch, geometry_snapshots[input_name])

    for input_name, input_batch in (("wide", wide), ("mixed", mixed)):
        reference_batch = float32_geometry_batch(input_batch)
        expected = runner(reference_batch)
        expected_loss = sum(expected[name].square().sum() for name in request.outputs)
        actual = runner(input_batch)
        actual_loss = sum(actual[name].square().sum() for name in request.outputs)
        compare_outputs(actual, expected)
        compare_parameter_gradients(
            model,
            actual_loss,
            expected_loss,
            require_nonzero=True,
        )
        assert actual["forces"].dtype is torch.float32
        if "stress" in request.outputs:
            assert actual["stress"].dtype is torch.float32
        assert_batch_unchanged(input_batch, geometry_snapshots[input_name])


@pytest.mark.cuda
@pytest.mark.parametrize(
    "case", family_params(autograd_derivatives=True, mark_cuda=False), ids=lambda case: case.name
)
def test_raw_geometry_normalizes_to_float32_with_cuda_gradient_parity(case) -> None:
    _check_raw_geometry_precision(case, torch.device("cuda"))


@pytest.mark.parametrize("case", _CPU_SUPPORTED_CASES, ids=lambda case: case.name)
def test_geometry_rejects_nonfloating_fields_at_cpu_boundaries(
    case, monkeypatch: pytest.MonkeyPatch, naive_sevennet_backend: None
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    model = case.make_model(torch.device("cpu"))
    for variant in _geometry_variants(case, torch.device("cpu")):
        for name, value in variant.items():
            if name not in _GEOMETRY_FIELDS or not value.is_floating_point():
                continue
            for dtype in (torch.int32, torch.complex64):
                invalid = {**variant, name: value.to(dtype)}
                message = (
                    "floating|require cell|native dtype"
                    if name in {"edge_shifts", "neighbor_matrix_shifts"} and "cell" not in variant
                    else "floating|native dtype"
                )
                with pytest.raises(ValueError, match=message):
                    _raw_energy(case, model, invalid)
                with pytest.raises(ValueError, match=message):
                    model.make_predictor(
                        invalid,
                        PotentialRequest(("energy",)),
                        auto_convert_inputs=True,
                    )
                with pytest.raises(ValueError, match=message):
                    model.make_training_runner(
                        invalid,
                        PotentialRequest(("energy",)),
                        auto_convert_inputs=True,
                    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "case", family_params(autograd_derivatives=True, mark_cuda=False), ids=lambda case: case.name
)
def test_model_keeps_neural_state_float32_and_preflights_direct_casts(case) -> None:
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = case.make_model(torch.device("cuda"))
    finally:
        torch.set_default_dtype(previous_dtype)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    batch = family_batch(case, torch.device("cuda"))
    batch["positions"].requires_grad_(True)
    energy = case.evaluate_energy(model, batch)
    forces = -torch.autograd.grad(energy.sum(), batch["positions"])[0]
    assert energy.dtype == torch.float64
    assert forces.dtype == torch.float32
    assert torch.isfinite(energy).all() and torch.isfinite(forces).all()
    model.register_buffer("precision_bool", torch.tensor([True], device="cuda"))
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    parameters = dict(model.named_parameters())
    gradients = {name: parameter.grad for name, parameter in parameters.items()}
    buffers = dict(model.named_buffers())
    values = {name: value.clone() for name, value in (*parameters.items(), *buffers.items())}
    for transform in (
        model.double,
        model.half,
        model.bfloat16,
        lambda: model.to(dtype=torch.float64),
        lambda: model.type(torch.float32),
        lambda: model._apply(
            lambda tensor: tensor.to(torch.int64) if tensor.dtype == torch.int32 else tensor
        ),
        lambda: model._apply(
            lambda tensor: tensor.to(torch.int32) if tensor.dtype == torch.bool else tensor
        ),
    ):
        with pytest.raises(ValueError, match="float32 neural state"):
            transform()
        for name, parameter in model.named_parameters():
            assert parameter is parameters[name]
            assert parameter.grad is gradients[name]
            torch.testing.assert_close(parameter, values[name])
            torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))
        for name, value in model.named_buffers():
            assert value is buffers[name]
            assert value.dtype == values[name].dtype
            torch.testing.assert_close(value, values[name])
    for transform in (model.float, model.cpu, model.cuda):
        assert transform() is model
        for name, parameter in model.named_parameters():
            assert parameter is parameters[name]
            torch.testing.assert_close(parameter.cpu(), values[name].cpu())
            torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))
        for name, value in model.named_buffers():
            assert value.dtype == values[name].dtype
            torch.testing.assert_close(value.cpu(), values[name].cpu())


def test_uma_cpu_construction_preserves_float32_parameters_with_float64_default() -> None:
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = UMA.make_model(torch.device("cpu"))
    finally:
        torch.set_default_dtype(previous_dtype)
    assert all(parameter.dtype is torch.float32 for parameter in model.parameters())
