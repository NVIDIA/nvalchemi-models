# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled public runner contracts for Cartesian and edge_vectors geometry."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import AIMNET2, MACE, SEVENNET, UMA
from tests._support.family import family_shift_key
from tests._support.family_runtime import (
    assert_batch_unchanged,
    compare_outputs,
    compare_parameter_gradients,
    raw_energy_efs,
    snapshot_batch,
)
from tests._support.family_test_data import (
    TWO_ATOM_PERIODIC,
    float32_geometry_batch,
    float64_geometry_batch,
    mixed_geometry_batch,
)
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS

_CARTESIAN_TRAINING_CASES = (
    pytest.param(MACE, "energy", frozenset(), id="mace-energy"),
    pytest.param(MACE, "forces", frozenset({"energy_head.bias"}), id="mace-forces"),
    pytest.param(SEVENNET, "energy", frozenset(), id="sevennet-energy"),
    pytest.param(SEVENNET, "forces", frozenset(), id="sevennet-forces"),
    pytest.param(UMA, "energy", frozenset(), id="uma-energy"),
    pytest.param(
        UMA,
        "forces",
        frozenset({"energy_readout.energy_block.4.bias"}),
        id="uma-forces",
    ),
)
_GEOMETRY_SCHEDULE = (
    pytest.param(
        UMA,
        "cartesian_shifts",
        False,
        None,
        None,
        id="uma-cartesian-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        UMA,
        "cartesian_shifts",
        True,
        None,
        None,
        id="uma-cartesian-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        AIMNET2,
        "cartesian_shifts",
        False,
        None,
        None,
        id="aimnet2-cartesian-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        AIMNET2,
        "cartesian_shifts",
        True,
        None,
        None,
        id="aimnet2-cartesian-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        MACE,
        "cartesian_shifts",
        False,
        1e-5,
        1.3e-6,
        id="mace-cartesian-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        MACE,
        "cartesian_shifts",
        True,
        1e-5,
        1.3e-6,
        id="mace-cartesian-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        MACE,
        "edge_vectors",
        False,
        1e-5,
        1.3e-6,
        id="mace-edge-vectors-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        MACE,
        "edge_vectors",
        True,
        1e-5,
        1.3e-6,
        id="mace-edge-vectors-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET,
        "cartesian_shifts",
        False,
        None,
        None,
        id="sevennet-cartesian-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET,
        "cartesian_shifts",
        True,
        None,
        None,
        id="sevennet-cartesian-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET,
        "edge_vectors",
        False,
        None,
        None,
        id="sevennet-edge-vectors-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET,
        "edge_vectors",
        True,
        None,
        None,
        id="sevennet-edge-vectors-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        UMA,
        "edge_vectors",
        False,
        None,
        None,
        id="uma-edge-vectors-predictor-derivatives-outside",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        UMA,
        "edge_vectors",
        True,
        None,
        None,
        id="uma-edge-vectors-predictor-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
)
_TRAINING_GEOMETRY_SCHEDULE = (
    pytest.param(
        UMA,
        "cartesian_shifts",
        None,
        None,
        id="uma-cartesian-training",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        UMA,
        "edge_vectors",
        None,
        None,
        id="uma-edge-vectors-training",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        AIMNET2,
        "cartesian_shifts",
        None,
        None,
        id="aimnet2-cartesian-training",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        MACE,
        "cartesian_shifts",
        1e-5,
        1.3e-6,
        id="mace-cartesian-training",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        MACE,
        "edge_vectors",
        1e-5,
        1.3e-6,
        id="mace-edge-vectors-training",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET,
        "cartesian_shifts",
        None,
        None,
        id="sevennet-cartesian-training",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET,
        "edge_vectors",
        None,
        None,
        id="sevennet-edge-vectors-training",
        marks=pytest.mark.slow,
    ),
)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    ("case", "geometry_input_mode", "compile_derivatives", "energy_atol", "energy_rtol"),
    _GEOMETRY_SCHEDULE,
)
def test_factory_geometry_precision_variants_reuse_compiled_predictor(
    case,
    geometry_input_mode: str,
    compile_derivatives: bool,
    energy_atol: float | None,
    energy_rtol: float | None,
) -> None:
    device = torch.device("cuda")
    batch = case.encode(PERIODIC_THREE_SYSTEMS, device, geometry_input_mode)
    lattice_batch = case.encode(PERIODIC_THREE_SYSTEMS, device, "lattice_shifts")
    factory_seed = float64_geometry_batch(batch)
    factory_snapshot = snapshot_batch(factory_seed)
    request = PotentialRequest(
        ("energy", "forces", "stress") if "cell" in batch else ("energy", "forces")
    )
    model = case.make_model(device, validate_inputs=True).eval()
    predictor = model.make_predictor(factory_seed, request, compile_derivatives=compile_derivatives)
    assert_batch_unchanged(factory_seed, factory_snapshot)

    expected = raw_energy_efs(
        case,
        model,
        lattice_batch if geometry_input_mode == "edge_vectors" else batch,
        create_graph=False,
    )
    with torch.no_grad():
        actual = predictor(batch)
    compare_outputs(actual, expected, energy_atol=energy_atol, energy_rtol=energy_rtol)

    for mixed in (mixed_geometry_batch(batch), float64_geometry_batch(batch)):
        mixed_snapshot = snapshot_batch(mixed)
        mixed_reference = float32_geometry_batch(mixed)
        with torch.no_grad():
            expected_mixed = predictor(mixed_reference)
            actual_mixed = predictor(mixed)
        compare_outputs(
            actual_mixed,
            expected_mixed,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
        assert all(
            not value.requires_grad and value.grad_fn is None for value in actual_mixed.values()
        )
        assert actual_mixed["forces"].dtype is torch.float32
        if "stress" in actual_mixed:
            assert actual_mixed["stress"].dtype is torch.float32
        assert_batch_unchanged(mixed, mixed_snapshot)
    assert_batch_unchanged(factory_seed, factory_snapshot)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    ("case", "energy_atol", "energy_rtol"),
    ((MACE, 1e-5, 1.3e-6), (UMA, None, None)),
    ids=("mace", "uma"),
)
@pytest.mark.parametrize("compile_derivatives", (True,), ids=("derivatives-compiled",))
def test_fixed_edge_vector_predictor_returns_efs_with_optional_distances(
    case,
    energy_atol: float | None,
    energy_rtol: float | None,
    compile_derivatives: bool,
) -> None:
    device = torch.device("cuda")
    model = case.make_model(device, validate_inputs=True).eval()
    lattice_batch = case.encode(PERIODIC_THREE_SYSTEMS, device, "lattice_shifts")
    edge_vectors = case.encode(PERIODIC_THREE_SYSTEMS, device, "edge_vectors")
    if case is MACE:
        assert "edge_distances" not in edge_vectors
        omitted_distances = edge_vectors
        supplied_distances = edge_vectors
    else:
        edge_vectors["edge_vectors"] = edge_vectors["edge_vectors"].detach().requires_grad_()
        omitted_distances = {
            name: value for name, value in edge_vectors.items() if name != "edge_distances"
        }
        supplied_distances = {
            **omitted_distances,
            "edge_distances": torch.linalg.vector_norm(edge_vectors["edge_vectors"], dim=-1),
        }
    request = PotentialRequest(("energy", "forces", "stress"))
    compiled_predictor = model.make_predictor(
        omitted_distances, request, compile_derivatives=compile_derivatives
    )
    if case is MACE:
        predictor = compiled_predictor
    else:
        with pytest.raises(ValueError, match="compile_derivatives runners do not accept supplied"):
            model.make_predictor(
                supplied_distances, request, compile_derivatives=compile_derivatives
            )
        predictor = model.make_predictor(supplied_distances, request)
    expected = raw_energy_efs(case, model, lattice_batch, create_graph=False)
    with torch.no_grad():
        supplied = predictor(supplied_distances)
        omitted = predictor(omitted_distances)
        compiled_omitted = compiled_predictor(omitted_distances)
    compare_outputs(supplied, expected, energy_atol=energy_atol, energy_rtol=energy_rtol)
    compare_outputs(omitted, supplied)
    compare_outputs(compiled_omitted, expected, energy_atol=energy_atol, energy_rtol=energy_rtol)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("case", (MACE, SEVENNET, UMA), ids=("mace", "sevennet", "uma"))
def test_cartesian_graph_predictor_accepts_no_cell_energy_and_force_requests(
    case,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(5)
    model = case.make_model(device, validate_inputs=True).eval()
    batch = case.encode(TWO_ATOM_PERIODIC, device, "cartesian_shifts")
    shift_key = family_shift_key(case)
    batch[shift_key] = torch.tensor(
        [[0.1, -0.05, 0.0], [-0.1, 0.05, 0.0]],
        dtype=batch["positions"].dtype,
        device=device,
    )
    expected = raw_energy_efs(case, model, batch, create_graph=False)
    request = PotentialRequest(("energy", "forces"))
    predictor = model.make_predictor(batch, request)
    with torch.no_grad():
        outputs = predictor(batch)
    compare_outputs(outputs, expected)
    zero_shifts = dict(batch)
    shift_key = family_shift_key(case)
    zero_shifts[shift_key] = torch.zeros_like(batch[shift_key])
    omitted_shifts = {name: value for name, value in zero_shifts.items() if name != shift_key}
    with torch.no_grad():
        zero_outputs = predictor(zero_shifts)
        omitted_outputs = predictor(omitted_shifts)
    compare_outputs(omitted_outputs, zero_outputs)

    energy_predictor = model.make_predictor(batch, PotentialRequest(("energy",)))
    with torch.no_grad():
        energy_only = energy_predictor(batch)
        zero_energy_only = energy_predictor(zero_shifts)
    assert tuple(energy_only) == ("energy",)
    torch.testing.assert_close(energy_only["energy"], outputs["energy"])

    edge_index = (
        zero_shifts["edge_index"].to(torch.long)
        if "edge_index" in zero_shifts
        else zero_shifts["neighbor_list"].mT.to(torch.long)
    )
    edge_vectors = (
        zero_shifts["positions"].index_select(0, edge_index[1])
        - zero_shifts["positions"].index_select(0, edge_index[0])
        + zero_shifts[shift_key].to(zero_shifts["positions"].dtype)
    )
    edge_vectors_without_cell = {
        name: value for name, value in zero_shifts.items() if name not in ("cell", shift_key)
    }
    edge_vectors_without_cell.pop("positions")
    edge_vectors_without_cell["edge_vectors"] = edge_vectors
    edge_vectors_without_cell["edge_distances"] = torch.linalg.vector_norm(edge_vectors, dim=-1)
    edge_vectors_energy = model.make_predictor(
        edge_vectors_without_cell, PotentialRequest(("energy",))
    )
    with torch.no_grad():
        edge_vectors_only = edge_vectors_energy(edge_vectors_without_cell)
    torch.testing.assert_close(edge_vectors_only["energy"], zero_energy_only["energy"])


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    ("case", "output_name", "allow_materialized_zero"), _CARTESIAN_TRAINING_CASES
)
def test_cartesian_graph_training_selects_no_cell_energy_or_force(
    case, output_name: str, allow_materialized_zero: frozenset[str]
) -> None:
    device = torch.device("cuda")
    batch = case.encode(TWO_ATOM_PERIODIC, device, "cartesian_shifts")
    model = case.make_model(device, validate_inputs=True).eval()
    modes = tuple(module.training for module in model.modules())
    trainability = tuple(parameter.requires_grad for parameter in model.parameters())
    request = PotentialRequest((output_name,))
    runner = model.make_training_runner(batch, request)
    outputs = runner(batch)
    assert tuple(outputs) == (output_name,)
    expected = raw_energy_efs(case, model, batch, create_graph=True)
    if output_name == "forces":
        torch.testing.assert_close(
            outputs[output_name], expected[output_name], rtol=1e-3, atol=1e-5
        )
    else:
        torch.testing.assert_close(outputs[output_name], expected[output_name])
    assert outputs[output_name].requires_grad
    loss_scale = expected[output_name].detach().square().mean().clamp_min(1e-20)
    mace_energy_gradient = case is MACE and output_name == "energy"
    # Keep the FP32 MACE runner/reference tolerance local to this loss check.
    actual_gradients = compare_parameter_gradients(
        model,
        outputs[output_name].square().mean() / loss_scale,
        expected[output_name].square().mean() / loss_scale,
        require_nonzero=True,
        minimum_nonzero_gradient=1e-4,
        rtol=(1e-5 if mace_energy_gradient else 1e-3 if output_name == "forces" else None),
        atol=1e-5 if mace_energy_gradient or output_name == "forces" else None,
        allow_materialized_zero=allow_materialized_zero,
    )
    assert any(gradient is not None for gradient in actual_gradients)
    model.zero_grad(set_to_none=True)
    runner(batch)[output_name].square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert modes == tuple(module.training for module in model.modules())
    assert trainability == tuple(parameter.requires_grad for parameter in model.parameters())
    model.train()
    with pytest.raises(RuntimeError, match="modes changed"):
        runner(batch)
    model.eval()


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    ("case", "geometry_input_mode", "energy_atol", "energy_rtol"), _TRAINING_GEOMETRY_SCHEDULE
)
def test_factory_geometry_precision_variants_reuse_compiled_training_runner(
    case,
    geometry_input_mode: str,
    energy_atol: float | None,
    energy_rtol: float | None,
) -> None:
    device = torch.device("cuda")
    batch = case.encode(PERIODIC_THREE_SYSTEMS, device, geometry_input_mode)
    lattice_batch = case.encode(PERIODIC_THREE_SYSTEMS, device, "lattice_shifts")
    factory_seed = float64_geometry_batch(batch)
    factory_snapshot = snapshot_batch(factory_seed)
    request = PotentialRequest(
        ("energy", "forces", "stress") if "cell" in batch else ("energy", "forces")
    )
    model = case.make_model(device, validate_inputs=True).eval()
    runner = model.make_training_runner(factory_seed, request)
    assert_batch_unchanged(factory_seed, factory_snapshot)
    expected = raw_energy_efs(
        case,
        model,
        lattice_batch if geometry_input_mode == "edge_vectors" else batch,
        create_graph=False,
    )
    actual = runner(batch)
    compare_outputs(actual, expected, energy_atol=energy_atol, energy_rtol=energy_rtol)

    for input_batch in (mixed_geometry_batch(batch), float64_geometry_batch(batch)):
        input_snapshot = snapshot_batch(input_batch)
        reference_batch = float32_geometry_batch(input_batch)
        expected_mixed = runner(reference_batch)
        actual_mixed = runner(input_batch)
        compare_outputs(
            actual_mixed,
            expected_mixed,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
        actual_loss = sum(actual_mixed[name].square().sum() for name in request.outputs)
        expected_loss = sum(expected_mixed[name].square().sum() for name in request.outputs)
        compare_parameter_gradients(
            model,
            actual_loss,
            expected_loss,
            require_nonzero=True,
        )
        assert actual_mixed["forces"].dtype is torch.float32
        if "stress" in actual_mixed:
            assert actual_mixed["stress"].dtype is torch.float32
        assert_batch_unchanged(input_batch, input_snapshot)
    assert_batch_unchanged(factory_seed, factory_snapshot)
