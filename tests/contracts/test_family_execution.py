# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public factory and output contracts shared by the current families."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from nvalchemi_models import compilation as shared_compilation
from nvalchemi_models import runners as shared_runners
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models import NativeModel
from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import AIMNET2, FAMILY_CASES, MACE, SEVENNET, UMA
from tests._support.family import FamilyCase, family_index_key, family_shift_key
from tests._support.family_test_data import (
    THREE_SYSTEMS_WITH_EMPTY_MIDDLE,
    family_batch,
    family_params,
)

_PUBLIC_BOUNDARY_CASES = family_params("predictor", "training")
_TRAINING_BOUNDARY_CASES = family_params("training")
_PREDICTOR_BOUNDARY_CASES = family_params("predictor")
_DERIVATIVE_BOUNDARY_CASES = family_params("predictor", autograd_derivatives=True)
_NEIGHBOR_BOUNDARY_CASES = family_params("predictor", neighbor_inputs=True)
_ENERGY_INFERENCE_CASES = (
    pytest.param(AIMNET2, torch.device("cuda"), marks=pytest.mark.cuda, id="aimnet2"),
    pytest.param(MACE, torch.device("cuda"), marks=pytest.mark.cuda, id="mace"),
    pytest.param(SEVENNET, torch.device("cpu"), id="sevennet"),
    pytest.param(UMA, torch.device("cpu"), id="uma"),
)
_CPU_GRAPH_CASES = tuple(
    family
    for family in FAMILY_CASES
    if family.capabilities.layout == "coo" and family.capabilities.supports_cpu_construction
)


def _public_device(family: FamilyCase) -> torch.device:
    return torch.device("cpu" if family.capabilities.supports_cpu_construction else "cuda")


def _stub_compilation_with_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep public mode-diagnostic checks independent of compiler tracing."""

    def identity(runner: Callable[..., Any], *_args: Any, **_kwargs: Any) -> Callable[..., Any]:
        return runner

    monkeypatch.setattr(shared_runners, "create_compiled_runner", identity)
    monkeypatch.setattr(
        shared_compilation,
        "compile_calculation",
        lambda calculation, *_args, **_kwargs: calculation,
    )
    monkeypatch.setattr(
        shared_runners,
        "compile_calculation",
        lambda calculation, *_args, **_kwargs: calculation,
    )


@pytest.mark.parametrize("family", _TRAINING_BOUNDARY_CASES, ids=lambda family: family.name)
def test_all_training_requests_reject_inference_mode(
    family: FamilyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_compilation_with_identity(monkeypatch)
    device = _public_device(family)
    batch = family_batch(family, device)
    model = family.make_model(device).train()
    runner = model.make_training_runner(batch, PotentialRequest(("energy",)))

    with torch.inference_mode():
        for output in ("energy", "forces", "stress"):
            with pytest.raises(RuntimeError):
                model.make_training_runner(batch, PotentialRequest((output,)))
        with pytest.raises(RuntimeError):
            runner(batch)


@pytest.mark.parametrize(("family", "device"), _ENERGY_INFERENCE_CASES)
def test_energy_predictor_runs_inside_inference_mode(
    family: FamilyCase,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    """Exercise the public inference allowance with compiler creation stubbed out."""
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    batch = family_batch(family, device)
    model = family.make_model(device).eval()
    expected = family.evaluate_energy(model, batch).reshape(-1, 1)
    predictor = model.make_predictor(batch, PotentialRequest(("energy",)))

    with torch.inference_mode():
        outputs = predictor(batch)

    assert tuple(outputs) == ("energy",)
    assert outputs["energy"].shape == expected.shape
    assert not outputs["energy"].requires_grad
    assert outputs["energy"].grad_fn is None
    torch.testing.assert_close(outputs["energy"], expected)


@pytest.mark.parametrize("family", _DERIVATIVE_BOUNDARY_CASES, ids=lambda family: family.name)
@pytest.mark.parametrize("output_name", ("forces", "stress"))
def test_all_families_reject_derivative_prediction_in_inference_mode(
    family: FamilyCase, output_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the public derivative boundary without exercising compilation."""
    _stub_compilation_with_identity(monkeypatch)
    device = _public_device(family)
    batch = family_batch(family, device)
    model = family.make_model(device).eval()
    request = PotentialRequest((output_name,))
    predictor = model.make_predictor(batch, request)

    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="inference_mode"):
            model.make_predictor(batch, request)
        with pytest.raises(RuntimeError, match="inference_mode"):
            predictor(batch)


def test_compiled_runner_checks_each_batch_before_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    """Enabled value diagnostics inspect real inputs outside symbolic capture."""
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    monkeypatch.setattr(
        shared_runners,
        "compile_calculation",
        lambda *_args, **_kwargs: lambda _batch: {},
    )
    batch = family_batch(SEVENNET, torch.device("cpu"))
    model = SEVENNET.make_model(torch.device("cpu"), validate_inputs=True).eval()
    predictor = model.make_predictor(
        batch,
        PotentialRequest(("forces",)),
        compile_derivatives=True,
    )
    invalid = dict(batch)
    invalid["edge_index"] = batch["edge_index"].clone()
    invalid["edge_index"][0, 0] = -1

    with pytest.raises(ValueError, match="edge_index contains out-of-range atoms"):
        predictor(invalid)


@pytest.mark.parametrize("family", _PUBLIC_BOUNDARY_CASES, ids=lambda family: family.name)
def test_all_families_validate_typed_output_requests(family: FamilyCase) -> None:
    device = _public_device(family)
    batch = family_batch(family, device)
    model = family.make_model(device).eval()

    with pytest.raises(TypeError, match="PotentialRequest"):
        model.make_predictor(batch, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support"):
        model.make_predictor(batch, PotentialRequest(("dipole",)))
    with pytest.raises(TypeError):
        model.make_training_runner(batch)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="PotentialRequest"):
        model.make_training_runner(batch, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support"):
        model.make_training_runner(batch, PotentialRequest(("dipole",)))


@pytest.mark.cuda
@pytest.mark.parametrize("family", _PREDICTOR_BOUNDARY_CASES, ids=lambda family: family.name)
@pytest.mark.parametrize("supply_batch_ptr", (True, False))
@pytest.mark.parametrize("supply_num_systems", (True, False))
def test_execution_batch_ptr_and_num_systems_are_optional(
    family: FamilyCase, supply_batch_ptr: bool, supply_num_systems: bool
) -> None:
    device = torch.device("cuda")
    batch = family_batch(family, device, scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE)
    model = family.make_model(device).eval()
    full_ptr = batch.pop("batch_ptr")

    with torch.no_grad():
        optional: dict[str, object] = {}
        if supply_batch_ptr:
            optional["batch_ptr"] = full_ptr
        if supply_num_systems:
            optional["num_systems"] = 3
        example = {**batch, "batch_ptr": full_ptr}
        predictor = model.make_predictor(example, PotentialRequest(("energy",)))
        expected = predictor({**batch, "batch_ptr": full_ptr, "num_systems": 3})
        observed = predictor({**batch, **optional})
        torch.testing.assert_close(observed["energy"], expected["energy"])


@pytest.mark.cuda
def test_aimnet2_prepared_forward_returns_named_mapping_outputs() -> None:
    device = torch.device("cuda")
    family = AIMNET2
    batch = family_batch(family, device)
    model = family.make_model(device).eval()
    inputs, _geometry = matrix_geometry(batch, validate_inputs=True)

    with torch.no_grad():
        outputs = model(inputs)
    with pytest.raises(TypeError):
        model(**batch)

    assert tuple(outputs) == ("energy", "atomic_energies", "charges", "spin_charges")
    assert tuple(value.shape for value in outputs.values()) == ((1, 1), (2,), (2,), (2,))


def _assert_predictor_rejects(
    model: NativeModel,
    batch: dict[str, torch.Tensor],
    request: PotentialRequest,
) -> None:
    try:
        predictor = model.make_predictor(batch, request)
    except (KeyError, ValueError):
        return

    with torch.no_grad(), pytest.raises((KeyError, ValueError)):
        predictor(batch)


@pytest.mark.parametrize("family", _NEIGHBOR_BOUNDARY_CASES, ids=lambda family: family.name)
def test_predictor_rejects_conflicting_geometry_and_stress_without_cell(
    family: FamilyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_compilation_with_identity(monkeypatch)
    device = _public_device(family)
    batch = family_batch(family, device)
    model = family.make_model(device).eval()

    if family.capabilities.layout == "matrix":
        conflicting_geometry = {
            **batch,
            "neighbor_matrix_shifts": batch["neighbor_matrix_shifts"].to(
                dtype=batch["positions"].dtype
            ),
        }
    else:
        edge_key = family_index_key(family)
        edge_count = batch[edge_key].shape[1]
        conflicting_geometry = {
            **batch,
            "edge_vectors": torch.zeros(
                (edge_count, 3), dtype=batch["positions"].dtype, device=device
            ),
        }
    _assert_predictor_rejects(model, conflicting_geometry, PotentialRequest(("energy",)))

    nonperiodic = {key: value for key, value in batch.items() if key != "cell"}
    shift_name = (
        "neighbor_matrix_shifts"
        if (family.capabilities.layout == "matrix")
        else family_shift_key(family)
    )
    nonperiodic[shift_name] = torch.zeros_like(batch[shift_name], dtype=batch["positions"].dtype)
    _assert_predictor_rejects(model, nonperiodic, PotentialRequest(("stress",)))

    if not (family.capabilities.layout == "matrix"):
        precomputed_without_cell = {
            key: value
            for key, value in batch.items()
            if key not in ("cell", shift_name, "positions")
        }
        edge_count = batch[family_index_key(family)].shape[1]
        precomputed_without_cell["edge_vectors"] = torch.zeros(
            (edge_count, 3),
            dtype=batch["positions"].dtype,
            device=device,
        )
        _assert_predictor_rejects(model, precomputed_without_cell, PotentialRequest(("stress",)))


@pytest.mark.cuda
def test_sevennet_predictor_rejects_cuda_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_compilation_with_identity(monkeypatch)
    device = torch.device("cuda", torch.cuda.current_device())
    batch = family_batch(SEVENNET, device)
    model = SEVENNET.make_model(device).eval()
    predictor = model.make_predictor(batch, PotentialRequest(("energy",)))

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        with pytest.raises(RuntimeError, match="CUDA autocast is unsupported"):
            predictor(batch)


@pytest.mark.parametrize("family", _CPU_GRAPH_CASES, ids=lambda family: family.name)
@pytest.mark.parametrize("validate_inputs", (False, True))
def test_shared_predictor_accepts_geometry_variants_and_guards_module_modes(
    family: FamilyCase,
    validate_inputs: bool,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    batch = family_batch(family, torch.device("cpu"))
    model = family.make_model(torch.device("cpu"), validate_inputs=validate_inputs).eval()
    predictor = model.make_predictor(batch, PotentialRequest())
    cartesian_batch = dict(batch)
    cartesian_batch.pop("cell")
    shift_name = family_shift_key(family)
    cartesian_batch[shift_name] = cartesian_batch[shift_name].to(
        dtype=cartesian_batch["positions"].dtype
    )
    assert predictor(cartesian_batch)["energy"].shape == (1, 1)

    model.train()
    with pytest.raises(RuntimeError, match="module modes changed"):
        predictor(batch)

    model.eval()
    child = next(module for module in model.modules() if module is not model)
    child.train()
    with pytest.raises(RuntimeError, match="module modes changed"):
        predictor(batch)


@pytest.mark.parametrize("family", _CPU_GRAPH_CASES, ids=lambda family: family.name)
@pytest.mark.parametrize("validate_inputs", (False, True))
def test_shared_training_runner_accepts_geometry_variants_and_guards_module_modes(
    family: FamilyCase,
    validate_inputs: bool,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    batch = family_batch(family, torch.device("cpu"))
    model = family.make_model(torch.device("cpu"), validate_inputs=validate_inputs).eval()
    runner = model.make_training_runner(batch, PotentialRequest())
    cartesian_batch = dict(batch)
    cartesian_batch.pop("cell")
    shift_name = family_shift_key(family)
    cartesian_batch[shift_name] = cartesian_batch[shift_name].to(
        dtype=cartesian_batch["positions"].dtype
    )
    assert runner(cartesian_batch)["energy"].shape == (1, 1)

    model.train()
    with pytest.raises(RuntimeError, match="module modes changed"):
        runner(batch)

    model.eval()
    child = next(module for module in model.modules() if module is not model)
    child.train()
    with pytest.raises(RuntimeError, match="module modes changed"):
        runner(batch)


@pytest.mark.parametrize("factory", ("predictor", "training"))
@pytest.mark.parametrize("validate_inputs", (False, True))
def test_uma_precision_diagnostics_and_captured_state_metadata_guard(
    factory: str,
    validate_inputs: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checked graph adapters reject invalid UMA state at preparation and call time."""
    _stub_compilation_with_identity(monkeypatch)
    device = torch.device("cpu")
    batch = family_batch(UMA, device)

    def make_callable(model: NativeModel):
        if factory == "predictor":
            return model.make_predictor(batch, PotentialRequest(("energy",)))
        return model.make_training_runner(batch, PotentialRequest(("energy",)))

    invalid_model = UMA.make_model(device, validate_inputs=validate_inputs).eval()
    invalid_model.energy_head.graph_offset = invalid_model.energy_head.graph_offset.float()
    if validate_inputs:
        with pytest.raises(TypeError, match="graph_offset.*float64"):
            make_callable(invalid_model)

        checked_model = UMA.make_model(device, validate_inputs=True).eval()
        checked_callable = make_callable(checked_model)
        checked_model.energy_head.graph_offset = checked_model.energy_head.graph_offset.float()
        with pytest.raises(
            RuntimeError, match="state structure, metadata, or trainability changed"
        ):
            checked_callable(batch)
    else:
        unchecked_callable = make_callable(invalid_model)
        output = unchecked_callable(batch)["energy"]
        assert output.shape == (batch["batch_ptr"].shape[0] - 1, 1)
        assert torch.isfinite(output).all()
