# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public family input-boundary checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models import compilation as shared_compilation
from nvalchemi_models import runners as shared_runners
from nvalchemi_models._runtime import graph_runtime
from nvalchemi_models.models import NativeModel
from nvalchemi_models.potentials import PotentialRequest
from tests._support.assertions import (
    assert_gradients_are_meaningful,
    assert_gradients_close,
    assert_outputs_close,
    parameter_gradients,
)
from tests._support.families import AIMNET2, MACE, SEVENNET, UMA
from tests._support.family import FamilyCase, family_index_key, family_shift_key
from tests._support.family_test_data import (
    THREE_SYSTEMS_WITH_EMPTY_MIDDLE,
    family_batch,
    family_params,
)

# Every boundary test builds both shared runner conveniences.
_PUBLIC_BOUNDARY_CASES = family_params("predictor", "training")
_CPU_BOUNDARY_CASES = family_params("predictor", "training", cpu_only=True)
_CPU_NEIGHBOR_BOUNDARY_CASES = family_params(
    "predictor", "training", neighbor_inputs=True, cpu_only=True
)


def _stub_factory_compilation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep boundary checks independent of model tracing and kernel execution."""

    def unused_runner(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("invalid batch reached compiled execution")

    def identity(calculation: Any, *_args: Any, **_kwargs: Any) -> Any:
        return calculation

    monkeypatch.setattr(shared_runners, "create_compiled_runner", unused_runner)
    monkeypatch.setattr(shared_runners, "create_compiled_runner", identity)
    monkeypatch.setattr(shared_compilation, "compile_calculation", identity)
    monkeypatch.setattr(shared_runners, "compile_calculation", identity)


def _make_boundary_runner(
    model: NativeModel, batch: dict[str, Any], factory_kind: str
) -> Callable[[Any], Mapping[str, torch.Tensor]]:
    request = PotentialRequest(("energy", "forces"))
    if factory_kind == "training":
        return model.make_training_runner(batch, request)
    return model.make_predictor(
        batch, request, compile_derivatives=factory_kind == "compiled_predictor"
    )


@pytest.mark.parametrize(
    "family",
    _PUBLIC_BOUNDARY_CASES,
    ids=lambda family: family.name,
)
@pytest.mark.parametrize(
    "factory_kind",
    ("predictor", "compiled_predictor", "training"),
    ids=("predictor-derivatives-outside", "predictor-derivatives-compiled", "training"),
)
@pytest.mark.parametrize("sizing", ("batch_ptr", "num_systems"))
def test_default_factories_skip_value_reads_with_explicit_system_sizing(
    family: FamilyCase, factory_kind: str, sizing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("default factory extracted a diagnostic tensor scalar")
            return func(*args, **(kwargs or {}))

    device = torch.device("cpu" if family.capabilities.supports_cpu_construction else "cuda")
    model = family.make_model(device).eval()
    batch: dict[str, Any] = family_batch(family, device)
    if sizing == "num_systems":
        batch.pop("batch_ptr")
        batch["num_systems"] = 1
    _stub_factory_compilation(monkeypatch)

    with RejectScalarExtraction():
        runner = _make_boundary_runner(model, batch, factory_kind)
        malformed = {**batch, "batch_ptr": torch.tensor([[0, 2]], dtype=torch.int32, device=device)}
        with pytest.raises(ValueError, match="batch_ptr"):
            _make_boundary_runner(model, malformed, factory_kind)
        with pytest.raises(ValueError, match="batch_ptr"):
            runner(malformed)


@pytest.mark.parametrize(
    "family",
    _PUBLIC_BOUNDARY_CASES,
    ids=lambda family: family.name,
)
@pytest.mark.parametrize(
    "factory_kind",
    ("predictor", "compiled_predictor", "training"),
    ids=("predictor-derivatives-outside", "predictor-derivatives-compiled", "training"),
)
def test_checked_factories_reject_invalid_pointer_values(
    family: FamilyCase, factory_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cpu" if family.capabilities.supports_cpu_construction else "cuda")
    model = family.make_model(device, validate_inputs=True).eval()
    batch = family_batch(family, device)
    invalid = {**batch, "batch_ptr": torch.tensor([1, 2], dtype=torch.int32, device=device)}
    _stub_factory_compilation(monkeypatch)

    with pytest.raises(ValueError, match="batch_ptr"):
        _make_boundary_runner(model, invalid, factory_kind)
    runner = _make_boundary_runner(model, batch, factory_kind)
    with pytest.raises(ValueError, match="batch_ptr"):
        runner(invalid)


def _stub_compilation_with_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real public boundaries and eager model calls without tracing."""

    def identity(runner: Callable[..., Any], *_args: Any, **_kwargs: Any) -> Callable[..., Any]:
        return runner

    monkeypatch.setattr(shared_runners, "create_compiled_runner", identity)
    monkeypatch.setattr(shared_runners, "compile_calculation", identity)


def _graph_index_variant(
    family: FamilyCase,
    batch: dict[str, torch.Tensor],
    *,
    neighbor_dtype: torch.dtype,
    batch_dtype: torch.dtype,
    pointer_dtype: torch.dtype,
    sizing: str,
) -> dict[str, torch.Tensor | int]:
    """Build one public mixed-width graph batch without changing its values."""

    variant: dict[str, torch.Tensor | int] = dict(batch)
    neighbor_name = (
        "neighbor_matrix" if family.capabilities.layout == "matrix" else family_index_key(family)
    )
    variant[neighbor_name] = batch[neighbor_name].to(dtype=neighbor_dtype)
    variant["batch_idx"] = batch["batch_idx"].to(dtype=batch_dtype)
    if sizing == "batch_ptr":
        variant["batch_ptr"] = batch["batch_ptr"].to(dtype=pointer_dtype)
    else:
        variant.pop("batch_ptr")
        if sizing == "num_systems":
            variant["num_systems"] = 3
        elif sizing != "inferred":
            raise AssertionError("unknown graph sizing mode")
    return variant


def _graph_boundary_dtype_cases(
    family: FamilyCase, device: torch.device
) -> tuple[
    dict[str, torch.Tensor],
    tuple[dict[str, torch.Tensor], ...],
    tuple[dict[str, torch.Tensor], ...],
]:
    """Return the int32 baseline and four wide/mixed public index variants."""
    batch = family_batch(family, device, scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE)
    assert batch["cell"].shape == (3, 3, 3)
    if family.capabilities.layout == "matrix":
        assert batch["neighbor_matrix_shifts"].dtype == torch.int32
    else:
        assert batch[family_shift_key(family)].dtype == torch.int32
    variants = (
        _graph_index_variant(
            family,
            batch,
            neighbor_dtype=torch.int64,
            batch_dtype=torch.int64,
            pointer_dtype=torch.int64,
            sizing="batch_ptr",
        ),
        _graph_index_variant(
            family,
            batch,
            neighbor_dtype=torch.int64,
            batch_dtype=torch.int32,
            pointer_dtype=torch.int64,
            sizing="batch_ptr",
        ),
        _graph_index_variant(
            family,
            batch,
            neighbor_dtype=torch.int32,
            batch_dtype=torch.int64,
            pointer_dtype=torch.int32,
            sizing="num_systems",
        ),
        _graph_index_variant(
            family,
            batch,
            neighbor_dtype=torch.int64,
            batch_dtype=torch.int64,
            pointer_dtype=torch.int32,
            sizing="inferred",
        ),
    )

    graph_fields = (
        "neighbor_matrix" if family.capabilities.layout == "matrix" else family_index_key(family),
        "batch_idx",
        "batch_ptr",
    )
    preserved_variants = tuple(
        {
            name: value.clone()
            for name in graph_fields
            if isinstance((value := variant.get(name)), torch.Tensor)
        }
        for variant in variants
    )
    return batch, variants, preserved_variants


def _exercise_graph_boundary_predictor_dtype_parity(
    family: FamilyCase,
    *,
    device: torch.device,
    compile_derivatives: bool,
) -> None:
    """Check public predictor boundaries against int32 graph inputs."""

    batch, variants, preserved_variants = _graph_boundary_dtype_cases(family, device)
    model = family.make_model(device).eval()
    inference_request = PotentialRequest(("energy", "forces"))
    predictor = model.make_predictor(
        variants[0],
        inference_request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )
    expected = predictor(batch)
    for variant in variants:
        assert_outputs_close(predictor(variant), expected)
    for variant, preserved in zip(variants, preserved_variants, strict=True):
        for name, original in preserved.items():
            torch.testing.assert_close(variant[name], original)


def _exercise_graph_boundary_training_dtype_parity(
    family: FamilyCase, *, device: torch.device
) -> None:
    """Check public training boundaries against int32 graph inputs."""

    batch, variants, preserved_variants = _graph_boundary_dtype_cases(family, device)
    model = family.make_model(device).train()
    training_runner = model.make_training_runner(
        variants[0], PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    expected_training = training_runner(batch)
    expected_values = {name: value.detach().clone() for name, value in expected_training.items()}
    expected_gradients = parameter_gradients(model, expected_training)
    assert_gradients_are_meaningful(expected_gradients)
    for variant, preserved in zip(variants, preserved_variants, strict=True):
        observed = training_runner(variant)
        assert_outputs_close(observed, expected_values)
        assert_gradients_close(parameter_gradients(model, observed), expected_gradients)
        for name, original in preserved.items():
            torch.testing.assert_close(variant[name], original)


@pytest.mark.parametrize("family", (SEVENNET, UMA), ids=lambda family: family.name)
@pytest.mark.parametrize(
    "compile_derivatives", (False, True), ids=("derivatives-outside", "derivatives-compiled")
)
def test_graph_boundary_predictor_accepts_long_range_mixed_indices_with_cpu_parity(
    family: FamilyCase,
    compile_derivatives: bool,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    _exercise_graph_boundary_predictor_dtype_parity(
        family, device=torch.device("cpu"), compile_derivatives=compile_derivatives
    )


@pytest.mark.parametrize("family", (SEVENNET, UMA), ids=lambda family: family.name)
def test_graph_boundary_training_accepts_long_range_mixed_indices_with_cpu_parity(
    family: FamilyCase,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    _exercise_graph_boundary_training_dtype_parity(family, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("family", "device_name"),
    (
        pytest.param(AIMNET2, "cpu", id="aimnet2"),
        pytest.param(MACE, "cuda", marks=pytest.mark.cuda, id="mace"),
        pytest.param(SEVENNET, "cpu", id="sevennet"),
        pytest.param(UMA, "cpu", id="uma"),
    ),
)
def test_family_factories_accept_mixed_index_dtypes_at_construction(
    family: FamilyCase,
    device_name: str,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    device = torch.device(device_name)
    batch = family_batch(family, device, scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE)
    mixed = _graph_index_variant(
        family,
        batch,
        neighbor_dtype=torch.int64,
        batch_dtype=torch.int32,
        pointer_dtype=torch.int64,
        sizing="batch_ptr",
    )
    model = family.make_model(device).eval()
    predictor = model.make_predictor(mixed, PotentialRequest(("energy",)), auto_convert_inputs=True)
    training_runner = model.make_training_runner(
        mixed, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    assert callable(predictor)
    assert callable(training_runner)


def _wrapping_index_batches(
    family: FamilyCase, batch: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], ...]:
    invalid_batches = []
    if not (family.capabilities.layout == "matrix"):
        invalid_neighbor = dict(batch)
        edge_key = family_index_key(family)
        neighbor_list = batch[edge_key].to(torch.int64)
        neighbor_list[0, 0] = 2**32 + 1
        invalid_neighbor[edge_key] = neighbor_list
        invalid_batches.append(invalid_neighbor)

    invalid_batch_idx = dict(batch)
    batch_idx = batch["batch_idx"].to(torch.int64)
    batch_idx[0] = 2**32
    invalid_batch_idx["batch_idx"] = batch_idx
    invalid_batches.append(invalid_batch_idx)

    invalid_batch_ptr = dict(batch)
    batch_ptr = batch["batch_ptr"].to(torch.int64)
    batch_ptr[0] = 2**32
    batch_ptr[-1] = 2**32 + batch["atomic_numbers"].shape[0]
    invalid_batch_ptr["batch_ptr"] = batch_ptr
    invalid_batches.append(invalid_batch_ptr)

    if batch["batch_ptr"].shape[0] > 2:
        invalid_interior_pointer = dict(batch)
        interior_pointer = batch["batch_ptr"].to(torch.int64)
        interior_pointer[1] = 2**32 + int(batch["batch_ptr"][1])
        invalid_interior_pointer["batch_ptr"] = interior_pointer
        invalid_batches.append(invalid_interior_pointer)
    return tuple(invalid_batches)


def _assert_boundary_rejects_wrapping_values(
    family: FamilyCase,
    *,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_compilation_with_identity(monkeypatch)
    batch = family_batch(family, device, scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE)
    model = family.make_model(device, validate_inputs=True).eval()
    request = PotentialRequest(("energy",))
    for invalid in _wrapping_index_batches(family, batch):
        with pytest.raises(ValueError):
            model.make_predictor(invalid, request)
        with pytest.raises(ValueError):
            model.make_training_runner(invalid, request)

    predictor = model.make_predictor(batch, request)
    training_runner = model.make_training_runner(batch, request)
    for invalid in _wrapping_index_batches(family, batch):
        with pytest.raises(ValueError):
            predictor(invalid)
        with pytest.raises(ValueError):
            training_runner(invalid)


@pytest.mark.parametrize("family", _CPU_NEIGHBOR_BOUNDARY_CASES, ids=lambda family: family.name)
def test_enabled_graph_diagnostics_reject_int64_values_that_wrap_on_cpu(
    family: FamilyCase,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _assert_boundary_rejects_wrapping_values(
        family, device=torch.device("cpu"), monkeypatch=monkeypatch
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "family",
    family_params("predictor", "training", neighbor_inputs=True, mark_cuda=False),
    ids=lambda family: family.name,
)
def test_enabled_graph_diagnostics_reject_int64_values_that_wrap_on_cuda(
    family: FamilyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_boundary_rejects_wrapping_values(
        family, device=torch.device("cuda"), monkeypatch=monkeypatch
    )


def test_aimnet2_long_range_padding_values_normalize_at_cpu_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, torch.Tensor]] = []

    family = AIMNET2
    batch = family_batch(family, torch.device("cpu"), scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE)

    def run(
        inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        """Capture normalized neighbor inputs without invoking CUDA operators."""
        assert halo is None
        captured.append(
            {
                name: inputs[name].clone()
                for name in (
                    "neighbor_matrix",
                    "num_neighbors",
                    "batch_idx",
                    "batch_ptr",
                )
            }
        )
        energy = inputs["atomic_numbers"].new_zeros(
            (inputs["batch_ptr"].shape[0] - 1, 1), dtype=torch.float64
        )
        return {"energy": energy}

    model = family.make_model(torch.device("cpu")).eval()
    monkeypatch.setattr(model, "forward", run)
    monkeypatch.setattr(
        shared_runners, "create_compiled_runner", lambda calculation, **_: calculation
    )

    reference = dict(batch)
    reference_matrix = torch.full((6, 2), 6, dtype=torch.int32)
    encoded_matrix = batch["neighbor_matrix"]
    reference_matrix[:, 0] = torch.where(encoded_matrix[:, 0] < 0, 6, encoded_matrix[:, 0])
    reference["neighbor_matrix"] = reference_matrix
    reference["neighbor_matrix_shifts"] = torch.zeros((6, 2, 3), dtype=torch.int32)

    wide = dict(reference)
    long_range_matrix = reference_matrix.to(torch.int64)
    int32 = torch.iinfo(torch.int32)
    long_range_matrix[0, 1] = int32.max
    long_range_matrix[1, 1] = int32.min
    long_range_matrix[2, 0] = int32.max
    long_range_matrix[2, 1] = int32.min
    long_range_matrix[3, 0] = int32.max
    long_range_matrix[3, 1] = int32.min
    long_range_matrix[4, 1] = int32.max
    long_range_matrix[5, 1] = int32.min
    wide["neighbor_matrix"] = long_range_matrix
    wide["batch_idx"] = reference["batch_idx"].to(torch.int64)
    wide["batch_ptr"] = reference["batch_ptr"].to(torch.int64)
    original_long_range_matrix = long_range_matrix.clone()

    inference_request = PotentialRequest(("energy",))
    predictor = model.make_predictor(reference, inference_request, auto_convert_inputs=True)
    expected = predictor(reference)
    overflowing_padding = dict(wide)
    overflowing_matrix = long_range_matrix.clone()
    overflowing_matrix[2, 0] = 2**32 + 1
    overflowing_padding["neighbor_matrix"] = overflowing_matrix
    with pytest.raises(ValueError, match="neighbor_matrix values are not representable"):
        predictor(overflowing_padding)
    assert_outputs_close(predictor(wide), expected)

    alternate_tails = dict(wide)
    alternate_matrix = long_range_matrix.clone()
    alternate_matrix[0, 1] = 1
    alternate_matrix[1, 1] = 0
    alternate_tails["neighbor_matrix"] = alternate_matrix
    assert_outputs_close(predictor(alternate_tails), expected)
    assert len(captured) == 3
    assert captured[1]["neighbor_matrix"].dtype == torch.int32
    torch.testing.assert_close(captured[1]["neighbor_matrix"], reference_matrix)
    torch.testing.assert_close(captured[1]["num_neighbors"], reference["num_neighbors"])
    assert captured[1]["batch_idx"].dtype == torch.int32
    assert captured[1]["batch_ptr"].dtype == torch.int32
    assert captured[2]["neighbor_matrix"][0, 1].item() == 1
    assert captured[2]["neighbor_matrix"][1, 1].item() == 0
    torch.testing.assert_close(wide["neighbor_matrix"], original_long_range_matrix)


@pytest.mark.cuda
@pytest.mark.compile
def test_aimnet2_long_range_padding_values_and_ignored_tails_preserve_results_cuda() -> None:
    family = AIMNET2
    device = torch.device("cuda")
    batch = family_batch(family, device, scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE)

    reference = dict(batch)
    reference_matrix = torch.full((6, 2), 6, dtype=torch.int32, device=device)
    encoded_matrix = batch["neighbor_matrix"]
    reference_matrix[:, 0] = torch.where(encoded_matrix[:, 0] < 0, 6, encoded_matrix[:, 0])
    reference["neighbor_matrix"] = reference_matrix
    reference["neighbor_matrix_shifts"] = torch.zeros((6, 2, 3), dtype=torch.int32, device=device)

    wide = dict(reference)
    long_range_matrix = reference_matrix.to(torch.int64)
    int32 = torch.iinfo(torch.int32)
    long_range_matrix[0, 1] = int32.max
    long_range_matrix[1, 1] = int32.min
    long_range_matrix[2, 0] = int32.max
    long_range_matrix[2, 1] = int32.min
    long_range_matrix[3, 0] = int32.max
    long_range_matrix[3, 1] = int32.min
    long_range_matrix[4, 1] = int32.max
    long_range_matrix[5, 1] = int32.min
    wide["neighbor_matrix"] = long_range_matrix
    wide["batch_idx"] = reference["batch_idx"].to(torch.int64)
    wide["batch_ptr"] = reference["batch_ptr"].to(torch.int64)
    original_long_range_matrix = long_range_matrix.clone()

    model = family.make_model(device).eval()
    predictor = model.make_predictor(
        reference,
        PotentialRequest(("energy", "forces")),
        auto_convert_inputs=True,
        freeze_parameters=False,
    )
    expected = predictor(reference)
    overflowing_padding = dict(wide)
    overflowing_matrix = long_range_matrix.clone()
    overflowing_matrix[2, 0] = 2**32 + 1
    overflowing_padding["neighbor_matrix"] = overflowing_matrix
    with pytest.raises(ValueError, match="neighbor_matrix values are not representable"):
        predictor(overflowing_padding)
    assert_outputs_close(predictor(wide), expected)

    alternate_tails = dict(wide)
    alternate_matrix = long_range_matrix.clone()
    alternate_matrix[0, 1] = 1
    alternate_matrix[1, 1] = 0
    alternate_tails["neighbor_matrix"] = alternate_matrix
    assert_outputs_close(predictor(alternate_tails), expected)

    model.train()
    training_runner = model.make_training_runner(
        reference, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    expected_training = training_runner(reference)
    expected_gradients = parameter_gradients(model, expected_training)
    assert_gradients_are_meaningful(expected_gradients)
    observed_training = training_runner(wide)
    assert_outputs_close(observed_training, expected_training)
    assert_gradients_close(parameter_gradients(model, observed_training), expected_gradients)
    torch.testing.assert_close(wide["neighbor_matrix"], original_long_range_matrix)


@pytest.mark.parametrize("family", _CPU_BOUNDARY_CASES, ids=lambda family: family.name)
@pytest.mark.parametrize(
    "factory_kind",
    ("predictor", "compiled_predictor", "training"),
    ids=("predictor-derivatives-outside", "predictor-derivatives-compiled", "training"),
)
@pytest.mark.parametrize("sizing", ("batch_ptr", "num_systems", "inferred"))
def test_factory_reads_scalar_only_for_inferred_system_count(
    family: FamilyCase,
    factory_kind: str,
    sizing: str,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend

    class CountScalarExtraction(TorchDispatchMode):
        def __init__(self) -> None:
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    _stub_compilation_with_identity(monkeypatch)
    batch: dict[str, Any] = family_batch(
        family, torch.device("cpu"), scenario=THREE_SYSTEMS_WITH_EMPTY_MIDDLE
    )
    if sizing != "batch_ptr":
        batch.pop("batch_ptr")
        if sizing == "num_systems":
            batch["num_systems"] = 3
    model = family.make_model(torch.device("cpu")).eval()
    scalar_reads = CountScalarExtraction()
    with scalar_reads:
        _make_boundary_runner(model, batch, factory_kind)
    assert scalar_reads.count == (1 if sizing == "inferred" else 0)


def _nonperiodic_boundary_batch(family: FamilyCase) -> dict[str, torch.Tensor | int]:
    batch: dict[str, torch.Tensor | int] = dict(family_batch(family, torch.device("cpu")))
    batch.pop("cell")
    batch.pop("batch_ptr")
    if family.capabilities.layout == "matrix":
        batch["neighbor_matrix_shifts"] = batch["positions"].new_zeros((2, 1, 3))
    else:
        batch[family_shift_key(family)] = batch["positions"].new_zeros((2, 3))
    return batch


def _oversized_atom_boundary_batch(family: FamilyCase) -> dict[str, torch.Tensor | int]:
    int32_max = torch.iinfo(torch.int32).max
    num_atoms = int32_max + 1
    batch = _nonperiodic_boundary_batch(family)
    batch["atomic_numbers"] = torch.ones(1, dtype=torch.int32).expand(num_atoms)
    batch["positions"] = torch.zeros((1, 3), dtype=torch.float32).expand(num_atoms, 3)
    batch["batch_idx"] = torch.zeros(1, dtype=torch.int32).expand(num_atoms)
    batch["num_systems"] = 1
    if family.capabilities.layout == "matrix":
        batch["neighbor_matrix"] = torch.empty((num_atoms, 0), dtype=torch.int32)
        batch["neighbor_matrix_shifts"] = torch.empty((num_atoms, 0, 3), dtype=torch.float32)
        batch["num_neighbors"] = torch.zeros(1, dtype=torch.int32).expand(num_atoms)
    else:
        edge_key = family_index_key(family)
        batch[edge_key] = (
            torch.empty((2, 0), dtype=torch.int32)
            if edge_key == "edge_index"
            else torch.empty((0, 2), dtype=torch.int32)
        )
        batch[family_shift_key(family)] = torch.empty((0, 3), dtype=torch.float32)
    return batch


@pytest.mark.parametrize("family", _CPU_NEIGHBOR_BOUNDARY_CASES, ids=lambda family: family.name)
def test_public_factories_reject_capacity_before_pointer_allocation(
    family: FamilyCase,
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
) -> None:
    del naive_sevennet_backend
    _stub_compilation_with_identity(monkeypatch)
    int32_max = torch.iinfo(torch.int32).max

    def reject_pointer_allocation(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("public boundary allocated a pointer before checking capacity")

    monkeypatch.setattr(graph_runtime, "resolve_batch_ptr", reject_pointer_allocation)
    model = family.make_model(torch.device("cpu"))
    requests = (PotentialRequest(("energy",)),)
    cases: tuple[tuple[dict[str, torch.Tensor | int], str], ...] = (
        (_oversized_atom_boundary_batch(family), "atom capacity"),
        (
            {**_nonperiodic_boundary_batch(family), "num_systems": int32_max + 1},
            "system capacity",
        ),
        (
            {
                **_nonperiodic_boundary_batch(family),
                "batch_idx": torch.tensor([0, int32_max], dtype=torch.int64),
            },
            "system capacity",
        ),
    )
    for batch, error in cases:
        with pytest.raises(ValueError, match=error):
            model.make_predictor(batch, requests[0], auto_convert_inputs=True)
        with pytest.raises(ValueError, match=error):
            model.make_training_runner(batch, requests[0], auto_convert_inputs=True)
