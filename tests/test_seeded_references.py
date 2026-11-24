# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for seeded model construction and numerical reference integrity."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import torch
from torch import nn

from tests._support.families import MACE, SEVENNET, UMA
from tests._support.family import FamilyCapabilities, FamilyCase
from tests._support.family_test_data import family_lifecycle_batches, lifecycle_index_variants
from tests._support.seeded_lifecycle import load_lifecycle_references
from tests._support.seeded_references import (
    PROFILE,
    ReferenceFormatError,
    ReferenceMismatch,
    assert_input_matches,
    compare_to_case,
    family_metadata,
    load_document,
    make_case,
    make_expectation,
    resolve_outputs,
    seeded_model,
    validate_document,
    verify_family_metadata,
)


class _RandomModel(nn.Module):
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.rand(()))
        if fail:
            raise RuntimeError("construction failed")


def _random_case(*, fail: bool = False) -> FamilyCase:
    def make_model(_device: torch.device, _validate: bool) -> nn.Module:
        return _RandomModel(fail=fail)

    def unused_encoder(*_args: Any) -> dict[str, torch.Tensor]:
        return {}

    def unused_energy(_model: Any, _batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return torch.empty(0)

    return FamilyCase(
        name="random-test",
        model_factory=make_model,
        encoder=unused_encoder,
        energy_evaluator=unused_energy,
        capabilities=FamilyCapabilities("coo", True, ("lattice_shifts",)),
    )


def _batch() -> dict[str, torch.Tensor]:
    return {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.1, 0.2], [1.0, 0.3, 0.2]], dtype=torch.float32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "cell": torch.eye(3, dtype=torch.float32).unsqueeze(0) * 5,
        "neighbor_list": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "neighbor_list_shifts": torch.zeros((2, 3), dtype=torch.int32),
    }


def _reference_document(*, alias: bool = True) -> dict[str, Any]:
    batch = _batch()
    outputs = {
        "energy": torch.tensor([[1.25]], dtype=torch.float32),
        "forces": torch.zeros((2, 3), dtype=torch.float32),
        "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
    }
    tolerances = {name: {"atol": 1e-5, "rtol": 1.3e-6} for name in outputs}
    cases = {
        "sevennet/lattice_shifts/original": make_case(
            case_id="sevennet/lattice_shifts/original",
            expectation_id="sevennet/original",
            geometry_input_mode="lattice_shifts",
            batch=batch,
        )
    }
    if alias:
        cases["sevennet/edge_vectors/original"] = make_case(
            case_id="sevennet/edge_vectors/original",
            expectation_id="sevennet/original",
            geometry_input_mode="edge_vectors",
            batch=batch,
        )
    config = {"test_profile": "tiny"}
    state_entries = {"weight": {"shape": [1], "dtype": "float32"}}
    return {
        "provenance": {
            "head": "d5b624a84ba7c205af666335eada6d519b103d02",
            "dirty_diff_sha256": "0" * 64,
            "generation_command": "test generator --write",
            "versions": {
                "python": "3.13.0",
                "nvalchemi_models": "0.1.0",
                "torch": "2.14.0+cu126",
                "cuda_runtime": "12.6",
                "numpy": "2.2.0",
                "cuequivariance": "0.11.1",
                "cuequivariance_torch": "0.11.1",
                "warp_lang": "1.17.0",
                "nvalchemi_toolkit_ops": "0.5.0",
            },
            "device": "cuda:0",
            "gpu": "NVIDIA H100 80GB HBM3",
            "capability": [9, 0],
            "driver": "615.71",
        },
        "families": {
            "sevennet": {
                "profile": PROFILE,
                "seed": 0,
                "config": config,
                "state_entries": state_entries,
                "tolerances": tolerances,
            }
        },
        "expectations": {
            "sevennet/original": make_expectation(
                family="sevennet", scenario="original", outputs=outputs
            )
        },
        "cases": cases,
    }


def _single_case_document(
    *,
    case_id: str,
    family: str,
    scenario: str,
    batch: Mapping[str, Any],
    outputs: Mapping[str, torch.Tensor],
    tolerances: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    document = _reference_document(alias=False)
    metadata = document["families"]["sevennet"]
    document["families"] = {family: {**metadata, "tolerances": dict(tolerances)}}
    expectation_id = f"{family}/{scenario}"
    geometry_input_mode = case_id.split("/")[1]
    variant = case_id.split("/")[3] if len(case_id.split("/")) == 4 else None
    document["expectations"] = {
        expectation_id: make_expectation(family=family, scenario=scenario, outputs=outputs)
    }
    document["cases"] = {
        case_id: make_case(
            case_id=case_id,
            expectation_id=expectation_id,
            geometry_input_mode=geometry_input_mode,
            batch=batch,
            variant=variant,
        )
    }
    return document


def test_seeded_model_restores_cpu_rng_on_success_and_reuses_seeded_weights() -> None:
    before = torch.random.get_rng_state()
    first = seeded_model(_random_case(), "cpu")
    torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
    torch.rand(13)
    before_second = torch.random.get_rng_state()
    second = seeded_model(_random_case(), torch.device("cpu"))

    torch.testing.assert_close(first.weight, second.weight, rtol=0, atol=0)
    assert not first.training and not second.training
    torch.testing.assert_close(torch.random.get_rng_state(), before_second, rtol=0, atol=0)


def test_seeded_model_restores_cpu_rng_when_construction_raises() -> None:
    before = torch.random.get_rng_state()
    with pytest.raises(RuntimeError, match="construction failed"):
        seeded_model(_random_case(fail=True), "cpu")
    torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)


def test_seeded_model_never_uses_global_seed_entrypoints(monkeypatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("global seed entrypoint was called")

    monkeypatch.setattr(torch, "manual_seed", fail_if_called)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", fail_if_called)
    model = seeded_model(_random_case(), "cpu")
    assert not model.training


@pytest.mark.cuda
def test_seeded_model_restores_cpu_and_all_cuda_rngs_when_construction_raises(monkeypatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("global seed entrypoint was called")

    monkeypatch.setattr(torch, "manual_seed", fail_if_called)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", fail_if_called)
    before_cpu = torch.random.get_rng_state()
    before_cuda = [torch.cuda.get_rng_state(index) for index in range(torch.cuda.device_count())]
    with pytest.raises(RuntimeError, match="construction failed"):
        seeded_model(_random_case(fail=True), torch.device("cuda", 0))
    torch.testing.assert_close(torch.random.get_rng_state(), before_cpu, rtol=0, atol=0)
    after_cuda = [torch.cuda.get_rng_state(index) for index in range(torch.cuda.device_count())]
    for previous, current in zip(before_cuda, after_cuda, strict=True):
        torch.testing.assert_close(current, previous, rtol=0, atol=0)


@pytest.mark.cuda
def test_seeded_model_restores_every_visible_cuda_generator(monkeypatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("global seed entrypoint was called")

    monkeypatch.setattr(torch, "manual_seed", fail_if_called)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", fail_if_called)
    before = [torch.cuda.get_rng_state(index) for index in range(torch.cuda.device_count())]
    seeded_model(SEVENNET, torch.device("cuda", 0))
    after = [torch.cuda.get_rng_state(index) for index in range(torch.cuda.device_count())]
    assert len(after) == len(before)
    for previous, current in zip(before, after, strict=True):
        torch.testing.assert_close(current, previous, rtol=0, atol=0)


@pytest.mark.parametrize("case", (SEVENNET, UMA), ids=lambda case: case.name)
def test_family_metadata_does_not_hash_parameter_values(case: FamilyCase) -> None:
    model = seeded_model(case, "cpu")
    before = family_metadata(model)
    parameter = next(model.parameters())
    with torch.no_grad():
        parameter.reshape(-1)[0].add_(0.25)
    assert family_metadata(model) == before
    assert all(set(entry) == {"shape", "dtype"} for entry in before["state_entries"].values())


def test_parameter_update_preserves_metadata_but_breaks_saved_energy_reference() -> None:
    model = seeded_model(SEVENNET, "cpu")
    metadata = family_metadata(model)
    parameter = next(parameter for parameter in model.parameters() if parameter.requires_grad)

    def analytic_energy() -> torch.Tensor:
        return parameter.reshape(-1)[:1].reshape(1, 1)

    record_id = "sevennet/lattice_shifts/active-parameter"
    document = _single_case_document(
        case_id=record_id,
        family="sevennet",
        scenario="active-parameter",
        batch=_batch(),
        outputs={"energy": analytic_energy().detach()},
        tolerances={"energy": {"atol": 1e-5, "rtol": 1.3e-6}},
    )
    document["families"]["sevennet"].update(metadata)
    document["families"]["sevennet"]["tolerances"] = {"energy": {"atol": 1e-5, "rtol": 1.3e-6}}
    document = validate_document(document, expected_families=("sevennet",))

    compare_to_case({"energy": analytic_energy().detach()}, document, record_id)
    with torch.no_grad():
        parameter.add_(1.0)

    assert family_metadata(model) == metadata
    with pytest.raises(ReferenceMismatch, match=r"\.energy: RMS=.*max_abs="):
        compare_to_case({"energy": analytic_energy().detach()}, document, record_id)


def test_family_metadata_mismatch_reports_config_and_inventory_environment() -> None:
    model = seeded_model(SEVENNET, "cpu")
    expected = family_metadata(model)
    name = next(iter(expected["state_entries"]))
    expected["state_entries"][name]["dtype"] = "float64"
    expected["config"]["review_mismatch"] = True
    with pytest.raises(ReferenceMismatch) as error:
        verify_family_metadata(model, expected, device="cpu")
    assert name in str(error.value)
    assert "review_mismatch" in str(error.value)
    assert "environment" in str(error.value)


def test_canonical_input_check_rejects_changed_species_and_missing_optional_inputs() -> None:
    record = _reference_document(alias=False)["cases"]["sevennet/lattice_shifts/original"]
    changed_species = _batch()
    changed_species["atomic_numbers"][0] = 8
    with pytest.raises(ReferenceMismatch, match="canonical input contents differ"):
        assert_input_matches("sevennet/lattice_shifts/original", record, changed_species)

    omitted_cell = _batch()
    del omitted_cell["cell"]
    with pytest.raises(ReferenceMismatch, match="canonical input contents differ"):
        assert_input_matches("sevennet/lattice_shifts/original", record, omitted_cell)


def test_sevennet_edge_vector_lifecycle_reference_requires_canonical_inputs() -> None:
    case_id = "sevennet/edge_vectors/three_systems_off_axis_periodic"
    batches = dict(family_lifecycle_batches(SEVENNET, torch.device("cpu"), "edge_vectors"))
    batch = batches["three_systems_off_axis_periodic"]
    references = load_lifecycle_references()
    record = references["cases"][case_id]

    assert "edge_distances" not in batch
    assert_input_matches(case_id, record, batch)

    unexpected = dict(batch)
    unexpected["edge_distances"] = torch.linalg.vector_norm(batch["edge_vectors"], dim=-1)
    with pytest.raises(ReferenceMismatch, match="canonical input contents differ"):
        assert_input_matches(case_id, record, unexpected)


@pytest.mark.parametrize("geometry_mode", ("lattice_shifts", "edge_vectors"))
def test_mace_lifecycle_inputs_bind_to_canonical_coo_references(geometry_mode: str) -> None:
    device = torch.device("cpu")
    batches = dict(family_lifecycle_batches(MACE, device, geometry_mode))
    batch = batches["three_systems_off_axis_periodic"]
    case_id = f"mace/{geometry_mode}/three_systems_off_axis_periodic"
    record = load_lifecycle_references()["cases"][case_id]

    assert batch["edge_index"].shape == (2, 7)
    assert "neighbor_list" not in batch
    assert "neighbor_list_shifts" not in batch
    if geometry_mode == "edge_vectors":
        assert "positions" not in batch
        assert "edge_distances" not in batch
    assert_input_matches(case_id, record, batch)

    if geometry_mode == "lattice_shifts":
        references = load_lifecycle_references()["cases"]
        for variant, variant_batch in lifecycle_index_variants(MACE, batch):
            variant_case_id = f"{case_id}/{variant}"
            assert_input_matches(variant_case_id, references[variant_case_id], variant_batch)

    unexpected = {**batch, "positions": torch.zeros((6, 3), dtype=torch.float32)}
    with pytest.raises(ReferenceMismatch, match="canonical input contents differ"):
        assert_input_matches(case_id, record, unexpected)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("positions", lambda batch: batch["positions"].add_(0.125)),
        ("neighbor_list", lambda batch: batch["neighbor_list"].add_(1)),
        ("neighbor_list_shifts", lambda batch: batch["neighbor_list_shifts"].add_(1)),
        ("batch_ptr", lambda batch: batch["batch_ptr"].add_(1)),
        ("charge", lambda batch: batch["charge"].add_(1)),
        ("num_systems", lambda batch: batch.update(num_systems=2)),
    ],
)
def test_canonical_input_check_covers_geometry_topology_shifts_batching_and_scalars(
    name: str, change
) -> None:
    batch = _batch()
    batch.update(charge=torch.tensor([0.0]), num_systems=1)
    record = make_case(
        case_id="sevennet/lattice_shifts/original",
        expectation_id="sevennet/original",
        geometry_input_mode="lattice_shifts",
        batch=batch,
    )
    changed = dict(batch)
    changed[name] = batch[name].clone() if isinstance(batch[name], torch.Tensor) else batch[name]
    change(changed)
    with pytest.raises(ReferenceMismatch, match="canonical input contents differ"):
        assert_input_matches("sevennet/lattice_shifts/original", record, changed)


def test_reference_document_checks_case_ids_and_resolves_direct_expectation() -> None:
    document = validate_document(
        _reference_document(),
        expected_case_ids=("sevennet/lattice_shifts/original", "sevennet/edge_vectors/original"),
        expected_families=("sevennet",),
    )
    outputs = resolve_outputs(document, "sevennet/edge_vectors/original")
    assert tuple(outputs) == ("energy", "forces", "stress")

    with pytest.raises(ReferenceFormatError, match="missing=.*unknown=.*"):
        validate_document(document, expected_case_ids=("sevennet/lattice_shifts/original",))


def test_reference_document_rejects_float_state_and_input_hash_fields() -> None:
    document = _reference_document(alias=False)
    document["families"]["sevennet"]["state_entries"]["weight"]["sha256"] = "1" * 64
    with pytest.raises(ReferenceFormatError, match="missing keys=.*unknown keys=.*sha256"):
        validate_document(document)

    document = _reference_document(alias=False)
    document["cases"]["sevennet/lattice_shifts/original"]["input_sha256"] = "2" * 64
    with pytest.raises(ReferenceFormatError, match="unknown keys=.*input_sha256"):
        validate_document(document)


def test_reference_document_rejects_duplicate_and_unknown_record_ids() -> None:
    unknown_case_reference = _reference_document()
    unknown_case_reference["cases"]["sevennet/edge_vectors/original"]["expectation_id"] = (
        "sevennet/missing"
    )
    with pytest.raises(ReferenceFormatError, match="unknown expectation ID"):
        validate_document(unknown_case_reference)

    duplicated_expectation = _reference_document()
    duplicated_expectation["expectations"]["sevennet/unreferenced"] = make_expectation(
        family="sevennet",
        scenario="unreferenced",
        outputs={
            "energy": torch.tensor([[1.25]], dtype=torch.float32),
            "forces": torch.zeros((2, 3), dtype=torch.float32),
            "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
        },
    )
    with pytest.raises(ReferenceFormatError, match="unreferenced expectations"):
        validate_document(duplicated_expectation)


def test_reference_document_rejects_direct_expectation_from_wrong_family_or_scenario() -> None:
    document = _reference_document()
    document["expectations"]["sevennet/other"] = make_expectation(
        family="sevennet",
        scenario="other",
        outputs={
            "energy": torch.tensor([[1.25]], dtype=torch.float32),
            "forces": torch.zeros((2, 3), dtype=torch.float32),
            "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
        },
    )
    document["cases"]["sevennet/edge_vectors/original"]["expectation_id"] = "sevennet/other"
    with pytest.raises(
        ReferenceFormatError, match="belongs to sevennet/other, not sevennet/original"
    ):
        validate_document(document)

    document = _reference_document()
    document["families"]["mace"] = dict(document["families"]["sevennet"])
    document["expectations"]["mace/original"] = make_expectation(
        family="mace",
        scenario="original",
        outputs={
            "energy": torch.tensor([[1.25]], dtype=torch.float32),
            "forces": torch.zeros((2, 3), dtype=torch.float32),
            "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
        },
    )
    document["cases"]["sevennet/edge_vectors/original"]["expectation_id"] = "mace/original"
    with pytest.raises(
        ReferenceFormatError, match="belongs to mace/original, not sevennet/original"
    ):
        validate_document(document)


def test_reference_document_rejects_malformed_family_tolerances_and_inventory() -> None:
    document = _reference_document(alias=False)
    document["families"]["sevennet"]["tolerances"]["energy"]["rtol"] = float("nan")
    with pytest.raises(ReferenceFormatError, match="JSON numbers must be finite"):
        validate_document(document)

    document = _reference_document(alias=False)
    document["families"]["sevennet"]["state_entries"]["weight"]["dtype"] = "complex64"
    with pytest.raises(ReferenceFormatError, match="unsupported dtype"):
        validate_document(document)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda doc: doc["expectations"]["sevennet/original"]["outputs"]["energy"].update(
                dtype="complex64"
            ),
            "unsupported dtype",
        ),
        (
            lambda doc: doc["expectations"]["sevennet/original"]["outputs"]["energy"].update(
                shape=[2, 2]
            ),
            "do not match declared shape",
        ),
        (
            lambda doc: doc["expectations"]["sevennet/original"]["outputs"]["energy"].update(
                values=[[float("inf")]]
            ),
            "JSON numbers must be finite",
        ),
    ],
)
def test_reference_document_rejects_bad_dtype_shape_and_nonfinite_values(
    mutate, message: str
) -> None:
    document = _reference_document(alias=False)
    mutate(document)
    with pytest.raises(ReferenceFormatError, match=message):
        validate_document(document)


def test_reference_document_rejects_float_values_overflowing_declared_dtype() -> None:
    document = _reference_document(alias=False)
    document["expectations"]["sevennet/original"]["outputs"]["energy"].update(
        dtype="float16", values=[[1e100]]
    )
    with pytest.raises(ReferenceFormatError, match="non-finite after dtype conversion"):
        validate_document(document)


def test_reference_document_rejects_ragged_values_even_with_zero_dimensions() -> None:
    document = _reference_document(alias=False)
    document["expectations"]["sevennet/original"]["outputs"]["energy"].update(
        shape=[2, 0, 3], values=[[], [[]]]
    )
    with pytest.raises(ReferenceFormatError, match="nested values do not match declared shape"):
        validate_document(document)


def test_loader_rejects_duplicate_json_keys(tmp_path) -> None:
    path = tmp_path / "references.json"
    path.write_text(
        '{"cases":{"sevennet/lattice_shifts/original":{},"sevennet/lattice_shifts/original":{}}}',
        encoding="utf-8",
    )

    with pytest.raises(ReferenceFormatError, match="duplicate JSON key"):
        load_document(path)


def test_loader_fails_clearly_when_reference_file_is_missing(tmp_path) -> None:
    missing = tmp_path / "missing-numerical-references.json"
    with pytest.raises(ReferenceFormatError, match="cannot read numerical references"):
        load_document(missing)


def test_compare_to_record_rejects_wrong_expected_outputs() -> None:
    document = validate_document(_reference_document(alias=False))
    actual = {
        "energy": torch.tensor([[9.0]], dtype=torch.float32),
        "forces": torch.zeros((2, 3), dtype=torch.float32),
        "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
    }
    with pytest.raises(ReferenceMismatch, match="energy"):
        compare_to_case(actual, document, "sevennet/lattice_shifts/original")


def test_compare_to_record_reports_separate_float64_rms_and_maximum_error() -> None:
    document = validate_document(_reference_document(alias=False))
    actual = {
        "energy": torch.tensor([[1.25 + 5e-6]], dtype=torch.float32),
        "forces": torch.tensor([[1e-6, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32),
        "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
    }
    metrics = compare_to_case(actual, document, "sevennet/lattice_shifts/original")

    assert metrics["energy"]["rms"] == metrics["energy"]["max_abs"]
    assert metrics["energy"]["rms"] > 0.0
    assert metrics["forces"]["rms"] == pytest.approx(1e-6 / 6**0.5)
    assert metrics["forces"]["max_abs"] == pytest.approx(1e-6)
    assert metrics["stress"] == {"rms": 0.0, "max_abs": 0.0}


def test_compare_to_record_empty_tensor_has_zero_rms_and_maximum_error() -> None:
    record_id = "sevennet/lattice_shifts/empty"
    document = validate_document(
        _single_case_document(
            case_id=record_id,
            family="sevennet",
            scenario="empty",
            batch=_batch(),
            outputs={"energy": torch.empty(0, dtype=torch.float32)},
            tolerances={"energy": {"atol": 1e-5, "rtol": 1.3e-6}},
        )
    )

    metrics = compare_to_case({"energy": torch.empty(0, dtype=torch.float32)}, document, record_id)

    assert metrics == {"energy": {"rms": 0.0, "max_abs": 0.0}}


def test_charge_totals_compare_to_reference_and_report_conditioning_residuals() -> None:
    batch = {
        **_batch(),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.int32),
        "charge": torch.tensor([0.0, 1.0], dtype=torch.float32),
        "spin": torch.tensor([1.0, -1.0], dtype=torch.float32),
    }
    outputs = {
        "charges": torch.tensor([0.25, -0.25, 1.1], dtype=torch.float32),
        "spin_charges": torch.tensor([0.6, 0.4, -2.0], dtype=torch.float32),
    }
    tolerances = {name: {"atol": 1e-5, "rtol": 1.3e-6} for name in outputs}
    record_id = "aimnet2/lattice_shifts/charge-check"
    document = validate_document(
        _single_case_document(
            case_id=record_id,
            family="aimnet2",
            scenario="charge-check",
            batch=batch,
            outputs=outputs,
            tolerances=tolerances,
        )
    )
    actual = {
        "charges": torch.tensor([0.250001, -0.249999, 1.1], dtype=torch.float32),
        "spin_charges": outputs["spin_charges"],
    }

    metrics = compare_to_case(actual, document, record_id)

    assert metrics["charges"]["max_abs"] == pytest.approx(1e-6, abs=2e-8)
    residuals = metrics["conditioning_target_residuals"]
    assert residuals["charges"]["max_abs"] == pytest.approx(0.1)
    assert residuals["spin_charges"]["max_abs"] == pytest.approx(1.0)


def test_charge_perturbation_with_unchanged_graph_sum_still_fails_per_atom_check() -> None:
    batch = {**_batch(), "batch_idx": torch.tensor([0, 0], dtype=torch.int32)}
    expected_charge = torch.tensor([0.25, -0.25], dtype=torch.float32)
    record_id = "aimnet2/lattice_shifts/charge-preserving-perturbation"
    document = validate_document(
        _single_case_document(
            case_id=record_id,
            family="aimnet2",
            scenario="charge-preserving-perturbation",
            batch=batch,
            outputs={"charges": expected_charge},
            tolerances={"charges": {"atol": 1e-5, "rtol": 1.3e-6}},
        )
    )
    actual_charge = torch.tensor([0.2501, -0.2501], dtype=torch.float32)
    torch.testing.assert_close(actual_charge.sum(), expected_charge.sum())

    with pytest.raises(ReferenceMismatch, match=r"\.charges: RMS=.*max_abs="):
        compare_to_case({"charges": actual_charge}, document, record_id)


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([1.25], dtype=torch.float32),
        torch.tensor([[1.25]], dtype=torch.float64),
    ],
)
def test_compare_to_record_rejects_wrong_actual_shape_or_dtype(value: torch.Tensor) -> None:
    document = validate_document(_reference_document(alias=False))
    actual = {
        "energy": value,
        "forces": torch.zeros((2, 3), dtype=torch.float32),
        "stress": torch.zeros((1, 3, 3), dtype=torch.float32),
    }
    with pytest.raises(ReferenceMismatch, match="shape/dtype"):
        compare_to_case(actual, document, "sevennet/lattice_shifts/original")
