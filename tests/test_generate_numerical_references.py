# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only and device-gate checks for the explicit reference generator."""

from __future__ import annotations

import copy

import pytest
import torch

from tests._support.families import AIMNET2, MACE, SEVENNET, UMA
from tests._support.seeded_references import (
    ReferenceFormatError,
    ReferenceMismatch,
    compare_to_case,
    family_metadata,
    load_document,
    make_case,
    make_expectation,
    seeded_model,
    validate_document,
)
from tools import generate_numerical_references as generator

_TEST_SOURCE_ARGUMENTS = [
    "--source-revision",
    "0" * 40,
    "--source-diff-sha256",
    "0" * 64,
]


def test_reference_provenance_supports_global_inheritance_and_complete_replacement() -> None:
    document = load_document(generator._DEFAULT_PATH)
    for expectation in document["expectations"].values():
        expectation.pop("provenance", None)
    original = copy.deepcopy(document)
    validate_document(document)
    replacement = copy.deepcopy(document["provenance"])
    replacement["gpu"] = "independently recorded correction device"
    document["expectations"]["sevennet/one_edge"]["provenance"] = replacement

    validate_document(document)

    assert document["provenance"] == original["provenance"]
    assert document["expectations"]["sevennet/one_edge"].pop("provenance") == replacement
    assert document == original


@pytest.mark.parametrize("scope", ("global", "expectation"))
@pytest.mark.parametrize(
    ("field", "value"),
    (
        (None, None),
        (None, {}),
        ("unexpected", "value"),
        ("dirty_diff_sha256", "invalid"),
        ("versions", {}),
        ("versions.torch", None),
        ("capability", [True, 0]),
    ),
    ids=(
        "null",
        "partial",
        "unknown",
        "invalid-hash",
        "partial-versions",
        "null-version",
        "boolean-capability",
    ),
)
def test_reference_provenance_rejects_invalid_full_records(
    scope: str, field: str | None, value: object
) -> None:
    document = load_document(generator._DEFAULT_PATH)
    record = copy.deepcopy(document["provenance"])
    if field is None:
        record = value
    elif "." in field:
        group, name = field.split(".")
        record[group][name] = value
    else:
        record[field] = value
    if scope == "global":
        document["provenance"] = record
    else:
        document["expectations"]["sevennet/one_edge"]["provenance"] = record

    with pytest.raises(ReferenceFormatError, match="provenance"):
        validate_document(document)


def test_check_mode_reads_without_changing_the_reference_file(tmp_path, monkeypatch) -> None:
    path = tmp_path / "numerical_references.json"
    original_bytes = b"existing reviewed fixture\n"
    path.write_bytes(original_bytes)
    current_document = {"cases": {}, "expectations": {}, "families": {}}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        generator,
        "_seeded_document",
        lambda _device, _revision, _diff_hash: (current_document, {}),
    )
    monkeypatch.setattr(generator, "load_document", lambda *_args, **_kwargs: current_document)
    monkeypatch.setattr(generator, "_compare_documents", lambda *_args: None)

    assert generator.main(["--check", "--path", str(path), *_TEST_SOURCE_ARGUMENTS]) == 0
    assert path.read_bytes() == original_bytes


@pytest.mark.parametrize("case", (AIMNET2, MACE, SEVENNET, UMA), ids=lambda case: case.name)
def test_saved_energy_tolerances_preserve_live_family_checks(case) -> None:
    expected = {
        "energy": torch.tensor([1.0], dtype=torch.float64),
        "atomic_energies": torch.tensor([1.0], dtype=torch.float64),
    }
    tolerances = generator._record_tolerances(case, expected)
    record_id = f"{case.name}/lattice_shifts/original"
    document = {
        "families": {case.name: {"tolerances": tolerances}},
        "expectations": {
            f"{case.name}/original": make_expectation(
                family=case.name, scenario="original", outputs=expected
            )
        },
        "cases": {
            record_id: make_case(
                case_id=record_id,
                expectation_id=f"{case.name}/original",
                geometry_input_mode="lattice_shifts",
                batch={},
            )
        },
    }
    energy_drift = {"energy": torch.tensor([1.0 + 5e-7], dtype=torch.float64)}
    atomic_energy_drift = {"atomic_energies": torch.tensor([1.0 + 5e-7], dtype=torch.float64)}

    if case is MACE:
        assert tolerances["energy"] == {"atol": 1e-5, "rtol": 1.3e-6}
        assert tolerances["atomic_energies"] == {"atol": 1e-5, "rtol": 1e-5}
        compare_to_case({**expected, **energy_drift, **atomic_energy_drift}, document, record_id)
    else:
        assert tolerances["energy"] == {"atol": 1e-7, "rtol": 1e-7}
        assert tolerances["atomic_energies"] == {"atol": 1e-7, "rtol": 1e-7}
        with pytest.raises(ReferenceMismatch, match=r"\.energy"):
            compare_to_case({**expected, **energy_drift}, document, record_id)
        with pytest.raises(ReferenceMismatch, match=r"\.atomic_energies"):
            compare_to_case({**expected, **atomic_energy_drift}, document, record_id)


def _compare_family_snapshot(current_snapshot, model, frozen_snapshot, monkeypatch) -> None:
    monkeypatch.setattr(generator, "FAMILY_CASES", (SEVENNET,))
    monkeypatch.setattr(generator, "validate_document", lambda *_args, **_kwargs: None)
    tolerances = {"energy": {"atol": 1e-7, "rtol": 1e-7}}
    document = {
        "families": {SEVENNET.name: {**current_snapshot, "tolerances": tolerances}},
        "cases": {},
        "expectations": {},
    }
    frozen = {
        "families": {SEVENNET.name: {**frozen_snapshot, "tolerances": tolerances}},
        "cases": {},
        "expectations": {},
    }
    generator._compare_documents(document, {SEVENNET.name: model}, frozen, torch.device("cpu"))


def test_document_comparison_uses_construction_snapshot_after_live_state_changes(
    monkeypatch,
) -> None:
    model = seeded_model(SEVENNET, "cpu")
    construction_snapshot = family_metadata(model)
    with torch.no_grad():
        next(model.parameters()).reshape(-1)[0].add_(0.25)
    assert family_metadata(model) == construction_snapshot

    _compare_family_snapshot(construction_snapshot, model, construction_snapshot, monkeypatch)


def test_document_comparison_rejects_changed_construction_snapshot(monkeypatch) -> None:
    model = seeded_model(SEVENNET, "cpu")
    frozen_snapshot = family_metadata(model)
    changed_construction_snapshot = family_metadata(model)
    changed_construction_snapshot["state_entries"][
        next(iter(changed_construction_snapshot["state_entries"]))
    ]["dtype"] = "float64"

    with pytest.raises(ReferenceMismatch, match=r"state_entries.*environment"):
        _compare_family_snapshot(changed_construction_snapshot, model, frozen_snapshot, monkeypatch)


def test_archive_check_uses_explicit_source_provenance_without_git(tmp_path, monkeypatch) -> None:
    path = tmp_path / "numerical_references.json"
    original_bytes = b"existing reviewed fixture\n"
    path.write_bytes(original_bytes)
    source_revision = "d5b624a84ba7c205af666335eada6d519b103d02"
    source_diff = "a" * 64
    versions = {
        "python": "3.13.0",
        "nvalchemi_models": "0.1.0",
        "torch": "2.14.0+cu126",
        "cuda_runtime": "12.6",
        "numpy": "2.2.0",
        "cuequivariance": "0.11.1",
        "cuequivariance_torch": "0.11.1",
        "warp_lang": "1.17.0",
        "nvalchemi_toolkit_ops": "0.5.0",
    }
    environment = {
        "versions": versions,
        "device": "cuda:0",
        "gpu": "NVIDIA H100 80GB HBM3",
        "capability": [9, 0],
        "driver": "615.71",
    }
    current_document: dict[str, object] = {
        "families": {},
        "cases": {},
        "expectations": {},
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(generator, "environment_details", lambda _device: environment)
    monkeypatch.setattr(generator, "_git", lambda _args: pytest.fail("archive must not call Git"))

    def seeded_document(device, revision, diff_hash):
        provenance = generator._provenance(device, revision, diff_hash)
        current_document["provenance"] = provenance
        return current_document, {}

    monkeypatch.setattr(generator, "_seeded_document", seeded_document)
    monkeypatch.setattr(generator, "load_document", lambda *_args, **_kwargs: current_document)
    monkeypatch.setattr(generator, "_compare_documents", lambda *_args: None)

    assert (
        generator.main(
            [
                "--check",
                "--path",
                str(path),
                "--source-revision",
                source_revision,
                "--source-diff-sha256",
                source_diff,
            ]
        )
        == 0
    )
    assert current_document["provenance"]["head"] == source_revision
    assert current_document["provenance"]["dirty_diff_sha256"] == source_diff
    assert path.read_bytes() == original_bytes


def test_source_provenance_flags_are_required_as_a_pair(tmp_path) -> None:
    with pytest.raises(SystemExit, match="2"):
        generator.main(
            [
                "--check",
                "--path",
                str(tmp_path / "unused.json"),
                "--source-revision",
                "d5b624a84ba7c205af666335eada6d519b103d02",
            ]
        )


def test_archive_without_git_requires_explicit_snapshot_provenance(
    tmp_path, monkeypatch, capsys
) -> None:
    def unavailable_git(_args: list[str]) -> bytes:
        raise generator.subprocess.CalledProcessError(128, ["git"])

    monkeypatch.setattr(generator, "_REPOSITORY", tmp_path)
    monkeypatch.setattr(generator, "_git", unavailable_git)
    with pytest.raises(SystemExit, match="2"):
        generator.main(["--check", "--path", str(tmp_path / "references.json")])
    assert "pass both --source-revision and --source-diff-sha256" in capsys.readouterr().err


def test_source_identity_hash_includes_untracked_sources_but_excludes_reference_json(
    tmp_path, monkeypatch
) -> None:
    source = tmp_path / "seeded_helper.py"
    reference = tmp_path / "numerical_references.json"
    source.write_text("source A", encoding="utf-8")
    reference.write_text("fixture A", encoding="utf-8")
    git_calls: list[list[str]] = []

    def fake_git(args: list[str]) -> bytes:
        git_calls.append(args)
        if args[0] == "diff":
            return b"tracked source diff"
        assert args[0] == "ls-files"
        return b"seeded_helper.py\0numerical_references.json\0"

    monkeypatch.setattr(generator, "_REPOSITORY", tmp_path)
    monkeypatch.setattr(generator, "_git", fake_git)
    first = generator._dirty_diff_sha256(reference)

    reference.write_text("fixture B", encoding="utf-8")
    assert generator._dirty_diff_sha256(reference) == first
    source.write_text("source B", encoding="utf-8")
    assert generator._dirty_diff_sha256(reference) != first
    assert ":(exclude)numerical_references.json" in git_calls[0]


def test_write_mode_rejects_non_h100_without_creating_a_fixture(tmp_path, monkeypatch) -> None:
    path = tmp_path / "numerical_references.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "NVIDIA A100")

    with pytest.raises(RuntimeError, match="restricted to H100 with CUDA 12"):
        generator.main(["--write", "--path", str(path), *_TEST_SOURCE_ARGUMENTS])
    assert not path.exists()
