# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public contract tests for reusable conversion records."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel

import tools.converter as conversion


def test_conversion_records_are_keyword_only_frozen_and_slotted() -> None:
    public_records = (
        conversion.ImplementationIdentity,
        conversion.ExportBundle,
        conversion.Coverage,
        conversion.ConversionResult,
        conversion.QualificationResult,
        conversion.QualificationPolicy,
        conversion.QualificationContext,
        conversion.ConversionRecipe,
    )
    assert set(conversion.__all__) == {
        "ConversionRecipe",
        "ConversionResult",
        "Coverage",
        "ExportBundle",
        "ImplementationIdentity",
        "QualificationContext",
        "QualificationPolicy",
        "QualificationResult",
        "convert_checkpoint",
    }
    for record in public_records:
        assert record.__dataclass_params__.frozen
        assert "__dict__" not in record.__slots__
        assert all(field.kw_only for field in fields(record))


def test_records_copy_mutable_inputs_and_freeze_policy_mappings(tmp_path: Path) -> None:
    tolerance_values = {"energy": 1e-5}
    device_values = {"native": "cuda", "reference": "cpu"}
    policy = conversion.QualificationPolicy(
        routes=("energy",),
        comparator_revision="cmp-1",
        tolerances=tolerance_values,
        devices=device_values,
    )
    tolerance_values["energy"] = 1.0
    device_values["native"] = "cpu"
    assert policy.tolerances["energy"] == 1e-5
    assert policy.devices["native"] == "cuda"
    with pytest.raises(TypeError):
        policy.tolerances["energy"] = 0.5  # type: ignore[index]

    integer_tolerance = conversion.QualificationPolicy(
        routes=("energy",),
        comparator_revision="cmp-1",
        tolerances={"energy": 0},  # type: ignore[dict-item]
        devices={"native": "cpu"},
    )
    assert integer_tolerance.tolerances["energy"] == 0.0
    assert isinstance(integer_tolerance.tolerances["energy"], float)

    tensor = torch.ones(2)
    tensor_values = {"weight": tensor}
    bundle = conversion.ExportBundle(tensors=tensor_values, metadata={"schema": 1})
    del tensor_values["weight"]
    assert bundle.tensors["weight"] is tensor
    assert isinstance(bundle.metadata, type(policy.tolerances))

    with pytest.raises(FrozenInstanceError):
        policy.routes = ("forces",)  # type: ignore[misc]


def test_coverage_rejects_overlaps_and_empty_accounting_reasons() -> None:
    with pytest.raises(ValueError, match="must be disjoint"):
        conversion.Coverage(
            consumed_source=frozenset({"source.weight"}),
            dropped_source={"source.weight": "ignored"},
            mapped_target=frozenset(),
            reconstructed_target={},
        )

    with pytest.raises(ValueError, match="non-empty string"):
        conversion.Coverage(
            consumed_source=frozenset(),
            dropped_source={"source.extra": "  "},
            mapped_target=frozenset(),
            reconstructed_target={},
        )


def test_conversion_result_requires_typed_construction_and_tensor_state() -> None:
    class Construction(BaseModel):
        width: int

    coverage = conversion.Coverage(
        consumed_source=frozenset({"source.weight"}),
        dropped_source={},
        mapped_target=frozenset({"weight"}),
        reconstructed_target={},
    )
    trainability = {"weight": True}
    result = conversion.ConversionResult(
        model_type="toy",
        construction_version=1,
        construction=Construction(width=2),
        state_dict={"weight": torch.ones(2)},
        parameter_trainability=trainability,
        coverage=coverage,
    )
    trainability["weight"] = False
    assert set(result.state_dict) == {"weight"}
    assert result.parameter_trainability["weight"] is True
    with pytest.raises(TypeError):
        result.parameter_trainability["weight"] = False  # type: ignore[index]

    with pytest.raises(TypeError, match="torch.Tensor"):
        conversion.ConversionResult(
            model_type="toy",
            construction_version=1,
            construction=Construction(width=2),
            state_dict={"weight": [1.0, 2.0]},  # type: ignore[dict-item]
            parameter_trainability={"weight": True},
            coverage=coverage,
        )

    with pytest.raises(TypeError, match="must be a bool"):
        conversion.ConversionResult(
            model_type="toy",
            construction_version=1,
            construction=Construction(width=2),
            state_dict={"weight": torch.ones(2)},
            parameter_trainability={"weight": 1},  # type: ignore[dict-item]
            coverage=coverage,
        )


def test_qualification_records_validate_policy_and_result_fields(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finite number"):
        conversion.QualificationPolicy(
            routes=("energy",),
            comparator_revision="cmp-1",
            tolerances={"energy": float("nan")},
            devices={"native": "cpu"},
        )

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        conversion.QualificationContext(
            source=tmp_path / "source.pt",
            source_sha256="A" * 64,
            upstream_python=Path("/python"),
            candidate_checkpoint=tmp_path / "candidate.safetensors",
            work_dir=tmp_path,
        )

    result = conversion.QualificationResult(
        status="skipped",
        routes=(),
        metrics={},
        tolerances={},
        devices={},
        reason="No numerical reference supplied",
    )
    assert result.status == "skipped"


def test_recipe_requires_an_explicit_worker_and_semantic_identity(tmp_path: Path) -> None:
    worker = tmp_path / "extract.py"
    worker.write_text("def extract(job): pass\n", encoding="utf-8")
    identity = conversion.ImplementationIdentity(
        name="extractor",
        revision="1",
        root=tmp_path,
        files=("extract.py",),
    )
    policy = conversion.QualificationPolicy(
        routes=("energy",),
        comparator_revision="cmp-1",
        tolerances={"energy": 1e-5},
        devices={"native": "cpu", "reference": "cpu"},
    )

    recipe = conversion.ConversionRecipe(
        name="custom",
        revision="1",
        model_type="toy",
        construction_version=1,
        construction_device="cpu",
        qualification=policy,
        extractor="./extract.py:extract",
        identities=(identity,),
        map_export=lambda bundle, options: None,  # type: ignore[arg-type]
        qualify=None,
    )
    assert recipe.extractor == "./extract.py:extract"
    assert replace(recipe, extractor="extract.py:extract").extractor == "extract.py:extract"

    with pytest.raises(ValueError, match="dotted Python identifier"):
        conversion.ConversionRecipe(
            name="custom",
            revision="1",
            model_type="toy",
            construction_version=1,
            construction_device="cpu",
            qualification=policy,
            extractor="extract:bad-name",
            identities=(identity,),
            map_export=lambda bundle, options: None,  # type: ignore[arg-type]
            qualify=None,
        )
