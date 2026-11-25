# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relocatable conversion cache identity checks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from tools.converter import (
    ConversionRecipe,
    ConversionResult,
    ExportBundle,
    ImplementationIdentity,
    QualificationContext,
    QualificationPolicy,
    QualificationResult,
)
from tools.converter._identity import _canonical_json
from tools.converter._manifest import _build_conversion_identity, _file_sha256


def _map_export(bundle: ExportBundle, options: Mapping[str, object]) -> ConversionResult:
    del bundle, options
    raise NotImplementedError


def _other_mapper(bundle: ExportBundle, options: Mapping[str, object]) -> ConversionResult:
    del bundle, options
    raise NotImplementedError


def _qualify(
    bundle: ExportBundle,
    context: QualificationContext,
    options: Mapping[str, object],
) -> QualificationResult:
    del bundle, context, options
    raise NotImplementedError


def _write_recipe_files(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "extractor.py").write_text("def extract(job): pass\n", encoding="utf-8")
    (root / "mapper.py").write_text("VALUE = 7\n", encoding="utf-8")


def _recipe(root: Path, *, extractor: str = "./extractor.py:extract") -> ConversionRecipe:
    return ConversionRecipe(
        name="custom.toy",
        revision="recipe-v1",
        model_type="lab.toy",
        construction_version=1,
        construction_device="cpu",
        qualification=QualificationPolicy(
            routes=("energy",),
            comparator_revision="reference-v1",
            tolerances={"energy_rmse": 1e-5},
            devices={"native": "cpu", "reference": "cpu"},
        ),
        extractor=extractor,
        identities=(
            ImplementationIdentity(
                name="toy-implementation",
                revision="impl-v1",
                root=root,
                files=("extractor.py", "mapper.py"),
            ),
        ),
        map_export=_map_export,
        qualify=_qualify,
    )


def _identity(
    root: Path, *, options: dict[str, object] | None = None
) -> tuple[dict[str, object], dict[str, object]]:
    return _build_conversion_identity(
        "a" * 64,
        _recipe(root),
        options,
        envelope_version=1,
        export_schema_version=1,
        skip_numerical_validation=False,
        working_directory=root,
    )


def test_conversion_identity_is_relocatable_but_tracks_declared_content(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "relocated"
    _write_recipe_files(first_root)
    _write_recipe_files(second_root)

    first, first_provenance = _identity(first_root, options={"z": [2], "a": True})
    second, second_provenance = _identity(second_root, options={"a": True, "z": [2]})

    assert first == second
    assert first_provenance["implementation_roots"] != second_provenance["implementation_roots"]
    assert "root" not in first["components"]["implementations"][0]
    assert first["sha256"] == sha256(_canonical_json(first["components"])).hexdigest()

    (second_root / "mapper.py").write_text("VALUE = 8\n", encoding="utf-8")
    changed, _ = _identity(second_root, options={"a": True, "z": [2]})
    assert changed["sha256"] != first["sha256"]


def test_conversion_identity_tracks_options_policy_schema_and_skip_choice(tmp_path: Path) -> None:
    _write_recipe_files(tmp_path)
    base, _ = _identity(tmp_path, options={"mode": "exact"})
    options, _ = _identity(tmp_path, options={"mode": "fast"})
    assert options["sha256"] != base["sha256"]

    recipe = _recipe(tmp_path)
    changed_policy = replace(
        recipe,
        qualification=replace(recipe.qualification, tolerances={"energy_rmse": 2e-5}),
    )
    policy_identity, _ = _build_conversion_identity(
        "a" * 64,
        changed_policy,
        {"mode": "exact"},
        envelope_version=1,
        export_schema_version=1,
        skip_numerical_validation=False,
        working_directory=tmp_path,
    )
    assert policy_identity["sha256"] != base["sha256"]

    changed_schema, _ = _build_conversion_identity(
        "a" * 64,
        recipe,
        {"mode": "exact"},
        envelope_version=2,
        export_schema_version=1,
        skip_numerical_validation=False,
        working_directory=tmp_path,
    )
    changed_export_schema, _ = _build_conversion_identity(
        "a" * 64,
        recipe,
        {"mode": "exact"},
        envelope_version=1,
        export_schema_version=2,
        skip_numerical_validation=False,
        working_directory=tmp_path,
    )
    changed_skip, _ = _build_conversion_identity(
        "a" * 64,
        recipe,
        {"mode": "exact"},
        envelope_version=1,
        export_schema_version=1,
        skip_numerical_validation=True,
        working_directory=tmp_path,
    )
    assert changed_schema["sha256"] != base["sha256"]
    assert changed_export_schema["sha256"] != base["sha256"]
    assert changed_skip["sha256"] != base["sha256"]


def test_file_extractor_must_be_declared_and_identity_roots_stay_provenance(
    tmp_path: Path,
) -> None:
    _write_recipe_files(tmp_path)
    (tmp_path / "outside.py").write_text("def extract(job): pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="included in declared"):
        _build_conversion_identity(
            "a" * 64,
            _recipe(tmp_path, extractor="./outside.py:extract"),
            None,
            envelope_version=1,
            export_schema_version=1,
            skip_numerical_validation=False,
            working_directory=tmp_path,
        )

    recipe = _recipe(tmp_path)
    other_callable_recipe = replace(recipe, map_export=_other_mapper)
    first, _ = _build_conversion_identity(
        "a" * 64,
        recipe,
        None,
        envelope_version=1,
        export_schema_version=1,
        skip_numerical_validation=False,
        working_directory=tmp_path,
    )
    second, _ = _build_conversion_identity(
        "a" * 64,
        other_callable_recipe,
        None,
        envelope_version=1,
        export_schema_version=1,
        skip_numerical_validation=False,
        working_directory=tmp_path,
    )
    assert first["sha256"] != second["sha256"]


def test_file_sha256_streams_source_contents(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"conversion-source")
    assert _file_sha256(source) == sha256(b"conversion-source").hexdigest()
