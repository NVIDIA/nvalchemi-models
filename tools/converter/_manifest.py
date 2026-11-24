# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private source and recipe identity composition for conversion caching."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tools.converter._identity import (
    _canonical_json,
    _copy_json_object,
    _implementation_identity,
)
from tools.converter._records import ConversionRecipe


def _file_sha256(path: Path) -> str:
    """Hash a verified source file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_conversion_identity(
    source_sha256: str,
    recipe: ConversionRecipe,
    options: Mapping[str, object] | None,
    *,
    envelope_version: int,
    export_schema_version: int,
    skip_numerical_validation: bool,
    working_directory: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build relocatable cache identity and separate root provenance.

    Parameters
    ----------
    source_sha256 : str
        Lowercase SHA-256 digest of the verified source checkpoint.
    recipe : ConversionRecipe
        Fixed family, construction, extractor, mapper and qualification policy.
    options : object
        Caller options copied and validated as a JSON object.
    envelope_version : int
        Native envelope version targeted by this conversion.
    export_schema_version : int
        Version of the standalone upstream export hand-off schema.
    skip_numerical_validation : bool
        Explicit qualification-skip choice, included in cache identity.
    working_directory : pathlib.Path
        Caller directory used to resolve relative file extractor entries.

    Returns
    -------
    tuple of dict of str to object
        Complete identity record and provenance containing resolved implementation
        roots. Absolute roots are excluded from the identity record.

    Raises
    ------
    TypeError
        If the recipe, options or path inputs have the wrong type.
    ValueError
        If source/version/skip fields are invalid or an extractor file is not
        included in declared implementation identities.
    """
    if not isinstance(recipe, ConversionRecipe):
        raise TypeError("recipe must be a ConversionRecipe")
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise ValueError("source_sha256 must be a lowercase SHA-256 hex digest")
    if type(envelope_version) is not int or envelope_version < 1:
        raise ValueError("envelope_version must be a positive integer")
    if type(export_schema_version) is not int or export_schema_version < 1:
        raise ValueError("export_schema_version must be a positive integer")
    if type(skip_numerical_validation) is not bool:
        raise TypeError("skip_numerical_validation must be a bool")
    if not isinstance(working_directory, Path):
        raise TypeError("working_directory must be a pathlib.Path")

    canonical_options = _copy_json_object(options)
    implementation_entries: list[dict[str, object]] = []
    implementation_roots: list[dict[str, str]] = []
    file_owners: dict[Path, list[dict[str, str]]] = {}
    for declared in recipe.identities:
        resolved = _implementation_identity(declared)
        root = Path(str(resolved["root"]))
        files = [str(filename) for filename in resolved["files"]]
        implementation_entries.append(
            {
                "name": str(resolved["name"]),
                "revision": str(resolved["revision"]),
                "files": files,
                "sha256": str(resolved["sha256"]),
            }
        )
        implementation_roots.append(
            {
                "name": str(resolved["name"]),
                "revision": str(resolved["revision"]),
                "root": str(root),
            }
        )
        for relative in files:
            absolute = (root / relative).resolve(strict=True)
            file_owners.setdefault(absolute, []).append(
                {"identity": str(resolved["name"]), "path": relative}
            )

    implementation_entries.sort(key=_canonical_json)
    implementation_roots.sort(key=lambda entry: (entry["name"], entry["revision"], entry["root"]))
    extractor = _extractor_identity(recipe.extractor, working_directory, file_owners)
    policy = recipe.qualification
    components: dict[str, object] = {
        "identity_version": 1,
        "source_sha256": source_sha256,
        "model_type": recipe.model_type,
        "recipe": {
            "name": recipe.name,
            "revision": recipe.revision,
            "extractor": extractor,
            "mapper": _callable_identity(recipe.map_export),
            "qualifier": None if recipe.qualify is None else _callable_identity(recipe.qualify),
        },
        "options": canonical_options,
        "implementations": implementation_entries,
        "target": {
            "envelope_version": envelope_version,
            "construction_version": recipe.construction_version,
            "export_schema_version": export_schema_version,
        },
        "construction_device": recipe.construction_device,
        "qualification": {
            "routes": list(policy.routes),
            "comparator_revision": policy.comparator_revision,
            "tolerances": dict(policy.tolerances),
            "devices": dict(policy.devices),
        },
        "skip_numerical_validation": skip_numerical_validation,
    }
    identity = {
        "identity_version": 1,
        "sha256": hashlib.sha256(_canonical_json(components)).hexdigest(),
        "components": components,
    }
    provenance: dict[str, object] = {"implementation_roots": implementation_roots}
    return identity, provenance


def _extractor_identity(
    entry: str,
    working_directory: Path,
    file_owners: dict[Path, list[dict[str, str]]],
) -> dict[str, object]:
    """Represent a module or declared file entry without an absolute root."""
    target, callable_name = entry.split(":", 1)
    if target.startswith("/") or "/" in target or "\\" in target or target.endswith(".py"):
        path = Path(target).expanduser()
        if not path.is_absolute():
            path = working_directory / path
        resolved = path.resolve(strict=True)
        owners = file_owners.get(resolved)
        if not owners:
            raise ValueError(
                "extractor file must be included in declared implementation identities"
            )
        return {
            "kind": "file",
            "callable": callable_name,
            "implementation_files": sorted(
                owners, key=lambda owner: (owner["identity"], owner["path"])
            ),
        }
    return {"kind": "module", "entry": entry}


def _callable_identity(callback: Any) -> str:
    """Return a stable module-qualified name for a declared recipe callback."""
    module = getattr(callback, "__module__", type(callback).__module__)
    qualified = getattr(callback, "__qualname__", type(callback).__qualname__)
    return f"{module}:{qualified}"
