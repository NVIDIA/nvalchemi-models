# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Artifact and source identity shared by UMA qualification reports."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tools.converter._manifest import _file_sha256 as sha256_file

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ROOTS = ("nvalchemi_models", "tools/conversion")
# Checkout helpers outside tools/conversion that maintained recipes run.
_SOURCE_FILES = (
    "tools/_e2e.py",
    "tools/_e2e_systems.py",
    "tools/_e2e_upstream_worker.py",
    "tools/_qualification_identity.py",
    "tools/_qualification_policy.py",
    "tools/_qualification_report.py",
    "tools/_workloads.py",
    "tools/qualify_uma.py",
    "tools/qualify_uma_gradients.py",
)


def source_files(root: Path) -> tuple[str, ...]:
    """List the runtime and checkout conversion sources that define a conversion.

    Parameters
    ----------
    root : pathlib.Path
        Repository root against which the declared source paths are resolved.

    Returns
    -------
    tuple[str, ...]
        Sorted repository-relative POSIX paths of the existing files under the
        package and ``tools/conversion``, plus the declared checkout helpers.
    """
    paths = {path for directory in _SOURCE_ROOTS for path in (root / directory).rglob("*.py")}
    paths.update(root / relative for relative in _SOURCE_FILES)
    return tuple(sorted(path.relative_to(root).as_posix() for path in paths if path.is_file()))


def source_file_manifest(root: Path) -> dict[str, Any]:
    """Hash the runtime and checkout conversion Python sources.

    Parameters
    ----------
    root : pathlib.Path
        Repository root against which the declared source paths are resolved.

    Returns
    -------
    dict[str, Any]
        Ordering description, sorted repository-relative file records containing
        SHA-256 digests, and a combined digest over path/content pairs. Missing
        paths are omitted from the source list.
    """
    relative_paths = source_files(root)
    digest = hashlib.sha256()
    entries: list[dict[str, str]] = []
    for relative in relative_paths:
        path_bytes = relative.encode("utf-8")
        file_digest = bytes.fromhex(sha256_file(root / relative))
        digest.update(len(path_bytes).to_bytes(8, "big"))
        digest.update(path_bytes)
        digest.update(file_digest)
        entries.append({"path": relative, "sha256": file_digest.hex()})
    return {
        "ordering": "sorted repository-relative POSIX paths",
        "files": entries,
        "sha256": digest.hexdigest(),
    }


def _package_identity() -> dict[str, Any]:
    """Record installed distribution versions without requiring a source checkout."""
    versions = {}
    for name in ("nvalchemi-models", "torch", "cuequivariance", "nvalchemi-toolkit-ops"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"kind": "package", "versions": versions}


def _file_identity(path: Path) -> dict[str, Any]:
    """Return a resolved file path and digest, recording unavailable files.

    Parameters
    ----------
    path : pathlib.Path
        Artifact path to identify.

    Returns
    -------
    dict[str, Any]
        Absolute resolved path and its lowercase SHA-256 digest, or ``None``
        when the resolved path is not a regular file.
    """
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved) if resolved.is_file() else None,
    }


def build_qualification_identity(
    *,
    root: Path,
    checkpoint: Path,
    source: Path | None,
    source_provenance: Mapping[str, Any],
    device: str,
    fixture: Mapping[str, Any],
    tasks: Any,
    tolerances: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the auditable UMA qualification identity and admission failures.

    Parameters
    ----------
    root : pathlib.Path
        Repository root containing the package and the checkout conversion tools.
    checkpoint : pathlib.Path
        Native checkpoint being qualified.
    source : pathlib.Path or None
        Optional upstream source artifact to compare with recorded provenance.
    source_provenance : mapping of str to Any
        Native checkpoint provenance containing source digest and model class.
    device : str
        Device spelling used for qualification.
    fixture : mapping of str to Any
        Fixture selection and version information for the report identity.
    tasks : Any
        Task selection recorded in the qualification report.
    tolerances : mapping of str to Any
        Fixed comparison thresholds included in the report identity.
    environment : mapping of str to Any
        Runtime/upstream environment metadata to include in the identity.

    Returns
    -------
    dict[str, Any]
        Native/source artifact identities, source provenance status, source contents
        and installed package versions, execution inputs, and a list of identity
        failures. Missing or mismatched artifacts are reported in that list
        rather than raising.

    Raises
    ------
    OSError
        If a required existing artifact or source file cannot be read.
    """
    provenance_digest = source_provenance.get("source_sha256")
    provenance_valid = (
        (
            isinstance(provenance_digest, str)
            and _SHA256_PATTERN.fullmatch(provenance_digest) is not None
        )
        and isinstance(source_provenance.get("source_model_class"), str)
        and bool(source_provenance.get("source_model_class"))
    )
    actual_source = _file_identity(source) if source is not None else None
    source_matches = None
    if actual_source is not None:
        source_matches = (
            actual_source["sha256"] is not None and actual_source["sha256"] == provenance_digest
        )

    failures: list[str] = []
    if not provenance_valid:
        failures.append("native checkpoint is missing valid source provenance identity or digest")
    checkpoint_identity = _file_identity(checkpoint)
    if checkpoint_identity["sha256"] is None:
        failures.append("native checkpoint identity is unavailable")
    if actual_source is not None and actual_source["sha256"] is None:
        failures.append("supplied source identity is unavailable")
    elif source_matches is False:
        failures.append("supplied source SHA-256 does not match native checkpoint provenance")

    return {
        "native_checkpoint": checkpoint_identity,
        "source_artifact": actual_source,
        "source_provenance": {
            "source_model_class": source_provenance.get("source_model_class"),
            "source_sha256": provenance_digest,
            "export_schema_version": source_provenance.get("export_schema_version"),
            "valid": provenance_valid,
        },
        "source_matches_provenance": source_matches,
        "package": _package_identity(),
        "source_files": source_file_manifest(root),
        "environment": dict(environment),
        "device": device,
        "fixture": dict(fixture),
        "tasks": tasks,
        "tolerances": dict(tolerances),
        "identity_failures": failures,
    }
