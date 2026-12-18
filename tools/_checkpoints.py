# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verified checkpoint cache for the compact capacity benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlopen

_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = _ROOT / "tools" / "checkpoints.v1.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "nvalchemi_models" / "checkpoints" / "v1"
_SHA256_LENGTH = 64


@dataclass(frozen=True)
class CheckpointSpec:
    """Manifest entry for one source checkpoint and its native conversion route.

    Attributes
    ----------
    model : str
        Stable manifest identifier and native cache basename.
    family : str
        Model family selected by the converter and benchmark adapter.
    task : str or None
        Optional task name used when loading a multi-task checkpoint.
    source_url : str
        URL from which the source artifact is fetched.
    source_sha256 : str
        Expected lowercase SHA-256 digest verified before use.
    source_filename : str
        Contained cache filename for the source artifact.
    conversion : str
        Family-specific conversion route, required to equal ``family``.
    selection : str
        ``default`` entries participate in unfiltered selection; ``explicit``
        entries require their model ID to be named.
    """

    model: str
    family: str
    task: str | None
    source_url: str | None
    source_sha256: str
    source_filename: str
    conversion: str
    selection: str = "default"


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Verified source and native checkpoint paths ready for a benchmark adapter.

    Attributes
    ----------
    spec : CheckpointSpec
        Manifest metadata for the selected model.
    source : pathlib.Path
        Cached source artifact whose digest matches ``spec.source_sha256``.
    native : pathlib.Path
        Native checkpoint path produced or reused by the conversion route.
    native_cache_status : str
        Actual cache decision returned by the conversion transaction.
    """

    spec: CheckpointSpec
    source: Path
    native: Path
    native_cache_status: str = "reused"


def sha256_file(path: Path) -> str:
    """Compute a streaming SHA-256 digest for a file.

    Parameters
    ----------
    path : pathlib.Path
        File whose bytes are hashed.

    Returns
    -------
    str
        Lowercase 64-character SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_cache_dir() -> Path:
    """Return the user cache location when no explicit cache is configured."""
    return DEFAULT_CACHE_DIR


def resolve_cache_dir(value: Path | None = None) -> Path:
    """Resolve cache location using explicit, environment, then default precedence.

    Parameters
    ----------
    value : pathlib.Path or None, optional
        Explicit command-line cache directory, if supplied.

    Returns
    -------
    pathlib.Path
        Expanded user cache path selected from ``value``, the cache environment
        variable, or :func:`default_cache_dir`.
    """
    if value is not None:
        return value.expanduser()
    configured = os.environ.get("NVALCHEMI_MODELS_CHECKPOINT_CACHE")
    return Path(configured).expanduser() if configured else default_cache_dir()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> tuple[CheckpointSpec, ...]:
    """Load and validate the versioned checkpoint manifest.

    Parameters
    ----------
    path : pathlib.Path, default=DEFAULT_MANIFEST
        Tracked manifest JSON path.

    Returns
    -------
    tuple[CheckpointSpec, ...]
        Unique supported model entries in manifest order.

    Raises
    ------
    OSError
        If the manifest cannot be read.
    ValueError
        If the JSON schema, entries, model IDs, or source filenames are invalid.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"checkpoint manifest is invalid JSON: {path}") from error
    if not isinstance(document, dict) or set(document) != {"schema_version", "models"}:
        raise ValueError("checkpoint manifest has an invalid field set")
    if document["schema_version"] != 1 or not isinstance(document["models"], list):
        raise ValueError("checkpoint manifest schema is invalid")
    specs = tuple(_parse_spec(value) for value in document["models"])
    if not specs or len({spec.model for spec in specs}) != len(specs):
        raise ValueError("checkpoint manifest must declare one or more unique models")
    if len({spec.source_filename for spec in specs}) != len(specs):
        raise ValueError("checkpoint manifest source filenames must be unique")
    return specs


def select_models(
    models: Iterable[str] | None, *, manifest: tuple[CheckpointSpec, ...]
) -> tuple[CheckpointSpec, ...]:
    """Select manifest entries by model ID while preserving manifest order.

    Parameters
    ----------
    models : Iterable[str] or None
        Requested model IDs, or ``None`` to select default entries.
    manifest : tuple[CheckpointSpec, ...]
        Validated checkpoint manifest.

    Returns
    -------
    tuple[CheckpointSpec, ...]
        Selected specifications in manifest order.

    Raises
    ------
    ValueError
        If the selection is empty, contains duplicate IDs, or includes an unknown ID.
    """
    if models is None:
        return tuple(spec for spec in manifest if spec.selection == "default")
    requested = tuple(models)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("--models must name one or more unique manifest model IDs")
    by_model = {spec.model: spec for spec in manifest}
    unknown = sorted(set(requested) - set(by_model))
    if unknown:
        raise ValueError(f"unknown benchmark model(s): {', '.join(unknown)}")
    return tuple(spec for spec in manifest if spec.model in set(requested))


def select_model(
    model: str, family: str, *, manifest: tuple[CheckpointSpec, ...]
) -> CheckpointSpec:
    """Select one manifest entry and require the requested model family.

    Parameters
    ----------
    model : str
        Manifest model ID.
    family : str
        Family required by the calling converter.
    manifest : tuple[CheckpointSpec, ...]
        Validated checkpoint manifest.

    Returns
    -------
    CheckpointSpec
        The matching model specification.

    Raises
    ------
    ValueError
        If the model is unknown or belongs to another family.
    """
    spec = select_models((model,), manifest=manifest)[0]
    if spec.family != family:
        raise ValueError(f"{model} is a {spec.family} checkpoint, not {family}")
    return spec


def download_verified(spec: CheckpointSpec, cache_dir: Path) -> Path:
    """Return a SHA-256-verified source file, fetching atomically when needed.

    Existing cache content is reused only when its digest matches the manifest.
    New downloads are written to a temporary file and replace the cache entry only
    after the same digest check succeeds.

    Parameters
    ----------
    spec : CheckpointSpec
        Source URL, expected digest, and contained cache filename.
    cache_dir : pathlib.Path
        Directory holding source and native checkpoint artifacts.

    Returns
    -------
    pathlib.Path
        Verified cached source path.

    Raises
    ------
    ValueError
        If downloaded bytes do not match the manifest digest.
    OSError
        If the download or cache write fails.
    """
    destination = cache_dir / spec.source_filename
    if destination.is_file() and sha256_file(destination) == spec.source_sha256:
        return destination
    if spec.source_url is None:
        if not destination.is_file():
            raise FileNotFoundError(
                f"local-only source {spec.source_filename!r} is missing from cache {cache_dir}"
            )
        raise ValueError(f"cached source checksum differs for {spec.model}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with urlopen(spec.source_url) as response:  # noqa: S310 - hash verification is mandatory.
                shutil.copyfileobj(response, handle)
            handle.flush()
            os.fsync(handle.fileno())
            if sha256_file(temporary) != spec.source_sha256:
                raise ValueError(f"download checksum differs for {spec.model}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def ensure_artifacts(
    spec: CheckpointSpec,
    *,
    cache_dir: Path,
    upstream_python: Path | None = None,
    force: bool = False,
) -> ResolvedCheckpoint:
    """Resolve a verified source through its maintained conversion transaction.

    Parameters
    ----------
    spec : CheckpointSpec
        Model entry describing source integrity and conversion route.
    cache_dir : pathlib.Path
        Directory for source, temporary, and native checkpoint files.
    upstream_python : pathlib.Path or None, optional
        Family-specific isolated upstream interpreter required by converters.
    force : bool, default=False
        Rebuild the native checkpoint even if a cached native file exists.

    Returns
    -------
    ResolvedCheckpoint
        Verified source and ready native checkpoint paths.

    Raises
    ------
    RuntimeError
        If conversion does not create a nonempty native checkpoint.
    ValueError
        If source verification or conversion metadata validation fails.
    """
    source = download_verified(spec, cache_dir)
    native = cache_dir / f"{spec.model}.safetensors"
    from tools.conversion import get_recipe
    from tools.converter._driver import _convert_checkpoint_with_status

    outcome = _convert_checkpoint_with_status(
        source,
        native,
        recipe=get_recipe(spec.conversion),
        upstream_python=upstream_python,
        options={"task": spec.task} if spec.task is not None else {},
        reconvert=force,
    )
    return ResolvedCheckpoint(spec, source, outcome.path, outcome.cache_status)


def _parse_spec(value: Any) -> CheckpointSpec:
    """Validate and normalize one manifest checkpoint entry.

    Parameters
    ----------
    value : Any
        Parsed JSON value for one checkpoint entry.

    Returns
    -------
    CheckpointSpec
        Typed entry with validated family, source URL, digest, filename, and task.

    Raises
    ------
    ValueError
        If fields, family, digest, task, or contained filenames violate the schema.
    """
    expected = {
        "model",
        "family",
        "task",
        "source",
        "conversion",
    }
    if (
        not isinstance(value, dict)
        or set(value) - (expected | {"selection"})
        or not expected <= set(value)
    ):
        raise ValueError("checkpoint entry has an invalid field set")
    source = value["source"]
    if not isinstance(source, dict) or set(source) != {
        "url",
        "sha256",
        "filename",
    }:
        raise ValueError("checkpoint source has an invalid field set")
    strings = {
        "model": value["model"],
        "family": value["family"],
        "source.filename": source["filename"],
        "conversion": value["conversion"],
    }
    if any(not isinstance(item, str) or not item for item in strings.values()):
        raise ValueError("checkpoint entry has an invalid string")
    family = value["family"]
    source_url = source["url"]
    if family not in {"sevennet", "aimnet2", "mace", "uma"}:
        raise ValueError("checkpoint entry has an unknown family")
    if value["conversion"] not in {"sevennet", "aimnet2", "mace", "uma"}:
        raise ValueError("checkpoint entry has an unknown conversion")
    if value["conversion"] != value["family"]:
        raise ValueError("checkpoint conversion must match its family")
    selection = value.get("selection", "default")
    if not isinstance(selection, str) or selection not in {"default", "explicit"}:
        raise ValueError("checkpoint selection must be 'default' or 'explicit'")
    if family == "uma":
        if source_url is not None:
            raise ValueError("UMA checkpoint sources must be local-only")
    elif not isinstance(source_url, str) or not source_url:
        raise ValueError("network-backed checkpoint source URL must be a non-empty string")
    digest = source["sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("checkpoint source SHA-256 is invalid")
    if value["task"] is not None and (not isinstance(value["task"], str) or not value["task"]):
        raise ValueError("checkpoint task must be null or a non-empty string")
    for filename in (value["model"], source["filename"]):
        candidate = Path(filename)
        if candidate.name != filename or candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("checkpoint cache filenames must be plain contained names")
    return CheckpointSpec(
        model=value["model"],
        family=value["family"],
        task=value["task"],
        source_url=source_url,
        source_sha256=digest,
        source_filename=source["filename"],
        conversion=value["conversion"],
        selection=selection,
    )
