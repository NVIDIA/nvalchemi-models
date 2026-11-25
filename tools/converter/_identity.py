# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private canonical JSON and content-identity helpers."""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath

from tools.converter._records import ImplementationIdentity


def _copy_json_value(value: object, active: set[int]) -> object:
    """Recursively detach one JSON value while rejecting cycles and extensions."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return value

    if isinstance(value, Mapping):
        identity = id(value)
        if identity in active:
            raise ValueError("JSON objects must not contain cycles")
        active.add(identity)
        try:
            copied: dict[str, object] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("JSON object keys must be strings")
                if key in copied:
                    raise ValueError(f"duplicate JSON object key: {key!r}")
                copied[key] = _copy_json_value(item, active)
            return copied
        finally:
            active.remove(identity)

    if isinstance(value, list):
        identity = id(value)
        if identity in active:
            raise ValueError("JSON arrays must not contain cycles")
        active.add(identity)
        try:
            return [_copy_json_value(item, active) for item in value]
        finally:
            active.remove(identity)

    raise TypeError(f"value of type {type(value).__name__} is not JSON-compatible")


def _copy_json_object(value: Mapping[str, object] | None) -> dict[str, object]:
    """Validate and detach an options mapping into ordinary JSON containers."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("options must be a mapping or None")
    result = _copy_json_value(value, set())
    if not isinstance(result, dict):
        raise TypeError("options must be a JSON object")
    return result


def _canonical_json(value: object) -> bytes:
    """Encode a JSON value with stable key order and scalar representation."""
    copied = _copy_json_value(value, set())
    return json.dumps(
        copied,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _normalized_identity_files(files: tuple[str, ...]) -> tuple[str, ...]:
    """Normalize, sort and validate the declared relative implementation paths.

    Parameters
    ----------
    files : tuple[str, ...]
        Explicit relative POSIX paths declared by an implementation identity.

    Returns
    -------
    tuple[str, ...]
        Unique normalized relative paths in lexical order.

    Raises
    ------
    ValueError
        If a path is absolute, escapes its root, uses unsupported separators,
        or duplicates another path after normalization.
    """
    normalized_files: list[str] = []
    seen: set[str] = set()
    for filename in files:
        if "\\" in filename or "\x00" in filename:
            raise ValueError(f"identity path must use relative POSIX syntax: {filename!r}")
        posix_path = PurePosixPath(filename)
        windows_path = PureWindowsPath(filename)
        if posix_path.is_absolute() or windows_path.drive:
            raise ValueError(f"identity path must be relative: {filename!r}")
        normalized = posixpath.normpath(filename)
        if normalized in ("", ".", "..") or normalized.startswith("../"):
            raise ValueError(f"identity path escapes its root: {filename!r}")
        if normalized in seen:
            raise ValueError(f"duplicate identity path: {normalized!r}")
        seen.add(normalized)
        normalized_files.append(normalized)
    return tuple(sorted(normalized_files))


def _implementation_identity(identity: ImplementationIdentity) -> dict[str, object]:
    """Resolve fresh content digests for explicitly declared implementation files.

    Parameters
    ----------
    identity : ImplementationIdentity
        Authored name, revision, root and relative file list.

    Returns
    -------
    dict[str, object]
        Identity fields, normalized sorted file paths, content SHA-256 and the
        resolved root path kept separately for provenance.

    Raises
    ------
    TypeError
        If ``identity`` is not an implementation identity record.
    ValueError
        If its root or any declared path is unavailable, duplicated or unsafe.
    """
    if not isinstance(identity, ImplementationIdentity):
        raise TypeError("identity must be an ImplementationIdentity")
    try:
        root = identity.root.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"implementation root is unavailable: {identity.root}") from error
    if not root.is_dir():
        raise ValueError(f"implementation root is not a directory: {root}")

    relative_files = _normalized_identity_files(identity.files)
    file_digests: list[dict[str, str]] = []
    for relative in relative_files:
        try:
            source = (root / Path(*PurePosixPath(relative).parts)).resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError(f"implementation file is unavailable: {relative}") from error
        if not source.is_relative_to(root):
            raise ValueError(f"implementation file escapes its root: {relative}")
        if not source.is_file():
            raise ValueError(f"implementation path is not a file: {relative}")
        digest = hashlib.sha256()
        try:
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as error:
            raise ValueError(f"cannot read implementation file: {relative}") from error
        file_digests.append({"path": relative, "sha256": digest.hexdigest()})

    content_digest = hashlib.sha256(_canonical_json(file_digests)).hexdigest()
    return {
        "name": identity.name,
        "revision": identity.revision,
        "files": list(relative_files),
        "sha256": content_digest,
        "root": str(root),
    }
