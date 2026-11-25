# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard-library-only entrypoint for isolated conversion workers."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object and reject keys repeated in the encoded document.

    Parameters
    ----------
    pairs : list[tuple[str, Any]]
        Object members supplied by ``json.loads`` in source order.

    Returns
    -------
    dict[str, Any]
        Decoded object with unique keys.

    Raises
    ------
    ValueError
        If the JSON object repeats a key.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    """Reject non-standard NaN and infinity tokens accepted by json.loads.

    Parameters
    ----------
    value : str
        Non-standard numeric token.

    Raises
    ------
    ValueError
        Always, because the token is not valid job JSON.
    """
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _load_file_module(path: Path) -> ModuleType:
    """Load the selected file and expose its directory for sibling imports.

    Parameters
    ----------
    path : pathlib.Path
        Absolute worker entry file.

    Returns
    -------
    types.ModuleType
        Loaded module containing the worker callable.

    Raises
    ------
    OSError
        If the selected file cannot be resolved or read.
    ImportError
        If Python cannot create a loader for the file or importing it fails.
    ValueError
        If the selected path does not identify a file.
    """
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"worker entry is not a file: {resolved}")
    entry_directory = str(resolved.parent)
    if entry_directory not in sys.path:
        sys.path.insert(0, entry_directory)
    module_name = "_nvalchemi_worker_" + hashlib.sha256(str(resolved).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load worker entry file: {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_callable(entry: str) -> Any:
    """Load and return the callable named by a module or absolute-file entry.

    Parameters
    ----------
    entry : str
        Explicit ``module:callable`` or absolute ``file:callable`` string.

    Returns
    -------
    Any
        Callable that receives the decoded worker job.

    Raises
    ------
    ImportError, AttributeError, TypeError, ValueError
        If the target, attribute path or callable cannot be loaded.
    """
    target, callable_name = entry.rsplit(":", 1)
    if not callable_name or not all(part.isidentifier() for part in callable_name.split(".")):
        raise ValueError("entry callable must be a dotted Python identifier")
    if target.startswith("/"):
        module = _load_file_module(Path(target))
    elif target and all(part.isidentifier() for part in target.split(".")):
        module = importlib.import_module(target)
    else:
        raise ValueError("entry must name a module or absolute Python file")
    callable_object = module
    for attribute in callable_name.split("."):
        callable_object = getattr(callable_object, attribute)
    if not callable(callable_object):
        raise TypeError(f"worker entry is not callable: {entry}")
    return callable_object


def _load_job(path: Path) -> dict[str, Any]:
    """Read one JSON object job and reject duplicate keys or non-finite values.

    Parameters
    ----------
    path : pathlib.Path
        Temporary JSON file written by the parent launcher.

    Returns
    -------
    dict[str, Any]
        Parsed job mapping passed as the worker's only argument.

    Raises
    ------
    OSError, json.JSONDecodeError, TypeError, ValueError
        If the file cannot be read or does not contain one valid JSON object.
    """
    job = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )
    if not isinstance(job, dict):
        raise TypeError("worker job must be a JSON object")
    return job


def main() -> None:
    """Load the explicit job and invoke its worker callable.

    Raises
    ------
    SystemExit
        If command-line arguments are invalid.
    ImportError, AttributeError, OSError, TypeError, ValueError
        If the worker entry or job cannot be loaded or decoded.

    Notes
    -----
    Exceptions raised by the selected worker callable propagate to the process.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", required=True)
    parser.add_argument("--job", required=True, type=Path)
    arguments = parser.parse_args()
    job = _load_job(arguments.job)
    _load_callable(arguments.entry)(job)
    # Extraction workers share this envelope; other upstream jobs own their outputs.
    if "export_schema_version" in job and isinstance(job.get("output_dir"), str):
        versions = {}
        for name in (
            "torch",
            "numpy",
            "safetensors",
            "cuequivariance",
            "e3nn",
            "fairchem-core",
            "aimnet",
            "mace-torch",
            "sevenn",
        ):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        environment = {"python": sys.version.split()[0], "packages": versions}
        (Path(job["output_dir"]) / "upstream_environment.json").write_text(
            json.dumps(environment, sort_keys=True), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
