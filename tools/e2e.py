# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check representative converted models against their live upstream implementations."""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from tools._checkpoints import (
    CheckpointSpec,
    ResolvedCheckpoint,
    ensure_artifacts,
    load_manifest,
    resolve_cache_dir,
    select_models,
    sha256_file,
)
from tools._e2e import _native_outputs, compare_outputs
from tools._qualification_policy import (
    qualification_tolerances,
)

_ROOT = Path(__file__).resolve().parents[1]
_UPSTREAM_WORKER = _ROOT / "tools" / "_e2e_upstream_worker.py"
_DEFAULT_MODELS = (
    "aimnet2-wB97M-member-0",
    "mace-mpa-0",
    "sevennet-0-2024-07",
    "sevennet-omni",
)


def _parse_models(value: str | None) -> tuple[str, ...]:
    """Parse a unique model selection or return the default E2E model set.

    Parameters
    ----------
    value : str or None
        Comma-separated manifest identifiers, or ``None`` for defaults.

    Returns
    -------
    tuple[str, ...]
        Unique nonempty model identifiers in input order, or the default tuple.

    Raises
    ------
    ValueError
        If the supplied selection is empty or contains duplicates.
    """
    if value is None:
        return _DEFAULT_MODELS
    models = tuple(part.strip() for part in value.split(",") if part.strip())
    if not models or len(set(models)) != len(models):
        raise ValueError("--models must name one or more unique manifest model IDs")
    return models


def _parse_upstream_pythons(values: list[str] | None, families: set[str]) -> dict[str, Path]:
    """Resolve one existing isolated interpreter for each selected family.

    Parameters
    ----------
    values : list[str] or None
        Repeatable ``FAMILY=PATH`` command-line bindings.
    families : set[str]
        Model families selected for this qualification run.

    Returns
    -------
    dict[str, pathlib.Path]
        Interpreter paths keyed by selected family.

    Raises
    ------
    ValueError
        If a binding is malformed, duplicated, points to no file, or omits a
        selected family.
    """
    bindings: dict[str, Path] = {}
    for value in values or []:
        family, separator, raw_path = value.partition("=")
        path = Path(raw_path)
        if (
            not separator
            or family not in {"aimnet2", "mace", "sevennet"}
            or family in bindings
            or not raw_path
            or not path.is_file()
        ):
            raise ValueError("--upstream-python must be a unique FAMILY=PATH file binding")
        bindings[family] = path
    missing = sorted(families - set(bindings))
    if missing:
        raise ValueError(f"missing --upstream-python binding(s): {', '.join(missing)}")
    return bindings


def _upstream_outputs(
    *, spec: CheckpointSpec, source: Path, python: Path, device: str
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Run the isolated family worker and decode outputs and version metadata.

    Parameters
    ----------
    spec : CheckpointSpec
        Selected model family and task.
    source : pathlib.Path
        Verified source checkpoint passed to the upstream worker.
    python : pathlib.Path
        Locked family-specific upstream interpreter.
    device : str
        Device identifier passed to the upstream calculator.

    Returns
    -------
    tuple[dict[str, torch.Tensor], dict[str, str]]
        Reference output tensors and the upstream package-version mapping.

    Raises
    ------
    subprocess.CalledProcessError
        If the isolated worker exits unsuccessfully.
    RuntimeError
        If the worker does not emit a valid final JSON payload.
    """
    command = [
        str(python),
        str(_UPSTREAM_WORKER),
        "--family",
        spec.family,
        "--source",
        str(source),
        "--device",
        device,
    ]
    if spec.task is not None:
        command.extend(("--modal", spec.task))
    # The interpreter is explicit, and this repository-owned worker receives argv without a shell.
    completed = subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"upstream worker produced no JSON:\n{completed.stderr}")
    try:
        payload = json.loads(lines[-1])
        outputs = {name: torch.tensor(value) for name, value in payload["outputs"].items()}
        versions = {str(name): str(value) for name, value in payload["versions"].items()}
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"upstream worker ended without valid JSON:\n{completed.stdout}"
        ) from error
    return outputs, versions


def _tolerances(spec: CheckpointSpec) -> dict[str, float]:
    """Return the canonical parity limits for the selected model family.

    Parameters
    ----------
    spec : CheckpointSpec
        Model specification whose family selects any family-specific limits.

    Returns
    -------
    dict[str, float]
        Canonical per-family limits shared with conversion qualification.
    """
    return qualification_tolerances(spec.family)


def _git_revision() -> str | None:
    """Return the checkout revision, or None when the directory has no Git head."""
    # This fixed repository revision query resolves the trusted git tool through PATH, without a shell.
    completed = subprocess.run(  # noqa: S603
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _result(
    *, spec: CheckpointSpec, resolved: ResolvedCheckpoint, upstream_python: Path, device: str
) -> dict[str, Any]:
    """Run both implementations and assemble parity metrics with provenance.

    Parameters
    ----------
    spec : CheckpointSpec
        Selected model and family definition.
    resolved : ResolvedCheckpoint
        Verified source and converted native checkpoint paths and digests.
    upstream_python : pathlib.Path
        Locked upstream interpreter for the selected family.
    device : str
        Device identifier used for both implementations.

    Returns
    -------
    dict[str, Any]
        Qualification record with model, family, pass/fail status, failed output
        names, parity metrics, and source/native/runtime provenance.
    """
    reference, upstream_versions = _upstream_outputs(
        spec=spec, source=resolved.source, python=upstream_python, device=device
    )
    observed = _native_outputs(spec, resolved.native, torch.device(device))
    metrics, failures = compare_outputs(reference, observed, tolerances=_tolerances(spec))
    return {
        "model": spec.model,
        "family": spec.family,
        "status": "FAIL" if failures else "PASS",
        "failed_outputs": failures,
        "metrics": metrics,
        "provenance": {
            "source_sha256": spec.source_sha256,
            "native_sha256": sha256_file(resolved.native),
            "upstream_python": str(upstream_python.absolute()),
            "upstream_versions": upstream_versions,
            "git_revision": _git_revision(),
        },
    }


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse the selected checkpoints, device, and isolated upstream runtimes.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    argparse.Namespace
        Parsed model, cache, device, and repeatable ``family=interpreter`` options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", help="comma-separated manifest model IDs")
    parser.add_argument("--cache-dir", type=Path, help="checkpoint cache directory")
    parser.add_argument("--device", default="cuda", help="native and upstream CUDA device")
    parser.add_argument(
        "--upstream-python",
        action="append",
        metavar="FAMILY=PATH",
        help="locked upstream interpreter; repeat once for every selected family",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """Convert selected checkpoints and compare native/upstream energy, forces, and stress.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    int
        Zero when every selected model passes; one when any conversion or parity
        comparison fails.

    Raises
    ------
    RuntimeError
        If no usable CUDA device is available for qualification.
    """
    args = parse_args(arguments)
    selected = select_models(_parse_models(args.models), manifest=load_manifest())
    if any(spec.family == "uma" for spec in selected):
        print(
            "tools.e2e: UMA uses tools.qualify_uma; tools.e2e does not qualify UMA checkpoints",
            file=sys.stderr,
        )
        return 2
    if not torch.cuda.is_available():
        raise RuntimeError("tools.e2e requires a usable CUDA device")
    upstream_pythons = _parse_upstream_pythons(
        args.upstream_python, {spec.family for spec in selected}
    )
    cache_dir = resolve_cache_dir(args.cache_dir)
    failures = 0
    for spec in selected:
        try:
            # Conversion libraries and optional CUDA runtimes may print their
            # own status messages. Reserve stdout for one JSON row per model.
            with contextlib.redirect_stdout(sys.stderr):
                resolved = ensure_artifacts(
                    spec,
                    cache_dir=cache_dir,
                    upstream_python=upstream_pythons[spec.family],
                    force=True,
                )
                payload = _result(
                    spec=spec,
                    resolved=resolved,
                    upstream_python=upstream_pythons[spec.family],
                    device=args.device,
                )
            failures += int(payload["status"] != "PASS")
        except (
            FileNotFoundError,
            OSError,
            RuntimeError,
            ValueError,
            subprocess.CalledProcessError,
        ) as error:
            failures += 1
            payload = {
                "model": spec.model,
                "family": spec.family,
                "status": "FAIL",
                "error": str(error),
            }
        print(json.dumps(payload, sort_keys=True))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
