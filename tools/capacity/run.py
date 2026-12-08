# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure native E/F/S execution using upstream correctness references."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from tools._checkpoints import (
    CheckpointSpec,
    ensure_artifacts,
    load_manifest,
    resolve_cache_dir,
    select_models,
    sha256_file,
)

from ._child import child_main, run_child_batch
from ._common import progress, runtime_versions
from ._protocol import FASTF32_MODELS, MODES, BenchmarkRequest, Execution, Timing, execution_for
from ._validation import tolerances_for

__all__ = (
    "LADDER",
    "BenchmarkRequest",
    "Execution",
    "Timing",
    "execution_for",
    "main",
    "parse_args",
    "parse_atoms",
    "parse_models",
    "parse_upstream_pythons",
    "run",
)

ROOT = Path(__file__).resolve().parents[2]

LADDER = (576, 1125, 2268, 4608, 9000, 18252, 36864, 72000)
_UMA_M_MODEL = "uma-m-1p1-omat"


def _model_modes(spec: CheckpointSpec) -> tuple[str, ...]:
    """Return only modes supported by the selected checkpoint representation."""
    if spec.family == "uma":
        if spec.model == _UMA_M_MODEL:
            return ("EFS",)
        if spec.model == "uma-s-1p2p1-omat":
            return MODES
        raise ValueError(f"unsupported UMA capacity checkpoint: {spec.model}")
    return MODES


def _uma_representation(spec: CheckpointSpec) -> str | None:
    """Return the fixed MoLE representation for a catalogued UMA checkpoint."""
    if spec.family != "uma":
        return None
    if spec.model == _UMA_M_MODEL:
        return "merged"
    if spec.model == "uma-s-1p2p1-omat":
        return "unmerged"
    raise ValueError(f"unsupported UMA capacity checkpoint: {spec.model}")


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    """Parse capacity-run output, workload, timing, and interpreter options.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    argparse.Namespace
        Parsed output path, model and size selections, cache/device settings,
        timing controls, upstream interpreter bindings, and hidden child payload.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new JSONL result file")
    parser.add_argument(
        "--force", action="store_true", help="replace an existing output after a complete run"
    )
    parser.add_argument("--models", help="comma-separated manifest model IDs")
    parser.add_argument(
        "--fastf32",
        action="store_true",
        help="add optimized native EFS for supported UMA and MACE models",
    )
    parser.add_argument("--atoms", help="comma-separated alpha-quartz atom counts")
    parser.add_argument("--cache-dir", type=Path, help="checkpoint cache directory")
    parser.add_argument(
        "--reconvert",
        action="store_true",
        help="rebuild selected native checkpoints before qualification",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmups", type=int, default=3, help="native warmups per selected point")
    parser.add_argument("--samples", type=int, default=3, help="native samples per selected point")
    parser.add_argument(
        "--min-elapsed-ms", type=float, default=200.0, help="minimum native sample time per point"
    )
    parser.add_argument(
        "--upstream-python",
        action="append",
        metavar="FAMILY=PATH",
        help="upstream interpreter for the 576-atom correctness reference; repeat per family",
    )
    parser.add_argument("--_child", type=str, help=argparse.SUPPRESS)
    return parser.parse_args(arguments)


def parse_models(value: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated model selection while preserving its order.

    Parameters
    ----------
    value : str or None
        Comma-separated manifest IDs, or ``None`` to select all supported models.

    Returns
    -------
    tuple[str, ...] or None
        Unique nonempty model IDs in the supplied order, or ``None`` when omitted.

    Raises
    ------
    ValueError
        If the selection is empty or contains duplicate model IDs.
    """
    if value is None:
        return None
    models = tuple(part.strip() for part in value.split(",") if part.strip())
    if not models or len(set(models)) != len(models):
        raise ValueError("--models must name unique model IDs")
    return models


def parse_atoms(value: str | None) -> tuple[int, ...]:
    """Parse requested atom counts as a unique subset of the workload ladder.

    Parameters
    ----------
    value : str or None
        Comma-separated integer atom counts, or ``None`` to use the full ladder.

    Returns
    -------
    tuple[int, ...]
        Requested atom counts in input order, or the default ladder.

    Raises
    ------
    ValueError
        If a count is not an integer or the values are not a unique subset of the
        declared alpha-quartz ladder.
    """
    if value is None:
        return LADDER
    try:
        atoms = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise ValueError("--atoms must contain comma-separated integers") from error
    if not atoms or len(set(atoms)) != len(atoms) or any(atom not in LADDER for atom in atoms):
        raise ValueError(f"--atoms must be a unique subset of {','.join(map(str, LADDER))}")
    return atoms


def run(arguments: argparse.Namespace) -> list[dict[str, Any]]:
    """Qualify native parity against upstream at 576 atoms and measure native workloads.

    Every run checks energy, forces, and stress against one upstream 576-atom
    reference point. Timing rows are collected only for the requested native
    model, size, and mode combinations.

    Parameters
    ----------
    arguments : argparse.Namespace
        Parsed CLI configuration for model IDs, atom counts, timing, output device,
        cache, and upstream interpreters.

    Returns
    -------
    list[dict[str, Any]]
        JSON-compatible native measurement rows with qualification status and
        provenance. Upstream correctness results gate qualification but are not
        included.

    Raises
    ------
    ValueError
        If timing values or selected model, workload, or interpreter bindings are
        invalid.
    """
    timing = Timing(arguments.warmups, arguments.samples, arguments.min_elapsed_ms)
    if timing.warmups < 0 or timing.samples < 1 or timing.min_elapsed_ms < 0:
        raise ValueError("timing values must be non-negative and --samples must be positive")
    selected = select_models(parse_models(arguments.models), manifest=load_manifest())
    fastf32 = bool(getattr(arguments, "fastf32", False))
    if fastf32 and not any(spec.model in FASTF32_MODELS for spec in selected):
        raise ValueError("--fastf32 requires at least one supported UMA or MACE model")
    atoms = parse_atoms(arguments.atoms)
    cache_dir = resolve_cache_dir(arguments.cache_dir)
    upstream_python = parse_upstream_pythons(
        arguments.upstream_python, {spec.family for spec in selected}
    )
    progress(
        f"starting {len(selected)} model(s) at {len(atoms)} requested size(s) on {arguments.device}"
    )
    rows: list[dict[str, Any]] = []
    for model_index, spec in enumerate(selected, start=1):
        measure_fastf32 = fastf32 and spec.model in FASTF32_MODELS
        prefix = f"model {model_index}/{len(selected)} {spec.model}"
        progress(f"{prefix}: preparing source and native checkpoints")
        try:
            resolved = ensure_artifacts(
                spec,
                cache_dir=cache_dir,
                upstream_python=upstream_python[spec.family],
                force=getattr(arguments, "reconvert", False),
            )
        except (
            FileNotFoundError,
            RuntimeError,
            ValueError,
            OSError,
            subprocess.CalledProcessError,
        ) as error:
            reason = _artifact_error_message(error)
            progress(f"{prefix}: unavailable: {reason}")
            rows.extend(_unavailable_rows(spec, atoms, reason, arguments.device))
            if measure_fastf32:
                rows.extend(
                    _unavailable_rows(
                        spec,
                        atoms,
                        reason,
                        arguments.device,
                        mode="EFS",
                        variant="fastf32",
                    )
                )
            continue
        native_checkpoint_status = resolved.native_cache_status
        provenance = _provenance(resolved, native_checkpoint_status=native_checkpoint_status)
        native_qualified = True
        for mode in _model_modes(spec):
            upstream = BenchmarkRequest(
                spec.model,
                spec.family,
                str(resolved.source),
                spec.task,
                arguments.device,
                timing,
                execution_for(spec.family, "upstream", mode),
                charge=0 if spec.family == "uma" else None,
                spin_multiplicity=1 if spec.family == "uma" else None,
                unpaired_spin=0 if spec.family == "uma" else None,
                representation=_uma_representation(spec),
            )
            native = replace(
                upstream,
                checkpoint_path=str(resolved.native),
                execution=execution_for(spec.family, "native", mode),
            )
            progress(f"{prefix}: upstream correctness reference {mode}")
            upstream_outcomes = run_child_batch(upstream_python[spec.family], [upstream.point(576)])
            if spec.family == "uma" and upstream_outcomes:
                source_runtime = upstream_outcomes[0].get("versions")
                if isinstance(source_runtime, dict):
                    provenance["source_runtime"] = dict(source_runtime)
            progress(
                f"{prefix}: upstream correctness reference {mode}: {_outcome_summary(upstream_outcomes)}"
            )
            candidate = upstream_outcomes[0] if upstream_outcomes else {}
            if candidate.get("status") != "PASS" or not isinstance(
                candidate.get("validation_outputs"), dict
            ):
                if mode == "EFS":
                    native_qualified = False
                progress(f"{prefix}: native candidate {mode}: skipped; upstream reference failed")
                rows.extend(
                    _unavailable_rows(
                        spec,
                        atoms,
                        _reference_failure_reason(candidate),
                        arguments.device,
                        mode=mode,
                        provenance=provenance,
                    )
                )
                if measure_fastf32 and mode == "EFS":
                    rows.extend(_fastf32_rows(spec, native, atoms, [], provenance))
                continue
            if mode == "training" and not native_qualified:
                progress(
                    f"{prefix}: native candidate {mode}: skipped; native E/F/S qualification failed"
                )
                rows.extend(
                    _unavailable_rows(
                        spec,
                        atoms,
                        "native E/F/S qualification failed",
                        arguments.device,
                        mode=mode,
                        provenance=provenance,
                    )
                )
                continue
            progress(f"{prefix}: native candidate {mode} ({native.execution.execution})")
            native_outcomes = _measure(
                Path(sys.executable),
                native,
                atoms,
                expected=candidate["validation_outputs"],
                tolerances=tolerances_for(spec),
            )
            rows.extend(_rows(spec, native, atoms, native_outcomes, provenance))
            progress(f"{prefix}: native candidate {mode}: {_outcome_summary(native_outcomes)}")
            if mode == "EFS" and (
                not native_outcomes or native_outcomes[0].get("status") != "PASS"
            ):
                native_qualified = False
            if measure_fastf32 and mode == "EFS":
                rows.extend(_fastf32_rows(spec, native, atoms, native_outcomes, provenance))
    progress(f"finished: collected {len(rows)} result row(s)")
    return rows


def _fastf32_tolerances(atom_count: int, *, family: str) -> dict[str, dict[str, float]]:
    """Return the model family's parity limits against its canonical EFS."""
    if family == "mace":
        energy = 1e-5 * atom_count
        return {
            "energy": {"max_abs": energy, "rms": energy},
            "forces": {"max_abs": 1e-5, "rms": 1e-5, "relative_rms": 5e-5},
            "stress": {"max_abs": 1e-6, "rms": 1e-6, "relative_rms": 2e-4},
        }
    if family != "uma":
        raise ValueError(f"unsupported FastF32 capacity family: {family}")
    return {
        name: {
            "max_abs": 5e-5 * (atom_count if name == "energy" else 1),
            "rms": 5e-5 * (atom_count if name == "energy" else 1),
            "relative": 0.0,
        }
        for name in ("energy", "forces", "stress")
    }


def _fastf32_rows(
    spec: CheckpointSpec,
    canonical: BenchmarkRequest,
    atoms: tuple[int, ...],
    canonical_outcomes: list[dict[str, Any]],
    provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Qualify one optimized series against this checkpoint's canonical EFS."""
    request = replace(
        canonical, execution=execution_for(spec.family, "native", "EFS", variant="fastf32")
    )
    if (
        not canonical_outcomes
        or canonical_outcomes[0].get("status") != "PASS"
        or not isinstance(canonical_outcomes[0].get("validation_outputs"), dict)
    ):
        return _unavailable_rows(
            spec,
            atoms,
            "native canonical validation did not produce E/F/S outputs",
            request.device,
            mode="EFS",
            provenance=provenance,
            variant="fastf32",
        )
    progress(f"{spec.model}: FastF32 candidate EFS (compiled)")
    outcomes = _measure(
        Path(sys.executable),
        request,
        atoms,
        expected=canonical_outcomes[0]["validation_outputs"],
        tolerances=_fastf32_tolerances(576, family=spec.family),
    )
    if spec.family == "uma":
        provenance = {
            **provenance,
            "validation_reference": {
                "implementation": "native",
                "variant": "nvalchemi_models",
                "execution": "compiled",
                "compile_derivatives": True,
                "precision": "strict_fp32",
                "atom_count": 576,
            },
        }
    progress(f"{spec.model}: FastF32 candidate EFS: {_outcome_summary(outcomes)}")
    return _rows(spec, request, atoms, outcomes, provenance)


def parse_upstream_pythons(values: list[str] | None, families: set[str]) -> dict[str, Path]:
    """Resolve explicit upstream interpreter bindings for the selected families.

    Parameters
    ----------
    values : list[str] or None
        Repeated ``family=path`` options supplied on the command line.
    families : set[str]
        Upstream model families required by the selected benchmark models.

    Returns
    -------
    dict[str, pathlib.Path]
        Existing interpreter paths keyed by family.

    Raises
    ------
    ValueError
        If a binding is malformed, duplicated, points to a missing file, names an
        unsupported family, or omits a required family.
    """
    bindings: dict[str, Path] = {}
    for value in values or []:
        family, separator, raw_path = value.partition("=")
        path = Path(raw_path)
        if (
            not separator
            or family not in {"aimnet2", "mace", "sevennet", "uma"}
            or family in bindings
            or not raw_path
            or not path.is_file()
        ):
            raise ValueError("--upstream-python must be one unique FAMILY=existing-path binding")
        bindings[family] = path
    missing = sorted(families - set(bindings))
    if missing:
        raise ValueError(f"missing --upstream-python binding(s): {', '.join(missing)}")
    return bindings


def _measure(
    python: Path,
    request: BenchmarkRequest,
    atoms: tuple[int, ...],
    *,
    expected: Mapping[str, Any] | None = None,
    tolerances: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run one native measurement session over the mandatory reference and selected sizes.

    Parameters
    ----------
    python : pathlib.Path
        Interpreter used to execute the isolated child environment.
    request : BenchmarkRequest
        Fixed native model/mode request and timing configuration.
    atoms : tuple[int, ...]
        Requested native workload sizes, including or excluding the mandatory
        576-atom qualification point.
    expected : collections.abc.Mapping[str, Any] or None, optional
        Reference outputs used to qualify the first point.
    tolerances : collections.abc.Mapping[str, Any] or None, optional
        Per-output parity thresholds for that reference comparison.

    Returns
    -------
    list[dict[str, Any]]
        One child outcome per attempted request.
    """
    points = [request.point(576), *(request.point(atom) for atom in atoms if atom != 576)]
    return run_child_batch(python, points, expected=expected, tolerances=tolerances)


def _outcome_summary(outcomes: list[dict[str, Any]]) -> str:
    """Join child status values into one compact progress summary.

    Parameters
    ----------
    outcomes : list[dict[str, Any]]
        Child outcome mappings.

    Returns
    -------
    str
        Comma-separated status labels, with a fallback for missing status fields.
    """
    return ", ".join(str(outcome.get("status", "invalid response")) for outcome in outcomes)


def _artifact_error_message(error: Exception) -> str:
    """Include a bounded exporter stderr tail in per-model failure records."""
    message = str(error)
    stderr = getattr(error, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    if isinstance(stderr, str) and stderr.strip():
        return f"{message}\n{stderr.rstrip()}"
    return message


def _reference_failure_reason(outcome: Mapping[str, Any]) -> str:
    """Preserve the upstream correctness failure that blocked native qualification."""
    reason = outcome.get("reason") or outcome.get("error")
    if isinstance(reason, str) and reason:
        return reason
    return f"upstream validation failed with status {outcome.get('status', 'invalid response')}"


def _rows(
    spec: CheckpointSpec,
    request: BenchmarkRequest,
    atoms: tuple[int, ...],
    outcomes: list[dict[str, Any]],
    provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Create rows for requested sizes and retain the mandatory reference failure.

    Parameters
    ----------
    spec : CheckpointSpec
        Selected model specification.
    request : BenchmarkRequest
        Implementation and mode identity for the outcomes.
    atoms : tuple[int, ...]
        Requested result sizes.
    outcomes : list[dict[str, Any]]
        Child outcomes ordered with the 576-atom reference first.
    provenance : collections.abc.Mapping[str, Any]
        Checkpoint and runtime provenance copied into each output row.

    Returns
    -------
    list[dict[str, Any]]
        Result rows for selected sizes, including a failed mandatory reference
        row even when 576 atoms were not requested.
    """
    points = (576, *(atom for atom in atoms if atom != 576))
    rows = []
    for index, outcome in enumerate(outcomes):
        atom_count = points[index]
        if atom_count in atoms or index == 0 and outcome.get("status") != "PASS":
            validation = outcome.get("validation") or {
                "status": "REFERENCE" if index == 0 else "PASS"
            }
            rows.append(
                _row(
                    spec,
                    request,
                    atom_count,
                    outcome,
                    provenance,
                    validation,
                    representation_proof=outcome.get("representation_proof"),
                )
            )
    return rows


def _row(
    spec: CheckpointSpec,
    request: BenchmarkRequest,
    atom_count: int,
    outcome: Mapping[str, Any],
    provenance: Mapping[str, Any],
    validation: Mapping[str, Any],
    *,
    representation_proof: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine request identity, outcome, validation, and provenance into a row.

    Parameters
    ----------
    spec : CheckpointSpec
        Model and family identity.
    request : BenchmarkRequest
        Implementation, mode, and execution selection.
    atom_count : int
        Workload size recorded in the row.
    outcome : collections.abc.Mapping[str, Any]
        Child status, metrics, runtime identity, and error fields.
    provenance : collections.abc.Mapping[str, Any]
        Source/native checkpoint provenance.
    validation : collections.abc.Mapping[str, Any]
        Reference-gate status and any parity metrics.
    representation_proof : collections.abc.Mapping[str, Any] or None, optional
        Conditioning evidence to retain with this row, when supplied.

    Returns
    -------
    dict[str, Any]
        JSON-compatible capacity result row.
    """
    row = {
        "schema_version": 1,
        "model": spec.model,
        "family": spec.family,
        "task": spec.task,
        "workload": "alpha_quartz",
        "atom_count": atom_count,
        "mode": request.execution.mode,
        "implementation": request.execution.implementation,
        "execution": request.execution.execution,
        "variant": request.execution.variant,
        "device": request.device,
        "status": outcome.get("status", "FAIL"),
        "validation": dict(validation),
        "samples_ms": outcome.get("samples_ms", []),
        "median_ms": outcome.get("median_ms"),
        "throughput_atoms_per_s": outcome.get("throughput_atoms_per_s"),
        "baseline_allocated_bytes": outcome.get("baseline_allocated_bytes"),
        "peak_allocated_bytes": outcome.get("peak_allocated_bytes"),
        "incremental_allocated_bytes": outcome.get("incremental_allocated_bytes"),
        "versions": outcome.get("versions") or runtime_versions(request.device),
        "provenance": dict(provenance),
        "error": outcome.get("error"),
        "reason": outcome.get("reason"),
    }
    if representation_proof is not None:
        row["representation_proof"] = dict(representation_proof)
    if isinstance(outcome.get("execution_proof"), Mapping):
        row["execution_proof"] = dict(outcome["execution_proof"])
    return row


def _unavailable_rows(
    spec: CheckpointSpec,
    atoms: tuple[int, ...],
    reason: str,
    device: str,
    *,
    mode: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    variant: str | None = None,
) -> list[dict[str, Any]]:
    """Create unavailable rows for each requested family/mode/size combination.

    Parameters
    ----------
    spec : CheckpointSpec
        Selected model and source provenance.
    atoms : tuple[int, ...]
        Requested workload sizes.
    reason : str
        Unavailability explanation recorded in each row.
    device : str
        Device whose runtime identity is recorded.
    mode : str or None, optional
        Restrict rows to one mode, or include all supported modes.
    provenance : collections.abc.Mapping[str, Any] or None, optional
        Additional source provenance; minimal manifest provenance is used if absent.
    variant : str or None, optional
        Identify an unavailable optional FastF32 series separately from canonical execution.

    Returns
    -------
    list[dict[str, Any]]
        ``UNAVAILABLE`` rows for the selected combinations.
    """
    supported_modes = _model_modes(spec)
    if mode is not None and mode not in supported_modes:
        raise ValueError(f"{spec.model} does not support {mode} capacity mode")
    modes = (mode,) if mode else supported_modes
    base_provenance = provenance or {
        "source_url": spec.source_url,
        "source_sha256": spec.source_sha256,
        **_model_conditioning_provenance(spec),
    }
    rows = []
    points = (576, *(atom for atom in atoms if atom != 576))
    for selected_mode in modes:
        execution = execution_for(spec.family, "native", selected_mode, variant=variant)
        rows.extend(
            {
                "schema_version": 1,
                "model": spec.model,
                "family": spec.family,
                "task": spec.task,
                "workload": "alpha_quartz",
                "atom_count": atom_count,
                "mode": selected_mode,
                "implementation": "native",
                "execution": execution.execution,
                "variant": execution.variant,
                "device": device,
                "status": "UNAVAILABLE",
                "validation": {"status": "UNAVAILABLE", "reason": reason},
                "samples_ms": [],
                "median_ms": None,
                "throughput_atoms_per_s": None,
                "baseline_allocated_bytes": None,
                "peak_allocated_bytes": None,
                "incremental_allocated_bytes": None,
                "versions": runtime_versions(device),
                "provenance": dict(base_provenance),
                "error": reason,
                "reason": reason,
            }
            for atom_count in points
        )
    return rows


def _provenance(resolved: Any, *, native_checkpoint_status: str) -> dict[str, Any]:
    """Collect checkpoint hashes, paths, status, and current Git provenance.

    Parameters
    ----------
    resolved : Any
        Resolved checkpoint record with spec, source, and native paths.
    native_checkpoint_status : str
        Whether the native checkpoint was reused or rebuilt for this run.

    Returns
    -------
    dict[str, Any]
        Source/native checkpoint identifiers and hashes plus Git commit/dirty
        metadata.
    """
    return {
        "source_url": resolved.spec.source_url,
        "source_sha256": resolved.spec.source_sha256,
        "native_sha256": sha256_file(resolved.native),
        "source_checkpoint": str(resolved.source),
        "native_checkpoint": str(resolved.native),
        "native_checkpoint_status": native_checkpoint_status,
        **_model_conditioning_provenance(resolved.spec),
        **_git_provenance(),
    }


def _model_conditioning_provenance(spec: CheckpointSpec) -> dict[str, Any]:
    """Describe the fixed UMA representation and conditioning."""
    if spec.family != "uma":
        return {}
    return {
        "representation": _uma_representation(spec),
        "conditioning": {
            "task": "omat",
            "charge": 0,
            "unpaired_spin": 0,
            "spin_multiplicity": 1,
        },
    }


def _git_provenance() -> dict[str, Any]:
    """Read the current Git commit and dirty-worktree state.

    Returns
    -------
    dict[str, Any]
        ``git_commit`` as a revision string or ``None`` and ``git_dirty`` as a
        boolean indicating whether porcelain status output is nonempty.
    """

    def output(*arguments: str) -> str | None:
        # This fixed git metadata query resolves the trusted git tool through PATH, without a shell.
        completed = subprocess.run(  # noqa: S603
            ["git", *arguments],  # noqa: S607
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    return {
        "git_commit": output("rev-parse", "HEAD"),
        "git_dirty": bool(output("status", "--porcelain")),
    }


def _write_rows(path: Path, rows: list[dict[str, Any]], *, force: bool) -> None:
    """Atomically replace a JSONL output file with completed benchmark rows.

    Parameters
    ----------
    path : pathlib.Path
        Destination file path.
    rows : list[dict[str, Any]]
        JSON-serializable result mappings.
    force : bool
        Permit replacement of an existing file when true.

    Raises
    ------
    FileExistsError
        If the destination exists and replacement was not requested.
    OSError
        If writing, flushing, or replacing the destination fails.
    ValueError
        If a row contains a value that JSON cannot encode without NaN.
    """
    _require_new_output_path(path, force=force)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _require_new_output_path(path: Path, *, force: bool) -> None:
    """Require an absent destination unless replacement was explicitly enabled.

    Parameters
    ----------
    path : pathlib.Path
        Output file path to inspect.
    force : bool
        Allow an existing file when true.

    Raises
    ------
    FileExistsError
        If the destination exists while ``force`` is false.
    """
    if path.exists() and not force:
        raise FileExistsError(
            f"refusing to merge with existing output: {path}; use --force to replace it"
        )


def main(arguments: list[str] | None = None) -> int:
    """Run the capacity benchmark or handle one isolated child request.

    Parameters
    ----------
    arguments : list[str] or None, optional
        Command-line arguments; ``None`` parses the process argument vector.

    Returns
    -------
    int
        One if a required native 576-atom E/F/S qualification failed, otherwise
        zero after writing the result JSONL file.
    """
    args = parse_args(arguments)
    if args._child is not None:
        return child_main(args._child)
    _require_new_output_path(args.output, force=args.force)
    rows = run(args)
    _write_rows(args.output, rows, force=args.force)
    progress(f"wrote {len(rows)} result row(s) to {args.output}")
    return int(_native_qualification_failed(rows))


def _native_qualification_failed(rows: list[Mapping[str, Any]]) -> bool:
    """Return whether an existing native 576-atom EFS row fails its gate.

    Missing rows are not detected by this helper.
    """
    return any(
        row.get("implementation") == "native"
        and row.get("mode") == "EFS"
        and row.get("atom_count") == 576
        and (
            row.get("status") != "PASS"
            or not isinstance(row.get("validation"), Mapping)
            or row["validation"].get("status") != "PASS"
        )
        for row in rows
    )


if __name__ == "__main__":
    raise SystemExit(main())
