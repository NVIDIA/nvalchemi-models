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
from ._protocol import (
    AIMNET2_COMPARISON_VARIANTS,
    AIMNET2_NSE_MODEL,
    AIMNET2_SAME_SIZE_PARITY_ATOMS,
    MODES,
    BenchmarkRequest,
    Execution,
    Timing,
    execution_for,
)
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
    if spec.model == AIMNET2_NSE_MODEL:
        return ("EFS",)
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
        "--aimnet2-cute",
        action="store_true",
        help="compare native canonical and CuTe AIMNet2 EFS and probe a new neighbor capacity",
    )
    parser.add_argument(
        "--fastf32", action="store_true", help="add the optimized native UMA EFS series"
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
    models = parse_models(arguments.models)
    selected = select_models(models, manifest=load_manifest())
    aimnet2_cute = bool(getattr(arguments, "aimnet2_cute", False))
    if aimnet2_cute and not any(spec.family == "aimnet2" for spec in selected):
        raise ValueError("--aimnet2-cute requires at least one AIMNet2 model")
    fastf32 = bool(getattr(arguments, "fastf32", False))
    if fastf32 and not any(spec.family == "uma" for spec in selected):
        raise ValueError("--fastf32 requires at least one selected UMA model")
    atoms = parse_atoms(arguments.atoms)
    # Both source and native checkpoint paths are passed to children run from ROOT.
    cache_dir = resolve_cache_dir(arguments.cache_dir).absolute()
    upstream_python = parse_upstream_pythons(
        arguments.upstream_python, {spec.family for spec in selected}
    )
    progress(
        f"starting {len(selected)} model(s) at {len(atoms)} requested size(s) on {arguments.device}"
    )
    rows: list[dict[str, Any]] = []
    for model_index, spec in enumerate(selected, start=1):
        compare_aimnet2 = aimnet2_cute and spec.family == "aimnet2"
        canonical_variant, cute_variant = (
            AIMNET2_COMPARISON_VARIANTS if compare_aimnet2 else (None, None)
        )
        sizes = tuple(sorted({576, *atoms})) if compare_aimnet2 else atoms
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
            if compare_aimnet2:
                for variant in AIMNET2_COMPARISON_VARIANTS:
                    rows.extend(
                        _unavailable_rows(
                            spec, sizes, reason, arguments.device, mode="EFS", variant=variant
                        )
                    )
            else:
                rows.extend(_unavailable_rows(spec, atoms, reason, arguments.device))
            if fastf32 and spec.family == "uma":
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
        if compare_aimnet2:
            provenance["conditioning"] = {"charge": 0, "spin_multiplicity": 1}
            provenance["measurement_order"] = {
                "sessions": ["upstream_reference", *AIMNET2_COMPARISON_VARIANTS],
                "native_atom_counts": list(sizes),
                "padding_probe_after": 576,
                "cache_scope": "inherited and potentially shared across sessions",
            }
        native_qualified = True
        for mode in ("EFS",) if compare_aimnet2 else _model_modes(spec):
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
                execution=execution_for(spec.family, "native", mode, variant=canonical_variant),
            )
            progress(f"{prefix}: upstream correctness reference {mode}")
            upstream_outcomes = run_child_batch(upstream_python[spec.family], [upstream.point(576)])
            if (compare_aimnet2 or spec.family == "uma") and upstream_outcomes:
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
                        sizes,
                        _reference_failure_reason(candidate),
                        arguments.device,
                        mode=mode,
                        provenance=provenance,
                        variant=canonical_variant,
                    )
                )
                if compare_aimnet2:
                    rows.extend(
                        _unavailable_rows(
                            spec,
                            sizes,
                            _reference_failure_reason(candidate),
                            arguments.device,
                            mode="EFS",
                            provenance=provenance,
                            variant=cute_variant,
                        )
                    )
                if fastf32 and spec.family == "uma" and mode == "EFS":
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
                sizes,
                expected=candidate["validation_outputs"],
                tolerances=tolerances_for(spec),
            )
            rows.extend(_rows(spec, native, sizes, native_outcomes, provenance))
            progress(f"{prefix}: native candidate {mode}: {_outcome_summary(native_outcomes)}")
            if mode == "EFS" and (
                not native_outcomes or native_outcomes[0].get("status") != "PASS"
            ):
                native_qualified = False
            if fastf32 and spec.family == "uma" and mode == "EFS":
                rows.extend(_fastf32_rows(spec, native, atoms, native_outcomes, provenance))
            if compare_aimnet2:
                rows.extend(_aimnet2_cute_rows(spec, native, sizes, native_outcomes, provenance))
    progress(f"finished: collected {len(rows)} result row(s)")
    return rows


def _aimnet2_cute_rows(
    spec: CheckpointSpec,
    canonical: BenchmarkRequest,
    atoms: tuple[int, ...],
    canonical_outcomes: list[dict[str, Any]],
    provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Qualify AIMNet2 CuTe against the same checkpoint's compiled canonical EFS."""
    variant = "aimnet2-cute"
    references = dict(zip(atoms, canonical_outcomes, strict=False))
    reference = _aimnet2_reference(references.get(576, {}), 576)
    if reference["status"] != "PASS":
        return _unavailable_rows(
            spec,
            atoms,
            reference["reason"],
            canonical.device,
            mode="EFS",
            provenance=provenance,
            variant=variant,
        )
    request = replace(
        canonical, execution=execution_for(spec.family, "native", "EFS", variant=variant)
    )
    same_size = AIMNET2_SAME_SIZE_PARITY_ATOMS
    same_size_reference = (
        _aimnet2_reference(references.get(same_size, {}), same_size) if same_size in atoms else None
    )
    progress(f"{spec.model}: CuTe candidate EFS (compiled)")
    outcomes = _measure(
        Path(sys.executable),
        request,
        atoms,
        expected=reference["outputs"],
        tolerances=tolerances_for(spec),
        same_size_reference=same_size_reference,
    )
    progress(f"{spec.model}: CuTe candidate EFS: {_outcome_summary(outcomes)}")
    rows = _rows(spec, request, atoms, outcomes, provenance)
    if rows:
        qualification = rows[0]["cute_qualification"]
        if qualification["status"] != "PASS":
            progress(f"{spec.model}: CuTe qualification: {qualification['reason']}")
    return rows


def _aimnet2_reference(outcome: Mapping[str, Any], atom_count: int) -> dict[str, Any]:
    """Validate the single-system canonical E/F/S payload before sharing it."""
    status = outcome.get("status", "MISSING")
    if status != "PASS":
        return {
            "status": status,
            "reason": f"canonical {atom_count}-atom E/F/S reference unavailable ({status})",
        }
    outputs = outcome.get("validation_outputs")
    if isinstance(outputs, dict) and all(
        isinstance(values := outputs.get(name), list)
        and len(values) == count
        and all(
            type(value) in {int, float} and -sys.float_info.max <= value <= sys.float_info.max
            for value in values
        )
        for name, count in (("energy", 1), ("forces", 3 * atom_count), ("stress", 9))
    ):
        return {"status": "PASS", "outputs": outputs}
    return {
        "status": "INVALID",
        "reason": f"canonical {atom_count}-atom E/F/S reference is missing or malformed",
    }


def _fastf32_tolerances(atom_count: int) -> dict[str, dict[str, float]]:
    """Apply maximum E/atom, force and stress limits without relative allowance."""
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
    request = replace(canonical, execution=execution_for("uma", "native", "EFS", variant="fastf32"))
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
        tolerances=_fastf32_tolerances(576),
    )
    proof = {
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
    return _rows(spec, request, atoms, outcomes, proof)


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
    same_size_reference: Mapping[str, Any] | None = None,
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
    same_size_reference : collections.abc.Mapping[str, Any] or None, optional
        Additional canonical AIMNet2 reference at 1125 atoms.

    Returns
    -------
    list[dict[str, Any]]
        One child outcome per attempted request.
    """
    points = [request.point(576), *(request.point(atom) for atom in atoms if atom != 576)]
    if same_size_reference is not None:
        return run_child_batch(
            python,
            points,
            expected=expected,
            tolerances=tolerances,
            same_size_reference=same_size_reference,
        )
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
    comparison = request.execution.variant in AIMNET2_COMPARISON_VARIANTS
    first_outcome = outcomes[0] if outcomes else {}
    for index, outcome in enumerate(outcomes):
        atom_count = points[index]
        if atom_count in atoms or index == 0 and outcome.get("status") != "PASS":
            if comparison:
                outcome = {
                    **{
                        name: first_outcome[name]
                        for name in ("versions", "benchmark_runtime")
                        if name in first_outcome
                    },
                    **outcome,
                }
            validation = outcome.get("validation")
            if not validation:
                if comparison and index != 0:
                    status = outcome.get("status", "FAIL")
                    validation = {"status": "NOT_RUN" if status == "PASS" else status}
                else:
                    validation = {"status": "REFERENCE" if index == 0 else "PASS"}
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
    comparison = request.execution.variant in AIMNET2_COMPARISON_VARIANTS
    versions = outcome.get("versions") or ({} if comparison else runtime_versions(request.device))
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
        "versions": versions,
        "provenance": dict(provenance),
        "error": outcome.get("error"),
        "reason": outcome.get("reason"),
    }
    if representation_proof is not None:
        row["representation_proof"] = dict(representation_proof)
    if isinstance(outcome.get("execution_proof"), Mapping):
        row["execution_proof"] = dict(outcome["execution_proof"])
    if comparison:
        if isinstance(outcome.get("benchmark_runtime"), Mapping):
            row["provenance"]["measurement_runtime"] = dict(outcome["benchmark_runtime"])
        row["first_shape_wall_ms"] = outcome.get("first_shape_wall_ms")
        if isinstance(outcome.get("neighbor_capacity_probe"), Mapping):
            row["neighbor_capacity_probe"] = dict(outcome["neighbor_capacity_probe"])
        _set_aimnet2_validation_metadata(row)
    return row


def _set_aimnet2_validation_metadata(row: dict[str, Any]) -> None:
    """Keep same-size cross-route parity distinct from larger finite checks."""
    atoms, variant, validation = row["atom_count"], row["variant"], row["validation"]
    parity = {"status": "NOT_RUN"}
    if variant == "aimnet2-cute" and atoms == 576:
        row["cute_qualification"] = _cute_qualification(row)
        if validation.get("kind") == "candidate":
            parity = {"status": validation["status"], "reference_atom_count": atoms}
    if atoms == AIMNET2_SAME_SIZE_PARITY_ATOMS:
        if validation.get("kind") == "canonical_reference":
            parity = {"status": "REFERENCE", "reference_atom_count": atoms}
        elif validation.get("kind") == "cross_route_parity":
            parity = {"status": validation["status"], "reference_atom_count": atoms}
    validation["cross_route_parity"] = parity
    if variant == "aimnet2-cute" and "reference_atom_count" in parity:
        row["provenance"]["validation_reference"] = {
            "implementation": "native",
            "variant": "aimnet2-canonical",
            "execution": "compiled",
            "compile_derivatives": True,
            "atom_count": atoms,
        }


def _cute_qualification(row: Mapping[str, Any]) -> dict[str, Any]:
    """Require CuTe evidence at the original and padded 576-atom shapes."""
    if row["status"] != "PASS":
        return {"status": row["status"], "reason": row.get("reason") or "base measurement failed"}
    if row["validation"]["status"] != "PASS":
        return {"status": "FAIL", "reason": "576-atom cross-route parity failed"}
    probe = row.get("neighbor_capacity_probe") or {}
    if probe.get("status") != "PASS":
        return {
            "status": probe.get("status", "FAIL"),
            "reason": probe.get("reason") or "576-atom padding probe failed",
        }
    base = row.get("execution_proof") or {}
    padded = probe.get("execution_proof") or {}
    backends = (base.get("backend"), padded.get("backend"))
    if backends == ("cute", "cute") and (base.get("fallback"), padded.get("fallback")) == (
        False,
        False,
    ):
        return {"status": "PASS"}
    if all(backend in {"cute", "canonical_warp"} for backend in backends) and (
        "canonical_warp" in backends
    ):
        return {
            "status": "UNAVAILABLE",
            "reason": f"observed Warp fallback at 576 atoms (base={backends[0]}, padded={backends[1]})",
        }
    return {"status": "FAIL", "reason": "missing observed backend for the base or padded shape"}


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
        Identify an unavailable benchmark route.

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
                "versions": {}
                if variant in AIMNET2_COMPARISON_VARIANTS
                else runtime_versions(device),
                "provenance": dict(base_provenance),
                "error": reason,
                "reason": reason,
            }
            for atom_count in points
        )
    if variant in AIMNET2_COMPARISON_VARIANTS:
        for row in rows:
            _set_aimnet2_validation_metadata(row)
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
        One if native 576-atom qualification failed or an AIMNet2 comparison
        failed, otherwise zero after writing the result JSONL file.
    """
    args = parse_args(arguments)
    if args._child is not None:
        payload = args._child
        if payload.startswith("@"):
            payload = Path(payload[1:]).read_text(encoding="utf-8")
        return child_main(payload)
    _require_new_output_path(args.output, force=args.force)
    rows = run(args)
    _write_rows(args.output, rows, force=args.force)
    progress(f"wrote {len(rows)} result row(s) to {args.output}")
    return int(_native_qualification_failed(rows))


def _native_qualification_failed(rows: list[Mapping[str, Any]]) -> bool:
    """Check native EFS gates and unexpected failures anywhere in an AIMNet2 comparison."""
    for row in rows:
        if (row.get("implementation"), row.get("mode")) != ("native", "EFS"):
            continue
        comparison = row.get("variant") in AIMNET2_COMPARISON_VARIANTS
        validation = row.get("validation")
        valid = isinstance(validation, Mapping) and validation.get("status") == "PASS"
        status = row.get("status")
        atoms = row.get("atom_count")
        cute = row.get("variant") == "aimnet2-cute"
        if atoms == 576:
            if status != "PASS" or not valid:
                return True
            if comparison:
                check = "cute_qualification" if cute else "neighbor_capacity_probe"
                result = row.get(check)
                if not isinstance(result, Mapping) or result.get("status") != "PASS":
                    return True
            continue
        if not comparison or status in {"OOM", "SKIPPED_AFTER_OOM"}:
            continue
        if atoms != AIMNET2_SAME_SIZE_PARITY_ATOMS:
            if status != "PASS" or not valid or validation.get("kind") != "finite_efs":
                return True
            continue
        if cute and status == "UNAVAILABLE" and isinstance(validation, Mapping):
            if validation.get("reference_status") in {"OOM", "SKIPPED_AFTER_OOM"}:
                continue
        kind = "cross_route_parity" if cute else "canonical_reference"
        if status != "PASS" or not valid or validation.get("kind") != kind:
            return True
        if cute:
            proof = row.get("execution_proof")
            if not isinstance(proof, Mapping) or (proof.get("backend"), proof.get("fallback")) != (
                "cute",
                False,
            ):
                return True
    return False


if __name__ == "__main__":
    raise SystemExit(main())
