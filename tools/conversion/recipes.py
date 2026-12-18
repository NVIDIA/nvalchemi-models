# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Maintained conversion recipes for the four supported model families."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from tools._e2e import _E2ESelection
from tools._qualification_identity import source_files
from tools._qualification_policy import qualification_tolerances
from tools.converter import (
    ConversionRecipe,
    ExportBundle,
    ImplementationIdentity,
    QualificationContext,
    QualificationPolicy,
    QualificationResult,
)
from tools.converter._process import run_upstream

_ROOT = Path(__file__).resolve().parents[2]
_E2E_WORKER = _ROOT / "tools" / "_e2e_upstream_worker.py"
_MACE_NORMALIZATION_POLICY = "mace-upstream-fp32-v1"

# Hash checkout implementation contents independently of the checkout location.
_WORKER_FILES = {
    name: f"tools/conversion/_{name}_upstream_worker.py"
    for name in ("aimnet2", "mace", "sevennet", "uma")
}


def _identity(family: str) -> ImplementationIdentity:
    """Declare content-identity files for one maintained family recipe.

    Parameters
    ----------
    family : str
        Supported maintained family name.

    Returns
    -------
    ImplementationIdentity
        Repository-rooted content identity covering the native runtime and the
        checkout's mapper, worker and qualification code, independently of the
        checkout location.
    """
    return ImplementationIdentity(
        name=f"nvalchemi_models.maintained_conversion.{family}",
        revision="2" if family == "mace" else "1",
        root=_ROOT,
        files=source_files(_ROOT),
    )


def _e2e_policy(family: str) -> QualificationPolicy:
    """Return the fixed CUDA comparison routes and tolerances for a family.

    Parameters
    ----------
    family : str
        Maintained family with an entry in the shared E2E tolerance policy.

    Returns
    -------
    QualificationPolicy
        Periodic energy/force/stress policy, including any family-specific
        charge metric tolerance and explicit native/upstream CUDA devices.

    Raises
    ------
    KeyError
        If ``family`` has no declared E2E tolerance policy.
    """
    return QualificationPolicy(
        routes=("periodic-energy-forces-stress",),
        comparator_revision=(
            f"tools.e2e.fixed-systems-v1+{_MACE_NORMALIZATION_POLICY}"
            if family == "mace"
            else "tools.e2e.fixed-systems-v1"
        ),
        tolerances=qualification_tolerances(family),
        devices={"native": "cuda", "upstream": "cuda"},
    )


def _e2e_qualifier(family: str):
    """Build a recipe callback that reuses the established E2E comparator.

    Parameters
    ----------
    family : str
        Maintained family passed to the isolated reference worker and comparator.

    Returns
    -------
    callable
        Callback accepting an export, staged-candidate context, and JSON options;
        it returns a qualification record with the measured E2E metrics.

    Notes
    -----
    The comparator and worker run only when qualification is requested. The local
    comparator import keeps recipe selection independent of the E2E workflow.
    """

    def qualify(
        export: ExportBundle,
        context: QualificationContext,
        options: Mapping[str, object],
    ) -> QualificationResult:
        """Compare the staged native candidate with the isolated source output.

        Parameters
        ----------
        export : ExportBundle
            Extracted source metadata and tensors; the reference worker reopens
            the verified source artifact for evaluation.
        context : QualificationContext
            Verified source, selected upstream interpreter, staged checkpoint,
            source digest and writable qualification directory.
        options : mapping of str to object
            Recipe options; an optional ``task`` selects a source task.

        Returns
        -------
        QualificationResult
            Passed/failed status, declared route, measured family metrics, fixed
            tolerances and explicit native/upstream devices.

        Raises
        ------
        ValueError
            If the task option is invalid or the reference source digest differs
            from the verified input.
        subprocess.CalledProcessError
            If the isolated reference worker exits unsuccessfully.
        RuntimeError
            If native reference comparison cannot complete.
        """
        from tools import _e2e as e2e

        task = options.get("task")
        if task is not None and (not isinstance(task, str) or not task):
            raise ValueError("task option must be null or a non-empty string")
        reference_path = context.work_dir / "upstream-reference.json"
        context.work_dir.mkdir(parents=True, exist_ok=True)
        run_upstream(
            context.upstream_python,
            entry=f"{_E2E_WORKER}:extract",
            job={
                "source": str(context.source),
                "output_dir": str(context.work_dir),
                "options": {
                    "family": family,
                    "device": "cuda",
                    "task": task,
                    "output_name": reference_path.name,
                },
            },
            work_dir=context.work_dir,
        )
        reference_document = json.loads(reference_path.read_text(encoding="utf-8"))
        if reference_document.get("source_sha256") != context.source_sha256:
            raise ValueError("upstream E2E reference source digest changed during qualification")
        spec = _e2e_spec(family, task)
        observed = e2e._native_outputs(spec, context.candidate_checkpoint, torch.device("cuda"))
        reference = {
            name: torch.tensor(value) for name, value in reference_document["outputs"].items()
        }
        policy = _e2e_policy(family)
        details, failures = e2e.compare_outputs(
            reference,
            observed,
            tolerances=dict(policy.tolerances),
        )
        metrics = {
            "energy_max_abs": details["energy"]["max_abs"],
            "force_relative_rms": details["forces"]["relative_rms"] or 0.0,
            "stress_max_abs": details["stress"]["max_abs"],
        }
        if family == "aimnet2":
            metrics["charges_max_abs"] = details["charges"]["max_abs"]
        return QualificationResult(
            status="failed" if failures else "passed",
            routes=policy.routes,
            metrics=metrics,
            tolerances=policy.tolerances,
            devices=policy.devices,
            reason=f"E2E outputs exceeded tolerance: {failures}" if failures else None,
        )

    qualify.__name__ = f"qualify_{family}_periodic_e2e"
    return qualify


def _e2e_spec(family: str, task: str | None):
    """Select the family and optional task for the E2E adapter.

    Parameters
    ----------
    family : str
        Maintained native family being qualified.
    task : str or None
        Selected source task, if the model has task-specific outputs.

    Returns
    -------
    _E2ESelection
        Record carrying the maintained family and optional source task.
    """
    return _E2ESelection(family=family, task=task)


def _uma_policy() -> QualificationPolicy:
    """Return fixed UMA parity and gradient tolerances for CUDA qualification.

    Returns
    -------
    QualificationPolicy
        Required source-parity, conditioning, finite-difference stress, and
        training-gradient routes with explicit native/upstream devices.
    """
    from tools.qualify_uma import _TOLERANCES

    tolerances = dict(_TOLERANCES)
    tolerances["gradient_failure_count"] = 0.0
    return QualificationPolicy(
        routes=(
            "source-parity",
            "conditioning-defaults",
            "finite-difference-stress",
            "training-gradient-reference",
        ),
        comparator_revision="uma-parity-v1+gradient-compiled-eager-rtol-1e-3-atol-1e-5",
        tolerances=tolerances,
        devices={"native": "cuda", "upstream": "cuda"},
    )


def _uma_qualifier(
    export: ExportBundle,
    context: QualificationContext,
    options: Mapping[str, object],
) -> QualificationResult:
    """Run the established UMA parity and training-gradient qualification paths.

    Parameters
    ----------
    export : ExportBundle
        Extracted UMA export record required by the recipe callback protocol.
    context : QualificationContext
        Verified source and staged native checkpoint, selected upstream
        interpreter, source digest, and writable report directory.
    options : mapping of str to object
        Recipe options; an optional ``task`` selects a public UMA task.

    Returns
    -------
    QualificationResult
        Aggregate status, fixed route/policy fields, metrics from parity and
        gradient reports, and a reason when either established gate fails.

    Raises
    ------
    ValueError
        If the task option is invalid or a report contains invalid JSON/data.
    OSError
        If a qualification report cannot be read.

    Notes
    -----
    The UMA qualification modules are imported only when this callback executes,
    keeping recipe discovery separate from the heavy qualification workflows.
    Exceptions from the established parity and gradient workflows propagate to
    the shared conversion driver.
    """
    from tools import qualify_uma, qualify_uma_gradients

    task = options.get("task")
    if task is not None and (not isinstance(task, str) or not task):
        raise ValueError("task option must be null or a non-empty string")
    parity_path = context.work_dir / "uma-parity.json"
    gradients_path = context.work_dir / "uma-gradients.json"
    context.work_dir.mkdir(parents=True, exist_ok=True)
    arguments = [
        "--source",
        str(context.source),
        "--checkpoint",
        str(context.candidate_checkpoint),
        "--upstream-python",
        str(context.upstream_python),
        "--device",
        "cuda",
        "--output",
        str(parity_path),
        "--work-dir",
        str(context.work_dir / "parity-work"),
    ]
    with contextlib.redirect_stdout(sys.stderr):
        parity_status = qualify_uma.main(arguments)
        gradient_status = (
            qualify_uma_gradients.main(
                [
                    "--checkpoint",
                    str(context.candidate_checkpoint),
                    "--device",
                    "cuda",
                    "--output",
                    str(gradients_path),
                ]
            )
            if parity_status == 0
            else 1
        )
    parity_report = json.loads(parity_path.read_text(encoding="utf-8"))
    gradient_report = (
        json.loads(gradients_path.read_text(encoding="utf-8"))
        if gradients_path.is_file()
        else {"variants": {}}
    )
    policy = _uma_policy()
    metrics = _uma_metrics(parity_report, gradient_report)
    passed = parity_status == 0 and gradient_status == 0
    failure = parity_report.get("failure") or gradient_report.get("failure")
    reason = None if passed else json.dumps(failure or {"passed": False}, sort_keys=True)
    return QualificationResult(
        status="passed" if passed else "failed",
        routes=policy.routes,
        metrics=metrics,
        tolerances=policy.tolerances,
        devices=policy.devices,
        reason=reason,
    )


def _uma_metrics(parity: Mapping[str, Any], gradients: Mapping[str, Any]) -> dict[str, float]:
    """Reduce UMA parity and gradient reports to the fixed policy metric names.

    Parameters
    ----------
    parity : mapping of str to object
        Parsed UMA parity report containing graph, conditioning, and optional
        finite-difference comparisons.
    gradients : mapping of str to object
        Parsed training-gradient report with output and parameter-gradient
        comparison records.

    Returns
    -------
    dict[str, float]
        Maximum observed errors and gradient failure count for the UMA policy.

    Raises
    ------
    KeyError, TypeError, ValueError
        If a present report metric cannot be interpreted as a numeric result.
    """
    from tools.qualify_uma import _TOLERANCES

    metrics = {name: 0.0 for name in (*_TOLERANCES, "gradient_failure_count")}
    all_outputs: list[tuple[str, Mapping[str, Any]]] = []
    for graph in parity.get("graphs", {}).values():
        for task in graph.get("tasks", {}).values():
            all_outputs.extend(task.items())
    for task in parity.get("conditioning_defaults", {}).values():
        all_outputs.extend(task.items())
    for name, value in all_outputs:
        if not isinstance(value, Mapping):
            continue
        if name == "energy":
            metrics["energy_max_abs"] = max(metrics["energy_max_abs"], float(value["max_abs"]))
            metrics["energy_rms_abs"] = max(metrics["energy_rms_abs"], float(value["rms_abs"]))
        elif name == "forces":
            reference_rms = float(value["reference_rms"])
            if reference_rms < _TOLERANCES["near_zero_force_reference_rms"]:
                metrics["near_zero_force_reference_rms"] = max(
                    metrics["near_zero_force_reference_rms"], reference_rms
                )
                metrics["near_zero_force_max_abs"] = max(
                    metrics["near_zero_force_max_abs"], float(value["max_abs"])
                )
            else:
                metrics["force_relative_rms"] = max(
                    metrics["force_relative_rms"], float(value["relative_rms"])
                )
        elif name == "stress":
            metrics["stress_max_abs"] = max(metrics["stress_max_abs"], float(value["max_abs"]))
            metrics["stress_rms_abs"] = max(metrics["stress_rms_abs"], float(value["rms_abs"]))
    for name, value in parity.get("finite_difference", {}).items():
        if isinstance(value, Mapping) and "max_abs" in value:
            metrics["stress_fd_max_abs"] = max(
                metrics["stress_fd_max_abs"], float(value["max_abs"])
            )
            metrics["stress_fd_rms_abs"] = max(
                metrics["stress_fd_rms_abs"], float(value["rms_abs"])
            )
    failures = 0
    for result in gradients.get("variants", {}).values():
        for part in (result.get("output", {}), result.get("gradients", {})):
            if isinstance(part, Mapping):
                failures += len(part.get("failures", ()))
    metrics["gradient_failure_count"] = float(failures)
    return metrics


def get_recipe(family: str) -> ConversionRecipe:
    """Return the fixed maintained recipe for a supported native family.

    Parameters
    ----------
    family : str
        One of ``"aimnet2"``, ``"mace"``, ``"sevennet"``, or ``"uma"``.

    Returns
    -------
    ConversionRecipe
        Fixed family construction version, extractor, mapper, declared content
        identity, and numerical qualification policy/callback.

    Raises
    ------
    ValueError
        If ``family`` is not a maintained recipe name.

    Notes
    -----
    Family mapper imports are selected lazily so recipe lookup loads only the
    requested family's mapping code. MACE's construction device is CUDA; the
    other maintained mappings construct their target models on CPU.
    """
    if family not in _WORKER_FILES:
        raise ValueError(f"unsupported maintained conversion family: {family!r}")
    mapper = import_module(f"tools.conversion.{family}").map_export
    extractor = f"{_ROOT / _WORKER_FILES[family]}:extract"
    identities = (_identity(family),)
    if family == "uma":
        policy = _uma_policy()
        qualifier = _uma_qualifier
    else:
        policy = _e2e_policy(family)
        qualifier = _e2e_qualifier(family)
    return ConversionRecipe(
        name=f"nvalchemi_models.{family}.maintained",
        revision="2" if family == "mace" else "1",
        model_type=family,
        construction_version=1,
        construction_device="cuda" if family == "mace" else "cpu",
        qualification=policy,
        extractor=extractor,
        identities=identities,
        map_export=mapper,
        qualify=qualifier,
    )
