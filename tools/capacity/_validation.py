# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite-value and E/F/S comparison rules for capacity qualification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from tools._checkpoints import CheckpointSpec

TOLERANCES = {
    "energy": {"max_abs": 0.001, "rms": 0.001, "relative": 2.0e-6},
    "forces": {"relative_rms": 1.0e-3},
    "stress": {"max_abs": 0.001, "rms": 0.0001},
}


def compare_outputs(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    mode: str,
    tolerances: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure parity metrics and enforce the selected output tolerances.

    Parameters
    ----------
    reference : collections.abc.Mapping[str, Any]
        Reference output values from the upstream qualification point.
    candidate : collections.abc.Mapping[str, Any]
        Native or upstream outputs to compare.
    mode : str
        Workload mode; training outputs are checked internally and return no
        cross-implementation comparison metrics.
    tolerances : collections.abc.Mapping[str, Any]
        E/F/S output-specific absolute, RMS, or relative thresholds.

    Returns
    -------
    dict[str, Any]
        Maximum absolute error, RMS, reference RMS, and relative RMS per compared
        E/F/S output; empty for training mode.

    Raises
    ------
    ValueError
        If output lists are missing, malformed, non-finite, shape-incompatible,
        or outside their configured tolerance.
    KeyError
        If a required output tolerance is missing.
    """
    if mode == "training":
        # E/F/S fidelity is qualified by the preceding inference mode. Training
        # validates its own finite loss and parameter update in the child; an
        # exact cross-implementation loss is not meaningful after independent
        # floating-point energy reductions.
        return {}
    names = ["energy", "forces", "stress"]
    metrics: dict[str, Any] = {}
    for name in names:
        expected, observed = reference.get(name), candidate.get(name)
        if (
            not isinstance(expected, list)
            or not isinstance(observed, list)
            or len(expected) != len(observed)
        ):
            raise ValueError(f"{name} is missing or has a shape mismatch")
        errors = [
            float(actual) - float(target) for target, actual in zip(expected, observed, strict=True)
        ]
        if not errors or not all(math.isfinite(error) for error in errors):
            raise ValueError(f"{name} is missing or non-finite")
        maximum = max(abs(error) for error in errors)
        rms = math.sqrt(sum(error * error for error in errors) / len(errors))
        rms_scale = math.sqrt(sum(value * value for value in expected) / len(expected))
        relative_rms = rms / rms_scale if rms_scale > 0 else None
        metrics[name] = {
            "max_abs": maximum,
            "rms": rms,
            "reference_rms": rms_scale,
            "relative_rms": relative_rms,
        }
        if "relative_rms" in tolerances[name]:
            limit = float(tolerances[name]["relative_rms"])
            if relative_rms is None:
                if rms != 0:
                    raise ValueError(
                        f"{name} exceeded tolerance: upstream RMS is zero, rms={rms:.9g}"
                    )
            elif relative_rms > limit:
                raise ValueError(
                    f"{name} exceeded tolerance: relative_rms={relative_rms:.9g}, "
                    f"limit={limit:.9g}, max_abs={maximum:.9g}"
                )
            if "max_abs" not in tolerances[name]:
                continue
        relative = float(tolerances[name].get("relative", 0.0))
        reference_scale = max((abs(value) for value in expected), default=0.0)
        maximum_limit = tolerances[name]["max_abs"] + relative * reference_scale
        rms_limit = tolerances[name]["rms"] + relative * rms_scale
        if maximum > maximum_limit or rms > rms_limit:
            raise ValueError(
                f"{name} exceeded tolerance: max_abs={maximum:.9g}, rms={rms:.9g}, "
                f"limits={{'max_abs': {maximum_limit:.9g}, 'rms': {rms_limit:.9g}}}"
            )
    return metrics


def tolerances_for(spec: CheckpointSpec) -> dict[str, dict[str, float]]:
    """Return capacity qualification thresholds, including MACE's energy override.

    Parameters
    ----------
    spec : CheckpointSpec
        Model specification selecting family-specific thresholds.

    Returns
    -------
    dict[str, dict[str, float]]
        Per-output absolute, RMS, or relative parity limits.
    """
    tolerances = {name: dict(value) for name, value in TOLERANCES.items()}
    if spec.family == "mace":
        tolerances["energy"] = {"max_abs": 0.002, "rms": 0.002, "relative": 2.0e-6}
    return tolerances
