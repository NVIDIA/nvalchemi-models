# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated child execution for capacity benchmark requests."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tools._process import run_with_bounded_stderr

from ._common import progress, request_label
from ._outcomes import (
    _CompileFailed,
    compile_failure_result,
    failure_result,
    is_cuda_oom,
    skipped_after_oom_result,
)
from ._protocol import AIMNET2_COMPARISON_VARIANTS, AIMNET2_SAME_SIZE_PARITY_ATOMS
from ._validation import compare_outputs

ROOT = Path(__file__).resolve().parents[2]
_OUTCOME_STATUSES = {"PASS", "FAIL", "OOM", "COMPILE_FAILED", "UNAVAILABLE", "SKIPPED_AFTER_OOM"}
_FIRST_POINT_FAILURES = {"FAIL", "OOM", "COMPILE_FAILED", "UNAVAILABLE"}


def run_child_batch(
    python: Path,
    requests: list[dict[str, Any]],
    *,
    expected: Mapping[str, Any] | None = None,
    tolerances: Mapping[str, Any] | None = None,
    same_size_reference: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Execute a batch of point requests in one subprocess and decode outcomes.

    Parameters
    ----------
    python : pathlib.Path
        Interpreter that owns the family-specific upstream runtime.
    requests : list[dict[str, Any]]
        Point mappings sharing one model session.
    expected : collections.abc.Mapping[str, Any] or None, optional
        Reference outputs used to validate the first child point.
    tolerances : collections.abc.Mapping[str, Any] or None, optional
        Per-output parity limits for reference validation.
    same_size_reference : collections.abc.Mapping[str, Any] or None, optional
        Canonical AIMNet2 E/F/S or its unavailability at 1125 atoms.

    Returns
    -------
    list[dict[str, Any]]
        Decoded child outcomes, or failure records if the child exits or responds
        incorrectly.
    """
    if not requests:
        return []
    message = {"requests": requests, "expected": expected, "tolerances": tolerances}
    # The child command uses a fixed module argv and never invokes a shell.
    command = [str(python.absolute()), "-m", "tools.capacity.run", "--_child"]
    output = ["--output", "/dev/null"]
    if same_size_reference is None:
        completed = run_with_bounded_stderr(
            [*command, json.dumps(message, separators=(",", ":")), *output], cwd=ROOT
        )
    else:
        # Two sets of E/F/S arrays can exceed the per-argument command length limit.
        message["same_size_reference"] = same_size_reference
        with tempfile.TemporaryDirectory(prefix="capacity-") as directory:
            path = Path(directory) / "request.json"
            path.write_text(json.dumps(message, separators=(",", ":")), encoding="utf-8")
            completed = run_with_bounded_stderr([*command, f"@{path}", *output], cwd=ROOT)
    if completed.returncode:
        reason = f"capacity child exited with code {completed.returncode}"
        stderr = completed.stderr.strip()
        if stderr:
            reason = f"{reason}: {stderr}"
        else:
            stdout = (completed.stdout or "").strip()
            if stdout:
                reason = f"{reason}: stdout: {stdout}"
        return [failure_result(reason) for _ in requests]
    try:
        outcomes = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return [failure_result("capacity child emitted invalid JSON") for _ in requests]
    if (
        not isinstance(outcomes, list)
        or not outcomes
        or not all(isinstance(item, dict) for item in outcomes)
        or any(
            not isinstance(item.get("status"), str) or item["status"] not in _OUTCOME_STATUSES
            for item in outcomes
        )
    ):
        return [failure_result("capacity child emitted invalid response") for _ in requests]
    if len(outcomes) > len(requests) or (
        len(outcomes) != len(requests)
        and not (len(outcomes) == 1 and outcomes[0]["status"] in _FIRST_POINT_FAILURES)
    ):
        return [failure_result("capacity child emitted invalid response") for _ in requests]
    return outcomes


def child_main(payload: str) -> int:
    """Run one reused session and serialize point outcomes to stdout.

    Adapter output is captured; a failed first reference emits one record, while
    later thrown errors fill the remaining requested points. Session close is
    always attempted, with cleanup errors attached to the last attempted result.

    A malformed payload raises ``ValueError`` before execution starts.
    """
    value = json.loads(payload)
    required = {"requests", "expected", "tolerances"}
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or value.keys() - required - {"same_size_reference"}
    ):
        raise ValueError("invalid capacity child request")
    requests = value["requests"]
    expected, tolerances = value["expected"], value["tolerances"]
    same_size_reference = value.get("same_size_reference")
    if same_size_reference is not None and not isinstance(same_size_reference, dict):
        raise ValueError("invalid canonical AIMNet2 reference")
    if (
        not isinstance(requests, list)
        or not requests
        or not all(isinstance(item, dict) for item in requests)
    ):
        raise ValueError("capacity child requires non-empty request objects")
    first = requests[0]
    aimnet2_comparison = first.get("variant") in AIMNET2_COMPARISON_VARIANTS
    session_invariants = (
        "family",
        "implementation",
        "mode",
        "checkpoint_path",
        "task",
        "device",
        "execution",
        "variant",
        "charge",
        "spin_multiplicity",
        "unpaired_spin",
        "representation",
    )
    if any(
        any(request.get(key) != first.get(key) for key in session_invariants)
        for request in requests
    ):
        raise ValueError("capacity child requests must share one session")
    outcomes: list[dict[str, Any]] = []
    session = None
    point_index = 0
    last_attempted: dict[str, Any] | None = None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            adapter = load_adapter(str(first["family"]))
            progress(f"{request_label(first)}: loading model")
            session = adapter.open_session(first)
            for index, request in enumerate(requests):
                reference = "reference" if index == 0 else "timing"
                point_index = index
                progress(
                    f"{request_label(request)}: point {index + 1}/{len(requests)} ({reference})"
                )
                validation = {"kind": "reference"} if index == 0 else {"kind": "accepted"}
                if index == 0 and expected is not None and aimnet2_comparison:
                    validation.update(kind="candidate", expected=expected, tolerances=tolerances)
                if aimnet2_comparison and request["atom_count"] == AIMNET2_SAME_SIZE_PARITY_ATOMS:
                    if request["variant"] == "aimnet2-canonical":
                        validation = {"kind": "canonical_reference"}
                    else:
                        reference = same_size_reference or {}
                        outputs = reference.get("outputs")
                        if reference.get("status") != "PASS" or not isinstance(outputs, dict):
                            reason = reference.get("reason") or "missing canonical 1125-atom E/F/S"
                            outcome = failure_result(reason, status="UNAVAILABLE")
                            outcome["validation"] = {
                                "status": "UNAVAILABLE",
                                "reference_status": reference.get("status", "MISSING"),
                            }
                            outcomes.append(outcome)
                            continue
                        validation = {
                            "kind": "cross_route_parity",
                            "expected": outputs,
                            "tolerances": tolerances,
                        }
                outcome = session.run_point(request, validation)
                if not isinstance(outcome, dict) or outcome.get("status") not in _OUTCOME_STATUSES:
                    outcome = failure_result("capacity adapter returned an invalid outcome")
                if (
                    index == 0
                    and expected is not None
                    and outcome.get("status") == "PASS"
                    and "validation" not in outcome
                ):
                    try:
                        outcome["validation"] = {
                            "status": "PASS",
                            "metrics": compare_outputs(
                                expected,
                                outcome["validation_outputs"],
                                str(request["mode"]),
                                tolerances or {},
                            ),
                        }
                    except Exception as error:
                        reason = str(error)
                        outcome.update(
                            status="FAIL",
                            validation={"status": "FAIL", "reason": reason},
                            error=reason,
                            reason=reason,
                        )
                outcomes.append(outcome)
                last_attempted = outcome
                if outcome.get("status") == "OOM" and (index > 0 or aimnet2_comparison):
                    outcomes.extend(skipped_after_oom_result() for _ in requests[index + 1 :])
                    break
                if index == 0 and outcome.get("status") != "PASS":
                    break
        except Exception as error:
            if is_cuda_oom(error):
                outcome = failure_result(str(error), status="OOM")
                outcome["reason"] = "CUDA out of memory"
            elif isinstance(error, _CompileFailed):
                outcome = compile_failure_result(error)
            else:
                outcome = failure_result(str(error))
            outcomes.append(outcome)
            last_attempted = outcome
            if outcome["status"] == "OOM" and (point_index > 0 or aimnet2_comparison):
                outcomes.extend(skipped_after_oom_result() for _ in requests[point_index + 1 :])
            elif point_index > 0:
                reason = (
                    f"aborted after point {point_index + 1} failed: "
                    f"{outcome.get('reason') or outcome.get('error')}"
                )
                outcomes.extend(failure_result(reason) for _ in requests[point_index + 1 :])
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception as error:
                    if last_attempted is not None:
                        message = f"session close failed: {type(error).__name__}: {error}"
                        for field in ("error", "reason"):
                            previous = last_attempted.get(field)
                            last_attempted[field] = (
                                f"{previous}; {message}" if previous else message
                            )
                        if last_attempted.get("status") == "PASS":
                            last_attempted["status"] = "FAIL"
                    else:
                        outcomes.append(failure_result(f"session close failed: {error}"))
    print(json.dumps(outcomes, allow_nan=False, sort_keys=True))
    return 0


def load_adapter(family: str) -> Any:
    """Load the family-specific capacity adapter module.

    Parameters
    ----------
    family : str
        Supported model family: ``aimnet2``, ``mace``, ``sevennet``, or ``uma``.

    Returns
    -------
    Any
        Imported adapter module exposing ``open_session``.

    Raises
    ------
    ValueError
        If ``family`` is unsupported.
    """
    if family == "aimnet2":
        from . import _aimnet2 as adapter
    elif family == "mace":
        from . import _mace as adapter
    elif family == "sevennet":
        from . import _sevennet as adapter
    elif family == "uma":
        from . import _uma as adapter
    else:
        raise ValueError(f"unsupported capacity family: {family}")
    return adapter
