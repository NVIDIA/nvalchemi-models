# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract checks for complete mapping coverage and qualification policy."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from pydantic import BaseModel

from tools.converter import (
    ConversionResult,
    Coverage,
    QualificationPolicy,
    QualificationResult,
)
from tools.converter._validation import (
    _validate_conversion_coverage,
    _validate_qualification_result,
)


class _Construction(BaseModel):
    width: int = 2


def _coverage_result(
    *,
    consumed_source: frozenset[str] = frozenset({"source.weight"}),
    dropped_source: dict[str, str] | None = None,
    mapped_target: frozenset[str] = frozenset({"weight"}),
    reconstructed_target: dict[str, str] | None = None,
    state_dict: dict[str, torch.Tensor] | None = None,
) -> ConversionResult:
    return ConversionResult(
        model_type="toy",
        construction_version=1,
        construction=_Construction(),
        state_dict=(
            {"weight": torch.ones(2), "bias": torch.zeros(1)} if state_dict is None else state_dict
        ),
        parameter_trainability={"weight": True, "bias": True},
        coverage=Coverage(
            consumed_source=consumed_source,
            dropped_source={"source.unused": "upstream-only statistic"}
            if dropped_source is None
            else dropped_source,
            mapped_target=mapped_target,
            reconstructed_target={"bias": "deterministic zero offset"}
            if reconstructed_target is None
            else reconstructed_target,
        ),
    )


def _target_state() -> dict[str, torch.Tensor]:
    return {"weight": torch.zeros(2), "bias": torch.zeros(1)}


def _policy() -> QualificationPolicy:
    return QualificationPolicy(
        routes=("energy", "forces"),
        comparator_revision="reference-v3",
        tolerances={"energy_rmse": 1e-5, "force_rmse": 2e-4},
        devices={"native": "cuda", "reference": "cpu"},
    )


def _passed_result(policy: QualificationPolicy) -> QualificationResult:
    return QualificationResult(
        status="passed",
        routes=policy.routes,
        metrics={"energy_rmse": 3e-6, "force_rmse": 4e-5},
        tolerances=policy.tolerances,
        devices=policy.devices,
        reason=None,
    )


def test_conversion_coverage_checks_complete_source_and_canonical_target() -> None:
    _validate_conversion_coverage(
        _coverage_result(),
        source_tensors={"source.weight": torch.ones(2), "source.unused": torch.zeros(1)},
        canonical_target=_target_state(),
    )


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (_coverage_result(consumed_source=frozenset()), "source coverage mismatch"),
        (
            _coverage_result(dropped_source={"source.extra": "unused"}),
            "source coverage mismatch",
        ),
        (
            _coverage_result(reconstructed_target={}),
            "target coverage mismatch",
        ),
        (
            _coverage_result(reconstructed_target={"unexpected": "constructed"}),
            "target coverage mismatch",
        ),
        (
            _coverage_result(state_dict={"weight": torch.ones(2)}),
            "state_dict mismatch",
        ),
    ],
)
def test_conversion_coverage_rejects_missing_and_unknown_names(
    result: ConversionResult, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_conversion_coverage(
            result,
            source_tensors={"source.weight": torch.ones(2), "source.unused": torch.zeros(1)},
            canonical_target=_target_state(),
        )


@pytest.mark.parametrize(
    ("tensor", "message"),
    [
        (torch.ones(3), "shape mismatch"),
        (torch.ones(2, dtype=torch.float64), "dtype mismatch"),
        (torch.tensor([float("nan"), 0.0]), "non-finite"),
    ],
)
def test_conversion_coverage_rejects_invalid_mapped_target_tensors(
    tensor: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_conversion_coverage(
            _coverage_result(state_dict={"weight": tensor, "bias": torch.zeros(1)}),
            source_tensors={"source.weight": torch.ones(2), "source.unused": torch.zeros(1)},
            canonical_target=_target_state(),
        )


def test_qualification_pass_must_report_the_fixed_recipe_policy() -> None:
    policy = _policy()
    _validate_qualification_result(
        policy,
        _passed_result(policy),
        skip_numerical_validation=False,
    )

    changed = replace(_passed_result(policy), routes=("energy",))
    with pytest.raises(ValueError, match="routes do not match"):
        _validate_qualification_result(
            policy,
            changed,
            skip_numerical_validation=False,
        )

    changed = replace(_passed_result(policy), tolerances={"energy_rmse": 1e-5})
    with pytest.raises(ValueError, match="tolerances do not match"):
        _validate_qualification_result(
            policy,
            changed,
            skip_numerical_validation=False,
        )

    changed = replace(_passed_result(policy), devices={"native": "cpu", "reference": "cpu"})
    with pytest.raises(ValueError, match="devices do not match"):
        _validate_qualification_result(
            policy,
            changed,
            skip_numerical_validation=False,
        )


def test_qualification_skip_requires_explicit_identity_choice_and_reason() -> None:
    skipped = QualificationResult(
        status="skipped",
        routes=(),
        metrics={},
        tolerances={},
        devices={},
        reason="explicitly skipped by caller",
    )
    with pytest.raises(ValueError, match="requires explicit"):
        _validate_qualification_result(_policy(), skipped, skip_numerical_validation=False)
    _validate_qualification_result(_policy(), skipped, skip_numerical_validation=True)

    no_reason = replace(skipped, reason=" ")
    with pytest.raises(ValueError, match="requires a reason"):
        _validate_qualification_result(_policy(), no_reason, skip_numerical_validation=True)


def test_qualification_failure_never_falls_back_to_explicit_skip() -> None:
    failed = QualificationResult(
        status="failed",
        routes=("energy",),
        metrics={"energy_rmse": 1.0},
        tolerances={"energy_rmse": 1e-5},
        devices={"native": "cuda", "reference": "cpu"},
        reason="reference mismatch",
    )
    with pytest.raises(ValueError, match="qualification failed"):
        _validate_qualification_result(_policy(), failed, skip_numerical_validation=True)
