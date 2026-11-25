# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private validation for mapped conversion and qualification results."""

from __future__ import annotations

from collections.abc import Mapping, Set

import torch

from tools.converter._records import (
    ConversionResult,
    QualificationPolicy,
    QualificationResult,
)


def _validate_conversion_coverage(
    result: ConversionResult,
    source_tensors: Mapping[str, torch.Tensor],
    canonical_target: Mapping[str, torch.Tensor],
) -> None:
    """Check both sides of a mapper's accounting against observed tensors.

    Parameters
    ----------
    result : ConversionResult
        Explicitly mapped or deterministically reconstructed output and its
        source/target coverage declarations.
    source_tensors : Mapping[str, torch.Tensor]
        Actual source tensor inventory emitted by the extractor.
    canonical_target : Mapping[str, torch.Tensor]
        Tensor inventory from the freshly constructed registered target model.

    Raises
    ------
    TypeError
        If a supplied record or canonical tensor inventory has an invalid type.
    ValueError
        If accounting is incomplete or contains unknown keys, or if mapped
        target tensors conflict with the constructed model's shape or dtype.
    """
    if not isinstance(result, ConversionResult):
        raise TypeError("result must be a ConversionResult")
    _validate_tensor_inventory(source_tensors, "source_tensors")
    _validate_tensor_inventory(canonical_target, "canonical_target")

    coverage = result.coverage
    source_keys = set(source_tensors)
    accounted_source = set(coverage.consumed_source) | set(coverage.dropped_source)
    if coverage.consumed_source.intersection(coverage.dropped_source):
        raise ValueError("consumed_source and dropped_source must be disjoint")
    _require_exact_keys("source coverage", source_keys, accounted_source)
    _require_nonempty_reasons(coverage.dropped_source, "dropped_source")

    target_keys = set(canonical_target)
    mapped_keys = set(coverage.mapped_target)
    reconstructed_keys = set(coverage.reconstructed_target)
    if mapped_keys.intersection(reconstructed_keys):
        raise ValueError("mapped_target and reconstructed_target must be disjoint")
    _require_exact_keys("target coverage", target_keys, mapped_keys | reconstructed_keys)
    _require_nonempty_reasons(coverage.reconstructed_target, "reconstructed_target")

    result_keys = set(result.state_dict)
    _require_exact_keys("state_dict", target_keys, result_keys)
    for name, expected in canonical_target.items():
        actual = result.state_dict[name]
        if tuple(actual.shape) != tuple(expected.shape):
            raise ValueError(f"shape mismatch for mapped target tensor {name!r}")
        if actual.dtype != expected.dtype:
            raise ValueError(f"dtype mismatch for mapped target tensor {name!r}")
        if (actual.is_floating_point() or actual.is_complex()) and not bool(
            torch.isfinite(actual).all()
        ):
            raise ValueError(f"non-finite mapped target tensor {name!r}")


def _validate_tensor_inventory(tensors: Mapping[str, torch.Tensor], field: str) -> None:
    """Require a named mapping of non-meta tensors for coverage comparison."""
    if not isinstance(tensors, Mapping):
        raise TypeError(f"{field} must be a tensor mapping")
    for name, tensor in tensors.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{field} names must be non-empty strings")
        if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
            raise TypeError(f"{field}[{name!r}] must be a materialized torch.Tensor")


def _require_exact_keys(label: str, expected: Set[str], actual: Set[str]) -> None:
    """Raise with the missing and unknown names when two key sets differ."""
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        raise ValueError(f"{label} mismatch: missing={missing}, unknown={unknown}")


def _require_nonempty_reasons(reasons: Mapping[str, str], field: str) -> None:
    """Require each explicitly dropped or reconstructed key to have a reason."""
    if any(not isinstance(reason, str) or not reason.strip() for reason in reasons.values()):
        raise ValueError(f"{field} must contain non-empty reasons")


def _validate_qualification_result(
    policy: QualificationPolicy,
    result: QualificationResult,
    *,
    skip_numerical_validation: bool,
) -> None:
    """Validate a qualifier outcome against the fixed recipe policy.

    Parameters
    ----------
    policy : QualificationPolicy
        Routes, comparator tolerances and comparison devices fixed by the recipe.
    result : QualificationResult
        Outcome returned by the recipe qualifier or synthesized for an explicit
        numerical-validation skip.
    skip_numerical_validation : bool
        Whether the caller explicitly selected the skip behavior for this
        conversion identity.

    Raises
    ------
    TypeError
        If the policy or result is not the corresponding public record.
    ValueError
        If a passed result omits a policy metric or reports different routes,
        tolerances or devices; if a skip lacks explicit authorization or a reason;
        or if the qualifier reported failure.

    Returns
    -------
    None
        The function returns only after the outcome satisfies the fixed policy.
    """
    if not isinstance(policy, QualificationPolicy):
        raise TypeError("policy must be a QualificationPolicy")
    if not isinstance(result, QualificationResult):
        raise TypeError("result must be a QualificationResult")

    if result.status == "passed":
        if skip_numerical_validation:
            raise ValueError("an explicit numerical-validation skip must be recorded as skipped")
        missing_metrics = sorted(set(policy.tolerances) - set(result.metrics))
        if missing_metrics:
            raise ValueError(f"passed qualification is missing required metrics: {missing_metrics}")
        if result.routes != policy.routes:
            raise ValueError("passed qualification routes do not match the recipe policy")
        if result.tolerances != policy.tolerances:
            raise ValueError("passed qualification tolerances do not match the recipe policy")
        if result.devices != policy.devices:
            raise ValueError("passed qualification devices do not match the recipe policy")
    elif result.status == "failed":
        raise ValueError(f"numerical qualification failed: {result.reason or 'no reason supplied'}")
    else:
        if not skip_numerical_validation:
            raise ValueError("skipped qualification requires explicit numerical-validation skip")
        if result.reason is None or not result.reason.strip():
            raise ValueError("skipped qualification requires a reason")
