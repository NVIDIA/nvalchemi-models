# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared lifecycle IDs and assertions for frozen family EFS references."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from tests._support.families import FAMILY_CASES
from tests._support.family_test_data import family_lifecycle_batches, lifecycle_index_variants
from tests._support.seeded_references import (
    SEED,
    ReferenceMismatch,
    assert_input_matches,
    compare_to_case,
    load_document,
    resolve_outputs,
    verify_family_metadata,
)

_REFERENCE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "numerical_references.json"
_GEOMETRY_MODES = ("lattice_shifts", "edge_vectors")
# Lifecycle references are keyed by neighbor-input geometry: every recorded
# family has a lattice-shift encoding, and graph-free families have none.
LIFECYCLE_FAMILY_CASES = tuple(
    case for case in FAMILY_CASES if "lattice_shifts" in case.capabilities.geometry_modes
)


def _case_id(family: str, geometry_mode: str, scenario: str, variant: str = "base") -> str:
    """Format the stable ID shared by one seeded reference lifecycle case."""
    suffix = "" if variant == "base" else f"/{variant}"
    return f"{family}/{geometry_mode}/{scenario}{suffix}"


def expected_lifecycle_case_ids() -> tuple[str, ...]:
    """Derive the complete generated fixture inventory from shared public cases."""
    expected: list[str] = []
    for case in LIFECYCLE_FAMILY_CASES:
        for geometry_mode in _GEOMETRY_MODES:
            if geometry_mode not in case.capabilities.geometry_modes:
                continue
            batches = family_lifecycle_batches(case, torch.device("cpu"), geometry_mode)
            scenarios = tuple(
                dict.fromkeys(name for name, _ in batches if name != "returned_original")
            )
            expected.extend(_case_id(case.name, geometry_mode, scenario) for scenario in scenarios)
            if geometry_mode == "edge_vectors":
                expected.append(
                    _case_id(
                        case.name,
                        geometry_mode,
                        "three_systems_off_axis_periodic",
                        "without_edge_distances",
                    )
                )
            elif geometry_mode == "lattice_shifts":
                representative = dict(batches)["three_systems_off_axis_periodic"]
                expected.extend(
                    _case_id(
                        case.name,
                        geometry_mode,
                        "three_systems_off_axis_periodic",
                        variant_name,
                    )
                    for variant_name, _ in lifecycle_index_variants(case, representative)
                )
    return tuple(expected)


@lru_cache(maxsize=1)
def load_lifecycle_references() -> dict[str, Any]:
    """Load only the complete expected family reference inventory."""
    return load_document(
        _REFERENCE_PATH,
        expected_case_ids=expected_lifecycle_case_ids(),
        expected_families=[case.name for case in LIFECYCLE_FAMILY_CASES],
    )


def verify_lifecycle_model(model: Any, document: dict[str, Any], case: Any, device) -> None:
    """Check the freshly seeded native model once before its golden comparisons."""
    verify_family_metadata(
        model,
        document["families"][case.name],
        seed=SEED,
        device=device,
    )


def assert_lifecycle_reference(
    outputs: dict[str, torch.Tensor],
    document: dict[str, Any],
    case: Any,
    geometry_mode: str,
    scenario: str,
    batch: dict[str, Any],
    *,
    variant: str = "base",
) -> dict[str, Any]:
    """Bind outputs to the saved inputs and compare all saved family outputs."""
    case_scenario = "original" if scenario == "returned_original" else scenario
    case_id = _case_id(case.name, geometry_mode, case_scenario, variant)
    cases = document["cases"]
    try:
        lifecycle_case = cases[case_id]
    except KeyError as exc:
        raise AssertionError(f"missing lifecycle reference case {case_id!r}") from exc
    expectation_id = f"{case.name}/{case_scenario}"
    if lifecycle_case["expectation_id"] != expectation_id:
        raise ReferenceMismatch(
            f"{case_id}: expected direct expectation {expectation_id!r}, "
            f"got {lifecycle_case['expectation_id']!r}"
        )
    if lifecycle_case["geometry_input_mode"] != geometry_mode:
        raise ReferenceMismatch(f"{case_id}: lifecycle geometry input mode differs")
    if variant != "base" and lifecycle_case.get("variant") != variant:
        raise ReferenceMismatch(f"{case_id}: lifecycle variant differs")
    assert_input_matches(case_id, lifecycle_case, batch)
    expected_names = tuple(sorted(resolve_outputs(document, case_id)))
    unexpected_names = outputs.keys() - set(expected_names) - set(case.capabilities.extra_outputs)
    missing_names = set(expected_names) - outputs.keys()
    recorded_names = tuple(name for name in outputs if name in expected_names)
    if unexpected_names or missing_names or recorded_names != expected_names:
        raise ReferenceMismatch(
            f"{case_id}: output names/order differ; expected={expected_names}, "
            f"recorded={recorded_names}, missing={sorted(missing_names)}, "
            f"unexpected={sorted(unexpected_names)}"
        )
    recorded_outputs = {name: outputs[name] for name in expected_names}
    return compare_to_case(recorded_outputs, document, case_id)
