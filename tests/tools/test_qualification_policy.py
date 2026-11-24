# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared maintained conversion qualification policy tests."""

from __future__ import annotations

import pytest

from tools._checkpoints import CheckpointSpec
from tools._qualification_policy import (
    qualification_tolerances,
)
from tools.conversion.recipes import _e2e_policy
from tools.e2e import _tolerances


@pytest.mark.parametrize(
    ("family", "expected"),
    (
        (
            "aimnet2",
            {
                "energy_max_abs": 2.0e-3,
                "force_relative_rms": 1.0e-3,
                "stress_max_abs": 2.0e-5,
                "charges_max_abs": 2.0e-4,
            },
        ),
        (
            "mace",
            {
                "energy_max_abs": 2.0e-4,
                "force_relative_rms": 1.0e-3,
                "stress_max_abs": 2.0e-5,
            },
        ),
        (
            "sevennet",
            {
                "energy_max_abs": 2.0e-3,
                "force_relative_rms": 1.0e-3,
                "stress_max_abs": 2.0e-5,
            },
        ),
    ),
)
def test_conversion_policy_and_standalone_tool_share_family_tolerances(
    family: str, expected: dict[str, float]
) -> None:
    spec = CheckpointSpec(
        model="fixture",
        family=family,
        task=None,
        source_url="https://example.invalid/fixture",
        source_sha256="0" * 64,
        source_filename="fixture.model",
        conversion=family,
    )

    assert qualification_tolerances(family) == expected
    assert dict(_e2e_policy(family).tolerances) == expected
    assert _tolerances(spec) == expected
