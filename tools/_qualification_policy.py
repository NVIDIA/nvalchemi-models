# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared maintained E2E qualification tolerances."""

from __future__ import annotations

_E2E_TOLERANCES = {
    "aimnet2": {
        "energy_max_abs": 2.0e-3,
        "force_relative_rms": 1.0e-3,
        "stress_max_abs": 2.0e-5,
        "charges_max_abs": 2.0e-4,
    },
    "mace": {
        "energy_max_abs": 2.0e-4,
        "force_relative_rms": 1.0e-3,
        "stress_max_abs": 2.0e-5,
    },
    "sevennet": {
        "energy_max_abs": 2.0e-3,
        "force_relative_rms": 1.0e-3,
        "stress_max_abs": 2.0e-5,
    },
}


def qualification_tolerances(family: str) -> dict[str, float]:
    return dict(_E2E_TOLERANCES[family])
