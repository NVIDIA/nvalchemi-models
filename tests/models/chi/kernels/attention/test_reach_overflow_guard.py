# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The x6 reach forward's overflow-pass geometry (``full_small`` False, kernel.py) never meets the full-capacity prep kernels."""

from __future__ import annotations

import re

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = (KERNELS_ROOT / "sm100/list_attention_forward_high_precision/kernel.py").read_text()


def test_overflow_geometry_needs_more_columns_than_the_identity_prep_arms_take():
    m = re.search(r"full_small = \(N <= (\d+)\) or \(C <= SLOT_SP\) or \(PN <= (\d+)\)", SRC)
    assert m, "the full_small definition moved: re-derive this test"
    min_n_overflow = int(m.group(1)) + 1  # full_small is False only above this many columns
    limits = [
        int(x)
        for x in re.findall(
            r"return (\d+) if TCW == 4 else (\d+)", SRC.split("def identity_limit_for", 1)[1]
        )[0]
    ]
    assert max(limits) < min_n_overflow, (limits, min_n_overflow)


def test_the_full_capacity_prep_arms_assert_the_geometry():
    arm = SRC.split("elif N <= identity_limit:", 1)[1].split('_cache["kpd16"]', 1)[0]
    assert "assert full_small" in arm
    assert re.search(
        r"fuse3 = full_small and", SRC
    )  # kpd163 / kpd3 are full_small only by construction
