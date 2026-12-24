# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``kernel_switches`` returns the four process switches as a copy that cannot change them."""

from __future__ import annotations

from nvalchemi_models.models.chi import training


def test_it_returns_the_four_switches():
    assert set(training.kernel_switches()) == {
        "kernel_impl",
        "kernel_precision",
        "list_attn_capacity",
        "attn_cutoff_delta",
    }


def test_changing_the_result_changes_nothing():
    first = training.kernel_switches()
    first["kernel_precision"] = "six_term" if first["kernel_precision"] == "bf16" else "bf16"
    first["list_attn_capacity"] = 7
    first.clear()
    assert training.kernel_switches() == training.kernel_switches()
    assert training.kernel_switches()["list_attn_capacity"] != 7
    assert len(training.kernel_switches()) == 4
