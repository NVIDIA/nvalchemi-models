# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``select_attention`` enforces the attention rows' list-capacity scope (``max_slots``): a list wider than the gated capacity of the arch runs the torch reference with the reason."""

import pytest

from nvalchemi_models.models.chi._backends.cute.attention.stage import select_attention
from nvalchemi_models.models.chi._backends.cute.planning.contracts import PrecisionClass
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    ARCH_SM80,
    ARCH_SM90,
    Internal,
    internal_spec,
)


@pytest.mark.parametrize("arch", [ARCH_SM90, ARCH_SM80])
def test_wider_than_the_gated_capacity_runs_the_reference(arch):
    cap = internal_spec(Internal.ATTN_FWD, arch).max_slots
    impl, skipped = select_attention(None, PrecisionClass.DEFAULT, arch, rows=256, slots=cap + 32)
    assert not impl.native
    assert any(f"attention limit {cap}" in s for s in skipped), skipped


@pytest.mark.parametrize("arch", [ARCH_SM90, ARCH_SM80])
def test_within_the_gated_capacity_is_not_refused_by_the_slot_gate(arch):
    cap = internal_spec(Internal.ATTN_FWD, arch).max_slots
    _, skipped = select_attention(None, PrecisionClass.DEFAULT, arch, rows=256, slots=cap)
    assert not any("attention limit" in s for s in skipped), skipped


def test_a_reference_kernel_switch_is_named_in_the_refusal(monkeypatch):
    """with the process-global ``kernel_impl`` on ``reference`` (a later ``kernel_impl=reference`` model build in the same
    process), the bundles read as "do not load"; the reason names the switch so it is not taken for a broken install. CPU: the
    device check is patched true, the switch alone makes ``kernel_usable`` say no (``tests/conftest.py`` restores the switch)."""
    import torch

    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import ARCH_SM103A
    from nvalchemi_models.models.chi._kernels._operations import set_kernel_impl

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    set_kernel_impl("reference")
    impl, skipped = select_attention(
        None, PrecisionClass.HIGH_PRECISION, ARCH_SM103A, rows=256, slots=128
    )
    assert not impl.native
    assert any(
        "do not load" in s and "process-global kernel_impl is 'reference'" in s for s in skipped
    ), skipped
