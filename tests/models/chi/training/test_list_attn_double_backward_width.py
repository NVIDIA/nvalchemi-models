# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The registered list-attention double backward refuses a list wider than 1024 slots in the wrapper (``NotImplementedError``, the six_term line's refusal), instead of reaching the bundle's plain ``ValueError`` (``varhead: list capacity C must be a multiple of 256 in [256, 1024]``)."""

from __future__ import annotations

import types

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as L
from nvalchemi_models.models.chi._backends.cute.training import double_backward as db


@pytest.fixture
def register(monkeypatch):
    """``register(mode)`` registers the double-backward kernels; they are removed (and the class sets put back) after the test."""
    monkeypatch.setattr(L, "_HA_CLASS_SETS", dict(L._HA_CLASS_SETS))
    monkeypatch.setattr(L, "CANONICAL_BUNDLES", L.CANONICAL_BUNDLES)
    yield db.enable
    db.disable()


def _ctx(width: int):
    saved = [None] * 17
    saved[4] = torch.zeros(1, 1, width)  # nbr_dist (P, NR, C)
    return types.SimpleNamespace(
        saved_tensors=tuple(saved), needs_input_grad=(False,) * 25, copied_ops=()
    )


def test_check_dbl_width_edges(register):
    register("auto")
    for precision, word in (("bf16", "bf16:"), ("six_term", "six_term")):
        L._check_dbl_width(precision, torch.zeros(1, 1, 1024))  # at the ceiling: accepted
        with pytest.raises(NotImplementedError, match=word):
            L._check_dbl_width(precision, torch.zeros(1, 1, 1056))


def test_nothing_registered_has_no_width_limit():
    """Without a registered kernel the torch reference runs: it takes any width."""
    for precision in ("bf16", "six_term"):
        L._check_dbl_width(precision, torch.zeros(1, 1, 2048))


@pytest.mark.parametrize("width", [1056, 2048, 8192])
def test_bf16_dbl_branch_refuses_long_range_lists(width, register):
    register("auto")
    with torch.enable_grad(), pytest.raises(NotImplementedError, match=rf"carries {width} slots"):
        L._ListFusedAttentionR7.backward(_ctx(width), None, None, None)


def test_bf16_dbl_branch_reference_mode_is_not_refused_here(register):
    """``reference`` has no width limit: the guard stays out of its way (the call then fails later on the stub, not on the width)."""
    register("reference")
    with torch.enable_grad(), pytest.raises(Exception) as ei:
        L._ListFusedAttentionR7.backward(_ctx(1056), None, None, None)
    assert "carries 1056 slots" not in str(ei.value)
