# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``disp_moments._dm_fwd_gbox``: the per-device box pre-pass workspace grows, but a buffer that growth replaced is never freed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm


@pytest.fixture(autouse=True)
def _clean_workspace():
    dm._DM_FWD_WS.clear()
    dm._DM_FWD_WS_RETIRED.clear()
    yield
    dm._DM_FWD_WS.clear()
    dm._DM_FWD_WS_RETIRED.clear()


def _bundle(floats_per_column: int = 1):
    return SimpleNamespace(
        module=SimpleNamespace(workspace_floats=lambda p, n: p * n * floats_per_column)
    )


def test_growth_keeps_the_replaced_buffer_alive_and_untouched():
    k, dev = _bundle(), torch.device("cpu")
    small = dm._dm_fwd_gbox(k, dev, 1, 100)
    small.fill_(7.0)
    big = dm._dm_fwd_gbox(k, dev, 1, 1000)
    assert big is not small and big.numel() >= 1000
    assert any(
        r is small for r in dm._DM_FWD_WS_RETIRED
    )  # a captured graph pointing at it stays valid
    assert bool((small == 7.0).all())


def test_a_request_that_fits_reuses_the_buffer():
    k, dev = _bundle(), torch.device("cpu")
    first = dm._dm_fwd_gbox(k, dev, 1, 500)
    assert dm._dm_fwd_gbox(k, dev, 1, 100) is first
    assert dm._dm_fwd_gbox(k, dev, 1, 500) is first
    assert dm._DM_FWD_WS_RETIRED == []


def test_growth_at_least_doubles_so_the_retired_total_stays_below_the_final_buffer():
    k, dev = _bundle(), torch.device("cpu")
    for n in (100, 101, 102, 103, 5000):
        dm._dm_fwd_gbox(k, dev, 1, n)
    final = dm._DM_FWD_WS[str(dev)].numel()
    assert sum(b.numel() for b in dm._DM_FWD_WS_RETIRED) < final


def test_no_workspace_needed_returns_none():
    assert dm._dm_fwd_gbox(_bundle(0), torch.device("cpu"), 1, 100) is None
    assert (
        dm._dm_fwd_gbox(SimpleNamespace(module=SimpleNamespace()), torch.device("cpu"), 1, 100)
        is None
    )
