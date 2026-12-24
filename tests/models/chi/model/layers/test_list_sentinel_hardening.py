# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The padding sentinel is stored as ``fp32(2 lc)``: every in-tree reference derives 'live' with ``list_far`` so a fp64 caller cannot misclassify padding."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention.capacity import list_far

# fp32(2 lc) < 2 lc for these, > 2 lc or equal for the others
CUTOFFS = (6.0, 8.0, 9.9, 10.0, 10.4, 10.5, 10.8, 11.9, 13.1, 13.2, 13.3)


def _row(lc: float, n_live: int, c: int, dtype: torch.dtype) -> torch.Tensor:
    d = torch.full(
        (1, 1, c), 2.0 * lc, dtype=torch.float32
    )  # the builders store the sentinel in fp32
    d[..., :n_live] = torch.linspace(0.5, 0.9 * lc, n_live)
    return d.to(dtype)


@pytest.mark.parametrize("lc", CUTOFFS)
def test_fp64_live_set_matches_fp32(lc):
    d32 = _row(lc, 5, 32, torch.float32)
    d64 = d32.double()
    live32 = d32 < list_far(lc)
    live64 = d64 < list_far(lc)
    assert torch.equal(live32, live64)
    assert int(live64.sum()) == 5
    # a fp64-native list (sentinel 2 lc in fp64) is also dead
    native = torch.full((1, 1, 32), 2.0 * lc, dtype=torch.float64)
    assert not bool((native < list_far(lc)).any())


def test_naive_fp64_compare_is_the_bug():
    d64 = _row(10.4, 5, 32, torch.float32).double()
    assert (
        int((d64 < 2.0 * 10.4).sum()) == 32
    )  # why list_far exists: the upcast sentinel is "live" against the double 2 lc
