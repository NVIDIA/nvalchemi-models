# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight-keyed caches of the release path must not serve a FREED tensor's entry to another tensor that reuses its address (and in-place version)."""

from __future__ import annotations

import re

import torch

from nvalchemi_models.models.chi._backends.cute.embedding import stage as emb
from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

KERNELS = KERNELS_ROOT / "sm100/embedding_forward"


def _collide(t: torch.Tensor, ptr: int = 4096) -> torch.Tensor:
    t.data_ptr = lambda: ptr  # a freed table's address reused by another model's: the same key
    return t


def test_groups_past_0_live_does_not_serve_a_freed_tables_answer():
    emb._GROUPS_LIVE.clear()
    a = _collide(torch.zeros(4, 3))
    assert emb._groups_past_0_live(a) is False
    b = torch.zeros(4, 3)
    b[2, 1] = 1.0  # a wide group live
    _collide(b)
    assert emb._groups_past_0_live(b) is True
    assert emb._groups_past_0_live(b) is True  # and it stays cached for its own table


def test_groups_past_0_live_for_is_reread_eagerly():
    emb._GROUPS_LIVE.clear()
    gmt_a, gmt_b = torch.zeros(4, 3), torch.zeros(4, 3)
    gmt_b[2, 1] = 1.0
    ds_a, ds_b = torch.tensor([0, 1]), torch.tensor([2, 3])
    for t in (gmt_a, gmt_b):
        _collide(t, 1)
    for t in (ds_a, ds_b):
        _collide(t, 2)
    assert emb._groups_past_0_live_for(gmt_a, ds_a) is False
    assert emb._groups_past_0_live_for(gmt_b, ds_b) is True  # eager: re-read, not A's entry


def test_fused_embedding_forward_plan_checks_weight_identity():
    src = (KERNELS / "kernel.py").read_text()
    assert re.search(r"weakref\.ref\(w(, \w+)?\) for w in wts", src) and "r() is not w" in src
