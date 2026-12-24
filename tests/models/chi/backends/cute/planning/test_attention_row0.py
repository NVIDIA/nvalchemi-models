# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Release attention wrapper: ``AttnOperands.row0`` reaches the bundle calls (graph parallelism M2); the default 0 is the square call."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._backends.cute.attention import stage as A
from nvalchemi_models.models.chi._backends.cute.planning.contracts import PrecisionClass


class _Rec:
    def __init__(self):
        self.calls = []

    def run(self, *args):
        self.calls.append(args)


def _operands(row0=None):
    t = torch.zeros(1)
    g = dict.fromkeys(
        ("nbr_disp", "nbr_dist", "nbr_col", "pos", "amask", "sid", "tile_rowptr", "tile_cols"), t
    )
    kw = {} if row0 is None else {"row0": row0}
    k = torch.zeros(1, 24, 4096, 128, device="meta")
    return A.AttnOperands(
        q=t,
        k=k,
        v=t,
        gq=t,
        gk=t,
        g=g,
        params=t,
        scale=1.0,
        list_cutoff=6.0,
        dv_cubic_scale=0.0,
        **kw,
    )


def _fwd_row0(monkeypatch, row0):
    rec = _Rec()
    monkeypatch.setattr(A, "kernel", lambda *_a, **_k: rec)
    monkeypatch.setattr(A, "check_list_columns", lambda *_a, **_k: None)
    t = torch.zeros(1)
    A.AttnImpl(PrecisionClass.DEFAULT, True).fwd(_operands(row0), t, t, t, t, t, t)
    return rec.calls[0]


def test_row0_reaches_the_forward_bundle(monkeypatch):
    base = _fwd_row0(monkeypatch, None)  # default: the square call
    shifted = _fwd_row0(monkeypatch, 896)
    ints = [
        (i, x, y)
        for i, (x, y) in enumerate(zip(base, shifted, strict=True))
        if isinstance(x, int) and isinstance(y, int)
    ]
    diff = [(i, x, y) for i, x, y in ints if x != y]
    assert len(diff) == 1 and (diff[0][1], diff[0][2]) == (0, 896)
