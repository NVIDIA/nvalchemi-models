# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``AttnImpl.bwd`` on the native route: the accumulating call (``d_nbr_disp_acc`` + ``dpos_acc``) and the PLAIN call (no accumulators: the graph-parallel layer backward with cols != rows, whose row sums come from the reverse-exchange block, and the training reach route) both reach the kernel; the plain call must not raise."""

from __future__ import annotations

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.attention.stage as A
from nvalchemi_models.models.chi._backends.cute.planning.contracts import PrecisionClass
from tests.models.chi._optimized import class_id


class _Rec:
    def __init__(self):
        self.calls = []

    def run(self, *args):
        self.calls.append(args)


def _call(impl, d_acc, p_acc):
    q = torch.zeros(1, 2, 4, 8)
    k = torch.zeros(1, 2, 6, 8)
    g = {"nbr_disp": torch.zeros(1, 4, 3, 3), "nbr_dist": torch.zeros(1, 4, 3), "nbr_col": torch.zeros(1, 4, 3, dtype=torch.int32), "pos": torch.zeros(1, 6, 3),
         "amask": torch.ones(1, 4, dtype=torch.bool), "sid": torch.zeros(1, 6, dtype=torch.int32),
         "tile_rowptr": torch.zeros(1, 2, dtype=torch.int32), "tile_cols": torch.zeros(1, 1, dtype=torch.int32)}  # fmt: skip
    ops = A.AttnOperands(q, k, k, q, q, g, torch.zeros(2, 5), 1.0, 1.0, 1.0, 0)
    z = torch.zeros(1)
    outs = [torch.zeros(1) for _ in range(6)]
    impl.bwd(
        ops,
        z,
        z,
        z,
        z,
        z,
        *outs[:5],
        outs[5],
        torch.zeros(1),
        torch.zeros(1),
        d_nbr_disp_acc=d_acc,
        dpos_acc=p_acc,
    )
    return outs


@pytest.mark.parametrize(
    "prec", [PrecisionClass.DEFAULT, PrecisionClass.HIGH_PRECISION], ids=class_id
)
def test_native_bwd_plain_call_and_accumulating_call(monkeypatch, prec):
    rec = _Rec()
    monkeypatch.setattr(A, "kernel", lambda *a, **k: rec)
    monkeypatch.setattr(
        A, "_pretailed_params", lambda p: p
    )  # the high_precision params tail is a device-side helper: identity here
    impl = A.AttnImpl(prec, True)
    assert impl.acc_in_kernel
    _call(impl, None, None)  # the graph-parallel layer backward: no accumulators (must not raise)
    d_acc, p_acc = torch.zeros(1, 4, 3, 3), torch.zeros(1, 4, 3)
    _call(impl, d_acc, p_acc)  # the single-GPU layer backward: accumulate in the kernel
    plain, acc = rec.calls
    assert len(acc) == len(plain) + 2  # exactly the two accumulators are added
    assert any(a is d_acc for a in acc) and any(a is p_acc for a in acc)
    assert not any(a is d_acc for a in plain)
    with pytest.raises(ValueError, match="together"):
        _call(impl, d_acc, None)
