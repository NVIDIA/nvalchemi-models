# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU: the fp32 tiles backward's head-count gate. The sm80 and sm100 backwards run the students' real 4 / 8 dense heads
(``bwd_takes_call_heads``); sm90 hard-codes 12 and refuses any other head count before a launch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as RT
from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as TL


def _takes_call_heads(device) -> bool:
    gate = getattr(TL, "bwd_takes_call_heads", None) or RT.bwd_takes_call_heads
    return gate(device)


def _q(hd, n=128):
    return SimpleNamespace(shape=(1, 1, hd, n, 16), device=torch.device("cuda", 0))


def _bwd(q):
    TL.bwd(q, q, q, q, q, q, None, None, 1.0, 0.0, q, q, q, None, None, None)


@pytest.fixture
def cc(monkeypatch):
    def set_cc(major):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (major, 0))

    # never a bundle: the gate is what is under test
    monkeypatch.setattr(TL, "load", lambda name: None)
    monkeypatch.setattr(TL, "backend_error", lambda name: "not loaded (test)")
    return set_cc


@pytest.mark.parametrize(("major", "call_heads"), [(8, True), (9, False), (10, True), (12, False)])
def test_bwd_takes_call_heads_on_sm80_and_sm100(cc, major, call_heads):
    cc(major)
    assert _takes_call_heads(torch.device("cuda", 0)) is call_heads
    assert _takes_call_heads(torch.device("cpu")) is False


@pytest.mark.parametrize("major", [8, 10])
@pytest.mark.parametrize("hd", [4, 8, 12])
def test_sm80_sm100_pass_the_head_gate_at_shipped_heads(cc, major, hd):
    cc(major)
    # past the head gate: the (absent) bundle load is next
    with pytest.raises(RuntimeError, match="bundle unavailable"):
        _bwd(_q(hd))


@pytest.mark.parametrize("hd", [4, 8])
def test_sm90_refuses_student_heads(cc, hd):
    cc(9)
    with pytest.raises(ValueError, match="dense heads"):
        _bwd(_q(hd))


@pytest.mark.parametrize("major", [8, 10])
@pytest.mark.parametrize("hd", [6, 16])
def test_sm80_sm100_refuse_unshipped_head_counts(cc, major, hd):
    cc(major)
    with pytest.raises(ValueError, match="dense heads"):
        _bwd(_q(hd))
