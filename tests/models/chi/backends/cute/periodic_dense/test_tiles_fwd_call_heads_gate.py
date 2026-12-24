# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU: the tiles forward's head-count gate. The sm100 forward (``periodic_presplit.py``) runs the students' real 4 / 8 dense heads
(``fwd_takes_call_heads``); the sm90 / sm80 forwards run 12 and the wrapper refuses any other head count (``tiles.fwd`` /
``tiles.fwd_setup``: ValueError before a bundle load or launch)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as RT
from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as TL

DEV = torch.device("cuda", 0)


def _takes_call_heads(device) -> bool:
    gate = getattr(TL, "fwd_takes_call_heads", None) or RT.fwd_takes_call_heads
    return gate(device)


def _q(hd, n=128):
    return SimpleNamespace(shape=(1, 1, hd, n, 128), device=DEV)


def _fwd(q):
    TL.fwd(q, q, q, None, None, 1.0, 0.0, None, q, q)


def _setup(hd):
    TL.fwd_setup(128, 4, 4096, DEV, hd=hd)


@pytest.fixture
def cc(monkeypatch):
    def set_cc(major):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (major, 0))

    # never a bundle: the gate is what is under test
    monkeypatch.setattr(TL, "load", lambda name: None)
    monkeypatch.setattr(TL, "backend_error", lambda name: "not loaded (test)")
    return set_cc


@pytest.mark.parametrize(("major", "call_heads"), [(8, False), (9, False), (10, True), (12, False)])
def test_fwd_takes_call_heads_on_sm100_only(cc, major, call_heads):
    cc(major)
    assert _takes_call_heads(DEV) is call_heads
    assert _takes_call_heads(torch.device("cpu")) is False


@pytest.mark.parametrize("call", [_fwd, _setup], ids=["fwd", "fwd_setup"])
@pytest.mark.parametrize("hd", [4, 8, 12])
def test_sm100_passes_the_head_gate_at_shipped_heads(cc, call, hd):
    cc(10)
    # past the head gate: the (absent) bundle load is next
    with pytest.raises(RuntimeError, match="bundle unavailable"):
        call(_q(hd) if call is _fwd else hd)


@pytest.mark.parametrize("call", [_fwd, _setup], ids=["fwd", "fwd_setup"])
@pytest.mark.parametrize("major", [8, 9])
@pytest.mark.parametrize("hd", [4, 8])
def test_sm90_sm80_refuse_student_heads(cc, call, major, hd):
    cc(major)
    with pytest.raises(ValueError, match="dense heads"):
        call(_q(hd) if call is _fwd else hd)


@pytest.mark.parametrize("call", [_fwd, _setup], ids=["fwd", "fwd_setup"])
@pytest.mark.parametrize("major", [8, 9])
def test_sm90_sm80_pass_the_head_gate_at_12(cc, call, major):
    cc(major)
    with pytest.raises(RuntimeError, match="bundle unavailable"):
        call(_q(12) if call is _fwd else 12)


@pytest.mark.parametrize("call", [_fwd, _setup], ids=["fwd", "fwd_setup"])
@pytest.mark.parametrize("hd", [6, 16])
def test_sm100_refuses_unshipped_head_counts(cc, call, hd):
    cc(10)
    with pytest.raises(ValueError, match="dense heads"):
        call(_q(hd) if call is _fwd else hd)
