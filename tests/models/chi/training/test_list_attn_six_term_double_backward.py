# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The six_term list-attention reach pair is differentiable once more through the registered six_term double backward kernel (``list_attention_double_backward_high_precision``), against a RECORDING kernel (no DSL; runs on CPU)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
from tests.models.chi.kernels.attention.test_list_attn_six_term import _wrapper_call

DBL = db.LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION


class _Recorder:
    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, name, device=None):
        rec = self

        class _K:
            def run(self, *args):
                rec.calls.append((name, args))
                n = 10 if name == DBL else 4  # the double backward writes ten second-order outputs
                for t in args[-n:]:
                    t.zero_()

        return _K()


@pytest.fixture
def recorder(monkeypatch):
    """A recording stand-in for the kernel loader of the wrapper and of the double-backward launches; the registration is undone afterwards."""
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    monkeypatch.setattr(db, "kernel", rec)
    monkeypatch.setattr(lfa, "_HA_CLASS_SETS", dict(lfa._HA_CLASS_SETS))
    monkeypatch.setattr(lfa, "CANONICAL_BUNDLES", lfa.CANONICAL_BUNDLES)
    yield rec
    db.disable()


def test_six_term_reach_pair_double_backward_is_the_six_term_double_backward_bundle(
    recorder, monkeypatch
):
    """The reach backward is differentiable once more through the six_term double backward bundle (fed the reach forward's o32 / lse);
    a list wider than the bundle's 1024 slots has no double backward and says so."""
    monkeypatch.setattr(lfa, "_PRECISION", "six_term")
    monkeypatch.setattr(lfa, "_REFERENCE", False)
    db.enable("kernel")
    leaves: list = []
    o32, D, _lse = _wrapper_call(96, grad=True, leaves=leaves)
    g = torch.autograd.grad(
        o32.sum() + D.sum(), leaves, create_graph=True
    )  # the first-order gradients, differentiable
    torch.autograd.grad(
        sum(t.sum() for t in g), leaves, allow_unused=True
    )  # ... and differentiated once more
    assert [c[0] for c in recorder.calls] == [
        lfa.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE,
        lfa.LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE,
        DBL,
    ]
    o32, D, _lse = _wrapper_call(1056, grad=True)
    with pytest.raises(NotImplementedError, match="double backward"):
        (o32.sum() + D.sum()).backward(create_graph=True)
