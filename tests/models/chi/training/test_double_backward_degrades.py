# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``kernel_impl=auto`` on a GPU the bundles do not run on, with the double-backward kernels in the class sets: the route decision walks the forward, the backward AND the double backward of the precision line (one bundle without a kernel for this GPU keeps the whole line on the torch reference, never a native forward / backward next to a torch double backward)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as LFA
from nvalchemi_models.models.chi._backends.cute.planning import route_report as rr
from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
from nvalchemi_models.models.chi._kernels import _operations as reg
from tests.models.chi._arch import skip_unless_arch_folders
from tests.models.chi.training._ops import skip_unless_ops

BF16_DBL = db.LIST_ATTENTION_DOUBLE_BACKWARD
SIX_TERM_DBL = db.LIST_ATTENTION_DOUBLE_BACKWARD_HIGH_PRECISION


@pytest.fixture(autouse=True)
def _fresh_route_decision(monkeypatch):
    """``_unsupported_gpu`` memoizes its process-wide decision (so the compiled trace reads a stored bool): every test decides afresh."""
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [])


@pytest.fixture(autouse=True)
def _double_backward_in_the_class_sets(monkeypatch):
    """The class sets as the training package leaves them: the double backward of each line joins its set (put back after the test)."""
    monkeypatch.setattr(LFA, "_HA_CLASS_SETS", dict(LFA._HA_CLASS_SETS))
    monkeypatch.setattr(LFA, "CANONICAL_BUNDLES", LFA.CANONICAL_BUNDLES)
    LFA.register_class_bundles("bf16", (BF16_DBL,))
    LFA.register_class_bundles("six_term", (SIX_TERM_DBL,))


@pytest.fixture
def _fresh_pair_decision(monkeypatch):
    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})


def _fake_gpu(monkeypatch, cap, training=True):
    monkeypatch.setattr(
        rr, "_TORCH_FALLBACK_ALLOWED", training
    )  # the degrade route is training's (the no-eager-fallback exemption)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)
    monkeypatch.setattr(LFA, "_LOGGED_UNSUPPORTED", False)
    monkeypatch.setattr(LFA, "_REFERENCE", False)
    monkeypatch.setattr(reg, "_KERNEL_IMPL", "auto")


def _subdir(name: str) -> str:
    return reg.CUTE_SPECS[name].subdir if name in reg.CUTE_SPECS else name


@skip_unless_ops(BF16_DBL)
def test_canonical_needs_every_bf16_bundle_it_can_launch(monkeypatch, _fresh_pair_decision):
    """The probe walks ``CANONICAL_BUNDLES`` (the forwards and backwards of both lines plus the registered double backwards; one process-wide decision for both lines): ONE bundle without a kernel for this GPU, a double backward included, sends canonical execution to the torch reference."""
    missing = BF16_DBL
    assert missing in LFA.CANONICAL_BUNDLES
    _fake_gpu(monkeypatch, (9, 0))
    seen = []

    def fake_kernel(name, *a, **k):
        seen.append(name)
        if name == missing:
            raise RuntimeError(
                f"bundle {name}: no kernel for sm_90 (the kernels are Blackwell ...)"
            )

    monkeypatch.setattr(LFA, "kernel", fake_kernel)
    assert LFA._reference_route() is True
    assert missing in seen and LFA._UNSUPPORTED_DECIDED == [True]


@skip_unless_ops(BF16_DBL, SIX_TERM_DBL)
def test_canonical_serves_the_kernels_when_the_whole_set_loads(monkeypatch, _fresh_pair_decision):
    _fake_gpu(monkeypatch, (9, 0))
    seen = []
    monkeypatch.setattr(LFA, "kernel", lambda name, *a, **k: seen.append(name))
    assert LFA._reference_route() is False
    assert (
        tuple(seen) == LFA._HA_CLASS_SETS[LFA._PRECISION]
    )  # served per class (the pair check decides first)


@skip_unless_ops(BF16_DBL)
def test_hopper_line_is_served_once_the_set_ships_sm90(monkeypatch, _fresh_pair_decision):
    """The default line is served on a cc-9 device now that its whole set ships sm_90 rows (forward, backward, bf16 double backward): the bf16 line is no
    longer the reference there (a set that does not load keeps the reference)."""
    skip_unless_arch_folders("sm90")
    _fake_gpu(monkeypatch, (9, 0))
    monkeypatch.setattr(reg, "_MODULES", {})
    monkeypatch.setattr(LFA, "_PRECISION", "bf16")
    assert BF16_DBL in LFA._HA_CLASS_SETS["bf16"]
    shipped = [
        n for n in LFA._HA_CLASS_SETS["bf16"] if bundle_layout.op_present(_subdir(n), reg.BUNDLES)
    ]
    for name in shipped:  # an unshipped bundle is not probed
        assert (9, 0) in reg.bundle_capabilities(name), name
    loaded = []
    monkeypatch.setattr(LFA, "kernel", lambda name, *a, **k: loaded.append(name) or object())
    assert LFA._reference_route() is False
    assert loaded == shipped
    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [True])

    def _no_load(*a, **k):
        raise RuntimeError("not loadable")

    monkeypatch.setattr(LFA, "kernel", _no_load)
    assert LFA._reference_route() is True


@skip_unless_ops(SIX_TERM_DBL)
def test_hopper_high_precision_line_is_served_by_the_pair_at_training_capacities(
    monkeypatch, _fresh_pair_decision
):
    """The six_term (high-precision) line on a cc-9 device whose reach pair and double backward load is NOT the reference (the sm_90 training enable); a set that
    does not load keeps the reference."""
    _fake_gpu(monkeypatch, (9, 0))
    monkeypatch.setattr(LFA, "_PRECISION", "six_term")
    loaded = []
    monkeypatch.setattr(LFA, "kernel", lambda name, *a, **k: loaded.append(name) or object())
    assert LFA._reference_route() is False
    assert loaded == list(
        LFA._HA_CLASS_SETS["six_term"]
    )  # fwd + bwd + the six_term double backward
    assert LFA._reference_route() is False and len(loaded) == 3  # memoized

    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})

    def _no_pair(name, *a, **k):
        raise RuntimeError("not loadable")

    monkeypatch.setattr(LFA, "kernel", _no_pair)
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [True])
    assert LFA._reference_route() is True


@skip_unless_ops(SIX_TERM_DBL)
def test_sm80_high_precision_training_is_served_by_the_pair(monkeypatch, _fresh_pair_decision):
    """A set that does not load keeps the reference."""
    skip_unless_arch_folders("sm80")
    _fake_gpu(monkeypatch, (8, 0))
    monkeypatch.setattr(LFA, "_PRECISION", "six_term")
    assert (8, 0) in reg.bundle_capabilities("list_attention_backward_high_precision")
    assert (8, 0) in reg.bundle_capabilities("list_attention_forward_high_precision")
    loaded = []
    monkeypatch.setattr(LFA, "kernel", lambda name, *a, **k: loaded.append(name) or object())
    assert LFA._reference_route() is False
    assert loaded == list(LFA._HA_CLASS_SETS["six_term"])

    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})
    monkeypatch.setattr(
        LFA, "kernel", lambda name, *a, **k: (_ for _ in ()).throw(RuntimeError("Blackwell only"))
    )
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [True])
    assert LFA._reference_route() is True


@skip_unless_ops(BF16_DBL, SIX_TERM_DBL)
@pytest.mark.parametrize("cc", [(9, 0), (8, 0)])
def test_ha_training_gate_is_per_class_and_needs_the_double_backward(
    monkeypatch, _fresh_pair_decision, cc
):
    """Per-class split: the high_precision line is native when its set (fwd + bwd + double backward) loads even though the default backwards do not; the
    default line stays on the reference when any bundle of ITS set does not load; a missing double backward keeps the whole line on the reference
    (no native fwd / bwd next to a torch double backward)."""
    _fake_gpu(monkeypatch, cc)
    default_missing = {LFA.LIST_ATTN_BWD_BUNDLE, BF16_DBL}

    def _load(name, *a, **k):
        if name in default_missing:
            raise RuntimeError("the kernel bundle needs a Blackwell GPU")
        return object()

    monkeypatch.setattr(LFA, "kernel", _load)
    monkeypatch.setattr(LFA, "_PRECISION", "six_term")
    assert LFA._reference_route() is False
    monkeypatch.setattr(LFA, "_PRECISION", "bf16")
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [])
    assert LFA._reference_route() is True

    monkeypatch.setattr(LFA, "_HOPPER_PAIR", {})
    monkeypatch.setattr(LFA, "_UNSUPPORTED_DECIDED", [True])
    monkeypatch.setattr(LFA, "_PRECISION", "six_term")
    default_missing.add(SIX_TERM_DBL)
    assert LFA._reference_route() is True
