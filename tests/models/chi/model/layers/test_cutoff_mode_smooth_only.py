# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The smooth cutoff is the only one (no mode switch), the hard-only bundles (the mega whole-layer pair) are refused on load, a loaded bundle file must have compiled ``ATTN_CUTOFF_SMOOTH``, and a source scan keeps ``SMOOTH_UNPORTED_BUNDLES`` honest."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._layers.attention import cutoff as cm
from tests.models.chi._arch import skip_unless_kernel_tree
from tests.models.chi.smooth_cutoff_strip import bundle_implements_smooth

FWD = "list_attention_forward_high_precision"


@pytest.fixture(autouse=True)
def _delta(monkeypatch):
    monkeypatch.setattr(cm, "_DELTA", cm.DEFAULT_DELTA)


def test_mode_is_smooth_only():
    # no mode switch exists: the cutoff is smooth, the taper width is the only (runtime) knob
    assert cm.attn_cutoff_mode() == "smooth" == cm.MODE
    assert (
        cm.set_attn_cutoff_delta(0.3, logit_cap=10.0) == 0.3 and cm.attn_cutoff_delta() == 0.3
    )  # runtime
    with pytest.raises(ValueError, match="attn_logit_cap"):
        cm.set_attn_cutoff_delta(0.3, logit_cap=12.0)
    for bad in (0.0, -0.5, float("nan")):
        with pytest.raises(ValueError, match="attn_cutoff_delta"):
            cm.set_attn_cutoff_delta(bad)
    assert not hasattr(cm, "set_attn_cutoff_mode") and not hasattr(cm, "bundle_supports")


def test_every_cutoff_bundle_implements_smooth():
    """Source scan: every score-forming bundle (the mega whole-layer pair included, since their smooth ports landed)
    defines ``ATTN_CUTOFF_SMOOTH`` in each file that forms scores, so ``SMOOTH_UNPORTED_BUNDLES`` is empty."""
    skip_unless_kernel_tree("training")
    for n in sorted(cm.CUTOFF_BUNDLES):
        assert bundle_implements_smooth(n), n
    assert frozenset() == cm.SMOOTH_UNPORTED_BUNDLES


def test_unported_bundles_are_refused_on_load(monkeypatch):
    """Whatever ``SMOOTH_UNPORTED_BUNDLES`` still lists is refused on load; every other cutoff bundle loads."""
    for n in sorted(cm.CUTOFF_BUNDLES - cm.SMOOTH_UNPORTED_BUNDLES):
        cm.note_bundle_loaded(n)
    cm.note_bundle_loaded("not_a_cutoff_bundle")  # no-op
    for n in sorted(cm.SMOOTH_UNPORTED_BUNDLES):
        with pytest.raises(RuntimeError, match="implements only the hard attention cutoff"):
            cm.note_bundle_loaded(n)


class _FakeMod:
    __name__ = "fake"

    def __init__(self, smooth):
        self.ATTN_CUTOFF_SMOOTH = smooth


def test_loaded_module_constants_must_be_smooth():
    cm.note_bundle_loaded("list_attention_forward", _FakeMod(True))
    with pytest.raises(RuntimeError, match="compiled without ATTN_CUTOFF_SMOOTH"):
        cm.note_bundle_loaded("list_attention_forward", _FakeMod(False))
