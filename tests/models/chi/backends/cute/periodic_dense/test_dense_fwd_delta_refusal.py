# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU test: the periodic dense route refuses a runtime taper width other than 0.5 A (``periodic_dense_delta``) whatever the architecture, including sm_90 / sm_80 once their rows are opened: the refusal does not depend on the arch gate, so the H / A dense forward kernels are never served a width they were not built for."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd
from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode


@pytest.mark.parametrize("arch", [(10, 3), (10, 0), (9, 0), (8, 0)])
def test_delta_other_than_half_is_refused_on_every_arch(monkeypatch, arch):
    monkeypatch.setattr(
        pd, "PERIODIC_DENSE_RELEASE_ARCHS", frozenset({arch})
    )  # the arch row is open for this arch
    assert pd.periodic_dense_arch_ok(arch)
    monkeypatch.setattr(cutoff_mode, "attn_cutoff_delta", lambda: 0.4)
    with pytest.raises(pd.BundleUnsupported) as e:
        pd._check_pd_delta()
    assert (
        "periodic_dense_delta" in repr(e.value)
        or getattr(e.value, "code", None) == "periodic_dense_delta"
        or "0.4" in str(e.value)
    )


def test_delta_half_is_served(monkeypatch):
    monkeypatch.setattr(cutoff_mode, "attn_cutoff_delta", lambda: 0.5)
    pd._check_pd_delta()


def test_band_weight_bound_and_refusal():
    """The band-weight refusal (``periodic_band_weight``): m = -23 bounds the band at b log2e <= -23 * 1.4427 = -33.2 (env >= 0 only lowers |b|); a weak m is refused."""
    ok = (30.0, 6.0, 8.0, -23.0)  # bound = m log2e (1 - env(c1 - 0.5)) <= -20 for any env <= 0.4
    assert pd.band_b_bound(ok) < -20.0
    pd._check_band_weight([ok, ok])
    weak = (30.0, 6.0, 8.0, -10.0)
    with pytest.raises(pd.BundleUnsupported) as e:
        pd._check_band_weight([ok, weak])
    assert (
        "periodic_band_weight" in repr(e.value)
        or getattr(e.value, "code", None) == "periodic_band_weight"
        or "layer 1" in str(e.value)
    )
    heavy = (
        1.0,
        1.0,
        0.1,
        -23.0,
    )  # a heavy envelope at c1 - delta (env ~ 0.93): bound -2.2, refused even with m = -23
    assert pd.band_b_bound(heavy) > -20.0
    with pytest.raises(pd.BundleUnsupported):
        pd._check_band_weight([heavy])
