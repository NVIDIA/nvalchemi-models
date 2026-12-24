# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``OptimizedPipeline.measure_live_slots``: a shape the native geometry prep cannot serve is the typed refusal (``measure_live_slots_not_native``),
never the torch list build behind a native pipeline; the explicit reference opt-in takes the torch build; a native shape is unchanged."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.planning import pipeline, route_report


def _fake_pipe(why):
    return SimpleNamespace(
        native=True, device=torch.device("cpu"), spec=SimpleNamespace(cutoff_caps=(6.0,))
    ), why


def _inputs():
    return SimpleNamespace(pos=torch.zeros(1, 8, 3), cell=torch.eye(3)[None], pbc=torch.ones(1, 3, dtype=torch.bool),
                           sample_id=torch.zeros(1, 8, dtype=torch.int64))  # fmt: skip


def test_measure_live_slots_refuses_a_shape_geom_prep_cannot_serve(monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    fake, why = _fake_pipe("more than 4096 tiles per pack (tile_csr)")
    monkeypatch.setattr(pipeline.geometry_prep, "native_reason", lambda *a: why)
    monkeypatch.setattr(
        pipeline.geometry_prep,
        "measure_live_images",
        lambda *a, **k: pytest.fail("torch list build behind a native pipeline"),
    )
    with pytest.raises(R.BundleUnsupported) as ei:
        pipeline.OptimizedPipeline.measure_live_slots(fake, _inputs())
    assert (
        ei.value.code == pipeline.MEASURE_NOT_NATIVE == "measure_live_slots_not_native"
        and "4096 tiles" in str(ei.value)
    )


def test_measure_live_slots_reference_opt_in_takes_the_torch_build(monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    fake, why = _fake_pipe("more than 4096 tiles per pack (tile_csr)")
    seen = {}
    monkeypatch.setattr(pipeline.geometry_prep, "native_reason", lambda *a: why)
    monkeypatch.setattr(
        pipeline.geometry_prep,
        "measure_live_images",
        lambda *a, native: seen.setdefault("native", native) or 40,
    )
    with route_report.reference_allowed("OptimizedOptions.allow_reference_stages"):
        assert pipeline.OptimizedPipeline.measure_live_slots(fake, _inputs()) == 40
    assert seen == {"native": False}


def test_measure_live_slots_native_shape_is_unchanged(monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    fake, _ = _fake_pipe(None)
    seen = {}
    monkeypatch.setattr(pipeline.geometry_prep, "native_reason", lambda *a: None)
    monkeypatch.setattr(
        pipeline.geometry_prep,
        "measure_live_images",
        lambda *a, native: seen.setdefault("native", native) and 33,
    )
    assert pipeline.OptimizedPipeline.measure_live_slots(fake, _inputs()) == 33
    assert seen == {"native": True}
