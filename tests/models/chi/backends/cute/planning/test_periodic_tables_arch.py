# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense geometry glue (``_kernels/<arch>/periodic_dense_geometry/kernel/common/periodic_tables_glue.py``, the TILES route's prep / finish) is declared
and resolves on every served arch: sm100 / sm90 / sm80 (``registry.FLAT_BUNDLE_CAPS``). The loader keys on ``table_arch`` (H100 -> the
sm80 declaration). CPU: the device capability is patched."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.periodic_dense import geometry as PT
from nvalchemi_models.models.chi._kernels._layout import resolve_bundle_file
from nvalchemi_models.models.chi._kernels._operations import bundle_arch_refusal

CAPS = [(10, 3), (10, 0), (9, 0), (8, 0)]


@pytest.mark.parametrize("cap", CAPS)
def test_the_glue_resolves_on_every_served_arch(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    ta = PT.table_arch(torch.device("cuda", 0), True)
    assert ta == (8 if cap[0] == 9 else cap[0])
    assert (
        PT.table_arch(torch.device("cuda", 0), False) == ta
    )  # one layout for both precision classes
    seen = {}
    monkeypatch.setattr(
        PT, "_load", lambda which, path, label, arch=None, extra=(): seen.setdefault(which, arch)
    )
    PT.load_glue_backend()  # the default: the device's table arch
    assert seen == {"glue": ta}
    for c in {cap, (ta, 0)}:
        assert bundle_arch_refusal(PT.GLUE_FILE, cap=c) is None, c
        real = resolve_bundle_file(PT.GLUE_FILE, c)
        assert real.is_file() and real.parent.parent.name == "common", real


@pytest.mark.parametrize("strict", [False, True])
def test_a_missing_glue_kernel_is_a_typed_refusal(monkeypatch, strict):
    """A kernel-mode CUDA call whose glue bundle did not load is the TYPED refusal ``BundleUnsupported(code="periodic_dense_kernel_unavailable")``
    naming the seam and the load error, in every mode, inside a step report or not (no torch stand-in)."""
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
    from nvalchemi_models.models.chi._backends.cute.planning.route_report import RouteReport

    monkeypatch.setitem(PT._MOD, "glue_error", "BundleArchUnsupported: no kernel for sm_90")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if strict:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
        )
    else:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", False
        )
    for where in ("periodic_dense.glue_layout", "periodic_dense.CapturedTableStep.native_prep"):
        with pytest.raises(BundleUnsupported) as ei:
            PT.note_missing_kernel("glue", where)
        assert (
            ei.value.code
            == PT.PERIODIC_DENSE_KERNEL_UNAVAILABLE
            == "periodic_dense_kernel_unavailable"
        )
        assert (
            where in str(ei.value)
            and "sm_90" in str(ei.value)
            and "no torch stand-in" in str(ei.value)
        )
    rep = RouteReport("probe")
    with rep.active(), pytest.raises(BundleUnsupported):
        PT.note_missing_kernel("glue", "periodic_dense.glue_layout")
    assert not rep.fallback_reasons
