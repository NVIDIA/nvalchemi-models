# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gemm_core bundle loaders cache per device ARCH: ``import_bundle`` resolves ``kernel/<arch>/`` from the current device, so a process driving devices of different archs (sm90 + sm80) must load each arch's bundle once, never reuse the first device's (CPU, stubbed loads)."""

from __future__ import annotations

import types

import pytest

from nvalchemi_models.models.chi._backends.cute.gemm import kernels as K
from nvalchemi_models.models.chi._backends.cute.gemm import kernels as rows_shared


@pytest.fixture
def fake(monkeypatch):
    arch = {"name": "sm90"}
    loads = []

    def import_bundle(path, **_kw):
        loads.append((str(path), arch["name"]))
        return types.SimpleNamespace(path=str(path), arch=arch["name"])

    monkeypatch.setattr(K, "_CACHE", {})
    monkeypatch.setattr(K, "import_bundle", import_bundle)
    monkeypatch.setattr(K, "arch_dir_name", lambda cap=None: arch["name"])
    monkeypatch.setattr(K.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        rows_shared,
        "SharedRows",
        lambda high_precision_fwd, high_precision_bwd, fwd, bwd: types.SimpleNamespace(
            fwd=high_precision_fwd, bwd=high_precision_bwd
        ),
    )
    return arch, loads


@pytest.mark.parametrize(
    "loader", ["load_fwd", "load_bwd", "load_high_precision", "load_rows_kernel"]
)
def test_loader_cache_is_keyed_by_arch(fake, loader):
    arch, loads = fake
    load = getattr(K, loader)
    a = load()
    assert load() is a  # cached within one arch
    n = len(loads)
    arch["name"] = "sm80"
    b = load()
    assert b is not a and len(loads) > n  # the second arch loads its own bundle
    if loader == "load_rows_kernel":
        assert (a.fwd.arch, b.fwd.arch) == ("sm90", "sm80")
    else:
        got = (a.fwd.arch, b.fwd.arch) if loader == "load_high_precision" else (a.arch, b.arch)
        assert got == ("sm90", "sm80")
    arch["name"] = "sm90"
    assert load() is a  # back on the first arch: its cached bundle
