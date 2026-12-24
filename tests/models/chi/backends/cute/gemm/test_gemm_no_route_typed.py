# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high_precision three_term forward's "no engine for this shape" is a typed plan refusal, not a bare ValueError mid-run."""

from __future__ import annotations

import types

import pytest

from nvalchemi_models.models.chi._backends.cute.gemm.kernels import _ThreeTermEntries
from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported


class NoRoute(
    NotImplementedError
):  # the bundle's own class (matched by name: a vendored bundle cannot be imported from here)
    pass


def _entries(exc: Exception) -> _ThreeTermEntries:
    def boom(*args, **kwargs):
        raise exc

    fwd = types.SimpleNamespace(
        name="fake",
        run_down=boom,
        run_gate_up=boom,
        run_o_dv=boom,
        run_qkv_norm=boom,
        mlp_ok=lambda *a, **k: True,
    )
    return _ThreeTermEntries(fwd, None)


def test_no_route_becomes_bundle_unsupported():
    e = _entries(NoRoute("no kernel for M=64 N=1536 K=6144"))
    with pytest.raises(BundleUnsupported) as info:
        e.run_down(None, None, None)
    assert info.value.code == "gemm_no_route"
    assert "M=64 N=1536 K=6144" in str(info.value)


def test_other_errors_pass_through():
    with pytest.raises(ValueError, match="contract"):
        _entries(ValueError("outside the contract")).run_down(None, None, None)
    with pytest.raises(NotImplementedError) as info:
        _entries(NotImplementedError("plain")).run_gate_up(None, None, None)
    assert not isinstance(info.value, BundleUnsupported)
