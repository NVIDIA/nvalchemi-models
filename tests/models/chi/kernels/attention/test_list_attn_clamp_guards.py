# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host guards of the list-attention kernels' fixed-size lists."""

from __future__ import annotations

import importlib.util
import sys

import pytest
import torch

pytest.importorskip("cutlass")

from nvalchemi_models.models.chi._kernels import _operations as registry  # noqa: E402

SM100 = registry.BUNDLES / "sm100/list_attention_forward"
SIX_TERM = registry.BUNDLES / "sm100/list_attention_forward_high_precision"
BWD = registry.BUNDLES / "sm100/list_attention_backward"
_MODS: dict = {}


def _load(path, name, **attrs):
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        sys.path.insert(0, str(path.parent))
        try:
            spec.loader.exec_module(m)
        finally:
            sys.path.remove(str(path.parent))
            sys.modules.pop("win_dense_overlap", None)
        _MODS[name] = m
    return _MODS[name]


def _lrx():
    return _load(
        SM100 / "list_fwd_general.py",
        "_test_guard_list_fwd_general_cw8",
        _CANON_CW=8,
        _TINY_MODS={},
    )


def _params(c1: float) -> torch.Tensor:
    p = torch.zeros(2, 4, dtype=torch.float32)
    p[0, 0], p[1, 0] = 6.0, c1
    return p


def test_lrx_fallback_constants():
    m = _lrx()
    assert m.CMP
    assert m.ATTN_NOFB_NMAX == m.DKH * 32 == 131072
    assert (
        m.STCAP == 4080 < m.DKH
    )  # entry into the scan fallback (> DKH kept tiles) always overflows the list: refuse, never run it
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import CUTOFF_CAP_MAX

    assert (
        CUTOFF_CAP_MAX < m.DC_C1MAX
    )  # no ModelSpec / ChiSettings cap reaches the compact build's body_dense


def test_lrx_check_dense_fallback():
    m = _lrx()
    lim = m.ATTN_NOFB_NMAX
    m.check_dense_fallback(_params(30.0), 6_000_000)  # the shipped caps: never the scan fallback
    m.check_dense_fallback(
        _params(64.0), lim
    )  # the prep list cannot overflow at <= ATTN_NOFB_NMAX columns
    with pytest.raises(NotImplementedError, match="dense-key scan fallback"):
        m.check_dense_fallback(_params(64.0), lim + 1)
    p = _params(30.0)
    m.check_dense_fallback(p, lim + 1)
    p[1, 0] = 80.0  # in place: a new version, read again
    with pytest.raises(NotImplementedError, match="dense-key scan fallback"):
        m.check_dense_fallback(p, lim + 1)
    # a freed tensor's cutoff is never served to a new tensor at the same address
    for _ in range(8):
        q = _params(30.0)
        m.check_dense_fallback(q, lim + 1)
        ptr = q.data_ptr()
        del q
        r = _params(64.0)
        reused = r.data_ptr() == ptr
        with pytest.raises(NotImplementedError, match="dense-key scan fallback"):
            m.check_dense_fallback(r, lim + 1)
        del r
        if reused:
            break


def test_lrx_run_guard_order():
    src = (SM100 / "list_fwd_general.py").read_text()
    body = src.split("\ndef run(", 1)[1].split("\ndef ", 1)[0]
    assert "C > LIST_SLOTS_MAX" in body
    assert body.index("check_dense_fallback(params, N)") < body.index("_compile_all()")


def test_six_term_module_asserts_and_guards():
    m = _load(
        SIX_TERM / "kernel.py", "_test_guard_kernel"
    )  # executes the module asserts (warp-dense list vs DTC_MIN_N, gate vs UCCAP)
    assert -(-m.DTC_MIN_N // m.TN) <= m.STCAP
    assert all(c[0] * c[2] <= m.UCCAP for c in m.G4_CFGS)
    src = (SIX_TERM / "kernel.py").read_text()
    assert (
        "C > 8192" in src
        and "assert identity_limit <= UCCAP" in src
        and "assert hist_bins * TN >= N" in src
    )


def _bwd(cap: int):
    return _load(
        BWD / "win_list_overlap.py",
        f"_test_guard_rbwd_c{cap}",
        _VARHEAD_GEOMETRY=(24, 12),
        _SLOT_CAP=cap,
    )


def test_bwd_unique_list_slot_cap():
    ok, wide = _bwd(1024), _bwd(1056)
    n_uq = ok.UQ_MIN_NW * 32
    ok._check_sparse_route(n_uq, True)  # pair index <= 1023 fits the 10-bit field
    wide._check_sparse_route(n_uq - 32, True)  # the sparse-list route: not the packed route
    wide._check_sparse_route(n_uq, False)  # not list-only
    with pytest.raises(ValueError, match="10 bits"):
        wide._check_sparse_route(n_uq, True)


def test_model_spec_cap_bound():
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import ModelSpec

    kw = {
        "hidden": 256,
        "heads": 8,
        "head_dim": 32,
        "layers": 2,
        "mlp_dim": 512,
        "num_elements": 128,
        "group_heads": (4, 4),
    }
    ModelSpec(cutoff_caps=(6.0, 30.0), **kw)
    with pytest.raises(ValueError, match="envelope clamp range"):
        ModelSpec(cutoff_caps=(6.0, 64.0), **kw)
