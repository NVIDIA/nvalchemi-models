# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Install adapters of the sm_90 and sm_80 high_precision reach backward (``list_attn_bwd_six_term_reach/kernel/{sm90,sm80}/entry.py``), against a stub of the kernel (CPU)."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

_KERNEL = KERNELS_ROOT


@pytest.fixture(params=["sm90", "sm80"])
def adapter(monkeypatch, request):
    calls = []

    def kernel_run(*a):
        calls.append(a)

    monkeypatch.setitem(
        sys.modules,
        {"sm90": "kernel", "sm80": "kernel"}[request.param],
        types.SimpleNamespace(run=kernel_run),
    )
    spec = importlib.util.spec_from_file_location(
        "_entry_under_test",
        _KERNEL / request.param / "list_attention_backward_high_precision" / "entry.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, calls


def _args(params, acc=None):
    """The production call: 25 inputs (params at 11), the 8 outputs, then the optional accumulators."""
    ins = [torch.zeros(1) for _ in range(25)]
    ins[11] = params
    outs = {
        n: torch.zeros(4, 3)
        for n in ("dq", "dk", "dv", "dgq", "dgk", "dparams", "d_nbr_disp", "dpos")
    }
    tail = [] if acc is None else list(acc)
    return ins, outs, tail


def _call(mod, params, alias_dpos, alias_nd=True, plain=False, want_geom=0):
    ins, outs, _ = _args(params)
    ins[16] = torch.tensor(
        want_geom
    )  # want_geom (0: no geometry pass, the only form that still copies an aliased dpos_acc)
    acc = {}
    if not plain:
        acc = {
            "d_nbr_disp_acc": outs["d_nbr_disp"] if alias_nd else outs["d_nbr_disp"].clone(),
            "dpos_acc": outs["dpos"] if alias_dpos else outs["dpos"].clone(),
        }
    outs["dpos"].fill_(2.0)
    mod.run(*ins, *outs.values(), **acc)
    return outs


def test_aliased_dpos_acc_is_copied(adapter):
    mod, calls = adapter
    outs = _call(mod, torch.zeros(2, 4), alias_dpos=True)
    a = calls[-1]
    dpos_acc, dpos = a[25 + 1], a[-1]  # ..., d_nbr_disp_acc, dpos_acc, 8 outputs (dpos last)
    assert dpos is outs["dpos"]
    assert dpos_acc.data_ptr() != dpos.data_ptr() and torch.equal(dpos_acc, dpos)
    assert a[25].data_ptr() == a[-2].data_ptr()  # d_nbr_disp may alias (the kernel handles it)


def test_aliased_dpos_acc_passes_through_with_the_geometry_pass(adapter):
    """``want_geom`` (every release call): the kernel is exact on the aliased accumulator, so no copy: the per-layer aten:copy_ of the high-precision student zops cells is gone."""
    mod, calls = adapter
    outs = _call(mod, torch.zeros(2, 4), alias_dpos=True, want_geom=1)
    a = calls[-1]
    assert a[26] is outs["dpos"] and a[-1] is outs["dpos"]


def test_separate_accumulators_are_passed_through(adapter):
    mod, calls = adapter
    outs = _call(mod, torch.zeros(2, 4), alias_dpos=False, alias_nd=False)
    a = calls[-1]
    assert a[26].data_ptr() != outs["dpos"].data_ptr() and a[-1] is outs["dpos"]


def test_plain_call_zeroes_outputs_and_copies_dpos_acc(adapter, monkeypatch):
    """The plain call clears both outputs with the shared CuTe launch (``nvalchemi_models.models.chi._kernels._flat_clear``, stood in here: CPU tensors), never with
    ``Tensor.zero_()``; then (want_geom = 0) it copies the aliased dpos_acc."""
    import nvalchemi_models.models.chi._kernels as ck

    cleared = []

    def fake_clear(a, b):
        cleared.append((a, b))
        a.fill_(0.0)
        b.fill_(0.0)

    monkeypatch.setattr(
        ck, "_flat_clear", types.SimpleNamespace(run=fake_clear), raising=False
    )  # not imported yet in a fresh process

    def no_zero(self):
        raise AssertionError("Tensor.zero_() in the high-precision adapter's plain call")

    monkeypatch.setattr(torch.Tensor, "zero_", no_zero)
    mod, calls = adapter
    outs = _call(mod, torch.zeros(2, 4), alias_dpos=True, plain=True)
    assert (
        len(cleared) == 1 and cleared[0][0] is outs["d_nbr_disp"] and cleared[0][1] is outs["dpos"]
    )
    a = calls[-1]
    assert float(outs["dpos"].abs().max()) == 0.0 and float(a[26].abs().max()) == 0.0
    assert a[26].data_ptr() != a[-1].data_ptr()


def test_untailed_params_get_the_taper_tail(adapter):
    mod, calls = adapter
    p = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    _call(mod, p, alias_dpos=True)
    got = calls[-1][11]
    assert (
        got.numel() == 16
        and torch.equal(got[:8], p.reshape(-1))
        and float(got[8]) == 0.5
        and float(got[9:].abs().max()) == 0.0
    )


def test_tailed_params_pass_through(adapter):
    mod, calls = adapter
    p = torch.zeros(16)
    _call(mod, p, alias_dpos=True)
    assert calls[-1][11] is p


def test_other_taper_width_raises(adapter, monkeypatch):
    mod, _ = adapter
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.75)
    with pytest.raises(RuntimeError, match="compile-time constant 0.5"):
        _call(mod, torch.zeros(2, 4), alias_dpos=True)
