# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``kernel_precision`` / ``list_capacity`` travel with every kernel call, so a model on one precision line does not depend on which model was built last (the teacher / student of a distillation run, a six_term teacher of a bf16 student): the kernel wrapper, the moments forward route, the graph-parallel key side and the torch reference take them per call; the process switches are only the default of a call that names none."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._layers.attention import state as las
from tests.models.chi.kernels.attention.test_list_attn_six_term import _Recorder, _wrapper_call

_REACH = lfa.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    monkeypatch.setattr(lfa, "_REFERENCE", False)
    return rec


@pytest.mark.parametrize(
    ("process", "call", "want"),
    [
        ("bf16", "six_term", _REACH),
        ("six_term", "bf16", "list_attention_forward"),
        ("bf16", None, "list_attention_forward"),
    ],
)
def test_the_call_picks_its_own_precision_line(recorder, monkeypatch, process, call, want):
    monkeypatch.setattr(lfa, "_PRECISION", process)
    with torch.no_grad():
        _wrapper_call_with(call=call)
    assert [c[0] for c in recorder.calls] == [want]
    assert lfa.kernel_precision() == process  # the process switch is untouched


def _wrapper_call_with(*, call=None, cap=None):
    """``test_list_attn_six_term._wrapper_call`` with the per-call knobs: it forwards no keyword, so wrap the provider function."""
    orig = lfa.fused_list_attention

    def with_knobs(*a, **kw):
        return orig(*a, kernel_precision=call, list_capacity=cap, **kw)

    lfa.fused_list_attention, saved = with_knobs, orig
    try:
        return _wrapper_call(96, grad=False)
    finally:
        lfa.fused_list_attention = saved


def test_a_narrow_call_capacity_is_the_overflow_check_of_that_call(recorder):
    with pytest.raises(lfa.ListCapacityOverflow, match="C = 512"), torch.no_grad():
        # the list is 600 slots wide: wider than this call's C, though the process C is 1024
        orig = lfa.fused_list_attention
        lfa.fused_list_attention = lambda *a, **kw: orig(*a, list_capacity=512, **kw)
        try:
            _wrapper_call(600, grad=False)
        finally:
            lfa.fused_list_attention = orig
    assert lfa.list_capacity() == 1024


def test_a_bad_per_call_value_is_refused():
    with pytest.raises(ValueError, match="kernel_precision"):
        lfa.check_kernel_precision("fp8")
    with pytest.raises(ValueError):
        _wrapper_call_with(cap=300)


def test_keyside_dtype_follows_the_call_precision(monkeypatch):
    monkeypatch.setattr(las, "_KEYSIDE_DTYPE", None)
    assert las.keyside_dtype("bf16") == torch.bfloat16
    assert las.keyside_dtype("six_term") == torch.float32


def test_reference_dtype_follows_the_call_precision():
    assert las.ref_dtype(torch.float32, "bf16") == torch.float32
    assert las.ref_dtype(torch.float32, "six_term") == torch.float64
    assert las.ref_dtype(torch.float64, "bf16") == torch.float64


def test_the_core_reference_entry_takes_the_per_call_knobs():
    """The torch reference (no kernel package) takes the calling model's line and capacity as required arguments: no process default."""
    import inspect

    from nvalchemi_models.models.chi._layers.attention import list_attention as ref

    params = inspect.signature(ref.fused_list_attention_reference).parameters
    for name in ("kernel_precision", "list_capacity"):
        assert params[name].default is inspect.Parameter.empty, name
    assert not hasattr(las, "kernel_precision") and not hasattr(las, "list_capacity")


def test_set_model_kernel_precision_moves_every_bound_module():
    """A built model binds its line per call: the helper re-points the config and every module that bound it."""
    import torch.nn as nn

    from nvalchemi_models.models.chi._layers.attention.state import set_model_kernel_precision

    class _Leaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.kernel_precision = "bf16"

    class _Cfg:
        kernel_precision = "bf16"

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.a = _Leaf()
            self.b = nn.Sequential(_Leaf())

    m = _M()
    set_model_kernel_precision(m, "six_term")
    assert (
        m.config.kernel_precision == m.a.kernel_precision == m.b[0].kernel_precision == "six_term"
    )
    with pytest.raises(ValueError):
        set_model_kernel_precision(m, "fp8")
