# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route selection of the A100 / H100 default-class tiles forward at the real dense head count (``tiles.fwd_call_heads``; the
``forward_call_heads`` bundle). CPU only (the device capability is stubbed):

* the arch gate: sm80 and sm90; sm100 / CPU keep their forward;
* the seam: ``PeriodicTileAttn`` takes the route in the default class on those archs only, and its tile buffers then hold no 12-head forward
  operands / outputs (``qkv_all`` / ``od`` / ``ld``), at every shipped dense head count; on a stubbed sm90 device the forward calls the
  call-heads entry (never the 12-head ``fwd``) with the consumer's dense-head views, one state per (N, CAPT, CAPE, HD);
* ``tiles_available`` names the call-heads bundle on sm80 / sm90 in the default class when it does not load (a refusal, never the 12-head
  forward);
* every precondition (head count, rows, dtypes, strides, the state's shape incl. CAPE, lb contiguity) raises ``ValueError`` before any bundle
  load or launch, and a valid call hands the run its params operand (the state's zero tensor)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd
from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

DH = 128


@pytest.mark.parametrize(
    ("cap", "want"),
    [((8, 0), True), ((8, 6), True), ((9, 0), True), ((10, 0), False), ((10, 3), False)],
)
def test_arch_gate(monkeypatch, cap, want):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: cap)
    assert pt.fwd_call_heads_arch("cuda:0") is want
    assert pt.fwd_call_heads_arch(torch.device("cpu")) is False


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("arch", [True, False])
@pytest.mark.parametrize("hd0", [4, 8, 12])
def test_seam_route_and_buffers(monkeypatch, default, arch, hd0):
    monkeypatch.setattr(pt, "fwd_call_heads_arch", lambda d: arch)
    monkeypatch.setattr(pt, "bwd_bf16_takes_views", lambda: False)
    step = SimpleNamespace(_tile_buf={})
    base = SimpleNamespace(
        native=True, is_high_precision=not default, acc_in_kernel=False, name="stub"
    )
    attn = pd.PeriodicTileAttn(base, step)
    dev = torch.device("cpu")
    assert attn._fwd_at_call_heads(dev) is (default and arch)
    p_, n, hl = 1, 128, hd0
    q = torch.zeros(p_, hl + hd0, n, DH, dtype=torch.bfloat16 if default else torch.float32)
    bf = attn._bufs(SimpleNamespace(q=q), hl)
    routed = default and arch
    assert (bf.qkv_all is None) is (routed or (not default and hd0 == 12)), bf
    assert (bf.od is None) is routed and (bf.ld is None) is routed


def test_tiles_available_names_the_call_heads_bundle(monkeypatch):
    cap = {"c": (8, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: cap["c"])
    monkeypatch.setattr(
        pt, "load", lambda which: None if which == "forward_call_heads" else object()
    )
    monkeypatch.setattr(pt, "backend_error", lambda which: "stub: not loaded")
    for kind in ("gradient", "direct"):
        why = pd.tiles_available(1024, 4, "cuda:0", kind, "default")
        assert why is not None and "forward_call_heads" in why, why
        assert pd.tiles_available(1024, 4, "cuda:0", kind, "high_precision") is None
    cap["c"] = (9, 0)  # sm90 default class: the call-heads bundle is required too
    for kind in ("gradient", "direct"):
        why = pd.tiles_available(1024, 4, "cuda:0", kind, "default")
        assert why is not None and "forward_call_heads" in why, why
        assert pd.tiles_available(1024, 4, "cuda:0", kind, "high_precision") is None
    cap["c"] = (10, 3)
    assert pd.tiles_available(1024, 4, "cuda:0", "gradient", "default") is None


def _call(
    hd=4,
    n=256,
    *,
    qdt=torch.bfloat16,
    state=None,
    kv_split=False,
    o_split=False,
    lse_rows=True,
    lb_split=False,
):
    tab = pt.alloc_tables(n, 16, 64, "cpu")
    if lb_split:  # a non-contiguous lb (the sm90 kernel's TMA source must be contiguous)
        tab.lb = torch.zeros(1, 16, 128, 64)[..., :32]

    def qkv():
        return torch.zeros(1, 1, hd, n, DH, dtype=qdt)

    q, k = qkv(), qkv()
    # aligned rows, k / v strides differ
    v = torch.zeros(1, 1, hd, n, DH + 8, dtype=qdt)[..., :DH] if kv_split else qkv()
    o32 = torch.zeros(1, 1, n, hd, DH)
    o = (
        torch.zeros(1, 1, hd, n, DH, dtype=torch.bfloat16).transpose(2, 3)
        if o_split
        else torch.zeros(1, 1, n, hd, DH, dtype=torch.bfloat16)
    )
    lse = torch.zeros(1, 1, hd, n) if lse_rows else torch.zeros(1, 1, n, hd).transpose(2, 3)
    amask = torch.ones(1, n, dtype=torch.int32)
    sid = torch.zeros(1, n, dtype=torch.int32)
    st = (
        {
            "shape": (n, tab.cap_t, tab.cap_e, hd),
            "inner": None,
            "params": torch.zeros(1, 2, 4),
        }
        if state is None
        else state
    )
    pt.fwd_call_heads(q, k, v, tab, DH**-0.5, st, o32, o, lse, amask, sid)


def test_preconditions_raise_before_any_load(monkeypatch):
    loads = []
    # returns None: a call that passes every check raises RuntimeError
    monkeypatch.setattr(pt, "load", lambda which: loads.append(which))
    bad = [
        {"hd": 13},
        {"hd": 0},
        {"n": 200},
        {"n": 32768 + 128},
        {"qdt": torch.float32},
        {"state": {"shape": (512, 16, 64, 4), "inner": None}},
        {"state": {"shape": (256, 16, 64 + 1, 4), "inner": None}},  # another CAPE
        {"state": {"shape": (256, 16, 4), "inner": None}},  # a state without CAPE
        {"lb_split": True},
        {"kv_split": True},
        {"o_split": True},
        {"lse_rows": False},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            _call(**kw)
    assert loads == [], loads
    with pytest.raises(RuntimeError, match="unavailable"):
        _call()  # a valid call reaches the bundle load
    assert loads == ["forward_call_heads"]
    with pytest.raises(ValueError, match="dense heads"):
        pt.fwd_call_heads_setup(1024, 16, 64, "cpu", hd=13)
    with pytest.raises(ValueError, match="rows"):
        pt.fwd_call_heads_setup(1000, 16, 64, "cpu", hd=4)
    assert loads == ["forward_call_heads"]


@pytest.mark.parametrize("hd0", [4, 8, 12])
def test_seam_calls_the_call_heads_entry_with_the_consumer_views(monkeypatch, hd0):
    """The default-class dense forward on a stubbed sm80 / sm90 device: one call-heads setup per (N, CAPT, CAPE, HD) shared by the calls, the
    entry handed the consumer's dense-head slices (views of its buffers, no copies), never the 12-head ``fwd``."""
    n, hl, env = 256, hd0, (30.0, 6.61, 6.17, -23.0)
    tab = pt.alloc_tables(n, 16, 64, "cpu")
    setups, calls = [], []
    monkeypatch.setattr(pt, "fwd_call_heads_arch", lambda d: True)
    monkeypatch.setattr(
        pt,
        "fwd_call_heads_setup",
        lambda *a, **kw: setups.append((a, kw)) or {"shape": (a[0], a[1], a[2], kw["hd"])},
    )
    monkeypatch.setattr(pt, "fwd_call_heads", lambda *a: calls.append(a))
    monkeypatch.setattr(pt, "fwd", lambda *a, **kw: pytest.fail("the 12-head forward ran"))
    tl = SimpleNamespace(
        amask=torch.ones(1, n, dtype=torch.int32), sid=torch.zeros(1, n, dtype=torch.int32)
    )
    step = SimpleNamespace(
        _tile_buf={},
        _tile_fwd={},
        _layer_of=lambda p: 0,
        envelopes=[env],
        _tiles={env: tab},
        _tl=tl,
    )
    attn = pd.PeriodicTileAttn(
        SimpleNamespace(native=True, is_high_precision=False, acc_in_kernel=False, name="stub"),
        step,
    )
    h = hl + hd0
    qkv = torch.zeros(3, 1, h, n, DH, dtype=torch.bfloat16)
    a = SimpleNamespace(q=qkv[0], k=qkv[1], v=qkv[2], params=None, scale=DH**-0.5)
    o32 = torch.zeros(1, n, h, DH)
    o = torch.zeros(1, n, h, DH, dtype=torch.bfloat16)
    lse = torch.zeros(1, h, n)
    for _ in range(2):
        attn._fwd_call_heads(a, hl, o, o32, lse)
    assert (
        len(setups) == 1
        and setups[0][0][:3] == (n, tab.cap_t, tab.cap_e)
        and setups[0][1]["hd"] == hd0
    ), setups
    assert len(calls) == 2
    q5, k5, v5, tab_, scale, st, o32_5, o_5, l5, am, sd = calls[0]
    assert tab_ is tab and scale == DH**-0.5 and st is step._tile_fwd[next(iter(step._tile_fwd))]
    for got, full in ((q5, a.q), (k5, a.k), (v5, a.v)):
        assert tuple(got.shape) == (1, 1, hd0, n, DH) and got.data_ptr() == full[:, hl:].data_ptr()
    assert (
        tuple(o32_5.shape) == (1, 1, n, hd0, DH) and o32_5.data_ptr() == o32[:, :, hl:].data_ptr()
    )
    assert o_5.data_ptr() == o[:, :, hl:].data_ptr() and l5.data_ptr() == lse[:, hl:].data_ptr()
    assert am is tl.amask and sd is tl.sid
