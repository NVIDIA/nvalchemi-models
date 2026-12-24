# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high_precision large-M row of mlp_down_backward (``_backends.cute.gemm.mlp_down_backward_high_precision_large``) on CPU: the composed rows pre-pass + the plain GEMM (the bundle replaced by an fp64 matmul with the same ``run(a, w, trans, y)`` contract) against the fp64 reference, the window / availability predicate and the table order."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.gemm import (
    mlp_down_backward_high_precision_large as L,
)
from nvalchemi_models.models.chi._backends.cute.gemm import spec as I  # noqa: E741
from nvalchemi_models.models.chi._backends.cute.gemm.torch_rows import TorchRowPhases

P = gc.Precision
D, INTER, M = 256, 256, 48


def _fake_run(a, w, trans, y):
    assert a.dtype == torch.float32 and w.dtype == torch.bfloat16 and trans == 1
    assert a.stride(1) == 1 and y.stride(1) == 1
    y.copy_((a.double() @ w.double()).float())


def _inputs(spec, g):
    sid = torch.arange(M, dtype=torch.int32) // 5
    sid[::7] = -1
    a, side = {}, {"row_mask": (sid >= 0).to(torch.int32)}
    for name, sig in spec.io(M).items():
        if sig.role == "out" or name == "row_mask":
            continue
        t = torch.randn(sig.shape, generator=g)
        if name.startswith("g_"):
            t = 1.0 + 0.1 * t
        (a if sig.role == "a" else side)[name] = t
    return a, side


@pytest.fixture
def fake_row(monkeypatch):
    monkeypatch.setattr(L, "load_run", lambda: _fake_run)
    monkeypatch.setattr(L, "admits", lambda m, n, k: None)
    impl = L.LargeMEcImpl(
        "fake-large-m", P.THREE_TERM, True, frozenset({"mlp_down_backward"}), lambda: L.LargeMEcRunner(lambda: TorchRowPhases),
        fuses=frozenset({"P3"}), windows={"mlp_down_backward": (M, M)},
    )  # fmt: skip
    gc.register_gemm_impl(None, impl)
    yield impl
    gc.unregister_gemm_impl("mlp_down_backward", "fake-large-m")


def test_large_m_row_matches_the_reference(fake_row):
    g = torch.Generator().manual_seed(5)
    spec = I.mlp_down_backward(P.THREE_TERM, D, INTER)
    pk = gc.prepare((torch.randn(D, INTER, generator=g) * 0.1).bfloat16(), P.THREE_TERM)
    a, side = _inputs(spec, g)
    pl = gc.plan(
        spec, M, pk, "cpu", arch=(10, 3), native=True, prologue="fused", only="fake-large-m"
    )
    assert pl.name == "fake-large-m" and pl.prologue == "fused" and "P3" in pl.fused
    outs = {
        k: torch.full(s.shape, float("nan"))
        for k, s in spec.io(M).items()
        if s.role == "out" and k != "a_norm"
    }
    gc.run(pl, a, pk, side, outs, torch.zeros(pl.ws_total, dtype=torch.uint8))
    ref = gc.reference(spec, a, pk, side)
    live = side["row_mask"] != 0
    for k in outs:
        r = ref[k][live].double()
        err = (outs[k][live].double() - r).abs().max() / r.abs().max().clamp(min=1e-6)
        assert err < 2e-5, (k, float(err))


def test_admits_is_the_bundles_host_contract():
    assert L.admits(4096, 4096, 1024) is None
    assert (
        "K" in L.admits(4096, 4096, 1120)
        and "N" in L.admits(4096, 100, 1024)
        and "K" in L.admits(4096, 4096, 128)
    )
    assert "2^31" in L.admits(131072, 32768, 16384)


def test_window_availability_and_table_order():
    row = gc.impls_for("mlp_down_backward")[0]
    assert row.name == "kernel-large-m-high_precision"
    assert all(
        r.name != "kernel-large-m-high_precision"
        for n in (
            "attention_qkv",
            "attention_output",
            "mlp_gate_up",
            "mlp_down",
            "attention_qkv_backward",
            "attention_output_backward",
            "mlp_gate_up_backward",
        )
        for r in gc.impls_for(n)
    )
    lo, hi = row.windows["mlp_down_backward"]
    spec = I.mlp_down_backward(P.THREE_TERM, 1024, 4096)
    assert "window" in row.reason(spec, lo - 16, (10, 3), None, "cpu")
    assert "window" in row.reason(spec, hi + 16, (10, 3), None, "cpu")
    assert "no CUDA" in row.reason(
        spec, lo, (10, 3), None, "cpu"
    )  # in the window, on a CPU: the bundle cannot load
    assert gc.plan(spec, 4096, None, "cpu", arch=None).name != "kernel-large-m-high_precision"


def test_long_range_window_starts_at_512_rows_for_the_teacher_class():
    row = gc.impls_for("mlp_down_backward")[0]
    teacher, student = (
        I.mlp_down_backward(P.THREE_TERM, 2048, 8192),
        I.mlp_down_backward(P.THREE_TERM, 1024, 4096),
    )
    lo = row.windows["mlp_down_backward"][0]
    assert lo == 2048 and L.LONG_RANGE_D == 2048 and L.LONG_RANGE_LO == 512
    assert "window" in row.reason(
        teacher, 256, (10, 3), None, "cpu"
    )  # below LONG_RANGE_LO: the small-M kernel
    assert "no CUDA" in row.reason(
        teacher, 512, (10, 3), None, "cpu"
    )  # inside the wide window (the CPU stops it afterwards)
    assert "no CUDA" in row.reason(teacher, lo - 16, (10, 3), None, "cpu")
    assert "window" in row.reason(
        student, 512, (10, 3), None, "cpu"
    )  # narrower widths keep the 2048 start


def test_sm80_row_is_arch_disjoint_and_behind_the_blackwell_row():
    names = [r.name for r in gc.impls_for("mlp_down_backward")]
    assert names.index("kernel-large-m-high_precision") < names.index(
        "kernel-large-m-high_precision-sm80"
    )  # the Blackwell row stays first
    row = next(
        r
        for r in gc.impls_for("mlp_down_backward")
        if r.name == "kernel-large-m-high_precision-sm80"
    )
    assert (
        row.archs == ((8, 0),)
        and row.windows["mlp_down_backward"]
        == gc.impls_for("mlp_down_backward")[0].windows["mlp_down_backward"]
    )  # routing frozen: the Blackwell window
    spec = I.mlp_down_backward(P.THREE_TERM, 1024, 4096)
    assert "no CUDA" in row.reason(
        spec, 4096, (8, 0), None, "cpu"
    )  # in scope on Ampere: only the missing GPU stops it on CPU
    assert row.reason(spec, 4096, (10, 3), None, "cpu") is not None  # Blackwell is the other row's
    h = next(
        r
        for r in gc.impls_for("mlp_down_backward")
        if r.name == "kernel-large-m-high_precision-sm90"
    )
    assert (
        h.archs == ((9, 0),)
        and "no CUDA" in h.reason(spec, 4096, (9, 0), None, "cpu")
        and h.reason(spec, 4096, (8, 0), None, "cpu") is not None
    )
    assert row.reason(spec, 4096, (9, 0), None, "cpu") is not None
    assert all(
        r.name != "kernel-large-m-high_precision-sm80"
        for n in (
            "attention_qkv",
            "attention_output",
            "mlp_gate_up",
            "mlp_down",
            "attention_qkv_backward",
            "attention_output_backward",
            "mlp_gate_up_backward",
        )
        for r in gc.impls_for(n)
    )
