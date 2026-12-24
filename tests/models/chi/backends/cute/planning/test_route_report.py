# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The graph-parallel step's route / fallback report (``route_report.py``): a fallback is counted and logged once, raises when strict (``FORCE_STRICT``); a by-design route is explicit and never raises; a refusal is recorded and never counts as a fallback; a plan whose stages sit on the torch reference (what a rectangular-list embedding call that misses the fused rows builds) is reported."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_column_gradient as LG
from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.planning import route_report as RR


@pytest.fixture(autouse=True)
def _reporting_mode(monkeypatch):
    """The lenient (warn-and-count) mode these tests describe is training's exemption (no eager fallback: on a GPU host the default is
    strict); the strict cases patch FORCE_STRICT, which wins over it."""
    monkeypatch.setattr(RR, "_TORCH_FALLBACK_ALLOWED", True)


def _plan(stages, impl=None, notes=(), fused_embedding_miss=None):
    return SimpleNamespace(
        stages=tuple(
            SimpleNamespace(impl=i, reason=r, internal=SimpleNamespace(name=n))
            for n, i, r in stages
        ),
        options={
            "impl": impl or {},
            **({"fused_embedding_miss": fused_embedding_miss} if fused_embedding_miss else {}),
        },
        notes=tuple(notes),
    )


def test_unexpected_fallback_is_counted_logged_once_and_raises_under_strict(monkeypatch, caplog):
    rep = RR.RouteReport("t")
    with caplog.at_level(logging.WARNING, logger=RR.log.name):
        rep.note_fallback("embedding.moments_fwd", "no native row for this arch")
        rep.note_fallback("embedding.moments_fwd", "no native row for this arch")
    assert rep.fallback_reasons == {"embedding.moments_fwd: no native row for this arch": 2}
    assert sum("kernel fallback" in r.getMessage() for r in caplog.records) == 1  # once per reason
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback, match="no torch fallback"):
        rep.note_fallback("head", "torch reference route")
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", False
    )
    rep.note_fallback("head", "torch reference route")  # "0" = off, like the release runtime


def test_by_design_routes_are_explicit_and_never_raise(monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    rep = RR.RouteReport("t")
    rep.note_by_design("embedding.fused_embedding_off.wide_shortcut")
    assert (
        rep.by_design == {"embedding.fused_embedding_off.wide_shortcut": 1}
        and not rep.fallback_reasons
    )
    with pytest.raises(KeyError, match="BY_DESIGN"):
        rep.note_by_design("not.in.the.table")  # a route nobody declared cannot hide as by design
    s = rep.summary()
    assert (
        s["by_design"]["embedding.fused_embedding_off.wide_shortcut"]["why"]
        and s["fallbacks"] == {}
    )


def test_refusal_is_recorded_not_counted_as_a_fallback(monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )

    class ArchRefused(RR.Refusal, NotImplementedError):
        code = "arch_unsupported"

    rep = RR.RouteReport("t")
    n0 = len(RR.REFUSALS)
    exc = ArchRefused("this step needs sm_100+", entry="Step.__init__", arch="sm_90", gpu="H100")
    with rep.active():
        RR.record_refusal(exc)  # right before the raise; never raises itself
    assert isinstance(exc, NotImplementedError) and not rep.fallback_reasons
    rec = rep.summary()["refusals"][0]
    assert rec["code"] == "arch_unsupported" and rec["entry"] == "Step.__init__"
    assert rec["arch"] == "sm_90" and rec["gpu"] == "H100" and "sm_100" in rec["message"]
    assert (
        len(RR.REFUSALS) == n0 + 1
    )  # also in the process-wide list (a refusal can precede any step)


def test_plan_stage_on_the_torch_reference_is_reported(monkeypatch):
    rep = RR.RouteReport("t")
    plan = _plan(
        [("GEOM_PREP", "native", None), ("MOMENTS_FWD", "reference", "rect list: no native row")],
        impl={"geom_prep": "native"},
    )
    rep.note_plan("embedding", plan)
    assert rep.fallback_reasons == {"embedding.moments_fwd: rect list: no native row": 1}
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback):
        RR.RouteReport("t").note_plan("embedding", plan)


def test_fused_fused_embedding_asked_for_but_not_chosen_is_reported_unless_forced_off(monkeypatch):
    plan = _plan(
        [("GEOM_PREP", "native", None)],
        impl={"geom_prep": "native", "moments": "native", "readout": "native"},
        notes=["fused_embedding: fused_embedding_fused: rect list"],
    )
    rep = RR.RouteReport("t")
    rep.note_plan("embedding", plan, fused_embedding_requested=True)
    assert list(rep.fallback_reasons) == [
        "embedding.fused_embedding: fused_embedding: fused_embedding_fused: rect list"
    ]
    gated = _plan(
        [("GEOM_PREP", "native", None)],
        impl={"geom_prep": "native", "moments": "native", "readout": "native"},
        notes=["fused_embedding: reworded text that matches nothing"],
        fused_embedding_miss="out_of_gated_range",
    )
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    rep_g = RR.RouteReport("t")
    rep_g.note_plan(
        "embedding", gated, fused_embedding_requested=True
    )  # out of the gated range, stages native: by design, strict stays quiet
    assert not rep_g.fallback_reasons and rep_g.by_design == {
        "embedding.fused_embedding.out_of_gated_range": 1
    }
    rep2 = RR.RouteReport("t")
    rep2.note_plan(
        "embedding", plan, fused_embedding_requested=False
    )  # forced off for a by-design reason: nothing to report
    assert not rep2.fallback_reasons
    fused = _plan(
        [("GEOM_PREP", "native", None)],
        impl={"geom_prep": "native", "fused_embedding": "fused_embedding_fused"},
    )
    rep3 = RR.RouteReport("t")
    rep3.note_plan("embedding", fused, fused_embedding_requested=True)
    assert not rep3.fallback_reasons


def test_real_embedding_plan_without_an_arch_reports_its_reference_stages(monkeypatch):
    """An embedding plan built for no GPU arch routes every stage to the torch reference (what a call that misses the kernels gets): reported."""
    from tests.models.chi.backends.cute.planning.test_embedding import HIGH_PRECISION, SPEC

    plan = E.embedding_fwd_plan(
        SPEC,
        HIGH_PRECISION,
        None,
        rows=16,
        packs=1,
        samples=1,
        slots=128,
        readout_hidden=8,
        rbf_count=8,
    )
    rep = RR.RouteReport("t")
    rep.note_plan("embedding", plan, fused_embedding_requested=True)
    assert rep.fallback_reasons, "a plan with reference stages must show up in the report"
    assert all(k.startswith("embedding.") for k in rep.fallback_reasons)
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback):
        RR.RouteReport("t").note_plan("embedding", plan, fused_embedding_requested=True)


class _StubBackend:
    def supports(self, *a):
        return False


def test_scatter_torch_pair_on_a_cuda_input_that_misses_the_kernel_is_a_reported_fallback(
    monkeypatch,
):
    """The silent int32 / unsupported-input fallback of col_scatter_add: with a report active it is counted, strict raises; without a report nothing changes."""
    monkeypatch.setattr(LG, "_on_cuda", lambda t: True)  # the CPU host stands in for a CUDA tensor
    monkeypatch.setattr(LG, "_mode", lambda: "auto")
    monkeypatch.setattr(LG, "load_scatter_backend", lambda required=False: _StubBackend())
    dst, src = torch.zeros(8, 771), torch.ones(4, 768)
    idx, live = torch.tensor([0, 1, 2, 3]), torch.ones(4, dtype=torch.bool)
    LG.col_scatter_add(
        dst.clone(), src.clone(), idx, live
    )  # no active report: behaviour unchanged, nothing raised
    rep = RR.RouteReport("t")
    with rep.active():
        LG.col_scatter_add(dst.clone(), src.clone(), idx, live)
    assert any(k.startswith("list_col_gather.col_scatter_add") for k in rep.fallback_reasons)
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with RR.RouteReport("t").active(), pytest.raises(RR.KernelFallback):
        LG.col_scatter_add(dst.clone(), src.clone(), idx, live)
    monkeypatch.setattr(
        LG, "_mode", lambda: "torch"
    )  # kernel_impl=reference: by design, strict stays quiet
    rep2 = RR.RouteReport("t")
    with rep2.active():
        LG.col_scatter_add(dst.clone(), src.clone(), idx, live)
    assert (
        not rep2.fallback_reasons
        and "list_col_gather.col_scatter_add.kernel_impl_reference" in rep2.by_design
    )


def test_fused_embedding_miss_unknown_or_missing_code_is_unexpected_and_raises_under_strict(
    monkeypatch,
):
    """Classification is on the structured code, not the note text: an unknown code (or none) is UNEXPECTED, even if the text says 'compiled for'."""
    impl = {"geom_prep": "native"}
    strict = "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT"
    for code in ("unavailable", "something_new", None):
        monkeypatch.setattr(strict, False)  # each code: the report first, then the strict raise
        plan = _plan(
            [("GEOM_PREP", "native", None)],
            impl=impl,
            notes=["fused_embedding: fused_embedding_fused: compiled for G=2"],
            fused_embedding_miss=code,
        )
        rep = RR.RouteReport("t")
        rep.note_plan("embedding", plan, fused_embedding_requested=True)
        assert (
            list(rep.fallback_reasons)
            == [
                "embedding.fused_embedding: fused_embedding: fused_embedding_fused: compiled for G=2"
            ]
            and not rep.by_design
        )
        monkeypatch.setattr(strict, True)
        with pytest.raises(RR.KernelFallback):
            RR.RouteReport("t").note_plan("embedding", plan, fused_embedding_requested=True)


def test_real_fused_embedding_shape_gate_miss_carries_the_structured_code(monkeypatch):
    """The plan builder sets options['fused_embedding_miss'] from the fused_embedding shape gate (type, not text): a head dim outside the compiled one is out_of_gated_range."""
    from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING
    from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
        FusedEmbeddingMiss,
        _pick_fused_embedding,
    )

    class Row:
        name = "fused_embedding_fused"

        def available(self, f):
            return FUSED_EMBEDDING.OutOfGatedRange(
                "compiled for G=2, NB=128, HD=512 (got 2, 128, 128)"
            )

    row, why = _pick_fused_embedding([Row()], {})
    assert row is None and isinstance(why, FusedEmbeddingMiss) and why.code == "out_of_gated_range"

    class Row2(Row):
        def available(self, f):
            return "no native kernels for cpu"

    _, why2 = _pick_fused_embedding([Row2()], {})
    assert why2.code == "unavailable"
