# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stage on its torch reference is never silent: one warning per reason per process in AUTO, ``KernelFallback`` when strict (``route_report.FORCE_STRICT``); the release runtime reports every reference stage of the plans it serves."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from nvalchemi_models.models.chi._backends.cute.planning import route_report as RR
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import Internal


@pytest.fixture(autouse=True)
def _fresh_reporting(monkeypatch):
    monkeypatch.setattr(RR, "TORCH_ROUTES", {})
    monkeypatch.setattr(RR, "_TORCH_SAID", set())
    # the lenient (warn-and-count) mode these tests describe is training's exemption (no eager fallback: on a GPU host the default is strict);
    # the strict cases patch FORCE_STRICT, which wins over it
    monkeypatch.setattr(RR, "_TORCH_FALLBACK_ALLOWED", True)


def _plan(*impls_reasons):
    stages = tuple(
        SimpleNamespace(internal=Internal.ATTN_FWD, impl=i, reason=r) for i, r in impls_reasons
    )
    return SimpleNamespace(stages=stages)


def test_auto_warns_once_per_reason_naming_stage_reason_and_torch(caplog):
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            RR.report_torch_route("layer_fwd.attn_fwd", "attn_fwd bundle does not load (OSError)")
        RR.report_torch_route("layer_fwd.attn_fwd", "another reason")
    msgs = [r.getMessage() for r in caplog.records if "TORCH reference path" in r.getMessage()]
    assert len(msgs) == 2  # once per (stage, reason)
    assert (
        "layer_fwd.attn_fwd" in msgs[0]
        and "does not load" in msgs[0]
        and "comes from torch" in msgs[0]
    )
    assert RR.TORCH_ROUTES == {
        "layer_fwd.attn_fwd: attn_fwd bundle does not load (OSError)": 3,
        "layer_fwd.attn_fwd: another reason": 1,
    }


def test_strict_refuses_every_torch_route(monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback, match="no torch fallback"):
        RR.report_torch_route("gemm_core.gemm", "torch reference rows")


def test_note_fallback_outside_a_step_is_not_a_noop(caplog, monkeypatch):
    assert RR.active_report() is None
    with caplog.at_level(logging.WARNING):
        RR.note_fallback("list_col_gather.segsum", "kernel did not take the input")
    assert any("TORCH reference path" in r.getMessage() for r in caplog.records)
    assert RR.TORCH_ROUTES  # counted process-wide even without a RouteReport
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback):
        RR.note_fallback("list_col_gather.segsum", "kernel did not take the input")


def test_by_design_changes_the_wording_not_whether_it_is_reported(caplog, monkeypatch):
    key = "embedding.fused_embedding_off.wide_shortcut"
    with caplog.at_level(logging.WARNING):
        RR.report_torch_route("embedding.x", "wide group", by_design=key)
    assert "by design" in caplog.records[-1].getMessage()
    rep = RR.RouteReport("t")
    with rep.active():
        RR.report_torch_route("embedding.x", "wide group 2", by_design=key)
    assert rep.by_design == {key: 1}
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback):
        RR.report_torch_route("embedding.x", "wide group 3", by_design=key)


def test_in_a_step_the_reason_lands_in_the_report():
    rep = RR.RouteReport("t")
    with rep.active():
        RR.report_torch_route("head.postlayer_mid", "head rows outside the table")
    assert rep.fallback_reasons == {"head.postlayer_mid: head rows outside the table": 1}


def test_plan_stages_reports_only_reference_stages(monkeypatch):
    plan = _plan(
        ("native", None),
        ("native-partial", "per-op rows"),
        ("reference", "attention bundle does not load"),
    )
    RR.note_plan_stages("layer_fwd", plan)
    assert list(RR.TORCH_ROUTES) == ["layer_fwd.attn_fwd: attention bundle does not load"]
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    with pytest.raises(RR.KernelFallback, match="does not load"):
        RR.note_plan_stages("layer_fwd", plan)
    RR.note_plan_stages("layer_fwd", _plan(("native", None)))  # a native plan never raises


def test_runtime_reports_the_reference_stages_of_its_plan(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime

    rep = RR.RouteReport("rt")
    plan = SimpleNamespace(stage_plans={"layer_fwd": _plan(("reference", "gemm rows do not load"))})
    stand_in = SimpleNamespace(route_report=rep)
    R = SimpleNamespace(
        __name__=RR.__name__.rsplit(".", 1)[0]
    )  # the kernel package object (``<pkg>.route_report``)
    OptimizedRuntime._report_reference_stages(stand_in, plan, R)
    assert list(rep.fallback_reasons) == ["layer_fwd.attn_fwd: gemm rows do not load"]
    # the runtime reports them only under the explicit allow_reference_stages opt-in (a reference_allowed context): an explicit reference run
    # is never refused, FORCE_STRICT included; it is still counted
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    OptimizedRuntime._report_reference_stages(stand_in, plan, R)
    assert rep.fallback_reasons["layer_fwd.attn_fwd: gemm rows do not load"] == 2


def test_by_design_route_outside_a_step_is_logged_once_and_never_raises(caplog, monkeypatch):
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
    )
    monkeypatch.setattr(RR, "_BY_DESIGN_SAID", set())
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            RR.note_by_design(
                "list_col_gather.segsum.fp64"
            )  # an fp64 anchor / reference run: not refused under STRICT
    assert sum("torch route by design" in r.getMessage() for r in caplog.records) == 1
    assert "list_col_gather.segsum.fp64" in RR.BY_DESIGN
