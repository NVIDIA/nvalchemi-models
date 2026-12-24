# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``SharedRows`` PER-OP availability: the op the arch's bundle provides runs natively; an op the bundle lacks, or a call outside its kernel's contract, is the TYPED refusal ``BundleUnsupported(code="rows_not_native")`` naming the op and the reason, counted in ``route_summary``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.gemm.kernels import ROWS_NOT_NATIVE, SharedRows
from nvalchemi_models.models.chi._backends.cute.gemm.torch_rows import TorchRowPhases
from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

M, D = 16, 128


def _inputs():
    g = torch.Generator().manual_seed(1)
    dn, v, dxr = (torch.randn(M, D, generator=g) for _ in range(3))
    gain = torch.rand(D, generator=g) + 0.5
    mask = torch.ones(M, dtype=torch.int32)
    return dn, v, dxr, gain, mask


def _ha_rows(calls):
    def run_p3_in(dn, x, g, dx_res, mask, eps, dx):
        calls.append("p3_in")
        TorchRowPhases.run_input_norm_bwd(dn, x, g, eps, mask, dx, dx_res=dx_res)

    p = SimpleNamespace(
        run_p3_in=run_p3_in, supports_p3_in=lambda m, d: m % 16 == 0 and d % 128 == 0
    )
    return SharedRows(SimpleNamespace(), SimpleNamespace(P=p), None, None)


def _refused(fn, *a, **k) -> BundleUnsupported:
    with pytest.raises(BundleUnsupported) as ei:
        fn(*a, **k)
    assert ei.value.code == ROWS_NOT_NATIVE == "rows_not_native" and "no torch twin" in str(
        ei.value
    )
    return ei.value


def test_native_op_runs_and_matches_twin():
    calls: list[str] = []
    rows = _ha_rows(calls)
    dn, v, dxr, gain, mask = _inputs()
    out, ref = torch.empty(M, D), torch.empty(M, D)
    rows.run_input_norm_bwd(dn, v, gain, 1e-6, mask, out, dx_res=dxr)
    TorchRowPhases.run_input_norm_bwd(dn, v, gain, 1e-6, mask, ref, dx_res=dxr)
    assert calls == ["p3_in"] and torch.equal(out, ref)
    assert rows.routes["run_input_norm_bwd"]["native"] == 1


def test_missing_ops_are_typed_refusals_with_a_reason():
    """An op the bundle lacks (no ``R.run_p2`` / ``P.run_p3``): refused typed, counted, the outputs never written by a torch twin."""
    rows = _ha_rows([])
    dn, v, dxr, gain, mask = _inputs()
    xn = torch.full((M, D), float("nan"))
    e = _refused(rows.run_input_norm, v, gain, 1e-6, mask, xn)  # no R.run_p2 on the H/A bundle
    assert (
        "run_input_norm" in str(e) and "bundle has no R.run_p2" in str(e) and bool(xn.isnan().all())
    )
    v_out, n_out = torch.empty(M, D), torch.empty(M, D)
    _refused(rows.run_residual_norms, dn, v, gain, gain, 1e-6, mask, v_out, n_out)
    a_out, dt = torch.empty(M, D), torch.empty(M, D)
    _refused(rows.run_residual_norms_bwd, dn, dxr, dn, v, gain, gain, 1e-6, mask, a_out, dt)
    for op in ("run_input_norm", "run_residual_norms", "run_residual_norms_bwd"):
        r = rows.routes[op]
        assert (
            r["native"] == 0
            and r["refused"] == 1
            and any("bundle has no" in x for x in r["reasons"])
        )
    s = rows.route_summary()
    assert "run_input_norm_bwd: native 0 refused 0" in s and "bundle has no R.run_p2" in s


def test_out_of_contract_shape_is_a_typed_refusal():
    rows = _ha_rows([])
    g = torch.Generator().manual_seed(2)
    dn, v = torch.randn(20, D, generator=g), torch.randn(20, D, generator=g)  # rows % 16 != 0
    gain, mask = torch.rand(D, generator=g) + 0.5, torch.ones(20, dtype=torch.int32)
    out = torch.empty(20, D)
    e = _refused(rows.run_input_norm_bwd, dn, v, gain, 1e-6, mask, out)
    assert "outside the kernel's contract" in str(e)
    r = rows.routes["run_input_norm_bwd"]
    assert (
        r["native"] == 0
        and r["refused"] == 1
        and any("outside the kernel's contract" in x for x in r["reasons"])
    )


def _rows_last_bundle(calls):
    """A fake H/A bundle carrying the rows_last entry (``R.run_p2`` + ``R.supports_p2``, as ``small_m_gemm_*_fwd/kernel/sm9x|sm8x/layer_fwd_three_term_prologue_rows.py``)."""

    def supports_p2(p2, ws):
        pro, _eps, x_res = p2[0], p2[1], p2[2]
        if pro not in (2, 3):
            return f"PRO {pro}: only the fused residual + norm (PRO 2 / 3) has a kernel"
        if int(x_res.shape[1]) != D:
            return f"D={int(x_res.shape[1])} outside the validated widths"
        return None

    def run_p2(p2, ws):
        calls.append(p2[0])
        pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
        TorchRowPhases.run_residual_norms(
            y_br, x_res, g_a, g_b, eps, mask, v_out, ws, scalar=scalar if pro == 3 else None
        )

    return SimpleNamespace(R=SimpleNamespace(run_p2=run_p2, supports_p2=supports_p2))


def test_rows_last_entry_runs_natively_and_pro1_is_refused_with_a_reason():
    calls: list[int] = []
    rows = SharedRows(_rows_last_bundle(calls), SimpleNamespace(), None, None)
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(M, D, generator=g), torch.randn(M, D, generator=g)
    gain, mask = torch.rand(D, generator=g) + 0.5, torch.ones(M, dtype=torch.int32)
    sc = torch.tensor([0.7])
    for scalar, pro in ((None, 2), (sc, 3)):
        v, n, vr, nr = (torch.empty(M, D) for _ in range(4))
        rows.run_residual_norms(y, x, gain, gain, 1e-6, mask, v, n, scalar=scalar)
        TorchRowPhases.run_residual_norms(y, x, gain, gain, 1e-6, mask, vr, nr, scalar=scalar)
        assert calls[-1] == pro and torch.equal(v, vr) and torch.equal(n, nr)
    assert rows.routes["run_residual_norms"] == {"native": 2, "refused": 0, "reasons": set()}
    xn = torch.empty(M, D)
    e = _refused(
        rows.run_input_norm, x, gain, 1e-6, mask, xn
    )  # PRO 1: refused, the kernel not called
    assert "PRO 1" in str(e) and calls == [2, 3]
    r = rows.routes["run_input_norm"]
    assert r["native"] == 0 and r["refused"] == 1 and any("PRO 1" in s for s in r["reasons"])


def test_rows_last_out_of_contract_width_is_a_typed_refusal():
    calls: list[int] = []
    rows = SharedRows(_rows_last_bundle(calls), SimpleNamespace(), None, None)
    g = torch.Generator().manual_seed(4)
    d2 = 2 * D
    x, y = torch.randn(M, d2, generator=g), torch.randn(M, d2, generator=g)
    gain, mask = torch.rand(d2, generator=g) + 0.5, torch.ones(M, dtype=torch.int32)
    v, n = (torch.empty(M, d2) for _ in range(2))
    e = _refused(rows.run_residual_norms, y, x, gain, gain, 1e-6, mask, v, n)
    assert calls == [] and "outside the validated widths" in str(e)
    assert any(
        "outside the validated widths" in s for s in rows.routes["run_residual_norms"]["reasons"]
    )


def test_rows_last_bf16_destination_uses_the_high_precision_bundle_when_the_bundle_has_no_rows_kernel():
    """H/A: the rows_last kernel is one source in the high_precision bundle (fp32 or bf16 ``xn``); the default bundle carries none, so a bf16 destination is served from the high_precision bundle's ``R``."""
    calls: list[int] = []
    rows = SharedRows(
        _rows_last_bundle(calls),
        SimpleNamespace(),
        lambda: SimpleNamespace(),
        lambda: SimpleNamespace(),
    )
    g = torch.Generator().manual_seed(6)
    x, y = torch.randn(M, D, generator=g), torch.randn(M, D, generator=g)
    gain, mask = torch.rand(D, generator=g) + 0.5, torch.ones(M, dtype=torch.int32)
    v, n = torch.empty(M, D), torch.empty(M, D, dtype=torch.bfloat16)
    rows.run_residual_norms(y, x, gain, gain, 1e-6, mask, v, n)
    assert calls == [2] and rows.routes["run_residual_norms"]["native"] == 1


@pytest.mark.parametrize("strict", [False, True])
def test_a_missing_op_is_refused_in_every_mode_and_never_a_recorded_torch_fallback(
    monkeypatch, strict
):
    """The refusal does not depend on ``route_report.FORCE_STRICT`` or an active step report (no torch twin runs outside both); inside a
    report nothing is recorded as a fallback (the step reports the refusal itself, typed)."""
    from nvalchemi_models.models.chi._backends.cute.planning.route_report import RouteReport

    if strict:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", True
        )
    else:
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._backends.cute.planning.route_report.FORCE_STRICT", False
        )
    dn, v, dxr, gain, mask = _inputs()
    xn = torch.empty(M, D)
    _refused(_ha_rows([]).run_input_norm, v, gain, 1e-6, mask, xn)
    rep = RouteReport("test")
    with rep.active():
        _refused(_ha_rows([]).run_input_norm, v, gain, 1e-6, mask, xn)
    assert not rep.fallback_reasons
