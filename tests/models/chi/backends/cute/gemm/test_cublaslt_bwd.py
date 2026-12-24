# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Hopper / Ampere default backward rows (``cublaslt-bwd-sm90|sm80``: CuTe prologue + cuBLASLt): served for B4-B7, every output within 2x of the torch-default row's error vs the fp64 reference (the same bf16 operand rounding), the dead-head columns untouched, graph replay equal to eager."""

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.gemm import spec as I
from nvalchemi_models.models.chi._backends.cute.gemm.spec import CD

P = gc.Precision
_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
_HA_ONLY = pytest.mark.skipif(_CAP not in ((9, 0), (8, 0)), reason="the sm90 / sm80 rows only")
ROW = "cublaslt-bwd-sm90" if _CAP == (9, 0) else "cublaslt-bwd-sm80"
_DT = {"f32": torch.float32, "bf16": torch.bfloat16, "f64": torch.float64, "i32": torch.int32}
# (D, I, H, HL): the small student and the teacher shapes
SHAPES = [(768, 3072, 8, 4), (2048, 8192, 24, 12)]


def _spec(name, d, i, h, hl, hq):
    return {
        "attention_qkv_backward": lambda: I.attention_qkv_backward(
            P.BF16, d, h, hl, hq, stats=False, dh=128
        ),
        "attention_output_backward": lambda: I.attention_output_backward(
            P.BF16, d, h, hl, hq, dh=128
        ),
        "mlp_gate_up_backward": lambda: I.mlp_gate_up_backward(P.BF16, d, i, stats=False),
        "mlp_down_backward": lambda: I.mlp_down_backward(P.BF16, d, i),
    }[name]()


def _pack(spec, d, hl, g):
    def mk(*s):
        return (torch.randn(*s, generator=g, device="cuda") / s[-1] ** 0.5).bfloat16()

    if spec.name == "attention_output_backward":
        return gc.prepare([mk(d, spec.p("hq") * 128), mk(d, hl * CD)], P.BF16)
    return gc.prepare(mk(spec.k_red, spec.p("N") + spec.p("w_col0", 0)), P.BF16)


def _io(spec, m, g):
    a, side, outs = {}, {}, {}
    for name, sig in spec.io(m).items():
        if sig.role == "out":
            if name != "a_norm":
                outs[name] = torch.full(
                    sig.shape, 3.0, dtype=_DT[sig.dtype], device="cuda"
                )  # poison: written or untouched
            continue
        if name in ("ystats", "dstats"):
            continue
        if name == "row_mask":
            t = torch.ones(sig.shape, dtype=torch.int32, device="cuda")
            t[::7] = 0
        else:
            t = torch.randn(sig.shape, generator=g, device="cuda")
            t = (1.0 + 0.1 * t) if (name.startswith("g_") or name == "g") else t
            t = t.to(_DT[sig.dtype])
        (a if sig.role == "a" else side)[name] = t
    return a, side, outs


def _run(plan, a, pack, side, outs):
    ws = torch.empty(max(int(plan.ws_total or 0), 256), dtype=torch.uint8, device="cuda")
    gc.run(plan, a, pack, side, outs, ws)


def _rel(x, ref):
    x, ref = x.double(), ref.double()
    return ((x - ref).norm() / ref.norm().clamp_min(1e-300)).item()


def test_cublaslt_bwd_fuses_p3_on_b5_b7():
    """CPU guard: the cuBLASLt entries take the runner's ``p3=`` tuple for attention_output_backward / mlp_down_backward, so the row runs P3 FUSED (the bundle's ``run_p3_bf16``)
    and never composes the split rows call (``SharedRows.run_residual_norms_bwd`` to a bf16 destination), which has no H / A kernel."""
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import CublasSpBwd
    from nvalchemi_models.models.chi._backends.cute.gemm.runners import FusedPhaseRunner

    r = FusedPhaseRunner(CublasSpBwd(object(), "cpu-guard"), rows=lambda: None)
    for d, i, h, hl in SHAPES:
        assert r._fused_entry(I.attention_output_backward(P.BF16, d, h, hl, h, dh=128))
        assert r._fused_entry(I.attention_output_backward(P.BF16, d, h, hl, hl, dh=128))
        assert r._fused_entry(I.mlp_down_backward(P.BF16, d, i))


@_HA_ONLY
@pytest.mark.parametrize("d,i,h,hl", SHAPES)
@pytest.mark.parametrize(
    "name",
    [
        "attention_qkv_backward",
        "attention_output_backward",
        "mlp_gate_up_backward",
        "mlp_down_backward",
    ],
)
@pytest.mark.parametrize("m", [64, 1024])
@pytest.mark.parametrize("dead", [False, True])
def test_cublaslt_bwd_matches_reference(d, i, h, hl, name, m, dead):
    if dead and name in ("mlp_gate_up_backward", "mlp_down_backward"):
        pytest.skip("the MLP instances do not depend on the live heads")
    hq = hl if dead else h
    spec = _spec(name, d, i, h, hl, hq)
    g = torch.Generator(device="cuda").manual_seed(5)
    pack = _pack(spec, d, hl, g)
    a, side, outs = _io(spec, m, g)
    pl = gc.plan(spec, m, pack, torch.device("cuda"))
    assert pl.impl.name == ROW, pl.notes
    ref = gc.reference(spec, a, pack, side)
    o = {k: v.clone() for k, v in outs.items()}
    _run(pl, a, pack, side, o)
    # the oracle arm: torch-default on the TORCH rows (native=False). A native torch-default plan binds the rows KERNEL for its composed P3
    # (FusedPhaseRunner.bind_native), and on H / A no kernel serves the split residual-norm backward to a bf16 destination (the default bundles
    # carry no R.run_p3_rows): since the fallback removal that arm refused every attention_output_backward / mlp_down_backward cell (rows_not_native, not order
    # dependent). The cuBLASLt row under test fuses P3 (CublasSpBwd.run_*_bwd(p3=) -> run_p3_bf16) and never makes that call.
    tp = gc.plan(spec, m, pack, torch.device("cuda"), only="torch-default", native=False)
    t = {k: v.clone() for k, v in outs.items()}
    _run(tp, a, pack, side, t)
    torch.cuda.synchronize()
    for k in ref:
        if k not in o or k.startswith("rstd"):
            continue
        x, y, r = o[k], t[k], ref[k]
        if (
            k == "go" and dead
        ):  # the dead-head layout: the live columns; the rest must stay untouched
            assert bool((x[:, hq * 128 :] == 3.0).all()), "dead-head columns written"
            x, y, r = x[:, : hq * 128], y[:, : hq * 128], r[:, : hq * 128]
        rm = a.get("row_mask", side.get("row_mask"))
        if rm is not None and x.dim() >= 1 and x.shape[0] == rm.shape[0]:
            # the LIVE rows only: the reference zeroes the row_mask == 0 rows while the rows compute them, so over every row the torch-default
            # arm's own error was ~0.43 and "<= 2x torch-default" passed almost anything
            live = rm.reshape(-1) != 0
            x, y, r = x[live], y[live], r[live]
        e, et = _rel(x, r), _rel(y, r)
        # 2x the torch-default row, with the 5e-5 floor of the precision bar: below it the difference is which elements of the bf16 operand
        # round the other way (the CuTe P3 / P4 / P5 fp32 math vs torch's; both round once), e.g. H100 teacher dead-head attention_output_backward M64 gd 3.5e-5 vs 8.4e-6
        assert e <= max(2.0 * et, 5e-5), (name, k, e, et)
        assert torch.isfinite(x).all(), (name, k)
    # graph replay == eager
    gr_o = {k: v.clone() for k, v in outs.items()}
    ws = torch.empty(max(int(pl.ws_total or 0), 256), dtype=torch.uint8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        gc.run(pl, a, pack, side, gr_o, ws)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            gc.run(pl, a, pack, side, gr_o, ws)
    for v in gr_o.values():
        v.fill_(3.0)
    graph.replay()
    torch.cuda.synchronize()
    for k in o:
        if k in ref:
            assert torch.equal(gr_o[k], o[k]), (name, k)
