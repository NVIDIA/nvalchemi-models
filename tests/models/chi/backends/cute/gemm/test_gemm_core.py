# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gemm_core`` (CPU): every hook's reference against a naive torch formula, every instance's shapes, padding rows exactly +0.0, raw sample ids, the deferred-norm granule round trip, the plan / table / register hook, and the split native rows against the fp64 reference."""

from __future__ import annotations

import contextlib

import pytest
import torch
import torch.nn.functional as F

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.gemm import spec as I  # noqa: E741
from nvalchemi_models.models.chi._backends.cute.gemm.fp64 import granule_sums, stats_total
from nvalchemi_models.models.chi._backends.cute.gemm.spec import CD, GRANULE

P = gc.Precision
D, INTER, H, HL, DH, SLOTS = 256, 256, 4, 2, 32, 2
M = 48
EPS = 1e-6
NEL = 12


def _spec(name: str, prec: P = P.THREE_TERM, **kw):
    hq = kw.pop("hq", H)
    table = {
        "embedding_readout_in": lambda: I.embedding_readout_in(64, 128, want_save=True),
        "embedding_readout_out": lambda: I.embedding_readout_out(128, D, want_save=True),
        "embedding_node_linear": lambda: I.embedding_node_linear(D, want_save=True, atoms=10),
        "attention_qkv": lambda: I.attention_qkv(
            prec, D, H, HL, hq, scatter=hq != H, want_save=True, dh=DH, **kw
        ),
        "attention_output": lambda: I.attention_output(prec, D, H, HL, hq, dh=DH),
        "mlp_gate_up": lambda: I.mlp_gate_up(prec, D, INTER, want_save=True),
        "mlp_down": lambda: I.mlp_down(prec, D, INTER),
        "embedding_node_linear_backward": lambda: I.embedding_node_linear_backward(D),
        "attention_qkv_backward": lambda: I.attention_qkv_backward(prec, D, H, HL, hq, dh=DH),
        "attention_output_backward": lambda: I.attention_output_backward(prec, D, H, HL, hq, dh=DH),
        "mlp_gate_up_backward": lambda: I.mlp_gate_up_backward(prec, D, INTER),
        "mlp_down_backward": lambda: I.mlp_down_backward(prec, D, INTER),
    }
    return table[name]()


def _pack(spec, g):
    prec = spec.precision
    n_out = spec.p("N")
    k = spec.k_red
    mk = (
        (lambda *s: torch.randn(*s, generator=g) * 0.1)
        if prec is P.SIX_TERM
        else (lambda *s: (torch.randn(*s, generator=g) * 0.1).bfloat16())
    )
    if spec.name in ("attention_output", "attention_output_backward"):
        hq = spec.p("hq")
        return gc.prepare([mk(D, hq * DH), mk(D, HL * CD)], prec)
    if spec.trans_w:
        extra = spec.p("w_col0", 0)
        return gc.prepare(mk(k, n_out + extra), prec)
    return gc.prepare(mk(n_out, k), prec)


def _inputs(spec, m, g, *, pad=True):
    """Random inputs for every a / side tensor of the spec's io (sid with -1 padding rows, gains near 1, positive scales)."""
    sid = torch.arange(m, dtype=torch.int32) // 5
    if pad:
        sid[::7] = -1
    a, side = {}, {}
    for name, sig in spec.io(m).items():
        if sig.role == "out":
            continue
        shape = sig.shape
        if name == "sid":
            t = sid.clone()
        elif name == "row_mask":
            t = (sid >= 0).to(torch.int32)
        elif name == "z":
            hi = 10 if spec.name == "embedding_node_linear" else NEL
            t = torch.randint(0, hi, shape, generator=g, dtype=torch.int32)
        else:
            t = torch.randn(shape, generator=g)
            if name.startswith("g_") or name == "g":
                t = 1.0 + 0.1 * t
            if name in ("ystats", "dstats"):
                continue
            t = t.to(
                {
                    "f32": torch.float32,
                    "bf16": torch.bfloat16,
                    "f64": torch.float64,
                    "i32": torch.int32,
                }[sig.dtype]
            )
        (a if sig.role == "a" else side)[name] = t
    return a, side


ALL = [
    "embedding_readout_in",
    "embedding_readout_out",
    "embedding_node_linear",
    "attention_qkv",
    "attention_output",
    "mlp_gate_up",
    "mlp_down",
    "embedding_node_linear_backward",
    "attention_qkv_backward",
    "attention_output_backward",
    "mlp_gate_up_backward",
    "mlp_down_backward",
]


# ------------------------------------------------------------------------------------------------ instances
def test_twelve_instances_and_closed_hook_set():
    assert (
        sorted(gc.INSTANCES) == sorted(ALL)
        and len(gc.FWD_INSTANCES) == 7
        and len(gc.BWD_INSTANCES) == 5
    )
    used = set()
    for n in ALL:
        used |= set(_spec(n).hooks)
    # E6 (head rows): no instance since F9 left
    assert used == {"P1", "P2", "P3", "P4", "P5", "E1", "FUSED_EMBEDDING", "E3", "E4", "E5"}
    with pytest.raises(NotImplementedError, match="reserved"):
        gc.GemmSpec("X", P.BF16, False, (gc.Load("a", 8),), (gc.Accumulate(),), ())
    assert hash(_spec("attention_qkv")) == hash(_spec("attention_qkv")) and _spec(
        "attention_qkv"
    ) != _spec("attention_qkv", hq=2)


@pytest.mark.parametrize("name", ALL)
def test_every_instance_shapes_padding_zero_and_raw_sids(name):
    g = torch.Generator().manual_seed(7)
    spec = _spec(name)
    pk = _pack(spec, g)
    a, side = _inputs(spec, M, g)
    out = gc.reference(spec, a, pk, side)
    io = spec.io(M)
    live = (side["sid"] >= 0) if "sid" in side else (side["row_mask"] != 0)
    want = {k for k, s in io.items() if s.role == "out" and (not s.optional or k in out)}
    for k, t in out.items():
        sig = io[k]
        assert tuple(t.shape) == sig.shape, (name, k, tuple(t.shape), sig.shape)
        assert (
            str(t.dtype)
            .split(".")[1]
            .replace("float", "f")
            .replace("bfloat16", "bf16")
            .replace("int", "i")
            .startswith(sig.dtype[0])
        )
        if t.dim() >= 2 and t.shape[0] == M and k != "e_atom" or k == "e_atom":
            dead = t[~live].reshape(int((~live).sum()), -1)
            assert (dead == 0).all() and not torch.signbit(dead[dead == 0]).any(), (
                name,
                k,
            )  # exactly +0.0
    assert {
        k for k, s in io.items() if s.role == "out" and not s.optional and k != "a_norm"
    } <= set(out), name
    del want


@pytest.mark.parametrize("name", ["attention_output", "attention_output_backward"])
def test_live_head_o_dv_pack_needs_a_strided_row(name):
    """The live-head attention_output / attention_output_backward pack (row-strided o / go slices) is taken only by a STRIDED_A row (torch-default, cuBLASLt default backward); any other
    row refuses it with a typed error at plan and at run time (layer.py passes it only when plan.strided_a)."""
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    g = torch.Generator().manual_seed(11)
    live = gc.prepare(
        [
            torch.randn(D, HL * DH, generator=g).bfloat16(),
            torch.randn(D, HL * CD, generator=g).bfloat16(),
        ],
        P.BF16,
    )
    full = gc.prepare(
        [
            torch.randn(D, H * DH, generator=g).bfloat16(),
            torch.randn(D, HL * CD, generator=g).bfloat16(),
        ],
        P.BF16,
    )
    dead_default, dead_high_precision = (
        (I.attention_output if name == "attention_output" else I.attention_output_backward)(
            p, D, H, HL, HL, dh=DH
        )
        for p in (P.BF16, P.THREE_TERM)
    )
    assert gc.live_head_pack(dead_default, live) and not gc.live_head_pack(dead_default, full)
    pl = gc.plan(dead_default, M, live, None, arch=None, native=False, only="torch-default")
    assert pl.strided_a
    with pytest.raises(BundleUnsupported) as e:
        gc.plan(
            dead_high_precision, M, live, None, arch=None, native=False, only="torch-high_precision"
        )
    assert e.value.code == "o_dv_live_pack"
    pl_high_precision = gc.plan(
        dead_high_precision, M, None, None, arch=None, native=False, only="torch-high_precision"
    )
    assert not pl_high_precision.strided_a
    with pytest.raises(BundleUnsupported, match="row-strided"):
        gc.check_live_head_pack(pl_high_precision, live)
    gc.check_live_head_pack(
        pl_high_precision, full
    )  # the full-width pack: what the layer passes to this row


def test_scatter_map_leaves_dead_head_columns_zero():
    g = torch.Generator().manual_seed(3)
    spec = _spec("attention_qkv", hq=HL)
    pk = _pack(spec, g)
    a, side = _inputs(spec, M, g)
    out = gc.reference(spec, a, pk, side)
    w = 3 * H * DH + 2 * HL * 64
    assert out["qkv"].shape == (M, w)
    qd = H * DH
    # the dense heads' q / k / v columns (heads HL..H) are never written
    assert (
        not out["qkv"][:, HL * DH : qd].any()
        and not out["qkv"][:, 2 * qd + HL * 64 + HL * DH : 3 * qd + HL * 64].any()
    )
    assert out["qkv"][:, : HL * DH].any()


# ------------------------------------------------------------------------------------------------ hooks vs naive torch
def _rms(x, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _plain(prec, a):
    a = a.float()
    return a.to(torch.bfloat16).double() if prec is P.BF16 else a.double()


def test_p2_resnorm_matches_naive_formula_with_scale_and_table():
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(M, D, generator=g), torch.randn(M, D, generator=g)
    ga, gb = 1 + 0.1 * torch.randn(D, generator=g), 1 + 0.1 * torch.randn(D, generator=g)
    sid = torch.arange(M, dtype=torch.int32) % 7 - 1
    seg = gc.ResNorm(D, True, scaled=True)
    spec = gc.GemmSpec("T", P.THREE_TERM, False, (seg,), (), (gc.OutSeg("o", 0, 0, D, D),), True)
    pk = gc.prepare(torch.eye(D).bfloat16(), P.THREE_TERM)
    out = gc.reference(
        spec,
        {"x_res": x, "y_br": y},
        pk,
        {"g_a": ga, "g_b": gb, "sid": sid, "scalar": torch.tensor([0.7])},
    )
    v = (x.double() + _rms(y.double()) * ga.double()) * float(torch.tensor(0.7))
    live = (sid >= 0).unsqueeze(1)
    v = torch.where(live, v, torch.zeros_like(v))
    a = torch.where(live, _rms(v) * gb.double(), torch.zeros_like(v))
    torch.testing.assert_close(out["v_out"].double(), v.float().double(), rtol=0, atol=0)
    torch.testing.assert_close(out["o"], a.float().to(out["o"].dtype), rtol=1e-6, atol=1e-6)
    # layer 0: x_res = res_table[sid]
    spec0 = gc.GemmSpec(
        "T",
        P.THREE_TERM,
        False,
        (gc.ResNorm(D, False, "table"),),
        (),
        (gc.OutSeg("o", 0, 0, D, D),),
    )
    tab = torch.randn(7, D, generator=g)
    o0 = gc.reference(spec0, {}, pk, {"res_table": tab, "g_b": gb, "sid": sid})["o"]
    exp = torch.where(
        live,
        _rms(tab.double()[sid.clamp(min=0).long()]) * gb.double(),
        torch.zeros(M, D, dtype=torch.float64),
    )
    torch.testing.assert_close(o0.double(), exp, rtol=1e-6, atol=1e-6)


def test_p3_resnorm_bwd_matches_autograd():
    g = torch.Generator().manual_seed(2)
    v, y, dn = (torch.randn(M, D, generator=g, dtype=torch.float64) for _ in range(3))
    dxr, pre = (
        torch.randn(M, D, generator=g, dtype=torch.float64),
        torch.randn(M, D, generator=g, dtype=torch.float64),
    )
    ga, gb = (
        1 + 0.1 * torch.randn(D, generator=g, dtype=torch.float64),
        1 + 0.1 * torch.randn(D, generator=g, dtype=torch.float64),
    )
    row_mask = torch.ones(M, dtype=torch.int32)
    seg = gc.ResNormBwd(D, True, True, True)
    spec = gc.GemmSpec("T", P.THREE_TERM, True, (seg,), (), (gc.OutSeg("o", 0, 0, D, D),))
    pk = gc.prepare(torch.eye(D).bfloat16(), P.THREE_TERM)
    side = {"g_a": ga.float(), "g_b": gb.float(), "row_mask": row_mask}
    a = {
        "dn": dn.float(),
        "v": v.float(),
        "dx_res": dxr.float(),
        "y_br": y.float(),
        "act_pre": pre.float(),
    }
    out = gc.reference(spec, a, pk, side)
    # autograd: n = rms(v) gb; the cotangent dn flows to v; plus the residual cotangent; branch: dt through rms(y) ga
    vv = v.clone().requires_grad_(True)
    (rms_v := F.rms_norm(vv, (D,), gb, EPS)).backward(dn)
    dv = vv.grad + dxr
    yy = y.clone().requires_grad_(True)
    F.rms_norm(yy, (D,), ga, EPS).backward(dv)
    sg = torch.sigmoid(pre)
    exp = yy.grad * sg * (1 + pre * (1 - sg))
    torch.testing.assert_close(out["dt_out"].double(), dv, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(out["o"].double(), exp, rtol=2e-5, atol=2e-5)
    del rms_v


def test_p4_swiglu_bwd_dense_and_rank1():
    g = torch.Generator().manual_seed(4)
    gu = torch.randn(M, 2 * INTER, generator=g)
    dh = torch.randn(M, INTER, generator=g)
    pk = gc.prepare(torch.eye(2 * INTER).bfloat16(), P.THREE_TERM)
    spec = gc.GemmSpec("T", P.THREE_TERM, True, (gc.SwigluBwd(INTER),), (), (gc.OutSeg("o", 0, 0, 2 * INTER, 2 * INTER),),
                       params=(("gu_dtype", "f32"),))  # fmt: skip
    out = gc.reference(spec, {"gu": gu, "dh": dh}, pk, {})["o"]
    blk = gu.double().view(M, INTER // 128, 2, 128)
    gate, up = blk[:, :, 0].clone().requires_grad_(True), blk[:, :, 1].clone().requires_grad_(True)
    (F.silu(gate) * up).backward(dh.double().view(M, INTER // 128, 128))
    exp = torch.stack(
        [gate.grad, F.silu(gate.detach()) * dh.double().view(M, INTER // 128, 128)], 2
    ).reshape(M, 2 * INTER)
    # d(gate), d(up): the kernel's A columns are [t u silu'(g) | t silu(g)] per block == [d gate | d up]
    torch.testing.assert_close(out.double(), exp, rtol=2e-5, atol=2e-5)
    # rank-1: t[r, c] = g_row[r, k] w_col[k, c] per slot
    gu2 = torch.randn(M, 2 * INTER * SLOTS, generator=g)
    g_row, w_col = torch.randn(M, SLOTS, generator=g), torch.randn(SLOTS, INTER, generator=g)
    pk2 = gc.prepare(torch.eye(2 * INTER * SLOTS).bfloat16(), P.THREE_TERM)
    spec2 = gc.GemmSpec("T", P.THREE_TERM, True, (gc.SwigluBwd(INTER, SLOTS),), (), (gc.OutSeg("o", 0, 0, 2 * INTER * SLOTS, 2 * INTER * SLOTS),),
                        params=(("gu_dtype", "f32"),))  # fmt: skip
    out2 = gc.reference(spec2, {"gu": gu2, "g_row": g_row}, pk2, {"w_col": w_col})["o"]
    for k in range(SLOTS):
        ref = gc.reference(
            spec,
            {
                "gu": gu2[:, k * 2 * INTER : (k + 1) * 2 * INTER],
                "dh": g_row[:, k : k + 1] * w_col[k : k + 1],
            },
            pk,
            {},
        )["o"]
        torch.testing.assert_close(
            out2[:, k * 2 * INTER : (k + 1) * 2 * INTER], ref, rtol=1e-5, atol=1e-5
        )


def test_p5_headnorm_bwd_matches_autograd_and_fused_embedding_forward():
    g = torch.Generator().manual_seed(5)
    hq, gw = 2, 64
    qk = torch.randn(M, 2 * hq * DH, generator=g)
    dq, dk, dv = (torch.randn(hq, M, DH, generator=g) for _ in range(3))
    dgq, dgk = torch.randn(M, gw, generator=g), torch.randn(M, gw, generator=g)
    gq, gk = 1 + 0.1 * torch.randn(DH, generator=g), 1 + 0.1 * torch.randn(DH, generator=g)
    n = 3 * hq * DH + 2 * gw
    pk = gc.prepare(torch.eye(n).bfloat16(), P.THREE_TERM)
    spec = gc.GemmSpec(
        "T",
        P.THREE_TERM,
        True,
        (gc.HeadNormBwd(hq, gw, DH),),
        (),
        (gc.OutSeg("o", 0, 0, n, n),),
        params=(("N", n),),
    )
    out = gc.reference(
        spec,
        {"dq": dq, "dk": dk, "dv": dv, "dgq": dgq, "dgk": dgk, "qk": qk},
        pk,
        {"g_q": gq, "g_k": gk},
    )["o"]
    x = qk.double().view(M, 2, hq, DH).clone().requires_grad_(True)
    nq = F.rms_norm(x[:, 0], (DH,), gq.double(), EPS)
    nk = F.rms_norm(x[:, 1], (DH,), gk.double(), EPS)
    (nq * dq.double().transpose(0, 1)).sum().backward(retain_graph=True)
    (nk * dk.double().transpose(0, 1)).sum().backward()
    gx = x.grad.view(M, 2, hq * DH)
    exp = torch.cat(
        [
            gx[:, 0],
            dgq.double(),
            gx[:, 1],
            dv.double().transpose(0, 1).reshape(M, -1),
            dgk.double(),
        ],
        1,
    )
    torch.testing.assert_close(out.double(), exp, rtol=1e-4, atol=1e-4)
    # FUSED_EMBEDDING on the forward side: per-head RMSNorm of the q / k column ranges, pass-through elsewhere, the pre-norm save
    spec_f = gc.GemmSpec(
        "T",
        P.THREE_TERM,
        False,
        (gc.Load("x", n),),
        (gc.HeadNorm(hq, gw, DH),),
        (gc.OutSeg("y", 0, 0, n, n),),
        True,
    )
    eye = gc.prepare(torch.eye(n).bfloat16(), P.THREE_TERM)
    x2 = torch.randn(M, n, generator=g)
    o = gc.reference(spec_f, {"x": x2}, eye, {"g_q": gq, "g_k": gk})
    qd = hq * DH
    exp_q = F.rms_norm(x2[:, :qd].view(M, hq, DH).double(), (DH,), gq.double(), EPS).reshape(M, qd)
    torch.testing.assert_close(o["y"][:, :qd].double(), exp_q, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(o["y"][:, qd : qd + gw], x2[:, qd : qd + gw])
    torch.testing.assert_close(o["qk"][:, :qd], x2[:, :qd])


def test_e1_e3_e4_epilogues():
    g = torch.Generator().manual_seed(6)
    x = torch.randn(M, 64, generator=g)
    w = torch.randn(256, 64, generator=g) * 0.1
    b = torch.randn(256, generator=g)
    pk = gc.prepare(w, P.SIX_TERM)
    ref = x.double() @ w.double().t()
    spec = gc.GemmSpec("T", P.SIX_TERM, False, (gc.Load("x", 64, "f32"),), (gc.Bias(), gc.Swiglu()), (gc.OutSeg("h", 0, 0, 128, 128),), True,
                       params=(("N", 256), ("bias_n", 256), ("gu_dtype", "f32")))  # fmt: skip
    o = gc.reference(spec, {"x": x}, pk, {"bias": b})
    acc = ref + b.double()
    torch.testing.assert_close(
        o["h"].double(), F.silu(acc[:, :128]) * acc[:, 128:], rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(o["gu"].double(), acc.float().double(), rtol=0, atol=0)
    spec4 = gc.GemmSpec("T", P.SIX_TERM, False, (gc.Load("x", 64, "f32"),), (gc.Act("silu"),), (gc.OutSeg("y", 0, 0, 256, 256),), True,
                        params=(("N", 256), ("pre_name", "pre")))  # fmt: skip
    o4 = gc.reference(spec4, {"x": x}, pk, {})
    torch.testing.assert_close(o4["y"].double(), F.silu(ref), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(o4["pre"].double(), ref, rtol=1e-6, atol=1e-6)
    specb = gc.GemmSpec("T", P.SIX_TERM, True, (gc.Load("x", 256, "f32"),), (gc.Act("silu_bwd", "pre"),), (gc.OutSeg("y", 0, 0, 64, 64),),
                        params=(("N", 64),))  # fmt: skip
    pre = torch.randn(M, 64, generator=g)
    xb = torch.randn(M, 256, generator=g)
    ob = gc.reference(specb, {"x": xb, "pre": pre}, pk, {})["y"]
    sg = torch.sigmoid(pre.double())
    torch.testing.assert_close(
        ob.double(),
        (xb.double() @ w.double()) * sg * (1 + pre.double() * (1 - sg)),
        rtol=1e-5,
        atol=1e-5,
    )


def test_p1_gather_and_zero_segments():
    g = torch.Generator().manual_seed(8)
    table = torch.randn(10, 64, generator=g)
    z = torch.randint(-1, 10, (M,), generator=g, dtype=torch.int32)
    spec = gc.GemmSpec(
        "T",
        P.SIX_TERM,
        False,
        (gc.Gather("t", "z", 64, 10), gc.Zero(64)),
        (),
        (gc.OutSeg("y", 0, 0, 64, 64),),
    )
    pk = gc.prepare(torch.cat([torch.eye(64), torch.zeros(64, 64)], 1), P.SIX_TERM)
    o = gc.reference(spec, {"z": z}, pk, {"t": table})["y"]
    exp = torch.where((z >= 0).unsqueeze(1), table[z.clamp(min=0).long()], torch.zeros(M, 64))
    torch.testing.assert_close(o, exp, rtol=1e-6, atol=1e-6)


def test_deferred_norm_granule_round_trip():
    """Producer E5 (sumsq, 128-column granules) -> consumer P2 ``ystats``: the same function as the recompute."""
    g = torch.Generator().manual_seed(10)
    x = torch.randn(M, D, generator=g)
    w = (torch.randn(D, INTER, generator=g) * 0.1).bfloat16()
    prod = I.mlp_down(P.THREE_TERM, D, INTER, stats=True)
    h = torch.randn(M, INTER, generator=g)
    sid = torch.arange(M, dtype=torch.int32) % 9 - 1
    side = {"row_mask": (sid >= 0).to(torch.int32)}
    o = gc.reference(prod, {"h": h}, gc.prepare(w, P.THREE_TERM), side)
    st = o["stats"]
    assert st.shape == (M, D // GRANULE) and not st[~(sid >= 0)].any()
    torch.testing.assert_close(
        st.double(), granule_sums(o["y_mlp"].double() ** 2).float().double(), rtol=1e-6, atol=0
    )
    torch.testing.assert_close(
        stats_total(st, D).squeeze(1), (o["y_mlp"].double() ** 2).mean(-1), rtol=2e-6, atol=0
    )
    seg_s = gc.ResNorm(D, True, stats_in=True)
    seg_r = gc.ResNorm(D, True)

    def mk(seg):
        return gc.GemmSpec("T", P.THREE_TERM, False, (seg,), (), (gc.OutSeg("o", 0, 0, D, D),))

    pk = gc.prepare(torch.eye(D).bfloat16(), P.THREE_TERM)
    sd = {"g_a": torch.ones(D), "g_b": torch.ones(D), "row_mask": side["row_mask"]}
    a = {"x_res": x, "y_br": o["y_mlp"]}
    with_stats = gc.reference(mk(seg_s), {**a, "ystats": st}, pk, sd)
    recompute = gc.reference(mk(seg_r), a, pk, sd)
    torch.testing.assert_close(with_stats["v_out"], recompute["v_out"], rtol=3e-6, atol=3e-6)


# ------------------------------------------------------------------------------------------------ plan / table
def test_plan_records_split_vs_fused_and_the_register_hook():
    g = torch.Generator().manual_seed(11)
    spec = _spec("mlp_gate_up")
    pk = _pack(spec, g)
    pl = gc.plan(spec, 64, pk, "cpu", arch=None)
    # the layer rows fuse their prologue in the runner (the fused entry, or the composed rows kernel + GEMM): the ONE path
    assert pl.name == "torch-high_precision" and not pl.native and pl.prologue == "fused"
    assert "P2" in pl.fused and pl.rows_runner is None
    calls = []

    class Fused:
        INHERENT = frozenset({"E3"})
        FUSES_PROLOGUE = False

        def run(self, plan, a, pack, side, outs, ws, pdl):
            calls.append(("run", sorted(a)))

    impl = gc.GemmImpl(
        "fake-fused",
        P.THREE_TERM,
        False,
        frozenset({"mlp_gate_up"}),
        Fused,
        fuses=frozenset({"P2"}),
    )
    gc.register_gemm_impl("mlp_gate_up", impl)
    try:
        pf = gc.plan(spec, 64, pk, "cpu", arch=None, prologue="fused")
        assert (
            pf.name == "fake-fused"
            and pf.prologue == "fused"
            and "P2" in pf.fused
            and pf.rows_runner is None
        )
        gc.run(
            pf,
            {"x_res": torch.zeros(64, D), "y_br": torch.zeros(64, D)},
            pk,
            {},
            {"h": torch.zeros(64, INTER)},
            None,
        )
        assert calls == [("run", ["x_res", "y_br"])]
        ps = gc.plan(
            spec, 64, pk, "cpu", arch=None, prologue="split"
        )  # the split form still prefers the table order
        assert ps.name == "fake-fused" and ps.prologue == "split" and ps.rows_runner is not None
        assert (
            gc.plan(spec, 64, pk, "cpu", arch=None, only="torch-high_precision").name
            == "torch-high_precision"
        )
    finally:
        gc.unregister_gemm_impl("mlp_gate_up", "fake-fused")
    with pytest.raises(ValueError, match="multiple of 16"):
        gc.plan(spec, 60, pk, "cpu", arch=None)


@pytest.mark.parametrize("prec", [P.BF16, P.THREE_TERM])
def test_layer_instances_native_split_rows_match_reference(prec):
    """The torch rows of F4-F7 / B4-B7 through ``plan`` + ``run`` (rows pre-pass + GEMM + glue) against the fp64 reference."""
    tol = 3e-2 if prec is P.BF16 else 2e-5
    g = torch.Generator().manual_seed(12)
    for name in [
        "attention_qkv",
        "attention_output",
        "mlp_gate_up",
        "mlp_down",
        "attention_qkv_backward",
        "attention_output_backward",
        "mlp_gate_up_backward",
        "mlp_down_backward",
    ]:
        spec = _spec(name, prec)
        pk = _pack(spec, g)
        a, side = _inputs(spec, M, g)
        if name in (
            "mlp_gate_up",
            "mlp_gate_up_backward",
            "attention_qkv_backward",
            "mlp_down_backward",
        ):
            side.setdefault("row_mask", (torch.arange(M) % 7 != 0).to(torch.int32))
        pl = gc.plan(spec, M, pk, "cpu", arch=None)
        assert pl.name == ("torch-default" if prec is P.BF16 else "torch-high_precision")
        outs = {k: torch.zeros(s.shape, dtype={"f32": torch.float32, "bf16": torch.bfloat16}[s.dtype]) for k, s in spec.io(M).items()
                if s.role == "out" and k != "a_norm" and not (s.optional and k not in ("qk", "gu"))}  # fmt: skip
        gc.run(pl, a, pk, side, outs, torch.zeros(pl.ws_total, dtype=torch.uint8))
        ref = gc.reference(spec, a, pk, side)
        live = (side["row_mask"] != 0) if "row_mask" in side else torch.ones(M, dtype=torch.bool)
        for k in (
            "qkv",
            "y_attn",
            "h",
            "y_mlp",
            "dxn",
            "dh",
            "go",
            "gd",
            "dxn2",
            "dt_out",
            "gu",
            "qk",
        ):
            if (
                k in outs and k in ref
            ):  # live rows: a dead row of a plain GEMM stage is zero because its A row is (upstream)
                scale = ref[k][live].double().abs().max().clamp(min=1e-6)
                err = (outs[k][live].double() - ref[k][live].double()).abs().max() / scale
                assert err < tol, (name, prec, k, float(err))


def test_arch_none_plan_keeps_the_torch_rows_even_when_native_is_requested(monkeypatch):
    """``arch=None`` means no device: the composed torch rows must stay torch (a GPU node's CUDA rows kernel would reject CPU tensors)."""
    from nvalchemi_models.models.chi._backends.cute.gemm import runners

    seen = []
    orig = runners.FusedPhaseRunner.bind_native
    monkeypatch.setattr(
        runners.FusedPhaseRunner,
        "bind_native",
        lambda self, native: (seen.append(native), orig(self, native))[1],
    )
    spec = _spec("mlp_gate_up")
    pk = _pack(spec, torch.Generator().manual_seed(3))
    gc.plan(spec, 48, pk, "cpu", arch=None, native=True)
    assert seen and seen[-1] is False


# ------------------------------------------------------------------------------------------------ the 64-row floor of the high_precision three_term chain
HIGH_PRECISION_FLOOR_NAMES = [
    "attention_qkv",
    "attention_output",
    "mlp_gate_up",
    "mlp_down",
    "attention_qkv_backward",
    "attention_output_backward",
    "mlp_gate_up_backward",
    "mlp_down_backward",
]


def _kernel_high_precision_impl(name):
    return next(i for i in gc.impls_for(name) if i.name == "kernel-three_term-high_precision")


@pytest.mark.parametrize("rows", [16, 32, 48])
@pytest.mark.parametrize("name", HIGH_PRECISION_FLOOR_NAMES)
def test_high_precision_rows_below_the_pack_64_floor_plan_torch_high_precision_with_the_reason(
    name, rows
):
    """Release-1 prune B2: the high_precision three_term chain (kernel-three_term-high_precision) serves rows >= 64 only (the pack-64 granule, ``tables.HIGH_PRECISION_MIN_ROWS``);
    16 / 32 / 48 rows plan the existing torch-high_precision row and the plan notes carry the reason. The default small_m rows keep their floor of 16."""
    spec = _spec(name)
    pk = _pack(spec, torch.Generator().manual_seed(5))
    pl = gc.plan(spec, rows, pk, "cpu", arch=None)
    assert pl.name == "torch-high_precision" and not pl.native
    impl = _kernel_high_precision_impl(name)
    assert impl.min_rows == 64
    why = impl.reason(spec, rows, (10, 3), None)
    assert why is not None and "below the 64-row floor" in why and f"rows={rows}" in why, why
    assert any(
        "kernel-three_term-high_precision" in n and "below the 64-row floor" in n for n in pl.notes
    ), pl.notes  # the logged fallback reason
    assert all(
        i.min_rows is None for i in gc.impls_for(name) if i.name.startswith("kernel-small-m")
    )  # the default rows keep their floor of 16


@pytest.mark.parametrize("name", HIGH_PRECISION_FLOOR_NAMES)
def test_high_precision_rows_at_the_floor_still_take_the_kernel_row(name, monkeypatch):
    import importlib

    plan_mod = importlib.import_module(
        "nvalchemi_models.models.chi._backends.cute.gemm.plan"
    )  # (the package attribute `plan` is the function)

    spec = _spec(name)
    impl = _kernel_high_precision_impl(name)
    monkeypatch.setattr(
        plan_mod, "kernel_usable", lambda *a, **k: True
    )  # the predicate part: no device on this runner
    for rows in (
        64,
        128,
    ):  # (this tiny test model has 4 heads, which the kernels' own head predicate rejects: only the FLOOR is asserted)
        why = impl.reason(spec, rows, (10, 3), None)
        assert why is None or "row floor" not in why, (rows, why)
    assert "below the 64-row floor" in impl.reason(spec, 48, (10, 3), None)


@pytest.mark.parametrize("rows", [16, 32, 48])
@pytest.mark.parametrize("name", HIGH_PRECISION_FLOOR_NAMES)
def test_high_precision_torch_row_below_the_floor_is_fp32_precise_and_tf32_free(name, rows):
    """The row that rows 16 / 32 / 48 now take is the high-precision-precise torch-high_precision (fp32 activations x the bf16-valued weights as a true fp32
    matmul, ``Ec32GemmPhases``): its error against the fp64 oracle is <= 5e-5 (normalised max) on every phase, and no TF32 path is on."""
    # what the optimized execution requires of its caller (require_fp32_matmul); a CUDA container image's TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 would
    # otherwise default TF32 on
    prev = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        _check_high_precision_torch_row_precise(name, rows)
    finally:
        torch.set_float32_matmul_precision(prev[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev[1], prev[2]


def _check_high_precision_torch_row_precise(name, rows):
    g = torch.Generator().manual_seed(40 + rows)
    spec = _spec(name)
    pk = _pack(spec, g)
    a, side = _inputs(spec, rows, g)
    if name in (
        "mlp_gate_up",
        "mlp_gate_up_backward",
        "attention_qkv_backward",
        "mlp_down_backward",
    ):
        side.setdefault("row_mask", (torch.arange(rows) % 7 != 0).to(torch.int32))
    pl = gc.plan(spec, rows, pk, "cpu", arch=None)
    assert pl.name == "torch-high_precision"
    outs = {k: torch.zeros(s.shape, dtype={"f32": torch.float32, "bf16": torch.bfloat16}[s.dtype]) for k, s in spec.io(rows).items()
            if s.role == "out" and k != "a_norm" and not (s.optional and k not in ("qk", "gu"))}  # fmt: skip
    gc.run(pl, a, pk, side, outs, torch.zeros(pl.ws_total, dtype=torch.uint8))
    ref = gc.reference(spec, a, pk, side)
    live = (side["row_mask"] != 0) if "row_mask" in side else torch.ones(rows, dtype=torch.bool)
    checked = 0
    for k in ("qkv", "y_attn", "h", "y_mlp", "dxn", "dh", "go", "gd", "dxn2", "dt_out", "gu", "qk"):
        if k in outs and k in ref:
            scale = ref[k][live].double().abs().max().clamp(min=1e-6)
            err = (outs[k][live].double() - ref[k][live].double()).abs().max() / scale
            assert err <= 5e-5, (name, rows, k, float(err))
            checked += 1
    assert checked > 0
    assert (
        not torch.backends.cuda.matmul.allow_tf32
    )  # still off after the run (no leak from the row)


def test_high_precision_torch_row_source_never_enables_tf32():
    import inspect

    from nvalchemi_models.models.chi._backends.cute.gemm import torch_rows as torch_phases

    src = inspect.getsource(torch_phases)
    assert "allow_tf32" not in src and "set_float32_matmul_precision" not in src


# ------------------------------------------------------------------------------------------------ arch eligibility (port phase 2)
def _native_rows_for(spec, rows, arch):
    from nvalchemi_models.models.chi._backends.cute.gemm.plan import impls_for

    return [
        i.name
        for i in impls_for(spec.name)
        if i.native and i.precision is spec.precision and i.reason(spec, rows, arch, None) is None
    ]


def _small_m_rows(spec, rows, arch):
    return [
        n
        for n in _native_rows_for(spec, rows, arch)
        if not n.startswith("kernel-large-m-high_precision")
    ]


def test_large_m_high_precision_rows_share_one_window_on_every_arch():
    """The high_precision mlp_down_backward large-M twins (Blackwell, sm90, sm80) carry the SAME window (routing is frozen: no per-arch crossover) and cover only mlp_down_backward."""
    from nvalchemi_models.models.chi._backends.cute.gemm.plan import impls_for
    from nvalchemi_models.models.chi._backends.cute.gemm.tables import (
        LARGE_M_HIGH_PRECISION_WINDOWS,
    )

    rows = {
        i.name: i
        for i in impls_for("mlp_down_backward")
        if i.name.startswith("kernel-large-m-high_precision")
    }
    assert set(rows) == {
        "kernel-large-m-high_precision",
        "kernel-large-m-high_precision-sm90",
        "kernel-large-m-high_precision-sm80",
    }
    assert len({tuple(sorted(i.windows.items())) for i in rows.values()}) == 1
    assert (
        rows["kernel-large-m-high_precision-sm80"].windows == LARGE_M_HIGH_PRECISION_WINDOWS
        and LARGE_M_HIGH_PRECISION_WINDOWS["mlp_down_backward"][0] == 2048
    )
    for name in (
        "attention_qkv",
        "attention_output",
        "mlp_gate_up",
        "attention_qkv_backward",
        "attention_output_backward",
        "mlp_gate_up_backward",
    ):
        assert all(not i.name.startswith("kernel-large-m-high_precision") for i in impls_for(name))


def test_sm90_fwd_rows_are_selected_by_arch_data_only():
    """Eligible on sm_90 for the default forward layer phases up to its gated rows,
    never on Blackwell (where the Blackwell row serves), and no native row on sm_90 for the phases it does not cover."""
    f4 = I.attention_qkv(P.BF16, 256, 8, 4, 8, scatter=False, want_save=True, dh=128)
    # mlp_down (the plain down GEMM):
    assert _native_rows_for(I.mlp_down(P.BF16, 256, 1024), 4096, (9, 0)) == [
        "kernel-small-m-fwd-sm90"
    ]
    assert _native_rows_for(I.mlp_down(P.BF16, 256, 1024), 4096, (8, 0)) == [
        "kernel-small-m-fwd-sm80"
    ]
    assert _native_rows_for(f4, 4096, (9, 0)) == ["kernel-small-m-fwd-sm90"]
    assert _native_rows_for(f4, 32768, (9, 0)) == [
        "kernel-small-m-fwd-sm90"
    ]  # served up to Blackwell's rows (131072)
    assert _native_rows_for(f4, 131072 + 16, (9, 0)) == []  # above the gated rows: the torch row
    assert _native_rows_for(f4, 4096, (10, 3)) == ["kernel-small-m-fwd"]
    assert _native_rows_for(f4, 4096, (8, 0)) == ["kernel-small-m-fwd-sm80"]
    b4 = I.attention_qkv_backward(P.BF16, 256, 8, 4, 8, dh=128)
    # the default backward B4-B7 on Hopper / Ampere: CuTe prologues + cuBLASLt; mlp_gate_up_backward on sm80 is one bf16 product (no longer the high_precision kernel)
    for b in (
        b4,
        I.attention_output_backward(P.BF16, 256, 8, 4, 8, dh=128),
        I.mlp_gate_up_backward(P.BF16, 256, 1024),
        I.mlp_down_backward(P.BF16, 256, 1024),
    ):
        assert _native_rows_for(b, 4096, (9, 0)) == ["cublaslt-bwd-sm90"], b.name
        assert _native_rows_for(b, 4096, (8, 0)) == ["cublaslt-bwd-sm80"], b.name
    f5 = I.attention_output(
        P.BF16, 256, 8, 4, 8, dh=128
    )  # o_dv: served by the in-CTA specialists (every attention_output row within 2x Blackwell)
    assert _native_rows_for(f5, 4096, (9, 0)) == ["kernel-small-m-fwd-sm90"]
    assert _native_rows_for(f5, 4096, (8, 0)) == ["kernel-small-m-fwd-sm80"]
    assert _native_rows_for(b4, 4096, (10, 3)) == ["kernel-small-m-bwd"]
    high_precision = I.attention_qkv(
        P.THREE_TERM, 256, 8, 4, 8, scatter=False, want_save=True, dh=128
    )
    assert _native_rows_for(high_precision, 4096, (9, 0)) == [
        "kernel-three_term-high_precision-sm90"
    ]  # the high_precision row is its own arch row: never the default one
    assert _native_rows_for(high_precision, 4096, (8, 0)) == [
        "kernel-three_term-high_precision-sm80"
    ]
    # high_precision bwd B4-B7: served on sm80, attention_qkv_backward / mlp_gate_up_backward / mlp_down_backward on sm90
    assert _native_rows_for(I.mlp_gate_up_backward(P.THREE_TERM, 256, 1024), 4096, (8, 0)) == [
        "kernel-three_term-high_precision-sm80"
    ]  # sm80 serves B4-B7 since the real-A100 speed A/B
    # mlp_down_backward at M >= 2048 is also the large-M twins' window. WHO SERVES IT: the large-M twin. ``register_gemm_impl(first=True)`` puts the LATER registration ahead, and the twins are
    # registered after ``kernel-three_term-high_precision``, so on an A100 at M = 4096 the row list is ['kernel-large-m-high_precision-sm80', 'kernel-three_term-high_precision-sm80'] and ``kernel-large-m-high_precision-sm80`` serves the call (where its bundle is
    # available; on a CPU node it is not, which is why this list is machine-dependent); the small-M row stays eligible behind it. That is the route the b117 install A/B and gates measured
    # (large-M vs the shipped route, real A100: 3.27x). The small-M row's eligibility is asserted here without the twins.
    assert _small_m_rows(I.mlp_down_backward(P.THREE_TERM, 256, 1024), 4096, (8, 0)) == [
        "kernel-three_term-high_precision-sm80"
    ]
    assert _small_m_rows(I.mlp_down_backward(P.THREE_TERM, 256, 1024), 4096, (9, 0)) == [
        "kernel-three_term-high_precision-sm90"
    ]


def test_sm90_high_precision_fwd_rows_are_selected_by_arch_data_only():
    high_precision = I.mlp_gate_up(P.THREE_TERM, 256, 1024)
    assert _native_rows_for(high_precision, 4096, (9, 0)) == [
        "kernel-three_term-high_precision-sm90"
    ]
    assert _native_rows_for(
        I.attention_output(P.THREE_TERM, 256, 8, 4, 8, dh=128), 4096, (9, 0)
    ) == ["kernel-three_term-high_precision-sm90"]  # attention_output / mlp_down served
    assert _native_rows_for(high_precision, 32768, (9, 0)) == [
        "kernel-three_term-high_precision-sm90"
    ]  # served up to the Blackwell rows (131072)
    assert _native_rows_for(high_precision, 131072 + 16, (9, 0)) == []
    assert _native_rows_for(high_precision, 4096, (10, 3)) == ["kernel-three_term-high_precision"]
    assert _native_rows_for(I.mlp_gate_up_backward(P.THREE_TERM, 256, 1024), 4096, (9, 0)) == [
        "kernel-three_term-high_precision-sm90"
    ]  # high_precision bwd, served
    assert _native_rows_for(
        I.attention_output_backward(P.THREE_TERM, 256, 8, 4, 8, dh=128), 4096, (9, 0)
    ) == [
        "kernel-three_term-high_precision-sm90"
    ]  # sm90 attention_output_backward: dead-head form included
    assert _native_rows_for(
        I.attention_output_backward(P.THREE_TERM, 256, 8, 4, 8, dh=128), 4096, (8, 0)
    ) == ["kernel-three_term-high_precision-sm80"]
    assert _native_rows_for(I.mlp_gate_up_backward(P.THREE_TERM, 256, 1024), 4096, (10, 3)) == [
        "kernel-three_term-high_precision"
    ]
    assert _native_rows_for(I.mlp_down(P.THREE_TERM, 256, 1024), 4096, (9, 0)) == [
        "kernel-three_term-high_precision-sm90"
    ]
    assert _native_rows_for(I.mlp_down(P.THREE_TERM, 256, 1024), 4096, (8, 0)) == [
        "kernel-three_term-high_precision-sm80"
    ]
    assert _native_rows_for(high_precision, 4096, (8, 0)) == [
        "kernel-three_term-high_precision-sm80"
    ]


def test_rows_kernels_are_bound_per_op_on_hopper_ampere(monkeypatch):
    """The rows row is registry data: Blackwell all-native, sm_90 / sm_80 PER-OP native (``SharedRows`` takes the kernel only for the ops the arch bundle carries, torch twin for the rest), so a torch-row plan binds the rows loader on every listed arch."""
    from nvalchemi_models.models.chi._backends.cute.gemm import runners

    seen = []
    orig = runners.FusedPhaseRunner.bind_native
    monkeypatch.setattr(
        runners.FusedPhaseRunner,
        "bind_native",
        lambda self, native: (seen.append(native), orig(self, native))[1],
    )
    spec = _spec("mlp_gate_up", P.BF16)
    pk = _pack(spec, torch.Generator().manual_seed(3))
    for arch, want in (((9, 0), True), ((8, 0), True), ((10, 3), True)):
        seen.clear()
        with contextlib.suppress(
            Exception
        ):  # the kernel row may not load on CPU; only the binding is asserted
            gc.plan(spec, 48, pk, "cpu", arch=arch, native=True, only="torch-default")
        assert seen and seen[-1] is want, (arch, seen)


def test_consecutive_cotangent_adapter_gathers_only_when_needed():
    from nvalchemi_models.models.chi._backends.cute.gemm import kernels as K

    seen = {}

    class E:
        name = "e"

        def run_qkv_norm_bwd(self, dq, dk, dv, dgq, dgk, *a, **k):
            seen["ok"] = K._consecutive(dq, dk, dv) and K._consecutive(dgq, dgk)

    w = K._ConsecutiveCotangent(E())
    big = torch.randn(3, 8, 16, 4)
    w.run_qkv_norm_bwd(
        big[0],
        big[1],
        big[2],
        torch.randn(16, 4),
        torch.randn(16, 4),
        None,
        None,
        None,
        None,
        8,
        1e-6,
        None,
    )
    assert seen["ok"]  # separate buffers: gathered into one
    w.run_qkv_norm_bwd(
        big[0, :4],
        big[1, :4],
        big[2, :4],
        torch.randn(2, 16, 4)[0],
        torch.randn(2, 16, 4)[1],
        None,
        None,
        None,
        None,
        4,
        1e-6,
        None,
    )
    assert seen["ok"]  # [:hq] slices of one storage: not consecutive, gathered


# ------------------------------------------------------------------------------------------------ the attention_qkv column window (kvg_window)
class _KvgEntries:
    """A stand-in bundle entries object with the fused attention_qkv entry (``p2``); ``window`` adds the column-window hook."""

    def __init__(self, window: bool | None):
        self.window = window
        if window is not None:
            self.qkv_window_ok = lambda m, k, n, device, scatter=False: window

    def run_qkv_norm(
        self, x, w, g_q, g_k, hq, eps, y, *, pdl=False, save=None, scatter=False, p2=None, y_col0=0
    ):
        raise AssertionError("not called")


def _kvg_f4_plan(scatter_dead: bool = False):
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._backends.cute.gemm import spec as I  # noqa: E741
    from nvalchemi_models.models.chi._backends.cute.gemm.spec import Precision

    hq = 4 if scatter_dead else 8
    spec = I.attention_qkv(
        Precision.THREE_TERM, 768, 8, 4, hq, scatter=scatter_dead, branch=False, dh=128
    )
    return SimpleNamespace(spec=spec, rows=4096)


@pytest.mark.parametrize("window", [None, False])
def test_kvg_window_is_off_without_the_bundle_hook(window):
    """An attention_qkv entries object without ``qkv_window_ok`` (the sm90 / sm80 ports) or refusing the shape: kvg_window 0, the copy path."""
    from nvalchemi_models.models.chi._backends.cute.gemm.runners import FusedPhaseRunner

    r = FusedPhaseRunner(_KvgEntries(window), native=True)
    assert r.kvg_window(_kvg_f4_plan(), torch.device("cpu")) == 0


def test_kvg_window_offset_with_the_hook_and_off_for_the_dead_head_scatter():
    from nvalchemi_models.models.chi._backends.cute.gemm.runners import FusedPhaseRunner

    r = FusedPhaseRunner(_KvgEntries(True), native=True)
    assert r.kvg_window(_kvg_f4_plan(), torch.device("cpu")) == 8 * 128 + 4 * 64  # H DH + GW
    assert r.kvg_window(_kvg_f4_plan(scatter_dead=True), torch.device("cpu")) == 0
    assert (
        FusedPhaseRunner(_KvgEntries(True), native=False).kvg_window(
            _kvg_f4_plan(), torch.device("cpu")
        )
        == 0
    )
