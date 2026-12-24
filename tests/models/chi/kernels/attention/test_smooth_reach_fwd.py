# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The smooth attention cutoff in the bf16 REACH list-attention forward ``list_attn_fwd_bf16``."""

from __future__ import annotations

import ast
import math
import random
import re

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as registry
from nvalchemi_models.models.chi._kernels._layout import op_dir
from nvalchemi_models.models.chi._layers.attention import cutoff as cm
from tests.models.chi.kernels.attention.test_smooth_cutoff import _dsl_cap_mirror, _dsl_taper_mirror

NAME = "list_attention_forward"
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def _src(fn: str = "list_fwd_general.py") -> str:
    return (registry.BUNDLES / "sm100" / NAME / fn).read_text()


def _fn_src(name: str) -> str:
    """The source of a module-level function / ``_Attn`` method of ``list_fwd_general.py``."""
    src = _src()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------ capability / guard
def test_bundle_is_a_gated_smooth_route(monkeypatch):
    """Implemented (source scan) and gated: a smooth route."""
    from tests.models.chi.smooth_cutoff_strip import bundle_implements_smooth

    assert (
        NAME in cm.CUTOFF_BUNDLES
        and NAME not in cm.SMOOTH_UNPORTED_BUNDLES
        and bundle_implements_smooth(NAME)
    )


def _guard():
    """``smooth_only_check`` of ``list_fwd_general.py`` extracted from the source (the module needs the DSL to import)."""
    tree = ast.parse(_src())
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "smooth_only_check"
    ]
    nodes += [
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_SMOOTH_ONLY_OK"
    ]
    assert len(nodes) == 2
    ns: dict = {}
    exec(compile(ast.Module(nodes[::-1], []), "list_fwd_general.py", "exec"), ns)  # noqa: S102  exec of repo source / canary the test builds
    return ns


def test_run_guard_passes_and_caches_the_smooth_cutoff():
    ns = _guard()
    ns["smooth_only_check"]()
    assert ns["_SMOOTH_ONLY_OK"] == {"smooth": True}
    ns["smooth_only_check"]()  # cached


def test_every_host_entry_calls_the_guard():
    """``run`` (the only host entry: kernel.py's ``run`` forwards to it; the variable-head modules re-exec the file, so
    every geometry runs its own check) refuses before any work."""
    tree = ast.parse(_src())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    assert ast.unparse(run.body[0]) == "smooth_only_check()"
    assert [ast.unparse(d) for d in run.decorator_list] == ["_varhead_entry"]
    assert "from list_fwd_general import run as _run" in _src("kernel.py")
    # the guard reads the modes through the setters' modules, never the process environment
    assert "environ" not in _src() and "environ" not in _fn_src("smooth_only_check")


def test_smooth_only_no_hard_variant():
    src = _src()
    assert re.search(r"^ATTN_CUTOFF_SMOOTH = True$", src, re.MULTILINE)
    # no mode switch: no import-time mode read, no const_expr / host branch on the mode
    assert (
        "_CM_MODE" not in src
        and "const_expr(ATTN_CUTOFF_SMOOTH)" not in src
        and "if ATTN_CUTOFF_SMOOTH" not in src
    )
    for hard in (  # the download's hard-only expressions
        "lw = xlog + sgate\n",
        "lga_sx, lgb_sx = cute.arch.add_packed_f32x2((s2p_sx[0], s2p_sx[1]), (bv_sx[0], bv_sx[1]))",
        "lga_sx, lgb_sx = cute.arch.add_packed_f32x2((s2p_sx[0], s2p_sx[1]), (bva, bvb))",
        "bt_sx.store(s2p_sx.load())",
        'prm = _flat(params, "params", f32)',
        "    return b0, b1\n",
        "wsc = torch.empty(1",
    ):
        assert hard not in src, hard
    # kernel.py evaluates no envelope (the scan of cutoff_mode.bundle_implements needs no flag there)
    assert "env" not in _src("kernel.py")


def test_helper_sources():
    src = _src()
    # f3a dropped the unused scalar helpers cut_taper / cut_cap_l2 and keeps the packed ones
    assert (
        src.count("def cut_cap(x):") == 1
        and src.count("def cut_cap2(x2):") == 1
        and src.count("def cut_taper2(sq, ta, tb):") == 1
    )
    assert (
        "return Float32(1.0) - (u * u) * q" in src
    )  # the cubic taper 1 - u^2 (3 - 2 u) of cut_taper2
    assert "_CM_KNEE = 8.0" in src and "_CM_W = 2.0" in src and "CM_DELTA_IDX = 8" in src
    assert "def cm_swz(rr, c):" in src
    tree = ast.parse(src)
    jitted = {
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and any("jit" in ast.unparse(d) for d in n.decorator_list)
    }
    for h in (
        "cut_taper2",
        "cut_taper2x2",
        "cut_cap",
        "cut_cap2",
        "cm_swz",
        "cm_tptr",
        "_dense_bias2x2",
        "_dense_bias2x2c",
    ):
        assert h in jitted, h


def test_params_tail_is_graph_capture_safe(monkeypatch):
    """No host -> device write per call, cached (device, delta) tail
    outside capture, a single device-side cat on a hit during capture, an uncached fill on a miss."""
    node = next(
        n
        for n in ast.parse(_src()).body
        if isinstance(n, ast.FunctionDef) and n.name == "cm_params_tail"
    )
    ref = (
        op_dir(registry.CUTE_SPECS["list_attention_forward_high_precision"].subdir, "sm100")
        / "kernel.py"
    ).read_text()
    ref_node = next(
        n
        for n in ast.parse(ref).body
        if isinstance(n, ast.FunctionDef) and n.name == "cm_params_tail"
    )
    assert ast.dump(node) == ast.dump(ref_node)  # a verbatim copy
    for helper in ("_cm_capturing",):
        a = next(
            n for n in ast.parse(_src()).body if isinstance(n, ast.FunctionDef) and n.name == helper
        )
        b = next(
            n for n in ast.parse(ref).body if isinstance(n, ast.FunctionDef) and n.name == helper
        )
        assert ast.dump(a) == ast.dump(b)
    capturing = {"on": False}
    ns = {
        "torch": torch,
        "_cutoff_delta": lambda: float(cm.attn_cutoff_delta()),
        "_CM_TAILS": {},
        "_cm_capturing": lambda t: capturing["on"],
    }
    exec(compile(ast.Module([node], []), "list_fwd_general.py", "exec"), ns)  # noqa: S102  exec of repo source / canary the test builds
    tail_fn = ns["cm_params_tail"]
    prm = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    want = torch.cat((prm.reshape(-1), torch.tensor([0.5] + [0.0] * 7)))
    capturing["on"] = True
    assert torch.equal(tail_fn(prm), want) and not ns["_CM_TAILS"]
    capturing["on"] = False
    assert torch.equal(tail_fn(prm), want) and len(ns["_CM_TAILS"]) == 1
    capturing["on"] = True
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **k: (_ for _ in ()).throw(AssertionError("allocated a tail"))
    )
    assert torch.equal(tail_fn(prm), want)
    monkeypatch.undo()
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.25)
    out = tail_fn(prm)
    assert float(out[8]) == 0.25 and torch.equal(out[:8], prm.reshape(-1))


# ------------------------------------------------------------------------------------------------ helper formulas
@pytest.mark.parametrize("delta", [0.5, 0.25])
def test_helper_mirrors_match_the_contract(delta):
    d = torch.linspace(0.0, 7.0, 7001, dtype=torch.float32)
    t, _ = _dsl_taper_mirror(d, torch.tensor(5.0), delta)
    assert float((t.double() - cm.taper(d.double(), 5.0, delta)).abs().max()) < 1e-6
    # the dense taper from the SCALED squared distance (d2 = (d / c1)^2, d = d2 rsqrt(d2) c1; d2 = 0 -> d = 0)
    for c1v in (5.0, 9.0, 12.0):
        c1 = torch.tensor(c1v)
        dd = torch.linspace(0.0, c1v + 1.0, 8001, dtype=torch.float32)
        d2 = (dd / c1) ** 2
        r = torch.where(d2 > 0, d2 * torch.rsqrt(d2), torch.zeros_like(d2))
        td, _ = _dsl_taper_mirror(r * c1, c1, delta)
        assert float((td.double() - cm.taper(dd.double(), c1v, delta)).abs().max()) < 4e-6 / delta
        assert (
            float(td[dd >= c1v].abs().max()) == 0.0
        )  # at / beyond c1: exactly 0 (the -1e4 mask is z)
    # the log2-unit cap (cut_cap_l2) and the natural one (cut_cap)
    x = torch.linspace(-120, 120, 24001, dtype=torch.float32)
    y, _ = _dsl_cap_mirror(x)
    assert float((y.double() - cm.logit_cap(x.double())).abs().max()) < 4e-6
    y2, _ = _dsl_cap_mirror((x * LOG2E) * LN2)
    assert float(((y2 * LOG2E).double() - LOG2E * cm.logit_cap(x.double())).abs().max()) < 1e-5


# ------------------------------------------------------------------------------------------------ smem / workspace
def test_workspace_budget():
    """The T plane is one fp32 per image slot (head-independent; wx twice the hard size), counted in IMG_BYTES so the
    pass split keeps the per-atom workspace budget; the first-pass slot count is unchanged at HL = 12."""
    ns: dict = {}
    for HL in (4, 8, 12, 16, 20, 24):
        for cmp_ in (True, False):
            TMAX, UCAP, TI_W, TM = (128 if cmp_ else 32), (4096 if cmp_ else 16), 12, 64
            UA_W = 4096 + 2048 + 4096 // 32 + 8
            row = (
                4
                + 2 * (TMAX + 1)
                + 4 * UCAP // TM
                + 4 * TI_W // TM
                + 64
                + (4 * UA_W // TM if cmp_ else 0)
            )
            sp = []
            for extra in (0, 4):
                img = 4 + 4 + 4 + 16 + 6 * HL + (4 if cmp_ else 0) + extra
                base = max(16, ((15487 - row) // img) // 8 * 8)
                sp.append(max(128 if HL == 12 else 16, base - (16 if HL == 12 else 0)))
            ns[(HL, cmp_)] = sp
            assert sp[1] >= 16 and sp[0] - sp[1] <= 16
    assert ns[(12, True)] == [128, 128]


# ------------------------------------------------------------------------------------------------ algorithm emulation
def _taper(d, c, dl):
    u = min(max((d - c) / dl + 1.0, 0.0), 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


def _cap(x):
    return x if abs(x) <= 8.0 else math.copysign(8.0 + 2.0 * math.tanh((abs(x) - 8.0) / 2.0), x)


def _gate_row(js, lws, tks, rng):
    """One row through the reach gates (``_gate_rows_hn`` / ``_gate_full_smem_kernel``): passes of 8 lanes, head flags,
    ``single`` / ``gsingle``, a Hillis-Steele segmented scan (sum of 2^(lw log2 e), max of t) by shuffle_up, the pass
    carry from lane 7 (reset after an all-single pass); then, for a non-monotone row, the fallback (first occurrence
    of each column, sum / max over every image of it). Returns the per-slot records {k: (lp, T)} where lp is not NaN
    (the slots the attention stages). Lanes past the list keep a stale column (``rng``) with weight 0 / taper 0."""
    cnt = len(js)
    lp = [float("nan")] * cnt
    tt = [None] * cnt
    cj, cw, ct = -1, 0.0, 0.0
    for p in range((cnt + 7) // 8):
        ks = [8 * p + s for s in range(8)]
        j = [js[k] if k < cnt else rng.randrange(0, 64) for k in ks]
        w = [2.0 ** (lws[k] * LOG2E) if k < cnt else 0.0 for k in ks]
        t = [tks[k] if k < cnt else 0.0 for k in ks]
        hd = [1 if (j[s] != (j[s - 1] if s else cj)) else 0 for s in range(8)]
        nxt = [
            j[s + 1] if s < 7 else (js[ks[7] + 1] if ks[7] + 1 < cnt else rng.randrange(0, 64))
            for s in range(8)
        ]
        rend = [(ks[s] == cnt - 1) or (nxt[s] != j[s]) for s in range(8)]
        scond = [(ks[s] >= cnt) or (hd[s] and rend[s]) for s in range(8)]
        if all(scond):  # single (one row group per emulated warp: gsingle == single)
            for s, k in enumerate(ks):
                if k < cnt:
                    lp[k], tt[k] = lws[k] * LOG2E, t[s]
            cw, ct = 0.0, 0.0
        else:
            sv, ts, h = list(w), list(t), list(hd)
            o = 1
            while o < 8:
                psv, pts, ph = list(sv), list(ts), list(h)
                for s in range(8):
                    if s >= o:
                        if ph[s] == 0:
                            sv[s] = psv[s] + psv[s - o]
                            ts[s] = max(pts[s], pts[s - o])
                        h[s] = ph[s] | ph[s - o]
                o *= 2
            for s in range(8):
                if h[s] == 0:
                    sv[s] += cw
                    ts[s] = max(ts[s], ct)
            for s, k in enumerate(ks):
                if k < cnt:
                    lp[k] = math.log2(sv[s]) if rend[s] else float("nan")
                    if rend[s]:
                        tt[k] = ts[s]
            cw, ct = sv[7], ts[7]
        cj = j[7]
    if any(
        js[k] < js[k - 1] for k in range(1, cnt)
    ):  # non-monotone: the fallback rewrites every record
        for k in range(cnt):
            first = all(js[k2] != js[k] for k2 in range(k))
            lp[k] = (
                math.log2(sum(2.0 ** (lws[k2] * LOG2E) for k2 in range(cnt) if js[k2] == js[k]))
                if first
                else math.nan
            )
            if first:
                tt[k] = max(tks[k2] for k2 in range(cnt) if js[k2] == js[k])
    return {k: (lp[k], tt[k]) for k in range(cnt) if lp[k] == lp[k]}


@pytest.mark.parametrize("monotone", [True, False])
@pytest.mark.parametrize("delta", [0.5, 0.25])
def test_kernel_algorithm_matches_the_contract(monotone, delta):
    """One list row in fp64 through the kernels' steps: gate (lw = m (1 - env) + t s, the segmented scans or the
    fallback), staging (the record slot's bias and T at the pair's column), score site in log2 units with the floor,
    softmax, stored score written back to every image of the pair + D-pass image probabilities -- against the contract
    evaluated pair by pair: z = T cap(x) + log max(sum w, e^m), p_L = softmax_pair w_L / sum w."""
    rng = random.Random(int(delta * 100) + 7 * monotone)
    c0, m = 6.0, -23.0
    hit = {"floor": 0, "ramp": 0, "knee": 0}
    for _trial in range(40):
        ncol = rng.randrange(3, 40)
        js, ds = [], []
        for jcol in sorted(rng.sample(range(64), ncol)):
            for _ in range(rng.choice((1, 1, 2, 3, 5, 9))):
                js.append(jcol)
                ds.append(
                    rng.choice((rng.uniform(0.5, c0 - delta), rng.uniform(c0 - delta, c0 - 1e-6)))
                )
        if not monotone:  # images in any order (e.g. a window builder's): the fallback path
            perm = list(range(len(js)))
            rng.shuffle(perm)
            js, ds = [js[i] for i in perm], [ds[i] for i in perm]
        cnt = len(js)
        env = [0.5 * (1 + math.cos(math.pi * d / c0)) for d in ds]  # any envelope in (0, 1]
        s = [rng.uniform(-10, 10) for _ in range(cnt)]
        tk = [_taper(d, c0, delta) for d in ds]
        lw = [m * (1 - e) + t * sv for e, t, sv in zip(env, tk, s)]
        rec = _gate_row(js, lw, tk, rng)
        cols = sorted(set(js))
        x = {jc: rng.choice((rng.uniform(-6, 6), rng.uniform(-100, 100))) for jc in cols}
        # direct contract
        W = {jc: sum(math.exp(lw[k]) for k in range(cnt) if js[k] == jc) for jc in cols}
        T = {jc: max(tk[k] for k in range(cnt) if js[k] == jc) for jc in cols}
        z = {jc: T[jc] * _cap(x[jc]) + math.log(max(W[jc], math.exp(m))) for jc in cols}
        lse = math.log(sum(math.exp(v) for v in z.values()))
        p_img = [math.exp(z[js[k]] - lse) * math.exp(lw[k]) / W[js[k]] for k in range(cnt)]
        # one record per pair (the staging writes the pair's bias / T to its column exactly once)
        assert sorted(js[k] for k in rec) == cols
        # kernel: staging -> score site (log2 units) -> stored score at the column -> every image of it
        z2, st2 = {}, {}
        m2 = m * LOG2E
        for k, (b2, t2) in rec.items():
            jc = js[k]
            assert t2 == T[jc]  # max: exact
            assert math.isclose(b2, math.log2(W[jc]), rel_tol=1e-12, abs_tol=1e-12)
            x2 = x[jc] * LOG2E
            zc = t2 * (LOG2E * _cap(x2 * LN2))
            bf = max(b2, m2)
            z2[jc] = zc + bf
            st2[jc] = zc + (bf - b2)
            hit["floor"] += b2 < m2
            hit["ramp"] += t2 < 1.0
            hit["knee"] += abs(x[jc]) > 8
        mx = max(z2.values())
        lse_k = (mx + math.log2(sum(2.0 ** (v - mx) for v in z2.values()))) * LN2
        assert math.isclose(lse_k, lse, rel_tol=1e-12, abs_tol=1e-12)
        for k in range(cnt):
            pk = math.exp(st2[js[k]] * LN2 + lw[k] - lse_k)  # _dpair_row: z = score ln 2 + lw - lse
            assert math.isclose(pk, p_img[k], rel_tol=1e-9, abs_tol=1e-300)
    assert all(v > 0 for v in hit.values()), hit


def test_dense_score_matches_the_contract():
    """The dense site in log2 units: z2 = t cap(x) log2 e + m1 (1 - env) log2 e inside c1 (bias from the bundle's
    scaled-distance envelope), HARD log2 e beyond (t = 0 there), -inf across samples -- the contract times log2 e."""
    c1, alpha, beta, m1, dl = 9.0, 2.0, 3.0, -23.0, 0.5
    rng = random.Random(3)
    for _ in range(2000):
        d = rng.uniform(0.0, c1 + 1.0)
        x = rng.uniform(-100, 100)
        d2 = (d / c1) ** 2
        xx = min(d2, 1.0)
        en = (1.0 - xx ** (alpha / 2.0)) ** beta if xx < 1.0 else 0.0
        b = (en * (-m1) + m1) * LOG2E if en > 0 else -1.0e4 * LOG2E
        r = d2 * d2**-0.5 if d2 > 0 else 0.0
        t = _taper(r * c1, c1, dl)
        z2 = t * (LOG2E * _cap(x * LOG2E * LN2)) + b
        want = (
            (_taper(d, c1, dl) * _cap(x) + m1 * (1 - (1 - (d / c1) ** alpha) ** beta))
            if d < c1
            else -1.0e4
        )
        assert math.isclose(z2 * LN2, want, rel_tol=1e-12, abs_tol=1e-9)
