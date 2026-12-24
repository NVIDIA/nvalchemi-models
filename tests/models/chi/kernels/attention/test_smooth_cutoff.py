# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The smooth attention cutoff contract."""

from __future__ import annotations

import ast
import math
import re
import sys

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as registry
from nvalchemi_models.models.chi._kernels._layout import op_dir
from nvalchemi_models.models.chi._layers.attention import cutoff as cm
from nvalchemi_models.models.chi._layers.attention import gate_clamp as gc
from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod
from tests.models.chi._arch import skip_unless_kernel_tree
from tests.models.chi._src_text import code_only, contains
from tests.models.chi.smooth_cutoff_strip import bundle_implements_smooth

FWD, BWD = "list_attention_forward_high_precision", "list_attention_backward_high_precision"


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(
        cm, "_DELTA", cm.DEFAULT_DELTA
    )  # the process taper width, restored on teardown
    yield
    monkeypatch.undo()


@pytest.fixture
def fp64_ref(monkeypatch):
    monkeypatch.setattr(ref_mod, "_ROUND_BF16", False)


# ------------------------------------------------------------------------------------------------ configuration
def test_runtime_delta(monkeypatch):
    assert cm.attn_cutoff_mode() == "smooth" and cm.attn_cutoff_delta() == 0.5
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.25)
    assert cm.attn_cutoff_delta() == 0.25
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            cm.set_attn_cutoff_delta(bad)
    assert (
        cm.set_attn_cutoff_delta(0.3) == 0.3 and cm.attn_cutoff_delta() == 0.3
    )  # runtime: always settable


# ------------------------------------------------------------------------------------------------ taper / cap math
@pytest.mark.parametrize("delta", [0.5, 0.25])
def test_taper_values_and_derivatives(delta):
    c = 5.0
    d = torch.linspace(4.0, 5.5, 3001, dtype=torch.float64, requires_grad=True)
    t = cm.taper(d, c, delta)
    (g,) = torch.autograd.grad(t.sum(), d, create_graph=True)
    (g2,) = torch.autograd.grad(g.sum(), d)
    dd, t = d.detach(), t.detach()
    assert (
        float((t[dd <= c - delta] - 1.0).abs().max()) == 0.0
        and float(t[dd >= c].abs().max()) == 0.0
    )
    torch.testing.assert_close(g.detach(), cm.taper_grad(dd, c, delta), rtol=1e-12, atol=1e-12)
    inside = (dd > c - delta + 1e-9) & (dd < c - 1e-9)
    torch.testing.assert_close(
        g2[inside], cm.taper_grad2(dd, c, delta)[inside], rtol=1e-12, atol=1e-12
    )
    x = torch.tensor([c - 0.9 * delta, c - 0.5 * delta, c - 0.1 * delta], dtype=torch.float64)
    h = 1e-6
    fd = (cm.taper(x + h, c, delta) - cm.taper(x - h, c, delta)) / (2 * h)
    torch.testing.assert_close(fd, cm.taper_grad(x, c, delta), rtol=1e-7, atol=1e-7)
    ends = torch.tensor([c - delta, c], dtype=torch.float64)
    assert float(cm.taper_grad(ends, c, delta).abs().max()) == 0.0  # C1
    cc = torch.tensor(c, dtype=torch.float64, requires_grad=True)
    (gcut,) = torch.autograd.grad(cm.taper(x, cc, delta).sum(), cc)
    assert math.isclose(float(gcut), -float(cm.taper_grad(x, c, delta).sum()), rel_tol=1e-12)


def test_cap_values_and_derivatives():
    x = torch.linspace(-60, 60, 12001, dtype=torch.float64, requires_grad=True)
    y = cm.logit_cap(x)
    (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (g2,) = torch.autograd.grad(g.sum(), x)
    xd, y = x.detach(), y.detach()
    assert float(y.abs().max()) <= cm.CAP_LIMIT  # tanh rounds to 1 in fp64 far out
    assert torch.equal(y[xd.abs() <= 8], xd[xd.abs() <= 8])
    torch.testing.assert_close(g.detach(), cm.logit_cap_grad(xd), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(g2, cm.logit_cap_grad2(xd), rtol=1e-12, atol=1e-14)
    k = torch.tensor([8.0, -8.0], dtype=torch.float64)  # C2 at the knee
    for e in (1e-7, -1e-7):
        torch.testing.assert_close(
            cm.logit_cap_grad(k + e), torch.ones(2, dtype=torch.float64), rtol=0, atol=1e-12
        )
        assert float(cm.logit_cap_grad2(k + e).abs().max()) < 1e-6


# ------------------------------------------------------------------------------------------------ reference
def _inputs(system="molecule", seed=3, m=-6.0, qk_gain=3.0, **kw):
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs(system, seed=seed, **kw)
    x["params"] = torch.tensor(
        [[5.0, 2.0, 3.0, m], [9.0, 2.0, 3.0, m]], dtype=torch.float64
    ).requires_grad_(True)
    with torch.no_grad():  # scores past the cap knee (|scale q.k| up to ~30)
        x["q"] = (x["q"].detach() * qk_gain).requires_grad_(True)
        x["k"] = (x["k"].detach() * qk_gain).requires_grad_(True)
    return x


def _independent(x, delta: float):
    """An independent fp64 evaluation, row by row and PAIR by pair (a dict over the row's in-window images): ``(o,
    D (.., 19), lse)``. Envelope, taper, cap, the pair sums / floor / min distance and both softmaxes are written out
    here; only the gate basis and the monomials (untouched by the contract) come from the reference module."""
    q, k, v = x["q"], x["k"], x["v"]
    disp_all, dist_all, col_all = x["nbr_disp"], x["nbr_dist"], x["nbr_col"]
    gq, gk, pos, amask, sid, prm, hm = (
        x["gq"],
        x["gk"],
        x["pos"],
        x["amask"],
        x["sid"],
        x["params"],
        x["head_mask"],
    )
    scale, lc, cub = float(x["scale"]), float(x["list_cutoff"]), float(x["dv_cubic_scale"])
    P, H, N, DH = q.shape
    HL = gq.shape[2]
    dl = float(delta)

    def env(d, c, a, b):
        xx = d / c
        inside = xx < 1.0
        xs = torch.where(inside, xx, torch.zeros_like(xx)).clamp_min(1e-300)
        return torch.where(inside, (1.0 - xs**a).clamp_min(0.0) ** b, torch.zeros_like(d))

    def tap(d, c):
        u = torch.minimum(
            torch.maximum((d - (c - dl)) / dl, torch.zeros_like(d)), torch.ones_like(d)
        )
        return 1.0 - (3.0 * u**2 - 2.0 * u**3)

    def cap(s):
        a = s.abs()
        return torch.where(a <= 8.0, s, torch.sign(s) * (8.0 + 2.0 * torch.tanh((a - 8.0) / 2.0)))

    outs, Ds, lses = [], [], []
    for b in range(P):
        o_rows, D_rows, l_rows = [], [], []
        for i in range(N):
            o_i = [torch.zeros(DH, dtype=torch.float64) for _ in range(H)]
            D_i = [torch.zeros(19, dtype=torch.float64) for _ in range(HL)]
            l_i = [torch.zeros((), dtype=torch.float64) for _ in range(H)]
            dist = dist_all[b, i]
            live = (dist < 2.0 * lc) & (dist > 0)
            idx = torch.nonzero(live | (dist == 0)).flatten()
            if idx.numel():
                disp = disp_all[b, i, idx]
                lv = live[idx]
                safe = torch.where(lv[:, None], disp, torch.ones_like(disp))
                d = torch.where(lv, safe.norm(dim=-1), dist[idx].detach())
                e = env(d, prm[0, 0], prm[0, 1], prm[0, 2])
                keep = e > 0
                if bool(keep.any()):
                    idk = idx[keep]
                    d, e, disp, lvk = d[keep], e[keep], disp[keep], lv[keep]
                    dg = torch.where(lvk[:, None], disp, disp.detach())
                    phi = ref_mod._gate_basis(d, dg, lc, lvk)
                    cols = col_all[b, i, idk].long()
                    f19 = ref_mod._monomials(-dg, cub)
                    t_img = tap(d, prm[0, 0])
                    groups: dict[int, list[int]] = {}
                    for s_, j in enumerate(cols.tolist()):
                        groups.setdefault(j, []).append(s_)
                    for h in range(HL):
                        sgate = gc.gate_saturate(
                            torch.einsum("b,cb,cb->c", gq[b, i, h], gk[b, cols, h], phi)
                        )
                        ell = prm[0, 3] * (1.0 - e) + t_img * sgate
                        zs, vs, fs = [], [], []
                        for j, ss in groups.items():
                            ss_t = torch.tensor(ss)
                            w = torch.exp(ell[ss_t])
                            den = w.sum()
                            bj = torch.log(torch.maximum(den, torch.exp(prm[0, 3])))
                            Tj = tap(
                                d[ss_t].amin(), prm[0, 0]
                            )  # amin: ties share the gradient evenly
                            xj = scale * (k[b, h, j] @ q[b, h, i])
                            zs.append(Tj * cap(xj) + bj)
                            vs.append(v[b, h, j])
                            fs.append((w / den) @ f19[ss_t])
                        z = torch.stack(zs)
                        p = torch.softmax(z, 0)
                        o_i[h] = p @ torch.stack(vs)
                        D_i[h] = p @ torch.stack(fs)
                        l_i[h] = torch.logsumexp(z, 0)
            if int(amask[b, i]) and int(sid[b, i]) >= 0:
                js = torch.nonzero((amask[b] > 0) & (sid[b] == sid[b, i])).flatten()
                dv_ = pos[b, i] - pos[b, js]
                d2 = (dv_ * dv_).sum(-1)
                nz = d2.detach() > 1e-12
                d = torch.where(nz, d2.clamp_min(1e-12).sqrt(), torch.zeros_like(d2))
                e = env(d, prm[1, 0], prm[1, 1], prm[1, 2])
                bias = torch.where(e > 0, prm[1, 3] * (1.0 - e), torch.full_like(e, -1.0e4))
                for h in range(HL, H):
                    xs_ = scale * (k[b, h, js] @ q[b, h, i])
                    lg = (
                        torch.where(e > 0, tap(d, prm[1, 0]), torch.zeros_like(d)) * cap(xs_) + bias
                    )
                    u = torch.softmax(lg, 0)
                    o_i[h] = u @ v[b, h, js]
                    l_i[h] = torch.logsumexp(lg, 0)
            o_rows.append(torch.stack(o_i) * hm[b, i].double()[:, None])
            D_rows.append(torch.stack(D_i) * hm[b, i, :HL].double()[:, None])
            l_rows.append(torch.stack(l_i) * hm[b, i].double())
        outs.append(torch.stack(o_rows))
        Ds.append(torch.stack(D_rows))
        lses.append(torch.stack(l_rows).T)
    return torch.stack(outs), torch.stack(Ds), torch.stack(lses)


_GRAD_KEYS = ("q", "k", "v", "gq", "gk", "nbr_disp", "pos", "params")


def _loss_grads(fn, x):
    o, D, lse = fn(x)
    g = torch.Generator().manual_seed(11)
    loss = (
        (o * torch.randn(o.shape, generator=g, dtype=o.dtype)).sum()
        + (D[..., :19] * torch.randn(D[..., :19].shape, generator=g, dtype=D.dtype)).sum()
        + (lse * torch.randn(lse.shape, generator=g, dtype=lse.dtype)).sum()
    )
    grads = torch.autograd.grad(loss, [x[n] for n in _GRAD_KEYS], allow_unused=True)
    return (o.detach(), D[..., :19].detach(), lse.detach()), dict(zip(_GRAD_KEYS, grads))


CASES = [
    (0.5, -6.0),
    (0.25, -6.0),
    (0.5, -23.0),  # the model's m: the e^m floor binds on near-cutoff pairs
    (2.5, -23.0),  # a wide ramp: most images and dense pairs tapered
]


@pytest.mark.parametrize(("delta", "m"), CASES)
@pytest.mark.parametrize("system", ["molecule", "crystal"])
def test_reference_matches_independent_fp64(fp64_ref, delta, m, system):
    x = _inputs(system, m=m, packs=[[12], [7, 8]], n_pad=16)

    def ref(xx):
        return ref_mod.rect_list_attention_reference(*xx.values(), delta=delta)

    (o, D, lse), g = _loss_grads(ref, x)
    (o2, D2, lse2), g2 = _loss_grads(lambda xx: _independent(xx, delta), x)
    torch.testing.assert_close(o, o2, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(D, D2, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(lse, lse2, rtol=1e-10, atol=1e-11)
    for n in _GRAD_KEYS:
        a, b = g[n], g2[n]
        if a is None or b is None:
            assert (a is None or float(a.abs().max()) == 0.0) and (
                b is None or float(b.abs().max()) == 0.0
            ), n
            continue
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10, msg=lambda msg, n=n: f"{n}: {msg}")


def test_fixture_exercises_the_contract(fp64_ref):
    """The cases above reach every branch: scores past the cap knee, images and dense pairs inside the ramp, pairs
    with several images (crystal), and the e^m floor binding at m = -23."""
    x = _inputs("crystal", m=-23.0, packs=[[12], [7, 8]], n_pad=16)
    q, k = x["q"].detach(), x["k"].detach()
    xs = torch.einsum("phid,phjd->phij", q, k) * float(x["scale"])
    assert float(xs.abs().max()) > 12.0
    d = x["nbr_dist"]
    assert int(((d > 4.5) & (d < 5.0)).sum()) > 10
    col = x["nbr_col"]
    multi = 0
    for b in range(col.shape[0]):
        for i in range(col.shape[1]):
            c = col[b, i][(d[b, i] > 0) & (d[b, i] < 5.0)]
            multi += int(c.numel() - torch.unique(c).numel())
    assert multi > 0
    xm = _inputs("molecule", m=-23.0, packs=[[12], [7, 8]], n_pad=16)
    pos = xm["pos"].detach()
    dd = torch.cdist(pos[0, :12], pos[0, :12])
    assert int(((dd > 6.5) & (dd < 9.0)).sum()) > 0  # dense pairs in the wide ramp


def test_delta_is_the_callers_never_the_process_one(fp64_ref):
    """The reference takes the calling model's taper width (required): the process width the kernels run under does not reach it."""
    import inspect

    assert (
        inspect.signature(ref_mod.rect_list_attention_reference).parameters["delta"].default
        is inspect.Parameter.empty
    )
    x = _inputs("molecule", packs=[[12], [7, 8]], n_pad=16)
    args = list(x.values())
    b = ref_mod.rect_list_attention_reference(*args, delta=0.25)
    c = ref_mod.rect_list_attention_reference(*args, delta=0.5)
    cm.set_attn_cutoff_delta(0.25)
    c2 = ref_mod.rect_list_attention_reference(*args, delta=0.5)
    assert all(torch.equal(t1, t2) for t1, t2 in zip(c, c2)) and not torch.equal(b[0], c[0])


# ------------------------------------------------------------------------------------------------ continuity
def _pair_system(r: float, dense: bool, m: float):
    """One molecule pack: atom 0 at the origin, atom 1 at distance r on a fixed direction, atom 2 off axis; q of row 0
    aligned with k of column 1 (score ~6, inside the cap knee), image lists at the 6 A list cutoff; dense heads live
    only when ``dense``."""
    from nvalchemi_models.models.chi._geometry.list_images import (
        lattice_neighbors_dense,
    )
    from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr

    n_pad, h, hl, dh = 8, 4, 2, 8
    g = torch.Generator().manual_seed(7)
    pos = torch.zeros(1, n_pad, 3, dtype=torch.float64)
    u = torch.tensor([0.48, 0.6, 0.64], dtype=torch.float64)
    pos[0, 1] = r * u / u.norm()
    pos[0, 2] = torch.tensor([1.3, -2.1, 0.4], dtype=torch.float64)
    amask = torch.zeros(1, n_pad, dtype=torch.int32)
    amask[0, :3] = 1
    sid = torch.full((1, n_pad), -1, dtype=torch.int32)
    sid[0, :3] = 0
    cell = torch.eye(3, dtype=torch.float64).expand(1, n_pad, 3, 3).clone() * 100.0
    inv = torch.linalg.inv(cell)
    pbc = torch.zeros(1, n_pad, 3, dtype=torch.float64)
    disp, dist, col, _cnt = lattice_neighbors_dense(
        pos, cell, inv, pbc, amask, sid, capacity=8, cutoff=6.0
    )
    hm = amask.unsqueeze(-1).expand(1, n_pad, h).to(torch.float32).clone()
    if not dense:
        hm[:, :, hl:] = 0.0

    def r_(*s, std=1.0):
        return torch.randn(*s, generator=g, dtype=torch.float64) * std

    q, k = r_(1, h, n_pad, dh), r_(1, h, n_pad, dh)
    k[0, :, 1] = k[0, :, 1] / k[0, :, 1].norm(dim=-1, keepdim=True)
    q[0, :, 0] = k[0, :, 1] * 6.0 / dh**-0.5  # scale q.k = 6 on the swept pair, every head
    trp, tcs = build_tile_csr(
        pos.float(), amask, sid, (hm[:, :, hl:].sum(-1) > 0).to(torch.int32), 12.0
    )
    return [
        q, k, r_(1, h, n_pad, dh), disp, dist, col,
        r_(1, n_pad, hl, 64, std=0.3), r_(1, n_pad, hl, 64, std=0.3), pos, amask, sid,
        torch.tensor([[5.0, 2.0, 3.0, m], [9.0, 2.0, 3.0, m]], dtype=torch.float64), hm,
        dh**-0.5, 6.0, 1.0 / 36.0, trp, tcs, 0,
    ]  # fmt: skip


def _jump(c: float, dense: bool, delta: float, m: float, eps=1e-9):
    """``(jump, floor, inside)``: the largest change of row 0's output across the cutoff, the bound a term of logit
    ``m`` (the contract's value at the cutoff: ``T, t -> 0``, ``env -> 0``, the floor ``b -> m``) can move it by
    (``e^(m - lse) 2 max |v|``), and the change between the middle of the taper band and beyond the cutoff (the term
    the taper switches off: the sensitivity of the probe)."""
    a_lo = _pair_system(c - eps, dense, m)
    lo, _, lse = ref_mod.rect_list_attention_reference(*a_lo, delta=delta)
    hi = ref_mod.rect_list_attention_reference(*_pair_system(c + eps, dense, m), delta=delta)[0]
    mid = ref_mod.rect_list_attention_reference(
        *_pair_system(c - 0.5 * delta, dense, m), delta=delta
    )[0]
    sl = slice(2, 4) if dense else slice(0, 2)
    jump = float((lo[0, 0, sl] - hi[0, 0, sl]).abs().max())
    floor = float(torch.exp(m - lse[0, sl, 0]).max()) * 2.0 * float(a_lo[2].abs().max())
    inside = float((mid[0, 0, sl] - hi[0, 0, sl]).abs().max())
    return jump, floor, inside


@pytest.mark.parametrize("delta", [0.5, 0.25])
@pytest.mark.parametrize("dense", [False, True], ids=["list_image", "dense_pair"])
def test_continuity_across_the_cutoff(fp64_ref, dense, delta):
    c, m = (9.0 if dense else 5.0), -12.0
    jump, floor, inside = _jump(c, dense, delta, m)
    assert jump <= floor, (jump, floor)  # a term of logit m (the e^m floor) at most
    # the pair's term is live inside the band: list 8.5x the floor bound,
    # dense 10.7x, both deltas)
    assert inside > 5.0 * floor, (inside, floor)


# ------------------------------------------------------------------------------------------------ backward algebra
def test_two_pass_backward_algebra_matches_autograd():
    """The kernels' split of the smooth list backward on a toy (one head; rows with several images per pair, images
    and pairs inside the ramp, the floor binding on some pairs), each piece written as the kernels form it:

    * pass-1 records per pair: ``den = sum w``, ``b = log max(den, e^m)``, ``T = max_L t(d_L)`` (= t(min d)) with
      the number of images AT T (ties), ``er = dD . sum w f / den``;
    * pass 2: ``P = exp(T cap(x) + b - lse)``, ``dS = P (dp + er - Delta)`` (= dL/dz), ``dq / dk`` with
      ``T cap'(x)``;
    * images: ``ds_L = (w_L / den) (dS [den >= e^m] + P (F_L - er))`` (the floor drops the b path, not the share),
      gate ``ds_L t sat'``, distance ``ds_L (-m env' + t' sat)`` plus, on every image at the pair's T,
      ``t'(d) dS cap(x) / (number of images at T)``.
    """
    g = torch.Generator().manual_seed(5)
    dt = torch.float64
    R, N, Dh, c, dl, m, scale = 3, 4, 8, 5.0, 0.5, -2.0, 0.5
    cols = torch.tensor([[0, 0, 1, 2, 2, 3], [0, 1, 1, 1, 2, 3], [0, 1, 2, 3, 3, 3]])
    d0 = 4.3 + 0.75 * torch.rand(R, cols.shape[1], generator=g, dtype=dt)
    d0[0, 1] = d0[0, 0] = 4.71  # an exact tie inside the ramp (pair 0 of row 0)
    d = d0.requires_grad_(True)  # many in the ramp
    s = (torch.randn(R, cols.shape[1], generator=g, dtype=dt) * 6).requires_grad_(True)
    q = (torch.randn(R, Dh, generator=g, dtype=dt) * 2.5).requires_grad_(True)
    k = (torch.randn(N, Dh, generator=g, dtype=dt) * 2.5).requires_grad_(True)
    v = torch.randn(N, Dh, generator=g, dtype=dt).requires_grad_(True)
    f = torch.randn(R, cols.shape[1], generator=g, dtype=dt)  # one dir-value channel per image
    go = torch.randn(R, Dh, generator=g, dtype=dt)
    dD = torch.randn(R, generator=g, dtype=dt)

    def env(dd):
        return torch.where(dd < c, (1.0 - (dd / c) ** 2).clamp_min(0) ** 3, torch.zeros_like(dd))

    def sat(x):
        return gc.soft_saturate(x)

    def forward(d, s, q, k, v):
        os_, Ds = [], []
        for i in range(R):
            t = cm.taper(d[i], c, dl)
            w = torch.exp(m * (1.0 - env(d[i])) + t * sat(s[i]))
            zs, ds_, js = [], [], sorted(set(cols[i].tolist()))
            for j in js:
                sel = cols[i] == j
                den = w[sel].sum()
                T = cm.taper(d[i][sel].amin(), c, dl)
                zs.append(
                    T * cm.logit_cap(scale * (q[i] @ k[j]))
                    + torch.log(torch.maximum(den, torch.tensor(math.exp(m), dtype=dt)))
                )
                ds_.append((w[sel] / den) @ f[i][sel])
            p = torch.softmax(torch.stack(zs), 0)
            os_.append(p @ v[js])
            Ds.append(p @ torch.stack(ds_))
        return torch.stack(os_), torch.stack(Ds)

    o, D = forward(d, s, q, k, v)
    ga = torch.autograd.grad((o * go).sum() + (D * dD).sum(), [d, s, q, k, v])

    # ---- the kernels' formulas
    dd_, ds_g, dq, dk, dv = (torch.zeros_like(t) for t in (d, s, q, k, v))
    with torch.no_grad():
        for i in range(R):
            t = cm.taper(d[i], c, dl)
            tp = cm.taper_grad(d[i], c, dl)
            y = sat(s[i])
            w = torch.exp(m * (1.0 - env(d[i])) + t * y)
            js = sorted(set(cols[i].tolist()))
            rec = {}
            for j in js:  # pass 1
                sel = torch.nonzero(cols[i] == j).flatten()
                den = w[sel].sum()
                b = max(float(torch.log(den)), m)
                ties = sel[t[sel] == t[sel].max()]  # the images at T: the dmin term is split evenly
                x = scale * float(q[i] @ k[j])
                rec[j] = {"sel": sel, "den": den, "b": b, "T": float(t[sel].max()), "ties": ties.tolist(), "x": x,
                          "er": float(dD[i] * (w[sel] @ f[i][sel]) / den), "floor": float(den) < math.exp(m)}  # fmt: skip
            z = torch.tensor(
                [
                    rec[j]["T"] * float(cm.logit_cap(torch.tensor(rec[j]["x"], dtype=dt)))
                    + rec[j]["b"]
                    for j in js
                ],
                dtype=dt,
            )
            lse = torch.logsumexp(z, 0)
            delta = 0.0
            for j, zj in zip(js, z):  # pass 2
                r = rec[j]
                r["P"] = float(torch.exp(zj - lse))
                r["dp"] = float(go[i] @ v[j])
                delta += r["P"] * (r["dp"] + r["er"])
                dv[j] += r["P"] * go[i]
            for j in js:
                r = rec[j]
                dS = r["P"] * (r["dp"] + r["er"] - delta)
                xt = torch.tensor(r["x"], dtype=dt)
                fac = r["T"] * float(cm.logit_cap_grad(xt))
                dq[i] += scale * dS * fac * k[j]
                dk[j] += scale * dS * fac * q[i]
                for L in r["sel"].tolist():  # images (k_list_bwd)
                    share = float(w[L] / r["den"])
                    dsi = share * (
                        (0.0 if r["floor"] else dS) + r["P"] * (float(dD[i] * f[i, L]) - r["er"])
                    )
                    ds_g[i, L] += dsi * float(t[L]) * float(gc.soft_saturate_grad(s[i, L]))
                    denv = torch.autograd.functional.jacobian(env, d[i, L : L + 1].detach())[0, 0]
                    dd_[i, L] += dsi * (-m * float(denv) + float(tp[L]) * float(y[L]))
                    if L in r["ties"]:
                        dd_[i, L] += float(tp[L]) * dS * float(cm.logit_cap(xt)) / len(r["ties"])
    for name, a, b in zip(("d", "s", "q", "k", "v"), ga, (dd_, ds_g, dq, dk, dv)):
        torch.testing.assert_close(
            b, a, rtol=1e-9, atol=1e-11, msg=lambda msg, name=name: f"{name}: {msg}"
        )
    # the toy reaches the floor and the ramp
    assert any(float(cm.taper_grad(d[i], c, dl).abs().max()) > 0 for i in range(R))


def _dsl_taper_mirror(d, c, dl):
    """fp32 torch mirror of the bundles' ``cut_taper`` (same operation order)."""
    f32 = torch.float32
    rdl = torch.tensor(1.0, dtype=f32) / torch.tensor(dl, dtype=f32)
    u = torch.clamp((d - c) * rdl + 1.0, 0.0, 1.0)
    return 1.0 - (u * u) * (3.0 - 2.0 * u), -6.0 * rdl * u * (1.0 - u)


def _dsl_cap_mirror(x):
    """fp32 torch mirror of the bundles' ``cut_cap`` (exp2-based tanh past the knee)."""
    ax = x.abs()
    e = torch.exp2((ax - 8.0) * torch.tensor(-2.0 * 1.4426950408889634 / 2.0, dtype=torch.float32))
    ep = 1.0 + e
    y = 8.0 + 2.0 * ((1.0 - e) / ep)
    inside = ax <= 8.0
    return torch.where(inside, x, torch.where(x >= 0, y, -y)), torch.where(
        inside, torch.ones_like(x), 4.0 * e / (ep * ep)
    )


@pytest.mark.parametrize("delta", [0.5, 0.25])
def test_dsl_helper_mirrors_match_fp64(delta):
    d = torch.linspace(0.0, 7.0, 7001, dtype=torch.float32)
    t, tp = _dsl_taper_mirror(d, torch.tensor(5.0), delta)
    assert float((t.double() - cm.taper(d.double(), 5.0, delta)).abs().max()) < 1e-6
    assert float((tp.double() - cm.taper_grad(d.double(), 5.0, delta)).abs().max()) < 4e-6 / delta
    x = torch.linspace(-120, 120, 24001, dtype=torch.float32)
    y, g = _dsl_cap_mirror(x)
    assert float((y.double() - cm.logit_cap(x.double())).abs().max()) < 4e-6
    assert float((g.double() - cm.logit_cap_grad(x.double())).abs().max()) < 1e-6
    for name, files in ((FWD, ["kernel.py"]),):
        for fn in files:
            src = (op_dir(registry.CUTE_SPECS[name].subdir, "sm100") / fn).read_text()
            assert (
                src.count("def cut_taper(d, c, dl):") == 1 and src.count("def cut_cap(x):") == 1
            ), fn
            assert "t = Float32(1.0) - (u * u) * (Float32(3.0) - Float32(2.0) * u)" in src, fn
            assert "_CM_KNEE = 8.0" in src and "_CM_W = 2.0" in src and "CM_DELTA_IDX = 8" in src, (
                fn
            )
            assert re.search(r"^ATTN_CUTOFF_SMOOTH = True( +#.*)?$", src, re.MULTILINE), fn


_SMOOTH_ONLY_FILES = (
    (FWD, "kernel.py"),
    ("list_attn_dbl_bwd_six_term", "gstage_dblk.py"),
)


def test_six_term_bundles_implement_smooth_source_scan():
    assert bundle_implements_smooth(FWD) and bundle_implements_smooth(BWD)


@pytest.mark.parametrize("name,fn", _SMOOTH_ONLY_FILES)
def test_six_term_bundles_are_smooth_only_no_mode_switch(name, fn):
    """No
    ``cutlass.const_expr(ATTN_CUTOFF_SMOOTH)`` / ``if ATTN_CUTOFF_SMOOTH`` wrapper, no cutoff-mode environment read, no
    ``_CM_MODE``; the only trace is the ``ATTN_CUTOFF_SMOOTH = True`` marker ``cutoff_mode``'s loader checks."""
    if name.startswith("list_attn_dbl_bwd"):
        skip_unless_kernel_tree("training")
    src = (op_dir(registry.CUTE_SPECS[name].subdir, "sm100") / fn).read_text()
    assert "const_expr(ATTN_CUTOFF_SMOOTH" not in src and "if ATTN_CUTOFF_SMOOTH" not in src, fn
    assert "_CM_MODE" not in src and "environ" not in src, fn
    if fn != "nc_entry.py":
        assert re.search(r"^ATTN_CUTOFF_SMOOTH = True( +#.*)?$", src, re.MULTILINE), fn
        assert "cut_taper" in src and "cm_params_tail" in src, fn


_TAIL_FILES = (
    (FWD, "kernel.py"),
    ("list_attn_dbl_bwd_six_term", "gstage_dblk.py"),
)


@pytest.mark.parametrize("name,fn", _TAIL_FILES)
def test_params_tail_is_graph_capture_safe(monkeypatch, name, fn):
    """``cm_params_tail`` (every copy) does no host -> device write per call: no item assignment into a tensor / ``torch.tensor`` /
    ``.item()`` / ``.cpu()`` in its body; the (device, delta) tail is cached outside capture, and under a (faked) CUDA
    graph capture a cache hit is a single device-side cat while a miss builds an uncached tail with a fill kernel."""
    if name.startswith("list_attn_dbl_bwd"):
        skip_unless_kernel_tree("training")
    src = (registry.BUNDLES / "sm100" / name / fn).read_text()  # the Blackwell sources
    node = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "cm_params_tail"
    )
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign):
            tensor_store = [
                t
                for t in sub.targets
                if isinstance(t, ast.Subscript) and ast.unparse(t.value) != "_CM_TAILS"
            ]
            assert not tensor_store, ast.unparse(sub)
        if isinstance(sub, ast.Call):
            assert ast.unparse(sub.func) not in ("torch.tensor", "torch.as_tensor"), ast.unparse(
                sub
            )
            if isinstance(sub.func, ast.Attribute):
                assert sub.func.attr not in ("item", "cpu", "tolist", "numpy", "copy_"), (
                    ast.unparse(sub)
                )
    capturing = {"on": False}
    ns = {
        "torch": torch,
        "_cutoff_delta": lambda: float(cm.attn_cutoff_delta()),
        "_CM_TAILS": {},
        "_cm_capturing": lambda t: capturing["on"],
    }
    exec(compile(ast.Module([node], []), fn, "exec"), ns)  # noqa: S102  exec of repo source / canary the test builds
    tail_fn = ns["cm_params_tail"]
    prm = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    want = torch.cat((prm.reshape(-1), torch.tensor([0.5] + [0.0] * 7)))
    capturing["on"] = True  # a miss during capture: correct, not cached
    assert torch.equal(tail_fn(prm), want) and not ns["_CM_TAILS"]
    capturing["on"] = False
    assert torch.equal(tail_fn(prm), want) and len(ns["_CM_TAILS"]) == 1
    capturing["on"] = True  # a hit during capture: no allocation but the cat
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **k: (_ for _ in ()).throw(AssertionError("allocated a tail"))
    )
    assert torch.equal(tail_fn(prm), want)
    monkeypatch.undo()
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.25)
    out = tail_fn(prm)
    assert float(out[8]) == 0.25 and torch.equal(out[:8], prm.reshape(-1))


def test_dbl_six_term_port_is_gated(monkeypatch):
    """The six_term double backward implements the smooth cutoff only."""
    skip_unless_kernel_tree("training")
    dbl = "list_attn_dbl_bwd_six_term"
    text = (op_dir(registry.CUTE_SPECS[dbl].subdir, "sm100") / "gstage_dblk.py").read_text()
    for formula in (
        "Float32(-6.0) * rdl * rdl * (Float32(1.0) - Float32(2.0) * u)",
        "fsel(inside, 0.0, fsel(pos, -g * th, g * th))",
        "assert GATE_DIRECT",
    ):
        assert formula in text, formula
    # gated
    assert bundle_implements_smooth(dbl)


# ------------------------------------------------------------------------------------------------ double backward
def _dbl_args(x):
    """The double-backward call's (args, dd) for :func:`list_fused_attention._dbl_bwd_reference` on fixture ``x``."""
    g = torch.Generator().manual_seed(23)
    P, H, N, DH = x["q"].shape
    HL = x["gq"].shape[2]

    def r(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)

    args = (
        x["q"], x["k"], x["v"], x["nbr_disp"], x["nbr_dist"], x["nbr_col"], x["gq"], x["gk"], x["pos"], x["amask"],
        x["sid"], x["params"], x["head_mask"], x["scale"], x["list_cutoff"], x["dv_cubic_scale"], True, True,
        x["tile_rowptr"], x["tile_cols"], None, None, r(P, N, H, DH), r(P, N, HL, 24),
    )  # fmt: skip
    dd = (r(P, H, N, DH), r(P, H, N, DH), r(P, H, N, DH), r(P, N, HL, 64), r(P, N, HL, 64), r(P, 2, 3),
          r(*x["nbr_disp"].shape), r(P, N, 3))  # fmt: skip
    return args, dd


@pytest.mark.parametrize("system", ["molecule", "crystal"])
def test_smooth_double_backward_reference_vs_independent(fp64_ref, monkeypatch, system):
    """The double backward's reference route (``_dbl_bwd_reference``: the HVP by double autograd, what smooth mode
    runs while the dbl bundles are unported) in SMOOTH mode -- second derivatives through t'' and cap'' (scores past
    the knee, images in the ramp, the floor live at m = -23) -- against the same HVP of the independent fp64
    implementation."""
    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa

    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    x = _inputs(system, m=-23.0, packs=[[10], [6, 7]], n_pad=16)
    args, dd = _dbl_args(x)
    got = lfa._dbl_bwd_reference(args, dd, 0, torch.float64)
    keys = ("q", "k", "v", "nbr_disp", "nbr_dist", "nbr_col", "gq", "gk", "pos", "amask", "sid", "params", "head_mask",
            "scale", "list_cutoff", "dv_cubic_scale", "tile_rowptr", "tile_cols", "row0")  # fmt: skip

    def indep(*a, **_kw):
        o, D, lse = _independent(dict(zip(keys, a, strict=True)), 0.5)
        return o, torch.nn.functional.pad(D, (0, 5)), lse

    monkeypatch.setattr(ref_mod, "rect_list_attention_reference", indep)
    want = lfa._dbl_bwd_reference(args, dd, 0, torch.float64)
    names = ("q", "k", "v", "gq", "gk", "params", "nbr_disp", "pos", "go", "dD")
    for n, a, b in zip(names, got, want, strict=True):
        torch.testing.assert_close(
            a, b, rtol=1e-8, atol=1e-9, msg=lambda msg, n=n: f"g2_{n}: {msg}"
        )
    assert float(got[6].abs().max()) > 0 and float(got[5].abs().max()) > 0


def test_second_derivatives_of_taper_and_cap_reach_the_hvp(fp64_ref, monkeypatch):
    """The HVP depends on delta (t'' is live), at fixed first-order inputs."""
    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa

    x = _inputs("crystal", m=-23.0, packs=[[10]], n_pad=16)
    args, dd = _dbl_args(x)
    outs = []
    for dl in ("0.5", "0.25"):
        monkeypatch.setattr(
            "nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", float(dl)
        )
        outs.append(lfa._dbl_bwd_reference(args, dd, 0, torch.float64))
    assert float((outs[0][6] - outs[1][6]).abs().max()) > 1e-8


def _tie_crystal(m: float = -6.0):
    """A symmetric crystal: cubic cell 9.6 A, atom A at the origin, atom B at (4.8, 0, 0): the pair (A, B) has two
    images at EXACTLY 4.8 A (inside the c0 = 5, delta = 0.5 ramp), mirror images of each other -- an exact tie of the
    pair's min distance."""
    from nvalchemi_models.models.chi._geometry.list_images import (
        lattice_neighbors_dense,
    )
    from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr

    n_pad, h, hl, dh, L = 8, 4, 2, 8, 9.6
    g = torch.Generator().manual_seed(13)
    pos = torch.zeros(1, n_pad, 3, dtype=torch.float64)
    pos[0, 1] = torch.tensor([4.8, 0.0, 0.0], dtype=torch.float64)
    amask = torch.zeros(1, n_pad, dtype=torch.int32)
    amask[0, :2] = 1
    sid = torch.full((1, n_pad), -1, dtype=torch.int32)
    sid[0, :2] = 0
    cell = torch.eye(3, dtype=torch.float64).expand(1, n_pad, 3, 3).clone() * L
    inv = torch.linalg.inv(cell)
    pbc = torch.ones(1, n_pad, 3, dtype=torch.float64)
    disp, dist, col, _cnt = lattice_neighbors_dense(
        pos, cell, inv, pbc, amask, sid, capacity=32, cutoff=6.0
    )
    hm = amask.unsqueeze(-1).expand(1, n_pad, h).to(torch.float32).clone()
    hm[:, :, hl:] = 0.0
    trp, tcs = build_tile_csr(
        pos.float(), amask, sid, torch.zeros(1, n_pad, dtype=torch.int32), 12.0
    )

    def r_(*s_, std=1.0):
        return (torch.randn(*s_, generator=g, dtype=torch.float64) * std).requires_grad_(True)

    keys = ("q", "k", "v", "nbr_disp", "nbr_dist", "nbr_col", "gq", "gk", "pos", "amask", "sid", "params",
            "head_mask", "scale", "list_cutoff", "dv_cubic_scale", "tile_rowptr", "tile_cols", "row0")  # fmt: skip
    vals = (r_(1, h, n_pad, dh, std=3.0), r_(1, h, n_pad, dh, std=3.0), r_(1, h, n_pad, dh),
            disp.clone().requires_grad_(True), dist, col, r_(1, n_pad, hl, 64, std=0.3), r_(1, n_pad, hl, 64, std=0.3),
            pos.clone().requires_grad_(True), amask, sid,
            torch.tensor([[5.0, 2.0, 3.0, m], [9.0, 2.0, 3.0, m]], dtype=torch.float64).requires_grad_(True), hm,
            dh**-0.5, 6.0, 1.0 / 36.0, trp, tcs, 0)  # fmt: skip
    return dict(zip(keys, vals, strict=True))


def test_symmetric_crystal_tie_splits_the_dmin_gradient_evenly(fp64_ref):
    """A pair whose two in-ramp images tie at the min distance: the reference (scatter amax over t) and the
    independent implementation (amin over d) agree, and the dmin cotangent lands EQUALLY on both images (mirror
    displacements: equal and opposite x components of d L / d nbr_disp from the T term)."""
    x = _tie_crystal()
    d = x["nbr_dist"][0, 0]
    tie = torch.nonzero((d - 4.8).abs() < 1e-9).flatten()
    assert tie.numel() == 2 and bool(
        (x["nbr_col"][0, 0, tie] == 1).all()
    )  # the tie is real, on one pair
    (o, D, lse), g = _loss_grads(
        lambda xx: ref_mod.rect_list_attention_reference(*xx.values(), delta=0.5), x
    )
    (o2, D2, lse2), g2 = _loss_grads(lambda xx: _independent(xx, 0.5), x)
    torch.testing.assert_close(o, o2, rtol=1e-10, atol=1e-11)
    for n in _GRAD_KEYS:
        if g[n] is not None and g2[n] is not None:
            torch.testing.assert_close(
                g[n], g2[n], rtol=1e-9, atol=1e-10, msg=lambda msg, n=n: f"{n}: {msg}"
            )
    # the T term alone, on the two tied images: an even split (equal radial magnitudes)
    xx = dict(x)
    xx["nbr_disp"] = x["nbr_disp"].detach().clone().requires_grad_(True)
    qk = torch.einsum("hid,hjd->hij", xx["q"][0, :2].detach(), xx["k"][0, :2].detach())[
        :, 0, 1
    ] * float(x["scale"])

    def tterm(nd):
        dd_ = nd[0, 0, tie].norm(dim=-1)
        return (cm.taper(dd_.amin(), 5.0, 0.5) * cm.logit_cap(qk)).sum()

    (gt,) = torch.autograd.grad(tterm(xx["nbr_disp"]), xx["nbr_disp"])
    a, b = gt[0, 0, tie[0]], gt[0, 0, tie[1]]
    assert float(a.norm()) > 0 and math.isclose(float(a.norm()), float(b.norm()), rel_tol=1e-12)


def test_forward_smem_tile_layout():
    """The forward's pair-taper tile T (64 x 32 fp32, exact) costs 2560 bytes of new smem, so the smooth forward keeps
    2 blocks / SM: columns [0, CM_TLD) live in sIdx (only the dense CTAs use it) + the const_expr field sTapX right
    after it, columns [CM_TLD, 32) in sDen's free pad columns. Emulates cm_tptr: every T cell has its own word, none
    overlaps sDen's live columns or its dummy-write sink, even/odd column pairs stay in one region."""
    src = (op_dir(registry.CUTE_SPECS[FWD].subdir, "sm100") / "kernel.py").read_text()
    code = code_only(src)  # layout / comments ignored (a formatter may wrap the struct fields)
    sidx = "sIdx: cute.struct.Align[cute.struct.MemRange[Int32, KIDX], 16]"
    i = code.index(code_only(sidx))
    # the kernel's row16 CTAs (row_split) never use the T tile: their sTapX is 1 word (const_expr), the dense CTAs keep CM_TX_FLOATS
    tapx = "sTapX: cute.struct.Align[cute.struct.MemRange[Float32, 1 if self.row_split else CM_TX_FLOATS], 16]"
    assert code_only(tapx) in code[i : i + 400]
    assert "sTap:" not in src and contains(src, "CM_TLD = 26") and contains(src, "CM_TPC = 34")
    TN, DEN_LD, KIDX, TLD, TPC = 32, 40, 1024, 26, 34
    tx = 64 * TLD - KIDX
    # smem: the base struct (109104 B before the 1024-B rounding) + sTapX fits 2 blocks / SM (233472 B, 1 KB reserved
    # each); a 10 KB T tile would not
    base = 52224 + 26112 + 16384 + 10240 + 16 + 16 + 16 + KIDX * 4
    smooth = -(-(base + tx * 4) // 1024) * 1024
    wide = -(-(base + 10240) // 1024) * 1024
    assert (KIDX * 4) % 16 == 0 and 2 * (smooth + 1024) <= 233472 < 2 * (wide + 1024)
    den0, main0 = 0, 10**6  # word offsets: sDen, sIdx (separate regions)
    cells = {}
    for rr in range(64):
        for c in range(TN):
            a = main0 + rr * TLD + c if c < TLD else den0 + rr * DEN_LD + TPC + c - TLD
            assert a not in cells
            cells[a] = (rr, c)
            if c < TLD:
                assert 0 <= a - main0 < KIDX + tx
            else:
                assert TN + 2 <= (a - den0) % DEN_LD < DEN_LD and (a - den0) // DEN_LD == rr
            if c % 2 == 0:
                assert a % 2 == 0 and (c + 1 < TLD) == (
                    c < TLD
                )  # 8-byte aligned 2-wide loads, one region


def test_dbl_six_term_varhead_reexec_finds_its_sibling(tmp_path, monkeypatch):
    """gstage_dblk imports its sibling gstage_contract at module level; _varhead_module re-executes the file for
    H != 24 at call time, when the registry has dropped kernel/ from sys.path.
    The file now puts its own directory on sys.path around those imports (only if absent, removed after). Emulated: the
    module head up to the end of that block, exec'd as a file in a directory holding a stub gstage_contract."""
    skip_unless_kernel_tree("training")
    src = (
        op_dir(registry.CUTE_SPECS["list_attn_dbl_bwd_six_term"].subdir, "sm100") / "gstage_dblk.py"
    ).read_text()
    end = (
        "if _cm_vh_add and _cm_vh_dir in _cm_vh_sys.path:\n    _cm_vh_sys.path.remove(_cm_vh_dir)\n"
        "    if _cm_vh_cdir in _cm_vh_sys.path:\n        _cm_vh_sys.path.remove(_cm_vh_cdir)\n"
    )
    head = src[: src.index(end) + len(end)]
    (tmp_path / "gstage_contract.py").write_text(
        "pack_chunk = run_in_pack_chunks = LIST_PACK_ARGS_DBL_BWD = LIST_OUT_ARGS_DBL_BWD = None\n"
        "def check_list_dbl_bwd_rect(*a):\n    return None\n"
    )
    f = tmp_path / "gstage_dblk.py"
    f.write_text(head)
    monkeypatch.delitem(sys.modules, "gstage_contract", raising=False)
    before = list(sys.path)
    ns = {"__file__": str(f), "__name__": "_varhead_gstage_dblk_test"}
    exec(compile(head, str(f), "exec"), ns)  # noqa: S102  exec of repo source / canary the test builds
    assert ns["_contract_check_list_dbl_bwd"] is not None and sys.path == before


# ------------------------------------------------------------------------------------------------ list_attn_bwd_bf16
BWD_BF16 = "list_attention_backward"
_BF16_FILES = ("win_list_overlap.py", "win_dense_overlap.py", "kernel.py")


def _bf16_src(fn: str) -> str:
    return (op_dir(registry.CUTE_SPECS[BWD_BF16].subdir, "sm100") / fn).read_text()


def _fn_src(text: str, name: str) -> str:
    node = next(
        n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.unparse(node)


def test_bwd_bf16_entry_runs_the_smooth_guard():
    """list_attn_bwd_bf16 is smooth-only: its entry (``kernel.run`` -> ``_run_acc``, the only call path: the class modules are reached
    through it) runs ``_require_smooth`` first, which passes the smooth cutoff and caches it."""

    tree = ast.parse(_bf16_src("kernel.py"))
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_require_smooth"
    )
    run_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_acc")
    assert any(ast.unparse(st) == "_require_smooth()" for st in run_fn.body[:2])
    assert not any(
        isinstance(n, ast.ImportFrom)
        for n in ast.walk(fn)
        if getattr(n, "module", "").startswith("win_")
    )
    ns: dict = {"_SMOOTH_OK": set()}
    exec(compile(ast.Module([fn], []), "kernel.py", "exec"), ns)  # noqa: S102  exec of repo source / canary the test builds
    ns["_require_smooth"]()
    assert ns["_SMOOTH_OK"] == {"smooth"}
    ns["_require_smooth"]()  # cached


@pytest.mark.parametrize("delta", [0.5, 0.25])
def test_bwd_bf16_train_dense_split_records_match_autograd(delta):
    """The train path's dense heads (``dense_body`` -> ``k_attn`` -> ``dense_grad_body``, fp64 mirror): per pair the
    bias plane ``m (1 - env)`` and the taper plane ``t(d)``; k_attn forms ``z_h = t cap(x_h) + bias``, feeds dq / dk the
    operand ``dS_h t cap'(x_h)`` and accumulates the two sums ``g = sum_h dS_h`` and ``g2 = sum_h dS_h cap(x_h)``;
    dense_grad_body turns them into the geometry ``(g m a b itm / d^2 + g2 t'(d) / d) e`` and the c1 cotangent
    ``-g m a b itm / c1 - g2 t'(d)`` -- equal to autograd of ``sum_h dS_h z_h`` over 12 dense heads (ramp pairs, scores
    past the cap knee, the self pair)."""
    g = torch.Generator().manual_seed(17)
    dt = torch.float64
    n, nh = 3000, 12
    c1v, a1, b1, m1, scale = 9.0, 2.0, 3.0, -23.0, 128**-0.5
    pi = (torch.rand(n, 3, generator=g, dtype=dt) * 6).requires_grad_(True)
    dirs = torch.nn.functional.normalize(torch.randn(n, 3, generator=g, dtype=dt), dim=-1)
    r = torch.cat(
        [
            c1v - delta * torch.rand(n // 2, generator=g, dtype=dt),
            torch.rand(n - n // 2, generator=g, dtype=dt) * c1v,
        ]
    )
    r[0] = 0.0  # the self pair
    pj = (pi.detach() - dirs * r[:, None]).requires_grad_(True)
    s = (torch.randn(n, nh, generator=g, dtype=dt) * 150.0).requires_grad_(True)
    c1 = torch.tensor(c1v, dtype=dt, requires_grad=True)
    e = pi - pj
    d = e.norm(dim=-1).clamp_min(1e-300) * (r > 0)
    xr = d / c1
    env = (1.0 - xr**a1).clamp_min(0.0) ** b1
    z = cm.taper(d, c1, delta)[:, None] * cm.logit_cap(s * scale) + (m1 * (1.0 - env))[:, None]
    dS = torch.randn(n, nh, generator=g, dtype=dt)
    gpi, gs, gc1 = torch.autograd.grad((z * dS).sum(), [pi, s, c1])
    with torch.no_grad():
        dd = r.clone()
        t, tp = cm.taper(dd, c1v, delta), cm.taper_grad(dd, c1v, delta)
        x = s * scale
        cx, cxd = cm.logit_cap(x), cm.logit_cap_grad(x)
        torch.testing.assert_close(
            dS * t[:, None] * cxd * scale, gs, rtol=1e-12, atol=1e-12
        )  # the dq / dk operand
        gsum, g2 = dS.sum(1), (dS * cx).sum(1)  # mDg planes 1 and 3
        xa = dd / c1v
        itm = xa**a1 * (1.0 - xa**a1).clamp_min(0.0) ** (b1 - 1.0)  # envelope_terms' tim
        kpos = m1 * b1 * a1
        d2 = dd * dd
        fac = torch.where(
            d2 > 1e-12,
            gsum * kpos * itm / d2.clamp_min(1e-300) + g2 * tp / dd.clamp_min(1e-300),
            0.0,
        )
        torch.testing.assert_close(fac[:, None] * e, gpi, rtol=1e-9, atol=1e-9)
        want_c1 = (gsum * itm).sum() * (-kpos / c1v) - (g2 * tp).sum()
        torch.testing.assert_close(want_c1, gc1, rtol=1e-9, atol=1e-9)
        assert int(((dd > c1v - delta) & (dd < c1v)).sum()) > 100 and float(x.abs().max()) > 20


def test_bwd_bf16_short_path_floor_in_log_domain():
    """A log-domain floor (a path that keeps ``ln sum w`` per pair): its floor test ``ln sum w < m`` is ``sum w < e^m`` (the records of the
    list paths test ``(1 / sum w) e^m > 1``); the bias ``max(ln sum w, m)`` is ``log max(sum w, e^m)``; the image share
    ``exp(x + t sat - ln sum w)`` is ``w / sum w`` (no floor in the share)."""
    m = -6.0
    for den in (1e-4, math.exp(m) * 0.999, math.exp(m) * 1.001, 0.5, 3.0):
        lnd = math.log(den)
        assert (lnd < m) == (den < math.exp(m)) == ((1.0 / den) * math.exp(m) > 1.0)
        assert math.isclose(max(lnd, m), math.log(max(den, math.exp(m))), rel_tol=1e-12)
    w = torch.tensor([0.2, 1e-5, 3.0], dtype=torch.float64)
    x, t, sat = (
        torch.log(w),
        torch.zeros(3, dtype=torch.float64),
        torch.zeros(3, dtype=torch.float64),
    )
    torch.testing.assert_close(torch.exp(x + t * sat - torch.log(w.sum())), w / w.sum())
