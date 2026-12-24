# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The displacement moments' first-order backward and the torch-reference double backward: ``_DmListMoments``'s backward is the autograd function ``_DmListMomentsBwd`` (forward = the ``displacement_moments_forward`` kernel, backward = the ``displacement_moments_backward`` kernel); with no double-backward kernel registered its backward is the torch reference (double autograd)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm
from nvalchemi_models.models.chi._kernels import _operations as ck

FWD, BWD = "displacement_moments_forward", "displacement_moments_backward"
WRT = ("nbr_disp", "pos", "eparams")  # the first-order gradients the force loss reads
M = 128
APPLY = (
    "nbr_disp", "nbr_dist", "nbr_col", "pos", "amask", "sid", "centers", "width", "eparams", "group_mask",
    "list_cutoff", "tile_rowptr", "tile_cols",
)  # fmt: skip


# ------------------------------------------------------------------------------------------------- recorded calls
P, N, C = 2, 8, 16


class _Recorder:
    """``kernel(name, dev)`` stand-in for the first-order moments kernels: records ``(name, args)`` and writes reproducible
    random values into the call's outputs (the last 2 / 3 arguments of the forward / backward)."""

    N_OUT = {FWD: 2, BWD: 3}  # the number of output arguments per kernel

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, name, device=None):
        rec = self
        n_out = self.N_OUT[name]

        class _K:
            def run(self, *args):
                rec.calls.append((name, args))
                g = torch.Generator().manual_seed(100 + len(rec.calls))
                for t in args[-n_out:]:
                    t.copy_(torch.randn(t.shape, generator=g, dtype=torch.float64).to(t.dtype))

        return _K()

    def names(self) -> list[str]:
        return [n for n, _ in self.calls]

    def args(self, name):
        (got,) = (a for n, a in self.calls if n == name)
        return got


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(ck, "kernel", rec)
    monkeypatch.setattr(dm, "_DM_DOUBLE_BACKWARD", None)  # nothing registered: the torch reference
    return rec


def _inputs(geom: bool = True, params: bool = True) -> dict:
    """The function's inputs (fp32, CPU): dead slots (dist >= 12), the self image (dist 0) and padding atoms, so the
    masks of the second cotangents are exercised."""
    g = torch.Generator().manual_seed(0)
    dist = torch.rand(P, N, C, generator=g) * 14.0
    dist[:, :, 0] = 0.0
    amask = torch.ones(P, N, dtype=torch.int32)
    amask[:, -2:] = 0
    return {
        "nbr_disp": torch.randn(P, N, C, 3, generator=g).requires_grad_(geom),
        "nbr_dist": dist,
        "nbr_col": torch.zeros(P, N, C, dtype=torch.int32),
        "pos": torch.randn(P, N, 3, generator=g).requires_grad_(geom),
        "amask": amask,
        "sid": torch.where(amask > 0, 0, -1).to(torch.int32),
        "centers": torch.stack([torch.linspace(0, 4.8, M), torch.linspace(0, 24.0, M)]),
        "width": torch.full((2, M), 0.05),
        "eparams": torch.tensor([[5.0, 2.0, 3.0], [9.0, 2.0, 3.0]]).requires_grad_(params),
        "group_mask": torch.ones(P, N, 2) * amask.unsqueeze(-1),
        "list_cutoff": 6.0,
        "tile_rowptr": torch.zeros(P, 2, dtype=torch.int32),
        "tile_cols": torch.full((P, 1), -1, dtype=torch.int32),
    }


def _apply(x: dict, capacity: int):
    return dm._DmListMoments.apply(*(x[k] for k in APPLY), capacity)


def _first_and_second(fn, x: dict, seed: int = 1):
    """``(w_mom, w_occ, firsts, cots)``: the forward ``(moment, occ)``, the first-order gradients of ``<moment, w_mom> +
    <occ, w_occ>`` w.r.t. the differentiable ones of :data:`WRT` with ``create_graph`` (``w_mom / w_occ`` are leaves:
    their gradients are the second-order ``g2_gmom / g2_gocc``), then ``sum <first, cot>`` backward -- the force loss'
    shape."""
    mom, occ = fn(x)
    g = torch.Generator().manual_seed(seed)
    w_mom = (
        torch.randn(mom.shape, generator=g, dtype=torch.float64).to(mom.dtype).requires_grad_(True)
    )
    w_occ = (
        torch.randn(occ.shape, generator=g, dtype=torch.float64).to(occ.dtype).requires_grad_(True)
    )
    wrt = [x[n] for n in WRT if x[n].requires_grad]
    firsts = torch.autograd.grad(
        (mom, occ), wrt, (w_mom, w_occ), create_graph=True, allow_unused=True
    )
    firsts = [torch.zeros_like(t) if f is None else f for f, t in zip(firsts, wrt, strict=True)]
    cots = [torch.randn(f.shape, generator=g, dtype=torch.float64).to(f.dtype) for f in firsts]
    sum((f * c).sum() for f, c in zip(firsts, cots, strict=True)).backward()
    return w_mom, w_occ, firsts, cots


@pytest.mark.parametrize("capacity", [C, C + 8])
def test_first_order_backward_is_the_bwd_full_call_bitwise(recorder, capacity):
    """No create_graph: exactly [forward, backward] kernel calls and the gradients ARE the backward kernel's outputs (the narrow list's slice, the per-pack
    ``deparams`` summed) -- bitwise."""
    x = _inputs()
    mom, occ = _apply(x, capacity)
    g = torch.Generator().manual_seed(5)
    (
        (mom * torch.randn(mom.shape, generator=g)).sum()
        + (occ * torch.randn(occ.shape, generator=g)).sum()
    ).backward()
    assert recorder.names() == [FWD, BWD]
    ba = recorder.args(BWD)
    deparams, d_nd, dpos = ba[17:]
    assert torch.equal(x["nbr_disp"].grad, d_nd[:, :, :C]) and x["nbr_disp"].grad.is_contiguous()
    assert torch.equal(x["pos"].grad, dpos)
    assert torch.equal(x["eparams"].grad, deparams.sum(0))
    assert ba[11] == 1 and ba[12] == 1


def test_first_order_records_no_graph(recorder, monkeypatch):
    """Inside a plain backward the inner function's outputs carry no graph and nothing calls a double-backward kernel."""
    x = _inputs()
    seen = {}
    orig = dm._DmListMomentsBwd.apply

    def spy(*a):
        out = orig(*a)
        seen["requires_grad"] = [t.requires_grad for t in out]
        return out

    monkeypatch.setattr(dm._DmListMomentsBwd, "apply", spy)
    mom, _occ = _apply(x, C)
    mom.sum().backward()
    assert seen["requires_grad"] == [False] * 3
    assert recorder.names() == [FWD, BWD]


# ------------------------------------------------------------------------------------------- reference-math stand-ins
def _sa_pack(nd, dist, pos, amask, sid, centers, width, ep, gm, lc):
    """One pack of the moments kernels' contract, written independently of ``displacement_moments.dm_list_moments_rows_reference``: ``(occ
    (N, 2, M), moment (N, 2, M, 3))``. Group 0: the live list slots (self image included; the slot distance is
    ``|nbr_disp|`` on live non-self slots, the self / padding slots constant), group 1: same-sample pairs at the plain
    distance; the 8-width Gaussian skip; ``r = pos_i - pos_j (+ T)``; times the group mask."""

    def basis(d, grp):
        c, a, b = ep[grp, 0], ep[grp, 1], ep[grp, 2]
        x = d / c
        inside = x < 1.0
        xs = torch.where(inside, x, torch.full_like(x, 0.5)).clamp_min(1e-30)
        env = torch.where(inside, (1.0 - xs**a).clamp_min(0.0) ** b, torch.zeros_like(d))
        z = (d.unsqueeze(-1) - centers[grp]) / width[grp]
        gauss = torch.where(z.detach().abs() < 8.0, torch.exp(-0.5 * z * z), torch.zeros_like(z))
        return gauss * env.unsqueeze(-1)

    live = dist < 2.0 * lc
    lns = live & (dist > 0)
    cl = int(live.any(0).nonzero().max()) + 1 if bool(live.any()) else 1
    nd, dist, live, lns = nd[:, :cl], dist[:, :cl], live[:, :cl], lns[:, :cl]
    r0 = torch.where(lns.unsqueeze(-1), nd, nd.detach())
    d0 = torch.where(
        lns, torch.where(lns.unsqueeze(-1), nd, torch.ones_like(nd)).norm(dim=-1), dist
    )
    w0 = basis(d0, 0) * live.unsqueeze(-1)
    ok = amask > 0
    pair = ok[:, None] & ok[None, :] & (sid[:, None] == sid[None, :])
    r1 = pos[:, None, :] - pos[None, :, :]
    d1 = r1.square().sum(-1).clamp_min(1e-30).sqrt()
    w1 = basis(d1, 1) * pair.unsqueeze(-1)
    occ = torch.stack([w0.sum(1), w1.sum(1)], dim=1) * gm.unsqueeze(-1)
    mom = torch.stack(
        [torch.einsum("ncm,ncd->nmd", w0, r0), torch.einsum("njm,njd->nmd", w1, r1)], dim=1
    )
    return occ, mom * gm[..., None, None]


class _RefDmKernels:
    """``kernel`` stand-in whose moments kernels compute their contracts with :func:`_sa_pack` (pack by
    pack; autograd for the backward; a subclass adds the double backward); other kernel names go to the
    real loader."""

    def __init__(self, orig):
        self.orig = orig
        self.calls: list[str] = []

    def __call__(self, name, device=None, **kw):
        if name not in self._table():
            return self.orig(name, device, **kw)
        kern = self
        impl = kern._table()[name]

        class _K:
            def run(self, *args):
                kern.calls.append(name)
                impl(*args)

        return _K()

    def _table(self) -> dict:
        return {FWD: self._fwd, BWD: self._bwd}

    @staticmethod
    def _pack(x15, b, nd=None, pos=None, ep=None):
        return _sa_pack(
            x15[0][b] if nd is None else nd, x15[1][b], x15[3][b] if pos is None else pos, x15[4][b], x15[5][b],
            x15[6], x15[7], x15[8] if ep is None else ep, x15[9][b], x15[10],
        )  # fmt: skip

    @staticmethod
    def _leaves(x15, b):
        return [
            t.detach().clone().requires_grad_(True) for t in (x15[8], x15[0][b], x15[3][b])
        ]  # ep, nd, pos

    @classmethod
    def _fwd(cls, *a):
        x15, (occ, moment) = a[:15], a[15:]
        with torch.no_grad():
            for b in range(int(x15[1].shape[0])):
                occ[b], moment[b] = cls._pack(x15, b)

    @classmethod
    def _bwd(cls, *a):
        x15, (gocc, gmom), (deparams, d_nd, dpos) = a[:15], a[15:17], a[17:20]
        geom, pars = int(x15[11]) != 0, int(x15[12]) != 0
        for b in range(int(x15[1].shape[0])):
            with torch.enable_grad():
                ep, nd, ps = cls._leaves(x15, b)
                occ, mom = cls._pack(x15, b, nd, ps, ep)
                g = torch.autograd.grad(
                    (occ * gocc[b]).sum() + (mom * gmom[b]).sum(), [ep, nd, ps], allow_unused=True
                )
            g = [
                torch.zeros_like(t) if gi is None else gi
                for gi, t in zip(g, (ep, nd, ps), strict=True)
            ]
            deparams[b] = g[0] if pars else 0.0
            d_nd[b] = g[1] if geom else 0.0
            dpos[b] = g[2] if geom else 0.0


@pytest.fixture
def fp64_kernels(monkeypatch):
    """The wrapper at fp64 (buffers and operands) with the reference-math stand-ins."""
    kern = _RefDmKernels(ck.kernel)
    monkeypatch.setattr(ck, "kernel", kern)
    monkeypatch.setattr(dm, "_DM_F32", torch.float64)
    monkeypatch.setattr(dm, "_DM_DOUBLE_BACKWARD", None)
    return kern


def _dm_system(
    mode: str, seed: int = 0, n_pad: int = 32, cap: int = 96, packs=None, beta: float = 3.0
) -> dict:
    """Packs of small systems in fp64 (default two packs: one system, then two systems): a periodic crystal (group 1
    masked, as on periodic datasets) or a molecule (both groups live), image lists from
    ``lattice_neighbors_dense`` (6 A), frozen 128-centre grids over 0.8 x the caps 6 / 12 A."""
    from nvalchemi_models.models.chi._geometry.list_images import (
        lattice_neighbors_dense,
    )

    g = torch.Generator().manual_seed(seed)
    periodic = mode == "crystal"
    packs = packs or [[22], [12, 14]]
    p_ = len(packs)
    pos = torch.zeros(p_, n_pad, 3, dtype=torch.float64)
    cell = torch.zeros(p_, n_pad, 3, 3, dtype=torch.float64)
    amask = torch.zeros(p_, n_pad, dtype=torch.int32)
    sid = torch.full((p_, n_pad), -1, dtype=torch.int32)
    for p, sizes in enumerate(packs):
        a = 0
        for si, n in enumerate(sizes):
            side = (n / 0.06) ** (1.0 / 3.0)
            pts: list[torch.Tensor] = []
            while (
                len(pts) < n
            ):  # no pair closer than 1.2 A (minimum image): smooth, well-conditioned derivatives
                c = torch.rand(3, generator=g, dtype=torch.float64) * side
                d = [c - t for t in pts]
                d = [v - torch.round(v / side) * side for v in d] if periodic else d
                if all(float(v.norm()) > 1.2 for v in d):
                    pts.append(c)
            pos[p, a : a + n] = torch.stack(pts)
            cell[p, a : a + n] = torch.eye(3, dtype=torch.float64) * (side if periodic else 100.0)
            amask[p, a : a + n] = 1
            sid[p, a : a + n] = si
            a += n
    cell[amask == 0] = torch.eye(3, dtype=torch.float64)
    inv = torch.linalg.inv(cell)
    pbc = torch.full((p_, n_pad, 3), 1.0 if periodic else 0.0, dtype=torch.float64)
    disp, dist, col, cnt = lattice_neighbors_dense(
        pos, cell, inv, pbc, amask, sid, capacity=cap, cutoff=6.0
    )
    assert int(cnt.max()) <= cap and int(cnt.max()) > 4
    am = amask.to(torch.float64)
    sp0, sp1 = 0.8 * 6.0 / (M - 1), 0.8 * 12.0 / (M - 1)
    return {
        "nbr_disp": disp.clone().requires_grad_(True),
        "nbr_dist": dist,
        "nbr_col": col.to(torch.int32),
        "pos": pos.clone().requires_grad_(True),
        "amask": amask,
        "sid": sid,
        "centers": torch.stack([torch.linspace(0, 4.8, M), torch.linspace(0, 9.6, M)]).to(
            torch.float64
        ),
        "width": torch.stack([torch.full((M,), 3.0 * sp0), torch.full((M,), 3.0 * sp1)]).to(
            torch.float64
        ),
        "eparams": torch.tensor(
            [[5.0, 2.5, beta], [9.0, 2.0, beta]], dtype=torch.float64
        ).requires_grad_(True),
        "group_mask": torch.stack([am, am * (0.0 if periodic else 1.0)], dim=-1),
        "list_cutoff": 6.0,
        "tile_rowptr": torch.zeros(p_, 2, dtype=torch.int32),
        "tile_cols": torch.full((p_, 1), -1, dtype=torch.int32),
    }


def _reference(x: dict):
    """The pure torch reference (autograd end to end): ``(moment, occ)`` from ``dm_list_moments_rows_reference``."""
    occs, moms = [], []
    for b in range(int(x["nbr_dist"].shape[0])):
        o, m = dm.dm_list_moments_rows_reference(
            x["nbr_disp"][b], x["nbr_dist"][b], x["pos"][b], x["amask"][b], x["sid"][b], x["centers"], x["width"],
            x["eparams"], x["group_mask"][b], x["list_cutoff"], slice(None), precision="bf16",
        )  # fmt: skip
        occs.append(o)
        moms.append(m)
    return torch.stack(moms), torch.stack(occs)


def _close(a, b, rtol=1e-9):
    scale = max(float(b.abs().max()), 1e-30)
    return float((a - b).abs().max()) <= rtol * scale


def _grads(x, w_mom, w_occ) -> dict:
    g = {
        n: torch.zeros_like(x[n]) if x[n].grad is None else x[n].grad.clone() for n in WRT
    }  # the reference skips
    return g | {
        "gmom": w_mom.grad.clone(),
        "gocc": w_occ.grad.clone(),
    }  # a masked group 1 (no pos graph at all)


def test_nothing_registered_runs_the_reference_and_first_order_still_runs(recorder):
    """With no double-backward kernel registered, a ``create_graph`` backward runs the torch reference (no missing-kernel error)
    and the first-order kernels are the only kernel calls."""
    x = _inputs()
    mom, _occ = _apply(x, C)
    firsts = torch.autograd.grad(mom.sum(), [x["nbr_disp"], x["pos"]], create_graph=True)
    sum(f.sum() for f in firsts).backward()
    assert recorder.names() == [FWD, BWD]
    assert all(torch.isfinite(x[n].grad).all() for n in ("nbr_disp", "pos"))
    mom, _occ = _apply(_inputs(), C)
    mom.sum().backward()


def test_wrapper_reference_mode_matches(fp64_kernels):
    """Nothing registered (the A/B anchor): the wrapper's own HVP, no double-backward kernel call, the same gradients as
    double autograd of the pure torch reference."""
    x = _dm_system("molecule", seed=1)
    _first_and_second(lambda y: _apply(y, 96), x)
    assert fp64_kernels.calls == [FWD, BWD]
    got = {n: x[n].grad.clone() for n in WRT}
    for n in WRT:
        x[n].grad = None
    _first_and_second(_reference, x)
    for n in WRT:
        assert _close(got[n], x[n].grad), n
