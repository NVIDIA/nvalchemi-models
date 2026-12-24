# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TEMPORARY torch tables backward of the tile-sparse periodic dense tables (contract v3, ``_kernels/<arch>/periodic_pair_tiles_build``): the table cotangents
(``dlb``, ``dent_t``, ``dent_b``: what the fused dense backward returns, w.r.t."""

from __future__ import annotations

import torch
from torch import Tensor

from nvalchemi_models.models.chi._layers.attention.list_attention import _envelope, _taper

__all__ = ["tables_bwd"]

RT = 128
CT = 32
LOG2E = 1.4426950408889634


def _block_tables(p, cell3, live, shifts, shift_ok, prm, delta, r0, r1, kbs):
    """Differentiable pair tables of the rows ``r0:r1`` against all columns: lb (rb, N) log2, band t / b (rb, N, kbs) (b log2e); the math of the build."""
    c1, a1, b1, m = prm[0], prm[1], prm[2], prm[3]
    sh = shifts.to(p.dtype)
    scs = sh[:, 0, None] * cell3[0] + sh[:, 1, None] * cell3[1] + sh[:, 2, None] * cell3[2]
    r = p[r0:r1, None, None, :] - p[None, :, None, :] - scs[None, None]
    d2 = r.square().sum(-1)
    d = torch.where(d2 <= 1e-12, torch.zeros_like(d2), d2.clamp_min(1e-12).sqrt())
    env = _envelope(d, c1, a1, b1)
    valid = (live[r0:r1, None] & live[None, :])[..., None] & shift_ok[None, None, :]
    inside = (env > 0) & valid
    b = m * (1.0 - env)
    t = _taper(d, c1, delta)
    core = inside & (d <= c1 - delta)
    band_m = inside & (d > c1 - delta)
    neg = torch.full_like(b, float("-inf"))
    mx = torch.where(core, b, neg).amax(-1, keepdim=True)
    safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx)).detach()
    ssum = torch.where(core, torch.exp(b - safe), torch.zeros_like(b)).sum(-1)
    has = core.any(-1)
    lbn = safe.squeeze(-1) + torch.log(torch.where(has, ssum, torch.ones_like(ssum)))
    lbv = torch.where(has, lbn * LOG2E, torch.zeros_like(lbn))
    c_ = band_m.sum(-1)
    order = torch.argsort((~band_m).to(torch.int8), dim=-1, stable=True)[..., :kbs]
    tb = torch.gather(torch.where(band_m, t, torch.zeros_like(t)), -1, order)
    bb = torch.gather(torch.where(band_m, b * LOG2E, torch.zeros_like(b)), -1, order)
    slot = torch.arange(kbs, device=p.device)[None, None] < c_[..., None]
    return (
        lbv,
        torch.where(slot, tb, torch.zeros_like(tb)),
        torch.where(slot, bb, torch.zeros_like(bb)),
    )


def tables_bwd(
    pos: Tensor,
    cell: Tensor,
    inv: Tensor,
    pbc: Tensor,
    amask: Tensor,
    sid: Tensor,
    prm: Tensor,
    delta: float,
    rowptr: Tensor,
    cols: Tensor,
    off: Tensor,
    pair: Tensor,
    counts: Tensor,
    dlb: Tensor,
    dent_t: Tensor,
    dent_b: Tensor,
    *,
    kbs: int = 32,
    nb_hint: tuple[int, int, int] | None = None,
    row_block: int = 64,
) -> tuple[Tensor, Tensor]:
    """``dpos (1, N, 3)``, ``dcell (1, 3, 3)`` of the table cotangents (``pos`` ... ``prm`` as the build's inputs, ``rowptr`` ... ``counts`` its outputs of ONE layer)."""
    dt = torch.float32
    n = int(pos.shape[1])
    dev = pos.device
    tr, tc = -(-n // RT), -(-n // CT)
    live = (amask[0] != 0) & (sid[0] >= 0)
    cell3 = cell[0, 0].to(dt)  # the first atom's cell (padding is last; one sample per pack)
    if nb_hint is not None:
        rng = [torch.arange(-int(b), int(b) + 1, device=dev) for b in nb_hint]
        shifts = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
        shift_ok = torch.ones(shifts.shape[0], dtype=torch.bool, device=dev)
    else:
        rng = [torch.arange(-4, 5, device=dev)] * 3
        shifts = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
        nb = (torch.ceil(prm[0] * inv[0].norm(dim=-2)) + 1) * (pbc[0] > 0.5)
        nb = nb.masked_fill(~live[:, None], 0.0).amax(0)
        shift_ok = (shifts.abs().to(nb.dtype) <= nb[None, :]).all(-1)
    cap_t, cap_e = cols.shape[1], pair.shape[1]
    ar_t = torch.arange(cap_t, device=dev)
    tvalid = ar_t < counts[0, 0]
    trow = (torch.searchsorted(rowptr[0].long(), ar_t, right=True) - 1).clamp(0, tr - 1)
    tcol = cols[0].long().clamp_min(0)
    ri = (trow[:, None, None] * RT + torch.arange(RT, device=dev)[None, :, None]).expand(
        cap_t, RT, CT
    )
    ci = (tcol[:, None, None] * CT + torch.arange(CT, device=dev)[None, None, :]).expand(
        cap_t, RT, CT
    )
    z = torch.zeros((), dtype=dt, device=dev)
    g_lb = torch.zeros(tr * RT, tc * CT, dtype=dt, device=dev)
    g_lb.index_put_(
        (ri.reshape(-1), ci.reshape(-1)),
        torch.where(tvalid[:, None, None], dlb[0].to(dt), z).reshape(-1),
        accumulate=True,
    )
    ar_e = torch.arange(cap_e, device=dev)
    evalid = ar_e < counts[0, 1]
    et = (torch.searchsorted(off[0].long(), ar_e, right=True) - 1).clamp(0, cap_t - 1)
    pr = pair[0].long()
    ei = trow[et] * RT + pr // CT
    ej = tcol[et] * CT + pr % CT
    key = et * (RT * CT) + pr
    start = torch.ones_like(key, dtype=torch.bool)
    start[1:] = key[1:] != key[:-1]
    first = torch.cummax(torch.where(start, ar_e, torch.zeros_like(ar_e)), 0).values
    slot = (ar_e - first).clamp(0, kbs - 1)
    g_t = torch.zeros(tr * RT, tc * CT, kbs, dtype=dt, device=dev)
    g_b = torch.zeros_like(g_t)
    g_t.index_put_((ei, ej, slot), torch.where(evalid, dent_t[0].to(dt), z), accumulate=True)
    g_b.index_put_((ei, ej, slot), torch.where(evalid, dent_b[0].to(dt), z), accumulate=True)
    p = pos[0].to(dt).detach().clone().requires_grad_(True)
    c3 = cell3.detach().clone().requires_grad_(True)
    prm_ = prm.to(dt)
    gpos = torch.zeros(n, 3, dtype=dt, device=dev)
    gcell = torch.zeros(3, 3, dtype=dt, device=dev)
    for r0 in range(0, n, row_block):
        r1 = min(n, r0 + row_block)
        with torch.enable_grad():
            lbv, tt, bb = _block_tables(
                p, c3, live, shifts, shift_ok, prm_, float(delta), r0, r1, kbs
            )
            loss = (
                (lbv * g_lb[r0:r1, :n]).sum()
                + (tt * g_t[r0:r1, :n]).sum()
                + (bb * g_b[r0:r1, :n]).sum()
            )
            gp, gc = torch.autograd.grad(loss, (p, c3))
        gpos = gpos + gp
        gcell = gcell + gc
    return gpos[None], gcell[None]
