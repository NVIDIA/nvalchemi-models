# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Periodic dense tables, contract v3 (tile-sparse): the torch reference (any device / dtype, autograd).

Contract v2 stores dense ``lb (N, N)`` and ``band (N, N, KB, 2)`` (O(N^2), KB = 16 images per pair, int32 indices). v3 stores only the KEPT
(row tile, column tile) pairs of a ``RT x CT`` tiling (the attention CTA's 128 rows, one 32-key block):

* ``rowptr (TR + 1,) int32`` / ``cols (nnz,) int32``: the tile CSR. A tile pair is kept when some periodic image of the column tile's bounding
  sphere is within ``c1`` of the row tile's bounding sphere (conservative: a dropped tile has no pair with an image inside the cutoff).
* ``lb (nnz, RT, CT)``: log B of every pair of a kept tile (``-inf`` = no core image or padding); natural-log units here (the kernels use log2).
* ``ent_off (nnz + 1,) int64`` / ``ent_pair (E,) int32`` (``r * CT + c``) / ``ent_t, ent_b (E,)``: the band images as ragged entries, grouped by tile, then by
  pair (row-major), then in shift order (the v2 slot order, so the accumulation order is v2's). No KB cap.

:func:`attention_fwd` is the dense heads' attention over the kept columns of each row tile; :func:`attention_bwd` is the FlashAttention-style backward
(it keeps only ``o`` and ``lse`` and recomputes the scores per tile; ``dlb`` / ``dent_t`` / ``dent_b`` are the table gradients, ``tables_bwd`` takes them to
``dpos`` / ``dcell``). The fp64 oracle is :func:`periodic_dense_reference.dense_attention_periodic` over the v2 tables."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nvalchemi_models.models.chi._layers.attention.list_attention import _HARD, _logit_cap
from tests.models.chi.kernels._oracles import periodic_dense as pdr

__all__ = [
    "RT",
    "CT",
    "TileTables",
    "attention_bwd",
    "attention_fwd",
    "build_tile_tables",
    "tile_keep",
    "tables_bwd",
]

RT = 128
CT = 32


@dataclass
class TileTables:
    n: int
    rt: int
    ct: int
    rowptr: torch.Tensor
    cols: torch.Tensor
    lb: torch.Tensor
    ent_off: torch.Tensor
    ent_pair: torch.Tensor
    ent_t: torch.Tensor
    ent_b: torch.Tensor

    @property
    def nnz(self) -> int:
        return int(self.cols.numel())

    def tile_ids(self, a: int) -> range:
        return range(int(self.rowptr[a]), int(self.rowptr[a + 1]))


def _spheres(pos: torch.Tensor, size: int):
    n = pos.shape[0]
    t = -(-n // size)
    cen, rad = [], []
    for i in range(t):
        p = pos[i * size : min(n, (i + 1) * size)]
        c = p.mean(0)
        cen.append(c)
        rad.append((p - c).norm(dim=-1).max())
    return torch.stack(cen), torch.stack(rad)


@torch.no_grad()
def tile_keep(
    pos, cell, shifts, c1: float, rt: int = RT, ct: int = CT, margin: float = 1e-6
) -> torch.Tensor:
    """``(TR, TC)`` bool: the (row tile, column tile) pairs some image of which can be inside ``c1`` (bounding-sphere test)."""
    cr, rr = _spheres(pos, rt)
    cc, rc = _spheres(pos, ct)
    off = shifts.to(cell.dtype) @ cell  # (S, 3)
    d = (cr[:, None, None, :] - cc[None, :, None, :] - off[None, None]).norm(dim=-1)  # (TR, TC, S)
    return (d - rr[:, None, None] - rc[None, :, None]).amin(-1) < c1 + margin


def build_tile_tables(
    pos, cell, prm, delta: float, shifts, *, rt: int = RT, ct: int = CT, cull: bool = True
) -> TileTables:
    """Count + scan + fill, per sample: ``pos (N, 3)`` (spatially sorted by the caller), ONE ``cell (3, 3)``, ``prm = [c1, alpha, beta, m]``."""
    n = int(pos.shape[0])
    tr, tc = -(-n // rt), -(-n // ct)
    keep = (
        tile_keep(pos, cell, shifts, float(prm[0]), rt, ct)
        if cull
        else torch.ones(tr, tc, dtype=torch.bool, device=pos.device)
    )
    rowptr, cols, lbs, offs, pairs, ts, bs = [0], [], [], [0], [], [], []
    for a in range(tr):
        r0, r1 = a * rt, min(n, (a + 1) * rt)
        for b in torch.nonzero(keep[a]).flatten().tolist():
            c0, c1_ = b * ct, min(n, (b + 1) * ct)
            valid = torch.ones(r1 - r0, c1_ - c0, dtype=torch.bool, device=pos.device)
            lB, tb, bb, cnt = pdr.pair_tables(
                pos[r0:r1], pos[c0:c1_], cell, shifts, valid, prm, delta, fold=False
            )  # the tiles keep the v2 band (contract v3 = the table route)
            lbs.append(F.pad(lB, (0, ct - (c1_ - c0), 0, rt - (r1 - r0)), value=float("-inf")))
            slot = torch.arange(tb.shape[-1], device=pos.device)[None, None] < cnt[..., None]
            rr, cc, _ = torch.nonzero(slot, as_tuple=True)
            pairs.append((rr * ct + cc).to(torch.int32))
            ts.append(tb[slot])
            bs.append(bb[slot])
            offs.append(offs[-1] + int(rr.numel()))
            cols.append(b)
        rowptr.append(len(cols))
    dev = pos.device
    return TileTables(
        n, rt, ct,
        torch.tensor(rowptr, dtype=torch.int32, device=dev), torch.tensor(cols, dtype=torch.int32, device=dev),
        torch.stack(lbs) if lbs else torch.empty(0, rt, ct, dtype=pos.dtype, device=dev),
        torch.tensor(offs, dtype=torch.int64, device=dev),
        torch.cat(pairs) if pairs else torch.empty(0, dtype=torch.int32, device=dev),
        torch.cat(ts) if ts else torch.empty(0, dtype=pos.dtype, device=dev),
        torch.cat(bs) if bs else torch.empty(0, dtype=pos.dtype, device=dev),
    )  # fmt: skip


def _dense_band(tt: TileTables, tid: int, h: int, w: int):
    """The tile's band images as dense ``(h, w, kb)`` (padding ``t = 0, b = -inf``) plus the index map (rows, cols, slots) of its entries."""
    e0, e1 = int(tt.ent_off[tid]), int(tt.ent_off[tid + 1])
    pair = tt.ent_pair[e0:e1].long()
    t, b = tt.ent_t[e0:e1], tt.ent_b[e0:e1]
    if e1 == e0:
        z = torch.zeros(h, w, 1, dtype=tt.lb.dtype, device=tt.lb.device)
        return z, torch.full_like(z, float("-inf")), (pair, pair, pair)
    first = torch.zeros_like(pair, dtype=torch.bool)
    first[0] = True
    first[1:] = pair[1:] != pair[:-1]
    start = torch.cummax(
        torch.where(first, torch.arange(pair.numel(), device=pair.device), torch.zeros_like(pair)),
        0,
    ).values
    slot = torch.arange(pair.numel(), device=pair.device) - start
    kb = int(slot.max()) + 1
    r, c = pair // tt.ct, pair % tt.ct
    tb = torch.zeros(h, w, kb, dtype=t.dtype, device=t.device)
    bb = torch.full((h, w, kb), float("-inf"), dtype=t.dtype, device=t.device)
    tb = tb.index_put((r, c, slot), t)
    bb = bb.index_put((r, c, slot), b)
    return tb, bb, (r, c, slot)


def _row_scores(q_r, k_all, scale, tt: TileTables, a: int, h: int):
    """Scores ``s (HD, h, K)`` of row tile ``a`` over its kept columns, and what the backward needs."""
    cols, ids = [], []
    for tid in tt.tile_ids(a):
        b = int(tt.cols[tid])
        c0, c1 = b * tt.ct, min(tt.n, (b + 1) * tt.ct)
        w = c1 - c0
        cols.append(torch.arange(c0, c1, device=q_r.device))
        ids.append((tid, w))
    if not cols:
        return None
    col = torch.cat(cols)
    x = torch.einsum("hid,hjd->hij", q_r, k_all[:, col]) * float(scale)
    return col, x, ids


def attention_fwd(q, k, v, scale, tt: TileTables, *, hard_floor: bool = True):
    """The dense heads of every row over the kept columns: ``q / k / v (HD, N, DH)`` -> ``o (N, HD, DH)``, ``lse (HD, N)``."""
    hd, n, dh = q.shape
    os_, ls = [], []
    for a in range(tt.rowptr.numel() - 1):
        r0, r1 = a * tt.rt, min(n, (a + 1) * tt.rt)
        h = r1 - r0
        col, x, ids = _row_scores(q[:, r0:r1], k, scale, tt, a, h)
        cap = _logit_cap(x)
        s_parts, o0 = [], 0
        for tid, w in ids:
            tb, bb, _ = _dense_band(tt, tid, h, w)
            s_parts.append(pdr.periodic_scores(cap[..., o0 : o0 + w], tt.lb[tid, :h, :w], tb, bb))
            o0 += w
        s = torch.cat(s_parts, -1)
        if hard_floor:
            s = torch.where(torch.isfinite(s), s, torch.full_like(s, _HARD))
        p = torch.softmax(s, -1)
        os_.append(torch.einsum("hij,hjd->ihd", p, v[:, col]))
        ls.append(torch.logsumexp(s, -1))
    return torch.cat(os_, 0), torch.cat(ls, -1)


def attention_bwd(
    q, k, v, scale, tt: TileTables, o, lse, do, dlse=None, *, hard_floor: bool = True
):
    """FlashAttention-style backward: only ``o`` and ``lse`` are saved, ``P`` is recomputed per row tile from ``lse``. Returns
    ``dq, dk, dv`` and the table gradients ``dlb (nnz, RT, CT)``, ``dent_t``, ``dent_b`` (natural-log units, summed over the heads)."""
    hd, n, dh = q.shape
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    dlb = torch.zeros_like(tt.lb)
    dent_t, dent_b = torch.zeros_like(tt.ent_t), torch.zeros_like(tt.ent_b)
    big_d = (do * o).sum(-1).transpose(0, 1)  # (HD, N)
    for a in range(tt.rowptr.numel() - 1):
        r0, r1 = a * tt.rt, min(n, (a + 1) * tt.rt)
        h = r1 - r0
        res = _row_scores(q[:, r0:r1], k, scale, tt, a, h)
        if res is None:
            continue
        col, x, ids = res
        xg = x.detach().requires_grad_(True)
        with torch.enable_grad():
            cap = _logit_cap(xg)
            capp = torch.autograd.grad(cap.sum(), xg)[0]
        cap = cap.detach()
        dense = []
        o0 = 0
        s_parts = []
        for tid, w in ids:
            tb, bb, ix = _dense_band(tt, tid, h, w)
            c = cap[..., o0 : o0 + w]
            s_parts.append(pdr.periodic_scores(c, tt.lb[tid, :h, :w], tb, bb))
            dense.append((tid, w, tb, bb, ix, c))
            o0 += w
        s = torch.cat(s_parts, -1)
        fin = torch.isfinite(s)
        s_h = torch.where(fin, s, torch.full_like(s, _HARD)) if hard_floor else s
        p = torch.exp(s_h - lse[:, r0:r1, None])
        do_r = do[r0:r1].transpose(0, 1)  # (HD, h, DH)
        dp = torch.einsum("hid,hjd->hij", do_r, v[:, col])
        ds = p * (dp - big_d[:, r0:r1, None])
        if dlse is not None:
            ds = ds + dlse[:, r0:r1, None] * p
        ds = torch.where(fin, ds, torch.zeros_like(ds))
        s_f = torch.where(fin, s, torch.zeros_like(s))
        dc = torch.zeros_like(ds)
        o0 = 0
        for tid, w, tb, bb, (rr, cc, ss), c in dense:
            sl = slice(o0, o0 + w)
            wc = torch.exp(c + tt.lb[tid, :h, :w] - s_f[..., sl])
            wb = torch.exp(tb * c[..., None] + bb - s_f[..., sl, None])
            wc = torch.nan_to_num(wc, nan=0.0)
            wb = torch.nan_to_num(wb, nan=0.0)
            dsl = ds[..., sl]
            dc[..., sl] = dsl * (wc + (tb * wb).sum(-1))
            dlb[tid, :h, :w] = (dsl * wc).sum(0)
            gb = dsl[..., None] * wb  # (HD, h, w, kb)
            e0 = int(tt.ent_off[tid])
            if rr.numel():
                dent_b[e0 : e0 + rr.numel()] = gb.sum(0)[rr, cc, ss]
                dent_t[e0 : e0 + rr.numel()] = (gb * c[..., None]).sum(0)[rr, cc, ss]
            o0 += w
        dx = dc * capp * float(scale)
        dq[:, r0:r1] += torch.einsum("hij,hjd->hid", dx, k[:, col])
        dk.index_add_(1, col, torch.einsum("hij,hid->hjd", dx, q[:, r0:r1]))
        dv.index_add_(1, col, torch.einsum("hij,hid->hjd", p, do_r))
    return dq, dk, dv, dlb, dent_t, dent_b


def tables_bwd(
    pos, cell, prm, delta, shifts, tt_fn_args, dlb, dent_t, dent_b, *, rt: int = RT, ct: int = CT
):
    """``dpos``, ``dcell`` of the tile tables from the table gradients (autograd through the build; the kernels' tables backward computes the same)."""
    pos = pos.detach().requires_grad_(True)
    cell = cell.detach().requires_grad_(True)
    with torch.enable_grad():
        tt = build_tile_tables(pos, cell, prm, delta, shifts, rt=rt, ct=ct, **tt_fn_args)
        fin = torch.isfinite(tt.lb)
        loss = (
            (torch.where(fin, tt.lb, torch.zeros_like(tt.lb)) * dlb).sum()
            + (tt.ent_t * dent_t).sum()
            + (tt.ent_b * dent_b).sum()
        )
        return torch.autograd.grad(loss, (pos, cell), allow_unused=True)
