# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU emulation of the CONTROL FLOW of the list-attention backward's multi-pack dense pass (P > 1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

BK = 64  # keys per CTA
BQ = 64  # rows per step
CSR_TILE = 128
_BIG = float("inf")


@dataclass
class DenseDqEmulation:
    stale_steps: list[tuple[int, int, int, int]] = field(
        default_factory=list
    )  # (pack, dense head, key block, step)
    visited_steps: int = 0
    dq: torch.Tensor | None = None  # (P, HD, N, DH) when K / dS are given


def _ranges(ids: list[int], pos: torch.Tensor, ok: list[bool]) -> tuple:
    """``block_ranges`` of one 32-entry half: (min id, max id, box lo, box hi); an empty half gives min > max."""
    sel = [i for i, o in enumerate(ok) if o]
    if not sel:
        return (
            _BIG,
            -_BIG,
            torch.full((3,), _BIG, dtype=torch.float64),
            torch.full((3,), -_BIG, dtype=torch.float64),
        )
    s = [ids[i] for i in sel]
    p = pos[sel].to(torch.float64)
    return (float(min(s)), float(max(s)), p.amin(0), p.amax(0))


def _meet(r: tuple, k: tuple, cut2: float) -> bool:
    """``blocks_meet_half``."""
    rlo, rhi, rbl, rbh = r
    klo, khi, kbl, kbh = k
    if not (rlo <= rhi and klo <= khi and rlo <= khi and klo <= rhi):
        return False
    g = torch.clamp(torch.maximum(rbl - kbh, kbl - rbh), min=0.0)
    return float((g * g).sum()) < cut2


def _span(vals: list[int], smin: float, smax: float) -> tuple[int, int]:
    """``sid_span64``: [first, last + 1) of the entries with smin <= v <= smax; (64, 0) when there is none."""
    idx = [i for i, v in enumerate(vals) if smin <= v <= smax]
    return (min(idx), max(idx) + 1) if idx else (64, 0)


def emulate_dense_dq(
    amask: torch.Tensor,  # (P, N) int
    sid: torch.Tensor,  # (P, N) int: the ids the KERNEL receives
    hm_dense: torch.Tensor,  # (P, N, HD) the dense heads' head mask (0 / 1)
    pos: torch.Tensor,  # (P, N, 3)
    tile_rowptr: torch.Tensor,  # (P, TR + 1)
    tile_cols: torch.Tensor,  # (P, W)
    cutoff: float,  # the dense group's cutoff (params[1, 0])
    k: torch.Tensor | None = None,  # (P, HD, N, DH)
    ds: torch.Tensor | None = None,  # (P, HD, N keys, N rows)
    residue: torch.Tensor
    | None = None,  # (DH, BQ) stale accumulator contents before a CTA's first dQ^T partial
) -> DenseDqEmulation:
    p_, n_ = sid.shape
    hd_n = hm_dense.shape[-1]
    tr = (n_ + CSR_TILE - 1) // CSR_TILE
    nkb = (n_ + BK - 1) // BK
    cut2 = cutoff * cutoff * 1.0001
    out = DenseDqEmulation()
    if k is not None:
        out.dq = torch.zeros(p_, hd_n, n_, k.shape[-1], dtype=torch.float64)
    am = amask.tolist()
    sd = sid.tolist()
    for p in range(p_):
        rp = tile_rowptr[p].tolist()
        tc = tile_cols[p].tolist()
        for hd in range(hd_n):
            hm = hm_dense[p, :, hd].tolist()
            for kb in range(nkb):
                c0 = kb * BK
                # k_dflg: the key block's id range (live keys: amask and id >= 0), then a bit per row step
                kids = [
                    sd[p][j] for j in range(c0, min(c0 + BK, n_)) if am[p][j] != 0 and sd[p][j] >= 0
                ]
                klo_f, khi_f = (min(kids), max(kids)) if kids else (2**31 - 1, -1)
                rst = kb % tr
                fw = 0
                for jst in range(min(2 * tr, 31)):
                    rb, rt = jst % 2, jst // 2 + rst
                    rt = rt - tr if rt >= tr else rt
                    for r in range(rt * CSR_TILE + rb * BQ, min(rt * CSR_TILE + rb * BQ + BQ, n_)):
                        if am[p][r] != 0 and klo_f <= sd[p][r] <= khi_f and hm[r] != 0:
                            fw |= 1 << jst
                            break
                if 2 * tr > 31:
                    fw |= 1 << 31
                # k_dtc: dense_live, the row-tile bitmap of this key tile, the key metadata
                if rp[tr] == 0 or fw == 0:
                    continue
                ktile = c0 // CSR_TILE
                bits = [ktile in tc[rp[rt] : rp[rt + 1]] for rt in range(tr)]
                ks = []
                for t in range(BK):
                    j = c0 + t
                    ks.append(sd[p][j] if j < n_ and am[p][j] != 0 and sd[p][j] >= 0 else -2)
                kpos = torch.zeros(BK, 3, dtype=torch.float64)
                nk = min(BK, n_ - c0)
                kpos[:nk] = pos[p, c0 : c0 + nk].to(torch.float64)
                kr = [
                    _ranges(
                        ks[h * 32 : h * 32 + 32],
                        kpos[h * 32 : h * 32 + 32],
                        [x >= 0 for x in ks[h * 32 : h * 32 + 32]],
                    )
                    for h in range(2)
                ]
                kv_n = 0
                acc = None if residue is None else residue.to(torch.float64).clone()
                for jst in range(2 * tr):
                    rb, rt = jst % 2, jst // 2 + rst
                    rt = rt - tr if rt >= tr else rt
                    wbit = bits[rt] and (fw >> min(jst, 31)) & 1
                    if rb == 1 and kv_n > 0:
                        wbit = 1
                    if not wbit:
                        continue
                    r0b = rt * CSR_TILE + rb * BQ
                    rs, rpos = [], torch.zeros(BQ, 3, dtype=torch.float64)
                    for t in range(BQ):
                        r = r0b + t
                        live_r = r < n_ and am[p][r] != 0 and hm[r] != 0 and sd[p][r] >= 0
                        rs.append(sd[p][r] if live_r else -1)
                        if r < n_:
                            rpos[t] = pos[p, r].to(torch.float64)
                    rr = [
                        _ranges(
                            rs[h * 32 : h * 32 + 32],
                            rpos[h * 32 : h * 32 + 32],
                            [x >= 0 for x in rs[h * 32 : h * 32 + 32]],
                        )
                        for h in range(2)
                    ]
                    live = any(_meet(rr[a], kr[b], cut2) for a in range(2) for b in range(2))
                    if live:
                        out.visited_steps += 1
                        klo_i, khi_i = min(kr[0][0], kr[1][0]), max(kr[0][1], kr[1][1])
                        rlo_i, rhi_i = min(rr[0][0], rr[1][0]), max(rr[0][1], rr[1][1])
                        r_lo, r_hi = _span(rs, klo_i, khi_i)
                        c_lo, c_hi = _span(ks, rlo_i, rhi_i)
                        kr_lo, kr_hi = r_lo // 16, (r_hi + 15) // 16
                        kc_lo, kc_hi = c_lo // 16, (c_hi + 15) // 16
                        if kc_lo >= kc_hi:
                            out.stale_steps.append((p, hd, kb, jst))
                        if k is not None:
                            nrow = min(BQ, n_ - r0b)
                            if (
                                kc_lo < kc_hi
                            ):  # fresh dQ^T partial over the key span (16-key chunks)
                                j0, j1 = c0 + kc_lo * 16, min(c0 + kc_hi * 16, n_)
                                part = torch.zeros(k.shape[-1], BQ, dtype=torch.float64)
                                part[:, :nrow] = k[p, hd, j0:j1].to(torch.float64).T @ ds[
                                    p, hd, j0:j1, r0b : r0b + nrow
                                ].to(torch.float64)
                                acc = part
                            if (
                                acc is not None
                            ):  # the atomics: every live row of the step, fresh or stale
                                for t in range(nrow):
                                    if rs[t] >= 0:
                                        out.dq[p, hd, r0b + t] += acc[:, t]
                        if kr_lo < kr_hi:
                            kv_n += 1
                    if kv_n > 0 and rb == 1:
                        kv_n = 0
    return out
