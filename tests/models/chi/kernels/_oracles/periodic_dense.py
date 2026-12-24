# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dense heads' EXACT periodic image sum as a per-pair score function (torch reference, any device / dtype, autograd).

The dense score of an image pair is ``t(d_L) cap(x_ij) + b(d_L)`` (the smooth contract, ``list_attention_reference._dense_tile``):
the key / value and ``x_ij = scale q_i . k_j`` are image-independent, so the image sum over ``L`` collapses into ONE score per
pair (i, j)::

    s_ij(c) = log sum_L exp(t_L c + b_L),   c = cap(x_ij)
            = log( exp(c) B_ij + sum_{band k} exp(t_k c + b_k) )

with ``B_ij = sum_{core L} exp(b_L)`` over the CORE images (``t_L = 1``: ``d_L <= c1 - delta``) and the few BAND images
(``0 < t < 1``: ``c1 - delta < d_L < c1``) kept explicitly. Images beyond ``c1`` score the hard mask (``exp(-1e4) = 0``) and
drop out. The attention over the home columns with this score equals plain dense attention over every column copy
``(j, L)`` (``geometry/image_columns.py``): ``softmax_j s_ij`` weighs ``v_j`` with ``sum_L exp(score_ijL)``.

:func:`pair_tables` builds ``(log B, band t, band b, band count)`` per pair (head-independent: one table per layer's
envelope); :func:`periodic_scores` evaluates ``s_ij(c)`` from them; :func:`dense_attention_periodic` is the dense heads'
attention of a set of rows over the home columns. The kernels' periodic mode consumes the same tables."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._layers.attention.list_attention import (
    _HARD,
    _envelope,
    _logit_cap,
    _taper,
)

__all__ = ["dense_attention_periodic", "pair_tables", "periodic_scores", "shift_grid"]


def shift_grid(inv: torch.Tensor, pbc: torch.Tensor, cutoff: float) -> torch.Tensor:
    """``(S, 3)`` all integer shifts a pair of home-cell atoms can need for an image within ``cutoff`` (incl. 0):
    ``|n_k| <= ceil(c |C^-1[:, k]|) + 1`` on the periodic axes."""
    nb = (torch.ceil(cutoff * inv.norm(dim=-2)).to(torch.int64) + 1) * (pbc > 0.5).to(torch.int64)
    rng = [torch.arange(-int(b), int(b) + 1, device=inv.device) for b in nb.tolist()]
    return torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)


def pair_tables(
    pos_r: torch.Tensor, pos_c: torch.Tensor, cell: torch.Tensor, shifts: torch.Tensor, valid: torch.Tensor,
    prm: torch.Tensor, delta: float, k_band: int | None = None, fold: bool = True,
):  # fmt: skip
    """Per pair of rows ``pos_r (R, 3)`` x columns ``pos_c (K, 3)`` of ONE periodic sample (``cell (3, 3)``, ``shifts (S, 3)``):
    ``logB (R, K)`` (``-inf`` without a core image), the band images' ``t / b (R, K, k_band)`` (padding: ``t = 0, b = -inf``)
    and their count ``(R, K)``. ``valid (R, K)``: the pair takes part (same sample, live atoms). ``prm = [c1, alpha, beta, m]``.
    ``k_band`` = None: the largest count in the call. ``fold`` (default, contract v3): no band images (every image inside c1 is core).
    Differentiable in the positions, the cell and ``prm``."""
    c1, a1, b1, m = prm[0], prm[1], prm[2], prm[3]
    r = (
        pos_r[:, None, None, :]
        - pos_c[None, :, None, :]
        - (shifts.to(cell.dtype) @ cell)[None, None, :, :]
    )  # (R, K, S, 3)
    d2 = r.square().sum(-1)
    d = torch.where(d2.detach() <= 1e-12, torch.zeros_like(d2), d2.clamp_min(1e-12).sqrt())
    env = _envelope(d, c1, a1, b1)
    inside = (env > 0) & valid[:, :, None]
    b = m * (1.0 - env)
    t = _taper(d, c1, float(delta))
    # contract v3: every image inside c1 is a core image (t = 1), the band stays empty;
    # ``fold=False``: the v2 split (core t = 1 at d <= c1 - delta, band 0 < t < 1) the tiles route keeps until the route decision
    core = inside if fold else inside & (t >= 1.0)
    band = inside & ~core
    neg = torch.full_like(b, float("-inf"))
    logB = torch.logsumexp(torch.where(core, b, neg), dim=-1)
    count = band.sum(-1)
    kb = int(count.max()) if k_band is None else int(k_band)
    kb = max(kb, 1)
    # the band images first along S (a stable sort of the band flag), then the first kb of them
    order = torch.argsort((~band).to(torch.int8), dim=-1, stable=True)[..., :kb]
    tb = torch.gather(torch.where(band, t, torch.zeros_like(t)), -1, order)
    bb = torch.gather(torch.where(band, b, neg), -1, order)
    return logB, tb, bb, count


def periodic_scores(
    c: torch.Tensor, logB: torch.Tensor, tb: torch.Tensor, bb: torch.Tensor
) -> torch.Tensor:
    """``s = log(exp(c + logB) + sum_k exp(tb_k c + bb_k))``; ``c (..., R, K)`` per head, the tables broadcast over the heads.
    ``-inf`` where the pair has no image inside the cutoff."""
    terms = torch.cat([(c + logB).unsqueeze(-1), tb * c.unsqueeze(-1) + bb], dim=-1)
    ok = torch.isfinite(terms)
    # NaN-safe: logsumexp over an all -inf row (a pair without an image) has a NaN gradient, so reduce finite stand-ins and mask the result
    s = torch.logsumexp(torch.where(ok, terms, torch.full_like(terms, -1.0e30)), dim=-1)
    return torch.where(ok.any(-1), s, torch.full_like(s, float("-inf")))


def dense_attention_periodic(q_rows, k_d, v_d, scale, tables, *, hard_floor: bool = True):
    """The dense heads of a set of rows over the home columns with the periodic pair score: ``q_rows (HD, R, DH)``,
    ``k_d / v_d (HD, K, DH)``, ``tables`` = :func:`pair_tables`'s first three outputs. ``o (R, HD, DH)``, ``lse (HD, R)``.
    ``hard_floor``: a pair with no image inside the cutoff scores the hard mask (as the plain dense pair beyond c1 does)
    instead of ``-inf``, so a row whose every pair is outside keeps finite weights."""
    logB, tb, bb = tables
    x = torch.einsum("hid,hjd->hij", q_rows, k_d) * float(scale)
    s = periodic_scores(_logit_cap(x), logB, tb, bb)
    if hard_floor:
        s = torch.where(torch.isfinite(s), s, torch.full_like(s, _HARD))
    p = torch.softmax(s, dim=-1)
    return torch.einsum("hij,hjd->ihd", p, v_d), torch.logsumexp(s, dim=-1)


LOG2E = 1.4426950408889634


def pack_tables(pos, cell, pbc, sid, amask, prm, delta: float, kb: int, *, pad_cols: int = 4):
    """The kernels' table layout (``README`` of the periodic dense problems; shared with the native table build):
    ``lb (P, N, NCp) fp32`` = log2 B (log2 units), ``band (P, N, NCp, kb, 2) fp32`` = ``[t, b log2(e)]`` pairs (padding
    ``t = 0, b = -inf``), ``count (P, N, NCp) int32`` band images per pair. Invalid pairs (other sample, dead atom) and
    pairs without a core image: ``lb = -inf``. ``pos (P, N, 3)``, ``cell (P, N, 3, 3)`` / ``pbc (P, N, 3)`` per atom (the
    ``LatticeGeom`` layout), ``sid / amask (P, N)``. Columns padded to a multiple of ``pad_cols`` (16 bytes) with invalid
    pairs. Raises when a pair has more than ``kb`` band images (the capacity refusal)."""
    p_, n = int(pos.shape[0]), int(pos.shape[1])
    ncp = -(-n // pad_cols) * pad_cols
    dt = pos.dtype
    lb = torch.full((p_, n, ncp), float("-inf"), dtype=dt, device=pos.device)
    band = torch.zeros((p_, n, ncp, kb, 2), dtype=dt, device=pos.device)
    band[..., 1] = float("-inf")
    count = torch.zeros((p_, n, ncp), dtype=torch.int32, device=pos.device)
    for b in range(p_):
        live = (amask[b] > 0) & (sid[b] >= 0)
        for s in torch.unique(sid[b][live]).tolist():
            idx = torch.nonzero(live & (sid[b] == s)).flatten()
            a0 = int(idx[0])
            c = cell[b, a0]
            shifts = (
                shift_grid(torch.linalg.inv(c), pbc[b, a0], float(prm[0]))
                if bool((pbc[b, a0] > 0.5).any())
                else torch.zeros(1, 3, dtype=torch.int64, device=pos.device)
            )
            ps = pos[b, idx]
            valid = torch.ones(idx.numel(), idx.numel(), dtype=torch.bool, device=pos.device)
            lB, tb, bb, cnt = pair_tables(ps, ps, c, shifts, valid, prm, delta, k_band=kb)
            if int(cnt.max()) > kb:
                raise RuntimeError(
                    f"periodic dense tables: a pair has {int(cnt.max())} band images > the kernel's {kb} slots "
                    "(model.dense_periodic: image_sum on canonical execution serves it)"
                )
            ii, jj = idx[:, None], idx[None, :]
            lb[b, ii, jj] = lB * LOG2E
            band[b, ii, jj, :, 0] = tb
            band[b, ii, jj, :, 1] = bb * LOG2E
            count[b, ii, jj] = cnt.to(torch.int32)
    return lb.to(torch.float32), band.to(torch.float32), count
