# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense torch reference of the lattice-summed layer-0 moments (torch only).

The moment embedding's j-sum is linear, so the periodic-image loop nests inside it:

    occ[p,i,m] = sum_j sum_L g_m(d_ijL) env(d_ijL)
    moment[p,i,m,k] = sum_j sum_L g_m(d_ijL) env(d_ijL) (r_i - r_j + L)_k

:func:`lattice_moments_reference` evaluates that over a dense ``(P, N, N, S[, M])`` image table
(:func:`_image_table`), fully differentiable in positions, cells and the basis / envelope
parameters (twice, for the force loss). It is the oracle the moment kernels are checked
against and the fallback for a geometry that carries a gradient with no kernel in use; it
materialises every image of every pair, so it is for test-scale systems only.

Shift bounds are per sample and per cutoff: ``n_k = floor(c / w_k + 1/2)`` on each periodic
axis, with ``w_k = 1 / |C^-1[:, k]|`` the perpendicular cell width
(:func:`lattice_shift_bounds`), so a cell wider than ``2c`` gets ``n_k = 0`` (home image only)
and a 2D-periodic slab never shifts along its vacuum axis.

Torch only.
"""

from __future__ import annotations

import dataclasses

import torch

from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
from nvalchemi_models.models.chi._layers.attention.capacity import list_far
from nvalchemi_models.models.chi._layers.attention.state import ref_dtype as _ref_dtype

__all__ = [
    "lattice_moments_reference",
    "lattice_shift_bounds",
]


def _is_float(x) -> bool:
    return torch.is_tensor(x) and x.is_floating_point()


def lattice_shift_bounds(inv: torch.Tensor, pbc: torch.Tensor, cutoff: float) -> torch.Tensor:
    """``(..., 3)`` int64: shifts needed per axis so every image within ``cutoff``
    of a point whose wrapped fractional coordinate lies in ``[-1/2, 1/2]`` is
    enumerated. ``|C^-1[:, k]| = 1 / w_k`` (perpendicular width), and a wrapped
    coordinate ``f`` reaches ``|f + n| <= c / w`` for some ``f`` iff
    ``|n| <= c / w + 1/2``. Non-periodic axes get 0."""
    inv_norm = inv.norm(dim=-2)  # (..., 3): norm of column k
    n = torch.floor(cutoff * inv_norm + 0.5).to(torch.int64)
    return n * (pbc > 0.5).to(torch.int64)


def _image_table(lat: LatticeGeom, cutoff: float):
    """All candidate images for every pair: ``r (P,N,N,S,3)``, ``d (P,N,N,S)``,
    ``inside (P,N,N,S)`` (shift within the pair's per-sample bounds), ``home (S,)``.
    Dense; for small systems only."""
    pos, cell, inv, pbc = lat.pos, lat.cell, lat.inv, lat.pbc
    nmax = lattice_shift_bounds(inv.detach(), pbc, cutoff)  # (P, N, 3)
    n_global = int(nmax.max().item()) if nmax.numel() else 0
    rng = torch.arange(-n_global, n_global + 1, device=pos.device)
    shifts = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(
        -1, 3
    )  # (S, 3) int
    disp = pos[:, :, None, :] - pos[:, None, :, :]  # (P, N, N, 3)
    # Every image is r_L = disp + (L - n) cell_i with n the INTEGER wrap of the fractional
    # displacement (round half to even on periodic axes): piecewise constant, so ``inv`` only
    # decides n and carries no gradient -- the derivative convention of the lattice kernels
    # (d r / d pos_i = +I, d r / d pos_j = -I, d r / d cell_i[k, :] = (L - n)_k I). Same values
    # as wrapping through frac @ cell; differentiable in pos and cell.
    with torch.no_grad():
        frac = torch.einsum("bijd,bidk->bijk", disp, inv)
        n_wrap = torch.round(frac) * pbc[:, :, None, :]  # (P, N, N, 3)
    lshift = (
        shifts.to(cell.dtype)[None, None, None, :, :] - n_wrap[:, :, :, None, :]
    )  # (P, N, N, S, 3)
    r = disp[:, :, :, None, :] + torch.einsum("bijsk,bikd->bijsd", lshift, cell)  # (P, N, N, S, 3)
    # Gradient-safe distance: the self pair (d = 0) must not have an infinite derivative, and the
    # force loss differentiates this twice. ``clamp_min`` has zero gradient below the floor, so
    # the sqrt's 1/(2 sqrt(tiny)) never reaches the graph; values are unchanged (sqrt(1e-30) = 1e-15 A).
    d = torch.sqrt(r.square().sum(dim=-1).clamp_min(1e-30))
    inside = (shifts.abs()[None, None, :, :] <= nmax[:, :, None, :]).all(-1)  # (P, N, S)
    inside = inside[:, :, None, :].expand(-1, -1, pos.shape[1], -1)
    home = (shifts == 0).all(-1)  # (S,)
    return r, d, inside, home


def _valid_pairs(lat: LatticeGeom) -> torch.Tensor:
    am = lat.amask.bool()
    sid = lat.sid
    return (
        am[:, :, None]
        & am[:, None, :]
        & (sid[:, :, None] == sid[:, None, :])
        & (sid[:, :, None] >= 0)
    )


def _env(d: torch.Tensor, cutoff, alpha, beta) -> torch.Tensor:
    x = d / cutoff
    inside = x < 1.0
    # pow only ever sees a live argument (a dummy 0.5 beyond the cutoff, zeroed by the outer where):
    # x**alpha of a far pair can overflow fp32 and poison the (double) backward with inf * 0.
    xm = torch.where(inside, x, torch.full_like(x, 0.5))
    inner = (1.0 - xm.pow(alpha)).clamp(min=0.0)
    return torch.where(inside, inner.pow(beta), torch.zeros_like(d))


def lattice_moments_reference(
    lat: LatticeGeom,
    centers: torch.Tensor,
    width: torch.Tensor,
    eparams: torch.Tensor,
    *,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Image-summed l=1 / l=0 moments ``(moment (P,N,M,3), occ (P,N,M))``, dense and fully differentiable.

    ``moment`` sums ``g_m(d) env(d) (r_i - r_j + L)`` (the ``pos_i - pos_j`` convention; the caller
    applies its own sign). ``eparams`` is ``(3,)`` ``[cutoff, alpha, beta]`` of the disp envelope;
    ``width`` is already floored. ``precision``: the calling model's line.
    """
    odt = lat.pos.dtype
    # the high-precision line sums in fp64 (see ``_ref_dtype``); the bf16 line keeps its dtype
    dt = _ref_dtype(odt, precision)
    if dt != odt:
        lat = dataclasses.replace(
            lat,
            **{
                f.name: getattr(lat, f.name).to(dt)
                for f in dataclasses.fields(lat)
                if _is_float(getattr(lat, f.name))
            },
        )
        centers, width, eparams = centers.to(dt), width.to(dt), eparams.to(dt)
    cutoff, alpha, beta = eparams[0], eparams[1], eparams[2]
    r, d, inside, _home = _image_table(lat, float(cutoff.detach()))
    env = _env(d, cutoff, alpha, beta)
    valid = _valid_pairs(lat)[:, :, :, None] & inside & (d < cutoff)
    w = env * valid.to(env.dtype)  # (P, N, N, S)
    z = (d.unsqueeze(-1) - centers) / width  # (P, N, N, S, M)
    radial = torch.exp(-0.5 * z * z) * w.unsqueeze(-1)
    occ = radial.sum(dim=(2, 3))  # (P, N, M)
    moment = torch.einsum("pijsm,pijsk->pimk", radial, r)
    return moment.to(odt), occ.to(odt)


_DM_Z_SKIP = (
    8.0  # the kernels (and their oracle) drop Gaussian terms beyond 8 widths: the production skip
)
_DM_D2_TINY = (
    1e-30  # floor under |r|^2 before the square root of a group-1 pair (gradient-safe self pair)
)
_DM_REF_ROWS = 64  # row chunk of the reference (group 1 holds rows x N x M per chunk)


def _dm_envelope_reference(d, c, alpha, beta):
    """``(1 - (d / c)^alpha)^beta`` for ``d < c``, else 0, with ``d / c`` clamped away from 0 inside the pow (``pow(0,
    alpha)``'s exponent derivative is ``0 * log 0`` in a double backward)."""
    x = d / c
    inside = x < 1.0
    xm = torch.where(inside, x.clamp_min(1e-30), torch.full_like(x, 0.5))
    return torch.where(inside, (1.0 - xm.pow(alpha)).clamp(min=0.0).pow(beta), torch.zeros_like(d))


def _dm_gauss_env_reference(d, centers_g, width_g, eparams_g):
    """``(..., M)`` = ``g_m(d) env(d)`` with the 8-width skip."""
    env = _dm_envelope_reference(d, eparams_g[0], eparams_g[1], eparams_g[2])
    z = (d.unsqueeze(-1) - centers_g) / width_g
    g = torch.exp(-0.5 * z * z)
    g = torch.where(z.detach().abs() < _DM_Z_SKIP, g, torch.zeros_like(g))
    return g * env.unsqueeze(-1)


def dm_list_moments_rows_reference(
    nbr_disp,
    nbr_dist,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    rows,
    *,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The moments contract (dm_fwd-dm_dbl_bwd; ``dm_reference_r2._dm_rows`` on the relay) in torch, for the rows
    ``rows`` of ONE pack: ``(occ (R, 2, M), moment (R, 2, M, 3))``, ``r = pos_i - pos_j (+ T)`` (the kernels' sign).
    Group 0 over the image list (live slots ``dist < 2 list_cutoff`` incl. the self image; the slot distance is
    ``|nbr_disp|`` on live non-self slots, so ``d / d nbr_disp`` carries the distance dependence, as dm_bwd / dm_dbl_bwd fold it),
    group 1 over every same-sample pair at the plain distance ``sqrt(max(|r|^2, 1e-30))`` (non-periodic: molecules),
    both times ``group_mask``. Computes in ``nbr_disp``'s dtype (fp64 for fp32 on the six_term ``precision``, the calling model's line); the
    self slot and padding slots carry no gradient."""
    odt = nbr_disp.dtype
    dt = _ref_dtype(odt, precision)
    centers, width, eparams = centers.to(dt), width.to(dt), eparams.to(dt)
    far = list_far(list_cutoff)
    nd = nbr_disp[rows].to(dt)
    dist = nbr_dist[rows].to(dt)
    live = dist < far
    lns = live & (dist > 0)
    nd = torch.where(lns.unsqueeze(-1), nd, nd.detach())
    d0 = torch.where(
        lns,
        torch.linalg.vector_norm(torch.where(lns.unsqueeze(-1), nd, torch.ones_like(nd)), dim=-1),
        dist,
    )
    c_live = int(live.any(0).nonzero().max().item()) + 1 if bool(live.any()) else 1
    d0, nd, live = d0[:, :c_live], nd[:, :c_live], live[:, :c_live]
    w0 = _dm_gauss_env_reference(d0, centers[0], width[0], eparams[0]) * live.unsqueeze(-1).to(
        dt
    )  # (R, C', M)
    occ = [w0.sum(1)]
    mom = [torch.einsum("rcm,rcd->rmd", w0, nd)]
    gm = group_mask[rows].to(dt)  # (R, 2)
    if bool((gm[:, 1] != 0).any()):
        ok = amask.bool()
        valid = (
            ok[rows, None]
            & ok[None, :]
            & (sid[rows, None] == sid[None, :])
            & (sid[rows, None] >= 0)
        )  # (R, N)
        posf = pos.to(dt)
        r1 = posf[rows, None, :] - posf[None, :, :]  # (R, N, 3)
        d1 = torch.sqrt(r1.square().sum(-1).clamp_min(_DM_D2_TINY))
        w1 = _dm_gauss_env_reference(d1, centers[1], width[1], eparams[1]) * valid.unsqueeze(-1).to(
            dt
        )  # (R, N, M)
        occ.append(w1.sum(1))
        mom.append(torch.einsum("rnm,rnd->rmd", w1, r1))
    else:  # group 1 masked on every row (crystals): identically zero, no gradient
        occ.append(torch.zeros_like(occ[0]))
        mom.append(torch.zeros_like(mom[0]))
    return (torch.stack(occ, 1) * gm.unsqueeze(-1)).to(odt), (
        torch.stack(mom, 1) * gm[..., None, None]
    ).to(odt)


def dm_groups_moments_reference(
    nbr_disp,
    nbr_dist,
    rows_pos,
    rows_sid,
    pos,
    amask,
    sid,
    centers,
    widths,
    eparams,
    group_mask,
    list_cutoff,
    on,
    wide,
    *,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cutoff-group moments in torch for every pack, in ``nbr_disp``'s dtype and autograd-differentiable (positions,
    the list, the envelope parameters): ``(agg (P, R, sum M_g, 3), occ (P, R, sum M_g))`` with ``r = pos_i - pos_j
    (+ T)`` (the kernels' sign; the caller negates). The generalisation of :func:`dm_list_moments_rows_reference` to any
    group count / grid size: group ``g`` (``on[g]``) sums over the image list (``wide[g]`` False: live slots ``dist < 2
    list_cutoff``, the slot distance ``|nbr_disp|`` on live non-self slots) or over every same-sample column pair at
    the plain distance (``wide[g]``; non-periodic, dm_fwd's group-1 contract). ``rows_pos / rows_sid`` are the list rows'
    (graph parallelism: the owned rows), ``pos / amask / sid`` every column's. ``precision``: the calling model's line (fp64 compute for
    fp32 on the six_term line). Row-chunked by :data:`_DM_REF_ROWS`."""
    odt = nbr_disp.dtype
    dt = _ref_dtype(odt, precision)
    nbr_disp = nbr_disp.to(dt)
    p_, r_ = nbr_dist.shape[:2]
    far = list_far(list_cutoff)
    aggs, occs = [], []
    for g in range(len(centers)):
        m_g = int(centers[g].numel())
        if not on[g]:
            aggs.append(torch.zeros((p_, r_, m_g, 3), dtype=dt, device=nbr_disp.device))
            occs.append(torch.zeros((p_, r_, m_g), dtype=dt, device=nbr_disp.device))
            continue
        c_g, w_g, e_g = centers[g].to(dt), widths[g].to(dt), eparams[g].to(dt)
        pack_agg, pack_occ = [], []
        for b in range(p_):
            ch_agg, ch_occ = [], []
            for r0 in range(0, r_, _DM_REF_ROWS):
                rows = slice(r0, min(r_, r0 + _DM_REF_ROWS))
                if not wide[g]:
                    nd = nbr_disp[b, rows]
                    dist = nbr_dist[b, rows].to(dt)
                    live = dist < far
                    lns = live & (dist > 0)
                    nd = torch.where(lns.unsqueeze(-1), nd, nd.detach())
                    safe = torch.where(lns.unsqueeze(-1), nd, torch.ones_like(nd))
                    d0 = torch.where(lns, torch.linalg.vector_norm(safe, dim=-1), dist)
                    w = _dm_gauss_env_reference(d0, c_g, w_g, e_g) * live.unsqueeze(-1).to(
                        dt
                    )  # (R, C, M)
                    ch_occ.append(w.sum(1))
                    ch_agg.append(torch.einsum("rcm,rcd->rmd", w, nd))
                else:
                    ok = amask[b].bool()
                    rs = rows_sid[b, rows]
                    valid = (
                        ok[None, :] & (rs[:, None] == sid[b][None, :]) & (rs[:, None] >= 0)
                    )  # (R, N)
                    r1 = rows_pos[b, rows, None, :].to(dt) - pos[b][None, :, :].to(dt)  # (R, N, 3)
                    d1 = torch.sqrt(r1.square().sum(-1).clamp_min(_DM_D2_TINY))
                    w = _dm_gauss_env_reference(d1, c_g, w_g, e_g) * valid.unsqueeze(-1).to(
                        dt
                    )  # (R, N, M)
                    ch_occ.append(w.sum(1))
                    ch_agg.append(torch.einsum("rnm,rnd->rmd", w, r1))
            pack_agg.append(torch.cat(ch_agg, 0))
            pack_occ.append(torch.cat(ch_occ, 0))
        gm = group_mask[..., g].to(dt)
        aggs.append(torch.stack(pack_agg, 0) * gm[..., None, None])
        occs.append(torch.stack(pack_occ, 0) * gm[..., None])
    return torch.cat(aggs, dim=2).to(odt), torch.cat(occs, dim=2).to(odt)
