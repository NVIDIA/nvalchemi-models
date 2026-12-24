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

"""Torch reference of ``embedding_fwd`` (and the pieces the native chain shares): ported, op for op, from the model-side
``geometry.preprocess`` (cell glue), ``geometry.list_images.lattice_neighbors_dense`` (image list),
``tile_csr.build_tile_csr`` (dense path), the torch window-list builder and ``ChiEmbedding`` /
``DispBasisEmbedding._readout`` (the readout, atomic / node / charge / spin / dataset embeddings), plus the layer-0 input
RMSNorm. The kernel package may not import the model, hence the copy; the gates pin the two together bitwise.

Conventions: ``pos (P, N, 3)``, ``sample_id (P, N)`` raw ids with -1 = padding, atom mask ``sample_id >= 0``. The moments
use the layout: ``moment (P, N, G, NB, 3)`` / ``occ (P, N, G, NB)`` with the list's own sign
(``r = pos_i - pos_j + T``); the readout negates it (the model's ``agg = -moment``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nvalchemi_models.models.chi._backends.cute.attention.list_attention import kernel_precision
from nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments import (
    dm_groups_moments_reference,
)
from nvalchemi_models.models.chi._geometry.tiles.boxes import box_gap_dist, tile_boxes

__all__ = [
    "backward_readout",
    "cell_geometry_reference",
    "embed_nodes",
    "lattice_neighbors_reference",
    "moments_reference",
    "overflow_words_reference",
    "rms_norm",
    "tile_csr_reference",
]

_EPS = 1e-12
_N_CAP = 8  # a clamp on a ~3 A slab axis needs |n| up to 4-5


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``F.rms_norm(x, (D,), w, eps)``: what ``ChiRMSNorm`` computes (its cuDNN route is the same function)."""
    return F.rms_norm(x, (x.shape[-1],), w, eps)


# ------------------------------------------------------------------------------------------------ cell glue
def _cell_closed_form(cell64: torch.Tensor):
    u = torch.roll(cell64, -1, dims=-2)
    v = torch.roll(cell64, -2, dims=-2)
    adj = torch.roll(u, -1, dims=-1) * torch.roll(v, -2, dims=-1) - torch.roll(
        u, -2, dims=-1
    ) * torch.roll(v, -1, dims=-1)
    p = cell64[:, 0] * adj[:, 0]
    det = (p[:, 0] + p[:, 1]) + p[:, 2]
    sq = cell64 * cell64
    nrm = torch.sqrt((sq[..., 0] + sq[..., 1]) + sq[..., 2])
    scale = (nrm[:, 0] * nrm[:, 1]) * nrm[:, 2]
    return adj, det, scale


def cell_geometry_reference(
    cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor, singular_tol: float = 1e-6
):
    """``cell (S, 3, 3)``, ``pbc (S, 3)`` bool, ``sample_id (P, N)`` -> ``(reg_cell (S, 3, 3), reg_pbc (S, 3) bool,
    cell_pa (P, N, 3, 3), inv_pa (P, N, 3, 3), pbc_pa (P, N, 3) float)``: the singular-cell -> identity sentinel, the
    regularised cells' closed-form fp64 inverses and the per-atom tables (identity / identity / no PBC on padding)."""
    dt = cell.dtype
    adj, det, scale = _cell_closed_form(cell.to(torch.float64))
    singular = (det.abs() / scale.clamp(min=singular_tol)) < singular_tol
    sing3 = singular[:, None, None]
    eye = torch.eye(3, device=cell.device, dtype=dt).unsqueeze(0)
    reg_cell = torch.where(sing3, eye.expand_as(cell), cell)
    reg_pbc = pbc & ~singular.unsqueeze(-1)
    inv = adj.transpose(-1, -2) / torch.where(singular, torch.ones_like(det), det)[:, None, None]
    inv = torch.where(sing3, eye.to(torch.float64).expand_as(inv), inv).to(dt)
    device = reg_cell.device
    padded_cell = torch.cat([eye, reg_cell], dim=0)
    padded_inv = torch.cat([eye.to(inv.dtype), inv], dim=0)
    padded_pbc = torch.cat([torch.zeros(1, 3, dtype=reg_pbc.dtype, device=device), reg_pbc], dim=0)
    shifted = (sample_id + 1).clamp(min=0)
    return reg_cell, reg_pbc, padded_cell[shifted], padded_inv[shifted], padded_pbc[shifted].float()


# ------------------------------------------------------------------------------------------------ image list
def lattice_neighbors_reference(pos, cell, inv, pbc, amask, sid, capacity: int, cutoff: float):
    """Every periodic image inside ``cutoff`` per row atom: ``(nbr_disp (P,N,C,3), nbr_dist (P,N,C) [2 r_c in unused
    slots], nbr_col (P,N,C) int32, nbr_cnt (P,N) int32 TRUE count)``. O(N^2 x images) with a Python loop over rows:
    test / small-system scale (the model's ``lattice_neighbors_dense``)."""
    device, dt = pos.device, pos.dtype
    P, N = pos.shape[0], pos.shape[1]
    C = int(capacity)
    far = 2.0 * cutoff
    disp_raw = pos[:, :, None, :] - pos[:, None, :, :]
    frac = torch.einsum("bijd,bidk->bijk", disp_raw, inv)
    fw = frac - torch.round(frac) * pbc[:, :, None, :]
    base = torch.einsum("bijk,bikd->bijd", fw, cell)
    recip = inv.norm(dim=2)
    nmax = torch.floor(cutoff * recip + 0.5).clamp(max=float(_N_CAP))
    nmax = (nmax * pbc).to(torch.int64)
    valid = (
        (amask[:, None, :].bool() & amask[:, :, None].bool())
        & (sid[:, :, None] == sid[:, None, :])
        & (sid[:, :, None] >= 0)
    )
    out_disp = torch.zeros((P, N, C, 3), dtype=dt, device=device)
    out_dist = torch.full((P, N, C), far, dtype=dt, device=device)
    out_col = torch.zeros((P, N, C), dtype=torch.int32, device=device)
    out_cnt = torch.zeros((P, N), dtype=torch.int32, device=device)
    for p in range(P):
        for i in range(N):
            if not bool(amask[p, i]) or int(sid[p, i]) < 0:
                continue
            n0, n1, n2 = (int(x) for x in nmax[p, i])
            shifts = torch.cartesian_prod(
                torch.arange(-n0, n0 + 1, device=device),
                torch.arange(-n1, n1 + 1, device=device),
                torch.arange(-n2, n2 + 1, device=device),
            ).to(dt)
            tvec = shifts @ (cell[p, i] * pbc[p, i, :, None])
            u = base[p, i][:, None, :] + tvec[None, :, :]
            d2 = (u * u).sum(-1)
            jj, ss = torch.nonzero((d2 < cutoff * cutoff) & valid[p, i][:, None], as_tuple=True)
            kept = int(jj.numel())
            k = min(kept, C)
            jj, ss = jj[:k], ss[:k]
            d2k = d2[jj, ss]
            out_disp[p, i, :k] = u[jj, ss]
            out_dist[p, i, :k] = torch.where(
                d2k <= _EPS, torch.zeros_like(d2k), d2k.clamp_min(_EPS).sqrt()
            )
            out_col[p, i, :k] = jj.to(torch.int32)
            out_cnt[p, i] = kept
    return out_disp, out_dist, out_col, out_cnt


def overflow_words_reference(
    nbr_cnt: torch.Tensor, sid: torch.Tensor, capacity: int, samples: int
) -> torch.Tensor:
    """The per-sample overflow bitmask (``int32`` words, bit ``s`` = sample ``s``): a sample overflows when any of its rows
    counted more than ``capacity`` images. Padding rows (``sid < 0``) belong to no sample."""
    words = (int(samples) + 31) // 32
    flag = torch.zeros(words * 32, dtype=torch.int64, device=nbr_cnt.device)
    over = (nbr_cnt > int(capacity)).reshape(-1)
    ids = sid.reshape(-1).long()
    keep = over & (ids >= 0) & (ids < int(samples))
    flag.index_fill_(0, ids[keep], 1)
    bits = (flag.view(words, 32) << torch.arange(32, device=flag.device)).sum(1)
    bits = torch.where(bits >= 2**31, bits - 2**32, bits)
    return bits.to(torch.int32)


# ------------------------------------------------------------------------------------------------ tile CSR
def tile_csr_reference(pos, amask, sid, dense_live, cutoff: float, tile: int = 128):
    """``(tile_rowptr (P, T + 1), tile_cols (P, T * T))`` int32: the dense (T, T) pair pass of ``build_tile_csr`` in torch."""
    p_, n = pos.shape[:2]
    dev = pos.device
    t_count = (n + tile - 1) // tile
    pos = pos.detach()
    rowptr = torch.zeros(p_, t_count + 1, dtype=torch.int32, device=dev)
    cols = torch.full((p_, t_count * t_count), -1, dtype=torch.int32, device=dev)
    live_all = amask.bool() & (dense_live > 0)
    for b in range(p_):
        lo, hi, smin, smax = tile_boxes(pos[b], live_all[b], sid[b], tile)
        dist = box_gap_dist(lo[:, None, :], hi[:, None, :], lo[None, :, :], hi[None, :, :])
        share = (smin[:, None] <= smax[None, :]) & (smin[None, :] <= smax[:, None])
        keep = share & (dist < float(cutoff))
        cnt = keep.sum(-1)
        rp = torch.cumsum(cnt, 0)
        rowptr[b, 1:] = rp.to(torch.int32)
        start = torch.cat([rp.new_zeros(1), rp[:-1]])
        slot = start[:, None] + torch.cumsum(keep.to(torch.int64), dim=-1) - 1
        dst = torch.where(keep, slot, torch.full_like(slot, t_count * t_count)).reshape(-1)
        cj = (
            torch.arange(t_count, device=dev, dtype=torch.int32)
            .expand(t_count, t_count)
            .reshape(-1)
        )
        packed = torch.full((t_count * t_count + 1,), -1, dtype=torch.int32, device=dev)
        packed.scatter_(0, dst, cj)
        cols[b] = packed[: t_count * t_count]
    return rowptr, cols


# ------------------------------------------------------------------------------------------------ moments
def moments_reference(
    nbr_disp,
    nbr_dist,
    pos,
    amask,
    sid,
    centers,
    widths,
    eparams,
    group_mask,
    list_cutoff: float,
    cutoffs: list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cutoff-group moments in the kernel layout: ``(moment (P, N, G, NB, 3), occ (P, N, G, NB))`` (the list's own
    sign). Group 0 sums over the image list; every further group over the same-sample pairs at the plain distance
    (the dm contract). ``centers / widths (G, NB)``, ``eparams (G, 3)`` = [clamped cutoff, alpha, beta], ``group_mask (P, N, G)``."""
    g = int(centers.shape[0])
    # ``cutoffs``: the groups' clamped cutoffs as host floats, given by a caller that runs under CUDA-graph capture (a host read of
    # ``eparams`` is illegal there); else read here
    cut = list(cutoffs) if cutoffs is not None else [float(c) for c in eparams[:, 0].tolist()]
    wide = [i > 0 or cut[i] > float(list_cutoff) + 1e-6 for i in range(g)]
    agg, occ = dm_groups_moments_reference(
        nbr_disp, nbr_dist, pos, sid, pos, amask, sid, [centers[i] for i in range(g)], [widths[i] for i in range(g)],
        [eparams[i] for i in range(g)], group_mask.to(nbr_disp.dtype), float(list_cutoff), [True] * g, wide,
        precision=kernel_precision(),
    )  # fmt: skip
    p_, n_ = nbr_dist.shape[:2]
    nb = int(centers.shape[1])
    return agg.reshape(p_, n_, g, nb, 3), occ.reshape(p_, n_, g, nb)


# ------------------------------------------------------------------------------------------------ readout
def readout_requests(
    m: int, d: int, groups: int, nb: int, hd: int, dataset_embedding: bool
) -> dict[str, int]:
    """Arena bytes (name -> bytes) of the buffers :func:`embed_nodes` takes through ``buf`` (all fp32 unless noted)."""
    f = 4
    r = {
        "rd_agg": m * groups * nb * 3 * f,
        "rd_oc": m * nb * f,
        "rd_o": m * hd * f,
        "rd_min": m * 3 * nb * f,
        "rd_m": m * 3 * hd * f,
        "rd_feat": m * groups * 4 * hd * f,
        "rd_h": m * 2 * hd * f,
        "rd_hs": m * 2 * hd * f,
        "rd_p2": m * d * f,
        "rd_p2s": m * d * f,
        "rd_nd": m * 2 * d * f,
        "rd_np": m * d * f,
        "rd_nps": m * d * f,
        "rd_ce": m * d * f,
        "rd_default": m * f,
        "rd_spb": m,
        "rd_se": m * d * f,
        "rd_cat": m * 2 * d * f,
        "rd_cs": m * d * f,
        "rd_acc": m * d * f,
        "rd_ds": m * d * f,
        "rd_atoms": m * 2 * 8,  # per-atom clamped sample id / dataset id (int64)
        "rd_atomf": m * 2 * f,  # per-atom charge / spin
    }
    if not dataset_embedding:
        r.pop("rd_ds")
    return r


def embed_nodes(
    w: dict[str, torch.Tensor],
    moment: torch.Tensor,
    occ: torch.Tensor,
    atomic_numbers: torch.Tensor,
    charge: torch.Tensor,
    spin: torch.Tensor,
    dataset_id: torch.Tensor,
    amask: torch.Tensor,
    eps: float,
    capture: dict | None = None,
    buf=None,
    out: torch.Tensor | None = None,
    saved_out: dict | None = None,
    linear=None,
    act_linear=None,
    gemm=None,
) -> torch.Tensor:
    """``x0 (P, N, D)``: the whole ``ChiEmbedding.forward`` from the moments. ``charge / spin / dataset_id`` are PER ATOM
    (``(P, N)``, already masked); ``amask (P, N)`` bool. ``capture`` (a dict) receives the saved state of the backward:
    ``occ, h_pre, p2_pre, node_pre``.

    Every GEMM, gather and elementwise op writes a caller buffer (``buf(name, shape[, dtype]) -> Tensor``, default fresh
    ``torch.empty``; names of :func:`readout_requests`; ``out`` = the ``(P, N, D)`` result buffer, ``saved_out`` = destination
    tensors for ``h_pre / p2_pre / node_pre`` (viewed ``(M, .)``) instead of arena ones): the ``out=`` forms are the same
    cuBLAS / elementwise calls as the model's ``F.linear`` (a 2D ``mm`` / ``addmm``), so the results are bitwise the model's.
    The only allocator use left is the output of each ``F.rms_norm`` (torch has no ``out=`` form of it)."""
    p_, n_, g, nb, _ = moment.shape
    m = p_ * n_
    d = int(w["atomic_embedding.weight"].shape[1])
    hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
    f32 = torch.float32
    if buf is None:

        def buf(name, shape, dtype=f32):
            return torch.empty(shape, dtype=dtype, device=moment.device)

    if linear is None:

        def linear(x, wt, bias, out):  # the model's F.linear as a 2D mm / addmm into ``out``
            if bias is None:
                torch.mm(x, wt.t(), out=out)
            else:
                torch.addmm(bias, x, wt.t(), out=out)

    am = amask.view(m, 1)
    if gemm is None:
        emb = torch.empty(
            (m, d), dtype=f32, device=moment.device
        )  # the torch-readout path only (no gemm_core instances): not an arena slice
        torch.index_select(w["atomic_embedding.weight"], 0, atomic_numbers.reshape(-1), out=emb)
        node = rms_norm(emb, w["atomic_norm.weight"], eps)
    agg = buf("rd_agg", (m, g * nb, 3))
    torch.neg(moment.reshape(m, g * nb, 3), out=agg)
    occ_f = occ.reshape(m, g * nb)
    feat = buf("rd_feat", (m, g * 4 * hd))
    for i in range(g):
        oc = buf("rd_oc", (m, nb))
        torch.clamp(occ_f[:, i * nb : (i + 1) * nb], min=0.0, out=oc)
        torch.log1p(oc, out=oc)
        o = buf("rd_o", (m, hd))
        linear(oc, w[f"disp_basis.occ_linears.{i}.weight"], None, o)
        # folded to a 2D GEMM explicitly: the model's weights are Parameters, for which ``matmul`` folds the batch dims of
        # this non-contiguous input (``should_fold``: weight.requires_grad); plain tensors would take a different (bmm)
        # path with different rounding. The explicit fold is the same GEMM for both.
        mi = buf("rd_min", (m, 3, nb))
        mi.copy_(agg[:, i * nb : (i + 1) * nb].transpose(-1, -2))
        mo = buf("rd_m", (m * 3, hd))
        linear(mi.view(m * 3, nb), w[f"disp_basis.moment_linears.{i}.weight"], None, mo)
        # the group's two blocks go straight into their columns of the readout input (cat order: [occ_g, mom_g])
        feat[:, i * 4 * hd : i * 4 * hd + hd].copy_(o)
        feat[:, i * 4 * hd + hd : (i + 1) * 4 * hd].copy_(mo.view(m, 3 * hd))
    h = saved_out["h_pre"].view(m, -1) if saved_out else buf("rd_h", (m, 2 * hd))
    hs = buf("rd_hs", (m, 2 * hd))
    if (
        gemm is not None
    ):  # the gemm_core instances embedding_readout_in / embedding_readout_out / embedding_node_linear (``gemm.post0`` / ``post2`` / ``node``)
        gemm.post0(feat, h, hs)
    elif (
        act_linear is not None
    ):  # ``act_linear(x, w, bias, pre_out, act_out)``: pre = x w^T + bias, act = silu(pre), both written (the fused gemm_core x6 entry)
        act_linear(feat, w["disp_basis.post.0.weight"], w["disp_basis.post.0.bias"], h, hs)
    else:
        linear(feat, w["disp_basis.post.0.weight"], w["disp_basis.post.0.bias"], h)
        torch.ops.aten.silu.out(h, out=hs)
    p2 = saved_out["p2_pre"].view(m, -1) if saved_out else buf("rd_p2", (m, d))
    p2s = buf("rd_p2s", (m, d))
    if gemm is not None:
        gemm.post2(hs, p2, p2s)
    elif act_linear is not None:
        act_linear(hs, w["disp_basis.post.2.weight"], None, p2, p2s)
    else:
        linear(hs, w["disp_basis.post.2.weight"], None, p2)
        torch.ops.aten.silu.out(p2, out=p2s)
    nd = buf("rd_nd", (m, 2 * d))
    npre = saved_out["node_pre"].view(m, -1) if saved_out else buf("rd_np", (m, d))
    nps = buf("rd_nps", (m, d))
    if gemm is not None:  # embedding_node_linear: P1 gather | P2 norm of p2 -> node linear -> silu
        gemm.node(p2s, atomic_numbers.reshape(-1), nd, npre, nps)
    else:
        disp_embedding = rms_norm(p2s, w["disp_norm.weight"], eps)
        torch.cat([node.view(m, d), disp_embedding.view(m, d)], dim=-1, out=nd)
        nd.mul_(am)
        linear(nd, w["node_linear.0.weight"], None, npre)
        torch.ops.aten.silu.out(npre, out=nps)
    node = rms_norm(nps, w["node_linear_norm.weight"], eps)
    if capture is not None:
        capture.update(
            occ=occ,
            h_pre=h.view(p_, n_, -1),
            p2_pre=p2.view(p_, n_, -1),
            node_pre=npre.view(p_, n_, -1),
        )
    ce_in = buf("rd_ce", (m, d))
    linear(charge.reshape(m, 1), w["charge_embedding.weight"], w["charge_embedding.bias"], ce_in)
    ce = rms_norm(ce_in, w["charge_norm.weight"], eps)
    sp = buf("rd_default", (m, 1))
    sp.copy_(spin.reshape(m, 1))
    spb = buf("rd_spb", (m, 1), torch.bool)
    torch.eq(sp, 0, out=spb)
    sp.masked_fill_(spb, -100.0)
    se_in = buf("rd_se", (m, d))
    linear(sp, w["spin_embedding.weight"], w["spin_embedding.bias"], se_in)
    se = rms_norm(se_in, w["spin_norm.weight"], eps)
    cat = buf("rd_cat", (m, 2 * d))
    torch.cat([ce.view(m, d), se.view(m, d)], dim=-1, out=cat)
    cs_in = buf("rd_cs", (m, d))
    linear(cat, w["charge_spin_linear.0.weight"], None, cs_in)
    torch.ops.aten.silu.out(cs_in, out=cs_in)
    cs = rms_norm(cs_in, w["charge_spin_norm.weight"], eps)
    cs.mul_(am)
    acc = buf("rd_acc", (m, d))
    if "dataset_embedding.weight" in w:
        gid = w["dataset_to_group"][
            dataset_id.reshape(-1)
        ]  # index gather (a small (M,) int64 temporary)
        ds = buf("rd_ds", (m, d))
        torch.index_select(w["dataset_embedding.weight"], 0, gid, out=ds)
        ds.mul_(am)
        torch.add(node.view(m, d), ds, out=acc)
    else:
        acc.copy_(node.view(m, d))
    acc.add_(cs.view(m, d))
    res = out.view(m, d) if out is not None else acc
    torch.mul(acc, am, out=res)
    return res.view(p_, n_, d)


def _silu_grad(z: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(z)
    return s * (1.0 + z * (1.0 - s))


def _rms_norm_backward(
    dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float
) -> torch.Tensor:
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    g = dy * w
    return r * g - x * (r * r * r) * (g * x).mean(-1, keepdim=True)


def backward_readout(
    w: dict[str, torch.Tensor],
    dx0: torch.Tensor,
    saved: dict[str, torch.Tensor],
    amask: torch.Tensor,
    eps: float,
    groups: int,
    nb: int,
    dgrad=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The geometry-carrying half of ``ChiEmbedding`` backward (no weight gradients): ``dx0 (P, N, D)`` -> ``(d_moment
    (P, N, G, NB, 3), d_occ (P, N, G, NB))``, the cotangents of the moment kernels' outputs (``moment`` carries the list's
    own sign). Only the node / disp path depends on the geometry; ``saved`` = ``occ, h_pre, p2_pre, node_pre``."""
    p_, n_, d = dx0.shape
    if dgrad is None:

        def dgrad(g, wt):  # g (..., N) @ wt (N, K)
            return g @ wt

    am = amask.unsqueeze(-1)
    node_pre, h_pre, p2_pre, occ = saved["node_pre"], saved["h_pre"], saved["p2_pre"], saved["occ"]
    dn = _rms_norm_backward(dx0 * am, F.silu(node_pre), w["node_linear_norm.weight"], eps)
    d_node_pre = dn * _silu_grad(node_pre)
    dcat = dgrad(d_node_pre, w["node_linear.0.weight"]) * am  # (P, N, 2D)
    d_disp = _rms_norm_backward(dcat[..., d:], F.silu(p2_pre), w["disp_norm.weight"], eps)
    dp2 = d_disp * _silu_grad(p2_pre)
    dh = dgrad(dp2, w["disp_basis.post.2.weight"]) * _silu_grad(h_pre)
    dfeat = dgrad(dh, w["disp_basis.post.0.weight"])  # (P, N, G * 4 HD)
    hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
    occ_f = occ.reshape(p_, n_, groups, nb)
    d_occ, d_mom = [], []
    for i in range(groups):
        off = i * 4 * hd
        d_o = dgrad(
            dfeat[..., off : off + hd], w[f"disp_basis.occ_linears.{i}.weight"]
        )  # (P, N, NB)
        d_occ.append(d_o / (1.0 + occ_f[:, :, i].clamp_min(0.0)))
        d_m = dgrad(
            dfeat[..., off + hd : off + 4 * hd].reshape(p_, n_, 3, hd),
            w[f"disp_basis.moment_linears.{i}.weight"],
        )
        d_mom.append(-d_m.transpose(-1, -2))  # d agg = d_m^T; moment = -agg
    return torch.stack(d_mom, dim=2), torch.stack(d_occ, dim=2)
