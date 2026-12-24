# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Autograd).

The torch reference oracle evaluates the
list heads and the dense heads over EVERY column and lets the hard masks zero what the kernels skip. This reference
reads exactly what the kernels read and nothing else:

* the list heads ``[0, HL)`` read only the image list's slots -- the k / v / gk of the columns the slots name -- under
  the smooth cutoff: per in-window image ``w_s = exp(m (1 - env0(d_s)) + t(d_s) sat(gq_i. (gk_j
  * phi(r_s))))`` (``phi`` = 4 Gaussian shells x real SH l <= 3 over ``[0, list_cutoff)``, ``sat`` the gate clamp),
  per pair ``b = log max(sum_s w_s, e^m)``, ``T = t(min_s d_s)``, logit ``T cap(scale q_i."""

from __future__ import annotations

import math

import torch

from nvalchemi_models.models.chi._layers.attention import state as _las
from nvalchemi_models.models.chi._layers.attention.capacity import (
    ListCapacityOverflow,
    list_far,
    pad_kernel_list,
)
from nvalchemi_models.models.chi._layers.attention.cutoff import logit_cap as _logit_cap
from nvalchemi_models.models.chi._layers.attention.cutoff import taper as _taper
from nvalchemi_models.models.chi._layers.attention.gate_clamp import KNEE as _GATE_KNEE
from nvalchemi_models.models.chi._layers.attention.gate_clamp import soft_saturate as _soft_saturate

__all__ = ["operand_rounding", "rect_list_attention_reference", "set_operand_rounding"]

# Round q / k / v / gq / gk to bf16 first, like the bf16 (default class) kernels' MMA operands. ``None`` (the default) follows the
# call's precision class: round on the bf16 line, fp32 operands on the six_term (high-precision) line, whose kernels are fp32-accurate
# (rounding there would put the high-precision torch route ~2 % off in forces at trained weights); ``set_operand_rounding(True / False)`` forces it
# (exact-parity tests in fp32 / fp64 with ``list_attn_state.set_keyside_dtype``).
_ROUND_BF16: bool | None = None


def set_operand_rounding(bf16: bool | None) -> None:
    """Force the bf16 operand rounding on (True) or off (False), or follow the call's precision class (None, the default)."""
    global _ROUND_BF16
    _ROUND_BF16 = None if bf16 is None else bool(bf16)


def operand_rounding(default: bool) -> bool:
    """Whether a call with ``round_bf16=None`` rounds its operands: the forced setting (:func:`set_operand_rounding`), else the
    call site's class ``default`` (True on the bf16 line, False on the six_term line)."""
    if _ROUND_BF16 is not None:
        return _ROUND_BF16
    return bool(default)


_HARD = -1.0e4
_NEG = -1.0e30
_EPS2 = 1e-12
_N_SHELLS = 4
_GATE_CLAMP = 10.0  # the cap c of the soft gate clamp (``gate_clamp.py``)
_CHANNELS = 19
_ROW_CHUNK = 64
_TILE = 128
_FORCE_STATIC = False  # tests: run the capture (static-shape) form outside a capture


def _real_sh(u: torch.Tensor) -> torch.Tensor:
    x, y, z = u.unbind(-1)
    x2, y2, z2 = x * x, y * y, z * z
    return torch.stack(
        [
            torch.ones_like(x), x, y, z,
            x * y, y * z, 2 * z2 - x2 - y2, x * z, x2 - y2,
            y * (3 * x2 - y2), x * y * z, y * (4 * z2 - x2 - y2), z * (2 * z2 - 3 * x2 - 3 * y2),
            x * (4 * z2 - x2 - y2), z * (x2 - y2), x * (x2 - 3 * y2),
        ],
        dim=-1,
    )  # fmt: skip


def _envelope(d: torch.Tensor, c, alpha, beta) -> torch.Tensor:
    x = d / c
    inside = x < 1.0
    xm = torch.where(inside, x.clamp_min(1e-30), torch.full_like(x, 0.5))
    return torch.where(inside, (1.0 - xm.pow(alpha)).clamp(min=0.0).pow(beta), torch.zeros_like(d))


def _gate_basis(
    d: torch.Tensor, disp: torch.Tensor, list_cutoff: float, live: torch.Tensor | None = None
) -> torch.Tensor:
    """Gaussian shells x real SH of the image direction ``u = -disp / max(d, 1e-6)``. ``live`` (live non-self slots):
    elsewhere -- the self slot (d = 0) and padding -- ``u`` is DETACHED, as the kernels do by contract: same values,
    no gradient through the direction there (undetached, the self slot's 1/1e-6 direction carried ~1e6 first- and
    ~1e9 second-order cotangents that only cancel analytically)."""
    w = float(list_cutoff) / _N_SHELLS
    # built on the device (a host tensor here is a host -> device copy: illegal under CUDA-graph capture); fp64 then one rounding
    centres = (torch.arange(_N_SHELLS, dtype=torch.float64, device=d.device) * w + w / 2).to(
        d.dtype
    )
    z = (d.unsqueeze(-1) - centres) / (w / 2)
    shells = torch.exp(-0.5 * z * z)
    u = -disp / d.clamp_min(1e-6).unsqueeze(-1)
    if live is not None:
        u = torch.where(live.unsqueeze(-1), u, u.detach())
    return (shells.unsqueeze(-1) * _real_sh(u).unsqueeze(-2)).reshape(*d.shape, _N_SHELLS * 16)


def _monomials(v: torch.Tensor, cubic: float) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    c = float(cubic)
    return torch.stack(
        [
            x, y, z, x * x, y * y, z * z, x * y, x * z, y * z,
            x * x * x * c, y * y * y * c, z * z * z * c, x * x * y * c, x * x * z * c,
            y * y * x * c, y * y * z * c, z * z * x * c, z * z * y * c, x * y * z * c,
        ],
        dim=-1,
    )  # fmt: skip


def _gate_sat(s: torch.Tensor) -> torch.Tensor:
    """The gate logit saturation: the soft clamp's C1 knee."""
    return _soft_saturate(s, _GATE_KNEE, _GATE_CLAMP)


def _list_rows(q_l, k_l, v_l, gq, gk, disp, dist, col, prm, scale, list_cutoff, cubic, delta):
    """The smooth list contract of a row chunk, in PAIR form (the pass-1 /
    pass-2 split of the kernels): per in-window image ``w_L = exp(m (1 - env) + t(d_L) s_L)``; per pair (row, column)
    ``b = log max(sum_L w_L, e^m)``, ``T = t(min_L d_L)``, ``z = T cap(scale q.k) + b``; softmax over the row's pairs;
    ``D`` with the in-pair image shares ``w_L / sum w``. List heads of a row chunk: ``q_l (HL, R, DH)``, ``k_l / v_l
    (HL, N, DH)``, ``gq (R, HL, B)``, ``gk (N, HL, B)``, the chunk's slots ``disp (R, C, 3) / dist (R, C) / col (R,
    C)``. Returns ``o (R, HL, DH)``, ``D (R, HL, 19)``, ``lse (HL, R)``."""
    # The geometry of the dead / padding slots and of the self image (d = 0) reaches every nonlinear op below only as
    # DETACHED values: their gradients are exactly 0 (undetached, the self image's direction u = -disp / max(d, 1e-6) put
    # ~1e6-scale gradients on its displacement, cancelling only analytically; precision_r9,
    far = list_far(list_cutoff)
    live = dist.detach() < far
    nonself = dist.detach() > 0
    ls = live & nonself
    disp_g = torch.where(ls.unsqueeze(-1), disp, disp.detach())
    safe = torch.where(ls.unsqueeze(-1), disp, torch.ones_like(disp))
    d = torch.where(ls, torch.linalg.vector_norm(safe, dim=-1), dist.detach())
    c0, a0, b0, m = prm[0], prm[1], prm[2], prm[3]
    env = _envelope(d, c0, a0, b0)
    in_win = (env > 0) & live
    phi = _gate_basis(d, disp_g, list_cutoff, ls)  # (R, C, B)
    N = k_l.shape[1]
    R, C = col.shape
    HL = q_l.shape[0]
    colc = col.clamp(0, N - 1)
    s = _gate_sat(torch.einsum("ihb,ilhb,ilb->ilh", gq, gk[colc], phi))  # (R, C, HL)
    t = _taper(d, c0, float(delta))  # (R, C)
    ell = (m * (1.0 - env)).unsqueeze(-1) + t.unsqueeze(-1) * s
    w = torch.where(in_win.unsqueeze(-1), torch.exp(torch.where(in_win.unsqueeze(-1), ell, torch.zeros_like(ell))),
                    torch.zeros_like(ell))  # fmt: skip
    cidx = torch.where(
        in_win, colc, torch.zeros_like(colc)
    )  # out-of-window slots add 0 to column 0
    den = w.new_zeros((R, N, HL)).scatter_add(1, cidx.unsqueeze(-1).expand(R, C, HL), w)
    npair = d.new_zeros((R, N)).scatter_add(1, cidx, in_win.to(d.dtype))
    pair = npair > 0  # (R, N)
    floor = torch.exp(m) if torch.is_tensor(m) else math.exp(float(m))
    b = torch.log(torch.maximum(den, torch.ones_like(den) * floor))
    t_in = torch.where(in_win, t, torch.full_like(t, -1.0))
    T = t.new_full((R, N), -1.0).scatter_reduce(
        1, cidx, t_in, reduce="amax", include_self=True
    )  # = t(min d)
    T = torch.where(pair, T, torch.zeros_like(T))
    colmask = pair.any(
        0
    )  # columns some row of the chunk reads: the others never enter (not even as 0 * k / v)
    kc = torch.where(
        colmask[None, :, None], k_l, torch.zeros((), dtype=k_l.dtype, device=k_l.device)
    )
    vc = torch.where(
        colmask[None, :, None], v_l, torch.zeros((), dtype=v_l.dtype, device=v_l.device)
    )
    x = torch.einsum("hid,hjd->ijh", q_l, kc) * float(scale)  # (R, N, HL)
    z = T.unsqueeze(-1) * _logit_cap(x) + b
    z = torch.where(pair.unsqueeze(-1), z, torch.full_like(z, _NEG))
    dead = ~pair.any(-1)  # (R,)
    p = torch.softmax(z, dim=1)
    p = torch.where(dead[:, None, None], torch.zeros_like(p), p)
    lse = torch.logsumexp(z, dim=1)
    lse = torch.where(dead[:, None], torch.zeros_like(lse), lse)
    o = torch.einsum("ijh,hjd->ihd", p, vc)
    gidx = cidx.unsqueeze(-1).expand(R, C, HL)
    den_s = den.gather(1, gidx)
    share = torch.where(in_win.unsqueeze(-1), w / torch.where(in_win.unsqueeze(-1), den_s, torch.ones_like(den_s)),
                        torch.zeros_like(w))  # fmt: skip
    u = p.gather(1, gidx) * share  # (R, C, HL)
    D = torch.einsum("ich,icf->ihf", u, _monomials(-disp_g, cubic))
    return o, D, lse.T


def _dense_tile(q_rows, k_d, v_d, pos, amask, sid, rows, cols, prm, scale, delta, colmask=None):
    """Dense heads of one row tile (smooth: ``t(d) cap(x) + m (1 - env)`` inside c1, the -1e4 mask beyond):
    ``q_rows (HD, R, DH)``, ``rows (R,)`` / ``cols (K,)`` column-space indices (the rows are columns too). Returns
    ``o (R, HD, DH)`` and ``lse (HD, R)``."""
    pr, pc = pos[rows], pos[cols]
    d2 = (pr[:, None, :] - pc[None, :, :]).square().sum(-1)
    d = torch.where(d2.detach() <= _EPS2, torch.zeros_like(d2), d2.clamp_min(_EPS2).sqrt())
    valid = (
        (amask[rows] > 0)[:, None]
        & (amask[cols] > 0)[None, :]
        & (sid[rows][:, None] == sid[cols][None, :])
        & (sid[rows] >= 0)[:, None]
    )
    if (
        colmask is not None
    ):  # capture form: every column, the tile CSR's column tiles as a mask (same pair set as the gathered form)
        valid = valid & colmask[None, :]
    d = torch.where(valid, d, torch.zeros_like(d))
    c1, a1, b1, m = prm[0], prm[1], prm[2], prm[3]
    env = _envelope(d, c1, a1, b1)
    bias = torch.where(env > 0, m * (1.0 - env), torch.full_like(env, _HARD))
    bias = torch.where(valid, bias, torch.full_like(bias, _NEG))
    t = torch.where(
        env > 0, _taper(d, c1, float(delta)), torch.zeros_like(d)
    )  # t = 0 beyond c1: the -1e4 mask stays
    x = torch.einsum("hid,hjd->hij", q_rows, k_d[:, cols]) * float(scale)
    scores = t * _logit_cap(x) + bias
    dead = ~valid.any(-1)
    p = torch.softmax(scores, dim=-1)
    p = torch.where(dead[None, :, None], torch.zeros_like(p), p)
    lse = torch.logsumexp(scores, dim=-1)
    lse = torch.where(dead[None, :], torch.zeros_like(lse), lse)
    return torch.einsum("hij,hjd->ihd", p, v_d[:, cols]), lse


def _tile_membership(rowptr, cols, n_row_tiles: int, n_col_tiles: int):
    """``(n_row_tiles, n_col_tiles)`` bool: column tile ``c`` is listed for row tile ``t`` in the CSR ``rowptr (T + 1,) / cols (cap,)``, built
    on the device with static shapes (entries past ``rowptr[T]`` are capacity padding and are ignored)."""
    cap = int(cols.shape[0])
    j = torch.arange(cap, device=cols.device)
    # the row tile of entry j = #{t : rowptr[t + 1] <= j} (searchsorted right=True on the sorted boundaries), as a comparison count:
    # Inductor cannot lower searchsorted on a sliced boundary view
    t_of = (rowptr[1:].unsqueeze(0) <= j.unsqueeze(1)).sum(1)
    ok = j < rowptr[-1]
    t_idx = torch.where(ok, t_of.clamp(max=n_row_tiles - 1), torch.full_like(t_of, n_row_tiles))
    c_idx = torch.where(ok, cols.clamp(0, n_col_tiles - 1), torch.zeros_like(cols))
    member = torch.zeros((n_row_tiles + 1, n_col_tiles), dtype=torch.bool, device=cols.device)
    member.index_put_(
        (t_idx, c_idx), torch.ones_like(t_idx, dtype=torch.bool)
    )  # a device value: `= True` is a host copy
    return member[:n_row_tiles]


def rect_list_attention_reference(
    q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale,
    list_cutoff, dv_cubic_scale, tile_rowptr, tile_cols, row0, *, delta, round_bf16=None, default_round=True,
):  # fmt: skip
    """``(o32 (P, NR, H, DH), D (P, NR, HL, 24), lse (P, H, NR))`` fp32 of the rows ``[row0, row0 + NR)`` of the ``N``
    columns, the host contract's inputs (``_ListFusedAttentionR7``): ``q (P, H, NR, DH)``, ``gq (P, NR, HL, B)``,
    the rows' image list (column ids in the COLUMN space) and head mask, ``tile_rowptr (P, TR + 1)`` over the row tiles
    with ``tile_cols`` naming column tiles; ``k / v (P, H, N, DH)``, ``gk (P, N, HL, B)``, ``pos / amask / sid`` every
    column's. Differentiable in q / k / v / gq / gk / nbr_disp / pos / params (autograd), to any order.
    The radial gate saturates with the soft clamp (``gate_clamp.py``). The attention cutoff is the smooth contract (``_list_rows``, ``_dense_tile``); ``delta`` is its
    taper width (the calling model's ``attn_cutoff_delta``). ``round_bf16`` (strong: wins over a forced setting; default
    :func:`operand_rounding`: the forced setting, else ``default_round``, the call site's class: True on the bf16 line, the default) rounds q / k / v / gq / gk to bf16 first, as the bf16 (default class) kernels' MMA operands; the
    six_term (high-precision) line passes ``False``: fp32 operands, the x6 class of activation x activation products."""
    delta = float(delta)
    P, H, NR, DH = q.shape
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    r0 = int(row0)
    prm = params.to(dt)
    os, Ds, ls = [], [], []
    # CUDA-graph capture (the release path on GPUs whose attention is this reference): no host reads. The list keeps its full capacity and
    # the dense heads run every column under the tile CSR's column-tile mask: the same pairs as the gathered (eager) form, no .cpu() / .item()
    # Under torch.compile (the compiled default grad-FT vjp on a GPU whose attention is this reference) the same host-free form is traced:
    # Dynamo cannot evaluate ``is_current_stream_capturing()`` (a torch.* call returning a bool) and must not see the gathered form's
    # .cpu /.item either.
    capture = (
        _FORCE_STATIC
        or torch.compiler.is_compiling()
        or (q.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    rowptr_h = tile_rowptr.long() if capture else tile_rowptr.long().cpu()
    cols_h = tile_cols.long()

    rnd = operand_rounding(default_round) if round_bf16 is None else bool(round_bf16)

    def _bf16(
        x,
    ):  # the kernels' MMA operands are bf16 copies of q / k / v / gq / gk (``_strided_operand``)
        return x.to(torch.bfloat16).to(dt) if rnd else x.to(dt)

    for b in range(P):
        qf, kf, vf = _bf16(q[b]), _bf16(k[b]), _bf16(v[b])
        gqf, gkf = _bf16(gq[b]), _bf16(gk[b])
        if capture:
            c_live = int(nbr_dist.shape[2])
        else:
            live_any = nbr_dist[b].detach() < list_far(list_cutoff)
            c_live = int(live_any.any(0).nonzero().max().item()) + 1 if bool(live_any.any()) else 1
        disp, dist, col = (
            nbr_disp[b, :, :c_live].to(dt),
            nbr_dist[b, :, :c_live].to(dt),
            nbr_col[b, :, :c_live].long(),
        )
        o_l, D_l, lse_l = [], [], []
        for a in range(0, NR, _ROW_CHUNK):
            z = min(NR, a + _ROW_CHUNK)
            o_c, D_c, l_c = _list_rows(
                qf[:HL, a:z], kf[:HL], vf[:HL], gqf[a:z], gkf, disp[a:z], dist[a:z], col[a:z], prm[0],
                scale, list_cutoff, dv_cubic_scale, delta,
            )  # fmt: skip
            o_l.append(o_c)
            D_l.append(D_c)
            lse_l.append(l_c)
        o_list, D_list, lse_list = torch.cat(o_l), torch.cat(D_l), torch.cat(lse_l, dim=1)
        o_d, lse_d = [], []
        posf = pos[b].to(dt)
        n_rt = (NR + _TILE - 1) // _TILE
        if capture:
            member = _tile_membership(rowptr_h[b], cols_h[b], n_rt, (N + _TILE - 1) // _TILE)
            all_cols = torch.arange(N, device=q.device)
        for t in range(n_rt):
            ra, rz = t * _TILE, min(NR, (t + 1) * _TILE)
            if capture:
                rows = torch.arange(r0 + ra, r0 + rz, device=q.device)
                colmask = member[t].repeat_interleave(_TILE)[:N]
                od, ld = _dense_tile(
                    qf[HL:, ra:rz],
                    kf[HL:],
                    vf[HL:],
                    posf,
                    amask[b],
                    sid[b],
                    rows,
                    all_cols,
                    prm[1],
                    scale,
                    delta,
                    colmask,
                )
                o_d.append(od)
                lse_d.append(ld)
                continue
            ct = cols_h[b, int(rowptr_h[b, t]) : int(rowptr_h[b, t + 1])]
            if ct.numel() == 0:
                o_d.append(qf.new_zeros((rz - ra, H - HL, DH)))
                lse_d.append(qf.new_zeros((H - HL, rz - ra)))
                continue
            cc = (ct[:, None] * _TILE + torch.arange(_TILE, device=ct.device)[None, :]).reshape(-1)
            cc = cc[cc < N]
            rows = torch.arange(r0 + ra, r0 + rz, device=q.device)
            od, ld = _dense_tile(
                qf[HL:, ra:rz],
                kf[HL:],
                vf[HL:],
                posf,
                amask[b],
                sid[b],
                rows,
                cc,
                prm[1],
                scale,
                delta,
            )
            o_d.append(od)
            lse_d.append(ld)
        o = torch.cat([o_list, torch.cat(o_d)], dim=1)  # (NR, H, DH)
        lse = torch.cat([lse_list, torch.cat(lse_d, dim=1)], dim=0)  # (H, NR)
        hm = head_mask[b].to(dt)
        o = o * hm.unsqueeze(-1)
        D = torch.nn.functional.pad(D_list * hm[:, :HL].unsqueeze(-1), (0, 24 - _CHANNELS))
        os.append(o)
        Ds.append(D)
        ls.append(lse * hm.T)
    return torch.stack(os), torch.stack(Ds), torch.stack(ls)


# ------------------------------------------------------------------------------------------------ the model's list-attention entry
# :func:`fused_list_attention_reference`: the fused list layer written against the torch-only helpers
# (``nvalchemi_models.models.chi._layers.attention.state`` / ``list_capacity`` / ``lattice_geom``).


def _f32_contig(x: torch.Tensor) -> torch.Tensor:
    return (
        x if (x.dtype == torch.float32 and x.is_contiguous()) else x.to(torch.float32).contiguous()
    )


def fused_list_attention_reference(
    q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, lattice, params, head_mask, scale,
    *, list_cutoff, dv_cubic_scale, tile_csr, delta, kernel_precision, list_capacity, row0=0, list_own_row0=None,
):  # fmt: skip
    """The torch reference of ``list_fused_attention.fused_list_attention`` (same arguments and returns): ``(o (P,NR,H,128), D (P,NR,HL,24), lse (P,H,NR))``
    fp32 (fp64 for an fp64 model), differentiable to any order, any device. See the provider's docstring for the rectangular row contract.
    ``delta`` / ``kernel_precision`` / ``list_capacity``: the calling model's taper width, precision line and list capacity C (``ChiAttention`` binds
    them from its config)."""
    P, H, N, DH = q.shape
    if DH != _las.LIST_ATTN_HEAD_DIM:
        raise ValueError(
            f"list_attn kernels take (P, H, N, {_las.LIST_ATTN_HEAD_DIM}) heads, got {tuple(q.shape)}"
        )
    hl = int(gq.shape[-2])
    if (why := _las.list_head_geometry_reason(int(H), hl)) is not None:
        raise ValueError(f"list_attn kernels: {why}")
    if gq.shape[-2:] != (hl, _las.LIST_ATTN_BASIS) or gk.shape[-2:] != gq.shape[-2:]:
        raise ValueError(
            f"list_attn kernels take gq / gk (P, N, {H // 2}, 64), got {tuple(gq.shape)} / {tuple(gk.shape)}"
        )
    if params.shape != (2, 4):
        raise ValueError(
            f"params must be (2, 4) [cutoff, alpha, beta, m] x (list, dense), got {tuple(params.shape)}"
        )
    if tile_csr is None or list_cutoff is None or dv_cubic_scale is None:
        raise ValueError(
            "list_attn needs tile_csr, list_cutoff and dv_cubic_scale (ChiBackbone.forward builds them)"
        )
    fp64_ref = q.dtype == torch.float64
    ldt = torch.float64 if fp64_ref else torch.float32
    r0 = int(row0)
    n_cols = int(lattice.amask.shape[1])
    if r0 % 128 or r0 + N > n_cols or k.shape[2] != n_cols:
        raise ValueError(
            f"list_attn: rows [{r0}, {r0 + N}) must be a 128-aligned slice of the {n_cols} columns (k has {k.shape[2]})"
        )
    six_term = kernel_precision == "six_term"
    cap = int(list_capacity)
    if int(nbr_dist.shape[-1]) > cap and cap < _las.LIST_ATTN_SLOTS:
        raise ListCapacityOverflow(
            f"list_attn: the image list is {int(nbr_dist.shape[-1])} slots wide, wider than the configured kernel capacity "
            f"C = {cap} (model.list_attn_capacity); build the list at <= {cap} slots (model.list_slots) or raise C"
        )
    if int(nbr_dist.shape[-1]) < cap:
        nbr_disp, nbr_dist, nbr_col = pad_kernel_list(
            nbr_disp, nbr_dist, nbr_col, cap, far=_las.LIST_ATTN_FAR, own_row0=list_own_row0
        )
    disp, dist, col = _las.pad_list_to_capacity(nbr_disp, nbr_dist, nbr_col, cap, dtype=ldt)
    amask = lattice.amask.to(torch.int32).contiguous()
    sid = lattice.sid.to(torch.int32).contiguous()
    pos = lattice.pos.to(torch.float64).contiguous() if fp64_ref else _f32_contig(lattice.pos)
    am_rows = amask[:, r0 : r0 + N].to(torch.float32).unsqueeze(-1)
    hm = (
        am_rows.expand(P, N, H) if head_mask is None else _f32_contig(head_mask) * am_rows
    ).contiguous()
    rnd = False if six_term else None
    return rect_list_attention_reference(
        q, k, v, disp, dist, col, gq, gk, pos, amask, sid, params, hm, scale, list_cutoff, dv_cubic_scale,
        tile_csr[0], tile_csr[1], r0, round_bf16=rnd, default_round=True, delta=delta,
    )  # fmt: skip
