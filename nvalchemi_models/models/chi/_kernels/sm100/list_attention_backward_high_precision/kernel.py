# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""six_term REACH backward (list attention, full VJP + geometry) -- one entry for every row."""

import importlib.util
import os
import sys
import threading

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import dense_large  # noqa: E402
import dense_plain  # noqa: E402
import list_bwd_six_term_small_n  # noqa: E402

_LOCK = threading.Lock()
LATE_WP = 6
LATE_W1 = 6
ZPRE_ENABLE = True
LBF_MULTI = True
LBF_SINGLE = True
PREP_FIRST = True
_LIST = {}
_DENSE = {"large": dense_large.run, "plain": dense_plain.run}
_DENSE_MOD = {"large": dense_large, "plain": dense_plain}


def _list_copy(H, HL, C, pd_mode=0):
    key = (int(H), int(HL), int(C), int(pd_mode))
    m = _LIST.get(key)
    if m is not None:
        return m
    with _LOCK:
        m = _LIST.get(key)
        if m is None:
            name = "_rx_list_heads_h%d_hl%d_c%d_pd%d" % key
            spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, "list_heads.py"))
            m = importlib.util.module_from_spec(spec)
            m._VARHEAD_GEOMETRY = (key[0], key[1])
            m._RX_SLOTS = key[2]
            m._RX_PERIODIC = bool(key[3])
            sys.modules[name] = m
            spec.loader.exec_module(m)
            _LIST[key] = m
    return m


def _dense():
    return _DENSE


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def _check_taper_width():
    """The taper width is this kernel's compile-time constant 0.5: refuse another process value (checked on every call: two models
    may alternate in one process)."""
    dl = _cutoff_delta()
    if dl != 0.5:
        raise RuntimeError(
            f"list_attn_bwd_six_term_reach (reach): the taper width is the compile-time constant 0.5, got attn_cutoff_delta={dl}"
        )


def run(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    row0,
    o32,
    lse,
    go,
    dD,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    d_nbr_disp_acc=None,
    dpos_acc=None,
):
    _check_taper_width()
    if (d_nbr_disp_acc is None) != (dpos_acc is None):
        raise ValueError("d_nbr_disp_acc and dpos_acc come together")
    if list_bwd_six_term_small_n.handles(q, k, gq, nbr_dist, dD, params, row0):
        if d_nbr_disp_acc is None:
            d_nbr_disp.zero_()
            dpos.zero_()
        list_bwd_six_term_small_n.run(
            q,
            k,
            v,
            nbr_disp,
            nbr_dist,
            nbr_col,
            gq,
            gk,
            pos,
            amask,
            sid,
            params,
            head_mask,
            scale,
            list_cutoff,
            dv_cubic_scale,
            want_geom,
            want_params,
            tile_rowptr,
            tile_cols,
            row0,
            o32,
            lse,
            go,
            dD,
            dq,
            dk,
            dv,
            dgq,
            dgk,
            dparams,
            d_nbr_disp,
            dpos,
            d_nbr_disp_acc,
            dpos_acc,
        )
        return
    if d_nbr_disp_acc is None:
        d_nbr_disp.zero_()
        dpos.zero_()
        d_nbr_disp_acc, dpos_acc = d_nbr_disp, dpos
    if d_nbr_disp_acc.shape != d_nbr_disp.shape or dpos_acc.shape != dpos.shape:
        raise ValueError("accumulator shapes must match d_nbr_disp / dpos")
    _run_body(
        q,
        k,
        v,
        nbr_disp,
        nbr_dist,
        nbr_col,
        gq,
        gk,
        pos,
        amask,
        sid,
        params,
        head_mask,
        scale,
        list_cutoff,
        dv_cubic_scale,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        row0,
        o32,
        lse,
        go,
        dD,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos,
        d_nbr_disp_acc,
        dpos_acc,
    )


def _run_body(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    row0,
    o32,
    lse,
    go,
    dD,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
    d_nbr_disp_acc,
    dpos_acc,
):
    dpos_out = dpos
    P, H, NR, _ = (int(s) for s in q.shape)
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[-1])
    N = int(k.shape[2])
    W = int(tile_cols.shape[-1])
    r0 = int(row0)
    lst = _list_copy(H, HL, C)
    dense = _dense()
    lst.smooth_only_check()
    largs = (
        q,
        k,
        v,
        nbr_disp,
        nbr_dist,
        nbr_col,
        gq,
        gk,
        pos,
        amask,
        sid,
        params,
        head_mask,
        scale,
        list_cutoff,
        dv_cubic_scale,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        o32,
        lse,
        go,
        dD,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos,
    )
    if P == 1:
        if NR == N and 32 <= N < 128:
            dfn = dense["large"]
        elif NR != N or N == 128 or N >= 256:
            dfn = (
                dense["large"]
                if (
                    N >= 4100
                    or (N >= 2048 and W >= 128)
                    or (N >= 300 and W > 4)
                    or (256 <= N < 2048 and NR == N)
                )
                else dense["plain"]
            )
        else:
            dfn = dense["large"]
    else:
        dfn = dense["large"]
    dmod = next(m for key_, m in _DENSE_MOD.items() if dense[key_] is dfn)
    zdk = bool(dmod.needs_dzkv(q, k, tile_rowptr, tile_cols))
    ndb = ((N + 63) // 64) * HL if P == 1 else dmod.dense_ctas(q, k, tile_rowptr, tile_cols)
    nsm = dmod._num_sms(q.device)
    late = (
        NR == N
        and r0 == 0
        and (
            (2 * ndb <= 3 * nsm if P == 1 else ndb <= nsm)
            or (W >= 16 and ndb <= (LATE_W1 if P == 1 else 3) * nsm)
            or (P > 1 and ndb <= LATE_WP * nsm)
        )
    )
    zpre = (
        ZPRE_ENABLE
        and NR == N
        and r0 == 0
        and not zdk
        and dfn is dense["large"]
        and W <= 4
        and bool(dmod.zpre_ok(q, k, tile_rowptr, tile_cols))
    )
    if zpre:
        late = True
    fuse14 = late and not (
        dfn is dense["large"] and dmod.needs_prep(q, k, tile_rowptr, tile_cols, skip_dzkv=zdk)
    )
    dws0 = None
    if PREP_FIRST and P == 1 and dfn is dense["large"] and W >= 128 and not zpre:
        ws0 = lst._workspace(P, N, q.device, True, NR)
        if lst.DPOS_DIRECT:
            ws0["dposp"] = lst._contig("dpos_out", dpos_out)
        dws0 = dfn(
            q,
            k,
            v,
            pos,
            amask,
            sid,
            params,
            head_mask,
            scale,
            want_geom,
            want_params,
            tile_rowptr,
            tile_cols,
            o32,
            lse,
            go,
            dq,
            dk,
            dv,
            dparams,
            ws0["dposp"],
            delta=ws0["delta"],
            rowbits=ws0["rowbits"],
            row0=r0,
            skip_dzkv=zdk,
            part=1,
        )
        ws = lst.run_list_part(
            *largs,
            row0=r0,
            part=14 if fuse14 else 1,
            ws=ws0,
            zdk=zdk,
            dnbr_acc=d_nbr_disp_acc,
            zpre=zpre,
            pre_last=True,
            dpos_acc=dpos_acc,
        )
    else:
        ws = lst.run_list_part(
            *largs,
            row0=r0,
            part=14 if fuse14 else 1,
            zdk=zdk,
            dnbr_acc=d_nbr_disp_acc,
            zpre=zpre,
            dpos_acc=dpos_acc,
        )
    dpos = ws["dposp"]

    def dfin():
        if not lst.DPOS_DIRECT:
            raise RuntimeError("the accumulating build needs DPOS_DIRECT")

    kw = {"delta": ws["delta"], "row0": r0, "skip_dzkv": zdk, "views": ws["_views"]}
    if dfn is dense["large"]:
        kw["rowbits"] = ws["rowbits"]
        kw["dflg_release"] = P > 1 and (
            C <= 128
            or (P == 3 and HL >= 8)
            or (P == 5 and HL >= 8)
            or (P == 6 and HL >= 8 and C <= 160)
        )
    if late:
        dargs = (
            q,
            k,
            v,
            pos,
            amask,
            sid,
            params,
            head_mask,
            scale,
            want_geom,
            want_params,
            tile_rowptr,
            tile_cols,
            o32,
            lse,
            go,
            dq,
            dk,
            dv,
            dparams,
            dpos,
        )
        if dfn is dense["large"]:
            if dws0 is not None:
                kw["dws"] = dws0
            elif dmod.needs_prep(q, k, tile_rowptr, tile_cols, skip_dzkv=zdk):
                kw["dws"] = dfn(*dargs, part=1, **kw)
            kw["part"] = 2
            if zpre:
                kw["zpre"] = True
        if not fuse14:
            lst.run_list_part(*largs, row0=r0, part=4, ws=ws, zpre=zpre)
        dfn(*dargs, pdlw=True, **kw)
        if not lst.DPOS_DIRECT:
            dfin()
        lbf = ((W > 4 or zpre) and H >= 24) or (P > 1 and LBF_MULTI)
        if P == 1 and LBF_SINGLE:
            lbf = True
        lst.run_list_part(*largs, row0=r0, part=5, ws=ws, lbf=lbf)
        return lst, ws
    if dws0 is not None:
        kw["dws"] = dws0
        kw["part"] = 2
    dfn(
        q,
        k,
        v,
        pos,
        amask,
        sid,
        params,
        head_mask,
        scale,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        o32,
        lse,
        go,
        dq,
        dk,
        dv,
        dparams,
        dpos,
        **kw,
    )
    dfin()
    lst.run_list_part(*largs, row0=r0, part=2, ws=ws)
    return lst, ws
