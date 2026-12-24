# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib.util
import os
import sys
import threading

import pd_clear
import torch
import zero_out

_DIR = os.path.dirname(os.path.abspath(__file__))
_STEMS = ("win_list_overlap", "win_dense_overlap")
_LOCK = threading.Lock()
_COPIES = {}


ATTN_CUTOFF_SMOOTH = True
_SMOOTH_OK = set()


def _require_smooth():
    """Smooth-only bundle: refuse a process whose attention cutoff mode is not ``smooth``."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode

    key = cutoff_mode.attn_cutoff_mode()
    if key in _SMOOTH_OK:
        return
    if key != "smooth":
        raise RuntimeError(
            f"list_attn_bwd_bf16 is smooth-only (SMOOTH_CUTOFF.md): process cutoff mode {key!r}"
        )
    _SMOOTH_OK.add(key)


_DNSB = []


def _bind_dnsb():
    """Register the plain (unkeyed) copy of ``win_dense_overlap.py`` as the module ``win_dense_overlap`` while a list copy executes (it only borrows the generic ``dense_cast_body`` JIT function, which takes H / HL as arguments)."""
    if not _DNSB:
        spec = importlib.util.spec_from_file_location(
            "win_dense_overlap", os.path.join(_DIR, "win_dense_overlap.py")
        )
        m = importlib.util.module_from_spec(spec)
        sys.modules["win_dense_overlap"] = m
        spec.loader.exec_module(m)
        _DNSB.append(m)
    sys.modules["win_dense_overlap"] = _DNSB[0]


def _taper_width():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel switches;
    default 0.5), read on every call: the window kernels bake it at compile time, so each value gets its own module copies (``_bundle``)."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    dl = float(_cutoff_mode.attn_cutoff_delta())
    if not dl > 0.0:
        raise ValueError(f"attn_cutoff_delta must be > 0, got {dl}")
    return dl


def _bundle(H, HL, C):
    key = (int(H), int(HL), int(C), _taper_width())
    mods = _COPIES.get(key)
    if mods is not None:
        return mods
    if C < 32 or C % 32 != 0 or C > 8192:
        raise ValueError(f"slot capacity C must be a multiple of 32 in [32, 8192], got {C}")
    with _LOCK:
        mods = _COPIES.get(key)
        if mods is not None:
            return mods
        mods = {}
        _bind_dnsb()
        try:
            for s in _STEMS:
                name = f"_rbwd_{s}_h{key[0]}_hl{key[1]}_c{key[2]}_d{key[3]!r}"
                spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, s + ".py"))
                m = importlib.util.module_from_spec(spec)
                m._VARHEAD_GEOMETRY = (key[0], key[1])
                m._SLOT_CAP = key[2]
                m._CM_DELTA = key[3]  # the compile-time taper width of this copy (``CM_DELTA``)
                sys.modules[name] = m
                spec.loader.exec_module(m)
                mods[s] = m
        finally:
            sys.modules.pop("win_dense_overlap", None)
        _COPIES[key] = mods
    return mods


def run(*args):
    """The accumulating backward (``..., dD, d_nbr_disp_acc, dpos_acc, dq, ..., dpos``: 35 positional arguments: the outputs ``d_nbr_disp`` / ``dpos`` are ``acc + gradient``, the accumulators may alias them) or the plain backward (33 arguments, no accumulators: the outputs are the plain gradients)."""
    if len(args) == 33:
        d_nbr_disp, dpos = args[-2], args[-1]
        clear = (*args[25:31], d_nbr_disp if int(args[16]) else d_nbr_disp.view(-1)[:0], dpos)
        pd_clear.run(*clear)
        args = (*args[:25], d_nbr_disp, dpos, *args[25:])
    elif len(args) == 35:
        P_, N_, NR_ = int(args[0].shape[0]), int(args[1].shape[2]), int(args[0].shape[2])
        square = int(args[20]) == 0 and NR_ == N_
        if not (square and (N_ < 768 or (P_ == 1 and N_ > 5120))):
            zero_out.run(*args[27:], keep_acc=True)
    else:
        raise TypeError(f"expected 33 or 35 arguments, got {len(args)}")
    return _run_acc(*args)


def _run_acc(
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
    d_nbr_disp_acc,
    dpos_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
):
    _require_smooth()
    P, H, NR, _ = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[-1])
    r0 = int(row0)
    mods = _bundle(H, HL, C)
    full_overlap = r0 == 0 and NR == N
    direct_overlap = full_overlap and P > 1 and N < 768
    dpos_grad = dpos if direct_overlap else torch.empty_like(dpos)
    a = (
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
        d_nbr_disp_acc,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos_grad,
    )
    if full_overlap:
        if direct_overlap:
            mods["win_list_overlap"].run(*a, dpos_acc, dpos)
        else:
            dense = mods["win_dense_overlap"]
            lo = mods["win_list_overlap"]
            ws = dense.prealloc(*a, row0=r0, defer_zero=True)
            if P == 1 and (N + 31) // 32 < lo.UQ_MIN_NW:
                fuse_epi = N > 0
                lst_launch = lo.run_list_only(
                    *a,
                    row0=r0,
                    zero_ws=ws[0],
                    stage=-1,
                    dense_epilogue=(ws, dpos_acc, dpos, int(tile_cols.shape[-1]))
                    if fuse_epi
                    else None,
                )
                da = a[:24] + a[25:]
                lst_launch(1)
                dense.run(*da, dpos_acc=dpos_acc, dpos_out=dpos, ws=ws, row0=r0, dgrp=1)
                if N <= 128:
                    lst_launch(5)
                    dense.run(*da, dpos_acc=dpos_acc, dpos_out=dpos, ws=ws, row0=r0, dgrp=2)
                    lst_launch(4)
                else:
                    lst_launch(2)
                    dense.run(*da, dpos_acc=dpos_acc, dpos_out=dpos, ws=ws, row0=r0, dgrp=2)
                lst_launch(3)
            else:
                lo.run_list_only(*a, row0=r0, zero_ws=ws[0])
                dense.run(*(a[:24] + a[25:]), dpos_acc=dpos_acc, dpos_out=dpos, ws=ws, row0=r0)
    else:
        dense = mods["win_dense_overlap"]
        ws = dense.prealloc(*a, row0=r0, defer_zero=True)
        mods["win_list_overlap"].run_list_only(*a, row0=r0, zero_ws=ws[0])
        dense.run(*(a[:24] + a[25:]), dpos_acc=dpos_acc, dpos_out=dpos, ws=ws, row0=r0)
