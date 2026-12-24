# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Periodic dense-head attention forward on contract-v3 tile tables, Hopper (sm_90a), CuTe DSL: entry / routing."""

import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


import compact_attn  # noqa: E402
import compact_attn_dense  # noqa: E402
import compact_tables  # noqa: E402
import cuda.bindings.driver as cuda  # noqa: E402
import cutlass.cute as cute  # noqa: E402
import periodic_fwd_small_n  # noqa: E402
from cutlass import Float32, Int32  # noqa: E402
from cutlass.cute.runtime import from_dlpack  # noqa: E402

DH = 128
BM = 128
CT = 32
PREP_T = 256
GRP_W = 16
COMPACT_FRAC = 0.7
COMPACT_MAX_BYTES = 8 << 30
COMPACT_MIN_N = 3072


def _ct(t, ld):
    return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=ld)


@cute.jit
def _compact_host(
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mcnt: cute.Tensor,
    mcmask: cute.Tensor,
    mgrp: cute.Tensor,
    mvnv: cute.Tensor,
    mvkey: cute.Tensor,
    mbcnt: cute.Tensor,
    mvlb: cute.Tensor,
    mvpair: cute.Tensor,
    mvt: cute.Tensor,
    mvb: cute.Tensor,
    mvgrp: cute.Tensor,
    stream: cuda.CUstream,
):
    NL = mrp.shape[0]
    P = mrp.shape[1]
    CAPT = mcols.shape[2]
    compact_tables._cmask_kernel(mlb, moff, mpair, mcnt, mcmask, mgrp).launch(
        grid=(CAPT, NL * P, 1), block=(128, 1, 1), stream=stream
    )
    compact_tables._vtab_kernel(
        mrp, mcols, mlb, mpair, mcnt, mcmask, mgrp, mvnv, mvkey, mvlb, mbcnt
    ).launch(grid=(CAPT, NL * P, 1), block=(128, 1, 1), stream=stream)
    compact_tables._vent_kernel(
        mrp, moff, mpair, mt, mb, mcnt, mcmask, mgrp, mbcnt, mvpair, mvt, mvb, mvgrp
    ).launch(grid=(CAPT, NL * P, 1), block=(128, 1, 1), stream=stream)


_COMPILED = {}


def _nspl(ctas, sms, maxb):
    return min(
        range(1, max(1, min(16, maxb)) + 1),
        key=lambda n: ((ctas * n + sms - 1) // sms) / n * (1.0 + 0.03 * n),
    )


def _live_fraction(context) -> float:
    """Estimated fraction of a row tile's keys within the envelope of some row of the tile (largest c1 of the call): sphere of radius c1 + (row tile radius) at the pack's density over the cell volume."""
    si = context.get("setup_inputs") or {}
    prm, cell, am = si.get("params"), si.get("cell"), si.get("amask")
    if prm is None or cell is None or am is None:
        return 1.0
    try:
        c1 = float(torch.as_tensor(prm).detach().float().cpu()[:, 1, 0].max())
        cl = torch.as_tensor(cell).detach().double().cpu()
        nat = torch.as_tensor(am).detach().cpu().ne(0).sum(-1).double()
        frac = 0.0
        for p in range(cl.shape[0]):
            vol = abs(float(torch.linalg.det(cl[p])))
            n = max(1.0, float(nat[p]))
            if not (vol > 0.0 and math.isfinite(vol) and math.isfinite(c1)):
                return 1.0
            rt = 0.55 * (128.0 * vol / n) ** (1.0 / 3.0)
            frac = max(frac, 4.18879 * (c1 + rt) ** 3 / vol)
        return min(1.0, frac)
    except Exception:  # noqa: BLE001
        return 1.0


def setup(context):
    ax = context["axes"]
    dev = torch.device(context["device"])
    NL, P, N, HD, CAPT, CAPE = (int(ax[k]) for k in ("NL", "P", "N", "HD", "CAPT", "CAPE"))
    use_small = NL == 1 and (N == 32 or (N == 128 and CAPE > 10000))
    if use_small:
        built = periodic_fwd_small_n.setup(context)
        return {
            "state": {"route": "small", "inner": built["state"]},
            "input_buffers": built.get("input_buffers", {}),
        }
    Z = NL * P
    TR = (N + BM - 1) // BM
    frac = _live_fraction(context)
    compact = (
        N >= COMPACT_MIN_N and frac < COMPACT_FRAC and Z * CAPT * BM * CT * 4 <= COMPACT_MAX_BYTES
    )
    win4 = N <= 1008 and CAPE > 500000
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(idx).multi_processor_count
    nbmax = ((N + CT - 1) // CT + 1) // 2
    if compact:
        nbmax = max(1, int(math.ceil(nbmax * frac)))
    nspl = _nspl(TR * HD * Z, sms, nbmax)
    i32 = torch.int32
    st = {
        "route": "attn",
        "compact": compact,
        "win4": win4,
        "nspl": nspl,
        "frac": frac,
        "kp": torch.empty(Z * HD * 3 * N * DH, dtype=torch.bfloat16, device=dev),
        "vp": torch.empty(Z * HD * 3 * N * DH, dtype=torch.bfloat16, device=dev),
        "grp": torch.zeros((Z, CAPT, GRP_W), dtype=i32, device=dev),
        "po": torch.empty(
            (Z, HD, nspl, N, DH) if nspl > 1 else (1, 1, 1, 1, DH), dtype=torch.float32, device=dev
        ),
        "pl": torch.empty(
            (Z, HD, nspl, N) if nspl > 1 else (1, 1, 1, 4), dtype=torch.float32, device=dev
        ),
    }
    if compact:
        st.update(
            {
                "cmask": torch.zeros((Z, CAPT), dtype=i32, device=dev),
                "vnv": torch.zeros((Z, TR + 1), dtype=i32, device=dev),
                "vkey": torch.zeros((Z, CAPT, CT), dtype=i32, device=dev),
                "bcnt": torch.zeros((Z, CAPT, 8), dtype=i32, device=dev),
                "vlb": torch.zeros((NL, P, CAPT, BM, CT), dtype=torch.float32, device=dev),
                "vpair": torch.zeros((NL, P, CAPE), dtype=i32, device=dev),
                "vt": torch.zeros((NL, P, CAPE), dtype=torch.float32, device=dev),
                "vb": torch.zeros((NL, P, CAPE), dtype=torch.float32, device=dev),
                "vgrp": torch.zeros((Z, CAPT, GRP_W), dtype=i32, device=dev),
            }
        )
    else:
        st.update(
            {
                "vkey": torch.zeros((1, 1, CT), dtype=i32, device=dev),
                "vnv": torch.zeros((1, 2), dtype=i32, device=dev),
            }
        )
    return {"state": st, "input_buffers": {}}


def run(
    q,
    k,
    v,
    pos,
    cell,
    amask,
    sid,
    params,
    tile_rowptr,
    tile_cols,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    scale,
    delta,
    periodic,
    layout,
    state,
    o,
    lse,
):
    if int(periodic) != 1:
        raise NotImplementedError("periodic dense forward only (periodic = 1)")
    if state["route"] == "small":
        periodic_fwd_small_n.run(
            q,
            k,
            v,
            pos,
            cell,
            amask,
            sid,
            params,
            tile_rowptr,
            tile_cols,
            pt_rowptr,
            pt_cols,
            pt_lb,
            pt_off,
            pt_pair,
            pt_t,
            pt_b,
            pt_counts,
            scale,
            delta,
            periodic,
            layout,
            state["inner"],
            o,
            lse,
        )
        return
    NL, P, HD, N, _ = (int(x) for x in q.shape)
    CAPT = int(pt_cols.shape[2])
    CAPE = int(pt_pair.shape[2])
    Z = NL * P
    if Z * HD * N > (1 << 26):
        raise NotImplementedError("NL * P * HD * N > 2^26")
    nspl = state["nspl"]
    compact = state["compact"]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    mrp, mcols, mlb, moff, mpair, mt, mb = (
        _ct(pt_rowptr, 2),
        _ct(pt_cols, 2),
        _ct(pt_lb, 4),
        _ct(pt_off, 2),
        _ct(pt_pair, 2),
        _ct(pt_t, 2),
        _ct(pt_b, 2),
    )
    if compact:
        cargs = (
            mrp,
            mcols,
            mlb,
            moff,
            mpair,
            mt,
            mb,
            _ct(pt_counts, 2),
            _ct(state["cmask"], 1),
            _ct(state["grp"], 2),
            _ct(state["vnv"], 1),
            _ct(state["vkey"], 2),
            _ct(state["bcnt"], 2),
            _ct(state["vlb"], 4),
            _ct(state["vpair"], 2),
            _ct(state["vt"], 2),
            _ct(state["vb"], 2),
            _ct(state["vgrp"], 2),
        )
        fn = _COMPILED.get("compact")
        if fn is None:
            fn = cute.compile(_compact_host, *cargs, stream)
            _COMPILED["compact"] = fn
        fn(*cargs, stream)
        tl_lb, tl_pair, tl_t, tl_b, tl_grp = (
            _ct(state["vlb"], 4),
            _ct(state["vpair"], 2),
            _ct(state["vt"], 2),
            _ct(state["vb"], 2),
            _ct(state["vgrp"], 2),
        )
        NGB, QB = 0, 1
    else:
        tl_lb, tl_pair, tl_t, tl_b, tl_grp = mlb, mpair, mt, mb, _ct(state["grp"], 2)
        QB = max(1, min(8, -(-CAPE // (CAPT * 1024))))
        NGB = Z * CAPT * QB
    NSB = (2 * Z * HD * N * 16 + PREP_T - 1) // PREP_T
    mod = compact_attn_dense if state["win4"] else compact_attn
    args = (
        _ct(q, 4),
        _ct(k, 4),
        _ct(v, 4),
        _ct(state["kp"], 0),
        _ct(state["vp"], 0),
        mrp,
        mcols,
        tl_lb,
        moff,
        tl_pair,
        tl_t,
        tl_b,
        tl_grp,
        _ct(params, 2),
        _ct(o, 4),
        _ct(lse, 3),
        _ct(state["po"], 4),
        _ct(state["pl"], 3),
        _ct(state["vkey"], 2),
        _ct(state["vnv"], 1),
    )
    scal = (Float32(float(scale)), Int32(NSB), Int32(NGB), Int32(QB), Int32(0))
    key = ("attn", state["win4"], nspl, compact)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(mod._host, *args, *scal, stream, nspl, compact)
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
