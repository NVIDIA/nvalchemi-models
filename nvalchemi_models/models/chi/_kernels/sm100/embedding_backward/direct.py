# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Uint32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from stress_common import put_stress

NB, HD, G = 128, 512, 2
H2, H8 = 2 * HD, 8 * HD
NRO = 8 * NB
LOG2E = 1.4426950408889634
SINGULAR_TOL = 1e-6
NUM_SMS = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
USE_PDL = True
TC_TILER = (128, 128, 32)
TC_STAGES = 4
G3_ST = 3
TC_THREADS = 192
NSPLIT_CTAS = 2 * NUM_SMS
LW = 8
FT = 256
ZW_BASE = NRO + H2 + H8
LIST_MINB = 4


@cute.jit
def _ld4(t: cute.Tensor, q: Int32, dst: cute.Tensor):
    cute.autovec_copy(cute.local_tile(t, (4,), (q,)), dst)


@cute.jit
def _st4(src: cute.Tensor, t: cute.Tensor, q: Int32):
    cute.autovec_copy(src, cute.local_tile(t, (4,), (q,)))


@cute.jit
def _sig(v: Float32) -> Float32:
    return cute.rcp(
        Float32(1.0) + cute.exp2(-v * Float32(LOG2E), fastmath=True),
        approx=True,
        ftz=True,
    )


@cute.jit
def _split3(v: cute.Tensor, dst: cute.Tensor, off: Int32, pstride: Int32):
    x = v.load()
    hb = x.bitcast(Int32) & Int32(-65536)
    r = x - hb.bitcast(Float32)
    mb = r.bitcast(Int32) & Int32(-65536)
    lo = r - mb.bitcast(Float32)
    hu = hb.bitcast(Uint32)
    mu = mb.bitcast(Uint32)
    lu = lo.bitcast(Uint32)
    p = cute.make_rmem_tensor(cute.make_layout(2), Uint32)
    for i in cutlass.range_constexpr(2):
        p[i] = Uint32(cute.arch.prmt(hu[2 * i], hu[2 * i + 1], 0x7632))
    cute.autovec_copy(cute.recast_tensor(p, BFloat16), cute.local_tile(dst, (4,), (off // 4,)))
    for i in cutlass.range_constexpr(2):
        p[i] = Uint32(cute.arch.prmt(mu[2 * i], mu[2 * i + 1], 0x7632))
    cute.autovec_copy(
        cute.recast_tensor(p, BFloat16), cute.local_tile(dst, (4,), ((off + pstride) // 4,))
    )
    for i in cutlass.range_constexpr(2):
        p[i] = Uint32(cute.arch.prmt(lu[2 * i], lu[2 * i + 1], 0x7632))
    cute.autovec_copy(
        cute.recast_tensor(p, BFloat16), cute.local_tile(dst, (4,), ((off + 2 * pstride) // 4,))
    )


WS_UNROLL = 2


def _split_threads(D):
    return 32 * _nwr(D, True) if (D >= 1280 or _nwr(D, True) < 4) else 128


def _wsplit_plan(D, L1: bool, ngr, wf1: bool, W0: bool = True, KINDS=None):
    segs = []
    if KINDS is not None:
        sz = (
            D * D // 4,
            D * (2 * HD) // 4,
            (2 * HD) * (4 * HD * ngr) // 4,
            HD * (4 * NB * ngr) // 4,
        )
        segs = [(k, sz[k]) for k in KINDS]
    elif L1:
        if W0:
            segs.append((0, D * D // 4))
    elif W0:
        segs.append((1, D * (2 * HD) // 4))
    if KINDS is None and L1 == wf1:
        segs.append((2, (2 * HD) * (4 * HD * ngr) // 4))
        segs.append((3, HD * (4 * NB * ngr) // 4))
    out = []
    off = 0
    cmax = NSPLIT_CTAS
    if D < 2048 and (ngr > 1 or D < 1280):
        cmax = (4 if D >= 1280 else 8) * NUM_SMS
    split_t = _split_threads(D)
    for k, n in segs:
        c = max(1, min(cmax, -(-n // (4 * split_t))))
        out.append((k, n, c, off))
        off += c
    return tuple(out)


def _wsplit_ctas(D, L1, ngr, wf1, W0=True, KINDS=None):
    return sum(c for _, _, c, _ in _wsplit_plan(D, L1, ngr, wf1, W0, KINDS))


@cute.jit
def _wsplit_dispatch(
    sb: Int32,
    tidx: Int32,
    w_node: cute.Tensor,
    w_post2: cute.Tensor,
    w_post1: cute.Tensor,
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    wn3: cute.Tensor,
    w23: cute.Tensor,
    w13: cute.Tensor,
    wro3: cute.Tensor,
    D: cutlass.Constexpr[int],
    L1: cutlass.Constexpr[bool],
    NGR: cutlass.Constexpr[int],
    WF1: cutlass.Constexpr[bool],
    W0: cutlass.Constexpr[bool] = True,
    KINDS: cutlass.Constexpr = None,
):
    plan = _wsplit_plan(D, L1, NGR, WF1, W0, KINDS)
    split_t = _split_threads(D)
    for i in cutlass.range_constexpr(len(plan)):
        kind, n, c, off = plan[i]
        if sb >= off:
            if sb < off + c:
                j0 = (sb - off) * split_t + tidx
                if const_expr(kind == 0):
                    _wsplit_seg(w_node, wn3, n, j0, c * split_t, 0, D)
                if const_expr(kind == 1):
                    _wsplit_seg(w_post2, w23, n, j0, c * split_t, 1, D)
                if const_expr(kind == 2):
                    _wsplit_seg(w_post1, w13, n, j0, c * split_t, 2, D, 256 * NGR)
                if const_expr(kind == 3):
                    _wsplit_ro(w_occ0, w_mom0, w_occ1, w_mom1, wro3, j0, c * split_t, NGR)


@cute.jit
def _split3_8(v: cute.Tensor, dst: cute.Tensor, off: Int32, pstride: Int32):
    x = v.load()
    hb = x.bitcast(Int32) & Int32(-65536)
    r = x - hb.bitcast(Float32)
    mb = r.bitcast(Int32) & Int32(-65536)
    lo = r - mb.bitcast(Float32)
    hu = hb.bitcast(Uint32)
    mu = mb.bitcast(Uint32)
    lu = lo.bitcast(Uint32)
    p = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
    for i in cutlass.range_constexpr(4):
        p[i] = Uint32(cute.arch.prmt(hu[2 * i], hu[2 * i + 1], 0x7632))
    cute.autovec_copy(cute.recast_tensor(p, BFloat16), cute.local_tile(dst, (8,), (off // 8,)))
    for i in cutlass.range_constexpr(4):
        p[i] = Uint32(cute.arch.prmt(mu[2 * i], mu[2 * i + 1], 0x7632))
    cute.autovec_copy(
        cute.recast_tensor(p, BFloat16), cute.local_tile(dst, (8,), ((off + pstride) // 8,))
    )
    for i in cutlass.range_constexpr(4):
        p[i] = Uint32(cute.arch.prmt(lu[2 * i], lu[2 * i + 1], 0x7632))
    cute.autovec_copy(
        cute.recast_tensor(p, BFloat16), cute.local_tile(dst, (8,), ((off + 2 * pstride) // 8,))
    )


@cute.jit
def _wsplit_seg(
    src: cute.Tensor,
    dst: cute.Tensor,
    n: cutlass.Constexpr[int],
    j0: Int32,
    jstep: Int32,
    MODE: cutlass.Constexpr[int],
    D: cutlass.Constexpr[int],
    IPR: cutlass.Constexpr[int] = HD,
):
    v = cute.make_rmem_tensor(cute.make_layout(8 * WS_UNROLL), Float32)
    for jb in cutlass.range(j0, n // 2, jstep * WS_UNROLL):
        for u in cutlass.range_constexpr(WS_UNROLL):
            i8 = jb + u * jstep
            if i8 < n // 2:
                q = 2 * i8
                if const_expr(MODE == 0):
                    k = q // (D // 4)
                    q = k * (D // 2) + D // 4 + (q - k * (D // 4))
                if const_expr(MODE == 2):
                    h2 = q // (2 * IPR)
                    q = h2 * (2 * HD) + (q - h2 * (2 * IPR))
                _ld4(src, q, cute.local_tile(v, (4,), (2 * u,)))
                _ld4(src, q + 1, cute.local_tile(v, (4,), (2 * u + 1,)))
        for u in cutlass.range_constexpr(WS_UNROLL):
            i8 = jb + u * jstep
            if i8 < n // 2:
                if const_expr(MODE == 0):
                    _split3_8(cute.local_tile(v, (8,), (u,)), dst, i8 * 8, D * D)
                if const_expr(MODE == 1):
                    _split3_8(cute.local_tile(v, (8,), (u,)), dst, i8 * 8, D * (2 * HD))
                if const_expr(MODE == 2):
                    h = i8 // IPR
                    _split3_8(
                        cute.local_tile(v, (8,), (u,)),
                        dst,
                        h * (24 * HD) + (i8 - h * IPR) * 8,
                        8 * HD,
                    )


@cute.jit
def _wsplit_ro(
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    wro3: cute.Tensor,
    j0: Int32,
    jstep: Int32,
    NGR: cutlass.Constexpr[int],
):
    v = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for j in cutlass.range(j0, HD * (NGR * NB), jstep):
        k = j // (NGR * NB)
        c4 = j - k * (NGR * NB)
        b = c4 // (NB // 4)
        q = k * (NB // 4) + (c4 - b * (NB // 4))
        if b == 0:
            _ld4(w_occ0, q, v)
        else:
            if b < 4:
                _ld4(w_mom0, q, v)
            else:
                if b == 4:
                    _ld4(w_occ1, q, v)
                else:
                    _ld4(w_mom1, q, v)
        _split3(v, wro3, k * (8 * NB) + c4 * 4, HD * (8 * NB))


NWR_NC8 = 4
NWR_NC6 = 3
NWR_WIDE_NC = 16


def _nwr(D, TF=False):
    if not TF:
        return 4
    nc = D // 128
    if nc == 8 and NWR_NC8:
        return NWR_NC8
    if nc == 6 and NWR_NC6:
        return NWR_NC6
    if nc <= 8:
        return max(4, nc)
    if nc <= 16 and nc < NWR_WIDE_NC:
        return min(8, -(-nc // 2))
    return min(8, -(-nc // 4))


@cute.jit
def _bsum2(
    a: Float32,
    b: Float32,
    red: cute.Tensor,
    slot: cutlass.Constexpr[int],
    warp: Int32,
    lane: Int32,
    NW: cutlass.Constexpr[int],
):
    a = cute.arch.warp_reduction_sum(a)
    b = cute.arch.warp_reduction_sum(b)
    if lane == 0:
        red[slot * 32 + warp * 2] = a
        red[slot * 32 + warp * 2 + 1] = b
    cute.arch.sync_threads()
    sa = Float32(0.0)
    sb = Float32(0.0)
    for w in cutlass.range_constexpr(NW):
        sa = sa + red[slot * 32 + w * 2]
        sb = sb + red[slot * 32 + w * 2 + 1]
    return sa, sb


@cute.kernel
def _k_rows1(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    npre: cute.Tensor,
    g_in0: cute.Tensor,
    g_node: cute.Tensor,
    amask: cute.Tensor,
    dnp: cute.Tensor,
    dposw: cute.Tensor,
    vrow: cute.Tensor,
    w_node: cute.Tensor,
    w_post2: cute.Tensor,
    w_post1: cute.Tensor,
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    wn3: cute.Tensor,
    w23: cute.Tensor,
    w13: cute.Tensor,
    wro3: cute.Tensor,
    zb: cute.Tensor,
    virial: cute.Tensor,
    forces: cute.Tensor,
    stress: cute.Tensor,
    acc64: cute.Tensor,
    M: Int32,
    S9: Int32,
    eps: Float32,
    zd: cute.Tensor,
    zc: cute.Tensor,
    nzc: Int32,
    D: cutlass.Constexpr[int],
    WF1: cutlass.Constexpr[bool],
    FF: cutlass.Constexpr[bool],
    W0: cutlass.Constexpr[bool] = True,
    KINDS: cutlass.Constexpr = None,
    ZH: cutlass.Constexpr[bool] = False,
    ZD: cutlass.Constexpr[bool] = False,
    SKIPPAD: cutlass.Constexpr[bool] = False,
    ZOUT: cutlass.Constexpr[bool] = True,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NW = _nwr(D, True)
    T = 32 * NW
    nblkz, _, _ = cute.arch.grid_dim()
    for q in cutlass.range(bidx * T + tidx, nzc, nblkz * T):
        zc[q] = Float32(0.0)
    smem = cutlass.utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout(2 * 32), 16)
    if bidx >= M:
        if tidx < _split_threads(D):
            _wsplit_dispatch(
                bidx - M,
                tidx,
                w_node,
                w_post2,
                w_post1,
                w_occ0,
                w_mom0,
                w_occ1,
                w_mom1,
                wn3,
                w23,
                w13,
                wro3,
                D,
                True,
                2,
                WF1,
                W0,
                KINDS,
            )
    else:
        row = bidx
        warp = tidx // 32
        lane = tidx % 32
        if const_expr(ZOUT):
            if tidx < 3:
                dposw[row * 3 + tidx] = Float32(0.0)
            if tidx < 6:
                vrow[row * 6 + tidx] = Float32(0.0)
        if const_expr(FF):
            z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for i in cutlass.range_constexpr(4):
                z4[i] = Float32(0.0)
            for q in cutlass.range(tidx, ZW_BASE // 4 + D // 4, T):
                _st4(z4, zb, row * (ZW_BASE // 4 + D // 4) + q)
        if const_expr(ZH):
            zh4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for i in cutlass.range_constexpr(4):
                zh4[i] = Float32(0.0)
            for q in cutlass.range(tidx, H2 // 4, T):
                _st4(zh4, zb, row * (H2 // 4) + q)
        if const_expr(ZD):
            zd4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for i in cutlass.range_constexpr(4):
                zd4[i] = Float32(0.0)
            for q in cutlass.range(tidx, D // 4, T):
                _st4(zd4, zd, row * (D // 4) + q)
        NC = D // 128
        NCW = (NC + NW - 1) // NW
        NV = NCW * 4
        xr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        gi = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        dn = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        dx = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        npr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        if const_expr(SKIPPAD or D < 1280):
            gn = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        base = row * (D // 4)
        if const_expr(SKIPPAD):
            am = Float32(0.0)
            if amask[row] != 0:
                am = Float32(1.0)
            for e in cutlass.range_constexpr(NV):
                xr[e] = Float32(0.0)
                gi[e] = Float32(0.0)
                dn[e] = Float32(0.0)
                dx[e] = Float32(0.0)
                npr[e] = Float32(0.0)
                gn[e] = Float32(0.0)
            if am != Float32(0.0):
                for k in cutlass.range_constexpr(NCW):
                    chq = cutlass.min(k * NW + warp, NC - 1)
                    _ld4(x0, base + chq * 32 + lane, cute.local_tile(xr, (4,), (k,)))
                    _ld4(g_in0, chq * 32 + lane, cute.local_tile(gi, (4,), (k,)))
                    _ld4(dxn0, base + chq * 32 + lane, cute.local_tile(dn, (4,), (k,)))
                    _ld4(dx0, base + chq * 32 + lane, cute.local_tile(dx, (4,), (k,)))
                    _ld4(npre, base + chq * 32 + lane, cute.local_tile(npr, (4,), (k,)))
                    _ld4(g_node, chq * 32 + lane, cute.local_tile(gn, (4,), (k,)))
        else:
            for k in cutlass.range_constexpr(NCW):
                ch = cutlass.min(k * NW + warp, NC - 1)
                _ld4(x0, base + ch * 32 + lane, cute.local_tile(xr, (4,), (k,)))
                _ld4(g_in0, ch * 32 + lane, cute.local_tile(gi, (4,), (k,)))
                _ld4(dxn0, base + ch * 32 + lane, cute.local_tile(dn, (4,), (k,)))
                if const_expr(D < 1280):
                    _ld4(dx0, base + ch * 32 + lane, cute.local_tile(dx, (4,), (k,)))
                    _ld4(npre, base + ch * 32 + lane, cute.local_tile(npr, (4,), (k,)))
                    _ld4(g_node, ch * 32 + lane, cute.local_tile(gn, (4,), (k,)))
            am = Float32(0.0)
            if amask[row] != 0:
                am = Float32(1.0)
        ss = Float32(0.0)
        sd = Float32(0.0)
        for k in cutlass.range_constexpr(NCW):
            vf = Float32(0.0)
            if k * NW + warp < NC:
                vf = Float32(1.0)
            for i in cutlass.range_constexpr(4):
                e = k * 4 + i
                ss = ss + vf * (xr[e] * xr[e])
                if const_expr(SKIPPAD or D < 1280):
                    sd = sd + vf * (xr[e] * (gi[e] * dn[e]))
                else:
                    dn[e] = gi[e] * dn[e]
                    sd = sd + vf * (xr[e] * dn[e])
        ss, sd = _bsum2(ss, sd, red, 0, warp, lane, NW)
        r0 = cute.math.rsqrt(ss / Float32(D) + eps)
        cb0 = r0 * (sd / Float32(D))
        ss1 = Float32(0.0)
        sd1 = Float32(0.0)
        for k in cutlass.range_constexpr(NCW):
            if const_expr((not SKIPPAD) and D >= 1280):
                chg = cutlass.min(k * NW + warp, NC - 1)
                _ld4(dx0, base + chg * 32 + lane, cute.local_tile(dx, (4,), (k,)))
                _ld4(npre, base + chg * 32 + lane, cute.local_tile(npr, (4,), (k,)))
                _ld4(g_node, chg * 32 + lane, cute.local_tile(gi, (4,), (k,)))
            vf = Float32(0.0)
            if k * NW + warp < NC:
                vf = Float32(1.0)
            for i in cutlass.range_constexpr(4):
                e = k * 4 + i
                if const_expr(SKIPPAD or D < 1280):
                    dX = am * (dx[e] + r0 * (gi[e] * dn[e] - xr[e] * r0 * cb0))
                    dx[e] = dX
                else:
                    dX = am * (dx[e] + r0 * (dn[e] - xr[e] * r0 * cb0))
                    dx[e] = gi[e] * dX
                v = npr[e]
                sg = _sig(v)
                u = v * sg
                xr[e] = u
                npr[e] = sg * (Float32(1.0) + v * (Float32(1.0) - sg))
                ss1 = ss1 + vf * (u * u)
                if const_expr(SKIPPAD or D < 1280):
                    sd1 = sd1 + vf * (u * (gn[e] * dX))
                else:
                    sd1 = sd1 + vf * (u * dx[e])
        ss1, sd1 = _bsum2(ss1, sd1, red, 1, warp, lane, NW)
        r1 = cute.math.rsqrt(ss1 / Float32(D) + eps)
        cb1 = r1 * (sd1 / Float32(D))
        for k in cutlass.range_constexpr(NCW):
            ch = k * NW + warp
            if ch < NC:
                for i in cutlass.range_constexpr(4):
                    e = k * 4 + i
                    if const_expr(SKIPPAD or D < 1280):
                        dn[e] = r1 * (gn[e] * dx[e] - xr[e] * r1 * cb1) * npr[e]
                    else:
                        dn[e] = r1 * (dx[e] - xr[e] * r1 * cb1) * npr[e]
                if const_expr(FF):
                    _st4(cute.local_tile(dn, (4,), (k,)), dnp, row * (D // 4) + ch * 32 + lane)
                else:
                    _split3(
                        cute.local_tile(dn, (4,), (k,)),
                        dnp,
                        row * (3 * D) + (ch * 32 + lane) * 4,
                        D,
                    )


@cute.kernel
def _k_rows2(
    P1: cute.Tensor,
    p2pre: cute.Tensor,
    g_disp: cute.Tensor,
    amask: cute.Tensor,
    dp2: cute.Tensor,
    w_post2: cute.Tensor,
    w_post1: cute.Tensor,
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    w23: cute.Tensor,
    w13: cute.Tensor,
    wro3: cute.Tensor,
    M: Int32,
    eps: Float32,
    MS: Int32,
    nsp: Int32,
    p1off4: Int32,
    p1p4: Int32,
    wfp: cute.Tensor,
    wf3: cute.Tensor,
    nwf: Int32,
    D: cutlass.Constexpr[int],
    SK: cutlass.Constexpr[int],
    WF1: cutlass.Constexpr[bool],
    FF: cutlass.Constexpr[bool],
    W0: cutlass.Constexpr[bool] = True,
    KINDS: cutlass.Constexpr = None,
    WFC: cutlass.Constexpr[int] = 0,
    ZRO: cutlass.Constexpr[bool] = False,
    SKIPPAD: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    NW = _nwr(D, True)
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout(32), 16)
    if bidx < nsp:
        if tidx < _split_threads(D):
            _wsplit_dispatch(
                bidx,
                tidx,
                w_post2,
                w_post2,
                w_post1,
                w_occ0,
                w_mom0,
                w_occ1,
                w_mom1,
                w23,
                w23,
                w13,
                wro3,
                D,
                False,
                2,
                WF1,
                W0,
                KINDS,
            )
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    else:
        if const_expr(WFC > 0):
            if bidx - nsp < M:
                _rows2_body(
                    P1,
                    p2pre,
                    g_disp,
                    amask,
                    dp2,
                    red,
                    bidx - nsp,
                    tidx,
                    warp,
                    lane,
                    M,
                    eps,
                    MS,
                    p1off4,
                    p1p4,
                    D,
                    SK,
                    NW,
                    FF,
                    SKIPPAD,
                )
            else:
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
                acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                t4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                if const_expr(D == 768 and NW == 6):
                    active = tidx < 128
                    rounds = 4
                    stride = 128
                else:
                    active = True
                    rounds = (WF_V4 + 32 * NW - 1) // (32 * NW)
                    stride = 32 * NW
                if active:
                    for h in cutlass.range_constexpr(rounds):
                        q = h * stride + tidx
                        if q < WF_V4:
                            jw = (bidx - nsp - M) * WF_V4 + q
                            for i in cutlass.range_constexpr(4):
                                acc[i] = Float32(0.0)
                            for sw in cutlass.range(nwf):
                                _ld4(wfp, sw * (H2 * NRO // 4) + jw, t4)
                                for i in cutlass.range_constexpr(4):
                                    acc[i] = acc[i] + t4[i]
                            _split3(acc, wf3, jw * 4, H2 * NRO)
        else:
            if const_expr(ZRO):
                zr4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                for i in cutlass.range_constexpr(4):
                    zr4[i] = Float32(0.0)
                for q in cutlass.range(tidx, NRO // 4, 32 * NW):
                    _st4(zr4, wfp, (bidx - nsp) * (NRO // 4) + q)
            _rows2_body(
                P1,
                p2pre,
                g_disp,
                amask,
                dp2,
                red,
                bidx - nsp,
                tidx,
                warp,
                lane,
                M,
                eps,
                MS,
                p1off4,
                p1p4,
                D,
                SK,
                NW,
                FF,
                SKIPPAD,
            )


@cute.jit
def _rows2_body(
    P1: cute.Tensor,
    p2pre: cute.Tensor,
    g_disp: cute.Tensor,
    amask: cute.Tensor,
    dp2: cute.Tensor,
    red: cute.Tensor,
    row: Int32,
    tidx: Int32,
    warp: Int32,
    lane: Int32,
    M: Int32,
    eps: Float32,
    MS: Int32,
    p1off4: Int32,
    p1p4: Int32,
    D: cutlass.Constexpr[int],
    SK: cutlass.Constexpr[int],
    NW: cutlass.Constexpr[int],
    FF: cutlass.Constexpr[bool],
    SKIPPAD: cutlass.Constexpr[bool] = False,
):
    NC = D // 128
    NCW = (NC + NW - 1) // NW
    NV = NCW * 4
    SR = min(SK, 4)
    pr = cute.make_rmem_tensor(cute.make_layout(NV * SR), Float32)
    vr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    gr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dd = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    base = row * (D // 4)
    slab = MS * p1p4
    pbase = p1off4 + row * p1p4
    for e in cutlass.range_constexpr(NV):
        dd[e] = Float32(0.0)
    if const_expr(SKIPPAD):
        am = Float32(0.0)
        if amask[row] != 0:
            am = Float32(1.0)
        for e in cutlass.range_constexpr(NV):
            vr[e] = Float32(0.0)
            gr[e] = Float32(0.0)
        if am != Float32(0.0):
            for k in cutlass.range_constexpr(NCW):
                chq = cutlass.min(k * NW + warp, NC - 1)
                _ld4(p2pre, base + chq * 32 + lane, cute.local_tile(vr, (4,), (k,)))
                _ld4(g_disp, chq * 32 + lane, cute.local_tile(gr, (4,), (k,)))
    else:
        for k in cutlass.range_constexpr(NCW):
            ch = cutlass.min(k * NW + warp, NC - 1)
            _ld4(p2pre, base + ch * 32 + lane, cute.local_tile(vr, (4,), (k,)))
            _ld4(g_disp, ch * 32 + lane, cute.local_tile(gr, (4,), (k,)))
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if const_expr(SKIPPAD):
        if am != Float32(0.0):
            for r0 in cutlass.range_constexpr(0, SK, SR):
                for k in cutlass.range_constexpr(NCW):
                    chq = cutlass.min(k * NW + warp, NC - 1)
                    for s in cutlass.range_constexpr(SR):
                        if const_expr(r0 + s < SK):
                            _ld4(
                                P1,
                                (r0 + s) * slab + pbase + chq * 32 + lane,
                                cute.local_tile(pr, (4,), (s * NCW + k,)),
                            )
                for k in cutlass.range_constexpr(NCW):
                    for i in cutlass.range_constexpr(4):
                        for s in cutlass.range_constexpr(SR):
                            if const_expr(r0 + s < SK):
                                dd[k * 4 + i] = dd[k * 4 + i] + pr[(s * NCW + k) * 4 + i]
    else:
        for r0 in cutlass.range_constexpr(0, SK, SR):
            for k in cutlass.range_constexpr(NCW):
                ch = cutlass.min(k * NW + warp, NC - 1)
                for s in cutlass.range_constexpr(SR):
                    if const_expr(r0 + s < SK):
                        _ld4(
                            P1,
                            (r0 + s) * slab + pbase + ch * 32 + lane,
                            cute.local_tile(pr, (4,), (s * NCW + k,)),
                        )
            for k in cutlass.range_constexpr(NCW):
                for i in cutlass.range_constexpr(4):
                    for s in cutlass.range_constexpr(SR):
                        if const_expr(r0 + s < SK):
                            dd[k * 4 + i] = dd[k * 4 + i] + pr[(s * NCW + k) * 4 + i]
        am = Float32(0.0)
        if amask[row] != 0:
            am = Float32(1.0)
    ss = Float32(0.0)
    sd = Float32(0.0)
    for k in cutlass.range_constexpr(NCW):
        vf = Float32(0.0)
        if k * NW + warp < NC:
            vf = Float32(1.0)
        for i in cutlass.range_constexpr(4):
            e = k * 4 + i
            t = am * dd[e]
            dd[e] = t
            v = vr[e]
            sg = _sig(v)
            u = v * sg
            vr[e] = u
            pr[k * 4 + i] = sg * (Float32(1.0) + v * (Float32(1.0) - sg))
            ss = ss + vf * (u * u)
            sd = sd + vf * (u * (gr[e] * t))
    ss, sd = _bsum2(ss, sd, red, 0, warp, lane, NW)
    r = cute.math.rsqrt(ss / Float32(D) + eps)
    cb = r * (sd / Float32(D))
    for k in cutlass.range_constexpr(NCW):
        ch = k * NW + warp
        if ch < NC:
            for i in cutlass.range_constexpr(4):
                e = k * 4 + i
                dd[e] = r * (gr[e] * dd[e] - vr[e] * r * cb) * pr[e]
            if const_expr(FF):
                _st4(cute.local_tile(dd, (4,), (k,)), dp2, row * (D // 4) + ch * 32 + lane)
            else:
                _split3(
                    cute.local_tile(dd, (4,), (k,)), dp2, row * (3 * D) + (ch * 32 + lane) * 4, D
                )


@cute.kernel
def _k_dhp(
    P2: cute.Tensor,
    h_pre: cute.Tensor,
    dhp3: cute.Tensor,
    wfp: cute.Tensor,
    wf3: cute.Tensor,
    M: Int32,
    MS: Int32,
    nwf: Int32,
    SK: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    W4 = (2 * HD) // 4
    nmain = (M * W4 + 255) // 256
    if bidx < nmain:
        j = bidx * 256 + tidx
        hp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        jj = cutlass.min(j, M * W4 - 1)
        _ld4(h_pre, jj, hp)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if j < M * W4:
            m = j // W4
            c4 = j - m * W4
            acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            t4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for i in cutlass.range_constexpr(4):
                acc[i] = Float32(0.0)
            for s in cutlass.range_constexpr(SK):
                _ld4(P2, s * (MS * W4) + j, t4)
                for i in cutlass.range_constexpr(4):
                    acc[i] = acc[i] + t4[i]
            for i in cutlass.range_constexpr(4):
                v = hp[i]
                sg = _sig(v)
                acc[i] = acc[i] * (sg * (Float32(1.0) + v * (Float32(1.0) - sg)))
            _split3(acc, dhp3, m * (6 * HD) + c4 * 4, 2 * HD)
    else:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        jw = (bidx - nmain) * 256 + tidx
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        t4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for i in cutlass.range_constexpr(4):
            acc[i] = Float32(0.0)
        for s in cutlass.range(nwf):
            _ld4(wfp, s * (H2 * NRO // 4) + jw, t4)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + t4[i]
        _split3(acc, wf3, jw * 4, H2 * NRO)


WF_CTAS = (H2 * NRO // 4) // 256
WF_V4 = 512
PAIRS = ((2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0))
KB_PER_CHUNK = 2
TC_KB_PER_CHUNK = 2


@cute.kernel
def _k_tc(
    tiled_mma: cute.TiledMma,
    tma_a: cpasync.TmaInfo,
    tma_b: cpasync.TmaInfo,
    mC: cute.Tensor,
    tma_a1: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    mC1: cute.Tensor,
    n0: Int32,
    mt: Int32,
    nt: Int32,
    nkb: Int32,
    a_pt: Int32,
    b_pt: Int32,
    mt1: Int32,
    nkb1: Int32,
    a_pt1: Int32,
    b_pt1: Int32,
    a_nofs1: Int32,
    gm: cute.Tensor,
    Mrows: Int32,
    HAS2: cutlass.Constexpr[bool],
    SKIP1: cutlass.Constexpr[bool],
    ST: cutlass.Constexpr[int] = TC_STAGES,
    DHPA: cutlass.Constexpr[bool] = False,
    HS: cutlass.Constexpr[bool] = True,
    BPRE: cutlass.Constexpr[bool] = False,
    EPB: cutlass.Constexpr[bool] = False,
    UNEV: cutlass.Constexpr[bool] = False,
    REMAP: cutlass.Constexpr[bool] = False,
    HG: cutlass.Constexpr[bool] = False,
    TN: cutlass.Constexpr[int] = 128,
):
    TILER = (128, TN, 32)
    QN = TN // 4
    RP = 32 // QN
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    b, _, _ = cute.arch.block_idx()
    eq = (tidx % 32) % QN
    ers = (tidx % 32) // QN
    prob = Int32(0)
    by = b % nt
    bx = (b // nt) % mt
    bz = b // (mt * nt)
    kn = nkb
    apt = a_pt
    bpt = b_pt
    a0 = bz * nkb
    b0 = bz * nkb
    if const_expr(UNEV):
        nck = a_pt // KB_PER_CHUNK
        kc0 = (bz * nck) // nkb
        kc1 = ((bz + 1) * nck) // nkb
        a0 = kc0 * KB_PER_CHUNK
        b0 = kc0 * KB_PER_CHUNK
        kn = (kc1 - kc0) * KB_PER_CHUNK
    skip = Int32(0)
    if const_expr(REMAP):
        byb = by
        rml = tidx % 32
        rmg = Int32(0)
        for q in cutlass.range_constexpr(4):
            rmr = bx * 128 + q * 32 + rml
            if rmr < Mrows:
                if gm[rmr * 2 + 1] != Float32(0.0):
                    rmg = Int32(1)
        if cute.arch.vote_ballot_sync(rmg != Int32(0)) == Int32(0):
            hh = by // (nt // 2)
            byb = by - hh * (nt // 2)
            nck_ = a_pt // KB_PER_CHUNK
            zz = 2 * bz + hh
            kr0 = (zz * nck_) // (2 * nkb)
            kr1 = ((zz + 1) * nck_) // (2 * nkb)
            a0 = kr0 * KB_PER_CHUNK
            b0 = kr0 * KB_PER_CHUNK
            kn = (kr1 - kr0) * KB_PER_CHUNK
    if const_expr(SKIP1 and not REMAP):
        if by >= nt // 2:
            lane_ = tidx % 32
            anyg = Int32(0)
            for q in cutlass.range_constexpr(4):
                r = bx * 128 + q * 32 + lane_
                if r < Mrows:
                    if gm[r * 2 + 1] != Float32(0.0):
                        anyg = Int32(1)
            if cute.arch.vote_ballot_sync(anyg != Int32(0)) == Int32(0):
                skip = Int32(1)
    if const_expr(HAS2):
        if b >= n0:
            b1 = b - n0
            prob = Int32(1)
            bx = b1 % mt1
            by = (b1 // mt1) % (NRO // 128)
            bz = b1 // (mt1 * (NRO // 128))
            kn = nkb1
            apt = a_pt1
            bpt = b_pt1
            a0 = by * a_nofs1 + bz * nkb1
            b0 = bz * nkb1
    if skip != 0:
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    else:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_a.smem_layout.outer,
            byte_alignment=128,
            swizzle=tma_a.smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_b.smem_layout.outer,
            byte_alignment=128,
            swizzle=tma_b.smem_layout.inner,
        )
        sH = sB
        if const_expr(DHPA and HS):
            sH = smem.allocate_tensor(Float32, cute.make_layout(128 * TN), 16)
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=TC_THREADS)
        tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 4)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_barrier)
        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_b.atom)
            if const_expr(HAS2):
                cpasync.prefetch_descriptor(tma_a1.atom)
                cpasync.prefetch_descriptor(tma_b1.atom)
        a_bytes = cute.size_in_bytes(BFloat16, cute.select(tma_a.smem_layout, mode=[0, 1, 2]))
        slot_bytes = a_bytes + cute.size_in_bytes(
            BFloat16, cute.select(tma_b.smem_layout, mode=[0, 1, 2])
        )
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=ST,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=3 * (a_bytes if BPRE else slot_bytes),
        ).make_participants()
        bb_producer = ab_producer
        bb_consumer = ab_consumer
        if const_expr(BPRE):
            bb_producer, bb_consumer = pipeline.PipelineTmaUmma.create(
                num_stages=ST,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                tx_count=3 * (slot_bytes - a_bytes),
            ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * 4),
        ).make_participants()
        coord = (bx, by, None)
        coordb = coord
        if const_expr(REMAP):
            coordb = (bx, byb, None)
        thr_mma = tiled_mma.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(
                thr_mma.partition_A(
                    cute.local_tile(tma_a.tma_tensor, TILER, coord, proj=(1, None, 1))
                ),
                0,
                3,
            ),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(
                thr_mma.partition_B(
                    cute.local_tile(tma_b.tma_tensor, TILER, coordb, proj=(None, 1, 1))
                ),
                0,
                3,
            ),
        )
        tAsA1 = tAsA
        tAgA1 = tAgA
        tBsB1 = tBsB
        tBgB1 = tBgB
        if const_expr(HAS2):
            tAsA1, tAgA1 = cpasync.tma_partition(
                tma_a1.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(
                    thr_mma.partition_A(
                        cute.local_tile(tma_a1.tma_tensor, TILER, coord, proj=(1, None, 1))
                    ),
                    0,
                    3,
                ),
            )
            tBsB1, tBgB1 = cpasync.tma_partition(
                tma_b1.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(
                    thr_mma.partition_B(
                        cute.local_tile(tma_b1.tma_tensor, TILER, coord, proj=(None, 1, 1))
                    ),
                    0,
                    3,
                ),
            )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(TILER[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tmem.allocate(2 * TN)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        if const_expr(DHPA and HS):
            if warp_idx < 4:
                hv = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                for bt in cutlass.range_constexpr(QN // 8):
                    for i in cutlass.range_constexpr(8):
                        hrow = warp_idx * 32 + (bt * 8 + i) * RP + ers
                        grow = cutlass.min(bx * 128 + hrow, Mrows - 1)
                        _ld4(gm, grow * (H2 // 4) + by * QN + eq, cute.local_tile(hv, (4,), (i,)))
                    for i in cutlass.range_constexpr(8):
                        hrow = warp_idx * 32 + (bt * 8 + i) * RP + ers
                        for e in cutlass.range_constexpr(4):
                            hx = hv[i * 4 + e]
                            sg = _sig(hx)
                            hv[i * 4 + e] = sg * (Float32(1.0) + hx * (Float32(1.0) - sg))
                        _st4(cute.local_tile(hv, (4,), (i,)), sH, hrow * QN + eq)
        nbp = Int32(0)
        if const_expr(BPRE):
            if warp_idx == 5:
                nbp = cutlass.min(kn, ST)
                for kb in cutlass.range(nbp):
                    be = bb_producer.acquire_and_advance()
                    for p in cutlass.range_constexpr(3):
                        cute.copy(
                            tma_b.atom,
                            tBgB[(None, p * bpt + b0 + kb)],
                            tBsB[(None, be.index * 3 + p)],
                            tma_bar_ptr=be.barrier,
                        )
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        nchunk = (kn + TC_KB_PER_CHUNK - 1) // TC_KB_PER_CHUNK
        if const_expr(BPRE):
            if warp_idx == 5:
                for kb in cutlass.range(kn):
                    ae = ab_producer.acquire_and_advance()
                    for p in cutlass.range_constexpr(3):
                        cute.copy(
                            tma_a.atom,
                            tAgA[(None, p * apt + a0 + kb)],
                            tAsA[(None, ae.index * 3 + p)],
                            tma_bar_ptr=ae.barrier,
                        )
                    if kb >= nbp:
                        be = bb_producer.acquire_and_advance()
                        for p in cutlass.range_constexpr(3):
                            cute.copy(
                                tma_b.atom,
                                tBgB[(None, p * bpt + b0 + kb)],
                                tBsB[(None, be.index * 3 + p)],
                                tma_bar_ptr=be.barrier,
                            )
                ab_producer.tail()
                bb_producer.tail()
        elif warp_idx == 5:
            for kb in cutlass.range(kn):
                ab_empty = ab_producer.acquire_and_advance()
                for p in cutlass.range_constexpr(3):
                    if prob == 0:
                        cute.copy(
                            tma_a.atom,
                            tAgA[(None, p * apt + a0 + kb)],
                            tAsA[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
                        cute.copy(
                            tma_b.atom,
                            tBgB[(None, p * bpt + b0 + kb)],
                            tBsB[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
                    else:
                        cute.copy(
                            tma_a1.atom,
                            tAgA1[(None, p * apt + a0 + kb)],
                            tAsA1[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
                        cute.copy(
                            tma_b1.atom,
                            tBgB1[(None, p * bpt + b0 + kb)],
                            tBsB1[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
            ab_producer.tail()
        if warp_idx == 4:
            for c in cutlass.range(nchunk):
                acc_h = acc_producer.acquire_and_advance()
                acc = tCtAcc_base[(None, None, None, acc_h.index)]
                for kk in cutlass.range_constexpr(TC_KB_PER_CHUNK):
                    if c * TC_KB_PER_CHUNK + kk < kn:
                        ab_full = ab_consumer.wait_and_advance()
                        bi = ab_full.index
                        if const_expr(BPRE):
                            b_full = bb_consumer.wait_and_advance()
                            bi = b_full.index
                        for q in cutlass.range_constexpr(6):
                            tiled_mma.set(
                                tcgen05.Field.ACCUMULATE, cutlass.Boolean(kk != 0 or q != 0)
                            )
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, None, ab_full.index * 3 + PAIRS[q][0])],
                                tCrB[(None, None, None, bi * 3 + PAIRS[q][1])],
                                acc,
                            )
                        ab_full.release()
                        if const_expr(BPRE):
                            b_full.release()
                acc_h.commit()
            acc_producer.tail()
        if warp_idx < 4:
            subtile_cnt = TN // 32
            acc0 = tCtAcc_base[(None, None, None, 0)]
            epi_tiler = (
                (cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // subtile_cnt),
            )
            tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
            tmem_tiled_copy = tcgen05.make_tmem_copy(
                tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
            )
            tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)
            gC = cute.local_tile(mC, TILER, (bz * mt + bx, by, None), proj=(1, 1, None))
            tCgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gC), epi_tiler))
            rAcc = cute.make_rmem_tensor(tCgC[None, None, 0].shape, Float32)
            NE = cute.size(rAcc)
            main = cute.make_rmem_tensor(cute.make_layout(subtile_cnt * NE), Float32)
            for i in cutlass.range_constexpr(subtile_cnt * NE):
                main[i] = Float32(0.0)
            for c in cutlass.range(nchunk):
                acc_h = acc_consumer.wait_and_advance()
                tCtC = tmem_thr_copy.partition_S(
                    cute.zipped_divide(tCtAcc_base[(None, None, None, acc_h.index)], epi_tiler)
                )
                for i in cutlass.range_constexpr(subtile_cnt):
                    cute.copy(tmem_tiled_copy, tCtC[None, None, i], rAcc)
                    for j in cutlass.range_constexpr(NE):
                        main[i * NE + j] = main[i * NE + j] + rAcc[j]
                cute.arch.fence_view_async_tmem_load()
                acc_h.release()
            fS = cute.make_tensor(
                cute.recast_ptr(sA.iterator, None, dtype=Float32), cute.make_layout(4 * 32 * TN)
            )
            lane = tidx % 32
            wq = warp_idx * (32 * QN)
            r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for c in cutlass.range_constexpr(QN):
                for e in cutlass.range_constexpr(4):
                    r4[e] = main[4 * c + e]
                _st4(r4, fS, wq + lane * QN + ((lane & 7) ^ c))
            cute.arch.sync_warp()
            if const_expr(DHPA):
                h4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                hall = cute.make_rmem_tensor(cute.make_layout(128 if HG else 4), Float32)
                if const_expr(HG):
                    for p in cutlass.range_constexpr(QN):
                        growc = cutlass.min(bx * 128 + warp_idx * 32 + p * RP + ers, Mrows - 1)
                        _ld4(
                            gm, growc * (H2 // 4) + by * QN + eq, cute.local_tile(hall, (4,), (p,))
                        )
                    for i in cutlass.range_constexpr(128):
                        hx = hall[i]
                        sg = _sig(hx)
                        hall[i] = sg * (Float32(1.0) + hx * (Float32(1.0) - sg))
                if const_expr(EPB):
                    rvb = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                    hvb = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                    for b8 in cutlass.range_constexpr(QN // 8):
                        grow0 = bx * 128 + warp_idx * 32 + b8 * 8 * RP
                        if grow0 < Mrows:
                            for j in cutlass.range_constexpr(8):
                                rr = (b8 * 8 + j) * RP + ers
                                _ld4(
                                    fS,
                                    wq + rr * QN + (eq ^ (rr & 7)),
                                    cute.local_tile(rvb, (4,), (j,)),
                                )
                                if const_expr(HS):
                                    _ld4(
                                        sH,
                                        (warp_idx * 32 + rr) * QN + eq,
                                        cute.local_tile(hvb, (4,), (j,)),
                                    )
                                elif const_expr(HG):
                                    for e in cutlass.range_constexpr(4):
                                        hvb[4 * j + e] = hall[4 * (b8 * 8 + j) + e]
                            for j in cutlass.range_constexpr(8):
                                rr = (b8 * 8 + j) * RP + ers
                                if const_expr(HS or HG):
                                    for e in cutlass.range_constexpr(4):
                                        rvb[4 * j + e] = rvb[4 * j + e] * hvb[4 * j + e]
                                if const_expr(RP == 1):
                                    cute.arch.atomic_add(
                                        mC1.iterator
                                        + (
                                            (grow0 + j) * cute.size(mC1, mode=[1])
                                            + by * TN
                                            + 4 * eq
                                        ),
                                        cute.local_tile(rvb, (4,), (j,)).load(),
                                        scope="gpu",
                                    )
                                else:
                                    growj = bx * 128 + warp_idx * 32 + rr
                                    if growj < Mrows:
                                        cute.arch.atomic_add(
                                            mC1.iterator
                                            + (growj * cute.size(mC1, mode=[1]) + by * TN + 4 * eq),
                                            cute.local_tile(rvb, (4,), (j,)).load(),
                                            scope="gpu",
                                        )
                for p in cutlass.range_constexpr(0 if EPB else QN):
                    rr = p * RP + ers
                    rloc = warp_idx * 32 + rr
                    grow = bx * 128 + rloc
                    if grow < Mrows:
                        _ld4(fS, wq + rr * QN + (eq ^ (rr & 7)), r4)
                        if const_expr(HS):
                            _ld4(sH, rloc * QN + eq, h4)
                            for e in cutlass.range_constexpr(4):
                                r4[e] = r4[e] * h4[e]
                        elif const_expr(HG):
                            for e in cutlass.range_constexpr(4):
                                r4[e] = r4[e] * hall[4 * p + e]
                        cute.arch.atomic_add(
                            mC1.iterator + (grow * cute.size(mC1, mode=[1]) + by * TN + 4 * eq),
                            r4.load(),
                            scope="gpu",
                        )
            elif prob == 0:
                fC = cute.make_tensor(mC.iterator, cute.make_layout(cute.size(mC)))
                q0 = (
                    ((bz * mt + bx) * 128 + warp_idx * 32) * cute.size(mC, mode=[1]) + by * 128
                ) // 4
                for rr in cutlass.range_constexpr(32):
                    _ld4(fS, wq + rr * 32 + (lane ^ (rr & 7)), r4)
                    _st4(r4, fC, q0 + rr * (cute.size(mC, mode=[1]) // 4) + lane)
            if const_expr(HAS2):
                if prob != 0:
                    fC1 = cute.make_tensor(mC1.iterator, cute.make_layout(cute.size(mC1)))
                    q1 = (((bz * mt1 + bx) * 128 + warp_idx * 32) * NRO + by * 128) // 4
                    for rr in cutlass.range_constexpr(32):
                        _ld4(fS, wq + rr * 32 + (lane ^ (rr & 7)), r4)
                        _st4(r4, fC1, q1 + rr * (NRO // 4) + lane)
            tmem_dealloc_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


TCM_ACC = 4
TCM_ST = 4


@cute.jit
def _tcm_unit(
    u: Int32,
    mt: Int32,
    nt: Int32,
    S: Int32,
    nck: Int32,
    gm: cute.Tensor,
    Mrows: Int32,
    lane_: Int32,
    SKIP1: cutlass.Constexpr[bool],
    REMAP: cutlass.Constexpr[bool],
):
    by = u % nt
    bx = (u // nt) % mt
    bz = u // (mt * nt)
    byb = by
    kc0 = (bz * nck) // S
    nchunk = ((bz + 1) * nck) // S - kc0
    skip = Int32(0)
    if const_expr(SKIP1):
        anyg = Int32(0)
        for q in cutlass.range_constexpr(4):
            r = bx * 128 + q * 32 + lane_
            if r < Mrows:
                if gm[r * 2 + 1] != Float32(0.0):
                    anyg = Int32(1)
        if cute.arch.vote_ballot_sync(anyg != Int32(0)) == Int32(0):
            if const_expr(REMAP):
                hh = by // (nt // 2)
                byb = by - hh * (nt // 2)
                zz = 2 * bz + hh
                kc0 = (zz * nck) // (2 * S)
                nchunk = ((zz + 1) * nck) // (2 * S) - kc0
            else:
                if by >= nt // 2:
                    skip = Int32(1)
    return bx, by, byb, bz, kc0, nchunk, skip


@cute.kernel
def _k_tcm(
    tiled_mma: cute.TiledMma,
    tma_a: cpasync.TmaInfo,
    tma_b: cpasync.TmaInfo,
    mC: cute.Tensor,
    mt: Int32,
    nt: Int32,
    S: Int32,
    kt: Int32,
    nunits: Int32,
    gm: cute.Tensor,
    Mrows: Int32,
    SKIP1: cutlass.Constexpr[bool],
    ST: cutlass.Constexpr[int],
    REMAP: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    b, _, _ = cute.arch.block_idx()
    ncta, _, _ = cute.arch.grid_dim()
    nck = kt // KB_PER_CHUNK
    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(
        element_type=BFloat16,
        layout=tma_a.smem_layout.outer,
        byte_alignment=128,
        swizzle=tma_a.smem_layout.inner,
    )
    sB = smem.allocate_tensor(
        element_type=BFloat16,
        layout=tma_b.smem_layout.outer,
        byte_alignment=128,
        swizzle=tma_b.smem_layout.inner,
    )
    fS = smem.allocate_tensor(Float32, cute.make_layout(4 * 32 * 16 * 4), 16)
    tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=TC_THREADS)
    tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 4)
    tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_barrier)
    if warp_idx == 5:
        cpasync.prefetch_descriptor(tma_a.atom)
        cpasync.prefetch_descriptor(tma_b.atom)
    a_bytes = cute.size_in_bytes(BFloat16, cute.select(tma_a.smem_layout, mode=[0, 1, 2]))
    slot_bytes = a_bytes + cute.size_in_bytes(
        BFloat16, cute.select(tma_b.smem_layout, mode=[0, 1, 2])
    )
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=ST,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=3 * slot_bytes,
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=TCM_ACC,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * 4),
    ).make_participants()
    thr_mma = tiled_mma.get_slice(0)
    tCrA = tiled_mma.make_fragment_A(sA)
    tCrB = tiled_mma.make_fragment_B(sB)
    acc_shape = tiled_mma.partition_shape_C(TC_TILER[:2])
    tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, TCM_ACC))
    tmem.allocate(TCM_ACC * TC_TILER[1])
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(Float32)
    tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
    lane_ = tidx % 32
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if warp_idx == 5:
        for u in cutlass.range(b, nunits, ncta):
            bx, by, byb, bz, kc0, nchunk, skip = _tcm_unit(
                u, mt, nt, S, nck, gm, Mrows, lane_, SKIP1, REMAP
            )
            kn = nchunk * KB_PER_CHUNK
            a0 = kc0 * KB_PER_CHUNK
            if skip == 0:
                coord = (bx, by, None)
                coordb = (bx, byb, None)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_a.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(
                        thr_mma.partition_A(
                            cute.local_tile(tma_a.tma_tensor, TC_TILER, coord, proj=(1, None, 1))
                        ),
                        0,
                        3,
                    ),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_b.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(
                        thr_mma.partition_B(
                            cute.local_tile(tma_b.tma_tensor, TC_TILER, coordb, proj=(None, 1, 1))
                        ),
                        0,
                        3,
                    ),
                )
                for kb in cutlass.range(kn):
                    ab_empty = ab_producer.acquire_and_advance()
                    for p in cutlass.range_constexpr(3):
                        cute.copy(
                            tma_a.atom,
                            tAgA[(None, p * kt + a0 + kb)],
                            tAsA[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
                        cute.copy(
                            tma_b.atom,
                            tBgB[(None, p * kt + a0 + kb)],
                            tBsB[(None, ab_empty.index * 3 + p)],
                            tma_bar_ptr=ab_empty.barrier,
                        )
        ab_producer.tail()
    if warp_idx == 4:
        for u in cutlass.range(b, nunits, ncta):
            bx, by, byb, bz, kc0, nchunk, skip = _tcm_unit(
                u, mt, nt, S, nck, gm, Mrows, lane_, SKIP1, REMAP
            )
            if skip == 0:
                for c in cutlass.range(nchunk):
                    acc_h = acc_producer.acquire_and_advance()
                    acc = tCtAcc_base[(None, None, None, acc_h.index)]
                    for kk in cutlass.range_constexpr(KB_PER_CHUNK):
                        ab_full = ab_consumer.wait_and_advance()
                        for q in cutlass.range_constexpr(6):
                            tiled_mma.set(
                                tcgen05.Field.ACCUMULATE, cutlass.Boolean(kk != 0 or q != 0)
                            )
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, None, ab_full.index * 3 + PAIRS[q][0])],
                                tCrB[(None, None, None, ab_full.index * 3 + PAIRS[q][1])],
                                acc,
                            )
                        ab_full.release()
                    acc_h.commit()
        acc_producer.tail()
    if warp_idx < 4:
        subtile_cnt = 4
        acc0 = tCtAcc_base[(None, None, None, 0)]
        epi_tiler = ((cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // subtile_cnt),)
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tmem_tiled_copy = tcgen05.make_tmem_copy(
            tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
        )
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)
        gC = cute.local_tile(mC, TC_TILER, (0, 0, None), proj=(1, 1, None))
        tCgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gC), epi_tiler))
        rAcc = cute.make_rmem_tensor(tCgC[None, None, 0].shape, Float32)
        NE = cute.size(rAcc)
        main = cute.make_rmem_tensor(cute.make_layout(subtile_cnt * NE), Float32)
        fC = cute.make_tensor(mC.iterator, cute.make_layout(cute.size(mC)))
        NC4 = cute.size(mC, mode=[1]) // 4
        wq = warp_idx * (32 * 16)
        r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for u in cutlass.range(b, nunits, ncta):
            bx, by, byb, bz, kc0, nchunk, skip = _tcm_unit(
                u, mt, nt, S, nck, gm, Mrows, lane_, SKIP1, REMAP
            )
            if skip == 0:
                for i in cutlass.range_constexpr(subtile_cnt * NE):
                    main[i] = Float32(0.0)
                for c in cutlass.range(nchunk):
                    acc_h = acc_consumer.wait_and_advance()
                    tCtC = tmem_thr_copy.partition_S(
                        cute.zipped_divide(tCtAcc_base[(None, None, None, acc_h.index)], epi_tiler)
                    )
                    for i in cutlass.range_constexpr(subtile_cnt):
                        cute.copy(tmem_tiled_copy, tCtC[None, None, i], rAcc)
                        for j in cutlass.range_constexpr(NE):
                            main[i * NE + j] = main[i * NE + j] + rAcc[j]
                    cute.arch.fence_view_async_tmem_load()
                    acc_h.release()
                q0 = ((bz * mt + bx) * 128 + warp_idx * 32) * NC4 + by * 32
                for h in cutlass.range_constexpr(2):
                    for c in cutlass.range_constexpr(16):
                        for e in cutlass.range_constexpr(4):
                            r4[e] = main[4 * (16 * h + c) + e]
                        _st4(r4, fS, wq + lane_ * 16 + ((lane_ & 7) ^ c))
                    cute.arch.sync_warp()
                    for rr in cutlass.range_constexpr(16):
                        rw = 2 * rr + lane_ // 16
                        cc = lane_ % 16
                        _ld4(fS, wq + rw * 16 + ((rw & 7) ^ cc), r4)
                        _st4(r4, fC, q0 + rw * NC4 + 16 * h + cc)
                    cute.arch.sync_warp()
        tmem_dealloc_barrier.arrive_and_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)


TW_SA = 3
TW_SS = 4
TW_SB = 3
TW_THREADS = 320


@cute.kernel
def _k_tcw(
    tiled_mma: cute.TiledMma,
    tma_a: cpasync.TmaInfo,
    tma_b: cpasync.TmaInfo,
    mC: cute.Tensor,
    tma_a1: cpasync.TmaInfo,
    tma_b1: cpasync.TmaInfo,
    mC1: cute.Tensor,
    a_lay: cute.ComposedLayout,
    bp_layout: cute.ComposedLayout,
    s_lay_b: cute.ComposedLayout,
    s_lay_a: cute.ComposedLayout,
    n0: Int32,
    mt: Int32,
    nt: Int32,
    nkb: Int32,
    a_pt: Int32,
    b_pt: Int32,
    mt1: Int32,
    nkb1: Int32,
    a_pt1: Int32,
    b_pt1: Int32,
    a_nofs1: Int32,
    mrows: Int32,
    gm: cute.Tensor,
    SPLIT0: cutlass.Constexpr[bool],
    HAS2: cutlass.Constexpr[bool],
    FOLDX: cutlass.Constexpr[bool],
    PRE1: cutlass.Constexpr[bool] = True,
    ACC1: cutlass.Constexpr[bool] = False,
    SKIP1: cutlass.Constexpr[bool] = False,
    ST2: cutlass.Constexpr[bool] = False,
    ONECH: cutlass.Constexpr[bool] = False,
    EPB: cutlass.Constexpr[bool] = False,
    REMAP: cutlass.Constexpr[bool] = False,
    TN: cutlass.Constexpr[int] = 128,
):
    TILER = (128, TN, 32)
    QN = TN // 4
    RP = 32 // QN
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    eq = (tidx % 32) % QN
    ers = (tidx % 32) // QN
    sa_stages = 2 if ST2 else TW_SA
    ss_stages = 2 if ST2 else TW_SS
    sb_stages = 2 if ST2 else TW_SB
    b, _, _ = cute.arch.block_idx()
    prob = Int32(0)
    by = b % nt
    bx = (b // nt) % mt
    bz = b // (mt * nt)
    kn = nkb
    k0 = bz * nkb
    apt = a_pt
    a0 = bz * nkb
    conv = Int32(1 if SPLIT0 else 0)
    if const_expr(HAS2):
        if b >= n0:
            b1 = b - n0
            prob = Int32(1)
            bx = b1 % mt1
            by = (b1 // mt1) % (NRO // TN)
            bz = b1 // (mt1 * (NRO // TN))
            kn = nkb1
            apt = a_pt1
            a0 = by * a_nofs1 + bz * nkb1
            k0 = bz * nkb1
            conv = Int32(1 if FOLDX else 0)
    skip = Int32(0)
    if const_expr(SKIP1):
        if const_expr(REMAP):
            glane = tidx % 32
            anyg = Int32(0)
            for q in cutlass.range_constexpr(4):
                grow1 = bx * 128 + q * 32 + glane
                if grow1 < mrows:
                    if gm[grow1 * 2 + 1] != Float32(0.0):
                        anyg = Int32(1)
            if cute.arch.vote_ballot_sync(anyg != Int32(0)) == Int32(0):
                skip = Int32(1)
        else:
            if by >= (NRO // TN) // 2:
                glane = tidx % 32
                anyg = Int32(0)
                for q in cutlass.range_constexpr(4):
                    grow1 = bx * 128 + q * 32 + glane
                    if grow1 < mrows:
                        if gm[grow1 * 2 + 1] != Float32(0.0):
                            anyg = Int32(1)
                if cute.arch.vote_ballot_sync(anyg != Int32(0)) == Int32(0):
                    skip = Int32(1)
    if const_expr(REMAP):
        if skip != 0:
            half = by // ((NRO // TN) // 2)
            by = by % ((NRO // TN) // 2)
            koff = half * (kn // 2)
            a0 = a0 + koff
            k0 = k0 + koff
            kn = kn // 2
            skip = Int32(0)
    if skip != 0:
        cute.arch.griddepcontrol_launch_dependents()
    else:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(
            element_type=BFloat16, layout=a_lay.outer, byte_alignment=1024, swizzle=a_lay.inner
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=bp_layout.outer,
            byte_alignment=1024,
            swizzle=bp_layout.inner,
        )
        raw = smem.allocate(max(cute.cosize(s_lay_b.outer), cute.cosize(s_lay_a.outer)) * 4, 1024)
        sSB = cute.make_tensor(cute.recast_ptr(raw, s_lay_b.inner, dtype=Float32), s_lay_b.outer)
        sSA = cute.make_tensor(cute.recast_ptr(raw, s_lay_a.inner, dtype=Float32), s_lay_a.outer)
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=TW_THREADS)
        tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 4)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_barrier)
        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_b.atom)
            if const_expr(HAS2):
                cpasync.prefetch_descriptor(tma_a1.atom)
                cpasync.prefetch_descriptor(tma_b1.atom)
        slot_bytes = cute.size_in_bytes(BFloat16, cute.select(a_lay, mode=[0, 1, 2]))
        if const_expr(FOLDX and not SPLIT0):
            s_bytes = cute.size_in_bytes(Float32, cute.select(s_lay_a, mode=[0, 1, 2]))
        else:
            s_bytes = cute.size_in_bytes(Float32, cute.select(s_lay_b, mode=[0, 1, 2]))
        b_slot_bytes = cute.size_in_bytes(BFloat16, cute.select(bp_layout, mode=[0, 1, 2]))
        x_producer, x_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=sa_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            tx_count=3 * slot_bytes,
        ).make_participants()
        s_producer, s_consumer = pipeline.PipelineTmaAsync.create(
            num_stages=ss_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            tx_count=s_bytes,
        ).make_participants()
        y_producer, y_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=sb_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * 4),
        ).make_participants()
        coord = (bx, by, None)
        thr_mma = tiled_mma.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(
                thr_mma.partition_A(
                    cute.local_tile(tma_a.tma_tensor, TILER, coord, proj=(1, None, 1))
                ),
                0,
                3,
            ),
        )
        sBd = sB
        if const_expr(SPLIT0):
            sBd = sSB
        tBsB, tBgB = cpasync.tma_partition(
            tma_b.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sBd, 0, 3),
            cute.group_modes(
                thr_mma.partition_B(
                    cute.local_tile(tma_b.tma_tensor, TILER, coord, proj=(None, 1, 1))
                ),
                0,
                3,
            ),
        )
        tAsA1 = tAsA
        tAgA1 = tAgA
        tBsB1 = tBsB
        tBgB1 = tBgB
        if const_expr(HAS2):
            sAd = sA
            if const_expr(FOLDX):
                sAd = sSA
            tAsA1, tAgA1 = cpasync.tma_partition(
                tma_a1.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sAd, 0, 3),
                cute.group_modes(
                    thr_mma.partition_A(
                        cute.local_tile(tma_a1.tma_tensor, TILER, coord, proj=(1, None, 1))
                    ),
                    0,
                    3,
                ),
            )
            tBsB1, tBgB1 = cpasync.tma_partition(
                tma_b1.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(
                    thr_mma.partition_B(
                        cute.local_tile(tma_b1.tma_tensor, TILER, coord, proj=(None, 1, 1))
                    ),
                    0,
                    3,
                ),
            )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(TILER[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tmem.allocate(2 * TN)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        nchunk = (kn + TC_KB_PER_CHUNK - 1) // TC_KB_PER_CHUNK
        nconv = kn * conv
        if warp_idx == 5:
            npre = cutlass.min(nconv, ss_stages)
            if const_expr(not PRE1):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            for kb in cutlass.range(npre):
                se = s_producer.acquire_and_advance()
                if prob == 0:
                    if const_expr(SPLIT0):
                        cute.copy(
                            tma_b.atom,
                            tBgB[(None, k0 + kb)],
                            tBsB[(None, se.index)],
                            tma_bar_ptr=se.barrier,
                        )
                else:
                    if const_expr(HAS2 and FOLDX):
                        cute.copy(
                            tma_a1.atom,
                            tAgA1[(None, a0 + kb)],
                            tAsA1[(None, se.index)],
                            tma_bar_ptr=se.barrier,
                        )
            if const_expr(PRE1):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            txx = 3 * slot_bytes + 3 * b_slot_bytes
            if conv != 0:
                txx = 3 * slot_bytes
                if prob != 0:
                    txx = 3 * b_slot_bytes
            for kb in cutlass.range(kn):
                xe = x_producer.acquire_and_advance(expected_tx=txx)
                if prob == 0:
                    for p in cutlass.range_constexpr(3):
                        cute.copy(
                            tma_a.atom,
                            tAgA[(None, p * a_pt + a0 + kb)],
                            tAsA[(None, xe.index * 3 + p)],
                            tma_bar_ptr=xe.barrier,
                        )
                    if const_expr(not SPLIT0):
                        for p in cutlass.range_constexpr(3):
                            cute.copy(
                                tma_b.atom,
                                tBgB[(None, p * b_pt + k0 + kb)],
                                tBsB[(None, xe.index * 3 + p)],
                                tma_bar_ptr=xe.barrier,
                            )
                else:
                    if const_expr(HAS2):
                        for p in cutlass.range_constexpr(3):
                            cute.copy(
                                tma_b1.atom,
                                tBgB1[(None, p * b_pt1 + k0 + kb)],
                                tBsB1[(None, xe.index * 3 + p)],
                                tma_bar_ptr=xe.barrier,
                            )
                        if const_expr(not FOLDX):
                            for p in cutlass.range_constexpr(3):
                                cute.copy(
                                    tma_a1.atom,
                                    tAgA1[(None, p * apt + a0 + kb)],
                                    tAsA1[(None, xe.index * 3 + p)],
                                    tma_bar_ptr=xe.barrier,
                                )
                if kb + npre < nconv:
                    se = s_producer.acquire_and_advance()
                    if prob == 0:
                        if const_expr(SPLIT0):
                            cute.copy(
                                tma_b.atom,
                                tBgB[(None, k0 + kb + npre)],
                                tBsB[(None, se.index)],
                                tma_bar_ptr=se.barrier,
                            )
                    else:
                        if const_expr(HAS2 and FOLDX):
                            cute.copy(
                                tma_a1.atom,
                                tAgA1[(None, a0 + kb + npre)],
                                tAsA1[(None, se.index)],
                                tma_bar_ptr=se.barrier,
                            )
            x_producer.tail()
            s_producer.tail()
        if warp_idx >= 6:
            st = tidx - 192
            atom16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128
            )
            tl = cute.make_layout((128, 8), stride=(8, 1))
            thrB = cute.make_cotiled_copy(atom16, tl, sB[(None, None, None, 0)].layout).get_slice(
                st
            )
            thrA = cute.make_cotiled_copy(atom16, tl, sA[(None, None, None, 0)].layout).get_slice(
                st
            )
            tXsB = thrB.partition_S(sSB)
            tXdB = thrB.partition_D(sB)
            tXsA = thrA.partition_S(sSA)
            tXdA = thrA.partition_D(sA)
            rS = cute.make_rmem_tensor(tXsB[(None, None, None, None, 0)].shape, Float32)
            rP = cute.make_rmem_tensor(tXsB[(None, None, None, None, 0)].shape, BFloat16)
            rSa = cute.make_rmem_tensor(tXsA[(None, None, None, None, 0)].shape, Float32)
            rPa = cute.make_rmem_tensor(tXsA[(None, None, None, None, 0)].shape, BFloat16)
            rSf = cute.make_tensor(rS.iterator, cute.make_layout(cute.size(rS)))
            rPf = cute.make_tensor(rP.iterator, cute.make_layout(cute.size(rP)))
            rSaf = cute.make_tensor(rSa.iterator, cute.make_layout(cute.size(rSa)))
            rPaf = cute.make_tensor(rPa.iterator, cute.make_layout(cute.size(rPa)))
            for kb in cutlass.range(nconv):
                sf = s_consumer.wait_and_advance()
                ye = y_producer.acquire_and_advance()
                if prob == 0:
                    if const_expr(SPLIT0):
                        cute.autovec_copy(tXsB[(None, None, None, None, sf.index)], rS)
                        x = rSf.load()
                        hb = x.bitcast(Int32) & Int32(-65536)
                        h = hb.bitcast(Float32)
                        r = x - h
                        mb = r.bitcast(Int32) & Int32(-65536)
                        m = mb.bitcast(Float32)
                        lo = r - m
                        rPf.store(h.to(BFloat16))
                        cute.autovec_copy(rP, tXdB[(None, None, None, None, ye.index * 3)])
                        rPf.store(m.to(BFloat16))
                        cute.autovec_copy(rP, tXdB[(None, None, None, None, ye.index * 3 + 1)])
                        rPf.store(lo.to(BFloat16))
                        cute.autovec_copy(rP, tXdB[(None, None, None, None, ye.index * 3 + 2)])
                else:
                    if const_expr(HAS2 and FOLDX):
                        cute.autovec_copy(tXsA[(None, None, None, None, sf.index)], rSa)
                        x = rSaf.load()
                        hb = x.bitcast(Int32) & Int32(-65536)
                        h = hb.bitcast(Float32)
                        r = x - h
                        mb = r.bitcast(Int32) & Int32(-65536)
                        m = mb.bitcast(Float32)
                        lo = r - m
                        rPaf.store(h.to(BFloat16))
                        cute.autovec_copy(rPa, tXdA[(None, None, None, None, ye.index * 3)])
                        rPaf.store(m.to(BFloat16))
                        cute.autovec_copy(rPa, tXdA[(None, None, None, None, ye.index * 3 + 1)])
                        rPaf.store(lo.to(BFloat16))
                        cute.autovec_copy(rPa, tXdA[(None, None, None, None, ye.index * 3 + 2)])
                cute.arch.fence_proxy("async.shared", space="cta")
                ye.commit()
                cute.arch.sync_warp()
                sf.release()
            y_producer.tail()
        if warp_idx == 4:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            for c in cutlass.range(nchunk):
                acc_h = acc_producer.acquire_and_advance()
                acc = tCtAcc_base[(None, None, None, acc_h.index)]
                for kk in cutlass.range_constexpr(TC_KB_PER_CHUNK):
                    if c * TC_KB_PER_CHUNK + kk < kn:
                        x_full = x_consumer.wait_and_advance()
                        ai = x_full.index
                        bi = x_full.index
                        if conv != 0:
                            y_full = y_consumer.wait_and_advance()
                            if prob == 0:
                                bi = y_full.index
                            else:
                                ai = y_full.index
                            for q in cutlass.range_constexpr(6):
                                tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE, cutlass.Boolean(kk != 0 or q != 0)
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA[(None, None, None, ai * 3 + PAIRS[q][0])],
                                    tCrB[(None, None, None, bi * 3 + PAIRS[q][1])],
                                    acc,
                                )
                            y_full.release()
                        else:
                            for q in cutlass.range_constexpr(6):
                                tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE, cutlass.Boolean(kk != 0 or q != 0)
                                )
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA[(None, None, None, ai * 3 + PAIRS[q][0])],
                                    tCrB[(None, None, None, bi * 3 + PAIRS[q][1])],
                                    acc,
                                )
                        x_full.release()
                acc_h.commit()
            acc_producer.tail()
        if warp_idx < 4:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            subtile_cnt = TN // 32
            acc0 = tCtAcc_base[(None, None, None, 0)]
            epi_tiler = (
                (cute.size(acc0, mode=[0, 0]), cute.size(acc0, mode=[0, 1]) // subtile_cnt),
            )
            tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
            tmem_tiled_copy = tcgen05.make_tmem_copy(
                tmem_atom, cute.zipped_divide(acc0, epi_tiler)[None, 0]
            )
            tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)
            gC = cute.local_tile(mC, TILER, (bz * mt + bx, by, None), proj=(1, 1, None))
            tCgC = tmem_thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gC), epi_tiler))
            rAcc = cute.make_rmem_tensor(tCgC[None, None, 0].shape, Float32)
            NE = cute.size(rAcc)
            fS = cute.make_tensor(
                cute.recast_ptr(sA.iterator, None, dtype=Float32), cute.make_layout(4 * 32 * TN)
            )
            lane = tidx % 32
            wq = warp_idx * (32 * QN)
            r4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            if const_expr(ONECH):
                acc_h = acc_consumer.wait_and_advance()
                tCtC = tmem_thr_copy.partition_S(
                    cute.zipped_divide(tCtAcc_base[(None, None, None, acc_h.index)], epi_tiler)
                )
                for i in cutlass.range_constexpr(subtile_cnt):
                    cute.copy(tmem_tiled_copy, tCtC[None, None, i], rAcc)
                    for c8 in cutlass.range_constexpr(NE // 4):
                        for e in cutlass.range_constexpr(4):
                            r4[e] = rAcc[4 * c8 + e]
                        _st4(r4, fS, wq + lane * QN + ((lane & 7) ^ (i * (NE // 4) + c8)))
                cute.arch.fence_view_async_tmem_load()
                acc_h.release()
            else:
                main = cute.make_rmem_tensor(cute.make_layout(subtile_cnt * NE), Float32)
                for i in cutlass.range_constexpr(subtile_cnt * NE):
                    main[i] = Float32(0.0)
                for c in cutlass.range(nchunk):
                    acc_h = acc_consumer.wait_and_advance()
                    tCtC = tmem_thr_copy.partition_S(
                        cute.zipped_divide(tCtAcc_base[(None, None, None, acc_h.index)], epi_tiler)
                    )
                    for i in cutlass.range_constexpr(subtile_cnt):
                        cute.copy(tmem_tiled_copy, tCtC[None, None, i], rAcc)
                        for j in cutlass.range_constexpr(NE):
                            main[i * NE + j] = main[i * NE + j] + rAcc[j]
                    cute.arch.fence_view_async_tmem_load()
                    acc_h.release()
                for c in cutlass.range_constexpr(QN):
                    for e in cutlass.range_constexpr(4):
                        r4[e] = main[4 * c + e]
                    _st4(r4, fS, wq + lane * QN + ((lane & 7) ^ c))
            cute.arch.sync_warp()
            if prob == 0:
                fC = cute.make_tensor(mC.iterator, cute.make_layout(cute.size(mC)))
                q0 = (
                    ((bz * mt + bx) * 128 + warp_idx * 32) * cute.size(mC, mode=[1]) + by * 128
                ) // 4
                for rr in cutlass.range_constexpr(32):
                    _ld4(fS, wq + rr * 32 + (lane ^ (rr & 7)), r4)
                    _st4(r4, fC, q0 + rr * (cute.size(mC, mode=[1]) // 4) + lane)
            if const_expr(HAS2):
                if prob != 0:
                    if const_expr(ACC1):
                        if const_expr(EPB):
                            rvb = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                            for b8 in cutlass.range_constexpr(QN // 8):
                                grow0 = bx * 128 + warp_idx * 32 + b8 * 8 * RP
                                if grow0 < mrows:
                                    for j in cutlass.range_constexpr(8):
                                        rr = (b8 * 8 + j) * RP + ers
                                        _ld4(
                                            fS,
                                            wq + rr * QN + (eq ^ (rr & 7)),
                                            cute.local_tile(rvb, (4,), (j,)),
                                        )
                                    for j in cutlass.range_constexpr(8):
                                        rr = (b8 * 8 + j) * RP + ers
                                        if const_expr(RP == 1):
                                            cute.arch.atomic_add(
                                                mC1.iterator
                                                + ((grow0 + j) * NRO + by * TN + 4 * eq),
                                                cute.local_tile(rvb, (4,), (j,)).load(),
                                                scope="gpu",
                                            )
                                        else:
                                            growj = bx * 128 + warp_idx * 32 + rr
                                            if growj < mrows:
                                                cute.arch.atomic_add(
                                                    mC1.iterator + (growj * NRO + by * TN + 4 * eq),
                                                    cute.local_tile(rvb, (4,), (j,)).load(),
                                                    scope="gpu",
                                                )
                        r4n = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                        for p in cutlass.range_constexpr(0, 0 if EPB else QN, 2):
                            rr = p * RP + ers
                            rr2 = (p + 1) * RP + ers
                            grow = bx * 128 + warp_idx * 32 + rr
                            if grow < mrows:
                                _ld4(fS, wq + rr * QN + (eq ^ (rr & 7)), r4)
                                _ld4(fS, wq + rr2 * QN + (eq ^ (rr2 & 7)), r4n)
                                cute.arch.atomic_add(
                                    mC1.iterator + (grow * NRO + by * TN + 4 * eq),
                                    r4.load(),
                                    scope="gpu",
                                )
                                cute.arch.atomic_add(
                                    mC1.iterator + ((grow + RP) * NRO + by * TN + 4 * eq),
                                    r4n.load(),
                                    scope="gpu",
                                )
                    else:
                        fC1 = cute.make_tensor(mC1.iterator, cute.make_layout(cute.size(mC1)))
                        q1 = (((bz * mt1 + bx) * 128 + warp_idx * 32) * NRO + by * 128) // 4
                        for rr in cutlass.range_constexpr(32):
                            _ld4(fS, wq + rr * 32 + (lane ^ (rr & 7)), r4)
                            _st4(r4, fC1, q1 + rr * (NRO // 4) + lane)
            tmem_dealloc_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@cute.jit
def _envelope(d: Float32, ec: Float32, ea: Float32, eb: Float32):
    idist = cute.rcp(d, approx=True, ftz=True)
    x = d * cute.rcp(ec, approx=True, ftz=True)
    lx = cute.math.log2(cute.arch.fmax(x, Float32(1e-30)), fastmath=True)
    xa = cute.math.exp2(ea * lx, fastmath=True)
    om = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
    lom = cute.math.log2(cute.arch.fmax(om, Float32(1e-30)), fastmath=True)
    omb1 = cute.math.exp2((eb - Float32(1.0)) * lom, fastmath=True)
    return omb1 * om, -(ea * eb) * xa * omb1 * idist


@cute.jit
def _count(arr: cute.Tensor, off: Int32, d: Float32, STRICT: cutlass.Constexpr[bool]) -> Int32:
    pos = Int32(0)
    for step in cutlass.range_constexpr(6, -1, -1):
        st = 1 << step
        a = arr[off + pos + (st - 1)]
        if const_expr(STRICT):
            if a < d:
                pos = pos + st
        else:
            if a <= d:
                pos = pos + st
    a = arr[off + pos]
    if const_expr(STRICT):
        if a < d:
            pos = pos + 1
    else:
        if a <= d:
            pos = pos + 1
    return pos


UNI_OFF = 8 * G * NB + G
EQ_OFF = UNI_OFF + 4 * G


@cute.jit
def _window_u(
    slo: cute.Tensor,
    shi: cute.Tensor,
    toff: Int32,
    mono: Int32,
    d: Float32,
    up: cute.Tensor,
    gi: Int32,
):
    """_window, closed form on a uniform grid: [floor(x_lo) - 1, floor(x_hi) + 2) with x = (d -/+ 8 max w - c_0) / h holds every m with |d - c_m| < 8 w_m when the centres sit within h / 4 of c_0 + m h (a superset; the |z| < 8 test stays)."""
    m0 = Int32(0)
    m1 = Int32(NB)
    if up[4 * gi + 3] != Float32(0.0):
        c0 = up[4 * gi]
        ih = up[4 * gi + 1]
        w8 = up[4 * gi + 2]
        xl = cute.arch.fmin(cute.arch.fmax((d - w8 - c0) * ih, Float32(-4.0)), Float32(NB + 4))
        xh = cute.arch.fmin(cute.arch.fmax((d + w8 - c0) * ih, Float32(-4.0)), Float32(NB + 4))
        m0 = cutlass.max(xl.to(Int32) - 1, Int32(0))
        m1 = cutlass.min(xh.to(Int32) + 2, Int32(NB))
    else:
        m0, m1 = _window(slo, shi, toff, mono, d)
    return m0, m1


@cute.jit
def _window(slo: cute.Tensor, shi: cute.Tensor, toff: Int32, mono: Int32, d: Float32):
    m0 = Int32(0)
    m1 = Int32(NB)
    if mono != 0:
        m0 = cutlass.max(_count(shi, toff, d, False) - 1, Int32(0))
        m1 = cutlass.min(_count(slo, toff, d, True) + 1, Int32(NB))
    return m0, m1


@cute.jit
def _pair_term(
    d: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    tc: cute.Tensor,
    tiw: cute.Tensor,
    toff: Int32,
    rowtab: cute.Tensor,
    roff: Int32,
    ec: Float32,
    ea: Float32,
    eb: Float32,
    m0: Int32,
    m1: Int32,
):
    env, denv = _envelope(d, ec, ea, eb)
    so = Float32(0.0)
    sx = Float32(0.0)
    sy = Float32(0.0)
    sz = Float32(0.0)
    uo = Float32(0.0)
    ux = Float32(0.0)
    uy = Float32(0.0)
    uz = Float32(0.0)
    rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for m in cutlass.range(m0, m1, unroll=2):
        iw = tiw[toff + m]
        z = (d - tc[toff + m]) * iw
        if cute.arch.fmax(z, -z) < Float32(8.0):
            g = cute.math.exp2(z * z * Float32(-0.5 * LOG2E), fastmath=True)
            u = g * (z * iw)
            _ld4(rowtab, (roff + m * 4) // 4, rec)
            so = so + rec[0] * g
            sx = sx + rec[1] * g
            sy = sy + rec[2] * g
            sz = sz + rec[3] * g
            uo = uo + rec[0] * u
            ux = ux + rec[1] * u
            uy = uy + rec[2] * u
            uz = uz + rec[3] * u
    s0 = so + rx * sx + ry * sy + rz * sz
    s1 = uo + rx * ux + ry * uy + rz * uz
    fac = (denv * s0 - env * s1) * cute.rcp(d, approx=True, ftz=True)
    return fac * rx + env * sx, fac * ry + env * sy, fac * rz + env * sz


@cute.jit
def _pair_term_pre(
    d: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    tc: cute.Tensor,
    tiw: cute.Tensor,
    toff: Int32,
    rowtab: cute.Tensor,
    roff: Int32,
    env: Float32,
    denv: Float32,
    m0: Int32,
    m1: Int32,
):
    so = Float32(0.0)
    sx = Float32(0.0)
    sy = Float32(0.0)
    sz = Float32(0.0)
    uo = Float32(0.0)
    ux = Float32(0.0)
    uy = Float32(0.0)
    uz = Float32(0.0)
    rec = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for m in cutlass.range(m0, m1, unroll=2):
        iw = tiw[toff + m]
        z = (d - tc[toff + m]) * iw
        if cute.arch.fmax(z, -z) < Float32(8.0):
            g = cute.math.exp2(z * z * Float32(-0.5 * LOG2E), fastmath=True)
            u = g * (z * iw)
            _ld4(rowtab, (roff + m * 4) // 4, rec)
            so = so + rec[0] * g
            sx = sx + rec[1] * g
            sy = sy + rec[2] * g
            sz = sz + rec[3] * g
            uo = uo + rec[0] * u
            ux = ux + rec[1] * u
            uy = uy + rec[2] * u
            uz = uz + rec[3] * u
    s0 = so + rx * sx + ry * sy + rz * sz
    s1 = uo + rx * ux + ry * uy + rz * uz
    fac = (denv * s0 - env * s1) * cute.rcp(d, approx=True, ftz=True)
    return fac * rx + env * sx, fac * ry + env * sy, fac * rz + env * sz


@cute.jit
def _first_set(b: Int32) -> Int32:
    low = b & (Int32(0) - b)
    return cute.arch.popc(low - Int32(1))


@cute.jit
def _cell_info(cell: cute.Tensor, si: Int32):
    cb = si * 9
    a0 = cell[cb]
    a1 = cell[cb + 1]
    a2 = cell[cb + 2]
    b0 = cell[cb + 3]
    b1 = cell[cb + 4]
    b2 = cell[cb + 5]
    c0 = cell[cb + 6]
    c1 = cell[cb + 7]
    c2 = cell[cb + 8]
    det = a0 * (b1 * c2 - b2 * c1) + a1 * (b2 * c0 - b0 * c2) + a2 * (b0 * c1 - b1 * c0)
    la = cute.math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
    lb = cute.math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
    lc = cute.math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
    scale = cute.arch.fmax(la * lb * lc, Float32(SINGULAR_TOL))
    adet = cute.arch.fmax(det, -det)
    sing = Int32(0)
    if adet / scale < Float32(SINGULAR_TOL):
        sing = Int32(1)
    idet = Float32(0.0)
    if sing == 0:
        idet = Float32(1.0) / det
    return a0, a1, a2, b0, b1, b2, c0, c1, c2, idet, sing


@cute.jit
def _sample_run(
    sid: cute.Tensor,
    amask: cute.Tensor,
    gmask: cute.Tensor,
    row: Int32,
    M: Int32,
    N: Int32,
    lane: Int32,
):
    lo = Int32(0)
    hi = Int32(0)
    if row < M:
        if amask[row] != 0:
            if gmask[row * 2 + 1] != Float32(0.0):
                si = sid[row]
                pb = (row // N) * N
                li = row - pb
                lo = li
                hi = li + 1
                nscan = (N + 32 * SR_B - 1) // (32 * SR_B)
                go_lo = Int32(1)
                go_hi = Int32(1)
                okl = cute.make_rmem_tensor(cute.make_layout(SR_B), Int32)
                okr = cute.make_rmem_tensor(cute.make_layout(SR_B), Int32)
                for it in cutlass.range(nscan):
                    if go_lo + go_hi != 0:
                        lo0 = lo
                        hi0 = hi
                        for q in cutlass.range_constexpr(SR_B):
                            okl[q] = Int32(0)
                            okr[q] = Int32(0)
                            j = lo0 - 1 - q * 32 - lane
                            if go_lo != 0:
                                if j >= 0:
                                    if sid[pb + j] == si:
                                        okl[q] = Int32(1)
                            j2 = hi0 + q * 32 + lane
                            if go_hi != 0:
                                if j2 < N:
                                    if sid[pb + j2] == si:
                                        okr[q] = Int32(1)
                        for q in cutlass.range_constexpr(SR_B):
                            badm = cute.arch.vote_ballot_sync(okl[q] == Int32(0))
                            if go_lo != 0:
                                if badm == Int32(0):
                                    lo = lo - 32
                                else:
                                    lo = lo - _first_set(badm)
                                    go_lo = Int32(0)
                            badr = cute.arch.vote_ballot_sync(okr[q] == Int32(0))
                            if go_hi != 0:
                                if badr == Int32(0):
                                    hi = hi + 32
                                else:
                                    hi = hi + _first_set(badr)
                                    go_hi = Int32(0)
    return lo, hi


SR_B = 4


@cute.jit
def _dadd3(dposw: cute.Tensor, forces: cute.Tensor, row: Int32, x: Float32, y: Float32, z: Float32):
    base = row * 3
    odd = row % 2
    v0 = x
    v1 = y
    sval = z
    soff = base + 2
    if odd != 0:
        v0 = y
        v1 = z
        sval = x
        soff = base
    v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    v2[0] = v0
    v2[1] = v1
    cute.arch.atomic_add(dposw.iterator + base + odd, v2.load(), scope="gpu")
    cute.arch.atomic_add(dposw.iterator + soff, sval, scope="gpu")


@cute.jit
def _finish_row(
    cell: cute.Tensor,
    si: Int32,
    dposw: cute.Tensor,
    vrow: cute.Tensor,
    row: Int32,
    rsx: Float32,
    rsy: Float32,
    rsz: Float32,
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    d4: Float32,
    d5: Float32,
    d6: Float32,
    d7: Float32,
    d8: Float32,
    sing: Int32,
    forces: cute.Tensor,
):
    _dadd3(dposw, forces, row, rsx, rsy, rsz)
    if sing == 0:
        cb = si * 9
        a0 = cell[cb]
        a1 = cell[cb + 1]
        a2 = cell[cb + 2]
        b0 = cell[cb + 3]
        b1 = cell[cb + 4]
        b2 = cell[cb + 5]
        c0 = cell[cb + 6]
        c1 = cell[cb + 7]
        c2 = cell[cb + 8]
        x00 = a0 * d0 + b0 * d3 + c0 * d6
        x01 = a0 * d1 + b0 * d4 + c0 * d7
        x02 = a0 * d2 + b0 * d5 + c0 * d8
        x10 = a1 * d0 + b1 * d3 + c1 * d6
        x11 = a1 * d1 + b1 * d4 + c1 * d7
        x12 = a1 * d2 + b1 * d5 + c1 * d8
        x20 = a2 * d0 + b2 * d3 + c2 * d6
        x21 = a2 * d1 + b2 * d4 + c2 * d7
        x22 = a2 * d2 + b2 * d5 + c2 * d8
        cute.arch.atomic_add(vrow.iterator + row * 6, x00, scope="gpu")
        cute.arch.atomic_add(vrow.iterator + row * 6 + 1, x11, scope="gpu")
        cute.arch.atomic_add(vrow.iterator + row * 6 + 2, x22, scope="gpu")
        cute.arch.atomic_add(vrow.iterator + row * 6 + 3, x12 + x21, scope="gpu")
        cute.arch.atomic_add(vrow.iterator + row * 6 + 4, x02 + x20, scope="gpu")
        cute.arch.atomic_add(vrow.iterator + row * 6 + 5, x01 + x10, scope="gpu")


@cute.jit
def _slot_load(
    nbr_dist: cute.Tensor,
    nbr_disp: cute.Tensor,
    dnd: cute.Tensor,
    nbr_col: cute.Tensor,
    amask: cute.Tensor,
    pos: cute.Tensor,
    sid: cute.Tensor,
    rowc: Int32,
    pb: Int32,
    ch: Int32,
    lane: Int32,
    C: Int32,
    far: Float32,
    ok: Int32,
    OWN: cutlass.Constexpr[bool] = False,
):
    c = ch * 32 + lane
    cc = cutlass.min(c, C - 1)
    dist = nbr_dist[rowc * C + cc]
    if c >= C:
        dist = far
    if ok == 0:
        dist = far
    rx = Float32(0.0)
    ry = Float32(0.0)
    rz = Float32(0.0)
    gx = Float32(0.0)
    gy = Float32(0.0)
    gz = Float32(0.0)
    jg = pb
    amj = Int32(0)
    sj = Int32(-1)
    pjx = Float32(0.0)
    pjy = Float32(0.0)
    pjz = Float32(0.0)
    if cute.arch.vote_any_sync(dist < far):
        sx = (rowc * C + cc) * 3
        rx = nbr_disp[sx]
        ry = nbr_disp[sx + 1]
        rz = nbr_disp[sx + 2]
        gx = dnd[sx]
        gy = dnd[sx + 1]
        gz = dnd[sx + 2]
        jg = pb + nbr_col[rowc * C + cc]
        if const_expr(OWN):
            amj = Int32(1)
        else:
            amj = amask[jg]
            sj = sid[jg]
            pjx = pos[jg * 3]
            pjy = pos[jg * 3 + 1]
            pjz = pos[jg * 3 + 2]
    return dist, rx, ry, rz, gx, gy, gz, jg, amj, pjx, pjy, pjz, sj


@cute.jit
def _vir(
    q: cute.Tensor, rx: Float32, ry: Float32, rz: Float32, gx: Float32, gy: Float32, gz: Float32
):
    q[0] = q[0] + rx * gx
    q[1] = q[1] + ry * gy
    q[2] = q[2] + rz * gz
    q[3] = q[3] + (ry * gz + rz * gy)
    q[4] = q[4] + (rx * gz + rz * gx)
    q[5] = q[5] + (rx * gy + ry * gx)


@cute.kernel
def _k_rbf_prep(rbf_c: cute.Tensor, rbf_w: cute.Tensor, rtab: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < G * NB:
        c = rbf_c[tidx]
        w = rbf_w[tidx]
        rv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        rv[0] = c
        rv[1] = Float32(1.0) / w
        rv[2] = c - Float32(8.0) * w
        rv[3] = c + Float32(8.0) * w
        _st4(rv, rtab, tidx)
        rtab[4 * G * NB + tidx] = rv[0]
        rtab[5 * G * NB + tidx] = rv[1]
        rtab[6 * G * NB + tidx] = rv[2]
        rtab[7 * G * NB + tidx] = rv[3]
    if tidx < G:
        base = tidx * NB
        mono = Int32(1)
        for q in cutlass.range_constexpr(NB - 1):
            c0 = rbf_c[base + q]
            w0 = rbf_w[base + q]
            c1 = rbf_c[base + q + 1]
            w1 = rbf_w[base + q + 1]
            if c0 - Float32(8.0) * w0 > c1 - Float32(8.0) * w1:
                mono = Int32(0)
            if c0 + Float32(8.0) * w0 > c1 + Float32(8.0) * w1:
                mono = Int32(0)
        rtab[8 * G * NB + tidx] = Float32(mono)
        ca = rbf_c[base]
        hh = (rbf_c[base + NB - 1] - ca) / Float32(NB - 1)
        uni = Int32(1)
        eqw = Int32(1)
        if hh <= Float32(0.0):
            uni = Int32(0)
        wmx = Float32(0.0)
        wref = rbf_w[base]
        qf = Float32(0.0)
        for q in cutlass.range(NB):
            dv = rbf_c[base + q] - (ca + qf * hh)
            if cute.arch.fmax(dv, -dv) > Float32(0.25) * hh:
                uni = Int32(0)
            wmx = cute.arch.fmax(wmx, rbf_w[base + q])
            if rbf_w[base + q] != wref:
                eqw = Int32(0)
            qf = qf + Float32(1.0)
        ih = Float32(0.0)
        if uni != 0:
            ih = Float32(1.0) / hh
        rtab[UNI_OFF + 4 * tidx] = ca
        rtab[UNI_OFF + 4 * tidx + 1] = ih
        rtab[UNI_OFF + 4 * tidx + 2] = Float32(8.0) * wmx
        rtab[UNI_OFF + 4 * tidx + 3] = Float32(uni)
        rtab[EQ_OFF + tidx] = Float32(eqw)


@cute.kernel
def _k_list(
    P3: cute.Tensor,
    occ: cute.Tensor,
    dnd: cute.Tensor,
    dpa: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    cell: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    rbf_c: cute.Tensor,
    rbf_w: cute.Tensor,
    rtab: cute.Tensor,
    envp: cute.Tensor,
    dposw: cute.Tensor,
    vrow: cute.Tensor,
    vacc: cute.Tensor,
    virial: cute.Tensor,
    forces: cute.Tensor,
    stress: cute.Tensor,
    M: Int32,
    N: Int32,
    C: Int32,
    MS: Int32,
    nvacc: Int32,
    far: Float32,
    P3W: Int32,
    SK: cutlass.Constexpr[int],
    RG: cutlass.Constexpr[int],
    PF: cutlass.Constexpr[bool] = False,
    NW: cutlass.Constexpr[int] = LW,
    PRETAB: cutlass.Constexpr[bool] = False,
    L1: cutlass.Constexpr[bool] = False,
    SINGLE_CHUNK: cutlass.Constexpr[bool] = False,
    WIDE: cutlass.Constexpr[bool] = False,
    OWN: cutlass.Constexpr[bool] = False,
    VOWN4: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    tc = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    tiw = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    slo = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    shi = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    sflag = smem.allocate_tensor(Int32, cute.make_layout(2 * NW), 16)
    rowtab = smem.allocate_tensor(Float32, cute.make_layout(RG * 8 * NB), 16)
    tls = smem.allocate_tensor(Float32, cute.make_layout(8), 16)
    tli = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
    if const_expr(OWN):
        qo = smem.allocate_tensor(Float32, cute.make_layout(NW * 12), 16)
        upr = smem.allocate_tensor(Float32, cute.make_layout(4 * G), 16)
    mono0 = Int32(1)
    mono1 = Int32(1)
    row0 = bidx * RG
    WPR = NW // RG
    NCH = (C + 31) // 32
    r = warp // WPR
    q0 = warp - r * WPR
    row = row0 + r
    rowc = cutlass.min(row, M - 1)
    NTQ = (G * NB) // (32 * NW)
    rva = cute.make_rmem_tensor(cute.make_layout(4 * NTQ), Float32)
    mf0 = Float32(1.0)
    mf1 = Float32(1.0)
    if const_expr(PRETAB):
        if const_expr(NW == 4):
            for q in cutlass.range_constexpr(NTQ):
                _ld4(rtab, tidx + q * (32 * NW), cute.local_tile(rva, (4,), (q,)))
        mf0 = rtab[8 * G * NB]
        mf1 = rtab[8 * G * NB + 1]
    ec0 = envp[0]
    ea0 = envp[1]
    eb0 = envp[2]
    ec1 = envp[3]
    ea1 = envp[4]
    eb1 = envp[5]
    ami = amask[rowc]
    sidr = sid[rowc]
    gm0 = gmask[rowc * 2]
    gm1 = gmask[rowc * 2 + 1]
    pix = pos[rowc * 3]
    piy = pos[rowc * 3 + 1]
    piz = pos[rowc * 3 + 2]
    c_ = q0 * 32 + lane
    sl_ = rowc * C + cutlass.min(c_, C - 1)
    dist_ = nbr_dist[sl_]
    rx_ = nbr_disp[sl_ * 3]
    ry_ = nbr_disp[sl_ * 3 + 1]
    rz_ = nbr_disp[sl_ * 3 + 2]
    gx_ = dnd[sl_ * 3]
    gy_ = dnd[sl_ * 3 + 1]
    gz_ = dnd[sl_ * 3 + 2]
    col_ = nbr_col[sl_]
    if const_expr((not PF) and RG == 1):
        tdx_ = dpa[rowc * 3]
        tdy_ = dpa[rowc * 3 + 1]
        tdz_ = dpa[rowc * 3 + 2]
        if tidx == 0:
            tls[0] = tdx_
            tls[1] = tdy_
            tls[2] = tdz_
            tls[3] = pix
            tls[4] = piy
            tls[5] = piz
            tli[0] = sidr
    if const_expr(PRETAB):
        if const_expr(NW == 4):
            for q in cutlass.range_constexpr(NTQ):
                e = tidx + q * (32 * NW)
                tc[e] = rva[4 * q]
                tiw[e] = rva[4 * q + 1]
                slo[e] = rva[4 * q + 2]
                shi[e] = rva[4 * q + 3]
        else:
            for q in cutlass.range_constexpr(NTQ):
                e = tidx + q * (32 * NW)
                tc[e] = rtab[4 * G * NB + e]
                tiw[e] = rtab[5 * G * NB + e]
                slo[e] = rtab[6 * G * NB + e]
                shi[e] = rtab[7 * G * NB + e]
        if const_expr(OWN):
            if tidx < 4 * G:
                upr[tidx] = rtab[UNI_OFF + tidx]
        cute.arch.sync_threads()
        if mf0 == Float32(0.0):
            mono0 = Int32(0)
        if mf1 == Float32(0.0):
            mono1 = Int32(0)
    else:
        for q in cutlass.range_constexpr((G * NB) // (32 * NW)):
            e = tidx + q * (32 * NW)
            cw = rbf_c[e]
            ww = rbf_w[e]
            tc[e] = cw
            tiw[e] = Float32(1.0) / ww
            slo[e] = cw - Float32(8.0) * ww
            shi[e] = cw + Float32(8.0) * ww
        cute.arch.sync_threads()
        bad0 = Float32(0.0)
        bad1 = Float32(0.0)
        for q in cutlass.range_constexpr((G * NB) // (32 * NW)):
            e = tidx + q * (32 * NW)
            if e % NB != NB - 1:
                bad = Float32(0.0)
                if slo[e] > slo[e + 1]:
                    bad = Float32(1.0)
                if shi[e] > shi[e + 1]:
                    bad = Float32(1.0)
                if e < NB:
                    bad0 = bad
                else:
                    bad1 = bad
        anyb0 = cute.arch.vote_any_sync(bad0 != Float32(0.0))
        anyb1 = cute.arch.vote_any_sync(bad1 != Float32(0.0))
        if lane == 0:
            fl0 = Int32(0)
            fl1 = Int32(0)
            if anyb0:
                fl0 = Int32(1)
            if anyb1:
                fl1 = Int32(1)
            sflag[warp] = fl0
            sflag[NW + warp] = fl1
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(NW):
            if sflag[w] != 0:
                mono0 = Int32(0)
            if sflag[NW + w] != 0:
                mono1 = Int32(0)
    l1 = Int32(0)
    if const_expr(L1):
        if ec1 <= Float32(0.5) * far:
            l1 = Int32(1)
    if const_expr(WIDE):
        l1 = Int32(1)
    if row >= M:
        ami = Int32(0)
    if const_expr((not PF) and RG == 1):
        if tidx == 0:
            tli[1] = ami
    if const_expr(OWN):
        pb = Int32(0)
    else:
        pb = (rowc // N) * N
    li = rowc - pb
    si = cutlass.max(sidr, Int32(0))
    a0, a1, a2, b0, b1, b2, c0, c1, c2, idet, sing = _cell_info(cell, si)
    if const_expr(OWN):
        sing = Int32(1)
    okf = Int32(0)
    if ami != 0:
        if q0 < NCH:
            okf = Int32(1)
    if c_ >= C:
        dist_ = far
    if okf == 0:
        dist_ = far
    jg_ = pb + col_
    if const_expr(OWN):
        amj_ = Int32(1)
        sj_ = Int32(0)
        pjx_ = Float32(0.0)
        pjy_ = Float32(0.0)
        pjz_ = Float32(0.0)
    else:
        amj_ = amask[jg_]
        sj_ = sid[jg_]
        pjx_ = pos[jg_ * 3]
        pjy_ = pos[jg_ * 3 + 1]
        pjz_ = pos[jg_ * 3 + 2]
    if const_expr(OWN):
        wm0_, wm1_ = _window_u(slo, shi, Int32(0), mono0, dist_, upr, Int32(0))
    else:
        wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
    wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
    if const_expr(PF):
        lo = Int32(0)
        hi = Int32(0)
        if l1 == 0:
            lo, hi = _sample_run(sid, amask, gmask, row, M, N, lane)
        kst = (q0 + WPR - NCH % WPR) % WPR
        jb = lo + kst * 32 + lane
        bpx = Float32(0.0)
        bpy = Float32(0.0)
        bpz = Float32(0.0)
        if jb < hi:
            bpx = pos[(pb + jb) * 3]
            bpy = pos[(pb + jb) * 3 + 1]
            bpz = pos[(pb + jb) * 3 + 2]
        tdx = dpa[rowc * 3]
        tdy = dpa[rowc * 3 + 1]
        tdz = dpa[rowc * 3 + 2]
    NTH = 32 if RG == NW else 32 * NW
    NE = (8 * NB) // 32 if RG == NW else (RG * 8 * NB) // NTH
    ebase = warp * (8 * NB) if RG == NW else Int32(0)
    eoff = lane if RG == NW else tidx
    rt = warp * (8 * NB) if RG == NW else r * (8 * NB)
    NEP = NE if NE <= 16 else 1
    sfl = cute.make_rmem_tensor(cute.make_layout(NEP), Float32)
    soc = cute.make_rmem_tensor(cute.make_layout(NEP), Float32)
    if const_expr(NE <= 16):
        for i in cutlass.range_constexpr(NE):
            e = ebase + i * NTH + eoff
            re = e // (8 * NB)
            k = e - re * (8 * NB)
            rowe = cutlass.min(row0 + re, M - 1)
            g = k // (4 * NB)
            fl = Float32(1.0)
            if g != 0:
                if gmask[rowe * 2 + 1] == Float32(0.0):
                    fl = Float32(0.0)
            sfl[i] = fl
            p = (k // NB) % 4
            n = k % NB
            oc = Float32(0.0)
            if p == 0:
                oc = occ[(rowe * 2 + g) * NB + n]
            soc[i] = oc
    if const_expr(not PF):
        lo = Int32(0)
        hi = Int32(0)
        if l1 == 0:
            lo, hi = _sample_run(sid, amask, gmask, row, M, N, lane)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    for q in cutlass.range(bidx * (32 * NW) + tidx, nvacc, nblk * (32 * NW)):
        vacc[q] = Float64(0.0)
    qv = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for k6 in cutlass.range_constexpr(6):
        qv[k6] = Float32(0.0)
    if const_expr(OWN and RG == NW):
        k = Int32(0)
        v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for g in cutlass.range_constexpr(G):
            gld = Float32(1.0)
            if const_expr(g != 0):
                if gmask[rowc * 2 + 1] == Float32(0.0):
                    gld = Float32(0.0)
            for q in cutlass.range_constexpr(NB // 32):
                n = q * 32 + lane
                for pp in cutlass.range_constexpr(4):
                    v = Float32(0.0)
                    for s in cutlass.range_constexpr(SK):
                        v = v + P3[s * (MS * P3W) + rowc * P3W + g * (4 * NB) + pp * NB + n]
                    v = v * gld
                    if const_expr(pp == 0):
                        oc = occ[(rowc * 2 + g) * NB + n]
                        val = v * cute.rcp(
                            Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)), approx=True, ftz=True
                        )
                        v = Float32(0.0)
                        if oc >= Float32(0.0):
                            v = val
                    else:
                        v = -v
                    v4[pp] = v
                _st4(v4, rowtab, (rt + g * (4 * NB) + n * 4) // 4)
    elif const_expr(NE > 16):
        for i in cutlass.range_constexpr(NE):
            e = ebase + i * NTH + eoff
            re = e // (8 * NB)
            k = e - re * (8 * NB)
            rowe = cutlass.min(row0 + re, M - 1)
            g = k // (4 * NB)
            ld = Int32(1)
            if g != 0:
                if gmask[rowe * 2 + 1] == Float32(0.0):
                    ld = Int32(0)
            v = Float32(0.0)
            if ld != 0:
                for s in cutlass.range_constexpr(SK):
                    v = v + P3[s * (MS * P3W) + rowe * P3W + k]
            p = (k // NB) % 4
            n = k % NB
            oc = Float32(0.0)
            if p == 0:
                oc = occ[(rowe * 2 + g) * NB + n]
                if const_expr(OWN):
                    val = v * cute.rcp(
                        Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)), approx=True, ftz=True
                    )
                else:
                    val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                v = Float32(0.0)
                if oc >= Float32(0.0):
                    v = val
            else:
                v = -v
            rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
    else:
        BT = max(1, min(NE, 32 // SK))
        pv = cute.make_rmem_tensor(cute.make_layout(BT * SK), Float32)
        if const_expr(RG == 1):
            if gm1 == Float32(0.0):
                for bb0 in cutlass.range_constexpr(0, NE // 2, BT):
                    for i in cutlass.range_constexpr(bb0, min(NE // 2, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        rowe = cutlass.min(row0 + re, M - 1)
                        for s in cutlass.range_constexpr(SK):
                            pv[(i - bb0) * SK + s] = Float32(0.0)
                        if sfl[i] != Float32(0.0):
                            for s in cutlass.range_constexpr(SK):
                                pv[(i - bb0) * SK + s] = P3[s * (MS * P3W) + rowe * P3W + k]
                    for i in cutlass.range_constexpr(bb0, min(NE // 2, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        g = k // (4 * NB)
                        v = Float32(0.0)
                        for s in cutlass.range_constexpr(SK):
                            v = v + pv[(i - bb0) * SK + s]
                        p = (k // NB) % 4
                        n = k % NB
                        if p == 0:
                            oc = soc[i]
                            val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                            v = Float32(0.0)
                            if oc >= Float32(0.0):
                                v = val
                        else:
                            v = -v
                        rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
            else:
                for bb0 in cutlass.range_constexpr(0, NE, BT):
                    for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        rowe = cutlass.min(row0 + re, M - 1)
                        for s in cutlass.range_constexpr(SK):
                            pv[(i - bb0) * SK + s] = Float32(0.0)
                        if sfl[i] != Float32(0.0):
                            for s in cutlass.range_constexpr(SK):
                                pv[(i - bb0) * SK + s] = P3[s * (MS * P3W) + rowe * P3W + k]
                    for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        g = k // (4 * NB)
                        v = Float32(0.0)
                        for s in cutlass.range_constexpr(SK):
                            v = v + pv[(i - bb0) * SK + s]
                        p = (k // NB) % 4
                        n = k % NB
                        if p == 0:
                            oc = soc[i]
                            val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                            v = Float32(0.0)
                            if oc >= Float32(0.0):
                                v = val
                        else:
                            v = -v
                        rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
        else:
            for bb0 in cutlass.range_constexpr(0, NE, BT):
                for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                    e = ebase + i * NTH + eoff
                    re = e // (8 * NB)
                    k = e - re * (8 * NB)
                    rowe = cutlass.min(row0 + re, M - 1)
                    for s in cutlass.range_constexpr(SK):
                        pv[(i - bb0) * SK + s] = Float32(0.0)
                    if sfl[i] != Float32(0.0):
                        for s in cutlass.range_constexpr(SK):
                            pv[(i - bb0) * SK + s] = P3[s * (MS * P3W) + rowe * P3W + k]
                for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                    e = ebase + i * NTH + eoff
                    re = e // (8 * NB)
                    k = e - re * (8 * NB)
                    g = k // (4 * NB)
                    v = Float32(0.0)
                    for s in cutlass.range_constexpr(SK):
                        v = v + pv[(i - bb0) * SK + s]
                    p = (k // NB) % 4
                    n = k % NB
                    if p == 0:
                        oc = soc[i]
                        val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                        v = Float32(0.0)
                        if oc >= Float32(0.0):
                            v = val
                    else:
                        v = -v
                    rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
    if const_expr(RG == NW):
        cute.arch.sync_warp()
    else:
        cute.arch.sync_threads()
    if ami != 0:
        u0 = b1 * c2 - b2 * c1
        u1 = b2 * c0 - b0 * c2
        u2 = b0 * c1 - b1 * c0
        v0 = c1 * a2 - c2 * a1
        v1 = c2 * a0 - c0 * a2
        v2 = c0 * a1 - c1 * a0
        w0 = a1 * b2 - a2 * b1
        w1 = a2 * b0 - a0 * b2
        w2 = a0 * b1 - a1 * b0
        rsx = Float32(0.0)
        rsy = Float32(0.0)
        rsz = Float32(0.0)
        dc = cute.make_rmem_tensor(cute.make_layout(9), Float32)
        for k in cutlass.range_constexpr(9):
            dc[k] = Float32(0.0)
        for ch in cutlass.range(q0, NCH, WPR):
            dist = dist_
            rx = rx_
            ry = ry_
            rz = rz_
            gx = gx_
            gy = gy_
            gz = gz_
            jg = jg_
            amj = amj_
            sj = sj_
            pjx = pjx_
            pjy = pjy_
            pjz = pjz_
            wm0 = wm0_
            wm1 = wm1_
            wev = wev_
            wed = wed_
            okn = Int32(0)
            if ch + WPR < NCH:
                okn = Int32(1)
            livem = cute.arch.vote_ballot_sync(dist < far)
            livec = livem != Int32(0)
            if const_expr(OWN and RG == NW):
                if livem != Int32(-1):
                    okn = Int32(0)
            if const_expr(RG != NW and not SINGLE_CHUNK):
                if okn != 0:
                    dist_, rx_, ry_, rz_, gx_, gy_, gz_, jg_, amj_, pjx_, pjy_, pjz_, sj_ = (
                        _slot_load(
                            nbr_dist,
                            nbr_disp,
                            dnd,
                            nbr_col,
                            amask,
                            pos,
                            sid,
                            rowc,
                            pb,
                            ch + WPR,
                            lane,
                            C,
                            far,
                            okn,
                            OWN,
                        )
                    )
                    if const_expr(OWN):
                        wm0_, wm1_ = _window_u(slo, shi, Int32(0), mono0, dist_, upr, Int32(0))
                    else:
                        wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
                    wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
            if livec:
                if dist < far:
                    if dist > Float32(0.0):
                        if gm0 != Float32(0.0):
                            if dist < ec0:
                                tx, ty, tz = _pair_term_pre(
                                    dist,
                                    rx,
                                    ry,
                                    rz,
                                    tc,
                                    tiw,
                                    Int32(0),
                                    rowtab,
                                    rt,
                                    wev,
                                    wed,
                                    wm0,
                                    wm1,
                                )
                                gx = gx + gm0 * tx
                                gy = gy + gm0 * ty
                                gz = gz + gm0 * tz
                    t1x = Float32(0.0)
                    t1y = Float32(0.0)
                    t1z = Float32(0.0)
                    if l1 != 0:
                        if gm1 != Float32(0.0):
                            if const_expr(WIDE):
                                if dist > Float32(0.0):
                                    if dist < ec1:
                                        if const_expr(OWN):
                                            n0w, n1w = _window_u(
                                                slo, shi, Int32(NB), mono1, dist, upr, Int32(1)
                                            )
                                        else:
                                            n0w, n1w = _window(slo, shi, Int32(NB), mono1, dist)
                                        ux, uy, uz = _pair_term(
                                            dist,
                                            rx,
                                            ry,
                                            rz,
                                            tc,
                                            tiw,
                                            Int32(NB),
                                            rowtab,
                                            rt + 4 * NB,
                                            ec1,
                                            ea1,
                                            eb1,
                                            n0w,
                                            n1w,
                                        )
                                        t1x = gm1 * ux
                                        t1y = gm1 * uy
                                        t1z = gm1 * uz
                            else:
                                if amj != 0:
                                    if jg != rowc:
                                        if sj == si:
                                            r1x = pix - pjx
                                            r1y = piy - pjy
                                            r1z = piz - pjz
                                            d1 = cute.math.sqrt(
                                                cute.arch.fmax(
                                                    r1x * r1x + r1y * r1y + r1z * r1z,
                                                    Float32(1e-30),
                                                )
                                            )
                                            if d1 < ec1:
                                                n0w, n1w = _window(slo, shi, Int32(NB), mono1, d1)
                                                ux, uy, uz = _pair_term(
                                                    d1,
                                                    r1x,
                                                    r1y,
                                                    r1z,
                                                    tc,
                                                    tiw,
                                                    Int32(NB),
                                                    rowtab,
                                                    rt + 4 * NB,
                                                    ec1,
                                                    ea1,
                                                    eb1,
                                                    n0w,
                                                    n1w,
                                                )
                                                t1x = gm1 * ux
                                                t1y = gm1 * uy
                                                t1z = gm1 * uz
                    totx = gx + t1x
                    toty = gy + t1y
                    totz = gz + t1z
                    rsx = rsx + totx
                    rsy = rsy + toty
                    rsz = rsz + totz
                    if const_expr(OWN):
                        _vir(qv, rx, ry, rz, totx, toty, totz)
                        _dadd3(forces, forces, jg, -totx, -toty, -totz)
                    else:
                        if amj != 0:
                            _dadd3(dposw, forces, jg, -totx, -toty, -totz)
                    if const_expr(WIDE):
                        gx = totx
                        gy = toty
                        gz = totz
                    if sing == 0:
                        tx_ = rx - (pix - pjx)
                        ty_ = ry - (piy - pjy)
                        tz_ = rz - (piz - pjz)
                        n0 = cute.math.roundeven((tx_ * u0 + ty_ * u1 + tz_ * u2) * idet)
                        n1 = cute.math.roundeven((tx_ * v0 + ty_ * v1 + tz_ * v2) * idet)
                        n2 = cute.math.roundeven((tx_ * w0 + ty_ * w1 + tz_ * w2) * idet)
                        dc[0] = dc[0] + n0 * gx
                        dc[1] = dc[1] + n0 * gy
                        dc[2] = dc[2] + n0 * gz
                        dc[3] = dc[3] + n1 * gx
                        dc[4] = dc[4] + n1 * gy
                        dc[5] = dc[5] + n1 * gz
                        dc[6] = dc[6] + n2 * gx
                        dc[7] = dc[7] + n2 * gy
                        dc[8] = dc[8] + n2 * gz
            if const_expr(RG == NW and not SINGLE_CHUNK):
                if okn != 0:
                    dist_, rx_, ry_, rz_, gx_, gy_, gz_, jg_, amj_, pjx_, pjy_, pjz_, sj_ = (
                        _slot_load(
                            nbr_dist,
                            nbr_disp,
                            dnd,
                            nbr_col,
                            amask,
                            pos,
                            sid,
                            rowc,
                            pb,
                            ch + WPR,
                            lane,
                            C,
                            far,
                            okn,
                            OWN,
                        )
                    )
                    if const_expr(OWN):
                        wm0_, wm1_ = _window_u(slo, shi, Int32(0), mono0, dist_, upr, Int32(0))
                    else:
                        wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
                    wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
                else:
                    dist_ = far
        npc = (hi - lo + 31) // 32
        if l1 != 0:
            npc = Int32(0)
        if const_expr(RG == 1):
            if gm1 == Float32(0.0):
                npc = Int32(0)
        if const_expr(PF):
            for k in cutlass.range(kst, npc, WPR):
                j = lo + k * 32 + lane
                qx = bpx
                qy = bpy
                qz = bpz
                jn = j + WPR * 32
                if jn < hi:
                    bpx = pos[(pb + jn) * 3]
                    bpy = pos[(pb + jn) * 3 + 1]
                    bpz = pos[(pb + jn) * 3 + 2]
                if j < hi:
                    if j != li:
                        jg = pb + j
                        rx = pix - qx
                        ry = piy - qy
                        rz = piz - qz
                        d1 = cute.math.sqrt(
                            cute.arch.fmax(rx * rx + ry * ry + rz * rz, Float32(1e-30))
                        )
                        if d1 < ec1:
                            n0w, n1w = _window(slo, shi, Int32(NB), mono1, d1)
                            ux, uy, uz = _pair_term(
                                d1,
                                rx,
                                ry,
                                rz,
                                tc,
                                tiw,
                                Int32(NB),
                                rowtab,
                                rt + 4 * NB,
                                ec1,
                                ea1,
                                eb1,
                                n0w,
                                n1w,
                            )
                            tx = gm1 * ux
                            ty = gm1 * uy
                            tz = gm1 * uz
                            rsx = rsx + tx
                            rsy = rsy + ty
                            rsz = rsz + tz
                            _dadd3(dposw, forces, jg, -tx, -ty, -tz)
        else:
            for k in cutlass.range(q0, npc, WPR):
                j = lo + k * 32 + lane
                if j < hi:
                    if j != li:
                        jg = pb + j
                        rx = pix - pos[jg * 3]
                        ry = piy - pos[jg * 3 + 1]
                        rz = piz - pos[jg * 3 + 2]
                        d1 = cute.math.sqrt(
                            cute.arch.fmax(rx * rx + ry * ry + rz * rz, Float32(1e-30))
                        )
                        if d1 < ec1:
                            n0w, n1w = _window(slo, shi, Int32(NB), mono1, d1)
                            ux, uy, uz = _pair_term(
                                d1,
                                rx,
                                ry,
                                rz,
                                tc,
                                tiw,
                                Int32(NB),
                                rowtab,
                                rt + 4 * NB,
                                ec1,
                                ea1,
                                eb1,
                                n0w,
                                n1w,
                            )
                            tx = gm1 * ux
                            ty = gm1 * uy
                            tz = gm1 * uz
                            rsx = rsx + tx
                            rsy = rsy + ty
                            rsz = rsz + tz
                            _dadd3(dposw, forces, jg, -tx, -ty, -tz)
        rsx = cute.arch.warp_reduction_sum(rsx)
        rsy = cute.arch.warp_reduction_sum(rsy)
        rsz = cute.arch.warp_reduction_sum(rsz)
        if sing == 0:
            for k in cutlass.range_constexpr(9):
                dc[k] = cute.arch.warp_reduction_sum(dc[k])
        if lane == 0:
            dpx = Float32(0.0)
            dpy = Float32(0.0)
            dpz = Float32(0.0)
            if q0 == 0:
                if const_expr(PF):
                    dpx = tdx
                    dpy = tdy
                    dpz = tdz
                elif const_expr(RG == 1):
                    dpx = tls[0]
                    dpy = tls[1]
                    dpz = tls[2]
                else:
                    dpx = dpa[row * 3]
                    dpy = dpa[row * 3 + 1]
                    dpz = dpa[row * 3 + 2]
            if const_expr(not OWN):
                _finish_row(
                    cell,
                    si,
                    dposw,
                    vrow,
                    row,
                    rsx + dpx,
                    rsy + dpy,
                    rsz + dpz,
                    dc[0],
                    dc[1],
                    dc[2],
                    dc[3],
                    dc[4],
                    dc[5],
                    dc[6],
                    dc[7],
                    dc[8],
                    sing,
                    forces,
                )
            elif const_expr(RG == 1):
                qo[warp * 12] = rsx + dpx
                qo[warp * 12 + 1] = rsy + dpy
                qo[warp * 12 + 2] = rsz + dpz
            else:
                dposw[row * 3] = rsx + dpx
                dposw[row * 3 + 1] = rsy + dpy
                dposw[row * 3 + 2] = rsz + dpz
        if const_expr(OWN):
            for k6 in cutlass.range_constexpr(6):
                qv[k6] = cute.arch.warp_reduction_sum(qv[k6])
            if lane == 0:
                if const_expr(RG == 1):
                    for k6 in cutlass.range_constexpr(6):
                        qo[warp * 12 + 3 + k6] = qv[k6]
                else:
                    _vir(qv, pix, piy, piz, dpa[row * 3], dpa[row * 3 + 1], dpa[row * 3 + 2])
                    if const_expr(not VOWN4):
                        for k6 in cutlass.range_constexpr(6):
                            vrow[row * 6 + k6] = qv[k6]
    if const_expr(OWN and RG == NW):
        if ami == 0:
            if row < M:
                if const_expr(not VOWN4):
                    if lane < 6:
                        vrow[row * 6 + lane] = Float32(0.0)
                if lane < 3:
                    dposw[row * 3 + lane] = Float32(0.0)
    if const_expr(OWN and RG == NW and VOWN4):
        if lane == 0:
            for k6 in cutlass.range_constexpr(6):
                qo[warp * 12 + 3 + k6] = qv[k6]
        cute.arch.sync_threads()
        if tidx < 6:
            total = Float32(0.0)
            for w in cutlass.range_constexpr(NW):
                total = total + qo[w * 12 + 3 + tidx]
            vrow[bidx * 6 + tidx] = total
    if const_expr(OWN and RG == 1):
        cute.arch.sync_threads()
        if tidx == 0:
            o3 = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            for k in cutlass.range_constexpr(3):
                o3[k] = Float32(0.0)
            for k6 in cutlass.range_constexpr(6):
                qv[k6] = Float32(0.0)
            if tli[1] != 0:
                for w in cutlass.range_constexpr(NW):
                    for k in cutlass.range_constexpr(3):
                        o3[k] = o3[k] + qo[w * 12 + k]
                    for k6 in cutlass.range_constexpr(6):
                        qv[k6] = qv[k6] + qo[w * 12 + 3 + k6]
                _vir(qv, tls[3], tls[4], tls[5], tls[0], tls[1], tls[2])
            if row < M:
                for k in cutlass.range_constexpr(3):
                    dposw[row * 3 + k] = o3[k]
                for k6 in cutlass.range_constexpr(6):
                    vrow[row * 6 + k6] = qv[k6]


@cute.kernel
def _k_listr(
    P3: cute.Tensor,
    occ: cute.Tensor,
    dnd: cute.Tensor,
    dpa: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    cell: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    rbf_c: cute.Tensor,
    rbf_w: cute.Tensor,
    rtab: cute.Tensor,
    envp: cute.Tensor,
    dposw: cute.Tensor,
    vrow: cute.Tensor,
    vacc: cute.Tensor,
    virial: cute.Tensor,
    forces: cute.Tensor,
    stress: cute.Tensor,
    M: Int32,
    N: Int32,
    C: Int32,
    MS: Int32,
    nvacc: Int32,
    far: Float32,
    P3W: Int32,
    SK: cutlass.Constexpr[int],
    RG: cutlass.Constexpr[int],
    PF: cutlass.Constexpr[bool] = False,
    NW: cutlass.Constexpr[int] = LW,
    PRETAB: cutlass.Constexpr[bool] = False,
    REMAP: cutlass.Constexpr[bool] = False,
    STOPC: cutlass.Constexpr[bool] = False,
    L1: cutlass.Constexpr[bool] = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    tc = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    tiw = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    slo = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    shi = smem.allocate_tensor(Float32, cute.make_layout(G * NB), 16)
    sflag = smem.allocate_tensor(Int32, cute.make_layout(2 * NW), 16)
    rowtab = smem.allocate_tensor(Float32, cute.make_layout(RG * 8 * NB), 16)
    tls = smem.allocate_tensor(Float32, cute.make_layout(8), 16)
    tli = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
    mono0 = Int32(1)
    mono1 = Int32(1)
    row0 = bidx * RG
    WPR = NW // RG
    NCH = (C + 31) // 32
    r = warp // WPR
    q0 = warp - r * WPR
    row = row0 + r
    rowc = cutlass.min(row, M - 1)
    NTQ = (G * NB) // (32 * NW)
    rva = cute.make_rmem_tensor(cute.make_layout(4 * NTQ), Float32)
    mf0 = Float32(1.0)
    mf1 = Float32(1.0)
    if const_expr(PRETAB):
        if const_expr(NW == 4):
            for q in cutlass.range_constexpr(NTQ):
                _ld4(rtab, tidx + q * (32 * NW), cute.local_tile(rva, (4,), (q,)))
        mf0 = rtab[8 * G * NB]
        mf1 = rtab[8 * G * NB + 1]
    gq = Float32(0.0)
    if const_expr(REMAP):
        gq = gmask[cutlass.min((bidx // 128) * 128 + cutlass.min(tidx, Int32(127)), M - 1) * 2 + 1]
    ec0 = envp[0]
    ea0 = envp[1]
    eb0 = envp[2]
    ec1 = envp[3]
    ea1 = envp[4]
    eb1 = envp[5]
    ami = amask[rowc]
    sidr = sid[rowc]
    gm0 = gmask[rowc * 2]
    gm1 = gmask[rowc * 2 + 1]
    pix = pos[rowc * 3]
    piy = pos[rowc * 3 + 1]
    piz = pos[rowc * 3 + 2]
    c_ = q0 * 32 + lane
    sl_ = rowc * C + cutlass.min(c_, C - 1)
    dist_ = nbr_dist[sl_]
    rx_ = nbr_disp[sl_ * 3]
    ry_ = nbr_disp[sl_ * 3 + 1]
    rz_ = nbr_disp[sl_ * 3 + 2]
    gx_ = dnd[sl_ * 3]
    gy_ = dnd[sl_ * 3 + 1]
    gz_ = dnd[sl_ * 3 + 2]
    col_ = nbr_col[sl_]
    if const_expr((not PF) and RG == 1):
        tdx_ = dpa[rowc * 3]
        tdy_ = dpa[rowc * 3 + 1]
        tdz_ = dpa[rowc * 3 + 2]
        if tidx == 0:
            tls[0] = tdx_
            tls[1] = tdy_
            tls[2] = tdz_
            tls[3] = pix
            tls[4] = piy
            tls[5] = piz
            tli[0] = sidr
    if const_expr(PRETAB):
        if const_expr(NW == 4):
            for q in cutlass.range_constexpr(NTQ):
                e = tidx + q * (32 * NW)
                tc[e] = rva[4 * q]
                tiw[e] = rva[4 * q + 1]
                slo[e] = rva[4 * q + 2]
                shi[e] = rva[4 * q + 3]
        else:
            for q in cutlass.range_constexpr(NTQ):
                e = tidx + q * (32 * NW)
                tc[e] = rtab[4 * G * NB + e]
                tiw[e] = rtab[5 * G * NB + e]
                slo[e] = rtab[6 * G * NB + e]
                shi[e] = rtab[7 * G * NB + e]
        if const_expr(REMAP):
            rmf = Int32(0)
            if tidx < 128:
                if (bidx // 128) * 128 + tidx < M:
                    if gq != Float32(0.0):
                        rmf = Int32(1)
            rma = cute.arch.vote_any_sync(rmf != Int32(0))
            if lane == 0:
                rmw = Int32(0)
                if rma:
                    rmw = Int32(1)
                sflag[warp] = rmw
        cute.arch.sync_threads()
        if mf0 == Float32(0.0):
            mono0 = Int32(0)
        if mf1 == Float32(0.0):
            mono1 = Int32(0)
    if const_expr(REMAP):
        g1free = Int32(1)
        for w in cutlass.range_constexpr(NW):
            if sflag[w] != 0:
                g1free = Int32(0)
    else:
        for q in cutlass.range_constexpr((G * NB) // (32 * NW)):
            e = tidx + q * (32 * NW)
            cw = rbf_c[e]
            ww = rbf_w[e]
            tc[e] = cw
            tiw[e] = Float32(1.0) / ww
            slo[e] = cw - Float32(8.0) * ww
            shi[e] = cw + Float32(8.0) * ww
        cute.arch.sync_threads()
        bad0 = Float32(0.0)
        bad1 = Float32(0.0)
        for q in cutlass.range_constexpr((G * NB) // (32 * NW)):
            e = tidx + q * (32 * NW)
            if e % NB != NB - 1:
                bad = Float32(0.0)
                if slo[e] > slo[e + 1]:
                    bad = Float32(1.0)
                if shi[e] > shi[e + 1]:
                    bad = Float32(1.0)
                if e < NB:
                    bad0 = bad
                else:
                    bad1 = bad
        anyb0 = cute.arch.vote_any_sync(bad0 != Float32(0.0))
        anyb1 = cute.arch.vote_any_sync(bad1 != Float32(0.0))
        if lane == 0:
            fl0 = Int32(0)
            fl1 = Int32(0)
            if anyb0:
                fl0 = Int32(1)
            if anyb1:
                fl1 = Int32(1)
            sflag[warp] = fl0
            sflag[NW + warp] = fl1
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(NW):
            if sflag[w] != 0:
                mono0 = Int32(0)
            if sflag[NW + w] != 0:
                mono1 = Int32(0)
    l1 = Int32(0)
    if const_expr(L1):
        if ec1 <= Float32(0.5) * far:
            l1 = Int32(1)
    if row >= M:
        ami = Int32(0)
    if const_expr((not PF) and RG == 1):
        if tidx == 0:
            tli[1] = ami
    pb = (rowc // N) * N
    li = rowc - pb
    si = cutlass.max(sidr, Int32(0))
    a0, a1, a2, b0, b1, b2, c0, c1, c2, idet, sing = _cell_info(cell, si)
    okf = Int32(0)
    if ami != 0:
        if q0 < NCH:
            okf = Int32(1)
    if c_ >= C:
        dist_ = far
    if okf == 0:
        dist_ = far
    jg_ = pb + col_
    amj_ = amask[jg_]
    sj_ = sid[jg_]
    pjx_ = pos[jg_ * 3]
    pjy_ = pos[jg_ * 3 + 1]
    pjz_ = pos[jg_ * 3 + 2]
    wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
    wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
    if const_expr(PF):
        lo = Int32(0)
        hi = Int32(0)
        if l1 == 0:
            lo, hi = _sample_run(sid, amask, gmask, row, M, N, lane)
        kst = (q0 + WPR - NCH % WPR) % WPR
        jb = lo + kst * 32 + lane
        bpx = Float32(0.0)
        bpy = Float32(0.0)
        bpz = Float32(0.0)
        if jb < hi:
            bpx = pos[(pb + jb) * 3]
            bpy = pos[(pb + jb) * 3 + 1]
            bpz = pos[(pb + jb) * 3 + 2]
        tdx = dpa[rowc * 3]
        tdy = dpa[rowc * 3 + 1]
        tdz = dpa[rowc * 3 + 2]
    NTH = 32 if RG == NW else 32 * NW
    NE = (8 * NB) // 32 if RG == NW else (RG * 8 * NB) // NTH
    ebase = warp * (8 * NB) if RG == NW else Int32(0)
    eoff = lane if RG == NW else tidx
    rt = warp * (8 * NB) if RG == NW else r * (8 * NB)
    NEP = NE if NE <= 16 else 1
    sfl = cute.make_rmem_tensor(cute.make_layout(NEP), Float32)
    soc = cute.make_rmem_tensor(cute.make_layout(NEP), Float32)
    if const_expr(NE <= 16):
        for i in cutlass.range_constexpr(NE):
            e = ebase + i * NTH + eoff
            re = e // (8 * NB)
            k = e - re * (8 * NB)
            rowe = cutlass.min(row0 + re, M - 1)
            g = k // (4 * NB)
            fl = Float32(1.0)
            if g != 0:
                if gmask[rowe * 2 + 1] == Float32(0.0):
                    fl = Float32(0.0)
            sfl[i] = fl
            p = (k // NB) % 4
            n = k % NB
            oc = Float32(0.0)
            if p == 0:
                oc = occ[(rowe * 2 + g) * NB + n]
            soc[i] = oc
    if const_expr(not PF):
        lo = Int32(0)
        hi = Int32(0)
        if l1 == 0:
            lo, hi = _sample_run(sid, amask, gmask, row, M, N, lane)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    for q in cutlass.range(bidx * (32 * NW) + tidx, nvacc, nblk * (32 * NW)):
        vacc[q] = Float64(0.0)
    if const_expr(NE > 16):
        for i in cutlass.range_constexpr(NE):
            e = ebase + i * NTH + eoff
            re = e // (8 * NB)
            k = e - re * (8 * NB)
            rowe = cutlass.min(row0 + re, M - 1)
            g = k // (4 * NB)
            ld = Int32(1)
            if g != 0:
                if gmask[rowe * 2 + 1] == Float32(0.0):
                    ld = Int32(0)
            v = Float32(0.0)
            if ld != 0:
                for s in cutlass.range_constexpr(SK):
                    v = v + P3[s * (MS * P3W) + rowe * P3W + k]
            p = (k // NB) % 4
            n = k % NB
            if p == 0:
                oc = occ[(rowe * 2 + g) * NB + n]
                val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                v = Float32(0.0)
                if oc >= Float32(0.0):
                    v = val
            else:
                v = -v
            rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
    else:
        BT = max(1, min(NE, 32 // SK))
        pv = cute.make_rmem_tensor(cute.make_layout(BT * SK), Float32)
        if const_expr(RG == 1):
            if gm1 == Float32(0.0):
                if const_expr(REMAP):
                    pv2 = cute.make_rmem_tensor(cute.make_layout(BT * SK), Float32)
                for bb0 in cutlass.range_constexpr(0, NE // 2, BT):
                    for i in cutlass.range_constexpr(bb0, min(NE // 2, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        rowe = cutlass.min(row0 + re, M - 1)
                        for s in cutlass.range_constexpr(SK):
                            pv[(i - bb0) * SK + s] = Float32(0.0)
                        if sfl[i] != Float32(0.0):
                            for s in cutlass.range_constexpr(SK):
                                pv[(i - bb0) * SK + s] = P3[s * (MS * P3W) + rowe * P3W + k]
                        if const_expr(REMAP):
                            for s in cutlass.range_constexpr(SK):
                                pv2[(i - bb0) * SK + s] = Float32(0.0)
                            if g1free != 0:
                                for s in cutlass.range_constexpr(SK):
                                    pv2[(i - bb0) * SK + s] = P3[
                                        s * (MS * P3W) + rowe * P3W + k + 4 * NB
                                    ]
                    for i in cutlass.range_constexpr(bb0, min(NE // 2, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        g = k // (4 * NB)
                        v = Float32(0.0)
                        for s in cutlass.range_constexpr(SK):
                            v = v + pv[(i - bb0) * SK + s]
                        if const_expr(REMAP):
                            for s in cutlass.range_constexpr(SK):
                                v = v + pv2[(i - bb0) * SK + s]
                        p = (k // NB) % 4
                        n = k % NB
                        if p == 0:
                            oc = soc[i]
                            val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                            v = Float32(0.0)
                            if oc >= Float32(0.0):
                                v = val
                        else:
                            v = -v
                        rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
            else:
                for bb0 in cutlass.range_constexpr(0, NE, BT):
                    for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        rowe = cutlass.min(row0 + re, M - 1)
                        for s in cutlass.range_constexpr(SK):
                            pv[(i - bb0) * SK + s] = Float32(0.0)
                        if sfl[i] != Float32(0.0):
                            for s in cutlass.range_constexpr(SK):
                                pv[(i - bb0) * SK + s] = P3[s * (MS * P3W) + rowe * P3W + k]
                    for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                        e = ebase + i * NTH + eoff
                        re = e // (8 * NB)
                        k = e - re * (8 * NB)
                        g = k // (4 * NB)
                        v = Float32(0.0)
                        for s in cutlass.range_constexpr(SK):
                            v = v + pv[(i - bb0) * SK + s]
                        p = (k // NB) % 4
                        n = k % NB
                        if p == 0:
                            oc = soc[i]
                            val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                            v = Float32(0.0)
                            if oc >= Float32(0.0):
                                v = val
                        else:
                            v = -v
                        rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
        else:
            for bb0 in cutlass.range_constexpr(0, NE, BT):
                for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                    e = ebase + i * NTH + eoff
                    re = e // (8 * NB)
                    k = e - re * (8 * NB)
                    rowe = cutlass.min(row0 + re, M - 1)
                    for s in cutlass.range_constexpr(SK):
                        pv[(i - bb0) * SK + s] = Float32(0.0)
                    if sfl[i] != Float32(0.0):
                        for s in cutlass.range_constexpr(SK):
                            pv[(i - bb0) * SK + s] = P3[s * (MS * P3W) + rowe * P3W + k]
                for i in cutlass.range_constexpr(bb0, min(NE, bb0 + BT)):
                    e = ebase + i * NTH + eoff
                    re = e // (8 * NB)
                    k = e - re * (8 * NB)
                    g = k // (4 * NB)
                    v = Float32(0.0)
                    for s in cutlass.range_constexpr(SK):
                        v = v + pv[(i - bb0) * SK + s]
                    p = (k // NB) % 4
                    n = k % NB
                    if p == 0:
                        oc = soc[i]
                        val = v / (Float32(1.0) + cute.arch.fmax(oc, Float32(0.0)))
                        v = Float32(0.0)
                        if oc >= Float32(0.0):
                            v = val
                    else:
                        v = -v
                    rowtab[re * (8 * NB) + g * (4 * NB) + n * 4 + p] = v
    if const_expr(RG == NW):
        cute.arch.sync_warp()
    else:
        cute.arch.sync_threads()
    if ami != 0:
        u0 = b1 * c2 - b2 * c1
        u1 = b2 * c0 - b0 * c2
        u2 = b0 * c1 - b1 * c0
        v0 = c1 * a2 - c2 * a1
        v1 = c2 * a0 - c0 * a2
        v2 = c0 * a1 - c1 * a0
        w0 = a1 * b2 - a2 * b1
        w1 = a2 * b0 - a0 * b2
        w2 = a0 * b1 - a1 * b0
        rsx = Float32(0.0)
        rsy = Float32(0.0)
        rsz = Float32(0.0)
        dc = cute.make_rmem_tensor(cute.make_layout(9), Float32)
        for k in cutlass.range_constexpr(9):
            dc[k] = Float32(0.0)
        for ch in cutlass.range(q0, NCH, WPR):
            dist = dist_
            rx = rx_
            ry = ry_
            rz = rz_
            gx = gx_
            gy = gy_
            gz = gz_
            jg = jg_
            amj = amj_
            sj = sj_
            pjx = pjx_
            pjy = pjy_
            pjz = pjz_
            wm0 = wm0_
            wm1 = wm1_
            wev = wev_
            wed = wed_
            okn = Int32(0)
            if ch + WPR < NCH:
                okn = Int32(1)
            if const_expr(STOPC):
                livec = cute.arch.vote_any_sync(dist < far)
                if not livec:
                    okn = Int32(0)
                if const_expr(RG != NW):
                    if okn != 0:
                        dist_, rx_, ry_, rz_, gx_, gy_, gz_, jg_, amj_, pjx_, pjy_, pjz_, sj_ = (
                            _slot_load(
                                nbr_dist,
                                nbr_disp,
                                dnd,
                                nbr_col,
                                amask,
                                pos,
                                sid,
                                rowc,
                                pb,
                                ch + WPR,
                                lane,
                                C,
                                far,
                                okn,
                            )
                        )
                        wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
                        wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
            else:
                if const_expr(RG != NW):
                    if okn != 0:
                        dist_, rx_, ry_, rz_, gx_, gy_, gz_, jg_, amj_, pjx_, pjy_, pjz_, sj_ = (
                            _slot_load(
                                nbr_dist,
                                nbr_disp,
                                dnd,
                                nbr_col,
                                amask,
                                pos,
                                sid,
                                rowc,
                                pb,
                                ch + WPR,
                                lane,
                                C,
                                far,
                                okn,
                            )
                        )
                        wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
                        wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
                livec = cute.arch.vote_any_sync(dist < far)
            if livec:
                if dist < far:
                    if dist > Float32(0.0):
                        if gm0 != Float32(0.0):
                            if dist < ec0:
                                tx, ty, tz = _pair_term_pre(
                                    dist,
                                    rx,
                                    ry,
                                    rz,
                                    tc,
                                    tiw,
                                    Int32(0),
                                    rowtab,
                                    rt,
                                    wev,
                                    wed,
                                    wm0,
                                    wm1,
                                )
                                gx = gx + gm0 * tx
                                gy = gy + gm0 * ty
                                gz = gz + gm0 * tz
                    t1x = Float32(0.0)
                    t1y = Float32(0.0)
                    t1z = Float32(0.0)
                    if l1 != 0:
                        if gm1 != Float32(0.0):
                            if amj != 0:
                                if jg != rowc:
                                    if sj == si:
                                        r1x = pix - pjx
                                        r1y = piy - pjy
                                        r1z = piz - pjz
                                        d1 = cute.math.sqrt(
                                            cute.arch.fmax(
                                                r1x * r1x + r1y * r1y + r1z * r1z, Float32(1e-30)
                                            )
                                        )
                                        if d1 < ec1:
                                            n0w, n1w = _window(slo, shi, Int32(NB), mono1, d1)
                                            ux, uy, uz = _pair_term(
                                                d1,
                                                r1x,
                                                r1y,
                                                r1z,
                                                tc,
                                                tiw,
                                                Int32(NB),
                                                rowtab,
                                                rt + 4 * NB,
                                                ec1,
                                                ea1,
                                                eb1,
                                                n0w,
                                                n1w,
                                            )
                                            t1x = gm1 * ux
                                            t1y = gm1 * uy
                                            t1z = gm1 * uz
                    rsx = rsx + gx + t1x
                    rsy = rsy + gy + t1y
                    rsz = rsz + gz + t1z
                    if amj != 0:
                        _dadd3(dposw, forces, jg, -(gx + t1x), -(gy + t1y), -(gz + t1z))
                    if sing == 0:
                        tx_ = rx - (pix - pjx)
                        ty_ = ry - (piy - pjy)
                        tz_ = rz - (piz - pjz)
                        n0 = cute.math.roundeven((tx_ * u0 + ty_ * u1 + tz_ * u2) * idet)
                        n1 = cute.math.roundeven((tx_ * v0 + ty_ * v1 + tz_ * v2) * idet)
                        n2 = cute.math.roundeven((tx_ * w0 + ty_ * w1 + tz_ * w2) * idet)
                        dc[0] = dc[0] + n0 * gx
                        dc[1] = dc[1] + n0 * gy
                        dc[2] = dc[2] + n0 * gz
                        dc[3] = dc[3] + n1 * gx
                        dc[4] = dc[4] + n1 * gy
                        dc[5] = dc[5] + n1 * gz
                        dc[6] = dc[6] + n2 * gx
                        dc[7] = dc[7] + n2 * gy
                        dc[8] = dc[8] + n2 * gz
            if const_expr(RG == NW):
                if okn != 0:
                    dist_, rx_, ry_, rz_, gx_, gy_, gz_, jg_, amj_, pjx_, pjy_, pjz_, sj_ = (
                        _slot_load(
                            nbr_dist,
                            nbr_disp,
                            dnd,
                            nbr_col,
                            amask,
                            pos,
                            sid,
                            rowc,
                            pb,
                            ch + WPR,
                            lane,
                            C,
                            far,
                            okn,
                        )
                    )
                    wm0_, wm1_ = _window(slo, shi, Int32(0), mono0, dist_)
                    wev_, wed_ = _envelope(cutlass.min(dist_, ec0), ec0, ea0, eb0)
        npc = (hi - lo + 31) // 32
        if l1 != 0:
            npc = Int32(0)
        if const_expr(RG == 1):
            if gm1 == Float32(0.0):
                npc = Int32(0)
        if const_expr(PF):
            for k in cutlass.range(kst, npc, WPR):
                j = lo + k * 32 + lane
                qx = bpx
                qy = bpy
                qz = bpz
                jn = j + WPR * 32
                if jn < hi:
                    bpx = pos[(pb + jn) * 3]
                    bpy = pos[(pb + jn) * 3 + 1]
                    bpz = pos[(pb + jn) * 3 + 2]
                if j < hi:
                    if j != li:
                        jg = pb + j
                        rx = pix - qx
                        ry = piy - qy
                        rz = piz - qz
                        d1 = cute.math.sqrt(
                            cute.arch.fmax(rx * rx + ry * ry + rz * rz, Float32(1e-30))
                        )
                        if d1 < ec1:
                            n0w, n1w = _window(slo, shi, Int32(NB), mono1, d1)
                            ux, uy, uz = _pair_term(
                                d1,
                                rx,
                                ry,
                                rz,
                                tc,
                                tiw,
                                Int32(NB),
                                rowtab,
                                rt + 4 * NB,
                                ec1,
                                ea1,
                                eb1,
                                n0w,
                                n1w,
                            )
                            tx = gm1 * ux
                            ty = gm1 * uy
                            tz = gm1 * uz
                            rsx = rsx + tx
                            rsy = rsy + ty
                            rsz = rsz + tz
                            _dadd3(dposw, forces, jg, -tx, -ty, -tz)
        else:
            for k in cutlass.range(q0, npc, WPR):
                j = lo + k * 32 + lane
                if j < hi:
                    if j != li:
                        jg = pb + j
                        rx = pix - pos[jg * 3]
                        ry = piy - pos[jg * 3 + 1]
                        rz = piz - pos[jg * 3 + 2]
                        d1 = cute.math.sqrt(
                            cute.arch.fmax(rx * rx + ry * ry + rz * rz, Float32(1e-30))
                        )
                        if d1 < ec1:
                            n0w, n1w = _window(slo, shi, Int32(NB), mono1, d1)
                            ux, uy, uz = _pair_term(
                                d1,
                                rx,
                                ry,
                                rz,
                                tc,
                                tiw,
                                Int32(NB),
                                rowtab,
                                rt + 4 * NB,
                                ec1,
                                ea1,
                                eb1,
                                n0w,
                                n1w,
                            )
                            tx = gm1 * ux
                            ty = gm1 * uy
                            tz = gm1 * uz
                            rsx = rsx + tx
                            rsy = rsy + ty
                            rsz = rsz + tz
                            _dadd3(dposw, forces, jg, -tx, -ty, -tz)
        rsx = cute.arch.warp_reduction_sum(rsx)
        rsy = cute.arch.warp_reduction_sum(rsy)
        rsz = cute.arch.warp_reduction_sum(rsz)
        if sing == 0:
            for k in cutlass.range_constexpr(9):
                dc[k] = cute.arch.warp_reduction_sum(dc[k])
        if lane == 0:
            dpx = Float32(0.0)
            dpy = Float32(0.0)
            dpz = Float32(0.0)
            if q0 == 0:
                if const_expr(PF):
                    dpx = tdx
                    dpy = tdy
                    dpz = tdz
                elif const_expr(RG == 1):
                    dpx = tls[0]
                    dpy = tls[1]
                    dpz = tls[2]
                else:
                    dpx = dpa[row * 3]
                    dpy = dpa[row * 3 + 1]
                    dpz = dpa[row * 3 + 2]
            _finish_row(
                cell,
                si,
                dposw,
                vrow,
                row,
                rsx + dpx,
                rsy + dpy,
                rsz + dpz,
                dc[0],
                dc[1],
                dc[2],
                dc[3],
                dc[4],
                dc[5],
                dc[6],
                dc[7],
                dc[8],
                sing,
                forces,
            )


@cute.kernel
def _k_final(
    dposw: cute.Tensor,
    vrow: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    dpos: cute.Tensor,
    forces: cute.Tensor,
    cell: cute.Tensor,
    stress: cute.Tensor,
    vacc: cute.Tensor,
    M: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    row = bidx * FT + tidx
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    s = Int32(-1)
    dx = Float32(0.0)
    dy = Float32(0.0)
    dz = Float32(0.0)
    w = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for k in cutlass.range_constexpr(6):
        w[k] = Float32(0.0)
    if row < M:
        if amask[row] != 0:
            s = sid[row]
            dx = dposw[row * 3]
            dy = dposw[row * 3 + 1]
            dz = dposw[row * 3 + 2]
            px = pos[row * 3]
            py = pos[row * 3 + 1]
            pz = pos[row * 3 + 2]
            w[0] = px * dx + vrow[row * 6]
            w[1] = py * dy + vrow[row * 6 + 1]
            w[2] = pz * dz + vrow[row * 6 + 2]
            w[3] = (py * dz + pz * dy) + vrow[row * 6 + 3]
            w[4] = (px * dz + pz * dx) + vrow[row * 6 + 4]
            w[5] = (px * dy + py * dx) + vrow[row * 6 + 5]
        dpos[row * 3] = dx
        dpos[row * 3 + 1] = dy
        dpos[row * 3 + 2] = dz
        forces[row * 3] = -dx
        forces[row * 3 + 1] = -dy
        forces[row * 3 + 2] = -dz
    for o in cutlass.range_constexpr(5):
        off = 1 << o
        so = cute.arch.shuffle_sync_up(s, off)
        for k in cutlass.range_constexpr(6):
            wo = cute.arch.shuffle_sync_up(w[k], off)
            if lane >= off:
                if so == s:
                    w[k] = w[k] + wo
    sn = cute.arch.shuffle_sync_down(s, 1)
    last = Int32(0)
    if lane == 31:
        last = Int32(1)
    if sn != s:
        last = Int32(1)
    if last != 0:
        if s >= 0:
            for k in cutlass.range_constexpr(6):
                cute.arch.atomic_add(vacc.iterator + s * 6 + k, Float64(w[k]), scope="gpu")


@cute.kernel
def _k_vfin(
    vrow: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    vacc: cute.Tensor,
    dpos: cute.Tensor,
    forces: cute.Tensor,
    M: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    row = bidx * FT + tidx
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    s = Int32(-1)
    w = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for k in cutlass.range_constexpr(6):
        w[k] = Float32(0.0)
    if row < M:
        for k in cutlass.range_constexpr(3):
            forces[row * 3 + k] = -dpos[row * 3 + k]
        if amask[row] != 0:
            s = sid[row]
            for k in cutlass.range_constexpr(6):
                w[k] = vrow[row * 6 + k]
    for o in cutlass.range_constexpr(5):
        off = 1 << o
        so = cute.arch.shuffle_sync_up(s, off)
        for k in cutlass.range_constexpr(6):
            wo = cute.arch.shuffle_sync_up(w[k], off)
            if lane >= off:
                if so == s:
                    w[k] = w[k] + wo
    sn = cute.arch.shuffle_sync_down(s, 1)
    last = Int32(0)
    if lane == 31:
        last = Int32(1)
    if sn != s:
        last = Int32(1)
    if last != 0:
        if s >= 0:
            for k in cutlass.range_constexpr(6):
                cute.arch.atomic_add(vacc.iterator + s * 6 + k, Float64(w[k]), scope="gpu")


@cute.kernel
def _k_vfin1(
    vrow: cute.Tensor, vacc: cute.Tensor, dpos: cute.Tensor, forces: cute.Tensor, M: Int32
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    warp = tidx // 32
    row = bidx * FT + tidx
    smem = cutlass.utils.SmemAllocator()
    part = smem.allocate_tensor(Float32, cute.make_layout((FT // 32) * 8), 16)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    q = cute.make_rmem_tensor(cute.make_layout(6), Float32)
    for k in cutlass.range_constexpr(6):
        q[k] = Float32(0.0)
    if row < M:
        for k in cutlass.range_constexpr(3):
            forces[row * 3 + k] = -dpos[row * 3 + k]
        for k in cutlass.range_constexpr(6):
            q[k] = vrow[row * 6 + k]
    for k in cutlass.range_constexpr(6):
        q[k] = cute.arch.warp_reduction_sum(q[k])
    if lane == 0:
        for k in cutlass.range_constexpr(6):
            part[warp * 8 + k] = q[k]
    cute.arch.sync_threads()
    if warp == 0:
        if lane < 6:
            total = Float64(0.0)
            for w in cutlass.range_constexpr(FT // 32):
                total = total + Float64(part[w * 8 + lane])
            cute.arch.atomic_add(vacc.iterator + lane, total, scope="gpu")


@cute.kernel
def _k_zero(dst: cute.Tensor, n: Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    for q in cutlass.range(bidx * FT + tidx, n, nblk * FT):
        dst[q] = Float32(0.0)


@cute.kernel
def _k_gather(
    src: cute.Tensor,
    dst: cute.Tensor,
    n: Int32,
    s1: Int32,
    s2: Int32,
    s3: Int32,
    t0: Int32,
    t1: Int32,
    t2: Int32,
    t3: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    for q in cutlass.range(bidx * FT + tidx, n, nblk * FT):
        i3 = q % s3
        r = q // s3
        i2 = r % s2
        r = r // s2
        i1 = r % s1
        i0 = r // s1
        dst[q] = src[i0 * t0 + i1 * t1 + i2 * t2 + i3 * t3]


@cute.kernel
def _k_virial(
    vacc: cute.Tensor, virial: cute.Tensor, cell: cute.Tensor, stress: cute.Tensor, S: Int32
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    s = bidx * FT + tidx
    cute.arch.griddepcontrol_wait()
    if s < S:
        xx = Float32(vacc[s * 6])
        yy = Float32(vacc[s * 6 + 1])
        zz = Float32(vacc[s * 6 + 2])
        yz = Float32(vacc[s * 6 + 3] * Float64(0.5))
        xz = Float32(vacc[s * 6 + 4] * Float64(0.5))
        xy = Float32(vacc[s * 6 + 5] * Float64(0.5))
        virial[s * 9] = xx
        virial[s * 9 + 1] = xy
        virial[s * 9 + 2] = xz
        virial[s * 9 + 3] = xy
        virial[s * 9 + 4] = yy
        virial[s * 9 + 5] = yz
        virial[s * 9 + 6] = xz
        virial[s * 9 + 7] = yz
        virial[s * 9 + 8] = zz
        put_stress(cell, stress, s, xx, yy, zz, yz, xz, xy)


def _f1(dtype=Float32, align=16):
    return make_fake_tensor(dtype, (cute.sym_int(),), stride=(1,), assumed_align=align)


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


_CACHE = {}


def _compile(key, host, *args):
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(host, *args, options="--enable-tvm-ffi")
        _CACHE[key] = fn
    return fn


def _rows1_fn(D, WF1, FF=False, W0=True, KINDS=None, ZH=False, ZD=False, SKIPPAD=False, ZOUT=True):
    @cute.jit
    def host(
        dx0,
        dxn0,
        x0,
        npre,
        g_in0,
        g_node,
        amask,
        dnp,
        dposw,
        vrow,
        w_node,
        w_post2,
        w_post1,
        w_occ0,
        w_mom0,
        w_occ1,
        w_mom1,
        wn3,
        w23,
        w13,
        wro3,
        zb,
        virial,
        forces,
        stress,
        acc64,
        M: Int32,
        S9: Int32,
        eps: Float32,
        nblk: Int32,
        zd,
        zc,
        nzc: Int32,
        stream,
    ):
        _k_rows1(
            dx0,
            dxn0,
            x0,
            npre,
            g_in0,
            g_node,
            amask,
            dnp,
            dposw,
            vrow,
            w_node,
            w_post2,
            w_post1,
            w_occ0,
            w_mom0,
            w_occ1,
            w_mom1,
            wn3,
            w23,
            w13,
            wro3,
            zb,
            virial,
            forces,
            stress,
            acc64,
            M,
            S9,
            eps,
            zd,
            zc,
            nzc,
            D,
            WF1,
            FF,
            W0,
            KINDS,
            ZH,
            ZD,
            SKIPPAD,
            ZOUT,
        ).launch(grid=[nblk, 1, 1], block=[32 * _nwr(D, True), 1, 1], stream=stream)

    f = _f1

    def fb():
        return _f1(BFloat16, 16)

    fd = f if FF else fb
    fn = _compile(
        ("rows1", D, WF1, FF, W0, KINDS, ZH, ZD, SKIPPAD, ZOUT),
        host,
        f(),
        f(),
        f(),
        f(),
        f(),
        f(),
        f(Int32, 4),
        fd(),
        f(Float32, 4),
        f(Float32, 4),
        f(),
        f(),
        f(),
        f(),
        f(),
        f(),
        f(),
        fb(),
        fb(),
        fb(),
        fb(),
        f(),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float64, 8),
        Int32(16),
        Int32(9),
        Float32(1e-6),
        Int32(4),
        f(),
        f(Float32, 4),
        Int32(0),
        _stream(),
    )

    def call(*a):
        zc, nzc = _ZC[0] if _ZC[0] is not None else (a[0], 0)
        if ZD:
            fn(*a, zc, nzc)
        else:
            fn(*a, a[0], zc, nzc)

    return call


def _rows2_fn(D, SK, WF1, FF=False, W0=True, KINDS=None, WFC=0, ZRO=False, SKIPPAD=False):
    @cute.jit
    def host(
        P1,
        p2pre,
        g_disp,
        amask,
        dp2,
        w_post2,
        w_post1,
        w_occ0,
        w_mom0,
        w_occ1,
        w_mom1,
        w23,
        w13,
        wro3,
        M: Int32,
        eps: Float32,
        MS: Int32,
        nsp: Int32,
        p1off4: Int32,
        p1p4: Int32,
        wfp,
        wf3,
        nwf: Int32,
        stream,
    ):
        _k_rows2(
            P1,
            p2pre,
            g_disp,
            amask,
            dp2,
            w_post2,
            w_post1,
            w_occ0,
            w_mom0,
            w_occ1,
            w_mom1,
            w23,
            w13,
            wro3,
            M,
            eps,
            MS,
            nsp,
            p1off4,
            p1p4,
            wfp,
            wf3,
            nwf,
            D,
            SK,
            WF1,
            FF,
            W0,
            KINDS,
            WFC,
            ZRO,
            SKIPPAD,
        ).launch(
            grid=[nsp + M + WFC, 1, 1],
            block=[32 * _nwr(D, True), 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )

    f = _f1

    def fb():
        return _f1(BFloat16, 16)

    fd = f if FF else fb
    fn = _compile(
        ("rows2", D, SK, WF1, FF, W0, KINDS, WFC, ZRO, SKIPPAD),
        host,
        f(),
        f(),
        f(),
        f(Int32, 4),
        fd(),
        f(),
        f(),
        f(),
        f(),
        f(),
        f(),
        fb(),
        fb(),
        fb(),
        Int32(16),
        Float32(1e-6),
        Int32(16),
        Int32(1),
        Int32(0),
        Int32(4),
        f(),
        fb(),
        Int32(1),
        _stream(),
    )
    if WFC > 0 or ZRO:
        return fn

    def call(*a):
        fn(*a, a[0], a[11], 0)

    return call


def _tc_fn(
    KA3,
    KB3,
    N,
    HAS2,
    KA3b=0,
    KB3b=0,
    Nb=0,
    MAb=0,
    SKIP1=False,
    DHPA=False,
    HS=True,
    ST2=False,
    BPRE=False,
    EPB=False,
    UNEV=False,
    REMAP=False,
    HG=False,
    TN=128,
    STO=None,
):
    ST = (
        2
        if DHPA and ST2
        else (
            TC_STAGES
            if DHPA and not HS and N == 2048
            else (3 if DHPA else (G3_ST if SKIP1 else TC_STAGES))
        )
    )
    if STO is not None:
        ST = STO
    if not (
        TN == 128 or (DHPA and not HAS2 and not REMAP and not SKIP1 and not UNEV and N % TN == 0)
    ):
        raise AssertionError
    TILER = (128, TN, 32)

    @cute.jit
    def host(
        a,
        b,
        c,
        a1,
        b1,
        c1,
        n0: Int32,
        mt: Int32,
        nt: Int32,
        nkb: Int32,
        a_pt: Int32,
        b_pt: Int32,
        mt1: Int32,
        nkb1: Int32,
        a_pt1: Int32,
        b_pt1: Int32,
        a_nofs1: Int32,
        ncta: Int32,
        gm,
        Mrows: Int32,
        stream,
    ):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.ONE,
            TILER[:2],
        )
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, TILER, BFloat16, 3 * ST)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, TILER, BFloat16, 3 * ST)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a = cute.nvgpu.make_tiled_tma_atom_A(op, a, a_smem, TILER, tiled_mma)
        tma_b = cute.nvgpu.make_tiled_tma_atom_B(op, b, b_smem, TILER, tiled_mma)
        tma_a1 = tma_a
        tma_b1 = tma_b
        if const_expr(HAS2):
            tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(op, a1, a_smem, TILER, tiled_mma)
            tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(op, b1, b_smem, TILER, tiled_mma)
        _k_tc(
            tiled_mma,
            tma_a,
            tma_b,
            c,
            tma_a1,
            tma_b1,
            c1,
            n0,
            mt,
            nt,
            nkb,
            a_pt,
            b_pt,
            mt1,
            nkb1,
            a_pt1,
            b_pt1,
            a_nofs1,
            gm,
            Mrows,
            HAS2,
            SKIP1,
            ST,
            DHPA,
            HS,
            BPRE,
            EPB,
            UNEV,
            REMAP,
            HG,
            TN,
        ).launch(grid=[ncta, 1, 1], block=[TC_THREADS, 1, 1], stream=stream, use_pdl=USE_PDL)

    fa = make_fake_tensor(BFloat16, (cute.sym_int(), KA3), stride=(KA3, 1), assumed_align=16)
    fb = make_fake_tensor(BFloat16, (N, KB3), stride=(1, N), assumed_align=16)
    fc = make_fake_tensor(Float32, (cute.sym_int(), N), stride=(N, 1), assumed_align=16)
    if HAS2:
        fa1 = make_fake_tensor(BFloat16, (MAb, KA3b), stride=(KA3b, 1), assumed_align=16)
        fb1 = make_fake_tensor(BFloat16, (Nb, KB3b), stride=(1, NB * 8), assumed_align=16)
        fc1 = make_fake_tensor(Float32, (cute.sym_int(), Nb), stride=(Nb, 1), assumed_align=16)
    else:
        fa1, fb1, fc1 = fa, fb, fc
        if DHPA:
            fc1 = make_fake_tensor(Float32, (cute.sym_int(), N), stride=(N, 1), assumed_align=16)
    if not (not REMAP or (SKIP1 and UNEV)):
        raise AssertionError
    if not (not (HS and HG)):
        raise AssertionError
    return _compile(
        ("tc", KA3, KB3, N, HAS2, Nb, SKIP1, DHPA, HS, ST2, BPRE, EPB, UNEV, REMAP, HG, TN, ST),
        host,
        fa,
        fb,
        fc,
        fa1,
        fb1,
        fc1,
        *([Int32(1)] * 12),
        _f1(Float32, 16 if DHPA else 4),
        Int32(16),
        _stream(),
    )


def _tcm_fn(KA3, KB3, N, SKIP1=False, REMAP=False):
    @cute.jit
    def host(
        a,
        b,
        c,
        mt: Int32,
        nt: Int32,
        S: Int32,
        kt: Int32,
        nunits: Int32,
        ncta: Int32,
        gm,
        Mrows: Int32,
        stream,
    ):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.ONE,
            TC_TILER[:2],
        )
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, TC_TILER, BFloat16, 3 * TCM_ST)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, TC_TILER, BFloat16, 3 * TCM_ST)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a = cute.nvgpu.make_tiled_tma_atom_A(op, a, a_smem, TC_TILER, tiled_mma)
        tma_b = cute.nvgpu.make_tiled_tma_atom_B(op, b, b_smem, TC_TILER, tiled_mma)
        _k_tcm(
            tiled_mma, tma_a, tma_b, c, mt, nt, S, kt, nunits, gm, Mrows, SKIP1, TCM_ST, REMAP
        ).launch(grid=[ncta, 1, 1], block=[TC_THREADS, 1, 1], stream=stream, use_pdl=USE_PDL)

    fa = make_fake_tensor(BFloat16, (cute.sym_int(), KA3), stride=(KA3, 1), assumed_align=16)
    fb = make_fake_tensor(BFloat16, (N, KB3), stride=(1, N), assumed_align=16)
    fc = make_fake_tensor(Float32, (cute.sym_int(), N), stride=(N, 1), assumed_align=16)
    if not (not REMAP or SKIP1):
        raise AssertionError
    return _compile(
        ("tcm", KA3, KB3, N, SKIP1, TCM_ST, REMAP),
        host,
        fa,
        fb,
        fc,
        *([Int32(1)] * 6),
        _f1(Float32, 4),
        Int32(16),
        _stream(),
    )


def _mu_cost(tiles, nck, S, epi=1.0, pen=0.15):
    U = tiles * S
    ncta = min(U, NUM_SMS)
    worst = 0.0
    for b in range(ncta):
        t = 0.0
        for u in range(b, U, ncta):
            bz = u // tiles
            t += ((bz + 1) * nck) // S - (bz * nck) // S + epi
        worst = max(worst, t)
    return worst + pen * S


_MUP = {}


def _mu_plan(tiles, kt, smax):
    key = (tiles, kt, smax)
    r = _MUP.get(key)
    if r is None:
        nck = kt // KB_PER_CHUNK
        s0 = _bal_split(tiles, kt, smax)
        c0 = -(-tiles * s0 // NUM_SMS) * (-(-nck // s0) + 1.0) + 0.15 * s0
        r = (s0, False)
        best = c0
        if MU_ON:
            for S in range(1, min(smax, nck) + 1):
                if tiles * S <= NUM_SMS:
                    continue
                c = _mu_cost(tiles, nck, S)
                if c < best * 0.95:
                    best, r = c, (S, True)
        _MUP[key] = r
    return r


def _tcw_fn(
    KA3,
    N,
    K,
    LDB,
    SPLIT0=True,
    HAS2=False,
    FOLDX=False,
    KA3b=0,
    KB3b=0,
    Nb=0,
    MAb=0,
    PRE1=True,
    ACC1=False,
):
    @cute.jit
    def host(
        a,
        bw,
        c,
        a1,
        b1,
        c1,
        n0: Int32,
        mt: Int32,
        nt: Int32,
        nkb: Int32,
        a_pt: Int32,
        b_pt: Int32,
        mt1: Int32,
        nkb1: Int32,
        a_pt1: Int32,
        b_pt1: Int32,
        a_nofs1: Int32,
        ncta: Int32,
        mrows: Int32,
        stream,
    ):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.ONE,
            TC_TILER[:2],
        )
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, TC_TILER, BFloat16, 3 * TW_SA)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, TC_TILER, BFloat16, 3 * TW_SB)
        sb_smem = sm100_utils.make_smem_layout_b(tiled_mma, TC_TILER, Float32, TW_SS)
        sa_smem = sm100_utils.make_smem_layout_a(tiled_mma, TC_TILER, Float32, TW_SS)
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a = cute.nvgpu.make_tiled_tma_atom_A(op, a, a_smem, TC_TILER, tiled_mma)
        if const_expr(SPLIT0):
            tma_b = cute.nvgpu.make_tiled_tma_atom_B(op, bw, sb_smem, TC_TILER, tiled_mma)
        else:
            tma_b = cute.nvgpu.make_tiled_tma_atom_B(op, bw, b_smem, TC_TILER, tiled_mma)
        tma_a1 = tma_a
        tma_b1 = tma_b
        if const_expr(HAS2):
            if const_expr(FOLDX):
                tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(op, a1, sa_smem, TC_TILER, tiled_mma)
            else:
                tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(op, a1, a_smem, TC_TILER, tiled_mma)
            tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(op, b1, b_smem, TC_TILER, tiled_mma)
        _k_tcw(
            tiled_mma,
            tma_a,
            tma_b,
            c,
            tma_a1,
            tma_b1,
            c1,
            a_smem,
            b_smem,
            sb_smem,
            sa_smem,
            n0,
            mt,
            nt,
            nkb,
            a_pt,
            b_pt,
            mt1,
            nkb1,
            a_pt1,
            b_pt1,
            a_nofs1,
            mrows,
            a1,
            SPLIT0,
            HAS2,
            FOLDX,
            PRE1,
            ACC1,
            False,
            False,
        ).launch(grid=[ncta, 1, 1], block=[TW_THREADS, 1, 1], stream=stream, use_pdl=USE_PDL)

    fa = make_fake_tensor(BFloat16, (cute.sym_int(), KA3), stride=(KA3, 1), assumed_align=16)
    if SPLIT0:
        fbw = make_fake_tensor(Float32, (N, K), stride=(1, LDB), assumed_align=16)
    else:
        fbw = make_fake_tensor(BFloat16, (N, 3 * K), stride=(1, N), assumed_align=16)
    fc = make_fake_tensor(Float32, (cute.sym_int(), N), stride=(N, 1), assumed_align=16)
    if HAS2:
        if FOLDX:
            fa1 = make_fake_tensor(
                Float32,
                (cute.sym_int() if MAb == 0 else MAb, KA3b),
                stride=(KA3b, 1),
                assumed_align=16,
            )
        else:
            fa1 = make_fake_tensor(BFloat16, (MAb, KA3b), stride=(KA3b, 1), assumed_align=16)
        fb1 = make_fake_tensor(BFloat16, (Nb, KB3b), stride=(1, NB * 8), assumed_align=16)
        fc1 = make_fake_tensor(Float32, (cute.sym_int(), Nb), stride=(Nb, 1), assumed_align=16)
    else:
        fa1, fb1, fc1 = fa, fa, fc
    fn = _compile(
        ("tcw", KA3, N, K, LDB, SPLIT0, HAS2, FOLDX, Nb, MAb, KA3b, PRE1, ACC1),
        host,
        fa,
        fbw,
        fc,
        fa1,
        fb1,
        fc1,
        *([Int32(1)] * 13),
        _stream(),
    )
    if ACC1:
        return fn

    def call(*a):
        fn(*a, 0)

    return call


def _dhp_fn(SK, WFIN=True):
    @cute.jit
    def host(P2, h_pre, dhp3, wfp, wf3, M: Int32, MS: Int32, nwf: Int32, stream):
        _k_dhp(P2, h_pre, dhp3, wfp, wf3, M, MS, nwf, SK).launch(
            grid=[cute.ceil_div(M * (HD // 2), 256) + (WF_CTAS if WFIN else 0), 1, 1],
            block=[256, 1, 1],
            stream=stream,
            use_pdl=USE_PDL,
        )

    f = _f1
    return _compile(
        ("dhp", SK, WFIN),
        host,
        f(),
        f(),
        _f1(BFloat16, 16),
        f(),
        _f1(BFloat16, 16),
        Int32(16),
        Int32(16),
        Int32(1),
        _stream(),
    )


def _list_minb(nblk):
    if nblk <= NUM_SMS:
        return 1
    if nblk <= 2 * NUM_SMS:
        return 2
    return LIST_MINB


def _list_fn(
    SK,
    RG,
    PF=False,
    MINB=LIST_MINB,
    NW=LW,
    PRETAB=False,
    REMAP=False,
    STOPC=False,
    L1=False,
    SINGLE_CHUNK=False,
    WIDE=False,
    OWN=False,
    VOWN4=False,
):
    @cute.jit
    def host(
        P3,
        occ,
        dnd,
        dpa,
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        cell,
        amask,
        sid,
        gmask,
        rbf_c,
        rbf_w,
        rtab,
        envp,
        dposw,
        vrow,
        vacc,
        virial,
        forces,
        stress,
        M: Int32,
        N: Int32,
        C: Int32,
        MS: Int32,
        nvacc: Int32,
        far: Float32,
        P3W: Int32,
        stream,
    ):
        if const_expr(REMAP):
            _k_listr(
                P3,
                occ,
                dnd,
                dpa,
                nbr_disp,
                nbr_dist,
                nbr_col,
                pos,
                cell,
                amask,
                sid,
                gmask,
                rbf_c,
                rbf_w,
                rtab,
                envp,
                dposw,
                vrow,
                vacc,
                virial,
                forces,
                stress,
                M,
                N,
                C,
                MS,
                nvacc,
                far,
                P3W,
                SK,
                RG,
                PF,
                NW,
                PRETAB,
                REMAP,
                STOPC,
                L1,
            ).launch(
                grid=[cute.ceil_div(M, RG), 1, 1],
                block=[32 * NW, 1, 1],
                stream=stream,
                use_pdl=USE_PDL,
                min_blocks_per_mp=MINB,
            )
        else:
            _k_list(
                P3,
                occ,
                dnd,
                dpa,
                nbr_disp,
                nbr_dist,
                nbr_col,
                pos,
                cell,
                amask,
                sid,
                gmask,
                rbf_c,
                rbf_w,
                rtab,
                envp,
                dposw,
                vrow,
                vacc,
                virial,
                forces,
                stress,
                M,
                N,
                C,
                MS,
                nvacc,
                far,
                P3W,
                SK,
                RG,
                PF,
                NW,
                PRETAB,
                L1,
                SINGLE_CHUNK,
                WIDE,
                OWN,
                VOWN4,
            ).launch(
                grid=[cute.ceil_div(M, RG), 1, 1],
                block=[32 * NW, 1, 1],
                stream=stream,
                use_pdl=USE_PDL,
                min_blocks_per_mp=MINB,
            )

    f = _f1
    if not (NW in (4, LW) and RG <= NW):
        raise AssertionError
    if not (not REMAP or (RG == 1 and PRETAB)):
        raise AssertionError
    if not (not L1 or not PF):
        raise AssertionError
    if not (not SINGLE_CHUNK or not REMAP):
        raise AssertionError
    if not (not WIDE or not (PF or REMAP)):
        raise AssertionError
    if not (not OWN or (WIDE and RG in (1, NW) and not SINGLE_CHUNK)):
        raise AssertionError
    if not (not VOWN4 or (OWN and RG == NW)):
        raise AssertionError
    return _compile(
        ("list", SK, RG, PF, MINB, NW, PRETAB, REMAP, STOPC, L1, SINGLE_CHUNK, WIDE, OWN, VOWN4),
        host,
        f(),
        f(),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Int32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Int32, 4),
        f(Int32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float64, 8),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        Int32(16),
        Int32(16),
        Int32(32),
        Int32(128),
        Int32(6),
        Float32(12.0),
        Int32(NRO),
        _stream(),
    )


def _rtab_fn():
    @cute.jit
    def host(rbf_c, rbf_w, rtab, stream):
        _k_rbf_prep(rbf_c, rbf_w, rtab).launch(grid=[1, 1, 1], block=[G * NB, 1, 1], stream=stream)

    f = _f1
    return _compile(("rbf_prep",), host, f(), f(), f(), _stream())


def _final_fn():
    @cute.jit
    def host(dposw, vrow, pos, amask, sid, dpos, forces, cell, stress, vacc, M: Int32, stream):
        _k_final(dposw, vrow, pos, amask, sid, dpos, forces, cell, stress, vacc, M).launch(
            grid=[cute.ceil_div(M, FT), 1, 1], block=[FT, 1, 1], stream=stream, use_pdl=USE_PDL
        )

    f = _f1
    return _compile(
        ("final",),
        host,
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Int32, 4),
        f(Int32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float32, 4),
        f(Float64, 8),
        Int32(16),
        _stream(),
    )


def _vfin_fn():
    @cute.jit
    def host(vrow, amask, sid, vacc, dpos, forces, M: Int32, stream):
        _k_vfin(vrow, amask, sid, vacc, dpos, forces, M).launch(
            grid=[cute.ceil_div(M, FT), 1, 1], block=[FT, 1, 1], stream=stream, use_pdl=USE_PDL
        )

    return _compile(
        ("vfin",),
        host,
        _f1(Float32, 4),
        _f1(Int32, 4),
        _f1(Int32, 4),
        _f1(Float64, 8),
        _f1(Float32, 4),
        _f1(Float32, 4),
        Int32(16),
        _stream(),
    )


def _vfin1_fn():
    @cute.jit
    def host(vrow, vacc, dpos, forces, M: Int32, stream):
        _k_vfin1(vrow, vacc, dpos, forces, M).launch(
            grid=[cute.ceil_div(M, FT), 1, 1], block=[FT, 1, 1], stream=stream, use_pdl=USE_PDL
        )

    return _compile(
        ("vfin1",),
        host,
        _f1(Float32, 4),
        _f1(Float64, 8),
        _f1(Float32, 4),
        _f1(Float32, 4),
        Int32(16),
        _stream(),
    )


def _zero_fn():
    @cute.jit
    def host(dst, n: Int32, nblk: Int32, stream):
        _k_zero(dst, n).launch(grid=[nblk, 1, 1], block=[FT, 1, 1], stream=stream)

    return _compile(("zero",), host, _f1(Float32, 4), Int32(16), Int32(1), _stream())


def _gather_fn(dt):
    @cute.jit
    def host(
        src,
        dst,
        n: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        t0: Int32,
        t1: Int32,
        t2: Int32,
        t3: Int32,
        nblk: Int32,
        stream,
    ):
        _k_gather(src, dst, n, s1, s2, s3, t0, t1, t2, t3).launch(
            grid=[nblk, 1, 1], block=[FT, 1, 1], stream=stream
        )

    return _compile(
        ("gather", dt), host, _f1(dt, 4), _f1(dt, 4), *([Int32(1)] * 8), Int32(1), _stream()
    )


def _virial_fn():
    @cute.jit
    def host(vacc, virial, cell, stress, S: Int32, stream):
        _k_virial(vacc, virial, cell, stress, S).launch(
            grid=[cute.ceil_div(S, FT), 1, 1], block=[FT, 1, 1], stream=stream, use_pdl=USE_PDL
        )

    return _compile(
        ("virial",),
        host,
        _f1(Float64, 8),
        _f1(Float32, 4),
        _f1(Float32, 4),
        _f1(Float32, 4),
        Int32(1),
        _stream(),
    )


_LONG_RANGE = [False]
_ZC = [None]


def _wide_on():
    return _LONG_RANGE[0]


def run(
    dx0,
    dxn0,
    d_nbr_disp,
    dpos_acc,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    pos,
    cell,
    amask,
    sid,
    group_mask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    tile_rowptr,
    tile_cols,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    list_cutoff,
    dpos,
    virial,
    forces,
    stress,
    *,
    long_range_from_list=False,
    dpos_col=None,
):
    _LONG_RANGE[0] = bool(long_range_from_list)
    _ZC[0] = None if dpos_col is None else (dpos_col.reshape(-1), int(dpos_col.numel()))
    try:
        _run(
            dx0,
            dxn0,
            d_nbr_disp,
            dpos_acc,
            x0,
            occ,
            h_pre,
            p2_pre,
            node_pre,
            pos,
            cell,
            amask,
            sid,
            group_mask,
            nbr_disp,
            nbr_dist,
            nbr_col,
            tile_rowptr,
            tile_cols,
            w_mom0,
            w_occ0,
            w_mom1,
            w_occ1,
            w_post1,
            w_post2,
            g_disp,
            w_node,
            g_node,
            g_in0,
            rbf_centers,
            rbf_widths,
            env_params,
            eps,
            list_cutoff,
            dpos,
            virial,
            forces,
            stress,
        )
    finally:
        _LONG_RANGE[0] = False
        _ZC[0] = None


def _run(
    dx0,
    dxn0,
    d_nbr_disp,
    dpos_acc,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    pos,
    cell,
    amask,
    sid,
    group_mask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    tile_rowptr,
    tile_cols,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    list_cutoff,
    dpos,
    virial,
    forces,
    stress,
):
    P, N, C = (int(s) for s in nbr_dist.shape)
    M = P * N
    D = int(x0.shape[1])
    S = int(cell.shape[0])
    eps = float(eps)
    far = 2.0 * float(list_cutoff)
    wc = _wprep(
        w_node, w_post2, w_post1, w_occ0, w_mom0, w_occ1, w_mom1, rbf_centers, rbf_widths, D
    )
    _run_fast(
        wc,
        dx0,
        dxn0,
        d_nbr_disp,
        dpos_acc,
        x0,
        occ,
        h_pre,
        p2_pre,
        node_pre,
        pos,
        cell,
        amask,
        sid,
        group_mask,
        nbr_disp,
        nbr_dist,
        nbr_col,
        w_mom0,
        w_occ0,
        w_mom1,
        w_occ1,
        w_post1,
        w_post2,
        g_disp,
        w_node,
        g_node,
        g_in0,
        rbf_centers,
        rbf_widths,
        env_params,
        eps,
        far,
        dpos,
        virial,
        forces,
        stress,
        P,
        N,
        C,
        M,
        D,
        S,
    )


WF_SWF = 2
FAST_S1 = 0 or None
MU_ON = True
G3_REMAP_SLAB = True
SKIPPAD = True
SLAB_BPRE = 0
FAST_S2 = 0 or None
FAST_S3 = 0 or None
G3_LITE_ALL = False
G3_LITE_MOLS = True


class _WPrep:
    def __init__(self, dev, D):
        bf = torch.bfloat16
        self.wn3 = torch.zeros(3 * D * D, dtype=bf, device=dev)
        self.w23 = torch.zeros(3 * D * H2, dtype=bf, device=dev)
        self.w13 = torch.zeros(64, dtype=bf, device=dev)
        self.wro3 = torch.zeros(3 * HD * NRO, dtype=bf, device=dev)
        self.wfp = torch.zeros(WF_SWF * H2 * NRO, dtype=torch.float32, device=dev)
        self.wf3 = torch.zeros(3 * H2 * NRO, dtype=bf, device=dev)
        self.da = torch.zeros(128 * 3 * D, dtype=bf, device=dev)
        self.dc = torch.zeros(128 * D, dtype=torch.float32, device=dev)
        self.dz = torch.zeros(64, dtype=torch.float32, device=dev)
        self.di = torch.zeros(64, dtype=torch.int32, device=dev)
        self.rtab = torch.zeros(EQ_OFF + G, dtype=torch.float32, device=dev)
        self.d64 = torch.zeros(1, dtype=torch.float64, device=dev)
        self.key = None
        self.refs = None


_WPC = {}


def _forget_wprep(wkey):
    """A weakref callback: the preparation of one weight set dies with its weights."""

    def forget(_ref):
        wc = _WPC.get(wkey)
        if wc is not None and wc.refs is not None and any(r() is None for r in wc.refs):
            del _WPC[wkey]

    return forget


def _wprep(w_node, w_post2, w_post1, w_occ0, w_mom0, w_occ1, w_mom1, rbf_centers, rbf_widths, D):
    ws_ = (w_node, w_post2, w_post1, w_occ0, w_mom0, w_occ1, w_mom1, rbf_centers, rbf_widths)
    dev = w_node.device
    wkey = (dev, D, tuple(id(w) for w in ws_))
    wc = _WPC.get(wkey)
    key = tuple(int(w._version) for w in ws_)
    if (
        wc is not None
        and wc.refs is not None
        and all(r() is b for r, b in zip(wc.refs, ws_))
        and wc.key == key
    ):
        return wc
    if wc is None:
        while len(_WPC) >= 8:
            _retired.append(_WPC.pop(next(iter(_WPC))))
        wc = _WPC[wkey] = _WPrep(dev, D)

    def v(t):
        return t.reshape(-1)

    KBK = TC_TILER[2]
    kinds = (0, 1, 3)
    nsp = _wsplit_ctas(D, True, 2, True, True, kinds)
    dz = wc.dz
    _rtab_fn()(v(rbf_centers), v(rbf_widths), wc.rtab)
    _rows1_fn(D, True, False, True, kinds, False)(
        dz,
        dz,
        dz,
        dz,
        dz,
        dz,
        wc.di,
        wc.da,
        dz,
        dz,
        v(w_node),
        v(w_post2),
        v(w_post1),
        v(w_occ0),
        v(w_mom0),
        v(w_occ1),
        v(w_mom1),
        wc.wn3,
        wc.w23,
        wc.w13,
        wc.wro3,
        dz,
        dz,
        dz,
        dz,
        wc.d64,
        0,
        0,
        1e-6,
        nsp,
    )
    mtf, ntf = H2 // 128, NRO // 128
    wfx = (w_post1, wc.wro3.view(3 * HD, NRO).t(), wc.wfp.view(WF_SWF * H2, NRO))
    wfs = (mtf, (HD // KBK) // WF_SWF, H8 // KBK, HD // KBK, HD // KBK)
    kt = D // KBK
    _tcw_fn(3 * D, D, D, 0, False, True, True, H8, 3 * HD, NRO, H2)(
        wc.da.view(128, 3 * D),
        wc.wn3.view(3 * D, D).t(),
        wc.dc.view(128, D),
        *wfx,
        0,
        1,
        D // 128,
        kt,
        kt,
        kt,
        *wfs,
        mtf * ntf * WF_SWF,
    )
    _dhp_fn(1, True)(dz, dz, wc.da, v(wc.wfp), v(wc.wf3), 0, 128, WF_SWF)
    forget = _forget_wprep(wkey)
    wc.refs = tuple(weakref.ref(w, forget) for w in ws_)
    wc.key = key
    return wc


LIST1_P1 = True
LIST1_MMIN = 768
LIST_MINB_BATCHED = 5


def _bal_split(tiles, kt, smax):
    nck = kt // KB_PER_CHUNK
    best, bc = 1, nck
    for S in range(1, min(smax, nck) + 1):
        if tiles * S <= NUM_SMS and -(-nck // S) < bc:
            best, bc = S, -(-nck // S)
    return best


_ARENA = {}
_retired = []


def _grow(name, shape, dtype, dev):
    """A ``shape`` view of the (name, device) buffer, grown to a power of two when it is too small (the old one retired, never freed here)."""
    numel = 1
    for s in shape:
        numel *= int(s)
    key = (name, str(dev))
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev)
        _ARENA[key] = buf
    return buf[:numel].view(*shape)


class _WSFast:
    """The call's row workspaces: views of one grow-only buffer per (name, device) shared by every shape, taken per call."""

    def __init__(self, dev, M, D, S, MP, s1, s2, s3):
        f32, bf = torch.float32, torch.bfloat16
        self.P1 = _grow("P1", (s1 * MP * D,), f32, dev)
        self.P2 = _grow("P2", (s2 * MP * H2,), f32, dev)
        self.P3 = _grow("P3", (s3 * MP * NRO,), f32, dev)
        self.dnp = _grow("dnp", (M * 3 * D,), bf, dev)
        self.dp2 = _grow("dp2", (M * 3 * D,), bf, dev)
        self.dhp3 = _grow("dhp3", (M * 3 * H2,), bf, dev)
        self.dposw = _grow("dposw", (M * 3,), f32, dev)
        self.vrow = _grow("vrow", (M * 6,), f32, dev)
        self.vacc = _grow("vacc", (S * 6,), torch.float64, dev)
        self.ro = _grow("ro", (M * NRO,), f32, dev)
        self.ddnf = _grow("ddnf", (M * D,), f32, dev)


def _plan(P, N, C, D, S, own=False, wide=False):
    """The HOST route of one call of ``_run_fast`` (pure Python over the shapes and this module's constants: no tensor, no device read): every split / tile / route flag the launches read."""
    M = P * N
    KBK = TC_TILER[2]
    mt = -(-M // 128)
    MP = mt * 128
    kt = D // KBK
    kt3 = H2 // KBK
    nt1 = D // 128
    nt2 = H2 // 128
    nt3 = NRO // 128
    alt = P == 1 and 1536 <= M < 2048 and D <= 1280 and C <= 128
    m1 = m2 = m3 = False
    s1, m1 = (FAST_S1, False) if FAST_S1 else _mu_plan(mt * nt1, kt, 16)
    s2_fast8 = D <= 1024 and M <= 256 and (M > 128 or (D == 1024 and C < 128))
    if s2_fast8 and kt % 8 == 0:
        s2 = 8
    else:
        s2, m2 = (FAST_S2, False) if FAST_S2 else _mu_plan(mt * nt2, kt, 16)
    g3lite = C >= 128 or G3_LITE_ALL or (G3_LITE_MOLS and mt == 1)
    s3, m3 = (FAST_S3, False) if FAST_S3 else _mu_plan(mt * nt3, kt3, 8)
    if alt and C >= 128 and s3 == 1 and mt * nt3 * 2 <= 2 * NUM_SMS:
        s3, m3 = 2, False
    g3r = G3_REMAP_SLAB and P > 1 and M <= 1536 and not m3
    u1 = (kt // KB_PER_CHUNK) % s1 != 0
    u2 = (kt // KB_PER_CHUNK) % s2 != 0
    u3 = (kt3 // KB_PER_CHUNK) % s3 != 0
    mtp = -(-M // 256)
    rg = 1
    list_nw = 4 if P == 1 and M <= 256 and C >= 128 else LW
    if P > 1 and M <= 1536:
        list_nw = 4
    if LIST1_P1 and P == 1 and M >= LIST1_MMIN:
        list_nw = 4
    nlist = M
    lpf = nlist <= NUM_SMS != 0
    minb = (
        LIST_MINB_BATCHED
        if (P > 1 and M <= 1536 and nlist > 2 * NUM_SMS and list_nw == 4)
        else _list_minb(nlist)
    )
    if LIST1_P1 and P == 1 and M >= LIST1_MMIN:
        minb = 2 * LIST_MINB
    return {k: v for k, v in locals().items() if not k.startswith("_")}


_PLANC: dict = {}


def _route(P, N, C, D, S, own=False, wide=False):
    key = (P, N, C, D, S, own, wide)
    r = _PLANC.get(key)
    if r is None:
        if len(_PLANC) >= 256:
            _PLANC.pop(next(iter(_PLANC)))
        r = _PLANC[key] = _plan(P, N, C, D, S, own, wide)
    return r


def route_name(r):
    """A short name of the route of ``_plan``'s result."""
    if r["own"]:
        return "own_small"
    g = [k for k in ("g3lite", "g3r", "m1", "m2", "m3", "alt") if r[k]]
    tail = f"list_rg{r['rg']}_nw{r['list_nw']}"
    return "+".join(["staged", *g, tail])


def _run_fast(
    wc,
    dx0,
    dxn0,
    d_nbr_disp,
    dpos_acc,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    pos,
    cell,
    amask,
    sid,
    group_mask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    far,
    dpos,
    virial,
    forces,
    stress,
    P,
    N,
    C,
    M,
    D,
    S,
    own=False,
    dcol=None,
):
    def v(t):
        return t.reshape(-1)

    gmv = v(group_mask)
    r = _route(P, N, C, D, S, own, _wide_on())
    (
        KBK,
        mt,
        MP,
        kt,
        kt3,
        nt1,
        nt2,
        nt3,
        alt,
        m1,
        m2,
        m3,
        g3r,
        u1,
        u2,
        u3,
        mtp,
        rg,
        list_nw,
        nlist,
        lpf,
        minb,
        s1,
        s2,
        s3,
    ) = (
        r[k]
        for k in (
            "KBK",
            "mt",
            "MP",
            "kt",
            "kt3",
            "nt1",
            "nt2",
            "nt3",
            "alt",
            "m1",
            "m2",
            "m3",
            "g3r",
            "u1",
            "u2",
            "u3",
            "mtp",
            "rg",
            "list_nw",
            "nlist",
            "lpf",
            "minb",
            "s1",
            "s2",
            "s3",
        )
    )
    ws = _WSFast(x0.device, M, D, S, MP, s1, s2, s3)
    dposw = ws.dposw
    bd = wc.da
    _rows1_fn(D, True, False, False, (), False, False, SKIPPAD and (P > 1 or D <= 768), not own)(
        v(dx0),
        v(dxn0),
        v(x0),
        v(node_pre),
        g_in0,
        g_node,
        v(amask),
        ws.dnp,
        dposw,
        ws.vrow,
        v(w_node),
        v(w_post2),
        v(w_post1),
        v(w_occ0),
        v(w_mom0),
        v(w_occ1),
        v(w_mom1),
        bd,
        bd,
        bd,
        bd,
        ws.dposw,
        v(virial),
        v(forces),
        v(stress),
        ws.vacc,
        M,
        S * 9,
        eps,
        M,
    )
    n0 = mt * nt1 * s1
    a1, b1, p1v = ws.dnp.view(M, 3 * D), wc.wn3.view(3 * D, D).t(), ws.P1.view(s1 * MP, D)
    if m1:
        nu = mt * nt1 * s1
        _tcm_fn(3 * D, 3 * D, D)(a1, b1, p1v, mt, nt1, s1, kt, nu, min(nu, NUM_SMS), gmv, M)
    else:
        _tc_fn(3 * D, 3 * D, D, False, UNEV=u1, BPRE=SLAB_BPRE != 0)(
            a1,
            b1,
            p1v,
            a1,
            b1,
            p1v,
            n0,
            mt,
            nt1,
            s1 if u1 else kt // s1,
            kt,
            kt,
            1,
            2,
            1,
            1,
            0,
            n0,
            gmv,
            M,
        )
    _rows2_fn(D, s1, True, False, False, (), SKIPPAD=SKIPPAD and (P > 1 or D <= 768))(
        ws.P1,
        v(p2_pre),
        g_disp,
        v(amask),
        ws.dp2,
        v(w_post2),
        v(w_post1),
        v(w_occ0),
        v(w_mom0),
        v(w_occ1),
        v(w_mom1),
        bd,
        bd,
        bd,
        M,
        eps,
        MP,
        0,
        0,
        D // 4,
    )
    n0 = mt * nt2 * s2
    a2, b2 = ws.dp2.view(M, 3 * D), wc.w23.view(3 * D, H2).t()
    n3 = mt * nt3 * s3
    a3, b3, p3v = ws.dhp3.view(M, 3 * H2), wc.wf3.view(3 * H2, NRO).t(), ws.P3.view(s3 * MP, NRO)
    p2v = ws.P2.view(s2 * MP, H2)
    if m2:
        nu = mt * nt2 * s2
        _tcm_fn(3 * D, 3 * D, H2)(a2, b2, p2v, mt, nt2, s2, kt, nu, min(nu, NUM_SMS), gmv, M)
    else:
        _tc_fn(3 * D, 3 * D, H2, False, UNEV=u2, BPRE=SLAB_BPRE != 0)(
            a2,
            b2,
            p2v,
            a2,
            b2,
            p2v,
            n0,
            mt,
            nt2,
            s2 if u2 else kt // s2,
            kt,
            kt,
            1,
            2,
            1,
            1,
            0,
            n0,
            gmv,
            M,
        )
    _dhp_fn(s2, False)(ws.P2, v(h_pre), ws.dhp3, wc.wfp, wc.wf3, M, MP, 1)
    if m3:
        nu = mt * nt3 * s3
        _tcm_fn(3 * H2, 3 * H2, NRO, True)(
            a3, b3, p3v, mt, nt3, s3, kt3, nu, min(nu, NUM_SMS), gmv, M
        )
    else:
        u3 = u3 or g3r
        _tc_fn(3 * H2, 3 * H2, NRO, False, SKIP1=True, UNEV=u3, REMAP=g3r, BPRE=SLAB_BPRE != 0)(
            a3,
            b3,
            p3v,
            a3,
            b3,
            p3v,
            n3,
            mt,
            nt3,
            s3 if u3 else kt3 // s3,
            kt3,
            kt3,
            1,
            2,
            1,
            1,
            0,
            n3,
            gmv,
            M,
        )
    if own:
        nlo = M
        _list_fn(
            s3,
            1,
            False,
            2 * LIST_MINB if nlo > 2 * NUM_SMS else _list_minb(nlo),
            4,
            True,
            False,
            False,
            nlo > NUM_SMS,
            False,
            True,
            True,
        )(
            ws.P3,
            v(occ),
            v(d_nbr_disp),
            v(dpos_acc),
            v(nbr_disp),
            v(nbr_dist),
            v(nbr_col),
            v(pos),
            v(cell),
            v(amask),
            v(sid),
            v(group_mask),
            v(rbf_centers),
            v(rbf_widths),
            wc.rtab,
            v(env_params),
            v(dpos),
            ws.vrow,
            ws.vacc,
            v(virial),
            dcol,
            v(stress),
            M,
            N,
            C,
            MP,
            S * 6,
            far,
            NRO,
        )
        if S == 1:
            _vfin1_fn()(ws.vrow, ws.vacc, v(dpos), v(forces), M)
        else:
            _vfin_fn()(ws.vrow, v(amask), v(sid), ws.vacc, v(dpos), v(forces), M)
        _virial_fn()(ws.vacc, v(virial), v(cell), v(stress), S)
        return
    _list_fn(
        s3,
        rg,
        lpf and not _wide_on(),
        minb,
        list_nw,
        True,
        g3r,
        C > 256,
        nlist > NUM_SMS,
        SINGLE_CHUNK=P == 1 and 1024 < M <= 2048 and C <= 32 * list_nw,
        WIDE=_wide_on(),
    )(
        ws.P3,
        v(occ),
        v(d_nbr_disp),
        v(dpos_acc),
        v(nbr_disp),
        v(nbr_dist),
        v(nbr_col),
        v(pos),
        v(cell),
        v(amask),
        v(sid),
        v(group_mask),
        v(rbf_centers),
        v(rbf_widths),
        wc.rtab,
        v(env_params),
        dposw,
        ws.vrow,
        ws.vacc,
        v(virial),
        v(forces),
        v(stress),
        M,
        N,
        C,
        MP,
        S * 6,
        far,
        NRO,
    )
    _final_fn()(
        ws.dposw,
        ws.vrow,
        v(pos),
        v(amask),
        v(sid),
        v(dpos),
        v(forces),
        v(cell),
        v(stress),
        ws.vacc,
        M,
    )
    _virial_fn()(ws.vacc, v(virial), v(cell), v(stress), S)


_IN_NAMES = (
    "dx0",
    "dxn0",
    "d_nbr_disp",
    "dpos_acc",
    "x0",
    "occ",
    "h_pre",
    "p2_pre",
    "node_pre",
    "pos",
    "cell",
    "amask",
    "sid",
    "group_mask",
    "nbr_disp",
    "nbr_dist",
    "nbr_col",
)


def _flat_in(name, t, key):
    """A flat (1-D) view of input ``t`` when it is contiguous and 16-B aligned; else a CuTe gather into a workspace cached per shape class (rewritten on every call)."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t.reshape(-1)
    if t.dim() > 4:
        raise ValueError(f"{name}: non-contiguous input with more than 4 dims")
    dst = _grow("g_" + name, (t.numel(),), t.dtype, t.device)
    sh = [1] * (4 - t.dim()) + list(t.shape)
    st = [0] * (4 - t.dim()) + list(t.stride())
    span = 1 + sum((a - 1) * b for a, b in zip(sh, st))
    src = torch.as_strided(t, (span,), (1,), t.storage_offset())
    n = t.numel()
    dt = {torch.float32: Float32, torch.int32: Int32}[t.dtype]
    _gather_fn(dt)(
        src,
        dst,
        n,
        sh[1],
        sh[2],
        sh[3],
        st[0],
        st[1],
        st[2],
        st[3],
        max(1, min(-(-n // FT), 8 * NUM_SMS)),
    )
    return dst


def run_owned(
    dx0,
    dxn0,
    d_nbr_disp,
    dpos_acc,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    pos,
    cell,
    amask,
    sid,
    group_mask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    tile_rowptr,
    tile_cols,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    list_cutoff,
    dpos,
    virial,
    forces,
    stress,
    dpos_col,
):
    """Owned-row mode (P = 1): both groups over the image list, columns (local ids in [0, NC)) scattered to dpos_col, rows to dpos (direct + row sum), the virial without a column term."""
    P, N, C = (int(s_) for s_ in nbr_dist.shape)
    M = P * N
    D = int(x0.shape[1])
    S = int(cell.shape[0])
    NC = int(dpos_col.shape[0])
    eps = float(eps)
    far = 2.0 * float(list_cutoff)
    key = (M, NC, C, D)
    ins = [
        _flat_in(nm, t, key).view(t.shape)
        for nm, t in zip(
            _IN_NAMES,
            (
                dx0,
                dxn0,
                d_nbr_disp,
                dpos_acc,
                x0,
                occ,
                h_pre,
                p2_pre,
                node_pre,
                pos,
                cell,
                amask,
                sid,
                group_mask,
                nbr_disp,
                nbr_dist,
                nbr_col,
            ),
        )
    ]
    (
        dx0,
        dxn0,
        d_nbr_disp,
        dpos_acc,
        x0,
        occ,
        h_pre,
        p2_pre,
        node_pre,
        pos,
        cell,
        amask,
        sid,
        group_mask,
        nbr_disp,
        nbr_dist,
        nbr_col,
    ) = ins
    wc = _wprep(
        w_node, w_post2, w_post1, w_occ0, w_mom0, w_occ1, w_mom1, rbf_centers, rbf_widths, D
    )
    _ZC[0] = (dpos_col.reshape(-1), NC * 3)
    try:
        _run_fast(
            wc,
            dx0,
            dxn0,
            d_nbr_disp,
            dpos_acc,
            x0,
            occ,
            h_pre,
            p2_pre,
            node_pre,
            pos,
            cell,
            amask,
            sid,
            group_mask,
            nbr_disp,
            nbr_dist,
            nbr_col,
            w_mom0,
            w_occ0,
            w_mom1,
            w_occ1,
            w_post1,
            w_post2,
            g_disp,
            w_node,
            g_node,
            g_in0,
            rbf_centers,
            rbf_widths,
            env_params,
            eps,
            far,
            dpos,
            virial,
            forces,
            stress,
            P,
            N,
            C,
            M,
            D,
            S,
            own=True,
            dcol=dpos_col.reshape(-1),
        )
    finally:
        _ZC[0] = None
