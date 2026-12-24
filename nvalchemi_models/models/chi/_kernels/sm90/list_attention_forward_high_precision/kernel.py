# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (sm_90a) reach list-attention FORWARD, CuTe DSL, fp32-class arithmetic."""

import struct

import cuda.bindings.driver as cuda
import cutlass
import list_fwd_six_term_dense as _dense_tc  # noqa: E402
import torch
from cutlass import cute
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims

F32 = cutlass.Float32
I32 = cutlass.Int32

LW = 2
NB = 64
DH = 128
CD = 24
NCH = 19
QC = 128
SP = 48
SPG = 33
GS = 68

GATE_KNEE = 9.0
GATE_CAP = 10.0
CAP_KNEE = 8.0
CAP_W = 2.0
HARD = -1.0e4
NEG = -1.0e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@cute.jit
def _fmax(a, b):
    return a if a > b else b


@cute.jit
def _sel(c, a, b):
    return a if c else b


@cute.jit
def _fexp(x):
    return cute.math.exp2(x * LOG2E, fastmath=True)


@cute.jit
def _flog(x):
    return cute.math.log2(x, fastmath=True) * LN2


@cute.jit
def _tanh_pos(y):
    return 1.0 - 2.0 * cute.arch.rcp_approx(_fexp(2.0 * y) + 1.0)


@cute.jit
def _envelope(d, c, alpha, beta, rc):
    x = d * rc
    xm = _fmax(x, F32(1e-30))
    pa = cute.math.exp2(alpha * cute.math.log2(xm, fastmath=True), fastmath=True)
    base = _fmax(1.0 - pa, F32(0.0))
    env = cute.math.exp2(beta * cute.math.log2(base, fastmath=True), fastmath=True)
    return env if x < 1.0 else F32(0.0)


@cute.jit
def _taper(d, c, rdelta):
    u = (d - c) * rdelta + 1.0
    u = _fmax(u, F32(0.0))
    u = u if u < 1.0 else F32(1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


@cute.jit
def _soft_sat(s):
    a = s if s >= 0.0 else -s
    w = GATE_CAP - GATE_KNEE
    mag = GATE_KNEE + w * _tanh_pos((a - GATE_KNEE) * (1.0 / w))
    sat = mag if s > 0.0 else -mag
    return s if a <= GATE_KNEE else sat


@cute.jit
def _cap(x):
    a = x if x >= 0.0 else -x
    mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
    sat = mag if x > 0.0 else -mag
    return x if a <= CAP_KNEE else sat


@cute.jit
def _cap_lazy(x):
    a = x if x >= 0.0 else -x
    out = x
    if a > CAP_KNEE:
        mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
        out = mag if x > 0.0 else -mag
    return out


@cute.jit
def _ld4(row, d4):
    frag = cute.make_rmem_tensor((4,), F32)
    cute.autovec_copy(cute.local_tile(row, (4,), (d4,)), frag)
    return frag


@cute.jit
def _st4(row, d4, v0, v1, v2, v3):
    frag = cute.make_rmem_tensor((4,), F32)
    frag[0] = v0
    frag[1] = v1
    frag[2] = v2
    frag[3] = v3
    cute.autovec_copy(frag, cute.local_tile(row, (4,), (d4,)))


@cute.jit
def _cp4(row, d4, addr, valid):
    """Issue one predicated 16-byte global-to-shared cp.async."""
    dst = cute.local_tile(row, (4,), (d4,))
    src = cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16)
    nbytes = I32(16) if valid else I32(0)
    prims.cp_async_shared_global(dst.iterator, src, 16, _LCM.CA, cp_size=nbytes)


@cute.jit
def _ldg4(base, off):
    ptr = cute.make_ptr(F32, base + off * 4, cute.AddressSpace.gmem, assumed_align=16)
    src = cute.make_tensor(ptr, cute.make_layout((4,), stride=(1,)))
    frag = cute.make_rmem_tensor((4,), F32)
    cute.autovec_copy(src, frag)
    return (frag[0], frag[1], frag[2], frag[3])


@cute.jit
def _ldg4a(addr):
    ptr = cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16)
    src = cute.make_tensor(ptr, cute.make_layout((4,), stride=(1,)))
    frag = cute.make_rmem_tensor((4,), F32)
    cute.autovec_copy(src, frag)
    return (frag[0], frag[1], frag[2], frag[3])


@cute.jit
def _gat(base, j, sb, COL_STRIDES_I32: cutlass.Constexpr):
    if cutlass.const_expr(COL_STRIDES_I32):
        return base + cute.arch.mul_wide(I32(j), I32(sb))
    else:
        return base + cutlass.Int64(j) * cutlass.Int64(sb)


@cute.jit
def _stg4(base, off, v0, v1, v2, v3):
    ptr = cute.make_ptr(F32, base + off * 4, cute.AddressSpace.gmem, assumed_align=16)
    dst = cute.make_tensor(ptr, cute.make_layout((4,), stride=(1,)))
    frag = cute.make_rmem_tensor((4,), F32)
    frag[0] = v0
    frag[1] = v1
    frag[2] = v2
    frag[3] = v3
    cute.autovec_copy(frag, dst)


@cute.jit
def _gate_basis(d, dx, dy, dz, cens, inv_hw):
    rdm = cute.arch.rcp_approx(_fmax(d, F32(1e-6)))
    ux = (0.0 - dx) * rdm
    uy = (0.0 - dy) * rdm
    uz = (0.0 - dz) * rdm
    x2 = ux * ux
    y2 = uy * uy
    z2 = uz * uz
    sh = (
        F32(1.0),
        ux,
        uy,
        uz,
        ux * uy,
        uy * uz,
        2.0 * z2 - x2 - y2,
        ux * uz,
        x2 - y2,
        uy * (3.0 * x2 - y2),
        ux * uy * uz,
        uy * (4.0 * z2 - x2 - y2),
        uz * (2.0 * z2 - 3.0 * x2 - 3.0 * y2),
        ux * (4.0 * z2 - x2 - y2),
        uz * (x2 - y2),
        ux * (x2 - 3.0 * y2),
    )
    shells = []
    for r in cutlass.range_constexpr(4):
        zr = (d - cens[r]) * inv_hw
        shells.append(_fexp(-0.5 * zr * zr))
    return sh, tuple(shells)


@cute.jit
def _monos(dx, dy, dz, cubic):
    vx = 0.0 - dx
    vy = 0.0 - dy
    vz = 0.0 - dz
    return (
        vx,
        vy,
        vz,
        vx * vx,
        vy * vy,
        vz * vz,
        vx * vy,
        vx * vz,
        vy * vz,
        vx * vx * vx * cubic,
        vy * vy * vy * cubic,
        vz * vz * vz * cubic,
        vx * vx * vy * cubic,
        vx * vx * vz * cubic,
        vy * vy * vx * cubic,
        vy * vy * vz * cubic,
        vz * vz * vx * cubic,
        vz * vz * vy * cubic,
        vx * vy * vz * cubic,
    )


@cute.jit
def _treduce19(vals19, lane):
    vals = []
    for f in cutlass.range_constexpr(32):
        if cutlass.const_expr(f < NCH):
            vals.append(vals19[f])
        else:
            vals.append(F32(0.0))
    for stp in cutlass.range_constexpr(5):
        width = 16 >> stp
        bset = ((lane >> (4 - stp)) & 1) != 0
        nv = []
        for t2 in cutlass.range_constexpr(width):
            snd = _sel(bset, vals[t2], vals[t2 + width])
            kp = _sel(bset, vals[t2 + width], vals[t2])
            nv.append(kp + cute.arch.shuffle_sync_bfly(snd, width))
        vals = nv
    return vals[0]


@cute.jit
def _list_batch(
    cur, kb, k1, q4, b4, b3, ug, lane, scale, m_ref, sTt, sX, sE, s_run, o0, o1, o2, o3
):
    """Consume one four-pair list batch; inline so the outer loop can peel its final prefetch."""
    xs = []
    for u in cutlass.range_constexpr(4):
        xs.append(  # noqa: PERF401
            q4[0] * cur[8 * u]
            + q4[1] * cur[8 * u + 1]
            + q4[2] * cur[8 * u + 2]  # noqa: PERF401
            + q4[3] * cur[8 * u + 3]
        )
    r0 = cute.arch.shuffle_sync_bfly(_sel(b4, xs[0], xs[2]), 16)
    r1 = cute.arch.shuffle_sync_bfly(_sel(b4, xs[1], xs[3]), 16)
    y0 = _sel(b4, xs[2], xs[0]) + r0
    y1 = _sel(b4, xs[3], xs[1]) + r1
    rr2 = cute.arch.shuffle_sync_bfly(_sel(b3, y0, y1), 8)
    xz = _sel(b3, y1, y0) + rr2
    xz = xz + cute.arch.shuffle_sync_bfly(xz, 4)
    xz = xz + cute.arch.shuffle_sync_bfly(xz, 2)
    xz = xz + cute.arch.shuffle_sync_bfly(xz, 1)
    kk = kb + ug
    z = sTt[kk] * _cap_lazy(xz * scale) + sX[kk]
    e = _fexp(z - m_ref)
    e = e if kk < k1 else F32(0.0)
    if (lane & 7) == 0:
        sE[kk] = e
    es0 = cute.arch.shuffle_sync(e, 0)
    es1 = cute.arch.shuffle_sync(e, 8)
    es2 = cute.arch.shuffle_sync(e, 16)
    es3 = cute.arch.shuffle_sync(e, 24)
    s_run = s_run + ((es0 + es1) + (es2 + es3))
    o0 = o0 + es0 * cur[4] + es1 * cur[12] + es2 * cur[20] + es3 * cur[28]
    o1 = o1 + es0 * cur[5] + es1 * cur[13] + es2 * cur[21] + es3 * cur[29]
    o2 = o2 + es0 * cur[6] + es1 * cur[14] + es2 * cur[22] + es3 * cur[30]
    o3 = o3 + es0 * cur[7] + es1 * cur[15] + es2 * cur[23] + es3 * cur[31]
    return s_run, o0, o1, o2, o3


@cute.jit
def _list_batch_singleton(
    cur,
    kb,
    k1,
    q4,
    b4,
    b3,
    ug,
    lane,
    pid,
    t_slot,
    logw_slot,
    scale,
    m_ref,
    m0,
    s_run,
    o0,
    o1,
    o2,
    o3,
):
    """Consume four proven one-image pairs without shared scalar staging."""
    xs = []
    for u in cutlass.range_constexpr(4):
        xs.append(  # noqa: PERF401
            q4[0] * cur[8 * u]
            + q4[1] * cur[8 * u + 1]
            + q4[2] * cur[8 * u + 2]  # noqa: PERF401
            + q4[3] * cur[8 * u + 3]
        )
    r0 = cute.arch.shuffle_sync_bfly(_sel(b4, xs[0], xs[2]), 16)
    r1 = cute.arch.shuffle_sync_bfly(_sel(b4, xs[1], xs[3]), 16)
    y0 = _sel(b4, xs[2], xs[0]) + r0
    y1 = _sel(b4, xs[3], xs[1]) + r1
    rr2 = cute.arch.shuffle_sync_bfly(_sel(b3, y0, y1), 8)
    xz = _sel(b3, y1, y0) + rr2
    xz = xz + cute.arch.shuffle_sync_bfly(xz, 4)
    xz = xz + cute.arch.shuffle_sync_bfly(xz, 2)
    xz = xz + cute.arch.shuffle_sync_bfly(xz, 1)
    kk = kb + ug
    src = kk - 1
    tt = cute.arch.shuffle_sync(t_slot, src)
    xx = _fmax(cute.arch.shuffle_sync(logw_slot, src), m0)
    e = _fexp(tt * _cap_lazy(xz * scale) + xx - m_ref)
    e = e if kk < k1 else F32(0.0)
    es0 = cute.arch.shuffle_sync(e, 0)
    es1 = cute.arch.shuffle_sync(e, 8)
    es2 = cute.arch.shuffle_sync(e, 16)
    es3 = cute.arch.shuffle_sync(e, 24)
    s_run = s_run + ((es0 + es1) + (es2 + es3))
    o0 = o0 + es0 * cur[4] + es1 * cur[12] + es2 * cur[20] + es3 * cur[28]
    o1 = o1 + es0 * cur[5] + es1 * cur[13] + es2 * cur[21] + es3 * cur[29]
    o2 = o2 + es0 * cur[6] + es1 * cur[14] + es2 * cur[22] + es3 * cur[30]
    o3 = o3 + es0 * cur[7] + es1 * cur[15] + es2 * cur[23] + es3 * cur[31]
    e_slot = F32(0.0)
    e_slot = es0 if pid == kb else e_slot
    e_slot = es1 if pid == kb + 1 else e_slot
    e_slot = es2 if pid == kb + 2 else e_slot
    e_slot = es3 if pid == kb + 3 else e_slot
    return s_run, o0, o1, o2, o3, e_slot


@cute.kernel
def _list_kernel(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mdisp: cute.Tensor,
    mdist: cute.Tensor,
    mcol: cute.Tensor,
    mgq: cute.Tensor,
    mgk: cute.Tensor,
    mprm: cute.Tensor,
    mhm: cute.Tensor,
    mo: cute.Tensor,
    mD: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    far: F32,
    inv_hw: F32,
    cen0: F32,
    cen1: F32,
    cen2: F32,
    cen3: F32,
    cubic: F32,
    HL: cutlass.Constexpr,
    HOIST: cutlass.Constexpr,
    DIRECT: cutlass.Constexpr,
    LWC: cutlass.Constexpr,
    COL_STRIDES_I32: cutlass.Constexpr,
    KB2: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bxh, p, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    h = bxh % HL
    bx = bxh // HL
    warp = tidx // 32
    lane = tidx % 32
    NR = mq.shape[2]
    C = mdist.shape[2]
    i = bx * LWC + warp

    smem = cutlass.utils.SmemAllocator()
    sGa = smem.allocate_tensor(F32, cute.make_layout((NB, SPG, LWC), stride=(1, GS, GS * SPG)), 16)
    sGqa = smem.allocate_tensor(F32, cute.make_layout((NB, LWC), stride=(1, NB)), 16)
    SPX = 64 if KB2 else SP
    sCola = smem.allocate_tensor(I32, cute.make_layout((SPX, LWC), stride=(1, SPX)), 16)
    sDena = smem.allocate_tensor(F32, cute.make_layout((SPX, LWC), stride=(1, SPX)), 16)
    sTta = smem.allocate_tensor(F32, cute.make_layout((SPX, LWC), stride=(1, SPX)), 16)
    sXa = smem.allocate_tensor(F32, cute.make_layout((SPX, LWC), stride=(1, SPX)), 16)
    sEa = smem.allocate_tensor(F32, cute.make_layout((SPX, LWC), stride=(1, SPX)), 16)
    sWfa = smem.allocate_tensor(F32, cute.make_layout((QC, 5, LWC), stride=(1, QC, QC * 5)), 16)
    sWia = smem.allocate_tensor(I32, cute.make_layout((QC, LWC), stride=(1, QC)), 16)

    if i < NR:
        hmv = mhm[p, i, h]
        sCol = sCola[(None, warp)]
        sDen = sDena[(None, warp)]
        sTt = sTta[(None, warp)]
        sX = sXa[(None, warp)]
        sE = sEa[(None, warp)]
        for rr in cutlass.range_constexpr((SPX + 31) // 32):
            if lane + 32 * rr < SPX:
                sCol[lane + 32 * rr] = I32(0)
                sDen[lane + 32 * rr] = F32(1.0)
                sTt[lane + 32 * rr] = F32(0.0)
                sX[lane + 32 * rr] = F32(0.0)
                sE[lane + 32 * rr] = F32(0.0)
        drow = mdist[(p, i, None)]
        crow = mcol[(p, i, None)]
        prow = mdisp[(p, i, None, None)]
        dist0 = far
        if lane < C:
            dist0 = drow[lane]
        distB0 = far
        if lane + 32 < C:
            distB0 = drow[lane + 32]
        if cutlass.const_expr(not HOIST):
            pr4 = _ldg4(mprm.iterator.toint(), cutlass.Int64(0))
            c0 = pr4[0]
            a0 = pr4[1]
            b0 = pr4[2]
            m0 = pr4[3]
            dl0 = mprm[8]
        g16 = lane % 16
        hi16 = lane // 16
        q4 = _ldg4(
            mq.iterator.toint(),
            cutlass.Int64(p) * mq.stride[0]
            + cutlass.Int64(h) * mq.stride[1]
            + cutlass.Int64(i) * mq.stride[2]
            + 4 * lane,
        )
        gq4 = _ldg4(
            mgq.iterator.toint(),
            cutlass.Int64(p) * mgq.stride[0]
            + cutlass.Int64(i) * mgq.stride[1]
            + cutlass.Int64(h) * mgq.stride[2]
            + 4 * g16,
        )
        if cutlass.const_expr(HOIST):
            c0 = mprm[0]
            a0 = mprm[1]
            b0 = mprm[2]
            m0 = mprm[3]
            dl0 = mprm[8]
        dist0 = dist0 if hmv != 0.0 else far
        distB0 = distB0 if hmv != 0.0 else far
        anylive = cute.arch.vote_any_sync(dist0 < far)

        m_run = F32(NEG)
        s_run = F32(0.0)
        o0 = F32(0.0)
        o1 = F32(0.0)
        o2 = F32(0.0)
        o3 = F32(0.0)
        Dd = F32(0.0)
        Dl = cute.make_rmem_tensor((NCH,), F32)
        for f in cutlass.range_constexpr(NCH):
            Dl[f] = F32(0.0)
        if anylive:
            kb64 = mk.iterator.toint() + 4 * (
                cutlass.Int64(p) * mk.stride[0] + cutlass.Int64(h) * mk.stride[1] + 4 * lane
            )
            vb64 = mv.iterator.toint() + 4 * (
                cutlass.Int64(p) * mv.stride[0] + cutlass.Int64(h) * mv.stride[1] + 4 * lane
            )
            gkb64 = mgk.iterator.toint() + 4 * (
                cutlass.Int64(p) * mgk.stride[0] + cutlass.Int64(h) * mgk.stride[2] + 4 * g16
            )
            if cutlass.const_expr(COL_STRIDES_I32):
                sk2 = I32(4 * mk.stride[2])
                sv2 = I32(4 * mv.stride[2])
                sg1 = I32(4 * mgk.stride[1])
            else:
                sk2 = cutlass.Int64(4) * cutlass.Int64(mk.stride[2])
                sv2 = cutlass.Int64(4) * cutlass.Int64(mv.stride[2])
                sg1 = cutlass.Int64(4) * cutlass.Int64(mgk.stride[1])
            m_run = F32(20.0) + _fmax(m0, F32(0.0))
            rc0 = 1.0 / c0
            rdl = 1.0 / dl0

            sWf = sWfa[(None, None, warp)]
            sWi = sWia[(None, warp)]
            sGq = sGqa[(None, warp)]
            if cutlass.const_expr(not HOIST):
                if hi16 == 0:
                    _st4(sGq, g16, gq4[0], gq4[1], gq4[2], gq4[3])
            dist_n = dist0
            col_n = I32(0)
            dx_n = F32(0.0)
            dy_n = F32(0.0)
            dz_n = F32(0.0)
            if dist_n < far:
                col_n = crow[lane]
                dx_n = prow[lane, 0]
                dy_n = prow[lane, 1]
                dz_n = prow[lane, 2]
            distB_n = distB0
            colB_n = I32(0)
            dxB_n = F32(0.0)
            dyB_n = F32(0.0)
            dzB_n = F32(0.0)
            if distB_n < far:
                colB_n = crow[lane + 32]
                dxB_n = prow[lane + 32, 0]
                dyB_n = prow[lane + 32, 1]
                dzB_n = prow[lane + 32, 2]
            McD = F32(0.0)
            op_col = I32(-1)
            op_den = F32(0.0)
            op_T = F32(-1.0)
            fp = I32(0)
            qh = I32(0)
            qn = I32(0)
            ex = I32(0)
            go = I32(1)
            one = I32(1)
            lt = (one << lane) - one
            le = lt | (one << lane)
            ug = (lane >> 3) & 3
            b4 = ((lane >> 4) & 1) != 0
            b3 = ((lane >> 3) & 1) != 0
            while go != 0:
                ing = qn < 32 and ex == 0
                if ing:
                    liveA = dist_n < far
                    nsA = liveA and (dist_n > 0.0)
                    dA = cute.math.sqrt(dx_n * dx_n + dy_n * dy_n + dz_n * dz_n) if nsA else dist_n
                    liveB = distB_n < far
                    nsB = liveB and (distB_n > 0.0)
                    dB = (
                        cute.math.sqrt(dxB_n * dxB_n + dyB_n * dyB_n + dzB_n * dzB_n)
                        if nsB
                        else distB_n
                    )
                    envA = F32(0.0)
                    if liveA:
                        envA = _envelope(dA, c0, a0, b0, rc0)
                    envB = F32(0.0)
                    if liveB:
                        envB = _envelope(dB, c0, a0, b0, rc0)
                    inwA = liveA and (envA > 0.0)
                    inwB = liveB and (envB > 0.0)
                    balA = cute.arch.vote_ballot_sync(inwA)
                    balB = cute.arch.vote_ballot_sync(inwB)
                    nA = I32(cute.arch.popc(balA))
                    if inwA:
                        qa = (qh + qn + I32(cute.arch.popc(balA & lt))) & (QC - 1)
                        sWf[qa, 0] = dA
                        sWf[qa, 1] = envA
                        sWf[qa, 2] = dx_n
                        sWf[qa, 3] = dy_n
                        sWf[qa, 4] = dz_n
                        sWi[qa] = col_n
                    if inwB:
                        qb = (qh + qn + nA + I32(cute.arch.popc(balB & lt))) & (QC - 1)
                        sWf[qb, 0] = dB
                        sWf[qb, 1] = envB
                        sWf[qb, 2] = dxB_n
                        sWf[qb, 3] = dyB_n
                        sWf[qb, 4] = dzB_n
                        sWi[qb] = colB_n
                    qn = qn + nA + I32(cute.arch.popc(balB))
                    ex = I32(1) if cute.arch.vote_any_sync((not liveA) or (not liveB)) else I32(0)
                    fp = fp + 64
                    dist_n = far
                    distB_n = far
                    if ex == 0:
                        if fp + lane < C:
                            dist_n = drow[fp + lane]
                        if fp + 32 + lane < C:
                            distB_n = drow[fp + 32 + lane]
                    cute.arch.sync_warp()

                full = qn > 32
                chunk_n = qn if qn < 32 else I32(32)
                inw = lane < chunk_n
                d = F32(0.0)
                env = F32(0.0)
                dx = F32(0.0)
                dy = F32(0.0)
                dz = F32(0.0)
                col = I32(-2)
                if inw:
                    qe = (qh + lane) & (QC - 1)
                    d = sWf[qe, 0]
                    env = sWf[qe, 1]
                    dx = sWf[qe, 2]
                    dy = sWf[qe, 3]
                    dz = sWf[qe, 4]
                    col = sWi[qe]
                t = _taper(d, c0, rdl)

                pc = cute.arch.shuffle_sync_up(col, 1)
                prevc = pc if lane > 0 else op_col
                is_head = inw and (prevc != col)
                hb = cute.arch.vote_ballot_sync(is_head)
                pid = I32(cute.arch.popc(hb & le))
                nh = I32(cute.arch.popc(hb))
                is_last = (ex != 0) and (not full)
                hl = I32(31) - I32(cute.arch.clz(hb))
                rewind = (not is_last) and (nh > 0) and (hl > 0)
                carry = (not is_last) and (not rewind)
                k_lo = I32(0) if op_col >= 0 else I32(1)
                k0 = k_lo
                k1 = (nh + 1) if is_last else nh
                used = hl if rewind else chunk_n

                if lane == 0:
                    sCol[0] = op_col
                if is_head:
                    sCol[pid] = col
                cute.arch.sync_warp()

                k0 = k_lo
                if cutlass.const_expr(HOIST):
                    kvl = []
                    for u in cutlass.range_constexpr(8 if KB2 else 4):
                        j0 = sCol[k0 + u]
                        kvl.extend(_ldg4a(_gat(kb64, j0, sk2, COL_STRIDES_I32)))
                        kvl.extend(_ldg4a(_gat(vb64, j0, sv2, COL_STRIDES_I32)))
                    kv0 = tuple(kvl)

                cens = (cen0, cen1, cen2, cen3)
                if cutlass.const_expr(HOIST):
                    sh_h, shells_h = _gate_basis(d, dx, dy, dz, cens, inv_hw)

                if cutlass.const_expr(HOIST):
                    GPP = 32 if KB2 else 16
                    nsb = (nh + 1 - k_lo + GPP - 1) // GPP
                    for sbk in cutlass.range(nsb):
                        jgs = []
                        for u in cutlass.range_constexpr(GPP // 2):
                            jgs.append(sCol[k_lo + sbk * GPP + 2 * u + hi16])  # noqa: PERF401
                        gv = []
                        for u in cutlass.range_constexpr(GPP // 2):
                            gv.append(_ldg4a(_gat(gkb64, jgs[u], sg1, COL_STRIDES_I32)))  # noqa: PERF401
                        for u in cutlass.range_constexpr(GPP // 2):
                            kg = k_lo + sbk * GPP + 2 * u + hi16
                            if kg <= nh:
                                _st4(
                                    sGa[(None, kg, warp)],
                                    g16,
                                    gq4[0] * gv[u][0],
                                    gq4[1] * gv[u][1],
                                    gq4[2] * gv[u][2],
                                    gq4[3] * gv[u][3],
                                )
                else:
                    nsc = (nh + 1 - k_lo + 15) // 16
                    for sbk in cutlass.range(nsc):
                        jgs = []
                        for u in cutlass.range_constexpr(8):
                            jgs.append(sCol[k_lo + sbk * 16 + 2 * u + hi16])
                        for u in cutlass.range_constexpr(8):
                            kg = k_lo + sbk * 16 + 2 * u + hi16
                            if kg <= nh:
                                _cp4(
                                    sGa[(None, kg, warp)],
                                    g16,
                                    _gat(gkb64, jgs[u], sg1, COL_STRIDES_I32),
                                    True,
                                )
                    cute.arch.cp_async_commit_group()
                if ing and dist_n < far:
                    col_n = crow[fp + lane]
                    dx_n = prow[fp + lane, 0]
                    dy_n = prow[fp + lane, 1]
                    dz_n = prow[fp + lane, 2]
                if ing and distB_n < far:
                    colB_n = crow[fp + 32 + lane]
                    dxB_n = prow[fp + 32 + lane, 0]
                    dyB_n = prow[fp + 32 + lane, 1]
                    dzB_n = prow[fp + 32 + lane, 2]
                if cutlass.const_expr(not HOIST):
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
                singleton_unit_share = (nh == chunk_n) and (not carry)
                direct_singleton = False
                if cutlass.const_expr(DIRECT):
                    direct_singleton = singleton_unit_share and (op_col < 0)

                w = F32(0.0)
                logw = F32(NEG)
                if inw:
                    if cutlass.const_expr(HOIST):
                        sh = sh_h
                        shells = shells_h
                    else:
                        sh, shells = _gate_basis(d, dx, dy, dz, cens, inv_hw)
                    s = F32(0.0)
                    grow = sGa[(None, pid, warp)]
                    for r in cutlass.range_constexpr(4):
                        shell = shells[r]
                        acc = F32(0.0)
                        for a4 in cutlass.range_constexpr(4):
                            gf = _ld4(grow, 4 * r + a4)
                            if cutlass.const_expr(not HOIST):
                                qf = _ld4(sGq, 4 * r + a4)
                                gf = (qf[0] * gf[0], qf[1] * gf[1], qf[2] * gf[2], qf[3] * gf[3])
                            for a in cutlass.range_constexpr(4):
                                acc = acc + gf[a] * sh[4 * a4 + a]
                        s = s + shell * acc
                    logw = m0 * (1.0 - env) + t * _soft_sat(s)
                    if singleton_unit_share:
                        w = F32(1.0)
                    else:
                        w = _fexp(logw)

                if not direct_singleton:
                    if nh == chunk_n:
                        if lane == 0:
                            sDen[0] = op_den
                            sTt[0] = op_T
                            if op_col >= 0:
                                sX[0] = _fmax(_flog(op_den), m0)
                        if inw:
                            sDen[pid] = w
                            sTt[pid] = t
                            sX[pid] = _fmax(logw, m0)
                        cute.arch.sync_warp()
                    else:
                        sv = w
                        tv = t if inw else F32(-1.0)
                        last_head = I32(31) - I32(cute.arch.clz(hb & le))
                        for off in cutlass.range_constexpr(5):
                            o_ = 1 << off
                            so = cute.arch.shuffle_sync_up(sv, o_)
                            to = cute.arch.shuffle_sync_up(tv, o_)
                            ok = (lane >= o_) and ((lane - o_) >= last_head)
                            sv = (sv + so) if ok else sv
                            tv = _fmax(tv, to) if ok else tv
                        pn = cute.arch.shuffle_sync_down(pid, 1)
                        seg_end = (lane == 31) or (pn != pid)
                        if lane == 0:
                            sDen[0] = op_den
                            sTt[0] = op_T
                        cute.arch.sync_warp()
                        if seg_end:
                            if pid == 0:
                                sDen[0] = op_den + sv
                                sTt[0] = _fmax(op_T, tv)
                            else:
                                sDen[pid] = sv
                                sTt[pid] = tv
                        cute.arch.sync_warp()

                if not direct_singleton:
                    if nh != chunk_n:
                        ka = k0 + lane
                        kz = k0 + 32 + lane
                        ba = _fmax(_flog(sDen[ka]), m0)
                        sX[ka] = ba
                        if lane < 4:
                            bb = _fmax(_flog(sDen[kz]), m0)
                            sX[kz] = bb
                        cute.arch.sync_warp()

                nkb = (k1 - k0 + 3) // 4
                npre = _sel(nkb > 0, nkb - 1, I32(0))
                if cutlass.const_expr(not HOIST):
                    kvl = []
                    for u in cutlass.range_constexpr(4):
                        j0 = sCol[k0 + u]
                        kvl.extend(_ldg4a(_gat(kb64, j0, sk2, COL_STRIDES_I32)))
                        kvl.extend(_ldg4a(_gat(vb64, j0, sv2, COL_STRIDES_I32)))
                    kv0 = tuple(kvl)
                e_slot = F32(0.0)
                if cutlass.const_expr(KB2):
                    n2 = (nkb + 1) // 2
                    npre2 = _sel(n2 > 0, n2 - 1, I32(0))
                    cur = kv0
                    if direct_singleton:
                        for tw in cutlass.range(npre2):
                            kb = k0 + tw * 8
                            nxl = []
                            for u in cutlass.range_constexpr(8):
                                jn = sCol[kb + 8 + u]
                                nxl.extend(_ldg4a(_gat(kb64, jn, sk2, COL_STRIDES_I32)))
                                nxl.extend(_ldg4a(_gat(vb64, jn, sv2, COL_STRIDES_I32)))
                            s_run, o0, o1, o2, o3, eb = _list_batch_singleton(
                                cur[0:32],
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                pid,
                                t,
                                logw,
                                scale,
                                m_run,
                                m0,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            e_slot = e_slot + eb
                            s_run, o0, o1, o2, o3, eb = _list_batch_singleton(
                                cur[32:64],
                                kb + 4,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                pid,
                                t,
                                logw,
                                scale,
                                m_run,
                                m0,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            e_slot = e_slot + eb
                            cur = tuple(nxl)
                        if n2 > 0:
                            kb = k0 + npre2 * 8
                            s_run, o0, o1, o2, o3, eb = _list_batch_singleton(
                                cur[0:32],
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                pid,
                                t,
                                logw,
                                scale,
                                m_run,
                                m0,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            e_slot = e_slot + eb
                            s_run, o0, o1, o2, o3, eb = _list_batch_singleton(
                                cur[32:64],
                                kb + 4,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                pid,
                                t,
                                logw,
                                scale,
                                m_run,
                                m0,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            e_slot = e_slot + eb
                    else:
                        for tw in cutlass.range(npre2):
                            kb = k0 + tw * 8
                            nxl = []
                            for u in cutlass.range_constexpr(8):
                                jn = sCol[kb + 8 + u]
                                nxl.extend(_ldg4a(_gat(kb64, jn, sk2, COL_STRIDES_I32)))
                                nxl.extend(_ldg4a(_gat(vb64, jn, sv2, COL_STRIDES_I32)))
                            s_run, o0, o1, o2, o3 = _list_batch(
                                cur[0:32],
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                scale,
                                m_run,
                                sTt,
                                sX,
                                sE,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            s_run, o0, o1, o2, o3 = _list_batch(
                                cur[32:64],
                                kb + 4,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                scale,
                                m_run,
                                sTt,
                                sX,
                                sE,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            cur = tuple(nxl)
                        if n2 > 0:
                            kb = k0 + npre2 * 8
                            s_run, o0, o1, o2, o3 = _list_batch(
                                cur[0:32],
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                scale,
                                m_run,
                                sTt,
                                sX,
                                sE,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            s_run, o0, o1, o2, o3 = _list_batch(
                                cur[32:64],
                                kb + 4,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                scale,
                                m_run,
                                sTt,
                                sX,
                                sE,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                        cute.arch.sync_warp()
                else:
                    if direct_singleton:
                        cur = kv0
                        for bi in cutlass.range(npre):
                            kb = k0 + bi * 4
                            nxl = []
                            for u in cutlass.range_constexpr(4):
                                jn = sCol[kb + 4 + u]
                                nxl.extend(_ldg4a(_gat(kb64, jn, sk2, COL_STRIDES_I32)))
                                nxl.extend(_ldg4a(_gat(vb64, jn, sv2, COL_STRIDES_I32)))
                            s_run, o0, o1, o2, o3, eb = _list_batch_singleton(
                                cur,
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                pid,
                                t,
                                logw,
                                scale,
                                m_run,
                                m0,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            e_slot = e_slot + eb
                            cur = tuple(nxl)
                        if nkb > 0:
                            kb = k0 + npre * 4
                            s_run, o0, o1, o2, o3, eb = _list_batch_singleton(
                                cur,
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                pid,
                                t,
                                logw,
                                scale,
                                m_run,
                                m0,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            e_slot = e_slot + eb
                    else:
                        cur = kv0
                        for bi in cutlass.range(npre):
                            kb = k0 + bi * 4
                            nxl = []
                            for u in cutlass.range_constexpr(4):
                                jn = sCol[kb + 4 + u]
                                nxl.extend(_ldg4a(_gat(kb64, jn, sk2, COL_STRIDES_I32)))
                                nxl.extend(_ldg4a(_gat(vb64, jn, sv2, COL_STRIDES_I32)))
                            s_run, o0, o1, o2, o3 = _list_batch(
                                cur,
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                scale,
                                m_run,
                                sTt,
                                sX,
                                sE,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            cur = tuple(nxl)
                        if nkb > 0:
                            kb = k0 + npre * 4
                            s_run, o0, o1, o2, o3 = _list_batch(
                                cur,
                                kb,
                                k1,
                                q4,
                                b4,
                                b3,
                                ug,
                                lane,
                                scale,
                                m_run,
                                sTt,
                                sX,
                                sE,
                                s_run,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                        cute.arch.sync_warp()
                closing = inw and (pid >= k0) and (pid < k1)
                cl = F32(0.0)
                if direct_singleton:
                    cl = e_slot
                elif singleton_unit_share:
                    cl = sE[pid]
                else:
                    cl = sE[pid] / sDen[pid] * w
                cl = cl if closing else F32(0.0)
                vx = F32(0.0) - dx
                vy = F32(0.0) - dy
                vz = F32(0.0) - dz
                x2 = vx * vx
                y2 = vy * vy
                z2 = vz * vz
                Dl[0] = Dl[0] + cl * vx
                Dl[1] = Dl[1] + cl * vy
                Dl[2] = Dl[2] + cl * vz
                Dl[3] = Dl[3] + cl * x2
                Dl[4] = Dl[4] + cl * y2
                Dl[5] = Dl[5] + cl * z2
                Dl[6] = Dl[6] + cl * (vx * vy)
                Dl[7] = Dl[7] + cl * (vx * vz)
                Dl[8] = Dl[8] + cl * (vy * vz)
                Dl[9] = Dl[9] + cl * (x2 * vx * cubic)
                Dl[10] = Dl[10] + cl * (y2 * vy * cubic)
                Dl[11] = Dl[11] + cl * (z2 * vz * cubic)
                Dl[12] = Dl[12] + cl * (x2 * vy * cubic)
                Dl[13] = Dl[13] + cl * (x2 * vz * cubic)
                Dl[14] = Dl[14] + cl * (y2 * vx * cubic)
                Dl[15] = Dl[15] + cl * (y2 * vz * cubic)
                Dl[16] = Dl[16] + cl * (z2 * vx * cubic)
                Dl[17] = Dl[17] + cl * (z2 * vy * cubic)
                Dl[18] = Dl[18] + cl * (vx * vy * vz * cubic)
                fin0 = (k0 == 0) and (k1 > 0)
                Dd = Dd + (sE[0] / sDen[0] * McD if fin0 else F32(0.0))
                McD = F32(0.0) if fin0 else McD
                if carry:
                    mo_ = [F32(0.0) for _ in range(NCH)]
                    if inw and pid == nh:
                        mono = _monos(dx, dy, dz, cubic)
                        for f in cutlass.range_constexpr(NCH):
                            mo_[f] = w * mono[f]
                    McD = McD + _treduce19(mo_, lane)

                if carry:
                    op_col = sCol[nh]
                    op_den = sDen[nh]
                    op_T = sTt[nh]
                else:
                    op_col = I32(-1)
                    op_den = F32(0.0)
                    op_T = F32(-1.0)
                qh = (qh + used) & (QC - 1)
                qn = qn - used
                go = I32(0) if is_last else I32(1)
                cute.arch.sync_warp()

        anyp = s_run > 0.0
        inv = (1.0 / s_run) if anyp else F32(0.0)
        lsev = (m_run + cute.math.log(_fmax(s_run, F32(1e-30)))) if anyp else F32(0.0)
        sc = inv * hmv
        orow = (
            cutlass.Int64(p) * mo.stride[0]
            + cutlass.Int64(i) * mo.stride[1]
            + cutlass.Int64(h) * mo.stride[2]
            + 4 * lane
        )
        _stg4(mo.iterator.toint(), orow, o0 * sc, o1 * sc, o2 * sc, o3 * sc)
        dsum = _treduce19([Dl[f] for f in range(NCH)], lane) + Dd
        if lane < CD:
            mD[p, i, h, lane] = dsum * sc
        if lane == 0:
            mlse[p, h, i] = lsev * hmv

    cute.arch.griddepcontrol_wait()


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mdisp: cute.Tensor,
    mdist: cute.Tensor,
    mcol: cute.Tensor,
    mgq: cute.Tensor,
    mgk: cute.Tensor,
    mprm: cute.Tensor,
    mhm: cute.Tensor,
    mo: cute.Tensor,
    mD: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    far: F32,
    inv_hw: F32,
    cen0: F32,
    cen1: F32,
    cen2: F32,
    cen3: F32,
    cubic: F32,
    stream: cuda.CUstream,
    HL: cutlass.Constexpr,
    LMIN: cutlass.Constexpr,
    LMID: cutlass.Constexpr,
    LWC: cutlass.Constexpr,
    DIRECT: cutlass.Constexpr,
    COL_STRIDES_I32: cutlass.Constexpr,
    KB2: cutlass.Constexpr,
):
    P = mq.shape[0]
    NR = mq.shape[2]
    _list_kernel(
        mq,
        mk,
        mv,
        mdisp,
        mdist,
        mcol,
        mgq,
        mgk,
        mprm,
        mhm,
        mo,
        mD,
        mlse,
        scale,
        far,
        inv_hw,
        cen0,
        cen1,
        cen2,
        cen3,
        cubic,
        HL,
        (LMIN == LMID) or KB2,
        DIRECT,
        LWC,
        COL_STRIDES_I32,
        KB2,
    ).launch(
        grid=(HL * ((NR + LWC - 1) // LWC), P, 1),
        block=(32 * LWC, 1, 1),
        stream=stream,
        min_blocks_per_mp=LMIN,
        preferred_smem_carveout=100,
    )


_COMPILED = {}


_REGS = {}


def _reg_blocks(dev, block_threads, register_budget):
    """Derive the list CTA residency associated with a portable per-thread register budget."""
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _REGS.get(key)
    if n is None:
        err, cu_dev = cuda.cuCtxGetDevice()
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError("Unable to query current CUDA device")
        err, n = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, cu_dev
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError("Unable to query register capacity")
        _REGS[key] = n
    return max(1, n // (block_threads * register_budget))


def _f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _ct(t, ld):
    return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=ld)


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
    gen_code,
    o32,
    D,
    lse,
):
    H = int(q.shape[1])
    HL = int(gq.shape[2])
    lc = float(list_cutoff)
    far = _f32(2.0 * lc)
    wsh = lc / 4.0
    cens = [_f32(wsh / 2.0 + wsh * r) for r in range(4)]
    inv_hw = 1.0 / _f32(wsh / 2.0)
    args = (
        _ct(q, 3),
        _ct(k, 3),
        _ct(v, 3),
        _ct(nbr_disp, 3),
        _ct(nbr_dist, 2),
        _ct(nbr_col, 2),
        _ct(gq, 3),
        _ct(gk, 3),
        _ct(params, 0),
        _ct(head_mask, 2),
        _ct(o32, 3),
        _ct(D, 3),
        _ct(lse, 2),
    )
    scal = (
        F32(float(scale)),
        F32(far),
        F32(inv_hw),
        F32(cens[0]),
        F32(cens[1]),
        F32(cens[2]),
        F32(cens[3]),
        F32(float(dv_cubic_scale)),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    lmid = _reg_blocks(q.device, 32 * LW, 168)
    lmin = lmid
    lwc = LW
    direct_singletons = True
    kb2 = False
    colstrides_i32 = all(
        -(1 << 31) <= 4 * stride < (1 << 31)
        for stride in (k.stride()[2], v.stride()[2], gk.stride()[1])
    )
    key = (HL, H, lmin, lmid, lwc, direct_singletons, colstrides_i32, kb2)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(
            _host, *args, *scal, stream, HL, lmin, lmid, lwc, direct_singletons, colstrides_i32, kb2
        )
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
    if H > HL:
        _dense_tc.run(
            q,
            k,
            v,
            pos,
            amask,
            sid,
            params,
            head_mask,
            tile_rowptr,
            tile_cols,
            gen_code,
            scale,
            row0,
            o32,
            lse,
        )


_TAILS = {}


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def _tail(params):
    dl = _cutoff_delta()
    if not dl > 0.0:
        raise ValueError(f"attn_cutoff_delta must be > 0, got {dl}")
    key = (params.device, dl)
    tail = _TAILS.get(key)
    if tail is None:
        tail = torch.zeros(8, dtype=torch.float32, device=params.device)
        tail[:1].fill_(dl)
        if not (params.is_cuda and torch.cuda.is_current_stream_capturing()):
            _TAILS[key] = tail
    return torch.cat((params.reshape(-1).to(torch.float32), tail))


_run_kernel = run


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
    gen_code,
    o32,
    D,
    lse,
):
    if params.numel() == 8:
        params = _tail(params)
    return _run_kernel(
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
        gen_code,
        o32,
        D,
        lse,
    )
