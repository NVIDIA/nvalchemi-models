# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense-head periodic attention BACKWARD over contract-v3 tile tables, small-N latency path (CuTe DSL, fp32 SIMT)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import make_ptr
from cutlass.experimental import primitives as prims

F32 = cutlass.Float32
I32 = cutlass.Int32
RT, CT, DH = (128, 32, 128)
HDS = (4, 8, 12)
RS = 32
NS = RT // RS
NPS = RS * CT
NT = 512
QS = 132
PS = 36
CH = 8192
PCS = 4100
NTP = 512
GU = 4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@cute.jit
def _imin(x, y):
    return x if x < y else y


@cute.jit
def _imax(x, y):
    return x if x > y else y


@cute.jit
def _cp16(dst, src):
    d16 = cute.make_ptr(F32, dst.toint(), cute.AddressSpace.smem, assumed_align=16)
    s16 = cute.make_ptr(F32, src.toint(), cute.AddressSpace.gmem, assumed_align=16)
    prims.cp_async_shared_global(d16, s16, 16, _LCM.CG)


@cute.jit
def _stage_rows(dst, gbase, rstride, row0, N, tidx):
    """smem rows (stride QS) <- 32 rows of 128 floats (row index clamped to N - 1)."""
    for k in cutlass.range_constexpr(1024 // NT):
        idx = tidx + NT * k
        rr = idx // 32
        ch = idx % 32
        gr = _imin(row0 + rr, N - 1)
        _cp16(dst + (rr * QS + 4 * ch), gbase + (gr * rstride + 4 * ch))


@cute.jit
def _stage_tile(dst, gbase, tidx):
    """smem rows (stride PS) <- 32 rows of 32 floats (contiguous rows of 32); threads 0..255."""
    if tidx < 256:
        rr = tidx // 8
        ch = tidx % 8
        _cp16(dst + (rr * PS + 4 * ch), gbase + (rr * CT + 4 * ch))


@cute.kernel
def _kp(
    gO: cute.Tensor,
    gdO: cute.Tensor,
    gOff: cute.Tensor,
    gPair: cute.Tensor,
    gCnt: cute.Tensor,
    wD: cute.Tensor,
    wPC: cute.Tensor,
    N: I32,
    nD: I32,
    HD: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, lp, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    lane = tidx % 32
    warp = tidx // 32
    smem = utils.SmemAllocator()
    scs = smem.allocate_tensor(I32, cute.make_layout(PCS), byte_alignment=16)
    sw = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)
    if bx < nD:
        accs = cute.make_rmem_tensor(cute.make_layout(4), F32)
        for r in cutlass.range_constexpr(4):
            p = (bx * (NTP // 32) + warp) * 4 + r
            pc = _imin(p, N * HD - 1)
            i = pc // HD
            h = pc - i * HD
            av = gO[(None, lane), h, i, lp].load()
            bv = gdO[(None, lane), h, i, lp].load()
            accs[r] = av[0] * bv[0] + av[1] * bv[1] + (av[2] * bv[2] + av[3] * bv[3])
        for r in cutlass.range_constexpr(4):
            p = (bx * (NTP // 32) + warp) * 4 + r
            acc = cute.arch.warp_reduction_sum(accs[r])
            if lane == 0:
                if p < N * HD:
                    i = p // HD
                    h = p - i * HD
                    wD[i, h, lp] = acc
    else:
        t = bx - nD
        nnz = gCnt[0, lp]
        e0 = gOff[2 * t, lp]
        e1 = gOff[2 * t + 2, lp]
        if t < nnz:
            ne = e1 - e0
            for j in cutlass.range(tidx, PCS, NTP, unroll=4):
                scs[j] = ne
            cute.arch.barrier()
            for e8 in cutlass.range(e0 + tidx, e1, 16 * NTP, unroll=1):
                ec = [_imin(e8 + NTP * u, e1 - 1) for u in range(16)]
                pc = [gPair[ec[u], lp] for u in range(16)]
                pm = [gPair[_imax(ec[u] - 1, e0), lp] for u in range(16)]
                for u in cutlass.range_constexpr(16):
                    e = e8 + NTP * u
                    if e < e1:
                        if e == e0 or pm[u] != pc[u]:
                            scs[pc[u]] = e - e0
            cute.arch.barrier()
            loc = cute.make_rmem_tensor(cute.make_layout(8), I32)
            m = ne
            for j in cutlass.range_constexpr(8):
                sv = scs[8 * tidx + 7 - j]
                m = _imin(m, sv)
                loc[7 - j] = m
            x = m
            for sh in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_down(x, 1 << sh)
                if lane + (1 << sh) < 32:
                    x = _imin(x, y)
            if lane == 0:
                sw[warp] = x
            cute.arch.barrier()
            carry = cute.arch.shuffle_sync_down(x, 1)
            if lane == 31:
                carry = ne
            for w2 in cutlass.range_constexpr(NTP // 32):
                if w2 > warp:
                    carry = _imin(carry, sw[w2])
            for j in cutlass.range_constexpr(8):
                wPC[8 * tidx + j, t, lp] = _imin(loc[j], carry)
            if tidx < PCS - 4096:
                wPC[4096 + tidx, t, lp] = ne


@cute.kernel
def _k1(
    gQ: cute.Tensor,
    gK: cute.Tensor,
    gV: cute.Tensor,
    gdO: cute.Tensor,
    gLSE: cute.Tensor,
    gRP: cute.Tensor,
    gCols: cute.Tensor,
    gLB: cute.Tensor,
    gOff: cute.Tensor,
    gPair: cute.Tensor,
    gET: cute.Tensor,
    gEB: cute.Tensor,
    gCnt: cute.Tensor,
    wD: cute.Tensor,
    wPC: cute.Tensor,
    wP: cute.Tensor,
    wX: cute.Tensor,
    wLB: cute.Tensor,
    wET: cute.Tensor,
    wEB: cute.Tensor,
    scale: F32,
    N: I32,
    T: I32,
    qsr: I32,
    qsh: I32,
    qsp: I32,
    ksr: I32,
    ksh: I32,
    ksp: I32,
    vsr: I32,
    vsh: I32,
    vsp: I32,
    HD: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, lp = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    t = bx // NS
    s = bx - t * NS
    lane = tidx % 32
    warp = tidx // 32
    smem = utils.SmemAllocator()
    sOps = smem.allocate_tensor(F32, cute.make_layout(4 * RS * QS), byte_alignment=16)
    lrow = cute.make_layout(((4, 32), RS), stride=((1, 4), QS))
    sQ = cute.make_tensor(sOps.iterator, lrow)
    sdO = cute.make_tensor(sOps.iterator + RS * QS, lrow)
    sK = cute.make_tensor(sOps.iterator + 2 * RS * QS, lrow)
    sV = cute.make_tensor(sOps.iterator + 3 * RS * QS, lrow)
    sS = smem.allocate_tensor(
        F32, cute.make_layout(((4, 8), RS), stride=((1, 4), PS)), byte_alignment=16
    )
    sPd = smem.allocate_tensor(
        F32, cute.make_layout(((4, 8), RS), stride=((1, 4), PS)), byte_alignment=16
    )
    sS2 = smem.allocate_tensor(
        F32, cute.make_layout(((4, 8), RS), stride=((1, 4), PS)), byte_alignment=16
    )
    sPd2 = smem.allocate_tensor(
        F32, cute.make_layout(((4, 8), RS), stride=((1, 4), PS)), byte_alignment=16
    )
    sC2 = smem.allocate_tensor(F32, cute.make_layout(NPS), byte_alignment=16)
    sG = smem.allocate_tensor(F32, cute.make_layout(NPS), byte_alignment=16)
    sL = smem.allocate_tensor(F32, cute.make_layout(RS), byte_alignment=16)
    sD = smem.allocate_tensor(F32, cute.make_layout(RS), byte_alignment=16)
    _sMisc = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    sUe = cute.make_tensor(sOps.iterator, cute.make_layout(CH))
    sTUe = cute.make_tensor(sOps.iterator + CH, cute.make_layout(CH))
    nnz = gCnt[0, lp]
    b = gCols[t, lp]
    a = I32(0)
    for i in cutlass.range(T):
        a = a + (I32(1) if gRP[i + 1, lp] <= t else I32(0))
    live = t < nnz
    row0 = a * RT + s * RS
    c0 = b * CT
    base = s * NPS
    rLB = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
    if live:
        if row0 < N:
            qb = gQ.iterator + (lp * qsp + h * qsh)
            kb = gK.iterator + (lp * ksp + h * ksh)
            vb = gV.iterator + (lp * vsp + h * vsh)
            ob = gdO.iterator + (lp * (N * (HD * DH)) + h * DH)
            _stage_rows(sQ.iterator, qb, qsr, row0, N, tidx)
            _stage_rows(sdO.iterator, ob, HD * DH, row0, N, tidx)
            _stage_rows(sK.iterator, kb, ksr, c0, N, tidx)
            _stage_rows(sV.iterator, vb, vsr, c0, N, tidx)
            cape = gET.layout.shape[0]
            q0 = (lp * cape + gOff[2 * t, lp]) // 4
            q1 = _imin((lp * cape + gOff[2 * t + 2, lp] + 3) // 4, gET.layout.shape[1] * cape // 4)
            nq = q1 - q0
            z = h * NS + s
            z0 = q0 + nq * z // (HD * NS)
            z1 = q0 + nq * (z + 1) // (HD * NS)
            for qq in cutlass.range(z0 + tidx, z1, NT):
                _cp16(sC2.iterator + 4 * (qq % (NPS // 4)), gET.iterator + 4 * qq)
                _cp16(sG.iterator + 4 * (qq % (NPS // 4)), gEB.iterator + 4 * qq)
            cute.arch.cp_async_commit_group()
            if tidx < RS:
                gr = row0 + tidx
                lv = gLSE[_imin(gr, N - 1), h, lp] * F32(LOG2E)
                sL[tidx] = lv if gr < N else F32(0.0)
            for k in cutlass.range_constexpr(NPS // NT):
                rLB[k] = gLB[base + tidx + NT * k, t, lp]
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            grp = tidx // 128
            mat = grp % 2
            khf = grp // 2
            lt = tidx % 128
            tr = lt // 8
            tc = lt % 8
            acc = cute.make_rmem_tensor(cute.make_layout((2, 8)), F32)
            for u in cutlass.range_constexpr(16):
                acc[u] = F32(0.0)
            sAr = cute.make_tensor(sOps.iterator + mat * (RS * QS), lrow)
            sBr = cute.make_tensor(sOps.iterator + (2 + mat) * (RS * QS), lrow)
            for c16 in cutlass.range_constexpr(16):
                ch = khf * 16 + c16
                qa = [sAr[(None, ch), tr + 16 * i].load() for i in range(2)]
                kv = [sBr[(None, ch), tc + 8 * j].load() for j in range(4)]
                for w in cutlass.range_constexpr(0, 4, 2):
                    for i in cutlass.range_constexpr(2):
                        for j in cutlass.range_constexpr(4):
                            acc[0, i * 4 + j], acc[1, i * 4 + j] = cute.arch.fma_packed_f32x2(
                                (qa[i][w], qa[i][w + 1]),
                                (kv[j][w], kv[j][w + 1]),
                                (acc[0, i * 4 + j], acc[1, i * 4 + j]),
                            )
            for i in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(4):
                    vsum = acc[0, i * 4 + j] + acc[1, i * 4 + j]
                    if grp == 0:
                        sS[tc + 8 * j, tr + 16 * i] = vsum
                    elif grp == 1:
                        sPd[tc + 8 * j, tr + 16 * i] = vsum
                    elif grp == 2:
                        sS2[tc + 8 * j, tr + 16 * i] = vsum
                    else:
                        sPd2[tc + 8 * j, tr + 16 * i] = vsum
    cute.arch.griddepcontrol_wait()
    if live:
        if row0 < N:
            if tidx < RS:
                gr = row0 + tidx
                dv_ = wD[_imin(gr, N - 1), h, lp]
                sD[tidx] = dv_ if gr < N else F32(0.0)
            e0 = gOff[2 * t, lp]
            rLo = cute.make_rmem_tensor(cute.make_layout(NPS // NT), I32)
            rHi = cute.make_rmem_tensor(cute.make_layout(NPS // NT), I32)
            for k in cutlass.range_constexpr(NPS // NT):
                p = base + tidx + NT * k
                rLo[k] = wPC[p, t, lp] + e0
                rHi[k] = wPC[p + 1, t, lp] + e0
            eLo = wPC[base, t, lp] + e0
            eHi = wPC[base + NPS, t, lp] + e0
            cute.arch.barrier()
            rC2 = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            rCpp = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            rUc = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            rG = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            rPs = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            rWs = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            rM = cute.make_rmem_tensor(cute.make_layout(NPS // NT), F32)
            for k in cutlass.range_constexpr(NPS // NT):
                r = warp + NT // 32 * k
                x = (sS[lane, r] + sS2[lane, r]) * scale
                ax = cute.arch.fmax(x, -x)
                capv = x
                cpp = F32(1.0)
                if ax > F32(8.0):
                    em = cute.math.exp2((ax - F32(8.0)) * F32(-LOG2E), fastmath=True)
                    th = (F32(1.0) - em) / (F32(1.0) + em)
                    mag = F32(8.0) + F32(2.0) * th
                    capv = mag if x > F32(0.0) else -mag
                    cpp = F32(1.0) - th * th
                c2 = capv * F32(LOG2E)
                msk = F32(1.0) if row0 + r < N else F32(0.0)
                msk = msk if c0 + lane < N else F32(0.0)
                rM[k] = msk
                rC2[k] = c2
                rCpp[k] = cpp
                rUc[k] = cute.math.exp2(c2 + rLB[k] - sL[r], fastmath=True) * msk
                rG[k] = (sPd[lane, r] + sPd2[lane, r] - sD[r]) * msk
                rPs[k] = F32(0.0)
                rWs[k] = F32(0.0)
                sC2[tidx + NT * k] = c2
                sG[tidx + NT * k] = rG[k] * F32(LN2)
            cute.arch.barrier()
            for cs in cutlass.range(eLo, eHi, CH):
                ce = _imin(cs + CH, eHi)
                for e4 in cutlass.range(cs + tidx, ce, 4 * NT):
                    ec = [_imin(e4 + NT * u, ce - 1) for u in range(4)]
                    plc = [gPair[ec[u], lp] - base for u in range(4)]
                    tvc = [gET[ec[u], lp] for u in range(4)]
                    bvc = [gEB[ec[u], lp] for u in range(4)]
                    for u in cutlass.range_constexpr(4):
                        e = e4 + NT * u
                        if e < ce:
                            pl = plc[u]
                            ue = cute.math.exp2(
                                tvc[u] * sC2[pl] + bvc[u] - sL[pl // 32], fastmath=True
                            )
                            sUe[e - cs] = ue
                            sTUe[e - cs] = tvc[u] * ue
                            db = sG[pl] * ue
                            wEB[e, h, lp] = db
                            wET[e, h, lp] = db * sC2[pl]
                cute.arch.barrier()
                for k in cutlass.range_constexpr(NPS // NT):
                    lo = _imax(rLo[k], cs)
                    hi = _imin(rHi[k], ce)
                    for e in cutlass.range(lo, hi):
                        rPs[k] = rPs[k] + sUe[e - cs]
                        rWs[k] = rWs[k] + sTUe[e - cs]
                cute.arch.barrier()
            for k in cutlass.range_constexpr(NPS // NT):
                p = tidx + NT * k
                g = rG[k]
                pv = (rUc[k] + rPs[k]) * rM[k]
                dx = g * (rUc[k] + rWs[k]) * rCpp[k] * scale
                wLB[base + p, t, h, lp] = g * F32(LN2) * rUc[k]
                wP[base + p, t, h, lp] = pv
                wX[base + p, t, h, lp] = dx
        else:
            for k in cutlass.range_constexpr(NPS // NT):
                wLB[base + tidx + NT * k, t, h, lp] = F32(0.0)


@cute.jit
def _find(gCols: cute.Tensor, lp, lo, hi, b):
    lb = lo
    hh = hi
    while lb < hh:
        mid = (lb + hh) // 2
        lt = gCols[mid, lp] < b
        lb = mid + 1 if lt else lb
        hh = hh if lt else mid
    res = I32(-1)
    if lb < hi:
        if gCols[lb, lp] == b:
            res = lb
    return res


@cute.jit
def _kv_stage_b(
    which,
    gQ: cute.Tensor,
    gdO: cute.Tensor,
    dst,
    row0,
    h,
    lp,
    N,
    qsr,
    qsh,
    qsp,
    tidx,
    HD: cutlass.Constexpr,
):
    """B operand rows of the dK (Q rows) / dV (dO rows) contraction."""
    if which == 0:
        _stage_rows(dst, gQ.iterator + (lp * qsp + h * qsh), qsr, row0, N, tidx)
    else:
        _stage_rows(dst, gdO.iterator + (lp * (N * (HD * DH)) + h * DH), HD * DH, row0, N, tidx)


@cute.jit
def _kv_stage_a(which, wP: cute.Tensor, wX: cute.Tensor, dst, off, tidx):
    if which == 0:
        _stage_tile(dst, wX.iterator + off, tidx)
    else:
        _stage_tile(dst, wP.iterator + off, tidx)


@cute.jit
def _khalf_sum(acc: cute.Tensor, sR: cute.Tensor, khf, lt):
    """acc (threads of K half 0) += acc of the matching thread of K half 1, through shared memory."""
    cute.arch.barrier()
    if khf == 1:
        for u in cutlass.range_constexpr(16):
            sR[lt, u] = acc[u]
    cute.arch.barrier()
    if khf == 0:
        for u in cutlass.range_constexpr(16):
            acc[u] = acc[u] + sR[lt, u]


@cute.kernel
def _k2(
    gQ: cute.Tensor,
    gK: cute.Tensor,
    gdO: cute.Tensor,
    gRP: cute.Tensor,
    gCols: cute.Tensor,
    gCnt: cute.Tensor,
    wP: cute.Tensor,
    wX: cute.Tensor,
    wLB4: cute.Tensor,
    wET: cute.Tensor,
    wEB: cute.Tensor,
    gdq: cute.Tensor,
    gdk: cute.Tensor,
    gdv: cute.Tensor,
    gdlb: cute.Tensor,
    gdt: cute.Tensor,
    gdb: cute.Tensor,
    N: I32,
    T: I32,
    TC: I32,
    CAPT: I32,
    CAPE: I32,
    nQ: I32,
    nKV: I32,
    nLB: I32,
    qsr: I32,
    qsh: I32,
    qsp: I32,
    ksr: I32,
    ksh: I32,
    ksp: I32,
    HD: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, lp, _ = cute.arch.block_idx()
    lane = tidx % 32
    _warp = tidx // 32
    smem = utils.SmemAllocator()
    sB = smem.allocate_tensor(
        F32, cute.make_layout(((4, 32), RS, GU), stride=((1, 4), QS, RS * QS)), byte_alignment=16
    )
    sA = smem.allocate_tensor(
        F32, cute.make_layout(((4, 8), RS, GU), stride=((1, 4), PS, RS * PS)), byte_alignment=16
    )
    sU = smem.allocate_tensor(I32, cute.make_layout((2, 64)), byte_alignment=16)
    sR = smem.allocate_tensor(F32, cute.make_layout((256, 16), stride=(1, 256)), byte_alignment=16)
    khf = tidx // 256
    lt = tidx % 256
    w8 = lt // 32
    sMisc = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    acc = cute.make_rmem_tensor(cute.make_layout((4, 4)), F32)
    for u in cutlass.range_constexpr(16):
        acc[u] = F32(0.0)
    tile_sz = RT * CT
    h = I32(0)
    rs = I32(0)
    R0 = I32(0)
    t0 = I32(0)
    t1 = I32(0)
    b = I32(0)
    which = I32(0)
    nu = I32(0)
    kb = gK.iterator + lp * ksp
    if bx < nQ:
        rs = bx % NS
        ah = bx // NS
        a = ah % T
        h = ah // T
        R0 = a * RT + rs * RS
        t0 = gRP[a, lp]
        t1 = gRP[a + 1, lp]
        if R0 >= N:
            t1 = t0
        for u in cutlass.range_constexpr(GU):
            if t0 + u < t1:
                bcol = gCols[t0 + u, lp]
                _stage_rows(sB.iterator + u * (RS * QS), kb + h * ksh, ksr, bcol * CT, N, tidx)
    elif bx < nQ + nKV:
        j = bx - nQ
        which = j % 2
        hb = j // 2
        b = hb % TC
        h = hb // TC
        if tidx == 0:
            cnt = I32(0)
            for a in cutlass.range(T):
                tt = _find(gCols, lp, gRP[a, lp], gRP[a + 1, lp], b)
                if tt >= 0:
                    for r4 in cutlass.range_constexpr(NS):
                        if a * RT + r4 * RS < N:
                            sU[0, cnt] = tt * NS + r4
                            sU[1, cnt] = a * RT + r4 * RS
                            cnt = cnt + 1
            sMisc[0] = cnt
        cute.arch.barrier()
        nu = sMisc[0]
        for u in cutlass.range_constexpr(GU):
            if u < nu:
                _kv_stage_b(
                    which,
                    gQ,
                    gdO,
                    sB.iterator + u * (RS * QS),
                    sU[1, u],
                    h,
                    lp,
                    N,
                    qsr,
                    qsh,
                    qsp,
                    tidx,
                    HD,
                )
    cute.arch.griddepcontrol_wait()
    if bx < nQ:
        g0 = t0
        while g0 < t1:
            if g0 > t0:
                cute.arch.barrier()
                for u in cutlass.range_constexpr(GU):
                    if g0 + u < t1:
                        bcol = gCols[g0 + u, lp]
                        _stage_rows(
                            sB.iterator + u * (RS * QS), kb + h * ksh, ksr, bcol * CT, N, tidx
                        )
            for u in cutlass.range_constexpr(GU):
                if g0 + u < t1:
                    _stage_tile(
                        sA.iterator + u * (RS * PS),
                        wX.iterator + (((lp * HD + h) * CAPT + g0 + u) * tile_sz + rs * NPS),
                        tidx,
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            ng = _imin(t1 - g0, GU)
            for u in cutlass.range(ng):
                for c4i in cutlass.range_constexpr(4):
                    c4 = khf * 4 + c4i
                    xr = [sA[(None, c4), w8 * 4 + i, u].load() for i in range(4)]
                    for cc in cutlass.range_constexpr(4):
                        kv = sB[(None, lane), c4 * 4 + cc, u].load()
                        for i in cutlass.range_constexpr(4):
                            for dd in cutlass.range_constexpr(0, 4, 2):
                                acc[dd, i], acc[dd + 1, i] = cute.arch.fma_packed_f32x2(
                                    (xr[i][cc], xr[i][cc]),
                                    (kv[dd], kv[dd + 1]),
                                    (acc[dd, i], acc[dd + 1, i]),
                                )
            g0 = g0 + GU
        _khalf_sum(acc, sR, khf, lt)
        if khf == 0:
            for i in cutlass.range_constexpr(4):
                row = R0 + w8 * 4 + i
                if row < N:
                    gdq[(None, lane), row, h, lp].store(acc[None, i].load())
    elif bx < nQ + nKV:
        g0 = I32(0)
        while g0 < nu:
            if g0 > 0:
                cute.arch.barrier()
                for u in cutlass.range_constexpr(GU):
                    if g0 + u < nu:
                        _kv_stage_b(
                            which,
                            gQ,
                            gdO,
                            sB.iterator + u * (RS * QS),
                            sU[1, g0 + u],
                            h,
                            lp,
                            N,
                            qsr,
                            qsh,
                            qsp,
                            tidx,
                            HD,
                        )
            for u in cutlass.range_constexpr(GU):
                if g0 + u < nu:
                    tsub = sU[0, g0 + u]
                    tt = tsub // NS
                    r4 = tsub - tt * NS
                    _kv_stage_a(
                        which,
                        wP,
                        wX,
                        sA.iterator + u * (RS * PS),
                        ((lp * HD + h) * CAPT + tt) * tile_sz + r4 * NPS,
                        tidx,
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            ng = _imin(nu - g0, GU)
            for u in cutlass.range(ng):
                for ri in cutlass.range_constexpr(RS // 2):
                    r = khf * (RS // 2) + ri
                    xv = sA[(None, w8), r, u].load()
                    bv = sB[(None, lane), r, u].load()
                    for i in cutlass.range_constexpr(4):
                        for dd in cutlass.range_constexpr(0, 4, 2):
                            acc[dd, i], acc[dd + 1, i] = cute.arch.fma_packed_f32x2(
                                (xv[i], xv[i]), (bv[dd], bv[dd + 1]), (acc[dd, i], acc[dd + 1, i])
                            )
            g0 = g0 + GU
        _khalf_sum(acc, sR, khf, lt)
        for i in cutlass.range_constexpr(4):
            col = b * CT + w8 * 4 + i
            if khf == 0:
                if col < N:
                    if which == 0:
                        gdk[(None, lane), col, h, lp].store(acc[None, i].load())
                    else:
                        gdv[(None, lane), col, h, lp].store(acc[None, i].load())
    elif bx < nQ + nKV + nLB:
        jq = bx - nQ - nKV
        t = jq // (1024 // NT)
        q = jq % (1024 // NT) * NT + tidx
        valid = t < gCnt[0, lp]
        acc4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        for u in cutlass.range_constexpr(4):
            acc4[u] = F32(0.0)
        if valid:
            for hh in cutlass.range_constexpr(HD):
                v = wLB4[(None, q), t, hh, lp].load()
                for u in cutlass.range_constexpr(4):
                    acc4[u] = acc4[u] + v[u]
        gdlb[(None, q), t, lp].store(acc4.load())
    else:
        nent = gCnt[1, lp]
        e = (bx - nQ - nKV - nLB) * NT + tidx
        if e < CAPE:
            st = F32(0.0)
            sb = F32(0.0)
            if e < nent:
                for hh in cutlass.range_constexpr(HD):
                    st = st + wET[e, hh, lp]
                    sb = sb + wEB[e, hh, lp]
            gdt[e, lp] = st
            gdb[e, lp] = sb


@cute.jit
def _launch(
    pq: cute.Pointer,
    pk: cute.Pointer,
    pv: cute.Pointer,
    po: cute.Pointer,
    plse: cute.Pointer,
    pdo: cute.Pointer,
    prp: cute.Pointer,
    pcols: cute.Pointer,
    plb: cute.Pointer,
    poff: cute.Pointer,
    ppair: cute.Pointer,
    pet: cute.Pointer,
    peb: cute.Pointer,
    pcnt: cute.Pointer,
    pdq: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    pdlb: cute.Pointer,
    pdt: cute.Pointer,
    pdb: cute.Pointer,
    pwd: cute.Pointer,
    pwpc: cute.Pointer,
    pwp: cute.Pointer,
    pwx: cute.Pointer,
    pwlb: cute.Pointer,
    pwet: cute.Pointer,
    pweb: cute.Pointer,
    N: I32,
    capt: I32,
    cape: I32,
    lp: I32,
    qsr: I32,
    qsh: I32,
    qsp: I32,
    ksr: I32,
    ksh: I32,
    ksp: I32,
    vsr: I32,
    vsh: I32,
    vsp: I32,
    scale: F32,
    stream: cuda.CUstream,
    HD: cutlass.Constexpr,
):
    T = (N + (RT - 1)) // RT
    TC = (N + (CT - 1)) // CT
    T1 = T + 1
    NPAIR = RT * CT
    vq = cute.make_tensor(
        pq, cute.make_layout(((4, 32), N, HD, lp), stride=((1, 4), qsr, qsh, qsp))
    )
    vk = cute.make_tensor(
        pk, cute.make_layout(((4, 32), N, HD, lp), stride=((1, 4), ksr, ksh, ksp))
    )
    vv = cute.make_tensor(
        pv, cute.make_layout(((4, 32), N, HD, lp), stride=((1, 4), vsr, vsh, vsp))
    )
    vo = cute.make_tensor(
        po, cute.make_layout(((4, 32), HD, N, lp), stride=((1, 4), DH, HD * DH, N * (HD * DH)))
    )
    vdo = cute.make_tensor(
        pdo, cute.make_layout(((4, 32), HD, N, lp), stride=((1, 4), DH, HD * DH, N * (HD * DH)))
    )
    vlse = cute.make_tensor(plse, cute.make_layout((N, HD, lp), stride=(1, N, N * HD)))
    vrp = cute.make_tensor(prp, cute.make_layout((T1, lp), stride=(1, T1)))
    vcols = cute.make_tensor(pcols, cute.make_layout((capt, lp), stride=(1, capt)))
    vlb = cute.make_tensor(
        plb, cute.make_layout((NPAIR, capt, lp), stride=(1, NPAIR, capt * NPAIR))
    )
    voff = cute.make_tensor(
        poff, cute.make_layout((2 * (capt + 1), lp), stride=(1, 2 * (capt + 1)))
    )
    vpair = cute.make_tensor(ppair, cute.make_layout((cape, lp), stride=(1, cape)))
    vet = cute.make_tensor(pet, cute.make_layout((cape, lp), stride=(1, cape)))
    veb = cute.make_tensor(peb, cute.make_layout((cape, lp), stride=(1, cape)))
    vcnt = cute.make_tensor(pcnt, cute.make_layout((3, lp), stride=(1, 3)))
    vdq = cute.make_tensor(
        pdq, cute.make_layout(((4, 32), N, HD, lp), stride=((1, 4), DH, N * DH, N * (HD * DH)))
    )
    vdk = cute.make_tensor(
        pdk, cute.make_layout(((4, 32), N, HD, lp), stride=((1, 4), DH, N * DH, N * (HD * DH)))
    )
    vdv = cute.make_tensor(
        pdv, cute.make_layout(((4, 32), N, HD, lp), stride=((1, 4), DH, N * DH, N * (HD * DH)))
    )
    vdlb = cute.make_tensor(
        pdlb, cute.make_layout(((4, NPAIR // 4), capt, lp), stride=((1, 4), NPAIR, capt * NPAIR))
    )
    vdt = cute.make_tensor(pdt, cute.make_layout((cape, lp), stride=(1, cape)))
    vdb = cute.make_tensor(pdb, cute.make_layout((cape, lp), stride=(1, cape)))
    wd = cute.make_tensor(pwd, cute.make_layout((N, HD, lp), stride=(1, N, N * HD)))
    wpc = cute.make_tensor(pwpc, cute.make_layout((PCS, capt, lp), stride=(1, PCS, capt * PCS)))
    tl = cute.make_layout(
        (NPAIR, capt, HD, lp), stride=(1, NPAIR, capt * NPAIR, HD * (capt * NPAIR))
    )
    wp = cute.make_tensor(pwp, tl)
    wx = cute.make_tensor(pwx, tl)
    wlb = cute.make_tensor(pwlb, tl)
    wlb4 = cute.make_tensor(
        pwlb,
        cute.make_layout(
            ((4, NPAIR // 4), capt, HD, lp),
            stride=((1, 4), NPAIR, capt * NPAIR, HD * (capt * NPAIR)),
        ),
    )
    wet = cute.make_tensor(pwet, cute.make_layout((cape, HD, lp), stride=(1, cape, cape * HD)))
    web = cute.make_tensor(pweb, cute.make_layout((cape, HD, lp), stride=(1, cape, cape * HD)))
    nD = (N * HD + (NTP // 8 - 1)) // (NTP // 8)
    _kp(vo, vdo, voff, vpair, vcnt, wd, wpc, N, nD, HD).launch(
        grid=(nD + capt, lp, 1), block=(NTP, 1, 1), stream=stream
    )
    _k1(
        vq,
        vk,
        vv,
        vdo,
        vlse,
        vrp,
        vcols,
        vlb,
        voff,
        vpair,
        vet,
        veb,
        vcnt,
        wd,
        wpc,
        wp,
        wx,
        wlb,
        wet,
        web,
        scale,
        N,
        T,
        qsr,
        qsh,
        qsp,
        ksr,
        ksh,
        ksp,
        vsr,
        vsh,
        vsp,
        HD,
    ).launch(grid=(capt * NS, HD, lp), block=(NT, 1, 1), stream=stream, use_pdl=True)
    nQ = T * NS * HD
    nKV = TC * HD * 2
    nLB = 1024 // NT * capt
    nENT = (cape + (NT - 1)) // NT
    _k2(
        vq,
        vk,
        vdo,
        vrp,
        vcols,
        vcnt,
        wp,
        wx,
        wlb4,
        wet,
        web,
        vdq,
        vdk,
        vdv,
        vdlb,
        vdt,
        vdb,
        N,
        T,
        TC,
        capt,
        cape,
        nQ,
        nKV,
        nLB,
        qsr,
        qsh,
        qsp,
        ksr,
        ksh,
        ksp,
        HD,
    ).launch(grid=(nQ + nKV + nLB + nENT, lp, 1), block=(NT, 1, 1), stream=stream, use_pdl=True)


_compiled = {}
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


def _ptr(t, dtype):
    return make_ptr(dtype, t.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=16)


@torch.no_grad()
def run(
    q,
    k,
    v,
    o,
    lse,
    do,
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
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):
    nl, p_, hd, n, dh = q.shape
    hd = int(hd)
    if hd not in HDS:
        raise ValueError(
            f"periodic tiles backward periodic_bwd_six_term_small_n: {hd} dense heads (compiled for {HDS})"
        )
    if n > 64 * RS:
        raise ValueError(
            f"periodic tiles backward periodic_bwd_six_term_small_n: N={n} rows exceed its unit list (2048 rows)"
        )
    lp = nl * p_
    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    dev = q.device
    ws = (
        _grow("dws", (lp, hd, n), torch.float32, dev),
        _grow("pcs", (lp, capt, PCS), torch.int32, dev),
        _grow("p0", (lp, hd, capt, RT * CT), torch.float32, dev),
        _grow("p1", (lp, hd, capt, RT * CT), torch.float32, dev),
        _grow("p2", (lp, hd, capt, RT * CT), torch.float32, dev),
        _grow("e0", (lp, hd, cape), torch.float32, dev),
        _grow("e1", (lp, hd, cape), torch.float32, dev),
    )
    f32, i32 = (cutlass.Float32, cutlass.Int32)
    args = [_ptr(x, f32) for x in (q, k, v, o, lse, do)]
    args += [
        _ptr(pt_rowptr, i32),
        _ptr(pt_cols, i32),
        _ptr(pt_lb, f32),
        _ptr(pt_off, i32),
        _ptr(pt_pair, i32),
        _ptr(pt_t, f32),
        _ptr(pt_b, f32),
        _ptr(pt_counts, i32),
    ]
    args += [_ptr(x, f32) for x in (dq, dk, dv, dlb, dent_t, dent_b)]
    args += [_ptr(ws[0], f32), _ptr(ws[1], i32)] + [_ptr(x, f32) for x in ws[2:]]
    args += [i32(n), i32(capt), i32(cape), i32(lp)]
    args += [
        i32(q.stride(3)),
        i32(q.stride(2)),
        i32(q.stride(1)),
        i32(k.stride(3)),
        i32(k.stride(2)),
        i32(k.stride(1)),
        i32(v.stride(3)),
        i32(v.stride(2)),
        i32(v.stride(1)),
    ]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args += [f32(float(scale)), stream]
    fn = _compiled.get(hd)
    if fn is None:
        fn = _compiled[hd] = cute.compile(_launch, *args, hd)
    fn(*args)
