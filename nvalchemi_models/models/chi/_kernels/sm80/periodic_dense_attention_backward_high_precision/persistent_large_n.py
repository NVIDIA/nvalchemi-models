# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, warp
from persistent_common import (
    BF16,
    F32,
    I32,
    I64,
    LN2,
    LOG2E,
    TMAX,
    _fin_host,
    _get_ws,
    _get_zero_ws,
    _num_sms,
    _p,
    _pick_rh,
    _prep_tiles_host,
    _rowfin_host,
    _split3,
    _sw_layout,
)

WS_THR = 384
BAR_SDF = 1
BAR_PXF = 3
BAR_EW = 5
BAR_MMA = 7
BAR_LD = 9
NSTG = 4
QO_STAGE = 6 * 2048
PX_GROUP = 6 * 512


def _gemm6x4(tmma, a, A, B, k):
    cute.gemm(tmma, a[3], A[2][None, None, k], B[0][None, None, k], a[3])
    cute.gemm(tmma, a[2], A[1][None, None, k], B[1][None, None, k], a[2])
    cute.gemm(tmma, a[1], A[1][None, None, k], B[0][None, None, k], a[1])
    cute.gemm(tmma, a[0], A[0][None, None, k], B[0][None, None, k], a[0])
    cute.gemm(tmma, a[2], A[0][None, None, k], B[2][None, None, k], a[2])
    cute.gemm(tmma, a[1], A[0][None, None, k], B[1][None, None, k], a[1])


def _gemm6(tmma, acc, A, B, k):
    cute.gemm(tmma, acc, A[2][None, None, k], B[0][None, None, k], acc)
    cute.gemm(tmma, acc, A[1][None, None, k], B[1][None, None, k], acc)
    cute.gemm(tmma, acc, A[0][None, None, k], B[2][None, None, k], acc)
    cute.gemm(tmma, acc, A[1][None, None, k], B[0][None, None, k], acc)
    cute.gemm(tmma, acc, A[0][None, None, k], B[1][None, None, k], acc)
    cute.gemm(tmma, acc, A[0][None, None, k], B[0][None, None, k], acc)


class _Ctx:
    pass


@cute.jit
def _mma_issue(M, n, stage):
    code = I32(M.sCL[M.c0 + n])
    k = code >> 4
    c = code & 15
    a = M.sTA[k] & 0xFF
    row0 = a * 128 + c * 16
    sbase = M.sQO.iterator + cute.assume(stage * QO_STAGE, divby=2048)
    for pl in cutlass.range_constexpr(3):
        offq = cute.assume((M.qplane0 + I64(pl) * I64(M.NP) + I64(row0)) * 128, divby=8)
        gQ = cute.make_tensor(M.wq + offq, cute.make_layout((16, 128), stride=(128, 1)))
        gO = cute.make_tensor(M.wdo + offq, cute.make_layout((16, 128), stride=(128, 1)))
        tQ = cute.make_tensor(sbase + pl * 2048, M.lay_q)
        tO = cute.make_tensor(sbase + 6144 + pl * 2048, M.lay_q)
        cute.copy(M.g2s, M.thr_g2s.partition_S(gQ), M.thr_g2s.partition_D(tQ))
        cute.copy(M.g2s, M.thr_g2s.partition_S(gO), M.thr_g2s.partition_D(tO))


@cute.jit
def _mma_sd(M, stage):
    aoff = cute.assume(M.tsd * 12288, divby=4096)
    boff = cute.assume(stage * QO_STAGE + M.tsd * 6144, divby=2048)
    sA = [cute.make_tensor(M.sKV.iterator + aoff + pl * 4096, M.lay_kv) for pl in range(3)]
    sB = [cute.make_tensor(M.sQO.iterator + boff + pl * 2048, M.lay_q) for pl in range(3)]
    sAc = [M.cpA_d.partition_S(sA[i]) for i in range(3)]
    sBc = [M.cpB_d.partition_S(sB[i]) for i in range(3)]
    for z in cutlass.range_constexpr(4):
        M.aD[z].fill(0.0)
    for pl in cutlass.range_constexpr(3):
        cute.copy(M.tcpA_d, sAc[pl][None, None, 0], M.rAc[pl][None, None, 0])
        cute.copy(M.tcpB_d, sBc[pl][None, None, 0], M.rBc[pl][None, None, 0])
    for kk in cutlass.range_constexpr(8):
        if kk + 1 < 8:
            for pl in cutlass.range_constexpr(3):
                cute.copy(M.tcpA_d, sAc[pl][None, None, kk + 1], M.rAc[pl][None, None, kk + 1])
                cute.copy(M.tcpB_d, sBc[pl][None, None, kk + 1], M.rBc[pl][None, None, kk + 1])
        _gemm6x4(M.tmma_d, M.aD, M.rA, M.rB, kk)
    for e in cutlass.range_constexpr(cute.size(M.aD[0])):
        M.sdv[e] = ((M.aD[3][e] + M.aD[2][e]) + M.aD[1][e]) + M.aD[0][e]


@cute.jit
def _mma_store_sd(M, g):
    sdw = cute.make_tensor(
        cute.recast_ptr(M.sBUF.iterator + cute.assume(g * PX_GROUP, divby=512), dtype=F32)
        + cute.assume(M.tsd * 512, divby=512),
        cute.make_layout((32, 16), stride=(16, 1)),
    )
    for e in cutlass.range_constexpr(cute.size(M.aD[0])):
        crd = M.tDcD[e]
        sdw[crd[0], crd[1]] = M.sdv[e]


@cute.jit
def _mma_dv(M, stage, g):
    pbase = M.sBUF.iterator + cute.assume(g * PX_GROUP, divby=512)
    sbase = M.sQO.iterator + cute.assume(stage * QO_STAGE, divby=2048)
    tl = cute.make_layout((128, 16), stride=(16, 1))
    sP = [cute.make_tensor(pbase + pl * 512, M.lay_p) for pl in range(3)]
    sOt = [
        cute.composition(cute.make_tensor(sbase + 6144 + pl * 2048, M.lay_q), tl) for pl in range(3)
    ]
    sPc = [M.cpA_o.partition_S(sP[i]) for i in range(3)]
    sOtc = [M.cpB_o.partition_S(sOt[i]) for i in range(3)]
    for pl in cutlass.range_constexpr(3):
        cute.copy(M.tcpA_o, sPc[pl][None, None, 0], M.rPc[pl][None, None, 0])
        cute.copy(M.tcpB_o, sOtc[pl][None, None, 0], M.rOtc[pl][None, None, 0])
    _gemm6(M.tmma_o, M.accV, M.rP, M.rOt, 0)


@cute.jit
def _ew_dk(E, stage, g):
    pbase = E.sBUF.iterator + cute.assume(g * PX_GROUP, divby=512)
    sbase = E.sQO.iterator + cute.assume(stage * QO_STAGE, divby=2048)
    tl = cute.make_layout((128, 16), stride=(16, 1))
    sX = [cute.make_tensor(pbase + 1536 + pl * 512, E.lay_p) for pl in range(3)]
    sQt = [cute.composition(cute.make_tensor(sbase + pl * 2048, E.lay_q), tl) for pl in range(3)]
    sXc = [E.cpA_o.partition_S(sX[i]) for i in range(3)]
    sQtc = [E.cpB_o.partition_S(sQt[i]) for i in range(3)]
    for pl in cutlass.range_constexpr(3):
        cute.copy(E.tcpA_o, sXc[pl][None, None, 0], E.rXc[pl][None, None, 0])
        cute.copy(E.tcpB_o, sQtc[pl][None, None, 0], E.rQtc[pl][None, None, 0])
    _gemm6(E.tmma_o, E.accK, E.rX, E.rQt, 0)


@cute.jit
def _mma_role(M, nc):
    bar_m = pipeline.NamedBarrier(barrier_id=BAR_MMA, num_threads=128)
    if nc > 0:
        _mma_issue(M, 0, 0)
    if nc > 1:
        _mma_issue(M, 1, 1)
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    bar_m.arrive_and_wait()
    for n in cutlass.range(nc + 2):
        g = n & 1
        if n < nc:
            if n >= 2:
                pipeline.NamedBarrier(barrier_id=BAR_LD + g, num_threads=256).arrive_and_wait()
            _mma_sd(M, n & 3)
        if n >= 2:
            pipeline.NamedBarrier(barrier_id=BAR_PXF + g, num_threads=256).arrive_and_wait()
            _mma_dv(M, (n - 2) & 3, g)
        bar_m.arrive_and_wait()
        if n < nc:
            _mma_store_sd(M, g)
            pipeline.NamedBarrier(barrier_id=BAR_SDF + g, num_threads=256).arrive()


@cute.jit
def _st_ent(wde, wo, gpe, c2):
    v = cute.make_rmem_tensor((2,), F32)
    v[0] = gpe * c2
    v[1] = gpe
    cute.autovec_copy(v, cute.make_tensor(wde + cute.assume(wo * 2, divby=2), cute.make_layout(2)))


@cute.jit
def _ew_chunk(E, eg, n, nc):
    code = I32(E.sCL[E.c0 + n])
    k = code >> 4
    c = code & 15
    a = E.sTA[k] & 0xFF
    t = E.sTT[k] & 0xFFFFFF
    tl = I64(E.lp) * I64(E.CAPT) + I64(t)
    tbase = tl * 4096
    ebase_t = I64(E.lp) * I64(E.CAPE) + E.poff[I64(E.lp) * (I64(E.CAPT) + 1) + I64(t)]
    rows_base = E.rowbase + I64(a * 128 + c * 16)
    ptt = E.ptt
    ptb = E.ptb
    _ = E.wdeb
    wdet = E.wdet
    wdlb = E.wdlb
    hdlb = E.hdlb
    lpc = I64(E.lp) * I64(E.CAPE)
    scale = E.scale
    mLB = cute.make_rmem_tensor((4,), F32)
    mL = cute.make_rmem_tensor((4,), F32)
    mD = cute.make_rmem_tensor((4,), F32)
    mT0 = cute.make_rmem_tensor((4,), F32)
    mB0 = cute.make_rmem_tensor((4,), F32)
    mW = cute.make_rmem_tensor((4,), I32)
    vlb = cute.make_rmem_tensor((4,), F32)
    for e in cutlass.range_constexpr(4):
        crd = E.tScS[e]
        j = crd[0]
        i = crd[1]
        it = c * 16 + i
        po_ = tbase + I64(it * 32 + j)
        mLB[e] = E.plb[po_]
        mW[e] = E.wPW[po_]
        mL[e] = E.wL[rows_base + I64(i)]
        mD[e] = E.wD[rows_base + I64(i)]
    rT = cute.make_rmem_tensor((4,), F32)
    rB = cute.make_rmem_tensor((4,), F32)
    for e in cutlass.range_constexpr(4):
        t0 = F32(0.0)
        b0 = F32(0.0)
        t1 = F32(0.0)
        b1 = F32(0.0)
        w = mW[e]
        if (w >> 20) > 0:
            eo = ebase_t + I64(w & 0xFFFFF)
            t0 = ptt[eo]
            b0 = ptb[eo]
            if (w >> 20) > 1:
                t1 = ptt[eo + 1]
                b1 = ptb[eo + 1]
        mT0[e] = t0
        mB0[e] = b0
        rT[e] = t1
        rB[e] = b1
    accS = cute.make_rmem_tensor((4,), F32)
    accP = cute.make_rmem_tensor((4,), F32)
    pipeline.NamedBarrier(barrier_id=BAR_SDF + eg, num_threads=256).arrive_and_wait()
    if n + 2 < nc:
        _mma_issue(E, n + 2, (n + 2) & 3)
        cute.arch.cp_async_commit_group()
    sdl = cute.make_layout((32, 16), stride=(16, 1))
    sdb = cute.recast_ptr(E.sBUF.iterator + cute.assume(eg * PX_GROUP, divby=512), dtype=F32)
    sdS = cute.make_tensor(sdb, sdl)
    sdP = cute.make_tensor(sdb + 512, sdl)
    for e in cutlass.range_constexpr(4):
        crd = E.tScS[e]
        accS[e] = sdS[crd[0], crd[1]]
        accP[e] = sdP[crd[0], crd[1]]
    pipeline.NamedBarrier(barrier_id=BAR_EW + eg, num_threads=128).arrive_and_wait()
    rPf = E.rPf
    rXf = E.rXf
    eoff = E.hp * (((I64(E.CAPE) + 3) // 4) * 4) - lpc
    sC2 = cute.make_rmem_tensor((4,), F32)
    sGD = cute.make_rmem_tensor((4,), F32)
    sSA = cute.make_rmem_tensor((4,), F32)
    sSB = cute.make_rmem_tensor((4,), F32)
    sPC = cute.make_rmem_tensor((4,), F32)
    sDD = cute.make_rmem_tensor((4,), F32)
    sCD = cute.make_rmem_tensor((4,), F32)
    maxc = I32(0)
    for e in cutlass.range_constexpr(4):
        x = accS[e] * scale
        dp = accP[e]
        Lv = mL[e]
        ax = x
        if x < 0.0:
            ax = -x
        capv = x
        capd = F32(1.0)
        if ax > 8.0:
            th = cute.math.tanh((ax - 8.0) * 0.5)
            capv = 8.0 + 2.0 * th
            if x < 0.0:
                capv = -capv
            capd = 1.0 - th * th
        c2 = capv * LOG2E
        pc = cute.math.exp2(c2 + mLB[e] - Lv, approx=True)
        dd = dp - mD[e]
        gd = dd * LN2
        sa = F32(0.0)
        sb = F32(0.0)
        w = mW[e]
        cnt = w >> 20
        if cnt > 0:
            te = mT0[e]
            pe = cute.math.exp2(te * c2 + mB0[e] - Lv, approx=True)
            sa = pe
            sb = te * pe
            gpe = gd * pe
            wo = eoff + ebase_t + I64(w & 0xFFFFF)
            _st_ent(wdet, wo, gpe, c2)
        if cnt > maxc:
            maxc = cnt
        sC2[e] = c2
        sGD[e] = gd
        sSA[e] = sa
        sSB[e] = sb
        sPC[e] = pc
        sDD[e] = dd
        sCD[e] = capd
    nT = cute.make_rmem_tensor((4,), F32)
    nB = cute.make_rmem_tensor((4,), F32)
    for r in cutlass.range(1, maxc):
        for e in cutlass.range_constexpr(4):
            w = mW[e]
            tq = F32(0.0)
            bq = F32(0.0)
            if r + 1 < (w >> 20):
                eo = ebase_t + I64((w & 0xFFFFF) + r + 1)
                tq = ptt[eo]
                bq = ptb[eo]
            nT[e] = tq
            nB[e] = bq
        for e in cutlass.range_constexpr(4):
            w = mW[e]
            if r < (w >> 20):
                te = rT[e]
                c2 = sC2[e]
                pe = cute.math.exp2(te * c2 + rB[e] - mL[e], approx=True)
                sSA[e] = sSA[e] + pe
                sSB[e] = sSB[e] + te * pe
                gpe = sGD[e] * pe
                wo = eoff + ebase_t + I64((w & 0xFFFFF) + r)
                _st_ent(wdet, wo, gpe, c2)
        for e in cutlass.range_constexpr(4):
            rT[e] = nT[e]
            rB[e] = nB[e]
    for e in cutlass.range_constexpr(4):
        crd = E.tScS[e]
        j = crd[0]
        i = crd[1]
        it = c * 16 + i
        pc = sPC[e]
        pv_ = pc + sSA[e]
        dx = sDD[e] * (pc + sSB[e]) * sCD[e]
        vlb[e] = sGD[e] * pc
        p0, p1, p2 = _split3(pv_)
        x0, x1, x2 = _split3(dx)
        rPf[0][e] = p0
        rPf[1][e] = p1
        rPf[2][e] = p2
        rXf[0][e] = x0
        rXf[1][e] = x1
        rXf[2][e] = x2
    cute.autovec_copy(
        vlb,
        cute.make_tensor(
            wdlb + cute.assume(hdlb + tbase + I64((c * 128 + E.lt) * 4), divby=4),
            cute.make_layout(4),
        ),
    )
    if n + 2 < nc:
        cute.arch.cp_async_wait_group(0)
        pipeline.NamedBarrier(barrier_id=BAR_LD + eg, num_threads=256).arrive()
    xbase = ((tl * I64(E.HD) + I64(E.h)) * 3) * 4096 + I64(c * 16)
    for pl in cutlass.range_constexpr(3):
        offx = cute.assume(xbase + I64(pl) * 4096, divby=8)
        gX = cute.make_tensor(E.wdx + offx, cute.make_layout((32, 16), stride=(128, 1)))
        cute.copy(E.tcpC, E.cpC.retile(rXf[pl]), E.cpC.partition_D(gX))
    pbase = E.sBUF.iterator + cute.assume(eg * PX_GROUP, divby=512)
    for pl in cutlass.range_constexpr(3):
        sP = cute.make_tensor(pbase + pl * 512, E.lay_p)
        sX = cute.make_tensor(pbase + 1536 + pl * 512, E.lay_p)
        cute.copy(E.tcpC, E.cpC.retile(rPf[pl]), E.cpC.partition_D(sP))
        cute.copy(E.tcpC, E.cpC.retile(rXf[pl]), E.cpC.partition_D(sX))
    pipeline.NamedBarrier(barrier_id=BAR_EW + eg, num_threads=128).arrive_and_wait()
    _ew_dk(E, n & 3, eg)
    pipeline.NamedBarrier(barrier_id=BAR_PXF + eg, num_threads=256).arrive()


@cute.jit
def _ew_role(E, eg, nc):
    for n in cutlass.range(eg, nc, 2):
        _ew_chunk(E, eg, n, nc)


@cute.jit
def _wunit(C):
    CAPE = C.CAPE
    CAPT = C.CAPT
    G = C.G
    HD = C.HD
    LP = C.LP
    N = C.N
    NP = C.NP
    P = C.P
    T = C.T
    TC = C.TC
    bid = C.bid
    c_g2s = C.g2s
    c_ksh = C.ksh
    c_ksl = C.ksl
    c_ksp = C.ksp
    c_ksr = C.ksr
    lay_kv = C.lay_kv
    lay_p = C.lay_p
    lay_q = C.lay_q
    lt = C.lt
    c_npl = C.npl
    c_pdk = C.pdk
    c_pdv = C.pdv
    c_plb = C.plb
    c_poff = C.poff
    c_ptb = C.ptb
    c_ptt = C.ptt
    role = C.role
    sBUF = C.sBUF
    sCL = C.sCL
    sKV = C.sKV
    sNK = C.sNK
    sPos = C.sPos
    sQO = C.sQO
    sTA = C.sTA
    sTL = C.sTL
    sTT = C.sTT
    c_scale = C.scale
    c_thr_g2s = C.thr_g2s
    tid = C.tid
    c_tmma_d = C.tmma_d
    c_tmma_o = C.tmma_o
    c_tmma_s = C.tmma_s
    c_vsh = C.vsh
    c_vsl = C.vsl
    c_vsp = C.vsp
    c_vsr = C.vsr
    c_wCMap = C.wCMap
    c_wD = C.wD
    c_wL = C.wL
    c_wMeta = C.wMeta
    c_wPW = C.wPW
    c_wdeb = C.wdeb
    c_wdet = C.wdet
    c_wdlb = C.wdlb
    c_wdo = C.wdo
    c_wdx = C.wdx
    c_wk = C.wk
    c_wpK = C.wpK
    c_wpV = C.wpV
    c_wq = C.wq
    c_wv = C.wv
    lp = sNK[8]
    h = sNK[9]
    b = sNK[13]
    c0 = sNK[14]
    li = lp // P
    p = lp - li * P
    kvbase = ((I64(lp) * I64(HD) + I64(h)) * 3 * I64(NP) + I64(b) * 32) * 128
    for pl in cutlass.range_constexpr(3):
        offk = cute.assume(kvbase + I64(pl) * c_npl, divby=8)
        gK = cute.make_tensor(c_wk + offk, cute.make_layout((32, 128), stride=(128, 1)))
        gV = cute.make_tensor(c_wv + offk, cute.make_layout((32, 128), stride=(128, 1)))
        if role == 0:
            cute.copy(
                c_g2s,
                c_thr_g2s.partition_S(gK),
                c_thr_g2s.partition_D(cute.make_tensor(sKV.iterator + pl * 4096, lay_kv)),
            )
        if role == 1:
            cute.copy(
                c_g2s,
                c_thr_g2s.partition_S(gV),
                c_thr_g2s.partition_D(cute.make_tensor(sKV.iterator + (3 + pl) * 4096, lay_kv)),
            )
    cute.arch.cp_async_commit_group()
    for a in cutlass.range(tid, T, WS_THR):
        sTL[a] = c_wCMap[(I64(lp) * I64(TC) + I64(b)) * I64(T) + I64(a)]
    cute.arch.sync_threads()
    if tid == 0:
        nk = I32(0)
        nc = I32(0)
        for a in cutlass.range(T):
            tv = sTL[a]
            if tv != 0:
                sTA[nk] = a
                sTT[nk] = tv - 1
                m = (tv >> 24) & 0xFF
                for bit in cutlass.range_constexpr(8):
                    if ((m >> bit) & 1) != 0:
                        sCL[nc] = cutlass.Int16((nk << 4) | bit)
                        nc = nc + 1
                nk = nk + 1
        rem = sNK[11]
        c1 = nc
        if c0 + rem < nc:
            c1 = c0 + rem
        sNK[1] = c1 - c0
        sNK[5] = nc
        sNK[6] = c1
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    cnt = sNK[1]

    if role == 0:
        M = _Ctx()
        M.sCL, M.sTA, M.sKV, M.sQO, M.sBUF, M.c0 = sCL, sTA, sKV, sQO, sBUF, c0
        M.lay_kv, M.lay_q, M.lay_p = lay_kv, lay_q, lay_p
        M.wq, M.wdo, M.NP = c_wq, c_wdo, NP
        M.qplane0 = (I64(lp) * I64(HD) + I64(h)) * 3 * I64(NP)
        M.g2s, M.thr_g2s = c_g2s, c_thr_g2s
        tmma_d, tmma_o = c_tmma_d, c_tmma_o
        M.tmma_d, M.tmma_o = tmma_d, tmma_o
        ltd = lt % 64
        M.tsd = lt // 64
        thr_d = tmma_d.get_slice(ltd)
        thr_o = tmma_o.get_slice(lt)
        ldA = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16)
        ldB4 = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16)
        ldBt = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), BF16)
        M.tcpA_d = cute.make_tiled_copy_A(ldA, tmma_d)
        M.tcpB_d = cute.make_tiled_copy_B(ldB4, tmma_d)
        M.cpA_d = M.tcpA_d.get_slice(ltd)
        M.cpB_d = M.tcpB_d.get_slice(ltd)
        M.tcpA_o = cute.make_tiled_copy_A(ldA, tmma_o)
        M.tcpB_o = cute.make_tiled_copy_B(ldBt, tmma_o)
        M.cpA_o = M.tcpA_o.get_slice(lt)
        M.cpB_o = M.tcpB_o.get_slice(lt)
        sK0 = cute.make_tensor(sKV.iterator, lay_kv)
        sQ0 = cute.make_tensor(sQO.iterator, lay_q)
        sP0 = cute.make_tensor(sBUF.iterator, lay_p)
        sQt0 = cute.composition(sQ0, cute.make_layout((128, 16), stride=(16, 1)))
        M.rA = [thr_d.make_fragment_A(thr_d.partition_A(sK0)) for _ in range(3)]
        M.rB = [thr_d.make_fragment_B(thr_d.partition_B(sQ0)) for _ in range(3)]
        M.rAc = [M.cpA_d.retile(M.rA[i]) for i in range(3)]
        M.rBc = [M.cpB_d.retile(M.rB[i]) for i in range(3)]
        M.aD = [cute.make_rmem_tensor(thr_d.partition_shape_C((32, 16)), F32) for _ in range(4)]
        M.sdv = cute.make_rmem_tensor(thr_d.partition_shape_C((32, 16)), F32)
        M.tDcD = thr_d.partition_C(cute.make_identity_tensor((32, 16)))
        M.rP = [thr_o.make_fragment_A(thr_o.partition_A(sP0)) for _ in range(3)]
        M.rOt = [thr_o.make_fragment_B(thr_o.partition_B(sQt0)) for _ in range(3)]
        M.rPc = [M.cpA_o.retile(M.rP[i]) for i in range(3)]
        M.rOtc = [M.cpB_o.retile(M.rOt[i]) for i in range(3)]
        M.accV = cute.make_rmem_tensor(thr_o.partition_shape_C((32, 128)), F32)
        M.accV.fill(0.0)
        tOcO = thr_o.partition_C(cute.make_identity_tensor((32, 128)))

        _mma_role(M, cnt)

        nc = sNK[5]
        c1 = sNK[6]
        if c0 == 0 and c1 == nc:
            kb = I64(li) * c_ksl + I64(p) * c_ksp + I64(h) * c_ksh
            vb = I64(li) * c_vsl + I64(p) * c_vsp + I64(h) * c_vsh
            for e in cutlass.range_constexpr(cute.size(M.accV)):
                crd = tOcO[e]
                j = crd[0]
                d = crd[1]
                col = b * 32 + j
                if col < N:
                    c_pdv[vb + I64(col) * c_vsr + I64(d)] = M.accV[e]
        else:
            slot = I32(1)
            if sNK[15] == 0:
                slot = I32(0)
            pbase = (I64(bid) * 2 + I64(slot)) * 4096
            for e in cutlass.range_constexpr(cute.size(M.accV)):
                crd = tOcO[e]
                po_ = pbase + I64(crd[0] * 128 + crd[1])
                c_wpV[po_] = M.accV[e]
    else:
        E = _Ctx()
        E.sCL, E.sTA, E.sTT, E.sBUF, E.lay_p, E.c0 = sCL, sTA, sTT, sBUF, lay_p, c0
        E.lt = lt
        E.plb, E.wPW, E.wL, E.wD, E.poff, E.ptt, E.ptb = (
            c_plb,
            c_wPW,
            c_wL,
            c_wD,
            c_poff,
            c_ptt,
            c_ptb,
        )
        E.wdlb, E.wdet, E.wdeb, E.wdx = c_wdlb, c_wdet, c_wdeb, c_wdx
        E.CAPT, E.CAPE, E.HD, E.h, E.lp, E.scale = CAPT, CAPE, HD, h, lp, c_scale
        E.rowbase = (I64(lp) * I64(HD) + I64(h)) * I64(NP)
        E.hp = I64(h) * I64(LP) + I64(lp)
        E.hdlb = E.hp * I64(CAPT) * 4096 - I64(lp) * I64(CAPT) * 4096
        thr_s = c_tmma_s.get_slice(lt)
        E.tScS = thr_s.partition_C(cute.make_identity_tensor((32, 16)))
        E.tcpC = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BF16, num_bits_per_copy=32), c_tmma_s
        )
        E.cpC = E.tcpC.get_slice(lt)
        E.rPf = [cute.make_rmem_tensor(thr_s.partition_shape_C((32, 16)), BF16) for _ in range(3)]
        E.rXf = [cute.make_rmem_tensor(thr_s.partition_shape_C((32, 16)), BF16) for _ in range(3)]
        E.sQO, E.lay_q, E.wq, E.wdo, E.NP = sQO, lay_q, c_wq, c_wdo, NP
        E.qplane0 = (I64(lp) * I64(HD) + I64(h)) * 3 * I64(NP)
        E.g2s, E.thr_g2s = c_g2s, c_thr_g2s
        E.tmma_o = c_tmma_o
        thr_o = c_tmma_o.get_slice(lt)
        ldA = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16)
        ldBt = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=2), BF16)
        E.tcpA_o = cute.make_tiled_copy_A(ldA, c_tmma_o)
        E.tcpB_o = cute.make_tiled_copy_B(ldBt, c_tmma_o)
        E.cpA_o = E.tcpA_o.get_slice(lt)
        E.cpB_o = E.tcpB_o.get_slice(lt)
        sP0 = cute.make_tensor(sBUF.iterator, lay_p)
        sQt0 = cute.composition(
            cute.make_tensor(sQO.iterator, lay_q), cute.make_layout((128, 16), stride=(16, 1))
        )
        E.rX = [thr_o.make_fragment_A(thr_o.partition_A(sP0)) for _ in range(3)]
        E.rQt = [thr_o.make_fragment_B(thr_o.partition_B(sQt0)) for _ in range(3)]
        E.rXc = [E.cpA_o.retile(E.rX[i]) for i in range(3)]
        E.rQtc = [E.cpB_o.retile(E.rQt[i]) for i in range(3)]
        E.accK = cute.make_rmem_tensor(thr_o.partition_shape_C((32, 128)), F32)
        E.accK.fill(0.0)
        tOcO = thr_o.partition_C(cute.make_identity_tensor((32, 128)))
        _ew_role(E, role - 1, cnt)
        sRK = cute.make_tensor(
            cute.recast_ptr(sKV.iterator, dtype=F32), cute.make_layout((32, 128), stride=(128, 1))
        )
        pipeline.NamedBarrier(barrier_id=BAR_MMA + 1, num_threads=256).arrive_and_wait()
        if role == 2:
            for e in cutlass.range_constexpr(cute.size(E.accK)):
                crd = tOcO[e]
                sRK[crd[0], crd[1]] = E.accK[e]
        pipeline.NamedBarrier(barrier_id=BAR_MMA + 1, num_threads=256).arrive_and_wait()
        if role == 1:
            nce = sNK[5]
            c1e = sNK[6]
            if c0 == 0 and c1e == nce:
                kb = I64(li) * c_ksl + I64(p) * c_ksp + I64(h) * c_ksh
                for e in cutlass.range_constexpr(cute.size(E.accK)):
                    crd = tOcO[e]
                    j = crd[0]
                    d = crd[1]
                    col = b * 32 + j
                    if col < N:
                        c_pdk[kb + I64(col) * c_ksr + I64(d)] = (E.accK[e] + sRK[j, d]) * c_scale
            else:
                slot = I32(1)
                if sNK[15] == 0:
                    slot = I32(0)
                pbase = (I64(bid) * 2 + I64(slot)) * 4096
                for e in cutlass.range_constexpr(cute.size(E.accK)):
                    crd = tOcO[e]
                    c_wpK[pbase + I64(crd[0] * 128 + crd[1])] = E.accK[e] + sRK[crd[0], crd[1]]
    cute.arch.sync_threads()

    if tid == 0:
        nc = sNK[5]
        c1 = sNK[6]
        ustart = sPos[0]
        if c0 == 0:
            nparts = I32(1)
            if nc > 0:
                ilast = ((ustart + I64(nc)) * I64(G) - 1) // sPos[1]
                if ilast > I64(G - 1):
                    ilast = I64(G - 1)
                nparts = I32(ilast) - bid + 1
            fslot = I32(1)
            if sNK[15] == 0:
                fslot = I32(0)
            c_wMeta[(I64(lp) * I64(HD) + I64(h)) * I64(TC) + I64(b)] = (
                (bid + 1) | (nparts << 12) | (fslot << 24)
            )
        sPos[0] = ustart + I64(nc)
        sNK[11] = sNK[11] - (c1 - c0)
        sNK[15] = sNK[15] + 1
        sNK[14] = I32(0)
        bn = b + 1
        hn = h
        lpn = lp
        if bn == TC:
            bn = I32(0)
            hn = h + 1
            if hn == HD:
                hn = I32(0)
                lpn = lp + 1
        sNK[13] = bn
        sNK[9] = hn
        sNK[8] = lpn
    cute.arch.sync_threads()


@cute.kernel
def _wcol_kernel(
    wq: cute.Pointer,
    wk: cute.Pointer,
    wv: cute.Pointer,
    wdo: cute.Pointer,
    wD: cute.Pointer,
    wL: cute.Pointer,
    plb: cute.Pointer,
    poff: cute.Pointer,
    wPW: cute.Pointer,
    ptt: cute.Pointer,
    ptb: cute.Pointer,
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    wdx: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wNC: cute.Pointer,
    wMeta: cute.Pointer,
    wCMap: cute.Pointer,
    N: I32,
    NP: I32,
    T: I32,
    TC: I32,
    G: I32,
    HD: I32,
    P: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    scale: F32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    tmma_s: cute.TiledMma,
    tmma_o: cute.TiledMma,
    tmma_d: cute.TiledMma,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lt = tid % 128
    role = tid // 128

    smem = utils.SmemAllocator()
    lay_kv = _sw_layout(32, 128)
    lay_q = _sw_layout(16, 128)
    lay_p = _sw_layout(32, 16)
    sKV = smem.allocate_tensor(BF16, cute.make_layout(6 * 4096), byte_alignment=1024)
    sQO = smem.allocate_tensor(BF16, cute.make_layout(NSTG * QO_STAGE), byte_alignment=1024)
    sBUF = smem.allocate_tensor(BF16, cute.make_layout(2 * PX_GROUP), byte_alignment=1024)
    sTA = smem.allocate_tensor(I32, cute.make_layout(TMAX + 8), byte_alignment=16)
    sTT = smem.allocate_tensor(I32, cute.make_layout(TMAX + 8), byte_alignment=16)
    sCL = smem.allocate_tensor(cutlass.Int16, cute.make_layout(TMAX * 8), byte_alignment=16)
    sNK = smem.allocate_tensor(I32, cute.make_layout(16), byte_alignment=16)
    sPos = smem.allocate_tensor(I64, cute.make_layout(2), byte_alignment=16)
    sTL = cute.make_tensor(cute.recast_ptr(sQO.iterator, dtype=I32), cute.make_layout(TMAX))
    sNCs = cute.make_tensor(cute.recast_ptr(sQO.iterator, dtype=I32) + 1024, cute.make_layout(1024))

    wi = tid // 32
    lane = tid - wi * 32
    for lpp in cutlass.range(wi, LP, 12):
        acc = I32(0)
        for bb in cutlass.range(lane, TC, 32):
            acc = acc + wNC[I64(lpp) * I64(TC) + I64(bb)]
        for sh in cutlass.range_constexpr(5):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, 1 << sh)
        if lane == 0:
            sTL[lpp] = acc
    cute.arch.sync_threads()
    if tid == 0:
        tot = I64(0)
        for lpp in cutlass.range(LP):
            tot = tot + I64(sTL[lpp])
        ctot = tot * I64(HD)
        lo = (I64(bid) * ctot) // I64(G)
        hi = (I64(bid + 1) * ctot) // I64(G)
        lpf = I32(0)
        hf = I32(0)
        offf = I64(0)
        fnd1 = I32(0)
        cum1 = I64(0)
        for lpp in cutlass.range(LP):
            tl_ = I64(sTL[lpp])
            blk = I64(HD) * tl_
            if fnd1 == 0:
                if lo < cum1 + blk:
                    fnd1 = I32(1)
                    lpf = lpp
                    hf = I32((lo - cum1) // tl_)
                    offf = (lo - cum1) - I64(hf) * tl_
            cum1 = cum1 + blk
        sNK[8] = lpf
        sNK[9] = hf
        sNK[10] = I32(offf)
        sNK[11] = I32(hi - lo)
        sPos[0] = lo
        sPos[1] = ctot
    cute.arch.sync_threads()
    lp0 = sNK[8]
    for bb in cutlass.range(tid, TC, WS_THR):
        sNCs[bb] = wNC[I64(lp0) * I64(TC) + I64(bb)]
    cute.arch.sync_threads()
    if tid == 0:
        offv = sNK[10]
        bf = I32(0)
        cf = I32(0)
        fnd2 = I32(0)
        cum2 = I32(0)
        for bb in cutlass.range(TC):
            ncb = sNCs[bb]
            if fnd2 == 0:
                if offv < cum2 + ncb:
                    fnd2 = I32(1)
                    bf = bb
                    cf = offv - cum2
            cum2 = cum2 + ncb
        sNK[13] = bf
        sNK[14] = cf
        sNK[15] = I32(0)
        sPos[0] = sPos[0] - I64(cf)
    cute.arch.sync_threads()

    cp_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
    )
    g2s = cute.make_tiled_copy_tv(
        cp_atom, cute.make_layout((16, 8), stride=(8, 1)), cute.make_layout((1, 8))
    )
    C = _Ctx()
    C.sNK, C.sPos, C.sTL, C.sTA, C.sTT, C.sCL = sNK, sPos, sTL, sTA, sTT, sCL
    C.sKV, C.sQO, C.sBUF = sKV, sQO, sBUF
    C.lay_kv, C.lay_q, C.lay_p = lay_kv, lay_q, lay_p
    C.tid, C.role, C.lt, C.bid = tid, role, lt, bid
    C.N, C.NP, C.T, C.TC, C.G, C.HD, C.P, C.LP, C.CAPT, C.CAPE = (
        N,
        NP,
        T,
        TC,
        G,
        HD,
        P,
        LP,
        CAPT,
        CAPE,
    )
    C.npl = I64(NP) * 128
    C.g2s, C.thr_g2s = g2s, g2s.get_slice(lt)
    C.wq, C.wk, C.wv, C.wdo, C.wD, C.wL, C.plb, C.poff, C.wPW, C.ptt, C.ptb = (
        wq,
        wk,
        wv,
        wdo,
        wD,
        wL,
        plb,
        poff,
        wPW,
        ptt,
        ptb,
    )
    C.wdlb, C.wdet, C.wdeb, C.wdx, C.pdk, C.pdv = wdlb, wdet, wdeb, wdx, pdk, pdv
    C.wpK, C.wpV, C.wMeta, C.wCMap = wpK, wpV, wMeta, wCMap
    C.scale = scale
    C.ksl, C.ksp, C.ksh, C.ksr, C.vsl, C.vsp, C.vsh, C.vsr = ksl, ksp, ksh, ksr, vsl, vsp, vsh, vsr
    C.tmma_s, C.tmma_o, C.tmma_d = tmma_s, tmma_o, tmma_d

    while sNK[11] > 0:
        _wunit(C)


@cute.jit
def _wcol_host(
    wq: cute.Pointer,
    wk: cute.Pointer,
    wv: cute.Pointer,
    wdo: cute.Pointer,
    wD: cute.Pointer,
    wL: cute.Pointer,
    plb: cute.Pointer,
    poff: cute.Pointer,
    wPW: cute.Pointer,
    ptt: cute.Pointer,
    ptb: cute.Pointer,
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    wdx: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wNC: cute.Pointer,
    wMeta: cute.Pointer,
    wCMap: cute.Pointer,
    N: I32,
    NP: I32,
    T: I32,
    TC: I32,
    G: I32,
    HD: I32,
    P: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    scale: F32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    stream: cuda.CUstream,
):
    op = warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tmma_s = cute.make_tiled_mma(op, (2, 2, 1), permutation_mnk=(32, 16, 16))
    tmma_o = cute.make_tiled_mma(op, (1, 4, 1), permutation_mnk=(16, 32, 16))
    tmma_d = cute.make_tiled_mma(op, (2, 1, 1), permutation_mnk=(32, 16, 16))
    _wcol_kernel(
        wq,
        wk,
        wv,
        wdo,
        wD,
        wL,
        plb,
        poff,
        wPW,
        ptt,
        ptb,
        wdlb,
        wdet,
        wdeb,
        wdx,
        pdk,
        pdv,
        wpK,
        wpV,
        wNC,
        wMeta,
        wCMap,
        N,
        NP,
        T,
        TC,
        G,
        HD,
        P,
        LP,
        CAPT,
        CAPE,
        scale,
        ksl,
        ksp,
        ksh,
        ksr,
        vsl,
        vsp,
        vsh,
        vsr,
        tmma_s,
        tmma_o,
        tmma_d,
    ).launch(grid=[G, 1, 1], block=[WS_THR, 1, 1], stream=stream)


from periodic_bwd_six_term_persistent import _compile  # noqa: E402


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
    NL, P, HD, N, DH = q.shape
    if DH != 128:
        raise AssertionError
    dev = q.device
    LP = NL * P
    T = (N + 127) // 128
    TC = (N + 31) // 32
    NP = T * 128
    CAPT = int(pt_cols.shape[-1])
    CAPE = int(pt_pair.shape[-1])
    if T > TMAX:
        raise ValueError("N above 32768 is not supported")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    pt_rowptr = pt_rowptr.contiguous()
    pt_cols = pt_cols.contiguous()
    pt_lb = pt_lb.contiguous()
    pt_off = pt_off.contiguous()
    pt_pair = pt_pair.contiguous()
    pt_t = pt_t.contiguous()
    pt_b = pt_b.contiguous()
    pt_counts = pt_counts.contiguous()

    wq = _get_ws("q", (LP, HD, 3, NP, 128), torch.bfloat16, dev)
    wk = _get_ws("k", (LP, HD, 3, NP, 128), torch.bfloat16, dev)
    wv = _get_ws("v", (LP, HD, 3, NP, 128), torch.bfloat16, dev)
    wdo = _get_ws("do", (LP, HD, 3, NP, 128), torch.bfloat16, dev)
    wD = _get_ws("D", (LP, HD, NP), torch.float32, dev)
    wL = _get_ws("L", (LP, HD, NP), torch.float32, dev)
    wPW = _get_ws("pw", (LP, CAPT, 4096), torch.int32, dev)
    wCM = _get_ws("cm", (LP, CAPT), torch.int32, dev)
    wdx = _get_zero_ws("dx", (LP, CAPT, HD, 3, 4096), torch.bfloat16, dev)
    wdlb = _get_ws("dlb", (HD, LP, CAPT, 4096), torch.float32, dev)
    CAPE4 = (CAPE + 3) // 4 * 4
    wdet = _get_ws("de2", (HD, LP, CAPE4, 2), torch.float32, dev)
    wdeb = wdet
    nsm = _num_sms(dev)
    units = LP * HD * TC
    G = nsm if units >= nsm else units * (nsm // units)
    # ONE arena: the split-unit dK / dV partials, cleared with wNZ in one launch
    wpkv = _get_ws("pkv", (2, G, 2, 4096), torch.float32, dev)
    wpK, wpV = wpkv[0], wpkv[1]
    wNZ = _get_ws("nz", (LP * TC + LP * HD * TC + LP * TC * T,), torch.int32, dev)
    from nvalchemi_models.models.chi._kernels import _flat_clear as flat_clear

    # the split-unit partials are summed by the finalize over the CONTIGUOUS CTA range of a unit; a CTA with an empty slice (live chunks < G CTAs: small
    # cells) writes no partial, so every call starts from zeros
    flat_clear.run(wNZ.view(torch.float32), wpkv)  # one launch for both
    wNC = wNZ[: LP * TC]
    wMeta = wNZ[LP * TC : LP * TC + LP * HD * TC]
    wCMap = wNZ[LP * TC + LP * HD * TC :]

    qs, ks, vs = q.stride(), k.stride(), v.stride()
    os_ = o.stride()
    ds_ = do.stride()
    if tuple(os_) != tuple(ds_):
        raise AssertionError
    ls = lse.stride()
    dqs, dks, dvs = dq.stride(), dk.stride(), dv.stride()

    args = (
        _p(q, F32),
        _p(k, F32),
        _p(v, F32),
        _p(o, F32),
        _p(do, F32),
        _p(lse, F32),
        _p(wq, BF16, 16),
        _p(wk, BF16, 16),
        _p(wv, BF16, 16),
        _p(wdo, BF16, 16),
        _p(wD, F32),
        _p(wL, F32),
        _p(pt_counts, I32),
        _p(pt_off, I64, 8),
        _p(pt_pair, I32),
        _p(pt_lb, F32),
        _p(wPW, I32),
        _p(wCM, I32),
        _p(pt_cols, I32),
        _p(wNC, I32),
        _p(wCMap, I32),
        _p(pt_rowptr, I32),
        I32(TC),
        I32(N),
        I32(NP),
        I32(HD),
        I32(P),
        I32(LP),
        I32(CAPT),
        I32(CAPE),
        I64(qs[0]),
        I64(qs[1]),
        I64(qs[2]),
        I64(qs[3]),
        I64(ks[0]),
        I64(ks[1]),
        I64(ks[2]),
        I64(ks[3]),
        I64(vs[0]),
        I64(vs[1]),
        I64(vs[2]),
        I64(vs[3]),
        I64(os_[0]),
        I64(os_[1]),
        I64(os_[2]),
        I64(ls[0]),
        I64(ls[1]),
        stream,
    )
    _compile("prep_tiles", _prep_tiles_host, args)(*args)

    sc = float(scale)
    args = (
        _p(wq, BF16, 16),
        _p(wk, BF16, 16),
        _p(wv, BF16, 16),
        _p(wdo, BF16, 16),
        _p(wD, F32),
        _p(wL, F32),
        _p(pt_lb, F32),
        _p(pt_off, I64, 8),
        _p(wPW, I32),
        _p(pt_t, F32),
        _p(pt_b, F32),
        _p(wdlb, F32),
        _p(wdet, F32, 16),
        _p(wdeb, F32, 16),
        _p(wdx, BF16, 16),
        _p(dk, F32),
        _p(dv, F32),
        _p(wpK, F32),
        _p(wpV, F32),
        _p(wNC, I32),
        _p(wMeta, I32),
        _p(wCMap, I32),
        I32(N),
        I32(NP),
        I32(T),
        I32(TC),
        I32(G),
        I32(HD),
        I32(P),
        I32(LP),
        I32(CAPT),
        I32(CAPE),
        F32(sc),
        I64(dks[0]),
        I64(dks[1]),
        I64(dks[2]),
        I64(dks[3]),
        I64(dvs[0]),
        I64(dvs[1]),
        I64(dvs[2]),
        I64(dvs[3]),
        stream,
    )
    _compile("wcol_big", _wcol_host, args)(*args)

    RH = _pick_rh(T, HD, LP, nsm)
    NQ = 2
    NROW = T * (128 // RH) * HD * NQ * LP
    nfin = max(CAPT * 1024, (CAPE + 3) // 4, HD * TC * 1024)
    NFB = (nfin + 127) // 128 if RH == 64 else 0
    if RH == 64 and NROW + NFB * LP > 0x7FFFFFFF:
        RH = 128
        NQ = 2
        NROW = T * (128 // RH) * HD * NQ * LP
        NFB = 0
    fargs = (
        _p(wdlb, F32),
        _p(wdet, F32, 16),
        _p(wdeb, F32, 16),
        _p(pt_counts, I32),
        _p(wCM, I32),
        _p(dlb, F32),
        _p(dent_t, F32, 16),
        _p(dent_b, F32, 16),
        _p(wpK, F32),
        _p(wpV, F32),
        _p(wMeta, I32),
        _p(dk, F32),
        _p(dv, F32),
    )
    sargs = (
        I64(dks[0]),
        I64(dks[1]),
        I64(dks[2]),
        I64(dks[3]),
        I64(dvs[0]),
        I64(dvs[1]),
        I64(dvs[2]),
        I64(dvs[3]),
    )
    args = (
        (
            _p(wdx, BF16, 16),
            _p(wk, BF16, 16),
            _p(pt_rowptr, I32),
            _p(pt_cols, I32),
            _p(wCM, I32),
            _p(dq, F32),
            I32(N),
            I32(NP),
            I32(T),
            I32(HD),
            I32(P),
            I32(CAPT),
            F32(sc),
            I64(dqs[0]),
            I64(dqs[1]),
            I64(dqs[2]),
            I64(dqs[3]),
        )
        + fargs
        + (I32(LP), I32(CAPE), I32(TC))
        + sargs
        + (I32(NROW), I32(NFB), stream)
    )
    _compile("rowfin%d_q2" % RH, _rowfin_host, args + (RH, NQ, 0))(*args)
    if RH == 128:
        args = (
            fargs
            + (I32(HD), I32(LP), I32(CAPT), I32(CAPE), I32(N), I32(TC), I32(P), F32(sc))
            + sargs
            + (I32((nfin + 255) // 256), stream)
        )
        _compile("fin", _fin_host, args)(*args)
