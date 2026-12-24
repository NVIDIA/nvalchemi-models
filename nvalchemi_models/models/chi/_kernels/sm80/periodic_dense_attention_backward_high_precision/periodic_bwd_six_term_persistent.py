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
    _fork,
    _get_ws,
    _get_zero_ws,
    _join,
    _num_sms,
    _p,
    _pick_rh,
    _prep_tiles_host,
    _rowfin_host,
    _sw_layout,
)

WS_THR = 512
BAR_SDF = 1
BAR_PXF = 3
BAR_EW = 5
BAR_MMA = 7
BAR_FREE = 8
NSTG = 4
QO_STAGE = 6 * 2048
PX_GROUP = 8 * 512
TMAX_WS = 64


def _gemm6x4(tmma, a, A, B, k):
    cute.gemm(tmma, a[3], A[2][None, None, k], B[0][None, None, k], a[3])
    cute.gemm(tmma, a[2], A[1][None, None, k], B[1][None, None, k], a[2])
    cute.gemm(tmma, a[1], A[1][None, None, k], B[0][None, None, k], a[1])
    cute.gemm(tmma, a[0], A[0][None, None, k], B[0][None, None, k], a[0])
    cute.gemm(tmma, a[2], A[0][None, None, k], B[2][None, None, k], a[2])
    cute.gemm(tmma, a[1], A[0][None, None, k], B[1][None, None, k], a[1])


def _gemm6x2(tmma, a, A, B, k):
    cute.gemm(tmma, a[1], A[2][None, None, k], B[0][None, None, k], a[1])
    cute.gemm(tmma, a[0], A[0][None, None, k], B[0][None, None, k], a[0])
    cute.gemm(tmma, a[1], A[1][None, None, k], B[1][None, None, k], a[1])
    cute.gemm(tmma, a[1], A[0][None, None, k], B[2][None, None, k], a[1])
    cute.gemm(tmma, a[1], A[1][None, None, k], B[0][None, None, k], a[1])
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
    aoff = cute.assume(M.tsd * 12288 + M.kh * 2048, divby=2048)
    boff = cute.assume(stage * QO_STAGE + M.tsd * 6144 + M.kh * 1024, divby=1024)
    sA = [cute.make_tensor(M.sKV.iterator + aoff + pl * 4096, M.lay_kvh) for pl in range(3)]
    sB = [cute.make_tensor(M.sQO.iterator + boff + pl * 2048, M.lay_qh) for pl in range(3)]
    sAc = [M.cpA_d.partition_S(sA[i]) for i in range(3)]
    sBc = [M.cpB_d.partition_S(sB[i]) for i in range(3)]
    for z in cutlass.range_constexpr(2):
        M.aD[z].fill(0.0)
    for pl in cutlass.range_constexpr(3):
        cute.copy(M.tcpA_d, sAc[pl][None, None, 0], M.rAc[pl][None, None, 0])
        cute.copy(M.tcpB_d, sBc[pl][None, None, 0], M.rBc[pl][None, None, 0])
    for kk in cutlass.range_constexpr(4):
        if kk + 1 < 4:
            for pl in cutlass.range_constexpr(3):
                cute.copy(M.tcpA_d, sAc[pl][None, None, kk + 1], M.rAc[pl][None, None, kk + 1])
                cute.copy(M.tcpB_d, sBc[pl][None, None, kk + 1], M.rBc[pl][None, None, kk + 1])
        _gemm6x2(M.tmma_d, M.aD, M.rA, M.rB, kk)
    for e in cutlass.range_constexpr(cute.size(M.aD[0])):
        M.aD[1][e] = M.aD[1][e] + M.aD[0][e]


def _sd_layout():
    return cute.make_composed_layout(
        cute.make_swizzle(1, 3, 2), 0, cute.make_layout((32, 16), stride=(16, 1))
    )


@cute.jit
def _mma_store_sd(M, g):
    sdw = cute.make_tensor(
        cute.recast_ptr(M.sBUF.iterator + cute.assume(g * PX_GROUP, divby=512), dtype=F32)
        + cute.assume((M.tsd * 2 + M.kh) * 512, divby=512),
        _sd_layout(),
    )
    cute.copy(M.tcpSD, M.cpSD.retile(M.aD[1]), M.cpSD.partition_D(sdw))


@cute.jit
def _mma_dvdk(M, stage, g):
    pbase = M.sBUF.iterator + cute.assume(g * PX_GROUP + M.yw * 1536, divby=512)
    sbase = M.sQO.iterator + cute.assume(stage * QO_STAGE + (1 - M.yw) * 6144, divby=2048)
    tl = cute.make_layout((128, 16), stride=(16, 1))
    sP = [cute.make_tensor(pbase + pl * 512, M.lay_p) for pl in range(3)]
    sOt = [cute.composition(cute.make_tensor(sbase + pl * 2048, M.lay_q), tl) for pl in range(3)]
    sPc = [M.cpA_o.partition_S(sP[i]) for i in range(3)]
    sOtc = [M.cpB_o.partition_S(sOt[i]) for i in range(3)]
    for pl in cutlass.range_constexpr(3):
        cute.copy(M.tcpA_o, sPc[pl][None, None, 0], M.rPc[pl][None, None, 0])
    rB = M.rOt[0]
    cute.copy(M.tcpB_o, sOtc[2][None, None, 0], M.rOtc[0][None, None, 0])
    cute.gemm(M.tmma_o, M.acc, M.rP[0][None, None, 0], rB[None, None, 0], M.acc)
    cute.copy(M.tcpB_o, sOtc[1][None, None, 0], M.rOtc[0][None, None, 0])
    cute.gemm(M.tmma_o, M.acc, M.rP[1][None, None, 0], rB[None, None, 0], M.acc)
    cute.gemm(M.tmma_o, M.acc, M.rP[0][None, None, 0], rB[None, None, 0], M.acc)
    cute.copy(M.tcpB_o, sOtc[0][None, None, 0], M.rOtc[0][None, None, 0])
    cute.gemm(M.tmma_o, M.acc, M.rP[2][None, None, 0], rB[None, None, 0], M.acc)
    cute.gemm(M.tmma_o, M.acc, M.rP[1][None, None, 0], rB[None, None, 0], M.acc)
    cute.gemm(M.tmma_o, M.acc, M.rP[0][None, None, 0], rB[None, None, 0], M.acc)


@cute.jit
def _x_role(M, nc):
    bar_m = pipeline.NamedBarrier(barrier_id=BAR_MMA, num_threads=128)
    if nc > 0:
        _mma_issue(M, 0, 0)
    cute.arch.cp_async_commit_group()
    if nc > 1:
        _mma_issue(M, 1, 1)
    cute.arch.cp_async_commit_group()
    for n in cutlass.range(nc):
        g = n & 1
        stage = n & 3
        cute.arch.cp_async_wait_group(1)
        bar_m.arrive_and_wait()
        _mma_sd(M, stage)
        if n >= 2:
            pipeline.NamedBarrier(barrier_id=BAR_FREE + g, num_threads=384).arrive_and_wait()
        _mma_store_sd(M, g)
        pipeline.NamedBarrier(barrier_id=BAR_SDF + g, num_threads=256).arrive()
        if n + 2 < nc:
            _mma_issue(M, n + 2, (n + 2) & 3)
        cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)


@cute.jit
def _y_role(M, nc):
    for n in cutlass.range(nc):
        g = n & 1
        pipeline.NamedBarrier(barrier_id=BAR_PXF + g, num_threads=256).arrive_and_wait()
        _mma_dvdk(M, n & 3, g)
        if n + 2 < nc:
            pipeline.NamedBarrier(barrier_id=BAR_FREE + g, num_threads=384).arrive()


@cute.jit
def _st_ent(wde, wo, gpe, c2):
    v = cute.make_rmem_tensor((2,), F32)
    v[0] = gpe * c2
    v[1] = gpe
    cute.autovec_copy(v, cute.make_tensor(wde + cute.assume(wo * 2, divby=2), cute.make_layout(2)))


@cute.jit
def _ew_meta(E, n, mLB, mW, mL, mD, mE):
    code = I32(E.sCL[E.c0 + n])
    k = code >> 4
    c = code & 15
    a = E.sTA[k] & 0xFF
    t = E.sTT[k] & 0xFFFFFF
    toff = (E.lpT + I64(t)) * 4096 + I64(c * 512)
    pLB = E.plb + toff
    pW = E.wPW + toff
    mE[0] = I32(E.poff[E.lpT1 + I64(t)])
    mE[1] = t
    mE[2] = c
    for e in cutlass.range_constexpr(4):
        crd = E.tScS[e]
        o = crd[1] * 32 + crd[0]
        mLB[e] = pLB[o]
        mW[e] = pW[o]
    roff = cute.assume(E.rowbase + I64(a * 128 + c * 16 + E.tScS[0][1]), divby=2)
    cute.autovec_copy(cute.make_tensor(E.wL + roff, cute.make_layout(2)), mL)
    cute.autovec_copy(cute.make_tensor(E.wD + roff, cute.make_layout(2)), mD)


@cute.jit
def _split3v(x, r0, r1, r2):
    xv = x.load()
    h = xv.to(BF16)
    d1 = xv - h.to(F32)
    m = d1.to(BF16)
    d2 = d1 - m.to(F32)
    r0.store(h)
    r1.store(m)
    r2.store(d2.to(BF16))


@cute.jit
def _ew_chunk(E, eg, n, nc):
    nn = n + 2
    if nn >= nc:
        nn = n
    _ew_meta(E, nn, E.nLB, E.nW, E.nL, E.nD, E.nE)
    t = E.mE[1]
    c = E.mE[2]
    mLB = E.mLB
    mW = E.mW
    mL = E.mL
    mD = E.mD
    et = E.mE[0]
    pT = E.ptt + (E.lpE + I64(et))
    pB = E.ptb + (E.lpE + I64(et))
    pDE = E.wdet + ((E.hpE2 + I64(et)) * 2)
    mT0 = cute.make_rmem_tensor((4,), F32)
    mB0 = cute.make_rmem_tensor((4,), F32)
    rT = cute.make_rmem_tensor((4,), F32)
    rB = cute.make_rmem_tensor((4,), F32)
    for e in cutlass.range_constexpr(4):
        t0 = F32(0.0)
        b0 = F32(0.0)
        t1 = F32(0.0)
        b1 = F32(0.0)
        w = mW[e]
        if (w >> 20) > 0:
            eo = w & 0xFFFFF
            t0 = pT[eo]
            b0 = pB[eo]
            if (w >> 20) > 1:
                t1 = pT[eo + 1]
                b1 = pB[eo + 1]
        mT0[e] = t0
        mB0[e] = b0
        rT[e] = t1
        rB[e] = b1
    scale = E.scale
    accS = cute.make_rmem_tensor((4,), F32)
    accP = cute.make_rmem_tensor((4,), F32)
    pipeline.NamedBarrier(barrier_id=BAR_SDF + eg, num_threads=256).arrive_and_wait()
    sdl = _sd_layout()
    sdb = cute.recast_ptr(E.sBUF.iterator + cute.assume(eg * PX_GROUP, divby=512), dtype=F32)
    vS0 = cute.make_rmem_tensor(E.shpC, F32)
    vS1 = cute.make_rmem_tensor(E.shpC, F32)
    vP0 = cute.make_rmem_tensor(E.shpC, F32)
    vP1 = cute.make_rmem_tensor(E.shpC, F32)
    cute.copy(E.tcpSD, E.cpSD.partition_S(cute.make_tensor(sdb, sdl)), E.cpSD.retile(vS0))
    cute.copy(E.tcpSD, E.cpSD.partition_S(cute.make_tensor(sdb + 512, sdl)), E.cpSD.retile(vS1))
    cute.copy(E.tcpSD, E.cpSD.partition_S(cute.make_tensor(sdb + 1024, sdl)), E.cpSD.retile(vP0))
    cute.copy(E.tcpSD, E.cpSD.partition_S(cute.make_tensor(sdb + 1536, sdl)), E.cpSD.retile(vP1))
    for e in cutlass.range_constexpr(4):
        accS[e] = vS0[e] + vS1[e]
        accP[e] = vP0[e] + vP1[e]
    pipeline.NamedBarrier(barrier_id=BAR_EW + eg, num_threads=128).arrive_and_wait()
    rPf = E.rPf
    rXf = E.rXf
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
        Lv = mL[e % 2]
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
        pc = cute.math.exp2(c2 + mLB[e] - Lv, approx=True, ftz=True)
        dd = dp - mD[e % 2]
        gd = dd * LN2
        sa = F32(0.0)
        sb = F32(0.0)
        w = mW[e]
        cnt = w >> 20
        if cnt > 0:
            te = mT0[e]
            pe = cute.math.exp2(te * c2 + mB0[e] - Lv, approx=True, ftz=True)
            sa = pe
            sb = te * pe
            gpe = gd * pe
            wo = w & 0xFFFFF
            _st_ent(pDE, wo, gpe, c2)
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
                eo = (w & 0xFFFFF) + r + 1
                tq = pT[eo]
                bq = pB[eo]
            nT[e] = tq
            nB[e] = bq
        for e in cutlass.range_constexpr(4):
            w = mW[e]
            if r < (w >> 20):
                te = rT[e]
                c2 = sC2[e]
                pe = cute.math.exp2(te * c2 + rB[e] - mL[e % 2], approx=True, ftz=True)
                sSA[e] = sSA[e] + pe
                sSB[e] = sSB[e] + te * pe
                gpe = sGD[e] * pe
                wo = (w & 0xFFFFF) + r
                _st_ent(pDE, wo, gpe, c2)
        for e in cutlass.range_constexpr(4):
            rT[e] = nT[e]
            rB[e] = nB[e]
    vlb = cute.make_rmem_tensor((4,), F32)
    vP = cute.make_rmem_tensor(E.shpC, F32)
    vX = cute.make_rmem_tensor(E.shpC, F32)
    for e in cutlass.range_constexpr(4):
        _ = E.tScS[e]
        pc = sPC[e]
        vP[e] = pc + sSA[e]
        vX[e] = sDD[e] * (pc + sSB[e]) * sCD[e]
        vlb[e] = sGD[e] * pc
    _split3v(vP, rPf[0], rPf[1], rPf[2])
    _split3v(vX, rXf[0], rXf[1], rXf[2])
    lbq = (E.hpT + I64(t)) * 4096 + I64((c * 128 + E.lt) * 4)
    cute.autovec_copy(
        vlb, cute.make_tensor(E.wdlb + cute.assume(lbq, divby=4), cute.make_layout(4))
    )
    pbase = E.sBUF.iterator + cute.assume(eg * PX_GROUP, divby=512)
    for pl in cutlass.range_constexpr(3):
        sP = cute.make_tensor(pbase + pl * 512, E.lay_p)
        sX = cute.make_tensor(pbase + 1536 + pl * 512, E.lay_p)
        cute.copy(E.tcpC, E.cpC.retile(rPf[pl]), E.cpC.partition_D(sP))
        cute.copy(E.tcpC, E.cpC.retile(rXf[pl]), E.cpC.partition_D(sX))
    pipeline.NamedBarrier(barrier_id=BAR_EW + eg, num_threads=128).arrive_and_wait()
    xbase = (((E.lpT + I64(t)) * I64(E.HD) + I64(E.h)) * 3) * 4096 + I64(c * 16)
    for rr in cutlass.range_constexpr(2):
        q = E.lt + rr * 128
        if q < 192:
            pl = q >> 6
            j = (q >> 1) & 31
            hf = q & 1
            so = 1536 + pl * 512 + j * 16 + ((hf ^ ((j >> 2) & 1)) << 3)
            vx = cute.make_rmem_tensor((8,), BF16)
            cute.autovec_copy(
                cute.make_tensor(pbase + cute.assume(so, divby=8), cute.make_layout(8)), vx
            )
            go = xbase + I64(pl * 4096 + j * 128 + hf * 8)
            cute.autovec_copy(
                vx, cute.make_tensor(E.wdx + cute.assume(go, divby=8), cute.make_layout(8))
            )
    pipeline.NamedBarrier(barrier_id=BAR_PXF + eg, num_threads=256).arrive()
    if n + 2 < nc:
        pipeline.NamedBarrier(barrier_id=BAR_FREE + eg, num_threads=384).arrive()
    for e in cutlass.range_constexpr(4):
        mLB[e] = E.nLB[e]
        mW[e] = E.nW[e]
    for e in cutlass.range_constexpr(2):
        mL[e] = E.nL[e]
        mD[e] = E.nD[e]
    for e in cutlass.range_constexpr(3):
        E.mE[e] = E.nE[e]


@cute.jit
def _ew_role(E, eg, nc):
    if eg < nc:
        _ew_meta(E, eg, E.mLB, E.mW, E.mL, E.mD, E.mE)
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
    PF = C.PF
    lp = sNK[8]
    h = sNK[9]
    b = sNK[13]
    c0 = sNK[14]
    li = lp // P
    p = lp - li * P
    kvpf = I32(0)
    if cutlass.const_expr(PF):
        kvpf = sNK[2]
    if kvpf == 0:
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
        tmma_d = c_tmma_d
        M.tmma_d = tmma_d
        M.tsd = lt // 64
        M.kh = (lt // 32) % 2
        M.lay_kvh = _sw_layout(32, 64)
        M.lay_qh = _sw_layout(16, 64)
        thr_d = tmma_d.get_slice(lt % 32)
        ldA = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16)
        ldB4 = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16)
        M.tcpA_d = cute.make_tiled_copy_A(ldA, tmma_d)
        M.tcpB_d = cute.make_tiled_copy_B(ldB4, tmma_d)
        M.cpA_d = M.tcpA_d.get_slice(lt % 32)
        M.cpB_d = M.tcpB_d.get_slice(lt % 32)
        sK0 = cute.make_tensor(sKV.iterator, M.lay_kvh)
        sQ0 = cute.make_tensor(sQO.iterator, M.lay_qh)
        M.rA = [thr_d.make_fragment_A(thr_d.partition_A(sK0)) for _ in range(3)]
        M.rB = [thr_d.make_fragment_B(thr_d.partition_B(sQ0)) for _ in range(3)]
        M.rAc = [M.cpA_d.retile(M.rA[i]) for i in range(3)]
        M.rBc = [M.cpB_d.retile(M.rB[i]) for i in range(3)]
        M.aD = [cute.make_rmem_tensor(thr_d.partition_shape_C((32, 16)), F32) for _ in range(2)]
        M.tDcD = thr_d.partition_C(cute.make_identity_tensor((32, 16)))
        M.tcpSD = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=64), tmma_d
        )
        M.cpSD = M.tcpSD.get_slice(lt % 32)
        _x_role(M, cnt)
        if cutlass.const_expr(PF):
            pipeline.NamedBarrier(barrier_id=BAR_MMA, num_threads=128).arrive_and_wait()
            pf = I32(0)
            if sNK[11] - cnt > 0:
                bn = b + 1
                hn = h
                lpn = lp
                if bn == TC:
                    bn = I32(0)
                    hn = h + 1
                    if hn == HD:
                        hn = I32(0)
                        lpn = lp + 1
                kvn = ((I64(lpn) * I64(HD) + I64(hn)) * 3 * I64(NP) + I64(bn) * 32) * 128
                for pl in cutlass.range_constexpr(3):
                    offn = cute.assume(kvn + I64(pl) * c_npl, divby=8)
                    gKn = cute.make_tensor(
                        c_wk + offn, cute.make_layout((32, 128), stride=(128, 1))
                    )
                    gVn = cute.make_tensor(
                        c_wv + offn, cute.make_layout((32, 128), stride=(128, 1))
                    )
                    cute.copy(
                        c_g2s,
                        c_thr_g2s.partition_S(gKn),
                        c_thr_g2s.partition_D(cute.make_tensor(sKV.iterator + pl * 4096, lay_kv)),
                    )
                    cute.copy(
                        c_g2s,
                        c_thr_g2s.partition_S(gVn),
                        c_thr_g2s.partition_D(
                            cute.make_tensor(sKV.iterator + (3 + pl) * 4096, lay_kv)
                        ),
                    )
                pf = I32(1)
            cute.arch.cp_async_commit_group()
            if lt == 0:
                sNK[2] = pf
    if role == 3:
        M = _Ctx()
        M.sBUF, M.sQO = sBUF, sQO
        M.lay_q, M.lay_p = lay_q, lay_p
        tmma_o = c_tmma_o
        M.tmma_o = tmma_o
        M.yw = lt // 64
        thr_o = tmma_o.get_slice(lt % 64)
        ldA = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16)
        ldBt = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16)
        M.tcpA_o = cute.make_tiled_copy_A(ldA, tmma_o)
        M.tcpB_o = cute.make_tiled_copy_B(ldBt, tmma_o)
        M.cpA_o = M.tcpA_o.get_slice(lt % 64)
        M.cpB_o = M.tcpB_o.get_slice(lt % 64)
        sQ0 = cute.make_tensor(sQO.iterator, lay_q)
        sP0 = cute.make_tensor(sBUF.iterator, lay_p)
        sQt0 = cute.composition(sQ0, cute.make_layout((128, 16), stride=(16, 1)))
        M.rP = [thr_o.make_fragment_A(thr_o.partition_A(sP0)) for _ in range(3)]
        M.rOt = [thr_o.make_fragment_B(thr_o.partition_B(sQt0)) for _ in range(1)]
        M.rPc = [M.cpA_o.retile(M.rP[i]) for i in range(3)]
        M.rOtc = [M.cpB_o.retile(M.rOt[i]) for i in range(1)]
        M.acc = cute.make_rmem_tensor(thr_o.partition_shape_C((32, 128)), F32)
        M.acc.fill(0.0)
        tOcO = thr_o.partition_C(cute.make_identity_tensor((32, 128)))

        _y_role(M, cnt)

        nc = sNK[5]
        c1 = sNK[6]
        if c0 == 0 and c1 == nc:
            if cutlass.const_expr(C.VEC):
                obase = I64(li) * c_vsl + I64(p) * c_vsp + I64(h) * c_vsh
                ob = c_pdv
                osr = c_vsr
                osc = F32(1.0)
                if M.yw == 1:
                    obase = I64(li) * c_ksl + I64(p) * c_ksp + I64(h) * c_ksh
                    ob = c_pdk
                    osr = c_ksr
                    osc = c_scale
                for e2 in cutlass.range_constexpr(cute.size(M.acc) // 2):
                    crd = tOcO[2 * e2]
                    col = b * 32 + crd[0]
                    if col < N:
                        v2 = cute.make_rmem_tensor((2,), F32)
                        v2[0] = M.acc[2 * e2] * osc
                        v2[1] = M.acc[2 * e2 + 1] * osc
                        oo = cute.assume(obase + I64(col) * osr + I64(crd[1]), divby=2)
                        cute.autovec_copy(v2, cute.make_tensor(ob + oo, cute.make_layout(2)))
            else:
                ob = c_pdv + (I64(li) * c_vsl + I64(p) * c_vsp + I64(h) * c_vsh)
                osr = c_vsr
                osc = F32(1.0)
                if M.yw == 1:
                    ob = c_pdk + (I64(li) * c_ksl + I64(p) * c_ksp + I64(h) * c_ksh)
                    osr = c_ksr
                    osc = c_scale
                for e in cutlass.range_constexpr(cute.size(M.acc)):
                    crd = tOcO[e]
                    j = crd[0]
                    d = crd[1]
                    col = b * 32 + j
                    if col < N:
                        ob[I64(col) * osr + I64(d)] = M.acc[e] * osc
        else:
            slot = I32(1)
            if sNK[15] == 0:
                slot = I32(0)
            pbase = (I64(bid) * 2 + I64(slot)) * 4096
            pw = c_wpV
            if M.yw == 1:
                pw = c_wpK
            for e2 in cutlass.range_constexpr(cute.size(M.acc) // 2):
                crd = tOcO[2 * e2]
                v2 = cute.make_rmem_tensor((2,), F32)
                v2[0] = M.acc[2 * e2]
                v2[1] = M.acc[2 * e2 + 1]
                po_ = cute.assume(pbase + I64(crd[0] * 128 + crd[1]), divby=2)
                cute.autovec_copy(v2, cute.make_tensor(pw + po_, cute.make_layout(2)))
    if role == 1 or role == 2:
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
        E.shpC = thr_s.partition_shape_C((32, 16))
        E.tcpSD = cute.make_tiled_copy_C(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=64), c_tmma_s
        )
        E.cpSD = E.tcpSD.get_slice(lt)
        E.rPf = [cute.make_rmem_tensor(thr_s.partition_shape_C((32, 16)), BF16) for _ in range(3)]
        E.rXf = [cute.make_rmem_tensor(thr_s.partition_shape_C((32, 16)), BF16) for _ in range(3)]
        E.lpT = I64(lp) * I64(CAPT)
        E.lpT1 = I64(lp) * (I64(CAPT) + 1)
        E.lpE = I64(lp) * I64(CAPE)
        E.hpE2 = E.hp * (((I64(CAPE) + 3) // 4) * 4)
        E.hpT = E.hp * I64(CAPT)
        E.mLB, E.mW, E.mL, E.mD = (
            cute.make_rmem_tensor((4,), F32),
            cute.make_rmem_tensor((4,), I32),
            cute.make_rmem_tensor((2,), F32),
            cute.make_rmem_tensor((2,), F32),
        )
        E.nLB, E.nW, E.nL, E.nD = (
            cute.make_rmem_tensor((4,), F32),
            cute.make_rmem_tensor((4,), I32),
            cute.make_rmem_tensor((2,), F32),
            cute.make_rmem_tensor((2,), F32),
        )
        E.mE = cute.make_rmem_tensor((3,), I32)
        E.nE = cute.make_rmem_tensor((3,), I32)
        _ew_role(E, role - 1, cnt)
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
    PF: cutlass.Constexpr[int],
    VEC: cutlass.Constexpr[int],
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
    sTA = smem.allocate_tensor(I32, cute.make_layout(TMAX_WS + 8), byte_alignment=16)
    sTT = smem.allocate_tensor(I32, cute.make_layout(TMAX_WS + 8), byte_alignment=16)
    sCL = smem.allocate_tensor(cutlass.Int16, cute.make_layout(TMAX_WS * 8), byte_alignment=16)
    sNK = smem.allocate_tensor(I32, cute.make_layout(16), byte_alignment=16)
    sPos = smem.allocate_tensor(I64, cute.make_layout(2), byte_alignment=16)
    sTL = cute.make_tensor(cute.recast_ptr(sQO.iterator, dtype=I32), cute.make_layout(TMAX))
    sNCs = cute.make_tensor(cute.recast_ptr(sQO.iterator, dtype=I32) + 1024, cute.make_layout(1024))

    wi = tid // 32
    lane = tid - wi * 32
    for lpp in cutlass.range(wi, LP, 16):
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
    if cutlass.const_expr(PF):
        if wi == 0:
            lp0 = sNK[8]
            offv = sNK[10]
            cum = I32(0)
            bf = I32(0)
            cf = I32(0)
            fnd = I32(0)
            for base in cutlass.range(0, TC, 32):
                bb = base + lane
                ncb = I32(0)
                if bb < TC:
                    ncb = wNC[I64(lp0) * I64(TC) + I64(bb)]
                x = ncb
                for sh in cutlass.range_constexpr(5):
                    y = cute.arch.shuffle_sync_up(x, 1 << sh)
                    if lane >= (1 << sh):
                        x = x + y
                btot = cute.arch.shuffle_sync(x, 31)
                if fnd == 0:
                    if offv < cum + btot:
                        kq = cute.arch.popc(cute.arch.vote_ballot_sync(cum + x <= offv))
                        exb = cute.arch.shuffle_sync(x - ncb, kq & 31)
                        bf = base + kq
                        cf = offv - cum - exb
                        fnd = I32(1)
                cum = cum + btot
            if lane == 0:
                sNK[2] = I32(0)
                sNK[13] = bf
                sNK[14] = cf
                sNK[15] = I32(0)
                sPos[0] = sPos[0] - I64(cf)
    else:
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
    C.PF = PF
    C.VEC = VEC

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
    PF: cutlass.Constexpr[int],
    VEC: cutlass.Constexpr[int],
):
    op = warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tmma_s = cute.make_tiled_mma(op, (2, 2, 1), permutation_mnk=(32, 16, 16))
    tmma_o = cute.make_tiled_mma(op, (1, 2, 1), permutation_mnk=(16, 32, 16))
    tmma_d = cute.make_tiled_mma(op, (1, 1, 1), permutation_mnk=(16, 16, 16))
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
        PF,
        VEC,
    ).launch(grid=[G, 1, 1], block=[WS_THR, 1, 1], stream=stream)


_compiled = {}


def _compile(name, fn, args):
    c = _compiled.get(name)
    if c is None:
        c = cute.compile(fn, *args)
        _compiled[name] = c
    return c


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
    if T > TMAX_WS:
        raise ValueError("ws_pers handles N <= 8192 only (larger N runs persistent_large_n)")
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
    ovec = (
        1
        if all(int(s) % 2 == 0 for x in (dq, dk, dv) for s in x.stride()[:4])
        and all(x.data_ptr() % 16 == 0 for x in (dq, dk, dv))
        else 0
    )
    oal = 8 if ovec else 4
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
        _p(wD, F32, 16),
        _p(wL, F32, 16),
        _p(pt_lb, F32),
        _p(pt_off, I64, 8),
        _p(wPW, I32),
        _p(pt_t, F32),
        _p(pt_b, F32),
        _p(wdlb, F32, 16),
        _p(wdet, F32, 16),
        _p(wdeb, F32, 16),
        _p(wdx, BF16, 16),
        _p(dk, F32, oal),
        _p(dv, F32, oal),
        _p(wpK, F32, 16),
        _p(wpV, F32, 16),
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
    pf = 1 if N > 4096 else 0
    _compile("wcol_pf%d_v%d" % (pf, ovec), _wcol_host, args + (pf, ovec))(*args)

    RH = _pick_rh(T, HD, LP, nsm)
    n64 = T * 2 * HD * 2 * LP
    NQ = 4 if RH == 64 and 64 <= n64 <= 160 else 2
    NROW = T * (128 // RH) * HD * NQ * LP
    nfin = max(CAPT * 1024, (CAPE + 3) // 4, HD * TC * 1024)
    NFB = (nfin + 127) // 128 if RH == 64 else 0
    if RH == 64 and NROW + NFB * LP > 0x7FFFFFFF:
        RH = 128
        NQ = 2
        NROW = T * (128 // RH) * HD * NQ * LP
        NFB = 0
    fargs = (
        _p(wdlb, F32, 16),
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
    if N >= 512:
        side, ev_j = _fork(dev)
        args = (
            (
                _p(wdx, BF16, 16),
                _p(wk, BF16, 16),
                _p(pt_rowptr, I32),
                _p(pt_cols, I32),
                _p(wCM, I32),
                _p(dq, F32, oal),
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
            + (I32(NROW), I32(0), stream)
        )
        _compile("rowfin%d_q%d_a16_v%d" % (RH, NQ, ovec), _rowfin_host, args + (RH, NQ, ovec))(
            *args
        )
        fa = (
            fargs
            + (I32(HD), I32(LP), I32(CAPT), I32(CAPE), I32(N), I32(TC), I32(P), F32(sc))
            + sargs
            + (I32((nfin + 255) // 256), cuda.CUstream(side.cuda_stream))
        )
        _compile("fin_a16", _fin_host, fa)(*fa)
        _join(dev, side, ev_j)
    else:
        args = (
            (
                _p(wdx, BF16, 16),
                _p(wk, BF16, 16),
                _p(pt_rowptr, I32),
                _p(pt_cols, I32),
                _p(wCM, I32),
                _p(dq, F32, oal),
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
        _compile("rowfin%d_q%d_a16_v%d" % (RH, NQ, ovec), _rowfin_host, args + (RH, NQ, ovec))(
            *args
        )
        if RH == 128:
            args = (
                fargs
                + (I32(HD), I32(LP), I32(CAPT), I32(CAPE), I32(N), I32(TC), I32(P), F32(sc))
                + sargs
                + (I32((nfin + 255) // 256), stream)
            )
            _compile("fin_a16", _fin_host, args)(*args)
