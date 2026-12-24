# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.base_dsl.array import LoadCacheModifier
from cutlass.cute.nvgpu import warp
from cutlass.experimental import primitives as _prims

DH = 128
RT = 128
CT = 32
NWARP = RT // 16
PLD = DH + 8
TS = RT * CT
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
CAP_KNEE = 8.0
CAP_W = 2.0
CMB_THR = 256
NMW = 4
NBW = 4
MMA_THR = NMW * 32
BAND_THR = NBW * 32
NTHR_ALL = MMA_THR + BAND_THR
BAR_MMA = 1
BAR_BAND = 2
BAR_RDY = 3
BAR_BND = 5


@cute.jit
def _cpa16(dst, src):
    _prims.cp_async_shared_global(dst, src, 16, LoadCacheModifier("cg"))


@cute.jit
def _logit_cap(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(CAP_KNEE)) * Float32(-2.0 * LOG2E / CAP_W), fastmath=True)
    y = Float32(CAP_KNEE) + Float32(CAP_W) * ((Float32(1.0) - e) / (Float32(1.0) + e))
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(CAP_KNEE) else ys


@cute.jit
def _sw(r, c):
    return r * CT + (c ^ (r & 3) << 3)


@cute.jit
def _ctz(x):
    return Int32(31) - Int32(cute.arch.clz(x & Int32(0) - x))


@cute.jit
def _align_cut(mPair, ent_base: Int64, e_lo: Int32, e_hi: Int32, part: Int32, lane):
    cut = e_lo + Int32(Int64(e_hi - e_lo) * Int64(part) // Int64(NBW))
    if (cut > e_lo) & (cut < e_hi):
        key = mPair[ent_base + Int64(cut - 1)]
        done = Int32(0)
        while (cut < e_hi) & (done == 0):
            ei = cut + lane
            pr = mPair[ent_base + Int64(ei)] if ei < e_hi else key + Int32(1)
            mask = cute.arch.vote_ballot_sync(pr != key)
            if mask != 0:
                cut = cut + _ctz(mask)
                done = Int32(1)
            else:
                cut = cut + Int32(32)
        cut = cut if cut < e_hi else e_hi
    return cut


@cute.jit
def _fold(fpr, ftt, fbb, i0, lo, hi, lane, sC2, cpb, sAcc, scr, FIRST: cutlass.Constexpr[bool]):
    fky = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    fsl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    fcs = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    nk = Int32(-1) - lane
    for u in cutlass.range_constexpr(4):
        e = i0 + u
        if cutlass.const_expr(FIRST):
            valid = (e >= lo) & (e < hi)
        else:
            valid = e < hi
        pr = fpr[u]
        sl = pr ^ (pr & Int32(96)) >> 2
        fsl[u] = sl
        tv = cute.math.exp2(ftt[u] * sC2[cpb + sl] + fbb[u], fastmath=True)
        tv = tv if valid else Float32(0.0)
        fky[u] = pr if valid else nk
        if cutlass.const_expr(u == 0):
            fcs[0] = tv
        else:
            fcs[u] = tv + fcs[u - 1] if fky[u] == fky[u - 1] else tv
    val = fcs[3]
    key = fky[3]
    kin = cute.arch.shuffle_sync_up(key, 1)
    same = (lane >= 1) & (kin == key)
    if cute.arch.vote_any_sync(same):
        tu = cute.arch.shuffle_sync_up(val, 1)
        val = val + tu if same else val
        tu = cute.arch.shuffle_sync_up(val, 2)
        kq = cute.arch.shuffle_sync_up(key, 2)
        val = val + tu if (lane >= 2) & (kq == key) else val
        tu = cute.arch.shuffle_sync_up(val, 4)
        kq = cute.arch.shuffle_sync_up(key, 4)
        val = val + tu if (lane >= 4) & (kq == key) else val
        tu = cute.arch.shuffle_sync_up(val, 8)
        kq = cute.arch.shuffle_sync_up(key, 8)
        val = val + tu if (lane >= 8) & (kq == key) else val
        tu = cute.arch.shuffle_sync_up(val, 16)
        kq = cute.arch.shuffle_sync_up(key, 16)
        val = val + tu if (lane >= 16) & (kq == key) else val
    cin = cute.arch.shuffle_sync_up(val, 1)
    carry = cin if (lane >= 1) & (kin == fky[0]) else Float32(0.0)
    knext = cute.arch.shuffle_sync_down(fky[0], 1)
    adr = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    tot = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for u in cutlass.range_constexpr(4):
        tt = fcs[u] + carry if fky[u] == fky[0] else fcs[u]
        if cutlass.const_expr(u < 3):
            endu = fky[u + 1] != fky[u]
        else:
            endu = (lane == 31) | (knext != fky[3])
        endu = endu & (fky[u] >= 0)
        wr = endu
        adr[u] = fsl[u] if wr else scr
        tot[u] = tt if wr else Float32(0.0)
    old = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for u in cutlass.range_constexpr(4):
        old[u] = sAcc[adr[u]]
    for u in cutlass.range_constexpr(4):
        sAcc[adr[u]] = old[u] + tot[u]
    cute.arch.sync_warp()


@cute.jit
def _load_entries(
    mPair,
    mT,
    mB,
    ent_base: Int64,
    ga: Int64,
    c1a: Int64,
    etot: Int64,
    lane,
    fP,
    fT,
    fB,
    EPB: cutlass.Constexpr[int],
):
    for bq in cutlass.range_constexpr(EPB):
        gq = ga + Int64(128 * bq + 4 * lane)
        if ga + Int64(128 * bq) < c1a:
            if gq + Int64(4) <= etot:
                fP_v = cute.make_tensor(fP.iterator + 4 * bq, cute.make_layout(4))
                fT_v = cute.make_tensor(fT.iterator + 4 * bq, cute.make_layout(4))
                fB_v = cute.make_tensor(fB.iterator + 4 * bq, cute.make_layout(4))
                fP_v.store(
                    cute.make_tensor(
                        mPair.iterator + cute.assume(gq, divby=4), cute.make_layout(4)
                    ).load()
                )
                fT_v.store(
                    cute.make_tensor(
                        mT.iterator + cute.assume(gq, divby=4), cute.make_layout(4)
                    ).load()
                )
                fB_v.store(
                    cute.make_tensor(
                        mB.iterator + cute.assume(gq, divby=4), cute.make_layout(4)
                    ).load()
                )
            else:
                for u in cutlass.range_constexpr(4):
                    gi = gq + Int64(u)
                    gi = gi if gi < etot else etot - Int64(1)
                    fP[4 * bq + u] = mPair[gi]
                    fT[4 * bq + u] = mT[gi]
                    fB[4 * bq + u] = mB[gi]


@cute.jit
def _prefetch_kv(
    mK,
    mV,
    sK,
    sV,
    kb: Int64,
    ks3: Int64,
    col0: Int32,
    N: Int32,
    kslot,
    vslot,
    tidx,
    MMA_THR: cutlass.Constexpr[int],
):
    for i in cutlass.range_constexpr(CT * 16 // MMA_THR):
        idx = tidx + MMA_THR * i
        key = idx // 16
        ch = idx % 16
        kr = col0 + key
        kr = kr if kr < N else N - 1
        src = kb + Int64(kr) * ks3 + Int64(ch * 8)
        dst = key * PLD + ch * 8
        _cpa16(
            sK.iterator + cute.assume(kslot * (CT * PLD) + dst, divby=8),
            mK.iterator + cute.assume(src, divby=8),
        )
        _cpa16(
            sV.iterator + cute.assume(vslot * (CT * PLD) + dst, divby=8),
            mV.iterator + cute.assume(src, divby=8),
        )


@cute.jit
def _prefetch_lb(mLb, sLb, lb_base: Int64, slot, tidx, MMA_THR: cutlass.Constexpr[int]):
    for i in cutlass.range_constexpr(RT * CT // 4 // MMA_THR):
        idx = tidx + MMA_THR * i
        row = idx // (CT // 4)
        ch = idx % (CT // 4)
        src = lb_base + Int64(row * CT + ch * 4)
        _cpa16(
            sLb.iterator + cute.assume(slot * TS + _sw(row, ch * 4), divby=4),
            mLb.iterator + cute.assume(src, divby=4),
        )


@cute.jit
def _qk_c2(
    tiled_mma,
    copy_a,
    copy_b,
    krv,
    kfr,
    qrv,
    qfr,
    ssQ,
    accS,
    sK,
    sC2,
    k_layout,
    tq,
    kscale,
    knee2,
    wrow,
    g,
    t0,
    MBW: cutlass.Constexpr[int],
):
    ssK = copy_b.partition_S(
        cute.make_tensor(sK.iterator + cute.assume(tq % 2 * (CT * PLD), divby=64), k_layout)
    )
    for mb in cutlass.range_constexpr(MBW):
        accS[mb].fill(0.0)
    cute.copy(copy_b, ssK[None, None, 0], krv[None, None, 0])
    for mb in cutlass.range_constexpr(MBW):
        cute.copy(copy_a, ssQ[mb][None, None, 0], qrv[mb][None, None, 0])
    for kk in cutlass.range_constexpr(DH // 16):
        if cutlass.const_expr(kk < DH // 16 - 1):
            kn = kk + 1
            cute.copy(copy_b, ssK[None, None, kn], krv[None, None, kn])
            for mb in cutlass.range_constexpr(MBW):
                cute.copy(copy_a, ssQ[mb][None, None, kn], qrv[mb][None, None, kn])
        for mb in cutlass.range_constexpr(MBW):
            cute.gemm(tiled_mma, accS[mb], qfr[mb][None, None, kk], kfr[None, None, kk], accS[mb])
    mx = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    for mb in cutlass.range_constexpr(MBW):
        for i in cutlass.range_constexpr(16):
            c2 = accS[mb][i] * kscale
            accS[mb][i] = c2
            mx[i % 4] = cute.arch.fmax(mx[i % 4], cute.arch.fmax(c2, -c2))
    mxa = cute.arch.fmax(cute.arch.fmax(mx[0], mx[1]), cute.arch.fmax(mx[2], mx[3]))
    ncap = Int32(1) if cute.arch.vote_any_sync(mxa > knee2) else Int32(0)
    for _ in cutlass.range(ncap):
        for mb in cutlass.range_constexpr(MBW):
            for i in cutlass.range_constexpr(16):
                x2 = accS[mb][i]
                if cute.arch.fmax(x2, -x2) > knee2:
                    accS[mb][i] = _logit_cap(x2 * Float32(1.0 / LOG2E)) * Float32(LOG2E)
    cpb = tq % 2 * TS
    for mb in cutlass.range_constexpr(MBW):
        for nt in cutlass.range_constexpr(CT // 8):
            for ri in cutlass.range_constexpr(2):
                so = cpb + _sw(wrow + 16 * mb + g + 8 * ri, 8 * nt + 2 * t0)
                cute.make_tensor(
                    sC2.iterator + cute.assume(so, divby=2), cute.make_layout(2)
                ).store(
                    cute.make_tensor(
                        accS[mb].iterator + (4 * nt + 2 * ri), cute.make_layout(2)
                    ).load()
                )


@cute.kernel
def _bounds_kernel(
    mOff: cute.Tensor, mPair: cute.Tensor, mCut: cute.Tensor, CAPT: Int32, CAPE: Int64
):
    tidx, _, _ = cute.arch.thread_idx()
    j, lp, _ = cute.arch.block_idx()
    wid = tidx // 32
    lane = tidx % 32
    obase = Int64(lp) * Int64(CAPT + 1)
    ent_base = Int64(lp) * CAPE
    e_lo = Int32(mOff[obase + Int64(j)])
    e_hi = Int32(mOff[obase + Int64(j + 1)])
    part = wid + 1
    cut = _align_cut(mPair, ent_base, e_lo, e_hi, part, lane)
    dst = (Int64(lp) * Int64(CAPT) + Int64(j)) * Int64(NBW + 1)
    if lane == 0:
        mCut[dst + Int64(part)] = cut
        if wid == 0:
            mCut[dst] = e_lo
            mCut[dst + Int64(NBW)] = e_hi


@cute.kernel
def _attn_kernel(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mLb: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCut: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mO: cute.Tensor,
    mOb: cute.Tensor,
    mL: cute.Tensor,
    mPO: cute.Tensor,
    mPS: cute.Tensor,
    qs0: Int64,
    qs1: Int64,
    qs2: Int64,
    qs3: Int64,
    ks0: Int64,
    ks1: Int64,
    ks2: Int64,
    ks3: Int64,
    os0: Int64,
    os1: Int64,
    os2: Int64,
    os3: Int64,
    ls0: Int64,
    ls1: Int64,
    ls2: Int64,
    N: Int32,
    P: Int32,
    CAPT: Int32,
    CAPE: Int64,
    T1: Int32,
    ETOT: Int64,
    scale: Float32,
    F1: Int32,
    F2: Int32,
    F3: Int32,
    F4: Int32,
    F5: Int32,
    F6: Int32,
    F7: Int32,
    HD: cutlass.Constexpr[int],
    NS: cutlass.Constexpr[int],
    EPB: cutlass.Constexpr[int],
    NMW: cutlass.Constexpr[int],
    MBW: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    MMA_THR = NMW * 32
    NTHR_ALL = MMA_THR + BAND_THR
    bxy, lp, _ = cute.arch.block_idx()
    h = bxy % HD
    rest = bxy // HD
    a = rest % (T1 - 1)
    sp = rest // (T1 - 1)
    wid = tidx // 32
    lane = tidx % 32
    ly = lp // P
    pk = lp % P
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(RT * PLD), byte_alignment=128)
    sK = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(2 * CT * PLD), byte_alignment=128)
    sV = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(3 * CT * PLD), byte_alignment=128)
    sLb = smem.allocate_tensor(Float32, cute.make_layout(2 * TS), byte_alignment=128)
    sC2 = smem.allocate_tensor(Float32, cute.make_layout(2 * TS), byte_alignment=128)
    sBd = smem.allocate_tensor(Float32, cute.make_layout(TS + BAND_THR), byte_alignment=128)
    rp0 = mRp[lp * T1 + a]
    rp1 = mRp[lp * T1 + a + 1]
    ntile = rp1 - rp0
    fl = Int32(0)
    fh = Int32(1024)
    fs = (F1, F2, F3, F4, F5, F6, F7)
    for q in cutlass.range_constexpr(NS - 1):
        fl = fs[q] if sp == q + 1 else fl
        fh = fs[q] if sp == q else fh
    j_beg = rp0 + fl * ntile // 1024
    j_end = rp0 + fh * ntile // 1024
    tbase = Int64(lp) * Int64(CAPT)
    obase = Int64(lp) * Int64(CAPT + 1)
    ent_base = Int64(lp) * CAPE
    nq = j_end - j_beg
    if wid < NMW:
        g = lane // 4
        t0 = lane % 4
        kb = Int64(ly) * ks0 + Int64(pk) * ks1 + Int64(h) * ks2
        qbase = Int64(ly) * qs0 + Int64(pk) * qs1 + Int64(h) * qs2
        for i in cutlass.range_constexpr(RT * 16 // MMA_THR):
            idx = tidx + MMA_THR * i
            row = idx // 16
            ch = idx % 16
            qr = a * RT + row
            qr = qr if qr < N else N - 1
            _cpa16(
                sQ.iterator + cute.assume(row * PLD + ch * 8, divby=8),
                mQ.iterator + cute.assume(qbase + Int64(qr) * qs3 + Int64(ch * 8), divby=8),
            )
        coln = Int32(0)
        if j_beg < j_end:
            _prefetch_kv(
                mK,
                mV,
                sK,
                sV,
                kb,
                ks3,
                mCols[tbase + Int64(j_beg)] * CT,
                N,
                Int32(0),
                Int32(0),
                tidx,
                MMA_THR,
            )
            _prefetch_lb(mLb, sLb, (tbase + Int64(j_beg)) * Int64(RT * CT), Int32(0), tidx, MMA_THR)
        cute.arch.cp_async_commit_group()
        if j_beg + 1 < j_end:
            _prefetch_kv(
                mK,
                mV,
                sK,
                sV,
                kb,
                ks3,
                mCols[tbase + Int64(j_beg + 1)] * CT,
                N,
                Int32(1),
                Int32(1),
                tidx,
                MMA_THR,
            )
        cute.arch.cp_async_commit_group()
        if j_beg + 2 < j_end:
            coln = mCols[tbase + Int64(j_beg + 2)]
        for i in cutlass.range_constexpr(TS // (4 * MMA_THR)):
            z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            z4.fill(0.0)
            cute.make_tensor(
                sBd.iterator + cute.assume(4 * (tidx + MMA_THR * i), divby=4), cute.make_layout(4)
            ).store(z4.load())
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 16),
        )
        thr_mma = tiled_mma.get_slice(lane)
        copy_a = cute.make_tiled_copy_A(
            cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
            ),
            tiled_mma,
        ).get_slice(lane)
        copy_b = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
            ),
            tiled_mma,
        ).get_slice(lane)
        copy_v = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
            ),
            tiled_mma,
        ).get_slice(lane)
        q_layout = cute.make_layout((16, DH), stride=(PLD, 1))
        k_layout = cute.make_layout((CT, DH), stride=(PLD, 1))
        v_layout = cute.make_layout((32, CT), stride=(1, PLD))
        wrow = wid * (16 * MBW)
        sQm = [
            cute.make_tensor(sQ.iterator + cute.assume((wrow + 16 * mb) * PLD, divby=8), q_layout)
            for mb in range(MBW)
        ]
        qfr = [tiled_mma.make_fragment_A(thr_mma.partition_A(sQm[mb])) for mb in range(MBW)]
        qrv = [copy_a.retile(qfr[mb]) for mb in range(MBW)]
        ssQ = [copy_a.partition_S(sQm[mb]) for mb in range(MBW)]
        kfr = tiled_mma.make_fragment_B(
            thr_mma.partition_B(cute.make_tensor(sK.iterator, k_layout))
        )
        krv = copy_b.retile(kfr)
        vfr4 = [
            tiled_mma.make_fragment_B(thr_mma.partition_B(cute.make_tensor(sV.iterator, v_layout)))
            for _ in range(4)
        ]
        vrv4 = [copy_v.retile(vfr4[ng]) for ng in range(4)]
        accS = [
            tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, CT))) for _ in range(MBW)
        ]
        oshape = tiled_mma.partition_shape_C((16, 32))
        oacc = [[tiled_mma.make_fragment_C(oshape) for _ in range(4)] for _ in range(MBW)]
        for mb in cutlass.range_constexpr(MBW):
            for ng in cutlass.range_constexpr(4):
                oacc[mb][ng].fill(0.0)
        rs = cute.make_rmem_tensor(cute.make_layout(2 * MBW), Float32)
        rs.fill(0.0)
        pview = cute.make_layout(((4, 2), 1, CT // 16), stride=((1, 4), 0, 8))
        kscale = scale * Float32(LOG2E)
        knee2 = Float32(CAP_KNEE * LOG2E)
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier(barrier_id=BAR_MMA, number_of_threads=MMA_THR)
        if nq > 0:
            _qk_c2(
                tiled_mma,
                copy_a,
                copy_b,
                krv,
                kfr,
                qrv,
                qfr,
                ssQ,
                accS,
                sK,
                sC2,
                k_layout,
                Int32(0),
                kscale,
                knee2,
                wrow,
                g,
                t0,
                MBW,
            )
            cute.arch.barrier_arrive(barrier_id=BAR_RDY, number_of_threads=NTHR_ALL, aligned=False)
        for jq in cutlass.range(nq):
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=BAR_MMA, number_of_threads=MMA_THR)
            if jq + 1 < nq:
                if jq + 2 < nq:
                    _prefetch_kv(
                        mK, mV, sK, sV, kb, ks3, coln * CT, N, jq % 2, (jq + 2) % 3, tidx, MMA_THR
                    )
                    if jq + 3 < nq:
                        coln = mCols[tbase + Int64(j_beg + jq + 3)]
                _prefetch_lb(
                    mLb,
                    sLb,
                    (tbase + Int64(j_beg + jq + 1)) * Int64(RT * CT),
                    (jq + 1) % 2,
                    tidx,
                    MMA_THR,
                )
                cute.arch.cp_async_commit_group()
                _qk_c2(
                    tiled_mma,
                    copy_a,
                    copy_b,
                    krv,
                    kfr,
                    qrv,
                    qfr,
                    ssQ,
                    accS,
                    sK,
                    sC2,
                    k_layout,
                    jq + 1,
                    kscale,
                    knee2,
                    wrow,
                    g,
                    t0,
                    MBW,
                )
            cute.arch.barrier(barrier_id=BAR_BND + jq % 2, number_of_threads=NTHR_ALL)
            cpb = jq % 2 * TS
            v_off = jq % 3 * (CT * PLD)
            ssVs = [
                copy_v.partition_S(
                    cute.make_tensor(sV.iterator + cute.assume(v_off + ng * 32, divby=8), v_layout)
                )
                for ng in range(4)
            ]
            pbr = [
                cute.make_rmem_tensor(cute.make_layout(16), cutlass.BFloat16) for _ in range(MBW)
            ]
            pbs = [cute.make_tensor(pbr[mb].iterator, pview) for mb in range(MBW)]
            for kk in cutlass.range_constexpr(CT // 16):
                for mb in cutlass.range_constexpr(MBW):
                    pr_ = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    for nh in cutlass.range_constexpr(2):
                        nt = 2 * kk + nh
                        for ri in cutlass.range_constexpr(2):
                            so = _sw(wrow + 16 * mb + g + 8 * ri, 8 * nt + 2 * t0)
                            c2v = cute.make_tensor(
                                sC2.iterator + cute.assume(cpb + so, divby=2), cute.make_layout(2)
                            ).load()
                            lbv = cute.make_tensor(
                                sLb.iterator + cute.assume(cpb + so, divby=2), cute.make_layout(2)
                            ).load()
                            bdv = cute.make_tensor(
                                sBd.iterator + cute.assume(so, divby=2), cute.make_layout(2)
                            ).load()
                            z2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            z2.fill(0.0)
                            cute.make_tensor(
                                sBd.iterator + cute.assume(so, divby=2), cute.make_layout(2)
                            ).store(z2.load())
                            pv2 = cute.make_tensor(
                                pr_.iterator + (4 * nh + 2 * ri), cute.make_layout(2)
                            )
                            pv2.store(cute.math.exp2(c2v + lbv, fastmath=True) + bdv)
                            rs[2 * mb + ri] = rs[2 * mb + ri] + (pv2[0] + pv2[1])
                    cute.make_tensor(pbr[mb].iterator + 8 * kk, cute.make_layout(8)).store(
                        pr_.load().to(cutlass.BFloat16)
                    )
                if cutlass.const_expr(kk == CT // 16 - 1):
                    if jq + 1 < nq:
                        cute.arch.barrier_arrive(
                            barrier_id=BAR_RDY + (jq + 1) % 2,
                            number_of_threads=NTHR_ALL,
                            aligned=False,
                        )
                for ng in cutlass.range_constexpr(4):
                    cute.copy(copy_v, ssVs[ng][None, None, kk], vrv4[ng][None, None, kk])
                    for mb in cutlass.range_constexpr(MBW):
                        cute.gemm(
                            tiled_mma,
                            oacc[mb][ng],
                            pbs[mb][None, None, kk],
                            vfr4[ng][None, None, kk],
                            oacc[mb][ng],
                        )
        cute.arch.cp_async_wait_group(0)
        for mb in cutlass.range_constexpr(MBW):
            for ri in cutlass.range_constexpr(2):
                sv = rs[2 * mb + ri]
                sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
                sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
                r = a * RT + wrow + 16 * mb + g + 8 * ri
                if cutlass.const_expr(NS > 1):
                    slot = ((Int64(lp) * Int64(HD) + Int64(h)) * Int64(N) + Int64(r)) * Int64(
                        NS
                    ) + Int64(sp)
                    if r < N:
                        for ng in cutlass.range_constexpr(4):
                            for nt in cutlass.range_constexpr(4):
                                o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                                o2[0] = oacc[mb][ng][4 * nt + 2 * ri]
                                o2[1] = oacc[mb][ng][4 * nt + 2 * ri + 1]
                                ooff = slot * Int64(DH) + Int64(ng * 32 + nt * 8 + 2 * t0)
                                cute.make_tensor(
                                    mPO.iterator + cute.assume(ooff, divby=2), cute.make_layout(2)
                                ).store(o2.load())
                        if t0 == 0:
                            mPS[slot] = sv
                elif r < N:
                    am = mAm[pk * N + r]
                    sd = mSid[pk * N + r]
                    live = (am > 0) & (sd >= 0) & (sv > Float32(0.0))
                    inv = cute.math.rcp(sv, approx=True, ftz=True) if live else Float32(0.0)
                    lsev = (
                        cute.math.log2(sv, approx=True, ftz=True) * Float32(LN2)
                        if live
                        else Float32(0.0)
                    )
                    orow = Int64(ly) * os0 + Int64(pk) * os1 + Int64(r) * os2 + Int64(h) * os3
                    for ng in cutlass.range_constexpr(4):
                        for nt in cutlass.range_constexpr(4):
                            o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                            o2[0] = oacc[mb][ng][4 * nt + 2 * ri] * inv if live else Float32(0.0)
                            o2[1] = (
                                oacc[mb][ng][4 * nt + 2 * ri + 1] * inv if live else Float32(0.0)
                            )
                            ooff = orow + Int64(ng * 32 + nt * 8 + 2 * t0)
                            cute.make_tensor(
                                mO.iterator + cute.assume(ooff, divby=2), cute.make_layout(2)
                            ).store(o2.load())
                            ob2 = cute.make_rmem_tensor(cute.make_layout(2), cutlass.BFloat16)
                            ob2.store(o2.load().to(cutlass.BFloat16))
                            cute.make_tensor(
                                mOb.iterator + cute.assume(ooff, divby=2), cute.make_layout(2)
                            ).store(ob2.load())
                    if t0 == 0:
                        mL[Int64(ly) * ls0 + Int64(pk) * ls1 + Int64(h) * ls2 + Int64(r)] = lsev
    else:
        bw = wid - NMW
        btid = tidx - MMA_THR
        scr = Int32(TS) + btid
        sBd[scr] = Float32(0.0)
        fP = cute.make_rmem_tensor(cute.make_layout(EPB * 4), Int32)
        fT = cute.make_rmem_tensor(cute.make_layout(EPB * 4), Float32)
        fB = cute.make_rmem_tensor(cute.make_layout(EPB * 4), Float32)
        e_lo = Int32(0)
        e_hi = Int32(0)
        e_nx = Int32(0)
        c0 = Int32(0)
        c1 = Int32(0)
        ca = Int32(0)
        if j_beg < j_end:
            e_lo = Int32(mOff[obase + Int64(j_beg)])
            e_hi = Int32(mOff[obase + Int64(j_beg + 1)])
            cb = (Int64(lp) * Int64(CAPT) + Int64(j_beg)) * Int64(NBW + 1)
            c0 = mCut[cb + Int64(bw)]
            c1 = mCut[cb + Int64(bw + 1)]
            ga0 = ent_base + Int64(c0)
            ga0 = ga0 - ga0 % Int64(4)
            ca = Int32(ent_base + Int64(c0) - ga0)
            _load_entries(
                mPair, mT, mB, ent_base, ga0, ent_base + Int64(c1), ETOT, lane, fP, fT, fB, EPB
            )
        for jq in cutlass.range(nq):
            j = j_beg + jq
            if jq + 1 < nq:
                e_nx = Int32(mOff[obase + Int64(j + 2)])
            s = jq % 2
            cpb = s * TS
            cute.arch.barrier(barrier_id=BAR_RDY + s, number_of_threads=NTHR_ALL)
            if e_hi > e_lo:
                for bq in cutlass.range_constexpr(EPB):
                    i0 = c0 - ca + 128 * bq + 4 * lane
                    if c0 - ca + 128 * bq < c1:
                        _fold(
                            cute.make_tensor(fP.iterator + 4 * bq, cute.make_layout(4)),
                            cute.make_tensor(fT.iterator + 4 * bq, cute.make_layout(4)),
                            cute.make_tensor(fB.iterator + 4 * bq, cute.make_layout(4)),
                            i0,
                            c0,
                            c1,
                            lane,
                            sC2,
                            cpb,
                            sBd,
                            scr,
                            bq == 0,
                        )
                cx = c0 - ca + 128 * EPB
                cx = cx if cx > c0 else c0
                nbx = (c1 - cx + 127) // 128 if c1 > cx else Int32(0)
                for bq in cutlass.range(nbx):
                    i0 = cx + 128 * bq + 4 * lane
                    xp = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    xt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    xb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    for u in cutlass.range_constexpr(4):
                        ii = i0 + u
                        ii = ii if ii < c1 else c1 - 1
                        gi = ent_base + Int64(ii)
                        xp[u] = mPair[gi]
                        xt[u] = mT[gi]
                        xb[u] = mB[gi]
                    _fold(xp, xt, xb, i0, cx, c1, lane, sC2, cpb, sBd, scr, False)
            cute.arch.barrier_arrive(
                barrier_id=BAR_BND + s, number_of_threads=NTHR_ALL, aligned=False
            )
            if jq + 1 < nq:
                e_lo = e_hi
                e_hi = e_nx
                cb = (Int64(lp) * Int64(CAPT) + Int64(j + 1)) * Int64(NBW + 1)
                c0 = mCut[cb + Int64(bw)]
                c1 = mCut[cb + Int64(bw + 1)]
                ga0 = ent_base + Int64(c0)
                ga0 = ga0 - ga0 % Int64(4)
                ca = Int32(ent_base + Int64(c0) - ga0)
                _load_entries(
                    mPair, mT, mB, ent_base, ga0, ent_base + Int64(c1), ETOT, lane, fP, fT, fB, EPB
                )


@cute.kernel
def _combine_kernel(
    mPO: cute.Tensor,
    mPS: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mO: cute.Tensor,
    mOb: cute.Tensor,
    mL: cute.Tensor,
    os0: Int64,
    os1: Int64,
    os2: Int64,
    os3: Int64,
    ls0: Int64,
    ls1: Int64,
    ls2: Int64,
    N: Int32,
    P: Int32,
    LP: Int32,
    HD: cutlass.Constexpr[int],
    NS: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    wg = Int64(bidx) * Int64(CMB_THR // 32) + Int64(tidx // 32)
    r = Int32(wg % Int64(N))
    rest = wg // Int64(N)
    h = Int32(rest % Int64(HD))
    lp = Int32(rest // Int64(HD))
    if lp < LP:
        ly = lp // P
        pk = lp % P
        slot0 = ((Int64(lp) * Int64(HD) + Int64(h)) * Int64(N) + Int64(r)) * Int64(NS)
        parts = cute.make_rmem_tensor(cute.make_layout(4 * NS), Float32)
        svs = cute.make_rmem_tensor(cute.make_layout(NS), Float32)
        for s in cutlass.range_constexpr(NS):
            prow = slot0 + Int64(s)
            cute.make_tensor(parts.iterator + 4 * s, cute.make_layout(4)).store(
                cute.make_tensor(
                    mPO.iterator + cute.assume(prow * Int64(DH) + Int64(4 * lane), divby=4),
                    cute.make_layout(4),
                ).load()
            )
            svs[s] = mPS[prow]
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acc.fill(0.0)
        sv = Float32(0.0)
        for s in cutlass.range_constexpr(NS):
            acc.store(
                acc.load() + cute.make_tensor(parts.iterator + 4 * s, cute.make_layout(4)).load()
            )
            sv = sv + svs[s]
        am = mAm[pk * N + r]
        sd = mSid[pk * N + r]
        live = (am > 0) & (sd >= 0) & (sv > Float32(0.0))
        inv = cute.math.rcp(sv, approx=True, ftz=True) if live else Float32(0.0)
        o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(4):
            o4[e] = acc[e] * inv if live else Float32(0.0)
        orow = Int64(ly) * os0 + Int64(pk) * os1 + Int64(r) * os2 + Int64(h) * os3 + Int64(4 * lane)
        cute.make_tensor(mO.iterator + cute.assume(orow, divby=4), cute.make_layout(4)).store(
            o4.load()
        )
        ob4 = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
        ob4.store(o4.load().to(cutlass.BFloat16))
        cute.make_tensor(mOb.iterator + cute.assume(orow, divby=4), cute.make_layout(4)).store(
            ob4.load()
        )
        if lane == 0:
            mL[Int64(ly) * ls0 + Int64(pk) * ls1 + Int64(h) * ls2 + Int64(r)] = (
                cute.math.log2(sv, approx=True, ftz=True) * Float32(LN2) if live else Float32(0.0)
            )


@cute.jit
def _host(
    mQ,
    mK,
    mV,
    mRp,
    mCols,
    mLb,
    mOff,
    mPair,
    mCut,
    mT,
    mB,
    mAm,
    mSid,
    mO,
    mOb,
    mL,
    mPO,
    mPS,
    qs0: Int64,
    qs1: Int64,
    qs2: Int64,
    qs3: Int64,
    ks0: Int64,
    ks1: Int64,
    ks2: Int64,
    ks3: Int64,
    os0: Int64,
    os1: Int64,
    os2: Int64,
    os3: Int64,
    ls0: Int64,
    ls1: Int64,
    ls2: Int64,
    N: Int32,
    P: Int32,
    LP: Int32,
    CAPT: Int32,
    CAPE: Int64,
    T1: Int32,
    TR: Int32,
    ETOT: Int64,
    comb_blocks: Int32,
    scale: Float32,
    F1: Int32,
    F2: Int32,
    F3: Int32,
    F4: Int32,
    F5: Int32,
    F6: Int32,
    F7: Int32,
    HD: cutlass.Constexpr[int],
    NS: cutlass.Constexpr[int],
    EPB: cutlass.Constexpr[int],
    stream,
):
    _bounds_kernel(mOff, mPair, mCut, CAPT, CAPE).launch(
        grid=[CAPT, LP, 1], block=[(NBW - 1) * 32, 1, 1], stream=stream
    )
    NMW = 8 if cutlass.const_expr(HD <= 4 and EPB >= 5) else 4
    MBW = RT // (16 * NMW)
    _attn_kernel(
        mQ,
        mK,
        mV,
        mRp,
        mCols,
        mLb,
        mOff,
        mPair,
        mCut,
        mT,
        mB,
        mAm,
        mSid,
        mO,
        mOb,
        mL,
        mPO,
        mPS,
        qs0,
        qs1,
        qs2,
        qs3,
        ks0,
        ks1,
        ks2,
        ks3,
        os0,
        os1,
        os2,
        os3,
        ls0,
        ls1,
        ls2,
        N,
        P,
        CAPT,
        CAPE,
        T1,
        ETOT,
        scale,
        F1,
        F2,
        F3,
        F4,
        F5,
        F6,
        F7,
        HD,
        NS,
        EPB,
        NMW,
        MBW,
    ).launch(
        grid=[TR * NS * HD, LP, 1],
        block=[(NMW + NBW) * 32, 1, 1],
        stream=stream,
        min_blocks_per_mp=1,
    )
    if cutlass.const_expr(NS > 1):
        _combine_kernel(
            mPO, mPS, mAm, mSid, mO, mOb, mL, os0, os1, os2, os3, ls0, ls1, ls2, N, P, LP, HD, NS
        ).launch(grid=[comb_blocks, 1, 1], block=[CMB_THR, 1, 1], stream=stream)


_cache = {}
_lock = threading.Lock()
_SMS = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _flat(t):
    span = 1 + sum(((s - 1) * st for s, st in zip(t.shape, t.stride())))
    return t.as_strided((span,), (1,), t.storage_offset())


def _compiled(hd, ns, epb):
    key = (hd, ns, epb)
    with _lock:
        fn = _cache.get(key)
        if fn is None:
            f32, i32, i64, bf16 = (Float32, Int32, Int64, cutlass.BFloat16)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            tens = [
                _fake1d(t)
                for t in (
                    bf16,
                    bf16,
                    bf16,
                    i32,
                    i32,
                    f32,
                    i64,
                    i32,
                    i32,
                    f32,
                    f32,
                    i32,
                    i32,
                    f32,
                    bf16,
                    f32,
                    f32,
                    f32,
                )
            ]
            fn = cute.compile(
                _host,
                *tens,
                *[Int64(1)] * 15,
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int64(1),
                Int32(1),
                Int32(1),
                Int64(1),
                Int32(1),
                Float32(1.0),
                *[Int32(0)] * 7,
                hd,
                ns,
                epb,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
    return fn


def _epb(n):
    return 5 if n <= 1024 else 3 if n < 3072 else 2


def _num_sms(dev):
    n = _SMS.get(dev)
    if n is None:
        n = _SMS[dev] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return n


def _makespan(ntask, durs, sms):
    import heapq

    free = [0.0] * sms
    heapq.heapify(free)
    end = 0.0
    for d in durs:
        for _ in range(ntask):
            t = heapq.heappop(free) + d
            end = max(end, t)
            heapq.heappush(free, t)
    return end


def _splits(tr, hd, lp, n, sms):
    tc = -(-n // CT)
    ctas = tr * hd * lp
    ovh = 2.0
    comb_unit = lp * hd * n * 512.0 / 1700000000000.0 / 3.4e-06
    cands = [(1, (1024,))]
    for ns in range(2, 9):
        cands.append((ns, tuple(1024 * (s + 1) // ns for s in range(ns))))  # noqa: PERF401
    for f0 in (640, 704, 768, 832, 896, 928, 944, 960):
        cands.append((2, (f0, 1024)))  # noqa: PERF401
    for f0 in (512, 640, 768, 832, 896):
        for f1 in (f0 + (1024 - f0) // 2, f0 + (1024 - f0) * 2 // 3):
            cands.append((3, (f0, f1, 1024)))  # noqa: PERF401
    cands.extend(((3, (624, 824, 1024)), (4, (320, 640, 960, 1024))))
    best = None
    for ns, ends in cands:
        durs = [e * tc // 1024 - b * tc // 1024 + ovh for b, e in zip((0,) + ends[:-1], ends)]
        cost = _makespan(ctas, durs, sms) + (comb_unit * (ns + 1) + 1.0 if ns > 1 else 0.0)
        if best is None or cost < best[0]:
            best = (cost, ns, ends)
    if best[1] == 1 and ctas % sms != 0:
        return (2, (960, 1024))
    return (best[1], best[2])


def _plan(nl, p_, hd, n, dev):
    lp = nl * p_
    tr = -(-n // RT)
    ns, ends = _splits(tr, hd, lp, n, _num_sms(dev))
    return (lp, tr, ns, ends)


def setup(context):
    ax = context["axes"]
    nl, p_, n, hd, capt = (int(ax[k]) for k in ("NL", "P", "N", "HD", "CAPT"))
    dev = torch.device(context["device"])
    lp, tr, ns, ends = _plan(nl, p_, hd, n, dev)
    part = lp * hd * n * ns if ns > 1 else 1
    st = {
        "po": torch.zeros(part * DH, dtype=torch.float32, device=dev),
        "ps": torch.zeros(part, dtype=torch.float32, device=dev),
        "bc": torch.empty(lp * capt * (NBW + 1), dtype=torch.int32, device=dev),
        "ns": ns,
        "fr": tuple(ends[:-1]) + (0,) * (8 - len(ends)),
    }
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
    o32,
    o,
    lse,
):
    nl, p_, hd, n, dh = (int(s) for s in q.shape)
    if dh != DH:
        raise ValueError("head dim must be 128")
    if tuple(k.stride()) != tuple(v.stride()):
        raise ValueError("k / v strides differ")
    for t in (q, k, v):
        if t.stride(-1) != 1 or any(s % 8 for s in t.stride()[:4]) or t.storage_offset() % 8:
            raise ValueError("q / k / v need unit last stride and 16-byte aligned rows")
    if tuple(o32.stride()) != tuple(o.stride()) or o32.stride(-1) != 1 or lse.stride(-1) != 1:
        raise ValueError("unexpected output strides")
    capt = int(pt_cols.shape[-1])
    cape = int(pt_pair.shape[-1])
    t1 = int(pt_rowptr.shape[-1])
    lp = nl * p_
    tr = -(-n // RT)
    ns = state["ns"]
    comb_blocks = -(-(lp * hd * n) // (CMB_THR // 32))
    fn = _compiled(hd, ns, _epb(n))
    qs, ks, os_, ls = (q.stride(), k.stride(), o32.stride(), lse.stride())
    fn(
        _flat(q),
        _flat(k),
        _flat(v),
        pt_rowptr.reshape(-1),
        pt_cols.reshape(-1),
        pt_lb.reshape(-1),
        pt_off.reshape(-1),
        pt_pair.reshape(-1),
        state["bc"],
        pt_t.reshape(-1),
        pt_b.reshape(-1),
        amask.reshape(-1),
        sid.reshape(-1),
        _flat(o32),
        _flat(o),
        _flat(lse),
        state["po"],
        state["ps"],
        qs[0],
        qs[1],
        qs[2],
        qs[3],
        ks[0],
        ks[1],
        ks[2],
        ks[3],
        os_[0],
        os_[1],
        os_[2],
        os_[3],
        ls[0],
        ls[1],
        ls[2],
        n,
        p_,
        lp,
        capt,
        cape,
        t1,
        tr,
        lp * cape,
        comb_blocks,
        float(scale),
        *state["fr"],
    )
