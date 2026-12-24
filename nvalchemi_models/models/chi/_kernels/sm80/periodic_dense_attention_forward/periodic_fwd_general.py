# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.nvgpu import warp
from fwd_common import (  # noqa: F401
    CAP_KNEE,
    CAP_W,
    CT,
    DH,
    LOG2E,
    _cpa,
    _fake1d,
    _flat,
    _fold_load,
    _fold_load_v,
    _fold_scan_store,
    _fold_terms,
    _logit_cap,
    _out_ht,
    _split3,
)

RT = 128
NWARP = RT // 16
NTHR = NWARP * 32
PLD = DH + 8
LBP = CT + 4
KV_STAGE = 2 * 3 * CT * PLD
LB_STAGE = RT * LBP
NGRP = RT // 16 + 1
LCAP = 1024
LN2 = 0.6931471805599453
EMPTY_TEST = -1.0e29
PREP_THR = 256
PF_THR = NTHR // 2


@cute.jit
def _prefetch(mKP, mVP, mLb, sKV, sLb, kv_row: Int32, lb_base: Int64, stage, tidx):
    """cp.async one kept tile into a stage: K / V pieces of its 32 keys (3 x 256 B per key each) and its lb block."""
    if tidx >= PF_THR:
        pt = tidx - PF_THR
        kv_off = stage * KV_STAGE
        for i in cutlass.range_constexpr((CT * 3 * 16) // PF_THR):
            idx = pt + PF_THR * i
            key = idx // 48
            rem = idx % 48
            pc = rem // 16
            ch = rem % 16
            src = (kv_row + key) * Int32(3 * DH) + Int32(pc * DH + ch * 8)
            dst = kv_off + (pc * CT + key) * PLD + ch * 8
            _cpa(
                sKV.iterator + cute.assume(dst, divby=8),
                mKP.iterator + cute.assume(src, divby=8),
                16,
                "cg",
            )
            _cpa(
                sKV.iterator + cute.assume(dst + 3 * CT * PLD, divby=8),
                mVP.iterator + cute.assume(src, divby=8),
                16,
                "cg",
            )
        lb_off = stage * LB_STAGE
        for i in cutlass.range_constexpr((RT * CT // 4) // PF_THR):
            idx = pt + PF_THR * i
            row = idx // (CT // 4)
            ch = idx % (CT // 4)
            src = lb_base + Int64(row * CT + ch * 4)
            dst = lb_off + row * LBP + ch * 4
            _cpa(
                sLb.iterator + cute.assume(dst, divby=4),
                mLb.iterator + cute.assume(src, divby=4),
                16,
                "cg",
            )
        cute.arch.cp_async_commit_group()


@cute.jit
def _band_round(pr, tt, bb, valid, lane, wid, wrow, sC2, sLb, lb_off):
    """One round of 32 band entries of a warp: term = 2^(t c2 + b2), segmented (by pair) inclusive warp scan, the last lane of each pair segment adds the segment sum into the band buffer (shift order inside a pair is kept)."""
    lr = pr - wid * (16 * CT)
    sidx = (wrow + lr // CT) * LBP + lr % CT
    c2v = sC2[sidx]
    term = cute.math.exp2(tt * c2v + bb, fastmath=True)
    term = term if valid else Float32(0.0)
    key = pr if valid else Int32(-1) - lane
    for d in cutlass.range_constexpr(5):
        off = 1 << d
        tu = cute.arch.shuffle_sync_up(term, off)
        ku = cute.arch.shuffle_sync_up(key, off)
        if (lane >= off) & (ku == key):
            term = term + tu
    kd = cute.arch.shuffle_sync_down(key, 1)
    last = valid & ((lane == 31) | (kd != key))
    if last:
        sLb[lb_off + sidx] = sLb[lb_off + sidx] + term
    cute.arch.sync_warp()


@cute.jit
def _band_fold(
    mPair,
    mT,
    mB,
    ent_base: Int64,
    e0,
    e1,
    lane,
    pr0,
    wrow,
    pitch: cutlass.Constexpr[int],
    sC2,
    c2b,
    sBd,
    bdb,
    CAPE: Int64,
):
    """Band entries [e0, e1) of a warp's 16 rows (pair-sorted) summed per pair into the band buffer: 128 entries per batch, four consecutive entries per lane folded in-lane, one segmented warp scan per batch (deterministic order); the next batch's loads are issued before the current batch's scan."""
    fpr = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    ftt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    fbb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    fky = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    fsl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    fcs = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    if Int64(e1) + Int64(128) <= CAPE:
        rel0 = e0 - Int32((ent_base + Int64(e0)) % Int64(4))
        nbatch = (e1 - rel0 + 127) // 128
        _fold_load_v(mPair, mT, mB, ent_base + Int64(rel0), lane, fpr, ftt, fbb)
        for bq in cutlass.range(nbatch):
            base = rel0 + bq * 128
            _fold_terms(
                fpr, ftt, fbb, base, e0, e1, lane, pr0, wrow, pitch, sC2, c2b, fky, fsl, fcs
            )
            if bq + 1 < nbatch:
                _fold_load_v(mPair, mT, mB, ent_base + Int64(base + 128), lane, fpr, ftt, fbb)
            _fold_scan_store(fky, fsl, fcs, lane, sBd, bdb)
    else:
        nbatch = (e1 - e0 + 127) // 128
        _fold_load(mPair, mT, mB, ent_base, e0, e0, e1, lane, fpr, ftt, fbb)
        for bq in cutlass.range(nbatch):
            base = e0 + bq * 128
            _fold_terms(
                fpr, ftt, fbb, base, e0, e1, lane, pr0, wrow, pitch, sC2, c2b, fky, fsl, fcs
            )
            if bq + 1 < nbatch:
                _fold_load(mPair, mT, mB, ent_base, base + 128, e0, e1, lane, fpr, ftt, fbb)
            _fold_scan_store(fky, fsl, fcs, lane, sBd, bdb)


@cute.kernel
def _prep_kernel(
    mK: cute.Tensor,
    mV: cute.Tensor,
    mKP: cute.Tensor,
    mVP: cute.Tensor,
    mLb: cute.Tensor,
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mBnd: cute.Tensor,
    mMask: cute.Tensor,
    ks0: Int64,
    ks1: Int64,
    ks2: Int64,
    ks3: Int64,
    N: Int32,
    NKP: Int32,
    P: Int32,
    LP: Int32,
    CAPT: Int32,
    CAPE: Int64,
    tile_blocks: Int32,
    HD: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    if bidx < tile_blocks:
        wg = Int64(bidx) * Int64(PREP_THR // 32) + Int64(tidx // 32)
        tile = Int32(wg % Int64(CAPT))
        lp = Int32(wg // Int64(CAPT))
        if lp < LP:
            nnz = mCnt[lp * 3]
            if tile < nnz:
                tg = Int64(lp) * Int64(CAPT) + Int64(tile)
                grp = lane // 4
                lbase = tg * Int64(RT * CT) + Int64(grp * 16 * CT + (lane % 4) * 4)
                mx = Float32(-3.0e38)
                for i in cutlass.range_constexpr((16 * CT) // 16):
                    v4 = cute.make_tensor(
                        mLb.iterator + cute.assume(lbase + Int64(16 * i), divby=4),
                        cute.make_layout(4),
                    ).load()
                    mx = cute.arch.fmax(
                        mx,
                        cute.arch.fmax(cute.arch.fmax(v4[0], v4[1]), cute.arch.fmax(v4[2], v4[3])),
                    )
                lbl = Int32(1) if mx > Float32(EMPTY_TEST) else Int32(0)
                lbl = lbl | cute.arch.shuffle_sync_bfly(lbl, offset=1)
                lbl = lbl | cute.arch.shuffle_sync_bfly(lbl, offset=2)
                bv = Int64(0)
                ob = Int64(lp) * Int64(CAPT + 1) + Int64(tile)
                t_lo = mOff[ob]
                t_hi = mOff[ob + Int64(1)]
                ebase = Int64(lp) * CAPE
                ne = t_hi - t_lo
                sp_l = t_lo + (ne * Int64(lane)) // Int64(32)
                smp = Int32(2147483647)
                if sp_l < t_hi:
                    smp = mPair[ebase + sp_l]
                cnt = Int32(0)
                for w2 in cutlass.range_constexpr(NGRP):
                    c_w = cute.arch.popc(cute.arch.vote_ballot_sync(smp < Int32(w2 * 16 * CT)))
                    cnt = c_w if lane == w2 else cnt
                if lane < NGRP:
                    lo = t_lo
                    hi = t_hi
                    if cnt > 0:
                        lo = t_lo + (ne * Int64(cnt - 1)) // Int64(32) + Int64(1)
                    if cnt < 32:
                        hi = t_lo + (ne * Int64(cnt)) // Int64(32)
                    key = lane * Int32(16 * CT)
                    while lo < hi:
                        mid = (lo + hi) // Int64(2)
                        if mPair[ebase + mid] < key:
                            lo = mid + Int64(1)
                        else:
                            hi = mid
                    bv = lo
                    mBnd[tg * Int64(NGRP) + Int64(lane)] = Int32(lo)
                b32 = Int32(bv)
                bn = cute.arch.shuffle_sync(b32, lane + 1)
                lg = cute.arch.shuffle_sync(lbl, (lane * 4) % 32)
                live = (lane < NWARP) & ((lg != 0) | (bn > b32))
                msk = cute.arch.vote_ballot_sync(live)
                if lane == 0:
                    mMask[tg] = msk & Int32(255)
    else:
        gid = Int64(bidx - tile_blocks) * Int64(PREP_THR) + Int64(tidx)
        quad = Int32(gid % Int64(32))
        rest = gid // Int64(32)
        key = Int32(rest % Int64(NKP))
        rest2 = rest // Int64(NKP)
        h = Int32(rest2 % Int64(HD))
        lp = Int32(rest2 // Int64(HD))
        if lp < LP:
            ly = lp // P
            pk = lp % P
            kf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            vf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            kf.fill(0.0)
            vf.fill(0.0)
            if key < N:
                off = (
                    Int64(ly) * ks0
                    + Int64(pk) * ks1
                    + Int64(h) * ks2
                    + Int64(key) * ks3
                    + Int64(4 * quad)
                )
                kf.store(
                    cute.make_tensor(
                        mK.iterator + cute.assume(off, divby=4), cute.make_layout(4)
                    ).load()
                )
                vf.store(
                    cute.make_tensor(
                        mV.iterator + cute.assume(off, divby=4), cute.make_layout(4)
                    ).load()
                )
            dst = ((lp * Int32(HD) + h) * NKP + key) * Int32(3 * DH) + Int32(4 * quad)
            kh, km, kl = _split3(kf, 4)
            vh, vm, vl = _split3(vf, 4)
            kp = (kh, km, kl)
            vp = (vh, vm, vl)
            for pc in cutlass.range_constexpr(3):
                cute.make_tensor(
                    mKP.iterator + cute.assume(dst + Int32(pc * DH), divby=4), cute.make_layout(4)
                ).store(kp[pc].load())
                cute.make_tensor(
                    mVP.iterator + cute.assume(dst + Int32(pc * DH), divby=4), cute.make_layout(4)
                ).store(vp[pc].load())


@cute.kernel
def _attn_kernel(
    mQ: cute.Tensor,
    mKP: cute.Tensor,
    mVP: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mLb: cute.Tensor,
    mBnd: cute.Tensor,
    mMask: cute.Tensor,
    mPair: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mO: cute.Tensor,
    mL: cute.Tensor,
    mPO: cute.Tensor,
    mPS: cute.Tensor,
    qs0: Int64,
    qs1: Int64,
    qs2: Int64,
    qs3: Int64,
    N: Int32,
    NKP: Int32,
    P: Int32,
    CAPT: Int32,
    CAPE: Int64,
    T1: Int32,
    NS: Int32,
    SF1: Int32,
    SF2: Int32,
    SF3: Int32,
    scale: Float32,
    HT: Int32,
    HD: cutlass.Constexpr[int],
    SPLIT: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bxy, lp, _ = cute.arch.block_idx()
    h = bxy % HD
    bx = bxy // HD
    a = bx // NS
    sp = bx % NS
    if SF1 > 0:
        a = bx % (T1 - 1)
        sp = bx // (T1 - 1)
    wid = tidx // 32
    lane = tidx % 32
    g = lane // 4
    t0 = lane % 4
    ly = lp // P
    pk = lp % P

    smem = cutlass.utils.SmemAllocator()
    sKV = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(2 * KV_STAGE), byte_alignment=128)
    sLb = smem.allocate_tensor(Float32, cute.make_layout(2 * LB_STAGE), byte_alignment=128)
    sC2 = smem.allocate_tensor(Float32, cute.make_layout(RT * LBP), byte_alignment=128)
    sList = smem.allocate_tensor(Int32, cute.make_layout(LCAP), byte_alignment=16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(NWARP), byte_alignment=16)

    rp0 = mRp[lp * T1 + a]
    rp1 = mRp[lp * T1 + a + 1]
    ntile = rp1 - rp0
    kv_head = (lp * Int32(HD) + h) * NKP
    tile_base = Int64(lp) * Int64(CAPT) + Int64(rp0)
    ent_base = Int64(lp) * CAPE

    total = Int32(0)
    for it in cutlass.range((ntile + NTHR - 1) // NTHR):
        i = it * NTHR + tidx
        m = Int32(0)
        col = Int32(0)
        if i < ntile:
            m = mMask[tile_base + Int64(i)]
            col = mCols[tile_base + Int64(i)]
        live = m != 0
        bal = cute.arch.vote_ballot_sync(live)
        pre = cute.arch.popc(bal & cute.arch.lanemask_lt())
        if lane == 0:
            sCnt[wid] = cute.arch.popc(bal)
        cute.arch.sync_threads()
        off = total
        tot = Int32(0)
        for w2 in cutlass.range_constexpr(NWARP):
            c = sCnt[w2]
            tot = tot + c
            off = off + (c if w2 < wid else Int32(0))
        if live:
            sList[off + pre] = (i << 18) | (col << 8) | m
        total = total + tot
        cute.arch.sync_threads()
    nlive = total
    j_beg = (sp * nlive) // NS
    j_end = ((sp + 1) * nlive) // NS
    if SF1 > 0:
        fb = Int32(0) if sp == 0 else (SF1 if sp == 1 else (SF2 if sp == 2 else SF3))
        fe = SF1 if sp == 0 else (SF2 if sp == 1 else SF3)
        fe = Int32(1024) if sp + 1 >= NS else fe
        j_beg = (fb * nlive) // 1024
        j_end = (fe * nlive) // 1024

    e0n = Int32(0)
    e1n = Int32(0)
    entn = Int32(0)
    if j_beg < j_end:
        entn = sList[j_beg]
        t_first = tile_base + Int64(entn >> 18)
        _prefetch(
            mKP,
            mVP,
            mLb,
            sKV,
            sLb,
            kv_head + ((entn >> 8) & 1023) * CT,
            t_first * Int64(RT * CT),
            Int32(0),
            tidx,
        )
        bi = t_first * Int64(NGRP) + Int64(wid)
        e0n = mBnd[bi]
        e1n = mBnd[bi + Int64(1)]

    row_w = a * RT + wid * 16
    qbase = Int64(ly) * qs0 + Int64(pk) * qs1 + Int64(h) * qs2
    qf = cute.make_rmem_tensor(cute.make_layout(64), Float32)
    for ri in cutlass.range_constexpr(2):
        r = row_w + g + 8 * ri
        rc = r if r < N else N - 1
        roff = qbase + Int64(rc) * qs3
        for kk in cutlass.range_constexpr(8):
            for hf in cutlass.range_constexpr(2):
                col = 16 * kk + 8 * hf + 2 * t0
                vals = cute.make_tensor(
                    mQ.iterator + cute.assume(roff + Int64(col), divby=2), cute.make_layout(2)
                ).load()
                cute.make_tensor(
                    qf.iterator + (8 * kk + 4 * hf + 2 * ri), cute.make_layout(2)
                ).store(vals)
    qh, qm, ql = _split3(qf, 64)
    afrag = cute.make_layout(((4, 2), 1, DH // 16), stride=((1, 4), 0, 8))
    qv = [
        cute.make_tensor(qh.iterator, afrag),
        cute.make_tensor(qm.iterator, afrag),
        cute.make_tensor(ql.iterator, afrag),
    ]

    tiled_mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
        (1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    thr_mma = tiled_mma.get_slice(lane)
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
    k_layout = cute.make_layout((CT, DH, 3), stride=(PLD, 1, CT * PLD))
    v_layout = cute.make_layout((32, CT, 3), stride=(1, PLD, CT * PLD))
    sK0 = cute.make_tensor(sKV.iterator, k_layout)
    sV0 = cute.make_tensor(sKV.iterator + 3 * CT * PLD, v_layout)
    kfr = [tiled_mma.make_fragment_B(thr_mma.partition_B(sK0[None, None, pc])) for pc in range(3)]
    krv = [copy_b.retile(kfr[pc]) for pc in range(3)]
    vfr4 = [tiled_mma.make_fragment_B(thr_mma.partition_B(sV0[None, None, 0])) for _ in range(4)]
    vrv4 = [copy_v.retile(vfr4[ng]) for ng in range(4)]

    accS = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, CT)))
    oshape = tiled_mma.partition_shape_C((16, 32))
    oacc = [tiled_mma.make_fragment_C(oshape) for _ in range(4)]
    for ng in cutlass.range_constexpr(4):
        oacc[ng].fill(0.0)
    rs = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    rs.fill(0.0)
    pview = cute.make_layout(((4, 2), 1, CT // 16), stride=((1, 4), 0, 8))
    wrow = wid * 16

    for j in cutlass.range(j_beg, j_end):
        stage = (j - j_beg) % 2
        e0 = e0n
        e1 = e1n
        ent = entn
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if j + 1 < j_end:
            entn = sList[j + 1]
            t_next = tile_base + Int64(entn >> 18)
            _prefetch(
                mKP,
                mVP,
                mLb,
                sKV,
                sLb,
                kv_head + ((entn >> 8) & 1023) * CT,
                t_next * Int64(RT * CT),
                stage ^ 1,
                tidx,
            )
            bi = t_next * Int64(NGRP) + Int64(wid)
            e0n = mBnd[bi]
            e1n = mBnd[bi + Int64(1)]

        if ((ent >> wid) & 1) != 0:
            kv_off = stage * KV_STAGE
            sKc = cute.make_tensor(sKV.iterator + cute.assume(kv_off, divby=64), k_layout)
            ssK = copy_b.partition_S(sKc)
            accS.fill(0.0)
            for kk in cutlass.range_constexpr(DH // 16):
                cute.copy(copy_b, ssK[None, None, kk, 2], krv[2][None, None, kk])
                cute.gemm(tiled_mma, accS, qv[0][None, None, kk], kfr[2][None, None, kk], accS)
                cute.copy(copy_b, ssK[None, None, kk, 1], krv[1][None, None, kk])
                cute.gemm(tiled_mma, accS, qv[1][None, None, kk], kfr[1][None, None, kk], accS)
                cute.gemm(tiled_mma, accS, qv[0][None, None, kk], kfr[1][None, None, kk], accS)
                cute.copy(copy_b, ssK[None, None, kk, 0], krv[0][None, None, kk])
                cute.gemm(tiled_mma, accS, qv[2][None, None, kk], kfr[0][None, None, kk], accS)
                cute.gemm(tiled_mma, accS, qv[1][None, None, kk], kfr[0][None, None, kk], accS)
                cute.gemm(tiled_mma, accS, qv[0][None, None, kk], kfr[0][None, None, kk], accS)

            has_ent = e1 > e0

            lb_off = stage * LB_STAGE
            anycap = Int32(0)
            for i in cutlass.range_constexpr(16):
                xs = scale * accS[i]
                accS[i] = xs
                if cute.arch.fmax(xs, -xs) > Float32(CAP_KNEE):
                    anycap = Int32(1)
            ncap = Int32(1) if cute.arch.vote_any_sync(anycap != 0) else Int32(0)
            for _ in cutlass.range(ncap):
                for i in cutlass.range_constexpr(16):
                    accS[i] = _logit_cap(accS[i])
            for i in cutlass.range_constexpr(16):
                accS[i] = accS[i] * Float32(LOG2E)

            if has_ent:
                for nt in cutlass.range_constexpr(CT // 8):
                    for ri in cutlass.range_constexpr(2):
                        so = (wrow + g + 8 * ri) * LBP + 8 * nt + 2 * t0
                        cute.make_tensor(
                            sC2.iterator + cute.assume(so, divby=2), cute.make_layout(2)
                        ).store(
                            cute.make_tensor(
                                accS.iterator + (4 * nt + 2 * ri), cute.make_layout(2)
                            ).load()
                        )
            for nt in cutlass.range_constexpr(CT // 8):
                for ri in cutlass.range_constexpr(2):
                    so = lb_off + (wrow + g + 8 * ri) * LBP + 8 * nt + 2 * t0
                    lb2 = cute.make_tensor(
                        sLb.iterator + cute.assume(so, divby=2), cute.make_layout(2)
                    ).load()
                    i0 = 4 * nt + 2 * ri
                    accS[i0] = cute.math.exp2(accS[i0] + lb2[0], fastmath=True)
                    accS[i0 + 1] = cute.math.exp2(accS[i0 + 1] + lb2[1], fastmath=True)
            if has_ent:
                cute.arch.sync_warp()
                for i in cutlass.range_constexpr((16 * LBP) // 32):
                    sLb[lb_off + wrow * LBP + lane + 32 * i] = Float32(0.0)
                cute.arch.sync_warp()
                if e1 - e0 <= 32:
                    e = e0 + lane
                    valid = e < e1
                    ei = ent_base + Int64(e if valid else e0)
                    _band_round(mPair[ei], mT[ei], mB[ei], valid, lane, wid, wrow, sC2, sLb, lb_off)
                else:
                    _band_fold(
                        mPair,
                        mT,
                        mB,
                        ent_base,
                        e0,
                        e1,
                        lane,
                        wid * Int32(16 * CT),
                        wrow,
                        LBP,
                        sC2,
                        0,
                        sLb,
                        lb_off,
                        CAPE,
                    )
                for nt in cutlass.range_constexpr(CT // 8):
                    for ri in cutlass.range_constexpr(2):
                        so = lb_off + (wrow + g + 8 * ri) * LBP + 8 * nt + 2 * t0
                        bnd2 = cute.make_tensor(
                            sLb.iterator + cute.assume(so, divby=2), cute.make_layout(2)
                        ).load()
                        i0 = 4 * nt + 2 * ri
                        accS[i0] = accS[i0] + bnd2[0]
                        accS[i0 + 1] = accS[i0 + 1] + bnd2[1]
            for i in cutlass.range_constexpr(16):
                rs[(i % 4) // 2] = rs[(i % 4) // 2] + accS[i]

            ph, pm, pl = _split3(accS, 16)
            pv = [
                cute.make_tensor(ph.iterator, pview),
                cute.make_tensor(pm.iterator, pview),
                cute.make_tensor(pl.iterator, pview),
            ]
            ssVs = [
                copy_v.partition_S(
                    cute.make_tensor(
                        sKV.iterator + cute.assume(kv_off + 3 * CT * PLD + ng * 32, divby=8),
                        v_layout,
                    )
                )
                for ng in range(4)
            ]
            for kk in cutlass.range_constexpr(CT // 16):
                for vp in cutlass.range_constexpr(3):
                    vpc = 2 - vp
                    for ng in cutlass.range_constexpr(4):
                        cute.copy(copy_v, ssVs[ng][None, None, kk, vpc], vrv4[ng][None, None, kk])
                    for pp in cutlass.range_constexpr(vp + 1):
                        ppc = vp - pp
                        for ng in cutlass.range_constexpr(4):
                            cute.gemm(
                                tiled_mma,
                                oacc[ng],
                                pv[ppc][None, None, kk],
                                vfr4[ng][None, None, kk],
                                oacc[ng],
                            )

    cute.arch.cp_async_wait_group(0)

    for ri in cutlass.range_constexpr(2):
        sv = rs[ri]
        sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
        sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
        if cutlass.const_expr(SPLIT):
            slot = ((Int64(lp) * Int64(HD) + Int64(h)) * Int64(T1 - 1) + Int64(a)) * Int64(
                NS
            ) + Int64(sp)
            prow = slot * Int64(RT) + Int64(wrow + g + 8 * ri)
            for ng in cutlass.range_constexpr(4):
                for nt in cutlass.range_constexpr(4):
                    o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    o2[0] = oacc[ng][4 * nt + 2 * ri]
                    o2[1] = oacc[ng][4 * nt + 2 * ri + 1]
                    ooff = prow * Int64(DH) + Int64(ng * 32 + nt * 8 + 2 * t0)
                    cute.make_tensor(
                        mPO.iterator + cute.assume(ooff, divby=2), cute.make_layout(2)
                    ).store(o2.load())
            if t0 == 0:
                mPS[prow] = sv
        else:
            r = row_w + g + 8 * ri
            if r < N:
                am = mAm[pk * N + r]
                sd = mSid[pk * N + r]
                live = (am > 0) & (sd >= 0) & (sv > Float32(0.0))
                inv = Float32(1.0) / sv if live else Float32(0.0)
                lsev = cute.math.log2(sv) * Float32(LN2) if live else Float32(0.0)
                orow = ((Int64(lp) * Int64(N) + Int64(r)) * Int64(HT) + Int64(h)) * Int64(DH)
                for ng in cutlass.range_constexpr(4):
                    for nt in cutlass.range_constexpr(4):
                        o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        o2[0] = oacc[ng][4 * nt + 2 * ri] * inv if live else Float32(0.0)
                        o2[1] = oacc[ng][4 * nt + 2 * ri + 1] * inv if live else Float32(0.0)
                        ooff = orow + Int64(ng * 32 + nt * 8 + 2 * t0)
                        cute.make_tensor(
                            mO.iterator + cute.assume(ooff, divby=2), cute.make_layout(2)
                        ).store(o2.load())
                if t0 == 0:
                    mL[(Int64(lp) * Int64(HT) + Int64(h)) * Int64(N) + Int64(r)] = lsev


@cute.kernel
def _combine_kernel(
    mPO: cute.Tensor,
    mPS: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mO: cute.Tensor,
    mL: cute.Tensor,
    N: Int32,
    P: Int32,
    LP: Int32,
    TR: Int32,
    NS: Int32,
    HT: Int32,
    HD: cutlass.Constexpr[int],
):
    """One warp per (layer-pack, head, row): sum the NS split partials in split order, normalise, write o / lse."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    wg = Int64(bidx) * Int64(PREP_THR // 32) + Int64(tidx // 32)
    r = Int32(wg % Int64(N))
    rest = wg // Int64(N)
    h = Int32(rest % Int64(HD))
    lp = Int32(rest // Int64(HD))
    if lp < LP:
        pk = lp % P
        a = r // RT
        rl = r % RT
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acc.fill(0.0)
        sv = Float32(0.0)
        slot0 = ((Int64(lp) * Int64(HD) + Int64(h)) * Int64(TR) + Int64(a)) * Int64(NS)
        for s4 in cutlass.range((NS + 3) // 4):
            parts = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            svs = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            parts.fill(0.0)
            svs.fill(0.0)
            for u in cutlass.range_constexpr(4):
                s = s4 * 4 + u
                if s < NS:
                    prow = (slot0 + Int64(s)) * Int64(RT) + Int64(rl)
                    cute.make_tensor(parts.iterator + 4 * u, cute.make_layout(4)).store(
                        cute.make_tensor(
                            mPO.iterator + cute.assume(prow * Int64(DH) + Int64(4 * lane), divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
                    svs[u] = mPS[prow]
            for u in cutlass.range_constexpr(4):
                if s4 * 4 + u < NS:
                    acc.store(
                        acc.load()
                        + cute.make_tensor(parts.iterator + 4 * u, cute.make_layout(4)).load()
                    )
                    sv = sv + svs[u]
        am = mAm[pk * N + r]
        sd = mSid[pk * N + r]
        live = (am > 0) & (sd >= 0) & (sv > Float32(0.0))
        inv = Float32(1.0) / sv if live else Float32(0.0)
        o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(4):
            o4[e] = acc[e] * inv if live else Float32(0.0)
        orow = ((Int64(lp) * Int64(N) + Int64(r)) * Int64(HT) + Int64(h)) * Int64(DH)
        cute.make_tensor(
            mO.iterator + cute.assume(orow + Int64(4 * lane), divby=4), cute.make_layout(4)
        ).store(o4.load())
        if lane == 0:
            mL[(Int64(lp) * Int64(HT) + Int64(h)) * Int64(N) + Int64(r)] = (
                cute.math.log2(sv) * Float32(LN2) if live else Float32(0.0)
            )


@cute.jit
def _host(
    mQ,
    mK,
    mV,
    mKP,
    mVP,
    mRp,
    mCols,
    mLb,
    mOff,
    mPair,
    mT,
    mB,
    mCnt,
    mBnd,
    mMask,
    mAm,
    mSid,
    mO,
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
    N: Int32,
    NKP: Int32,
    P: Int32,
    LP: Int32,
    CAPT: Int32,
    CAPE: Int64,
    T1: Int32,
    TR: Int32,
    NS: Int32,
    SF1: Int32,
    SF2: Int32,
    SF3: Int32,
    tile_blocks: Int32,
    split_blocks: Int32,
    comb_blocks: Int32,
    scale: Float32,
    HT: Int32,
    HD: cutlass.Constexpr[int],
    SPLIT: cutlass.Constexpr[bool],
    stream,
):
    _prep_kernel(
        mK,
        mV,
        mKP,
        mVP,
        mLb,
        mOff,
        mPair,
        mCnt,
        mBnd,
        mMask,
        ks0,
        ks1,
        ks2,
        ks3,
        N,
        NKP,
        P,
        LP,
        CAPT,
        CAPE,
        tile_blocks,
        HD,
    ).launch(grid=[tile_blocks + split_blocks, 1, 1], block=[PREP_THR, 1, 1], stream=stream)
    _attn_kernel(
        mQ,
        mKP,
        mVP,
        mRp,
        mCols,
        mLb,
        mBnd,
        mMask,
        mPair,
        mT,
        mB,
        mAm,
        mSid,
        mO,
        mL,
        mPO,
        mPS,
        qs0,
        qs1,
        qs2,
        qs3,
        N,
        NKP,
        P,
        CAPT,
        CAPE,
        T1,
        NS,
        SF1,
        SF2,
        SF3,
        scale,
        HT,
        HD,
        SPLIT,
    ).launch(grid=[TR * NS * HD, LP, 1], block=[NTHR, 1, 1], stream=stream, min_blocks_per_mp=1)
    if cutlass.const_expr(SPLIT):
        _combine_kernel(mPO, mPS, mAm, mSid, mO, mL, N, P, LP, TR, NS, HT, HD).launch(
            grid=[comb_blocks, 1, 1], block=[PREP_THR, 1, 1], stream=stream
        )


_cache = {}
_lock = threading.Lock()
_SMS = {}


def _compiled(HD, split):
    key = (HD, split)
    with _lock:
        fn = _cache.get(key)
        if fn is None:
            f32, i32, i64, bf16 = Float32, Int32, Int64, cutlass.BFloat16
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            tens = [
                _fake1d(t)
                for t in (
                    f32,
                    f32,
                    f32,
                    bf16,
                    bf16,
                    i32,
                    i32,
                    f32,
                    i64,
                    i32,
                    f32,
                    f32,
                    i32,
                    i32,
                    i32,
                    i32,
                    i32,
                    f32,
                    f32,
                    f32,
                    f32,
                )
            ]
            fn = cute.compile(
                _host,
                *tens,
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int64(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int64(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(1),
                Int32(1),
                Int32(1),
                Float32(1.0),
                Int32(1),
                HD,
                split,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
    return fn


def _num_sms(dev):
    n = _SMS.get(dev)
    if n is None:
        n = _SMS[dev] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return n


_NONUNI = {(4096, 12, 1): (2, (920, 1024, 1024))}


def _nonuni(n, hd, lp, sms):
    return _NONUNI.get((n, hd, lp)) if sms == 108 else None


def _splits(tr, hd, lp, n, sms):
    """Column splits per (row tile, head): a shape-only choice (no data): minimise waves x (column tiles per split + a two-tile prologue / combine allowance) over the one-CTA-per-SM slots."""
    nu = _nonuni(n, hd, lp, sms)
    if nu is not None:
        return nu[0]
    tc = -(-n // CT)
    ctas = tr * hd * lp
    best, best_cost = 1, None
    for ns in range(1, min(tc, 16) + 1):
        waves = -(-ctas * ns // sms)
        cost = waves * (tc / ns + 2.0) + (1.0 if ns > 1 else 0.0)
        if best_cost is None or cost < best_cost * 0.97:
            best, best_cost = ns, cost
    return best


def _plan(nl, p_, hd, n, dev):
    lp = nl * p_
    tr = -(-n // RT)
    ns = _splits(tr, hd, lp, n, _num_sms(dev))
    return lp, tr, ns


def setup(context):
    ax = context["axes"]
    nl, p_, n, hd = int(ax["NL"]), int(ax["P"]), int(ax["N"]), int(ax["HD"])
    capt = int(ax["CAPT"])
    dev = torch.device(context["device"])
    lp, tr, ns = _plan(nl, p_, hd, n, dev)
    nkp = -(-n // CT) * CT
    part = lp * hd * tr * ns * RT if ns > 1 else 1
    st = {
        "kp": torch.zeros(lp * hd * nkp * 3 * DH, dtype=torch.bfloat16, device=dev),
        "vp": torch.zeros(lp * hd * nkp * 3 * DH, dtype=torch.bfloat16, device=dev),
        "bnd": torch.zeros(lp * capt * NGRP, dtype=torch.int32, device=dev),
        "mask": torch.zeros(lp * capt, dtype=torch.int32, device=dev),
        "po": torch.zeros(part * DH, dtype=torch.float32, device=dev),
        "ps": torch.zeros(part, dtype=torch.float32, device=dev),
        "ns": ns,
    }
    nu = _nonuni(n, hd, lp, _num_sms(dev))
    st["sf"] = tuple(nu[1]) if nu is not None and ns == nu[0] else (0, 0, 0)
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
        raise NotImplementedError("periodic dense tiles kernel: periodic == 1 only")
    nl, p_, hd, n, dh = (int(s) for s in q.shape)
    if dh != DH:
        raise ValueError("head dim must be 128")
    if tuple(k.stride()) != tuple(v.stride()):
        raise ValueError("k / v strides differ")
    for t in (q, k, v):
        if t.stride(-1) != 1 or any(s % 4 for s in t.stride()[:4]) or t.storage_offset() % 4:
            raise ValueError("q / k / v need unit last stride and 16-byte aligned rows")
    capt = int(pt_cols.shape[-1])
    cape = int(pt_pair.shape[-1])
    t1 = int(pt_rowptr.shape[-1])
    lp, tr, _ = _plan(nl, p_, hd, n, q.device)
    ns = state["ns"]
    nkp = -(-n // CT) * CT
    tile_blocks = -(-(lp * capt) // (PREP_THR // 32))
    split_blocks = -(-(lp * hd * nkp * 32) // PREP_THR)
    comb_blocks = -(-(lp * hd * n) // (PREP_THR // 32))
    fn = _compiled(hd, ns > 1)
    qs, ks = q.stride(), k.stride()
    fn(
        _flat(q),
        _flat(k),
        _flat(v),
        state["kp"],
        state["vp"],
        pt_rowptr.reshape(-1),
        pt_cols.reshape(-1),
        pt_lb.reshape(-1),
        pt_off.reshape(-1),
        pt_pair.reshape(-1),
        pt_t.reshape(-1),
        pt_b.reshape(-1),
        pt_counts.reshape(-1),
        state["bnd"],
        state["mask"],
        amask.reshape(-1),
        sid.reshape(-1),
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
        n,
        nkp,
        p_,
        lp,
        capt,
        cape,
        t1,
        tr,
        ns,
        state["sf"][0],
        state["sf"][1],
        state["sf"][2],
        tile_blocks,
        split_blocks,
        comb_blocks,
        float(scale),
        _out_ht(o, lse, p_, n),
    )
