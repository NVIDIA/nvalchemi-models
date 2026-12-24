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
LBP = CT + 8
KV_STAGE = 2 * 3 * CT * PLD
LB_STAGE = RT * LBP
NGRP = RT // 16 + 1
LN2 = 0.6931471805599453
PREP_THR = 256
HTHR = NTHR // 2


@cute.jit
def _prefetch(mKP, mVP, mLb, sKV, sLb, kv_row: Int64, lb_base: Int64, stage, tidx):
    """cp.async one kept tile into a stage (all threads): K pieces and the lb block by group A, V pieces by group B."""
    if tidx < HTHR:
        _pf_kl(mKP, mLb, sKV, sLb, kv_row, lb_base, stage, tidx)
    _pf_v(mVP, sKV, kv_row, stage, tidx - HTHR, tidx >= HTHR)
    cute.arch.cp_async_commit_group()


@cute.jit
def _pf_kl(mKP, mLb, sKV, sLb, kv_row: Int64, lb_base: Int64, stage, pt):
    """K pieces and the lb block of one kept tile by 128 threads: thread pt owns 16-byte chunk pt % 16 of keys pt // 16 + 8 m (one per-tile base plus compile-time offsets)."""
    kq = pt // 16
    ch = pt % 16
    if True:
        src0 = kv_row * Int64(3 * DH) + Int64(kq * (3 * DH) + ch * 8)
        pK = mKP.iterator + cute.assume(src0, divby=8)
        dK = sKV.iterator + cute.assume(stage * KV_STAGE + kq * PLD + ch * 8, divby=8)
        for i in cutlass.range_constexpr((CT * 3 * 16) // HTHR):
            kr = (i % (CT // 8)) * 8
            pc = i // (CT // 8)
            _cpa(dK + (pc * CT + kr) * PLD, pK + (kr * (3 * DH) + pc * DH), 16, "cg")
    if True:
        lr = pt // (CT // 4)
        lc = pt % (CT // 4)
        pL = mLb.iterator + cute.assume(lb_base + Int64(lr * CT + lc * 4), divby=4)
        dL = sLb.iterator + cute.assume(stage * LB_STAGE + lr * LBP + lc * 4, divby=4)
        for i in cutlass.range_constexpr((RT * CT // 4) // HTHR):
            _cpa(dL + i * 16 * LBP, pL + i * 16 * CT, 16, "cg")


@cute.jit
def _pf_v(mVP, sKV, kv_row: Int64, stage, pt, go):
    """V pieces of one kept tile by 128 threads (same chunk map as K)."""
    if go:
        kq = pt // 16
        ch = pt % 16
        src0 = kv_row * Int64(3 * DH) + Int64(kq * (3 * DH) + ch * 8)
        pV = mVP.iterator + cute.assume(src0, divby=8)
        dV = sKV.iterator + cute.assume(
            stage * KV_STAGE + 3 * CT * PLD + kq * PLD + ch * 8, divby=8
        )
        for i in cutlass.range_constexpr((CT * 3 * 16) // HTHR):
            kr = (i % (CT // 8)) * 8
            pc = i // (CT // 8)
            _cpa(dV + (pc * CT + kr) * PLD, pV + (kr * (3 * DH) + pc * DH), 16, "cg")


@cute.jit
def _split3_into(src, hb, mb, lb, n: cutlass.Constexpr[int]):
    """_split3 into preallocated bf16 register vectors (they live across the tile loop's iterations)."""
    a, b, c = _split3(src, n)
    hb.store(a.load())
    mb.store(b.load())
    lb.store(c.load())


@cute.jit
def _pv(tiled_mma, copy_v, sKV, kv_off, v_layout, vrv4, vfr4, ph, pm, pl, oacc, pview):
    """O += P V (six_term): V-piece outer, head-dim groups inner (16 independent accumulator n-tiles)."""
    pv = [
        cute.make_tensor(ph.iterator, pview),
        cute.make_tensor(pm.iterator, pview),
        cute.make_tensor(pl.iterator, pview),
    ]
    ssVs = [
        copy_v.partition_S(
            cute.make_tensor(
                sKV.iterator + cute.assume(kv_off + 3 * CT * PLD + ng * 32, divby=8), v_layout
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


@cute.jit
def _band_first(mPair, mT, mB, ent_base: Int64, e0, e1, lane, CAPE: Int64, fpr, ftt, fbb):
    """Load the first band-entry batch before QK MMA so its global latency overlaps the contraction."""
    if Int64(e1) + Int64(128) <= CAPE:
        rel0 = e0 - Int32((ent_base + Int64(e0)) % Int64(4))
        _fold_load_v(mPair, mT, mB, ent_base + Int64(rel0), lane, fpr, ftt, fbb)
    else:
        _fold_load(mPair, mT, mB, ent_base, e0, e0, e1, lane, fpr, ftt, fbb)


@cute.jit
def _band_fold_pre(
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
    fpr,
    ftt,
    fbb,
):
    """Band fold with the first batch already resident in registers."""
    fky = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    fsl = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    fcs = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    if Int64(e1) + Int64(128) <= CAPE:
        rel0 = e0 - Int32((ent_base + Int64(e0)) % Int64(4))
        nbatch = (e1 - rel0 + 127) // 128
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
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mBnd: cute.Tensor,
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
    bnd_blocks: Int32,
    HD: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if bidx < bnd_blocks:
        gid = Int64(bidx) * Int64(PREP_THR) + Int64(tidx)
        w = Int32(gid % Int64(NGRP))
        rest = gid // Int64(NGRP)
        tile = Int32(rest % Int64(CAPT))
        lp = Int32(rest // Int64(CAPT))
        if lp < LP:
            nnz = mCnt[lp * 3]
            if tile < nnz:
                ob = Int64(lp) * Int64(CAPT + 1) + Int64(tile)
                lo = mOff[ob]
                hi = mOff[ob + Int64(1)]
                key = w * Int32(16 * CT)
                ebase = Int64(lp) * CAPE
                while lo < hi:
                    mid = (lo + hi) // Int64(2)
                    if mPair[ebase + mid] < key:
                        lo = mid + Int64(1)
                    else:
                        hi = mid
                mBnd[(Int64(lp) * Int64(CAPT) + Int64(tile)) * Int64(NGRP) + Int64(w)] = Int32(lo)
    else:
        gid = Int64(bidx - bnd_blocks) * Int64(PREP_THR) + Int64(tidx)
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
            dst = ((Int64(lp) * Int64(HD) + Int64(h)) * Int64(NKP) + Int64(key)) * Int64(
                3 * DH
            ) + Int64(4 * quad)
            kh, km, kl = _split3(kf, 4)
            vh, vm, vl = _split3(vf, 4)
            kp = (kh, km, kl)
            vp = (vh, vm, vl)
            for pc in cutlass.range_constexpr(3):
                cute.make_tensor(
                    mKP.iterator + cute.assume(dst + Int64(pc * DH), divby=4), cute.make_layout(4)
                ).store(kp[pc].load())
                cute.make_tensor(
                    mVP.iterator + cute.assume(dst + Int64(pc * DH), divby=4), cute.make_layout(4)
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
    scale: Float32,
    HT: Int32,
    SPT: Int32,
    TWO: cutlass.Constexpr[bool],
    HD: cutlass.Constexpr[int],
):
    """Grid x = the (row tile, head) units (TWO = 0: one CTA per unit, o / lse written directly) or 2 x units (TWO = 1: CTA u takes the unit's kept tiles [0, min(nt, SPT)), CTA units + u the rest; both write an unnormalised partial (O, sum p) to slot (u, part) that the combine kernel sums in part order; first parts first in block order)."""
    tidx, _, _ = cute.arch.thread_idx()
    cidx, _, lp = cute.arch.block_idx()
    units = (T1 - 1) * HD
    if cutlass.const_expr(TWO):
        big = cidx < units
        u = cidx if big else cidx - units
    else:
        big = True
        u = cidx
    a = u // HD
    h = u % HD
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

    rp0a = mRp[lp * T1 + a]
    rp1 = mRp[lp * T1 + a + 1]
    nt_all = rp1 - rp0a
    sj = nt_all if nt_all < SPT else SPT
    j_beg = Int32(0) if big else sj
    j_end = sj if big else nt_all
    ntile = j_end - j_beg
    rp0 = rp0a + j_beg
    kv_head = (Int64(lp) * Int64(HD) + Int64(h)) * Int64(NKP)
    tile_base = Int64(lp) * Int64(CAPT)
    ent_base = Int64(lp) * CAPE

    e0n = Int32(0)
    e1n = Int32(0)
    if ntile > 0:
        t_first = tile_base + Int64(rp0)
        col0 = mCols[t_first]
        _prefetch(
            mKP,
            mVP,
            mLb,
            sKV,
            sLb,
            kv_head + Int64(col0 * CT),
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

    grp_b = wid >= NWARP // 2
    grp_a = wid < NWARP // 2
    phs = cute.make_rmem_tensor(cute.make_layout(16), cutlass.BFloat16)
    pms = cute.make_rmem_tensor(cute.make_layout(16), cutlass.BFloat16)
    pls = cute.make_rmem_tensor(cute.make_layout(16), cutlass.BFloat16)
    bpr = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    btt = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    bbb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for j in cutlass.range(ntile):
        stage = j % 2
        e0 = e0n
        e1 = e1n
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        t_next = tile_base + Int64(rp0 + j + 1)
        kv_next = kv_head
        if j + 1 < ntile:
            coln = mCols[t_next]
            kv_next = kv_head + Int64(coln * CT)
            if grp_a:
                _pf_kl(mKP, mLb, sKV, sLb, kv_next, t_next * Int64(RT * CT), stage ^ 1, tidx)
                cute.arch.cp_async_commit_group()
            bi = t_next * Int64(NGRP) + Int64(wid)
            e0n = mBnd[bi]
            e1n = mBnd[bi + Int64(1)]
        if grp_b:
            if j > 0:
                _pv(
                    tiled_mma,
                    copy_v,
                    sKV,
                    (stage ^ 1) * KV_STAGE,
                    v_layout,
                    vrv4,
                    vfr4,
                    phs,
                    pms,
                    pls,
                    oacc,
                    pview,
                )
            cute.arch.barrier(barrier_id=1, number_of_threads=HTHR)
            if j + 1 < ntile:
                _pf_v(mVP, sKV, kv_next, stage ^ 1, tidx - HTHR, j + 1 < ntile)
                cute.arch.cp_async_commit_group()

        has_ent = e1 > e0
        if has_ent:
            _band_first(mPair, mT, mB, ent_base, e0, e1, lane, CAPE, bpr, btt, bbb)

        kv_off = stage * KV_STAGE
        sKc = cute.make_tensor(sKV.iterator + cute.assume(kv_off, divby=64), k_layout)
        ssK = copy_b.partition_S(sKc)
        accS.fill(0.0)
        for kk in cutlass.range_constexpr(DH // 16):
            for pc in cutlass.range_constexpr(3):
                cute.copy(copy_b, ssK[None, None, kk, pc], krv[pc][None, None, kk])
            cute.gemm(tiled_mma, accS, qv[2][None, None, kk], kfr[0][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qv[1][None, None, kk], kfr[1][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qv[0][None, None, kk], kfr[2][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qv[1][None, None, kk], kfr[0][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qv[0][None, None, kk], kfr[1][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qv[0][None, None, kk], kfr[0][None, None, kk], accS)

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
            _band_fold_pre(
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
                bpr,
                btt,
                bbb,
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

        _split3_into(accS, phs, pms, pls, 16)
        if grp_a:
            _pv(tiled_mma, copy_v, sKV, kv_off, v_layout, vrv4, vfr4, phs, pms, pls, oacc, pview)

    if grp_b:
        if ntile > 0:
            _pv(
                tiled_mma,
                copy_v,
                sKV,
                ((ntile - 1) % 2) * KV_STAGE,
                v_layout,
                vrv4,
                vfr4,
                phs,
                pms,
                pls,
                oacc,
                pview,
            )
    cute.arch.cp_async_wait_group(0)

    if cutlass.const_expr(TWO):
        slot = (Int64(lp) * Int64(units) + Int64(u)) * Int64(2) + (Int64(0) if big else Int64(1))
        for ri in cutlass.range_constexpr(2):
            sv = rs[ri]
            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
            prow = slot * Int64(RT) + Int64(wid * 16 + g + 8 * ri)
            for ng in cutlass.range_constexpr(4):
                for nt in cutlass.range_constexpr(4):
                    o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    o2[0] = oacc[ng][4 * nt + 2 * ri]
                    o2[1] = oacc[ng][4 * nt + 2 * ri + 1]
                    poff = prow * Int64(DH) + Int64(ng * 32 + nt * 8 + 2 * t0)
                    cute.make_tensor(
                        mPO.iterator + cute.assume(poff, divby=2), cute.make_layout(2)
                    ).store(o2.load())
            if t0 == 0:
                mPS[prow] = sv
    else:
        for ri in cutlass.range_constexpr(2):
            sv = rs[ri]
            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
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
    T1: Int32,
    HT: Int32,
    HD: cutlass.Constexpr[int],
):
    """One warp per (layer-pack, head, row): sum the two part partials in part order, normalise, write o / lse (no-op when the attention grid wrote o / lse directly)."""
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
        units = (T1 - 1) * HD
        slot0 = (Int64(lp) * Int64(units) + Int64(a * HD + h)) * Int64(2)
        prow0 = slot0 * Int64(RT) + Int64(rl)
        prow1 = prow0 + Int64(RT)
        p0 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        p1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        p0.store(
            cute.make_tensor(
                mPO.iterator + cute.assume(prow0 * Int64(DH) + Int64(4 * lane), divby=4),
                cute.make_layout(4),
            ).load()
        )
        p1.store(
            cute.make_tensor(
                mPO.iterator + cute.assume(prow1 * Int64(DH) + Int64(4 * lane), divby=4),
                cute.make_layout(4),
            ).load()
        )
        sv = mPS[prow0] + mPS[prow1]
        am = mAm[pk * N + r]
        sd = mSid[pk * N + r]
        live = (am > 0) & (sd >= 0) & (sv > Float32(0.0))
        inv = Float32(1.0) / sv if live else Float32(0.0)
        o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(4):
            o4[e] = (p0[e] + p1[e]) * inv if live else Float32(0.0)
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
    bnd_blocks: Int32,
    split_blocks: Int32,
    scale: Float32,
    HT: Int32,
    SPT: Int32,
    TWO: cutlass.Constexpr[bool],
    HD: cutlass.Constexpr[int],
    stream,
):
    _prep_kernel(
        mK,
        mV,
        mKP,
        mVP,
        mOff,
        mPair,
        mCnt,
        mBnd,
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
        bnd_blocks,
        HD,
    ).launch(grid=[bnd_blocks + split_blocks, 1, 1], block=[PREP_THR, 1, 1], stream=stream)
    _attn_kernel(
        mQ,
        mKP,
        mVP,
        mRp,
        mCols,
        mLb,
        mBnd,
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
        scale,
        HT,
        SPT,
        TWO,
        HD,
    ).launch(
        grid=[(T1 - 1) * HD * (TWO + 1), 1, LP],
        block=[NTHR, 1, 1],
        stream=stream,
        min_blocks_per_mp=1,
    )
    if cutlass.const_expr(TWO):
        _combine_kernel(mPO, mPS, mAm, mSid, mO, mL, N, P, LP, T1, HT, HD).launch(
            grid=[(LP * HD * N + PREP_THR // 32 - 1) // (PREP_THR // 32), 1, 1],
            block=[PREP_THR, 1, 1],
            stream=stream,
        )


_cache = {}
_lock = threading.Lock()


def _compiled(HD, two):
    key = (HD, two)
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
                Float32(1.0),
                Int32(1),
                Int32(1),
                two,
                HD,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
    return fn


def setup(context):
    ax = context["axes"]
    nl, p_, n, hd = int(ax["NL"]), int(ax["P"]), int(ax["N"]), int(ax["HD"])
    capt = int(ax["CAPT"])
    dev = torch.device(context["device"])
    lp = nl * p_
    nkp = -(-n // CT) * CT
    tr = -(-n // RT)
    units = tr * hd
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    spt, two = _split_point(units, sms, -(-n // CT))
    st = {
        "kp": torch.zeros(lp * hd * nkp * 3 * DH, dtype=torch.bfloat16, device=dev),
        "vp": torch.zeros(lp * hd * nkp * 3 * DH, dtype=torch.bfloat16, device=dev),
        "bnd": torch.zeros(lp * capt * NGRP, dtype=torch.int32, device=dev),
        "po": torch.zeros(
            (lp * units * 2 * RT * DH) if two else 4, dtype=torch.float32, device=dev
        ),
        "ps": torch.zeros((lp * units * 2 * RT) if two else 4, dtype=torch.float32, device=dev),
        "spt": spt,
        "two": two,
    }
    return {"state": st, "input_buffers": {}}


def _split_point(units, sms, tpr, c=1.0):
    """Shape-only two-level split."""
    import heapq

    def makespan(costs):
        heap = [0.0] * min(sms, len(costs))
        heapq.heapify(heap)
        end = 0.0
        for cost in costs:
            t = heapq.heappop(heap) + cost
            end = max(end, t)
            heapq.heappush(heap, t)
        return end

    if tpr < 2 or units < 1:
        return tpr, False
    base = makespan([tpr + c] * units)
    best_s, best_cost = tpr, base
    for s_ in range(1, tpr):
        cost = makespan([s_ + c] * units + [tpr - s_ + c] * units)
        if cost < best_cost - 1e-9:
            best_s, best_cost = s_, cost
    if best_cost > 0.985 * base:
        return tpr, False
    return best_s, True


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
    _ = t1 - 1
    lp = nl * p_
    nkp = -(-n // CT) * CT
    bnd_blocks = -(-(lp * capt * NGRP) // PREP_THR)
    split_blocks = -(-(lp * hd * nkp * 32) // PREP_THR)
    fn = _compiled(hd, state["two"])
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
        bnd_blocks,
        split_blocks,
        float(scale),
        _out_ht(o, lse, p_, n),
        int(state["spt"]),
    )
