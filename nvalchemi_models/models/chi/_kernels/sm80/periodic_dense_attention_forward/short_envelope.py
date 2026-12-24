# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from fwd_common import (  # noqa: F401
    CAP_KNEE,
    CAP_W,
    CT,
    DH,
    LOG2E,
    _cpa,
    _fake1d,
    _flat,
    _logit_cap,
    _out_ht,
)

RT = 128
NRB = RT + 1
CAPR = 256
LBQ = 36
SUB = 8
SUB_LG = 3
EK = 8
THR = 256
WPB = THR // 32
BWPB = 1
LWPB = 4
LWPB_F = 4
FUSE_MAX_N = 2048
AWPB = 8
ATHR = AWPB * 32
LN2 = 0.6931471805599453
EMPTY = -1.0e30
EMPTY_TEST = -1.0e29
WS_BUDGET = 1 << 29


def _bit(c):
    v = 1 << c
    return v - (1 << 32) if v >= (1 << 31) else v


@cute.jit
def _ctz(x):
    return Int32(31) - Int32(cute.arch.clz(x & (Int32(0) - x)))


@cute.jit
def _rank(col, x):
    """Number of lanes whose (ascending across lanes) col is below x."""
    pos = Int32(0)
    for st in cutlass.range_constexpr(5):
        w = 16 >> st
        v = cute.arch.shuffle_sync(col, pos + (w - 1))
        pos = pos + w if v < x else pos
    v = cute.arch.shuffle_sync(col, pos)
    pos = pos + 1 if v < x else pos
    return pos


@cute.jit
def _row(mX, kvb: Int64, jc, ks3: Int64, OFF32: cutlass.Constexpr[bool]):
    """Pointer to the lane's 4 dims of row jc of the head (OFF32: jc is already the 32-bit element offset of the row; the head base is loop invariant)."""
    if cutlass.const_expr(OFF32):
        return (mX.iterator + cute.assume(kvb, divby=4)) + cute.assume(jc, divby=4)
    else:
        return mX.iterator + cute.assume(kvb + Int64(jc) * ks3, divby=4)


@cute.jit
def _batch(
    mK,
    mV,
    mT,
    mB,
    q4,
    o4,
    jl,
    lbl,
    estl,
    ecl,
    valid,
    short_envelope,
    kvb: Int64,
    ks3: Int64,
    ebase: Int64,
    lane,
    scale: Float32,
    sPJ,
    pjb,
    OFF32: cutlass.Constexpr[bool],
    BS: cutlass.Constexpr[int],
    BLG: cutlass.Constexpr[int],
):
    """Pairs 0 .. short_envelope-1 of a batch (lane c holds pair c: column jl, lb, entries [estl, estl + ecl); lanes with valid = False hold a clamped in-range column and contribute 0)."""
    jo = jl * Int32(ks3) if cutlass.const_expr(OFF32) else jl
    nsub = (short_envelope + (BS - 1)) // BS
    sc = Float32(0.0)
    for sb in cutlass.range(nsub):
        part = cute.make_rmem_tensor(cute.make_layout(BS), Float32)
        for c in cutlass.range_constexpr(BS):
            jc = cute.arch.shuffle_sync(jo, sb * BS + c)
            k4 = cute.make_tensor(_row(mK, kvb, jc, ks3, OFF32), cute.make_layout(4)).load()
            part[c] = (q4[0] * k4[0] + q4[1] * k4[1]) + (q4[2] * k4[2] + q4[3] * k4[3])
        for st in cutlass.range_constexpr(BLG):
            half = BS >> (st + 1)
            off = 16 >> st
            upper = (lane & off) != 0
            for u in cutlass.range_constexpr(half):
                a = part[u]
                b = part[u + half]
                snd = a if upper else b
                kp = b if upper else a
                part[u] = kp + cute.arch.shuffle_sync_bfly(snd, offset=off)
        sv = part[0]
        for st in cutlass.range_constexpr(5 - BLG):
            sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=(16 >> BLG) >> st)
        rel = lane - sb * BS
        got = cute.arch.shuffle_sync(sv, (rel * (32 // BS)) & 31)
        sc = got if (rel >= 0) & (rel < BS) else sc
    xs = scale * sc
    anycap = cute.arch.vote_any_sync(cute.arch.fmax(xs, -xs) > Float32(CAP_KNEE))
    if anycap:
        xs = _logit_cap(xs)
    c2 = xs * Float32(LOG2E)
    pv = cute.math.exp2(c2 + lbl, fastmath=True)
    for e in cutlass.range(ecl):
        g = ebase + Int64(estl + e)
        pv = pv + cute.math.exp2(mT[g] * c2 + mB[g], fastmath=True)
    pv = pv if valid else Float32(0.0)
    pj = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    pji = cute.recast_tensor(pj, Int32)
    pj[0] = pv
    pji[1] = jo
    cute.arch.sync_warp()
    cute.make_tensor(
        sPJ.iterator + cute.assume(pjb + 2 * lane, divby=2), cute.make_layout(2)
    ).store(pj.load())
    cute.arch.sync_warp()
    for sb in cutlass.range(nsub):
        for c in cutlass.range_constexpr(BS):
            cc = sb * BS + c
            qj = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            qj.store(
                cute.make_tensor(
                    sPJ.iterator + cute.assume(pjb + 2 * cc, divby=2), cute.make_layout(2)
                ).load()
            )
            qji = cute.recast_tensor(qj, Int32)
            pc = qj[0]
            jc = qji[1]
            v4 = cute.make_tensor(_row(mV, kvb, jc, ks3, OFF32), cute.make_layout(4)).load()
            for e in cutlass.range_constexpr(4):
                o4[e] = o4[e] + pc * v4[e]
    return pv


@cute.kernel
def _bounds_kernel(
    mOff: cute.Tensor,
    mPair: cute.Tensor,
    mCnt: cute.Tensor,
    mRb: cute.Tensor,
    LP0: Int32,
    LPC: Int32,
    CAPT: cutlass.Constexpr[int],
    CAPE: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    wg = Int64(bidx) * Int64(BWPB) + Int64(tidx // 32)
    tile = Int32(wg % Int64(CAPT))
    lpl = Int32(wg // Int64(CAPT))
    if lpl < LPC:
        lp = LP0 + lpl
        ob = Int64(lp) * Int64(CAPT + 1) + Int64(tile)
        nnz = mCnt[lp * 3]
        o0 = mOff[ob]
        o1 = mOff[ob + Int64(1)]
        if tile < nnz:
            ebase = Int64(lp) * CAPE
            rbb = (Int64(lpl) * Int64(CAPT) + Int64(tile)) * Int64(NRB)
            nent = Int32(o1 - o0)
            nch = (nent + 31) // 32
            prev = Int32(-1)
            last = Int32(-1)
            for cg in cutlass.range((nch + 3) // 4):
                rows = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                for u in cutlass.range_constexpr(4):
                    e = o0 + Int64((cg * 4 + u) * 32 + lane)
                    rv = Int32(RT)
                    if e < o1:
                        rv = mPair[ebase + e] >> 5
                    rows[u] = rv
                for u in cutlass.range_constexpr(4):
                    ch = cg * 4 + u
                    if ch < nch:
                        row = rows[u]
                        e = o0 + Int64(ch * 32 + lane)
                        pr = cute.arch.shuffle_sync_up(row, 1)
                        pr = prev if lane == 0 else pr
                        if e < o1:
                            for r in cutlass.range(pr + 1, row + 1):
                                mRb[rbb + Int64(r)] = Int32(e)
                        nv = nent - ch * 32
                        nv = Int32(32) if nv > 32 else nv
                        last = cute.arch.shuffle_sync(row, nv - 1)
                        prev = cute.arch.shuffle_sync(row, 31)
            for rr in cutlass.range_constexpr(5):
                r = last + 1 + rr * 32 + lane
                if r <= RT:
                    mRb[rbb + Int64(r)] = Int32(o1)


@cute.kernel
def _list_kernel(
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mLb: cute.Tensor,
    mPair: cute.Tensor,
    mRb: cute.Tensor,
    mLst: cute.Tensor,
    mRc: cute.Tensor,
    mOff: cute.Tensor,
    N: cutlass.Constexpr[int],
    LP0: Int32,
    LPC: Int32,
    CAPT: cutlass.Constexpr[int],
    CAPE: cutlass.Constexpr[int],
    T1: cutlass.Constexpr[int],
    FUSE: cutlass.Constexpr[bool],
    LW: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    wg = Int64(bidx) * Int64(LW) + Int64(tidx // 32)
    i = Int32(wg % Int64(N))
    lpl = Int32(wg // Int64(N))
    smem = cutlass.utils.SmemAllocator()
    sL = smem.allocate_tensor(Float32, cute.make_layout(LW * 32 * LBQ), byte_alignment=16)
    wsl = (tidx // 32) * (32 * LBQ)
    if lpl < LPC:
        lp = LP0 + lpl
        a = i // RT
        r = i % RT
        rp0 = mRp[lp * T1 + a]
        rp1 = mRp[lp * T1 + a + 1]
        ntile = rp1 - rp0
        ebase = Int64(lp) * CAPE
        lbase = (Int64(lpl) * Int64(N) + Int64(i)) * Int64(CAPR * 4)
        pos = Int32(0)
        nround = (ntile + 31) // 32
        for rnd in cutlass.range(nround):
            ti = rnd * 32 + lane
            tile = rp0 + ti
            for i8 in cutlass.range_constexpr(8):
                tt = lane // 8 + 4 * i8
                if rnd * 32 + tt < ntile:
                    tgc = Int64(lp) * Int64(CAPT) + Int64(rp0 + rnd * 32 + tt)
                    srcl = (tgc * Int64(RT) + Int64(r)) * Int64(CT) + Int64(4 * (lane % 8))
                    _cpa(
                        sL.iterator + cute.assume(wsl + tt * LBQ + 4 * (lane % 8), divby=4),
                        mLb.iterator + cute.assume(srcl, divby=4),
                        16,
                        "cg",
                    )
            cute.arch.cp_async_commit_group()
            msk = Int32(0)
            ebits = Int32(0)
            colt = Int32(0)
            elo = Int32(0)
            ehi = Int32(0)
            lbr = cute.make_rmem_tensor(cute.make_layout(CT), Float32)
            lbr.fill(EMPTY)
            if ti < ntile:
                tg = Int64(lp) * Int64(CAPT) + Int64(tile)
                colt = mCols[tg]
                rbo = (Int64(lpl) * Int64(CAPT) + Int64(tile)) * Int64(NRB) + Int64(r)
                if cutlass.const_expr(FUSE):
                    ob = Int64(lp) * Int64(CAPT + 1) + Int64(tile)
                    lo = Int32(mOff[ob])
                    hi = Int32(mOff[ob + Int64(1)])
                    lo1 = lo
                    hi1 = hi
                    key0 = r * Int32(CT)
                    key1 = key0 + Int32(CT)
                    while (lo < hi) | (lo1 < hi1):
                        mid = (lo + hi) // 2
                        mid1 = (lo1 + hi1) // 2
                        act = lo < hi
                        act1 = lo1 < hi1
                        pm = mPair[ebase + Int64(mid if act else mid1)]
                        pm1 = mPair[ebase + Int64(mid1 if act1 else mid)]
                        if act:
                            if pm < key0:
                                lo = mid + 1
                            else:
                                hi = mid
                        if act1:
                            if pm1 < key1:
                                lo1 = mid1 + 1
                            else:
                                hi1 = mid1
                    elo = lo
                    ehi = lo1
                    mRb[rbo] = elo
                    if (r == RT - 1) | (i == N - 1):
                        mRb[rbo + Int64(1)] = ehi
                else:
                    elo = mRb[rbo]
                    ehi = mRb[rbo + Int64(1)]
                ne = ehi - elo
                for u in cutlass.range_constexpr(EK):
                    if u < ne:
                        ebits = ebits | (Int32(1) << (mPair[ebase + Int64(elo + u)] & Int32(31)))
                if ne > EK:
                    for e in cutlass.range(elo + EK, ehi):
                        ebits = ebits | (Int32(1) << (mPair[ebase + Int64(e)] & Int32(31)))
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
            if ti < ntile:
                for u in cutlass.range_constexpr(CT // 4):
                    v4 = cute.make_tensor(
                        sL.iterator + cute.assume(wsl + lane * LBQ + 4 * u, divby=4),
                        cute.make_layout(4),
                    ).load()
                    for e in cutlass.range_constexpr(4):
                        lbr[4 * u + e] = v4[e]
                for c in cutlass.range_constexpr(CT):
                    msk = msk | (Int32(_bit(c)) if lbr[c] > Float32(EMPTY_TEST) else Int32(0))
                msk = msk | ebits
            cntl = cute.arch.popc(msk)
            incl = cntl
            for d in cutlass.range_constexpr(5):
                off = 1 << d
                t = cute.arch.shuffle_sync_up(incl, off)
                incl = incl + t if lane >= off else incl
            total = cute.arch.shuffle_sync(incl, 31)
            if cutlass.const_expr(FUSE):
                excl = pos + incl - cntl
                multi = Int32(1) if cute.arch.popc(ebits) != ehi - elo else Int32(0)
                below_m = (Int32(1) << lane) - Int32(1)
                vm = cute.arch.vote_ballot_sync(msk != 0)
                while vm != 0:
                    src = _ctz(vm)
                    vm = vm & (vm - 1)
                    m_s = cute.arch.shuffle_sync(msk, src)
                    e_s = cute.arch.shuffle_sync(ebits, src)
                    elo_s = cute.arch.shuffle_sync(elo, src)
                    ehi_s = cute.arch.shuffle_sync(ehi, src)
                    colt_s = cute.arch.shuffle_sync(colt, src)
                    base_s = cute.arch.shuffle_sync(excl, src)
                    mul_s = cute.arch.shuffle_sync(multi, src)
                    est = elo_s + cute.arch.popc(e_s & below_m)
                    ec = (e_s >> lane) & Int32(1)
                    if mul_s != 0:
                        nbl = Int32(0)
                        nbl1 = Int32(0)
                        nch = (ehi_s - elo_s + 31) // 32
                        for ch in cutlass.range(nch):
                            e = elo_s + ch * 32 + lane
                            col = Int32(CT)
                            if e < ehi_s:
                                col = mPair[ebase + Int64(e)] & Int32(31)
                            nbl = nbl + _rank(col, lane)
                            nbl1 = nbl1 + _rank(col, lane + 1)
                        est = elo_s + nbl
                        ec = nbl1 - nbl
                    q = base_s + cute.arch.popc(m_s & below_m)
                    if (((m_s >> lane) & Int32(1)) != 0) & (q < CAPR):
                        rec = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                        recf = cute.recast_tensor(rec, Float32)
                        rec[0] = colt_s * CT + lane
                        rec[2] = est
                        rec[3] = ec
                        recf[1] = sL[wsl + src * LBQ + lane]
                        cute.make_tensor(
                            mLst.iterator + cute.assume(lbase + Int64(4) * Int64(q), divby=4),
                            cute.make_layout(4),
                        ).store(rec.load())
            else:
                if msk != 0:
                    p = pos + incl - cntl
                    rec = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                    recf = cute.recast_tensor(rec, Float32)
                    multi = cute.arch.popc(ebits) != ehi - elo
                    cur = elo
                    ncol = Int32(CT)
                    if multi & (cur < ehi):
                        ncol = mPair[ebase + Int64(cur)] & Int32(31)
                    m = msk
                    while m != 0:
                        c = _ctz(m)
                        m = m & (m - 1)
                        est = elo + cute.arch.popc(ebits & ((Int32(1) << c) - Int32(1)))
                        cnt = (ebits >> c) & Int32(1)
                        if multi:
                            est = cur
                            while ncol == c:
                                cur = cur + 1
                                ncol = Int32(CT)
                                if cur < ehi:
                                    ncol = mPair[ebase + Int64(cur)] & Int32(31)
                            cnt = cur - est
                        if p < CAPR:
                            rec[0] = colt * CT + c
                            rec[2] = est
                            rec[3] = cnt
                            recf[1] = sL[wsl + lane * LBQ + c]
                            cute.make_tensor(
                                mLst.iterator + cute.assume(lbase + Int64(4) * Int64(p), divby=4),
                                cute.make_layout(4),
                            ).store(rec.load())
                        p = p + 1
            pos = pos + total
            cute.arch.sync_warp()
        if lane == 0:
            mRc[Int64(lpl) * Int64(N) + Int64(i)] = pos


@cute.kernel
def _attn_kernel(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mLb: cute.Tensor,
    mPair: cute.Tensor,
    mT: cute.Tensor,
    mB: cute.Tensor,
    mRb: cute.Tensor,
    mLst: cute.Tensor,
    mRc: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mO: cute.Tensor,
    mL: cute.Tensor,
    qs0: cutlass.Constexpr[int],
    qs1: cutlass.Constexpr[int],
    qs2: cutlass.Constexpr[int],
    qs3: cutlass.Constexpr[int],
    ks0: cutlass.Constexpr[int],
    ks1: cutlass.Constexpr[int],
    ks2: cutlass.Constexpr[int],
    ks3: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    P: cutlass.Constexpr[int],
    LP0: Int32,
    CAPT: cutlass.Constexpr[int],
    CAPE: cutlass.Constexpr[int],
    T1: cutlass.Constexpr[int],
    HT: cutlass.Constexpr[int],
    scale: Float32,
    OFF32: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, lpl = cute.arch.block_idx()
    wid = tidx // 32
    lane = tidx % 32
    i = bx * AWPB + wid
    smem = cutlass.utils.SmemAllocator()
    sPJ = smem.allocate_tensor(Float32, cute.make_layout(AWPB * 64), byte_alignment=16)
    pjb = wid * 64
    if i < N:
        lp = LP0 + lpl
        ly = lp // P
        pk = lp % P
        qoff = Int64(ly) * qs0 + Int64(pk) * qs1 + Int64(h) * qs2 + Int64(i) * qs3 + Int64(4 * lane)
        q4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        q4.store(
            cute.make_tensor(mQ.iterator + cute.assume(qoff, divby=4), cute.make_layout(4)).load()
        )
        kvb = Int64(ly) * ks0 + Int64(pk) * ks1 + Int64(h) * ks2 + Int64(4 * lane)
        ebase = Int64(lp) * CAPE
        o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        o4.fill(0.0)
        rsl = Float32(0.0)
        bs = 4 if cutlass.const_expr(N >= 8000) else SUB
        blg = 2 if cutlass.const_expr(N >= 8000) else SUB_LG
        cnt = mRc[Int64(lpl) * Int64(N) + Int64(i)]
        if cnt <= CAPR:
            lbase = (Int64(lpl) * Int64(N) + Int64(i)) * Int64(CAPR * 4)
            nbt = (cnt + 31) // 32
            for b in cutlass.range(nbt):
                idx = b * 32 + lane
                jl = i
                lbl = Float32(EMPTY)
                estl = Int32(0)
                ecl = Int32(0)
                rec = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                recf = cute.recast_tensor(rec, Float32)
                if idx < cnt:
                    rec.store(
                        cute.make_tensor(
                            mLst.iterator + cute.assume(lbase + Int64(4) * Int64(idx), divby=4),
                            cute.make_layout(4),
                        ).load()
                    )
                    jl = rec[0]
                    lbl = recf[1]
                    estl = rec[2]
                    ecl = rec[3]
                short_envelope = cnt - b * 32
                short_envelope = Int32(32) if short_envelope > 32 else short_envelope
                pv = _batch(
                    mK,
                    mV,
                    mT,
                    mB,
                    q4,
                    o4,
                    jl,
                    lbl,
                    estl,
                    ecl,
                    idx < cnt,
                    short_envelope,
                    kvb,
                    ks3,
                    ebase,
                    lane,
                    scale,
                    sPJ,
                    pjb,
                    OFF32,
                    bs,
                    blg,
                )
                rsl = rsl + pv
        else:
            a = i // RT
            r = i % RT
            rp0 = mRp[lp * T1 + a]
            rp1 = mRp[lp * T1 + a + 1]
            for ti in cutlass.range(rp0, rp1):
                tg = Int64(lp) * Int64(CAPT) + Int64(ti)
                colt = mCols[tg]
                lbv = mLb[(tg * Int64(RT) + Int64(r)) * Int64(CT) + Int64(lane)]
                rbo = (Int64(lpl) * Int64(CAPT) + Int64(ti)) * Int64(NRB) + Int64(r)
                elo = mRb[rbo]
                ehi = mRb[rbo + Int64(1)]
                below = Int32(0)
                below1 = Int32(0)
                nch = (ehi - elo + 31) // 32
                for ch in cutlass.range(nch):
                    e = elo + ch * 32 + lane
                    col = Int32(CT)
                    if e < ehi:
                        col = mPair[ebase + Int64(e)] & Int32(31)
                    below = below + _rank(col, lane)
                    below1 = below1 + _rank(col, lane + 1)
                ec = below1 - below
                live = (lbv > Float32(EMPTY_TEST)) | (ec > 0)
                vm = cute.arch.vote_ballot_sync(live)
                if vm != 0:
                    jl = colt * CT + lane if live else i
                    pv = _batch(
                        mK,
                        mV,
                        mT,
                        mB,
                        q4,
                        o4,
                        jl,
                        lbv,
                        elo + below,
                        ec,
                        live,
                        Int32(32),
                        kvb,
                        ks3,
                        ebase,
                        lane,
                        scale,
                        sPJ,
                        pjb,
                        OFF32,
                        bs,
                        blg,
                    )
                    rsl = rsl + pv
        rs = rsl
        for d in cutlass.range_constexpr(5):
            rs = rs + cute.arch.shuffle_sync_bfly(rs, offset=1 << d)
        am = mAm[pk * N + i]
        sd = mSid[pk * N + i]
        live = (am > 0) & (sd >= 0) & (rs > Float32(0.0))
        inv = Float32(1.0) / rs if live else Float32(0.0)
        for e in cutlass.range_constexpr(4):
            o4[e] = o4[e] * inv if live else Float32(0.0)
        orow = ((Int64(lp) * Int64(N) + Int64(i)) * Int64(HT) + Int64(h)) * Int64(DH) + Int64(
            4 * lane
        )
        cute.make_tensor(mO.iterator + cute.assume(orow, divby=4), cute.make_layout(4)).store(
            o4.load()
        )
        if lane == 0:
            mL[(Int64(lp) * Int64(HT) + Int64(h)) * Int64(N) + Int64(i)] = (
                cute.math.log2(rs) * Float32(LN2) if live else Float32(0.0)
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
    mT,
    mB,
    mCnt,
    mAm,
    mSid,
    mO,
    mL,
    mRb,
    mLst,
    mRc,
    qs0: cutlass.Constexpr[int],
    qs1: cutlass.Constexpr[int],
    qs2: cutlass.Constexpr[int],
    qs3: cutlass.Constexpr[int],
    ks0: cutlass.Constexpr[int],
    ks1: cutlass.Constexpr[int],
    ks2: cutlass.Constexpr[int],
    ks3: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    P: cutlass.Constexpr[int],
    LP0: Int32,
    LPC: Int32,
    CAPT: cutlass.Constexpr[int],
    CAPE: cutlass.Constexpr[int],
    T1: cutlass.Constexpr[int],
    HD: cutlass.Constexpr[int],
    HT: cutlass.Constexpr[int],
    scale: Float32,
    bnd_blocks: Int32,
    list_blocks: Int32,
    att_blocks: Int32,
    OFF32: cutlass.Constexpr[bool],
    FUSE: cutlass.Constexpr[bool],
    stream,
):
    if cutlass.const_expr(FUSE):
        _list_kernel(
            mRp, mCols, mLb, mPair, mRb, mLst, mRc, mOff, N, LP0, LPC, CAPT, CAPE, T1, FUSE, LWPB_F
        ).launch(
            grid=[(LPC * N + (LWPB_F - 1)) // LWPB_F, 1, 1],
            block=[LWPB_F * 32, 1, 1],
            stream=stream,
        )
    else:
        _bounds_kernel(mOff, mPair, mCnt, mRb, LP0, LPC, CAPT, CAPE).launch(
            grid=[bnd_blocks, 1, 1], block=[BWPB * 32, 1, 1], stream=stream
        )
        _list_kernel(
            mRp, mCols, mLb, mPair, mRb, mLst, mRc, mOff, N, LP0, LPC, CAPT, CAPE, T1, FUSE, LWPB
        ).launch(grid=[list_blocks, 1, 1], block=[LWPB * 32, 1, 1], stream=stream)
    _attn_kernel(
        mQ,
        mK,
        mV,
        mRp,
        mCols,
        mLb,
        mPair,
        mT,
        mB,
        mRb,
        mLst,
        mRc,
        mAm,
        mSid,
        mO,
        mL,
        qs0,
        qs1,
        qs2,
        qs3,
        ks0,
        ks1,
        ks2,
        ks3,
        N,
        P,
        LP0,
        CAPT,
        CAPE,
        T1,
        HT,
        scale,
        OFF32,
    ).launch(grid=[att_blocks, HD, LPC], block=[ATHR, 1, 1], stream=stream)


_cache = {}
_lock = threading.Lock()


def _compiled(off32, qs, ks, n, p_, capt, cape, t1, hd, ht):
    key = ("short_envelope", off32, tuple(qs), tuple(ks), n, p_, capt, cape, t1, hd, ht)
    with _lock:
        fn = _cache.get(key)
        if fn is None:
            f32, i32, i64 = Float32, Int32, Int64
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            tens = [
                _fake1d(t)
                for t in (
                    f32,
                    f32,
                    f32,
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
                    f32,
                    f32,
                    i32,
                    i32,
                    i32,
                )
            ]
            fn = cute.compile(
                _host,
                *tens,
                *[int(x) for x in qs[:4]],
                *[int(x) for x in ks[:4]],
                n,
                p_,
                Int32(0),
                Int32(1),
                capt,
                cape,
                t1,
                hd,
                ht,
                Float32(1.0),
                Int32(1),
                Int32(1),
                Int32(1),
                off32,
                n <= FUSE_MAX_N,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
    return fn


def _off32(n, ks3):
    """K / V row offsets j * ks3 (j < N) fit in a signed 32-bit integer."""
    return n * ks3 < (1 << 31)


def _group(lp, n, capt):
    """Layer-packs per launch group: the list workspace of one group stays within WS_BUDGET bytes."""
    per = n * CAPR * 16 + capt * NRB * 4 + n * 4
    return max(1, min(lp, WS_BUDGET // per))


def setup(context):
    ax = context["axes"]
    n, lp, capt = int(ax["N"]), int(ax["NL"]) * int(ax["P"]), int(ax["CAPT"])
    dev = torch.device(context["device"])
    lpc = _group(lp, n, capt)
    st = {
        "lpc": lpc,
        "rb": torch.zeros(lpc * capt * NRB, dtype=torch.int32, device=dev),
        "lst": torch.zeros(lpc * n * CAPR * 4, dtype=torch.int32, device=dev),
        "rc": torch.zeros(lpc * n, dtype=torch.int32, device=dev),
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
    o,
    lse,
):
    if int(periodic) != 1:
        raise NotImplementedError("periodic dense tiles kernel: periodic == 1 only")
    nl, p_, hd, n, dh = (int(s) for s in q.shape)
    if dh != DH or n % 16:
        raise ValueError("head dim must be 128 and N a multiple of 16")
    if tuple(k.stride()) != tuple(v.stride()):
        raise ValueError("k / v strides differ")
    for t in (q, k, v):
        if t.stride(-1) != 1 or any(s % 4 for s in t.stride()[:4]) or t.storage_offset() % 4:
            raise ValueError("q / k / v need unit last stride and 16-byte aligned rows")
    capt = int(pt_cols.shape[-1])
    cape = int(pt_pair.shape[-1])
    t1 = int(pt_rowptr.shape[-1])
    lp = nl * p_
    ht = _out_ht(o, lse, p_, n)
    qs, ks = q.stride(), k.stride()
    fn = _compiled(_off32(n, int(k.stride(3))), qs, ks, n, p_, capt, cape, t1, hd, ht)
    lpc_max = state["lpc"]
    args = (
        _flat(q),
        _flat(k),
        _flat(v),
        pt_rowptr.reshape(-1),
        pt_cols.reshape(-1),
        pt_lb.reshape(-1),
        pt_off.reshape(-1),
        pt_pair.reshape(-1),
        pt_t.reshape(-1),
        pt_b.reshape(-1),
        pt_counts.reshape(-1),
        amask.reshape(-1),
        sid.reshape(-1),
        _flat(o),
        _flat(lse),
        state["rb"],
        state["lst"],
        state["rc"],
    )
    for lp0 in range(0, lp, lpc_max):
        lpc = min(lpc_max, lp - lp0)
        fn(
            *args,
            lp0,
            lpc,
            float(scale),
            -(-(lpc * capt) // BWPB),
            -(-(lpc * n) // LWPB),
            -(-n // AWPB),
        )
