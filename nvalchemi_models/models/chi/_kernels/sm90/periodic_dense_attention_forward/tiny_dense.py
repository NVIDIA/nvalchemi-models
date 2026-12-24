# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack

F32 = Float32
I32 = Int32

DH = 128
RT = 128
CT = 32
RG = 16
NTH = 512
ECH = 4096
KP = 132
MAX_NTC = 5
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
EMPTY = -1.0e30


@cute.jit
def _fmax(a, b):
    return a if a > b else b


@cute.jit
def _tanh_pos(y):
    return 1.0 - 2.0 * cute.arch.rcp_approx(cute.math.exp2(2.0 * y * LOG2E, fastmath=True) + 1.0)


@cute.jit
def _cap(x):
    a = x if x >= 0.0 else -x
    mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
    sat = mag if x > 0.0 else -mag
    return x if a <= CAP_KNEE else sat


@cute.jit
def _lds4(addr, frag):
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout((4,))
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _sts4(addr, frag):
    dst = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout((4,))
    )
    cute.autovec_copy(frag, dst)


@cute.kernel
def _tiny_kernel(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    NTC: cutlass.Constexpr,
):
    NPAD = CT * NTC
    SB = max(4 * RG * NPAD, 4 * RG * DH)
    CH = ECH
    NW = NTH // 32
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, z = cute.arch.block_idx()
    P = mq.shape[1]
    N = mq.shape[3]
    li = z // P
    pk = z % P
    r0 = bx * RG
    a = r0 // RT
    r0l = r0 - a * RT
    kgrp = r0l // RG
    warp = tidx // 32
    lane = tidx % 32

    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(F32, cute.make_layout((RG * KP,)), 16)
    sKV = smem.allocate_tensor(F32, cute.make_layout((NPAD * KP,)), 16)
    sS = smem.allocate_tensor(F32, cute.make_layout((SB,)), 16)
    sP = smem.allocate_tensor(F32, cute.make_layout((NPAD * RG,)), 16)
    sEP = smem.allocate_tensor(I32, cute.make_layout((CH,)), 16)
    sET = smem.allocate_tensor(F32, cute.make_layout((CH,)), 16)
    sEB = smem.allocate_tensor(F32, cute.make_layout((CH,)), 16)
    sST = smem.allocate_tensor(I32, cute.make_layout((RG * NPAD,)), 16)
    sEN = smem.allocate_tensor(I32, cute.make_layout((RG * NPAD,)), 16)
    sRng = smem.allocate_tensor(I32, cute.make_layout((2 * NTC,)), 16)
    sLs = smem.allocate_tensor(F32, cute.make_layout((4 * RG,)), 16)
    sqa = sQ.iterator.toint()
    ska = sKV.iterator.toint()
    ssa = sS.iterator.toint()
    spa = sP.iterator.toint()

    m1 = mprm[li, 1, 3]
    m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
    mref2 = m_ref * LOG2E

    rp_lo = mrp[li, pk, a]
    rp_hi = mrp[li, pk, a + 1]
    nt = rp_hi - rp_lo
    nt = nt if nt < NTC else Int32(NTC)

    atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), F32, num_bits_per_copy=128
    )
    atom_i = cute.make_copy_atom(cpasync.CopyG2SOp(), I32, num_bits_per_copy=32)
    atom_f = cute.make_copy_atom(cpasync.CopyG2SOp(), F32, num_bits_per_copy=32)
    ch4 = tidx % 32
    rw = tidx // 32
    qbase = mq.iterator.toint()
    qo0 = (
        Int64(li) * mq.stride[0]
        + Int64(pk) * mq.stride[1]
        + Int64(h) * mq.stride[2]
        + Int64(4 * ch4)
    )
    for it in cutlass.range_constexpr(RG // NW):
        row = rw + NW * it
        src = cute.make_tensor(
            cute.make_ptr(
                F32,
                qbase + 4 * (qo0 + Int64(r0 + row) * mq.stride[3]),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout((4,)),
        )
        dst = cute.make_tensor(
            cute.make_ptr(
                F32, sqa + 4 * (row * KP + 4 * ch4), cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((4,)),
        )
        cute.copy(atom, src, dst)
    cl = cute.make_rmem_tensor((NTC,), I32)
    for s in cutlass.range_constexpr(NTC):
        cl[s] = Int32(0)
        if s < nt:
            cl[s] = mcols[li, pk, rp_lo + s] * CT
    kbase = mk.iterator.toint()
    ko0 = (
        Int64(li) * mk.stride[0]
        + Int64(pk) * mk.stride[1]
        + Int64(h) * mk.stride[2]
        + Int64(4 * ch4)
    )
    for s in cutlass.range_constexpr(NTC):
        if s < nt:
            for it in cutlass.range_constexpr(CT // NW):
                kr = rw + NW * it
                j = cl[s] + kr
                j = j if j < N else N - 1
                src = cute.make_tensor(
                    cute.make_ptr(
                        F32,
                        kbase + 4 * (ko0 + Int64(j) * mk.stride[3]),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((4,)),
                )
                dst = cute.make_tensor(
                    cute.make_ptr(
                        F32,
                        ska + 4 * ((s * CT + kr) * KP + 4 * ch4),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout((4,)),
                )
                cute.copy(atom, src, dst)
    cute.arch.cp_async_commit_group()

    NPT = (RG * NPAD + NTH - 1) // NTH
    lbr = cute.make_rmem_tensor((NPT,), F32)
    lbbase = mlb.iterator.toint()
    lbo0 = Int64(li) * mlb.stride[0] + Int64(pk) * mlb.stride[1]
    for u in cutlass.range_constexpr(NPT):
        pi = tidx + NTH * u
        rr = pi // NPAD
        jj = pi % NPAD
        s_ = jj // CT
        lbr[u] = F32(EMPTY)
        if s_ < nt and rr < RG:
            lbo = (
                lbo0
                + Int64(rp_lo + s_) * mlb.stride[2]
                + Int64(r0l + rr) * mlb.stride[3]
                + Int64(jj % CT)
            )
            lbr[u] = cute.make_tensor(
                cute.make_ptr(F32, lbbase + 4 * lbo, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1,)),
            )[0]

    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()

    rq = lane // 8
    kq = lane % 8
    if warp < NW // 2:
        for itm in cutlass.range(warp, 4 * nt, NW // 2, unroll=1):
            s = itm // 4
            dq = itm % 4
            acc = cute.make_rmem_tensor((16,), F32)
            acc.fill(0.0)
            qa = sqa + 4 * (rq * KP + dq * 32)
            ka = ska + 4 * ((s * CT + kq) * KP + dq * 32)
            qf = cute.make_rmem_tensor((32,), F32)
            kf = cute.make_rmem_tensor((32,), F32)
            for i in cutlass.range_constexpr(4):
                _lds4(
                    qa + 4 * (4 * i * KP),
                    cute.make_tensor(qf.iterator + 4 * i, cute.make_layout(4)),
                )
            for u in cutlass.range_constexpr(4):
                _lds4(
                    ka + 4 * (8 * u * KP),
                    cute.make_tensor(kf.iterator + 4 * u, cute.make_layout(4)),
                )
            for dc in cutlass.range_constexpr(8):
                cur = 16 * (dc % 2)
                nxt = 16 * ((dc + 1) % 2)
                if const_expr(dc < 7):
                    for i in cutlass.range_constexpr(4):
                        _lds4(
                            qa + 4 * (4 * i * KP + 4 * (dc + 1)),
                            cute.make_tensor(qf.iterator + nxt + 4 * i, cute.make_layout(4)),
                        )
                    for u in cutlass.range_constexpr(4):
                        _lds4(
                            ka + 4 * (8 * u * KP + 4 * (dc + 1)),
                            cute.make_tensor(kf.iterator + nxt + 4 * u, cute.make_layout(4)),
                        )
                for x in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(4):
                        for u in cutlass.range_constexpr(4):
                            acc[4 * i + u] = (
                                acc[4 * i + u] + qf[cur + 4 * i + x] * kf[cur + 4 * u + x]
                            )
            for i in cutlass.range_constexpr(4):
                for u in cutlass.range_constexpr(4):
                    sS[(dq * RG + rq + 4 * i) * NPAD + s * CT + kq + 8 * u] = acc[4 * i + u]

        cute.arch.barrier(barrier_id=2, number_of_threads=NTH // 2)
        vbase = mv.iterator.toint()
        vo0 = (
            Int64(li) * mv.stride[0]
            + Int64(pk) * mv.stride[1]
            + Int64(h) * mv.stride[2]
            + Int64(4 * ch4)
        )
        for s in cutlass.range_constexpr(NTC):
            if s < nt:
                for it in cutlass.range_constexpr(CT // (NW // 2)):
                    kr = rw + (NW // 2) * it
                    j = cl[s] + kr
                    j = j if j < N else N - 1
                    src = cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            vbase + 4 * (vo0 + Int64(j) * mv.stride[3]),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((4,)),
                    )
                    dst = cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            ska + 4 * ((s * CT + kr) * DH + 4 * ch4),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout((4,)),
                    )
                    cute.copy(atom, src, dst)
        cute.arch.cp_async_commit_group()

    wsr0 = warp - NW // 2
    if wsr0 < 0:
        wsr0 = Int32(2 * nt)
    if const_expr(NTC == 5):
        wsr1 = wsr0 + NW // 2
        if wsr0 < 2 and wsr1 < 2 * nt:
            g0 = rp_lo + (wsr0 >> 1)
            g1 = rp_lo + (wsr1 >> 1)
            kt0 = kgrp + (wsr0 & 1)
            kt1 = kgrp + (wsr1 & 1)
            lo0 = Int32(moff[li, pk, g0])
            hi0 = Int32(moff[li, pk, g0 + 1])
            lo1 = Int32(moff[li, pk, g1])
            hi1 = Int32(moff[li, pk, g1 + 1])
            while (hi0 - lo0 > 128) | (hi1 - lo1 > 128):
                active0 = hi0 - lo0 > 128
                active1 = hi1 - lo1 > 128
                step0 = Int32(1)
                step1 = Int32(1)
                if active0:
                    step0 = (hi0 - lo0 + 127) // 128
                if active1:
                    step1 = (hi1 - lo1 + 127) // 128
                cnt0 = Int32(0)
                cnt1 = Int32(0)
                for u in cutlass.range_constexpr(4):
                    pos0 = lo0 + (lane + 32 * u) * step0
                    pos1 = lo1 + (lane + 32 * u) * step1
                    pred0 = cutlass.Boolean(False)
                    pred1 = cutlass.Boolean(False)
                    if active0:
                        if pos0 < hi0:
                            pred0 = (mpair[li, pk, pos0] >> 9) < kt0
                    if active1:
                        if pos1 < hi1:
                            pred1 = (mpair[li, pk, pos1] >> 9) < kt1
                    cnt0 = cnt0 + cute.arch.popc(cute.arch.vote_ballot_sync(pred0))
                    cnt1 = cnt1 + cute.arch.popc(cute.arch.vote_ballot_sync(pred1))
                if active0:
                    if cnt0 == 0:
                        hi0 = lo0
                    else:
                        nhi0 = lo0 + cnt0 * step0
                        lo0 = lo0 + (cnt0 - 1) * step0 + 1
                        hi0 = nhi0 if nhi0 < hi0 else hi0
                if active1:
                    if cnt1 == 0:
                        hi1 = lo1
                    else:
                        nhi1 = lo1 + cnt1 * step1
                        lo1 = lo1 + (cnt1 - 1) * step1 + 1
                        hi1 = nhi1 if nhi1 < hi1 else hi1
            cnt0 = Int32(0)
            cnt1 = Int32(0)
            for u in cutlass.range_constexpr(4):
                pos0 = lo0 + lane + 32 * u
                pos1 = lo1 + lane + 32 * u
                pred0 = cutlass.Boolean(False)
                pred1 = cutlass.Boolean(False)
                if pos0 < hi0:
                    pred0 = (mpair[li, pk, pos0] >> 9) < kt0
                if pos1 < hi1:
                    pred1 = (mpair[li, pk, pos1] >> 9) < kt1
                cnt0 = cnt0 + cute.arch.popc(cute.arch.vote_ballot_sync(pred0))
                cnt1 = cnt1 + cute.arch.popc(cute.arch.vote_ballot_sync(pred1))
            if lane == 0:
                sRng[wsr0] = lo0 + cnt0
                sRng[wsr1] = lo1 + cnt1
            wsr0 = Int32(2 * nt)
    for wsr in cutlass.range(wsr0, 2 * nt, NW // 2, unroll=1):
        g = rp_lo + (wsr >> 1)
        kt = kgrp + (wsr & 1)
        lo_ = Int32(moff[li, pk, g])
        hi_ = Int32(moff[li, pk, g + 1])
        while hi_ - lo_ > 128:
            step = (hi_ - lo_ + 127) // 128
            cnt = Int32(0)
            for u in cutlass.range_constexpr(4):
                pos = lo_ + (lane + 32 * u) * step
                pred = cutlass.Boolean(False)
                if pos < hi_:
                    pred = (mpair[li, pk, pos] >> 9) < kt
                cnt = cnt + cute.arch.popc(cute.arch.vote_ballot_sync(pred))
            if cnt == 0:
                hi_ = lo_
            else:
                nhi = lo_ + cnt * step
                lo_ = lo_ + (cnt - 1) * step + 1
                hi_ = nhi if nhi < hi_ else hi_
        cnt = Int32(0)
        for u in cutlass.range_constexpr(4):
            pos = lo_ + lane + 32 * u
            pred = cutlass.Boolean(False)
            if pos < hi_:
                pred = (mpair[li, pk, pos] >> 9) < kt
            cnt = cnt + cute.arch.popc(cute.arch.vote_ballot_sync(pred))
        if lane == 0:
            sRng[wsr] = lo_ + cnt
    if warp >= NW // 2:
        cute.arch.barrier(barrier_id=1, number_of_threads=NTH // 2)
        elo_ = cute.make_rmem_tensor((NTC,), I32)
        epre_ = cute.make_rmem_tensor((NTC + 1,), I32)
        epre_[0] = Int32(0)
        for s in cutlass.range_constexpr(NTC):
            elo_[s] = Int32(0)
            ln = Int32(0)
            if s < nt:
                elo_[s] = sRng[2 * s]
                ln = sRng[2 * s + 1] - elo_[s]
            epre_[s + 1] = epre_[s] + ln
        etot_ = epre_[NTC]
        ce0 = etot_ if etot_ < CH else Int32(CH)
        _fetch_entries(
            sEP,
            sET,
            sEB,
            mpair,
            mt,
            mb,
            li,
            pk,
            0,
            ce0,
            elo_,
            epre_,
            tidx - NTH // 2,
            atom_i,
            atom_f,
            NTC,
            NTH // 2,
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    for u in cutlass.range_constexpr((RG * NPAD + NTH - 1) // NTH):
        pi = tidx + NTH * u
        if pi < RG * NPAD:
            sEN[pi] = Int32(0)
    cute.arch.barrier()
    elo = cute.make_rmem_tensor((NTC,), I32)
    epre = cute.make_rmem_tensor((NTC + 1,), I32)
    epre[0] = Int32(0)
    for s in cutlass.range_constexpr(NTC):
        elo[s] = Int32(0)
        ln = Int32(0)
        if s < nt:
            elo[s] = sRng[2 * s]
            ln = sRng[2 * s + 1] - elo[s]
        epre[s + 1] = epre[s] + ln
    etot = epre[NTC]

    for u in cutlass.range_constexpr(NPT):
        pi = tidx + NTH * u
        rr = pi // NPAD
        jj = pi % NPAD
        if jj < CT * nt and rr < RG:
            o0 = rr * NPAD + jj
            x = ((sS[o0] + sS[RG * NPAD + o0]) + sS[2 * RG * NPAD + o0]) + sS[3 * RG * NPAD + o0]
            c2 = _cap(x * scale) * LOG2E
            sS[o0] = c2
            sP[jj * RG + 4 * (rr % 4) + rr // 4] = cute.math.exp2(
                c2 + lbr[u] - mref2, fastmath=True
            )

    for cb in cutlass.range(0, etot, CH, unroll=1):
        ce = cb + CH
        ce = ce if ce < etot else etot
        if cb > 0:
            _fetch_entries(
                sEP,
                sET,
                sEB,
                mpair,
                mt,
                mb,
                li,
                pk,
                cb,
                ce,
                elo,
                epre,
                tidx,
                atom_i,
                atom_f,
                NTC,
                NTH,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        for v in cutlass.range(cb + tidx, ce, NTH, unroll=2):
            s = Int32(0)
            base = epre[0]
            hi_v = epre[1]
            for t_ in cutlass.range_constexpr(1, NTC):
                if v >= epre[t_]:
                    s = Int32(t_)
                    base = epre[t_]
                    hi_v = epre[t_ + 1]
            vl = v - cb
            pr = sEP[vl]
            pp = Int32(-1)
            if v > base and vl > 0:
                pp = sEP[vl - 1]
            pn = Int32(-1)
            if v + 1 < hi_v and v + 1 < ce:
                pn = sEP[vl + 1]
            idx = ((pr >> 5) - r0l) * NPAD + s * CT + (pr & 31)
            sET[vl] = cute.math.exp2(sET[vl] * sS[idx] + sEB[vl] - mref2, fastmath=True)
            if pr != pp:
                sST[idx] = vl
            if pr != pn:
                sEN[idx] = vl + 1
        cute.arch.barrier()
        for u in cutlass.range_constexpr(NPT):
            pi = tidx + NTH * u
            if pi < RG * NPAD:
                rr = pi // NPAD
                jj = pi % NPAD
                ee = sEN[pi]
                if ee > 0:
                    es = sST[pi]
                    bs = F32(0.0)
                    for e in cutlass.range(es, ee, unroll=1):
                        bs = bs + sET[e]
                    po = jj * RG + 4 * (rr % 4) + rr // 4
                    sP[po] = sP[po] + bs
                    sEN[pi] = Int32(0)
        if cb + CH >= etot:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
    if etot == 0:
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

    kq4 = warp % 4
    dq4 = warp // 4
    dl = lane % 8
    oacc = cute.make_rmem_tensor((16,), F32)
    oacc.fill(0.0)
    K4 = 8 * nt
    pa0 = spa + 4 * (kq4 * K4 * RG + 4 * rq)
    va0 = ska + 4 * (kq4 * K4 * DH + dq4 * 32 + 4 * dl)
    lsq = cute.make_rmem_tensor((4,), F32)
    lsq.fill(0.0)
    if dq4 == 0:
        for jj in cutlass.range(K4, unroll=4):
            pf = cute.make_rmem_tensor((4,), F32)
            vf = cute.make_rmem_tensor((4,), F32)
            _lds4(pa0 + 4 * RG * jj, pf)
            _lds4(va0 + 4 * DH * jj, vf)
            for x in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(4):
                    oacc[4 * i + x] = oacc[4 * i + x] + pf[i] * vf[x]
            for i in cutlass.range_constexpr(4):
                lsq[i] = lsq[i] + pf[i]
    else:
        for jj in cutlass.range(K4, unroll=4):
            pf = cute.make_rmem_tensor((4,), F32)
            vf = cute.make_rmem_tensor((4,), F32)
            _lds4(pa0 + 4 * RG * jj, pf)
            _lds4(va0 + 4 * DH * jj, vf)
            for x in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(4):
                    oacc[4 * i + x] = oacc[4 * i + x] + pf[i] * vf[x]
    if dq4 == 0:
        if dl == 0:
            for i in cutlass.range_constexpr(4):
                sLs[kq4 * RG + rq + 4 * i] = lsq[i]
    for i in cutlass.range_constexpr(4):
        _sts4(
            ssa + 4 * ((kq4 * RG + rq + 4 * i) * DH + dq4 * 32 + 4 * dl),
            cute.make_tensor(oacc.iterator + 4 * i, cute.make_layout(4)),
        )
    cute.arch.barrier()

    lt = ((sLs[warp] + sLs[RG + warp]) + sLs[2 * RG + warp]) + sLs[3 * RG + warp]
    anyv = lt > 0.0
    inv = (1.0 / lt) if anyv else F32(0.0)
    d0 = lane * 4
    of = cute.make_rmem_tensor((4,), F32)
    _lds4(ssa + 4 * (warp * DH + d0), of)
    for q4 in cutlass.range_constexpr(1, 4):
        t4 = cute.make_rmem_tensor((4,), F32)
        _lds4(ssa + 4 * ((q4 * RG + warp) * DH + d0), t4)
        for x in cutlass.range_constexpr(4):
            of[x] = of[x] + t4[x]
    for x in cutlass.range_constexpr(4):
        of[x] = of[x] * inv
    obase = mo.iterator.toint()
    oo = (
        Int64(li) * mo.stride[0]
        + Int64(pk) * mo.stride[1]
        + Int64(r0 + warp) * mo.stride[2]
        + Int64(h) * mo.stride[3]
        + Int64(d0)
    )
    cute.autovec_copy(
        of,
        cute.make_tensor(
            cute.make_ptr(F32, obase + 4 * oo, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((4,)),
        ),
    )
    if lane == 0:
        mlse[li, pk, h, r0 + warp] = (
            (m_ref + cute.math.log(_fmax(lt, F32(1e-30)))) if anyv else F32(0.0)
        )


@cute.jit
def _fetch_entries(
    sEP,
    sET,
    sEB,
    mpair,
    mt,
    mb,
    li,
    pk,
    cb,
    ce,
    elo,
    epre,
    tidx,
    atom_i,
    atom_f,
    NTC: cutlass.Constexpr,
    NTHR: cutlass.Constexpr,
):
    """cp.async the virtual entries [cb, ce) (pair, t, b) to the chunk buffers (4 bytes per copy)."""
    pbase = mpair.iterator.toint()
    tbase = mt.iterator.toint()
    bbase = mb.iterator.toint()
    eo0 = Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1]
    sepa = sEP.iterator.toint()
    seta = sET.iterator.toint()
    seba = sEB.iterator.toint()
    for v in cutlass.range(cb + tidx, ce, NTHR, unroll=4):
        lo_s = elo[0]
        base = Int32(0)
        for t_ in cutlass.range_constexpr(1, NTC):
            if v >= epre[t_]:
                lo_s = elo[t_]
                base = epre[t_]
        eoff = eo0 + Int64(lo_s + (v - base))
        vl = v - cb
        cute.copy(
            atom_i,
            cute.make_tensor(
                cute.make_ptr(I32, pbase + 4 * eoff, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1,)),
            ),
            cute.make_tensor(
                cute.make_ptr(I32, sepa + 4 * vl, cute.AddressSpace.smem, assumed_align=4),
                cute.make_layout((1,)),
            ),
        )
        cute.copy(
            atom_f,
            cute.make_tensor(
                cute.make_ptr(F32, tbase + 4 * eoff, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1,)),
            ),
            cute.make_tensor(
                cute.make_ptr(F32, seta + 4 * vl, cute.AddressSpace.smem, assumed_align=4),
                cute.make_layout((1,)),
            ),
        )
        cute.copy(
            atom_f,
            cute.make_tensor(
                cute.make_ptr(F32, bbase + 4 * eoff, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1,)),
            ),
            cute.make_tensor(
                cute.make_ptr(F32, seba + 4 * vl, cute.AddressSpace.smem, assumed_align=4),
                cute.make_layout((1,)),
            ),
        )


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    stream: cuda.CUstream,
    NTC: cutlass.Constexpr,
):
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    _tiny_kernel(
        mq, mk, mv, mrp, mcols, mlb, moff, mpair, mt, mb, mprm, mo, mlse, scale, NTC
    ).launch(grid=((N + RG - 1) // RG, HD, NL * P), block=(NTH, 1, 1), stream=stream)


_COMPILED = {}


def _ct(t, ld, align=16, static=False):
    view = from_dlpack(t.detach(), assumed_align=align)
    return view if static else view.mark_layout_dynamic(leading_dim=ld)


def eligible(ax) -> bool:
    return int(ax["N"]) <= CT * MAX_NTC


def setup(context):
    return {"state": {}, "input_buffers": {}}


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
    NL, P, HD, N, _ = (int(x) for x in q.shape)
    CAPE = int(pt_pair.shape[2])
    ntc = (N + CT - 1) // CT
    if ntc > MAX_NTC:
        raise NotImplementedError("tiny path: N > 160")
    static = HD == 12 and (N, CAPE) in (
        (128, 8561),
        (128, 24809),
        (128, 2369),
        (160, 24574),
        (144, 11274),
    )
    args = (
        _ct(q, 4, static=static),
        _ct(k, 4, static=static),
        _ct(v, 4, static=static),
        _ct(pt_rowptr, 2, 4, static),
        _ct(pt_cols, 2, 4, static),
        _ct(pt_lb, 4, static=static),
        _ct(pt_off, 2, 8, static),
        _ct(pt_pair, 2, 4, static),
        _ct(pt_t, 2, 4, static),
        _ct(pt_b, 2, 4, static),
        _ct(params, 2, 4, static),
        _ct(o, 4, static=static),
        _ct(lse, 3, 4, static),
    )
    scal = (F32(float(scale)),)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    raw = (q, k, v, pt_rowptr, pt_cols, pt_lb, pt_off, pt_pair, pt_t, pt_b, params, o, lse)
    layout_key = (
        tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in raw) if static else None
    )
    key = (ntc, layout_key)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, *scal, stream, ntc)
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
