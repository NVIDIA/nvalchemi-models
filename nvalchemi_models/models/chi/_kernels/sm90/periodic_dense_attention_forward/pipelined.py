# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum

F32 = Float32
I32 = Int32
BF16 = BFloat16

DH = 128
BM = 128
CT = 32
BN = 64
NWG = 2
NT = 128 * NWG
NTH = NT + 128
CONSUMER_REGS = 232
PRODUCER_REGS = 40
PREP_T = 256
HFAST = False
LBPF = True
PINGPONG = False
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
EMPTY = -1.0e30
PAIRS = ((0, 2), (2, 0), (1, 1), (0, 1), (1, 0), (0, 0))
GRP_W = 16
SCR = 32
HEAD_BIT = 1 << 13
TAIL_BIT = 1 << 14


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
def _split3_flat(xr, o0, o1, o2, n: cutlass.Constexpr):
    """xr: rmem (n,) fp32, consumed -> o0 / o1 / o2: rmem (n,) bf16 pieces hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid) (round to nearest; the fp32 value of a bf16 piece is its bits in the high half)."""
    outs = (o0, o1, o2)
    for pc in cutlass.range_constexpr(3):
        for i in cutlass.range_constexpr(n // 2):
            v = cute.make_tensor(xr.iterator + 2 * i, cute.make_layout(2)).load()
            cute.make_tensor(outs[pc].iterator + 2 * i, cute.make_layout(2)).store(v.to(BF16))
        if const_expr(pc < 2):
            pu = cute.recast_tensor(outs[pc], Uint32)
            rb = cute.make_rmem_tensor((n,), F32)
            ru = cute.recast_tensor(rb, Uint32)
            for i in cutlass.range_constexpr(n // 2):
                u = pu[i]
                ru[2 * i] = u << 16
                ru[2 * i + 1] = u & Uint32(0xFFFF0000)
            for i in cutlass.range_constexpr(n):
                xr[i] = xr[i] - rb[i]


@cute.jit
def _ldg8(addr, frag):
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((8,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _sts_pieces(sX, row, c8, x):
    """Split 8 fp32 (TensorSSA) and store the three bf16 pieces at sX[row, 8 c8 .. 8 c8 + 8, piece]."""
    xr = cute.make_rmem_tensor((8,), F32)
    xr.store(x)
    o0 = cute.make_rmem_tensor((8,), BF16)
    o1 = cute.make_rmem_tensor((8,), BF16)
    o2 = cute.make_rmem_tensor((8,), BF16)
    _split3_flat(xr, o0, o1, o2, 8)
    pcs = (o0, o1, o2)
    for pc in cutlass.range_constexpr(3):
        cute.autovec_copy(pcs[pc], cute.local_tile(sX[(row, None, pc)], (8,), (c8,)))


def _smem_layout(rows, cols, stages):
    atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BF16, cols), BF16
    )
    return cute.tile_to_shape(atom, (rows, cols, stages), (0, 1, 2))


@cute.jit
def _transpose_view(a: cute.Tensor):
    shape = (a.shape[1], a.shape[0], *a.shape[2:])
    order = (1, 0, *range(2, cute.rank(a)))
    return cute.composition(a, cute.make_ordered_layout(shape, order=order))


def _acc_to_frgA(acc_layout):
    ln = cute.logical_divide(acc_layout, ((None, None, 2), None, None))
    return cute.make_layout(
        (
            (ln.shape[0][0], ln.shape[0][1], ln.shape[0][2][0]),
            ln.shape[1],
            (ln.shape[0][2][1], ln.shape[2]),
        ),
        stride=(
            (ln.stride[0][0], ln.stride[0][1], ln.stride[0][2][0]),
            ln.stride[1],
            (ln.stride[0][2][1], ln.stride[2]),
        ),
    )


@cute.jit
def _lb_issue(rlb, lbrow0, lbrow1, lbts, g0x, has1, tScS, NS: cutlass.Constexpr):
    """Prefetch this thread's lb fragment for two consecutive kept tiles."""
    tb = Int64(g0x) * lbts
    lbr = cute.make_rmem_tensor((4,), Int64)
    lbr[0] = lbrow0 + tb
    lbr[1] = lbrow1 + tb
    lbr[2] = lbr[0] + lbts
    lbr[3] = lbr[1] + lbts
    for e2 in cutlass.range_constexpr(NS // 2):
        e = 2 * e2
        col = tScS[e][1]
        s_ = e2 // (NS // 4)
        dl = cute.make_tensor(rlb.iterator + e, cute.make_layout(2))
        lsrc = cute.make_tensor(
            cute.make_ptr(
                F32,
                lbr[2 * s_ + (e2 % 2)] + 4 * (col - CT * s_),
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            cute.make_layout((2,)),
        )
        if const_expr(s_ == 0):
            cute.autovec_copy(lsrc, dl)
        else:
            if has1:
                cute.autovec_copy(lsrc, dl)
            else:
                rlb[e] = F32(EMPTY)
                rlb[e + 1] = F32(EMPTY)


def _pv_issue(tiled_mma_pv, acc_O, rPs, tOrVt):
    """O += P V: the six piece products accumulate straight into the fp32 wgmma accumulator (N = DH); committed."""
    warpgroup.fence()
    atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
    atom_pv.set(warpgroup.Field.ACCUMULATE, True)
    for kk in range(BN // 16):
        tVk = (tOrVt[None, None, kk, 0], tOrVt[None, None, kk, 1], tOrVt[None, None, kk, 2])
        for pa, pb in PAIRS:
            cute.gemm(atom_pv, acc_O, rPs[pa][None, None, kk], tVk[pb], acc_O)
    warpgroup.commit_group()


@cute.jit
def _win_load(recbase, el0, el1, n0, ntot, v):
    """Band entry record (info, t, b2 - mref2) of virtual index v of a block (tile 0's range, then tile 1's); lanes past the range read record 0 (their values are masked by the caller)."""
    ei = (el0 + v) if v < n0 else (el1 + v - n0)
    ei = ei if v < ntot else Int32(0)
    rf = cute.make_rmem_tensor((4,), F32)
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(F32, recbase + 16 * Int64(ei), cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((4,)),
        ),
        rf,
    )
    ri = cute.recast_tensor(rf, Int32)
    return ri[0], rf[1], rf[2]


@cute.jit
def _scores_core(acc_S, rlb, sC, tScS, scale, mref2, ntot, NS: cutlass.Constexpr):
    """acc_S (raw q.k of the block) -> core part 2^(c2 + lb - mref2) in place; c2 parked in shared memory for the band walk when this warp's rows have band entries in the block."""
    acc_Su = cute.recast_tensor(acc_S, Uint32)
    big = False
    for e in cutlass.range_constexpr(NS):
        xv = acc_S[e] * scale
        acc_S[e] = xv
        big = big | (xv > CAP_KNEE) | (xv < -CAP_KNEE)
    if cute.arch.vote_any_sync(big):
        for e in cutlass.range_constexpr(NS):
            acc_S[e] = _cap(acc_S[e])
    for e in cutlass.range_constexpr(NS):
        acc_S[e] = acc_S[e] * LOG2E - mref2
    if ntot > 0:
        for e2 in cutlass.range_constexpr(NS // 2):
            e = 2 * e2
            r = tScS[e][0]
            col = tScS[e][1]
            cute.autovec_copy(
                cute.make_tensor(acc_Su.iterator + e, cute.make_layout(2)),
                cute.local_tile(sC[r, None], (2,), ((col ^ ((r & 7) << 3)) // 2,)),
            )
    for e in cutlass.range_constexpr(NS):
        acc_S[e] = cute.math.exp2(acc_S[e] + rlb[e], fastmath=True)


@cute.jit
def _scores_band(
    acc_S,
    rlb,
    sC,
    tScS,
    lane,
    ntot,
    n0,
    el0,
    el1,
    pn0,
    tn0,
    bn0,
    pn1,
    tn1,
    bn1,
    pn2,
    tn2,
    bn2,
    pn3,
    tn3,
    bn3,
    recbase,
    NS: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
):
    """Band part: p += sum_band 2^(t c2 + b2 - mref2) through the shared c2 tile (warp-uniform ntot)."""
    rlbu = cute.recast_tensor(rlb, Uint32)
    t1 = cute.make_rmem_tensor((1,), F32)
    t1u = cute.recast_tensor(t1, Uint32)
    if ntot > 0:
        cute.arch.sync_warp()
        sCf = cute.make_tensor(sC.iterator, cute.make_layout(BM * BN + SCR))
        pend = Int32(0)
        cval = F32(0.0)
        le = (Int32(2) << lane) - 1
        for w in cutlass.range(0, ntot, 32 * NWIN, unroll=1):
            ins = (pn0, pn1, pn2, pn3)
            tts = (tn0, tn1, tn2, tn3)
            bbs = (bn0, bn1, bn2, bn3)
            vn = w + 32 * NWIN + lane
            pn0, tn0, bn0 = _win_load(recbase, el0, el1, n0, ntot, vn)
            pn1, tn1, bn1 = _win_load(recbase, el0, el1, n0, ntot, vn + 32)
            if const_expr(NWIN == 4):
                pn2, tn2, bn2 = _win_load(recbase, el0, el1, n0, ntot, vn + 64)
                pn3, tn3, bn3 = _win_load(recbase, el0, el1, n0, ntot, vn + 96)
            tvs = []
            hds = []
            hms = []
            wds = []
            tls = []
            tlm = []
            lng = False
            for u in cutlass.range_constexpr(NWIN):
                v = w + 32 * u + lane
                live = v < ntot
                info = ins[u]
                wd = (info & Int32(BM * BN - 1)) ^ (Int32(0) if v < n0 else Int32(CT))
                wd = wd if live else Int32(BM * BN)
                t1u[0] = sCf[wd]
                tv = cute.math.exp2(tts[u] * t1[0] + bbs[u], fastmath=True)
                tv = tv if live else F32(0.0)
                hm = cute.arch.vote_ballot_sync(
                    (lane == 0) | (v >= ntot) | ((info & Int32(HEAD_BIT)) != 0)
                )
                hd = 31 - Int32(cute.arch.clz(hm & le))
                lng = lng | (lane - hd >= 4)
                tvs.append(tv)
                hds.append(hd)
                hms.append(hm)
                wds.append(wd)
                tl = live & ((info & Int32(TAIL_BIT)) != 0)
                tls.append(tl)
                tlm.append(cute.arch.vote_ballot_sync(tl))
            for d in cutlass.range_constexpr(2):
                dd = 1 << d
                for u in cutlass.range_constexpr(NWIN):
                    tu = cute.arch.shuffle_sync_up(tvs[u], dd)
                    tvs[u] = tvs[u] + (tu if lane >= hds[u] + dd else F32(0.0))
            if cute.arch.vote_any_sync(lng):
                for d in cutlass.range_constexpr(2, 5):
                    dd = 1 << d
                    for u in cutlass.range_constexpr(NWIN):
                        tu = cute.arch.shuffle_sync_up(tvs[u], dd)
                        tvs[u] = tvs[u] + (tu if lane >= hds[u] + dd else F32(0.0))
            cute.arch.sync_warp()
            t31 = []
            for u in cutlass.range_constexpr(NWIN):
                t31.append(cute.arch.shuffle_sync(tvs[u], 31))  # noqa: PERF401
            for u in cutlass.range_constexpr(NWIN):
                cin = cval if pend != 0 else F32(0.0)
                tv = tvs[u] + (cin if hds[u] == 0 else F32(0.0))
                if tls[u]:
                    t1[0] = tv
                    sCf[wds[u]] = t1u[0]
                cval = t31[u] + (cin if (hms[u] >> 1) == 0 else F32(0.0))
                pend = Int32(1) if (tlm[u] & Uint32(0x80000000)) == Uint32(0) else Int32(0)
        cute.arch.sync_warp()
        for e2 in cutlass.range_constexpr(NS // 2):
            e = 2 * e2
            r = tScS[e][0]
            col = tScS[e][1]
            cute.autovec_copy(
                cute.local_tile(sC[r, None], (2,), ((col ^ ((r & 7) << 3)) // 2,)),
                cute.make_tensor(rlbu.iterator + e, cute.make_layout(2)),
            )
        for e in cutlass.range_constexpr(NS):
            acc_S[e] = acc_S[e] + (rlb[e] if rlb[e] > F32(0.0) else F32(0.0))


@cute.jit
def _scores(
    acc_S,
    rlb,
    sC,
    tScS,
    lane,
    scale,
    mref2,
    ntot,
    n0,
    el0,
    el1,
    pn0,
    tn0,
    bn0,
    pn1,
    tn1,
    bn1,
    pn2,
    tn2,
    bn2,
    pn3,
    tn3,
    bn3,
    recbase,
    NS: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
):
    """acc_S (raw q.k of the block) -> p = 2^(c2 + lb - mref2) + sum_band 2^(t c2 + b2 - mref2), in place (core and band parts back to back; the pipelined kernels place the V release between them)."""
    _scores_core(acc_S, rlb, sC, tScS, scale, mref2, ntot, NS)
    _scores_band(
        acc_S,
        rlb,
        sC,
        tScS,
        lane,
        ntot,
        n0,
        el0,
        el1,
        pn0,
        tn0,
        bn0,
        pn1,
        tn1,
        bn1,
        pn2,
        tn2,
        bn2,
        pn3,
        tn3,
        bn3,
        recbase,
        NS,
        NWIN,
    )


@cute.kernel
def _prep_kernel(
    mk: cute.Tensor,
    mv: cute.Tensor,
    mkp: cute.Tensor,
    mvp: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mprm: cute.Tensor,
    mgrp: cute.Tensor,
    mrec: cute.Tensor,
    NSB: I32,
    QB: I32,
    NPAD: I32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NL = mk.shape[0]
    P = mk.shape[1]
    HD = mk.shape[2]
    N = mk.shape[3]
    if bx < NSB:
        gid = bx * PREP_T + tidx
        chunk = gid % 16
        row = gid // 16
        nrows = NL * P * HD * NPAD
        if row < 2 * nrows:
            sel = Int32(0)
            if row >= nrows:
                sel = Int32(1)
                row = row - nrows
            n = row % NPAD
            zhi = row // NPAD
            ns = n if n < N else N - 1
            h = zhi % HD
            z = zhi // HD
            zh = Int64(zhi)
            li = z // P
            pk = z % P
            fr = cute.make_rmem_tensor((8,), F32)
            if sel == 0:
                off = (
                    Int64(li) * mk.stride[0]
                    + Int64(pk) * mk.stride[1]
                    + Int64(h) * mk.stride[2]
                    + Int64(ns) * mk.stride[3]
                    + Int64(8 * chunk)
                )
                _ldg8(mk.iterator.toint() + 4 * off, fr)
            else:
                off = (
                    Int64(li) * mv.stride[0]
                    + Int64(pk) * mv.stride[1]
                    + Int64(h) * mv.stride[2]
                    + Int64(ns) * mv.stride[3]
                    + Int64(8 * chunk)
                )
                _ldg8(mv.iterator.toint() + 4 * off, fr)
            o0 = cute.make_rmem_tensor((8,), BF16)
            o1 = cute.make_rmem_tensor((8,), BF16)
            o2 = cute.make_rmem_tensor((8,), BF16)
            _split3_flat(fr, o0, o1, o2, 8)
            pcs = (o0, o1, o2)
            dbase = mkp.iterator.toint()
            if sel != 0:
                dbase = mvp.iterator.toint()
            for pc in cutlass.range_constexpr(3):
                doff = ((zh * 3 + pc) * Int64(NPAD) + Int64(n)) * DH + Int64(8 * chunk)
                dst = cute.make_tensor(
                    cute.make_ptr(BF16, dbase + 2 * doff, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((8,), stride=(1,)),
                )
                cute.autovec_copy(pcs[pc], dst)
    else:
        CAPT = mgrp.shape[1]
        gb = bx - NSB
        qb = gb % QB
        zg = gb // QB
        g = zg % CAPT
        z = zg // CAPT
        if z < NL * P:
            li = z // P
            pk = z % P
            lo = Int32(moff[li, pk, g])
            hi = Int32(moff[li, pk, g + 1])
            ecap = Int32(mpair.shape[2])
            lo = lo if lo < ecap else ecap
            hi = hi if hi < ecap else ecap
            hi = hi if hi > lo else lo
            ch = (hi - lo + QB - 1) // QB
            a0 = lo + qb * ch
            a1 = a0 + ch
            a1 = a1 if a1 < hi else hi
            m1 = mprm[li, 1, 3]
            mref2 = (F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))) * LOG2E
            for e in cutlass.range(a0 + tidx, a1, PREP_T, unroll=1):
                pr = mpair[li, pk, e]
                gr = pr >> 9
                gr = gr if gr < 8 else Int32(8)
                pp = Int32(-1)
                if e > lo:
                    pp = mpair[li, pk, e - 1]
                pq = Int32(-1)
                if e + 1 < hi:
                    pq = mpair[li, pk, e + 1]
                gp = pp >> 9
                gp = gp if gp < 8 else Int32(8)
                if e == lo:
                    gp = Int32(-1)
                if gr != gp:
                    for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                        mgrp[z, g, k] = e
                rr = pr >> 5
                info = rr * BN + ((pr & 31) ^ ((rr & 7) << 3))
                if pp != pr:
                    info = info | Int32(HEAD_BIT)
                if pq != pr:
                    info = info | Int32(TAIL_BIT)
                rec = cute.make_rmem_tensor((4,), F32)
                reci = cute.recast_tensor(rec, Int32)
                reci[0] = info
                tt = mt[li, pk, e]
                rec[1] = tt
                rec[2] = (mb[li, pk, e] - mref2) + tt * mref2
                reci[3] = Int32(0)
                roff = Int64(li) * mrec.stride[0] + Int64(pk) * mrec.stride[1] + 4 * Int64(e)
                cute.autovec_copy(
                    rec,
                    cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            mrec.iterator.toint() + 4 * roff,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((4,)),
                    ),
                )
            if qb == QB - 1:
                if tidx == 0:
                    gl = Int32(-1)
                    if hi > lo:
                        gl = mpair[li, pk, hi - 1] >> 9
                        gl = gl if gl < 8 else Int32(8)
                    for k in cutlass.range(gl + 1, 9, unroll=1):
                        mgrp[z, g, k] = hi


@cute.kernel
def _attn_kernel(
    mq: cute.Tensor,
    mkp: cute.Tensor,
    mvp: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    mrec: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mgrp: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    scale: F32,
    zero: I32,
    tiled_mma_qk: cute.TiledMma,
    tiled_mma_pv: cute.TiledMma,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    tma_k: cute.CopyAtom,
    tma_tk: cute.Tensor,
    tma_v: cute.CopyAtom,
    tma_tv: cute.Tensor,
    box_layout: cute.ComposedLayout,
    NPAD: I32,
    NSPL: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bxs, h, z = cute.arch.block_idx()
    if const_expr(HFAST):
        h, bxs, z = cute.arch.block_idx()
    bx = bxs // NSPL
    sp = bxs % NSPL
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    li = z // P
    pk = z % P
    rbase = bx * BM
    wg = cute.arch.make_warp_uniform(tidx // 128)

    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(BF16, sQ_layout.outer, 1024, sQ_layout.inner)
    sK = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sV = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sCx = smem.allocate_tensor(Uint32, cute.make_layout(BM * BN + SCR), 16)
    sC = cute.make_tensor(sCx.iterator, cute.make_layout((BM, BN), stride=(BN, 1)))
    mbar = smem.allocate_array(Int64, 4)
    _transpose_view(sV)

    rp_lo = mrp[li, pk, bx]
    rp_hi = mrp[li, pk, bx + 1]
    nbt = (rp_hi - rp_lo + 1) // 2
    t_lo = (sp * nbt) // NSPL
    t_hi = ((sp + 1) * nbt) // NSPL
    short_envelope = t_hi - t_lo

    if tidx == 0:
        cute.arch.mbarrier_init(mbar + 0, 1)
        cute.arch.mbarrier_init(mbar + 1, NT)
        cute.arch.mbarrier_init(mbar + 2, 1)
        cute.arch.mbarrier_init(mbar + 3, NT)
    if tidx < SCR:
        sCx[BM * BN + tidx] = Uint32(0)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    if tidx < NT and short_envelope > 0:
        c8 = tidx % 16
        rq = tidx // 16
        qbase = mq.iterator.toint()
        qoff0 = Int64(li) * mq.stride[0] + Int64(pk) * mq.stride[1] + Int64(h) * mq.stride[2]
        sq3 = Int64(mq.stride[3])
        NQI = BM * DH // (8 * NT)
        fqa = cute.make_rmem_tensor((NQI * 8,), F32)
        for it in cutlass.range_constexpr(NQI):
            qi = rbase + rq + 16 * it
            qi = qi if qi < N else N - 1
            _ldg8(
                qbase + 4 * (qoff0 + Int64(qi) * sq3 + 8 * c8),
                cute.make_tensor(fqa.iterator + 8 * it, cute.make_layout(8)),
            )
        for it in cutlass.range_constexpr(NQI):
            _sts_pieces(
                sQ,
                rq + 16 * it,
                c8,
                cute.make_tensor(fqa.iterator + 8 * it, cute.make_layout(8)).load(),
            )
        cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.griddepcontrol_wait()

    Int64(z) * Int64(HD) + Int64(h)
    if wg == NWG:
        cute.arch.warpgroup_reg_dealloc(PRODUCER_REGS)
        NC = NPAD // CT
        gK = cute.group_modes(cute.local_tile(tma_tk, (CT, 64), (None, None)), 0, 2)
        gV = cute.group_modes(cute.local_tile(tma_tv, (CT, 64), (None, None)), 0, 2)
        skb = sK.iterator.toint()
        svb = sV.iterator.toint()
        tKs = []
        tVs = []
        tVks = []
        tKg = None
        tVg = None
        for bi in cutlass.range_constexpr(12):
            off = 4096 * bi
            sbk = cute.make_tensor(
                cute.make_ptr(BF16, skb + off, cute.AddressSpace.smem, assumed_align=1024),
                box_layout,
            )
            sbv = cute.make_tensor(
                cute.make_ptr(BF16, svb + off, cute.AddressSpace.smem, assumed_align=1024),
                box_layout,
            )
            a_s, a_g = cpasync.tma_partition(
                tma_k, 0, cute.make_layout(1), cute.group_modes(sbk, 0, 2), gK
            )
            b_s, b_g = cpasync.tma_partition(
                tma_v, 0, cute.make_layout(1), cute.group_modes(sbv, 0, 2), gV
            )
            c_s, c_g = cpasync.tma_partition(
                tma_v, 0, cute.make_layout(1), cute.group_modes(sbk, 0, 2), gV
            )
            tKs.append(a_s)
            tVs.append(b_s)
            tVks.append(c_s)
            tKg = a_g
            tVg = b_g
        rbase0 = (z * HD + h) * 3 * NC
        ptid = tidx - NT
        if ptid == 0 and short_envelope > 0:
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_v)
            for j in cutlass.range(short_envelope + 1, unroll=1):
                if j < short_envelope:
                    g0 = rp_lo + 2 * (t_lo + j)
                    c0 = mcols[li, pk, g0]
                    c1 = c0
                    if g0 + 1 < rp_hi:
                        c1 = mcols[li, pk, g0 + 1]
                    if j > 0:
                        cute.arch.mbarrier_wait(mbar + 1, (j - 1) % 2)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + 0, 2 * 3 * 2 * CT * 64 * 2)
                    for u in cutlass.range_constexpr(2):
                        cu = c0 if u == 0 else c1
                        for pc in cutlass.range_constexpr(3):
                            for hf in cutlass.range_constexpr(2):
                                cute.copy(
                                    tma_k,
                                    tKg[(None, rbase0 + pc * NC + cu, hf)],
                                    tKs[4 * pc + 2 * hf + u],
                                    tma_bar_ptr=mbar + 0,
                                )
                if j > 0:
                    gv = rp_lo + 2 * (t_lo + j - 1)
                    v0 = mcols[li, pk, gv]
                    v1 = v0
                    if gv + 1 < rp_hi:
                        v1 = mcols[li, pk, gv + 1]
                    if j < short_envelope:
                        if j > 1:
                            cute.arch.mbarrier_wait(mbar + 3, j % 2)
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar + 2, 2 * 3 * 2 * CT * 64 * 2)
                        for u in cutlass.range_constexpr(2):
                            cu = v0 if u == 0 else v1
                            for pc in cutlass.range_constexpr(3):
                                for hf in cutlass.range_constexpr(2):
                                    cute.copy(
                                        tma_v,
                                        tVg[(None, rbase0 + pc * NC + cu, hf)],
                                        tVs[4 * pc + 2 * hf + u],
                                        tma_bar_ptr=mbar + 2,
                                    )
                    else:
                        cute.arch.mbarrier_wait(mbar + 1, (short_envelope - 1) % 2)
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar + 2, 2 * 3 * 2 * CT * 64 * 2)
                        for u in cutlass.range_constexpr(2):
                            cu = v0 if u == 0 else v1
                            for pc in cutlass.range_constexpr(3):
                                for hf in cutlass.range_constexpr(2):
                                    cute.copy(
                                        tma_v,
                                        tVg[(None, rbase0 + pc * NC + cu, hf)],
                                        tVks[4 * pc + 2 * hf + u],
                                        tma_bar_ptr=mbar + 2,
                                    )
    else:
        cute.arch.warpgroup_reg_alloc(CONSUMER_REGS)
        cute.arch.barrier(barrier_id=1, number_of_threads=NT)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        thr_mma_pv = tiled_mma_pv.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(wg * 128)
        wg_mma_pv = tiled_mma_pv.get_slice(wg * 128)
        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor((BM, BN)))
        tOcO = thr_mma_pv.partition_C(cute.make_identity_tensor((BM, DH)))
        acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((BM, BN)), F32)
        acc_O = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH)), F32)
        frgA_layout = _acc_to_frgA(acc_S.layout)
        rP0 = cute.make_rmem_tensor(frgA_layout, BF16)
        rP1 = cute.make_rmem_tensor(frgA_layout, BF16)
        rP2 = cute.make_rmem_tensor(frgA_layout, BF16)
        rPs = (rP0, rP1, rP2)
        NS = cute.size(acc_S)
        NO = cute.size(acc_O)

        m1 = mprm[li, 1, 3]
        m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
        mref2 = m_ref * LOG2E
        lane = tidx % 32
        kgrp = tidx // 32

        recbase = mrec.iterator.toint() + 4 * (
            Int64(li) * mrec.stride[0] + Int64(pk) * mrec.stride[1]
        )
        rlb = cute.make_rmem_tensor((NS,), F32)
        lbbase = mlb.iterator.toint()
        lboff0 = Int64(li) * mlb.stride[0] + Int64(pk) * mlb.stride[1]
        lbts = 4 * Int64(mlb.stride[2])
        lbrow0 = lbbase + 4 * (lboff0 + Int64(tScS[0][0]) * mlb.stride[3])
        lbrow1 = lbbase + 4 * (lboff0 + Int64(tScS[2][0]) * mlb.stride[3])

        acc_O.fill(0.0)
        lsum = cute.make_rmem_tensor((2,), F32)
        lsum.fill(0.0)
        el0 = Int32(0)
        eh0 = Int32(0)
        el1 = Int32(0)
        eh1 = Int32(0)
        if short_envelope > 0:
            gq = rp_lo + 2 * t_lo
            el0 = mgrp[z, gq, kgrp]
            eh0 = mgrp[z, gq, kgrp + 1]
            if gq + 1 < rp_hi:
                el1 = mgrp[z, gq + 1, kgrp]
                eh1 = mgrp[z, gq + 1, kgrp + 1]
            if const_expr(LBPF or NWIN == 4):
                _lb_issue(rlb, lbrow0, lbrow1, lbts, gq, gq + 1 < rp_hi, tScS, NS)
        tSrQ = tiled_mma_qk.make_fragment_A(wg_mma_qk.partition_A(sQ))
        tSrK = tiled_mma_qk.make_fragment_B(wg_mma_qk.partition_B(sK))
        tOrVt_v = tiled_mma_pv.make_fragment_B(wg_mma_pv.partition_B(_transpose_view(sV)))
        for b in cutlass.range(short_envelope, unroll=1):
            ph = b % 2
            g0 = rp_lo + 2 * (t_lo + b)
            n0 = eh0 - el0
            ntot = n0 + (eh1 - el1)
            pn0, tn0, bn0 = _win_load(recbase, el0, el1, n0, ntot, lane)
            pn1, tn1, bn1 = _win_load(recbase, el0, el1, n0, ntot, lane + 32)
            pn2 = Int32(0)
            tn2 = F32(0.0)
            bn2 = F32(0.0)
            pn3 = Int32(0)
            tn3 = F32(0.0)
            bn3 = F32(0.0)
            if const_expr(NWIN == 4):
                pn2, tn2, bn2 = _win_load(recbase, el0, el1, n0, ntot, lane + 64)
                pn3, tn3, bn3 = _win_load(recbase, el0, el1, n0, ntot, lane + 96)
            nl0 = Int32(0)
            nh0 = Int32(0)
            nl1 = Int32(0)
            nh1 = Int32(0)
            if b + 1 < short_envelope:
                gq = g0 + 2
                nl0 = mgrp[z, gq, kgrp]
                nh0 = mgrp[z, gq, kgrp + 1]
                if gq + 1 < rp_hi:
                    nl1 = mgrp[z, gq + 1, kgrp]
                    nh1 = mgrp[z, gq + 1, kgrp + 1]
            if const_expr(not (LBPF or NWIN == 4)):
                _lb_issue(rlb, lbrow0, lbrow1, lbts, g0, g0 + 1 < rp_hi, tScS, NS)
            cute.arch.mbarrier_wait(mbar + 0, ph)
            warpgroup.fence()
            atom_qk = cute.make_mma_atom(tiled_mma_qk.op)
            atom_qk.set(warpgroup.Field.ACCUMULATE, False)
            for kk in cutlass.range_constexpr(DH // 16):
                tQk = (tSrQ[None, None, kk, 0], tSrQ[None, None, kk, 1], tSrQ[None, None, kk, 2])
                tKk = (tSrK[None, None, kk, 0], tSrK[None, None, kk, 1], tSrK[None, None, kk, 2])
                for ip in cutlass.range_constexpr(6):
                    pa, pb = PAIRS[ip]
                    cute.gemm(atom_qk, acc_S, tQk[pa], tKk[pb], acc_S)
                    atom_qk.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            if b > 0:
                cute.arch.mbarrier_wait(mbar + 2, 1 - ph)
                _pv_issue(tiled_mma_pv, acc_O, rPs, tOrVt_v)
                warpgroup.wait_group(1)
            else:
                warpgroup.wait_group(0)
            cute.arch.mbarrier_arrive(mbar + 1)
            _scores_core(acc_S, rlb, sC, tScS, scale, mref2, ntot, NS)
            if b > 0:
                warpgroup.wait_group(0)
                cute.arch.mbarrier_arrive(mbar + 3)
            _scores_band(
                acc_S,
                rlb,
                sC,
                tScS,
                lane,
                ntot,
                n0,
                el0,
                el1,
                pn0,
                tn0,
                bn0,
                pn1,
                tn1,
                bn1,
                pn2,
                tn2,
                bn2,
                pn3,
                tn3,
                bn3,
                recbase,
                NS,
                NWIN,
            )
            if const_expr(LBPF or NWIN == 4):
                if b + 1 < short_envelope:
                    _lb_issue(rlb, lbrow0, lbrow1, lbts, g0 + 2, g0 + 3 < rp_hi, tScS, NS)
            el0 = nl0
            eh0 = nh0
            el1 = nl1
            eh1 = nh1
            for e in cutlass.range_constexpr(NS):
                lsum[(e // 2) % 2] = lsum[(e // 2) % 2] + acc_S[e]
            cute.arch.sync_warp()
            _split3_flat(
                cute.make_tensor(acc_S.iterator, cute.make_layout(NS)),
                cute.make_tensor(rP0.iterator, cute.make_layout(NS)),
                cute.make_tensor(rP1.iterator, cute.make_layout(NS)),
                cute.make_tensor(rP2.iterator, cute.make_layout(NS)),
                NS,
            )
        if short_envelope > 0:
            tOrVt = tiled_mma_pv.make_fragment_B(wg_mma_pv.partition_B(_transpose_view(sK)))
            cute.arch.mbarrier_wait(mbar + 2, (short_envelope - 1) % 2)
            _pv_issue(tiled_mma_pv, acc_O, rPs, tOrVt)
            warpgroup.wait_group(0)
        cute.arch.griddepcontrol_launch_dependents()
        if const_expr(NSPL > 1):
            for rs in cutlass.range_constexpr(2):
                lt = lsum[rs]
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
                r = rbase + tScS[2 * rs][0]
                if tidx % 4 == 0:
                    if r < N:
                        mpl[z, h, sp, r] = lt
            pobase = mpo.iterator.toint()
            pzh = Int64(z) * mpo.stride[0] + Int64(h) * mpo.stride[1] + Int64(sp) * mpo.stride[2]
            for rs in cutlass.range_constexpr(2):
                r = rbase + tOcO[2 * rs][0]
                if r < N:
                    prow = pobase + 4 * (pzh + Int64(r) * mpo.stride[3])
                    for e4 in cutlass.range_constexpr(NO // 4):
                        e = 4 * e4 + 2 * rs
                        cute.autovec_copy(
                            cute.make_tensor(acc_O.iterator + e, cute.make_layout(2)),
                            cute.make_tensor(
                                cute.make_ptr(
                                    F32,
                                    prow + 4 * Int64(tOcO[e][1]),
                                    cute.AddressSpace.gmem,
                                    assumed_align=8,
                                ),
                                cute.make_layout((2,)),
                            ),
                        )
        else:
            scl = cute.make_rmem_tensor((2,), F32)
            for rs in cutlass.range_constexpr(2):
                lt = lsum[rs]
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
                r = rbase + tScS[2 * rs][0]
                anyv = lt > 0.0
                scl[rs] = (1.0 / lt) if anyv else F32(0.0)
                if tidx % 4 == 0:
                    if r < N:
                        mlse[li, pk, h, r] = (
                            (m_ref + cute.math.log(_fmax(lt, F32(1e-30)))) if anyv else F32(0.0)
                        )
            obase = mo.iterator.toint()
            olh = Int64(li) * mo.stride[0] + Int64(pk) * mo.stride[1] + Int64(h) * mo.stride[3]
            for rs in cutlass.range_constexpr(2):
                r = rbase + tOcO[2 * rs][0]
                if r < N:
                    orow = obase + 4 * (olh + Int64(r) * mo.stride[2])
                    for e4 in cutlass.range_constexpr(NO // 4):
                        e = 4 * e4 + 2 * rs
                        o2 = cute.make_rmem_tensor((2,), F32)
                        o2[0] = acc_O[e] * scl[rs]
                        o2[1] = acc_O[e + 1] * scl[rs]
                        cute.autovec_copy(
                            o2,
                            cute.make_tensor(
                                cute.make_ptr(
                                    F32,
                                    orow + 4 * Int64(tOcO[e][1]),
                                    cute.AddressSpace.gmem,
                                    assumed_align=8,
                                ),
                                cute.make_layout((2,)),
                            ),
                        )


@cute.kernel
def _combine_kernel(
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    NSPL: cutlass.Constexpr,
):
    """(row, head): O = sum_s O_s, l = sum_s l_s in split order; o = O / l, lse = m_ref + log l (0 when l = 0)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, z = cute.arch.block_idx()
    P = mo.shape[1]
    N = mo.shape[2]
    li = z // P
    pk = z % P
    r = bx * 8 + tidx // 32
    d4 = tidx % 32
    cute.arch.griddepcontrol_wait()
    m1 = mprm[li, 1, 3]
    m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
    if r < N:
        lt = F32(0.0)
        acc = cute.make_rmem_tensor((4,), F32)
        acc.fill(0.0)
        pobase = mpo.iterator.toint()
        fr = cute.make_rmem_tensor((NSPL * 4,), F32)
        ls = cute.make_rmem_tensor((NSPL,), F32)
        for s in cutlass.range_constexpr(NSPL):
            ls[s] = mpl[z, h, s, r]
            off = (
                Int64(z) * mpo.stride[0]
                + Int64(h) * mpo.stride[1]
                + Int64(s) * mpo.stride[2]
                + Int64(r) * mpo.stride[3]
                + Int64(4 * d4)
            )
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(F32, pobase + 4 * off, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((4,)),
                ),
                cute.make_tensor(fr.iterator + 4 * s, cute.make_layout(4)),
            )
        for s in cutlass.range_constexpr(NSPL):
            lt = lt + ls[s]
            for c in cutlass.range_constexpr(4):
                acc[c] = acc[c] + fr[4 * s + c]
        anyv = lt > 0.0
        inv = (1.0 / lt) if anyv else F32(0.0)
        o4 = cute.make_rmem_tensor((4,), F32)
        for c in cutlass.range_constexpr(4):
            o4[c] = acc[c] * inv
        ooff = (
            Int64(li) * mo.stride[0]
            + Int64(pk) * mo.stride[1]
            + Int64(r) * mo.stride[2]
            + Int64(h) * mo.stride[3]
            + Int64(4 * d4)
        )
        cute.autovec_copy(
            o4,
            cute.make_tensor(
                cute.make_ptr(
                    F32, mo.iterator.toint() + 4 * ooff, cute.AddressSpace.gmem, assumed_align=16
                ),
                cute.make_layout((4,)),
            ),
        )
        if d4 == 0:
            mlse[li, pk, h, r] = (
                (m_ref + cute.math.log(_fmax(lt, F32(1e-30)))) if anyv else F32(0.0)
            )


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mkp: cute.Tensor,
    mvp: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mgrp: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mkp2: cute.Tensor,
    mvp2: cute.Tensor,
    mrec: cute.Tensor,
    scale: F32,
    NSB: I32,
    NGB: I32,
    QB: I32,
    zero: I32,
    NPAD: I32,
    stream: cuda.CUstream,
    NSPL: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
):
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.K, OperandMajorMode.K, F32, (NWG, 1, 1), (64, BN)
    )
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.MN,
        F32,
        (NWG, 1, 1),
        (64, DH),
        a_source=warpgroup.OperandSource.RMEM,
    )
    sQ_layout = _smem_layout(BM, DH, 3)
    sK_layout = _smem_layout(BN, DH, 3)
    box_layout = cute.tile_to_shape(
        warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BF16, 64), BF16
        ),
        (CT, 64),
        (0, 1),
    )
    tma_k, tma_tk = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mkp2, box_layout, (CT, 64)
    )
    tma_v, tma_tv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mvp2, box_layout, (CT, 64)
    )
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    TR = (N + BM - 1) // BM
    _prep_kernel(mk, mv, mkp, mvp, moff, mpair, mt, mb, mprm, mgrp, mrec, NSB, QB, NPAD).launch(
        grid=(NSB + NGB, 1, 1), block=(PREP_T, 1, 1), stream=stream
    )
    _attn_kernel(
        mq,
        mkp,
        mvp,
        mrp,
        mcols,
        mlb,
        mrec,
        mt,
        mb,
        mgrp,
        mprm,
        mo,
        mlse,
        mpo,
        mpl,
        scale,
        zero,
        tiled_mma_qk,
        tiled_mma_pv,
        sQ_layout,
        sK_layout,
        tma_k,
        tma_tk,
        tma_v,
        tma_tv,
        box_layout,
        NPAD,
        NSPL,
        NWIN,
    ).launch(
        grid=((HD, TR * NSPL, NL * P) if const_expr(HFAST) else (TR * NSPL, HD, NL * P)),
        block=(NTH, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=True,
    )
    if const_expr(NSPL > 1):
        _combine_kernel(mpo, mpl, mprm, mo, mlse, NSPL).launch(
            grid=((N + 7) // 8, HD, NL * P), block=(256, 1, 1), stream=stream, use_pdl=True
        )


_COMPILED = {}


def _ct(t, ld):
    return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=ld)


def _nspl(ctas, sms, maxb):
    return min(
        range(1, max(1, min(16, maxb)) + 1),
        key=lambda n: ((ctas * n + sms - 1) // sms) / n * (1.0 + 0.03 * n),
    )


def setup(context, nwin=2):
    ax = context["axes"]
    dev = torch.device(context["device"])
    NL, P, N, HD, CAPT, CAPE = (int(ax[k]) for k in ("NL", "P", "N", "HD", "CAPT", "CAPE"))
    TR = (N + BM - 1) // BM
    NPAD = (N + CT - 1) // CT * CT
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(idx).multi_processor_count
    nspl = _nspl(TR * HD * NL * P, sms, ((N + CT - 1) // CT + 1) // 2)
    if N == 3072 and HD == 12 and NL * P == 1:
        nspl = 3
    Z = NL * P
    st = {
        "nspl": nspl,
        "nwin": int(nwin),
        "kp": torch.empty(Z * HD * 3 * NPAD * DH, dtype=torch.bfloat16, device=dev),
        "vp": torch.empty(Z * HD * 3 * NPAD * DH, dtype=torch.bfloat16, device=dev),
        "grp": torch.empty((Z, CAPT, GRP_W), dtype=torch.int32, device=dev),
        "rec": torch.empty((NL, P, CAPE * 4), dtype=torch.float32, device=dev),
        "po": torch.empty(
            (Z, HD, nspl, N, DH) if nspl > 1 else (1, 1, 1, 1, DH), dtype=torch.float32, device=dev
        ),
        "pl": torch.empty(
            (Z, HD, nspl, N) if nspl > 1 else (1, 1, 1, 4), dtype=torch.float32, device=dev
        ),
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
        raise NotImplementedError("periodic dense forward only (periodic = 1)")
    NL, P, HD, N, _ = (int(x) for x in q.shape)
    CAPT = int(pt_cols.shape[2])
    Z = NL * P
    nspl = state["nspl"]
    if Z * HD * N > (1 << 26):
        raise NotImplementedError("NL * P * HD * N > 2^26")
    NPAD = (N + CT - 1) // CT * CT
    NSB = (2 * Z * HD * NPAD * 16 + PREP_T - 1) // PREP_T
    CAPE = int(pt_pair.shape[2])
    QB = max(1, min(8, -(-CAPE // (CAPT * 1024))))
    NGB = Z * CAPT * QB
    args = (
        _ct(q, 4),
        _ct(k, 4),
        _ct(v, 4),
        _ct(state["kp"], 0),
        _ct(state["vp"], 0),
        _ct(pt_rowptr, 2),
        _ct(pt_cols, 2),
        _ct(pt_lb, 4),
        _ct(pt_off, 2),
        _ct(pt_pair, 2),
        _ct(pt_t, 2),
        _ct(pt_b, 2),
        _ct(state["grp"], 2),
        _ct(params, 2),
        _ct(o, 4),
        _ct(lse, 3),
        _ct(state["po"], 4),
        _ct(state["pl"], 3),
        _ct(state["kp"].view(-1, DH), 1),
        _ct(state["vp"].view(-1, DH), 1),
        _ct(state["rec"], 2),
    )
    scal = (F32(float(scale)), I32(NSB), I32(NGB), I32(QB), I32(0), I32(NPAD))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    nwin = state["nwin"]
    key = (nspl, nwin)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, *scal, stream, nspl, nwin)
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
