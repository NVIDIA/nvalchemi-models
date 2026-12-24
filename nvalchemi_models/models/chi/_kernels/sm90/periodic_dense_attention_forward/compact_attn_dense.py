# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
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
PINGPONG = False
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
EMPTY = -1.0e30
PAIRS = ((0, 2), (2, 0), (1, 1), (0, 1), (1, 0), (0, 0))
GRP_W = 16
BADK = 8192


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
def _cap2(s):
    """log2-unit logit cap: LOG2E cap(s LN2) (identity for |s| <= 8 LOG2E)."""
    a = s if s >= 0.0 else -s
    mag = (CAP_KNEE + CAP_W * _tanh_pos((a * LN2 - CAP_KNEE) * (1.0 / CAP_W))) * LOG2E
    sat = mag if s > 0.0 else -mag
    return s if a <= CAP_KNEE * LOG2E else sat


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


@cute.kernel
def _prep_kernel(
    mk: cute.Tensor,
    mv: cute.Tensor,
    mkp: cute.Tensor,
    mvp: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mgrp: cute.Tensor,
    NSB: I32,
    QB: I32,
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
        nrows = NL * P * HD * N
        if row < 2 * nrows:
            sel = Int32(0)
            if row >= nrows:
                sel = Int32(1)
                row = row - nrows
            n = row % N
            zhi = row // N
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
                    + Int64(n) * mk.stride[3]
                    + Int64(8 * chunk)
                )
                _ldg8(mk.iterator.toint() + 4 * off, fr)
            else:
                off = (
                    Int64(li) * mv.stride[0]
                    + Int64(pk) * mv.stride[1]
                    + Int64(h) * mv.stride[2]
                    + Int64(n) * mv.stride[3]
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
                doff = ((zh * 3 + pc) * Int64(N) + Int64(n)) * DH + Int64(8 * chunk)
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
            for e in cutlass.range(a0 + tidx, a1, PREP_T, unroll=1):
                gr = mpair[li, pk, e] >> 9
                gr = gr if gr < 8 else Int32(8)
                gp = Int32(-1)
                if e > lo:
                    gp = mpair[li, pk, e - 1] >> 9
                    gp = gp if gp < 8 else Int32(8)
                if gr != gp:
                    for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                        mgrp[z, g, k] = e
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
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mgrp: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mkey: cute.Tensor,
    mnv: cute.Tensor,
    scale: F32,
    zero: I32,
    tiled_mma_qk: cute.TiledMma,
    tiled_mma_pv: cute.TiledMma,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    NSPL: cutlass.Constexpr,
    COMPACT: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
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
    sC = smem.allocate_tensor(Uint32, cute.make_layout((BM, BN), stride=(BN, 1)), 16)
    mbar = smem.allocate_array(Int64, 4)
    _transpose_view(sV)

    rp_lo = mrp[li, pk, bx]
    rp_hi = mrp[li, pk, bx + 1]
    if const_expr(COMPACT):
        rp_hi = rp_lo + mnv[z, bx]
    nbt = (rp_hi - rp_lo + 1) // 2
    t_lo = (sp * nbt) // NSPL
    t_hi = ((sp + 1) * nbt) // NSPL
    short_envelope = t_hi - t_lo

    if tidx == 0:
        cute.arch.mbarrier_init(mbar + 0, 64)
        cute.arch.mbarrier_init(mbar + 1, NT)
        cute.arch.mbarrier_init(mbar + 2, 64)
        cute.arch.mbarrier_init(mbar + 3, NT)
    cute.arch.mbarrier_init_fence()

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
        qsc = scale * LOG2E
        for i in cutlass.range_constexpr(NQI * 8):
            fqa[i] = fqa[i] * qsc
        for it in cutlass.range_constexpr(NQI):
            _sts_pieces(
                sQ,
                rq + 16 * it,
                c8,
                cute.make_tensor(fqa.iterator + 8 * it, cute.make_layout(8)).load(),
            )
        cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.griddepcontrol_wait()
    cute.arch.barrier()

    zh = Int64(z) * Int64(HD) + Int64(h)
    if wg == NWG:
        cute.arch.warpgroup_reg_dealloc(PRODUCER_REGS)
        ptid = tidx - NT
        kv = ptid // 64
        lt = ptid % 64
        lrow = lt // 16
        lch = lt % 16
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        zh3N = zh * 3 * Int64(N)
        NDH = Int64(N) * DH
        gbase = mkp.iterator.toint()
        if kv == 1:
            gbase = mvp.iterator.toint()
        gbase = gbase + 2 * (zh3N * DH + Int64(8 * lch))
        pstep = 2 * NDH
        sbase = sK.iterator.toint()
        if kv == 1:
            sbase = sV.iterator.toint()
        sbase = sbase + (lch // 8) * 8192
        sb0 = sbase + lrow * 128 + ((lch % 8) ^ lrow) * 16
        sb1 = sbase + (lrow + 4) * 128 + ((lch % 8) ^ (lrow + 4)) * 16
        if short_envelope > 0:
            g0 = rp_lo + 2 * t_lo
            c0 = Int32(0)
            c1 = Int32(-N)
            if const_expr(not COMPACT):
                c0 = mcols[li, pk, g0] * CT
                if g0 + 1 < rp_hi:
                    c1 = mcols[li, pk, g0 + 1] * CT
            for b in cutlass.range(short_envelope + 1, unroll=1):
                if b > 0:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar + 2 * kv)
                if b < short_envelope:
                    c0n = Int32(0)
                    c1n = Int32(-N)
                    if const_expr(not COMPACT):
                        if b + 1 < short_envelope:
                            g0n = rp_lo + 2 * (t_lo + b + 1)
                            c0n = mcols[li, pk, g0n] * CT
                            if g0n + 1 < rp_hi:
                                c1n = mcols[li, pk, g0n + 1] * CT
                    if b > 0:
                        cute.arch.mbarrier_wait(mbar + 1 + 2 * kv, (b - 1) % 2)
                    gkb = rp_lo + 2 * (t_lo + b)
                    for i in cutlass.range_constexpr(16):
                        row = lrow + 4 * i
                        j = Int32(0)
                        if const_expr(COMPACT):
                            if const_expr(i < 8):
                                j = mkey[z, gkb, row % CT]
                            else:
                                if gkb + 1 < rp_hi:
                                    j = mkey[z, gkb + 1, row % CT]
                        else:
                            j = (c0 if i < 8 else c1) + (row % CT)
                            j = j if (j < N and j >= 0) else Int32(0)
                        gsrc = gbase + Int64(j) * (2 * DH)
                        sa = (sb0 if i % 2 == 0 else sb1) + (i // 2) * 1024
                        for pc in cutlass.range_constexpr(3):
                            src = cute.make_tensor(
                                cute.make_ptr(
                                    BF16,
                                    gsrc + pc * pstep,
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout((8,)),
                            )
                            dst = cute.make_tensor(
                                cute.make_ptr(
                                    BF16, sa + pc * 16384, cute.AddressSpace.smem, assumed_align=16
                                ),
                                cute.make_layout((8,)),
                            )
                            cute.copy(atom, src, dst)
                    cute.arch.cp_async_commit_group()
                    c0 = c0n
                    c1 = c1n
    else:
        cute.arch.warpgroup_reg_alloc(CONSUMER_REGS)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        thr_mma_pv = tiled_mma_pv.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(wg * 128)
        wg_mma_pv = tiled_mma_pv.get_slice(wg * 128)
        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor((BM, BN)))
        tOcO = thr_mma_pv.partition_C(cute.make_identity_tensor((BM, DH // 2)))
        acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((BM, BN)), F32)
        acc_O0 = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH // 2)), F32)
        acc_O1 = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH // 2)), F32)
        acc_Os = (acc_O0, acc_O1)
        acc_Op = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH // 2)), F32)
        frgA_layout = _acc_to_frgA(acc_S.layout)
        rP0 = cute.make_rmem_tensor(frgA_layout, BF16)
        rP1 = cute.make_rmem_tensor(frgA_layout, BF16)
        rP2 = cute.make_rmem_tensor(frgA_layout, BF16)
        rPs = (rP0, rP1, rP2)
        NS = cute.size(acc_S)
        NO = cute.size(acc_O0)

        m1 = mprm[li, 1, 3]
        m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
        mref2 = m_ref * LOG2E
        lane = tidx % 32
        kgrp = tidx // 32

        rlb = cute.make_rmem_tensor((NS,), F32)
        lbbase = mlb.iterator.toint()
        lboff0 = Int64(li) * mlb.stride[0] + Int64(pk) * mlb.stride[1]
        r0c = tScS[0][0]
        c0c = tScS[0][1]
        lbthr = lbbase + 4 * (lboff0 + Int64(r0c) * mlb.stride[3] + Int64(c0c))
        lbts = 4 * Int64(mlb.stride[2])
        rlbu = cute.recast_tensor(rlb, Uint32)
        acc_Su = cute.recast_tensor(acc_S, Uint32)
        t2u = cute.make_rmem_tensor((2,), Uint32)
        t1 = cute.make_rmem_tensor((1,), F32)
        t1u = cute.recast_tensor(t1, Uint32)

        acc_O0.fill(0.0)
        acc_O1.fill(0.0)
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
        if const_expr(PINGPONG):
            if wg == 1:
                cute.arch.barrier_arrive(barrier_id=1, number_of_threads=NT)
        for b in cutlass.range(short_envelope, unroll=1):
            ph = b % 2
            g0 = rp_lo + 2 * (t_lo + b)
            ns = rp_hi - g0
            ns = ns if ns < 2 else Int32(2)
            n0 = eh0 - el0
            ntot = n0 + (eh1 - el1)
            pn0 = Int32(0)
            tn0 = F32(0.0)
            bn0 = F32(0.0)
            pn1 = Int32(0)
            tn1 = F32(0.0)
            bn1 = F32(0.0)
            pn2 = Int32(0)
            tn2 = F32(0.0)
            bn2 = F32(0.0)
            pn3 = Int32(0)
            tn3 = F32(0.0)
            bn3 = F32(0.0)
            if lane + 0 < ntot:
                ei0 = (el0 + lane + 0) if lane + 0 < n0 else (el1 + lane + 0 - n0)
                pn0 = mpair[li, pk, ei0]
                tn0 = mt[li, pk, ei0]
                bn0 = mb[li, pk, ei0]
            if lane + 32 < ntot:
                ei1 = (el0 + lane + 32) if lane + 32 < n0 else (el1 + lane + 32 - n0)
                pn1 = mpair[li, pk, ei1]
                tn1 = mt[li, pk, ei1]
                bn1 = mb[li, pk, ei1]
            if lane + 64 < ntot:
                ei2 = (el0 + lane + 64) if lane + 64 < n0 else (el1 + lane + 64 - n0)
                pn2 = mpair[li, pk, ei2]
                tn2 = mt[li, pk, ei2]
                bn2 = mb[li, pk, ei2]
            if lane + 96 < ntot:
                ei3 = (el0 + lane + 96) if lane + 96 < n0 else (el1 + lane + 96 - n0)
                pn3 = mpair[li, pk, ei3]
                tn3 = mt[li, pk, ei3]
                bn3 = mb[li, pk, ei3]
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
            opq = b * zero
            sQb = cute.make_tensor(sQ.iterator + opq * 1024, sQ.layout)
            sKb = cute.make_tensor(sK.iterator + opq * 1024, sK.layout)
            sVb = cute.make_tensor(sV.iterator + opq * 1024, sV.layout)
            sVtb = _transpose_view(sVb)
            tSrQ = tiled_mma_qk.make_fragment_A(wg_mma_qk.partition_A(sQb))
            tSrK = tiled_mma_qk.make_fragment_B(wg_mma_qk.partition_B(sKb))
            tOrVt0 = tiled_mma_pv.make_fragment_B(
                wg_mma_pv.partition_B(cute.local_tile(sVtb, (DH // 2, BN, 3), (0, 0, 0)))
            )
            tOrVt1 = tiled_mma_pv.make_fragment_B(
                wg_mma_pv.partition_B(cute.local_tile(sVtb, (DH // 2, BN, 3), (1, 0, 0)))
            )
            tOrVts = (tOrVt0, tOrVt1)
            cute.arch.mbarrier_wait(mbar + 0, ph)
            if const_expr(PINGPONG):
                cute.arch.barrier(barrier_id=1 + wg, number_of_threads=NT)
            warpgroup.fence()
            atom_qk = cute.make_mma_atom(tiled_mma_qk.op)
            atom_qk.set(warpgroup.Field.ACCUMULATE, False)
            for ip in cutlass.range_constexpr(6):
                pa, pb = PAIRS[ip]
                for kk in cutlass.range_constexpr(DH // 16):
                    cute.gemm(
                        atom_qk, acc_S, tSrQ[None, None, kk, pa], tSrK[None, None, kk, pb], acc_S
                    )
                    atom_qk.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            if const_expr(PINGPONG):
                cute.arch.barrier_arrive(barrier_id=2 - wg, number_of_threads=NT)
            tb0 = lbthr + Int64(g0) * lbts
            for e2 in cutlass.range_constexpr(NS // 4):
                e = 2 * e2
                offb = 4 * (((e // 2) % 2) * 8 * CT + 8 * ((e // 4) % 4))
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.make_ptr(F32, tb0 + offb, cute.AddressSpace.gmem, assumed_align=8),
                        cute.make_layout((2,)),
                    ),
                    cute.make_tensor(rlb.iterator + e, cute.make_layout(2)),
                )
            if ns > 1:
                tb1 = tb0 + lbts
                for e2 in cutlass.range_constexpr(NS // 4, NS // 2):
                    e = 2 * e2
                    offb = 4 * (((e // 2) % 2) * 8 * CT + 8 * ((e // 4) % 4))
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.make_ptr(F32, tb1 + offb, cute.AddressSpace.gmem, assumed_align=8),
                            cute.make_layout((2,)),
                        ),
                        cute.make_tensor(rlb.iterator + e, cute.make_layout(2)),
                    )
            else:
                for e in cutlass.range_constexpr(NS // 2, NS):
                    rlb[e] = F32(EMPTY)
            warpgroup.wait_group(0)
            cute.arch.mbarrier_arrive(mbar + 1)
            amx0 = F32(0.0)
            amx1 = F32(0.0)
            for e in cutlass.range_constexpr(0, NS, 2):
                amx0 = cute.arch.fmax(amx0, cute.arch.fmax(acc_S[e], -acc_S[e]))
                amx1 = cute.arch.fmax(amx1, cute.arch.fmax(acc_S[e + 1], -acc_S[e + 1]))
            if cute.arch.vote_any_sync(cute.arch.fmax(amx0, amx1) > CAP_KNEE * LOG2E):
                for e in cutlass.range_constexpr(NS):
                    acc_S[e] = _cap2(acc_S[e])
            if ntot > 0:
                for e2 in cutlass.range_constexpr(NS // 2):
                    e = 2 * e2
                    r = tScS[e][0]
                    col = tScS[e][1]
                    t2u[0] = acc_Su[e] & Uint32(0xFFFFFFFE)
                    t2u[1] = acc_Su[e + 1] & Uint32(0xFFFFFFFE)
                    cute.autovec_copy(
                        t2u, cute.local_tile(sC[r, None], (2,), ((col ^ ((r & 7) << 3)) // 2,))
                    )
            for e in cutlass.range_constexpr(NS):
                acc_S[e] = cute.math.exp2(acc_S[e] + rlb[e] - mref2, fastmath=True)
            if ntot > 0:
                cute.arch.sync_warp()
                ckey = Int32(BADK)
                cval = F32(0.0)
                le = (Int32(2) << lane) - 1
                for w in cutlass.range(0, ntot, 128, unroll=1):
                    prs = (pn0, pn1, pn2, pn3)
                    tts = (tn0, tn1, tn2, tn3)
                    bbs = (bn0, bn1, bn2, bn3)
                    vn0 = w + 128 + lane
                    if vn0 < ntot:
                        ein0 = (el0 + vn0) if vn0 < n0 else (el1 + vn0 - n0)
                        pn0 = mpair[li, pk, ein0]
                        tn0 = mt[li, pk, ein0]
                        bn0 = mb[li, pk, ein0]
                    vn1 = w + 160 + lane
                    if vn1 < ntot:
                        ein1 = (el0 + vn1) if vn1 < n0 else (el1 + vn1 - n0)
                        pn1 = mpair[li, pk, ein1]
                        tn1 = mt[li, pk, ein1]
                        bn1 = mb[li, pk, ein1]
                    vn2 = w + 192 + lane
                    if vn2 < ntot:
                        ein2 = (el0 + vn2) if vn2 < n0 else (el1 + vn2 - n0)
                        pn2 = mpair[li, pk, ein2]
                        tn2 = mt[li, pk, ein2]
                        bn2 = mb[li, pk, ein2]
                    vn3 = w + 224 + lane
                    if vn3 < ntot:
                        ein3 = (el0 + vn3) if vn3 < n0 else (el1 + vn3 - n0)
                        pn3 = mpair[li, pk, ein3]
                        tn3 = mt[li, pk, ein3]
                        bn3 = mb[li, pk, ein3]
                    keys = []
                    tvs = []
                    hms = []
                    hds = []
                    for u in cutlass.range_constexpr(4):
                        v = w + 32 * u + lane
                        sl = Int32(0) if v < n0 else Int32(1)
                        key = (prs[u] + 4096 * sl) if v < ntot else (BADK + lane)
                        rr = (key & 4095) >> 5
                        cx = ((key >> 7) & 32 | (key & 31)) ^ ((rr & 7) << 3)
                        tv = F32(0.0)
                        if v < ntot:
                            t1u[0] = sC[rr, cx]
                            tv = cute.math.exp2(tts[u] * t1[0] + bbs[u] - mref2, fastmath=True)
                        kp = cute.arch.shuffle_sync_up(key, 1)
                        hm = cute.arch.vote_ballot_sync(lane == 0 or kp != key)
                        hd = 31 - Int32(cute.arch.clz(hm & le))
                        keys.append(key)
                        tvs.append(tv)
                        hms.append(hm)
                        hds.append(hd)
                    for d in cutlass.range_constexpr(5):
                        dd = 1 << d
                        for u in cutlass.range_constexpr(4):
                            tu = cute.arch.shuffle_sync_up(tvs[u], dd)
                            tvs[u] = tvs[u] + (tu if lane >= hds[u] + dd else F32(0.0))
                    cute.arch.sync_warp()
                    for u in cutlass.range_constexpr(4):
                        key = keys[u]
                        tv = tvs[u] + (cval if key == ckey else F32(0.0))
                        if lane == 0 and ckey < BADK and key != ckey:
                            crr = (ckey & 4095) >> 5
                            t1[0] = cval
                            sC[crr, ((ckey >> 7) & 32 | (ckey & 31)) ^ ((crr & 7) << 3)] = t1u[
                                0
                            ] | Uint32(1)
                        if key < BADK and lane < 31 and ((hms[u] >> (lane + 1)) & 1) != 0:
                            rr = (key & 4095) >> 5
                            t1[0] = tv
                            sC[rr, ((key >> 7) & 32 | (key & 31)) ^ ((rr & 7) << 3)] = t1u[
                                0
                            ] | Uint32(1)
                        ckey = cute.arch.shuffle_sync(key, 31)
                        cval = cute.arch.shuffle_sync(tv, 31)
                if ckey < BADK:
                    if lane == 0:
                        crr = (ckey & 4095) >> 5
                        t1[0] = cval
                        sC[crr, ((ckey >> 7) & 32 | (ckey & 31)) ^ ((crr & 7) << 3)] = t1u[
                            0
                        ] | Uint32(1)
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
                    acc_S[e] = acc_S[e] + (
                        rlb[e] if (rlbu[e] & Uint32(1)) != Uint32(0) else F32(0.0)
                    )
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
            cute.arch.mbarrier_wait(mbar + 2, ph)
            if const_expr(PINGPONG):
                cute.arch.barrier(barrier_id=1 + wg, number_of_threads=NT)
            for hv in cutlass.range_constexpr(2):
                warpgroup.fence()
                atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
                atom_pv.set(warpgroup.Field.ACCUMULATE, False)
                for ip in cutlass.range_constexpr(6):
                    pa, pb = PAIRS[ip]
                    for kk in cutlass.range_constexpr(BN // 16):
                        cute.gemm(
                            atom_pv,
                            acc_Op,
                            rPs[pa][None, None, kk],
                            tOrVts[hv][None, None, kk, pb],
                            acc_Op,
                        )
                        atom_pv.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                if const_expr(hv == 1 and PINGPONG):
                    cute.arch.barrier_arrive(barrier_id=2 - wg, number_of_threads=NT)
                warpgroup.wait_group(0)
                if const_expr(hv == 1):
                    cute.arch.mbarrier_arrive(mbar + 3)
                for u in cutlass.range_constexpr(NO):
                    acc_Os[hv][u] = acc_Os[hv][u] + acc_Op[u]
        if const_expr(PINGPONG):
            if wg == 0:
                cute.arch.barrier(barrier_id=1, number_of_threads=NT)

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
            ro0 = tOcO[0][0]
            co0 = tOcO[0][1]
            for rs in cutlass.range_constexpr(2):
                r = rbase + ro0 + 8 * rs
                if r < N:
                    prow = pobase + 4 * (
                        Int64(z) * mpo.stride[0]
                        + Int64(h) * mpo.stride[1]
                        + Int64(sp) * mpo.stride[2]
                        + Int64(r) * mpo.stride[3]
                        + Int64(co0)
                    )
                    for e2 in cutlass.range_constexpr(NO):
                        e = 2 * (e2 % (NO // 2))
                        hv = e2 // (NO // 2)
                        if const_expr((e // 2) % 2 == rs):
                            colo = 8 * (e // 4) + (DH // 2) * hv
                            cute.autovec_copy(
                                cute.make_tensor(acc_Os[hv].iterator + e, cute.make_layout(2)),
                                cute.make_tensor(
                                    cute.make_ptr(
                                        F32,
                                        prow + 4 * colo,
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
            ro0 = tOcO[0][0]
            co0 = tOcO[0][1]
            for rs in cutlass.range_constexpr(2):
                r = rbase + ro0 + 8 * rs
                if r < N:
                    orow = obase + 4 * (
                        Int64(li) * mo.stride[0]
                        + Int64(pk) * mo.stride[1]
                        + Int64(r) * mo.stride[2]
                        + Int64(h) * mo.stride[3]
                        + Int64(co0)
                    )
                    for e2 in cutlass.range_constexpr(NO):
                        e = 2 * (e2 % (NO // 2))
                        hv = e2 // (NO // 2)
                        if const_expr((e // 2) % 2 == rs):
                            colo = 8 * (e // 4) + (DH // 2) * hv
                            o2 = cute.make_rmem_tensor((2,), F32)
                            o2[0] = acc_Os[hv][e] * scl[rs]
                            o2[1] = acc_Os[hv][e + 1] * scl[rs]
                            cute.autovec_copy(
                                o2,
                                cute.make_tensor(
                                    cute.make_ptr(
                                        F32,
                                        orow + 4 * colo,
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
    mkey: cute.Tensor,
    mnv: cute.Tensor,
    scale: F32,
    NSB: I32,
    NGB: I32,
    QB: I32,
    zero: I32,
    stream: cuda.CUstream,
    NSPL: cutlass.Constexpr,
    COMPACT: cutlass.Constexpr,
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
        (64, DH // 2),
        a_source=warpgroup.OperandSource.RMEM,
    )
    sQ_layout = _smem_layout(BM, DH, 3)
    sK_layout = _smem_layout(BN, DH, 3)
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    TR = (N + BM - 1) // BM
    _prep_kernel(mk, mv, mkp, mvp, moff, mpair, mgrp, NSB, QB).launch(
        grid=(NSB + NGB, 1, 1), block=(PREP_T, 1, 1), stream=stream
    )
    _attn_kernel(
        mq,
        mkp,
        mvp,
        mrp,
        mcols,
        mlb,
        mpair,
        mt,
        mb,
        mgrp,
        mprm,
        mo,
        mlse,
        mpo,
        mpl,
        mkey,
        mnv,
        scale,
        zero,
        tiled_mma_qk,
        tiled_mma_pv,
        sQ_layout,
        sK_layout,
        NSPL,
        COMPACT,
    ).launch(
        grid=(HD, TR * NSPL, NL * P),
        block=(NTH, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=True,
    )
    if const_expr(NSPL > 1):
        _combine_kernel(mpo, mpl, mprm, mo, mlse, NSPL).launch(
            grid=((N + 7) // 8, HD, NL * P), block=(256, 1, 1), stream=stream, use_pdl=True
        )
