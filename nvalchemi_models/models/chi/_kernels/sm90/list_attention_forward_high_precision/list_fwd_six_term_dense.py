# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (sm_90a) dense-head list-attention FORWARD on tensor cores, fp32-class (six_term operand splitting), CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.nvgpu import OperandMajorMode, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims
from cutlass.utils import LayoutEnum

F32 = Float32
I32 = Int32
BF16 = BFloat16

DH = 128
BM = 128
BN = 64
NWG = 2
NT = 128 * NWG
NTH = NT + 128
CONSUMER_REGS = 192
PRODUCER_REGS = 120
NSTG = 3
if not (128 * PRODUCER_REGS + NT * CONSUMER_REGS <= 168 * NTH):
    raise AssertionError("setmaxnreg must fit the launch register pool")
KT = 1024
KQ_MAX = 8
CAP_KNEE = 8.0
CAP_W = 2.0
HARD = -1.0e4
NEG = -1.0e30
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
LIST_EPS = 1.0e-3
PAIRS = ((0, 2), (2, 0), (1, 1), (0, 1), (1, 0), (0, 0))


@cute.jit
def _fmax(a, b):
    return a if a > b else b


@cute.jit
def _fmin(a, b):
    return a if a < b else b


@cute.jit
def _fexp(x):
    return cute.math.exp2(x * LOG2E, fastmath=True)


@cute.jit
def _tanh_pos(y):
    return 1.0 - 2.0 * cute.arch.rcp_approx(_fexp(2.0 * y) + 1.0)


@cute.jit
def _taper(d, c, rdelta):
    u = (d - c) * rdelta + 1.0
    u = _fmax(u, F32(0.0))
    u = u if u < 1.0 else F32(1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


@cute.jit
def _cap(x):
    a = x if x >= 0.0 else -x
    mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
    sat = mag if x > 0.0 else -mag
    return x if a <= CAP_KNEE else sat


@cute.jit
def _split3(x):
    """fp32 TensorSSA -> three bf16 pieces (hi, mid, lo): hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid)."""
    hi = x.to(BF16)
    r1 = x - hi.to(F32)
    mid = r1.to(BF16)
    r2 = r1 - mid.to(F32)
    lo = r2.to(BF16)
    return hi, mid, lo


@cute.jit
def _split3_flat(xr, o0, o1, o2, n: cutlass.Constexpr):
    """xr: rmem (n,) fp32, consumed (left holding the last residual) -> o0 / o1 / o2: rmem (n,) bf16 pieces hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid)."""
    outs = (o0, o1, o2)
    for pc in cutlass.range_constexpr(3):
        for i in cutlass.range_constexpr(n // 2):
            v = cute.make_tensor(xr.iterator + 2 * i, cute.make_layout(2)).load()
            cute.make_tensor(outs[pc].iterator + 2 * i, cute.make_layout(2)).store(v.to(BF16))
        if const_expr(pc < 2):
            pu = cute.recast_tensor(outs[pc], cutlass.Uint32)
            rb = cute.make_rmem_tensor((n,), F32)
            ru = cute.recast_tensor(rb, cutlass.Uint32)
            for i in cutlass.range_constexpr(n // 2):
                u = pu[i]
                ru[2 * i] = u << 16
                ru[2 * i + 1] = u & cutlass.Uint32(0xFFFF0000)
            for i in cutlass.range_constexpr(n):
                xr[i] = xr[i] - rb[i]


@cute.jit
def _ldg8(addr, frag):
    """Two 128-bit global loads: 8 fp32 at byte address addr (16-byte aligned) into the rmem view frag."""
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
def _keys_kernel(
    mpos: cute.Tensor,
    mam: cute.Tensor,
    msid: cute.Tensor,
    mprm: cute.Tensor,
    mrp: cute.Tensor,
    mtc: cute.Tensor,
    mlist: cute.Tensor,
    mcnt: cute.Tensor,
    row0: I32,
    NR: I32,
    KQ: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    akq, p, _ = cute.arch.block_idx()
    a = akq // KQ
    kq = akq % KQ
    N = mpos.shape[1]
    rbase = a * BM
    lane = tidx % 32
    warp = tidx // 32
    smem = cutlass.utils.SmemAllocator()
    sR = smem.allocate_tensor(F32, cute.make_layout((BM, 4), stride=(4, 1)), 16)
    sRS = smem.allocate_tensor(I32, cute.make_layout((BM,)), 16)
    sB = smem.allocate_tensor(F32, cute.make_layout((8, 8), stride=(8, 1)), 16)
    sW = smem.allocate_tensor(I32, cute.make_layout((KT // 32,)), 16)
    c1 = mprm[4]
    c1sq = c1 * c1 * (1.0 + LIST_EPS)
    if tidx < BM:
        r = rbase + tidx
        x = F32(0.0)
        y = F32(0.0)
        z = F32(0.0)
        s = I32(-3)
        if r < NR:
            gi = row0 + r
            x = mpos[p, gi, 0]
            y = mpos[p, gi, 1]
            z = mpos[p, gi, 2]
            s0 = msid[p, gi]
            if mam[p, gi] > 0 and s0 >= 0:
                s = s0
        sR[tidx, 0] = x
        sR[tidx, 1] = y
        sR[tidx, 2] = z
        sRS[tidx] = s
    cute.arch.barrier()
    if tidx < 8:
        lox = F32(float("inf"))
        loy = F32(float("inf"))
        loz = F32(float("inf"))
        hix = F32(float("-inf"))
        hiy = F32(float("-inf"))
        hiz = F32(float("-inf"))
        for rr in cutlass.range_constexpr(16):
            r = 16 * tidx + rr
            if sRS[r] >= 0:
                lox = _fmin(lox, sR[r, 0])
                loy = _fmin(loy, sR[r, 1])
                loz = _fmin(loz, sR[r, 2])
                hix = _fmax(hix, sR[r, 0])
                hiy = _fmax(hiy, sR[r, 1])
                hiz = _fmax(hiz, sR[r, 2])
        sB[tidx, 0] = lox
        sB[tidx, 1] = loy
        sB[tidx, 2] = loz
        sB[tidx, 3] = hix
        sB[tidx, 4] = hiy
        sB[tidx, 5] = hiz
    cute.arch.barrier()
    e_t0 = mrp[p, a]
    e_t1 = mrp[p, a + 1]
    ch = (e_t1 - e_t0 + KQ - 1) // KQ
    e_beg = e_t0 + kq * ch
    e_end = e_beg + ch
    e_end = e_end if e_end < e_t1 else e_t1
    lbase = Int64(e_beg) * 128
    cnt = I32(0)
    e = e_beg + tidx // 128
    j = I32(0)
    kok = False
    ks = I32(0)
    kx = F32(0.0)
    ky = F32(0.0)
    kz = F32(0.0)
    if e < e_end:
        j = mtc[p, e] * 128 + tidx % 128
        if j < N:
            if mam[p, j] > 0:
                kok = True
                ks = msid[p, j]
                kx = mpos[p, j, 0]
                ky = mpos[p, j, 1]
                kz = mpos[p, j, 2]
    for e0 in cutlass.range(e_beg, e_end, KT // 128, unroll=1):
        jn = I32(0)
        kokn = False
        ksn = I32(0)
        kxn = F32(0.0)
        kyn = F32(0.0)
        kzn = F32(0.0)
        en = e0 + KT // 128 + tidx // 128
        if en < e_end:
            jn = mtc[p, en] * 128 + tidx % 128
            if jn < N:
                if mam[p, jn] > 0:
                    kokn = True
                    ksn = msid[p, jn]
                    kxn = mpos[p, jn, 0]
                    kyn = mpos[p, jn, 1]
                    kzn = mpos[p, jn, 2]
        live = False
        if kok:
            for bx_ in cutlass.range_constexpr(8):
                gx = _fmax(_fmax(sB[bx_, 0] - kx, kx - sB[bx_, 3]), F32(0.0))
                gy = _fmax(_fmax(sB[bx_, 1] - ky, ky - sB[bx_, 4]), F32(0.0))
                gz = _fmax(_fmax(sB[bx_, 2] - kz, kz - sB[bx_, 5]), F32(0.0))
                if (not live) and gx * gx + gy * gy + gz * gz < c1sq:
                    for rr in cutlass.range_constexpr(16):
                        r = 16 * bx_ + rr
                        dx = sR[r, 0] - kx
                        dy = sR[r, 1] - ky
                        dz = sR[r, 2] - kz
                        if sRS[r] == ks and dx * dx + dy * dy + dz * dz < c1sq:
                            live = True
        bal = cute.arch.vote_ballot_sync(live)
        if lane == 0:
            sW[warp] = cute.arch.popc(bal)
        cute.arch.barrier()
        pre = I32(0)
        tot = I32(0)
        for w in cutlass.range_constexpr(KT // 32):
            c = sW[w]
            pre = pre + (c if w < warp else I32(0))
            tot = tot + c
        if live:
            rank = cute.arch.popc(bal & cute.arch.lanemask_lt())
            mlist[p, lbase + cnt + pre + rank] = j
        cnt = cnt + tot
        cute.arch.barrier()
        j = jn
        kok = kokn
        ks = ksn
        kx = kxn
        ky = kyn
        kz = kzn
    if tidx == 0:
        mcnt[p, KQ * a + kq] = cnt


@cute.jit
def _cp_issue(
    mpos,
    msid,
    xbase,
    xoff0,
    sx2,
    sF,
    sCPb,
    sCSb,
    stage,
    j,
    live,
    mrow,
    pr,
    q8,
    p,
    WANT_META: cutlass.Constexpr,
):
    """Producer: gather key row j (columns 16 q8 .. 16 q8 + 16) into fp32 staging stage `stage` with four 16-byte cp.async (rotated chunk order); WANT_META: the q8 == 0 thread also copies the key's position / sample id into the key-meta buffer row mrow (sample id -2 for padding rows past the list, live == False)."""
    jx = j if j >= 0 else I32(0)
    rowaddr = xbase + 4 * (xoff0 + Int64(jx) * sx2 + 16 * q8)
    for c in cutlass.range_constexpr(4):
        cc = (c + q8) % 4
        dst = cute.local_tile(sF[(stage, pr, None)], (4,), (4 * q8 + cc,))
        src = cute.make_ptr(F32, rowaddr + 16 * cc, cute.AddressSpace.gmem, assumed_align=16)
        prims.cp_async_shared_global(dst.iterator, src, 16, _LCM.CG, cp_size=I32(16))
    if const_expr(WANT_META):
        if q8 == 0:
            pbase = mpos.iterator.toint() + 4 * (
                Int64(p) * mpos.stride[0] + Int64(jx) * mpos.stride[1]
            )
            for e in cutlass.range_constexpr(3):
                prims.cp_async_shared_global(
                    cute.local_tile(sCPb[(mrow, None)], (1,), (e,)).iterator,
                    cute.make_ptr(F32, pbase + 4 * e, cute.AddressSpace.gmem, assumed_align=4),
                    4,
                    _LCM.CA,
                    cp_size=I32(4),
                )
            if live:
                sbase = msid.iterator.toint() + 4 * (Int64(p) * msid.stride[0] + Int64(jx))
                prims.cp_async_shared_global(
                    cute.local_tile(sCSb, (1,), (mrow,)).iterator,
                    cute.make_ptr(I32, sbase, cute.AddressSpace.gmem, assumed_align=4),
                    4,
                    _LCM.CA,
                    cp_size=I32(4),
                )
            else:
                sCSb[mrow] = I32(-2)
    cute.arch.cp_async_commit_group()


@cute.jit
def _key_row(mlist, p, kpre, kch, e_beg, cnt, u, KQ: cutlass.Constexpr):
    """Key (column) of position u of the tile's key sequence, or -1 (padding / masked): the concatenation of the KQ compacted sub-lists (sub-list q starts at sequence position kpre[q] and list offset (e_beg + q kch) 128)."""
    jj = I32(-1)
    if u < cnt:
        pos = Int64(e_beg) * 128 + Int64(u)
        for q in cutlass.range_constexpr(1, KQ):
            if u >= kpre[q]:
                pos = Int64(e_beg + q * kch) * 128 + Int64(u - kpre[q])
        jj = mlist[p, pos]
    return jj


@cute.jit
def _split_stage(sF, stage, sX, row, pr, q8):
    """Producer: this thread's 16 staged fp32 (row pr, columns 16 q8 ..) -> bf16 pieces of sX row `row`."""
    for m in cutlass.range_constexpr(2):
        mm = (m + q8) % 2
        x = cute.local_tile(sF[(stage, pr, None)], (8,), (2 * q8 + mm,)).load()
        _sts_pieces(sX, row, 2 * q8 + mm, x)


@cute.kernel
def _dense_tc_kernel(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mpos: cute.Tensor,
    mam: cute.Tensor,
    msid: cute.Tensor,
    mprm: cute.Tensor,
    mhm: cute.Tensor,
    mrp: cute.Tensor,
    mtc: cute.Tensor,
    mlist: cute.Tensor,
    mcnt: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    scale: F32,
    row0: I32,
    tiled_mma_qk: cute.TiledMma,
    tiled_mma_pv: cute.TiledMma,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    HL: cutlass.Constexpr,
    NSPL: cutlass.Constexpr,
    KQ: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bxs, hd, p = cute.arch.block_idx()
    bx = bxs // NSPL
    sp = bxs % NSPL
    h = hd + HL
    NR = mq.shape[2]
    rbase = bx * BM
    wg = cute.arch.make_warp_uniform(tidx // 128)

    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(BF16, sQ_layout.outer, 1024, sQ_layout.inner)
    sK = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sV = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sF = smem.allocate_tensor(F32, cute.make_layout((NSTG, 16, DH), stride=(16 * DH, DH, 1)), 16)
    sCP = smem.allocate_tensor(F32, cute.make_layout((2, BN, 4), stride=(4 * BN, 4, 1)), 16)
    sCS = smem.allocate_tensor(I32, cute.make_layout((2, BN), stride=(BN, 1)), 16)
    mbar = smem.allocate_array(Int64, 4)
    sVt = _transpose_view(sV)

    e_beg = mrp[p, bx]
    Int64(e_beg) * 128
    cnt = I32(0)
    kch = (mrp[p, bx + 1] - e_beg + KQ - 1) // KQ
    kpre = cute.make_rmem_tensor((KQ,), I32)
    for q in cutlass.range_constexpr(KQ):
        kpre[q] = cnt
        cnt = cnt + mcnt[p, KQ * bx + q]
    TT = (cnt + BN - 1) // BN
    t_lo = (sp * TT) // NSPL
    t_hi = ((sp + 1) * TT) // NSPL
    nb = t_hi - t_lo

    if tidx == 0:
        cute.arch.mbarrier_init(mbar + 0, 128)
        cute.arch.mbarrier_init(mbar + 1, NT)
        cute.arch.mbarrier_init(mbar + 2, 128)
        cute.arch.mbarrier_init(mbar + 3, NT)
    cute.arch.mbarrier_init_fence()

    if tidx < NT:
        c8 = tidx % 16
        rq = tidx // 16
        qbase = mq.iterator.toint()
        qoff0 = Int64(p) * mq.stride[0] + Int64(h) * mq.stride[1]
        sq2 = Int64(mq.stride[2])
        for it in cutlass.range_constexpr(BM * DH // (8 * NT)):
            r = rq + 16 * it
            qi = rbase + r
            qi = qi if qi < NR else NR - 1
            fq = cute.make_rmem_tensor((8,), F32)
            _ldg8(qbase + 4 * (qoff0 + Int64(qi) * sq2 + 8 * c8), fq)
            _sts_pieces(sQ, r, c8, fq.load())
        cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.barrier()

    if wg == NWG:
        cute.arch.warpgroup_reg_dealloc(PRODUCER_REGS)
        ptid = tidx - NT
        pr = ptid // 8
        q8 = ptid % 8
        kbase = mk.iterator.toint()
        vbase = mv.iterator.toint()
        koff0 = Int64(p) * mk.stride[0] + Int64(h) * mk.stride[1]
        voff0 = Int64(p) * mv.stride[0] + Int64(h) * mv.stride[1]
        sk2 = Int64(mk.stride[2])
        sv2 = Int64(mv.stride[2])
        if nb > 0:
            jc = cute.make_rmem_tensor((4,), I32)
            jn = cute.make_rmem_tensor((4,), I32)
            for q in cutlass.range_constexpr(4):
                jj = _key_row(mlist, p, kpre, kch, e_beg, cnt, t_lo * BN + 16 * q + pr, KQ)
                jc[q] = jj
                jn[q] = jj
            for it in cutlass.range_constexpr(NSTG - 1):
                _cp_issue(
                    mpos,
                    msid,
                    kbase,
                    koff0,
                    sk2,
                    sF,
                    sCP[(0, None, None)],
                    sCS[(0, None)],
                    it,
                    jc[it],
                    jc[it] >= 0,
                    16 * it + pr,
                    pr,
                    q8,
                    p,
                    True,
                )
            for b in cutlass.range(nb, unroll=1):
                t = t_lo + b
                if b + 1 < nb:
                    for q in cutlass.range_constexpr(4):
                        jn[q] = _key_row(
                            mlist, p, kpre, kch, e_beg, cnt, (t + 1) * BN + 16 * q + pr, KQ
                        )
                for it in cutlass.range_constexpr(8):
                    i3 = it + NSTG - 1
                    if const_expr(i3 < 8):
                        kd = i3 // 4
                        q3 = i3 % 4
                        if const_expr(kd == 0):
                            _cp_issue(
                                mpos,
                                msid,
                                kbase,
                                koff0,
                                sk2,
                                sF,
                                sCP[(b % 2, None, None)],
                                sCS[(b % 2, None)],
                                (b * 8 + i3) % NSTG,
                                jc[q3],
                                jc[q3] >= 0,
                                16 * q3 + pr,
                                pr,
                                q8,
                                p,
                                True,
                            )
                        else:
                            _cp_issue(
                                mpos,
                                msid,
                                vbase,
                                voff0,
                                sv2,
                                sF,
                                sCP[(0, None, None)],
                                sCS[(0, None)],
                                (b * 8 + i3) % NSTG,
                                jc[q3],
                                True,
                                0,
                                pr,
                                q8,
                                p,
                                False,
                            )
                    else:
                        q3 = i3 - 8
                        if b + 1 < nb:
                            _cp_issue(
                                mpos,
                                msid,
                                kbase,
                                koff0,
                                sk2,
                                sF,
                                sCP[((b + 1) % 2, None, None)],
                                sCS[((b + 1) % 2, None)],
                                (b * 8 + i3) % NSTG,
                                jn[q3],
                                jn[q3] >= 0,
                                16 * q3 + pr,
                                pr,
                                q8,
                                p,
                                True,
                            )
                        else:
                            cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(NSTG - 1)
                    kd0 = it // 4
                    q0 = it % 4
                    if const_expr(q0 == 0):
                        if b > 0:
                            cute.arch.mbarrier_wait(mbar + 1 + 2 * kd0, (b - 1) % 2)
                    if const_expr(kd0 == 0):
                        _split_stage(sF, (b * 8 + it) % NSTG, sK, 16 * q0 + pr, pr, q8)
                    else:
                        _split_stage(sF, (b * 8 + it) % NSTG, sV, 16 * q0 + pr, pr, q8)
                    if const_expr(q0 == 3):
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(mbar + 2 * kd0)
                for q in cutlass.range_constexpr(4):
                    jc[q] = jn[q]
            cute.arch.cp_async_wait_group(0)
    else:
        cute.arch.warpgroup_reg_alloc(CONSUMER_REGS)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        thr_mma_pv = tiled_mma_pv.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(wg * 128)
        wg_mma_pv = tiled_mma_pv.get_slice(wg * 128)
        tSrQ = tiled_mma_qk.make_fragment_A(wg_mma_qk.partition_A(sQ))
        tSrK = tiled_mma_qk.make_fragment_B(wg_mma_qk.partition_B(sK))
        tOrVt0 = tiled_mma_pv.make_fragment_B(
            wg_mma_pv.partition_B(cute.local_tile(sVt, (DH // 2, BN, 3), (0, 0, 0)))
        )
        tOrVt1 = tiled_mma_pv.make_fragment_B(
            wg_mma_pv.partition_B(cute.local_tile(sVt, (DH // 2, BN, 3), (1, 0, 0)))
        )
        tOrVts = (tOrVt0, tOrVt1)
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

        c1 = mprm[4]
        a1 = mprm[5]
        b1 = mprm[6]
        m1 = mprm[7]
        delta = mprm[8]
        rdl = 1.0 / delta
        c1sq = c1 * c1
        rc1sq = 1.0 / c1sq
        ha1 = a1 * 0.5
        shd = _fmax(c1 - delta, F32(0.0))
        shell2 = shd * shd
        m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
        mref2 = m_ref * LOG2E
        m2 = m1 * LOG2E
        bhard = F32(HARD * LOG2E) - mref2
        bneg = F32(NEG)

        rmeta = cute.make_rmem_tensor((2, 4), F32)
        rsid = cute.make_rmem_tensor((2,), I32)
        for rs in cutlass.range_constexpr(2):
            r = rbase + tScS[2 * rs][0]
            px = F32(0.0)
            py = F32(0.0)
            pz = F32(0.0)
            sd = I32(-3)
            if r < NR:
                gi = row0 + r
                px = mpos[p, gi, 0]
                py = mpos[p, gi, 1]
                pz = mpos[p, gi, 2]
                s0 = msid[p, gi]
                if mam[p, gi] > 0 and s0 >= 0:
                    sd = s0
            rmeta[rs, 0] = px
            rmeta[rs, 1] = py
            rmeta[rs, 2] = pz
            rsid[rs] = sd

        acc_O0.fill(0.0)
        acc_O1.fill(0.0)
        lsum = cute.make_rmem_tensor((2,), F32)
        lsum.fill(0.0)
        tps = cute.make_rmem_tensor((NS // 2,), F32)
        if wg == 1:
            cute.arch.barrier_arrive(barrier_id=1, number_of_threads=NT)
        for b in cutlass.range(nb, unroll=1):
            ph = b % 2
            cute.arch.mbarrier_wait(mbar + 0, ph)
            cute.arch.barrier(barrier_id=1 + wg, number_of_threads=NT)
            warpgroup.fence()
            atom_qk = cute.make_mma_atom(tiled_mma_qk.op)
            atom_qk.set(warpgroup.Field.ACCUMULATE, False)
            for ip in cutlass.range_constexpr(6):
                pa, pb = PAIRS[ip]
                for k in cutlass.range_constexpr(DH // 16):
                    cute.gemm(
                        atom_qk, acc_S, tSrQ[None, None, k, pa], tSrK[None, None, k, pb], acc_S
                    )
                    atom_qk.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            cute.arch.barrier_arrive(barrier_id=2 - wg, number_of_threads=NT)
            warpgroup.wait_group(0)
            big = False
            for e in cutlass.range_constexpr(NS):
                xv = acc_S[e] * scale
                acc_S[e] = xv
                big = big | (xv > CAP_KNEE) | (xv < -CAP_KNEE)
            if cute.arch.vote_any_sync(big):
                for e in cutlass.range_constexpr(NS):
                    acc_S[e] = _cap(acc_S[e])
            for hh in cutlass.range_constexpr(NS // 16):
                d2s = []
                vls = []
                anyin = False
                anysh = False
                for jq in cutlass.range_constexpr(4):
                    jj = jq + 4 * hh
                    for v0 in cutlass.range_constexpr(2):
                        col = tScS[v0 + 4 * jj][1]
                        kx = sCP[ph, col, 0]
                        ky = sCP[ph, col, 1]
                        kz = sCP[ph, col, 2]
                        ks = sCS[ph, col]
                        for v1 in cutlass.range_constexpr(2):
                            ddx = rmeta[v1, 0] - kx
                            ddy = rmeta[v1, 1] - ky
                            ddz = rmeta[v1, 2] - kz
                            d2 = ddx * ddx + ddy * ddy + ddz * ddz
                            valid = ks == rsid[v1]
                            inr = valid and d2 < c1sq
                            anyin = anyin | inr
                            anysh = anysh | (inr and d2 > shell2)
                            d2s.append(d2)
                            vls.append(valid)
                if cute.arch.vote_any_sync(anyin):
                    for q in cutlass.range_constexpr(16):
                        tps[q] = F32(LOG2E)
                    if cute.arch.vote_any_sync(anysh):
                        for q in cutlass.range_constexpr(16):
                            dist = cute.math.sqrt(_fmax(d2s[q], F32(1e-12)), fastmath=True)
                            tps[q] = _taper(dist, c1, rdl) * LOG2E
                    for q in cutlass.range_constexpr(16):
                        jq = q // 4
                        v0 = (q // 2) % 2
                        v1 = q % 2
                        e = v0 + 2 * v1 + 4 * (jq + 4 * hh)
                        x2 = d2s[q] * rc1sq
                        pw = cute.math.exp2(
                            ha1 * cute.math.log2(_fmax(x2, F32(1e-30)), fastmath=True),
                            fastmath=True,
                        )
                        base = _fmax(1.0 - pw, F32(0.0))
                        env = cute.math.exp2(
                            b1 * cute.math.log2(base, fastmath=True), fastmath=True
                        )
                        inside = (x2 < 1.0) and (env > 0.0)
                        bias = (m2 * (1.0 - env) - mref2) if inside else bhard
                        bias = bias if vls[q] else bneg
                        tp = tps[q] if inside else F32(0.0)
                        pv = cute.math.exp2(tp * acc_S[e] + bias, fastmath=True)
                        acc_S[e] = pv
                        lsum[v1] = lsum[v1] + pv
                else:
                    for q in cutlass.range_constexpr(16):
                        jq = q // 4
                        v0 = (q // 2) % 2
                        v1 = q % 2
                        e = v0 + 2 * v1 + 4 * (jq + 4 * hh)
                        acc_S[e] = F32(0.0)
            cute.arch.mbarrier_arrive(mbar + 1)
            _split3_flat(
                cute.make_tensor(acc_S.iterator, cute.make_layout(NS)),
                cute.make_tensor(rP0.iterator, cute.make_layout(NS)),
                cute.make_tensor(rP1.iterator, cute.make_layout(NS)),
                cute.make_tensor(rP2.iterator, cute.make_layout(NS)),
                NS,
            )
            cute.arch.mbarrier_wait(mbar + 2, ph)
            for hv in cutlass.range_constexpr(2):
                cute.arch.barrier(barrier_id=1 + wg, number_of_threads=NT)
                warpgroup.fence()
                atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
                atom_pv.set(warpgroup.Field.ACCUMULATE, False)
                for ip in cutlass.range_constexpr(6):
                    pa, pb = PAIRS[ip]
                    for k in cutlass.range_constexpr(BN // 16):
                        cute.gemm(
                            atom_pv,
                            acc_Op,
                            rPs[pa][None, None, k],
                            tOrVts[hv][None, None, k, pb],
                            acc_Op,
                        )
                        atom_pv.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                cute.arch.barrier_arrive(barrier_id=2 - wg, number_of_threads=NT)
                warpgroup.wait_group(0)
                if const_expr(hv == 1):
                    cute.arch.mbarrier_arrive(mbar + 3)
                for u in cutlass.range_constexpr(NO):
                    acc_Os[hv][u] = acc_Os[hv][u] + acc_Op[u]
        if wg == 0:
            cute.arch.barrier(barrier_id=1, number_of_threads=NT)

        if const_expr(NSPL > 1):
            for rs in cutlass.range_constexpr(2):
                lt = lsum[rs]
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
                r = rbase + tScS[2 * rs][0]
                if tidx % 4 == 0:
                    if r < NR:
                        mpl[p, hd, sp, r] = lt
            for hv in cutlass.range_constexpr(2):
                for e2 in cutlass.range_constexpr(NO // 2):
                    e = 2 * e2
                    r = rbase + tOcO[e][0]
                    col = tOcO[e][1] + (DH // 2) * hv
                    if r < NR:
                        o2 = cute.make_rmem_tensor((2,), F32)
                        o2[0] = acc_Os[hv][e]
                        o2[1] = acc_Os[hv][e + 1]
                        cute.autovec_copy(
                            o2, cute.local_tile(mpo[p, hd, sp, r, None], (2,), (col // 2,))
                        )
        else:
            _finish(
                acc_O0, acc_O1, lsum, tScS, tOcO, mhm, mo, mlse, p, h, rbase, NR, m_ref, tidx, NO
            )


@cute.jit
def _finish(
    acc_O0,
    acc_O1,
    lsum,
    tScS,
    tOcO,
    mhm,
    mo,
    mlse,
    p,
    h,
    rbase,
    NR,
    m_ref,
    tidx,
    NO: cutlass.Constexpr,
):
    scl = cute.make_rmem_tensor((2,), F32)
    for rs in cutlass.range_constexpr(2):
        lt = lsum[rs]
        lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
        lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
        r = rbase + tScS[2 * rs][0]
        hmv = F32(0.0)
        if r < NR:
            hmv = mhm[p, r, h]
        anyv = lt > 0.0
        inv = (1.0 / lt) if anyv else F32(0.0)
        scl[rs] = (inv * hmv) if hmv != 0.0 else F32(0.0)
        if tidx % 4 == 0:
            if r < NR:
                lsev = (m_ref + cute.math.log(_fmax(lt, F32(1e-30)))) if anyv else F32(0.0)
                mlse[p, h, r] = (lsev * hmv) if (anyv and hmv != 0.0) else F32(0.0)
    acc_Os = (acc_O0, acc_O1)
    for hv in cutlass.range_constexpr(2):
        for e2 in cutlass.range_constexpr(NO // 2):
            e = 2 * e2
            r = rbase + tOcO[e][0]
            col = tOcO[e][1] + (DH // 2) * hv
            rs = (e // 2) % 2
            if r < NR:
                o2 = cute.make_rmem_tensor((2,), F32)
                o2[0] = acc_Os[hv][e] * scl[rs]
                o2[1] = acc_Os[hv][e + 1] * scl[rs]
                cute.autovec_copy(o2, cute.local_tile(mo[p, r, h, None], (2,), (col // 2,)))


@cute.kernel
def _combine_kernel(
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mhm: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    HL: cutlass.Constexpr,
    NSPL: cutlass.Constexpr,
):
    """(row, dense head): O = sum_s O_s, l = sum_s l_s in split order; o = O hm / l, lse = m_ref + log l (0 when l = 0 or the head is masked)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, hd, p = cute.arch.block_idx()
    h = hd + HL
    NR = mo.shape[1]
    r = bx * 8 + tidx // 32
    d4 = tidx % 32
    m1 = mprm[7]
    m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
    if r < NR:
        lt = F32(0.0)
        acc = cute.make_rmem_tensor((4,), F32)
        acc.fill(0.0)
        for s in cutlass.range_constexpr(NSPL):
            lt = lt + mpl[p, hd, s, r]
            fr = cute.make_rmem_tensor((4,), F32)
            cute.autovec_copy(cute.local_tile(mpo[p, hd, s, r, None], (4,), (d4,)), fr)
            for c in cutlass.range_constexpr(4):
                acc[c] = acc[c] + fr[c]
        hmv = mhm[p, r, h]
        anyv = lt > 0.0
        inv = (1.0 / lt) if anyv else F32(0.0)
        sc = (inv * hmv) if hmv != 0.0 else F32(0.0)
        o4 = cute.make_rmem_tensor((4,), F32)
        for c in cutlass.range_constexpr(4):
            o4[c] = acc[c] * sc
        cute.autovec_copy(o4, cute.local_tile(mo[p, r, h, None], (4,), (d4,)))
        if d4 == 0:
            lsev = (m_ref + cute.math.log(_fmax(lt, F32(1e-30)))) if anyv else F32(0.0)
            mlse[p, h, r] = (lsev * hmv) if (anyv and hmv != 0.0) else F32(0.0)


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mpos: cute.Tensor,
    mam: cute.Tensor,
    msid: cute.Tensor,
    mprm: cute.Tensor,
    mhm: cute.Tensor,
    mrp: cute.Tensor,
    mtc: cute.Tensor,
    mlist: cute.Tensor,
    mcnt: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    scale: F32,
    row0: I32,
    stream: cuda.CUstream,
    HL: cutlass.Constexpr,
    H: cutlass.Constexpr,
    NSPL: cutlass.Constexpr,
    KQ: cutlass.Constexpr,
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
    P = mq.shape[0]
    NR = mq.shape[2]
    TR = (NR + BM - 1) // BM
    _keys_kernel(mpos, mam, msid, mprm, mrp, mtc, mlist, mcnt, row0, NR, KQ).launch(
        grid=(TR * KQ, P, 1), block=(KT, 1, 1), stream=stream
    )
    _dense_tc_kernel(
        mq,
        mk,
        mv,
        mpos,
        mam,
        msid,
        mprm,
        mhm,
        mrp,
        mtc,
        mlist,
        mcnt,
        mo,
        mlse,
        mpo,
        mpl,
        scale,
        row0,
        tiled_mma_qk,
        tiled_mma_pv,
        sQ_layout,
        sK_layout,
        HL,
        NSPL,
        KQ,
    ).launch(grid=(TR * NSPL, H - HL, P), block=(NTH, 1, 1), stream=stream, min_blocks_per_mp=1)
    if const_expr(NSPL > 1):
        _combine_kernel(mpo, mpl, mhm, mprm, mo, mlse, HL, NSPL).launch(
            grid=((NR + 7) // 8, H - HL, P), block=(256, 1, 1), stream=stream
        )


_COMPILED = {}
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


def _ct(t, ld):
    return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=ld)


def _scratch(dev, P, W, TR):
    """Per-call workspace (contents rewritten by every call): key lists (P, W * 128) and counts (P, TR)."""
    return _grow("keys", (P, W * 128), torch.int32, dev), _grow(
        "counts", (P, TR * KQ_MAX), torch.int32, dev
    )


_SMS = {}


def _sm_count(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS.get(key)
    if n is None:
        n = torch.cuda.get_device_properties(key).multi_processor_count
        _SMS[key] = n
    return n


def _split_scratch(dev, P, HD, nspl, NR):
    """Per-call partial-state workspace of the key-split path (contents rewritten by every call)."""
    return _grow("split_o", (P, HD, nspl, NR, DH), torch.float32, dev), _grow(
        "split_l", (P, HD, nspl, NR), torch.float32, dev
    )


def run(
    q,
    k,
    v,
    pos,
    amask,
    sid,
    params,
    head_mask,
    tile_rowptr,
    tile_cols,
    gen_code,
    scale,
    row0,
    o,
    lse,
):
    H = int(q.shape[1])
    HL = H // 2
    HD = H - HL
    P, NR = int(q.shape[0]), int(q.shape[2])
    TR = (NR + BM - 1) // BM
    W = int(tile_cols.shape[1])
    sms = _sm_count(q.device)
    ctas = max(1, TR * HD * P)
    nspl = 1
    if ctas < sms:
        nspl = min(range(1, 17), key=lambda n: ((ctas * n + sms - 1) // sms) / n * (1.0 + 0.03 * n))
    mlist, mcnt = _scratch(q.device, P, W, TR)
    mpo, mpl = _split_scratch(q.device, P, HD, nspl, NR)
    args = (
        _ct(q, 3),
        _ct(k, 3),
        _ct(v, 3),
        _ct(pos, 2),
        _ct(amask, 1),
        _ct(sid, 1),
        _ct(params, 0),
        _ct(head_mask, 2),
        _ct(tile_rowptr, 1),
        _ct(tile_cols, 1),
        _ct(mlist, 1),
        _ct(mcnt, 1),
        _ct(o, 3),
        _ct(lse, 2),
        _ct(mpo, 4),
        _ct(mpl, 3),
    )
    scal = (F32(float(scale)), I32(int(row0)))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    kq = max(1, min(KQ_MAX, sms // max(1, TR * P)))
    key = (HL, H, nspl, kq)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, *scal, stream, HL, H, nspl, kq)
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
