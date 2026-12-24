# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term GEMM phases, PERSISTENT 128 x 256 engine with the epilogue overlapped on the next tile's mainloop."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
import wide_tile as _x3w
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from three_term_split import gate_blocks, split_row_p2


@cute.jit
def _mwait(ptr, phase):
    while not cute.arch.mbarrier_try_wait(ptr, phase):
        pass


F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
U32 = cutlass.Uint32

DH = 128
KW = 64
BN = 256
CH = 8
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
NTHR = 32 * 12
KA = 32
A_ST = 128 * KA * 4
W_ST = BN * KW * 2
W_HALF = 128 * KW * 2
W_Q = 64 * KW * 2
BOX = 32 * 32 * 4
A_COL = 256
TERMS = (2, 1, 0)
REG_SPLIT = 216
REG_OTHER = 72


def _f32_layout(nst: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (128, KA, nst), (0, 1, 2))


def _f32_rows(rows: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (rows, 32), (0, 1))


@cute.jit
def _store_box(
    v32: cute.Tensor,
    cnt: cute.Tensor,
    stg0,
    lane,
    tma: cute.CopyAtom,
    mT: cute.Tensor,
    st_layout: cute.ComposedLayout,
    rb,
    cb,
    NSTG: cutlass.Constexpr,
):
    """Stage this warp's 32 x 32 box (thread = row ``lane``, 32 values) and TMA-store it at box (rb, cb)."""
    b = cnt[0] % NSTG
    if cnt[0] >= NSTG:
        cute.arch.cp_async_bulk_wait_group(NSTG - 1, read=True)
    cute.arch.sync_warp()
    sb_addr = stg0 + b * BOX
    for j in cutlass.range_constexpr(8):
        lp = cute.make_ptr(
            F32,
            sb_addr + lane * 128 + (((lane % 8) ^ j) * 16),
            cute.AddressSpace.smem,
            assumed_align=16,
        )
        cute.autovec_copy(
            cute.local_tile(v32, (4,), (j,)), cute.make_tensor(lp, cute.make_layout(4))
        )
    cute.arch.fence_view_async_shared()
    cute.arch.sync_warp()
    sb = cute.make_tensor(
        cute.recast_ptr(
            cute.make_ptr(cutlass.Uint8, sb_addr, cute.AddressSpace.smem, assumed_align=1024),
            st_layout.inner,
            dtype=F32,
        ),
        st_layout.outer,
    )
    gT = cute.local_tile(mT, (32, 32), (rb, cb))
    ts, tg = cpasync.tma_partition(
        tma, 0, cute.make_layout(1), cute.group_modes(sb, 0, 2), cute.group_modes(gT, 0, 2)
    )
    cute.copy(tma, ts, tg)
    cute.arch.cp_async_bulk_commit_group()
    cnt[0] = cnt[0] + 1


@cute.jit
def _epilogue(
    racc: cute.Tensor,
    v32: cute.Tensor,
    cnt: cute.Tensor,
    stg0,
    gbase,
    lane,
    wi,
    mt,
    nb,
    Mrows,
    flags,
    hq,
    gwb,
    eps: F32,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    st_layout: cute.ComposedLayout,
    NSTG: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HB: cutlass.Constexpr,
):
    half = wi // 4
    r0 = mt * 128 + 32 * (wi % 4)
    if r0 < Mrows:
        rb = mt * 4 + (wi % 4)
        do_save = (flags >> 1) & 1
        if cutlass.const_expr(MODE == 2):
            if do_save == 1:
                for c in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(32):
                        v32[i] = racc[i % 16, 2 * c + i // 16]
                    cb = nb * 8 + (c // 2) * 4 + half * 2 + (c % 2)
                    _store_box(v32, cnt, stg0, lane, tma_s, mTS, st_layout, rb, cb, NSTG)
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(32):
                    gt = racc[i % 16, 2 * c + i // 16]
                    v32[i] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * racc[i % 16, 4 + 2 * c + i // 16]
                    )
                _store_box(
                    v32, cnt, stg0, lane, tma_y, mTY, st_layout, rb, nb * 4 + half * 2 + c, NSTG
                )
        elif cutlass.const_expr(MODE == 1):
            blk = 2 * nb + half
            nflag = I32(0)
            goff = I32(0)
            if blk < hq:
                nflag = I32(1)
            if (blk >= hq + gwb) and (blk < 2 * hq + gwb):
                nflag = I32(1)
                goff = I32(DH)
            ycol = blk
            if (flags & 1) == 1:
                if blk >= hq:
                    ycol = ycol + hq
                if blk >= 2 * hq + gwb:
                    ycol = ycol + hq
                if blk >= 3 * hq + gwb:
                    ycol = ycol + hq
            if nflag == 1:
                if do_save == 1:
                    scol = blk
                    if blk >= hq:
                        scol = blk - gwb
                    for c in cutlass.range_constexpr(4):
                        for i in cutlass.range_constexpr(32):
                            v32[i] = racc[i % 16, 2 * c + i // 16]
                        _store_box(
                            v32, cnt, stg0, lane, tma_s, mTS, st_layout, rb, scol * 4 + c, NSTG
                        )
                rfl = cute.make_tensor(racc.iterator, cute.make_layout(16 * CH))
                sq = cute.make_rmem_tensor(cute.make_layout(4), F32)
                sq.fill(0.0)
                for j4 in cutlass.range_constexpr(4 * CH):
                    r4 = cute.local_tile(rfl, (4,), (j4,)).load()
                    sq.store(sq.load() + r4 * r4)
                ss = (sq[0] + sq[1]) + (sq[2] + sq[3])
                rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                for c in cutlass.range_constexpr(4):
                    gv = cute.make_rmem_tensor(cute.make_layout(32), F32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.make_ptr(
                                F32,
                                gbase + (goff + 32 * c) * 4,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(32),
                        ),
                        gv,
                    )
                    gv.store(gv.load() * rs)
                    v32.store(cute.local_tile(rfl, (32,), (c,)).load() * gv.load())
                    _store_box(v32, cnt, stg0, lane, tma_y, mTY, st_layout, rb, ycol * 4 + c, NSTG)
            else:
                for c in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(32):
                        v32[i] = racc[i % 16, 2 * c + i // 16]
                    _store_box(v32, cnt, stg0, lane, tma_y, mTY, st_layout, rb, ycol * 4 + c, NSTG)
        else:
            for c in cutlass.range_constexpr(HB // 32):
                for i in cutlass.range_constexpr(32):
                    v32[i] = racc[i % 16, 2 * c + i // 16]
                _store_box(
                    v32,
                    cnt,
                    stg0,
                    lane,
                    tma_y,
                    mTY,
                    st_layout,
                    rb,
                    nb * (HB // 16) + half * (HB // 32) + c,
                    NSTG,
                )


@cute.jit
def _promote(
    racc: cute.Tensor,
    vt: cute.Tensor,
    tld: cute.TiledCopy,
    tsrc: cute.Tensor,
    mb,
    ACC_FULL,
    ACC_EMPTY,
    gp,
    plive,
    half,
    lane,
    ASSIGN: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HB: cutlass.Constexpr,
    SC: cutlass.Constexpr,
):
    """Fold ``SC`` x one TMEM partial (slot ``half``; the mirrored chain's 2 X1 / -X2, exact scalings) into the fp32 register accumulator (``ASSIGN``: first partial of a tile)."""
    _mwait(mb + ACC_FULL + half, gp % 2)
    if plive:
        for ch in cutlass.range_constexpr(HB // 16):
            cute.copy(tld, tsrc[None, None, half * (HB // 16) + ch], vt)
            vtf = cute.make_tensor(vt.iterator, cute.make_layout(cute.size(vt)))
            if cutlass.const_expr(ASSIGN):
                racc[None, ch].store(vtf.load() * F32(SC))
            else:
                racc[None, ch].store(racc[None, ch].load() + vtf.load() * F32(SC))
        cute.arch.fence_view_async_tmem_load()
    cute.arch.sync_warp()
    if lane == 0:
        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half)


@cute.jit
def _load_w64(
    tma: cute.CopyAtom,
    mT: cute.Tensor,
    thr64,
    region,
    uW64_layout: cute.ComposedLayout,
    bar,
    kk,
    nbt,
    sw,
    hs,
    SW: cutlass.Constexpr,
):
    """gate_up: four 64-row weight boxes per unit; TMEM half hh gets gate rows hh*64.. and the matching up rows."""
    for q in cutlass.range_constexpr(4):
        if hs < 0 or hs == q // 2:
            rq = 2 * (q % 2) + q // 2
            dst = cute.make_tensor(
                cute.recast_ptr(
                    region + (q // 2) * SW * W_HALF + sw * W_HALF + (q % 2) * W_Q,
                    uW64_layout.inner,
                    dtype=BF16,
                ),
                uW64_layout.outer,
            )
            ws, wg = cpasync.tma_partition(
                tma,
                0,
                cute.make_layout(1),
                cute.group_modes(dst, 0, 3),
                cute.group_modes(
                    thr64.partition_B(cute.local_tile(mT, (64, KW), (4 * nbt + rq, None))), 0, 3
                ),
            )
            cute.copy(tma, wg[None, kk], ws, tma_bar_ptr=bar)


@cute.jit
def _load_w128(
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    thr0,
    w_t0: cute.Tensor,
    w_t1: cute.Tensor,
    bar,
    ku,
    nu1,
    nbt,
    sw,
    hs,
    HB: cutlass.Constexpr,
):
    """Two 128-row weight boxes per unit (TMEM half 0 / 1); ``hs`` >= 0: a half tile, only box ``hs``."""
    if ku < nu1:
        if hs != 1:
            ws0, wg0 = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t0, 0, 3),
                cute.group_modes(
                    thr0.partition_B(cute.local_tile(mTW, (HB, KW), (2 * nbt, None))), 0, 3
                ),
            )
            cute.copy(tma_w, wg0[None, ku], ws0[None, sw], tma_bar_ptr=bar)
        if hs != 0:
            ws1, wg1 = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t1, 0, 3),
                cute.group_modes(
                    thr0.partition_B(cute.local_tile(mTW, (HB, KW), (2 * nbt + 1, None))), 0, 3
                ),
            )
            cute.copy(tma_w, wg1[None, ku], ws1[None, sw], tma_bar_ptr=bar)
    else:
        if hs != 1:
            vs0, vg0 = cpasync.tma_partition(
                tma_v,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t0, 0, 3),
                cute.group_modes(
                    thr0.partition_B(cute.local_tile(mTV, (HB, KW), (2 * nbt, None))), 0, 3
                ),
            )
            cute.copy(tma_v, vg0[None, ku - nu1], vs0[None, sw], tma_bar_ptr=bar)
        if hs != 0:
            vs1, vg1 = cpasync.tma_partition(
                tma_v,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t1, 0, 3),
                cute.group_modes(
                    thr0.partition_B(cute.local_tile(mTV, (HB, KW), (2 * nbt + 1, None))), 0, 3
                ),
            )
            cute.copy(tma_v, vg1[None, ku - nu1], vs1[None, sw], tma_bar_ptr=bar)


@cute.kernel
def x3p_kernel(
    tiled_mma: cute.TiledMma,
    tiled_mma_w: cute.TiledMma,
    tiled_mma64: cute.TiledMma,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_a2: cute.CopyAtom,
    mTA2: cute.Tensor,
    tma_g: cute.CopyAtom,
    mTG: cute.Tensor,
    tma_y: cute.CopyAtom,
    mTY: cute.Tensor,
    tma_s: cute.CopyAtom,
    mTS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mYr: cute.Tensor,
    mRs: cute.Tensor,
    uW128_layout: cute.ComposedLayout,
    uW64_layout: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    fA_layout: cute.ComposedLayout,
    st_layout: cute.ComposedLayout,
    Mrows: I32,
    nu1: I32,
    nu: I32,
    ntiles: I32,
    NT: I32,
    G: I32,
    flags: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    Rf: I32,
    NH: I32,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    NSTG: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HALF: cutlass.Constexpr,
    KSPLIT: cutlass.Constexpr,
    HB: cutlass.Constexpr,
    DZ: cutlass.Constexpr,
    FUSE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    WST = 4 * HB * KW
    WH = 2 * HB * KW
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bid, _, _ = cute.arch.block_idx()
    T = (ntiles - bid + G - 1) // G
    tx = Rf * G + bid // 2
    hmt = tx // NT
    hnb = tx - hmt * NT
    hsel = bid % 2
    if cutlass.const_expr(HALF):
        T = Rf
        if bid < NH:
            T = Rf + 1
    total = T * nu
    nus = nu
    koffc = I32(0)
    if cutlass.const_expr(KSPLIT):
        nu0 = (nu + 1) // 2
        nus = nu0
        if hsel == 1:
            nus = nu - nu0
            koffc = nu0
        T = Rf
        total = Rf * nu
        if bid < NH:
            T = Rf + 1
            total = Rf * nu + nus
    GQ = G // NT
    GR = G - GQ * NT

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(SW * WST + SA * A_ST + NCW * NSTG * BOX, byte_alignment=1024)
    s_g = smem.allocate_tensor(F32, cute.make_layout(2 * DH), byte_alignment=16)
    NBAR = 2 * SW + 4 + 4 + 2 * SA
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    gsb = I32(0)
    if cutlass.const_expr(FUSE):
        s_gs = smem.allocate_tensor(
            F32, cute.make_layout((1, KA, SA), stride=(KA, 1, KA)), byte_alignment=128
        )
        gsb = s_gs.iterator.toint()
    W_FULL = 0
    W_EMPTY = SW
    A_FULL = 2 * SW
    A_EMPTY = 2 * SW + 2
    ACC_FULL = 2 * SW + 4
    ACC_EMPTY = ACC_FULL + 2
    F_FULL = ACC_EMPTY + 2
    F_EMPTY = F_FULL + SA
    mb = s_mb.iterator
    fA = cute.make_tensor(
        cute.recast_ptr(region + SW * WST, fA_layout.inner, dtype=F32), fA_layout.outer
    )
    w_t0 = cute.make_tensor(
        cute.recast_ptr(region, uW128_layout.inner, dtype=BF16), uW128_layout.outer
    )
    w_t1 = cute.make_tensor(
        cute.recast_ptr(region + SW * WH, uW128_layout.inner, dtype=BF16), uW128_layout.outer
    )

    if wi == WARP_W:
        cpasync.prefetch_descriptor(tma_w)
        cpasync.prefetch_descriptor(tma_v)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SW):
                cute.arch.mbarrier_init(mb + W_FULL + i, 1)
                cute.arch.mbarrier_init(mb + W_EMPTY + i, 1)
        cute.arch.mbarrier_init_fence()
        thr0e = tiled_mma.get_slice(0)
        pro = I32(SW)
        if pro > total:
            pro = total
        for g in cutlass.range(pro):
            ti = g // nu
            ku = g - ti * nu
            nbt = (bid + ti * G) % NT
            if cutlass.const_expr(KSPLIT):
                if ti == Rf:
                    nbt = hnb
                    ku = ku + koffc
            hs = -1
            nbytes = WST
            if cutlass.const_expr(HALF):
                hs = I32(-1)
                nbytes = I32(WST)
                if ti == Rf:
                    nbt = hnb
                    hs = hsel
                    nbytes = I32(WH)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + g, nbytes)
            if cutlass.const_expr(MODE == 2):
                _load_w64(
                    tma_w,
                    mTW,
                    tiled_mma64.get_slice(0),
                    region,
                    uW64_layout,
                    mb + W_FULL + g,
                    ku,
                    nbt,
                    g,
                    hs,
                    SW,
                )
            else:
                _load_w128(
                    tma_w,
                    mTW,
                    tma_v,
                    mTV,
                    thr0e,
                    w_t0,
                    w_t1,
                    mb + W_FULL + g,
                    ku,
                    nu1,
                    nbt,
                    g,
                    hs,
                    HB,
                )
    if wi == WARP_A:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_a2)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(mb + F_FULL + i, 1)
                cute.arch.mbarrier_init(mb + F_EMPTY + i, NCW // 2)
        cute.arch.mbarrier_init_fence()
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + A_FULL + i, NCW)
            cute.arch.mbarrier_init(mb + A_EMPTY + i, 1)
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, NCW // 2)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()

    if wi >= NCW:
        cute.arch.setmaxregister_decrease(REG_OTHER)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if wi == WARP_W:
            thr0 = tiled_mma.get_slice(0)
            pro = I32(SW)
            if pro > total:
                pro = total
            cw = cute.make_rmem_tensor(cute.make_layout(8), I32)
            ti0 = pro // nu
            cw[0] = pro - ti0 * nu
            cw[1] = (bid + ti0 * G) % NT
            cw[2] = pro % SW
            cw[3] = (pro // SW) % 2
            cw[4] = ti0
            cw[5] = -1
            cw[6] = nu
            cw[7] = 0
            if cutlass.const_expr(HALF):
                if ti0 == Rf:
                    cw[1] = hnb
                    cw[5] = hsel
            if cutlass.const_expr(KSPLIT):
                if ti0 == Rf:
                    cw[1] = hnb
                    cw[6] = nus
                    cw[7] = koffc
            for g in cutlass.range(pro, total):
                ku = cw[0]
                nbt = cw[1]
                sw = cw[2]
                kabs = ku
                nucur = nu
                if cutlass.const_expr(KSPLIT):
                    kabs = ku + cw[7]
                    nucur = cw[6]
                hs = -1
                nbytes = WST
                if cutlass.const_expr(HALF):
                    hs = cw[5]
                    nbytes = I32(WST)
                    if hs >= 0:
                        nbytes = I32(WH)
                _mwait(mb + W_EMPTY + sw, 1 - cw[3])
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, nbytes)
                if cutlass.const_expr(MODE == 2):
                    _load_w64(
                        tma_w,
                        mTW,
                        tiled_mma64.get_slice(0),
                        region,
                        uW64_layout,
                        mb + W_FULL + sw,
                        kabs,
                        nbt,
                        sw,
                        hs,
                        SW,
                    )
                else:
                    _load_w128(
                        tma_w,
                        mTW,
                        tma_v,
                        mTV,
                        thr0,
                        w_t0,
                        w_t1,
                        mb + W_FULL + sw,
                        kabs,
                        nu1,
                        nbt,
                        sw,
                        hs,
                        HB,
                    )
                cw[0] = ku + 1
                if ku + 1 == nucur:
                    cw[0] = 0
                    nb2 = nbt + GR
                    if nb2 >= NT:
                        nb2 = nb2 - NT
                    cw[1] = nb2
                    if cutlass.const_expr(HALF):
                        cw[4] = cw[4] + 1
                        if cw[4] == Rf:
                            cw[1] = hnb
                            cw[5] = hsel
                    if cutlass.const_expr(KSPLIT):
                        cw[4] = cw[4] + 1
                        if cw[4] == Rf:
                            cw[1] = hnb
                            cw[6] = nus
                            cw[7] = koffc
                cw[2] = sw + 1
                if sw + 1 == SW:
                    cw[2] = 0
                    cw[3] = 1 - cw[3]
        elif wi == WARP_A:
            ca = cute.make_rmem_tensor(cute.make_layout(6), I32)
            ca[0] = 0
            ca[1] = bid // NT
            ca[2] = bid % NT
            ca[3] = 0
            ca[4] = nu
            ca[5] = 0
            for j in cutlass.range(2 * total):
                u = ca[0]
                mtt = ca[1]
                kc = 2 * u + (j % 2)
                nucur = nu
                if cutlass.const_expr(KSPLIT):
                    kc = 2 * (u + ca[5]) + (j % 2)
                    nucur = ca[4]
                sf = j % SA
                if j >= SA:
                    _mwait(mb + F_EMPTY + sf, ((j // SA) - 1) % 2)
                with cute.arch.elect_one():
                    if cutlass.const_expr(FUSE):
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, A_ST + KA * 4)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, A_ST)
                if kc < 2 * nu1:
                    gA = cute.local_tile(mTA, (128, KA), (mtt, None))
                    tAs, tAg = cpasync.tma_partition(
                        tma_a,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(fA[None, None, sf], 0, 2),
                        cute.group_modes(gA[None, None, kc], 0, 2),
                    )
                    cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + sf)
                    if cutlass.const_expr(FUSE):
                        gG = cute.local_tile(mTG, (1, KA), (kc, 0))
                        tGs, tGg = cpasync.tma_partition(
                            tma_g,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(s_gs[None, None, sf], 0, 2),
                            cute.group_modes(gG, 0, 2),
                        )
                        cute.copy(tma_g, tGg, tGs, tma_bar_ptr=mb + F_FULL + sf)
                else:
                    gA2 = cute.local_tile(mTA2, (128, KA), (mtt, None))
                    tAs2, tAg2 = cpasync.tma_partition(
                        tma_a2,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(fA[None, None, sf], 0, 2),
                        cute.group_modes(gA2[None, None, kc - 2 * nu1], 0, 2),
                    )
                    cute.copy(tma_a2, tAg2, tAs2, tma_bar_ptr=mb + F_FULL + sf)
                if (j % 2) == 1:
                    ca[0] = u + 1
                    if u + 1 == nucur:
                        ca[0] = 0
                        nb2 = ca[2] + GR
                        mt2 = mtt + GQ
                        if nb2 >= NT:
                            nb2 = nb2 - NT
                            mt2 = mt2 + 1
                        ca[1] = mt2
                        ca[2] = nb2
                        if cutlass.const_expr(HALF):
                            ca[3] = ca[3] + 1
                            if ca[3] == Rf:
                                ca[1] = hmt
                                ca[2] = hnb
                        if cutlass.const_expr(KSPLIT):
                            ca[3] = ca[3] + 1
                            if ca[3] == Rf:
                                ca[1] = hmt
                                ca[2] = hnb
                                ca[4] = nus
                                ca[5] = koffc
        elif wi == WARP_MMA:
            acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, HB)))
            uW0 = tiled_mma.make_fragment_B(w_t0)
            uW1 = tiled_mma.make_fragment_B(w_t1)
            fA_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
            cm = cute.make_rmem_tensor(cute.make_layout(4), I32)
            cm[0] = 0
            cm[1] = 0
            cm[2] = 0
            cm[3] = nu
            for g in cutlass.range(total):
                u = cm[0]
                sw = g % SW
                _mwait(mb + W_FULL + sw, (g // SW) % 2)
                sa = g % 2
                _mwait(mb + A_FULL + sa, (g // 2) % 2)
                tA = []
                for p in cutlass.range_constexpr(3):
                    tA.append(  # noqa: PERF401
                        cute.make_tensor(
                            cute.recast_ptr(
                                tmem_ptr + (A_COL + sa * 96 + p * 32),  # noqa: PERF401
                                dtype=fA_fake.element_type,
                            ),
                            fA_fake.layout,
                        )
                    )
                nucur = nu
                if cutlass.const_expr(KSPLIT):
                    nucur = cm[3]
                gp = cm[1]
                hs = -1
                if cutlass.const_expr(HALF):
                    hs = I32(-1)
                    if cm[2] == Rf:
                        hs = hsel
                for leg in cutlass.range_constexpr(2):
                    for hh in cutlass.range_constexpr(2):
                        if gp >= 1:
                            _mwait(mb + ACC_EMPTY + hh, (gp - 1) % 2)
                        acc = cute.make_tensor(tmem_ptr + hh * HB, acc_fake.layout)
                        if hs < 0 or hs == hh:
                            if cutlass.const_expr(hh == 0):
                                if cutlass.const_expr(leg == 0):
                                    for t in cutlass.range_constexpr(3):
                                        for kb in cutlass.range_constexpr(KW // 16):
                                            if cutlass.const_expr(t != 0 or kb < KW // 16 - 1):
                                                tiled_mma.set(
                                                    tcgen05.Field.ACCUMULATE,
                                                    not (kb == 0 and t == 0),
                                                )
                                                cute.gemm(
                                                    tiled_mma,
                                                    acc,
                                                    tA[2 - t][None, None, kb, 0],
                                                    uW0[None, None, kb, sw],
                                                    acc,
                                                )
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    tiled_mma.set(tcgen05.Field.NEGATE_B, True)
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tA[2][None, None, KW // 16 - 1, 0],
                                        uW0[None, None, KW // 16 - 1, sw],
                                        acc,
                                    )
                                    for kq in cutlass.range_constexpr(KW // 16):
                                        cute.gemm(
                                            tiled_mma,
                                            acc,
                                            tA[0][None, None, KW // 16 - 1 - kq, 0],
                                            uW0[None, None, KW // 16 - 1 - kq, sw],
                                            acc,
                                        )
                                    tiled_mma.set(tcgen05.Field.NEGATE_B, False)
                            else:
                                if cutlass.const_expr(leg == 0):
                                    for t in cutlass.range_constexpr(3):
                                        for kb in cutlass.range_constexpr(KW // 16):
                                            if cutlass.const_expr(t != 0 or kb < KW // 16 - 1):
                                                tiled_mma.set(
                                                    tcgen05.Field.ACCUMULATE,
                                                    not (kb == 0 and t == 0),
                                                )
                                                cute.gemm(
                                                    tiled_mma,
                                                    acc,
                                                    tA[2 - t][None, None, kb, 0],
                                                    uW1[None, None, kb, sw],
                                                    acc,
                                                )
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    tiled_mma.set(tcgen05.Field.NEGATE_B, True)
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tA[2][None, None, KW // 16 - 1, 0],
                                        uW1[None, None, KW // 16 - 1, sw],
                                        acc,
                                    )
                                    for kq in cutlass.range_constexpr(KW // 16):
                                        cute.gemm(
                                            tiled_mma,
                                            acc,
                                            tA[0][None, None, KW // 16 - 1 - kq, 0],
                                            uW1[None, None, KW // 16 - 1 - kq, sw],
                                            acc,
                                        )
                                    tiled_mma.set(tcgen05.Field.NEGATE_B, False)
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + ACC_FULL + hh)
                    gp = gp + 1
                with cute.arch.elect_one():
                    tcgen05.commit(mb + W_EMPTY + sw)
                    tcgen05.commit(mb + A_EMPTY + sa)
                cm[1] = gp
                cm[0] = u + 1
                if u + 1 == nucur:
                    cm[0] = 0
                    if cutlass.const_expr(HALF):
                        cm[2] = cm[2] + 1
                    if cutlass.const_expr(KSPLIT):
                        cm[2] = cm[2] + 1
                        if cm[2] == Rf:
                            cm[3] = nus
        if cutlass.const_expr(KSPLIT):
            if bid < NH:
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
    else:
        cute.arch.setmaxregister_increase(REG_SPLIT)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        acc_w = tiled_mma_w.make_fragment_C(tiled_mma_w.partition_shape_C((128, 2 * HB)))
        tAcc0 = cute.make_tensor(tmem_ptr, acc_w.layout)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), 16),)
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        tiler4 = ((cute.size(tAcc0, mode=[0, 0]), 4),)
        st4_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x4), F32)
        tst4 = tcgen05.make_tmem_copy(st4_atom, cute.zipped_divide(tAcc0, tiler4)[None, 0])
        thr_st4 = tst4.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma_w.get_slice(0).partition_C(cute.make_identity_tensor((128, 2 * HB))),
            epi_tiler,
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        cC_4 = cute.zipped_divide(
            tiled_mma_w.get_slice(0).partition_C(cute.make_identity_tensor((128, 2 * HB))), tiler4
        )
        tSt4_c = thr_st4.partition_S(cC_4)
        half = wi // 4
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), HB // 16), F32)
        racc.fill(0.0)
        v32 = cute.make_rmem_tensor(cute.make_layout(32), F32)
        st = cute.make_rmem_tensor(cute.make_layout(4), I32)
        st.fill(0)
        cnt = cute.make_rmem_tensor(cute.make_layout(1), I32)
        cnt.fill(0)
        gbase = s_g.iterator.toint()
        if cutlass.const_expr(MODE == 1):
            if tid < DH:
                s_g[tid] = mGq[tid]
            else:
                s_g[tid] = mGk[tid - DH]
            cute.arch.barrier(barrier_id=1, number_of_threads=NCW * 32)
        stg0 = (region + SW * WST + SA * A_ST).toint() + wi * (NSTG * BOX)

        x8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        r8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        xa = cute.make_rmem_tensor(cute.make_layout(4), F32)
        xb = cute.make_rmem_tensor(cute.make_layout(4), F32)
        tu = cute.make_rmem_tensor(cute.make_layout(4), U32)
        tv = cute.make_rmem_tensor(cute.make_layout(4), U32)
        wsrc = tSt4_c[None, None, 0]
        ph = cute.make_rmem_tensor(wsrc.shape, F32)
        pm = cute.make_rmem_tensor(wsrc.shape, F32)
        pl = cute.make_rmem_tensor(wsrc.shape, F32)
        row = tLd_c[None, None, 0][0][0]
        fbase0 = cute.recast_ptr(region + SW * WST, dtype=F32).toint()
        cs = cute.make_rmem_tensor(cute.make_layout(14), I32)
        cs[0] = 0
        cs[1] = bid // NT
        cs[2] = bid % NT
        cs[3] = 0
        cs[4] = 0
        cs[5] = 0
        cs[6] = 0
        cs[7] = 0
        cs[8] = 0
        cs[9] = -1
        cs[10] = -1
        cs[11] = nu
        cs[12] = nu
        st[3] = -1
        ps = cute.make_rmem_tensor(cute.make_layout(1), F32)
        ps.fill(0.0)
        for g in cutlass.range(total + 1):
            if g < total:
                u = cs[0]
                mtt = cs[1]
                if cutlass.const_expr(FUSE):
                    if u == 0:
                        grow = mtt * 128 + row
                        ps[0] = F32(0.0)
                        if grow < Mrows:
                            ps[0] = mRs[grow]
                sa = g % 2
                j = 2 * g + half
                sf = j % SA
                _mwait(mb + F_FULL + sf, (j // SA) % 2)
                if g >= 2:
                    _mwait(mb + A_EMPTY + sa, ((g // 2) - 1) % 2)
                if (mtt * 128 + 32 * (wi % 4)) < Mrows:
                    dh = thr_st4.partition_D(
                        cute.zipped_divide(
                            cute.make_tensor(tmem_ptr + (A_COL + sa * 96), acc_w.layout), tiler4
                        )
                    )
                    dm = thr_st4.partition_D(
                        cute.zipped_divide(
                            cute.make_tensor(tmem_ptr + (A_COL + sa * 96 + 32), acc_w.layout),
                            tiler4,
                        )
                    )
                    dl = thr_st4.partition_D(
                        cute.zipped_divide(
                            cute.make_tensor(tmem_ptr + (A_COL + sa * 96 + 64), acc_w.layout),
                            tiler4,
                        )
                    )
                    gsrc = x8
                    if cutlass.const_expr(FUSE):
                        gsrc = cute.make_tensor(
                            cute.make_ptr(
                                F32, gsb + sf * (KA * 4), cute.AddressSpace.smem, assumed_align=16
                            ),
                            cute.make_layout(KA),
                        )
                    split_row_p2(
                        fbase0 + sf * A_ST,
                        row,
                        x8,
                        xa,
                        xb,
                        r8,
                        tu,
                        tv,
                        ph,
                        pm,
                        pl,
                        tst4,
                        dh,
                        dm,
                        dl,
                        half,
                        ps[0],
                        gsrc,
                        FUSE,
                        True,
                    )
                    cute.arch.fence_view_async_tmem_store()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + sf)
                    cute.arch.mbarrier_arrive(mb + A_FULL + sa)
            if g >= 1:
                if cs[7] == 1:
                    if cutlass.const_expr(HALF):
                        if st[3] < 0 or st[3] == half:
                            _epilogue(
                                racc,
                                v32,
                                cnt,
                                stg0,
                                gbase,
                                lane,
                                wi,
                                st[1],
                                st[2],
                                Mrows,
                                flags,
                                hq,
                                gwb,
                                eps,
                                tma_y,
                                mTY,
                                tma_s,
                                mTS,
                                st_layout,
                                NSTG,
                                MODE,
                                HB,
                            )
                    else:
                        _epilogue(
                            racc,
                            v32,
                            cnt,
                            stg0,
                            gbase,
                            lane,
                            wi,
                            st[1],
                            st[2],
                            Mrows,
                            flags,
                            hq,
                            gwb,
                            eps,
                            tma_y,
                            mTY,
                            tma_s,
                            mTS,
                            st_layout,
                            NSTG,
                            MODE,
                            HB,
                        )
                    cs[7] = 0
                up = cs[3]
                nup = nu
                if cutlass.const_expr(KSPLIT):
                    nup = cs[12]
                if True:
                    gp = cs[6]
                    plive = (cs[4] * 128 + 32 * (wi % 4)) < Mrows
                    if cutlass.const_expr(HALF):
                        plive = ((cs[4] * 128 + 32 * (wi % 4)) < Mrows) and (
                            cs[10] < 0 or cs[10] == half
                        )
                    tsrc = thr_ld.partition_S(
                        cute.zipped_divide(cute.make_tensor(tmem_ptr, acc_w.layout), epi_tiler)
                    )
                    if up == 0:
                        _promote(
                            racc,
                            vt,
                            tld,
                            tsrc,
                            mb,
                            ACC_FULL,
                            ACC_EMPTY,
                            gp,
                            plive,
                            half,
                            lane,
                            True,
                            MODE,
                            HB,
                            2.0,
                        )
                    else:
                        _promote(
                            racc,
                            vt,
                            tld,
                            tsrc,
                            mb,
                            ACC_FULL,
                            ACC_EMPTY,
                            gp,
                            plive,
                            half,
                            lane,
                            False,
                            MODE,
                            HB,
                            2.0,
                        )
                    _promote(
                        racc,
                        vt,
                        tld,
                        tsrc,
                        mb,
                        ACC_FULL,
                        ACC_EMPTY,
                        gp + 1,
                        plive,
                        half,
                        lane,
                        False,
                        MODE,
                        HB,
                        -1.0,
                    )
                    cs[6] = gp + 2
                    if up == nup - 1:
                        cs[7] = 1
                        st[1] = cs[4]
                        st[2] = cs[5]
                        if cutlass.const_expr(HALF):
                            st[3] = cs[10]
            if g < total:
                u = cs[0]
                mtt = cs[1]
                cs[3] = u
                cs[4] = mtt
                cs[5] = cs[2]
                if cutlass.const_expr(HALF):
                    cs[10] = cs[9]
                nug = nu
                if cutlass.const_expr(KSPLIT):
                    cs[12] = cs[11]
                    nug = cs[11]
                cs[0] = u + 1
                if u + 1 == nug:
                    cs[0] = 0
                    nb2 = cs[2] + GR
                    mt2 = mtt + GQ
                    if nb2 >= NT:
                        nb2 = nb2 - NT
                        mt2 = mt2 + 1
                    cs[1] = mt2
                    cs[2] = nb2
                    if cutlass.const_expr(HALF):
                        cs[8] = cs[8] + 1
                        if cs[8] == Rf:
                            cs[1] = hmt
                            cs[2] = hnb
                            cs[9] = hsel
                    if cutlass.const_expr(KSPLIT):
                        cs[8] = cs[8] + 1
                        if cs[8] == Rf:
                            cs[1] = hmt
                            cs[2] = hnb
                            cs[11] = nus
        if cutlass.const_expr(KSPLIT):
            if bid < NH:
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                xbase = (region + SW * WST).toint() + (wi % 4) * A_ST
                xv = cute.make_rmem_tensor(cute.make_layout(4), F32)
                if half != hsel:
                    for ch in cutlass.range_constexpr(HB // 16):
                        for e4 in cutlass.range_constexpr(4):
                            xp = cute.make_ptr(
                                F32,
                                xbase + lane * 512 + (((ch * 4 + e4) ^ lane) % 32) * 16,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            )
                            for i in cutlass.range_constexpr(4):
                                xv[i] = racc[4 * e4 + i, ch]
                            cute.autovec_copy(
                                xv,
                                cute.make_tensor(
                                    cute.arch.map_dsmem_ptr(xp, 1 - hsel), cute.make_layout(4)
                                ),
                            )
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if half == hsel:
                    for ch in cutlass.range_constexpr(HB // 16):
                        for e4 in cutlass.range_constexpr(4):
                            xp = cute.make_ptr(
                                F32,
                                xbase + lane * 512 + (((ch * 4 + e4) ^ lane) % 32) * 16,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            )
                            cute.autovec_copy(cute.make_tensor(xp, cute.make_layout(4)), xv)
                            for i in cutlass.range_constexpr(4):
                                racc[4 * e4 + i, ch] = racc[4 * e4 + i, ch] + xv[i]
        if cs[7] == 1:
            if cutlass.const_expr(HALF):
                if st[3] < 0 or st[3] == half:
                    _epilogue(
                        racc,
                        v32,
                        cnt,
                        stg0,
                        gbase,
                        lane,
                        wi,
                        st[1],
                        st[2],
                        Mrows,
                        flags,
                        hq,
                        gwb,
                        eps,
                        tma_y,
                        mTY,
                        tma_s,
                        mTS,
                        st_layout,
                        NSTG,
                        MODE,
                        HB,
                    )
            elif cutlass.const_expr(KSPLIT):
                if bid >= NH or half == hsel:
                    _epilogue(
                        racc,
                        v32,
                        cnt,
                        stg0,
                        gbase,
                        lane,
                        wi,
                        st[1],
                        st[2],
                        Mrows,
                        flags,
                        hq,
                        gwb,
                        eps,
                        tma_y,
                        mTY,
                        tma_s,
                        mTS,
                        st_layout,
                        NSTG,
                        MODE,
                        HB,
                    )
            else:
                _epilogue(
                    racc,
                    v32,
                    cnt,
                    stg0,
                    gbase,
                    lane,
                    wi,
                    st[1],
                    st[2],
                    Mrows,
                    flags,
                    hq,
                    gwb,
                    eps,
                    tma_y,
                    mTY,
                    tma_s,
                    mTS,
                    st_layout,
                    NSTG,
                    MODE,
                    HB,
                )
        cute.arch.cp_async_bulk_wait_group(0, read=True)
        cute.arch.barrier(barrier_id=1, number_of_threads=NCW * 32)
        if wi == 0:
            cute.arch.dealloc_tmem(tmem_ptr, 512)
    cute.arch.griddepcontrol_wait()


@cute.jit
def x3p_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mA2: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mYs: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mRs: cute.Tensor,
    mGb: cute.Tensor,
    nu1: I32,
    nu: I32,
    G: I32,
    flags: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    ntp: I32,
    Rf: I32,
    NH: I32,
    stream,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    NSTG: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    HALF: cutlass.Constexpr,
    KSPLIT: cutlass.Constexpr,
    HB: cutlass.Constexpr,
    DZ: cutlass.Constexpr,
    FUSE: cutlass.Constexpr,
):
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.ONE,
        (128, HB),
        tcgen05.OperandSource.TMEM,
    )
    tiled_mma_w = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.ONE,
        (128, 2 * HB),
        tcgen05.OperandSource.TMEM,
    )
    uW128_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, HB, KW), BF16, SW)
    uW_one = cute.slice_(uW128_layout, (None, None, None, 0))
    tiled_mma64 = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.ONE,
        (128, 64),
        tcgen05.OperandSource.TMEM,
    )
    uW64_layout = cute.slice_(
        sm100_utils.make_smem_layout_b(tiled_mma64, (128, 64, KW), BF16, 1), (None, None, None, 0)
    )
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, HB, KW), BF16, 1)
    fA_layout = _f32_layout(SA)
    st_layout = _f32_rows(32)
    op = cpasync.CopyBulkTensorTileG2SOp()
    ops = cpasync.CopyBulkTensorTileS2GOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _f32_rows(128), (128, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _f32_rows(128), (128, KA))
    if cutlass.const_expr(MODE == 2):
        tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_B(
            op, mW, uW64_layout, (128, 64, KW), tiled_mma64
        )
        tma_v, mTV = cute.nvgpu.make_tiled_tma_atom_B(
            op, mV, uW64_layout, (128, 64, KW), tiled_mma64
        )
    else:
        tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_B(op, mW, uW_one, (128, HB, KW), tiled_mma)
        tma_v, mTV = cute.nvgpu.make_tiled_tma_atom_B(op, mV, uW_one, (128, HB, KW), tiled_mma)
    tma_y, mTY = cpasync.make_tiled_tma_atom(ops, mY, st_layout, (32, 32))
    tma_s, mTS = cpasync.make_tiled_tma_atom(ops, mYs, st_layout, (32, 32))
    tma_g, mTG = tma_a, mTA
    if cutlass.const_expr(FUSE):
        tma_g, mTG = cpasync.make_tiled_tma_atom(
            op, mGb, cute.make_layout((1, KA), stride=(KA, 1)), (1, KA)
        )
    M = mA.shape[0]
    N = mW.shape[0]
    NT = N // (2 * HB)
    kern = x3p_kernel(
        tiled_mma,
        tiled_mma_w,
        tiled_mma64,
        tma_w,
        mTW,
        tma_v,
        mTV,
        tma_a,
        mTA,
        tma_a2,
        mTA2,
        tma_g,
        mTG,
        tma_y,
        mTY,
        tma_s,
        mTS,
        mGq,
        mGk,
        mY,
        mRs,
        uW128_layout,
        uW64_layout,
        aT_layout,
        fA_layout,
        st_layout,
        I32(M),
        nu1,
        nu,
        ntp,
        I32(NT),
        G,
        flags,
        hq,
        gwb,
        eps,
        Rf,
        NH,
        SW,
        SA,
        NSTG,
        PDL,
        MODE,
        HALF,
        KSPLIT,
        HB,
        DZ,
        FUSE,
    )
    if cutlass.const_expr(KSPLIT):
        kern.launch(
            grid=(G, 1, 1),
            block=(NTHR, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=PDL,
        )
    else:
        kern.launch(
            grid=(G, 1, 1), block=(NTHR, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=PDL
        )


_CACHE = {}


def _compile(
    SW: int,
    SA: int,
    NSTG: int,
    PDL: bool,
    MODE: int,
    HALF: bool,
    KSPLIT: bool,
    HB: int = 128,
    DZ: bool = False,
    FUSE: bool = False,
):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=2 * HB, symbol="N")
    ny = cute.sym_int64(divisibility=128, symbol="NY")
    lda = cute.sym_int64(divisibility=64)
    ldw = cute.sym_int64(divisibility=64)
    lda2 = cute.sym_int64(divisibility=32)
    ldv = cute.sym_int64(divisibility=32)
    ldy = cute.sym_int64(divisibility=128)
    nys = cute.sym_int64(divisibility=128, symbol="NYS")
    ldys = cute.sym_int64(divisibility=128)
    ng = cute.sym_int64(symbol="NG")
    fa = make_fake_tensor(F32, (m, k), stride=(lda, 1), assumed_align=16)
    fw = make_fake_tensor(BF16, (n, k), stride=(ldw, 1), assumed_align=16)
    fa2 = make_fake_tensor(F32, (m, k2), stride=(lda2, 1), assumed_align=16)
    fv = make_fake_tensor(BF16, (n, k2), stride=(ldv, 1), assumed_align=16)
    fy = make_fake_tensor(F32, (m, ny), stride=(ldy, 1), assumed_align=16)
    fys = make_fake_tensor(F32, (m, nys), stride=(ldys, 1), assumed_align=16)
    fg = [make_fake_tensor(F32, (ng,), stride=(1,), assumed_align=4) for _ in range(2)]
    frs = make_fake_tensor(F32, (cute.sym_int64(),), stride=(1,), assumed_align=4)
    fgb = make_fake_tensor(F32, (cute.sym_int64(), KA), stride=(KA, 1), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        x3p_host,
        fa,
        fw,
        fa2,
        fv,
        fy,
        fys,
        *fg,
        frs,
        fgb,
        I32(1),
        I32(1),
        I32(1),
        I32(0),
        I32(24),
        I32(6),
        F32(1e-6),
        I32(1),
        I32(0),
        I32(0),
        stream,
        SW,
        SA,
        NSTG,
        PDL,
        MODE,
        HALF,
        KSPLIT,
        HB,
        DZ,
        FUSE,
        options="--enable-tvm-ffi",
    )


_NSM = {}
KS_NU = 16


def fusable(M, K, N, nsm):
    """The P2 prologue fuses into this engine's split: whole-k tiles (no k-split remainder, no split-K tail launch) and M >= 512 (with fewer rows the rows launch is latency-bound: dropping its A write saves less than the fused multiplies cost the split; measured slower at M = 64 / 256, faster at M = 1024)."""
    if M < 512:
        return False
    ntiles = (N // BN) * ((M + 127) // 128)
    R, r = divmod(ntiles, nsm)
    return _remainder(R, r, K // KW, nsm) in (0, 1)


def _gemm(
    variant,
    a,
    w,
    a2,
    v,
    g_q,
    g_k,
    hq,
    eps,
    y,
    ys,
    pdl=False,
    scatter=False,
    hb=128,
    zero_dead=False,
    p2f=None,
):
    """``p2f = (rs, g_b)``: the fused P2 prologue (``a`` = the row source v / x_res, A = (a * rs) * g_b formed on chip); only on shapes where ``fusable``."""
    M, K = a.shape
    N = w.shape[0]
    K2 = 0 if a2 is None else a2.shape[1]
    dev = a.device
    nsm = _NSM.get(dev.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        _NSM[dev.index] = nsm
    nu1 = K // KW
    nu = nu1 + (K2 + KW - 1) // KW
    ntiles = (N // (2 * hb)) * ((M + 127) // 128)
    ntp, St = ntiles, 1
    R = ntiles // nsm
    r = ntiles - R * nsm
    mode = _remainder(R, r, nu, nsm) if hb == 128 else 0
    if mode == 3:
        St = _tail_split(r, nu, nsm)
        ntp = R * nsm
    G = min(ntp, nsm)
    if mode == 0 and ntp > nsm:
        rounds = (ntp + nsm - 1) // nsm
        if (ntp + rounds - 1) // rounds <= nsm - 4:
            G = (ntp + rounds - 1) // rounds
    Rf, NH, KSPLIT, HALF = 0, 0, False, False
    if mode == 2:
        Rf, NH, G, KSPLIT = R, 2 * r, nsm, True
    elif mode == 1:
        Rf, NH, G, HALF = R, 2 * r, nsm, True
    if K2 == 0:
        a2, v = a, w
    flags = (1 if scatter else 0) + (2 if ys is not None else 0)
    if ys is None:
        ys = y
    SW, SA, NSTG = 3, 4, 2
    MODE = 1 if variant == 0 else (2 if variant == 2 else 0)
    DZ = bool(zero_dead and scatter and MODE == 1)
    fuse = p2f is not None
    if fuse and (KSPLIT or ntp < ntiles or hb != 128 or K2 != 0):
        raise ValueError("the fused P2 prologue needs whole-k tiles (see fusable)")
    key = (SW, SA, NSTG, bool(pdl), MODE, HALF, KSPLIT, hb, DZ, fuse, dev.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _compile(SW, SA, NSTG, bool(pdl), MODE, HALF, KSPLIT, hb, DZ, fuse)
        _CACHE[key] = fn
    rs, gb = p2f if fuse else (g_q, g_k)
    gb = gb.view(-1, KA)
    fn(
        a,
        w,
        a2,
        v,
        y,
        ys,
        g_q,
        g_k,
        rs,
        gb,
        nu1,
        nu,
        G,
        flags,
        int(hq),
        gate_blocks(variant, w.shape[0], hq),
        float(eps),
        ntp,
        Rf,
        NH,
    )
    if ntp < ntiles:
        _x3w._gemm(
            variant,
            a,
            w,
            None if K2 == 0 else a2,
            None if K2 == 0 else v,
            g_q,
            g_k,
            hq,
            eps,
            y,
            None if (flags & 2) == 0 else ys,
            pdl,
            scatter,
            cfg=St,
            t0=ntp,
            ncta=ntiles - ntp,
        )


_CAP = {3: 126, 4: 128, 5: 120, 6: 108, 7: 98, 8: 96}


def one_round_tail(M, K, K2, N, nsm):
    """True when the shape is one or two full persistent rounds plus a remainder worth a split-K launch."""
    nu = K // KW + (K2 + KW - 1) // KW
    ntiles = (N // BN) * ((M + 127) // 128)
    R = ntiles // nsm
    r = ntiles - R * nsm
    if R not in (1, 2) or r == 0:
        return False
    St = _tail_split(r, nu, nsm)
    return St >= 2 and (nu * 0.9e-6 + 1.0e-6) * (1.0 - 1.0 / St) > 10.0e-6


def _remainder(R, r, nu, nsm):
    """Last partial round of r < nsm tiles: 0 full tiles, 1 half-width tiles, 2 k split over 2-CTA clusters, 3 split-K tail launch (only after one or two full rounds)."""
    if R < 1 or r == 0:
        return 0
    St = _tail_split(r, nu, nsm)
    tail = St >= 2 and (nu * 0.9e-6 + 1.0e-6) * (1.0 - 1.0 / St) > 10.0e-6
    fits = 2 * r <= nsm and nsm % 2 == 0
    if tail and (St >= 4 or R > 3):
        return 3
    if fits and nu >= KS_NU and R <= 3:
        return 2
    if tail:
        return 3
    if fits and R <= 2:
        return 1
    return 0


def _tail_split(r, nu, nsm):
    """Largest split-K factor whose r * S CTAs are co-resident in one wave (cluster caps of the 128x256 engine)."""
    for S in range(8, 1, -1):
        cap = nsm if S <= 2 else min(nsm, _CAP[S] * nsm // 148)
        if nu >= 2 * S and r * S <= cap:
            return S
    return 1


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False, hb=128):
    g = o.as_strided((o.numel(),), (1,), o.storage_offset())
    _gemm(1, o, w_o, dmom, w_dv, g, g, 24, 1e-6, y, None, pdl, False, hb)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2f=None):
    g = x.view(-1)
    _gemm(2, x, w, None, None, g, g, 24, 1e-6, h, save, pdl, False, p2f=p2f)


def run_down(h, w, y, *, pdl=False, hb=128):
    g = h.view(-1)
    _gemm(3, h, w, None, None, g, g, 24, 1e-6, y, None, pdl, False, hb)
