# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from three_term_split import gate_blocks


@cute.jit
def _mwait(ptr, phase):
    while not cute.arch.mbarrier_try_wait(ptr, phase):
        pass


F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
U32 = cutlass.Uint32

DH = 128
KA = 32
KW = 64
PRO_W = 1
PRO_A = 2
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
NTHR = 32 * 11
SMEM_BUDGET = 225 * 1024
W_ST = 128 * KW * 2
X3_TERMS = (2, 1, 0)


def _f32_layout(rows: int, nst: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (rows, KA, nst), (0, 1, 2))


def _f32_layout_one(rows: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (rows, KA), (0, 1))


def _v8_tk(rows: int) -> int:
    tk = 1
    while tk * 2 <= min(KA // 8, (32 * NCW) // min(rows, 32 * NCW)):
        tk *= 2
    return tk


def _v8(dtype, rows: int):
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128)
    tr = min(rows, 32 * NCW)
    tk = 1
    while tk * 2 <= min(KA // 8, (32 * NCW) // tr):
        tk *= 2
    return cute.make_tiled_copy_tv(
        atom, cute.make_layout((tr, tk), stride=(1, tr)), cute.make_layout((1, 8))
    )


def _plan_stages(BN: int, NSUB: int, DEEP: bool = False):
    f_st = BN * KA * 4
    b_st = 3 * BN * KA * 2
    table = {
        (16, 1): (4, 8, 4),
        (32, 1): (3, 8, 4),
        (64, 1): (3, 4, 3),
        (128, 1): (2, 4, 2),
        (16, 2): (4, 8, 4),
        (32, 2): (3, 8, 4),
        (64, 2): (6, 8, 4),
        (128, 2): (3, 2, 2),
        (96, 2): (3, 2, 2),
        (96, 1): (2, 4, 3),
        (80, 1): (2, 4, 3),
        (112, 1): (2, 4, 2),
        (80, 2): (3, 2, 2),
        (112, 2): (3, 2, 2),
    }
    SW, SF, SB = table[(BN, NSUB)]
    if DEEP and BN == 64 and NSUB == 1:
        SW, SF, SB = 6, 8, 4
    region = max(SW * W_ST + SF * f_st + SB * b_st, NSUB * BN * 128 * 4)
    if not (region <= SMEM_BUDGET):
        raise AssertionError("assertion failed: region <= SMEM_BUDGET")
    return SW, SF, SB, f_st, b_st, region


@cute.jit
def _split(
    src: cute.Tensor,
    dh: cute.Tensor,
    dm: cute.Tensor,
    dl: cute.Tensor,
    r8: cute.Tensor,
    u8: cute.Tensor,
    th: cute.Tensor,
    tm: cute.Tensor,
    tl: cute.Tensor,
):
    hv = cute.recast_tensor(u8, BF16)
    rv = cute.recast_tensor(r8, BF16)
    for m in cutlass.range_constexpr(cute.size(src.shape[1])):
        for k in cutlass.range_constexpr(cute.size(src.shape[2])):
            cute.autovec_copy(src[None, m, k], r8)
            x = r8.load()
            xu = cute.recast_tensor(r8, U32).load()
            u8.store((xu + U32(0x8000)) & U32(0xFFFF0000))
            h = cute.recast_tensor(u8, F32).load()
            for i in cutlass.range_constexpr(8):
                th[i] = hv[2 * i + 1]
            r = x - h
            r8.store(r)
            ru = cute.recast_tensor(r8, U32).load()
            u8.store((ru + U32(0x8000)) & U32(0xFFFF0000))
            md = cute.recast_tensor(u8, F32).load()
            for i in cutlass.range_constexpr(8):
                tm[i] = hv[2 * i + 1]
            r8.store(r - md)
            for i in cutlass.range_constexpr(8):
                tl[i] = rv[2 * i + 1]
            cute.autovec_copy(th, dh[None, m, k])
            cute.autovec_copy(tm, dm[None, m, k])
            cute.autovec_copy(tl, dl[None, m, k])


@cute.jit
def _promote(
    tld: cute.TiledCopy,
    thr_ld,
    tmem_ptr,
    acc_layout,
    epi_tiler,
    racc: cute.Tensor,
    v0: cute.Tensor,
    pslot,
    half,
    BN: cutlass.Constexpr,
    NSUB: cutlass.Constexpr,
    NCHH: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    if cutlass.const_expr(K64):
        c0, c1 = F32(2.0**-24), F32(0.0)
        if cute.arch.lane_idx() % 2 == 1:
            c0, c1 = F32(0.0), F32(2.0**-24)
    for s in cutlass.range_constexpr(NSUB):
        tsrc = thr_ld.partition_S(
            cute.zipped_divide(
                cute.make_tensor(tmem_ptr + (pslot * NSUB + s) * BN, acc_layout), epi_tiler
            )
        )
        for ch in cutlass.range_constexpr(NCHH):
            cute.copy(tld, tsrc[None, None, half * NCHH + ch], v0)
            if cutlass.const_expr(K64):
                for e in cutlass.range_constexpr(0, cute.size(v0), 2):
                    t0, t1 = cute.arch.fma_packed_f32x2(
                        (v0[e], v0[e + 1]), (c0, c1), (v0[e], v0[e + 1])
                    )
                    racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch] = cute.arch.fma_packed_f32x2(
                        (t0, t1),
                        (F32(1.0), F32(1.0)),
                        (racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch]),
                    )
            else:
                for e in cutlass.range_constexpr(0, cute.size(v0), 2):
                    racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch] = cute.arch.add_packed_f32x2(
                        (racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch]), (v0[e], v0[e + 1])
                    )


@cute.jit
def _epilogue(
    sP: cute.Tensor,
    mY: cute.Tensor,
    mSave: cute.Tensor,
    g4: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    mt,
    nt,
    kz,
    CR,
    CRN,
    nflag,
    hq: I32,
    gwb: I32,
    eps: F32,
    BN: cutlass.Constexpr,
    NSUB: cutlass.Constexpr,
    SS: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
    IS_GATE: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    SCATTER: cutlass.Constexpr,
):
    Mrow = mY.shape[0]
    ldy = cutlass.Int64(mY.stride[0])
    lds = cutlass.Int64(mSave.stride[0])
    sbase = sP.iterator.toint()
    for cl0 in cutlass.range(wi, CRN, CPP * NCW):
        for k in cutlass.range_constexpr(CPP):
            cl = cl0 + k * NCW
            if cl > CRN - 1:
                cl = CRN - 1
            c = kz * CR + cl
            for s in cutlass.range_constexpr(NSUB):
                lptr = cute.make_ptr(
                    F32,
                    sbase + (4 * lane + c * 128 + s * (128 * BN)) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                for q in cutlass.range_constexpr(SS):
                    if cutlass.const_expr(SS == 1):
                        cute.autovec_copy(
                            cute.make_tensor(lptr, cute.make_layout(4)), tb[None, q, s, k]
                        )
                    else:
                        cute.autovec_copy(
                            cute.make_tensor(cute.arch.map_dsmem_ptr(lptr, q), cute.make_layout(4)),
                            tb[None, q, s, k],
                        )
        for k in cutlass.range_constexpr(CPP):
            for s in cutlass.range_constexpr(NSUB):
                for i in cutlass.range_constexpr(4):
                    acc = tb[i, 0, s, k]
                    for q in cutlass.range_constexpr(1, SS):
                        acc = acc + tb[i, q, s, k]
                    o[i, s] = acc
            cl = cl0 + k * NCW
            m = mt * BN + kz * CR + cl
            if cutlass.const_expr(SAVE):
                for s in cutlass.range_constexpr(NSUB):
                    src_tile = nt * NSUB + s
                    save_tile = I32(-1)
                    if cutlass.const_expr(IS_GATE):
                        save_tile = src_tile
                    else:
                        if src_tile < hq:
                            save_tile = src_tile
                        elif (src_tile >= hq + gwb) and (src_tile < 2 * hq + gwb):
                            save_tile = src_tile - gwb
                    if (save_tile >= 0) and (cl < CRN) and (m < Mrow):
                        sp = cute.make_ptr(
                            F32,
                            mSave.iterator.toint()
                            + (cutlass.Int64(m) * lds + cutlass.Int64(save_tile * 128 + 4 * lane))
                            * 4,
                            mSave.memspace,
                            assumed_align=16,
                        )
                        cute.autovec_copy(o[None, s], cute.make_tensor(sp, cute.make_layout(4)))
            if cutlass.const_expr(NSUB == 2):
                if cutlass.const_expr(IS_GATE):
                    for i in cutlass.range_constexpr(4):
                        gt = o[i, 0]
                        o[i, 0] = (
                            gt
                            * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                            * o[i, 1]
                        )
                    if (cl < CRN) and (m < Mrow):
                        gp = cute.make_ptr(
                            F32,
                            mY.iterator.toint()
                            + (cutlass.Int64(m) * ldy + cutlass.Int64(nt * 128 + 4 * lane)) * 4,
                            mY.memspace,
                            assumed_align=16,
                        )
                        cute.autovec_copy(o[None, 0], cute.make_tensor(gp, cute.make_layout(4)))
                else:
                    for s in cutlass.range_constexpr(2):
                        if cutlass.const_expr(DO_NORM):
                            ss = (
                                o[0, s] * o[0, s]
                                + o[1, s] * o[1, s]
                                + o[2, s] * o[2, s]
                                + o[3, s] * o[3, s]
                            )
                            ss = cute.arch.warp_reduction_sum(ss)
                            if nflag[s] == 1:
                                rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                                for i in cutlass.range_constexpr(4):
                                    o[i, s] = o[i, s] * rs * g4[i, s]
                        if (cl < CRN) and (m < Mrow):
                            dst_tile = 2 * nt + s
                            if cutlass.const_expr(SCATTER):
                                if dst_tile < hq:
                                    dst_tile = dst_tile
                                elif dst_tile < 2 * hq + gwb:
                                    dst_tile = dst_tile + hq
                                elif dst_tile < 3 * hq + gwb:
                                    dst_tile = dst_tile + 2 * hq
                                else:
                                    dst_tile = dst_tile + 3 * hq
                            gp = cute.make_ptr(
                                F32,
                                mY.iterator.toint()
                                + (
                                    cutlass.Int64(m) * ldy
                                    + cutlass.Int64(dst_tile * 128 + 4 * lane)
                                )
                                * 4,
                                mY.memspace,
                                assumed_align=16,
                            )
                            cute.autovec_copy(o[None, s], cute.make_tensor(gp, cute.make_layout(4)))
            else:
                if cutlass.const_expr(DO_NORM):
                    ss = (
                        o[0, 0] * o[0, 0]
                        + o[1, 0] * o[1, 0]
                        + o[2, 0] * o[2, 0]
                        + o[3, 0] * o[3, 0]
                    )
                    ss = cute.arch.warp_reduction_sum(ss)
                    if nflag[0] == 1:
                        rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                        for i in cutlass.range_constexpr(4):
                            o[i, 0] = o[i, 0] * rs * g4[i, 0]
                if (cl < CRN) and (m < Mrow):
                    dst_tile = nt
                    if cutlass.const_expr(SCATTER):
                        if dst_tile < hq:
                            dst_tile = dst_tile
                        elif dst_tile < 2 * hq + gwb:
                            dst_tile = dst_tile + hq
                        elif dst_tile < 3 * hq + gwb:
                            dst_tile = dst_tile + 2 * hq
                        else:
                            dst_tile = dst_tile + 3 * hq
                    gp = cute.make_ptr(
                        F32,
                        mY.iterator.toint()
                        + (cutlass.Int64(m) * ldy + cutlass.Int64(dst_tile * 128 + 4 * lane)) * 4,
                        mY.memspace,
                        assumed_align=16,
                    )
                    cute.autovec_copy(o[None, 0], cute.make_tensor(gp, cute.make_layout(4)))


@cute.kernel
def phase_kernel(
    tiled_mma: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_a2: cute.CopyAtom,
    mTA2: cute.Tensor,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    mY: cute.Tensor,
    mSave: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    fA_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    uB_layout: cute.ComposedLayout,
    uW_layout: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    v8f: cute.TiledCopy,
    v8h: cute.TiledCopy,
    nu1: I32,
    nu: I32,
    S: I32,
    variant: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    BN: cutlass.Constexpr,
    NSUB: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SF: cutlass.Constexpr,
    SB: cutlass.Constexpr,
    F_ST: cutlass.Constexpr,
    B_ST: cutlass.Constexpr,
    REGION: cutlass.Constexpr,
    EPI: cutlass.Constexpr,
    SPLIT_T: cutlass.Constexpr,
    NACC: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    IS_GATE: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    SCATTER: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    TW: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    mt, nt, kz = cute.arch.block_idx()

    if wi == WARP_W:
        cpasync.prefetch_descriptor(tma_w)
        cpasync.prefetch_descriptor(tma_v)
    if wi == WARP_A:
        cpasync.prefetch_descriptor(tma_a)

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(REGION, byte_alignment=1024)
    NBAR = 2 * SW + 2 * SF + 2 * SB + 2 * NACC
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    W_FULL = 0
    W_EMPTY = SW
    F_FULL = 2 * SW
    F_EMPTY = 2 * SW + SF
    B_FULL = 2 * SW + 2 * SF
    B_EMPTY = 2 * SW + 2 * SF + SB
    ACC_FULL = 2 * SW + 2 * SF + 2 * SB
    ACC_EMPTY = ACC_FULL + NACC
    mb = s_mb.iterator

    w_t = cute.make_tensor(cute.recast_ptr(region, uW_layout.inner, dtype=BF16), uW_layout.outer)
    fA = cute.make_tensor(
        cute.recast_ptr(region + SW * W_ST, fA_layout.inner, dtype=F32), fA_layout.outer
    )
    b_ptr0 = region + SW * W_ST + SF * F_ST
    b_piece_bytes = SB * BN * KA * 2
    bU = []
    bS = []
    for p in cutlass.range_constexpr(3):
        bU.append(
            cute.make_tensor(
                cute.recast_ptr(b_ptr0 + p * b_piece_bytes, uB_layout.inner, dtype=BF16),
                uB_layout.outer,
            )
        )
        bS.append(
            cute.make_tensor(
                cute.recast_ptr(b_ptr0 + p * b_piece_bytes, sB_layout.inner, dtype=BF16),
                sB_layout.outer,
            )
        )

    W_COL = NACC * NSUB * BN
    tm_need = W_COL
    if cutlass.const_expr(TW):
        tm_need = W_COL + NSUB * (KW // 2)
    tm_cols = 32
    while tm_cols < tm_need:
        tm_cols *= 2
    u0 = (kz * nu) // SC
    nuc = ((kz + 1) * nu) // SC - u0
    if wi == WARP_W:
        if lane < SW:
            cute.arch.mbarrier_init(mb + W_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + W_EMPTY + lane, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        thr0e = tiled_mma.get_slice(0)
        for u in cutlass.range_constexpr(min(SW // NSUB, PRO_W)):
            if u < nuc:
                ku = u0 + u
                for s in cutlass.range_constexpr(NSUB):
                    sw = u * NSUB + s
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
                    if ku < nu1:
                        a_s, a_g = cpasync.tma_partition(
                            tma_w,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(w_t, 0, 3),
                            cute.group_modes(
                                thr0e.partition_A(
                                    cute.local_tile(mTW, (128, KW), (nt * NSUB + s, None))
                                ),
                                0,
                                3,
                            ),
                        )
                        cute.copy(tma_w, a_g[None, ku], a_s[None, sw], tma_bar_ptr=mb + W_FULL + sw)
                    else:
                        v_s, v_g = cpasync.tma_partition(
                            tma_v,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(w_t, 0, 3),
                            cute.group_modes(
                                thr0e.partition_A(
                                    cute.local_tile(mTV, (128, KW), (nt * NSUB + s, None))
                                ),
                                0,
                                3,
                            ),
                        )
                        cute.copy(
                            tma_v, v_g[None, ku - nu1], v_s[None, sw], tma_bar_ptr=mb + W_FULL + sw
                        )
    if wi == WARP_A:
        if lane < SF:
            cute.arch.mbarrier_init(mb + F_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + F_EMPTY + lane, NCW)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        if cutlass.const_expr(True):
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            gAe = cute.local_tile(mTA, (BN, KA), (mt, None))
            gA2e = cute.local_tile(mTA2, (BN, KA), (mt, None))
            for j in cutlass.range_constexpr(min(SF, PRO_A)):
                if j < 2 * nuc:
                    kc = 2 * u0 + j
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + j, F_ST)
                    if kc < 2 * nu1:
                        tAs, tAg = cpasync.tma_partition(
                            tma_a,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(fA[None, None, j], 0, 2),
                            cute.group_modes(gAe[None, None, kc], 0, 2),
                        )
                        cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + j)
                    else:
                        tAs2, tAg2 = cpasync.tma_partition(
                            tma_a2,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(fA[None, None, j], 0, 2),
                            cute.group_modes(gA2e[None, None, kc - 2 * nu1], 0, 2),
                        )
                        cute.copy(tma_a2, tAg2, tAs2, tma_bar_ptr=mb + F_FULL + j)

    if wi == 0:
        cute.arch.alloc_tmem(tm_cols, s_tm.iterator)
        if lane < SB:
            cute.arch.mbarrier_init(mb + B_FULL + lane, NCW)
            cute.arch.mbarrier_init(mb + B_EMPTY + lane, 1)
        if lane < NACC:
            cute.arch.mbarrier_init(mb + ACC_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + lane, NCW)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    if cutlass.const_expr(PDL):
        if wi != WARP_W:
            cute.arch.griddepcontrol_wait()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, BN)))

    ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, "x%d" % EPI)), F32)
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI),)
    tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
    thr_ld = tld.get_slice(tid % 128)
    cC_epi = cute.zipped_divide(
        tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), epi_tiler
    )
    tLd_c = thr_ld.partition_D(cC_epi)
    NCHH = BN // EPI // 2
    half = wi // 4
    vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
    racc = cute.make_rmem_tensor((cute.size(vt), NCHH * NSUB), F32)
    racc.fill(0.0)

    g4 = cute.make_rmem_tensor(cute.make_layout((4, NSUB), stride=(1, 4)), F32)
    g4.fill(1.0)
    nflag = cute.make_rmem_tensor(cute.make_layout(NSUB), I32)
    nflag.fill(0)
    if cutlass.const_expr(DO_NORM):
        for s in cutlass.range_constexpr(NSUB):
            ts = nt * NSUB + s
            if ts < hq:
                nflag[s] = I32(1)
                if wi < NCW:
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.make_ptr(
                                F32,
                                mGq.iterator.toint() + 16 * lane,
                                mGq.memspace,
                                assumed_align=16,
                            ),
                            cute.make_layout(4),
                        ),
                        g4[None, s],
                    )
            if (ts >= hq + gwb) and (ts < 2 * hq + gwb):
                nflag[s] = I32(1)
                if wi < NCW:
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.make_ptr(
                                F32,
                                mGk.iterator.toint() + 16 * lane,
                                mGk.memspace,
                                assumed_align=16,
                            ),
                            cute.make_layout(4),
                        ),
                        g4[None, s],
                    )

    if wi == WARP_W:
        thr0 = tiled_mma.get_slice(0)
        ws_l = []
        wg_l = []
        vs_l = []
        vg_l = []
        for s in cutlass.range_constexpr(NSUB):
            w_s, w_g = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0.partition_A(cute.local_tile(mTW, (128, KW), (nt * NSUB + s, None))), 0, 3
                ),
            )
            v_s, v_g = cpasync.tma_partition(
                tma_v,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0.partition_A(cute.local_tile(mTV, (128, KW), (nt * NSUB + s, None))), 0, 3
                ),
            )
            ws_l.append(w_s)
            wg_l.append(w_g)
            vs_l.append(v_s)
            vg_l.append(v_g)
        pro = min(SW // NSUB, PRO_W)
        if pro > nuc:
            pro = nuc
        for u in cutlass.range(pro, nuc):
            ku = u0 + u
            if cutlass.const_expr(PDL):
                if u == pro:
                    cute.arch.griddepcontrol_wait()
            for s in cutlass.range_constexpr(NSUB):
                w = u * NSUB + s
                sw = w % SW
                if w >= SW:
                    _mwait(mb + W_EMPTY + sw, ((w // SW) - 1) % 2)
                if ku < nu1:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
                    cute.copy(
                        tma_w, wg_l[s][None, ku], ws_l[s][None, sw], tma_bar_ptr=mb + W_FULL + sw
                    )
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
                    cute.copy(
                        tma_v,
                        vg_l[s][None, ku - nu1],
                        vs_l[s][None, sw],
                        tma_bar_ptr=mb + W_FULL + sw,
                    )
        if cutlass.const_expr(PDL):
            if pro == nuc:
                cute.arch.griddepcontrol_wait()
    elif wi == WARP_A:
        gA = cute.local_tile(mTA, (BN, KA), (mt, None))
        gA2 = cute.local_tile(mTA2, (BN, KA), (mt, None))
        jstart = 0
        if cutlass.const_expr(True):
            jstart = min(SF, PRO_A)
            if jstart > 2 * nuc:
                jstart = 2 * nuc
        for j in cutlass.range(jstart, 2 * nuc):
            sf = j % SF
            if j >= SF:
                _mwait(mb + F_EMPTY + sf, ((j // SF) - 1) % 2)
            kc = 2 * u0 + j
            if kc < 2 * nu1:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, F_ST)
                tAs, tAg = cpasync.tma_partition(
                    tma_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(fA[None, None, sf], 0, 2),
                    cute.group_modes(gA[None, None, kc], 0, 2),
                )
                cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + sf)
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, F_ST)
                tAs2, tAg2 = cpasync.tma_partition(
                    tma_a2,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(fA[None, None, sf], 0, 2),
                    cute.group_modes(gA2[None, None, kc - 2 * nu1], 0, 2),
                )
                cute.copy(tma_a2, tAg2, tAs2, tma_bar_ptr=mb + F_FULL + sf)
    elif wi == WARP_MMA:
        uB = (
            tiled_mma.make_fragment_B(bU[0]),
            tiled_mma.make_fragment_B(bU[1]),
            tiled_mma.make_fragment_B(bU[2]),
        )
        if cutlass.const_expr(TW):
            fW_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
            sW_mma = cute.filter_zeros(w_t)
            s2t_atom = cute.make_copy_atom(tcgen05.Cp128x256bOp(tcgen05.CtaGroup.ONE), BF16)
            tW = []
            s2t_cp = []
            s2t_src = []
            s2t_dst = []
            for s in cutlass.range_constexpr(NSUB):
                tw_s = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + (W_COL + s * (KW // 2)), dtype=BF16), fW_fake.layout
                )
                tW.append(tw_s)
                tw_c = cute.filter_zeros(cute.slice_(tw_s, (None, None, None, 0)))
                cp_s = tcgen05.make_s2t_copy(s2t_atom, tw_c)
                thr_cp = cp_s.get_slice(0)
                src_ = thr_cp.partition_S(sW_mma)
                s2t_cp.append(cp_s)
                s2t_src.append(tcgen05.get_s2t_smem_desc_tensor(cp_s, src_))
                s2t_dst.append(thr_cp.partition_D(tw_c))
        else:
            uW = tiled_mma.make_fragment_A(w_t)
        for u in cutlass.range(nuc):
            for s in cutlass.range_constexpr(NSUB):
                w = u * NSUB + s
                sw = w % SW
                _mwait(mb + W_FULL + sw, (w // SW) % 2)
                if cutlass.const_expr(TW):
                    cute.copy(s2t_cp[s], s2t_src[s][(None, None, None, None, sw)], s2t_dst[s])
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + W_EMPTY + sw)
            if cutlass.const_expr(K64):
                slot = u % NACC
                if u >= NACC:
                    _mwait(mb + ACC_EMPTY + slot, ((u // NACC) - 1) % 2)
                for h in cutlass.range_constexpr(2):
                    j = 2 * u + h
                    _mwait(mb + B_FULL + j % SB, (j // SB) % 2)
                for s in cutlass.range_constexpr(NSUB):
                    w = u * NSUB + s
                    sw = w % SW
                    acc = cute.make_tensor(tmem_ptr + (slot * NSUB + s) * BN, acc_fake.layout)
                    for t in cutlass.range_constexpr(3):
                        ia = X3_TERMS[t]
                        for h in cutlass.range_constexpr(2):
                            sb = (2 * u + h) % SB
                            for qk in cutlass.range_constexpr(KA // 16):
                                tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE, not (t == 0 and h == 0 and qk == 0)
                                )
                                if cutlass.const_expr(TW):
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tW[s][None, None, h * (KA // 16) + qk, 0],
                                        uB[ia][None, None, qk, sb],
                                        acc,
                                    )
                                else:
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        uW[None, None, h * (KA // 16) + qk, sw],
                                        uB[ia][None, None, qk, sb],
                                        acc,
                                    )
                    if cutlass.const_expr(not TW):
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + W_EMPTY + sw)
                with cute.arch.elect_one():
                    for h in cutlass.range_constexpr(2):
                        tcgen05.commit(mb + B_EMPTY + (2 * u + h) % SB)
                    tcgen05.commit(mb + ACC_FULL + slot)
            else:
                for h in cutlass.range_constexpr(2):
                    gp = 2 * u + h
                    slot = gp % NACC
                    if gp >= NACC:
                        _mwait(mb + ACC_EMPTY + slot, ((gp // NACC) - 1) % 2)
                    for s in cutlass.range_constexpr(NSUB):
                        w = u * NSUB + s
                        sw = w % SW
                        acc = cute.make_tensor(tmem_ptr + (slot * NSUB + s) * BN, acc_fake.layout)
                        j = 2 * u + h
                        sb = j % SB
                        if cutlass.const_expr(s == 0):
                            _mwait(mb + B_FULL + sb, (j // SB) % 2)
                        for t in cutlass.range_constexpr(3):
                            ia = X3_TERMS[t]
                            for qk in cutlass.range_constexpr(KA // 16):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, not (t == 0 and qk == 0))
                                if cutlass.const_expr(TW):
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tW[s][None, None, h * (KA // 16) + qk, 0],
                                        uB[ia][None, None, qk, sb],
                                        acc,
                                    )
                                else:
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        uW[None, None, h * (KA // 16) + qk, sw],
                                        uB[ia][None, None, qk, sb],
                                        acc,
                                    )
                        if cutlass.const_expr(s == NSUB - 1):
                            with cute.arch.elect_one():
                                tcgen05.commit(mb + B_EMPTY + sb)
                        if cutlass.const_expr(not TW and h == 1):
                            with cute.arch.elect_one():
                                tcgen05.commit(mb + W_EMPTY + sw)
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + ACC_FULL + slot)
    else:
        r8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        u8 = cute.make_rmem_tensor(cute.make_layout(8), U32)
        th = cute.make_rmem_tensor(cute.make_layout(8), BF16)
        tmv = cute.make_rmem_tensor(cute.make_layout(8), BF16)
        tlv = cute.make_rmem_tensor(cute.make_layout(8), BF16)
        for jj in cutlass.range(0, 2 * nuc, 2):
            for q in cutlass.range_constexpr(2):
                j = jj + q
                sf = j % SF
                sb = j % SB
                _mwait(mb + F_FULL + sf, (j // SF) % 2)
                if j >= SB:
                    _mwait(mb + B_EMPTY + sb, ((j // SB) - 1) % 2)
                if tid < SPLIT_T:
                    xa = v8f.get_slice(tid)
                    ya = v8h.get_slice(tid)
                    src = xa.partition_S(fA[None, None, sf])
                    _split(
                        src,
                        ya.partition_D(bS[0][None, None, sb]),
                        ya.partition_D(bS[1][None, None, sb]),
                        ya.partition_D(bS[2][None, None, sb]),
                        r8,
                        u8,
                        th,
                        tmv,
                        tlv,
                    )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                for q in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_arrive(mb + B_FULL + (jj + q) % SB)
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + (jj + q) % SF)
            for q in cutlass.range_constexpr(1 if K64 else 2):
                if cutlass.const_expr(K64):
                    g = jj // 2
                else:
                    g = jj + q
                if g >= NACC - 1:
                    pg = g - (NACC - 1)
                    pslot = pg % NACC
                    _mwait(mb + ACC_FULL + pslot, (pg // NACC) % 2)
                    _promote(
                        tld,
                        thr_ld,
                        tmem_ptr,
                        acc_fake.layout,
                        epi_tiler,
                        racc,
                        vt,
                        pslot,
                        half,
                        BN,
                        NSUB,
                        NCHH,
                        K64,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + pslot)
        npr = nuc if K64 else 2 * nuc
        p0 = npr - (NACC - 1)
        if p0 < 0:
            p0 = 0
        for pg in cutlass.range(p0, npr):
            pslot = pg % NACC
            _mwait(mb + ACC_FULL + pslot, (pg // NACC) % 2)
            _promote(
                tld,
                thr_ld,
                tmem_ptr,
                acc_fake.layout,
                epi_tiler,
                racc,
                vt,
                pslot,
                half,
                BN,
                NSUB,
                NCHH,
                K64,
            )
        cute.arch.fence_view_async_tmem_load()

    if wi < NCW:
        cute.arch.barrier(barrier_id=7, number_of_threads=32 * NCW)

    p_layout = cute.make_layout((128, BN, NSUB), stride=(1, 128, 128 * BN))
    sP = cute.make_tensor(cute.recast_ptr(region, dtype=F32), p_layout)
    if wi < NCW:
        for s in cutlass.range_constexpr(NSUB):
            for jj in cutlass.range_constexpr(NCHH):
                c = tLd_c[None, None, half * NCHH + jj][0]
                for e in cutlass.range_constexpr(cute.size(vt)):
                    sP[c[0], c[1] + e, s] = racc[e, s * NCHH + jj]
    if cutlass.const_expr(NOCL):
        cute.arch.barrier()
    else:
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, tm_cols)

    if wi < NCW:
        CR = (BN + SC - 1) // SC
        CRN = BN - kz * CR
        if CRN > CR:
            CRN = CR
        o = cute.make_rmem_tensor(cute.make_layout((4, NSUB), stride=(1, 4)), F32)
        tb1 = cute.make_rmem_tensor(
            cute.make_layout((4, 1, NSUB, 4), stride=(1, 4, 4, 4 * NSUB)), F32
        )
        tb2 = cute.make_rmem_tensor(
            cute.make_layout((4, 2, NSUB, 2), stride=(1, 4, 8, 8 * NSUB)), F32
        )
        tb3 = cute.make_rmem_tensor(
            cute.make_layout((4, 3, NSUB, 1), stride=(1, 4, 12, 12 * NSUB)), F32
        )
        tb4 = cute.make_rmem_tensor(
            cute.make_layout((4, 4, NSUB, 1), stride=(1, 4, 16, 16 * NSUB)), F32
        )
        tb5 = cute.make_rmem_tensor(
            cute.make_layout((4, 5, NSUB, 1), stride=(1, 4, 20, 20 * NSUB)), F32
        )
        tb6 = cute.make_rmem_tensor(
            cute.make_layout((4, 6, NSUB, 1), stride=(1, 4, 24, 24 * NSUB)), F32
        )
        tb7 = cute.make_rmem_tensor(
            cute.make_layout((4, 7, NSUB, 1), stride=(1, 4, 28, 28 * NSUB)), F32
        )
        tb8 = cute.make_rmem_tensor(
            cute.make_layout((4, 8, NSUB, 1), stride=(1, 4, 32, 32 * NSUB)), F32
        )
        if cutlass.const_expr(SC == 1):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb1,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                1,
                4,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        elif cutlass.const_expr(SC == 2):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb2,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                2,
                2,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        elif cutlass.const_expr(SC == 3):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb3,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                3,
                1,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        elif cutlass.const_expr(SC == 4):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb4,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                4,
                1,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        elif cutlass.const_expr(SC == 5):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb5,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                5,
                1,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        elif cutlass.const_expr(SC == 6):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb6,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                6,
                1,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        elif cutlass.const_expr(SC == 7):
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb7,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                7,
                1,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )
        else:
            _epilogue(
                sP,
                mY,
                mSave,
                g4,
                tb8,
                o,
                wi,
                lane,
                mt,
                nt,
                kz,
                CR,
                CRN,
                nflag,
                hq,
                gwb,
                eps,
                BN,
                NSUB,
                8,
                1,
                IS_GATE,
                DO_NORM,
                SAVE,
                SCATTER,
            )

    if cutlass.const_expr(not NOCL):
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
    cute.arch.griddepcontrol_wait()


@cute.jit
def phase_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mA2: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mSave: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    nu1: I32,
    nu: I32,
    S: I32,
    variant: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    stream,
    BN: cutlass.Constexpr,
    NSUB: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    IS_GATE: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    SCATTER: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    TW: cutlass.Constexpr,
    DEEP: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    SW, SF, SB, F_ST, B_ST, REGION = _plan_stages(BN, NSUB, DEEP)
    if cutlass.const_expr(TW):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BF16,
            BF16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            F32,
            tcgen05.CtaGroup.ONE,
            (128, BN),
            tcgen05.OperandSource.TMEM,
        )
    else:
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BF16, BF16, OperandMajorMode.K, OperandMajorMode.K, F32, tcgen05.CtaGroup.ONE, (128, BN)
        )
    uW_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, BN, KW), BF16, SW)
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, BN, KW), BF16, 1)
    uW_one = cute.slice_(uW_layout, (None, None, None, 0))
    uB_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, BN, KA), BF16, SB)
    sB_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, KA), BF16, SB)
    fA_layout = _f32_layout(BN, SF)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _f32_layout_one(BN), (BN, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _f32_layout_one(BN), (BN, KA))
    tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_A(op, mW, uW_one, (128, BN, KW), tiled_mma)
    tma_v, mTV = cute.nvgpu.make_tiled_tma_atom_A(op, mV, uW_one, (128, BN, KW), tiled_mma)
    EPI = 16 if (BN // 2) % 16 == 0 else 8
    NACC = _nacc(BN, NSUB, TW)
    split_t = min(BN, 32 * NCW) * _v8_tk(BN)
    M = mA.shape[0]
    N = mW.shape[0]
    grid = ((M + BN - 1) // BN, N // (128 * NSUB), S)
    kern = phase_kernel(
        tiled_mma,
        tma_a,
        mTA,
        tma_a2,
        mTA2,
        tma_w,
        mTW,
        tma_v,
        mTV,
        mY,
        mSave,
        mGq,
        mGk,
        fA_layout,
        sB_layout,
        uB_layout,
        uW_layout,
        aT_layout,
        _v8(F32, BN),
        _v8(BF16, BN),
        nu1,
        nu,
        S,
        variant,
        hq,
        gwb,
        eps,
        BN,
        NSUB,
        SW,
        SF,
        SB,
        F_ST,
        B_ST,
        REGION,
        EPI,
        split_t,
        NACC,
        PDL,
        NOCL,
        IS_GATE,
        DO_NORM,
        SAVE,
        SCATTER,
        SC,
        TW,
        K64,
    )
    if cutlass.const_expr(NOCL):
        kern.launch(grid=grid, block=(NTHR, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=PDL)
    else:
        kern.launch(
            grid=grid,
            block=(NTHR, 1, 1),
            cluster=(1, 1, S),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=PDL,
        )


_CACHE = {}


def _nacc(BN: int, NSUB: int, TW: bool) -> int:
    """TMEM partial slots: 512 columns minus (TW) the NSUB weight A tiles of a 64-k unit."""
    cols = 512 - (NSUB * (KW // 2) if TW else 0)
    return min(8, cols // (NSUB * BN))


def _tmem_weight(BN: int, NSUB: int) -> bool:
    """The weight A operand goes through TMEM (tcgen05.cp) when at least two partial slots still fit."""
    return _nacc(BN, NSUB, True) >= 2


def _compile(
    BN: int,
    NSUB: int,
    PDL: bool,
    NOCL: bool,
    IS_GATE: bool,
    DO_NORM: bool,
    SAVE: bool,
    SCATTER: bool,
    SC,
    DEEP: bool = False,
    K64: bool = False,
):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=128, symbol="N")
    ny = cute.sym_int64(divisibility=128, symbol="NY")
    ns = cute.sym_int64(divisibility=128, symbol="NS")
    lda = cute.sym_int64(divisibility=64)
    ldw = cute.sym_int64(divisibility=64)
    lda2 = cute.sym_int64(divisibility=32)
    ldv = cute.sym_int64(divisibility=32)
    ldy = cute.sym_int64(divisibility=128)
    lds = cute.sym_int64(divisibility=128)
    ng = cute.sym_int64(symbol="NG")
    fa = make_fake_tensor(F32, (m, k), stride=(lda, 1), assumed_align=16)
    fw = make_fake_tensor(BF16, (n, k), stride=(ldw, 1), assumed_align=16)
    fa2 = make_fake_tensor(F32, (m, k2), stride=(lda2, 1), assumed_align=16)
    fv = make_fake_tensor(BF16, (n, k2), stride=(ldv, 1), assumed_align=16)
    fy = make_fake_tensor(F32, (m, ny), stride=(ldy, 1), assumed_align=16)
    fs = make_fake_tensor(F32, (m, ns), stride=(lds, 1), assumed_align=16)
    fg = [make_fake_tensor(F32, (ng,), stride=(1,), assumed_align=4) for _ in range(2)]
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        phase_host,
        fa,
        fw,
        fa2,
        fv,
        fy,
        fs,
        *fg,
        I32(1),
        I32(1),
        I32(1),
        I32(0),
        I32(24),
        I32(6),
        F32(1e-6),
        stream,
        BN,
        NSUB,
        PDL,
        NOCL,
        IS_GATE,
        DO_NORM,
        SAVE,
        SCATTER,
        SC,
        _tmem_weight(BN, NSUB),
        DEEP,
        K64,
        options="--enable-tvm-ffi",
    )


def _plan(variant: int, M: int, K: int, K2: int, N: int, nsm: int):
    nu = K // KW + (K2 + KW - 1) // KW
    best = None
    for NSUB in (2,) if variant == 2 else ((1, 2) if N % 256 == 0 else (1,)):
        for BN in (16, 32, 64, 128, 96, 112, 80):
            if (
                (BN > 16 and M <= BN // 2)
                or (M >= 256 and BN < 64)
                or (BN in (80, 96, 112) and M < 256)
                or (NSUB == 2 and variant != 2 and BN < 96)
                or (BN == 32 and M >= 128)
            ):
                continue
            mt = (M + BN - 1) // BN
            base = mt * (N // (128 * NSUB))
            for S in range(1, 9):
                CR = (BN + S - 1) // S
                if S > 1 and (nu < (2 if S in (2, 4, 8) else 4) * S or (S - 1) * CR >= BN):
                    continue
                if NSUB == 2 and variant != 2 and S > 3:
                    continue
                ncta = base * S
                cap = (
                    nsm
                    if S <= 2
                    else min(nsm, {3: 126, 4: 128, 5: 120, 6: 108, 7: 98, 8: 96}[S] * nsm // 148)
                )
                waves = (ncta + cap - 1) // cap
                conc = min(ncta, cap)
                units = (nu + S - 1) // S
                eff = 1.4 if BN >= 80 else 1.15
                if BN == 64 and NSUB == 1 and M >= 128:
                    eff = 2.0
                t_mma = NSUB * 12 * max(BN / 2, 8) * eff / 1.9e9
                bw = min(70e9 * (1.0 if mt == 1 else 1.3), 6.5e12 * mt / conc)
                t_unit = max(t_mma, NSUB * W_ST / bw)
                if BN == 64 and NSUB == 2 and M >= 128:
                    t_unit *= 1.15
                t_epi = 0.6e-6 + 0.03e-6 * CR / 8 * S * NSUB + (0.5e-6 if S > 1 else 0.0)
                t = waves * (4.0e-6 + units * t_unit + t_epi)
                if best is None or t < best[0] * 0.97:
                    best = (t, BN, S, NSUB)
    return best[1], best[2], best[3]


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
    pdl=False,
    save=None,
    scatter=False,
    cfg=None,
    k64=None,
):
    M, K = a.shape
    N = w.shape[0]
    K2 = 0 if a2 is None else a2.shape[1]
    dev = a.device
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    BN, S, NSUB = _plan(variant, M, K, K2, N, nsm)
    if variant == 0 and 32 < M <= 64 and N <= 4096 and K // KW >= 8:
        BN, NSUB = 64, 1
        S = 1
        for cand in (4, 3, 2):
            cap = nsm if cand <= 2 else min(nsm, {3: 126, 4: 128}[cand] * nsm // 148)
            if (N // 128) * cand <= cap and K // KW >= 2 * cand:
                S = cand
                break
    elif variant == 0 and 32 < M <= 64 and K >= 768 and N % 256 == 0 and K // KW >= 12:
        BN, NSUB = 64, 2
        S = 1
        for cand in (5, 4, 3, 2):
            cap = nsm if cand <= 2 else min(nsm, {3: 126, 4: 128, 5: 120}[cand] * nsm // 148)
            if (N // 256) * cand <= cap and K // KW >= (2 if cand in (2, 4) else 4) * cand:
                S = cand
                break
    if variant == 2 and 32 < M <= 64 and K // KW >= 8 and N * K * 2 >= 32 * 2**20:
        BN, NSUB = 64, 2
        S = 2 if 2 * (N // 256) <= nsm else 1
    elif variant == 2 and 32 < M <= 64 and K >= 1024 and K // KW >= 8:
        BN, NSUB = 64, 2
        S = 1
        for cand in (4, 3, 2):
            cap = nsm if cand <= 2 else min(nsm, {3: 126, 4: 128}[cand] * nsm // 148)
            if (N // 256) * cand <= cap and K // KW >= 2 * cand:
                S = cand
                break
    if cfg is not None:
        BN, S, NSUB = cfg
    nu1 = K // KW
    nu = nu1 + (K2 + KW - 1) // KW
    if K2 == 0:
        a2, v = a, w
    SAVE = save is not None
    if save is None:
        save = y
    NOCL = S == 1
    IS_GATE = variant == 2
    DO_NORM = variant == 0
    SCATTER = bool(scatter)
    DEEP = variant == 0 and 32 < M <= 64 and BN == 64 and NSUB == 1
    _sw, _sf, _sb, *_rest = _plan_stages(BN, NSUB, DEEP)
    K64 = (
        BN <= 64
        and _sb >= 2
        and _nacc(BN, NSUB, _tmem_weight(BN, NSUB)) >= 2
        and (k64 is None or bool(k64))
    )
    key = (BN, NSUB, bool(pdl), NOCL, IS_GATE, DO_NORM, SAVE, SCATTER, S, DEEP, K64, dev.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _compile(BN, NSUB, bool(pdl), NOCL, IS_GATE, DO_NORM, SAVE, SCATTER, S, DEEP, K64)
        _CACHE[key] = fn
    fn(
        a,
        w,
        a2,
        v,
        y,
        save,
        g_q,
        g_k,
        nu1,
        nu,
        S,
        variant,
        int(hq),
        gate_blocks(variant, w.shape[0], hq),
        float(eps),
    )


def run_qkv_norm(
    x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, cfg=None, k64=None
):
    _gemm(0, x, w, None, None, g_q, g_k, hq, eps, y, pdl, save, scatter, cfg=cfg, k64=k64)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False, k64=None):
    g = o.as_strided((o.numel(),), (1,), o.storage_offset())
    _gemm(1, o, w_o, dmom, w_dv, g, g, 24, 1e-6, y, pdl, k64=k64)


def run_gate_up(x, w, h, *, pdl=False, save=None, k64=None):
    g = x.view(-1)
    _gemm(2, x, w, None, None, g, g, 24, 1e-6, h, pdl, save, k64=k64)


def run_down(h, w, y, *, pdl=False, k64=None):
    g = h.view(-1)
    _gemm(3, h, w, None, None, g, g, 24, 1e-6, y, pdl, k64=k64)
