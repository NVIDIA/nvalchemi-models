# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term GEMM phases engine (CuTe DSL, sm100): one bf16 weight operand (used as given) x fp32 activation split on chip into three exact bf16 terms held in TMEM; three tcgen05 bf16 x bf16 -> fp32 MMAs per 16 k (small terms first) into a truncating TMEM partial of 64 k that is promoted into fp32 register accumulators; split-K over one cluster with a fixed-order DSMEM reduce; fused fp32 epilogues (per-head RMSNorm with save of the pre-norm qk and the dead-head scatter remap, SiLU product with save of the accumulator, plain stores)."""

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
KW = 64
PRO_A = 2
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
KA = 32
A_ST = 128 * KA * 4
A_COL = 256
REG_SPLIT = 216
REG_OTHER = 72
REG_SPLIT_PACK = 224
REG_OTHER_PACK = 56


def _f32_layout(nst: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (128, KA, nst), (0, 1, 2))


def _f32_layout_one():
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (128, KA), (0, 1))


@cute.jit
def _split_row(
    fbase,
    row,
    x8: cute.Tensor,
    u8: cute.Tensor,
    ph: cute.Tensor,
    pm: cute.Tensor,
    pl: cute.Tensor,
    HALF_HI: cutlass.Constexpr = True,
):
    b8 = cute.make_rmem_tensor(cute.make_layout(8), BF16)
    hf = cute.recast_tensor(u8, F32)
    bw = cute.recast_tensor(b8, U32)
    pw = (cute.recast_tensor(ph, U32), cute.recast_tensor(pm, U32), cute.recast_tensor(pl, U32))
    for c2 in cutlass.range_constexpr(4):
        for c1 in cutlass.range_constexpr(2):
            cp = cute.make_ptr(
                F32,
                fbase + row * 128 + (((row % 8) ^ (2 * c2 + c1)) * 16),
                cute.AddressSpace.smem,
                assumed_align=16,
            )
            cute.autovec_copy(
                cute.make_tensor(cp, cute.make_layout(4)), cute.local_tile(x8, (4,), (c1,))
            )
        if cutlass.const_expr(HALF_HI):
            b8.store((x8.load() * F32(0.5)).to(BF16))
        else:
            b8.store(x8.load().to(BF16))
        for i in cutlass.range_constexpr(4):
            wv = bw[i]
            pw[0][4 * c2 + i] = wv
            u8[2 * i] = wv << 16
            u8[2 * i + 1] = wv & U32(0xFFFF0000)
        for i in cutlass.range_constexpr(4):
            x8[2 * i], x8[2 * i + 1] = cute.arch.fma_packed_f32x2(
                (F32(-2.0 if HALF_HI else -1.0), F32(-2.0 if HALF_HI else -1.0)),
                (hf[2 * i], hf[2 * i + 1]),
                (x8[2 * i], x8[2 * i + 1]),
            )
        r = x8.load()
        for p in cutlass.range_constexpr(1, 3):
            b8.store(r.to(BF16))
            for i in cutlass.range_constexpr(4):
                pw[p][4 * c2 + i] = bw[i]
            if cutlass.const_expr(p == 1):
                for i in cutlass.range_constexpr(4):
                    wv = bw[i]
                    u8[2 * i] = wv << 16
                    u8[2 * i + 1] = wv & U32(0xFFFF0000)
                r = r - hf.load()


@cute.jit
def _epilogue(
    sP: cute.Tensor,
    mY: cute.Tensor,
    mYS: cute.Tensor,
    g4: cute.Tensor,
    ycol: cute.Tensor,
    zcol: cute.Tensor,
    scol: cute.Tensor,
    nflag: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    m0,
    r,
    R,
    eps: F32,
    NSUB: cutlass.Constexpr,
    SS: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
    PS: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    GATE: cutlass.Constexpr,
    DO_ZERO: cutlass.Constexpr,
):
    Mrow = mY.shape[0]
    ldy = cutlass.Int64(mY.stride[0])
    lds = cutlass.Int64(mYS.stride[0])
    sbase = sP.iterator.toint()
    if cutlass.const_expr(DO_ZERO):
        zeros = cute.make_rmem_tensor(cute.make_layout(4), F32)
        zeros.fill(0.0)
    L = Mrow - m0
    if L > 128:
        L = I32(128)
    lo = (r * L) // R
    CR = ((r + 1) * L) // R - lo
    for cl0 in cutlass.range(wi, CR, CPP * NCW):
        for k in cutlass.range_constexpr(CPP):
            cl = cl0 + k * NCW
            if cl > CR - 1:
                cl = CR - 1
            c = lo + cl
            for s in cutlass.range_constexpr(NSUB):
                lptr = cute.make_ptr(
                    F32,
                    sbase + (4 * lane + s * 128 + c * PS) * 4,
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
            m = m0 + lo + cl
            ok = (cl < CR) and (m < Mrow)
            if cutlass.const_expr(GATE):
                if scol[0] >= 0:
                    if ok:
                        sp0 = cute.make_ptr(
                            F32,
                            mYS.iterator.toint()
                            + (cutlass.Int64(m) * lds + cutlass.Int64(scol[0] + 4 * lane)) * 4,
                            mYS.memspace,
                            assumed_align=16,
                        )
                        cute.autovec_copy(o[None, 0], cute.make_tensor(sp0, cute.make_layout(4)))
                        sp1 = cute.make_ptr(
                            F32,
                            mYS.iterator.toint()
                            + (cutlass.Int64(m) * lds + cutlass.Int64(scol[0] + 128 + 4 * lane))
                            * 4,
                            mYS.memspace,
                            assumed_align=16,
                        )
                        cute.autovec_copy(o[None, 1], cute.make_tensor(sp1, cute.make_layout(4)))
                for i in cutlass.range_constexpr(4):
                    gt = o[i, 0]
                    o[i, 0] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * o[i, 1]
                    )
                if ok:
                    gp = cute.make_ptr(
                        F32,
                        mY.iterator.toint()
                        + (cutlass.Int64(m) * ldy + cutlass.Int64(ycol[0] + 4 * lane)) * 4,
                        mY.memspace,
                        assumed_align=16,
                    )
                    cute.autovec_copy(o[None, 0], cute.make_tensor(gp, cute.make_layout(4)))
            else:
                for s in cutlass.range_constexpr(NSUB):
                    if cutlass.const_expr(DO_NORM):
                        if scol[s] >= 0:
                            if ok:
                                sp0 = cute.make_ptr(
                                    F32,
                                    mYS.iterator.toint()
                                    + (cutlass.Int64(m) * lds + cutlass.Int64(scol[s] + 4 * lane))
                                    * 4,
                                    mYS.memspace,
                                    assumed_align=16,
                                )
                                cute.autovec_copy(
                                    o[None, s], cute.make_tensor(sp0, cute.make_layout(4))
                                )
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
                    if ok:
                        gp = cute.make_ptr(
                            F32,
                            mY.iterator.toint()
                            + (cutlass.Int64(m) * ldy + cutlass.Int64(ycol[s] + 4 * lane)) * 4,
                            mY.memspace,
                            assumed_align=16,
                        )
                        cute.autovec_copy(o[None, s], cute.make_tensor(gp, cute.make_layout(4)))
                        if cutlass.const_expr(DO_ZERO):
                            if zcol[s] >= 0:
                                zp = cute.make_ptr(
                                    F32,
                                    mY.iterator.toint()
                                    + (cutlass.Int64(m) * ldy + cutlass.Int64(zcol[s] + 4 * lane))
                                    * 4,
                                    mY.memspace,
                                    assumed_align=16,
                                )
                                cute.autovec_copy(zeros, cute.make_tensor(zp, cute.make_layout(4)))


@cute.kernel
def x3_kernel(
    tiled_mma: cute.TiledMma,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_a2: cute.CopyAtom,
    mTA2: cute.Tensor,
    mY: cute.Tensor,
    mYS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    uW_layout: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    fA_layout: cute.ComposedLayout,
    nu1: I32,
    nu: I32,
    S: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    scat: I32,
    save: I32,
    BN: cutlass.Constexpr,
    GATE: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    DO_ZERO: cutlass.Constexpr,
    K32: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    NSUB = BN // 128
    NROLE = 3 + BN // 256
    NACC = 2
    HALFSLOT = BN == 256
    PACK_ADD = BN == 256 and K32 and not K64 and not DO_NORM
    W_ST = BN * KW * 2
    PS = BN + 4
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    nt, mt, z = cute.arch.block_idx()
    kz = z
    nb = nt * NSUB

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(max(SW * W_ST + SA * A_ST, 128 * PS * 4), byte_alignment=1024)
    NBAR = 2 * SW + 4 + 2 * NACC + 2 * SA
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    W_FULL = 0
    W_EMPTY = SW
    A_FULL = 2 * SW
    A_EMPTY = 2 * SW + 2
    ACC_FULL = 2 * SW + 4
    ACC_EMPTY = ACC_FULL + NACC
    F_FULL = ACC_EMPTY + NACC
    F_EMPTY = F_FULL + SA
    mb = s_mb.iterator
    fA = cute.make_tensor(
        cute.recast_ptr(region + SW * W_ST, fA_layout.inner, dtype=F32), fA_layout.outer
    )
    w_t = cute.make_tensor(cute.recast_ptr(region, uW_layout.inner, dtype=BF16), uW_layout.outer)

    u0 = (kz * nu) // SC
    nuc = ((kz + 1) * nu) // SC - u0
    if wi == WARP_W:
        if lane < SW:
            cute.arch.mbarrier_init(mb + W_FULL + lane, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        thr0e = tiled_mma.get_slice(0)
        wge = []
        vge = []
        for q in cutlass.range_constexpr(NSUB):
            wse, a_g = cpasync.tma_partition(
                tma_w,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0e.partition_B(cute.local_tile(mTW, (128, KW), (nt * NSUB + q, None))), 0, 3
                ),
            )
            vse, b_g = cpasync.tma_partition(
                tma_v,
                0,
                cute.make_layout(1),
                cute.group_modes(w_t, 0, 3),
                cute.group_modes(
                    thr0e.partition_B(cute.local_tile(mTV, (128, KW), (nt * NSUB + q, None))), 0, 3
                ),
            )
            wge.append(a_g)
            vge.append(b_g)
        for u in cutlass.range_constexpr(SW):
            if u < nuc:
                ku = u0 + u
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + u, W_ST)
                if ku < nu1:
                    for q in cutlass.range_constexpr(NSUB):
                        cute.copy(
                            tma_w,
                            wge[q][None, ku],
                            wse[None, NSUB * u + q],
                            tma_bar_ptr=mb + W_FULL + u,
                        )
                else:
                    for q in cutlass.range_constexpr(NSUB):
                        cute.copy(
                            tma_v,
                            vge[q][None, ku - nu1],
                            vse[None, NSUB * u + q],
                            tma_bar_ptr=mb + W_FULL + u,
                        )
        if lane < SW:
            cute.arch.mbarrier_init(mb + W_EMPTY + lane, 1)
    if wi == WARP_A:
        if lane < SA:
            cute.arch.mbarrier_init(mb + F_FULL + lane, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        if cutlass.const_expr(True):
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            gAe = cute.local_tile(mTA, (128, KA), (mt, None))
            gA2e = cute.local_tile(mTA2, (128, KA), (mt, None))
            for j in cutlass.range_constexpr(min(SA, PRO_A)):
                if j < 2 * nuc:
                    kc = 2 * u0 + j
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + j, A_ST)
                    if kc < 2 * nu1:
                        tAse, tAge = cpasync.tma_partition(
                            tma_a,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(fA[None, None, j], 0, 2),
                            cute.group_modes(gAe[None, None, kc], 0, 2),
                        )
                        cute.copy(tma_a, tAge, tAse, tma_bar_ptr=mb + F_FULL + j)
                    else:
                        tAs2e, tAg2e = cpasync.tma_partition(
                            tma_a2,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(fA[None, None, j], 0, 2),
                            cute.group_modes(gA2e[None, None, kc - 2 * nu1], 0, 2),
                        )
                        cute.copy(tma_a2, tAg2e, tAs2e, tma_bar_ptr=mb + F_FULL + j)
        if lane < SA:
            cute.arch.mbarrier_init(mb + F_EMPTY + lane, NCW // 2)
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator)
    if wi == 0:
        if lane < 2:
            cute.arch.mbarrier_init(mb + A_FULL + lane, NCW)
            cute.arch.mbarrier_init(mb + A_EMPTY + lane, 1)
        if lane < NACC:
            cute.arch.mbarrier_init(mb + ACC_FULL + lane, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + lane, NCW // 2 if HALFSLOT else NCW)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    if cutlass.const_expr(PDL):
        if wi != WARP_W:
            cute.arch.griddepcontrol_wait()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, 128)))

    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), 16),)
    ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
    tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
    thr_ld = tld.get_slice(tid % 128)
    st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), F32)
    tst = tcgen05.make_tmem_copy(st_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
    thr_st = tst.get_slice(tid % 128)
    cC_epi = cute.zipped_divide(
        tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 128))), epi_tiler
    )
    tLd_c = thr_ld.partition_D(cC_epi)
    tSt_c = thr_st.partition_S(cC_epi)
    half = wi // 4
    vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
    NCH = BN // 32
    CH0 = 0 if HALFSLOT else half * NCH
    COL0 = half * 128 if HALFSLOT else 0
    racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
    racc.fill(0.0)

    g4 = cute.make_rmem_tensor(cute.make_layout((4, NSUB), stride=(1, 4)), F32)
    g4.fill(1.0)
    nflag = cute.make_rmem_tensor(cute.make_layout(NSUB), I32)
    nflag.fill(0)
    ycol = cute.make_rmem_tensor(cute.make_layout(NSUB), I32)
    zcol = ycol
    if cutlass.const_expr(DO_ZERO):
        zcol = cute.make_rmem_tensor(cute.make_layout(NSUB), I32)
        zcol.fill(-1)
    scol = cute.make_rmem_tensor(cute.make_layout(NSUB), I32)
    scol.fill(-1)
    for s in cutlass.range_constexpr(NSUB):
        ycol[s] = (nb + s) * 128
    if cutlass.const_expr(GATE):
        ycol[0] = nt * 128
        if save != 0:
            scol[0] = nt * 256
    if cutlass.const_expr(DO_NORM):
        for s in cutlass.range_constexpr(NSUB):
            nbs = nb + s
            shift = I32(0)
            if nbs < hq:
                nflag[s] = I32(1)
                if save != 0:
                    scol[s] = nbs * 128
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
            if (nbs >= hq) and (nbs < 2 * hq + gwb):
                shift = I32(1)
            if (nbs >= hq + gwb) and (nbs < 2 * hq + gwb):
                nflag[s] = I32(1)
                if save != 0:
                    scol[s] = (nbs - gwb) * 128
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
            if (nbs >= 2 * hq + gwb) and (nbs < 3 * hq + gwb):
                shift = I32(2)
            if nbs >= 3 * hq + gwb:
                shift = I32(3)
            if cutlass.const_expr(DO_ZERO):
                ycol[s] = (nbs + shift * hq) * 128
                if (nbs < hq) or ((nbs >= hq + gwb) and (nbs < 3 * hq + gwb)):
                    zcol[s] = ycol[s] + hq * 128

    if wi >= NCW:
        if cutlass.const_expr(BN == 256):
            cute.arch.setmaxregister_decrease(REG_OTHER_PACK if PACK_ADD else REG_OTHER)
        if wi == WARP_W:
            thr0 = tiled_mma.get_slice(0)
            wg_l = []
            vg_l = []
            for q in cutlass.range_constexpr(NSUB):
                ws_l, a_g = cpasync.tma_partition(
                    tma_w,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(w_t, 0, 3),
                    cute.group_modes(
                        thr0.partition_B(cute.local_tile(mTW, (128, KW), (nt * NSUB + q, None))),
                        0,
                        3,
                    ),
                )
                vs_l, b_g = cpasync.tma_partition(
                    tma_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(w_t, 0, 3),
                    cute.group_modes(
                        thr0.partition_B(cute.local_tile(mTV, (128, KW), (nt * NSUB + q, None))),
                        0,
                        3,
                    ),
                )
                wg_l.append(a_g)
                vg_l.append(b_g)
            pro = I32(SW)
            if pro > nuc:
                pro = nuc
            for u in cutlass.range(pro, nuc):
                ku = u0 + u
                if cutlass.const_expr(PDL):
                    if u == pro:
                        cute.arch.griddepcontrol_wait()
                sw = u % SW
                _mwait(mb + W_EMPTY + sw, ((u // SW) - 1) % 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
                if ku < nu1:
                    for q in cutlass.range_constexpr(NSUB):
                        cute.copy(
                            tma_w,
                            wg_l[q][None, ku],
                            ws_l[None, NSUB * sw + q],
                            tma_bar_ptr=mb + W_FULL + sw,
                        )
                else:
                    for q in cutlass.range_constexpr(NSUB):
                        cute.copy(
                            tma_v,
                            vg_l[q][None, ku - nu1],
                            vs_l[None, NSUB * sw + q],
                            tma_bar_ptr=mb + W_FULL + sw,
                        )
            if cutlass.const_expr(PDL):
                if pro == nuc:
                    cute.arch.griddepcontrol_wait()
        elif wi == WARP_A:
            gA = cute.local_tile(mTA, (128, KA), (mt, None))
            gA2 = cute.local_tile(mTA2, (128, KA), (mt, None))
            jstart = I32(0)
            if cutlass.const_expr(True):
                jstart = I32(min(SA, PRO_A))
                if jstart > 2 * nuc:
                    jstart = 2 * nuc
            for j in cutlass.range(jstart, 2 * nuc):
                sf = j % SA
                if j >= SA:
                    _mwait(mb + F_EMPTY + sf, ((j // SA) - 1) % 2)
                if cutlass.const_expr(SA >= 4):
                    if j == 4:
                        _mwait(mb + F_FULL, 0)
                kc = 2 * u0 + j
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, A_ST)
                if kc < 2 * nu1:
                    tAs, tAg = cpasync.tma_partition(
                        tma_a,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(fA[None, None, sf], 0, 2),
                        cute.group_modes(gA[None, None, kc], 0, 2),
                    )
                    cute.copy(tma_a, tAg, tAs, tma_bar_ptr=mb + F_FULL + sf)
                else:
                    tAs2, tAg2 = cpasync.tma_partition(
                        tma_a2,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(fA[None, None, sf], 0, 2),
                        cute.group_modes(gA2[None, None, kc - 2 * nu1], 0, 2),
                    )
                    cute.copy(tma_a2, tAg2, tAs2, tma_bar_ptr=mb + F_FULL + sf)
        elif wi == WARP_MMA:
            uW = tiled_mma.make_fragment_B(w_t)
            fA_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
            for u in cutlass.range(nuc):
                sw = u % SW
                _mwait(mb + W_FULL + sw, (u // SW) % 2)
                sa = u % 2
                _mwait(mb + A_FULL + sa, (u // 2) % 2)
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
                if cutlass.const_expr(not HALFSLOT):
                    slot = u % NACC
                    acc = cute.make_tensor(tmem_ptr + slot * 128, acc_fake.layout)
                    for leg in cutlass.range_constexpr(2):
                        if cutlass.const_expr(leg == 0):
                            if u >= NACC:
                                _mwait(mb + ACC_EMPTY + slot, 1)
                        else:
                            _mwait(mb + ACC_EMPTY + slot, 0)
                        if cutlass.const_expr(K32):
                            for t in cutlass.range_constexpr(3):
                                for ki in cutlass.range_constexpr(2):
                                    kb = 2 * leg + ki
                                    tiled_mma.set(
                                        tcgen05.Field.ACCUMULATE, not (t == 0 and ki == 0)
                                    )
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tA[2 - t][None, None, kb, 0],
                                        uW[None, None, kb, sw],
                                        acc,
                                    )
                        elif cutlass.const_expr(leg == 0):
                            for t in cutlass.range_constexpr(3):
                                for kb in cutlass.range_constexpr(KW // 16):
                                    if cutlass.const_expr(t != 0 or kb < KW // 16 - 1):
                                        tiled_mma.set(
                                            tcgen05.Field.ACCUMULATE, not (kb == 0 and t == 0)
                                        )
                                        cute.gemm(
                                            tiled_mma,
                                            acc,
                                            tA[2 - t][None, None, kb, 0],
                                            uW[None, None, kb, sw],
                                            acc,
                                        )
                        else:
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            tiled_mma.set(tcgen05.Field.NEGATE_B, True)
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tA[2][None, None, KW // 16 - 1, 0],
                                uW[None, None, KW // 16 - 1, sw],
                                acc,
                            )
                            for kq in cutlass.range_constexpr(KW // 16):
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tA[0][None, None, KW // 16 - 1 - kq, 0],
                                    uW[None, None, KW // 16 - 1 - kq, sw],
                                    acc,
                                )
                            tiled_mma.set(tcgen05.Field.NEGATE_B, False)
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + ACC_FULL + slot)
                elif cutlass.const_expr(K64):
                    for q in cutlass.range_constexpr(2):
                        if u >= 1:
                            _mwait(mb + ACC_EMPTY + q, (u - 1) % 2)
                        accq = cute.make_tensor(tmem_ptr + q * 128, acc_fake.layout)
                        for t in cutlass.range_constexpr(3):
                            for kb in cutlass.range_constexpr(KW // 16):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, not (t == 0 and kb == 0))
                                cute.gemm(
                                    tiled_mma,
                                    accq,
                                    tA[2 - t][None, None, kb, 0],
                                    uW[None, None, kb, 2 * sw + q],
                                    accq,
                                )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + ACC_FULL + q)
                else:
                    for leg in cutlass.range_constexpr(2):
                        for q in cutlass.range_constexpr(2):
                            if cutlass.const_expr(leg == 0):
                                if u >= 1:
                                    _mwait(mb + ACC_EMPTY + q, 1)
                            else:
                                _mwait(mb + ACC_EMPTY + q, 0)
                            accq = cute.make_tensor(tmem_ptr + q * 128, acc_fake.layout)
                            if cutlass.const_expr(K32):
                                for t in cutlass.range_constexpr(3):
                                    for ki in cutlass.range_constexpr(2):
                                        kb = 2 * leg + ki
                                        tiled_mma.set(
                                            tcgen05.Field.ACCUMULATE, not (t == 0 and ki == 0)
                                        )
                                        cute.gemm(
                                            tiled_mma,
                                            accq,
                                            tA[2 - t][None, None, kb, 0],
                                            uW[None, None, kb, 2 * sw + q],
                                            accq,
                                        )
                            elif cutlass.const_expr(leg == 0):
                                for t in cutlass.range_constexpr(3):
                                    for kb in cutlass.range_constexpr(KW // 16):
                                        if cutlass.const_expr(t != 0 or kb < KW // 16 - 1):
                                            tiled_mma.set(
                                                tcgen05.Field.ACCUMULATE, not (kb == 0 and t == 0)
                                            )
                                            cute.gemm(
                                                tiled_mma,
                                                accq,
                                                tA[2 - t][None, None, kb, 0],
                                                uW[None, None, kb, 2 * sw + q],
                                                accq,
                                            )
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                tiled_mma.set(tcgen05.Field.NEGATE_B, True)
                                cute.gemm(
                                    tiled_mma,
                                    accq,
                                    tA[2][None, None, KW // 16 - 1, 0],
                                    uW[None, None, KW // 16 - 1, 2 * sw + q],
                                    accq,
                                )
                                for kq in cutlass.range_constexpr(KW // 16):
                                    cute.gemm(
                                        tiled_mma,
                                        accq,
                                        tA[0][None, None, KW // 16 - 1 - kq, 0],
                                        uW[None, None, KW // 16 - 1 - kq, 2 * sw + q],
                                        accq,
                                    )
                                tiled_mma.set(tcgen05.Field.NEGATE_B, False)
                            with cute.arch.elect_one():
                                tcgen05.commit(mb + ACC_FULL + q)
                with cute.arch.elect_one():
                    tcgen05.commit(mb + W_EMPTY + sw)
                    tcgen05.commit(mb + A_EMPTY + sa)
        if cutlass.const_expr(NOCL):
            cute.arch.barrier(barrier_id=2, number_of_threads=NROLE * 32)
        else:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        if cutlass.const_expr(not NOCL):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
    else:
        if cutlass.const_expr(BN == 256):
            cute.arch.setmaxregister_increase(REG_SPLIT_PACK if PACK_ADD else REG_SPLIT)
        x8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        u8 = cute.make_rmem_tensor(cute.make_layout(8), U32)
        wsrc = tSt_c[None, None, 0]
        ph = cute.make_rmem_tensor(wsrc.shape, F32)
        pm = cute.make_rmem_tensor(wsrc.shape, F32)
        pl = cute.make_rmem_tensor(wsrc.shape, F32)
        row = tLd_c[None, None, 0][0][0]
        fbase0 = cute.recast_ptr(region + SW * W_ST, dtype=F32).toint()
        Mrows = mY.shape[0]
        active = (mt * 128 + (wi % 4) * 32) < Mrows
        inactive = (mt * 128 + (wi % 4) * 32) >= Mrows
        if inactive:
            ph.fill(0.0)
            for sa0 in cutlass.range_constexpr(2):
                for p in cutlass.range_constexpr(3):
                    dst0 = thr_st.partition_D(
                        cute.zipped_divide(
                            cute.make_tensor(
                                tmem_ptr + (A_COL + sa0 * 96 + p * 32), acc_fake.layout
                            ),
                            epi_tiler,
                        )
                    )
                    cute.copy(tst, ph, dst0[None, None, half])
            cute.arch.fence_view_async_tmem_store()
        ck0 = F32(2.0**-24)
        ck1 = F32(0.0)
        if lane % 2 == 1:
            ck0 = F32(0.0)
            ck1 = F32(2.0**-24)
        for u in cutlass.range(nuc + 1):
            if u < nuc:
                sa = u % 2
                j = 2 * u + half
                sf = j % SA
                _mwait(mb + F_FULL + sf, (j // SA) % 2)
                if u >= 2:
                    _mwait(mb + A_EMPTY + sa, ((u // 2) - 1) % 2)
                if active:
                    _split_row(fbase0 + sf * A_ST, row, x8, u8, ph, pm, pl, not (K32 or K64))
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + sf)
                if active:
                    for p in cutlass.range_constexpr(3):
                        dst = thr_st.partition_D(
                            cute.zipped_divide(
                                cute.make_tensor(
                                    tmem_ptr + (A_COL + sa * 96 + p * 32), acc_fake.layout
                                ),
                                epi_tiler,
                            )
                        )
                        cute.copy(tst, (ph, pm, pl)[p], dst[None, None, half])
                    cute.arch.fence_view_async_tmem_store()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + A_FULL + sa)
            if u >= 1:
                pslot = (u - 1) % NACC
                if cutlass.const_expr(HALFSLOT):
                    pslot = half
                tsrc = thr_ld.partition_S(
                    cute.zipped_divide(
                        cute.make_tensor(tmem_ptr + pslot * 128, acc_fake.layout), epi_tiler
                    )
                )
                for leg in cutlass.range_constexpr(1 if K64 else 2):
                    if cutlass.const_expr(K64):
                        _mwait(mb + ACC_FULL + pslot, (u - 1) % 2)
                    else:
                        _mwait(mb + ACC_FULL + pslot, leg)
                    if active:
                        for ch in cutlass.range_constexpr(NCH):
                            cute.copy(tld, tsrc[None, None, CH0 + ch], ph)
                            if cutlass.const_expr(K64):
                                for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                                    ph[e], ph[e + 1] = cute.arch.fma_packed_f32x2(
                                        (ph[e], ph[e + 1]), (ck0, ck1), (ph[e], ph[e + 1])
                                    )
                            if cutlass.const_expr(PACK_ADD):
                                for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                                    racc[e, ch], racc[e + 1, ch] = cute.arch.add_packed_f32x2(
                                        (racc[e, ch], racc[e + 1, ch]), (ph[e], ph[e + 1])
                                    )
                            else:
                                for e in cutlass.range_constexpr(cute.size(vt)):
                                    if cutlass.const_expr(K64 or K32):
                                        racc[e, ch] = racc[e, ch] + ph[e]
                                    else:
                                        racc[e, ch] = racc[e, ch] + ph[e] * F32(
                                            2.0 if leg == 0 else -1.0
                                        )
                        cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + pslot)
        cute.arch.barrier(barrier_id=1, number_of_threads=NCW * 32)

        v4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        sbase = cute.recast_ptr(region, dtype=F32).toint()
        for jj in cutlass.range_constexpr(NCH):
            c = tLd_c[None, None, CH0 + jj][0]
            for e4 in cutlass.range_constexpr(cute.size(vt) // 4):
                for i in cutlass.range_constexpr(4):
                    v4[i] = racc[4 * e4 + i, jj]
                lp = cute.make_ptr(
                    F32,
                    sbase + (c[0] * PS + COL0 + c[1] + 4 * e4) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                cute.autovec_copy(v4, cute.make_tensor(lp, cute.make_layout(4)))
        if cutlass.const_expr(NOCL):
            cute.arch.barrier(barrier_id=1, number_of_threads=NCW * 32)
        else:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        if wi == 0:
            cute.arch.dealloc_tmem(tmem_ptr, 512)

        sP = cute.make_tensor(cute.recast_ptr(region, dtype=F32), cute.make_layout(128 * PS))
        o = cute.make_rmem_tensor(cute.make_layout((4, NSUB), stride=(1, 4)), F32)
        for SSv in cutlass.range_constexpr(SC, SC + 1):
            if S == SSv:
                CPP = 1
                tb = cute.make_rmem_tensor(
                    cute.make_layout((4, SSv, NSUB, CPP), stride=(1, 4, 4 * SSv, 4 * SSv * NSUB)),
                    F32,
                )
                _epilogue(
                    sP,
                    mY,
                    mYS,
                    g4,
                    ycol,
                    zcol,
                    scol,
                    nflag,
                    tb,
                    o,
                    wi,
                    lane,
                    mt * 128,
                    z,
                    S,
                    eps,
                    NSUB,
                    SSv,
                    CPP,
                    PS,
                    DO_NORM,
                    GATE,
                    DO_ZERO,
                )

        if cutlass.const_expr(not NOCL):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
    cute.arch.griddepcontrol_wait()


@cute.jit
def x3_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mA2: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mYS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    nu1: I32,
    nu: I32,
    S: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    scat: I32,
    save: I32,
    stream,
    BN: cutlass.Constexpr,
    GATE: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    DO_ZERO: cutlass.Constexpr,
    K32: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.ONE,
        (128, 128),
        tcgen05.OperandSource.TMEM,
    )
    uW_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, 128, KW), BF16, (BN // 128) * SW)
    uW_one = cute.slice_(uW_layout, (None, None, None, 0))
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, 128, KW), BF16, 1)
    fA_layout = _f32_layout(SA)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _f32_layout_one(), (128, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _f32_layout_one(), (128, KA))
    tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_B(op, mW, uW_one, (128, 128, KW), tiled_mma)
    tma_v, mTV = cute.nvgpu.make_tiled_tma_atom_B(op, mV, uW_one, (128, 128, KW), tiled_mma)
    M = mA.shape[0]
    N = mW.shape[0]
    grid = (N // BN, (M + 127) // 128, S)
    kern = x3_kernel(
        tiled_mma,
        tma_w,
        mTW,
        tma_v,
        mTV,
        tma_a,
        mTA,
        tma_a2,
        mTA2,
        mY,
        mYS,
        mGq,
        mGk,
        uW_layout,
        aT_layout,
        fA_layout,
        nu1,
        nu,
        S,
        hq,
        gwb,
        eps,
        scat,
        save,
        BN,
        GATE,
        SW,
        SA,
        PDL,
        NOCL,
        DO_NORM,
        SC,
        DO_ZERO,
        K32,
        K64,
    )
    NTHR = 32 * (12 if BN == 256 else 11)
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


def _stages(BN: int, M: int):
    if BN == 128:
        return (5, 8)
    return (3, 8) if M <= 128 else (4, 4)


def _compile(
    BN: int,
    GATE: bool,
    SW: int,
    SA: int,
    PDL: bool,
    NOCL: bool,
    DO_NORM: bool,
    SC: int,
    DO_ZERO: bool,
    K32: bool,
    K64: bool,
):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=128, symbol="N")
    ny = cute.sym_int64(divisibility=128, symbol="NY")
    nsv = cute.sym_int64(divisibility=128, symbol="NSV")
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
    fs = make_fake_tensor(F32, (m, nsv), stride=(lds, 1), assumed_align=16)
    fg = [make_fake_tensor(F32, (ng,), stride=(1,), assumed_align=4) for _ in range(2)]
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        x3_host,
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
        I32(24),
        I32(6),
        F32(1e-6),
        I32(0),
        I32(0),
        stream,
        BN,
        GATE,
        SW,
        SA,
        PDL,
        NOCL,
        DO_NORM,
        SC,
        DO_ZERO,
        K32,
        K64,
        options="--enable-tvm-ffi",
    )


_NSM = {}
_CAP = {3: 126, 4: 128, 5: 120, 6: 108, 7: 98, 8: 96}


def _plan(BN: int, M: int, K: int, K2: int, N: int, nsm: int):
    nu = K // KW + (K2 + KW - 1) // KW
    mt = (M + 127) // 128
    base = mt * (N // BN)
    live = (min(M, 128) if mt == 1 else 128) / 128.0
    if BN == 128:
        cu, fixed = 0.6e-6 + 0.25e-6 * live, 4.0e-6
    else:
        cu, fixed = 0.75e-6 + 0.38e-6 * live, 7.0e-6
    best = None
    for S in range(1, 9):
        if S > 1 and nu < 2 * S:
            break
        ncta = base * S
        cap = nsm if S <= 2 else min(nsm, _CAP[S] * nsm // 148)
        waves = (ncta + cap - 1) // cap
        units = (nu + S - 1) // S
        t = waves * (fixed + units * cu + (0.5e-6 if S > 1 else 0.0))
        if best is None or t < best[0] * 0.97:
            best = (t, S)
    return best


_PLANS = {}


def _choose(GATE, M, K, K2, N, nsm):
    key = (GATE, M, K, K2, N, nsm)
    r = _PLANS.get(key)
    if r is None:
        if GATE:
            r = (256, _plan(256, M, K, K2, N, nsm)[1])
        else:
            t1, s1 = _plan(128, M, K, K2, N, nsm)
            r = (128, s1)
            if N % 256 == 0:
                t2, s2 = _plan(256, M, K, K2, N, nsm)
                if t2 < t1:
                    r = (256, s2)
        _PLANS[key] = r
    return r


def gemm(variant, a, w, a2, v, g_q, g_k, hq, eps, y, ys, scat, pdl, cfg=None, k32=False, k64=False):
    """``k32``: two independent 32-k windows per 64-k unit (12 MMAs, full-high split, plain round-to-nearest promotion) instead of the mirrored 16-MMA chain (persistent_pair's K32 class); ``k64`` (256-column tiles; takes precedence): one 64-k window per unit (12 MMAs, one checkerboard-rounded promotion, persistent_pair_stream_k's class)."""
    M, K = a.shape
    N = w.shape[0]
    K2 = 0 if a2 is None else a2.shape[1]
    GATE = variant == 2
    dev = a.device
    nsm = _NSM.get(dev.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        _NSM[dev.index] = nsm
    if cfg is not None:
        BN, S = int(cfg[0]), int(cfg[1])
    else:
        BN, S = _choose(GATE, M, K, K2, N, nsm)
    nu1 = K // KW
    nu = nu1 + (K2 + KW - 1) // KW
    if K2 == 0:
        a2, v = a, w
    save = 0 if ys is None else 1
    if ys is None:
        ys = y
    if g_q is None:
        g_q = a.as_strided((a.numel(),), (1,), a.storage_offset())
        g_k = g_q
    SW, SA = _stages(BN, M)
    if variant == 0 and save and not scat and BN == 128 and M == 128 and K == 768 and N == 3584:
        SW, SA = 3, 10
    NOCL = S == 1
    DO_NORM = variant == 0
    DO_ZERO = DO_NORM and bool(scat)
    k64 = bool(k64) and BN == 256
    k32 = bool(k32) and not k64
    key = (BN, GATE, SW, SA, bool(pdl), NOCL, DO_NORM, S, DO_ZERO, k32, k64, dev.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _compile(BN, GATE, SW, SA, bool(pdl), NOCL, DO_NORM, S, DO_ZERO, k32, k64)
        _CACHE[key] = fn
    fn(
        a,
        w,
        a2,
        v,
        y,
        ys,
        g_q,
        g_k,
        nu1,
        nu,
        S,
        int(hq),
        gate_blocks(variant, w.shape[0], hq),
        float(eps),
        1 if scat else 0,
        save,
    )
