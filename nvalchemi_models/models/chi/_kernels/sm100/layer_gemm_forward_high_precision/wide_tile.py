# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term GEMM phases, WIDE tile (128 x 256 per CTA) for the mid-M range."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from three_term_split import gate_blocks, split_row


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
NB = BN // 128
CH = BN // 32
PRO_W = 2
PRO_A = 2
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
NTHR = 32 * 11
KA = 32
A_ST = 128 * KA * 4
W_ST = BN * KW * 2
NACC = 2
A_COL = 256
PS = BN + 4
TERMS = (2, 1, 0)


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
def _epilogue(
    sP: cute.Tensor,
    mY: cute.Tensor,
    mYs: cute.Tensor,
    g4: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    m0,
    ncol0,
    scol0,
    do_save,
    r,
    R,
    nflag,
    eps: F32,
    SS: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
):
    Mrow = mY.shape[0]
    ldy = cutlass.Int64(mY.stride[0])
    ldys = cutlass.Int64(mYs.stride[0])
    sbase = sP.iterator.toint()
    lo = (r * 128) // R
    CR = ((r + 1) * 128) // R - lo
    for cl0 in cutlass.range(wi, CR, CPP * NCW):
        for k in cutlass.range_constexpr(CPP):
            cl = cl0 + k * NCW
            if cl > CR - 1:
                cl = CR - 1
            c = lo + cl
            for cb in cutlass.range_constexpr(NB):
                lptr = cute.make_ptr(
                    F32,
                    sbase + (4 * lane + cb * 128 + c * PS) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                for q in cutlass.range_constexpr(SS):
                    if cutlass.const_expr(SS == 1):
                        cute.autovec_copy(
                            cute.make_tensor(lptr, cute.make_layout(4)), tb[None, q, cb, k]
                        )
                    else:
                        cute.autovec_copy(
                            cute.make_tensor(cute.arch.map_dsmem_ptr(lptr, q), cute.make_layout(4)),
                            tb[None, q, cb, k],
                        )
        for k in cutlass.range_constexpr(CPP):
            for cb in cutlass.range_constexpr(NB):
                for i in cutlass.range_constexpr(4):
                    acc = tb[i, 0, cb, k]
                    for q in cutlass.range_constexpr(1, SS):
                        acc = acc + tb[i, q, cb, k]
                    o[i, cb] = acc
            cl = cl0 + k * NCW
            m = m0 + lo + cl
            live = (cl < CR) and (m < Mrow)
            if (do_save == 1) and live:
                for cb in cutlass.range_constexpr(NB):
                    sp = cute.make_ptr(
                        F32,
                        mYs.iterator.toint()
                        + (cutlass.Int64(m) * ldys + cutlass.Int64(scol0 + cb * 128 + 4 * lane))
                        * 4,
                        mYs.memspace,
                        assumed_align=16,
                    )
                    cute.autovec_copy(o[None, cb], cute.make_tensor(sp, cute.make_layout(4)))
            if cutlass.const_expr(MODE == 2):
                for i in cutlass.range_constexpr(4):
                    gt = o[i, 0]
                    o[i, 0] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * o[i, 1]
                    )
                if live:
                    gp = cute.make_ptr(
                        F32,
                        mY.iterator.toint()
                        + (cutlass.Int64(m) * ldy + cutlass.Int64(ncol0 + 4 * lane)) * 4,
                        mY.memspace,
                        assumed_align=16,
                    )
                    cute.autovec_copy(o[None, 0], cute.make_tensor(gp, cute.make_layout(4)))
            else:
                for cb in cutlass.range_constexpr(NB):
                    if cutlass.const_expr(MODE == 1):
                        ss = (
                            o[0, cb] * o[0, cb]
                            + o[1, cb] * o[1, cb]
                            + o[2, cb] * o[2, cb]
                            + o[3, cb] * o[3, cb]
                        )
                        ss = cute.arch.warp_reduction_sum(ss)
                        if nflag == 1:
                            rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                            for i in cutlass.range_constexpr(4):
                                o[i, cb] = o[i, cb] * rs * g4[i]
                    if live:
                        gp = cute.make_ptr(
                            F32,
                            mY.iterator.toint()
                            + (cutlass.Int64(m) * ldy + cutlass.Int64(ncol0 + cb * 128 + 4 * lane))
                            * 4,
                            mY.memspace,
                            assumed_align=16,
                        )
                        cute.autovec_copy(o[None, cb], cute.make_tensor(gp, cute.make_layout(4)))


@cute.kernel
def x3w_kernel(
    tiled_mma: cute.TiledMma,
    tiled_mma_w: cute.TiledMma,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    tma_v: cute.CopyAtom,
    mTV: cute.Tensor,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_a2: cute.CopyAtom,
    mTA2: cute.Tensor,
    mY: cute.Tensor,
    mYs: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    uW128_layout: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    fA_layout: cute.ComposedLayout,
    nu1: I32,
    nu: I32,
    S: I32,
    flags: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    T0: I32,
    NT: I32,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    MF: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bx, _, z = cute.arch.block_idx()
    tl = T0 + bx
    mt = tl // NT
    nb = tl - mt * NT
    kz = z

    if wi == WARP_W:
        cpasync.prefetch_descriptor(tma_w)
    if wi == WARP_A:
        cpasync.prefetch_descriptor(tma_a)

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(SW * W_ST + SA * A_ST, byte_alignment=1024)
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
    w_t0 = cute.make_tensor(
        cute.recast_ptr(region, uW128_layout.inner, dtype=BF16), uW128_layout.outer
    )
    w_t1 = cute.make_tensor(
        cute.recast_ptr(region + SW * 128 * KW * 2, uW128_layout.inner, dtype=BF16),
        uW128_layout.outer,
    )

    u0 = (kz * nu) // S
    nuc = ((kz + 1) * nu) // S - u0
    if wi == WARP_W:
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SW):
                cute.arch.mbarrier_init(mb + W_FULL + i, 1)
                cute.arch.mbarrier_init(mb + W_EMPTY + i, 1)
        cute.arch.mbarrier_init_fence()
        thr0e = tiled_mma.get_slice(0)
        wse0, wge0 = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t0, 0, 3),
            cute.group_modes(
                thr0e.partition_B(cute.local_tile(mTW, (128, KW), (2 * nb, None))), 0, 3
            ),
        )
        wse1, wge1 = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t1, 0, 3),
            cute.group_modes(
                thr0e.partition_B(cute.local_tile(mTW, (128, KW), (2 * nb + 1, None))), 0, 3
            ),
        )
        vse0, vge0 = cpasync.tma_partition(
            tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t0, 0, 3),
            cute.group_modes(
                thr0e.partition_B(cute.local_tile(mTV, (128, KW), (2 * nb, None))), 0, 3
            ),
        )
        vse1, vge1 = cpasync.tma_partition(
            tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t1, 0, 3),
            cute.group_modes(
                thr0e.partition_B(cute.local_tile(mTV, (128, KW), (2 * nb + 1, None))), 0, 3
            ),
        )
        for u in cutlass.range_constexpr(min(SW, PRO_W)):
            if u < nuc:
                ku = u0 + u
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + u, W_ST)
                if ku < nu1:
                    cute.copy(tma_w, wge0[None, ku], wse0[None, u], tma_bar_ptr=mb + W_FULL + u)
                    cute.copy(tma_w, wge1[None, ku], wse1[None, u], tma_bar_ptr=mb + W_FULL + u)
                else:
                    cute.copy(
                        tma_v, vge0[None, ku - nu1], vse0[None, u], tma_bar_ptr=mb + W_FULL + u
                    )
                    cute.copy(
                        tma_v, vge1[None, ku - nu1], vse1[None, u], tma_bar_ptr=mb + W_FULL + u
                    )
    if wi == WARP_A:
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(mb + F_FULL + i, 1)
                cute.arch.mbarrier_init(mb + F_EMPTY + i, NCW // 2)
        cute.arch.mbarrier_init_fence()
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
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + A_FULL + i, NCW)
            cute.arch.mbarrier_init(mb + A_EMPTY + i, 1)
        for i in cutlass.range_constexpr(NACC):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, NCW // 2)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    if cutlass.const_expr(PDL):
        if wi != WARP_W:
            cute.arch.griddepcontrol_wait()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, 128)))
    acc_w = tiled_mma_w.make_fragment_C(tiled_mma_w.partition_shape_C((128, BN)))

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
        tiled_mma_w.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), epi_tiler
    )
    tLd_c = thr_ld.partition_D(cC_epi)
    cC_4 = cute.zipped_divide(
        tiled_mma_w.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), tiler4
    )
    tSt4_c = thr_st4.partition_S(cC_4)
    half = wi // 4
    vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
    racc = cute.make_rmem_tensor((cute.size(vt), CH), F32)

    nb0 = nb * NB
    g4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    g4.fill(1.0)
    nflag = I32(0)

    if wi == WARP_W:
        thr0 = tiled_mma.get_slice(0)
        ws_l0, wg_l0 = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t0, 0, 3),
            cute.group_modes(
                thr0.partition_B(cute.local_tile(mTW, (128, KW), (2 * nb, None))), 0, 3
            ),
        )
        ws_l1, wg_l1 = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t1, 0, 3),
            cute.group_modes(
                thr0.partition_B(cute.local_tile(mTW, (128, KW), (2 * nb + 1, None))), 0, 3
            ),
        )
        vs_l0, vg_l0 = cpasync.tma_partition(
            tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t0, 0, 3),
            cute.group_modes(
                thr0.partition_B(cute.local_tile(mTV, (128, KW), (2 * nb, None))), 0, 3
            ),
        )
        vs_l1, vg_l1 = cpasync.tma_partition(
            tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t1, 0, 3),
            cute.group_modes(
                thr0.partition_B(cute.local_tile(mTV, (128, KW), (2 * nb + 1, None))), 0, 3
            ),
        )
        pro = min(SW, PRO_W)
        if pro > nuc:
            pro = nuc
        for u in cutlass.range(pro, nuc):
            ku = u0 + u
            if cutlass.const_expr(PDL):
                if u == pro:
                    cute.arch.griddepcontrol_wait()
            sw = u % SW
            if u >= SW:
                _mwait(mb + W_EMPTY + sw, ((u // SW) - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
            if ku < nu1:
                cute.copy(tma_w, wg_l0[None, ku], ws_l0[None, sw], tma_bar_ptr=mb + W_FULL + sw)
                cute.copy(tma_w, wg_l1[None, ku], ws_l1[None, sw], tma_bar_ptr=mb + W_FULL + sw)
            else:
                cute.copy(
                    tma_v, vg_l0[None, ku - nu1], vs_l0[None, sw], tma_bar_ptr=mb + W_FULL + sw
                )
                cute.copy(
                    tma_v, vg_l1[None, ku - nu1], vs_l1[None, sw], tma_bar_ptr=mb + W_FULL + sw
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
        uW0 = tiled_mma.make_fragment_B(w_t0)
        uW1 = tiled_mma.make_fragment_B(w_t1)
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
            for leg in cutlass.range_constexpr(2):
                for hh in cutlass.range_constexpr(2):
                    if leg == 1 or u >= 1:
                        _mwait(mb + ACC_EMPTY + hh, (leg + 1) % 2)
                    acc = cute.make_tensor(tmem_ptr + hh * 128, acc_fake.layout)
                    if cutlass.const_expr(hh == 0):
                        if cutlass.const_expr(leg == 0):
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
                                            tcgen05.Field.ACCUMULATE, not (kb == 0 and t == 0)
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
            with cute.arch.elect_one():
                tcgen05.commit(mb + W_EMPTY + sw)
                tcgen05.commit(mb + A_EMPTY + sa)
    else:
        racc.fill(0.0)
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
        fbase0 = cute.recast_ptr(region + SW * W_ST, dtype=F32).toint()
        wlive = (mt * 128 + 32 * (wi % 4)) < mY.shape[0]
        for u in cutlass.range(nuc + 1):
            if u < nuc:
                sa = u % 2
                j = 2 * u + half
                sf = j % SA
                _mwait(mb + F_FULL + sf, (j // SA) % 2)
                if u >= 2:
                    _mwait(mb + A_EMPTY + sa, ((u // 2) - 1) % 2)
                if wlive:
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
                    split_row(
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
                        True,
                    )
                    cute.arch.fence_view_async_tmem_store()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + sf)
                    cute.arch.mbarrier_arrive(mb + A_FULL + sa)
            if u >= 1:
                for leg in cutlass.range_constexpr(2):
                    _mwait(mb + ACC_FULL + half, leg)
                    if wlive:
                        tsrc = thr_ld.partition_S(
                            cute.zipped_divide(cute.make_tensor(tmem_ptr, acc_w.layout), epi_tiler)
                        )
                        for ch in cutlass.range_constexpr(CH):
                            cute.copy(tld, tsrc[None, None, half * CH + ch], vt)
                            vtf = cute.make_tensor(vt.iterator, cute.make_layout(cute.size(vt)))
                            racc[None, ch].store(
                                racc[None, ch].load() + vtf.load() * F32(2.0 if leg == 0 else -1.0)
                            )
                        cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + half)
        if nuc >= 1:
            _mwait(mb + ACC_FULL + (1 - half), 1)

    if wi < NCW:
        v4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        sbase = cute.recast_ptr(region, dtype=F32).toint()
        for jj in cutlass.range_constexpr(CH):
            c = tLd_c[None, None, half * CH + jj][0]
            for e4 in cutlass.range_constexpr(cute.size(vt) // 4):
                for i in cutlass.range_constexpr(4):
                    v4[i] = racc[4 * e4 + i, jj]
                lp = cute.make_ptr(
                    F32,
                    sbase + (c[0] * PS + c[1] + 4 * e4) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                cute.autovec_copy(v4, cute.make_tensor(lp, cute.make_layout(4)))
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 512)

    if wi < NCW:
        sP = cute.make_tensor(cute.recast_ptr(region, dtype=F32), cute.make_layout(128 * PS))
        R = S
        o = cute.make_rmem_tensor(cute.make_layout((4, NB), stride=(1, 4)), F32)
        blk = nb0
        scol0 = nb0 * 128
        do_save = (flags >> 1) & 1
        ncol0 = blk * 128
        if cutlass.const_expr(MODE == 2):
            ncol0 = nb * 128
        for SSv in cutlass.range_constexpr(SC, SC + 1):
            if S == SSv:
                CPP = 2 if SSv <= 2 else 1
                tb = cute.make_rmem_tensor(
                    cute.make_layout((4, SSv, NB, CPP), stride=(1, 4, 4 * SSv, 4 * SSv * NB)), F32
                )
                _epilogue(
                    sP,
                    mY,
                    mYs,
                    g4,
                    tb,
                    o,
                    wi,
                    lane,
                    mt * 128,
                    ncol0,
                    scol0,
                    do_save,
                    z,
                    R,
                    nflag,
                    eps,
                    SSv,
                    CPP,
                    MODE,
                )

    if cutlass.const_expr(not NOCL):
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
    cute.arch.griddepcontrol_wait()


@cute.jit
def x3w_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mA2: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mYs: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    nu1: I32,
    nu: I32,
    S: I32,
    flags: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    T0: I32,
    ncta: I32,
    stream,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    MODE: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    MF: cutlass.Constexpr,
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
    tiled_mma_w = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        F32,
        tcgen05.CtaGroup.ONE,
        (128, BN),
        tcgen05.OperandSource.TMEM,
    )
    uW128_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, 128, KW), BF16, SW)
    uW_one = cute.slice_(uW128_layout, (None, None, None, 0))
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, 128, KW), BF16, 1)
    fA_layout = _f32_layout(SA)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _f32_layout_one(), (128, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _f32_layout_one(), (128, KA))
    tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_B(op, mW, uW_one, (128, 128, KW), tiled_mma)
    tma_v, mTV = cute.nvgpu.make_tiled_tma_atom_B(op, mV, uW_one, (128, 128, KW), tiled_mma)
    M = mA.shape[0]
    N = mW.shape[0]
    grid = (ncta, 1, S)
    ntl = I32(N // BN)
    if cutlass.const_expr(MF):
        ntl = I32((M + 127) // 128)
    kern = x3w_kernel(
        tiled_mma,
        tiled_mma_w,
        tma_w,
        mTW,
        tma_v,
        mTV,
        tma_a,
        mTA,
        tma_a2,
        mTA2,
        mY,
        mYs,
        mGq,
        mGk,
        uW128_layout,
        aT_layout,
        fA_layout,
        nu1,
        nu,
        S,
        flags,
        hq,
        gwb,
        eps,
        T0,
        ntl,
        SW,
        SA,
        PDL,
        NOCL,
        MODE,
        SC,
        MF,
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


def _compile(SW: int, SA: int, PDL: bool, NOCL: bool, MODE: int, SC: int, MF: bool = False):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=256, symbol="N")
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
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        x3w_host,
        fa,
        fw,
        fa2,
        fv,
        fy,
        fys,
        *fg,
        I32(1),
        I32(1),
        I32(1),
        I32(0),
        I32(24),
        I32(6),
        F32(1e-6),
        I32(0),
        I32(1),
        stream,
        SW,
        SA,
        PDL,
        NOCL,
        MODE,
        SC,
        MF,
        options="--enable-tvm-ffi",
    )


_NSM = {}


def _plan(M: int, K: int, K2: int, N: int, nsm: int):
    nu = K // KW + (K2 + KW - 1) // KW
    mt = (M + 127) // 128
    base = mt * (N // BN)
    best = None
    for S in range(1, 9):
        if S > 1 and nu < 2 * S:
            break
        ncta = base * S
        cap = (
            nsm
            if S <= 2
            else min(nsm, {3: 126, 4: 128, 5: 120, 6: 108, 7: 98, 8: 96}[S] * nsm // 148)
        )
        waves = (ncta + cap - 1) // cap
        units = (nu + S - 1) // S
        t = waves * (6.0e-6 + units * 1.0e-6 + (0.8e-6 if S > 1 else 0.0))
        if best is None or t < best[0] * 0.97:
            best = (t, S)
    return best[1]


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
    cfg=None,
    t0=0,
    ncta=None,
    mfast=False,
):
    """``t0`` / ``ncta``: launch only the linear tiles t0 .. t0 + ncta - 1 (N tiles fastest; ``mfast``: m tiles fastest)."""
    M, K = a.shape
    N = w.shape[0]
    K2 = 0 if a2 is None else a2.shape[1]
    dev = a.device
    nsm = _NSM.get(dev.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        _NSM[dev.index] = nsm
    S = _plan(M, K, K2, N, nsm) if cfg is None else int(cfg)
    nu1 = K // KW
    nu = nu1 + (K2 + KW - 1) // KW
    if K2 == 0:
        a2, v = a, w
    flags = (1 if scatter else 0) + (2 if ys is not None else 0)
    if ys is None:
        ys = y
    SW, SA = 5, 4
    NOCL = S == 1
    MODE = 1 if variant == 0 else (2 if variant == 2 else 0)
    key = (SW, SA, bool(pdl), NOCL, MODE, S, bool(mfast), dev.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _compile(SW, SA, bool(pdl), NOCL, MODE, S, bool(mfast))
        _CACHE[key] = fn
    if ncta is None:
        ncta = (N // BN) * ((M + 127) // 128) - t0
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
        flags,
        int(hq),
        gate_blocks(variant, w.shape[0], hq),
        float(eps),
        int(t0),
        int(ncta),
    )
