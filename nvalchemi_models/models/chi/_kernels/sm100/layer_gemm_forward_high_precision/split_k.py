# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term GEMM-phase engine (CuTe DSL, tcgen05): one bf16 weight operand used as given, the fp32 activation split on chip into three exact bf16 terms (A operand in TMEM), three MMAs per 16-k step into a truncating TMEM partial that is promoted every 64 k as a bias-clean mirrored chain (see three_term_split) into an fp32 register accumulator, split-K across a cluster reduced in a fixed order over DSMEM, fused fp32 epilogues (head RMSNorm, SiLU product) with the save / scatter stores done from the same tiles."""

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
KW = 128
PRO_W = 2
PRO_A = 2
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
NTHR = 32 * 11
KA = 32
ACHUNKS = KW // KA
A_ST = 128 * KA * 4
W_ST = 128 * KW * 2
NACC = 2
NA = 5
A_COL = 128 * NACC
PS = 132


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
    b8: cute.Tensor,
    ph: cute.Tensor,
    pm: cute.Tensor,
    pl: cute.Tensor,
    HALF_HI: cutlass.Constexpr = True,
):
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
def _st4(t: cute.Tensor, m, col, v: cute.Tensor):
    ld = cutlass.Int64(t.stride[0])
    gp = cute.make_ptr(
        F32,
        t.iterator.toint() + (cutlass.Int64(m) * ld + cutlass.Int64(col)) * 4,
        t.memspace,
        assumed_align=16,
    )
    cute.autovec_copy(v, cute.make_tensor(gp, cute.make_layout(4)))


@cute.jit
def _epilogue(
    sP: cute.Tensor,
    mY: cute.Tensor,
    mS: cute.Tensor,
    g4: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    m0,
    ycol,
    scol,
    r,
    R,
    nflag,
    eps: F32,
    NS: cutlass.Constexpr,
    SS: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    GATEC: cutlass.Constexpr = False,
):
    Mrow = mY.shape[0]
    sbase = sP.iterator.toint()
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
            lptr = cute.make_ptr(
                F32, sbase + (4 * lane + c * PS) * 4, cute.AddressSpace.smem, assumed_align=16
            )
            for s in cutlass.range_constexpr(NS):
                for q in cutlass.range_constexpr(SS):
                    if cutlass.const_expr(SS * NS == 1):
                        cute.autovec_copy(
                            cute.make_tensor(lptr, cute.make_layout(4)), tb[None, q, s, k]
                        )
                    else:
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.arch.map_dsmem_ptr(lptr, s * SS + q), cute.make_layout(4)
                            ),
                            tb[None, q, s, k],
                        )
        for k in cutlass.range_constexpr(CPP):
            for s in cutlass.range_constexpr(NS):
                for i in cutlass.range_constexpr(4):
                    acc = tb[i, 0, s, k]
                    for q in cutlass.range_constexpr(1, SS):
                        acc = acc + tb[i, q, s, k]
                    o[i, s] = acc
            cl = cl0 + k * NCW
            m = m0 + lo + cl
            ok = I32(0)
            if cl < CR:
                if m < Mrow:
                    ok = I32(1)
            if cutlass.const_expr(GATEC):
                if cutlass.const_expr(SAVE):
                    if ok == 1:
                        _st4(mS, m, scol + 4 * lane + 64 * (lane // 16), o[None, 0])
                for i in cutlass.range_constexpr(4):
                    up = cute.arch.shuffle_sync_down(o[i, 0], 16)
                    gt = o[i, 0]
                    o[i, 0] = (
                        gt * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True)) * up
                    )
                if lane >= 16:
                    ok = I32(0)
            elif cutlass.const_expr(NS == 2):
                if cutlass.const_expr(SAVE):
                    if ok == 1:
                        _st4(mS, m, scol + 4 * lane, o[None, 0])
                        _st4(mS, m, scol + 128 + 4 * lane, o[None, 1])
                for i in cutlass.range_constexpr(4):
                    gt = o[i, 0]
                    o[i, 0] = (
                        gt
                        * cute.arch.rcp_approx(F32(1.0) + cute.math.exp(-gt, fastmath=True))
                        * o[i, 1]
                    )
            else:
                if cutlass.const_expr(DO_NORM):
                    if cutlass.const_expr(SAVE):
                        if ok + nflag == 2:
                            _st4(mS, m, scol + 4 * lane, o[None, 0])
                    ss = (
                        o[0, 0] * o[0, 0]
                        + o[1, 0] * o[1, 0]
                        + o[2, 0] * o[2, 0]
                        + o[3, 0] * o[3, 0]
                    )
                    ss = cute.arch.warp_reduction_sum(ss)
                    if nflag == 1:
                        rs = cute.math.rsqrt(ss * F32(1.0 / DH) + eps, fastmath=True)
                        for i in cutlass.range_constexpr(4):
                            o[i, 0] = o[i, 0] * rs * g4[i]
            if ok == 1:
                _st4(mY, m, ycol + 4 * lane, o[None, 0])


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
    mS: cute.Tensor,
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
    NS: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    SCATTER: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    PULL1: cutlass.Constexpr,
    PULL2: cutlass.Constexpr,
    GATEC: cutlass.Constexpr,
    K32: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    nt, mt, z = cute.arch.block_idx()
    sg = z // SC
    kz = z - sg * SC
    nb = nt * NS + sg

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(SW * W_ST + SA * A_ST, byte_alignment=1024)
    NBAR = 2 * SW + 2 * NA + 2 * NACC + 2 * SA
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    W_FULL = 0
    W_EMPTY = SW
    A_FULL = 2 * SW
    A_EMPTY = 2 * SW + NA
    ACC_FULL = 2 * SW + 2 * NA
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
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SW):
                cute.arch.mbarrier_init(mb + W_FULL + i, 1)
        cute.arch.mbarrier_init_fence()
        thr0e = tiled_mma.get_slice(0)
        wse, wge = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t, 0, 3),
            cute.group_modes(thr0e.partition_B(cute.local_tile(mTW, (128, KW), (nb, None))), 0, 3),
        )
        vse, vge = cpasync.tma_partition(
            tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t, 0, 3),
            cute.group_modes(thr0e.partition_B(cute.local_tile(mTV, (128, KW), (nb, None))), 0, 3),
        )
        for u in cutlass.range_constexpr(min(SW, PRO_W)):
            if u < nuc:
                ku = u0 + u
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + u, W_ST)
                if ku < nu1:
                    cute.copy(tma_w, wge[None, ku], wse[None, u], tma_bar_ptr=mb + W_FULL + u)
                else:
                    cute.copy(tma_v, vge[None, ku - nu1], vse[None, u], tma_bar_ptr=mb + W_FULL + u)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SW):
                cute.arch.mbarrier_init(mb + W_EMPTY + i, 1)
    if wi == WARP_A:
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(mb + F_FULL + i, 1)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(True):
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            gAe = cute.local_tile(mTA, (128, KA), (mt, None))
            gA2e = cute.local_tile(mTA2, (128, KA), (mt, None))
            for j in cutlass.range_constexpr(min(SA, PRO_A)):
                if j < ACHUNKS * nuc:
                    kc = ACHUNKS * u0 + j
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + j, A_ST)
                    if kc < ACHUNKS * nu1:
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
                            cute.group_modes(gA2e[None, None, kc - ACHUNKS * nu1], 0, 2),
                        )
                        cute.copy(tma_a2, tAg2e, tAs2e, tma_bar_ptr=mb + F_FULL + j)
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(mb + F_EMPTY + i, NCW // 2)
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(NA):
            cute.arch.mbarrier_init(mb + A_FULL + i, NCW // 2)
            cute.arch.mbarrier_init(mb + A_EMPTY + i, 1)
        for i in cutlass.range_constexpr(NACC):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, NCW)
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
    racc = cute.make_rmem_tensor((cute.size(vt), 4), F32)
    racc.fill(0.0)

    g4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    g4.fill(1.0)
    nflag = I32(0)
    ycol = nt * 128
    scol = I32(0)
    if cutlass.const_expr(NS == 2):
        scol = nt * 256
    if cutlass.const_expr(GATEC):
        ycol = nt * 64
        scol = (nt // 2) * 256 + (nt % 2) * 64
    if cutlass.const_expr(DO_NORM):
        if nb < hq:
            nflag = I32(1)
            scol = nb * 128
            if wi < NCW:
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.make_ptr(
                            F32, mGq.iterator.toint() + 16 * lane, mGq.memspace, assumed_align=16
                        ),
                        cute.make_layout(4),
                    ),
                    g4,
                )
        if (nb >= hq + gwb) and (nb < 2 * hq + gwb):
            nflag = I32(1)
            scol = (nb - gwb) * 128
            if wi < NCW:
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.make_ptr(
                            F32, mGk.iterator.toint() + 16 * lane, mGk.memspace, assumed_align=16
                        ),
                        cute.make_layout(4),
                    ),
                    g4,
                )
        if cutlass.const_expr(SCATTER):
            sh = I32(0)
            if nb >= hq:
                sh = sh + hq
            if nb >= 2 * hq + gwb:
                sh = sh + hq
            if nb >= 3 * hq + gwb:
                sh = sh + hq
            ycol = (nb + sh) * 128

    if wi == WARP_W:
        thr0 = tiled_mma.get_slice(0)
        ws_l, wg_l = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t, 0, 3),
            cute.group_modes(thr0.partition_B(cute.local_tile(mTW, (128, KW), (nb, None))), 0, 3),
        )
        vs_l, vg_l = cpasync.tma_partition(
            tma_v,
            0,
            cute.make_layout(1),
            cute.group_modes(w_t, 0, 3),
            cute.group_modes(thr0.partition_B(cute.local_tile(mTV, (128, KW), (nb, None))), 0, 3),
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
                cute.copy(tma_w, wg_l[None, ku], ws_l[None, sw], tma_bar_ptr=mb + W_FULL + sw)
            else:
                cute.copy(tma_v, vg_l[None, ku - nu1], vs_l[None, sw], tma_bar_ptr=mb + W_FULL + sw)
        if cutlass.const_expr(PDL):
            if pro == nuc:
                cute.arch.griddepcontrol_wait()
    elif wi == WARP_A:
        gA = cute.local_tile(mTA, (128, KA), (mt, None))
        gA2 = cute.local_tile(mTA2, (128, KA), (mt, None))
        jstart = I32(0)
        if cutlass.const_expr(True):
            jstart = I32(min(SA, PRO_A))
            if jstart > ACHUNKS * nuc:
                jstart = ACHUNKS * nuc
        for j in cutlass.range(jstart, ACHUNKS * nuc):
            sf = j % SA
            if j >= SA:
                _mwait(mb + F_EMPTY + sf, ((j // SA) - 1) % 2)
            kc = ACHUNKS * u0 + j
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + F_FULL + sf, A_ST)
            if kc < ACHUNKS * nu1:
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
                    cute.group_modes(gA2[None, None, kc - ACHUNKS * nu1], 0, 2),
                )
                cute.copy(tma_a2, tAg2, tAs2, tma_bar_ptr=mb + F_FULL + sf)
    elif wi == WARP_MMA:
        uW = tiled_mma.make_fragment_B(w_t)
        fA_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
        for u in cutlass.range(nuc):
            sw = u % SW
            _mwait(mb + W_FULL + sw, (u // SW) % 2)
            for wh in cutlass.range_constexpr(ACHUNKS // 2):
                wdx = (ACHUNKS // 2) * u + wh
                slot = wdx % NACC
                acc = cute.make_tensor(tmem_ptr + slot * 128, acc_fake.layout)
                tAc = []
                sas = []
                for c in cutlass.range_constexpr(2):
                    jh = ACHUNKS * u + 2 * wh + c
                    sa = jh % NA
                    _mwait(mb + A_FULL + sa, (jh // NA) % 2)
                    tA = []
                    for p in cutlass.range_constexpr(3):
                        tA.append(  # noqa: PERF401
                            cute.make_tensor(
                                cute.recast_ptr(
                                    tmem_ptr + (A_COL + sa * 48 + p * 16),  # noqa: PERF401
                                    dtype=fA_fake.element_type,
                                ),
                                fA_fake.layout,
                            )
                        )
                    tAc.append(tA)
                    sas.append(sa)
                if cutlass.const_expr(K64):
                    if wdx >= NACC:
                        _mwait(mb + ACC_EMPTY + slot, ((wdx // NACC) - 1) % 2)
                    for t in cutlass.range_constexpr(3):
                        for kb in cutlass.range_constexpr(4):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, not (t == 0 and kb == 0))
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tAc[kb // 2][2 - t][None, None, kb % 2, 0],
                                uW[None, None, 4 * wh + kb, sw],
                                acc,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + ACC_FULL + slot)
                for leg in cutlass.range_constexpr(0 if K64 else 2):
                    if cutlass.const_expr(K32):
                        if cutlass.const_expr(leg == 0):
                            if wdx >= NACC:
                                _mwait(mb + ACC_EMPTY + slot, 1)
                        else:
                            _mwait(mb + ACC_EMPTY + slot, 0)
                        for t in cutlass.range_constexpr(3):
                            for ki in cutlass.range_constexpr(2):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, not (t == 0 and ki == 0))
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tAc[leg][2 - t][None, None, ki, 0],
                                    uW[None, None, 4 * wh + 2 * leg + ki, sw],
                                    acc,
                                )
                    elif cutlass.const_expr(leg == 0):
                        if wdx >= NACC:
                            _mwait(mb + ACC_EMPTY + slot, 1)
                        for t in cutlass.range_constexpr(3):
                            for kb in cutlass.range_constexpr(4):
                                if cutlass.const_expr(t != 0 or kb < 3):
                                    tiled_mma.set(
                                        tcgen05.Field.ACCUMULATE, not (kb == 0 and t == 0)
                                    )
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tAc[kb // 2][2 - t][None, None, kb % 2, 0],
                                        uW[None, None, 4 * wh + kb, sw],
                                        acc,
                                    )
                    else:
                        _mwait(mb + ACC_EMPTY + slot, 0)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        tiled_mma.set(tcgen05.Field.NEGATE_B, True)
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tAc[1][2][None, None, 1, 0],
                            uW[None, None, 4 * wh + 3, sw],
                            acc,
                        )
                        for kq in cutlass.range_constexpr(4):
                            kb = 3 - kq
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tAc[kb // 2][0][None, None, kb % 2, 0],
                                uW[None, None, 4 * wh + kb, sw],
                                acc,
                            )
                        tiled_mma.set(tcgen05.Field.NEGATE_B, False)
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + ACC_FULL + slot)
                with cute.arch.elect_one():
                    tcgen05.commit(mb + A_EMPTY + sas[0])
                    tcgen05.commit(mb + A_EMPTY + sas[1])
            with cute.arch.elect_one():
                tcgen05.commit(mb + W_EMPTY + sw)
    else:
        x8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        u8 = cute.make_rmem_tensor(cute.make_layout(8), U32)
        b8 = cute.make_rmem_tensor(cute.make_layout(8), BF16)
        wsrc = tSt_c[None, None, 0]
        ph = cute.make_rmem_tensor(wsrc.shape, F32)
        pm = cute.make_rmem_tensor(wsrc.shape, F32)
        pl = cute.make_rmem_tensor(wsrc.shape, F32)
        row = tLd_c[None, None, 0][0][0]
        fbase0 = cute.recast_ptr(region + SW * W_ST, dtype=F32).toint()
        nwin = (ACHUNKS // 2) * nuc
        ckv = cute.make_rmem_tensor(cute.make_layout(cute.size(vt)), F32)
        for e in cutlass.range_constexpr(cute.size(vt)):
            ckv[e] = F32(2.0**-24) if e % 2 == 0 else F32(0.0)
        if lane % 2 == 1:
            for e in cutlass.range_constexpr(cute.size(vt)):
                ckv[e] = F32(0.0) if e % 2 == 0 else F32(2.0**-24)
        for w in cutlass.range(nwin + 1):
            if w < nwin:
                j = 2 * w + half
                sa = j % NA
                sf = j % SA
                _mwait(mb + F_FULL + sf, (j // SA) % 2)
                if j >= NA:
                    _mwait(mb + A_EMPTY + sa, ((j // NA) - 1) % 2)
                _split_row(fbase0 + sf * A_ST, row, x8, u8, b8, ph, pm, pl, not (K32 or K64))
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + sf)
                for p in cutlass.range_constexpr(3):
                    dst = thr_st.partition_D(
                        cute.zipped_divide(
                            cute.make_tensor(
                                tmem_ptr + (A_COL + sa * 48 + p * 16), acc_fake.layout
                            ),
                            epi_tiler,
                        )
                    )
                    cute.copy(tst, (ph, pm, pl)[p], dst[None, None, 0])
                cute.arch.fence_view_async_tmem_store()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + A_FULL + sa)
            if w >= 1:
                pslot = (w - 1) % NACC
                tsrc = thr_ld.partition_S(
                    cute.zipped_divide(
                        cute.make_tensor(tmem_ptr + pslot * 128, acc_fake.layout), epi_tiler
                    )
                )
                for leg in cutlass.range_constexpr(1 if K64 else 2):
                    if cutlass.const_expr(K64):
                        _mwait(mb + ACC_FULL + pslot, ((w - 1) // NACC) % 2)
                    else:
                        _mwait(mb + ACC_FULL + pslot, leg)
                    for ch in cutlass.range_constexpr(4):
                        cute.copy(tld, tsrc[None, None, half * 4 + ch], vt)
                        vtf = cute.make_tensor(vt.iterator, cute.make_layout(cute.size(vt)))
                        if cutlass.const_expr(K64):
                            for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                                vtf[e], vtf[e + 1] = cute.arch.fma_packed_f32x2(
                                    (vtf[e], vtf[e + 1]), (ckv[e], ckv[e + 1]), (vtf[e], vtf[e + 1])
                                )
                        for e in cutlass.range_constexpr(0, cute.size(vt), 2):
                            racc[e, ch], racc[e + 1, ch] = cute.arch.add_packed_f32x2(
                                (racc[e, ch], racc[e + 1, ch]), (vtf[e], vtf[e + 1])
                            )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + pslot)

    if wi < NCW:
        v4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        sbase = cute.recast_ptr(region, dtype=F32).toint()
        for jj in cutlass.range_constexpr(4):
            c = tLd_c[None, None, half * 4 + jj][0]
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
    if cutlass.const_expr(NOCL):
        cute.arch.barrier()
    else:
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 512)

    if wi < NCW:
        sP = cute.make_tensor(cute.recast_ptr(region, dtype=F32), cute.make_layout(128 * PS))
        R = S * NS
        o = cute.make_rmem_tensor(cute.make_layout((4, NS), stride=(1, 4)), F32)
        for SSv in cutlass.range_constexpr(SC, SC + 1):
            if S == SSv:
                CPP = (4 if SSv <= 2 else (2 if SSv <= 4 else 1)) // NS
                if cutlass.const_expr(PULL1):
                    CPP = 1
                if cutlass.const_expr(GATEC and SSv <= 2):
                    CPP = 2
                if cutlass.const_expr(PULL2):
                    CPP = 2
                tb = cute.make_rmem_tensor(
                    cute.make_layout((4, SSv, NS, CPP), stride=(1, 4, 4 * SSv, 4 * SSv * NS)), F32
                )
                _epilogue(
                    sP,
                    mY,
                    mS,
                    g4,
                    tb,
                    o,
                    wi,
                    lane,
                    mt * 128,
                    ycol,
                    scol,
                    z,
                    R,
                    nflag,
                    eps,
                    NS,
                    SSv,
                    CPP,
                    DO_NORM,
                    SAVE,
                    GATEC,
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
    mS: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    nu1: I32,
    nu: I32,
    S: I32,
    hq: I32,
    gwb: I32,
    eps: F32,
    stream,
    NS: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    DO_NORM: cutlass.Constexpr,
    SAVE: cutlass.Constexpr,
    SCATTER: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    PULL1: cutlass.Constexpr,
    PULL2: cutlass.Constexpr,
    GATEC: cutlass.Constexpr,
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
    uW_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, 128, KW), BF16, SW)
    uW_one = cute.slice_(uW_layout, (None, None, None, 0))
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, 128, KW), BF16, 1)
    fA_layout = _f32_layout(SA)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _f32_layout_one(), (128, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _f32_layout_one(), (128, KA))
    mWt = mW
    if cutlass.const_expr(GATEC):
        ldw = mW.stride[0]
        mWt = cute.make_tensor(
            mW.iterator,
            cute.make_layout(
                ((64, 2, 2, mW.shape[0] // 256), mW.shape[1]),
                stride=((ldw, 128 * ldw, 64 * ldw, 256 * ldw), 1),
            ),
        )
    tma_w, mTW = cute.nvgpu.make_tiled_tma_atom_B(op, mWt, uW_one, (128, 128, KW), tiled_mma)
    tma_v, mTV = cute.nvgpu.make_tiled_tma_atom_B(op, mV, uW_one, (128, 128, KW), tiled_mma)
    M = mA.shape[0]
    N = mW.shape[0]
    grid = (N // (128 * NS), (M + 127) // 128, S * NS)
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
        mS,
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
        NS,
        SW,
        SA,
        PDL,
        NOCL,
        DO_NORM,
        SAVE,
        SCATTER,
        SC,
        PULL1,
        PULL2,
        GATEC,
        K32,
        K64,
    )
    if cutlass.const_expr(NOCL):
        kern.launch(grid=grid, block=(NTHR, 1, 1), stream=stream, min_blocks_per_mp=1, use_pdl=PDL)
    else:
        kern.launch(
            grid=grid,
            block=(NTHR, 1, 1),
            cluster=(1, 1, S * NS),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=PDL,
        )


_CACHE = {}


def _compile(
    NS,
    SW,
    SA,
    PDL,
    NOCL,
    DO_NORM,
    SAVE,
    SCATTER,
    SC,
    PULL1,
    PULL2,
    GATEC=False,
    K32=False,
    K64=False,
):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=128, symbol="N")
    ny = cute.sym_int64(divisibility=128, symbol="NY")
    ns = cute.sym_int64(divisibility=128, symbol="NSV")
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
        stream,
        NS,
        SW,
        SA,
        PDL,
        NOCL,
        DO_NORM,
        SAVE,
        SCATTER,
        SC,
        PULL1,
        PULL2,
        GATEC,
        K32,
        K64,
        options="--enable-tvm-ffi",
    )


_NSM = {}


def _nsm(dev):
    n = _NSM.get(dev.index)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _NSM[dev.index] = n
    return n


def _plan(NS: int, M: int, K: int, K2: int, N: int, nsm: int):
    nu = (K + KW - 1) // KW + (K2 + KW - 1) // KW
    mt = (M + 127) // 128
    base = mt * (N // (128 * NS))
    best = None
    for S in range(1, 9):
        R = S * NS
        if R > 8 or (S > 1 and nu < 2 * S):
            break
        ncta = base * R
        cap = (
            nsm
            if R <= 2
            else min(nsm, {3: 126, 4: 128, 5: 120, 6: 108, 7: 98, 8: 96}[R] * nsm // 148)
        )
        waves = (ncta + cap - 1) // cap
        units = (nu + S - 1) // S
        t = waves * (6.0e-6 + units * 0.45e-6 + (0.6e-6 if S > 1 else 0.0))
        if best is None or t < best[0] * 0.97:
            best = (t, S)
    return best[1]


def gemm(
    phase,
    a,
    w,
    a2,
    w2,
    g_q,
    g_k,
    hq,
    eps,
    y,
    ys,
    *,
    pdl=False,
    scatter=False,
    cfg=None,
    k32=False,
    k64=False,
):
    """phase 0 qkv_norm, 1 o_dv, 2 gate_up, 3 down; ys = the save output or None; ``k32``: two independent 32-k windows per 64-k window (12 MMAs, full-high split, plain round-to-nearest promotion) instead of the mirrored 16-MMA chain; ``k64`` (takes precedence): one 12-MMA window per 64 k with one checkerboard-rounded promotion."""
    M, K = a.shape
    N = w.shape[0]
    K2 = 0 if a2 is None else a2.shape[1]
    GATEC = (
        phase == 2
        and K2 == 0
        and ((K == 768 and N == 6144 and 128 <= M <= 384) or (K == 1024 and N == 8192 and M == 256))
    )
    NS = 1 if GATEC else (2 if phase == 2 else 1)
    S = _plan(NS, M, K, K2, N, _nsm(a.device)) if cfg is None else int(cfg)
    nu1 = (K + KW - 1) // KW
    nu = nu1 + (K2 + KW - 1) // KW
    if K2 == 0:
        a2, w2 = a, w
    save = ys is not None
    if not save:
        ys = y
    if g_q is None:
        g_q = g_k = a.as_strided((a.numel(),), (1,), a.storage_offset())
    SW, SA = 3, 8
    NOCL = S * NS == 1
    pull1 = (
        phase == 2
        and save
        and K2 == 0
        and M == 128
        and ((K == 768 and N == 6144) or (K == 1024 and N == 8192))
    )
    pull2 = phase == 0 and save and K2 == 0 and M == 256 and N == 3584 and (K == 768 or K == 1024)
    k64 = bool(k64)
    k32 = bool(k32) and not k64
    key = (
        NS,
        SW,
        SA,
        bool(pdl),
        NOCL,
        phase == 0,
        save,
        bool(scatter),
        S,
        pull1,
        pull2,
        GATEC,
        k32,
        k64,
        a.device.index,
    )
    fn = _CACHE.get(key)
    if fn is None:
        fn = _compile(
            NS,
            SW,
            SA,
            bool(pdl),
            NOCL,
            phase == 0,
            save,
            bool(scatter),
            S,
            pull1,
            pull2,
            GATEC,
            k32,
            k64,
        )
        _CACHE[key] = fn
    fn(a, w, a2, w2, y, ys, g_q, g_k, nu1, nu, S, int(hq), gate_blocks(phase, N, hq), float(eps))
