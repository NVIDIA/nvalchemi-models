# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""three_term narrow-N engine for small M on narrow weights (o_dv / down): the 128-row tile engine with an N tile of BN (48 / 64 / 80) columns and split-K over a cluster, so more CTAs stream the one bf16 weight; the activation split on chip into three exact bf16 terms (TMEM A operand), three MMAs per 16-k step, 128-k partials promoted into fp32."""

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor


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
PRO_W = 2
WG = 4
PRO_A = 2
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
WARP_SPL = 11
NSPL = 4
NTHR = 32 * 15
KA = 32
A_ST = 128 * KA * 4
NACC = 2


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
def _epi_plain(
    sP: cute.Tensor,
    mY: cute.Tensor,
    tb: cute.Tensor,
    o: cute.Tensor,
    wi,
    lane,
    m0,
    ncol0,
    ncols,
    r,
    R,
    PS: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    SS: cutlass.Constexpr,
    CPP: cutlass.Constexpr,
):
    Mrow = mY.shape[0]
    ldy = cutlass.Int64(mY.stride[0])
    sbase = sP.iterator.toint()
    L = Mrow - m0
    if L > 128:
        L = I32(128)
    lo = (r * L) // R
    CR = ((r + 1) * L) // R - lo
    tb.fill(0.0)
    for cp in cutlass.range_constexpr((BN + 127) // 128):
        lc = lane + 32 * cp
        if lc > BN // 4 - 1:
            lc = I32(BN // 4 - 1)
        for cl0 in cutlass.range(wi, CR, CPP * NCW):
            for k in cutlass.range_constexpr(CPP):
                cl = cl0 + k * NCW
                if cl > CR - 1:
                    cl = CR - 1
                c = lo + cl
                lptr = cute.make_ptr(
                    F32, sbase + (4 * lc + c * PS) * 4, cute.AddressSpace.smem, assumed_align=16
                )
                if 4 * (lane + 32 * cp) < BN:
                    for q in cutlass.range_constexpr(SS):
                        if cutlass.const_expr(SS == 1):
                            cute.autovec_copy(
                                cute.make_tensor(lptr, cute.make_layout(4)), tb[None, q, k]
                            )
                        else:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.arch.map_dsmem_ptr(lptr, q), cute.make_layout(4)
                                ),
                                tb[None, q, k],
                            )
            for k in cutlass.range_constexpr(CPP):
                for i in cutlass.range_constexpr(4):
                    acc = tb[i, 0, k]
                    for q in cutlass.range_constexpr(1, SS):
                        acc = acc + tb[i, q, k]
                    o[i] = acc
                cl = cl0 + k * NCW
                m = m0 + lo + cl
                if (cl < CR) and (m < Mrow) and (4 * lane + 128 * cp < ncols):
                    gp = cute.make_ptr(
                        F32,
                        mY.iterator.toint()
                        + (cutlass.Int64(m) * ldy + cutlass.Int64(ncol0 + 128 * cp + 4 * lane)) * 4,
                        mY.memspace,
                        assumed_align=16,
                    )
                    cute.autovec_copy(o, cute.make_tensor(gp, cute.make_layout(4)))


@cute.kernel
def narrow_kernel(
    tiled_mma: cute.TiledMma,
    tma_w0: cute.CopyAtom,
    mTW0: cute.Tensor,
    tma_v0: cute.CopyAtom,
    mTV0: cute.Tensor,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_a2: cute.CopyAtom,
    mTA2: cute.Tensor,
    mY: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    uW_layout: cute.ComposedLayout,
    aT_layout: cute.ComposedLayout,
    fA_layout: cute.ComposedLayout,
    nu1: I32,
    nu: I32,
    S: I32,
    variant: I32,
    hq: I32,
    eps: F32,
    BN: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    EARLY: cutlass.Constexpr,
    K32: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    mt, ny, z = cute.arch.block_idx()
    if cutlass.const_expr(EARLY):
        if wi == WARP_W:
            cpasync.prefetch_descriptor(tma_w0)
            cpasync.prefetch_descriptor(tma_v0)
        if wi == WARP_A:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_a2)
    PS = BN + 4
    W = BN // 2
    CW = 16 if W % 16 == 0 else 8
    NCH = W // CW
    W_ST = BN * KW * 2
    NACC = 2
    NAB = 3
    ACS = BN
    A_COL = NACC * ACS

    kz = z
    wrow0 = ny * BN
    ohi = I32(BN)
    nleft = I32(mY.shape[1] - wrow0)
    if nleft < BN:
        ohi = nleft

    smem = cutlass.utils.SmemAllocator()
    region = smem.allocate(SW * W_ST + SA * A_ST, byte_alignment=1024)
    NBAR = 2 * SW + 2 * NAB + 2 * NACC + 2 * SA
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    W_FULL = 0
    W_EMPTY = SW
    A_FULL = 2 * SW
    A_EMPTY = 2 * SW + NAB
    ACC_FULL = 2 * SW + 2 * NAB
    ACC_EMPTY = ACC_FULL + NACC
    F_FULL = ACC_EMPTY + NACC
    F_EMPTY = F_FULL + SA
    mb = s_mb.iterator
    fA = cute.make_tensor(
        cute.recast_ptr(region + SW * W_ST, fA_layout.inner, dtype=F32), fA_layout.outer
    )

    w_piece_bytes = SW * BN * KW * 2
    w_t = []
    for p in cutlass.range_constexpr(1):
        w_t.append(  # noqa: PERF401
            cute.make_tensor(
                cute.recast_ptr(region + p * w_piece_bytes, uW_layout.inner, dtype=BF16),  # noqa: PERF401
                uW_layout.outer,
            )
        )

    u0 = (kz * nu) // SC
    nuc = ((kz + 1) * nu) // SC - u0
    if wi == WARP_W:
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SW):
                cute.arch.mbarrier_init(mb + W_FULL + i, 1)
                if cutlass.const_expr(EARLY):
                    cute.arch.mbarrier_init(mb + W_EMPTY + i, 1)
        cute.arch.mbarrier_init_fence()
        thr0e = tiled_mma.get_slice(0)
        twe = (tma_w0,)
        tve = (tma_v0,)
        mwe = (mTW0,)
        mve = (mTV0,)
        wse = []
        wge = []
        vge = []
        for p in cutlass.range_constexpr(1):
            a_s, a_g = cpasync.tma_partition(
                twe[p],
                0,
                cute.make_layout(1),
                cute.group_modes(w_t[p], 0, 3),
                cute.group_modes(
                    thr0e.partition_B(
                        cute.local_tile(cute.domain_offset((wrow0, 0), mwe[p]), (BN, KW), (0, None))
                    ),
                    0,
                    3,
                ),
            )
            _, b_g = cpasync.tma_partition(
                tve[p],
                0,
                cute.make_layout(1),
                cute.group_modes(w_t[p], 0, 3),
                cute.group_modes(
                    thr0e.partition_B(
                        cute.local_tile(cute.domain_offset((wrow0, 0), mve[p]), (BN, KW), (0, None))
                    ),
                    0,
                    3,
                ),
            )
            wse.append(a_s)
            wge.append(a_g)
            vge.append(b_g)
        for u in cutlass.range_constexpr(min(SW, PRO_W)):
            if u < nuc:
                ku = u0 + u
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + u, W_ST)
                if ku < nu1:
                    cute.copy(
                        twe[0], wge[0][None, ku], wse[0][None, u], tma_bar_ptr=mb + W_FULL + u
                    )
                else:
                    cute.copy(
                        tve[0], vge[0][None, ku - nu1], wse[0][None, u], tma_bar_ptr=mb + W_FULL + u
                    )
        if cutlass.const_expr(not EARLY):
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(SW):
                    cute.arch.mbarrier_init(mb + W_EMPTY + i, 1)
    if wi == WARP_A:
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(SA):
                cute.arch.mbarrier_init(mb + F_FULL + i, 1)
                if cutlass.const_expr(EARLY):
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
        if cutlass.const_expr(not EARLY):
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(SA):
                    cute.arch.mbarrier_init(mb + F_EMPTY + i, NCW // 2)
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(NAB):
            cute.arch.mbarrier_init(mb + A_FULL + i, NSPL)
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
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, BN)))

    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), CW),)
    st_tiler = ((cute.size(tAcc0, mode=[0, 0]), 16),)
    ld_atom = cute.make_copy_atom(
        tcgen05.Ld32x32bOp(tcgen05.Repetition.x16 if CW == 16 else tcgen05.Repetition.x8), F32
    )
    tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
    thr_ld = tld.get_slice(tid % 128)
    st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), F32)
    tst = tcgen05.make_tmem_copy(st_atom, cute.zipped_divide(tAcc0, st_tiler)[None, 0])
    thr_st = tst.get_slice(tid % 128)
    cC_epi = cute.zipped_divide(
        tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), epi_tiler
    )
    tLd_c = thr_ld.partition_D(cC_epi)
    tSt_c = thr_st.partition_S(
        cute.zipped_divide(
            tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, BN))), st_tiler
        )
    )
    qtr = wi // 4
    vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
    racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
    racc.fill(0.0)

    if wi == WARP_W:
        thr0 = tiled_mma.get_slice(0)
        tw = (tma_w0,)
        tv = (tma_v0,)
        mw = (mTW0,)
        mv = (mTV0,)
        ws_l = []
        wg_l = []
        vs_l = []
        vg_l = []
        for p in cutlass.range_constexpr(1):
            a_s, a_g = cpasync.tma_partition(
                tw[p],
                0,
                cute.make_layout(1),
                cute.group_modes(w_t[p], 0, 3),
                cute.group_modes(
                    thr0.partition_B(
                        cute.local_tile(cute.domain_offset((wrow0, 0), mw[p]), (BN, KW), (0, None))
                    ),
                    0,
                    3,
                ),
            )
            b_s, b_g = cpasync.tma_partition(
                tv[p],
                0,
                cute.make_layout(1),
                cute.group_modes(w_t[p], 0, 3),
                cute.group_modes(
                    thr0.partition_B(
                        cute.local_tile(cute.domain_offset((wrow0, 0), mv[p]), (BN, KW), (0, None))
                    ),
                    0,
                    3,
                ),
            )
            ws_l.append(a_s)
            wg_l.append(a_g)
            vs_l.append(b_s)
            vg_l.append(b_g)
        pro = min(SW, PRO_W)
        if pro > nuc:
            pro = nuc
        for u in cutlass.range(pro, nuc):
            ku = u0 + u
            if cutlass.const_expr(PDL):
                if u == pro:
                    cute.arch.griddepcontrol_wait()
            sw = u % SW
            if (u - pro) % WG == 0:
                ul = u + WG - 1
                if ul > nuc - 1:
                    ul = nuc - 1
                if ul >= SW:
                    _mwait(mb + W_EMPTY + ul % SW, ((ul // SW) - 1) % 2)
            if u >= SW:
                _mwait(mb + W_EMPTY + sw, ((u // SW) - 1) % 2)
            if u == 2:
                _mwait(mb + W_FULL, 0)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + W_FULL + sw, W_ST)
            if ku < nu1:
                cute.copy(tw[0], wg_l[0][None, ku], ws_l[0][None, sw], tma_bar_ptr=mb + W_FULL + sw)
            else:
                cute.copy(
                    tv[0], vg_l[0][None, ku - nu1], vs_l[0][None, sw], tma_bar_ptr=mb + W_FULL + sw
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
    elif wi == (WARP_MMA if K64 else -1):
        uW = tiled_mma.make_fragment_B(w_t[0])
        fA_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
        for u in cutlass.range(nuc):
            d = u % 2
            sw = u % SW
            ab = u % NAB
            acc = cute.make_tensor(tmem_ptr + d * ACS, acc_fake.layout)
            tA = []
            for p in cutlass.range_constexpr(3):
                tA.append(  # noqa: PERF401
                    cute.make_tensor(
                        cute.recast_ptr(
                            tmem_ptr + (A_COL + ab * 96 + p * 32),  # noqa: PERF401
                            dtype=fA_fake.element_type,
                        ),
                        fA_fake.layout,
                    )
                )
            _mwait(mb + W_FULL + sw, (u // SW) % 2)
            _mwait(mb + A_FULL + ab, (u // NAB) % 2)
            if u >= 2:
                _mwait(mb + ACC_EMPTY + d, ((u // 2) - 1) % 2)
            for t in cutlass.range_constexpr(3):
                for kb in cutlass.range_constexpr(KW // 16):
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, not (t == 0 and kb == 0))
                    cute.gemm(
                        tiled_mma, acc, tA[2 - t][None, None, kb, 0], uW[None, None, kb, sw], acc
                    )
            with cute.arch.elect_one():
                tcgen05.commit(mb + ACC_FULL + d)
                tcgen05.commit(mb + W_EMPTY + sw)
                tcgen05.commit(mb + A_EMPTY + ab)
    elif wi == WARP_MMA:
        uW = tiled_mma.make_fragment_B(w_t[0])
        fA_fake = tiled_mma.make_fragment_A(aT_layout.outer.shape)
        for pr in cutlass.range((nuc + 1) // 2):
            two = 2 * pr + 1 < nuc
            for leg in cutlass.range_constexpr(2):
                for d in cutlass.range_constexpr(2):
                    live = two
                    if cutlass.const_expr(d == 0):
                        live = True
                    if live:
                        u = 2 * pr + d
                        sw = u % SW
                        ab = u % NAB
                        acc = cute.make_tensor(tmem_ptr + d * ACS, acc_fake.layout)
                        tA = []
                        for p in cutlass.range_constexpr(3):
                            tA.append(
                                cute.make_tensor(
                                    cute.recast_ptr(
                                        tmem_ptr + (A_COL + ab * 96 + p * 32),
                                        dtype=fA_fake.element_type,
                                    ),
                                    fA_fake.layout,
                                )
                            )
                        if cutlass.const_expr(leg == 0):
                            _mwait(mb + W_FULL + sw, (u // SW) % 2)
                            _mwait(mb + A_FULL + ab, (u // NAB) % 2)
                            if pr >= 1:
                                _mwait(mb + ACC_EMPTY + d, 1)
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
                            _mwait(mb + ACC_EMPTY + d, 0)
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
                            tcgen05.commit(mb + ACC_FULL + d)
                            if cutlass.const_expr(leg == 1):
                                tcgen05.commit(mb + W_EMPTY + sw)
                                tcgen05.commit(mb + A_EMPTY + ab)
    elif wi >= WARP_SPL:
        x8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
        u8 = cute.make_rmem_tensor(cute.make_layout(8), U32)
        b8 = cute.make_rmem_tensor(cute.make_layout(8), BF16)
        wsrc = tSt_c[None, None, 0]
        ph = cute.make_rmem_tensor(wsrc.shape, F32)
        pm = cute.make_rmem_tensor(wsrc.shape, F32)
        pl = cute.make_rmem_tensor(wsrc.shape, F32)
        row = tLd_c[None, None, 0][0][0]
        fbase0 = cute.recast_ptr(region + SW * W_ST, dtype=F32).toint()
        for u in cutlass.range(nuc):
            sa = u % NAB
            for h in cutlass.range_constexpr(2):
                j = 2 * u + h
                sf = j % SA
                _mwait(mb + F_FULL + sf, (j // SA) % 2)
                _split_row(fbase0 + sf * A_ST, row, x8, u8, b8, ph, pm, pl, not (K32 or K64))
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + F_EMPTY + sf)
                if cutlass.const_expr(h == 0):
                    if u >= NAB:
                        _mwait(mb + A_EMPTY + sa, ((u // NAB) - 1) % 2)
                for p in cutlass.range_constexpr(3):
                    dst = thr_st.partition_D(
                        cute.zipped_divide(
                            cute.make_tensor(
                                tmem_ptr + (A_COL + sa * 96 + p * 32), acc_fake.layout
                            ),
                            st_tiler,
                        )
                    )
                    cute.copy(tst, (ph, pm, pl)[p], dst[None, None, h])
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + A_FULL + sa)
    elif wi < (NCW if K64 else 0):
        NV = cute.size(vt)
        vbuf = cute.make_rmem_tensor(cute.make_layout(NV * NCH), F32)
        vpipe = cute.make_tensor(
            vbuf.iterator, cute.append(cute.make_layout(vt.shape), cute.make_layout(NCH, stride=NV))
        )
        c0 = F32(2.0**-24)
        c1 = F32(0.0)
        if lane % 2 == 1:
            c0 = F32(0.0)
            c1 = F32(2.0**-24)
        for u in cutlass.range(nuc):
            d = u % 2
            tsrc = thr_ld.partition_S(
                cute.zipped_divide(cute.make_tensor(tmem_ptr + d * ACS, acc_fake.layout), epi_tiler)
            )
            _mwait(mb + ACC_FULL + d, (u // 2) % 2)
            for ch in cutlass.range_constexpr(NCH):
                cute.copy(tld, tsrc[None, None, qtr * NCH + ch], vpipe[None, None, ch])
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + ACC_EMPTY + d)
            for ch in cutlass.range_constexpr(NCH):
                for e in cutlass.range_constexpr(0, NV, 2):
                    t0, t1 = cute.arch.fma_packed_f32x2(
                        (vbuf[ch * NV + e], vbuf[ch * NV + e + 1]),
                        (c0, c1),
                        (vbuf[ch * NV + e], vbuf[ch * NV + e + 1]),
                    )
                    racc[e, ch], racc[e + 1, ch] = cute.arch.fma_packed_f32x2(
                        (t0, t1), (F32(1.0), F32(1.0)), (racc[e, ch], racc[e + 1, ch])
                    )
    elif wi < NCW:
        NV = cute.size(vt)
        vbuf = cute.make_rmem_tensor(cute.make_layout(NV * NCH), F32)
        vpipe = cute.make_tensor(
            vbuf.iterator, cute.append(cute.make_layout(vt.shape), cute.make_layout(NCH, stride=NV))
        )
        for pr in cutlass.range((nuc + 1) // 2):
            two = 2 * pr + 1 < nuc
            for leg in cutlass.range_constexpr(2):
                for d in cutlass.range_constexpr(2):
                    live = two
                    if cutlass.const_expr(d == 0):
                        live = True
                    if live:
                        tsrc = thr_ld.partition_S(
                            cute.zipped_divide(
                                cute.make_tensor(tmem_ptr + d * ACS, acc_fake.layout), epi_tiler
                            )
                        )
                        _mwait(mb + ACC_FULL + d, leg)
                        for ch in cutlass.range_constexpr(NCH):
                            cute.copy(tld, tsrc[None, None, qtr * NCH + ch], vpipe[None, None, ch])
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + d)
                        for ch in cutlass.range_constexpr(NCH):
                            for e in cutlass.range_constexpr(0, NV, 2):
                                racc[e, ch], racc[e + 1, ch] = cute.arch.fma_packed_f32x2(
                                    (vbuf[ch * NV + e], vbuf[ch * NV + e + 1]),
                                    (
                                        F32(1.0 if K32 else (2.0 if leg == 0 else -1.0)),
                                        F32(1.0 if K32 else (2.0 if leg == 0 else -1.0)),
                                    ),
                                    (racc[e, ch], racc[e + 1, ch]),
                                )

    if wi < NCW:
        v4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        sbase = cute.recast_ptr(region, dtype=F32).toint()
        for jj in cutlass.range_constexpr(NCH):
            c = tLd_c[None, None, qtr * NCH + jj][0]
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

    if cutlass.const_expr(True):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wi == 0:
            cute.arch.dealloc_tmem(tmem_ptr, 512)
        if wi < NCW:
            sP = cute.make_tensor(cute.recast_ptr(region, dtype=F32), cute.make_layout(128 * PS))
            o = cute.make_rmem_tensor(cute.make_layout(4), F32)
            CPP = 4 if SC <= 2 else (2 if SC <= 4 else 1)
            tb = cute.make_rmem_tensor(cute.make_layout((4, SC, CPP), stride=(1, 4, 4 * SC)), F32)
            _epi_plain(sP, mY, tb, o, wi, lane, mt * 128, wrow0, ohi, z, SC, PS, BN, SC, CPP)
        if cutlass.const_expr(not NOCL):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
    cute.arch.griddepcontrol_wait()


@cute.jit
def narrow_host(
    mA: cute.Tensor,
    mW: cute.Tensor,
    mA2: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    nu1: I32,
    nu: I32,
    S: I32,
    variant: I32,
    hq: I32,
    eps: F32,
    stream,
    BN: cutlass.Constexpr,
    SW: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    NOCL: cutlass.Constexpr,
    SC: cutlass.Constexpr,
    EARLY: cutlass.Constexpr,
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
        (128, BN),
        tcgen05.OperandSource.TMEM,
    )
    uW_layout = sm100_utils.make_smem_layout_b(tiled_mma, (128, BN, KW), BF16, SW)
    uW_one = cute.slice_(uW_layout, (None, None, None, 0))
    aT_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, BN, KW), BF16, 1)
    fA_layout = _f32_layout(SA)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_a, mTA = cpasync.make_tiled_tma_atom(op, mA, _f32_layout_one(), (128, KA))
    tma_a2, mTA2 = cpasync.make_tiled_tma_atom(op, mA2, _f32_layout_one(), (128, KA))
    tma_w0, mTW0 = cute.nvgpu.make_tiled_tma_atom_B(op, mW, uW_one, (128, BN, KW), tiled_mma)
    tma_v0, mTV0 = cute.nvgpu.make_tiled_tma_atom_B(op, mV, uW_one, (128, BN, KW), tiled_mma)
    M = mA.shape[0]
    N = mW.shape[0]
    grid = ((M + 127) // 128, (N + BN - 1) // BN, S)
    kern = narrow_kernel(
        tiled_mma,
        tma_w0,
        mTW0,
        tma_v0,
        mTV0,
        tma_a,
        mTA,
        tma_a2,
        mTA2,
        mY,
        mGq,
        mGk,
        uW_layout,
        aT_layout,
        fA_layout,
        nu1,
        nu,
        S,
        variant,
        hq,
        eps,
        BN,
        SW,
        SA,
        PDL,
        NOCL,
        SC,
        EARLY,
        K32,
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


def _compile(
    BN: int, SW: int, SA: int, PDL: bool, NOCL: bool, SC: int, EARLY: bool, K32: bool, K64: bool
):
    m = cute.sym_int64(symbol="M")
    k = cute.sym_int64(divisibility=64, symbol="K")
    k2 = cute.sym_int64(divisibility=32, symbol="K2")
    n = cute.sym_int64(divisibility=128, symbol="N")
    ny = cute.sym_int64(divisibility=128, symbol="NY")
    lda = cute.sym_int64(divisibility=64)
    ldw = cute.sym_int64(divisibility=64)
    lda2 = cute.sym_int64(divisibility=32)
    ldv = cute.sym_int64(divisibility=32)
    ldy = cute.sym_int64(divisibility=128)
    ng = cute.sym_int64(symbol="NG")
    fa = make_fake_tensor(F32, (m, k), stride=(lda, 1), assumed_align=16)
    fw = make_fake_tensor(BF16, (n, k), stride=(ldw, 1), assumed_align=16)
    fa2 = make_fake_tensor(F32, (m, k2), stride=(lda2, 1), assumed_align=16)
    fv = make_fake_tensor(BF16, (n, k2), stride=(ldv, 1), assumed_align=16)
    fy = make_fake_tensor(F32, (m, ny), stride=(ldy, 1), assumed_align=16)
    fg = [make_fake_tensor(F32, (ng,), stride=(1,), assumed_align=4) for _ in range(2)]
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        narrow_host,
        fa,
        fw,
        fa2,
        fv,
        fy,
        *fg,
        I32(1),
        I32(1),
        I32(1),
        I32(0),
        I32(24),
        F32(1e-6),
        stream,
        BN,
        SW,
        SA,
        PDL,
        NOCL,
        SC,
        EARLY,
        K32,
        K64,
        options="--enable-tvm-ffi",
    )


def gemm(variant, a, w, a2, v, y, pdl=False, cfg=(64, 8), k32=False, k64=False):
    """variant 1 (o_dv) / 3 (down): y = a @ w^T [+ a2 @ v^T], N tile BN, split-K S (cfg = (BN, S)); ``k32``: two independent 32-k windows per 64-k unit (12 MMAs, full-high split, plain round-to-nearest promotion) instead of the mirrored 16-MMA chain; ``k64`` (takes precedence): one 64-k window per unit (12 MMAs, one checkerboard-rounded promotion)."""
    M, K = a.shape
    K2 = 0 if a2 is None else a2.shape[1]
    nu1 = K // KW
    nu = nu1 + (K2 + KW - 1) // KW
    if K2 == 0:
        a2, v = a, w
    g = a.as_strided((a.numel(),), (1,), a.storage_offset())
    BN, S = cfg
    if 2 * BN + 3 * 96 > 512:
        raise ValueError(
            f"narrow N tile {BN}: two accumulator slots and three A buffers exceed TMEM"
        )
    if S > 1 and nu < 2 * S:
        S = max(1, nu // 2)
    SA = 8 if BN <= 64 else 6
    SW = max(2, min(10, (210 * 1024 - SA * A_ST) // (BN * KW * 2)))
    NOCL = S == 1
    EARLY = M > 64
    k64 = bool(k64)
    k32 = bool(k32) and not k64
    key = (BN, SW, SA, bool(pdl), NOCL, S, EARLY, k32, k64, a.device.index)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _compile(BN, SW, SA, bool(pdl), NOCL, S, EARLY, k32, k64)
        _CACHE[key] = fn
    fn(a, w, a2, v, y, g, g, nu1, nu, S, variant, 24, 1e-6)
