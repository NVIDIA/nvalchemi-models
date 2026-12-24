# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
U32 = cutlass.Uint32

_VARIANT = globals().get("_VARIANT", {})


W_BM = 128
W_BN = 256
W_BKL = 32
W_BKB = 64
S_A = _VARIANT.get("S_A", 3)
S_B = _VARIANT.get("S_B", 5)
S_16 = _VARIANT.get("S_16", 3)
U_SPL = _VARIANT.get("U_SPL", 3)
EPI_WARPS = 8
SPL_WARPS = 4
SPL_WARP0 = 8
TMA_WARP = 12
MMA_WARP = 13
TMB_WARP = 14
NTHR = 512
REG_EPI = 184
REG_OTHER = 96
REG_DMA = _VARIANT.get("REG_DMA", 48)
REG_IDLE = _VARIANT.get("REG_IDLE", 24)
EPI_BAR = 6
MAX_SP = 8
W_EPI = 16
W_EPI_ROWS = 32
W_BOX = 2 * W_EPI
EPI_NB = _VARIANT.get("EPI_NB", 1)
GROUP_M = 4
NARROW_NT = 8
CL = 4
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000


def _w_f32_layout(rows: int, kmajor: bool, staged: bool = True, nst: int = S_A):
    shape = (rows, W_BKL, nst) if staged else (rows, W_BKL)
    if kmajor:
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
        return cute.tile_to_shape(atom, shape, (0, 1, 2) if staged else (0, 1))
    stride = (1, rows, rows * W_BKL) if staged else (1, rows)
    return cute.make_composed_layout(
        cute.make_swizzle(0, 4, 3), 0, cute.make_layout(shape, stride=stride)
    )


def _w_v8(dtype, rows: int, kmajor: bool, nthr: int):
    """nthr-thread tiler of a (rows, k) block in 8-element vectors along the contiguous mode (K-major: threads run down the rows, conflict-free against the 128 B-swizzled fp32 rows and the swizzled bf16 UMMA rows)."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128)
    if kmajor:
        tr = min(rows, nthr)
        return cute.make_tiled_copy_tv(
            atom, cute.make_layout((tr, nthr // tr), stride=(1, tr)), cute.make_layout((1, 8))
        )
    tm = rows // 8
    return cute.make_tiled_copy_tv(
        atom, cute.make_layout((tm, nthr // tm), stride=(1, tm)), cute.make_layout((8, 1))
    )


@cute.jit
def _w_split_h(
    src: cute.Tensor,
    dh: cute.Tensor,
    rx: cute.Tensor,
    rr: cute.Tensor,
    bh: cute.Tensor,
    uh: cute.Tensor,
):
    """Phase h over all of the thread's vectors (independent RNE / residual chains overlap): fp32 ring slot -> rx, a_h = rn_bf16(a) -> dh, rr = a - a_h (exact)."""
    nm = cute.size(src.shape[1])
    nk = cute.size(src.shape[2])
    nw = cute.size(bh) // 2
    bu = cute.recast_tensor(bh, U32)
    uf = cute.recast_tensor(uh, F32)
    for m in cutlass.range_constexpr(nm):
        for k in cutlass.range_constexpr(nk):
            cute.autovec_copy(src[None, m, k], rx[None, m * nk + k])
    x = rx.load()
    bh.store(x.to(BF16))
    for m in cutlass.range_constexpr(nm):
        for k in cutlass.range_constexpr(nk):
            cute.autovec_copy(bh[None, m * nk + k], dh[None, m, k])
    for i in cutlass.range_constexpr(nw):
        w = bu[i]
        uh[2 * i] = w << 16
        uh[2 * i + 1] = w & U32(0xFFFF0000)
    rr.store(x - uf.load())


@cute.jit
def _w_split_lu(
    rr: cute.Tensor, dm: cute.Tensor, dl: cute.Tensor, bh: cute.Tensor, uh: cute.Tensor
):
    """Phases l and ul: a_l = rn_bf16(rr) -> dm, a_ul = rr - a_l (exact, <= 8 significant bits) -> dl."""
    nm = cute.size(dm.shape[1])
    nk = cute.size(dm.shape[2])
    nw = cute.size(bh) // 2
    bu = cute.recast_tensor(bh, U32)
    uf = cute.recast_tensor(uh, F32)
    r = rr.load()
    bh.store(r.to(BF16))
    for m in cutlass.range_constexpr(nm):
        for k in cutlass.range_constexpr(nk):
            cute.autovec_copy(bh[None, m * nk + k], dm[None, m, k])
    for i in cutlass.range_constexpr(nw):
        w = bu[i]
        uh[2 * i] = w << 16
        uh[2 * i + 1] = w & U32(0xFFFF0000)
    lo = r - uf.load()
    bh.store(lo.to(BF16))
    for m in cutlass.range_constexpr(nm):
        for k in cutlass.range_constexpr(nk):
            cute.autovec_copy(bh[None, m * nk + k], dl[None, m, k])


@cute.jit
def _w_promote(
    tld: cute.TiledCopy,
    src: cute.Tensor,
    half,
    vt: cute.Tensor,
    racc: cute.Tensor,
    nch: cutlass.Constexpr,
):
    """racc += TMEM partial (this thread's row, chunks 2 j + half)."""
    for j in cutlass.range_constexpr(nch):
        cute.copy(tld, src[None, None, 2 * j + half], vt)
        for e in cutlass.range_constexpr(cute.size(vt)):
            racc[e, j] = racc[e, j] + vt[e]


@cute.jit
def _w_promote_init(
    tld: cute.TiledCopy,
    src: cute.Tensor,
    half,
    vt: cute.Tensor,
    racc: cute.Tensor,
    nch: cutlass.Constexpr,
):
    for j in cutlass.range_constexpr(nch):
        cute.copy(tld, src[None, None, 2 * j + half], vt)
        for e in cutlass.range_constexpr(cute.size(vt)):
            racc[e, j] = vt[e]


def _w_epi_layout(nbuf: int):
    """fp32 epilogue staging boxes (32 rows x W_BOX columns, 128-byte rows) x nbuf, 128-byte swizzle (16-byte chunk ^= row & 7): the 32 lanes' 64-byte row halves are written bank-conflict free and the box is a SWIZZLE_128B TMA store source."""
    atom = cute.make_layout((W_EPI_ROWS, W_BOX), stride=(W_BOX, 1))
    if nbuf == 0:
        return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, atom)
    return cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((W_EPI_ROWS, W_BOX, nbuf), stride=(W_BOX, 1, W_EPI_ROWS * W_BOX)),
    )


@cute.jit
def _w_store_tma(
    tma_c: cute.CopyAtom,
    mTC: cute.Tensor,
    sE: cute.Tensor,
    racc: cute.Tensor,
    quarter,
    lane,
    half,
    rblk,
    cblk,
    nch: cutlass.Constexpr,
):
    """Epilogue: the two warps of one TMEM lane quarter hold the two 16-column halves (half 0 / 1) of every 32-column block of their 32 rows; per block they fill one of the quarter's EPI_NB smem boxes (32 x W_BOX, used in turn) -> one TMA bulk store of full 128-byte rows (rows / columns past M / N clipped by the TMA unit)."""
    for j in cutlass.range_constexpr(nch):
        b = quarter * EPI_NB + (j % EPI_NB)
        if half == 0:
            if lane == 0:
                cute.arch.cp_async_bulk_wait_group(EPI_NB - 1, read=True)
        cute.arch.barrier(barrier_id=1 + quarter, number_of_threads=64)
        dst = cute.local_tile(sE[None, None, b], (W_EPI_ROWS, W_EPI), (0, half))
        cute.autovec_copy(racc[None, j], dst[lane, None])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=1 + quarter, number_of_threads=64)
        if half == 0:
            if lane == 0:
                tCs, tCg = cpasync.tma_partition(
                    tma_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sE[None, None, b], 0, 2),
                    cute.group_modes(
                        cute.local_tile(mTC, (W_EPI_ROWS, W_BOX), (rblk, cblk + j)), 0, 2
                    ),
                )
                cute.copy(tma_c, tCs, tCg, cache_policy=cutlass.Int64(L2_EVICT_FIRST))
                cute.arch.cp_async_bulk_commit_group()


def _tile_mn(t, mtp, ntn):
    """Raster."""
    nar = cutlass.min(NARROW_NT + 1 - cutlass.min(ntn, NARROW_NT + 1), 1)
    gsz = GROUP_M - (GROUP_M - 1) * nar
    grp = t // (gsz * ntn)
    first = grp * gsz
    gm = cutlass.min(mtp - first, gsz)
    idx = t - grp * (gsz * ntn)
    n = idx // gm
    flip = (grp % 2) * (1 - nar)
    return first + idx % gm, n + flip * (ntn - 1 - 2 * n)


KB_ALIGN = 2


@cute.jit
def _entry(it, cid, ncl, n_full, nkl, S, mtp, ntn):
    """Work entry `it` of cluster `cid`: entries [0, n_full) are full tiles t = cid + it * ncl (all k blocks); entry n_full + q (tail-split mode only) is K-part p = cid + q ncl of the flat list of S RM parts: K-part h = p % S of tail tile n_full * ncl + p // S, i.e."""
    is_part = cutlass.min(cutlass.max(it - n_full + 1, 0), 1)
    p = (cid + (it - n_full) * ncl) * is_part
    sidx = p // S
    t = (cid + it * ncl) * (1 - is_part) + (n_full * ncl + sidx) * is_part
    h = (p % S) * is_part
    nku = nkl // KB_ALIGN
    kb0 = ((h * nku) // S) * KB_ALIGN
    nk = nkl * (1 - is_part) + is_part * ((((h + 1) * nku) // S) * KB_ALIGN - kb0)
    mp, nb = _tile_mn(t, mtp, ntn)
    return mp, nb, kb0, nk, is_part, h, sidx


@cute.kernel
def three_term_tail_reduce8_kernel(
    mWS: cute.Tensor, mC: cute.Tensor, mtp: I32, ntn: I32, FR: I32, ncl: I32, RM: I32, S: I32
):
    """Few K-parts (S <= 3): y[tail tile s] = ws[part 0, s] (fixed order, fp32 round-to-nearest adds)."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    M = mC.shape[0]
    N = mC.shape[1]
    RB = (CL * W_BM) // W_EPI_ROWS
    s = bid // RB
    q = bid % RB
    mp, nb = _tile_mn(FR * ncl + s, mtp, ntn)
    cq = tid % (W_BN // 4)
    rr = tid // (W_BN // 4)
    col = nb * W_BN + cq * 4
    ldc = cute.crd2idx((1, 0), mC.layout)
    ws_base = mWS.iterator.toint()
    c_base = mC.iterator.toint()
    wrow0 = (s * (CL * W_BM) + q * W_EPI_ROWS + rr) * W_BN + cq * 4
    wstep = RM * (CL * W_BM) * W_BN
    grow0 = mp * (CL * W_BM) + q * W_EPI_ROWS + rr
    NR = W_EPI_ROWS // 4
    acc = cute.make_rmem_tensor(cute.make_layout((4, NR)), F32)
    tmp = cute.make_rmem_tensor(cute.make_layout((4, NR)), F32)
    if col < N:
        for i in cutlass.range_constexpr(NR):
            p0 = cute.make_ptr(
                F32,
                ws_base + cutlass.Int64(wrow0 + i * 4 * W_BN) * 4,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.autovec_copy(cute.make_tensor(p0, cute.make_layout(4)), acc[None, i])
        for p in cutlass.range(1, S):
            for i in cutlass.range_constexpr(NR):
                pp = cute.make_ptr(
                    F32,
                    ws_base + cutlass.Int64(wrow0 + p * wstep + i * 4 * W_BN) * 4,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                cute.autovec_copy(cute.make_tensor(pp, cute.make_layout(4)), tmp[None, i])
            for i in cutlass.range_constexpr(NR):
                for e in cutlass.range_constexpr(4):
                    acc[e, i] = acc[e, i] + tmp[e, i]
        for i in cutlass.range_constexpr(NR):
            if grow0 + i * 4 < M:
                pc = cute.make_ptr(
                    F32,
                    c_base + (cutlass.Int64(grow0 + i * 4) * ldc + col) * 4,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                cute.autovec_copy(acc[None, i], cute.make_tensor(pc, cute.make_layout(4)))


@cute.kernel
def three_term_persist_kernel(
    mA: cute.Tensor,
    mC: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tiled_mma1: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_bh: cute.CopyAtom,
    mTBh: cute.Tensor,
    v8f_a: cute.TiledCopy,
    v8h_a: cute.TiledCopy,
    fA_layout: cute.ComposedLayout,
    sA_layout: cute.ComposedLayout,
    uA_layout: cute.ComposedLayout,
    uB_layout: cute.ComposedLayout,
    tma_c: cute.CopyAtom,
    mTC: cute.Tensor,
    tma_w: cute.CopyAtom,
    mTW: cute.Tensor,
    eS_layout: cute.ComposedLayout,
    mWS: cute.Tensor,
    SPLIT: I32,
    FR: I32,
    RM: I32,
    SP: I32,
    PROMOTE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bx, _, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    csz, _, _ = cute.arch.block_in_cluster_dim()
    csz = cute.arch.make_warp_uniform(csz)
    crank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    rank = crank % 2
    pr = (bx // 2) % 2
    lead = crank - rank
    pmask = 3 << lead
    shared_b = csz // 4
    ball = (1 << csz) - 1
    b_mcast_mask = cutlass.Int16((1 << rank) | (shared_b << (rank + 2)))
    cid = bx // CL
    ncl = gx // CL
    M = mA.shape[0]
    K = mA.shape[1]
    N = mC.shape[1]
    mtp = I32((M + CL * W_BM - 1) // (CL * W_BM))
    ntn = I32((N + W_BN - 1) // W_BN)
    T = mtp * ntn
    ntl = (T - cid + ncl - 1) // ncl
    nkl = I32((K + W_BKL - 1) // W_BKL)
    nkb = I32((K + W_BKB - 1) // W_BKB)  # noqa: F841
    ngrp = (nkl + PROMOTE - 1) // PROMOTE  # noqa: F841
    S = cutlass.max(SP, 1)
    n_full = ntl * (1 - SPLIT) + FR * SPLIT
    np_ = SPLIT * cutlass.max(S * RM - cid + ncl - 1, 0) // ncl
    ne = n_full + np_
    nku = nkl // KB_ALIGN
    total_part = I32(0)
    for q in cutlass.range(np_):
        hq = (cid + q * ncl) % S
        total_part += (((hq + 1) * nku) // S - (hq * nku) // S) * KB_ALIGN

    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tma_a)
    if wi == TMB_WARP:
        cpasync.prefetch_descriptor(tma_bh)

    smem = cutlass.utils.SmemAllocator()
    fA = smem.allocate_tensor(F32, fA_layout.outer, byte_alignment=1024, swizzle=fA_layout.inner)
    sBh = smem.allocate_tensor(BF16, uB_layout.outer, byte_alignment=1024, swizzle=uB_layout.inner)
    rAh = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024)
    rAm = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024)
    rAl = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024)
    sE = smem.allocate_tensor(F32, eS_layout.outer, byte_alignment=1024, swizzle=eS_layout.inner)
    A_FULL = 0
    A_EMPTY = S_A
    B_FULL = 2 * S_A
    B_EMPTY = B_FULL + S_B
    B16_FULL = B_EMPTY + S_B
    B16_EMPTY = B16_FULL + S_16
    ACC_FULL = B16_EMPTY + S_16
    ACC_EMPTY = ACC_FULL + 2
    NB = ACC_EMPTY + 2
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NB), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    mb = s_mb.iterator

    def sview(t, lay):
        return cute.make_tensor(cute.recast_ptr(t.iterator, lay.inner, dtype=BF16), lay.outer)

    if tid == 0:
        for i in cutlass.range_constexpr(S_A):
            cute.arch.mbarrier_init(mb + A_FULL + i, 1)
            cute.arch.mbarrier_init(mb + A_EMPTY + i, SPL_WARPS)
        for i in cutlass.range_constexpr(S_B):
            cute.arch.mbarrier_init(mb + B_FULL + i, 1)
            cute.arch.mbarrier_init(mb + B_EMPTY + i, 1 + shared_b)
        for i in cutlass.range_constexpr(S_16):
            cute.arch.mbarrier_init(mb + B16_FULL + i, 2 * SPL_WARPS)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, 2 * EPI_WARPS)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.alloc_tmem(2 * W_BN, s_tm.iterator, is_two_cta=True)
    cute.arch.sync_threads()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)

    if wi == TMA_WARP:
        cute.arch.setmaxregister_decrease(REG_DMA)
        jbase = I32(0)
        for it in cutlass.range(ne):
            mp, nb, kb0, nk, is_part, h, sidx = _entry(it, cid, ncl, n_full, nkl, S, mtp, ntn)
            bm = CL * mp + 2 * pr + rank
            gA = cute.local_tile(mTA, (W_BM, W_BKL), (bm, None))
            for ii in cutlass.range(nk):
                i = kb0 + ii
                j = jbase + ii
                s = j % S_A
                if j >= S_A:
                    cute.arch.mbarrier_wait(mb + A_EMPTY + s, ((j // S_A) - 1) % 2)
                tAs, tAg = cpasync.tma_partition(
                    tma_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(fA[None, None, s], 0, 2),
                    cute.group_modes(gA[None, None, i], 0, 2),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + A_FULL + s, W_BM * W_BKL * 4)
                cute.copy(
                    tma_a,
                    tAg,
                    tAs,
                    tma_bar_ptr=mb + A_FULL + s,
                    cache_policy=cutlass.Int64(L2_EVICT_LAST),
                )
            jbase += nk
    elif wi == TMB_WARP:
        cute.arch.setmaxregister_decrease(REG_DMA)
        thr = tiled_mma.get_slice(rank)
        jbbase = I32(0)
        for it in cutlass.range(ne):
            mp, nb, kb0, nk, is_part, h, sidx = _entry(it, cid, ncl, n_full, nkl, S, mtp, ntn)
            gBh = cute.group_modes(
                thr.partition_B(cute.local_tile(mTBh, (W_BN, W_BKB), (nb, None))), 0, 3
            )
            tBh_s0, tBh_g0 = cpasync.tma_partition(
                tma_bh, 0, cute.make_layout(2), cute.group_modes(sBh, 0, 3), gBh
            )
            tBh_s1, tBh_g1 = cpasync.tma_partition(
                tma_bh, 1, cute.make_layout(2), cute.group_modes(sBh, 0, 3), gBh
            )
            for ii in cutlass.range(nk // KB_ALIGN):
                i = kb0 // KB_ALIGN + ii
                j = jbbase + ii
                s = j % S_B
                if j >= S_B:
                    cute.arch.mbarrier_wait(mb + B_EMPTY + s, ((j // S_B) - 1) % 2)
                if rank == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mb + B_FULL + s, 2 * (W_BN // 2) * W_BKB * 2
                        )
                bar = mb + B_FULL + s
                if (shared_b == 0) or (pr == 0):
                    cute.copy(
                        tma_bh,
                        tBh_g0[None, i],
                        tBh_s0[None, s],
                        tma_bar_ptr=bar,
                        mcast_mask=b_mcast_mask,
                    )
                if (shared_b == 0) or (pr == 1):
                    cute.copy(
                        tma_bh,
                        tBh_g1[None, i],
                        tBh_s1[None, s],
                        tma_bar_ptr=bar,
                        mcast_mask=b_mcast_mask,
                    )
            jbbase += nk // KB_ALIGN
    elif wi == MMA_WARP:
        cute.arch.setmaxregister_decrease(REG_DMA)
        if rank == 0:
            acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((2 * W_BM, W_BN)))
            uA = (
                tiled_mma.make_fragment_A(sview(rAh, uA_layout)),
                tiled_mma.make_fragment_A(sview(rAm, uA_layout)),
                tiled_mma.make_fragment_A(sview(rAl, uA_layout)),
            )
            uB = tiled_mma.make_fragment_B(sBh)
            jbase = I32(0)
            jbbase = I32(0)
            gbase = I32(0)
            for it in cutlass.range(ne):
                mp, nb, kb0, nk, is_part, h, sidx = _entry(it, cid, ncl, n_full, nkl, S, mtp, ntn)
                for jb in cutlass.range(nk // KB_ALIGN):
                    sb = (jbbase + jb) % S_B
                    for kh in cutlass.range_constexpr(W_BKB // W_BKL):
                        jj = (W_BKB // W_BKL) * jb + kh
                        j = jbase + jj
                        s = j % S_16
                        g = gbase + jj // PROMOTE
                        slot = g % 2
                        if ((jj % PROMOTE) == 0) and (g >= 2):
                            cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, ((g - 2) // 2) % 2)
                        if cutlass.const_expr(kh == 0):
                            cute.arch.mbarrier_wait(mb + B_FULL + sb, ((jbbase + jb) // S_B) % 2)
                        ok16 = cute.arch.mbarrier_test_wait(mb + B16_FULL + s, (j // S_16) % 2)
                        while not ok16:
                            ok16 = cute.arch.mbarrier_test_wait(mb + B16_FULL + s, (j // S_16) % 2)
                        acc_flag = (jj % PROMOTE) != 0
                        tAccS = cute.make_tensor(tmem_ptr + slot * W_BN, acc_fake.layout)
                        for q in cutlass.range_constexpr(W_BKL // 16):
                            for pi in cutlass.range_constexpr(3):
                                ia = 2 - pi
                                qb = kh * (W_BKL // 16) + q
                                if cutlass.const_expr(pi == 0 and q == 0):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, acc_flag)
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tiled_mma,
                                    tAccS,
                                    uA[ia][None, None, q, s],
                                    uB[None, None, qb, sb],
                                    tAccS,
                                )
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + B16_EMPTY + s, pmask, tcgen05.CtaGroup.TWO)
                        if cutlass.const_expr(kh == W_BKB // W_BKL - 1):
                            with cute.arch.elect_one():
                                tcgen05.commit(mb + B_EMPTY + sb, ball, tcgen05.CtaGroup.TWO)
                        if ((jj % PROMOTE) == PROMOTE - 1) or (jj == nk - 1):
                            with cute.arch.elect_one():
                                tcgen05.commit(mb + ACC_FULL + slot, pmask, tcgen05.CtaGroup.TWO)
                jbase += nk
                jbbase += nk // KB_ALIGN
                gbase += (nk + PROMOTE - 1) // PROMOTE
    elif wi >= SPL_WARP0 and wi < SPL_WARP0 + SPL_WARPS:
        cute.arch.setmaxregister_decrease(REG_OTHER)
        stid = tid - 32 * SPL_WARP0
        sAh = sview(rAh, sA_layout)
        sAm = sview(rAm, sA_layout)
        sAl = sview(rAl, sA_layout)
        xa = v8f_a.get_slice(stid)
        ya = v8h_a.get_slice(stid)
        tAsh = ya.partition_D(sAh)
        tAsm = ya.partition_D(sAm)
        tAsl = ya.partition_D(sAl)
        NV = (W_BM * W_BKL) // (8 * 32 * SPL_WARPS)
        rx = cute.make_rmem_tensor(cute.make_layout((8, NV)), F32)
        rr = cute.make_rmem_tensor(cute.make_layout((8, NV)), F32)
        bh = cute.make_rmem_tensor(cute.make_layout((8, NV)), BF16)
        uh = cute.make_rmem_tensor(cute.make_layout((8, NV)), U32)
        total = n_full * nkl + total_part
        for q in cutlass.range((total + U_SPL - 1) // U_SPL):
            for c in cutlass.range_constexpr(U_SPL):
                if U_SPL * q + c < total:
                    sa = c % S_A
                    s16 = c % S_16
                    cute.arch.mbarrier_wait(mb + A_FULL + sa, (q * (U_SPL // S_A) + c // S_A) % 2)
                    if (q >= 1) or (c >= S_16):
                        cute.arch.mbarrier_wait(
                            mb + B16_EMPTY + s16, (q * (U_SPL // S_16) + c // S_16 - 1) % 2
                        )
                    srcA = xa.partition_S(
                        cute.local_tile(fA[None, None, sa], (W_BM, W_BKL), (0, 0))
                    )
                    _w_split_h(srcA, tAsh[None, None, None, s16], rx, rr, bh, uh)
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + A_EMPTY + sa)
                    _w_split_lu(
                        rr, tAsm[None, None, None, s16], tAsl[None, None, None, s16], bh, uh
                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + B16_FULL + s16, lead)
    elif wi < EPI_WARPS:
        cute.arch.setmaxregister_increase(REG_EPI)
        acc1 = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((W_BM, W_BN)))
        tAcc0 = cute.make_tensor(tmem_ptr, acc1.layout)
        tAcc1 = cute.make_tensor(tmem_ptr + W_BN, acc1.layout)
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), W_EPI),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma1.get_slice(0).partition_C(cute.make_identity_tensor((W_BM, W_BN))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        NCH = W_BN // W_EPI // 2
        half = wi // 4
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
        gbase = I32(0)
        for it in cutlass.range(ne):
            mp, nb, kb0, nk, is_part, h, sidx = _entry(it, cid, ncl, n_full, nkl, S, mtp, ntn)
            bm = CL * mp + 2 * pr + rank
            ngrp_e = (nk + PROMOTE - 1) // PROMOTE
            g = gbase
            slot = g % 2
            if wi == 0:
                cute.arch.mbarrier_wait(mb + ACC_FULL + slot, (g // 2) % 2)
            cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=32 * EPI_WARPS)
            if slot == 0:
                _w_promote_init(tld, tLd_s0, half, vt, racc, NCH)
            else:
                _w_promote_init(tld, tLd_s1, half, vt, racc, NCH)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot, lead)
            for gg in cutlass.range(1, ngrp_e):
                g = gbase + gg
                slot = g % 2
                if wi == 0:
                    cute.arch.mbarrier_wait(mb + ACC_FULL + slot, (g // 2) % 2)
                cute.arch.barrier(barrier_id=EPI_BAR, number_of_threads=32 * EPI_WARPS)
                if slot == 0:
                    _w_promote(tld, tLd_s0, half, vt, racc, NCH)
                else:
                    _w_promote(tld, tLd_s1, half, vt, racc, NCH)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot, lead)
            if is_part == 1:
                wbase = (h * RM + sidx) * (CL * W_BM) + (2 * pr + rank) * W_BM
                _w_store_tma(
                    tma_w, mTW, sE, racc, wi % 4, lane, half, wbase // W_EPI_ROWS + wi % 4, 0, NCH
                )
            else:
                _w_store_tma(
                    tma_c,
                    mTC,
                    sE,
                    racc,
                    wi % 4,
                    lane,
                    half,
                    bm * (W_BM // W_EPI_ROWS) + wi % 4,
                    nb * (W_BN // W_BOX),
                    NCH,
                )
            gbase += ngrp_e
        if lane == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
    else:
        cute.arch.setmaxregister_decrease(REG_IDLE)
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 2 * W_BN, is_two_cta=True)


@cute.jit
def three_term_persist_host(
    mA: cute.Tensor,
    mBh: cute.Tensor,
    mC: cute.Tensor,
    mWS: cute.Tensor,
    ncl: cutlass.Int32,
    SPLIT: cutlass.Int32,
    FR: cutlass.Int32,
    RM: cutlass.Int32,
    SP: cutlass.Int32,
    stream: cuda.CUstream,
    B_KMAJOR: cutlass.Constexpr,
    PROMOTE: cutlass.Constexpr,
):
    a_mode = OperandMajorMode.K
    b_mode = OperandMajorMode.K if B_KMAJOR else OperandMajorMode.MN
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, a_mode, b_mode, F32, tcgen05.CtaGroup.TWO, (2 * W_BM, W_BN)
    )
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, a_mode, b_mode, F32, tcgen05.CtaGroup.ONE, (W_BM, W_BN)
    )
    sA_layout = sm100_utils.make_smem_layout(a_mode, (W_BM, W_BKL), BF16, S_16)
    uA_layout = sm100_utils.make_smem_layout_a(tiled_mma, (2 * W_BM, W_BN, W_BKL), BF16, S_16)
    uB_layout = sm100_utils.make_smem_layout_b(tiled_mma, (2 * W_BM, W_BN, W_BKB), BF16, S_B)
    uB_one = cute.slice_(uB_layout, (None, None, None, 0))
    fA_layout = _w_f32_layout(W_BM, True, True, S_A)
    tma_a, mTA = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mA, _w_f32_layout(W_BM, True, False), (W_BM, W_BKL)
    )
    op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
    cl_shape = cute.tiled_divide(cute.make_layout((CL, 1, 1)), (tiled_mma.thr_id.shape,)).shape
    tile = (2 * W_BM, W_BN, W_BKB)
    tma_bh, mTBh = cute.nvgpu.make_tiled_tma_atom_B(op, mBh, uB_one, tile, tiled_mma, cl_shape)
    tma_c, mTC = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), mC, _w_epi_layout(0), (W_EPI_ROWS, W_BOX)
    )
    tma_w, mTW = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), mWS, _w_epi_layout(0), (W_EPI_ROWS, W_BOX)
    )
    three_term_persist_kernel(
        mA,
        mC,
        tiled_mma,
        tiled_mma1,
        tma_a,
        mTA,
        tma_bh,
        mTBh,
        _w_v8(F32, W_BM, True, 32 * SPL_WARPS),
        _w_v8(BF16, W_BM, True, 32 * SPL_WARPS),
        fA_layout,
        sA_layout,
        uA_layout,
        uB_layout,
        tma_c,
        mTC,
        tma_w,
        mTW,
        _w_epi_layout(4 * EPI_NB),
        mWS,
        SPLIT,
        FR,
        RM,
        SP,
        PROMOTE,
    ).launch(
        grid=(CL * ncl, 1, 1),
        block=(NTHR, 1, 1),
        cluster=(CL, 1, 1),
        fallback_cluster=(2, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
    )


@cute.jit
def three_term_tail_reduce8_host(
    mWS: cute.Tensor,
    mC: cute.Tensor,
    mtp: cutlass.Int32,
    ntn: cutlass.Int32,
    FR: cutlass.Int32,
    ncl: cutlass.Int32,
    RM: cutlass.Int32,
    SP: cutlass.Int32,
    nblk: cutlass.Int32,
    stream: cuda.CUstream,
):
    three_term_tail_reduce8_kernel(mWS, mC, mtp, ntn, FR, ncl, RM, SP).launch(
        grid=(nblk, 1, 1), block=(W_BN, 1, 1), stream=stream
    )


PROMOTE_BLOCKS = 4
VEC = 8
_CACHE: dict = {}
_SMS: dict = {}


def _bf16_major(t: torch.Tensor, name: str) -> bool:
    if t.dtype != torch.bfloat16 or not t.is_cuda or t.dim() != 2 or t.data_ptr() % 16:
        raise ValueError(f"three_term: {name} must be a 16-byte aligned 2-D CUDA bfloat16 tensor")
    rows, kk = t.shape
    if t.stride(1) == 1 and t.stride(0) % 8 == 0 and kk % VEC == 0:
        return True
    if t.stride(0) == 1 and t.stride(1) % 8 == 0 and rows % VEC == 0:
        return False
    raise ValueError(
        f"three_term: {name} {tuple(t.shape)} strides {t.stride()} is not a supported layout"
    )


def compile_persist(b_kmajor: bool):
    m = cute.sym_int64(divisibility=1, symbol="M")
    n = cute.sym_int64(divisibility=1 if b_kmajor else VEC, symbol="N")
    k = cute.sym_int64(divisibility=VEC, symbol="K")
    lda = cute.sym_int64(divisibility=4)
    ldb = cute.sym_int64(divisibility=8)
    fa = make_fake_tensor(F32, (m, k), stride=(lda, 1), assumed_align=16)
    fbs = [
        make_fake_tensor(BF16, (n, k), stride=(ldb, 1) if b_kmajor else (1, ldb), assumed_align=16)
    ]
    fc = make_fake_tensor(
        F32, (m, n), stride=(cute.sym_int64(divisibility=W_EPI), 1), assumed_align=16
    )
    fw = make_fake_tensor(
        F32,
        (cute.sym_int64(divisibility=1, symbol="MW"), cute.sym_int64(divisibility=1, symbol="NW")),
        stride=(cute.sym_int64(divisibility=W_EPI), 1),
        assumed_align=16,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        three_term_persist_host,
        fa,
        *fbs,
        fc,
        fw,
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(2),
        stream,
        b_kmajor,
        PROMOTE_BLOCKS,
        options="--enable-tvm-ffi",
    )


def compile_reduce():
    fw = make_fake_tensor(
        F32,
        (cute.sym_int64(divisibility=1, symbol="MW"), cute.sym_int64(divisibility=1, symbol="NW")),
        stride=(cute.sym_int64(divisibility=W_EPI), 1),
        assumed_align=16,
    )
    fc = make_fake_tensor(
        F32,
        (cute.sym_int64(divisibility=1, symbol="M"), cute.sym_int64(divisibility=1, symbol="N")),
        stride=(cute.sym_int64(divisibility=W_EPI), 1),
        assumed_align=16,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        three_term_tail_reduce8_host,
        fw,
        fc,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(2),
        cutlass.Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def tail_plan(M: int, K: int, N: int, sms: int):
    """Host schedule of the last (partial) round."""
    mtp = (M + CL * W_BM - 1) // (CL * W_BM)
    ntn = (N + W_BN - 1) // W_BN
    tiles = mtp * ntn
    ncl = max(1, sms // CL)
    nkl = K // W_BKL
    full, rem = divmod(tiles, ncl)
    if full == 0 and mtp == 1:
        best_s, best_cost = 0, 0.94 * nkl + 2.0
        if rem > 0:
            for sp in range(2, MAX_SP + 1):
                if nkl // sp < PROMOTE_BLOCKS:
                    break
                rounds = -(-(sp * rem) // ncl)
                cost = rounds * (-(-nkl // sp) + 2.0) + 10.0 + 0.12 * sp * rem
                if cost < best_cost - 3.0:
                    best_s, best_cost = sp, cost
    else:
        best_s, best_cost = 0, 0.94 * nkl
        if rem > 0:
            for sp in range(2, MAX_SP + 1):
                if nkl // sp < 2 * PROMOTE_BLOCKS:
                    break
                rounds = -(-(sp * rem) // ncl)
                cost = rounds * (-(-nkl // sp)) + 21.0 + 0.3 * sp * rem
                if cost < best_cost - 5.0:
                    best_s, best_cost = sp, cost
    return best_s, full, rem, mtp, ntn, ncl


def reducer(dev: int):
    """The compiled fixed-order reduce launch, compiled once per device."""
    fr = _CACHE.get(("reduce", dev))
    if fr is None:
        fr = compile_reduce()
        _CACHE[("reduce", dev)] = fr
    return fr


def gemm(a: torch.Tensor, bh: torch.Tensor, c: torch.Tensor, red=None) -> None:
    """``c = a @ bh^T``: ``a (M, K)`` fp32 K-contiguous (split on chip into three bf16 terms), ``bh (N, K)`` the bf16 weight (K- or N-contiguous view), ``c (M, N)`` fp32 row-contiguous."""
    if (
        a.dtype != torch.float32
        or a.dim() != 2
        or a.stride(1) != 1
        or a.stride(0) % 4
        or a.data_ptr() % 16
    ):
        raise ValueError("three_term: A must be a 16-byte aligned K-contiguous fp32 matrix")
    b_k = _bf16_major(bh, "B hi")
    M, K = a.shape
    N = bh.shape[0]
    if bh.shape[1] != K or tuple(c.shape) != (M, N) or c.stride(1) != 1:
        raise ValueError("three_term: shape mismatch")
    if c.stride(0) % W_EPI or c.data_ptr() % 16 or K % VEC:
        raise ValueError(
            f"three_term: C row stride must be a multiple of {W_EPI}, 16-byte base; K % {VEC} == 0"
        )
    if M == 0 or N == 0 or K == 0:
        raise ValueError("three_term: empty operand (outside the problem's scope)")
    dev = a.device.index
    sms = _SMS.get(dev)
    if sms is None:
        sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        _SMS[dev] = sms
    sp, full, rem, mtp, ntn, ncl = tail_plan(M, K, N, sms)
    key = (b_k, dev)
    fn = _CACHE.get(key)
    if fn is None:
        fn = compile_persist(b_k)
        _CACHE[key] = fn
    if sp > 0:
        ws = torch.empty((sp * rem * CL * W_BM, W_BN), dtype=torch.float32, device=a.device)
        fn(a, bh, c, ws, ncl, 1, full, rem, sp)
        fr = (red if red is not None else reducer)(dev)
        fr(ws, c, mtp, ntn, full, ncl, rem, sp, (CL * W_BM // W_EPI_ROWS) * rem)
    else:
        tiles = mtp * ntn
        rounds = (tiles + ncl - 1) // ncl
        ncl = min(tiles, (tiles + rounds - 1) // rounds)
        fn(a, bh, c, c, ncl, 0, 0, 0, 2)
