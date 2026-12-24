# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import make_ptr

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
RM = 64
CT = 32
DH = 128
NT = 256
NW = NT // 32
WS_LIMIT = 16 << 30

ENT_CAP = 2048


def _atom(k_dim):
    bytes_per_row = k_dim * 2
    blk = 128 if bytes_per_row % 128 == 0 else (64 if bytes_per_row % 64 == 0 else 32)
    blk_e = blk // 2
    sw = 3 if blk_e == 64 else (2 if blk_e == 32 else 1)
    return cute.make_composed_layout(
        cute.make_swizzle(sw, 3, 3), 0, cute.make_ordered_layout((8, blk_e), order=(1, 0))
    )


LBS = 36


@cute.struct
class RowStorage:
    sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * DH * 3], 1024]
    sdO: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * DH * 3], 1024]
    sK: cute.struct.Align[cute.struct.MemRange[BFloat16, CT * DH * 3], 1024]
    sV: cute.struct.Align[cute.struct.MemRange[BFloat16, CT * DH * 3], 1024]
    sX: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * CT * 3], 1024]
    sLb: cute.struct.Align[cute.struct.MemRange[Float32, RM * LBS], 128]
    sIdx: cute.struct.Align[cute.struct.MemRange[Int32, RM * LBS], 128]
    sLSE: cute.struct.Align[cute.struct.MemRange[Float32, RM], 128]
    sD: cute.struct.Align[cute.struct.MemRange[Float32, RM], 128]
    sCols: cute.struct.Align[cute.struct.MemRange[Int32, 1024], 128]
    sE0: cute.struct.Align[cute.struct.MemRange[Int32, 1024], 128]
    sE1: cute.struct.Align[cute.struct.MemRange[Int32, 1024], 128]
    sNl: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
    sG: cute.struct.Align[cute.struct.MemRange[Float32, RM * LBS], 128]
    sET: cute.struct.Align[cute.struct.MemRange[Float32, ENT_CAP], 128]
    sEB: cute.struct.Align[cute.struct.MemRange[Float32, ENT_CAP], 128]
    sEP: cute.struct.Align[cute.struct.MemRange[Int32, ENT_CAP], 128]


@cute.struct
class ColStorage:
    sQA: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * DH * 3], 1024]
    sdOA: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * DH * 3], 1024]
    sQB: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * DH * 3], 1024]
    sdOB: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * DH * 3], 1024]
    sP: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * CT * 3], 1024]
    sX: cute.struct.Align[cute.struct.MemRange[BFloat16, RM * CT * 3], 1024]
    sItem: cute.struct.Align[cute.struct.MemRange[Int32, 512], 128]
    sItT: cute.struct.Align[cute.struct.MemRange[Int32, 512], 128]
    sTile: cute.struct.Align[cute.struct.MemRange[Int32, 256], 128]
    sFlag: cute.struct.Align[cute.struct.MemRange[Int32, 256], 128]
    sCnt: cute.struct.Align[cute.struct.MemRange[Int32, 4], 128]


@cute.jit
def _split3(x: cute.TensorSSA):
    h_ = x.to(BFloat16)
    r1 = x - h_.to(Float32)
    m_ = r1.to(BFloat16)
    l_ = (r1 - m_.to(Float32)).to(BFloat16)
    return h_, m_, l_


@cute.jit
def _cp_tile(
    gptr: cute.Pointer,
    off: Int64,
    dst: cute.Tensor,
    ROWS: cutlass.Constexpr[int],
    COLS: cutlass.Constexpr[int],
    GSTRIDE: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    tidx: Int32,
):
    """cp.async (16 B) of a row-major (ROWS, COLS) global tile (row stride GSTRIDE elements) into the smem tensor dst."""
    vec = 128 // dtype.width
    tpr = COLS // vec
    atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), dtype, num_bits_per_copy=128
    )
    tc = cute.make_tiled_copy_tv(
        atom, cute.make_ordered_layout((NT // tpr, tpr), order=(1, 0)), cute.make_layout((1, vec))
    )
    thr = tc.get_slice(tidx)
    o = cute.assume(off, divby=vec)
    g = cute.make_tensor(gptr + o, cute.make_layout((ROWS, COLS), stride=(GSTRIDE, 1)))
    cute.copy(tc, thr.partition_S(g), thr.partition_D(dst))


@cute.jit
def _ld_split(
    gptr: cute.Pointer,
    off: Int64,
    dst3: cute.Tensor,
    ROWS: cutlass.Constexpr[int],
    COLS: cutlass.Constexpr[int],
    tidx: Int32,
):
    """fp32 row-major (ROWS, COLS) global tile -> split into dst3[:, :, s] (bf16 smem)."""
    tpr = COLS // 4
    thr_l = cute.make_ordered_layout((NT // tpr, tpr), order=(1, 0))
    val_l = cute.make_layout((1, 4))
    tcg = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128),
        thr_l,
        val_l,
    )
    tcs = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=64),
        thr_l,
        val_l,
    )
    thg = tcg.get_slice(tidx)
    ths = tcs.get_slice(tidx)
    o = cute.assume(off, divby=4)
    g = cute.make_tensor(gptr + o, cute.make_layout((ROWS, COLS), stride=(COLS, 1)))
    tg = thg.partition_S(g)
    r = cute.make_rmem_tensor_like(tg, Float32)
    cute.copy(tcg, tg, r)
    h_, m_, l_ = _split3(r.load())
    for s in cutlass.range_constexpr(3):
        f = cute.make_rmem_tensor_like(r, BFloat16)
        if cutlass.const_expr(s == 0):
            f.store(h_)
        elif cutlass.const_expr(s == 1):
            f.store(m_)
        else:
            f.store(l_)
        cute.copy(tcs, f, ths.partition_D(dst3[None, None, s]))


@cute.jit
def _ld_regs(
    gptr: cute.Pointer,
    off: Int64,
    r: cute.Tensor,
    ROWS: cutlass.Constexpr[int],
    COLS: cutlass.Constexpr[int],
    tidx: Int32,
):
    """fp32 row-major (ROWS, COLS) global tile -> this thread's register fragment r (no wait: consumed later)."""
    tpr = COLS // 4
    tcg = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128),
        cute.make_ordered_layout((NT // tpr, tpr), order=(1, 0)),
        cute.make_layout((1, 4)),
    )
    thg = tcg.get_slice(tidx)
    o = cute.assume(off, divby=4)
    g = cute.make_tensor(gptr + o, cute.make_layout((ROWS, COLS), stride=(COLS, 1)))
    cute.copy(tcg, thg.partition_S(g), r)


def _regs_like(ROWS, COLS, tidx):
    tpr = COLS // 4
    tcg = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128),
        cute.make_ordered_layout((NT // tpr, tpr), order=(1, 0)),
        cute.make_layout((1, 4)),
    )
    g = cute.make_identity_tensor((ROWS, COLS))
    return cute.make_rmem_tensor_like(tcg.get_slice(tidx).partition_S(g), Float32)


@cute.jit
def _st_split(
    r: cute.Tensor,
    dst3: cute.Tensor,
    ROWS: cutlass.Constexpr[int],
    COLS: cutlass.Constexpr[int],
    tidx: Int32,
):
    """Register fragment (from _ld_regs) -> hi / mid / lo bf16 planes dst3[:, :, s] in smem."""
    tpr = COLS // 4
    tcs = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=64),
        cute.make_ordered_layout((NT // tpr, tpr), order=(1, 0)),
        cute.make_layout((1, 4)),
    )
    ths = tcs.get_slice(tidx)
    h_, m_, l_ = _split3(r.load())
    for s in cutlass.range_constexpr(3):
        f = cute.make_rmem_tensor_like(r, BFloat16)
        if cutlass.const_expr(s == 0):
            f.store(h_)
        elif cutlass.const_expr(s == 1):
            f.store(m_)
        else:
            f.store(l_)
        cute.copy(tcs, f, ths.partition_D(dst3[None, None, s]))


@cute.jit
def _gemm6(
    tiled_mma: cute.TiledMma, thr_mma, acc: cute.Tensor, sA: cute.Tensor, sB: cute.Tensor, cpA, cpB
):
    """acc += A B^T with A, B split three ways (smem tensors (M|N, K, 3)); six_term: lo*hi, hi*lo, mid*mid, mid*hi, hi*mid, hi*hi."""
    rA = [thr_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, s])) for s in range(3)]
    rB = [thr_mma.make_fragment_B(thr_mma.partition_B(sB[None, None, s])) for s in range(3)]
    tA = [cpA.partition_S(sA[None, None, s]) for s in range(3)]
    tB = [cpB.partition_S(sB[None, None, s]) for s in range(3)]
    vA = [cpA.retile(rA[s]) for s in range(3)]
    vB = [cpB.retile(rB[s]) for s in range(3)]
    nk = cute.size(tA[0].shape[2])
    for k in cutlass.range_constexpr(nk):
        for s in cutlass.range_constexpr(3):
            cute.copy(cpA, tA[s][None, None, k], vA[s][None, None, k])
            cute.copy(cpB, tB[s][None, None, k], vB[s][None, None, k])
        cute.gemm(tiled_mma, acc, rA[2][None, None, k], rB[0][None, None, k], acc)
        cute.gemm(tiled_mma, acc, rA[0][None, None, k], rB[2][None, None, k], acc)
        cute.gemm(tiled_mma, acc, rA[1][None, None, k], rB[1][None, None, k], acc)
        cute.gemm(tiled_mma, acc, rA[1][None, None, k], rB[0][None, None, k], acc)
        cute.gemm(tiled_mma, acc, rA[0][None, None, k], rB[1][None, None, k], acc)
        cute.gemm(tiled_mma, acc, rA[0][None, None, k], rB[0][None, None, k], acc)


@cute.jit
def _gemm6x2(
    tiled_mma: cute.TiledMma,
    thr_mma,
    acc1: cute.Tensor,
    acc1b: cute.Tensor,
    acc2: cute.Tensor,
    acc2b: cute.Tensor,
    sA1: cute.Tensor,
    sB1: cute.Tensor,
    sA2: cute.Tensor,
    sB2: cute.Tensor,
    cpA,
    cpB,
):
    """Two independent six_term GEMMs (acc1 += A1 B1^T, acc2 += A2 B2^T) interleaved in one k-loop; each product set is spread over two accumulators (acc*, acc*b, summed by the caller) so every warp keeps several independent MMA chains."""
    r = []
    v = []
    t = []
    for sA, sB in ((sA1, sB1), (sA2, sB2)):
        rA = [thr_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, s])) for s in range(3)]
        rB = [thr_mma.make_fragment_B(thr_mma.partition_B(sB[None, None, s])) for s in range(3)]
        t.append(
            (
                [cpA.partition_S(sA[None, None, s]) for s in range(3)],
                [cpB.partition_S(sB[None, None, s]) for s in range(3)],
            )
        )
        v.append(([cpA.retile(rA[s]) for s in range(3)], [cpB.retile(rB[s]) for s in range(3)]))
        r.append((rA, rB))
    accs = ((acc1, acc1b), (acc2, acc2b))
    nk = cute.size(t[0][0][0].shape[2])
    for k in cutlass.range_constexpr(nk):
        for g in cutlass.range_constexpr(2):
            for s in cutlass.range_constexpr(3):
                cute.copy(cpA, t[g][0][s][None, None, k], v[g][0][s][None, None, k])
                cute.copy(cpB, t[g][1][s][None, None, k], v[g][1][s][None, None, k])
        for ia, ib, c in ((2, 0, 0), (0, 2, 1), (1, 1, 0), (1, 0, 1), (0, 1, 0), (0, 0, 1)):
            for g in cutlass.range_constexpr(2):
                rA, rB = r[g]
                cute.gemm(
                    tiled_mma, accs[g][c], rA[ia][None, None, k], rB[ib][None, None, k], accs[g][c]
                )


@cute.jit
def _store_split_acc(vals: cute.Tensor, dst: cute.Tensor, tiled_mma: cute.TiledMma, tidx: Int32):
    """vals: fp32 fragment in the C layout of tiled_mma -> dst[:, :, s] (bf16 hi / mid / lo)."""
    h_, m_, l_ = _split3(vals.load())
    r2s = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32), tiled_mma
    )
    thr = r2s.get_slice(tidx)
    for s in cutlass.range_constexpr(3):
        f = cute.make_rmem_tensor_like(vals, BFloat16)
        if cutlass.const_expr(s == 0):
            f.store(h_)
        elif cutlass.const_expr(s == 1):
            f.store(m_)
        else:
            f.store(l_)
        cute.copy(r2s, thr.retile(f), thr.partition_D(dst[None, None, s]))


@cute.jit
def _row_issue_kv(
    pXS: cute.Pointer,
    xs_head: Int64,
    plane: Int64,
    b: Int32,
    sK: cute.Tensor,
    sV: cute.Tensor,
    DO_K: cutlass.Constexpr[bool],
    DO_V: cutlass.Constexpr[bool],
    tidx: Int32,
):
    for s in cutlass.range_constexpr(3):
        if cutlass.const_expr(DO_K):
            _cp_tile(
                pXS,
                xs_head + Int64(1 * 3 + s) * plane + Int64(b * CT) * Int64(DH),
                sK[None, None, s],
                CT,
                DH,
                DH,
                BFloat16,
                tidx,
            )
        if cutlass.const_expr(DO_V):
            _cp_tile(
                pXS,
                xs_head + Int64(2 * 3 + s) * plane + Int64(b * CT) * Int64(DH),
                sV[None, None, s],
                CT,
                DH,
                DH,
                BFloat16,
                tidx,
            )


@cute.jit
def _row_issue_ent(
    pTl: cute.Pointer,
    pBl: cute.Pointer,
    pPl: cute.Pointer,
    elo: Int32,
    ehi: Int32,
    sET: cute.Tensor,
    sEB: cute.Tensor,
    sEP: cute.Tensor,
    tidx: Int32,
):
    cp4 = cute.make_copy_atom(cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
    cp4i = cute.make_copy_atom(cpasync.CopyG2SOp(), Int32, num_bits_per_copy=32)
    ne = ehi - elo
    if ne > ENT_CAP:
        ne = ENT_CAP
    for j in cutlass.range(tidx, ne, NT):
        cute.copy(
            cp4,
            cute.make_tensor(pTl + (elo + j), cute.make_layout((1,))),
            cute.make_tensor(sET.iterator + j, cute.make_layout((1,))),
        )
        cute.copy(
            cp4,
            cute.make_tensor(pBl + (elo + j), cute.make_layout((1,))),
            cute.make_tensor(sEB.iterator + j, cute.make_layout((1,))),
        )
        cute.copy(
            cp4i,
            cute.make_tensor(pPl + (elo + j), cute.make_layout((1,))),
            cute.make_tensor(sEP.iterator + j, cute.make_layout((1,))),
        )


@cute.jit
def _row_lbidx(
    pLb: cute.Pointer,
    pIdx: cute.Pointer,
    tl: Int64,
    ti: Int64,
    tScS: cute.Tensor,
    nLb: cute.Tensor,
    nS: cute.Tensor,
    nE: cute.Tensor,
):
    """lb and the band-entry run [start, end) of this thread's pair slots of the next tile, straight into registers."""
    for i in cutlass.range_constexpr(cute.size(nLb)):
        crd = tScS[i]
        p_ = Int64(crd[0] * CT + crd[1])
        nLb[i] = pLb[tl + p_]
        nS[i] = pIdx[ti + p_]
        nE[i] = pIdx[ti + Int64(4096) + p_]


@cute.kernel
def _row_kernel(
    pXS: cute.Pointer,
    pLSE: cute.Pointer,
    pD: cute.Pointer,
    pRowptr: cute.Pointer,
    pCols: cute.Pointer,
    pLb: cute.Pointer,
    pOff: cute.Pointer,
    pTt: cute.Pointer,
    pTb: cute.Pointer,
    pIdx: cute.Pointer,
    pHalf: cute.Pointer,
    pPair: cute.Pointer,
    pdQ: cute.Pointer,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    pWlb: cute.Pointer,
    pWet: cute.Pointer,
    pWeb: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    slL: Int64,
    slP: Int64,
    slH: Int64,
    N: Int32,
    T: Int32,
    CAPT: Int32,
    CAPE: Int32,
    P: Int32,
    HD: Int32,
    h0: Int32,
    NLP: Int32,
    scale: Float32,
    NCH: Int32,
    HG: Int32,
    pDQP: cute.Pointer,
):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bx, hy, lp = cute.arch.block_idx()
    h = h0 + hy
    ln = lp // P
    pk = lp % P
    lp64 = Int64(lp)
    a = bx // (2 * NCH)
    h2 = bx % 2
    ch = (bx // 2) % NCH
    row0 = a * 128 + h2 * RM
    Npad = T * 128

    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(RowStorage)
    a128 = _atom(DH)
    sQ = st.sQ.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sdO = st.sdO.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sK = st.sK.get_tensor(cute.tile_to_shape(a128, (CT, DH, 3), (0, 1, 2)))
    sV = st.sV.get_tensor(cute.tile_to_shape(a128, (CT, DH, 3), (0, 1, 2)))
    sX = st.sX.get_tensor(cute.tile_to_shape(_atom(CT), (RM, CT, 3), (0, 1, 2)))
    sKt = cute.composition(sK, cute.make_ordered_layout((DH, CT, 3), order=(1, 0, 2)))
    sLb = st.sLb.get_tensor(cute.make_layout((RM, CT), stride=(LBS, 1)))
    sIdx = st.sIdx.get_tensor(cute.make_layout((RM, CT), stride=(LBS, 1)))
    sLSE = st.sLSE.get_tensor(cute.make_layout((RM,)))
    sD = st.sD.get_tensor(cute.make_layout((RM,)))
    sCols = st.sCols.get_tensor(cute.make_layout((1024,)))
    sE0 = st.sE0.get_tensor(cute.make_layout((1024,)))
    sE1 = st.sE1.get_tensor(cute.make_layout((1024,)))
    sNl = st.sNl.get_tensor(cute.make_layout((4,)))
    sET = st.sET.get_tensor(cute.make_layout((ENT_CAP,)))
    sG = st.sG.get_tensor(cute.make_layout((RM, CT), stride=(LBS, 1)))
    sS2 = cute.make_tensor(
        cute.recast_ptr(sIdx.iterator, dtype=Float32), cute.make_layout((RM, CT), stride=(LBS, 1))
    )
    sEB = st.sEB.get_tensor(cute.make_layout((ENT_CAP,)))
    sEP = st.sEP.get_tensor(cute.make_layout((ENT_CAP,)))

    xs_head = (lp64 * Int64(HD) + Int64(h)) * Int64(12) * Int64(Npad) * Int64(DH)
    plane = Int64(Npad) * Int64(DH)
    for s in cutlass.range_constexpr(3):
        _cp_tile(
            pXS,
            xs_head + Int64(0 * 3 + s) * plane + Int64(row0) * Int64(DH),
            sQ[None, None, s],
            RM,
            DH,
            DH,
            BFloat16,
            tidx,
        )
        _cp_tile(
            pXS,
            xs_head + Int64(3 * 3 + s) * plane + Int64(row0) * Int64(DH),
            sdO[None, None, s],
            RM,
            DH,
            DH,
            BFloat16,
            tidx,
        )
    cute.arch.cp_async_commit_group()
    lbase = Int64(ln) * Int64(slL) + Int64(pk) * Int64(slP) + Int64(h) * Int64(slH)
    dDbase = (lp64 * Int64(HD) + Int64(h)) * Int64(Npad)
    if tidx < RM:
        lv = Float32(0.0)
        if row0 + tidx < N:
            lv = pLSE[lbase + Int64(row0 + tidx)]
        sLSE[tidx] = lv * LOG2E
        sD[tidx] = pD[dDbase + Int64(row0 + tidx)]
    rp = pRowptr + lp64 * Int64(T + 1)
    ta_ = rp[a]
    tb_ = rp[a + 1]
    if tb_ > CAPT:
        tb_ = CAPT
    if tb_ - ta_ > 1024:
        tb_ = ta_ + 1024
    t0 = ta_ + ((tb_ - ta_) * ch) // NCH
    t1 = ta_ + ((tb_ - ta_) * (ch + 1)) // NCH
    for i in cutlass.range(t0 + tidx, t1, NT):
        er = pHalf + (lp64 * Int64(CAPT) + Int64(i)) * Int64(4)
        sCols[i - t0] = pCols[lp64 * Int64(CAPT) + Int64(i)] | (((er[3] >> h2) & 1) << 10)
        sE0[i - t0] = er[h2]
        sE1[i - t0] = er[h2 + 1]
    cute.arch.barrier()
    if tidx == 0:
        nl = Int32(0)
        for i in cutlass.range(0, t1 - t0, 1):
            cv = sCols[i]
            if ((cv >> 10) & 1) != 0:
                sCols[nl] = (cv & 1023) | (i << 11)
                sE0[nl] = sE0[i]
                sE1[nl] = sE1[i]
                nl = nl + 1
        sNl[0] = nl

    mma_atom = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    lds = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
    ldsT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    cute.make_copy_atom(cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
    cute.make_copy_atom(cpasync.CopyG2SOp(), Int32, num_bits_per_copy=32)
    tm_s = cute.make_tiled_mma(mma_atom, (4, 2, 1), permutation_mnk=(64, 32, 16))
    tm_q = cute.make_tiled_mma(mma_atom, (4, 2, 1), permutation_mnk=(64, 32, 16))
    thr_s = tm_s.get_slice(tidx)
    thr_q = tm_q.get_slice(tidx)
    cpA_s = cute.make_tiled_copy_A(lds, tm_s).get_slice(tidx)
    cpB_s = cute.make_tiled_copy_B(lds, tm_s).get_slice(tidx)
    cpA_q = cute.make_tiled_copy_A(lds, tm_q).get_slice(tidx)
    cpB_q = cute.make_tiled_copy_B(ldsT, tm_q).get_slice(tidx)

    acc_dQ = cute.make_rmem_tensor(thr_q.partition_shape_C((RM, DH)), Float32)
    acc_dQ.fill(0.0)
    tScS = thr_s.partition_C(cute.make_identity_tensor((RM, CT)))

    wbase = (Int64(hy) * Int64(NLP) + lp64) * Int64(CAPT) * Int64(4096)
    went = (Int64(hy) * Int64(NLP) + lp64) * Int64(CAPE)
    ebase = lp64 * Int64(CAPE)
    pTl = pTt + ebase
    pBl = pTb + ebase
    pPl = pPair + ebase
    pWtl = pWet + went
    pWbl = pWeb + went
    pOff + lp64 * Int64(CAPT + 1)
    lbt_base = lp64 * Int64(CAPT) * Int64(4096)
    NS0 = cute.size(tScS)
    nLb = cute.make_rmem_tensor((NS0,), Float32)
    nS = cute.make_rmem_tensor((NS0,), Int32)
    nE = cute.make_rmem_tensor((NS0,), Int32)
    cLb = cute.make_rmem_tensor((NS0,), Float32)
    cS = cute.make_rmem_tensor((NS0,), Int32)
    cE = cute.make_rmem_tensor((NS0,), Int32)
    cute.arch.barrier()
    nlive = sNl[0]
    if nlive > 0:
        tf = t0 + (sCols[0] >> 11)
        _row_issue_kv(pXS, xs_head, plane, sCols[0] & 1023, sK, sV, True, True, tidx)
        _row_issue_ent(pTl, pBl, pPl, sE0[0], sE1[0], sET, sEB, sEP, tidx)
        cute.arch.cp_async_commit_group()
        _row_lbidx(
            pLb,
            pIdx,
            lbt_base + Int64(tf) * Int64(4096) + Int64(h2 * RM * CT),
            (lp64 * Int64(CAPT) + Int64(tf)) * Int64(8192) + Int64(h2 * RM * CT),
            tScS,
            nLb,
            nS,
            nE,
        )
    for kt in cutlass.range(0, nlive, 1):
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        t = t0 + (sCols[kt] >> 11)
        elo = sE0[kt]
        ehi = sE1[kt]
        acc_S = cute.make_rmem_tensor(thr_s.partition_shape_C((RM, CT)), Float32)
        acc_Sb = cute.make_rmem_tensor(thr_s.partition_shape_C((RM, CT)), Float32)
        acc_dP = cute.make_rmem_tensor(thr_s.partition_shape_C((RM, CT)), Float32)
        acc_dPb = cute.make_rmem_tensor(thr_s.partition_shape_C((RM, CT)), Float32)
        acc_S.fill(0.0)
        acc_Sb.fill(0.0)
        acc_dP.fill(0.0)
        acc_dPb.fill(0.0)
        _gemm6x2(tm_s, thr_s, acc_S, acc_Sb, acc_dP, acc_dPb, sQ, sK, sdO, sV, cpA_s, cpB_s)
        acc_S.store(acc_S.load() + acc_Sb.load())
        acc_dP.store(acc_dP.load() + acc_dPb.load())
        cute.arch.barrier()
        cLb.store(nLb.load())
        cS.store(nS.load())
        cE.store(nE.load())
        if kt + 1 < nlive:
            tn = t0 + (sCols[kt + 1] >> 11)
            _row_issue_kv(pXS, xs_head, plane, sCols[kt + 1] & 1023, sK, sV, False, True, tidx)
            cute.arch.cp_async_commit_group()
            _row_lbidx(
                pLb,
                pIdx,
                lbt_base + Int64(tn) * Int64(4096) + Int64(h2 * RM * CT),
                (lp64 * Int64(CAPT) + Int64(tn)) * Int64(8192) + Int64(h2 * RM * CT),
                tScS,
                nLb,
                nS,
                nE,
            )
        rdx = cute.make_rmem_tensor_like(acc_S, Float32)
        tw = wbase + Int64(t) * Int64(4096) + Int64(h2 * RM * CT)
        NS = cute.size(acc_S)
        c2s = cute.make_rmem_tensor((NS,), Float32)
        cds = cute.make_rmem_tensor((NS,), Float32)
        cores = cute.make_rmem_tensor((NS,), Float32)
        ms = cute.make_rmem_tensor((NS,), Float32)
        sss = cute.make_rmem_tensor((NS,), Float32)
        tss = cute.make_rmem_tensor((NS,), Float32)
        e0s = cute.make_rmem_tensor((NS,), Int32)
        cnts = cute.make_rmem_tensor((NS,), Int32)
        nmax = Int32(0)
        for i in cutlass.range_constexpr(NS):
            crd = tScS[i]
            rl = crd[0]
            c = crd[1]
            e0s[i] = elo + cS[i]
            cn = cE[i] - cS[i]
            cnts[i] = cn
            nmax = cutlass.max(nmax, cn)
            x = acc_S[i] * scale
            ax = x
            if x < 0.0:
                ax = -x
            capv = x
            capd = Float32(1.0)
            if ax > 8.0:
                th = cute.math.tanh((ax - 8.0) * 0.5)
                sg = Float32(1.0)
                if x < 0.0:
                    sg = Float32(-1.0)
                capv = sg * (8.0 + 2.0 * th)
                capd = 1.0 - th * th
            c2 = capv * LOG2E
            c2s[i] = c2
            cds[i] = capd
            core = c2 + cLb[i]
            cores[i] = core
            ms[i] = core
            sss[i] = Float32(1.0)
            tss[i] = Float32(0.0)
        for sh in cutlass.range_constexpr(5):
            nmax = cutlass.max(nmax, cute.arch.shuffle_sync_bfly(nmax, offset=1 << sh))
        for kk in cutlass.range(0, nmax, 1):
            for i in cutlass.range_constexpr(NS):
                if kk < cnts[i]:
                    e = e0s[i] + kk
                    j = e - elo
                    tv = Float32(0.0)
                    bv = Float32(0.0)
                    if j < ENT_CAP:
                        tv = sET[j]
                        bv = sEB[j]
                    else:
                        tv = pTl[e]
                        bv = pBl[e]
                    term = tv * c2s[i] + bv
                    mo = ms[i]
                    mn = cutlass.max(mo, term)
                    fa = cute.math.exp2(mo - mn, fastmath=True)
                    fb = cute.math.exp2(term - mn, fastmath=True)
                    sss[i] = sss[i] * fa + fb
                    tss[i] = tss[i] * fa + tv * fb
                    ms[i] = mn
        for i in cutlass.range_constexpr(NS):
            crd = tScS[i]
            rl = crd[0]
            c = crd[1]
            ssum = sss[i]
            s2 = ms[i] + cute.math.log2(ssum, fastmath=True)
            live = Int32(0)
            if cores[i] > -5.0e29:
                live = Int32(1)
            if cnts[i] > 0:
                live = Int32(1)
            p_ = Float32(0.0)
            g = Float32(0.0)
            dxs = Float32(0.0)
            gwc = Float32(0.0)
            if live != 0:
                p_ = cute.math.exp2(s2 - sLSE[rl], fastmath=True)
                g = p_ * (acc_dP[i] - sD[rl]) * LN2
                ec = cute.math.exp2(cores[i] - ms[i], fastmath=True)
                inv = 1.0 / ssum
                gwc = g * ec * inv
                dxs = g * (ec + tss[i]) * inv * (LOG2E * scale) * cds[i]
            rdx[i] = dxs
            o_ = tw + Int64(rl * CT + c)
            pWP[o_] = p_
            pWX[o_] = dxs
            if cLb[i] > -5.0e29:
                pWlb[o_] = gwc
            sLb[rl, c] = c2s[i]
            sS2[rl, c] = s2
            sG[rl, c] = g
        _store_split_acc(rdx, sX, tm_s, tidx)
        cute.arch.barrier()
        _gemm6(tm_q, thr_q, acc_dQ, sX, sKt, cpA_q, cpB_q)
        for j in cutlass.range(tidx, ehi - elo, NT):
            e = elo + j
            pl_ = Int32(0)
            tv = Float32(0.0)
            bv = Float32(0.0)
            if j < ENT_CAP:
                tv = sET[j]
                bv = sEB[j]
                pl_ = sEP[j] - h2 * RM * CT
            else:
                tv = pTl[e]
                bv = pBl[e]
                pl_ = pPl[e] - h2 * RM * CT
            rl = pl_ // CT
            c = pl_ - rl * CT
            c2 = sLb[rl, c]
            gw = sG[rl, c] * cute.math.exp2(tv * c2 + bv - sS2[rl, c], fastmath=True)
            pWbl[e] = gw
            pWtl[e] = gw * c2
        cute.arch.barrier()
        if kt + 1 < nlive:
            _row_issue_kv(pXS, xs_head, plane, sCols[kt + 1] & 1023, sK, sV, True, False, tidx)
            _row_issue_ent(pTl, pBl, pPl, sE0[kt + 1], sE1[kt + 1], sET, sEB, sEP, tidx)
            cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    dbase = Int64(ln) * Int64(sdL) + Int64(pk) * Int64(sdP) + Int64(h) * Int64(sdH)
    pbase = ((Int64(ch) * Int64(HG) + Int64(hy)) * Int64(NLP) + lp64) * Int64(Npad) * Int64(DH)
    tQcQ = thr_q.partition_C(cute.make_identity_tensor((RM, DH)))
    for i in cutlass.range_constexpr(cute.size(acc_dQ)):
        crd = tQcQ[i]
        row = row0 + crd[0]
        if row < N:
            if NCH == 1:
                pdQ[dbase + Int64(row) * Int64(sdR) + Int64(crd[1])] = acc_dQ[i]
            else:
                pDQP[pbase + Int64(row) * Int64(DH) + Int64(crd[1])] = acc_dQ[i]


@cute.jit
def _col_issue(
    pXS: cute.Pointer,
    xs_head: Int64,
    plane: Int64,
    sItem: cute.Tensor,
    k: Int32,
    sQd: cute.Tensor,
    sdOd: cute.Tensor,
    tidx: Int32,
):
    row0 = sItem[k] * RM
    for s in cutlass.range_constexpr(3):
        _cp_tile(
            pXS,
            xs_head + Int64(0 * 3 + s) * plane + Int64(row0) * Int64(DH),
            sQd[None, None, s],
            RM,
            DH,
            DH,
            BFloat16,
            tidx,
        )
        _cp_tile(
            pXS,
            xs_head + Int64(3 * 3 + s) * plane + Int64(row0) * Int64(DH),
            sdOd[None, None, s],
            RM,
            DH,
            DH,
            BFloat16,
            tidx,
        )


@cute.jit
def _col_prefetch(
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    wbase: Int64,
    sItem: cute.Tensor,
    sItT: cute.Tensor,
    k: Int32,
    rP: cute.Tensor,
    rX: cute.Tensor,
    tidx: Int32,
):
    c = sItem[k]
    tw = wbase + Int64(sItT[k]) * Int64(4096) + Int64((c % 2) * RM * CT)
    _ld_regs(pWP, tw, rP, RM, CT, tidx)
    _ld_regs(pWX, tw, rX, RM, CT, tidx)


@cute.jit
def _col_step(
    k: Int32,
    nit: Int32,
    pXS: cute.Pointer,
    xs_head: Int64,
    plane: Int64,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    wbase: Int64,
    sItem: cute.Tensor,
    sItT: cute.Tensor,
    rP: cute.Tensor,
    rX: cute.Tensor,
    sP: cute.Tensor,
    sX: cute.Tensor,
    sPt: cute.Tensor,
    sXt: cute.Tensor,
    sQc: cute.Tensor,
    sdOc: cute.Tensor,
    sQn: cute.Tensor,
    sdOn: cute.Tensor,
    tm: cute.TiledMma,
    thr,
    acc_dV: cute.Tensor,
    acc_dK: cute.Tensor,
    cpA,
    cpB,
    tidx: Int32,
):
    """One 64-row chunk: start the next chunk's q / dO copies, split this chunk's prefetched P / dx into smem, prefetch the next P / dx into registers, then dV += P^T dO and dK += dx^T q."""
    if k + 1 < nit:
        _col_issue(pXS, xs_head, plane, sItem, k + 1, sQn, sdOn, tidx)
    cute.arch.cp_async_commit_group()
    _st_split(rP, sP, RM, CT, tidx)
    _st_split(rX, sX, RM, CT, tidx)
    if k + 1 < nit:
        _col_prefetch(pWP, pWX, wbase, sItem, sItT, k + 1, rP, rX, tidx)
    cute.arch.cp_async_wait_group(1)
    cute.arch.barrier()
    sQt = cute.composition(sQc, cute.make_ordered_layout((DH, RM, 3), order=(1, 0, 2)))
    sdOt = cute.composition(sdOc, cute.make_ordered_layout((DH, RM, 3), order=(1, 0, 2)))
    _gemm6x2(tm, thr, acc_dV, acc_dV, acc_dK, acc_dK, sPt, sdOt, sXt, sQt, cpA, cpB)
    cute.arch.barrier()


@cute.kernel
def _col_kernel(
    pXS: cute.Pointer,
    pTileOf: cute.Pointer,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    pdK: cute.Pointer,
    pdV: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    N: Int32,
    T: Int32,
    TC: Int32,
    CAPT: Int32,
    P: Int32,
    HD: Int32,
    h0: Int32,
    NLP: Int32,
    CPC: Int32,
    pHalf: cute.Pointer,
):
    """CTA = (32-col tile b, head): loops the 64-row chunks of the row tiles that keep b."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    b, hy, lp = cute.arch.block_idx()
    h = h0 + hy
    ln = lp // P
    pk = lp % P
    lp64 = Int64(lp)
    Npad = T * 128

    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(ColStorage)
    a128 = _atom(DH)
    sQA = st.sQA.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sdOA = st.sdOA.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sQB = st.sQB.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sdOB = st.sdOB.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sP = st.sP.get_tensor(cute.tile_to_shape(_atom(CT), (RM, CT, 3), (0, 1, 2)))
    sX = st.sX.get_tensor(cute.tile_to_shape(_atom(CT), (RM, CT, 3), (0, 1, 2)))
    sItem = st.sItem.get_tensor(cute.make_layout((512,)))
    sItT = st.sItT.get_tensor(cute.make_layout((512,)))
    sTile = st.sTile.get_tensor(cute.make_layout((256,)))
    sFlag = st.sFlag.get_tensor(cute.make_layout((256,)))
    sCnt = st.sCnt.get_tensor(cute.make_layout((4,)))
    sPt = cute.composition(sP, cute.make_ordered_layout((CT, RM, 3), order=(1, 0, 2)))
    sXt = cute.composition(sX, cute.make_ordered_layout((CT, RM, 3), order=(1, 0, 2)))

    tob = pTileOf + lp64 * Int64(T) * Int64(TC)
    for a in cutlass.range(tidx, T, NT):
        t = tob[Int64(a) * Int64(TC) + Int64(b)]
        f = Int32(0)
        if t >= 0:
            f = pHalf[(lp64 * Int64(CAPT) + Int64(t)) * Int64(4) + Int64(3)]
        sTile[a] = t
        sFlag[a] = f
    cute.arch.barrier()
    if tidx == 0:
        n = Int32(0)
        for c in cutlass.range(0, 2 * T, 1):
            a = c // 2
            t = sTile[a]
            if t >= 0:
                if ((sFlag[a] >> (c % 2)) & 1) != 0:
                    if c * RM < N:
                        sItem[n] = c
                        sItT[n] = t
                        n = n + 1
        sCnt[0] = n
    cute.arch.barrier()
    nit = sCnt[0]

    mma_atom = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    ldsT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    tm = cute.make_tiled_mma(mma_atom, (2, 4, 1), permutation_mnk=(32, 64, 16))
    thr = tm.get_slice(tidx)
    cpA = cute.make_tiled_copy_A(ldsT, tm).get_slice(tidx)
    cpB = cute.make_tiled_copy_B(ldsT, tm).get_slice(tidx)
    acc_dK = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    acc_dV = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    acc_dK.fill(0.0)
    acc_dV.fill(0.0)

    xs_head = (lp64 * Int64(HD) + Int64(h)) * Int64(12) * Int64(Npad) * Int64(DH)
    plane = Int64(Npad) * Int64(DH)
    wbase = (Int64(hy) * Int64(NLP) + lp64) * Int64(CAPT) * Int64(4096)
    rP = _regs_like(RM, CT, tidx)
    rX = _regs_like(RM, CT, tidx)

    if nit > 0:
        _col_issue(pXS, xs_head, plane, sItem, Int32(0), sQA, sdOA, tidx)
        cute.arch.cp_async_commit_group()
        _col_prefetch(pWP, pWX, wbase, sItem, sItT, Int32(0), rP, rX, tidx)
    for kk in cutlass.range(0, nit, 2):
        _col_step(
            kk,
            nit,
            pXS,
            xs_head,
            plane,
            pWP,
            pWX,
            wbase,
            sItem,
            sItT,
            rP,
            rX,
            sP,
            sX,
            sPt,
            sXt,
            sQA,
            sdOA,
            sQB,
            sdOB,
            tm,
            thr,
            acc_dV,
            acc_dK,
            cpA,
            cpB,
            tidx,
        )
        if kk + 1 < nit:
            _col_step(
                kk + 1,
                nit,
                pXS,
                xs_head,
                plane,
                pWP,
                pWX,
                wbase,
                sItem,
                sItT,
                rP,
                rX,
                sP,
                sX,
                sPt,
                sXt,
                sQB,
                sdOB,
                sQA,
                sdOA,
                tm,
                thr,
                acc_dV,
                acc_dK,
                cpA,
                cpB,
                tidx,
            )
    cute.arch.cp_async_wait_group(0)
    dbase = Int64(ln) * Int64(sdL) + Int64(pk) * Int64(sdP) + Int64(h) * Int64(sdH)
    tKcK = thr.partition_C(cute.make_identity_tensor((CT, DH)))
    for i in cutlass.range_constexpr(cute.size(acc_dK)):
        crd = tKcK[i]
        col = b * CT + crd[0]
        if col < N:
            o_ = dbase + Int64(col) * Int64(sdR) + Int64(crd[1])
            pdK[o_] = acc_dK[i]
            pdV[o_] = acc_dV[i]


@cute.kernel
def _col4_kernel(
    pXS: cute.Pointer,
    pTileOf: cute.Pointer,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    pdK: cute.Pointer,
    pdV: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    N: Int32,
    T: Int32,
    TC: Int32,
    CAPT: Int32,
    P: Int32,
    HD: Int32,
    h0: Int32,
    NLP: Int32,
    CPC: Int32,
    pHalf: cute.Pointer,
):
    """Four adjacent column tiles per CTA, reusing each live q / dO row chunk across all four dK / dV outputs."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bx, hy, lp = cute.arch.block_idx()
    b0 = bx * 4
    b1 = b0 + 1
    b2 = b0 + 2
    b3 = b0 + 3
    h = h0 + hy
    ln = lp // P
    pk = lp % P
    lp64 = Int64(lp)
    Npad = T * 128

    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(ColStorage)
    a128 = _atom(DH)
    sQ = st.sQA.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sdO = st.sdOA.get_tensor(cute.tile_to_shape(a128, (RM, DH, 3), (0, 1, 2)))
    sP = st.sP.get_tensor(cute.tile_to_shape(_atom(CT), (RM, CT, 3), (0, 1, 2)))
    sX = st.sX.get_tensor(cute.tile_to_shape(_atom(CT), (RM, CT, 3), (0, 1, 2)))
    sT0 = st.sItem.get_tensor(cute.make_layout((512,)))
    sT1 = st.sItT.get_tensor(cute.make_layout((512,)))
    sT2 = cute.make_tensor(
        cute.recast_ptr(st.sQB.get_tensor(cute.make_layout((RM * DH * 3,))).iterator, dtype=Int32),
        cute.make_layout((512,)),
    )
    sT3 = cute.make_tensor(
        cute.recast_ptr(st.sdOB.get_tensor(cute.make_layout((RM * DH * 3,))).iterator, dtype=Int32),
        cute.make_layout((512,)),
    )
    sPt = cute.composition(sP, cute.make_ordered_layout((CT, RM, 3), order=(1, 0, 2)))
    sXt = cute.composition(sX, cute.make_ordered_layout((CT, RM, 3), order=(1, 0, 2)))
    sQt = cute.composition(sQ, cute.make_ordered_layout((DH, RM, 3), order=(1, 0, 2)))
    sdOt = cute.composition(sdO, cute.make_ordered_layout((DH, RM, 3), order=(1, 0, 2)))

    tob = pTileOf + lp64 * Int64(T) * Int64(TC)
    for c in cutlass.range(tidx, 2 * T, NT):
        a = c // 2
        hf = c % 2
        t0 = Int32(-1)
        t1 = Int32(-1)
        t2 = Int32(-1)
        t3 = Int32(-1)
        if c * RM < N:
            t0 = tob[Int64(a) * Int64(TC) + Int64(b0)]
            if t0 >= 0:
                f0 = pHalf[(lp64 * Int64(CAPT) + Int64(t0)) * Int64(4) + Int64(3)]
                if ((f0 >> hf) & 1) == 0:
                    t0 = Int32(-1)
            if b1 < TC:
                t1 = tob[Int64(a) * Int64(TC) + Int64(b1)]
                if t1 >= 0:
                    f1 = pHalf[(lp64 * Int64(CAPT) + Int64(t1)) * Int64(4) + Int64(3)]
                    if ((f1 >> hf) & 1) == 0:
                        t1 = Int32(-1)
            if b2 < TC:
                t2 = tob[Int64(a) * Int64(TC) + Int64(b2)]
                if t2 >= 0:
                    f2 = pHalf[(lp64 * Int64(CAPT) + Int64(t2)) * Int64(4) + Int64(3)]
                    if ((f2 >> hf) & 1) == 0:
                        t2 = Int32(-1)
            if b3 < TC:
                t3 = tob[Int64(a) * Int64(TC) + Int64(b3)]
                if t3 >= 0:
                    f3 = pHalf[(lp64 * Int64(CAPT) + Int64(t3)) * Int64(4) + Int64(3)]
                    if ((f3 >> hf) & 1) == 0:
                        t3 = Int32(-1)
        sT0[c] = t0
        sT1[c] = t1
        sT2[c] = t2
        sT3[c] = t3
    cute.arch.barrier()

    mma_atom = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    ldsT = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    tm = cute.make_tiled_mma(mma_atom, (2, 4, 1), permutation_mnk=(32, 64, 16))
    thr = tm.get_slice(tidx)
    cpA = cute.make_tiled_copy_A(ldsT, tm).get_slice(tidx)
    cpB = cute.make_tiled_copy_B(ldsT, tm).get_slice(tidx)
    accK0 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accV0 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accK1 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accV1 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accK2 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accV2 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accK3 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accV3 = cute.make_rmem_tensor(thr.partition_shape_C((CT, DH)), Float32)
    accK0.fill(0.0)
    accV0.fill(0.0)
    accK1.fill(0.0)
    accV1.fill(0.0)
    accK2.fill(0.0)
    accV2.fill(0.0)
    accK3.fill(0.0)
    accV3.fill(0.0)

    xs_head = (lp64 * Int64(HD) + Int64(h)) * Int64(12) * Int64(Npad) * Int64(DH)
    plane = Int64(Npad) * Int64(DH)
    wbase = (Int64(hy) * Int64(NLP) + lp64) * Int64(CAPT) * Int64(4096)
    rP = _regs_like(RM, CT, tidx)
    rX = _regs_like(RM, CT, tidx)
    for c in cutlass.range(0, 2 * T, 1):
        t0 = sT0[c]
        t1 = sT1[c]
        t2 = sT2[c]
        t3 = sT3[c]
        if t0 >= 0 or t1 >= 0 or t2 >= 0 or t3 >= 0:
            row0 = c * RM
            for s in cutlass.range_constexpr(3):
                _cp_tile(
                    pXS,
                    xs_head + Int64(0 * 3 + s) * plane + Int64(row0) * Int64(DH),
                    sQ[None, None, s],
                    RM,
                    DH,
                    DH,
                    BFloat16,
                    tidx,
                )
                _cp_tile(
                    pXS,
                    xs_head + Int64(3 * 3 + s) * plane + Int64(row0) * Int64(DH),
                    sdO[None, None, s],
                    RM,
                    DH,
                    DH,
                    BFloat16,
                    tidx,
                )
            cute.arch.cp_async_commit_group()
            if t0 >= 0:
                tw = wbase + Int64(t0) * Int64(4096) + Int64((c % 2) * RM * CT)
                _ld_regs(pWP, tw, rP, RM, CT, tidx)
                _ld_regs(pWX, tw, rX, RM, CT, tidx)
                _st_split(rP, sP, RM, CT, tidx)
                _st_split(rX, sX, RM, CT, tidx)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            if t0 >= 0:
                _gemm6x2(tm, thr, accV0, accV0, accK0, accK0, sPt, sdOt, sXt, sQt, cpA, cpB)
            cute.arch.barrier()
            if t1 >= 0:
                tw = wbase + Int64(t1) * Int64(4096) + Int64((c % 2) * RM * CT)
                _ld_regs(pWP, tw, rP, RM, CT, tidx)
                _ld_regs(pWX, tw, rX, RM, CT, tidx)
                _st_split(rP, sP, RM, CT, tidx)
                _st_split(rX, sX, RM, CT, tidx)
                cute.arch.barrier()
                _gemm6x2(tm, thr, accV1, accV1, accK1, accK1, sPt, sdOt, sXt, sQt, cpA, cpB)
                cute.arch.barrier()
            if t2 >= 0:
                tw = wbase + Int64(t2) * Int64(4096) + Int64((c % 2) * RM * CT)
                _ld_regs(pWP, tw, rP, RM, CT, tidx)
                _ld_regs(pWX, tw, rX, RM, CT, tidx)
                _st_split(rP, sP, RM, CT, tidx)
                _st_split(rX, sX, RM, CT, tidx)
                cute.arch.barrier()
                _gemm6x2(tm, thr, accV2, accV2, accK2, accK2, sPt, sdOt, sXt, sQt, cpA, cpB)
                cute.arch.barrier()
            if t3 >= 0:
                tw = wbase + Int64(t3) * Int64(4096) + Int64((c % 2) * RM * CT)
                _ld_regs(pWP, tw, rP, RM, CT, tidx)
                _ld_regs(pWX, tw, rX, RM, CT, tidx)
                _st_split(rP, sP, RM, CT, tidx)
                _st_split(rX, sX, RM, CT, tidx)
                cute.arch.barrier()
                _gemm6x2(tm, thr, accV3, accV3, accK3, accK3, sPt, sdOt, sXt, sQt, cpA, cpB)
                cute.arch.barrier()

    dbase = Int64(ln) * Int64(sdL) + Int64(pk) * Int64(sdP) + Int64(h) * Int64(sdH)
    tKcK = thr.partition_C(cute.make_identity_tensor((CT, DH)))
    for i in cutlass.range_constexpr(cute.size(accK0)):
        crd = tKcK[i]
        cc = crd[0]
        d = crd[1]
        col0 = b0 * CT + cc
        if col0 < N:
            o0 = dbase + Int64(col0) * Int64(sdR) + Int64(d)
            pdK[o0] = accK0[i]
            pdV[o0] = accV0[i]
        col1 = b1 * CT + cc
        if col1 < N:
            o1 = dbase + Int64(col1) * Int64(sdR) + Int64(d)
            pdK[o1] = accK1[i]
            pdV[o1] = accV1[i]
        col2 = b2 * CT + cc
        if col2 < N:
            o2 = dbase + Int64(col2) * Int64(sdR) + Int64(d)
            pdK[o2] = accK2[i]
            pdV[o2] = accV2[i]
        col3 = b3 * CT + cc
        if col3 < N:
            o3 = dbase + Int64(col3) * Int64(sdR) + Int64(d)
            pdK[o3] = accK3[i]
            pdV[o3] = accV3[i]


@cute.jit
def _split_rows(
    src: cute.Pointer,
    base: Int64,
    rs: Int64,
    X: cutlass.Constexpr[int],
    pXS: cute.Pointer,
    xs_head: Int64,
    plane: Int64,
    a: Int32,
    N: Int32,
    tidx: Int32,
):
    """Rows a*128 .. a*128+127 of one head of tensor X (fp32, row stride rs) -> bf16 hi / mid / lo planes (zero rows >= N)."""
    NIT = 128 * DH // 4 // NT
    regs = [cute.make_rmem_tensor((4,), Float32) for _ in range(NIT)]
    for it in cutlass.range_constexpr(NIT):
        ci = it * NT + tidx
        row = a * 128 + ci // (DH // 4)
        if row >= N:
            row = N - 1
        off = cute.assume(base + Int64(row) * Int64(rs) + Int64((ci % (DH // 4)) * 4), divby=4)
        regs[it].store(cute.make_tensor(src + off, cute.make_layout((4,))).load())
    for it in cutlass.range_constexpr(NIT):
        ci = it * NT + tidx
        row = a * 128 + ci // (DH // 4)
        d0 = (ci % (DH // 4)) * 4
        if row >= N:
            regs[it].fill(0.0)
        h_, m_, l_ = _split3(regs[it].load())
        for s in cutlass.range_constexpr(3):
            f = cute.make_rmem_tensor((4,), BFloat16)
            if cutlass.const_expr(s == 0):
                f.store(h_)
            elif cutlass.const_expr(s == 1):
                f.store(m_)
            else:
                f.store(l_)
            doff = cute.assume(
                xs_head + Int64(X * 3 + s) * plane + Int64(row) * Int64(DH) + Int64(d0), divby=4
            )
            cute.make_tensor(pXS + doff, cute.make_layout((4,))).store(f.load())


@cute.kernel
def _prep_kernel(
    pQ: cute.Pointer,
    pK: cute.Pointer,
    pV: cute.Pointer,
    pO: cute.Pointer,
    pdO: cute.Pointer,
    pXS: cute.Pointer,
    pD: cute.Pointer,
    pRowptr: cute.Pointer,
    pCols: cute.Pointer,
    pTileOf: cute.Pointer,
    pOff: cute.Pointer,
    pPair: cute.Pointer,
    pCounts: cute.Pointer,
    pIdx: cute.Pointer,
    pHalf: cute.Pointer,
    sqL: Int64,
    sqP: Int64,
    sqH: Int64,
    sqR: Int64,
    soL: Int64,
    soP: Int64,
    soR: Int64,
    N: Int32,
    T: Int32,
    TC: Int32,
    CAPT: Int32,
    CAPE: Int32,
    P: Int32,
    HD: Int32,
    pLbt: cute.Pointer,
):
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bx, lp, _ = cute.arch.block_idx()
    ln = lp // P
    pk = lp % P
    lp64 = Int64(lp)
    wid = tidx // 32
    lane = tidx % 32
    Npad = T * 128
    smem = cutlass.utils.SmemAllocator()
    sFl = smem.allocate_tensor(Int32, cute.make_layout((NW,)), byte_alignment=16)
    if bx < T * HD * 4:
        X = bx % 4
        h = (bx // 4) % HD
        a = bx // (4 * HD)
        xs_head = (lp64 * Int64(HD) + Int64(h)) * Int64(12) * Int64(Npad) * Int64(DH)
        plane = Int64(Npad) * Int64(DH)
        qbase = Int64(ln) * Int64(sqL) + Int64(pk) * Int64(sqP) + Int64(h) * Int64(sqH)
        obase = Int64(ln) * Int64(soL) + Int64(pk) * Int64(soP) + Int64(h) * Int64(DH)
        if X == 0:
            _split_rows(pQ, qbase, sqR, 0, pXS, xs_head, plane, a, N, tidx)
        if X == 1:
            _split_rows(pK, qbase, sqR, 1, pXS, xs_head, plane, a, N, tidx)
        if X == 2:
            _split_rows(pV, qbase, sqR, 2, pXS, xs_head, plane, a, N, tidx)
        if X == 3:
            _split_rows(pdO, obase, soR, 3, pXS, xs_head, plane, a, N, tidx)
        if X == 3:
            dbase = (lp64 * Int64(HD) + Int64(h)) * Int64(Npad)
            RPW = 128 // NW
            accs = cute.make_rmem_tensor((RPW,), Float32)
            for rr in cutlass.range_constexpr(RPW):
                row = a * 128 + wid * RPW + rr
                if row >= N:
                    row = N - 1
                off = cute.assume(obase + Int64(row) * Int64(soR) + Int64(lane * 4), divby=4)
                o4 = cute.make_tensor(pO + off, cute.make_layout((4,))).load()
                d4 = cute.make_tensor(pdO + off, cute.make_layout((4,))).load()
                accs[rr] = (o4 * d4).reduce(cute.ReductionOp.ADD, 0.0, 0)
            for rr in cutlass.range_constexpr(RPW):
                acc = accs[rr]
                for sh in cutlass.range_constexpr(5):
                    acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1 << sh)
                row = a * 128 + wid * RPW + rr
                if row >= N:
                    acc = Float32(0.0)
                if lane == 0:
                    pD[dbase + Int64(row)] = acc
        if X == 0:
            if h == 0:
                tob = pTileOf + (lp64 * Int64(T) + Int64(a)) * Int64(TC)
                for c in cutlass.range(tidx, TC, NT):
                    tob[c] = -1
                cute.arch.barrier()
                rp = pRowptr + lp64 * Int64(T + 1)
                t0 = rp[a]
                t1 = rp[a + 1]
                if t1 > CAPT:
                    t1 = CAPT
                for t in cutlass.range(t0 + tidx, t1, NT):
                    cc = pCols[lp64 * Int64(CAPT) + Int64(t)]
                    if cc >= 0:
                        if cc < TC:
                            tob[cc] = t
    else:
        t = bx - T * HD * 4
        nnz = pCounts[lp64 * Int64(3)]
        if t < nnz:
            ib = pIdx + (lp64 * Int64(CAPT) + Int64(t)) * Int64(8192)
            er = pHalf + (lp64 * Int64(CAPT) + Int64(t)) * Int64(4)
            eo = pOff + lp64 * Int64(CAPT + 1)
            ea = Int32(eo[t])
            eb = Int32(eo[t + 1])
            for i in cutlass.range_constexpr(8192 // NT):
                ib[i * NT + tidx] = 0
            if tidx == 0:
                er[0] = ea
                er[1] = eb
                er[2] = eb
                er[3] = 0
            cute.arch.barrier()
            pPl = pPair + lp64 * Int64(CAPE)
            for e in cutlass.range(ea + tidx, eb, NT):
                if pPl[e] >= RM * CT:
                    hfirst = Int32(1)
                    if e > ea:
                        if pPl[e - 1] >= RM * CT:
                            hfirst = Int32(0)
                    if hfirst != 0:
                        er[1] = e
            cute.arch.barrier()
            hb = er[1]
            lbt = pLbt + (lp64 * Int64(CAPT) + Int64(t)) * Int64(4096)
            fl = Int32(0)
            for j in cutlass.range_constexpr(4096 // NT):
                if lbt[tidx * (4096 // NT) + j] > -5.0e29:
                    fl = Int32(1)
            for sh in cutlass.range_constexpr(5):
                fl = cutlass.max(fl, cute.arch.shuffle_sync_bfly(fl, offset=1 << sh))
            if lane == 0:
                sFl[wid] = fl
            cute.arch.barrier()
            if tidx == 0:
                f0 = Int32(0)
                f1 = Int32(0)
                for w in cutlass.range_constexpr(NW // 2):
                    f0 = cutlass.max(f0, sFl[w])
                    f1 = cutlass.max(f1, sFl[NW // 2 + w])
                if hb > ea:
                    f0 = Int32(1)
                if eb > hb:
                    f1 = Int32(1)
                er[3] = f0 | (f1 << 1)
            for e in cutlass.range(ea + tidx, eb, NT):
                pr = pPl[e]
                base = ea
                if pr >= RM * CT:
                    base = hb
                if pr >= 0:
                    if pr < 4096:
                        first = Int32(1)
                        if e > ea:
                            if pPl[e - 1] == pr:
                                first = Int32(0)
                        last = Int32(1)
                        if e + 1 < eb:
                            if pPl[e + 1] == pr:
                                last = Int32(0)
                        if first != 0:
                            ib[pr] = e - base
                        if last != 0:
                            ib[4096 + pr] = e + 1 - base


@cute.kernel
def _reduce_kernel(
    pWlb: cute.Pointer,
    pWet: cute.Pointer,
    pWeb: cute.Pointer,
    pdlb: cute.Pointer,
    pdet: cute.Pointer,
    pdeb: cute.Pointer,
    pCounts: cute.Pointer,
    NLP: Int32,
    CAPT: Int32,
    CAPE: Int32,
    HG: Int32,
    accum: Int32,
    nb1: Int32,
    nb2: Int32,
    pDQP: cute.Pointer,
    pdQ: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    N: Int32,
    T: Int32,
    P: Int32,
    h0: Int32,
    NCH: Int32,
    pLbt: cute.Pointer,
):
    cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    gdx, _, _ = cute.arch.grid_dim()
    tile_q = Int64(1024)
    per_lp4 = Int64(CAPT) * tile_q
    tot4 = Int64(NLP) * per_lp4
    if bx < nb1:
        i = Int64(bx) * Int64(256) + Int64(tidx)
        step = Int64(nb1) * Int64(256)
        while i < tot4:
            lp = i // per_lp4
            t = (i - lp * per_lp4) // tile_q
            nnz = pCounts[lp * Int64(3)]
            s = cute.make_rmem_tensor((4,), Float32)
            s.fill(0.0)
            if t < Int64(nnz):
                lb4 = cute.make_rmem_tensor((4,), Float32)
                lb4.store(
                    cute.make_tensor(
                        pLbt + cute.assume(i * Int64(4), divby=4), cute.make_layout((4,))
                    ).load()
                )
                anyc = Int32(0)
                for j in cutlass.range_constexpr(4):
                    if lb4[j] > -5.0e29:
                        anyc = Int32(1)
                if anyc != 0:
                    for hh in cutlass.range(0, HG, 1):
                        src = cute.make_rmem_tensor((4,), Float32)
                        src.store(
                            cute.make_tensor(
                                pWlb + cute.assume((Int64(hh) * tot4 + i) * Int64(4), divby=4),
                                cute.make_layout((4,)),
                            ).load()
                        )
                        for j in cutlass.range_constexpr(4):
                            if lb4[j] > -5.0e29:
                                s[j] = s[j] + src[j]
                if accum != 0:
                    src = cute.make_tensor(
                        pdlb + cute.assume(i * Int64(4), divby=4), cute.make_layout((4,))
                    )
                    s.store(s.load() + src.load())
            dst = cute.make_tensor(
                pdlb + cute.assume(i * Int64(4), divby=4), cute.make_layout((4,))
            )
            dst.store(s.load())
            i = i + step
    elif bx >= nb1 + nb2:
        Npad = T * 128
        totQ = Int64(HG) * Int64(NLP) * Int64(N) * Int64(DH // 4)
        i = Int64(bx - nb1 - nb2) * Int64(256) + Int64(tidx)
        step = Int64(gdx - nb1 - nb2) * Int64(256)
        while i < totQ:
            d4 = i % Int64(DH // 4)
            r_ = i // Int64(DH // 4)
            row = r_ % Int64(N)
            r2 = r_ // Int64(N)
            lp = r2 % Int64(NLP)
            hy = r2 // Int64(NLP)
            s = cute.make_rmem_tensor((4,), Float32)
            s.fill(0.0)
            for c in cutlass.range(0, NCH, 1):
                src = cute.make_tensor(
                    pDQP
                    + cute.assume(
                        (((Int64(c) * Int64(HG) + hy) * Int64(NLP) + lp) * Int64(Npad) + row)
                        * Int64(DH)
                        + d4 * Int64(4),
                        divby=4,
                    ),
                    cute.make_layout((4,)),
                )
                s.store(s.load() + src.load())
            ln = lp // Int64(P)
            pk = lp - ln * Int64(P)
            o_ = ln * sdL + pk * sdP + (Int64(h0) + hy) * sdH + row * sdR + d4 * Int64(4)
            dst = cute.make_tensor(pdQ + cute.assume(o_, divby=4), cute.make_layout((4,)))
            dst.store(s.load())
            i = i + step
    else:
        totE = Int64(NLP) * Int64(CAPE)
        i = Int64(bx - nb1) * Int64(256) + Int64(tidx)
        step = Int64(nb2) * Int64(256)
        while i < totE:
            lp = i // Int64(CAPE)
            e = i - lp * Int64(CAPE)
            ne = pCounts[lp * Int64(3) + Int64(1)]
            st_ = Float32(0.0)
            sb_ = Float32(0.0)
            if e < Int64(ne):
                for hh in cutlass.range(0, HG, 1):
                    st_ = st_ + pWet[Int64(hh) * totE + i]
                    sb_ = sb_ + pWeb[Int64(hh) * totE + i]
                if accum != 0:
                    st_ = st_ + pdet[i]
                    sb_ = sb_ + pdeb[i]
            pdet[i] = st_
            pdeb[i] = sb_
            i = i + step


@cute.jit
def _launch_prep(
    pQ: cute.Pointer,
    pK: cute.Pointer,
    pV: cute.Pointer,
    pO: cute.Pointer,
    pdO: cute.Pointer,
    pXS: cute.Pointer,
    pD: cute.Pointer,
    pRowptr: cute.Pointer,
    pCols: cute.Pointer,
    pTileOf: cute.Pointer,
    pOff: cute.Pointer,
    pPair: cute.Pointer,
    pCounts: cute.Pointer,
    pIdx: cute.Pointer,
    pHalf: cute.Pointer,
    sqL: Int64,
    sqP: Int64,
    sqH: Int64,
    sqR: Int64,
    soL: Int64,
    soP: Int64,
    soR: Int64,
    N: Int32,
    T: Int32,
    TC: Int32,
    CAPT: Int32,
    CAPE: Int32,
    P: Int32,
    HD: Int32,
    NLP: Int32,
    pLbt: cute.Pointer,
    stream: cuda.CUstream,
):
    _prep_kernel(
        pQ,
        pK,
        pV,
        pO,
        pdO,
        pXS,
        pD,
        pRowptr,
        pCols,
        pTileOf,
        pOff,
        pPair,
        pCounts,
        pIdx,
        pHalf,
        sqL,
        sqP,
        sqH,
        sqR,
        soL,
        soP,
        soR,
        N,
        T,
        TC,
        CAPT,
        CAPE,
        P,
        HD,
        pLbt,
    ).launch(grid=[T * HD * 4 + CAPT, NLP, 1], block=[NT, 1, 1], smem=64, stream=stream)


@cute.jit
def _launch_row(
    pXS: cute.Pointer,
    pLSE: cute.Pointer,
    pD: cute.Pointer,
    pRowptr: cute.Pointer,
    pCols: cute.Pointer,
    pLb: cute.Pointer,
    pOff: cute.Pointer,
    pTt: cute.Pointer,
    pTb: cute.Pointer,
    pIdx: cute.Pointer,
    pHalf: cute.Pointer,
    pPair: cute.Pointer,
    pdQ: cute.Pointer,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    pWlb: cute.Pointer,
    pWet: cute.Pointer,
    pWeb: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    slL: Int64,
    slP: Int64,
    slH: Int64,
    N: Int32,
    T: Int32,
    CAPT: Int32,
    CAPE: Int32,
    P: Int32,
    HD: Int32,
    h0: Int32,
    NLP: Int32,
    scale: Float32,
    HG: Int32,
    NCH: Int32,
    pDQP: cute.Pointer,
    stream: cuda.CUstream,
):
    _row_kernel(
        pXS,
        pLSE,
        pD,
        pRowptr,
        pCols,
        pLb,
        pOff,
        pTt,
        pTb,
        pIdx,
        pHalf,
        pPair,
        pdQ,
        pWP,
        pWX,
        pWlb,
        pWet,
        pWeb,
        sdL,
        sdP,
        sdH,
        sdR,
        slL,
        slP,
        slH,
        N,
        T,
        CAPT,
        CAPE,
        P,
        HD,
        h0,
        NLP,
        scale,
        NCH,
        HG,
        pDQP,
    ).launch(
        grid=[2 * T * NCH, HG, NLP],
        block=[NT, 1, 1],
        smem=RowStorage.size_in_bytes(),
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def _launch_col1(
    pXS: cute.Pointer,
    pTileOf: cute.Pointer,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    pdK: cute.Pointer,
    pdV: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    N: Int32,
    T: Int32,
    TC: Int32,
    CAPT: Int32,
    P: Int32,
    HD: Int32,
    h0: Int32,
    NLP: Int32,
    HG: Int32,
    CPC: Int32,
    pHalf: cute.Pointer,
    stream: cuda.CUstream,
):
    _col_kernel(
        pXS,
        pTileOf,
        pWP,
        pWX,
        pdK,
        pdV,
        sdL,
        sdP,
        sdH,
        sdR,
        N,
        T,
        TC,
        CAPT,
        P,
        HD,
        h0,
        NLP,
        CPC,
        pHalf,
    ).launch(
        grid=[(TC + CPC - 1) // CPC, HG, NLP],
        block=[NT, 1, 1],
        smem=ColStorage.size_in_bytes(),
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def _launch_col4(
    pXS: cute.Pointer,
    pTileOf: cute.Pointer,
    pWP: cute.Pointer,
    pWX: cute.Pointer,
    pdK: cute.Pointer,
    pdV: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    N: Int32,
    T: Int32,
    TC: Int32,
    CAPT: Int32,
    P: Int32,
    HD: Int32,
    h0: Int32,
    NLP: Int32,
    HG: Int32,
    CPC: Int32,
    pHalf: cute.Pointer,
    stream: cuda.CUstream,
):
    _col4_kernel(
        pXS,
        pTileOf,
        pWP,
        pWX,
        pdK,
        pdV,
        sdL,
        sdP,
        sdH,
        sdR,
        N,
        T,
        TC,
        CAPT,
        P,
        HD,
        h0,
        NLP,
        CPC,
        pHalf,
    ).launch(
        grid=[(TC + 3) // 4, HG, NLP],
        block=[NT, 1, 1],
        smem=ColStorage.size_in_bytes(),
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def _launch_reduce(
    pWlb: cute.Pointer,
    pWet: cute.Pointer,
    pWeb: cute.Pointer,
    pdlb: cute.Pointer,
    pdet: cute.Pointer,
    pdeb: cute.Pointer,
    pCounts: cute.Pointer,
    NLP: Int32,
    CAPT: Int32,
    CAPE: Int32,
    HG: Int32,
    accum: Int32,
    nb1: Int32,
    nb2: Int32,
    nb3: Int32,
    pDQP: cute.Pointer,
    pdQ: cute.Pointer,
    sdL: Int64,
    sdP: Int64,
    sdH: Int64,
    sdR: Int64,
    N: Int32,
    T: Int32,
    P: Int32,
    h0: Int32,
    NCH: Int32,
    pLbt: cute.Pointer,
    stream: cuda.CUstream,
):
    _reduce_kernel(
        pWlb,
        pWet,
        pWeb,
        pdlb,
        pdet,
        pdeb,
        pCounts,
        NLP,
        CAPT,
        CAPE,
        HG,
        accum,
        nb1,
        nb2,
        pDQP,
        pdQ,
        sdL,
        sdP,
        sdH,
        sdR,
        N,
        T,
        P,
        h0,
        NCH,
        pLbt,
    ).launch(grid=[nb1 + nb2 + nb3, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)


_compiled = {}
_ARENA = {}
_retired = []


def _ptr(dtype, t, align=16):
    return make_ptr(dtype, t.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=align)


def _fake(dtype, align=16):
    return make_ptr(dtype, 0, cutlass.AddressSpace.gmem, assumed_align=align)


def _get(name):
    fn = _compiled.get(name)
    if fn is not None:
        return fn
    f32, i32, i64, bf = Float32, Int32, Int64, BFloat16
    stream = cuda.CUstream(0)
    z = Int32(0)
    y = Int64(0)
    if name == "prep":
        fn = cute.compile(
            _launch_prep,
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(bf),
            _fake(f32),
            _fake(i32, 4),
            _fake(i32, 4),
            _fake(i32, 4),
            _fake(i64, 8),
            _fake(i32, 4),
            _fake(i32, 4),
            _fake(i32),
            _fake(i32, 4),
            y,
            y,
            y,
            y,
            y,
            y,
            y,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            _fake(f32),
            stream,
        )
    elif name == "row":
        fn = cute.compile(
            _launch_row,
            _fake(bf),
            _fake(f32, 4),
            _fake(f32, 4),
            _fake(i32, 4),
            _fake(i32, 4),
            _fake(f32),
            _fake(i64, 8),
            _fake(f32, 4),
            _fake(f32, 4),
            _fake(i32),
            _fake(i32, 4),
            _fake(i32, 4),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32, 4),
            _fake(f32, 4),
            y,
            y,
            y,
            y,
            y,
            y,
            y,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            Float32(1.0),
            z,
            z,
            _fake(f32),
            stream,
        )
    elif name == "col1" or name == "col4":
        launch = _launch_col1 if name == "col1" else _launch_col4
        fn = cute.compile(
            launch,
            _fake(bf),
            _fake(i32, 4),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            _fake(f32),
            y,
            y,
            y,
            y,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            _fake(i32, 4),
            stream,
        )
    else:
        fn = cute.compile(
            _launch_reduce,
            _fake(f32),
            _fake(f32, 4),
            _fake(f32, 4),
            _fake(f32),
            _fake(f32, 4),
            _fake(f32, 4),
            _fake(i32, 4),
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            _fake(f32),
            _fake(f32),
            y,
            y,
            y,
            y,
            z,
            z,
            z,
            z,
            z,
            _fake(f32),
            stream,
        )
    _compiled[name] = fn
    return fn


_nsm = {}


def _num_sms(dev):
    k = str(dev)
    if k not in _nsm:
        _nsm[k] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _nsm[k]


def _pick_chunks(n_cta, nsm):
    """Split each row's kept-tile list over nch CTAs (partial dQ) to fill the GPU: minimise waves / nch."""
    best, best_cost = 1, None
    for nch in range(1, 9):
        cost = -(-(n_cta * nch) // nsm) / nch + 0.04 * nch
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = nch, cost
    return best


def _pick_cpc(tc, heads, nsm):
    """1 or 2 col tiles per col CTA: 2 halves the q / dO loads but halves the CTA count."""
    c1 = -(-(tc * heads) // nsm)
    c2 = -(-(((tc + 1) // 2) * heads) // nsm) * 2
    return 2 if c2 <= c1 else 1


def setup(context):  # noqa: ARG001
    return {"state": None, "input_buffers": {}}


def _grow(name, numel, dtype, dev):
    """One flat buffer per (name, device), grown geometrically (power-of-two numel) and sliced per call: a shape change that fits allocates and retires nothing; growth retires the old buffer."""
    k = (name, str(dev))
    buf = _ARENA.get(k)
    if buf is None or buf.numel() < numel:
        if buf is not None:
            _retired.append(buf)
        buf = _ARENA[k] = torch.empty(
            1 << max(int(numel) - 1, 0).bit_length(), dtype=dtype, device=dev
        )
    return buf[: max(int(numel), 1)]


def _workspace(dev, nlp, hd, t, tc, capt, cape):
    npad = t * 128
    per_head = nlp * (3 * capt * 4096 + 2 * cape) * 4
    hg = max(1, min(hd, WS_LIMIT // max(per_head, 1)))
    f32, i32 = torch.float32, torch.int32
    return {
        "xs": _grow("xs", nlp * hd * 12 * npad * DH, torch.bfloat16, dev),
        "D": _grow("D", nlp * hd * npad, f32, dev),
        "tileof": _grow("tileof", nlp * t * tc, i32, dev),
        "idx": _grow("idx", nlp * capt * 8192, i32, dev),
        "half": _grow("half", nlp * capt * 4, i32, dev),
        "wp": _grow("wp", hg * nlp * capt * 4096, f32, dev),
        "wx": _grow("wx", hg * nlp * capt * 4096, f32, dev),
        "wlb": _grow("wlb", hg * nlp * capt * 4096, f32, dev),
        "wet": _grow("wet", hg * nlp * cape, f32, dev),
        "web": _grow("web", hg * nlp * cape, f32, dev),
        "dqp": _grow("dqp", 1, f32, dev),
        "hg": hg,
    }


def run(
    q,
    k,
    v,
    o,
    lse,
    do,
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
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):  # noqa: ARG001
    NL, P, HD, N, dh = q.shape
    if dh != DH:
        raise ValueError("head dim must be 128")
    if not (q.stride() == k.stride() == v.stride() and q.stride(-1) == 1):
        raise ValueError("q / k / v must share strides with a unit inner stride")
    if not (dq.stride() == dk.stride() == dv.stride() and dq.stride(-1) == 1):
        raise ValueError("dq / dk / dv must share strides with a unit inner stride")
    if not (
        o.stride() == do.stride()
        and o.stride(-1) == 1
        and o.stride(-2) == DH
        and lse.stride(-1) == 1
    ):
        raise ValueError("o / do / lse layout")
    T = (N + 127) // 128
    TC = (N + CT - 1) // CT
    if T > 256:
        raise ValueError("N above 32768 rows is not supported")
    CAPT = pt_cols.shape[-1]
    CAPE = pt_pair.shape[-1]
    NLP = NL * P
    dev = q.device
    ws = _workspace(dev, NLP, HD, T, TC, CAPT, CAPE)
    hg = ws["hg"]
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    rowptr = pt_rowptr.contiguous()
    cols = pt_cols.contiguous()
    lbt = pt_lb.contiguous()
    off = pt_off.contiguous()
    pair = pt_pair.contiguous()
    tt = pt_t.contiguous()
    tb = pt_b.contiguous()
    counts = pt_counts.contiguous()
    f32, i32, i64, bf = Float32, Int32, Int64, BFloat16
    so = o.stride()
    sq = q.stride()
    sd = dq.stride()
    sl = lse.stride()
    _get("prep")(
        _ptr(f32, q),
        _ptr(f32, k),
        _ptr(f32, v),
        _ptr(f32, o),
        _ptr(f32, do),
        _ptr(bf, ws["xs"]),
        _ptr(f32, ws["D"]),
        _ptr(i32, rowptr, 4),
        _ptr(i32, cols, 4),
        _ptr(i32, ws["tileof"], 4),
        _ptr(i64, off, 8),
        _ptr(i32, pair, 4),
        _ptr(i32, counts, 4),
        _ptr(i32, ws["idx"]),
        _ptr(i32, ws["half"], 4),
        Int64(sq[0]),
        Int64(sq[1]),
        Int64(sq[2]),
        Int64(sq[3]),
        Int64(so[0]),
        Int64(so[1]),
        Int64(so[2]),
        Int32(N),
        Int32(T),
        Int32(TC),
        Int32(CAPT),
        Int32(CAPE),
        Int32(P),
        Int32(HD),
        Int32(NLP),
        _ptr(f32, lbt),
        stream,
    )
    nb1 = max(1, min(4096, (NLP * CAPT * 1024 + 255) // 256))
    nb2 = max(1, min(2048, (NLP * CAPE + 255) // 256))
    nsm = _num_sms(dev)
    for h0 in range(0, HD, hg):
        g = min(hg, HD - h0)
        nch = min(_pick_chunks(2 * T * g * NLP, nsm), TC)
        cpc = 1
        nb3 = 0 if nch == 1 else max(1, min(2048, (g * NLP * N * (DH // 4) + 255) // 256))
        dqp = ws["dqp"] if nch > 1 else ws["wp"]
        if nch > 1 and dqp.numel() < nch * g * NLP * T * 128 * DH:
            ws["dqp"] = dqp = torch.empty(
                nch * g * NLP * T * 128 * DH, dtype=torch.float32, device=dev
            )
        _get("row")(
            _ptr(bf, ws["xs"]),
            _ptr(f32, lse, 4),
            _ptr(f32, ws["D"], 4),
            _ptr(i32, rowptr, 4),
            _ptr(i32, cols, 4),
            _ptr(f32, lbt),
            _ptr(i64, off, 8),
            _ptr(f32, tt, 4),
            _ptr(f32, tb, 4),
            _ptr(i32, ws["idx"]),
            _ptr(i32, ws["half"], 4),
            _ptr(i32, pair, 4),
            _ptr(f32, dq),
            _ptr(f32, ws["wp"]),
            _ptr(f32, ws["wx"]),
            _ptr(f32, ws["wlb"]),
            _ptr(f32, ws["wet"], 4),
            _ptr(f32, ws["web"], 4),
            Int64(sd[0]),
            Int64(sd[1]),
            Int64(sd[2]),
            Int64(sd[3]),
            Int64(sl[0]),
            Int64(sl[1]),
            Int64(sl[2]),
            Int32(N),
            Int32(T),
            Int32(CAPT),
            Int32(CAPE),
            Int32(P),
            Int32(HD),
            Int32(h0),
            Int32(NLP),
            Float32(float(scale)),
            Int32(g),
            Int32(nch),
            _ptr(f32, dqp),
            stream,
        )
        col_name = "col4" if N >= 4096 and HD < 12 else "col1"
        _get(col_name)(
            _ptr(bf, ws["xs"]),
            _ptr(i32, ws["tileof"], 4),
            _ptr(f32, ws["wp"]),
            _ptr(f32, ws["wx"]),
            _ptr(f32, dk),
            _ptr(f32, dv),
            Int64(sd[0]),
            Int64(sd[1]),
            Int64(sd[2]),
            Int64(sd[3]),
            Int32(N),
            Int32(T),
            Int32(TC),
            Int32(CAPT),
            Int32(P),
            Int32(HD),
            Int32(h0),
            Int32(NLP),
            Int32(g),
            Int32(cpc),
            _ptr(i32, ws["half"], 4),
            stream,
        )
        _get("reduce")(
            _ptr(f32, ws["wlb"]),
            _ptr(f32, ws["wet"], 4),
            _ptr(f32, ws["web"], 4),
            _ptr(f32, dlb),
            _ptr(f32, dent_t, 4),
            _ptr(f32, dent_b, 4),
            _ptr(i32, counts, 4),
            Int32(NLP),
            Int32(CAPT),
            Int32(CAPE),
            Int32(g),
            Int32(1 if h0 > 0 else 0),
            Int32(nb1),
            Int32(nb2),
            Int32(nb3),
            _ptr(f32, dqp),
            _ptr(f32, dq),
            Int64(sd[0]),
            Int64(sd[1]),
            Int64(sd[2]),
            Int64(sd[3]),
            Int32(N),
            Int32(T),
            Int32(P),
            Int32(h0),
            Int32(nch),
            _ptr(f32, lbt),
            stream,
        )
