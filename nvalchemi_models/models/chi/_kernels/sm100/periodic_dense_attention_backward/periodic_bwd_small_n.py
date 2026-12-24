# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Periodic dense-head attention BACKWARD over contract-v3 tile tables (default class: bf16 operands), CuTe DSL; the N <= 512 path."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
GMEM = cute.AddressSpace.gmem

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
RT, CT, DHD = 128, 32, 128
NTHR = 256
RB = 32
SPLIT_N = 512
ROW_STAGES = 2
ROW_CPS = 4
COL_STAGES = 3
COL_STAGES1 = 2
MAXN = 32768
COLLIST_CAP = 272
ABL = 0
SB_WIN = 2048


def _aptr(base, off, dtype, align):
    q = base + off
    return cute.make_ptr(dtype, q.toint(), GMEM, assumed_align=align)


def _sw64():
    return cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
    )


def _sw32():
    return cute.make_composed_layout(
        cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )


class PeriodicBwd:
    def __init__(self, nct=2, rb=RB, hdc=12, hgn=1, rch=8):
        self.hdc = hdc
        self.hgn = hgn
        self.rch = rch
        self.rb = rb
        self.nthr = NTHR
        self.nct = nct

    @cute.jit
    def __call__(
        self,
        pQ: cute.Pointer,
        pK: cute.Pointer,
        pV: cute.Pointer,
        pO: cute.Pointer,
        pLse: cute.Pointer,
        pDo: cute.Pointer,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
        pLb: cute.Pointer,
        pOff: cute.Pointer,
        pPair: cute.Pointer,
        pT: cute.Pointer,
        pB: cute.Pointer,
        pCnt: cute.Pointer,
        pDq: cute.Pointer,
        pDk: cute.Pointer,
        pDv: cute.Pointer,
        pDlb: cute.Pointer,
        pDet: cute.Pointer,
        pDeb: cute.Pointer,
        pD: cute.Pointer,
        pWP: cute.Pointer,
        pWX: cute.Pointer,
        pDlbP: cute.Pointer,
        pDetP: cute.Pointer,
        pDebP: cute.Pointer,
        pRow: cute.Pointer,
        N: I32,
        HD: I32,
        NLP: I32,
        P: I32,
        CAPT: I32,
        CAPE: I32,
        sQl: I64,
        sQp: I64,
        sQh: I64,
        sQr: I32,
        sOl: I64,
        sOp: I64,
        sOr: I32,
        sLl: I64,
        sLp: I64,
        sLh: I32,
        scale: F32,
        nblk_pair: I32,
        nblk_zero: I32,
        stream: cuda.CUstream,
    ):
        TR = (N + RT - 1) // RT
        TC = (N + CT - 1) // CT
        nd = (N * HD + 31) // 32
        self.k_prep(
            pO, pDo, pD, pCnt, pDlb, pDet, pDeb, pRp, pRow, N, HD, P, CAPT, CAPE, sOl, sOp, sOr, nd
        ).launch(grid=[nd, NLP, 1], block=[NTHR, 1, 1], stream=stream)
        self.k_sa(
            pQ,
            pK,
            pV,
            pDo,
            pD,
            pRp,
            pCols,
            pCnt,
            pDlbP,
            N,
            HD,
            P,
            CAPT,
            sQl,
            sQp,
            sQh,
            sQr,
            sOl,
            sOp,
            sOr,
            scale,
        ).launch(grid=[TR * TC * HD, NLP, 1], block=[NTHR, 1, 1], stream=stream, use_pdl=True)
        self.k_sb(
            pDlbP,
            pLse,
            pRp,
            pLb,
            pOff,
            pPair,
            pT,
            pB,
            pCnt,
            pDlb,
            pDet,
            pDeb,
            pWP,
            pWX,
            N,
            HD,
            P,
            CAPT,
            CAPE,
            sLl,
            sLp,
            sLh,
            scale,
        ).launch(
            grid=[TR * TC * (RT // self.rch), NLP, 1],
            block=[32 * self.rch * self.hgn, 1, 1],
            stream=stream,
            use_pdl=True,
        )
        ncolblk = 2 * ((N + self.nct * CT - 1) // (self.nct * CT))
        nrowblk = (N + self.rb - 1) // self.rb
        nzx = (nblk_zero + HD - 1) // HD
        self.k_rc(
            pQ,
            pDo,
            pK,
            pRp,
            pCols,
            pWP,
            pWX,
            pDq,
            pDk,
            pDv,
            N,
            HD,
            P,
            CAPT,
            sQl,
            sQp,
            sQh,
            sQr,
            sOl,
            sOp,
            sOr,
            ncolblk,
            pCnt,
            pDlb,
            pDet,
            pDeb,
            CAPE,
            nzx,
            nrowblk,
        ).launch(
            grid=[ncolblk + nrowblk + nzx, HD, NLP], block=[NTHR, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def k_prep(
        self,
        pO: cute.Pointer,
        pDo: cute.Pointer,
        pD: cute.Pointer,
        pCnt: cute.Pointer,
        pDlb: cute.Pointer,
        pDet: cute.Pointer,
        pDeb: cute.Pointer,
        pRp: cute.Pointer,
        pRow: cute.Pointer,
        N: I32,
        HD: I32,
        P: I32,
        CAPT: I32,
        CAPE: I32,
        sOl: I64,
        sOp: I64,
        sOr: I32,
        nd: I32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bid, lp, _ = cute.arch.block_idx()
        nbx, _, _ = cute.arch.grid_dim()
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        if bid < nd:
            rid = bid * 32 + tidx // 8
            j = tidx % 8
            acc = F32(0.0)
            n = rid // HD
            h = rid - n * HD
            if rid < N * HD:
                off = I64(ln) * sOl + I64(p) * sOp + I64(n) * I64(sOr) + I64(h) * 128 + I64(j * 16)
                rO = cute.make_rmem_tensor(cute.make_layout(16), F32)
                rDo = cute.make_rmem_tensor(cute.make_layout(16), BF16)
                cute.autovec_copy(
                    cute.make_tensor(_aptr(pO, off, F32, 16), cute.make_layout(16)), rO
                )
                cute.autovec_copy(
                    cute.make_tensor(_aptr(pDo, off, BF16, 16), cute.make_layout(16)), rDo
                )
                for k in cutlass.range_constexpr(16):
                    acc = acc + rO[k] * rDo[k].to(F32)
            for s in cutlass.range_constexpr(3):
                acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1 << s)
            if rid < N * HD:
                if j == 0:
                    gD = cute.make_tensor(
                        pD + (lp64 * I64(HD) + I64(h)) * I64(N), cute.make_layout(N)
                    )
                    gD[n] = acc
        else:
            zb = bid - nd
            nz = nbx - nd
            gC = cute.make_tensor(pCnt + lp64 * 3, cute.make_layout(3))
            nnz = gC[0]
            TRp = (N + RT - 1) // RT
            gRp = cute.make_tensor(pRp + lp64 * I64(TRp + 1), cute.make_layout(TRp + 1))
            gRow = cute.make_tensor(pRow + lp64 * I64(CAPT), cute.make_layout(CAPT))
            for t in cutlass.range(zb * NTHR + tidx, nnz, nz * NTHR):
                lo = I32(0)
                hi = TRp
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    rv = gRp[mid]
                    lo2 = lo
                    hi2 = hi
                    if rv <= t:
                        lo2 = mid
                    else:
                        hi2 = mid
                    lo = lo2
                    hi = hi2
                gRow[t] = lo

    @cute.jit
    def _zero_tails(
        self,
        zb: I32,
        nz: I32,
        tidx: I32,
        lp: I32,
        pCnt: cute.Pointer,
        pDlb: cute.Pointer,
        pDet: cute.Pointer,
        pDeb: cute.Pointer,
        CAPT: I32,
        CAPE: I32,
    ):
        """dlb tiles beyond nnz and dent entries beyond n_ent := 0 (worker zb of nz, NTHR threads each)."""
        lp64 = I64(lp)
        gC = cute.make_tensor(pCnt + lp64 * 3, cute.make_layout(3))
        nnz = gC[0]
        nent = gC[1]
        rZ = cute.make_rmem_tensor(cute.make_layout(4), F32)
        rZ.fill(0.0)
        dlb0 = lp64 * I64(CAPT) * 4096
        for e4 in cutlass.range(nnz * 1024 + zb * NTHR + tidx, CAPT * 1024, nz * NTHR):
            cute.autovec_copy(
                rZ, cute.make_tensor(_aptr(pDlb, dlb0 + I64(e4) * 4, F32, 16), cute.make_layout(4))
            )
        g0 = lp64 * I64(CAPE) + I64(nent)
        g1 = lp64 * I64(CAPE) + I64(CAPE)
        a0 = cutlass.min((g0 + 3) // 4 * 4, g1)
        a1 = cutlass.max(g1 // 4 * 4, a0)
        if zb == 0:
            if tidx < 8:
                gi = g0 + I64(tidx & 3)
                if tidx >= 4:
                    gi = a1 + I64(tidx & 3)
                lim = a0
                if tidx >= 4:
                    lim = g1
                if gi < lim:
                    gTe = cute.make_tensor(pDet + gi, cute.make_layout(1))
                    gBe = cute.make_tensor(pDeb + gi, cute.make_layout(1))
                    gTe[0] = F32(0.0)
                    gBe[0] = F32(0.0)
        nv = I32((a1 - a0) // 4)
        for e4 in cutlass.range(zb * NTHR + tidx, nv, nz * NTHR):
            off = a0 + I64(e4) * 4
            cute.autovec_copy(rZ, cute.make_tensor(_aptr(pDet, off, F32, 16), cute.make_layout(4)))
            cute.autovec_copy(rZ, cute.make_tensor(_aptr(pDeb, off, F32, 16), cute.make_layout(4)))

    @cute.jit
    def _row_of(self, gRp: cute.Tensor, TR: I32, t: I32):
        lo = I32(0)
        hi = TR
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if gRp[mid] <= t:
                lo = mid
            else:
                hi = mid
        return lo

    @cute.jit
    def _lbound(self, gPair: cute.Tensor, lo_: I32, hi_: I32, target: I32, lane: I32):
        """First index in [lo_, hi_) with gPair[idx] >= target (hi_ if none); warp-cooperative 32-ary search."""
        lo = lo_
        hi = hi_
        while hi - lo > 32:
            step = (hi - lo + 31) // 32
            idx = lo + lane * step
            pv = I32(0)
            if idx < hi:
                if gPair[idx] < target:
                    pv = I32(1)
            cnt = cute.arch.popc(cute.arch.vote_ballot_sync(pv != 0))
            nlo = lo + (cnt - 1) * step + 1
            nhi = cutlass.min(lo + cnt * step, hi)
            if cnt == 0:
                nlo = lo
                nhi = lo
            lo = nlo
            hi = nhi
        idx2 = lo + lane
        pv2 = I32(0)
        if idx2 < hi:
            if gPair[idx2] < target:
                pv2 = I32(1)
        cnt2 = cute.arch.popc(cute.arch.vote_ballot_sync(pv2 != 0))
        return lo + cnt2

    @cute.kernel
    def k_sa(
        self,
        pQ: cute.Pointer,
        pK: cute.Pointer,
        pV: cute.Pointer,
        pDo: cute.Pointer,
        pD: cute.Pointer,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
        pCnt: cute.Pointer,
        pW: cute.Pointer,
        N: I32,
        HD: I32,
        P: I32,
        CAPT: I32,
        sQl: I64,
        sQp: I64,
        sQh: I64,
        sQr: I32,
        sOl: I64,
        sOp: I64,
        sOr: I32,
        scale: F32,
    ):
        """One (kept tile, head): S = Q K^T, dP = dO V^T (bf16 mma.sync, fp32 acc); (c2 = cap(x) log2e, g = dP - D) of every pair of the tile -> workspace W[(lp, t, h)][pair] (float2)."""
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bx, lp, _ = cute.arch.block_idx()
        NT = NTHR
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        t = bx // HD
        h = bx - t * HD
        TR = (N + RT - 1) // RT
        TC = (N + CT - 1) // CT
        sQr_a = cute.assume(sQr, divby=8)
        sOr_a = cute.assume(sOr, divby=8)
        sQ_layout = cute.tile_to_shape(_sw64(), (RT, DHD), (0, 1))
        sK_layout = cute.tile_to_shape(_sw64(), (CT, DHD), (0, 1))

        @cute.struct
        class SS:
            sQ: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(sQ_layout)], 1024]
            sDO: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[BF16, cute.cosize(sK_layout)], 1024]
            sDr: cute.struct.Align[cute.struct.MemRange[F32, RT], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SS)
        sQ = st.sQ.get_tensor(sQ_layout)
        sDO = st.sDO.get_tensor(sQ_layout)
        sK = st.sK.get_tensor(sK_layout)
        sV = st.sV.get_tensor(sK_layout)
        sDr = st.sDr.get_tensor(cute.make_layout(RT))

        atom_g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        gcopy = cute.make_tiled_copy_tv(
            atom_g2s, cute.make_layout((NT // 16, 16), stride=(16, 1)), cute.make_layout((1, 8))
        )
        gthr = gcopy.get_slice(tidx)
        tQsQ = gthr.partition_D(sQ)
        tQsDO = gthr.partition_D(sDO)
        tKsK = gthr.partition_D(sK)
        tKsV = gthr.partition_D(sV)
        tQc = gthr.partition_S(cute.make_identity_tensor((RT, DHD)))
        tKc = gthr.partition_S(cute.make_identity_tensor((CT, DHD)))

        gRp = cute.make_tensor(pRp + lp64 * I64(TR + 1), cute.make_layout(TR + 1))
        gCols = cute.make_tensor(pCols + lp64 * I64(CAPT), cute.make_layout(CAPT))
        gC = cute.make_tensor(pCnt + lp64 * 3, cute.make_layout(3))
        nnz = gC[0]
        ii = I32(0)
        jj = I32(0)
        if t < nnz:
            ii = self._row_of(gRp, TR, t)
            jj = gCols[t]
            nrow = N - ii * RT
            ncol = N - jj * CT
            base_q = I64(ln) * sQl + I64(p) * sQp + I64(h) * sQh
            gQt = cute.make_tensor(
                _aptr(pQ, base_q + I64(ii * RT) * I64(sQr), BF16, 16),
                cute.make_layout((RT, DHD), stride=(sQr_a, 1)),
            )
            gKt = cute.make_tensor(
                _aptr(pK, base_q + I64(jj * CT) * I64(sQr), BF16, 16),
                cute.make_layout((CT, DHD), stride=(sQr_a, 1)),
            )
            gVt = cute.make_tensor(
                _aptr(pV, base_q + I64(jj * CT) * I64(sQr), BF16, 16),
                cute.make_layout((CT, DHD), stride=(sQr_a, 1)),
            )
            base_o = I64(ln) * sOl + I64(p) * sOp + I64(h) * 128 + I64(ii * RT) * I64(sOr)
            gDOt = cute.make_tensor(
                _aptr(pDo, base_o, BF16, 16), cute.make_layout((RT, DHD), stride=(sOr_a, 1))
            )
            tQg = gthr.partition_S(gQt)
            tDOg = gthr.partition_S(gDOt)
            tKg = gthr.partition_S(gKt)
            tVg = gthr.partition_S(gVt)
            for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
                if tQc[0, m, 0][0] < nrow:
                    cute.copy(gcopy, tQg[None, m, None], tQsQ[None, m, None])
                    cute.copy(gcopy, tDOg[None, m, None], tQsDO[None, m, None])
                else:
                    tQsQ[None, m, None].fill(0)
                    tQsDO[None, m, None].fill(0)
            for m in cutlass.range_constexpr(cute.size(tKsK.shape[1])):
                if tKc[0, m, 0][0] < ncol:
                    cute.copy(gcopy, tKg[None, m, None], tKsK[None, m, None])
                    cute.copy(gcopy, tVg[None, m, None], tKsV[None, m, None])
                else:
                    tKsK[None, m, None].fill(0)
                    tKsV[None, m, None].fill(0)
        cute.arch.cp_async_commit_group()
        cute.arch.griddepcontrol_wait()
        if t < nnz:
            if tidx < RT:
                rr_ = ii * RT + tidx
                dv = F32(0.0)
                if rr_ < N:
                    gDd = cute.make_tensor(
                        pD + (lp64 * I64(HD) + I64(h)) * I64(N), cute.make_layout(N)
                    )
                    dv = gDd[rr_]
                sDr[tidx] = dv
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if t < nnz:
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)),
                (RT // 16, 1, 1),
                permutation_mnk=(RT, 16, 16),
            )
            thr_mma = tiled_mma.get_slice(tidx)
            tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
            tSrDO = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
            tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
            tSrV = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
            acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT, CT)), F32)
            acc_dP = cute.make_rmem_tensor(thr_mma.partition_shape_C((RT, CT)), F32)
            tScS = thr_mma.partition_C(cute.make_identity_tensor((RT, CT)))
            NE = cute.size(acc_S)
            lds_A = cute.make_tiled_copy_A(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16),
                tiled_mma,
            )
            lds_B = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16),
                tiled_mma,
            )
            lA = lds_A.get_slice(tidx)
            lB = lds_B.get_slice(tidx)
            tSsQ = lA.partition_S(sQ)
            tSsDO = lA.partition_S(sDO)
            tSsK = lB.partition_S(sK)
            tSsV = lB.partition_S(sV)
            tSrQ_v = lA.retile(tSrQ)
            tSrDO_v = lA.retile(tSrDO)
            tSrK_v = lB.retile(tSrK)
            tSrV_v = lB.retile(tSrV)
            acc_S.fill(0.0)
            acc_dP.fill(0.0)
            NKS = cute.size(tSsQ.shape[2])
            cute.copy(lds_A, tSsQ[None, None, 0], tSrQ_v[None, None, 0])
            cute.copy(lds_B, tSsK[None, None, 0], tSrK_v[None, None, 0])
            cute.copy(lds_A, tSsDO[None, None, 0], tSrDO_v[None, None, 0])
            cute.copy(lds_B, tSsV[None, None, 0], tSrV_v[None, None, 0])
            for k in cutlass.range_constexpr(NKS):
                if cutlass.const_expr(k + 1 < NKS):
                    cute.copy(lds_A, tSsQ[None, None, k + 1], tSrQ_v[None, None, k + 1])
                    cute.copy(lds_B, tSsK[None, None, k + 1], tSrK_v[None, None, k + 1])
                    cute.copy(lds_A, tSsDO[None, None, k + 1], tSrDO_v[None, None, k + 1])
                    cute.copy(lds_B, tSsV[None, None, k + 1], tSrV_v[None, None, k + 1])
                cute.gemm(tiled_mma, acc_S, tSrQ[None, None, k], tSrK[None, None, k], acc_S)
                cute.gemm(tiled_mma, acc_dP, tSrDO[None, None, k], tSrV[None, None, k], acc_dP)
            wbase = ((lp64 * I64(TR * TC) + I64(t)) * I64(HD) + I64(h)) * I64(2 * RT * CT)
            rv2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
            amax = F32(0.0)
            for q in cutlass.range_constexpr(NE):
                xq = acc_S[q] * scale
                acc_S[q] = xq
                amax = cute.arch.fmax(amax, cute.arch.fmax(xq, -xq))
            if cute.arch.vote_any_sync(amax > 8.0):
                for q in cutlass.range_constexpr(NE):
                    xq = acc_S[q]
                    aq = cute.arch.fmax(xq, -xq)
                    eq = cute.exp2(-(cute.arch.fmax(aq, 8.0) - 8.0) * LOG2E, fastmath=True)
                    th = (1.0 - eq) * cute.arch.rcp_approx(1.0 + eq)
                    capv = 8.0 + 2.0 * th
                    acc_S[q] = cutlass.select_(aq > 8.0, cutlass.select_(xq < 0.0, -capv, capv), xq)
            for q in cutlass.range_constexpr(NE):
                r = tScS[q][0]
                c = tScS[q][1]
                rv2[0] = acc_S[q] * LOG2E
                rv2[1] = acc_dP[q] - sDr[r]
                cute.autovec_copy(
                    rv2,
                    cute.make_tensor(
                        _aptr(pW, wbase + I64((r * CT + c) * 2), F32, 8), cute.make_layout(2)
                    ),
                )

    @cute.kernel
    def k_sb(
        self,
        pW: cute.Pointer,
        pLse: cute.Pointer,
        pRp: cute.Pointer,
        pLb: cute.Pointer,
        pOff: cute.Pointer,
        pPair: cute.Pointer,
        pT: cute.Pointer,
        pB: cute.Pointer,
        pCnt: cute.Pointer,
        pDlb: cute.Pointer,
        pDet: cute.Pointer,
        pDeb: cute.Pointer,
        pWP: cute.Pointer,
        pWX: cute.Pointer,
        N: I32,
        HD: I32,
        P: I32,
        CAPT: I32,
        CAPE: I32,
        sLl: I64,
        sLp: I64,
        sLh: I32,
        scale: F32,
    ):
        """One (kept tile, chunk of rch rows): thread (head group g, pair) finishes its pair for the group's heads: core + band images (entries staged in smem windows), P / dx -> workspace (bf16), dent_b / dent_t of every entry and dlb of every pair summed over the head groups in a fixed order (smem), nothing accumulated across CTAs."""
        cute.arch.griddepcontrol_launch_dependents()
        R = self.rch
        HGN = self.hgn
        NPC = R * 32
        NTB = NPC * HGN
        HPG = (self.hdc + HGN - 1) // HGN
        SCW = SB_WIN
        tidx, _, _ = cute.arch.thread_idx()
        bx, lp, _ = cute.arch.block_idx()
        NCH = RT // R
        t = bx // NCH
        ch = bx - t * NCH
        r0 = ch * R
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        TR = (N + RT - 1) // RT
        TC = (N + CT - 1) // CT
        warp_i = tidx // 32
        lane = tidx - warp_i * 32
        g = tidx // NPC
        pl = tidx - g * NPC
        rr = r0 + pl // 32
        pid = rr * CT + (pl & 31)

        @cute.struct
        class SS:
            sPr: cute.struct.Align[cute.struct.MemRange[I32, SCW], 16]
            sTB: cute.struct.Align[cute.struct.MemRange[F32, 2 * SCW], 16]
            sPart: cute.struct.Align[cute.struct.MemRange[F32, 2 * SCW * HGN], 16]
            sSt: cute.struct.Align[cute.struct.MemRange[I32, NPC], 16]
            sEn: cute.struct.Align[cute.struct.MemRange[I32, NPC], 16]
            sDl: cute.struct.Align[cute.struct.MemRange[F32, NTB], 16]
            sE: cute.struct.Align[cute.struct.MemRange[I32, 4], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SS)
        sPr = st.sPr.get_tensor(cute.make_layout(SCW))
        sTB = st.sTB.get_tensor(cute.make_layout((2, SCW), stride=(1, 2)))
        sPart = st.sPart.get_tensor(cute.make_layout((2, SCW * HGN), stride=(1, 2)))
        sSt = st.sSt.get_tensor(cute.make_layout(NPC))
        sEn = st.sEn.get_tensor(cute.make_layout(NPC))
        sDl = st.sDl.get_tensor(cute.make_layout(NTB))
        sE = st.sE.get_tensor(cute.make_layout(4))

        gRp = cute.make_tensor(pRp + lp64 * I64(TR + 1), cute.make_layout(TR + 1))
        gOff = cute.make_tensor(pOff + lp64 * I64(CAPT + 1), cute.make_layout(CAPT + 1))
        gC = cute.make_tensor(pCnt + lp64 * 3, cute.make_layout(3))
        nnz = gC[0]
        e0 = I32(0)
        e1 = I32(0)
        ii = I32(0)
        if t < nnz:
            e0 = I32(gOff[t])
            e1 = I32(gOff[t + 1])
            ii = self._row_of(gRp, TR, t)
        eoff = I64(e0) + lp64 * I64(CAPE)
        gPair = cute.make_tensor(pPair + eoff, cute.make_layout(e1 - e0 + 1))
        gT = cute.make_tensor(pT + eoff, cute.make_layout(e1 - e0 + 1))
        gB = cute.make_tensor(pB + eoff, cute.make_layout(e1 - e0 + 1))
        gDet = cute.make_tensor(pDet + eoff, cute.make_layout(e1 - e0 + 1))
        gDeb = cute.make_tensor(pDeb + eoff, cute.make_layout(e1 - e0 + 1))
        if warp_i == 0:
            ea_ = self._lbound(gPair, I32(0), e1 - e0, r0 * CT, lane)
            if lane == 0:
                sE[0] = ea_
        if warp_i == 1:
            eb_ = self._lbound(gPair, I32(0), e1 - e0, (r0 + R) * CT, lane)
            if lane == 0:
                sE[1] = eb_
        cute.arch.barrier()
        ea = sE[0]
        eb = sE[1]
        cute.arch.griddepcontrol_wait()
        rC2 = cute.make_rmem_tensor(cute.make_layout(HPG), F32)
        rGg = cute.make_rmem_tensor(cute.make_layout(HPG), F32)
        rL = cute.make_rmem_tensor(cute.make_layout(HPG), F32)
        rPs = cute.make_rmem_tensor(cute.make_layout(HPG), F32)
        rPt = cute.make_rmem_tensor(cute.make_layout(HPG), F32)
        rv2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
        rC2.fill(0.0)
        rGg.fill(0.0)
        rL.fill(0.0)
        rPs.fill(0.0)
        rPt.fill(0.0)
        dl = F32(0.0)
        grow = ii * RT + rr
        if t < nnz:
            wt = (lp64 * I64(TR * TC) + I64(t)) * I64(self.hdc)
            for u in cutlass.range_constexpr(HPG):
                h = g * HPG + u
                cute.autovec_copy(
                    cute.make_tensor(
                        _aptr(pW, ((wt + I64(h)) * I64(RT * CT) + I64(pid)) * 2, F32, 8),
                        cute.make_layout(2),
                    ),
                    rv2,
                )
                rC2[u] = rv2[0]
                rGg[u] = rv2[1]
                if grow < N:
                    gLs = cute.make_tensor(
                        pLse + (I64(ln) * sLl + I64(p) * sLp + I64(h) * I64(sLh)),
                        cute.make_layout(N),
                    )
                    rL[u] = gLs[grow] * LOG2E
            gLbt = cute.make_tensor(
                pLb + (lp64 * I64(CAPT) + I64(t)) * I64(RT * CT), cute.make_layout(RT * CT)
            )
            lbv = gLbt[pid]
            for u in cutlass.range_constexpr(HPG):
                pc = cute.exp2(rC2[u] + lbv - rL[u], fastmath=True)
                rPs[u] = pc
                rPt[u] = pc
                dl = dl + rGg[u] * pc
        nch = eb - ea
        nwin = (nch + SCW - 1) // SCW
        for w in cutlass.range(nwin):
            ws = ea + w * SCW
            nw = cutlass.min(eb - ws, I32(SCW))
            cute.arch.barrier()
            if tidx < NPC:
                sSt[tidx] = I32(0)
                sEn[tidx] = I32(0)
            for k in cutlass.range(tidx, nw, NTB, unroll=4):
                sPr[k] = gPair[ws + k] - r0 * CT
                sTB[0, k] = gT[ws + k]
                sTB[1, k] = gB[ws + k]
            cute.arch.barrier()
            for k in cutlass.range(tidx, nw, NTB):
                prk = sPr[k]
                kp = cutlass.select_(k > 0, k - 1, k)
                kn = cutlass.select_(k + 1 < nw, k + 1, k)
                prv = sPr[kp]
                nxt = sPr[kn]
                if (k == 0) | (prv != prk):
                    sSt[prk] = k
                if (k + 1 == nw) | (nxt != prk):
                    sEn[prk] = k + 1
            cute.arch.barrier()
            ks = sSt[pl]
            ke = sEn[pl]
            for k in cutlass.range(ks, ke):
                cute.autovec_copy(sTB[None, k], rv2)
                te = rv2[0]
                be = rv2[1]
                ab = F32(0.0)
                at = F32(0.0)
                for u in cutlass.range_constexpr(HPG):
                    c2 = rC2[u]
                    pe = cute.exp2(te * c2 + (be - rL[u]), fastmath=True)
                    rPs[u] = rPs[u] + pe
                    rPt[u] = rPt[u] + te * pe
                    v = rGg[u] * pe
                    ab = ab + v
                    at = at + v * c2
                rv2[0] = ab
                rv2[1] = at
                cute.autovec_copy(rv2, sPart[None, g * SCW + k])
            cute.arch.barrier()
            for k in cutlass.range(tidx, nw, NTB):
                sb_ = F32(0.0)
                stt = F32(0.0)
                for gq in cutlass.range_constexpr(HGN):
                    cute.autovec_copy(sPart[None, gq * SCW + k], rv2)
                    sb_ = sb_ + rv2[0]
                    stt = stt + rv2[1]
                gDeb[ws + k] = sb_ * LN2
                gDet[ws + k] = stt * LN2
        if t < nnz:
            WM = 1
            rb2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
            rh2 = cute.make_rmem_tensor(cute.make_layout(2), BF16)
            for u in cutlass.range_constexpr(HPG):
                h = g * HPG + u
                c2 = rC2[u]
                ac = cute.arch.fmax(c2, -c2) * LN2
                th = (cute.arch.fmax(ac, 8.0) - 8.0) * 0.5
                capp = 1.0 - th * th
                rb2[0] = rPs[u]
                rb2[1] = rGg[u] * rPt[u] * capp * scale
                bv2 = rb2.load()
                hv2 = bv2.to(BF16)
                rh2.store(hv2)
                woff = ((lp64 * I64(CAPT) + I64(t)) * I64(self.hdc) + I64(h)) * I64(
                    WM * RT * CT
                ) + I64(pid)
                cute.make_tensor(pWP + woff, cute.make_layout(1))[0] = rh2[0]
                cute.make_tensor(pWX + woff, cute.make_layout(1))[0] = rh2[1]
        sDl[tidx] = dl
        cute.arch.barrier()
        if t < nnz:
            if tidx < NPC:
                s_ = F32(0.0)
                for gq in cutlass.range_constexpr(HGN):
                    s_ = s_ + sDl[gq * NPC + tidx]
                gDl = cute.make_tensor(
                    pDlb + (lp64 * I64(CAPT) + I64(t)) * I64(RT * CT), cute.make_layout(RT * CT)
                )
                gDl[pid] = s_ * LN2

    @cute.jit
    def _row_body(
        self,
        sX: cute.Tensor,
        sK: cute.Tensor,
        tidx: I32,
        rb: I32,
        h: I32,
        lp: I32,
        pK: cute.Pointer,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
        pWX: cute.Pointer,
        pDq: cute.Pointer,
        N: I32,
        HD: I32,
        P: I32,
        CAPT: I32,
        sQl: I64,
        sQp: I64,
        sQh: I64,
        sQr: I32,
    ):
        i = rb // (RT // self.rb)
        half = rb - i * (RT // self.rb)
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        TR = (N + RT - 1) // RT
        T1 = TR + 1
        sQr_a = cute.assume(sQr, divby=8)
        NS = ROW_STAGES

        sKt = cute.composition(
            sK,
            cute.make_layout((DHD, ROW_CPS * CT, NS), stride=(ROW_CPS * CT, 1, ROW_CPS * CT * DHD)),
        )

        atom_g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        gcopy64 = cute.make_tiled_copy_tv(
            atom_g2s, cute.make_layout((NTHR // 8, 8), stride=(8, 1)), cute.make_layout((1, 8))
        )
        atom_g2s8 = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
            BF16,
            num_bits_per_copy=16 * CT * self.rb // NTHR,
        )
        gcopy32 = cute.make_tiled_copy_tv(
            atom_g2s8,
            cute.make_layout((self.rb, NTHR // self.rb), stride=(NTHR // self.rb, 1)),
            cute.make_layout((1, CT * self.rb // NTHR)),
        )
        g64 = gcopy64.get_slice(tidx)
        g32 = gcopy32.get_slice(tidx)
        tKc = g64.partition_S(cute.make_identity_tensor((CT, DHD)))

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)),
            (self.rb // 16, NTHR // 32 // (self.rb // 16), 1),
            permutation_mnk=(self.rb, 16 * (NTHR // 32 // (self.rb // 16)), 16),
        )
        thr_mma = tiled_mma.get_slice(tidx)
        tArX = thr_mma.make_fragment_A(thr_mma.partition_A(sX[None, None, 0]))
        tBrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKt[None, None, 0]))
        acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.rb, DHD)), F32)
        acc.fill(0.0)
        lds_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16),
            tiled_mma,
        )
        lds_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16),
            tiled_mma,
        )
        lA = lds_A.get_slice(tidx)
        lB = lds_B.get_slice(tidx)
        tAsX = lA.partition_S(sX)
        tBsK = lB.partition_S(sKt)
        tArX_v = lA.retile(tArX)
        tBrK_v = lB.retile(tBrK)

        gRp = cute.make_tensor(pRp + lp64 * I64(T1), cute.make_layout(T1))
        gCols = cute.make_tensor(pCols + lp64 * I64(CAPT), cute.make_layout(CAPT))
        t0 = gRp[i]
        t1 = gRp[i + 1]
        nt = t1 - t0
        base_q = I64(ln) * sQl + I64(p) * sQp + I64(h) * sQh

        nt2 = (nt + ROW_CPS - 1) // ROW_CPS
        for n in cutlass.range(nt2 + NS - 1):
            if n < nt2:
                sn = n % NS
                for c in cutlass.range_constexpr(ROW_CPS):
                    tKs = g64.partition_D(cute.local_tile(sK[None, None, sn], (CT, DHD), (c, 0)))
                    tXs = g32.partition_D(
                        cute.local_tile(sX[None, None, sn], (self.rb, CT), (0, c))
                    )
                    tq = ROW_CPS * n + c
                    if tq < nt:
                        tt = t0 + tq
                        jj = gCols[tt]
                        ncol = N - jj * CT
                        gKt = cute.make_tensor(
                            _aptr(pK, base_q + I64(jj * CT) * I64(sQr), BF16, 16),
                            cute.make_layout((CT, DHD), stride=(sQr_a, 1)),
                        )
                        WM = 1
                        xb = ((lp64 * I64(CAPT) + I64(tt)) * I64(HD) + I64(h)) * (
                            WM * RT * CT
                        ) + I64(half * self.rb * CT)
                        gXt = cute.make_tensor(
                            _aptr(pWX, xb, BF16, 16),
                            cute.make_layout((self.rb, CT), stride=(CT, 1)),
                        )
                        tKg = g64.partition_S(gKt)
                        for m in cutlass.range_constexpr(cute.size(tKs.shape[1])):
                            if tKc[0, m, 0][0] < ncol:
                                cute.copy(gcopy64, tKg[None, m, None], tKs[None, m, None])
                            else:
                                tKs[None, m, None].fill(0)
                        cute.copy(gcopy32, g32.partition_S(gXt), tXs)
                    else:
                        tKs.fill(0)
                        tXs.fill(0)
            cute.arch.cp_async_commit_group()
            if n >= NS - 1:
                stage = (n - (NS - 1)) % NS
                cute.arch.cp_async_wait_group(NS - 1)
                cute.arch.barrier()
                NKR = cute.size(tAsX.shape[2])
                for k in cutlass.range_constexpr(NKR):
                    cute.copy(lds_A, tAsX[None, None, k, stage], tArX_v[None, None, k])
                    cute.copy(lds_B, tBsK[None, None, k, stage], tBrK_v[None, None, k])
                for k in cutlass.range_constexpr(NKR):
                    cute.gemm(tiled_mma, acc, tArX[None, None, k], tBrK[None, None, k], acc)
                cute.arch.barrier()

        gDq = cute.make_tensor(
            _aptr(pDq, base_q + I64(rb * self.rb) * I64(sQr), BF16, 16),
            cute.make_layout((self.rb, DHD), stride=(sQr_a, 1)),
        )
        tCg = thr_mma.partition_C(gDq)
        tCc = thr_mma.partition_C(cute.make_identity_tensor((self.rb, DHD)))
        rO = cute.make_rmem_tensor(acc.layout, BF16)
        rO.store(acc.load().to(BF16))
        nrow = N - rb * self.rb
        if nrow >= self.rb:
            cute.autovec_copy(rO, tCg)
        else:
            for q in cutlass.range_constexpr(cute.size(rO)):
                if tCc[q][0] < nrow:
                    tCg[q] = rO[q]

    def _col_layouts(self):
        NS = COL_STAGES if self.nct == 2 else COL_STAGES1
        NS = 2
        sX_layout = cute.tile_to_shape(_sw32(), (RT, CT, self.nct, NS), (0, 1, 2, 3))
        sQ_layout = cute.tile_to_shape(_sw64(), (RT, DHD, NS), (0, 1, 2))
        return NS, sX_layout, sQ_layout

    @cute.kernel
    def k_rc(
        self,
        pQ: cute.Pointer,
        pDo: cute.Pointer,
        pK: cute.Pointer,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
        pWP: cute.Pointer,
        pWX: cute.Pointer,
        pDq: cute.Pointer,
        pDk: cute.Pointer,
        pDv: cute.Pointer,
        N: I32,
        HD: I32,
        P: I32,
        CAPT: I32,
        sQl: I64,
        sQp: I64,
        sQh: I64,
        sQr: I32,
        sOl: I64,
        sOp: I64,
        sOr: I32,
        ncolblk: I32,
        pCnt: cute.Pointer,
        pDlb: cute.Pointer,
        pDet: cute.Pointer,
        pDeb: cute.Pointer,
        CAPE: I32,
        nzx: I32,
        nrowblk: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, h, lp = cute.arch.block_idx()
        NS, sX_layout, sQ_layout = self._col_layouts()
        rX_layout = cute.tile_to_shape(_sw32(), (self.rb, ROW_CPS * CT, ROW_STAGES), (0, 1, 2))
        rK_layout = cute.tile_to_shape(_sw64(), (ROW_CPS * CT, DHD, ROW_STAGES), (0, 1, 2))
        x_elems = max(cute.cosize(sX_layout), cute.cosize(rX_layout))
        q_elems = max(cute.cosize(sQ_layout), cute.cosize(rK_layout))

        @cute.struct
        class SS:
            sX: cute.struct.Align[cute.struct.MemRange[BF16, x_elems], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[BF16, q_elems], 1024]
            sLA: cute.struct.Align[cute.struct.MemRange[I32, COLLIST_CAP], 16]
            sLB: cute.struct.Align[cute.struct.MemRange[I32, COLLIST_CAP], 16]
            sLI: cute.struct.Align[cute.struct.MemRange[I32, COLLIST_CAP], 16]
            sWC: cute.struct.Align[cute.struct.MemRange[I32, 8], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SS)
        if bx >= ncolblk + nrowblk:
            self._zero_tails(
                (bx - ncolblk - nrowblk) * HD + h,
                nzx * HD,
                tidx,
                lp,
                pCnt,
                pDlb,
                pDet,
                pDeb,
                CAPT,
                CAPE,
            )
        else:
            cute.arch.griddepcontrol_wait()
            if bx >= nrowblk:
                self._col_body(
                    st.sX.get_tensor(sX_layout),
                    st.sQ.get_tensor(sQ_layout),
                    st.sLA.get_tensor(cute.make_layout(COLLIST_CAP)),
                    st.sLB.get_tensor(cute.make_layout(COLLIST_CAP)),
                    st.sLI.get_tensor(cute.make_layout(COLLIST_CAP)),
                    st.sWC.get_tensor(cute.make_layout(8)),
                    tidx,
                    bx - nrowblk,
                    h,
                    lp,
                    pQ,
                    pDo,
                    pRp,
                    pCols,
                    pWP,
                    pWX,
                    pDk,
                    pDv,
                    N,
                    HD,
                    P,
                    CAPT,
                    sQl,
                    sQp,
                    sQh,
                    sQr,
                    sOl,
                    sOp,
                    sOr,
                )
            else:
                self._row_body(
                    st.sX.get_tensor(rX_layout),
                    st.sQ.get_tensor(rK_layout),
                    tidx,
                    bx,
                    h,
                    lp,
                    pK,
                    pRp,
                    pCols,
                    pWX,
                    pDq,
                    N,
                    HD,
                    P,
                    CAPT,
                    sQl,
                    sQp,
                    sQh,
                    sQr,
                )

    @cute.jit
    def _col_body(
        self,
        sX: cute.Tensor,
        sQ: cute.Tensor,
        sLA: cute.Tensor,
        sLB: cute.Tensor,
        sLI: cute.Tensor,
        sWC: cute.Tensor,
        tidx: I32,
        bx: I32,
        h: I32,
        lp: I32,
        pQ: cute.Pointer,
        pDo: cute.Pointer,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
        pWP: cute.Pointer,
        pWX: cute.Pointer,
        pDk: cute.Pointer,
        pDv: cute.Pointer,
        N: I32,
        HD: I32,
        P: I32,
        CAPT: I32,
        sQl: I64,
        sQp: I64,
        sQh: I64,
        sQr: I32,
        sOl: I64,
        sOp: I64,
        sOr: I32,
    ):
        jp = bx // 2
        which = bx - jp * 2
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        TR = (N + RT - 1) // RT
        T1 = TR + 1
        sQr_a = cute.assume(sQr, divby=8)
        cute.assume(sOr, divby=8)
        warp_i = tidx // 32
        lane = tidx - warp_i * 32
        NCT = self.nct
        ja = jp * NCT
        CW = NCT * CT
        NS = COL_STAGES if NCT == 2 else COL_STAGES1
        NS = 2
        sXt = cute.composition(
            sX, cute.make_layout(((CT, NCT), RT, NS), stride=((RT, RT * CT), 1, NCT * RT * CT))
        )
        sQt = cute.composition(sQ, cute.make_layout((DHD, RT, NS), stride=(RT, 1, RT * DHD)))

        gRp = cute.make_tensor(pRp + lp64 * I64(T1), cute.make_layout(T1))
        gCols = cute.make_tensor(pCols + lp64 * I64(CAPT), cute.make_layout(CAPT))
        ta = I32(-1)
        tb = I32(-1)
        if tidx < TR:
            lo = gRp[tidx]
            end = gRp[tidx + 1]
            hi = end
            while lo < hi:
                mid = (lo + hi) // 2
                cv = gCols[mid]
                if cv < ja:
                    lo = mid + 1
                else:
                    hi = mid
            lo2 = lo
            if lo < end:
                if gCols[lo] == ja:
                    ta = lo
                    lo2 = lo + 1
            if cutlass.const_expr(NCT == 2):
                if lo2 < end:
                    if gCols[lo2] == ja + 1:
                        tb = lo2
        valid = (ta >= 0) | (tb >= 0)
        bal = cute.arch.vote_ballot_sync(valid)
        lt_mask = (I32(1) << lane) - 1
        mypos = cute.arch.popc(bal & lt_mask)
        if lane == 0:
            sWC[warp_i] = cute.arch.popc(bal)
        cute.arch.barrier()
        base = I32(0)
        cnt = I32(0)
        for w in cutlass.range_constexpr(NTHR // 32):
            cw = sWC[w]
            if w < warp_i:
                base = base + cw
            cnt = cnt + cw
        if valid:
            sLA[base + mypos] = ta
            sLB[base + mypos] = tb
            sLI[base + mypos] = tidx
        cute.arch.barrier()

        atom_g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
        )
        gcopy64 = cute.make_tiled_copy_tv(
            atom_g2s, cute.make_layout((NTHR // 8, 8), stride=(8, 1)), cute.make_layout((1, 8))
        )
        gcopy32 = cute.make_tiled_copy_tv(
            atom_g2s, cute.make_layout((NTHR // 4, 4), stride=(4, 1)), cute.make_layout((1, 8))
        )
        g64 = gcopy64.get_slice(tidx)
        g32 = gcopy32.get_slice(tidx)
        tQsQ = g64.partition_D(sQ)
        tQc = g64.partition_S(cute.make_identity_tensor((RT, DHD)))

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)),
            (CW // 16, 8 // (CW // 16), 1),
            permutation_mnk=(CW, 16 * (8 // (CW // 16)), 16),
        )
        thr_mma = tiled_mma.get_slice(tidx)
        tArA = thr_mma.make_fragment_A(thr_mma.partition_A(sXt[None, None, 0]))
        tBrB = thr_mma.make_fragment_B(thr_mma.partition_B(sQt[None, None, 0]))
        acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((CW, DHD)), F32)
        acc.fill(0.0)
        lds_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16),
            tiled_mma,
        )
        lds_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16),
            tiled_mma,
        )
        lA = lds_A.get_slice(tidx)
        lB = lds_B.get_slice(tidx)
        tAsX = lA.partition_S(sXt)
        tBsQ = lB.partition_S(sQt)
        tArA_v = lA.retile(tArA)
        tBrB_v = lB.retile(tBrB)

        pB_ = pQ
        bstride = sQr
        bbase = I64(ln) * sQl + I64(p) * sQp + I64(h) * sQh
        pA_ = pWX
        if which == 1:
            pB_ = pDo
            bstride = sOr
            bbase = I64(ln) * sOl + I64(p) * sOp + I64(h) * 128
            pA_ = pWP
        bstride_a = cute.assume(bstride, divby=8)

        for n in cutlass.range(cnt + NS - 1):
            if n < cnt:
                sn = n % NS
                ta_n = sLA[n]
                tb_n = sLB[n]
                ii = sLI[n]
                nrow = N - ii * RT
                gBt = cute.make_tensor(
                    _aptr(pB_, bbase + I64(ii * RT) * I64(bstride), BF16, 16),
                    cute.make_layout((RT, DHD), stride=(bstride_a, 1)),
                )
                tBg = g64.partition_S(gBt)
                for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
                    if tQc[0, m, 0][0] < nrow:
                        cute.copy(gcopy64, tBg[None, m, None], tQsQ[None, m, None, sn])
                    else:
                        tQsQ[None, m, None, sn].fill(0)
                for hf in cutlass.range_constexpr(NCT):
                    tt = ta_n
                    if cutlass.const_expr(hf == 1):
                        tt = tb_n
                    tXs = g32.partition_D(sX[None, None, hf, sn])
                    if tt >= 0:
                        WM = 1
                        wb = ((lp64 * I64(CAPT) + I64(tt)) * I64(HD) + I64(h)) * (WM * RT * CT)
                        gAt = cute.make_tensor(
                            _aptr(pA_, wb, BF16, 16), cute.make_layout((RT, CT), stride=(CT, 1))
                        )
                        cute.copy(gcopy32, g32.partition_S(gAt), tXs)
                    else:
                        tXs.fill(0)
            cute.arch.cp_async_commit_group()
            if n >= NS - 1:
                stage = (n - (NS - 1)) % NS
                cute.arch.cp_async_wait_group(NS - 1)
                cute.arch.barrier()
                NKC = cute.size(tAsX.shape[2])
                cute.copy(lds_A, tAsX[None, None, 0, stage], tArA_v[None, None, 0])
                cute.copy(lds_B, tBsQ[None, None, 0, stage], tBrB_v[None, None, 0])
                for k in cutlass.range_constexpr(NKC):
                    if cutlass.const_expr(k + 1 < NKC):
                        cute.copy(lds_A, tAsX[None, None, k + 1, stage], tArA_v[None, None, k + 1])
                        cute.copy(lds_B, tBsQ[None, None, k + 1, stage], tBrB_v[None, None, k + 1])
                    cute.gemm(tiled_mma, acc, tArA[None, None, k], tBrB[None, None, k], acc)
                cute.arch.barrier()

        rO = cute.make_rmem_tensor(acc.layout, BF16)
        rO.store(acc.load().to(BF16))
        tCc = thr_mma.partition_C(cute.make_identity_tensor((CW, DHD)))
        ncol = N - jp * CW
        ob = I64(ln) * sQl + I64(p) * sQp + I64(h) * sQh + I64(jp * CW) * I64(sQr)
        pO_ = pDk
        if which == 1:
            pO_ = pDv
        gO_ = cute.make_tensor(
            _aptr(pO_, ob, BF16, 16), cute.make_layout((CW, DHD), stride=(sQr_a, 1))
        )
        tCg = thr_mma.partition_C(gO_)
        if ncol >= CW:
            cute.autovec_copy(rO, tCg)
        else:
            for q in cutlass.range_constexpr(cute.size(rO)):
                if tCc[q][0] < ncol:
                    tCg[q] = rO[q]


_COMPILED = {}
_NUM_SMS = None


def _num_sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _NUM_SMS


def _ptr(t, dtype, align=16):
    return make_ptr(dtype, t.data_ptr(), GMEM, assumed_align=align)


def setup(context=None):  # noqa: ARG001
    return {"state": None, "input_buffers": {}}


_ARENA = {}
_retired = []


def _grow(name, numel, dtype, dev, zero_tail=0):
    """At least ``numel`` elements of the (name, device) buffer; ``zero_tail`` elements at its END are zeroed once at allocation (callers slice so the zero tile stays the buffer's last tile, which no call writes)."""
    key = (name, dev)
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel:
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev)
        if zero_tail:
            buf[-zero_tail:].zero_()
        _ARENA[key] = buf
    return buf


def _head(name, numel, dtype, dev):
    return _grow(name, numel, dtype, dev)[:numel]


def _workspace(dev, nlp, capt, hd, n):
    m = nlp * capt * hd * RT * CT
    return (
        _head("wp", m, torch.bfloat16, dev),
        _head("wx", m, torch.bfloat16, dev),
        _head("d", nlp * hd * n, torch.float32, dev),
        _head("rowmap", nlp * capt, torch.int32, dev),
    )


def _cwork(dev, nlp, trtc, hd):
    return _head("cw", nlp * trtc * hd * RT * CT * 2, torch.float32, dev)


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
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):  # noqa: ARG001
    nl, p_, hd, n, dh = q.shape
    if not (dh == DHD and n <= MAXN and n % 16 == 0):
        raise AssertionError
    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    if not (k.stride() == q.stride() and v.stride() == q.stride()):
        raise AssertionError
    if not (dq.stride() == q.stride() and dk.stride() == q.stride() and dv.stride() == q.stride()):
        raise AssertionError
    if not (
        do.stride() == o.stride() and q.stride(4) == 1 and o.stride(4) == 1 and o.stride(3) == DHD
    ):
        raise AssertionError
    if not (q.stride(3) == DHD):
        raise AssertionError(
            "periodic_bwd_small_n: q row stride must be 128 (sp_io.prepare's layout)"
        )
    if not (lse.stride(3) == 1):
        raise AssertionError
    for t_ in (
        pt_rowptr,
        pt_cols,
        pt_lb,
        pt_off,
        pt_pair,
        pt_t,
        pt_b,
        pt_counts,
        dlb,
        dent_t,
        dent_b,
    ):
        if not (t_.is_contiguous()):
            raise AssertionError
    nlp = nl * p_
    dev = q.device
    wp, wx, dbuf, rowmap = _workspace(dev, nlp, capt, hd, n)
    if not (n <= SPLIT_N):
        raise AssertionError
    trtc = ((n + RT - 1) // RT) * ((n + CT - 1) // CT)
    dlbp = _cwork(dev, nlp, trtc, hd)
    detp, debp = dlbp, dlbp
    nsm = _num_sms()
    ntiles_max = ((n + RT - 1) // RT) * ((n + CT - 1) // CT)
    nblk_pair = max(1, min(ntiles_max * hd, nsm))
    nblk_zero = 16
    nct = 2
    rb = 64 if hd >= 8 else 32
    if n == 128 and hd == 12 and nlp == 1:
        hgn, rch = 4, 2
    elif n == 128 and hd % 2 == 0:
        hgn, rch = 2, 4
    else:
        hgn, rch = 1, 8
    key = ("bwd", nct, rb, hd, hgn, rch)
    fn = _COMPILED.get(key)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = [
        _ptr(q, cutlass.BFloat16),
        _ptr(k, cutlass.BFloat16),
        _ptr(v, cutlass.BFloat16),
        _ptr(o, cutlass.Float32),
        _ptr(lse, cutlass.Float32, 4),
        _ptr(do, cutlass.BFloat16),
        _ptr(pt_rowptr, cutlass.Int32, 4),
        _ptr(pt_cols, cutlass.Int32, 4),
        _ptr(pt_lb, cutlass.Float32),
        _ptr(pt_off, cutlass.Int64, 8),
        _ptr(pt_pair, cutlass.Int32, 4),
        _ptr(pt_t, cutlass.Float32, 4),
        _ptr(pt_b, cutlass.Float32, 4),
        _ptr(pt_counts, cutlass.Int32, 4),
        _ptr(dq, cutlass.BFloat16),
        _ptr(dk, cutlass.BFloat16),
        _ptr(dv, cutlass.BFloat16),
        _ptr(dlb, cutlass.Float32),
        _ptr(dent_t, cutlass.Float32, 4),
        _ptr(dent_b, cutlass.Float32, 4),
        _ptr(dbuf, cutlass.Float32),
        _ptr(wp, cutlass.BFloat16),
        _ptr(wx, cutlass.BFloat16),
        _ptr(dlbp, cutlass.Float32),
        _ptr(detp, cutlass.Float32, 4),
        _ptr(debp, cutlass.Float32, 4),
        _ptr(rowmap, cutlass.Int32, 4),
        n,
        hd,
        nlp,
        p_,
        capt,
        cape,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        float(scale),
        nblk_pair,
        nblk_zero,
        stream,
    ]
    if fn is None:
        fn = cute.compile(PeriodicBwd(nct=nct, rb=rb, hdc=hd, hgn=hgn, rch=rch), *args)
        _COMPILED[key] = fn
    fn(*args)
