# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Periodic dense-head attention BACKWARD over contract-v3 tile tables (default class: bf16 operands), CuTe DSL, for N > 512 (entry.py sends N <= 512 to periodic_bwd_small_n)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
GMEM = cute.AddressSpace.gmem

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
RT, CT, DHD = 128, 32, 128
KH = DHD // 2
TQ = 8
NTHR = 256
NTHR_PAIR = 512
RB = 32
SPLIT_N = 512
MAXN = 32768
COLLIST_CAP = 272
ABL = 0
FIRSTF = 1 << 21
LASTF = 1 << 22
WSLOT = 8191
WROW = 13
ODDR = 2
CAPS = 3840
NSLOT = 6
KQ = DHD // 4
NLD = 2 * (DHD // KQ)
NBT = 4
RED_SMEM = 196608
RREG_P = 72
RREG_C = 216
R0 = 12
SUBB = 4
R0_MIN = 1
NZT = 32
PREP_U = 4
PREP_MIN = 32


def _aptr(base, off, dtype, align):
    q = base + off
    return cute.make_ptr(dtype, q.toint(), GMEM, assumed_align=align)


def _slot2(pr, ne):
    """k_pair2 fragment slot of pair id pr = r * 32 + c: thread (warp (r // 32) + 4 (c // ne), lane r % 32), q = c % ne."""
    r = pr >> 5
    c = pr & 31
    return ((r >> 5) + (c // ne) * 4) * (ne * 32) + (c % ne) * 32 + (r & 31)


class PeriodicBwd:
    def __init__(self, nct=2, use_lo=True, nw2=8, rb=RB, nbt=NBT, hdc=12):
        self.hdc = hdc
        self.nbt = nbt
        self.rb = rb
        self.nw2 = nw2
        self.nthr = NTHR
        self.nct = nct
        self.use_lo = use_lo
        self.nslot = 3 if use_lo else NSLOT
        self.kq = DHD // 2 if use_lo else KQ
        self.nld = 2 * (DHD // self.kq)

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
        P = 1
        H = self.hdc
        TR = (N + RT - 1) // RT
        TC = (N + CT - 1) // CT
        nd = (N * H + 31) // 32
        ndg = nd
        if NLP == 1:
            ndg = cutlass.min(nd, cutlass.max(I32(PREP_MIN), (nd + 2 * PREP_U - 1) // (2 * PREP_U)))
        self.k_prep(
            pO,
            pDo,
            pD,
            pCnt,
            pDlb,
            pDet,
            pDeb,
            pRp,
            pRow,
            N,
            HD,
            P,
            CAPT,
            CAPE,
            sOl,
            sOp,
            sOr,
            nd,
            ndg,
        ).launch(grid=[ndg, NLP, 1], block=[NTHR, 1, 1], stream=stream)
        op2 = tcgen05.MmaF16BF16Op(
            BF16,
            F32,
            (RT, CT, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        tiled_mma2 = cute.make_tiled_mma(op2)
        NLx = NLP // P
        mQ = cute.make_tensor(
            pQ, cute.make_layout((N, DHD, (H, P, NLx)), stride=(sQr, 1, (sQh, sQp, sQl)))
        )
        mK = cute.make_tensor(
            pK, cute.make_layout((N, DHD, (H, P, NLx)), stride=(sQr, 1, (sQh, sQp, sQl)))
        )
        mV = cute.make_tensor(
            pV, cute.make_layout((N, DHD, (H, P, NLx)), stride=(sQr, 1, (sQh, sQp, sQl)))
        )
        mDO = cute.make_tensor(
            pDo, cute.make_layout((N, DHD, (H, P, NLx)), stride=(sOr, 1, (DHD, sOp, sOl)))
        )
        aL2 = sm100_utils.make_smem_layout_a(tiled_mma2, (RT, CT, self.kq), BF16, self.nslot)
        bL2 = sm100_utils.make_smem_layout_b(tiled_mma2, (RT, CT, self.kq), BF16, self.nslot)
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_q = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mQ, aL2, (RT, CT, self.kq), tiled_mma2)
        tma_do = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mDO, aL2, (RT, CT, self.kq), tiled_mma2)
        tma_k = cute.nvgpu.make_tiled_tma_atom_B(tma_op, mK, bL2, (RT, CT, self.kq), tiled_mma2)
        tma_v = cute.nvgpu.make_tiled_tma_atom_B(tma_op, mV, bL2, (RT, CT, self.kq), tiled_mma2)
        self.k_pair2(
            tiled_mma2,
            tma_q,
            tma_do,
            tma_k,
            tma_v,
            pQ,
            pK,
            pV,
            pDo,
            pLse,
            pD,
            pRp,
            pCols,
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
            pRow,
            N,
            HD,
            NLP,
            P,
            CAPT,
            CAPE,
            sQl,
            sQp,
            sQh,
            sQr,
            sOl,
            sOp,
            sOr,
            sLl,
            sLp,
            sLh,
            scale,
            nblk_pair,
        ).launch(
            grid=[nblk_pair, NLP, 1],
            block=[32 * (self.nw2 + (4 if self.nw2 == 8 else 1)), 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )
        WMr, NSQ, NSK = self._red_cfg()
        NLr = NLP // P
        tma_opr = cpasync.CopyBulkTensorTileG2SOp()
        NTOT = NLP * CAPT * H * WMr
        mma_q = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                BF16,
                F32,
                (RT, DHD, 16),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
        )
        aLq = sm100_utils.make_smem_layout_a(mma_q, (RT, DHD, CT), BF16, NSQ * WMr)
        bLq = sm100_utils.make_smem_layout_b(mma_q, (RT, DHD, CT), BF16, NSQ)
        mWq = cute.make_tensor(pWX, cute.make_layout((RT, CT, NTOT + 1), stride=(CT, 1, RT * CT)))
        mKq = cute.make_tensor(
            pK, cute.make_layout((DHD, N, (H, P, NLr)), stride=(1, sQr, (sQh, sQp, sQl)))
        )
        tma_wq = cute.nvgpu.make_tiled_tma_atom_A(
            tma_opr, mWq, cute.slice_(aLq, (None, None, None, 0)), (RT, DHD, CT), mma_q
        )
        tma_kq = cute.nvgpu.make_tiled_tma_atom_B(
            tma_opr, mKq, cute.slice_(bLq, (None, None, None, 0)), (RT, DHD, CT), mma_q
        )
        mma_k = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                BF16,
                F32,
                (DHD, CT, 16),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
        )
        mma_kw = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                BF16,
                F32,
                (DHD, self.nbt * CT, 16),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
        )
        aLk = sm100_utils.make_smem_layout_a(mma_k, (DHD, CT, RT), BF16, NSK)
        bLk = sm100_utils.make_smem_layout_b(mma_k, (DHD, CT, RT), BF16, NSK * self.nbt * WMr)
        mQk = cute.make_tensor(
            pQ, cute.make_layout((DHD, N, (H, P, NLr)), stride=(1, sQr, (sQh, sQp, sQl)))
        )
        mDOk = cute.make_tensor(
            pDo, cute.make_layout((DHD, N, (H, P, NLr)), stride=(1, sOr, (DHD, sOp, sOl)))
        )
        mXk = cute.make_tensor(pWX, cute.make_layout((CT, RT, NTOT + 1), stride=(1, CT, RT * CT)))
        mPk = cute.make_tensor(pWP, cute.make_layout((CT, RT, NTOT + 1), stride=(1, CT, RT * CT)))
        aLk1 = cute.slice_(aLk, (None, None, None, 0))
        bLk1 = cute.slice_(bLk, (None, None, None, 0))
        tma_qk = cute.nvgpu.make_tiled_tma_atom_A(tma_opr, mQk, aLk1, (DHD, CT, RT), mma_k)
        tma_dok = cute.nvgpu.make_tiled_tma_atom_A(tma_opr, mDOk, aLk1, (DHD, CT, RT), mma_k)
        tma_xk = cute.nvgpu.make_tiled_tma_atom_B(tma_opr, mXk, bLk1, (DHD, CT, RT), mma_k)
        tma_pk = cute.nvgpu.make_tiled_tma_atom_B(tma_opr, mPk, bLk1, (DHD, CT, RT), mma_k)
        nq = TR
        nkv = 2 * ((TC + self.nbt - 1) // self.nbt)
        nzt = NZT
        self.k_rc5(
            mma_q,
            mma_kw,
            tma_wq,
            tma_kq,
            tma_qk,
            tma_dok,
            tma_xk,
            tma_pk,
            pRp,
            pCols,
            pDq,
            pDk,
            pDv,
            N,
            HD,
            NLP,
            P,
            CAPT,
            sQl,
            sQp,
            sQh,
            sQr,
            pCnt,
            pDlb,
            pDet,
            pDeb,
            CAPE,
            nq,
            nkv,
        ).launch(
            grid=[NLP * ((nq + nkv) * H + nzt), 1, 1],
            block=[NTHR, 1, 1],
            stream=stream,
            use_pdl=True,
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
        ndg: I32,
    ):
        P = 1
        H = self.hdc
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bid, lp, _ = cute.arch.block_idx()
        nbx, _, _ = cute.arch.grid_dim()
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        if bid < ndg:
            j = tidx % 8
            rO = cute.make_rmem_tensor(cute.make_layout((16, PREP_U), stride=(1, 16)), F32)
            rDo = cute.make_rmem_tensor(cute.make_layout((16, PREP_U), stride=(1, 16)), BF16)
            for b0 in cutlass.range(bid, nd, ndg * PREP_U, unroll=1):
                for u in cutlass.range_constexpr(PREP_U):
                    rid = (b0 + u * ndg) * 32 + tidx // 8
                    if rid < N * H:
                        n = rid // H
                        h = rid - n * H
                        off = (
                            I64(ln) * sOl
                            + I64(p) * sOp
                            + I64(n) * I64(sOr)
                            + I64(h) * 128
                            + I64(j * 16)
                        )
                        cute.autovec_copy(
                            cute.make_tensor(_aptr(pO, off, F32, 16), cute.make_layout(16)),
                            rO[None, u],
                        )
                        cute.autovec_copy(
                            cute.make_tensor(_aptr(pDo, off, BF16, 16), cute.make_layout(16)),
                            rDo[None, u],
                        )
                for u in cutlass.range_constexpr(PREP_U):
                    rid = (b0 + u * ndg) * 32 + tidx // 8
                    acc = F32(0.0)
                    if rid < N * H:
                        for k in cutlass.range_constexpr(16):
                            acc = acc + rO[k, u] * rDo[k, u].to(F32)
                    for s in cutlass.range_constexpr(3):
                        acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1 << s)
                    if rid < N * H:
                        if j == 0:
                            n = rid // H
                            h = rid - n * H
                            gD = cute.make_tensor(
                                pD + (lp64 * I64(H) + I64(h)) * I64(N), cute.make_layout(N)
                            )
                            gD[n] = acc
        else:
            zb = bid - ndg
            nz = nbx - ndg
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
        nth: cutlass.Constexpr = NTHR,
    ):
        """dlb tiles beyond nnz and dent entries beyond n_ent := 0 (worker zb of nz, nth threads each)."""
        lp64 = I64(lp)
        gC = cute.make_tensor(pCnt + lp64 * 3, cute.make_layout(3))
        nnz = gC[0]
        nent = gC[1]
        rZ = cute.make_rmem_tensor(cute.make_layout(4), F32)
        rZ.fill(0.0)
        dlb0 = lp64 * I64(CAPT) * 4096
        for e4 in cutlass.range(nnz * 1024 + zb * nth + tidx, CAPT * 1024, nz * nth):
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
        for e4 in cutlass.range(zb * nth + tidx, nv, nz * nth):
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
    def _pair_stage(
        self,
        t: I32,
        tidx: I32,
        rRng: cute.Tensor,
        rLb: cute.Tensor,
        rDlb: cute.Tensor,
        sHas: cute.Tensor,
        sSs: cute.Tensor,
        sSe: cute.Tensor,
        sEP: cute.Tensor,
        sTB: cute.Tensor,
        sAA: cute.Tensor,
        gPair: cute.Tensor,
        gT: cute.Tensor,
        gB: cute.Tensor,
        pLb: cute.Pointer,
        lp64: I64,
        CAPT: I32,
        myrow: I32,
        c0: I32,
        myslot: I32,
        strip: I32,
        ls: I32,
    ):
        """k_pair2 consumer staging of a CTA's FIRST kept tile t (rRng[8] / rRng[9] = its first entry / entry count) into staging buffer 0 (later tiles are staged by the background stager warps): staged entries, has-flags, strip entry ranges; then the per-thread tile setup (_pair_post)."""
        NW = self.nw2
        NT = 32 * NW
        NTC = NT
        WC = NW // 4
        CT // WC
        UB = 4
        for q in cutlass.range_constexpr(RT * CT // NT):
            sHas[tidx * (RT * CT // NT) + q] = cutlass.Int8(0)
        if tidx < 8:
            sSs[tidx] = I32(0)
            sSe[tidx] = I32(0)
        e0n = rRng[8]
        nen = rRng[9]
        cute.arch.barrier(barrier_id=6, number_of_threads=NTC)
        rpa = cute.make_rmem_tensor(cute.make_layout(UB), I32)
        rkp = cute.make_rmem_tensor(cute.make_layout(UB), I32)
        rkx = cute.make_rmem_tensor(cute.make_layout(UB), I32)
        rtt = cute.make_rmem_tensor(cute.make_layout(UB), F32)
        rbb = cute.make_rmem_tensor(cute.make_layout(UB), F32)
        for bb in cutlass.range(0, nen, NT * UB, unroll=1):
            for u in cutlass.range_constexpr(UB):
                esc = bb + u * NT + tidx
                if esc < nen:
                    rpa[u] = gPair[e0n + esc]
                    rkp[u] = gPair[e0n + cutlass.max(esc - 1, I32(0))]
                    rkx[u] = gPair[e0n + cutlass.min(esc + 1, nen - 1)]
                    rtt[u] = gT[e0n + esc]
                    rbb[u] = gB[e0n + esc]
            for u in cutlass.range_constexpr(UB):
                es_ = bb + u * NT + tidx
                if es_ < nen:
                    self._stage_word(
                        es_,
                        nen,
                        rpa[u],
                        rkp[u],
                        rkx[u],
                        rtt[u],
                        rbb[u],
                        I32(0),
                        I32(0),
                        I32(0),
                        sHas,
                        sSs,
                        sSe,
                        sEP,
                        sTB,
                    )
        self._pair_post(
            t,
            tidx,
            rRng,
            rLb,
            rDlb,
            sHas,
            sSs,
            sSe,
            sEP,
            gPair,
            pLb,
            lp64,
            CAPT,
            myrow,
            c0,
            myslot,
            strip,
            ls,
            I32(0),
            I32(0),
            I32(0),
        )

    @cute.jit
    def _stage_word(
        self,
        es_: I32,
        nen: I32,
        pr0: I32,
        kp0: I32,
        kx0: I32,
        tv: F32,
        bv: F32,
        eo: I32,
        ho: I32,
        so: I32,
        sHas: cute.Tensor,
        sSs: cute.Tensor,
        sSe: cute.Tensor,
        sEP: cute.Tensor,
        sTB: cute.Tensor,
        wtb: cutlass.Constexpr = True,
    ):
        """Stage entry es_ of a tile (pair pr0, neighbours kp0 / kx0) into the staging buffer at offsets eo / ho / so."""
        NE = CT // (self.nw2 // 4)
        kp = cutlass.select_(es_ > 0, kp0, I32(-1))
        kx = cutlass.select_(es_ + 1 < nen, kx0, I32(-1))
        sl0 = _slot2(pr0, NE)
        if es_ < CAPS:
            fl = sl0 | ((pr0 >> 5) << WROW)
            if pr0 != kp:
                fl = fl | FIRSTF
            if pr0 != kx:
                fl = fl | LASTF
            sEP[eo + es_] = fl
            if cutlass.const_expr(wtb):
                sTB[0, eo + es_] = tv
                sTB[1, eo + es_] = bv
        if pr0 != kp:
            sHas[ho + sl0] = cutlass.Int8(1)
        sk = pr0 >> 10
        if (kp < 0) | ((kp >> 10) != sk):
            sSs[so + sk] = es_
        if (kx < 0) | ((kx >> 10) != sk):
            sSe[so + sk] = es_ + 1

    @cute.jit
    def _stage_async(
        self,
        t: I32,
        sid: I32,
        eo: I32,
        ho: I32,
        so: I32,
        mo: I32,
        sHas: cute.Tensor,
        sSs: cute.Tensor,
        sSe: cute.Tensor,
        sEP: cute.Tensor,
        sTB: cute.Tensor,
        sMeta: cute.Tensor,
        gPair: cute.Tensor,
        gT: cute.Tensor,
        gB: cute.Tensor,
        gOff: cute.Tensor,
        gRpk: cute.Tensor,
        TRk: I32,
        NTS: cutlass.Constexpr,
        BARID: cutlass.Constexpr,
    ):
        """Stage kept tile t into the staging buffer at offsets eo / ho / so with NTS threads (named barrier BARID): the raw pair ids and (t, b) of the first CAPS entries are copied with cp.async (no registers, all in flight) straight into the buffer, then every thread turns its contiguous slice of raw pair ids into staged words in place (the slice boundary neighbours are read before a barrier, so no thread reads another thread's converted words)."""
        for q in cutlass.range(sid, RT * CT, NTS, unroll=8):
            sHas[ho + q] = cutlass.Int8(0)
        if sid < 8:
            sSs[so + sid] = I32(0)
            sSe[so + sid] = I32(0)
        e0n = I32(gOff[t])
        nen = I32(gOff[t + 1]) - e0n
        if sid == 0:
            sMeta[mo] = self._row_of(gRpk, TRk, t)
            sMeta[mo + 1] = e0n
            sMeta[mo + 2] = nen
        ns = cutlass.min(nen, I32(CAPS))
        atom_i = cute.make_copy_atom(cpasync.CopyG2SOp(), I32, num_bits_per_copy=32)
        atom_f = cute.make_copy_atom(cpasync.CopyG2SOp(), F32, num_bits_per_copy=32)
        for e in cutlass.range(sid, ns, NTS, unroll=4):
            ge = e0n + e
            se = eo + e
            cute.copy(
                atom_i,
                cute.make_tensor(gPair.iterator + ge, cute.make_layout(1)),
                cute.make_tensor(sEP.iterator + se, cute.make_layout(1)),
            )
            cute.copy(
                atom_f,
                cute.make_tensor(gT.iterator + ge, cute.make_layout(1)),
                cute.make_tensor(sTB.iterator + 2 * se, cute.make_layout(1)),
            )
            cute.copy(
                atom_f,
                cute.make_tensor(gB.iterator + ge, cute.make_layout(1)),
                cute.make_tensor(sTB.iterator + (2 * se + 1), cute.make_layout(1)),
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier(barrier_id=BARID, number_of_threads=NTS)
        m = (ns + NTS - 1) // NTS
        a = cutlass.min(sid * m, ns)
        b = cutlass.min(a + m, ns)
        kpv = I32(-1)
        knb = I32(-1)
        if a < b:
            if a > 0:
                kpv = sEP[eo + a - 1]
            if b < ns:
                knb = sEP[eo + b]
            elif b < nen:
                knb = gPair[e0n + b]
        cute.arch.barrier(barrier_id=BARID, number_of_threads=NTS)
        if a < b:
            cur = sEP[eo + a]
            prv = kpv
            for e in cutlass.range(a, b, unroll=1):
                nxt = knb
                if e + 1 < b:
                    nxt = sEP[eo + e + 1]
                self._stage_word(
                    e,
                    nen,
                    cur,
                    prv,
                    nxt,
                    F32(0.0),
                    F32(0.0),
                    eo,
                    ho,
                    so,
                    sHas,
                    sSs,
                    sSe,
                    sEP,
                    sTB,
                    False,
                )
                prv = cur
                cur = nxt
        for e in cutlass.range(ns + sid, nen, NTS):
            kx0 = I32(-1)
            if e + 1 < nen:
                kx0 = gPair[e0n + e + 1]
            self._stage_word(
                e,
                nen,
                gPair[e0n + e],
                gPair[e0n + e - 1],
                kx0,
                F32(0.0),
                F32(0.0),
                eo,
                ho,
                so,
                sHas,
                sSs,
                sSe,
                sEP,
                sTB,
                False,
            )

    @cute.jit
    def _pair_post(
        self,
        t: I32,
        tidx: I32,
        rRng: cute.Tensor,
        rLb: cute.Tensor,
        rDlb: cute.Tensor,
        sHas: cute.Tensor,
        sSs: cute.Tensor,
        sSe: cute.Tensor,
        sEP: cute.Tensor,
        gPair: cute.Tensor,
        pLb: cute.Pointer,
        lp64: I64,
        CAPT: I32,
        myrow: I32,
        c0: I32,
        myslot: I32,
        strip: I32,
        ls: I32,
        eo: I32,
        ho: I32,
        so: I32,
    ):
        """k_pair2 per-thread setup of staged tile t (staging buffer at offsets eo / ho / so; rRng[8] / rRng[9] = its first entry / entry count): has-mask, balanced lane ranges, lb slice, zeroed dlb accumulators."""
        NW = self.nw2
        NT = 32 * NW
        NTC = NT
        WC = NW // 4
        NE = CT // WC
        STH = 32 * WC
        e0n = rRng[8]
        rRng[2] = e0n
        rRng[3] = rRng[9]
        lb_off = (lp64 * I64(CAPT) + I64(t)) * 4096 + I64(myrow * CT + c0)
        cute.autovec_copy(cute.make_tensor(_aptr(pLb, lb_off, F32, 16), cute.make_layout(NE)), rLb)
        cute.arch.barrier(barrier_id=6, number_of_threads=NTC)
        hmn = I32(0)
        for q in cutlass.range_constexpr(NE):
            if sHas[ho + myslot + q * 32] != 0:
                hmn = hmn | (1 << q)
        rRng[10] = hmn
        ss_ = sSs[so + strip]
        se_ = sSe[so + strip]
        nsn = se_ - ss_
        b0 = ss_ + (ls * nsn) // STH
        b1 = ss_ + ((ls + 1) * nsn) // STH
        rl = (nsn + STH - 1) // STH
        if rl >= ODDR:
            rl = rl | 1
            b0 = cutlass.min(ss_ + ls * rl, se_)
            b1 = cutlass.min(ss_ + (ls + 1) * rl, se_)
        rRng[6] = ss_
        rRng[7] = se_
        if b0 > ss_:
            cont = b0 < b1
            while cont:
                pa = I32(0)
                pb = I32(0)
                if b0 < CAPS:
                    pa = sEP[eo + b0] & WSLOT
                    pb = sEP[eo + b0 - 1] & WSLOT
                else:
                    pa = gPair[e0n + b0]
                    pb = gPair[e0n + b0 - 1]
                if pa == pb:
                    b0 = b0 + 1
                    cont = b0 < b1
                else:
                    cont = False
        b1e = b0
        if b0 < b1:
            b1e = b1
            cont2 = b1e < se_
            while cont2:
                pa2 = I32(0)
                pb2 = I32(0)
                if b1e < CAPS:
                    pa2 = sEP[eo + b1e] & WSLOT
                    pb2 = sEP[eo + b1e - 1] & WSLOT
                else:
                    pa2 = gPair[e0n + b1e]
                    pb2 = gPair[e0n + b1e - 1]
                if pa2 == pb2:
                    b1e = b1e + 1
                    cont2 = b1e < se_
                else:
                    cont2 = False
        rRng[0] = b0
        rRng[1] = b1e
        rDlb.fill(0.0)

    @cute.kernel
    def k_pair2(
        self,
        tiled_mma: cute.TiledMma,
        tma_q: cpasync.TmaInfo,
        tma_do: cpasync.TmaInfo,
        tma_k: cpasync.TmaInfo,
        tma_v: cpasync.TmaInfo,
        pQ: cute.Pointer,
        pK: cute.Pointer,
        pV: cute.Pointer,
        pDo: cute.Pointer,
        pLse: cute.Pointer,
        pD: cute.Pointer,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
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
        nblk: I32,
    ):
        """Warp-specialized: warps 0..7 consume (elementwise), warp 8 produces (TMA loads + tcgen05 MMAs into a double-buffered TMEM S / dP, full / empty mbarriers), so item it+1's loads and MMAs overlap item it's elementwise."""
        cute.arch.griddepcontrol_launch_dependents()
        P = 1
        H = self.hdc
        tidx, _, _ = cute.arch.thread_idx()
        bid, lp, _ = cute.arch.block_idx()
        NW = self.nw2
        NT = 32 * NW
        NTC = NT
        WC = NW // 4
        NE = CT // WC
        STH = 32 * WC
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        warp_i = tidx // 32
        lane = tidx - warp_i * 32
        wq = warp_i % 4
        wc = warp_i // 4
        myrow = wq * 32 + lane
        c0 = wc * NE
        strip = wq
        ls = wc * 32 + lane
        myslot = warp_i * (NE * 32) + lane
        cute.assume(sQr, divby=8)
        cute.assume(sOr, divby=8)

        aL = tma_q.smem_layout
        bL = tma_k.smem_layout

        @cute.struct
        class SS:
            sCG: cute.struct.Align[cute.struct.MemRange[F32, 2 * RT * CT + 4], 16]
            sAA: cute.struct.Align[cute.struct.MemRange[F32, 2 * CAPS], 16]
            sEP: cute.struct.Align[cute.struct.MemRange[I32, 2 * CAPS + 4], 16]
            sTB: cute.struct.Align[cute.struct.MemRange[F32, 4 * CAPS + 8], 16]
            sLs: cute.struct.Align[cute.struct.MemRange[F32, RT + 4], 16]
            sHas: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, 2 * RT * CT], 16]
            sSs: cute.struct.Align[cute.struct.MemRange[I32, 32], 16]
            sSe: cute.struct.Align[cute.struct.MemRange[I32, 32], 16]
            sMeta: cute.struct.Align[cute.struct.MemRange[I32, 8], 16]
            mbar: cute.struct.Align[cute.struct.MemRange[I64, TQ], 16]
            ebar: cute.struct.Align[cute.struct.MemRange[I64, TQ], 16]
            lbar: cute.struct.Align[cute.struct.MemRange[I64, 2 * self.nslot + 4], 16]
            thold: cute.struct.Align[cute.struct.MemRange[I32, 4], 16]

        smem = cutlass.utils.SmemAllocator()
        sQ = smem.allocate_tensor(BF16, aL.outer, 1024, aL.inner)
        sK = smem.allocate_tensor(BF16, bL.outer, 1024, bL.inner)
        st = smem.allocate(SS)
        sCG = st.sCG.get_tensor(cute.make_layout((2, RT * CT + 1), stride=(1, 2)))
        sAA = st.sAA.get_tensor(cute.make_layout((2, CAPS), stride=(1, 2)))
        sEP = st.sEP.get_tensor(cute.make_layout(2 * CAPS + 1))
        sTB = st.sTB.get_tensor(cute.make_layout((2, 2 * CAPS + 1), stride=(1, 2)))
        sLs = st.sLs.get_tensor(cute.make_layout(RT + 1))
        sHas = st.sHas.get_tensor(cute.make_layout(2 * RT * CT))
        sSs = st.sSs.get_tensor(cute.make_layout(32))
        sSe = st.sSe.get_tensor(cute.make_layout(32))
        sMeta = st.sMeta.get_tensor(cute.make_layout(8))
        mbar = st.mbar.data_ptr()
        ebar = st.ebar.data_ptr()
        fbar = st.lbar.data_ptr()
        xbar = fbar + self.nslot
        sfull = fbar + 2 * self.nslot
        sfree = sfull + 2
        thold = st.thold.data_ptr()

        if warp_i == 0:
            cute.arch.alloc_tmem(TQ * 64, thold)
        if tidx == 0:
            sCG[0, RT * CT] = F32(0.0)
            sCG[1, RT * CT] = F32(0.0)
            sLs[RT] = F32(0.0)
            sEP[2 * CAPS] = I32(RT * CT) | (RT << WROW)
            sTB[0, 2 * CAPS] = F32(0.0)
            sTB[1, 2 * CAPS] = F32(-1.0e30)
            for q_ in cutlass.range_constexpr(TQ):
                cute.arch.mbarrier_init(mbar + q_, 1)
                cute.arch.mbarrier_init(ebar + q_, NTC)
            for s_ in cutlass.range_constexpr(self.nslot):
                cute.arch.mbarrier_init(fbar + s_, 1)
                cute.arch.mbarrier_init(xbar + s_, 1)
            for s_ in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(sfull + s_, 64)
                cute.arch.mbarrier_init(sfree + s_, NTC)
        if warp_i == 0:
            cpasync.prefetch_descriptor(tma_q.atom)
            cpasync.prefetch_descriptor(tma_do.atom)
            cpasync.prefetch_descriptor(tma_k.atom)
            cpasync.prefetch_descriptor(tma_v.atom)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, thold)
        tpool = cutlass.utils.TmemBufferPool(tmem_ptr, TQ * 64)
        acc_shape = tiled_mma.partition_shape_C((RT, CT, TQ))
        tS = tpool.allocate_tensor(tiled_mma.make_fragment_C(acc_shape).layout, F32)
        tDP = tpool.allocate_tensor(tiled_mma.make_fragment_C(acc_shape).layout, F32)
        tCrQ = tiled_mma.make_fragment_A(sQ)
        tCrK = tiled_mma.make_fragment_B(sK)
        NKB = cute.size(tCrQ, mode=[2])

        epi_tiler = ((RT, NE),)
        tS0_epi = cute.zipped_divide(tS[None, None, None, 0], epi_tiler)
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(NE)), F32)
        tld = tcgen05.make_tmem_copy(ld_atom, tS0_epi[None, 0])
        thr_ld = tld.get_slice(tidx % 128)
        cC = cute.make_identity_tensor((RT, CT))
        cC_epi = cute.zipped_divide(tiled_mma.get_slice(0).partition_C(cC), epi_tiler)
        tDcC = thr_ld.partition_D(cC_epi)
        rS = cute.make_rmem_tensor(tDcC[None, None, 0].shape, F32)
        rDP = cute.make_rmem_tensor(tDcC[None, None, 0].shape, F32)

        thr_mma = tiled_mma.get_slice(0)

        gCols = cute.make_tensor(pCols + lp64 * I64(CAPT), cute.make_layout(CAPT))
        gOff = cute.make_tensor(pOff + lp64 * I64(CAPT + 1), cute.make_layout(CAPT + 1))
        gPair = cute.make_tensor(pPair + lp64 * I64(CAPE), cute.make_layout(CAPE))
        gT = cute.make_tensor(pT + lp64 * I64(CAPE), cute.make_layout(CAPE))
        gB = cute.make_tensor(pB + lp64 * I64(CAPE), cute.make_layout(CAPE))
        gDet = cute.make_tensor(pDet + lp64 * I64(CAPE), cute.make_layout(CAPE))
        gDeb = cute.make_tensor(pDeb + lp64 * I64(CAPE), cute.make_layout(CAPE))
        gC = cute.make_tensor(pCnt + lp64 * 3, cute.make_layout(3))
        nnz = gC[0]
        TRk = (N + RT - 1) // RT
        gRpk = cute.make_tensor(pRp + lp64 * I64(TRk + 1), cute.make_layout(TRk + 1))

        rLb = cute.make_rmem_tensor(rS.layout, F32)
        rDlb = cute.make_rmem_tensor(rS.layout, F32)
        rPc = cute.make_rmem_tensor(rS.layout, F32)
        rG = cute.make_rmem_tensor(rS.layout, F32)
        rCp = cute.make_rmem_tensor(rS.layout, F32)
        rC2 = cute.make_rmem_tensor(rS.layout, F32)
        rP = cute.make_rmem_tensor(rS.layout, BF16)
        rX = cute.make_rmem_tensor(rS.layout, BF16)
        rPl = cute.make_rmem_tensor(rS.layout, BF16)
        rXl = cute.make_rmem_tensor(rS.layout, BF16)
        rRng = cute.make_rmem_tensor(cute.make_layout(12), I32)
        rPr = cute.make_rmem_tensor(cute.make_layout(4), I32)
        rPr.fill(0)
        rPf = cute.make_rmem_tensor(cute.make_layout(2), F32)
        rPf.fill(0.0)
        rv2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
        cute.make_rmem_tensor(cute.make_layout(2), F32)
        rcg = cute.make_rmem_tensor(cute.make_layout(2), F32)
        raa = cute.make_rmem_tensor(cute.make_layout(2), F32)
        rtbn = cute.make_rmem_tensor(cute.make_layout(2), F32)
        rcgn = cute.make_rmem_tensor(cute.make_layout(2), F32)
        raan = cute.make_rmem_tensor(cute.make_layout(2), F32)
        rCt = cute.make_rmem_tensor(cute.make_layout(4), I32)
        rCt.fill(0)
        rAcc = cute.make_rmem_tensor(cute.make_layout((2, R0), stride=(1, 2)), F32)
        rAcc.fill(0.0)
        rQk = cute.make_rmem_tensor(cute.make_layout(SUBB), I32)
        rQtb = cute.make_rmem_tensor(cute.make_layout((2, SUBB), stride=(1, 2)), F32)
        rQcg = cute.make_rmem_tensor(cute.make_layout((2, SUBB), stride=(1, 2)), F32)
        rQl = cute.make_rmem_tensor(cute.make_layout(SUBB), F32)

        ntile = I32(0)
        if bid < nnz:
            ntile = (nnz - bid + nblk - 1) // nblk
        total = ntile * H

        if warp_i >= NW:
            if cutlass.const_expr(NW == 8):
                cute.arch.setmaxregister_decrease(RREG_P)
            if warp_i == NW:
                for it in cutlass.range(total):
                    bs = it % TQ
                    if it >= TQ:
                        cute.arch.mbarrier_wait(ebar + bs, ((it // TQ) - 1) % 2)
                    tSb = tS[None, None, None, bs]
                    tDPb = tDP[None, None, None, bs]
                    for s_ in cutlass.range_constexpr(self.nld):
                        kb = s_ % (self.nld // 2)
                        u_ = it * self.nld + s_
                        sl_ = u_ % self.nslot
                        cute.arch.mbarrier_wait(fbar + sl_, (u_ // self.nslot) % 2)
                        if cutlass.const_expr(kb == 0):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k in cutlass.range_constexpr(NKB):
                            if cutlass.const_expr(s_ < self.nld // 2):
                                cute.gemm(
                                    tiled_mma,
                                    tSb,
                                    tCrQ[None, None, k, sl_],
                                    tCrK[None, None, k, sl_],
                                    tSb,
                                )
                            else:
                                cute.gemm(
                                    tiled_mma,
                                    tDPb,
                                    tCrQ[None, None, k, sl_],
                                    tCrK[None, None, k, sl_],
                                    tDPb,
                                )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(xbar + sl_)
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar + bs)
            elif warp_i == NW + 1:
                for it in cutlass.range(total):
                    kn = rPr[0]
                    hn = rPr[1]
                    tn = bid + kn * nblk
                    if hn == 0:
                        rPr[2] = self._row_of(gRpk, TRk, tn)
                        rPr[3] = gCols[tn]
                    ii = rPr[2]
                    jj = rPr[3]
                    bq = hn + H * lp
                    gQ = cute.local_tile(tma_q.tma_tensor, (RT, self.kq), (ii, None, bq))
                    gDO = cute.local_tile(tma_do.tma_tensor, (RT, self.kq), (ii, None, bq))
                    gK = cute.local_tile(tma_k.tma_tensor, (CT, self.kq), (jj, None, bq))
                    gV = cute.local_tile(tma_v.tma_tensor, (CT, self.kq), (jj, None, bq))
                    tsQ, tgQ = cpasync.tma_partition(
                        tma_q.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(thr_mma.partition_A(gQ), 0, 3),
                    )
                    tsDO, tgDO = cpasync.tma_partition(
                        tma_do.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(thr_mma.partition_A(gDO), 0, 3),
                    )
                    tsK, tgK = cpasync.tma_partition(
                        tma_k.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(thr_mma.partition_B(gK), 0, 3),
                    )
                    tsV, tgV = cpasync.tma_partition(
                        tma_v.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(thr_mma.partition_B(gV), 0, 3),
                    )
                    for s_ in cutlass.range_constexpr(self.nld):
                        kb = s_ % (self.nld // 2)
                        u_ = it * self.nld + s_
                        sl_ = u_ % self.nslot
                        if u_ >= self.nslot:
                            cute.arch.mbarrier_wait(xbar + sl_, (u_ // self.nslot - 1) % 2)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                fbar + sl_, (RT + CT) * self.kq * 2
                            )
                        if cutlass.const_expr(s_ < self.nld // 2):
                            cute.copy(
                                tma_q.atom, tgQ[None, kb], tsQ[None, sl_], tma_bar_ptr=fbar + sl_
                            )
                            cute.copy(
                                tma_k.atom, tgK[None, kb], tsK[None, sl_], tma_bar_ptr=fbar + sl_
                            )
                        else:
                            cute.copy(
                                tma_do.atom, tgDO[None, kb], tsDO[None, sl_], tma_bar_ptr=fbar + sl_
                            )
                            cute.copy(
                                tma_v.atom, tgV[None, kb], tsV[None, sl_], tma_bar_ptr=fbar + sl_
                            )
                    if hn + 1 == H:
                        rPr[1] = I32(0)
                        rPr[0] = kn + 1
                    else:
                        rPr[1] = hn + 1
            else:
                sid = tidx - 32 * (NW + 2)
                for kq in cutlass.range(1, ntile, unroll=1):
                    bq = kq % 2
                    if kq >= 2:
                        cute.arch.mbarrier_wait(sfree + bq, ((kq - 2) // 2) % 2)
                    self._stage_async(
                        bid + kq * nblk,
                        sid,
                        bq * CAPS,
                        bq * (RT * CT),
                        bq * 16,
                        bq * 4,
                        sHas,
                        sSs,
                        sSe,
                        sEP,
                        sTB,
                        sMeta,
                        gPair,
                        gT,
                        gB,
                        gOff,
                        gRpk,
                        TRk,
                        64,
                        7,
                    )
                    cute.arch.mbarrier_arrive(sfull + bq)
            cute.arch.griddepcontrol_wait()
        else:
            if cutlass.const_expr(NW == 8):
                cute.arch.setmaxregister_increase(RREG_C)
            if total > 0:
                t = bid
                rRng[4] = self._row_of(gRpk, TRk, t)
                rRng[8] = I32(gOff[t])
                rRng[9] = I32(gOff[t + 1]) - rRng[8]
                self._pair_stage(
                    t,
                    tidx,
                    rRng,
                    rLb,
                    rDlb,
                    sHas,
                    sSs,
                    sSe,
                    sEP,
                    sTB,
                    sAA,
                    gPair,
                    gT,
                    gB,
                    pLb,
                    lp64,
                    CAPT,
                    myrow,
                    c0,
                    myslot,
                    strip,
                    ls,
                )
            cute.arch.griddepcontrol_wait()
            for it in cutlass.range(total):
                kk = rCt[2]
                h = rCt[3]
                t = bid + kk * nblk
                bq = kk % 2
                eo = bq * CAPS
                if (h == 0) & (it > 0):
                    cute.arch.mbarrier_wait(sfull + bq, ((kk - 1) // 2) % 2)
                    rRng[4] = sMeta[bq * 4]
                    rRng[8] = sMeta[bq * 4 + 1]
                    rRng[9] = sMeta[bq * 4 + 2]
                    rr0 = rRng[4] * RT + myrow
                    rPf.fill(0.0)
                    if rr0 < N:
                        gLs0 = cute.make_tensor(
                            pLse + (I64(ln) * sLl + I64(p) * sLp), cute.make_layout(N)
                        )
                        gDd0 = cute.make_tensor(pD + lp64 * I64(H) * I64(N), cute.make_layout(N))
                        rPf[0] = gLs0[rr0]
                        rPf[1] = gDd0[rr0]
                    self._pair_post(
                        t,
                        tidx,
                        rRng,
                        rLb,
                        rDlb,
                        sHas,
                        sSs,
                        sSe,
                        sEP,
                        gPair,
                        pLb,
                        lp64,
                        CAPT,
                        myrow,
                        c0,
                        myslot,
                        strip,
                        ls,
                        eo,
                        bq * (RT * CT),
                        bq * 16,
                    )
                ii = rRng[4]
                rr_ = ii * RT + myrow
                if it == 0:
                    rPf.fill(0.0)
                    if rr_ < N:
                        gLs = cute.make_tensor(
                            pLse + (I64(ln) * sLl + I64(p) * sLp), cute.make_layout(N)
                        )
                        gDd = cute.make_tensor(pD + lp64 * I64(H) * I64(N), cute.make_layout(N))
                        rPf[0] = gLs[rr_]
                        rPf[1] = gDd[rr_]
                bs = it % TQ
                cute.arch.mbarrier_wait(mbar + bs, (it // TQ) % 2)
                tStS = thr_ld.partition_S(cute.zipped_divide(tS[None, None, None, bs], epi_tiler))
                tStDP = thr_ld.partition_S(cute.zipped_divide(tDP[None, None, None, bs], epi_tiler))
                cute.copy(tld, tStS[None, None, wc], rS)
                cute.copy(tld, tStDP[None, None, wc], rDP)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(ebar + bs)
                l2r = rPf[0] * LOG2E
                drr = rPf[1]
                if wc == 0:
                    sLs[myrow] = l2r
                if h + 1 < H:
                    rPf.fill(0.0)
                    if rr_ < N:
                        gLs2 = cute.make_tensor(
                            pLse + (I64(ln) * sLl + I64(p) * sLp + I64(h + 1) * I64(sLh)),
                            cute.make_layout(N),
                        )
                        gDd2 = cute.make_tensor(
                            pD + (lp64 * I64(H) + I64(h + 1)) * I64(N), cute.make_layout(N)
                        )
                        rPf[0] = gLs2[rr_]
                        rPf[1] = gDd2[rr_]
                amax = F32(0.0)
                for q in cutlass.range_constexpr(NE):
                    xq = rS[q] * scale
                    rC2[q] = xq
                    amax = cute.arch.fmax(amax, cute.arch.fmax(xq, -xq))
                capw = cute.arch.vote_any_sync(amax > 8.0)
                hm = rRng[10]
                wany = cute.arch.vote_any_sync(hm != 0)
                if capw:
                    for q in cutlass.range_constexpr(NE):
                        xq = rC2[q]
                        aq = cute.arch.fmax(xq, -xq)
                        eq = cute.exp2(-(cute.arch.fmax(aq, 8.0) - 8.0) * LOG2E, fastmath=True)
                        th = (1.0 - eq) * cute.arch.rcp_approx(1.0 + eq)
                        capv = 8.0 + 2.0 * th
                        big = aq > 8.0
                        rC2[q] = cutlass.select_(big, cutlass.select_(xq < 0.0, -capv, capv), xq)
                        rCp[q] = cutlass.select_(big, 1.0 - th * th, F32(1.0))
                for q in cutlass.range_constexpr(NE):
                    c2 = rC2[q] * LOG2E
                    g = rDP[q] - drr
                    rPc[q] = cute.exp2(c2 + rLb[q] - l2r, fastmath=True)
                    rG[q] = g
                    rC2[q] = c2
                if wany:
                    for q in cutlass.range_constexpr(NE):
                        if (hm & (1 << q)) != 0:
                            rv2[0] = rC2[q]
                            rv2[1] = rG[q] * LN2
                            cute.autovec_copy(rv2, sCG[None, myslot + q * 32])
                if rRng[6] < rRng[7]:
                    cute.arch.barrier(barrier_id=1 + strip, number_of_threads=STH)

                e0 = rRng[2]
                cur = I32(-1)
                c2c = F32(0.0)
                gc = F32(0.0)
                l2c = F32(0.0)
                sp = F32(0.0)
                stp = F32(0.0)
                eb0 = rRng[0]
                eb1 = rRng[1]
                es1 = cutlass.min(eb1, I32(CAPS))
                ec0 = cutlass.select_(es1 - eb0 > R0_MIN, cutlass.min(eb0 + R0, es1), eb0)
                if h == 0:
                    rAcc.fill(0.0)
                for sc in cutlass.range_constexpr(R0 // SUBB):
                    if cute.arch.vote_any_sync(eb0 + sc * SUBB < ec0):
                        for u in cutlass.range_constexpr(SUBB):
                            erk = cutlass.select_(
                                eb0 + (sc * SUBB + u) < ec0,
                                eb0 + (sc * SUBB + u) + eo,
                                I32(2 * CAPS),
                            )
                            rQk[u] = sEP[erk]
                            cute.autovec_copy(sTB[None, erk], rQtb[None, u])
                        for u in cutlass.range_constexpr(SUBB):
                            cute.autovec_copy(sCG[None, rQk[u] & WSLOT], rQcg[None, u])
                            rQl[u] = sLs[(rQk[u] >> WROW) & 255]
                        for u in cutlass.range_constexpr(SUBB):
                            kq = sc * SUBB + u
                            pkq = rQk[u]
                            teq = rQtb[0, u]
                            c2q = rQcg[0, u]
                            peq = cute.exp2(teq * c2q + (rQtb[1, u] - rQl[u]), fastmath=True)
                            fq = (pkq & FIRSTF) != 0
                            sp = cutlass.select_(fq, F32(0.0), sp) + peq
                            stp = cutlass.select_(fq, F32(0.0), stp) + teq * peq
                            vbq = rQcg[1, u] * peq
                            rAcc[0, kq] = rAcc[0, kq] + vbq
                            rAcc[1, kq] = rAcc[1, kq] + vbq * c2q
                            if (pkq & LASTF) != 0:
                                rcg[0] = sp
                                rcg[1] = stp
                                cute.autovec_copy(rcg, sCG[None, pkq & WSLOT])
                if h == H - 1:
                    for kq in cutlass.range_constexpr(R0):
                        if eb0 + kq < ec0:
                            sAA[0, eb0 + kq] = rAcc[0, kq]
                            sAA[1, eb0 + kq] = rAcc[1, kq]
                pkn = I32(0)
                l2n = F32(0.0)
                if ec0 < es1:
                    pkn = sEP[eo + ec0]
                    cute.autovec_copy(sTB[None, eo + ec0], rtbn)
                    cute.autovec_copy(sCG[None, pkn & WSLOT], rcgn)
                    cute.autovec_copy(sAA[None, ec0], raan)
                    l2n = sLs[(pkn >> WROW) & 255]
                for er in cutlass.range(ec0, es1, unroll=1):
                    pk = pkn
                    sl = pk & WSLOT
                    te = rtbn[0]
                    be = rtbn[1]
                    c2c = rcgn[0]
                    gc = rcgn[1]
                    l2c = l2n
                    raa[0] = cutlass.select_(h == 0, F32(0.0), raan[0])
                    raa[1] = cutlass.select_(h == 0, F32(0.0), raan[1])
                    ern = cutlass.min(er + 1, es1 - 1)
                    pkn = sEP[eo + ern]
                    cute.autovec_copy(sTB[None, eo + ern], rtbn)
                    cute.autovec_copy(sCG[None, pkn & WSLOT], rcgn)
                    cute.autovec_copy(sAA[None, ern], raan)
                    l2n = sLs[(pkn >> WROW) & 255]
                    pe = cute.exp2(te * c2c + (be - l2c), fastmath=True)
                    first = (pk & FIRSTF) != 0
                    sp = cutlass.select_(first, F32(0.0), sp) + pe
                    stp = cutlass.select_(first, F32(0.0), stp) + te * pe
                    vb = gc * pe
                    raa[0] = raa[0] + vb
                    raa[1] = raa[1] + vb * c2c
                    cute.autovec_copy(raa, sAA[None, er])
                    if (pk & LASTF) != 0:
                        rcg[0] = sp
                        rcg[1] = stp
                        cute.autovec_copy(rcg, sCG[None, sl])
                if (es1 < eb1) & (es1 > eb0):
                    if (sEP[eo + es1 - 1] & LASTF) == 0:
                        cur = gPair[e0 + es1 - 1]
                        slcc = _slot2(cur, NE)
                        c2c = sCG[0, slcc]
                        gc = sCG[1, slcc]
                        l2c = sLs[cur >> 5]
                for er in cutlass.range(cutlass.max(eb0, I32(CAPS)), eb1):
                    e = e0 + er
                    pr = gPair[e]
                    te = gT[e]
                    be = gB[e]
                    if pr != cur:
                        if cur >= 0:
                            slc = _slot2(cur, NE)
                            sCG[0, slc] = sp
                            sCG[1, slc] = stp
                        cur = pr
                        sln = _slot2(pr, NE)
                        c2c = sCG[0, sln]
                        gc = sCG[1, sln]
                        l2c = sLs[pr >> 5]
                        sp = F32(0.0)
                        stp = F32(0.0)
                    pe = cute.exp2(te * c2c + be - l2c, fastmath=True)
                    sp = sp + pe
                    stp = stp + te * pe
                    vb = gc * pe
                    vt = vb * c2c
                    if h == 0:
                        gDeb[e] = vb
                        gDet[e] = vt
                    else:
                        gDeb[e] = gDeb[e] + vb
                        gDet[e] = gDet[e] + vt
                if cur >= 0:
                    slc2 = _slot2(cur, NE)
                    sCG[0, slc2] = sp
                    sCG[1, slc2] = stp
                if rRng[6] < rRng[7]:
                    cute.arch.barrier(barrier_id=1 + strip, number_of_threads=STH)

                if wany:
                    for q in cutlass.range_constexpr(NE):
                        pc = rPc[q]
                        hasq = (hm & (1 << q)) != 0
                        rv2.fill(0.0)
                        if hasq:
                            cute.autovec_copy(sCG[None, myslot + q * 32], rv2)
                        pv = pc + rv2[0]
                        tw = pc + rv2[1]
                        g = rG[q]
                        rDlb[q] = rDlb[q] + g * pc
                        rC2[q] = pv
                        rPc[q] = g * tw * scale
                else:
                    for q in cutlass.range_constexpr(NE):
                        pc = rPc[q]
                        g = rG[q]
                        rDlb[q] = rDlb[q] + g * pc
                        rC2[q] = pc
                        rPc[q] = g * pc * scale
                if capw:
                    for q in cutlass.range_constexpr(NE):
                        rPc[q] = rPc[q] * rCp[q]
                vP = rC2.load()
                vX = rPc.load()
                rP.store(vP.to(BF16))
                rX.store(vX.to(BF16))
                WM = 1
                if cutlass.const_expr(self.use_lo):
                    WM = 2
                    rPl.store((vP - rP.load().to(F32)).to(BF16))
                    rXl.store((vX - rX.load().to(F32)).to(BF16))
                wbase = ((lp64 * I64(CAPT) + I64(t)) * I64(H) + I64(h)) * (WM * RT * CT) + I64(
                    myrow * CT + c0
                )
                cute.autovec_copy(
                    rP, cute.make_tensor(_aptr(pWP, wbase, BF16, 16), cute.make_layout(NE))
                )
                cute.autovec_copy(
                    rX, cute.make_tensor(_aptr(pWX, wbase, BF16, 16), cute.make_layout(NE))
                )
                if cutlass.const_expr(self.use_lo):
                    cute.autovec_copy(
                        rPl,
                        cute.make_tensor(
                            _aptr(pWP, wbase + RT * CT, BF16, 16), cute.make_layout(NE)
                        ),
                    )
                    cute.autovec_copy(
                        rXl,
                        cute.make_tensor(
                            _aptr(pWX, wbase + RT * CT, BF16, 16), cute.make_layout(NE)
                        ),
                    )

                if h == H - 1:
                    for q in cutlass.range_constexpr(NE):
                        rDlb[q] = rDlb[q] * LN2
                    dlb_off = (lp64 * I64(CAPT) + I64(t)) * 4096 + I64(myrow * CT + c0)
                    cute.autovec_copy(
                        rDlb, cute.make_tensor(_aptr(pDlb, dlb_off, F32, 16), cute.make_layout(NE))
                    )
                    ncap = cutlass.min(rRng[7], I32(CAPS))
                    for er2 in cutlass.range(rRng[6] + ls, ncap, STH):
                        gDeb[e0 + er2] = sAA[0, er2]
                        gDet[e0 + er2] = sAA[1, er2]
                if h + 1 == H:
                    cute.arch.mbarrier_arrive(sfree + bq)
                    rCt[3] = I32(0)
                    rCt[2] = kk + 1
                else:
                    rCt[3] = h + 1

        if warp_i < NW:
            cute.arch.barrier(barrier_id=6, number_of_threads=NTC)
        if warp_i == 0:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr, TQ * 64)

    def _red_cfg(self):
        wm = 2 if self.use_lo else 1
        q_stage = (wm + 1) * RT * CT * 2
        kv_stage = (RT * DHD + self.nbt * wm * CT * RT) * 2
        return wm, RED_SMEM // q_stage, RED_SMEM // kv_stage

    @cute.kernel
    def k_rc5(
        self,
        mma_q: cute.TiledMma,
        mma_k: cute.TiledMma,
        tma_wq: cpasync.TmaInfo,
        tma_kq: cpasync.TmaInfo,
        tma_qk: cpasync.TmaInfo,
        tma_dok: cpasync.TmaInfo,
        tma_xk: cpasync.TmaInfo,
        tma_pk: cpasync.TmaInfo,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
        pDq: cute.Pointer,
        pDk: cute.Pointer,
        pDv: cute.Pointer,
        N: I32,
        HD: I32,
        NLP: I32,
        P: I32,
        CAPT: I32,
        sQl: I64,
        sQp: I64,
        sQh: I64,
        sQr: I32,
        pCnt: cute.Pointer,
        pDlb: cute.Pointer,
        pDet: cute.Pointer,
        pDeb: cute.Pointer,
        CAPE: I32,
        nq: I32,
        nkv: I32,
    ):
        """tcgen05 / TMA reducer."""
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        H = self.hdc
        WM, NSQ, NSK = self._red_cfg()
        nper = (nq + nkv) * H
        warp_i = tidx // 32
        lane = tidx - warp_i * 32
        TR = (N + RT - 1) // RT

        @cute.struct
        class SS:
            buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, RED_SMEM], 1024]
            sL: cute.struct.Align[cute.struct.MemRange[I32, COLLIST_CAP], 16]
            sT: cute.struct.Align[cute.struct.MemRange[I32, self.nbt * COLLIST_CAP], 16]
            sWC: cute.struct.Align[cute.struct.MemRange[I32, 16], 16]
            sWM: cute.struct.Align[cute.struct.MemRange[I32, 8], 16]
            full: cute.struct.Align[cute.struct.MemRange[I64, 16], 16]
            empty: cute.struct.Align[cute.struct.MemRange[I64, 16], 16]
            accb: cute.struct.Align[cute.struct.MemRange[I64, 2], 16]
            thold: cute.struct.Align[cute.struct.MemRange[I32, 4], 16]

        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(SS)
        ntail = NLP * NZT
        if bx < ntail:
            self._zero_tails(
                bx % NZT, I32(NZT), tidx, bx // NZT, pCnt, pDlb, pDet, pDeb, CAPT, CAPE
            )
        else:
            bx = bx - ntail
            self._rc5_body(
                st,
                mma_q,
                mma_k,
                tma_wq,
                tma_kq,
                tma_qk,
                tma_dok,
                tma_xk,
                tma_pk,
                pRp,
                pCols,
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
                nq,
                nkv,
                bx,
                tidx,
                warp_i,
                lane,
                NLP * nper,
                TR,
                NLP,
            )

    @cute.jit
    def _rc5_body(
        self,
        st,
        mma_q: cute.TiledMma,
        mma_k: cute.TiledMma,
        tma_wq: cpasync.TmaInfo,
        tma_kq: cpasync.TmaInfo,
        tma_qk: cpasync.TmaInfo,
        tma_dok: cpasync.TmaInfo,
        tma_xk: cpasync.TmaInfo,
        tma_pk: cpasync.TmaInfo,
        pRp: cute.Pointer,
        pCols: cute.Pointer,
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
        nq: I32,
        nkv: I32,
        bx: I32,
        tidx: I32,
        warp_i: I32,
        lane: I32,
        nper: I32,
        TR: I32,
        NLP: I32,
    ):
        P = 1
        H = self.hdc
        nkvt = nper // (nq + nkv) * nkv
        lp = I32(0)
        h = I32(0)
        role = I32(0)
        if bx < nkvt:
            lp = bx // (H * nkv)
            rr = bx - lp * (H * nkv)
            h = rr // nkv
            role = nq + rr - h * nkv
        else:
            bq_ = bx - nkvt
            lp = bq_ // (H * nq)
            rr2 = bq_ - lp * (H * nq)
            h = rr2 // nq
            role = rr2 - h * nq
        ln = lp // P
        p = lp - ln * P
        lp64 = I64(lp)
        bq = h + H * lp
        base_q = I64(ln) * sQl + I64(p) * sQp + I64(h) * sQh
        buf = st.buf.data_ptr()
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        accb = st.accb.data_ptr()
        thold = st.thold.data_ptr()
        sL = st.sL.get_tensor(cute.make_layout(COLLIST_CAP))
        sT = st.sT.get_tensor(cute.make_layout((COLLIST_CAP, self.nbt), stride=(1, COLLIST_CAP)))
        sWC = st.sWC.get_tensor(cute.make_layout(16))
        sWM = st.sWM.get_tensor(cute.make_layout(8))
        gRp = cute.make_tensor(pRp + lp64 * I64(TR + 1), cute.make_layout(TR + 1))
        gCols = cute.make_tensor(pCols + lp64 * I64(CAPT), cute.make_layout(CAPT))
        if warp_i == 0:
            cute.arch.alloc_tmem(self._tmem_cols(), thold)
        if tidx == 0:
            for s_ in cutlass.range_constexpr(16):
                cute.arch.mbarrier_init(full + s_, 1)
                cute.arch.mbarrier_init(empty + s_, 1)
            cute.arch.mbarrier_init(accb, 1)
        if warp_i == 0:
            cpasync.prefetch_descriptor(tma_wq.atom)
            cpasync.prefetch_descriptor(tma_kq.atom)
            cpasync.prefetch_descriptor(tma_qk.atom)
            cpasync.prefetch_descriptor(tma_dok.atom)
            cpasync.prefetch_descriptor(tma_xk.atom)
            cpasync.prefetch_descriptor(tma_pk.atom)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, thold)
        if role < nq:
            self._rc5_dq(
                mma_q,
                tma_wq,
                tma_kq,
                buf,
                full,
                empty,
                accb,
                tmem_ptr,
                gRp,
                gCols,
                tidx,
                warp_i,
                lane,
                role,
                h,
                lp,
                bq,
                base_q,
                pDq,
                N,
                HD,
                CAPT,
                sQr,
            )
        else:
            self._rc5_kv(
                mma_k,
                tma_qk,
                tma_dok,
                tma_xk,
                tma_pk,
                buf,
                full,
                empty,
                accb,
                tmem_ptr,
                gRp,
                gCols,
                sL,
                sT,
                sWC,
                sWM,
                tidx,
                warp_i,
                lane,
                role - nq,
                h,
                lp,
                bq,
                base_q,
                pDk,
                pDv,
                N,
                HD,
                CAPT,
                sQr,
                NLP * CAPT * H * self._red_cfg()[0],
            )
        cute.arch.barrier()
        if warp_i == 0:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr, self._tmem_cols())

    def _tmem_cols(self):
        return self.nbt * CT

    @cute.jit
    def _rc5_dq(
        self,
        mma: cute.TiledMma,
        tma_a: cpasync.TmaInfo,
        tma_b: cpasync.TmaInfo,
        buf: cute.Pointer,
        full: cute.Pointer,
        empty: cute.Pointer,
        accb: cute.Pointer,
        tmem_ptr: cute.Pointer,
        gRp: cute.Tensor,
        gCols: cute.Tensor,
        tidx: I32,
        warp_i: I32,
        lane: I32,
        i: I32,
        h: I32,
        lp: I32,
        bq: I32,
        base_q: I64,
        pDq: cute.Pointer,
        N: I32,
        HD: I32,
        CAPT: I32,
        sQr: I32,
    ):
        H = self.hdc
        WM, NSQ, NSK = self._red_cfg()
        aL = sm100_utils.make_smem_layout_a(mma, (RT, DHD, CT), BF16, NSQ * WM)
        bL = sm100_utils.make_smem_layout_b(mma, (RT, DHD, CT), BF16, NSQ)
        offb = (cute.cosize(aL.outer) * 2 + 1023) // 1024 * 1024
        assert offb + cute.cosize(bL.outer) * 2 <= RED_SMEM  # noqa: S101
        sA = cute.make_tensor(cute.recast_ptr(buf, aL.inner, dtype=BF16), aL.outer)
        sB = cute.make_tensor(cute.recast_ptr(buf + offb, bL.inner, dtype=BF16), bL.outer)
        tCrA = mma.make_fragment_A(sA)
        tCrB = mma.make_fragment_B(sB)
        thr = mma.get_slice(0)
        tAcc = cutlass.utils.TmemBufferPool(tmem_ptr, 128).allocate_tensor(
            mma.make_fragment_C(mma.partition_shape_C((RT, DHD))).layout, F32
        )
        NKB = cute.size(tCrA, mode=[2])
        t0 = gRp[i]
        ns = gRp[i + 1] - t0
        cute.arch.griddepcontrol_wait()
        if warp_i == 0:
            for n in cutlass.range(ns):
                s = n % NSQ
                if n >= NSQ:
                    cute.arch.mbarrier_wait(empty + s, ((n // NSQ) - 1) % 2)
                t = t0 + n
                j = gCols[t]
                widx = ((lp * CAPT + t) * H + h) * WM
                for lo in cutlass.range_constexpr(WM):
                    gA = cute.local_tile(tma_a.tma_tensor, (RT, CT), (0, 0, widx + lo))
                    tsA, tgA = cpasync.tma_partition(
                        tma_a.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(thr.partition_A(gA), 0, 3),
                    )
                    cute.copy(tma_a.atom, tgA, tsA[None, s * WM + lo], tma_bar_ptr=full + s)
                gB = cute.local_tile(tma_b.tma_tensor, (DHD, CT), (0, j, bq))
                tsB, tgB = cpasync.tma_partition(
                    tma_b.atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr.partition_B(gB), 0, 3),
                )
                cute.copy(tma_b.atom, tgB, tsB[None, s], tma_bar_ptr=full + s)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, (WM + 1) * RT * CT * 2)
        elif warp_i == 1:
            for n in cutlass.range(ns):
                s = n % NSQ
                cute.arch.mbarrier_wait(full + s, (n // NSQ) % 2)
                acc0 = n > 0
                for k in cutlass.range_constexpr(NKB):
                    for lo in cutlass.range_constexpr(WM):
                        if cutlass.const_expr(k == 0 and lo == 0):
                            mma.set(tcgen05.Field.ACCUMULATE, acc0)
                        else:
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            mma,
                            tAcc,
                            tCrA[None, None, k, s * WM + lo],
                            tCrB[None, None, k, s],
                            tAcc,
                        )
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
            with cute.arch.elect_one():
                tcgen05.commit(accb)
        if ns > 0:
            cute.arch.mbarrier_wait(accb, 0)
        epi = ((RT, 32),)
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), F32)
        tAcc_e = cute.zipped_divide(tAcc, epi)
        tld = tcgen05.make_tmem_copy(ld_atom, tAcc_e[None, 0])
        thr_ld = tld.get_slice(tidx % 128)
        tSrc = thr_ld.partition_S(tAcc_e)
        tDc = thr_ld.partition_D(
            cute.zipped_divide(thr.partition_C(cute.make_identity_tensor((RT, DHD))), epi)
        )
        r32 = cute.make_rmem_tensor(tDc[None, None, 0].shape, F32)
        rb = cute.make_rmem_tensor(r32.layout, BF16)
        row = i * RT + (warp_i % 4) * 32 + lane
        for cc in cutlass.range_constexpr(2):
            ch = (warp_i // 4) * 2 + cc
            if ns > 0:
                cute.copy(tld, tSrc[None, None, ch], r32)
            else:
                r32.fill(0.0)
            rb.store(r32.load().to(BF16))
            if row < N:
                off = base_q + I64(row) * I64(sQr) + I64(ch * 32)
                cute.autovec_copy(
                    rb, cute.make_tensor(_aptr(pDq, off, BF16, 16), cute.make_layout(32))
                )

    @cute.jit
    def _rc5_kv(
        self,
        mma: cute.TiledMma,
        tma_q: cpasync.TmaInfo,
        tma_do: cpasync.TmaInfo,
        tma_x: cpasync.TmaInfo,
        tma_p: cpasync.TmaInfo,
        buf: cute.Pointer,
        full: cute.Pointer,
        empty: cute.Pointer,
        accb: cute.Pointer,
        tmem_ptr: cute.Pointer,
        gRp: cute.Tensor,
        gCols: cute.Tensor,
        sL: cute.Tensor,
        sT: cute.Tensor,
        sWC: cute.Tensor,
        sWM: cute.Tensor,
        tidx: I32,
        warp_i: I32,
        lane: I32,
        blk: I32,
        h: I32,
        lp: I32,
        bq: I32,
        base_q: I64,
        pDk: cute.Pointer,
        pDv: cute.Pointer,
        N: I32,
        HD: I32,
        CAPT: I32,
        sQr: I32,
        ztile: I32,
    ):
        H = self.hdc
        WM, NSQ, NSK = self._red_cfg()
        NBT = self.nbt
        mma_n = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                BF16,
                F32,
                (DHD, CT, 16),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
        )
        aL = sm100_utils.make_smem_layout_a(mma_n, (DHD, CT, RT), BF16, NSK)
        bL = sm100_utils.make_smem_layout_b(mma_n, (DHD, CT, RT), BF16, NSK * NBT * WM)
        offb = (cute.cosize(aL.outer) * 2 + 1023) // 1024 * 1024
        assert offb + cute.cosize(bL.outer) * 2 <= RED_SMEM  # noqa: S101
        sA = cute.make_tensor(cute.recast_ptr(buf, aL.inner, dtype=BF16), aL.outer)
        sB = cute.make_tensor(cute.recast_ptr(buf + offb, bL.inner, dtype=BF16), bL.outer)
        bLw = cute.make_layout(
            (((CT, NBT), 16), 1, RT // 16, NSK * WM),
            stride=(((1, RT * CT), CT), 0, 16 * CT, NBT * RT * CT),
        )
        sBw = cute.make_tensor(cute.recast_ptr(buf + offb, bL.inner, dtype=BF16), bLw)
        tCrA = mma.make_fragment_A(sA)
        tCrB = mma.make_fragment_B(sBw)
        thr = mma_n.get_slice(0)
        tAcc = cutlass.utils.TmemBufferPool(tmem_ptr, NBT * CT).allocate_tensor(
            mma.make_fragment_C(mma.partition_shape_C((DHD, NBT * CT))).layout, F32
        )
        NKB = cute.size(tCrA, mode=[2])
        tCrAn = mma_n.make_fragment_A(sA)
        tCrBn = mma_n.make_fragment_B(sB)
        tAccn = cutlass.utils.TmemBufferPool(tmem_ptr, NBT * CT).allocate_tensor(
            mma_n.make_fragment_C(mma_n.partition_shape_C((DHD, CT, NBT))).layout, F32
        )
        TR = (N + RT - 1) // RT
        jb = blk // 2
        which = blk - jb * 2
        c0 = jb * NBT
        tv = cute.make_rmem_tensor(cute.make_layout(NBT), I32)
        tv.fill(-1)
        if tidx < TR:
            lo_ = gRp[tidx]
            end = gRp[tidx + 1]
            hi_ = end
            while lo_ < hi_:
                mid = (lo_ + hi_) // 2
                if gCols[mid] < c0:
                    lo_ = mid + 1
                else:
                    hi_ = mid
            pos = lo_
            for c in cutlass.range_constexpr(NBT):
                if pos < end:
                    if gCols[pos] == c0 + c:
                        tv[c] = pos
                        pos = pos + 1
        valid = tv[0] >= 0
        for c in cutlass.range_constexpr(1, NBT):
            valid = valid | (tv[c] >= 0)
        bal = cute.arch.vote_ballot_sync(valid)
        pm = I32(0)
        for c in cutlass.range_constexpr(NBT):
            if cute.arch.vote_ballot_sync(tv[c] >= 0) != 0:
                pm = pm | (1 << c)
        mypos = cute.arch.popc(bal & ((I32(1) << lane) - 1))
        npres = I32(0)
        for c in cutlass.range_constexpr(NBT):
            npres = npres + cute.arch.popc(cute.arch.vote_ballot_sync(tv[c] >= 0))
        if lane == 0:
            sWC[warp_i] = cute.arch.popc(bal)
            sWM[warp_i] = pm
            sWC[8 + warp_i] = npres
        cute.arch.barrier()
        base = I32(0)
        cnt = I32(0)
        pres = I32(0)
        ptot = I32(0)
        for w in cutlass.range_constexpr(NTHR // 32):
            cw = sWC[w]
            if w < warp_i:
                base = base + cw
            cnt = cnt + cw
            pres = pres | sWM[w]
            ptot = ptot + sWC[8 + w]
        wide = 2 * ptot >= cnt * NBT
        if valid:
            sL[base + mypos] = tidx
            for c in cutlass.range_constexpr(NBT):
                sT[base + mypos, c] = tv[c]
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        if warp_i == 0:
            for n in cutlass.range(cnt):
                s = n % NSK
                if n >= NSK:
                    cute.arch.mbarrier_wait(empty + s, ((n // NSK) - 1) % 2)
                ii = sL[n]
                if which == 0:
                    gA = cute.local_tile(tma_q.tma_tensor, (DHD, RT), (0, ii, bq))
                    tsA, tgA = cpasync.tma_partition(
                        tma_q.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(thr.partition_A(gA), 0, 3),
                    )
                    cute.copy(tma_q.atom, tgA, tsA[None, s], tma_bar_ptr=full + s)
                else:
                    gA2 = cute.local_tile(tma_do.tma_tensor, (DHD, RT), (0, ii, bq))
                    tsA2, tgA2 = cpasync.tma_partition(
                        tma_do.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(thr.partition_A(gA2), 0, 3),
                    )
                    cute.copy(tma_do.atom, tgA2, tsA2[None, s], tma_bar_ptr=full + s)
                nb = I32(0)
                for c in cutlass.range_constexpr(NBT):
                    tt = sT[n, c]
                    if wide | (tt >= 0):
                        nb = nb + 1
                        widx = ztile
                        if tt >= 0:
                            widx = ((lp * CAPT + tt) * H + h) * WM
                        for lo in cutlass.range_constexpr(WM):
                            wl = widx
                            if tt >= 0:
                                wl = widx + lo
                            sl = (s * WM + lo) * NBT + c
                            if which == 0:
                                gB = cute.local_tile(tma_x.tma_tensor, (CT, RT), (0, 0, wl))
                                tsB, tgB = cpasync.tma_partition(
                                    tma_x.atom,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sB, 0, 3),
                                    cute.group_modes(thr.partition_B(gB), 0, 3),
                                )
                                cute.copy(tma_x.atom, tgB, tsB[None, sl], tma_bar_ptr=full + s)
                            else:
                                gB2 = cute.local_tile(tma_p.tma_tensor, (CT, RT), (0, 0, wl))
                                tsB2, tgB2 = cpasync.tma_partition(
                                    tma_p.atom,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sB, 0, 3),
                                    cute.group_modes(thr.partition_B(gB2), 0, 3),
                                )
                                cute.copy(tma_p.atom, tgB2, tsB2[None, sl], tma_bar_ptr=full + s)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + s, (RT * DHD + nb * WM * CT * RT) * 2
                    )
        elif warp_i == 1:
            started = cute.make_rmem_tensor(cute.make_layout(NBT), I32)
            started.fill(0)
            for n in cutlass.range(cnt):
                s = n % NSK
                cute.arch.mbarrier_wait(full + s, (n // NSK) % 2)
                if wide:
                    acc0 = n > 0
                    for k in cutlass.range_constexpr(NKB):
                        for lo in cutlass.range_constexpr(WM):
                            if cutlass.const_expr(k == 0 and lo == 0):
                                mma.set(tcgen05.Field.ACCUMULATE, acc0)
                            else:
                                mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                mma,
                                tAcc,
                                tCrA[None, None, k, s],
                                tCrB[None, None, k, s * WM + lo],
                                tAcc,
                            )
                else:
                    for c in cutlass.range_constexpr(NBT):
                        tt = sT[n, c]
                        if tt >= 0:
                            accc = started[c] != 0
                            for k in cutlass.range_constexpr(NKB):
                                for lo in cutlass.range_constexpr(WM):
                                    if cutlass.const_expr(k == 0 and lo == 0):
                                        mma_n.set(tcgen05.Field.ACCUMULATE, accc)
                                    else:
                                        mma_n.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        mma_n,
                                        tAccn[None, None, None, c],
                                        tCrAn[None, None, k, s],
                                        tCrBn[None, None, k, (s * WM + lo) * NBT + c],
                                        tAccn[None, None, None, c],
                                    )
                            started[c] = 1
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
            with cute.arch.elect_one():
                tcgen05.commit(accb)
        if cnt > 0:
            cute.arch.mbarrier_wait(accb, 0)
        epi = ((DHD, CT),)
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), F32)
        tAcc_e = cute.zipped_divide(tAcc, epi)
        tld = tcgen05.make_tmem_copy(ld_atom, tAcc_e[None, 0])
        thr_ld = tld.get_slice(tidx % 128)
        tSrc = thr_ld.partition_S(tAcc_e)
        tDc = thr_ld.partition_D(
            cute.zipped_divide(
                mma.get_slice(0).partition_C(cute.make_identity_tensor((DHD, NBT * CT))), epi
            )
        )
        r32 = cute.make_rmem_tensor(tDc[None, None, 0].shape, F32)
        dh = (warp_i % 4) * 32 + lane
        pO_ = pDk
        if which == 1:
            pO_ = pDv
        sOut = cute.make_tensor(
            cute.recast_ptr(buf, dtype=BF16), cute.make_layout((NBT * CT, DHD), stride=(DHD, 1))
        )
        for c in cutlass.range_constexpr(NBT):
            if c // (NBT // 2) == warp_i // 4:
                if (pres & (1 << c)) != 0:
                    cute.copy(tld, tSrc[None, None, c], r32)
                else:
                    r32.fill(0.0)
                for k in cutlass.range_constexpr(CT):
                    sOut[c * CT + k, dh] = r32[k].to(BF16)
        cute.arch.barrier()
        rv8 = cute.make_rmem_tensor(cute.make_layout(8), BF16)
        for it in cutlass.range_constexpr(NBT * CT * (DHD // 8) // NTHR):
            v = it * NTHR + tidx
            col = v // (DHD // 8)
            ch = v - col * (DHD // 8)
            gcol = c0 * CT + col
            if gcol < N:
                cute.autovec_copy(
                    cute.make_tensor(sOut.iterator + (col * DHD + ch * 8), cute.make_layout(8)), rv8
                )
                cute.autovec_copy(
                    rv8,
                    cute.make_tensor(
                        _aptr(pO_, base_q + I64(gcol) * I64(sQr) + I64(ch * 8), BF16, 16),
                        cute.make_layout(8),
                    ),
                )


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


def _workspace(dev, nlp, capt, hd, n, use_lo):
    wm = 2 if use_lo else 1
    m = nlp * capt * hd * wm * RT * CT + RT * CT
    wp = _grow("wp", m, torch.bfloat16, dev, zero_tail=RT * CT)
    wx = _grow("wx", m, torch.bfloat16, dev, zero_tail=RT * CT)
    return (
        wp[wp.numel() - m :],
        wx[wx.numel() - m :],
        _head("d", nlp * hd * n, torch.float32, dev),
        _head("rowmap", nlp * capt, torch.int32, dev),
    )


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
    use_lo = q.stride(3) != DHD
    wp, wx, dbuf, rowmap = _workspace(dev, nlp, capt, hd, n, use_lo)
    if not (n > SPLIT_N):
        raise AssertionError
    nsm = _num_sms()
    ntiles_max = ((n + RT - 1) // RT) * ((n + CT - 1) // CT)
    pair_cap = nsm
    nblk_pair = max(1, min(ntiles_max, pair_cap))
    nblk_zero = nsm
    nct = 2
    rb = 64 if hd >= 8 else 32
    key = ("bwd", nct, use_lo, rb, hd)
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
        fn = cute.compile(PeriodicBwd(nct=nct, use_lo=use_lo, rb=rb, hdc=hd), *args)
        _COMPILED[key] = fn
    fn(*args)
