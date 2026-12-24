# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum

DH = 128
P_QKV, P_ODV, P_GU, P_DOWN = 0, 1, 2, 3
TT = 5
BK = 64
EPI_WARPS = 8
MMA_WARP = 8
TMA_WARP = 9
THREADS = 32 * (EPI_WARPS + 2)
SMEM_BUDGET = 227 * 1024
SMEM_MISC = 3072
STG_ROW = 128
LBASE = 1 << 20


class MidGemm:
    def __init__(
        self,
        phase,
        bn,
        stages,
        scatter=False,
        save=False,
        nbuf=1,
        tsplit=False,
        dsave=False,
        split4=False,
        split8=False,
        zstg=False,
        single=False,
        ta=0,
        nperm=False,
        pdl=False,
        l2p=False,
        gw=0,
        gt=0,
        tanh_gu=False,
        tafull=False,
        tsingle=False,
        zdead=False,
    ):
        self.pdl = pdl
        self.zdead = zdead and scatter and phase == P_QKV
        self.gw = gw
        self.gt = gt
        self.l2p = l2p
        self.nperm = nperm and phase == P_QKV and bn == 256
        self.dsave = dsave and save
        self.ta = ta if (phase == P_QKV and bn == 256 and not zstg) else 0
        self.tafull = tafull and self.ta == 12
        self.tat = (12 if self.tafull else TA12_TAT) if self.ta == 12 else min(self.ta, 8)
        self.tas = self.ta - self.tat
        self.acc_off = 32 * self.tat if self.tafull else 256
        self.th = self.tafull and TA_HALF and stages >= 12 and not tsingle
        self.ilv = self.ta > 0 and save and TA_ILV and (scatter or tsingle)
        self.zstg = zstg and bn == 256 and phase in (P_QKV, P_GU) and (dsave or not save)
        self.dout = self.zstg
        self.single = (
            single
            and phase == P_QKV
            and bn == 256
            and not save
            and not self.zstg
            and not (split4 or split8)
        )
        if bn not in (128, 256):
            raise AssertionError("assertion failed: bn in (128, 256)")
        if not (phase != P_GU or bn == 256):
            raise AssertionError("assertion failed: phase != P_GU or bn == 256")
        self.phase = phase
        self.tanh_gu = tanh_gu and phase == P_GU
        self.bn = bn
        self.stages = stages
        self.scatter = scatter
        self.save = save
        self.mma2 = (256, 128 if self.ta else bn, BK)
        self.tsplit = tsplit and bn == 256 and phase != P_ODV
        self.ss_n = 2 * 2 * 128 if bn == 128 else (256 if (self.tsplit and phase == P_QKV) else 4)
        self.split8 = split8 and self.tsplit and phase == P_QKV
        self.split4 = (
            split4
            and not self.split8
            and self.tsplit
            and (phase == P_QKV or (phase == P_GU and (not save or GU_SAVE_SPLIT4)))
        )
        self.sf = 8 if self.split8 else (4 if self.split4 else 2)
        self.mma2h = (256, bn // self.sf, BK)
        self.cpw = bn // 2
        self.tt = TT if phase == P_ODV else 0
        self.nbuf = nbuf
        self.stg_bytes = (
            0 if self.zstg else max(EPI_WARPS * nbuf * 32 * STG_ROW, self.tt * 128 * BK * 2)
        )
        self.stage_bytes = (128 + (0 if self.ta else bn // 2)) * BK * 2
        self.rbox = stages * self.stage_bytes // 4096
        self.rb = self.rbox // EPI_WARPS
        need = 2 + (4 if save else 0) if phase == P_QKV else 1 + (2 if save else 0)
        self.rdrain = phase in (P_QKV, P_GU) and self.rb >= need
        if not (self.rdrain or not self.zstg):
            raise AssertionError("assertion failed: self.rdrain or not self.zstg")

    @cute.jit
    def tile_coords(self, tt, tiles_m, tiles_n, grp_m):
        gsz = grp_m * tiles_n
        g = tt // gsz
        r = tt - g * gsz
        m0 = g * grp_m
        gm = cutlass.min(grp_m, tiles_m - m0)
        nt = r // gm
        mt = m0 + r - nt * gm
        return mt, nt

    @cute.jit
    def coords(self, tt, tiles_m, tiles_n, grp_m, hq):
        mt, nl = self.tile_coords(tt, tiles_m, tiles_n, grp_m)
        nt = nl
        if cutlass.const_expr(self.nperm):
            if nl >= hq // 2:
                if nl < hq:
                    nt = nl + self.gt
            if nl >= hq:
                if nl < hq + self.gt:
                    nt = nl - hq // 2
        return mt, nt

    @cute.jit
    def hmap(self, j, hq, nb):
        hb = j
        if cutlass.const_expr(self.ilv):
            gb = self.gw // DH
            pr = j // 2
            w = j - 2 * pr
            lo = (pr * hq) // (nb // 2)
            si = 2 * (pr - lo) + w
            hb = si + 2 * hq
            if si < gb:
                hb = si + hq
            if ((pr + 1) * hq) // (nb // 2) > lo:
                hb = 2 * lo + w
                if hb >= hq:
                    hb = hb + gb
        return hb

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        mS: cute.Tensor,
        mA2: cute.Tensor,
        mW2: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        ncl: cutlass.Int32,
        grp_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            bf16,
            bf16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.TWO,
            self.mma2[:2],
        )
        tiled_mma_s = tiled_mma
        if cutlass.const_expr(self.ta > 0):
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                bf16,
                bf16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.TWO,
                self.mma2[:2],
                tcgen05.OperandSource.TMEM,
            )
        tiled_mma_e = sm100_utils.make_trivial_tiled_mma(
            bf16,
            bf16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            (128, self.bn),
        )
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma_s, self.mma2, bf16, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma2, bf16, 2 * self.stages if self.ta else self.stages
        )
        a_tl = a_layout
        if cutlass.const_expr(self.ta > 0):
            a_tl = sm100_utils.make_smem_layout_a(tiled_mma, self.mma2, bf16, self.tat)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        clv = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_one, self.mma2, tiled_mma_s, clv.shape
        )
        tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mW, b_one, self.mma2, tiled_mma, clv.shape
        )
        tx = (cute.size_in_bytes(bf16, a_one) + cute.size_in_bytes(bf16, b_one)) * 2
        if cutlass.const_expr(self.ta > 0):
            tx = cute.size_in_bytes(bf16, a_one) * 2
        tiled_mma_h = tiled_mma
        b_layout_h = b_layout
        tma_wh = tma_w
        tma_wh_t = tma_w_t
        tx_h = tx
        if cutlass.const_expr(self.tsplit):
            tiled_mma_h = sm100_utils.make_trivial_tiled_mma(
                bf16,
                bf16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.TWO,
                self.mma2h[:2],
            )
            b_layout_h = sm100_utils.make_smem_layout_b(
                tiled_mma_h, self.mma2h, bf16, self.sf * self.stages
            )
            b_one_h = cute.slice_(b_layout_h, (None, None, None, 0))
            mWh = mW
            if cutlass.const_expr(self.phase == P_GU):
                kk_ = cute.size(mW, mode=[1])
                nn_ = cute.size(mW, mode=[0])
                hw = 128 // self.sf
                mWh = cute.make_tensor(
                    mW.iterator,
                    cute.make_layout(
                        ((hw, 2, self.sf, nn_ // 256), kk_),
                        stride=((kk_, 128 * kk_, hw * kk_, 256 * kk_), 1),
                    ),
                )
            tma_wh, tma_wh_t = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mWh, b_one_h, self.mma2h, tiled_mma_h, clv.shape
            )
            tx_h = (cute.size_in_bytes(bf16, a_one) + cute.size_in_bytes(bf16, b_one_h)) * 2
        if cutlass.const_expr(self.th):
            tiled_mma_h = sm100_utils.make_trivial_tiled_mma(
                bf16,
                bf16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.TWO,
                (256, 64),
                tcgen05.OperandSource.TMEM,
            )
            b_layout_h = sm100_utils.make_smem_layout_b(
                tiled_mma_h, (256, 64, BK), bf16, 4 * self.stages
            )
            b_one_h = cute.slice_(b_layout_h, (None, None, None, 0))
            b_op_h = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma_h.thr_id)
            tma_wh, tma_wh_t = cute.nvgpu.make_tiled_tma_atom_B(
                b_op_h, mW, b_one_h, (256, 64, BK), tiled_mma_h, clv.shape
            )
            a_tl = sm100_utils.make_smem_layout_a(tiled_mma_h, (256, 64, BK), bf16, self.tat)
        tma_w2 = tma_w
        tma_w2_t = tma_w_t
        t_layout = a_layout
        y32 = self.phase == P_ODV or self.phase == P_DOWN
        ydt = cutlass.Float32 if y32 else bf16
        epi_y = sm100_utils.make_smem_layout_epi(
            ydt,
            LayoutEnum.ROW_MAJOR,
            (32, STG_ROW * 8 // ydt.width),
            self.rbox + EPI_WARPS * self.nbuf,
        )
        tma_y, tma_y_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mY,
            cute.select(epi_y, mode=[0, 1]),
            (32, STG_ROW * 8 // ydt.width),
        )
        epi_s = epi_y
        tma_s = tma_y
        tma_s_t = tma_y_t
        if cutlass.const_expr(self.save):
            sdt = cutlass.Float32 if self.phase == P_QKV else bf16
            epi_s = sm100_utils.make_smem_layout_epi(
                sdt,
                LayoutEnum.ROW_MAJOR,
                (32, STG_ROW * 8 // sdt.width),
                self.rbox + EPI_WARPS * self.nbuf,
            )
            tma_s, tma_s_t = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mS,
                cute.select(epi_s, mode=[0, 1]),
                (32, STG_ROW * 8 // sdt.width),
            )
        M = mA.shape[0]
        N = mW.shape[0]
        tiles_m = (M + 255) // 256
        tiles_n = N // self.bn
        if cutlass.const_expr(self.ta > 0):
            tiles_n = N // 128
        T = tiles_n * tiles_m
        self.kernel(
            tiled_mma,
            tiled_mma_e,
            tma_x,
            tma_x_t,
            tma_w,
            tma_w_t,
            mGq,
            mGk,
            mY,
            mS,
            a_layout,
            b_layout,
            hq,
            eps,
            tiles_m,
            tiles_n,
            T,
            clv,
            tx,
            tma_w2,
            tma_w2_t,
            mA2,
            t_layout,
            tma_y,
            tma_y_t,
            epi_y,
            tma_s,
            tma_s_t,
            epi_s,
            grp_m,
            tiled_mma_h,
            b_layout_h,
            tma_wh,
            tma_wh_t,
            tx_h,
            a_tl,
            tiled_mma_s,
        ).launch(
            grid=(2 * cutlass.min(T, ncl), 1, 1),
            block=(THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def zero_dead(
        self,
        mY: cute.Tensor,
        hq: cutlass.Int32,
        cta: cutlass.Int32,
        ncta: cutlass.Int32,
        j: cutlass.Int32,
        nj: cutlass.Int32,
        t: cutlass.Int32,
        NT: cutlass.Constexpr,
    ):
        """Chunk j/nj of this CTA's row share of all three dead-head blocks."""
        bf16 = cutlass.BFloat16
        M = mY.shape[0]
        ldy = mY.shape[1]
        q8 = hq * (DH // 8)
        per = 3 * q8
        rpc = (M + ncta - 1) // ncta
        rs = cutlass.max(cutlass.min(rpc, M - cta * rpc), 0)
        r0 = cta * rpc + (j * rs) // nj
        nr = cta * rpc + ((j + 1) * rs) // nj - r0
        z8 = cute.make_rmem_tensor(cute.make_layout(8), bf16)
        for i in cutlass.range_constexpr(8):
            z8[i] = bf16(0.0)
        total = nr * per
        for idx in cutlass.range(t, total, NT, unroll=1):
            rr = idx // per
            rem = idx - rr * per
            seg = rem // q8
            col8 = q8 + 2 * q8 * seg + (rem - seg * q8)
            if seg > 0:
                col8 = col8 + self.gw // 8
            off = cute.assume((r0 + rr) * ldy + col8 * 8, divby=8)
            cute.autovec_copy(z8, cute.make_tensor(mY.iterator + off, cute.make_layout(8)))

    @cute.jit
    def acquire(self, wid, sc, sv: cutlass.Constexpr = False):
        if cutlass.const_expr(self.dsave and sv):
            return cutlass.Int32(0)
        buf = self.rbox + wid * self.nbuf + sc % self.nbuf
        if cutlass.const_expr(self.rdrain):
            if sc >= LBASE:
                buf = wid * self.rb + (sc - LBASE)
            else:
                cute.arch.cp_async_bulk_wait_group(self.nbuf - 1, read=True)
        else:
            cute.arch.cp_async_bulk_wait_group(self.nbuf - 1, read=True)
        cute.arch.sync_warp()
        return buf

    @cute.jit
    def put(
        self,
        v,
        w32: cutlass.Constexpr,
        npc: cutlass.Constexpr,
        q0: cutlass.Constexpr,
        stg,
        buf,
        lane,
    ):
        dt = cutlass.Float32 if w32 else cutlass.BFloat16
        EPP = 4 if w32 else 8
        EPC = STG_ROW // (16 // EPP)
        sp = cute.recast_ptr(stg, dtype=dt)
        for q in cutlass.range_constexpr(npc):
            off = (buf * 32 + lane) * EPC + (((q0 + q) ^ (lane % 8)) * EPP)
            cute.autovec_copy(
                v[(None, q)],
                cute.make_tensor(sp + cute.assume(off, divby=EPP), cute.make_layout(EPP)),
            )

    @cute.jit
    def putd(
        self,
        v,
        w32: cutlass.Constexpr,
        npc: cutlass.Constexpr,
        q0: cutlass.Constexpr,
        stg,
        buf,
        lane,
        tma,
        bG,
        mbase,
        cblk,
    ):
        if cutlass.const_expr(self.dsave):
            EPP = 4 if w32 else 8
            EPC = STG_ROW // (16 // EPP)
            r = mbase + lane
            if r < tma:
                for q in cutlass.range_constexpr(npc // 2):
                    off = cute.crd2idx((r, cblk * EPC + (q0 + 2 * q) * EPP), bG.layout)
                    cute.autovec_copy(
                        cute.make_tensor(v.iterator + 2 * q * EPP, cute.make_layout(2 * EPP)),
                        cute.make_tensor(
                            bG.iterator + cute.assume(off, divby=2 * EPP), cute.make_layout(2 * EPP)
                        ),
                    )
        else:
            self.put(v, w32, npc, q0, stg, buf, lane)

    @cute.jit
    def stdir(self, v, mY, grow, col):
        for q in cutlass.range_constexpr(2):
            off = cute.crd2idx((grow, col + q * 16), mY.layout)
            cute.autovec_copy(
                cute.make_tensor(v.iterator + q * 16, cute.make_layout(16)),
                cute.make_tensor(mY.iterator + cute.assume(off, divby=16), cute.make_layout(16)),
            )

    @cute.jit
    def push(self, tma, bS, bG, buf, mbase, cblk, sc, sv: cutlass.Constexpr = False):
        if cutlass.const_expr(self.dsave and sv):
            return sc + 1
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cutlass.const_expr(self.l2p):
            cute.copy(
                tma,
                bS[(None, buf)],
                bG[(None, mbase // 32, cblk)],
                cache_policy=cutlass.Int64(EVICT_FIRST),
            )
        else:
            cute.copy(tma, bS[(None, buf)], bG[(None, mbase // 32, cblk)])
        cute.arch.cp_async_bulk_commit_group()
        return sc + 1

    @cute.jit
    def ld32(self, tiled_t2r, tTR_t, tTR_c, ch, rv):
        rc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, cutlass.Float32)
        cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, ch)], rc)
        for e in cutlass.range_constexpr(32):
            rv[e] = rc[e]

    @cute.jit
    def epi_f32(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        rv,
        nt,
        u,
        tb,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        sc,
    ):
        NC = self.cpw // 32
        for cc in cutlass.range_constexpr(NC):
            buf = self.acquire(warp_idx, sc)
            self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
            self.put(rv, True, 8, 0, stg, buf, lane)
            sc = self.push(
                tma_y, bSY, bGY, buf, mbase, (nt * self.bn + u * self.cpw) // 32 + cc, sc
            )
        return sc

    @cute.jit
    def epi_gu(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        nt,
        u,
        tb,
        half_item,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        tma_s,
        bSS,
        bGS,
        sc,
        mY,
        M,
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        gb = 2 * tb
        ub = 4 + 2 * tb
        if half_item:
            ub = cutlass.Int32(2)
        gv = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        uv = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        if cutlass.const_expr(self.save):
            for half in cutlass.range_constexpr(2):
                buf = self.acquire(warp_idx, sc, True)
                for hh in cutlass.range_constexpr(2):
                    self.ld32(
                        tiled_t2r,
                        tTR_t,
                        tTR_c,
                        (gb if cutlass.const_expr(half == 0) else ub) + hh,
                        gv,
                    )
                    rb = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
                    rb.store(gv.load().to(bf16))
                    self.putd(
                        rb,
                        False,
                        4,
                        4 * hh,
                        stg,
                        buf,
                        lane,
                        tma_s,
                        bGS,
                        mbase,
                        nt * 4 + half * 2 + u,
                    )
                sc = self.push(tma_s, bSS, bGS, buf, mbase, nt * 4 + half * 2 + u, sc, True)
        if cutlass.const_expr(self.dout):
            if not half_item:
                grow = mbase + lane
                for hh in cutlass.range_constexpr(2):
                    self.ld32(tiled_t2r, tTR_t, tTR_c, gb + hh, gv)
                    self.ld32(tiled_t2r, tTR_t, tTR_c, ub + hh, uv)
                    o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
                    for e in cutlass.range_constexpr(32):
                        gt = gv[e]
                        if cutlass.const_expr(self.save or self.split4 or self.tanh_gu):
                            o[e] = (
                                (0.5 * gt) * (1.0 + cute.math.tanh(0.5 * gt, fastmath=True)) * uv[e]
                            )
                        else:
                            den = 1.0 + cute.math.exp(-gt, fastmath=True)
                            o[e] = gt * cute.arch.rcp_approx(den) * uv[e]
                    ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
                    ob.store(o.load().to(bf16))
                    if grow < M:
                        self.stdir(ob, mY, grow, (nt * 2 + u) * 64 + hh * 32)
            else:
                sc = self.epi_gu_tma(
                    tiled_t2r,
                    tTR_t,
                    tTR_c,
                    gb,
                    ub,
                    gv,
                    uv,
                    warp_idx,
                    lane,
                    stg,
                    mbase,
                    nt,
                    u,
                    tma_y,
                    bSY,
                    bGY,
                    sc,
                )
            return sc
        return self.epi_gu_tma(
            tiled_t2r,
            tTR_t,
            tTR_c,
            gb,
            ub,
            gv,
            uv,
            warp_idx,
            lane,
            stg,
            mbase,
            nt,
            u,
            tma_y,
            bSY,
            bGY,
            sc,
        )

    @cute.jit
    def epi_gu_tma(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        gb,
        ub,
        gv,
        uv,
        warp_idx,
        lane,
        stg,
        mbase,
        nt,
        u,
        tma_y,
        bSY,
        bGY,
        sc,
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        buf = self.acquire(warp_idx, sc)
        for hh in cutlass.range_constexpr(2):
            self.ld32(tiled_t2r, tTR_t, tTR_c, gb + hh, gv)
            self.ld32(tiled_t2r, tTR_t, tTR_c, ub + hh, uv)
            o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
            for e in cutlass.range_constexpr(32):
                gt = gv[e]
                if cutlass.const_expr(self.save or self.split4 or self.tanh_gu):
                    o[e] = (0.5 * gt) * (1.0 + cute.math.tanh(0.5 * gt, fastmath=True)) * uv[e]
                else:
                    den = 1.0 + cute.math.exp(-gt, fastmath=True)
                    o[e] = gt * cute.arch.rcp_approx(den) * uv[e]
            ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
            ob.store(o.load().to(bf16))
            self.put(ob, False, 4, 4 * hh, stg, buf, lane)
        sc = self.push(tma_y, bSY, bGY, buf, mbase, nt * 2 + u, sc)
        return sc

    @cute.jit
    def epi_gu_half(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        nt,
        u,
        cg,
        quad,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        sc,
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        gv = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        uv = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        self.ld32(tiled_t2r, tTR_t, tTR_c, cg, gv)
        self.ld32(tiled_t2r, tTR_t, tTR_c, 2 + cg, uv)
        o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        for e in cutlass.range_constexpr(32):
            gt = gv[e]
            if cutlass.const_expr(self.split4 or self.tanh_gu):
                o[e] = (0.5 * gt) * (1.0 + cute.math.tanh(0.5 * gt, fastmath=True)) * uv[e]
            else:
                den = 1.0 + cute.math.exp(-gt, fastmath=True)
                o[e] = gt * cute.arch.rcp_approx(den) * uv[e]
        ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
        ob.store(o.load().to(bf16))
        jb = self.rbox + quad
        if cutlass.const_expr(self.rdrain):
            if sc >= LBASE:
                jb = quad * self.rb
            else:
                if cg == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
        else:
            if cg == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        pipeline.NamedBarrier(barrier_id=5, num_threads=32 * EPI_WARPS).arrive_and_wait()
        sp = cute.recast_ptr(stg, dtype=bf16)
        for q in cutlass.range_constexpr(4):
            off = (jb * 32 + lane) * 64 + (((cg * 4 + q) ^ (lane % 8)) * 8)
            cute.autovec_copy(
                ob[(None, q)], cute.make_tensor(sp + cute.assume(off, divby=8), cute.make_layout(8))
            )
        cute.arch.fence_proxy("async.shared", space="cta")
        pipeline.NamedBarrier(barrier_id=6, num_threads=32 * EPI_WARPS).arrive_and_wait()
        if cg == 0:
            sc = self.push(tma_y, bSY, bGY, jb, mbase, nt * 2 + u, sc)
        return sc

    @cute.jit
    def epi_gu_quarter(self, tiled_t2r, tTR_t, tTR_c, nt, u, mbase, lane, mY, M, mS=None):
        gv = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.Float32)
        uv = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.Float32)
        self.ld32(tiled_t2r, tTR_t, tTR_c, 0, gv)
        self.ld32(tiled_t2r, tTR_t, tTR_c, 1, uv)
        o = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.Float32)
        for e in cutlass.range_constexpr(32):
            gt = gv[e]
            o[e] = (0.5 * gt) * (1.0 + cute.math.tanh(0.5 * gt, fastmath=True)) * uv[e]
        ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.BFloat16)
        ob.store(o.load().to(cutlass.BFloat16))
        if mbase + lane < M:
            self.stdir(ob, mY, mbase + lane, nt * 128 + u * 32)
            if cutlass.const_expr(self.save):
                gb16 = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.BFloat16)
                gb16.store(gv.load().to(cutlass.BFloat16))
                ub16 = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.BFloat16)
                ub16.store(uv.load().to(cutlass.BFloat16))
                self.stdir(gb16, mS, mbase + lane, nt * 256 + u * 32)
                self.stdir(ub16, mS, mbase + lane, nt * 256 + 128 + u * 32)

    @cute.jit
    def epi_qkv(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        rv,
        nt,
        u,
        tb,
        hq,
        eps,
        g_smem,
        ss_smem,
        it,
        row,
        cg,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        tma_s,
        bSS,
        bGS,
        sc,
        mY,
        M,
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        BN = self.bn
        CPW = self.cpw
        NC = CPW // 32
        buf = cutlass.Int32(0)
        hb = nt
        gcol = cg * CPW
        if cutlass.const_expr(BN == 256):
            hb = nt * 2 + u
            gcol = 0
        col0 = hb * DH + gcol
        is_q = hb < hq
        is_k = (hb >= hq + self.gw // DH) & (hb < 2 * hq + self.gw // DH)
        goff = 2 * DH
        if is_q:
            goff = 0
        if is_k:
            goff = DH
        scol = col0
        if is_k:
            scol = col0 - self.gw
        rn = cutlass.Float32(1.0)
        if cutlass.const_expr(BN == 256):
            if goff != 2 * DH:
                s8 = cute.make_rmem_tensor(cute.make_layout(8), f32)
                for cc in cutlass.range_constexpr(NC):
                    self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
                    for e in cutlass.range_constexpr(32):
                        if cutlass.const_expr(cc == 0 and e < 8):
                            s8[e] = rv[e] * rv[e]
                        else:
                            s8[e % 8] = s8[e % 8] + rv[e] * rv[e]
                    if cutlass.const_expr(self.save):
                        buf = self.acquire(warp_idx, sc, True)
                        self.putd(
                            rv, True, 8, 0, stg, buf, lane, tma_s, bGS, mbase, scol // 32 + cc
                        )
                        sc = self.push(tma_s, bSS, bGS, buf, mbase, scol // 32 + cc, sc, True)
                ss = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]))
                rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
        else:
            s8 = cute.make_rmem_tensor(cute.make_layout(8), f32)
            for cc in cutlass.range_constexpr(NC):
                self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
                for e in cutlass.range_constexpr(32):
                    if cutlass.const_expr(cc == 0 and e < 8):
                        s8[e] = rv[e] * rv[e]
                    else:
                        s8[e % 8] = s8[e % 8] + rv[e] * rv[e]
                if cutlass.const_expr(self.save):
                    if is_q | is_k:
                        buf = self.acquire(warp_idx, sc, True)
                        self.putd(
                            rv, True, 8, 0, stg, buf, lane, tma_s, bGS, mbase, scol // 32 + cc
                        )
                        sc = self.push(tma_s, bSS, bGS, buf, mbase, scol // 32 + cc, sc, True)
            ss = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]))
            sp = cute.make_tensor(ss_smem + (it % 2) * 256, cute.make_layout(256))
            sp[cg * 128 + row] = ss
            pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS).arrive_and_wait()
            ss = sp[row] + sp[128 + row]
            rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
            if goff == 2 * DH:
                rn = cutlass.Float32(1.0)
        dcol = col0
        if cutlass.const_expr(self.scatter):
            qd = hq * DH
            if hb >= hq:
                dcol = dcol + qd
            if hb >= 2 * hq + self.gw // DH:
                dcol = dcol + qd
            if hb >= 3 * hq + self.gw // DH:
                dcol = dcol + qd
        if cutlass.const_expr(self.dout):
            grow = mbase + lane
            for cc in cutlass.range_constexpr(NC):
                self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
                o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
                if goff == 2 * DH:
                    for e in cutlass.range_constexpr(32):
                        o[e] = rv[e]
                else:
                    g = cute.make_rmem_tensor(cute.make_layout(32), f32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            g_smem + cute.assume(goff + gcol + cc * 32, divby=32),
                            cute.make_layout(32),
                        ),
                        g,
                    )
                    for e in cutlass.range_constexpr(32):
                        o[e] = (rv[e] * rn) * g[e]
                ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
                ob.store(o.load().to(bf16))
                if grow < M:
                    self.stdir(ob, mY, grow, dcol + cc * 32)
            return sc
        for c2 in cutlass.range_constexpr(NC // 2):
            buf = self.acquire(warp_idx, sc)
            for hh in cutlass.range_constexpr(2):
                cc = 2 * c2 + hh
                self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
                o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
                if cutlass.const_expr(BN == 256):
                    if goff == 2 * DH:
                        for e in cutlass.range_constexpr(32):
                            o[e] = rv[e]
                    else:
                        g = cute.make_rmem_tensor(cute.make_layout(32), f32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                g_smem + cute.assume(goff + gcol + cc * 32, divby=32),
                                cute.make_layout(32),
                            ),
                            g,
                        )
                        for e in cutlass.range_constexpr(32):
                            o[e] = (rv[e] * rn) * g[e]
                else:
                    g = cute.make_rmem_tensor(cute.make_layout(32), f32)
                    cute.autovec_copy(
                        cute.make_tensor(
                            g_smem + cute.assume(goff + gcol + cc * 32, divby=32),
                            cute.make_layout(32),
                        ),
                        g,
                    )
                    for e in cutlass.range_constexpr(32):
                        o[e] = (rv[e] * rn) * g[e]
                ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
                ob.store(o.load().to(bf16))
                self.put(ob, False, 4, 4 * hh, stg, buf, lane)
            sc = self.push(tma_y, bSY, bGY, buf, mbase, dcol // 64 + c2, sc)
        return sc

    @cute.jit
    def ld_all(self, tiled_t2r, tTR_t, tTR_c, c0, c1, ra):
        for s in cutlass.range_constexpr(cute.size(ra) // 32):
            ch = c0 + s
            if cutlass.const_expr(s >= 2):
                ch = c1 + s - 2
            rc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, cutlass.Float32)
            cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, ch)], rc)
            for e in cutlass.range_constexpr(32):
                ra[s * 32 + e] = rc[e]

    @cute.jit
    def epi_qkv_single(
        self,
        ra,
        nt,
        u,
        hq,
        eps,
        g_smem,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        sc,
        pS=None,
        bSS=None,
        bGS=None,
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        hb = nt * 2 + u
        col0 = hb * DH
        goff = 2 * DH
        if hb < hq:
            goff = 0
        if (hb >= hq + self.gw // DH) & (hb < 2 * hq + self.gw // DH):
            goff = DH
        if cutlass.const_expr(self.save):
            if goff != 2 * DH:
                scol = col0
                if goff == DH:
                    scol = col0 - self.gw
                rv = cute.make_rmem_tensor(cute.make_layout((4, 8)), f32)
                for cc in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(32):
                        rv[e] = ra[cc * 32 + e]
                    buf = self.acquire(warp_idx, sc, True)
                    self.putd(rv, True, 8, 0, stg, buf, lane, pS, bGS, mbase, scol // 32 + cc)
                    sc = self.push(pS, bSS, bGS, buf, mbase, scol // 32 + cc, sc, True)
        s8 = cute.make_rmem_tensor(cute.make_layout(8), f32)
        for cc in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(32):
                x = ra[cc * 32 + e]
                if cutlass.const_expr(cc == 0 and e < 8):
                    s8[e] = x * x
                else:
                    s8[e % 8] = s8[e % 8] + x * x
        ss = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]))
        rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
        if goff == 2 * DH:
            rn = cutlass.Float32(1.0)
        dcol = col0
        if cutlass.const_expr(self.scatter):
            qd = hq * DH
            if hb >= hq:
                dcol = dcol + qd
            if hb >= 2 * hq + self.gw // DH:
                dcol = dcol + qd
            if hb >= 3 * hq + self.gw // DH:
                dcol = dcol + qd
        for c2 in cutlass.range_constexpr(2):
            buf = self.acquire(warp_idx, sc)
            for hh in cutlass.range_constexpr(2):
                cc = 2 * c2 + hh
                g = cute.make_rmem_tensor(cute.make_layout(32), f32)
                cute.autovec_copy(
                    cute.make_tensor(
                        g_smem + cute.assume(goff + cc * 32, divby=32), cute.make_layout(32)
                    ),
                    g,
                )
                o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
                for e in cutlass.range_constexpr(32):
                    o[e] = (ra[cc * 32 + e] * rn) * g[e]
                ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
                ob.store(o.load().to(bf16))
                self.put(ob, False, 4, 4 * hh, stg, buf, lane)
            sc = self.push(tma_y, bSY, bGY, buf, mbase, dcol // 64 + c2, sc)
        return sc

    @cute.jit
    def epi_qkv_half(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        rv,
        nt,
        u,
        hq,
        eps,
        g_smem,
        ss_smem,
        row,
        cg,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        tma_s,
        bSS,
        bGS,
        sc,
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        hb = nt * 2 + u
        gcol = cg * 64
        col0 = hb * DH + gcol
        is_q = hb < hq
        is_k = (hb >= hq + self.gw // DH) & (hb < 2 * hq + self.gw // DH)
        goff = 2 * DH
        if is_q:
            goff = 0
        if is_k:
            goff = DH
        scol = col0
        if is_k:
            scol = col0 - self.gw
        s8 = cute.make_rmem_tensor(cute.make_layout(8), f32)
        for cc in cutlass.range_constexpr(2):
            self.ld32(tiled_t2r, tTR_t, tTR_c, cg * 2 + cc, rv)
            for e in cutlass.range_constexpr(32):
                if cutlass.const_expr(cc == 0 and e < 8):
                    s8[e] = rv[e] * rv[e]
                else:
                    s8[e % 8] = s8[e % 8] + rv[e] * rv[e]
            if cutlass.const_expr(self.save):
                if is_q | is_k:
                    buf = self.acquire(warp_idx, sc, True)
                    self.putd(rv, True, 8, 0, stg, buf, lane, tma_s, bGS, mbase, scol // 32 + cc)
                    sc = self.push(tma_s, bSS, bGS, buf, mbase, scol // 32 + cc, sc, True)
        ss = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]))
        sp = cute.make_tensor(ss_smem, cute.make_layout(256))
        sp[cg * 128 + row] = ss
        pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS).arrive_and_wait()
        ss = sp[row] + sp[128 + row]
        rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
        if goff == 2 * DH:
            rn = cutlass.Float32(1.0)
        dcol = col0
        if cutlass.const_expr(self.scatter):
            qd = hq * DH
            if hb >= hq:
                dcol = dcol + qd
            if hb >= 2 * hq + self.gw // DH:
                dcol = dcol + qd
            if hb >= 3 * hq + self.gw // DH:
                dcol = dcol + qd
        buf = self.acquire(warp_idx, sc)
        for hh in cutlass.range_constexpr(2):
            self.ld32(tiled_t2r, tTR_t, tTR_c, cg * 2 + hh, rv)
            g = cute.make_rmem_tensor(cute.make_layout(32), f32)
            cute.autovec_copy(
                cute.make_tensor(
                    g_smem + cute.assume(goff + gcol + hh * 32, divby=32), cute.make_layout(32)
                ),
                g,
            )
            o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
            for e in cutlass.range_constexpr(32):
                o[e] = (rv[e] * rn) * g[e]
            ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
            ob.store(o.load().to(bf16))
            self.put(ob, False, 4, 4 * hh, stg, buf, lane)
        sc = self.push(tma_y, bSY, bGY, buf, mbase, dcol // 64, sc)
        return sc

    @cute.jit
    def epi_qkv_quarter(
        self,
        tiled_t2r,
        tTR_t,
        tTR_c,
        rv,
        nt,
        u,
        hq,
        warp_idx,
        lane,
        stg,
        mbase,
        tma_y,
        bSY,
        bGY,
        sc,
    ):
        hb = nt * 2 + u // 2
        dcol = hb * DH + (u % 2) * 64
        if cutlass.const_expr(self.scatter):
            qd = hq * DH
            if hb >= hq:
                dcol = dcol + qd
            if hb >= 2 * hq + self.gw // DH:
                dcol = dcol + qd
            if hb >= 3 * hq + self.gw // DH:
                dcol = dcol + qd
        buf = self.acquire(warp_idx, sc)
        for hh in cutlass.range_constexpr(2):
            self.ld32(tiled_t2r, tTR_t, tTR_c, hh, rv)
            ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.BFloat16)
            ob.store(rv.load().to(cutlass.BFloat16))
            self.put(ob, False, 4, 4 * hh, stg, buf, lane)
        return self.push(tma_y, bSY, bGY, buf, mbase, dcol // 64, sc)

    @cute.jit
    def epi_qkv_eighth(self, tiled_t2r, tTR_t, tTR_c, rv, nt, u, hq, lane, mbase, mY, M):
        hb = nt * 2 + u // 4
        dcol = hb * DH + (u % 4) * 32
        if cutlass.const_expr(self.scatter):
            qd = hq * DH
            if hb >= hq:
                dcol = dcol + qd
            if hb >= 2 * hq + self.gw // DH:
                dcol = dcol + qd
            if hb >= 3 * hq + self.gw // DH:
                dcol = dcol + qd
        self.ld32(tiled_t2r, tTR_t, tTR_c, 0, rv)
        ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.BFloat16)
        ob.store(rv.load().to(cutlass.BFloat16))
        grow = mbase + lane
        if grow < M:
            self.stdir(ob, mY, grow, dcol)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_e: cute.TiledMma,
        tma_x: cute.CopyAtom,
        mX_t: cute.Tensor,
        tma_w: cute.CopyAtom,
        mW_t: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        mS: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        tiles_m: cutlass.Int32,
        tiles_n: cutlass.Int32,
        T: cutlass.Int32,
        clv: cute.Layout,
        tx: cutlass.Constexpr,
        tma_w2: cute.CopyAtom,
        mW2_t: cute.Tensor,
        mA2: cute.Tensor,
        t_layout: cute.ComposedLayout,
        tma_y: cute.CopyAtom,
        mY_t: cute.Tensor,
        epi_y: cute.ComposedLayout,
        tma_s: cute.CopyAtom,
        mS_t: cute.Tensor,
        epi_s: cute.ComposedLayout,
        grp_m: cutlass.Int32,
        tiled_mma_h: cute.TiledMma,
        b_layout_h: cute.ComposedLayout,
        tma_wh: cute.CopyAtom,
        mWh_t: cute.Tensor,
        tx_h: cutlass.Constexpr,
        a_tl: cute.ComposedLayout,
        tiled_mma_s: cute.TiledMma,
    ):
        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        BN = self.bn
        CPW = self.cpw
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        rank = bidx % 2
        is_leader = rank == 0
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        bic = clv.get_flat_coord(cta_rank)
        c = bidx // 2
        ncl = gdim // 2
        wpol = cutlass.Int64(EVICT_LAST) if self.l2p else None
        if warp_idx == TMA_WARP:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 8 if self.th else 4]
            tail_full: cutlass.Int64
            a_done: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32
            gains: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 3 * DH if self.phase == P_QKV else 4], 16
            ]
            ssum: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.ss_n], 16]

        smem = utils.SmemAllocator()
        storage = smem.allocate(Storage)
        a_bytes = cute.cosize(a_layout.outer) * 2
        b_bytes = cute.cosize(b_layout.outer) * 2
        region = smem.allocate(a_bytes if self.ta else a_bytes + b_bytes, byte_alignment=1024)
        sA = cute.make_tensor(cute.recast_ptr(region, a_layout.inner, dtype=bf16), a_layout.outer)
        sB = cute.make_tensor(
            cute.recast_ptr(region + (0 if self.ta else a_bytes), b_layout.inner, dtype=bf16),
            b_layout.outer,
        )
        _stg_region = region
        if cutlass.const_expr(self.stg_bytes > 0):
            _stg_region = smem.allocate(self.stg_bytes, byte_alignment=1024)
        g_smem = storage.gains.data_ptr()
        ss_smem = storage.ssum.data_ptr()
        _tail_full = storage.tail_full.ptr
        _sT = sA
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            tx_count=tx,
            cta_layout_vmnk=clv,
            enable_multicast_signaling=True,
            defer_sync=True,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=4 if self.th else 2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 32 * (4 if self.ta else EPI_WARPS) * 2
            ),
            cta_layout_vmnk=clv,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=1, num_threads=32 * (EPI_WARPS + 1)
            ),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        a_done = storage.a_done.ptr
        if cutlass.const_expr(self.ta > 0):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(a_done, 1)
        pipeline.pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)
        gX = cute.local_tile(mX_t, cute.slice_(self.mma2, (None, 0, None)), (None, None))
        gW = cute.local_tile(mW_t, cute.slice_(self.mma2, (0, None, None)), (None, None))
        thr_mma = tiled_mma.get_slice(rank)
        tCgX = tiled_mma_s.get_slice(rank).partition_A(gX)
        tCgW = thr_mma.partition_B(gW)
        a_cta_layout = cute.make_layout(cute.slice_(clv, (0, 0, None, 0)).shape)
        tXsX, tXgX = cpasync.tma_partition(
            tma_x, bic[2], a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgX, 0, 3)
        )
        b_cta_layout = cute.make_layout(cute.slice_(clv, (0, None, 0, 0)).shape)
        tWsW, tWgW = cpasync.tma_partition(
            tma_w, bic[1], b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgW, 0, 3)
        )
        a_mask = cpasync.create_tma_multicast_mask(clv, bic, mcast_mode=2)
        b_mask = cpasync.create_tma_multicast_mask(clv, bic, mcast_mode=1)
        tCrA = _tCrA_dummy = None
        if cutlass.const_expr(self.ta == 0):
            tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrAs = tCrA
        tCrBs = tCrB
        if cutlass.const_expr(self.tas > 0):
            tCrAs = tiled_mma_s.make_fragment_A(sA)
            tCrBs = tiled_mma_s.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma2[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tW2gW2 = tWgW
        _tCrT = tCrA
        tWsWh = tWsW
        tWgWh = tWgW
        tCrAh = tCrA
        tCrBh = tCrB
        acc_h_fake = tCtAcc_fake
        if cutlass.const_expr(self.tsplit):
            sBh = cute.make_tensor(
                cute.recast_ptr(region + a_bytes, b_layout_h.inner, dtype=bf16), b_layout_h.outer
            )
            gWh = cute.local_tile(mWh_t, cute.slice_(self.mma2h, (0, None, None)), (None, None))
            tCgWh = tiled_mma_h.get_slice(rank).partition_B(gWh)
            tWsWh, tWgWh = cpasync.tma_partition(
                tma_wh,
                bic[1],
                b_cta_layout,
                cute.group_modes(sBh, 0, 3),
                cute.group_modes(tCgWh, 0, 3),
            )
            tCrAh = tiled_mma_h.make_fragment_A(sA)
            tCrBh = tiled_mma_h.make_fragment_B(sBh)
            acc_h_fake = tiled_mma_h.make_fragment_C(tiled_mma_h.partition_shape_C(self.mma2h[:2]))
        if cutlass.const_expr(self.th):
            sBh = cute.make_tensor(
                cute.recast_ptr(region, b_layout_h.inner, dtype=bf16), b_layout_h.outer
            )
            gWh = cute.local_tile(mWh_t, (64, BK), (None, None))
            tCgWh = tiled_mma_h.get_slice(rank).partition_B(gWh)
            tWsWh, tWgWh = cpasync.tma_partition(
                tma_wh,
                bic[1],
                b_cta_layout,
                cute.group_modes(sBh, 0, 3),
                cute.group_modes(tCgWh, 0, 3),
            )
            tCrBh = tiled_mma_h.make_fragment_B(sBh)
        acc_shape_e = tiled_mma_e.partition_shape_C((128, BN))
        tCtAccE_fake = tiled_mma_e.make_fragment_C(cute.append(acc_shape_e, 2))
        if cutlass.const_expr(self.ta > 0):
            tm_e1 = sm100_utils.make_trivial_tiled_mma(
                bf16,
                bf16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float32,
                tcgen05.CtaGroup.ONE,
                (128, 128),
            )
            tCtAccE_fake = tm_e1.make_fragment_C(
                cute.append(tm_e1.partition_shape_C((128, 128)), 2)
            )
        if cutlass.const_expr(self.phase == P_QKV):
            if tidx < DH:
                gs = cute.make_tensor(g_smem, cute.make_layout(3 * DH))
                gs[tidx] = mGq[tidx]
                gs[DH + tidx] = mGk[tidx]
                gs[2 * DH + tidx] = cutlass.Float32(1.0)
        pipeline.pipeline_init_wait(cluster_shape_mn=(2, 1))
        if cutlass.const_expr(self.pdl and self.ta > 0):
            cute.arch.griddepcontrol_wait()
        KB = cute.size(tXgX, mode=[2])
        pre = cutlass.Int32(0)
        if cutlass.const_expr(self.ta == 0):
            if cutlass.const_expr(self.pdl):
                if warp_idx != TMA_WARP:
                    cute.arch.griddepcontrol_wait()
            if warp_idx == TMA_WARP:
                mt0, nt0 = self.coords(c, tiles_m, tiles_n, grp_m, hq)
                pre = cutlass.min(KB, self.stages)
                for kb in cutlass.range(pre, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    cute.copy(
                        tma_w,
                        tWgW[(None, nt0, kb)],
                        tWsW[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=b_mask,
                        cache_policy=wpol,
                    )
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                ab_full = storage.ab_mbar.data_ptr().align(min_align=8)
                for kb in cutlass.range(pre, unroll=1):
                    cute.copy(
                        tma_x,
                        tXgX[(None, mt0, kb)],
                        tXsX[(None, kb)],
                        tma_bar_ptr=ab_full + kb,
                        mcast_mask=a_mask,
                    )
        tmem.allocate(2 * BN)
        if warp_idx <= MMA_WARP:
            tmem.wait_for_alloc()
        F = T
        n_items = T
        if cutlass.const_expr(self.tsplit):
            R = (T + ncl - 1) // ncl
            Rt = T - (R - 1) * ncl
            if R >= 2:
                if self.sf * Rt <= ncl:
                    F = (R - 1) * ncl
                    n_items = F + self.sf * Rt
        n_my = (n_items - c + ncl - 1) // ncl
        tbase = T // ncl
        t0 = c * tbase + cutlass.min(c, T - tbase * ncl)
        if cutlass.const_expr(self.ta > 0):
            n_my = tbase
            if c < T - tbase * ncl:
                n_my = tbase + 1
        if cutlass.const_expr(self.th):
            if warp_idx == TMA_WARP:
                pmt = cutlass.Int32(-1)
                for it in cutlass.range(n_my, unroll=1):
                    mt = (t0 + it) // tiles_n
                    nt = self.hmap(t0 + it - mt * tiles_n, hq, tiles_n)
                    newp = mt != pmt
                    pmt = mt
                    if newp:
                        for kb in cutlass.range(self.tat, unroll=1):
                            h = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_x,
                                tXgX[(None, mt, kb)],
                                tXsX[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=a_mask,
                            )
                    for kp in cutlass.range(self.tat // 2, unroll=1):
                        h = ab_producer.acquire_and_advance()
                        for hf in cutlass.range_constexpr(2):
                            for hv in cutlass.range_constexpr(2):
                                cute.copy(
                                    tma_wh,
                                    tWgWh[(None, 2 * nt + hv, 2 * kp + hf)],
                                    tWsWh[(None, 4 * h.index + 2 * hf + hv)],
                                    tma_bar_ptr=h.barrier,
                                    mcast_mask=b_mask,
                                    cache_policy=wpol,
                                )
                ab_producer.tail()
        if cutlass.const_expr(self.ta > 0 and not self.th):
            if warp_idx == TMA_WARP:
                pmt = cutlass.Int32(-1)
                for it in cutlass.range(n_my, unroll=1):
                    mt = (t0 + it) // tiles_n
                    nt = self.hmap(t0 + it - mt * tiles_n, hq, tiles_n)
                    newp = mt != pmt
                    pmt = mt
                    for kp in cutlass.range(self.tat // 2, unroll=1):
                        if newp:
                            for q in cutlass.range_constexpr(2):
                                h = ab_producer.acquire_and_advance()
                                cute.copy(
                                    tma_x,
                                    tXgX[(None, mt, 2 * kp + q)],
                                    tXsX[(None, h.index)],
                                    tma_bar_ptr=h.barrier,
                                    mcast_mask=a_mask,
                                )
                        h = ab_producer.acquire_and_advance()
                        cute.copy(
                            tma_w,
                            tWgW[(None, nt, 2 * kp)],
                            tWsW[(None, 2 * h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                            cache_policy=wpol,
                        )
                        cute.copy(
                            tma_w,
                            tWgW[(None, nt, 2 * kp + 1)],
                            tWsW[(None, 2 * h.index + 1)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                            cache_policy=wpol,
                        )
                    for kq in cutlass.range_constexpr(self.tas // 2):
                        kb0 = self.tat + 2 * kq
                        for q in cutlass.range_constexpr(2):
                            h = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_x,
                                tXgX[(None, mt, kb0 + q)],
                                tXsX[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=a_mask,
                            )
                        h = ab_producer.acquire_and_advance()
                        cute.copy(
                            tma_w,
                            tWgW[(None, nt, kb0)],
                            tWsW[(None, 2 * h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                            cache_policy=wpol,
                        )
                        cute.copy(
                            tma_w,
                            tWgW[(None, nt, kb0 + 1)],
                            tWsW[(None, 2 * h.index + 1)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                            cache_policy=wpol,
                        )
                ab_producer.tail()
        if cutlass.const_expr(self.ta == 0):
            if warp_idx == TMA_WARP:
                for it in cutlass.range(n_my, unroll=1):
                    tt = c + it * ncl
                    if cutlass.const_expr(self.tsplit):
                        ft = tt
                        hsel = cutlass.Int32(0)
                        if tt >= F:
                            ft = F + (tt - F) // self.sf
                            hsel = (tt - F) % self.sf
                        mt, nt = self.coords(ft, tiles_m, tiles_n, grp_m, hq)
                        if tt < F:
                            i0 = cutlass.Int32(0)
                            if it == 0:
                                i0 = pre
                            for kb in cutlass.range(i0, KB, unroll=1):
                                h = ab_producer.acquire_and_advance()
                                cute.copy(
                                    tma_w,
                                    tWgW[(None, nt, kb)],
                                    tWsW[(None, h.index)],
                                    tma_bar_ptr=h.barrier,
                                    mcast_mask=b_mask,
                                    cache_policy=wpol,
                                )
                                cute.copy(
                                    tma_x,
                                    tXgX[(None, mt, kb)],
                                    tXsX[(None, h.index)],
                                    tma_bar_ptr=h.barrier,
                                    mcast_mask=a_mask,
                                )
                        else:
                            for kb in cutlass.range(KB, unroll=1):
                                h = ab_producer.acquire_and_advance(expected_tx=tx_h)
                                cute.copy(
                                    tma_wh,
                                    tWgWh[(None, self.sf * nt + hsel, kb)],
                                    tWsWh[(None, self.sf * h.index)],
                                    tma_bar_ptr=h.barrier,
                                    mcast_mask=b_mask,
                                    cache_policy=wpol,
                                )
                                cute.copy(
                                    tma_x,
                                    tXgX[(None, mt, kb)],
                                    tXsX[(None, h.index)],
                                    tma_bar_ptr=h.barrier,
                                    mcast_mask=a_mask,
                                )
                    else:
                        mt, nt = self.coords(tt, tiles_m, tiles_n, grp_m, hq)
                        i0 = cutlass.Int32(0)
                        if it == 0:
                            i0 = pre
                        for kb in cutlass.range(i0, KB, unroll=1):
                            h = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_w,
                                tWgW[(None, nt, kb)],
                                tWsW[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=b_mask,
                                cache_policy=wpol,
                            )
                            cute.copy(
                                tma_x,
                                tXgX[(None, mt, kb)],
                                tXsX[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=a_mask,
                            )
                    for j in cutlass.range_constexpr(self.tt):
                        h = ab_producer.acquire_and_advance()
                        cute.copy(
                            tma_w2,
                            tW2gW2[(None, nt, j)],
                            tWsW[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                            cache_policy=wpol,
                        )
                        cute.copy(
                            tma_x,
                            tXgX[(None, mt, 0)],
                            tXsX[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                ab_producer.tail()
        if warp_idx == MMA_WARP:
            tmem_ptr = tmem.retrieve_ptr(f32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if cutlass.const_expr(self.th):
                if is_leader:
                    acc_hh = tiled_mma_h.make_fragment_C(
                        cute.append(tiled_mma_h.partition_shape_C((256, 64)), 2)
                    )
                    tCtAccH = cute.make_tensor(tmem_ptr + self.acc_off, acc_hh.layout)
                    tCrAtH = tiled_mma_h.make_fragment_A(cute.make_tensor(tmem_ptr, a_tl.outer))
                    tiled_s2t = tcgen05.make_s2t_copy(
                        cute.make_copy_atom(tcgen05.Cp128x256bOp(tcgen05.CtaGroup.TWO), bf16),
                        tCrAtH,
                    )
                    thr_s2t = tiled_s2t.get_slice(0)
                    s2t_src = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t, thr_s2t.partition_S(sA))
                    s2t_dst = thr_s2t.partition_D(tCrAtH)
                    pmt = cutlass.Int32(-1)
                    nsw = cutlass.Int32(0)
                    acc_empty = storage.acc_mbar.data_ptr() + 4
                    for it in cutlass.range(n_my, unroll=1):
                        mt = (t0 + it) // tiles_n
                        newp = mt != pmt
                        if newp:
                            if it > 0:
                                with cute.arch.elect_one():
                                    tcgen05.commit(a_done, cutlass.Int16(1), tcgen05.CtaGroup.TWO)
                                cute.arch.mbarrier_wait(a_done, nsw & 1)
                                nsw = nsw + 1
                            for kb in cutlass.range(self.tat, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                cute.copy(
                                    tiled_s2t,
                                    s2t_src[(None, None, None, None, h.index)],
                                    s2t_dst[(None, None, None, None, kb)],
                                )
                                h.release()
                        pmt = mt
                        whs = []
                        for hv in cutlass.range_constexpr(2):
                            if it > 0:
                                cute.arch.mbarrier_wait(
                                    acc_empty + 2 * ((it - 1) % 2) + hv, ((it - 1) // 2) % 2
                                )
                            acc_h = acc_producer.acquire_and_advance()
                            acc = tCtAccH[(None, None, None, hv)]
                            for kp in cutlass.range_constexpr(self.tat // 2):
                                if cutlass.const_expr(hv == 0):
                                    whs.append(ab_consumer.wait_and_advance())
                                hw = whs[kp]
                                for hf in cutlass.range_constexpr(2):
                                    for kk in cutlass.range_constexpr(BK // 16):
                                        tiled_mma_h.set(
                                            tcgen05.Field.ACCUMULATE,
                                            not (kp == 0 and hf == 0 and kk == 0),
                                        )
                                        cute.gemm(
                                            tiled_mma_h,
                                            acc,
                                            tCrAtH[(None, None, kk, 2 * kp + hf)],
                                            tCrBh[(None, None, kk, 4 * hw.index + 2 * hf + hv)],
                                            acc,
                                        )
                                if cutlass.const_expr(hv == 1):
                                    hw.release()
                            acc_h.commit()
                    acc_producer.tail()
            if cutlass.const_expr(self.ta > 0 and not self.th):
                if is_leader:
                    tCtAccT = cute.make_tensor(tmem_ptr + self.acc_off, tCtAcc_fake.layout)
                    tCrAt = tiled_mma.make_fragment_A(cute.make_tensor(tmem_ptr, a_tl.outer))
                    tiled_s2t = tcgen05.make_s2t_copy(
                        cute.make_copy_atom(tcgen05.Cp128x256bOp(tcgen05.CtaGroup.TWO), bf16), tCrAt
                    )
                    thr_s2t = tiled_s2t.get_slice(0)
                    s2t_src = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t, thr_s2t.partition_S(sA))
                    s2t_dst = thr_s2t.partition_D(tCrAt)
                    pmt = cutlass.Int32(-1)
                    nsw = cutlass.Int32(0)
                    for it in cutlass.range(n_my, unroll=1):
                        mt = (t0 + it) // tiles_n
                        newp = mt != pmt
                        if newp:
                            if it > 0:
                                with cute.arch.elect_one():
                                    tcgen05.commit(a_done, cutlass.Int16(1), tcgen05.CtaGroup.TWO)
                                cute.arch.mbarrier_wait(a_done, nsw & 1)
                                nsw = nsw + 1
                        pmt = mt
                        if cutlass.const_expr(self.tafull):
                            if it > 0:
                                cute.arch.mbarrier_wait(
                                    storage.acc_mbar.data_ptr() + 2 + (it - 1) % 2,
                                    ((it - 1) // 2) % 2,
                                )
                        acc_h = acc_producer.acquire_and_advance()
                        acc = tCtAccT[(None, None, None, 0 if self.tafull else acc_h.index)]
                        for kp in cutlass.range(self.tat // 2, unroll=1):
                            if newp:
                                for q in cutlass.range_constexpr(2):
                                    h = ab_consumer.wait_and_advance()
                                    cute.copy(
                                        tiled_s2t,
                                        s2t_src[(None, None, None, None, h.index)],
                                        s2t_dst[(None, None, None, None, 2 * kp + q)],
                                    )
                                    h.release()
                            h = ab_consumer.wait_and_advance()
                            for hf in cutlass.range_constexpr(2):
                                for kk in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(kk == 0 and hf == 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kp != 0)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tCrAt[(None, None, kk, 2 * kp + hf)],
                                        tCrB[(None, None, kk, 2 * h.index + hf)],
                                        acc,
                                    )
                            h.release()
                        for kq in cutlass.range_constexpr(self.tas // 2):
                            ha0 = ab_consumer.wait_and_advance()
                            ha1 = ab_consumer.wait_and_advance()
                            hw = ab_consumer.wait_and_advance()
                            for hf in cutlass.range_constexpr(2):
                                ai = ha0.index
                                if cutlass.const_expr(hf == 1):
                                    ai = ha1.index
                                for kk in cutlass.range_constexpr(BK // 16):
                                    tiled_mma_s.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        tiled_mma_s,
                                        acc,
                                        tCrAs[(None, None, kk, ai)],
                                        tCrBs[(None, None, kk, 2 * hw.index + hf)],
                                        acc,
                                    )
                            ha0.release()
                            ha1.release()
                            hw.release()
                        acc_h.commit()
                    acc_producer.tail()
            if cutlass.const_expr(self.ta == 0):
                if is_leader:
                    for it in cutlass.range(n_my, unroll=1):
                        tt = c + it * ncl
                        acc_h = acc_producer.acquire_and_advance()
                        acc = tCtAcc[(None, None, None, acc_h.index)]
                        if cutlass.const_expr(self.tsplit):
                            if tt < F:
                                for kb in cutlass.range(KB, unroll=1):
                                    h = ab_consumer.wait_and_advance()
                                    for kk in cutlass.range_constexpr(BK // 16):
                                        if cutlass.const_expr(kk == 0):
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                                        else:
                                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        cute.gemm(
                                            tiled_mma,
                                            acc,
                                            tCrA[(None, None, kk, h.index)],
                                            tCrB[(None, None, kk, h.index)],
                                            acc,
                                        )
                                    h.release()
                            else:
                                acc_hf = cute.make_tensor(acc.iterator, acc_h_fake.layout)
                                for kb in cutlass.range(KB, unroll=1):
                                    h = ab_consumer.wait_and_advance()
                                    for kk in cutlass.range_constexpr(BK // 16):
                                        if cutlass.const_expr(kk == 0):
                                            tiled_mma_h.set(tcgen05.Field.ACCUMULATE, kb != 0)
                                        else:
                                            tiled_mma_h.set(tcgen05.Field.ACCUMULATE, True)
                                        cute.gemm(
                                            tiled_mma_h,
                                            acc_hf,
                                            tCrAh[(None, None, kk, h.index)],
                                            tCrBh[(None, None, kk, self.sf * h.index)],
                                            acc_hf,
                                        )
                                    h.release()
                        else:
                            for kb in cutlass.range(KB, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                for kk in cutlass.range_constexpr(BK // 16):
                                    if cutlass.const_expr(kk == 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        tiled_mma,
                                        acc,
                                        tCrA[(None, None, kk, h.index)],
                                        tCrB[(None, None, kk, h.index)],
                                        acc,
                                    )
                                h.release()
                        acc_h.commit()
                    acc_producer.tail()
        if warp_idx < EPI_WARPS:
            quad = warp_idx % 4
            cg = warp_idx // 4
            lane = tidx % 32
            row = quad * 32 + lane
            stg = region
            tmem_ptr_e = tmem.retrieve_ptr(f32)
            tAcc = cute.make_tensor(tmem_ptr_e, tCtAccE_fake.layout)
            copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), f32)
            y32 = self.phase == P_ODV or self.phase == P_DOWN
            ydt = f32 if y32 else bf16
            sY = cute.make_tensor(cute.recast_ptr(region, epi_y.inner, dtype=ydt), epi_y.outer)
            bSY, bGY = cpasync.tma_partition(
                tma_y,
                0,
                cute.make_layout(1),
                cute.group_modes(sY, 0, 2),
                cute.group_modes(cute.flat_divide(mY_t, (32, STG_ROW * 8 // ydt.width)), 0, 2),
            )
            bSS = bSY
            bGS = bGY
            if cutlass.const_expr(self.save):
                sdt = f32 if self.phase == P_QKV else bf16
                sS = cute.make_tensor(cute.recast_ptr(region, epi_s.inner, dtype=sdt), epi_s.outer)
                bSS, bGS = cpasync.tma_partition(
                    tma_s,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sS, 0, 2),
                    cute.group_modes(cute.flat_divide(mS_t, (32, STG_ROW * 8 // sdt.width)), 0, 2),
                )
            sc = cutlass.Int32(0)
            cidx = cute.make_identity_tensor((128, BN))
            M = mX_t.shape[0]
            pS = tma_s
            if cutlass.const_expr(self.dsave):
                pS = M
                bGS = mS
            NC = CPW // 32
            if cutlass.const_expr(self.zdead and self.ta == 0):
                self.zero_dead(mY, hq, bidx, gdim, 0, 1, tidx, 32 * EPI_WARPS)
            if cutlass.const_expr(self.ta > 0):
                tAccT = cute.make_tensor(tmem_ptr_e + self.acc_off, tCtAccE_fake.layout)
                cid1 = cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 32))
                for it in cutlass.range(n_my, unroll=1):
                    mt = (t0 + it) // tiles_n
                    nt = self.hmap(t0 + it - mt * tiles_n, hq, tiles_n)
                    if cutlass.const_expr(self.rdrain):
                        if it == n_my - 1:
                            sc = cutlass.Int32(LBASE)
                    if it % 2 == cg:
                        ra = cute.make_rmem_tensor(cute.make_layout(128), f32)
                        if cutlass.const_expr(self.th):
                            epi = cute.flat_divide(tAccT[((None, None), 0, 0, 0)], (128, 32))
                            tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                            thr_t2r = tiled_t2r.get_slice(tidx % 128)
                            tTR_t = thr_t2r.partition_S(epi)
                            tTR_c = thr_t2r.partition_D(cid1)
                            for hv in cutlass.range_constexpr(2):
                                ac = acc_consumer.wait_and_advance()
                                for s2 in cutlass.range_constexpr(2):
                                    rv = cute.make_rmem_tensor(cute.make_layout(32), f32)
                                    self.ld32(tiled_t2r, tTR_t, tTR_c, 2 * hv + s2, rv)
                                    for e in cutlass.range_constexpr(32):
                                        ra[(2 * hv + s2) * 32 + e] = rv[e]
                                cute.arch.fence_view_async_tmem_load()
                                ac.release()
                        else:
                            ac = acc_consumer.wait_and_advance()
                            epi = cute.flat_divide(
                                tAccT[((None, None), 0, 0, 0 if self.tafull else ac.index)],
                                (128, 32),
                            )
                            tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                            thr_t2r = tiled_t2r.get_slice(tidx % 128)
                            self.ld_all(
                                tiled_t2r,
                                thr_t2r.partition_S(epi),
                                thr_t2r.partition_D(cid1),
                                0,
                                2,
                                ra,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            ac.release()
                        sc = self.epi_qkv_single(
                            ra,
                            nt // 2,
                            nt % 2,
                            hq,
                            eps,
                            g_smem,
                            warp_idx,
                            lane,
                            stg,
                            mt * 256 + rank * 128 + quad * 32,
                            tma_y,
                            bSY,
                            bGY,
                            sc,
                            pS,
                            bSS,
                            bGS,
                        )
                    else:
                        if cutlass.const_expr(self.zdead):
                            self.zero_dead(mY, hq, bidx, gdim, it, n_my, tidx % 128, 128)
                        acc_consumer.advance()
                        if cutlass.const_expr(self.th):
                            acc_consumer.advance()
            if cutlass.const_expr(self.ta == 0):
                for it in cutlass.range(n_my, unroll=1):
                    tt = c + it * ncl
                    tb = cg
                    u = cg
                    if cutlass.const_expr(self.tsplit):
                        ft = tt
                        hsel = cutlass.Int32(0)
                        active = cg >= 0
                        if tt >= F:
                            ft = F + (tt - F) // self.sf
                            hsel = (tt - F) % self.sf
                            tb = cutlass.Int32(0)
                            u = hsel
                            active = cg == 0
                        mt, nt = self.coords(ft, tiles_m, tiles_n, grp_m, hq)
                    else:
                        mt, nt = self.coords(tt, tiles_m, tiles_n, grp_m, hq)
                    mbase = mt * 256 + rank * 128 + quad * 32
                    acc_c = acc_consumer.wait_and_advance()
                    tAcc0 = tAcc[((None, None), 0, 0, acc_c.index)]
                    epi = cute.flat_divide(tAcc0, (128, 32))
                    tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(tidx % 128)
                    tTR_t = thr_t2r.partition_S(epi)
                    tTR_c = thr_t2r.partition_D(cute.flat_divide(cidx, (128, 32)))
                    rv = cute.make_rmem_tensor(cute.make_layout((4, 8)), f32)
                    _buf = cutlass.Int32(0)
                    if cutlass.const_expr(self.rdrain):
                        if it == n_my - 1:
                            sc = cutlass.Int32(LBASE)
                    if cutlass.const_expr(self.single):
                        ra = cute.make_rmem_tensor(cute.make_layout(CPW), f32)
                        c0 = tb * NC
                        c1 = c0 + 2
                        work = cutlass.Boolean(True)
                        if cutlass.const_expr(self.tsplit):
                            work = active
                            if active:
                                self.ld_all(tiled_t2r, tTR_t, tTR_c, c0, c1, ra)
                        else:
                            self.ld_all(tiled_t2r, tTR_t, tTR_c, c0, c1, ra)
                        cute.arch.fence_view_async_tmem_load()
                        acc_c.release()
                        if work:
                            sc = self.epi_qkv_single(
                                ra,
                                nt,
                                u,
                                hq,
                                eps,
                                g_smem,
                                warp_idx,
                                lane,
                                stg,
                                mbase,
                                tma_y,
                                bSY,
                                bGY,
                                sc,
                                pS,
                                bSS,
                                bGS,
                            )
                    elif cutlass.const_expr(self.phase == P_ODV or self.phase == P_DOWN):
                        if cutlass.const_expr(self.tsplit):
                            if active:
                                sc = self.epi_f32(
                                    tiled_t2r,
                                    tTR_t,
                                    tTR_c,
                                    rv,
                                    nt,
                                    u,
                                    tb,
                                    warp_idx,
                                    lane,
                                    stg,
                                    mbase,
                                    tma_y,
                                    bSY,
                                    bGY,
                                    sc,
                                )
                        else:
                            sc = self.epi_f32(
                                tiled_t2r,
                                tTR_t,
                                tTR_c,
                                rv,
                                nt,
                                u,
                                tb,
                                warp_idx,
                                lane,
                                stg,
                                mbase,
                                tma_y,
                                bSY,
                                bGY,
                                sc,
                            )
                    elif cutlass.const_expr(self.phase == P_GU):
                        if cutlass.const_expr(self.tsplit and not self.save and self.nbuf == 1):
                            if tt >= F:
                                if cutlass.const_expr(self.split4):
                                    if active:
                                        self.epi_gu_quarter(
                                            tiled_t2r, tTR_t, tTR_c, nt, u, mbase, lane, mY, M
                                        )
                                else:
                                    sc = self.epi_gu_half(
                                        tiled_t2r,
                                        tTR_t,
                                        tTR_c,
                                        nt,
                                        u,
                                        cg,
                                        quad,
                                        warp_idx,
                                        lane,
                                        stg,
                                        mbase,
                                        tma_y,
                                        bSY,
                                        bGY,
                                        sc,
                                    )
                            else:
                                sc = self.epi_gu(
                                    tiled_t2r,
                                    tTR_t,
                                    tTR_c,
                                    nt,
                                    u,
                                    tb,
                                    False,
                                    warp_idx,
                                    lane,
                                    stg,
                                    mbase,
                                    tma_y,
                                    bSY,
                                    bGY,
                                    pS,
                                    bSS,
                                    bGS,
                                    sc,
                                    mY,
                                    M,
                                )
                        elif cutlass.const_expr(self.tsplit and self.split4):
                            if tt >= F:
                                if active:
                                    self.epi_gu_quarter(
                                        tiled_t2r, tTR_t, tTR_c, nt, u, mbase, lane, mY, M, mS
                                    )
                            else:
                                if active:
                                    sc = self.epi_gu(
                                        tiled_t2r,
                                        tTR_t,
                                        tTR_c,
                                        nt,
                                        u,
                                        tb,
                                        False,
                                        warp_idx,
                                        lane,
                                        stg,
                                        mbase,
                                        tma_y,
                                        bSY,
                                        bGY,
                                        pS,
                                        bSS,
                                        bGS,
                                        sc,
                                        mY,
                                        M,
                                    )
                        elif cutlass.const_expr(self.tsplit):
                            if active:
                                sc = self.epi_gu(
                                    tiled_t2r,
                                    tTR_t,
                                    tTR_c,
                                    nt,
                                    u,
                                    tb,
                                    tt >= F,
                                    warp_idx,
                                    lane,
                                    stg,
                                    mbase,
                                    tma_y,
                                    bSY,
                                    bGY,
                                    pS,
                                    bSS,
                                    bGS,
                                    sc,
                                    mY,
                                    M,
                                )
                        else:
                            sc = self.epi_gu(
                                tiled_t2r,
                                tTR_t,
                                tTR_c,
                                nt,
                                u,
                                tb,
                                False,
                                warp_idx,
                                lane,
                                stg,
                                mbase,
                                tma_y,
                                bSY,
                                bGY,
                                pS,
                                bSS,
                                bGS,
                                sc,
                                mY,
                                M,
                            )
                    else:
                        if cutlass.const_expr(self.tsplit):
                            if tt >= F:
                                if cutlass.const_expr(self.split8):
                                    if active:
                                        self.epi_qkv_eighth(
                                            tiled_t2r,
                                            tTR_t,
                                            tTR_c,
                                            rv,
                                            nt,
                                            u,
                                            hq,
                                            lane,
                                            mbase,
                                            mY,
                                            M,
                                        )
                                elif cutlass.const_expr(self.split4):
                                    if active:
                                        sc = self.epi_qkv_quarter(
                                            tiled_t2r,
                                            tTR_t,
                                            tTR_c,
                                            rv,
                                            nt,
                                            u,
                                            hq,
                                            warp_idx,
                                            lane,
                                            stg,
                                            mbase,
                                            tma_y,
                                            bSY,
                                            bGY,
                                            sc,
                                        )
                                else:
                                    sc = self.epi_qkv_half(
                                        tiled_t2r,
                                        tTR_t,
                                        tTR_c,
                                        rv,
                                        nt,
                                        u,
                                        hq,
                                        eps,
                                        g_smem,
                                        ss_smem,
                                        row,
                                        cg,
                                        warp_idx,
                                        lane,
                                        stg,
                                        mbase,
                                        tma_y,
                                        bSY,
                                        bGY,
                                        pS,
                                        bSS,
                                        bGS,
                                        sc,
                                    )
                            else:
                                sc = self.epi_qkv(
                                    tiled_t2r,
                                    tTR_t,
                                    tTR_c,
                                    rv,
                                    nt,
                                    u,
                                    tb,
                                    hq,
                                    eps,
                                    g_smem,
                                    ss_smem,
                                    it,
                                    row,
                                    cg,
                                    warp_idx,
                                    lane,
                                    stg,
                                    mbase,
                                    tma_y,
                                    bSY,
                                    bGY,
                                    pS,
                                    bSS,
                                    bGS,
                                    sc,
                                    mY,
                                    M,
                                )
                        else:
                            sc = self.epi_qkv(
                                tiled_t2r,
                                tTR_t,
                                tTR_c,
                                rv,
                                nt,
                                u,
                                tb,
                                hq,
                                eps,
                                g_smem,
                                ss_smem,
                                it,
                                row,
                                cg,
                                warp_idx,
                                lane,
                                stg,
                                mbase,
                                tma_y,
                                bSY,
                                bGY,
                                pS,
                                bSS,
                                bGS,
                                sc,
                                mY,
                                M,
                            )
                    if cutlass.const_expr(not self.single):
                        cute.arch.fence_view_async_tmem_load()
                        acc_c.release()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS).arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr_e, num_columns=2 * BN)


_compiled = {}
_NCL = None
_ONES = {}


def _ncl():
    global _NCL
    if _NCL is None:
        _NCL = utils.HardwareInfo().get_max_active_clusters(2)
    return _NCL


def _ct(t, align=16):
    return from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=1)


def _ones(dev):
    d = _ONES.get(dev)
    if d is None:
        d = torch.ones(DH, dtype=torch.float32, device=dev)
        _ONES[dev] = d
    return d


GRP_OVR = 0


def _grp(phase, M, N, K, nfast):
    if GRP_OVR:
        return GRP_OVR
    tiles_m = (M + 255) // 256
    w_mb = N * K * 2 / 2**20
    a_mb = M * K * 2 / 2**20
    if nfast or (w_mb <= 48 and tiles_m >= 32):
        return 1
    if a_mb <= 40:
        return tiles_m
    return 16


TSPLIT = True
GU_SAVE_SPLIT4 = True
NPERM = True
SPLIT4 = True


def _nperm(nt, hq, gt):
    h2 = hq // 2
    if h2 <= nt < hq:
        return nt + gt
    if hq <= nt < hq + gt:
        return nt - h2
    return nt


def _tail_pass(T, ncl, tiles_m, tiles_n, grp_m, hq, gt, perm=False):
    F = ((T + ncl - 1) // ncl - 1) * ncl
    for ft in range(F, T):
        g = ft // (grp_m * tiles_n)
        r = ft - g * grp_m * tiles_n
        nt = r // min(grp_m, tiles_m - g * grp_m)
        if perm:
            nt = _nperm(nt, hq, gt)
        for hb in (2 * nt, 2 * nt + 1):
            if hb < hq or hq + 2 * gt <= hb < 2 * hq + 2 * gt:
                return False
    return True


DSAVE_MIN_K = 2048
EVICT_LAST = 0x14F0000000000000
EVICT_FIRST = 0x12F0000000000000
L2P_MIN_M = 32768
TA = True
TA_MIN_M = 4096
TA_MAX_KB = 12
TA768_M = 2560
TA_SC_MIN_M = 8192
TA_SAVE_MIN_M = 32768
TAFULL_SAVE = True
TA12_TAT = 6
TA_HALF = True
TA_ILV = True
TAFULL_MIN_M = 1024
ZSTG = True
SINGLE = True


def _launch(
    phase,
    a,
    w,
    g_q,
    g_k,
    y,
    s,
    hq,
    eps,
    bn,
    scatter,
    save,
    a2=None,
    w2=None,
    nfast=False,
    nbuf=0,
    grp=0,
    pdl=False,
    tafull=False,
    zdead=False,
):
    M, K = a.shape
    N = w.shape[0]
    gw = (N - 3 * int(hq) * DH) // 2 if phase == P_QKV else 0
    gt = gw // 256
    KB = (K + BK - 1) // BK
    if not nbuf:
        nbuf = 1
    tanh_gu = phase == P_GU and K >= 4096
    dsave = bool(save) and (K >= DSAVE_MIN_K or (K >= 1280 and not scatter))
    zstg = (
        ZSTG
        and bn == 256
        and (dsave or not save)
        and nbuf == 1
        and (
            (
                phase == P_QKV
                and (
                    K >= 1280
                    or (K == 768 and M == 4096 and N >= 14336 and not save and not scatter)
                )
            )
            or (phase == P_GU and K >= 2048)
        )
    )
    ta_shape = M >= TA_SC_MIN_M if scatter else (M == TA_MIN_M or M >= 8192)
    if KB > 8:
        ta_shape = (not scatter or tafull) and (
            M == TA768_M or (tafull and KB == 12 and M >= TAFULL_MIN_M)
        )
    if save:
        ta_shape = (not scatter or tafull) and (
            (M >= TA_SAVE_MIN_M and KB <= 8) or (TAFULL_SAVE and M >= TAFULL_MIN_M and KB == 12)
        )
    ta = (
        KB
        if (
            TA
            and phase == P_QKV
            and bn == 256
            and ta_shape
            and nbuf == 1
            and KB % 2 == 0
            and KB <= TA_MAX_KB
        )
        else 0
    )
    if ta:
        zstg = False
    obj_probe = MidGemm(phase, bn, 2, nbuf=nbuf, zstg=zstg, ta=ta, gw=gw, gt=gt, tanh_gu=tanh_gu)
    misc = SMEM_MISC + (2048 if bn == 128 else 0)
    stages = max(
        2,
        min(
            KB if not ta else 64,
            (SMEM_BUDGET - obj_probe.stg_bytes - misc) // obj_probe.stage_bytes,
        ),
    )
    if phase == P_GU and M >= 12288 and K >= 2048:
        stages = min(stages, 6 if (M == 12288 or (K >= 4096 and not save)) else 5)
    tsplit = TSPLIT and bn == 256 and phase != P_ODV
    ncl = _ncl()
    if phase == P_QKV and M == 2560 and K != 1280 and not scatter and not save:
        ncl = 70
    if tsplit:
        tiles = (N // bn) * ((M + 255) // 256)
        rounds = (tiles + ncl - 1) // ncl
        tail = tiles - (rounds - 1) * ncl
        tsplit = rounds >= 2 and 2 * tail <= ncl
    if phase == P_QKV and save and M == 8192 and K == 512:
        tsplit = False
    grp = grp or _grp(phase, M, N, K, nfast)
    split8 = False
    split4 = False
    if SPLIT4 and tsplit and phase == P_QKV and 8 * tail <= ncl:
        split8 = _tail_pass(tiles, ncl, (M + 255) // 256, N // 256, grp, hq, gt)
    if SPLIT4 and not split8 and tsplit and phase == P_QKV and 4 * tail <= ncl:
        split4 = _tail_pass(tiles, ncl, (M + 255) // 256, N // 256, grp, hq, gt)
    if (
        SPLIT4
        and tsplit
        and phase == P_GU
        and (not save or GU_SAVE_SPLIT4)
        and nbuf == 1
        and 4 * tail <= ncl
    ):
        split4 = True
    nperm = False
    if (
        NPERM
        and not ta
        and SPLIT4
        and tsplit
        and phase == P_QKV
        and bn == 256
        and not (split4 or split8)
    ):
        if 8 * tail <= ncl and _tail_pass(
            tiles, ncl, (M + 255) // 256, N // 256, grp, hq, gt, True
        ):
            split8 = nperm = True
        elif 4 * tail <= ncl and _tail_pass(
            tiles, ncl, (M + 255) // 256, N // 256, grp, hq, gt, True
        ):
            split4 = nperm = True
    single = (
        SINGLE and phase == P_QKV and bn == 256 and not save and not zstg and not (split4 or split8)
    )
    tafull = bool(ta) and KB == 12 and (TAFULL_SAVE if save else tafull)
    tsingle = tafull and bool(save) and not scatter and M <= 8192
    if ta:
        tsplit = split4 = split8 = single = False
    l2p = (
        M >= L2P_MIN_M
        or (tafull and save and N >= 7168)
        or (phase == P_QKV and M == 16384 and K == 2048 and N == 7168 and not scatter and not save)
    )
    zdead = bool(zdead) and bool(scatter) and phase == P_QKV
    key = (
        phase,
        bn,
        stages,
        bool(scatter),
        bool(save),
        nbuf,
        tsplit,
        dsave,
        split4,
        split8,
        zstg,
        single,
        ta,
        nperm,
        pdl,
        l2p,
        gw,
        gt,
        tanh_gu,
        tafull,
        tsingle,
        zdead,
    )
    if s is None:
        s = y
    if a2 is None:
        a2, w2 = a, w
    args = (
        _ct(a),
        _ct(w),
        from_dlpack(g_q, assumed_align=16),
        from_dlpack(g_k, assumed_align=16),
        _ct(y, 32),
        _ct(s, 32),
        _ct(a2),
        _ct(w2),
        cutlass.Int32(hq),
        cutlass.Float32(eps),
        cutlass.Int32(ncl),
        cutlass.Int32(grp),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            MidGemm(
                phase,
                bn,
                stages,
                bool(scatter),
                bool(save),
                nbuf,
                tsplit,
                dsave,
                split4,
                split8,
                zstg,
                single,
                ta,
                nperm,
                pdl,
                l2p,
                gw,
                gt,
                tanh_gu,
                tafull,
                tsingle,
                zdead,
            ),
            *args,
        )
        _compiled[key] = fn
    fn(*args)
    return zdead


def run_qkv_norm(
    x,
    w_qkv,
    g_q,
    g_k,
    hq,
    eps,
    y,
    *,
    scatter=False,
    save=None,
    bn=256,
    nfast=False,
    nbuf=0,
    grp=0,
    pdl=False,
    tafull=False,
    zdead=False,
):
    return _launch(
        P_QKV,
        x,
        w_qkv,
        g_q,
        g_k,
        y,
        save,
        int(hq),
        float(eps),
        bn,
        scatter,
        save is not None,
        nfast=nfast,
        nbuf=nbuf,
        grp=grp,
        pdl=pdl,
        tafull=tafull,
        zdead=zdead,
    )


def run_gate_up(x, w_gu, h, *, save=None, nfast=False, nbuf=0, grp=0, pdl=False):
    g = _ones(x.device)
    _launch(
        P_GU,
        x,
        w_gu,
        g,
        g,
        h,
        save,
        24,
        1e-6,
        256,
        False,
        save is not None,
        nfast=nfast,
        nbuf=nbuf,
        grp=grp,
        pdl=pdl,
    )


def run_down(h, w_d, y, *, bn=256, nfast=True, pdl=False):
    g = _ones(h.device)
    _launch(P_DOWN, h, w_d, g, g, y, None, 24, 1e-6, bn, False, False, nfast=nfast, pdl=pdl)
