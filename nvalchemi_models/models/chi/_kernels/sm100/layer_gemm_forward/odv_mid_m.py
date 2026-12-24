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
        odv_2p=False,
        dfp=False,
        reuse2=False,
        reuse4=False,
        split4=False,
        nb2=False,
        lp=False,
        k2=0,
        tt=0,
        tk_last=4,
        gw=0,
    ):
        self.lp = lp
        if bn not in (128, 256):
            raise AssertionError("assertion failed: bn in (128, 256)")
        self.dfp = dfp and phase == P_ODV
        if not (phase != P_GU or bn == 256):
            raise AssertionError("assertion failed: phase != P_GU or bn == 256")
        self.phase = phase
        self.bn = bn
        self.stages = stages
        self.scatter = scatter
        self.save = save
        self.mma2 = (256, bn, BK)
        self.tsplit = tsplit and bn == 256
        self.split4 = split4 and self.tsplit and phase == P_ODV
        self.sf = 4 if self.split4 else 2
        self.mma2h = (256, bn // self.sf, BK)
        self.cpw = bn // 2
        self.k2 = k2 if phase == P_ODV else 0
        self.tt = tt if phase == P_ODV else 0
        self.tk_last = tk_last if phase == P_ODV else 4
        self.gw = gw if phase == P_QKV else 0
        self.nbuf = nbuf
        self.stg_bytes = 0 if self.dfp else EPI_WARPS * nbuf * 32 * STG_ROW
        self.stage_bytes = (128 + bn // 2) * BK * 2
        self.odv_2p = odv_2p
        self.reuse2 = reuse2
        self.reuse4 = reuse4
        self.nb2 = nb2 and self.tsplit and phase == P_ODV
        self.rbox = stages * self.stage_bytes // 4096 if odv_2p else 0
        self.rb = self.rbox // EPI_WARPS if odv_2p else 0
        self.two_pass = (save and (phase == P_GU or scatter)) or odv_2p

    @cute.jit
    def tile_coords(self, tt, tiles_m, tiles_n, grp_m):
        if cutlass.const_expr(self.reuse4):
            groups_n = tiles_n // 4
            groups = tiles_m * groups_n
            group = tt % groups
            sub = tt // groups
            mt = group // groups_n
            nt = (group - mt * groups_n) * 4 + sub
        elif cutlass.const_expr(self.reuse2):
            groups_n = tiles_n // 2
            groups = tiles_m * groups_n
            group = tt % groups
            sub = tt // groups
            mt = group // groups_n
            nt = (group - mt * groups_n) * 2 + sub
        else:
            gsz = grp_m * tiles_n
            g = tt // gsz
            r = tt - g * gsz
            m0 = g * grp_m
            gm = cutlass.min(grp_m, tiles_m - m0)
            nt = r // gm
            mt = m0 + r - nt * gm
        return mt, nt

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
        mScr: cute.Tensor,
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
        tiled_mma_e = sm100_utils.make_trivial_tiled_mma(
            bf16,
            bf16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            (128, self.bn),
        )
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma2, bf16, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma2, bf16, self.stages)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        clv = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, a_one, self.mma2, tiled_mma, clv.shape
        )
        tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mW, b_one, self.mma2, tiled_mma, clv.shape
        )
        tx = (cute.size_in_bytes(bf16, a_one) + cute.size_in_bytes(bf16, b_one)) * 2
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
            tma_wh, tma_wh_t = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mWh, b_one_h, self.mma2h, tiled_mma_h, clv.shape
            )
            tx_h = (cute.size_in_bytes(bf16, a_one) + cute.size_in_bytes(bf16, b_one_h)) * 2
        tma_w2 = tma_w
        tma_w2_t = tma_w_t
        t_layout = a_layout
        if cutlass.const_expr(self.tt > 0):
            tma_w2, tma_w2_t = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mW2, b_one, self.mma2, tiled_mma, clv.shape
            )
            t_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma2, bf16, self.tt)
        tma_sc = tma_x
        tma_sc_t = tma_x_t
        if cutlass.const_expr(self.tt > 0):
            tma_sc, tma_sc_t = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, mScr, a_one, self.mma2, tiled_mma, clv.shape
            )
        tma_w2h = tma_w2
        tma_w2h_t = tma_w2_t
        if cutlass.const_expr(self.tt > 0 and self.tsplit):
            tma_w2h, tma_w2h_t = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mW2, b_one_h, self.mma2h, tiled_mma_h, clv.shape
            )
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
        M = mA.shape[0]
        N = mW.shape[0]
        tiles_m = (M + 255) // 256
        tiles_n = N // self.bn
        T = tiles_n * tiles_m
        grid_items = T // 4 if self.reuse4 else (T // 2 if self.reuse2 else T)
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
            tma_w2h,
            tma_w2h_t,
            tma_sc,
            tma_sc_t,
            mScr,
        ).launch(
            grid=(2 * cutlass.min(grid_items, ncl), 1, 1),
            block=(THREADS, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=self.lp,
        )

    @cute.jit
    def acquire(self, wid, sc):
        buf = self.rbox + wid * self.nbuf + sc % self.nbuf
        if cutlass.const_expr(self.odv_2p):
            if sc >= LBASE:
                buf = wid * self.rb + sc - LBASE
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
    def push(self, tma, bS, bG, buf, mbase, cblk, sc):
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        cute.copy(tma, bS[(None, buf)], bG[(None, mbase // 32, cblk)])
        cute.arch.cp_async_bulk_commit_group()
        return sc + 1

    @cute.jit
    def ld_all(self, tiled_t2r, tTR_t, tTR_c, c0, c1, ra):
        for s in cutlass.range_constexpr(cute.size(ra) // 32):
            ch = c0 + s
            if cutlass.const_expr(s >= 2):
                ch = c1 + (s - 2)
            rc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, cutlass.Float32)
            cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, ch)], rc)
            for e in cutlass.range_constexpr(32):
                ra[s * 32 + e] = rc[e]

    @cute.jit
    def chunk(self, ra, s: cutlass.Constexpr, shape: cutlass.Constexpr):
        v = cute.make_rmem_tensor(cute.make_layout(shape), cutlass.Float32)
        for e in cutlass.range_constexpr(32):
            v[e] = ra[s * 32 + e]
        return v

    @cute.jit
    def st32(self, v, mY, grow, col):
        for q in cutlass.range_constexpr(4):
            off = cute.crd2idx((grow, col + q * 8), mY.layout)
            cute.autovec_copy(
                cute.make_tensor(v.iterator + q * 8, cute.make_layout(8)),
                cute.make_tensor(mY.iterator + cute.assume(off, divby=8), cute.make_layout(8)),
            )

    @cute.jit
    def epi_f32(self, ra, cb, qi, warp_idx, lane, stg, mbase, tma_y, bSY, bGY, sc, mY, M):
        NC = self.cpw // 32
        if cutlass.const_expr(self.dfp):
            grow = mbase + lane
            if grow < M:
                for cc in cutlass.range_constexpr(NC):
                    if cutlass.const_expr(cc < 2):
                        self.st32(self.chunk(ra, cc, (4, 8)), mY, grow, cb + cc * 32)
                    else:
                        if not qi:
                            self.st32(self.chunk(ra, cc, (4, 8)), mY, grow, cb + cc * 32)
            return sc
        for cc in cutlass.range_constexpr(NC):
            if cutlass.const_expr(cc < 2):
                buf = self.acquire(warp_idx, sc)
                self.put(self.chunk(ra, cc, (4, 8)), True, 8, 0, stg, buf, lane)
                sc = self.push(tma_y, bSY, bGY, buf, mbase, cb // 32 + cc, sc)
            else:
                if not qi:
                    buf = self.acquire(warp_idx, sc)
                    self.put(self.chunk(ra, cc, (4, 8)), True, 8, 0, stg, buf, lane)
                    sc = self.push(tma_y, bSY, bGY, buf, mbase, cb // 32 + cc, sc)
        return sc

    @cute.jit
    def epi_f32_2p(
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
        mY,
        M,
    ):
        NC = self.cpw // 32
        if cutlass.const_expr(self.dfp):
            grow = mbase + lane
            for cc in cutlass.range_constexpr(NC):
                self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
                if grow < M:
                    self.st32(rv, mY, grow, nt * self.bn + u * self.cpw + cc * 32)
            return sc
        for cc in cutlass.range_constexpr(NC):
            buf = self.acquire(warp_idx, sc)
            self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
            self.put(rv, True, 8, 0, stg, buf, lane)
            sc = self.push(
                tma_y, bSY, bGY, buf, mbase, (nt * self.bn + u * self.cpw) // 32 + cc, sc
            )
        return sc

    @cute.jit
    def epi_gu(self, ra, nt, u, warp_idx, lane, stg, mbase, tma_y, bSY, bGY, tma_s, bSS, bGS, sc):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        buf = self.acquire(warp_idx, sc)
        for hh in cutlass.range_constexpr(2):
            o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
            for e in cutlass.range_constexpr(32):
                gt = ra[hh * 32 + e]
                den = 1.0 + cute.math.exp(-gt, fastmath=True)
                o[e] = gt * cute.arch.rcp_approx(den) * ra[(2 + hh) * 32 + e]
            ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
            ob.store(o.load().to(bf16))
            self.put(ob, False, 4, 4 * hh, stg, buf, lane)
        sc = self.push(tma_y, bSY, bGY, buf, mbase, nt * 2 + u, sc)
        return sc

    @cute.jit
    def epi_qkv(
        self,
        ra,
        nt,
        u,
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
        _scol = col0
        if is_k:
            _scol = col0 - self.gw
        s8 = cute.make_rmem_tensor(cute.make_layout(8), f32)
        for cc in cutlass.range_constexpr(NC):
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
        for c2 in cutlass.range_constexpr(NC // 2):
            buf = self.acquire(warp_idx, sc)
            for hh in cutlass.range_constexpr(2):
                cc = 2 * c2 + hh
                g = cute.make_rmem_tensor(cute.make_layout(32), f32)
                cute.autovec_copy(
                    cute.make_tensor(
                        g_smem + cute.assume(goff + gcol + cc * 32, divby=32), cute.make_layout(32)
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
    def ld32(self, tiled_t2r, tTR_t, tTR_c, ch, rv):
        rc = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, cutlass.Float32)
        cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, ch)], rc)
        for e in cutlass.range_constexpr(32):
            rv[e] = rc[e]

    @cute.jit
    def epi_gu_2p(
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
    ):
        f32 = cutlass.Float32
        bf16 = cutlass.BFloat16
        gb = 2 * tb
        ub = 4 + 2 * tb
        if half_item:
            ub = cutlass.Int32(2)
        gv = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        uv = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
        buf = self.acquire(warp_idx, sc)
        for hh in cutlass.range_constexpr(2):
            self.ld32(tiled_t2r, tTR_t, tTR_c, gb + hh, gv)
            self.ld32(tiled_t2r, tTR_t, tTR_c, ub + hh, uv)
            o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
            for e in cutlass.range_constexpr(32):
                gt = gv[e]
                den = 1.0 + cute.math.exp(-gt, fastmath=True)
                o[e] = gt * cute.arch.rcp_approx(den) * uv[e]
            ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
            ob.store(o.load().to(bf16))
            self.put(ob, False, 4, 4 * hh, stg, buf, lane)
        sc = self.push(tma_y, bSY, bGY, buf, mbase, nt * 2 + u, sc)
        return sc

    @cute.jit
    def epi_qkv_2p(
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
        _scol = col0
        if is_k:
            _scol = col0 - self.gw
        s8 = cute.make_rmem_tensor(cute.make_layout(8), f32)
        for cc in cutlass.range_constexpr(NC):
            self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
            for e in cutlass.range_constexpr(32):
                if cutlass.const_expr(cc == 0 and e < 8):
                    s8[e] = rv[e] * rv[e]
                else:
                    s8[e % 8] = s8[e % 8] + rv[e] * rv[e]
        ss = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]))
        rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
        if goff == 2 * DH:
            rn = cutlass.Float32(1.0)
        dcol = col0
        for c2 in cutlass.range_constexpr(NC // 2):
            buf = self.acquire(warp_idx, sc)
            for hh in cutlass.range_constexpr(2):
                cc = 2 * c2 + hh
                self.ld32(tiled_t2r, tTR_t, tTR_c, tb * NC + cc, rv)
                g = cute.make_rmem_tensor(cute.make_layout(32), f32)
                cute.autovec_copy(
                    cute.make_tensor(
                        g_smem + cute.assume(goff + gcol + cc * 32, divby=32), cute.make_layout(32)
                    ),
                    g,
                )
                o = cute.make_rmem_tensor(cute.make_layout((8, 4)), f32)
                for e in cutlass.range_constexpr(32):
                    o[e] = (rv[e] * rn) * g[e]
                ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), bf16)
                ob.store(o.load().to(bf16))
                self.put(ob, False, 4, 4 * hh, stg, buf, lane)
            sc = self.push(tma_y, bSY, bGY, buf, mbase, dcol // 64 + c2, sc)
        return sc

    @cute.jit
    def item_mt(self, tt, tiles_m, tiles_n, grp_m, F):
        ft = tt
        if cutlass.const_expr(self.tsplit):
            if tt >= F:
                ft = F + (tt - F) // self.sf
        mt, nt = self.tile_coords(ft, tiles_m, tiles_n, grp_m)
        return mt

    @cute.jit
    def convert_tail(self, mA2, mScr, tail_full, mt, rank, M, tidx, slot_tile):
        K2 = mA2.shape[1]
        ld = mScr.layout.stride[0]
        NQ = 128 * 8 * self.tt // (32 * EPI_WARPS)
        NB = 2 if (self.tsplit or self.nb2) and not self.odv_2p else (10 if NQ % 10 == 0 else 4)
        for bq in cutlass.range_constexpr(NQ // NB):
            vals = cute.make_rmem_tensor(cute.make_layout((8, NB)), cutlass.Float32)
            vals.fill(0.0)
            for i in cutlass.range_constexpr(NB):
                cidx = tidx + (bq * NB + i) * (32 * EPI_WARPS)
                j = cidx // (128 * 8)
                rem = cidx - j * (128 * 8)
                m = mt * 256 + rank * 128 + rem // 8
                k = j * 64 + (rem % 8) * 8
                if (k < K2) & (m < M):
                    src = cute.make_tensor(
                        mA2.iterator + cute.assume(m * K2 + k, divby=8), cute.make_layout(8)
                    )
                    cute.autovec_copy(src, vals[(None, i)])
            for i in cutlass.range_constexpr(NB):
                cidx = tidx + (bq * NB + i) * (32 * EPI_WARPS)
                j = cidx // (128 * 8)
                rem = cidx - j * (128 * 8)
                row = rem // 8
                k = j * 64 + (rem % 8) * 8
                if k < K2:
                    vb = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                    vb.store(vals[(None, i)].load().to(cutlass.BFloat16))
                    dst = cute.make_tensor(
                        mScr.iterator
                        + cute.assume((slot_tile * 256 + rank * 128 + row) * ld + k, divby=8),
                        cute.make_layout(8),
                    )
                    cute.autovec_copy(vb, dst)
        cute.arch.fence_proxy("async.global")
        cute.arch.mbarrier_arrive(tail_full)
        if cutlass.const_expr(self.reuse2):
            cute.arch.mbarrier_arrive(tail_full + 1)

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
        tma_w2h: cute.CopyAtom,
        mW2h_t: cute.Tensor,
        tma_sc: cute.CopyAtom,
        mSc_t: cute.Tensor,
        mScr: cute.Tensor,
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
        if warp_idx == TMA_WARP:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            tail_full: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32
            gains: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 3 * DH if self.phase == P_QKV else 4], 16
            ]
            ssum: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 2 * 2 * 128 if self.bn == 128 else 4], 16
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(Storage)
        a_bytes = cute.cosize(a_layout.outer) * 2
        b_bytes = cute.cosize(b_layout.outer) * 2
        region = smem.allocate(a_bytes + b_bytes, byte_alignment=1024)
        sA = cute.make_tensor(cute.recast_ptr(region, a_layout.inner, dtype=bf16), a_layout.outer)
        sB = cute.make_tensor(
            cute.recast_ptr(region + a_bytes, b_layout.inner, dtype=bf16), b_layout.outer
        )
        stg_region = region
        if cutlass.const_expr(self.stg_bytes > 0):
            stg_region = smem.allocate(self.stg_bytes, byte_alignment=1024)
        _g_smem = storage.gains.data_ptr()
        _ss_smem = storage.ssum.data_ptr()
        tail_full = storage.tail_full.data_ptr()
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
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * EPI_WARPS * 2),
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
        if cutlass.const_expr(self.tt > 0):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(tail_full, 32 * EPI_WARPS)
                    cute.arch.mbarrier_init(tail_full + 1, 32 * EPI_WARPS)
        pipeline.pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)
        gX = cute.local_tile(mX_t, cute.slice_(self.mma2, (None, 0, None)), (None, None))
        gW = cute.local_tile(mW_t, cute.slice_(self.mma2, (0, None, None)), (None, None))
        thr_mma = tiled_mma.get_slice(rank)
        tCgX = thr_mma.partition_A(gX)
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
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma2[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tW2gW2 = tWgW
        tXgSc = tXgX
        if cutlass.const_expr(self.tt > 0):
            gW2 = cute.local_tile(mW2_t, cute.slice_(self.mma2, (0, None, None)), (None, None))
            tCgW2 = thr_mma.partition_B(gW2)
            _, tW2gW2 = cpasync.tma_partition(
                tma_w2,
                bic[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgW2, 0, 3),
            )
            gSc = cute.local_tile(mSc_t, cute.slice_(self.mma2, (None, 0, None)), (None, None))
            tCgSc = thr_mma.partition_A(gSc)
            _, tXgSc = cpasync.tma_partition(
                tma_sc,
                bic[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgSc, 0, 3),
            )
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
        tW2gW2h = tW2gW2
        if cutlass.const_expr(self.tt > 0 and self.tsplit):
            gW2h = cute.local_tile(mW2h_t, cute.slice_(self.mma2h, (0, None, None)), (None, None))
            tCgW2h = tiled_mma_h.get_slice(rank).partition_B(gW2h)
            _, tW2gW2h = cpasync.tma_partition(
                tma_w2h,
                bic[1],
                b_cta_layout,
                cute.group_modes(sBh, 0, 3),
                cute.group_modes(tCgW2h, 0, 3),
            )
        acc_shape_e = tiled_mma_e.partition_shape_C((128, BN))
        tCtAccE_fake = tiled_mma_e.make_fragment_C(cute.append(acc_shape_e, 2))
        pipeline.pipeline_init_wait(cluster_shape_mn=(2, 1))
        KB = cute.size(tXgX, mode=[2])
        pre = cutlass.Int32(0)
        if warp_idx == TMA_WARP:
            mt0, nt0 = self.tile_coords(c, tiles_m, tiles_n, grp_m)
            pre = cutlass.min(KB, self.stages)
            for kb in cutlass.range(pre, unroll=1):
                h = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_w,
                    tWgW[(None, nt0, kb)],
                    tWsW[(None, h.index)],
                    tma_bar_ptr=h.barrier,
                    mcast_mask=b_mask,
                )
                cute.copy(
                    tma_x,
                    tXgX[(None, mt0, kb)],
                    tXsX[(None, h.index)],
                    tma_bar_ptr=h.barrier,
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
        if warp_idx == TMA_WARP:
            for it in cutlass.range(n_my, unroll=1):
                tt = c + it * ncl
                scr_idx = 2 * c + it % 2
                if cutlass.const_expr(self.reuse2 or self.reuse4):
                    scr_idx = 2 * c
                if cutlass.const_expr(self.tsplit):
                    ft = tt
                    hsel = cutlass.Int32(0)
                    if tt >= F:
                        ft = F + (tt - F) // self.sf
                        hsel = (tt - F) % self.sf
                    mt, nt = self.tile_coords(ft, tiles_m, tiles_n, grp_m)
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
                            )
                            cute.copy(
                                tma_x,
                                tXgX[(None, mt, kb)],
                                tXsX[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=a_mask,
                            )
                        if cutlass.const_expr(self.tt > 0):
                            cute.arch.mbarrier_wait(tail_full + it % 2, (it // 2) & 1)
                        for j in cutlass.range_constexpr(self.tt):
                            h = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_w2,
                                tW2gW2[(None, nt, j)],
                                tWsW[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=b_mask,
                            )
                            cute.copy(
                                tma_sc,
                                tXgSc[(None, scr_idx, j)],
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
                            )
                            cute.copy(
                                tma_x,
                                tXgX[(None, mt, kb)],
                                tXsX[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=a_mask,
                            )
                        if cutlass.const_expr(self.tt > 0):
                            cute.arch.mbarrier_wait(tail_full + it % 2, (it // 2) & 1)
                        for j in cutlass.range_constexpr(self.tt):
                            h = ab_producer.acquire_and_advance(expected_tx=tx_h)
                            cute.copy(
                                tma_w2h,
                                tW2gW2h[(None, self.sf * nt + hsel, j)],
                                tWsWh[(None, self.sf * h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=b_mask,
                            )
                            cute.copy(
                                tma_sc,
                                tXgSc[(None, scr_idx, j)],
                                tXsX[(None, h.index)],
                                tma_bar_ptr=h.barrier,
                                mcast_mask=a_mask,
                            )
                else:
                    mt, nt = self.tile_coords(tt, tiles_m, tiles_n, grp_m)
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
                        )
                        cute.copy(
                            tma_x,
                            tXgX[(None, mt, kb)],
                            tXsX[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                if cutlass.const_expr(not self.tsplit):
                    if cutlass.const_expr(self.tt > 0):
                        if cutlass.const_expr(self.reuse4):
                            if it == 0:
                                cute.arch.mbarrier_wait(tail_full, 0)
                        else:
                            cute.arch.mbarrier_wait(tail_full + it % 2, (it // 2) & 1)
                    for j in cutlass.range_constexpr(self.tt):
                        h = ab_producer.acquire_and_advance()
                        cute.copy(
                            tma_w2,
                            tW2gW2[(None, nt, j)],
                            tWsW[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                        )
                        cute.copy(
                            tma_sc,
                            tXgSc[(None, scr_idx, j)],
                            tXsX[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
            ab_producer.tail()
        if warp_idx == MMA_WARP:
            tmem_ptr = tmem.retrieve_ptr(f32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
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
                            if cutlass.const_expr(self.tt > 0):
                                for j in cutlass.range_constexpr(self.tt):
                                    h = ab_consumer.wait_and_advance()
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    for kk in cutlass.range_constexpr(
                                        self.tk_last if j == self.tt - 1 else 4
                                    ):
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
                            if cutlass.const_expr(self.tt > 0):
                                for j in cutlass.range_constexpr(self.tt):
                                    h = ab_consumer.wait_and_advance()
                                    tiled_mma_h.set(tcgen05.Field.ACCUMULATE, True)
                                    for kk in cutlass.range_constexpr(
                                        self.tk_last if j == self.tt - 1 else 4
                                    ):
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
                    if cutlass.const_expr(self.tt > 0 and not self.tsplit):
                        for j in cutlass.range_constexpr(self.tt):
                            h = ab_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            tail_mma_k = self.tk_last if j == self.tt - 1 else 4
                            for kk in cutlass.range_constexpr(tail_mma_k):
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
            _row = quad * 32 + lane
            stg = stg_region
            if cutlass.const_expr(self.odv_2p):
                stg = region
            tmem_ptr_e = tmem.retrieve_ptr(f32)
            tAcc = cute.make_tensor(tmem_ptr_e, tCtAccE_fake.layout)
            copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), f32)
            y32 = self.phase == P_ODV or self.phase == P_DOWN
            ydt = f32 if y32 else bf16
            sY = cute.make_tensor(cute.recast_ptr(stg, epi_y.inner, dtype=ydt), epi_y.outer)
            bSY, bGY = cpasync.tma_partition(
                tma_y,
                0,
                cute.make_layout(1),
                cute.group_modes(sY, 0, 2),
                cute.group_modes(cute.flat_divide(mY_t, (32, STG_ROW * 8 // ydt.width)), 0, 2),
            )
            _bSS = bSY
            _bGS = bGY
            sc = cutlass.Int32(0)
            cidx = cute.make_identity_tensor((128, BN))
            M = mX_t.shape[0]
            if cutlass.const_expr(self.tt > 0):
                if n_my > 0:
                    self.convert_tail(
                        mA2,
                        mScr,
                        tail_full,
                        self.item_mt(c, tiles_m, tiles_n, grp_m, F),
                        rank,
                        M,
                        tidx,
                        2 * c,
                    )
            NC = CPW // 32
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
                    mt, nt = self.tile_coords(ft, tiles_m, tiles_n, grp_m)
                else:
                    mt, nt = self.tile_coords(tt, tiles_m, tiles_n, grp_m)
                mbase = mt * 256 + rank * 128 + quad * 32
                cb = nt * self.bn + u * self.cpw
                qi = cutlass.Boolean(False)
                if cutlass.const_expr(self.split4):
                    if tt >= F:
                        cb = nt * self.bn + hsel * 64
                        qi = cutlass.Boolean(True)
                if cutlass.const_expr(self.tt > 0):
                    if cutlass.const_expr(not self.reuse2 and not self.reuse4):
                        if it + 1 < n_my:
                            nslot = (it + 1) % 2
                            self.convert_tail(
                                mA2,
                                mScr,
                                tail_full + nslot,
                                self.item_mt(tt + ncl, tiles_m, tiles_n, grp_m, F),
                                rank,
                                M,
                                tidx,
                                2 * c + nslot,
                            )
                acc_c = acc_consumer.wait_and_advance()
                if cutlass.const_expr(self.odv_2p):
                    if it == n_my - 1:
                        sc = cutlass.Int32(LBASE)
                tAcc0 = tAcc[((None, None), 0, 0, acc_c.index)]
                epi = cute.flat_divide(tAcc0, (128, 32))
                tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(tidx % 128)
                tTR_t = thr_t2r.partition_S(epi)
                tTR_c = thr_t2r.partition_D(cute.flat_divide(cidx, (128, 32)))
                if cutlass.const_expr(self.two_pass):
                    rv = cute.make_rmem_tensor(cute.make_layout((4, 8)), f32)
                    if cutlass.const_expr(self.tsplit):
                        if active:
                            sc = self.epi_f32_2p(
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
                                mY,
                                M,
                            )
                    else:
                        sc = self.epi_f32_2p(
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
                            mY,
                            M,
                        )
                    cute.arch.fence_view_async_tmem_load()
                    acc_c.release()
                else:
                    ra = cute.make_rmem_tensor(cute.make_layout(CPW), f32)
                    c0 = tb * NC
                    c1 = c0 + 2
                    if cutlass.const_expr(self.tsplit):
                        if active:
                            self.ld_all(tiled_t2r, tTR_t, tTR_c, c0, c1, ra)
                    else:
                        self.ld_all(tiled_t2r, tTR_t, tTR_c, c0, c1, ra)
                    cute.arch.fence_view_async_tmem_load()
                    acc_c.release()
                    if cutlass.const_expr(self.tsplit):
                        if active:
                            sc = self.epi_f32(
                                ra, cb, qi, warp_idx, lane, stg, mbase, tma_y, bSY, bGY, sc, mY, M
                            )
                    else:
                        sc = self.epi_f32(
                            ra, cb, qi, warp_idx, lane, stg, mbase, tma_y, bSY, bGY, sc, mY, M
                        )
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
DFP = True
SPLIT4 = True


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
    lp=False,
):
    M, K = a.shape
    N = w.shape[0]
    gw = (N - 3 * hq * DH) // 2 if phase == P_QKV else 0
    k2 = a2.shape[1] if phase == P_ODV else 0
    tt = (k2 + BK - 1) // BK if k2 else 0
    tk_last = (k2 - (tt - 1) * BK + 15) // 16 if tt else 4
    KB = (K + BK - 1) // BK
    if not nbuf:
        nbuf = 1
    dfp = (
        DFP
        and phase == P_ODV
        and (N >= 2048 or (N <= 768 and M >= 8192) or (N == 1280 and M >= 4096))
        and (K >= 2048 or M >= 8192)
    )
    obj_probe = MidGemm(phase, bn, 2, nbuf=nbuf, dfp=dfp, k2=k2, tt=tt, tk_last=tk_last, gw=gw)
    misc = SMEM_MISC + (2048 if bn == 128 else 0)
    stages = max(2, min(KB, (SMEM_BUDGET - obj_probe.stg_bytes - misc) // obj_probe.stage_bytes))
    if phase == P_GU and M >= 12288 and K >= 2048:
        stages = min(stages, 5)
    tsplit = TSPLIT and bn == 256
    ncl = _ncl()
    if tsplit:
        tiles = (N // bn) * ((M + 255) // 256)
        rounds = (tiles + ncl - 1) // ncl
        tail = tiles - (rounds - 1) * ncl
        tsplit = rounds >= 2 and 2 * tail <= ncl
    split4 = False
    quarter_row = (N == 1280 and M in (4096, 8192, 12288) and K > 1536) or (
        N == 2048 and M == 2560 and K > 1536
    )
    if tsplit and phase == P_ODV and SPLIT4 and quarter_row and 4 * tail <= ncl:
        split4 = True
    if phase == P_QKV and save and M == 8192 and K == 512:
        tsplit = False
    odv_2p = phase == P_ODV and K < 2048 and M == 8192 and N >= 2048
    reuse2 = phase == P_ODV and M == 4096 and N == 2048
    reuse4 = phase == P_ODV and K < 2048 and M == 8192 and N == 2048
    if reuse4:
        tsplit = False
    if phase == P_ODV and K < 2048 and not odv_2p:
        tsplit = False
    split4 = split4 and tsplit
    nb2 = (
        phase == P_ODV
        and tsplit
        and K >= 2048
        and ((M == 12288 and N == 512) or (M == 8192 and N == 2048))
    )
    key = (
        phase,
        bn,
        stages,
        bool(scatter),
        bool(save),
        nbuf,
        tsplit,
        odv_2p,
        dfp,
        reuse2,
        reuse4,
        split4,
        nb2,
        lp,
        k2,
        tt,
        tk_last,
        gw,
    )
    if s is None:
        s = y
    scr = a
    if a2 is None:
        a2, w2 = a, w
    else:
        scr = torch.empty((_ncl() * 512, a2.shape[1]), dtype=torch.bfloat16, device=a.device)
    args = (
        _ct(a),
        _ct(w),
        from_dlpack(g_q, assumed_align=16),
        from_dlpack(g_k, assumed_align=16),
        _ct(y, 32),
        _ct(s),
        _ct(a2),
        _ct(w2),
        _ct(scr),
        cutlass.Int32(hq),
        cutlass.Float32(eps),
        cutlass.Int32(ncl),
        cutlass.Int32(_grp(phase, M, N, K, nfast)),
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
                odv_2p,
                dfp,
                reuse2,
                reuse4,
                split4,
                nb2,
                lp,
                k2,
                tt,
                tk_last,
                gw,
            ),
            *args,
        )
        _compiled[key] = fn
    fn(*args)


def run_o_dv(o, dmom, w_o, w_dv, y, *, bn=256, nfast=True, pdl=False):
    g = _ones(o.device)
    _launch(
        P_ODV,
        o,
        w_o,
        g,
        g,
        y,
        None,
        24,
        1e-6,
        bn,
        False,
        False,
        a2=dmom,
        w2=w_dv,
        nfast=nfast,
        lp=bool(pdl),
    )
