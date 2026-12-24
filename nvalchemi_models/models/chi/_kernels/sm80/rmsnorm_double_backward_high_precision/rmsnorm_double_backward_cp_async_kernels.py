# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm double backward (fp32 opmath), ONE CuTe DSL source for the hidden (H = 1) and head (H > 1) kinds.

Per row x (length N = DH), gain g, r = the forward's saved rstd, xh = x r, u = g dy:
    A = mean(ddx xh), B = mean(u ddx), c = mean(u xh), W = mean(ddg dy xh)
    d_dy = r g (ddx - A xh) + ddg xh
    dx2  = K1 x + K2 ddx + K3 u + r ddg dy,  K1 = r^3 (3 r^2 a c' - b) - r^3 w',  K2 = -r^3 c',  K3 = -r^3 a
           (a, b, c', w' = the plain row means of ddx x, u ddx, u x, ddg dy x)
    dg2  = sum over rows of r dy (ddx - A xh)

Kernel 1 (rows): persistent CTAs stride over most row groups (rows-per-CTA x threads-per-row derived from N); the rest
go to small tail CTAs that the block scheduler hands to whichever SMs finish first (SMs stream at different rates).
Rows stream through per-thread cp.async rings in shared memory (each thread reads back only the 16-byte chunks it
copied, so the rings need no barriers) in two phases: ddx runs DDX_AHEAD row groups ahead; once a row's ddx has landed,
a vote over the row decides whether its x / dy / rstd are fetched (one group ahead).  With has_ddg == 0 a row whose ddx
is all zero has A = B = 0 and d_dy = dx2 = 0 and adds nothing to dg2 exactly, so its x / dy are never read and zeros
are stored.  Row sums are fp32 4-element partials accumulated in fp64; the elementwise outputs are fp32; dg2
accumulates per thread in fp32 and leaves the CTA as one fixed-order partial row.
Kernel 2 (finalize): fixed-order fp64 column sums of the per-CTA partials.  No atomics: bitwise deterministic.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Float64, Int32, Int64, const_expr

NV_TARGET = 4  # 16-byte vectors per thread per row
CTA_THREADS = 128  # threads per CTA (rows per CTA iteration = CTA_THREADS / threads-per-row)
CTAS_PER_SM = 2  # resident CTAs per SM (a dispatched tail CTA starts beside a still-streaming one)
DDX_AHEAD = 3  # ddx is fetched this many row groups ahead (x / dy one group ahead)
TAIL_FRAC = 0.08  # share of row groups left to scheduler-balanced tail CTAs
TAIL_GROUPS = 8  # row groups per tail CTA
FIN_COLS = 32  # finalize: columns per CTA (one 128-byte segment per partial row)
FIN_GROUPS = 32  # finalize: partial-row groups per CTA
FIN_UNROLL = 8  # finalize: independent loads in flight per thread
OUT_POLICY = 0x14F0000000000000  # L2 cache policy for output stores (evict_last)
NORMAL_POLICY = 0x1000000000000000  # default L2 eviction priority for late tail stores


def _pow2_floor(v):
    return 1 << (max(int(v), 1).bit_length() - 1)


class NormDblBwd:
    def __init__(self, n: int, has_ddg: bool, dtype=Float32):
        self.dtype = dtype
        self.N = n
        self.has_ddg = has_ddg
        self.skip = not has_ddg  # all-zero ddx rows are dead only without the ddg terms
        self.vec = 128 // dtype.width  # elements per 16-byte vector
        nvec = n // self.vec  # vectors per row
        self.nvec = nvec
        self.tpr = min(_pow2_floor(nvec // NV_TARGET), 1024) if nvec >= NV_TARGET else 1
        self.nv = -(-nvec // self.tpr)  # vectors per thread (the last may be masked)
        self.ragged = nvec % self.tpr != 0
        self.threads = max(self.tpr, CTA_THREADS)
        self.rpc = self.threads // self.tpr  # rows per CTA iteration
        self.lanes = min(self.tpr, 32)  # lanes of one row inside a warp
        self.wpr = max(self.tpr // 32, 1)  # warps per row
        self.np = (
            self.nv if self.wpr == 1 else 1
        )  # carried ddx vectors: all for short rows, first otherwise
        self.nq = 4 if has_ddg else 3  # row reductions
        self.sd = DDX_AHEAD + 1  # ddx ring stages
        self.sx = 2  # x / dy ring stages
        self.bfly = [self.lanes >> (k + 1) for k in range(self.lanes.bit_length() - 1)]
        # resident CTAs per SM the shared-memory footprint allows (sm_80: 164 KB per SM, 1 KB reserved per CTA)
        self.ctas_per_sm = max(1, min(CTAS_PER_SM, (164 * 1024) // (self.smem_bytes() + 1024)))

    def smem_bytes(self):
        eb = self.dtype.width // 8
        chunk = self.threads * self.vec * self.nv * eb
        ring = self.sd * chunk + self.sx * 2 * chunk + self.sx * self.threads * 4
        red = (
            2 * self.nq * self.rpc * self.wpr * 8 + 2 * self.rpc * self.wpr * 4
            if self.wpr > 1
            else 0
        )
        dg = self.rpc * self.N * 4 if self.rpc > 1 else 0
        return max(ring, dg) + red + 512

    @cute.jit
    def __call__(
        self,
        pDy: cute.Pointer,
        pX: cute.Pointer,
        pG: cute.Pointer,
        pDdx: cute.Pointer,
        pDdg: cute.Pointer,
        pRstd: cute.Pointer,
        pDdy: cute.Pointer,
        pDx2: cute.Pointer,
        pWs: cute.Pointer,
        pDg2: cute.Pointer,
        M: Int32,
        H: Int32,
        RS: Int64,
        HS: Int64,
        grid: Int32,
        n_pers: Int32,
        n_bulk: Int32,
        stream: cuda.CUstream,
    ):
        N, V, TPR, NV = self.N, self.vec, self.tpr, self.nv
        RS = cute.assume(RS, divby=V)
        HS = cute.assume(HS, divby=V)
        R = M * H
        # strided x / ddx: (token, head, lane, vec-element, vec-index)
        lx = cute.make_layout((M, H, TPR, V, NV), stride=(RS, HS, V, 1, TPR * V))
        mX = cute.make_tensor(pX, lx)
        mDdx = cute.make_tensor(pDdx, lx)
        # contiguous rows: (row, lane, vec-element, vec-index)
        lc = cute.make_layout((R, TPR, V, NV), stride=(N, V, 1, TPR * V))
        mDy = cute.make_tensor(pDy, lc)
        mDdy = cute.make_tensor(pDdy, lc)
        mDx2 = cute.make_tensor(pDx2, lc)
        lcol = cute.make_layout((TPR, V, NV), stride=(V, 1, TPR * V))
        mG = cute.make_tensor(pG, lcol)
        mDdg = cute.make_tensor(pDdg, lcol)
        mRstd = cute.make_tensor(pRstd, cute.make_layout((R, 1), stride=(1, 1)))
        mWs = cute.make_tensor(pWs, cute.make_layout((grid, N), stride=(N, 1)))
        mWsv = cute.make_tensor(
            pWs, cute.make_layout((grid, TPR, V, NV), stride=(N, V, 1, TPR * V))
        )
        mDg2 = cute.make_tensor(pDg2, cute.make_layout(N))
        self.row_kernel(
            mDy, mX, mG, mDdx, mDdg, mRstd, mDdy, mDx2, mWs, mWsv, R, H, n_pers, n_bulk
        ).launch(
            grid=[grid, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            min_blocks_per_mp=self.ctas_per_sm,
        )
        self.fin_kernel(mWs, mDg2, grid).launch(
            grid=[(N + FIN_COLS - 1) // FIN_COLS, 1, 1],
            block=[FIN_COLS * FIN_GROUPS, 1, 1],
            smem=FIN_GROUPS * FIN_COLS * 8 + 64,
            stream=stream,
        )

    # ------------------------------------------------------------------------------------------ helpers
    @cute.jit
    def load_vec(self, src: cute.Tensor, dst: cute.Tensor):
        """One 16-byte load of storage-dtype elements into an fp32 opmath fragment (the one load helper)."""
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), src.element_type, num_bits_per_copy=128
        )
        if const_expr(src.element_type == Float32):
            cute.copy(atom, src, dst)
        else:
            tmp = cute.make_rmem_tensor(dst.shape, src.element_type)
            cute.copy(atom, src, tmp)
            dst.store(tmp.load().to(Float32))

    @cute.jit
    def store_vec(self, src: cute.Tensor, dst: cute.Tensor):
        """Round an fp32 opmath fragment to the storage dtype; one 16-byte store (the one store helper)."""
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), dst.element_type, num_bits_per_copy=128
        )
        if const_expr(dst.element_type == Float32):
            cute.copy(atom, src, dst)
        else:
            tmp = cute.make_rmem_tensor(src.shape, dst.element_type)
            tmp.store(src.load().to(dst.element_type))
            cute.copy(atom, tmp, dst)

    @cute.jit
    def store_out(self, src: cute.Tensor, dst: cute.Tensor, policy: Int64):
        """One 16-byte output store with an explicit L2 eviction policy."""
        atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), dst.element_type, num_bits_per_copy=128)
        if const_expr(dst.element_type == Float32):
            cute.copy(atom, src, dst, cache_policy=policy)
        else:
            tmp = cute.make_rmem_tensor(src.shape, dst.element_type)
            tmp.store(src.load().to(dst.element_type))
            cute.copy(atom, tmp, dst, cache_policy=policy)

    @cute.jit
    def async_vec(self, src: cute.Tensor, dst: cute.Tensor):
        """16-byte cp.async (L2 only) into this thread's own slot of a ring."""
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
            self.dtype,
            num_bits_per_copy=128,
        )
        cute.copy(atom, src, dst)

    @cute.jit
    def async_scalar(self, src: cute.Tensor, dst: cute.Tensor):
        atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=32)
        cute.copy(atom, src, dst)

    @cute.jit
    def in_row(self, v, j):
        """Whether this thread's vector v exists (only the last vector of a ragged row can be missing)."""
        res = True
        if const_expr(self.ragged and v == self.nv - 1):
            res = v * self.tpr + j < self.nvec
        return res

    @cute.jit
    def issue_ddx(
        self,
        row: Int32,
        live: Boolean,
        H: Int32,
        j: Int32,
        tidx: Int32,
        mDdx: cute.Tensor,
        sDdx: cute.Tensor,
        st: Int32,
    ):
        """Phase 1: this thread's ddx chunks of `row` into ddx stage `st` (one commit group, possibly empty)."""
        if live:
            tok = row // H
            hd = row - tok * H
            for v in cutlass.range_constexpr(self.nv):
                if self.in_row(v, j):
                    self.async_vec(mDdx[tok, hd, j, None, v], sDdx[None, v, tidx, st])
        cute.arch.cp_async_commit_group()

    @cute.jit
    def issue_xdy(
        self,
        row: Int32,
        live: Boolean,
        H: Int32,
        j: Int32,
        tidx: Int32,
        mX: cute.Tensor,
        mDy: cute.Tensor,
        mRstd: cute.Tensor,
        sXy: cute.Tensor,
        sRstd: cute.Tensor,
        st: Int32,
    ):
        """Phase 2: this thread's x / dy chunks of a live `row` into x / dy stage `st` (one commit group)."""
        if live:
            tok = row // H
            hd = row - tok * H
            for v in cutlass.range_constexpr(self.nv):
                if self.in_row(v, j):
                    self.async_vec(mX[tok, hd, j, None, v], sXy[None, v, tidx, 0, st])
                    self.async_vec(mDy[row, j, None, v], sXy[None, v, tidx, 1, st])
            self.async_scalar(mRstd[row, None], sRstd[None, tidx, st])
        cute.arch.cp_async_commit_group()

    @cute.jit
    def row_live(
        self,
        row: Int32,
        R: Int32,
        j: Int32,
        tidx: Int32,
        lane: Int32,
        sDdx: cute.Tensor,
        st: Int32,
        sVote: cute.Tensor,
        slot: Int32,
        vb: Int32,
        probe: cute.Tensor,
        active: Boolean,
    ):
        """Vote of this row's lanes: does the row (valid, with landed ddx in stage st) have any nonzero ddx?  Lanes of
        one row share the answer; with several warps per row the per-warp votes go through sVote (read after the
        caller's barrier)."""
        local = (row < R) & active
        res = local
        if const_expr(self.skip):
            nz = Boolean(False)
            res = Boolean(False)
            if const_expr(self.wpr > 1):
                if local & self.in_row(0, j):
                    self.load_vec(sDdx[None, 0, tidx, st], probe[None, 0])
                    for e in cutlass.range_constexpr(self.vec):
                        nz = nz | (probe[e, 0] != Float32(0.0))
                # Multi-warp rows use an early first-vector probe; almost every live subgroup avoids later vote reads.
                res = cute.arch.vote_any_sync(nz)
                if const_expr(self.nv > 1):
                    for v in cutlass.range_constexpr(1, self.nv):
                        if local & (res == Boolean(False)):
                            if self.in_row(v, j):
                                tv = cute.make_rmem_tensor((self.vec,), Float32)
                                self.load_vec(sDdx[None, v, tidx, st], tv)
                                for e in cutlass.range_constexpr(self.vec):
                                    nz = nz | (tv[e] != Float32(0.0))
                    res = cute.arch.vote_any_sync(nz)
            else:
                # Several short rows share a warp.  One segmented ballot after a straight scan is cheaper than two.
                if local:
                    for v in cutlass.range_constexpr(self.nv):
                        if self.in_row(v, j):
                            self.load_vec(sDdx[None, v, tidx, st], probe[None, v])
                            for e in cutlass.range_constexpr(self.vec):
                                nz = nz | (probe[e, v] != Float32(0.0))
                ballot = cute.arch.vote_ballot_sync(nz)
                gmask = Int32((1 << self.lanes) - 1) << ((lane // self.lanes) * self.lanes)
                res = (ballot & gmask) != Int32(0)
        else:
            if const_expr(self.lanes == 32):
                res = cute.arch.vote_any_sync(local)
            else:
                ballot = cute.arch.vote_ballot_sync(local)
                gmask = Int32((1 << self.lanes) - 1) << ((lane // self.lanes) * self.lanes)
                res = (ballot & gmask) != Int32(0)
        if const_expr(self.wpr > 1):
            if lane == 0:
                sVote[j // 32, slot, vb] = Int32(res)
        return res

    # ------------------------------------------------------------------------------------------ kernel 1
    @cute.kernel
    def row_kernel(
        self,
        mDy: cute.Tensor,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDdx: cute.Tensor,
        mDdg: cute.Tensor,
        mRstd: cute.Tensor,
        mDdy: cute.Tensor,
        mDx2: cute.Tensor,
        mWs: cute.Tensor,
        mWsv: cute.Tensor,
        R: Int32,
        H: Int32,
        n_pers: Int32,
        n_bulk: Int32,
    ):
        N, V, TPR, NV, RPC, NQ = self.N, self.vec, self.tpr, self.nv, self.rpc, self.nq
        WPR, HAS_DDG, T, SD, SX = self.wpr, self.has_ddg, self.threads, self.sd, self.sx
        DA = DDX_AHEAD
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        slot = tidx // TPR
        j = tidx - slot * TPR

        smem = cutlass.utils.SmemAllocator()
        sRed = None
        sVote = None
        if const_expr(WPR > 1):
            sRed = smem.allocate_tensor(
                Float64,
                cute.make_layout((NQ, RPC, WPR, 2), stride=(RPC * WPR, WPR, 1, NQ * RPC * WPR)),
                byte_alignment=16,
            )
            sVote = smem.allocate_tensor(
                Int32,
                cute.make_layout((WPR, RPC, 2), stride=(1, WPR, WPR * RPC)),
                byte_alignment=16,
            )
        # rings: (vec-elem, vec-idx, thread, [tensor,] stage); a thread reads back only the chunks it copied
        csz = V * NV * T
        sDdx = smem.allocate_tensor(
            self.dtype,
            cute.make_layout((V, NV, T, SD), stride=(1, V * T, V, csz)),
            byte_alignment=128,
        )
        sXy = smem.allocate_tensor(
            self.dtype,
            cute.make_layout((V, NV, T, 2, SX), stride=(1, V * T, V, csz, 2 * csz)),
            byte_alignment=128,
        )

        sRstd = smem.allocate_tensor(
            Float32, cute.make_layout((1, T, SX), stride=(1, 1, T)), byte_alignment=16
        )

        n_groups = (R + RPC - 1) // RPC
        # row-group schedule g0, g0 + gstep, ... < g1: persistent CTAs (bidx < n_pers) stride over the bulk groups;
        # each tail CTA takes TAIL_GROUPS consecutive groups of the remainder (the block scheduler hands tail CTAs to
        # whichever SMs free up first); a CTA's row set depends only on its index
        g0 = bidx
        g1 = n_bulk
        gstep = n_pers
        if bidx >= n_pers:
            g0 = n_bulk + (bidx - n_pers) * TAIL_GROUPS
            g1 = cutlass.min(g0 + TAIL_GROUPS, n_groups)
            gstep = Int32(1)
        cnt = (g1 - g0 + gstep - 1) // gstep
        out_policy = Int64(OUT_POLICY)
        if bidx >= n_pers:
            out_policy = Int64(NORMAL_POLICY)

        # The first ddx vector loaded for a live-row probe is carried to the row's compute iteration.  This avoids
        # rereading that vector from shared memory while retaining the x/dy prefetch overlap.
        rDdx = cute.make_rmem_tensor((V, NV), Float32)
        rProbe = cute.make_rmem_tensor((V, self.np), Float32)
        rProbe.fill(0.0)

        # prologue: ddx of the first DA groups, then the vote and x / dy of group 0
        for s in cutlass.range_constexpr(DA):
            self.issue_ddx(
                (g0 + s * gstep) * RPC + slot,
                (Int32(s) < cnt) & ((g0 + s * gstep) * RPC + slot < R),
                H,
                j,
                tidx,
                mDdx,
                sDdx,
                Int32(s),
            )
        cute.arch.cp_async_wait_group(DA - 1)
        row0 = g0 * RPC + slot
        live_cur = self.row_live(
            row0, R, j, tidx, lane, sDdx, Int32(0), sVote, slot, Int32(0), rProbe, cnt > 0
        )
        if const_expr(WPR > 1):
            cute.arch.barrier()
            vv = sVote[0, slot, 0]
            for k in cutlass.range_constexpr(1, WPR):
                vv = vv | sVote[k, slot, 0]
            live_cur = vv != Int32(0)
        self.issue_xdy(row0, live_cur & (cnt > 0), H, j, tidx, mX, mDy, mRstd, sXy, sRstd, Int32(0))

        rG = cute.make_rmem_tensor((V, NV), Float32)
        rDdg = cute.make_rmem_tensor((V, NV), Float32)
        rG.fill(0.0)
        rDdg.fill(0.0)
        for v in cutlass.range_constexpr(NV):
            if self.in_row(v, j):
                self.load_vec(mG[j, None, v], rG[None, v])
                if const_expr(HAS_DDG):
                    self.load_vec(mDdg[j, None, v], rDdg[None, v])

        rX = cute.make_rmem_tensor((V, NV), Float32)
        rDy = cute.make_rmem_tensor((V, NV), Float32)
        acc = cute.make_rmem_tensor((V, NV), Float32)
        acc.fill(0.0)
        inv_n = Float64(1.0 / N)

        vb = Int32(1)
        d_cur = Int32(0)  # ddx stage of group k
        d_nxt = Int32(1)  # ddx stage of group k + 1
        d_iss = Int32(DA)  # ddx stage of group k + DA
        x_cur = Int32(0)  # x / dy stage of group k
        for k in cutlass.range(cnt):
            if const_expr(self.skip):
                if const_expr(WPR == 1):
                    rDdx.store(rProbe.load())
                else:
                    rDdx[None, 0].store(rProbe[None, 0].load())
            gi = g0 + k * gstep
            row = gi * RPC + slot
            # phase 1 for group k + DA; then group k's x / dy (and group k + 1's ddx) have landed
            ga = gi + DA * gstep
            self.issue_ddx(
                ga * RPC + slot,
                (k + DA < cnt) & (ga * RPC + slot < R),
                H,
                j,
                tidx,
                mDdx,
                sDdx,
                d_iss,
            )
            cute.arch.cp_async_wait_group(1)
            gn = gi + gstep
            row_n = gn * RPC + slot
            live_n = self.row_live(
                row_n, R, j, tidx, lane, sDdx, d_nxt, sVote, slot, vb, rProbe, k + 1 < cnt
            )
            live_n = live_n & (k + 1 < cnt)

            # ---- row sums of group k: fp32 4-element partials, fp64 accumulation
            sa = Float64(0.0)
            sb = Float64(0.0)
            sc = Float64(0.0)
            sw = Float64(0.0)
            r = Float32(0.0)
            if live_cur:
                r = sRstd[0, tidx, x_cur]
            if live_cur:
                for v in cutlass.range_constexpr(NV):
                    if self.in_row(v, j):
                        self.load_vec(sXy[None, v, tidx, 0, x_cur], rX[None, v])
                        self.load_vec(sXy[None, v, tidx, 1, x_cur], rDy[None, v])
                        if const_expr((not self.skip) or (WPR > 1 and v > 0)):
                            self.load_vec(sDdx[None, v, tidx, d_cur], rDdx[None, v])
                    else:
                        rX[None, v].fill(0.0)
                        rDy[None, v].fill(0.0)
                        rDdx[None, v].fill(0.0)
                for v in cutlass.range_constexpr(NV):
                    pa = Float32(0.0)
                    pb = Float32(0.0)
                    pc = Float32(0.0)
                    pw = Float32(0.0)
                    for e in cutlass.range_constexpr(V):
                        xv = rX[e, v]
                        dv = rDy[e, v]
                        u = rG[e, v] * dv
                        pa = cute.fma(rDdx[e, v], xv, pa)
                        pb = cute.fma(u, rDdx[e, v], pb)
                        pc = cute.fma(u, xv, pc)
                        if const_expr(HAS_DDG):
                            pw = cute.fma(rDdg[e, v] * dv, xv, pw)
                    sa = sa + Float64(pa)
                    sb = sb + Float64(pb)
                    sc = sc + Float64(pc)
                    if const_expr(HAS_DDG):
                        sw = sw + Float64(pw)
            # Butterfly over the row's lanes; dead logical rows contribute zero while keeping shuffles convergent.
            for off in self.bfly:
                sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=off)
                sb = sb + cute.arch.shuffle_sync_bfly(sb, offset=off)
                sc = sc + cute.arch.shuffle_sync_bfly(sc, offset=off)
                if const_expr(HAS_DDG):
                    sw = sw + cute.arch.shuffle_sync_bfly(sw, offset=off)
            if const_expr(WPR > 1):
                if lane == 0:
                    sRed[0, slot, j // 32, vb] = sa
                    sRed[1, slot, j // 32, vb] = sb
                    sRed[2, slot, j // 32, vb] = sc
                    if const_expr(HAS_DDG):
                        sRed[3, slot, j // 32, vb] = sw
                cute.arch.barrier()
                vv = sVote[0, slot, vb]
                for q in cutlass.range_constexpr(1, WPR):
                    vv = vv | sVote[q, slot, vb]
                live_n = (vv != Int32(0)) & (k + 1 < cnt)
            # phase 2 for group k + 1
            self.issue_xdy(row_n, live_n, H, j, tidx, mX, mDy, mRstd, sXy, sRstd, x_cur ^ 1)

            if live_cur:
                if const_expr(WPR > 1):
                    sa = sRed[0, slot, 0, vb]
                    sb = sRed[1, slot, 0, vb]
                    sc = sRed[2, slot, 0, vb]
                    if const_expr(HAS_DDG):
                        sw = sRed[3, slot, 0, vb]
                    for q in cutlass.range_constexpr(1, WPR):
                        sa = sa + sRed[0, slot, q, vb]
                        sb = sb + sRed[1, slot, q, vb]
                        sc = sc + sRed[2, slot, q, vb]
                        if const_expr(HAS_DDG):
                            sw = sw + sRed[3, slot, q, vb]
                # ---- row coefficients (fp64), rounded once to fp32
                r64 = Float64(r)
                r2 = r64 * r64
                r3 = r2 * r64
                ma = sa * inv_n
                mb = sb * inv_n
                mc = sc * inv_n
                k1 = r3 * (Float64(3.0) * r2 * ma * mc - mb)
                if const_expr(HAS_DDG):
                    k1 = k1 - r3 * (sw * inv_n)
                ncx = Float32(-r2 * ma)
                k1f = Float32(k1)
                k2f = Float32(-r3 * mc)
                k3f = Float32(-r3 * ma)
                # ---- elementwise (fp32): rX <- d_dy, rDy <- dx2
                for v in cutlass.range_constexpr(NV):
                    for e in cutlass.range_constexpr(V):
                        xv = rX[e, v]
                        dv = rDy[e, v]
                        ddv = rDdx[e, v]
                        gv = rG[e, v]
                        cen = cute.fma(ncx, xv, ddv)
                        oy = (r * gv) * cen
                        ox = cute.fma(k1f, xv, cute.fma(k2f, ddv, k3f * (gv * dv)))
                        if const_expr(HAS_DDG):
                            oy = cute.fma(r * rDdg[e, v], xv, oy)
                            ox = cute.fma(r, rDdg[e, v] * dv, ox)
                        acc[e, v] = cute.fma(r * dv, cen, acc[e, v])
                        rX[e, v] = oy
                        rDy[e, v] = ox
            else:
                rX.fill(0.0)
                rDy.fill(0.0)
            if row < R:
                for v in cutlass.range_constexpr(NV):
                    if self.in_row(v, j):
                        self.store_out(rX[None, v], mDdy[row, j, None, v], out_policy)
                        self.store_out(rDy[None, v], mDx2[row, j, None, v], out_policy)

            live_cur = live_n
            vb = vb ^ 1
            x_cur = x_cur ^ 1
            d_cur = d_nxt
            d_nxt = d_nxt + 1
            if d_nxt == SD:
                d_nxt = Int32(0)
            d_iss = d_iss + 1
            if d_iss == SD:
                d_iss = Int32(0)

        cute.arch.cp_async_wait_group(0)
        # ---- per-CTA dg2 partial (fixed slot order): one workspace row per CTA
        if const_expr(RPC > 1):
            sDg = cute.make_tensor(
                cute.recast_ptr(sDdx.iterator, dtype=Float32),
                cute.make_layout((RPC, N), stride=(N, 1)),
            )
            cute.arch.barrier()
            for v in cutlass.range_constexpr(NV):
                for e in cutlass.range_constexpr(V):
                    col = (v * TPR + j) * V + e
                    if col < N:
                        sDg[slot, col] = acc[e, v]
            cute.arch.barrier()
            for cc in cutlass.range_constexpr((N + T - 1) // T):
                col = cc * T + tidx
                if col < N:
                    s = Float64(sDg[0, col])
                    for q in cutlass.range_constexpr(1, RPC):
                        s = s + Float64(sDg[q, col])
                    mWs[bidx, col] = Float32(s)
        else:
            for v in cutlass.range_constexpr(NV):
                if self.in_row(v, j):
                    self.store_out(acc[None, v], mWsv[bidx, j, None, v], Int64(OUT_POLICY))

    # ------------------------------------------------------------------------------------------ kernel 2
    @cute.kernel
    def fin_kernel(self, mWs: cute.Tensor, mDg2: cute.Tensor, grid: Int32):
        FC, FG, FU = FIN_COLS, FIN_GROUPS, FIN_UNROLL
        N = self.N
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        sP = smem.allocate_tensor(
            Float64, cute.make_layout((FG, FC), stride=(FC, 1)), byte_alignment=16
        )
        grp = tidx // FC
        cl = tidx - grp * FC
        col = bidx * FC + cl
        colc = cutlass.min(col, N - 1)
        # partials grp, grp + FG, ... in batches of FU independent loads, summed in order
        vals = cute.make_rmem_tensor((FU,), Float32)
        s = Float64(0.0)
        n_batch = (grid - grp + FG * FU - 1) // (FG * FU)
        for bt in cutlass.range(n_batch):
            b0 = grp + bt * (FG * FU)
            vals.fill(0.0)
            for q in cutlass.range_constexpr(FU):
                if b0 + q * FG < grid:
                    vals[q] = mWs[b0 + q * FG, colc]
            for q in cutlass.range_constexpr(FU):
                s = s + Float64(vals[q])
        sP[grp, cl] = s
        cute.arch.barrier()
        if grp == 0:
            t = sP[0, cl]
            for q in cutlass.range_constexpr(1, FG):
                t = t + sP[q, cl]
            if col < N:
                mDg2[col] = Float32(t)


_compiled = {}
_workspaces = {}
_sms = {}


def _gmem_ptr(t, align=16):
    return cute.runtime.make_ptr(Float32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


@torch.no_grad()
def run(dy, x, g, ddx, ddg, rstd, eps, has_ddg, d_dy, dx2, dg2):
    M, H, N = x.shape
    hd = int(has_ddg) != 0
    key = (N, hd)
    op = _compiled.get(key)
    if op is None:
        mod = NormDblBwd(N, hd)
        fake = cute.runtime.make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        fn = cute.compile(
            mod,
            fake,
            fake,
            fake,
            fake,
            fake,
            fake,
            fake,
            fake,
            fake,
            fake,
            Int32(1),
            Int32(1),
            Int64(N),
            Int64(N),
            Int32(1),
            Int32(1),
            Int32(1),
            cuda.CUstream(0),
        )
        op = (mod, fn)
        _compiled[key] = op
    mod, fn = op
    dev = x.device
    sms = _sms.get(dev)
    if sms is None:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _sms[dev] = sms
    n_groups = -(-(M * H) // mod.rpc)
    n_pers = max(1, min(n_groups, sms * mod.ctas_per_sm))
    n_tail = min(n_groups - n_pers, int(n_groups * TAIL_FRAC))
    n_bulk = n_groups - n_tail
    grid = n_pers + -(-n_tail // TAIL_GROUPS)
    wkey = (dev, grid, N)
    ws = _workspaces.get(wkey)
    if ws is None:
        ws = torch.empty((grid, N), dtype=torch.float32, device=dev)
        _workspaces[wkey] = ws
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        _gmem_ptr(dy),
        _gmem_ptr(x),
        _gmem_ptr(g),
        _gmem_ptr(ddx),
        _gmem_ptr(ddg),
        _gmem_ptr(rstd, 4),
        _gmem_ptr(d_dy),
        _gmem_ptr(dx2),
        _gmem_ptr(ws),
        _gmem_ptr(dg2),
        Int32(M),
        Int32(H),
        Int64(x.stride(0)),
        Int64(x.stride(1)),
        Int32(grid),
        Int32(n_pers),
        Int32(n_bulk),
        stream,
    )
