# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""x6 (six_term, fp32-class) GEMM family for H100 (sm_90a), CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack

BM, BN, BK = 128, 128, 64
KB = 64
STAGES_PER_KB = KB // BK
KSTEPS = BK // 16
STAGES = 2
GROUP_M = 8
MMA_THREADS = 256
PRODUCER_WARP = 0
REG_PRODUCER, REG_MMA = 40, 232

EPI_PLAIN, EPI_SILU, EPI_SILU_BIAS = 0, 1, 2


def _sub_bf16_inplace(xr, rb):
    """Subtract exact fp32 values of packed bf16 ``rb`` from the fp32 residual ``xr`` in place."""
    pu = cute.recast_tensor(rb, cutlass.Uint32)
    for j in range(cute.size(pu)):
        word = pu[j]
        xr[2 * j] = xr[2 * j] - (word << 16).bitcast(cutlass.Float32)
        xr[2 * j + 1] = xr[2 * j + 1] - (word & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)


def _x6_split(xa, a_src, rh, rm, rl):
    """Load this thread's fp32 A fragment of one k16 step and split it into hi = rn(x), mid = rn(x - hi), lo = rn(x - hi - mid): every narrowing is a round-to-nearest-even cvt (packed bf16x2), every residual exact."""
    cute.autovec_copy(a_src, xa)
    rh.store(xa.load().to(cutlass.BFloat16))
    _sub_bf16_inplace(xa, rh)
    rm.store(xa.load().to(cutlass.BFloat16))
    _sub_bf16_inplace(xa, rm)
    rl.store(xa.load().to(cutlass.BFloat16))


def _x6_small(tiled_mma, acc_p, rh, rm, rl, bh, bm, bl, first):
    """The five small products of one k16 step (hm mh hl lh mm) as one wgmma group."""
    tiled_mma.set(warpgroup.Field.ACCUMULATE, not first)
    cute.gemm(tiled_mma, acc_p, rh, bl, acc_p)
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    cute.gemm(tiled_mma, acc_p, rl, bh, acc_p)
    cute.gemm(tiled_mma, acc_p, rm, bm, acc_p)
    cute.gemm(tiled_mma, acc_p, rh, bm, acc_p)
    cute.gemm(tiled_mma, acc_p, rm, bh, acc_p)


def _x6_hh(tiled_mma, acc_p, rhs, bhs):
    """The four hh products of the 64-k block, last, as one wgmma group."""
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    for t in range(len(rhs)):
        cute.gemm(tiled_mma, acc_p, rhs[t], bhs[t], acc_p)


@cute.jit
def _act(epi: cutlass.Constexpr, acc, row, col, mBias, mSid):
    """Phases 0 / 1 epilogue of one element: (silu(v), v) with v = acc (+ bias[col]); (0, 0) on padding rows."""
    v = acc
    if cutlass.const_expr(epi == EPI_SILU_BIAS):
        v = v + mBias[col]
    s = v * cute.math.rcp(
        cute.math.exp2(v * cutlass.Float32(-1.4426950408889634), fastmath=True)
        + cutlass.Float32(1.0),
        approx=True,
        ftz=True,
    )
    out = cutlass.Float32(0.0)
    pre = cutlass.Float32(0.0)
    if mSid[row] >= 0:
        out = s
        pre = v
    return out, pre


class X6Reduce:
    """y = epilogue(sum_s ws[s]) over the split-K partials, s ascending (fixed order: deterministic)."""

    def __init__(self, epi: int, save: bool, pdl: bool, vec: int, n_split: int):
        self.epi = epi
        self.save = save
        self.pdl = pdl
        self.vec = vec
        self.n_split = n_split

    @cute.jit
    def __call__(
        self,
        mWs: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        stream: cuda.CUstream,
    ):
        groups = mWs.shape[1] * (mWs.shape[2] // self.vec)
        self.kernel(mWs, mY, mY2, mBias, mSid).launch(
            grid=((groups + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(
        self,
        mWs: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        m_size = mWs.shape[1]
        ng = mWs.shape[2] // self.vec
        g = bidx * 256 + tidx
        if g < m_size * ng:
            row = g // ng
            cg = g - row * ng
            parts = [
                cute.make_rmem_tensor((1, self.vec), cutlass.Float32) for _ in range(self.n_split)
            ]
            for sp in cutlass.range_constexpr(self.n_split):
                cute.autovec_copy(
                    cute.local_tile(mWs[sp, None, None], (1, self.vec), (row, cg)), parts[sp]
                )
            acc = parts[0]
            for sp in cutlass.range_constexpr(1, self.n_split):
                acc.store(acc.load() + parts[sp].load())
            if cutlass.const_expr(self.epi == EPI_PLAIN):
                cute.autovec_copy(acc, cute.local_tile(mY, (1, self.vec), (row, cg)))
            else:
                out = cute.make_rmem_tensor((1, self.vec), cutlass.Float32)
                pre = cute.make_rmem_tensor((1, self.vec), cutlass.Float32)
                for j in cutlass.range_constexpr(self.vec):
                    o, pv = _act(self.epi, acc[j], row, cg * self.vec + j, mBias, mSid)
                    out[j] = o
                    pre[j] = pv
                cute.autovec_copy(out, cute.local_tile(mY, (1, self.vec), (row, cg)))
                if cutlass.const_expr(self.save):
                    cute.autovec_copy(pre, cute.local_tile(mY2, (1, self.vec), (row, cg)))
        cute.arch.griddepcontrol_wait()


class X6TailReduce:
    """Reduce only the output tiles in an underfilled final persistent wave, in fixed K-slice order."""

    def __init__(self, epi: int, save: bool, pdl: bool, vec: int, bn: int):
        self.epi = epi
        self.save = save
        self.pdl = pdl
        self.vec = vec
        self.bn = bn

    @cute.jit
    def __call__(
        self,
        mWs: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        n_full: cutlass.Int32,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        groups = (mWs.shape[1] // BM) * BM * (self.bn // self.vec)
        self.kernel(mWs, mY, mY2, mBias, mSid, n_full, num_m, num_n).launch(
            grid=((groups + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(
        self,
        mWs: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        n_full: cutlass.Int32,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        ng = self.bn // self.vec
        per_tile = BM * ng
        groups = (mWs.shape[1] // BM) * per_tile
        g = bidx * 256 + tidx
        if g < groups:
            j = g // per_tile
            u = g - j * per_tile
            ri = u // ng
            cg = u - ri * ng
            tile = n_full + j
            per_group = GROUP_M * num_n
            group = tile // per_group
            first_m = group * GROUP_M
            gsize = cutlass.min(num_m - first_m, GROUP_M)
            rem = tile - group * per_group
            row = (first_m + rem % gsize) * BM + ri
            col = (rem // gsize) * self.bn + cg * self.vec
            if row < mY.shape[0] and col < mY.shape[1]:
                acc = cute.make_rmem_tensor((1, self.vec), cutlass.Float32)
                part = cute.make_rmem_tensor((1, self.vec), cutlass.Float32)
                cute.autovec_copy(
                    cute.local_tile(mWs[0, None, None], (1, self.vec), (j * BM + ri, cg)), acc
                )
                for sp in cutlass.range(1, mWs.shape[0], unroll=1):
                    cute.autovec_copy(
                        cute.local_tile(mWs[sp, None, None], (1, self.vec), (j * BM + ri, cg)), part
                    )
                    acc.store(acc.load() + part.load())
                if cutlass.const_expr(self.epi == EPI_PLAIN):
                    cute.autovec_copy(
                        acc, cute.local_tile(mY, (1, self.vec), (row, col // self.vec))
                    )
                else:
                    out = cute.make_rmem_tensor((1, self.vec), cutlass.Float32)
                    pre = cute.make_rmem_tensor((1, self.vec), cutlass.Float32)
                    for x in cutlass.range_constexpr(self.vec):
                        o, pv = _act(self.epi, acc[x], row, col + x, mBias, mSid)
                        out[x] = o
                        pre[x] = pv
                    cute.autovec_copy(
                        out, cute.local_tile(mY, (1, self.vec), (row, col // self.vec))
                    )
                    if cutlass.const_expr(self.save):
                        cute.autovec_copy(
                            pre, cute.local_tile(mY2, (1, self.vec), (row, col // self.vec))
                        )
        cute.arch.griddepcontrol_wait()


class X6Gemm:
    def __init__(
        self,
        use_tma: bool,
        epi: int,
        save: bool,
        pdl: bool,
        bn: int = BN,
        trigger: bool = False,
        tma_store: bool = False,
        hybrid: bool = False,
        tail_s: int = 1,
        grouped: bool = True,
        group_m: int = GROUP_M,
        bm: int = BM,
    ):
        self.trigger = trigger
        self.bn = bn
        self.tma_store = tma_store
        self.hybrid = hybrid
        self.tail_s = tail_s
        self.grouped = grouped
        self.group_m = group_m
        self.bm = bm
        self.mma_wgs = bm // 64
        self.mma_threads = self.mma_wgs * 128
        self.stages = STAGES if bn in (BN, 160) else 3
        self.use_tma = use_tma
        self.epi = epi
        self.save = save
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mY: cute.Tensor,
        mW: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        n_full: cutlass.Int32,
        kb_per: cutlass.Int32,
        max_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """mY is (S, M, N): S = 1 is the output itself; S > 1 are the fp32 split-K partials (plain epilogue), CTA (tile, s) reducing the 64-k blocks [s kb_per, (s + 1) kb_per)."""
        b_layout = utils.LayoutEnum.from_tensor(mBh)
        self.b_major = b_layout.sm90_mma_major_mode()
        tiled_mma = self.make_mma()
        tile_mnk = (self.bm, self.bn, BK)
        sA_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, tile_mnk, cutlass.Float32, self.stages
        )
        sB_layout = sm90_utils.make_smem_layout_b(b_layout, tile_mnk, cutlass.BFloat16, self.stages)

        epi_layout = sm90_utils.make_smem_layout_epi(
            cutlass.Float32, utils.LayoutEnum.ROW_MAJOR, (64, self.bn), 2
        )
        epi_elems = cute.cosize(epi_layout) if self.tma_store else 1

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            order_mbar: cute.struct.MemRange[cutlass.Int64, self.mma_wgs]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(sA_layout)], 1024
            ]
            sBh: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024
            ]
            sBm: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024
            ]
            sBl: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024
            ]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, epi_elems], 1024]

        self.shared_storage = SharedStorage

        m_size = mY.shape[1]
        n_size = mY.shape[2]
        num_m = (m_size + self.bm - 1) // self.bm
        num_n = (n_size + self.bn - 1) // self.bn
        n_work = num_m * num_n * mY.shape[0]
        if cutlass.const_expr(self.hybrid):
            n_work = n_full + (num_m * num_n - n_full) * self.tail_s
        grid = (n_work, 1, 1)

        if cutlass.const_expr(self.use_tma):
            sA1 = cute.slice_(sA_layout, (None, None, 0))
            sB1 = cute.slice_(sB_layout, (None, None, 0))
            g2s = cpasync.CopyBulkTensorTileG2SOp()
            tma_a, tA = cpasync.make_tiled_tma_atom(g2s, mA, sA1, (self.bm, BK))
            tma_bh, tBh = cpasync.make_tiled_tma_atom(g2s, mBh, sB1, (self.bn, BK))
            tma_bm, tBm = cpasync.make_tiled_tma_atom(g2s, mBm, sB1, (self.bn, BK))
            tma_bl, tBl = cpasync.make_tiled_tma_atom(g2s, mBl, sB1, (self.bn, BK))
            tx = cute.size_in_bytes(cutlass.Float32, sA1) + 3 * cute.size_in_bytes(
                cutlass.BFloat16, sB1
            )
            tma_y, tY = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mY[0, None, None],
                cute.slice_(epi_layout, (None, None, 0)),
                (64, self.bn),
            )
            self.kernel_tma(
                tma_a,
                tA,
                tma_bh,
                tBh,
                tma_bm,
                tBm,
                tma_bl,
                tBl,
                mY,
                mW,
                mY2,
                mBias,
                mSid,
                tiled_mma,
                sA_layout,
                sB_layout,
                num_m,
                num_n,
                n_full,
                kb_per,
                tx,
                tma_y,
                tY,
                epi_layout,
            ).launch(
                grid=(cutlass.min(n_work, max_ctas), 1, 1),
                block=(self.mma_threads + 128, 1, 1),
                stream=stream,
                use_pdl=self.pdl,
            )
        else:
            self.kernel_sync(
                mA,
                mBh,
                mBm,
                mBl,
                mY,
                mY2,
                mBias,
                mSid,
                tiled_mma,
                sA_layout,
                sB_layout,
                num_m,
                num_n,
                kb_per,
            ).launch(grid=grid, block=(MMA_THREADS, 1, 1), stream=stream, use_pdl=self.pdl)

    def make_mma(self):
        """2 warpgroups stacked along M (64 rows each) x self.bn, bf16 A from registers, B from shared memory."""
        return sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            self.b_major,
            cutlass.Float32,
            (self.mma_wgs, 1, 1),
            (64, self.bn),
            warpgroup.OperandSource.RMEM,
        )

    def make_mma1(self):
        """One warpgroup's 64 x BN slice of the tiled MMA (same per-thread C fragment layout)."""
        return sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            self.b_major,
            cutlass.Float32,
            (1, 1, 1),
            (64, self.bn),
            warpgroup.OperandSource.RMEM,
        )

    @cute.jit
    def work_coord(self, bid, num_m, num_n, kb_per, k_size, mY3, n_full):
        """CTA -> (m_tile, n_tile, first 64-k block, end 64-k block, its (M, N) output slice)."""
        tiles = num_m * num_n
        split = bid // tiles
        item = bid - split * tiles
        is_tail = bid < 0
        if cutlass.const_expr(self.hybrid):
            is_tail = bid >= n_full
            item = bid
            split = cutlass.Int32(0)
            if is_tail:
                u = bid - n_full
                item = n_full + u // self.tail_s
                split = u - (u // self.tail_s) * self.tail_s
        m_tile, n_tile = self.tile_coord(item, num_m, num_n)
        num_kb = (k_size + KB - 1) // KB
        kb0 = split * kb_per
        kb1 = cutlass.min(num_kb, kb0 + kb_per)
        if cutlass.const_expr(self.hybrid):
            if not is_tail:
                kb0 = cutlass.Int32(0)
                kb1 = num_kb
        mY = mY3[split, None, None]
        if cutlass.const_expr(self.hybrid):
            mY = mY3[0, None, None]
        return m_tile, n_tile, kb0, kb1, mY, split, is_tail

    @cute.jit
    def produce(
        self,
        pipe,
        pstate,
        kt0,
        kt1,
        tma_a,
        mA,
        tma_bh,
        mBh,
        tma_bm,
        mBm,
        tma_bl,
        mBl,
        sA,
        sBh,
        sBm,
        sBl,
        m_tile,
        n_tile,
    ):
        """Issue TMA stages [kt0, kt1) for one persistent work item and return the advanced producer state."""
        one = cute.make_layout(1)
        gA = cute.local_tile(mA, (self.bm, BK), (m_tile, None))
        gBh = cute.local_tile(mBh, (self.bn, BK), (n_tile, None))
        gBm = cute.local_tile(mBm, (self.bn, BK), (n_tile, None))
        gBl = cute.local_tile(mBl, (self.bn, BK), (n_tile, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, one, cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
        )
        tHs, tHg = cpasync.tma_partition(
            tma_bh, 0, one, cute.group_modes(sBh, 0, 2), cute.group_modes(gBh, 0, 2)
        )
        tMs, tMg = cpasync.tma_partition(
            tma_bm, 0, one, cute.group_modes(sBm, 0, 2), cute.group_modes(gBm, 0, 2)
        )
        tLs, tLg = cpasync.tma_partition(
            tma_bl, 0, one, cute.group_modes(sBl, 0, 2), cute.group_modes(gBl, 0, 2)
        )
        for kt in cutlass.range(kt0 * STAGES_PER_KB, kt1 * STAGES_PER_KB, unroll=1):
            pipe.producer_acquire(pstate)
            bar = pipe.producer_get_barrier(pstate)
            cute.copy(tma_a, tAgA[(None, kt)], tAsA[(None, pstate.index)], tma_bar_ptr=bar)
            cute.copy(tma_bh, tHg[(None, kt)], tHs[(None, pstate.index)], tma_bar_ptr=bar)
            cute.copy(tma_bm, tMg[(None, kt)], tMs[(None, pstate.index)], tma_bar_ptr=bar)
            cute.copy(tma_bl, tLg[(None, kt)], tLs[(None, pstate.index)], tma_bar_ptr=bar)
            pipe.producer_commit(pstate)
            pstate.advance()
        return pstate

    @cute.jit
    def tile_coord(self, bid, num_m, num_n):
        group_m = GROUP_M
        if cutlass.const_expr(self.group_m == 16):
            group_m = 16
        per_group = group_m * num_n
        group = bid // per_group
        first_m = group * group_m
        gsize = cutlass.min(num_m - first_m, group_m)
        rem = bid - group * per_group
        m_tile = first_m + rem % gsize
        n_tile = rem // gsize
        return m_tile, n_tile

    def epi_partition(self, thr_mma, mY, mY2, m_tile, n_tile):
        """(tCgY, tCgY2, tCcY): this thread's accumulator-shaped views of y, y2 and the (row, col) coordinates."""
        tCgY = thr_mma.partition_C(cute.local_tile(mY, (self.bm, self.bn), (m_tile, n_tile)))
        tCgY2 = tCgY
        if cutlass.const_expr(self.save):
            tCgY2 = thr_mma.partition_C(cute.local_tile(mY2, (self.bm, self.bn), (m_tile, n_tile)))
        cY = cute.make_identity_tensor(mY.shape)
        tCcY = thr_mma.partition_C(cute.local_tile(cY, (self.bm, self.bn), (m_tile, n_tile)))
        return tCgY, tCgY2, tCcY

    @cute.jit
    def act_frag(self, acc, ro, rp, tCcY, m_size, n_size, mBias, mSid):
        """Phases 0 / 1 in registers: ro = silu(v), rp = v (v = acc (+ bias)), both 0 on padding rows."""
        dead = [
            mSid[cutlass.min(tCcY[0][0], m_size - 1)] < 0,
            mSid[cutlass.min(tCcY[2][0], m_size - 1)] < 0,
        ]
        v = acc.load()
        if cutlass.const_expr(self.epi == EPI_SILU_BIAS):
            bv = cute.make_rmem_tensor_like(acc)
            for i in cutlass.range_constexpr(cute.size(acc)):
                bv[i] = mBias[cutlass.min(tCcY[i][1], n_size - 1)]
            v = v + bv.load()
        e = cute.math.exp2(v * cutlass.Float32(-1.4426950408889634), fastmath=True)
        ro.store(v * cute.math.rcp(e + cutlass.Float32(1.0), approx=True, ftz=True))
        rp.store(v)
        for i in cutlass.range_constexpr(cute.size(acc)):
            if dead[(i // 2) % 2]:
                ro[i] = cutlass.Float32(0.0)
                rp[i] = cutlass.Float32(0.0)

    @cute.jit
    def epilogue(self, acc, tCgY, tCgY2, tCcY, mY, mBias, mSid, m_tile, n_tile):
        m_size = mY.shape[0]
        n_size = mY.shape[1]
        interior = cute.elem_less(
            ((m_tile + 1) * self.bm - 1, (n_tile + 1) * self.bn - 1), (m_size, n_size)
        )
        res = acc
        rp = acc
        if cutlass.const_expr(self.epi != EPI_PLAIN):
            res = cute.make_rmem_tensor_like(acc)
            rp = cute.make_rmem_tensor_like(acc)
            self.act_frag(acc, res, rp, tCcY, m_size, n_size, mBias, mSid)
        if interior:
            cute.autovec_copy(res, tCgY)
            if cutlass.const_expr(self.save):
                cute.autovec_copy(rp, tCgY2)
        else:
            for i in cutlass.range_constexpr(cute.size(acc)):
                if cute.elem_less(tCcY[i], (m_size, n_size)):
                    tCgY[i] = res[i]
                    if cutlass.const_expr(self.save):
                        tCgY2[i] = rp[i]

    @cute.kernel
    def kernel_tma(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_bh: cute.CopyAtom,
        mBh: cute.Tensor,
        tma_bm: cute.CopyAtom,
        mBm: cute.Tensor,
        tma_bl: cute.CopyAtom,
        mBl: cute.Tensor,
        mY: cute.Tensor,
        mW: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        tiled_mma: cute.TiledMma,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
        n_full: cutlass.Int32,
        kb_per: cutlass.Int32,
        tx: cutlass.Constexpr,
        tma_y: cute.CopyAtom,
        mYt: cute.Tensor,
        epi_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()

        if warp_idx == PRODUCER_WARP:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_bh)
            cpasync.prefetch_descriptor(tma_bm)
            cpasync.prefetch_descriptor(tma_bl)

        n_work = num_m * num_n * mY.shape[0]
        if cutlass.const_expr(self.hybrid):
            n_work = n_full + (num_m * num_n - n_full) * self.tail_s
        n_ctas, _, _ = cute.arch.grid_dim()
        k_size = mA.shape[1]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sBh = storage.sBh.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sBm = storage.sBm.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sBl = storage.sBl.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        wg_idx = cute.arch.make_warp_uniform(tidx // 128)
        order = pipeline.PipelineOrder.create(
            barrier_storage=storage.order_mbar.data_ptr(),
            depth=1,
            length=self.mma_wgs,
            group_id=wg_idx - 1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            defer_sync=True,
        )
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mma_threads // 32),
            tx_count=tx,
            defer_sync=True,
        )

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        cute.arch.mbarrier_init_fence()
        if warp_idx == PRODUCER_WARP:
            cute.arch.sync_warp()
            pstate0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            m_tile0, n_tile0, kb00, _, _, _, _ = self.work_coord(
                bidx, num_m, num_n, kb_per, k_size, mY, n_full
            )
            pstate0 = self.produce(
                pipe,
                pstate0,
                kb00,
                kb00 + 1,
                tma_a,
                mA,
                tma_bh,
                mBh,
                tma_bm,
                mBm,
                tma_bl,
                mBl,
                sA,
                sBh,
                sBm,
                sBl,
                m_tile0,
                n_tile0,
            )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.trigger):
            cute.arch.griddepcontrol_launch_dependents()

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(REG_PRODUCER)
        if warp_idx == PRODUCER_WARP:
            pstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            pstate.advance()
            for w in cutlass.range(bidx, n_work, n_ctas, unroll=1):
                m_tile, n_tile, kb0, kb1, _, _, _ = self.work_coord(
                    w, num_m, num_n, kb_per, k_size, mY, n_full
                )
                pstate = self.produce(
                    pipe,
                    pstate,
                    kb0 + cutlass.Int32(w == bidx),
                    kb1,
                    tma_a,
                    mA,
                    tma_bh,
                    mBh,
                    tma_bm,
                    mBm,
                    tma_bl,
                    mBl,
                    sA,
                    sBh,
                    sBm,
                    sBl,
                    m_tile,
                    n_tile,
                )
            pipe.producer_tail(pstate)

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(REG_MMA)
            x6_mma = self.make_mma()
            thr_mma = x6_mma.get_slice(tidx - 128)
            wg_idx - 1
            tCsA = thr_mma.partition_A(sA)
            tCrBh = x6_mma.make_fragment_B(thr_mma.partition_B(sBh))
            tCrBm = x6_mma.make_fragment_B(thr_mma.partition_B(sBm))
            tCrBl = x6_mma.make_fragment_B(thr_mma.partition_B(sBl))
            acc_shape = thr_mma.partition_shape_C((self.bm, self.bn))
            assert cute.size(acc_shape) == self.bn // 2  # noqa: S101
            acc_m = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            acc_p = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            a_shape = tCsA[None, None, 0, 0].shape
            xa = cute.make_rmem_tensor(a_shape, cutlass.Float32)
            nsteps = STAGES_PER_KB * KSTEPS
            rh = [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(nsteps)]
            rml = [
                [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(2)]
                for _ in range(nsteps)
            ]

            rstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            fstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            ostate = pipeline.PipelineState(
                1, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(wg_idx == 1)
            )
            for w in cutlass.range(bidx, n_work, n_ctas, unroll=1):
                m_tile, n_tile, kb0, kb1, mYs, split, is_tail = self.work_coord(
                    w, num_m, num_n, kb_per, k_size, mY, n_full
                )
                tCgY, tCgY2, tCcY = self.epi_partition(thr_mma, mYs, mY2, m_tile, n_tile)
                acc_m.fill(0.0)
                for kb in cutlass.range(kb0, kb1, unroll=1):
                    bhs = []
                    bms = []
                    bls = []
                    for s in cutlass.range_constexpr(STAGES_PER_KB):
                        pipe.consumer_wait(rstate)
                        for kk in cutlass.range_constexpr(KSTEPS):
                            step = s * KSTEPS + kk
                            bhs.append(tCrBh[None, None, kk, rstate.index])
                            bms.append(tCrBm[None, None, kk, rstate.index])
                            bls.append(tCrBl[None, None, kk, rstate.index])
                            _x6_split(
                                xa,
                                tCsA[None, None, kk, rstate.index],
                                rh[step],
                                rml[step][0],
                                rml[step][1],
                            )
                        rstate.advance()
                    if cutlass.const_expr(self.mma_wgs > 1 and self.grouped):
                        order.wait(ostate)
                    if cutlass.const_expr(self.grouped):
                        cute.nvgpu.warpgroup.fence()
                        for step in cutlass.range_constexpr(nsteps):
                            _x6_small(
                                x6_mma,
                                acc_p,
                                rh[step],
                                rml[step][0],
                                rml[step][1],
                                bhs[step],
                                bms[step],
                                bls[step],
                                step == 0,
                            )
                        _x6_hh(x6_mma, acc_p, rh, bhs)
                        cute.nvgpu.warpgroup.commit_group()
                    else:
                        cute.nvgpu.warpgroup.fence()
                        for step in cutlass.range_constexpr(nsteps):
                            _x6_small(
                                x6_mma,
                                acc_p,
                                rh[step],
                                rml[step][0],
                                rml[step][1],
                                bhs[step],
                                bms[step],
                                bls[step],
                                step == 0,
                            )
                            cute.nvgpu.warpgroup.commit_group()
                        _x6_hh(x6_mma, acc_p, rh, bhs)
                        cute.nvgpu.warpgroup.commit_group()
                    if cutlass.const_expr(self.mma_wgs > 1 and self.grouped):
                        ostate = order.arrive(ostate)
                    cute.nvgpu.warpgroup.wait_group(0)
                    for s in cutlass.range_constexpr(STAGES_PER_KB):
                        pipe.consumer_release(fstate)
                        fstate.advance()
                    acc_m.store(acc_m.load() + acc_p.load())

                if cutlass.const_expr(self.hybrid):
                    if is_tail:
                        tail_tile = (w - n_full) // self.tail_s
                        tCgW = thr_mma.partition_C(
                            cute.local_tile(
                                mW[split, None, None], (self.bm, self.bn), (tail_tile, 0)
                            )
                        )
                        cute.autovec_copy(acc_m, tCgW)
                self.epilogue(acc_m, tCgY, tCgY2, tCcY, mYs, mBias, mSid, m_tile, n_tile)
        cute.arch.griddepcontrol_wait()

    @cute.kernel
    def kernel_sync(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        tiled_mma: cute.TiledMma,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
        kb_per: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        m_tile, n_tile, kb0, kb1, mYs, _, _ = self.work_coord(
            bidx, num_m, num_n, kb_per, mA.shape[1], mY, cutlass.Int32(0)
        )

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sBh = storage.sBh.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sBm = storage.sBm.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sBl = storage.sBl.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trigger):
            cute.arch.griddepcontrol_launch_dependents()

        m_size = mA.shape[0]
        k_size = mA.shape[1]
        n_size = mBh.shape[0]
        m0 = m_tile * BM
        n0 = n_tile * self.bn

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCrBh = tiled_mma.make_fragment_B(thr_mma.partition_B(sBh))
        tCrBm = tiled_mma.make_fragment_B(thr_mma.partition_B(sBm))
        tCrBl = tiled_mma.make_fragment_B(thr_mma.partition_B(sBl))
        tCgY, tCgY2, tCcY = self.epi_partition(thr_mma, mYs, mY2, m_tile, n_tile)
        acc_shape = thr_mma.partition_shape_C((BM, self.bn))
        acc_m = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        acc_p = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        a_shape = tCsA[None, None, 0, 0].shape
        xa = cute.make_rmem_tensor(a_shape, cutlass.Float32)
        nsteps = STAGES_PER_KB * KSTEPS
        rh = [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(nsteps)]
        rml = [
            [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(2)] for _ in range(2)
        ]

        acc_m.fill(0.0)
        for kb in cutlass.range(kb0, kb1, unroll=1):
            for s in cutlass.range_constexpr(STAGES_PER_KB):
                k0 = kb * KB + s * BK
                for i in cutlass.range_constexpr(BM * BK // MMA_THREADS):
                    idx = tidx + i * MMA_THREADS
                    r = idx // BK
                    c = idx - r * BK
                    v = cutlass.Float32(0.0)
                    if cute.elem_less((m0 + r, k0 + c), (m_size, k_size)):
                        v = mA[m0 + r, k0 + c]
                    sA[r, c, s] = v
                for i in cutlass.range_constexpr(self.bn * BK // MMA_THREADS):
                    idx = tidx + i * MMA_THREADS
                    r = idx // BK
                    c = idx - r * BK
                    vh = cutlass.BFloat16(0.0)
                    vm = cutlass.BFloat16(0.0)
                    vl = cutlass.BFloat16(0.0)
                    if cute.elem_less((n0 + r, k0 + c), (n_size, k_size)):
                        vh = mBh[n0 + r, k0 + c]
                        vm = mBm[n0 + r, k0 + c]
                        vl = mBl[n0 + r, k0 + c]
                    sBh[r, c, s] = vh
                    sBm[r, c, s] = vm
                    sBl[r, c, s] = vl
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            bhs = []
            for s in cutlass.range_constexpr(STAGES_PER_KB):
                for kk in cutlass.range_constexpr(KSTEPS):
                    step = s * KSTEPS + kk
                    bhs.append(tCrBh[None, None, kk, s])
                    _x6_split(
                        xa, tCsA[None, None, kk, s], rh[step], rml[step % 2][0], rml[step % 2][1]
                    )
                    cute.nvgpu.warpgroup.fence()
                    _x6_small(
                        tiled_mma,
                        acc_p,
                        rh[step],
                        rml[step % 2][0],
                        rml[step % 2][1],
                        tCrBh[None, None, kk, s],
                        tCrBm[None, None, kk, s],
                        tCrBl[None, None, kk, s],
                        step == 0,
                    )
                    cute.nvgpu.warpgroup.commit_group()
                    if cutlass.const_expr(step < nsteps - 1):
                        cute.nvgpu.warpgroup.wait_group(1)
            cute.nvgpu.warpgroup.fence()
            _x6_hh(tiled_mma, acc_p, rh, bhs)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            acc_m.store(acc_m.load() + acc_p.load())
            cute.arch.sync_threads()

        self.epilogue(acc_m, tCgY, tCgY2, tCcY, mYs, mBias, mSid, m_tile, n_tile)
        cute.arch.griddepcontrol_wait()


_COMPILED = {}
_NUM_SMS = None
KB_US = 2.3


def _ct(t, lead):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=lead)


def _ct_out(t, ndiv):
    """Compact row-major output: dynamic extents, the last one (and so every row pitch) a multiple of ndiv."""
    c = from_dlpack(t, assumed_align=16)
    for mode in range(t.dim()):
        c = c.mark_compact_shape_dynamic(mode=mode, divisibility=ndiv if mode == t.dim() - 1 else 1)
    return c


def _cdiv(a, b):
    return (a + b - 1) // b


def _plan(m, n, k, use_tma, bm=BM, kmajor_b=True):
    """(tile M, tile N, split-K factor S, blocks per split) minimizing a wave model."""
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    nkb = _cdiv(k, KB)
    best = None
    choices = tuple(
        (bm, bn, slow)
        for bn, slow in (((BN, 1.0), (96, 1.16), (64, 1.45)) if use_tma else ((BN, 1.0),))
    )
    if use_tma and bm == BM and k <= 768:
        choices = choices + ((BM, 48, 1.3),)
    if use_tma and bm == BM and m % BM == 0 and n % 160 == 0:
        tiles160 = (m // BM) * (n // 160)
        if _NUM_SMS < tiles160 <= 2 * _NUM_SMS:
            choices = choices + ((BM, 160, 1.0),)
    for tile_m, bn, slow in choices:
        tiles = _cdiv(m, tile_m) * _cdiv(n, bn)
        t_kb = KB_US * (tile_m / BM) * bn / BN * slow
        for s in range(1, min(nkb, 16) + 1):
            kbp = _cdiv(nkb, s)
            s_eff = _cdiv(nkb, kbp)
            cost = _cdiv(tiles * s_eff, _NUM_SMS) * (kbp * t_kb + 1.5)
            if s_eff > 1:
                cost += 3.0 + (s_eff + 1) * m * n * 4 / 2.5e12 * 1e6 + 0.525 * s_eff
            if best is None or cost < best[0] - 1e-9:
                best = (cost, tile_m, bn, s_eff, kbp)
    return best[1:]


def _tail_plan(m, n, k, bn):
    """Split only an underfilled final persistent wave along K; full waves keep their unsplit output path."""
    tiles = _cdiv(m, BM) * _cdiv(n, bn)
    _, rem = divmod(tiles, _NUM_SMS)
    nkb = _cdiv(k, KB)
    if rem == 0 or tiles < _NUM_SMS or tiles < 4 * rem:
        return None
    best = None
    for ts in range(2, 9):
        kb_per = _cdiv(nkb, ts)
        tail_s = _cdiv(nkb, kb_per)
        if tail_s < 2:
            continue
        gain = (nkb - _cdiv(rem * tail_s, _NUM_SMS) * kb_per) * KB_US * bn / BN
        cost = 3.0 + (tail_s + 1) * rem * BM * bn * 4 / 2.5e12 * 1e6 + 0.5 * tail_s
        if gain > 1.5 * cost and (best is None or gain - cost > best[0]):
            best = (gain - cost, (tiles - rem, tail_s, kb_per))
    return None if best is None else best[1]


def _gemm(use_tma, epi, save, pdl, a_l, a_lead, planes, b_lead, y, y2, bias, sid):
    """y = epi(A W^T): one x6 GEMM launch, or split-K partials + a fixed-order reduce launch."""
    m, k = a_l.shape
    n = y.shape[1]
    bm = 64 if use_tma and m <= 64 else BM
    bm, bn, n_split, kb_per = _plan(m, n, k, use_tma, bm, b_lead == 1)
    tiny_smem = (16 * 4 + 32 * 6) * k + 3 * 16 * 32 * 4
    if use_tma and m == 16 and n % 32 == 0 and k % 64 == 0 and tiny_smem < 225 * 1024:
        from tiny_full_k import X6TinyTma

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        out3 = y.unsqueeze(0)
        ndiv = 8 if n % 8 == 0 else 4
        args_t = (
            (_ct(a_l, a_lead),)
            + tuple(_ct(p, b_lead) for p in planes)
            + (
                _ct_out(out3, ndiv),
                _ct_out(out3, ndiv),
                _ct_out(y2, ndiv),
                _ct(bias, 0),
                _ct(sid, 0),
                0,
            )
        )
        key_t = ("tiny_tma", epi, save, pdl, a_lead, b_lead, ndiv, k)
        fn_t = _COMPILED.get(key_t)
        if fn_t is None:
            fn_t = cute.compile(
                X6TinyTma(epi, save, pdl, k), *args_t, _cdiv(k, KB), _NUM_SMS, stream
            )
            _COMPILED[key_t] = fn_t
        fn_t(*args_t, _cdiv(k, KB), _NUM_SMS, stream)
        return
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if n_split == 1:
        out3, g_epi, g_save = y.unsqueeze(0), epi, save
    else:
        out3, g_epi, g_save = (
            torch.empty((n_split, m, n), dtype=torch.float32, device=y.device),
            EPI_PLAIN,
            False,
        )
    tail = None
    if bm == BM and use_tma and n_split == 1 and not save and bn == BN:
        tail = _tail_plan(m, n, k, bn)
    hybrid = tail is not None
    if hybrid:
        n_full, tail_s, kb_per = tail
        tail_tiles = _cdiv(m, BM) * _cdiv(n, bn) - n_full
        work3 = torch.empty((tail_s, tail_tiles * BM, bn), dtype=torch.float32, device=y.device)
    else:
        n_full, tail_s, work3 = 0, 1, out3
    ndiv = 8 if n % 8 == 0 else 4
    args = (
        (_ct(a_l, a_lead),)
        + tuple(_ct(p, b_lead) for p in planes)
        + (
            _ct_out(out3, ndiv),
            _ct_out(work3, ndiv),
            _ct_out(y2, ndiv),
            _ct(bias, 0),
            _ct(sid, 0),
            n_full,
        )
    )
    trigger = n_split > 1 or hybrid
    tma_store = (
        bm == BM
        and use_tma
        and n_split == 1
        and not save
        and (bn == BN or (bn == 96 and k <= 1024 and b_lead == 1))
    )
    grouped = (bn == BN or tma_store) and n_split < 4
    group_m = 16 if m >= 32768 and not hybrid else GROUP_M
    key = (
        "gemm",
        use_tma,
        g_epi,
        g_save,
        pdl,
        a_lead,
        b_lead,
        ndiv,
        bm,
        bn,
        trigger,
        tma_store,
        hybrid,
        tail_s,
        grouped,
        group_m,
    )
    fn = _COMPILED.get(key)
    if fn is None:
        if tma_store:
            from tma_store_epilogue import X6EpilogueTailLocal

            op = X6EpilogueTailLocal(
                use_tma,
                g_epi,
                g_save,
                pdl,
                bn,
                trigger,
                tma_store,
                hybrid,
                tail_s,
                grouped,
                group_m,
                bm,
            )
        else:
            op = X6Gemm(
                use_tma,
                g_epi,
                g_save,
                pdl,
                bn,
                trigger,
                tma_store,
                hybrid,
                tail_s,
                grouped,
                group_m,
                bm,
            )
        fn = cute.compile(op, *args, kb_per, _NUM_SMS, stream)
        _COMPILED[key] = fn
    fn(*args, kb_per, _NUM_SMS, stream)
    if hybrid:
        num_m, num_n = _cdiv(m, BM), _cdiv(n, bn)
        rargs = (
            _ct_out(work3, ndiv),
            _ct_out(y, ndiv),
            _ct_out(y2, ndiv),
            _ct(bias, 0),
            _ct(sid, 0),
            n_full,
            num_m,
            num_n,
        )
        tail_vec = 2 if tail_s > 3 else 4
        rkey = ("tail_reduce", epi, save, ndiv, bn, tail_s, tail_vec)
        rfn = _COMPILED.get(rkey)
        if rfn is None:
            rfn = cute.compile(X6TailReduce(epi, save, True, tail_vec, bn), *rargs, stream)
            _COMPILED[rkey] = rfn
        rfn(*rargs, stream)
        return
    if n_split > 1:
        rargs = (
            _ct_out(out3, ndiv),
            _ct_out(y, ndiv),
            _ct_out(y2, ndiv),
            _ct(bias, 0),
            _ct(sid, 0),
        )
        rvec = (
            (2 if m <= 64 else 1)
            if n_split > 2 and m * n <= _NUM_SMS * 2048
            else (2 if n_split > 2 else 4)
        )
        rkey = ("reduce", epi, save, ndiv, rvec, n_split)
        rfn = _COMPILED.get(rkey)
        if rfn is None:
            rfn = cute.compile(X6Reduce(epi, save, True, rvec, n_split), *rargs, stream)
            _COMPILED[rkey] = rfn
        rfn(*rargs, stream)


_PLACEHOLDER = {}


def _placeholder(device):
    t = _PLACEHOLDER.get(device)
    if t is None:
        t = _PLACEHOLDER[device] = torch.zeros(64, dtype=torch.float32, device=device)
    return t


def run_plain(a, w_hi, w_mid, w_lo, variant, y, pdl: bool = False):
    """Phase 6: y[:, :N] = A (w_hi + w_mid + w_lo)^T with the layout bits 32 A_MN / 64 B_NMAJOR / 128 LDC."""
    v = int(variant)
    a_mn, b_nm = (v >> 5) & 1, (v >> 6) & 1
    m, k = a.shape
    n = w_hi.shape[1] if b_nm else w_hi.shape[0]
    a_l = a.view(k, m).t() if a_mn else a
    planes = tuple(p.t() if b_nm else p for p in (w_hi, w_mid, w_lo))
    b_pitch_ok = (n % 8 == 0) if b_nm else (k % 8 == 0)
    use_tma = (not a_mn) and b_pitch_ok
    dummy = _placeholder(y.device)
    _gemm(
        use_tma,
        EPI_PLAIN,
        False,
        bool(pdl),
        a_l,
        0 if a_mn else 1,
        planes,
        0 if b_nm else 1,
        y,
        y,
        dummy,
        dummy.view(torch.int32),
    )


def run_act(a, w_hi, w_mid, w_lo, bias, sid, variant, y, y2, pdl: bool = False):
    """Phases 0 / 1: y = silu(A W^T (+ bias)), save bit: y2 = A W^T (+ bias); rows with sid < 0 are exactly 0."""
    v = int(variant)
    ph, save = v & 7, (v >> 3) & 1
    k = a.shape[1]
    epi = EPI_SILU_BIAS if ph == 0 else EPI_SILU
    _gemm(
        k % 8 == 0,
        epi,
        bool(save),
        bool(pdl),
        a,
        1,
        (w_hi, w_mid, w_lo),
        1,
        y,
        y2 if save else y,
        bias if ph == 0 else a.view(-1),
        sid,
    )
