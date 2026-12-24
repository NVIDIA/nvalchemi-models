# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_90a) named entries of the high-precision (three-term) layer backward GEMMs (``layer_gemm_backward_high_precision``), called through the op's entry table."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import input_norm_bwd_rows as P  # noqa: E402, F401
import odv_bwd as OD  # noqa: E402
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack

DH = 128
_PW = 2
BK = 64
_LIM = 1 << 31


@cute.jit
def _st_perm(vals: cute.Tensor, mA: cute.Tensor, base: cutlass.Int64, lcol: Int32):
    """Store logical columns [lcol, lcol + 4) of one row of the A operand (row offset `base` elements) at their k32-permuted positions: inside every 32-column block, logical column 16 b + 8 j + 2 q + e is stored at 8 q + 4 b + 2 j + e, so the eight fp32 values a GEMM lane needs from a 32-k half of a row are contiguous (two bank-conflict-free 128-bit shared loads)."""
    m = (lcol % 32) // 4
    pcol = (lcol - lcol % 32) + 16 * (m % 2) + 4 * (m // 4) + 2 * ((m // 2) % 2)
    atom2 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64)
    pair = cute.make_rmem_tensor((2,), Float32)
    for hh in cutlass.range_constexpr(2):
        pair[0] = vals[2 * hh]
        pair[1] = vals[2 * hh + 1]
        ptr = cute.make_ptr(
            Float32, mA.iterator.toint() + (base + pcol + 8 * hh) * 4, mA.memspace, assumed_align=8
        )
        cute.copy(atom2, pair, cute.make_tensor(ptr, cute.make_layout(2)))


def _mbarrier_array_noinit(ptr, stages, op, group, tx_count, arrive_count):
    """Construct the public pipeline barrier wrapper around explicitly initialized storage."""
    obj = object.__new__(pipeline.MbarrierArray)
    obj.barrier_storage = ptr
    obj.tx_count = tx_count
    obj.num_stages = stages
    obj.op_type = op
    obj.cg = group
    obj.arrive_count = arrive_count
    obj.mbarrier_layout = pipeline.MbarrierLayout.V0
    obj.name = ""
    obj.mbarrier_base = ptr
    return obj


class X3Gemm:
    """y (M, K) fp32 = A (M, N) fp32 @ W (N, K) bf16, three_term on wgmma; optionally a second output y2 = A @ W2 on extra N tiles of the same grid (o_dv_bwd); split-K over the S CTAs of a (1, 1, S) cluster, partials reduced through DSMEM in a fixed rank order."""

    def __init__(
        self,
        wm,
        ki,
        bn,
        stages,
        split,
        dual,
        use_pdl,
        gsplit=False,
        prew=2,
        promote64=True,
        mixed=False,
        l2pf=0,
        kperm=False,
        cperm=False,
        dbl=False,
    ):
        self.dbl = dbl and promote64 and not mixed
        self.kperm = kperm
        self.cperm = cperm
        self.gsplit, self.prew, self.promote64, self.mixed = gsplit, prew, promote64, mixed
        self.l2pf = l2pf
        self.wm, self.ki, self.wg = wm, ki, (2 if ki else wm)
        self.bm, self.bn, self.stages, self.split, self.dual, self.use_pdl = (
            64 * wm,
            bn,
            stages,
            split,
            dual,
            use_pdl,
        )
        self.threads = 128 * (self.wg + 1)

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mY: cute.Tensor,
        mB2: cute.Tensor,
        mY2: cute.Tensor,
        mW: cute.Tensor,
        stream: cuda.CUstream,
    ):
        tile = (self.bm, self.bn, BK)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            (self.wm, 1, 1),
            tiler_mn=(64, self.bn),
            a_source=warpgroup.OperandSource.RMEM,
        )
        a_l = sm90_utils.make_smem_layout_a(utils.LayoutEnum.ROW_MAJOR, tile, Float32, self.stages)
        b_l = sm90_utils.make_smem_layout_b(utils.LayoutEnum.COL_MAJOR, tile, BFloat16, self.stages)
        tma_a, tA = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mA, cute.slice_(a_l, (None, None, 0)), (self.bm, BK)
        )
        tma_b, tB = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB, cute.slice_(b_l, (None, None, 0)), (self.bn, BK)
        )
        tma_b2, tB2 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB2, cute.slice_(b_l, (None, None, 0)), (self.bn, BK)
        )

        cl = self.split > 1 and not self.gsplit
        recv_n = self.bm * self.bn if cl else 4
        stg_n = 64 * (self.bn + 8) if self.ki else 4

        @cute.struct
        class Storage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 1]
            sA: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(a_l)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(b_l)], 1024]
            recv: cute.struct.Align[cute.struct.MemRange[Float32, recv_n], 1024]
            stg: cute.struct.Align[cute.struct.MemRange[Float32, stg_n], 1024]

        self.storage = Storage
        nt = cute.ceil_div(mY.shape[1], self.bn)
        if const_expr(self.dual):
            nt = nt + cute.ceil_div(mY2.shape[1], self.bn)
        grid = (nt, cute.ceil_div(mY.shape[0], self.bm), self.split)
        self.kernel(tma_a, tA, tma_b, tB, tma_b2, tB2, mY, mY2, mW, tiled_mma, a_l, b_l).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            cluster=[1, 1, 1 if self.gsplit else self.split],
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1 if ((self.bn % 64 != 0 and self.bn > 64) or self.dbl) else 0,
        )

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_b2: cute.CopyAtom,
        mB2: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mW: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_l: cute.ComposedLayout,
        b_l: cute.ComposedLayout,
    ):
        S = self.split
        stages = self.stages
        nthr_c = 128 * self.wg
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bn_idx, bm_idx, bz = cute.arch.block_idx()
        pwarp = 4 * self.wg
        if warp_idx == pwarp:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            if const_expr(self.dual):
                cpasync.prefetch_descriptor(tma_b2)

        smem = utils.SmemAllocator()
        st = smem.allocate(self.storage)
        tx = cute.size_in_bytes(Float32, cute.slice_(a_l, (None, None, 0))) + cute.size_in_bytes(
            BFloat16, cute.slice_(b_l, (None, None, 0))
        )
        mbar = st.mbar.data_ptr().align(min_align=8)
        consumer_count = 4 if self.ki else self.wg * 4
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_count)
        full = _mbarrier_array_noinit(
            mbar, stages, pipeline.PipelineOp.TmaLoad, producer_group, tx, 1
        )
        empty = _mbarrier_array_noinit(
            mbar + stages,
            stages,
            pipeline.PipelineOp.AsyncThread,
            consumer_group,
            0,
            consumer_count,
        )
        if tidx == 0:
            for i in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(mbar + i, 1)
                cute.arch.mbarrier_init(mbar + stages + i, consumer_count)
        pipe = pipeline.PipelineTmaAsync(full, empty, stages, None, None, (tidx % 32) == 0)
        pipeline.pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        sA = st.sA.get_tensor(a_l.outer, swizzle=a_l.inner)
        sB = st.sB.get_tensor(b_l.outer, swizzle=b_l.inner)

        nt1 = cute.ceil_div(mY.shape[1], self.bn)
        bn_loc = bn_idx
        is2 = Int32(0)
        if const_expr(self.dual):
            if bn_idx >= nt1:
                bn_loc = bn_idx - nt1
                is2 = Int32(1)

        gA = cute.local_tile(mA, (self.bm, BK), (bm_idx, None))
        gB = cute.local_tile(mB, (self.bn, BK), (bn_loc, None))
        gB2 = cute.local_tile(mB2, (self.bn, BK), (bn_loc, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2)
        )
        tBsB2, tBgB2 = cpasync.tma_partition(
            tma_b2, 0, cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gB2, 0, 2)
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=(1, 1))
        if const_expr(S > 1 and not self.gsplit):
            if tidx == 0:
                cute.arch.mbarrier_init(st.rbar.data_ptr(), 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

        ng = cute.size(gA, mode=[2]) // 2
        g0 = (bz * ng) // S
        g1 = ((bz + 1) * ng) // S
        kb = 2 * g0
        nk = 2 * (g1 - g0)

        cY = cute.make_identity_tensor((self.bm, self.bn))
        r0 = bm_idx * self.bm
        c0 = bn_loc * self.bn
        m_lim = mY.shape[0]
        n_lim = mY.shape[1]
        if const_expr(self.dual):
            if is2 == 1:
                n_lim = mY2.shape[1]

        if warp_idx >= pwarp:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == pwarp:
                npre = cutlass.min(min(stages, self.prew), nk)
                prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, stages)
                for _ in cutlass.range(npre, unroll=1):
                    pipe.producer_acquire(prod)
                    if is2 == 1:
                        cute.copy(
                            tma_b2,
                            tBgB2[(None, kb + prod.count)],
                            tBsB2[(None, prod.index)],
                            tma_bar_ptr=pipe.producer_get_barrier(prod),
                        )
                    else:
                        cute.copy(
                            tma_b,
                            tBgB[(None, kb + prod.count)],
                            tBsB[(None, prod.index)],
                            tma_bar_ptr=pipe.producer_get_barrier(prod),
                        )
                    pipe.producer_commit(prod)
                    prod.advance()
                if const_expr(self.l2pf > 0):
                    ntot = cute.ceil_div(mY.shape[1], self.bn)
                    if const_expr(self.dual):
                        ntot = ntot + cute.ceil_div(mY2.shape[1], self.bn)
                    hn = ntot // 2
                    if bn_idx < ntot - hn:
                        bp = bn_idx + hn
                        npf = cutlass.min(self.l2pf, nk)
                        if const_expr(self.dual):
                            if bp >= nt1:
                                gBp2 = cute.local_tile(mB2, (self.bn, BK), (bp - nt1, None))
                                _, tBgBp2 = cpasync.tma_partition(
                                    tma_b2,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sB, 0, 2),
                                    cute.group_modes(gBp2, 0, 2),
                                )
                                for j in cutlass.range(npf, unroll=1):
                                    cute.prefetch(tma_b2, tBgBp2[(None, kb + j)])
                            else:
                                gBp = cute.local_tile(mB, (self.bn, BK), (bp, None))
                                _, tBgBp = cpasync.tma_partition(
                                    tma_b,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sB, 0, 2),
                                    cute.group_modes(gBp, 0, 2),
                                )
                                for j in cutlass.range(npf, unroll=1):
                                    cute.prefetch(tma_b, tBgBp[(None, kb + j)])
                        else:
                            gBp = cute.local_tile(mB, (self.bn, BK), (bp, None))
                            _, tBgBp = cpasync.tma_partition(
                                tma_b,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sB, 0, 2),
                                cute.group_modes(gBp, 0, 2),
                            )
                            for j in cutlass.range(npf, unroll=1):
                                cute.prefetch(tma_b, tBgBp[(None, kb + j)])
                cute.arch.griddepcontrol_wait()
                pa = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, stages)
                for _ in cutlass.range(npre, unroll=1):
                    cute.copy(
                        tma_a,
                        tAgA[(None, kb + pa.count)],
                        tAsA[(None, pa.index)],
                        tma_bar_ptr=pipe.producer_get_barrier(pa),
                    )
                    pa.advance()
                for _ in cutlass.range(npre, nk, unroll=1):
                    pipe.producer_acquire(prod)
                    cute.copy(
                        tma_a,
                        tAgA[(None, kb + prod.count)],
                        tAsA[(None, prod.index)],
                        tma_bar_ptr=pipe.producer_get_barrier(prod),
                    )
                    if is2 == 1:
                        cute.copy(
                            tma_b2,
                            tBgB2[(None, kb + prod.count)],
                            tBsB2[(None, prod.index)],
                            tma_bar_ptr=pipe.producer_get_barrier(prod),
                        )
                    else:
                        cute.copy(
                            tma_b,
                            tBgB[(None, kb + prod.count)],
                            tBsB[(None, prod.index)],
                            tma_bar_ptr=pipe.producer_get_barrier(prod),
                        )
                    pipe.producer_commit(prod)
                    prod.advance()
                pipe.producer_tail(prod)
            else:
                cute.arch.griddepcontrol_wait()
        else:
            cute.arch.setmaxregister_increase(232)
            cute.arch.griddepcontrol_wait()
            ctid = tidx
            wgc = ctid // 128
            thr_mma = tiled_mma.get_slice(ctid % 128 if const_expr(self.ki) else ctid)
            frow = 16 * ((ctid % 128) // 32) + (ctid % 32) // 4
            if const_expr(not self.ki):
                frow = frow + 64 * (ctid // 128)
            fq = ctid % 4
            sab = st.sA.data_ptr().toint()
            sAv = sA
            if const_expr(self.cperm):
                sAv = cute.composition(
                    sA,
                    (
                        cute.make_layout(self.bm),
                        cute.make_layout((4, 2, 4, BK // 32), stride=(1, 16, 4, 32)),
                        cute.make_layout(stages),
                    ),
                )
            tCsA = thr_mma.partition_A(sAv)
            tCsB = thr_mma.partition_B(sB)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            a_shape = thr_mma.partition_shape_A((self.bm, BK))
            rAf = cute.make_rmem_tensor(a_shape, Float32)
            rR = cute.make_rmem_tensor(a_shape, Float32)
            rL = cute.make_rmem_tensor(a_shape, Float32)
            _rRi = cute.recast_tensor(rR, Int32)
            _rLi = cute.recast_tensor(rL, Int32)
            rAh = tiled_mma.make_fragment_A(a_shape)
            rAl = tiled_mma.make_fragment_A(a_shape)
            rAu = tiled_mma.make_fragment_A(a_shape)
            _rAl32 = cute.recast_tensor(rAl, Int32)
            _rAu32 = cute.recast_tensor(rAu, Int32)
            nfr = cute.size(rAf)
            tCcY = thr_mma.partition_C(cY)
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.bm, self.bn)), Float32)
            tot = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.bm, self.bn)), Float32)
            tot.fill(0.0)
            nkb = cute.size(rAh, mode=[2])
            step = 2 if const_expr(self.ki) else 1
            nkw = nk
            first = Int32(0)
            if const_expr(self.ki):
                nkw = nk // 2
                first = wgc
            cst = pipeline.PipelineState(stages, first, first, Int32(0))
            rst = pipeline.PipelineState(stages, first, first, Int32(0))
            if const_expr(self.dbl):
                acc1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.bm, self.bn)), Float32)
                pipe.consumer_wait(cst)
                self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
                sidx = cst.index
                for _ in cutlass.range_constexpr(step):
                    cst.advance()
                self._split(rAf, rAh, rAl, rAu, nfr, 0)
                for _ in cutlass.range(nkw // 2 - 1 + nkw % 2, unroll=1):
                    sidx, cst, rst = self._pair_dbl(
                        tiled_mma,
                        acc,
                        acc1,
                        tot,
                        rAf,
                        rAh,
                        rAl,
                        rAu,
                        tCrB,
                        tCsA,
                        nkb,
                        nfr,
                        frow,
                        fq,
                        sab,
                        a_l,
                        pipe,
                        cst,
                        rst,
                        sidx,
                        step,
                        True,
                    )
                if nkw % 2 == 0:
                    sidx, cst, rst = self._pair_dbl(
                        tiled_mma,
                        acc,
                        acc1,
                        tot,
                        rAf,
                        rAh,
                        rAl,
                        rAu,
                        tCrB,
                        tCsA,
                        nkb,
                        nfr,
                        frow,
                        fq,
                        sab,
                        a_l,
                        pipe,
                        cst,
                        rst,
                        sidx,
                        step,
                        False,
                    )
                else:
                    for q in cutlass.range_constexpr(2):
                        warpgroup.fence()
                        self._mma(tiled_mma, acc, rAh, rAl, rAu, tCrB, sidx, nkb, q, q != 0)
                        warpgroup.commit_group()
                        if const_expr(q == 0):
                            self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                            self._split(rAf, rAh, rAl, rAu, nfr, 1)
                    warpgroup.wait_group(0)
                    pipe.consumer_release(rst)
                    for _ in cutlass.range_constexpr(step):
                        rst.advance()
                    tot.store(tot.load() + acc.load())
            else:
                pipe.consumer_wait(cst)
                self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
                sidx = cst.index
                for _ in cutlass.range_constexpr(step):
                    cst.advance()
                self._split(rAf, rAh, rAl, rAu, nfr, 0)
                ngr = nkw // 2
                nrefill = ngr - 1 + (nkw % 2)
                if const_expr(self.mixed):
                    nrefill = nrefill - 1
                for _ in cutlass.range(nrefill, unroll=1):
                    for q in cutlass.range_constexpr(4):
                        hh = q % 2
                        warpgroup.fence()
                        self._mma(
                            tiled_mma,
                            acc,
                            rAh,
                            rAl,
                            rAu,
                            tCrB,
                            sidx,
                            nkb,
                            hh,
                            (hh != 0) if const_expr(self.promote64) else (q != 0),
                        )
                        warpgroup.commit_group()
                        if const_expr(hh == 1):
                            pipe.consumer_wait(cst)
                            self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
                            sidx = cst.index
                            for _ in cutlass.range_constexpr(step):
                                cst.advance()
                        if const_expr(self.promote64):
                            if const_expr(hh == 1):
                                warpgroup.wait_group(0)
                                pipe.consumer_release(rst)
                                for _ in cutlass.range_constexpr(step):
                                    rst.advance()
                                tot.store(tot.load() + acc.load())
                            else:
                                warpgroup.wait_group(1)
                                self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                            self._split(rAf, rAh, rAl, rAu, nfr, 1 - hh)
                        else:
                            warpgroup.wait_group(1)
                            if const_expr(q == 2):
                                pipe.consumer_release(rst)
                                for _ in cutlass.range_constexpr(step):
                                    rst.advance()
                            if const_expr(hh == 0):
                                self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                            self._split(rAf, rAh, rAl, rAu, nfr, 1 - hh)
                            if const_expr(q == 3):
                                warpgroup.wait_group(0)
                                pipe.consumer_release(rst)
                                for _ in cutlass.range_constexpr(step):
                                    rst.advance()
                                tot.store(tot.load() + acc.load())
                if const_expr(self.mixed):
                    for mq in cutlass.range_constexpr(4):
                        mh = mq % 2
                        warpgroup.fence()
                        self._mma(tiled_mma, acc, rAh, rAl, rAu, tCrB, sidx, nkb, mh, mh != 0)
                        warpgroup.commit_group()
                        if const_expr(mh == 1):
                            pipe.consumer_wait(cst)
                            self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
                            sidx = cst.index
                            for _ in cutlass.range_constexpr(step):
                                cst.advance()
                            warpgroup.wait_group(0)
                            pipe.consumer_release(rst)
                            for _ in cutlass.range_constexpr(step):
                                rst.advance()
                            tot.store(tot.load() + acc.load())
                        else:
                            warpgroup.wait_group(1)
                            self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                        self._split(rAf, rAh, rAl, rAu, nfr, 1 - mh)
                if nkw % 2 == 0:
                    for q in cutlass.range_constexpr(4):
                        hh = q % 2
                        warpgroup.fence()
                        self._mma(
                            tiled_mma,
                            acc,
                            rAh,
                            rAl,
                            rAu,
                            tCrB,
                            sidx,
                            nkb,
                            hh,
                            (hh != 0) if const_expr(self.promote64 or self.mixed) else (q != 0),
                        )
                        warpgroup.commit_group()
                        if const_expr(q != 3):
                            if const_expr(hh == 1):
                                pipe.consumer_wait(cst)
                                self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
                                sidx = cst.index
                                for _ in cutlass.range_constexpr(step):
                                    cst.advance()
                            if const_expr(self.promote64 or self.mixed):
                                if const_expr(hh == 1):
                                    warpgroup.wait_group(0)
                                    pipe.consumer_release(rst)
                                    for _ in cutlass.range_constexpr(step):
                                        rst.advance()
                                    tot.store(tot.load() + acc.load())
                                else:
                                    warpgroup.wait_group(1)
                                    self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                                self._split(rAf, rAh, rAl, rAu, nfr, 1 - hh)
                            else:
                                warpgroup.wait_group(1)
                                if const_expr(q == 2):
                                    pipe.consumer_release(rst)
                                    for _ in cutlass.range_constexpr(step):
                                        rst.advance()
                                if const_expr(hh == 0):
                                    self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                                self._split(rAf, rAh, rAl, rAu, nfr, 1 - hh)
                        if const_expr(q == 3):
                            warpgroup.wait_group(0)
                            pipe.consumer_release(rst)
                            for _ in cutlass.range_constexpr(step):
                                rst.advance()
                            tot.store(tot.load() + acc.load())
                else:
                    for q in cutlass.range_constexpr(2):
                        warpgroup.fence()
                        self._mma(tiled_mma, acc, rAh, rAl, rAu, tCrB, sidx, nkb, q, q != 0)
                        warpgroup.commit_group()
                        if const_expr(q == 0):
                            warpgroup.wait_group(1)
                            self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
                            self._split(rAf, rAh, rAl, rAu, nfr, 1)
                    warpgroup.wait_group(0)
                    pipe.consumer_release(rst)
                    tot.store(tot.load() + acc.load())
            ep = True
            if const_expr(self.ki):
                if wgc == 1:
                    sQ = cute.make_tensor(
                        st.stg.data_ptr(),
                        cute.make_layout((self.bm, self.bn + 8), stride=(self.bn + 8, 1)),
                    )
                    for i in cutlass.range_constexpr(cute.size(tot)):
                        crd = tCcY[i]
                        sQ[crd[0], crd[1]] = tot[i]
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
            if ep:
                if const_expr(self.gsplit):
                    cute.arch.griddepcontrol_launch_dependents()
                ep_n = nthr_c
                PS = self.bn + 8
                if const_expr(not self.ki):
                    if const_expr(self.wg > 1):
                        cute.arch.barrier(barrier_id=2, number_of_threads=ep_n)
                sP = cute.make_tensor(
                    st.sA.data_ptr(), cute.make_layout((self.bm, PS), stride=(PS, 1))
                )
                if const_expr(self.ki):
                    if wgc == 0:
                        for i in cutlass.range_constexpr(cute.size(tot)):
                            crd = tCcY[i]
                            sP[crd[0], crd[1]] = tot[i]
                else:
                    for i in cutlass.range_constexpr(cute.size(tot)):
                        crd = tCcY[i]
                        sP[crd[0], crd[1]] = tot[i]
                cute.arch.barrier(barrier_id=2, number_of_threads=ep_n)
                ncol = mY.shape[1]
                if const_expr(self.dual):
                    if is2 == 1:
                        ncol = mY2.shape[1]
                atom4 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                )
                sP4 = cute.make_tensor(
                    st.sA.data_ptr(),
                    cute.make_layout((self.bm, self.bn // 4, 4), stride=(PS, 4, 1)),
                )
                sQ4 = cute.make_tensor(
                    st.stg.data_ptr(),
                    cute.make_layout((self.bm, self.bn // 4, 4), stride=(PS, 4, 1)),
                )
                r4 = cute.make_rmem_tensor((4,), Float32)
                if const_expr(self.gsplit):
                    tot_n = m_lim * mY.shape[1]
                    if const_expr(self.dual):
                        tot_n = tot_n + m_lim * mY2.shape[1]
                    base = bz * tot_n
                    if const_expr(self.dual):
                        if is2 == 1:
                            base = base + m_lim * mY.shape[1]
                    for f in cutlass.range(ctid, self.bm * self.bn // 4, ep_n, unroll=2):
                        row = f // (self.bn // 4)
                        c4 = f - row * (self.bn // 4)
                        col = c4 * 4
                        gm = r0 + row
                        gn = c0 + col
                        if gm < m_lim:
                            if gn + 3 < n_lim:
                                r4.store(self._tile4(sP4, sQ4, row, c4))
                                off = cutlass.Int64(base + gm * ncol + gn) * 4
                                ptr = cute.make_ptr(
                                    Float32,
                                    mW.iterator.toint() + off,
                                    mW.memspace,
                                    assumed_align=16,
                                )
                                cute.copy(atom4, r4, cute.make_tensor(ptr, cute.make_layout(4)))
                elif const_expr(S == 1):
                    for f in cutlass.range(ctid, self.bm * self.bn // 4, ep_n, unroll=2):
                        row = f // (self.bn // 4)
                        c4 = f - row * (self.bn // 4)
                        col = c4 * 4
                        gm = r0 + row
                        gn = c0 + col
                        if gm < m_lim:
                            if gn + 3 < n_lim:
                                r4.store(self._tile4(sP4, sQ4, row, c4))
                                if const_expr(self.dual):
                                    if is2 == 1:
                                        off = cutlass.Int64(gm * ncol + gn) * 4
                                        ptr = cute.make_ptr(
                                            Float32,
                                            mY2.iterator.toint() + off,
                                            mY2.memspace,
                                            assumed_align=16,
                                        )
                                        cute.copy(
                                            atom4, r4, cute.make_tensor(ptr, cute.make_layout(4))
                                        )
                                    else:
                                        off = cutlass.Int64(gm * ncol + gn) * 4
                                        ptr = cute.make_ptr(
                                            Float32,
                                            mY.iterator.toint() + off,
                                            mY.memspace,
                                            assumed_align=16,
                                        )
                                        cute.copy(
                                            atom4, r4, cute.make_tensor(ptr, cute.make_layout(4))
                                        )
                                else:
                                    off = cutlass.Int64(gm * ncol + gn) * 4
                                    ptr = cute.make_ptr(
                                        Float32,
                                        mY.iterator.toint() + off,
                                        mY.memspace,
                                        assumed_align=16,
                                    )
                                    cute.copy(atom4, r4, cute.make_tensor(ptr, cute.make_layout(4)))
                else:
                    RB = self.bm // S
                    rbar = st.rbar.data_ptr()
                    rptr = st.recv.data_ptr()
                    if ctid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(rbar, self.bm * self.bn * 4)
                    dsm_atom4 = cute.make_copy_atom(
                        cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128
                    )
                    global_atom4 = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
                    )
                    recv4 = cute.make_tensor(
                        rptr,
                        cute.make_layout(
                            (S, RB, self.bn // 4, 4), stride=(RB * self.bn, self.bn, 4, 1)
                        ),
                    )
                    for f in cutlass.range(ctid, self.bm * self.bn // 4, ep_n, unroll=2):
                        row = f // (self.bn // 4)
                        c4 = f - row * (self.bn // 4)
                        owner = row // RB
                        r4.store(self._tile4(sP4, sQ4, row, c4))
                        dst = cute.make_tensor(
                            cute.arch.map_dsmem_ptr(
                                recv4[bz, row - owner * RB, c4, None].iterator, owner
                            ),
                            cute.make_layout(4),
                        )
                        cute.copy(dsm_atom4, r4, dst, mbar_ptr=cute.arch.map_dsmem_ptr(rbar, owner))
                    cute.arch.mbarrier_wait(rbar, 0)
                    if const_expr(S >= 2):
                        sums4 = cute.make_rmem_tensor((4,), Float32)
                        for f in cutlass.range(ctid, RB * self.bn // 4, ep_n, unroll=2):
                            row = f // (self.bn // 4)
                            c4 = f - row * (self.bn // 4)
                            sums4.fill(0.0)
                            for rk in cutlass.range_constexpr(S):
                                for q in cutlass.range_constexpr(4):
                                    sums4[q] = sums4[q] + recv4[rk, row, c4, q]
                            col = c4 * 4
                            gm = r0 + bz * RB + row
                            gn = c0 + col
                            if gm < m_lim:
                                if gn + 3 < n_lim:
                                    if const_expr(self.dual):
                                        if is2 == 1:
                                            off = cutlass.Int64(gm * ncol + gn) * 4
                                            ptr = cute.make_ptr(
                                                Float32,
                                                mY2.iterator.toint() + off,
                                                mY2.memspace,
                                                assumed_align=16,
                                            )
                                            cute.copy(
                                                global_atom4,
                                                sums4,
                                                cute.make_tensor(ptr, cute.make_layout(4)),
                                            )
                                        else:
                                            off = cutlass.Int64(gm * ncol + gn) * 4
                                            ptr = cute.make_ptr(
                                                Float32,
                                                mY.iterator.toint() + off,
                                                mY.memspace,
                                                assumed_align=16,
                                            )
                                            cute.copy(
                                                global_atom4,
                                                sums4,
                                                cute.make_tensor(ptr, cute.make_layout(4)),
                                            )
                                    else:
                                        off = cutlass.Int64(gm * ncol + gn) * 4
                                        ptr = cute.make_ptr(
                                            Float32,
                                            mY.iterator.toint() + off,
                                            mY.memspace,
                                            assumed_align=16,
                                        )
                                        cute.copy(
                                            global_atom4,
                                            sums4,
                                            cute.make_tensor(ptr, cute.make_layout(4)),
                                        )
                    else:
                        recv = cute.make_tensor(rptr, cute.make_layout((S * RB * self.bn,)))
                        for f in cutlass.range(ctid, RB * self.bn, ep_n, unroll=4):
                            sm = Float32(0.0)
                            for rk in cutlass.range_constexpr(S):
                                sm = sm + recv[rk * RB * self.bn + f]
                            row = f // self.bn
                            col = f - row * self.bn
                            gm = r0 + bz * RB + row
                            gn = c0 + col
                            if gm < m_lim:
                                if gn < n_lim:
                                    if const_expr(self.dual):
                                        if is2 == 1:
                                            mY2[gm, gn] = sm
                                        else:
                                            mY[gm, gn] = sm
                                    else:
                                        mY[gm, gn] = sm

    @cute.jit
    def _pair_dbl(
        self,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        acc1: cute.Tensor,
        tot: cute.Tensor,
        rAf: cute.Tensor,
        rAh: cute.Tensor,
        rAl: cute.Tensor,
        rAu: cute.Tensor,
        tCrB: cute.Tensor,
        tCsA: cute.Tensor,
        nkb: cutlass.Constexpr[int],
        nfr: cutlass.Constexpr[int],
        frow: Int32,
        fq: Int32,
        sab: Int32,
        a_l: cute.ComposedLayout,
        pipe,
        cst,
        rst,
        sidx: Int32,
        step: cutlass.Constexpr[int],
        refill: cutlass.Constexpr[bool],
    ):
        """One k-tile pair (A = stage sidx, its half 0 already split into bank 0; B = the next stage) of the two-partial loop."""
        warpgroup.fence()
        self._mma(tiled_mma, acc, rAh, rAl, rAu, tCrB, sidx, nkb, 0, False)
        warpgroup.commit_group()
        self._load_frag(rAf, tCsA, sidx, 1, frow, fq, sab, a_l)
        self._split(rAf, rAh, rAl, rAu, nfr, 1)
        warpgroup.fence()
        self._mma(tiled_mma, acc, rAh, rAl, rAu, tCrB, sidx, nkb, 1, True)
        warpgroup.commit_group()
        pipe.consumer_wait(cst)
        self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
        sidb = cst.index
        for _ in cutlass.range_constexpr(step):
            cst.advance()
        warpgroup.wait_group(1)
        self._split(rAf, rAh, rAl, rAu, nfr, 0)
        warpgroup.fence()
        self._mma(tiled_mma, acc1, rAh, rAl, rAu, tCrB, sidb, nkb, 0, False)
        warpgroup.commit_group()
        warpgroup.wait_group(1)
        pipe.consumer_release(rst)
        for _ in cutlass.range_constexpr(step):
            rst.advance()
        tot.store(tot.load() + acc.load())
        self._load_frag(rAf, tCsA, sidb, 1, frow, fq, sab, a_l)
        self._split(rAf, rAh, rAl, rAu, nfr, 1)
        warpgroup.fence()
        self._mma(tiled_mma, acc1, rAh, rAl, rAu, tCrB, sidb, nkb, 1, True)
        warpgroup.commit_group()
        snext = sidb
        if const_expr(refill):
            pipe.consumer_wait(cst)
            self._load_frag(rAf, tCsA, cst.index, 0, frow, fq, sab, a_l)
            snext = cst.index
            for _ in cutlass.range_constexpr(step):
                cst.advance()
        warpgroup.wait_group(0)
        pipe.consumer_release(rst)
        for _ in cutlass.range_constexpr(step):
            rst.advance()
        tot.store(tot.load() + acc1.load())
        if const_expr(refill):
            self._split(rAf, rAh, rAl, rAu, nfr, 0)
        return snext, cst, rst

    @cute.jit
    def _tile4(self, sP4: cute.Tensor, sQ4: cute.Tensor, row: Int32, c4: Int32):
        v = sP4[row, c4, None].load()
        if const_expr(self.ki):
            v = v + sQ4[row, c4, None].load()
        return v

    @cute.jit
    def _load_frag(
        self,
        rAf: cute.Tensor,
        tCsA: cute.Tensor,
        sidx: Int32,
        half: cutlass.Constexpr[int],
        frow: Int32,
        fq: Int32,
        sab: Int32,
        a_l: cute.ComposedLayout,
    ):
        """kperm: fill k-half(s) of the fp32 A fragment from the k32-permuted stage: per 32-k half and row, the lane's eight values are physical columns 32 h + 8 q + [0, 8)."""
        if const_expr(not self.kperm):
            self._load_frag_old(rAf, tCsA, sidx, half)
        elif const_expr(not self.ki or self.bn == 96):
            if const_expr(half == 0):
                self._load_half(rAf, sidx, 0, frow, fq, sab, a_l)
                self._load_half(rAf, sidx, 1, frow, fq, sab, a_l)
        else:
            self._load_half(rAf, sidx, half, frow, fq, sab, a_l)

    @cute.jit
    def _load_half(
        self,
        rAf: cute.Tensor,
        sidx: Int32,
        h: cutlass.Constexpr[int],
        frow: Int32,
        fq: Int32,
        sab: Int32,
        a_l: cute.ComposedLayout,
    ):
        x4 = cute.make_rmem_tensor((4,), Float32)
        sbase = (
            sab
            + (frow % 8) * 128
            + (frow // 8) * 1024
            + h * (self.bm * 128)
            + sidx * (self.bm * 256)
        )
        for b in cutlass.range_constexpr(2):
            cb = ((2 * fq + b) ^ (frow % 8)) * 16
            for rh in cutlass.range_constexpr(2):
                ptr = cute.make_ptr(
                    Float32, sbase + cb + rh * 1024, cute.AddressSpace.smem, assumed_align=16
                )
                cute.autovec_copy(cute.make_tensor(ptr, cute.make_layout(4)), x4)
                kk = 2 * h + b
                rAf[2 * rh, 0, kk] = x4[0]
                rAf[2 * rh + 1, 0, kk] = x4[1]
                rAf[4 + 2 * rh, 0, kk] = x4[2]
                rAf[4 + 2 * rh + 1, 0, kk] = x4[3]

    @cute.jit
    def _load_frag_old(
        self, rAf: cute.Tensor, tCsA: cute.Tensor, sidx: Int32, half: cutlass.Constexpr[int]
    ):
        """Natural-order A stage (P3 operand / a given cotangent)."""
        """Load 32-k half `half` of the stage's fp32 A fragment (each half is loaded right before it is split, so only one half
        of the fp32 fragment is live)."""
        if const_expr(not self.ki or self.bn == 96):
            if const_expr(half == 0):
                cute.autovec_copy(tCsA[None, None, None, sidx], rAf)
        else:
            nkh = cute.size(rAf, mode=[2]) // 2
            for kq in cutlass.range_constexpr(nkh):
                cute.autovec_copy(
                    tCsA[None, None, half * nkh + kq, sidx], rAf[None, None, half * nkh + kq]
                )

    @cute.jit
    def _split(
        self,
        rAf: cute.Tensor,
        rAh: cute.Tensor,
        rAl: cute.Tensor,
        rAu: cute.Tensor,
        nfr: cutlass.Constexpr[int],
        hh: cutlass.Constexpr[int],
    ):
        """Exact three-term RNE split of k-half hh of the fp32 A fragment, two elements at a time with the packed RNE convert (cvt.rn bf16x2): h = RNE(a), l = RNE(a - h) (a - h exact in fp32), u = (a - h) - l (exact, <= 8 significant bits, so its convert is exact)."""
        pair = cute.make_layout((2, nfr // 2), stride=(1, 2))
        a2 = cute.make_tensor(rAf.iterator, pair)
        h2 = cute.make_tensor(
            cute.recast_ptr(rAh.iterator, dtype=Int32), cute.make_layout(nfr // 2)
        )
        l2 = cute.make_tensor(
            cute.recast_ptr(rAl.iterator, dtype=Int32), cute.make_layout(nfr // 2)
        )
        u2 = cute.make_tensor(
            cute.recast_ptr(rAu.iterator, dtype=Int32), cute.make_layout(nfr // 2)
        )
        wh = cute.make_rmem_tensor((2,), Int32)
        wl = cute.make_rmem_tensor((2,), Int32)
        wh_f = cute.make_tensor(cute.recast_ptr(wh.iterator, dtype=Float32), cute.make_layout(2))
        wl_f = cute.make_tensor(cute.recast_ptr(wl.iterator, dtype=Float32), cute.make_layout(2))
        for jj in cutlass.range_constexpr(nfr // 4):
            j = hh * (nfr // 4) + jj
            a = a2[None, j].load()
            hx = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(a), (2,), BFloat16).bitcast(Int32)[0]
            h2[j] = hx
            wh[0] = hx << 16
            wh[1] = hx & Int32(-65536)
            r = a - wh_f.load()
            lx = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(r), (2,), BFloat16).bitcast(Int32)[0]
            l2[j] = lx
            wl[0] = lx << 16
            wl[1] = lx & Int32(-65536)
            u = r - wl_f.load()
            u2[j] = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(u), (2,), BFloat16).bitcast(Int32)[0]

    @cute.jit
    def _mma(
        self,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        rAh: cute.Tensor,
        rAl: cute.Tensor,
        rAu: cute.Tensor,
        tCrB: cute.Tensor,
        sidx: Int32,
        nkb: cutlass.Constexpr[int],
        hh: cutlass.Constexpr[int],
        accumulate: cutlass.Constexpr[bool],
    ):
        """The three bf16 x bf16 -> fp32 wgmma per k16 of k-half hh into the partial accumulator (zero-initialised unless accumulate)."""
        atom = cute.make_mma_atom(tiled_mma.op)
        atom.set(warpgroup.Field.ACCUMULATE, accumulate)
        for kq in cutlass.range_constexpr(nkb // 2):
            kk = hh * (nkb // 2) + kq
            bfrag = tCrB[None, None, kk, sidx]
            cute.gemm(atom, acc, rAu[None, None, kk], bfrag, acc)
            atom.set(warpgroup.Field.ACCUMULATE, True)
            cute.gemm(atom, acc, rAl[None, None, kk], bfrag, acc)
            cute.gemm(atom, acc, rAh[None, None, kk], bfrag, acc)


class SplitSum:
    """the fixed-order sum of the split-K partials, four adjacent elements per thread (M K and M K2 are multiples of 4, so a quad never straddles y / y2), all S loads issued up front."""

    def __init__(self, split, dual):
        self.split, self.dual = split, dual

    @cute.jit
    def __call__(self, mW: cute.Tensor, mY: cute.Tensor, mY2: cute.Tensor, stream: cuda.CUstream):
        n1 = mY.shape[0] * mY.shape[1]
        tot = n1
        if const_expr(self.dual):
            tot = tot + mY2.shape[0] * mY2.shape[1]
        self.kernel(mW, mY, mY2).launch(
            grid=(cute.ceil_div(tot, 1024), 1, 1), block=[256, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, mW: cute.Tensor, mY: cute.Tensor, mY2: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        n1 = mY.shape[0] * mY.shape[1]
        tot = n1
        if const_expr(self.dual):
            tot = tot + mY2.shape[0] * mY2.shape[1]
        vals = cute.make_rmem_tensor(cute.make_layout((4, self.split)), Float32)
        sums = cute.make_rmem_tensor((4,), Float32)
        i0 = (bidx * 256 + tidx) * 4
        atom4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)

        def v4(t, off):
            p = cute.make_ptr(Float32, t.iterator.toint() + off * 4, t.memspace, assumed_align=16)
            return cute.make_tensor(p, cute.make_layout(4))

        if i0 < tot:
            for r in cutlass.range_constexpr(self.split):
                cute.copy(atom4, v4(mW, cutlass.Int64(r) * tot + i0), vals[None, r])
            for q in cutlass.range_constexpr(4):
                sm = vals[q, 0]
                for r in cutlass.range_constexpr(1, self.split):
                    sm = sm + vals[q, r]
                sums[q] = sm
            if i0 < n1:
                cute.copy(atom4, sums, v4(mY, cutlass.Int64(i0)))
            else:
                if const_expr(self.dual):
                    cute.copy(atom4, sums, v4(mY2, cutlass.Int64(i0 - n1)))


class P3Rows:
    """dt = ([dx_res +] rmsbwd(x_v, g_b, dn)) [* scalar], dt_out = dt, A = rmsbwd(y_br, g_a, dt); masked rows exact zeros."""

    def __init__(self, d, sc, dr, use_pdl, rows, cperm=False):
        self.d, self.sc, self.dr, self.use_pdl, self.rows = d, sc, dr, use_pdl, rows
        self.cperm = cperm
        self.nw = max(1, (d + 255) // 256)
        self.threads = 32 * self.nw
        self.nv = (d // 4 + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        mDn,
        mXv,
        mYb,
        mGa,
        mGb,
        mSc,
        mDxr,
        mMask,
        mDt,
        mA,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(mDn, mXv, mYb, mGa, mGb, mSc, mDxr, mMask, mDt, mA, eps).launch(
            grid=(cute.ceil_div(mDn.shape[0], self.rows), 1, 1),
            block=[self.threads * self.rows, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mDn: cute.Tensor,
        mXv: cute.Tensor,
        mYb: cute.Tensor,
        mGa: cute.Tensor,
        mGb: cute.Tensor,
        mSc: cute.Tensor,
        mDxr: cute.Tensor,
        mMask: cute.Tensor,
        mDt: cute.Tensor,
        mA: cute.Tensor,
        eps: Float32,
    ):
        T, NV, D, NW, R = self.threads, self.nv, self.d, self.nw, self.rows
        D4 = D // 4
        ttid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        gwarp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        grp = gwarp // NW
        warp = gwarp - grp * NW
        tidx = ttid - grp * T
        row_in = bidx * R + grp
        own = row_in < mDn.shape[0]
        row = cutlass.min(row_in, mDn.shape[0] - 1)
        smem = utils.SmemAllocator()
        redall = smem.allocate_tensor(Float32, cute.make_layout((R, 4, NW)), byte_alignment=16)
        red = redall[grp, None, None]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        atom4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        shp = (4, NV)
        xv = cute.make_rmem_tensor(shp, Float32)
        dn = cute.make_rmem_tensor(shp, Float32)
        gb = cute.make_rmem_tensor(shp, Float32)
        dx = cute.make_rmem_tensor(shp, Float32)
        yb = cute.make_rmem_tensor(shp, Float32)
        ga = cute.make_rmem_tensor(shp, Float32)
        dt = cute.make_rmem_tensor(shp, Float32)
        for tt in (xv, dn, gb, dx, yb, ga, dt):
            tt.fill(0.0)
        live = mMask[row] != 0
        scl = Float32(1.0)
        if const_expr(self.sc):
            scl = mSc[0]
        rbase = cutlass.Int64(row) * D

        def v4(t, off):
            p = cute.make_ptr(Float32, t.iterator.toint() + off * 4, t.memspace, assumed_align=16)
            return cute.make_tensor(p, cute.make_layout(4))

        for j in cutlass.range_constexpr(NV):
            c = tidx + T * j
            inb = True
            if const_expr(D4 % T != 0):
                inb = c < D4
            if inb:
                ro = rbase + c * 4
                cute.copy(atom4, v4(mXv, ro), xv[None, j])
                cute.copy(atom4, v4(mDn, ro), dn[None, j])
                cute.copy(atom4, v4(mGb, cutlass.Int64(c * 4)), gb[None, j])
                cute.copy(atom4, v4(mYb, ro), yb[None, j])
                cute.copy(atom4, v4(mGa, cutlass.Int64(c * 4)), ga[None, j])
                if const_expr(self.dr):
                    cute.copy(atom4, v4(mDxr, ro), dx[None, j])
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        for j in cutlass.range_constexpr(NV):
            for q in cutlass.range_constexpr(4):
                s1 = s1 + xv[q, j] * xv[q, j]
                s2 = s2 + xv[q, j] * gb[q, j] * dn[q, j]
                s3 = s3 + yb[q, j] * yb[q, j]
        s1 = cute.arch.warp_reduction_sum(s1)
        s2 = cute.arch.warp_reduction_sum(s2)
        s3 = cute.arch.warp_reduction_sum(s3)
        if const_expr(NW > 1):
            if lane == 0:
                red[0, warp] = s1
                red[1, warp] = s2
                red[2, warp] = s3
            cute.arch.barrier(barrier_id=1 + grp, number_of_threads=T)
            s1 = red[0, 0]
            s2 = red[1, 0]
            s3 = red[2, 0]
            for w in cutlass.range_constexpr(1, NW):
                s1 = s1 + red[0, w]
                s2 = s2 + red[1, w]
                s3 = s3 + red[2, w]
        inv_d = Float32(1.0 / D)
        r = cute.math.rsqrt(s1 * inv_d + eps, fastmath=False)
        cc = r * (s2 * inv_d)
        r2 = cute.math.rsqrt(s3 * inv_d + eps, fastmath=False)
        s4 = Float32(0.0)
        for j in cutlass.range_constexpr(NV):
            for q in cutlass.range_constexpr(4):
                v = r * (gb[q, j] * dn[q, j] - xv[q, j] * r * cc)
                if const_expr(self.dr):
                    v = v + dx[q, j]
                if const_expr(self.sc):
                    v = v * scl
                o = Float32(0.0)
                if live:
                    o = v
                dt[q, j] = o
                s4 = s4 + yb[q, j] * ga[q, j] * o
        for j in cutlass.range_constexpr(NV):
            c = tidx + T * j
            if own:
                if const_expr(D4 % T != 0):
                    if c < D4:
                        cute.copy(atom4, dt[None, j], v4(mDt, rbase + c * 4))
                else:
                    cute.copy(atom4, dt[None, j], v4(mDt, rbase + c * 4))
        s4 = cute.arch.warp_reduction_sum(s4)
        if const_expr(NW > 1):
            if lane == 0:
                red[3, warp] = s4
            cute.arch.barrier(barrier_id=1 + grp, number_of_threads=T)
            s4 = red[3, 0]
            for w in cutlass.range_constexpr(1, NW):
                s4 = s4 + red[3, w]
        c2 = r2 * (s4 * inv_d)
        for j in cutlass.range_constexpr(NV):
            for q in cutlass.range_constexpr(4):
                a = r2 * (ga[q, j] * dt[q, j] - yb[q, j] * r2 * c2)
                o = Float32(0.0)
                if live:
                    o = a
                xv[q, j] = o
            c = tidx + T * j
            pc = c
            if const_expr(self.cperm):
                cj = c & 7
                pc = (c - cj) + (cj >> 1) + ((cj & 1) << 2)
            if own:
                if const_expr(D4 % T != 0):
                    if c < D4:
                        cute.copy(atom4, xv[None, j], v4(mA, rbase + pc * 4))
                else:
                    cute.copy(atom4, xv[None, j], v4(mA, rbase + pc * 4))


class QkvOperand:
    """A (M, N) = [q-norm bwd | dgq | k-norm bwd | dv | dgk] in W_qkv's row order."""

    def __init__(self, use_pdl):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        mDq,
        mDk,
        mDv,
        mDgq,
        mDgk,
        mQk,
        mGq,
        mGk,
        mA,
        hq: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(mDq, mDk, mDv, mDgq, mDgk, mQk, mGq, mGk, mA, hq, eps).launch(
            grid=(mA.shape[0], cute.ceil_div(mA.shape[1], 4 * DH), 1),
            block=[128, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mDq: cute.Tensor,
        mDk: cute.Tensor,
        mDv: cute.Tensor,
        mDgq: cute.Tensor,
        mDgk: cute.Tensor,
        mQk: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mA: cute.Tensor,
        hq: Int32,
        eps: Float32,
    ):
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        row, by, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        n = mA.shape[1]
        gw = mDgq.shape[1]
        qd = hq * DH
        nb = n // DH
        inv_dh = Float32(1.0 / DH)
        b = by * 4 + warp
        _atom4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        atom2 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64)

        def v4(t, off):
            p = cute.make_ptr(Float32, t.iterator.toint() + off * 4, t.memspace, assumed_align=16)
            return cute.make_tensor(p, cute.make_layout(4))

        def ld2(atom, addr, mref, dst):
            src = cute.make_tensor(
                cute.make_ptr(Float32, addr, mref.memspace, assumed_align=8), cute.make_layout(2)
            )
            cute.copy(atom, src, dst)

        r64 = cutlass.Int64(row)
        c4 = lane * 4
        if b < nb:
            col0 = b * DH
            seg = Int32(4)
            if col0 < 3 * qd + gw:
                seg = Int32(3)
            if col0 < 2 * qd + gw:
                seg = Int32(2)
            if col0 < qd + gw:
                seg = Int32(1)
            if col0 < qd:
                seg = Int32(0)
            nrm = Int32(0)
            if seg == 0:
                nrm = Int32(1)
            if seg == 2:
                nrm = Int32(1)
            if nrm == 1:
                is_k = seg == 2
                h = b
                xoff = Int32(0)
                if is_k:
                    h = b - (qd + gw) // DH
                    xoff = qd
                x = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(1, 2)), Float32)
                dd = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(1, 2)), Float32)
                gg = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(1, 2)), Float32)
                wg = cute.make_rmem_tensor((4,), Float32)
                xrow = mQk[row, None].iterator.toint()
                drow = mDq[h, row, None].iterator.toint()
                grow = mGq.iterator.toint()
                if is_k:
                    drow = mDk[h, row, None].iterator.toint()
                    grow = mGk.iterator.toint()
                for hh in cutlass.range_constexpr(2):
                    c = c4 + 2 * hh
                    ld2(atom2, xrow + cutlass.Int64(xoff + h * DH + c) * 4, mQk, x[None, hh])
                    ld2(atom2, drow + cutlass.Int64(c) * 4, mQk, dd[None, hh])
                    ld2(atom2, grow + cutlass.Int64(c) * 4, mQk, gg[None, hh])
                sxx = Float32(0.0)
                swx = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    wg[j] = dd[j] * gg[j]
                for j in cutlass.range_constexpr(4):
                    sxx = sxx + x[j] * x[j]
                    swx = swx + wg[j] * x[j]
                sxx = cute.arch.warp_reduction_sum(sxx)
                swx = cute.arch.warp_reduction_sum(swx)
                inv = cute.math.rsqrt(sxx * inv_dh + eps, fastmath=False)
                mwx = swx * inv_dh
                for j in cutlass.range_constexpr(4):
                    x[j] = inv * (wg[j] - x[j] * (inv * inv * mwx))
                _st_perm(cute.make_tensor(x.iterator, cute.make_layout(4)), mA, r64 * n, col0 + c4)
            else:
                out = cute.make_rmem_tensor(cute.make_layout((2, 2), stride=(1, 2)), Float32)
                src = mDgk[row, None].iterator.toint() + cutlass.Int64(col0 - 3 * qd - gw) * 4
                if seg == 1:
                    src = mDgq[row, None].iterator.toint() + cutlass.Int64(col0 - qd) * 4
                if seg == 3:
                    src = mDv[(col0 - 2 * qd - gw) // DH, row, None].iterator.toint()
                for hh in cutlass.range_constexpr(2):
                    c = c4 + 2 * hh
                    ld2(atom2, src + cutlass.Int64(c) * 4, mQk, out[None, hh])
                _st_perm(
                    cute.make_tensor(out.iterator, cute.make_layout(4)), mA, r64 * n, col0 + c4
                )


class GuOperand:
    """A (M, 2I): dg = t u s (1 + g (1 - s)), du = t g s on the 128-row interleaved gate / up blocks."""

    def __init__(self, use_pdl):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(self, mDh, mGu, mA, stream: cuda.CUstream):
        self.kernel(mDh, mGu, mA).launch(
            grid=(mA.shape[0], cute.ceil_div(mDh.shape[1], 4 * DH), 1),
            block=[128, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, mDh: cute.Tensor, mGu: cute.Tensor, mA: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        row, by, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        i1 = mDh.shape[1]
        nblk = i1 // DH
        jb = by * 4 + tidx // 32
        c4 = (tidx % 32) * 4
        atom4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)

        def v4(t, off):
            p = cute.make_ptr(Float32, t.iterator.toint() + off * 4, t.memspace, assumed_align=16)
            return cute.make_tensor(p, cute.make_layout(4))

        if jb < nblk:
            r64 = cutlass.Int64(row)
            tv = cute.make_rmem_tensor((4,), Float32)
            gv = cute.make_rmem_tensor((4,), Float32)
            uv = cute.make_rmem_tensor((4,), Float32)
            ov = cute.make_rmem_tensor((4, 2), Float32)
            cg = r64 * (2 * i1) + jb * (2 * DH) + c4
            cute.copy(atom4, v4(mDh, r64 * i1 + jb * DH + c4), tv)
            cute.copy(atom4, v4(mGu, cg), gv)
            cute.copy(atom4, v4(mGu, cg + DH), uv)
            for e in cutlass.range_constexpr(4):
                t = tv[e]
                g = gv[e]
                u = uv[e]
                s = Float32(1.0) / (Float32(1.0) + cute.math.exp(-g, fastmath=False))
                ov[e, 0] = t * u * s * (Float32(1.0) + g * (Float32(1.0) - s))
                ov[e, 1] = t * g * s
            _st_perm(ov[None, 0], mA, r64 * (2 * i1), jb * (2 * DH) + c4)
            _st_perm(ov[None, 1], mA, r64 * (2 * i1), jb * (2 * DH) + DH + c4)


_compiled = {}


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _ct(t, lead=None):
    x = from_dlpack(t, assumed_align=16)
    if lead is None:
        lead = t.dim() - 1
    return x.mark_layout_dynamic(leading_dim=lead)


_FORCE = {
    (128, 3584, 768, 0): (1, True, 112, 8, False),
    (256, 3584, 768, 0): (1, True, 112, 4, False),
    (512, 3584, 768, 0): (1, True, 96, 2, False),
    (256, 2048, 768, 0): (1, True, 112, 4, False),
    (512, 6144, 768, 0): (1, True, 96, 2, False),
    (128, 768, 3072, 0): (1, True, 48, 1, False),
    (128, 1024, 4096, 0): (1, True, 64, 1, False),
    (256, 768, 3072, 0): (1, True, 96, 1, False),
    (128, 1280, 5120, 0): (1, True, 80, 1, False),
    (64, 1280, 2048, 192): (1, True, 48, 2, False),
    (128, 6144, 768, 0): (1, True, 96, 8, True),
    (256, 6144, 768, 0): (1, True, 96, 4, True),
    (64, 2048, 3072, 288): (1, True, 128, 4, True),
    (384, 2048, 1024, 0): (1, True, 96, 2, False),
    (512, 2048, 768, 0): (1, True, 96, 2, False),
    (64, 8192, 1024, 0): (1, True, 64, 8, True),
    (128, 2048, 3072, 288): (1, True, 112, 2, False),
    (64, 2048, 8192, 0): (1, True, 128, 2, False),
    (128, 1024, 1024, 96): (1, True, 80, 4, False),
    (128, 1280, 2048, 192): (1, True, 80, 2, False),
    (64, 1280, 5120, 0): (1, True, 80, 2, False),
    (384, 2048, 3072, 288): (2, False, 96, 1, False),
    (256, 768, 1024, 96): (1, True, 80, 2, False),
    (384, 768, 3072, 0): (2, False, 80, 1, False),
    (512, 768, 3072, 0): (2, False, 96, 1, False),
    (384, 1024, 4096, 0): (2, False, 96, 1, False),
    (384, 3584, 1024, 0): (1, True, 96, 2, False),
    (384, 8192, 1024, 0): (1, True, 96, 2, True),
    (384, 10752, 2048, 0): (1, True, 96, 1, False),
    (384, 16384, 2048, 0): (1, True, 96, 1, False),
    (64, 7168, 1280, 0): (1, True, 80, 8, True),
    (64, 10240, 1280, 0): (1, True, 80, 8, True),
    (384, 1280, 2048, 192): (1, True, 112, 1, False),
    (256, 1280, 5120, 0): (2, False, 80, 1, False),
}
_CAP = {1: 132, 2: 132, 3: 120, 4: 120, 5: 100, 6: 108, 7: 98, 8: 112}

_PROMOTE128 = {
    (128, 7168, 1280, 0),
    (256, 7168, 1280, 0),
    (384, 7168, 1280, 0),
    (128, 10752, 2048, 0),
    (640, 768, 1024, 96),
    (128, 10240, 1280, 0),
    (256, 10240, 1280, 0),
    (384, 10240, 1280, 0),
    (256, 8192, 1024, 0),
    (384, 8192, 1024, 0),
    (384, 6144, 768, 0),
    (512, 6144, 768, 0),
    (640, 6144, 768, 0),
    (128, 16384, 2048, 0),
    (256, 1280, 5120, 0),
    (384, 1280, 5120, 0),
    (640, 768, 3072, 0),
    (128, 2048, 8192, 0),
    (256, 2048, 8192, 0),
    (128, 8192, 1024, 0),
    (256, 6144, 768, 0),
}

_PROMOTE_MIXED = {(128, 2048, 3072, 288)}


_L2PF = 2


def _split(tiles, groups):
    sp = 1
    while sp < 8 and tiles * sp * 2 <= 160 and sp * 2 <= groups:
        sp *= 2
    return sp


def _plan(m, n, k, k2):
    """The pure planner of `_gemm`: (wm, ki, bn, sp, gs) for y = a (m, n) @ w (n, k) [+ a @ w2 (n, k2)]."""
    dual = k2 > 0
    ng = n // 128
    ko = k + k2
    row_tiles = -(-m // 64)
    alt_model = (row_tiles == 4 and 2 * n >= 7 * ko) or (
        row_tiles == 2 and (4 * n <= ko or (4 * ko <= n and n <= 6 * ko))
    )
    sm_bw = 3900.0 if alt_model else 5200.0
    tc_overhead = 100 if alt_model else 250
    scalar_overhead = 350 if alt_model else 450
    gsplit_overhead = 3500 if alt_model else 5000
    best = None
    for wm, ki, bn in (
        (1, False, 64),
        (1, False, 128),
        (1, True, 48),
        (1, True, 64),
        (1, True, 80),
        (1, True, 128),
        (2, False, 64),
        (2, False, 128),
    ):
        if wm == 2 and m <= 64:
            continue
        if bn % 64 != 0 and n > 2048:
            continue
        nt = -(-k // bn) + (-(-k2 // bn) if dual else 0)
        mt = -(-m // (64 * wm))
        for gs in (False, True):
            for sp in (1, 2, 4, 8) if not gs else (3, 4, 6, 8, 12, 16, 24, 32):
                if sp > ng or (gs and m * (k + k2) * sp > _LIM):
                    continue
                cap = 132 if gs else _CAP[sp]
                ctas = nt * mt * sp
                waves = -(-ctas // cap)
                if sp > 1 and waves > 1:
                    continue
                kt = 2 * (-(-ng // sp))
                bw = min(64.0, sm_bw / min(ctas, cap))
                per_kt = max(
                    6 * wm * bn + (tc_overhead if (ki or wm == 2) else scalar_overhead),
                    (64 * wm * BK * 4 + bn * BK * 2) / bw,
                )
                cost = waves * (kt * per_kt + 4000)
                if gs:
                    cost += gsplit_overhead + m * ko * sp * 4 / 2000.0
                elif sp > 1:
                    cost += waves * (1500 + 300 * sp) * (4 if wm == 2 else 1)
                if best is None or cost < best[0]:
                    best = (cost, wm, ki, bn, sp, nt, mt, gs)
    _, wm, ki, bn, sp, nt, mt, gs = best
    fc = _FORCE.get((m, n, k, k2))
    if fc is not None:
        wm, ki, bn, sp, gs = fc
    if row_tiles == 2 and 7 * ko <= 4 * n and 4 * n <= 9 * ko and fc is None:
        wm, ki, bn, sp, gs = 1, True, 64, 4, True
    if fc is None and wm == 2 and not ki and sp >= 2 and sp % 2 == 0:
        wm, ki, sp = 1, True, sp // 2
    return wm, ki, bn, sp, gs


def _stages(wm, ki, bn, sp, gs):
    """Pipeline stages of a planned GEMM."""
    stage_bytes = 64 * wm * BK * 4 + bn * BK * 2
    recv_bytes = 64 * wm * bn * 4 if (sp > 1 and not gs) else 0
    stg_bytes = 64 * bn * 4 if ki else 0
    stages = min(8, (216 * 1024 - recv_bytes - stg_bytes) // stage_bytes)
    if ki:
        stages = stages // 2 * 2
    if stages * BK < bn + 8 or stages < 2:
        raise ValueError("gemm smem config")
    return stages


def _gemm(a, w, y, pdl, w2=None, y2=None, prew=2, l2pf=0, kperm=False, cperm=False):
    """y = a @ w (three_term) [and y2 = a @ w2 in the same launch]; a (M, N) fp32, w (N, K) bf16 (used as given, read N-major), y (M, K) fp32."""
    m, n = a.shape
    k = w.shape[1]
    dual = w2 is not None and w2.shape[1] > 0
    if m == 0:
        return
    if n % 128 != 0 or w.shape[0] != n or k % 64 != 0 or m * max(n, k) > _LIM:
        raise ValueError("gemm shape out of scope")
    k2 = w2.shape[1] if dual else 0
    if (m, n, k, k2) == (128, 2048, 3072, 288):
        prew = 1
    wm, ki, bn, sp, gs = _plan(m, n, k, k2)
    stages = _stages(wm, ki, bn, sp, gs)
    mixed = (m, n, k, k2) in _PROMOTE_MIXED
    promote64 = (m, n, k, k2) not in _PROMOTE128 and not mixed
    if -(-m // (64 * wm)) > 1:
        l2pf = 0
    dbl = promote64 and not mixed and bn <= 80
    key = (
        "gemm",
        wm,
        ki,
        bn,
        stages,
        sp,
        dual,
        bool(pdl),
        gs,
        prew,
        promote64,
        mixed,
        l2pf,
        kperm,
        cperm,
        dbl,
    )
    if not dual:
        w2, y2 = w, y
    if gs:
        ws_n = m * (k + k2) * sp
    else:
        ws_n = 16
    ws = torch.empty((ws_n,), dtype=torch.float32, device=y.device)
    args = (_ct(a), _ct(w.t(), 0), _ct(y), _ct(w2.t(), 0), _ct(y2), _ct(ws))
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            X3Gemm(
                wm,
                ki,
                bn,
                stages,
                sp,
                dual,
                bool(pdl),
                gs,
                prew,
                promote64,
                mixed,
                l2pf,
                kperm,
                cperm,
                dbl,
            ),
            *args,
            _stream(),
        )
        _compiled[key] = fn
    fn(*args, _stream())
    if gs:
        rkey = ("sum", sp, dual)
        rargs = (_ct(ws), _ct(y), _ct(y2))
        fn = _compiled.get(rkey)
        if fn is None:
            fn = cute.compile(SplitSum(sp, dual), *rargs, _stream())
            _compiled[rkey] = fn
        fn(*rargs, _stream())


def _p3(p3, n, pdl, k2, cperm=False):
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    m = dn.shape[0]
    if n % 128 != 0 or n > 4096 or dn.shape[1] != n or dt_out.shape != dn.shape:
        raise ValueError("P3 shape out of scope")
    sc, dr = scalar is not None, dx_res is not None
    a = torch.empty((m, n), dtype=torch.float32, device=dn.device)
    thr = 32 * max(1, (n + 255) // 256)
    rows = 1
    tgt = 128 if m == 256 else 64
    while rows < 8 and rows * 2 * tgt <= m and rows * 2 * thr <= 1024:
        rows *= 2
    if k2 > 0 and m <= 64 and 768 <= n and n <= 1280 and 2 * thr <= 1024:
        rows = 2
    key = ("p3", n, sc, dr, False, rows, cperm)
    sc_t = scalar if sc else g_a
    dr_t = dx_res if dr else dn
    args = (
        _ct(dn),
        _ct(x_v),
        _ct(y_br),
        _ct(g_a),
        _ct(g_b),
        _ct(sc_t),
        _ct(dr_t),
        _ct(mask),
        _ct(dt_out),
        _ct(a),
    )
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(P3Rows(n, sc, dr, False, rows, cperm), *args, Float32(eps), _stream())
        _compiled[key] = fn
    fn(*args, Float32(eps), _stream())
    return a


def run_qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False):
    m, hq = qk.shape[0], int(hq)
    gw = int(dgq.shape[1])
    n = 3 * hq * DH + 2 * gw
    if w.shape[0] != n or m == 0:
        if m == 0:
            return
        raise ValueError("qkv geometry out of scope")
    a = torch.empty((m, n), dtype=torch.float32, device=dx.device)
    key = ("qkv", False)
    args = (_ct(dq), _ct(dk), _ct(dv), _ct(dgq), _ct(dgk), _ct(qk), _ct(g_q), _ct(g_k), _ct(a))
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(QkvOperand(False), *args, Int32(hq), Float32(eps), _stream())
        _compiled[key] = fn
    fn(*args, Int32(hq), Float32(eps), _stream())
    _gemm(a, w, dx, True, prew=1, kperm=True)


def run_gate_up_bwd(dh, gu, w, dx, *, pdl=False):
    m, n = gu.shape
    if n % 256 != 0 or dh.shape[1] * 2 != n:
        raise ValueError("gate_up geometry out of scope")
    a = torch.empty((m, n), dtype=torch.float32, device=dx.device)
    key = ("gu", False)
    args = (_ct(dh), _ct(gu), _ct(a))
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(GuOperand(False), *args, _stream())
        _compiled[key] = fn
    fn(*args, _stream())
    _gemm(a, w, dx, True, prew=1, kperm=True)


def _p3_prew(m, n):
    return 1 if (n <= 1024 or (n <= 1280 and m <= 256)) else 2


def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
    OD.run_o_dv_bwd(dy, w_o, w_dv, go, gd, pdl=pdl, p3=p3)


def run_down_bwd(dy, w, dh, *, pdl=False, p3=None):
    first = False
    cperm = False
    if p3 is not None:
        m = p3[1].shape[0]
        cperm = (m >= 128 or (m == 64 and w.shape[0] != 1024)) and w.shape[1] >= 4 * w.shape[0]
        dy = _p3(p3, w.shape[0], pdl, 0, cperm)
        first = True
    _gemm(
        dy,
        w,
        dh,
        first,
        prew=_p3_prew(dy.shape[0], w.shape[0]),
        l2pf=_L2PF if first else 0,
        cperm=cperm,
    )
