# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental H100 x6 epilogue with dedicated producer-group store warps."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync
from entry import (
    BK,
    EPI_PLAIN,
    EPI_SILU_BIAS,
    KSTEPS,
    MMA_THREADS,
    PRODUCER_WARP,
    REG_MMA,
    REG_PRODUCER,
    STAGES_PER_KB,
    X6Gemm,
    _x6_hh,
    _x6_small,
    _x6_split,
)


class X6EpilogueTailLocal(X6Gemm):
    """Same interface and x6 math as X6Gemm; two otherwise idle warps store output."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.use_tma and self.tma_store and self.bm == 128 and not self.save):
            raise AssertionError(
                "assertion failed: self.use_tma and self.tma_store and (self.bm == 128) and (not self.save)"
            )
        if self.bn == 96:
            self.stages = 2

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
            epi_mbar: cute.struct.MemRange[cutlass.Int64, 4]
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
        grid_ctas = cutlass.min(n_work, max_ctas)
        if cutlass.const_expr(not self.hybrid):
            waves = (n_work + max_ctas - 1) // max_ctas
            grid_ctas = (n_work + waves - 1) // waves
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
                grid=(grid_ctas, 1, 1),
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

    @cute.jit
    def store_tiles(
        self,
        epi_pipe,
        sEpi: cute.Tensor,
        tma_y: cute.CopyAtom,
        mYt: cute.Tensor,
        bidx: cutlass.Int32,
        n_store: cutlass.Int32,
        n_ctas: cutlass.Int32,
        num_m: cutlass.Int32,
        num_n: cutlass.Int32,
        mma_wg: cutlass.Constexpr,
    ):
        """One fixed 32-thread warp owns all stores for one MMA group's staging tile."""
        gYt = cute.local_tile(mYt, (64, self.bn), (None, None))
        bSG_s, bSG_g = cpasync.tma_partition(
            tma_y, 0, cute.make_layout(1), cute.group_modes(sEpi, 0, 2), cute.group_modes(gYt, 0, 2)
        )
        cstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        for w in cutlass.range(bidx, n_store, n_ctas, unroll=1):
            m_tile, n_tile = self.tile_coord(w, num_m, num_n)
            epi_pipe.consumer_wait(cstate)
            cute.copy(tma_y, bSG_s[(None, mma_wg)], bSG_g[(None, 2 * m_tile + mma_wg, n_tile)])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            epi_pipe.consumer_release(cstate)
            cstate.advance()

    @cute.jit
    def prefetch_act(
        self,
        tCcY: cute.Tensor,
        mYs: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        bcol: cute.Tensor,
    ):
        """Activation epilogues: load this thread's two row sids and its bn / 4 distinct bias columns at the start of the tile (fragment element i = c + 2 r + 4 j sits in column pair j, so columns repeat across r); the mainloop then hides their latency instead of the tile epilogue waiting on them."""
        m_size = mYs.shape[0]
        n_size = mYs.shape[1]
        dead0 = mSid[cutlass.min(tCcY[0][0], m_size - 1)] < 0
        dead1 = mSid[cutlass.min(tCcY[2][0], m_size - 1)] < 0
        if cutlass.const_expr(self.epi == EPI_SILU_BIAS):
            for q in cutlass.range_constexpr(cute.size(bcol)):
                bcol[q] = mBias[cutlass.min(tCcY[(q % 2) + 4 * (q // 2)][1], n_size - 1)]
        return dead0, dead1

    @cute.jit
    def act_pre(self, acc_m: cute.Tensor, dead0, dead1, bcol: cute.Tensor):
        """acc_m <- silu(acc_m (+ bias)) with the prefetched sids / bias; padding rows exactly 0."""
        v = cute.make_rmem_tensor_like(acc_m)
        for i in cutlass.range_constexpr(cute.size(acc_m)):
            x = acc_m[i]
            if cutlass.const_expr(self.epi == EPI_SILU_BIAS):
                x = x + bcol[(i % 2) + 2 * (i // 4)]
            v[i] = x
        x = v.load()
        e = cute.math.exp2(x * cutlass.Float32(-1.4426950408889634), fastmath=True)
        acc_m.store(x * cute.math.rcp(e + cutlass.Float32(1.0), approx=True, ftz=True))
        dead = [dead0, dead1]
        for i in cutlass.range_constexpr(cute.size(acc_m)):
            if dead[(i // 2) % 2]:
                acc_m[i] = cutlass.Float32(0.0)

    @cute.jit
    def publish_tile(
        self,
        epi0,
        epi1,
        estate,
        mma_wg: cutlass.Int32,
        acc_m: cute.Tensor,
        tCsEpi: cute.Tensor,
        tCcY: cute.Tensor,
        mYs: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        dead0,
        dead1,
        bcol: cute.Tensor,
    ):
        """A fixed 128-thread MMA group publishes one complete tile, then resumes compute."""
        if cutlass.const_expr(self.epi != EPI_PLAIN):
            self.act_pre(acc_m, dead0, dead1, bcol)
        if mma_wg == 0:
            epi0.producer_acquire(estate)
        else:
            epi1.producer_acquire(estate)
        cute.autovec_copy(acc_m, tCsEpi)
        cute.arch.fence_proxy("async.shared", space="cta")
        if mma_wg == 0:
            epi0.producer_commit(estate)
        else:
            epi1.producer_commit(estate)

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

        epi0 = pipeline.PipelineAsync.create(
            barrier_storage=storage.epi_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            defer_sync=True,
        )
        epi1 = pipeline.PipelineAsync.create(
            barrier_storage=storage.epi_mbar.data_ptr() + 2,
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
            defer_sync=True,
        )
        sEpi = storage.sEpi.get_tensor(epi_layout.outer, swizzle=epi_layout.inner)
        n_store = n_work
        if cutlass.const_expr(self.hybrid):
            n_store = n_full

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

        if warp_idx == 1:
            self.store_tiles(epi0, sEpi, tma_y, mYt, bidx, n_store, n_ctas, num_m, num_n, 0)
        if warp_idx == 2:
            self.store_tiles(epi1, sEpi, tma_y, mYt, bidx, n_store, n_ctas, num_m, num_n, 1)

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(REG_MMA)
            x6_mma = self.make_mma()
            thr_mma = x6_mma.get_slice(tidx - 128)
            mma_wg = wg_idx - 1
            tCsEpi = self.make_mma1().get_slice(tidx % 128).partition_C(sEpi[None, None, mma_wg])
            estate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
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
            bcol = cute.make_rmem_tensor((self.bn // 4,), cutlass.Float32)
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
                dead0 = cutlass.Boolean(False)
                dead1 = cutlass.Boolean(False)
                if cutlass.const_expr(self.epi != EPI_PLAIN):
                    dead0, dead1 = self.prefetch_act(tCcY, mYs, mBias, mSid, bcol)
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
                if cutlass.const_expr(self.hybrid):
                    if not is_tail:
                        self.publish_tile(
                            epi0,
                            epi1,
                            estate,
                            mma_wg,
                            acc_m,
                            tCsEpi,
                            tCcY,
                            mYs,
                            mBias,
                            mSid,
                            dead0,
                            dead1,
                            bcol,
                        )
                else:
                    self.publish_tile(
                        epi0,
                        epi1,
                        estate,
                        mma_wg,
                        acc_m,
                        tCsEpi,
                        tCcY,
                        mYs,
                        mBias,
                        mSid,
                        dead0,
                        dead1,
                        bcol,
                    )
                estate.advance()

            published = cutlass.Int32(0)
            if bidx < n_store:
                published = (n_store - bidx + n_ctas - 1) // n_ctas
            if mma_wg == 0:
                elast0 = pipeline.PipelineState(
                    1, published, cutlass.Int32(0), cutlass.Int32(1) ^ (published & 1)
                )
                epi0.producer_tail(elast0)
            else:
                elast1 = pipeline.PipelineState(
                    1, published, cutlass.Int32(0), cutlass.Int32(1) ^ (published & 1)
                )
                epi1.producer_tail(elast1)
        cute.arch.griddepcontrol_wait()
