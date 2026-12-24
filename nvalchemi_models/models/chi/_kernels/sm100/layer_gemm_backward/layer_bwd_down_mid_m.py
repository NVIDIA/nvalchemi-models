# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

"""Persistent warp-specialised SM100 (Blackwell) GEMM of the backward down projection over a row subset.

The kernel is adapted from CUTLASS v4.4.2,
commit da5e086dab31d63815acafdac9a9c5893b1c69e2,
examples/python/CuTeDSL/blackwell/dense_gemm_persistent_prefetch.py::PersistentDenseGemmKernel.kernel.
Our _PGemm keeps that kernel's TMA / tcgen05 warp-specialised persistent-tile structure, and changes it to take a row subset and a second A source, with a programmatic-dependent-launch trigger and the tile planner of the backward down phase.
The inherited notice is reproduced in .licenses/CUTLASS-BSD-3-Clause.txt.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

_num_sms = [0]


def _sms():
    if _num_sms[0] == 0:
        _num_sms[0] = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _num_sms[0]


_max_cl = {}


def _max_clusters(s):
    v = _max_cl.get(s)
    if v is None:
        try:
            v = int(utils.HardwareInfo().get_max_active_clusters(s))
        except Exception:
            v = {1: _sms(), 2: _sms() // 2, 4: _sms() * 7 // 32, 8: 12, 16: 6}.get(s, 1)
        v = max(1, v)
        _max_cl[s] = v
    return v


class _PGemm:
    def __init__(
        self,
        tile_m: int = 256,
        tile_n: int = 256,
        cluster_m: int = 2,
        pdl: bool = True,
        vsrc: bool = False,
        wpre: bool = False,
    ):
        self.pdl = pdl
        self.wpre = wpre
        self.vsrc = vsrc
        self.use_2cta = tile_m == 256
        self.use_2cta_instrs = self.use_2cta
        self.cluster_shape_mn = (cluster_m, 1)
        self.mma_tiler = (tile_m, tile_n, 1)
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta else tcgen05.CtaGroup.ONE
        self.occupancy = 1
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3
        self.use_tma_store = True
        self.arch = "sm_100"

    def _setup(self, a, b, c):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.acc_dtype = Float32
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        k_inst = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], k_inst * 4)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, self.use_2cta, self.c_layout, self.c_dtype
        )
        c_one = sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)
        a_one = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b_one = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one)
        c_bytes_one = cute.size_in_bytes(self.c_dtype, c_one)
        cap = utils.get_smem_capacity_in_bytes()
        self.num_acc_stage = 2
        self.num_c_stage = 2
        self.num_ab_stage = (cap - (1024 + c_bytes_one * self.num_c_stage)) // ab_bytes
        self.num_c_stage += (
            cap - ab_bytes * self.num_ab_stage - (1024 + c_bytes_one * self.num_c_stage)
        ) // c_bytes_one
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(fake, arch=self.arch)
        return tiled_mma

    def launch(
        self,
        a,
        b,
        c,
        max_active_clusters: int,
        stream,
        mt0=None,
        mtc=None,
        trig: bool = False,
        a2=None,
        vinfo=None,
    ):
        tiled_mma = self._setup(a, b, c)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_a2, tma_tensor_a2 = (tma_atom_a, tma_tensor_a)
        if const_expr(self.vsrc):
            tma_atom_a2, tma_tensor_a2 = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a2, a_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
        if vinfo is None:
            vinfo = (Int32(0), Int32(0), Int32(1))
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one)
        ) * atom_thr_size
        epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
        )
        c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[0, (None, None, None)].shape
        if mt0 is None:
            mt0 = Int32(0)
        else:
            num_ctas_mnl = (mtc * 2, num_ctas_mnl[1], num_ctas_mnl[2])
        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, (*self.cluster_shape_mn, 1)
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            tile_sched_params,
            mt0,
            trig,
            tma_atom_a2,
            tma_tensor_a2,
            vinfo[0],
            vinfo[1],
            vinfo[2],
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        mt0: Int32,
        trig: cutlass.Constexpr,
        tma_atom_a2: cute.CopyAtom,
        mA2_mkl: cute.Tensor,
        kv0: Int32,
        kvn: Int32,
        mpt: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if const_expr(trig):
            cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)
            if const_expr(self.vsrc):
                cpasync.prefetch_descriptor(tma_atom_a2)
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumer_threads
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_tile_tot = cute.size(gA_mkl, mode=[3])
        nsplit = cute.size(mC_mnl, mode=[2])
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAgA2 = tAgA
        if const_expr(self.vsrc):
            gA2_mkl = cute.local_tile(
                mA2_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA2 = thr_mma.partition_A(gA2_mkl)
            _, tAgA2 = cpasync.tma_partition(
                tma_atom_a2,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA2, 0, 3),
            )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        tmem.allocate(self.num_tmem_alloc_cols)
        if warp_idx <= self.mma_warp_id:
            tmem.wait_for_alloc()
        if warp_idx == self.tma_warp_id:
            npre = Int32(0)
            if const_expr(self.pdl and self.wpre):
                cur0 = work_tile.tile_idx
                c00 = (cur0[0] // cute.size(tiled_mma.thr_id.shape) + mt0, cur0[1], cur0[2])
                kb00 = cur0[2] * k_tile_tot // nsplit
                npre = cutlass.select_(
                    work_tile.is_valid_tile,
                    cutlass.min(
                        Int32(self.num_ab_stage), (cur0[2] + 1) * k_tile_tot // nsplit - kb00
                    ),
                    Int32(0),
                )
                tBgB_s0 = tBgB[None, c00[1], None, 0]
                tAgA_s0 = tAgA[None, c00[0], None, 0]
                stp = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                for i in cutlass.range(0, npre, 1, unroll=1):
                    ab_pipe.producer_acquire(stp, cutlass.Boolean(True))
                    cute.copy(
                        tma_atom_b,
                        tBgB_s0[None, kb00 + i],
                        tBsB[None, stp.index],
                        tma_bar_ptr=ab_pipe.producer_get_barrier(stp),
                        mcast_mask=b_full_mcast_mask,
                    )
                    stp.advance()
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(self.pdl and self.wpre):
                st0 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                for i in cutlass.range(0, npre, 1, unroll=1):
                    cute.copy(
                        tma_atom_a,
                        tAgA_s0[None, kb00 + i],
                        tAsA[None, st0.index],
                        tma_bar_ptr=ab_pipe.producer_get_barrier(st0),
                        mcast_mask=a_full_mcast_mask,
                    )
                    st0.advance()
                    ab_producer.advance()
            first = Int32(1)
            while work_tile.is_valid_tile:
                cur = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur[0] // cute.size(tiled_mma.thr_id.shape) + mt0,
                    cur[1],
                    cur[2],
                )
                kb0 = cur[2] * k_tile_tot // nsplit
                k_tile_cnt = (cur[2] + 1) * k_tile_tot // nsplit - kb0
                tAgA_slice = tAgA[None, mma_tile_coord_mnl[0], None, 0]
                tBgB_slice = tBgB[None, mma_tile_coord_mnl[1], None, 0]
                ab_producer.reset()
                kst = Int32(0)
                if const_expr(self.pdl and self.wpre):
                    kst = npre * first
                first = Int32(0)
                peek = cutlass.Boolean(1)
                if kst < k_tile_cnt:
                    peek = ab_producer.try_acquire()
                for k_tile in cutlass.range(kst, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek)
                    kb = kb0 + k_tile
                    if const_expr(self.vsrc):
                        if kb >= kv0 and kb < kv0 + kvn:
                            rel = kb - kv0
                            cute.copy(
                                tma_atom_a2,
                                tAgA2[None, rel // 2 * mpt + mma_tile_coord_mnl[0], rel % 2, 0],
                                tAsA[None, handle.index],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[None, kb],
                                tAsA[None, handle.index],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[None, kb],
                            tAsA[None, handle.index],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                        )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[None, kb],
                        tBsB[None, handle.index],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_full_mcast_mask,
                    )
                    peek = cutlass.Boolean(1)
                    if k_tile + 1 < k_tile_cnt:
                        peek = ab_producer.try_acquire()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_producer.tail()
        if warp_idx == self.mma_warp_id:
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work_tile.is_valid_tile:
                cur = work_tile.tile_idx
                k_tile_cnt = (cur[2] + 1) * k_tile_tot // nsplit - cur[2] * k_tile_tot // nsplit
                tCtAcc = tCtAcc_base[None, None, None, acc_producer_state.index]
                ab_consumer.reset()
                peek_full = cutlass.Boolean(1)
                if is_leader_cta:
                    peek_full = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        handle = ab_consumer.wait_and_advance(peek_full)
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblk_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblk_crd = (None, None, kblk_idx, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblk_crd], tCrB[kblk_crd], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                        peek_full = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_full = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)
        sC = smem.allocate_tensor(
            element_type=self.c_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )
        if warp_idx < self.mma_warp_id:
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)
                ),
            )
            while work_tile.is_valid_tile:
                cur = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur[0] // cute.size(tiled_mma.thr_id.shape) + mt0,
                    cur[1],
                    cur[2],
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                num_tiles_executed = tile_sched.num_tiles_executed
                acc_consumer_state = utils.gemm.sm100.epilogue_tma_store(
                    self,
                    tidx,
                    warp_idx,
                    tma_atom_c,
                    tCtAcc_base,
                    sC,
                    tCgC,
                    epi_tile,
                    num_tiles_executed,
                    lambda x: x,
                    mma_tile_coord_mnl,
                    acc_consumer_state,
                    acc_pipeline,
                    c_pipeline,
                )
            c_pipeline.producer_tail()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


def _v3(t, rows, cols):
    return cute.make_tensor(
        t.iterator, cute.make_layout((rows, cols, 1), stride=(t.layout.stride[0], 1, 0))
    )


def _v3t(t, rows, cols):
    return cute.make_tensor(
        t.iterator, cute.make_layout((cols, rows, 1), stride=(1, t.layout.stride[0], 0))
    )


MID_EFF128 = 0.8
MID_TK = 0.3
MID_BW = 6500000.0
MID_TRED = 2.5
MID_PRO_BW = 6500000.0
MID_OVL = 1.3
MID_CHUNKS = (1, 2, 4)
MID_TN128_BIAS = 1.0
MID_TLAUNCH = 3.0


def _mid_gemm_t(m, n, k, tn, s, mac):
    mt = (m + 255) // 256
    kt = n // 64
    nt = (k + tn - 1) // tn
    tk = MID_TK * (tn / 256.0) / (1.0 if tn == 256 else MID_EFF128)
    waves = (mt * nt * s + mac - 1) // mac
    return waves * ((kt + s - 1) // s) * tk


def _mid_plan(m, n, k, pro_bytes=0.0):
    mac = _mac()
    kt = n // 64
    t_pro = pro_bytes / MID_PRO_BW
    best = None
    for tn in (256, 128):
        bias = 1.0 if tn == 256 else MID_TN128_BIAS
        for s in range(1, 9):
            if kt // s < 4:
                break
            t = t_pro + _mid_gemm_t(m, n, k, tn, s, mac)
            if s > 1:
                t += MID_TRED + 2.0 * s * m * k * 4 / MID_BW
            t *= bias
            if best is None or t < best[0] - 1e-09:
                best = (t, tn, s, 1)
        for nch in MID_CHUNKS[1:]:
            if m % (nch * 256) != 0:
                continue
            g = _mid_gemm_t(m // nch, n, k, tn, 1, mac) + MID_TLAUNCH
            pc = t_pro / nch
            t = (pc + (nch - 1) * max(g, MID_OVL * pc) + g) * bias
            if t < 0.97 * best[0]:
                best = (t, tn, 1, nch)
    return (best[1], best[2], best[3])


def _mac():
    return _max_clusters(2)
