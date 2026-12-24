# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import gate_up_large_m as _fused_subset
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from split_k_reduce import (  # noqa: F401
    _epi_dst,
    _flat8,
    _launch_reduce,
    _norm8,
    _reduce_kernel_flat,
    _reduce_kernel_flat_static,
    _reduce_kernel_sliced,
    _vec4,
    _wsview,
    _wview,
)

DH = 128
BM = 128
BK = 64
GEMM_THREADS = 128
PRO_THREADS = 256
CAST_THREADS = 512
RED_THREADS = 256
SMEM_BUDGET = 224 * 1024
OUT_WS = 0
OUT_F32 = 1
OUT_BF16 = 2
OUT_ODV = 3
OUT_CL = 4
USE_PDL_GEMM = False
PDL_GEMM_AFTER_PRO = True
LO_PDL_M = 2048
VSRC_MIN_M = 512


class _Gemm:
    def __init__(
        self,
        tile_n: int,
        kg: int = 1,
        out_mode: int = 0,
        bk: int = BK,
        S: int = 1,
        kind: int = 0,
        mc: int = 1,
        vsrc: bool = False,
        splitprod: bool = True,
        pdl: bool = USE_PDL_GEMM,
        early: bool = False,
    ):
        self.pdl = pdl
        self.early = early
        self.out_mode = out_mode
        self.vsrc = vsrc
        self.splitprod = splitprod
        self.mc = mc
        self.S = S
        self.kind = kind
        self.bk = bk
        self.tile_n = tile_n
        self.kg = kg
        a_bytes = BM * kg * bk * 2
        b_bytes = tile_n * bk * 2
        self.rb_bytes = BM * tile_n * 4 if out_mode == OUT_CL else 0
        self.stages = min(12, (SMEM_BUDGET - self.rb_bytes) // (a_bytes + b_bytes))
        self.tx_bytes = a_bytes + b_bytes
        self.tmem_cols = 32
        while self.tmem_cols < tile_n * kg:
            self.tmem_cols *= 2
        self.sub = 32 if tile_n % 32 == 0 else 16
        self.mma_tiler = (BM * kg, tile_n, bk)

    def launch(
        self,
        mA1,
        mA2,
        kt_split,
        mB,
        mC,
        num_kt,
        num_mt,
        nsplit,
        nblk,
        stream,
        mC2=None,
        mB2=None,
        vinfo=None,
    ):
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (BM, self.tile_n, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.MN,
            OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        a_one = cute.slice_(a_smem, (None, None, None, 0))
        b_one = cute.slice_(b_smem, (None, None, None, 0))
        cl_vmnk = cute.tiled_divide(cute.make_layout((1, self.mc, 1)), (tiled_mma.thr_id.shape,))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, self.mc), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, self.mc), tiled_mma.thr_id)
        tma_a1, tA1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA1, a_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        if mA2 is mA1:
            tma_a2, tA2 = tma_a1, tA1
        else:
            tma_a2, tA2 = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, mA2, a_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
            )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_b2, tB2 = tma_b, tB
        if const_expr(self.vsrc):
            tma_b2, tB2 = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mB2, b_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
            )
        if vinfo is None:
            vinfo = (Int32(0), Int32(0), Int32(1))
        k = self.kernel(
            tiled_mma,
            tma_a1,
            tA1,
            tma_a2,
            tA2,
            tma_b,
            tB,
            mC,
            mC if mC2 is None else mC2,
            a_smem,
            b_smem,
            kt_split,
            nblk,
            nsplit,
            cl_vmnk,
            tma_b2,
            tB2,
            vinfo[0],
            vinfo[1],
            vinfo[2],
        )
        if const_expr(self.mc > 1):
            k.launch(
                grid=[num_kt, num_mt, nsplit],
                block=[GEMM_THREADS, 1, 1],
                cluster=[1, self.mc, 1],
                stream=stream,
                use_pdl=self.pdl,
            )
        elif const_expr(self.out_mode == OUT_CL):
            k.launch(
                grid=[num_kt, num_mt, nsplit],
                block=[GEMM_THREADS, 1, 1],
                cluster=[1, 1, self.S],
                stream=stream,
                use_pdl=self.pdl,
            )
        else:
            k.launch(
                grid=[num_kt, num_mt, nsplit],
                block=[GEMM_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.pdl,
            )

    @cute.jit
    def copy_b(self, tma_b, tBgB, tma_b2, tBgB2, dst, kb, vb0, vbn, mtiles, mt, bar):
        if const_expr(self.vsrc):
            isv = Int32(0)
            if kb >= vb0:
                if kb < vb0 + vbn:
                    isv = Int32(1)
            if isv == 1:
                rel = kb - vb0
                cute.copy(
                    tma_b2,
                    tBgB2[(None, (rel // 2) * mtiles + mt, rel % 2)],
                    dst,
                    tma_bar_ptr=bar,
                )
            else:
                cute.copy(tma_b, tBgB[(None, kb)], dst, tma_bar_ptr=bar)
        else:
            cute.copy(tma_b, tBgB[(None, kb)], dst, tma_bar_ptr=bar)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mC2: cute.Tensor,
        a_smem: cute.ComposedLayout,
        b_smem: cute.ComposedLayout,
        kt_split: Int32,
        nblk: Int32,
        nsplit: Int32,
        cl_vmnk: cute.Layout,
        tma_b2: cute.CopyAtom,
        mB2: cute.Tensor,
        vb0: Int32,
        vbn: Int32,
        mtiles: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        kt, mt, s = cute.arch.block_idx()
        cl_rank = 0
        if const_expr(self.mc > 1):
            cl_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cl_coord = cl_vmnk.get_flat_coord(cl_rank)

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_b)
            if const_expr(self.vsrc):
                cpasync.prefetch_descriptor(tma_b2)

        smem = utils.SmemAllocator()
        a_bytes = cute.size_in_bytes(BFloat16, a_smem)
        b_bytes = cute.size_in_bytes(BFloat16, b_smem)
        pool = smem.allocate(a_bytes + b_bytes, byte_alignment=1024)
        sA = cute.make_tensor(cute.recast_ptr(pool, a_smem.inner, dtype=BFloat16), a_smem.outer)
        sB = cute.make_tensor(
            cute.recast_ptr(pool + a_bytes, b_smem.inner, dtype=BFloat16), b_smem.outer
        )
        if const_expr(self.out_mode == OUT_CL):
            sRB = smem.allocate_tensor(
                element_type=Float32, layout=cute.make_layout(BM * self.tile_n), byte_alignment=16
            )

        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=GEMM_THREADS)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_barrier, allocator_warp_id=1)
        tmem.allocate(self.tmem_cols)

        if const_expr(self.mc > 1):
            ab_pipe = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mc),
                tx_count=self.tx_bytes,
                cta_layout_vmnk=cl_vmnk,
            )
        else:
            ab_pipe = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                tx_count=self.tx_bytes,
            )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.ThreadBlock),
        ).make_participants()

        kt2 = cutlass.max(kt - kt_split, Int32(0))
        gA1 = cute.local_tile(mA1, self.mma_tiler, (kt, mt, None), proj=(1, None, 1))
        gA2 = cute.local_tile(mA2, self.mma_tiler, (kt2, mt, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, self.mma_tiler, (kt, mt, None), proj=(None, 1, 1))

        thr_mma = tiled_mma.get_slice(0)
        tCgA1 = thr_mma.partition_A(gA1)
        tCgA2 = thr_mma.partition_A(gA2)
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = tiled_mma.make_fragment_C(acc_shape)

        a_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, 0, None, 0)).shape)
        b_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, None, 0, 0)).shape)
        tAsA, tAgA1 = cpasync.tma_partition(
            tma_a1, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA1, 0, 3)
        )
        _, tAgA2 = cpasync.tma_partition(
            tma_a2, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA2, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b, cl_coord[1], b_cl, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tBgB2 = tBgB
        if const_expr(self.vsrc):
            gB2 = cute.local_tile(mB2, self.mma_tiler, (kt, None, None), proj=(None, 1, 1))
            _, tBgB2 = cpasync.tma_partition(
                tma_b2,
                cl_coord[1],
                b_cl,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gB2), 0, 3),
            )
        a_mask = None
        if const_expr(self.mc > 1):
            a_mask = cpasync.create_tma_multicast_mask(cl_vmnk, cl_coord, mcast_mode=2)

        blk0 = (s * nblk) // nsplit
        blk1 = ((s + 1) * nblk) // nsplit
        kcnt = blk1 - blk0
        npre = cutlass.min(Int32(self.stages), kcnt)
        if const_expr(not self.splitprod):
            if warp_idx == 0:
                stp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range(npre, unroll=1):
                    ab_pipe.producer_acquire(stp, cutlass.Boolean(True))
                    if kt < kt_split:
                        cute.copy(
                            tma_a1,
                            tAgA1[(None, blk0 + i)],
                            tAsA[(None, stp.index)],
                            tma_bar_ptr=ab_pipe.producer_get_barrier(stp),
                            mcast_mask=a_mask,
                        )
                    else:
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, blk0 + i)],
                            tAsA[(None, stp.index)],
                            tma_bar_ptr=ab_pipe.producer_get_barrier(stp),
                            mcast_mask=a_mask,
                        )
                    stp.advance()

        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc.layout)
        if const_expr(self.out_mode == OUT_CL and self.S > 1):
            cute.arch.cluster_arrive_relaxed()

        if const_expr(self.out_mode == OUT_WS or self.early):
            cute.arch.griddepcontrol_launch_dependents()
        if const_expr(self.splitprod):
            if warp_idx == 0:
                for i in cutlass.range(kcnt, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    if kt < kt_split:
                        cute.copy(
                            tma_a1,
                            tAgA1[(None, blk0 + i)],
                            tAsA[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                    else:
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, blk0 + i)],
                            tAsA[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                if const_expr(self.mc > 1):
                    ab_producer.tail()
                cute.arch.griddepcontrol_wait()
            elif warp_idx == 3:
                cute.arch.griddepcontrol_wait()
                st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range(kcnt, unroll=1):
                    ab_pipe.sync_object_empty.wait(st.index, st.phase)
                    self.copy_b(
                        tma_b,
                        tBgB,
                        tma_b2,
                        tBgB2,
                        tBsB[(None, st.index)],
                        blk0 + i,
                        vb0,
                        vbn,
                        mtiles,
                        mt,
                        ab_pipe.producer_get_barrier(st),
                    )
                    st.advance()
            else:
                cute.arch.griddepcontrol_wait()
        else:
            if warp_idx == 0:
                cute.arch.griddepcontrol_wait()
                st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range(npre, unroll=1):
                    self.copy_b(
                        tma_b,
                        tBgB,
                        tma_b2,
                        tBgB2,
                        tBsB[(None, st.index)],
                        blk0 + i,
                        vb0,
                        vbn,
                        mtiles,
                        mt,
                        ab_pipe.producer_get_barrier(st),
                    )
                    st.advance()
                    ab_producer.advance()
                for i in cutlass.range(npre, kcnt, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    if kt < kt_split:
                        cute.copy(
                            tma_a1,
                            tAgA1[(None, blk0 + i)],
                            tAsA[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                    else:
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, blk0 + i)],
                            tAsA[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                    self.copy_b(
                        tma_b,
                        tBgB,
                        tma_b2,
                        tBgB2,
                        tBsB[(None, h.index)],
                        blk0 + i,
                        vb0,
                        vbn,
                        mtiles,
                        mt,
                        h.barrier,
                    )
                if const_expr(self.mc > 1):
                    ab_producer.tail()
            else:
                cute.arch.griddepcontrol_wait()

        if warp_idx == 1:
            acc_h = acc_producer.acquire_and_advance()
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for i in cutlass.range(kcnt, unroll=1):
                h = ab_consumer.wait_and_advance()
                for kb in cutlass.range_constexpr(self.bk // 16):
                    crd = (None, None, kb, h.index)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[crd], tCrB[crd], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                h.release()
            acc_h.commit()

        tmem.relinquish_alloc_permit()
        acc_full = acc_consumer.wait_and_advance()

        epi_tiler = ((BM, self.sub),)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, epi_tiler)
        rep = tcgen05.Repetition.x32 if const_expr(self.sub == 32) else tcgen05.Repetition.x16
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(rep), Float32)
        tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tCtAcc_epi[None, 0])
        thr_copy = tmem_copy.get_slice(tidx)
        tTtC = thr_copy.partition_S(tCtAcc_epi)
        nsub = cute.size(tTtC, mode=[2])
        if const_expr(self.out_mode == OUT_WS):
            tTgC = _epi_dst(
                thr_mma, thr_copy, mC[None, None, s], self.mma_tiler, (kt, mt), epi_tiler
            )
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            for i in cutlass.range_constexpr(nsub):
                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                cute.autovec_copy(tTrC, tTgC[None, None, i])
        elif const_expr(self.out_mode == OUT_F32):
            tTgC = _epi_dst(thr_mma, thr_copy, mC, self.mma_tiler, (kt, mt), epi_tiler)
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            for i in cutlass.range_constexpr(nsub):
                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                cute.autovec_copy(tTrC, tTgC[None, None, i])
        elif const_expr(self.out_mode == OUT_BF16):
            tTgC = _epi_dst(thr_mma, thr_copy, mC, self.mma_tiler, (kt, mt), epi_tiler)
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            tTrH = cute.make_rmem_tensor(tTgC[None, None, 0].shape, BFloat16)
            for i in cutlass.range_constexpr(nsub):
                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                tTrH.store(tTrC.load().to(BFloat16))
                cute.autovec_copy(tTrH, tTgC[None, None, i])
        elif const_expr(self.out_mode == OUT_CL):
            S = self.S
            shard = self.tile_n // S
            rbc = cute.zipped_divide(sRB, (shard,))
            tTgC = _epi_dst(thr_mma, thr_copy, mC, self.mma_tiler, (kt, mt), epi_tiler)
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            vals = cute.make_rmem_tensor((self.tile_n,), Float32)
            for i in cutlass.range_constexpr(nsub):
                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                for e in cutlass.range_constexpr(self.sub):
                    vals[i * self.sub + e] = tTrC[e]
            if const_expr(S > 1):
                cute.arch.cluster_wait()
            for q in cutlass.range_constexpr(S):
                pv = cute.make_fragment_like(rbc[(None, 0)], Float32)
                for j in cutlass.range_constexpr(shard):
                    pv[j] = vals[q * shard + j]
                if const_expr(S > 1):
                    dst = cute.make_tensor(
                        cute.arch.map_dsmem_ptr(rbc[(None, s * BM + tidx)].iterator, q),
                        cute.make_layout(shard),
                    )
                    cute.autovec_copy(pv, dst)
                else:
                    cute.autovec_copy(pv, rbc[(None, tidx)])
            if const_expr(S > 1):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            acc = cute.make_fragment_like(rbc[(None, 0)], Float32)
            acc.store(rbc[(None, tidx)].load())
            for r in cutlass.range_constexpr(1, S):
                acc.store(acc.load() + rbc[(None, r * BM + tidx)].load())
            m0 = mt * self.tile_n + s * shard
            if const_expr(self.kind == 0):
                col = kt * BM + tidx
                for j in cutlass.range_constexpr(shard):
                    mC[col, m0 + j] = acc[j]
            elif const_expr(self.kind == 1):
                col = kt * BM + tidx
                for j in cutlass.range_constexpr(shard):
                    mC[col, m0 + j] = acc[j].to(BFloat16)
            else:
                if kt < kt_split:
                    col = kt * BM + tidx
                    for j in cutlass.range_constexpr(shard):
                        mC[col, m0 + j] = acc[j].to(BFloat16)
                else:
                    col = (kt - kt_split) * BM + tidx
                    if col < mC2.shape[0]:
                        for j in cutlass.range_constexpr(shard):
                            mC2[col, m0 + j] = acc[j]
        else:
            if kt < kt_split:
                tTgC = _epi_dst(thr_mma, thr_copy, mC, self.mma_tiler, (kt, mt), epi_tiler)
                tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
                tTrH = cute.make_rmem_tensor(tTgC[None, None, 0].shape, BFloat16)
                for i in cutlass.range_constexpr(nsub):
                    cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                    tTrH.store(tTrC.load().to(BFloat16))
                    cute.autovec_copy(tTrH, tTgC[None, None, i])
            else:
                kd = kt - kt_split
                tTgD = _epi_dst(thr_mma, thr_copy, mC2, self.mma_tiler, (kd, mt), epi_tiler)
                tTrD = cute.make_rmem_tensor(tTgD[None, None, 0].shape, Float32)
                row_ok = kd * BM + tidx < mC2.shape[0]
                for i in cutlass.range_constexpr(nsub):
                    cute.copy(tmem_copy, tTtC[None, None, i], tTrD)
                    if row_ok:
                        cute.autovec_copy(tTrD, tTgD[None, None, i])

        acc_full.release()
        pipeline.sync(barrier_id=1)
        tmem.free(tmem_ptr)


class _Gemm2:
    def __init__(
        self,
        tile_n: int,
        out_mode: int = OUT_WS,
        mc: int = 1,
        vsrc: bool = False,
        pdl: bool = USE_PDL_GEMM,
    ):
        self.pdl = pdl
        self.out_mode = out_mode
        self.mc = mc
        self.vsrc = vsrc
        self.tile_n = tile_n
        self.bk = BK
        a_bytes = BM * BK * 2
        b_bytes = (tile_n // 2) * BK * 2
        self.stages = min(12, SMEM_BUDGET // (a_bytes + b_bytes))
        self.tx_bytes = 2 * (a_bytes + b_bytes)
        self.tmem_cols = 32
        while self.tmem_cols < tile_n:
            self.tmem_cols *= 2
        self.sub = 32 if tile_n % 32 == 0 else 16
        self.fill = tile_n not in (64, 128, 256)
        self.mma_tiler = (2 * BM, tile_n, BK)

    def launch(
        self,
        mA1,
        mA2,
        kt_split,
        mB,
        mC,
        num_kt,
        num_mt,
        nsplit,
        nblk,
        stream,
        mC2=None,
        mB2=None,
        vinfo=None,
    ):
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (2 * BM, self.tile_n, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.MN,
            OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        a_one = cute.slice_(a_smem, (None, None, None, 0))
        b_one = cute.slice_(b_smem, (None, None, None, 0))
        cl_vmnk = cute.tiled_divide(cute.make_layout((2, self.mc, 1)), (tiled_mma.thr_id.shape,))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, self.mc), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, self.mc), tiled_mma.thr_id)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA1, a_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_b, tB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB, b_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_b2, tB2 = tma_b, tB
        if const_expr(self.vsrc):
            tma_b2, tB2 = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mB2, b_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
            )
        if vinfo is None:
            vinfo = (Int32(0), Int32(0), Int32(1))
        self.kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b,
            tB,
            mC,
            a_smem,
            b_smem,
            nblk,
            nsplit,
            cl_vmnk,
            tma_b2,
            tB2,
            vinfo[0],
            vinfo[1],
            vinfo[2],
        ).launch(
            grid=[num_kt, num_mt, nsplit],
            block=[GEMM_THREADS, 1, 1],
            cluster=[2, self.mc, 1],
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def copy_b(self, tma_b, tBgB, tma_b2, tBgB2, dst, kb, vb0, vbn, mtiles, mt, bar, mask):
        if const_expr(self.vsrc):
            isv = Int32(0)
            if kb >= vb0:
                if kb < vb0 + vbn:
                    isv = Int32(1)
            if isv == 1:
                rel = kb - vb0
                cute.copy(
                    tma_b2,
                    tBgB2[(None, (rel // 2) * mtiles + mt, rel % 2)],
                    dst,
                    tma_bar_ptr=bar,
                    mcast_mask=mask,
                )
            else:
                cute.copy(tma_b, tBgB[(None, kb)], dst, tma_bar_ptr=bar, mcast_mask=mask)
        else:
            cute.copy(tma_b, tBgB[(None, kb)], dst, tma_bar_ptr=bar, mcast_mask=mask)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        mC: cute.Tensor,
        a_smem: cute.ComposedLayout,
        b_smem: cute.ComposedLayout,
        nblk: Int32,
        nsplit: Int32,
        cl_vmnk: cute.Layout,
        tma_b2: cute.CopyAtom,
        mB2: cute.Tensor,
        vb0: Int32,
        vbn: Int32,
        mtiles: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, mt, s = cute.arch.block_idx()
        v = bx % 2
        kp = bx // 2
        is_leader = v == 0
        cl_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cl_coord = cl_vmnk.get_flat_coord(cl_rank)

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            if const_expr(self.vsrc):
                cpasync.prefetch_descriptor(tma_b2)

        smem = utils.SmemAllocator()
        a_bytes = cute.size_in_bytes(BFloat16, a_smem)
        b_bytes = cute.size_in_bytes(BFloat16, b_smem)
        pool = smem.allocate(a_bytes + b_bytes, byte_alignment=1024)
        sA = cute.make_tensor(cute.recast_ptr(pool, a_smem.inner, dtype=BFloat16), a_smem.outer)
        sB = cute.make_tensor(
            cute.recast_ptr(pool + a_bytes, b_smem.inner, dtype=BFloat16), b_smem.outer
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=GEMM_THREADS)
        tmem = utils.TmemAllocator(barrier_for_retrieve=tmem_alloc_barrier, is_two_cta=True)

        ab_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mc),
            tx_count=self.tx_bytes,
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 2 * (GEMM_THREADS // 32)
            ),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        ).make_participants()
        pipeline.pipeline_init_arrive(cluster_shape_mn=cl_vmnk, is_relaxed=True)

        gA = cute.local_tile(mA, self.mma_tiler, (kp, mt, None), proj=(1, None, 1))
        gB = cute.local_tile(mB, self.mma_tiler, (kp, mt, None), proj=(None, 1, 1))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = tiled_mma.make_fragment_C(acc_shape)

        a_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, 0, None, 0)).shape)
        b_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, None, 0, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b, cl_coord[1], b_cl, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        tBgB2 = tBgB
        if const_expr(self.vsrc):
            gB2 = cute.local_tile(mB2, self.mma_tiler, (kp, None, None), proj=(None, 1, 1))
            _, tBgB2 = cpasync.tma_partition(
                tma_b2,
                cl_coord[1],
                b_cl,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gB2), 0, 3),
            )
        a_mask = cpasync.create_tma_multicast_mask(cl_vmnk, cl_coord, mcast_mode=2)
        b_mask = cpasync.create_tma_multicast_mask(cl_vmnk, cl_coord, mcast_mode=1)

        pipeline.pipeline_init_wait(cluster_shape_mn=cl_vmnk)
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc.layout)

        blk0 = (s * nblk) // nsplit
        blk1 = ((s + 1) * nblk) // nsplit
        kcnt = blk1 - blk0

        if const_expr(self.out_mode == OUT_WS):
            cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == 0:
            for i in cutlass.range(kcnt, unroll=1):
                h = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_a,
                    tAgA[(None, blk0 + i)],
                    tAsA[(None, h.index)],
                    tma_bar_ptr=h.barrier,
                    mcast_mask=a_mask,
                )
            ab_producer.tail()
            cute.arch.griddepcontrol_wait()
        elif warp_idx == 3:
            cute.arch.griddepcontrol_wait()
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for i in cutlass.range(kcnt, unroll=1):
                ab_pipe.sync_object_empty.wait(st.index, st.phase)
                self.copy_b(
                    tma_b,
                    tBgB,
                    tma_b2,
                    tBgB2,
                    tBsB[(None, st.index)],
                    blk0 + i,
                    vb0,
                    vbn,
                    mtiles,
                    mt,
                    ab_pipe.producer_get_barrier(st),
                    b_mask,
                )
                st.advance()
        else:
            cute.arch.griddepcontrol_wait()

        if warp_idx == 1:
            if is_leader:
                acc_h = acc_producer.acquire_and_advance()
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for i in cutlass.range(kcnt, unroll=1):
                    h = ab_consumer.wait_and_advance()
                    for kb in cutlass.range_constexpr(BK // 16):
                        crd = (None, None, kb, h.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[crd], tCrB[crd], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    h.release()
                acc_h.commit()

        tmem.relinquish_alloc_permit()
        acc_full = acc_consumer.wait_and_advance()

        epi_tiler = ((BM, self.sub),)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, epi_tiler)
        rep = tcgen05.Repetition.x32 if const_expr(self.sub == 32) else tcgen05.Repetition.x16
        tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(rep), Float32)
        tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tCtAcc_epi[None, 0])
        thr_copy = tmem_copy.get_slice(tidx)
        tTtC = thr_copy.partition_S(tCtAcc_epi)
        nsub = cute.size(tTtC, mode=[2])
        if const_expr(self.out_mode == OUT_WS):
            tTgC = _epi_dst(
                thr_mma, thr_copy, mC[None, None, s], self.mma_tiler, (kp, mt), epi_tiler
            )
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            for i in cutlass.range_constexpr(nsub):
                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                cute.autovec_copy(tTrC, tTgC[None, None, i])
        elif const_expr(self.out_mode == OUT_F32):
            tTgC = _epi_dst(thr_mma, thr_copy, mC, self.mma_tiler, (kp, mt), epi_tiler)
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            for i in cutlass.range_constexpr(nsub):
                if const_expr(self.fill):
                    if mt * self.tile_n + i * self.sub < cute.size(mC, mode=[1]):
                        cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                        cute.autovec_copy(tTrC, tTgC[None, None, i])
                else:
                    cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                    cute.autovec_copy(tTrC, tTgC[None, None, i])
        else:
            tTgC = _epi_dst(thr_mma, thr_copy, mC, self.mma_tiler, (kp, mt), epi_tiler)
            tTrC = cute.make_rmem_tensor(tTgC[None, None, 0].shape, Float32)
            tTrH = cute.make_rmem_tensor(tTgC[None, None, 0].shape, BFloat16)
            for i in cutlass.range_constexpr(nsub):
                cute.copy(tmem_copy, tTtC[None, None, i], tTrC)
                tTrH.store(tTrC.load().to(BFloat16))
                cute.autovec_copy(tTrH, tTgC[None, None, i])

        with cute.arch.elect_one():
            acc_full.release()
        pipeline.sync(barrier_id=1)
        tmem.free(tmem_ptr)


PRO_WARPS = PRO_THREADS // 32
PRO_CTAS_PER_SM = 3
PRO_CARVEOUT = 100


@cute.kernel
def _pro_cast_kernel(
    src: cute.Tensor, dst: cute.Tensor, ntiles: Int32, v8: cutlass.Constexpr = False
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    i = bidx * CAST_THREADS + tidx
    if i < ntiles:
        if const_expr(v8):
            x = cute.make_rmem_tensor((8,), Float32)
            cute.copy(
                cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=256),
                src[(None, i)],
                x,
            )
            dst[(None, i)].store(x.load().to(BFloat16))
        else:
            dst[(None, i)].store(src[(None, i)].load().to(BFloat16))


@cute.jit
def _norm8_sh5(x, t, g, eps):
    wg = t * g
    sa = (x * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    sb = (wg * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    hi = (cute.arch.lane_idx() & 8) != 0
    z = Float32(cutlass.select_(hi, sb, sa)) + cute.arch.shuffle_sync_bfly(
        Float32(cutlass.select_(hi, sa, sb)), offset=8
    )
    z = z + cute.arch.shuffle_sync_bfly(z, offset=4)
    z = z + cute.arch.shuffle_sync_bfly(z, offset=2)
    z = z + cute.arch.shuffle_sync_bfly(z, offset=1)
    other = cute.arch.shuffle_sync_bfly(z, offset=8)
    ss = Float32(cutlass.select_(hi, other, z))
    sd = Float32(cutlass.select_(hi, z, other))
    inv = cute.math.rsqrt(ss * Float32(1.0 / DH) + eps, fastmath=True)
    c = inv * inv * (sd * Float32(1.0 / DH))
    return inv * (wg - x * c)


@cute.kernel
def _pro_qkv_kernel(
    dq8: cute.Tensor,
    dk8: cute.Tensor,
    dv8: cute.Tensor,
    dgq8: cute.Tensor,
    dgk8: cute.Tensor,
    qk8: cute.Tensor,
    gq8: cute.Tensor,
    gk8: cute.Tensor,
    p8: cute.Tensor,
    hq: Int32,
    eps: Float32,
    M: Int32,
    pairs: Int32,
    nb: Int32,
    nq: cutlass.Constexpr,
    vsrc: cutlass.Constexpr,
    sh5: cutlass.Constexpr = False,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    lane = tidx % 32
    half = lane // 16
    l16 = lane % 16
    w = bidx * PRO_WARPS + tidx // 32
    if w < pairs:
        hpairs = nb // 2
        if const_expr(vsrc):
            hpairs = (nb - hq) // 2
        m = w // hpairs
        pp = w - m * hpairs
        if const_expr(vsrc):
            if 2 * pp >= 2 * hq + nq:
                pp = pp + hq // 2
        u = pp * 2 + half
        pidx = (m * nb + u) * 16 + l16
        qk_row = m * (hq * 32)
        gw8 = nq * 16
        pair0 = u - half
        if pair0 < hq:
            x = qk8[(None, qk_row + u * 16 + l16)].load()
            t = dq8[(None, (u * M + m) * 16 + l16)].load().to(Float32)
            g = gq8[(None, l16)].load()
            p8[(None, pidx)].store(
                (_norm8_sh5(x, t, g, eps) if const_expr(sh5) else _norm8(x, t, g, eps)).to(BFloat16)
            )
        elif pair0 < hq + nq:
            p8[(None, pidx)].store(dgq8[(None, m * gw8 + (u - hq) * 16 + l16)].load().to(BFloat16))
        elif pair0 < 2 * hq + nq:
            h = u - hq - nq
            x = qk8[(None, qk_row + (hq + h) * 16 + l16)].load()
            t = dk8[(None, (h * M + m) * 16 + l16)].load().to(Float32)
            g = gk8[(None, l16)].load()
            p8[(None, pidx)].store(
                (_norm8_sh5(x, t, g, eps) if const_expr(sh5) else _norm8(x, t, g, eps)).to(BFloat16)
            )
        elif pair0 < 3 * hq + nq:
            if const_expr(not vsrc):
                p8[(None, pidx)].store(dv8[(None, ((u - 2 * hq - nq) * M + m) * 16 + l16)].load())
        else:
            p8[(None, pidx)].store(
                dgk8[(None, m * gw8 + (u - 3 * hq - nq) * 16 + l16)].load().to(BFloat16)
            )


@cute.kernel
def _pro_gate_up_kernel(
    dh8: cute.Tensor,
    gu8: cute.Tensor,
    p8: cute.Tensor,
    items: Int32,
    pro_threads: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    l16 = tidx % 16
    q = bidx * (pro_threads // 16) + tidx // 16
    if q < items:
        g = gu8[(None, q * 32 + l16)].load().to(Float32)
        u = gu8[(None, q * 32 + 16 + l16)].load().to(Float32)
        t = dh8[(None, q * 16 + l16)].load().to(Float32)
        sf = cute.make_fragment_like(gu8[(None, q * 32 + l16)], Float32)
        sf.store(1.0 + cute.math.exp(-g, fastmath=True))
        for i in cutlass.range_constexpr(8):
            sf[i] = cute.arch.rcp_approx(sf[i])
        sg = sf.load()
        p8[(None, q * 32 + l16)].store(((t * u) * (sg * (1.0 + g * (1.0 - sg)))).to(BFloat16))
        p8[(None, q * 32 + 16 + l16)].store((t * (g * sg)).to(BFloat16))


class _Phase:
    def __init__(
        self,
        tile_n,
        kg,
        mode,
        S,
        kind,
        bk=BK,
        sliced=False,
        mc=1,
        two=False,
        vsrc=False,
        splitprod=True,
    ):
        self.sliced = sliced
        self.tile_n = tile_n
        self.kg = kg
        self.bk = bk
        self.mode = mode
        self.S = S
        direct_mode = (OUT_F32, OUT_BF16, OUT_ODV)[kind]
        out_mode = OUT_CL if mode == "cl" else (direct_mode if mode == "direct" else OUT_WS)
        if two:
            self.gemm = _Gemm2(tile_n, out_mode, mc, vsrc, PDL_GEMM_AFTER_PRO)
        else:
            self.gemm = _Gemm(
                tile_n, kg, out_mode, bk, S, kind, mc, vsrc, splitprod, PDL_GEMM_AFTER_PRO
            )


class _QkvNormBwd(_Phase):
    def __init__(
        self,
        tile_n,
        kg,
        mode,
        S,
        bk=BK,
        sliced=False,
        mc=1,
        two=False,
        vsrc=False,
        gw=0,
        defer=False,
    ):
        super().__init__(tile_n, kg, mode, S, 0, bk, sliced, mc, two, vsrc and kg == 1)
        self.nq = gw // DH
        self.defer = defer

    @cute.jit
    def __call__(
        self,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        qk,
        g_q,
        g_k,
        w,
        P,
        ws,
        y32,
        hq: Int32,
        eps: Float32,
        cap: Int32,
        stream,
    ):
        M = qk.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        nb = N // DH
        pairs = M * (nb // 2)
        if const_expr(self.gemm.vsrc):
            pairs = M * ((nb - hq) // 2)
        vinfo = ((2 * hq + self.nq) * (DH // self.bk), hq * (DH // self.bk), M // self.tile_n)
        _pro_qkv_kernel(
            _flat8(dq),
            _flat8(dk),
            _flat8(dv),
            _flat8(dgq),
            _flat8(dgk),
            _flat8(qk),
            _flat8(g_q),
            _flat8(g_k),
            _flat8(P),
            hq,
            eps,
            M,
            pairs,
            nb,
            self.nq,
            self.gemm.vsrc,
        ).launch(
            grid=[(pairs + PRO_WARPS - 1) // PRO_WARPS, 1, 1],
            block=[PRO_THREADS, 1, 1],
            stream=stream,
            preferred_smem_carveout=PRO_CARVEOUT,
        )
        mA = _wview(w)
        num_g = (K + BM * self.kg - 1) // (BM * self.kg)
        if const_expr(self.mode != "ws"):
            self.gemm.launch(
                mA,
                mA,
                num_g,
                P,
                _wview(y32),
                num_g,
                M // self.tile_n,
                self.S,
                N // self.bk,
                stream,
                mB2=dv,
                vinfo=vinfo,
            )
        else:
            self.gemm.launch(
                mA,
                mA,
                num_g,
                P,
                _wsview(ws),
                num_g,
                M // self.tile_n,
                ws.shape[0],
                N // self.bk,
                stream,
                mB2=dv,
                vinfo=vinfo,
            )
            if const_expr(not self.defer):
                _launch_reduce(ws, y32, y32, M, K // 4, Int32(0), 0, stream, self.sliced, self.S)


class _ODvBwd(_Phase):
    def __init__(self, tile_n, kg, mode, S, bk=BK, sliced=False, mc=1, splitprod=True):
        super().__init__(tile_n, kg, mode, S, 2, bk, sliced, mc, splitprod=splitprod)

    @cute.jit
    def __call__(self, dy, w, w2, P, ws, y16, y32, cap: Int32, stream):
        M = dy.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        ntiles = (M * N) // 8
        _pro_cast_kernel(_flat8(dy), _flat8(P), ntiles).launch(
            grid=[(ntiles + CAST_THREADS - 1) // CAST_THREADS, 1, 1],
            block=[CAST_THREADS, 1, 1],
            stream=stream,
            preferred_smem_carveout=PRO_CARVEOUT,
        )
        g1 = (K + BM - 1) // BM
        num_g = g1 + (w2.shape[1] + BM - 1) // BM
        if const_expr(self.mode != "ws"):
            self.gemm.launch(
                _wview(w),
                _wview(w2),
                g1,
                P,
                _wview(y16),
                num_g,
                M // self.tile_n,
                self.S,
                N // self.bk,
                stream,
                _wview(y32),
            )
        else:
            self.gemm.launch(
                _wview(w),
                _wview(w2),
                g1,
                P,
                _wsview(ws),
                num_g,
                M // self.tile_n,
                ws.shape[0],
                N // self.bk,
                stream,
            )
            _launch_reduce(
                ws,
                y16,
                y32,
                M,
                (g1 * BM + w2.shape[1]) // 4,
                K // 4,
                2,
                stream,
                self.sliced,
                self.S,
            )


class _GateUpBwd(_Phase):
    def __init__(
        self,
        tile_n,
        kg,
        mode,
        S,
        bk=BK,
        sliced=False,
        mc=1,
        two=False,
        flat_threads=RED_THREADS,
        pro_threads=PRO_THREADS,
        defer=False,
    ):
        super().__init__(tile_n, kg, mode, S, 0, bk, sliced, mc, two)
        self.flat_threads = flat_threads
        self.pro_threads = pro_threads
        self.defer = defer

    @cute.jit
    def __call__(self, dh, gu, w, P, ws, y32, cap: Int32, stream):
        M = gu.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        items = M * (N // 256)
        _pro_gate_up_kernel(_flat8(dh), _flat8(gu), _flat8(P), items, self.pro_threads).launch(
            grid=[(items + self.pro_threads // 16 - 1) // (self.pro_threads // 16), 1, 1],
            block=[self.pro_threads, 1, 1],
            stream=stream,
            preferred_smem_carveout=PRO_CARVEOUT,
        )
        mA = _wview(w)
        num_g = (K + BM * self.kg - 1) // (BM * self.kg)
        mtn = (M + self.tile_n - 1) // self.tile_n
        if const_expr(self.mode != "ws"):
            self.gemm.launch(
                mA, mA, num_g, P, _wview(y32), num_g, mtn, self.S, N // self.bk, stream
            )
        else:
            self.gemm.launch(
                mA, mA, num_g, P, _wsview(ws), num_g, mtn, ws.shape[0], N // self.bk, stream
            )
            if const_expr(not self.defer):
                _launch_reduce(
                    ws,
                    y32,
                    y32,
                    M,
                    K // 4,
                    Int32(0),
                    0,
                    stream,
                    self.sliced,
                    self.S,
                    self.flat_threads,
                )


class _DownBwd(_Phase):
    def __init__(self, tile_n, kg, mode, S, bk=BK, sliced=False, mc=1, two=False):
        super().__init__(tile_n, kg, mode, S, 1, bk, sliced, mc, two)

    @cute.jit
    def __call__(self, dy, w, P, ws, y16, cap: Int32, stream):
        M = dy.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        ntiles = (M * N) // 8
        _pro_cast_kernel(_flat8(dy), _flat8(P), ntiles).launch(
            grid=[(ntiles + CAST_THREADS - 1) // CAST_THREADS, 1, 1],
            block=[CAST_THREADS, 1, 1],
            stream=stream,
            preferred_smem_carveout=PRO_CARVEOUT,
        )
        mA = _wview(w)
        num_g = (K + BM * self.kg - 1) // (BM * self.kg)
        if const_expr(self.mode != "ws"):
            self.gemm.launch(
                mA, mA, num_g, P, _wview(y16), num_g, M // self.tile_n, self.S, N // self.bk, stream
            )
        else:
            self.gemm.launch(
                mA,
                mA,
                num_g,
                P,
                _wsview(ws),
                num_g,
                M // self.tile_n,
                ws.shape[0],
                N // self.bk,
                stream,
            )
            _launch_reduce(ws, y16, y16, M, K // 4, Int32(0), 1, stream, self.sliced, self.S)


MID_NM = {(1280, 2560): 192, (8192, 2560): 192}
MID_MIN_M_DOWN = 1024
MID_THREADS = 192
MID_SMEM = 224 * 1024


class _EpiCfg:
    def __init__(self, c_dtype, n_mma):
        self.c_dtype = c_dtype
        self.acc_dtype = Float32
        self.use_2cta_instrs = True
        self.cta_tile_shape_mnk = (128, n_mma, BK)
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.epilog_sync_bar_id = 1
        self.num_c_stage = 2
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self.epi_tile = None


class _MidGemm:
    def __init__(
        self, n_mma: int, out_kind: int, pdl: bool = True, split: bool = False, wpre: bool = False
    ):
        self.n_mma = n_mma
        self.out_kind = out_kind
        self.pdl = pdl
        self.wpre = wpre
        self.split = split
        self.mma_tiler = (256, n_mma, BK)
        self.acc_stages = 2
        a_bytes = 128 * BK * 2
        b_bytes = (n_mma // 2) * BK * 2
        self.tma_store = True
        self.dual = out_kind == 2 and not split
        self.c_dtype = BFloat16 if (out_kind in (1, 2) and not split) else Float32
        self.gd = _EpiCfg(Float32, n_mma) if self.dual else None
        self.tail = split and out_kind == 0
        self.yd = _EpiCfg(Float32, n_mma) if self.tail else None
        self.acc_dtype = Float32
        self.use_2cta_instrs = True
        self.cta_tile_shape_mnk = (128, n_mma, BK)
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.epilog_sync_bar_id = 1
        self.num_c_stage = 2
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        self.ab_bytes = a_bytes + b_bytes
        self.stages = min(10, (MID_SMEM - 2048) // (a_bytes + b_bytes))
        self.tx_bytes = 2 * (a_bytes + b_bytes)
        self.tmem_cols = 32
        while self.tmem_cols < n_mma * self.acc_stages:
            self.tmem_cols *= 2

    def launch(
        self, mP, mW1, mW2, mY1, mY2, n_cl, stream, S=None, mV=None, vinfo=None, mYd=None, trig=None
    ):
        M = mP.shape[0]
        if trig is None:
            trig = Int32(1)
        mB1 = _wview(mW1)
        mB2 = _wview(mW2)
        if const_expr(self.tma_store):
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk, True, self.c_layout, self.c_dtype
            )
            c_bytes = cute.size_in_bytes(
                self.c_dtype,
                sm100_utils.make_smem_layout_epi(
                    self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
                ),
            )
            if const_expr(self.dual):
                self.gd.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                    self.cta_tile_shape_mnk, True, self.c_layout, Float32
                )
                c_bytes += cute.size_in_bytes(
                    Float32,
                    sm100_utils.make_smem_layout_epi(
                        Float32, self.c_layout, self.gd.epi_tile, self.num_c_stage
                    ),
                )
            self.stages = min(10, (MID_SMEM - 2048 - c_bytes) // self.ab_bytes)
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.n_mma, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        b_smem = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        a_one = cute.slice_(a_smem, (None, None, None, 0))
        b_one = cute.slice_(b_smem, (None, None, None, 0))
        cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mP, a_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_v, tV = tma_a, tA
        if vinfo is None:
            vinfo = (Int32(0), Int32(0), Int32(1), Int32(0))
        else:
            tma_v, tV = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, mV, a_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
            )
        tma_b1, tB1 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB1, b_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        if mB2 is mB1:
            tma_b2, tB2 = tma_b1, tB1
        else:
            tma_b2, tB2 = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mB2, b_one, self.mma_tiler, tiled_mma, cl_vmnk.shape
            )
        nt1 = (mW1.shape[1] + self.n_mma - 1) // self.n_mma
        nt = nt1
        K2 = mW2.shape[1]
        if const_expr(self.out_kind == 2):
            nt = nt1 + (K2 + self.n_mma - 1) // self.n_mma
        if S is None:
            S = Int32(1)
        tma_c = None
        tC = mY1
        c_smem = None
        epi_tile = None
        if const_expr(self.tma_store):
            epi_tile = self.epi_tile
            if const_expr(self.split):
                mC = cute.make_tensor(
                    mY2.iterator,
                    cute.make_layout(
                        (mY2.shape[1], mY2.shape[2], mY2.shape[0]),
                        stride=(mY2.stride[1], 1, mY2.stride[0]),
                    ),
                )
            elif const_expr(self.out_kind in (1, 2)):
                mC = cute.make_tensor(
                    mY1.iterator,
                    cute.make_layout(
                        (M, mY1.shape[1], 1), stride=(mY1.stride[0], 1, M * mY1.stride[0])
                    ),
                )
            else:
                mC = cute.make_tensor(
                    mY2.iterator,
                    cute.make_layout(
                        (M, mY2.shape[1], 1), stride=(mY2.stride[0], 1, M * mY2.stride[0])
                    ),
                )
            c_smem = sm100_utils.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )
            tma_c, tC = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mC,
                cute.select(c_smem, mode=[0, 1]),
                self.epi_tile,
            )
        tma_c2, tC2, c_smem2, epi_tile2 = tma_c, tC, c_smem, epi_tile
        F = M // 256
        if const_expr(self.split):
            F = (M - mY2.shape[1]) // 256
        if const_expr(self.tail):
            self.yd.epi_tile = self.epi_tile
            mC2 = cute.make_tensor(
                mYd.iterator,
                cute.make_layout(
                    (M, mYd.shape[1], 1), stride=(mYd.stride[0], 1, M * mYd.stride[0])
                ),
            )
            tma_c2, tC2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mC2,
                cute.select(c_smem, mode=[0, 1]),
                self.epi_tile,
            )
        if const_expr(self.dual):
            epi_tile2 = self.gd.epi_tile
            mC2 = cute.make_tensor(
                mY2.iterator,
                cute.make_layout(
                    (M, mY2.shape[1], 1), stride=(mY2.stride[0], 1, M * mY2.stride[0])
                ),
            )
            c_smem2 = sm100_utils.make_smem_layout_epi(
                Float32, self.c_layout, epi_tile2, self.num_c_stage
            )
            tma_c2, tC2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mC2, cute.select(c_smem2, mode=[0, 1]), epi_tile2
            )
        self.kernel(
            tiled_mma,
            tma_a,
            tA,
            tma_b1,
            tB1,
            tma_b2,
            tB2,
            mY1,
            mY2,
            a_smem,
            b_smem,
            cl_vmnk,
            M // 256,
            nt1,
            nt,
            K2,
            S,
            tma_c,
            tC,
            c_smem,
            epi_tile,
            tma_c2,
            tC2,
            c_smem2,
            epi_tile2,
            tma_v,
            tV,
            vinfo[0],
            vinfo[1],
            vinfo[2],
            vinfo[3],
            F,
            trig,
        ).launch(
            grid=[2 * n_cl, 1, 1],
            block=[MID_THREADS, 1, 1],
            cluster=[2, 1, 1],
            stream=stream,
            use_pdl=self.pdl,
        )

    def _alloc_c(self, smem, c_smem, dtype=None, need=True):
        if not need:
            return None
        return smem.allocate_tensor(
            element_type=dtype or self.c_dtype,
            layout=c_smem.outer,
            byte_alignment=1024,
            swizzle=c_smem.inner,
        )

    def _part_c(self, mC, thr_mma, need=True):
        if not need:
            return None
        gC = cute.local_tile(mC, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        return thr_mma.partition_C(gC)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b1: cute.CopyAtom,
        mB1: cute.Tensor,
        tma_b2: cute.CopyAtom,
        mB2: cute.Tensor,
        mY1: cute.Tensor,
        mY2: cute.Tensor,
        a_smem: cute.ComposedLayout,
        b_smem: cute.ComposedLayout,
        cl_vmnk: cute.Layout,
        m_tiles: Int32,
        nt1: Int32,
        nt: Int32,
        K2: Int32,
        S: Int32,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        c_smem: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tma_c2: cute.CopyAtom,
        mC2: cute.Tensor,
        c_smem2: cute.ComposedLayout,
        epi_tile2: cute.Tile,
        tma_v: cute.CopyAtom,
        mV: cute.Tensor,
        vb0: Int32,
        vbn: Int32,
        mt_all: Int32,
        mrow0: Int32,
        F: Int32,
        trig: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        v = bidx % 2
        is_leader = v == 0
        cl_id = bidx // 2
        n_cl = gdx // 2
        cl_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cl_coord = cl_vmnk.get_flat_coord(cl_rank)
        total = F * nt + (m_tiles - F) * nt * S
        k_all = mA.shape[1] // BK

        if warp_idx == 5:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b1)
            if const_expr(self.out_kind == 2):
                cpasync.prefetch_descriptor(tma_b2)
            if const_expr(self.tma_store):
                cpasync.prefetch_descriptor(tma_c)
            if const_expr(self.dual):
                cpasync.prefetch_descriptor(tma_c2)
            if vbn > 0:
                cpasync.prefetch_descriptor(tma_v)

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.tx_bytes,
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipe.make_participants()
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * 2),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=MID_THREADS)
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cl_vmnk, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=BFloat16, layout=a_smem.outer, byte_alignment=1024, swizzle=a_smem.inner
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16, layout=b_smem.outer, byte_alignment=1024, swizzle=b_smem.inner
        )
        sC = self._alloc_c(smem, c_smem)
        sC2 = self._alloc_c(smem, c_smem2, Float32, self.dual)
        a_mask = cpasync.create_tma_multicast_mask(cl_vmnk, cl_coord, mcast_mode=2)
        b_mask = cpasync.create_tma_multicast_mask(cl_vmnk, cl_coord, mcast_mode=1)

        gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
        gB1 = cute.local_tile(mB1, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
        gB2 = cute.local_tile(mB2, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA)
        tCgB1 = thr_mma.partition_B(gB1)
        gV = cute.local_tile(mV, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
        tCgV = thr_mma.partition_A(gV)
        tCgB2 = thr_mma.partition_B(gB2)
        tCgC = self._part_c(mC, thr_mma)
        tCgC2 = self._part_c(mC2, thr_mma, self.dual or self.tail)
        a_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, 0, None, 0)).shape)
        b_cl = cute.make_layout(cute.slice_(cl_vmnk, (0, None, 0, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB1 = cpasync.tma_partition(
            tma_b1, cl_coord[1], b_cl, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB1, 0, 3)
        )
        _, tBgB2 = cpasync.tma_partition(
            tma_b2, cl_coord[1], b_cl, cute.group_modes(sB, 0, 3), cute.group_modes(tCgB2, 0, 3)
        )
        _, tAgV = cpasync.tma_partition(
            tma_v, cl_coord[2], a_cl, cute.group_modes(sA, 0, 3), cute.group_modes(tCgV, 0, 3)
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

        pipeline.pipeline_init_wait(cluster_shape_mn=cl_vmnk)
        if trig != 0:
            cute.arch.griddepcontrol_launch_dependents()
        npre = Int32(0)
        if const_expr(self.wpre):
            mb0, nb0, sp0, k00, k10 = _mid_item(cl_id, nt, S, F, k_all)
            npre = cutlass.select_(
                cl_id < total, cutlass.min(Int32(self.stages), k10 - k00), Int32(0)
            )
            if warp_idx == 5:
                stp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for kk in cutlass.range(k00, k00 + npre, unroll=1):
                    ab_pipe.producer_acquire(stp, cutlass.Boolean(True))
                    if nb0 < nt1:
                        cute.copy(
                            tma_b1,
                            tBgB1[(None, nb0, kk)],
                            tBsB[(None, stp.index)],
                            tma_bar_ptr=ab_pipe.producer_get_barrier(stp),
                            mcast_mask=b_mask,
                        )
                    else:
                        cute.copy(
                            tma_b2,
                            tBgB2[(None, nb0 - nt1, kk)],
                            tBsB[(None, stp.index)],
                            tma_bar_ptr=ab_pipe.producer_get_barrier(stp),
                            mcast_mask=b_mask,
                        )
                    stp.advance()
        cute.arch.griddepcontrol_wait()
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        if warp_idx == 5:
            if const_expr(self.wpre):
                st0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for kk in cutlass.range(k00, k00 + npre, unroll=1):
                    rel = kk - vb0
                    if rel >= 0 and rel < vbn:
                        cute.copy(
                            tma_v,
                            tAgV[(None, (rel // 2) * mt_all + mrow0 + mb0, rel % 2)],
                            tAsA[(None, st0.index)],
                            tma_bar_ptr=ab_pipe.producer_get_barrier(st0),
                            mcast_mask=a_mask,
                        )
                    else:
                        cute.copy(
                            tma_a,
                            tAgA[(None, mb0, kk)],
                            tAsA[(None, st0.index)],
                            tma_bar_ptr=ab_pipe.producer_get_barrier(st0),
                            mcast_mask=a_mask,
                        )
                    st0.advance()
                    ab_producer.advance()
            for t in cutlass.range(cl_id, total, n_cl, unroll=1):
                mb, nb, sp, k0, k1 = _mid_item(t, nt, S, F, k_all)
                kfirst = k0
                if const_expr(self.wpre):
                    if t == cl_id:
                        kfirst = k0 + npre
                for kk in cutlass.range(kfirst, k1, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    rel = kk - vb0
                    if rel >= 0 and rel < vbn:
                        cute.copy(
                            tma_v,
                            tAgV[(None, (rel // 2) * mt_all + mrow0 + mb, rel % 2)],
                            tAsA[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                    else:
                        cute.copy(
                            tma_a,
                            tAgA[(None, mb, kk)],
                            tAsA[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                    if nb < nt1:
                        cute.copy(
                            tma_b1,
                            tBgB1[(None, nb, kk)],
                            tBsB[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                        )
                    else:
                        cute.copy(
                            tma_b2,
                            tBgB2[(None, nb - nt1, kk)],
                            tBsB[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                        )
            ab_producer.tail()

        if warp_idx == 4:
            acc_st = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.acc_stages
            )
            for t in cutlass.range(cl_id, total, n_cl, unroll=1):
                tAcc = tAcc_base[(None, None, None, acc_st.index)]
                mb, nb, sp, k0, k1 = _mid_item(t, nt, S, F, k_all)
                k_cnt = k1 - k0
                if is_leader:
                    acc_pipe.producer_acquire(acc_st)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kk in cutlass.range(k_cnt, unroll=1):
                        h = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(BK // 16):
                            crd = (None, None, kb, h.index)
                            cute.gemm(tiled_mma, tAcc, tCrA[crd], tCrB[crd], tAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        h.release()
                    acc_pipe.producer_commit(acc_st)
                acc_st.advance()
            acc_pipe.producer_tail(acc_st)

        if const_expr(self.tma_store):
            if warp_idx < 4:
                acc_st = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.acc_stages
                )
                c_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * 4),
                )
                n_exec = Int32(0)
                for t in cutlass.range(cl_id, total, n_cl, unroll=1):
                    mb, nb, sp, k0, k1 = _mid_item(t, nt, S, F, k_all)
                    if const_expr(self.tail):
                        if mb < F:
                            acc_st = utils.gemm.sm100.epilogue_tma_store(
                                self.yd,
                                tidx,
                                warp_idx,
                                tma_c2,
                                tAcc_base,
                                sC,
                                tCgC2,
                                epi_tile,
                                n_exec,
                                lambda x: x,
                                (mb, nb, 0),
                                acc_st,
                                acc_pipe,
                                c_pipe,
                            )
                        else:
                            acc_st = utils.gemm.sm100.epilogue_tma_store(
                                self,
                                tidx,
                                warp_idx,
                                tma_c,
                                tAcc_base,
                                sC,
                                tCgC,
                                epi_tile,
                                n_exec,
                                lambda x: x,
                                (mb - F, nb, sp),
                                acc_st,
                                acc_pipe,
                                c_pipe,
                            )
                    elif const_expr(self.dual):
                        if nb < nt1:
                            acc_st = utils.gemm.sm100.epilogue_tma_store(
                                self,
                                tidx,
                                warp_idx,
                                tma_c,
                                tAcc_base,
                                sC,
                                tCgC,
                                epi_tile,
                                n_exec,
                                lambda x: x,
                                (mb, nb, sp),
                                acc_st,
                                acc_pipe,
                                c_pipe,
                            )
                        else:
                            acc_st = utils.gemm.sm100.epilogue_tma_store(
                                self.gd,
                                tidx,
                                warp_idx,
                                tma_c2,
                                tAcc_base,
                                sC2,
                                tCgC2,
                                epi_tile2,
                                n_exec,
                                lambda x: x,
                                (mb, nb - nt1, sp),
                                acc_st,
                                acc_pipe,
                                c_pipe,
                            )
                    else:
                        acc_st = utils.gemm.sm100.epilogue_tma_store(
                            self,
                            tidx,
                            warp_idx,
                            tma_c,
                            tAcc_base,
                            sC,
                            tCgC,
                            epi_tile,
                            n_exec,
                            lambda x: x,
                            (mb, nb, sp),
                            acc_st,
                            acc_pipe,
                            c_pipe,
                        )
                    n_exec += 1
                c_pipe.producer_tail()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)


@cute.jit
def _mid_item(t, nt, S, F, k_all):
    nf = F * nt
    nb = t % nt
    mb = t // nt
    sp = Int32(0)
    k0 = Int32(0)
    k1 = k_all
    if t >= nf:
        u = t - nf
        nb = u % nt
        ms = u // nt
        mbt = ms // S
        sp = ms - mbt * S
        mb = F + mbt
        k0 = (sp * k_all) // S
        k1 = ((sp + 1) * k_all) // S
    return mb, nb, sp, k0, k1


def _rows(t, r0, rows):
    return cute.make_tensor(
        (t.iterator + r0 * t.stride[0]).align(16),
        cute.make_layout((rows, t.shape[1]), stride=(t.stride[0], 1)),
    )


@cute.jit
def _mid_gemm_chunk(
    ph: cutlass.Constexpr,
    P,
    w,
    w2,
    y16,
    y32,
    ws,
    r0,
    rows,
    n_cl,
    stream,
    mV=None,
    vinfo=None,
    last: cutlass.Constexpr = True,
):
    trig = Int32(1) if const_expr(ph.split or not last) else Int32(0)
    if const_expr(ph.split):
        ph.gemm.launch(P, w, w2, y16, ws, n_cl, stream, ws.shape[0], mV, vinfo, y32, trig)
    elif const_expr(ph.gemm.out_kind == 2):
        ph.gemm.launch(
            P, w, w2, _rows(y16, r0, rows), _rows(y32, r0, rows), n_cl, stream, trig=trig
        )
    elif const_expr(ph.gemm.out_kind == 1):
        ph.gemm.launch(P, w, w2, _rows(y16, r0, rows), y32, n_cl, stream, trig=trig)
    else:
        ph.gemm.launch(
            P, w, w2, y16, _rows(y32, r0, rows), n_cl, stream, None, mV, vinfo, trig=trig
        )


@cute.jit
def _mid_reduce(ph: cutlass.Constexpr, ws, y16, y32, M, K1, K2, mode: cutlass.Constexpr, stream):
    if const_expr(ph.split):
        if const_expr(mode == 2):
            _launch_reduce(ws, y16, y32, M, (K1 + K2) // 4, K1 // 4, 2, stream, pdl=ph.nch == 1)
        elif const_expr(mode == 1):
            _launch_reduce(ws, y16, y16, M, K1 // 4, Int32(0), 1, stream, pdl=ph.nch == 1)
        else:
            yt = _rows(y32, M - ws.shape[1], ws.shape[1])
            _launch_reduce(ws, yt, yt, ws.shape[1], K1 // 4, Int32(0), 0, stream, pdl=ph.nch == 1)


MID_TK = 0.33
MID_TRED = 3.0
MID_BW = 6.0e6


MID_PRO_BW = 6.0e6
MID_CHUNKS = (1, 2, 4)
MID_CHUNK_MIN = 1024
MID_CHUNK_T0 = 4.0
MID_CHUNK_CONT = 0.5


MID_SCHED_OVR = {
    k: (1, 64, 2)
    for k in (
        (65536, 768, 3360),
        (65536, 1280, 3360),
        (65536, 768, 3072),
        (65536, 1280, 5120),
        (65536, 2048, 8192),
        (16384, 4096, 4480),
    )
}
MID_ITEM_T0 = 0.8
_sched_cache = {}


def _rr_cnt(c, a, b, ncl):
    return 0 if b <= a else (b - 1 - c) // ncl - (a - 1 - c) // ncl


def _rr_makespan(n_f, cf, n_t, ct, ncl):
    worst = 0.0
    for c in range(min(ncl, n_f + n_t)):
        worst = max(worst, _rr_cnt(c, 0, n_f, ncl) * cf + _rr_cnt(c, n_f, n_f + n_t, ncl) * ct)
    return worst


def _mid_sched(m, n, nt, ko, pro_row_bytes, chunks=MID_CHUNKS, tail=False):
    key = (m, n, nt, ko, pro_row_bytes, chunks, tail, _sms())
    hit = _sched_cache.get(key)
    if hit is not None:
        return hit
    o = MID_SCHED_OVR.get((m, n, ko))
    if o is not None:
        sp, f, c = o
        items = (m // c // 256) * nt if sp == 1 else f * nt + (m // 256 - f) * nt * sp
        res = (sp, f, c, max(1, min(max(1, _sms() // 2), items)))
        _sched_cache[key] = res
        return res
    ncl = max(1, _sms() // 2)
    kb = n // BK
    mt = m // 256
    p_all = pro_row_bytes * m / MID_PRO_BW
    best = None
    for c in chunks:
        rows = m // c
        if m % c or rows % 256 or (c > 1 and rows < MID_CHUNK_MIN):
            continue
        g = _rr_makespan((rows // 256) * nt, kb * MID_TK + MID_ITEM_T0, 0, 0.0, ncl)
        p = pro_row_bytes * rows / MID_PRO_BW
        t = p + (c - 1) * (max(g, p) + MID_CHUNK_T0 + MID_CHUNK_CONT * p) + g
        if best is None or t < best[0] - 1e-9:
            best = (t, 1, mt, c)
    for s in range(2, 9):
        if kb // s < 4:
            break
        ct = -(-kb // s) * MID_TK + MID_ITEM_T0
        for f in range(mt) if tail else (0,):
            g = _rr_makespan(f * nt, kb * MID_TK + MID_ITEM_T0, (mt - f) * nt * s, ct, ncl)
            t = p_all + g + MID_TRED + s * (m - 256 * f) * ko * 8.0 / MID_BW
            if t < best[0] - 1e-9:
                best = (t, s, f, 1)
    _, s, f, c = best
    items = (m // c // 256) * nt if s == 1 else f * nt + (mt - f) * nt * s
    res = (s, f, c, max(1, min(ncl, items)))
    _sched_cache[key] = res
    return res


def _mid_ws(s, m, cols, dev):
    if s == 1:
        return torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    return torch.empty((s, m, cols), dtype=torch.float32, device=dev)


def _mid_nmma(m, k, min_m):
    if m < min_m or m % 256 != 0:
        return None
    if k % 256 == 0:
        return 256
    if k % 128 == 0:
        return 128
    return None


_compiled = {}
_num_sms = [0]


def _sms():
    if _num_sms[0] == 0:
        _num_sms[0] = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _num_sms[0]


def _tile_n(m, num_tiles, w_bytes):
    if m == 1024 and num_tiles in (4, 6, 15, 16):
        return 128
    if m <= 32:
        return m
    for q in (4, 2) if w_bytes <= QUARTER_MAX_W else (2,):
        if m <= 256 and m % (16 * q) == 0 and num_tiles * q <= _sms():
            return m // q
    if m <= 512 and m % 128 == 0 and num_tiles * (m // 128) <= _sms():
        return 128
    if m <= 256:
        return m
    for t in range(256, 15, -16):
        if m % t == 0:
            return t
    return 16


QUARTER_MAX_W = 16 << 20
R_SM = 0.07
BW_HBM = 7.0
BW_WS = 10.0
T_RED = 2.0
F_SM = 8.0e6


def _nsplit(base_ctas, nblk, w_bytes, part_bytes, flops):
    best = (None, 1)
    smax = max(1, min(nblk, _sms() // max(1, base_ctas)))
    for s in range(1, smax + 1):
        ctas = base_ctas * s
        t = max((w_bytes / 1e6) / min(ctas * R_SM, BW_HBM), flops / (ctas * F_SM))
        if s > 1:
            t += T_RED + 2.0 * s * (part_bytes / 1e6) / BW_WS
        if best[0] is None or t < best[0]:
            best = (t, s)
    return best


T_CL0 = 0.4
BW_DS = 0.1
CL_SIZES = (1, 2, 4, 8, 16)
_max_cl = {}


def _max_clusters(s):
    v = _max_cl.get(s)
    if v is None:
        try:
            v = int(utils.HardwareInfo().get_max_active_clusters(s))
        except Exception:
            v = {1: _sms(), 2: _sms() // 2, 4: (_sms() * 7) // 32, 8: 12, 16: 6}.get(s, 1)
        v = max(1, v)
        _max_cl[s] = v
    return v


def _cl_split(base_ctas, nblk, tn, w_bytes, flops):
    best = (None, 1)
    for s in CL_SIZES:
        if s > nblk or tn % s != 0 or base_ctas > _max_clusters(s):
            continue
        ctas = base_ctas * s
        t = max((w_bytes / 1e6) / min(ctas * R_SM, BW_HBM), flops / (ctas * F_SM))
        if s > 1:
            t += T_CL0 + (BM * tn * 4.0 * (s - 1) / s / 1e6) / BW_DS
        if best[0] is None or t < best[0]:
            best = (t, s)
    return best


def _fake(dtype, ndim, div):
    shape = tuple(cute.sym_int() for _ in range(ndim))
    stride = tuple(cute.sym_int64(divisibility=div) for _ in range(ndim - 1)) + (1,)
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _f16(ndim=2):
    return _fake(BFloat16, ndim, 8)


def _f32(ndim=2):
    return _fake(Float32, ndim, 4)


def _gain():
    return cute.runtime.make_fake_tensor(Float32, (DH,), stride=(1,), assumed_align=16)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _get(key, builder):
    fn = _compiled.get(key)
    if fn is None:
        fn = builder()
        _compiled[key] = fn
    return fn


OVR = {
    (1024, 1280, 5120, 40): (128, "direct", 1, 1),
    (128, 6144, 1280, 10): (64, "ws", 7, 2),
    (128, 10752, 768, 6): (32, "ws", 6, 2),
    (128, 10752, 1280, 10): (64, "ws", 7, 2),
    (64, 10752, 1280, 10): (32, "ws", 7, 2),
    (64, 10240, 1280, 10): (32, "ws", 7, 2),
    (256, 512, 3072, 27): (64, "direct", 1, 2),
    (256, 768, 3072, 27): (64, "direct", 1, 2),
    (512, 512, 3072, 27): (128, "direct", 1, 2),
    (512, 768, 3072, 27): (128, "direct", 1, 2),
    (512, 1280, 3072, 27): (128, "direct", 1, 2),
    (512, 2048, 3072, 27): (128, "direct", 1, 2),
    (1024, 512, 3072, 27): (256, "direct", 1, 2),
    (1024, 768, 3072, 27): (256, "direct", 1, 2),
    (1024, 1280, 3072, 27): (256, "direct", 1, 2),
    (1024, 2048, 3072, 27): (256, "direct", 1, 2),
    (16, 10752, 512, 4): (16, "cl", 16, 1),
    (64, 10752, 512, 4): (32, "cl", 8, 1),
    (16, 10752, 768, 6): (16, "cl", 16, 1),
    (64, 10752, 768, 6): (32, "cl", 8, 1),
    (16, 10752, 1280, 10): (16, "cl", 8, 1),
    (16, 10752, 2048, 16): (16, "cl", 4, 1),
    (64, 4096, 512, 4): (16, "cl", 4, 1),
    (16, 6144, 768, 6): (16, "cl", 16, 1),
    (64, 6144, 768, 6): (16, "cl", 4, 1),
    (16, 10240, 1280, 10): (16, "cl", 8, 1),
    (128, 6144, 512, 4): (32, "cl", 4, 1),
    (128, 6144, 768, 6): (32, "cl", 4, 1),
    (16, 4096, 512, 4): (16, "cl", 16, 1),
    (16, 16384, 2048, 16): (16, "cl", 4, 1),
    (16, 2048, 3072, 27): (16, "cl", 4, 1),
    (16, 1280, 3072, 27): (16, "cl", 4, 1),
    (256, 4096, 512, 4): (32, "cl", 4, 1),
    (512, 4096, 512, 4): (32, "cl", 2, 1),
    (128, 3584, 1280, 10): (32, "ws", 3, 2),
    (128, 3584, 2048, 16): (64, "ws", 4, 2),
    (128, 4096, 2048, 16): (64, "ws", 4, 2),
    (1024, 3584, 512, 4): (64, "ws", 2, 2),
}


def _plan(m, n, k, num_tiles, force=None):
    o = OVR.get((m, n, k, num_tiles))
    if o is not None and force is None:
        return o[0], 1, BK, o[1], o[2]
    tn = _tile_n(m, num_tiles, n * num_tiles * BM * 2)
    if m == 512 and num_tiles in (4, 6):
        tn = 128 if n >= 8192 else 64
    if m == 512 and num_tiles == 16 and n <= 2048:
        tn = 64
    kg, bk = 1, BK
    base = num_tiles * (m // tn)
    w_bytes = n * num_tiles * BM * 2
    flops = 2.0 * m * n * num_tiles * BM
    t_ws, ns = _nsplit(base, n // bk, w_bytes, m * num_tiles * BM * 4, flops)
    t_cl, S = _cl_split(base, n // bk, tn, w_bytes, flops)
    if DEBUG and (m, n, k) not in _dbg_seen:
        _dbg_seen.add((m, n, k))
        import sys

        print(
            "PLAN m=%d n=%d k=%d tiles=%d tn=%d ws=(%.2f,%d) cl=(%.2f,%d) maxcl=%s"
            % (m, n, k, num_tiles, tn, t_ws, ns, t_cl, S, {c: _max_clusters(c) for c in CL_SIZES}),
            file=sys.stderr,
        )
    if not CL_SPLIT and force is None:
        return (tn, kg, bk, "direct", 1) if (ns == 1 and k % BM == 0) else (tn, kg, bk, "ws", ns)
    if force == "cl" or (force is None and (ns == 1 or t_cl <= t_ws)):
        return tn, kg, bk, "cl", S
    return tn, kg, bk, "ws", ns


MCAST_MIN_KB = 16
MCAST = 2


def _mcast(m, tn, mode, ctas, kblocks, key=None):
    o = OVR.get(key)
    if o is not None:
        return o[3]
    if mode == "cl" or kblocks < MCAST_MIN_KB:
        return 1
    mc = MCAST
    while mc > 1:
        if (m // tn) % mc == 0 and ctas // mc <= _max_clusters(mc):
            return mc
        mc //= 2
    return 1


def _sliced(m, cols, ns):
    return ns >= 4 and m * cols // 4 <= 32768


def _ws(ns, m, cols, mode, dev):
    if mode != "ws":
        return torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    return torch.empty((ns, m, cols), dtype=torch.float32, device=dev)


FORCE = None
CL_SPLIT = False
DEBUG = False
_dbg_seen = set()


def _fdummy2(dev):
    return torch.empty((16, 4), dtype=torch.float32, device=dev)


LOW_GATE_TN = {(512, 2560): 96}


QKV_E5 = (
    (5, 81, 96, 1, True, 1, 0, 8, 6, False, False, 0, True),
    (5, 81, 96, 3, True, 1, 0, 12, 6, False, False, 0, True),
)
BIG_M = 16384


def _qkv_route(m, n, k, h, gw, qkw, pdl):
    """The route of qkv_norm_bwd (pure: the dispatcher below and `qkv_norm_bwd_defer` read the same plan); qkw = the saved qk row width (the mid schedule's prologue bytes)."""
    tn, kg, bk, mode, ns = _plan(m, n, k, (k + BM - 1) // BM, FORCE)
    mc = _mcast(
        m,
        tn,
        mode,
        ((k + BM - 1) // BM) * (m // tn) * ns,
        (n // BK) // ns,
        (m, n, k, (k + BM - 1) // BM),
    )
    vsrc = m >= VSRC_MIN_M
    sl = mode == "ws" and _sliced(m, k, ns)
    return ("qgen", tn, kg, bk, mode, ns, sl, mc, False, vsrc)


def qkv_norm_bwd_defer(m, n, k, h, gw, qkw, pdl):
    """The deferrable split-K workspace of qkv_norm_bwd (`_split_defer`), or None."""
    return _split_defer(_qkv_route(m, n, k, int(h), int(gw), int(qkw), bool(pdl)), m, k)


def run_qkv_norm_bwd(
    dq, dk, dv, dgq, dgk, qk, w_qkv, g_q, g_k, hq, eps, dx, *, pdl=False, defer_ws=None
):
    """qkv_norm_bwd; `defer_ws` as `run_gate_up_bwd`'s (returns the deferred route's (ns, sliced, T, cols) or None)."""
    h = int(hq)
    m = qk.shape[0]
    n, k = w_qkv.shape
    gw = dgq.shape[1]
    route = _qkv_route(m, n, k, h, gw, qk.shape[1], bool(pdl))
    spec = _split_defer(route, m, k)
    dws = _defer_ws(defer_ws, spec, w_qkv.device) if spec is not None else None
    defer = dws is not None
    _, tn, kg, bk, mode, ns, sl, mc, two, vsrc = route
    fn = _get(
        ("qkv", tn, kg, bk, mode, ns, sl, mc, two, vsrc, gw) + (("defer",) if defer else ()),
        lambda: cute.compile(
            _QkvNormBwd(tn, kg, mode, ns, bk, sl, mc, two, vsrc, gw, defer),
            _f16(),
            _f16(),
            _f16(),
            _f32(),
            _f32(),
            _f32(),
            _gain(),
            _gain(),
            _f16(),
            _f16(),
            _f32(3),
            _f32(),
            Int32(24),
            Float32(1e-6),
            Int32(1),
            _stream(),
            options="--enable-tvm-ffi",
        ),
    )
    P = torch.empty((m, n), dtype=torch.bfloat16, device=w_qkv.device)
    ws = dws if defer else _ws(ns, m, ((k + BM - 1) // BM) * BM, mode, w_qkv.device)
    fn(
        dq.reshape(h * m, DH),
        dk.reshape(h * m, DH),
        dv.reshape(h * m, DH),
        dgq,
        dgk,
        qk,
        g_q,
        g_k,
        w_qkv,
        P,
        ws,
        dx,
        h,
        float(eps),
        PRO_CTAS_PER_SM * _sms(),
    )
    return spec if defer else None


def _gate_up_route(m, n, k, pdl):
    """The route of gate_up_bwd at (M, N, K) (pure: the dispatcher below and `gate_up_bwd_defer` read the same plan)."""
    lo = pdl and m <= LO_PDL_M
    direct_fused = (
        ((k <= 768 and m in (8192, 16384)) or (k >= 2048 and m >= 4096))
        and m % 256 == 0
        and k % 256 == 0
    )
    if not lo and direct_fused:
        return ("fg", "direct")
    tn, kg, bk, mode, ns = _plan(m, n, k, (k + BM - 1) // BM, FORCE)
    mc = _mcast(
        m,
        tn,
        mode,
        ((k + BM - 1) // BM) * (m // tn) * ns,
        (n // BK) // ns,
        (m, n, k, (k + BM - 1) // BM),
    )
    sl = mode == "ws" and _sliced(m, k, ns)
    flat_threads = (
        512 if m == 128 and k == 2048 and mode == "ws" and ns == 4 and not sl else RED_THREADS
    )
    pro_threads = (
        1024 if m == 128 and k >= 1280 else (512 if m in (16, 64) and k >= 1280 else PRO_THREADS)
    )
    return ("gen", tn, kg, bk, mode, ns, sl, mc, False, flat_threads, pro_threads)


def _split_defer(route, m, k):
    """(ns, sliced, T, cols) of a route that ends in a split-K reduce LAUNCH over a (ns, T, cols) fp32 workspace (the consumer may sum it instead, `layer_bwd_prologue_rows.DeferredDn`); None for every route without one (direct / in-cluster / fused engines, which write the output themselves)."""
    kind = route[0]
    if kind == "mid":
        _, nm, sp, f, nch, ncl = route
        return (sp, False, m - 256 * f, k) if sp > 1 else None
    if kind == "gen" or kind == "qgen":
        tn, kg, bk, mode, ns, sl = route[1:7]
        return (ns, sl, m, ((k + BM - 1) // BM) * BM) if mode == "ws" else None
    return None


def gate_up_bwd_defer(m, n, k, pdl):
    """The deferrable split-K workspace of gate_up_bwd at (M, N, K) (`_split_defer`), or None."""
    return _split_defer(_gate_up_route(m, n, k, bool(pdl)), m, k)


def _defer_ws(defer_ws, spec, dev):
    if defer_ws is None:
        return None
    ns, _, t, cols = spec
    if (
        tuple(defer_ws.shape) != (ns, t, cols)
        or defer_ws.dtype != torch.float32
        or not defer_ws.is_contiguous()
    ):
        raise ValueError(
            f"defer_ws: expected a contiguous fp32 {(ns, t, cols)}, got {defer_ws.dtype} {tuple(defer_ws.shape)}"
        )
    if defer_ws.device != dev:
        raise ValueError("defer_ws: wrong device")
    return defer_ws


def run_gate_up_bwd(dh, gu, w_gu, dx, *, pdl=False, defer_ws=None):
    """gate_up_bwd."""
    m = gu.shape[0]
    n, k = w_gu.shape
    route = _gate_up_route(m, n, k, bool(pdl))
    kind = route[0]
    spec = _split_defer(route, m, k)
    dws = _defer_ws(defer_ws, spec, dh.device) if spec is not None else None
    defer = dws is not None
    if kind == "fg":
        _fused_subset.run_gate_direct(dh, gu, w_gu, dx)
        return None
    _, tn, kg, bk, mode, ns, sl, mc, two, flat_threads, pro_threads = route
    fn = _get(
        ("gu", tn, kg, bk, mode, ns, sl, mc, two, flat_threads, pro_threads)
        + (("defer",) if defer else ()),
        lambda: cute.compile(
            _GateUpBwd(tn, kg, mode, ns, bk, sl, mc, two, flat_threads, pro_threads, defer),
            _f16(),
            _f16(),
            _f16(),
            _f16(),
            _f32(3),
            _f32(),
            Int32(1),
            _stream(),
            options="--enable-tvm-ffi",
        ),
    )
    P = torch.empty((m, n), dtype=torch.bfloat16, device=dh.device)
    ws = dws if defer else _ws(ns, m, ((k + BM - 1) // BM) * BM, mode, dh.device)
    fn(dh, gu, w_gu, P, ws, dx, PRO_CTAS_PER_SM * _sms())
    return spec if defer else None
