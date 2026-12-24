# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import layer_fwd_small_m as EM
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from layer_fwd_small_m import EPI_WARPS, MMA_WARP, SMEM_BUDGET, TMA_WARP, V_GU, V_ODV

THREADS2 = 32 * (EPI_WARPS + 2)


class PairGemm(EM.PhaseGemm):
    def __init__(self, variant, bn, stages, nsm, hp, pq=128, lp=0, k2=0, tt=0, tk_last=4):
        super().__init__(variant, pq, 1, stages, 0, 1, 64, 0, 0, 0, 1, 1, 1, nsm, hp)
        self.lp = lp == 1
        self.bn = bn
        self.pq = pq
        self.halves = bn // pq
        self.mma2 = (256, bn, 64)
        self.tmem2 = 2 * bn
        self.tmem_cols = 1 << (self.tmem2 - 1).bit_length()
        self.k2 = k2 if variant == V_ODV else 0
        self.tt = tt if variant == V_ODV else 0
        self.tk_last = tk_last if variant == V_ODV else 4

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        mA2: cute.Tensor,
        mW2: cute.Tensor,
        mScr: cute.Tensor,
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
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma2, bf16, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma2, bf16, self.stages)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        clv = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        mWv = mW
        tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mWv, a_one, self.mma2, tiled_mma, clv.shape
        )
        tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mA, b_one, self.mma2, tiled_mma, clv.shape
        )
        tx = (cute.size_in_bytes(bf16, a_one) + cute.size_in_bytes(bf16, b_one)) * 2
        tma_w2 = tma_w
        tma_w2_t = tma_w_t
        t_layout = b_layout
        if cutlass.const_expr(self.tt > 0):
            tma_w2, tma_w2_t = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, mW2, a_one, self.mma2, tiled_mma, clv.shape
            )
            t_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma2, bf16, self.tt)
        tma_sc = tma_x
        tma_sc_t = tma_x_t
        if cutlass.const_expr(self.tt > 0):
            tma_sc, tma_sc_t = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, mScr, b_one, self.mma2, tiled_mma, clv.shape
            )
        M = mA.shape[0]
        N = mW.shape[0]
        tiles_m = (M + self.bn - 1) // self.bn
        T = (N // 256) * tiles_m
        ncl = cutlass.min(T, self.nsm // 2)
        self.kernel2(
            tiled_mma,
            tma_w,
            tma_w_t,
            tma_x,
            tma_x_t,
            mGq,
            mGk,
            mY,
            a_layout,
            b_layout,
            hq,
            eps,
            tiles_m,
            T,
            clv,
            tx,
            tma_w2,
            tma_w2_t,
            mA2,
            t_layout,
            tma_sc,
            tma_sc_t,
            mScr,
        ).launch(
            grid=(2 * ncl, 1, 1),
            block=(THREADS2, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=self.lp,
        )

    @cute.kernel
    def kernel2(
        self,
        tiled_mma: cute.TiledMma,
        tma_w: cute.CopyAtom,
        mW_t: cute.Tensor,
        tma_x: cute.CopyAtom,
        mX_t: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        tiles_m: cutlass.Int32,
        T: cutlass.Int32,
        clv: cute.Layout,
        tx: cutlass.Constexpr,
        tma_w2: cute.CopyAtom,
        mW2_t: cute.Tensor,
        mA2: cute.Tensor,
        t_layout: cute.ComposedLayout,
        tma_sc: cute.CopyAtom,
        mSc_t: cute.Tensor,
        mScr: cute.Tensor,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        rank = bidx % 2
        is_leader = rank == 0
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        bic = clv.get_flat_coord(cta_rank)
        gq, gk = self.alloc_gains()
        if warp_idx == TMA_WARP:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            tail_full: cute.struct.MemRange[cutlass.Int64, 2]
            tail_empty: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(Storage)
        a_bytes = cute.cosize(a_layout.outer) * 2
        b_bytes = cute.cosize(b_layout.outer) * 2
        region = smem.allocate(a_bytes + b_bytes, byte_alignment=1024)
        sA = cute.make_tensor(
            cute.recast_ptr(region, a_layout.inner, dtype=cutlass.BFloat16), a_layout.outer
        )
        sB = cute.make_tensor(
            cute.recast_ptr(region + a_bytes, b_layout.inner, dtype=cutlass.BFloat16),
            b_layout.outer,
        )
        _p_ptr = cute.recast_ptr(region, dtype=cutlass.Float32)
        tail_full = storage.tail_full.data_ptr()
        tail_empty = storage.tail_empty.ptr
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
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (EPI_WARPS + 1))
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        if cutlass.const_expr(self.tt > 0):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(tail_full, 32 * EPI_WARPS)
                    cute.arch.mbarrier_init(tail_full + 1, 32 * EPI_WARPS)
                    cute.arch.mbarrier_init(tail_empty, 1)
        pipeline.pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)
        gW = cute.local_tile(mW_t, cute.slice_(self.mma2, (None, 0, None)), (None, None))
        gX = cute.local_tile(mX_t, cute.slice_(self.mma2, (0, None, None)), (None, None))
        thr_mma = tiled_mma.get_slice(rank)
        tCgW = thr_mma.partition_A(gW)
        tCgX = thr_mma.partition_B(gX)
        a_cta_layout = cute.make_layout(cute.slice_(clv, (0, 0, None, 0)).shape)
        tWsW, tWgW = cpasync.tma_partition(
            tma_w, bic[2], a_cta_layout, cute.group_modes(sA, 0, 3), cute.group_modes(tCgW, 0, 3)
        )
        b_cta_layout = cute.make_layout(cute.slice_(clv, (0, None, 0, 0)).shape)
        tXsX, tXgX = cpasync.tma_partition(
            tma_x, bic[1], b_cta_layout, cute.group_modes(sB, 0, 3), cute.group_modes(tCgX, 0, 3)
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
            gW2 = cute.local_tile(mW2_t, cute.slice_(self.mma2, (None, 0, None)), (None, None))
            tCgW2 = thr_mma.partition_A(gW2)
            _, tW2gW2 = cpasync.tma_partition(
                tma_w2,
                bic[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgW2, 0, 3),
            )
            gSc = cute.local_tile(mSc_t, cute.slice_(self.mma2, (0, None, None)), (None, None))
            tCgSc = thr_mma.partition_B(gSc)
            _, tXgSc = cpasync.tma_partition(
                tma_sc,
                bic[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgSc, 0, 3),
            )
        pipeline.pipeline_init_wait(cluster_shape_mn=(2, 1))
        c = bidx // 2
        KB = cute.size(tXgX, mode=[2])
        pre = cutlass.Int32(0)
        if warp_idx == TMA_WARP:
            nt0 = c // tiles_m
            mt0 = c - nt0 * tiles_m
            pre = cutlass.min(KB, self.stages)
            for kb in cutlass.range(pre, unroll=1):
                h = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_w,
                    tWgW[(None, nt0, kb)],
                    tWsW[(None, h.index)],
                    tma_bar_ptr=h.barrier,
                    mcast_mask=a_mask,
                )
                cute.copy(
                    tma_x,
                    tXgX[(None, mt0, kb)],
                    tXsX[(None, h.index)],
                    tma_bar_ptr=h.barrier,
                    mcast_mask=b_mask,
                )
        tmem.allocate(self.tmem_cols)
        if warp_idx <= MMA_WARP:
            tmem.wait_for_alloc()
        M = mX_t.shape[0]
        ncl = gdim // 2
        n_my = (T - c + ncl - 1) // ncl
        if warp_idx == TMA_WARP:
            for it in cutlass.range(n_my, unroll=1):
                tt = c + it * ncl
                mt = tt % tiles_m
                nt = tt // tiles_m
                kb0 = cutlass.Int32(0)
                if it == 0:
                    kb0 = pre
                for kb in cutlass.range(kb0, KB, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    cute.copy(
                        tma_w,
                        tWgW[(None, nt, kb)],
                        tWsW[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=a_mask,
                    )
                    cute.copy(
                        tma_x,
                        tXgX[(None, mt, kb)],
                        tXsX[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=b_mask,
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
                        mcast_mask=a_mask,
                    )
                    cute.copy(
                        tma_sc,
                        tXgSc[(None, 2 * c + it % 2, j)],
                        tXsX[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=b_mask,
                    )
            ab_producer.tail()
        if warp_idx == MMA_WARP:
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            if is_leader:
                for it in cutlass.range(n_my, unroll=1):
                    acc_h = acc_producer.acquire_and_advance()
                    acc = tCtAcc[(None, None, None, acc_h.index)]
                    for kb in cutlass.range(KB, unroll=1):
                        h = ab_consumer.wait_and_advance()
                        for kk in cutlass.range_constexpr(4):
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
            tmem_ptr_e = tmem.retrieve_ptr(cutlass.Float32)
            tAcc = cute.make_tensor(tmem_ptr_e, tCtAcc_fake.layout)
            self.fill_gains(gq, gk, mGq, mGk, tidx)
            copy_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32
            )
            t128 = tidx % 128
            hf = warp_idx // 4
            cidx = cute.make_identity_tensor((128, self.bn))
            cepi = cute.flat_divide(cidx, (128, 32))
            _bar_free = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS)
            _bar_ready = pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS)
            if cutlass.const_expr(self.tt > 0):
                if n_my > 0:
                    self.convert_tail2(mA2, mScr, tail_full, c % tiles_m, rank, M, tidx, 2 * c)
            for it in cutlass.range(n_my, unroll=1):
                tt = c + it * ncl
                mt = tt % tiles_m
                nt = tt // tiles_m
                if cutlass.const_expr(self.tt > 0):
                    if it + 1 < n_my:
                        nslot = (it + 1) % 2
                        self.convert_tail2(
                            mA2,
                            mScr,
                            tail_full + nslot,
                            (tt + ncl) % tiles_m,
                            rank,
                            M,
                            tidx,
                            2 * c + nslot,
                        )
                acc_c = acc_consumer.wait_and_advance()
                tAcc_s = tAcc[((None, None), 0, 0, acc_c.index)]
                epi = cute.flat_divide(tAcc_s, (128, 32))
                tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(t128)
                tTR_t = thr_t2r.partition_S(epi)
                tTR_c = thr_t2r.partition_D(cepi)
                crd_t = tTR_c[(None, None, None, 0, 0)]
                r_acc = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
                Nout = mY.shape[1]
                for hh in cutlass.range_constexpr(self.halves):
                    CPG = self.pq // 64
                    for cl in cutlass.range_constexpr(CPG):
                        ccl = hf * CPG + cl
                        cute.copy(
                            tiled_t2r,
                            tTR_t[(None, None, None, 0, hh * (self.pq // 32) + ccl)],
                            r_acc,
                        )
                        for e in cutlass.range_constexpr(cute.size(r_acc)):
                            crd = crd_t[e]
                            m = mt * self.bn + hh * self.pq + ccl * 32 + crd[1]
                            n = (nt * 2 + rank) * 128 + crd[0]
                            if m < M:
                                dst = cute.make_tensor(
                                    mY.iterator + m * Nout + n, cute.make_layout(1)
                                )
                                dst[0] = r_acc[e]
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(hh == self.halves - 1):
                        acc_c.release()
            pipeline.NamedBarrier(barrier_id=4, num_threads=32 * EPI_WARPS).arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr_e, num_columns=self.tmem_cols)

    @cute.jit
    def convert_tail2(self, mA2, mScr, tail_full, mt, rank, M, tidx, slot_tile):
        HB = self.bn // 2
        K2 = mA2.shape[1]
        ld = mScr.layout.stride[0]
        NQ = HB * 8 * self.tt // (32 * EPI_WARPS)
        NB = max(d for d in (1, 2, 3, 4, 5, 6) if NQ % d == 0)
        for bq in cutlass.range_constexpr(NQ // NB):
            vals = cute.make_rmem_tensor(cute.make_layout((8, NB)), cutlass.Float32)
            vals.fill(0.0)
            for i in cutlass.range_constexpr(NB):
                cidx = tidx + (bq * NB + i) * (32 * EPI_WARPS)
                j = cidx // (HB * 8)
                rem = cidx - j * (HB * 8)
                m = mt * self.bn + rank * HB + rem // 8
                k = j * 64 + (rem % 8) * 8
                if (m < M) & (k < K2):
                    src = cute.make_tensor(
                        mA2.iterator + cute.assume(m * K2 + k, divby=8), cute.make_layout(8)
                    )
                    cute.autovec_copy(src, vals[(None, i)])
            for i in cutlass.range_constexpr(NB):
                cidx = tidx + (bq * NB + i) * (32 * EPI_WARPS)
                j = cidx // (HB * 8)
                rem = cidx - j * (HB * 8)
                k = j * 64 + (rem % 8) * 8
                if k < K2:
                    vb = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                    vb.store(vals[(None, i)].load().to(cutlass.BFloat16))
                    dst = cute.make_tensor(
                        mScr.iterator
                        + cute.assume(
                            (slot_tile * self.bn + rank * HB + rem // 8) * ld + k, divby=8
                        ),
                        cute.make_layout(8),
                    )
                    cute.autovec_copy(vb, dst)
        cute.arch.fence_proxy("async.global")
        cute.arch.mbarrier_arrive(tail_full)


_compiled = {}


def _plan(variant, M, N, K, bn_ovr=0, pq_ovr=0):
    nsm = EM._sms()
    ncl = nsm // 2
    best = None
    for bn in (128, 256):
        T = (N // 256) * ((M + bn - 1) // bn)
        rounds = (T + ncl - 1) // ncl
        f = 1.0 if bn == 128 else (0.88 if K >= 1024 else 1.1)
        cost = rounds * bn * f
        if best is None or cost < best[0]:
            best = (cost, bn)
    bn = bn_ovr or best[1]
    pq = pq_ovr or (64 if (K >= 768 and (variant == V_GU or M >= 512)) else 128)
    stage_bytes = 128 * 64 * 2 + (bn // 2) * 64 * 2
    tail_bytes = 0
    p_bytes = 0 if variant == V_ODV else pq * 128 * 4
    stages = (SMEM_BUDGET - p_bytes - 2048 - tail_bytes) // stage_bytes
    stages = max(2, min(stages, 12))
    hp = 1 if variant == V_GU else 0
    return bn, stages, hp, pq


def _launch(variant, a, w, g_q, g_k, y, hq, eps, a2=None, w2=None, **kw):
    M, K = a.shape
    N = w.shape[0]
    lp = kw.pop("lp", 0)
    k2 = a2.shape[1] if variant == V_ODV else 0
    tt = (k2 + 63) // 64 if k2 else 0
    tk_last = (k2 - (tt - 1) * 64 + 15) // 16 if tt else 4
    bn, stages, hp, pq = _plan(variant, M, N, K, **kw)
    key = (variant, bn, stages, hp, pq, lp, k2, tt, tk_last)
    ca2, cw2 = (EM._ct(a2), EM._ct(w2)) if variant == V_ODV else (EM._ct(a), EM._ct(w))
    scr = a
    if variant == V_ODV:
        scr = torch.empty((EM._sms() * bn, a2.shape[1]), dtype=torch.bfloat16, device=a.device)
    args = (
        EM._ct(a),
        EM._ct(w),
        from_dlpack(g_q, assumed_align=16),
        from_dlpack(g_k, assumed_align=16),
        EM._ct(y),
        cutlass.Int32(hq),
        cutlass.Float32(eps),
        ca2,
        cw2,
        EM._ct(scr),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            PairGemm(variant, bn, stages, EM._sms(), hp, pq, lp, k2, tt, tk_last), *args
        )
        _compiled[key] = fn
    fn(*args)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False, bn=0):
    g = EM._dummy_g(o)
    pq = 128 if o.shape[0] <= 4096 and w_o.shape[0] <= 768 else 0
    if bn % 128:
        pq = 64
    _launch(
        V_ODV, o, w_o, g, g, y, 24, 1e-6, a2=dmom, w2=w_dv, pq_ovr=pq, bn_ovr=bn, lp=int(bool(pdl))
    )
