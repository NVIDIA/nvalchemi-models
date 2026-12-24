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
from layer_fwd_small_m import EPI_WARPS, MMA_WARP, SMEM_BUDGET, TMA_WARP, V_GU, V_QKV

THREADS2 = 32 * (EPI_WARPS + 2)


class PairGemm(EM.PhaseGemm):
    def __init__(self, variant, bn, stages, nsm, hp, tail=False, gw=0, save=0, scat=0, lp=0):
        super().__init__(
            variant,
            32,
            1,
            stages,
            0,
            1,
            64,
            0,
            0,
            0,
            1,
            1,
            1,
            nsm,
            hp,
            gw=gw,
            lp=lp,
            save=save,
            scat=scat,
        )
        self.bn = bn
        self.strips = bn // 32
        self.mma2 = (256, bn, 64)
        self.tail = tail and bn % 64 == 0
        self.mma2h = (256, bn // 2, 64)
        tc = 32
        while tc < 2 * bn:
            tc *= 2
        self.tmem2 = tc

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        mS: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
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
        if cutlass.const_expr(self.hp):
            kk_ = cute.size(mW, mode=[1])
            nn_ = cute.size(mW, mode=[0])
            mWv = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((64, 2, 2, nn_ // 256), kk_), stride=((kk_, 128 * kk_, 64 * kk_, 256 * kk_), 1)
                ),
            )
        tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mWv, a_one, self.mma2, tiled_mma, clv.shape
        )
        tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mA, b_one, self.mma2, tiled_mma, clv.shape
        )
        tx = (cute.size_in_bytes(bf16, a_one) + cute.size_in_bytes(bf16, b_one)) * 2
        M = mA.shape[0]
        N = mW.shape[0]
        tiles_m = (M + self.bn - 1) // self.bn
        T = (N // 256) * tiles_m
        ncl = cutlass.min(T, self.nsm // 2)
        tiled_mma_h = tiled_mma
        b_layout_h = b_layout
        if cutlass.const_expr(self.tail):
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
                tiled_mma_h, self.mma2h, bf16, 2 * self.stages
            )
        self.kernel2(
            tiled_mma,
            tma_w,
            tma_w_t,
            tma_x,
            tma_x_t,
            mGq,
            mGk,
            mY,
            mS,
            a_layout,
            b_layout,
            hq,
            eps,
            tiles_m,
            T,
            clv,
            tx,
            tiled_mma_h,
            b_layout_h,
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
        mS: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        tiles_m: cutlass.Int32,
        T: cutlass.Int32,
        clv: cute.Layout,
        tx: cutlass.Constexpr,
        tiled_mma_h: cute.TiledMma,
        b_layout_h: cute.ComposedLayout,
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
        p_region = smem.allocate(32 * 128 * 4, byte_alignment=1024)
        p_ptr = cute.recast_ptr(p_region, dtype=cutlass.Float32)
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
        tCrAh = tCrA
        tCrBh = tCrB
        acc_h_fake = tCtAcc_fake
        if cutlass.const_expr(self.tail):
            tCrAh = tiled_mma_h.make_fragment_A(sA)
            sBh = cute.make_tensor(
                cute.recast_ptr(region + a_bytes, b_layout_h.inner, dtype=cutlass.BFloat16),
                b_layout_h.outer,
            )
            tCrBh = tiled_mma_h.make_fragment_B(sBh)
            acc_h_fake = tiled_mma_h.make_fragment_C(tiled_mma_h.partition_shape_C(self.mma2h[:2]))
        pipeline.pipeline_init_wait(cluster_shape_mn=(2, 1))
        if cutlass.const_expr(self.lp):
            if warp_idx != TMA_WARP:
                cute.arch.griddepcontrol_wait()
        c = bidx // 2
        KB = cute.size(tXgX, mode=[2])
        pre = cutlass.Int32(0)
        if warp_idx == TMA_WARP:
            nt0 = c // tiles_m
            mt0 = c - nt0 * tiles_m
            pre = cutlass.min(KB, self.stages)
            if cutlass.const_expr(self.lp):
                for kb in cutlass.range(pre, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    cute.copy(
                        tma_w,
                        tWgW[(None, nt0, kb)],
                        tWsW[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=a_mask,
                    )
                cute.arch.griddepcontrol_wait()
                full0 = storage.ab_mbar.data_ptr()
                for kb in cutlass.range(pre, unroll=1):
                    cute.copy(
                        tma_x,
                        tXgX[(None, mt0, kb)],
                        tXsX[(None, kb)],
                        tma_bar_ptr=full0 + kb,
                        mcast_mask=b_mask,
                    )
            else:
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
        tmem.allocate(self.tmem2)
        if warp_idx <= MMA_WARP:
            tmem.wait_for_alloc()
        M = mX_t.shape[0]
        ncl = gdim // 2
        F = T
        n_items = T
        if cutlass.const_expr(self.tail):
            R = (T + ncl - 1) // ncl
            Rt = T - (R - 1) * ncl
            if R >= 2:
                if 2 * Rt <= ncl:
                    F = (R - 1) * ncl
                    n_items = F + 2 * Rt
        n_my = (n_items - c + ncl - 1) // ncl
        if warp_idx == TMA_WARP:
            for it in cutlass.range(n_my, unroll=1):
                tt = c + it * ncl
                mt = tt % tiles_m
                nt = tt // tiles_m
                if cutlass.const_expr(self.tail):
                    if tt >= F:
                        hh = tt - F
                        ft = F + hh // 2
                        mt = ft % tiles_m
                        nt = ft // tiles_m
                if tt < F:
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
                else:
                    if cutlass.const_expr(self.tail):
                        hsel = (tt - F) % 2
                        delta = hsel * (self.bn // 2) - rank * (self.bn // 4)
                        gXh = cute.local_tile(
                            cute.domain_offset((delta, 0), mX_t),
                            cute.slice_(self.mma2, (0, None, None)),
                            (None, None),
                        )
                        tCgXh = thr_mma.partition_B(gXh)
                        _, tXgXh = cpasync.tma_partition(
                            tma_x,
                            bic[1],
                            b_cta_layout,
                            cute.group_modes(sB, 0, 3),
                            cute.group_modes(tCgXh, 0, 3),
                        )
                        for kb in cutlass.range(KB, unroll=1):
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
                                tXgXh[(None, mt, kb)],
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
                    tt = c + it * ncl
                    acc_h = acc_producer.acquire_and_advance()
                    acc = tCtAcc[(None, None, None, acc_h.index)]
                    if tt < F:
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
                    else:
                        if cutlass.const_expr(self.tail):
                            acc_hf = cute.make_tensor(acc.iterator, acc_h_fake.layout)
                            for kb in cutlass.range(KB, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                for kk in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(kk == 0):
                                        tiled_mma_h.set(tcgen05.Field.ACCUMULATE, kb != 0)
                                    else:
                                        tiled_mma_h.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        tiled_mma_h,
                                        acc_hf,
                                        tCrAh[(None, None, kk, h.index)],
                                        tCrBh[(None, None, kk, 2 * h.index)],
                                        acc_hf,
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
            cidx = cute.make_identity_tensor((128, self.bn))
            cepi = cute.flat_divide(cidx, (128, 32))
            bar_free = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS)
            bar_ready = pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS)
            for it in cutlass.range(n_my, unroll=1):
                tt = c + it * ncl
                mt = tt % tiles_m
                nt = tt // tiles_m
                ns = cutlass.Int32(self.strips)
                s0 = mt * self.strips
                if cutlass.const_expr(self.tail):
                    if tt >= F:
                        hh = tt - F
                        ft = F + hh // 2
                        mt = ft % tiles_m
                        nt = ft // tiles_m
                        ns = cutlass.Int32(self.strips // 2)
                        s0 = mt * self.strips + (hh % 2) * (self.strips // 2)
                acc_c = acc_consumer.wait_and_advance()
                tAcc_s = tAcc[((None, None), 0, 0, acc_c.index)]
                epi = cute.flat_divide(tAcc_s, (128, 32))
                tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                thr_t2r = tiled_t2r.get_slice(t128)
                tTR_t = thr_t2r.partition_S(epi)
                tTR_c = thr_t2r.partition_D(cepi)
                crd_t = tTR_c[(None, None, None, 0, 0)]
                r_acc = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
                for ss in cutlass.range_constexpr(self.strips):
                    if ss < ns:
                        bar_free.arrive_and_wait()
                        if warp_idx < 4:
                            cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, ss)], r_acc)
                            for e in cutlass.range_constexpr(cute.size(r_acc)):
                                crd = crd_t[e]
                                pt = cute.make_tensor(
                                    p_ptr + crd[1] * 128 + crd[0], cute.make_layout(1)
                                )
                                pt[0] = r_acc[e]
                        cute.arch.fence_view_async_tmem_load()
                        if ss == ns - 1:
                            acc_c.release()
                        bar_ready.arrive_and_wait()
                        self.epi_rows(
                            p_ptr, mY, M, s0 + ss, nt * 2 + rank, 0, tidx, gq, gk, hq, eps, mY, mS
                        )
            pipeline.NamedBarrier(barrier_id=4, num_threads=32 * EPI_WARPS).arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr_e, num_columns=self.tmem2)


_compiled = {}


def use_pair(variant, M, N, K):
    if N % 256 != 0:
        return False
    if variant == V_QKV:
        return M >= 256
    if variant == V_GU:
        if M == 256 and K > 1280:
            return False
        return (M >= 256 and K >= 1024) or (M >= 512 and K > 512) or M >= 1024
    return False


def _plan(variant, M, N, K, bn_ovr=0):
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
    stage_bytes = 128 * 64 * 2 + (bn // 2) * 64 * 2
    stages = (SMEM_BUDGET - 32 * 128 * 4 - 2048) // stage_bytes
    stages = max(2, min(stages, 12))
    hp = 1 if variant == V_GU else 0
    return bn, stages, hp


def _launch(
    variant, a, w, g_q, g_k, y, hq, eps, tail=False, save=None, scatter=False, lp=False, **kw
):
    M, K = a.shape
    N = w.shape[0]
    gw = (N - 3 * int(hq) * EM.DH) // 2 if variant == V_QKV else 0
    bn, stages, hp = _plan(variant, M, N, K, **kw)
    sv, sc, lp = int(save is not None), int(bool(scatter)), int(bool(lp))
    key = (variant, bn, stages, hp, bool(tail), gw, sv, sc, lp)
    args = (
        EM._ct(a),
        EM._ct(w),
        from_dlpack(g_q, assumed_align=16),
        from_dlpack(g_k, assumed_align=16),
        EM._ct(y),
        EM._ct(save if sv else y),
        cutlass.Int32(hq),
        cutlass.Float32(eps),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            PairGemm(variant, bn, stages, EM._sms(), hp, bool(tail), gw, sv, sc, lp), *args
        )
        _compiled[key] = fn
    fn(*args)


def run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, *, pdl=False):
    _launch(V_QKV, x, w_qkv, g_q, g_k, y, int(hq), float(eps), tail=True)


def run_gate_up(x, w_gu, h, *, pdl=False):
    g = EM._dummy_g(x)
    _launch(V_GU, x, w_gu, g, g, h, 24, 1e-6, tail=True)
