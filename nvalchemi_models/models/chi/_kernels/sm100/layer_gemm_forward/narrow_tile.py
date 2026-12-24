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
from cutlass.experimental import primitives as prims  # noqa: F401

DH = 128
BLK = 128
BK_DEFAULT = 64
V_QKV, V_ODV, V_GU, V_DOWN = 0, 1, 2, 3
NUM_THREADS = 256
EPI_WARPS = 4
RED_WARPS = 8
MMA_WARP = 4
TMA_WARP = 5
SMEM_BUDGET = 227 * 1024 - 2048
ROT_STRIDE = 3


class PhaseGemm:
    def __init__(
        self,
        variant,
        bn,
        nsub,
        stages,
        ch,
        split,
        bk,
        use_pdl=False,
        early=0,
        raw=0,
        gw=0,
        k2=0,
        tail_kt=1,
        tk_last=4,
    ):
        self.variant = variant
        self.bk = bk
        self.gw = gw
        self.k2 = k2
        self.tail_kt = tail_kt
        self.tk_last = tk_last
        self.raw = raw == 1 or early > 0
        self.early = early
        if early > 0:
            if not (bk == 64 and early < stages and (bn * 8) % (EPI_WARPS * 32) == 0):
                raise AssertionError(
                    "assertion failed: bk == 64 and early < stages and (bn * 8) % (EPI_WARPS * 32) == 0"
                )
        self.bn = bn
        self.nsub = nsub
        self.gu_inter = variant == V_GU and nsub == 1
        self.stages = stages
        self.ch = ch
        self.split = split
        self.nchunks = bn // ch
        self.has_tail = variant == V_ODV
        self.tail_slots = (self.tail_kt + split - 1) // split
        self.use_pdl = use_pdl
        self.mma_tiler = (128, bn, bk)
        self.w_bytes = nsub * 128 * bk * 2
        self.act_bytes = bn * bk * 2
        cols = nsub * bn
        tcols = 32
        while tcols < cols:
            tcols *= 2
        self.tmem_cols = tcols
        self.npass = self.nchunks if split == 1 else 1
        self.rpr = ch if split == 1 else bn // split
        self.rpw = max(1, self.rpr // RED_WARPS)
        g = min(self.rpw, 8 if nsub == 1 else 4)
        while self.rpw % g:
            g -= 1
        self.grp = g

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mA2: cute.Tensor,
        mW2: cute.Tensor,
        gq: cute.Tensor,
        gk: cute.Tensor,
        mY: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        op = tcgen05.MmaF16BF16Op(
            bf16,
            cutlass.Float32,
            (128, self.bn, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, bf16, self.stages * self.nsub
        )
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, bf16, self.stages)
        t_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, bf16, self.tail_slots)
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        mWv = mW
        tma_w = cute.nvgpu.make_tiled_tma_atom_A(tma_op, mWv, a_layout, self.mma_tiler, tiled_mma)
        tma_a = cute.nvgpu.make_tiled_tma_atom_B(tma_op, mA, b_layout, self.mma_tiler, tiled_mma)
        tma_w2 = tma_w
        if cutlass.const_expr(self.has_tail):
            tma_w2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mW2, a_layout, self.mma_tiler, tiled_mma
            )
        m_rows = cute.size(mA, mode=[0])
        n_rows = cute.size(mW, mode=[0])
        m_tiles = (m_rows + self.bn - 1) // self.bn
        n_tiles = n_rows // (128 * self.nsub)
        self.kernel(
            tiled_mma,
            tma_w,
            tma_a,
            tma_w2,
            a_layout,
            b_layout,
            t_layout,
            mA2,
            gq,
            gk,
            mY,
            hq,
            eps,
            mA,
            mW,
        ).launch(
            grid=(m_tiles, n_tiles, self.split),
            block=(NUM_THREADS, 1, 1),
            cluster=(1, 1, self.split),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_w: cpasync.TmaInfo,
        tma_a: cpasync.TmaInfo,
        tma_w2: cpasync.TmaInfo,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        t_layout: cute.ComposedLayout,
        mA2: cute.Tensor,
        gq: cute.Tensor,
        gk: cute.Tensor,
        mY: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        mAg: cute.Tensor,
        mWg: cute.Tensor,
    ):
        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        bn = self.bn
        EARLY = self.early
        RAW = self.raw
        STAGES = self.stages
        nsub = self.nsub
        ch = self.ch
        S = self.split
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx % 32
        m_tile, n_tile, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        mW_t = tma_w.tma_tensor
        mA_t = tma_a.tma_tensor
        m_rows = cute.size(mA_t, mode=[0])
        k_cols = cute.size(mA_t, mode=[1])
        BK = self.bk
        TAIL_KT = self.tail_kt
        kt_main = (k_cols + BK - 1) // BK
        nk_main = (kt_main - rank + S - 1) // S
        nk_tail = 0
        if cutlass.const_expr(self.has_tail):
            nk_tail = (TAIL_KT - rank + S - 1) // S
            if rank >= TAIL_KT:
                nk_tail = 0
        _nk = nk_main + nk_tail
        rot = 0
        if cutlass.const_expr(self.variant != V_ODV):
            if cute.arch.grid_dim()[0] == 1:
                rot = (n_tile * ROT_STRIDE) % nk_main
        if warp_idx == TMA_WARP:
            cpasync.prefetch_descriptor(tma_w.atom)
            cpasync.prefetch_descriptor(tma_a.atom)
            if cutlass.const_expr(self.has_tail):
                cpasync.prefetch_descriptor(tma_w2.atom)
        smem = utils.SmemAllocator()
        ab_mbar = smem.allocate_array(cutlass.Int64, self.stages * 2)
        acc_mbar = smem.allocate_array(cutlass.Int64, 2)
        tmem_holder = smem.allocate_array(cutlass.Int32, 1)
        recv_mbar = smem.allocate_array(cutlass.Int64, 1)
        a_bytes = cute.size_in_bytes(bf16, a_layout)
        b_bytes = cute.size_in_bytes(bf16, b_layout)
        epi_rows = self.rpr if S == 1 else bn + (S - 1) * self.rpr
        epi_bytes = epi_rows * nsub * 128 * 4
        raw = smem.allocate(max(a_bytes + b_bytes, epi_bytes), 1024)
        sA = cute.make_tensor(cute.recast_ptr(raw, a_layout.inner, dtype=bf16), a_layout.outer)
        sB = cute.make_tensor(
            cute.recast_ptr(raw + a_bytes, b_layout.inner, dtype=bf16), b_layout.outer
        )
        epi_ptr = cute.recast_ptr(raw, dtype=f32)
        sT = sB
        if cutlass.const_expr(self.has_tail):
            t_bytes = cute.size_in_bytes(bf16, t_layout)
            traw = smem.allocate(t_bytes, 1024)
            sT = cute.make_tensor(cute.recast_ptr(traw, t_layout.inner, dtype=bf16), t_layout.outer)
        full_bar = ab_mbar
        empty_bar = ab_mbar + STAGES
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(recv_mbar, 1)
        ab_producer = None
        ab_consumer = None
        if warp_idx == 0:
            if tidx < STAGES:
                cute.arch.mbarrier_init(full_bar + tidx, 1)
                cute.arch.mbarrier_init(empty_bar + tidx, 1)
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=acc_mbar,
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_WARPS * 32),
        ).make_participants()
        if cutlass.const_expr(RAW):
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=NUM_THREADS - 32)
        tail_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=6 * 32 + 32)
        drain_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI_WARPS * 32 + 32)
        red_bar = pipeline.NamedBarrier(barrier_id=4, num_threads=NUM_THREADS)
        tmem = utils.TmemAllocator(
            tmem_holder,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=MMA_WARP,
            num_allocated_columns=self.tmem_cols,
        )
        gW = cute.local_tile(mW_t, self.mma_tiler, (None, 0, None), proj=(1, None, 1))
        gA = cute.local_tile(mA_t, self.mma_tiler, (0, None, None), proj=(None, 1, 1))
        thr_mma = tiled_mma.get_slice(0)
        tCgW = thr_mma.partition_A(gW)
        tCgA = thr_mma.partition_B(gA)
        tWsW, tWgW = cpasync.tma_partition(
            tma_w.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgW, 0, 3),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tW2gW2 = tWgW
        if cutlass.const_expr(self.has_tail):
            gW2 = cute.local_tile(
                tma_w2.tma_tensor, self.mma_tiler, (None, 0, None), proj=(1, None, 1)
            )
            tCgW2 = thr_mma.partition_A(gW2)
            _, tW2gW2 = cpasync.tma_partition(
                tma_w2.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgW2, 0, 3),
            )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrT = tiled_mma.make_fragment_B(sT)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, nsub))
        tmem_ptr = cute.make_ptr(f32, 0, cute.AddressSpace.tmem, assumed_align=16)
        if warp_idx != TMA_WARP:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(f32)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        mode = cutlass.Int32(0)
        gain = cute.make_rmem_tensor(cute.make_layout((1, 4)), f32)
        gain.fill(1.0)
        if warp_idx == TMA_WARP:
            if cutlass.const_expr(RAW):
                n_tma = nk_main - EARLY
                if n_tma < 0:
                    n_tma = 0
                for i0 in cutlass.range(n_tma, unroll=1):
                    i = i0 + EARLY
                    ii = i + rot
                    if ii >= nk_main:
                        ii = ii - nk_main
                    kt = rank + ii * S
                    slot = i % STAGES
                    u = i // STAGES
                    if u > 0:
                        cute.arch.mbarrier_wait(empty_bar + slot, (u - 1) & 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            full_bar + slot, self.w_bytes + self.act_bytes
                        )
                    for sub in cutlass.range_constexpr(nsub):
                        cute.copy(
                            tma_w.atom,
                            tWgW[(None, n_tile * nsub + sub, kt)],
                            tWsW[(None, slot * nsub + sub)],
                            tma_bar_ptr=full_bar + slot,
                        )
                    cute.copy(
                        tma_a.atom,
                        tAgA[(None, m_tile, kt)],
                        tAsA[(None, slot)],
                        tma_bar_ptr=full_bar + slot,
                    )
                if cutlass.const_expr(self.has_tail):
                    for i in cutlass.range(nk_tail, unroll=1):
                        gi = nk_main + i
                        slot = gi % STAGES
                        u = gi // STAGES
                        if u > 0:
                            cute.arch.mbarrier_wait(empty_bar + slot, (u - 1) & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full_bar + slot, self.w_bytes)
                        cute.copy(
                            tma_w2.atom,
                            tW2gW2[(None, n_tile, rank + i * S)],
                            tWsW[(None, slot * nsub)],
                            tma_bar_ptr=full_bar + slot,
                        )
            else:
                for i in cutlass.range(nk_main, unroll=1):
                    ii = i + rot
                    if ii >= nk_main:
                        ii = ii - nk_main
                    kt = rank + ii * S
                    h = ab_producer.acquire_and_advance()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_expect_tx(h.barrier, self.act_bytes)
                    for sub in cutlass.range_constexpr(nsub):
                        cute.copy(
                            tma_w.atom,
                            tWgW[(None, n_tile * nsub + sub, kt)],
                            tWsW[(None, h.index * nsub + sub)],
                            tma_bar_ptr=h.barrier,
                        )
                    cute.copy(
                        tma_a.atom,
                        tAgA[(None, m_tile, kt)],
                        tAsA[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                    )
                if cutlass.const_expr(self.has_tail):
                    for i in cutlass.range(nk_tail, unroll=1):
                        h = ab_producer.acquire_and_advance()
                        cute.copy(
                            tma_w2.atom,
                            tW2gW2[(None, n_tile, rank + i * S)],
                            tWsW[(None, h.index * nsub)],
                            tma_bar_ptr=h.barrier,
                        )
        if warp_idx == MMA_WARP:
            tmem.relinquish_alloc_permit()
            acc_h = acc_producer.acquire_and_advance()
            num_kb = cute.size(tCrA, mode=[2])
            if cutlass.const_expr(RAW):
                for i in cutlass.range(nk_main, unroll=1):
                    slot = i % STAGES
                    u = i // STAGES
                    cute.arch.mbarrier_wait(full_bar + slot, u & 1)
                    for sub in cutlass.range_constexpr(nsub):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, i != 0)
                        for kb in cutlass.range_constexpr(num_kb):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc[(None, None, None, sub)],
                                tCrA[(None, None, kb, slot * nsub + sub)],
                                tCrB[(None, None, kb, slot)],
                                tCtAcc[(None, None, None, sub)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(empty_bar + slot)
                if cutlass.const_expr(self.has_tail):
                    tail_bar.arrive_and_wait()
                    for i in cutlass.range(nk_tail, unroll=1):
                        gi = nk_main + i
                        slot = gi % STAGES
                        u = gi // STAGES
                        cute.arch.mbarrier_wait(full_bar + slot, u & 1)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, gi != 0)
                        tail_block = rank + i * S
                        for kb in cutlass.range_constexpr(num_kb):
                            if tail_block < TAIL_KT - 1 or kb < self.tk_last:
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc[(None, None, None, 0)],
                                    tCrA[(None, None, kb, slot * nsub)],
                                    tCrT[(None, None, kb, i)],
                                    tCtAcc[(None, None, None, 0)],
                                )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty_bar + slot)
            else:
                for i in cutlass.range(nk_main, unroll=1):
                    h = ab_consumer.wait_and_advance()
                    for sub in cutlass.range_constexpr(nsub):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, i != 0)
                        for kb in cutlass.range_constexpr(num_kb):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc[(None, None, None, sub)],
                                tCrA[(None, None, kb, h.index * nsub + sub)],
                                tCrB[(None, None, kb, h.index)],
                                tCtAcc[(None, None, None, sub)],
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    h.release()
                if cutlass.const_expr(self.has_tail):
                    tail_bar.arrive_and_wait()
                    for i in cutlass.range(nk_tail, unroll=1):
                        h = ab_consumer.wait_and_advance()
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, (nk_main + i) != 0)
                        tail_block = rank + i * S
                        for kb in cutlass.range_constexpr(num_kb):
                            if tail_block < TAIL_KT - 1 or kb < self.tk_last:
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc[(None, None, None, 0)],
                                    tCrA[(None, None, kb, h.index * nsub)],
                                    tCrT[(None, None, kb, i)],
                                    tCtAcc[(None, None, None, 0)],
                                )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        h.release()
            acc_h.commit()
        if cutlass.const_expr(self.has_tail):
            if (warp_idx < EPI_WARPS) | (warp_idx >= 6):
                gA2v = cute.zipped_divide(mA2, (1, 4))
                conv_tid = tidx if warp_idx < EPI_WARPS else tidx - 64
                conv_threads = 6 * 32
                total_chunks = bn * (BK // 4)
                per_thr = (total_chunks + conv_threads - 1) // conv_threads
                nslot = self.tail_slots
                gs = max(1, min(nslot, 32 // per_thr)) if nslot <= 2 else 1
                for i0 in cutlass.range_constexpr(0, nslot, gs):
                    vals = cute.make_rmem_tensor(cute.make_layout(((1, 4), per_thr, gs)), f32)
                    vals.fill(0.0)
                    for ii in cutlass.range_constexpr(min(gs, nslot - i0)):
                        i = i0 + ii
                        if i < nk_tail:
                            j = rank + i * S
                            for q in cutlass.range_constexpr(per_thr):
                                idx = conv_tid + q * conv_threads
                                if idx < total_chunks:
                                    row = idx // (BK // 4)
                                    c4 = idx % (BK // 4)
                                    m = m_tile * bn + row
                                    if j * (BK // 4) + c4 < self.k2 // 4:
                                        if m < m_rows:
                                            cute.autovec_copy(
                                                gA2v[(None, (m, j * (BK // 4) + c4))],
                                                vals[(None, q, ii)],
                                            )
                    vb = cute.make_rmem_tensor(cute.make_layout(((1, 4), per_thr, gs)), bf16)
                    vb.store(vals.load().to(bf16))
                    for ii in cutlass.range_constexpr(min(gs, nslot - i0)):
                        i = i0 + ii
                        if i < nk_tail:
                            for q in cutlass.range_constexpr(per_thr):
                                idx = conv_tid + q * conv_threads
                                if idx < total_chunks:
                                    row = idx // (BK // 4)
                                    c4 = idx % (BK // 4)
                                    for e in cutlass.range_constexpr(4):
                                        kk = c4 * 4 + e
                                        sT[((row, kk % 16), 0, kk // 16, i)] = vb[
                                            e + 4 * (q + per_thr * ii)
                                        ]
                cute.arch.fence_proxy("async.shared", space="cta")
                tail_bar.arrive()
        pitch = nsub * 128
        rpr = self.rpr
        band_floats = rpr * pitch
        NCH = 4 if band_floats >= 4 * 512 else 1
        rv_ptr = epi_ptr + bn * pitch
        if warp_idx < EPI_WARPS:
            acc_consumer.wait_and_advance()
            if cutlass.const_expr(S > 1):
                if tidx == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(recv_mbar, (S - 1) * band_floats * 4)
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_arrive_relaxed()
        tmem_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, f"x{ch}")), f32
        )
        epi_tiler = ((128, ch),)
        gY4 = cute.zipped_divide(mY, (1, 4))
        nv = nsub
        G = self.grp
        for ps in cutlass.range_constexpr(self.npass):
            if warp_idx < EPI_WARPS:
                for c in cutlass.range_constexpr(self.nchunks):
                    if cutlass.const_expr(S > 1 or c == ps):
                        for sub in cutlass.range_constexpr(nsub):
                            acc_sub = tCtAcc[(None, None, None, sub)]
                            acc_epi = cute.zipped_divide(acc_sub, epi_tiler)
                            t2r = tcgen05.make_tmem_copy(tmem_atom, acc_epi[None, 0])
                            thr_t2r = t2r.get_slice(tidx)
                            tTR_t = thr_t2r.partition_S(acc_epi)
                            src = tTR_t[None, None, c]
                            s_chunk = cute.make_tensor(
                                epi_ptr + ((c - ps) * ch * pitch + sub * 128),
                                cute.make_layout(((128, ch), 1, 1), stride=((1, pitch), 0, 0)),
                            )
                            tTR_s = thr_t2r.partition_D(cute.zipped_divide(s_chunk, epi_tiler))[
                                None, None, 0
                            ]
                            r = cute.make_rmem_tensor(tTR_s.shape, f32)
                            cute.copy(t2r, src, r)
                            cute.autovec_copy(r, tTR_s)
                if cutlass.const_expr(ps == self.npass - 1):
                    drain_bar.arrive()
                cute.arch.fence_proxy("async.shared", space="cta")
            red_bar.arrive_and_wait()
            if cutlass.const_expr(S > 1):
                cute.arch.cluster_wait()
                if cutlass.const_expr(True):
                    if warp_idx < S:
                        if warp_idx != rank:
                            d = warp_idx
                            cf = band_floats // NCH
                            bulk_atom = cute.make_copy_atom(
                                cpasync.CopyBulkS2SOp(), f32, num_bits_per_copy=cf * 32
                            )
                            slot = rank
                            if rank > d:
                                slot = rank - 1
                            mb_peer = cute.make_ptr(
                                cutlass.Int64,
                                cute.arch.map_dsmem_ptr(recv_mbar, d).toint(),
                                cute.AddressSpace.smem,
                                assumed_align=8,
                            )
                            if lane < NCH:
                                src_t = cute.make_tensor(
                                    epi_ptr + d * band_floats + lane * cf, cute.make_layout(cf)
                                )
                                dst_t = cute.make_tensor(
                                    rv_ptr + slot * band_floats + lane * cf, cute.make_layout(cf)
                                )
                                cute.copy(bulk_atom, src_t, dst_t, mbar_ptr=mb_peer, cta_rank=d)
                            cute.arch.cp_async_bulk_commit_group()
                else:
                    if warp_idx == 0:
                        bulk_atom = cute.make_copy_atom(
                            cpasync.CopyBulkS2SOp(), f32, num_bits_per_copy=band_floats * 32
                        )
                        for d in cutlass.range_constexpr(S):
                            if rank != d:
                                slot = rank
                                if rank > d:
                                    slot = rank - 1
                                src_t = cute.make_tensor(
                                    epi_ptr + d * band_floats, cute.make_layout(band_floats)
                                )
                                dst_t = cute.make_tensor(
                                    rv_ptr + slot * band_floats, cute.make_layout(band_floats)
                                )
                                mb_peer = cute.make_ptr(
                                    cutlass.Int64,
                                    cute.arch.map_dsmem_ptr(recv_mbar, d).toint(),
                                    cute.AddressSpace.smem,
                                    assumed_align=8,
                                )
                                with cute.arch.elect_one():
                                    cute.copy(
                                        bulk_atom,
                                        src_t,
                                        dst_t,
                                        mbar_ptr=mb_peer,
                                        cta_rank=cutlass.Int32(d),
                                    )
                        cute.arch.cp_async_bulk_commit_group()
                cute.arch.mbarrier_wait(recv_mbar, 0)
            if warp_idx * self.rpw < rpr:
                if cutlass.const_expr(self.gu_inter):
                    gY2 = cute.zipped_divide(mY, (1, 2))
                    for gi in cutlass.range_constexpr(self.rpw // G):
                        accg = cute.make_rmem_tensor(cute.make_layout(((1, 2), 2, nsub, G)), f32)
                        tmpg = cute.make_rmem_tensor(cute.make_layout(((1, 2), 2, nsub, G)), f32)
                        for rk in cutlass.range_constexpr(S):
                            off = rank * band_floats
                            if rk < rank:
                                off = bn * pitch + rk * band_floats
                            if rk > rank:
                                off = bn * pitch + (rk - 1) * band_floats
                            sR2 = cute.zipped_divide(
                                cute.make_tensor(
                                    epi_ptr + off, cute.make_layout((rpr, pitch), stride=(pitch, 1))
                                ),
                                (1, 2),
                            )
                            for rr in cutlass.range_constexpr(G):
                                rl = warp_idx * self.rpw + gi * G + rr
                                for sb in cutlass.range_constexpr(nsub):
                                    for vi in cutlass.range_constexpr(2):
                                        src2 = sR2[(None, (rl, sb * 64 + lane + 32 * vi))]
                                        if cutlass.const_expr(rk == 0):
                                            cute.autovec_copy(src2, accg[(None, vi, sb, rr)])
                                        else:
                                            cute.autovec_copy(src2, tmpg[(None, vi, sb, rr)])
                            if cutlass.const_expr(rk > 0):
                                accg.store(accg.load() + tmpg.load())
                        outg = cute.make_rmem_tensor(cute.make_layout(((1, 2), nsub, G)), f32)
                        for rr in cutlass.range_constexpr(G):
                            for sb in cutlass.range_constexpr(nsub):
                                for e in cutlass.range_constexpr(2):
                                    g_ = accg[e + 4 * (sb + nsub * rr)]
                                    sig = cute.rcp(
                                        1.0 + cute.exp2(g_ * (-1.4426950408889634), fastmath=True),
                                        approx=True,
                                    )
                                    outg[e + 2 * (sb + nsub * rr)] = (
                                        g_ * sig * accg[e + 2 + 4 * (sb + nsub * rr)]
                                    )
                        for rr in cutlass.range_constexpr(G):
                            rl = warp_idx * self.rpw + gi * G + rr
                            m = m_tile * bn + ps * ch + rank * rpr + rl
                            if m < m_rows:
                                for sb in cutlass.range_constexpr(nsub):
                                    gY2[(None, (m, (n_tile * nsub + sb) * 32 + lane))].store(
                                        outg[(None, sb, rr)].load().to(bf16)
                                    )
                else:
                    for gi in cutlass.range_constexpr(self.rpw // G):
                        acc = cute.make_rmem_tensor(cute.make_layout(((1, 4), nv, G)), f32)
                        tmp = cute.make_rmem_tensor(cute.make_layout(((1, 4), nv, G)), f32)
                        for rk in cutlass.range_constexpr(S):
                            off = rank * band_floats
                            if rk < rank:
                                off = bn * pitch + rk * band_floats
                            if rk > rank:
                                off = bn * pitch + (rk - 1) * band_floats
                            base = epi_ptr + off
                            sR4 = cute.zipped_divide(
                                cute.make_tensor(
                                    base, cute.make_layout((rpr, pitch), stride=(pitch, 1))
                                ),
                                (1, 4),
                            )
                            for rr in cutlass.range_constexpr(G):
                                rl = warp_idx * self.rpw + gi * G + rr
                                for vi in cutlass.range_constexpr(nv):
                                    if cutlass.const_expr(rk == 0):
                                        cute.autovec_copy(
                                            sR4[(None, (rl, lane + 32 * vi))], acc[(None, vi, rr)]
                                        )
                                    else:
                                        cute.autovec_copy(
                                            sR4[(None, (rl, lane + 32 * vi))], tmp[(None, vi, rr)]
                                        )
                            if cutlass.const_expr(rk > 0):
                                acc.store(acc.load() + tmp.load())
                        out = cute.make_rmem_tensor(cute.make_layout(((1, 4), G)), f32)
                        if cutlass.const_expr(self.variant == V_ODV or self.variant == V_DOWN):
                            for rr in cutlass.range_constexpr(G):
                                for e in cutlass.range_constexpr(4):
                                    out[e + 4 * rr] = acc[e + 4 * nv * rr]
                        if cutlass.const_expr(self.variant == V_GU):
                            for rr in cutlass.range_constexpr(G):
                                for e in cutlass.range_constexpr(4):
                                    g_ = acc[e + 4 * nv * rr]
                                    sig = cute.rcp(
                                        1.0 + cute.exp2(g_ * (-1.4426950408889634), fastmath=True),
                                        approx=True,
                                    )
                                    out[e + 4 * rr] = g_ * sig * acc[e + 4 + 4 * nv * rr]
                        if cutlass.const_expr(self.variant == V_QKV):
                            if mode != 0:
                                ss = cute.make_rmem_tensor(cute.make_layout(G), f32)
                                for rr in cutlass.range_constexpr(G):
                                    q = acc[4 * rr] * acc[4 * rr]
                                    for e in cutlass.range_constexpr(1, 4):
                                        q = q + acc[e + 4 * rr] * acc[e + 4 * rr]
                                    ss[rr] = q
                                for off in cutlass.range_constexpr(5):
                                    for rr in cutlass.range_constexpr(G):
                                        ss[rr] = ss[rr] + cute.arch.shuffle_sync_bfly(
                                            ss[rr], offset=1 << (4 - off)
                                        )
                                for rr in cutlass.range_constexpr(G):
                                    sc = cute.rsqrt(ss[rr] * (1.0 / DH) + eps)
                                    for e in cutlass.range_constexpr(4):
                                        out[e + 4 * rr] = acc[e + 4 * rr] * sc * gain[e]
                            else:
                                for rr in cutlass.range_constexpr(G):
                                    for e in cutlass.range_constexpr(4):
                                        out[e + 4 * rr] = acc[e + 4 * rr]
                        for rr in cutlass.range_constexpr(G):
                            rl = warp_idx * self.rpw + gi * G + rr
                            m = m_tile * bn + ps * ch + rank * rpr + rl
                            if m < m_rows:
                                dst = gY4[(None, (m, n_tile * 32 + lane))]
                                dst.store(out[(None, rr)].load())
            if cutlass.const_expr(ps < self.npass - 1):
                red_bar.arrive_and_wait()
        if cutlass.const_expr(S > 1):
            if cutlass.const_expr(self.variant == V_ODV):
                if warp_idx < S:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            else:
                if warp_idx == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
        if warp_idx == MMA_WARP:
            drain_bar.arrive_and_wait()
            tmem.free(tmem_ptr, num_columns=self.tmem_cols)


_NUM_SMS = None
_CACHE = {}


def _num_sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _NUM_SMS


def _wrap(t, div1):
    return (
        from_dlpack(t, assumed_align=16)
        .mark_layout_dynamic(leading_dim=1)
        .mark_compact_shape_dynamic(mode=1, divisibility=div1)
    )


def _wrap1(t):
    return from_dlpack(t, assumed_align=16)


MIN_KT_PER_CTA = 3
EARLY_DEFAULT = 0
RAW_DEFAULT = 1
MAX_STAGES = 12


def _pick_split(tiles, kt, sms):
    split = 1
    while split < 8 and tiles * split * 2 <= sms and kt // (split * 2) >= MIN_KT_PER_CTA:
        if split == 4 and tiles > 12:
            break
        split *= 2
    return split


def _config(variant, m, n, k, sms, k2=0):
    nsub = 2 if (variant == V_GU and m >= 512) else 1
    if not (variant != V_GU or n % 256 == 0):
        raise AssertionError("assertion failed: variant != V_GU or n % 256 == 0")
    BK = BK_DEFAULT
    TAIL_KT = (k2 + BK - 1) // BK
    kt = (k + BK - 1) // BK
    full = 16
    while full < min(m, 256):
        full *= 2
    cands = [c for c in (full, full // 2, full // 4) if c >= 16]
    if variant == V_ODV:
        cands = [c for c in cands if c <= 128] or [128]

    def fit(bn, split):
        stage_bytes = nsub * 128 * BK * 2 + bn * BK * 2
        while True:
            budget = SMEM_BUDGET
            if variant == V_ODV:
                budget -= bn * BK * 2 * ((TAIL_KT + split - 1) // split)
            stages = max(2, min(MAX_STAGES, budget // stage_bytes))
            ch = min(bn, 128)
            rows = ch if split == 1 else bn + (split - 1) * (bn // split)
            if rows * nsub * 128 * 4 <= budget or split == 1:
                return split, stages
            split //= 2

    def est(bn, split):
        traffic = n * k * 2 * ((m + bn - 1) // bn) + m * k * 2 * (n // (128 * nsub))
        exch_kb = (split - 1) / split * bn * nsub * 128 * 4 / 1024
        cost = traffic / 15e6
        if split > 1:
            cost += (
                0.5 + 0.05 * exch_kb + (1.0 if split == 8 else 0.0) + (8.0 if bn == 256 else 0.0)
            )
        return cost

    best = None
    for bn in cands:
        tiles = ((m + bn - 1) // bn) * (n // (128 * nsub))
        split, stages = fit(bn, _pick_split(tiles, kt, sms))
        ctas = tiles * split
        if ctas > sms:
            continue
        if best is None or ctas > best[0]:
            best = (ctas, bn, split, stages)
        elif ctas == best[0] and est(bn, split) < est(best[1], best[2]):
            best = (ctas, bn, split, stages)
    if best is None:
        cost_best = None
        for bn in cands[:2]:
            tiles = ((m + bn - 1) // bn) * (n // (128 * nsub))
            split, stages = fit(bn, _pick_split(tiles, kt, sms))
            waves = (tiles * split + sms - 1) // sms
            cost = waves * bn * (1.15 if bn < 256 else 1.0)
            if cost_best is None or cost < cost_best:
                cost_best = cost
                best = (tiles * split, bn, split, stages)
    _, bn, split, stages = best
    ch = min(bn, 128)
    return bn, nsub, stages, ch, split, BK


def _config96(variant, m, n, k, split, k2=0):
    BK = BK_DEFAULT
    tail_kt = (k2 + BK - 1) // BK
    stage_bytes = 128 * BK * 2 + 96 * BK * 2
    budget = SMEM_BUDGET
    if variant == V_ODV:
        budget -= 96 * BK * 2 * ((tail_kt + split - 1) // split)
    stages = max(2, min(MAX_STAGES, budget // stage_bytes))
    return 96, 1, stages, 32, split, BK


def _config_tile(variant, m, n, k, bn, split, k2=0):
    BK = BK_DEFAULT
    tail_kt = (k2 + BK - 1) // BK
    stage_bytes = 128 * BK * 2 + bn * BK * 2
    budget = SMEM_BUDGET
    if variant == V_ODV:
        budget -= bn * BK * 2 * ((tail_kt + split - 1) // split)
    stages = max(2, min(MAX_STAGES, budget // stage_bytes))
    return bn, 1, stages, (16 if bn == 80 else min(bn, 128)), split, BK


def _launch(variant, a, w, a2, w2, g_q, g_k, y, hq, eps, pdl=False, cfg_ovr=None):
    m, k = a.shape
    n = w.shape[0]
    gw = (n - 3 * int(hq) * DH) // 2 if variant == V_QKV else 0
    k2 = a2.shape[1] if variant == V_ODV else 0
    tail_kt = (k2 + BK_DEFAULT - 1) // BK_DEFAULT if variant == V_ODV else 1
    tk_last = (k2 - (tail_kt - 1) * BK_DEFAULT + 15) // 16 if variant == V_ODV else 4
    cfg = cfg_ovr if cfg_ovr is not None else _config(variant, m, n, k, _num_sms(), k2)
    bn_, nsub_, stages_, ch_, split_, bk_ = cfg
    if variant == V_ODV and cfg_ovr is not None:
        budget = SMEM_BUDGET - bn_ * bk_ * 2 * ((tail_kt + split_ - 1) // split_)
        stage_bytes = nsub_ * 128 * bk_ * 2 + bn_ * bk_ * 2
        stages_ = max(2, min(MAX_STAGES, budget // stage_bytes))
        cfg = bn_, nsub_, stages_, ch_, split_, bk_
    early = 0
    if bk_ == 64 and (bn_ * 8) % (EPI_WARPS * 32) == 0 and variant != V_ODV:
        early = max(0, min(EARLY_DEFAULT, stages_ - 1, ((k + bk_ - 1) // bk_) // split_))
    raw = (
        RAW_DEFAULT
        if (
            not pdl
            or cfg_ovr is not None
            or (variant == V_ODV and 768 <= n <= 1280 and (n > 768 or m >= 256))
        )
        else 0
    )
    key = (variant, cfg, bool(pdl), early, raw, gw, k2, tail_kt, tk_last)
    tA, tW = _wrap(a, 64), _wrap(w, 64)
    if variant == V_ODV:
        tA2, tW2 = _wrap(a2, 32), _wrap(w2, 32)
    else:
        tA2, tW2 = tA, tW
    tq, tk = _wrap1(g_q), _wrap1(g_k)
    tY = _wrap(y, 128)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = _CACHE.get(key)
    if fn is None:
        gemm = PhaseGemm(
            variant,
            *cfg,
            use_pdl=bool(pdl),
            early=early,
            raw=raw,
            gw=gw,
            k2=k2,
            tail_kt=tail_kt,
            tk_last=tk_last,
        )
        fn = cute.compile(
            gemm, tA, tW, tA2, tW2, tq, tk, tY, cutlass.Int32(hq), cutlass.Float32(eps), stream
        )
        _CACHE[key] = fn
    fn(tA, tW, tA2, tW2, tq, tk, tY, cutlass.Int32(hq), cutlass.Float32(eps), stream)


def _gain_placeholder(device):
    return torch.empty(DH, dtype=torch.float32, device=device)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    g = _gain_placeholder(o.device)
    _launch(V_ODV, o, w_o, dmom, w_dv, g, g, y, 0, 0.0, pdl)


def run_down(h, w_d, y, *, pdl=False):
    g = _gain_placeholder(h.device)
    _launch(V_DOWN, h, w_d, None, None, g, g, y, 0, 0.0, pdl)
