# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Optional  # noqa: F401

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims

DH = 128
BLK = 128
V_QKV, V_ODV, V_GU, V_DOWN = 0, 1, 2, 3
EPI_WARPS = 8
MMA_WARP = 8
TMA_WARP = 9
THREADS = 320
TBK = 64
BKH = 64
SMEM_BUDGET = 226 * 1024


class PhaseGemm:
    def __init__(
        self,
        variant,
        bma,
        nsub,
        stages,
        ts,
        S,
        bk=64,
        mode=0,
        rot=0,
        ws=0,
        pdl=1,
        mc=1,
        pers=0,
        nsm=148,
        hp=0,
        early=0,
        te=0,
        ns=0,
        gw=0,
        lp=0,
        save=0,
        scat=0,
        zd=0,
    ):
        self.gw = gw
        self.lp = lp == 1
        self.te = te == 1 and self.lp
        self.save = save == 1 and variant in (V_QKV, V_GU)
        self.scat = scat == 1 and variant == V_QKV
        self.zd = zd == 1 and self.scat
        self.hp = hp == 1 and variant == V_GU and nsub == 1 and bk == 64
        self.pers = pers == 1 and S == 1 and variant != V_ODV
        self.nsm = nsm
        self.acc_st = 2 if self.pers else 1
        self.mc = mc if S == 1 else 1
        self.ws = ws == 1 and S > 1
        self.pdl = pdl == 1
        self.rot = rot
        self.variant = variant
        self.bma = bma
        self.nsub = nsub
        self.stages = stages
        self.ts = ts
        self.S = S
        self.bk = bk
        self.mode = mode
        self.batch_gate = False
        self.has_tail = variant == V_ODV
        self.mma_tiler = (128, bma, bk)
        self.tail_tiler = (128, bma, TBK)
        self.early = early
        self.ns = (
            ns == 1
            and (variant == V_QKV or (variant == V_GU and self.hp))
            and S == 1
            and bma == 128
            and nsub == 1
            and not self.pers
            and self.mc == 1
            and not self.ws
            and bk == 64
        )
        if early > 0:
            if not (not self.pers and self.mc == 1 and not self.ws and bk == 64):
                raise AssertionError(
                    "assertion failed: not self.pers and self.mc == 1 and not self.ws and bk == 64"
                )
            if not (early <= stages and (bma * 8) % (32 * EPI_WARPS) == 0):
                raise AssertionError(
                    "assertion failed: early <= stages and (bma * 8) % (32 * EPI_WARPS) == 0"
                )
        cols = nsub * bma * (2 if (pers == 1 and S == 1 and variant != V_ODV) else 1)
        tc = 32
        while tc < cols:
            tc *= 2
        self.tmem_cols = tc
        self.w_stage_bytes = 128 * bk * 2
        self.x_stage_bytes = bma * bk * 2
        self.stage_bytes = nsub * self.w_stage_bytes + self.x_stage_bytes
        self.tw_stage_bytes = 128 * TBK * 2
        self.p_bytes = nsub * bma * 128 * 4
        if not self.pers:
            if not (self.p_bytes <= stages * self.stage_bytes):
                raise AssertionError("assertion failed: self.p_bytes <= stages * self.stage_bytes")
        R = bma if self.ws else bma // S
        self.R = R
        self.G = 8 if R >= 32 else 32
        if not (R % ((32 * EPI_WARPS) // self.G) == 0):
            raise AssertionError("assertion failed: R % ((32 * EPI_WARPS) // self.G) == 0")

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mA2: cute.Tensor,
        mW2: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        mDbg: cute.Tensor,
        mWS: cute.Tensor,
        mS: cute.Tensor,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.stages * self.nsub
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.stages
        )
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        clv = cute.tiled_divide(cute.make_layout((self.mc, 1, 1)), (tiled_mma.thr_id.shape,))
        if cutlass.const_expr(self.hp):
            kk_ = cute.size(mW, mode=[1])
            nn_ = cute.size(mW, mode=[0])
            mWv = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((64, 2, 2, nn_ // 256), kk_),
                    stride=((kk_, 128 * kk_, 64 * kk_, 256 * kk_), 1),
                ),
            )
            if cutlass.const_expr(self.ns):
                tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
                    op, mA, a_one, self.mma_tiler, tiled_mma
                )
                tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_B(
                    op, mWv, b_one, self.mma_tiler, tiled_mma
                )
            else:
                tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
                    op, mWv, a_one, self.mma_tiler, tiled_mma
                )
                tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_B(
                    op, mA, b_one, self.mma_tiler, tiled_mma
                )
        elif cutlass.const_expr(self.ns):
            tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
                op, mA, a_one, self.mma_tiler, tiled_mma
            )
            tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_B(
                op, mW, b_one, self.mma_tiler, tiled_mma
            )
        else:
            tma_w, tma_w_t = cute.nvgpu.make_tiled_tma_atom_A(
                op, mW, a_one, self.mma_tiler, tiled_mma
            )
            tma_x, tma_x_t = cute.nvgpu.make_tiled_tma_atom_B(
                op, mA, b_one, self.mma_tiler, tiled_mma
            )
        a2_layout = None
        b2_layout = None
        tma_w2 = None
        tma_w2_t = None
        if cutlass.const_expr(self.has_tail):
            a2_layout = sm100_utils.make_smem_layout_a(
                tiled_mma, self.tail_tiler, cutlass.BFloat16, self.ts * self.nsub
            )
            b2_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.tail_tiler, cutlass.BFloat16, self.ts
            )
            a2_one = cute.slice_(a2_layout, (None, None, None, 0))
            tma_w2, tma_w2_t = cute.nvgpu.make_tiled_tma_atom_A(
                op, mW2, a2_one, self.tail_tiler, tiled_mma
            )
        M = mA.shape[0]
        N = mW.shape[0]
        tiles_n = N // (128 * self.nsub)
        tiles_m = (M + self.bma - 1) // self.bma
        T = tiles_n * tiles_m
        if cutlass.const_expr(self.S > 1 and not self.ws):
            self.kernel(
                tiled_mma,
                tma_w,
                tma_w_t,
                tma_x,
                tma_x_t,
                tma_w2,
                tma_w2_t,
                mA2,
                mGq,
                mGk,
                mY,
                a_layout,
                b_layout,
                a2_layout,
                b2_layout,
                hq,
                eps,
                tiles_m,
                mDbg,
                mWS,
                clv,
                mA,
                mW,
                mS,
            ).launch(
                grid=(T * self.S, 1, 1),
                block=(THREADS, 1, 1),
                cluster=(self.S, 1, 1),
                stream=stream,
                use_pdl=self.lp,
            )
        elif cutlass.const_expr(self.pers):
            self.kernel(
                tiled_mma,
                tma_w,
                tma_w_t,
                tma_x,
                tma_x_t,
                tma_w2,
                tma_w2_t,
                mA2,
                mGq,
                mGk,
                mY,
                a_layout,
                b_layout,
                a2_layout,
                b2_layout,
                hq,
                eps,
                tiles_m,
                mDbg,
                mWS,
                clv,
                mA,
                mW,
                mS,
            ).launch(
                grid=(cutlass.min(T, self.nsm), 1, 1),
                block=(THREADS, 1, 1),
                stream=stream,
                use_pdl=self.lp,
            )
        else:
            self.kernel(
                tiled_mma,
                tma_w,
                tma_w_t,
                tma_x,
                tma_x_t,
                tma_w2,
                tma_w2_t,
                mA2,
                mGq,
                mGk,
                mY,
                a_layout,
                b_layout,
                a2_layout,
                b2_layout,
                hq,
                eps,
                tiles_m,
                mDbg,
                mWS,
                clv,
                mA,
                mW,
                mS,
            ).launch(
                grid=(T * self.S, 1, 1),
                block=(THREADS, 1, 1),
                stream=stream,
                use_pdl=self.lp,
            )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_w: cute.CopyAtom,
        mW_t: cute.Tensor,
        tma_x: cute.CopyAtom,
        mX_t: cute.Tensor,
        tma_w2: cute.CopyAtom | None,
        mW2_t: cute.Tensor | None,
        mA2: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mY: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        a2_layout: cute.ComposedLayout | None,
        b2_layout: cute.ComposedLayout | None,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        tiles_m: cutlass.Int32,
        mDbg: cute.Tensor,
        mWS: cute.Tensor,
        clv: cute.Layout,
        mAg: cute.Tensor,
        mWg: cute.Tensor,
        mS: cute.Tensor,
    ):
        BMA = self.bma
        NSUB = self.nsub
        S = self.S
        STAGES = self.stages
        EARLY = self.early
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gq, gk = self.alloc_gains()
        t = bidx // S
        split = bidx - t * S
        m_tile = t % tiles_m
        n_tile = t // tiles_m
        _mc_rank = 0
        M = mX_t.shape[0]
        K = mX_t.shape[1]
        KB = (K + self.bk - 1) // self.bk
        nk = (KB - split + S - 1) // S
        ntail = 0
        if cutlass.const_expr(self.has_tail):
            TB = (mA2.shape[1] + TBK - 1) // TBK
            ntail = (TB - split + S - 1) // S
        if warp_idx == TMA_WARP:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
            if cutlass.const_expr(self.has_tail):
                cpasync.prefetch_descriptor(tma_w2)

        @cute.struct
        class Storage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 4]
            tail_full: cute.struct.MemRange[cutlass.Int64, 4]
            tail_empty: cute.struct.MemRange[cutlass.Int64, 4]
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
        p_ptr = cute.recast_ptr(region, dtype=cutlass.Float32)
        if cutlass.const_expr(self.pers):
            p_region = smem.allocate(self.p_bytes, byte_alignment=1024)
            p_ptr = cute.recast_ptr(p_region, dtype=cutlass.Float32)
        sA2 = None
        sB2 = None
        b2_raw = None
        if cutlass.const_expr(self.has_tail):
            a2_bytes = cute.cosize(a2_layout.outer) * 2
            b2_bytes = cute.cosize(b2_layout.outer) * 2
            region2 = smem.allocate(a2_bytes + b2_bytes, byte_alignment=1024)
            sA2 = cute.make_tensor(
                cute.recast_ptr(region2, a2_layout.inner, dtype=cutlass.BFloat16), a2_layout.outer
            )
            b2_raw = cute.recast_ptr(region2 + a2_bytes, dtype=cutlass.BFloat16)
            sB2 = cute.make_tensor(
                cute.recast_ptr(region2 + a2_bytes, b2_layout.inner, dtype=cutlass.BFloat16),
                b2_layout.outer,
            )
        full_bar = storage.ab_mbar.data_ptr()
        empty_bar = storage.ab_mbar.data_ptr() + STAGES
        if cutlass.const_expr(EARLY > 0):
            if cutlass.const_expr(self.te):
                if warp_idx == 0:
                    if tidx < STAGES:
                        cute.arch.mbarrier_init(full_bar + tidx, 1)
                        cute.arch.mbarrier_init(empty_bar + tidx, 1)
                cute.arch.mbarrier_init_fence()
                cute.arch.sync_threads()
                gW_early = cute.local_tile(
                    mW_t, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None)
                )
                thr_mma_early = tiled_mma.get_slice(0)
                tCgW_early = thr_mma_early.partition_A(gW_early)
                tWsW_early, tWgW_early = cpasync.tma_partition(
                    tma_w,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgW_early, 0, 3),
                )
                if warp_idx == TMA_WARP:
                    a_base_early = n_tile * NSUB
                    if cutlass.const_expr(self.ns):
                        a_base_early = m_tile
                    for i in cutlass.range_constexpr(EARLY):
                        if i < nk:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full_bar + i, self.stage_bytes
                                )
                            kb = split + i * S
                            if cutlass.const_expr(self.rot != 0):
                                kb = split + ((i + n_tile * self.rot + m_tile * 3) % nk) * S
                            for j in cutlass.range_constexpr(NSUB):
                                cute.copy(
                                    tma_w,
                                    tWgW_early[(None, a_base_early + j, kb)],
                                    tWsW_early[(None, i * NSUB + j)],
                                    tma_bar_ptr=full_bar + i,
                                )
            elif warp_idx < EPI_WARPS:
                sA_raw = cute.recast_ptr(region, dtype=cutlass.BFloat16)
                sB_raw = cute.recast_ptr(region + a_bytes, dtype=cutlass.BFloat16)
                Kg = mWg.shape[1]
                Mg = mAg.shape[0]
                NT = 32 * EPI_WARPS
                if cutlass.const_expr(self.lp):
                    for i in cutlass.range_constexpr(EARLY):
                        if i < nk:
                            kb = split + i * S
                            if cutlass.const_expr(self.rot != 0):
                                kb = split + ((i + n_tile * self.rot + m_tile * 3) % nk) * S
                            k0 = kb * 64
                            for j in cutlass.range_constexpr(NSUB):
                                for q in cutlass.range_constexpr((128 * 8) // NT):
                                    c = tidx + q * NT
                                    row = c // 8
                                    kc = c % 8
                                    if cutlass.const_expr(self.hp):
                                        tt = n_tile
                                        grow = (
                                            (row % 64)
                                            + 128 * (row // 64)
                                            + 64 * (tt % 2)
                                            + 256 * (tt // 2)
                                        )
                                    else:
                                        grow = (n_tile * NSUB + j) * 128 + row
                                    goff = cute.assume(grow * Kg + k0 + kc * 8, divby=8)
                                    soff = cute.assume(
                                        (i * NSUB + j) * 8192 + row * 64 + ((kc ^ (row % 8)) * 8),
                                        divby=8,
                                    )
                                    wdst = sA_raw
                                    if cutlass.const_expr(self.ns):
                                        wdst = sB_raw
                                    prims.cp_async_shared_global(
                                        wdst + soff, mWg.iterator + goff, 16, _LCM.CG
                                    )
                    cute.arch.griddepcontrol_wait()
                    for i in cutlass.range_constexpr(EARLY):
                        if i < nk:
                            kb = split + i * S
                            if cutlass.const_expr(self.rot != 0):
                                kb = split + ((i + n_tile * self.rot + m_tile * 3) % nk) * S
                            k0 = kb * 64
                            NCX = BMA * 8
                            for q in cutlass.range_constexpr((NCX + NT - 1) // NT):
                                c = tidx + q * NT
                                if cutlass.const_expr(True):
                                    row = c // 8
                                    kc = c % 8
                                    m = m_tile * BMA + row
                                    cpz = cutlass.Int32(16)
                                    mm = m
                                    if m >= Mg:
                                        cpz = cutlass.Int32(0)
                                        mm = Mg - 1
                                    goff = cute.assume(mm * Kg + k0 + kc * 8, divby=8)
                                    soff = cute.assume(
                                        i * (BMA * 64) + row * 64 + ((kc ^ (row % 8)) * 8), divby=8
                                    )
                                    xdst = sB_raw
                                    if cutlass.const_expr(self.ns):
                                        xdst = sA_raw
                                    prims.cp_async_shared_global(
                                        xdst + soff, mAg.iterator + goff, 16, _LCM.CG, cp_size=cpz
                                    )
                        cute.arch.cp_async_commit_group()
                else:
                    for i in cutlass.range_constexpr(EARLY):
                        if i < nk:
                            kb = split + i * S
                            if cutlass.const_expr(self.rot != 0):
                                kb = split + ((i + n_tile * self.rot + m_tile * 3) % nk) * S
                            k0 = kb * 64
                            for j in cutlass.range_constexpr(NSUB):
                                for q in cutlass.range_constexpr((128 * 8) // NT):
                                    c = tidx + q * NT
                                    row = c // 8
                                    kc = c % 8
                                    if cutlass.const_expr(self.hp):
                                        tt = n_tile
                                        grow = (
                                            (row % 64)
                                            + 128 * (row // 64)
                                            + 64 * (tt % 2)
                                            + 256 * (tt // 2)
                                        )
                                    else:
                                        grow = (n_tile * NSUB + j) * 128 + row
                                    goff = cute.assume(grow * Kg + k0 + kc * 8, divby=8)
                                    soff = cute.assume(
                                        (i * NSUB + j) * 8192 + row * 64 + ((kc ^ (row % 8)) * 8),
                                        divby=8,
                                    )
                                    wdst = sA_raw
                                    if cutlass.const_expr(self.ns):
                                        wdst = sB_raw
                                    prims.cp_async_shared_global(
                                        wdst + soff, mWg.iterator + goff, 16, _LCM.CG
                                    )
                            NCX = BMA * 8
                            for q in cutlass.range_constexpr((NCX + NT - 1) // NT):
                                c = tidx + q * NT
                                if cutlass.const_expr(True):
                                    row = c // 8
                                    kc = c % 8
                                    m = m_tile * BMA + row
                                    cpz = cutlass.Int32(16)
                                    mm = m
                                    if m >= Mg:
                                        cpz = cutlass.Int32(0)
                                        mm = Mg - 1
                                    goff = cute.assume(mm * Kg + k0 + kc * 8, divby=8)
                                    soff = cute.assume(
                                        i * (BMA * 64) + row * 64 + ((kc ^ (row % 8)) * 8), divby=8
                                    )
                                    xdst = sB_raw
                                    if cutlass.const_expr(self.ns):
                                        xdst = sA_raw
                                    prims.cp_async_shared_global(
                                        xdst + soff, mAg.iterator + goff, 16, _LCM.CG, cp_size=cpz
                                    )
                        cute.arch.cp_async_commit_group()
        ab_producer = None
        ab_consumer = None
        if cutlass.const_expr(EARLY > 0):
            if cutlass.const_expr(not self.te) and warp_idx == 0:
                if tidx < STAGES:
                    cute.arch.mbarrier_init(full_bar + tidx, 1)
                    cute.arch.mbarrier_init(empty_bar + tidx, 1)
        else:
            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_mbar.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                tx_count=self.stage_bytes,
                defer_sync=True,
            ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_st,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * EPI_WARPS),
            defer_sync=True,
        ).make_participants()
        tail_full = storage.tail_full.data_ptr()
        tail_empty = storage.tail_empty.data_ptr()
        if cutlass.const_expr(self.has_tail):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for s in cutlass.range_constexpr(self.ts):
                        cute.arch.mbarrier_init(tail_full + s, 1 + 32 * EPI_WARPS)
                        cute.arch.mbarrier_init(tail_empty + s, 1)
        cute.arch.mbarrier_init_fence()
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * (EPI_WARPS + 1))
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            num_allocated_columns=self.tmem_cols,
        )
        cute.arch.sync_threads()
        gW = cute.local_tile(mW_t, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
        gX = cute.local_tile(mX_t, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
        thr_mma = tiled_mma.get_slice(0)
        tCgW = thr_mma.partition_A(gW)
        tCgX = thr_mma.partition_B(gX)
        tWsW, tWgW = cpasync.tma_partition(
            tma_w, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgW, 0, 3)
        )
        b_mask = None
        tXsX, tXgX = cpasync.tma_partition(
            tma_x, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgX, 0, 3)
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, NSUB * self.acc_st))
        tW2sW2 = None
        tW2gW2 = None
        tCrA2 = None
        tCrB2 = None
        if cutlass.const_expr(self.has_tail):
            gW2 = cute.local_tile(
                mW2_t, cute.slice_(self.tail_tiler, (None, 0, None)), (None, None)
            )
            tCgW2 = thr_mma.partition_A(gW2)
            tW2sW2, tW2gW2 = cpasync.tma_partition(
                tma_w2,
                0,
                cute.make_layout(1),
                cute.group_modes(sA2, 0, 3),
                cute.group_modes(tCgW2, 0, 3),
            )
            tCrA2 = tiled_mma.make_fragment_A(sA2)
            tCrB2 = tiled_mma.make_fragment_B(sB2)
        if warp_idx <= MMA_WARP:
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
        if cutlass.const_expr(self.lp):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.pers):
            self.persistent_roles(
                warp_idx,
                tidx,
                bidx,
                tiled_mma,
                tma_w,
                tWgW,
                tWsW,
                tma_x,
                tXgX,
                tXsX,
                tCrA,
                tCrB,
                tCtAcc_fake,
                ab_producer,
                ab_consumer,
                acc_producer,
                acc_consumer,
                tmem,
                p_ptr,
                mY,
                M,
                tiles_m,
                mW_t.shape[0],
                gq,
                gk,
                hq,
                eps,
                mWS,
                mGq,
                mGk,
                mS,
            )
        else:
            if warp_idx == TMA_WARP:
                a_base = n_tile * NSUB
                b_t = m_tile
                if cutlass.const_expr(self.ns):
                    a_base = m_tile
                    b_t = n_tile
                if cutlass.const_expr(EARLY > 0):
                    if cutlass.const_expr(self.te):
                        for i in cutlass.range_constexpr(EARLY):
                            if i < nk:
                                kb = split + i * S
                                if cutlass.const_expr(self.rot != 0):
                                    kb = split + ((i + n_tile * self.rot + m_tile * 3) % nk) * S
                                cute.copy(
                                    tma_x,
                                    tXgX[(None, b_t, kb)],
                                    tXsX[(None, i)],
                                    tma_bar_ptr=full_bar + i,
                                )
                    n_tma = nk - EARLY
                    if n_tma < 0:
                        n_tma = 0
                    for ii in cutlass.range(n_tma, unroll=1):
                        i = ii + EARLY
                        slot = i % STAGES
                        u = i // STAGES
                        if u > 0:
                            cute.arch.mbarrier_wait(empty_bar + slot, (u - 1) & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full_bar + slot, self.stage_bytes
                            )
                        kb = split + i * S
                        if cutlass.const_expr(self.rot != 0):
                            kb = split + ((i + n_tile * self.rot + m_tile * 3) % nk) * S
                        for j in cutlass.range_constexpr(NSUB):
                            cute.copy(
                                tma_w,
                                tWgW[(None, a_base + j, kb)],
                                tWsW[(None, slot * NSUB + j)],
                                tma_bar_ptr=full_bar + slot,
                            )
                        cute.copy(
                            tma_x,
                            tXgX[(None, b_t, kb)],
                            tXsX[(None, slot)],
                            tma_bar_ptr=full_bar + slot,
                        )
                else:
                    for i in cutlass.range(nk, unroll=1):
                        h = ab_producer.acquire_and_advance()
                        kb = split + i * S
                        if cutlass.const_expr(self.rot != 0):
                            ii = (i + n_tile * self.rot + m_tile * 3) % nk
                            kb = split + ii * S
                        for j in cutlass.range_constexpr(NSUB):
                            cute.copy(
                                tma_w,
                                tWgW[(None, a_base + j, kb)],
                                tWsW[(None, h.index * NSUB + j)],
                                tma_bar_ptr=h.barrier,
                            )
                        cute.copy(
                            tma_x,
                            tXgX[(None, b_t, kb)],
                            tXsX[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=b_mask,
                        )
                if cutlass.const_expr(self.has_tail):
                    for i in cutlass.range(ntail, unroll=1):
                        s = i % self.ts
                        if i >= self.ts:
                            cute.arch.mbarrier_wait(tail_empty + s, ((i // self.ts) - 1) & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                tail_full + s, NSUB * self.tw_stage_bytes
                            )
                        jb = split + i * S
                        for j in cutlass.range_constexpr(NSUB):
                            cute.copy(
                                tma_w2,
                                tW2gW2[(None, n_tile * NSUB + j, jb)],
                                tW2sW2[(None, s * NSUB + j)],
                                tma_bar_ptr=tail_full + s,
                            )
            if warp_idx == MMA_WARP:
                tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
                tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                acc_h = acc_producer.acquire_and_advance()
                if cutlass.const_expr(EARLY > 0):
                    for i in cutlass.range(nk, unroll=1):
                        slot = i % STAGES
                        u = i // STAGES
                        cute.arch.mbarrier_wait(full_bar + slot, u & 1)
                        if cutlass.const_expr(self.mode in (9, 10)):
                            if i == 0:
                                if tidx == 32 * MMA_WARP:
                                    mDbg[bidx, 1] = cute.arch.clock64()
                        for j in cutlass.range_constexpr(NSUB):
                            acc = tCtAcc[(None, None, None, j)]
                            for kk in cutlass.range_constexpr(self.bk // 16):
                                if cutlass.const_expr(kk == 0):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, i != 0)
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA[(None, None, kk, slot * NSUB + j)],
                                    tCrB[(None, None, kk, slot)],
                                    acc,
                                )
                        with cute.arch.elect_one():
                            tcgen05.commit(empty_bar + slot)
                else:
                    for i in cutlass.range(nk, unroll=1):
                        h = ab_consumer.wait_and_advance()
                        if cutlass.const_expr(self.mode in (9, 10)):
                            if i == 0:
                                if tidx == 32 * MMA_WARP:
                                    mDbg[bidx, 1] = cute.arch.clock64()
                        for j in cutlass.range_constexpr(NSUB):
                            acc = tCtAcc[(None, None, None, j)]
                            for kk in cutlass.range_constexpr(self.bk // 16):
                                if cutlass.const_expr(kk == 0):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, i != 0)
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA[(None, None, kk, h.index * NSUB + j)],
                                    tCrB[(None, None, kk, h.index)],
                                    acc,
                                )
                        h.release()
                if cutlass.const_expr(self.has_tail):
                    for i in cutlass.range(ntail, unroll=1):
                        s = i % self.ts
                        cute.arch.mbarrier_wait(tail_full + s, (i // self.ts) & 1)
                        for j in cutlass.range_constexpr(NSUB):
                            acc = tCtAcc[(None, None, None, j)]
                            for kk in cutlass.range_constexpr(TBK // 16):
                                if cutlass.const_expr(kk == 0):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, (nk + i) != 0)
                                else:
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA2[(None, None, kk, s * NSUB + j)],
                                    tCrB2[(None, None, kk, s)],
                                    acc,
                                )
                        with cute.arch.elect_one():
                            tcgen05.commit(tail_empty + s)
                if cutlass.const_expr(self.mode in (9, 10)):
                    if tidx == 32 * MMA_WARP:
                        mDbg[bidx, 2] = cute.arch.clock64()
                acc_h.commit()
            if warp_idx < EPI_WARPS:
                if cutlass.const_expr(EARLY > 0 and not self.te):
                    bar_ld = pipeline.NamedBarrier(barrier_id=5, num_threads=32 * EPI_WARPS)
                    for i in cutlass.range_constexpr(EARLY):
                        cute.arch.cp_async_wait_group(EARLY - 1 - i)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        bar_ld.arrive_and_wait()
                        if i < nk:
                            if tidx == 0:
                                cute.arch.mbarrier_arrive(full_bar + i)
                if cutlass.const_expr(self.ns and self.variant == V_GU):
                    self.epi_ns_gu(
                        warp_idx, tidx, tmem, tCtAcc_fake, acc_consumer, p_ptr, mY, m_tile, n_tile
                    )
                elif cutlass.const_expr(self.ns):
                    self.epi_ns(
                        warp_idx,
                        tidx,
                        tmem,
                        tCtAcc_fake,
                        acc_consumer,
                        p_ptr,
                        mGq,
                        mGk,
                        mY,
                        m_tile,
                        n_tile,
                        hq,
                        eps,
                    )
                else:
                    self.fill_gains(gq, gk, mGq, mGk, tidx)
                    tmem_ptr_e = tmem.retrieve_ptr(cutlass.Float32)
                    tAcc = cute.make_tensor(tmem_ptr_e, tCtAcc_fake.layout)
                    if cutlass.const_expr(self.has_tail):
                        self.convert_tail(
                            mA2, b2_raw, tail_full, tail_empty, ntail, split, m_tile, M, tidx
                        )
                    if cutlass.const_expr(self.zd):
                        self.zero_dead(mY, M, m_tile, n_tile, split, hq, tidx)
                    acc_consumer.wait_and_advance()
                    if cutlass.const_expr(self.mode in (9, 10)):
                        if tidx == 0:
                            mDbg[bidx, 3] = cute.arch.clock64()
                    copy_atom = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32
                    )
                    t128 = tidx % 128
                    hf = warp_idx // 4
                    NC = BMA // 32
                    HC = (NC + 1) // 2
                    cidx = cute.make_identity_tensor((128, BMA))
                    cepi = cute.flat_divide(cidx, (128, 32))
                    for j in cutlass.range_constexpr(NSUB):
                        tAcc_j = tAcc[((None, None), 0, 0, j)]
                        epi = cute.flat_divide(tAcc_j, (128, 32))
                        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                        thr_t2r = tiled_t2r.get_slice(t128)
                        tTR_t = thr_t2r.partition_S(epi)
                        tTR_c = thr_t2r.partition_D(cepi)
                        crd_t = tTR_c[(None, None, None, 0, 0)]
                        r_acc = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
                        for c in cutlass.range_constexpr(HC):
                            cc = hf * HC + c
                            if cc < NC:
                                cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, cc)], r_acc)
                                for e in cutlass.range_constexpr(cute.size(r_acc)):
                                    crd = crd_t[e]
                                    p_off = (j * BMA + cc * 32 + crd[1]) * 128 + crd[0]
                                    pt = cute.make_tensor(p_ptr + p_off, cute.make_layout(1))
                                    pt[0] = r_acc[e]
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.mode in (9, 10)):
                        if tidx == 0:
                            mDbg[bidx, 4] = cute.arch.clock64()
            if cutlass.const_expr(S > 1 and not self.ws):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            if warp_idx < EPI_WARPS:
                if cutlass.const_expr(not self.ns):
                    if cutlass.const_expr(S == 1 or self.ws):
                        pipeline.NamedBarrier(
                            barrier_id=2, num_threads=32 * EPI_WARPS
                        ).arrive_and_wait()
                    tmem_ptr_f = tmem.retrieve_ptr(cutlass.Float32)
                    tmem.relinquish_alloc_permit()
                    tmem.free(tmem_ptr_f, num_columns=self.tmem_cols)
                    self.epi_rows(
                        p_ptr, mY, M, m_tile, n_tile, split, tidx, gq, gk, hq, eps, mWS, mS
                    )
                    if cutlass.const_expr(self.mode in (9, 10)):
                        if tidx == 0:
                            mDbg[bidx, 6] = cute.arch.clock64()
        if cutlass.const_expr(S > 1 and not self.ws):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

    @cute.jit
    def persistent_roles(
        self,
        warp_idx,
        tidx,
        bidx,
        tiled_mma,
        tma_w,
        tWgW,
        tWsW,
        tma_x,
        tXgX,
        tXsX,
        tCrA,
        tCrB,
        tCtAcc_fake,
        ab_producer,
        ab_consumer,
        acc_producer,
        acc_consumer,
        tmem,
        p_ptr,
        mY,
        M,
        tiles_m,
        N,
        gq,
        gk,
        hq,
        eps,
        mWS,
        mGq,
        mGk,
        mS,
    ):
        BMA = self.bma
        NSUB = self.nsub
        T = (N // (128 * NSUB)) * tiles_m
        nctas = cutlass.min(T, self.nsm)
        n_my = (T - bidx + nctas - 1) // nctas
        KB = cute.size(tXgX, mode=[2])
        if warp_idx == TMA_WARP:
            for it in cutlass.range(n_my, unroll=1):
                tt = bidx + it * nctas
                mt = tt % tiles_m
                nt = tt // tiles_m
                for kb in cutlass.range(KB, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    for j in cutlass.range_constexpr(NSUB):
                        cute.copy(
                            tma_w,
                            tWgW[(None, nt * NSUB + j, kb)],
                            tWsW[(None, h.index * NSUB + j)],
                            tma_bar_ptr=h.barrier,
                        )
                    cute.copy(
                        tma_x, tXgX[(None, mt, kb)], tXsX[(None, h.index)], tma_bar_ptr=h.barrier
                    )
        if warp_idx == MMA_WARP:
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            for it in cutlass.range(n_my, unroll=1):
                acc_h = acc_producer.acquire_and_advance()
                for kb in cutlass.range(KB, unroll=1):
                    h = ab_consumer.wait_and_advance()
                    for j in cutlass.range_constexpr(NSUB):
                        acc = tCtAcc[(None, None, None, acc_h.index * NSUB + j)]
                        for kk in cutlass.range_constexpr(self.bk // 16):
                            if cutlass.const_expr(kk == 0):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, kk, h.index * NSUB + j)],
                                tCrB[(None, None, kk, h.index)],
                                acc,
                            )
                    h.release()
                acc_h.commit()
        if warp_idx < EPI_WARPS:
            self.fill_gains(gq, gk, mGq, mGk, tidx)
            tmem_ptr_e = tmem.retrieve_ptr(cutlass.Float32)
            tAcc = cute.make_tensor(tmem_ptr_e, tCtAcc_fake.layout)
            copy_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32
            )
            t128 = tidx % 128
            hf = warp_idx // 4
            HC = BMA // 64
            cidx = cute.make_identity_tensor((128, BMA))
            cepi = cute.flat_divide(cidx, (128, 32))
            bar_free = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS)
            bar_ready = pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS)
            for it in cutlass.range(n_my, unroll=1):
                tt = bidx + it * nctas
                mt = tt % tiles_m
                nt = tt // tiles_m
                acc_c = acc_consumer.wait_and_advance()
                bar_free.arrive_and_wait()
                for j in cutlass.range_constexpr(NSUB):
                    tAcc_j = tAcc[((None, None), 0, 0, acc_c.index * NSUB + j)]
                    epi = cute.flat_divide(tAcc_j, (128, 32))
                    tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(t128)
                    tTR_t = thr_t2r.partition_S(epi)
                    tTR_c = thr_t2r.partition_D(cepi)
                    crd_t = tTR_c[(None, None, None, 0, 0)]
                    r_acc = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
                    for c in cutlass.range_constexpr(HC):
                        cc = hf * HC + c
                        cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, cc)], r_acc)
                        for e in cutlass.range_constexpr(cute.size(r_acc)):
                            crd = crd_t[e]
                            p_off = (j * BMA + cc * 32 + crd[1]) * 128 + crd[0]
                            pt = cute.make_tensor(p_ptr + p_off, cute.make_layout(1))
                            pt[0] = r_acc[e]
                cute.arch.fence_view_async_tmem_load()
                acc_c.release()
                bar_ready.arrive_and_wait()
                self.epi_rows(p_ptr, mY, M, mt, nt, 0, tidx, gq, gk, hq, eps, mWS, mS)
            pipeline.NamedBarrier(barrier_id=4, num_threads=32 * EPI_WARPS).arrive_and_wait()
            tmem_ptr_f = tmem.retrieve_ptr(cutlass.Float32)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr_f, num_columns=self.tmem_cols)

    @cute.jit
    def convert_tail(self, mA2, b2_raw, tail_full, tail_empty, ntail, split, m_tile, M, tidx):
        BMA = self.bma
        K2 = mA2.shape[1]
        for i in cutlass.range(ntail, unroll=1):
            s = i % self.ts
            if i >= self.ts:
                cute.arch.mbarrier_wait(tail_empty + s, ((i // self.ts) - 1) & 1)
            k0 = (split + i * self.S) * TBK
            for it in cutlass.range_constexpr(BMA * 8 // (32 * EPI_WARPS)):
                c = tidx + it * (32 * EPI_WARPS)
                row = c // 8
                kc = c % 8
                m = m_tile * BMA + row
                k = k0 + kc * 8
                vals = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)
                vals.fill(0.0)
                if (m < M) & (k < K2):
                    src = cute.make_tensor(
                        mA2.iterator + cute.assume(m * K2 + k, divby=8),
                        cute.make_layout(8),
                    )
                    cute.autovec_copy(src, vals)
                vb = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                vb.store(vals.load().to(cutlass.BFloat16))
                off = s * (BMA * TBK) + row * TBK + ((kc ^ (row % 8)) * 8)
                dst = cute.make_tensor(b2_raw + cute.assume(off, divby=8), cute.make_layout(8))
                cute.autovec_copy(vb, dst)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(tail_full + s)

    @cute.jit
    def alloc_gains(self):
        NV = 128 // (4 * self.G)
        gq = cute.make_rmem_tensor(cute.make_layout(4 * NV), cutlass.Float32)
        gk = cute.make_rmem_tensor(cute.make_layout(4 * NV), cutlass.Float32)
        return gq, gk

    @cute.jit
    def fill_gains(self, gq, gk, mGq, mGk, tidx):
        G = self.G
        NV = 128 // (4 * G)
        i = tidx % G
        if cutlass.const_expr(self.variant == V_QKV):
            for v in cutlass.range_constexpr(NV):
                for e in cutlass.range_constexpr(4):
                    gq[v * 4 + e] = mGq[4 * G * v + 4 * i + e]
                    gk[v * 4 + e] = mGk[4 * G * v + 4 * i + e]

    @cute.jit
    def epi_ns(
        self,
        warp_idx,
        tidx,
        tmem,
        tCtAcc_fake,
        acc_consumer,
        p_ptr,
        mGq,
        mGk,
        mY,
        m_tile,
        n_tile,
        hq,
        eps,
    ):
        t128 = tidx % 128
        hf = warp_idx // 4
        col0 = n_tile * 128
        qd = hq * DH
        is_q = col0 < qd
        is_k = (col0 >= qd + self.gw) & (col0 < 2 * qd + self.gw)
        norm = is_q | is_k
        g = cute.make_rmem_tensor(cute.make_layout(64), cutlass.Float32)
        cute.autovec_copy(
            cute.make_tensor(mGk.iterator + cute.assume(64 * hf, divby=64), cute.make_layout(64)), g
        )
        if is_q:
            cute.autovec_copy(
                cute.make_tensor(
                    mGq.iterator + cute.assume(64 * hf, divby=64), cute.make_layout(64)
                ),
                g,
            )
        tAcc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), tCtAcc_fake.layout)
        acc_consumer.wait_and_advance()
        copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)
        epi = cute.flat_divide(tAcc[((None, None), 0, 0, 0)], (128, 32))
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(t128)
        tTR_t = thr_t2r.partition_S(epi)
        tTR_c = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 32))
        )
        crd_t = tTR_c[(None, None, None, 0, 0)]
        v = cute.make_rmem_tensor(cute.make_layout((8, 8)), cutlass.Float32)
        for c in cutlass.range_constexpr(2):
            r_acc = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
            cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, 2 * hf + c)], r_acc)
            for e in cutlass.range_constexpr(32):
                v[(c * 32 + e) % 8, (c * 32 + e) // 8] = r_acc[e]
        cute.arch.fence_view_async_tmem_load()
        ssb = p_ptr + 8192
        if norm:
            s0 = v[0, 0] * v[0, 0]
            s1 = v[1, 0] * v[1, 0]
            s2 = v[2, 0] * v[2, 0]
            s3 = v[3, 0] * v[3, 0]
            for q in cutlass.range_constexpr(8):
                for e in cutlass.range_constexpr(0, 8, 4):
                    if cutlass.const_expr(q > 0 or e > 0):
                        s0 = s0 + v[e, q] * v[e, q]
                        s1 = s1 + v[e + 1, q] * v[e + 1, q]
                        s2 = s2 + v[e + 2, q] * v[e + 2, q]
                        s3 = s3 + v[e + 3, q] * v[e + 3, q]
            pt = cute.make_tensor(ssb + hf * 128 + t128, cute.make_layout(1))
            pt[0] = (s0 + s1) + (s2 + s3)
        pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS).arrive_and_wait()
        tmem_ptr_f = tmem.retrieve_ptr(cutlass.Float32)
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr_f, num_columns=self.tmem_cols)
        if norm:
            p0 = cute.make_tensor(ssb + t128, cute.make_layout(1))
            p1 = cute.make_tensor(ssb + 128 + t128, cute.make_layout(1))
            rn = cute.math.rsqrt((p0[0] + p1[0]) * (1.0 / DH) + eps, fastmath=True)
            for q in cutlass.range_constexpr(8):
                for e in cutlass.range_constexpr(8):
                    v[e, q] = (v[e, q] * rn) * g[q * 8 + e]
        vb = cute.make_rmem_tensor(cute.make_layout((8, 8)), cutlass.BFloat16)
        vb.store(v.load().to(cutlass.BFloat16))
        stg = cute.recast_ptr(p_ptr, dtype=cutlass.BFloat16)
        for q in cutlass.range_constexpr(8):
            off = hf * (128 * 64) + t128 * 64 + ((t128 % 8) ^ q) * 8
            dst = cute.make_tensor(stg + cute.assume(off, divby=8), cute.make_layout(8))
            cute.autovec_copy(vb[(None, q)], dst)
        pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS).arrive_and_wait()
        M = mY.shape[0]
        N = mY.shape[1]
        j = tidx % 16
        hj = j // 8
        qj = j % 8
        for it in cutlass.range_constexpr(8):
            r = warp_idx * 16 + it * 2 + (tidx % 32) // 16
            src = cute.make_tensor(
                stg + cute.assume(hj * (128 * 64) + r * 64 + ((r % 8) ^ qj) * 8, divby=8),
                cute.make_layout(8),
            )
            ob = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            cute.autovec_copy(src, ob)
            m = m_tile * 128 + r
            if m < M:
                gdst = cute.make_tensor(
                    mY.iterator + cute.assume(m * N + n_tile * 128 + j * 8, divby=8),
                    cute.make_layout(8),
                )
                cute.autovec_copy(ob, gdst)

    @cute.jit
    def epi_ns_gu(self, warp_idx, tidx, tmem, tCtAcc_fake, acc_consumer, p_ptr, mY, m_tile, n_tile):
        t128 = tidx % 128
        hf = warp_idx // 4
        tAcc = cute.make_tensor(tmem.retrieve_ptr(cutlass.Float32), tCtAcc_fake.layout)
        acc_consumer.wait_and_advance()
        copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32)
        epi = cute.flat_divide(tAcc[((None, None), 0, 0, 0)], (128, 32))
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, epi[(None, None, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(t128)
        tTR_t = thr_t2r.partition_S(epi)
        tTR_c = thr_t2r.partition_D(
            cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 32))
        )
        crd_t = tTR_c[(None, None, None, 0, 0)]
        rg = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
        ru = cute.make_rmem_tensor(crd_t.shape, cutlass.Float32)
        cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, hf)], rg)
        cute.copy(tiled_t2r, tTR_t[(None, None, None, 0, 2 + hf)], ru)
        cute.arch.fence_view_async_tmem_load()
        pipeline.NamedBarrier(barrier_id=2, num_threads=32 * EPI_WARPS).arrive_and_wait()
        tmem_ptr_f = tmem.retrieve_ptr(cutlass.Float32)
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr_f, num_columns=self.tmem_cols)
        o = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.Float32)
        for e in cutlass.range_constexpr(32):
            gt = rg[e]
            den = 1.0 + cute.math.exp(-gt, fastmath=True)
            o[e % 8, e // 8] = gt * cute.arch.rcp_approx(den) * ru[e]
        ob = cute.make_rmem_tensor(cute.make_layout((8, 4)), cutlass.BFloat16)
        ob.store(o.load().to(cutlass.BFloat16))
        stg = cute.recast_ptr(p_ptr, dtype=cutlass.BFloat16)
        for q in cutlass.range_constexpr(4):
            off = t128 * 64 + ((t128 % 8) ^ (4 * hf + q)) * 8
            dst = cute.make_tensor(stg + cute.assume(off, divby=8), cute.make_layout(8))
            cute.autovec_copy(ob[(None, q)], dst)
        pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS).arrive_and_wait()
        M = mY.shape[0]
        N = mY.shape[1]
        j = tidx % 8
        for it in cutlass.range_constexpr(4):
            r = warp_idx * 16 + it * 4 + (tidx % 32) // 8
            src = cute.make_tensor(
                stg + cute.assume(r * 64 + ((r % 8) ^ j) * 8, divby=8), cute.make_layout(8)
            )
            ov = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            cute.autovec_copy(src, ov)
            m = m_tile * 128 + r
            if m < M:
                gdst = cute.make_tensor(
                    mY.iterator + cute.assume(m * N + n_tile * 64 + j * 8, divby=8),
                    cute.make_layout(8),
                )
                cute.autovec_copy(ov, gdst)

    @cute.jit
    def zero_dead(self, mY, M, m_tile, n_tile, split, hq, tidx):
        """Exact zeros in dead block (n_tile // hq, n_tile % hq) of the scatter layout ([q | 0 | gq | k | 0 | v | 0 | gk], dead blocks at ql, 3 ql + GW, 5 ql + GW, ql = hq DH) for this CTA's rows: 16-byte stores after the PDL wait."""
        ql = hq * DH
        if (n_tile < 3 * hq) & (split == 0):
            seg = n_tile // hq
            col0 = ql + 2 * seg * ql + (n_tile - seg * hq) * 128
            if seg > 0:
                col0 = col0 + self.gw
            N_out = mY.shape[1]
            z8 = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            for e in cutlass.range_constexpr(8):
                z8[e] = cutlass.BFloat16(0.0)
            NCH = self.bma * 16
            for q in cutlass.range_constexpr((NCH + 32 * EPI_WARPS - 1) // (32 * EPI_WARPS)):
                c = tidx + q * (32 * EPI_WARPS)
                m = m_tile * self.bma + c // 16
                if (c < NCH) & (m < M):
                    dst = cute.make_tensor(
                        mY.iterator + cute.assume(m * N_out + col0 + (c % 16) * 8, divby=8),
                        cute.make_layout(8),
                    )
                    cute.autovec_copy(z8, dst)

    @cute.jit
    def epi_rows(self, p_ptr, mY, M, m_tile, n_tile, split, tidx, gq, gk, hq, eps, mWS, mS, rb=0):
        col0 = n_tile * 128
        scol = cutlass.Int32(-1)
        dcol = col0
        if cutlass.const_expr(self.variant == V_QKV and not self.ws):
            qd = hq * DH
            is_q = col0 < qd
            is_k = (col0 >= qd + self.gw) & (col0 < 2 * qd + self.gw)
            gsel = cute.make_rmem_tensor(cute.make_layout(cute.size(gq)), cutlass.Float32)
            gsel.store(gk.load())
            if is_q:
                gsel.store(gq.load())
            if cutlass.const_expr(self.save):
                if is_q:
                    scol = col0
                if is_k:
                    scol = col0 - self.gw
            if cutlass.const_expr(self.scat):
                sh = cutlass.Int32(0)
                if col0 >= qd:
                    sh = qd
                if col0 >= 2 * qd + self.gw:
                    sh = 2 * qd
                if col0 >= 3 * qd + self.gw:
                    sh = 3 * qd
                dcol = col0 + sh
            if is_q | is_k:
                self.epi_passes(
                    p_ptr,
                    mY,
                    M,
                    m_tile,
                    n_tile,
                    split,
                    tidx,
                    gsel,
                    gk,
                    hq,
                    eps,
                    mWS,
                    True,
                    scol,
                    dcol,
                    mS,
                    rb,
                )
            else:
                self.epi_passes(
                    p_ptr,
                    mY,
                    M,
                    m_tile,
                    n_tile,
                    split,
                    tidx,
                    gsel,
                    gk,
                    hq,
                    eps,
                    mWS,
                    False,
                    scol,
                    dcol,
                    mS,
                    rb,
                )
        else:
            self.epi_passes(
                p_ptr,
                mY,
                M,
                m_tile,
                n_tile,
                split,
                tidx,
                gq,
                gk,
                hq,
                eps,
                mWS,
                False,
                scol,
                dcol,
                mS,
                rb,
            )

    @cute.jit
    def epi_passes(
        self,
        p_ptr,
        mY,
        M,
        m_tile,
        n_tile,
        split,
        tidx,
        gq,
        gk,
        hq,
        eps,
        mWS,
        norm,
        scol,
        dcol,
        mS,
        rb=0,
    ):
        BMA = self.bma
        NSUB = self.nsub
        S = self.S
        R = self.R
        G = self.G
        SL = 1 if (S == 1 or self.ws) else S
        band0 = 0 if self.ws else split * R
        NV = 128 // (4 * G)
        RPP = (32 * EPI_WARPS) // G
        PASSES = R // RPP
        N_out = mY.shape[1]
        g = tidx // G
        i = tidx % G
        GP = min(max(1, 16 // (NSUB * NV)), PASSES)
        if cutlass.const_expr(SL > 1):
            GP = min(max(1, 32 // (NSUB * SL * NV)), PASSES)
        for grp in cutlass.range_constexpr((PASSES + GP - 1) // GP):
            NP = min(GP, PASSES - grp * GP)
            vals = cute.make_rmem_tensor(
                cute.make_layout((4, NP * NV * SL * NSUB)), cutlass.Float32
            )
            for pp in cutlass.range_constexpr(NP):
                mloc_l = band0 + (grp * GP + pp) * RPP + g
                for j in cutlass.range_constexpr(NSUB):
                    for s in cutlass.range_constexpr(SL):
                        for v in cutlass.range_constexpr(NV):
                            off = cute.assume((j * BMA + mloc_l) * 128 + 4 * G * v + 4 * i, divby=4)
                            src_ptr = p_ptr + off
                            if cutlass.const_expr(SL > 1):
                                src_ptr = cute.arch.map_dsmem_ptr(p_ptr + off, rb + s)
                            src = cute.make_tensor(src_ptr, cute.make_layout(4))
                            cute.autovec_copy(
                                src, vals[(None, ((pp * NSUB + j) * SL + s) * NV + v)]
                            )
            if cutlass.const_expr(
                self.batch_gate
                and self.variant == V_GU
                and self.hp
                and SL == 1
                and NSUB == 1
                and not self.ws
            ):
                self.epi_gate_rows(
                    vals, NP, band0 + grp * GP * RPP, RPP, g, i, mY, N_out, M, m_tile, n_tile
                )
            else:
                for pp in cutlass.range_constexpr(NP):
                    mloc_r = band0 + (grp * GP + pp) * RPP + g
                    if cutlass.const_expr(self.variant == V_QKV):
                        self.epi_qkv_row(
                            vals,
                            pp,
                            SL,
                            mloc_r,
                            i,
                            mY,
                            N_out,
                            M,
                            m_tile,
                            n_tile,
                            gq,
                            eps,
                            norm,
                            scol,
                            dcol,
                            mS,
                        )
                    else:
                        self.epi_one_row(
                            vals,
                            pp,
                            SL,
                            mloc_r,
                            i,
                            mY,
                            N_out,
                            M,
                            m_tile,
                            n_tile,
                            gq,
                            gk,
                            hq,
                            eps,
                            mS,
                        )

    @cute.jit
    def epi_gate_rows(self, vals, NP, mloc0, RPP, g, i, mY, N_out, M, m_tile, n_tile):
        BMA = self.bma
        G = self.G
        NV = 128 // (4 * G)
        NH = NV // 2
        o = cute.make_rmem_tensor(cute.make_layout((4, NP * NH)), cutlass.Float32)
        for pp in cutlass.range_constexpr(NP):
            for v in cutlass.range_constexpr(NH):
                for e in cutlass.range_constexpr(4):
                    gt = vals[e, pp * NV + v]
                    up = vals[e, pp * NV + NH + v]
                    den = 1.0 + cute.math.exp(-gt, fastmath=True)
                    o[e, pp * NH + v] = gt * cute.arch.rcp_approx(den) * up
        ob = cute.make_rmem_tensor(cute.make_layout((4, NP * NH)), cutlass.BFloat16)
        ob.store(o.load().to(cutlass.BFloat16))
        for pp in cutlass.range_constexpr(NP):
            m = m_tile * BMA + mloc0 + pp * RPP + g
            if m < M:
                for v in cutlass.range_constexpr(NH):
                    dst = cute.make_tensor(
                        mY.iterator
                        + cute.assume(m * N_out + n_tile * 64 + 4 * G * v + 4 * i, divby=4),
                        cute.make_layout(4),
                    )
                    cute.autovec_copy(ob[(None, pp * NH + v)], dst)

    @cute.kernel
    def reduce_kernel(
        self,
        mWS: cute.Tensor,
        mY: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
    ):
        S = self.S
        NSUB = self.nsub
        G = 8
        NV = 4
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        g = tidx // G
        i = tidx % G
        M = mWS.shape[1]
        Nw = mWS.shape[2]
        N_out = mY.shape[1]
        m = bx * 32 + g
        gq = cute.make_rmem_tensor(cute.make_layout(4 * NV), cutlass.Float32)
        gk = cute.make_rmem_tensor(cute.make_layout(4 * NV), cutlass.Float32)
        if cutlass.const_expr(self.variant == V_QKV):
            for v in cutlass.range_constexpr(NV):
                for e in cutlass.range_constexpr(4):
                    gq[v * 4 + e] = mGq[4 * G * v + 4 * i + e]
                    gk[v * 4 + e] = mGk[4 * G * v + 4 * i + e]
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        vals = cute.make_rmem_tensor(cute.make_layout((4, NV * S * NSUB)), cutlass.Float32)
        vals.fill(0.0)
        if m < M:
            for j in cutlass.range_constexpr(NSUB):
                for s in cutlass.range_constexpr(S):
                    for v in cutlass.range_constexpr(NV):
                        woff = (s * M + m) * Nw + (by * NSUB + j) * 128 + 4 * G * v + 4 * i
                        src = cute.make_tensor(
                            mWS.iterator + cute.assume(woff, divby=4), cute.make_layout(4)
                        )
                        cute.autovec_copy(src, vals[(None, (j * S + s) * NV + v)])
        self.epi_one_row(vals, 0, S, m, i, mY, N_out, M, 0, by, gq, gk, hq, eps, mY)

    @cute.jit
    def epi_qkv_row(
        self, vals, pp, S, mloc, i, mY, N_out, M, m_tile, n_tile, gsel, eps, norm, scol, dcol, mS
    ):
        BMA = self.bma
        G = self.G
        NV = 128 // (4 * G)
        m = m_tile * BMA + mloc
        col0 = dcol
        o = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.Float32)
        for v in cutlass.range_constexpr(NV):
            for e in cutlass.range_constexpr(4):
                x = vals[e, (pp * S + 0) * NV + v]
                for s in cutlass.range_constexpr(1, S):
                    x = x + vals[e, (pp * S + s) * NV + v]
                o[e, v] = x
        if cutlass.const_expr(self.save):
            if (m < M) & (scol >= 0):
                Ns = mS.shape[1]
                for v in cutlass.range_constexpr(NV):
                    dsts = cute.make_tensor(
                        mS.iterator + cute.assume(m * Ns + scol + 4 * G * v + 4 * i, divby=4),
                        cute.make_layout(4),
                    )
                    cute.autovec_copy(o[(None, v)], dsts)
        if cutlass.const_expr(norm):
            s0 = o[0, 0] * o[0, 0]
            s1 = o[1, 0] * o[1, 0]
            s2 = o[2, 0] * o[2, 0]
            s3 = o[3, 0] * o[3, 0]
            for v in cutlass.range_constexpr(1, NV):
                s0 = s0 + o[0, v] * o[0, v]
                s1 = s1 + o[1, v] * o[1, v]
                s2 = s2 + o[2, v] * o[2, v]
                s3 = s3 + o[3, v] * o[3, v]
            ss = (s0 + s1) + (s2 + s3)
            off_b = G // 2
            while off_b > 0:
                ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=off_b)
                off_b = off_b // 2
            rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
            for v in cutlass.range_constexpr(NV):
                for e in cutlass.range_constexpr(4):
                    o[e, v] = (o[e, v] * rn) * gsel[v * 4 + e]
        ob = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.BFloat16)
        ob.store(o.load().to(cutlass.BFloat16))
        if m < M:
            for v in cutlass.range_constexpr(NV):
                dst = cute.make_tensor(
                    mY.iterator + cute.assume(m * N_out + col0 + 4 * G * v + 4 * i, divby=4),
                    cute.make_layout(4),
                )
                cute.autovec_copy(ob[(None, v)], dst)

    @cute.jit
    def epi_one_row(self, vals, pp, S, mloc, i, mY, N_out, M, m_tile, n_tile, gq, gk, hq, eps, mS):
        BMA = self.bma
        NSUB = self.nsub
        G = 8 if self.ws else self.G
        NV = 128 // (4 * G)
        if cutlass.const_expr(True):
            m = m_tile * BMA + mloc
            acc = cute.make_rmem_tensor(cute.make_layout((4, NV * NSUB)), cutlass.Float32)
            for j in cutlass.range_constexpr(NSUB):
                for v in cutlass.range_constexpr(NV):
                    a4 = vals[(None, ((pp * NSUB + j) * S + 0) * NV + v)].load()
                    for s in cutlass.range_constexpr(1, S):
                        a4 = a4 + vals[(None, ((pp * NSUB + j) * S + s) * NV + v)].load()
                    acc[(None, j * NV + v)].store(a4)
            col0 = n_tile * 128
            row_ok = m < M
            if cutlass.const_expr(self.variant == V_ODV or self.variant == V_DOWN):
                if row_ok:
                    for v in cutlass.range_constexpr(NV):
                        dst = cute.make_tensor(
                            mY.iterator
                            + cute.assume(m * N_out + col0 + 4 * G * v + 4 * i, divby=4),
                            cute.make_layout(4),
                        )
                        cute.autovec_copy(acc[(None, v)], dst)
            elif cutlass.const_expr(self.variant == V_GU and self.hp):
                NH = NV // 2
                if cutlass.const_expr(self.save):
                    if row_ok:
                        Ns = mS.shape[1]
                        gsv = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.BFloat16)
                        gsv.store(acc.load().to(cutlass.BFloat16))
                        gb0 = 256 * (n_tile // 2) + 64 * (n_tile % 2)
                        for v in cutlass.range_constexpr(NH):
                            dstg = cute.make_tensor(
                                mS.iterator
                                + cute.assume(m * Ns + gb0 + 4 * G * v + 4 * i, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(gsv[(None, v)], dstg)
                            dstu = cute.make_tensor(
                                mS.iterator
                                + cute.assume(m * Ns + gb0 + 128 + 4 * G * v + 4 * i, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(gsv[(None, NH + v)], dstu)
                o = cute.make_rmem_tensor(cute.make_layout((4, NH)), cutlass.Float32)
                for v in cutlass.range_constexpr(NH):
                    for e in cutlass.range_constexpr(4):
                        gt = acc[e, v]
                        up = acc[e, NH + v]
                        den = 1.0 + cute.math.exp(-gt, fastmath=True)
                        o[e, v] = gt * cute.arch.rcp_approx(den) * up
                ob = cute.make_rmem_tensor(cute.make_layout((4, NH)), cutlass.BFloat16)
                ob.store(o.load().to(cutlass.BFloat16))
                if row_ok:
                    for v in cutlass.range_constexpr(NH):
                        dst = cute.make_tensor(
                            mY.iterator
                            + cute.assume(m * N_out + n_tile * 64 + 4 * G * v + 4 * i, divby=4),
                            cute.make_layout(4),
                        )
                        cute.autovec_copy(ob[(None, v)], dst)
            elif cutlass.const_expr(self.variant == V_GU):
                if cutlass.const_expr(self.save):
                    if row_ok:
                        Ns = mS.shape[1]
                        gsv = cute.make_rmem_tensor(
                            cute.make_layout((4, NV * NSUB)), cutlass.BFloat16
                        )
                        gsv.store(acc.load().to(cutlass.BFloat16))
                        for v in cutlass.range_constexpr(NV):
                            dstg = cute.make_tensor(
                                mS.iterator
                                + cute.assume(m * Ns + 256 * n_tile + 4 * G * v + 4 * i, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(gsv[(None, v)], dstg)
                            dstu = cute.make_tensor(
                                mS.iterator
                                + cute.assume(
                                    m * Ns + 256 * n_tile + 128 + 4 * G * v + 4 * i, divby=4
                                ),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(gsv[(None, NV + v)], dstu)
                o = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.Float32)
                for v in cutlass.range_constexpr(NV):
                    for e in cutlass.range_constexpr(4):
                        gt = acc[e, v]
                        up = acc[e, NV + v]
                        den = 1.0 + cute.math.exp(-gt, fastmath=True)
                        o[e, v] = gt * cute.arch.rcp_approx(den) * up
                ob = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.BFloat16)
                ob.store(o.load().to(cutlass.BFloat16))
                if row_ok:
                    for v in cutlass.range_constexpr(NV):
                        dst = cute.make_tensor(
                            mY.iterator
                            + cute.assume(m * N_out + col0 + 4 * G * v + 4 * i, divby=4),
                            cute.make_layout(4),
                        )
                        cute.autovec_copy(ob[(None, v)], dst)
            else:
                qd = hq * DH
                is_q = col0 < qd
                is_k = (col0 >= qd + self.gw) & (col0 < 2 * qd + self.gw)
                s0 = acc[0, 0] * acc[0, 0]
                s1 = acc[1, 0] * acc[1, 0]
                s2 = acc[2, 0] * acc[2, 0]
                s3 = acc[3, 0] * acc[3, 0]
                for v in cutlass.range_constexpr(1, NV):
                    s0 = s0 + acc[0, v] * acc[0, v]
                    s1 = s1 + acc[1, v] * acc[1, v]
                    s2 = s2 + acc[2, v] * acc[2, v]
                    s3 = s3 + acc[3, v] * acc[3, v]
                ss = (s0 + s1) + (s2 + s3)
                off_b = G // 2
                while off_b > 0:
                    ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=off_b)
                    off_b = off_b // 2
                rn = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
                o = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.Float32)
                o.store(acc.load())
                if is_q:
                    for v in cutlass.range_constexpr(NV):
                        for e in cutlass.range_constexpr(4):
                            o[e, v] = acc[e, v] * rn * gq[v * 4 + e]
                if is_k:
                    for v in cutlass.range_constexpr(NV):
                        for e in cutlass.range_constexpr(4):
                            o[e, v] = acc[e, v] * rn * gk[v * 4 + e]
                ob = cute.make_rmem_tensor(cute.make_layout((4, NV)), cutlass.BFloat16)
                ob.store(o.load().to(cutlass.BFloat16))
                if row_ok:
                    for v in cutlass.range_constexpr(NV):
                        dst = cute.make_tensor(
                            mY.iterator
                            + cute.assume(m * N_out + col0 + 4 * G * v + 4 * i, divby=4),
                            cute.make_layout(4),
                        )
                        cute.autovec_copy(ob[(None, v)], dst)


_compiled = {}
_num_sms = None
EARLY_DEFAULT = 4


def _sms():
    global _num_sms
    if _num_sms is None:
        _num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _num_sms


def _plan(
    variant,
    M,
    N,
    K,
    smax=16,
    stages_ovr=0,
    bk=64,
    s_ovr=0,
    rot=0,
    bma_ovr=0,
    ws=-1,
    mc=1,
    pers=-1,
    hp=-1,
    early=-1,
):
    if variant != V_GU:
        hp = 0
    elif hp < 0:
        bma_h = 64 if M <= 64 else 128
        hp = 1 if (N // 128) * ((M + bma_h - 1) // bma_h) <= _sms() else 0
    nsub = 2 if (variant == V_GU and not hp) else 1
    if variant in (V_GU, V_ODV, V_DOWN):
        bma = 32 if M <= 16 else (64 if M <= 64 else 128)
        if variant in (V_ODV, V_DOWN) and M == 128:
            bma = 64
        if variant == V_DOWN and M == 256 and N <= 1280:
            bma = 64
    else:
        bma = 32 if M <= 16 else (64 if M <= 64 else (128 if M <= 128 else 256))
        if M == 128 and N <= 6144:
            bma = 64
    if bma_ovr:
        bma = bma_ovr
    if ws < 0:
        ws = 1 if (variant in (V_ODV, V_DOWN) and bma == 256) else 0
    tiles_n = N // (128 * nsub)
    tiles_m = (M + bma - 1) // bma
    T = tiles_n * tiles_m
    KB = (K + bk - 1) // bk
    nsm = _sms()
    stage_bytes = nsub * 128 * bk * 2 + bma * bk * 2
    S = _pick_split(T, KB, nsub, bma, stage_bytes, N * K * 2, nsm, smax, ws)
    if ws == 1 and S < 8:
        ws = 0
        S = _pick_split(T, KB, nsub, bma, stage_bytes, N * K * 2, nsm, smax, ws)
    if variant == V_GU and not hp:
        S = 2 if (KB >= 20 and 2 * T <= nsm) else 1
    if hp:
        S = 1
    if s_ovr:
        S = s_ovr
    ts = 0
    if variant == V_ODV:
        ts = 1 if bma == 256 else 2
    tail_bytes = ts * (nsub * 128 * TBK * 2 + bma * TBK * 2)
    stages = (SMEM_BUDGET - tail_bytes - 1024) // stage_bytes
    stages = max(2, min(stages, 12))
    if stages_ovr:
        stages = stages_ovr
    if S == 1 or S * M * N >= 2**31:
        ws = 0
    if S > 1 or tiles_n % mc:
        mc = 1
    if pers < 0:
        pers = 0
        if variant == V_QKV and S == 1 and bma == 256:
            w256 = 2 * ((T + nsm - 1) // nsm)
            t128 = tiles_n * ((M + 127) // 128)
            w128 = (t128 + nsm - 1) // nsm
            pers = 1 if w128 < w256 else 0
    if pers and S == 1 and variant != V_ODV:
        bma_p = 128 if (variant == V_QKV and bma == 256) else bma
        stage_bytes_p = nsub * 128 * bk * 2 + bma_p * bk * 2
        p_bytes = nsub * bma_p * 128 * 4
        stages_p = (SMEM_BUDGET - p_bytes - 2048) // stage_bytes_p
        if stages_p >= 3:
            bma, stages = bma_p, stages_p
        else:
            pers = 0
    else:
        pers = 0
    if early < 0:
        early = EARLY_DEFAULT
    if pers or mc > 1 or ws or bk != 64 or variant == V_ODV:
        early = 0
    early = max(0, min(early, stages - 1, KB // S))
    return bma, nsub, stages, ts, S, bk, rot, ws, mc, pers, hp, early


def _pick_split(T, KB, nsub, bma, stage_bytes, w_bytes, nsm, smax=16, ws=0):
    best = None
    for s in (1, 2, 4, 8, 16):
        if s > smax or bma < 8 * s or T * s > nsm or (s > 1 and KB < 2 * s):
            continue
        if not ws and ((s == 16 and T > 4) or (s == 8 and T > 10)):
            continue
        t_main = max(((KB + s - 1) // s) * stage_bytes / 110e3, w_bytes / 6.0e6)
        t_red = 0.0
        if s > 1 and ws:
            t_red = 3.0 + s * nsub * bma * 512 / 200e3
        elif s > 1:
            t_red = 1.5 + (s - 1) / s * nsub * bma * 512 / 25e3 + (0.5 if s == 16 else 0.0)
        c = t_main + t_red
        if best is None or c < best[0] - 1e-9:
            best = (c, s)
    return best[1] if best else 1


def _ct(t, align=16):
    return from_dlpack(t, assumed_align=align).mark_layout_dynamic(leading_dim=1)


def _prepare(variant, a, w, a2, w2, g_q, g_k, y, hq, eps, mode=0, **kw):
    M, K = a.shape
    N = w.shape[0]
    gw = (N - 3 * int(hq) * DH) // 2 if variant == V_QKV else 0
    pdl = kw.pop("pdl", 1)
    ns = kw.pop("ns", -1)
    lp = int(kw.pop("lp", 0))
    te = int(kw.pop("te", 0))
    save = kw.pop("save", None)
    scat = int(bool(kw.pop("scatter", False)))
    zd = int(bool(kw.pop("zd", 0))) & scat
    bma, nsub, stages, ts, S, bk, rot, ws, mc, pers, hp, early = _plan(variant, M, N, K, **kw)
    if ns < 0:
        ns = 1
    if not (
        (variant == V_QKV or (variant == V_GU and hp))
        and bma == 128
        and S == 1
        and nsub == 1
        and not pers
        and mc == 1
        and not ws
        and bk == 64
    ):
        ns = 0
    key = (
        variant,
        bma,
        nsub,
        stages,
        ts,
        S,
        bk,
        mode,
        rot,
        ws,
        pdl,
        mc,
        pers,
        hp,
        early,
        te,
        ns,
        gw,
        lp,
        save is not None,
        scat,
        zd,
    )
    ca = _ct(a)
    cw = _ct(w)
    if variant == V_ODV:
        ca2 = _ct(a2)
        cw2 = _ct(w2)
    else:
        ca2 = ca
        cw2 = cw
    cgq = from_dlpack(g_q, assumed_align=16)
    cgk = from_dlpack(g_k, assumed_align=16)
    cy = _ct(y)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    dbg = _dbg_buf(a.device)
    if ws:
        wsb = torch.empty((S, M, N), dtype=torch.float32, device=a.device)
    else:
        wsb = _dbg_ws(a.device)
    cws = from_dlpack(wsb, assumed_align=16).mark_layout_dynamic(leading_dim=2)
    cs = _ct(save) if save is not None else _ct(_dbg_ws(a.device)[0])
    args = (
        ca,
        cw,
        ca2,
        cw2,
        cgq,
        cgk,
        cy,
        cutlass.Int32(hq),
        cutlass.Float32(eps),
        from_dlpack(dbg, assumed_align=16),
        cws,
        cs,
        stream,
    )
    fn = _compiled.get(key)
    if fn is None:
        obj = PhaseGemm(
            variant,
            bma,
            nsub,
            stages,
            ts,
            S,
            bk,
            mode,
            rot,
            ws,
            pdl,
            mc,
            pers,
            _sms(),
            hp,
            early,
            te,
            ns,
            gw,
            lp,
            int(save is not None),
            scat,
            zd,
        )
        fn = cute.compile(obj, *args)
        _compiled[key] = fn
    return fn, args, key


def _launch(variant, a, w, a2, w2, g_q, g_k, y, hq, eps, **kw):
    fn, args, _ = _prepare(variant, a, w, a2, w2, g_q, g_k, y, hq, eps, **kw)
    fn(*args)


def run_qkv_norm(
    x, w_qkv, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, lp=0, **kw
):
    """qkv_norm; ``save`` = the fp32 pre-norm [q | k] (M, 2 hq DH); ``scatter`` = the full-head output layout (the dead heads are written by the caller); ``lp`` = PDL-launched behind the call's rows kernel."""
    _launch(
        V_QKV,
        x,
        w_qkv,
        None,
        None,
        g_q,
        g_k,
        y,
        int(hq),
        float(eps),
        scatter=scatter,
        save=save,
        lp=lp,
        **kw,
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    _launch(V_ODV, o, w_o, dmom, w_dv, _dummy_g(o), _dummy_g(o), y, 24, 1e-6)


def run_gate_up(x, w_gu, h, *, pdl=False, save=None, lp=0, **kw):
    """gate_up; ``save`` = the gate / up accumulator rounded once (M, 2 I) bf16; ``lp`` = PDL-launched behind the call's rows kernel."""
    _launch(
        V_GU, x, w_gu, None, None, _dummy_g(x), _dummy_g(x), h, 24, 1e-6, save=save, lp=lp, **kw
    )


def run_down(h, w_d, y, *, pdl=False):
    _launch(V_DOWN, h, w_d, None, None, _dummy_g(h), _dummy_g(h), y, 24, 1e-6)


_dummy = {}
_dbg = {}


def _dbg_ws(dev):
    d = _dummy.get(("ws", dev))
    if d is None:
        d = torch.zeros((1, 1, 4), dtype=torch.float32, device=dev)
        _dummy[("ws", dev)] = d
    return d


def _dbg_buf(dev):
    d = _dbg.get(dev)
    if d is None:
        d = torch.zeros(4096, 16, dtype=torch.int64, device=dev)
        _dbg[dev] = d
    return d


def _dummy_g(t):
    d = _dummy.get(t.device)
    if d is None:
        d = torch.ones(DH, dtype=torch.float32, device=t.device)
        _dummy[t.device] = d
    return d
