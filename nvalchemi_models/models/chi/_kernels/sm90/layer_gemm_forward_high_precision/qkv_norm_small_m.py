# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_90a) leader kernel of the high-precision layer forward GEMMs (routed to by entry.py) and the P2 rows kernels."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

DH = 128
BLK = 128
BK = 64
PRE_W = 2
BN = 128
EPI_PLAIN, EPI_QKV, EPI_GU = 0, 1, 2
NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
MAX_SPLITS = 8
CLUSTER_CAP = {2: 66, 3: 36, 4: 28, 5: 20, 6: 15, 7: 13, 8: 13}

_cache = {}


P2_VEC = 4


def _rowp(r):
    q = r % 8
    return r - q + 2 * (q % 4) + q // 4


class _P2Rows:
    """v = x_res + rms(y_br) g_a (* scalar); v_out = v; A = rms(v) g_b (PRO 1: A = rms(x_res) g_b); masked rows exact zeros."""

    def __init__(self, pro):
        self.pro = pro

    @cute.jit
    def __call__(
        self,
        xr: cute.Tensor,
        yb: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        vout: cute.Tensor,
        aws: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        m = xr.shape[0]
        k = xr.shape[1]
        nthr = (k // P2_VEC + 31) // 32 * 32
        self.kernel(xr, yb, ga, gb, sc, mask, vout, aws, eps).launch(
            grid=[m, 1, 1], block=[nthr, 1, 1], stream=stream, preferred_smem_carveout=100
        )

    @cute.jit
    def _block_sum(self, v: Float32, red: cute.Tensor, tidx: Int32, nwarps: Int32) -> Float32:
        for off in cutlass.range_constexpr(5):
            v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << off)
        if tidx % 32 == 0:
            red[tidx // 32] = v
        cute.arch.sync_threads()
        t = red[0]
        for w in cutlass.range(1, nwarps, unroll=1):
            t = t + red[w]
        return t

    @cute.kernel
    def kernel(
        self,
        xr: cute.Tensor,
        yb: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        vout: cute.Tensor,
        aws: cute.Tensor,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        k = xr.shape[1]
        nwarps = (k // P2_VEC + 31) // 32
        inv_k = Float32(1.0) / Float32(k)
        smem = utils.SmemAllocator()
        red0 = smem.allocate_tensor(Float32, cute.make_layout(32), 16)
        red1 = smem.allocate_tensor(Float32, cute.make_layout(32), 16)
        c0 = tidx * P2_VEC
        act = c0 < k
        vl = cute.make_layout(P2_VEC)
        off = row * k + c0
        _live = mask[row] != 0
        dead = mask[row] == 0
        xv = cute.make_rmem_tensor((P2_VEC,), Float32)
        yv = cute.make_rmem_tensor((P2_VEC,), Float32)
        av = cute.make_rmem_tensor((P2_VEC,), Float32)
        gav = cute.make_rmem_tensor((P2_VEC,), Float32)
        gbv = cute.make_rmem_tensor((P2_VEC,), Float32)
        xv.fill(0.0)
        yv.fill(0.0)
        av.fill(0.0)
        gav.fill(0.0)
        gbv.fill(0.0)
        if act:
            xv.store(cute.make_tensor((xr.iterator + off).align(16), vl).load())
            gbv.store(cute.make_tensor((gb.iterator + c0).align(16), vl).load())
            if const_expr(self.pro >= 2):
                yv.store(cute.make_tensor((yb.iterator + off).align(16), vl).load())
                gav.store(cute.make_tensor((ga.iterator + c0).align(16), vl).load())
        s = Float32(1.0)
        if const_expr(self.pro == 3):
            s = sc[0]
        if const_expr(self.pro == 1):
            ss = Float32(0.0)
            for q in cutlass.range_constexpr(P2_VEC):
                ss = ss + xv[q] * xv[q]
            ss = self._block_sum(ss, red0, tidx, nwarps)
            r = cute.math.rsqrt(ss * inv_k + eps, fastmath=True)
            if act:
                for q in cutlass.range_constexpr(P2_VEC):
                    av[q] = xv[q] * r * gbv[q]
        else:
            ss = Float32(0.0)
            for q in cutlass.range_constexpr(P2_VEC):
                ss = ss + yv[q] * yv[q]
            ss = self._block_sum(ss, red0, tidx, nwarps)
            ry = cute.math.rsqrt(ss * inv_k + eps, fastmath=True)
            sv = Float32(0.0)
            if act:
                for q in cutlass.range_constexpr(P2_VEC):
                    v = xv[q] + yv[q] * ry * gav[q]
                    if const_expr(self.pro == 3):
                        v = v * s
                    xv[q] = v
                    sv = sv + v * v
            sv = self._block_sum(sv, red1, tidx, nwarps)
            rv = cute.math.rsqrt(sv * inv_k + eps, fastmath=True)
            if act:
                for q in cutlass.range_constexpr(P2_VEC):
                    av[q] = xv[q] * rv * gbv[q]
        if act & dead:
            av.fill(0.0)
            xv.fill(0.0)
        if act:
            cute.make_tensor((aws.iterator + off).align(16), vl).store(av.load())
            if const_expr(self.pro >= 2):
                cute.make_tensor((vout.iterator + off).align(16), vl).store(xv.load())


def _vec4(ptr, off):
    return cute.make_tensor((ptr + cute.assume(off, divby=4)).align(16), cute.make_layout(4))


class _P2RowsWarp:
    """P2 for D <= 1280: one warp per row, four rows per CTA, no CTA barriers."""

    def __init__(self, pro, nch):
        self.pro = pro
        self.nch = nch

    @cute.jit
    def __call__(
        self,
        xr: cute.Tensor,
        yb: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        vout: cute.Tensor,
        aws: cute.Tensor,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        m = xr.shape[0]
        self.kernel(xr, yb, ga, gb, sc, mask, vout, aws, eps).launch(
            grid=[(m + 3) // 4, 1, 1], block=[128, 1, 1], stream=stream, preferred_smem_carveout=100
        )

    @cute.kernel
    def kernel(
        self,
        xr: cute.Tensor,
        yb: cute.Tensor,
        ga: cute.Tensor,
        gb: cute.Tensor,
        sc: cute.Tensor,
        mask: cute.Tensor,
        vout: cute.Tensor,
        aws: cute.Tensor,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        lane = tidx % 32
        row = bid * 4 + tidx // 32
        m = cute.size(xr, mode=[0])
        if row < m:
            k = cute.size(xr, mode=[1])
            kf = Float32(k)
            rbase = row * k
            live = mask[row] != 0
            xv = [cute.make_rmem_tensor((4,), Float32) for _j in range(self.nch)]
            yv = [cute.make_rmem_tensor((4,), Float32) for _j in range(self.nch)]
            av = [cute.make_rmem_tensor((4,), Float32) for _j in range(self.nch)]
            bv = [cute.make_rmem_tensor((4,), Float32) for _j in range(self.nch)]
            for j in cutlass.range_constexpr(self.nch):
                c4 = (lane + 32 * j) * 4
                xv[j].store(_vec4(xr.iterator, rbase + c4).load())
                bv[j].store(_vec4(gb.iterator, c4).load())
                if const_expr(self.pro >= 2):
                    yv[j].store(_vec4(yb.iterator, rbase + c4).load())
                    av[j].store(_vec4(ga.iterator, c4).load())
            if const_expr(self.pro == 1):
                ss = Float32(0.0)
                for j in cutlass.range_constexpr(self.nch):
                    for e in cutlass.range_constexpr(4):
                        ss = ss + xv[j][e] * xv[j][e]
                ss = cute.arch.warp_reduction_sum(ss)
                rr = cute.math.rsqrt(ss / kf + eps)
                for j in cutlass.range_constexpr(self.nch):
                    c4 = (lane + 32 * j) * 4
                    o = cute.make_rmem_tensor((4,), Float32)
                    o.fill(0.0)
                    if live:
                        o.store(xv[j].load() * rr * bv[j].load())
                    _vec4(aws.iterator, rbase + c4).store(o.load())
            else:
                ss = Float32(0.0)
                for j in cutlass.range_constexpr(self.nch):
                    for e in cutlass.range_constexpr(4):
                        ss = ss + yv[j][e] * yv[j][e]
                ss = cute.arch.warp_reduction_sum(ss)
                r1 = cute.math.rsqrt(ss / kf + eps)
                scal = Float32(1.0)
                if const_expr(self.pro == 3):
                    scal = sc[0]
                ss2 = Float32(0.0)
                for j in cutlass.range_constexpr(self.nch):
                    c4 = (lane + 32 * j) * 4
                    o = cute.make_rmem_tensor((4,), Float32)
                    o.fill(0.0)
                    if live:
                        o.store(xv[j].load() + yv[j].load() * r1 * av[j].load())
                        if const_expr(self.pro == 3):
                            o.store(o.load() * scal)
                    _vec4(vout.iterator, rbase + c4).store(o.load())
                    for e in cutlass.range_constexpr(4):
                        ss2 = ss2 + o[e] * o[e]
                    xv[j].store(o.load())
                ss2 = cute.arch.warp_reduction_sum(ss2)
                r2 = cute.math.rsqrt(ss2 / kf + eps)
                for j in cutlass.range_constexpr(self.nch):
                    c4 = (lane + 32 * j) * 4
                    _vec4(aws.iterator, rbase + c4).store(xv[j].load() * r2 * bv[j].load())


class _X3Gemm:
    """One CTA = 64 rows x bn columns over a contiguous k-block range, two consumer warpgroups (WG) each computing a 64 x 128 wgmma tile: kmode (bn = 128): the WGs take alternate k-blocks of the same tile and their partial tiles are summed WG0 + WG1 through smem; else (bn = 256): WG w computes columns [128 w, 128 w + 128) of every k-block (A loaded and streamed once for 256 columns)."""

    def __init__(self, epi, save, scatter, has_k2, kmode, splits, pdl):
        self.epi, self.save, self.scatter, self.has_k2 = epi, save, scatter, has_k2
        self.kmode, self.splits, self.pdl = kmode, splits, pdl
        self.bm = 64
        self.bn = BN if kmode else 2 * BN
        self.nbh = self.bn // 64
        self.nqi = (4 + splits - 1) // splits if splits > 1 else 0
        self.rbuf_elems = splits * self.nqi * 64 * 32 if (kmode and splits > 1) else 0
        rbuf_kb = self.rbuf_elems * 4 // 1024
        self.stages = min(6, (200 - rbuf_kb) // 32) // 2 * 2 if kmode else 4
        self.prod_warp = 8
        self.cons_threads = 256
        self.threads = self.cons_threads + 32
        self.tile_threads = 128 if kmode else 256
        self.stage_warps = 4 if kmode else 8

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mA2: cute.Tensor,
        mB2: cute.Tensor,
        mY: cute.Tensor,
        mYS: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mWS: cute.Tensor,
        nk1: Int32,
        nk2: Int32,
        kper: Int32,
        qd: Int32,
        gw: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float32,
            (1, 1, 1),
            (64, BN),
            warpgroup.OperandSource.RMEM,
        )
        a_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (self.bm, BN, BK), Float32, self.stages
        )
        b_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (self.bm, BN, BK), BFloat16, self.stages * self.bn // BN
        )
        bh_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, (self.bm, 64, BK), BFloat16, self.stages * self.nbh
        )
        a_one = cute.slice_(a_layout, (None, None, 0))
        bh_one = cute.slice_(bh_layout, (None, None, 0))
        tma_a, tA = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mA, a_one, (self.bm, BK)
        )
        tma_b, tB = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mB, bh_one, (64, BK)
        )
        tma_a2, tA2 = tma_a, tA
        tma_b2, tB2 = tma_b, tB
        if const_expr(self.has_k2):
            tma_a2, tA2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mA2, a_one, (self.bm, BK)
            )
            tma_b2, tB2 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mB2, bh_one, (64, BK)
            )

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 1]
            rbuf: cute.struct.Align[cute.struct.MemRange[Float32, max(self.rbuf_elems, 4)], 16]
            sA: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(a_layout)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(b_layout)], 1024]

        self.shared_storage = SharedStorage
        m = mA.shape[0]
        n_vt = mB.shape[0] // BN
        grid = [(m + self.bm - 1) // self.bm, (mB.shape[0] + self.bn - 1) // self.bn, self.splits]
        cluster = [1, 1, self.splits] if const_expr(self.splits > 1) else None
        self.kernel(
            tma_a,
            tA,
            tma_b,
            tB,
            tma_a2,
            tA2,
            tma_b2,
            tB2,
            mY,
            mYS,
            mGq,
            mGk,
            mWS,
            tiled_mma,
            a_layout,
            b_layout,
            bh_layout,
            m,
            n_vt,
            nk1,
            nk2,
            kper,
            qd,
            gw,
            eps,
        ).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            cluster=cluster,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        tA: cute.Tensor,
        tma_b: cute.CopyAtom,
        tB: cute.Tensor,
        tma_a2: cute.CopyAtom,
        tA2: cute.Tensor,
        tma_b2: cute.CopyAtom,
        tB2: cute.Tensor,
        mY: cute.Tensor,
        mYS: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mWS: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        bh_layout: cute.ComposedLayout,
        m: Int32,
        n_vt: Int32,
        nk1: Int32,
        nk2: Int32,
        kper: Int32,
        qd: Int32,
        gw: Int32,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bm_idx, bn_idx, bz = cute.arch.block_idx()
        nkt = nk1 + nk2
        kb_lo = bz * kper
        nkb = cutlass.min(kper, nkt - kb_lo)
        if warp_idx == self.prod_warp:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sBh = storage.sB.get_tensor(bh_layout.outer, swizzle=bh_layout.inner)

        tx = self.bm * BK * 4 + self.bn * BK * 2
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, self.stage_warps),
            tx_count=tx,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        if const_expr(self.splits > 1):
            if tidx == 0:
                cute.arch.mbarrier_init(storage.rbar.data_ptr(), 1)
            cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        if const_expr(self.splits > 1):
            if tidx == 0:
                nown = (4 - bz + self.splits - 1) // self.splits
                sl = (BN // 2) * 32
                cute.arch.mbarrier_arrive_and_expect_tx(
                    storage.rbar.data_ptr(), (self.splits - 1) * nown * sl * 4
                )
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        if const_expr(self.splits > 1):
            cute.arch.cluster_arrive_relaxed()

        hb = []
        for q in cutlass.range_constexpr(self.nbh):
            vt = bn_idx * (self.bn // BN) + q // 2
            if const_expr(self.epi == EPI_GU):
                hb.append(4 * (vt // 2) + vt % 2 + 2 * (q % 2))
            else:
                hb.append(2 * vt + q % 2)

        if warp_idx == self.prod_warp:
            gA = cute.local_tile(tA, (self.bm, BK), (bm_idx, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 2),
                cute.group_modes(gA, 0, 2),
            )
            gB = cute.local_tile(tB, (64, BK), (None, None))
            tBsB, tBgB = cpasync.tma_partition(
                tma_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sBh, 0, 2),
                cute.group_modes(gB, 0, 2),
            )
            tAsA2, tAgA2, tBsB2, tBgB2 = tAsA, tAgA, tBsB, tBgB
            if const_expr(self.has_k2):
                gA2 = cute.local_tile(tA2, (self.bm, BK), (bm_idx, None))
                tAsA2, tAgA2 = cpasync.tma_partition(
                    tma_a2,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 2),
                    cute.group_modes(gA2, 0, 2),
                )
                gB2 = cute.local_tile(tB2, (64, BK), (None, None))
                tBsB2, tBgB2 = cpasync.tma_partition(
                    tma_b2,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sBh, 0, 2),
                    cute.group_modes(gB2, 0, 2),
                )

            npre = cutlass.min(nkb, PRE_W)
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for t in cutlass.range(npre, unroll=1):
                kb = kb_lo + t
                pipe.producer_acquire(st)
                bar = pipe.producer_get_barrier(st)
                if kb < nk1:
                    for q in cutlass.range_constexpr(self.nbh):
                        cute.copy(
                            tma_b,
                            tBgB[(None, hb[q], kb)],
                            tBsB[(None, self.nbh * st.index + q)],
                            tma_bar_ptr=bar,
                        )
                else:
                    if const_expr(self.has_k2):
                        for q in cutlass.range_constexpr(self.nbh):
                            cute.copy(
                                tma_b2,
                                tBgB2[(None, hb[q], kb - nk1)],
                                tBsB2[(None, self.nbh * st.index + q)],
                                tma_bar_ptr=bar,
                            )
                st.advance()
            cute.arch.griddepcontrol_wait()
            st2 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for t in cutlass.range(npre, unroll=1):
                kb = kb_lo + t
                bar = pipe.producer_get_barrier(st2)
                if kb < nk1:
                    cute.copy(tma_a, tAgA[(None, kb)], tAsA[(None, st2.index)], tma_bar_ptr=bar)
                else:
                    if const_expr(self.has_k2):
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, kb - nk1)],
                            tAsA2[(None, st2.index)],
                            tma_bar_ptr=bar,
                        )
                st2.advance()
            for t in cutlass.range(npre, nkb, unroll=1):
                kb = kb_lo + t
                pipe.producer_acquire(st)
                bar = pipe.producer_get_barrier(st)
                if kb < nk1:
                    cute.copy(tma_a, tAgA[(None, kb)], tAsA[(None, st.index)], tma_bar_ptr=bar)
                    for q in cutlass.range_constexpr(self.nbh):
                        cute.copy(
                            tma_b,
                            tBgB[(None, hb[q], kb)],
                            tBsB[(None, self.nbh * st.index + q)],
                            tma_bar_ptr=bar,
                        )
                else:
                    if const_expr(self.has_k2):
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, kb - nk1)],
                            tAsA2[(None, st.index)],
                            tma_bar_ptr=bar,
                        )
                        for q in cutlass.range_constexpr(self.nbh):
                            cute.copy(
                                tma_b2,
                                tBgB2[(None, hb[q], kb - nk1)],
                                tBsB2[(None, self.nbh * st.index + q)],
                                tma_bar_ptr=bar,
                            )
                st.advance()
            pipe.producer_tail(st)
            if const_expr(self.splits > 1):
                cute.arch.cluster_wait()

        if warp_idx < self.prod_warp:
            cute.arch.griddepcontrol_wait()
            wg = warp_idx // 4
            thr_mma = tiled_mma.get_slice(tidx % 128)
            tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB))
            a1_shape = thr_mma.partition_shape_A((self.bm, 16))
            rX0h = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX0l = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX0u = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX1h = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX1l = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX1u = cute.make_rmem_tensor(a1_shape, BFloat16)
            rF = cute.make_rmem_tensor(a1_shape, Float32)
            c_shape = thr_mma.partition_shape_C((self.bm, BN))
            acc = cute.make_rmem_tensor(c_shape, Float32)
            part = cute.make_rmem_tensor(c_shape, Float32)
            nv = cute.size(acc)
            _accf = cute.make_tensor(acc.iterator, cute.make_layout(nv))
            s2r = cute.make_tiled_copy_A(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
                tiled_mma,
            )
            thr_s2r = s2r.get_slice(tidx % 128)
            sA_rp = cute.make_tensor(
                sA.iterator,
                cute.composition(
                    sA.layout,
                    (
                        cute.make_layout((4, 2, 8), stride=(2, 1, 8)),
                        cute.make_layout(BK),
                        cute.make_layout(self.stages),
                    ),
                ),
            )
            tSsA = thr_s2r.partition_S(sA_rp)
            rF_view = thr_s2r.retile(rF)
            acc.fill(0.0)

            bsel = 0 if const_expr(self.kmode) else wg
            nbt = self.bn // BN
            tstep = 2 if const_expr(self.kmode) else 1
            toff = wg if const_expr(self.kmode) else 0
            n_own = (nkb - toff + tstep - 1) // tstep
            sh = wg if const_expr(self.kmode) else 0
            nwin = (n_own + sh + 1) // 2
            for w in cutlass.range(nwin, unroll=1):
                ia = 2 * w - sh
                ta = ia * tstep + toff
                tb = ta + tstep
                sb = pipeline.PipelineState(
                    self.stages, tb, tb % self.stages, (tb // self.stages) % 2
                )
                if ia >= 0:
                    sa = pipeline.PipelineState(
                        self.stages, ta, ta % self.stages, (ta // self.stages) % 2
                    )
                    pipe.consumer_wait(sa)
                    self._block(
                        s2r,
                        tSsA,
                        rF,
                        rF_view,
                        tiled_mma,
                        part,
                        tCrB,
                        sa.index,
                        nbt * sa.index + bsel,
                        rX0h,
                        rX0l,
                        rX0u,
                        rX1h,
                        rX1l,
                        rX1u,
                        True,
                        pipe,
                        sa,
                    )
                    if ia + 1 < n_own:
                        pipe.consumer_wait(sb)
                        self._block(
                            s2r,
                            tSsA,
                            rF,
                            rF_view,
                            tiled_mma,
                            part,
                            tCrB,
                            sb.index,
                            nbt * sb.index + bsel,
                            rX0h,
                            rX0l,
                            rX0u,
                            rX1h,
                            rX1l,
                            rX1u,
                            False,
                            pipe,
                            sa,
                        )
                        warpgroup.wait_group(0)
                        pipe.consumer_release(sb)
                    else:
                        warpgroup.wait_group(0)
                        pipe.consumer_release(sa)
                else:
                    pipe.consumer_wait(sb)
                    self._block(
                        s2r,
                        tSsA,
                        rF,
                        rF_view,
                        tiled_mma,
                        part,
                        tCrB,
                        sb.index,
                        nbt * sb.index + bsel,
                        rX0h,
                        rX0l,
                        rX0u,
                        rX1h,
                        rX1l,
                        rX1u,
                        True,
                        pipe,
                        sb,
                    )
                    warpgroup.wait_group(0)
                    pipe.consumer_release(sb)
                acc.store(acc.load() + part.load())
            if const_expr(self.kmode):
                hb4 = (storage.sA.data_ptr() + (tidx % 128) * 4).align(16)
                cute.arch.barrier(barrier_id=1, number_of_threads=self.cons_threads)
                if wg == 1:
                    for g in cutlass.range_constexpr(nv // 4):
                        cute.make_tensor(hb4 + g * 512, cute.make_layout(4)).store(
                            cute.make_tensor(acc.iterator + 4 * g, cute.make_layout(4)).load()
                        )
                cute.arch.barrier(barrier_id=1, number_of_threads=self.cons_threads)
                if wg == 0:
                    for g in cutlass.range_constexpr(nv // 4):
                        a4 = cute.make_tensor(acc.iterator + 4 * g, cute.make_layout(4))
                        a4.store(
                            a4.load() + cute.make_tensor(hb4 + g * 512, cute.make_layout(4)).load()
                        )

            holder = warp_idx < self.tile_threads // 32
            vt = bn_idx * nbt + bsel
            live = holder & (vt < n_vt)
            if const_expr(self.splits > 1):
                lane = tidx % 32
                owner = warp_idx % self.splits
                qi = warp_idx // self.splits
                sl = nv * 32
                rl = cute.make_layout((4, 32, nv // 4), stride=(1, 4, 128))
                cute.arch.cluster_wait()
                if holder:
                    if owner == bz:
                        lb = cute.make_tensor(
                            (storage.rbuf.data_ptr() + (bz * self.nqi + qi) * sl).align(16), rl
                        )
                        for g in cutlass.range_constexpr(nv // 4):
                            lb[(None, lane, g)].store(
                                cute.make_tensor(acc.iterator + 4 * g, cute.make_layout(4)).load()
                            )
                    else:
                        dsmem_atom = cute.make_copy_atom(
                            cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128
                        )
                        rmbar = cute.arch.map_dsmem_ptr(storage.rbar.data_ptr(), owner)
                        rb = cute.make_tensor(
                            cute.arch.map_dsmem_ptr(
                                (storage.rbuf.data_ptr() + (bz * self.nqi + qi) * sl).align(16),
                                owner,
                            ),
                            rl,
                        )
                        for g in cutlass.range_constexpr(nv // 4):
                            cute.copy(
                                dsmem_atom,
                                cute.make_tensor(acc.iterator + 4 * g, cute.make_layout(4)),
                                rb[(None, lane, g)],
                                mbar_ptr=rmbar,
                            )
                if live & (owner == bz):
                    cute.arch.mbarrier_wait(storage.rbar.data_ptr(), 0)
                    for g in cutlass.range_constexpr(nv // 4):
                        t = cute.make_tensor((storage.rbuf.data_ptr() + qi * sl).align(16), rl)[
                            (None, lane, g)
                        ].load()
                        for r in cutlass.range_constexpr(1, self.splits):
                            t = (
                                t
                                + cute.make_tensor(
                                    (storage.rbuf.data_ptr() + (r * self.nqi + qi) * sl).align(16),
                                    rl,
                                )[(None, lane, g)].load()
                            )
                        cute.make_tensor(acc.iterator + 4 * g, cute.make_layout(4)).store(t)
                    self._epilogue(
                        tiled_mma, acc, tidx % 128, bm_idx, vt, m, qd, gw, eps, mY, mYS, mGq, mGk
                    )
            else:
                if live:
                    self._epilogue(
                        tiled_mma, acc, tidx % 128, bm_idx, vt, m, qd, gw, eps, mY, mYS, mGq, mGk
                    )

    @cute.jit
    def _epilogue(
        self,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        tidx: Int32,
        bm_idx: Int32,
        bn_idx: Int32,
        m: Int32,
        qd: Int32,
        gw: Int32,
        eps: Float32,
        mY: cute.Tensor,
        mYS: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
    ):
        tCcC = tiled_mma.get_slice(tidx).partition_C(cute.make_identity_tensor((self.bm, BN)))
        m0 = bm_idx * self.bm
        n0 = bn_idx * BN
        nb = BN // 8
        if const_expr(self.epi == EPI_PLAIN):
            for j in cutlass.range_constexpr(2):
                row = m0 + _rowp(tCcC[2 * j][0])
                if row < m:
                    for b in cutlass.range_constexpr(nb):
                        i = 2 * j + 4 * b
                        self._st2(mY, row, n0 + tCcC[i][1], acc[i], acc[i + 1])
        elif const_expr(self.epi == EPI_GU):
            g0 = 256 * (bn_idx // 2) + 64 * (bn_idx % 2)
            for j in cutlass.range_constexpr(2):
                row = m0 + _rowp(tCcC[2 * j][0])
                if row < m:
                    for b in cutlass.range_constexpr(nb // 2):
                        i = 2 * j + 4 * b
                        iu = i + 4 * (nb // 2)
                        col = tCcC[i][1]
                        g0v, g1v, u0v, u1v = acc[i], acc[i + 1], acc[iu], acc[iu + 1]
                        r0 = cute.rcp(
                            Float32(1.0)
                            + cute.exp2(g0v * Float32(-1.4426950408889634), fastmath=True),
                            approx=True,
                            ftz=True,
                        )
                        r1 = cute.rcp(
                            Float32(1.0)
                            + cute.exp2(g1v * Float32(-1.4426950408889634), fastmath=True),
                            approx=True,
                            ftz=True,
                        )
                        self._st2(mY, row, bn_idx * 64 + col, g0v * r0 * u0v, g1v * r1 * u1v)
                        if const_expr(self.save):
                            self._st2(mYS, row, g0 + col, g0v, g1v)
                            self._st2(mYS, row, g0 + 128 + col, u0v, u1v)
        else:
            is_q = n0 < qd
            is_k = (n0 >= qd + gw) & (n0 < 2 * qd + gw)
            is_v = (n0 >= 2 * qd + gw) & (n0 < 3 * qd + gw)
            if const_expr(self.save):
                sbase = n0
                if is_k:
                    sbase = n0 - gw
                if is_q | is_k:
                    for j in cutlass.range_constexpr(2):
                        row = m0 + _rowp(tCcC[2 * j][0])
                        if row < m:
                            for b in cutlass.range_constexpr(nb):
                                i = 2 * j + 4 * b
                                self._st2(mYS, row, sbase + tCcC[i][1], acc[i], acc[i + 1])
            if is_q:
                self._head_norm(acc, mGq, tCcC, eps)
            if is_k:
                self._head_norm(acc, mGk, tCcC, eps)
            dst = n0
            if const_expr(self.scatter):
                if n0 >= qd:
                    dst = n0 + qd
                if n0 >= 2 * qd + gw:
                    dst = n0 + 2 * qd
                if n0 >= 3 * qd + gw:
                    dst = n0 + 3 * qd
            for j in cutlass.range_constexpr(2):
                row = m0 + _rowp(tCcC[2 * j][0])
                if row < m:
                    for b in cutlass.range_constexpr(nb):
                        i = 2 * j + 4 * b
                        self._st2(mY, row, dst + tCcC[i][1], acc[i], acc[i + 1])
            if const_expr(self.scatter):
                if is_q | is_k | is_v:
                    for j in cutlass.range_constexpr(2):
                        row = m0 + _rowp(tCcC[2 * j][0])
                        if row < m:
                            for b in cutlass.range_constexpr(nb):
                                i = 2 * j + 4 * b
                                self._st2(
                                    mY, row, dst + qd + tCcC[i][1], Float32(0.0), Float32(0.0)
                                )

    @cute.jit
    def _st2(self, t: cute.Tensor, row: Int32, col: Int32, v0: Float32, v1: Float32):
        """One 8-byte store of the adjacent fp32 pair (row, col), (row, col + 1): col is even and every output width is even."""
        pr = cute.make_rmem_tensor((2,), Float32)
        pr[0] = v0
        pr[1] = v1
        cute.make_tensor(
            (t.iterator + cute.crd2idx((row, col), t.layout)).align(8), cute.make_layout(2)
        ).store(pr.load())

    @cute.jit
    def _block(
        self,
        s2r: cute.TiledCopy,
        tSsA: cute.Tensor,
        rF: cute.Tensor,
        rF_view: cute.Tensor,
        tiled_mma: cute.TiledMma,
        part: cute.Tensor,
        tCrB: cute.Tensor,
        stage: Int32,
        bstage: Int32,
        x0h: cute.Tensor,
        x0l: cute.Tensor,
        x0u: cute.Tensor,
        x1h: cute.Tensor,
        x1l: cute.Tensor,
        x1u: cute.Tensor,
        first: cutlass.Constexpr[bool],
        pipe,
        rel,
    ):
        """One 64-k block: per k16 slice load 8 fp32 A values, split them exactly into h + l + u (RNE, two values per bf16x2 register), fence, issue the three products into the partial accumulator and commit them as one wgmma group."""
        npair = cute.size(rF) // 2
        pl = cute.make_layout((2, npair), stride=(1, 2))
        rF2 = cute.make_rmem_tensor(rF.layout, Float32)
        rF2_view = cute.make_tensor(rF2.iterator, rF_view.layout)
        fbufs = (cute.make_tensor(rF.iterator, pl), cute.make_tensor(rF2.iterator, pl))
        vbufs = (rF_view, rF2_view)
        cute.copy(s2r, tSsA[(None, None, 0, stage)], rF_view[(None, None, 0)])
        ub = cute.make_rmem_tensor((2,), Int32)
        ubf = cute.make_tensor(cute.recast_ptr(ub.iterator, dtype=Float32), cute.make_layout(2))
        atom = cute.make_mma_atom(tiled_mma.op)
        atom.set(warpgroup.Field.ACCUMULATE, not first)
        for kk in cutlass.range_constexpr(BK // 16):
            xh, xl, xu = (x0h, x0l, x0u) if kk % 2 == 0 else (x1h, x1l, x1u)
            if const_expr(not (first and kk == 0)):
                warpgroup.wait_group(1)
            if const_expr((not first) and kk == 1):
                pipe.consumer_release(rel)
            if const_expr(kk + 1 < BK // 16):
                cute.copy(
                    s2r, tSsA[(None, None, kk + 1, stage)], vbufs[(kk + 1) % 2][(None, None, 0)]
                )
            fp = fbufs[kk % 2]
            hp = cute.make_tensor(xh.iterator, pl)
            lp = cute.make_tensor(xl.iterator, pl)
            up = cute.make_tensor(xu.iterator, pl)
            for p in cutlass.range_constexpr(npair):
                x = fp[None, p].load()
                h = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(x), (2,), BFloat16)
                hw = h.bitcast(Int32)[0]
                ub[0] = hw << 16
                ub[1] = hw & -65536
                r = x - ubf.load()
                lo = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(r), (2,), BFloat16)
                lw = lo.bitcast(Int32)[0]
                ub[0] = lw << 16
                ub[1] = lw & -65536
                r2 = r - ubf.load()
                ul = cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(r2), (2,), BFloat16)
                hp[None, p].store(h)
                lp[None, p].store(lo)
                up[None, p].store(ul)
            warpgroup.fence()
            bk = tCrB[None, None, kk, bstage]
            cute.gemm(atom, part, xh[None, None, 0], bk, part)
            atom.set(warpgroup.Field.ACCUMULATE, True)
            cute.gemm(atom, part, xl[None, None, 0], bk, part)
            cute.gemm(atom, part, xu[None, None, 0], bk, part)
            warpgroup.commit_group()

    @cute.jit
    def _head_norm(self, acc: cute.Tensor, g: cute.Tensor, tCcC: cute.Tensor, eps: Float32):
        nb = BN // 8
        for j in cutlass.range_constexpr(2):
            ss = Float32(0.0)
            for b in cutlass.range_constexpr(nb):
                for c in cutlass.range_constexpr(2):
                    v = acc[c + 2 * j + 4 * b]
                    ss = ss + v * v
            ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=1)
            ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=2)
            r = cute.math.rsqrt(ss * Float32(1.0 / DH) + eps, fastmath=True)
            for b in cutlass.range_constexpr(nb):
                i = 2 * j + 4 * b
                gp = cute.make_tensor(
                    (g.iterator + tCcC[i][1]).align(8), cute.make_layout(2)
                ).load()
                acc[i] = acc[i] * r * gp[0]
                acc[i + 1] = acc[i + 1] * r * gp[1]


def _ct(t):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=t.dim() - 1)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _gemm(epi, a, w, a2, w2, y, ys, gq, gk, qd, gw, eps, pdl, save=False, scatter=False):
    m, k = a.shape
    if m * max(k, y.shape[1]) > 2**31:
        raise ValueError("activation tensor over 2^31 elements")
    has_k2 = a2 is not None
    nk1 = k // BK
    nk2 = (a2.shape[1] + BK - 1) // BK if has_k2 else 0
    nkt = nk1 + nk2
    n_tiles = w.shape[0] // BN
    mt = (m + 63) // 64
    tiles_k = mt * n_tiles
    tiles_n = mt * ((w.shape[0] + 2 * BN - 1) // (2 * BN))
    kmode = tiles_k <= NUM_SMS or tiles_n > NUM_SMS
    bn = BN if kmode else 2 * BN
    tiles = ((m + 63) // 64) * ((w.shape[0] + bn - 1) // bn)
    splits = 1
    for s in range(2, MAX_SPLITS + 1):
        if tiles <= CLUSTER_CAP[s] and nkt // s >= 2:
            splits = s
    kper = (nkt + splits - 1) // splits
    splits = (nkt + kper - 1) // kper
    ws = y.view(-1)
    args = (
        _ct(a),
        _ct(w),
        _ct(a2 if has_k2 else a),
        _ct(w2 if has_k2 else w),
        _ct(y),
        _ct(ys if ys is not None else y),
        _ct(gq),
        _ct(gk),
        _ct(ws),
        nk1,
        nk2,
        kper,
        int(qd),
        int(gw),
        float(eps),
        _stream(),
    )
    key = ("gemm", epi, bool(save), bool(scatter), has_k2, kmode, splits, bool(pdl))
    f = _cache.get(key)
    if f is None:
        f = cute.compile(
            _X3Gemm(epi, bool(save), bool(scatter), has_k2, kmode, splits, bool(pdl)), *args
        )
        _cache[key] = f
    f(*args)


def _p2_operand(p2):
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    m, k = x_res.shape
    if k % 128 or k > 4096 or k < 128:
        raise ValueError(f"P2: K {k} not a multiple of 128 in [128, 4096]")
    a = torch.empty((m, k), dtype=torch.float32, device=x_res.device)
    yb = y_br if y_br is not None else x_res
    ga = g_a if g_a is not None else g_b
    sc = scalar if scalar is not None else g_b
    vo = v_out if v_out is not None else a
    args = (
        _ct(x_res),
        _ct(yb),
        _ct(ga),
        _ct(g_b),
        _ct(sc),
        _ct(mask),
        _ct(vo),
        _ct(a),
        float(eps),
        _stream(),
    )
    nch = k // 128
    key = ("p2", int(pro), nch if k <= 1280 else 0)
    f = _cache.get(key)
    if f is None:
        rows = _P2RowsWarp(int(pro), nch) if k <= 1280 else _P2Rows(int(pro))
        f = cute.compile(rows, *args)
        _cache[key] = f
    f(*args)
    return a


def run_qkv_norm(x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None):
    hq = int(hq)
    n = w.shape[0]
    qd = hq * DH
    gw = (n - 3 * qd) // 2
    if gw <= 0 or (n - 3 * qd) % 2 or gw % 64 or n % BN:
        raise ValueError(f"qkv_norm: N {n} != 3 HQ DH + 2 GW for HQ {hq}")
    if p2 is not None:
        x = _p2_operand(p2)
    _gemm(
        EPI_QKV,
        x,
        w,
        None,
        None,
        y,
        save,
        g_q,
        g_k,
        qd,
        gw,
        eps,
        pdl,
        save=save is not None,
        scatter=scatter,
    )


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    if w.shape[0] % 256:
        raise ValueError("gate_up: N % 256 != 0")
    if p2 is not None:
        x = _p2_operand(p2)
    _gemm(EPI_GU, x, w, None, None, h, save, h, h, 0, 0, 0.0, pdl, save=save is not None)
