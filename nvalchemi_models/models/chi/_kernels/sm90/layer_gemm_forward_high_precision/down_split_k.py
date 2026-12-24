# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_90a) named entries of the high-precision (three-term) layer forward GEMMs (``layer_gemm_forward_high_precision``), called through the op's entry table."""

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
BN = 128
EPI_PLAIN, EPI_QKV, EPI_GU = 0, 1, 2
NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
MAX_SPLITS = 8
RED_COST = -1
CLUSTER_CAP = {2: 66, 3: 36, 4: 28, 5: 20, 6: 15, 7: 13, 8: 13}

_cache = {}


P2_VEC = 8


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
        red0 = smem.allocate_tensor(Float32, cute.make_layout(16), 16)
        red1 = smem.allocate_tensor(Float32, cute.make_layout(16), 16)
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
        s = Float32(1.0)
        if const_expr(self.pro == 3):
            s = sc[0]
        if act:
            xv.store(cute.make_tensor((xr.iterator + off).align(16), vl).load())
            gbv.store(cute.make_tensor((gb.iterator + c0).align(16), vl).load())
            if const_expr(self.pro >= 2):
                yv.store(cute.make_tensor((yb.iterator + off).align(16), vl).load())
                gav.store(cute.make_tensor((ga.iterator + c0).align(16), vl).load())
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


class _P2RowsW:
    """D <= 1280: one warp per row (4 rows per CTA), lane l holding the float4 chunks l + 32 j (j < nq = D / 128) of x_res, y_br and both gains in registers; the row sums are lane partials (fixed order) reduced by a warp butterfly (no shared memory, no CTA barrier)."""

    def __init__(self, pro, nq):
        self.pro, self.nq = pro, nq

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

    @cute.jit
    def _warp_sum(self, v: Float32) -> Float32:
        for off in cutlass.range_constexpr(5):
            v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << off)
        return v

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
        cute.arch.griddepcontrol_launch_dependents()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        m = xr.shape[0]
        k = xr.shape[1]
        row = bidx * 4 + warp
        nq = self.nq
        vl = cute.make_layout(4)
        if row < m:
            inv_k = Float32(1.0) / Float32(k)
            xv = cute.make_rmem_tensor((4 * nq,), Float32)
            yv = cute.make_rmem_tensor((4 * nq,), Float32)
            gav = cute.make_rmem_tensor((4 * nq,), Float32)
            gbv = cute.make_rmem_tensor((4 * nq,), Float32)
            s = Float32(1.0)
            if const_expr(self.pro == 3):
                s = sc[0]
            live = mask[row] != 0
            for j in cutlass.range_constexpr(nq):
                c = (lane + 32 * j) * 4
                cute.make_tensor(xv.iterator + 4 * j, vl).store(
                    cute.make_tensor((xr.iterator + (row * k + c)).align(16), vl).load()
                )
                cute.make_tensor(gbv.iterator + 4 * j, vl).store(
                    cute.make_tensor((gb.iterator + c).align(16), vl).load()
                )
                if const_expr(self.pro >= 2):
                    cute.make_tensor(yv.iterator + 4 * j, vl).store(
                        cute.make_tensor((yb.iterator + (row * k + c)).align(16), vl).load()
                    )
                    cute.make_tensor(gav.iterator + 4 * j, vl).store(
                        cute.make_tensor((ga.iterator + c).align(16), vl).load()
                    )
            av = cute.make_rmem_tensor((4 * nq,), Float32)
            if const_expr(self.pro == 1):
                ss = Float32(0.0)
                for q in cutlass.range_constexpr(4 * nq):
                    ss = ss + xv[q] * xv[q]
                r = cute.math.rsqrt(self._warp_sum(ss) * inv_k + eps, fastmath=True)
                for q in cutlass.range_constexpr(4 * nq):
                    av[q] = xv[q] * r * gbv[q]
            else:
                ss = Float32(0.0)
                for q in cutlass.range_constexpr(4 * nq):
                    ss = ss + yv[q] * yv[q]
                ry = cute.math.rsqrt(self._warp_sum(ss) * inv_k + eps, fastmath=True)
                sv = Float32(0.0)
                for q in cutlass.range_constexpr(4 * nq):
                    v = xv[q] + yv[q] * ry * gav[q]
                    if const_expr(self.pro == 3):
                        v = v * s
                    xv[q] = v
                    sv = sv + v * v
                rv = cute.math.rsqrt(self._warp_sum(sv) * inv_k + eps, fastmath=True)
                for q in cutlass.range_constexpr(4 * nq):
                    av[q] = xv[q] * rv * gbv[q]
            if not live:
                av.fill(0.0)
                xv.fill(0.0)
            for j in cutlass.range_constexpr(nq):
                c = (lane + 32 * j) * 4
                cute.make_tensor((aws.iterator + (row * k + c)).align(16), vl).store(
                    cute.make_tensor(av.iterator + 4 * j, vl).load()
                )
                if const_expr(self.pro >= 2):
                    cute.make_tensor((vout.iterator + (row * k + c)).align(16), vl).store(
                        cute.make_tensor(xv.iterator + 4 * j, vl).load()
                    )


class _RowEpi:
    """Row-wise phase epilogue of split-K partial tiles (shared by the cluster reduce-scatter and the reduce launch): needs self.epi, self.save, self.scatter, self.splits."""

    @cute.jit
    def _psum(
        self, ws: cute.Tensor, off: Int32, tsz: Int32, n: cutlass.Constexpr[int]
    ) -> cute.TensorSSA:
        """n adjacent fp32 values of the partial tiles at offset off, summed over the ranks in order 0 .. splits-1."""
        v = cute.make_rmem_tensor((n,), Float32)
        v.store(cute.make_tensor((ws.iterator + off).align(4 * n), cute.make_layout(n)).load())
        for r in cutlass.range_constexpr(1, self.splits):
            v.store(
                v.load()
                + cute.make_tensor(
                    (ws.iterator + (off + r * tsz)).align(4 * n), cute.make_layout(n)
                ).load()
            )
        return v.load()

    @cute.jit
    def _row_epilogue(
        self,
        ws: cute.Tensor,
        off: Int32,
        tsz: Int32,
        row: Int32,
        vt: Int32,
        lane: Int32,
        m: Int32,
        qd: Int32,
        gw: Int32,
        eps: Float32,
        mY: cute.Tensor,
        mYS: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
    ):
        """Phase epilogue of one output row of the 128-column (virtual) tile vt from the split-K partials (one warp)."""
        n0 = vt * BN
        if const_expr(self.epi == EPI_PLAIN):
            v = self._psum(ws, off + lane * 4, tsz, 4)
            if row < m:
                cute.make_tensor(
                    (mY.iterator + cute.crd2idx((row, n0 + lane * 4), mY.layout)).align(16),
                    cute.make_layout(4),
                ).store(v)
        elif const_expr(self.epi == EPI_GU):
            g = self._psum(ws, off + lane * 2, tsz, 2)
            u = self._psum(ws, off + 64 + lane * 2, tsz, 2)
            if row < m:
                h = cute.make_rmem_tensor((2,), Float32)
                for e in cutlass.range_constexpr(2):
                    h[e] = (
                        g[e]
                        * cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-g[e], fastmath=True))
                        * u[e]
                    )
                cute.make_tensor(
                    (mY.iterator + cute.crd2idx((row, vt * 64 + lane * 2), mY.layout)).align(8),
                    cute.make_layout(2),
                ).store(h.load())
                if const_expr(self.save):
                    g0 = 256 * (vt // 2) + 64 * (vt % 2)
                    cute.make_tensor(
                        (mYS.iterator + cute.crd2idx((row, g0 + lane * 2), mYS.layout)).align(8),
                        cute.make_layout(2),
                    ).store(g)
                    cute.make_tensor(
                        (mYS.iterator + cute.crd2idx((row, g0 + 128 + lane * 2), mYS.layout)).align(
                            8
                        ),
                        cute.make_layout(2),
                    ).store(u)
        else:
            col = lane * 4
            v = cute.make_rmem_tensor((4,), Float32)
            v.store(self._psum(ws, off + col, tsz, 4))
            is_q = n0 < qd
            is_k = (n0 >= qd + gw) & (n0 < 2 * qd + gw)
            is_v = (n0 >= 2 * qd + gw) & (n0 < 3 * qd + gw)
            if const_expr(self.save):
                if (is_q | is_k) & (row < m):
                    sbase = n0
                    if is_k:
                        sbase = n0 - gw
                    cute.make_tensor(
                        (mYS.iterator + cute.crd2idx((row, sbase + col), mYS.layout)).align(16),
                        cute.make_layout(4),
                    ).store(v.load())
            if is_q | is_k:
                ss = Float32(0.0)
                for e in cutlass.range_constexpr(4):
                    ss = ss + v[e] * v[e]
                for o in cutlass.range_constexpr(5):
                    ss = ss + cute.arch.shuffle_sync_bfly(ss, offset=1 << o)
                r = cute.math.rsqrt(ss * Float32(1.0 / DH) + eps, fastmath=True)
                g4 = cute.make_rmem_tensor((4,), Float32)
                if is_q:
                    g4.store(
                        cute.make_tensor((mGq.iterator + col).align(16), cute.make_layout(4)).load()
                    )
                else:
                    g4.store(
                        cute.make_tensor((mGk.iterator + col).align(16), cute.make_layout(4)).load()
                    )
                for e in cutlass.range_constexpr(4):
                    v[e] = v[e] * r * g4[e]
            dst = n0
            if const_expr(self.scatter):
                if n0 >= qd:
                    dst = n0 + qd
                if n0 >= 2 * qd + gw:
                    dst = n0 + 2 * qd
                if n0 >= 3 * qd + gw:
                    dst = n0 + 3 * qd
            if row < m:
                cute.make_tensor(
                    (mY.iterator + cute.crd2idx((row, dst + col), mY.layout)).align(16),
                    cute.make_layout(4),
                ).store(v.load())
                if const_expr(self.scatter):
                    if is_q | is_k | is_v:
                        z = cute.make_rmem_tensor((4,), Float32)
                        z.fill(0.0)
                        cute.make_tensor(
                            (mY.iterator + cute.crd2idx((row, dst + qd + col), mY.layout)).align(
                                16
                            ),
                            cute.make_layout(4),
                        ).store(z.load())


class _X3Gemm(_RowEpi):
    """One CTA = 64 rows x bn columns over a contiguous k-block range, two consumer warpgroups (WG) each computing a 64 x 128 wgmma tile: kmode (bn = 128): the WGs take alternate k-blocks of the same tile and their partial tiles are summed WG0 + WG1 through smem; else (bn = 256): WG w computes columns [128 w, 128 w + 128) of every k-block (A loaded and streamed once for 256 columns)."""

    def __init__(self, epi, save, scatter, has_k2, kmode, splits, pdl, clustered=True):
        self.epi, self.save, self.scatter, self.has_k2 = epi, save, scatter, has_k2
        self.kmode, self.splits, self.pdl = kmode, splits, pdl
        self.clustered = clustered
        self.cbar = splits > 1 and clustered
        self.bm = 64
        self.bn = BN if kmode else 2 * BN
        self.nbh = self.bn // 64
        self.stages = 6 if kmode else 4
        self.prod_warp = 8
        self.cons_threads = 256
        self.threads = self.cons_threads + 128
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
            sA: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(a_layout)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(b_layout)], 1024]

        self.shared_storage = SharedStorage
        m = mA.shape[0]
        n_vt = mB.shape[0] // BN
        grid = [(m + self.bm - 1) // self.bm, (mB.shape[0] + self.bn - 1) // self.bn, self.splits]
        cluster = [1, 1, self.splits] if const_expr(self.cbar) else None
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
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        hb = []
        for q in cutlass.range_constexpr(self.nbh):
            vt = bn_idx * (self.bn // BN) + q // 2
            if const_expr(self.epi == EPI_GU):
                hb.append(4 * (vt // 2) + vt % 2 + 2 * (q % 2))
            else:
                hb.append(2 * vt + q % 2)

        if warp_idx > self.prod_warp:
            cute.arch.setmaxregister_decrease(40)
            if const_expr(self.cbar):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
        if warp_idx == self.prod_warp:
            cute.arch.setmaxregister_decrease(40)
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

            npre = cutlass.min(nkb, 1 if self.epi == EPI_PLAIN else 2)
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
            if const_expr(self.cbar):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()

        if warp_idx < self.prod_warp:
            cute.arch.setmaxregister_increase(232)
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
            rX2h = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX2l = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX2u = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX3h = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX3l = cute.make_rmem_tensor(a1_shape, BFloat16)
            rX3u = cute.make_rmem_tensor(a1_shape, BFloat16)
            xbufs = ((rX0h, rX0l, rX0u), (rX1h, rX1l, rX1u), (rX2h, rX2l, rX2u), (rX3h, rX3l, rX3u))
            rF = cute.make_rmem_tensor(a1_shape, Float32)
            rF1 = cute.make_rmem_tensor(a1_shape, Float32)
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
            rF1_view = thr_s2r.retile(rF1)
            fbufs = ((rF, rF_view), (rF1, rF1_view))
            acc.fill(0.0)

            bsel = 0 if const_expr(self.kmode) else wg
            nbt = self.bn // BN
            tstep = 2 if const_expr(self.kmode) else 1
            toff = wg if const_expr(self.kmode) else 0
            n_own = (nkb - toff + tstep - 1) // tstep
            nwin = (n_own + 1) // 2
            for w in cutlass.range(nwin, unroll=1):
                t0 = 2 * w * tstep + toff
                sa = pipeline.PipelineState(
                    self.stages, t0, t0 % self.stages, (t0 // self.stages) % 2
                )
                pipe.consumer_wait(sa)
                if 2 * w + 1 < n_own:
                    t1 = t0 + tstep
                    sb = pipeline.PipelineState(
                        self.stages, t1, t1 % self.stages, (t1 // self.stages) % 2
                    )
                    self._window(
                        s2r,
                        tSsA,
                        fbufs,
                        xbufs,
                        tiled_mma,
                        part,
                        tCrB,
                        pipe,
                        sa,
                        sb,
                        nbt,
                        bsel,
                        True,
                    )
                else:
                    self._window(
                        s2r,
                        tSsA,
                        fbufs,
                        xbufs,
                        tiled_mma,
                        part,
                        tCrB,
                        pipe,
                        sa,
                        sa,
                        nbt,
                        bsel,
                        False,
                    )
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
                tile = bm_idx * cute.arch.grid_dim()[1] + bn_idx
                tsz = self.bm * self.bn
                wbase = (tile * self.splits + bz) * tsz
                if holder:
                    tCcW = tiled_mma.get_slice(tidx % 128).partition_C(
                        cute.make_identity_tensor((self.bm, BN))
                    )
                    for i in cutlass.range_constexpr(nv // 2):
                        self._st2f(
                            mWS,
                            wbase + _rowp(tCcW[2 * i][0]) * self.bn + bsel * BN + tCcW[2 * i][1],
                            acc[2 * i],
                            acc[2 * i + 1],
                        )
                if const_expr(self.clustered):
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                    lane = tidx % 32
                    nwc = self.cons_threads // 32
                    rbase = tile * self.splits * tsz
                    for rr in cutlass.range(
                        bz * nwc + warp_idx, self.bm, nwc * self.splits, unroll=1
                    ):
                        for c in cutlass.range_constexpr(self.bn // BN):
                            vtc = bn_idx * nbt + c
                            if vtc < n_vt:
                                self._row_epilogue(
                                    mWS,
                                    rbase + rr * self.bn + c * BN,
                                    tsz,
                                    bm_idx * self.bm + rr,
                                    vtc,
                                    lane,
                                    m,
                                    qd,
                                    gw,
                                    eps,
                                    mY,
                                    mYS,
                                    mGq,
                                    mGk,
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
                        self._st2(
                            mY,
                            row,
                            bn_idx * 64 + col,
                            g0v
                            * cute.arch.rcp_approx(
                                Float32(1.0) + cute.math.exp(-g0v, fastmath=True)
                            )
                            * u0v,
                            g1v
                            * cute.arch.rcp_approx(
                                Float32(1.0) + cute.math.exp(-g1v, fastmath=True)
                            )
                            * u1v,
                        )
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
    def _st2f(self, t: cute.Tensor, off: Int32, v0: Float32, v1: Float32):
        """One 8-byte store of an fp32 pair at flat (even) offset off of t."""
        pr = cute.make_rmem_tensor((2,), Float32)
        pr[0] = v0
        pr[1] = v1
        cute.make_tensor((t.iterator + off).align(8), cute.make_layout(2)).store(pr.load())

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
    def _split(self, rF: cute.Tensor, xh: cute.Tensor, xl: cute.Tensor, xu: cute.Tensor):
        """Exact RNE split of the slice's fp32 A values into h + l + u (two values per bf16x2 register)."""
        npair = cute.size(rF) // 2
        pl = cute.make_layout((2, npair), stride=(1, 2))
        fp = cute.make_tensor(rF.iterator, pl)
        ub = cute.make_rmem_tensor((2,), Int32)
        ubf = cute.make_tensor(cute.recast_ptr(ub.iterator, dtype=Float32), cute.make_layout(2))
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

    @cute.jit
    def _window(
        self,
        s2r: cute.TiledCopy,
        tSsA: cute.Tensor,
        fbufs,
        xbufs,
        tiled_mma: cute.TiledMma,
        part: cute.Tensor,
        tCrB: cute.Tensor,
        pipe,
        sa,
        sb,
        nbt: Int32,
        bsel: Int32,
        two: cutlass.Constexpr[bool],
    ):
        """One <= 128-k truncating partial of this warpgroup: the k16 slices of one or two 64-k blocks (stages sa, sb; sa waited by the caller)."""
        nsl = 8 if const_expr(two) else 4
        atom = cute.make_mma_atom(tiled_mma.op)
        atom.set(warpgroup.Field.ACCUMULATE, False)
        cute.copy(s2r, tSsA[(None, None, 0, sa.index)], fbufs[0][1][(None, None, 0)])
        for q in cutlass.range_constexpr(nsl):
            st = sa if q < 4 else sb
            kk = q % 4
            if const_expr(q + 1 < nsl):
                if const_expr(q + 1 == 4):
                    pipe.consumer_wait(sb)
                stn = sa if q + 1 < 4 else sb
                cute.copy(
                    s2r,
                    tSsA[(None, None, (q + 1) % 4, stn.index)],
                    fbufs[(q + 1) % 2][1][(None, None, 0)],
                )
            nb_ = len(xbufs)
            xh, xl, xu = xbufs[q % nb_]
            if const_expr(two and q == 6):
                warpgroup.wait_group(2)
            elif const_expr(q >= nb_):
                warpgroup.wait_group(nb_ - 1)
            if const_expr(two and q == 6):
                pipe.consumer_release(sa)
            self._split(fbufs[q % 2][0], xh, xl, xu)
            warpgroup.fence()
            bk = tCrB[None, None, kk, nbt * st.index + bsel]
            cute.gemm(atom, part, xh[None, None, 0], bk, part)
            atom.set(warpgroup.Field.ACCUMULATE, True)
            cute.gemm(atom, part, xl[None, None, 0], bk, part)
            cute.gemm(atom, part, xu[None, None, 0], bk, part)
            warpgroup.commit_group()
        warpgroup.wait_group(0)
        if const_expr(two):
            pipe.consumer_release(sb)
        else:
            pipe.consumer_release(sa)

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


class _SplitReduce(_RowEpi):
    """Unclustered split-K: griddepcontrol_wait before any read)."""

    def __init__(self, epi, save, scatter, splits, pdl):
        self.epi, self.save, self.scatter, self.splits, self.pdl = epi, save, scatter, splits, pdl

    @cute.jit
    def __call__(
        self,
        mWS: cute.Tensor,
        mY: cute.Tensor,
        mYS: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        mrows: Int32,
        n_vt: Int32,
        qd: Int32,
        gw: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(mWS, mY, mYS, mGq, mGk, mrows, qd, gw, eps).launch(
            grid=[(mrows + 7) // 8, n_vt, 1], block=[256, 1, 1], stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(
        self,
        mWS: cute.Tensor,
        mY: cute.Tensor,
        mYS: cute.Tensor,
        mGq: cute.Tensor,
        mGk: cute.Tensor,
        m: Int32,
        qd: Int32,
        gw: Int32,
        eps: Float32,
    ):
        cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bx, vt, _ = cute.arch.block_idx()
        row = bx * 8 + tidx // 32
        tsz = 64 * BN
        if row < m:
            tile = (row // 64) * cute.arch.grid_dim()[1] + vt
            self._row_epilogue(
                mWS,
                tile * self.splits * tsz + (row % 64) * BN,
                tsz,
                row,
                vt,
                tidx % 32,
                m,
                qd,
                gw,
                eps,
                mY,
                mYS,
                mGq,
                mGk,
            )


def _ct(t):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=t.dim() - 1)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _gemm(epi, a, w, a2, w2, y, ys, gq, gk, qd, gw, eps, pdl, save=False, scatter=False):
    m, k = a.shape
    if m * max(k, y.shape[1], ys.shape[1] if ys is not None else 0) > 2**31:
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
    clustered = True
    if kmode:
        cost = RED_COST if epi == EPI_PLAIN or kper <= (8 if epi == EPI_QKV else 6) else 0
        best = kper
        for s in range(2, 17):
            kp = (nkt + s - 1) // s
            if tiles * s <= NUM_SMS and kp >= 2 and kp + cost < best:
                best = kp + cost
                kper, clustered = kp, False
        if not clustered:
            splits = (nkt + kper - 1) // kper
    if splits > 1:
        ws = torch.empty((tiles * splits * 64 * bn,), dtype=torch.float32, device=a.device)
    else:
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
    key = ("gemm", epi, bool(save), bool(scatter), has_k2, kmode, splits, bool(pdl), clustered)
    f = _cache.get(key)
    if f is None:
        f = cute.compile(
            _X3Gemm(epi, bool(save), bool(scatter), has_k2, kmode, splits, bool(pdl), clustered),
            *args,
        )
        _cache[key] = f
    f(*args)
    if not clustered:
        rargs = (
            _ct(ws),
            _ct(y),
            _ct(ys if ys is not None else y),
            _ct(gq),
            _ct(gk),
            m,
            w.shape[0] // BN,
            int(qd),
            int(gw),
            float(eps),
            _stream(),
        )
        rkey = ("reduce", epi, bool(save), bool(scatter), splits, bool(pdl))
        g = _cache.get(rkey)
        if g is None:
            g = cute.compile(
                _SplitReduce(epi, bool(save), bool(scatter), splits, bool(pdl)), *rargs
            )
            _cache[rkey] = g
        g(*rargs)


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
    nq = k // 128
    key = ("p2", int(pro), nq if nq <= 10 else 0)
    f = _cache.get(key)
    if f is None:
        f = cute.compile(_P2RowsW(int(pro), nq) if nq <= 10 else _P2Rows(int(pro)), *args)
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


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    k2 = w_dv.shape[1]
    _gemm(
        EPI_PLAIN, o, w_o, dmom if k2 else None, w_dv if k2 else None, y, None, y, y, 0, 0, 0.0, pdl
    )


def run_down(h, w, y, *, pdl=False):
    _gemm(EPI_PLAIN, h, w, None, None, y, None, y, y, 0, 0, 0.0, pdl)
