# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

"""SM80 GEMMs of the default-precision layer with fused epilogues: attention output + direction-value readout, MLP gate / up with SwiGLU, MLP down.

The kernel is adapted from CUTLASS v4.4.2,
commit da5e086dab31d63815acafdac9a9c5893b1c69e2,
examples/python/CuTeDSL/ampere/tensorop_gemm.py::TensorOpGemm.kernel.
Our _Gemm keeps that kernel's shared-memory layouts, tiled copies and tiled-MMA partitioning, and adds the fused epilogues (fp32,
qkv, gate / up), the preparation kernel and the shape planner.
The inherited notice is reproduced in .licenses/CUTLASS-BSD-3-Clause.txt.
"""

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from refusal import BundleUnsupported

DH = 128
BLK = 128
NB = 64
CD = 24

EPI_F32, EPI_QKV, EPI_GU = 0, 1, 2
_I32_LIMIT = 2**31


@cute.jit
def _block_sum(val: Float32, red: cute.Tensor, nw: cutlass.Constexpr, warp, lane):
    """Fixed-order CTA sum: butterfly within each warp, then every thread adds the warp partials 0, 1, ... in order (a short broadcast chain; a second butterfly for the widest rows)."""
    w = cute.arch.warp_reduction_sum(val)
    if lane == 0:
        red[warp] = w
    cute.arch.sync_threads()
    t = Float32(0.0)
    if cutlass.const_expr(nw <= 16):
        t = red[0]
        for i in cutlass.range_constexpr(1, nw):
            t = t + red[i]
    else:
        if lane < nw:
            t = red[lane]
        t = cute.arch.warp_reduction_sum(t)
    return t


@cute.kernel
def _prep_kernel(
    mX: cute.Tensor,
    mY: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mS: cute.Tensor,
    mMask: cute.Tensor,
    mV: cute.Tensor,
    mA: cute.Tensor,
    eps: Float32,
    pro: cutlass.Constexpr,
    K: cutlass.Constexpr,
):
    nw = K // 128
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = cutlass.utils.SmemAllocator()
    red1 = smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
    red2 = smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
    inv_k = Float32(1.0 / K)
    live = mMask[row] != 0
    x = cute.local_tile(mX[row, None], (4,), (tidx,)).load()
    gb = cute.local_tile(mGb, (4,), (tidx,)).load()
    vv = cute.make_rmem_tensor((4,), Float32)
    if cutlass.const_expr(pro >= 2):
        y = cute.local_tile(mY[row, None], (4,), (tidx,)).load()
        ga = cute.local_tile(mGa, (4,), (tidx,)).load()
        sc = Float32(1.0)
        if cutlass.const_expr(pro == 3):
            sc = mS[0]
        ss1 = _block_sum(
            (y * y).reduce(cute.ReductionOp.ADD, Float32(0.0), 0), red1, nw, warp, lane
        )
        r1 = cute.math.rsqrt(ss1 * inv_k + eps, fastmath=True)
        v = x + (y * r1) * ga
        if cutlass.const_expr(pro == 3):
            v = v * sc
        vv.store(v)
        for i in cutlass.range_constexpr(4):
            vv[i] = vv[i] if live else Float32(0.0)
        cute.autovec_copy(vv, cute.local_tile(mV[row, None], (4,), (tidx,)))
    else:
        vv.store(x)
    v2 = vv.load()
    ss2 = _block_sum((v2 * v2).reduce(cute.ReductionOp.ADD, Float32(0.0), 0), red2, nw, warp, lane)
    r2 = cute.math.rsqrt(ss2 * inv_k + eps, fastmath=True)
    af = cute.make_rmem_tensor((4,), Float32)
    af.store((v2 * r2) * gb)
    for i in cutlass.range_constexpr(4):
        af[i] = af[i] if live else Float32(0.0)
    cute.local_tile(mA[row, None], (4,), (tidx,)).store(af.load().to(BFloat16))


@cute.jit
def _prep_host(
    mX: cute.Tensor,
    mY,
    mGa,
    mGb: cute.Tensor,
    mS,
    mMask: cute.Tensor,
    mV,
    mA: cute.Tensor,
    eps: Float32,
    stream,
    pro: cutlass.Constexpr,
    K: cutlass.Constexpr,
):
    M = mX.shape[0]
    _prep_kernel(mX, mY, mGa, mGb, mS, mMask, mV, mA, eps, pro, K).launch(
        grid=[M, 1, 1], block=[K // 4, 1, 1], stream=stream
    )


class _Gemm:
    def __init__(
        self,
        epi,
        bm,
        bn,
        bk,
        stages,
        atom_m,
        atom_n,
        seg2=False,
        scatter=False,
        save=False,
        split=False,
        direct_f32=False,
        full_m=False,
        no_rot=False,
    ):
        self.no_rot = no_rot
        self.split = split
        self.epi = epi
        self.bM, self.bN, self.bK = bm, bn, bk
        self.stages = stages
        self.atom_m, self.atom_n = atom_m, atom_n
        self.num_threads = atom_m * atom_n * 32
        self.nwarps = atom_m * atom_n
        self.seg2 = seg2
        self.scatter = scatter
        self.save = save
        self.direct_f32 = direct_f32
        self.full_m = full_m
        self.cpad = 8

    def _smem_layout_ab(self, rows):
        major = min(self.bK, 64)
        swizzle_bits = min(int(math.log2(major * 16 // 128)), 3)
        swizzle = cute.make_swizzle(swizzle_bits, 4, 3)
        atom = cute.make_layout((8, major), stride=(major, 1))
        layout = cute.tile_to_shape(atom, (rows, self.bK, self.stages), (0, 1, 2))
        return layout, swizzle

    def _g2s_copy(self, atom):
        cpr = self.bK // 8
        thread_layout = cute.make_layout((self.num_threads // cpr, cpr), stride=(cpr, 1))
        value_layout = cute.make_layout((1, 8))
        return cute.make_tiled_copy_tv(atom, thread_layout, value_layout)

    @cute.jit
    def _issue(
        self,
        i,
        stage,
        kt0,
        rot,
        nkt,
        KT1,
        mt,
        nt,
        M,
        tiled_copy_A,
        tiled_copy_B,
        thr_copy_B,
        tAgA,
        tAsA,
        tApA,
        tBgB,
        tBsB,
        mA2,
        mB2,
        sA,
        a2_row,
        a2_col,
    ):
        BM, BN, BK = self.bM, self.bN, self.bK
        ir = i + rot
        if ir >= nkt:
            ir = ir - nkt
        g = kt0 + ir
        if cutlass.const_expr(self.seg2):
            if g < KT1:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, g],
                    tAsA[None, None, None, stage],
                    pred=tApA,
                )
                cute.copy(tiled_copy_B, tBgB[None, None, None, g], tBsB[None, None, None, stage])
            else:
                g2 = g - KT1
                gB2 = cute.local_tile(mB2, (BN, BK), (nt, g2))
                tBgB2 = thr_copy_B.partition_S(gB2)
                cute.copy(tiled_copy_B, tBgB2, tBsB[None, None, None, stage])
                rows_per_pass = self.num_threads // (BK // 8)
                for p in cutlass.range_constexpr(BM // rows_per_pass):
                    r = p * rows_per_pass + a2_row
                    grow = mt * BM + r
                    if grow < M:
                        src = cute.local_tile(
                            mA2[grow, None], (8,), (g2 * (BK // 8) + a2_col // 8,)
                        )
                        vals = src.load().to(BFloat16)
                        dst = cute.local_tile(sA[r, None, stage], (8,), (a2_col // 8,))
                        dst.store(vals)
        else:
            cute.copy(
                tiled_copy_A, tAgA[None, None, None, g], tAsA[None, None, None, stage], pred=tApA
            )
            cute.copy(tiled_copy_B, tBgB[None, None, None, g], tBsB[None, None, None, stage])

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mA2,
        mB2,
        mOut: cute.Tensor,
        mSave,
        mGq,
        mGk,
        hq: Int32,
        gw: Int32,
        eps: Float32,
        kt_split: Int32,
        n_split: Int32,
        m_fast: Int32,
        stream,
    ):
        sA_layout, sA_swizzle = self._smem_layout_ab(self.bM)
        sB_layout, sB_swizzle = self._smem_layout_ab(self.bN)
        atom_async_copy = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        tiled_copy_A = self._g2s_copy(atom_async_copy)
        tiled_copy_B = self._g2s_copy(atom_async_copy)
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.atom_m, self.atom_n, 1)),
            permutation_mnk=(self.atom_m * 16, self.atom_n * 16, 16),
        )
        M = mA.shape[0]
        N = mB.shape[0]
        nmt = (M + self.bM - 1) // self.bM
        nnt = N // self.bN
        gx = nnt
        gy = nmt
        if m_fast != 0:
            gx = nmt
            gy = nnt
        self.kernel(
            mA,
            mB,
            mA2,
            mB2,
            mOut,
            mSave,
            mGq,
            mGk,
            hq,
            gw,
            eps,
            kt_split,
            m_fast,
            sA_layout,
            sA_swizzle,
            sB_layout,
            sB_swizzle,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(grid=[gx, gy, n_split], block=[self.num_threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mA2,
        mB2,
        mOut: cute.Tensor,
        mSave,
        mGq,
        mGk,
        hq: Int32,
        gw: Int32,
        eps: Float32,
        kt_split: Int32,
        m_fast: Int32,
        sA_layout: cute.Layout,
        sA_swizzle: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swizzle: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        BM, BN, BK = self.bM, self.bN, self.bK
        stages = self.stages
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        mt = bidy
        nt = bidx
        if m_fast != 0:
            mt = bidx
            nt = bidy
        M = mA.shape[0]
        K = mA.shape[1]
        KT1 = K // BK
        KTt = KT1
        if cutlass.const_expr(self.seg2):
            KTt = KT1 + mA2.shape[1] // BK
        kt0 = bidz * kt_split
        nkt = kt_split
        if KTt - kt0 < nkt:
            nkt = KTt - kt0
        rot = (nt + mt) % nkt
        if cutlass.const_expr(self.no_rot):
            rot = 0

        gA = cute.local_tile(mA, (BM, BK), (mt, None))
        if cutlass.const_expr(self.epi == EPI_GU):
            half = BN // 2
            ks = mB.stride[0]
            nj = mB.shape[0] // (2 * BLK)
            bview = cute.make_tensor(
                mB.iterator,
                cute.make_layout(
                    ((half, 2), mB.shape[1], (BLK // half, nj)),
                    stride=((ks, BLK * ks), 1, (half * ks, 2 * BLK * ks)),
                ),
            )
            gB = cute.local_tile(bview[None, None, nt], (BN, BK), (0, None))
        else:
            gB = cute.local_tile(mB, (BN, BK), (nt, None))
        cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (BM, BK), (mt, None))

        sC_layout = cute.make_layout((BM, BN), stride=(BN + self.cpad, 1))

        @cute.struct
        class SharedStorageAB:
            a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 128]

        @cute.struct
        class SharedStorageC:
            c: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sC_layout)], 128]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(
            max(SharedStorageAB.size_in_bytes(), SharedStorageC.size_in_bytes()), byte_alignment=128
        )
        sA = SharedStorageAB(storage).a.get_tensor(sA_layout, swizzle=sA_swizzle)
        sB = SharedStorageAB(storage).b.get_tensor(sB_layout, swizzle=sB_swizzle)
        sC = SharedStorageC(storage).c.get_tensor(sC_layout)

        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)
        tAcA = thr_copy_A.partition_S(cA)

        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in range(tApA.shape[0]):
            for m in range(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], M)

        a2_row = tidx // (BK // 8)
        a2_col = (tidx % (BK // 8)) * 8

        if cutlass.const_expr(not self.full_m and not (self.epi == EPI_QKV and BM == 48)):
            tAsA.fill(0)
            cute.arch.sync_threads()
        for s in cutlass.range_constexpr(stages - 1):
            if s < nkt:
                self._issue(
                    s,
                    s,
                    kt0,
                    rot,
                    nkt,
                    KT1,
                    mt,
                    nt,
                    M,
                    tiled_copy_A,
                    tiled_copy_B,
                    thr_copy_B,
                    tAgA,
                    tAsA,
                    tApA,
                    tBgB,
                    tBsB,
                    mA2,
                    mB2,
                    sA,
                    a2_row,
                    a2_col,
                )
            cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.epi == EPI_QKV and not self.split):
            gwt_p = gw // DH
            g4 = cute.make_rmem_tensor((4,), Float32)
            if nt >= hq + gwt_p and nt < 2 * hq + gwt_p:
                cute.autovec_copy(cute.local_tile(mGk, (4,), (tidx % 32,)), g4)
            else:
                cute.autovec_copy(cute.local_tile(mGq, (4,), (tidx % 32,)), g4)

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCsC = thr_mma.partition_C(sC)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrC = tiled_mma.make_fragment_C(tCsC)
        tCrC.fill(0.0)

        atom_s2r = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        tiled_s2r_A = cute.make_tiled_copy_A(atom_s2r, tiled_mma)
        tiled_s2r_B = cute.make_tiled_copy_B(atom_s2r, tiled_mma)
        thr_s2r_A = tiled_s2r_A.get_slice(tidx)
        thr_s2r_B = tiled_s2r_B.get_slice(tidx)
        tCsA_v = thr_s2r_A.partition_S(sA)
        tCrA_v = thr_s2r_A.retile(tCrA)
        tCsB_v = thr_s2r_B.partition_S(sB)
        tCrB_v = thr_s2r_B.retile(tCrB)

        smem_pipe_read = 0
        smem_pipe_write = stages - 1
        tCsA_p = tCsA_v[None, None, None, smem_pipe_read]
        tCsB_p = tCsB_v[None, None, None, smem_pipe_read]
        num_k_block = cute.size(tCrA, mode=[2])

        cute.arch.cp_async_wait_group(stages - 2)
        cute.arch.sync_threads()
        cute.copy(tiled_s2r_A, tCsA_p[None, None, 0], tCrA_v[None, None, 0])
        cute.copy(tiled_s2r_B, tCsB_p[None, None, 0], tCrB_v[None, None, 0])

        k_next = stages - 1
        for k_tile in range(nkt):
            for k_block in cutlass.range(num_k_block, unroll_full=True):
                if k_block == num_k_block - 1:
                    tCsA_p = tCsA_v[None, None, None, smem_pipe_read]
                    tCsB_p = tCsB_v[None, None, None, smem_pipe_read]
                    cute.arch.cp_async_wait_group(stages - 2)
                    cute.arch.sync_threads()
                k_block_next = (k_block + 1) % num_k_block
                cute.copy(
                    tiled_s2r_A, tCsA_p[None, None, k_block_next], tCrA_v[None, None, k_block_next]
                )
                cute.copy(
                    tiled_s2r_B, tCsB_p[None, None, k_block_next], tCrB_v[None, None, k_block_next]
                )
                if k_block == 0:
                    if k_next < nkt:
                        self._issue(
                            k_next,
                            smem_pipe_write,
                            kt0,
                            rot,
                            nkt,
                            KT1,
                            mt,
                            nt,
                            M,
                            tiled_copy_A,
                            tiled_copy_B,
                            thr_copy_B,
                            tAgA,
                            tAsA,
                            tApA,
                            tBgB,
                            tBsB,
                            mA2,
                            mB2,
                            sA,
                            a2_row,
                            a2_col,
                        )
                    k_next = k_next + 1
                    cute.arch.cp_async_commit_group()
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == stages:
                        smem_pipe_read = 0
                cute.gemm(
                    tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC
                )

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        m0 = mt * BM
        if cutlass.const_expr(self.direct_f32):
            ld32 = mOut.layout.stride[0]
            prow0 = bidz * M
            gC = cute.make_tensor(
                (mOut.iterator + (prow0 + m0) * ld32 + nt * BN).align(16),
                cute.make_layout((BM, BN), stride=(ld32, 1)),
            )
            tCgC = thr_mma.partition_C(gC)
            cute.autovec_copy(tCrC, tCgC)
        else:
            cute.autovec_copy(tCrC, tCsC)
            cute.arch.sync_threads()
        warp = tidx // 32
        lane = tidx % 32

        if cutlass.const_expr(self.split or self.epi == EPI_F32):
            if cutlass.const_expr(not self.direct_f32):
                VPL = BN // 32
                gcol = nt * BN + lane * VPL
                if cutlass.const_expr(self.epi == EPI_GU):
                    half = BN // 2
                    j = nt // (BLK // half)
                    s = nt - (BLK // half) * j
                    gcol = j * (2 * BLK) + s * half + (lane // 16) * BLK + (lane % 16) * VPL
                for rr in cutlass.range_constexpr(BM // self.nwarps):
                    r = rr * self.nwarps + warp
                    grow = m0 + r
                    if grow < M:
                        x = cute.local_tile(sC[r, None], (VPL,), (lane,)).load()
                        cute.local_tile(mOut[bidz * M + grow, None], (VPL,), (gcol // VPL,)).store(
                            x
                        )
        elif cutlass.const_expr(self.epi == EPI_QKV):
            gwt = gw // DH
            is_q = nt < hq
            is_k = (nt >= hq + gwt) and (nt < 2 * hq + gwt)
            dcol = nt * DH
            zcol = Int32(-1)
            if cutlass.const_expr(self.scatter):
                if nt < hq:
                    zcol = dcol + hq * DH
                elif nt < hq + gwt:
                    dcol = dcol + hq * DH
                elif nt < 2 * hq + gwt:
                    dcol = dcol + hq * DH
                    zcol = dcol + hq * DH
                elif nt < 3 * hq + gwt:
                    dcol = dcol + 2 * hq * DH
                    zcol = dcol + hq * DH
                else:
                    dcol = dcol + 3 * hq * DH
            scol = nt * DH
            if is_k:
                scol = (nt - gwt) * DH
            gv = g4.load()
            z16 = cute.make_rmem_tensor((4,), BFloat16)
            z16.fill(0.0)
            rpw = BM // self.nwarps
            G = min(4, rpw)
            for gi in cutlass.range(rpw // G, unroll=1):
                xs = []
                for j in cutlass.range_constexpr(G):
                    xs.append(  # noqa: PERF401
                        cute.local_tile(
                            sC[(gi * G + j) * self.nwarps + warp, None], (4,), (lane,)
                        ).load()
                    )  # noqa: PERF401
                if cutlass.const_expr(self.save):
                    if is_q or is_k:
                        for j in cutlass.range_constexpr(G):
                            grow = m0 + (gi * G + j) * self.nwarps + warp
                            if grow < M:
                                cute.local_tile(mSave[grow, None], (4,), (scol // 4 + lane,)).store(
                                    xs[j]
                                )
                if cutlass.const_expr(self.scatter):
                    if zcol >= 0:
                        for j in cutlass.range_constexpr(G):
                            grow = m0 + (gi * G + j) * self.nwarps + warp
                            if grow < M:
                                cute.autovec_copy(
                                    z16,
                                    cute.local_tile(mOut[grow, None], (4,), (zcol // 4 + lane,)),
                                )
                if is_q or is_k:
                    sss = []
                    for j in cutlass.range_constexpr(G):
                        sss.append(  # noqa: PERF401
                            cute.arch.warp_reduction_sum(  # noqa: PERF401
                                (xs[j] * xs[j]).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                            )
                        )
                    for j in cutlass.range_constexpr(G):
                        grow = m0 + (gi * G + j) * self.nwarps + warp
                        rs = cute.math.rsqrt(sss[j] * Float32(1.0 / DH) + eps, fastmath=True)
                        yv = (xs[j] * rs) * gv
                        if grow < M:
                            cute.local_tile(mOut[grow, None], (4,), (dcol // 4 + lane,)).store(
                                yv.to(BFloat16)
                            )
                else:
                    for j in cutlass.range_constexpr(G):
                        grow = m0 + (gi * G + j) * self.nwarps + warp
                        if grow < M:
                            cute.local_tile(mOut[grow, None], (4,), (dcol // 4 + lane,)).store(
                                xs[j].to(BFloat16)
                            )
        else:
            half = BN // 2
            j = nt // (BLK // half)
            s = nt - (BLK // half) * j
            hcol = j * BLK + s * half
            vpl_h = half // 32
            sl = lane % (32 // 2)
            sh = lane // (32 // 2)
            vpl_s = BN // 32
            wrow = j * (2 * BLK) + s * half + sh * BLK + sl * vpl_s
            for rr in cutlass.range_constexpr(BM // self.nwarps):
                r = rr * self.nwarps + warp
                grow = m0 + r
                if grow < M:
                    srow = sC[r, None]
                    gfr = cute.make_rmem_tensor((vpl_h,), Float32)
                    cute.autovec_copy(cute.local_tile(srow, (vpl_h,), (lane,)), gfr)
                    ut = cute.local_tile(srow, (vpl_h,), (lane + 32,)).load()
                    h = _silu_mul(gfr, ut, vpl_h)
                    cute.local_tile(mOut[grow, None], (vpl_h,), (hcol // vpl_h + lane,)).store(
                        h.to(BFloat16)
                    )
                    if cutlass.const_expr(self.save):
                        xs = cute.local_tile(srow, (vpl_s,), (lane,)).load()
                        cute.local_tile(mSave[grow, None], (vpl_s,), (wrow // vpl_s,)).store(
                            xs.to(BFloat16)
                        )


@cute.jit
def _silu_mul(gfr: cute.Tensor, ut, n: cutlass.Constexpr):
    sig = cute.make_rmem_tensor((n,), Float32)
    for e in cutlass.range_constexpr(n):
        gg = gfr[e]
        sig[e] = gg / (Float32(1.0) + cute.math.exp(-gg, fastmath=True))
    return sig.load() * ut


_cache = {}
_NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _fm(dtype, ncols, align=16):
    """(M dynamic, ncols static) row-major."""
    return make_fake_tensor(dtype, (cute.sym_int(), ncols), stride=(ncols, 1), assumed_align=align)


def _fs(dtype, shape, align=16):
    """fully static row-major."""
    if len(shape) == 1:
        return make_fake_tensor(dtype, shape, stride=(1,), assumed_align=align)
    return make_fake_tensor(dtype, shape, stride=(shape[1], 1), assumed_align=align)


def _get_prep(pro, k):
    key = ("prep", pro, k)
    fn = _cache.get(key)
    if fn is None:
        fY = _fm(Float32, k) if pro >= 2 else None
        fGa = _fs(Float32, (k,)) if pro >= 2 else None
        fS = _fs(Float32, (1,), 4) if pro == 3 else None
        fV = _fm(Float32, k) if pro >= 2 else None
        fMask = make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,), assumed_align=4)
        fn = cute.compile(
            _prep_host,
            _fm(Float32, k),
            fY,
            fGa,
            _fs(Float32, (k,)),
            fS,
            fMask,
            fV,
            _fm(BFloat16, k),
            Float32(1e-6),
            _stream(),
            pro,
            k,
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def _get_gemm(
    epi,
    cfg,
    n,
    k,
    k2,
    ny,
    ns,
    scatter=False,
    save=False,
    split=False,
    direct_f32=False,
    full_m=False,
):
    seg2 = k2 > 0
    key = ("gemm", epi, cfg, n, k, k2, ny, ns, scatter, save, split, direct_f32, full_m)
    fn = _cache.get(key)
    if fn is None:
        g = _Gemm(
            epi,
            *cfg[:6],
            seg2=seg2,
            scatter=scatter,
            save=save,
            split=split,
            direct_f32=direct_f32,
            full_m=full_m,
            no_rot=len(cfg) > 6 and cfg[6] == "in_order",
        )
        fA = _fm(BFloat16, k)
        fB = _fs(BFloat16, (n, k))
        fA2 = _fm(Float32, k2) if seg2 else None
        fB2 = _fs(BFloat16, (n, k2)) if seg2 else None
        if split or epi == EPI_F32:
            fOut, fSave = _fm(Float32, n), None
        elif epi == EPI_QKV:
            fOut, fSave = _fm(BFloat16, ny), (_fm(Float32, ns) if save else None)
        else:
            fOut, fSave = _fm(BFloat16, ny), (_fm(BFloat16, n) if save else None)
        fGq = _fs(Float32, (DH,)) if (epi == EPI_QKV and not split) else None
        fGk = _fs(Float32, (DH,)) if (epi == EPI_QKV and not split) else None
        fn = cute.compile(
            g,
            fA,
            fB,
            fA2,
            fB2,
            fOut,
            fSave,
            fGq,
            fGk,
            Int32(0),
            Int32(0),
            Float32(0.0),
            Int32(1),
            Int32(1),
            Int32(1),
            _stream(),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


_CFGS = {
    (16, 128): (16, 128, 64, 4, 1, 4),
    (32, 128): (32, 128, 64, 4, 1, 4),
    (64, 128): (64, 128, 64, 3, 2, 2),
    (128, 128): (128, 128, 32, 4, 2, 2),
    (32, 64): (32, 64, 64, 4, 2, 2),
    (64, 64): (64, 64, 64, 4, 2, 2),
}


_DEEP_STAGES = {(16, 128): 8, (32, 128): 6, (64, 128): 5, (32, 64): 8, (64, 64): 6}


def _plan(m, n, k, k2, epi):
    """Tile config + split-K factor."""

    def tiles_of(bm, bn):
        return ((m + bm - 1) // bm) * (n // bn)

    if epi == EPI_F32:
        if k2:
            cfg = (128, 128, 32, 4, 2, 2) if m >= 512 else (64, 128, 32, 6, 2, 2)
        else:
            big = m >= 512 or (m >= 256 and k >= 4096) or (m >= 128 and k >= 8192)
            cfg = (128, 128, 32, 4, 2, 2) if big else (64, 128, 64, 3, 2, 2)
        tiles = tiles_of(cfg[0], cfg[1])
        kt = (k + k2) // cfg[2]
        split = 1
        if tiles < _NUM_SMS:
            split = max(1, min(_NUM_SMS // tiles, kt // 2))
            kts = (kt + split - 1) // split
            split = (kt + kts - 1) // kts
        return cfg, split, kt
    if m >= 512:
        cfg = _CFGS[(128, 128)]
        return cfg, 1, k // cfg[2]
    if tiles_of(64, 128) > 2 * _NUM_SMS + 8:
        cfg = (128, 128, 32, 4, 2, 4)
        return cfg, 1, k // cfg[2]
    bns = (128,) if epi == EPI_QKV else (64, 128)
    best = None
    for bn in bns:
        for bm in (16, 32, 64):
            if (bm, bn) not in _CFGS:
                continue
            cost = -(-tiles_of(bm, bn) // _NUM_SMS) * (9.3 + 0.11 * bm * bn / 128)
            if (
                best is None
                or cost < best[0] - 1e-9
                or (abs(cost - best[0]) < 1e-9 and bn > best[2])
            ):
                best = (cost, bm, bn)
    cfg = _CFGS[(best[1], best[2])]
    if tiles_of(best[1], best[2]) <= _NUM_SMS:
        cfg = cfg[:3] + (_DEEP_STAGES[(best[1], best[2])],) + cfg[4:]
    return cfg, 1, k // cfg[2]


def _m_fast(m, bm):
    return 1 if (m + bm - 1) // bm <= 8 else 0


def _launch(epi, a, w, a2, w2, out, save, gq, gk, hq, gw, eps, ny, ns, scatter):
    m, k = a.shape
    n = w.shape[0]
    k2 = 0 if w2 is None else w2.shape[1]
    cfg, split, kt = _plan(m, n, k, k2, epi)
    mf = _m_fast(m, cfg[0])
    if epi == EPI_QKV:
        mf = 0
    full_m = (not scatter) or (m % cfg[0] == 0)
    direct_f32 = epi == EPI_F32 and m % cfg[0] == 0
    if split == 1:
        fn = _get_gemm(
            epi,
            cfg,
            n,
            k,
            k2,
            ny,
            ns,
            scatter=scatter,
            save=save is not None,
            direct_f32=direct_f32,
            full_m=full_m,
        )
        fn(a, w, a2, w2, out, save, gq, gk, hq, gw, eps, kt, 1, mf)
        return
    raise BundleUnsupported(
        f"small_m_gemm_fwd sm80: no split-K route in layer_fwd_prologue_rows (m={m} n={n} k={k}; split-K shapes are outside the release envelope)",
        "small_m_fwd_sm80_splitk",
    )


def _p2_operand(p2):
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    pro = int(pro)
    if pro not in (1, 2, 3):
        raise ValueError("PRO out of scope")
    M, K = x_res.shape
    if K % 128 != 0 or K > 4096 or M % 16 != 0 or M < 16 or M * K > _I32_LIMIT:
        raise ValueError("P2 shape out of scope")
    a = torch.empty((M, K), dtype=torch.bfloat16, device=x_res.device)
    fn = _get_prep(pro, K)
    fn(
        x_res,
        y_br if pro >= 2 else None,
        g_a if pro >= 2 else None,
        g_b,
        scalar if pro == 3 else None,
        mask,
        v_out if pro >= 2 else None,
        a,
        float(eps),
    )
    return a


def _f32_phase(a, w, a2, w2, y):
    m, k = a.shape
    n = w.shape[0]
    if k % 64 or k > 16384 or n % 128 or n > 32768 or m % 16 or m < 16 or w.shape[1] != k:
        raise ValueError("gemm shape out of scope")
    if tuple(y.shape) != (m, n) or m * max(k, n) > _I32_LIMIT:
        raise ValueError("gemm output shape / int32 scope")
    if w2 is not None and (
        w2.shape[1] % 32 or tuple(a2.shape) != (m, w2.shape[1]) or w2.shape[0] != n
    ):
        raise ValueError("o_dv tail shape out of scope")
    _launch(EPI_F32, a, w, a2, w2, y, None, None, None, 0, 0, 0.0, n, 0, False)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    if w_dv.shape[1]:
        _f32_phase(o, w_o, dmom, w_dv, y)
    else:
        _f32_phase(o, w_o, None, None, y)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    if p2 is not None:
        x = _p2_operand(p2)
    m, k = x.shape
    n = w.shape[0]
    if n % 256 or n > 32768 or k % 64 or k > 16384 or m % 16 or m < 16 or w.shape[1] != k:
        raise ValueError("gate_up shape out of scope")
    if tuple(h.shape) != (m, n // 2) or (save is not None and tuple(save.shape) != (m, n)):
        raise ValueError("gate_up output shape")
    if m * n > _I32_LIMIT or m * k > _I32_LIMIT:
        raise ValueError("gate_up int32 scope")
    _launch(EPI_GU, x, w, None, None, h, save, None, None, 0, 0, 0.0, n // 2, n, False)


def run_down(h, w, y, *, pdl=False):
    _f32_phase(h, w, None, None, y)
