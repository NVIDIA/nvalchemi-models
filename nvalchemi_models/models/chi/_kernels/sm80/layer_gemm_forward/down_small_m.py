# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

"""SM80 MLP down projection of the default-precision layer, k-group variant: y = h @ W_down^T in fp32 for the shape classes the down entry routes here.

The kernel is adapted from CUTLASS v4.4.2,
commit da5e086dab31d63815acafdac9a9c5893b1c69e2,
examples/python/CuTeDSL/ampere/tensorop_gemm.py::TensorOpGemm.kernel.
Our DownGemm keeps that kernel's shared-memory layouts, tiled copies and tiled-MMA partitioning, and changes the k-group accumulation,
the k-split reduce kernel and the shape planner.
The inherited notice is reproduced in .licenses/CUTLASS-BSD-3-Clause.txt.
"""

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

_I32_LIMIT = 2**31


class DownGemm:
    """chunk: per-k-tile zero-start tensor-core chains summed into the fp32 master with RN adds (needs a second accumulator set: warp tiles up to 64 x 32); otherwise one chain over the CTA's k range (64 x 64 warp tiles)."""

    def __init__(
        self,
        bm,
        bn,
        bk,
        stages,
        wm,
        wn,
        chunk,
        direct,
        kg=1,
        inter=False,
        split=False,
        group_m=1,
        full_m=False,
        full_n=True,
    ):
        if not (bm % (wm * 16) == 0 and bn % (wn * 8) == 0 and bk % (16 * kg) == 0):
            raise AssertionError(
                "assertion failed: bm % (wm * 16) == 0 and bn % (wn * 8) == 0 and (bk % (16 * kg) == 0)"
            )
        self.bM, self.bN, self.bK = bm, bn, bk
        self.stages = stages
        self.wm, self.wn = wm, wn
        self.kg = kg
        self.mthr = wm * wn * 32
        self.nthr = wm * wn * 32 * kg
        self.nwarps = wm * wn * kg
        self.split = split
        self.group_m = group_m
        self.chunk = chunk
        self.direct = direct
        self.full_m = full_m
        self.full_n = full_n
        self.pn = 16 if (bn // wn) % 16 == 0 else 8
        if not (full_n or direct):
            raise AssertionError("assertion failed: full_n or direct")
        self.inter = inter
        self.cpad = 4

    def _smem_layout_ab(self, rows):
        major = min(self.bK, 64)
        swizzle_bits = min(int(math.log2(major * 16 // 128)), 3)
        swizzle = cute.make_swizzle(swizzle_bits, 4, 3)
        atom = cute.make_layout((8, major), stride=(major, 1))
        layout = cute.tile_to_shape(atom, (rows, self.bK, self.stages), (0, 1, 2))
        return layout, swizzle

    def _g2s_copy(self, rows):
        cpr = self.bK // 8
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        thr = cute.make_layout((self.nthr // cpr, cpr), stride=(cpr, 1))
        return cute.make_tiled_copy_tv(atom, thr, cute.make_layout((1, 8)))

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        kt_split: Int32,
        n_split: Int32,
        stream,
    ):
        sA_layout, sA_swizzle = self._smem_layout_ab(self.bM)
        sB_layout, sB_swizzle = self._smem_layout_ab(self.bN)
        tiled_copy_A = self._g2s_copy(self.bM)
        tiled_copy_B = self._g2s_copy(self.bN)
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * self.pn, 16),
        )
        M = mA.shape[0]
        N = mB.shape[0]
        m_tiles = (M + self.bM - 1) // self.bM
        n_groups = (m_tiles + self.group_m - 1) // self.group_m
        n_tiles = (N + self.bN - 1) // self.bN
        grid = [self.group_m, n_tiles, n_groups * n_split]
        if cutlass.const_expr(not self.split):
            grid = [m_tiles * n_tiles, 1, 1]
        self.kernel(
            mA,
            mB,
            mOut,
            kt_split,
            n_split,
            sA_layout,
            sA_swizzle,
            sB_layout,
            sB_swizzle,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(grid=grid, block=[self.nthr, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        kt_split: Int32,
        n_split: Int32,
        sA_layout: cute.Layout,
        sA_swizzle: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swizzle: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        _BM, BN, _BK = self.bM, self.bN, self.bK
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        M = mA.shape[0]
        if cutlass.const_expr(not self.split):
            n_tiles = (mB.shape[0] + BN - 1) // BN
            mt = bx // n_tiles
            self._tile(
                mA,
                mB,
                mOut,
                kt_split,
                n_split,
                sA_layout,
                sA_swizzle,
                sB_layout,
                sB_swizzle,
                tiled_copy_A,
                tiled_copy_B,
                tiled_mma,
                tidx,
                mt,
                bx - mt * n_tiles,
                0,
                M,
            )
        else:
            self._kernel_split(
                mA,
                mB,
                mOut,
                kt_split,
                n_split,
                sA_layout,
                sA_swizzle,
                sB_layout,
                sB_swizzle,
                tiled_copy_A,
                tiled_copy_B,
                tiled_mma,
                tidx,
                bx,
                by,
                bz,
                M,
            )

    @cute.jit
    def _kernel_split(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        kt_split: Int32,
        n_split: Int32,
        sA_layout: cute.Layout,
        sA_swizzle: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swizzle: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tidx: Int32,
        bx: Int32,
        by: Int32,
        bz: Int32,
        M: Int32,
    ):
        BM = self.bM
        m_tiles = (M + BM - 1) // BM
        n_groups = (m_tiles + self.group_m - 1) // self.group_m
        s_idx = bz // n_groups
        mt = (bz - s_idx * n_groups) * self.group_m + bx
        if mt < m_tiles:
            self._tile(
                mA,
                mB,
                mOut,
                kt_split,
                n_split,
                sA_layout,
                sA_swizzle,
                sB_layout,
                sB_swizzle,
                tiled_copy_A,
                tiled_copy_B,
                tiled_mma,
                tidx,
                mt,
                by,
                s_idx,
                M,
            )

    @cute.jit
    def _tile(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mOut: cute.Tensor,
        kt_split: Int32,
        n_split: Int32,
        sA_layout: cute.Layout,
        sA_swizzle: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swizzle: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tidx: Int32,
        mt: Int32,
        nt: Int32,
        s_idx: Int32,
        M: Int32,
    ):
        BM, BN, BK = self.bM, self.bN, self.bK
        stages = self.stages
        K = mA.shape[1]
        KT = K // BK
        kt0 = s_idx * kt_split
        kstep = 1
        nkt = kt_split
        if cutlass.const_expr(self.inter):
            kt0 = s_idx
            kstep = n_split
            nkt = (KT - s_idx + n_split - 1) // n_split
        else:
            if KT - kt0 < nkt:
                nkt = KT - kt0

        gA = cute.local_tile(mA, (BM, BK), (mt, None))
        gB = cute.local_tile(mB, (BN, BK), (nt, None))
        cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (BM, BK), (mt, None))
        cB = cute.local_tile(cute.make_identity_tensor(mB.shape), (BN, BK), (nt, None))
        N = mB.shape[0]

        sc_ld = BN + self.cpad
        sC_layout = cute.make_layout((BM, BN), stride=(sc_ld, 1))

        @cute.struct
        class SharedStorageAB:
            a: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 128]

        @cute.struct
        class SharedStorageC:
            c: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sC_layout)], 128]

        smem = cutlass.utils.SmemAllocator()
        smem_bytes = SharedStorageAB.size_in_bytes()
        if cutlass.const_expr(not self.direct or self.kg > 1):
            smem_bytes = max(smem_bytes, SharedStorageC.size_in_bytes())
        storage = smem.allocate(smem_bytes, byte_alignment=128)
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
        tBcB = thr_copy_B.partition_S(cB)

        tApA = None
        if cutlass.const_expr(not self.full_m):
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
        tBpB = None
        if cutlass.const_expr(not self.full_n):
            tBpB = cute.make_rmem_tensor(
                cute.make_layout(
                    (tBgB.shape[0][1], cute.size(tBgB, mode=[1]), cute.size(tBgB, mode=[2])),
                    stride=(cute.size(tBgB, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for rest_v in range(tBpB.shape[0]):
                for n in range(tBpB.shape[1]):
                    tBpB[rest_v, n, 0] = cute.elem_less(tBcB[(0, rest_v), n, 0, 0][0], N)

        if cutlass.const_expr(not self.full_m):
            if mt * BM + BM > M:
                tAsA.fill(0)
        if cutlass.const_expr(not self.full_n):
            if nt * BN + BN > N:
                tBsB.fill(0)
        if cutlass.const_expr(not self.full_m or not self.full_n):
            cute.arch.sync_threads()
        for s in cutlass.range_constexpr(stages - 1):
            if s < nkt:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, kt0 + s * kstep],
                    tAsA[None, None, None, s],
                    pred=tApA,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgB[None, None, None, kt0 + s * kstep],
                    tBsB[None, None, None, s],
                    pred=tBpB,
                )
            cute.arch.cp_async_commit_group()

        grp = 0
        tm = tidx
        if cutlass.const_expr(self.kg > 1):
            grp = tidx // self.mthr
            tm = tidx - grp * self.mthr
        sA_m = sA
        sB_m = sB
        if cutlass.const_expr(self.kg > 1):
            sA_m = cute.local_tile(sA, (BM, BK // self.kg, stages), (0, grp, 0))
            sB_m = cute.local_tile(sB, (BN, BK // self.kg, stages), (0, grp, 0))
        thr_mma = tiled_mma.get_slice(tm)
        tCsA = thr_mma.partition_A(sA_m)
        tCsB = thr_mma.partition_B(sB_m)
        tCsC = thr_mma.partition_C(sC)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrC = tiled_mma.make_fragment_C(tCsC)
        tCrC.fill(0.0)
        tCrP = tiled_mma.make_fragment_C(tCsC)

        atom_s2r = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        atom_s2r_b = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, self.pn // 4), BFloat16
        )
        tiled_s2r_A = cute.make_tiled_copy_A(atom_s2r, tiled_mma)
        tiled_s2r_B = cute.make_tiled_copy_B(atom_s2r_b, tiled_mma)
        thr_s2r_A = tiled_s2r_A.get_slice(tm)
        thr_s2r_B = tiled_s2r_B.get_slice(tm)
        tCsA_v = thr_s2r_A.partition_S(sA_m)
        tCrA_v = thr_s2r_A.retile(tCrA)
        tCsB_v = thr_s2r_B.partition_S(sB_m)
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
            for k_block in cutlass.range_constexpr(num_k_block):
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
                        cute.copy(
                            tiled_copy_A,
                            tAgA[None, None, None, kt0 + k_next * kstep],
                            tAsA[None, None, None, smem_pipe_write],
                            pred=tApA,
                        )
                        cute.copy(
                            tiled_copy_B,
                            tBgB[None, None, None, kt0 + k_next * kstep],
                            tBsB[None, None, None, smem_pipe_write],
                            pred=tBpB,
                        )
                    k_next = k_next + 1
                    cute.arch.cp_async_commit_group()
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == stages:
                        smem_pipe_read = 0
                if cutlass.const_expr(self.chunk):
                    if cutlass.const_expr(k_block == 0):
                        tCrP.fill(0.0)
                    cute.gemm(
                        tiled_mma, tCrP, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrP
                    )
                    if cutlass.const_expr(k_block == num_k_block - 1):
                        tCrC.store(tCrC.load() + tCrP.load())
                else:
                    cute.gemm(
                        tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC
                    )

        if cutlass.const_expr(self.kg > 1 or not self.direct):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        if cutlass.const_expr(self.kg > 1):
            if grp == 1:
                cute.autovec_copy(tCrC, tCsC)
            cute.arch.sync_threads()
            if grp == 0:
                tCrC.store(tCrC.load() + tCsC.load())
            cute.arch.sync_threads()

        m0 = mt * BM
        prow = s_idx * M
        if cutlass.const_expr(self.direct):
            ldc = mOut.layout.stride[0]
            gC = cute.make_tensor(
                (mOut.iterator + (prow + m0) * ldc + nt * BN).align(16),
                cute.make_layout((BM, BN), stride=(ldc, 1)),
            )
            tCgC = thr_mma.partition_C(gC)
            if grp == 0:
                if cutlass.const_expr(self.full_m and self.full_n):
                    cute.autovec_copy(tCrC, tCgC)
                else:
                    tCcC = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
                    m_lim = M - m0
                    n_lim = N - nt * BN
                    if m_lim >= BM:
                        if n_lim >= BN:
                            cute.autovec_copy(tCrC, tCgC)
                        else:
                            for i in cutlass.range_constexpr(cute.size(tCrC)):
                                if tCcC[i][1] < n_lim:
                                    tCgC[i] = tCrC[i]
                    else:
                        for i in cutlass.range_constexpr(cute.size(tCrC)):
                            if tCcC[i][0] < m_lim:
                                if tCcC[i][1] < n_lim:
                                    tCgC[i] = tCrC[i]
        else:
            if grp == 0:
                cute.autovec_copy(tCrC, tCsC)
            cute.arch.sync_threads()
            warp = tidx // 32
            lane = tidx % 32
            VPL = BN // 32
            for rr in cutlass.range_constexpr(BM // self.nwarps):
                r = rr * self.nwarps + warp
                grow = m0 + r
                if grow < M:
                    x = cute.local_tile(sC[r, None], (VPL,), (lane,)).load()
                    cute.local_tile(
                        mOut[prow + grow, None], (VPL,), (nt * (BN // VPL) + lane,)
                    ).store(x)


@cute.kernel
def _reduce_kernel(
    mW: cute.Tensor,
    mOut: cute.Tensor,
    S: cutlass.Constexpr,
    NU: cutlass.Constexpr,
    RW: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    M = mOut.shape[0]
    u = bidx * RW + warp
    row = u // NU
    t = u - row * NU
    parts = []
    for z in cutlass.range_constexpr(S):
        parts.append(cute.local_tile(mW[z * M + row, None], (4,), (t * 32 + lane,)).load())  # noqa: PERF401
    x = parts[0]
    for z in cutlass.range_constexpr(1, S):
        x = x + parts[z]
    cute.local_tile(mOut[row, None], (4,), (t * 32 + lane,)).store(x)


@cute.jit
def _reduce_host(
    mW: cute.Tensor,
    mOut: cute.Tensor,
    stream,
    S: cutlass.Constexpr,
    NU: cutlass.Constexpr,
    RW: cutlass.Constexpr,
):
    M = mOut.shape[0]
    _reduce_kernel(mW, mOut, S, NU, RW).launch(
        grid=[(M * NU) // RW, 1, 1], block=[32 * RW, 1, 1], stream=stream
    )


_cache = {}
_NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _fm(dtype, ncols, align=16):
    """(M dynamic, ncols static) row-major."""
    return make_fake_tensor(dtype, (cute.sym_int(), ncols), stride=(ncols, 1), assumed_align=align)


def _fs(dtype, shape, align=16):
    return make_fake_tensor(dtype, shape, stride=(shape[1], 1), assumed_align=align)


def _get_gemm(cfg, n, k, split, group_m, full_m):
    key = ("gemm", cfg, n, k, split, group_m, full_m)
    fn = _cache.get(key)
    if fn is None:
        g = DownGemm(*cfg, split=split, group_m=group_m, full_m=full_m, full_n=n % cfg[1] == 0)
        fn = cute.compile(
            g,
            _fm(BFloat16, k),
            _fs(BFloat16, (n, k)),
            _fm(Float32, n),
            Int32(1),
            Int32(1),
            _stream(),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def _get_reduce(n, S, rw=8):
    key = ("reduce", n, S, rw)
    fn = _cache.get(key)
    if fn is None:
        fn = cute.compile(
            _reduce_host,
            _fm(Float32, n),
            _fm(Float32, n),
            _stream(),
            S,
            n // 128,
            rw,
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


_TILES = (
    (128, 256, 2, 4, 1),
    (128, 128, 2, 4, 1),
    (64, 64, 2, 2, 1),
    (64, 128, 2, 2, 1),
    (64, 128, 2, 4, 1),
    (128, 128, 2, 2, 1),
    (128, 80, 4, 1, 1),
    (128, 160, 4, 2, 1),
    (160, 64, 2, 2, 1),
    (192, 160, 4, 2, 1),
    (160, 160, 2, 4, 1),
    (128, 80, 2, 2, 1),
    (160, 80, 2, 2, 1),
    (128, 96, 2, 2, 1),
    (128, 128, 2, 2, 2),
)
_SMEM = 160 * 1024
_CHAIN = 1024


def _chain(m, k):
    """longest single tensor-core accumulator chain (k): the chain's error grows ~1.6e-9 x its length; small M (M <= 384) keeps it to max(1024, K / 5), larger M runs one chain over the CTA's whole k range."""
    return max(_CHAIN, k // 5) if m <= 384 else k


def _chunk(bm, bn, wm, wn, kc, m, k):
    """chunked accumulation for long per-CTA k ranges, when a second accumulator set fits in registers"""
    return kc > _chain(m, k) and (bm // wm) * (bn // wn) <= 2048


def _eff(bm, bn, wm, wn, chunk, warps, kg=1):
    """tensor-core efficiency of the mainloop: 64 x 64 warp tiles read half the shared-memory bytes per MMA of 64 x 32 ones (whose ldmatrix + cp.async traffic saturates shared memory near the tensor peak); four 64 x 64 warps alone on an SM measured ~0.85 on long k ranges."""
    wt = (bm // wm) * (bn // wn)
    if (bn // wn) % 16 or bn // wn == 48:
        return 0.88 if warps >= 8 else 0.78
    if kg > 1:
        return 0.82
    if bn // wn == 80:
        if bm // wm >= 48:
            return 0.88 if warps >= 8 else 0.74
        return 0.84 if warps >= 8 else 0.74
    if warps < 8:
        return 0.85 if (wt >= 4096 and not chunk) else 0.66
    if wt >= 4096:
        return 0.88
    return 0.66 if wt >= 2048 else 0.55


def _cost(m, n, k, bm, bn, wm, wn, bk, split, kg=1):
    """sm_80 time model (a cost model calibrated on A100 timings, in its own units): the busiest SM's CTAs, bound by tensor-core time or by streaming their A + B tiles; the DRAM floor; the split-K partial traffic and the reduce launch."""
    nw = wm * wn * kg
    occ = 1 if nw == 8 else 2
    kt = k // bk
    kts = -(-kt // split)
    kc = kts * bk
    ctas = -(-m // bm) * -(-n // bn) * split
    per_sm = -(-ctas // _NUM_SMS)
    warps = min(per_sm, occ) * nw
    t_mma = (
        per_sm
        * bm
        * bn
        * kc
        / (1024.0 * _eff(bm, bn, wm, wn, _chunk(bm, bn, wm, wn, kc // kg, m, k), warps, kg))
    )
    t_mem = per_sm * (bm + bn) * kc * 2 / (31.0 if bk >= 64 else 28.0)
    t_dram = (n * k * 2 + m * k * 2 + m * n * 4) / 1700.0
    t = max(t_mma, t_mem, t_dram) + 1500 + per_sm * 300
    if split > 1:
        t += 3500 + split * m * n * 4 / 900.0
    return t


def _plan(m, n, k):
    """(cfg, split, kt_split) minimising `_cost`."""
    best = None
    for bm, bn, wm, wn, kg in _TILES:
        if (
            (n % bn and bn != 160 and bn // wn != 40)
            or (bm > 64 and m <= 64)
            or (m >= 2048 and n % 256 == 0 and bm * bn < 128 * 256)
        ):
            continue
        bks = (32,) if bm * bn >= 128 * 256 else (64,)
        for bk in bks:
            rows_per_pass = wm * wn * kg * 32 // (bk // 8)
            if bm % rows_per_pass or bn % rows_per_pass:
                continue
            kt = k // bk
            for split in range(1, 17):
                if split > 1 and (kt // split < 2 or split * m * n >= _I32_LIMIT):
                    break
                kts = -(-kt // split)
                sp = -(-kt // kts)
                if sp != split:
                    continue
                if split > 1 and (bn // wn) % 16 and wm * wn < 8:
                    continue
                if m <= 256 and kts * bk // kg > _chain(m, k) and (bm // wm) * (bn // wn) > 2048:
                    continue
                c = _cost(m, n, k, bm, bn, wm, wn, bk, split, kg)
                if best is None or c < best[0] * 0.98:
                    best = (c, bm, bn, wm, wn, bk, split, kts, kg)
    _, bm, bn, wm, wn, bk, split, kts, kg = best
    if bk == 32 and split >= 8 and (k // 64) // split >= 2:
        bk = 64
        kts = -(-(k // 64) // split)
        split = -(-(k // 64) // kts)
    ctas = -(-m // bm) * -(-n // bn) * split
    budget = _SMEM if (wm * wn * kg == 8 or ctas <= _NUM_SMS) else _SMEM // 2
    stage_b = (bm + bn) * bk * 2
    stages = max(3, min(8, budget // stage_b, kts + 1))
    if bm * bn >= 128 * 256 and bk == 32 and ctas > _NUM_SMS:
        stages = 3
    chunk = _chunk(bm, bn, wm, wn, kts * bk // kg, m, k)
    if split > 1 and m <= 256 and not chunk:
        stages = min(stages, 4)
    direct = (
        (bm // wm) * (bn // wn) >= 4096 or bn // wn == 80 or bm // wm == 80 or (bn // wn) % 16 != 0
    )
    return (bm, bn, bk, stages, wm, wn, chunk, direct, kg, False), split, kts


def run_down(h, w, y, *, pdl=False):
    """down (phase 3): `y` (fp32) = h @ W_d^T."""
    m, k = h.shape
    n = w.shape[0]
    if (
        m % 16
        or m < 16
        or m > 131072
        or k % 64
        or k < 64
        or k > 16384
        or n % 128
        or n < 128
        or n > 32768
    ):
        raise ValueError("down shape out of scope")
    if tuple(w.shape) != (n, k) or tuple(y.shape) != (m, n):
        raise ValueError("down operand / output shape")
    if h.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or y.dtype != torch.float32:
        raise ValueError("down dtypes")
    if m * k > _I32_LIMIT or m * n > _I32_LIMIT:
        raise ValueError("down int32 scope")
    cfg, split, kts = _plan(m, n, k)
    m_tiles = (m + cfg[0] - 1) // cfg[0]
    group_m = min(m_tiles, 8)
    full_m = m % cfg[0] == 0
    if split == 1:
        _get_gemm(cfg, n, k, False, group_m, full_m)(h, w, y, kts, 1)
        return
    ws = torch.empty((split * m, n), dtype=torch.float32, device=h.device)
    _get_gemm(cfg, n, k, True, group_m, full_m)(h, w, ws, kts, split)
    _get_reduce(n, split)(ws, y)
