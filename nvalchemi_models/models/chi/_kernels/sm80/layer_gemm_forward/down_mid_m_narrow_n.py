# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

"""SM80 GEMM of the MLP down projection and the other plain fp32-output phases of the layer: y = A (M, K) bf16 x W (N, K)^T bf16, fp32 output, with a k-split and its fp32 reduce.

The kernel is adapted from CUTLASS v4.4.2,
commit da5e086dab31d63815acafdac9a9c5893b1c69e2,
examples/python/CuTeDSL/ampere/tensorop_gemm.py::TensorOpGemm.kernel.
Our DownGemm keeps that kernel's shared-memory layouts, tiled copies and tiled-MMA partitioning around a cp.async k-tile pipeline, and
changes the tile schedule, adds k-splitting with a separate fp32 split-reduce kernel and adds the shape planner.
The inherited notice is reproduced in .licenses/CUTLASS-BSD-3-Clause.txt.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack


def _kslice(t, kk, kstep, bk):
    """The gmem view of the CTA's kk-th k-tile: static tile layout, base pointer advanced by kk * kstep elements."""
    return cute.make_tensor(t.iterator + cute.assume(kk * kstep, divby=bk), t.layout)


class DownGemm:
    def __init__(
        self, bm, bn, bk, stages, wm, wn, full_m=True, group_m=8, split=False, chain=False
    ):
        if not (bm % (wm * 16) == 0 and bn % (wn * 16) == 0 and bk % 16 == 0 and stages >= 2):
            raise AssertionError(
                "assertion failed: bm % (wm * 16) == 0 and bn % (wn * 16) == 0 and (bk % 16 == 0) and (stages >= 2)"
            )
        self.bm, self.bn, self.bk = bm, bn, bk
        self.stages = stages
        self.wm, self.wn = wm, wn
        self.nthr = wm * wn * 32
        self.full_m = full_m
        self.group_m = group_m
        self.split = split
        self.chain = chain

    def _smem_layout(self, rows):
        bk = self.bk
        major = min(bk, 64)
        swz_bits = min(int(math.log2(major * 16 // 128)), 3)
        swizzle = cute.make_swizzle(swz_bits, 4, 3)
        atom = cute.make_layout((8, major), stride=(major, 1))
        layout = cute.tile_to_shape(atom, (rows, bk, self.stages), (0, 1, 2))
        return layout, swizzle

    def _gmem_tiled_copy(self, rows):
        v = 8
        while self.nthr // (self.bk // v) > rows:
            v //= 2
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(
                cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL
                if v == 8
                else cute.nvgpu.LoadCacheMode.ALWAYS
            ),
            cutlass.BFloat16,
            num_bits_per_copy=16 * v,
        )
        tk = self.bk // v
        thr = cute.make_layout((self.nthr // tk, tk), stride=(tk, 1))
        val = cute.make_layout((1, v))
        return cute.make_tiled_copy_tv(atom, thr, val)

    @cute.jit
    def __call__(self, mA, mB, mOut, nsplit: cutlass.Int32, stream):
        sA_layout, sA_swz = self._smem_layout(self.bm)
        sB_layout, sB_swz = self._smem_layout(self.bn)
        tiled_copy_A = self._gmem_tiled_copy(self.bm)
        tiled_copy_B = self._gmem_tiled_copy(self.bn)
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        M = mA.shape[0]
        N = mB.shape[0]
        m_tiles = (M + self.bm - 1) // self.bm
        n_groups = (m_tiles + self.group_m - 1) // self.group_m
        n_tiles = N // self.bn
        self.kernel(
            mA,
            mB,
            mOut,
            nsplit,
            sA_layout,
            sA_swz,
            sB_layout,
            sB_swz,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(
            grid=[self.group_m, n_tiles, n_groups * nsplit], block=[self.nthr, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mA,
        mB,
        mOut,
        nsplit: cutlass.Int32,
        sA_layout: cute.Layout,
        sA_swz: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swz: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm = self.bm
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        M = mA.shape[0]
        K = mA.shape[1]
        m_tiles = (M + bm - 1) // bm
        n_groups = (m_tiles + self.group_m - 1) // self.group_m
        s_idx = bz // n_groups
        mt = (bz - s_idx * n_groups) * self.group_m + bx
        if mt < m_tiles:
            self._tile(
                mA,
                mB,
                mOut,
                nsplit,
                sA_layout,
                sA_swz,
                sB_layout,
                sB_swz,
                tiled_copy_A,
                tiled_copy_B,
                tiled_mma,
                tidx,
                mt,
                by,
                s_idx,
                M,
                K,
            )

    @cute.jit
    def _tile(
        self,
        mA,
        mB,
        mOut,
        nsplit: cutlass.Int32,
        sA_layout: cute.Layout,
        sA_swz: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swz: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tidx: cutlass.Int32,
        mt: cutlass.Int32,
        nt: cutlass.Int32,
        s_idx: cutlass.Int32,
        M: cutlass.Int32,
        K: cutlass.Int32,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        num_stages = self.stages

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)], 128
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 128
            ]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedAB.size_in_bytes(), byte_alignment=128)
        sA = SharedAB(storage).a.get_tensor(sA_layout, swizzle=sA_swz)
        sB = SharedAB(storage).b.get_tensor(sB_layout, swizzle=sB_swz)

        Kd = cute.assume(K, divby=64)
        k_tiles_all = K // bk
        kt0 = cutlass.Int32(0)
        k_tiles = k_tiles_all
        kstep = bk
        if cutlass.const_expr(self.split):
            kt0 = s_idx
            k_tiles = (k_tiles_all - s_idx + nsplit - 1) // nsplit
            if k_tiles < 0:
                k_tiles = 0
            kstep = nsplit * bk

        gA = cute.make_tensor(
            (mA.iterator + mt * bm * Kd + kt0 * bk).align(16),
            cute.make_layout((bm, bk), stride=(Kd, 1)),
        )
        gB = cute.make_tensor(
            (mB.iterator + nt * bn * Kd + kt0 * bk).align(16),
            cute.make_layout((bn, bk), stride=(Kd, 1)),
        )
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        ldc = mOut.layout.stride[0]
        row_base = mt * bm
        gC = cute.make_tensor(
            (mOut.iterator + (s_idx * M + row_base) * ldc + nt * bn).align(16),
            cute.make_layout((bm, bn), stride=(ldc, 1)),
        )
        m_lim = M - row_base

        tApA = None
        if cutlass.const_expr(not self.full_m):
            cA = cute.make_identity_tensor((bm, bk))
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
                    tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0][0], m_lim)
            tAsA.fill(0)
            cute.arch.sync_threads()

        k_tile_index = cutlass.Int32(0)
        for s in range(num_stages - 1):
            if k_tile_index < k_tiles:
                self._load_tile(
                    tiled_copy_A, tiled_copy_B, tAgA, tAsA, tBgB, tBsB, tApA, k_tile_index, kstep, s
                )
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCgC = thr_mma.partition_C(gC)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrC.fill(0.0)
        tCrT = cute.make_rmem_tensor_like(tCrC)

        atom_s2r = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16
        )
        tiled_s2r_A = cute.make_tiled_copy_A(atom_s2r, tiled_mma)
        tiled_s2r_B = cute.make_tiled_copy_B(atom_s2r, tiled_mma)
        thr_s2r_A = tiled_s2r_A.get_slice(tidx)
        thr_s2r_B = tiled_s2r_B.get_slice(tidx)
        tCsA_v = thr_s2r_A.partition_S(sA)
        tCrA_v = thr_s2r_A.retile(tCrA)
        tCsB_v = thr_s2r_B.partition_S(sB)
        tCrB_v = thr_s2r_B.retile(tCrB)

        num_k_block = cute.size(tCrA, mode=[2])
        smem_pipe_read = cutlass.Int32(0)
        smem_pipe_write = cutlass.Int32(num_stages - 1)
        tCsA_p = tCsA_v[None, None, None, smem_pipe_read]
        tCsB_p = tCsB_v[None, None, None, smem_pipe_read]
        cute.arch.cp_async_wait_group(num_stages - 2)
        cute.arch.sync_threads()
        cute.copy(tiled_s2r_A, tCsA_p[None, None, 0], tCrA_v[None, None, 0])
        cute.copy(tiled_s2r_B, tCsB_p[None, None, 0], tCrB_v[None, None, 0])
        for k_tile in range(k_tiles):
            if cutlass.const_expr(not self.chain):
                tCrT.fill(0.0)
            for k_block in cutlass.range(num_k_block, unroll_full=True):
                if k_block == num_k_block - 1:
                    tCsA_p = tCsA_v[None, None, None, smem_pipe_read]
                    tCsB_p = tCsB_v[None, None, None, smem_pipe_read]
                    cute.arch.cp_async_wait_group(num_stages - 2)
                    cute.arch.sync_threads()
                k_block_next = (k_block + 1) % num_k_block
                cute.copy(
                    tiled_s2r_A, tCsA_p[None, None, k_block_next], tCrA_v[None, None, k_block_next]
                )
                cute.copy(
                    tiled_s2r_B, tCsB_p[None, None, k_block_next], tCrB_v[None, None, k_block_next]
                )
                if k_block == 0:
                    if k_tile + num_stages - 1 < k_tiles:
                        self._load_tile(
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_index,
                            kstep,
                            smem_pipe_write,
                        )
                    k_tile_index = k_tile_index + 1
                    cute.arch.cp_async_commit_group()
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == num_stages:
                        smem_pipe_read = 0
                if cutlass.const_expr(self.chain):
                    cute.gemm(
                        tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC
                    )
                else:
                    cute.gemm(
                        tiled_mma, tCrT, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrT
                    )
            if cutlass.const_expr(not self.chain):
                tCrC.store(tCrC.load() + tCrT.load())
        cute.arch.cp_async_wait_group(0)

        if cutlass.const_expr(self.full_m):
            cute.autovec_copy(tCrC, tCgC)
        else:
            if m_lim >= bm:
                cute.autovec_copy(tCrC, tCgC)
            else:
                cC = cute.make_identity_tensor((bm, bn))
                tCcC = thr_mma.partition_C(cC)
                for i in cutlass.range_constexpr(cute.size(tCrC)):
                    if cute.elem_less(tCcC[i][0], m_lim):
                        tCgC[i] = tCrC[i]

    @cute.jit
    def _load_tile(
        self,
        tiled_copy_A,
        tiled_copy_B,
        tAgA,
        tAsA,
        tBgB,
        tBsB,
        tApA,
        kk: cutlass.Int32,
        kstep: cutlass.Int32,
        stage: cutlass.Int32,
    ):
        """cp.async of the CTA's kk-th k-tile (A rows predicated on tail tiles) into pipeline stage `stage`."""
        if cutlass.const_expr(self.full_m):
            cute.copy(
                tiled_copy_A, _kslice(tAgA, kk, kstep, self.bk), tAsA[None, None, None, stage]
            )
        else:
            cute.copy(
                tiled_copy_A,
                _kslice(tAgA, kk, kstep, self.bk),
                tAsA[None, None, None, stage],
                pred=tApA,
            )
        cute.copy(tiled_copy_B, _kslice(tBgB, kk, kstep, self.bk), tBsB[None, None, None, stage])


class SplitReduce:
    """y (M N) = sum_s P[s] (P = (S M N) fp32), in the fixed order s = 0, 1, ..., S - 1; 4 elements per thread, small CTAs (the S loads of every thread are in flight together: latency bound, so spread over every SM)."""

    def __init__(self, nsplit):
        self.nsplit = nsplit

    @cute.jit
    def __call__(self, mP, mY, stream):
        n4 = mY.shape[0] // 4
        self.kernel(mP, mY).launch(grid=[(n4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mP, mY):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n4 = mY.shape[0] // 4
        i = bidx * 256 + tidx
        if i < n4:
            gP = cute.zipped_divide(mP, (4,))
            gY = cute.zipped_divide(mY, (4,))
            part = cute.make_rmem_tensor(cute.make_layout(((4,), self.nsplit)), cutlass.Float32)
            for sp in cutlass.range_constexpr(self.nsplit):
                part[None, sp].store(gP[None, sp * n4 + i].load())
            acc = cute.make_rmem_tensor(cute.make_layout(((4,),)), cutlass.Float32)
            acc.store(part[None, 0].load())
            for sp in cutlass.range_constexpr(1, self.nsplit):
                acc.store(acc.load() + part[None, sp].load())
            gY[None, i].store(acc.load())


_I31 = 2**31
_compiled = {}
_NSM = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _ct(x, div=8):
    """torch tensor -> cute tensor with dynamic (compact, row-major) shape, 32-bit strides; contiguous mode divisible by `div`."""
    t = from_dlpack(x, assumed_align=16, use_32bit_stride=True)
    if x.dim() == 2:
        t = t.mark_compact_shape_dynamic(mode=1, stride_order=(0, 1), divisibility=div)
        t = t.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
    else:
        t = t.mark_compact_shape_dynamic(mode=0, divisibility=div)
    return t


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _f32_cost(m, n, k, bm, bn, nsplit, per_sm, warps, eff=0.8):
    """sm_80 time model (us) of DownGemm (+ SplitReduce), calibrated on A100 timings: up to `per_sm` co-resident CTAs share an SM's tensor cores (`eff` of peak with 8+ warps per SM; lower with 4, and lower again over a long k range) or its L2 -> SM bytes, the grid is bound by its DRAM bytes; the split-K partials cost a second launch plus their traffic."""
    ctas = -(-m // bm) * (n // bn) * nsplit
    co = min(per_sm, -(-ctas // _NSM))
    waves = -(-ctas // (per_sm * _NSM))
    kc = k / nsplit
    if co * warps < 8:
        eff = 0.7 if kc <= 2048 else 0.45
    t_mma = co * bm * bn * kc / (1024 * eff)
    t_l2 = co * (bm + bn) * kc * 2 / 28.0
    t_cta = max(t_mma, t_l2) + 1500.0
    t_dram = ((m + n) * k * 2 + m * n * 4 * (1 if nsplit == 1 else nsplit)) / (_NSM * 13.5)
    t = max(waves * t_cta, t_dram) / 1065.0
    if nsplit > 1:
        t += 2.5 + (nsplit + 1) * m * n * 4 / 1.27e6
    return t


def _plan_f32(m, n, k):
    """(bm, bn, bk, stages, wm, wn, nsplit, chain), every route the k-block double-buffered mainloop."""
    nt = n // 128
    if m <= 384:
        bn = 128
        if m <= 64 and n <= 1024:
            bm, bn, stages, wm, wn = 64, 64, 6, 2, 2
        elif -(-m // 64) * nt <= 24:
            bm, stages, wm, wn = 64, 4, 2, 2
        else:
            bm, stages, wm, wn = 128, 3, 2, 4
        tiles = -(-m // bm) * (n // bn)
        nsplit = max(1, min(_NSM // tiles, k // 64 // 4, 16))
        chain = bm == 128 and k // nsplit <= 1536
        return bm, bn, 64, stages, wm, wn, nsplit, chain
    best = None
    for bn, per_sm, wm, wn, eff in ((128, 2, 2, 2, 0.8), (256, 1, 2, 4, 0.83)):
        if n % bn or (bn == 256 and n < 2048):
            continue
        for d in range(1, 17):
            if d > 1 and (k // 32) // d < 8:
                break
            c = _f32_cost(m, n, k, 128, bn, d, per_sm, wm * wn, eff)
            if best is None or c < best[0] * 0.97:
                best = (c, bn, wm, wn, d)
    _, bn, wm, wn, nsplit = best
    if bn == 256:
        return 128, 256, 64, 3, wm, wn, nsplit, True
    return 128, 128, 32, 4, wm, wn, nsplit, True


def run_down(a, w, y, plan=None):
    """y (fp32) = a @ w^T (shape checks done by the caller); `plan` = (bm, bn, bk, stages, wm, wn, nsplit, chain)."""
    m, k = a.shape
    n = w.shape[0]
    bm, bn, bk, stages, wm, wn, nsplit, chain = plan if plan is not None else _plan_f32(m, n, k)
    if k % bk:
        bk = 32
    if nsplit > 1 and nsplit * m * n > _I31:
        nsplit = 1
    out = y if nsplit == 1 else torch.empty((nsplit * m, n), dtype=torch.float32, device=a.device)
    m_tiles = -(-m // bm)
    group_m = min(m_tiles, 8)
    full_m = (m % bm) == 0
    key = ("f32", bm, bn, bk, stages, wm, wn, full_m, group_m, nsplit > 1, chain)
    args = [_ct(a), _ct(w), _ct(out, 4)]
    fn = _compiled.get(key)
    if fn is None:
        obj = DownGemm(
            bm,
            bn,
            bk,
            stages,
            wm,
            wn,
            full_m=full_m,
            group_m=group_m,
            split=nsplit > 1,
            chain=chain,
        )
        fn = cute.compile(obj, *args, cutlass.Int32(nsplit), _stream())
        _compiled[key] = fn
    fn(*args, cutlass.Int32(nsplit), _stream())
    if nsplit > 1:
        rargs = [_ct(out.view(-1), 4), _ct(y.view(-1), 4)]
        rkey = ("reduce", nsplit)
        fn = _compiled.get(rkey)
        if fn is None:
            fn = cute.compile(SplitReduce(nsplit), *rargs, _stream())
            _compiled[rkey] = fn
        fn(*rargs, _stream())
