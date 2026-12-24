# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

"""SM80 phase GEMM of the default-precision layer's forward, bf16 operands, fp32 accumulation.

The kernel is adapted from CUTLASS v4.4.2,
commit da5e086dab31d63815acafdac9a9c5893b1c69e2,
examples/python/CuTeDSL/ampere/tensorop_gemm.py::TensorOpGemm.kernel.
Our PhaseGemm keeps that kernel's shared-memory layouts, tiled copies and tiled-MMA partitioning, and adds the per-phase epilogues.
The inherited notice is reproduced in .licenses/CUTLASS-BSD-3-Clause.txt.
"""

import math

import cutlass
import cutlass.cute as cute

EPI_F32 = 0
EPI_ODV = 1
EPI_GU = 2
EPI_QKV = 3

DH = 128
NTHREADS = 128


def _add(x, y):
    return x + y


def _kslice(t, kk, bk):
    """The gmem view of k-tile kk of a CTA's range: static tile layout, base pointer advanced by kk * bk."""
    return cute.make_tensor(t.iterator + cute.assume(kk * bk, divby=bk), t.layout)


class PhaseGemm:
    def __init__(
        self,
        epi,
        bm,
        bn,
        bk,
        stages,
        wm,
        wn,
        save=False,
        scatter=False,
        splitk=False,
        group_m=8,
        full_m=False,
        direct_f32=False,
        tail_first=False,
        gw=0,
    ):
        self.gw = gw
        self.epi = epi
        self.tail_first = tail_first
        self.splitk = splitk
        self.nthr = wm * wn * 32
        self.bm, self.bn, self.bk = bm, bn, bk
        self.stages = stages
        self.wm, self.wn = wm, wn
        self.save = save
        self.scatter = scatter
        self.group_m = group_m
        self.full_m = full_m
        self.direct_f32 = direct_f32
        if not (bm % (wm * 16) == 0 and bn % (wn * 16) == 0):
            raise AssertionError("assertion failed: bm % (wm * 16) == 0 and bn % (wn * 16) == 0")
        if epi == EPI_QKV:
            if not (bn == DH):
                raise AssertionError("assertion failed: bn == DH")
        if epi == EPI_GU and gw == 0:
            if not (256 % bn == 0):
                raise AssertionError("assertion failed: 256 % bn == 0")
        if gw:
            if not (epi == EPI_GU and bn == 2 * gw):
                raise AssertionError("assertion failed: epi == EPI_GU and bn == 2 * gw")

    def _smem_layout_ab(self, rows):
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
    def __call__(
        self,
        mA,
        mB,
        mA2,
        mB2,
        mGq,
        mGk,
        mY16,
        mY32,
        mS16,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        nsplit: cutlass.Int32,
        stream,
    ):
        sA_layout, sA_swz = self._smem_layout_ab(self.bm)
        sB_layout, sB_swz = self._smem_layout_ab(self.bn)
        tiled_copy_A = self._gmem_tiled_copy(self.bm)
        tiled_copy_B = self._gmem_tiled_copy(
            self.bn // 2 if (self.epi == EPI_GU and self.gw == 0) else self.bn
        )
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
        if cutlass.const_expr(self.gw > 0):
            n_tiles = (N // 2 + self.gw - 1) // self.gw
        self.kernel(
            mA,
            mB,
            mA2,
            mB2,
            mGq,
            mGk,
            mY16,
            mY32,
            mS16,
            hq,
            eps,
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
        mA2,
        mB2,
        mGq,
        mGk,
        mY16,
        mY32,
        mS16,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
        nsplit: cutlass.Int32,
        sA_layout: cute.Layout,
        sA_swz: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swz: cute.Swizzle,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm, _bn, _bk = self.bm, self.bn, self.bk
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        M = mA.shape[0]
        K = mA.shape[1]
        N = mB.shape[0]
        m_tiles = (M + bm - 1) // bm
        n_groups = (m_tiles + self.group_m - 1) // self.group_m
        s_idx = bz // n_groups
        mt = (bz - s_idx * n_groups) * self.group_m + bx
        nt = by
        if mt < m_tiles:
            self._tile(
                mA,
                mB,
                mA2,
                mB2,
                mGq,
                mGk,
                mY16,
                mY32,
                mS16,
                hq,
                eps,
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
                nt,
                s_idx,
                M,
                K,
                N,
            )

    @cute.jit
    def _tile(
        self,
        mA,
        mB,
        mA2,
        mB2,
        mGq,
        mGk,
        mY16,
        mY32,
        mS16,
        hq: cutlass.Int32,
        eps: cutlass.Float32,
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
        N: cutlass.Int32,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)], 128
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 128
            ]

        sc_ld = bn + 8
        sC_layout = cute.make_layout((bm, bn), stride=(sc_ld, 1))

        @cute.struct
        class SharedC:
            c: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, bm * sc_ld], 128]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(
            max(SharedAB.size_in_bytes(), SharedC.size_in_bytes()), byte_alignment=128
        )
        sA = SharedAB(storage).a.get_tensor(sA_layout, swizzle=sA_swz)
        sB = SharedAB(storage).b.get_tensor(sB_layout, swizzle=sB_swz)
        sC = SharedC(storage).c.get_tensor(sC_layout)

        Kd = cute.assume(K, divby=64)
        k_tiles_all = K // bk
        kt_per = (k_tiles_all + nsplit - 1) // nsplit
        kt0 = s_idx * kt_per
        k_tiles = k_tiles_all - kt0
        if k_tiles > kt_per:
            k_tiles = kt_per
        if k_tiles < 0:
            k_tiles = 0
        a_off = mt * bm * Kd + kt0 * bk
        gA = cute.make_tensor(
            (mA.iterator + a_off).align(16), cute.make_layout((bm, bk), stride=(Kd, 1))
        )
        nbh = 1
        brow0 = nt * bn
        bstep = 0
        if cutlass.const_expr(self.epi == EPI_GU):
            nbh = 2
            per = 256 // bn
            brow0 = (nt // per) * 256 + (nt % per) * (bn // 2)
            bstep = 128
        if cutlass.const_expr(self.gw > 0):
            nbh = 1
            brow0 = 0
        bh_rows = bn // nbh
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        gB0 = cute.make_tensor(
            (mB.iterator + brow0 * Kd + kt0 * bk).align(16),
            cute.make_layout((bh_rows, bk), stride=(Kd, 1)),
        )
        tBgB0 = thr_copy_B.partition_S(gB0)
        tBsB0 = thr_copy_B.partition_D(cute.local_tile(sB, (bh_rows, bk, self.stages), (0, 0, 0)))
        tBgB1 = tBgB0
        tBsB1 = tBsB0
        g_tk = bk // 8
        g_rows = self.nthr // g_tk
        g_n = bn // g_rows if self.gw > 0 else 1
        g_off = cute.make_rmem_tensor((g_n,), cutlass.Int32)
        if cutlass.const_expr(self.gw > 0):
            half_n = N // 2
            for p in cutlass.range_constexpr(g_n):
                row = p * g_rows + tidx // g_tk
                hc = nt * self.gw + row
                up = cutlass.Int32(0)
                if row >= self.gw:
                    hc = hc - self.gw
                    up = cutlass.Int32(128)
                if hc > half_n - 1:
                    hc = half_n - 1
                g_off[p] = ((hc // 128) * 256 + hc % 128 + up) * Kd + kt0 * bk + (tidx % g_tk) * 8
        if cutlass.const_expr(self.epi == EPI_GU and self.gw == 0):
            gB1 = cute.make_tensor(
                (mB.iterator + (brow0 + bstep) * Kd + kt0 * bk).align(16),
                cute.make_layout((bh_rows, bk), stride=(Kd, 1)),
            )
            tBgB1 = thr_copy_B.partition_S(gB1)
            tBsB1 = thr_copy_B.partition_D(
                cute.local_tile(sB, (bh_rows, bk, self.stages), (1, 0, 0))
            )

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
            m_lim = M - mt * bm
            for rest_v in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0][0], m_lim)
            tAsA.fill(0)
            cute.arch.sync_threads()

        num_stages = self.stages
        k_tile_index = cutlass.Int32(0)
        for s in range(num_stages - 1):
            if k_tile_index < k_tiles:
                if cutlass.const_expr(self.full_m):
                    cute.copy(
                        tiled_copy_A, _kslice(tAgA, k_tile_index, bk), tAsA[None, None, None, s]
                    )
                else:
                    cute.copy(
                        tiled_copy_A,
                        _kslice(tAgA, k_tile_index, bk),
                        tAsA[None, None, None, s],
                        pred=tApA,
                    )
                if cutlass.const_expr(self.gw > 0):
                    self._gather_b(mB, tiled_copy_B, tBsB0, g_off, g_n, k_tile_index, s)
                else:
                    cute.copy(
                        tiled_copy_B, _kslice(tBgB0, k_tile_index, bk), tBsB0[None, None, None, s]
                    )
                if cutlass.const_expr(self.epi == EPI_GU and self.gw == 0):
                    cute.copy(
                        tiled_copy_B, _kslice(tBgB1, k_tile_index, bk), tBsB1[None, None, None, s]
                    )
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()

        if cutlass.const_expr(self.epi == EPI_QKV):
            qd_p = hq * DH
            gw_p = (N - 3 * qd_p) // 2
            n0_p = nt * DH
            c0_p = (tidx % 16) * 8
            gpre = cute.make_rmem_tensor((8,), cutlass.Float32)
            if n0_p >= qd_p + gw_p and n0_p < 2 * qd_p + gw_p:
                gpre.store(
                    cute.make_tensor((mGk.iterator + c0_p).align(16), cute.make_layout((8,))).load()
                )
            else:
                gpre.store(
                    cute.make_tensor((mGq.iterator + c0_p).align(16), cute.make_layout((8,))).load()
                )

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCsC = thr_mma.partition_C(sC)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrC = tiled_mma.make_fragment_C(tCsC)
        tCrC.fill(0.0)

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
        if cutlass.const_expr(self.epi == EPI_ODV and self.tail_first):
            self._odv_tail(
                mA2,
                mB2,
                sA,
                sB,
                tCsA_v,
                tCsB_v,
                tCrA_v,
                tCrB_v,
                tCrA,
                tCrB,
                tCrC,
                tiled_s2r_A,
                tiled_s2r_B,
                tiled_mma,
                tidx,
                mt,
                nt,
                s_idx,
                nsplit,
                M,
                num_stages - 1,
            )

        smem_pipe_read = cutlass.Int32(0)
        smem_pipe_write = cutlass.Int32(num_stages - 1)
        tCsA_p = tCsA_v[None, None, None, smem_pipe_read]
        tCsB_p = tCsB_v[None, None, None, smem_pipe_read]

        cute.arch.cp_async_wait_group(num_stages - 2)
        cute.arch.sync_threads()
        cute.copy(tiled_s2r_A, tCsA_p[None, None, 0], tCrA_v[None, None, 0])
        cute.copy(tiled_s2r_B, tCsB_p[None, None, 0], tCrB_v[None, None, 0])

        for k_tile in range(k_tiles):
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
                        if cutlass.const_expr(self.full_m):
                            cute.copy(
                                tiled_copy_A,
                                _kslice(tAgA, k_tile_index, bk),
                                tAsA[None, None, None, smem_pipe_write],
                            )
                        else:
                            cute.copy(
                                tiled_copy_A,
                                _kslice(tAgA, k_tile_index, bk),
                                tAsA[None, None, None, smem_pipe_write],
                                pred=tApA,
                            )
                        if cutlass.const_expr(self.gw > 0):
                            self._gather_b(
                                mB, tiled_copy_B, tBsB0, g_off, g_n, k_tile_index, smem_pipe_write
                            )
                        else:
                            cute.copy(
                                tiled_copy_B,
                                _kslice(tBgB0, k_tile_index, bk),
                                tBsB0[None, None, None, smem_pipe_write],
                            )
                        if cutlass.const_expr(self.epi == EPI_GU and self.gw == 0):
                            cute.copy(
                                tiled_copy_B,
                                _kslice(tBgB1, k_tile_index, bk),
                                tBsB1[None, None, None, smem_pipe_write],
                            )
                    k_tile_index = k_tile_index + 1
                    cute.arch.cp_async_commit_group()
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == num_stages:
                        smem_pipe_read = 0
                cute.gemm(
                    tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC
                )

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.epi == EPI_ODV and not self.tail_first):
            self._odv_tail(
                mA2,
                mB2,
                sA,
                sB,
                tCsA_v,
                tCsB_v,
                tCrA_v,
                tCrB_v,
                tCrA,
                tCrB,
                tCrC,
                tiled_s2r_A,
                tiled_s2r_B,
                tiled_mma,
                tidx,
                mt,
                nt,
                s_idx,
                nsplit,
                M,
                0,
            )

        row_base = mt * bm
        direct_f32 = self.direct_f32
        if cutlass.const_expr(direct_f32):
            ld32 = mY32.layout.stride[0]
            prow0 = s_idx * M
            gC = cute.make_tensor(
                (mY32.iterator + (prow0 + row_base) * ld32 + nt * bn).align(16),
                cute.make_layout((bm, bn), stride=(ld32, 1)),
            )
            tCgC = thr_mma.partition_C(gC)
            cute.autovec_copy(tCrC, tCgC)
        else:
            cute.autovec_copy(tCrC, tCsC)
            cute.arch.sync_threads()

        if cutlass.const_expr(self.epi == EPI_F32 or self.epi == EPI_ODV):
            if cutlass.const_expr(not direct_f32):
                tpr = bn // 8
                npass = (bm * tpr + self.nthr - 1) // self.nthr
                ld32 = mY32.layout.stride[0]
                prow0 = s_idx * M
                for p in cutlass.range_constexpr(npass):
                    idx = tidx + p * self.nthr
                    r = idx // tpr
                    c0 = (idx % tpr) * 8
                    if idx < bm * tpr and row_base + r < M:
                        v = cute.make_tensor(
                            (sC.iterator + r * sc_ld + c0).align(16), cute.make_layout((8,))
                        ).load()
                        dst = cute.make_tensor(
                            (mY32.iterator + (prow0 + row_base + r) * ld32 + nt * bn + c0).align(
                                16
                            ),
                            cute.make_layout((8,)),
                        )
                        dst.store(v)
        elif cutlass.const_expr(self.epi == EPI_GU and self.gw > 0):
            bh = bn // 2
            tpr = bh // 8
            npass = (bm * tpr + self.nthr - 1) // self.nthr
            half_n = N // 2
            ldh = mY16.layout.stride[0]
            lds = mS16.layout.stride[0]
            for p in cutlass.range_constexpr(npass):
                idx = tidx + p * self.nthr
                r = idx // tpr
                c0 = (idx % tpr) * 8
                hc = nt * self.gw + c0
                if idx < bm * tpr and row_base + r < M and hc < half_n:
                    g = cute.make_tensor(
                        (sC.iterator + r * sc_ld + c0).align(16), cute.make_layout((8,))
                    ).load()
                    u = cute.make_tensor(
                        (sC.iterator + r * sc_ld + bh + c0).align(16), cute.make_layout((8,))
                    ).load()
                    hf = (
                        g
                        * cute.rcp(
                            cutlass.Float32(1.0)
                            + cute.exp(g * cutlass.Float32(-1.0), fastmath=True),
                            approx=True,
                            ftz=True,
                        )
                        * u
                    )
                    grow = row_base + r
                    dst = cute.make_tensor(
                        (mY16.iterator + grow * ldh + hc).align(16), cute.make_layout((8,))
                    )
                    dst.store(hf.to(cutlass.BFloat16))
                    if cutlass.const_expr(self.save):
                        gc = (hc // 128) * 256 + hc % 128
                        dg = cute.make_tensor(
                            (mS16.iterator + grow * lds + gc).align(16), cute.make_layout((8,))
                        )
                        dg.store(g.to(cutlass.BFloat16))
                        du = cute.make_tensor(
                            (mS16.iterator + grow * lds + gc + 128).align(16),
                            cute.make_layout((8,)),
                        )
                        du.store(u.to(cutlass.BFloat16))
        elif cutlass.const_expr(self.epi == EPI_GU):
            bh = bn // 2
            tpr = bh // 8
            npass = (bm * tpr + self.nthr - 1) // self.nthr
            per = 256 // bn
            hcol0 = (nt // per) * 128 + (nt % per) * bh
            gcol0 = (nt // per) * 256 + (nt % per) * bh
            ldh = mY16.layout.stride[0]
            lds = mS16.layout.stride[0]
            for p in cutlass.range_constexpr(npass):
                idx = tidx + p * self.nthr
                r = idx // tpr
                c0 = (idx % tpr) * 8
                if idx < bm * tpr and row_base + r < M:
                    g = cute.make_tensor(
                        (sC.iterator + r * sc_ld + c0).align(16), cute.make_layout((8,))
                    ).load()
                    u = cute.make_tensor(
                        (sC.iterator + r * sc_ld + bh + c0).align(16), cute.make_layout((8,))
                    ).load()
                    hf = (
                        g
                        * cute.rcp(
                            cutlass.Float32(1.0)
                            + cute.exp(g * cutlass.Float32(-1.0), fastmath=True),
                            approx=True,
                            ftz=True,
                        )
                        * u
                    )
                    grow = row_base + r
                    dst = cute.make_tensor(
                        (mY16.iterator + grow * ldh + hcol0 + c0).align(16), cute.make_layout((8,))
                    )
                    dst.store(hf.to(cutlass.BFloat16))
                    if cutlass.const_expr(self.save):
                        dg = cute.make_tensor(
                            (mS16.iterator + grow * lds + gcol0 + c0).align(16),
                            cute.make_layout((8,)),
                        )
                        dg.store(g.to(cutlass.BFloat16))
                        du = cute.make_tensor(
                            (mS16.iterator + grow * lds + gcol0 + 128 + c0).align(16),
                            cute.make_layout((8,)),
                        )
                        du.store(u.to(cutlass.BFloat16))
        else:
            qd = hq * DH
            gw = (N - 3 * qd) // 2
            n0 = nt * DH
            sc = cutlass.Int32(1 if self.scatter else 0)
            is_norm = cutlass.Int32(0)
            _is_k = cutlass.Int32(0)
            dead = cutlass.Int32(0)
            dst0 = n0
            save0 = cutlass.Int32(0)
            if n0 < qd:
                is_norm = 1
                save0 = n0
                dead = sc
            elif n0 < qd + gw:
                dst0 = n0 + qd * sc
            elif n0 < 2 * qd + gw:
                is_norm = 1
                _is_k = 1
                save0 = n0 - gw
                dst0 = n0 + qd * sc
                dead = sc
            elif n0 < 3 * qd + gw:
                dst0 = n0 + 2 * qd * sc
                dead = sc
            else:
                dst0 = n0 + 3 * qd * sc
            ld16 = mY16.layout.stride[0]
            ld32 = mY32.layout.stride[0]
            rsub = tidx // 16
            c0 = (tidx % 16) * 8
            gfr = gpre
            zfr = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            zfr.fill(0.0)
            ofr = cute.make_rmem_tensor((8,), cutlass.Float32)
            inv_dh = cutlass.Float32(1.0 / DH)
            rpp = self.nthr // 16
            if cutlass.const_expr(bm <= 64):
                for p in cutlass.range(bm // rpp, unroll=1):
                    r = p * rpp + rsub
                    grow = row_base + r
                    v = cute.make_tensor(
                        (sC.iterator + r * sc_ld + c0).align(16), cute.make_layout((8,))
                    ).load()
                    ofr.store(v)
                    if is_norm != 0:
                        ss = (v * v).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)
                        ss = cute.arch.warp_reduction(ss, _add, threads_in_group=16)
                        rr = cute.math.rsqrt(ss * inv_dh + eps, fastmath=True)
                        ofr.store((v * rr) * gfr.load())
                    if grow < M:
                        dst = cute.make_tensor(
                            (mY16.iterator + grow * ld16 + dst0 + c0).align(16),
                            cute.make_layout((8,)),
                        )
                        dst.store(ofr.load().to(cutlass.BFloat16))
                        if cutlass.const_expr(self.scatter):
                            if dead != 0:
                                dz = cute.make_tensor(
                                    (mY16.iterator + grow * ld16 + dst0 + qd + c0).align(16),
                                    cute.make_layout((8,)),
                                )
                                dz.store(zfr.load())
                        if cutlass.const_expr(self.save):
                            if is_norm != 0:
                                ds = cute.make_tensor(
                                    (mY32.iterator + grow * ld32 + save0 + c0).align(16),
                                    cute.make_layout((8,)),
                                )
                                ds.store(v)
            else:
                for p in cutlass.range_constexpr(bm // rpp):
                    r = p * rpp + rsub
                    grow = row_base + r
                    v = cute.make_tensor(
                        (sC.iterator + r * sc_ld + c0).align(16), cute.make_layout((8,))
                    ).load()
                    ofr.store(v)
                    if is_norm != 0:
                        ss = (v * v).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)
                        ss = cute.arch.warp_reduction(ss, _add, threads_in_group=16)
                        rr = cute.math.rsqrt(ss * inv_dh + eps, fastmath=True)
                        ofr.store((v * rr) * gfr.load())
                    if grow < M:
                        dst = cute.make_tensor(
                            (mY16.iterator + grow * ld16 + dst0 + c0).align(16),
                            cute.make_layout((8,)),
                        )
                        dst.store(ofr.load().to(cutlass.BFloat16))
                        if cutlass.const_expr(self.scatter):
                            if dead != 0:
                                dz = cute.make_tensor(
                                    (mY16.iterator + grow * ld16 + dst0 + qd + c0).align(16),
                                    cute.make_layout((8,)),
                                )
                                dz.store(zfr.load())
                        if cutlass.const_expr(self.save):
                            if is_norm != 0:
                                ds = cute.make_tensor(
                                    (mY32.iterator + grow * ld32 + save0 + c0).align(16),
                                    cute.make_layout((8,)),
                                )
                                ds.store(v)

    @cute.jit
    def _gather_b(
        self,
        mB,
        tiled_copy_B: cute.TiledCopy,
        tBsB,
        g_off,
        g_n: cutlass.Constexpr,
        kk: cutlass.Int32,
        stage: cutlass.Int32,
    ):
        """cp.async of k-tile kk of this thread's gathered B rows (16 B per row) into pipeline stage `stage`."""
        for p in cutlass.range_constexpr(g_n):
            dst = tBsB[None, p, None, stage]
            src = cute.make_tensor(
                (mB.iterator + g_off[p] + cute.assume(kk * self.bk, divby=self.bk)).align(16),
                cute.make_layout(dst.shape),
            )
            cute.copy(tiled_copy_B, src, dst)

    @cute.jit
    def _odv_tail(
        self,
        mA2,
        mB2,
        sA,
        sB,
        tCsA_v,
        tCsB_v,
        tCrA_v,
        tCrB_v,
        tCrA,
        tCrB,
        tCrC,
        tiled_s2r_A,
        tiled_s2r_B,
        tiled_mma,
        tidx: cutlass.Int32,
        mt: cutlass.Int32,
        nt: cutlass.Int32,
        s_idx: cutlass.Int32,
        nsplit: cutlass.Int32,
        M: cutlass.Int32,
        stage: cutlass.Constexpr,
    ):
        """Accumulate bf16_rne(a2) @ w2.T through one selected shared-memory pipeline stage."""
        bm, bn, bk = self.bm, self.bn, self.bk
        num_k_block = cute.size(tCrA, mode=[2])
        K2 = mA2.shape[1]
        t_tiles = (K2 + bk - 1) // bk
        if s_idx != nsplit - 1:
            t_tiles = 0
        cpr = bk // 8
        na = (bm * cpr + self.nthr - 1) // self.nthr
        nb = (bn * cpr + self.nthr - 1) // self.nthr
        sA0 = sA[None, None, stage]
        sB0 = sB[None, None, stage]
        idx = cutlass.Int32(0)
        r = cutlass.Int32(0)
        c = cutlass.Int32(0)
        gr = cutlass.Int32(0)
        gk = cutlass.Int32(0)
        for t in range(t_tiles):
            for i in cutlass.range_constexpr(na):
                idx = tidx + i * self.nthr
                r = idx // cpr
                c = (idx % cpr) * 8
                if idx < bm * cpr:
                    frag = cute.make_rmem_tensor((1, 8), cutlass.BFloat16)
                    frag.fill(0.0)
                    gr = mt * bm + r
                    gk = t * bk + c
                    if gr < M and gk < K2:
                        src = cute.make_tensor(
                            (mA2.iterator + gr * mA2.layout.stride[0] + gk).align(16),
                            cute.make_layout((1, 8)),
                        )
                        frag.store(src.load().to(cutlass.BFloat16))
                    dst = cute.local_tile(sA0, (1, 8), (r, c // 8))
                    cute.autovec_copy(frag, dst)
            for i in cutlass.range_constexpr(nb):
                idx = tidx + i * self.nthr
                r = idx // cpr
                c = (idx % cpr) * 8
                if idx < bn * cpr:
                    frag = cute.make_rmem_tensor((1, 8), cutlass.BFloat16)
                    frag.fill(0.0)
                    gk = t * bk + c
                    if gk < K2:
                        src = cute.make_tensor(
                            (mB2.iterator + (nt * bn + r) * mB2.layout.stride[0] + gk).align(16),
                            cute.make_layout((1, 8)),
                        )
                        frag.store(src.load())
                    dst = cute.local_tile(sB0, (1, 8), (r, c // 8))
                    cute.autovec_copy(frag, dst)
            cute.arch.sync_threads()
            for k_block in cutlass.range_constexpr(num_k_block):
                cute.copy(
                    tiled_s2r_A, tCsA_v[None, None, k_block, stage], tCrA_v[None, None, k_block]
                )
                cute.copy(
                    tiled_s2r_B, tCsB_v[None, None, k_block, stage], tCrB_v[None, None, k_block]
                )
                cute.gemm(
                    tiled_mma, tCrC, tCrA[None, None, k_block], tCrB[None, None, k_block], tCrC
                )
            cute.arch.sync_threads()


MAX_SPLIT = 8
