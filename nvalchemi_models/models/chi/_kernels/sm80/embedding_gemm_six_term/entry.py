# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi x6 (six_term) GEMM family for sm_80 (A100) in CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import embedding_gemm_small_m
import long_stream
import torch
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32

RASTER_G = 8
EPI_PLAIN = 0
EPI_ACT = 1


class X6Gemm:
    def __init__(
        self,
        bm,
        bn,
        atom_m,
        atom_n,
        stages,
        a_mmajor,
        b_nmajor,
        b_bits,
        epi,
        has_bias,
        save,
        splitk,
        acc_smem=True,
        pf_b=True,
        min_blocks=0,
        direct12=False,
        full_tiles=False,
        bk=64,
        n_partition=0,
        static_n=None,
        static_k=None,
        static_m=None,
        static_ldc=None,
        static_s=None,
        raster_full=False,
    ):
        self.static_n, self.static_k = int(static_n), int(static_k)
        self.static_m = int(static_m) if splitk else None
        self.static_ldc = int(static_ldc) if splitk else None
        self.static_s = int(static_s) if splitk else None
        self.bm, self.bn, self.bk = bm, bn, bk
        self.atom_m, self.atom_n = atom_m, atom_n
        self.stages = stages
        self.a_mmajor = a_mmajor
        self.b_nmajor = b_nmajor
        self.b_bits = b_bits
        self.b_copy_threads = (
            64 if (not b_nmajor and bn == 80 and bk == 32) else atom_m * atom_n * 32
        )
        self.epi = epi
        self.has_bias = has_bias
        self.save = save
        self.splitk = splitk
        self.num_threads = atom_m * atom_n * 32
        self.acc_per_thread = (bm * bn) // self.num_threads
        self.acc_smem = acc_smem
        self.pf_b = pf_b
        self.min_blocks = min_blocks
        self.direct12 = direct12
        self.two_split = bool(pf_b and direct12)
        self.defer_residual = bool(self.two_split and (bm == 128 or (bm == 64 and bn <= 64)))
        self.full_tiles = full_tiles
        self.branchless_boundary = bool(
            (bm, bn, bk) not in ((64, 32, 64), (64, 48, 64), (32, 64, 64))
            and full_tiles
            and direct12
            and pf_b
            and stages == 2
            and self.static_k % bk == 0
            and (self.static_k // bk) // (self.static_s if splitk else 1) >= 2
        )
        self.raster_g = 512 // bm
        self.raster_full = bool(raster_full)
        self.shifted = False
        self.n_partition = n_partition
        self.early_bar = bool(pf_b and direct12 and not b_nmajor and bm == 64)
        self.porder = 0 if (bm == 64 and not b_nmajor and not full_tiles) else 3
        atom_tile_n = 8 if bn == 8 else atom_n * 16
        if not (bm % (atom_m * 16) == 0 and bn % atom_tile_n == 0):
            raise AssertionError(
                "assertion failed: bm % (atom_m * 16) == 0 and bn % atom_tile_n == 0"
            )

    @cute.jit
    def __call__(
        self,
        pA: cute.Pointer,
        pBh: cute.Pointer,
        pBm: cute.Pointer,
        pBl: cute.Pointer,
        pC: cute.Pointer,
        pC2: cute.Pointer,
        pBias: cute.Pointer,
        pSid: cute.Pointer,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        ldc: cutlass.Int32,
        S: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.splitk):
            M, N, K = self.static_m, self.static_n, self.static_k
            ldc, S = self.static_ldc, self.static_s
        elif cutlass.const_expr(self.b_nmajor):
            N, K = self.static_n, self.static_k
        if cutlass.const_expr(self.a_mmajor):
            mA = cute.make_tensor(pA, cute.make_layout((M, K), stride=(1, cute.assume(M, divby=4))))
        else:
            mA = cute.make_tensor(pA, cute.make_layout((M, K), stride=(self.static_k, 1)))
        if cutlass.const_expr(self.b_nmajor):
            lB = cute.make_layout((N, K), stride=(1, cute.assume(N, divby=8)))
        else:
            if cutlass.const_expr(self.b_bits == 128):
                lB = cute.make_layout((N, K), stride=(self.static_k, 1))
            else:
                lB = cute.make_layout((N, K), stride=(self.static_k, 1))
        mBh = cute.make_tensor(pBh, lB)
        mBm = cute.make_tensor(pBm, lB)
        mBl = cute.make_tensor(pBl, lB)
        if cutlass.const_expr(self.splitk):
            ldc8 = cute.assume(ldc, divby=8)
            mC = cute.make_tensor(pC, cute.make_layout((M, ldc8, S), stride=(ldc8, 1, M * ldc8)))
        else:
            ldc8 = cute.assume(ldc, divby=8)
            mC = cute.make_tensor(pC, cute.make_layout((M, ldc8, 1), stride=(ldc8, 1, 0)))
        mC2 = cute.make_tensor(
            pC2, cute.make_layout((M, ldc), stride=(cute.assume(ldc, divby=8), 1))
        )
        mBias = cute.make_tensor(pBias, cute.make_layout((N,)))
        mSid = cute.make_tensor(pSid, cute.make_layout((M,)))

        bm, bn, bk, st = self.bm, self.bn, self.bk, self.stages

        if cutlass.const_expr(self.a_mmajor):
            a_atom = cute.make_composed_layout(
                cute.make_swizzle(2, 3, 3), 0, cute.make_layout((32, 8), stride=(1, 32))
            )
        else:
            a_atom = cute.make_composed_layout(
                cute.make_swizzle(2, 3, 2), 0, cute.make_layout((8, 32), stride=(32, 1))
            )
        sA_layout = cute.tile_to_shape(a_atom, (bm, bk, st), (0, 1, 2))
        if cutlass.const_expr(self.b_nmajor):
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((64, 8), stride=(1, 64))
            )
        else:
            if cutlass.const_expr(bk % 64 == 0):
                b_atom = cute.make_composed_layout(
                    cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
                )
            else:
                b_atom = cute.make_composed_layout(
                    cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
                )
        sB_layout = cute.tile_to_shape(b_atom, (bn, bk, st), (0, 1, 2))

        atom_cp_a = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            F32,
            num_bits_per_copy=128,
        )
        if cutlass.const_expr(self.a_mmajor):
            tl = cute.make_layout((bm // 4, self.num_threads // (bm // 4)), stride=(1, bm // 4))
            vl = cute.make_layout((4, 1))
        else:
            tl = cute.make_layout((self.num_threads // (bk // 4), bk // 4), stride=(bk // 4, 1))
            vl = cute.make_layout((1, 4))
        tiled_copy_A = cute.make_tiled_copy_tv(atom_cp_a, tl, vl)

        if cutlass.const_expr(self.b_nmajor):
            atom_cp_b = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                BF16,
                num_bits_per_copy=128,
            )
            tlb = cute.make_layout((bn // 8, self.num_threads // (bn // 8)), stride=(1, bn // 8))
            vlb = cute.make_layout((8, 1))
        else:
            ve = self.b_bits // 16
            if cutlass.const_expr(self.b_bits == 128):
                atom_cp_b = cute.make_copy_atom(
                    cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                    BF16,
                    num_bits_per_copy=self.b_bits,
                )
            else:
                atom_cp_b = cute.make_copy_atom(
                    cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS),
                    BF16,
                    num_bits_per_copy=self.b_bits,
                )
            tlb = cute.make_layout(
                (self.b_copy_threads // (bk // ve), bk // ve), stride=(bk // ve, 1)
            )
            vlb = cute.make_layout((1, ve))
        tiled_copy_B = cute.make_tiled_copy_tv(atom_cp_b, tlb, vlb)

        op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
        mma_n = 8 if cutlass.const_expr(bn == 8) else self.atom_n * 16
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.atom_m, self.atom_n, 1)),
            permutation_mnk=(self.atom_m * 16, mma_n, 16),
        )

        tn_all = cute.ceil_div(ldc, bn)
        tn_full = N // bn
        if cutlass.const_expr(self.n_partition == 1):
            tn_grid = tn_full
        elif cutlass.const_expr(self.n_partition == 2):
            tn_grid = 1 if cutlass.const_expr(bn == 8) else tn_all - tn_full
        else:
            tn_grid = tn_all
        grid = (cute.ceil_div(M, bm) * tn_grid, 1, S)
        self.kernel(
            mA,
            mBh,
            mBm,
            mBl,
            mC,
            mC2,
            mBias,
            mSid,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(
            grid=grid,
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.jit
    def split3(self, src: cute.Tensor, dh: cute.Tensor, dm: cute.Tensor, dl: cute.Tensor):
        """On-chip x6 split of an fp32 fragment: hi = rn(x), mid = rn(x - hi), lo = rn(x - hi - mid)."""
        x = src.load()
        dh.store(x.to(BF16))
        hf = cute.make_fragment_like(src)
        self.widen_bf16(dh, hf)
        r = x - hf.load()
        dm.store(r.to(BF16))
        mf = cute.make_fragment_like(src)
        self.widen_bf16(dm, mf)
        dl.store((r - mf.load()).to(BF16))

    @cute.jit
    def split_hi(self, src: cute.Tensor, dh: cute.Tensor):
        """Prepare RN hi; 128-row tiles retain raw A until HL has issued."""
        x = src.load()
        dh.store(x.to(BF16))
        if cutlass.const_expr(not self.defer_residual):
            hf = cute.make_fragment_like(src)
            self.widen_bf16(dh, hf)
            src.store(x - hf.load())

    @cute.jit
    def split_midlo(self, residual: cute.Tensor, dh: cute.Tensor, dm: cute.Tensor, dl: cute.Tensor):
        """Finish the same RN split, deferring hi reconstruction under HL on 128-row tiles."""
        if cutlass.const_expr(self.defer_residual):
            hf = cute.make_fragment_like(residual)
            self.widen_bf16(dh, hf)
            r = residual.load() - hf.load()
        else:
            r = residual.load()
        dm.store(r.to(BF16))
        mf = cute.make_fragment_like(residual)
        self.widen_bf16(dm, mf)
        dl.store((r - mf.load()).to(BF16))

    @cute.jit
    def prepare_a(self, src: cute.Tensor, dh: cute.Tensor, dm: cute.Tensor, dl: cute.Tensor):
        if cutlass.const_expr(self.two_split):
            self.split_hi(src, dh)
        else:
            self.split3(src, dh, dm, dl)

    @cute.jit
    def acc_add(self, sAcc: cute.Tensor, tidx: cutlass.Int32, q: cute.Tensor, t4: cute.Tensor):
        """main += q (RN fp32 adds) on this thread's smem slots, 16-byte vectors."""
        for v in cutlass.range_constexpr(cute.size(q) // 4):
            cute.autovec_copy(sAcc[(None, v), tidx], t4)
            for j in cutlass.range_constexpr(4):
                t4[j] = t4[j] + q[v * 4 + j]
            cute.autovec_copy(t4, sAcc[(None, v), tidx])

    @cute.jit
    def load_kblock(
        self,
        tCsA: cute.Tensor,
        tXsBl: cute.Tensor,
        tXsBm: cute.Tensor,
        tXsBh: cute.Tensor,
        fA: cute.Tensor,
        tXrBl: cute.Tensor,
        tXrBm: cute.Tensor,
        tXrBh: cute.Tensor,
        tiled_s2r_B: cute.TiledCopy,
        kb: cutlass.Constexpr,
        stage: cutlass.Int32,
    ):
        """smem -> registers for one k16 block: the fp32 A fragment and the three B plane fragments."""
        cute.autovec_copy(tCsA[None, None, kb, stage], fA)
        cute.copy(tiled_s2r_B, tXsBl[None, None, kb, stage], tXrBl[None, None, kb])
        cute.copy(tiled_s2r_B, tXsBm[None, None, kb, stage], tXrBm[None, None, kb])
        cute.copy(tiled_s2r_B, tXsBh[None, None, kb, stage], tXrBh[None, None, kb])

    @cute.jit
    def load_b(
        self,
        tXsBl: cute.Tensor,
        tXsBm: cute.Tensor,
        tXsBh: cute.Tensor,
        tXrBl: cute.Tensor,
        tXrBm: cute.Tensor,
        tXrBh: cute.Tensor,
        tiled_s2r_B: cute.TiledCopy,
        kb: cutlass.Constexpr,
        stage: cutlass.Int32,
    ):
        cute.copy(tiled_s2r_B, tXsBl[None, None, kb, stage], tXrBl[None, None, kb])
        cute.copy(tiled_s2r_B, tXsBm[None, None, kb, stage], tXrBm[None, None, kb])
        cute.copy(tiled_s2r_B, tXsBh[None, None, kb, stage], tXrBh[None, None, kb])

    @cute.jit
    def widen_bf16(self, b: cute.Tensor, f: cute.Tensor):
        """Exact bf16 -> fp32 of a register fragment (bf16 bits into the upper half of the fp32 word)."""
        bu = cute.recast_tensor(b, cutlass.Uint32)
        fu = cute.recast_tensor(f, cutlass.Uint32)
        for j in cutlass.range_constexpr(cute.size(bu)):
            u = bu[j]
            fu[2 * j] = u << cutlass.Uint32(16)
            fu[2 * j + 1] = u & cutlass.Uint32(0xFFFF0000)

    @cute.jit
    def boundary(
        self,
        kt1,
        k_tile,
        rs,
        interior,
        tAgA: cute.Tensor,
        tAsA: cute.Tensor,
        tBgBh: cute.Tensor,
        tBgBm: cute.Tensor,
        tBgBl: cute.Tensor,
        tBsBh: cute.Tensor,
        tBsBm: cute.Tensor,
        tBsBl: cute.Tensor,
        tApA: cute.Tensor,
        tBpB: cute.Tensor,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tCsA: cute.Tensor,
        tXsBl: cute.Tensor,
        tXsBm: cute.Tensor,
        tXsBh: cute.Tensor,
        fA32,
        tXrBl: cute.Tensor,
        tXrBm: cute.Tensor,
        tXrBh: cute.Tensor,
        tiled_s2r_B: cute.TiledCopy,
        tKpA: cute.Tensor,
        tKpB: cute.Tensor,
    ):
        """k-tile boundary: every thread has its stage-rs fragments in registers, so after the barrier stage rs is free for tile k_tile + 2 and tile k_tile + 1 (stage 1 - rs) has landed; then block 0 of tile k_tile + 1."""
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.branchless_boundary):
            kl = cutlass.min(k_tile + 2, kt1 - 1)
            live = k_tile + 2 < kt1
            for i in cutlass.range_constexpr(cute.size(tKpA)):
                tKpA[i] = live
            for i in cutlass.range_constexpr(cute.size(tKpB)):
                tKpB[i] = live
            cute.copy(
                tiled_copy_A, tAgA[None, None, None, kl], tAsA[None, None, None, rs], pred=tKpA
            )
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                cute.copy(
                    tiled_copy_B,
                    tBgBh[None, None, None, kl],
                    tBsBh[None, None, None, rs],
                    pred=tKpB,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBm[None, None, None, kl],
                    tBsBm[None, None, None, rs],
                    pred=tKpB,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBl[None, None, None, kl],
                    tBsBl[None, None, None, rs],
                    pred=tKpB,
                )
            cute.arch.cp_async_commit_group()
            cute.autovec_copy(tCsA[None, None, 0, 1 - rs], fA32[0])
            cute.copy(tiled_s2r_B, tXsBl[None, None, 0, 1 - rs], tXrBl[None, None, 0])
        else:
            if k_tile + 2 < kt1:
                if cutlass.const_expr(self.full_tiles) or (
                    interior and cutlass.const_expr(not self.b_nmajor and self.bm == 128)
                ):
                    cute.copy(
                        tiled_copy_A, tAgA[None, None, None, k_tile + 2], tAsA[None, None, None, rs]
                    )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBh[None, None, None, k_tile + 2],
                            tBsBh[None, None, None, rs],
                        )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBm[None, None, None, k_tile + 2],
                            tBsBm[None, None, None, rs],
                        )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBl[None, None, None, k_tile + 2],
                            tBsBl[None, None, None, rs],
                        )
                else:
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, None, k_tile + 2],
                        tAsA[None, None, None, rs],
                        pred=tApA,
                    )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBh[None, None, None, k_tile + 2],
                            tBsBh[None, None, None, rs],
                            pred=tBpB,
                        )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBm[None, None, None, k_tile + 2],
                            tBsBm[None, None, None, rs],
                            pred=tBpB,
                        )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBl[None, None, None, k_tile + 2],
                            tBsBl[None, None, None, rs],
                            pred=tBpB,
                        )
            cute.arch.cp_async_commit_group()
            if k_tile + 1 < kt1:
                if cutlass.const_expr(self.pf_b):
                    cute.autovec_copy(tCsA[None, None, 0, 1 - rs], fA32[0])
                    cute.copy(tiled_s2r_B, tXsBl[None, None, 0, 1 - rs], tXrBl[None, None, 0])
                else:
                    self.load_kblock(
                        tCsA,
                        tXsBl,
                        tXsBm,
                        tXsBh,
                        fA32[0],
                        tXrBl,
                        tXrBm,
                        tXrBh,
                        tiled_s2r_B,
                        0,
                        1 - rs,
                    )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mC: cute.Tensor,
        mC2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lin, _, bidz = cute.arch.block_idx()
        tm = (mA.shape[0] + self.bm - 1) // self.bm
        tn = (mC.shape[1] + self.bn - 1) // self.bn
        n_tile_offset = 0
        if cutlass.const_expr(self.n_partition == 1):
            tn = mBh.shape[0] // self.bn
        elif cutlass.const_expr(self.n_partition == 2):
            if cutlass.const_expr(self.bn == 8):
                n_tile_offset = (mBh.shape[0] // 64) * 8
                tn = 1
            else:
                n_tile_offset = mBh.shape[0] // self.bn
                tn = tn - n_tile_offset
        grp = lin // (self.raster_g * tn)
        first_m = grp * self.raster_g
        if cutlass.const_expr(self.raster_full):
            gsz = self.raster_g
        else:
            gsz = cutlass.min(tm - first_m, self.raster_g)
        rem = lin - grp * (self.raster_g * tn)
        bidx = first_m + rem % gsz
        bidy = n_tile_offset + rem // gsz
        if cutlass.const_expr(self.splitk):
            nsplit = self.static_s
        else:
            nsplit = cute.arch.grid_dim()[2]
        bm, bn, bk = self.bm, self.bn, self.bk
        M = mA.shape[0]
        K = mA.shape[1]
        N = mBh.shape[0]
        NY = mC.shape[1]

        gA = cute.local_tile(mA, (bm, bk), (bidx, None))
        gBh = cute.local_tile(mBh, (bn, bk), (bidy, None))
        gBm = cute.local_tile(mBm, (bn, bk), (bidy, None))
        gBl = cute.local_tile(mBl, (bn, bk), (bidy, None))
        gC = cute.local_tile(mC[None, None, bidz], (bm, bn), (bidx, bidy))
        gC2 = cute.local_tile(mC2, (bm, bn), (bidx, bidy))
        dm = 0
        dn = 0
        if cutlass.const_expr(self.shifted):
            dm = cutlass.min(bidx * bm, M - bm) - bidx * bm
            dn = cutlass.min(bidy * bn, N - bn) - bidy * bn
            gA = cute.domain_offset((dm, 0, 0), gA)
            gBh = cute.domain_offset((dn, 0, 0), gBh)
            gBm = cute.domain_offset((dn, 0, 0), gBm)
            gBl = cute.domain_offset((dn, 0, 0), gBl)
            gC = cute.domain_offset((dm, dn), gC)
            gC2 = cute.domain_offset((dm, dn), gC2)
            gC = cute.make_tensor(gC.iterator.align(8), gC.layout)
            gC2 = cute.make_tensor(gC2.iterator.align(8), gC2.layout)

        residual_k = K - cutlass.Int32(bk) * cute.size(gA, mode=[2])
        gA = cute.domain_offset((0, residual_k, 0), gA)
        gBh = cute.domain_offset((0, residual_k, 0), gBh)
        gBm = cute.domain_offset((0, residual_k, 0), gBm)
        gBl = cute.domain_offset((0, residual_k, 0), gBl)
        gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
        b_al = 16 if cutlass.const_expr(self.b_nmajor or self.b_bits == 128) else 8
        gBh = cute.make_tensor(gBh.iterator.align(b_al), gBh.layout)
        gBm = cute.make_tensor(gBm.iterator.align(b_al), gBm.layout)
        gBl = cute.make_tensor(gBl.iterator.align(b_al), gBl.layout)

        cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (bm, bk), (bidx, None))
        cB = cute.local_tile(cute.make_identity_tensor(mBh.shape), (bn, bk), (bidy, None))
        cA = cute.domain_offset((0, residual_k, 0), cA)
        cB = cute.domain_offset((0, residual_k, 0), cB)

        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(F32, sA_layout, 128)
        sBh = smem.allocate_tensor(BF16, sB_layout, 128)
        sBm = smem.allocate_tensor(BF16, sB_layout, 128)
        sBl = smem.allocate_tensor(BF16, sB_layout, 128)
        nv = self.acc_per_thread // 4
        sAcc = None
        if cutlass.const_expr(self.acc_smem):
            sAcc = smem.allocate_tensor(
                F32,
                cute.make_layout(
                    ((4, nv), self.num_threads), stride=((1, 4 * self.num_threads), 4)
                ),
                128,
            )

        thr_cp_A = tiled_copy_A.get_slice(tidx)
        thr_cp_B = tiled_copy_B.get_slice(tidx % self.b_copy_threads)
        tAgA = thr_cp_A.partition_S(gA)
        tAsA = thr_cp_A.partition_D(sA)
        tAcA = thr_cp_A.partition_S(cA)
        tBgBh = thr_cp_B.partition_S(gBh)
        tBgBm = thr_cp_B.partition_S(gBm)
        tBgBl = thr_cp_B.partition_S(gBl)
        tBsBh = thr_cp_B.partition_D(sBh)
        tBsBm = thr_cp_B.partition_D(sBm)
        tBsBl = thr_cp_B.partition_D(sBl)
        tBcB = thr_cp_B.partition_S(cB)

        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        tBpB = cute.make_rmem_tensor(
            cute.make_layout(
                (tBgBh.shape[0][1], cute.size(tBgBh, mode=[1]), cute.size(tBgBh, mode=[2])),
                stride=(cute.size(tBgBh, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        tKpA = cute.make_rmem_tensor(tApA.layout, cutlass.Boolean)
        tKpB = cute.make_rmem_tensor(tBpB.layout, cutlass.Boolean)
        if cutlass.const_expr(not self.full_tiles):
            for rv in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rv, m, 0] = cute.elem_less(tAcA[(0, rv), m, 0, 0][0], M)
            for rv in range(tBpB.shape[0]):
                for n in range(tBpB.shape[1]):
                    tBpB[rv, n, 0] = cute.elem_less(tBcB[(0, rv), n, 0, 0][0], N)

        interior = ((bidx + 1) * bm <= M) and ((bidy + 1) * bn <= N)
        if cutlass.const_expr(not self.full_tiles) and ((K % bk != 0) or (not interior)):
            tAsA.fill(0.0)
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                tBsBh.fill(0.0)
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                tBsBm.fill(0.0)
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                tBsBl.fill(0.0)
        cute.arch.sync_threads()

        k_tile_total = cute.size(tAgA, mode=[3])
        kt0 = (bidz * k_tile_total) // nsplit
        kt1 = ((bidz + 1) * k_tile_total) // nsplit

        if cutlass.const_expr(self.full_tiles) or (
            interior and cutlass.const_expr(not self.b_nmajor) and K % bk == 0
        ):
            cute.copy(tiled_copy_A, tAgA[None, None, None, kt0], tAsA[None, None, None, 0])
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                cute.copy(tiled_copy_B, tBgBh[None, None, None, kt0], tBsBh[None, None, None, 0])
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                cute.copy(tiled_copy_B, tBgBm[None, None, None, kt0], tBsBm[None, None, None, 0])
            if (
                cutlass.const_expr(self.b_copy_threads == self.num_threads)
                or cute.arch.thread_idx()[0] < self.b_copy_threads
            ):
                cute.copy(tiled_copy_B, tBgBl[None, None, None, kt0], tBsBl[None, None, None, 0])
        else:
            for k in range(tApA.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, kt0][1]):
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, k, kt0],
                        tAsA[None, None, k, 0],
                        pred=tApA[None, None, k],
                    )
            for k in range(tBpB.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tBcB[0, 0, k, kt0][1]):
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBh[None, None, k, kt0],
                            tBsBh[None, None, k, 0],
                            pred=tBpB[None, None, k],
                        )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBm[None, None, k, kt0],
                            tBsBm[None, None, k, 0],
                            pred=tBpB[None, None, k],
                        )
                    if (
                        cutlass.const_expr(self.b_copy_threads == self.num_threads)
                        or cute.arch.thread_idx()[0] < self.b_copy_threads
                    ):
                        cute.copy(
                            tiled_copy_B,
                            tBgBl[None, None, k, kt0],
                            tBsBl[None, None, k, 0],
                            pred=tBpB[None, None, k],
                        )
        cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsBh = thr_mma.partition_B(sBh)
        tCgC = thr_mma.partition_C(gC)
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrP = tiled_mma.make_fragment_C(tCgC)
        tCrQ = tiled_mma.make_fragment_C(tCgC)

        atom_s2r_B = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_nmajor, 4), BF16)
        tiled_s2r_B = cute.make_tiled_copy_B(atom_s2r_B, tiled_mma)
        thr_s2r_B = tiled_s2r_B.get_slice(tidx)
        tXsBh = thr_s2r_B.partition_S(sBh)
        tXsBm = thr_s2r_B.partition_S(sBm)
        tXsBl = thr_s2r_B.partition_S(sBl)
        num_k_block = cute.size(tCsA, mode=[2])

        fA32 = [cute.make_fragment_like(tCsA[None, None, 0, 0]) for _ in range(num_k_block)]
        fAh = [cute.make_fragment_like(fA32[0], BF16) for _ in range(num_k_block)]
        fAm = [cute.make_fragment_like(fA32[0], BF16) for _ in range(num_k_block)]
        fAl = [cute.make_fragment_like(fA32[0], BF16) for _ in range(num_k_block)]
        fBh = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        fBm = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        fBl = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        tXrBh = thr_s2r_B.retile(fBh)
        tXrBm = thr_s2r_B.retile(fBm)
        tXrBl = thr_s2r_B.retile(fBl)

        _nacc = cute.size(tCrQ)
        t4 = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        t4.fill(0.0)
        if cutlass.const_expr(self.acc_smem):
            for v in cutlass.range_constexpr(nv):
                cute.autovec_copy(t4, sAcc[(None, v), tidx])
        else:
            tCrC.fill(0.0)

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if kt0 + 1 < kt1:
            if cutlass.const_expr(self.full_tiles) or (
                interior and cutlass.const_expr(not self.b_nmajor)
            ):
                cute.copy(tiled_copy_A, tAgA[None, None, None, kt0 + 1], tAsA[None, None, None, 1])
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B, tBgBh[None, None, None, kt0 + 1], tBsBh[None, None, None, 1]
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B, tBgBm[None, None, None, kt0 + 1], tBsBm[None, None, None, 1]
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B, tBgBl[None, None, None, kt0 + 1], tBsBl[None, None, None, 1]
                    )
            else:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, kt0 + 1],
                    tAsA[None, None, None, 1],
                    pred=tApA,
                )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBh[None, None, None, kt0 + 1],
                        tBsBh[None, None, None, 1],
                        pred=tBpB,
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBm[None, None, None, kt0 + 1],
                        tBsBm[None, None, None, 1],
                        pred=tBpB,
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBl[None, None, None, kt0 + 1],
                        tBsBl[None, None, None, 1],
                        pred=tBpB,
                    )
        cute.arch.cp_async_commit_group()
        self.load_kblock(tCsA, tXsBl, tXsBm, tXsBh, fA32[0], tXrBl, tXrBm, tXrBh, tiled_s2r_B, 0, 0)
        self.prepare_a(fA32[0], fAh[0], fAm[0], fAl[0])

        for k_tile in range(kt0, kt1):
            rs = (k_tile - kt0) % 2
            for kb in cutlass.range_constexpr(num_k_block):
                if cutlass.const_expr(self.direct12 and kb % 2 == 0):
                    tCrQ.fill(0.0)
                ah, am, al = fAh[kb], fAm[kb], fAl[kb]
                bh = fBh[None, None, kb]
                bmid = fBm[None, None, kb]
                blo = fBl[None, None, kb]
                if cutlass.const_expr(self.direct12):
                    part = tCrQ
                else:
                    part = tCrP
                    part.fill(0.0)
                if cutlass.const_expr(self.pf_b):
                    if cutlass.const_expr(kb + 1 < num_k_block):
                        cute.autovec_copy(tCsA[None, None, kb + 1, rs], fA32[kb + 1])
                    cute.copy(tiled_s2r_B, tXsBm[None, None, kb, rs], tXrBm[None, None, kb])
                    cute.gemm(tiled_mma, part, ah, blo, part)
                    cute.copy(tiled_s2r_B, tXsBh[None, None, kb, rs], tXrBh[None, None, kb])
                    if cutlass.const_expr(self.two_split):
                        self.split_midlo(fA32[kb], ah, am, al)
                    if cutlass.const_expr(self.porder & 1):
                        cute.gemm(tiled_mma, part, ah, bmid, part)
                        cute.gemm(tiled_mma, part, am, bmid, part)
                    else:
                        cute.gemm(tiled_mma, part, am, bmid, part)
                        cute.gemm(tiled_mma, part, ah, bmid, part)
                    if cutlass.const_expr(kb + 1 < num_k_block):
                        cute.copy(
                            tiled_s2r_B, tXsBl[None, None, kb + 1, rs], tXrBl[None, None, kb + 1]
                        )
                    if cutlass.const_expr(self.early_bar and kb == num_k_block - 1):
                        self.boundary(
                            kt1,
                            k_tile,
                            rs,
                            interior,
                            tAgA,
                            tAsA,
                            tBgBh,
                            tBgBm,
                            tBgBl,
                            tBsBh,
                            tBsBm,
                            tBsBl,
                            tApA,
                            tBpB,
                            tiled_copy_A,
                            tiled_copy_B,
                            tCsA,
                            tXsBl,
                            tXsBm,
                            tXsBh,
                            fA32,
                            tXrBl,
                            tXrBm,
                            tXrBh,
                            tiled_s2r_B,
                            tKpA,
                            tKpB,
                        )
                    if cutlass.const_expr(self.porder & 2):
                        cute.gemm(tiled_mma, part, am, bh, part)
                        cute.gemm(tiled_mma, part, al, bh, part)
                    else:
                        cute.gemm(tiled_mma, part, al, bh, part)
                        cute.gemm(tiled_mma, part, am, bh, part)
                    cute.gemm(tiled_mma, part, ah, bh, part)
                else:
                    if cutlass.const_expr(kb > 0):
                        self.load_b(tXsBl, tXsBm, tXsBh, tXrBl, tXrBm, tXrBh, tiled_s2r_B, kb, rs)
                    if cutlass.const_expr(kb + 1 < num_k_block):
                        cute.autovec_copy(tCsA[None, None, kb + 1, rs], fA32[kb + 1])
                    cute.gemm(tiled_mma, part, ah, blo, part)
                    cute.gemm(tiled_mma, part, am, bmid, part)
                    cute.gemm(tiled_mma, part, al, bh, part)
                    cute.gemm(tiled_mma, part, ah, bmid, part)
                    cute.gemm(tiled_mma, part, am, bh, part)
                    cute.gemm(tiled_mma, part, ah, bh, part)
                if cutlass.const_expr(kb == num_k_block - 1 and not (self.early_bar and self.pf_b)):
                    self.boundary(
                        kt1,
                        k_tile,
                        rs,
                        interior,
                        tAgA,
                        tAsA,
                        tBgBh,
                        tBgBm,
                        tBgBl,
                        tBsBh,
                        tBsBm,
                        tBsBl,
                        tApA,
                        tBpB,
                        tiled_copy_A,
                        tiled_copy_B,
                        tCsA,
                        tXsBl,
                        tXsBm,
                        tXsBh,
                        fA32,
                        tXrBl,
                        tXrBm,
                        tXrBh,
                        tiled_s2r_B,
                        tKpA,
                        tKpB,
                    )
                if cutlass.const_expr(not self.direct12):
                    if cutlass.const_expr(kb == 0):
                        tCrQ.store(tCrP.load())
                    else:
                        tCrQ.store(tCrQ.load() + tCrP.load())
                if cutlass.const_expr(kb + 1 < num_k_block):
                    self.prepare_a(fA32[kb + 1], fAh[kb + 1], fAm[kb + 1], fAl[kb + 1])
                else:
                    self.prepare_a(fA32[0], fAh[0], fAm[0], fAl[0])
                if cutlass.const_expr(self.direct12 and kb % 2 == 1):
                    if cutlass.const_expr(self.acc_smem):
                        self.acc_add(sAcc, tidx, tCrQ, t4)
                    else:
                        tCrC.store(tCrC.load() + tCrQ.load())
            if cutlass.const_expr(not self.direct12):
                if cutlass.const_expr(self.acc_smem):
                    self.acc_add(sAcc, tidx, tCrQ, t4)
                else:
                    tCrC.store(tCrC.load() + tCrQ.load())

        if cutlass.const_expr(self.acc_smem):
            for v in cutlass.range_constexpr(nv):
                cute.autovec_copy(sAcc[(None, v), tidx], t4)
                for j in cutlass.range_constexpr(4):
                    tCrC[v * 4 + j] = t4[j]
        cute.arch.cp_async_wait_group(0)

        cC = cute.local_tile(cute.make_identity_tensor((M, NY)), (bm, bn), (bidx, bidy))
        if cutlass.const_expr(self.shifted):
            cC = cute.domain_offset((dm, dn), cC)
        tCcC = thr_mma.partition_C(cC)
        if cutlass.const_expr(self.epi == EPI_PLAIN or self.splitk):
            v2 = cute.make_rmem_tensor(cute.make_layout((2,)), F32)
            for m in cutlass.range_constexpr(cute.size(tCrC, mode=[1])):
                for n in cutlass.range_constexpr(cute.size(tCrC, mode=[2])):
                    for j in cutlass.range_constexpr(2):
                        c0 = tCcC[(0, j), m, n]
                        c1 = tCcC[(1, j), m, n]
                        if cutlass.const_expr(self.shifted):
                            if c0[0] >= bidx * bm and c0[1] >= bidy * bn:
                                v2[0] = tCrC[(0, j), m, n]
                                v2[1] = tCrC[(1, j), m, n]
                                cute.autovec_copy(v2, tCgC[(None, j), m, n])
                        elif cute.elem_less(c0, (M, NY)) and cute.elem_less(c1, (M, NY)):
                            if c0[1] < N:
                                v2[0] = tCrC[(0, j), m, n]
                                v2[1] = tCrC[(1, j), m, n]
                            else:
                                v2.fill(0.0)
                            cute.autovec_copy(v2, tCgC[(None, j), m, n])
                        else:
                            for i in cutlass.range_constexpr(2):
                                c = tCcC[(i, j), m, n]
                                if cute.elem_less(c, (M, NY)):
                                    if c[1] < N:
                                        tCgC[(i, j), m, n] = tCrC[(i, j), m, n]
                                    else:
                                        tCgC[(i, j), m, n] = F32(0.0)
        else:
            tCgC2 = thr_mma.partition_C(gC2)
            nC = cute.size(tCrC)
            tBias = cute.make_fragment_like(tCrC)
            tLive = cute.make_fragment_like(tCrC, cutlass.Int32)
            for i in cutlass.range_constexpr(nC):
                c = tCcC[i]
                if cutlass.const_expr(self.has_bias):
                    tBias[i] = mBias[cutlass.min(c[1], N - 1)]
                tLive[i] = mSid[cutlass.min(c[0], M - 1)]
            yv = cute.make_fragment_like(tCrC)
            vv = cute.make_fragment_like(tCrC)
            for i in cutlass.range_constexpr(nC):
                v = tCrC[i]
                if cutlass.const_expr(self.has_bias):
                    v = v + tBias[i]
                s_ = v * cute.rcp(F32(1.0) + cute.math.exp(-v, fastmath=True), approx=True)
                if tLive[i] >= 0:
                    yv[i] = s_
                    vv[i] = v
                else:
                    yv[i] = F32(0.0)
                    vv[i] = F32(0.0)
            for m in cutlass.range_constexpr(cute.size(tCrC, mode=[1])):
                for n in cutlass.range_constexpr(cute.size(tCrC, mode=[2])):
                    for j in cutlass.range_constexpr(2):
                        c0 = tCcC[(0, j), m, n]
                        c1 = tCcC[(1, j), m, n]
                        if cutlass.const_expr(self.shifted):
                            if c0[0] >= bidx * bm and c0[1] >= bidy * bn:
                                cute.autovec_copy(yv[(None, j), m, n], tCgC[(None, j), m, n])
                                if cutlass.const_expr(self.save):
                                    cute.autovec_copy(vv[(None, j), m, n], tCgC2[(None, j), m, n])
                        elif cute.elem_less(c0, (M, N)) and cute.elem_less(c1, (M, N)):
                            cute.autovec_copy(yv[(None, j), m, n], tCgC[(None, j), m, n])
                            if cutlass.const_expr(self.save):
                                cute.autovec_copy(vv[(None, j), m, n], tCgC2[(None, j), m, n])
                        else:
                            for i in cutlass.range_constexpr(2):
                                if cute.elem_less(tCcC[(i, j), m, n], (M, N)):
                                    tCgC[(i, j), m, n] = yv[(i, j), m, n]
                                    if cutlass.const_expr(self.save):
                                        tCgC2[(i, j), m, n] = vv[(i, j), m, n]
        if cutlass.const_expr(self.shifted and self.epi == EPI_PLAIN):
            if bidy == tn - 1:
                m_own = bidx * bm
                for i in cutlass.range_constexpr(bm * 16 // self.num_threads):
                    e = i * self.num_threads + tidx
                    mr = bidx * bm + dm + e // 16
                    nc = N + e % 16
                    if mr >= m_own and nc < NY:
                        mC[mr, nc, bidz] = F32(0.0)
        if cutlass.const_expr(self.n_partition == 2 and self.bn == 8):
            for i in cutlass.range_constexpr(bm * 8 // self.num_threads):
                e = i * self.num_threads + tidx
                mr = bidx * bm + e // 8
                nc = N + e % 8
                if mr < M:
                    mC[mr, nc, bidz] = F32(0.0)
        return


class TinyStripe(X6Gemm):
    """BM16/BN32/BK128: two K-striped warps and a fixed CTA-local reduction."""

    def __init__(self, b_nmajor, full_tiles, static_n, static_k):
        super().__init__(
            16,
            32,
            1,
            1,
            2,
            False,
            b_nmajor,
            128,
            EPI_PLAIN,
            False,
            False,
            False,
            False,
            True,
            0,
            False,
            full_tiles,
            128,
            static_n=static_n,
            static_k=static_k,
        )
        self.atom_k = 2
        self.num_threads = 64
        self.b_copy_threads = 64
        self.output_threads = 32
        self.acc_per_thread = 16
        self.chunk64 = False

    @cute.jit
    def boundary(
        self,
        kt1,
        k_tile,
        rs,
        interior,
        tAgA: cute.Tensor,
        tAsA: cute.Tensor,
        tBgBh: cute.Tensor,
        tBgBm: cute.Tensor,
        tBgBl: cute.Tensor,
        tBsBh: cute.Tensor,
        tBsBm: cute.Tensor,
        tBsBl: cute.Tensor,
        tApA: cute.Tensor,
        tBpB: cute.Tensor,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tCsA: cute.Tensor,
        tXsBl: cute.Tensor,
        tXsBm: cute.Tensor,
        tXsBh: cute.Tensor,
        fA32,
        tXrBl: cute.Tensor,
        tXrBm: cute.Tensor,
        tXrBh: cute.Tensor,
        tiled_s2r_B: cute.TiledCopy,
    ):
        """k-tile boundary: every thread has its stage-rs fragments in registers, so after the barrier stage rs is free for tile k_tile + 2 and tile k_tile + 1 (stage 1 - rs) has landed; then block 0 of tile k_tile + 1."""
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if k_tile + 2 < kt1:
            if cutlass.const_expr(self.full_tiles) or (
                interior and cutlass.const_expr(not self.b_nmajor and self.bm == 128)
            ):
                cute.copy(
                    tiled_copy_A, tAgA[None, None, None, k_tile + 2], tAsA[None, None, None, rs]
                )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBh[None, None, None, k_tile + 2],
                        tBsBh[None, None, None, rs],
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBm[None, None, None, k_tile + 2],
                        tBsBm[None, None, None, rs],
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBl[None, None, None, k_tile + 2],
                        tBsBl[None, None, None, rs],
                    )
            else:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, k_tile + 2],
                    tAsA[None, None, None, rs],
                    pred=tApA,
                )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBh[None, None, None, k_tile + 2],
                        tBsBh[None, None, None, rs],
                        pred=tBpB,
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBm[None, None, None, k_tile + 2],
                        tBsBm[None, None, None, rs],
                        pred=tBpB,
                    )
                if (
                    cutlass.const_expr(self.b_copy_threads == self.num_threads)
                    or cute.arch.thread_idx()[0] < self.b_copy_threads
                ):
                    cute.copy(
                        tiled_copy_B,
                        tBgBl[None, None, None, k_tile + 2],
                        tBsBl[None, None, None, rs],
                        pred=tBpB,
                    )
        cute.arch.cp_async_commit_group()
        if k_tile + 1 < kt1:
            if cutlass.const_expr(self.pf_b):
                cute.autovec_copy(tCsA[None, None, 0, 1 - rs], fA32[0])
                cute.copy(tiled_s2r_B, tXsBl[None, None, 0, 1 - rs], tXrBl[None, None, 0])
            else:
                self.load_kblock(
                    tCsA, tXsBl, tXsBm, tXsBh, fA32[0], tXrBl, tXrBm, tXrBh, tiled_s2r_B, 0, 1 - rs
                )

    @cute.jit
    def __call__(
        self,
        pA: cute.Pointer,
        pBh: cute.Pointer,
        pBm: cute.Pointer,
        pBl: cute.Pointer,
        pC: cute.Pointer,
        pC2: cute.Pointer,
        pBias: cute.Pointer,
        pSid: cute.Pointer,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
        ldc: cutlass.Int32,
        S: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.b_nmajor):
            N, K = (self.static_n, self.static_k)
        mA = cute.make_tensor(pA, cute.make_layout((M, K), stride=(cute.assume(K, divby=4), 1)))
        if cutlass.const_expr(self.b_nmajor):
            lB = cute.make_layout((N, K), stride=(1, cute.assume(N, divby=8)))
        else:
            lB = cute.make_layout((N, K), stride=(cute.assume(K, divby=8), 1))
        mBh = cute.make_tensor(pBh, lB)
        mBm = cute.make_tensor(pBm, lB)
        mBl = cute.make_tensor(pBl, lB)
        ldc8 = cute.assume(ldc, divby=8)
        mC = cute.make_tensor(pC, cute.make_layout((M, ldc8, 1), stride=(ldc8, 1, 0)))
        mC2 = cute.make_tensor(
            pC2, cute.make_layout((M, ldc), stride=(cute.assume(ldc, divby=8), 1))
        )
        mBias = cute.make_tensor(pBias, cute.make_layout((N,)))
        mSid = cute.make_tensor(pSid, cute.make_layout((M,)))
        bm, bn, bk, st = (self.bm, self.bn, self.bk, self.stages)
        a_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 2), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
        sA_layout = cute.tile_to_shape(a_atom, (bm, bk, st), (0, 1, 2))
        if cutlass.const_expr(self.b_nmajor):
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(2, 3, 3), 0, cute.make_layout((32, 8), stride=(1, 32))
            )
        else:
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
        sB_layout = cute.tile_to_shape(b_atom, (bn, bk, st), (0, 1, 2))
        atom_cp_a = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            F32,
            num_bits_per_copy=128,
        )
        tl = cute.make_layout((self.num_threads // (bk // 4), bk // 4), stride=(bk // 4, 1))
        vl = cute.make_layout((1, 4))
        tiled_copy_A = cute.make_tiled_copy_tv(atom_cp_a, tl, vl)
        if cutlass.const_expr(self.b_nmajor):
            atom_cp_b = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                BF16,
                num_bits_per_copy=128,
            )
            tlb = cute.make_layout((bn // 8, self.num_threads // (bn // 8)), stride=(1, bn // 8))
            vlb = cute.make_layout((8, 1))
        else:
            ve = self.b_bits // 16
            atom_cp_b = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                BF16,
                num_bits_per_copy=self.b_bits,
            )
            tlb = cute.make_layout((self.num_threads // (bk // ve), bk // ve), stride=(bk // ve, 1))
            vlb = cute.make_layout((1, ve))
        tiled_copy_B = cute.make_tiled_copy_tv(atom_cp_b, tlb, vlb)
        op = cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.atom_m, self.atom_n, self.atom_k)),
            permutation_mnk=(self.atom_m * 16, self.atom_n * 16, self.atom_k * 16),
        )
        tn_all = cute.ceil_div(ldc, bn)
        _tn_full = N // bn
        tn_grid = tn_all
        grid = (cute.ceil_div(M, bm) * tn_grid, 1, S)
        self.kernel(
            mA,
            mBh,
            mBm,
            mBl,
            mC,
            mC2,
            mBias,
            mSid,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(
            grid=grid,
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mC: cute.Tensor,
        mC2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lin, _, bidz = cute.arch.block_idx()
        tm = (mA.shape[0] + self.bm - 1) // self.bm
        tn = (mC.shape[1] + self.bn - 1) // self.bn
        n_tile_offset = 0
        grp = lin // (self.raster_g * tn)
        first_m = grp * self.raster_g
        gsz = cutlass.min(tm - first_m, self.raster_g)
        rem = lin - grp * (self.raster_g * tn)
        bidx = first_m + rem % gsz
        bidy = n_tile_offset + rem // gsz
        nsplit = cute.arch.grid_dim()[2]
        bm, bn, bk = (self.bm, self.bn, self.bk)
        M = mA.shape[0]
        K = mA.shape[1]
        N = mBh.shape[0]
        NY = mC.shape[1]
        gA = cute.local_tile(mA, (bm, bk), (bidx, None))
        gBh = cute.local_tile(mBh, (bn, bk), (bidy, None))
        gBm = cute.local_tile(mBm, (bn, bk), (bidy, None))
        gBl = cute.local_tile(mBl, (bn, bk), (bidy, None))
        gC = cute.local_tile(mC[None, None, bidz], (bm, bn), (bidx, bidy))
        _gC2 = cute.local_tile(mC2, (bm, bn), (bidx, bidy))
        _dm = 0
        _dn = 0
        residual_k = K - cutlass.Int32(bk) * cute.size(gA, mode=[2])
        gA = cute.domain_offset((0, residual_k, 0), gA)
        gBh = cute.domain_offset((0, residual_k, 0), gBh)
        gBm = cute.domain_offset((0, residual_k, 0), gBm)
        gBl = cute.domain_offset((0, residual_k, 0), gBl)
        gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
        b_al = 16 if cutlass.const_expr(self.b_nmajor or self.b_bits == 128) else 8
        gBh = cute.make_tensor(gBh.iterator.align(b_al), gBh.layout)
        gBm = cute.make_tensor(gBm.iterator.align(b_al), gBm.layout)
        gBl = cute.make_tensor(gBl.iterator.align(b_al), gBl.layout)
        cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (bm, bk), (bidx, None))
        cB = cute.local_tile(cute.make_identity_tensor(mBh.shape), (bn, bk), (bidy, None))
        cA = cute.domain_offset((0, residual_k, 0), cA)
        cB = cute.domain_offset((0, residual_k, 0), cB)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(F32, sA_layout, 128)
        sBh = smem.allocate_tensor(BF16, sB_layout, 128)
        sBm = smem.allocate_tensor(BF16, sB_layout, 128)
        sBl = smem.allocate_tensor(BF16, sB_layout, 128)
        nv = self.acc_per_thread // 4
        _sAcc = None
        thr_cp_A = tiled_copy_A.get_slice(tidx)
        thr_cp_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_cp_A.partition_S(gA)
        tAsA = thr_cp_A.partition_D(sA)
        tAcA = thr_cp_A.partition_S(cA)
        tBgBh = thr_cp_B.partition_S(gBh)
        tBgBm = thr_cp_B.partition_S(gBm)
        tBgBl = thr_cp_B.partition_S(gBl)
        tBsBh = thr_cp_B.partition_D(sBh)
        tBsBm = thr_cp_B.partition_D(sBm)
        tBsBl = thr_cp_B.partition_D(sBl)
        tBcB = thr_cp_B.partition_S(cB)
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        tBpB = cute.make_rmem_tensor(
            cute.make_layout(
                (tBgBh.shape[0][1], cute.size(tBgBh, mode=[1]), cute.size(tBgBh, mode=[2])),
                stride=(cute.size(tBgBh, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        if cutlass.const_expr(not self.full_tiles):
            for rv in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rv, m, 0] = cute.elem_less(tAcA[(0, rv), m, 0, 0][0], M)
            for rv in range(tBpB.shape[0]):
                for n in range(tBpB.shape[1]):
                    tBpB[rv, n, 0] = cute.elem_less(tBcB[(0, rv), n, 0, 0][0], N)
        interior = (bidx + 1) * bm <= M and (bidy + 1) * bn <= N
        if cutlass.const_expr(not self.full_tiles) and (K % bk != 0 or not interior):
            tAsA.fill(0.0)
            tBsBh.fill(0.0)
            tBsBm.fill(0.0)
            tBsBl.fill(0.0)
        cute.arch.sync_threads()
        k_tile_total = cute.size(tAgA, mode=[3])
        kt0 = bidz * k_tile_total // nsplit
        kt1 = (bidz + 1) * k_tile_total // nsplit
        if cutlass.const_expr(self.full_tiles) or (
            interior and cutlass.const_expr(not self.b_nmajor) and (K % bk == 0)
        ):
            cute.copy(tiled_copy_A, tAgA[None, None, None, kt0], tAsA[None, None, None, 0])
            cute.copy(tiled_copy_B, tBgBh[None, None, None, kt0], tBsBh[None, None, None, 0])
            cute.copy(tiled_copy_B, tBgBm[None, None, None, kt0], tBsBm[None, None, None, 0])
            cute.copy(tiled_copy_B, tBgBl[None, None, None, kt0], tBsBl[None, None, None, 0])
        else:
            for k in range(tApA.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, kt0][1]):
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, k, kt0],
                        tAsA[None, None, k, 0],
                        pred=tApA[None, None, k],
                    )
            for k in range(tBpB.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tBcB[0, 0, k, kt0][1]):
                    cute.copy(
                        tiled_copy_B,
                        tBgBh[None, None, k, kt0],
                        tBsBh[None, None, k, 0],
                        pred=tBpB[None, None, k],
                    )
                    cute.copy(
                        tiled_copy_B,
                        tBgBm[None, None, k, kt0],
                        tBsBm[None, None, k, 0],
                        pred=tBpB[None, None, k],
                    )
                    cute.copy(
                        tiled_copy_B,
                        tBgBl[None, None, k, kt0],
                        tBsBl[None, None, k, 0],
                        pred=tBpB[None, None, k],
                    )
        cute.arch.cp_async_commit_group()
        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsBh = thr_mma.partition_B(sBh)
        tCgC = thr_mma.partition_C(gC)
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrP = tiled_mma.make_fragment_C(tCgC)
        tCrQ = tiled_mma.make_fragment_C(tCgC)
        atom_s2r_B = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_nmajor, 4), BF16)
        tiled_s2r_B = cute.make_tiled_copy_B(atom_s2r_B, tiled_mma)
        thr_s2r_B = tiled_s2r_B.get_slice(tidx)
        tXsBh = thr_s2r_B.partition_S(sBh)
        tXsBm = thr_s2r_B.partition_S(sBm)
        tXsBl = thr_s2r_B.partition_S(sBl)
        num_k_block = cute.size(tCsA, mode=[2])
        fA32 = [cute.make_fragment_like(tCsA[None, None, 0, 0]) for _ in range(num_k_block)]
        fAh = [cute.make_fragment_like(fA32[0], BF16) for _ in range(num_k_block)]
        fAm = [cute.make_fragment_like(fA32[0], BF16) for _ in range(num_k_block)]
        fAl = [cute.make_fragment_like(fA32[0], BF16) for _ in range(num_k_block)]
        fBh = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        fBm = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        fBl = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        tXrBh = thr_s2r_B.retile(fBh)
        tXrBm = thr_s2r_B.retile(fBm)
        tXrBl = thr_s2r_B.retile(fBl)
        _nacc = cute.size(tCrQ)
        t4 = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        t4.fill(0.0)
        tCrC.fill(0.0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if kt0 + 1 < kt1:
            if cutlass.const_expr(self.full_tiles) or (
                interior and cutlass.const_expr(not self.b_nmajor)
            ):
                cute.copy(tiled_copy_A, tAgA[None, None, None, kt0 + 1], tAsA[None, None, None, 1])
                cute.copy(
                    tiled_copy_B, tBgBh[None, None, None, kt0 + 1], tBsBh[None, None, None, 1]
                )
                cute.copy(
                    tiled_copy_B, tBgBm[None, None, None, kt0 + 1], tBsBm[None, None, None, 1]
                )
                cute.copy(
                    tiled_copy_B, tBgBl[None, None, None, kt0 + 1], tBsBl[None, None, None, 1]
                )
            else:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, kt0 + 1],
                    tAsA[None, None, None, 1],
                    pred=tApA,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBh[None, None, None, kt0 + 1],
                    tBsBh[None, None, None, 1],
                    pred=tBpB,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBm[None, None, None, kt0 + 1],
                    tBsBm[None, None, None, 1],
                    pred=tBpB,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBl[None, None, None, kt0 + 1],
                    tBsBl[None, None, None, 1],
                    pred=tBpB,
                )
        cute.arch.cp_async_commit_group()
        self.load_kblock(tCsA, tXsBl, tXsBm, tXsBh, fA32[0], tXrBl, tXrBm, tXrBh, tiled_s2r_B, 0, 0)
        self.prepare_a(fA32[0], fAh[0], fAm[0], fAl[0])
        for k_tile in range(kt0, kt1):
            rs = (k_tile - kt0) % 2
            for kb in cutlass.range_constexpr(num_k_block):
                ah, am, al = (fAh[kb], fAm[kb], fAl[kb])
                bh = fBh[None, None, kb]
                bmid = fBm[None, None, kb]
                blo = fBl[None, None, kb]
                part = tCrP
                part.fill(0.0)
                if cutlass.const_expr(kb + 1 < num_k_block):
                    cute.autovec_copy(tCsA[None, None, kb + 1, rs], fA32[kb + 1])
                cute.copy(tiled_s2r_B, tXsBm[None, None, kb, rs], tXrBm[None, None, kb])
                cute.gemm(tiled_mma, part, ah, blo, part)
                cute.copy(tiled_s2r_B, tXsBh[None, None, kb, rs], tXrBh[None, None, kb])
                cute.gemm(tiled_mma, part, ah, bmid, part)
                cute.gemm(tiled_mma, part, am, bmid, part)
                if cutlass.const_expr(kb + 1 < num_k_block):
                    cute.copy(tiled_s2r_B, tXsBl[None, None, kb + 1, rs], tXrBl[None, None, kb + 1])
                cute.gemm(tiled_mma, part, am, bh, part)
                cute.gemm(tiled_mma, part, al, bh, part)
                cute.gemm(tiled_mma, part, ah, bh, part)
                if cutlass.const_expr(
                    kb == num_k_block - 1 and (not (self.early_bar and self.pf_b))
                ):
                    self.boundary(
                        kt1,
                        k_tile,
                        rs,
                        interior,
                        tAgA,
                        tAsA,
                        tBgBh,
                        tBgBm,
                        tBgBl,
                        tBsBh,
                        tBsBm,
                        tBsBl,
                        tApA,
                        tBpB,
                        tiled_copy_A,
                        tiled_copy_B,
                        tCsA,
                        tXsBl,
                        tXsBm,
                        tXsBh,
                        fA32,
                        tXrBl,
                        tXrBm,
                        tXrBh,
                        tiled_s2r_B,
                    )
                if cutlass.const_expr(kb == 0):
                    tCrQ.store(tCrP.load())
                else:
                    tCrQ.store(tCrQ.load() + tCrP.load())
                if cutlass.const_expr(kb + 1 < num_k_block):
                    self.prepare_a(fA32[kb + 1], fAh[kb + 1], fAm[kb + 1], fAl[kb + 1])
                else:
                    self.prepare_a(fA32[0], fAh[0], fAm[0], fAl[0])
            tCrC.store(tCrC.load() + tCrQ.load())
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        kgroup = tidx // self.output_threads
        output_tid = tidx % self.output_threads
        sReduce = cute.make_tensor(
            sA.iterator,
            cute.make_layout(
                ((4, nv), self.output_threads, self.atom_k),
                stride=((1, 4 * self.output_threads), 4, bm * bn),
            ),
        )
        for v in cutlass.range_constexpr(nv):
            for j in cutlass.range_constexpr(4):
                t4[j] = tCrC[v * 4 + j]
            cute.autovec_copy(t4, sReduce[(None, v), output_tid, kgroup])
        cute.arch.sync_threads()
        if kgroup == 0:
            for v in cutlass.range_constexpr(nv):
                cute.autovec_copy(sReduce[(None, v), output_tid, 0], t4)
                for z in cutlass.range_constexpr(1, self.atom_k):
                    rz = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
                    cute.autovec_copy(sReduce[(None, v), output_tid, z], rz)
                    t4.store(t4.load() + rz.load())
                for j in cutlass.range_constexpr(4):
                    tCrC[v * 4 + j] = t4[j]
        if tidx < self.output_threads:
            cC = cute.local_tile(cute.make_identity_tensor((M, NY)), (bm, bn), (bidx, bidy))
            tCcC = thr_mma.partition_C(cC)
            v2 = cute.make_rmem_tensor(cute.make_layout((2,)), F32)
            for m in cutlass.range_constexpr(cute.size(tCrC, mode=[1])):
                for n in cutlass.range_constexpr(cute.size(tCrC, mode=[2])):
                    for j in cutlass.range_constexpr(2):
                        c0 = tCcC[(0, j), m, n]
                        c1 = tCcC[(1, j), m, n]
                        if cute.elem_less(c0, (M, NY)) and cute.elem_less(c1, (M, NY)):
                            if c0[1] < N:
                                v2[0] = tCrC[(0, j), m, n]
                                v2[1] = tCrC[(1, j), m, n]
                            else:
                                v2.fill(0.0)
                            cute.autovec_copy(v2, tCgC[(None, j), m, n])
                        else:
                            for i in cutlass.range_constexpr(2):
                                c = tCcC[(i, j), m, n]
                                if cute.elem_less(c, (M, NY)):
                                    if c[1] < N:
                                        tCgC[(i, j), m, n] = tCrC[(i, j), m, n]
                                    else:
                                        tCgC[(i, j), m, n] = F32(0.0)
        return


class X6Reduce:
    """Second launch of a split-K product: y = epilogue(sum_z ws[z]) with the S fp32 partials added in the fixed order z = 0, 1, ..., S - 1 (deterministic)."""

    def __init__(
        self,
        epi,
        has_bias,
        save,
        nsplit,
        static_m=None,
        static_n=None,
        static_ldc=None,
        static_wld=None,
    ):
        self.epi, self.has_bias, self.save, self.nsplit = epi, has_bias, save, int(nsplit)
        self.static_m, self.static_n, self.static_ldc = (
            int(static_m),
            int(static_n),
            int(static_ldc),
        )
        self.static_wld = int(static_wld) if static_wld is not None else self.static_n
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        pW: cute.Pointer,
        pC: cute.Pointer,
        pC2: cute.Pointer,
        pBias: cute.Pointer,
        pSid: cute.Pointer,
        M: cutlass.Int32,
        N: cutlass.Int32,
        ldc: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        M, N, ldc = self.static_m, self.static_n, self.static_ldc
        n4 = cute.assume(N, divby=4)
        l4 = cute.assume(ldc, divby=4)
        w4 = cute.assume(self.static_wld, divby=4)
        mW = cute.make_tensor(
            pW, cute.make_layout(((4, n4 // 4), M, self.nsplit), stride=((1, 4), w4, M * w4))
        )
        mC = cute.make_tensor(pC, cute.make_layout(((4, l4 // 4), M), stride=((1, 4), l4)))
        mC2 = cute.make_tensor(pC2, cute.make_layout(((4, l4 // 4), M), stride=((1, 4), l4)))
        mBias = cute.make_tensor(pBias, cute.make_layout((4, n4 // 4), stride=(1, 4)))
        mSid = cute.make_tensor(pSid, cute.make_layout((M,)))
        total = M * (l4 // 4)
        self.kernel(mW, mC, mC2, mBias, mSid, total).launch(
            grid=(cute.ceil_div(total, self.threads), 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mW: cute.Tensor,
        mC: cute.Tensor,
        mC2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        total: cutlass.Int32,
    ):
        total = self.static_m * (self.static_ldc // 4)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * self.threads + tidx
        nq = cute.size(mC, mode=[0, 1])
        nqw = cute.size(mW, mode=[0, 1])
        if idx < total:
            m = idx // nq
            q = idx - m * nq
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            if q < nqw:
                parts = [
                    cute.make_rmem_tensor(cute.make_layout((4,)), F32) for _ in range(self.nsplit)
                ]
                for z in cutlass.range_constexpr(self.nsplit):
                    cute.autovec_copy(mW[(None, q), m, z], parts[z])
                acc.store(parts[0].load())
                for z in cutlass.range_constexpr(1, self.nsplit):
                    acc.store(acc.load() + parts[z].load())
                if cutlass.const_expr(self.epi == EPI_ACT):
                    if cutlass.const_expr(self.has_bias):
                        bv = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
                        cute.autovec_copy(mBias[None, q], bv)
                        acc.store(acc.load() + bv.load())
                    yv = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
                    if mSid[m] >= 0:
                        for j in cutlass.range_constexpr(4):
                            v = acc[j]
                            yv[j] = v * cute.rcp(
                                F32(1.0) + cute.math.exp(-v, fastmath=True), approx=True
                            )
                    else:
                        acc.fill(0.0)
                        yv.fill(0.0)
                    cute.autovec_copy(yv, mC[(None, q), m])
                    if cutlass.const_expr(self.save):
                        cute.autovec_copy(acc, mC2[(None, q), m])
                else:
                    cute.autovec_copy(acc, mC[(None, q), m])
            else:
                acc.fill(0.0)
                cute.autovec_copy(acc, mC[(None, q), m])


_COMPILED = {}
_NUM_SMS = 108
_TILE = (64, 64, 4, 1, 2, False, True, 3, 32)
_TILE_K = (128, 64, 4, 1, 2, False, True, 2, 32)
_TILE_SPLIT = (64, 64, 4, 1, 2, False, True, 2, 64)
_TILE_ACT_N32 = (64, 32, 4, 1, 2, False, True, 2, 64)
_TILE_ACT_N48 = (64, 48, 4, 1, 2, False, True, 2, 64)
_TILE_N80 = (64, 80, 4, 1, 2, False, True, 2, 32)
_TILE_M32_N64 = (32, 64, 2, 2, 2, False, True, 2, 64)
_SHIFT = True
_TILE_TAIL = (128, 16, 2, 1, 2, False, True, 4, 32)
_TILE_TAIL8 = (64, 8, 1, 1, 2, False, True, 8, 32)
_EFF_64 = (1.0, 0.5, 0.92, 1.0)
_EFF_K = (0.96, 0.6, 1.0)
_EFF_K_PLAN = (0.96, 0.9, 1.0)
_TILE_AMN = (64, 64, 4, 1, 2, False, False, 0, 64)


def _raster_full(M, bm):
    return (-(-M // bm)) % (512 // bm) == 0


def _ptr(t, dtype, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _plan(M, N, K, ldc, tile):
    """Split-K factor S: minimise (rounds of 108 CTAs) x (k tiles per CTA + fixed cost) x (k-tile time; a CTA alone on its SM runs slower than a co-resident pair) + the reduce launch."""
    bmt, bnt = tile[0], tile[1]
    tiles = -(-M // bmt) * -(-ldc // bnt)
    kt = -(-K // 64)
    best_s, best_t = 1, None
    for s in range(1, min(kt, 16) + 1):
        n = tiles * s
        t = -(-n // _NUM_SMS) * (-(-kt // s) + 2.0) * (2.4 if n <= _NUM_SMS else 2.0)
        if tile is _TILE_ACT_N32:
            t *= 0.65
        if s > 1:
            t += 6.0
        if best_t is None or t < best_t - 1e-9:
            best_s, best_t = s, t
    return best_s


def _wave_cost(M, ldc, K, tile, cps, eff):
    """Relative time of an unsplit launch: the busiest SM runs ceil(tiles / SMs) CTAs of (k tiles + fixed cost) each, scaled by the tile area and by the SM efficiency at the residency that CTA count allows."""
    tiles = -(-M // tile[0]) * -(-ldc // tile[1])
    per_sm = -(-tiles // _NUM_SMS)
    area = tile[0] * tile[1] / 4096.0
    return per_sm * (-(-K // 32) + 1.5) * area * eff[0] / eff[min(per_sm, cps)]


def _split_n_tail(a_mn, b_nm, epi, tile, M, N, K, ldc):
    """Two-launch N split of a K-major LDC product on the 128x64 tile, when the tail launch adds no wave."""
    if a_mn or b_nm or epi != EPI_PLAIN or tile is not _TILE_K or ldc == N:
        return False
    if N % tile[1] > 16 or M % tile[0] != 0 or K % tile[8] != 0 or N < tile[1]:
        return False
    tm = M // tile[0]
    tn_all = -(-ldc // tile[1])
    tn_full = N // tile[1]
    slots = _NUM_SMS * tile[7]
    return -(-(tm * tn_full) // slots) + -(-(tm * (tn_all - tn_full)) // slots) == -(
        -(tm * tn_all) // slots
    )


def _unsplit(cfg, tile, direct12, full_tiles, args, M, N, K, ldc, stream):
    a_mn, b_nm, b_bits, epi, has_bias, save = cfg
    pf_b = tile[6]
    shifted = bool(
        _SHIFT
        and direct12
        and not full_tiles
        and K % tile[8] == 0
        and M >= tile[0]
        and N >= tile[1]
    )
    key = (
        "g",
        tile,
        cfg,
        pf_b,
        False,
        direct12,
        full_tiles,
        shifted,
        N,
        K,
        _raster_full(M, tile[0]),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        g = X6Gemm(
            tile[0],
            tile[1],
            tile[2],
            tile[3],
            tile[4],
            a_mn,
            b_nm,
            b_bits,
            epi,
            has_bias,
            save,
            False,
            tile[5],
            pf_b,
            tile[7],
            direct12,
            full_tiles or shifted,
            tile[8],
            static_n=N,
            static_k=K,
            raster_full=_raster_full(M, tile[0]),
        )
        g.shifted = shifted
        fn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(ldc), I32(1), stream)
        _COMPILED[key] = fn
    fn(*args, I32(M), I32(N), I32(K), I32(ldc), I32(1), stream)
    return


def _mtail_cut(tile, epi, full_tiles, M, N, K):
    if tile is not _TILE_K or epi != EPI_PLAIN or not full_tiles:
        return 0
    tn = N // 64
    tile_count = (M // 128) * tn
    full_rounds = tile_count // (_NUM_SMS * 2)
    cut = (full_rounds * _NUM_SMS * 2 // tn) * 128
    if cut <= 0 or cut >= M:
        return 0
    tail_tiles = ((M - cut) // 64) * tn
    if tail_tiles > _NUM_SMS:
        return 0

    def pair_cost(rows):
        q = -(-((rows // 128) * tn) // _NUM_SMS)
        return (q // 2 * 2 + (q % 2) / _EFF_K[1]) * 2 * _EFF_K[0] * (K / 32 + 1.5)

    before = pair_cost(M)
    after = pair_cost(cut) + _wave_cost(M - cut, N, K, _TILE, 3, _EFF_64) + 3.75
    return cut if after < 0.995 * before else 0


def _mtail_cut64(a_mn, tile, ldc, M, N, K):
    if a_mn or tile is not _TILE or ldc != N or M % 128 or N % 64 or K % 32:
        return 0
    tm, tn = M // 128, N // 64
    slots = _NUM_SMS * 2
    full = (tm * tn) // slots
    if full == 0 or (tm * tn) % slots == 0:
        return 0
    m1 = (full * slots) // tn
    if m1 <= 0 or m1 >= tm:
        return 0
    return m1 * 128 if -(-(2 * (tm - m1) * tn) // _NUM_SMS) == 3 else 0


def _offset_ptr(t, elements, dtype):
    return make_ptr(
        dtype, t.data_ptr() + elements * t.element_size(), cute.AddressSpace.gmem, assumed_align=16
    )


def _launch(cfg, a, bh, bm_, bl, y, y2, bias, sid, M, N, K, ldc):
    (a_mn, b_nm, b_bits, epi, has_bias, save) = cfg
    direct12 = bool(not a_mn)
    act_n32 = bool(
        (epi == EPI_ACT or (epi == EPI_PLAIN and M <= 64))
        and not a_mn
        and not b_nm
        and K >= 512
        and N >= 32
        and (-(-M // 64) * -(-ldc // 32)) <= _NUM_SMS
        and _plan(M, N, K, ldc, _TILE_ACT_N32) == 1
        and _plan(M, N, K, ldc, _TILE) > 1
    )
    if act_n32:
        tile = _TILE_ACT_N32
        S = _plan(M, N, K, ldc, tile)
    else:
        tile = _TILE_AMN if a_mn else _TILE
        S = _plan(M, N, K, ldc, tile)
        if (not a_mn) and S > 1 and (-(-M // 64) * -(-ldc // 64)) * S < 2 * _NUM_SMS:
            tile = _TILE_SPLIT
            S = _plan(M, N, K, ldc, tile)
        if (not a_mn) and S == 1:
            if _wave_cost(M, ldc, K, _TILE_K, 2, _EFF_K_PLAN) < _wave_cost(
                M, ldc, K, _TILE, 3, _EFF_64
            ):
                tile = _TILE_K
    if (
        epi == EPI_PLAIN
        and not a_mn
        and b_nm
        and M <= 64
        and K >= 512
        and M % 32 == 0
        and N % 64 == 0
        and K % 64 == 0
        and ldc == N
        and (-(-M // 32) * -(-N // 64)) <= _NUM_SMS
        and _plan(M, N, K, ldc, _TILE) > 1
    ):
        tile, S = _TILE_M32_N64, 1
    grid32 = (M // 64) * -(-N // 32)
    grid48 = (M // 64) * -(-N // 48)
    if (
        epi == EPI_ACT
        and not a_mn
        and not b_nm
        and M % 64 == 0
        and N % 16 == 0
        and K % 64 == 0
        and ldc == N
        and grid32 > _NUM_SMS
        and _NUM_SMS * 0.75 <= grid48 <= _NUM_SMS
    ):
        tile, S = _TILE_ACT_N48, 1
    t80 = (M // 64) * -(-N // 80)
    if (
        S > 1
        and not a_mn
        and not b_nm
        and ldc == N
        and M % 64 == 0
        and N >= 80
        and K % 32 == 0
        and K <= 2048
        and 0.9 * 2 * _NUM_SMS <= t80 <= 2 * _NUM_SMS
    ):
        tile, S = _TILE_N80, 1
        cfg = (a_mn, b_nm, 128, epi, has_bias, save)
        b_bits = 128
    full_tiles = bool(ldc == N and M % tile[0] == 0 and N % tile[1] == 0 and K % tile[8] == 0)
    pf_b = tile[6]
    stream = _stream()
    pA, pBh, pBm, pBl = _ptr(a, F32), _ptr(bh, BF16), _ptr(bm_, BF16), _ptr(bl, BF16)
    pBias, pSid = _ptr(bias, F32, 16), _ptr(sid, I32, 4)
    stream_tiles = (M // 128) * (N // 64)
    if (
        epi == EPI_PLAIN
        and not a_mn
        and ldc == N
        and M % 128 == 0
        and N % 64 == 0
        and K % 32 == 0
        and K >= 2048
        and 216 <= stream_tiles <= 648
    ):
        ws = torch.empty((1, M, N), dtype=torch.float32, device=a.device)
        args = (pA, pBh, pBm, pBl, _ptr(y, F32), _ptr(ws, F32), pBias, pSid)
        key = ("long_stream", cfg, M, N, K)
        fn = _COMPILED.get(key)
        if fn is None:
            st = _TILE_K
            g = long_stream.LongStreamX6Gemm(
                st[0],
                st[1],
                st[2],
                st[3],
                st[4],
                False,
                b_nm,
                b_bits,
                EPI_PLAIN,
                False,
                False,
                False,
                st[5],
                st[6],
                st[7],
                True,
                True,
                st[8],
                static_m=M,
                static_n=N,
                static_k=K,
                static_ldc=N,
                raster_full=_raster_full(M, st[0]),
                stream_k=True,
            )
            fn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(N), I32(1), stream)
            _COMPILED[key] = fn
        fn(*args, I32(M), I32(N), I32(K), I32(N), I32(1), stream)
        return
    if S == 1 and _split_n_tail(a_mn, b_nm, epi, tile, M, N, K, ldc):
        args = (pA, pBh, pBm, pBl, _ptr(y, F32), _ptr(y2, F32), pBias, pSid)
        tail_tile = _TILE_TAIL8 if N % 64 == 8 else _TILE_TAIL
        for part, ptile in ((1, _TILE_K), (2, tail_tile)):
            pkey = (
                "g",
                ptile,
                cfg,
                True,
                False,
                direct12,
                part == 1,
                False,
                part,
                N,
                K,
                _raster_full(M, ptile[0]),
            )
            pfn = _COMPILED.get(pkey)
            if pfn is None:
                g = X6Gemm(
                    ptile[0],
                    ptile[1],
                    ptile[2],
                    ptile[3],
                    ptile[4],
                    a_mn,
                    b_nm,
                    b_bits,
                    epi,
                    has_bias,
                    save,
                    False,
                    ptile[5],
                    ptile[6],
                    ptile[7],
                    direct12,
                    part == 1,
                    ptile[8],
                    part,
                    static_n=N,
                    static_k=K,
                    raster_full=_raster_full(M, ptile[0]),
                )
                pfn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(ldc), I32(1), stream)
                _COMPILED[pkey] = pfn
            pfn(*args, I32(M), I32(N), I32(K), I32(ldc), I32(1), stream)
        return
    if S == 1:
        args = (pA, pBh, pBm, pBl, _ptr(y, F32), _ptr(y2, F32), pBias, pSid)
        cut = _mtail_cut(tile, epi, full_tiles, M, N, K)
        bulk = tile
        if not cut:
            cut = _mtail_cut64(a_mn, tile, ldc, M, N, K)
            bulk = _TILE_K
        if cut:
            _unsplit(cfg, bulk, direct12, True, args, cut, N, K, ldc, stream)
            sid2 = _offset_ptr(sid, cut, I32) if epi == EPI_ACT else pSid
            tail_args = (
                _offset_ptr(a, cut * K, F32),
                pBh,
                pBm,
                pBl,
                _offset_ptr(y, cut * ldc, F32),
                _offset_ptr(y2, cut * ldc, F32),
                pBias,
                sid2,
            )
            _unsplit(cfg, _TILE, direct12, True, tail_args, M - cut, N, K, ldc, stream)
        else:
            _unsplit(cfg, tile, direct12, full_tiles, args, M, N, K, ldc, stream)
        return
    NW = -(-N // 8) * 8
    ws = torch.empty((S, M, NW), dtype=torch.float32, device=a.device)
    pW = _ptr(ws, F32)
    key = (
        "g",
        tile,
        (a_mn, b_nm, b_bits),
        pf_b,
        True,
        direct12,
        full_tiles,
        M,
        N,
        K,
        NW,
        S,
        _raster_full(M, tile[0]),
    )
    args = (pA, pBh, pBm, pBl, pW, pW, pBias, pSid)
    fn = _COMPILED.get(key)
    if fn is None:
        g = X6Gemm(
            tile[0],
            tile[1],
            tile[2],
            tile[3],
            tile[4],
            a_mn,
            b_nm,
            b_bits,
            EPI_PLAIN,
            False,
            False,
            True,
            tile[5],
            pf_b,
            tile[7],
            direct12,
            full_tiles,
            tile[8],
            static_n=N,
            static_k=K,
            static_m=M,
            static_ldc=NW,
            static_s=S,
            raster_full=_raster_full(M, tile[0]),
        )
        fn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(NW), I32(S), stream)
        _COMPILED[key] = fn
    fn(*args, I32(M), I32(N), I32(K), I32(NW), I32(S), stream)
    rkey = ("r", epi, has_bias, save, S, M, N, ldc, NW)
    rargs = (pW, _ptr(y, F32), _ptr(y2, F32), pBias, pSid)
    rfn = _COMPILED.get(rkey)
    if rfn is None:
        rfn = cute.compile(
            X6Reduce(epi, has_bias, save, S, static_m=M, static_n=N, static_ldc=ldc, static_wld=NW),
            *rargs,
            I32(M),
            I32(N),
            I32(ldc),
            stream,
        )
        _COMPILED[rkey] = rfn
    rfn(*rargs, I32(M), I32(N), I32(ldc), stream)


def _launch_tinystripe(a, bh, bm_, bl, y, b_nm, M, N, K):
    """Two K warps share one BM16/BN32/BK128 stage, then reduce in the CTA."""
    cfg = (False, bool(b_nm), 128, EPI_PLAIN, False, False)
    stream = _stream()
    args = (
        _ptr(a, F32),
        _ptr(bh, BF16),
        _ptr(bm_, BF16),
        _ptr(bl, BF16),
        _ptr(y, F32),
        _ptr(y, F32),
        _ptr(y, F32),
        _ptr(y, I32, 4),
    )
    full_tiles = M % 16 == 0
    key = ("tinystripe128_n80", cfg, full_tiles, N, K)
    fn = _COMPILED.get(key)
    if fn is None:
        g = TinyStripe(bool(b_nm), full_tiles, N, K)
        fn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(N), I32(1), stream)
        _COMPILED[key] = fn
    fn(*args, I32(M), I32(N), I32(K), I32(N), I32(1), stream)


def _dense_operands(a, ws, b_nm):
    """The engines' layouts are static (A: a dense ``(M, K)`` buffer, which for the A_MN convention is the ``(K, M)`` buffer reshaped; planes dense ``(N, K)``, or ``(K, N)`` when N-major): a view with a wider row stride (a column / row slice of a larger buffer) is copied dense first."""
    if a.shape[0] > 1 and a.stride() != (a.shape[1], 1):
        a = a.contiguous()
    out = []
    for w in ws:
        if w.shape[0] > 1 and w.shape[1] > 1 and w.stride() != (w.shape[1], 1):
            w = w.contiguous()
        out.append(w)
    return a, tuple(out)


def run_plain(a, w_hi, w_mid, w_lo, variant, y, pdl: bool = False):
    """Phase 6: y[:, :N] = A (w_hi + w_mid + w_lo)^T (layout bits 32 A_MN, 64 B_NMAJOR, 128 LDC)."""
    v = int(variant)
    a_mn, b_nm = (v >> 5) & 1, (v >> 6) & 1
    M, K = a.shape
    N = w_hi.shape[1] if b_nm else w_hi.shape[0]
    ldc = y.shape[1]
    if M == 0 or N == 0:
        return
    a, (w_hi, w_mid, w_lo) = _dense_operands(a, (w_hi, w_mid, w_lo), b_nm)
    if ldc % 8:
        yp = y.new_empty((M, -(-ldc // 8) * 8))
        run_plain(a, w_hi, w_mid, w_lo, variant, yp, pdl=pdl)
        y.copy_(yp[:, :ldc])
        return
    if M <= 16 and not a_mn and N % 32 == 0 and K % 128 == 0 and ldc == N:
        _launch_tinystripe(a, w_hi, w_mid, w_lo, y, b_nm, M, N, K)
        return
    if M <= 32:
        embedding_gemm_small_m.run_plain(a, w_hi, w_mid, w_lo, variant, y, pdl=pdl)
        return
    b_bits = 128 if (b_nm or K % 8 == 0) else 64
    cfg = (bool(a_mn), bool(b_nm), b_bits, EPI_PLAIN, False, False)
    _launch(cfg, a, w_hi, w_mid, w_lo, y, y, y, y, M, N, K, ldc)


def run_act(a, w_hi, w_mid, w_lo, bias, sid, variant, y, y2, pdl: bool = False):
    """Phases 0 / 1: y = silu(A W^T (+ bias)), save bit: y2 = A W^T (+ bias); rows with sid < 0 are 0."""
    v = int(variant)
    ph, save = v & 7, (v >> 3) & 1
    M, K = a.shape
    N = w_hi.shape[0]
    if M == 0 or N == 0:
        return
    has_bias = ph == 0
    save = bool(save) and y2.numel() > 0
    a, (w_hi, w_mid, w_lo) = _dense_operands(a, (w_hi, w_mid, w_lo), False)
    if y.shape[1] % 8:
        w = -(-y.shape[1] // 8) * 8
        yp = y.new_empty((M, w))
        y2p = y2.new_empty((M, w)) if save else y2
        run_act(a, w_hi, w_mid, w_lo, bias, sid, variant, yp, y2p, pdl=pdl)
        y.copy_(yp[:, : y.shape[1]])
        if save:
            y2.copy_(y2p[:, : y2.shape[1]])
        return
    b_bits = 128 if K % 8 == 0 else 64
    cfg = (False, False, b_bits, EPI_ACT, has_bias, save)
    _launch(
        cfg,
        a,
        w_hi,
        w_mid,
        w_lo,
        y,
        y2 if save else y,
        bias if has_bias else y,
        sid,
        M,
        N,
        K,
        y.shape[1],
    )
