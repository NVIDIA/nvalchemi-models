# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi x6 (six_term) GEMM family for sm_80 (A100) in CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import embedding_gemm_small_m  # noqa: F401

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32

RASTER_G = 8
EPI_PLAIN = 0
EPI_ACT = 1


def _minimum_segment_stages(tile_count, k_stages):
    """Smallest intersection of a tile with the fixed216-worker partition."""
    total = tile_count * k_stages
    result = k_stages
    for worker in range(216):
        start = worker * total // 216
        end = (worker + 1) * total // 216
        while start < end:
            length = min(k_stages - start % k_stages, end - start)
            result = min(result, length)
            start += length
    return result


class LongStreamX6Gemm:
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
        stream_k=False,
    ):
        self.stream_k = bool(stream_k)
        self.stream_workers = 216
        self.static_n, self.static_k = int(static_n), int(static_k)
        self.static_m = int(static_m) if splitk or stream_k else None
        self.static_ldc = int(static_ldc) if splitk or stream_k else None
        self.static_s = int(static_s) if splitk else None
        self.bm, self.bn, self.bk = bm, bn, bk
        self.atom_m, self.atom_n = atom_m, atom_n
        self.stages = stages
        self.a_mmajor = a_mmajor
        self.b_nmajor = b_nmajor
        self.b_bits = b_bits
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
        self.defer_residual = bool(self.two_split and bm == 128)
        self.b_copy_threads = atom_m * atom_n * 32
        self.full_tiles = full_tiles
        tiles = (self.static_m // bm) * (self.static_n // bn)
        min_segment = _minimum_segment_stages(tiles, self.static_k // bk)
        self.branchless_boundary = bool(
            full_tiles
            and direct12
            and pf_b
            and stages == 2
            and self.static_k % bk == 0
            and min_segment >= 2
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
        elif cutlass.const_expr(self.stream_k):
            M, N, K = self.static_m, self.static_n, self.static_k
            ldc = self.static_ldc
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
        if cutlass.const_expr(self.stream_k):
            mC2 = cute.make_tensor(pC2, cute.make_layout((M, ldc, 1), stride=(ldc, 1, 0)))
        else:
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
            tlb = cute.make_layout((self.num_threads // (bk // ve), bk // ve), stride=(bk // ve, 1))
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
        if cutlass.const_expr(self.stream_k):
            self.stream_kernel(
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
                grid=(self.stream_workers, 1, 1),
                block=[self.num_threads, 1, 1],
                stream=stream,
                min_blocks_per_mp=self.min_blocks,
            )
            self.stream_reduce(mC, mC2).launch(
                grid=(self.stream_workers - 1, 1, 1), block=[256, 1, 1], stream=stream
            )
        else:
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
        fast_segment,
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

    @cute.jit
    def allocate_shared(self, sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout):
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(F32, sA_layout, 128)
        sBh = smem.allocate_tensor(BF16, sB_layout, 128)
        sBm = smem.allocate_tensor(BF16, sB_layout, 128)
        sBl = smem.allocate_tensor(BF16, sB_layout, 128)
        sAcc = None
        if cutlass.const_expr(self.acc_smem):
            nv = self.acc_per_thread // 4
            sAcc = smem.allocate_tensor(
                F32,
                cute.make_layout(
                    ((4, nv), self.num_threads), stride=((1, 4 * self.num_threads), 4)
                ),
                128,
            )
        return sA, sBh, sBm, sBl, sAcc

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
        lin, _, bidz = cute.arch.block_idx()
        sA, sBh, sBm, sBl, sAcc = self.allocate_shared(sA_layout, sB_layout)
        self.compute_segment(
            mA,
            mBh,
            mBm,
            mBl,
            mC,
            mC2,
            mBias,
            mSid,
            sA,
            sBh,
            sBm,
            sBl,
            sAcc,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
            lin,
            bidz,
            I32(0),
            I32(0),
        )

    @cute.kernel
    def stream_kernel(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mC: cute.Tensor,
        mW: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        worker, _, _ = cute.arch.block_idx()
        sA, sBh, sBm, sBl, sAcc = self.allocate_shared(sA_layout, sB_layout)
        ktiles = self.static_k // self.bk
        tiles = (self.static_m // self.bm) * (self.static_n // self.bn)
        total = tiles * ktiles
        flat0 = worker * total // self.stream_workers
        flat1 = (worker + 1) * total // self.stream_workers
        for segment in cutlass.range(4, unroll=1):
            if flat0 < flat1:
                tile = flat0 // ktiles
                kt0 = flat0 - tile * ktiles
                segment_end = cutlass.min(flat1, (tile + 1) * ktiles)
                kt1 = segment_end - tile * ktiles
                out_ptr = mC.iterator.align(16)
                if kt0 != 0:
                    out_ptr = mW.iterator.align(16)
                mOut = cute.make_tensor(out_ptr, mC.layout)
                self.compute_segment(
                    mA,
                    mBh,
                    mBm,
                    mBl,
                    mOut,
                    mC[None, None, 0],
                    mBias,
                    mSid,
                    sA,
                    sBh,
                    sBm,
                    sBl,
                    sAcc,
                    tiled_copy_A,
                    tiled_copy_B,
                    tiled_mma,
                    tile,
                    I32(0),
                    kt0,
                    kt1,
                )
                cute.arch.sync_threads()
                flat0 = segment_end

    @cute.kernel
    def stream_reduce(self, mC: cute.Tensor, mW: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        boundary, _, _ = cute.arch.block_idx()
        ktiles = self.static_k // self.bk
        tm, tn = self.static_m // self.bm, self.static_n // self.bn
        split_at = (boundary + 1) * (tm * tn * ktiles) // self.stream_workers
        if split_at % ktiles != 0:
            tile = split_at // ktiles
            grp = tile // (self.raster_g * tn)
            first_m = grp * self.raster_g
            gsz = cutlass.min(tm - first_m, self.raster_g)
            rem = tile - grp * (self.raster_g * tn)
            bidx, bidy = first_m + rem % gsz, rem // gsz
            n4 = self.static_n // 4
            mW4 = cute.make_tensor(
                mW.iterator,
                cute.make_layout(((4, n4), self.static_m, 1), stride=((1, 4), self.static_n, 0)),
            )
            mC4 = cute.make_tensor(
                mC.iterator,
                cute.make_layout(((4, n4), self.static_m), stride=((1, 4), self.static_n)),
            )
            prefix = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            suffix = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            for i in cutlass.range_constexpr(self.bm * self.bn // (256 * 4)):
                quad = i * 256 + tidx
                m = bidx * self.bm + quad // (self.bn // 4)
                q = bidy * (self.bn // 4) + quad % (self.bn // 4)
                cute.autovec_copy(mC4[(None, q), m], prefix)
                cute.autovec_copy(mW4[(None, q), m, 0], suffix)
                prefix.store(prefix.load() + suffix.load())
                cute.autovec_copy(prefix, mC4[(None, q), m])

    @cute.jit
    def compute_segment(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mC: cute.Tensor,
        mC2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        sA: cute.Tensor,
        sBh: cute.Tensor,
        sBm: cute.Tensor,
        sBl: cute.Tensor,
        sAcc,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        lin: cutlass.Int32,
        bidz: cutlass.Int32,
        segment_kt0: cutlass.Int32,
        segment_kt1: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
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

        nv = self.acc_per_thread // 4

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
            tBsBh.fill(0.0)
            tBsBm.fill(0.0)
            tBsBl.fill(0.0)
            cute.arch.sync_threads()

        k_tile_total = cute.size(tAgA, mode=[3])
        if cutlass.const_expr(self.stream_k):
            kt0, kt1 = segment_kt0, segment_kt1
        else:
            kt0 = (bidz * k_tile_total) // nsplit
            kt1 = ((bidz + 1) * k_tile_total) // nsplit
        fast_segment = kt1 - kt0 >= 2

        if cutlass.const_expr(self.full_tiles) or (
            interior and cutlass.const_expr(not self.b_nmajor) and K % bk == 0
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
        if cutlass.const_expr(self.pf_b):
            cute.autovec_copy(tCsA[None, None, 0, 0], fA32[0])
            cute.copy(tiled_s2r_B, tXsBl[None, None, 0, 0], tXrBl[None, None, 0])
        else:
            self.load_kblock(
                tCsA, tXsBl, tXsBm, tXsBh, fA32[0], tXrBl, tXrBm, tXrBh, tiled_s2r_B, 0, 0
            )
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
                            fast_segment,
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
                        fast_segment,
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
                        if cutlass.const_expr(self.full_tiles and not self.shifted):
                            v2[0] = tCrC[(0, j), m, n]
                            v2[1] = tCrC[(1, j), m, n]
                            cute.autovec_copy(v2, tCgC[(None, j), m, n])
                        elif cutlass.const_expr(self.shifted):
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
