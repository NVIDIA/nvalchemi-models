# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi x6 (six_term) GEMM family for sm_80 (A100) in CuTe DSL."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32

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
    ):
        self.bm, self.bn, self.bk = bm, bn, 64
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
        if not (bm % (atom_m * 16) == 0 and bn % (atom_n * 16) == 0):
            raise AssertionError(
                "assertion failed: bm % (atom_m * 16) == 0 and bn % (atom_n * 16) == 0"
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
        if cutlass.const_expr(self.a_mmajor):
            mA = cute.make_tensor(pA, cute.make_layout((M, K), stride=(1, cute.assume(M, divby=4))))
        else:
            mA = cute.make_tensor(pA, cute.make_layout((M, K), stride=(cute.assume(K, divby=4), 1)))
        if cutlass.const_expr(self.b_nmajor):
            lB = cute.make_layout((N, K), stride=(1, cute.assume(N, divby=8)))
        else:
            if cutlass.const_expr(self.b_bits == 128):
                lB = cute.make_layout((N, K), stride=(cute.assume(K, divby=8), 1))
            else:
                lB = cute.make_layout((N, K), stride=(cute.assume(K, divby=4), 1))
        mBh = cute.make_tensor(pBh, lB)
        mBm = cute.make_tensor(pBm, lB)
        mBl = cute.make_tensor(pBl, lB)
        if cutlass.const_expr(self.splitk):
            mC = cute.make_tensor(pC, cute.make_layout((M, ldc, S), stride=(ldc, 1, M * ldc)))
        else:
            mC = cute.make_tensor(pC, cute.make_layout((M, ldc, 1), stride=(ldc, 1, 0)))
        mC2 = cute.make_tensor(pC2, cute.make_layout((M, ldc), stride=(ldc, 1)))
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
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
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
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.atom_m, self.atom_n, 1)),
            permutation_mnk=(self.atom_m * 16, self.atom_n * 16, 16),
        )

        grid = (cute.ceil_div(M, bm), cute.ceil_div(ldc, bn), S)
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
        ).launch(grid=grid, block=[self.num_threads, 1, 1], stream=stream)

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
    def widen_bf16(self, b: cute.Tensor, f: cute.Tensor):
        """Exact bf16 -> fp32 of a register fragment (bf16 bits into the upper half of the fp32 word)."""
        bu = cute.recast_tensor(b, cutlass.Uint32)
        fu = cute.recast_tensor(f, cutlass.Uint32)
        for j in cutlass.range_constexpr(cute.size(bu)):
            u = bu[j]
            fu[2 * j] = u << cutlass.Uint32(16)
            fu[2 * j + 1] = u & cutlass.Uint32(0xFFFF0000)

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
        bidx, bidy, bidz = cute.arch.block_idx()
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
        sAcc = smem.allocate_tensor(
            F32,
            cute.make_layout((self.acc_per_thread, self.num_threads), stride=(self.num_threads, 1)),
            128,
        )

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
        for rv in range(tApA.shape[0]):
            for m in range(tApA.shape[1]):
                tApA[rv, m, 0] = cute.elem_less(tAcA[(0, rv), m, 0, 0][0], M)
        for rv in range(tBpB.shape[0]):
            for n in range(tBpB.shape[1]):
                tBpB[rv, n, 0] = cute.elem_less(tBcB[(0, rv), n, 0, 0][0], N)

        tAsA.fill(0.0)
        tBsBh.fill(0.0)
        tBsBm.fill(0.0)
        tBsBl.fill(0.0)
        cute.arch.sync_threads()

        k_tile_total = cute.size(tAgA, mode=[3])
        kt0 = (bidz * k_tile_total) // nsplit
        kt1 = ((bidz + 1) * k_tile_total) // nsplit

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

        nacc = cute.size(tCrQ)
        for i in cutlass.range_constexpr(nacc):
            sAcc[i, tidx] = F32(0.0)

        for k_tile in range(kt0, kt1):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            nxt = k_tile + 1
            if nxt < kt1:
                ws = (nxt - kt0) % 2
                cute.copy(
                    tiled_copy_A, tAgA[None, None, None, nxt], tAsA[None, None, None, ws], pred=tApA
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBh[None, None, None, nxt],
                    tBsBh[None, None, None, ws],
                    pred=tBpB,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBm[None, None, None, nxt],
                    tBsBm[None, None, None, ws],
                    pred=tBpB,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgBl[None, None, None, nxt],
                    tBsBl[None, None, None, ws],
                    pred=tBpB,
                )
            cute.arch.cp_async_commit_group()
            rs = (k_tile - kt0) % 2

            cute.autovec_copy(tCsA[None, None, 0, rs], fA32[0])
            cute.copy(tiled_s2r_B, tXsBl[None, None, 0, rs], tXrBl[None, None, 0])
            cute.copy(tiled_s2r_B, tXsBm[None, None, 0, rs], tXrBm[None, None, 0])
            cute.copy(tiled_s2r_B, tXsBh[None, None, 0, rs], tXrBh[None, None, 0])
            self.split3(fA32[0], fAh[0], fAm[0], fAl[0])
            for kb in cutlass.range_constexpr(num_k_block):
                if cutlass.const_expr(kb + 1 < num_k_block):
                    cute.autovec_copy(tCsA[None, None, kb + 1, rs], fA32[kb + 1])
                    cute.copy(tiled_s2r_B, tXsBl[None, None, kb + 1, rs], tXrBl[None, None, kb + 1])
                    cute.copy(tiled_s2r_B, tXsBm[None, None, kb + 1, rs], tXrBm[None, None, kb + 1])
                    cute.copy(tiled_s2r_B, tXsBh[None, None, kb + 1, rs], tXrBh[None, None, kb + 1])
                ah, am, al = fAh[kb], fAm[kb], fAl[kb]
                bh = fBh[None, None, kb]
                bmid = fBm[None, None, kb]
                blo = fBl[None, None, kb]
                tCrP.fill(0.0)
                cute.gemm(tiled_mma, tCrP, ah, blo, tCrP)
                cute.gemm(tiled_mma, tCrP, am, bmid, tCrP)
                cute.gemm(tiled_mma, tCrP, al, bh, tCrP)
                cute.gemm(tiled_mma, tCrP, ah, bmid, tCrP)
                cute.gemm(tiled_mma, tCrP, am, bh, tCrP)
                cute.gemm(tiled_mma, tCrP, ah, bh, tCrP)
                if cutlass.const_expr(kb == 0):
                    tCrQ.store(tCrP.load())
                else:
                    tCrQ.store(tCrQ.load() + tCrP.load())
                if cutlass.const_expr(kb + 1 < num_k_block):
                    self.split3(fA32[kb + 1], fAh[kb + 1], fAm[kb + 1], fAl[kb + 1])
            for i in cutlass.range_constexpr(nacc):
                sAcc[i, tidx] = sAcc[i, tidx] + tCrQ[i]

        for i in cutlass.range_constexpr(nacc):
            tCrC[i] = sAcc[i, tidx]
        cute.arch.cp_async_wait_group(0)

        cC = cute.local_tile(cute.make_identity_tensor((M, NY)), (bm, bn), (bidx, bidy))
        tCcC = thr_mma.partition_C(cC)
        if cutlass.const_expr(self.epi == EPI_PLAIN or self.splitk):
            for i in range(cute.size(tCrC)):
                c = tCcC[i]
                if cute.elem_less(c, (M, NY)):
                    if c[1] < N:
                        tCgC[i] = tCrC[i]
                    else:
                        tCgC[i] = F32(0.0)
        else:
            tCgC2 = thr_mma.partition_C(gC2)
            nC = cute.size(tCrC)
            tBias = cute.make_rmem_tensor(cute.make_layout((nC,)), F32)
            tLive = cute.make_rmem_tensor(cute.make_layout((nC,)), cutlass.Int32)
            for i in cutlass.range_constexpr(nC):
                c = tCcC[i]
                if cutlass.const_expr(self.has_bias):
                    tBias[i] = mBias[cutlass.min(c[1], N - 1)]
                tLive[i] = mSid[cutlass.min(c[0], M - 1)]
            for i in cutlass.range_constexpr(nC):
                c = tCcC[i]
                if cute.elem_less(c, (M, N)):
                    v = tCrC[i]
                    if cutlass.const_expr(self.has_bias):
                        v = v + tBias[i]
                    yv = v * cute.rcp(F32(1.0) + cute.math.exp(-v, fastmath=True), approx=True)
                    if tLive[i] >= 0:
                        tCgC[i] = yv
                        if cutlass.const_expr(self.save):
                            tCgC2[i] = v
                    else:
                        tCgC[i] = F32(0.0)
                        if cutlass.const_expr(self.save):
                            tCgC2[i] = F32(0.0)
        return


class X6Reduce:
    """Second launch of a split-K product: y = epilogue(sum_z ws[z]) with the S fp32 partials added in the fixed order z = 0, 1, ..., S - 1 (deterministic)."""

    def __init__(self, epi, has_bias, save):
        self.epi, self.has_bias, self.save = epi, has_bias, save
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
        S: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        n4 = cute.assume(N, divby=4)
        l4 = cute.assume(ldc, divby=4)
        mW = cute.make_tensor(
            pW, cute.make_layout(((4, n4 // 4), M, S), stride=((1, 4), n4, M * n4))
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
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * self.threads + tidx
        nq = cute.size(mC, mode=[0, 1])
        nqw = cute.size(mW, mode=[0, 1])
        S = cute.size(mW, mode=[2])
        if idx < total:
            m = idx // nq
            q = idx - m * nq
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            if q < nqw:
                cute.autovec_copy(mW[(None, q), m, 0], acc)
                tmp = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
                for z in range(1, S):
                    cute.autovec_copy(mW[(None, q), m, z], tmp)
                    acc.store(acc.load() + tmp.load())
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


def _ptr(t, dtype, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _tile(M, N):
    """Use narrower M tiles for the two heavily underfilled small-M caller classes."""
    if M <= 16:
        return (16, 64, 1, 2)
    if M <= 32:
        if N >= 128:
            return (32, 128, 1, 4)
        return (32, 64, 1, 2)
    if M <= 64:
        return (64, 64, 2, 2)
    return (128, 64, 4, 2)


def _plan(M, N, K, ldc, bm, bn):
    """Split-K factor S: minimise (waves x k tiles per CTA) plus the fixed-order reduce launch."""
    global _NUM_SMS
    tiles = -(-M // bm) * -(-ldc // bn)
    kt = -(-K // 64)
    best_s, best_t = 1, None
    for s in range(1, min(kt, 16) + 1):
        waves = -(-tiles * s // _NUM_SMS)
        t = waves * (-(-kt // s) + 0.7)
        if s > 1:
            t += (3.0 + (s + 1) * M * ldc * 4 / 1.5e6) / 4.4
        if best_t is None or t < best_t - 1e-9:
            best_s, best_t = s, t
    return best_s


def _launch(cfg, a, bh, bm_, bl, y, y2, bias, sid, M, N, K, ldc):
    (a_mn, b_nm, b_bits, epi, has_bias, save) = cfg
    bmt, bnt, atom_m, atom_n = _tile(M, N)
    S = _plan(M, N, K, ldc, bmt, bnt)
    stream = _stream()
    pA, pBh, pBm, pBl = _ptr(a, F32), _ptr(bh, BF16), _ptr(bm_, BF16), _ptr(bl, BF16)
    pBias, pSid = _ptr(bias, F32, 16), _ptr(sid, I32, 4)
    if S == 1:
        key = ("g", bmt, bnt, cfg, False)
        args = (pA, pBh, pBm, pBl, _ptr(y, F32), _ptr(y2, F32), pBias, pSid)
        fn = _COMPILED.get(key)
        if fn is None:
            g = X6Gemm(bmt, bnt, atom_m, atom_n, 2, a_mn, b_nm, b_bits, epi, has_bias, save, False)
            fn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(ldc), I32(1), stream)
            _COMPILED[key] = fn
        fn(*args, I32(M), I32(N), I32(K), I32(ldc), I32(1), stream)
        return
    ws = torch.empty((S, M, N), dtype=torch.float32, device=a.device)
    pW = _ptr(ws, F32)
    key = ("g", bmt, bnt, (a_mn, b_nm, b_bits), True)
    args = (pA, pBh, pBm, pBl, pW, pW, pBias, pSid)
    fn = _COMPILED.get(key)
    if fn is None:
        g = X6Gemm(bmt, bnt, atom_m, atom_n, 2, a_mn, b_nm, b_bits, EPI_PLAIN, False, False, True)
        fn = cute.compile(g, *args, I32(M), I32(N), I32(K), I32(N), I32(S), stream)
        _COMPILED[key] = fn
    fn(*args, I32(M), I32(N), I32(K), I32(N), I32(S), stream)
    rkey = ("r", epi, has_bias, save)
    rargs = (pW, _ptr(y, F32), _ptr(y2, F32), pBias, pSid)
    rfn = _COMPILED.get(rkey)
    if rfn is None:
        rfn = cute.compile(
            X6Reduce(epi, has_bias, save), *rargs, I32(M), I32(N), I32(ldc), I32(S), stream
        )
        _COMPILED[rkey] = rfn
    rfn(*rargs, I32(M), I32(N), I32(ldc), I32(S), stream)


def run_plain(a, w_hi, w_mid, w_lo, variant, y, pdl: bool = False):
    """Phase 6: y[:, :N] = A (w_hi + w_mid + w_lo)^T (layout bits 32 A_MN, 64 B_NMAJOR, 128 LDC)."""
    v = int(variant)
    a_mn, b_nm = (v >> 5) & 1, (v >> 6) & 1
    M, K = a.shape
    N = w_hi.shape[1] if b_nm else w_hi.shape[0]
    ldc = y.shape[1]
    if M == 0 or N == 0:
        return
    b_bits = 128 if (b_nm or K % 8 == 0) else 64
    cfg = (bool(a_mn), bool(b_nm), b_bits, EPI_PLAIN, False, False)
    _launch(cfg, a, w_hi, w_mid, w_lo, y, y, y, y, M, N, K, ldc)
