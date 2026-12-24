# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-K TMA/shared-memory variant of the tiny native-warp kernel."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync
from entry import X6Gemm, _x6_split


class X6TinyTma(X6Gemm):
    def __init__(
        self, epi: int, save: bool, pdl: bool, full_k: int, bn: int = 32, k_warps: int = 4
    ):
        if bn not in (16, 32, 64):
            raise AssertionError()
        if k_warps not in (2, 4):
            raise AssertionError()
        if not (full_k % 64 == 0):
            raise AssertionError()
        if not ((16 * 4 + bn * 6) * full_k + (k_warps - 1) * 16 * bn * 4 < 225 * 1024):
            raise AssertionError()
        super().__init__(True, epi, save, pdl, bn, bm=16)
        self.k_blocks = full_k // 64
        self.k_warps = k_warps

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mBh: cute.Tensor,
        mBm: cute.Tensor,
        mBl: cute.Tensor,
        mY: cute.Tensor,
        mW: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        n_full: cutlass.Int32,
        kb_per: cutlass.Int32,
        max_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        b_layout = utils.LayoutEnum.from_tensor(mBh)
        self.b_trans = b_layout != utils.LayoutEnum.ROW_MAJOR
        sA_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, (16, self.bn, 64), cutlass.Float32, self.k_blocks
        )
        sB_layout = sm90_utils.make_smem_layout_b(
            b_layout, (16, self.bn, 64), cutlass.BFloat16, self.k_blocks
        )

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 1]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(sA_layout)], 1024
            ]
            sBh: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024
            ]
            sBm: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024
            ]
            sBl: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 1024
            ]
            sRed: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, (self.k_warps - 1) * 16 * self.bn], 1024
            ]

        self.shared_storage = SharedStorage
        sA1 = cute.slice_(sA_layout, (None, None, 0))
        sB1 = cute.slice_(sB_layout, (None, None, 0))
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        tma_a, tA = cpasync.make_tiled_tma_atom(g2s, mA, sA1, (16, 64))
        tma_h, tH = cpasync.make_tiled_tma_atom(g2s, mBh, sB1, (self.bn, 64))
        tma_m, tM = cpasync.make_tiled_tma_atom(g2s, mBm, sB1, (self.bn, 64))
        tma_l, tL = cpasync.make_tiled_tma_atom(g2s, mBl, sB1, (self.bn, 64))
        tx = self.k_blocks * (
            cute.size_in_bytes(cutlass.Float32, sA1) + 3 * cute.size_in_bytes(cutlass.BFloat16, sB1)
        )
        tiled_mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((1, 1, 1)),
            permutation_mnk=(16, 16, 16),
        )
        self.kernel_full(
            tma_a,
            tA,
            tma_h,
            tH,
            tma_m,
            tM,
            tma_l,
            tL,
            mY[0, None, None],
            mY2,
            mBias,
            mSid,
            sA_layout,
            sB_layout,
            tiled_mma,
            tx,
        ).launch(
            grid=(mY.shape[1] // 16, mY.shape[2] // self.bn, 1),
            block=(32 * self.k_warps, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel_full(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_h: cute.CopyAtom,
        mBh: cute.Tensor,
        tma_m: cute.CopyAtom,
        mBm: cute.Tensor,
        tma_l: cute.CopyAtom,
        mBl: cute.Tensor,
        mY: cute.Tensor,
        mY2: cute.Tensor,
        mBias: cute.Tensor,
        mSid: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        tx: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        mt, nt, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        bar = storage.mbar.data_ptr()
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sBh = storage.sBh.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sBm = storage.sBm.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        sBl = storage.sBl.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        red_layout = cute.make_layout(
            (16, self.bn, self.k_warps - 1), stride=(self.bn, 1, 16 * self.bn)
        )
        sRed = storage.sRed.get_tensor(red_layout)

        if warp == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_h)
            cpasync.prefetch_descriptor(tma_m)
            cpasync.prefetch_descriptor(tma_l)
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        if warp == 0:
            gA = cute.local_tile(mA, (16, 64), (mt, None))
            gH = cute.local_tile(mBh, (self.bn, 64), (nt, None))
            gM = cute.local_tile(mBm, (self.bn, 64), (nt, None))
            gL = cute.local_tile(mBl, (self.bn, 64), (nt, None))
            one = cute.make_layout(1)
            tAs, tAg = cpasync.tma_partition(
                tma_a, 0, one, cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2)
            )
            tHs, tHg = cpasync.tma_partition(
                tma_h, 0, one, cute.group_modes(sBh, 0, 2), cute.group_modes(gH, 0, 2)
            )
            tMs, tMg = cpasync.tma_partition(
                tma_m, 0, one, cute.group_modes(sBm, 0, 2), cute.group_modes(gM, 0, 2)
            )
            tLs, tLg = cpasync.tma_partition(
                tma_l, 0, one, cute.group_modes(sBl, 0, 2), cute.group_modes(gL, 0, 2)
            )
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tx)
            for kb in cutlass.range(0, self.k_blocks, unroll=1):
                cute.copy(tma_a, tAg[(None, kb)], tAs[(None, kb)], tma_bar_ptr=bar)
                cute.copy(tma_h, tHg[(None, kb)], tHs[(None, kb)], tma_bar_ptr=bar)
                cute.copy(tma_m, tMg[(None, kb)], tMs[(None, kb)], tma_bar_ptr=bar)
                cute.copy(tma_l, tLg[(None, kb)], tLs[(None, kb)], tma_bar_ptr=bar)
        cute.arch.mbarrier_wait(bar, phase=0)

        thr_mma = tiled_mma.get_slice(lane)
        tCsA = thr_mma.partition_A(sA)
        tCsBh = thr_mma.partition_B(sBh)
        tCsBm = thr_mma.partition_B(sBm)
        tCsBl = thr_mma.partition_B(sBl)
        bh = tiled_mma.make_fragment_B(tCsBh[None, None, None, 0])
        bm = tiled_mma.make_fragment_B(tCsBm[None, None, None, 0])
        bl = tiled_mma.make_fragment_B(tCsBl[None, None, None, 0])
        atom_ld = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(self.b_trans, 4), cutlass.BFloat16
        )
        ldm = cute.make_tiled_copy_B(atom_ld, tiled_mma)
        thr_ld = ldm.get_slice(lane)
        tLsH = thr_ld.partition_S(sBh)
        tLsM = thr_ld.partition_S(sBm)
        tLsL = thr_ld.partition_S(sBl)
        rLdH = thr_ld.retile(bh)
        rLdM = thr_ld.retile(bm)
        rLdL = thr_ld.retile(bl)
        acc_shape = thr_mma.partition_shape_C((16, self.bn))
        acc_m = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        acc_p = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
        acc_m.fill(0.0)
        a_shape = tCsA[None, None, 0, 0].shape
        xa = cute.make_rmem_tensor(a_shape, cutlass.Float32)
        rh = [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(4)]
        rm = [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(4)]
        rl = [cute.make_rmem_tensor(a_shape, cutlass.BFloat16) for _ in range(4)]
        tCsR = thr_mma.partition_C(sRed)
        tCgY, tCgY2, tCcY = self.epi_partition(thr_mma, mY, mY2, mt, nt)

        for kb in cutlass.range(warp, self.k_blocks, self.k_warps, unroll=1):
            cute.copy(ldm, tLsH[None, None, None, kb], rLdH)
            cute.copy(ldm, tLsM[None, None, None, kb], rLdM)
            cute.copy(ldm, tLsL[None, None, None, kb], rLdL)
            for kk in cutlass.range_constexpr(4):
                _x6_split(xa, tCsA[None, None, kk, kb], rh[kk], rm[kk], rl[kk])
            acc_p.fill(0.0)
            for kk in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc_p, rh[kk], bl[None, None, kk], acc_p)
                cute.gemm(tiled_mma, acc_p, rl[kk], bh[None, None, kk], acc_p)
                cute.gemm(tiled_mma, acc_p, rm[kk], bm[None, None, kk], acc_p)
                cute.gemm(tiled_mma, acc_p, rh[kk], bm[None, None, kk], acc_p)
                cute.gemm(tiled_mma, acc_p, rm[kk], bh[None, None, kk], acc_p)
            for kk in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc_p, rh[kk], bh[None, None, kk], acc_p)
            acc_m.store(acc_m.load() + acc_p.load())

        if warp > 0:
            cute.autovec_copy(acc_m, tCsR[None, None, None, warp - 1])
        cute.arch.sync_threads()
        if warp == 0:
            part = cute.make_rmem_tensor_like(acc_m)
            for group in cutlass.range_constexpr(self.k_warps - 1):
                cute.autovec_copy(tCsR[None, None, None, group], part)
                acc_m.store(acc_m.load() + part.load())
            self.epilogue(acc_m, tCgY, tCgY2, tCcY, mY, mBias, mSid, mt, nt)
        cute.arch.griddepcontrol_wait()
