# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.experimental import primitives as prims
from cutlass.runtime import make_fake_stream

BM, BN, BK = 64, 128, 32
GROUP_N = 8
NUM_STAGES = 4
MAX_FRAC_CONTRIBUTORS = 5
REDUCE_SPLIT = 4
CHUNK_KTILES = 128 // BK
ATOM_LAYOUT_MNK = (4, 1, 1)
NUM_THREADS = 32 * ATOM_LAYOUT_MNK[0] * ATOM_LAYOUT_MNK[1]
GROUP_M = 16
MMA_SHAPE = (16, 8, 16)
COPY_CONDITIONAL, COPY_ALWAYS, COPY_NEVER = 0, 1, 2

A_PITCH = BK
B_PITCH_K = BK
B_PITCH_N = BN

if CHUNK_KTILES != NUM_STAGES:
    raise AssertionError


class ThreeTermGemm:
    def __init__(
        self,
        b_kmajor: bool,
        fast_mainloop: bool = False,
        unroll4: bool = False,
        hlu_order: bool = False,
    ):
        self.b_kmajor = b_kmajor
        self.fast_mainloop = fast_mainloop
        self.unroll4 = unroll4
        self.hlu_order = hlu_order
        self.stream_mode = False

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        max_tiles: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(not self.b_kmajor):
            mB = cute.make_tensor(
                mB.iterator,
                cute.make_layout(
                    (cute.size(mB, mode=[1]), cute.size(mB, mode=[0])),
                    stride=(1, mB.stride[0]),
                ),
            )
        sA_layout = cute.make_layout((BM, BK, NUM_STAGES), stride=(A_PITCH, 1, BM * A_PITCH))
        if cutlass.const_expr(self.b_kmajor):
            sB_layout = cute.make_layout(
                (BN, BK, NUM_STAGES), stride=(B_PITCH_K, 1, BN * B_PITCH_K)
            )
        else:
            sB_layout = cute.make_layout(
                (BN, BK, NUM_STAGES), stride=(1, B_PITCH_N, BK * B_PITCH_N)
            )

        sC_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 4), 0, cute.make_layout((8, BN), stride=(BN, 1))
        )
        sC_layout = cute.tile_to_shape(sC_atom, (BM, BN), (0, 1))

        atom_g2s_A = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.Float32,
            num_bits_per_copy=128,
        )
        tA_thr = cute.make_layout((NUM_THREADS // (BK // 4), BK // 4), stride=(BK // 4, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(atom_g2s_A, tA_thr, cute.make_layout((1, 4)))

        atom_g2s_B = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )
        if cutlass.const_expr(self.b_kmajor):
            tB_thr = cute.make_layout((NUM_THREADS // (BK // 8), BK // 8), stride=(BK // 8, 1))
            tB_val = cute.make_layout((1, 8))
        else:
            tB_thr = cute.make_layout((BN // 8, NUM_THREADS // (BN // 8)), stride=(1, BN // 8))
            tB_val = cute.make_layout((8, 1))
        tiled_copy_B = cute.make_tiled_copy_tv(atom_g2s_B, tB_thr, tB_val)

        atom_store_C = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        tC_thr = cute.make_layout((NUM_THREADS // (BN // 4), BN // 4), stride=(BN // 4, 1))
        tiled_copy_C = cute.make_tiled_copy_tv(atom_store_C, tC_thr, cute.make_layout((1, 4)))

        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, MMA_SHAPE)
        permutation_mnk = (
            ATOM_LAYOUT_MNK[0] * MMA_SHAPE[0],
            ATOM_LAYOUT_MNK[1] * MMA_SHAPE[1] * 2,
            ATOM_LAYOUT_MNK[2] * MMA_SHAPE[2],
        )
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout(ATOM_LAYOUT_MNK), permutation_mnk=permutation_mnk
        )

        cute.ceil_div(cute.size(mC, mode=[0]), BM)
        tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), BN)
        grid = (GROUP_M, tiles_n, cute.ceil_div(max_tiles, GROUP_M * tiles_n))

        self.kernel(
            mA,
            mB,
            mC,
            max_tiles,
            sA_layout,
            sB_layout,
            sC_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_copy_C,
            tiled_mma,
        ).launch(grid=grid, block=[NUM_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        max_tiles: cutlass.Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        sC_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_copy_C: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        local_m, tile_n, group_m = cute.arch.block_idx()
        tiles_m = cute.ceil_div(cute.size(mC, mode=[0]), BM)
        tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), BN)
        tile_m = local_m + GROUP_M * group_m
        rows_in_group = tiles_m - GROUP_M * group_m
        if rows_in_group > GROUP_M:
            rows_in_group = GROUP_M
        tile_id = group_m * GROUP_M * tiles_n + tile_n * rows_in_group + local_m
        if (tile_m < tiles_m) & (tile_id < max_tiles):
            gD = cute.local_tile(mC, (BM, BN), (tile_m, tile_n))
            self.tile_body(
                mA,
                mB,
                mC,
                sA_layout,
                sB_layout,
                sC_layout,
                tiled_copy_A,
                tiled_copy_B,
                tiled_copy_C,
                tiled_mma,
                tile_m,
                tile_n,
                gD,
                cutlass.Int32(0),
                cutlass.Int32(0),
            )

    @cute.jit
    def tile_body(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        sC_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_copy_C: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        tile_m: cutlass.Int32,
        tile_n: cutlass.Int32,
        mD: cute.Tensor,
        start_unit: cutlass.Int32,
        segment_units: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        M = cute.size(mC, mode=[0])

        cta_tiler = (BM, BN, BK)
        tiler_coord = (tile_m, tile_n, None)
        gA = cute.local_tile(mA, tiler=cta_tiler, coord=tiler_coord, proj=(1, None, 1))
        gB = cute.local_tile(mB, tiler=cta_tiler, coord=tiler_coord, proj=(None, 1, 1))
        gC = mD
        if cutlass.const_expr(self.stream_mode):
            gA = cute.make_tensor(gA.iterator + start_unit * 256, gA.layout)
            gB = cute.make_tensor(gB.iterator + start_unit * 256 * mB.stride[1], gB.layout)
        gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
        gB = cute.make_tensor(gB.iterator.align(16), gB.layout)

        cA = cute.local_tile(
            cute.make_identity_tensor(mA.layout.shape),
            tiler=cta_tiler,
            coord=tiler_coord,
            proj=(1, None, 1),
        )

        @cute.struct
        class SharedStorageAB:
            a: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(sA_layout)], 128]
            b: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)], 128
            ]

        @cute.struct
        class SharedStorageC:
            c: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, cute.cosize(sC_layout)], 128]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(
            max(SharedStorageAB.size_in_bytes(), SharedStorageC.size_in_bytes()), byte_alignment=128
        )
        sA = SharedStorageAB(storage).a.get_tensor(sA_layout)
        sB = SharedStorageAB(storage).b.get_tensor(sB_layout)
        sC = SharedStorageC(storage).c.get_tensor(sC_layout)

        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tAcA_s = thr_copy_A.partition_D(cute.make_identity_tensor((BM, BK)))
        tAsA = cute.make_tensor(
            self.swizzled_ptr_a(sA.iterator, tAcA_s[(0, 0), 0, 0], 0, 16), tAsA.layout
        )
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)
        tBcB = thr_copy_B.partition_D(cute.make_identity_tensor((BN, BK)))
        if cutlass.const_expr(self.b_kmajor):
            tBsB = cute.make_tensor(
                self.swizzled_ptr(sB.iterator, tBcB[(0, 0), 0, 0], 0), tBsB.layout
            )
        else:
            tBsB = cute.make_tensor(
                self.swizzled_ptr_bn(sB.iterator, tBcB[(0, 0), 0, 0]), tBsB.layout
            )
        tAcA = thr_copy_A.partition_S(cA)
        if cutlass.const_expr(not self.b_kmajor and self.fast_mainloop):
            b_row = tidx // 4
            b_c0 = tidx % 4
            b_flip = (b_row >> 2) & 1
            b_sw = b_c0 ^ (b_row & 3)
            ldb = cutlass.Int32(gB.stride[1])
            tBgB = (gB.iterator + b_row * ldb + 8 * b_c0, ldb)
            tBsB = (
                sB.iterator + b_row * B_PITCH_N + 8 * (b_sw + 4 * b_flip),
                sB.iterator + b_row * B_PITCH_N + 8 * (b_sw + 4 - 4 * b_flip),
            )

        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in cutlass.range_constexpr(tApA.shape[0]):
            for m in cutlass.range_constexpr(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], M)

        k_tile_count = cute.size(tAgA, mode=[3])
        if cutlass.const_expr(self.stream_mode):
            k_tile_count = segment_units * (2 * CHUNK_KTILES)

        k_tile_next = cutlass.Int32(0)
        for s in cutlass.range_constexpr(NUM_STAGES - 1):
            if k_tile_next < k_tile_count:
                if cutlass.const_expr(self.fast_mainloop):
                    self.copy_a(tAgA, tAsA, tApA, k_tile_next, s)
                else:
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, None, k_tile_next],
                        tAsA[None, None, None, s],
                        pred=tApA,
                    )
                self.copy_b(tiled_copy_B, tBgB, tBsB, k_tile_next, s)
            k_tile_next = k_tile_next + 1
            cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCcA = thr_mma.partition_A(cute.make_identity_tensor((BM, BK)))
        lay_a = cute.make_layout(
            ((2, 2), 1, NUM_STAGES), stride=((1, 8 * A_PITCH), 0, BM * A_PITCH)
        )
        a_views = tuple(
            tuple(
                cute.make_tensor(
                    self.swizzled_ptr_a(sA.iterator, tCcA[(0, 0, 0), 0, 0], 16 * kb + 8 * j, 8),
                    lay_a,
                )
                for j in range(2)
            )
            for kb in range(BK // MMA_SHAPE[2])
        )
        tCsB = thr_mma.partition_B(sB)
        tCgC = thr_mma.partition_C(gC)
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrAh = tiled_mma.make_fragment_A(tCsA[None, None, None, 0].shape)
        tCrAl = cute.make_fragment_like(tCrAh)
        tCrAu = cute.make_fragment_like(tCrAh)
        tCrAf = cute.make_fragment_like(tCrAh, cutlass.Float32)
        acc_main = tiled_mma.make_fragment_C(tCgC)
        acc_part = tiled_mma.make_fragment_C(tCgC)
        acc_main.fill(0.0)
        acc_part.fill(0.0)

        n_a = cute.size(tCrAh, mode=[0]) * cute.size(tCrAh, mode=[1])
        unpack_w = cute.make_rmem_tensor(cute.make_layout(n_a // 2), cutlass.Int32)
        unpack_o = cute.make_rmem_tensor(cute.make_layout(n_a), cutlass.Int32)

        atom_s2r_B = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(not self.b_kmajor, 4), cutlass.BFloat16
        )
        tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_s2r_B, tiled_mma)
        thr_copy_s2r_B = tiled_copy_s2r_B.get_slice(tidx)
        tCsB_copy_view = thr_copy_s2r_B.partition_S(sB)
        tCrB_copy_view = thr_copy_s2r_B.retile(tCrB)
        tCcB = thr_copy_s2r_B.partition_S(cute.make_identity_tensor((BN, BK)))
        if cutlass.const_expr(self.b_kmajor):
            lay = cute.select(tCsB_copy_view.layout, mode=[0, 1, 3])
            tCsB_copy_view = tuple(
                cute.make_tensor(self.swizzled_ptr(sB.iterator, tCcB[(0, 0), 0, 0], kb), lay)
                for kb in range(BK // MMA_SHAPE[2])
            )
        else:
            lay = cute.select(tCsB_copy_view.layout, mode=[0, 2, 3])
            n_rep = cute.size(tCsB_copy_view, mode=[1])
            views4 = tuple(
                cute.make_tensor(self.swizzled_ptr_bn(sB.iterator, tCcB[(0, 0), i, 0]), lay)
                for i in range(n_rep // 2)
            )
            tCsB_copy_view = views4 + tuple(
                cute.make_tensor((v.iterator + BN // 2).align(16), lay) for v in views4
            )

        frags = (
            a_views,
            tCsB_copy_view,
            tCrAf,
            tCrAh,
            tCrAl,
            tCrAu,
            tCrB,
            tCrB_copy_view,
            tiled_copy_s2r_B,
            unpack_w,
            unpack_o,
        )

        cute.arch.cp_async_wait_group(NUM_STAGES - 2)
        cute.arch.sync_threads()
        for kb in cutlass.range_constexpr(cute.size(tCrAh, mode=[2])):
            self.load_a(frags, 0, kb)
        if cutlass.const_expr(not self.stream_mode):
            self.load_b_group(frags, 0, 0, 0)
        else:
            self.load_b(frags, 0, 0)
        self.split(frags, 0)

        num_chunks = k_tile_count // CHUNK_KTILES
        if cutlass.const_expr(self.stream_mode):
            peel_tiles = CHUNK_KTILES
            for _bulk in range(k_tile_count // peel_tiles - 1):
                for kt in cutlass.range_constexpr(peel_tiles):
                    k_tile_next = self.mma_ktile(
                        frags,
                        tiled_mma,
                        acc_part,
                        tiled_copy_A,
                        tiled_copy_B,
                        tAgA,
                        tAsA,
                        tBgB,
                        tBsB,
                        tApA,
                        k_tile_next,
                        k_tile_count,
                        kt % CHUNK_KTILES,
                        COPY_ALWAYS,
                        False,
                    )
                    if cutlass.const_expr(kt % CHUNK_KTILES == CHUNK_KTILES - 1):
                        acc_main.store(acc_main.load() + acc_part.load())
                        acc_part.fill(0.0)
            for kt in cutlass.range_constexpr(peel_tiles):
                copy_mode = (
                    COPY_ALWAYS
                    if cutlass.const_expr(kt < peel_tiles - (NUM_STAGES - 1))
                    else COPY_NEVER
                )
                k_tile_next = self.mma_ktile(
                    frags,
                    tiled_mma,
                    acc_part,
                    tiled_copy_A,
                    tiled_copy_B,
                    tAgA,
                    tAsA,
                    tBgB,
                    tBsB,
                    tApA,
                    k_tile_next,
                    k_tile_count,
                    kt % CHUNK_KTILES,
                    copy_mode,
                    kt == peel_tiles - 1,
                )
                if cutlass.const_expr(kt % CHUNK_KTILES == CHUNK_KTILES - 1):
                    acc_main.store(acc_main.load() + acc_part.load())
                    acc_part.fill(0.0)
        else:
            if cutlass.const_expr(self.unroll4):
                for _quad in range(num_chunks // 4):
                    for kt in cutlass.range_constexpr(4 * CHUNK_KTILES):
                        k_tile_next = self.mma_ktile(
                            frags,
                            tiled_mma,
                            acc_part,
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_next,
                            k_tile_count,
                            kt % CHUNK_KTILES,
                        )
                        if cutlass.const_expr(kt % CHUNK_KTILES == CHUNK_KTILES - 1):
                            acc_main.store(acc_main.load() + acc_part.load())
                            acc_part.fill(0.0)
            else:
                for _pair in range(num_chunks // 2):
                    for kt in cutlass.range_constexpr(2 * CHUNK_KTILES):
                        k_tile_next = self.mma_ktile(
                            frags,
                            tiled_mma,
                            acc_part,
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_next,
                            k_tile_count,
                            kt % CHUNK_KTILES,
                        )
                        if cutlass.const_expr(kt % CHUNK_KTILES == CHUNK_KTILES - 1):
                            acc_main.store(acc_main.load() + acc_part.load())
                            acc_part.fill(0.0)
                if num_chunks % 2 != 0:
                    for kt in cutlass.range_constexpr(CHUNK_KTILES):
                        k_tile_next = self.mma_ktile(
                            frags,
                            tiled_mma,
                            acc_part,
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_next,
                            k_tile_count,
                            kt,
                        )
                    acc_main.store(acc_main.load() + acc_part.load())
                    acc_part.fill(0.0)
                if k_tile_count % CHUNK_KTILES != 0:
                    for kt in cutlass.range_constexpr(CHUNK_KTILES // 2):
                        k_tile_next = self.mma_ktile(
                            frags,
                            tiled_mma,
                            acc_part,
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_next,
                            k_tile_count,
                            kt,
                        )
                    acc_main.store(acc_main.load() + acc_part.load())
                    acc_part.fill(0.0)

        if cutlass.const_expr(not self.stream_mode):
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(
                not (self.b_kmajor and not self.stream_mode and not self.unroll4)
            ):
                cute.arch.sync_threads()

        if cutlass.const_expr(self.b_kmajor and not self.stream_mode and not self.unroll4):
            self.shuffle_epilogue(acc_main, thr_mma, mC, tile_m, tile_n, M)
        else:
            tCsC = thr_mma.partition_C(sC)
            cute.autovec_copy(acc_main, tCsC)

            thr_copy_C = tiled_copy_C.get_slice(tidx)
            tCsC_epi = thr_copy_C.partition_S(sC)
            tCgC_epi = thr_copy_C.partition_D(gC)
            cC = cute.local_tile(
                cute.make_identity_tensor(mC.layout.shape),
                tiler=cta_tiler,
                coord=tiler_coord,
                proj=(1, 1, None),
            )
            tCcC = thr_copy_C.partition_S(cC)
            tCrC_epi = cute.make_fragment_like(tCsC_epi)
            cute.arch.sync_threads()
            cute.autovec_copy(tCsC_epi, tCrC_epi)

            tCpC = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        tCgC_epi.shape[0][1],
                        cute.size(tCgC_epi, mode=[1]),
                        cute.size(tCgC_epi, mode=[2]),
                    ),
                    stride=(cute.size(tCgC_epi, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for rest_v in cutlass.range_constexpr(tCpC.shape[0]):
                for m in cutlass.range_constexpr(tCpC.shape[1]):
                    tCpC[rest_v, m, 0] = cute.elem_less(tCcC[(0, rest_v), m, 0][0], M)
            for n in cutlass.range_constexpr(cute.size(tCpC, mode=[2])):
                cute.copy(
                    tiled_copy_C,
                    tCrC_epi[None, None, n],
                    tCgC_epi[None, None, n],
                    pred=tCpC[None, None, n],
                )

    @cute.jit
    def shuffle_epilogue(self, acc, thr_mma, mC, tile_m, tile_n, M):
        lane = cute.arch.lane_idx()
        parity = lane & 1
        odd = parity != 0
        coords = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
        vector = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
        for mm in cutlass.range_constexpr(cute.size(acc, mode=[1])):
            for pair in cutlass.range_constexpr(cute.size(acc, mode=[2]) // 2):
                for rr in cutlass.range_constexpr(2):
                    first0 = acc[(0, rr), mm, 2 * pair]
                    first1 = acc[(1, rr), mm, 2 * pair]
                    second0 = acc[(0, rr), mm, 2 * pair + 1]
                    second1 = acc[(1, rr), mm, 2 * pair + 1]
                    keep0, keep1 = first0, first1
                    send0, send1 = second0, second1
                    if odd:
                        keep0, keep1 = second0, second1
                        send0, send1 = first0, first1
                    recv0 = cute.arch.shuffle_sync_bfly(send0, 1)
                    recv1 = cute.arch.shuffle_sync_bfly(send1, 1)
                    vector[0], vector[1] = keep0, keep1
                    vector[2], vector[3] = recv0, recv1
                    if odd:
                        vector[0], vector[1] = recv0, recv1
                        vector[2], vector[3] = keep0, keep1
                    coord = coords[(0, rr), mm, 2 * pair]
                    row = tile_m * BM + coord[0]
                    col = tile_n * BN + coord[1] + 6 * parity
                    if row < M:
                        out = cute.make_tensor(
                            (mC.iterator + row * mC.stride[0] + col).align(16),
                            cute.make_layout(4),
                        )
                        out.store(vector.load())

    @cute.jit
    def mma_ktile(
        self,
        frags,
        tiled_mma,
        acc_part,
        tiled_copy_A,
        tiled_copy_B,
        tAgA,
        tAsA,
        tBgB,
        tBsB,
        tApA,
        k_tile_next,
        k_tile_count,
        stage: cutlass.Constexpr,
        copy_mode: cutlass.Constexpr = COPY_CONDITIONAL,
        final_tile: cutlass.Constexpr = False,
    ):
        tCrAh, tCrAl, tCrAu, tCrB = frags[3], frags[4], frags[5], frags[6]
        num_k_block = cute.size(tCrAh, mode=[2])
        next_stage = (stage + 1) % NUM_STAGES
        for kb in cutlass.range_constexpr(num_k_block):
            if cutlass.const_expr(
                (self.b_kmajor or self.stream_mode) and (not final_tile or kb + 1 < num_k_block)
            ):
                self.split(frags, (kb + 1) % num_k_block)
            if cutlass.const_expr(kb == num_k_block - 1 and not final_tile and self.stream_mode):
                self.load_a(frags, next_stage, 1)

            if cutlass.const_expr(not self.stream_mode):
                if cutlass.const_expr(self.hlu_order):
                    terms = (tCrAh, tCrAl, tCrAu)
                else:
                    terms = (tCrAl, tCrAu, tCrAh)
                num_groups = cute.size(tCrB, mode=[1]) // GROUP_N
                for g in cutlass.range_constexpr(num_groups):
                    if cutlass.const_expr(g + 1 < num_groups):
                        self.load_b_group(frags, stage, kb, g + 1)
                    elif cutlass.const_expr(kb + 1 < num_k_block):
                        self.load_b_group(frags, stage, kb + 1, 0)
                    elif cutlass.const_expr(not final_tile):
                        self.load_b_group(frags, next_stage, 0, 0)
                    for term in terms:
                        for n in range(GROUP_N * g, GROUP_N * (g + 1)):
                            acc_n = unit_modes(acc_part[None, None, n], 1)
                            cute.gemm(
                                tiled_mma,
                                acc_n,
                                term[None, None, kb],
                                unit_modes(tCrB[None, n, kb], 1),
                                acc_n,
                            )
                    if cutlass.const_expr(
                        not self.b_kmajor
                        and self.unroll4
                        and kb == num_k_block - 1
                        and g == num_groups - 1
                    ):
                        if cutlass.const_expr(self.fast_mainloop):
                            if cutlass.const_expr(copy_mode == COPY_ALWAYS):
                                self.copy_ab_half(
                                    tAgA,
                                    tAsA,
                                    tApA,
                                    tBgB,
                                    tBsB,
                                    k_tile_next,
                                    (stage + NUM_STAGES - 1) % NUM_STAGES,
                                    1,
                                )
                            elif cutlass.const_expr(copy_mode == COPY_CONDITIONAL):
                                if k_tile_next < k_tile_count:
                                    self.copy_ab_half(
                                        tAgA,
                                        tAsA,
                                        tApA,
                                        tBgB,
                                        tBsB,
                                        k_tile_next,
                                        (stage + NUM_STAGES - 1) % NUM_STAGES,
                                        1,
                                    )
                        k_tile_next = k_tile_next + 1
                        cute.arch.cp_async_commit_group()
            else:
                cute.gemm(
                    tiled_mma, acc_part, tCrAu[None, None, kb], tCrB[None, None, kb], acc_part
                )
                cute.gemm(
                    tiled_mma, acc_part, tCrAl[None, None, kb], tCrB[None, None, kb], acc_part
                )
                cute.gemm(
                    tiled_mma, acc_part, tCrAh[None, None, kb], tCrB[None, None, kb], acc_part
                )
                if cutlass.const_expr(kb + 1 < num_k_block):
                    self.load_b(frags, stage, kb + 1)
                elif cutlass.const_expr(not final_tile):
                    self.load_b(frags, next_stage, 0)

            if cutlass.const_expr(kb == 0 and not self.b_kmajor and not self.stream_mode):
                cute.arch.cp_async_wait_group(NUM_STAGES - 3)
                cute.arch.sync_threads()
                write_stage = (stage + NUM_STAGES - 1) % NUM_STAGES
                if cutlass.const_expr(copy_mode == COPY_ALWAYS):
                    if cutlass.const_expr(self.fast_mainloop and self.unroll4):
                        self.copy_ab_half(tAgA, tAsA, tApA, tBgB, tBsB, k_tile_next, write_stage, 0)
                    else:
                        self.copy_tile(
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_next,
                            write_stage,
                        )
                elif cutlass.const_expr(copy_mode == COPY_CONDITIONAL):
                    if k_tile_next < k_tile_count:
                        if cutlass.const_expr(self.fast_mainloop and self.unroll4):
                            self.copy_ab_half(
                                tAgA, tAsA, tApA, tBgB, tBsB, k_tile_next, write_stage, 0
                            )
                        else:
                            self.copy_tile(
                                tiled_copy_A,
                                tiled_copy_B,
                                tAgA,
                                tAsA,
                                tBgB,
                                tBsB,
                                tApA,
                                k_tile_next,
                                write_stage,
                            )
                if cutlass.const_expr(not self.unroll4):
                    k_tile_next = k_tile_next + 1
                    cute.arch.cp_async_commit_group()

            if cutlass.const_expr(
                kb == num_k_block - 1 and not final_tile and not self.stream_mode
            ):
                self.load_a(frags, next_stage, 1)

            if cutlass.const_expr(
                not self.b_kmajor
                and not self.stream_mode
                and (not final_tile or kb + 1 < num_k_block)
            ):
                self.split(frags, (kb + 1) % num_k_block)

            if cutlass.const_expr(kb == 0 and (self.b_kmajor or self.stream_mode)):
                cute.arch.cp_async_wait_group(NUM_STAGES - 3)
                cute.arch.sync_threads()
                write_stage = (stage + NUM_STAGES - 1) % NUM_STAGES
                if cutlass.const_expr(copy_mode == COPY_ALWAYS):
                    self.copy_tile(
                        tiled_copy_A,
                        tiled_copy_B,
                        tAgA,
                        tAsA,
                        tBgB,
                        tBsB,
                        tApA,
                        k_tile_next,
                        write_stage,
                    )
                elif cutlass.const_expr(copy_mode == COPY_CONDITIONAL):
                    if k_tile_next < k_tile_count:
                        self.copy_tile(
                            tiled_copy_A,
                            tiled_copy_B,
                            tAgA,
                            tAsA,
                            tBgB,
                            tBsB,
                            tApA,
                            k_tile_next,
                            write_stage,
                        )
                k_tile_next = k_tile_next + 1
                cute.arch.cp_async_commit_group()

            if cutlass.const_expr(kb == 0 and not final_tile):
                self.load_a(frags, next_stage, 0)
        return k_tile_next

    @cute.jit
    def copy_tile(
        self,
        tiled_copy_A,
        tiled_copy_B,
        tAgA,
        tAsA,
        tBgB,
        tBsB,
        tApA,
        k_tile,
        stage: cutlass.Constexpr,
    ):
        if cutlass.const_expr(self.fast_mainloop):
            self.copy_a(tAgA, tAsA, tApA, k_tile, stage)
        else:
            cute.copy(
                tiled_copy_A,
                tAgA[None, None, None, k_tile],
                tAsA[None, None, None, stage],
                pred=tApA,
            )
        self.copy_b(tiled_copy_B, tBgB, tBsB, k_tile, stage)

    @cute.jit
    def copy_b(self, tiled_copy_B, tBgB, tBsB, k_tile, stage: cutlass.Constexpr):
        if cutlass.const_expr(not self.b_kmajor and self.fast_mainloop):
            b_src, ldb = tBgB
            src = b_src + k_tile * (ldb * BK)
            for j in cutlass.range_constexpr(4):
                dst = tBsB[j % 2] + (stage * BN * BK + 64 * (j // 2))
                prims.cp_async_shared_global(dst, src + 32 * j, 16, _LCM.CG)
        else:
            cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile], tBsB[None, None, None, stage])

    @cute.jit
    def copy_b_half(self, tBgB, tBsB, k_tile, stage: cutlass.Constexpr, half: cutlass.Constexpr):
        b_src, ldb = tBgB
        src = b_src + k_tile * (ldb * BK)
        for j in cutlass.range_constexpr(2 * half, 2 * half + 2):
            dst = tBsB[j % 2] + (stage * BN * BK + 64 * (j // 2))
            prims.cp_async_shared_global(dst, src + 32 * j, 16, _LCM.CG)

    @cute.jit
    def copy_a(self, src, dst, pred, k_tile, stage: cutlass.Constexpr):
        for mm in cutlass.range_constexpr(cute.size(src, mode=[1])):
            for kk in cutlass.range_constexpr(cute.size(src, mode=[2])):
                prims.cp_async_shared_global(
                    dst[None, mm, kk, stage].iterator.align(16),
                    src[None, mm, kk, k_tile].iterator.align(16),
                    16,
                    _LCM.CG,
                    cp_size=16 * cutlass.Int32(pred[0, mm, kk]),
                )

    @cute.jit
    def copy_a_half(
        self, src, dst, pred, k_tile, stage: cutlass.Constexpr, half: cutlass.Constexpr
    ):
        rows = cute.size(src, mode=[1]) // 2
        for mm in cutlass.range_constexpr(half * rows, (half + 1) * rows):
            for kk in cutlass.range_constexpr(cute.size(src, mode=[2])):
                prims.cp_async_shared_global(
                    dst[None, mm, kk, stage].iterator.align(16),
                    src[None, mm, kk, k_tile].iterator.align(16),
                    16,
                    _LCM.CG,
                    cp_size=16 * cutlass.Int32(pred[0, mm, kk]),
                )

    @cute.jit
    def copy_ab_half(
        self,
        src_a,
        dst_a,
        pred_a,
        tBgB,
        tBsB,
        k_tile,
        stage: cutlass.Constexpr,
        half: cutlass.Constexpr,
    ):
        rows = cute.size(src_a, mode=[1]) // 2
        b_src, ldb = tBgB
        src_b = b_src + k_tile * (ldb * BK)
        for i in cutlass.range_constexpr(rows):
            mm = half * rows + i
            for kk in cutlass.range_constexpr(cute.size(src_a, mode=[2])):
                prims.cp_async_shared_global(
                    dst_a[None, mm, kk, stage].iterator.align(16),
                    src_a[None, mm, kk, k_tile].iterator.align(16),
                    16,
                    _LCM.CG,
                    cp_size=16 * cutlass.Int32(pred_a[0, mm, kk]),
                )
            j = 2 * half + i
            dst_b = tBsB[j % 2] + (stage * BN * BK + 64 * (j // 2))
            prims.cp_async_shared_global(dst_b, src_b + 32 * j, 16, _LCM.CG)

    def load_a(self, frags, stage, kb):
        a_views, tCrAf = frags[0], frags[2]
        for j in range(2):
            cute.autovec_copy(a_views[kb][j][None, None, stage], tCrAf[(None, None, j), None, kb])

    def swizzled_ptr_a(self, base, crd, dcol, align_bytes):
        row = crd[0]
        col = crd[1] + dcol
        off = row * A_PITCH + 4 * ((col // 4) ^ (2 * (row & 3))) + col % 4
        return (base + off).align(align_bytes)

    def load_b(self, frags, stage, kb):
        tCsB_copy_view, tCrB_copy_view, tiled_copy_s2r_B = frags[1], frags[7], frags[8]
        if cutlass.const_expr(self.b_kmajor):
            cute.copy(
                tiled_copy_s2r_B,
                tCsB_copy_view[kb][None, None, stage],
                tCrB_copy_view[None, None, kb],
            )
        else:
            for i in range(len(tCsB_copy_view)):
                cute.copy(
                    tiled_copy_s2r_B,
                    tCsB_copy_view[i][None, kb, stage],
                    tCrB_copy_view[None, i, kb],
                )

    def load_b_group(self, frags, stage, kb, g):
        tCsB_copy_view, tCrB_copy_view, tiled_copy_s2r_B = frags[1], frags[7], frags[8]
        for i in range(GROUP_N * g // 2, GROUP_N * (g + 1) // 2):
            if cutlass.const_expr(self.b_kmajor):
                cute.copy(
                    tiled_copy_s2r_B,
                    tCsB_copy_view[kb][None, i, stage],
                    tCrB_copy_view[None, i, kb],
                )
            else:
                cute.copy(
                    tiled_copy_s2r_B,
                    tCsB_copy_view[i][None, kb, stage],
                    tCrB_copy_view[None, i, kb],
                )

    def swizzled_ptr_bn(self, base, crd):
        n = crd[0]
        k = crd[1]
        off = k * B_PITCH_N + 8 * ((n // 8) ^ (k & 7)) + n % 8
        return (base + off).align(16)

    def swizzled_ptr(self, base, crd, kb):
        row = crd[0]
        chunk = crd[1] // 8 + 2 * kb
        off = row * BK + 8 * (chunk ^ ((row >> 1) & 3))
        return (base + off).align(16)

    def split(self, frags, kb):
        tCrAf, tCrAh, tCrAl, tCrAu = frags[2], frags[3], frags[4], frags[5]
        unpack_w, unpack_o = frags[9], frags[10]
        n = cute.size(unpack_o)
        flat = cute.make_layout(n)
        xv = cute.make_tensor(tCrAf[None, None, kb].iterator, flat).load()
        hv = cute.make_tensor(tCrAh[None, None, kb].iterator, flat)
        lv = cute.make_tensor(tCrAl[None, None, kb].iterator, flat)
        uv = cute.make_tensor(tCrAu[None, None, kb].iterator, flat)
        h = xv.to(cutlass.BFloat16)
        hv.store(h)
        r = xv - self.unpack(h, unpack_w, unpack_o)
        lo = r.to(cutlass.BFloat16)
        lv.store(lo)
        uv.store((r - self.unpack(lo, unpack_w, unpack_o)).to(cutlass.BFloat16))

    def unpack(self, v, unpack_w, unpack_o):
        unpack_w.store(v.bitcast(cutlass.Int32))
        for i in range(cute.size(unpack_w)):
            wi = unpack_w[i]
            unpack_o[2 * i] = wi << 16
            unpack_o[2 * i + 1] = wi & cutlass.Int32(-65536)
        return unpack_o.load().bitcast(cutlass.Float32)


class StreamTailGemm(ThreeTermGemm):
    def __init__(self, b_kmajor: bool, workers: int):
        super().__init__(b_kmajor=b_kmajor, fast_mainloop=True)
        self.stream_mode = True
        self.workers = workers

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(not self.b_kmajor):
            mB = cute.make_tensor(
                mB.iterator,
                cute.make_layout(
                    (cute.size(mB, mode=[1]), cute.size(mB, mode=[0])),
                    stride=(1, mB.stride[0]),
                ),
            )
        sA_layout = cute.make_layout((BM, BK, NUM_STAGES), stride=(A_PITCH, 1, BM * A_PITCH))
        if cutlass.const_expr(self.b_kmajor):
            sB_layout = cute.make_layout(
                (BN, BK, NUM_STAGES), stride=(B_PITCH_K, 1, BN * B_PITCH_K)
            )
        else:
            sB_layout = cute.make_layout(
                (BN, BK, NUM_STAGES), stride=(1, B_PITCH_N, BK * B_PITCH_N)
            )

        sC_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 4), 0, cute.make_layout((8, BN), stride=(BN, 1))
        )
        sC_layout = cute.tile_to_shape(sC_atom, (BM, BN), (0, 1))

        atom_g2s_A = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.Float32,
            num_bits_per_copy=128,
        )
        tA_thr = cute.make_layout((NUM_THREADS // (BK // 4), BK // 4), stride=(BK // 4, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(atom_g2s_A, tA_thr, cute.make_layout((1, 4)))

        atom_g2s_B = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )
        if cutlass.const_expr(self.b_kmajor):
            tB_thr = cute.make_layout((NUM_THREADS // (BK // 8), BK // 8), stride=(BK // 8, 1))
            tB_val = cute.make_layout((1, 8))
        else:
            tB_thr = cute.make_layout((BN // 8, NUM_THREADS // (BN // 8)), stride=(1, BN // 8))
            tB_val = cute.make_layout((8, 1))
        tiled_copy_B = cute.make_tiled_copy_tv(atom_g2s_B, tB_thr, tB_val)

        atom_store_C = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        tC_thr = cute.make_layout((NUM_THREADS // (BN // 4), BN // 4), stride=(BN // 4, 1))
        tiled_copy_C = cute.make_tiled_copy_tv(atom_store_C, tC_thr, cute.make_layout((1, 4)))

        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, MMA_SHAPE)
        permutation_mnk = (
            ATOM_LAYOUT_MNK[0] * MMA_SHAPE[0],
            ATOM_LAYOUT_MNK[1] * MMA_SHAPE[1] * 2,
            ATOM_LAYOUT_MNK[2] * MMA_SHAPE[2],
        )
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout(ATOM_LAYOUT_MNK), permutation_mnk=permutation_mnk
        )

        tiles_m = cute.ceil_div(cute.size(mC, mode=[0]), BM)
        tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), BN)
        _ = tiles_m * tiles_n
        self.stream_kernel(
            mA,
            mB,
            mC,
            mP,
            sA_layout,
            sB_layout,
            sC_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_copy_C,
            tiled_mma,
        ).launch(grid=(self.workers, 1, 1), block=[NUM_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def stream_kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        sC_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_copy_C: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bidx, _, _ = cute.arch.block_idx()
        tiles_m = cute.ceil_div(cute.size(mC, mode=[0]), BM)
        tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), BN)
        total_tiles = tiles_m * tiles_n
        units_per_tile = cute.size(mA, mode=[1]) // 256
        dp_tiles = (total_tiles // self.workers) * self.workers
        tail_tiles = total_tiles - dp_tiles
        worker = bidx
        work = dp_tiles * units_per_tile + worker * tail_tiles * units_per_tile // self.workers
        end = dp_tiles * units_per_tile + (worker + 1) * tail_tiles * units_per_tile // self.workers

        for _segment in cutlass.range(2, unroll=1):
            if work < end:
                if _segment > 0:
                    cute.arch.sync_threads()
                tile_id = work // units_per_tile
                start_unit = work % units_per_tile
                segment_units = units_per_tile - start_unit
                if segment_units > end - work:
                    segment_units = end - work
                tile_m, tile_n = grouped_tile_coord(tile_id, tiles_m, tiles_n)
                partial = (start_unit != 0) | (segment_units != units_per_tile)
                slot = cutlass.Int32(1)
                if start_unit > 0:
                    slot = cutlass.Int32(0)
                dest_address = (mC.iterator + tile_m * BM * mC.stride[0] + tile_n * BN).toint()
                dest_row_stride = cutlass.Int64(mC.stride[0])
                if partial:
                    dest_address = (mP.iterator + (worker * 2 + slot) * BM * BN).toint()
                    dest_row_stride = cutlass.Int64(BN)
                dest_ptr = cute.make_ptr(
                    cutlass.Float32,
                    dest_address,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                dest_row_stride = cute.assume(dest_row_stride, divby=BN)
                mD = cute.make_tensor(
                    dest_ptr.align(16),
                    cute.make_layout((BM, BN), stride=(dest_row_stride, 1)),
                )
                self.tile_body(
                    mA,
                    mB,
                    mC,
                    sA_layout,
                    sB_layout,
                    sC_layout,
                    tiled_copy_A,
                    tiled_copy_B,
                    tiled_copy_C,
                    tiled_mma,
                    tile_m,
                    tile_n,
                    mD,
                    start_unit,
                    segment_units,
                )
                work = work + segment_units


@cute.jit
def grouped_tile_coord(tile_id: cutlass.Int32, tiles_m: cutlass.Int32, tiles_n: cutlass.Int32):
    group_size = GROUP_M * tiles_n
    group = tile_id // group_size
    first_m = group * GROUP_M
    rows_in_group = tiles_m - first_m
    if rows_in_group > GROUP_M:
        rows_in_group = GROUP_M
    local = tile_id - group * group_size
    return first_m + local % rows_in_group, local // rows_in_group


class StreamTailReduce:
    def __init__(self, workers: int, max_contributors: int):
        self.workers = workers
        self.max_contributors = max_contributors

    @cute.jit
    def __call__(
        self, mC: cute.Tensor, mP: cute.Tensor, k_size: cutlass.Int32, stream: cuda.CUstream
    ):
        tiles_m = cute.ceil_div(cute.size(mC, mode=[0]), BM)
        tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), BN)
        tail_tiles = (tiles_m * tiles_n) % self.workers
        self.kernel(mC, mP, k_size).launch(
            grid=(tail_tiles, REDUCE_SPLIT, 1),
            block=[NUM_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mC: cute.Tensor, mP: cute.Tensor, k_size: cutlass.Int32):
        tail_tile, row_part, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        M = cute.size(mC, mode=[0])
        tiles_m = cute.ceil_div(M, BM)
        tiles_n = cute.ceil_div(cute.size(mC, mode=[1]), BN)
        total_tiles = tiles_m * tiles_n
        dp_tiles = (total_tiles // self.workers) * self.workers
        tail_tiles = total_tiles - dp_tiles
        units_per_tile = k_size // 256
        total_units = tail_tiles * units_per_tile

        tile_begin = tail_tile * units_per_tile
        tile_end = tile_begin + units_per_tile
        first_worker = ((tile_begin + 1) * self.workers - 1) // total_units
        last_worker = (tile_end * self.workers - 1) // total_units
        if first_worker < last_worker:
            tile_id = dp_tiles + tail_tile
            tile_m, tile_n = grouped_tile_coord(tile_id, tiles_m, tiles_n)
            vec8 = cute.make_layout(8)
            for i in cutlass.range_constexpr(BM // 8 // REDUCE_SPLIT):
                row = row_part * (BM // REDUCE_SPLIT) + tidx // (BN // 8) + 8 * i
                col = 8 * (tidx % (BN // 8))
                if tile_m * BM + row < M:
                    first_off = (first_worker * 2 + 1) * BM * BN + row * BN + col
                    value = cute.make_tensor((mP.iterator + first_off).align(16), vec8).load()
                    for extra in cutlass.range_constexpr(2):
                        worker = first_worker + extra + 1
                        if worker <= last_worker:
                            next_off = (worker * 2) * BM * BN + row * BN + col
                            next_value = cute.make_tensor(
                                (mP.iterator + next_off).align(16), vec8
                            ).load()
                            value = value + next_value
                    if 2 * tail_tiles < self.workers:
                        for extra in cutlass.range_constexpr(2, self.max_contributors - 1):
                            worker = first_worker + extra + 1
                            if worker <= last_worker:
                                next_off = (worker * 2) * BM * BN + row * BN + col
                                next_value = cute.make_tensor(
                                    (mP.iterator + next_off).align(16), vec8
                                ).load()
                                value = value + next_value
                    out_off = (tile_m * BM + row) * mC.stride[0] + tile_n * BN + col
                    cute.make_tensor((mC.iterator + out_off).align(16), vec8).store(value)


def unit_modes(t, count):
    lay = t.layout
    shape = (lay.shape,) if cute.rank(lay) == 1 else tuple(lay.shape)
    stride = (lay.stride,) if cute.rank(lay) == 1 else tuple(lay.stride)
    return cute.make_tensor(
        t.iterator, cute.make_layout(shape + (1,) * count, stride=stride + (0,) * count)
    )


_compiled = {}
_stream_compiled = {}
_reduce_compiled = {}


def _compile(trans: int, divflag: bool, hlu_order: bool):
    unroll4 = divflag
    m = cute.sym_int()
    n = cute.sym_int(divisibility=128)
    k = cute.sym_int(divisibility=512 if unroll4 else 64)
    fa = make_fake_compact_tensor(
        cutlass.Float32,
        (m, k),
        stride_order=(1, 0),
        assumed_align=16,
        use_32bit_stride=True,
    )
    if trans == 0:
        fb = make_fake_compact_tensor(
            cutlass.BFloat16,
            (n, k),
            stride_order=(1, 0),
            assumed_align=16,
            use_32bit_stride=True,
        )
    else:
        fb = make_fake_compact_tensor(
            cutlass.BFloat16,
            (k, n),
            stride_order=(1, 0),
            assumed_align=16,
            use_32bit_stride=False,
        )
    fc = make_fake_compact_tensor(
        cutlass.Float32,
        (m, n),
        stride_order=(1, 0),
        assumed_align=16,
        use_32bit_stride=(trans == 0),
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    gemm = ThreeTermGemm(
        b_kmajor=(trans == 0),
        fast_mainloop=True,
        unroll4=unroll4,
        hlu_order=hlu_order,
    )
    return cute.compile(gemm, fa, fb, fc, cutlass.Int32(0), stream, options="--enable-tvm-ffi")


def _compile_stream(trans: int, workers: int):
    m = cute.sym_int()
    n = cute.sym_int(divisibility=128)
    k = cute.sym_int(divisibility=256)
    fa = make_fake_compact_tensor(
        cutlass.Float32,
        (m, k),
        stride_order=(1, 0),
        assumed_align=16,
        use_32bit_stride=True,
    )
    if trans == 0:
        fb_shape = (n, k)
    else:
        fb_shape = (k, n)
    fb = make_fake_compact_tensor(
        cutlass.BFloat16,
        fb_shape,
        stride_order=(1, 0),
        assumed_align=16,
        use_32bit_stride=(trans == 0),
    )
    fc = make_fake_compact_tensor(cutlass.Float32, (m, n), stride_order=(1, 0), assumed_align=16)
    fp = make_fake_compact_tensor(
        cutlass.Float32,
        (workers, 2, BM, BN),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        StreamTailGemm(b_kmajor=(trans == 0), workers=workers),
        fa,
        fb,
        fc,
        fp,
        stream,
        options="--enable-tvm-ffi",
    )


def _compile_reduce(workers: int, max_contributors: int):
    m = cute.sym_int()
    n = cute.sym_int(divisibility=128)
    fc = make_fake_compact_tensor(cutlass.Float32, (m, n), stride_order=(1, 0), assumed_align=16)
    fp = make_fake_compact_tensor(
        cutlass.Float32,
        (workers, 2, BM, BN),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        StreamTailReduce(workers, max_contributors),
        fc,
        fp,
        cutlass.Int32(0),
        stream,
        options="--enable-tvm-ffi",
    )


def run(a, w, trans, y):
    t = int(trans)
    if t not in (0, 1):
        raise ValueError(f"trans must be 0 or 1, got {trans}")
    if a.dim() != 2 or w.dim() != 2 or y.dim() != 2:
        raise ValueError("a, w, y must be 2-D")
    M, K = a.shape
    WO, WI = w.shape
    N = y.shape[1]
    if y.shape[0] != M:
        raise ValueError("y rows must equal a rows")
    if t == 0 and (WI != K or WO != N):
        raise ValueError("trans 0 needs w (N, K)")
    if t == 1 and (WO != K or WI != N):
        raise ValueError("trans 1 needs w (K, N)")
    if K % 64 != 0 or K < 256 or K > 16384:
        raise ValueError(f"K={K} out of scope (multiple of 64 in [256, 16384])")
    if N % 128 != 0 or N < 256 or N > 32768:
        raise ValueError(f"N={N} out of scope (multiple of 128 in [256, 32768])")
    if M < 1 or M > 524288 or M * K >= 2**31 or M * N >= 2**31:
        raise ValueError(f"M={M} out of scope")
    if a.dtype != torch.float32 or w.dtype != torch.bfloat16 or y.dtype != torch.float32:
        raise ValueError("dtypes must be a fp32, w bf16, y fp32")
    if not (a.is_contiguous() and w.is_contiguous() and y.is_contiguous()):
        raise ValueError("a, w, y must be contiguous row-major")

    divflag = K % 512 == 0 and K >= 1024
    hlu_order = t == 1 and divflag and K >= 4096
    key = (t, divflag, hlu_order)
    fn = _compiled.get(key)
    if fn is None:
        fn = _compile(t, divflag, hlu_order)
        _compiled[key] = fn

    workers = 2 * torch.cuda.get_device_properties(a.device).multi_processor_count
    total_tiles = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
    dp_tiles = (total_tiles // workers) * workers
    tail_tiles = total_tiles - dp_tiles
    use_stream = (
        K >= 3072 and K % 256 == 0 and dp_tiles > 0 and (workers + 3) // 4 <= tail_tiles < workers
    )
    if use_stream:
        workspace = torch.empty((workers, 2, BM, BN), dtype=torch.float32, device=a.device)
        stream_key = (t, workers)
        stream_fn = _stream_compiled.get(stream_key)
        if stream_fn is None:
            stream_fn = _compile_stream(t, workers)
            _stream_compiled[stream_key] = stream_fn
        reduce_key = workers
        reduce_fn = _reduce_compiled.get(reduce_key)
        if reduce_fn is None:
            reduce_fn = _compile_reduce(workers, MAX_FRAC_CONTRIBUTORS)
            _reduce_compiled[reduce_key] = reduce_fn
        fn(a, w, y, dp_tiles)
        stream_fn(a, w, y, workspace)
        reduce_fn(y, workspace, K)
    else:
        fn(a, w, y, total_tiles)
