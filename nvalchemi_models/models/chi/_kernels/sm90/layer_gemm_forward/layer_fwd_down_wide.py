# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper swapped BF16 GEMM with two unequal N-mode MMA atoms per CTA."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

_CACHE = {}


def _fake(dtype, div):
    return cute.runtime.make_fake_tensor(
        dtype,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(divisibility=div), 1),
        assumed_align=16,
    )


class SwapWide2:
    def __init__(self, h0=168, h1=160, bn=128, bk=64, stages=3, lag=1):
        if h0 % 8 or h1 % 8 or not (8 <= h1 <= h0 <= 256):
            raise ValueError("halves must be multiples of eight with 8 <= h1 <= h0 <= 256")
        bm = h0 + h1
        if bn not in (64, 128) or bk != 64:
            raise ValueError("wide swapped GEMM requires BN64/128 and BK64")
        if not 2 <= stages <= 16 or not 1 <= lag <= 7 or lag >= stages:
            raise ValueError("invalid pipeline depth or WGMMA lag")
        self.bm, self.bn, self.bk = bm, bn, bk
        self.h0, self.h1 = h0, h1
        self.h0_load = ((h0 + 15) // 16) * 16
        self.h1_load = ((h1 + 15) // 16) * 16
        self.bm_load = self.h0_load + self.h1_load
        self.stages, self.lag = stages, lag
        self.n_cwg = bn // 64
        self.producer_warp = 4 * self.n_cwg
        self.threads = 128 * (self.n_cwg + 1)
        self.load_registers, self.math_registers = {1: (0, 255), 2: (40, 232)}[self.n_cwg]
        if (h0 + h1) // 2 + 32 > self.math_registers:
            raise ValueError("wide accumulator exceeds the register budget")
        if (bn + self.bm_load) * bk * 2 * stages + 2048 > 227 * 1024:
            raise ValueError("wide pipeline exceeds shared memory")

    @cute.jit
    def __call__(self, x, w, y, stream: cuda.CUstream):
        bm, bn, bk = self.bm, self.bn, self.bk
        wl, xl = utils.LayoutEnum.from_tensor(w), utils.LayoutEnum.from_tensor(x)
        mma0 = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wl.sm90_mma_major_mode(),
            xl.sm90_mma_major_mode(),
            Float32,
            (self.n_cwg, 1, 1),
            tiler_mn=(64, self.h0),
        )
        mma1 = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            wl.sm90_mma_major_mode(),
            xl.sm90_mma_major_mode(),
            Float32,
            (self.n_cwg, 1, 1),
            tiler_mn=(64, self.h1),
        )
        wsl = sm90_utils.make_smem_layout_a(wl, (bn, self.bm_load, bk), BFloat16, self.stages)
        xsl = sm90_utils.make_smem_layout_b(xl, (bn, self.bm_load, bk), BFloat16, self.stages)
        x_half0_outer = cute.make_layout(
            ((8, self.h0_load // 8), bk, self.stages), stride=((64, 512), 1, self.bm_load * bk)
        )
        x_half1_outer = cute.make_layout(
            ((8, self.h1_load // 8), bk, self.stages), stride=((64, 512), 1, self.bm_load * bk)
        )
        x_half0_one = cute.make_composed_layout(
            xsl.inner, 0, cute.slice_(x_half0_outer, (None, None, 0))
        )
        x_half1_one = cute.make_composed_layout(
            xsl.inner, 0, cute.slice_(x_half1_outer, (None, None, 0))
        )
        tw, gw = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w, cute.slice_(wsl, (None, None, 0)), (bn, bk)
        )
        tx0, gx0 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), x, x_half0_one, (self.h0_load, bk)
        )
        tx1, gx1 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), x, x_half1_one, (self.h1_load, bk)
        )

        @cute.struct
        class Storage:
            barriers: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            w: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(wsl)], 1024]
            x: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(xsl)], 1024]

        self.storage = Storage
        self.kernel(
            tw,
            gw,
            tx0,
            gx0,
            tx1,
            gx1,
            y,
            mma0,
            mma1,
            wsl,
            xsl,
            x_half0_outer,
            x_half1_outer,
            x.shape[0],
            w.shape[0],
        ).launch(
            grid=((w.shape[0] + bn - 1) // bn, (x.shape[0] + bm - 1) // bm, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(
        self,
        tw,
        gw,
        tx0,
        gx0,
        tx1,
        gx1,
        y,
        mma0: cute.TiledMma,
        mma1: cute.TiledMma,
        wsl: cute.ComposedLayout,
        xsl: cute.ComposedLayout,
        x_half0_outer: cute.Layout,
        x_half1_outer: cute.Layout,
        m: Int32,
        n: Int32,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        tid, _, _ = cute.arch.thread_idx()
        wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        ni, mi, _ = cute.arch.block_idx()
        if wi == self.producer_warp:
            cpasync.prefetch_descriptor(tw)
            cpasync.prefetch_descriptor(tx0)
            cpasync.prefetch_descriptor(tx1)
        storage = utils.SmemAllocator().allocate(self.storage)
        sw = storage.w.get_tensor(wsl.outer, swizzle=wsl.inner)
        sx = storage.x.get_tensor(xsl.outer, swizzle=xsl.inner)
        sx0 = cute.make_tensor(sx.iterator, x_half0_outer)
        sx1 = cute.make_tensor(sx.iterator + self.h0_load * bk, x_half1_outer)
        sx_math0 = cute.make_tensor(
            sx.iterator,
            cute.make_layout(
                ((8, self.h0 // 8), bk, self.stages), stride=((64, 512), 1, self.bm_load * bk)
            ),
        )
        sx_math1 = cute.make_tensor(
            sx.iterator + self.h0_load * bk,
            cute.make_layout(
                ((8, self.h1 // 8), bk, self.stages), stride=((64, 512), 1, self.bm_load * bk)
            ),
        )
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.barriers.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.n_cwg * 4),
            tx_count=(bn + self.bm_load) * bk * 2,
            enable_multicast_signaling=False,
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
        glw = cute.local_tile(gw, (bn, bk), (ni, None))
        glx0 = cute.local_tile(cute.domain_offset((mi * bm, 0), gx0), (self.h0_load, bk), (0, None))
        glx1 = cute.local_tile(
            cute.domain_offset((mi * bm + self.h0, 0), gx1), (self.h1_load, bk), (0, None)
        )
        tsw, tgw = cpasync.tma_partition(
            tw, 0, cute.make_layout(1), cute.group_modes(sw, 0, 2), cute.group_modes(glw, 0, 2)
        )
        tsx0, tgx0 = cpasync.tma_partition(
            tx0, 0, cute.make_layout(1), cute.group_modes(sx0, 0, 2), cute.group_modes(glx0, 0, 2)
        )
        tsx1, tgx1 = cpasync.tma_partition(
            tx1, 0, cute.make_layout(1), cute.group_modes(sx1, 0, 2), cute.group_modes(glx1, 0, 2)
        )
        nk = cute.size(glw, mode=[2])
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        wg = cute.arch.make_warp_uniform(tid // 128)
        if wg == self.n_cwg:
            if cutlass.const_expr(self.n_cwg > 1):
                cute.arch.setmaxregister_decrease(self.load_registers)
            if wi == self.producer_warp:
                st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range(nk, unroll=1):
                    pipe.producer_acquire(st)
                    bar = pipe.producer_get_barrier(st)
                    cute.copy(tw, tgw[(None, i)], tsw[(None, st.index)], tma_bar_ptr=bar)
                    cute.copy(tx0, tgx0[(None, i)], tsx0[(None, st.index)], tma_bar_ptr=bar)
                    cute.copy(tx1, tgx1[(None, i)], tsx1[(None, st.index)], tma_bar_ptr=bar)
                    st.advance()
                pipe.producer_tail(st)
        else:
            if cutlass.const_expr(self.n_cwg > 1):
                cute.arch.setmaxregister_increase(self.math_registers)
            thr0 = mma0.get_slice(wg * 128)
            thr1 = mma1.get_slice(wg * 128)
            rw0 = mma0.make_fragment_A(thr0.partition_A(sw))
            rw1 = mma1.make_fragment_A(thr1.partition_A(sw))
            rx0 = mma0.make_fragment_B(thr0.partition_B(sx_math0))
            rx1 = mma1.make_fragment_B(thr1.partition_B(sx_math1))
            ident0 = cute.make_identity_tensor((bn, self.h0))
            ident1 = cute.make_identity_tensor((bn, self.h1))
            acc0 = cute.make_rmem_tensor(thr0.partition_C(ident0).shape, Float32)
            acc1 = cute.make_rmem_tensor(thr1.partition_C(ident1).shape, Float32)
            rd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rl = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            pipe.consumer_wait(rd)
            warpgroup.fence()
            for kb in cutlass.range_constexpr(cute.size(rw0, mode=[2])):
                mma0.set(warpgroup.Field.ACCUMULATE, kb != 0)
                cute.gemm(
                    mma0,
                    acc0,
                    rw0[(None, None, kb, rd.index)],
                    rx0[(None, None, kb, rd.index)],
                    acc0,
                )
                mma1.set(warpgroup.Field.ACCUMULATE, kb != 0)
                cute.gemm(
                    mma1,
                    acc1,
                    rw1[(None, None, kb, rd.index)],
                    rx1[(None, None, kb, rd.index)],
                    acc1,
                )
            mma0.set(warpgroup.Field.ACCUMULATE, True)
            mma1.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            rd.advance()
            for i in cutlass.range(1, cutlass.min(nk, self.lag), unroll=1):
                pipe.consumer_wait(rd)
                cute.gemm(
                    mma0,
                    acc0,
                    rw0[(None, None, None, rd.index)],
                    rx0[(None, None, None, rd.index)],
                    acc0,
                )
                cute.gemm(
                    mma1,
                    acc1,
                    rw1[(None, None, None, rd.index)],
                    rx1[(None, None, None, rd.index)],
                    acc1,
                )
                warpgroup.commit_group()
                rd.advance()
            for i in cutlass.range(self.lag, nk, unroll=1):
                pipe.consumer_wait(rd)
                cute.gemm(
                    mma0,
                    acc0,
                    rw0[(None, None, None, rd.index)],
                    rx0[(None, None, None, rd.index)],
                    acc0,
                )
                cute.gemm(
                    mma1,
                    acc1,
                    rw1[(None, None, None, rd.index)],
                    rx1[(None, None, None, rd.index)],
                    acc1,
                )
                warpgroup.commit_group()
                warpgroup.wait_group(self.lag)
                pipe.consumer_release(rl)
                rl.advance()
                rd.advance()
            warpgroup.wait_group(0)
            for i in cutlass.range(cutlass.min(nk, self.lag), unroll=1):
                pipe.consumer_release(rl)
                rl.advance()
            physical_y = cute.make_tensor(y.iterator, cute.make_layout((n, m), stride=(1, n)))
            full_n = (ni + 1) * bn <= n
            for half in cutlass.range_constexpr(2):
                hrows = self.h0 if half == 0 else self.h1
                hoff = 0 if half == 0 else self.h0
                acc = acc0 if half == 0 else acc1
                hmma = mma0 if half == 0 else mma1
                ident = ident0 if half == 0 else ident1
                r0 = mi * bm + hoff
                tile_y = cute.local_tile(
                    cute.domain_offset((0, r0), physical_y), (bn, hrows), (ni, 0)
                )
                dst = hmma.get_slice(tid).partition_C(tile_y)
                if full_n & (r0 + hrows <= m):
                    cute.autovec_copy(acc, dst)
                else:
                    coords = hmma.get_slice(tid).partition_C(ident)
                    for ei in cutlass.range_constexpr(cute.size(acc)):
                        gn = ni * bn + coords[ei][0]
                        gm = r0 + coords[ei][1]
                        if (gn < n) & (gm < m):
                            dst[ei] = acc[ei]


def launch(h, w, y, *, h0=168, h1=160, bn=128, bk=64, stages=3, lag=1):
    key = (h0, h1, bn, bk, stages, lag)
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(
            SwapWide2(*key),
            _fake(BFloat16, 8),
            _fake(BFloat16, 8),
            _fake(Float32, 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    fn(h, w, y)
