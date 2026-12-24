# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper mlp_down GEMM with eight-row logical tile granularity and direct FP32 stores."""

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


class PaddedEightRowSwapDirectGemm:
    def __init__(
        self,
        bm=32,
        bn=64,
        bk=64,
        stages=8,
        split=1,
        n_acc=8,
        promote=False,
        producer_warps=1,
        mm=1,
        mc=1,
        peek_wait=False,
        lag=1,
        balanced=False,
        n_cwg=None,
    ):
        self.lag = lag
        self.balanced = bool(balanced)
        if bm < 16 or bm > 256 or bm % 8:
            raise ValueError("logical BM must be a multiple of 8 between 16 and 256")
        if bn not in (64, 128, 192, 256) or bk not in (64, 128):
            raise ValueError("unsupported physical WGMMA tile")
        if split != 1 or not (2 <= stages <= 16):
            raise ValueError("direct swapped epilogue requires split=1 and valid stage depth")
        if not 1 <= n_acc <= 8 or producer_warps not in (1, 4):
            raise ValueError("unsupported accumulation or producer configuration")
        self.n_cwg = bn // 64 if n_cwg is None else int(n_cwg)
        if not 1 <= self.n_cwg <= 4 or bn % (64 * self.n_cwg):
            raise ValueError("consumer warpgroup count must divide BN/64")
        live_acc = 3 if promote else n_acc
        fragment_registers = bn * bm // (128 * self.n_cwg)
        if live_acc * fragment_registers > 224:
            raise ValueError("too many accumulator registers per consumer")
        if (
            mm not in (1, 2, 4, 8)
            or mc not in (1, 2, 4, 8)
            or mm * mc > 8
            or (mm * mc > 1 and split != 1)
        ):
            raise ValueError(
                "two-dimensional multicast requires an unsplit cluster of at most eight CTAs"
            )
        self.mm, self.mc = mm, mc
        self.bm, self.bn, self.bk = bm, bn, bk
        self.tma_bm = ((bm + 15) // 16) * 16
        self.stages, self.split, self.n_acc = stages, split, n_acc
        self.promote = bool(promote)
        self.peek_wait = bool(peek_wait)
        self.producer_warp = self.n_cwg * 4
        self.threads = 128 * self.n_cwg + 32 * producer_warps
        self.ldc = bn + 4
        self.rmax = (bm + split - 1) // split
        self.rsize = split * self.rmax * self.ldc if split > 1 else 4
        ring_bytes = stages * (self.tma_bm + bn) * bk * 2
        c_bytes = bm * self.ldc * 4
        if ring_bytes < c_bytes:
            raise ValueError("drained pipeline storage cannot hold transposed C")
        if ring_bytes + self.rsize * 4 + 2048 > 227 * 1024:
            raise ValueError("configuration exceeds Hopper shared memory")

    @cute.jit
    def __call__(self, mX, mW, mY, stream: cuda.CUstream):
        bm, bn, bk = self.bm, self.bn, self.bk
        w_layout = utils.LayoutEnum.from_tensor(mW)
        x_layout = utils.LayoutEnum.from_tensor(mX)
        physical = (bn, self.tma_bm, bk)
        mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            w_layout.sm90_mma_major_mode(),
            x_layout.sm90_mma_major_mode(),
            Float32,
            (self.n_cwg, 1, 1),
            tiler_mn=(64, bm),
        )
        w_staged = sm90_utils.make_smem_layout_a(w_layout, physical, BFloat16, self.stages)
        x_staged = sm90_utils.make_smem_layout_b(x_layout, physical, BFloat16, self.stages)
        w_one = cute.slice_(w_staged, (None, None, 0))
        x_one = cute.slice_(x_staged, (None, None, 0))
        op = cpasync.CopyBulkTensorTileG2SOp()
        if cutlass.const_expr(self.mm > 1):
            tma_w, tW = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                mW,
                w_one,
                (bn, bk),
                num_multicast=self.mm,
            )
        else:
            tma_w, tW = cpasync.make_tiled_tma_atom(op, mW, w_one, (bn, bk))
        if cutlass.const_expr(self.mc > 1):
            tma_x, tX = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                mX,
                x_one,
                (self.tma_bm, bk),
                num_multicast=self.mc,
            )
        else:
            tma_x, tX = cpasync.make_tiled_tma_atom(op, mX, x_one, (self.tma_bm, bk))

        @cute.struct
        class Storage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            sW: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(w_staged)], 1024]
            sX: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(x_staged)], 1024]

        self.shared_storage = Storage
        mt = (mX.shape[0] + bm - 1) // bm
        mt = ((mt + self.mm - 1) // self.mm) * self.mm
        nt = (mW.shape[0] + bn - 1) // bn
        nt = ((nt + self.mc - 1) // self.mc) * self.mc
        self.kernel(
            tma_w, tW, tma_x, tX, mY, mX.shape[0], mW.shape[0], mma, w_staged, x_staged
        ).launch(
            grid=[nt, mt, self.split],
            block=[self.threads, 1, 1],
            cluster=[self.mc, self.mm, self.split] if self.mc * self.mm * self.split > 1 else None,
            stream=stream,
            use_pdl=False,
            preferred_smem_carveout=100,
        )

    @cute.kernel
    def kernel(
        self,
        tma_w,
        tW,
        tma_x,
        tX,
        mY,
        m: Int32,
        n: Int32,
        mma: cute.TiledMma,
        w_staged: cute.ComposedLayout,
        x_staged: cute.ComposedLayout,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.split
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        n_tile, m_tile, kz = cute.arch.block_idx()
        if warp_idx == self.producer_warp:
            cpasync.prefetch_descriptor(tma_w)
            cpasync.prefetch_descriptor(tma_x)
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sW = storage.sW.get_tensor(w_staged.outer, swizzle=w_staged.inner)
        sX = storage.sX.get_tensor(x_staged.outer, swizzle=x_staged.inner)
        w_one = cute.slice_(w_staged, (None, None, 0))
        x_one = cute.slice_(x_staged, (None, None, 0))
        cta_layout_mnk = cute.make_layout((self.mc, self.mm, S))
        cluster_coord = cta_layout_mnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        w_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord, mode=1) if self.mm > 1 else 0
        )
        x_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord, mode=0) if self.mc > 1 else 0
        )
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, self.n_cwg * 4),
            tx_count=cute.size_in_bytes(BFloat16, w_one) + cute.size_in_bytes(BFloat16, x_one),
            cta_layout_vmnk=cute.make_layout((1, self.mc, self.mm, S)),
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(self.mc, self.mm * S), is_relaxed=True)
        gW = cute.local_tile(tW, (bn, bk), (n_tile, None))
        row0 = m_tile * bm
        rows = cutlass.min(bm, m - row0)
        if cutlass.const_expr(self.balanced):
            mt_all = (m + bm - 1) // bm
            n_short = (mt_all * bm - m) // 8
            if n_short <= mt_all:
                first_short = mt_all - n_short
                row0 = m_tile * bm - 8 * cutlass.max(m_tile - first_short, 0)
                rows = Int32(bm)
                if m_tile >= first_short:
                    rows = Int32(bm - 8)
                rows = cutlass.min(rows, m - row0)
        gX = cute.local_tile(cute.domain_offset((row0, 0), tX), (self.tma_bm, bk), (0, None))
        tWsW, tWgW = cpasync.tma_partition(
            tma_w,
            cluster_coord[1],
            cute.make_layout(self.mm),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        tXsX, tXgX = cpasync.tma_partition(
            tma_x,
            cluster_coord[0],
            cute.make_layout(self.mc),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        kt = cute.size(gW, mode=[2])
        k_begin, k_end = (kz * kt) // S, ((kz + 1) * kt) // S
        nk = k_end - k_begin
        pipeline_init_wait(cluster_shape_mn=(self.mc, self.mm * S))

        if warp_idx == self.producer_warp:
            st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for i in cutlass.range(nk, unroll=1):
                mainloop.producer_acquire(st)
                bar = mainloop.producer_get_barrier(st)
                cute.copy(
                    tma_w,
                    tWgW[(None, k_begin + i)],
                    tWsW[(None, st.index)],
                    tma_bar_ptr=bar,
                    mcast_mask=w_mcast_mask,
                )
                cute.copy(
                    tma_x,
                    tXgX[(None, k_begin + i)],
                    tXsX[(None, st.index)],
                    tma_bar_ptr=bar,
                    mcast_mask=x_mcast_mask,
                )
                st.advance()
            mainloop.producer_tail(st)
        elif warp_idx < self.producer_warp:
            wg = cute.arch.make_warp_uniform(tidx // 128)
            thr = mma.get_slice(wg * 128)
            tCrW = mma.make_fragment_A(thr.partition_A(sW))
            mma_X = cute.local_tile(sX, (bm, bk, self.stages), (0, 0, 0))
            tCrX = mma.make_fragment_B(thr.partition_B(mma_X))
            cC = cute.make_identity_tensor((bn, bm))
            rd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rl = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            if cutlass.const_expr(self.promote):
                running = cute.make_rmem_tensor(thr.partition_C(cC).shape, Float32)
                running.fill(0.0)
                partials = []
                for j in cutlass.range_constexpr(2):
                    partials.append(cute.make_rmem_tensor(thr.partition_C(cC).shape, Float32))  # noqa: PERF401
                warpgroup.fence()
                for i in cutlass.range(nk, unroll=1):
                    mainloop.consumer_wait(rd)
                    for j in cutlass.range_constexpr(2):
                        if i % 2 == j:
                            for kb in cutlass.range_constexpr(cute.size(tCrW, mode=[2])):
                                mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                                cute.gemm(
                                    mma,
                                    partials[j],
                                    tCrW[(None, None, kb, rd.index)],
                                    tCrX[(None, None, kb, rd.index)],
                                    partials[j],
                                )
                    warpgroup.commit_group()
                    if i > 0:
                        warpgroup.wait_group(1)
                        for j in cutlass.range_constexpr(2):
                            if (i - 1) % 2 == j:
                                running.store(running.load() + partials[j].load())
                        mainloop.consumer_release(rl)
                        rl.advance()
                        warpgroup.fence()
                    rd.advance()
                warpgroup.wait_group(0)
                if nk > 0:
                    for j in cutlass.range_constexpr(2):
                        if (nk - 1) % 2 == j:
                            running.store(running.load() + partials[j].load())
                    mainloop.consumer_release(rl)
                final_acc = running
            elif cutlass.const_expr(self.n_acc == 1):
                acc0 = cute.make_rmem_tensor(thr.partition_C(cC).shape, Float32)
                peek = cutlass.Boolean(1)
                if cutlass.const_expr(self.peek_wait):
                    peek = mainloop.consumer_try_wait(rd)
                    mainloop.consumer_wait(rd, peek)
                else:
                    mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrW, mode=[2])):
                    mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        mma,
                        acc0,
                        tCrW[(None, None, kb, rd.index)],
                        tCrX[(None, None, kb, rd.index)],
                        acc0,
                    )
                mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                if cutlass.const_expr(self.peek_wait):
                    peek = cutlass.Boolean(1)
                    if rd.count < nk:
                        peek = mainloop.consumer_try_wait(rd)
                if cutlass.const_expr(self.lag == 2):
                    for i in cutlass.range(1, nk, unroll=1):
                        mainloop.consumer_wait(rd)
                        cute.gemm(
                            mma,
                            acc0,
                            tCrW[(None, None, None, rd.index)],
                            tCrX[(None, None, None, rd.index)],
                            acc0,
                        )
                        warpgroup.commit_group()
                        rd.advance()
                        if i >= 2:
                            warpgroup.wait_group(2)
                            mainloop.consumer_release(rl)
                            rl.advance()
                    warpgroup.wait_group(0)
                    mainloop.consumer_release(rl)
                    rl.advance()
                    if nk > 1:
                        mainloop.consumer_release(rl)
                        rl.advance()
                    if nk > 2:
                        mainloop.consumer_release(rl)
                else:
                    for i in cutlass.range(1, nk, unroll=1):
                        if cutlass.const_expr(self.peek_wait):
                            mainloop.consumer_wait(rd, peek)
                        else:
                            mainloop.consumer_wait(rd)
                        cute.gemm(
                            mma,
                            acc0,
                            tCrW[(None, None, None, rd.index)],
                            tCrX[(None, None, None, rd.index)],
                            acc0,
                        )
                        warpgroup.commit_group()
                        rd.advance()
                        if cutlass.const_expr(self.peek_wait):
                            peek = cutlass.Boolean(1)
                            if rd.count < nk:
                                peek = mainloop.consumer_try_wait(rd)
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(rl)
                        rl.advance()
                    warpgroup.wait_group(0)
                    mainloop.consumer_release(rl)
                final_acc = acc0
            elif cutlass.const_expr(self.n_acc == 2):
                acc0 = cute.make_rmem_tensor(thr.partition_C(cC).shape, Float32)
                acc1 = cute.make_rmem_tensor(thr.partition_C(cC).shape, Float32)
                first_count = (nk + 1) // 2
                peek = cutlass.Boolean(1)
                if cutlass.const_expr(self.peek_wait):
                    peek = mainloop.consumer_try_wait(rd)
                    mainloop.consumer_wait(rd, peek)
                else:
                    mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrW, mode=[2])):
                    mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        mma,
                        acc0,
                        tCrW[(None, None, kb, rd.index)],
                        tCrX[(None, None, kb, rd.index)],
                        acc0,
                    )
                mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                if cutlass.const_expr(self.peek_wait):
                    peek = cutlass.Boolean(1)
                    if rd.count < nk:
                        peek = mainloop.consumer_try_wait(rd)
                for i in cutlass.range(1, first_count, unroll=1):
                    if cutlass.const_expr(self.peek_wait):
                        mainloop.consumer_wait(rd, peek)
                    else:
                        mainloop.consumer_wait(rd)
                    cute.gemm(
                        mma,
                        acc0,
                        tCrW[(None, None, None, rd.index)],
                        tCrX[(None, None, None, rd.index)],
                        acc0,
                    )
                    warpgroup.commit_group()
                    rd.advance()
                    if cutlass.const_expr(self.peek_wait):
                        peek = cutlass.Boolean(1)
                        if rd.count < nk:
                            peek = mainloop.consumer_try_wait(rd)
                    warpgroup.wait_group(1)
                    mainloop.consumer_release(rl)
                    rl.advance()
                if nk > 1:
                    if cutlass.const_expr(self.peek_wait):
                        mainloop.consumer_wait(rd, peek)
                    else:
                        mainloop.consumer_wait(rd)
                    for kb in cutlass.range_constexpr(cute.size(tCrW, mode=[2])):
                        mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                        cute.gemm(
                            mma,
                            acc1,
                            tCrW[(None, None, kb, rd.index)],
                            tCrX[(None, None, kb, rd.index)],
                            acc1,
                        )
                    mma.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                    rd.advance()
                    if cutlass.const_expr(self.peek_wait):
                        peek = cutlass.Boolean(1)
                        if rd.count < nk:
                            peek = mainloop.consumer_try_wait(rd)
                    warpgroup.wait_group(1)
                    mainloop.consumer_release(rl)
                    rl.advance()
                    for i in cutlass.range(first_count + 1, nk, unroll=1):
                        if cutlass.const_expr(self.peek_wait):
                            mainloop.consumer_wait(rd, peek)
                        else:
                            mainloop.consumer_wait(rd)
                        cute.gemm(
                            mma,
                            acc1,
                            tCrW[(None, None, None, rd.index)],
                            tCrX[(None, None, None, rd.index)],
                            acc1,
                        )
                        warpgroup.commit_group()
                        rd.advance()
                        if cutlass.const_expr(self.peek_wait):
                            peek = cutlass.Boolean(1)
                            if rd.count < nk:
                                peek = mainloop.consumer_try_wait(rd)
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(rl)
                        rl.advance()
                warpgroup.wait_group(0)
                mainloop.consumer_release(rl)
                if nk > 1:
                    acc0.store(acc0.load() + acc1.load())
                final_acc = acc0
            else:
                accs = []
                for j in cutlass.range_constexpr(self.n_acc):
                    acc = cute.make_rmem_tensor(thr.partition_C(cC).shape, Float32)
                    acc.fill(0.0)
                    accs.append(acc)
                mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.fence()
                for i in cutlass.range(nk, unroll=1):
                    mainloop.consumer_wait(rd)
                    for j in cutlass.range_constexpr(self.n_acc):
                        if (i >= (j * nk) // self.n_acc) & (i < ((j + 1) * nk) // self.n_acc):
                            cute.gemm(
                                mma,
                                accs[j],
                                tCrW[(None, None, None, rd.index)],
                                tCrX[(None, None, None, rd.index)],
                                accs[j],
                            )
                    warpgroup.commit_group()
                    if i > 0:
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(rl)
                        rl.advance()
                    rd.advance()
                warpgroup.wait_group(0)
                if nk > 0:
                    mainloop.consumer_release(rl)
                for j in cutlass.range_constexpr(1, self.n_acc):
                    accs[0].store(accs[0].load() + accs[j].load())
                final_acc = accs[0]
            physical_output = cute.make_tensor(mY.iterator, cute.make_layout((n, m), stride=(1, n)))
            output_tile = cute.local_tile(
                cute.domain_offset((0, row0), physical_output), (bn, bm), (n_tile, 0)
            )
            output_part = mma.get_slice(tidx).partition_C(output_tile)
            if ((n_tile + 1) * bn <= n) & (rows == bm):
                cute.autovec_copy(final_acc, output_part)
            else:
                coords = mma.get_slice(tidx).partition_C(cC)
                for ei in cutlass.range_constexpr(cute.size(final_acc)):
                    g_n = n_tile * bn + coords[ei][0]
                    if (g_n < n) & (coords[ei][1] < rows):
                        output_part[ei] = final_acc[ei]
        if cutlass.const_expr(self.mc * self.mm * S > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


def run_config(
    h,
    w,
    y,
    *,
    bm=32,
    bn=64,
    bk=64,
    stages=8,
    split=1,
    n_acc=8,
    promote=False,
    producer_warps=1,
    mm=1,
    mc=1,
    peek_wait=False,
    lag=1,
    balanced=False,
    n_cwg=None,
):
    m, k = map(int, h.shape)
    n, wk = map(int, w.shape)
    if not (16 <= m <= 131072 and m % 16 == 0 and 64 <= k <= 16384 and k % 64 == 0):
        raise ValueError("activation dimensions outside the mlp_down scope")
    if wk != k or not (128 <= n <= 32768 and n % 128 == 0) or tuple(y.shape) != (m, n):
        raise ValueError("weight or output dimensions outside the mlp_down scope")
    if max(m * k, m * n) > 1 << 31:
        raise ValueError("activation or output exceeds the int32 scope")
    if (k + bk - 1) // bk < split:
        split = 1
    n_cwg = bn // 64 if n_cwg is None else int(n_cwg)
    key = (
        bm,
        bn,
        bk,
        stages,
        split,
        n_acc,
        bool(promote),
        producer_warps,
        mm,
        mc,
        bool(peek_wait),
        lag,
        bool(balanced),
        n_cwg,
    )
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(
            PaddedEightRowSwapDirectGemm(*key),
            _fake(BFloat16, 8),
            _fake(BFloat16, 8),
            _fake(Float32, 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    fn(h, w, y)
