# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch Hopper BF16 GEMM with static two-chain K loops and multicast loads."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from down_validate import _validate_gemm_inputs, _validate_matrix

_CACHE = {}


def _fake(dtype, div):
    return cute.runtime.make_fake_tensor(
        dtype,
        (cute.sym_int(), cute.sym_int()),
        stride=(cute.sym_int64(divisibility=div), 1),
        assumed_align=16,
    )


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


class StaticMulticastGemm:
    def __init__(
        self,
        bm=64,
        bn=64,
        stages=6,
        split=1,
        n_acc=1,
        swap_grid=False,
        bk=64,
        promote=False,
        register_rebalance=False,
        n_cwg=None,
        mm=1,
        mc=1,
    ):
        if bm not in (64, 128, 192, 256):
            raise ValueError("BM must be a multiple of 64 between 64 and 256")
        if bn < 16 or bn > 256 or bn % 16:
            raise ValueError("BN must be a multiple of 16 between 16 and 256")
        if split < 1 or split > 8 or n_acc < 1 or n_acc > 8:
            raise ValueError("split and n_acc must each be between 1 and 8")
        if bk not in (64, 128):
            raise ValueError("BK must be 64 or 128")
        if stages < 2 or stages > 16:
            raise ValueError("stages must be between 2 and 16")
        if mm not in (1, 2, 4, 8) or mc not in (1, 2, 4, 8) or mm * mc * split > 8:
            raise ValueError(
                "multicast dimensions must be powers of two and cluster size at most eight"
            )
        if swap_grid and mm * mc > 1:
            raise ValueError("multicast requires the M-major physical cluster grid")
        self.mm, self.mc = mm, mc
        self.n_cwg = bm // 64 if n_cwg is None else int(n_cwg)
        if self.n_cwg < 1 or self.n_cwg > 4 or bm % (64 * self.n_cwg):
            raise ValueError("consumer warpgroup count must divide BM/64")
        live_acc = 3 if promote else n_acc
        fragment_regs = bm * bn // (128 * self.n_cwg)
        if live_acc * fragment_regs > 224:
            raise ValueError("too many independent accumulator registers")
        self.bm, self.bn, self.bk = bm, bn, bk
        self.stages, self.split, self.n_acc = stages, split, n_acc
        self.swap_grid = bool(swap_grid)
        self.promote = bool(promote)
        self.threads = 128 * (1 + self.n_cwg)
        self.register_rebalance = bool(register_rebalance)
        self.load_registers, self.mma_registers = 0, 0
        if self.register_rebalance:
            pairs = {2: (40, 232), 3: (32, 160), 4: (32, 112)}
            if self.n_cwg not in pairs:
                raise ValueError("register redistribution needs at least two consumer warpgroups")
            self.load_registers, self.mma_registers = pairs[self.n_cwg]
            initial_registers = (65536 // self.threads) // 8 * 8
            register_pool = initial_registers * (1 + self.n_cwg)
            if self.load_registers + self.n_cwg * self.mma_registers > register_pool:
                raise ValueError("register redistribution exceeds the launched CTA pool")
            if not self.load_registers <= initial_registers <= self.mma_registers:
                raise ValueError("invalid register decrease/increase direction")
        self.ldc = bn + 8
        self.rmax = (bm + split - 1) // split
        self.rsize = split * self.rmax * self.ldc if split > 1 else 4
        ring_bytes = stages * (bm + bn) * bk * 2
        if ring_bytes < bm * self.ldc * 4:
            raise ValueError("pipeline storage is too small for the aliased C tile")
        if ring_bytes + self.rsize * 4 + 2048 > 227 * 1024:
            raise ValueError("configuration exceeds Hopper per-CTA shared memory")

    @cute.jit
    def __call__(self, mA, mB, mY, stream: cuda.CUstream):
        bm, bn, bk = self.bm, self.bn, self.bk
        a_layout = utils.LayoutEnum.from_tensor(mA)
        b_layout = utils.LayoutEnum.from_tensor(mB)
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            a_layout.sm90_mma_major_mode(),
            b_layout.sm90_mma_major_mode(),
            Float32,
            (self.n_cwg, 1, 1),
            tiler_mn=(64, bn),
        )
        tile_mnk = (bm, bn, bk)
        a_staged = sm90_utils.make_smem_layout_a(a_layout, tile_mnk, BFloat16, self.stages)
        b_staged = sm90_utils.make_smem_layout_b(b_layout, tile_mnk, BFloat16, self.stages)
        a_one = cute.slice_(a_staged, (None, None, 0))
        b_one = cute.slice_(b_staged, (None, None, 0))
        op = cpasync.CopyBulkTensorTileG2SOp()
        if cutlass.const_expr(self.mc > 1):
            tma_a, tA = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                mA,
                a_one,
                (bm, bk),
                num_multicast=self.mc,
            )
        else:
            tma_a, tA = cpasync.make_tiled_tma_atom(op, mA, a_one, (bm, bk))
        if cutlass.const_expr(self.mm > 1):
            tma_b, tB = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                mB,
                b_one,
                (bn, bk),
                num_multicast=self.mm,
            )
        else:
            tma_b, tB = cpasync.make_tiled_tma_atom(op, mB, b_one, (bn, bk))

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 1]
            sR: cute.struct.Align[cute.struct.MemRange[Float32, self.rsize], 128]
            sA: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(a_staged)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(b_staged)], 1024]

        self.shared_storage = SharedStorage
        m, n = mA.shape[0], mB.shape[0]
        mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
        mt = ((mt + self.mm - 1) // self.mm) * self.mm
        nt = ((nt + self.mc - 1) // self.mc) * self.mc
        grid = [nt, mt, self.split] if self.swap_grid else [mt, nt, self.split]
        if cutlass.const_expr(self.register_rebalance):
            self.kernel(tma_a, tA, tma_b, tB, mY, m, n, tiled_mma, a_staged, b_staged).launch(
                grid=grid,
                block=[self.threads, 1, 1],
                cluster=[self.mm, self.mc, self.split]
                if self.mm * self.mc * self.split > 1
                else None,
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=False,
                preferred_smem_carveout=100,
            )
        else:
            self.kernel(tma_a, tA, tma_b, tB, mY, m, n, tiled_mma, a_staged, b_staged).launch(
                grid=grid,
                block=[self.threads, 1, 1],
                cluster=[self.mm, self.mc, self.split]
                if self.mm * self.mc * self.split > 1
                else None,
                stream=stream,
                use_pdl=False,
                preferred_smem_carveout=100,
            )

    @cute.kernel
    def kernel(
        self,
        tma_a,
        tA,
        tma_b,
        tB,
        mY,
        m: Int32,
        n: Int32,
        tiled_mma: cute.TiledMma,
        a_staged: cute.ComposedLayout,
        b_staged: cute.ComposedLayout,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.split
        mm, mc = self.mm, self.mc
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, by, kz = cute.arch.block_idx()
        if cutlass.const_expr(self.swap_grid):
            m_tile, n_tile = by, bx
        else:
            m_tile, n_tile = bx, by

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        a_one = cute.slice_(a_staged, (None, None, 0))
        b_one = cute.slice_(b_staged, (None, None, 0))
        cta_layout_mnk = cute.make_layout((mm, mc, S))
        cluster_coord = cta_layout_mnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        a_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord, mode=1) if mc > 1 else 0
        )
        b_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord, mode=0) if mm > 1 else 0
        )
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, self.n_cwg * 4),
            tx_count=cute.size_in_bytes(BFloat16, a_one) + cute.size_in_bytes(BFloat16, b_one),
            cta_layout_vmnk=cute.make_layout((1, mm, mc, S)),
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        rows_per = self.rmax
        r_lo = (kz * bm) // S
        rows_me = ((kz + 1) * bm) // S - r_lo
        rbar = storage.rbar.data_ptr()
        sR = cute.make_tensor(
            storage.sR.data_ptr(), cute.make_layout((S * rows_per, bn), stride=(self.ldc, 1))
        )
        if cutlass.const_expr(S > 1):
            if tidx == 0:
                cute.arch.mbarrier_init(rbar, 1)
                cute.arch.mbarrier_init_fence()
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, (S - 1) * rows_me * bn * 4)
        pipeline_init_arrive(cluster_shape_mn=(mm, S * mc), is_relaxed=True)

        sA = storage.sA.get_tensor(a_staged.outer, swizzle=a_staged.inner)
        sB = storage.sB.get_tensor(b_staged.outer, swizzle=b_staged.inner)
        sC = cute.make_tensor(
            cute.recast_ptr(storage.sA.data_ptr(), dtype=Float32),
            cute.make_layout((bm, bn), stride=(self.ldc, 1)),
        )
        gA = cute.local_tile(tA, (bm, bk), (m_tile, None))
        gB = cute.local_tile(tB, (bn, bk), (n_tile, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a,
            cluster_coord[1],
            cute.make_layout(mc),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            cluster_coord[0],
            cute.make_layout(mm),
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        kt_total = cute.size(gA, mode=[2])
        k_begin = (kz * kt_total) // S
        k_end = ((kz + 1) * kt_total) // S
        nk = k_end - k_begin
        pipeline_init_wait(cluster_shape_mn=(mm, S * mc))

        wg = cute.arch.make_warp_uniform(tidx // 128)
        if wg == 0:
            if cutlass.const_expr(self.register_rebalance):
                cute.arch.setmaxregister_decrease(self.load_registers)
            if warp_idx == 0:
                st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
                for i in cutlass.range(nk, unroll=1):
                    mainloop.producer_acquire(st, cutlass.Boolean(i < self.stages))
                    bar = mainloop.producer_get_barrier(st)
                    cute.copy(
                        tma_a,
                        tAgA[(None, k_begin + i)],
                        tAsA[(None, st.index)],
                        tma_bar_ptr=bar,
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, k_begin + i)],
                        tBsB[(None, st.index)],
                        tma_bar_ptr=bar,
                        mcast_mask=b_mcast_mask,
                    )
                    st.advance()
                mainloop.producer_tail(st)
        else:
            if cutlass.const_expr(self.register_rebalance):
                cute.arch.setmaxregister_increase(self.mma_registers)
            ctid = tidx - 128
            thr_wg = tiled_mma.get_slice((wg - 1) * 128)
            tCrA = tiled_mma.make_fragment_A(thr_wg.partition_A(sA))
            tCrB = tiled_mma.make_fragment_B(thr_wg.partition_B(sB))
            cC = cute.make_identity_tensor((bm, bn))
            rd = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            rl = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
            if cutlass.const_expr(self.promote):
                running_sum = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
                running_sum.fill(0.0)
                partials = []
                for j in cutlass.range_constexpr(2):
                    part = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
                    partials.append(part)
                warpgroup.fence()
                for i in cutlass.range(nk, unroll=1):
                    mainloop.consumer_wait(rd)
                    for j in cutlass.range_constexpr(2):
                        if i % 2 == j:
                            for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                                cute.gemm(
                                    tiled_mma,
                                    partials[j],
                                    tCrA[(None, None, kb, rd.index)],
                                    tCrB[(None, None, kb, rd.index)],
                                    partials[j],
                                )
                    warpgroup.commit_group()
                    if i > 0:
                        warpgroup.wait_group(1)
                        for j in cutlass.range_constexpr(2):
                            if (i - 1) % 2 == j:
                                running_sum.store(running_sum.load() + partials[j].load())
                        mainloop.consumer_release(rl)
                        rl.advance()
                        warpgroup.fence()
                    rd.advance()
                warpgroup.wait_group(0)
                if nk > 0:
                    for j in cutlass.range_constexpr(2):
                        if (nk - 1) % 2 == j:
                            running_sum.store(running_sum.load() + partials[j].load())
                    mainloop.consumer_release(rl)
                final_acc = running_sum
            elif cutlass.const_expr(self.n_acc == 2):
                acc0 = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
                acc1 = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
                first_count = (nk + 1) // 2
                mainloop.consumer_wait(rd)
                warpgroup.fence()
                for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        tiled_mma,
                        acc0,
                        tCrA[(None, None, kb, rd.index)],
                        tCrB[(None, None, kb, rd.index)],
                        acc0,
                    )
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.commit_group()
                rd.advance()
                for i in cutlass.range(1, first_count, unroll=1):
                    mainloop.consumer_wait(rd)
                    cute.gemm(
                        tiled_mma,
                        acc0,
                        tCrA[(None, None, None, rd.index)],
                        tCrB[(None, None, None, rd.index)],
                        acc0,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    mainloop.consumer_release(rl)
                    rl.advance()
                    rd.advance()
                if nk > 1:
                    mainloop.consumer_wait(rd)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, kb != 0)
                        cute.gemm(
                            tiled_mma,
                            acc1,
                            tCrA[(None, None, kb, rd.index)],
                            tCrB[(None, None, kb, rd.index)],
                            acc1,
                        )
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    mainloop.consumer_release(rl)
                    rl.advance()
                    rd.advance()
                    for i in cutlass.range(first_count + 1, nk, unroll=1):
                        mainloop.consumer_wait(rd)
                        cute.gemm(
                            tiled_mma,
                            acc1,
                            tCrA[(None, None, None, rd.index)],
                            tCrB[(None, None, None, rd.index)],
                            acc1,
                        )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        mainloop.consumer_release(rl)
                        rl.advance()
                        rd.advance()
                warpgroup.wait_group(0)
                mainloop.consumer_release(rl)
                if nk > 1:
                    acc0.store(acc0.load() + acc1.load())
                final_acc = acc0
            else:
                accumulators = []
                for j in cutlass.range_constexpr(self.n_acc):
                    acc = cute.make_rmem_tensor(thr_wg.partition_C(cC).shape, Float32)
                    acc.fill(0.0)
                    accumulators.append(acc)
                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                warpgroup.fence()
                for i in cutlass.range(nk, unroll=1):
                    mainloop.consumer_wait(rd)
                    if cutlass.const_expr(self.n_acc == 1):
                        cute.gemm(
                            tiled_mma,
                            accumulators[0],
                            tCrA[(None, None, None, rd.index)],
                            tCrB[(None, None, None, rd.index)],
                            accumulators[0],
                        )
                    else:
                        for j in cutlass.range_constexpr(self.n_acc):
                            if (i >= (j * nk) // self.n_acc) & (i < ((j + 1) * nk) // self.n_acc):
                                cute.gemm(
                                    tiled_mma,
                                    accumulators[j],
                                    tCrA[(None, None, None, rd.index)],
                                    tCrB[(None, None, None, rd.index)],
                                    accumulators[j],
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
                    accumulators[0].store(accumulators[0].load() + accumulators[j].load())
                final_acc = accumulators[0]
            if cutlass.const_expr(self.n_cwg > 1):
                cute.arch.barrier(barrier_id=1, number_of_threads=self.n_cwg * 128)
            cute.autovec_copy(final_acc, tiled_mma.get_slice(ctid).partition_C(sC))
        cute.arch.barrier()

        if cutlass.const_expr(S > 1):
            dsm = cute.make_copy_atom(cpasync.CopyDsmemStoreOp(), Float32, num_bits_per_copy=128)
            bn4 = bn // 4
            for d in cutlass.range_constexpr(1, S):
                owner = (kz + d) % S
                o_lo = (owner * bm) // S
                o_rows = ((owner + 1) * bm) // S - o_lo
                peer = cluster_coord[0] + mm * (cluster_coord[1] + mc * owner)
                rR = cute.make_tensor(
                    cute.arch.map_dsmem_ptr(sR.iterator, peer),
                    cute.make_layout((4, self.rsize // 4), stride=(1, 4)),
                )
                pbar = cute.arch.map_dsmem_ptr(rbar, peer)
                for it in cutlass.range_constexpr(
                    (rows_per * bn4 + self.threads - 1) // self.threads
                ):
                    ci = it * self.threads + tidx
                    r, c4 = ci // bn4, ci % bn4
                    if r < o_rows:
                        v4 = cute.make_rmem_tensor((4,), Float32)
                        v4.store(cute.local_tile(sC[(o_lo + r, None)], (4,), (c4,)).load())
                        cute.copy(
                            dsm,
                            v4,
                            rR[(None, (kz * rows_per + r) * (self.ldc // 4) + c4)],
                            mbar_ptr=pbar,
                        )
            cute.arch.fence_acq_rel_cta()
            cute.arch.mbarrier_wait(rbar, 0)
            cute.arch.cluster_arrive_relaxed()

        tpr = bn // 4
        rows_conc = self.threads // tpr
        lr, lc = tidx // tpr, tidx % tpr
        for it in cutlass.range_constexpr((rows_per + rows_conc - 1) // rows_conc):
            rr = it * rows_conc + lr
            grow = m_tile * bm + r_lo + rr
            valid = (rr < rows_me) & (tidx < rows_conc * tpr)
            if valid & (grow < m) & (n_tile * bn + lc * 4 < n):
                value = cute.make_rmem_tensor((1, 4), Float32)
                value.fill(0.0)
                for s in cutlass.range_constexpr(S):
                    if cutlass.const_expr(S == 1):
                        value.store(
                            value.load() + cute.local_tile(sC, (1, 4), (r_lo + rr, lc)).load()
                        )
                    else:
                        if s == kz:
                            value.store(
                                value.load() + cute.local_tile(sC, (1, 4), (r_lo + rr, lc)).load()
                            )
                        else:
                            recv = cute.make_tensor(
                                sR.iterator + s * rows_per * self.ldc,
                                cute.make_layout((rows_per, bn), stride=(self.ldc, 1)),
                            )
                            value.store(
                                value.load() + cute.local_tile(recv, (1, 4), (rr, lc)).load()
                            )
                cute.local_tile(mY, (1, 4), (grow, n_tile * (bn // 4) + lc)).store(value.load())
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_wait()
        elif cutlass.const_expr(mm * mc > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


def run_config(
    h,
    w,
    y,
    *,
    bm=64,
    bn=64,
    bk=64,
    stages=6,
    split=1,
    n_acc=1,
    swap_grid=False,
    promote=False,
    register_rebalance=False,
    n_cwg=None,
    mm=1,
    mc=1,
):
    """Explicit candidate configuration; all shapes stay runtime values."""
    m, n, k = _validate_gemm_inputs(h, w)
    _validate_matrix(y, m, n, "down output")
    if (k + bk - 1) // bk < split:
        split = 1
    n_cwg = bm // 64 if n_cwg is None else int(n_cwg)
    key = (
        bm,
        bn,
        stages,
        split,
        n_acc,
        bool(swap_grid),
        bk,
        bool(promote),
        bool(register_rebalance),
        n_cwg,
        mm,
        mc,
    )
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(
            StaticMulticastGemm(*key),
            _fake(BFloat16, 8),
            _fake(BFloat16, 8),
            _fake(Float32, 4),
            _stream(),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    fn(h, w, y)
