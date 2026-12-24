# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup


class RegAWgrad:
    def __init__(
        self,
        m,
        n,
        r,
        xld,
        xoff,
        dld,
        doff,
        bn=128,
        raw_stages=2,
        split_stages=2,
        bm=128,
        bk=64,
        group_m=8,
        single_acc=True,
        promote=128,
        convert_wgs=2,
        packed_high=True,
        splits=1,
    ):
        self.m, self.n, self.r = m, n, r
        self.xld, self.xoff, self.dld, self.doff = xld, xoff, dld, doff
        self.bm, self.bn, self.bk = bm, bn, bk
        self.mw = bm // 64
        self.gm = group_m
        self.single, self.pk, self.cw = single_acc, promote, convert_wgs
        self.packed_high = packed_high
        self.rs, self.ss = raw_stages, split_stages
        self.splits = splits

    @cute.jit
    def __call__(self, x: cute.Tensor, dy: cute.Tensor, out: cute.Tensor, stream):
        a = cute.make_tensor(
            dy.iterator + self.doff, cute.make_layout((self.m, self.r), stride=(1, self.dld))
        )
        b = cute.make_tensor(
            x.iterator + self.xoff, cute.make_layout((self.n, self.r), stride=(1, self.xld))
        )
        raw_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW128, cutlass.Float32
        )
        ra = cute.tile_to_shape(raw_atom, (self.bm, self.bk, self.rs), order=(0, 1, 2))
        rb = cute.make_layout((self.bn, self.bk, self.rs), stride=(1, self.bn, self.bn * self.bk))
        ta, ga = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            cute.slice_(ra, (None, None, 0)),
            (self.bm, self.bk),
        )
        tb, gb = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            b,
            cute.slice_(rb, (None, None, 0)),
            (self.bn, self.bk),
        )
        atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW128, cutlass.BFloat16
        )
        lb = cute.tile_to_shape(atom, (self.bn, self.bk, self.ss), order=(0, 1, 2))
        mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.BFloat16,
                cutlass.Float32,
                (64, self.bn, 16),
                warpgroup.OperandSource.RMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            ),
            atom_layout_mnk=(self.mw, 1, 1),
            permutation_mnk=(
                cute.make_layout((8, 2, self.bm // 16), stride=(2, 1, 16)),
                None,
                None,
            ),
        )
        self.kernel(ta, ga, tb, gb, out, ra, rb, lb, mma).launch(
            grid=(cute.ceil_div(self.m, self.bm) * cute.ceil_div(self.n, self.bn), 1, self.splits),
            block=(128 * (1 + self.cw + self.mw), 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def convert(self, raw: cute.Tensor, hi: cute.Tensor, lo: cute.Tensor, thread: cutlass.Int32):
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        tv = cute.make_tiled_copy_tv(
            atom,
            cute.make_layout((16, 8 * self.cw), stride=(1, 16)),
            cute.make_layout((4, 2), stride=(1, 4)),
        )
        thr = tv.get_slice(thread)
        src = thr.partition_S(raw)
        dsth = thr.partition_D(hi)
        dstl = thr.partition_D(lo)
        for j in cutlass.range_constexpr(cute.size(src, mode=[1])):
            for k in cutlass.range_constexpr(cute.size(src, mode=[2])):
                v = cute.make_rmem_tensor(src[None, j, k].shape, cutlass.Float32)
                h = cute.make_rmem_tensor(dsth[None, j, k].shape, cutlass.BFloat16)
                l = cute.make_rmem_tensor(dstl[None, j, k].shape, cutlass.BFloat16)  # noqa: E741
                cute.copy(atom, src[None, j, k], v)
                value = v.load()
                high = value.to(cutlass.BFloat16)
                if cutlass.const_expr(self.packed_high):
                    packed = high.bitcast(cutlass.Uint32)
                    hf = cute.make_rmem_tensor((cute.size(value.shape),), cutlass.Float32)
                    for pair in cutlass.range_constexpr(cute.size(value.shape) // 2):
                        bits = packed[pair]
                        hf[2 * pair] = (bits << 16).bitcast(cutlass.Float32)
                        hf[2 * pair + 1] = (bits & cutlass.Uint32(0xFFFF0000)).bitcast(
                            cutlass.Float32
                        )
                    low = (value - hf.load().reshape(value.shape)).to(cutlass.BFloat16)
                else:
                    low = (value - high.to(cutlass.Float32)).to(cutlass.BFloat16)
                h.store(high)
                l.store(low)
                cute.autovec_copy(h, dsth[None, j, k])
                cute.autovec_copy(l, dstl[None, j, k])

    @cute.kernel
    def kernel(
        self,
        ta: cute.CopyAtom,
        ga: cute.Tensor,
        tb: cute.CopyAtom,
        gb: cute.Tensor,
        out: cute.Tensor,
        ra: cute.ComposedLayout,
        rb: cute.Layout,
        lb: cute.ComposedLayout,
        mma: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, sid = cute.arch.block_idx()
        units = cute.ceil_div(self.r, 128)
        k_begin = (sid * units // self.splits) * 128
        k_end = cutlass.min(self.r, ((sid + 1) * units // self.splits) * 128)
        k_base = k_begin // self.bk
        tiles_m = cute.ceil_div(self.m, self.bm)
        tiles_n = cute.ceil_div(self.n, self.bn)
        group_id = bid // (self.gm * tiles_n)
        group_size = cutlass.min(self.gm, tiles_m - group_id * self.gm)
        within = bid % (self.gm * tiles_n)
        bi = group_id * self.gm + within % group_size
        bj = within // group_size
        warp = cute.arch.make_warp_uniform(tid // 32)
        smem = utils.SmemAllocator()
        # Express SIMT A accesses in fp32 element coordinates. TMA below sees
        # the byte-swizzled alias matching the descriptor's layout atom.
        a_element_swizzle = cute.make_swizzle(
            ra.inner.num_bits, ra.inner.num_base - 2, ra.inner.num_shift
        )
        a_position_layout = cute.make_composed_layout(a_element_swizzle, 0, ra.outer)
        rawa = smem.allocate_tensor(cutlass.Float32, a_position_layout, 1024)
        rawb = smem.allocate_tensor(cutlass.Float32, rb, 128)
        element_swizzle = cute.make_swizzle(
            lb.inner.num_bits, lb.inner.num_base - 1, lb.inner.num_shift
        )
        position_layout = cute.make_composed_layout(element_swizzle, 0, lb.outer)
        bh = smem.allocate_tensor(cutlass.BFloat16, position_layout, 1024)
        bl = smem.allocate_tensor(cutlass.BFloat16, position_layout, 1024)
        rawbar = smem.allocate_array(cutlass.Int64, self.rs * 2)
        splitbar = smem.allocate_array(cutlass.Int64, self.ss * 2)
        rawpipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=rawbar,
            num_stages=self.rs,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            # Converter plus math warps release each raw stage; DMA is excluded.
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * (self.cw + self.mw)
            ),
            tx_count=(self.bm + self.bn) * self.bk * 4,
            defer_sync=True,
        )
        splitpipe = pipeline.PipelineAsync.create(
            barrier_storage=splitbar,
            num_stages=self.ss,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * self.cw),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * self.mw),
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive()
        pipeline.pipeline_init_wait()
        gatile = cute.local_tile(ga, (self.bm, self.bk), (bi, None))
        gbtile = cute.local_tile(gb, (self.bn, self.bk), (bj, None))
        rawa_tma = cute.make_tensor(cute.recast_ptr(rawa.iterator, ra.inner), ra.outer)
        sa, ag = cpasync.tma_partition(
            ta,
            0,
            cute.make_layout(1),
            cute.group_modes(rawa_tma, 0, 2),
            cute.group_modes(gatile, 0, 2),
        )
        sb, bg = cpasync.tma_partition(
            tb, 0, cute.make_layout(1), cute.group_modes(rawb, 0, 2), cute.group_modes(gbtile, 0, 2)
        )
        nk = cute.ceil_div(k_end - k_begin, 128) * 2
        if warp < 4:
            # This warpgroup only drives the raw TMA ring. Its other warps
            # donate registers but do not participate as raw consumers.
            cute.arch.setmaxregister_decrease(32)
            if warp == 0:
                cpasync.prefetch_descriptor(ta)
                cpasync.prefetch_descriptor(tb)
                rp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.rs)
                for kt in cutlass.range(nk, unroll=1):
                    rawpipe.producer_acquire(rp)
                    cute.copy(
                        ta,
                        ag[None, k_base + kt],
                        sa[None, rp.index],
                        tma_bar_ptr=rawpipe.producer_get_barrier(rp),
                    )
                    cute.copy(
                        tb,
                        bg[None, k_base + kt],
                        sb[None, rp.index],
                        tma_bar_ptr=rawpipe.producer_get_barrier(rp),
                    )
                    rp.advance()
                rawpipe.producer_tail(rp)
        elif warp < 4 * (1 + self.cw):
            cute.arch.setmaxregister_decrease(32)
            rc = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.rs)
            sp = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ss)
            convert_tid = tid - 128
            for kt in cutlass.range(nk, unroll=1):
                rawpipe.consumer_wait(rc)
                splitpipe.producer_acquire(sp)
                self.convert(
                    rawb[None, None, rc.index],
                    bh[None, None, sp.index],
                    bl[None, None, sp.index],
                    convert_tid,
                )
                cute.arch.fence_view_async_shared()
                splitpipe.producer_commit(sp)
                sp.advance()
                rawpipe.consumer_release(rc)
                rc.advance()
            splitpipe.producer_tail(sp)
        else:
            cute.arch.setmaxregister_increase(192)
            local_tid = tid - 128 * (1 + self.cw)
            smma = mma.get_slice((local_tid // 128) * 128)
            asrc = mma.get_slice(local_tid).partition_A(rawa)
            ashape = mma.partition_shape_A((self.bm, self.bk))
            fah = mma.make_fragment_A(ashape)
            fal = mma.make_fragment_A(ashape)
            bh_mma = cute.make_tensor(cute.recast_ptr(bh.iterator, lb.inner), lb.outer)
            bl_mma = cute.make_tensor(cute.recast_ptr(bl.iterator, lb.inner), lb.outer)
            fbh = mma.make_fragment_B(smma.partition_B(bh_mma))
            fbl = mma.make_fragment_B(smma.partition_B(bl_mma))
            coords = mma.get_slice(local_tid).partition_C(
                cute.make_identity_tensor((self.bm, self.bn))
            )
            total = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
            total.fill(0)
            # One fresh K128 partial in a static two-K64-stage macro.
            for macro in cutlass.range(nk // 2, unroll=1):
                partial = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
                for step in cutlass.range_constexpr(2):
                    kt = macro * 2 + step
                    ac = pipeline.PipelineState(
                        self.rs,
                        cutlass.Int32(kt),
                        cutlass.Int32(kt % self.rs),
                        cutlass.Int32((kt // self.rs) % 2),
                    )
                    sc = pipeline.PipelineState(
                        self.ss,
                        cutlass.Int32(kt),
                        cutlass.Int32(kt % self.ss),
                        cutlass.Int32((kt // self.ss) % 2),
                    )
                    rawpipe.consumer_wait(ac)
                    for kk in cutlass.range_constexpr(self.bk // 16):
                        av = cute.make_rmem_tensor_like(
                            asrc[None, None, kk, ac.index], cutlass.Float32
                        )
                        cute.autovec_copy(asrc[None, None, kk, ac.index], av)
                        value = av.load()
                        high = value.to(cutlass.BFloat16)
                        packed = high.bitcast(cutlass.Uint32)
                        hf = cute.make_rmem_tensor((cute.size(value.shape),), cutlass.Float32)
                        for pair in cutlass.range_constexpr(cute.size(value.shape) // 2):
                            bits = packed[pair]
                            hf[2 * pair] = (bits << 16).bitcast(cutlass.Float32)
                            hf[2 * pair + 1] = (bits & cutlass.Uint32(0xFFFF0000)).bitcast(
                                cutlass.Float32
                            )
                        low = (value - hf.load().reshape(value.shape)).to(cutlass.BFloat16)
                        fah[None, None, kk].store(high)
                        fal[None, None, kk].store(low)
                    cute.arch.fence_view_async_shared()
                    rawpipe.consumer_release(ac)
                    splitpipe.consumer_wait(sc)
                    warpgroup.fence()
                    for kk in cutlass.range_constexpr(self.bk // 16):
                        if cutlass.const_expr(kk == 0):
                            mma.set(warpgroup.Field.ACCUMULATE, step != 0)
                        cute.gemm(
                            mma,
                            partial,
                            fah[None, None, kk],
                            fbl[None, None, kk, sc.index],
                            partial,
                        )
                        mma.set(warpgroup.Field.ACCUMULATE, True)
                        cute.gemm(
                            mma,
                            partial,
                            fal[None, None, kk],
                            fbh[None, None, kk, sc.index],
                            partial,
                        )
                    for kk in cutlass.range_constexpr(self.bk // 16):
                        cute.gemm(
                            mma,
                            partial,
                            fah[None, None, kk],
                            fbh[None, None, kk, sc.index],
                            partial,
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    splitpipe.consumer_release(sc)
                total.store(total.load() + partial.load())
            out_base = cutlass.Int64(sid) * cutlass.Int64(self.m) * cutlass.Int64(self.n)
            for pair in cutlass.range_constexpr(cute.size(total) // 2):
                ci, cj = coords[2 * pair]
                oi = bi * self.bm + ci
                oj = bj * self.bn + cj
                if oi < self.m and oj < self.n:
                    offset = (
                        out_base + cutlass.Int64(oi) * cutlass.Int64(self.n) + cutlass.Int64(oj)
                    )
                    ptr = cute.make_ptr(
                        cutlass.Float32,
                        out.iterator.toint() + offset * 4,
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    )
                    value = cute.make_rmem_tensor(2, cutlass.Float32)
                    value[0] = total[2 * pair]
                    value[1] = total[2 * pair + 1]
                    cute.make_tensor(ptr, cute.make_layout(2)).store(value.load())
