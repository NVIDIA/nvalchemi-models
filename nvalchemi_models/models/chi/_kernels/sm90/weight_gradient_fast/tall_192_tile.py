# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup


class Tall192Wgrad:
    """x3s weight gradient on a 192 (M) x 128 (N) x 64 (K) CTA tile.

    Three math warp groups (64 rows of M each) share one converted B tile, so the smem traffic
    of the B split and of the fp32 B staging is spread over 1.5x more MMA work than with a
    128-row tile.  To fit three math groups in the register file, every k-tile runs two
    zero-initialised m64n64 wgmma chains per group (the two N halves) into one 32-register
    partial, each promoted into its half of the fp32 total right after it drains.
    WG0 = B converter (its warp 0 also issues the TMA loads), WG1-3 = math.
    """

    def __init__(
        self,
        m,
        n,
        r,
        xld,
        xoff,
        dld,
        doff,
        raw_stages=2,
        split_stages=2,
        group_m=8,
        splits=1,
        regs=(64, 144),
        cbatch=4,
        full_tiles=0,
        tail_split=1,
        trans=False,
    ):
        self.m, self.n, self.r = m, n, r
        self.xld, self.xoff, self.dld, self.doff = xld, xoff, dld, doff
        self.bm, self.bn, self.bk = 192, 128, 64
        self.mw = 3
        self.rs, self.ss = raw_stages, split_stages
        self.gm = group_m
        self.splits = splits
        self.regs = regs
        self.cbatch = cbatch
        # tiles [0, full_tiles) run whole; each later (last partial wave) tile is cut into
        # tail_split K ranges whose partials go to the workspace for a fixed-order reduce
        self.full_tiles = full_tiles
        self.tail_split = tail_split
        # trans: this instance computes dW^T (its M is dW's N); results are stored transposed
        self.trans = trans
        # natural orientation with M % 32 == 0: one rank-3 TMA box (32 x bk x bm/32) loads
        # the six 32-row raw-A panels of a stage in a single transfer
        self.rank3_a = m % 32 == 0 and not trans

    @cute.jit
    def __call__(self, x: cute.Tensor, dy: cute.Tensor, out: cute.Tensor, ws: cute.Tensor, stream):
        if cutlass.const_expr(self.rank3_a):
            a = cute.make_tensor(
                dy.iterator + self.doff,
                cute.make_layout((32, self.r, self.m // 32), stride=(1, self.dld, 32)),
            )
        else:
            a = cute.make_tensor(
                dy.iterator + self.doff, cute.make_layout((self.m, self.r), stride=(1, self.dld))
            )
        b = cute.make_tensor(
            x.iterator + self.xoff, cute.make_layout((self.n, self.r), stride=(1, self.xld))
        )
        raw_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW128, cutlass.Float32
        )
        ra = cute.tile_to_shape(raw_atom, (self.bm, self.bk, self.rs), order=(1, 0, 2))
        rb = cute.make_layout((self.bn, self.bk, self.rs), stride=(1, self.bn, self.bn * self.bk))
        if cutlass.const_expr(self.rank3_a):
            # same bytes as ra: mi + 32 * k + 32 * bk * panel + bm * bk * stage
            rat = cute.make_composed_layout(
                ra.inner,
                0,
                cute.make_layout(
                    (32, self.bk, self.bm // 32, self.rs),
                    stride=(1, 32, 32 * self.bk, self.bm * self.bk),
                ),
            )
            ta, ga = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                a,
                cute.slice_(rat, (None, None, None, 0)),
                (32, self.bk, self.bm // 32),
            )
        else:
            ra1 = cute.tile_to_shape(raw_atom, (self.bm, self.bk), order=(1, 0))
            ta, ga = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), a, ra1, (self.bm, self.bk)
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
                (64, 64, 16),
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
        tiles = cute.ceil_div(self.m, self.bm) * cute.ceil_div(self.n, self.bn)
        if cutlass.const_expr(self.tail_split > 1):
            tiles = self.full_tiles + (tiles - self.full_tiles) * self.tail_split
        self.kernel(ta, ga, tb, gb, out, ws, ra, rb, lb, mma).launch(
            grid=(tiles, 1, self.splits),
            block=(128 * (1 + self.mw), 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def convert(
        self,
        raw: cute.Tensor,
        hi: cute.Tensor,
        lo: cute.Tensor,
        thread: cutlass.Int32,
        pref: cute.Tensor,
        half: cutlass.Constexpr = -1,
    ):
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        tv = cute.make_tiled_copy_tv(
            atom, cute.make_layout((16, 8), stride=(1, 16)), cute.make_layout((4, 2), stride=(1, 4))
        )
        thr = tv.get_slice(thread)
        src = thr.partition_S(raw)
        dsth = thr.partition_D(hi)
        dstl = thr.partition_D(lo)
        nj = cute.size(src, mode=[1])
        nk = cute.size(src, mode=[2])
        # mode 1 of the partition walks the two 64-column N halves
        idx = [(j, k) for j in range(nj) for k in range(nk) if half < 0 or j == half]
        batch = self.cbatch
        for b0 in cutlass.range_constexpr(0, len(idx), batch):
            vals = []
            for q in cutlass.range_constexpr(batch):
                j, k = idx[b0 + q]
                v = cute.make_rmem_tensor(src[None, j, k].shape, cutlass.Float32)
                if cutlass.const_expr(half == 1 and q < 2 and b0 == 0):
                    v.store(pref[None, q].load().reshape(v.shape))
                else:
                    cute.copy(atom, src[None, j, k], v)
                vals.append(v)
            for q in cutlass.range_constexpr(batch):
                if cutlass.const_expr(half == 0 and b0 == 0 and q == 2):
                    # First two source vectors have been consumed, so these loads do
                    # not increase the original32-value peak raw-data footprint.
                    cute.autovec_copy(cute.flatten(src[None, 1, 0]), pref[None, 0])
                    cute.autovec_copy(cute.flatten(src[None, 1, 1]), pref[None, 1])
                j, k = idx[b0 + q]
                value = vals[q].load()
                h = cute.make_rmem_tensor(dsth[None, j, k].shape, cutlass.BFloat16)
                l = cute.make_rmem_tensor(dstl[None, j, k].shape, cutlass.BFloat16)  # noqa: E741
                high = value.to(cutlass.BFloat16)
                packed = high.bitcast(cutlass.Uint32)
                hf = cute.make_rmem_tensor((cute.size(value.shape),), cutlass.Float32)
                for pair in cutlass.range_constexpr(cute.size(value.shape) // 2):
                    bits = packed[pair]
                    hf[2 * pair] = (bits << 16).bitcast(cutlass.Float32)
                    hf[2 * pair + 1] = (bits & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)
                low = (value - hf.load().reshape(value.shape)).to(cutlass.BFloat16)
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
        ws: cute.Tensor,
        ra: cute.ComposedLayout,
        rb: cute.Layout,
        lb: cute.ComposedLayout,
        mma: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, sid = cute.arch.block_idx()
        units = cute.ceil_div(self.r, 128)
        tile = bid
        kpart = sid
        nparts = cutlass.Int32(self.splits)
        if cutlass.const_expr(self.tail_split > 1):
            if bid >= self.full_tiles:
                q = bid - self.full_tiles
                tile = self.full_tiles + q // self.tail_split
                kpart = q % self.tail_split
                nparts = cutlass.Int32(self.tail_split)
        k_begin = (kpart * units // nparts) * 128
        k_end = cutlass.min(self.r, ((kpart + 1) * units // nparts) * 128)
        k_base = k_begin // self.bk
        nk = cute.ceil_div(k_end - k_begin, self.bk)
        tiles_m = cute.ceil_div(self.m, self.bm)
        tiles_n = cute.ceil_div(self.n, self.bn)
        group_id = tile // (self.gm * tiles_n)
        group_size = cutlass.min(self.gm, tiles_m - group_id * self.gm)
        within = tile % (self.gm * tiles_n)
        bi = group_id * self.gm + within % group_size
        bj = within // group_size
        warp = cute.arch.make_warp_uniform(tid // 32)
        smem = utils.SmemAllocator()
        a_element_swizzle = cute.make_swizzle(
            ra.inner.num_bits, ra.inner.num_base - 2, ra.inner.num_shift
        )
        rawa = smem.allocate_tensor(
            cutlass.Float32, cute.make_composed_layout(a_element_swizzle, 0, ra.outer), 1024
        )
        rawb = smem.allocate_tensor(cutlass.Float32, rb, 128)
        element_swizzle = cute.make_swizzle(
            lb.inner.num_bits, lb.inner.num_base - 1, lb.inner.num_shift
        )
        position_layout = cute.make_composed_layout(element_swizzle, 0, lb.outer)
        bh = smem.allocate_tensor(cutlass.BFloat16, position_layout, 1024)
        bl = smem.allocate_tensor(cutlass.BFloat16, position_layout, 1024)
        rawbar = smem.allocate_array(cutlass.Int64, self.rs * 2)
        splitbar0 = smem.allocate_array(cutlass.Int64, self.ss * 2)
        splitbar1 = smem.allocate_array(cutlass.Int64, self.ss * 2)
        rawpipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=rawbar,
            num_stages=self.rs,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4 * (1 + self.mw)),
            tx_count=(self.bm + self.bn) * self.bk * 4,
            defer_sync=True,
        )
        # The split B ring is tracked per 64-column N half: the math groups free a half as
        # soon as its chain drains, so the converter can refill it half a k-tile earlier.
        splitpipe0 = pipeline.PipelineAsync.create(
            barrier_storage=splitbar0,
            num_stages=self.ss,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * self.mw),
            defer_sync=True,
        )
        splitpipe1 = pipeline.PipelineAsync.create(
            barrier_storage=splitbar1,
            num_stages=self.ss,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128 * self.mw),
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive()
        pipeline.pipeline_init_wait()
        if cutlass.const_expr(self.rank3_a):
            gatile = cute.local_tile(ga, (32, self.bk, self.bm // 32), (0, None, bi))
            rat = cute.make_layout(
                (32, self.bk, self.bm // 32, self.rs),
                stride=(1, 32, 32 * self.bk, self.bm * self.bk),
            )
            rawa_tma = cute.make_tensor(cute.recast_ptr(rawa.iterator, ra.inner), rat)
            sa, ag = cpasync.tma_partition(
                ta,
                0,
                cute.make_layout(1),
                cute.group_modes(rawa_tma, 0, 3),
                cute.group_modes(gatile, 0, 3),
            )
        else:
            gatile = cute.local_tile(ga, (self.bm, self.bk), (bi, None))
            rawa_tma = cute.make_tensor(cute.recast_ptr(rawa.iterator, ra.inner), ra.outer)
            sa, ag = cpasync.tma_partition(
                ta,
                0,
                cute.make_layout(1),
                cute.group_modes(rawa_tma, 0, 2),
                cute.group_modes(gatile, 0, 2),
            )
        gbtile = cute.local_tile(gb, (self.bn, self.bk), (bj, None))
        sb, bg = cpasync.tma_partition(
            tb, 0, cute.make_layout(1), cute.group_modes(rawb, 0, 2), cute.group_modes(gbtile, 0, 2)
        )
        if warp < 4:
            cute.arch.setmaxregister_decrease(self.regs[0])
            if warp == 0:
                cpasync.prefetch_descriptor(ta)
                cpasync.prefetch_descriptor(tb)
                # prologue: fill raw stages 0 .. rs-2
                for p in cutlass.range_constexpr(self.rs - 1):
                    if p < nk:
                        rp = pipeline.PipelineState(self.rs, p, p, 1)
                        rawpipe.producer_acquire(rp)
                        cute.copy(
                            ta,
                            ag[None, k_base + p],
                            sa[None, p],
                            tma_bar_ptr=rawpipe.producer_get_barrier(rp),
                        )
                        cute.copy(
                            tb,
                            bg[None, k_base + p],
                            sb[None, p],
                            tma_bar_ptr=rawpipe.producer_get_barrier(rp),
                        )
            for kt in cutlass.range(nk, unroll=1):
                if warp == (kt & 3):
                    # Rotate TMA duty while prefetching half1 first16 raw FP32 values.
                    # producer duty: tile kt + rs - 1 into the stage released by tile kt - 1
                    pt = kt + self.rs - 1
                    if pt < nk:
                        rp = pipeline.PipelineState(
                            self.rs, pt, pt % self.rs, ((pt // self.rs) & 1) ^ 1
                        )
                        rawpipe.producer_acquire(rp)
                        cute.copy(
                            ta,
                            ag[None, k_base + pt],
                            sa[None, rp.index],
                            tma_bar_ptr=rawpipe.producer_get_barrier(rp),
                        )
                        cute.copy(
                            tb,
                            bg[None, k_base + pt],
                            sb[None, rp.index],
                            tma_bar_ptr=rawpipe.producer_get_barrier(rp),
                        )
                rc = pipeline.PipelineState(self.rs, kt, kt % self.rs, (kt // self.rs) & 1)
                sp = pipeline.PipelineState(self.ss, kt, kt % self.ss, ((kt // self.ss) & 1) ^ 1)
                rawpipe.consumer_wait(rc)
                pref = cute.make_rmem_tensor((8, 2), cutlass.Float32)
                for h in cutlass.range_constexpr(2):
                    splitpipe = splitpipe0 if h == 0 else splitpipe1
                    splitpipe.producer_acquire(sp)
                    self.convert(
                        rawb[None, None, rc.index],
                        bh[None, None, sp.index],
                        bl[None, None, sp.index],
                        tid,
                        pref,
                        h,
                    )
                    cute.arch.fence_view_async_shared()
                    splitpipe.producer_commit(sp)
                rawpipe.consumer_release(rc)
        else:
            cute.arch.setmaxregister_increase(self.regs[1])
            local_tid = tid - 128
            wg = local_tid // 128
            smma = mma.get_slice(wg * 128)
            asrc = mma.get_slice(local_tid).partition_A(rawa)
            ashape = mma.partition_shape_A((self.bm, self.bk))
            fah = mma.make_fragment_A(ashape)
            fal = mma.make_fragment_A(ashape)
            half = cute.make_layout((64, (8, 8), self.ss), stride=(1, (64, 1024), 8192))
            fbh0 = mma.make_fragment_B(
                smma.partition_B(cute.make_tensor(cute.recast_ptr(bh.iterator, lb.inner), half))
            )
            fbh1 = mma.make_fragment_B(
                smma.partition_B(
                    cute.make_tensor(cute.recast_ptr(bh.iterator + 512, lb.inner), half)
                )
            )
            fbl0 = mma.make_fragment_B(
                smma.partition_B(cute.make_tensor(cute.recast_ptr(bl.iterator, lb.inner), half))
            )
            fbl1 = mma.make_fragment_B(
                smma.partition_B(
                    cute.make_tensor(cute.recast_ptr(bl.iterator + 512, lb.inner), half)
                )
            )
            coords = mma.get_slice(local_tid).partition_C(cute.make_identity_tensor((self.bm, 64)))
            tot0 = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
            tot1 = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
            part = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
            tot0.fill(0)
            tot1.fill(0)
            for kt in cutlass.range(nk, unroll=1):
                ac = pipeline.PipelineState(self.rs, kt, kt % self.rs, (kt // self.rs) & 1)
                sc = pipeline.PipelineState(self.ss, kt, kt % self.ss, (kt // self.ss) & 1)
                rawpipe.consumer_wait(ac)
                avs = []
                for kk in cutlass.range_constexpr(self.bk // 16):
                    av = cute.make_rmem_tensor_like(asrc[None, None, kk, ac.index], cutlass.Float32)
                    cute.autovec_copy(asrc[None, None, kk, ac.index], av)
                    avs.append(av)
                # Promote the previous half after issuing next-stage raw loads.
                if kt > 0:
                    tot1.store(tot1.load() + part.load())
                for kk in cutlass.range_constexpr(self.bk // 16):
                    value = avs[kk].load()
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
                for h in cutlass.range_constexpr(2):
                    fbh = fbh0 if h == 0 else fbh1
                    fbl = fbl0 if h == 0 else fbl1
                    splitpipe = splitpipe0 if h == 0 else splitpipe1
                    splitpipe.consumer_wait(sc)
                    warpgroup.fence()
                    for kk in cutlass.range_constexpr(self.bk // 16):
                        if cutlass.const_expr(kk == 0):
                            mma.set(warpgroup.Field.ACCUMULATE, False)
                        cute.gemm(
                            mma, part, fah[None, None, kk], fbl[None, None, kk, sc.index], part
                        )
                        mma.set(warpgroup.Field.ACCUMULATE, True)
                        cute.gemm(
                            mma, part, fal[None, None, kk], fbh[None, None, kk, sc.index], part
                        )
                    for kk in cutlass.range_constexpr(self.bk // 16):
                        cute.gemm(
                            mma, part, fah[None, None, kk], fbh[None, None, kk, sc.index], part
                        )
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    splitpipe.consumer_release(sc)
                    if cutlass.const_expr(h == 0):
                        tot0.store(tot0.load() + part.load())
            if nk > 0:
                tot1.store(tot1.load() + part.load())
            out_base = cutlass.Int64(sid) * cutlass.Int64(self.m) * cutlass.Int64(self.n)
            to_ws = False
            if cutlass.const_expr(self.tail_split > 1):
                to_ws = bid >= self.full_tiles
            if to_ws:
                wbase = cutlass.Int64(bid - self.full_tiles) * cutlass.Int64(self.bm * self.bn)
                for h in cutlass.range_constexpr(2):
                    tot = tot0 if h == 0 else tot1
                    if cutlass.const_expr(self.trans):
                        # Transposed partial tile [cj][ci], so the reduce reads and writes dW
                        # contiguously; pair the M2 registers (adjacent ci) as in the epilogue.
                        for group in cutlass.range_constexpr(cute.size(tot) // 4):
                            for item in cutlass.range_constexpr(2):
                                first = 4 * group + item
                                ci, cj = coords[first]
                                woff = wbase + cutlass.Int64((h * 64 + cj) * self.bm + ci)
                                wptr = cute.make_ptr(
                                    cutlass.Float32,
                                    ws.iterator.toint() + woff * 4,
                                    cute.AddressSpace.gmem,
                                    assumed_align=8,
                                )
                                wv = cute.make_rmem_tensor(2, cutlass.Float32)
                                wv[0] = tot[first]
                                wv[1] = tot[first + 2]
                                cute.make_tensor(wptr, cute.make_layout(2)).store(wv.load())
                    else:
                        for pr in cutlass.range_constexpr(cute.size(tot) // 2):
                            ci, cj = coords[2 * pr]
                            woff = wbase + cutlass.Int64(ci * self.bn + h * 64 + cj)
                            wptr = cute.make_ptr(
                                cutlass.Float32,
                                ws.iterator.toint() + woff * 4,
                                cute.AddressSpace.gmem,
                                assumed_align=8,
                            )
                            wv = cute.make_rmem_tensor(2, cutlass.Float32)
                            wv[0] = tot[2 * pr]
                            wv[1] = tot[2 * pr + 1]
                            cute.make_tensor(wptr, cute.make_layout(2)).store(wv.load())
            else:
                full_output = (bi + 1) * self.bm <= self.m and (bj + 1) * self.bn <= self.n
                if full_output:
                    for h in cutlass.range_constexpr(2):
                        tot = tot0 if h == 0 else tot1
                        if cutlass.const_expr(self.trans):
                            for group in cutlass.range_constexpr(cute.size(tot) // 4):
                                for item in cutlass.range_constexpr(2):
                                    first = 4 * group + item
                                    ci, cj = coords[first]
                                    oi = bi * self.bm + ci
                                    oj = bj * self.bn + h * 64 + cj
                                    toff = (
                                        out_base
                                        + cutlass.Int64(oj) * cutlass.Int64(self.m)
                                        + cutlass.Int64(oi)
                                    )
                                    tptr = cute.make_ptr(
                                        cutlass.Float32,
                                        out.iterator.toint() + toff * 4,
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    )
                                    tv2 = cute.make_rmem_tensor(2, cutlass.Float32)
                                    tv2[0] = tot[first]
                                    tv2[1] = tot[first + 2]
                                    cute.make_tensor(tptr, cute.make_layout(2)).store(tv2.load())
                        else:
                            for pr in cutlass.range_constexpr(cute.size(tot) // 2):
                                ci, cj = coords[2 * pr]
                                oi = bi * self.bm + ci
                                oj = bj * self.bn + h * 64 + cj
                                offset = (
                                    out_base
                                    + cutlass.Int64(oi) * cutlass.Int64(self.n)
                                    + cutlass.Int64(oj)
                                )
                                ptr = cute.make_ptr(
                                    cutlass.Float32,
                                    out.iterator.toint() + offset * 4,
                                    cute.AddressSpace.gmem,
                                    assumed_align=8,
                                )
                                ov = cute.make_rmem_tensor(2, cutlass.Float32)
                                ov[0] = tot[2 * pr]
                                ov[1] = tot[2 * pr + 1]
                                cute.make_tensor(ptr, cute.make_layout(2)).store(ov.load())
                else:
                    for h in cutlass.range_constexpr(2):
                        tot = tot0 if h == 0 else tot1
                        if cutlass.const_expr(self.trans):
                            # C's low value modes are (N2,M2).  Pair the M2
                            # registers that become adjacent columns after transpose.
                            for group in cutlass.range_constexpr(cute.size(tot) // 4):
                                for item in cutlass.range_constexpr(2):
                                    first = 4 * group + item
                                    ci, cj = coords[first]
                                    oi = bi * self.bm + ci
                                    oj = bj * self.bn + h * 64 + cj
                                    if oi < self.m and oj < self.n:
                                        toff = (
                                            out_base
                                            + cutlass.Int64(oj) * cutlass.Int64(self.m)
                                            + cutlass.Int64(oi)
                                        )
                                        tptr = cute.make_ptr(
                                            cutlass.Float32,
                                            out.iterator.toint() + toff * 4,
                                            cute.AddressSpace.gmem,
                                            assumed_align=8,
                                        )
                                        tv2 = cute.make_rmem_tensor(2, cutlass.Float32)
                                        tv2[0] = tot[first]
                                        tv2[1] = tot[first + 2]
                                        cute.make_tensor(tptr, cute.make_layout(2)).store(
                                            tv2.load()
                                        )
                        else:
                            for pr in cutlass.range_constexpr(cute.size(tot) // 2):
                                ci, cj = coords[2 * pr]
                                oi = bi * self.bm + ci
                                oj = bj * self.bn + h * 64 + cj
                                if oi < self.m and oj < self.n:
                                    offset = (
                                        out_base
                                        + cutlass.Int64(oi) * cutlass.Int64(self.n)
                                        + cutlass.Int64(oj)
                                    )
                                    ptr = cute.make_ptr(
                                        cutlass.Float32,
                                        out.iterator.toint() + offset * 4,
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    )
                                    ov = cute.make_rmem_tensor(2, cutlass.Float32)
                                    ov[0] = tot[2 * pr]
                                    ov[1] = tot[2 * pr + 1]
                                    cute.make_tensor(ptr, cute.make_layout(2)).store(ov.load())


class TailReduce:
    """Fixed-order sum of the tail_split K-range partials of each last-wave tile into dw."""

    def __init__(self, m, n, full_tiles, tail_split, bm=192, bn=128, group_m=8, trans=False):
        self.m, self.n, self.bm, self.bn, self.gm = m, n, bm, bn, group_m
        self.trans = trans
        self.full_tiles, self.tail_split = full_tiles, tail_split
        self.tiles_m = (m + bm - 1) // bm
        self.tiles_n = (n + bn - 1) // bn
        self.tail = self.tiles_m * self.tiles_n - full_tiles

    @cute.jit
    def __call__(self, ws: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(ws, out).launch(
            grid=(self.tail, self.bm * self.bn // 512, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ws: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        tq, blk, _ = cute.arch.block_idx()
        e = blk * 512 + tid * 4
        # trans partials are stored [cj][ci] (see the workspace store), others [ci][cj]
        ci = e // self.bn
        cj = e % self.bn
        if cutlass.const_expr(self.trans):
            ci = e % self.bm
            cj = e // self.bm
        acc = cute.make_rmem_tensor(4, cutlass.Float32)
        acc.fill(0)
        for p in cutlass.range_constexpr(self.tail_split):
            off = (cutlass.Int64(tq * self.tail_split + p)) * cutlass.Int64(
                self.bm * self.bn
            ) + cutlass.Int64(e)
            src = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Float32,
                    ws.iterator.toint() + off * 4,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout(4),
            )
            v = cute.make_rmem_tensor(4, cutlass.Float32)
            cute.autovec_copy(src, v)
            acc.store(acc.load() + v.load())
        t = self.full_tiles + tq
        group_id = t // (self.gm * self.tiles_n)
        group_size = cutlass.min(self.gm, self.tiles_m - group_id * self.gm)
        within = t % (self.gm * self.tiles_n)
        oi = (group_id * self.gm + within % group_size) * self.bm + ci
        oj = (within // group_size) * self.bn + cj
        if cutlass.const_expr(self.trans):
            # four consecutive dW columns oi .. oi + 3 of row oj (m is a multiple of 4)
            if oi < self.m and oj < self.n:
                off3 = cutlass.Int64(oj) * cutlass.Int64(self.m) + cutlass.Int64(oi)
                d4 = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Float32,
                        out.iterator.toint() + off3 * 4,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(4),
                )
                cute.autovec_copy(acc, d4)
        else:
            if oi < self.m and oj < self.n:
                off2 = cutlass.Int64(oi) * cutlass.Int64(self.n) + cutlass.Int64(oj)
                dst = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Float32,
                        out.iterator.toint() + off2 * 4,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(4),
                )
                cute.autovec_copy(acc, dst)
