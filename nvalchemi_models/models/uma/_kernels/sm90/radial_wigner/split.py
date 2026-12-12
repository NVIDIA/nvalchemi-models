# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-call source-range bucketing of the edge list for L2 locality of gathers.

Bucket b holds the edges whose source node lies in [b*nodes/P, (b+1)*nodes/P).
``count`` writes one histogram per1024-edge chunk. Small histograms are scanned
independently in each scatter CTA, requiring only two launches; larger ones use
an explicit in-place prefix kernel. ``scatter`` lists every bucket contiguously
in global edge order.  The fused forward walks its tiles over
this permutation, so each phase of the run gathers source features from only
1/P of x_full.  Only the visiting order changes: every edge is computed exactly
once with unchanged arithmetic.
"""

import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

SPLIT_THREADS = 256
SPLIT_ITEMS = 4  # edges per thread
SPLIT_CHUNK = SPLIT_THREADS * SPLIT_ITEMS
SPLIT_WARPS = SPLIT_THREADS // 32
NSLOT = SPLIT_ITEMS * SPLIT_WARPS  # (item, warp) slots, in edge order
MAX_BUCKETS = 8


class EdgeBuckets:
    def __init__(self, buckets: int, fused_prefix: bool = False):
        assert 1 <= buckets <= MAX_BUCKETS  # noqa: S101 - Internal compile-time bucket geometry.
        self.buckets = buckets
        self.fused_prefix = fused_prefix

    @cute.jit
    def _bucket(self, src, nodes):
        """Exact floor(src*P/nodes) using at most three quotient bits.

        Valid endpoints satisfy0<=src<nodes<2**31, with1<=P<=8. Thus the
        numerator is below8*nodes and2**34; all threshold arithmetic is exact
        signedInt64. Descending threshold subtraction reconstructs the same
        integer quotient without a variable64-bit division or any FP estimate.
        """
        numerator = cutlass.Int64(src) * self.buckets
        denominator = cutlass.Int64(nodes)
        bucket = cutlass.Int32(0)
        if cutlass.const_expr(self.buckets > 4):
            threshold4 = denominator * 4
            if numerator >= threshold4:
                numerator = numerator - threshold4
                bucket = bucket + 4
        if cutlass.const_expr(self.buckets > 2):
            threshold2 = denominator * 2
            if numerator >= threshold2:
                numerator = numerator - threshold2
                bucket = bucket + 2
        if cutlass.const_expr(self.buckets > 1):
            if numerator >= denominator:
                bucket = bucket + 1
        return bucket

    @cute.jit
    def _warp_inclusive(self, value, lane):
        for shift in cutlass.range_constexpr(5):
            delta = 1 << shift
            previous = cute.arch.shuffle_sync_up(value, offset=delta)
            if lane >= delta:
                value = value + previous
        return value

    @cute.jit
    def _scan_tile(self, value, s_warp, tidx):
        lane = tidx % 32
        warp = tidx // 32
        inclusive = self._warp_inclusive(value, lane)
        if lane == 31:
            s_warp[warp] = inclusive
        cute.arch.barrier()
        if warp == 0:
            total = cutlass.Int32(0)
            if lane < SPLIT_WARPS:
                total = s_warp[lane]
            total = self._warp_inclusive(total, lane)
            if lane < SPLIT_WARPS:
                s_warp[lane] = total
        cute.arch.barrier()
        prior_warps = cutlass.Int32(0)
        if warp > 0:
            prior_warps = s_warp[warp - 1]
        return inclusive - value + prior_warps, s_warp[SPLIT_WARPS - 1]

    @cute.jit
    def count(self, mEI: cute.Tensor, mCnt: cute.Tensor, nodes: cutlass.Int32, stream):
        edges = mEI.shape[1]
        mSrcIdx = cute.make_tensor(mEI.iterator, cute.make_layout(edges))
        grid = cute.ceil_div(edges, SPLIT_CHUNK)
        self.count_kernel(mSrcIdx, mCnt, nodes, edges).launch(
            grid=(grid, 1, 1), block=(SPLIT_THREADS, 1, 1), stream=stream
        )

    @cute.jit
    def prefix(self, mCnt: cute.Tensor, stream):
        self.prefix_kernel(mCnt, mCnt.shape[1]).launch(
            grid=(1, 1, 1), block=(SPLIT_THREADS, 1, 1), stream=stream, use_pdl=True
        )

    @cute.jit
    def scatter(
        self, mEI: cute.Tensor, mPerm: cute.Tensor, mCnt: cute.Tensor, nodes: cutlass.Int32, stream
    ):
        edges = mEI.shape[1]
        mSrcIdx = cute.make_tensor(mEI.iterator, cute.make_layout(edges))
        grid = cute.ceil_div(edges, SPLIT_CHUNK)
        self.scatter_kernel(mSrcIdx, mPerm, mCnt, nodes, edges).launch(
            grid=(grid, 1, 1), block=(SPLIT_THREADS, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def count_kernel(
        self, mSrcIdx: cute.Tensor, mCnt: cute.Tensor, nodes: cutlass.Int32, edges: cutlass.Int32
    ):
        # Dependents may launch early; each waits for this grid before reading.
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = SmemAllocator()
        s_cnt = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((SPLIT_WARPS, MAX_BUCKETS), stride=(MAX_BUCKETS, 1)), 16
        )
        base = bidx * SPLIT_CHUNK
        totals = [cutlass.Int32(0) for _ in range(self.buckets)]
        for i in cutlass.range_constexpr(SPLIT_ITEMS):
            e = base + i * SPLIT_THREADS + tidx
            b = cutlass.Int32(-1)
            if e < edges:
                b = self._bucket(mSrcIdx[e], nodes)
            for k in cutlass.range_constexpr(self.buckets):
                totals[k] = totals[k] + cute.arch.popc(cute.arch.vote_ballot_sync(b == k))
        if lane == 0:
            for k in cutlass.range_constexpr(self.buckets):
                s_cnt[(warp, k)] = totals[k]
        cute.arch.barrier()
        if tidx < self.buckets:
            n = cutlass.Int32(0)
            for w in cutlass.range_constexpr(SPLIT_WARPS):
                n = n + s_cnt[(w, tidx)]
            # Every workspace entry is overwritten, including empty buckets.
            mCnt[(tidx, bidx)] = n

    @cute.kernel
    def prefix_kernel(self, mCnt: cute.Tensor, chunks: cutlass.Int32):
        cute.arch.griddepcontrol_launch_dependents()
        # The histogram is written by the count grid.
        cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(SPLIT_WARPS), 16)
        bucket_base = cutlass.Int32(0)
        for bucket in cutlass.range_constexpr(self.buckets):
            run = cutlass.Int32(0)
            for base in cutlass.range(0, chunks, SPLIT_THREADS, unroll=1):
                chunk = base + tidx
                value = cutlass.Int32(0)
                if chunk < chunks:
                    value = mCnt[(bucket, chunk)]
                offset, total = self._scan_tile(value, s_warp, tidx)
                if chunk < chunks:
                    mCnt[(bucket, chunk)] = bucket_base + run + offset
                run = run + total
                # All tile counts have been read before the in-place writes;
                # all shared prefix readers finish before the next scan tile.
                cute.arch.barrier()
            bucket_base = bucket_base + run

    @cute.kernel
    def scatter_kernel(
        self,
        mSrcIdx: cute.Tensor,
        mPerm: cute.Tensor,
        mCnt: cute.Tensor,
        nodes: cutlass.Int32,
        edges: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        smem = SmemAllocator()
        # Per-(slot, bucket) counts turned into exclusive offsets; row NSLOT holds
        # each bucket's reserved start for this chunk.
        s_off = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((NSLOT + 1, MAX_BUCKETS), stride=(MAX_BUCKETS, 1)), 16
        )
        cute.arch.griddepcontrol_launch_dependents()
        below = (cutlass.Int32(1) << lane) - 1
        base = bidx * SPLIT_CHUNK
        buckets = []
        for i in cutlass.range_constexpr(SPLIT_ITEMS):
            e = base + i * SPLIT_THREADS + tidx
            b = cutlass.Int32(-1)
            if e < edges:
                b = self._bucket(mSrcIdx[e], nodes)
            buckets.append(b)
        # Counts (and their prefix) come from the preceding grid(s).
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.fused_prefix):
            # Each warp owns one histogram row. All scatter CTAs read the same
            # small read-only histogram; per-call count fully overwrites it.
            s_totals = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_BUCKETS), 16)
            s_before = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_BUCKETS), 16)
            if warp < self.buckets:
                total = cutlass.Int32(0)
                before = cutlass.Int32(0)
                # fused_prefix guarantees at most 1024 chunks: 32 independent
                # predicated loads per lane instead of a serial load loop.
                for k in cutlass.range_constexpr(32):
                    ci = lane + 32 * k
                    if ci < mCnt.shape[1]:
                        value = mCnt[(warp, ci)]
                        total = total + value
                        if ci < bidx:
                            before = before + value
                # Integer butterfly reductions leave the full sum in every lane.
                for shift in cutlass.range_constexpr(5):
                    delta = 1 << shift
                    total = total + cute.arch.shuffle_sync_bfly(total, offset=delta)
                    before = before + cute.arch.shuffle_sync_bfly(before, offset=delta)
                if lane == 0:
                    s_totals[warp] = total
                    s_before[warp] = before
            cute.arch.barrier()

        masks = []
        for i in cutlass.range_constexpr(SPLIT_ITEMS):
            b = buckets[i]
            row = []
            for k in cutlass.range_constexpr(self.buckets):
                m = cute.arch.vote_ballot_sync(b == k)
                row.append(m)
                if lane == 0:
                    s_off[(i * SPLIT_WARPS + warp, k)] = cute.arch.popc(m)
            masks.append(row)
        cute.arch.barrier()

        if tidx < self.buckets:
            # The global bucket/chunk base comes from this CTA's histogram
            # scan or the explicit prefix kernel; both avoid global atomics.
            run = cutlass.Int32(0)
            for slot in cutlass.range_constexpr(NSLOT):
                c = s_off[(slot, tidx)]
                s_off[(slot, tidx)] = run
                run = run + c
            if cutlass.const_expr(self.fused_prefix):
                # Earlier buckets precede this bucket; earlier chunks preserve
                # original edge order within the bucket, including empty chunks.
                bucket_base = s_before[tidx]
                for k in cutlass.range_constexpr(self.buckets):
                    if k < tidx:
                        bucket_base = bucket_base + s_totals[k]
                s_off[(NSLOT, tidx)] = bucket_base
            else:
                s_off[(NSLOT, tidx)] = mCnt[(tidx, bidx)]
        cute.arch.barrier()

        for i in cutlass.range_constexpr(SPLIT_ITEMS):
            e = base + i * SPLIT_THREADS + tidx
            for k in cutlass.range_constexpr(self.buckets):
                if buckets[i] == k:
                    pos = (
                        s_off[(NSLOT, k)]
                        + s_off[(i * SPLIT_WARPS + warp, k)]
                        + cute.arch.popc(masks[i][k] & below)
                    )
                    mPerm[pos] = e


__all__ = ["EdgeBuckets", "MAX_BUCKETS"]
