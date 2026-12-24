# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

_QUERY_ROWS = 64
_CSR_TILE = 128
_QUERY_GROUPS_PER_CSR = _CSR_TILE // _QUERY_ROWS
_WARPS = 16
_RANGE_WARPS = 8
_RANGE_THREADS = _RANGE_WARPS * 32
_LEAF_ROWS = 8
_LEAVES = _QUERY_ROWS // _LEAF_ROWS
_GROUPS = _QUERY_ROWS // 32
_MAX_COUNT = 32768
_FLOAT_MAX = 3.4028234663852886e38
UNIFORM_SAMPLE_FLAG = 1 << 16


@cute.jit
def _finite_value(value):
    return (value >= Float32(-_FLOAT_MAX)) & (value <= Float32(_FLOAT_MAX))


@cute.jit
def _merge_bounds(
    lx, ly, lz, hx, hy, hz, smin, smax, first: cutlass.Constexpr[int], last: cutlass.Constexpr[int]
):
    for step in cutlass.range_constexpr(first, last):
        offset = 1 << step
        lx = cute.arch.fmin(lx, cute.arch.shuffle_sync_bfly(lx, offset=offset))
        ly = cute.arch.fmin(ly, cute.arch.shuffle_sync_bfly(ly, offset=offset))
        lz = cute.arch.fmin(lz, cute.arch.shuffle_sync_bfly(lz, offset=offset))
        hx = cute.arch.fmax(hx, cute.arch.shuffle_sync_bfly(hx, offset=offset))
        hy = cute.arch.fmax(hy, cute.arch.shuffle_sync_bfly(hy, offset=offset))
        hz = cute.arch.fmax(hz, cute.arch.shuffle_sync_bfly(hz, offset=offset))
        lo = cute.arch.shuffle_sync_bfly(smin, offset=offset)
        hi = cute.arch.shuffle_sync_bfly(smax, offset=offset)
        smin = lo if lo < smin else smin
        smax = hi if hi > smax else smax
    return lx, ly, lz, hx, hy, hz, smin, smax


@cute.jit
def _save_box(boxes, index, lx, ly, lz, hx, hy, hz, smin, smax):
    boxes[0, index], boxes[1, index], boxes[2, index] = (
        lx.bitcast(Int32),
        ly.bitcast(Int32),
        lz.bitcast(Int32),
    )
    boxes[3, index], boxes[4, index], boxes[5, index] = (
        hx.bitcast(Int32),
        hy.bitcast(Int32),
        hz.bitcast(Int32),
    )
    boxes[6, index], boxes[7, index] = smin, smax


@cute.jit
def _box_hit(boxes, index, x, y, z, sample, radius2):
    hit = cutlass.Boolean(False)
    if (sample >= boxes[6, index]) & (sample <= boxes[7, index]):
        dx = cute.arch.fmax(
            Float32(0.0),
            cute.arch.fmax(
                boxes[0, index].bitcast(Float32) - x,
                x - boxes[3, index].bitcast(Float32),
            ),
        )
        dy = cute.arch.fmax(
            Float32(0.0),
            cute.arch.fmax(
                boxes[1, index].bitcast(Float32) - y,
                y - boxes[4, index].bitcast(Float32),
            ),
        )
        dz = cute.arch.fmax(
            Float32(0.0),
            cute.arch.fmax(
                boxes[2, index].bitcast(Float32) - z,
                z - boxes[5, index].bitcast(Float32),
            ),
        )
        hit = dx * dx + dy * dy + dz * dz < radius2
    return hit


@cute.jit
def _row_hit(qrows, row, x, y, z, sample, radius2):
    offset = cute.assume(row * 4, divby=4)
    record = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    record.store(cute.make_tensor(qrows.iterator + offset, cute.make_layout(4)).load())
    dx = record[0].bitcast(Float32) - x
    dy = record[1].bitcast(Float32) - y
    dz = record[2].bitcast(Float32) - z
    return (record[3] == sample) & (dx * dx + dy * dy + dz * dz < radius2)


@cute.jit
def _key_mask(qrows, boxes, x, y, z, sample, radius2, box_radius2):
    groups = Int32(0)
    hit = cutlass.Boolean(False)
    if sample >= 0:
        for group in cutlass.range_constexpr(_GROUPS):
            if _box_hit(boxes, _LEAVES + group, x, y, z, sample, box_radius2):
                groups = groups | Int32(1 << group)
                if not hit:
                    hit = _row_hit(qrows, group * 32 + 8, x, y, z, sample, radius2) | _row_hit(
                        qrows, group * 32 + 24, x, y, z, sample, radius2
                    )

    if cute.arch.vote_any_sync((groups != 0) & (not hit)):
        for group in cutlass.range(_GROUPS):
            pending = ((groups & (Int32(1) << group)) != 0) & (not hit)
            if cute.arch.vote_any_sync(pending):
                for child in cutlass.range(32 // _LEAF_ROWS):
                    leaf = group * (32 // _LEAF_ROWS) + child
                    inspect = cutlass.Boolean(False)
                    if pending & (not hit):
                        inspect = _box_hit(boxes, leaf, x, y, z, sample, box_radius2)
                    if cute.arch.vote_any_sync(inspect):
                        for step in cutlass.range(_LEAF_ROWS // 4):
                            if inspect & (not hit):
                                row = leaf * _LEAF_ROWS + step * 4
                                for r in cutlass.range_constexpr(4):
                                    hit = hit | _row_hit(qrows, row + r, x, y, z, sample, radius2)
    return cute.arch.vote_ballot_sync(hit)


@cute.jit
def _load_query_geometry(
    mPos, mAm, mSid, qrows, boxes, bad_rows, pn, row0, row_base, NR, tid, wid, lane
):
    if wid < _GROUPS:
        r = row_base + Int64(tid)
        x, y, z = Float32(0.0), Float32(0.0), Float32(0.0)
        sample = Int32(-1)
        if r < Int64(NR):
            qidx = pn + row0 + r
            if (mAm[qidx] > 0) & (mSid[qidx] >= 0):
                sample = mSid[qidx]
                qp = qidx * 3
                x, y, z = mPos[qp], mPos[qp + 1], mPos[qp + 2]
        live = sample >= 0
        invalid = live & (not (_finite_value(x) & _finite_value(y) & _finite_value(z)))
        any_bad = cute.arch.vote_any_sync(invalid)
        qrows[0, tid], qrows[1, tid], qrows[2, tid] = (
            x.bitcast(Int32),
            y.bitcast(Int32),
            z.bitcast(Int32),
        )
        qrows[3, tid] = sample
        inf, ninf = Float32(float("inf")), Float32(float("-inf"))
        lx, ly, lz = x if live else inf, y if live else inf, z if live else inf
        hx, hy, hz = x if live else ninf, y if live else ninf, z if live else ninf
        smin = sample if live else Int32(2147483647)
        lx, ly, lz, hx, hy, hz, smin, smax = _merge_bounds(
            lx, ly, lz, hx, hy, hz, smin, sample, 0, 3
        )
        if lane % _LEAF_ROWS == 0:
            _save_box(boxes, tid // _LEAF_ROWS, lx, ly, lz, hx, hy, hz, smin, smax)
        lx, ly, lz, hx, hy, hz, smin, smax = _merge_bounds(lx, ly, lz, hx, hy, hz, smin, smax, 3, 5)
        if lane == 0:
            _save_box(boxes, _LEAVES + wid, lx, ly, lz, hx, hy, hz, smin, smax)
            bad_rows[wid] = Int32(1) if any_bad else Int32(0)
    cute.arch.sync_threads()

    bad = cutlass.Boolean(False)
    live_rows = cutlass.Boolean(False)
    for group in cutlass.range_constexpr(_GROUPS):
        bad = bad | (bad_rows[group] != 0)
        live_rows = live_rows | (boxes[7, _LEAVES + group] >= 0)
    return bad, live_rows


@cute.jit
def _prunable_parameters(mPrm):
    cutoff, alpha, beta, radial, delta = mPrm[4], mPrm[5], mPrm[6], mPrm[7], mPrm[8]
    cutoff2 = cutoff * cutoff
    usable = (
        (cutoff > Float32(1.0e-6))
        & (cutoff2 <= Float32(2.0**100))
        & (alpha >= Float32(1.0))
        & _finite_value(alpha)
        & (beta >= Float32(0.0))
        & _finite_value(beta)
        & _finite_value(radial)
        & _finite_value(delta)
    )
    return cutoff2, usable


@cute.jit
def _compact_body(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPrm: cute.Tensor,
    mRp: cute.Tensor,
    mTc: cute.Tensor,
    mList: cute.Tensor,
    mCnt: cute.Tensor,
    N: Int64,
    NR: Int32,
    TR1: Int32,
    W: Int64,
    row0: Int64,
    TR: Int32,
    LCAP: Int32,
    MARK_UNIFORM: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    row_group, pack = block % TR, block // TR
    wid, lane = tid // 32, tid % 32
    row_base = Int64(row_group) * _QUERY_ROWS
    csr_row = row_group // _QUERY_GROUPS_PER_CSR
    list_index = Int64(pack) * Int64(TR) + Int64(row_group)

    smem = cutlass.utils.SmemAllocator()
    qrows = smem.allocate_tensor(
        Int32, cute.make_layout((4, _QUERY_ROWS), stride=(1, 4)), byte_alignment=16
    )
    boxes = smem.allocate_tensor(Int32, cute.make_layout((8, _LEAVES + _GROUPS)), byte_alignment=16)
    bad_rows = smem.allocate_tensor(Int32, cute.make_layout(_GROUPS), byte_alignment=16)
    counts = smem.allocate_tensor(
        Int32, cute.make_layout((_WARPS, 2), stride=(1, _WARPS)), byte_alignment=16
    )

    cutoff2, prune = _prunable_parameters(mPrm)
    tile_count = cute.ceil_div(N, _CSR_TILE)
    usable = (
        (N > 0)
        & (N <= Int64(2147483647))
        & (NR > 0)
        & (W > 0)
        & (row_group < TR)
        & (row_base < Int64(NR))
        & (row0 >= 0)
        & (row0 <= N)
        & (Int64(NR) <= N - row0)
        & (LCAP > 0)
        & (LCAP <= _MAX_COUNT)
        & (Int64(LCAP) <= N)
        & prune
    )
    begin, end = Int64(0), Int64(0)
    usable = usable & (csr_row + 1 < TR1)
    if usable:
        rp = Int64(pack) * Int64(TR1) + Int64(csr_row)
        begin, end = Int64(mRp[rp]), Int64(mRp[rp + 1])
        usable = (begin >= 0) & (end >= begin) & (end <= W) & (end - begin <= tile_count)

    length = Int32(-1)
    if usable:
        pn = Int64(pack) * N
        bad, live_rows = _load_query_geometry(
            mPos,
            mAm,
            mSid,
            qrows,
            boxes,
            bad_rows,
            pn,
            row0,
            row_base,
            NR,
            tid,
            wid,
            lane,
        )
        radius2 = cutoff2 * Float32(1.0001)
        box_radius2 = radius2 * Float32(1.000002)
        if not bad:
            if not live_rows:
                length = Int32(0)
            elif begin < end:
                length = Int32(0)
                list_base = list_index * Int64(LCAP)
                warp_masks = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                xyz = cute.make_rmem_tensor(cute.make_layout(12), Float32)
                samples = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                batches = cute.ceil_div(end - begin, _WARPS)
                for batch in cutlass.range(batches):
                    if length >= 0:
                        entry = begin + Int64(batch) * _WARPS + Int64(wid)
                        tile = Int32(-1)
                        local_count = Int32(0)
                        warp_masks.fill(0)
                        if entry < end:
                            tile = mTc[Int64(pack) * W + entry]
                            tile_ok = (tile >= 0) & (Int64(tile) < tile_count)
                            if entry > begin:
                                tile_ok = tile_ok & (tile > mTc[Int64(pack) * W + entry - 1])
                            if tile_ok:
                                xyz.fill(0.0)
                                samples.fill(-1)
                                for seg in cutlass.range_constexpr(4):
                                    col = Int64(tile) * _CSR_TILE + Int64(seg * 32 + lane)
                                    if col < N:
                                        ki = pn + col
                                        if (mAm[ki] > 0) & (mSid[ki] >= 0):
                                            samples[seg] = mSid[ki]
                                            kp = ki * 3
                                            xyz[seg * 3], xyz[seg * 3 + 1], xyz[seg * 3 + 2] = (
                                                mPos[kp],
                                                mPos[kp + 1],
                                                mPos[kp + 2],
                                            )
                                for seg in cutlass.range_constexpr(4):
                                    mask = _key_mask(
                                        qrows,
                                        boxes,
                                        xyz[seg * 3],
                                        xyz[seg * 3 + 1],
                                        xyz[seg * 3 + 2],
                                        samples[seg],
                                        radius2,
                                        box_radius2,
                                    )
                                    warp_masks[seg] = mask
                                    local_count += cute.arch.popc(mask)
                            else:
                                local_count = Int32(-1)
                        phase = Int32(batch) & Int32(1)
                        if lane == 0:
                            counts[wid, phase] = local_count
                        cute.arch.sync_threads()

                        count = Int32(0)
                        if lane < _WARPS:
                            count = counts[lane, phase]
                        malformed = cute.arch.vote_any_sync(count < 0)
                        before = count if lane < wid else Int32(0)
                        prefix = cute.arch.warp_redux_sync(before, "add")
                        total = cute.arch.warp_redux_sync(count, "add")
                        if malformed | (length + total > LCAP):
                            length = Int32(-1)
                        else:
                            out = length + prefix
                            lower = (Uint32(1) << lane) - Uint32(1)
                            for seg in cutlass.range_constexpr(4):
                                mask = Uint32(warp_masks[seg])
                                if ((mask >> lane) & Uint32(1)) != 0:
                                    rank = cute.arch.popc(mask & lower)
                                    dst = list_base + Int64(out + Int32(rank))
                                    mList[dst] = Int32(
                                        Int64(tile) * _CSR_TILE + Int64(seg * 32 + lane)
                                    )
                                out += Int32(cute.arch.popc(mask))
                            length += total
    if (tid == 0) & (row_group < TR):
        if cutlass.const_expr(MARK_UNIFORM):
            if length > 0:
                smallest, largest = Int32(2147483647), Int32(-1)
                for group in cutlass.range_constexpr(_GROUPS):
                    lo = boxes[6, _LEAVES + group]
                    hi = boxes[7, _LEAVES + group]
                    smallest = lo if lo < smallest else smallest
                    largest = hi if hi > largest else largest
                if smallest == largest:
                    length |= Int32(UNIFORM_SAMPLE_FLAG)
        mCnt[list_index] = length


@cute.kernel
def _compact_range_kernel(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPrm: cute.Tensor,
    mList: cute.Tensor,
    mCnt: cute.Tensor,
    N: Int64,
    NR: Int32,
    row0: Int64,
    TR: Int32,
    NS: Int32,
    LCAP: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    group = block // NS
    part = block % NS
    row_group, pack = group % TR, group // TR
    wid, lane = tid // 32, tid % 32
    row_base = Int64(row_group) * _QUERY_ROWS
    pn = Int64(pack) * N
    begin = Int64(part) * LCAP
    end = begin + Int64(LCAP)
    end = N if end > N else end
    list_base = Int64(block) * LCAP

    smem = cutlass.utils.SmemAllocator()
    qrows = smem.allocate_tensor(
        Int32, cute.make_layout((4, _QUERY_ROWS), stride=(1, 4)), byte_alignment=16
    )
    boxes = smem.allocate_tensor(Int32, cute.make_layout((8, _LEAVES + _GROUPS)), byte_alignment=16)
    bad_rows = smem.allocate_tensor(Int32, cute.make_layout(_GROUPS), byte_alignment=16)
    counts = smem.allocate_tensor(
        Int32, cute.make_layout((_RANGE_WARPS, 2), stride=(1, _RANGE_WARPS)), byte_alignment=16
    )
    cutoff2, prune = _prunable_parameters(mPrm)
    usable = prune & (row0 >= 0) & (row0 <= N) & (Int64(NR) <= N - row0)
    length = Int32(-1)
    if begin >= end:
        length = Int32(0)
    elif usable:
        bad, live_rows = _load_query_geometry(
            mPos,
            mAm,
            mSid,
            qrows,
            boxes,
            bad_rows,
            pn,
            row0,
            row_base,
            NR,
            tid,
            wid,
            lane,
        )
        if not bad:
            length = Int32(0)
            if live_rows:
                radius2 = cutoff2 * Float32(1.0001)
                box_radius2 = radius2 * Float32(1.000002)
                steps = cute.ceil_div(end - begin, _RANGE_THREADS)
                lower = (Uint32(1) << lane) - Uint32(1)
                for step in cutlass.range(steps):
                    col = begin + Int64(step) * _RANGE_THREADS + Int64(tid)
                    x, y, z = Float32(0.0), Float32(0.0), Float32(0.0)
                    sample = Int32(-1)
                    if col < end:
                        ki = pn + col
                        if (mAm[ki] > 0) & (mSid[ki] >= 0):
                            sample = mSid[ki]
                            kp = ki * 3
                            x, y, z = mPos[kp], mPos[kp + 1], mPos[kp + 2]
                    mask = Uint32(_key_mask(qrows, boxes, x, y, z, sample, radius2, box_radius2))
                    phase = Int32(step) & Int32(1)
                    if lane == 0:
                        counts[wid, phase] = Int32(cute.arch.popc(mask))
                    cute.arch.sync_threads()

                    count = Int32(0)
                    if lane < _RANGE_WARPS:
                        count = counts[lane, phase]
                    exclusive = count if lane < wid else Int32(0)
                    prefix = cute.arch.warp_redux_sync(exclusive, "add")
                    total = cute.arch.warp_redux_sync(count, "add")
                    if ((mask >> lane) & Uint32(1)) != 0:
                        rank = Int32(cute.arch.popc(mask & lower))
                        mList[list_base + Int64(length + prefix + rank)] = Int32(col)
                    length += total
    if tid == 0:
        mCnt[Int64(block)] = length
