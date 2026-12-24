# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import torch
from cutlass import cute
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims
from cutlass.runtime import make_fake_stream

# Only executable code is cached; every invocation recomputes all partials.
_compiled = {}


@cute.jit
def mask_segment_live(mask: cute.Tensor, begin: cutlass.Int32, end: cutlass.Int32):
    # Every warp visits the same 256-row chunk.  One aligned 64-bit load per
    # lane tests eight mask bytes; the OR tests their bits without conversion.
    # Internal segment starts are BK32-aligned, and rows advance by 256.
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    row = begin
    live = cutlass.Boolean(False)
    while (row < end) & (live == False):  # noqa: E712
        index = row + lane * 8
        row_live = cutlass.Boolean(False)
        if index + 8 <= end:
            words = cute.make_tensor(
                cute.recast_ptr(mask.iterator + cute.assume(index, divby=8), dtype=cutlass.Int32),
                cute.make_layout(2),
            ).load()
            row_live = (words[0] | words[1]) != 0
        elif index < end:
            # Only the lane containing the final 1..7 bytes uses this path.
            # Each scalar load is guarded; no mask byte outside the interval
            # is read, including empty segments and R tails.
            for byte in cutlass.range_constexpr(8):
                if index + byte < end:
                    row_live = row_live | (mask[index + byte] != 0)
        live = cute.arch.vote_any_sync(row_live)
        row += 256
    return live


@cute.jit
def mask_tile_live(
    mask: cute.Tensor, rows: cutlass.Int32, row0: cutlass.Int32, BK: cutlass.Constexpr
):
    # Every warp votes over the same immutable mask slice.  Redundant votes
    # give every CTA thread the same answer without shared state or a barrier.
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    live = cutlass.Boolean(False)
    for v in cutlass.range_constexpr((BK + 31) // 32):
        k = v * 32 + lane
        row = row0 + k
        if (k < BK) & (row < rows):
            live = live | (mask[row] != 0)
    return cute.arch.vote_any_sync(live)


@cute.jit
def mask_bk32_bits(mask: cute.Tensor, rows: cutlass.Int32, row0: cutlass.Int32):
    # All warps inspect the same BK32 slice. The ballot retains each row's
    # predicate so staging both operands needs no further mask loads.
    tid, _, _ = cute.arch.thread_idx()
    row = row0 + tid % 32
    live = cutlass.Boolean(False)
    if row < rows:
        live = mask[row] != 0
    return cute.arch.vote_ballot_sync(live)


@cute.jit
def masked_mma_words(
    mma: cute.TiledMma,
    part: cute.Tensor,
    ra: cute.Tensor,
    ral: cute.Tensor,
    rb: cute.Tensor,
    rbl: cute.Tensor,
    bw: cute.Tensor,
    slot: cutlass.Int32,
    kb: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
):
    # Keep the unrolled fragment loads in a separately staged helper: the
    # caller's uniform dynamic branch skips this complete step for dead tiles.
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    wn = (tid // 32) // (BM // 32)
    b_base = slot * BN * BK + kb * (BN // 16) * 256 + lane * 4
    for p in cutlass.range_constexpr(4):
        off = b_base + (4 * wn + p) * 256
        hi = cute.make_tensor(bw.iterator + cute.assume(off, divby=4), cute.make_layout(4)).load()
        lo = cute.make_tensor(
            bw.iterator + cute.assume(off + 128, divby=4), cute.make_layout(4)
        ).load()
        cute.make_tensor(rb.iterator + p * 8, cute.make_layout(8)).store(
            hi.bitcast(cutlass.BFloat16)
        )
        cute.make_tensor(rbl.iterator + p * 8, cute.make_layout(8)).store(
            lo.bitcast(cutlass.BFloat16)
        )
    cute.gemm(mma, part, ra, rbl, part)
    cute.gemm(mma, part, ral, rb, part)
    cute.gemm(mma, part, ra, rb, part)


@cute.jit
def stage_operand(
    src: cute.Tensor,
    mask: cute.Tensor,
    raw: cute.Tensor,
    width: cutlass.Int32,
    rows: cutlass.Int32,
    ld: cutlass.Int32,
    off: cutlass.Int32,
    feature0: cutlass.Int32,
    row0: cutlass.Int32,
    slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    ALIGNED: cutlass.Constexpr,
    FULL_FEATURE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    CHUNKS = min(TILE // 4, THREADS // BK)
    k, base_chunk = tid // CHUNKS, tid % CHUNKS
    row = row0 + k
    row_valid = row < rows
    if cutlass.const_expr(MASKED):
        if row_valid:
            row_valid = mask[row] != 0
    # Source addresses stay inside the logical view even for zero-byte copies.
    # The row test and row-stride product are shared by every feature vector.
    row_base = off + cutlass.min(row, rows - 1) * ld
    for v in cutlass.range_constexpr(TILE // (4 * CHUNKS)):
        f = 4 * (base_chunk + v * CHUNKS)
        feature = feature0 + f
        valid = row_valid
        source_feature = feature
        if cutlass.const_expr(not FULL_FEATURE):
            valid = valid & (feature < width)
            source_feature = cutlass.min(feature, width - 4)
        shared_f = ((f // 4) ^ (((k // 4) % 4) * 2)) * 4
        dst_index = slot * TILE * BK + k * TILE + shared_f
        src_index = row_base + source_feature
        if cutlass.const_expr(ALIGNED):
            prims.cp_async_shared_global(
                raw.iterator + cute.assume(dst_index, divby=4),
                src.iterator + cute.assume(src_index, divby=4),
                16,
                _LCM.CG,
                cp_size=cutlass.Int32(cutlass.select_(valid, 16, 0)),
            )
        else:
            for j in cutlass.range_constexpr(4):
                val = cutlass.Float32(0)
                if valid:
                    val = src[src_index + j]
                raw[shared_f + j, k, slot] = val


@cute.jit
def stage_operand_bits(
    src: cute.Tensor,
    bits: cutlass.Int32,
    raw: cute.Tensor,
    width: cutlass.Int32,
    rows: cutlass.Int32,
    ld: cutlass.Int32,
    off: cutlass.Int32,
    feature0: cutlass.Int32,
    row0: cutlass.Int32,
    slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    ALIGNED: cutlass.Constexpr,
    FULL_FEATURE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    CHUNKS = min(TILE // 4, THREADS // BK)
    k, base_chunk = tid // CHUNKS, tid % CHUNKS
    row = row0 + k
    row_valid = (row < rows) & (((bits >> k) & 1) != 0)
    # Match the ordinary staging path's clamped source addresses, feature
    # predicates, zero fill, and unaligned scalar fallback exactly.
    row_base = off + cutlass.min(row, rows - 1) * ld
    for v in cutlass.range_constexpr(TILE // (4 * CHUNKS)):
        f = 4 * (base_chunk + v * CHUNKS)
        feature = feature0 + f
        valid = row_valid
        source_feature = feature
        if cutlass.const_expr(not FULL_FEATURE):
            valid = valid & (feature < width)
            source_feature = cutlass.min(feature, width - 4)
        shared_f = ((f // 4) ^ (((k // 4) % 4) * 2)) * 4
        dst_index = slot * TILE * BK + k * TILE + shared_f
        src_index = row_base + source_feature
        if cutlass.const_expr(ALIGNED):
            prims.cp_async_shared_global(
                raw.iterator + cute.assume(dst_index, divby=4),
                src.iterator + cute.assume(src_index, divby=4),
                16,
                _LCM.CG,
                cp_size=cutlass.Int32(cutlass.select_(valid, 16, 0)),
            )
        else:
            for j in cutlass.range_constexpr(4):
                val = cutlass.Float32(0)
                if valid:
                    val = src[src_index + j]
                raw[shared_f + j, k, slot] = val


@cute.jit
def stage_operand_pair(
    src_a: cute.Tensor,
    src_b: cute.Tensor,
    mask: cute.Tensor,
    raw_a: cute.Tensor,
    raw_b: cute.Tensor,
    width_a: cutlass.Int32,
    width_b: cutlass.Int32,
    rows: cutlass.Int32,
    ld_a: cutlass.Int32,
    off_a: cutlass.Int32,
    ld_b: cutlass.Int32,
    off_b: cutlass.Int32,
    feature_a: cutlass.Int32,
    feature_b: cutlass.Int32,
    row0: cutlass.Int32,
    slot: cutlass.Int32,
    TILE_A: cutlass.Constexpr,
    TILE_B: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    ALIGNED_A: cutlass.Constexpr,
    ALIGNED_B: cutlass.Constexpr,
    FULL_A: cutlass.Constexpr,
    FULL_B: cutlass.Constexpr,
):
    if cutlass.const_expr(TILE_A == TILE_B):
        tid, _, _ = cute.arch.thread_idx()
        CHUNKS = min(TILE_A // 4, THREADS // BK)
        k, base_chunk = tid // CHUNKS, tid % CHUNKS
        row = row0 + k
        row_valid = row < rows
        if cutlass.const_expr(MASKED):
            if row_valid:
                row_valid = mask[row] != 0
        clamped_row = cutlass.min(row, rows - 1)
        row_base_a = off_a + clamped_row * ld_a
        row_base_b = off_b + clamped_row * ld_b
        for v in cutlass.range_constexpr(TILE_A // (4 * CHUNKS)):
            f = 4 * (base_chunk + v * CHUNKS)
            fa = feature_a + f
            fb = feature_b + f
            valid_a = row_valid
            valid_b = row_valid
            source_a = fa
            source_b = fb
            if cutlass.const_expr(not FULL_A):
                valid_a = valid_a & (fa < width_a)
                source_a = cutlass.min(fa, width_a - 4)
            if cutlass.const_expr(not FULL_B):
                valid_b = valid_b & (fb < width_b)
                source_b = cutlass.min(fb, width_b - 4)
            shared_f = ((f // 4) ^ (((k // 4) % 4) * 2)) * 4
            dst_a = slot * TILE_A * BK + k * TILE_A + shared_f
            dst_b = slot * TILE_B * BK + k * TILE_B + shared_f
            src_a_index = row_base_a + source_a
            src_b_index = row_base_b + source_b
            if cutlass.const_expr(ALIGNED_A):
                prims.cp_async_shared_global(
                    raw_a.iterator + cute.assume(dst_a, divby=4),
                    src_a.iterator + cute.assume(src_a_index, divby=4),
                    16,
                    _LCM.CG,
                    cp_size=cutlass.Int32(cutlass.select_(valid_a, 16, 0)),
                )
            else:
                for j in cutlass.range_constexpr(4):
                    val = cutlass.Float32(0)
                    if valid_a:
                        val = src_a[src_a_index + j]
                    raw_a[shared_f + j, k, slot] = val
            if cutlass.const_expr(ALIGNED_B):
                prims.cp_async_shared_global(
                    raw_b.iterator + cute.assume(dst_b, divby=4),
                    src_b.iterator + cute.assume(src_b_index, divby=4),
                    16,
                    _LCM.CG,
                    cp_size=cutlass.Int32(cutlass.select_(valid_b, 16, 0)),
                )
            else:
                for j in cutlass.range_constexpr(4):
                    val = cutlass.Float32(0)
                    if valid_b:
                        val = src_b[src_b_index + j]
                    raw_b[shared_f + j, k, slot] = val
    else:
        stage_operand(
            src_a,
            mask,
            raw_a,
            width_a,
            rows,
            ld_a,
            off_a,
            feature_a,
            row0,
            slot,
            TILE_A,
            BK,
            THREADS,
            MASKED,
            ALIGNED_A,
            FULL_A,
        )
        stage_operand(
            src_b,
            mask,
            raw_b,
            width_b,
            rows,
            ld_b,
            off_b,
            feature_b,
            row0,
            slot,
            TILE_B,
            BK,
            THREADS,
            MASKED,
            ALIGNED_B,
            FULL_B,
        )


@cute.jit
def split_to_words(
    raw: cute.Tensor,
    packed: cute.Tensor,
    raw_slot: cutlass.Int32,
    word_slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    B_OPERAND: cutlass.Constexpr,
    KSTEP: cutlass.Constexpr,
):
    # Each 16-feature / K16 atom is split once by a warp. Its packed
    # BF16 words are written in the register order consumed by mma.sync.
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane // 4
    q = lane % 4
    vals = cute.make_rmem_tensor((8,), cutlass.Float32)
    wide = cute.make_rmem_tensor((8,), cutlass.Int32)
    for aa in cutlass.range_constexpr((TILE // 16) // (THREADS // 32)):
        atom = warp + aa * (THREADS // 32)
        feature = atom * 16 + 2 * g
        shared_feature = ((feature // 4) ^ (q * 2)) * 4 + feature % 4
        for kb in cutlass.range_constexpr(BK // 16):
            if cutlass.const_expr((KSTEP < 0) or (KSTEP == kb)):
                for rr in cutlass.range_constexpr(4):
                    src = raw_slot * TILE * BK + (16 * kb + 4 * q + rr) * TILE + shared_feature
                    pair = cute.make_tensor(
                        raw.iterator + cute.assume(src, divby=2), cute.make_layout(2)
                    ).load()
                    for h in cutlass.range_constexpr(2):
                        pos = h + 2 * (rr // 2)
                        if cutlass.const_expr(B_OPERAND):
                            pos = 2 * h + rr // 2
                        vals[2 * pos + rr % 2] = pair[h]
                vf = vals.load()
                hi = vf.to(cutlass.BFloat16)
                hi_words = hi.bitcast(cutlass.Int32)
                for i in cutlass.range_constexpr(4):
                    wide[2 * i] = hi_words[i] << 16
                    wide[2 * i + 1] = hi_words[i] & -65536
                lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
                dst = word_slot * TILE * BK + (kb * (TILE // 16) + atom) * 256 + lane * 4
                cute.make_tensor(
                    packed.iterator + cute.assume(dst, divby=4), cute.make_layout(4)
                ).store(hi_words)
                cute.make_tensor(
                    packed.iterator + cute.assume(dst + 128, divby=4), cute.make_layout(4)
                ).store(lo.bitcast(cutlass.Int32))


@cute.jit
def split_to_words_owned(
    raw: cute.Tensor,
    packed: cute.Tensor,
    raw_slot: cutlass.Int32,
    word_slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    B_OPERAND: cutlass.Constexpr,
    KSTEP: cutlass.Constexpr,
    own: cute.Tensor,
    KEEP: cutlass.Constexpr,
):
    # Each 16-feature / K16 atom is split once by a warp. Its packed
    # BF16 words are written in the register order consumed by mma.sync.
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane // 4
    q = lane % 4
    vals = cute.make_rmem_tensor((8,), cutlass.Float32)
    wide = cute.make_rmem_tensor((8,), cutlass.Int32)
    for aa in cutlass.range_constexpr((TILE // 16) // (THREADS // 32)):
        atom = warp + aa * (THREADS // 32)
        feature = atom * 16 + 2 * g
        shared_feature = ((feature // 4) ^ (q * 2)) * 4 + feature % 4
        for kb in cutlass.range_constexpr(BK // 16):
            if cutlass.const_expr((KSTEP < 0) or (KSTEP == kb)):
                for rr in cutlass.range_constexpr(4):
                    src = raw_slot * TILE * BK + (16 * kb + 4 * q + rr) * TILE + shared_feature
                    pair = cute.make_tensor(
                        raw.iterator + cute.assume(src, divby=2), cute.make_layout(2)
                    ).load()
                    for h in cutlass.range_constexpr(2):
                        pos = h + 2 * (rr // 2)
                        if cutlass.const_expr(B_OPERAND):
                            pos = 2 * h + rr // 2
                        vals[2 * pos + rr % 2] = pair[h]
                vf = vals.load()
                hi = vf.to(cutlass.BFloat16)
                hi_words = hi.bitcast(cutlass.Int32)
                for i in cutlass.range_constexpr(4):
                    wide[2 * i] = hi_words[i] << 16
                    wide[2 * i + 1] = hi_words[i] & -65536
                lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
                dst = word_slot * TILE * BK + (kb * (TILE // 16) + atom) * 256 + lane * 4
                lo_words = lo.bitcast(cutlass.Int32)
                cute.make_tensor(
                    packed.iterator + cute.assume(dst, divby=4), cute.make_layout(4)
                ).store(hi_words)
                cute.make_tensor(
                    packed.iterator + cute.assume(dst + 128, divby=4), cute.make_layout(4)
                ).store(lo_words)
                if cutlass.const_expr(KEEP and aa == 0):
                    # The warp's first atom is one of the four it consumes:
                    # its words (hi, lo) for K16 step kb stay in registers.
                    cute.make_tensor(own.iterator + 8 * kb, cute.make_layout(4)).store(hi_words)
                    cute.make_tensor(own.iterator + 8 * kb + 4, cute.make_layout(4)).store(lo_words)


@cute.jit
def load_a_raw(
    raw: cute.Tensor,
    dst: cute.Tensor,
    raw_slot: cutlass.Int32,
    kb: cutlass.Int32,
    BM: cutlass.Constexpr,
    BK: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    warp, lane = tid // 32, tid % 32
    wm = warp % (BM // 32)
    g, q = lane // 4, lane % 4
    feature = wm * 32 + 4 * g
    shared_feature = ((feature // 4) ^ (q * 2)) * 4
    for rr in cutlass.range_constexpr(4):
        src = raw_slot * BM * BK + (16 * kb + 4 * q + rr) * BM + shared_feature
        v4 = cute.make_tensor(raw.iterator + cute.assume(src, divby=4), cute.make_layout(4)).load()
        for a in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(2):
                dst[8 * a + 2 * h + 4 * (rr // 2) + rr % 2] = v4[2 * a + h]


@cute.jit
def split_a(vals: cute.Tensor, ra: cute.Tensor, ral: cute.Tensor):
    vf = vals.load()
    hi = vf.to(cutlass.BFloat16)
    hi_words = hi.bitcast(cutlass.Int32)
    wide = cute.make_rmem_tensor((16,), cutlass.Int32)
    for i in cutlass.range_constexpr(8):
        wide[2 * i] = hi_words[i] << 16
        wide[2 * i + 1] = hi_words[i] & -65536
    lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
    cute.make_tensor(ra.iterator, cute.make_layout(16)).store(hi)
    cute.make_tensor(ral.iterator, cute.make_layout(16)).store(lo)


@cute.jit
def split_a_registers(
    raw: cute.Tensor,
    ra: cute.Tensor,
    ral: cute.Tensor,
    raw_slot: cutlass.Int32,
    kb: cutlass.Int32,
    BM: cutlass.Constexpr,
    BK: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    warp, lane = tid // 32, tid % 32
    wm = warp % (BM // 32)
    g, q = lane // 4, lane % 4
    feature = wm * 32 + 4 * g
    shared_feature = ((feature // 4) ^ (q * 2)) * 4
    vals = cute.make_rmem_tensor((16,), cutlass.Float32)
    for rr in cutlass.range_constexpr(4):
        src = raw_slot * BM * BK + (16 * kb + 4 * q + rr) * BM + shared_feature
        v4 = cute.make_tensor(raw.iterator + cute.assume(src, divby=4), cute.make_layout(4)).load()
        for a in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(2):
                vals[8 * a + 2 * h + 4 * (rr // 2) + rr % 2] = v4[2 * a + h]
    vf = vals.load()
    hi = vf.to(cutlass.BFloat16)
    hi_words = hi.bitcast(cutlass.Int32)
    wide = cute.make_rmem_tensor((16,), cutlass.Int32)
    for i in cutlass.range_constexpr(8):
        wide[2 * i] = hi_words[i] << 16
        wide[2 * i + 1] = hi_words[i] & -65536
    lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
    cute.make_tensor(ra.iterator, cute.make_layout(16)).store(hi)
    cute.make_tensor(ral.iterator, cute.make_layout(16)).store(lo)


@cute.kernel
def wgrad(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    SPLITS: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    AX: cutlass.Constexpr,
    AY: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    FULL_M: cutlass.Constexpr,
    FULL_N: cutlass.Constexpr,
    M_RASTER: cutlass.Constexpr,
    OWN: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, sector, split = cute.arch.block_idx()
    mi = bid // RASTER
    ni = sector * RASTER + bid % RASTER
    if cutlass.const_expr(M_RASTER):
        ni = bid // RASTER
        mi = sector * RASTER + bid % RASTER
    if (mi * BM < m) & (ni * BN < n):
        smem = cutlass.utils.SmemAllocator()
        ar = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((BM, BK, STAGES), stride=(1, BM, BM * BK)),
            byte_alignment=128,
        )
        br = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((BN, BK, STAGES), stride=(1, BN, BN * BK)),
            byte_alignment=128,
        )
        bw = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * BN * BK), byte_alignment=128)
        warp = tid // 32
        lane = tid % 32
        wm = warp % (BM // 32)
        wn = warp // (BM // 32)
        g = lane // 4
        q = lane % 4
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((1, 1, 1)),
        )
        ra = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
        ral = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
        rb = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
        rbl = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
        acc = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
        part = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
        if cutlass.const_expr(not MASKED):
            own = cute.make_rmem_tensor((16,), cutlass.Int32)
            av0 = cute.make_rmem_tensor((16,), cutlass.Float32)
            av1 = cute.make_rmem_tensor((16,), cutlass.Float32)
            rot = cutlass.Int32(0)
            if cutlass.const_expr(OWN):
                rot = wm
        acc.fill(0)
        part.fill(0)
        all_tiles = (r + BK - 1) // BK
        tiles_per_split = (all_tiles + SPLITS - 1) // SPLITS
        first_tile = split * tiles_per_split
        count = cutlass.Int32(0)
        if first_tile < all_tiles:
            count = all_tiles - first_tile
            if count > tiles_per_split:
                count = tiles_per_split
        # Zero-fill every row beyond this split's own reduction interval,
        # including work padded to the final 128-row unrolled group.
        assigned_rows = r
        split_end = (first_tile + count) * BK
        if split_end < assigned_rows:
            assigned_rows = split_end
        if cutlass.const_expr(MASKED):
            segment_live = cutlass.Boolean(True)
            segment_live = mask_segment_live(mask, first_tile * BK, assigned_rows)
            if cutlass.const_expr(not True) or segment_live:
                for stage in cutlass.range_constexpr(STAGES - 1):
                    k0 = (first_tile + stage) * BK
                    prefill_bits = mask_bk32_bits(mask, assigned_rows, k0)
                    prefill_live = prefill_bits != 0
                    if prefill_live:
                        stage_operand_bits(
                            dy,
                            prefill_bits,
                            ar,
                            m,
                            assigned_rows,
                            yld,
                            yoff,
                            mi * BM,
                            k0,
                            cutlass.Int32(stage),
                            BM,
                            BK,
                            THREADS,
                            AY,
                            FULL_M,
                        )
                        stage_operand_bits(
                            x,
                            prefill_bits,
                            br,
                            n,
                            assigned_rows,
                            xld,
                            xoff,
                            ni * BN,
                            k0,
                            cutlass.Int32(stage),
                            BN,
                            BK,
                            THREADS,
                            AX,
                            FULL_N,
                        )
                    # Empty commit groups retain the pipeline's logical age.
                    cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(STAGES - 2)
                cute.arch.sync_threads()
                current_live = mask_tile_live(mask, assigned_rows, first_tile * BK, BK)
                if current_live:
                    split_to_words(
                        br, bw, cutlass.Int32(0), cutlass.Int32(0), BN, BK, THREADS, True, -1
                    )
                for group in range((count + 3) // 4):
                    for sub in cutlass.range_constexpr(4):
                        kt = group * 4 + sub
                        cute.arch.cp_async_wait_group(STAGES - 3)
                        cute.arch.sync_threads()
                        slot = sub % 2
                        next_raw = (kt + 1) % STAGES
                        next_words = (sub + 1) % 2
                        future_raw = (kt + STAGES - 1) % STAGES
                        k0 = (first_tile + kt + STAGES - 1) * BK
                        next_live = mask_tile_live(
                            mask, assigned_rows, (first_tile + kt + 1) * BK, BK
                        )
                        future_bits = mask_bk32_bits(mask, assigned_rows, k0)
                        future_live = future_bits != 0
                        for kb in cutlass.range_constexpr(BK // 16):
                            if current_live:
                                split_a_registers(
                                    ar, ra, ral, kt % STAGES, cutlass.Int32(kb), BM, BK
                                )
                                masked_mma_words(
                                    mma,
                                    part,
                                    ra,
                                    ral,
                                    rb,
                                    rbl,
                                    bw,
                                    slot,
                                    cutlass.Int32(kb),
                                    BM,
                                    BN,
                                    BK,
                                )
                            if next_live:
                                split_to_words(
                                    br, bw, next_raw, next_words, BN, BK, THREADS, True, kb
                                )
                            if cutlass.const_expr(kb == 0):
                                if future_live:
                                    stage_operand_bits(
                                        dy,
                                        future_bits,
                                        ar,
                                        m,
                                        assigned_rows,
                                        yld,
                                        yoff,
                                        mi * BM,
                                        k0,
                                        future_raw,
                                        BM,
                                        BK,
                                        THREADS,
                                        AY,
                                        FULL_M,
                                    )
                                    stage_operand_bits(
                                        x,
                                        future_bits,
                                        br,
                                        n,
                                        assigned_rows,
                                        xld,
                                        xoff,
                                        ni * BN,
                                        k0,
                                        future_raw,
                                        BN,
                                        BK,
                                        THREADS,
                                        AX,
                                        FULL_N,
                                    )
                                cute.arch.cp_async_commit_group()
                        current_live = next_live
                    acc.store(acc.load() + part.load())
                    part.fill(0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
        else:
            # Three raw planes and two BF16 planes form a one-barrier pipeline.
            # Every warp contributes loading, splitting, and tensor-core work.
            for stage in cutlass.range_constexpr(STAGES - 1):
                k0 = (first_tile + stage) * BK
                stage_operand(
                    dy,
                    mask,
                    ar,
                    m,
                    assigned_rows,
                    yld,
                    yoff,
                    mi * BM,
                    k0,
                    cutlass.Int32(stage),
                    BM,
                    BK,
                    THREADS,
                    MASKED,
                    AY,
                    FULL_M,
                )
                stage_operand(
                    x,
                    mask,
                    br,
                    n,
                    assigned_rows,
                    xld,
                    xoff,
                    ni * BN,
                    k0,
                    cutlass.Int32(stage),
                    BN,
                    BK,
                    THREADS,
                    MASKED,
                    AX,
                    FULL_N,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(STAGES - 2)
            cute.arch.sync_threads()
            split_to_words_owned(
                br, bw, cutlass.Int32(0), cutlass.Int32(0), BN, BK, THREADS, True, -1, own, OWN
            )
            for group in range((count + 3) // 4):
                for sub in cutlass.range_constexpr(4):
                    kt = group * 4 + sub
                    cute.arch.cp_async_wait_group(STAGES - 3)
                    # Publishes this iteration's BF16 words and raw tile kt+1.
                    # Also protects both shared planes being reused this iteration.
                    cute.arch.sync_threads()
                    slot = sub % 2
                    next_raw = (kt + 1) % STAGES
                    next_words = (sub + 1) % 2
                    future_raw = (kt + STAGES - 1) % STAGES
                    k0 = (first_tile + kt + STAGES - 1) * BK
                    load_a_raw(ar, av0, kt % STAGES, cutlass.Int32(0), BM, BK)
                    load_a_raw(ar, av1, kt % STAGES, cutlass.Int32(1), BM, BK)
                    AV = [av0, av1]
                    for kb in cutlass.range_constexpr(BK // 16):
                        b_base = slot * BN * BK + kb * (BN // 16) * 256 + lane * 4
                        split_a(AV[kb], ra, ral)
                        for p in cutlass.range_constexpr(4):
                            # Column group p is atom 4*wn + (rot + p) % 4; group 0
                            # is the warp's own atom, held in registers.
                            if cutlass.const_expr(OWN and p == 0):
                                hi = cute.make_tensor(
                                    own.iterator + 8 * kb, cute.make_layout(4)
                                ).load()
                                lo = cute.make_tensor(
                                    own.iterator + 8 * kb + 4, cute.make_layout(4)
                                ).load()
                            else:
                                off = b_base + (4 * wn + (rot + p) % 4) * 256
                                hi = cute.make_tensor(
                                    bw.iterator + cute.assume(off, divby=4), cute.make_layout(4)
                                ).load()
                                lo = cute.make_tensor(
                                    bw.iterator + cute.assume(off + 128, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            cute.make_tensor(rb.iterator + p * 8, cute.make_layout(8)).store(
                                hi.bitcast(cutlass.BFloat16)
                            )
                            cute.make_tensor(rbl.iterator + p * 8, cute.make_layout(8)).store(
                                lo.bitcast(cutlass.BFloat16)
                            )
                        cute.gemm(mma, part, ra, rbl, part)
                        cute.gemm(mma, part, ral, rb, part)
                        cute.gemm(mma, part, ra, rb, part)
                        split_to_words_owned(
                            br, bw, next_raw, next_words, BN, BK, THREADS, True, kb, own, OWN
                        )
                        if cutlass.const_expr(kb == 0):
                            stage_operand(
                                dy,
                                mask,
                                ar,
                                m,
                                assigned_rows,
                                yld,
                                yoff,
                                mi * BM,
                                k0,
                                future_raw,
                                BM,
                                BK,
                                THREADS,
                                MASKED,
                                AY,
                                FULL_M,
                            )
                        if cutlass.const_expr(kb == BK // 16 - 1):
                            stage_operand(
                                x,
                                mask,
                                br,
                                n,
                                assigned_rows,
                                xld,
                                xoff,
                                ni * BN,
                                k0,
                                future_raw,
                                BN,
                                BK,
                                THREADS,
                                MASKED,
                                AX,
                                FULL_N,
                            )
                            cute.arch.cp_async_commit_group()
                acc.store(acc.load() + part.load())
                part.fill(0)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        output4 = cute.make_rmem_tensor((4,), cutlass.Float32)
        if cutlass.const_expr(FULL_M and FULL_N):
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    row = mi * BM + wm * 32 + 4 * g + 2 * a + v1
                    for p in cutlass.range_constexpr(4):
                        if cutlass.const_expr(MASKED):
                            col = ni * BN + wn * 64 + p * 16 + 4 * q
                        else:
                            col = ni * BN + wn * 64 + ((rot + p) % 4) * 16 + 4 * q
                        for e in cutlass.range_constexpr(4):
                            output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                        dst = cute.make_tensor(
                            out.iterator + cute.assume(split * m * n + row * n + col, divby=4),
                            cute.make_layout(4),
                        )
                        cute.autovec_copy(output4, dst)
        else:
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    row = mi * BM + wm * 32 + 4 * g + 2 * a + v1
                    if row < m:
                        for p in cutlass.range_constexpr(4):
                            if cutlass.const_expr(MASKED):
                                col = ni * BN + wn * 64 + p * 16 + 4 * q
                            else:
                                col = ni * BN + wn * 64 + ((rot + p) % 4) * 16 + 4 * q
                            if col < n:
                                for e in cutlass.range_constexpr(4):
                                    output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                                dst = cute.make_tensor(
                                    out.iterator
                                    + cute.assume(split * m * n + row * n + col, divby=4),
                                    cute.make_layout(4),
                                )
                                cute.autovec_copy(output4, dst)


@cute.kernel
def wgrad_streamk(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    edges: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    dp_waves: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    AX: cutlass.Constexpr,
    AY: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    FULL_M: cutlass.Constexpr,
    FULL_N: cutlass.Constexpr,
    CTAS: cutlass.Constexpr,
    OWN: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    cid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    ar = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout((BM, BK, STAGES), stride=(1, BM, BM * BK)),
        byte_alignment=128,
    )
    br = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout((BN, BK, STAGES), stride=(1, BN, BN * BK)),
        byte_alignment=128,
    )
    bw = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * BN * BK), byte_alignment=128)
    warp = tid // 32
    lane = tid % 32
    wm = warp % (BM // 32)
    wn = warp // (BM // 32)
    g = lane // 4
    q = lane % 4
    mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        cute.make_layout((1, 1, 1)),
    )
    ra = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
    ral = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
    rb = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
    rbl = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
    acc = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
    part = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
    if cutlass.const_expr(not MASKED):
        own = cute.make_rmem_tensor((16,), cutlass.Int32)
        rot = cutlass.Int32(0)
        if cutlass.const_expr(OWN):
            rot = wm
    av0 = cute.make_rmem_tensor((16,), cutlass.Float32)
    av1 = cute.make_rmem_tensor((16,), cutlass.Float32)
    all_tiles = (r + BK - 1) // BK
    m_tiles = (m + BM - 1) // BM
    n_tiles = (n + BN - 1) // BN
    # Preserve complete data-parallel waves so CTAs advance through K in
    # lockstep and share operand panels in L2. Stream only the ragged wave.
    dp_tiles = dp_waves * CTAS
    sk_tiles = m_tiles * n_tiles - dp_tiles
    total_work = cutlass.Int64(sk_tiles) * cutlass.Int64(all_tiles)
    work_begin = cutlass.Int32(cutlass.Int64(cid) * total_work // CTAS)
    work_end = cutlass.Int32(cutlass.Int64(cid + 1) * total_work // CTAS)
    first_output = work_begin // all_tiles
    last_output = (work_end - 1) // all_tiles
    segments = dp_waves
    if work_end > work_begin:
        segments = dp_waves + last_output - first_output + 1
    for seg in range(segments):
        tile_id = seg * CTAS + cid
        first_tile = cutlass.Int32(0)
        count = all_tiles
        edge_slot = cutlass.Int32(0)
        if seg >= dp_waves:
            local_id = first_output + seg - dp_waves
            tile_id = dp_tiles + local_id
            tile_begin = local_id * all_tiles
            start = work_begin
            if start < tile_begin:
                start = tile_begin
            stop = work_end
            if stop > tile_begin + all_tiles:
                stop = tile_begin + all_tiles
            first_tile = start - tile_begin
            count = stop - start
            if local_id != first_output:
                edge_slot = cutlass.Int32(1)
        # Exact N-raster enumeration, including a short final sector.
        sector = tile_id // (m_tiles * RASTER)
        sector_width = cutlass.Int32(RASTER)
        if (sector + 1) * RASTER > n_tiles:
            sector_width = n_tiles - sector * RASTER
        local_tile = tile_id - sector * m_tiles * RASTER
        mi = local_tile // sector_width
        ni = sector * RASTER + local_tile % sector_width
        complete = (first_tile == 0) & (count == all_tiles)
        acc.fill(0)
        part.fill(0)
        # Zero-fill every row beyond this split's own reduction interval,
        # including work padded to the final 128-row unrolled group.
        assigned_rows = r
        split_end = (first_tile + count) * BK
        if split_end < assigned_rows:
            assigned_rows = split_end
        if cutlass.const_expr(MASKED):
            segment_live = cutlass.Boolean(True)
            segment_live = mask_segment_live(mask, first_tile * BK, assigned_rows)
            if cutlass.const_expr(not True) or segment_live:
                for stage in cutlass.range_constexpr(STAGES - 1):
                    k0 = (first_tile + stage) * BK
                    prefill_bits = mask_bk32_bits(mask, assigned_rows, k0)
                    prefill_live = prefill_bits != 0
                    if prefill_live:
                        stage_operand_bits(
                            dy,
                            prefill_bits,
                            ar,
                            m,
                            assigned_rows,
                            yld,
                            yoff,
                            mi * BM,
                            k0,
                            cutlass.Int32(stage),
                            BM,
                            BK,
                            THREADS,
                            AY,
                            FULL_M,
                        )
                        stage_operand_bits(
                            x,
                            prefill_bits,
                            br,
                            n,
                            assigned_rows,
                            xld,
                            xoff,
                            ni * BN,
                            k0,
                            cutlass.Int32(stage),
                            BN,
                            BK,
                            THREADS,
                            AX,
                            FULL_N,
                        )
                    # Empty commit groups retain the pipeline's logical age.
                    cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(STAGES - 2)
                cute.arch.sync_threads()
                current_live = mask_tile_live(mask, assigned_rows, first_tile * BK, BK)
                if current_live:
                    split_to_words(
                        br, bw, cutlass.Int32(0), cutlass.Int32(0), BN, BK, THREADS, True, -1
                    )
                for group in range((count + 3) // 4):
                    for sub in cutlass.range_constexpr(4):
                        kt = group * 4 + sub
                        cute.arch.cp_async_wait_group(STAGES - 3)
                        cute.arch.sync_threads()
                        slot = sub % 2
                        next_raw = (kt + 1) % STAGES
                        next_words = (sub + 1) % 2
                        future_raw = (kt + STAGES - 1) % STAGES
                        k0 = (first_tile + kt + STAGES - 1) * BK
                        next_live = mask_tile_live(
                            mask, assigned_rows, (first_tile + kt + 1) * BK, BK
                        )
                        future_bits = mask_bk32_bits(mask, assigned_rows, k0)
                        future_live = future_bits != 0
                        if current_live:
                            load_a_raw(ar, av0, kt % STAGES, cutlass.Int32(0), BM, BK)
                            load_a_raw(ar, av1, kt % STAGES, cutlass.Int32(1), BM, BK)
                        AV = [av0, av1]
                        for kb in cutlass.range_constexpr(BK // 16):
                            if current_live:
                                split_a(AV[kb], ra, ral)
                                masked_mma_words(
                                    mma,
                                    part,
                                    ra,
                                    ral,
                                    rb,
                                    rbl,
                                    bw,
                                    slot,
                                    cutlass.Int32(kb),
                                    BM,
                                    BN,
                                    BK,
                                )
                            if next_live:
                                split_to_words(
                                    br, bw, next_raw, next_words, BN, BK, THREADS, True, kb
                                )
                            if cutlass.const_expr(kb == 0):
                                if future_live:
                                    stage_operand_bits(
                                        dy,
                                        future_bits,
                                        ar,
                                        m,
                                        assigned_rows,
                                        yld,
                                        yoff,
                                        mi * BM,
                                        k0,
                                        future_raw,
                                        BM,
                                        BK,
                                        THREADS,
                                        AY,
                                        FULL_M,
                                    )
                            if cutlass.const_expr(kb == BK // 16 - 1):
                                if future_live:
                                    stage_operand_bits(
                                        x,
                                        future_bits,
                                        br,
                                        n,
                                        assigned_rows,
                                        xld,
                                        xoff,
                                        ni * BN,
                                        k0,
                                        future_raw,
                                        BN,
                                        BK,
                                        THREADS,
                                        AX,
                                        FULL_N,
                                    )
                                cute.arch.cp_async_commit_group()
                        current_live = next_live
                    acc.store(acc.load() + part.load())
                    part.fill(0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
        else:
            # Three raw planes and two BF16 planes form a one-barrier pipeline.
            # Every warp contributes loading, splitting, and tensor-core work.
            for stage in cutlass.range_constexpr(STAGES - 1):
                k0 = (first_tile + stage) * BK
                stage_operand(
                    dy,
                    mask,
                    ar,
                    m,
                    assigned_rows,
                    yld,
                    yoff,
                    mi * BM,
                    k0,
                    cutlass.Int32(stage),
                    BM,
                    BK,
                    THREADS,
                    MASKED,
                    AY,
                    FULL_M,
                )
                stage_operand(
                    x,
                    mask,
                    br,
                    n,
                    assigned_rows,
                    xld,
                    xoff,
                    ni * BN,
                    k0,
                    cutlass.Int32(stage),
                    BN,
                    BK,
                    THREADS,
                    MASKED,
                    AX,
                    FULL_N,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(STAGES - 2)
            cute.arch.sync_threads()
            split_to_words_owned(
                br, bw, cutlass.Int32(0), cutlass.Int32(0), BN, BK, THREADS, True, -1, own, OWN
            )
            for group in range((count + 3) // 4):
                for sub in cutlass.range_constexpr(4):
                    kt = group * 4 + sub
                    cute.arch.cp_async_wait_group(STAGES - 3)
                    # Publishes this iteration's BF16 words and raw tile kt+1.
                    # Also protects both shared planes being reused this iteration.
                    cute.arch.sync_threads()
                    slot = sub % 2
                    next_raw = (kt + 1) % STAGES
                    next_words = (sub + 1) % 2
                    future_raw = (kt + STAGES - 1) % STAGES
                    k0 = (first_tile + kt + STAGES - 1) * BK
                    load_a_raw(ar, av0, kt % STAGES, cutlass.Int32(0), BM, BK)
                    load_a_raw(ar, av1, kt % STAGES, cutlass.Int32(1), BM, BK)
                    AV = [av0, av1]
                    for kb in cutlass.range_constexpr(BK // 16):
                        b_base = slot * BN * BK + kb * (BN // 16) * 256 + lane * 4
                        split_a(AV[kb], ra, ral)
                        for p in cutlass.range_constexpr(4):
                            # Column group p is atom 4*wn + (rot + p) % 4; group 0
                            # is the warp's own atom, held in registers.
                            if cutlass.const_expr(OWN and p == 0):
                                hi = cute.make_tensor(
                                    own.iterator + 8 * kb, cute.make_layout(4)
                                ).load()
                                lo = cute.make_tensor(
                                    own.iterator + 8 * kb + 4, cute.make_layout(4)
                                ).load()
                            else:
                                off = b_base + (4 * wn + (rot + p) % 4) * 256
                                hi = cute.make_tensor(
                                    bw.iterator + cute.assume(off, divby=4), cute.make_layout(4)
                                ).load()
                                lo = cute.make_tensor(
                                    bw.iterator + cute.assume(off + 128, divby=4),
                                    cute.make_layout(4),
                                ).load()
                            cute.make_tensor(rb.iterator + p * 8, cute.make_layout(8)).store(
                                hi.bitcast(cutlass.BFloat16)
                            )
                            cute.make_tensor(rbl.iterator + p * 8, cute.make_layout(8)).store(
                                lo.bitcast(cutlass.BFloat16)
                            )
                        cute.gemm(mma, part, ra, rbl, part)
                        cute.gemm(mma, part, ral, rb, part)
                        cute.gemm(mma, part, ra, rb, part)
                        split_to_words_owned(
                            br, bw, next_raw, next_words, BN, BK, THREADS, True, kb, own, OWN
                        )
                        if cutlass.const_expr(kb == 0):
                            stage_operand(
                                dy,
                                mask,
                                ar,
                                m,
                                assigned_rows,
                                yld,
                                yoff,
                                mi * BM,
                                k0,
                                future_raw,
                                BM,
                                BK,
                                THREADS,
                                MASKED,
                                AY,
                                FULL_M,
                            )
                        if cutlass.const_expr(kb == BK // 16 - 1):
                            stage_operand(
                                x,
                                mask,
                                br,
                                n,
                                assigned_rows,
                                xld,
                                xoff,
                                ni * BN,
                                k0,
                                future_raw,
                                BN,
                                BK,
                                THREADS,
                                MASKED,
                                AX,
                                FULL_N,
                            )
                            cute.arch.cp_async_commit_group()
                acc.store(acc.load() + part.load())
                part.fill(0)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        output4 = cute.make_rmem_tensor((4,), cutlass.Float32)
        if cutlass.const_expr(FULL_M and FULL_N):
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    local_row = wm * 32 + 4 * g + 2 * a + v1
                    row = mi * BM + local_row
                    for p in cutlass.range_constexpr(4):
                        if cutlass.const_expr(MASKED):
                            local_col = wn * 64 + p * 16 + 4 * q
                        else:
                            local_col = wn * 64 + ((rot + p) % 4) * 16 + 4 * q
                        col = ni * BN + local_col
                        for e in cutlass.range_constexpr(4):
                            output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                        if complete:
                            dst = cute.make_tensor(
                                out.iterator + cute.assume(row * n + col, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(output4, dst)
                        else:
                            edge_index = (
                                (2 * cid + edge_slot) * BM * BN + local_row * BN + local_col
                            )
                            dst = cute.make_tensor(
                                edges.iterator + cute.assume(edge_index, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(output4, dst)
        else:
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    local_row = wm * 32 + 4 * g + 2 * a + v1
                    row = mi * BM + local_row
                    if row < m:
                        for p in cutlass.range_constexpr(4):
                            if cutlass.const_expr(MASKED):
                                local_col = wn * 64 + p * 16 + 4 * q
                            else:
                                local_col = wn * 64 + ((rot + p) % 4) * 16 + 4 * q
                            col = ni * BN + local_col
                            if col < n:
                                for e in cutlass.range_constexpr(4):
                                    output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                                if complete:
                                    dst = cute.make_tensor(
                                        out.iterator + cute.assume(row * n + col, divby=4),
                                        cute.make_layout(4),
                                    )
                                    cute.autovec_copy(output4, dst)
                                else:
                                    edge_index = (
                                        (2 * cid + edge_slot) * BM * BN + local_row * BN + local_col
                                    )
                                    dst = cute.make_tensor(
                                        edges.iterator + cute.assume(edge_index, divby=4),
                                        cute.make_layout(4),
                                    )
                                    cute.autovec_copy(output4, dst)


@cute.kernel
def fixup_streamk(
    edges: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    dp_waves: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    CTAS: cutlass.Constexpr,
    PARTS: cutlass.Constexpr,
    EMPTY_OWNERS: cutlass.Constexpr,
    FULL_M: cutlass.Constexpr,
    FULL_N: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    local_id = cta // PARTS
    piece = cta % PARTS
    all_tiles = (r + BK - 1) // BK
    m_tiles = (m + BM - 1) // BM
    n_tiles = (n + BN - 1) // BN
    dp_tiles = dp_waves * CTAS
    tile_id = dp_tiles + local_id
    total_work = cutlass.Int64(m_tiles * n_tiles - dp_tiles) * cutlass.Int64(all_tiles)
    first_work = cutlass.Int64(local_id) * cutlass.Int64(all_tiles)
    last_work = first_work + cutlass.Int64(all_tiles) - 1
    first_cta = cutlass.Int32(((first_work + 1) * CTAS - 1) // total_work)
    last_cta = cutlass.Int32(((last_work + 1) * CTAS - 1) // total_work)
    if first_cta != last_cta:
        sector = tile_id // (m_tiles * RASTER)
        sector_width = cutlass.Int32(RASTER)
        if (sector + 1) * RASTER > n_tiles:
            sector_width = n_tiles - sector * RASTER
        local_tile = tile_id - sector * m_tiles * RASTER
        mi = local_tile // sector_width
        ni = sector * RASTER + local_tile % sector_width
        VECTORS = BM * BN // (256 * 4 * PARTS)
        values = cute.make_rmem_tensor((4, VECTORS), cutlass.Float32)
        values.fill(0)
        if cutlass.const_expr(EMPTY_OWNERS):
            for owner in range(first_cta, last_cta + 1):
                owner_begin = cutlass.Int32(cutlass.Int64(owner) * total_work // CTAS)
                owner_end = cutlass.Int32(cutlass.Int64(owner + 1) * total_work // CTAS)
                # A short reduction can leave a Stream-K CTA with an empty work
                # interval. Such a CTA writes no edge plane, so the fixup must not
                # consume its poison-filled scratch slot.
                if owner_end > owner_begin:
                    owner_first = owner_begin // all_tiles
                    edge_slot = cutlass.Int32(0)
                    if local_id != owner_first:
                        edge_slot = cutlass.Int32(1)
                    owner_base = (2 * owner + edge_slot) * BM * BN
                    if cutlass.const_expr(FULL_M and FULL_N):
                        for v in cutlass.range_constexpr(VECTORS):
                            local_index = (tid + (piece * VECTORS + v) * 256) * 4
                            src = cute.make_tensor(
                                edges.iterator + cute.assume(owner_base + local_index, divby=4),
                                cute.make_layout(4),
                            )
                            values[None, v].store(values[None, v].load() + src.load())
                    else:
                        for v in cutlass.range_constexpr(VECTORS):
                            local_index = (tid + (piece * VECTORS + v) * 256) * 4
                            row = mi * BM + local_index // BN
                            col = ni * BN + local_index % BN
                            if (row < m) & (col < n):
                                src = cute.make_tensor(
                                    edges.iterator + cute.assume(owner_base + local_index, divby=4),
                                    cute.make_layout(4),
                                )
                                values[None, v].store(values[None, v].load() + src.load())
        else:
            # With at least one work unit per CTA, retain the original direct
            # scratch-read loop so the hot specialization has no owner-end test.
            for owner in range(first_cta, last_cta + 1):
                owner_begin = cutlass.Int32(cutlass.Int64(owner) * total_work // CTAS)
                owner_first = owner_begin // all_tiles
                edge_slot = cutlass.Int32(0)
                if local_id != owner_first:
                    edge_slot = cutlass.Int32(1)
                owner_base = (2 * owner + edge_slot) * BM * BN
                if cutlass.const_expr(FULL_M and FULL_N):
                    for v in cutlass.range_constexpr(VECTORS):
                        local_index = (tid + (piece * VECTORS + v) * 256) * 4
                        src = cute.make_tensor(
                            edges.iterator + cute.assume(owner_base + local_index, divby=4),
                            cute.make_layout(4),
                        )
                        values[None, v].store(values[None, v].load() + src.load())
                else:
                    for v in cutlass.range_constexpr(VECTORS):
                        local_index = (tid + (piece * VECTORS + v) * 256) * 4
                        row = mi * BM + local_index // BN
                        col = ni * BN + local_index % BN
                        if (row < m) & (col < n):
                            src = cute.make_tensor(
                                edges.iterator + cute.assume(owner_base + local_index, divby=4),
                                cute.make_layout(4),
                            )
                            values[None, v].store(values[None, v].load() + src.load())
        if cutlass.const_expr(FULL_M and FULL_N):
            for v in cutlass.range_constexpr(VECTORS):
                local_index = (tid + (piece * VECTORS + v) * 256) * 4
                row = mi * BM + local_index // BN
                col = ni * BN + local_index % BN
                dst = cute.make_tensor(
                    out.iterator + cute.assume(row * n + col, divby=4), cute.make_layout(4)
                )
                cute.autovec_copy(values[None, v], dst)
        else:
            for v in cutlass.range_constexpr(VECTORS):
                local_index = (tid + (piece * VECTORS + v) * 256) * 4
                row = mi * BM + local_index // BN
                col = ni * BN + local_index % BN
                if (row < m) & (col < n):
                    dst = cute.make_tensor(
                        out.iterator + cute.assume(row * n + col, divby=4), cute.make_layout(4)
                    )
                    cute.autovec_copy(values[None, v], dst)


@cute.kernel
def reduce_partials(
    tmp: cute.Tensor, out: cute.Tensor, elements: cutlass.Int32, SPLITS: cutlass.Constexpr
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = bid * 1024 + tid * 4
    if idx < elements:
        values = cute.make_rmem_tensor((4,), cutlass.Float32)
        values.fill(0)
        for s in cutlass.range_constexpr(SPLITS):
            src = cute.make_tensor(
                tmp.iterator + cute.assume(s * elements + idx, divby=4), cute.make_layout(4)
            )
            values.store(values.load() + src.load())
        dst = cute.make_tensor(out.iterator + cute.assume(idx, divby=4), cute.make_layout(4))
        cute.autovec_copy(values, dst)


@cute.jit
def stage_slim_operand(
    src: cute.Tensor,
    mask: cute.Tensor,
    raw: cute.Tensor,
    width: cutlass.Int32,
    rows: cutlass.Int32,
    ld: cutlass.Int32,
    off: cutlass.Int32,
    feature0: cutlass.Int32,
    row0: cutlass.Int32,
    slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    ALIGNED: cutlass.Constexpr,
    FULL_FEATURE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    CHUNKS = min(TILE // 4, 8)
    ROWS_PER_GROUP = THREADS // CHUNKS
    base_chunk = tid % CHUNKS
    for kg in cutlass.range_constexpr(BK // ROWS_PER_GROUP):
        k = tid // CHUNKS + kg * ROWS_PER_GROUP
        row = row0 + k
        row_valid = row < rows
        if cutlass.const_expr(MASKED):
            if row_valid:
                row_valid = mask[row] != 0
        # Source addresses stay inside the logical view even for zero-byte copies.
        # The row test and row-stride product are shared by every feature vector.
        row_base = off + cutlass.min(row, rows - 1) * ld
        for v in cutlass.range_constexpr(TILE // (4 * CHUNKS)):
            f = 4 * (base_chunk + v * CHUNKS)
            feature = feature0 + f
            valid = row_valid
            source_feature = feature
            if cutlass.const_expr(not FULL_FEATURE):
                valid = valid & (feature < width)
                source_feature = cutlass.min(feature, width - 4)
            shared_f = ((f // 4) ^ ((((k // 4) % 4) * 2) % (TILE // 4))) * 4
            dst_index = slot * TILE * BK + k * TILE + shared_f
            src_index = row_base + source_feature
            if cutlass.const_expr(ALIGNED):
                prims.cp_async_shared_global(
                    raw.iterator + cute.assume(dst_index, divby=4),
                    src.iterator + cute.assume(src_index, divby=4),
                    16,
                    _LCM.CG,
                    cp_size=cutlass.Int32(cutlass.select_(valid, 16, 0)),
                )
            else:
                for j in cutlass.range_constexpr(4):
                    val = cutlass.Float32(0)
                    if valid:
                        val = src[src_index + j]
                    raw[shared_f + j, k, slot] = val


@cute.jit
def split_slim_b(
    raw: cute.Tensor,
    packed: cute.Tensor,
    raw_slot: cutlass.Int32,
    word_slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    B_OPERAND: cutlass.Constexpr,
    KSTEP: cutlass.Constexpr,
):
    # Each 16-feature / K16 atom is split once by a warp. Its packed
    # BF16 words are written in the register order consumed by mma.sync.
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane // 4
    q = lane % 4
    vals = cute.make_rmem_tensor((8,), cutlass.Float32)
    wide = cute.make_rmem_tensor((8,), cutlass.Int32)
    if warp < TILE // 16:
        atom = warp
        feature = atom * 16 + 2 * g
        shared_feature = ((feature // 4) ^ ((q * 2) % (TILE // 4))) * 4 + feature % 4
        for kb in cutlass.range_constexpr(BK // 16):
            if cutlass.const_expr((KSTEP < 0) or (KSTEP == kb)):
                for rr in cutlass.range_constexpr(4):
                    src = raw_slot * TILE * BK + (16 * kb + 4 * q + rr) * TILE + shared_feature
                    pair = cute.make_tensor(
                        raw.iterator + cute.assume(src, divby=2), cute.make_layout(2)
                    ).load()
                    for h in cutlass.range_constexpr(2):
                        pos = h + 2 * (rr // 2)
                        if cutlass.const_expr(B_OPERAND):
                            pos = 2 * h + rr // 2
                        vals[2 * pos + rr % 2] = pair[h]
                vf = vals.load()
                hi = vf.to(cutlass.BFloat16)
                hi_words = hi.bitcast(cutlass.Int32)
                for i in cutlass.range_constexpr(4):
                    wide[2 * i] = hi_words[i] << 16
                    wide[2 * i + 1] = hi_words[i] & -65536
                lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
                dst = word_slot * TILE * BK + (kb * (TILE // 16) + atom) * 256 + lane * 4
                cute.make_tensor(
                    packed.iterator + cute.assume(dst, divby=4), cute.make_layout(4)
                ).store(hi_words)
                cute.make_tensor(
                    packed.iterator + cute.assume(dst + 128, divby=4), cute.make_layout(4)
                ).store(lo.bitcast(cutlass.Int32))


@cute.kernel
def wgrad_slim(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    SPLITS: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    AX: cutlass.Constexpr,
    AY: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    FULL_M: cutlass.Constexpr,
    FULL_N: cutlass.Constexpr,
    M_RASTER: cutlass.Constexpr,
    TRANSPOSE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, sector, split = cute.arch.block_idx()
    mi = bid // RASTER
    ni = sector * RASTER + bid % RASTER
    if cutlass.const_expr(M_RASTER):
        ni = bid // RASTER
        mi = sector * RASTER + bid % RASTER
    if (mi * BM < m) & (ni * BN < n):
        smem = cutlass.utils.SmemAllocator()
        ar = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((BM, BK, STAGES), stride=(1, BM, BM * BK)),
            byte_alignment=128,
        )
        br = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((BN, BK, STAGES), stride=(1, BN, BN * BK)),
            byte_alignment=128,
        )
        bw = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * BN * BK), byte_alignment=128)
        warp = tid // 32
        lane = tid % 32
        wm = warp % (BM // 32)
        wn = warp // (BM // 32)
        g = lane // 4
        q = lane % 4
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((1, 1, 1)),
        )
        ra = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
        ral = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
        rb = mma.make_fragment_B(mma.partition_shape_B((BN, 16)))
        rbl = mma.make_fragment_B(mma.partition_shape_B((BN, 16)))
        acc = mma.make_fragment_C(mma.partition_shape_C((32, BN)))
        part = mma.make_fragment_C(mma.partition_shape_C((32, BN)))
        acc.fill(0)
        part.fill(0)
        all_tiles = (r + BK - 1) // BK
        promotion_groups = (all_tiles + 3) // 4
        tiles_per_split = 4 * ((promotion_groups + SPLITS - 1) // SPLITS)
        first_tile = split * tiles_per_split
        count = cutlass.Int32(0)
        if first_tile < all_tiles:
            count = all_tiles - first_tile
            if count > tiles_per_split:
                count = tiles_per_split
        # Zero-fill every row beyond this split's own reduction interval,
        # including work padded to the final 128-row unrolled group.
        assigned_rows = r
        split_end = (first_tile + count) * BK
        if split_end < assigned_rows:
            assigned_rows = split_end
        # A dead segment still writes its zero result or edge partial below.
        # Every warp scans the same immutable mask interval, so this branch is
        # uniform across the CTA without publishing a shared-memory flag.
        segment_live = cutlass.Boolean(True)
        if cutlass.const_expr(MASKED):
            segment_live = mask_segment_live(mask, first_tile * BK, assigned_rows)
        if cutlass.const_expr(not MASKED) or segment_live:
            # Three raw planes and two BF16 planes form a one-barrier pipeline.
            # Every warp contributes loading, splitting, and tensor-core work.
            for stage in cutlass.range_constexpr(STAGES - 1):
                k0 = (first_tile + stage) * BK
                stage_slim_operand(
                    dy,
                    mask,
                    ar,
                    m,
                    assigned_rows,
                    yld,
                    yoff,
                    mi * BM,
                    k0,
                    cutlass.Int32(stage),
                    BM,
                    BK,
                    THREADS,
                    MASKED,
                    AY,
                    FULL_M,
                )
                stage_slim_operand(
                    x,
                    mask,
                    br,
                    n,
                    assigned_rows,
                    xld,
                    xoff,
                    ni * BN,
                    k0,
                    cutlass.Int32(stage),
                    BN,
                    BK,
                    THREADS,
                    MASKED,
                    AX,
                    FULL_N,
                )
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(STAGES - 2)
            cute.arch.sync_threads()
            split_slim_b(br, bw, cutlass.Int32(0), cutlass.Int32(0), BN, BK, THREADS, True, -1)
            for group in range((count + 3) // 4):
                for sub in cutlass.range_constexpr(4):
                    kt = group * 4 + sub
                    cute.arch.cp_async_wait_group(STAGES - 3)
                    # Publishes this iteration's BF16 words and raw tile kt+1.
                    # Also protects both shared planes being reused this iteration.
                    cute.arch.sync_threads()
                    slot = sub % 2
                    next_raw = (kt + 1) % STAGES
                    next_words = (sub + 1) % 2
                    future_raw = (kt + STAGES - 1) % STAGES
                    k0 = (first_tile + kt + STAGES - 1) * BK
                    for kb in cutlass.range_constexpr(BK // 16):
                        b_base = slot * BN * BK + kb * (BN // 16) * 256 + lane * 4
                        split_a_registers(ar, ra, ral, (kt % STAGES), cutlass.Int32(kb), BM, BK)
                        for p in cutlass.range_constexpr(BN // 16):
                            off = b_base + (4 * wn + p) * 256
                            hi = cute.make_tensor(
                                bw.iterator + cute.assume(off, divby=4), cute.make_layout(4)
                            ).load()
                            lo = cute.make_tensor(
                                bw.iterator + cute.assume(off + 128, divby=4), cute.make_layout(4)
                            ).load()
                            cute.make_tensor(rb.iterator + p * 8, cute.make_layout(8)).store(
                                hi.bitcast(cutlass.BFloat16)
                            )
                            cute.make_tensor(rbl.iterator + p * 8, cute.make_layout(8)).store(
                                lo.bitcast(cutlass.BFloat16)
                            )
                        cute.gemm(mma, part, ra, rbl, part)
                        cute.gemm(mma, part, ral, rb, part)
                        cute.gemm(mma, part, ra, rb, part)
                        split_slim_b(br, bw, next_raw, next_words, BN, BK, THREADS, True, kb)
                        if cutlass.const_expr(kb == 0):
                            stage_slim_operand(
                                dy,
                                mask,
                                ar,
                                m,
                                assigned_rows,
                                yld,
                                yoff,
                                mi * BM,
                                k0,
                                future_raw,
                                BM,
                                BK,
                                THREADS,
                                MASKED,
                                AY,
                                FULL_M,
                            )
                            stage_slim_operand(
                                x,
                                mask,
                                br,
                                n,
                                assigned_rows,
                                xld,
                                xoff,
                                ni * BN,
                                k0,
                                future_raw,
                                BN,
                                BK,
                                THREADS,
                                MASKED,
                                AX,
                                FULL_N,
                            )
                            cute.arch.cp_async_commit_group()
                acc.store(acc.load() + part.load())
                part.fill(0)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        output4 = cute.make_rmem_tensor((4,), cutlass.Float32)
        for a in cutlass.range_constexpr(2):
            for v1 in cutlass.range_constexpr(2):
                row = mi * BM + wm * 32 + 4 * g + 2 * a + v1
                if row < m:
                    for p in cutlass.range_constexpr(BN // 16):
                        col = ni * BN + wn * BN + p * 16 + 4 * q
                        if col < n:
                            for e in cutlass.range_constexpr(4):
                                output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                            if cutlass.const_expr(TRANSPOSE):
                                # Every split stores in the caller's original order.
                                for e in cutlass.range_constexpr(4):
                                    out[split * m * n + (col + e) * m + row] = output4[e]
                            else:
                                dst = cute.make_tensor(
                                    out.iterator
                                    + cute.assume(split * m * n + row * n + col, divby=4),
                                    cute.make_layout(4),
                                )
                                cute.autovec_copy(output4, dst)


@cute.kernel
def wgrad_small_r(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    MASKED: cutlass.Constexpr,
    AX: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    idx = bid * 1024 + tid * 4
    if idx < m * n:
        # N is a multiple of four, so this vector stays within one output row.
        row, col = idx // n, idx % n
        acc = cute.make_rmem_tensor((4,), cutlass.Float32)
        acc.fill(cutlass.Float32(0))
        for k in cutlass.range_constexpr(8):
            if k < r:
                live = cutlass.Boolean(True)
                if cutlass.const_expr(MASKED):
                    live = mask[k] != 0
                if live:
                    # Operand loads are inside the live-row guard, including DY.
                    aval = dy[yoff + k * yld + row]
                    src = xoff + k * xld + col
                    if cutlass.const_expr(AX):
                        x4 = cute.make_tensor(
                            x.iterator + cute.assume(src, divby=4), cute.make_layout(4)
                        ).load()
                        for e in cutlass.range_constexpr(4):
                            acc[e] = cute.fma(aval, x4[e], acc[e])
                    else:
                        for e in cutlass.range_constexpr(4):
                            acc[e] = cute.fma(aval, x[src + e], acc[e])
        dst = cute.make_tensor(out.iterator + cute.assume(idx, divby=4), cute.make_layout(4))
        cute.autovec_copy(acc, dst)


@cute.jit
def launch_small_r(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    CFG: cutlass.Constexpr,
    stream,
):
    _, MASKED, AX = CFG
    wgrad_small_r(x, dy, mask, out, m, n, r, xld, xoff, yld, yoff, MASKED, AX).launch(
        grid=((m * n - 1) // 1024 + 1, 1, 1), block=(256, 1, 1), stream=stream
    )


@cute.jit
def launch_slim(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    tmp: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    CFG: cutlass.Constexpr,
    stream,
):
    (
        _,
        BM,
        BN,
        BK,
        THREADS,
        SPLITS,
        STAGES,
        MASKED,
        AX,
        AY,
        RASTER,
        FULL_M,
        FULL_N,
        M_RASTER,
        TRANSPOSE,
    ) = CFG
    wgrad_slim(
        x,
        dy,
        mask,
        tmp,
        m,
        n,
        r,
        xld,
        xoff,
        yld,
        yoff,
        BM,
        BN,
        BK,
        THREADS,
        SPLITS,
        STAGES,
        MASKED,
        AX,
        AY,
        RASTER,
        FULL_M,
        FULL_N,
        M_RASTER,
        TRANSPOSE,
    ).launch(
        grid=(
            (((n + BN - 1) // BN) if M_RASTER else ((m + BM - 1) // BM)) * RASTER,
            ((m + BM * RASTER - 1) // (BM * RASTER))
            if M_RASTER
            else ((n + BN * RASTER - 1) // (BN * RASTER)),
            SPLITS,
        ),
        block=(THREADS, 1, 1),
        stream=stream,
    )
    if cutlass.const_expr(SPLITS > 1):
        reduce_partials(tmp, out, m * n, SPLITS).launch(
            grid=((m * n + 1023) // 1024, 1, 1), block=(256, 1, 1), stream=stream
        )


def _run_slim(x, dy, row_mask, variant, m, n, r, x_ld, x_off, dy_ld, dy_off, dw):
    transpose = m < n
    if transpose:
        x, dy = dy, x
        x_ld, dy_ld = dy_ld, x_ld
        x_off, dy_off = dy_off, x_off
        m, n = n, m
    BM, BK = (128 if m >= 128 else 64), 32
    BN = 16 if n <= 16 else 32 if n <= 32 else 64
    threads = 128
    stages = 4
    props = torch.cuda.get_device_properties(x.device)
    tiles = ((m + BM - 1) // BM) * ((n + BN - 1) // BN)
    smem_bytes = 4 * stages * (BM + BN) * BK + 8 * BN * BK
    resident_ctas = max(1, props.shared_memory_per_multiprocessor // smem_bytes)
    target_ctas = props.multi_processor_count * resident_ctas
    target_splits = min(max(1, target_ctas // tiles), max(1, 2147483647 // (m * n)))
    k_tiles = (r + BK - 1) // BK
    promotion_groups = (k_tiles + 3) // 4
    groups_per_split = (promotion_groups + target_splits - 1) // target_splits
    splits = (promotion_groups + groups_per_split - 1) // groups_per_split
    if smem_bytes > props.shared_memory_per_block_optin:
        raise RuntimeError("insufficient shared memory")
    m_raster = m > 2 * n
    base_raster = 8 if m_raster else 4
    raster = min(base_raster, ((m + BM - 1) // BM) if m_raster else ((n + BN - 1) // BN))
    cfg = (
        "SLIM",
        BM,
        BN,
        BK,
        threads,
        splits,
        stages,
        int(variant) == 3,
        x_off % 4 == 0,
        dy_off % 4 == 0,
        raster,
        m % BM == 0,
        n % BN == 0,
        m_raster,
        transpose,
    )
    tmp = (
        dw.view(-1)
        if splits == 1
        else torch.empty((splits * m * n,), device=x.device, dtype=torch.float32)
    )
    tensors = tuple(
        from_dlpack(
            t, assumed_align=16, use_32bit_stride=True, enable_tvm_ffi=True
        ).mark_layout_dynamic(leading_dim=0)
        for t in (x, dy, row_mask, dw.view(-1), tmp)
    )
    scalars = tuple(cutlass.Int32(v) for v in (m, n, r, x_ld, x_off, dy_ld, dy_off))
    if cfg not in _compiled:
        _compiled[cfg] = cute.compile(
            launch_slim, *tensors, *scalars, cfg, make_fake_stream(), options="--enable-tvm-ffi"
        )
    _compiled[cfg](*tensors, *scalars, torch.cuda.current_stream(x.device).cuda_stream)


@cute.jit
def stage_operand_b_ldmatrix(
    src: cute.Tensor,
    mask: cute.Tensor,
    raw: cute.Tensor,
    width: cutlass.Int32,
    rows: cutlass.Int32,
    ld: cutlass.Int32,
    off: cutlass.Int32,
    feature0: cutlass.Int32,
    row0: cutlass.Int32,
    slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    ALIGNED: cutlass.Constexpr,
    FULL_FEATURE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    CHUNKS = min(TILE // 4, THREADS // BK)
    k, base_chunk = tid // CHUNKS, tid % CHUNKS
    row = row0 + k
    row_valid = row < rows
    if cutlass.const_expr(MASKED):
        if row_valid:
            row_valid = mask[row] != 0
    # Source addresses stay inside the logical view even for zero-byte copies.
    # The row test and row-stride product are shared by every feature vector.
    row_base = off + cutlass.min(row, rows - 1) * ld
    for v in cutlass.range_constexpr(TILE // (4 * CHUNKS)):
        f = 4 * (base_chunk + v * CHUNKS)
        feature = feature0 + f
        valid = row_valid
        source_feature = feature
        if cutlass.const_expr(not FULL_FEATURE):
            valid = valid & (feature < width)
            source_feature = cutlass.min(feature, width - 4)
        shared_f = ((f // 4) ^ (((k // 2) % 2) * 4) ^ (((k // 4) % 2) * 2)) * 4
        dst_index = slot * TILE * BK + k * TILE + shared_f
        src_index = row_base + source_feature
        if cutlass.const_expr(ALIGNED):
            prims.cp_async_shared_global(
                raw.iterator + cute.assume(dst_index, divby=4),
                src.iterator + cute.assume(src_index, divby=4),
                16,
                _LCM.CG,
                cp_size=cutlass.Int32(cutlass.select_(valid, 16, 0)),
            )
        else:
            for j in cutlass.range_constexpr(4):
                val = cutlass.Float32(0)
                if valid:
                    val = src[src_index + j]
                raw[shared_f + j, k, slot] = val


@cute.jit
def split_b_ldmatrix(
    raw: cute.Tensor,
    packed: cute.Tensor,
    raw_slot: cutlass.Int32,
    word_slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    KSTEP: cutlass.Constexpr,
):
    # A non-transposed LDSM transports fp32 bits without numerical conversion.
    # Two x4 copies give a producer one N coordinate and eight interleaved K's.
    tid, _, _ = cute.arch.thread_idx()
    warp, lane = tid // 32, tid % 32
    matrix, row = lane // 8, lane % 8
    g, q = lane // 4, lane % 4
    ldsm = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    even = cute.make_rmem_tensor((4,), cutlass.Float32)
    odd = cute.make_rmem_tensor((4,), cutlass.Float32)
    vals = cute.make_rmem_tensor((8,), cutlass.Float32)
    wide = cute.make_rmem_tensor((8,), cutlass.Int32)
    for aa in cutlass.range_constexpr((TILE // 16) // (THREADS // 32)):
        atom = warp + aa * (THREADS // 32)
        feature = atom * 16 + 4 * (row // 2)
        # The destination lane owns N=4*(g//2)+q and K mod 4=2*(g%2).
        packed_n = 4 * (g // 2) + q
        half_k = g % 2
        packed_matrix = 2 * (packed_n % 2) + half_k
        packed_row = (packed_n // 2) ^ (2 * half_k + 4 * (packed_n % 2))
        for kb in cutlass.range_constexpr(BK // 16):
            if cutlass.const_expr((KSTEP < 0) or (KSTEP == kb)):
                for u in cutlass.range_constexpr(2):
                    k = 2 * (row % 2) + 4 * matrix + u
                    shared_f = ((feature // 4) ^ (((k // 2) % 2) * 4) ^ (((k // 4) % 2) * 2)) * 4
                    src = raw_slot * TILE * BK + (16 * kb + k) * TILE + shared_f
                    source = cute.make_tensor(
                        cute.recast_ptr(
                            raw.iterator + cute.assume(src, divby=4), dtype=cutlass.BFloat16
                        ),
                        cute.make_layout(8),
                    )
                    if cutlass.const_expr(u == 0):
                        dest = cute.make_tensor(
                            cute.recast_ptr(even.iterator, dtype=cutlass.BFloat16),
                            cute.make_layout(8),
                        )
                        cute.copy(ldsm, source, dest)
                    else:
                        dest = cute.make_tensor(
                            cute.recast_ptr(odd.iterator, dtype=cutlass.BFloat16),
                            cute.make_layout(8),
                        )
                        cute.copy(ldsm, source, dest)
                for j in cutlass.range_constexpr(4):
                    vals[2 * j] = even[j]
                    vals[2 * j + 1] = odd[j]
                vf = vals.load()
                hi = vf.to(cutlass.BFloat16)
                hi_words = hi.bitcast(cutlass.Int32)
                for i in cutlass.range_constexpr(4):
                    wide[2 * i] = hi_words[i] << 16
                    wide[2 * i + 1] = hi_words[i] & -65536
                lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
                # A row permutation preserves conflict-free STS128 transactions.
                dst = (
                    word_slot * TILE * BK
                    + (kb * (TILE // 16) + atom) * 256
                    + packed_matrix * 32
                    + packed_row * 4
                )
                cute.make_tensor(
                    packed.iterator + cute.assume(dst, divby=4), cute.make_layout(4)
                ).store(hi_words)
                cute.make_tensor(
                    packed.iterator + cute.assume(dst + 128, divby=4), cute.make_layout(4)
                ).store(lo.bitcast(cutlass.Int32))


@cute.jit
def load_b_ldmatrix(
    packed: cute.Tensor,
    rb: cute.Tensor,
    rbl: cute.Tensor,
    slot: cutlass.Int32,
    kb: cutlass.Int32,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    BM: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    warp, lane = tid // 32, tid % 32
    wn = warp // (BM // 32)
    matrix, row = lane // 8, lane % 8
    packed_row = row ^ (2 * (matrix % 2) + 4 * (matrix // 2))
    b_base = slot * BN * BK + kb * (BN // 16) * 256 + matrix * 32 + packed_row * 4
    ldsm = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    for p in cutlass.range_constexpr(4):
        off = b_base + (4 * wn + p) * 256
        hi = cute.make_tensor(
            cute.recast_ptr(packed.iterator + cute.assume(off, divby=4), dtype=cutlass.BFloat16),
            cute.make_layout(8),
        )
        lo = cute.make_tensor(
            cute.recast_ptr(
                packed.iterator + cute.assume(off + 128, divby=4), dtype=cutlass.BFloat16
            ),
            cute.make_layout(8),
        )
        dst_hi = cute.make_tensor(rb.iterator + p * 8, cute.make_layout(8))
        dst_lo = cute.make_tensor(rbl.iterator + p * 8, cute.make_layout(8))
        cute.copy(ldsm, hi, dst_hi)
        cute.copy(ldsm, lo, dst_lo)


@cute.kernel
def wgrad_ldmatrix_barrier(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    SPLITS: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    AX: cutlass.Constexpr,
    AY: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    FULL_M: cutlass.Constexpr,
    FULL_N: cutlass.Constexpr,
    M_RASTER: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, sector, split = cute.arch.block_idx()
    mi = bid // RASTER
    ni = sector * RASTER + bid % RASTER
    if cutlass.const_expr(M_RASTER):
        ni = bid // RASTER
        mi = sector * RASTER + bid % RASTER
    if (mi * BM < m) & (ni * BN < n):
        smem = cutlass.utils.SmemAllocator()
        ar = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((BM, BK, STAGES), stride=(1, BM, BM * BK)),
            byte_alignment=128,
        )
        br = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((BN, BK, STAGES), stride=(1, BN, BN * BK)),
            byte_alignment=128,
        )
        bw = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * BN * BK), byte_alignment=128)
        warp = tid // 32
        lane = tid % 32
        wm = warp % (BM // 32)
        wn = warp // (BM // 32)
        g = lane // 4
        q = lane % 4
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((1, 1, 1)),
        )
        ra = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
        ral = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
        rb = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
        rbl = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
        acc = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
        part = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
        av0 = cute.make_rmem_tensor((16,), cutlass.Float32)
        acc.fill(0)
        part.fill(0)
        all_tiles = (r + BK - 1) // BK
        tiles_per_split = (all_tiles + SPLITS - 1) // SPLITS
        first_tile = split * tiles_per_split
        count = cutlass.Int32(0)
        if first_tile < all_tiles:
            count = all_tiles - first_tile
            if count > tiles_per_split:
                count = tiles_per_split
        # Zero-fill every row beyond this split's own reduction interval,
        # including work padded to the final 128-row unrolled group.
        assigned_rows = r
        split_end = (first_tile + count) * BK
        if split_end < assigned_rows:
            assigned_rows = split_end
        # Three raw planes and two BF16 planes form a one-barrier pipeline.
        # Every warp contributes loading, splitting, and tensor-core work.
        for stage in cutlass.range_constexpr(STAGES - 1):
            k0 = (first_tile + stage) * BK
            stage_operand(
                dy,
                mask,
                ar,
                m,
                assigned_rows,
                yld,
                yoff,
                mi * BM,
                k0,
                cutlass.Int32(stage),
                BM,
                BK,
                THREADS,
                MASKED,
                AY,
                FULL_M,
            )
            stage_operand_b_ldmatrix(
                x,
                mask,
                br,
                n,
                assigned_rows,
                xld,
                xoff,
                ni * BN,
                k0,
                cutlass.Int32(stage),
                BN,
                BK,
                THREADS,
                MASKED,
                AX,
                FULL_N,
            )
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        split_b_ldmatrix(br, bw, cutlass.Int32(0), cutlass.Int32(0), BN, BK, THREADS, -1)
        # Bootstrap the moved iteration boundary and A0 exactly once.
        cute.arch.cp_async_wait_group(STAGES - 3)
        cute.arch.sync_threads()
        load_a_raw(ar, av0, cutlass.Int32(0), cutlass.Int32(0), BM, BK)
        for group in range((count + 3) // 4):
            for sub in cutlass.range_constexpr(4):
                kt = group * 4 + sub
                slot = sub % 2
                next_raw = (kt + 1) % STAGES
                next_words = (sub + 1) % 2
                future_raw = (kt + STAGES - 1) % STAGES
                k0 = (first_tile + kt + STAGES - 1) * BK
                for kb in cutlass.range_constexpr(BK // 16):
                    if cutlass.const_expr(kb == 0):
                        split_a(av0, ra, ral)
                    else:
                        split_a_registers(ar, ra, ral, (kt % STAGES), cutlass.Int32(kb), BM, BK)
                    load_b_ldmatrix(bw, rb, rbl, slot, cutlass.Int32(kb), BN, BK, BM)
                    cute.gemm(mma, part, ra, rbl, part)
                    cute.gemm(mma, part, ral, rb, part)
                    if cutlass.const_expr(kb == 0):
                        cute.gemm(mma, part, ra, rb, part)
                        split_b_ldmatrix(br, bw, next_raw, next_words, BN, BK, THREADS, kb)
                        stage_operand(
                            dy,
                            mask,
                            ar,
                            m,
                            assigned_rows,
                            yld,
                            yoff,
                            mi * BM,
                            k0,
                            future_raw,
                            BM,
                            BK,
                            THREADS,
                            MASKED,
                            AY,
                            FULL_M,
                        )
                        stage_operand_b_ldmatrix(
                            x,
                            mask,
                            br,
                            n,
                            assigned_rows,
                            xld,
                            xoff,
                            ni * BN,
                            k0,
                            future_raw,
                            BN,
                            BK,
                            THREADS,
                            MASKED,
                            AX,
                            FULL_N,
                        )
                        cute.arch.cp_async_commit_group()
                    else:
                        split_b_ldmatrix(br, bw, next_raw, next_words, BN, BK, THREADS, kb)
                        # All current shared reads are retired; publish next B
                        # and raw A/B before the final register-only Ah1*Bh1.
                        cute.arch.cp_async_wait_group(STAGES - 3)
                        cute.arch.sync_threads()
                        load_a_raw(ar, av0, next_raw, cutlass.Int32(0), BM, BK)
                        cute.gemm(mma, part, ra, rb, part)
            acc.store(acc.load() + part.load())
            part.fill(0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        output4 = cute.make_rmem_tensor((4,), cutlass.Float32)
        if cutlass.const_expr(FULL_M and FULL_N):
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    row = mi * BM + wm * 32 + 4 * g + 2 * a + v1
                    for p in cutlass.range_constexpr(4):
                        col = ni * BN + wn * 64 + p * 16 + 4 * q
                        for e in cutlass.range_constexpr(4):
                            output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                        dst = cute.make_tensor(
                            out.iterator + cute.assume(split * m * n + row * n + col, divby=4),
                            cute.make_layout(4),
                        )
                        cute.autovec_copy(output4, dst)
        else:
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    row = mi * BM + wm * 32 + 4 * g + 2 * a + v1
                    if row < m:
                        for p in cutlass.range_constexpr(4):
                            col = ni * BN + wn * 64 + p * 16 + 4 * q
                            if col < n:
                                for e in cutlass.range_constexpr(4):
                                    output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                                dst = cute.make_tensor(
                                    out.iterator
                                    + cute.assume(split * m * n + row * n + col, divby=4),
                                    cute.make_layout(4),
                                )
                                cute.autovec_copy(output4, dst)


@cute.jit
def split_to_words_keep_stream_own0(
    raw: cute.Tensor,
    packed: cute.Tensor,
    raw_slot: cutlass.Int32,
    word_slot: cutlass.Int32,
    TILE: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    KSTEP: cutlass.Constexpr,
    own_hi: cute.Tensor,
    own_lo: cute.Tensor,
    own_hi1: cute.Tensor,
    own_lo1: cute.Tensor,
):
    # X split as in split_to_words (one atom per warp). The words of the
    # first K16 step are also kept in registers: the splitting lane is the
    # lane that consumes them, so the next tile skips their shared reload.
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane // 4
    q = lane % 4
    vals = cute.make_rmem_tensor((8,), cutlass.Float32)
    wide = cute.make_rmem_tensor((8,), cutlass.Int32)
    for aa in cutlass.range_constexpr((TILE // 16) // (THREADS // 32)):
        atom = warp + aa * (THREADS // 32)
        feature = atom * 16 + 2 * g
        shared_feature = ((feature // 4) ^ (q * 2)) * 4 + feature % 4
        for kb in cutlass.range_constexpr(BK // 16):
            if cutlass.const_expr((KSTEP < 0) or (KSTEP == kb)):
                for rr in cutlass.range_constexpr(4):
                    src = raw_slot * TILE * BK + (16 * kb + 4 * q + rr) * TILE + shared_feature
                    pair = cute.make_tensor(
                        raw.iterator + cute.assume(src, divby=2), cute.make_layout(2)
                    ).load()
                    for h in cutlass.range_constexpr(2):
                        vals[2 * (2 * h + rr // 2) + rr % 2] = pair[h]
                vf = vals.load()
                hi = vf.to(cutlass.BFloat16)
                hi_words = hi.bitcast(cutlass.Int32)
                for i in cutlass.range_constexpr(4):
                    wide[2 * i] = hi_words[i] << 16
                    wide[2 * i + 1] = hi_words[i] & -65536
                lo = (vf - wide.load().bitcast(cutlass.Float32)).to(cutlass.BFloat16)
                lo_words = lo.bitcast(cutlass.Int32)
                dst = word_slot * TILE * BK + (kb * (TILE // 16) + atom) * 256 + lane * 4
                cute.make_tensor(
                    packed.iterator + cute.assume(dst, divby=4), cute.make_layout(4)
                ).store(hi_words)
                cute.make_tensor(
                    packed.iterator + cute.assume(dst + 128, divby=4), cute.make_layout(4)
                ).store(lo_words)
                if cutlass.const_expr(kb == 0 and aa == 0):
                    own_hi.store(hi_words)
                    own_lo.store(lo_words)
                if cutlass.const_expr(kb == 1 and aa == 0):
                    own_hi1.store(hi_words)
                    own_lo1.store(lo_words)


@cute.kernel
def wgrad_streamk_own0_prefetch(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    edges: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    dp_waves: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    MASKED: cutlass.Constexpr,
    AX: cutlass.Constexpr,
    AY: cutlass.Constexpr,
    RASTER: cutlass.Constexpr,
    FULL_M: cutlass.Constexpr,
    FULL_N: cutlass.Constexpr,
    CTAS: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    cid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    ar = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout((BM, BK, STAGES), stride=(1, BM, BM * BK)),
        byte_alignment=128,
    )
    br = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout((BN, BK, STAGES), stride=(1, BN, BN * BK)),
        byte_alignment=128,
    )
    bw = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * BN * BK), byte_alignment=128)
    warp = tid // 32
    lane = tid % 32
    wm = warp % (BM // 32)
    wn = warp // (BM // 32)
    g = lane // 4
    q = lane % 4
    mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        cute.make_layout((1, 1, 1)),
    )
    ra = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
    ral = mma.make_fragment_A(mma.partition_shape_A((32, 16)))
    rb = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
    rbl = mma.make_fragment_B(mma.partition_shape_B((64, 16)))
    acc = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
    part = mma.make_fragment_C(mma.partition_shape_C((32, 64)))
    av0 = cute.make_rmem_tensor((16,), cutlass.Float32)
    av1 = cute.make_rmem_tensor((16,), cutlass.Float32)
    own_hi = cute.make_rmem_tensor((4,), cutlass.Int32)
    own_lo = cute.make_rmem_tensor((4,), cutlass.Int32)
    own_hi1 = cute.make_rmem_tensor((4,), cutlass.Int32)
    own_lo1 = cute.make_rmem_tensor((4,), cutlass.Int32)
    OWN_HI = [own_hi, own_hi1]
    OWN_LO = [own_lo, own_lo1]
    all_tiles = (r + BK - 1) // BK
    m_tiles = (m + BM - 1) // BM
    n_tiles = (n + BN - 1) // BN
    # Preserve complete data-parallel waves so CTAs advance through K in
    # lockstep and share operand panels in L2. Stream only the ragged wave.
    dp_tiles = dp_waves * CTAS
    sk_tiles = m_tiles * n_tiles - dp_tiles
    total_work = cutlass.Int64(sk_tiles) * cutlass.Int64(all_tiles)
    work_begin = cutlass.Int32(cutlass.Int64(cid) * total_work // CTAS)
    work_end = cutlass.Int32(cutlass.Int64(cid + 1) * total_work // CTAS)
    first_output = work_begin // all_tiles
    last_output = (work_end - 1) // all_tiles
    segments = dp_waves
    if work_end > work_begin:
        segments = dp_waves + last_output - first_output + 1
    for seg in range(segments):
        tile_id = seg * CTAS + cid
        first_tile = cutlass.Int32(0)
        count = all_tiles
        edge_slot = cutlass.Int32(0)
        if seg >= dp_waves:
            local_id = first_output + seg - dp_waves
            tile_id = dp_tiles + local_id
            tile_begin = local_id * all_tiles
            start = work_begin
            if start < tile_begin:
                start = tile_begin
            stop = work_end
            if stop > tile_begin + all_tiles:
                stop = tile_begin + all_tiles
            first_tile = start - tile_begin
            count = stop - start
            if local_id != first_output:
                edge_slot = cutlass.Int32(1)
        # Exact N-raster enumeration, including a short final sector.
        sector = tile_id // (m_tiles * RASTER)
        sector_width = cutlass.Int32(RASTER)
        if (sector + 1) * RASTER > n_tiles:
            sector_width = n_tiles - sector * RASTER
        local_tile = tile_id - sector * m_tiles * RASTER
        mi = local_tile // sector_width
        ni = sector * RASTER + local_tile % sector_width
        complete = (first_tile == 0) & (count == all_tiles)
        acc.fill(0)
        part.fill(0)
        # Zero-fill every row beyond this split's own reduction interval,
        # including work padded to the final 128-row unrolled group.
        assigned_rows = r
        split_end = (first_tile + count) * BK
        if split_end < assigned_rows:
            assigned_rows = split_end
        # Three raw planes and two BF16 planes form a one-barrier pipeline.
        # Every warp contributes loading, splitting, and tensor-core work.
        for stage in cutlass.range_constexpr(STAGES - 1):
            k0 = (first_tile + stage) * BK
            stage_operand(
                dy,
                mask,
                ar,
                m,
                assigned_rows,
                yld,
                yoff,
                mi * BM,
                k0,
                cutlass.Int32(stage),
                BM,
                BK,
                THREADS,
                MASKED,
                AY,
                FULL_M,
            )
            stage_operand(
                x,
                mask,
                br,
                n,
                assigned_rows,
                xld,
                xoff,
                ni * BN,
                k0,
                cutlass.Int32(stage),
                BN,
                BK,
                THREADS,
                MASKED,
                AX,
                FULL_N,
            )
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(STAGES - 2)
        cute.arch.sync_threads()
        split_to_words_keep_stream_own0(
            br,
            bw,
            cutlass.Int32(0),
            cutlass.Int32(0),
            BN,
            BK,
            THREADS,
            -1,
            own_hi,
            own_lo,
            own_hi1,
            own_lo1,
        )
        load_a_raw(ar, av0, cutlass.Int32(0), cutlass.Int32(0), BM, BK)
        for group in range((count + 3) // 4):
            for sub in cutlass.range_constexpr(4):
                kt = group * 4 + sub
                cute.arch.cp_async_wait_group(STAGES - 3)
                # Publishes this iteration's BF16 words and raw tile kt+1.
                # Also protects both shared planes being reused this iteration.
                cute.arch.sync_threads()
                slot = sub % 2
                next_raw = (kt + 1) % STAGES
                next_words = (sub + 1) % 2
                future_raw = (kt + STAGES - 1) % STAGES
                k0 = (first_tile + kt + STAGES - 1) * BK
                load_a_raw(ar, av1, kt % STAGES, cutlass.Int32(1), BM, BK)
                AV = [av0, av1]
                for kb in cutlass.range_constexpr(BK // 16):
                    b_base = slot * BN * BK + kb * (BN // 16) * 256 + lane * 4
                    split_a(AV[kb], ra, ral)
                    # Fragment slot p holds X atom (wm + p) % 4 of this column
                    # group, so slot 0 is the atom this warp split itself.
                    for p in cutlass.range_constexpr(4):
                        if cutlass.const_expr(p == 0 and kb == 0):
                            cute.make_tensor(rb.iterator, cute.make_layout(8)).store(
                                OWN_HI[kb].load().bitcast(cutlass.BFloat16)
                            )
                            cute.make_tensor(rbl.iterator, cute.make_layout(8)).store(
                                OWN_LO[kb].load().bitcast(cutlass.BFloat16)
                            )
                        else:
                            off = b_base + (4 * wn + (wm + p) % 4) * 256
                            hi = cute.make_tensor(
                                bw.iterator + cute.assume(off, divby=4), cute.make_layout(4)
                            ).load()
                            lo = cute.make_tensor(
                                bw.iterator + cute.assume(off + 128, divby=4), cute.make_layout(4)
                            ).load()
                            cute.make_tensor(rb.iterator + p * 8, cute.make_layout(8)).store(
                                hi.bitcast(cutlass.BFloat16)
                            )
                            cute.make_tensor(rbl.iterator + p * 8, cute.make_layout(8)).store(
                                lo.bitcast(cutlass.BFloat16)
                            )
                    cute.gemm(mma, part, ra, rbl, part)
                    cute.gemm(mma, part, ral, rb, part)
                    cute.gemm(mma, part, ra, rb, part)
                    split_to_words_keep_stream_own0(
                        br,
                        bw,
                        next_raw,
                        next_words,
                        BN,
                        BK,
                        THREADS,
                        kb,
                        own_hi,
                        own_lo,
                        own_hi1,
                        own_lo1,
                    )
                    if cutlass.const_expr(kb == 0):
                        stage_operand(
                            dy,
                            mask,
                            ar,
                            m,
                            assigned_rows,
                            yld,
                            yoff,
                            mi * BM,
                            k0,
                            future_raw,
                            BM,
                            BK,
                            THREADS,
                            MASKED,
                            AY,
                            FULL_M,
                        )
                    if cutlass.const_expr(kb == BK // 16 - 1):
                        stage_operand(
                            x,
                            mask,
                            br,
                            n,
                            assigned_rows,
                            xld,
                            xoff,
                            ni * BN,
                            k0,
                            future_raw,
                            BN,
                            BK,
                            THREADS,
                            MASKED,
                            AX,
                            FULL_N,
                        )
                        cute.arch.cp_async_commit_group()
                        # dY raw of tile kt+1 became visible at this tile's
                        # barrier: its first K16 step is fetched before the next.
                        load_a_raw(ar, av0, next_raw, cutlass.Int32(0), BM, BK)
            acc.store(acc.load() + part.load())
            part.fill(0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        output4 = cute.make_rmem_tensor((4,), cutlass.Float32)
        if cutlass.const_expr(FULL_M and FULL_N):
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    local_row = wm * 32 + 4 * g + 2 * a + v1
                    row = mi * BM + local_row
                    for p in cutlass.range_constexpr(4):
                        local_col = wn * 64 + ((wm + p) % 4) * 16 + 4 * q
                        col = ni * BN + local_col
                        for e in cutlass.range_constexpr(4):
                            output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                        if complete:
                            dst = cute.make_tensor(
                                out.iterator + cute.assume(row * n + col, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(output4, dst)
                        else:
                            edge_index = (
                                (2 * cid + edge_slot) * BM * BN + local_row * BN + local_col
                            )
                            dst = cute.make_tensor(
                                edges.iterator + cute.assume(edge_index, divby=4),
                                cute.make_layout(4),
                            )
                            cute.autovec_copy(output4, dst)
        else:
            for a in cutlass.range_constexpr(2):
                for v1 in cutlass.range_constexpr(2):
                    local_row = wm * 32 + 4 * g + 2 * a + v1
                    row = mi * BM + local_row
                    if row < m:
                        for p in cutlass.range_constexpr(4):
                            local_col = wn * 64 + ((wm + p) % 4) * 16 + 4 * q
                            col = ni * BN + local_col
                            if col < n:
                                for e in cutlass.range_constexpr(4):
                                    output4[e] = acc[e // 2 + 2 * v1 + 4 * a + 8 * (2 * p + e % 2)]
                                if complete:
                                    dst = cute.make_tensor(
                                        out.iterator + cute.assume(row * n + col, divby=4),
                                        cute.make_layout(4),
                                    )
                                    cute.autovec_copy(output4, dst)
                                else:
                                    edge_index = (
                                        (2 * cid + edge_slot) * BM * BN + local_row * BN + local_col
                                    )
                                    dst = cute.make_tensor(
                                        edges.iterator + cute.assume(edge_index, divby=4),
                                        cute.make_layout(4),
                                    )
                                    cute.autovec_copy(output4, dst)


@cute.jit
def launch(
    x: cute.Tensor,
    dy: cute.Tensor,
    mask: cute.Tensor,
    out: cute.Tensor,
    tmp: cute.Tensor,
    m: cutlass.Int32,
    n: cutlass.Int32,
    r: cutlass.Int32,
    xld: cutlass.Int32,
    xoff: cutlass.Int32,
    yld: cutlass.Int32,
    yoff: cutlass.Int32,
    dp_waves: cutlass.Int32,
    CFG: cutlass.Constexpr,
    stream,
):
    (
        BM,
        BN,
        BK,
        THREADS,
        SPLITS,
        STAGES,
        MASKED,
        AX,
        AY,
        RASTER,
        FULL_M,
        FULL_N,
        STREAM_CTAS,
        M_RASTER,
        BOUNDARY_FIXUP,
        EMPTY_OWNERS,
    ) = CFG
    LDSM_ROUTE = (
        BM == 128 and BN == 128 and BK == 32 and THREADS == 256 and FULL_M and FULL_N and not MASKED
    )
    if cutlass.const_expr(STREAM_CTAS > 0):
        if cutlass.const_expr(LDSM_ROUTE):
            wgrad_streamk_own0_prefetch(
                x,
                dy,
                mask,
                out,
                tmp,
                m,
                n,
                r,
                dp_waves,
                xld,
                xoff,
                yld,
                yoff,
                BM,
                BN,
                BK,
                THREADS,
                STAGES,
                MASKED,
                AX,
                AY,
                RASTER,
                FULL_M,
                FULL_N,
                STREAM_CTAS,
            ).launch(grid=(STREAM_CTAS, 1, 1), block=(THREADS, 1, 1), stream=stream)
        else:
            wgrad_streamk(
                x,
                dy,
                mask,
                out,
                tmp,
                m,
                n,
                r,
                dp_waves,
                xld,
                xoff,
                yld,
                yoff,
                BM,
                BN,
                BK,
                THREADS,
                STAGES,
                MASKED,
                AX,
                AY,
                RASTER,
                FULL_M,
                FULL_N,
                STREAM_CTAS,
                BM == 128 and BN == 128 and THREADS == 256,
            ).launch(grid=(STREAM_CTAS, 1, 1), block=(THREADS, 1, 1), stream=stream)
        fixup_streamk(
            tmp,
            out,
            m,
            n,
            r,
            dp_waves,
            BM,
            BN,
            BK,
            RASTER,
            STREAM_CTAS,
            4,
            EMPTY_OWNERS,
            FULL_M,
            FULL_N,
        ).launch(
            grid=((((m + BM - 1) // BM) * ((n + BN - 1) // BN) - dp_waves * STREAM_CTAS) * 4, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )
    else:
        if cutlass.const_expr(LDSM_ROUTE):
            wgrad_ldmatrix_barrier(
                x,
                dy,
                mask,
                tmp,
                m,
                n,
                r,
                xld,
                xoff,
                yld,
                yoff,
                BM,
                BN,
                BK,
                THREADS,
                SPLITS,
                STAGES,
                MASKED,
                AX,
                AY,
                RASTER,
                FULL_M,
                FULL_N,
                M_RASTER,
            ).launch(
                grid=(
                    (((n + BN - 1) // BN) if M_RASTER else ((m + BM - 1) // BM)) * RASTER,
                    ((m + BM * RASTER - 1) // (BM * RASTER))
                    if M_RASTER
                    else ((n + BN * RASTER - 1) // (BN * RASTER)),
                    SPLITS,
                ),
                block=(THREADS, 1, 1),
                stream=stream,
            )
        else:
            wgrad(
                x,
                dy,
                mask,
                tmp,
                m,
                n,
                r,
                xld,
                xoff,
                yld,
                yoff,
                BM,
                BN,
                BK,
                THREADS,
                SPLITS,
                STAGES,
                MASKED,
                AX,
                AY,
                RASTER,
                FULL_M,
                FULL_N,
                M_RASTER,
                BM == 128 and BN == 128 and THREADS == 256,
            ).launch(
                grid=(
                    (((n + BN - 1) // BN) if M_RASTER else ((m + BM - 1) // BM)) * RASTER,
                    ((m + BM * RASTER - 1) // (BM * RASTER))
                    if M_RASTER
                    else ((n + BN * RASTER - 1) // (BN * RASTER)),
                    SPLITS,
                ),
                block=(THREADS, 1, 1),
                stream=stream,
            )
        if cutlass.const_expr(SPLITS > 1):
            reduce_partials(tmp, out, m * n, SPLITS).launch(
                grid=((m * n + 1023) // 1024, 1, 1), block=(256, 1, 1), stream=stream
            )


def run(x, dy, row_mask, variant, m, n, r, x_ld, x_off, dy_ld, dy_off, dw):
    m, n, r = int(m), int(n), int(r)
    x_ld, x_off, dy_ld, dy_off = int(x_ld), int(x_off), int(dy_ld), int(dy_off)
    shape_ok = (n % 128 == 0 and 256 <= n <= 32768 and 4 <= m <= 524288 and m % 4 == 0) or (
        m % 128 == 0 and 256 <= m <= 32768 and 4 <= n <= 524288 and n % 4 == 0
    )
    if not (
        shape_ok
        and 1 <= r <= 32768
        and int(variant) in (3, 4)
        and x_ld >= n
        and x_ld % 4 == 0
        and dy_ld >= m
        and dy_ld % 4 == 0
        and 0 <= x_off <= 32768
        and 0 <= dy_off <= 32768
        and max(r * m, r * n, m * n, x_off + r * x_ld, dy_off + r * dy_ld) <= 2147483647
        and x.ndim == 1
        and dy.ndim == 1
        and tuple(row_mask.shape) == (r,)
        and x.numel() >= x_off + (r - 1) * x_ld + n
        and dy.numel() >= dy_off + (r - 1) * dy_ld + m
        and tuple(dw.shape) == (m, n)
        and x.dtype == torch.float32
        and dy.dtype == torch.float32
        and dw.dtype == torch.float32
        and row_mask.dtype == torch.int8
    ):
        raise ValueError("outside the wgrad contract")
    if r <= 8:
        # Short reductions use full fp32 operands and need no padded MMA tiles.
        cfg = ("SMALL_R", int(variant) == 3, x_off % 4 == 0)
        tensors = tuple(
            from_dlpack(
                t, assumed_align=16, use_32bit_stride=True, enable_tvm_ffi=True
            ).mark_layout_dynamic(leading_dim=0)
            for t in (x, dy, row_mask, dw.view(-1))
        )
        scalars = tuple(cutlass.Int32(v) for v in (m, n, r, x_ld, x_off, dy_ld, dy_off))
        if cfg not in _compiled:
            _compiled[cfg] = cute.compile(
                launch_small_r,
                *tensors,
                *scalars,
                cfg,
                make_fake_stream(),
                options="--enable-tvm-ffi",
            )
        _compiled[cfg](*tensors, *scalars, torch.cuda.current_stream(x.device).cuda_stream)
        return
    if min(m, n) < 64:
        _run_slim(x, dy, row_mask, variant, m, n, r, x_ld, x_off, dy_ld, dy_off, dw)
        return
    BM, BK = (128 if m >= 128 else 64), 32
    BN = 128 if n >= 128 else 64
    threads = (BM // 32) * (BN // 64) * 32
    stages = 4
    props = torch.cuda.get_device_properties(x.device)
    tiles = ((m + BM - 1) // BM) * ((n + BN - 1) // BN)
    splits = 1
    if tiles < props.multi_processor_count:
        splits = min(8, max(1, props.multi_processor_count // tiles), max(1, (r + 511) // 512))
    if 4 * stages * (BM + BN) * BK + 8 * BN * BK > props.shared_memory_per_block_optin:
        raise RuntimeError("insufficient shared memory")
    m_raster = m > 2 * n
    base_raster = 8 if m_raster else 4
    raster = min(base_raster, ((m + BM - 1) // BM) if m_raster else ((n + BN - 1) // BN))
    sms = props.multi_processor_count
    waves = (tiles + sms - 1) // sms
    total_work = tiles * ((r + BK - 1) // BK)
    stream_ctas = 0
    dp_waves = 0
    if (
        BM >= 128
        and BN >= 128
        and tiles / (waves * sms) < 0.98
        and total_work <= 2147483647
        and tiles % min(sms, total_work) != 0
    ):
        stream_ctas = min(sms, total_work)
        m_raster = False
        # Wide outputs benefit from reusing each dY panel across more N tiles
        # inside a full data-parallel wave; balanced shapes retain B-panel reuse.
        raster_width = 32 if n >= 4 * m else 4
        raster = min(raster_width, (n + BN - 1) // BN)
        dp_waves = (tiles - 1) // stream_ctas
    tail_work = 0
    if stream_ctas > 0:
        tail_tiles = tiles - dp_waves * stream_ctas
        tail_work = tail_tiles * ((r + BK - 1) // BK)
    empty_owners = tail_work < stream_ctas
    cfg = (
        BM,
        BN,
        BK,
        threads,
        splits,
        stages,
        int(variant) == 3,
        x_off % 4 == 0,
        dy_off % 4 == 0,
        raster,
        m % BM == 0,
        n % BN == 0,
        stream_ctas,
        m_raster,
        stream_ctas > 1 and tiles >= stream_ctas,
        empty_owners,
    )
    if stream_ctas > 0:
        tmp = torch.empty((2 * stream_ctas * BM * BN,), device=x.device, dtype=torch.float32)
    else:
        tmp = (
            dw.view(-1)
            if splits == 1
            else torch.empty((splits * m * n,), device=x.device, dtype=torch.float32)
        )
    tensors = tuple(
        from_dlpack(
            t, assumed_align=16, use_32bit_stride=True, enable_tvm_ffi=True
        ).mark_layout_dynamic(leading_dim=0)
        for t in (x, dy, row_mask, dw.view(-1), tmp)
    )
    scalars = tuple(cutlass.Int32(v) for v in (m, n, r, x_ld, x_off, dy_ld, dy_off, dp_waves))
    key = cfg
    if key not in _compiled:
        _compiled[key] = cute.compile(
            launch, *tensors, *scalars, cfg, make_fake_stream(), options="--enable-tvm-ffi"
        )
    _compiled[key](*tensors, *scalars, torch.cuda.current_stream(x.device).cuda_stream)
