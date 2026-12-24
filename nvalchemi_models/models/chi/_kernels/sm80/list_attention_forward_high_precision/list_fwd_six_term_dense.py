# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Warp-local attention with 64 query rows and 16 keys per CTA step (grow-only workspaces)."""

import threading

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.nvgpu import warp
from cutlass.experimental import primitives as prims
from dense_compaction import (
    _RANGE_THREADS,
    UNIFORM_SAMPLE_FLAG,
    _compact_body,
    _compact_range_kernel,
)

DH = 128
BM = 64
BN = 16
NW = BM // 16
SCORE_VALUES = BN // 2
PREPARE_KEYS = 64
SHORT_PREP_THREADS = 512
SHORT_PREP_WARPS = SHORT_PREP_THREADS // 32
CTA_SLOTS_PER_SM = 2
NT = NW * 32
PLD = DH + 8
NEG = float("-inf")
HARD = -1.0e4
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@cute.jit
def logit_cap(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(CAP_KNEE)) * Float32(-2.0 * LOG2E / CAP_W), fastmath=True)
    y = Float32(CAP_KNEE) + Float32(CAP_W) * (
        (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True)
    )
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(CAP_KNEE) else ys


@cute.jit
def pow_nonneg(v, e):
    result = Float32(1.0)
    if (e != Float32(0.0)) & (v != Float32(1.0)):
        result = cute.math.exp2(e * cute.math.log2(v, fastmath=True), fastmath=True)
    return result


@cute.jit
def taper(d, c, rdl):
    u = (d - c) * rdl + Float32(1.0)
    u = cute.arch.fmin(cute.arch.fmax(u, Float32(0.0)), Float32(1.0))
    return Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)


@cute.jit
def fexp(x):
    return cute.math.exp2(x * Float32(LOG2E), fastmath=True)


@cute.jit
def _ld4(m: cute.Tensor, off: Int64):
    return cute.make_tensor(m.iterator + cute.assume(off, divby=4), cute.make_layout(4)).load()


@cute.jit
def _operand_head_base(tensor, pack, head):
    return Int64(pack) * tensor.stride[0] + Int64(head) * tensor.stride[1]


@cute.jit
def _load_operand4(tensor, row_offset, feature):
    values = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    stride = tensor.stride[3]
    for i in cutlass.range_constexpr(4):
        ptr = tensor.iterator + row_offset + Int64(feature + i) * stride
        values[i] = ptr.load()
    return values.load()


@cute.jit
def _store_split4(
    src: cute.Tensor, dst: cute.Tensor, off, piece_stride, PIECES: cutlass.Constexpr[int] = 3
):
    """Split four FP32 values into BF16 pieces (hi, mid[, lo]: each the rounding of the remaining residual) using packed BF16 conversions."""
    hb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
    hb.store(src.load().to(cutlass.BFloat16))
    hw = cute.recast_tensor(hb, Int32)
    r1 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for e in cutlass.range_constexpr(2):
        r1[2 * e] = src[2 * e] - (hw[e] << 16).bitcast(Float32)
        r1[2 * e + 1] = src[2 * e + 1] - (hw[e] & Int32(-65536)).bitcast(Float32)
    mb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
    mb.store(r1.load().to(cutlass.BFloat16))
    pieces = (hb, mb)
    if cutlass.const_expr(PIECES == 3):
        mw = cute.recast_tensor(mb, Int32)
        r2 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        for e in cutlass.range_constexpr(2):
            r2[2 * e] = r1[2 * e] - (mw[e] << 16).bitcast(Float32)
            r2[2 * e + 1] = r1[2 * e + 1] - (mw[e] & Int32(-65536)).bitcast(Float32)
        lb = cute.make_rmem_tensor(cute.make_layout(4), cutlass.BFloat16)
        lb.store(r2.load().to(cutlass.BFloat16))
        pieces = (hb, mb, lb)
    for pc in cutlass.range_constexpr(PIECES):
        cute.make_tensor(
            dst.iterator + cute.assume(off + Int32(pc) * piece_stride, divby=4),
            cute.make_layout(4),
        ).store(pieces[pc].load())


@cute.jit
def _short_query_samples(mAm, mSid, pn, N, first, count, tid):
    lane, wid = tid % 32, tid // 32
    empty_lo, empty_hi = Int32(2147483647), Int32(-1)
    lo, hi = empty_lo, empty_hi
    for step in cutlass.range(cute.ceil_div(count, SHORT_PREP_THREADS)):
        offset = step * SHORT_PREP_THREADS + tid
        row = first + Int64(offset)
        if (offset < count) & (row >= 0) & (row < N):
            sample = mSid[pn + row]
            if (mAm[pn + row] > 0) & (sample >= 0):
                lo = sample if sample < lo else lo
                hi = sample if sample > hi else hi
    warp_lo = cute.arch.warp_redux_sync(lo, "min")
    warp_hi = cute.arch.warp_redux_sync(hi, "max")
    bounds = cutlass.utils.SmemAllocator().allocate_tensor(
        Int32,
        cute.make_layout((SHORT_PREP_WARPS, 2)),
        byte_alignment=16,
    )
    if lane == 0:
        bounds[wid, 0] = warp_lo
        bounds[wid, 1] = warp_hi
    cute.arch.sync_threads()
    lo, hi = empty_lo, empty_hi
    if lane < SHORT_PREP_WARPS:
        lo, hi = bounds[lane, 0], bounds[lane, 1]
    return cute.arch.warp_redux_sync(lo, "min"), cute.arch.warp_redux_sync(hi, "max")


@cute.jit
def _short_key_sample(mAm, mSid, key, lo, hi):
    sample = mSid[key]
    return (mAm[key] > 0) & (sample >= lo) & (sample <= hi)


@cute.jit
def _decompose_keys(
    mK, mV, mKP, mVP, N, first, lane, pack, head, dense_head, sample_selection=None
):
    k_base = _operand_head_base(mK, pack, head)
    v_base = _operand_head_base(mV, pack, head)
    out_base = dense_head * N * (3 * DH)
    piece_stride = Int64(DH)
    kf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    vf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for i in cutlass.range_constexpr(PREPARE_KEYS // 16):
        key = first + 16 * i
        present = key < N
        if cutlass.const_expr(sample_selection is not None):
            if present:
                amask, sid, pack_offset, lo, hi = sample_selection
                present = _short_key_sample(amask, sid, pack_offset + key, lo, hi)
        if present:
            kf.store(_load_operand4(mK, k_base + key * mK.stride[2], 4 * lane))
            vf.store(_load_operand4(mV, v_base + key * mV.stride[2], 4 * lane))
            packed_off = out_base + key * (3 * DH) + Int64(4 * lane)
            _store_split4(kf, mKP, packed_off, piece_stride, 3)
            _store_split4(vf, mVP, packed_off, piece_stride, 3)


@cute.jit
def _pack_atom_record(mPos, mAm, mSid, mGeom, atom):
    code = mSid[atom]
    code = code if (mAm[atom] > 0) & (code >= 0) else Int32(-2)
    rec = cute.make_rmem_tensor(cute.make_layout(4), Int32)
    rec[0] = mPos[atom * 3].bitcast(Int32)
    rec[1] = mPos[atom * 3 + 1].bitcast(Int32)
    rec[2] = mPos[atom * 3 + 2].bitcast(Int32)
    rec[3] = code
    dst = cute.make_tensor(mGeom.iterator + cute.assume(atom * 4, divby=4), cute.make_layout(4))
    dst.store(rec.load())
    return rec[0].bitcast(Float32), rec[1].bitcast(Float32), rec[2].bitcast(Float32), code


@cute.jit
def _pack_geometry(mPos, mAm, mSid, mGeom, N, pack, block_first, lane):
    for i in cutlass.range_constexpr(PREPARE_KEYS // 32):
        key = block_first + Int64(i * 32 + lane)
        if key < N:
            _pack_atom_record(mPos, mAm, mSid, mGeom, pack * N + key)


@cute.jit
def _pack_operand_block(
    mK,
    mV,
    mKP,
    mVP,
    mGeom,
    mPos,
    mAm,
    mSid,
    mPrm,
    N,
    index,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    query_span=None,
):
    tid, _, _ = cute.arch.thread_idx()
    chunks = cute.ceil_div(N, PREPARE_KEYS)
    dense_head = index // chunks
    p = dense_head // (H - HL)
    h = dense_head % (H - HL) + HL
    block_first = (index % chunks) * PREPARE_KEYS
    first = block_first + Int64(tid // 32)
    if (h == HL) & (tid < 32):
        _pack_geometry(mPos, mAm, mSid, mGeom, N, p, block_first, tid)
    if cutlass.const_expr(query_span is not None):
        row0, nr = query_span
        pack_offset = p * N
        lo, hi = _short_query_samples(mAm, mSid, pack_offset, N, row0, nr, tid)
        sample_selection = (mAm, mSid, pack_offset, lo, hi)
    else:
        sample_selection = None
    _decompose_keys(mK, mV, mKP, mVP, N, first, tid % 32, p, h, dense_head, sample_selection)


@cute.kernel
def _prepare_kernel(
    mK,
    mV,
    mKP,
    mVP,
    mGeom,
    mPos,
    mAm,
    mSid,
    mPrm,
    mRp,
    mTc,
    mList,
    mCnt,
    N,
    NR,
    TR1,
    W,
    row0,
    TR,
    P,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[bool],
    FULL_SCAN: cutlass.Constexpr[bool],
    LCAP,
):
    bx, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(PACK):
        comp_ctas = Int32(0) if cutlass.const_expr(FULL_SCAN) else TR * P
        if bx < comp_ctas:
            _compact_body(
                mPos, mAm, mSid, mPrm, mRp, mTc, mList, mCnt, N, NR, TR1, W, row0, TR, LCAP, True
            )
        else:
            _pack_operand_block(
                mK, mV, mKP, mVP, mGeom, mPos, mAm, mSid, mPrm, N, Int64(bx - comp_ctas), H, HL
            )
    else:
        _compact_body(
            mPos, mAm, mSid, mPrm, mRp, mTc, mList, mCnt, N, NR, TR1, W, row0, TR, LCAP, False
        )


@cute.jit
def _prefetch_pieces(src, dst, indices, base, wid, lane, PIECES: cutlass.Constexpr[int]):
    dim = (lane % 16) * 8
    keys_per_warp = BN // (BM // 16)
    for i in cutlass.range_constexpr(keys_per_warp // 2):
        key = indices[2 * i] if lane < 16 else indices[2 * i + 1]
        row = wid * keys_per_warp + i * 2 + lane // 16
        valid = key >= Int32(0)
        safe_key = key if valid else Int32(0)
        size = Int32(16) if valid else Int32(0)
        for plane in cutlass.range_constexpr(PIECES):
            so = base + Int64(safe_key) * (3 * DH) + Int64(plane * DH + dim)
            do = (plane * BN + row) * PLD + dim
            prims.cp_async_shared_global(
                dst.iterator + cute.assume(do, divby=8),
                src.iterator + cute.assume(so, divby=8),
                16,
                _LCM.CG,
                cp_size=size,
            )
    cute.arch.cp_async_commit_group()


@cute.jit
def _split3_vec(src: cute.Tensor, n: cutlass.Constexpr[int]):
    """Split an even-length FP32 register vector into three BF16 pieces."""
    hb = cute.make_rmem_tensor(cute.make_layout(n), cutlass.BFloat16)
    hb.store(src.load().to(cutlass.BFloat16))
    hw = cute.recast_tensor(hb, Int32)
    r1 = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for e in cutlass.range_constexpr(n // 2):
        r1[2 * e] = src[2 * e] - (hw[e] << 16).bitcast(Float32)
        r1[2 * e + 1] = src[2 * e + 1] - (hw[e] & Int32(-65536)).bitcast(Float32)
    mb = cute.make_rmem_tensor(cute.make_layout(n), cutlass.BFloat16)
    mb.store(r1.load().to(cutlass.BFloat16))
    mw = cute.recast_tensor(mb, Int32)
    r2 = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for e in cutlass.range_constexpr(n // 2):
        r2[2 * e] = r1[2 * e] - (mw[e] << 16).bitcast(Float32)
        r2[2 * e + 1] = r1[2 * e + 1] - (mw[e] & Int32(-65536)).bitcast(Float32)
    lb = cute.make_rmem_tensor(cute.make_layout(n), cutlass.BFloat16)
    lb.store(r2.load().to(cutlass.BFloat16))
    return hb, mb, lb


@cute.jit
def _key_index(mList, list_base, slot, limit, packed):
    key = Int64(-1)
    if slot < limit:
        key = list_base + Int64(slot)
        if packed:
            key = Int64(mList[list_base + Int64(slot)])
    return key


@cute.jit
def _read_operand_keys(mList, list_base, first, limit, packed, indices):
    keys_per_warp = BN // (BM // 16)
    aligned_list = packed & (list_base % Int64(4) == 0)
    for begin in cutlass.range_constexpr(0, keys_per_warp, 4):
        slot = first + Int64(begin)
        if aligned_list & (slot + Int64(3) < limit):
            addr = cute.assume(list_base + slot, divby=4)
            words = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            words.store(cute.make_tensor(mList.iterator + addr, cute.make_layout(4)).load())
            for i in cutlass.range_constexpr(4):
                indices[begin + i] = indices.element_type(words[i])
        else:
            for i in cutlass.range_constexpr(4):
                key = _key_index(mList, list_base, slot + Int64(i), limit, packed)
                indices[begin + i] = indices.element_type(key)


@cute.jit
def _gather_key_record(mPos, mAm, mSid, mGeom, key, base, record, PACKED: cutlass.Constexpr[bool]):
    record.fill(0)
    record[3] = Int32(-2)
    if key >= 0:
        atom = base + key
        if cutlass.const_expr(PACKED):
            record.store(_ld4(mGeom, atom * 4))
        else:
            sid = mSid[atom]
            record[3] = sid if (mAm[atom] > 0) & (sid >= 0) else Int32(-2)
            pos = atom * 3
            for i in cutlass.range_constexpr(3):
                record[i] = mPos[pos + Int64(i)].bitcast(Int32)


@cute.jit
def _store_key_record(shared, lane, record):
    ptr = shared.iterator + cute.assume(lane * 4, divby=4)
    cute.make_tensor(ptr, cute.make_layout(4)).store(record.load())


@cute.jit
def _quintic_log2(d2, cutoff, inv_c2, half_alpha, m_log2, inv_delta, taper_scale):
    r2 = Float32(0.0) if d2 <= Float32(1.0e-12) else d2
    distance = cute.math.sqrt(r2, fastmath=True)
    x = r2 * inv_c2
    power = cute.math.exp2(half_alpha * cute.math.log2(x, fastmath=True), fastmath=True)

    polynomial = cute.math.fma(m_log2, power, Float32(-5.0) * m_log2)
    polynomial = cute.math.fma(polynomial, power, Float32(10.0) * m_log2)
    polynomial = cute.math.fma(polynomial, power, Float32(-10.0) * m_log2)
    polynomial = cute.math.fma(polynomial, power, Float32(5.0) * m_log2)
    bias = cute.math.fma(power, polynomial, Float32(-8.0))

    w = cute.arch.fmin(cute.arch.fmax((cutoff - distance) * inv_delta, Float32(0.0)), Float32(1.0))
    tap = w * w * cute.math.fma(Float32(-2.0) * taper_scale, w, Float32(3.0) * taper_scale)
    inside = (distance < cutoff) & (power < Float32(1.0))
    return (tap if inside else Float32(0.0), bias if inside else Float32(HARD * LOG2E - 8.0))


@cute.jit
def _generic_radial(d2, cutoff, alpha, beta, amplitude, inv_delta):
    distance = cute.math.sqrt(d2, fastmath=True)
    if d2 <= Float32(1.0e-12):
        distance = Float32(0.0)
    t = Float32(0.0)
    bias = Float32(HARD)
    if (cutoff > 0.0) & (distance < cutoff):
        x = cute.arch.fmax(distance / cutoff, Float32(1.0e-30))
        power = pow_nonneg(x, alpha)
        remainder = cute.arch.fmax(Float32(1.0) - power, Float32(0.0))
        env = pow_nonneg(remainder, beta)
        has_envelope = env > Float32(0.0)
        if (not has_envelope) & (remainder > Float32(0.0)):
            has_envelope = beta * cute.math.log2(remainder, fastmath=True) >= Float32(-1074.0)
        if has_envelope:
            t = taper(distance, cutoff, inv_delta)
            bias = amplitude * (Float32(1.0) - env)
    return t, bias


@cute.jit
def _apply_sample_mask(gt, gb, key_samples, rcode):
    for nt in cutlass.range_constexpr(BN // 8):
        for cv in cutlass.range_constexpr(2):
            sample = key_samples[2 * nt + cv]
            for ri in cutlass.range_constexpr(2):
                i = 4 * nt + 2 * ri + cv
                matches = sample == rcode[ri]
                gt[i] = gt[i] if matches else Float32(0.0)
                gb[i] = gb[i] if matches else Float32(NEG)


@cute.jit
def _tile_geometry(
    gt,
    gb,
    sCP,
    rx,
    ry,
    rz,
    rcode,
    t0,
    c1,
    c1sq,
    rc1sq,
    a1,
    a1h,
    b1,
    m1,
    m_log2,
    rdl,
    taper_scale,
    LOG2_SCORES: cutlass.Constexpr,
    MAY_SKIP_MASK: cutlass.Constexpr[bool] = False,
    match_sample=True,
):
    if cutlass.const_expr(MAY_SKIP_MASK):
        key_samples = cute.make_rmem_tensor(cute.make_layout(BN // 4), Int32)
    for nt in cutlass.range_constexpr(BN // 8):
        for cv in cutlass.range_constexpr(2):
            col = 8 * nt + 2 * t0 + cv
            cp4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            cp4.store(_ld4(sCP, Int64(col * 4)))
            cs = cp4[3]
            if cutlass.const_expr(MAY_SKIP_MASK):
                key_samples[2 * nt + cv] = cs
            for ri in cutlass.range_constexpr(2):
                i = 4 * nt + 2 * ri + cv
                ddx = rx[ri] - cp4[0].bitcast(Float32)
                ddy = ry[ri] - cp4[1].bitcast(Float32)
                ddz = rz[ri] - cp4[2].bitcast(Float32)
                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                if cutlass.const_expr(LOG2_SCORES):
                    tap, radial_bias = _quintic_log2(d2, c1, rc1sq, a1h, m_log2, rdl, taper_scale)
                else:
                    tap, radial_bias = _generic_radial(d2, c1, a1, b1, m1, rdl)
                if cutlass.const_expr(MAY_SKIP_MASK):
                    gt[i] = tap
                    gb[i] = radial_bias
                else:
                    live_pair = cs == rcode[ri]
                    gt[i] = tap if live_pair else Float32(0.0)
                    gb[i] = radial_bias if live_pair else Float32(NEG)
    if cutlass.const_expr(MAY_SKIP_MASK):
        if match_sample:
            _apply_sample_mask(gt, gb, key_samples, rcode)


@cute.jit
def _compact_count(encoded):
    return encoded & Int32(UNIFORM_SAMPLE_FLAG - 1) if encoded >= 0 else encoded


@cute.jit
def _active_splits(list_count, n, capacity, tasks, sms):
    count = Int64(list_count) if list_count >= 0 else n
    chunks = (count + Int64(BN - 1)) // Int64(BN)
    target_chunks = Int64(16)
    if tasks >= 2 * sms:
        target_chunks = Int64(128) if tasks < 3 * sms else Int64(256)
    want = (chunks + target_chunks - 1) // target_chunks
    want = Int32(1) if want < 1 else (capacity if want > capacity else Int32(want))
    wave = sms // tasks
    if wave >= 1:
        if (want > wave) & ((chunks + wave - 1) // wave <= 24):
            want = wave
    return want


@cute.jit
def _dense_block(TR, NS, HD: cutlass.Constexpr[int]):
    bx, _, _ = cute.arch.block_idx()
    per_head = TR * NS
    pack_head = bx // per_head
    local = bx % per_head
    return local, pack_head % HD, pack_head // HD


@cute.jit
def _attention_body(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mKP: cute.Tensor,
    mVP: cute.Tensor,
    mGeom: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPrm: cute.Tensor,
    mHm: cute.Tensor,
    mList: cute.Tensor,
    mCnt: cute.Tensor,
    mO: cute.Tensor,
    mL: cute.Tensor,
    mPO: cute.Tensor,
    mPM: cute.Tensor,
    N: Int64,
    NR: Int32,
    row0: Int64,
    TR: Int32,
    NS: Int32,
    LCAP: Int32,
    active_splits: Int32,
    scale: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    SPLIT: cutlass.Constexpr[bool],
    PACK: cutlass.Constexpr[bool],
    PARTITIONED: cutlass.Constexpr[bool],
    FULL_SCAN: cutlass.Constexpr[bool],
    segment=None,
    smem_tiles=None,
):
    tidx, _, _ = cute.arch.thread_idx()
    if cutlass.const_expr(segment is None):
        bxs, hd, p = _dense_block(TR, NS, H - HL)
        a = bxs // NS
        sp = bxs % NS
    else:
        a, hd, p, segment_begin, segment_end, segment_slot = segment
        sp = Int32(0)
    cta_warps = BM // 16
    keys_per_warp = BN // cta_warps
    wid = tidx // 32
    lane = tidx % 32
    g = lane // 4
    t0 = lane % 4
    h = hd + Int32(HL)
    vpieces = 3
    if cutlass.const_expr(smem_tiles is None):
        smem = cutlass.utils.SmemAllocator()
        sQ = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout(3 * BM * PLD), byte_alignment=16
        )
        sK = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout(3 * BN * PLD), byte_alignment=16
        )
        sV = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout(vpieces * BN * PLD), byte_alignment=16
        )
        sCP = smem.allocate_tensor(Int32, cute.make_layout(BN * 4), byte_alignment=16)
    else:
        sQ, sK, sV, sCP = smem_tiles

    pN = Int64(p) * N
    c1 = mPrm[4]
    a1 = mPrm[5]
    b1 = mPrm[6]
    m1 = mPrm[7]
    m_log2 = m1 * Float32(LOG2E)
    dl = mPrm[8]
    rdl = Float32(1.0) / dl
    c1sq = c1 * c1
    rc1sq = Float32(1.0) / c1sq
    a1h = a1 * Float32(0.5)
    minit = Float32(NEG)
    score_scale = scale
    taper_scale = Float32(LOG2E)
    cap_test = Float32(CAP_KNEE)

    rx = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    ry = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    rz = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    rhm = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    rcode = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    Ms = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    Ss = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    for ri in cutlass.range_constexpr(2):
        rx[ri] = Float32(0.0)
        ry[ri] = Float32(0.0)
        rz[ri] = Float32(0.0)
        rhm[ri] = Float32(0.0)
        rcode[ri] = Int32(-3)
        Ms[ri] = minit
        Ss[ri] = Float32(0.0)
        r = a * BM + wid * 16 + g + 8 * ri
        atom_row = row0 + Int64(r)
        if (r < NR) & (atom_row >= 0) & (atom_row < N):
            hmv = mHm[(Int64(p) * Int64(NR) + Int64(r)) * Int64(H) + Int64(h)]
            rhm[ri] = hmv
            if cutlass.const_expr(PACK):
                rec = cute.make_rmem_tensor(cute.make_layout(4), Int32)
                rec.store(_ld4(mGeom, (pN + atom_row) * 4))
                sample = rec[3]
                if (sample >= 0) & (hmv != Float32(0.0)):
                    rcode[ri] = sample
                    rx[ri] = rec[0].bitcast(Float32)
                    ry[ri] = rec[1].bitcast(Float32)
                    rz[ri] = rec[2].bitcast(Float32)
            else:
                am = mAm[pN + atom_row]
                sample = mSid[pN + atom_row]
                if (am > 0) & (sample >= 0) & (hmv != Float32(0.0)):
                    rcode[ri] = sample
                    pb = (pN + atom_row) * Int64(3)
                    rx[ri] = mPos[pb]
                    ry[ri] = mPos[pb + Int64(1)]
                    rz[ri] = mPos[pb + Int64(2)]

    qbase = _operand_head_base(mQ, p, h)
    qf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for i in cutlass.range_constexpr(BM // cta_warps):
        rl = wid + cta_warps * i
        r = a * BM + rl
        qf.fill(0.0)
        if r < NR:
            qf.store(_load_operand4(mQ, qbase + Int64(r) * mQ.stride[2], 4 * lane))
        _store_split4(qf, sQ, rl * PLD + 4 * lane, Int32(BM * PLD), 3)

    group = Int64(p) * Int64(TR) + Int64(a)
    if cutlass.const_expr(PARTITIONED):
        slot = group * Int64(NS) + Int64(sp)
        list_count = mCnt[slot]
        use_compact = list_count >= 0
        range_start = Int64(sp) * Int64(LCAP)
        remaining = N - range_start
        range_count = remaining if remaining < Int64(LCAP) else Int64(LCAP)
        lbase = slot * Int64(LCAP) if use_compact else range_start
        cnt = Int64(list_count) if use_compact else range_count
        cb = Int64(0)
        ce = (cnt + Int64(BN - 1)) // Int64(BN)
        key_type = Int64
    else:
        list_count = Int32(-1) if cutlass.const_expr(FULL_SCAN) else mCnt[group]
        if cutlass.const_expr(PACK and not FULL_SCAN):
            list_count = _compact_count(list_count)
        use_compact = list_count >= 0
        lbase = group * Int64(LCAP) if use_compact else Int64(0)
        if cutlass.const_expr(PACK):
            cnt = list_count if use_compact else Int32(N)
            if cutlass.const_expr(segment is None):
                nch = cute.ceil_div(cnt, BN)
                cb = (sp * nch) // active_splits
                ce = ((sp + Int32(1)) * nch) // active_splits
            else:
                cb = Int32(segment_begin)
                ce = Int32(segment_end)
            key_type = Int32
        else:
            cnt = Int64(list_count) if use_compact else N
            nch = cute.ceil_div(cnt, BN)
            cb = (Int64(sp) * nch) // Int64(active_splits)
            ce = ((Int64(sp) + Int64(1)) * nch) // Int64(active_splits)
            key_type = Int64
    klim = ce * BN
    klim = klim if klim < cnt else cnt
    if cutlass.const_expr(not PACK):
        k_base = _operand_head_base(mK, p, h)
        v_base = _operand_head_base(mV, p, h)

    idx = cute.make_rmem_tensor(cute.make_layout(keys_per_warp + 1), key_type)
    if cutlass.const_expr(PACK):
        pack_base = (Int64(p) * Int64(H - HL) + Int64(hd)) * (N * Int64(3 * DH))
        panel_keys = cute.make_rmem_tensor(cute.make_layout(keys_per_warp), Int32)
    else:
        kreg = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(keys_per_warp)]
        vreg = [cute.make_rmem_tensor(cute.make_layout(4), Float32) for _ in range(keys_per_warp)]
    record = cute.make_rmem_tensor(cute.make_layout(4), Int32)

    kb0 = cb * Int32(BN)
    _read_operand_keys(mList, lbase, kb0 + Int64(wid * keys_per_warp), klim, use_compact, idx)
    if (wid == 0) & (lane < BN):
        idx[keys_per_warp] = key_type(_key_index(mList, lbase, kb0 + lane, klim, use_compact))

    if cutlass.const_expr(PACK):
        _prefetch_pieces(mKP, sK, idx, pack_base, wid, lane, 3)
        _prefetch_pieces(mVP, sV, idx, pack_base, wid, lane, vpieces)
    else:
        for vv in cutlass.range_constexpr(keys_per_warp):
            kreg[vv].fill(0.0)
            vreg[vv].fill(0.0)
            if idx[vv] >= 0:
                key = Int64(idx[vv])
                kreg[vv].store(_load_operand4(mK, k_base + key * mK.stride[2], 4 * lane))
                vreg[vv].store(_load_operand4(mV, v_base + key * mV.stride[2], 4 * lane))
    if (wid == 0) & (lane < BN):
        _gather_key_record(mPos, mAm, mSid, mGeom, idx[keys_per_warp], pN, record, PACK)
    kb1 = kb0 + Int32(BN)
    _read_operand_keys(mList, lbase, kb1 + Int64(wid * keys_per_warp), klim, use_compact, idx)
    if (wid == 0) & (lane < BN):
        idx[keys_per_warp] = key_type(_key_index(mList, lbase, kb1 + lane, klim, use_compact))
    if cutlass.const_expr(PACK):
        cute.arch.cp_async_wait_group(0)
    else:
        for vv in cutlass.range_constexpr(keys_per_warp):
            kr = wid * keys_per_warp + vv
            _store_split4(kreg[vv], sK, Int32(kr * PLD) + 4 * lane, Int32(BN * PLD), 3)
            _store_split4(vreg[vv], sV, Int32(kr * PLD) + 4 * lane, Int32(BN * PLD), vpieces)
    if (wid == 0) & (lane < BN):
        _store_key_record(sCP, lane, record)
    cute.arch.sync_threads()

    tiled_mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
        (1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    thr_mma = tiled_mma.get_slice(lane)
    sQw = cute.make_tensor(
        sQ.iterator + cute.assume(wid * (16 * PLD), divby=8),
        cute.make_layout((16, DH, 3), stride=(PLD, 1, BM * PLD)),
    )
    sKw = cute.make_tensor(sK.iterator, cute.make_layout((BN, DH, 3), stride=(PLD, 1, BN * PLD)))
    qfr = [tiled_mma.make_fragment_A(thr_mma.partition_A(sQw[None, None, pc])) for pc in range(3)]
    kfr = [tiled_mma.make_fragment_B(thr_mma.partition_B(sKw[None, None, pc])) for pc in range(3)]
    copy_a = cute.make_tiled_copy_A(
        cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
        ),
        tiled_mma,
    ).get_slice(lane)
    copy_b = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
        ),
        tiled_mma,
    ).get_slice(lane)
    copy_v = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
        ),
        tiled_mma,
    ).get_slice(lane)
    ssQ = copy_a.partition_S(sQw)
    ssK = copy_b.partition_S(sKw)
    qrv = [copy_a.retile(qfr[pc]) for pc in range(3)]
    krv = [copy_b.retile(kfr[pc]) for pc in range(3)]
    sVg = [
        cute.make_tensor(
            sV.iterator + ng * 32, cute.make_layout((32, BN, vpieces), stride=(1, PLD, BN * PLD))
        )
        for ng in range(4)
    ]
    vfr = [
        [
            tiled_mma.make_fragment_B(thr_mma.partition_B(sVg[ng][None, None, pc]))
            for pc in range(vpieces)
        ]
        for ng in range(4)
    ]
    ssV = [copy_v.partition_S(sVg[ng]) for ng in range(4)]
    vrv = [[copy_v.retile(vfr[ng][pc]) for pc in range(vpieces)] for ng in range(4)]

    acc_shape = tiled_mma.partition_shape_C((16, BN))
    accB = tiled_mma.make_fragment_C(acc_shape)
    accS = tiled_mma.make_fragment_C(acc_shape)
    oshape = tiled_mma.partition_shape_C((16, 32))
    oacc = [tiled_mma.make_fragment_C(oshape) for _ in range(4)]
    part = tiled_mma.make_fragment_C(oshape)
    for ng in cutlass.range_constexpr(4):
        oacc[ng].fill(0.0)
    zs = cute.make_rmem_tensor(cute.make_layout(SCORE_VALUES), Float32)
    gt = cute.make_rmem_tensor(cute.make_layout(SCORE_VALUES), Float32)
    gb = cute.make_rmem_tensor(cute.make_layout(SCORE_VALUES), Float32)
    pf = cute.make_rmem_tensor(cute.make_layout(SCORE_VALUES), Float32)
    al = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    mloc = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    pview = cute.make_layout(((4, 2), 1, BN // 16), stride=((1, 4), 0, 8))

    for it in cutlass.range(ce - cb):
        c = cb + it
        if cutlass.const_expr(PACK):
            for i in cutlass.range_constexpr(keys_per_warp):
                panel_keys[i] = idx[i]
        else:
            for vv in cutlass.range_constexpr(keys_per_warp):
                kreg[vv].fill(0.0)
                vreg[vv].fill(0.0)
                if idx[vv] >= 0:
                    key = Int64(idx[vv])
                    kreg[vv].store(_load_operand4(mK, k_base + key * mK.stride[2], 4 * lane))
                    vreg[vv].store(_load_operand4(mV, v_base + key * mV.stride[2], 4 * lane))
        if (wid == 0) & (lane < BN):
            _gather_key_record(mPos, mAm, mSid, mGeom, idx[keys_per_warp], pN, record, PACK)
        k2 = (c + Int32(2)) * Int32(BN)
        _read_operand_keys(mList, lbase, k2 + Int64(wid * keys_per_warp), klim, use_compact, idx)
        if (wid == 0) & (lane < BN):
            idx[keys_per_warp] = key_type(_key_index(mList, lbase, k2 + lane, klim, use_compact))

        _tile_geometry(
            gt,
            gb,
            sCP,
            rx,
            ry,
            rz,
            rcode,
            t0,
            c1,
            c1sq,
            rc1sq,
            a1,
            a1h,
            b1,
            m1,
            m_log2,
            rdl,
            taper_scale,
            False,
        )

        accB.fill(0.0)
        accS.fill(0.0)
        for kk in cutlass.range_constexpr(DH // 16):
            for pc in cutlass.range_constexpr(3):
                cute.copy(copy_a, ssQ[None, None, kk, pc], qrv[pc][None, None, kk])
                cute.copy(copy_b, ssK[None, None, kk, pc], krv[pc][None, None, kk])
            cute.gemm(tiled_mma, accS, qfr[0][None, None, kk], kfr[2][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qfr[1][None, None, kk], kfr[1][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qfr[2][None, None, kk], kfr[0][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qfr[0][None, None, kk], kfr[1][None, None, kk], accS)
            cute.gemm(tiled_mma, accS, qfr[1][None, None, kk], kfr[0][None, None, kk], accS)
            cute.gemm(tiled_mma, accB, qfr[0][None, None, kk], kfr[0][None, None, kk], accB)
        accB.store(accB.load() + accS.load())

        if cutlass.const_expr(PACK):
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(PACK):
            if c + 1 < ce:
                _prefetch_pieces(mKP, sK, panel_keys, pack_base, wid, lane, 3)
        else:
            for vv in cutlass.range_constexpr(keys_per_warp):
                kr = wid * keys_per_warp + vv
                _store_split4(kreg[vv], sK, Int32(kr * PLD) + 4 * lane, Int32(BN * PLD), 3)
        store_geometry = (wid == 0) & (lane < BN)
        if store_geometry:
            _store_key_record(sCP, lane, record)

        anycap = Int32(0)
        for i in cutlass.range_constexpr(SCORE_VALUES):
            xs = score_scale * accB[i]
            zs[i] = xs
            if cute.arch.fmax(xs, -xs) > cap_test:
                anycap = Int32(1)
        ncap = Int32(1) if cute.arch.vote_any_sync(anycap != 0) else Int32(0)
        for _ in cutlass.range(ncap):
            for i in cutlass.range_constexpr(SCORE_VALUES):
                zs[i] = logit_cap(zs[i])
        for ri in cutlass.range_constexpr(2):
            mloc[ri] = Float32(NEG)
        for i in cutlass.range_constexpr(SCORE_VALUES):
            val = gb[i]
            if gt[i] > Float32(0.0):
                val = cute.math.fma(gt[i], zs[i], val)
            zs[i] = val
            mloc[(i % 4) // 2] = cute.arch.fmax(mloc[(i % 4) // 2], val)
        for ri in cutlass.range_constexpr(2):
            mv = mloc[ri]
            mv = cute.arch.fmax(mv, cute.arch.shuffle_sync_bfly(mv, offset=1))
            mv = cute.arch.fmax(mv, cute.arch.shuffle_sync_bfly(mv, offset=2))
            mn = cute.arch.fmax(mv, Ms[ri])
            al[ri] = fexp(Ms[ri] - mn) if mn != Float32(NEG) else Float32(1.0)
            Ms[ri] = mn
        for i in cutlass.range_constexpr(SCORE_VALUES):
            row_ref = Ms[(i % 4) // 2]
            has_score = (gb[i] != Float32(NEG)) & (row_ref != Float32(NEG))
            pf[i] = fexp(zs[i] - row_ref) if has_score else Float32(0.0)
        for ri in cutlass.range_constexpr(2):
            t01 = (pf[2 * ri] + pf[2 * ri + 1]) + (pf[4 + 2 * ri] + pf[4 + 2 * ri + 1])
            Ss[ri] = Ss[ri] * al[ri] + t01

        hb, mb, lb = _split3_vec(pf, SCORE_VALUES)
        pv = [
            cute.make_tensor(hb.iterator, pview),
            cute.make_tensor(mb.iterator, pview),
            cute.make_tensor(lb.iterator, pview),
        ]
        for ng in cutlass.range_constexpr(4):
            part.fill(0.0)
            for kk in cutlass.range_constexpr(BN // 16):
                for pc in cutlass.range_constexpr(vpieces):
                    cute.copy(copy_v, ssV[ng][None, None, kk, pc], vrv[ng][pc][None, None, kk])
                cute.gemm(tiled_mma, part, pv[0][None, None, kk], vfr[ng][2][None, None, kk], part)
                cute.gemm(tiled_mma, part, pv[1][None, None, kk], vfr[ng][1][None, None, kk], part)
                cute.gemm(tiled_mma, part, pv[2][None, None, kk], vfr[ng][0][None, None, kk], part)
                cute.gemm(tiled_mma, part, pv[0][None, None, kk], vfr[ng][1][None, None, kk], part)
                cute.gemm(tiled_mma, part, pv[1][None, None, kk], vfr[ng][0][None, None, kk], part)
                cute.gemm(tiled_mma, part, pv[0][None, None, kk], vfr[ng][0][None, None, kk], part)
            for e in cutlass.range_constexpr(16):
                oacc[ng][e] = oacc[ng][e] * al[(e % 4) // 2] + part[e]

        if cutlass.const_expr(PACK):
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(PACK):
            if c + 1 < ce:
                _prefetch_pieces(mVP, sV, panel_keys, pack_base, wid, lane, vpieces)
        else:
            for vv in cutlass.range_constexpr(keys_per_warp):
                kr = wid * keys_per_warp + vv
                _store_split4(vreg[vv], sV, Int32(kr * PLD) + 4 * lane, Int32(BN * PLD), vpieces)

    for ri in cutlass.range_constexpr(2):
        sv = Ss[ri]
        sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=1)
        sv = sv + cute.arch.shuffle_sync_bfly(sv, offset=2)
        Ss[ri] = sv
    if cutlass.const_expr(SPLIT):
        if cutlass.const_expr(segment is None):
            pbase = ((Int64(p) * Int64(H - HL) + Int64(hd)) * Int64(TR) + Int64(a)) * Int64(
                NS
            ) + Int64(sp)
        else:
            pbase = segment_slot
        for ri in cutlass.range_constexpr(2):
            rl = wid * 16 + g + 8 * ri
            prow = pbase * Int64(BM) + Int64(rl)
            emit = cutlass.Boolean(True)
            for ng in cutlass.range_constexpr(4):
                for nt in cutlass.range_constexpr(4):
                    dim = ng * 32 + nt * 8 + 2 * t0
                    o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    o2[0] = oacc[ng][4 * nt + 2 * ri] if emit else Float32(0.0)
                    o2[1] = oacc[ng][4 * nt + 2 * ri + 1] if emit else Float32(0.0)
                    cute.make_tensor(
                        mPO.iterator + cute.assume(prow * Int64(DH) + Int64(dim), divby=2),
                        cute.make_layout(2),
                    ).store(o2.load())
            if t0 == 0:
                mPM[prow * Int64(2)] = Ms[ri] if emit else Float32(0.0)
                mPM[prow * Int64(2) + Int64(1)] = Ss[ri] if emit else Float32(0.0)
    else:
        for ri in cutlass.range_constexpr(2):
            r = a * BM + wid * 16 + g + 8 * ri
            live = (rcode[ri] >= 0) & (Ss[ri] > Float32(0.0))
            emit = cutlass.Boolean(True)
            sden = Ss[ri] if live else Float32(1.0)
            normalizer = rhm[ri] / sden if live else Float32(0.0)
            lsev = Float32(0.0)
            if live:
                lsev = Ms[ri] + cute.math.log2(Ss[ri]) * Float32(LN2)
            if r < NR:
                orow = (Int64(p) * Int64(NR) + Int64(r)) * Int64(H)
                for ng in cutlass.range_constexpr(4):
                    for nt in cutlass.range_constexpr(4):
                        dim = ng * 32 + nt * 8 + 2 * t0
                        o2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                        o2[0] = oacc[ng][4 * nt + 2 * ri] * normalizer if emit else Float32(0.0)
                        o2[1] = oacc[ng][4 * nt + 2 * ri + 1] * normalizer if emit else Float32(0.0)
                        ooff = (orow + Int64(h)) * Int64(DH) + Int64(dim)
                        cute.make_tensor(
                            mO.iterator + cute.assume(ooff, divby=2), cute.make_layout(2)
                        ).store(o2.load())
                if t0 == 0:
                    mL[(Int64(p) * Int64(H) + Int64(h)) * Int64(NR) + Int64(r)] = lsev


@cute.kernel
def _attn_kernel(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mKP: cute.Tensor,
    mVP: cute.Tensor,
    mGeom: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPrm: cute.Tensor,
    mHm: cute.Tensor,
    mList: cute.Tensor,
    mCnt: cute.Tensor,
    mO: cute.Tensor,
    mL: cute.Tensor,
    mPO: cute.Tensor,
    mPM: cute.Tensor,
    N: Int64,
    NR: Int32,
    row0: Int64,
    TR: Int32,
    NS: Int32,
    LCAP: Int32,
    tasks: Int32,
    sms: Int32,
    scale: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    SPLIT: cutlass.Constexpr[bool],
    PACK: cutlass.Constexpr[bool],
    PARTITIONED: cutlass.Constexpr[bool],
    FULL_SCAN: cutlass.Constexpr[bool],
):
    bx, _, pack = _dense_block(TR, NS, H - HL)
    group = bx // NS
    split_id = bx % NS
    list_group = Int64(pack) * Int64(TR) + Int64(group)
    if cutlass.const_expr(PARTITIONED):
        active_splits = NS
        execute = mCnt[list_group * Int64(NS) + Int64(split_id)] != 0
    else:
        count = Int32(-1) if cutlass.const_expr(FULL_SCAN) else mCnt[list_group]
        if cutlass.const_expr(PACK and not FULL_SCAN):
            count = _compact_count(count)
        active_splits = _active_splits(count, N, NS, tasks, sms)
        execute = split_id < active_splits
    if execute:
        _attention_body(
            mQ,
            mK,
            mV,
            mKP,
            mVP,
            mGeom,
            mPos,
            mAm,
            mSid,
            mPrm,
            mHm,
            mList,
            mCnt,
            mO,
            mL,
            mPO,
            mPM,
            N,
            NR,
            row0,
            TR,
            NS,
            LCAP,
            active_splits,
            scale,
            H,
            HL,
            SPLIT,
            PACK,
            PARTITIONED,
            FULL_SCAN,
        )


@cute.jit
def _streamk_bins(total, capacity):
    return total if total < Int64(capacity) else Int64(capacity)


@cute.jit
def _task_chunks(mCnt, task, TR, N, HD: cutlass.Constexpr[int], FULL_SCAN: cutlass.Constexpr[bool]):
    count = Int64(-1)
    if cutlass.const_expr(not FULL_SCAN):
        tile = task % TR
        pack = task // (TR * HD)
        count = Int64(_compact_count(mCnt[Int64(pack) * TR + tile]))
    count = count if count >= 0 else N
    return Int32(cute.ceil_div(count, BN))


_PLAN_THREADS = 1024


@cute.jit
def _plan_streamk_body(
    mCnt,
    mStart,
    mFirst,
    N,
    TR,
    tasks,
    capacity,
    HD: cutlass.Constexpr[int],
    FULL_SCAN: cutlass.Constexpr[bool],
    THREADS: cutlass.Constexpr[int],
):
    """Prefix of panel counts in (pack, dense head, virtual tile) order."""
    tid, _, _ = cute.arch.thread_idx()
    lane, wid = tid % 32, tid // 32
    warps = THREADS // 32
    sums = cutlass.utils.SmemAllocator().allocate_tensor(
        Int32, cute.make_layout(warps + 1), byte_alignment=16
    )
    per_thread = cute.ceil_div(tasks, THREADS)
    first_task = tid * per_thread
    local = Int32(0)
    for i in cutlass.range(per_thread):
        task = first_task + i
        if task < tasks:
            local += _task_chunks(mCnt, task, TR, N, HD, FULL_SCAN)
    inclusive = local
    for shift in cutlass.range_constexpr(5):
        prefix = cute.arch.shuffle_sync_up(inclusive, offset=1 << shift)
        if lane >= (1 << shift):
            inclusive += prefix
    if lane == 31:
        sums[wid] = inclusive
    cute.arch.sync_threads()
    if wid == 0:
        warp_sum = sums[lane] if lane < warps else Int32(0)
        warp_prefix = warp_sum
        for shift in cutlass.range_constexpr(5):
            prefix = cute.arch.shuffle_sync_up(warp_prefix, offset=1 << shift)
            if lane >= (1 << shift):
                warp_prefix += prefix
        if lane < warps:
            sums[lane] = warp_prefix - warp_sum
        if lane == warps - 1:
            sums[warps] = warp_prefix
    cute.arch.sync_threads()

    total = Int64(sums[warps])
    bins = _streamk_bins(total, capacity)
    running = sums[wid] + (inclusive - local)
    for i in cutlass.range(per_thread):
        task = first_task + i
        if task < tasks:
            chunks = _task_chunks(mCnt, task, TR, N, HD, FULL_SCAN)
            mStart[task] = running
            if (chunks > 0) & (bins > 0):
                first_bin = (Int64(running) * bins + total - Int64(1)) // total
                end_bin = (Int64(running + chunks) * bins + total - Int64(1)) // total
                for i_bin in cutlass.range(end_bin - first_bin):
                    mFirst[first_bin + i_bin] = task
            running += chunks
    if tid == 0:
        mStart[tasks] = Int32(total)


@cute.kernel
def _plan_streamk(
    mCnt,
    mStart,
    mFirst,
    N: Int64,
    TR: Int32,
    tasks: Int32,
    capacity: Int32,
    HD: cutlass.Constexpr[int],
    FULL_SCAN: cutlass.Constexpr[bool],
):
    _plan_streamk_body(mCnt, mStart, mFirst, N, TR, tasks, capacity, HD, FULL_SCAN, _PLAN_THREADS)


@cute.kernel
def _attn_streamk_kernel(
    mQ,
    mK,
    mV,
    mKP,
    mVP,
    mGeom,
    mPos,
    mAm,
    mSid,
    mPrm,
    mHm,
    mList,
    mCnt,
    mO,
    mL,
    mPO,
    mPM,
    mStart,
    mFirst,
    N: Int64,
    NR: Int32,
    row0: Int64,
    TR: Int32,
    LCAP: Int32,
    tasks: Int32,
    sms: Int32,
    windows: Int32,
    bin_capacity: Int32,
    scale: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    FULL_SCAN: cutlass.Constexpr[bool],
):
    cta, _, _ = cute.arch.block_idx()
    total = Int64(mStart[tasks])
    bins = _streamk_bins(total, bin_capacity)
    smem = cutlass.utils.SmemAllocator()
    tiles = (
        smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(3 * BM * PLD), byte_alignment=16),
        smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(3 * BN * PLD), byte_alignment=16),
        smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(3 * BN * PLD), byte_alignment=16),
        smem.allocate_tensor(Int32, cute.make_layout(BN * 4), byte_alignment=16),
    )
    bin_id = Int64(cta)
    if (bins > 0) & (bin_id < bins):
        pos = bin_id * total // bins
        end = (bin_id + Int64(1)) * total // bins
        task = mFirst[bin_id]
        while (pos < end) & (task < tasks):
            task_start = Int64(mStart[task])
            task_end = Int64(mStart[task + 1])
            segment_end = task_end if task_end < end else end
            if segment_end > pos:
                tile = task % TR
                pack_head = task // TR
                head = pack_head % (H - HL)
                pack = pack_head // (H - HL)
                segment = (
                    tile,
                    head,
                    pack,
                    pos - task_start,
                    segment_end - task_start,
                    Int64(task) + bin_id,
                )
                cute.arch.sync_threads()
                _attention_body(
                    mQ,
                    mK,
                    mV,
                    mKP,
                    mVP,
                    mGeom,
                    mPos,
                    mAm,
                    mSid,
                    mPrm,
                    mHm,
                    mList,
                    mCnt,
                    mO,
                    mL,
                    mPO,
                    mPM,
                    N,
                    NR,
                    row0,
                    TR,
                    Int32(1),
                    LCAP,
                    Int32(1),
                    scale,
                    H,
                    HL,
                    True,
                    True,
                    False,
                    FULL_SCAN,
                    segment,
                    tiles,
                )
                pos = segment_end
            task += Int32(1)


@cute.jit
def _streamk_partial_span(mStart, task, tasks, capacity, within, ROWS: cutlass.Constexpr[int]):
    total = Int64(mStart[tasks])
    bins = _streamk_bins(total, capacity)
    start, end = Int64(mStart[task]), Int64(mStart[task + 1])
    first_bin = Int64(0)
    count = Int32(0)
    if (bins > 0) & (end > start):
        first_bin = ((start + Int64(1)) * bins - Int64(1)) // total
        last_bin = (end * bins - Int64(1)) // total
        count = Int32(last_bin - first_bin + Int64(1))
    return (Int64(task) + first_bin) * ROWS + within, count


@cute.jit
def _add_partial(result, denom, mPO, mPM, split_row, maximum, lane):
    factor = fexp(mPM[2 * split_row] - maximum) if maximum != Float32(NEG) else Float32(0.0)
    denom += factor * mPM[2 * split_row + 1]
    result.store(result.load() + _ld4(mPO, split_row * DH + lane * 4) * factor)
    return denom


@cute.kernel
def _combine_kernel(
    mPrm,
    mHm,
    mCnt,
    mPO,
    mPM,
    mO,
    mL,
    mStart,
    N: Int64,
    NR: Int32,
    TR: Int32,
    NS: Int32,
    tasks: Int32,
    sms: Int32,
    bin_capacity: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    PACK: cutlass.Constexpr[bool],
    PARTITIONED: cutlass.Constexpr[bool],
    FULL_SCAN: cutlass.Constexpr[bool],
    STREAMK: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    per_head = cute.ceil_div(NR, 4)
    pack_head = bx // per_head
    dense_head, pack = pack_head % (H - HL), pack_head // (H - HL)
    virtual_row = bx % per_head * 4 + tid // 32
    row = virtual_row
    lane = tid % 32
    head = dense_head + HL
    if row < NR:
        tile = virtual_row // BM
        within = virtual_row % BM
        list_group = Int64(pack) * Int64(TR) + Int64(tile)
        if cutlass.const_expr(STREAMK):
            task = pack_head * TR + tile
            first, valid_splits = _streamk_partial_span(
                mStart, task, tasks, bin_capacity, within, BM
            )
        else:
            if cutlass.const_expr(PARTITIONED):
                valid_splits = NS
            else:
                count = Int32(-1) if cutlass.const_expr(FULL_SCAN) else mCnt[list_group]
                if cutlass.const_expr(PACK and not FULL_SCAN):
                    count = _compact_count(count)
                valid_splits = _active_splits(count, N, NS, tasks, sms)
            first = ((Int64(pack) * (H - HL) + dense_head) * TR + tile) * NS * BM + within
        maximum = Float32(NEG)
        for split_id in cutlass.range(valid_splits):
            present = cutlass.Boolean(True)
            if cutlass.const_expr(PARTITIONED):
                present = mCnt[list_group * Int64(NS) + Int64(split_id)] != 0
            if present:
                state = (first + Int64(split_id) * BM) * 2
                maximum = cute.arch.fmax(maximum, mPM[state])
        denom = Float32(0.0)
        result = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        result.fill(0.0)
        for split_id in cutlass.range(valid_splits):
            present = cutlass.Boolean(True)
            if cutlass.const_expr(PARTITIONED):
                present = mCnt[list_group * Int64(NS) + Int64(split_id)] != 0
            if present:
                split_row = first + Int64(split_id) * BM
                denom = _add_partial(result, denom, mPO, mPM, split_row, maximum, lane)
        row_base = (Int64(pack) * NR + row) * H
        gain = Float32(0.0)
        lse_value = Float32(0.0)
        if denom > Float32(0.0):
            gain = mHm[row_base + head] / denom
            lse_value = maximum + cute.math.log2(denom) * Float32(LN2)
        out_index = (row_base + head) * DH + lane * 4
        cute.make_tensor(mO.iterator + cute.assume(out_index, divby=4), cute.make_layout(4)).store(
            result.load() * gain
        )
        if lane == 0:
            mL[(Int64(pack) * H + head) * NR + row] = lse_value


@cute.jit
def _host(
    mQ,
    mK,
    mV,
    mKP,
    mVP,
    mGeom,
    mPos,
    mAm,
    mSid,
    mPrm,
    mHm,
    mRp,
    mTc,
    mList,
    mCnt,
    mO,
    mL,
    mPO,
    mPM,
    mStart,
    mFirst,
    N: Int64,
    NR: Int32,
    TR1: Int32,
    W: Int64,
    row0: Int64,
    TR: Int32,
    P: Int32,
    NS: Int32,
    LCAP: Int32,
    sms: Int32,
    windows: Int32,
    scale: Float32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    SPLIT: cutlass.Constexpr[bool],
    PACK: cutlass.Constexpr[bool],
    PARTITIONED: cutlass.Constexpr[bool],
    FULL_SCAN: cutlass.Constexpr[bool],
    STREAMK: cutlass.Constexpr[bool],
    stream,
):
    tasks = TR * (H - HL) * P
    bin_capacity = sms * windows
    if cutlass.const_expr(PACK or not FULL_SCAN):
        if cutlass.const_expr(PARTITIONED):
            _compact_range_kernel(
                mPos, mAm, mSid, mPrm, mList, mCnt, N, NR, row0, TR, NS, LCAP
            ).launch(grid=[TR * P * NS, 1, 1], block=[_RANGE_THREADS, 1, 1], stream=stream)
        else:
            prep_ctas = Int32(0) if cutlass.const_expr(FULL_SCAN) else TR * P
            if cutlass.const_expr(PACK):
                prep_ctas += cute.ceil_div(N, PREPARE_KEYS) * P * (H - HL)
            _prepare_kernel(
                mK,
                mV,
                mKP,
                mVP,
                mGeom,
                mPos,
                mAm,
                mSid,
                mPrm,
                mRp,
                mTc,
                mList,
                mCnt,
                N,
                NR,
                TR1,
                W,
                row0,
                TR,
                P,
                H,
                HL,
                PACK,
                FULL_SCAN,
                LCAP,
            ).launch(grid=[prep_ctas, 1, 1], block=[512, 1, 1], stream=stream)
    if cutlass.const_expr(STREAMK):
        _plan_streamk(mCnt, mStart, mFirst, N, TR, tasks, bin_capacity, H - HL, FULL_SCAN).launch(
            grid=[1, 1, 1], block=[_PLAN_THREADS, 1, 1], stream=stream
        )
        _attn_streamk_kernel(
            mQ,
            mK,
            mV,
            mKP,
            mVP,
            mGeom,
            mPos,
            mAm,
            mSid,
            mPrm,
            mHm,
            mList,
            mCnt,
            mO,
            mL,
            mPO,
            mPM,
            mStart,
            mFirst,
            N,
            NR,
            row0,
            TR,
            LCAP,
            tasks,
            sms,
            windows,
            bin_capacity,
            scale,
            H,
            HL,
            FULL_SCAN,
        ).launch(grid=[bin_capacity, 1, 1], block=[NT, 1, 1], stream=stream, min_blocks_per_mp=2)
    else:
        _attn_kernel(
            mQ,
            mK,
            mV,
            mKP,
            mVP,
            mGeom,
            mPos,
            mAm,
            mSid,
            mPrm,
            mHm,
            mList,
            mCnt,
            mO,
            mL,
            mPO,
            mPM,
            N,
            NR,
            row0,
            TR,
            NS,
            LCAP,
            tasks,
            sms,
            scale,
            H,
            HL,
            SPLIT,
            PACK,
            PARTITIONED,
            FULL_SCAN,
        ).launch(
            grid=[TR * NS * (H - HL) * P, 1, 1],
            block=[NT, 1, 1],
            stream=stream,
            smem_merge_branch_allocs=True,
            min_blocks_per_mp=2,
        )
    if cutlass.const_expr(SPLIT or STREAMK):
        _combine_kernel(
            mPrm,
            mHm,
            mCnt,
            mPO,
            mPM,
            mO,
            mL,
            mStart,
            N,
            NR,
            TR,
            NS,
            tasks,
            sms,
            bin_capacity,
            H,
            HL,
            PACK,
            PARTITIONED,
            FULL_SCAN,
            STREAMK,
        ).launch(grid=[cute.ceil_div(NR, 4) * (H - HL) * P, 1, 1], block=[128, 1, 1], stream=stream)


_cache = {}
_compile_lock = threading.Lock()


def _fake1d(dtype):
    return cute.runtime.make_fake_tensor(dtype, (cute.sym_int64(),), stride=(1,), assumed_align=16)


def _fake_operand(heads):
    shape = (cute.sym_int32(), heads, cute.sym_int32(), DH)
    return cute.runtime.make_fake_tensor(
        Float32,
        shape,
        tuple(cute.sym_int64() for _ in range(4)),
        assumed_align=4,
    )


def _compiled(H, HL, split, pack, partitioned, full_scan, streamk):
    key = (H, HL, split, pack, partitioned, full_scan, streamk)
    with _compile_lock:
        fn = _cache.get(key)
        if fn is None:
            f32, i32, bf16 = Float32, Int32, cutlass.BFloat16
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            operands = [_fake_operand(H) for _ in range(3)]
            tensors = [
                _fake1d(t)
                for t in (
                    bf16,
                    bf16,
                    i32,
                    f32,
                    i32,
                    i32,
                    f32,
                    f32,
                    i32,
                    i32,
                    i32,
                    i32,
                    f32,
                    f32,
                    f32,
                    f32,
                    i32,
                    i32,
                )
            ]
            fn = cute.compile(
                _host,
                *operands,
                *tensors,
                Int64(1),
                Int32(1),
                Int32(1),
                Int64(1),
                Int64(0),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                Float32(1.0),
                H,
                HL,
                split,
                pack,
                partitioned,
                full_scan,
                streamk,
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
    return fn


_SMS = {}


def _num_sms(dev):
    n = _SMS.get(dev)
    if n is None:
        n = _SMS[dev] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return n


def _pick_splits(ctas, N, nsm):
    """Column splits per (row tile, head), a shape-only scheduling choice (resident CTA slots): minimize CTA rounds x (chunks per split + one chunk of prologue), plus one chunk for the combine launch; the chunk count of a row tile is estimated from N (a droplet row tile reaches at most ~24k columns inside the cutoff)."""
    nch = -(-min(N, 24000) // BN)
    best, best_cost = 1, None
    for ns in range(1, 17):
        if ns > 1 and nch < 4 * ns:
            break
        rounds = -(-ctas * ns // nsm)
        cost = rounds * (nch / ns + 1.0) + (1.0 if ns > 1 else 0.0)
        if best_cost is None or cost < best_cost * 0.98:
            best, best_cost = ns, cost
    return best


_ARENA = {}
_retired = []


def _ws(dev, name, n, dtype):
    """A grow-only workspace of at least ``n`` elements (a prefix view)."""
    key = (str(dev), name)
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < n:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"sm80 list_fwd_six_term_dense: workspace {name} must grow to {n} during graph capture (warm the shape eagerly first)"
            )
        if buf is not None:
            _retired.append(buf)
        buf = _ARENA[key] = torch.empty(max(int(n), 1), dtype=dtype, device=dev)
    return buf[: max(int(n), 1)]


def _workspace(device, list_slots, capacity, partial_rows, packed_size, geometry_size):
    return (
        _ws(device, "kp", packed_size, torch.bfloat16),
        _ws(device, "vp", packed_size, torch.bfloat16),
        _ws(device, "geom", geometry_size, torch.int32),
        _ws(device, "clist", list_slots * capacity, torch.int32),
        _ws(device, "ccnt", list_slots, torch.int32),
        _ws(device, "po", partial_rows * DH, torch.float32),
        _ws(device, "pm", partial_rows * 2, torch.float32),
    )


def _plan(P: int, H: int, NR: int, N: int, sms: int) -> dict:
    """The host-side route of one call (pure Python: shape + CTA slots only, no data): which engines / splits / windows ``run`` compiles and launches."""
    HL = H // 2
    HD = H - HL
    TR = (NR + BM - 1) // BM
    tasks = TR * HD * P
    ns = _pick_splits(tasks, N, sms)
    if N >= 65536 and tasks < 3 * sms:
        ns = max(ns, 4)
    elif N >= 65536 and tasks < 8 * sms:
        ns = max(ns, 2)
    elif N >= 8192 and tasks <= sms:
        ns = max(ns, 3)
    split = ns > 1
    pack = 3 * HD <= 2 * H and TR >= 16 and 4096 <= N <= 2**30
    full_scan = not pack and N <= 4096 and tasks <= sms // 4 and not (split and N < 2048)
    pack = pack or (full_scan and 3 * HD <= 2 * H and N >= 2048)
    if pack and full_scan:
        ns = min(ns, max(1, sms // tasks))
        split = ns > 1
    partitioned = split and not pack and not full_scan and N <= 8192 and tasks <= sms // 4
    if not pack and not full_scan and not partitioned and N <= 4096 and sms // 4 < tasks <= sms:
        ns = min(ns, sms // tasks)
        split = ns > 1
    if full_scan:
        capacity, list_slots = 1, 1
    elif partitioned:
        capacity = ((N + 32 * ns - 1) // (32 * ns)) * 32
        list_slots = P * TR * ns
    else:
        capacity = min(N, 32768)
        list_slots = P * TR
    waves = (tasks * ns + sms - 1) // sms
    streamk = (
        pack
        and not full_scan
        and not partitioned
        and N >= 4096
        and 2 <= waves <= 48
        and tasks * ((N + BN - 1) // BN) < 2**31 - 1
    )
    windows = max(1, waves // 4) if streamk else 1
    return dict(
        tasks=tasks,
        ns=ns,
        split=split,
        pack=pack,
        full_scan=full_scan,
        partitioned=partitioned,
        capacity=capacity,
        list_slots=list_slots,
        waves=waves,
        streamk=streamk,
        windows=windows,
    )


def route_name(r: dict) -> str:
    """A short label of a ``_plan`` route (the engine set it launches)."""
    parts = ["pack" if r["pack"] else "list"]
    parts += [n for n in ("full_scan", "partitioned") if r[n]]
    parts += ["split"] if r["split"] else []
    parts += ["streamk"] if r["streamk"] else []
    return "+".join(parts)


def run(
    q,
    k,
    v,
    pos,
    amask,
    sid,
    params,
    head_mask,
    tile_rowptr,
    tile_cols,
    gen_code,
    scale,
    row0,
    o,
    lse,
):
    P, H, NR, _ = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = H // 2
    HD = H - HL
    TR1 = int(tile_rowptr.shape[1])
    W = int(tile_cols.shape[1])
    TR = (NR + BM - 1) // BM
    dev = q.device
    sms = CTA_SLOTS_PER_SM * _num_sms(dev)
    r = _plan(P, H, NR, N, sms)
    tasks, ns, split, pack, full_scan, partitioned = (
        r["tasks"],
        r["ns"],
        r["split"],
        r["pack"],
        r["full_scan"],
        r["partitioned"],
    )
    capacity, list_slots = r["capacity"], r["list_slots"]
    streamk, windows = r["streamk"], r["windows"]
    partial_rows = P * HD * TR * ns * BM if split else 1
    if streamk:
        partial_rows = (tasks + sms * windows) * BM
    packed_size = P * HD * N * (3 * DH) if pack else 8
    kp, vp, geom, clist, ccnt, po, pm = _workspace(
        dev,
        list_slots,
        capacity,
        partial_rows,
        packed_size,
        P * N * 4 if pack else 4,
    )
    if streamk:
        starts = _ws(dev, "starts", tasks + 1, torch.int32)
        firsts = _ws(dev, "firsts", sms * windows, torch.int32)
    else:
        starts, firsts = ccnt, ccnt
    fn = _compiled(H, HL, split, pack, partitioned, full_scan, streamk)
    fn(
        q,
        k,
        v,
        kp,
        vp,
        geom,
        pos.view(-1),
        amask.view(-1),
        sid.view(-1),
        params.reshape(-1),
        head_mask.view(-1),
        tile_rowptr.view(-1),
        tile_cols.view(-1),
        clist,
        ccnt,
        o.view(-1),
        lse.view(-1),
        po,
        pm,
        starts,
        firsts,
        N,
        NR,
        TR1,
        W,
        int(row0),
        TR,
        P,
        ns,
        capacity,
        sms,
        windows,
        float(scale),
    )
