# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Periodic dense-head FlashAttention-style backward over contract-v3 tile tables (H100, CuTe DSL)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutils
import torch
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
EMPTY_THR = -5.0e29
KNEE, WIDTH = 8.0, 2.0

QS = 132
KS = 136
PS = 136
KPL = 32 * KS
PSTW = 4100
XS = 132
KQS = 36
WS_BUDGET = 12 << 30
QS2 = 136
QPL = 64 * QS2
KS2 = 136
KPL2 = 32 * KS2
PS2 = 72
PPL = 32 * PS2
XS2 = 136
XPL = 32 * XS2
KQS2 = 40
KQPL = 32 * KQS2
LBS = 36
ECAP = 4096
RDS = 132
RDW = 16 * RDS


def _gld(t, off):
    return cute.make_tensor(t.iterator + off, cute.make_layout(1))[0]


def _gst(t, off, val):
    v = cute.make_tensor(t.iterator + off, cute.make_layout(1))
    v[0] = val


U32 = cutlass.Uint32
HIMASK = 0xFFFF0000


def _split3(src32, dh, dm, dl):
    """Exact 3-way bf16 split by truncation: x = hi + mid + lo (each exactly representable in bf16); packs the upper halves of pairs with PRMT (no F2F conversions)."""
    dhu = cute.recast_tensor(dh, U32)
    dmu = cute.recast_tensor(dm, U32)
    dlu = cute.recast_tensor(dl, U32)
    for i in range(cute.size(src32) // 2):
        x0 = src32[2 * i]
        x1 = src32[2 * i + 1]
        u0 = x0.bitcast(U32)
        u1 = x1.bitcast(U32)
        r0 = x0 - (u0 & U32(HIMASK)).bitcast(F32)
        r1 = x1 - (u1 & U32(HIMASK)).bitcast(F32)
        v0 = r0.bitcast(U32)
        v1 = r1.bitcast(U32)
        l0 = r0 - (v0 & U32(HIMASK)).bitcast(F32)
        l1 = r1 - (v1 & U32(HIMASK)).bitcast(F32)
        dhu[i] = cute.arch.prmt(u0, u1, U32(0x7632))
        dmu[i] = cute.arch.prmt(v0, v1, U32(0x7632))
        dlu[i] = cute.arch.prmt(l0.bitcast(U32), l1.bitcast(U32), U32(0x7632))


def _mma6x(tiled_mma, acc, acc1, acc2, ah, am, al, bh, bm, bl):
    """six_term with three independent accumulator chains of two products each: acc2 += lh + hl, acc1 += mm + mh, acc += hm + hh."""
    cute.gemm(tiled_mma, acc2, al, bh, acc2)
    cute.gemm(tiled_mma, acc1, am, bm, acc1)
    cute.gemm(tiled_mma, acc, ah, bm, acc)
    cute.gemm(tiled_mma, acc2, ah, bl, acc2)
    cute.gemm(tiled_mma, acc1, am, bh, acc1)
    cute.gemm(tiled_mma, acc, ah, bh, acc)


def _mma6(tiled_mma, acc, ah, am, al, bh, bm, bl):
    cute.gemm(tiled_mma, acc, al, bh, acc)
    cute.gemm(tiled_mma, acc, ah, bl, acc)
    cute.gemm(tiled_mma, acc, am, bm, acc)
    cute.gemm(tiled_mma, acc, am, bh, acc)
    cute.gemm(tiled_mma, acc, ah, bm, acc)
    cute.gemm(tiled_mma, acc, ah, bh, acc)


def _sv(t, off, layout):
    """smem view at element offset off with an asserted 16-byte alignment (ldmatrix sources)."""
    ptr = cute.make_ptr(
        t.element_type, (t.iterator + off).toint(), cute.AddressSpace.smem, assumed_align=16
    )
    return cute.make_tensor(ptr, layout)


def _v4(t, off):
    """4-element global view with an asserted 16-byte alignment (vector load / store)."""
    ptr = cute.make_ptr(
        t.element_type, (t.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=16
    )
    return cute.make_tensor(ptr, cute.make_layout(4))


def _cpa4(dst_t, doff, src_t, soff):
    src = cute.make_ptr(
        src_t.element_type, (src_t.iterator + soff).toint(), cute.AddressSpace.gmem, assumed_align=4
    )
    prims.cp_async_shared_global(dst_t.iterator + doff, src, 4, _LCM.CA)


def _cpa(dst_t, doff, src_t, soff, nbytes):
    src = cute.make_ptr(
        src_t.element_type,
        (src_t.iterator + soff).toint(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    prims.cp_async_shared_global(dst_t.iterator + doff, src, 16, _LCM.CG, cp_size=nbytes)


@cute.kernel
def _kprep(gO, gdO, gD, N: I32, NP: I32, HD: I32, sol: I64, sop: I64, sor: I64):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    i = bx * 4 + warp
    h = by
    z = bz
    ln = z // NP
    p = z - ln * NP
    if i < N:
        base = I64(ln) * sol + I64(p) * sop + I64(i) * sor + I64(h) * 128
        acc = F32(0.0)
        for j in cutlass.range_constexpr(4):
            off = base + lane + j * 32
            acc = acc + _gld(gO, off) * _gld(gdO, off)
        acc = cute.arch.warp_reduction_sum(acc)
        if lane == 0:
            _gst(gD, (I64(z) * HD + h) * N + i, acc)


@cute.kernel
def _kpst(gOff, gPair, gCnt, gPst, gLb, gLive, z0: I32, CAPT: I32, CAPT1: I32, CAPE: I32):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    t = bx
    zz = by
    z = z0 + zz
    smem = cutils.SmemAllocator()
    sP = smem.allocate_tensor(I32, cute.make_layout(4096), byte_alignment=16)
    sW = smem.allocate_tensor(I32, cute.make_layout(8), byte_alignment=16)
    nnz = _gld(gCnt, I64(z) * 3)
    if t < nnz:
        _tile_pst(gOff, gPair, gPst, sP, sW, z, zz, t, CAPT, CAPT1, CAPE, tid, tid % 32, tid // 32)
        cute.arch.barrier()
        _tile_live(gLb, gPst, gLive, z, zz, t, CAPT, tid % 32, tid // 32)


@cute.jit
def _tile_pst(gOff, gPair, gPst, sP, sW, z, zz, t, CAPT, CAPT1, CAPE, tid, lane, warp):
    """Build pst with run-start marks followed by a balanced block-wide suffix-min scan."""
    fbase = I64(z) * CAPT1
    ebase = I64(z) * CAPE
    pbase = (I64(zz) * CAPT + t) * PSTW
    e_s = _gld(gOff, fbase + t)
    e_e = _gld(gOff, fbase + t + 1)
    ne = I32(e_e - e_s)
    for q in cutlass.range_constexpr(16):
        sP[tid + q * 256] = ne
    cute.arch.barrier()
    for e in cutlass.range(tid, ne, 256, unroll=4):
        pe = _gld(gPair, ebase + e_s + e)
        pp = I32(-1)
        if e > 0:
            pp = _gld(gPair, ebase + e_s + e - 1)
        if pe != pp:
            sP[pe] = e
    cute.arch.barrier()
    loc = cute.make_rmem_tensor(cute.make_layout(16), I32)
    m = ne
    for j in cutlass.range_constexpr(16):
        m = cutlass.min(m, sP[tid * 16 + 15 - j])
        loc[15 - j] = m
    xs = m
    for d in cutlass.range_constexpr(5):
        ys = cute.arch.shuffle_sync_down(xs, 1 << d)
        if lane + (1 << d) < 32:
            xs = cutlass.min(xs, ys)
    ex = cute.arch.shuffle_sync_down(xs, 1)
    if lane == 31:
        ex = ne
    if lane == 0:
        sW[warp] = xs
    cute.arch.barrier()
    carry = ex
    for w in cutlass.range_constexpr(8):
        if w > warp:
            carry = cutlass.min(carry, sW[w])
    ov = cute.make_rmem_tensor(cute.make_layout(4), I32)
    for q4 in cutlass.range_constexpr(4):
        for u in cutlass.range_constexpr(4):
            ov[u] = cutlass.min(loc[q4 * 4 + u], carry)
        _v4(gPst, pbase + tid * 16 + q4 * 4).store(ov.load())
    if tid < PSTW - 4096:
        _gst(gPst, pbase + 4096 + tid, ne)


@cute.jit
def _tile_live(gLb, gPst, gLive, z, zz, t, CAPT, lane, warp):
    """Per kept tile: row block w (rows 16w..16w+15) is live iff it has a core image (lb > EMPTY) or a band entry."""
    lbb = (I64(z) * CAPT + t) * 4096 + warp * 512 + lane * 16
    anyl = I32(0)
    for q in cutlass.range_constexpr(4):
        v4 = _v4(gLb, lbb + q * 4).load()
        for u in cutlass.range_constexpr(4):
            if v4[u] > EMPTY_THR:
                anyl = I32(1)
    pbase = (I64(zz) * CAPT + t) * PSTW
    p0 = _gld(gPst, pbase + warp * 512)
    p1 = _gld(gPst, pbase + warp * 512 + 512)
    if p1 > p0:
        anyl = I32(1)
    lv = cute.arch.warp_reduction_max(anyl)
    if lane == 0:
        _gst(gLive, (I64(zz) * CAPT + t) * 8 + warp, lv)


def _split_pair(x0, x1):
    u0 = x0.bitcast(U32)
    u1 = x1.bitcast(U32)
    r0 = x0 - (u0 & U32(HIMASK)).bitcast(F32)
    r1 = x1 - (u1 & U32(HIMASK)).bitcast(F32)
    v0 = r0.bitcast(U32)
    v1 = r1.bitcast(U32)
    l0 = r0 - (v0 & U32(HIMASK)).bitcast(F32)
    l1 = r1 - (v1 & U32(HIMASK)).bitcast(F32)
    return (
        U32(cute.arch.prmt(u0, u1, U32(0x7632))),
        U32(cute.arch.prmt(v0, v1, U32(0x7632))),
        U32(cute.arch.prmt(l0.bitcast(U32), l1.bitcast(U32), U32(0x7632))),
    )


@cute.kernel
def _ksplit(
    gQ,
    gK,
    gV,
    gdO,
    gO,
    gD,
    pQ,
    pK,
    pV,
    pdO,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    sol: I64,
    sop: I64,
    sor: I64,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    i = bx * 4 + warp
    h = by
    z = bz
    ln = z // NP
    p = z - ln * NP
    if i < N:
        qoff = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh + I64(i) * sqr + lane * 4
        ooff = I64(ln) * sol + I64(p) * sop + I64(i) * sor + I64(h) * 128 + lane * 4
        poff = (I64(z) * HD + h) * N + i
        pstride = I64(NLP) * HD * N * 64
        woff = poff * 64 + lane * 2
        for which in cutlass.range_constexpr(4):
            src = gQ
            dst = pQ
            off = qoff
            if cutlass.const_expr(which == 1):
                src = gK
                dst = pK
            if cutlass.const_expr(which == 2):
                src = gV
                dst = pV
            if cutlass.const_expr(which == 3):
                src = gdO
                dst = pdO
                off = ooff
            x0 = _gld(src, off)
            x1 = _gld(src, off + 1)
            x2 = _gld(src, off + 2)
            x3 = _gld(src, off + 3)
            h01, m01, l01 = _split_pair(x0, x1)
            h23, m23, l23 = _split_pair(x2, x3)
            _gst(dst, woff, h01.bitcast(I32))
            _gst(dst, woff + 1, h23.bitcast(I32))
            _gst(dst, pstride + woff, m01.bitcast(I32))
            _gst(dst, pstride + woff + 1, m23.bitcast(I32))
            _gst(dst, 2 * pstride + woff, l01.bitcast(I32))
            _gst(dst, 2 * pstride + woff + 1, l23.bitcast(I32))
            if cutlass.const_expr(which == 3):
                dd = (
                    x0 * _gld(gO, off)
                    + x1 * _gld(gO, off + 1)
                    + x2 * _gld(gO, off + 2)
                    + x3 * _gld(gO, off + 3)
                )
                dd = cute.arch.warp_reduction_sum(dd)
                if lane == 0:
                    _gst(gD, (I64(z) * HD + h) * N + i, dd)


@cute.kernel
def _kprepall(
    gQ,
    gK,
    gV,
    gdO,
    gO,
    gD,
    pQ,
    pK,
    pV,
    pdO,
    gOff,
    gPair,
    gCnt,
    gPst,
    gLb,
    gLive,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    sol: I64,
    sop: I64,
    sor: I64,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    RB: I32,
    NA: I32,
):
    """One launch: blocks [0, NA) split q / k / v / do rows into bf16 planes and compute D (8 rows per block); blocks [NA, NA + CAPT * NLP) build the pair -> entry index of one kept tile each."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    smem = cutils.SmemAllocator()
    sP = smem.allocate_tensor(I32, cute.make_layout(4096), byte_alignment=16)
    sW = smem.allocate_tensor(I32, cute.make_layout(8), byte_alignment=16)
    if bid < NA:
        rbi = bid % RB
        tmp = bid // RB
        h = tmp % HD
        z = tmp // HD
        ln = z // NP
        p = z - ln * NP
        i = rbi * 8 + warp
        if i < N:
            qoff = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh + I64(i) * sqr + lane * 4
            ooff = I64(ln) * sol + I64(p) * sop + I64(i) * sor + I64(h) * 128 + lane * 4
            poff = (I64(z) * HD + h) * N + i
            pstride = I64(NLP) * HD * N * 64
            woff = poff * 64 + lane * 2
            for which in cutlass.range_constexpr(4):
                src = gQ
                dst = pQ
                off = qoff
                if cutlass.const_expr(which == 1):
                    src = gK
                    dst = pK
                if cutlass.const_expr(which == 2):
                    src = gV
                    dst = pV
                if cutlass.const_expr(which == 3):
                    src = gdO
                    dst = pdO
                    off = ooff
                x0 = _gld(src, off)
                x1 = _gld(src, off + 1)
                x2 = _gld(src, off + 2)
                x3 = _gld(src, off + 3)
                h01, m01, l01 = _split_pair(x0, x1)
                h23, m23, l23 = _split_pair(x2, x3)
                _gst(dst, woff, h01.bitcast(I32))
                _gst(dst, woff + 1, h23.bitcast(I32))
                _gst(dst, pstride + woff, m01.bitcast(I32))
                _gst(dst, pstride + woff + 1, m23.bitcast(I32))
                _gst(dst, 2 * pstride + woff, l01.bitcast(I32))
                _gst(dst, 2 * pstride + woff + 1, l23.bitcast(I32))
                if cutlass.const_expr(which == 3):
                    dd = (
                        x0 * _gld(gO, off)
                        + x1 * _gld(gO, off + 1)
                        + x2 * _gld(gO, off + 2)
                        + x3 * _gld(gO, off + 3)
                    )
                    dd = cute.arch.warp_reduction_sum(dd)
                    if lane == 0:
                        _gst(gD, (I64(z) * HD + h) * N + i, dd)
    else:
        b2 = bid - NA
        t = b2 % CAPT
        zz = b2 // CAPT
        z = zz
        nnz = _gld(gCnt, I64(z) * 3)
        if t < nnz:
            _tile_pst(gOff, gPair, gPst, sP, sW, z, zz, t, CAPT, CAPT1, CAPE, tid, lane, warp)
            cute.arch.barrier()
            _tile_live(gLb, gPst, gLive, z, zz, t, CAPT, lane, warp)


@cute.jit
def _stage_rows(sDst, src, s, tid, nblk, sBl, N, pstr, prow):
    rr = tid // 16
    ch = tid % 16
    for kq in cutlass.range_constexpr(4):
        bk = s * 4 + kq
        i = N - 1
        nb = I32(0)
        if bk < nblk:
            pk = sBl[bk]
            i = ((pk >> 3) & 255) * 128 + (pk & 7) * 16 + rr
            nb = I32(16)
            if i >= N:
                nb = I32(0)
                i = N - 1
        r = kq * 16 + rr
        go = (prow + i) * 128 + ch * 8
        for pl in cutlass.range_constexpr(3):
            _cpa(sDst, pl * QPL + r * QS2 + ch * 8, src, I64(pl) * pstr + go, nb)


@cute.jit
def _stage_do(s, tid, nblk, sBl, N, pstr, prow, sdOp, pdO, sL, sDD, gLse, gD, lbase, dbase):
    """dO planes, lse and D of the 64 rows of step s (4 live 16-row blocks)."""
    _stage_rows(sdOp, pdO, s, tid, nblk, sBl, N, pstr, prow)
    if tid < 32:
        c = tid % 16
        kq = c // 4
        bk = s * 4 + kq
        if bk < nblk:
            pk = sBl[bk]
            i0 = ((pk >> 3) & 255) * 128 + (pk & 7) * 16 + (c - kq * 4) * 4
            nb = (N - i0) * 4
            if nb > 16:
                nb = I32(16)
            if nb <= 0:
                nb = I32(0)
                i0 = N - 4
            if tid < 16:
                _cpa(sL, c * 4, gLse, lbase + i0, nb)
            else:
                _cpa(sDD, c * 4, gD, dbase + i0, nb)


@cute.jit
def _stage_q(s, tid, nblk, sBl, N, pstr, prow, sQp, pQ, sLb, gLb, sPst, gPst, z, zz, CAPT):
    """Q planes, lb rows and pst rows of the 64 rows of step s."""
    _stage_rows(sQp, pQ, s, tid, nblk, sBl, N, pstr, prow)
    for it in cutlass.range_constexpr(2):
        idx = tid + it * 256
        r = idx // 8
        ch = idx - r * 8
        kq = r // 16
        bk = s * 4 + kq
        if bk < nblk:
            pk = sBl[bk]
            rowt = (pk & 7) * 16 + (r - kq * 16)
            _cpa(
                sLb,
                r * LBS + ch * 4,
                gLb,
                (I64(z) * CAPT + (pk >> 11)) * 4096 + rowt * 32 + ch * 4,
                I32(16),
            )
    for it in cutlass.range_constexpr(3):
        idx = tid + it * 256
        if idx < 576:
            r = idx // 9
            ch = idx - r * 9
            kq = r // 16
            bk = s * 4 + kq
            if bk < nblk:
                pk = sBl[bk]
                rowt = (pk & 7) * 16 + (r - kq * 16)
                _cpa(
                    sPst,
                    r * LBS + ch * 4,
                    gPst,
                    (I64(zz) * CAPT + (pk >> 11)) * PSTW + rowt * 32 + ch * 4,
                    I32(16),
                )


@cute.kernel
def _kcol(
    pQ,
    pK,
    pV,
    pdO,
    gLse,
    gD,
    gRp,
    gCols,
    gLb,
    gOff,
    gPst,
    gPair,
    gT,
    gB,
    gdK,
    gdV,
    gWdx,
    gWlb,
    gWet,
    gWeb,
    gLive,
    N: I32,
    T: I32,
    NP: I32,
    HD: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    sll: I64,
    slp: I64,
    T1: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    scale: F32,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    wm = warp % 2
    wn = warp // 2
    b = bx
    hh = by
    zz = bz
    h = h0 + hh
    z = z0 + zz
    ln_ = z // NP
    p = z - ln_ * NP

    smem = cutils.SmemAllocator()
    sQp = smem.allocate_tensor(BF16, cute.make_layout(3 * QPL), byte_alignment=16)
    sdOp = smem.allocate_tensor(BF16, cute.make_layout(3 * QPL), byte_alignment=16)
    sKp = smem.allocate_tensor(BF16, cute.make_layout(3 * KPL2), byte_alignment=16)
    sVp = smem.allocate_tensor(BF16, cute.make_layout(3 * KPL2), byte_alignment=16)
    sLb = smem.allocate_tensor(F32, cute.make_layout(64 * LBS), byte_alignment=16)
    sPst = smem.allocate_tensor(I32, cute.make_layout(64 * LBS), byte_alignment=16)
    sEt = smem.allocate_tensor(F32, cute.make_layout(ECAP + 4), byte_alignment=16)
    sEb = smem.allocate_tensor(F32, cute.make_layout(ECAP + 4), byte_alignment=16)
    sL = smem.allocate_tensor(F32, cute.make_layout(64), byte_alignment=16)
    sDD = smem.allocate_tensor(F32, cute.make_layout(64), byte_alignment=16)
    sTl = smem.allocate_tensor(I32, cute.make_layout(256), byte_alignment=16)
    sMk = smem.allocate_tensor(I32, cute.make_layout(256), byte_alignment=16)
    sWs = smem.allocate_tensor(I32, cute.make_layout(8), byte_alignment=16)
    sBl = smem.allocate_tensor(I32, cute.make_layout(2048), byte_alignment=16)

    qbase = I64(ln_) * sql + I64(p) * sqp + I64(h) * sqh
    lbase = I64(ln_) * sll + I64(p) * slp + I64(h) * N
    dbase = (I64(z) * HD + h) * N
    rbase = I64(z) * T1
    cbase = I64(z) * CAPT
    fbase = I64(z) * CAPT1
    ebase = I64(z) * CAPE
    wbase = I64(zz) * hg + hh
    prow = (I64(z) * HD + h) * N
    pstr = I64(NLP) * HD * N * 128

    for it in cutlass.range_constexpr(6):
        idx = tid + it * 256
        pl = idx // 512
        rem = idx - pl * 512
        r = rem // 16
        ch = rem - r * 16
        j = b * 32 + r
        nb = I32(16)
        if j >= N:
            nb = I32(0)
            j = N - 1
        go = I64(pl) * pstr + (prow + j) * 128 + ch * 8
        _cpa(sKp, pl * KPL2 + r * KS2 + ch * 8, pK, go, nb)
        _cpa(sVp, pl * KPL2 + r * KS2 + ch * 8, pV, go, nb)
    cute.arch.cp_async_commit_group()

    res = I32(-1)
    if tid < T:
        lo = _gld(gRp, rbase + tid)
        hi0 = _gld(gRp, rbase + tid + 1)
        hi = hi0
        for _s in cutlass.range_constexpr(12):
            if lo < hi:
                mid = (lo + hi) // 2
                cv = _gld(gCols, cbase + mid)
                if cv < b:
                    lo = mid + 1
                else:
                    hi = mid
        if lo < hi0:
            if _gld(gCols, cbase + lo) == b:
                res = lo
    sTl[tid] = res
    if tid == 0:
        sEt[ECAP] = F32(0.0)
        sEb[ECAP] = F32(0.0)
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()

    tiled_mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)),
        (1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    thr_mma = tiled_mma.get_slice(lane)
    ldsm = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BF16
    )
    ldsmT = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16
    )
    cpA = cute.make_tiled_copy_A(ldsm, tiled_mma).get_slice(lane)
    cpB = cute.make_tiled_copy_B(ldsm, tiled_mma).get_slice(lane)
    cpBt = cute.make_tiled_copy_B(ldsmT, tiled_mma).get_slice(lane)

    tSK = [
        cpA.partition_S(
            _sv(sKp, pl * KPL2 + wm * 16 * KS2, cute.make_layout((16, 128), stride=(KS2, 1)))
        )
        for pl in range(3)
    ]
    tSV = [
        cpA.partition_S(
            _sv(sVp, pl * KPL2 + wm * 16 * KS2, cute.make_layout((16, 128), stride=(KS2, 1)))
        )
        for pl in range(3)
    ]
    tSQ = [
        cpB.partition_S(
            _sv(sQp, pl * QPL + wn * 16 * QS2, cute.make_layout((16, 128), stride=(QS2, 1)))
        )
        for pl in range(3)
    ]
    tSO = [
        cpB.partition_S(
            _sv(sdOp, pl * QPL + wn * 16 * QS2, cute.make_layout((16, 128), stride=(QS2, 1)))
        )
        for pl in range(3)
    ]
    tSQt = [
        cpBt.partition_S(
            _sv(sQp, pl * QPL + wn * 16 * QS2, cute.make_layout((128, 16), stride=(1, QS2)))
        )
        for pl in range(3)
    ]
    tSOt = [
        cpBt.partition_S(
            _sv(sdOp, pl * QPL + wn * 16 * QS2, cute.make_layout((128, 16), stride=(1, QS2)))
        )
        for pl in range(3)
    ]

    fA1 = [
        [cute.make_rmem_tensor(tiled_mma.partition_shape_A((16, 16)), BF16) for _ in range(3)]
        for _ in range(2)
    ]
    fB1 = [
        [cute.make_rmem_tensor(tiled_mma.partition_shape_B((16, 16)), BF16) for _ in range(3)]
        for _ in range(2)
    ]
    fB8 = [
        [cute.make_rmem_tensor(tiled_mma.partition_shape_B((16, 16)), BF16) for _ in range(3)]
        for _ in range(2)
    ]
    vA1 = [[cpA.retile(f) for f in fb] for fb in fA1]
    vB1 = [[cpB.retile(f) for f in fb] for fb in fB1]
    vB8 = [[cpBt.retile(f) for f in fb] for fb in fB8]
    fPa = [cute.make_rmem_tensor(tiled_mma.partition_shape_A((16, 16)), BF16) for _ in range(3)]
    fXa = [cute.make_rmem_tensor(tiled_mma.partition_shape_A((16, 16)), BF16) for _ in range(3)]
    fPa32 = [cute.recast_tensor(f, U32) for f in fPa]
    fXa32 = [cute.recast_tensor(f, U32) for f in fXa]
    accS = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    accP = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx1 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx2 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    accV = [cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32) for _ in range(8)]
    accK = [cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32) for _ in range(8)]
    for c in cutlass.range_constexpr(8):
        accV[c].fill(0.0)
        accK[c].fill(0.0)
    cC = thr_mma.partition_C(cute.make_identity_tensor((16, 16)))
    c2r = cute.make_rmem_tensor(cute.make_layout(8), F32)
    mxr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    smr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    xr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    lbr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    s2r = cute.make_rmem_tensor(cute.make_layout(8), F32)
    gr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    dcr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    cute.make_rmem_tensor(cute.make_layout(8), F32)
    cpr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    pvr = cute.make_rmem_tensor(cute.make_layout(8), F32)
    cute.make_rmem_tensor(cute.make_layout(8), F32)
    e0r = cute.make_rmem_tensor(cute.make_layout(8), I32)
    e1r = cute.make_rmem_tensor(cute.make_layout(8), I32)

    m_ = I32(0)
    if res >= 0:
        for w in cutlass.range_constexpr(8):
            m_ = m_ | (_gld(gLive, (I64(zz) * CAPT + res) * 8 + w) << w)
    sMk[tid] = m_
    cnt_ = cute.arch.popc(m_)
    xs = cnt_
    for d in cutlass.range_constexpr(5):
        ys = cute.arch.shuffle_sync_up(xs, 1 << d)
        if lane >= (1 << d):
            xs = xs + ys
    if lane == 31:
        sWs[warp] = xs
    cute.arch.barrier()
    off_ = xs - cnt_
    nblk = I32(0)
    for w in cutlass.range_constexpr(8):
        vw = sWs[w]
        if w < warp:
            off_ = off_ + vw
        nblk = nblk + vw
    for rb_ in cutlass.range_constexpr(8):
        if ((m_ >> rb_) & 1) != 0:
            sBl[off_ + cute.arch.popc(m_ & ((1 << rb_) - 1))] = (res << 11) | (tid << 3) | rb_
    for a_ in cutlass.range(T):
        t_z = sTl[a_]
        m_z = sMk[a_]
        if t_z >= 0:
            if m_z != 255:
                wt_z = (I64(zz) * CAPT + t_z) * hg + hh
                for rb_ in cutlass.range_constexpr(8):
                    if ((m_z >> rb_) & 1) == 0:
                        for q in cutlass.range_constexpr(3):
                            _gst(
                                gWdx,
                                wt_z * 6144 + q * 2048 + (tid // 8) * 64 + rb_ * 8 + tid % 8,
                                I32(0),
                            )
    cute.arch.barrier()
    nst = (nblk + 3) // 4

    if nst > 0:
        _stage_do(I32(0), tid, nblk, sBl, N, pstr, prow, sdOp, pdO, sL, sDD, gLse, gD, lbase, dbase)
    cute.arch.cp_async_commit_group()
    if nst > 0:
        _stage_q(I32(0), tid, nblk, sBl, N, pstr, prow, sQp, pQ, sLb, gLb, sPst, gPst, z, zz, CAPT)
    cute.arch.cp_async_commit_group()

    for st in cutlass.range(nst):
        sn = st + 1
        bi = st * 4 + wn
        valid = bi < nblk
        pkw = sBl[cutlass.min(bi, nblk - 1)]
        t = pkw >> 11
        rbw = pkw & 7
        bes = []
        for kq in cutlass.range_constexpr(4):
            eb_ = I64(0)
            if st * 4 + kq < nblk:
                eb_ = _gld(gOff, fbase + (sBl[st * 4 + kq] >> 11))
            bes.append(eb_)
        e_s = bes[0]
        for kq in cutlass.range_constexpr(1, 4):
            if wn == kq:
                e_s = bes[kq]
        wtile = (I64(zz) * CAPT + t) * hg + hh
        eTT = cute.make_tensor(gT.iterator + (ebase + e_s), cute.make_layout(1 << 30))
        eBT = cute.make_tensor(gB.iterator + (ebase + e_s), cute.make_layout(1 << 30))
        wEb = cute.make_tensor(gWeb.iterator + (wbase * CAPE + e_s), cute.make_layout(1 << 30))
        wEt = cute.make_tensor(gWet.iterator + (wbase * CAPE + e_s), cute.make_layout(1 << 30))
        wLb = cute.make_tensor(gWlb.iterator + wtile * 4096, cute.make_layout(4096))
        wDx = cute.make_tensor(gWdx.iterator + wtile * 6144, cute.make_layout(6144))

        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        accP.fill(0.0)
        cx1.fill(0.0)
        cx2.fill(0.0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpA, tSV[pl][None, None, 0], vA1[0][pl][None, None, 0])
            cute.copy(cpB, tSO[pl][None, None, 0], vB1[0][pl][None, None, 0])
        for ks in cutlass.range_constexpr(8):
            cb = ks % 2
            if cutlass.const_expr(ks + 1 < 8):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpA, tSV[pl][None, None, ks + 1], vA1[1 - cb][pl][None, None, 0])
                    cute.copy(cpB, tSO[pl][None, None, ks + 1], vB1[1 - cb][pl][None, None, 0])
            _mma6x(
                tiled_mma,
                accP,
                cx1,
                cx2,
                fA1[cb][0],
                fA1[cb][1],
                fA1[cb][2],
                fB1[cb][0],
                fB1[cb][1],
                fB1[cb][2],
            )
        accP.store((cx2.load() + cx1.load()) + accP.load())

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        bst = []
        bln = []
        bso = []
        bgb = []
        tot = I32(0)
        for kq in cutlass.range_constexpr(4):
            s0 = sPst[(16 * kq) * LBS]
            ln = sPst[(16 * kq + 15) * LBS + 32] - s0
            if st * 4 + kq >= nblk:
                ln = I32(0)
                s0 = I32(0)
            bst.append(s0)
            bln.append(ln)
            bso.append(tot)
            tot = tot + ln
        cached = tot <= ECAP
        eh0 = bst[0] - bso[0]
        for kq in cutlass.range_constexpr(1, 4):
            if wn == kq:
                eh0 = bst[kq] - bso[kq]
        for kq in cutlass.range_constexpr(4):
            gb = I64(0)
            if bln[kq] > 0:
                gb = ebase + bes[kq] + bst[kq] - bso[kq]
            bgb.append(gb)
        if cached:
            if tot > 0:
                for e in cutlass.range(tid, tot, 256):
                    src = bgb[0] + e
                    for kq in cutlass.range_constexpr(1, 4):
                        if e >= bso[kq]:
                            src = bgb[kq] + e
                    _cpa4(sEt, e, gT, src)
                    _cpa4(sEb, e, gB, src)
        cute.arch.cp_async_commit_group()
        accS.fill(0.0)
        cx1.fill(0.0)
        cx2.fill(0.0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpA, tSK[pl][None, None, 0], vA1[0][pl][None, None, 0])
            cute.copy(cpB, tSQ[pl][None, None, 0], vB1[0][pl][None, None, 0])
        for ks in cutlass.range_constexpr(8):
            cb = ks % 2
            if cutlass.const_expr(ks + 1 < 8):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpA, tSK[pl][None, None, ks + 1], vA1[1 - cb][pl][None, None, 0])
                    cute.copy(cpB, tSQ[pl][None, None, ks + 1], vB1[1 - cb][pl][None, None, 0])
            _mma6x(
                tiled_mma,
                accS,
                cx1,
                cx2,
                fA1[cb][0],
                fA1[cb][1],
                fA1[cb][2],
                fB1[cb][0],
                fB1[cb][1],
                fB1[cb][2],
            )
        accS.store((cx2.load() + cx1.load()) + accS.load())

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if valid:
            anybig = I32(0)
            I32(0)
            for ii in cutlass.range_constexpr(8):
                mc, nr = cC[ii]
                col = wm * 16 + mc
                rh = wn * 16 + nr
                x = accS[ii] * scale
                xr[ii] = x
                if cute.arch.fmax(x, -x) > KNEE:
                    anybig = I32(1)
                lbv = sLb[rh * LBS + col]
                lbr[ii] = lbv
                e0 = sPst[rh * LBS + col] - eh0
                e1 = sPst[rh * LBS + col + 1] - eh0
                e0r[ii] = e0
                e1r[ii] = e1
                if e1 > e0:
                    I32(1)
                c2 = x * LOG2E
                c2r[ii] = c2
                cpr[ii] = F32(1.0)
                s2r[ii] = c2 + lbv
            if anybig != 0:
                for ii in cutlass.range_constexpr(8):
                    x = xr[ii]
                    ax = cute.arch.fmax(x, -x)
                    if ax > KNEE:
                        th = cute.tanh((ax - KNEE) / WIDTH)
                        sg = F32(1.0)
                        if x < 0.0:
                            sg = F32(-1.0)
                        c2 = sg * (KNEE + WIDTH * th) * LOG2E
                        c2r[ii] = c2
                        cpr[ii] = 1.0 - th * th
                        s2r[ii] = c2 + lbr[ii]
            kmx = F32(0.0)
            for ii in cutlass.range_constexpr(8):
                kmx = cute.arch.fmax(kmx, (e1r[ii] - e0r[ii]).to(F32))
                mxr[ii] = s2r[ii]
                smr[ii] = F32(0.0)
            kmax = cute.arch.warp_reduction_max(kmx).to(I32)
            if kmax > 0:
                if cached:
                    for ii in cutlass.range_constexpr(8):
                        e = e0r[ii]
                        if e1r[ii] <= e0r[ii]:
                            e = I32(ECAP)
                        vf = sEt[e] * c2r[ii] + sEb[e]
                        if lbr[ii] <= EMPTY_THR:
                            mxr[ii] = vf
                    for k in cutlass.range(kmax):
                        for ii in cutlass.range_constexpr(8):
                            e = e0r[ii] + k
                            if e >= e1r[ii]:
                                e = I32(ECAP)
                            tex = cute.exp2(sEt[e] * c2r[ii] + sEb[e] - mxr[ii], fastmath=True)
                            if e0r[ii] + k < e1r[ii]:
                                smr[ii] = smr[ii] + tex
                    bad = F32(0.0)
                    for ii in cutlass.range_constexpr(8):
                        if smr[ii] > 1.0e30:
                            bad = F32(1.0)
                    if cute.arch.warp_reduction_max(bad) > 0.0:
                        for ii in cutlass.range_constexpr(8):
                            mxr[ii] = s2r[ii]
                            smr[ii] = F32(0.0)
                        for k in cutlass.range(kmax):
                            for ii in cutlass.range_constexpr(8):
                                e = e0r[ii] + k
                                if e >= e1r[ii]:
                                    e = I32(ECAP)
                                ev = sEt[e] * c2r[ii] + sEb[e]
                                if e0r[ii] + k < e1r[ii]:
                                    mxr[ii] = cute.arch.fmax(mxr[ii], ev)
                        for k in cutlass.range(kmax):
                            for ii in cutlass.range_constexpr(8):
                                e = e0r[ii] + k
                                if e >= e1r[ii]:
                                    e = I32(ECAP)
                                tex = cute.exp2(sEt[e] * c2r[ii] + sEb[e] - mxr[ii], fastmath=True)
                                if e0r[ii] + k < e1r[ii]:
                                    smr[ii] = smr[ii] + tex
                    for ii in cutlass.range_constexpr(8):
                        if e1r[ii] > e0r[ii]:
                            sm = smr[ii] + cute.exp2(s2r[ii] - mxr[ii], fastmath=True)
                            s2r[ii] = mxr[ii] + cute.log2(sm, fastmath=True)
                else:
                    for ii in cutlass.range_constexpr(8):
                        if e1r[ii] > e0r[ii]:
                            if lbr[ii] <= EMPTY_THR:
                                mxr[ii] = eTT[eh0 + e0r[ii]] * c2r[ii] + eBT[eh0 + e0r[ii]]
                    for k in cutlass.range(kmax):
                        for ii in cutlass.range_constexpr(8):
                            e = eh0 + cutlass.max(cutlass.min(e0r[ii] + k, e1r[ii] - 1), 0)
                            tex = cute.exp2(eTT[e] * c2r[ii] + eBT[e] - mxr[ii], fastmath=True)
                            if e0r[ii] + k < e1r[ii]:
                                smr[ii] = smr[ii] + tex
                    bad = F32(0.0)
                    for ii in cutlass.range_constexpr(8):
                        if smr[ii] > 1.0e30:
                            bad = F32(1.0)
                    if cute.arch.warp_reduction_max(bad) > 0.0:
                        for ii in cutlass.range_constexpr(8):
                            mxr[ii] = s2r[ii]
                            smr[ii] = F32(0.0)
                        for k in cutlass.range(kmax):
                            for ii in cutlass.range_constexpr(8):
                                e = eh0 + cutlass.max(cutlass.min(e0r[ii] + k, e1r[ii] - 1), 0)
                                ev = eTT[e] * c2r[ii] + eBT[e]
                                if e0r[ii] + k < e1r[ii]:
                                    mxr[ii] = cute.arch.fmax(mxr[ii], ev)
                        for k in cutlass.range(kmax):
                            for ii in cutlass.range_constexpr(8):
                                e = eh0 + cutlass.max(cutlass.min(e0r[ii] + k, e1r[ii] - 1), 0)
                                tex = cute.exp2(eTT[e] * c2r[ii] + eBT[e] - mxr[ii], fastmath=True)
                                if e0r[ii] + k < e1r[ii]:
                                    smr[ii] = smr[ii] + tex
                    for ii in cutlass.range_constexpr(8):
                        if e1r[ii] > e0r[ii]:
                            sm = smr[ii] + cute.exp2(s2r[ii] - mxr[ii], fastmath=True)
                            s2r[ii] = mxr[ii] + cute.log2(sm, fastmath=True)
            for ii in cutlass.range_constexpr(8):
                mc, nr = cC[ii]
                col = wm * 16 + mc
                rh = wn * 16 + nr
                core = c2r[ii] + lbr[ii]
                s2 = s2r[ii]
                pv = cute.exp2(s2 - sL[rh] * LOG2E, fastmath=True)
                if lbr[ii] <= EMPTY_THR:
                    if e1r[ii] <= e0r[ii]:
                        pv = F32(0.0)
                g = pv * (accP[ii] - sDD[rh]) * LN2
                gwc = g * cute.exp2(core - s2, fastmath=True)
                pvr[ii] = pv
                gr[ii] = g
                dcr[ii] = gwc
                wLb[rbw * 512 + nr * 32 + col] = gwc
            if kmax > 0:
                if cached:
                    for k in cutlass.range(kmax):
                        for ii in cutlass.range_constexpr(8):
                            e = e0r[ii] + k
                            if e >= e1r[ii]:
                                e = I32(ECAP)
                            t_ = sEt[e]
                            dterm = gr[ii] * cute.exp2(
                                t_ * c2r[ii] + sEb[e] - s2r[ii], fastmath=True
                            )
                            if e0r[ii] + k < e1r[ii]:
                                wEb[eh0 + e] = dterm
                                wEt[eh0 + e] = dterm * c2r[ii]
                                dcr[ii] = dcr[ii] + t_ * dterm
                else:
                    for k in cutlass.range(kmax):
                        for ii in cutlass.range_constexpr(8):
                            e = eh0 + cutlass.max(cutlass.min(e0r[ii] + k, e1r[ii] - 1), 0)
                            t_ = eTT[e]
                            dterm = gr[ii] * cute.exp2(
                                t_ * c2r[ii] + eBT[e] - s2r[ii], fastmath=True
                            )
                            if e0r[ii] + k < e1r[ii]:
                                wEb[e] = dterm
                                wEt[e] = dterm * c2r[ii]
                                dcr[ii] = dcr[ii] + t_ * dterm
            for jj in cutlass.range_constexpr(4):
                mc, nr = cC[2 * jj]
                mc0 = wm * 16 + mc
                wn * 16 + nr
                ph, pm, plo = _split_pair(pvr[2 * jj], pvr[2 * jj + 1])
                xh, xm, xlo = _split_pair(
                    dcr[2 * jj] * (LOG2E * scale) * cpr[2 * jj],
                    dcr[2 * jj + 1] * (LOG2E * scale) * cpr[2 * jj + 1],
                )
                fPa32[0][jj] = ph
                fPa32[1][jj] = pm
                fPa32[2][jj] = plo
                fXa32[0][jj] = xh
                fXa32[1][jj] = xm
                fXa32[2][jj] = xlo
                wo = (mc0 * 128 + rbw * 16 + nr) // 2
                wDx[wo] = xh.bitcast(I32)
                wDx[2048 + wo] = xm.bitcast(I32)
                wDx[4096 + wo] = xlo.bitcast(I32)

        else:
            for jj in cutlass.range_constexpr(4):
                for pl in cutlass.range_constexpr(3):
                    fPa32[pl][jj] = U32(0)
                    fXa32[pl][jj] = U32(0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpBt, tSOt[pl][None, 0, None], vB8[0][pl][None, 0, None])
        for c in cutlass.range_constexpr(8):
            cb = c % 2
            if cutlass.const_expr(c + 1 < 8):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpBt, tSOt[pl][None, c + 1, None], vB8[1 - cb][pl][None, 0, None])
            _mma6(tiled_mma, accV[c], fPa[0], fPa[1], fPa[2], fB8[cb][0], fB8[cb][1], fB8[cb][2])
        cute.arch.barrier()
        if sn < nst:
            _stage_do(sn, tid, nblk, sBl, N, pstr, prow, sdOp, pdO, sL, sDD, gLse, gD, lbase, dbase)
        cute.arch.cp_async_commit_group()
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpBt, tSQt[pl][None, 0, None], vB8[0][pl][None, 0, None])
        for c in cutlass.range_constexpr(8):
            cb = c % 2
            if cutlass.const_expr(c + 1 < 8):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpBt, tSQt[pl][None, c + 1, None], vB8[1 - cb][pl][None, 0, None])
            _mma6(tiled_mma, accK[c], fXa[0], fXa[1], fXa[2], fB8[cb][0], fB8[cb][1], fB8[cb][2])
        cute.arch.barrier()
        if sn < nst:
            _stage_q(sn, tid, nblk, sBl, N, pstr, prow, sQp, pQ, sLb, gLb, sPst, gPst, z, zz, CAPT)
        cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)

    cute.arch.barrier()
    sRed = cute.make_tensor(cute.recast_ptr(sQp.iterator, dtype=F32), cute.make_layout(8 * RDW))
    for which in cutlass.range_constexpr(2):
        for c in cutlass.range_constexpr(8):
            for ii in cutlass.range_constexpr(8):
                m, n = cC[ii]
                if cutlass.const_expr(which == 0):
                    sRed[warp * RDW + m * RDS + c * 16 + n] = accV[c][ii]
                else:
                    sRed[warp * RDW + m * RDS + c * 16 + n] = accK[c][ii]
        cute.arch.barrier()
        d = tid % 128
        for it in cutlass.range_constexpr(16):
            jl = tid // 128 + 2 * it
            g_ = jl // 16
            m = jl - g_ * 16
            acc_ = sRed[g_ * RDW + m * RDS + d]
            for qq in cutlass.range_constexpr(1, 4):
                acc_ = acc_ + sRed[(g_ + 2 * qq) * RDW + m * RDS + d]
            j = b * 32 + jl
            if j < N:
                off = qbase + I64(j) * sqr + d
                if cutlass.const_expr(which == 0):
                    _gst(gdV, off, acc_)
                else:
                    _gst(gdK, off, acc_)
        cute.arch.barrier()


@cute.kernel
def _kdq(
    pK,
    gdQ,
    gRp,
    gCols,
    gWdx,
    N: I32,
    NP: I32,
    HD: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    T1: I32,
    CAPT: I32,
    DQS: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    nq = 128 // DQS
    kqs = DQS + 8
    kqpl = 32 * kqs
    nkc = 3 * 32 * (DQS // 8)
    a = bx // nq
    dq4 = bx - a * nq
    hh = by
    zz = bz
    h = h0 + hh
    z = z0 + zz
    ln = z // NP
    p = z - ln * NP

    smem = cutils.SmemAllocator()
    sX = smem.allocate_tensor(BF16, cute.make_layout(2 * 3 * XPL), byte_alignment=16)
    sKq = smem.allocate_tensor(BF16, cute.make_layout(2 * 3 * kqpl), byte_alignment=16)

    qbase = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh
    rbase = I64(z) * T1
    cbase = I64(z) * CAPT
    prow = (I64(z) * HD + h) * N
    pstr = I64(NLP) * HD * N * 128

    tiled_mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)),
        (1, 1, 1),
        permutation_mnk=(16, 16, 16),
    )
    thr_mma = tiled_mma.get_slice(lane)
    ldsmT = cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16
    )
    cpAt = cute.make_tiled_copy_A(ldsmT, tiled_mma).get_slice(lane)
    cpBt = cute.make_tiled_copy_B(ldsmT, tiled_mma).get_slice(lane)
    fA = [cute.make_rmem_tensor(tiled_mma.partition_shape_A((32, 16)), BF16) for _ in range(3)]
    fB = [cute.make_rmem_tensor(tiled_mma.partition_shape_B((DQS, 16)), BF16) for _ in range(3)]
    vA = [cpAt.retile(f) for f in fA]
    vB = [cpBt.retile(f) for f in fB]
    acc = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, DQS)), F32)
    acc.fill(0.0)
    qx1 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, DQS)), F32)
    qx1.fill(0.0)
    qx2 = qx1
    if cutlass.const_expr(DQS < 64):
        qx2 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, DQS)), F32)
        qx2.fill(0.0)

    t0 = _gld(gRp, rbase + a)
    t1 = _gld(gRp, rbase + a + 1)

    if t0 < t1:
        bcol = _gld(gCols, cbase + t0)
        wt = ((I64(zz) * CAPT + t0) * hg + hh) * 4096 * 3
        for it in cutlass.range_constexpr(12):
            idx = tid + it * 128
            pl = idx // 512
            rem = idx - pl * 512
            r = rem // 16
            ch = rem - r * 16
            _cpa(
                sX,
                0 * 3 * XPL + pl * XPL + r * XS2 + ch * 8,
                gWdx,
                wt + pl * 4096 + r * 128 + ch * 8,
                I32(16),
            )
        for it in cutlass.range_constexpr((nkc + 127) // 128):
            idx = tid + it * 128
            if idx < nkc:
                pl = idx // (32 * (DQS // 8))
                rem = idx - pl * (32 * (DQS // 8))
                r = rem // (DQS // 8)
                ch = rem - r * (DQS // 8)
                j = bcol * 32 + r
                nb = I32(16)
                if j >= N:
                    nb = I32(0)
                    j = N - 1
                _cpa(
                    sKq,
                    0 * 3 * kqpl + pl * kqpl + r * kqs + ch * 8,
                    pK,
                    I64(pl) * pstr + (prow + j) * 128 + dq4 * DQS + ch * 8,
                    nb,
                )
    cute.arch.cp_async_commit_group()

    for t in cutlass.range(t0, t1):
        cur = (t - t0) % 2
        if t + 1 < t1:
            bcol = _gld(gCols, cbase + t + 1)
            wt = ((I64(zz) * CAPT + t + 1) * hg + hh) * 4096 * 3
            for it in cutlass.range_constexpr(12):
                idx = tid + it * 128
                pl = idx // 512
                rem = idx - pl * 512
                r = rem // 16
                ch = rem - r * 16
                _cpa(
                    sX,
                    (1 - cur) * 3 * XPL + pl * XPL + r * XS2 + ch * 8,
                    gWdx,
                    wt + pl * 4096 + r * 128 + ch * 8,
                    I32(16),
                )
            for it in cutlass.range_constexpr((nkc + 127) // 128):
                idx = tid + it * 128
                if idx < nkc:
                    pl = idx // (32 * (DQS // 8))
                    rem = idx - pl * (32 * (DQS // 8))
                    r = rem // (DQS // 8)
                    ch = rem - r * (DQS // 8)
                    j = bcol * 32 + r
                    nb = I32(16)
                    if j >= N:
                        nb = I32(0)
                        j = N - 1
                    _cpa(
                        sKq,
                        (1 - cur) * 3 * kqpl + pl * kqpl + r * kqs + ch * 8,
                        pK,
                        I64(pl) * pstr + (prow + j) * 128 + dq4 * DQS + ch * 8,
                        nb,
                    )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        tA = [
            cpAt.partition_S(
                _sv(
                    sX,
                    cur * 3 * XPL + pl * XPL + warp * 32,
                    cute.make_layout((32, 32), stride=(1, XS2)),
                )
            )
            for pl in range(3)
        ]
        tB = [
            cpBt.partition_S(
                _sv(sKq, cur * 3 * kqpl + pl * kqpl, cute.make_layout((DQS, 32), stride=(1, kqs)))
            )
            for pl in range(3)
        ]
        for ks in cutlass.range_constexpr(2):
            for pl in cutlass.range_constexpr(3):
                cute.copy(cpAt, tA[pl][None, None, ks], vA[pl][None, None, 0])
                cute.copy(cpBt, tB[pl][None, None, ks], vB[pl][None, None, 0])
            _mma6x(tiled_mma, acc, qx1, qx2, fA[0], fA[1], fA[2], fB[0], fB[1], fB[2])
        cute.arch.barrier()
    cute.arch.cp_async_wait_group(0)

    if cutlass.const_expr(DQS < 64):
        acc.store(acc.load() + (qx2.load() + qx1.load()))
    else:
        acc.store(acc.load() + qx1.load())
    cC = thr_mma.partition_C(cute.make_identity_tensor((32, DQS)))
    for ii in cutlass.range_constexpr(cute.size(acc)):
        m, n = cC[ii]
        i = a * 128 + warp * 32 + m
        if i < N:
            _gst(gdQ, qbase + I64(i) * sqr + dq4 * DQS + n, acc[ii])


@cute.jit
def _red_slice(
    rb,
    nbk,
    tid,
    gWlb,
    gWet,
    gWeb,
    gCnt,
    gdlb,
    gdet,
    gdeb,
    gLive,
    z,
    zz,
    CAPT,
    CAPE,
    first,
    HGC: cutlass.Constexpr,
):
    """Fixed-order head reduction for one strided slice of table cotangents."""
    nnz = _gld(gCnt, I64(z) * 3)
    nent = _gld(gCnt, I64(z) * 3 + 1)
    tot4 = CAPT * 1024
    racc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for idx4 in cutlass.range(rb * 128 + tid, tot4, nbk * 128):
        t = idx4 // 1024
        e = (idx4 - t * 1024) * 4
        racc.fill(0.0)
        live = I32(0)
        if t < nnz:
            live = _gld(gLive, (I64(zz) * CAPT + t) * 8 + (idx4 - t * 1024) // 128)
        if live != 0:
            wt = (I64(zz) * CAPT + t) * HGC
            hv = [_v4(gWlb, (wt + k) * 4096 + e).load() for k in range(HGC)]
            for k in cutlass.range_constexpr(HGC):
                racc.store(racc.load() + hv[k])
        off = I64(z) * CAPT * 4096 + idx4 * 4
        dst = _v4(gdlb, off)
        if first == 0:
            racc.store(racc.load() + dst.load())
        dst.store(racc.load())
    for idx in cutlass.range(rb * 128 + tid, CAPE, nbk * 128):
        st = F32(0.0)
        sb = F32(0.0)
        if idx < nent:
            vt = [_gld(gWet, (I64(zz) * HGC + k) * CAPE + idx) for k in range(HGC)]
            vb = [_gld(gWeb, (I64(zz) * HGC + k) * CAPE + idx) for k in range(HGC)]
            for k in cutlass.range_constexpr(HGC):
                st = st + vt[k]
                sb = sb + vb[k]
        off = I64(z) * CAPE + idx
        if first == 0:
            st = st + _gld(gdet, off)
            sb = sb + _gld(gdeb, off)
        _gst(gdet, off, st)
        _gst(gdeb, off, sb)


@cute.kernel
def _kdqr(
    pK,
    gdQ,
    gRp,
    gCols,
    gWdx,
    gWlb,
    gWet,
    gWeb,
    gCnt,
    gdlb,
    gdet,
    gdeb,
    gLive,
    N: I32,
    NP: I32,
    HD: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    T1: I32,
    CAPT: I32,
    CAPE: I32,
    first: I32,
    NQT: I32,
    NRX: I32,
    DQS: cutlass.Constexpr,
    HGC: cutlass.Constexpr,
    FOLD: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    nq = 128 // DQS
    kqs = DQS + 8
    kqpl = 32 * kqs
    nkc = 3 * 32 * (DQS // 8)
    a = bx // nq
    dq4 = bx - a * nq
    hh = by
    zz = bz
    h = h0 + hh
    z = z0 + zz
    ln = z // NP
    p = z - ln * NP

    smem = cutils.SmemAllocator()
    sX = smem.allocate_tensor(BF16, cute.make_layout(2 * 3 * XPL), byte_alignment=16)
    sKq = smem.allocate_tensor(BF16, cute.make_layout(2 * 3 * kqpl), byte_alignment=16)

    if bx < NQT:
        qbase = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh
        rbase = I64(z) * T1
        cbase = I64(z) * CAPT
        prow = (I64(z) * HD + h) * N
        pstr = I64(NLP) * HD * N * 128

        tiled_mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(16, 16, 16),
        )
        thr_mma = tiled_mma.get_slice(lane)
        ldsmT = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16
        )
        cpAt = cute.make_tiled_copy_A(ldsmT, tiled_mma).get_slice(lane)
        cpBt = cute.make_tiled_copy_B(ldsmT, tiled_mma).get_slice(lane)
        fA = [cute.make_rmem_tensor(tiled_mma.partition_shape_A((32, 16)), BF16) for _ in range(3)]
        fB = [cute.make_rmem_tensor(tiled_mma.partition_shape_B((DQS, 16)), BF16) for _ in range(3)]
        vA = [cpAt.retile(f) for f in fA]
        vB = [cpBt.retile(f) for f in fB]
        acc = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, DQS)), F32)
        acc.fill(0.0)
        qx1 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, DQS)), F32)
        qx1.fill(0.0)
        qx2 = qx1
        if cutlass.const_expr(DQS < 64):
            qx2 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, DQS)), F32)
            qx2.fill(0.0)

        t0 = _gld(gRp, rbase + a)
        t1 = _gld(gRp, rbase + a + 1)

        if t0 < t1:
            bcol = _gld(gCols, cbase + t0)
            wt = ((I64(zz) * CAPT + t0) * hg + hh) * 4096 * 3
            for it in cutlass.range_constexpr(12):
                idx = tid + it * 128
                pl = idx // 512
                rem = idx - pl * 512
                r = rem // 16
                ch = rem - r * 16
                _cpa(
                    sX,
                    0 * 3 * XPL + pl * XPL + r * XS2 + ch * 8,
                    gWdx,
                    wt + pl * 4096 + r * 128 + ch * 8,
                    I32(16),
                )
            for it in cutlass.range_constexpr((nkc + 127) // 128):
                idx = tid + it * 128
                if idx < nkc:
                    pl = idx // (32 * (DQS // 8))
                    rem = idx - pl * (32 * (DQS // 8))
                    r = rem // (DQS // 8)
                    ch = rem - r * (DQS // 8)
                    j = bcol * 32 + r
                    nb = I32(16)
                    if j >= N:
                        nb = I32(0)
                        j = N - 1
                    _cpa(
                        sKq,
                        0 * 3 * kqpl + pl * kqpl + r * kqs + ch * 8,
                        pK,
                        I64(pl) * pstr + (prow + j) * 128 + dq4 * DQS + ch * 8,
                        nb,
                    )
        cute.arch.cp_async_commit_group()

        for t in cutlass.range(t0, t1):
            cur = (t - t0) % 2
            if t + 1 < t1:
                bcol = _gld(gCols, cbase + t + 1)
                wt = ((I64(zz) * CAPT + t + 1) * hg + hh) * 4096 * 3
                for it in cutlass.range_constexpr(12):
                    idx = tid + it * 128
                    pl = idx // 512
                    rem = idx - pl * 512
                    r = rem // 16
                    ch = rem - r * 16
                    _cpa(
                        sX,
                        (1 - cur) * 3 * XPL + pl * XPL + r * XS2 + ch * 8,
                        gWdx,
                        wt + pl * 4096 + r * 128 + ch * 8,
                        I32(16),
                    )
                for it in cutlass.range_constexpr((nkc + 127) // 128):
                    idx = tid + it * 128
                    if idx < nkc:
                        pl = idx // (32 * (DQS // 8))
                        rem = idx - pl * (32 * (DQS // 8))
                        r = rem // (DQS // 8)
                        ch = rem - r * (DQS // 8)
                        j = bcol * 32 + r
                        nb = I32(16)
                        if j >= N:
                            nb = I32(0)
                            j = N - 1
                        _cpa(
                            sKq,
                            (1 - cur) * 3 * kqpl + pl * kqpl + r * kqs + ch * 8,
                            pK,
                            I64(pl) * pstr + (prow + j) * 128 + dq4 * DQS + ch * 8,
                            nb,
                        )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()
            tA = [
                cpAt.partition_S(
                    _sv(
                        sX,
                        cur * 3 * XPL + pl * XPL + warp * 32,
                        cute.make_layout((32, 32), stride=(1, XS2)),
                    )
                )
                for pl in range(3)
            ]
            tB = [
                cpBt.partition_S(
                    _sv(
                        sKq,
                        cur * 3 * kqpl + pl * kqpl,
                        cute.make_layout((DQS, 32), stride=(1, kqs)),
                    )
                )
                for pl in range(3)
            ]
            for ks in cutlass.range_constexpr(2):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpAt, tA[pl][None, None, ks], vA[pl][None, None, 0])
                    cute.copy(cpBt, tB[pl][None, None, ks], vB[pl][None, None, 0])
                _mma6x(tiled_mma, acc, qx1, qx2, fA[0], fA[1], fA[2], fB[0], fB[1], fB[2])
            cute.arch.barrier()
        cute.arch.cp_async_wait_group(0)

        if cutlass.const_expr(DQS < 64):
            acc.store(acc.load() + (qx2.load() + qx1.load()))
        else:
            acc.store(acc.load() + qx1.load())
        cC = thr_mma.partition_C(cute.make_identity_tensor((32, DQS)))
        for ii in cutlass.range_constexpr(cute.size(acc)):
            m, n = cC[ii]
            i = a * 128 + warp * 32 + m
            if i < N:
                _gst(gdQ, qbase + I64(i) * sqr + dq4 * DQS + n, acc[ii])
        if cutlass.const_expr(FOLD):
            _red_slice(
                bx + NQT * hh,
                NQT * hg,
                tid,
                gWlb,
                gWet,
                gWeb,
                gCnt,
                gdlb,
                gdet,
                gdeb,
                gLive,
                z,
                zz,
                CAPT,
                CAPE,
                first,
                HGC,
            )
    else:
        _red_slice(
            (bx - NQT) + NRX * hh,
            NRX * hg,
            tid,
            gWlb,
            gWet,
            gWeb,
            gCnt,
            gdlb,
            gdet,
            gdeb,
            gLive,
            z,
            zz,
            CAPT,
            CAPE,
            first,
            HGC,
        )


@cute.kernel
def _kred(
    gWlb, gWet, gWeb, gCnt, gdlb, gdet, gdeb, hg: I32, z0: I32, CAPT: I32, CAPE: I32, first: I32
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    nb, _, _ = cute.arch.grid_dim()
    zz = by
    z = z0 + zz
    nnz = _gld(gCnt, I64(z) * 3)
    nent = _gld(gCnt, I64(z) * 3 + 1)
    tot4 = CAPT * 1024
    racc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for idx4 in cutlass.range(bx * 256 + tid, tot4, nb * 256):
        t = idx4 // 1024
        e = (idx4 - t * 1024) * 4
        racc.fill(0.0)
        if t < nnz:
            wt = (I64(zz) * CAPT + t) * hg
            for k in cutlass.range(hg):
                racc.store(racc.load() + _v4(gWlb, (wt + k) * 4096 + e).load())
        off = I64(z) * CAPT * 4096 + idx4 * 4
        dst = _v4(gdlb, off)
        if first == 0:
            racc.store(racc.load() + dst.load())
        dst.store(racc.load())
    for idx in cutlass.range(bx * 256 + tid, CAPE, nb * 256):
        st = F32(0.0)
        sb = F32(0.0)
        if idx < nent:
            for k in cutlass.range(hg):
                wo = (I64(zz) * hg + k) * CAPE + idx
                st = st + _gld(gWet, wo)
                sb = sb + _gld(gWeb, wo)
        off = I64(z) * CAPE + idx
        if first == 0:
            st = st + _gld(gdet, off)
            sb = sb + _gld(gdeb, off)
        _gst(gdet, off, st)
        _gst(gdeb, off, sb)


@cute.jit
def _launch_d(
    gO,
    gdO,
    gD,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    sol: I64,
    sop: I64,
    sor: I64,
    stream: cuda.CUstream,
):
    _kprep(gO, gdO, gD, N, NP, HD, sol, sop, sor).launch(
        grid=[(N + 3) // 4, HD, NLP], block=[128, 1, 1], stream=stream
    )


@cute.jit
def _launch_pst(
    gOff,
    gPair,
    gCnt,
    gPst,
    gLb,
    gLive,
    z0: I32,
    nz: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    stream: cuda.CUstream,
):
    _kpst(gOff, gPair, gCnt, gPst, gLb, gLive, z0, CAPT, CAPT1, CAPE).launch(
        grid=[CAPT, nz, 1], block=[256, 1, 1], stream=stream
    )


@cute.jit
def _launch_prepall(
    gQ,
    gK,
    gV,
    gdO,
    gO,
    gD,
    pQ,
    pK,
    pV,
    pdO,
    gOff,
    gPair,
    gCnt,
    gPst,
    gLb,
    gLive,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    sol: I64,
    sop: I64,
    sor: I64,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    RB: I32,
    NA: I32,
    NB: I32,
    stream: cuda.CUstream,
):
    _kprepall(
        gQ,
        gK,
        gV,
        gdO,
        gO,
        gD,
        pQ,
        pK,
        pV,
        pdO,
        gOff,
        gPair,
        gCnt,
        gPst,
        gLb,
        gLive,
        N,
        NP,
        HD,
        NLP,
        sql,
        sqp,
        sqh,
        sqr,
        sol,
        sop,
        sor,
        CAPT,
        CAPT1,
        CAPE,
        RB,
        NA,
    ).launch(grid=[NA + NB, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def _launch_split(
    gQ,
    gK,
    gV,
    gdO,
    gO,
    gD,
    pQ,
    pK,
    pV,
    pdO,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    sol: I64,
    sop: I64,
    sor: I64,
    stream: cuda.CUstream,
):
    _ksplit(
        gQ, gK, gV, gdO, gO, gD, pQ, pK, pV, pdO, N, NP, HD, NLP, sql, sqp, sqh, sqr, sol, sop, sor
    ).launch(grid=[(N + 3) // 4, HD, NLP], block=[128, 1, 1], stream=stream)


@cute.jit
def _launch_pass(
    pQ,
    pK,
    pV,
    pdO,
    gLse,
    gD,
    gRp,
    gCols,
    gLb,
    gOff,
    gPst,
    gPair,
    gT,
    gB,
    gCnt,
    gdQ,
    gdK,
    gdV,
    gdlb,
    gdet,
    gdeb,
    gWdx32,
    gWdx16,
    gWlb,
    gWet,
    gWeb,
    gLive,
    N: I32,
    T: I32,
    TC: I32,
    NP: I32,
    HD: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    nz: I32,
    NLP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    sll: I64,
    slp: I64,
    T1: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    scale: F32,
    first: I32,
    nred: I32,
    stream: cuda.CUstream,
    DQS: cutlass.Constexpr,
    HGC: cutlass.Constexpr,
    FOLD: cutlass.Constexpr,
):
    _kcol(
        pQ,
        pK,
        pV,
        pdO,
        gLse,
        gD,
        gRp,
        gCols,
        gLb,
        gOff,
        gPst,
        gPair,
        gT,
        gB,
        gdK,
        gdV,
        gWdx32,
        gWlb,
        gWet,
        gWeb,
        gLive,
        N,
        T,
        NP,
        HD,
        h0,
        hg,
        z0,
        NLP,
        sql,
        sqp,
        sqh,
        sqr,
        sll,
        slp,
        T1,
        CAPT,
        CAPT1,
        CAPE,
        scale,
    ).launch(grid=[TC, hg, nz], block=[256, 1, 1], stream=stream, min_blocks_per_mp=1)
    _kdqr(
        pK,
        gdQ,
        gRp,
        gCols,
        gWdx16,
        gWlb,
        gWet,
        gWeb,
        gCnt,
        gdlb,
        gdet,
        gdeb,
        gLive,
        N,
        NP,
        HD,
        h0,
        hg,
        z0,
        NLP,
        sql,
        sqp,
        sqh,
        sqr,
        T1,
        CAPT,
        CAPE,
        first,
        T * (128 // DQS),
        nred,
        DQS,
        HGC,
        FOLD,
    ).launch(grid=[T * (128 // DQS) + nred, hg, nz], block=[128, 1, 1], stream=stream)


_ARENA = {}
_retired = []
_cache = {}


def _flat(t):
    """1-D view over the tensor's storage span starting at its first element."""
    span = 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))
    return t.as_strided((span,), (1,))


def _cv(t):
    return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic()


def _ws(key, numel, dtype, dev):
    k = (key, dtype, dev)
    buf = _ARENA.get(k)
    if buf is None or buf.numel() < numel:
        if buf is not None:
            _retired.append(buf)
        buf = _ARENA[k] = torch.empty(
            1 << max(int(max(numel, 1)) - 1, 0).bit_length(), dtype=dtype, device=dev
        )
    return buf[: max(numel, 1)]


@torch.no_grad()
def run(
    q,
    k,
    v,
    o,
    lse,
    do,
    pos,
    cell,
    amask,
    sid,
    params,
    tile_rowptr,
    tile_cols,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    scale,
    delta,
    periodic,
    layout,
    *rest,
):
    dq, dk, dv, dlb, dent_t, dent_b = rest[-6:]
    nl, np_, hd, n, dh = q.shape
    if dh != 128 or n > 32768 or n < 16:
        raise ValueError("unsupported shape")
    if nl * np_ * n > 131072 or o.stride(2) > 64 * 128:
        raise ValueError("NL * P * N and HT exceed the int32 flat-view limits of this kernel")
    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    t_rows = (n + 127) // 128
    tc = (n + 31) // 32
    t1 = t_rows + 1
    nlp = nl * np_
    dev = q.device

    rp = pt_rowptr.contiguous()
    cols = pt_cols.contiguous()
    lbt = pt_lb.contiguous()
    off = pt_off.contiguous()
    pair = pt_pair.contiguous()
    et = pt_t.contiguous()
    eb = pt_b.contiguous()
    cnt = pt_counts.contiguous()
    if not (dlb.is_contiguous() and dent_t.is_contiguous() and dent_b.is_contiguous()):
        raise ValueError("table cotangents must be contiguous")
    if not (q.stride() == k.stride() == v.stride() == dq.stride() == dk.stride() == dv.stride()):
        raise ValueError("q / k / v / dq / dk / dv strides differ")
    if o.stride() != do.stride():
        raise ValueError("o / do strides differ")
    sql, sqp, sqh, sqr, sqd = q.stride()
    sol, sop, sor, soh, sod = o.stride()
    sll, slp, slh, sld = lse.stride()
    if not (sqd == 1 and sod == 1 and sld == 1 and soh == 128 and slh == n):
        raise ValueError("unsupported strides")
    for s_ in (sqr, sor, sqh, sqp, sql, sop, sol, slp, sll):
        if s_ % 4:
            raise ValueError("strides must be multiples of 4 elements")

    per_zh = capt * 4096 * 10 + cape * 2 * 4
    nz = nlp
    hg = hd
    lim = (1 << 31) - 1

    def fits(nz_, hg_):
        return (
            nz_ * hg_ * per_zh <= WS_BUDGET
            and nz_ * capt * hg_ * 12288 <= lim
            and nz_ * hg_ * cape <= lim
            and nz_ * capt * PSTW <= lim
        )

    while hg > 1 and not fits(nz, hg):
        hg = (hg + 1) // 2
    while nz > 1 and not fits(nz, hg):
        nz = (nz + 1) // 2
    if not fits(nz, hg):
        raise ValueError("table capacity too large for the workspace")

    wdx = _ws("wdx", nz * capt * hg * 6144, torch.int32, dev)
    wlb = _ws("wlb", nz * capt * hg * 4096, torch.float32, dev)
    wet = _ws("wet", nz * hg * cape, torch.float32, dev)
    web = _ws("web", nz * hg * cape, torch.float32, dev)
    wpst = _ws("wpst", nz * capt * PSTW, torch.int32, dev)
    wlive = _ws("wlive", nz * capt * 8, torch.int32, dev)
    dws = _ws("dws", nlp * hd * n, torch.float32, dev)
    npl = nlp * hd * n * 64
    planes = [_ws("pl%d" % i, 3 * npl, torch.int32, dev) for i in range(4)]

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    (
        cq,
        ck,
        cvv,
        cdo,
        clse,
        cd,
        crp,
        ccols,
        clb,
        coff,
        cpair,
        cet,
        ceb,
        ccnt,
        cdq,
        cdk,
        cdv,
        cdlb,
        cdet,
        cdeb,
        cwdx32,
        cwlb,
        cwet,
        cweb,
        co,
        cpst,
        clive,
    ) = (
        _cv(_flat(x))
        for x in (
            q,
            k,
            v,
            do,
            lse,
            dws,
            rp,
            cols,
            lbt,
            off,
            pair,
            et,
            eb,
            cnt,
            dq,
            dk,
            dv,
            dlb,
            dent_t,
            dent_b,
            wdx,
            wlb,
            wet,
            web,
            o,
            wpst,
            wlive,
        )
    )
    cwdx16 = _cv(wdx.view(torch.bfloat16))
    pl32 = [_cv(x) for x in planes]
    pl16 = [_cv(x.view(torch.bfloat16)) for x in planes]

    merged = nz == nlp
    if merged:
        rb = (n + 7) // 8
        na = rb * hd * nlp
        margs = (
            cq,
            ck,
            cvv,
            cdo,
            co,
            cd,
            pl32[0],
            pl32[1],
            pl32[2],
            pl32[3],
            coff,
            cpair,
            ccnt,
            cpst,
            clb,
            clive,
            n,
            np_,
            hd,
            nlp,
            sql,
            sqp,
            sqh,
            sqr,
            sol,
            sop,
            sor,
            capt,
            capt + 1,
            cape,
            rb,
            na,
            capt * nlp,
            stream,
        )
        if "prepall" not in _cache:
            _cache["prepall"] = cute.compile(_launch_prepall, *margs)
        _cache["prepall"](*margs)
    else:
        sargs = (
            cq,
            ck,
            cvv,
            cdo,
            co,
            cd,
            pl32[0],
            pl32[1],
            pl32[2],
            pl32[3],
            n,
            np_,
            hd,
            nlp,
            sql,
            sqp,
            sqh,
            sqr,
            sol,
            sop,
            sor,
            stream,
        )
        if "split" not in _cache:
            _cache["split"] = cute.compile(_launch_split, *sargs)
        _cache["split"](*sargs)
    for z0 in range(0, nlp, nz):
        nzc = min(nz, nlp - z0)
        if not merged:
            pargs = (coff, cpair, ccnt, cpst, clb, clive, z0, nzc, capt, capt + 1, cape, stream)
            if "pst" not in _cache:
                _cache["pst"] = cute.compile(_launch_pst, *pargs)
            _cache["pst"](*pargs)
        for h0 in range(0, hd, hg):
            hgc = min(hg, hd - h0)
            dqs = 32
            if t_rows * 4 * hgc * nzc <= 66:
                dqs = 16
            elif t_rows * 2 * hgc * nzc >= 264:
                dqs = 64
            nqc = t_rows * (128 // dqs) * hgc * nzc
            fold = 1 if nqc >= 264 else 0
            nred = 0 if fold else max(1, (396 - nqc) // (hgc * nzc))
            args = (
                pl16[0],
                pl16[1],
                pl16[2],
                pl16[3],
                clse,
                cd,
                crp,
                ccols,
                clb,
                coff,
                cpst,
                cpair,
                cet,
                ceb,
                ccnt,
                cdq,
                cdk,
                cdv,
                cdlb,
                cdet,
                cdeb,
                cwdx32,
                cwdx16,
                cwlb,
                cwet,
                cweb,
                clive,
                n,
                t_rows,
                tc,
                np_,
                hd,
                h0,
                hgc,
                z0,
                nzc,
                nlp,
                sql,
                sqp,
                sqh,
                sqr,
                sll,
                slp,
                t1,
                capt,
                capt + 1,
                cape,
                float(scale),
                1 if h0 == 0 else 0,
                nred,
                stream,
            )
            key = ("pass", dqs, hgc, fold)
            if key not in _cache:
                _cache[key] = cute.compile(_launch_pass, *args, dqs, hgc, fold)
            _cache[key](*args)
