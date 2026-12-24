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
ECAP = 2048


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
    """six_term with three independent accumulator chains: acc += hh, acc1 += hm + mh, acc2 += hl + mm + lh."""
    cute.gemm(tiled_mma, acc2, al, bh, acc2)
    cute.gemm(tiled_mma, acc1, am, bh, acc1)
    cute.gemm(tiled_mma, acc, ah, bh, acc)
    cute.gemm(tiled_mma, acc2, am, bm, acc2)
    cute.gemm(tiled_mma, acc1, ah, bm, acc1)
    cute.gemm(tiled_mma, acc2, ah, bl, acc2)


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
def _kpst(gOff, gPair, gCnt, gPst, z0: I32, CAPT: I32, CAPT1: I32, CAPE: I32):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    t = bx
    zz = by
    z = z0 + zz
    nnz = _gld(gCnt, I64(z) * 3)
    if t < nnz:
        fbase = I64(z) * CAPT1
        ebase = I64(z) * CAPE
        pbase = (I64(zz) * CAPT + t) * PSTW
        e_s = _gld(gOff, fbase + t)
        e_e = _gld(gOff, fbase + t + 1)
        ne = I32(e_e - e_s)
        for e in cutlass.range(tid, ne, 256, unroll=4):
            pe = _gld(gPair, ebase + e_s + e)
            pp = I32(-1)
            if e > 0:
                pp = _gld(gPair, ebase + e_s + e - 1)
            for qq in cutlass.range(pp + 1, pe + 1):
                _gst(gPst, pbase + qq, e)
        plast = I32(-1)
        if ne > 0:
            plast = _gld(gPair, ebase + e_e - 1)
        for qq in cutlass.range(plast + 1 + tid, PSTW, 256):
            _gst(gPst, pbase + qq, ne)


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
            fbase = I64(z) * CAPT1
            ebase = I64(z) * CAPE
            pbase = (I64(zz) * CAPT + t) * PSTW
            e_s = _gld(gOff, fbase + t)
            e_e = _gld(gOff, fbase + t + 1)
            ne = I32(e_e - e_s)
            for e in cutlass.range(tid, ne, 256, unroll=4):
                pe = _gld(gPair, ebase + e_s + e)
                pp = I32(-1)
                if e > 0:
                    pp = _gld(gPair, ebase + e_s + e - 1)
                for qq in cutlass.range(pp + 1, pe + 1):
                    _gst(gPst, pbase + qq, e)
            plast = I32(-1)
            if ne > 0:
                plast = _gld(gPair, ebase + e_e - 1)
            for qq in cutlass.range(plast + 1 + tid, PSTW, 256):
                _gst(gPst, pbase + qq, ne)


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
    ln = z // NP
    p = z - ln * NP

    smem = cutils.SmemAllocator()
    sQp = smem.allocate_tensor(BF16, cute.make_layout(3 * QPL), byte_alignment=16)
    sdOp = smem.allocate_tensor(BF16, cute.make_layout(3 * QPL), byte_alignment=16)
    sKp = smem.allocate_tensor(BF16, cute.make_layout(3 * KPL2), byte_alignment=16)
    sVp = smem.allocate_tensor(BF16, cute.make_layout(3 * KPL2), byte_alignment=16)
    sPX = smem.allocate_tensor(BF16, cute.make_layout(6 * PPL), byte_alignment=16)
    sPp = cute.make_tensor(sPX.iterator, cute.make_layout(3 * PPL))
    sXp = cute.make_tensor(sPX.iterator + 3 * PPL, cute.make_layout(3 * PPL))
    cute.make_tensor(cute.recast_ptr(sPX.iterator, dtype=F32), cute.make_layout(3 * PPL))
    sLb = smem.allocate_tensor(F32, cute.make_layout(64 * LBS), byte_alignment=16)
    sPst = smem.allocate_tensor(I32, cute.make_layout(65 * LBS), byte_alignment=16)
    sEt = smem.allocate_tensor(F32, cute.make_layout(ECAP + 4), byte_alignment=16)
    sEb = smem.allocate_tensor(F32, cute.make_layout(ECAP + 4), byte_alignment=16)
    sEp = smem.allocate_tensor(I32, cute.make_layout(ECAP), byte_alignment=16)
    sL = smem.allocate_tensor(F32, cute.make_layout(64), byte_alignment=16)
    sDD = smem.allocate_tensor(F32, cute.make_layout(64), byte_alignment=16)
    sTl = smem.allocate_tensor(I32, cute.make_layout(256), byte_alignment=16)
    sTk = smem.allocate_tensor(I32, cute.make_layout(516), byte_alignment=16)
    sPp32 = cute.recast_tensor(sPp, U32)
    sXp32 = cute.recast_tensor(sXp, U32)

    qbase = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh
    lbase = I64(ln) * sll + I64(p) * slp + I64(h) * N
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
    tSX = [
        cpA.partition_S(_sv(sXp, pl * PPL, cute.make_layout((32, 64), stride=(PS2, 1))))
        for pl in range(3)
    ]
    tSP = [
        cpA.partition_S(_sv(sPp, pl * PPL, cute.make_layout((32, 64), stride=(PS2, 1))))
        for pl in range(3)
    ]
    tSQt = [
        cpBt.partition_S(
            _sv(sQp, pl * QPL + warp * 16, cute.make_layout((16, 64), stride=(1, QS2)))
        )
        for pl in range(3)
    ]
    tSOt = [
        cpBt.partition_S(
            _sv(sdOp, pl * QPL + warp * 16, cute.make_layout((16, 64), stride=(1, QS2)))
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
    fA4 = [
        [cute.make_rmem_tensor(tiled_mma.partition_shape_A((32, 16)), BF16) for _ in range(3)]
        for _ in range(2)
    ]
    fB4 = [
        [cute.make_rmem_tensor(tiled_mma.partition_shape_B((16, 16)), BF16) for _ in range(3)]
        for _ in range(2)
    ]
    vA1 = [[cpA.retile(f) for f in fb] for fb in fA1]
    vB1 = [[cpB.retile(f) for f in fb] for fb in fB1]
    vA4 = [[cpA.retile(f) for f in fb] for fb in fA4]
    vB4 = [[cpBt.retile(f) for f in fb] for fb in fB4]
    accS = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    accP = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx1 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx2 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx3 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx4 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    cx5 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((16, 16)), F32)
    dx1 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, 16)), F32)
    dx2 = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, 16)), F32)
    accK = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, 16)), F32)
    accV = cute.make_rmem_tensor(tiled_mma.partition_shape_C((32, 16)), F32)
    accK.fill(0.0)
    accV.fill(0.0)
    cC = thr_mma.partition_C(cute.make_identity_tensor((16, 16)))
    cC4 = thr_mma.partition_C(cute.make_identity_tensor((32, 16)))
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

    if tid == 0:
        cnt = I32(0)
        for a in cutlass.range(T):
            tt = sTl[a]
            if tt >= 0:
                sTk[2 * cnt] = a
                sTk[2 * cnt + 1] = tt
                cnt = cnt + 1
        sTk[512] = cnt
    cute.arch.barrier()
    nst = sTk[512] * 2

    if nst > 0:
        a0 = sTk[0]
        t0 = sTk[1]
        for it in cutlass.range_constexpr(12):
            idx = tid + it * 256
            pl = idx // 1024
            rem = idx - pl * 1024
            r = rem // 16
            ch = rem - r * 16
            i = a0 * 128 + 0 * 64 + r
            nb = I32(16)
            if i >= N:
                nb = I32(0)
                i = N - 1
            _cpa(
                sdOp,
                pl * QPL + r * QS2 + ch * 8,
                pdO,
                I64(pl) * pstr + (prow + i) * 128 + ch * 8,
                nb,
            )
        if tid < 32:
            ch = tid % 16
            i0 = a0 * 128 + 0 * 64 + ch * 4
            nb = (N - i0) * 4
            if nb > 16:
                nb = I32(16)
            if nb <= 0:
                nb = I32(0)
                i0 = N - 4
            if tid < 16:
                _cpa(sL, ch * 4, gLse, lbase + i0, nb)
            else:
                _cpa(sDD, ch * 4, gD, dbase + i0, nb)
    cute.arch.cp_async_commit_group()
    if nst > 0:
        a0 = sTk[0]
        t0 = sTk[1]
        for it in cutlass.range_constexpr(12):
            idx = tid + it * 256
            pl = idx // 1024
            rem = idx - pl * 1024
            r = rem // 16
            ch = rem - r * 16
            i = a0 * 128 + 0 * 64 + r
            nb = I32(16)
            if i >= N:
                nb = I32(0)
                i = N - 1
            _cpa(
                sQp, pl * QPL + r * QS2 + ch * 8, pQ, I64(pl) * pstr + (prow + i) * 128 + ch * 8, nb
            )
        for it in cutlass.range_constexpr(2):
            idx = tid + it * 256
            r = idx // 8
            ch = idx - r * 8
            _cpa(
                sLb,
                r * LBS + ch * 4,
                gLb,
                (I64(z) * CAPT + t0) * 4096 + 0 * 2048 + idx * 4,
                I32(16),
            )
            _cpa(
                sPst,
                r * LBS + ch * 4,
                gPst,
                (I64(zz) * CAPT + t0) * PSTW + 0 * 2048 + idx * 4,
                I32(16),
            )
        if tid == 0:
            _cpa(sPst, 64 * LBS, gPst, (I64(zz) * CAPT + t0) * PSTW + 0 * 2048 + 2048, I32(16))
    cute.arch.cp_async_commit_group()

    for st in cutlass.range(nst):
        kk = st // 2
        half = st - kk * 2
        a = sTk[2 * kk]
        t = sTk[2 * kk + 1]
        sn = st + 1
        kn = sn // 2
        hn = sn - kn * 2
        an = sTk[2 * kn]
        tn = sTk[2 * kn + 1]
        e_s = _gld(gOff, fbase + t)
        wtile = (I64(zz) * CAPT + t) * hg + hh
        eTT = cute.make_tensor(gT.iterator + (ebase + e_s), cute.make_layout(1 << 30))
        eBT = cute.make_tensor(gB.iterator + (ebase + e_s), cute.make_layout(1 << 30))
        ePT = cute.make_tensor(gPair.iterator + (ebase + e_s), cute.make_layout(1 << 30))
        wEb = cute.make_tensor(gWeb.iterator + (wbase * CAPE + e_s), cute.make_layout(1 << 30))
        wEt = cute.make_tensor(gWet.iterator + (wbase * CAPE + e_s), cute.make_layout(1 << 30))
        wLb = cute.make_tensor(gWlb.iterator + wtile * 4096, cute.make_layout(4096))
        wDx = cute.make_tensor(gWdx.iterator + wtile * 6144, cute.make_layout(6144))

        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier()
        accP.fill(0.0)
        cx1.fill(0.0)
        cx2.fill(0.0)
        cx3.fill(0.0)
        cx4.fill(0.0)
        cx5.fill(0.0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpA, tSV[pl][None, None, 0], vA1[0][pl][None, None, 0])
            cute.copy(cpB, tSO[pl][None, None, 0], vB1[0][pl][None, None, 0])
        for ks in cutlass.range_constexpr(8):
            cb = ks % 2
            if cutlass.const_expr(ks + 1 < 8):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpA, tSV[pl][None, None, ks + 1], vA1[1 - cb][pl][None, None, 0])
                    cute.copy(cpB, tSO[pl][None, None, ks + 1], vB1[1 - cb][pl][None, None, 0])
            if cutlass.const_expr(ks % 2 == 0):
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
            else:
                _mma6x(
                    tiled_mma,
                    cx3,
                    cx4,
                    cx5,
                    fA1[cb][0],
                    fA1[cb][1],
                    fA1[cb][2],
                    fB1[cb][0],
                    fB1[cb][1],
                    fB1[cb][2],
                )
        accP.store(
            ((cx2.load() + cx5.load()) + (cx1.load() + cx4.load())) + (accP.load() + cx3.load())
        )

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        eh0 = sPst[0]
        nh = sPst[64 * LBS] - eh0
        cached = nh <= ECAP
        if cached:
            for e in cutlass.range(tid, nh, 256):
                _cpa4(sEt, e, eTT, eh0 + e)
                _cpa4(sEb, e, eBT, eh0 + e)
                _cpa4(sEp, e, ePT, eh0 + e)
        cute.arch.cp_async_commit_group()
        accS.fill(0.0)
        cx1.fill(0.0)
        cx2.fill(0.0)
        cx3.fill(0.0)
        cx4.fill(0.0)
        cx5.fill(0.0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpA, tSK[pl][None, None, 0], vA1[0][pl][None, None, 0])
            cute.copy(cpB, tSQ[pl][None, None, 0], vB1[0][pl][None, None, 0])
        for ks in cutlass.range_constexpr(8):
            cb = ks % 2
            if cutlass.const_expr(ks + 1 < 8):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpA, tSK[pl][None, None, ks + 1], vA1[1 - cb][pl][None, None, 0])
                    cute.copy(cpB, tSQ[pl][None, None, ks + 1], vB1[1 - cb][pl][None, None, 0])
            if cutlass.const_expr(ks % 2 == 0):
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
            else:
                _mma6x(
                    tiled_mma,
                    cx3,
                    cx4,
                    cx5,
                    fA1[cb][0],
                    fA1[cb][1],
                    fA1[cb][2],
                    fB1[cb][0],
                    fB1[cb][1],
                    fB1[cb][2],
                )
        accS.store(
            ((cx2.load() + cx5.load()) + (cx1.load() + cx4.load())) + (accS.load() + cx3.load())
        )

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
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
            e1 = sPst[(rh + (col + 1) // 32) * LBS + (col + 1) % 32] - eh0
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
            wLb[half * 2048 + rh * 32 + col] = gwc
        if kmax > 0:
            if cached:
                for k in cutlass.range(kmax):
                    for ii in cutlass.range_constexpr(8):
                        e = e0r[ii] + k
                        if e >= e1r[ii]:
                            e = I32(ECAP)
                        t_ = sEt[e]
                        dterm = gr[ii] * cute.exp2(t_ * c2r[ii] + sEb[e] - s2r[ii], fastmath=True)
                        if e0r[ii] + k < e1r[ii]:
                            wEb[eh0 + e] = dterm
                            wEt[eh0 + e] = dterm * c2r[ii]
                            dcr[ii] = dcr[ii] + t_ * dterm
            else:
                for k in cutlass.range(kmax):
                    for ii in cutlass.range_constexpr(8):
                        e = eh0 + cutlass.max(cutlass.min(e0r[ii] + k, e1r[ii] - 1), 0)
                        t_ = eTT[e]
                        dterm = gr[ii] * cute.exp2(t_ * c2r[ii] + eBT[e] - s2r[ii], fastmath=True)
                        if e0r[ii] + k < e1r[ii]:
                            wEb[e] = dterm
                            wEt[e] = dterm * c2r[ii]
                            dcr[ii] = dcr[ii] + t_ * dterm
        for jj in cutlass.range_constexpr(4):
            mc, nr = cC[2 * jj]
            mc0 = wm * 16 + mc
            nr0 = wn * 16 + nr
            ph, pm, plo = _split_pair(pvr[2 * jj], pvr[2 * jj + 1])
            xh, xm, xlo = _split_pair(
                dcr[2 * jj] * (LOG2E * scale) * cpr[2 * jj],
                dcr[2 * jj + 1] * (LOG2E * scale) * cpr[2 * jj + 1],
            )
            so = (mc0 * PS2 + nr0) // 2
            sPp32[so] = ph
            sPp32[PPL // 2 + so] = pm
            sPp32[PPL + so] = plo
            sXp32[so] = xh
            sXp32[PPL // 2 + so] = xm
            sXp32[PPL + so] = xlo
            wo = (mc0 * 128 + half * 64 + nr0) // 2
            wDx[wo] = xh.bitcast(I32)
            wDx[2048 + wo] = xm.bitcast(I32)
            wDx[4096 + wo] = xlo.bitcast(I32)
        cute.arch.barrier()

        dx1.fill(0.0)
        dx2.fill(0.0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpA, tSP[pl][None, None, 0], vA4[0][pl][None, None, 0])
            cute.copy(cpBt, tSOt[pl][None, None, 0], vB4[0][pl][None, None, 0])
        for ks in cutlass.range_constexpr(4):
            cb = ks % 2
            if cutlass.const_expr(ks + 1 < 4):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpA, tSP[pl][None, None, ks + 1], vA4[1 - cb][pl][None, None, 0])
                    cute.copy(cpBt, tSOt[pl][None, None, ks + 1], vB4[1 - cb][pl][None, None, 0])
            _mma6x(
                tiled_mma,
                accV,
                dx1,
                dx2,
                fA4[cb][0],
                fA4[cb][1],
                fA4[cb][2],
                fB4[cb][0],
                fB4[cb][1],
                fB4[cb][2],
            )
        accV.store(accV.load() + (dx2.load() + dx1.load()))
        cute.arch.barrier()
        if sn < nst:
            for it in cutlass.range_constexpr(12):
                idx = tid + it * 256
                pl = idx // 1024
                rem = idx - pl * 1024
                r = rem // 16
                ch = rem - r * 16
                i = an * 128 + hn * 64 + r
                nb = I32(16)
                if i >= N:
                    nb = I32(0)
                    i = N - 1
                _cpa(
                    sdOp,
                    pl * QPL + r * QS2 + ch * 8,
                    pdO,
                    I64(pl) * pstr + (prow + i) * 128 + ch * 8,
                    nb,
                )
            if tid < 32:
                ch = tid % 16
                i0 = an * 128 + hn * 64 + ch * 4
                nb = (N - i0) * 4
                if nb > 16:
                    nb = I32(16)
                if nb <= 0:
                    nb = I32(0)
                    i0 = N - 4
                if tid < 16:
                    _cpa(sL, ch * 4, gLse, lbase + i0, nb)
                else:
                    _cpa(sDD, ch * 4, gD, dbase + i0, nb)
        cute.arch.cp_async_commit_group()
        dx1.fill(0.0)
        dx2.fill(0.0)
        for pl in cutlass.range_constexpr(3):
            cute.copy(cpA, tSX[pl][None, None, 0], vA4[0][pl][None, None, 0])
            cute.copy(cpBt, tSQt[pl][None, None, 0], vB4[0][pl][None, None, 0])
        for ks in cutlass.range_constexpr(4):
            cb = ks % 2
            if cutlass.const_expr(ks + 1 < 4):
                for pl in cutlass.range_constexpr(3):
                    cute.copy(cpA, tSX[pl][None, None, ks + 1], vA4[1 - cb][pl][None, None, 0])
                    cute.copy(cpBt, tSQt[pl][None, None, ks + 1], vB4[1 - cb][pl][None, None, 0])
            _mma6x(
                tiled_mma,
                accK,
                dx1,
                dx2,
                fA4[cb][0],
                fA4[cb][1],
                fA4[cb][2],
                fB4[cb][0],
                fB4[cb][1],
                fB4[cb][2],
            )
        accK.store(accK.load() + (dx2.load() + dx1.load()))
        cute.arch.barrier()
        if sn < nst:
            for it in cutlass.range_constexpr(12):
                idx = tid + it * 256
                pl = idx // 1024
                rem = idx - pl * 1024
                r = rem // 16
                ch = rem - r * 16
                i = an * 128 + hn * 64 + r
                nb = I32(16)
                if i >= N:
                    nb = I32(0)
                    i = N - 1
                _cpa(
                    sQp,
                    pl * QPL + r * QS2 + ch * 8,
                    pQ,
                    I64(pl) * pstr + (prow + i) * 128 + ch * 8,
                    nb,
                )
            for it in cutlass.range_constexpr(2):
                idx = tid + it * 256
                r = idx // 8
                ch = idx - r * 8
                _cpa(
                    sLb,
                    r * LBS + ch * 4,
                    gLb,
                    (I64(z) * CAPT + tn) * 4096 + hn * 2048 + idx * 4,
                    I32(16),
                )
                _cpa(
                    sPst,
                    r * LBS + ch * 4,
                    gPst,
                    (I64(zz) * CAPT + tn) * PSTW + hn * 2048 + idx * 4,
                    I32(16),
                )
            if tid == 0:
                _cpa(sPst, 64 * LBS, gPst, (I64(zz) * CAPT + tn) * PSTW + hn * 2048 + 2048, I32(16))
        cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)

    for ii in cutlass.range_constexpr(cute.size(accK)):
        m, n = cC4[ii]
        j = b * 32 + m
        if j < N:
            off = qbase + I64(j) * sqr + warp * 16 + n
            _gst(gdK, off, accK[ii])
            _gst(gdV, off, accV[ii])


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
    z0: I32,
    nz: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    stream: cuda.CUstream,
):
    _kpst(gOff, gPair, gCnt, gPst, z0, CAPT, CAPT1, CAPE).launch(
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
    _kdq(
        pK, gdQ, gRp, gCols, gWdx16, N, NP, HD, h0, hg, z0, NLP, sql, sqp, sqh, sqr, T1, CAPT, DQS
    ).launch(grid=[T * (128 // DQS), hg, nz], block=[128, 1, 1], stream=stream)
    _kred(gWlb, gWet, gWeb, gCnt, gdlb, gdet, gdeb, hg, z0, CAPT, CAPE, first).launch(
        grid=[nred, nz, 1], block=[256, 1, 1], stream=stream
    )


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
    nred = 264
    for z0 in range(0, nlp, nz):
        nzc = min(nz, nlp - z0)
        if not merged:
            pargs = (coff, cpair, ccnt, cpst, z0, nzc, capt, capt + 1, cape, stream)
            if "pst" not in _cache:
                _cache["pst"] = cute.compile(_launch_pst, *pargs)
            _cache["pst"](*pargs)
        for h0 in range(0, hd, hg):
            hgc = min(hg, hd - h0)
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
            dqs = 32
            if t_rows * 4 * hgc * nzc <= 66:
                dqs = 16
            elif t_rows * 2 * hgc * nzc >= 264:
                dqs = 64
            key = ("pass", dqs)
            if key not in _cache:
                _cache[key] = cute.compile(_launch_pass, *args, dqs)
            _cache[key](*args)
