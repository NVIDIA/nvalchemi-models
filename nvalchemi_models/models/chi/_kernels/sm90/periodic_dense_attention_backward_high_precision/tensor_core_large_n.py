# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Periodic dense-head FlashAttention-style backward over contract-v3 tile tables (H100, CuTe DSL)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutils
import cutlass.utils.hopper_helpers as sm90h
import torch
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims
from cutlass.utils import LayoutEnum

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
EMPTY_THR = -5.0e29
EMPTY = -1.0e30
KNEE, WIDTH = 8.0, 2.0

QS = 132
KS = 136
PS = 136
KPL = 32 * KS
PSTW = 4100
XS = 132
KQS = 36
WS_BUDGET = 8 << 30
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
LBC = 2048
PSC = 2056
PRE_SPLIT = 8
ESPL = 4
DQG_ST = 2
DQG_PD = DQG_ST - 2 if DQG_ST >= 4 else DQG_ST - 1
ECW = 2048
GH = 4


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


def _sv8(t, off):
    """2-element smem view with an asserted 8-byte alignment."""
    ptr = cute.make_ptr(
        t.element_type, (t.iterator + off).toint(), cute.AddressSpace.smem, assumed_align=8
    )
    return cute.make_tensor(ptr, cute.make_layout(2))


def _v4(t, off):
    """4-element global view with an asserted 16-byte alignment (vector load / store)."""
    ptr = cute.make_ptr(
        t.element_type, (t.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=16
    )
    return cute.make_tensor(ptr, cute.make_layout(4))


def _v2(t, off):
    """2-element global view with an asserted 8-byte alignment (vector load / store)."""
    ptr = cute.make_ptr(
        t.element_type, (t.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=8
    )
    return cute.make_tensor(ptr, cute.make_layout(2))


_DLBOFF = (0, 32, 8, 40)


def _dlbpos(g):
    """[row][col] position inside a tile of the first pair of permuted dlb-partial word g (0..1023): g = quarter * 256 + (half * 4 + i2) * 32 + lane -> row 32 quarter + 2 (lane % 4) + 8 i2, col 16 half + lane // 4; its 4 pairs sit at + _DLBOFF."""
    lane = g % 32
    hi2 = (g // 32) % 8
    row = (g // 256) * 32 + 2 * (lane % 4) + 8 * (hi2 % 4)
    col = (hi2 // 4) * 16 + lane // 4
    return row * 32 + col


def _dxrow(s):
    """tile row held at row slot s of the dX^T workspace planes (rows permuted within each 32-row chunk: slot 8q + 2 i2 + i0 holds row 2q + i0 + 8 i2)."""
    u = s % 32
    return (s - u) + 2 * (u // 8) + (u % 2) + 8 * ((u % 8) // 2)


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
        for qq in cutlass.range(plast + 1 + tid, 4097, 256):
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
    NPAD: I32,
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
    if i < NPAD:
        ic = i
        if ic >= N:
            ic = N - 1
        qoff = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh + I64(ic) * sqr + lane * 4
        ooff = I64(ln) * sol + I64(p) * sop + I64(ic) * sor + I64(h) * 128 + lane * 4
        poff = (I64(z) * HD + h) * NPAD + i
        pstride = I64(NLP) * HD * NPAD * 64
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
            if i >= N:
                x0 = F32(0.0)
                x1 = F32(0.0)
                x2 = F32(0.0)
                x3 = F32(0.0)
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
                    if i < N:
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
    gRp,
    gCols,
    gT,
    gB,
    gA1,
    gA2,
    gC2,
    gTB,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    NPAD: I32,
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
    NC: I32,
    T1: I32,
    scale: F32,
):
    """One launch: blocks [0, NA) split q / k / v / do rows into bf16 planes and compute D (16 rows per block); blocks [NA, NA + CAPT * NLP) build the packed pair -> (first entry | count << 20) index of one kept tile each; blocks [NA + NB, NA + NB + NC) copy every live band entry's (t, b) into the interleaved 8-byte workspace (grid-stride over each layer's entries)."""
    tid, _, _ = cute.arch.thread_idx()
    smem = cutils.SmemAllocator()
    sPs = smem.allocate_tensor(I32, cute.make_layout(4100), byte_alignment=16)
    sW = smem.allocate_tensor(I32, cute.make_layout(16), byte_alignment=16)
    bid0, _, _ = cute.arch.block_idx()
    bid = bid0
    if bid0 < NB:
        bid = bid0 + NA
    elif bid0 < NB + NA:
        bid = bid0 - NB
    lane = tid % 32
    warp = tid // 32
    if bid < NA:
        rbi = bid % RB
        tmp = bid // RB
        h = tmp % HD
        z = tmp // HD
        ln = z // NP
        p = z - ln * NP
        pstride = I64(NLP) * HD * NPAD * 64
        xv = [cute.make_rmem_tensor(cute.make_layout(4), F32) for _ in range(4)]
        ov = cute.make_rmem_tensor(cute.make_layout(4), F32)
        w2 = cute.make_rmem_tensor(cute.make_layout(2), I32)
        for rr in cutlass.range_constexpr(2):
            i = rbi * 32 + warp * 2 + rr
            ic = i
            if ic >= N:
                ic = N - 1
            qoff = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh + I64(ic) * sqr + lane * 4
            ooff = I64(ln) * sol + I64(p) * sop + I64(ic) * sor + I64(h) * 128 + lane * 4
            xv[0].store(_v4(gQ, qoff).load())
            xv[1].store(_v4(gK, qoff).load())
            xv[2].store(_v4(gV, qoff).load())
            xv[3].store(_v4(gdO, ooff).load())
            ov.store(_v4(gO, ooff).load())
            if i < NPAD:
                poff = (I64(z) * HD + h) * NPAD + i
                woff = poff * 64 + lane * 2
                for which in cutlass.range_constexpr(4):
                    dst = pQ
                    if cutlass.const_expr(which == 1):
                        dst = pK
                    if cutlass.const_expr(which == 2):
                        dst = pV
                    if cutlass.const_expr(which == 3):
                        dst = pdO
                    xx = xv[which]
                    x0 = xx[0]
                    x1 = xx[1]
                    x2 = xx[2]
                    x3 = xx[3]
                    if i >= N:
                        x0 = F32(0.0)
                        x1 = F32(0.0)
                        x2 = F32(0.0)
                        x3 = F32(0.0)
                    h01, m01, l01 = _split_pair(x0, x1)
                    h23, m23, l23 = _split_pair(x2, x3)
                    w2[0] = h01.bitcast(I32)
                    w2[1] = h23.bitcast(I32)
                    _v2(dst, woff).store(w2.load())
                    w2[0] = m01.bitcast(I32)
                    w2[1] = m23.bitcast(I32)
                    _v2(dst, pstride + woff).store(w2.load())
                    w2[0] = l01.bitcast(I32)
                    w2[1] = l23.bitcast(I32)
                    _v2(dst, 2 * pstride + woff).store(w2.load())
                    if cutlass.const_expr(which == 3):
                        oo = ov
                        dd = x0 * oo[0] + x1 * oo[1] + x2 * oo[2] + x3 * oo[3]
                        dd = cute.arch.warp_reduction_sum(dd)
                        if lane == 0:
                            if i < N:
                                _gst(gD, (I64(z) * HD + h) * N + i, dd)
    elif bid < NA + NB:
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
            for q in cutlass.range_constexpr(8):
                sPs[tid + q * 512] = ne
            cute.arch.barrier()
            if CAPE % 4 == 0:
                ea = ebase + e_s
                eb = ebase + e_e
                g0 = I32(ea // 4)
                g1 = I32((eb + 3) // 4)
                for g in cutlass.range(g0 + tid, g1, 512, unroll=2):
                    a = I64(g) * 4
                    pv = _v4(gPair, a).load()
                    ps = [pv[0], pv[1], pv[2], pv[3]]
                    pp = I32(-1)
                    if a > ea:
                        pp = _gld(gPair, a - 1)
                    prevs = [pp, ps[0], ps[1], ps[2]]
                    lo = I32(0)
                    if a < ea:
                        lo = I32(ea - a)
                    hi = I32(4)
                    if a + 4 > eb:
                        hi = I32(eb - a)
                    for u in cutlass.range_constexpr(4):
                        if u >= lo:
                            if u < hi:
                                prv = prevs[u]
                                if a + u == ea:
                                    prv = I32(-1)
                                if ps[u] != prv:
                                    sPs[ps[u]] = I32(a + u - ea)
            else:
                for e in cutlass.range(tid, ne, 512, unroll=4):
                    pe = _gld(gPair, ebase + e_s + e)
                    pp = I32(-1)
                    if e > 0:
                        pp = _gld(gPair, ebase + e_s + e - 1)
                    if pe != pp:
                        sPs[pe] = e
            cute.arch.barrier()
            loc = cute.make_rmem_tensor(cute.make_layout(8), I32)
            m = ne
            for j in cutlass.range_constexpr(8):
                m = cutlass.min(m, sPs[tid * 8 + 7 - j])
                loc[7 - j] = m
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
            for w in cutlass.range_constexpr(16):
                if w > warp:
                    carry = cutlass.min(carry, sW[w])
            out = cute.make_rmem_tensor(cute.make_layout(4), I32)
            for q4 in cutlass.range_constexpr(2):
                for u in cutlass.range_constexpr(4):
                    q = q4 * 4 + u
                    s0 = cutlass.min(loc[q], carry)
                    s1 = carry
                    if q < 7:
                        s1 = cutlass.min(loc[q + 1], carry)
                    out[u] = s0 | ((s1 - s0) << 20)
                _v4(gPst, pbase + tid * 8 + q4 * 4).store(out.load())
    else:
        b3 = bid - NA - NB
        tb2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
        tbA = cute.make_rmem_tensor(cute.make_layout(4), F32)
        tbB = cute.make_rmem_tensor(cute.make_layout(4), F32)
        for z in cutlass.range(NLP):
            nent = _gld(gCnt, I64(z) * 3 + 1)
            ebase = I64(z) * CAPE
            if CAPE % 4 == 0:
                for g in cutlass.range(b3 * 512 + tid, (nent + 3) // 4, NC * 512, unroll=4):
                    a = ebase + I64(g) * 4
                    tv4 = _v4(gT, a).load()
                    bv4 = _v4(gB, a).load()
                    tbA[0] = tv4[0]
                    tbA[1] = bv4[0]
                    tbA[2] = tv4[1]
                    tbA[3] = bv4[1]
                    tbB[0] = tv4[2]
                    tbB[1] = bv4[2]
                    tbB[2] = tv4[3]
                    tbB[3] = bv4[3]
                    _v4(gTB, a * 2).store(tbA.load())
                    _v4(gTB, a * 2 + 4).store(tbB.load())
            else:
                for e in cutlass.range(b3 * 512 + tid, nent, NC * 512, unroll=4):
                    tb2[0] = _gld(gT, ebase + e)
                    tb2[1] = _gld(gB, ebase + e)
                    _v2(gTB, (ebase + e) * 2).store(tb2.load())


def _frgA_layout(acc_layout):
    """sm90 accumulator ((2, 2, N/8), M, N) -> RS A-operand view ((2, 2, 2), M, (N/16, N))."""
    ln = cute.logical_divide(acc_layout, ((None, None, 2), None, None))
    return cute.make_layout(
        (
            (ln.shape[0][0], ln.shape[0][1], ln.shape[0][2][0]),
            ln.shape[1],
            (ln.shape[0][2][1], ln.shape[2]),
        ),
        stride=(
            (ln.stride[0][0], ln.stride[0][1], ln.stride[0][2][0]),
            ln.stride[1],
            (ln.stride[0][2][1], ln.stride[2]),
        ),
    )


def _tview(a):
    shape = (a.shape[1], a.shape[0], *a.shape[2:])
    order = (1, 0, *range(2, cute.rank(a)))
    return cute.composition(a, cute.make_ordered_layout(shape, order=order))


def _smem_layout(rows, cols, stages):
    atom = warpgroup.make_smem_layout_atom(
        sm90h.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BF16, cols), BF16
    )
    return cute.tile_to_shape(atom, (rows, cols, stages), order=(0, 1, 2))


def _gp16x(t32, off):
    """bf16 pointer at bf16-element offset off of an int32-word tensor (64-bit address arithmetic, so the dX workspace never needs a bf16 view with more than 2^31 elements)."""
    return cute.make_ptr(
        BF16, t32.iterator.toint() + off * 2, cute.AddressSpace.gmem, assumed_align=16
    )


def _gp16(t, off):
    return cute.make_ptr(
        t.element_type, (t.iterator + off).toint(), cute.AddressSpace.gmem, assumed_align=16
    )


_PAIRS = ((2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0))


@cute.jit
def _bsearch(gCols, cbase, lo0, hi0, b):
    """index of column tile b in the sorted kept-column list [lo0, hi0), or -1."""
    lo = lo0
    hi = hi0
    res = I32(-1)
    if lo < hi:
        g = cutlass.min(lo0 + b, hi0 - 1)
        cg = _gld(gCols, cbase + g)
        if cg == b:
            res = g
            lo = hi
        elif cg < b:
            lo = g + 1
        else:
            hi = g
    for _s in cutlass.range_constexpr(11):
        if lo < hi:
            mid = (lo + hi) // 2
            cv = _gld(gCols, cbase + mid)
            if cv < b:
                lo = mid + 1
            else:
                hi = mid
    if res < 0:
        if lo < hi0:
            if _gld(gCols, cbase + lo) == b:
                res = lo
    return res


@cute.jit
def _c2of(x):
    """logit cap in log2 units: c2 = cap(x) log2e, cap(x) = x for |x| <= 8 else sign(x) (8 + 2 tanh((|x| - 8) / 2))."""
    c2 = x * LOG2E
    ax = cute.arch.fmax(x, -x)
    if ax > KNEE:
        th = cute.tanh((ax - KNEE) / WIDTH)
        sg = F32(1.0)
        if x < 0.0:
            sg = F32(-1.0)
        c2 = sg * (KNEE + WIDTH * th) * LOG2E
    return c2


@cute.jit
def _cpof(x):
    """cap'(x)."""
    cp = F32(1.0)
    ax = cute.arch.fmax(x, -x)
    if ax > KNEE:
        th = cute.tanh((ax - KNEE) / WIDTH)
        cp = 1.0 - th * th
    return cp


def _fdm(ii):
    return 8 * ((ii // 2) % 2)


def _fdn(ii):
    return (ii % 2) + 8 * (ii // 4)


@cute.jit
def _next_live(sTl, c, cb1):
    """first chunk index >= c (step 2) whose row tile keeps one of the CTA's two column tiles, or >= cb1."""
    nc = c
    go = I32(1)
    while go != 0:
        go = I32(0)
        if nc < cb1:
            an = nc // 4
            if cutlass.max(sTl[an], sTl[256 + an]) < 0:
                nc = nc + 2
                go = I32(1)
    return nc


@cute.kernel
def _kcolw(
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
    gT,
    gB,
    gA1,
    gA2,
    gC2,
    gdK,
    gdV,
    gWdx,
    gWlb,
    gKV,
    gTB,
    N: I32,
    T: I32,
    NP: I32,
    HD: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    NLP: I32,
    NPAD: I32,
    S: cutlass.Constexpr,
    KVOFF: I64,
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
    HM: cutlass.Constexpr,
    NBLK: I32,
    NSPLIT: I32,
    TCB: I32,
):
    tid, _, _ = cute.arch.thread_idx()
    bc, _, bz = cute.arch.block_idx()
    wg = cute.arch.make_warp_uniform(tid // 128)
    wtid = tid % 128
    wwarp = wtid // 32
    zz = bz
    nun = NBLK - NSPLIT
    b = bc
    sp = I32(0)
    Sb = I32(1)
    if bc >= nun:
        q = (bc - nun) // S
        sp = bc - nun - q * S
        b = nun + q
        Sb = I32(S)
    hh = b // TCB
    bx = b - hh * TCB
    tcbn = TCB
    h = h0 + hh
    z = z0 + zz
    ln = z // NP
    p = z - ln * NP

    sKV_l = _smem_layout(64, 128, 3)
    sQ_l = _smem_layout(32, 128, 6)
    smem = cutils.SmemAllocator()
    sK = smem.allocate_tensor(BF16, sKV_l.outer, byte_alignment=1024, swizzle=sKV_l.inner)
    sV = smem.allocate_tensor(BF16, sKV_l.outer, byte_alignment=1024, swizzle=sKV_l.inner)
    sQ = smem.allocate_tensor(BF16, sQ_l.outer, byte_alignment=1024, swizzle=sQ_l.inner)
    sO = smem.allocate_tensor(BF16, sQ_l.outer, byte_alignment=1024, swizzle=sQ_l.inner)
    sTl = smem.allocate_tensor(I32, cute.make_layout(512), byte_alignment=16)
    sLD = smem.allocate_tensor(F32, cute.make_layout(2 * 64), byte_alignment=16)
    sLbC = smem.allocate_tensor(F32, cute.make_layout(4096), byte_alignment=16)
    sPsC = smem.allocate_tensor(I32, cute.make_layout(4096), byte_alignment=16)

    lbase = I64(ln) * sll + I64(p) * slp + I64(h) * N
    dbase = (I64(z) * HD + h) * N
    rbase = I64(z) * T1
    cbase = I64(z) * CAPT
    fbase = I64(z) * CAPT1
    ebase = I64(z) * CAPE
    prow = (I64(z) * HD + h) * NPAD
    pstr = I64(NLP) * HD * NPAD * 128
    b0 = bx * 2
    c0 = bx * 64

    atom_cp = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
    )
    cp256 = cute.make_tiled_copy_tv(
        atom_cp, cute.make_layout((16, 16), stride=(16, 1)), cute.make_layout((1, 8))
    )
    cp128 = cute.make_tiled_copy_tv(
        atom_cp, cute.make_layout((8, 16), stride=(16, 1)), cute.make_layout((1, 8))
    )
    thr256 = cp256.get_slice(tid)
    thr128 = cp128.get_slice(wtid)
    tKs = thr256.partition_D(sK)
    tVs = thr256.partition_D(sV)
    tQs = thr128.partition_D(sQ)
    tOs = thr128.partition_D(sO)
    for pl in cutlass.range_constexpr(3):
        goff = I64(pl) * pstr + (prow + c0) * 128
        gk = cute.make_tensor(_gp16(pK, goff), cute.make_layout((64, 128), stride=(128, 1)))
        gv = cute.make_tensor(_gp16(pV, goff), cute.make_layout((64, 128), stride=(128, 1)))
        cute.copy(cp256, thr256.partition_S(gk), tKs[None, None, None, pl])
        cute.copy(cp256, thr256.partition_S(gv), tVs[None, None, None, pl])
    cute.arch.cp_async_commit_group()

    if tid < T:
        lo0 = _gld(gRp, rbase + tid)
        hi0 = _gld(gRp, rbase + tid + 1)
        sTl[tid] = _bsearch(gCols, cbase, lo0, hi0, b0)
        sTl[256 + tid] = _bsearch(gCols, cbase, lo0, hi0, b0 + 1)
    cute.arch.barrier()
    nch = T * 4
    cps = (nch + Sb - 1) // Sb
    cps = ((cps + 1) // 2) * 2
    cb0 = sp * cps
    cb1 = cutlass.min(nch, cb0 + cps)

    mma_s = sm90h.make_trivial_tiled_mma(
        BF16,
        BF16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        F32,
        (1, 1, 1),
        (64, 32),
    )
    mma_kv = sm90h.make_trivial_tiled_mma(
        BF16,
        BF16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.MN,
        F32,
        (1, 1, 1),
        (64, 128),
        warpgroup.OperandSource.RMEM,
    )
    thr_s = mma_s.get_slice(wtid)
    thr_kv = mma_kv.get_slice(wtid)
    tSrK = thr_s.make_fragment_A(thr_s.partition_A(sK))
    tSrV = thr_s.make_fragment_A(thr_s.partition_A(sV))
    tSrQ = thr_s.make_fragment_B(thr_s.partition_B(sQ))
    tSrO = thr_s.make_fragment_B(thr_s.partition_B(sO))
    tKrQ = thr_kv.make_fragment_B(thr_kv.partition_B(_tview(sQ)))
    tVrO = thr_kv.make_fragment_B(thr_kv.partition_B(_tview(sO)))
    accS = cute.make_rmem_tensor(mma_s.partition_shape_C((64, 32)), F32)
    accP = cute.make_rmem_tensor(mma_s.partition_shape_C((64, 32)), F32)
    accV = cute.make_rmem_tensor(mma_kv.partition_shape_C((64, 128)), F32)
    accK = cute.make_rmem_tensor(mma_kv.partition_shape_C((64, 128)), F32)
    accV.fill(0.0)
    accK.fill(0.0)
    rP = accS
    rX = accP
    rPv = cute.make_tensor(rP.iterator, _frgA_layout(rP.layout))
    rXv = cute.make_tensor(rX.iterator, _frgA_layout(rX.layout))
    fP = [cute.make_rmem_tensor(rPv.shape, BF16) for _ in range(3)]
    fX = [cute.make_rmem_tensor(rXv.shape, BF16) for _ in range(3)]
    fXw = [cute.recast_tensor(f, I32) for f in fX]
    thr_s.partition_C(cute.make_identity_tensor((64, 32)))
    NE = cute.size(accS)
    ecr = cute.make_rmem_tensor(cute.make_layout(GH), I32)
    c2r = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    refr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    smr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    stwr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    tvr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    bvr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    cpr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    wcr = cute.make_rmem_tensor(cute.make_layout(GH), F32)
    v2r = cute.make_rmem_tensor(cute.make_layout(2), F32)
    dl4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    dxh = cute.make_rmem_tensor(cute.make_layout(4), I32)
    dxm = cute.make_rmem_tensor(cute.make_layout(4), I32)
    dxl = cute.make_rmem_tensor(cute.make_layout(4), I32)
    gWdx32 = gWdx

    slot = wwarp // 2
    m0 = (wtid % 32) // 4 + 16 * wwarp
    n0 = 2 * (wtid % 4)
    cl0 = m0 - slot * 32
    pb0 = wg * 2048 + slot * 1024 + n0 * 32 + (cl0 & 3)
    sw0 = ((cl0 >> 2) ^ n0) << 2
    sw1 = (((cl0 >> 2) + 2) ^ n0) << 2
    ld0 = wg * 64 + n0
    ci = _next_live(sTl, cb0 + wg, cb1)
    a = ci // 4
    r0 = (ci - a * 4) * 32
    i0 = a * 128 + r0
    if ci < cb1:
        for sl in cutlass.range_constexpr(2):
            ts = sTl[sl * 256 + a]
            if ts >= 0:
                lsrc = (I64(z) * CAPT + ts) * 4096 + r0 * 32
                psrc = (I64(z) * CAPT + ts) * PSTW + r0 * 32
                for it in cutlass.range_constexpr(2):
                    idx = wtid + it * 128
                    dsw = (idx & -8) * 4 + (((idx & 7) ^ ((idx >> 3) & 6)) << 2)
                    _cpa(sLbC, wg * 2048 + sl * 1024 + dsw, gLb, lsrc + idx * 4, I32(16))
                    _cpa(sPsC, wg * 2048 + sl * 1024 + dsw, gPst, psrc + idx * 4, I32(16))
        if wtid < 16:
            ch = wtid % 8
            ir = i0 + ch * 4
            nb = I32(16)
            if ir >= N:
                nb = I32(0)
                ir = I32(0)
            if wtid < 8:
                _cpa(sLD, wg * 64 + ch * 4, gLse, lbase + ir, nb)
            else:
                _cpa(sLD, wg * 64 + 32 + ch * 4, gD, dbase + ir, nb)
        for pl in cutlass.range_constexpr(3):
            goff = I64(pl) * pstr + (prow + i0) * 128
            gsrc = cute.make_tensor(_gp16(pQ, goff), cute.make_layout((32, 128), stride=(128, 1)))
            cute.copy(cp128, thr128.partition_S(gsrc), tQs[None, None, None, wg * 3 + pl])
    cute.arch.cp_async_commit_group()
    if ci < cb1:
        for pl in cutlass.range_constexpr(3):
            goff = I64(pl) * pstr + (prow + i0) * 128
            gsrc = cute.make_tensor(_gp16(pdO, goff), cute.make_layout((32, 128), stride=(128, 1)))
            cute.copy(cp128, thr128.partition_S(gsrc), tOs[None, None, None, wg * 3 + pl])
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(2)
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.barrier()
    while ci < cb1:
        a = ci // 4
        r0 = (ci - a * 4) * 32
        i0 = a * 128 + r0
        nci = _next_live(sTl, ci + 2, cb1)
        t = sTl[slot * 256 + a]
        es = I64(0)
        if t >= 0:
            es = _gld(gOff, fbase + t)
        cute.arch.cp_async_wait_group(1)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1 + wg, number_of_threads=128)
        warpgroup.fence()
        atm = cute.make_mma_atom(mma_s.op)
        atm.set(warpgroup.Field.ACCUMULATE, False)
        for pr in cutlass.range_constexpr(6):
            pa, pb = _PAIRS[pr]
            for kk in cutlass.range_constexpr(8):
                cute.gemm(
                    atm, accS, tSrK[None, None, kk, pa], tSrQ[None, None, kk, wg * 3 + pb], accS
                )
                atm.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1 + wg, number_of_threads=128)
        warpgroup.fence()
        atm2 = cute.make_mma_atom(mma_s.op)
        atm2.set(warpgroup.Field.ACCUMULATE, False)
        for pr in cutlass.range_constexpr(6):
            pa, pb = _PAIRS[pr]
            for kk in cutlass.range_constexpr(8):
                cute.gemm(
                    atm2, accP, tSrV[None, None, kk, pa], tSrO[None, None, kk, wg * 3 + pb], accP
                )
                atm2.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()
        if t >= 0:
            pso = wg * 2048 + slot * 1024
            ela = sPsC[pso + 999]
            elo = I64(sPsC[pso] & 0xFFFFF)
            ehi = I64((ela & 0xFFFFF) + (ela >> 20))
            if ehi > elo:
                geb = ebase + es
                gb = gTB.iterator.toint()
                ls = (gb + (geb + elo) * 8) // 128
                nln = (gb + (geb + ehi) * 8 - 1) // 128 - ls + 1
                li = I64((wtid % 32) + 32 * (wwarp % 2))
                if li < nln:
                    pfp = cute.make_ptr(
                        F32, (ls + li) * 128, cute.AddressSpace.gmem, assumed_align=128
                    )
                    cute.arch.prefetch(pfp.llvm_ptr, cache_level="L1")
                if li + 64 < nln:
                    pfp2 = cute.make_ptr(
                        F32, (ls + li + 64) * 128, cute.AddressSpace.gmem, assumed_align=128
                    )
                    cute.arch.prefetch(pfp2.llvm_ptr, cache_level="L1")

        gTBt = cute.make_tensor(gTB.iterator + (ebase + es) * 2, cute.make_layout(1 << 30))
        kmax0 = I32(0)
        if t >= 0:
            for hf in cutlass.range_constexpr(1):
                kmax_f = I32(0)
                for jj in cutlass.range_constexpr(GH):
                    ii = hf * GH + jj
                    fo = _fdn(ii) * 32 + (sw1 if ((ii // 2) % 2) else sw0)
                    ec_f = sPsC[pb0 + fo]
                    ecr[jj] = ec_f
                    cn_f = ec_f >> 20
                    kmax_f = cutlass.max(kmax_f, cn_f)
                    tv_f = F32(0.0)
                    bv_f = F32(-1.0e30)
                    if cn_f >= 1:
                        e0_f = ec_f & 0xFFFFF
                        tbf = _v2(gTBt, I64(e0_f) * 2).load()
                        tv_f = tbf[0]
                        bv_f = tbf[1]
                    tvr[jj] = tv_f
                    bvr[jj] = bv_f
                kmax0 = kmax_f
        warpgroup.wait_group(0)
        if t >= 0:
            wtile_s = (I64(zz) * CAPT + t) * hg + hh
            wLbT = cute.make_tensor(gWlb.iterator + wtile_s * 4096, cute.make_layout(4096))
            abase = ((I64(z) * CAPE + es) * HD + h) * 2
            rstr = I64(HD) * 2
            if HM != 0:
                abase = ((I64(z) * HD + h) * CAPE + es) * 2
                rstr = I64(2)
            gA1t = cute.make_tensor(gA1.iterator + abase, cute.make_layout(1 << 30))
            wl0 = (r0 // 32) * 1024 + (wwarp % 2) * 512 + (wtid % 32) * 4
            for hf in cutlass.range_constexpr(NE // GH):
                kmax = kmax0
                ec = I32(0)
                cn = I32(0)
                e0 = I32(0)
                tv = F32(0.0)
                bv = F32(0.0)
                if cutlass.const_expr(hf > 0):
                    kmax = I32(0)
                    for jj in cutlass.range_constexpr(GH):
                        ii = hf * GH + jj
                        fo = _fdn(ii) * 32 + (sw1 if ((ii // 2) % 2) else sw0)
                        ec = sPsC[pb0 + fo]
                        ecr[jj] = ec
                        cn = ec >> 20
                        kmax = cutlass.max(kmax, cn)
                        tv = F32(0.0)
                        bv = F32(-1.0e30)
                        if cn >= 1:
                            e0 = ec & 0xFFFFF
                            tbn = _v2(gTBt, I64(e0) * 2).load()
                            tv = tbn[0]
                            bv = tbn[1]
                        tvr[jj] = tv
                        bvr[jj] = bv
                axmax = F32(0.0)
                for jj in cutlass.range_constexpr(GH):
                    ii = hf * GH + jj
                    x = accS[ii] * scale
                    ax = cute.arch.fmax(x, -x)
                    axmax = cute.arch.fmax(axmax, ax)
                    c2r[jj] = x * LOG2E
                    cpr[jj] = F32(1.0)
                if cute.arch.vote_ballot_sync(axmax > KNEE) != 0:
                    for jj in cutlass.range_constexpr(GH):
                        ii = hf * GH + jj
                        x = accS[ii] * scale
                        ax = cute.arch.fmax(x, -x)
                        if ax > KNEE:
                            u = cutlass.min(ax - KNEE, F32(60.0)) * (LOG2E / WIDTH * 2.0)
                            th = 1.0 - 2.0 * cute.arch.rcp_approx(cute.exp2(u, fastmath=True) + 1.0)
                            capm = (KNEE + WIDTH * th) * LOG2E
                            c2 = capm
                            if x < 0.0:
                                c2 = -capm
                            c2r[jj] = c2
                            cpr[jj] = 1.0 - th * th
                for jj in cutlass.range_constexpr(GH):
                    ii = hf * GH + jj
                    fo = _fdn(ii) * 32 + (sw1 if ((ii // 2) % 2) else sw0)
                    c2 = c2r[jj]
                    lbv = sLbC[pb0 + fo]
                    ref = c2 + lbv
                    wc = F32(1.0)
                    if lbv <= EMPTY_THR:
                        wc = F32(0.0)
                        ref = tvr[jj] * c2 + bvr[jj]
                    refr[jj] = ref
                    wcr[jj] = wc
                    w = cute.exp2(tvr[jj] * c2 + bvr[jj] - ref, fastmath=True)
                    smr[jj] = wc + w
                    stwr[jj] = tvr[jj] * w
                for k in cutlass.range(1, kmax, unroll=1):
                    for jj in cutlass.range_constexpr(GH):
                        ec = ecr[jj]
                        tv = F32(0.0)
                        bv = F32(-1.0e30)
                        if k < (ec >> 20):
                            e = (ec & 0xFFFFF) + k
                            tbk = _v2(gTBt, I64(e) * 2).load()
                            tv = tbk[0]
                            bv = tbk[1]
                        tvr[jj] = tv
                        bvr[jj] = bv
                    for jj in cutlass.range_constexpr(GH):
                        w = cute.exp2(tvr[jj] * c2r[jj] + bvr[jj] - refr[jj], fastmath=True)
                        smr[jj] = smr[jj] + w
                        stwr[jj] = stwr[jj] + tvr[jj] * w
                for jj in cutlass.range_constexpr(GH):
                    ii = hf * GH + jj
                    fo = _fdn(ii) * 32 + (sw1 if ((ii // 2) % 2) else sw0)
                    dn = _fdn(ii)
                    ec = ecr[jj]
                    e0 = ec & 0xFFFFF
                    sm = smr[jj]
                    wc = wcr[jj]
                    er = cute.exp2(refr[jj] - sLD[ld0 + dn] * LOG2E, fastmath=True)
                    pv = er * sm
                    gi = er * (accP[ii] - sLD[ld0 + 32 + dn]) * LN2
                    dl4[jj] = gi * wc
                    if (ec >> 20) > 0:
                        v2r[0] = c2r[jj]
                        v2r[1] = gi
                        _v2(gA1t, I64(e0) * rstr).store(v2r.load())
                    rP[ii] = pv
                    rX[ii] = gi * (wc + stwr[jj]) * (LOG2E * scale) * cpr[jj]
                if (wcr[0] + wcr[1]) + (wcr[2] + wcr[3]) != 0.0:
                    _v4(wLbT, wl0 + hf * 128).store(dl4.load())
        else:
            for ii in cutlass.range_constexpr(NE):
                rP[ii] = F32(0.0)
                rX[ii] = F32(0.0)
        _split3(rPv, fP[0], fP[1], fP[2])
        _split3(rXv, fX[0], fX[1], fX[2])

        warpgroup.fence()
        atv = cute.make_mma_atom(mma_kv.op)
        atv.set(warpgroup.Field.ACCUMULATE, True)
        for pr in cutlass.range_constexpr(6):
            pa, pb = _PAIRS[pr]
            for kk in cutlass.range_constexpr(2):
                cute.gemm(
                    atv, accK, fX[pa][None, None, kk], tKrQ[None, None, kk, wg * 3 + pb], accK
                )
        warpgroup.commit_group()
        for pr in cutlass.range_constexpr(6):
            pa, pb = _PAIRS[pr]
            for kk in cutlass.range_constexpr(2):
                cute.gemm(
                    atv, accV, fP[pa][None, None, kk], tVrO[None, None, kk, wg * 3 + pb], accV
                )
        warpgroup.commit_group()
        if t >= 0:
            wtile_x = (I64(zz) * CAPT + t) * hg + hh
            wDxT = cute.make_tensor(gWdx32.iterator + wtile_x * 6144, cute.make_layout(6144))
            for i1 in cutlass.range_constexpr(2):
                for i2 in cutlass.range_constexpr(4):
                    dxh[i2] = fXw[0][i1 + 2 * i2]
                    dxm[i2] = fXw[1][i1 + 2 * i2]
                    dxl[i2] = fXw[2][i1 + 2 * i2]
                wo = ((cl0 + 8 * i1) * 128 + r0) // 2 + n0 * 2
                _v4(wDxT, wo).store(dxh.load())
                _v4(wDxT, wo + 2048).store(dxm.load())
                _v4(wDxT, wo + 4096).store(dxl.load())
        warpgroup.wait_group(1)
        cute.arch.barrier(barrier_id=1 + wg, number_of_threads=128)
        if nci < cb1:
            an = nci // 4
            r0n = (nci - an * 4) * 32
            i0n = an * 128 + r0n
            for sl in cutlass.range_constexpr(2):
                ts = sTl[sl * 256 + an]
                if ts >= 0:
                    lsrc = (I64(z) * CAPT + ts) * 4096 + r0n * 32
                    psrc = (I64(z) * CAPT + ts) * PSTW + r0n * 32
                    for it in cutlass.range_constexpr(2):
                        idx = wtid + it * 128
                        dsw = (idx & -8) * 4 + (((idx & 7) ^ ((idx >> 3) & 6)) << 2)
                        _cpa(sLbC, wg * 2048 + sl * 1024 + dsw, gLb, lsrc + idx * 4, I32(16))
                        _cpa(sPsC, wg * 2048 + sl * 1024 + dsw, gPst, psrc + idx * 4, I32(16))
            if wtid < 16:
                ch = wtid % 8
                ir = i0n + ch * 4
                nb = I32(16)
                if ir >= N:
                    nb = I32(0)
                    ir = I32(0)
                if wtid < 8:
                    _cpa(sLD, wg * 64 + ch * 4, gLse, lbase + ir, nb)
                else:
                    _cpa(sLD, wg * 64 + 32 + ch * 4, gD, dbase + ir, nb)
            for pl in cutlass.range_constexpr(3):
                goff = I64(pl) * pstr + (prow + i0n) * 128
                gsrc = cute.make_tensor(
                    _gp16(pQ, goff), cute.make_layout((32, 128), stride=(128, 1))
                )
                cute.copy(cp128, thr128.partition_S(gsrc), tQs[None, None, None, wg * 3 + pl])
        cute.arch.cp_async_commit_group()
        warpgroup.wait_group(0)
        cute.arch.barrier(barrier_id=1 + wg, number_of_threads=128)
        if nci < cb1:
            i0m = (nci // 4) * 128 + (nci - (nci // 4) * 4) * 32
            for pl in cutlass.range_constexpr(3):
                goff = I64(pl) * pstr + (prow + i0m) * 128
                gsrc = cute.make_tensor(
                    _gp16(pdO, goff), cute.make_layout((32, 128), stride=(128, 1))
                )
                cute.copy(cp128, thr128.partition_S(gsrc), tOs[None, None, None, wg * 3 + pl])
        cute.arch.cp_async_commit_group()
        ci = nci

    cute.arch.barrier()
    fV = cute.make_tensor(
        cute.make_ptr(F32, sK.iterator.toint(), cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout(64 * 128),
    )
    fK = cute.make_tensor(
        cute.make_ptr(F32, sV.iterator.toint(), cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout(64 * 128),
    )
    NA = cute.size(accV)
    pv2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
    pk2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
    for wsel in cutlass.range_constexpr(2):
        if wg == wsel:
            for j2 in cutlass.range_constexpr(NA // 4):
                jj = j2 + (1 - wsel) * (NA // 4)
                pv2[0] = accV[2 * jj]
                pv2[1] = accV[2 * jj + 1]
                pk2[0] = accK[2 * jj]
                pk2[1] = accK[2 * jj + 1]
                _sv8(fV, (jj * 128 + wtid) * 2).store(pv2.load())
                _sv8(fK, (jj * 128 + wtid) * 2).store(pk2.load())
    cute.arch.barrier()
    qbase = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh
    cC = thr_kv.partition_C(cute.make_identity_tensor((64, 128)))
    kvb = (((I64(zz) * hg + hh) * S + sp) * tcbn + bx) * 8192
    for wsel in cutlass.range_constexpr(2):
        if wg == wsel:
            for j2 in cutlass.range_constexpr(NA // 4):
                jj = j2 + wsel * (NA // 4)
                m_, d_ = cC[2 * jj]
                ov = _sv8(fV, (jj * 128 + wtid) * 2).load()
                ok = _sv8(fK, (jj * 128 + wtid) * 2).load()
                if cutlass.const_expr(wsel == 0):
                    pv2[0] = accV[2 * jj] + ov[0]
                    pv2[1] = accV[2 * jj + 1] + ov[1]
                    pk2[0] = accK[2 * jj] + ok[0]
                    pk2[1] = accK[2 * jj + 1] + ok[1]
                else:
                    pv2[0] = ov[0] + accV[2 * jj]
                    pv2[1] = ov[1] + accV[2 * jj + 1]
                    pk2[0] = ok[0] + accK[2 * jj]
                    pk2[1] = ok[1] + accK[2 * jj + 1]
                if Sb == 1:
                    j = c0 + m_
                    if j < N:
                        off = qbase + I64(j) * sqr + d_
                        _v2(gdV, off).store(pv2.load())
                        _v2(gdK, off).store(pk2.load())
                else:
                    o = kvb + m_ * 128 + d_
                    _v2(gKV, o).store(pv2.load())
                    _v2(gKV, KVOFF + o).store(pk2.load())


@cute.kernel
def _kkv(
    gKV,
    gdK,
    gdV,
    N: I32,
    S: I32,
    TCB: I32,
    NP: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    KVOFF: I64,
):
    """dK / dV = sum over the column kernel's chunk splits, in ascending split order."""
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    hh = by
    zz = bz
    h = h0 + hh
    z = z0 + zz
    ln = z // NP
    p = z - ln * NP
    idx = bx * 256 + tid
    j = idx // 32
    d4 = (idx - j * 32) * 4
    if j < N:
        av = cute.make_rmem_tensor(cute.make_layout(4), F32)
        ak = cute.make_rmem_tensor(cute.make_layout(4), F32)
        av.fill(0.0)
        ak.fill(0.0)
        for s in cutlass.range(S):
            o = (((I64(zz) * hg + hh) * S + s) * TCB * 64 + j) * 128 + d4
            av.store(av.load() + _v4(gKV, o).load())
            ak.store(ak.load() + _v4(gKV, KVOFF + o).load())
        off = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh + I64(j) * sqr + d4
        _v4(gdV, off).store(av.load())
        _v4(gdK, off).store(ak.load())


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
    NPAD: I32,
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
    prow = (I64(z) * HD + h) * NPAD
    pstr = I64(NLP) * HD * NPAD * 128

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
        i = a * 128 + _dxrow(warp * 32 + m)
        if i < N:
            _gst(gdQ, qbase + I64(i) * sqr + dq4 * DQS + n, acc[ii])


@cute.kernel
def _kred(
    gWlb,
    gWet,
    gWeb,
    gCnt,
    gdlb,
    gdet,
    gdeb,
    gLb,
    hg: I32,
    z0: I32,
    CAPT: I32,
    CAPE: I32,
    first: I32,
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
    lb4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for idx4 in cutlass.range(bx * 256 + tid, tot4, nb * 256):
        t = idx4 // 1024
        e = (idx4 - t * 1024) * 4
        ob = I64(z) * CAPT * 4096 + I64(t) * 4096 + _dlbpos(idx4 - t * 1024)
        racc.fill(0.0)
        if t < nnz:
            for u in cutlass.range_constexpr(4):
                lb4[u] = _gld(gLb, ob + _DLBOFF[u])
            if cutlass.max(cutlass.max(lb4[0], lb4[1]), cutlass.max(lb4[2], lb4[3])) > EMPTY_THR:
                wt = (I64(zz) * CAPT + t) * hg
                for k in cutlass.range(hg):
                    racc.store(racc.load() + _v4(gWlb, (wt + k) * 4096 + e).load())
                for u in cutlass.range_constexpr(4):
                    if lb4[u] <= EMPTY_THR:
                        racc[u] = F32(0.0)
        for u in cutlass.range_constexpr(4):
            if first == 0:
                racc[u] = racc[u] + _gld(gdlb, ob + _DLBOFF[u])
            _gst(gdlb, ob + _DLBOFF[u], racc[u])
    for idx in cutlass.range(nent + bx * 256 + tid, CAPE, nb * 256):
        off = I64(z) * CAPE + idx
        _gst(gdet, off, F32(0.0))
        _gst(gdeb, off, F32(0.0))


@cute.kernel
def _kent(
    gOff,
    gPair,
    gCnt,
    gPst,
    gT,
    gB,
    gA1,
    gA2,
    gC2,
    gLb,
    gTB,
    gdet,
    gdeb,
    z0: I32,
    HD: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    HM: I32,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    t = bx // ESPL
    es_ = bx - t * ESPL
    zz = by
    z = z0 + zz
    nnz = _gld(gCnt, I64(z) * 3)
    if t < nnz:
        eb = I64(z) * CAPE
        e_s = _gld(gOff, I64(z) * CAPT1 + t)
        e_e = _gld(gOff, I64(z) * CAPT1 + t + 1)
        pbase = (I64(z) * CAPT + t) * PSTW
        for e in cutlass.range(e_s + es_ * 256 + tid, e_e, 256 * ESPL):
            pe = _gld(gPair, eb + e)
            e0 = e_s + (_gld(gPst, pbase + pe) & 0xFFFFF)
            tbe = _v2(gTB, (eb + e) * 2).load()
            tv = tbe[0]
            bv = tbe[1]
            lbv = _gld(gLb, (I64(z) * CAPT + t) * 4096 + pe)
            hc = I32(0)
            if lbv > EMPTY_THR:
                hc = I32(1)
            tb0 = _v2(gTB, (eb + e0) * 2).load()
            t0v = tb0[0]
            b0v = tb0[1]
            sb = F32(0.0)
            st = F32(0.0)
            rb = (I64(z) * CAPE + e0) * HD * 2
            hstr = I64(2)
            if HM != 0:
                rb = (I64(z) * HD * CAPE + e0) * 2
                hstr = I64(CAPE) * 2
            for hh in cutlass.range(HD, unroll=4):
                rec = _v2(gA1, rb + I64(hh) * hstr).load()
                c2 = rec[0]
                ref = t0v * c2 + b0v
                if hc != 0:
                    ref = c2 + lbv
                w = rec[1] * cute.exp2(tv * c2 + bv - ref, fastmath=True)
                sb = sb + w
                st = st + w * c2
            _gst(gdeb, eb + e, sb)
            _gst(gdet, eb + e, st)


@cute.kernel
def _kpost(
    gWlb,
    gCnt,
    gdlb,
    gdet,
    gdeb,
    gOff,
    gPair,
    gPst,
    gT,
    gB,
    gA1,
    gLb,
    gTB,
    gKV,
    gdK,
    gdV,
    gWdq,
    gdQ,
    HD: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    N: I32,
    S: I32,
    TCB: I32,
    NP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    KVOFF: I64,
    NRED: I32,
    NENT: I32,
    NKV: I32,
    KSQ: I32,
    NDQB: I32,
    NLP: I32,
    NPAD: I32,
    HM: I32,
    NBLK: I32,
    NSPLIT: I32,
    ESP: cutlass.Constexpr = ESPL,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    z = by
    if bx < NRED:
        nnz = _gld(gCnt, I64(z) * 3)
        nent = _gld(gCnt, I64(z) * 3 + 1)
        tot4 = CAPT * 1024
        racc = cute.make_rmem_tensor(cute.make_layout(4), F32)
        lb4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
        for idx4 in cutlass.range(bx * 256 + tid, tot4, NRED * 256):
            t = idx4 // 1024
            e = (idx4 - t * 1024) * 4
            ob = I64(z) * CAPT * 4096 + I64(t) * 4096 + _dlbpos(idx4 - t * 1024)
            racc.fill(0.0)
            if t < nnz:
                for u in cutlass.range_constexpr(4):
                    lb4[u] = _gld(gLb, ob + _DLBOFF[u])
                if (
                    cutlass.max(cutlass.max(lb4[0], lb4[1]), cutlass.max(lb4[2], lb4[3]))
                    > EMPTY_THR
                ):
                    wt = (I64(z) * CAPT + t) * HD
                    for k in cutlass.range(HD, unroll=4):
                        racc.store(racc.load() + _v4(gWlb, (wt + k) * 4096 + e).load())
                    for u in cutlass.range_constexpr(4):
                        if lb4[u] <= EMPTY_THR:
                            racc[u] = F32(0.0)
            for u in cutlass.range_constexpr(4):
                _gst(gdlb, ob + _DLBOFF[u], racc[u])
        if CAPE % 4 == 0:
            e4 = ((nent + 3) // 4) * 4
            for idx in cutlass.range(nent + bx * 256 + tid, cutlass.min(e4, CAPE), NRED * 256):
                off = I64(z) * CAPE + idx
                _gst(gdet, off, F32(0.0))
                _gst(gdeb, off, F32(0.0))
            racc.fill(0.0)
            for g4 in cutlass.range(e4 // 4 + bx * 256 + tid, CAPE // 4, NRED * 256):
                off = I64(z) * CAPE + I64(g4) * 4
                _v4(gdet, off).store(racc.load())
                _v4(gdeb, off).store(racc.load())
        else:
            for idx in cutlass.range(nent + bx * 256 + tid, CAPE, NRED * 256):
                off = I64(z) * CAPE + idx
                _gst(gdet, off, F32(0.0))
                _gst(gdeb, off, F32(0.0))
    elif bx < NRED + NENT:
        b2 = bx - NRED
        t = b2 // ESP
        es_ = b2 - t * ESP
        nnz = _gld(gCnt, I64(z) * 3)
        if t < nnz:
            eb = I64(z) * CAPE
            e_s = _gld(gOff, I64(z) * CAPT1 + t)
            e_e = _gld(gOff, I64(z) * CAPT1 + t + 1)
            pbase = (I64(z) * CAPT + t) * PSTW
            for ent in cutlass.range(e_s + es_ * 256 + tid, e_e, 256 * ESP):
                pe = _gld(gPair, eb + ent)
                e0 = e_s + (_gld(gPst, pbase + pe) & 0xFFFFF)
                tbe = _v2(gTB, (eb + ent) * 2).load()
                tv = tbe[0]
                bv = tbe[1]
                lbv = _gld(gLb, (I64(z) * CAPT + t) * 4096 + pe)
                hc = I32(0)
                if lbv > EMPTY_THR:
                    hc = I32(1)
                tb0 = _v2(gTB, (eb + e0) * 2).load()
                t0v = tb0[0]
                b0v = tb0[1]
                sb = F32(0.0)
                st = F32(0.0)
                rb = (I64(z) * CAPE + e0) * HD * 2
                hstr = I64(2)
                if HM != 0:
                    rb = (I64(z) * HD * CAPE + e0) * 2
                    hstr = I64(CAPE) * 2
                for hh in cutlass.range(HD, unroll=4):
                    rec = _v2(gA1, rb + I64(hh) * hstr).load()
                    c2 = rec[0]
                    ref = t0v * c2 + b0v
                    if hc != 0:
                        ref = c2 + lbv
                    w = rec[1] * cute.exp2(tv * c2 + bv - ref, fastmath=True)
                    sb = sb + w
                    st = st + w * c2
                _gst(gdeb, eb + ent, sb)
                _gst(gdet, eb + ent, st)
    elif bx >= NRED + NENT + NKV * HD:
        b4 = bx - NRED - NENT - NKV * HD
        hh = b4 // NDQB
        idx = (b4 - hh * NDQB) * 256 + tid
        ln = z // NP
        p = z - ln * NP
        j = idx // 32
        d4 = (idx - j * 32) * 4
        if j < N:
            aq = cute.make_rmem_tensor(cute.make_layout(4), F32)
            aq.fill(0.0)
            for s in cutlass.range(KSQ):
                o = ((I64(s) * NLP + z) * HD + hh) * NPAD * 128 + I64(j) * 128 + d4
                aq.store(aq.load() + _v4(gWdq, o).load())
            off = I64(ln) * sql + I64(p) * sqp + I64(hh) * sqh + I64(j) * sqr + d4
            _v4(gdQ, off).store(aq.load())
    else:
        b3 = bx - NRED - NENT
        hh = b3 // NKV
        idx = (b3 - hh * NKV) * 256 + tid
        ln = z // NP
        p = z - ln * NP
        j = idx // 32
        d4 = (idx - j * 32) * 4
        if j < N and hh * TCB + j // 64 >= NBLK - NSPLIT:
            av = cute.make_rmem_tensor(cute.make_layout(4), F32)
            ak = cute.make_rmem_tensor(cute.make_layout(4), F32)
            av.fill(0.0)
            ak.fill(0.0)
            for s in cutlass.range(S):
                o = (((I64(z) * HD + hh) * S + s) * TCB * 64 + j) * 128 + d4
                av.store(av.load() + _v4(gKV, o).load())
                ak.store(ak.load() + _v4(gKV, KVOFF + o).load())
            off = I64(ln) * sql + I64(p) * sqp + I64(hh) * sqh + I64(j) * sqr + d4
            _v4(gdV, off).store(av.load())
            _v4(gdK, off).store(ak.load())


@cute.jit
def _launch_post(
    gWlb,
    gCnt,
    gdlb,
    gdet,
    gdeb,
    gOff,
    gPair,
    gPst,
    gT,
    gB,
    gA1,
    gLb,
    gTB,
    gKV,
    gdK,
    gdV,
    gWdq,
    gdQ,
    HD: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    N: I32,
    S: I32,
    TCB: I32,
    NP: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    KVOFF: I64,
    NRED: I32,
    NENT: I32,
    NKV: I32,
    NLP: I32,
    KSQ: I32,
    NDQB: I32,
    NPAD: I32,
    HM: I32,
    NBLK: I32,
    NSPLIT: I32,
    stream: cuda.CUstream,
    ESP: cutlass.Constexpr = ESPL,
):
    _kpost(
        gWlb,
        gCnt,
        gdlb,
        gdet,
        gdeb,
        gOff,
        gPair,
        gPst,
        gT,
        gB,
        gA1,
        gLb,
        gTB,
        gKV,
        gdK,
        gdV,
        gWdq,
        gdQ,
        HD,
        CAPT,
        CAPT1,
        CAPE,
        N,
        S,
        TCB,
        NP,
        sql,
        sqp,
        sqh,
        sqr,
        KVOFF,
        NRED,
        NENT,
        NKV,
        KSQ,
        NDQB,
        NLP,
        NPAD,
        HM,
        NBLK,
        NSPLIT,
        ESP,
    ).launch(
        grid=[NRED + NENT + NKV * HD + NDQB * HD, NLP, 1],
        block=[256, 1, 1],
        stream=stream,
        preferred_smem_carveout=0,
    )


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
    gRp,
    gCols,
    gT,
    gB,
    gA1,
    gA2,
    gC2,
    gTB,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    NPAD: I32,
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
    NC: I32,
    T1: I32,
    scale: F32,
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
        gRp,
        gCols,
        gT,
        gB,
        gA1,
        gA2,
        gC2,
        gTB,
        N,
        NP,
        HD,
        NLP,
        NPAD,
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
        NB,
        NC,
        T1,
        scale,
    ).launch(grid=[NA + NB + NC, 1, 1], block=[512, 1, 1], stream=stream, preferred_smem_carveout=0)


@cute.jit
def _launch_ent(
    gOff,
    gPair,
    gCnt,
    gPst,
    gT,
    gB,
    gA1,
    gA2,
    gC2,
    gLb,
    gTB,
    gdet,
    gdeb,
    z0: I32,
    nz: I32,
    HD: I32,
    CAPT: I32,
    CAPT1: I32,
    CAPE: I32,
    HM: I32,
    stream: cuda.CUstream,
):
    _kent(
        gOff,
        gPair,
        gCnt,
        gPst,
        gT,
        gB,
        gA1,
        gA2,
        gC2,
        gLb,
        gTB,
        gdet,
        gdeb,
        z0,
        HD,
        CAPT,
        CAPT1,
        CAPE,
        HM,
    ).launch(grid=[CAPT * ESPL, nz, 1], block=[256, 1, 1], stream=stream, preferred_smem_carveout=0)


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
    NPAD: I32,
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
        N,
        NP,
        HD,
        NLP,
        NPAD,
        sql,
        sqp,
        sqh,
        sqr,
        sol,
        sop,
        sor,
    ).launch(grid=[NPAD // 4, HD, NLP], block=[128, 1, 1], stream=stream)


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
    gA1,
    gA2,
    gC2,
    gKV,
    gTB,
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
    NPAD: I32,
    TCB: I32,
    KVOFF: I64,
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
    NBLK: I32,
    NSPLIT: I32,
    NCTA: I32,
    stream: cuda.CUstream,
    S: cutlass.Constexpr,
    HM: cutlass.Constexpr,
    RED: cutlass.Constexpr,
):
    _kcolw(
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
        gT,
        gB,
        gA1,
        gA2,
        gC2,
        gdK,
        gdV,
        gWdx32,
        gWlb,
        gKV,
        gTB,
        N,
        T,
        NP,
        HD,
        h0,
        hg,
        z0,
        NLP,
        NPAD,
        S,
        KVOFF,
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
        HM,
        NBLK,
        NSPLIT,
        TCB,
    ).launch(grid=[NCTA, 1, nz], block=[256, 1, 1], stream=stream, min_blocks_per_mp=1)
    if cutlass.const_expr(RED):
        _kred(gWlb, gA1, gA2, gCnt, gdlb, gdet, gdeb, gLb, hg, z0, CAPT, CAPE, first).launch(
            grid=[nred, nz, 1], block=[256, 1, 1], stream=stream, preferred_smem_carveout=0
        )


@cute.jit
def _launch_kv(
    gKV,
    gdK,
    gdV,
    N: I32,
    S: I32,
    TCB: I32,
    NP: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    nz: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    KVOFF: I64,
    stream: cuda.CUstream,
):
    _kkv(gKV, gdK, gdV, N, S, TCB, NP, h0, hg, z0, sql, sqp, sqh, sqr, KVOFF).launch(
        grid=[(N * 32 + 255) // 256, hg, nz],
        block=[256, 1, 1],
        stream=stream,
        preferred_smem_carveout=0,
    )


@cute.jit
def _launch_dq(
    pK,
    gdQ,
    gRp,
    gCols,
    gWdx16,
    N: I32,
    T: I32,
    NP: I32,
    HD: I32,
    h0: I32,
    hg: I32,
    z0: I32,
    nz: I32,
    NLP: I32,
    NPAD: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    T1: I32,
    CAPT: I32,
    stream: cuda.CUstream,
    DQS: cutlass.Constexpr,
):
    _kdq(
        pK,
        gdQ,
        gRp,
        gCols,
        gWdx16,
        N,
        NP,
        HD,
        h0,
        hg,
        z0,
        NLP,
        NPAD,
        sql,
        sqp,
        sqh,
        sqr,
        T1,
        CAPT,
        DQS,
    ).launch(grid=[T * (128 // DQS), hg, nz], block=[128, 1, 1], stream=stream)


@cute.kernel
def _kdqg(
    pK,
    gdQ,
    gWdq,
    gRp,
    gCols,
    gWdx,
    N: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    NPAD: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    T1: I32,
    CAPT: I32,
    KS: I32,
):
    """dQ on sm90 WGMMA: CTA = (row tile, head, split of the row tile's kept column tiles); warpgroup w owns rows w*64 .. w*64+63 over the full head dim (m64n128, A = dX from the dX^T planes and B = K, both MN-major in smem), six_term in one accumulator in ascending column-tile order; 3-stage cp.async ring."""
    tid, _, _ = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    wg = cute.arch.make_warp_uniform(tid // 128)
    wtid = tid % 128
    a = bx // KS
    ks = bx - a * KS
    h = by
    z = bz
    ln = z // NP
    p = z - ln * NP

    sA_l = _smem_layout(32, 64, 2 * 3 * DQG_ST)
    sB_l = _smem_layout(32, 128, 3 * DQG_ST)
    smem = cutils.SmemAllocator()
    sA = smem.allocate_tensor(BF16, sA_l.outer, byte_alignment=1024, swizzle=sA_l.inner)
    sB = smem.allocate_tensor(BF16, sB_l.outer, byte_alignment=1024, swizzle=sB_l.inner)

    qbase = I64(ln) * sql + I64(p) * sqp + I64(h) * sqh
    rbase = I64(z) * T1
    cbase = I64(z) * CAPT
    prow = (I64(z) * HD + h) * NPAD
    pstr = I64(NLP) * HD * NPAD * 128

    atom_cp = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
    )
    cpA = cute.make_tiled_copy_tv(
        atom_cp, cute.make_layout((32, 8), stride=(8, 1)), cute.make_layout((1, 8))
    )
    cpB = cute.make_tiled_copy_tv(
        atom_cp, cute.make_layout((16, 16), stride=(16, 1)), cute.make_layout((1, 8))
    )
    thrA = cpA.get_slice(tid)
    thrB = cpB.get_slice(tid)
    tAs = thrA.partition_D(sA)
    tBs = thrB.partition_D(sB)

    mma_q = sm90h.make_trivial_tiled_mma(
        BF16,
        BF16,
        warpgroup.OperandMajorMode.MN,
        warpgroup.OperandMajorMode.MN,
        F32,
        (1, 1, 1),
        (64, 128),
    )
    thr_q = mma_q.get_slice(wtid)
    tArA = thr_q.make_fragment_A(thr_q.partition_A(_tview(sA)))
    tBrB = thr_q.make_fragment_B(thr_q.partition_B(_tview(sB)))
    acc = cute.make_rmem_tensor(mma_q.partition_shape_C((64, 128)), F32)
    acc.fill(0.0)

    t0 = _gld(gRp, rbase + a)
    t1 = _gld(gRp, rbase + a + 1)
    cnt = t1 - t0
    ta = t0 + (cnt * ks) // KS
    tb = t0 + (cnt * (ks + 1)) // KS
    for s0 in cutlass.range_constexpr(DQG_PD):
        if ta + s0 < tb:
            tt = ta + s0
            bcol = _gld(gCols, cbase + tt)
            wt = ((I64(z) * CAPT + tt) * HD + h) * 4096 * 3
            for pl in cutlass.range_constexpr(3):
                for hw in cutlass.range_constexpr(2):
                    ga = cute.make_tensor(
                        _gp16x(gWdx, wt + pl * 4096 + hw * 64),
                        cute.make_layout((32, 64), stride=(128, 1)),
                    )
                    cute.copy(
                        cpA,
                        thrA.partition_S(ga),
                        tAs[None, None, None, (hw * DQG_ST + s0) * 3 + pl],
                    )
                gb = cute.make_tensor(
                    _gp16(pK, I64(pl) * pstr + (prow + bcol * 32) * 128),
                    cute.make_layout((32, 128), stride=(128, 1)),
                )
                cute.copy(cpB, thrB.partition_S(gb), tBs[None, None, None, s0 * 3 + pl])
        cute.arch.cp_async_commit_group()

    atm = cute.make_mma_atom(mma_q.op)
    atm.set(warpgroup.Field.ACCUMULATE, True)
    for t in cutlass.range(ta, tb):
        cur = (t - ta) % DQG_ST
        tn = t + DQG_PD
        if tn < tb:
            nst = (tn - ta) % DQG_ST
            bcol = _gld(gCols, cbase + tn)
            wt = ((I64(z) * CAPT + tn) * HD + h) * 4096 * 3
            for pl in cutlass.range_constexpr(3):
                for hw in cutlass.range_constexpr(2):
                    ga = cute.make_tensor(
                        _gp16x(gWdx, wt + pl * 4096 + hw * 64),
                        cute.make_layout((32, 64), stride=(128, 1)),
                    )
                    cute.copy(
                        cpA,
                        thrA.partition_S(ga),
                        tAs[None, None, None, (hw * DQG_ST + nst) * 3 + pl],
                    )
                gb = cute.make_tensor(
                    _gp16(pK, I64(pl) * pstr + (prow + bcol * 32) * 128),
                    cute.make_layout((32, 128), stride=(128, 1)),
                )
                cute.copy(cpB, thrB.partition_S(gb), tBs[None, None, None, nst * 3 + pl])
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(DQG_PD)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        warpgroup.fence()
        for pr in cutlass.range_constexpr(6):
            pa, pb = _PAIRS[pr]
            for kk in cutlass.range_constexpr(2):
                cute.gemm(
                    atm,
                    acc,
                    tArA[None, None, kk, (wg * DQG_ST + cur) * 3 + pa],
                    tBrB[None, None, kk, cur * 3 + pb],
                    acc,
                )
        warpgroup.commit_group()
        warpgroup.wait_group(DQG_ST - 1 - DQG_PD)
        cute.arch.barrier()
    warpgroup.wait_group(0)
    cute.arch.cp_async_wait_group(0)

    cC = thr_q.partition_C(cute.make_identity_tensor((64, 128)))
    wbase = ((I64(ks) * NLP + z) * HD + h) * NPAD * 128
    q2 = cute.make_rmem_tensor(cute.make_layout(2), F32)
    for jj in cutlass.range_constexpr(cute.size(acc) // 2):
        m, d = cC[2 * jj]
        i = a * 128 + _dxrow(wg * 64 + m)
        q2[0] = acc[2 * jj]
        q2[1] = acc[2 * jj + 1]
        if i < N:
            if KS == 1:
                _v2(gdQ, qbase + I64(i) * sqr + d).store(q2.load())
            else:
                _v2(gWdq, wbase + I64(i) * 128 + d).store(q2.load())


@cute.jit
def _launch_dqg(
    pK,
    gdQ,
    gWdq,
    gRp,
    gCols,
    gWdx16,
    N: I32,
    T: I32,
    NP: I32,
    HD: I32,
    NLP: I32,
    NPAD: I32,
    sql: I64,
    sqp: I64,
    sqh: I64,
    sqr: I64,
    T1: I32,
    CAPT: I32,
    KS: I32,
    stream: cuda.CUstream,
):
    _kdqg(
        pK, gdQ, gWdq, gRp, gCols, gWdx16, N, NP, HD, NLP, NPAD, sql, sqp, sqh, sqr, T1, CAPT, KS
    ).launch(grid=[T * KS, HD, NLP], block=[256, 1, 1], stream=stream, min_blocks_per_mp=1)


_cache = {}
_ARENA = {}
_retired = []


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
        buf = torch.empty(1 << max(int(numel) - 1, 0).bit_length(), dtype=dtype, device=dev)
        _ARENA[k] = buf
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
    npad = t_rows * 128
    tcb = (n + 63) // 64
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

    per_zh = capt * 4096 * 10
    nz = nlp
    hg = hd
    lim = (1 << 31) - 1

    def fits(nz_, hg_, strict):
        return (
            nz_ * hg_ * per_zh <= WS_BUDGET
            and nz_ * capt * hg_ * (12288 if strict else 6144) <= lim
        )

    if not (n > 160 and fits(nz, hg, False)):
        while hg > 1 and not fits(nz, hg, True):
            hg = (hg + 1) // 2
        while nz > 1 and not fits(nz, hg, True):
            nz = (nz + 1) // 2
        if not fits(nz, hg, True):
            raise ValueError("table capacity too large for the workspace")
    if nlp * capt * PSTW > lim or nlp * hd * cape * 4 > lim:
        raise ValueError("table capacity too large for the workspace")
    wgdq = n > 160 and nz == nlp and hg == hd

    wdx = _ws("wdx", nz * capt * hg * 6144, torch.int32, dev)
    wlb = _ws("wlb", nz * capt * hg * 4096, torch.float32, dev)
    wa1 = _ws("wa1", nlp * cape * hd * 2, torch.float32, dev)
    wa2 = _ws("wa2", 1, torch.float32, dev)
    wc2 = _ws("wc2", 1, torch.float32, dev)
    wpst = _ws("wpst", nlp * capt * PSTW, torch.int32, dev)
    wtb = _ws("wtb", nlp * cape * 2, torch.float32, dev)
    dws = _ws("dws", nlp * hd * n, torch.float32, dev)
    npl = nlp * hd * npad * 64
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
        ca1,
        ca2,
        cc2,
        co,
        cpst,
        ctb,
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
            wa1,
            wa2,
            wc2,
            o,
            wpst,
            wtb,
        )
    )
    cwdx16 = cwdx32 if wgdq else _cv(wdx.view(torch.bfloat16))
    pl32 = [_cv(x) for x in planes]
    pl16 = [_cv(x.view(torch.bfloat16)) for x in planes]

    rb = npad // 32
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
        crp,
        ccols,
        cet,
        ceb,
        ca1,
        ca2,
        cc2,
        ctb,
        n,
        np_,
        hd,
        nlp,
        npad,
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
        264,
        t1,
        float(scale),
        stream,
    )
    if "prepall" not in _cache:
        _cache["prepall"] = cute.compile(_launch_prepall, *margs)
    _cache["prepall"](*margs)
    nred = 264
    hm = 1
    for z0 in range(0, nlp, nz):
        nzc = min(nz, nlp - z0)
        for h0 in range(0, hd, hg):
            hgc = min(hg, hd - h0)
            nsm = _cache.get("nsm")
            if nsm is None:
                nsm = torch.cuda.get_device_properties(dev).multi_processor_count
                _cache["nsm"] = nsm
            base = tcb * hgc * nzc
            nch = 4 * t_rows
            single_ = nz == nlp and hg == hd
            nblk = tcb * hgc
            if single_:
                nun_tot = (base // nsm) * nsm
                rem = base - nun_tot
                nsp, nsplit, best = 1, 0, float(-(-base // nsm) * nch)
                for cand in range(2, 9):
                    cps = 2 * (-(-(-(-nch // cand)) // 2))
                    if cps >= nch or cps < 8:
                        continue
                    nsc = -(-nch // cps)
                    t_uni = -(-base * nsc // nsm) * cps
                    t_non = (nun_tot // nsm) * nch + (-(-rem * nsc // nsm) * cps if rem > 0 else 0)
                    if t_non < best * 0.999:
                        nsp, nsplit, best = cand, -(-rem // nzc), t_non
                    if t_uni < best * 0.999:
                        nsp, nsplit, best = cand, nblk, t_uni
            else:
                nsp = 1
                best = float(-(-base // nsm))
                for cand in (2, 3, 4):
                    if (4 * t_rows) // (2 * cand) >= 1:
                        cost = -(-base * cand // nsm) / cand
                        if cost <= 0.9 * best:
                            nsp, best = cand, cost
                nsplit = nblk if nsp > 1 else 0
            kvoff = nzc * hgc * nsp * tcb * 8192
            ckv = _cv(_ws("kv", 2 * kvoff if nsp > 1 else 4, torch.float32, dev))
            ncta = nblk - nsplit + nsp * nsplit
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
                cwdx32,
                cwlb,
                ca1,
                ca2,
                cc2,
                ckv,
                ctb,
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
                npad,
                tcb,
                kvoff,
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
                nblk,
                nsplit,
                ncta,
                stream,
            )
            dqs = 32
            if t_rows * 4 * hgc * nzc <= 66:
                dqs = 16
            elif t_rows * 2 * hgc * nzc >= 132:
                dqs = 64
            single = nz == nlp and hg == hd
            pkey = ("pass", not single, nsp, hm)
            if pkey not in _cache:
                _cache[pkey] = cute.compile(_launch_pass, *args, nsp, hm, not single)
            _cache[pkey](*args)
            if nsp > 1 and not single:
                kargs = (
                    ckv,
                    cdk,
                    cdv,
                    n,
                    nsp,
                    tcb,
                    np_,
                    h0,
                    hgc,
                    z0,
                    nzc,
                    sql,
                    sqp,
                    sqh,
                    sqr,
                    kvoff,
                    stream,
                )
                if "kv" not in _cache:
                    _cache["kv"] = cute.compile(_launch_kv, *kargs)
                _cache["kv"](*kargs)
            ksq = 1
            cwdq = _cv(_ws("wdq", 4, torch.float32, dev))
            if single and n > 160:
                base_q = t_rows * hd * nlp
                if base_q < 96:
                    ksq = max(1, min(4, tc, -(-128 // base_q)))
                cwdq = _cv(
                    _ws("wdq", ksq * nlp * hd * npad * 128 if ksq > 1 else 4, torch.float32, dev)
                )
                kq = (
                    pl16[1],
                    cdq,
                    cwdq,
                    crp,
                    ccols,
                    cwdx32,
                    n,
                    t_rows,
                    np_,
                    hd,
                    nlp,
                    npad,
                    sql,
                    sqp,
                    sqh,
                    sqr,
                    t1,
                    capt,
                    ksq,
                    stream,
                )
                if "dqg" not in _cache:
                    _cache["dqg"] = cute.compile(_launch_dqg, *kq)
                _cache["dqg"](*kq)
            else:
                qargs = (
                    pl16[1],
                    cdq,
                    crp,
                    ccols,
                    cwdx16,
                    n,
                    t_rows,
                    np_,
                    hd,
                    h0,
                    hgc,
                    z0,
                    nzc,
                    nlp,
                    npad,
                    sql,
                    sqp,
                    sqh,
                    sqr,
                    t1,
                    capt,
                    stream,
                )
                key = ("dq", dqs)
                if key not in _cache:
                    _cache[key] = cute.compile(_launch_dq, *qargs, dqs)
                _cache[key](*qargs)
        if nz == nlp and hg == hd:
            nkv = (n * 32 + 255) // 256 if nsp > 1 else 0
            ndqb = (n * 32 + 255) // 256 if ksq > 1 else 0
            esp = 32 if n <= 160 else ESPL
            pargs = (
                cwlb,
                ccnt,
                cdlb,
                cdet,
                cdeb,
                coff,
                cpair,
                cpst,
                cet,
                ceb,
                ca1,
                clb,
                ctb,
                ckv,
                cdk,
                cdv,
                cwdq,
                cdq,
                hd,
                capt,
                capt + 1,
                cape,
                n,
                nsp,
                tcb,
                np_,
                sql,
                sqp,
                sqh,
                sqr,
                kvoff,
                nred,
                capt * esp,
                nkv,
                nlp,
                ksq,
                ndqb,
                npad,
                hm,
                nblk,
                nsplit,
                stream,
            )
            pk = ("post", esp)
            if pk not in _cache:
                _cache[pk] = cute.compile(_launch_post, *pargs, esp)
            _cache[pk](*pargs)
        else:
            eargs = (
                coff,
                cpair,
                ccnt,
                cpst,
                cet,
                ceb,
                ca1,
                ca2,
                cc2,
                clb,
                ctb,
                cdet,
                cdeb,
                z0,
                nzc,
                hd,
                capt,
                capt + 1,
                cape,
                hm,
                stream,
            )
            if "ent" not in _cache:
                _cache["ent"] = cute.compile(_launch_ent, *eargs)
            _cache["ent"](*eargs)
