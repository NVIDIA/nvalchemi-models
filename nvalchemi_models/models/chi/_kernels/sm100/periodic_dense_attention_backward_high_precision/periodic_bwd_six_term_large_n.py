# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused periodic dense-head attention BACKWARD over contract-v3 tile tables, N >= 2048 (CuTe DSL, tcgen05 six_term)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims
from cutlass.utils import SmemAllocator

F32 = cutlass.Float32
I32 = cutlass.Int32
I64 = cutlass.Int64
U32 = cutlass.Uint32
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
EMPTY = -1e30
HDS = (4, 8, 12)
DH = 128
TPAD = 68


@cute.jit
def _tile_row(rowptr, lp, t, tr_n):
    """row tile a with rowptr[a] <= t < rowptr[a + 1]."""
    lo = I32(0)
    hi = tr_n
    while lo < hi:
        mid = (lo + hi) // 2
        le = rowptr[lp, mid + 1] <= t
        lo = mid + 1 if le else lo
        hi = hi if le else mid
    return lo


PCS = 4100


@cute.kernel
def _kde(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    o: cute.Tensor,
    do_: cute.Tensor,
    dws: cute.Tensor,
    off: cute.Tensor,
    pair: cute.Tensor,
    cnt: cute.Tensor,
    pcs: cute.Tensor,
    xp: cute.Tensor,
    xpr: cute.Tensor,
    dlb: cute.Tensor,
    nkd: I32,
    capt: I32,
    nplane: I32,
    HD: cutlass.Constexpr,
):
    """blocks [0, nkd): D = rowsum(dO * O) (one warp per (row, head)); blocks [nkd, nkd + CAPT): kept tile t = bx - nkd < nnz with band entries: pair CSR pcs[p] = (first entry with pair >= p) - e0, p in [0, 4096] (entries of a tile are sorted by pair); t >= nnz: dlb[t] = 0; blocks beyond: bf16 hi / mid / lo planes of Q, dO, K, V (8 rows of one (matrix, head))."""
    tid, _, _ = cute.arch.thread_idx()
    bx, lp, _ = cute.arch.block_idx()
    sm = SmemAllocator()
    scs = sm.allocate_tensor(I32, cute.make_layout(PCS), 16)
    scn = sm.allocate_tensor(I32, cute.make_layout(256), 16)
    if bx < nkd:
        n = o.shape[1]
        warp = tid // 32
        lane = tid % 32
        p = bx * 8 + warp
        if p < n * HD:
            i = p // HD
            h = p - i * HD
            acc = F32(0.0)
            for j in cutlass.range_constexpr(4):
                acc = acc + o[lp, i, h, lane + 32 * j] * do_[lp, i, h, lane + 32 * j]
            acc = cute.arch.warp_reduction_sum(acc)
            if lane == 0:
                dws[lp, h, i] = acc
    elif bx >= nkd + capt:
        n = o.shape[1]
        lpn = o.shape[0]
        rpad = (n + 127) // 128 * 128
        rg = rpad // 8
        b = bx - nkd - capt
        gq = b % rg
        rest = b // rg
        h = rest % HD
        mat = rest // HD
        row = gq * 8 + tid // 32
        d0 = tid % 32 * 4
        f4 = cute.make_rmem_tensor((4,), F32)
        fo4 = cute.make_rmem_tensor((4,), F32)
        h4 = cute.make_rmem_tensor((4,), BF16)
        m4 = cute.make_rmem_tensor((4,), BF16)
        l4 = cute.make_rmem_tensor((4,), BF16)
        f4.fill(0.0)
        fo4.fill(0.0)
        if row < n:
            if mat == 0:
                _ld4((q.iterator + cute.crd2idx((lp, h, row, d0), q.layout)).toint(), f4)
            elif mat == 1:
                _ld4((do_.iterator + cute.crd2idx((lp, row, h, d0), do_.layout)).toint(), f4)
                _ld4((o.iterator + cute.crd2idx((lp, row, h, d0), o.layout)).toint(), fo4)
            elif mat == 2:
                _ld4((k.iterator + cute.crd2idx((lp, h, row, d0), k.layout)).toint(), f4)
            else:
                _ld4((v.iterator + cute.crd2idx((lp, h, row, d0), v.layout)).toint(), f4)
        if mat == 1:
            dacc = F32(0.0)
            for u in cutlass.range_constexpr(4):
                dacc = dacc + f4[u] * fo4[u]
            dacc = cute.arch.warp_reduction_sum(dacc)
            if tid % 32 == 0:
                if row < n:
                    dws[lp, h, row] = dacc
        _split3(f4, h4, m4, l4)
        pidx = (mat * 3 * lpn + lp) * HD + h
        pst_ = lpn * HD
        xo = _xoff(pidx, d0, row, rpad)
        _stg4((xp.iterator + xo).toint(), h4)
        _stg4((xp.iterator + (xo + pst_ * 128 * rpad)).toint(), m4)
        _stg4((xp.iterator + (xo + 2 * pst_ * 128 * rpad)).toint(), l4)
        if row < n and mat < 3:
            _stg4((xpr.iterator + cute.crd2idx((pidx, row, d0), xpr.layout)).toint(), h4)
            _stg4((xpr.iterator + cute.crd2idx((pidx + pst_, row, d0), xpr.layout)).toint(), m4)
            _stg4((xpr.iterator + cute.crd2idx((pidx + 2 * pst_, row, d0), xpr.layout)).toint(), l4)
    else:
        t = bx - nkd
        nnz = cnt[lp, 0]
        if t >= nnz:
            z4 = cute.make_rmem_tensor((4,), F32)
            z4.fill(0.0)
            dlt = dlb.iterator + cute.crd2idx((lp, t, 0), dlb.layout)
            for kq in cutlass.range_constexpr(4):
                _stf4((dlt + 4 * (tid + 256 * kq)).toint(), z4)
        else:
            e0 = off[lp, t].to(I32)
            e1 = off[lp, t + 1].to(I32)
            ne = e1 - e0
            if ne > 0:
                for j in cutlass.range(tid, PCS, 256, unroll=4):
                    scs[j] = ne
                cute.arch.barrier()
                for e in cutlass.range(e0 + tid, e1, 256, unroll=1):
                    p = pair[lp, e]
                    first = e == e0
                    if e > e0:
                        first = pair[lp, e - 1] != p
                    if first:
                        scs[p] = e - e0
                cute.arch.barrier()
                loc = cute.make_rmem_tensor((16,), I32)
                m = ne
                for i in cutlass.range_constexpr(16):
                    sv = scs[16 * tid + 15 - i]
                    m = sv if sv < m else m
                    loc[15 - i] = m
                scn[tid] = m
                cute.arch.barrier()
                for sh in cutlass.range_constexpr(8):
                    d = 1 << sh
                    vv = ne
                    if tid + d < 256:
                        vv = scn[tid + d]
                    cute.arch.barrier()
                    cur = scn[tid]
                    scn[tid] = vv if vv < cur else cur
                    cute.arch.barrier()
                carry = ne
                if tid < 255:
                    carry = scn[tid + 1]
                for i in cutlass.range_constexpr(16):
                    lv = loc[i]
                    scs[16 * tid + i] = lv if lv < carry else carry
                cute.arch.barrier()
                for j in cutlass.range(tid, PCS, 256, unroll=4):
                    pcs[lp, t, j] = scs[j]


@cute.jit
def _xoff(pidx, d, row, rpad):
    """element offset of (plane pidx, row, head dim d) in the pre-tiled planes: [plane][row >> 7][d >> 4][row & 127] [16] with the 16-element row segment XOR-swizzled by bit 2 of the row, i.e."""
    return (((pidx * (rpad >> 7) + (row >> 7)) * 8 + (d >> 4)) * 128 + (row & 127)) * 16 + (
        d & 15 ^ (row >> 2 & 1) << 3
    )


@cute.jit
def _find(cols: cute.Tensor, lp, lo, hi, b):
    """index of column tile b in cols[lp, lo:hi] (sorted ascending), -1 if absent."""
    lb = lo
    hh = hi
    while lb < hh:
        mid = (lb + hh) // 2
        lt = cols[lp, mid] < b
        lb = mid + 1 if lt else lb
        hh = hh if lt else mid
    res = I32(-1)
    if lb < hi:
        if cols[lp, lb] == b:
            res = lb
    return res


@cute.jit
def _cp4(dst, src):
    prims.cp_async_shared_global(dst, src, 4, _LCM.CA)


@cute.jit
def _cp16(dst, src):
    """16 B async copy; both addresses are 16 B aligned by construction (row starts are multiples of 128 floats)."""
    d16 = cute.make_ptr(F32, dst.toint(), cute.AddressSpace.smem, assumed_align=16)
    s16 = cute.make_ptr(F32, src.toint(), cute.AddressSpace.gmem, assumed_align=16)
    prims.cp_async_shared_global(d16, s16, 16, _LCM.CG)


BF16 = cutlass.BFloat16
OMM = cute.nvgpu.OperandMajorMode
PLB = 8192
NST = 2
PA = (0, 0, 1, 0, 1, 2)
PB = (0, 1, 0, 2, 1, 0)


@cute.jit
def _split3(f, h_t, m_t, l_t):
    """Split fp32 into truncated high/mid bf16 planes and a rounded low plane."""
    n = cute.size(f)
    tm = cute.make_rmem_tensor((n,), U32)
    rr = cute.make_rmem_tensor((n,), F32)
    fu = cute.recast_tensor(f, U32)
    tmf = cute.recast_tensor(tm, F32)
    ru = cute.recast_tensor(rr, U32)
    hu = cute.recast_tensor(h_t, U32)
    mu = cute.recast_tensor(m_t, U32)
    msk = U32(4294901760)
    for i in cutlass.range_constexpr(n):
        tm[i] = fu[i] & msk
    rr.store(f.load() - tmf.load())
    for i in cutlass.range_constexpr(n):
        tm[i] = ru[i] & msk
    l_t.store((rr.load() - tmf.load()).to(BF16))
    for j in cutlass.range_constexpr(n // 2):
        hu[j] = fu[2 * j] >> 16 | fu[2 * j + 1] & msk
        mu[j] = ru[2 * j] >> 16 | ru[2 * j + 1] & msk


@cute.jit
def _st4(addr, frag):
    cute.autovec_copy(
        frag,
        cute.make_tensor(
            cute.make_ptr(BF16, addr, cute.AddressSpace.smem, assumed_align=8), cute.make_layout(4)
        ),
    )


@cute.jit
def _stg4(gaddr, frag):
    cute.autovec_copy(
        frag,
        cute.make_tensor(
            cute.make_ptr(BF16, gaddr, cute.AddressSpace.gmem, assumed_align=8), cute.make_layout(4)
        ),
    )


@cute.jit
def _cp16b(dsta, srca):
    """16 B cp.async between raw byte addresses (smem destination, gmem source; both 16 B aligned)."""
    d16 = cute.make_ptr(F32, dsta, cute.AddressSpace.smem, assumed_align=16)
    s16 = cute.make_ptr(F32, srca, cute.AddressSpace.gmem, assumed_align=16)
    prims.cp_async_shared_global(d16, s16, 16, _LCM.CG)


@cute.jit
def _ld4(gaddr, f4):
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(F32, gaddr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(4)
        ),
        f4,
    )


@cute.jit
def _put(base, off, f4, h4, m4, l4):
    _split3(f4, h4, m4, l4)
    _st4(base + off, h4)
    _st4(base + (PLB + off), m4)
    _st4(base + (2 * PLB + off), l4)


SPAD = 33
ECAP = 4096
RAWB = 101376


@cute.jit
def _ldi4(gaddr, f4):
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(I32, gaddr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(4)
        ),
        f4,
    )


@cute.jit
def _stf4(gaddr, f4):
    cute.autovec_copy(
        f4,
        cute.make_tensor(
            cute.make_ptr(F32, gaddr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(4)
        ),
    )


@cute.jit
def _wide_half(
    hs,
    st,
    a,
    nt,
    contig,
    ctile,
    lq0,
    pst_,
    rpad,
    tma_atom_w,
    tWgW,
    tWsW,
    tma_atom_w4,
    tWgW4,
    tWsW4,
    bar,
    GT: cutlass.Constexpr,
):
    """TMA of half-step hs (K block hs // 2; even: Q / K, odd: dO / V) into stage st from the pre-tiled planes, in 4 KB boxes of 32 rows x 128 B for A (no swizzle: the planes already hold the SW32 smem image); B uses the same 4 KB box when four column tiles are consecutive and 128-row aligned, else one 1 KB box per tile."""
    jk = hs // 2
    wh = hs % 2
    nrb = rpad >> 7
    for pl in cutlass.range_constexpr(3):
        pidx = (wh * 3 + pl) * pst_ + lq0
        b0 = ((pidx * nrb + a) * 8 + jk) * 4
        cute.copy(tma_atom_w4, tWgW4[None, b0 // 4], tWsW4[None, st * 6 + pl], tma_bar_ptr=bar)
    if contig:
        for pl in cutlass.range_constexpr(3):
            pidx = ((2 + wh) * 3 + pl) * pst_ + lq0
            c_ = ctile[0]
            b0 = ((pidx * nrb + (c_ >> 2)) * 8 + jk) * 4
            cute.copy(
                tma_atom_w4, tWgW4[None, b0 // 4], tWsW4[None, st * 6 + 3 + pl], tma_bar_ptr=bar
            )
    else:
        for pl in cutlass.range_constexpr(3):
            pidx = ((2 + wh) * 3 + pl) * pst_ + lq0
            for g_ in cutlass.range_constexpr(GT):
                if g_ < nt:
                    c_ = ctile[g_]
                    cute.copy(
                        tma_atom_w,
                        tWgW[None, ((pidx * nrb + (c_ >> 2)) * 8 + jk) * 4 + (c_ & 3)],
                        tWsW[None, (st * 6 + 3 + pl) * 4 + g_],
                        tma_bar_ptr=bar,
                    )


NSTG = 4
NTHR5 = 576
NSIMT = 512
ECAPU = 4096


@cute.jit
def _unit(u, tr_n, nch, rowptr, GT: cutlass.Constexpr, NPART: cutlass.Constexpr):
    """work unit u = ((layer * TR + row tile) * nch + chunk) * NPART + head part."""
    part = u % NPART
    uu = u // NPART
    tpl = tr_n * nch
    lp = uu // tpl
    rem = uu - lp * tpl
    a = rem // nch
    ch = rem - a * nch
    t0 = rowptr[lp, a] + ch * GT
    nt = rowptr[lp, a + 1] - t0
    nt = nt if nt < GT else GT
    return (lp, a, t0, nt, part)


@cute.jit
def _pairs(
    CAP: cutlass.Constexpr,
    ENT: cutlass.Constexpr,
    rS,
    rP,
    slb,
    lbo,
    pct,
    has,
    scale,
    lse2,
    dd,
    vf,
    sacc,
    sb,
    e0,
    ue0,
    stg,
    sEt,
    sEb,
    et1,
    eb1,
    dentp,
    pwt,
    xwt,
    wg,
    rr,
):
    """8 pairs (row rr, columns 8 wg ..) of one tile and head (rS holds x = S scale): soft cap (CAP), core weight, dlb accumulation (smem, 16 B per quad), band entries (ENT) in entry order, P / dX stores (workspace tile layout [row >> 3][column group of 4][row & 7][4])."""
    p4 = cute.make_rmem_tensor((4,), F32)
    w4 = cute.make_rmem_tensor((4,), F32)
    q4 = cute.make_rmem_tensor((4,), F32)
    c24 = cute.make_rmem_tensor((4,), F32)
    gl4 = cute.make_rmem_tensor((4,), F32)
    d2 = cute.make_rmem_tensor((2,), F32)
    a4 = cute.make_rmem_tensor((2, 4), F32)
    rlb = cute.make_rmem_tensor((2, 4), F32)
    cs4 = cute.make_rmem_tensor((2, 4), I32)
    cs8 = I32(0)
    if cutlass.const_expr(ENT):
        for kq in cutlass.range_constexpr(2):
            for w in cutlass.range_constexpr(4):
                cs4[kq, w] = I32(0)
        if has:
            for kq in cutlass.range_constexpr(2):
                _ldi4((pct + 4 * kq).toint(), cs4[kq, None])
            cs8 = cute.make_tensor(pct, cute.make_layout(9))[8]
    for kq in cutlass.range_constexpr(2):
        _lds4(sacc.iterator + sb + kq * (NSIMT * 4), a4[kq, None])
        _lds4(slb.iterator + lbo + kq * (NSIMT * 4), rlb[kq, None])
    for kq in cutlass.range_constexpr(2):
        for w in cutlass.range_constexpr(4):
            j = 4 * kq + w
            x = rS[j]
            cv = x
            cp = F32(1.0)
            if cutlass.const_expr(CAP):
                ax = cute.math.abs(x)
                y = cute.arch.fmax(ax - 8.0, F32(0.0)) * 0.5
                em = cute.math.exp2(y * (-2.0 * LOG2E), fastmath=True)
                th = (1.0 - em) * cute.arch.rcp_approx(1.0 + em)
                capm = 8.0 + 2.0 * th
                capm = capm if x >= 0.0 else -capm
                cv = capm if ax > 8.0 else x
                cp = 1.0 - th * th if ax > 8.0 else F32(1.0)
            gg = rP[j] - dd
            c2 = cv * LOG2E
            uc = cute.math.exp2(c2 + rlb[kq, w] - lse2, fastmath=True)
            gv = gg * vf
            a4[kq, w] = a4[kq, w] + gv * uc * LN2
            p4[w] = uc * vf
            w4[w] = uc * vf
            if cutlass.const_expr(CAP):
                q4[w] = gv * cp * scale
            else:
                q4[w] = gv * scale
            c24[w] = c2
            gl4[w] = gg * LN2
        if cutlass.const_expr(ENT):
            for w in cutlass.range_constexpr(4):
                j = 4 * kq + w
                es = cs4[j // 4, j % 4]
                ee = cs8
                if cutlass.const_expr(j < 7):
                    ee = cs4[(j + 1) // 4, (j + 1) % 4]
                ps = p4[w]
                ws_ = w4[w]
                c2 = c24[w]
                gl = gl4[w]
                if stg:
                    for i in cutlass.range(e0 - ue0 + es, e0 - ue0 + ee, unroll=2):
                        te = sEt[i]
                        ue = cute.math.exp2(te * c2 + sEb[i] - lse2, fastmath=True)
                        ps = ps + ue
                        ws_ = ws_ + te * ue
                        db = gl * ue
                        d2[0] = db * c2
                        d2[1] = db
                        _stf2((dentp.iterator + 2 * i).toint(), d2)
                else:
                    for i in cutlass.range(e0 - ue0 + es, e0 - ue0 + ee, unroll=1):
                        te = et1[i]
                        ue = cute.math.exp2(te * c2 + eb1[i] - lse2, fastmath=True)
                        ps = ps + ue
                        ws_ = ws_ + te * ue
                        db = gl * ue
                        d2[0] = db * c2
                        d2[1] = db
                        _stf2((dentp.iterator + 2 * i).toint(), d2)
                p4[w] = ps
                w4[w] = ws_
        for w in cutlass.range_constexpr(4):
            w4[w] = q4[w] * w4[w]
        wo = (((rr >> 3) * 8 + wg * 2 + kq) * 8 + (rr & 7)) * 4
        _stf4((pwt + wo).toint(), p4)
        _stf4((xwt + wo).toint(), w4)
    for kq in cutlass.range_constexpr(2):
        _sts4(sacc.iterator + sb + kq * (NSIMT * 4), a4[kq, None])


@cute.jit
def _lds4(saddr, f4):
    cute.autovec_copy(cute.make_tensor(saddr.align(16), cute.make_layout(4)), f4)


@cute.jit
def _sts4(saddr, f4):
    cute.autovec_copy(f4, cute.make_tensor(saddr.align(16), cute.make_layout(4)))


@cute.jit
def _ldf2(gaddr, f2):
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(F32, gaddr, cute.AddressSpace.gmem, assumed_align=8), cute.make_layout(2)
        ),
        f2,
    )


@cute.jit
def _stf2(gaddr, f2):
    cute.autovec_copy(
        f2,
        cute.make_tensor(
            cute.make_ptr(F32, gaddr, cute.AddressSpace.gmem, assumed_align=8), cute.make_layout(2)
        ),
    )


@cute.kernel
def _ka5(
    lse: cute.Tensor,
    dws: cute.Tensor,
    rowptr: cute.Tensor,
    cols: cute.Tensor,
    lb: cute.Tensor,
    eoff: cute.Tensor,
    pcs: cute.Tensor,
    et: cute.Tensor,
    eb: cute.Tensor,
    pws: cute.Tensor,
    xws: cute.Tensor,
    dlb: cute.Tensor,
    dentp: cute.Tensor,
    scale: F32,
    nch: I32,
    nunits: I32,
    tma_atom_w: cute.CopyAtom,
    tma_w: cute.Tensor,
    tma_atom_w4: cute.CopyAtom,
    tma_w4: cute.Tensor,
    dlbp: cute.Tensor,
    GT: cutlass.Constexpr,
    HP: cutlass.Constexpr,
    HD: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lpn = lse.shape[0]
    n = lse.shape[2]
    capt = cols.shape[1]
    cape = et.shape[1]
    tr_n = (n + 127) // 128
    sm = SmemAllocator()
    raw = sm.allocate_tensor(BF16, cute.make_layout(NSTG * 12288), 1024)
    mbar = sm.allocate_tensor(cutlass.Int64, cute.make_layout(12), 16)
    thold = sm.allocate_tensor(I32, cute.make_layout(4), 16)
    sacc = sm.allocate_tensor(F32, cute.make_layout(32 * NSIMT), 16)
    sEt = sm.allocate_tensor(F32, cute.make_layout(ECAPU), 16)
    sEb = sm.allocate_tensor(F32, cute.make_layout(ECAPU), 16)
    slb = sm.allocate_tensor(F32, cute.make_layout(16 * NSIMT), 16)
    if tid == 0:
        for i in cutlass.range_constexpr(10):
            cute.arch.mbarrier_init(mbar.iterator + i, 1)
        cute.arch.mbarrier_init(mbar.iterator + 10, NSIMT)
        cute.arch.mbarrier_init(mbar.iterator + 11, NSIMT)
        cute.arch.mbarrier_init_fence()
    if warp == 17:
        cute.arch.alloc_tmem(512, thold.iterator)
        cute.arch.relinquish_tmem_alloc_permit()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(
        F32, alignment=16, ptr_to_buffer_holding_addr=thold.iterator
    )
    tm = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OMM.K, OMM.K, F32, tcgen05.CtaGroup.ONE, (128, 32 * GT)
    )
    la = sm100_utils.make_smem_layout_a(tm, (128, 32 * GT, 16), BF16, NSTG * 6)
    lbl = sm100_utils.make_smem_layout_b(tm, (128, 32 * GT, 16), BF16, NSTG * 6 * 4 // GT)
    sA = cute.make_tensor(cute.recast_ptr(raw.iterator, la.inner, dtype=BF16), la.outer)
    sB = cute.make_tensor(cute.recast_ptr(raw.iterator, lbl.inner, dtype=BF16), lbl.outer)
    cl = tm.make_fragment_C(tm.partition_shape_C((128, 32 * GT))).layout
    pst_ = lpn * HD
    if warp == 16:
        cpasync.prefetch_descriptor(tma_atom_w)
        cpasync.prefetch_descriptor(tma_atom_w4)
        rpad = tr_n * 128
        gW = cute.local_tile(tma_w, (8, 64), (None, 0))
        sW = cute.make_tensor(
            raw.iterator, cute.make_layout((8, 64, NSTG * 24), stride=(64, 1, 512))
        )
        tWsW, tWgW = cpasync.tma_partition(
            tma_atom_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        gW4 = cute.local_tile(tma_w4, (32, 64), (None, 0))
        sW4 = cute.make_tensor(
            raw.iterator, cute.make_layout((32, 64, NSTG * 6), stride=(64, 1, 2048))
        )
        tWsW4, tWgW4 = cpasync.tma_partition(
            tma_atom_w4,
            0,
            cute.make_layout(1),
            cute.group_modes(sW4, 0, 2),
            cute.group_modes(gW4, 0, 2),
        )
        ctile = cute.make_rmem_tensor((4,), I32)
        q = I32(0)
        for u in cutlass.range(bid, nunits, nblk, unroll=1):
            lp, a, t0, nt, part = _unit(u, tr_n, nch, rowptr, GT, HD // HP)
            if nt > 0:
                for g_ in cutlass.range_constexpr(4):
                    ctile[g_] = cols[lp, t0 + (g_ if g_ < nt else nt - 1)]
                txb = 3 * 4096 + 3 * 1024 * nt
                contig = nt == 4 and ctile[3] - ctile[0] == 3 and (ctile[0] % 4 == 0)
                for hh in cutlass.range(HP, unroll=1):
                    h = part * HP + hh
                    lq0 = lp * HD + h
                    for hs in cutlass.range(16, unroll=1):
                        st = q % NSTG
                        if q >= NSTG:
                            cute.arch.mbarrier_wait(mbar.iterator + 4 + st, q // NSTG - 1 & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator + st, txb)
                        _wide_half(
                            hs,
                            st,
                            a,
                            nt,
                            contig,
                            ctile,
                            lq0,
                            pst_,
                            rpad,
                            tma_atom_w,
                            tWgW,
                            tWsW,
                            tma_atom_w4,
                            tWgW4,
                            tWsW4,
                            mbar.iterator + st,
                            GT,
                        )
                        q = q + 1
    elif warp == 17:
        tCrA = tm.make_fragment_A(sA)
        tCrB = tm.make_fragment_B(sB)
        q = I32(0)
        it = I32(0)
        for u in cutlass.range(bid, nunits, nblk, unroll=1):
            lp, a, t0, nt, part = _unit(u, tr_n, nch, rowptr, GT, HD // HP)
            if nt > 0:
                for hh in cutlass.range(HP, unroll=1):
                    b = it % 2
                    if it >= 2:
                        cute.arch.mbarrier_wait(mbar.iterator + 10 + b, it // 2 - 1 & 1)
                    tS = cute.make_tensor(tmem_ptr + b * 256, cl)
                    tP = cute.make_tensor(tmem_ptr + (b * 256 + 128), cl)
                    for hs in cutlass.range(16, unroll=1):
                        st = q % NSTG
                        cute.arch.mbarrier_wait(mbar.iterator + st, q // NSTG & 1)
                        jk = hs // 2
                        if hs % 2 == 0:
                            for pp in cutlass.range_constexpr(6):
                                if cutlass.const_expr(pp == 0):
                                    tm.set(tcgen05.Field.ACCUMULATE, jk > 0)
                                else:
                                    tm.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tm,
                                    tS,
                                    tCrA[None, None, 0, st * 6 + PA[pp]],
                                    tCrB[None, None, 0, (st * 6 + 3 + PB[pp]) * (4 // GT)],
                                    tS,
                                )
                        else:
                            for pp in cutlass.range_constexpr(6):
                                if cutlass.const_expr(pp == 0):
                                    tm.set(tcgen05.Field.ACCUMULATE, jk > 0)
                                else:
                                    tm.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tm,
                                    tP,
                                    tCrA[None, None, 0, st * 6 + PA[pp]],
                                    tCrB[None, None, 0, (st * 6 + 3 + PB[pp]) * (4 // GT)],
                                    tP,
                                )
                        with cute.arch.elect_one():
                            tcgen05.commit(mbar.iterator + 4 + st)
                        q = q + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar.iterator + 8 + b)
                    it = it + 1
    elif warp < 16:
        wg = warp // 4
        rr = tid & 127
        c0 = wg * 8
        atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(8)), F32)
        tS0 = cute.make_tensor(tmem_ptr, cl)
        tSd0 = cute.flat_divide(tS0[(None, None), 0, 0], (128, 8))
        tcp = tcgen05.make_tmem_copy(atom, tSd0[None, None, 0, 0])
        thr = tcp.get_slice(rr)
        cC = cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 8))
        rshape = thr.partition_D(cC)[None, None, None, 0, 0].shape
        rS = cute.make_rmem_tensor(rshape, F32)
        rP = cute.make_rmem_tensor(rshape, F32)
        o4 = cute.make_rmem_tensor((4,), F32)
        ltc = I32(0)
        it = I32(0)
        for u in cutlass.range(bid, nunits, nblk, unroll=1):
            lp, a, t0, nt, part = _unit(u, tr_n, nch, rowptr, GT, HD // HP)
            if nt > 0:
                o4.fill(0.0)
                for k_ in cutlass.range_constexpr(8):
                    _sts4(sacc.iterator + (k_ * NSIMT + tid) * 4, o4)
                eo0 = eoff[lp, t0].to(I32)
                eo1 = eoff[lp, t0 + (1 if 1 < nt else nt)].to(I32)
                eo2 = eoff[lp, t0 + (2 if 2 < nt else nt)].to(I32)
                eo3 = eoff[lp, t0 + (3 if 3 < nt else nt)].to(I32)
                eo4 = eoff[lp, t0 + nt].to(I32)
                ue0 = eo0
                ecnt = eo4 - ue0
                stg = ecnt <= ECAPU
                lbu = lb.iterator + ((I64(lp) * I64(capt) + I64(t0)) * 4096 + rr * 32 + c0)
                pcsu = pcs.iterator + ((I64(lp) * I64(capt) + I64(t0)) * PCS + rr * 32 + c0)
                hs4 = cute.make_rmem_tensor((4,), I32)
                for g in cutlass.range_constexpr(4):
                    hs4[g] = I32(0)
                    eg0 = eo0 if g == 0 else eo1 if g == 1 else eo2 if g == 2 else eo3
                    eg1 = eo1 if g == 0 else eo2 if g == 1 else eo3 if g == 2 else eo4
                    if eg1 > eg0:
                        pcg = cute.make_tensor(pcsu + g * PCS, cute.make_layout(9))
                        hs4[g] = pcg[8] - pcg[0]
                et1 = cute.make_tensor(et.iterator + (lp * cape + ue0), cute.make_layout(cape))
                eb1 = cute.make_tensor(eb.iterator + (lp * cape + ue0), cute.make_layout(cape))
                cute.arch.barrier(barrier_id=1, number_of_threads=NSIMT)
                if stg:
                    for i in cutlass.range(tid, ecnt, NSIMT, unroll=2):
                        sEt[i] = et[lp, ue0 + i]
                        sEb[i] = eb[lp, ue0 + i]
                cute.arch.barrier(barrier_id=1, number_of_threads=NSIMT)
                grow = a * 128 + rr
                vf = F32(1.0) if grow < n else F32(0.0)
                growc = grow if grow < n else n - 1
                for kq in cutlass.range_constexpr(2):
                    _cp16(slb.iterator + ((ltc % 2 * 2 + kq) * NSIMT + tid) * 4, lbu + 4 * kq)
                cute.arch.cp_async_commit_group()
                lsen = lse[lp, part * HP, growc]
                ddn = dws[lp, part * HP, growc]
                for hh in cutlass.range(HP, unroll=1):
                    h = part * HP + hh
                    b = it % 2
                    lse2 = lsen * LOG2E * vf
                    dd = ddn * vf
                    hn = h + 1 if hh + 1 < HP else h
                    lsen = lse[lp, hn, growc]
                    ddn = dws[lp, hn, growc]
                    hb = (I64(h) * I64(lpn) + I64(lp)) * I64(capt) + I64(t0)
                    pwh = pws.iterator + hb * 4096
                    xwh = xws.iterator + hb * 4096
                    dp = cute.make_tensor(
                        dentp.iterator + ((I64(h) * I64(lpn) + I64(lp)) * I64(cape) + I64(ue0)) * 2,
                        cute.make_layout(cape * 2),
                    )
                    tSb = cute.make_tensor(tmem_ptr + b * 256, cl)
                    tPb = cute.make_tensor(tmem_ptr + (b * 256 + 128), cl)
                    tSs = thr.partition_S(cute.flat_divide(tSb[(None, None), 0, 0], (128, 8)))
                    tPs = thr.partition_S(cute.flat_divide(tPb[(None, None), 0, 0], (128, 8)))
                    cute.arch.mbarrier_wait(mbar.iterator + 8 + b, it // 2 & 1)
                    for g in cutlass.range(nt, unroll=1):
                        _t = t0 + g
                        e0 = eo0 if g == 0 else eo1 if g == 1 else eo2 if g == 2 else eo3
                        e1 = eo1 if g == 0 else eo2 if g == 1 else eo3 if g == 2 else eo4
                        _ne = e1 - e0
                        if g + 1 < nt or hh + 1 < HP:
                            gn = g + 1 if g + 1 < nt else 0
                            for kq in cutlass.range_constexpr(2):
                                _cp16(
                                    slb.iterator + (((ltc + 1) % 2 * 2 + kq) * NSIMT + tid) * 4,
                                    lbu + (gn * 4096 + 4 * kq),
                                )
                        cute.arch.cp_async_commit_group()
                        cute.copy(tcp, tSs[None, None, None, 0, 4 * g + wg], rS)
                        cute.copy(tcp, tPs[None, None, None, 0, 4 * g + wg], rP)
                        cute.arch.fence_view_async_tmem_load()
                        mx = F32(0.0)
                        for jj in cutlass.range_constexpr(8):
                            rS[jj] = rS[jj] * scale
                            mx = cute.arch.fmax(mx, cute.math.abs(rS[jj]))
                        need_cap = cute.arch.vote_any_sync(mx > 8.0)
                        pwt = pwh + g * 4096
                        xwt = xwh + g * 4096
                        pct = pcsu + g * PCS
                        sb = (g * 2 * NSIMT + tid) * 4
                        lbo = (ltc % 2 * 2 * NSIMT + tid) * 4
                        cute.arch.cp_async_wait_group(1)
                        has = (
                            hs4[0] if g == 0 else hs4[1] if g == 1 else hs4[2] if g == 2 else hs4[3]
                        ) > 0
                        if cute.arch.vote_any_sync(has):
                            if need_cap:
                                _pairs(
                                    True,
                                    True,
                                    rS,
                                    rP,
                                    slb,
                                    lbo,
                                    pct,
                                    has,
                                    scale,
                                    lse2,
                                    dd,
                                    vf,
                                    sacc,
                                    sb,
                                    e0,
                                    ue0,
                                    stg,
                                    sEt,
                                    sEb,
                                    et1,
                                    eb1,
                                    dp,
                                    pwt,
                                    xwt,
                                    wg,
                                    rr,
                                )
                            else:
                                _pairs(
                                    False,
                                    True,
                                    rS,
                                    rP,
                                    slb,
                                    lbo,
                                    pct,
                                    has,
                                    scale,
                                    lse2,
                                    dd,
                                    vf,
                                    sacc,
                                    sb,
                                    e0,
                                    ue0,
                                    stg,
                                    sEt,
                                    sEb,
                                    et1,
                                    eb1,
                                    dp,
                                    pwt,
                                    xwt,
                                    wg,
                                    rr,
                                )
                        elif need_cap:
                            _pairs(
                                True,
                                False,
                                rS,
                                rP,
                                slb,
                                lbo,
                                pct,
                                has,
                                scale,
                                lse2,
                                dd,
                                vf,
                                sacc,
                                sb,
                                e0,
                                ue0,
                                stg,
                                sEt,
                                sEb,
                                et1,
                                eb1,
                                dp,
                                pwt,
                                xwt,
                                wg,
                                rr,
                            )
                        else:
                            _pairs(
                                False,
                                False,
                                rS,
                                rP,
                                slb,
                                lbo,
                                pct,
                                has,
                                scale,
                                lse2,
                                dd,
                                vf,
                                sacc,
                                sb,
                                e0,
                                ue0,
                                stg,
                                sEt,
                                sEb,
                                et1,
                                eb1,
                                dp,
                                pwt,
                                xwt,
                                wg,
                                rr,
                            )
                        ltc = ltc + 1
                    cute.arch.mbarrier_arrive(mbar.iterator + 10 + b)
                    it = it + 1
                for g in cutlass.range_constexpr(4):
                    if g < nt:
                        dlt = dlb.iterator + cute.crd2idx((lp, t0 + g, rr * 32 + c0), dlb.layout)
                        if cutlass.const_expr(HP < HD):
                            dlt = dlbp.iterator + (
                                ((I64(part) * I64(lpn) + I64(lp)) * I64(capt) + I64(t0 + g)) * 4096
                                + rr * 32
                                + c0
                            )
                        for kq in cutlass.range_constexpr(2):
                            _lds4(sacc.iterator + ((g * 2 + kq) * NSIMT + tid) * 4, o4)
                            _stf4((dlt + 4 * kq).toint(), o4)
    cute.arch.barrier()
    if warp == 17:
        cute.arch.dealloc_tmem(tmem_ptr, 512)


NSTB = 3
SLCAP = 512
KFB = 148


@cute.jit
def _kg_load(KIND: cutlass.Constexpr, j, lo, lp, ws, h, tid, sList, sT, fa):
    """fp32 A operand of step j into registers, decoding periodic_bwd_six_term_large_n's coalesced workspace tile layout."""
    m = tid & 127
    wg = tid >> 7
    if cutlass.const_expr(KIND == 0):
        t = lo + j
        wsb = ws.iterator + cute.crd2idx((h, lp, t, 0), ws.layout)
        for i4 in cutlass.range_constexpr(4):
            cg = wg * 4 + i4
            off = (((m >> 3) * 8 + cg) * 8 + (m & 7)) * 4
            _ld4((wsb + off).toint(), fa[i4, None])
    else:
        a_ = sList[j >> 2]
        qq = j & 3
        t = sT[a_, m >> 5]
        if t >= 0:
            c = m & 31
            for i in cutlass.range_constexpr(16):
                rr = qq * 32 + wg * 16 + i
                off = (((rr >> 3) * 8 + (c >> 2)) * 8 + (rr & 7)) * 4 + (c & 3)
                fa[i // 4, i % 4] = ws[h, lp, t, off]
        else:
            for i in cutlass.range_constexpr(16):
                fa[i // 4, i % 4] = F32(0.0)


@cute.jit
def _kg_issue_b(KIND: cutlass.Constexpr, j, lo, cols, lp, xp, pidx0, pst_, n, tid, sList, sb):
    """cp.async of the pre-split B planes of step j (32 source rows x 128 d x 3 planes, MN-major SW128) into the stage at byte address sb: thread = row tid >> 3, head-dim chunks (tid & 7) and (tid & 7) + 8 of 8 elements."""
    row = tid >> 3
    gr = I32(0)
    if cutlass.const_expr(KIND == 0):
        gr = cols[lp, lo + j] * 32 + row
    else:
        gr = sList[j >> 2] * 128 + (j & 3) * 32 + row
    gr = gr if gr < n else n - 1
    for p in cutlass.range_constexpr(3):
        for cc in cutlass.range_constexpr(2):
            d0 = ((tid & 7) + 8 * cc) * 8
            dst = sb + p * PLB + ((2 * (d0 & 63) ^ (row & 7) << 4) + 128 * row + 4096 * (d0 >> 6))
            _cp16b(dst, (xp.iterator + cute.crd2idx((pidx0 + p * pst_, gr, d0), xp.layout)).toint())


@cute.jit
def _kg_body(
    KIND: cutlass.Constexpr,
    xp,
    rowptr,
    cols,
    ws,
    out,
    lp,
    h,
    blk,
    n,
    tid,
    warp,
    rawB,
    mbar,
    tmem_ptr,
    sT,
    sList,
    sCnt,
    HD: cutlass.Constexpr,
):
    tr_n = (n + 127) // 128
    tc_n = (n + 31) // 32
    tm = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OMM.K, OMM.MN, F32, tcgen05.CtaGroup.ONE, (128, 128), tcgen05.OperandSource.TMEM
    )
    lbl = sm100_utils.make_smem_layout_b(tm, (128, 128, 32), BF16, NSTB * 3)
    sB = cute.make_tensor(cute.recast_ptr(rawB.iterator, lbl.inner, dtype=BF16), lbl.outer)
    tCrB = tm.make_fragment_B(sB)
    fA = tm.make_fragment_A(tm.partition_shape_A((128, 32, NST * 3)))
    tA = cute.make_tensor(cute.recast_ptr(tmem_ptr + 128, dtype=BF16), fA.layout)
    acc_shape = tm.partition_shape_C((128, 128))
    tAcc = cute.make_tensor(tmem_ptr, tm.make_fragment_C(acc_shape).layout)
    baseB = rawB.iterator.toint()
    st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(8)), BF16)
    tst = tcgen05.make_tmem_copy(st_atom, tA[None, None, 0, 0])
    tthr = tst.get_slice(tid & 127)
    tAd = tthr.partition_D(tA)
    rA = cute.make_rmem_tensor(tthr.partition_S(tA[None, None, 0, 0]).shape, BF16)
    wg = tid >> 7
    nsb = I32(0)
    lo = I32(0)
    if cutlass.const_expr(KIND == 0):
        lo = rowptr[lp, blk]
        nsb = rowptr[lp, blk + 1] - lo
    else:
        for it in cutlass.range(tid, tr_n * 4, 256):
            a_ = it // 4
            jj = it % 4
            ct = blk * 4 + jj
            res = I32(-1)
            if ct < tc_n:
                res = _find(cols, lp, rowptr[lp, a_], rowptr[lp, a_ + 1], ct)
            sT[a_, jj] = res
        cute.arch.barrier()
        if tid == 0:
            cnt = I32(0)
            for a_ in cutlass.range(tr_n):
                if sT[a_, 0] >= 0 or sT[a_, 1] >= 0 or sT[a_, 2] >= 0 or (sT[a_, 3] >= 0):
                    sList[cnt] = a_
                    cnt = cnt + 1
            sCnt[0] = cnt
        cute.arch.barrier()
        nsb = sCnt[0] * 4
    lpn = out.shape[0]
    pst_ = lpn * HD
    mat = 2 if KIND == 0 else 1 if KIND == 1 else 0
    pidx0 = (mat * 3 * lpn + lp) * HD + h
    fa0 = cute.make_rmem_tensor((4, 4), F32)
    fa1 = cute.make_rmem_tensor((4, 4), F32)
    fa2 = cute.make_rmem_tensor((4, 4), F32)
    f16 = cute.make_rmem_tensor((16,), F32)
    h16 = cute.make_rmem_tensor((16,), BF16)
    m16 = cute.make_rmem_tensor((16,), BF16)
    l16 = cute.make_rmem_tensor((16,), BF16)
    if nsb > 0:
        _kg_issue_b(KIND, I32(0), lo, cols, lp, xp, pidx0, pst_, n, tid, sList, baseB)
        _kg_load(KIND, I32(0), lo, lp, ws, h, tid, sList, sT, fa0)
    cute.arch.cp_async_commit_group()
    if nsb > 1:
        _kg_issue_b(KIND, I32(1), lo, cols, lp, xp, pidx0, pst_, n, tid, sList, baseB + 3 * PLB)
        _kg_load(KIND, I32(1), lo, lp, ws, h, tid, sList, sT, fa1)
    cute.arch.cp_async_commit_group()
    if nsb > 2:
        _kg_load(KIND, I32(2), lo, lp, ws, h, tid, sList, sT, fa2)
    for j6 in cutlass.range(0, nsb, 6, unroll=1):
        for par in cutlass.range_constexpr(6):
            j = j6 + par
            if j < nsb:
                fa = fa0 if par % 3 == 0 else fa1 if par % 3 == 1 else fa2
                s = par % 2
                sb_ = par % 3
                if j >= 2:
                    cute.arch.mbarrier_wait(mbar.iterator + s, j // 2 - 1 & 1)
                for k_ in cutlass.range_constexpr(16):
                    f16[k_] = fa[k_ // 4, k_ % 4]
                _split3(f16, h16, m16, l16)
                for k_ in cutlass.range_constexpr(16):
                    rA[k_] = h16[k_]
                cute.copy(tst, rA, tAd[None, None, None, wg, s * 3])
                for k_ in cutlass.range_constexpr(16):
                    rA[k_] = m16[k_]
                cute.copy(tst, rA, tAd[None, None, None, wg, s * 3 + 1])
                for k_ in cutlass.range_constexpr(16):
                    rA[k_] = l16[k_]
                cute.copy(tst, rA, tAd[None, None, None, wg, s * 3 + 2])
                if j + 3 < nsb:
                    _kg_load(KIND, j + 3, lo, lp, ws, h, tid, sList, sT, fa)
                if j + 2 < nsb:
                    if j >= 1:
                        cute.arch.mbarrier_wait(mbar.iterator + (1 - s), (j - 1) // 2 & 1)
                    _kg_issue_b(
                        KIND,
                        j + 2,
                        lo,
                        cols,
                        lp,
                        xp,
                        pidx0,
                        pst_,
                        n,
                        tid,
                        sList,
                        baseB + (par + 2) % 3 * (3 * PLB),
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(2)
                cute.arch.fence_view_async_tmem_store()
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()
                if warp == 0:
                    for kk in cutlass.range_constexpr(2):
                        for pp in cutlass.range_constexpr(6):
                            if cutlass.const_expr(kk == 0 and pp == 0):
                                tm.set(tcgen05.Field.ACCUMULATE, j > 0)
                            else:
                                tm.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tm,
                                tAcc,
                                tA[None, None, kk, s * 3 + PA[pp]],
                                tCrB[None, None, kk, sb_ * 3 + PB[pp]],
                                tAcc,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar.iterator + s)
    if warp == 0:
        with cute.arch.elect_one():
            tcgen05.commit(mbar.iterator + 2)
    cute.arch.mbarrier_wait(mbar.iterator + 2, 0)
    grow = blk * 128 + (tid & 127)
    half = tid >> 7
    tAcc2 = tAcc[(None, None), 0, 0]
    tdiv = cute.flat_divide(tAcc2, (128, 32))
    atom = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), F32)
    tcp = tcgen05.make_tmem_copy(atom, tdiv[None, None, 0, 0])
    thr = tcp.get_slice(tid & 127)
    tS = thr.partition_S(tdiv)
    cC = cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 32))
    tC = thr.partition_D(cC)
    rfrag = cute.make_rmem_tensor(tC[None, None, None, 0, 0].shape, F32)
    f4 = cute.make_rmem_tensor((4,), F32)
    growc = grow if grow < n else n - 1
    orow = out.iterator + cute.crd2idx((lp, h, growc, 0), out.layout)
    for cjj in cutlass.range_constexpr(2):
        cj = 2 * half + cjj
        if nsb > 0:
            cute.copy(tcp, tS[None, None, None, 0, cj], rfrag)
            cute.arch.fence_view_async_tmem_load()
        else:
            rfrag.fill(0.0)
        if grow < n:
            for v4 in cutlass.range_constexpr(8):
                for u in cutlass.range_constexpr(4):
                    f4[u] = rfrag[v4 * 4 + u]
                cute.autovec_copy(
                    f4,
                    cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            (orow + (cj * 32 + v4 * 4)).toint(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout(4),
                    ),
                )


@cute.kernel
def _kg(
    q: cute.Tensor,
    xp: cute.Tensor,
    rowptr: cute.Tensor,
    cols: cute.Tensor,
    pws: cute.Tensor,
    xws: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    HD: cutlass.Constexpr,
):
    """blocks [0, TR): dQ of row tile bx; [TR, TR + G): dV of column group; [TR + G, TR + 2G): dK."""
    tid, _, _ = cute.arch.thread_idx()
    h, bx, lp = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    cute.arch.griddepcontrol_launch_dependents()
    n = q.shape[2]
    _tr_n = (n + 127) // 128
    sm = SmemAllocator()
    rawB = sm.allocate_tensor(BF16, cute.make_layout(NSTB * 3 * 4096), 1024)
    mbar = sm.allocate_tensor(cutlass.Int64, cute.make_layout(4), 16)
    thold = sm.allocate_tensor(I32, cute.make_layout(4), 16)
    sT = sm.allocate_tensor(I32, cute.make_layout((SLCAP, 4), stride=(4, 1)), 16)
    sList = sm.allocate_tensor(I32, cute.make_layout(SLCAP), 16)
    sCnt = sm.allocate_tensor(I32, cute.make_layout(4), 16)
    if tid == 0:
        for i in cutlass.range_constexpr(3):
            cute.arch.mbarrier_init(mbar.iterator + i, 1)
        cute.arch.mbarrier_init_fence()
    if warp == 0:
        cute.arch.alloc_tmem(256, thold.iterator)
        cute.arch.relinquish_tmem_alloc_permit()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(
        F32, alignment=16, ptr_to_buffer_holding_addr=thold.iterator
    )
    g_n = (n + 127) // 128
    if bx < g_n:
        _kg_body(
            1,
            xp,
            rowptr,
            cols,
            pws,
            dv,
            lp,
            h,
            bx,
            n,
            tid,
            warp,
            rawB,
            mbar,
            tmem_ptr,
            sT,
            sList,
            sCnt,
            HD,
        )
    elif bx < 2 * g_n:
        _kg_body(
            2,
            xp,
            rowptr,
            cols,
            xws,
            dk,
            lp,
            h,
            bx - g_n,
            n,
            tid,
            warp,
            rawB,
            mbar,
            tmem_ptr,
            sT,
            sList,
            sCnt,
            HD,
        )
    else:
        _kg_body(
            0,
            xp,
            rowptr,
            cols,
            xws,
            dq,
            lp,
            h,
            bx - 2 * g_n,
            n,
            tid,
            warp,
            rawB,
            mbar,
            tmem_ptr,
            sT,
            sList,
            sCnt,
            HD,
        )
    cute.arch.barrier()
    if warp == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 256)


@cute.kernel
def _kfe(
    cnt: cute.Tensor,
    dentp: cute.Tensor,
    dent_t: cute.Tensor,
    dent_b: cute.Tensor,
    HD: cutlass.Constexpr,
):
    """head sums of the per-head entry cotangents in head order (0 beyond n_ent)."""
    tid, _, _ = cute.arch.thread_idx()
    bxg, lp, _ = cute.arch.block_idx()
    nbx, _, _ = cute.arch.grid_dim()
    cape = dent_t.shape[1]
    nent = cnt[lp, 1]
    d2 = cute.make_rmem_tensor((2,), F32)
    for bx in cutlass.range(bxg, (cape + 255) // 256, nbx, unroll=1):
        e = bx * 256 + tid
        if e < cape:
            st = F32(0.0)
            sb = F32(0.0)
            if e < nent:
                for hh in cutlass.range_constexpr(HD):
                    _ldf2((dentp.iterator + cute.crd2idx((hh, lp, e, 0), dentp.layout)).toint(), d2)
                    st = st + d2[0]
                    sb = sb + d2[1]
            dent_t[lp, e] = st
            dent_b[lp, e] = sb
    cute.arch.griddepcontrol_wait()


@cute.kernel
def _kfl(dlbp: cute.Tensor, cnt: cute.Tensor, dlb: cute.Tensor, NPART: cutlass.Constexpr):
    """dlb of kept tiles t < nnz = sum of the NPART head-part partials in part order (quarter tile per block)."""
    tid, _, _ = cute.arch.thread_idx()
    bx, lp, _ = cute.arch.block_idx()
    lpn = dlb.shape[0]
    capt = dlb.shape[1]
    t = bx // 4
    p = bx % 4 * 1024 + tid * 4
    if t < cnt[lp, 0]:
        acc = cute.make_rmem_tensor((4,), F32)
        fh = cute.make_rmem_tensor((NPART, 4), F32)
        for pp in cutlass.range_constexpr(NPART):
            _ld4(
                (
                    dlbp.iterator
                    + (((I64(pp) * I64(lpn) + I64(lp)) * I64(capt) + I64(t)) * 4096 + p)
                ).toint(),
                fh[pp, None],
            )
        for u in cutlass.range_constexpr(4):
            acc[u] = fh[0, u]
        for pp in cutlass.range_constexpr(1, NPART):
            for u in cutlass.range_constexpr(4):
                acc[u] = acc[u] + fh[pp, u]
        _stf4((dlb.iterator + cute.crd2idx((lp, t, p), dlb.layout)).toint(), acc)


@cute.jit
def _host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    o: cute.Tensor,
    do_: cute.Tensor,
    lse: cute.Tensor,
    rowptr: cute.Tensor,
    cols: cute.Tensor,
    lb: cute.Tensor,
    off: cute.Tensor,
    pair: cute.Tensor,
    et: cute.Tensor,
    eb: cute.Tensor,
    cnt: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    dlb: cute.Tensor,
    dent_t: cute.Tensor,
    dent_b: cute.Tensor,
    dws: cute.Tensor,
    pcs: cute.Tensor,
    xp: cute.Tensor,
    xpr: cute.Tensor,
    pws: cute.Tensor,
    xws: cute.Tensor,
    dentp: cute.Tensor,
    dlbp: cute.Tensor,
    scale: F32,
    nsm: I32,
    stream: cuda.CUstream,
    GT: cutlass.Constexpr,
    HP: cutlass.Constexpr,
    HD: cutlass.Constexpr,
):
    lp_n = q.shape[0]
    n = q.shape[2]
    capt = cols.shape[1]
    cape = pair.shape[1]
    tr_n = (n + 127) // 128
    g_n = (n + 127) // 128
    nkd = I32(0)
    nplane = 4 * HD * (tr_n * 16)
    _kde(q, k, v, o, do_, dws, off, pair, cnt, pcs, xp, xpr, dlb, nkd, capt, nplane, HD).launch(
        grid=(nkd + capt + nplane, lp_n, 1), block=(256, 1, 1), stream=stream
    )
    nch = (n + 32 * GT - 1) // (32 * GT)
    nunits = lp_n * tr_n * nch * (HD // HP)
    nblk = nunits if nunits < nsm else nsm
    rpad = tr_n * 128
    nrw = 12 * lp_n * HD * 8 * rpad // 4
    mW = cute.make_tensor(xp.iterator, cute.make_layout((nrw, 64), stride=(64, 1)))
    tma_atom_w, tma_w = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mW, cute.make_layout((8, 64), stride=(64, 1)), (8, 64)
    )
    tma_atom_w4, tma_w4 = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mW, cute.make_layout((32, 64), stride=(64, 1)), (32, 64)
    )
    _ka5(
        lse,
        dws,
        rowptr,
        cols,
        lb,
        off,
        pcs,
        et,
        eb,
        pws,
        xws,
        dlb,
        dentp,
        scale,
        nch,
        nunits,
        tma_atom_w,
        tma_w,
        tma_atom_w4,
        tma_w4,
        dlbp,
        GT,
        HP,
        HD,
    ).launch(grid=(nblk, 1, 1), block=(NTHR5, 1, 1), stream=stream)
    if cutlass.const_expr(HP < HD):
        _kfl(dlbp, cnt, dlb, HD // HP).launch(
            grid=(4 * capt, lp_n, 1), block=(256, 1, 1), stream=stream
        )
    _kg(q, xpr, rowptr, cols, pws, xws, dq, dk, dv, HD).launch(
        grid=(HD, tr_n + 2 * g_n, lp_n), block=(256, 1, 1), stream=stream
    )
    neg = (cape + 255) // 256
    nfe = neg if neg < KFB else KFB
    _kfe(cnt, dentp, dent_t, dent_b, HD).launch(
        grid=(nfe, lp_n, 1), block=(256, 1, 1), stream=stream, use_pdl=True
    )


_compiled = {}
_nsm = {}


def _ct(t):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=t.dim() - 1)


def _views(
    q,
    k,
    v,
    o,
    lse,
    do,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):
    nl, p_, hd, n, dh = q.shape
    lp = nl * p_

    def qkv(t):
        return t.as_strided((lp, hd, n, dh), (t.stride(1), t.stride(2), t.stride(3), t.stride(4)))

    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    return (
        dict(
            q=qkv(q),
            k=qkv(k),
            v=qkv(v),
            o=o.reshape(lp, n, hd, dh),
            do=do.reshape(lp, n, hd, dh),
            lse=lse.reshape(lp, hd, n),
            rowptr=pt_rowptr.reshape(lp, -1),
            cols=pt_cols.reshape(lp, capt),
            lb=pt_lb.reshape(lp, capt, 4096),
            off=pt_off.reshape(lp, capt + 1),
            pair=pt_pair.reshape(lp, cape),
            et=pt_t.reshape(lp, cape),
            eb=pt_b.reshape(lp, cape),
            cnt=pt_counts.reshape(lp, 3),
            dq=dq.view(lp, hd, n, dh),
            dk=dk.view(lp, hd, n, dh),
            dv=dv.view(lp, hd, n, dh),
            dlb=dlb.view(lp, capt, 4096),
            dent_t=dent_t.view(lp, cape),
            dent_b=dent_b.view(lp, cape),
        ),
        (lp, n, capt, cape),
    )


_ARENA = {}
_retired = []


def _grow(name, shape, dtype, dev):
    """A ``shape`` view of the (name, device) buffer, grown to a power of two when it is too small (the old one retired, never freed here)."""
    numel = 1
    for s in shape:
        numel *= int(s)
    key = (name, str(dev))
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev)
        _ARENA[key] = buf
    return buf[:numel].view(*shape)


def _workspace(dev, lp, n, capt, cape, hp, hd):
    nd = hd // hp if hp < hd else 1
    return dict(
        dws=_grow("dws", (lp, hd, n), torch.float32, dev),
        pcs=_grow("pcs", (lp, capt, PCS), torch.int32, dev),
        xp=_grow("xp", (12 * lp * hd, 8, (n + 127) // 128 * 128 * 16), torch.bfloat16, dev),
        xpr=_grow("xpr", (9 * lp * hd, n, DH), torch.bfloat16, dev),
        pws=_grow("pws", (hd, lp, capt, 4096), torch.float32, dev),
        xws=_grow("xws", (hd, lp, capt, 4096), torch.float32, dev),
        dentp=_grow("dentp", (hd, lp, cape, 2), torch.float32, dev),
        dlbp=_grow("dlbp", (nd, lp, capt if hp < hd else 1, 4096), torch.float32, dev),
    )


_ORDER = (
    "q",
    "k",
    "v",
    "o",
    "do",
    "lse",
    "rowptr",
    "cols",
    "lb",
    "off",
    "pair",
    "et",
    "eb",
    "cnt",
    "dq",
    "dk",
    "dv",
    "dlb",
    "dent_t",
    "dent_b",
)
_WORDER = ("dws", "pcs", "xp", "xpr", "pws", "xws", "dentp", "dlbp")


def _launch(views, ws, scale, nsm, stream, hp, hd):
    args = [_ct(views[nm]) for nm in _ORDER] + [_ct(ws[nm]) for nm in _WORDER]
    gt = 4
    fn = _compiled.get(("host", gt, hp, hd))
    if fn is None:
        fn = cute.compile(_host, *args, F32(scale), I32(nsm), stream, gt, hp, hd)
        _compiled["host", gt, hp, hd] = fn
    fn(*args, F32(scale), I32(nsm), stream)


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
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):
    hd = int(q.shape[2])
    if hd not in HDS:
        raise ValueError(f"attn_dense_periodic_bwd_v3: {hd} dense heads (compiled for {HDS})")
    views, (lp, n, capt, cape) = _views(
        q,
        k,
        v,
        o,
        lse,
        do,
        pt_rowptr,
        pt_cols,
        pt_lb,
        pt_off,
        pt_pair,
        pt_t,
        pt_b,
        pt_counts,
        dq,
        dk,
        dv,
        dlb,
        dent_t,
        dent_b,
    )
    if n > 128 * SLCAP:
        raise ValueError(
            f"attn_dense_periodic_bwd_v3: N={n} rows exceed the dK / dV kernel's list capacity ({128 * SLCAP} rows)"
        )
    npart = 1 if n >= 2048 else 2
    hp = hd // npart
    ws = _workspace(q.device, lp, n, capt, cape, hp, hd)
    nsm = _nsm.get(str(q.device))
    if nsm is None:
        nsm = torch.cuda.get_device_properties(q.device).multi_processor_count
        _nsm[str(q.device)] = nsm
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    _launch(views, ws, float(scale), nsm, stream, hp, hd)
