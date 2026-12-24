# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import heapq

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
DH = 128
BLK = 128
UM = 128
GROUP_ROWS = 128
EPI_C = 16
SPW = 4
PREP_WARPS = 8
PREP_R = 2


@cute.jit
def _ld4(t: cute.Tensor, off):
    src = cute.make_tensor(
        cute.make_ptr(F32, t.iterator.toint() + off * 4, t.memspace, assumed_align=16),
        cute.make_layout(4),
    )
    r = cute.make_rmem_tensor(cute.make_layout(4), F32)
    cute.autovec_copy(src, r)
    return r.load()


@cute.jit
def _st4(t: cute.Tensor, off, v):
    r = cute.make_rmem_tensor(cute.make_layout(4), F32)
    r.store(v)
    cute.autovec_copy(
        r,
        cute.make_tensor(
            cute.make_ptr(F32, t.iterator.toint() + off * 4, t.memspace, assumed_align=16),
            cute.make_layout(4),
        ),
    )


@cute.jit
def _norm4(x, w, eps: F32):
    rx = cute.make_rmem_tensor(cute.make_layout(4), F32)
    rw = cute.make_rmem_tensor(cute.make_layout(4), F32)
    rx.store(x)
    rw.store(w)
    ss = F32(0.0)
    sw = F32(0.0)
    for i in cutlass.range_constexpr(4):
        ss = ss + rx[i] * rx[i]
        sw = sw + rw[i] * rx[i]
    ss = cute.arch.warp_reduction_sum(ss)
    sw = cute.arch.warp_reduction_sum(sw)
    inv = cute.math.rsqrt(ss * F32(1.0 / DH) + eps)
    t = inv * inv * (sw * F32(1.0 / DH))
    rp = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for i in cutlass.range_constexpr(4):
        rp[i] = inv * (rw[i] - rx[i] * t)
    return rp.load()


@cute.kernel
def prep_kernel(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mS: cute.Tensor,
    mWq: cute.Tensor,
    mWk: cute.Tensor,
    mP: cute.Tensor,
    hq: I32,
    eps: F32,
    QK: cutlass.Constexpr,
    R: cutlass.Constexpr,
    W: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid % 32
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    M = mP.shape[0]
    N = mP.shape[1]
    GWB = mGq.shape[1] // DH
    nb = N // DH
    nrg = (M + R - 1) // R
    item = bid * W + tid // 32
    if item < nrg * nb:
        rg = item // nb
        ob = item - rg * nb
        b = ob
        if cutlass.const_expr(QK):
            if ob >= hq:
                b = ob + GWB
        c = I64(lane * 4)
        ldp = I64(mP.stride[0])
        if b < hq or (b >= hq + GWB and b < 2 * hq + GWB):
            h = b
            gv = _ld4(mWq, c)
            xcol = b
            if b >= hq:
                h = b - hq - GWB
                xcol = hq + h
                gv = _ld4(mWk, c)
            lds = I64(mS.stride[0])
            xs = cute.make_rmem_tensor(cute.make_layout((4, R)), F32)
            ws = cute.make_rmem_tensor(cute.make_layout((4, R)), F32)
            for r in cutlass.range_constexpr(R):
                m = rg * R + r
                mc = I64(m)
                if m >= M:
                    mc = I64(M) - 1
                xs[None, r].store(_ld4(mS, mc * lds + I64(xcol * DH) + c))
                if b < hq:
                    ws[None, r].store(
                        _ld4(mDq, I64(h) * I64(mDq.stride[0]) + mc * I64(mDq.stride[1]) + c)
                    )
                else:
                    ws[None, r].store(
                        _ld4(mDk, I64(h) * I64(mDk.stride[0]) + mc * I64(mDk.stride[1]) + c)
                    )
            for r in cutlass.range_constexpr(R):
                m = rg * R + r
                p = _norm4(xs[None, r].load(), ws[None, r].load() * gv, eps)
                if m < M:
                    _st4(mP, I64(m) * ldp + I64(ob * DH) + c, p)
        else:
            vs = cute.make_rmem_tensor(cute.make_layout((4, R)), F32)
            for r in cutlass.range_constexpr(R):
                m = rg * R + r
                mc = I64(m)
                if m >= M:
                    mc = I64(M) - 1
                if b < hq + GWB:
                    vs[None, r].store(_ld4(mGq, mc * I64(mGq.stride[0]) + I64((b - hq) * DH) + c))
                elif b < 3 * hq + GWB:
                    hv = b - 2 * hq - GWB
                    vs[None, r].store(
                        _ld4(mDv, I64(hv) * I64(mDv.stride[0]) + mc * I64(mDv.stride[1]) + c)
                    )
                else:
                    vs[None, r].store(
                        _ld4(mGk, mc * I64(mGk.stride[0]) + I64((b - 3 * hq - GWB) * DH) + c)
                    )
            for r in cutlass.range_constexpr(R):
                m = rg * R + r
                if m < M:
                    _st4(mP, I64(m) * ldp + I64(b * DH) + c, vs[None, r].load())
    cute.arch.griddepcontrol_wait()


@cute.jit
def prep_host(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mS: cute.Tensor,
    mWq: cute.Tensor,
    mWk: cute.Tensor,
    mP: cute.Tensor,
    hq: I32,
    eps: F32,
    stream,
    PDL: cutlass.Constexpr,
    QK: cutlass.Constexpr,
    R: cutlass.Constexpr,
    W: cutlass.Constexpr,
):
    M = mP.shape[0]
    N = mP.shape[1]
    nitem = (M + R - 1) // R * (N // DH)
    prep_kernel(mDq, mDk, mDv, mGq, mGk, mS, mWq, mWk, mP, hq, eps, QK, R, W).launch(
        grid=((nitem + W - 1) // W, 1, 1), block=(32 * W, 1, 1), stream=stream, use_pdl=PDL
    )


@cute.kernel
def swiglu_kernel(mG: cute.Tensor, mT: cute.Tensor, mP: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid % 32
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    M = mP.shape[0]
    nb = mT.shape[1] // DH
    nrg = (M + PREP_R - 1) // PREP_R
    item = bid * PREP_WARPS + tid // 32
    if item < nrg * nb:
        rg = item // nb
        jj = item - rg * nb
        c = I64(lane * 4)
        L2E = F32(1.4426950408889634)
        xs = cute.make_rmem_tensor(cute.make_layout((4, 3, PREP_R)), F32)
        for r in cutlass.range_constexpr(PREP_R):
            mc = I64(rg * PREP_R + r)
            if mc >= I64(M):
                mc = I64(M) - 1
            go = mc * I64(mG.stride[0]) + I64(jj * 2 * DH) + c
            xs[None, 0, r].store(_ld4(mG, go))
            xs[None, 1, r].store(_ld4(mG, go + DH))
            xs[None, 2, r].store(_ld4(mT, mc * I64(mT.stride[0]) + I64(jj * DH) + c))
        for r in cutlass.range_constexpr(PREP_R):
            m = rg * PREP_R + r
            pg = cute.make_rmem_tensor(cute.make_layout(4), F32)
            pu = cute.make_rmem_tensor(cute.make_layout(4), F32)
            for i in cutlass.range_constexpr(4):
                gg = xs[i, 0, r]
                sg = cute.arch.rcp_approx(F32(1.0) + cute.math.exp2(-gg * L2E, fastmath=True))
                ts = xs[i, 2, r] * sg
                pg[i] = ts * xs[i, 1, r] * (F32(1.0) + gg * (F32(1.0) - sg))
                pu[i] = ts * gg
            if m < M:
                po = I64(m) * I64(mP.stride[0]) + I64(jj * 2 * DH) + c
                _st4(mP, po, pg.load())
                _st4(mP, po + DH, pu.load())
    cute.arch.griddepcontrol_wait()


@cute.jit
def swiglu_host(mG: cute.Tensor, mT: cute.Tensor, mP: cute.Tensor, stream, PDL: cutlass.Constexpr):
    M = mP.shape[0]
    nitem = (M + PREP_R - 1) // PREP_R * (mT.shape[1] // DH)
    swiglu_kernel(mG, mT, mP).launch(
        grid=((nitem + PREP_WARPS - 1) // PREP_WARPS, 1, 1),
        block=(32 * PREP_WARPS, 1, 1),
        stream=stream,
        use_pdl=PDL,
    )


FK = 32


@cute.jit
def _ldf4(addr, dst: cute.Tensor):
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(F32, addr, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4)
        ),
        dst,
    )


@cute.jit
def _ldf8(base, r, q2):
    v = cute.make_rmem_tensor(cute.make_layout(8), F32)
    rb = base + r * 128
    _ldf4(rb + ((q2 ^ r & 7) << 4), cute.make_tensor(v.iterator, cute.make_layout(4)))
    _ldf4(rb + ((q2 + 1 ^ r & 7) << 4), cute.make_tensor(v.iterator + 4, cute.make_layout(4)))
    return v.load()


@cute.jit
def _pc_off(r, kc, BKR: cutlass.Constexpr):
    if cutlass.const_expr(BKR == 32):
        return r * 64 + ((kc ^ r >> 1 & 3) << 4)
    else:
        return r * 128 + ((kc ^ r & 7) << 4)


@cute.jit
def _widen(p, n: cutlass.Constexpr):
    hp = cute.make_rmem_tensor(cute.make_layout(n // 2), I32)
    hp.store(p)
    wi = cute.make_rmem_tensor(cute.make_layout(n), I32)
    for i in cutlass.range_constexpr(n // 2):
        wi[2 * i] = hp[i] << 16
        wi[2 * i + 1] = hp[i] & -65536
    return cute.make_tensor(cute.recast_ptr(wi.iterator, dtype=F32), cute.make_layout(n)).load()


@cute.jit
def _split3(x):
    n = cute.size(x.shape)
    ph = x.to(BF16).bitcast(I32)
    r1 = x - _widen(ph, n)
    pm = r1.to(BF16).bitcast(I32)
    r2 = r1 - _widen(pm, n)
    pl = r2.to(BF16).bitcast(I32)
    return (ph, pm, pl)


@cute.jit
def _st_pieces(ph, pm, pl, off, x, n: cutlass.Constexpr):
    a, b, c = _split3(x)
    ta = cute.make_rmem_tensor(cute.make_layout(n), I32)
    tb = cute.make_rmem_tensor(cute.make_layout(n), I32)
    tc = cute.make_rmem_tensor(cute.make_layout(n), I32)
    ta.store(a)
    tb.store(b)
    tc.store(c)
    cute.autovec_copy(
        ta,
        cute.make_tensor(
            cute.make_ptr(I32, ph + off, cute.AddressSpace.smem, assumed_align=4 * n),
            cute.make_layout(n),
        ),
    )
    cute.autovec_copy(
        tb,
        cute.make_tensor(
            cute.make_ptr(I32, pm + off, cute.AddressSpace.smem, assumed_align=4 * n),
            cute.make_layout(n),
        ),
    )
    cute.autovec_copy(
        tc,
        cute.make_tensor(
            cute.make_ptr(I32, pl + off, cute.AddressSpace.smem, assumed_align=4 * n),
            cute.make_layout(n),
        ),
    )


@cute.jit
def _split_st(x, ph, pm, pl, off):
    _st_pieces(ph, pm, pl, off, x, 4)


@cute.jit
def _st_split(sp, ph, pm, pl, off, n: cutlass.Constexpr):
    """store three bf16 pieces split earlier by _split3 (the split ran before the wait for the destination slot)"""
    a, b, c = sp
    ta = cute.make_rmem_tensor(cute.make_layout(n), I32)
    tb = cute.make_rmem_tensor(cute.make_layout(n), I32)
    tc = cute.make_rmem_tensor(cute.make_layout(n), I32)
    ta.store(a)
    tb.store(b)
    tc.store(c)
    cute.autovec_copy(
        ta,
        cute.make_tensor(
            cute.make_ptr(I32, ph + off, cute.AddressSpace.smem, assumed_align=4 * n),
            cute.make_layout(n),
        ),
    )
    cute.autovec_copy(
        tb,
        cute.make_tensor(
            cute.make_ptr(I32, pm + off, cute.AddressSpace.smem, assumed_align=4 * n),
            cute.make_layout(n),
        ),
    )
    cute.autovec_copy(
        tc,
        cute.make_tensor(
            cute.make_ptr(I32, pl + off, cute.AddressSpace.smem, assumed_align=4 * n),
            cute.make_layout(n),
        ),
    )


@cute.jit
def _act_stage(
    tpf: cute.CopyAtom,
    tpd: cute.CopyAtom,
    tPfg: cute.Tensor,
    tPfs: cute.Tensor,
    tPug: cute.Tensor,
    tPus: cute.Tensor,
    tPtg: cute.Tensor,
    tPts: cute.Tensor,
    blk,
    si,
    bar,
    PRO: cutlass.Constexpr,
    FKc: cutlass.Constexpr,
):
    if cutlass.const_expr(PRO == 2):
        jj = blk // (BLK // FKc)
        cm = (blk - jj * (BLK // FKc)) * FKc
        cute.copy(tpf, tPfg[None, (jj * 2 * BLK + cm) // FKc], tPfs[None, si], tma_bar_ptr=bar)
        cute.copy(
            tpf, tPug[None, (jj * 2 * BLK + BLK + cm) // FKc], tPus[None, si], tma_bar_ptr=bar
        )
        cute.copy(tpd, tPtg[None, (jj * BLK + cm) // FKc], tPts[None, si], tma_bar_ptr=bar)
    else:
        cute.copy(tpf, tPfg[None, blk], tPfs[None, si], tma_bar_ptr=bar)


@cute.jit
def _act_stage_qkv(
    tpf: cute.CopyAtom,
    tPfg: cute.Tensor,
    tpg: cute.CopyAtom,
    tPgg: cute.Tensor,
    tpk: cute.CopyAtom,
    tPkg: cute.Tensor,
    tpv: cute.CopyAtom,
    tPvg: cute.Tensor,
    tPfs: cute.Tensor,
    blk,
    si,
    bar,
    hq,
    GWB,
    FKc: cutlass.Constexpr,
):
    NC = BLK // FKc
    b = blk // NC
    c = blk - b * NC
    if b < hq:
        cute.copy(tpf, tPfg[None, blk], tPfs[None, si], tma_bar_ptr=bar)
    elif b < hq + GWB:
        cute.copy(tpg, tPgg[None, blk - hq * NC], tPfs[None, si], tma_bar_ptr=bar)
    elif b < 2 * hq + GWB:
        cute.copy(tpf, tPfg[None, blk - GWB * NC], tPfs[None, si], tma_bar_ptr=bar)
    elif b < 3 * hq + GWB:
        cute.copy(tpv, tPvg[None, c, b - 2 * hq - GWB], tPfs[None, si], tma_bar_ptr=bar)
    else:
        cute.copy(tpk, tPkg[None, blk - (3 * hq + GWB) * NC], tPfs[None, si], tma_bar_ptr=bar)


@cute.jit
def _w_stage(
    twj: cute.CopyAtom,
    tWg: cute.Tensor,
    tWs: cute.Tensor,
    blk,
    si,
    bar,
    KS: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    FKc: cutlass.Constexpr,
):
    if cutlass.const_expr(PRO == 2):
        jj = blk // (BLK // FKc)
        cm = (blk - jj * (BLK // FKc)) * FKc
        g0 = (jj * 2 * BLK + cm) // 16
        for i in cutlass.range_constexpr(KS // 2):
            cute.copy(twj, tWg[None, g0 + i], tWs[None, si * KS + i], tma_bar_ptr=bar)
            cute.copy(
                twj,
                tWg[None, g0 + BLK // 16 + i],
                tWs[None, si * KS + KS // 2 + i],
                tma_bar_ptr=bar,
            )
    else:
        for i in cutlass.range_constexpr(KS):
            cute.copy(twj, tWg[None, blk * KS + i], tWs[None, si * KS + i], tma_bar_ptr=bar)


@cute.jit
def _w_wide(twj: cute.CopyAtom, tWg: cute.Tensor, tWs: cute.Tensor, blk, si, bar):
    """one BKR-k weight sub-block as a single TMA box for non-interleaved phases"""
    cute.copy(twj, tWg[None, blk], tWs[None, si], tma_bar_ptr=bar)


@cute.jit
def _produce(
    tiled_mma: cute.TiledMma,
    twj: cute.CopyAtom,
    mwj: cute.Tensor,
    sW: cute.Tensor,
    tpf: cute.CopyAtom,
    tpd: cute.CopyAtom,
    tPfg: cute.Tensor,
    tPfs: cute.Tensor,
    tPug: cute.Tensor,
    tPus: cute.Tensor,
    tPtg: cute.Tensor,
    tPts: cute.Tensor,
    mb,
    blk0,
    nj,
    npre,
    ktl,
    stage_bytes,
    KS: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    FKc: cutlass.Constexpr,
    WT: cutlass.Constexpr,
    SWAP: cutlass.Constexpr,
    SUB: cutlass.Constexpr,
    WIDE: cutlass.Constexpr = False,
):
    FULL = 0
    EMPTY = NS
    WKB = 16 * KS if WIDE else 16
    if cutlass.const_expr(SWAP):
        gW = tiled_mma.get_slice(0).partition_A(cute.local_tile(mwj, (WT, WKB), (ktl, None)))
    else:
        gW = tiled_mma.get_slice(0).partition_B(cute.local_tile(mwj, (WT, WKB), (ktl, None)))
    tWs, tWg = cpasync.tma_partition(
        twj, 0, cute.make_layout(1), cute.group_modes(sW, 0, 3), cute.group_modes(gW, 0, 3)
    )
    for j in cutlass.range(npre):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mb + FULL + j, stage_bytes)
        for i in cutlass.range_constexpr(SUB):
            if cutlass.const_expr(WIDE):
                _w_wide(twj, tWg, tWs, (blk0 + j) * SUB + i, j * SUB + i, mb + FULL + j)
            else:
                _w_stage(
                    twj, tWg, tWs, (blk0 + j) * SUB + i, j * SUB + i, mb + FULL + j, KS, PRO, FKc
                )
    cute.arch.griddepcontrol_wait()
    for j in cutlass.range(npre):
        for i in cutlass.range_constexpr(SUB):
            _act_stage(
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                (blk0 + j) * SUB + i,
                j * SUB + i,
                mb + FULL + j,
                PRO,
                FKc,
            )
    for j in cutlass.range(npre, nj):
        s = j % NS
        cute.arch.mbarrier_wait(mb + EMPTY + s, (j // NS - 1) % 2)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mb + FULL + s, stage_bytes)
        for i in cutlass.range_constexpr(SUB):
            if cutlass.const_expr(WIDE):
                _w_wide(twj, tWg, tWs, (blk0 + j) * SUB + i, s * SUB + i, mb + FULL + s)
            else:
                _w_stage(
                    twj, tWg, tWs, (blk0 + j) * SUB + i, s * SUB + i, mb + FULL + s, KS, PRO, FKc
                )
            _act_stage(
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                (blk0 + j) * SUB + i,
                s * SUB + i,
                mb + FULL + s,
                PRO,
                FKc,
            )


@cute.kernel
def gemm_kernel(
    tiled_mma: cute.TiledMma,
    tiled_mma3: cute.TiledMma,
    tw0: cute.CopyAtom,
    mw0: cute.Tensor,
    tw1: cute.CopyAtom,
    mw1: cute.Tensor,
    tpf: cute.CopyAtom,
    mpf: cute.Tensor,
    tpd: cute.CopyAtom,
    mpd: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nkt0: I32,
    w_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout,
    f_layout: cute.ComposedLayout,
    BN: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    EW: cutlass.Constexpr,
    SPW: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    SUB: cutlass.Constexpr,
    STK: cutlass.Constexpr,
    NUNITS: cutlass.Constexpr,
    NSPLIT: cutlass.Constexpr,
):
    wi = cute.arch.warp_idx()
    wi = cute.arch.make_warp_uniform(wi)
    lane = cute.arch.lane_idx()
    tid, _, _ = cute.arch.thread_idx()
    kt, mt, z = cute.arch.block_idx()
    SPLIT0 = EW
    TMA_WARP = EW + SPW
    MMA_WARP = EW + SPW + 1
    G = GROUP_ROWS // (BKR * SUB)
    KS = BKR // 16
    WT = UM
    PT = BN
    job = I32(0)
    ktl = kt
    if cutlass.const_expr(TWO):
        if kt >= nkt0:
            job = I32(1)
            ktl = kt - nkt0
    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tpf)
        if cutlass.const_expr(PRO == 2):
            cpasync.prefetch_descriptor(tpd)
        if job == 0:
            cpasync.prefetch_descriptor(tw0)
        elif cutlass.const_expr(TWO):
            cpasync.prefetch_descriptor(tw1)
    smem = cutlass.utils.SmemAllocator()
    rW = smem.allocate_tensor(BF16, w_layout.outer, byte_alignment=1024)
    sW = cute.make_tensor(cute.recast_ptr(rW.iterator, w_layout.inner, dtype=BF16), w_layout.outer)
    fP = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    fU = fP
    fT = fP
    if cutlass.const_expr(PRO == 2):
        fU = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
        fT = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    rPh = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPm = rPh
    rPl = rPh
    if cutlass.const_expr(not STK):
        rPm = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
        rPl = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    NP = 3 if STK else 1
    NBAR = 2 * NS + 2 * NB + 4
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    FULL = 0
    EMPTY = NS
    B16_FULL = 2 * NS
    B16_EMPTY = 2 * NS + NB
    ACC_FULL = 2 * NS + 2 * NB
    ACC_EMPTY = ACC_FULL + 2
    mb = s_mb.iterator
    TMEM_COLS = 32
    while TMEM_COLS < 2 * NP * BN:
        TMEM_COLS *= 2
    red = cute.make_tensor(cute.recast_ptr(rW.iterator, dtype=F32), cute.make_layout(UM * BN))
    if wi == 0:
        cute.arch.alloc_tmem(TMEM_COLS, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(NS):
            cute.arch.mbarrier_init(mb + FULL + i, 1)
            cute.arch.mbarrier_init(mb + EMPTY + i, 1 + SPW)
        for i in cutlass.range_constexpr(NB):
            cute.arch.mbarrier_init(mb + B16_FULL + i, SPW)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, EW)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((UM, BN)))
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    tAcc1 = cute.make_tensor(tmem_ptr + NP * BN, acc_fake.layout)
    nsp = I32(NSPLIT)
    blk0 = z * NUNITS // nsp
    nj = (z + 1) * NUNITS // nsp - blk0
    ngrp = (nj + G - 1) // G
    if wi == TMA_WARP:
        gPf = cute.local_tile(mpf, (PT, FK), (mt, None))
        tPfs, tPfg = cpasync.tma_partition(
            tpf, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPf, 0, 2)
        )
        tPus, tPug = cpasync.tma_partition(
            tpf, 0, cute.make_layout(1), cute.group_modes(fU, 0, 2), cute.group_modes(gPf, 0, 2)
        )
        gPd = cute.local_tile(mpd, (PT, FK), (mt, None))
        tPts, tPtg = cpasync.tma_partition(
            tpd, 0, cute.make_layout(1), cute.group_modes(fT, 0, 2), cute.group_modes(gPd, 0, 2)
        )
        stage_bytes = SUB * (WT * BKR * 2 + PT * FK * 4 * (3 if PRO == 2 else 1))
        npre = nj
        if npre > NS:
            npre = NS
        if job == 0:
            _produce(
                tiled_mma,
                tw0,
                mw0,
                sW,
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                mb,
                blk0,
                nj,
                npre,
                ktl,
                stage_bytes,
                KS,
                NS,
                PRO,
                FK,
                UM,
                True,
                SUB,
                PRO != 2,
            )
        elif cutlass.const_expr(TWO):
            _produce(
                tiled_mma,
                tw1,
                mw1,
                sW,
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                mb,
                blk0,
                nj,
                npre,
                ktl,
                stage_bytes,
                KS,
                NS,
                PRO,
                FK,
                UM,
                True,
                SUB,
                PRO != 2,
            )
    elif wi == MMA_WARP:
        if cutlass.const_expr(STK):
            sP3 = cute.make_tensor(
                cute.recast_ptr(rPh.iterator, p_layout.inner, dtype=BF16), p_layout.outer
            )
            uW3 = tiled_mma3.make_fragment_A(sW)
            uP3 = tiled_mma3.make_fragment_B(sP3)
            acc3_fake = tiled_mma3.make_fragment_C(tiled_mma3.partition_shape_C((UM, 3 * BN)))
            tAcc30 = cute.make_tensor(tmem_ptr, acc3_fake.layout)
            tAcc31 = cute.make_tensor(tmem_ptr + 3 * BN, acc3_fake.layout)
            for j in cutlass.range(nj):
                s = j % NS
                sb = j % NB
                g = j // G
                slot = g % 2
                accf = j % G != 0
                if j % G == 0 and g >= 2:
                    cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, (g - 2) // 2 % 2)
                cute.arch.mbarrier_wait(mb + FULL + s, j // NS % 2)
                cute.arch.mbarrier_wait(mb + B16_FULL + sb, j // NB % 2)
                for i in cutlass.range_constexpr(SUB):
                    for q in cutlass.range_constexpr(KS):
                        if cutlass.const_expr(i == 0 and q == 0):
                            tiled_mma3.set(tcgen05.Field.ACCUMULATE, accf)
                        else:
                            tiled_mma3.set(tcgen05.Field.ACCUMULATE, True)
                        pk = sb * SUB + i
                        if cutlass.const_expr(PRO != 2):
                            wa = uW3[None, None, q, s * SUB + i]
                        else:
                            wa = uW3[None, None, 0, (s * SUB + i) * KS + q]
                        if slot == 0:
                            cute.gemm(tiled_mma3, tAcc30, wa, uP3[None, None, q, pk], tAcc30)
                        else:
                            cute.gemm(tiled_mma3, tAcc31, wa, uP3[None, None, q, pk], tAcc31)
                with cute.arch.elect_one():
                    tcgen05.commit(mb + B16_EMPTY + sb)
                    tcgen05.commit(mb + EMPTY + s)
                if j % G == G - 1 or j == nj - 1:
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + ACC_FULL + slot)
        else:
            sPh = cute.make_tensor(
                cute.recast_ptr(rPh.iterator, p_layout.inner, dtype=BF16), p_layout.outer
            )
            sPm = cute.make_tensor(
                cute.recast_ptr(rPm.iterator, p_layout.inner, dtype=BF16), p_layout.outer
            )
            sPl = cute.make_tensor(
                cute.recast_ptr(rPl.iterator, p_layout.inner, dtype=BF16), p_layout.outer
            )
            uW = tiled_mma.make_fragment_A(sW)
            uP = (
                tiled_mma.make_fragment_B(sPl),
                tiled_mma.make_fragment_B(sPm),
                tiled_mma.make_fragment_B(sPh),
            )
            for j in cutlass.range(nj):
                s = j % NS
                sb = j % NB
                g = j // G
                slot = g % 2
                accf = j % G != 0
                if j % G == 0 and g >= 2:
                    cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, (g - 2) // 2 % 2)
                cute.arch.mbarrier_wait(mb + FULL + s, j // NS % 2)
                cute.arch.mbarrier_wait(mb + B16_FULL + sb, j // NB % 2)
                for i in cutlass.range_constexpr(SUB):
                    for pi in cutlass.range_constexpr(3):
                        for q in cutlass.range_constexpr(KS):
                            if cutlass.const_expr(i == 0 and pi == 0 and (q == 0)):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, accf)
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            pk = sb * SUB + i
                            if cutlass.const_expr(PRO != 2):
                                wa = uW[None, None, q, s * SUB + i]
                            else:
                                wa = uW[None, None, 0, (s * SUB + i) * KS + q]
                            if slot == 0:
                                cute.gemm(tiled_mma, tAcc0, wa, uP[pi][None, None, q, pk], tAcc0)
                            else:
                                cute.gemm(tiled_mma, tAcc1, wa, uP[pi][None, None, q, pk], tAcc1)
                with cute.arch.elect_one():
                    tcgen05.commit(mb + B16_EMPTY + sb)
                    tcgen05.commit(mb + EMPTY + s)
                if j % G == G - 1 or j == nj - 1:
                    with cute.arch.elect_one():
                        tcgen05.commit(mb + ACC_FULL + slot)
    elif wi >= SPLIT0:
        st = tid - 32 * SPLIT0
        fbase = fP.iterator.toint()
        ubase = fU.iterator.toint()
        tbase = fT.iterator.toint()
        PSTR = PT * BKR * 2 * NP
        hbase = rPh.iterator.toint()
        mbase = rPm.iterator.toint()
        lbase = rPl.iterator.toint()
        if cutlass.const_expr(STK):
            mbase = hbase + PT * BKR * 2
            lbase = hbase + 2 * PT * BKR * 2
        NIT = PT * (FK // 8) * SUB // (32 * SPW)
        assert NIT * 32 * SPW == PT * (FK // 8) * SUB  # noqa: S101
        L2E = F32(1.4426950408889634)
        for j in cutlass.range(nj):
            s = j % NS
            sb = j % NB
            cute.arch.mbarrier_wait(mb + FULL + s, j // NS % 2)
            if j >= NB:
                cute.arch.mbarrier_wait(mb + B16_EMPTY + sb, (j // NB - 1) % 2)
            fo = s * SUB * (PT * FK * 4)
            po = sb * SUB * PSTR
            if cutlass.const_expr(PRO == 2):
                rg = cute.make_rmem_tensor(cute.make_layout((8, NIT)), F32)
                ru = cute.make_rmem_tensor(cute.make_layout((8, NIT)), F32)
                rt = cute.make_rmem_tensor(cute.make_layout((8, NIT)), F32)
                for it in cutlass.range_constexpr(NIT):
                    c = st + it * 32 * SPW
                    sub = c // (PT * 4)
                    c2 = c - sub * (PT * 4)
                    r = c2 % PT
                    kc = c2 // PT
                    fso = fo + sub * (PT * FK * 4)
                    rg[None, it].store(_ldf8(fbase + fso, r, 2 * kc))
                    ru[None, it].store(_ldf8(ubase + fso, r, 2 * kc))
                    rt[None, it].store(_ldf8(tbase + fso, r, 2 * kc))
                for it in cutlass.range_constexpr(NIT):
                    c = st + it * 32 * SPW
                    sub = c // (PT * 4)
                    c2 = c - sub * (PT * 4)
                    r = c2 % PT
                    kc = c2 // PT
                    pso = po + sub * PSTR
                    pg = cute.make_rmem_tensor(cute.make_layout(8), F32)
                    pu = cute.make_rmem_tensor(cute.make_layout(8), F32)
                    for i in cutlass.range_constexpr(8):
                        g = rg[i, it]
                        sg = cute.arch.rcp_approx(
                            F32(1.0) + cute.math.exp2(-g * L2E, fastmath=True)
                        )
                        ts = rt[i, it] * sg
                        pg[i] = ts * ru[i, it] * (F32(1.0) + g * (F32(1.0) - sg))
                        pu[i] = ts * g
                    _split_st(pg.load(), hbase + pso, mbase + pso, lbase + pso, _pc_off(r, kc, BKR))
                    _split_st(
                        pu.load(),
                        hbase + pso,
                        mbase + pso,
                        lbase + pso,
                        _pc_off(r, kc + FK // 8, BKR),
                    )
            else:
                rx = cute.make_rmem_tensor(cute.make_layout((8, NIT)), F32)
                for it in cutlass.range_constexpr(NIT):
                    c = st + it * 32 * SPW
                    sub = c // (PT * 4)
                    c2 = c - sub * (PT * 4)
                    rx[None, it].store(
                        _ldf8(fbase + fo + sub * (PT * FK * 4), c2 % PT, 2 * (c2 // PT))
                    )
                for it in cutlass.range_constexpr(NIT):
                    c = st + it * 32 * SPW
                    sub = c // (PT * 4)
                    c2 = c - sub * (PT * 4)
                    pso = po + sub * PSTR
                    _split_st(
                        rx[None, it].load(),
                        hbase + pso,
                        mbase + pso,
                        lbase + pso,
                        _pc_off(c2 % PT, c2 // PT, BKR),
                    )
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + B16_FULL + sb)
                cute.arch.mbarrier_arrive(mb + EMPTY + s)
        if cutlass.const_expr(CL > 1):
            cute.arch.barrier_arrive(
                barrier_id=4,
                number_of_threads=32 * (EW + SPW),
                aligned=False,
            )
    else:
        NWG = EW // 4
        NCH = BN // EPI_C // NWG
        half = wi // 4
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI_C),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((UM, BN))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
        racc.fill(0.0)
        if cutlass.const_expr(STK):
            tLm0 = thr_ld.partition_S(
                cute.zipped_divide(cute.make_tensor(tmem_ptr + BN, acc_fake.layout), epi_tiler)
            )
            tLl0 = thr_ld.partition_S(
                cute.zipped_divide(cute.make_tensor(tmem_ptr + 2 * BN, acc_fake.layout), epi_tiler)
            )
            tLm1 = thr_ld.partition_S(
                cute.zipped_divide(cute.make_tensor(tmem_ptr + 4 * BN, acc_fake.layout), epi_tiler)
            )
            tLl1 = thr_ld.partition_S(
                cute.zipped_divide(cute.make_tensor(tmem_ptr + 5 * BN, acc_fake.layout), epi_tiler)
            )
            vm = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
            vl = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        for g in cutlass.range(ngrp):
            slot = g % 2
            cute.arch.mbarrier_wait(mb + ACC_FULL + slot, g // 2 % 2)
            if cutlass.const_expr(STK):
                for jj in cutlass.range_constexpr(NCH):
                    ci = NWG * jj + half
                    if slot == 0:
                        cute.copy(tld, tLd_s0[None, None, ci], vt)
                        cute.copy(tld, tLm0[None, None, ci], vm)
                        cute.copy(tld, tLl0[None, None, ci], vl)
                    else:
                        cute.copy(tld, tLd_s1[None, None, ci], vt)
                        cute.copy(tld, tLm1[None, None, ci], vm)
                        cute.copy(tld, tLl1[None, None, ci], vl)
                    for e in cutlass.range_constexpr(cute.size(vt)):
                        racc[e, jj] = racc[e, jj] + (vt[e] + (vm[e] + vl[e]))
            elif slot == 0:
                for jj in cutlass.range_constexpr(NCH):
                    cute.copy(tld, tLd_s0[None, None, NWG * jj + half], vt)
                    for e in cutlass.range_constexpr(cute.size(vt)):
                        racc[e, jj] = racc[e, jj] + vt[e]
            else:
                for jj in cutlass.range_constexpr(NCH):
                    cute.copy(tld, tLd_s1[None, None, NWG * jj + half], vt)
                    for e in cutlass.range_constexpr(cute.size(vt)):
                        racc[e, jj] = racc[e, jj] + vt[e]
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot)
        if cutlass.const_expr(CL > 1):
            cute.arch.barrier(
                barrier_id=4,
                number_of_threads=32 * (EW + SPW),
            )
            for jj in cutlass.range_constexpr(NCH):
                tc = tLd_c[None, None, NWG * jj + half]
                for e in cutlass.range_constexpr(cute.size(tc)):
                    c = tc[e]
                    red[c[1] * UM + c[0]] = racc[e, jj]
        else:
            if cutlass.const_expr(NSPLIT > 1):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            if job == 0:
                _store_tile(out0, racc, tLd_c, z, mt * PT, ktl * WT, half, NWG, NCH)
            elif cutlass.const_expr(TWO):
                _store_tile(out1, racc, tLd_c, z, mt * PT, ktl * WT, half, NWG, NCH)
    if cutlass.const_expr(CL > 1):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wi < EW:
            if cutlass.const_expr(NSPLIT > CL):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            if job == 0:
                _cluster_reduce(red, out0, z % CL, z // CL, ktl * WT, mt * PT, tid, EW, BN, CL)
            elif cutlass.const_expr(TWO):
                _cluster_reduce(red, out1, z % CL, z // CL, ktl * WT, mt * PT, tid, EW, BN, CL)
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
    cute.arch.barrier()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)
    cute.arch.griddepcontrol_wait()


@cute.jit
def _cluster_reduce(
    red: cute.Tensor,
    out: cute.Tensor,
    rank,
    grp,
    k0,
    m0,
    tid,
    EW: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    CL: cutlass.Constexpr,
):
    M = out.shape[1]
    KO = out.shape[2]
    E4 = UM * BN // 4
    v0 = rank * E4 // CL
    v1 = (rank + 1) * E4 // CL
    base = red.iterator.toint()
    buf = cute.make_rmem_tensor(cute.make_layout((4, CL)), F32)
    acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for v in cutlass.range(v0 + tid, v1, 32 * EW):
        f = v * 4
        cc = f // UM
        ll = f - cc * UM
        lp = cute.make_ptr(F32, base + f * 4, cute.AddressSpace.smem, assumed_align=16)
        for q in cutlass.range_constexpr(CL):
            rp = cute.arch.map_dsmem_ptr(lp, q)
            cute.autovec_copy(cute.make_tensor(rp, cute.make_layout(4)), buf[None, q])
        acc.store(buf[None, 0].load())
        for q in cutlass.range_constexpr(1, CL):
            acc.store(acc.load() + buf[None, q].load())
        mm = m0 + cc
        kk = k0 + ll
        if mm < M and kk < KO:
            off = I64(grp) * I64(out.stride[0]) + I64(mm) * I64(out.stride[1]) + I64(kk)
            _st4(out, off, acc.load())


@cute.jit
def _store_tile(
    out: cute.Tensor,
    racc: cute.Tensor,
    tLd_c: cute.Tensor,
    z,
    m0,
    k0,
    half,
    NWG: cutlass.Constexpr,
    NCH: cutlass.Constexpr,
):
    M = out.shape[1]
    KO = out.shape[2]
    lds = I64(out.stride[1])
    for jj in cutlass.range_constexpr(NCH):
        c = tLd_c[None, None, NWG * jj + half][0]
        kk = k0 + c[0]
        mm = m0 + c[1]
        if kk < KO and mm < M:
            off = I64(z) * I64(out.stride[0]) + I64(mm) * lds + I64(kk)
            dst = cute.make_tensor(
                cute.make_ptr(F32, out.iterator.toint() + off * 4, out.memspace, assumed_align=4),
                cute.make_layout(EPI_C, stride=lds),
            )
            cute.autovec_copy(racc[None, jj], dst)


@cute.jit
def gemm_host(
    w0: cute.Tensor,
    w1: cute.Tensor,
    pf: cute.Tensor,
    pd: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    stream,
    BN: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    EW: cutlass.Constexpr,
    SPW: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    SUB: cutlass.Constexpr,
    STK: cutlass.Constexpr,
    NUNITS: cutlass.Constexpr,
    NSPLIT: cutlass.Constexpr,
):
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.MN, OperandMajorMode.K, F32, tcgen05.CtaGroup.ONE, (UM, BN)
    )
    tiled_mma3 = tiled_mma
    KS = BKR // 16
    WKB = BKR if PRO != 2 else 16
    w_layout = sm100_utils.make_smem_layout_a(
        tiled_mma, (UM, BN, WKB), BF16, NS * SUB * (KS if PRO == 2 else 1)
    )
    p_layout = sm100_utils.make_smem_layout_b(tiled_mma, (UM, BN, BKR), BF16, NB * SUB)
    if cutlass.const_expr(STK):
        tiled_mma3 = sm100_utils.make_trivial_tiled_mma(
            BF16,
            BF16,
            OperandMajorMode.MN,
            OperandMajorMode.K,
            F32,
            tcgen05.CtaGroup.ONE,
            (UM, 3 * BN),
        )
        p_layout = sm100_utils.make_smem_layout_b(tiled_mma3, (UM, 3 * BN, BKR), BF16, NB * SUB)
    f_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, FK), F32, NS * SUB)
    f_one = sm100_utils.make_smem_layout(OperandMajorMode.K, (BN, FK), F32, 1)
    w_one = cute.slice_(w_layout, (None, None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
    tw0, mw0 = cute.nvgpu.make_tiled_tma_atom_A(op, w0, w_one, (UM, BN, WKB), tiled_mma)
    tw1, mw1 = cute.nvgpu.make_tiled_tma_atom_A(op, w1, w_one, (UM, BN, WKB), tiled_mma)
    tpf, mpf = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pf, cute.slice_(f_one, (None, None, 0)), (BN, FK)
    )
    tpd, mpd = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pd, cute.slice_(f_one, (None, None, 0)), (BN, FK)
    )
    K0 = w0.shape[0]
    _N = w0.shape[1]
    M = pf.shape[0]
    nkt0 = (K0 + UM - 1) // UM
    nkt = nkt0
    if cutlass.const_expr(TWO):
        nkt = nkt0 + (w1.shape[0] + UM - 1) // UM
    nmt = (M + BN - 1) // BN
    gemm_kernel(
        tiled_mma,
        tiled_mma3,
        tw0,
        mw0,
        tw1,
        mw1,
        tpf,
        mpf,
        tpd,
        mpd,
        out0,
        out1,
        I32(nkt0),
        w_layout,
        p_layout,
        f_layout,
        BN,
        BKR,
        NS,
        NB,
        EW,
        SPW,
        TWO,
        CL,
        PRO,
        SUB,
        STK,
        NUNITS,
        NSPLIT,
    ).launch(
        grid=(nkt, nmt, NSPLIT),
        block=(32 * (EW + SPW + 2), 1, 1),
        cluster=(1, 1, CL),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=1,
    )


NWK = 16
SO_PITCH = 260


@cute.jit
def _split_st4(x, ph, pm, pl, off):
    _st_pieces(ph, pm, pl, off, x, 2)


@cute.jit
def _ldf4s64(base, r, q):
    v = cute.make_rmem_tensor(cute.make_layout(4), F32)
    _ldf4(base + r * 64 + ((q ^ r >> 1 & 3) << 4), v)
    return v.load()


@cute.jit
def _drain_chunk(
    tld: cute.TiledCopy,
    tLd_s0: cute.Tensor,
    tLd_s1: cute.Tensor,
    racc: cute.Tensor,
    vt: cute.Tensor,
    mb,
    gp,
    lane,
    wg,
    C: cutlass.Constexpr,
    G: cutlass.Constexpr,
    ACC_FULL: cutlass.Constexpr,
    ACC_EMPTY: cutlass.Constexpr,
):
    slot = gp % 2
    if cutlass.const_expr(C == 0):
        cute.arch.mbarrier_wait(mb + ACC_FULL + slot, gp // 2 % 2)
    if slot == 0:
        cute.copy(tld, tLd_s0[None, None, 4 * C + wg], vt)
    else:
        cute.copy(tld, tLd_s1[None, None, 4 * C + wg], vt)
    cute.arch.fence_view_async_tmem_load()
    for e in cutlass.range_constexpr(cute.size(vt)):
        racc[e, C] = racc[e, C] + vt[e]
    if cutlass.const_expr(C == G - 1):
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot)


@cute.jit
def _drain_chunk_p(
    tld: cute.TiledCopy,
    tLd_s0: cute.Tensor,
    tLd_s1: cute.Tensor,
    racc: cute.Tensor,
    vt: cute.Tensor,
    mb,
    gp,
    lane,
    wg,
    C: cutlass.Constexpr,
    G: cutlass.Constexpr,
    ACC_FULL: cutlass.Constexpr,
    ACC_EMPTY: cutlass.Constexpr,
):
    slot = gp % 2
    if cutlass.const_expr(C == 0):
        cute.arch.mbarrier_wait(mb + ACC_FULL + slot, gp // 2 % 2)
    if slot == 0:
        cute.copy(tld, tLd_s0[None, None, 4 * C + wg], vt)
    else:
        cute.copy(tld, tLd_s1[None, None, 4 * C + wg], vt)
    cute.arch.fence_view_async_tmem_load()
    for e in cutlass.range_constexpr(0, cute.size(vt), 2):
        racc[e, C], racc[e + 1, C] = cute.arch.add_packed_f32x2(
            (racc[e, C], racc[e + 1, C]), (vt[e], vt[e + 1])
        )
    if cutlass.const_expr(C == G - 1):
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot)


@cute.jit
def _produce_ns(
    tiled_mma: cute.TiledMma,
    twj: cute.CopyAtom,
    mwj: cute.Tensor,
    sW: cute.Tensor,
    tpf: cute.CopyAtom,
    tpd: cute.CopyAtom,
    tPfg: cute.Tensor,
    tPfs: cute.Tensor,
    tPug: cute.Tensor,
    tPus: cute.Tensor,
    tPtg: cute.Tensor,
    tPts: cute.Tensor,
    tpg: cute.CopyAtom,
    tPgg: cute.Tensor,
    tpk: cute.CopyAtom,
    tPkg: cute.Tensor,
    tpv: cute.CopyAtom,
    tPvg: cute.Tensor,
    hq,
    gwb,
    mb,
    blk0,
    nj,
    ktl,
    w_bytes,
    f_bytes,
    KS: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    FKc: cutlass.Constexpr,
    BW: cutlass.Constexpr,
):
    WFULL = 0
    WEMPTY = NS
    FFULL = 2 * NS
    FEMPTY = 2 * NS + NF
    gW = tiled_mma.get_slice(0).partition_B(cute.local_tile(mwj, (BW, 16), (ktl, None)))
    tWs, tWg = cpasync.tma_partition(
        twj, 0, cute.make_layout(1), cute.group_modes(sW, 0, 3), cute.group_modes(gW, 0, 3)
    )
    nw0 = nj
    if nw0 > NS:
        nw0 = I32(NS)
    nf0 = nj
    if nf0 > NF:
        nf0 = I32(NF)
    for j in cutlass.range(nw0):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mb + WFULL + j, w_bytes)
        _w_stage(twj, tWg, tWs, blk0 + j, j, mb + WFULL + j, KS, PRO, FKc)
    cute.arch.griddepcontrol_wait()
    for j in cutlass.range(nf0):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mb + FFULL + j, f_bytes)
        if cutlass.const_expr(PRO == 3):
            _act_stage_qkv(
                tpf,
                tPfg,
                tpg,
                tPgg,
                tpk,
                tPkg,
                tpv,
                tPvg,
                tPfs,
                blk0 + j,
                j,
                mb + FFULL + j,
                hq,
                gwb,
                FKc,
            )
        else:
            _act_stage(
                tpf, tpd, tPfg, tPfs, tPug, tPus, tPtg, tPts, blk0 + j, j, mb + FFULL + j, PRO, FKc
            )
    for j in cutlass.range(nj):
        f = j + NF
        if f < nj:
            s = f % NF
            cute.arch.mbarrier_wait(mb + FEMPTY + s, (f // NF - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + FFULL + s, f_bytes)
            if cutlass.const_expr(PRO == 3):
                _act_stage_qkv(
                    tpf,
                    tPfg,
                    tpg,
                    tPgg,
                    tpk,
                    tPkg,
                    tpv,
                    tPvg,
                    tPfs,
                    blk0 + f,
                    s,
                    mb + FFULL + s,
                    hq,
                    gwb,
                    FKc,
                )
            else:
                _act_stage(
                    tpf,
                    tpd,
                    tPfg,
                    tPfs,
                    tPug,
                    tPus,
                    tPtg,
                    tPts,
                    blk0 + f,
                    s,
                    mb + FFULL + s,
                    PRO,
                    FKc,
                )
        b = j + NS
        if b < nj:
            s = b % NS
            cute.arch.mbarrier_wait(mb + WEMPTY + s, (b // NS - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + WFULL + s, w_bytes)
            _w_stage(twj, tWg, tWs, blk0 + b, s, mb + WFULL + s, KS, PRO, FKc)


@cute.kernel
def gemm_ns_kernel(
    tiled_mma: cute.TiledMma,
    tw0: cute.CopyAtom,
    mw0: cute.Tensor,
    tw1: cute.CopyAtom,
    mw1: cute.Tensor,
    tpf: cute.CopyAtom,
    mpf: cute.Tensor,
    tpd: cute.CopyAtom,
    mpd: cute.Tensor,
    tpg: cute.CopyAtom,
    mpg: cute.Tensor,
    tpk: cute.CopyAtom,
    mpk: cute.Tensor,
    tpv: cute.CopyAtom,
    mpv: cute.Tensor,
    hq: I32,
    gwb: I32,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nkt0: I32,
    mdp: I32,
    w_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout,
    f_layout: cute.ComposedLayout,
    BW: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    FKN: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    NUNITS: cutlass.Constexpr,
    NSPLIT: cutlass.Constexpr,
    CL: cutlass.Constexpr = 1,
    DPS: cutlass.Constexpr = False,
    ES: cutlass.Constexpr = False,
):
    wi = cute.arch.warp_idx()
    wi = cute.arch.make_warp_uniform(wi)
    lane = cute.arch.lane_idx()
    tid, _, _ = cute.arch.thread_idx()
    kt, mt, z = cute.arch.block_idx()
    nsp = I32(NSPLIT)
    sk = I32(0)
    if cutlass.const_expr(DPS):
        if mt >= mdp:
            q = mt - mdp
            mt = mdp + q // nsp
            z = q - q // nsp * nsp
            sk = I32(1)
        else:
            nsp = I32(1)
    TMA_WARP = NWK
    MMA_WARP = NWK + 1
    G = GROUP_ROWS // BKR
    KS = BKR // 16
    NCH = BW // EPI_C // 4
    job = I32(0)
    ktl = kt
    if cutlass.const_expr(TWO):
        if kt >= nkt0:
            job = I32(1)
            ktl = kt - nkt0
    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tpf)
        if cutlass.const_expr(PRO == 2):
            cpasync.prefetch_descriptor(tpd)
        if cutlass.const_expr(PRO == 3):
            cpasync.prefetch_descriptor(tpg)
            cpasync.prefetch_descriptor(tpk)
            cpasync.prefetch_descriptor(tpv)
        if job == 0:
            cpasync.prefetch_descriptor(tw0)
        elif cutlass.const_expr(TWO):
            cpasync.prefetch_descriptor(tw1)
    smem = cutlass.utils.SmemAllocator()
    rW = smem.allocate_tensor(BF16, w_layout.outer, byte_alignment=1024)
    sW = cute.make_tensor(cute.recast_ptr(rW.iterator, w_layout.inner, dtype=BF16), w_layout.outer)
    fP = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    fU = fP
    fT = fP
    if cutlass.const_expr(PRO == 2):
        fU = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
        fT = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    rPh = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPm = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPl = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    NBAR = 2 * NS + 2 * NF + 2 * NB + 4
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    WFULL = 0
    WEMPTY = NS
    FFULL = 2 * NS
    FEMPTY = 2 * NS + NF
    B16_FULL = 2 * NS + 2 * NF
    B16_EMPTY = B16_FULL + NB
    ACC_FULL = B16_EMPTY + NB
    ACC_EMPTY = ACC_FULL + 2
    mb = s_mb.iterator
    TMEM_COLS = 32
    while TMEM_COLS < 2 * BW:
        TMEM_COLS *= 2
    if wi == 0:
        cute.arch.alloc_tmem(TMEM_COLS, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(NS):
            cute.arch.mbarrier_init(mb + WFULL + i, 1)
            cute.arch.mbarrier_init(mb + WEMPTY + i, 1)
        for i in cutlass.range_constexpr(NF):
            cute.arch.mbarrier_init(mb + FFULL + i, 1)
            cute.arch.mbarrier_init(mb + FEMPTY + i, NWK)
        for i in cutlass.range_constexpr(NB):
            cute.arch.mbarrier_init(mb + B16_FULL + i, NWK)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, NWK)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((UM, BW)))
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    tAcc1 = cute.make_tensor(tmem_ptr + BW, acc_fake.layout)
    blk0 = z * NUNITS // nsp
    nj = (z + 1) * NUNITS // nsp - blk0
    ngrp = (nj + G - 1) // G
    if wi == TMA_WARP:
        gPf = cute.local_tile(mpf, (UM, FKN), (mt, None))
        tPfs, tPfg = cpasync.tma_partition(
            tpf, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPf, 0, 2)
        )
        tPus, tPug = cpasync.tma_partition(
            tpf, 0, cute.make_layout(1), cute.group_modes(fU, 0, 2), cute.group_modes(gPf, 0, 2)
        )
        gPd = cute.local_tile(mpd, (UM, FKN), (mt, None))
        tPts, tPtg = cpasync.tma_partition(
            tpd, 0, cute.make_layout(1), cute.group_modes(fT, 0, 2), cute.group_modes(gPd, 0, 2)
        )
        gPg = cute.local_tile(mpg, (UM, FKN), (mt, None))
        _gs, tPgg = cpasync.tma_partition(
            tpg, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPg, 0, 2)
        )
        gPk = cute.local_tile(mpk, (UM, FKN), (mt, None))
        _ks, tPkg = cpasync.tma_partition(
            tpk, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPk, 0, 2)
        )
        gPv = cute.local_tile(mpv, (UM, FKN), (mt, None, None))
        _vs, tPvg = cpasync.tma_partition(
            tpv, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPv, 0, 2)
        )
        w_bytes = BW * BKR * 2
        f_bytes = UM * FKN * 4 * (3 if PRO == 2 else 1)
        if job == 0:
            _produce_ns(
                tiled_mma,
                tw0,
                mw0,
                sW,
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                tpg,
                tPgg,
                tpk,
                tPkg,
                tpv,
                tPvg,
                hq,
                gwb,
                mb,
                blk0,
                nj,
                ktl,
                w_bytes,
                f_bytes,
                KS,
                NS,
                NF,
                PRO,
                FKN,
                BW,
            )
        elif cutlass.const_expr(TWO):
            _produce_ns(
                tiled_mma,
                tw1,
                mw1,
                sW,
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                tpg,
                tPgg,
                tpk,
                tPkg,
                tpv,
                tPvg,
                hq,
                gwb,
                mb,
                blk0,
                nj,
                ktl,
                w_bytes,
                f_bytes,
                KS,
                NS,
                NF,
                PRO,
                FKN,
                BW,
            )
    elif wi == MMA_WARP:
        sPh = cute.make_tensor(
            cute.recast_ptr(rPh.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPm = cute.make_tensor(
            cute.recast_ptr(rPm.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPl = cute.make_tensor(
            cute.recast_ptr(rPl.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        uW = tiled_mma.make_fragment_B(sW)
        uP = (
            tiled_mma.make_fragment_A(sPl),
            tiled_mma.make_fragment_A(sPm),
            tiled_mma.make_fragment_A(sPh),
        )
        for j in cutlass.range(nj):
            s = j % NS
            sb = j % NB
            g = j // G
            slot = g % 2
            accf = j % G != 0
            if j % G == 0 and g >= 2:
                cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, (g - 2) // 2 % 2)
            cute.arch.mbarrier_wait(mb + WFULL + s, j // NS % 2)
            cute.arch.mbarrier_wait(mb + B16_FULL + sb, j // NB % 2)
            for pi in cutlass.range_constexpr(3):
                for q in cutlass.range_constexpr(KS):
                    if cutlass.const_expr(pi == 0 and q == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, accf)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    if slot == 0:
                        cute.gemm(
                            tiled_mma,
                            tAcc0,
                            uP[pi][None, None, q, sb],
                            uW[None, None, 0, s * KS + q],
                            tAcc0,
                        )
                    else:
                        cute.gemm(
                            tiled_mma,
                            tAcc1,
                            uP[pi][None, None, q, sb],
                            uW[None, None, 0, s * KS + q],
                            tAcc1,
                        )
            with cute.arch.elect_one():
                tcgen05.commit(mb + B16_EMPTY + sb)
                tcgen05.commit(mb + WEMPTY + s)
            if j % G == G - 1 or j == nj - 1:
                with cute.arch.elect_one():
                    tcgen05.commit(mb + ACC_FULL + slot)
    elif wi < NWK:
        wg = wi // 4
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI_C),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((UM, BW))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
        racc.fill(0.0)
        fbase = fP.iterator.toint()
        ubase = fU.iterator.toint()
        tbase = fT.iterator.toint()
        hbase = rPh.iterator.toint()
        mbase = rPm.iterator.toint()
        lbase = rPl.iterator.toint()
        L2E = F32(1.4426950408889634)
        r = tid % UM
        kc = tid // UM
        LAG = NB + G - 1
        for jb in cutlass.range(ngrp):
            for c in cutlass.range_constexpr(G):
                j = jb * G + c
                if j < nj:
                    s = j % NF
                    sb = j % NB
                    cute.arch.mbarrier_wait(mb + FFULL + s, j // NF % 2)
                    if cutlass.const_expr(not ((PRO == 3 or PRO == 0) and ES)):
                        if j >= NB:
                            cute.arch.mbarrier_wait(mb + B16_EMPTY + sb, (j // NB - 1) % 2)
                    if j >= LAG:
                        _drain_chunk_p(
                            tld,
                            tLd_s0,
                            tLd_s1,
                            racc,
                            vt,
                            mb,
                            jb + (c - LAG - (c - LAG) % G) // G,
                            lane,
                            wg,
                            (c - LAG) % G,
                            G,
                            ACC_FULL,
                            ACC_EMPTY,
                        )
                    fo = s * (UM * FKN * 4)
                    po = sb * (UM * BKR * 2)
                    if cutlass.const_expr(PRO == 2):
                        rg = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        ru = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        rt = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        rg.store(_ldf4s64(fbase + fo, r, kc))
                        ru.store(_ldf4s64(ubase + fo, r, kc))
                        rt.store(_ldf4s64(tbase + fo, r, kc))
                        pg = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        pu = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        for i in cutlass.range_constexpr(4):
                            gg = rg[i]
                            sg = cute.arch.rcp_approx(
                                F32(1.0) + cute.math.exp2(-gg * L2E, fastmath=True)
                            )
                            ts = rt[i] * sg
                            pg[i] = ts * ru[i] * (F32(1.0) + gg * (F32(1.0) - sg))
                            pu[i] = ts * gg
                        sw = r >> 1 & 3
                        og = r * 64 + ((kc >> 1 ^ sw) << 4) + (kc & 1) * 8
                        ou = r * 64 + (((kc >> 1) + 2 ^ sw) << 4) + (kc & 1) * 8
                        _split_st4(pg.load(), hbase + po, mbase + po, lbase + po, og)
                        _split_st4(pu.load(), hbase + po, mbase + po, lbase + po, ou)
                    elif cutlass.const_expr((PRO == 3 or PRO == 0) and ES):
                        sp = _split3(_ldf8(fbase + fo, r, 2 * kc))
                        if j >= NB:
                            cute.arch.mbarrier_wait(mb + B16_EMPTY + sb, (j // NB - 1) % 2)
                        _st_split(sp, hbase + po, mbase + po, lbase + po, _pc_off(r, kc, BKR), 4)
                    else:
                        _split_st(
                            _ldf8(fbase + fo, r, 2 * kc),
                            hbase + po,
                            mbase + po,
                            lbase + po,
                            _pc_off(r, kc, BKR),
                        )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + B16_FULL + sb)
                        cute.arch.mbarrier_arrive(mb + FEMPTY + s)
        t0 = nj - LAG
        if t0 < 0:
            t0 = I32(0)
        for gp in cutlass.range(t0 // G, ngrp):
            for c in cutlass.range_constexpr(G):
                if gp * G + c >= t0:
                    _drain_chunk_p(
                        tld, tLd_s0, tLd_s1, racc, vt, mb, gp, lane, wg, c, G, ACC_FULL, ACC_EMPTY
                    )
        if cutlass.const_expr(NSPLIT > CL):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * NWK)
        sbase = rW.iterator.toint()
        for jj in cutlass.range_constexpr(NCH):
            cc = tLd_c[None, None, 4 * jj + wg][0]
            dst = cute.make_tensor(
                cute.make_ptr(
                    F32,
                    sbase + (cc[0] * SO_PITCH + cc[1]) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(EPI_C),
            )
            cute.autovec_copy(racc[None, jj], dst)
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * NWK)
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(DPS):
            if sk == 0:
                _store_staged(out0, sbase, z, mt * UM, ktl * BW, wi, lane, BW)
            else:
                _store_staged(out1, sbase, z, mt * UM, ktl * BW, wi, lane, BW)
        elif cutlass.const_expr(CL == 1):
            if job == 0:
                _store_staged(out0, sbase, z, mt * UM, ktl * BW, wi, lane, BW)
            elif cutlass.const_expr(TWO):
                _store_staged(out1, sbase, z, mt * UM, ktl * BW, wi, lane, BW)
    if cutlass.const_expr(CL > 1):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wi < NWK:
            if job == 0:
                _ns_cluster_reduce(
                    out0, rW.iterator.toint(), z % CL, z // CL, mt * UM, ktl * BW, tid, BW, CL
                )
            elif cutlass.const_expr(TWO):
                _ns_cluster_reduce(
                    out1, rW.iterator.toint(), z % CL, z // CL, mt * UM, ktl * BW, tid, BW, CL
                )
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
    cute.arch.barrier()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)
    cute.arch.griddepcontrol_wait()


@cute.jit
def _ns_cluster_reduce(
    out: cute.Tensor,
    sbase,
    rank,
    zo,
    m0,
    k0,
    tid,
    BW: cutlass.Constexpr,
    CL: cutlass.Constexpr,
    PST: cutlass.Constexpr = 1,
    poff=0,
):
    M = out.shape[1]
    KO = out.shape[2]
    C4 = BW // 4
    E4 = UM * C4
    v0 = rank * E4 // CL
    v1 = (rank + 1) * E4 // CL
    buf = cute.make_rmem_tensor(cute.make_layout((4, CL)), F32)
    acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for v in cutlass.range(v0 + tid, v1, 32 * NWK):
        row = v // C4
        col = (v - row * C4) * 4
        lp = cute.make_ptr(
            F32, sbase + (row * SO_PITCH + col) * 4, cute.AddressSpace.smem, assumed_align=16
        )
        for q in cutlass.range_constexpr(CL):
            rp = cute.arch.map_dsmem_ptr(lp, q * PST + poff)
            cute.autovec_copy(cute.make_tensor(rp, cute.make_layout(4)), buf[None, q])
        acc.store(buf[None, 0].load())
        for q in cutlass.range_constexpr(1, CL):
            acc.store(acc.load() + buf[None, q].load())
        mm = m0 + row
        kk = k0 + col
        if mm < M and kk < KO:
            off = I64(zo) * I64(out.stride[0]) + I64(mm) * I64(out.stride[1]) + I64(kk)
            _st4(out, off, acc.load())


@cute.jit
def _store_staged(out: cute.Tensor, sbase, z, m0, k0, wi, lane, BW: cutlass.Constexpr):
    M = out.shape[1]
    KO = out.shape[2]
    RW = UM // NWK
    for rr in cutlass.range_constexpr(RW):
        row = wi * RW + rr
        mm = m0 + row
        for h in cutlass.range_constexpr(BW // 128):
            col = h * 128 + lane * 4
            kk = k0 + col
            if mm < M and kk < KO:
                v = cute.make_rmem_tensor(cute.make_layout(4), F32)
                _ldf4(sbase + (row * SO_PITCH + col) * 4, v)
                off = I64(z) * I64(out.stride[0]) + I64(mm) * I64(out.stride[1]) + I64(kk)
                dst = cute.make_tensor(
                    cute.make_ptr(
                        F32, out.iterator.toint() + off * 4, out.memspace, assumed_align=16
                    ),
                    cute.make_layout(4),
                )
                cute.autovec_copy(v, dst)


@cute.jit
def gemm_ns_host(
    w0: cute.Tensor,
    w1: cute.Tensor,
    pf: cute.Tensor,
    pd: cute.Tensor,
    pg: cute.Tensor,
    pk: cute.Tensor,
    pv: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    hq: I32,
    stream,
    BW: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    NUNITS: cutlass.Constexpr,
    NSPLIT: cutlass.Constexpr,
    CL: cutlass.Constexpr = 1,
    mdp: I32 = 0,
    DPS: cutlass.Constexpr = False,
    ES: cutlass.Constexpr = False,
):
    BKR = 32
    FKN = 16 if PRO == 2 else 32
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.K, OperandMajorMode.MN, F32, tcgen05.CtaGroup.ONE, (UM, BW)
    )
    KS = BKR // 16
    w_layout = sm100_utils.make_smem_layout_b(tiled_mma, (UM, BW, 16), BF16, NS * KS)
    p_layout = sm100_utils.make_smem_layout_a(tiled_mma, (UM, BW, BKR), BF16, NB)
    f_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (UM, FKN), F32, NF)
    f_one = sm100_utils.make_smem_layout(OperandMajorMode.K, (UM, FKN), F32, 1)
    w_one = cute.slice_(w_layout, (None, None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
    tw0, mw0 = cute.nvgpu.make_tiled_tma_atom_B(op, w0, w_one, (UM, BW, 16), tiled_mma)
    tw1, mw1 = cute.nvgpu.make_tiled_tma_atom_B(op, w1, w_one, (UM, BW, 16), tiled_mma)
    tpf, mpf = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pf, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    tpd, mpd = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pd, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    tpg, mpg = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pg, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    tpk, mpk = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pk, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    pvm = cute.make_tensor(pv.iterator, cute.select(pv.layout, mode=[1, 2, 0]))
    tpv, mpv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pvm, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    K0 = w0.shape[0]
    _N = w0.shape[1]
    M = pf.shape[0]
    nkt0 = (K0 + BW - 1) // BW
    nkt = nkt0
    if cutlass.const_expr(TWO):
        nkt = nkt0 + (w1.shape[0] + BW - 1) // BW
    nmt = (M + UM - 1) // UM
    gemm_ns_kernel(
        tiled_mma,
        tw0,
        mw0,
        tw1,
        mw1,
        tpf,
        mpf,
        tpd,
        mpd,
        tpg,
        mpg,
        tpk,
        mpk,
        tpv,
        mpv,
        hq,
        I32(pg.shape[1] // DH),
        out0,
        out1,
        I32(nkt0),
        mdp,
        w_layout,
        p_layout,
        f_layout,
        BW,
        BKR,
        FKN,
        NS,
        NF,
        NB,
        TWO,
        PRO,
        NUNITS,
        NSPLIT,
        CL,
        DPS,
        ES,
    ).launch(
        grid=(nkt, mdp + (nmt - mdp) * NSPLIT, 1) if DPS else (nkt, nmt, NSPLIT),
        block=(32 * (NWK + 2), 1, 1),
        cluster=(1, 1, CL),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=1,
    )


@cute.jit
def _produce_2c(
    tiled_mma: cute.TiledMma,
    twj: cute.CopyAtom,
    mwj: cute.Tensor,
    sW: cute.Tensor,
    tpf: cute.CopyAtom,
    tpd: cute.CopyAtom,
    tPfg: cute.Tensor,
    tPfs: cute.Tensor,
    tPug: cute.Tensor,
    tPus: cute.Tensor,
    tPtg: cute.Tensor,
    tPts: cute.Tensor,
    mb,
    blk0,
    nj,
    ktl,
    w_bytes,
    f_bytes,
    KS: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    FKc: cutlass.Constexpr,
    BW: cutlass.Constexpr,
    lead,
):
    WFULL = 0
    WEMPTY = NS
    FFULL = 2 * NS
    FEMPTY = 2 * NS + NF
    gW = tiled_mma.get_slice(cute.arch.block_idx_in_cluster() % 2).partition_B(
        cute.local_tile(mwj, (BW, 16), (ktl, None))
    )
    tWs, tWg = cpasync.tma_partition(
        twj, 0, cute.make_layout(1), cute.group_modes(sW, 0, 3), cute.group_modes(gW, 0, 3)
    )
    nw0 = nj
    if nw0 > NS:
        nw0 = I32(NS)
    nf0 = nj
    if nf0 > NF:
        nf0 = I32(NF)
    for j in cutlass.range(nw0):
        if lead:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + WFULL + j, 2 * w_bytes)
        _w_stage(twj, tWg, tWs, blk0 + j, j, mb + WFULL + j, KS, PRO, FKc)
    cute.arch.griddepcontrol_wait()
    for j in cutlass.range(nf0):
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mb + FFULL + j, f_bytes)
        _act_stage(
            tpf, tpd, tPfg, tPfs, tPug, tPus, tPtg, tPts, blk0 + j, j, mb + FFULL + j, PRO, FKc
        )
    for j in cutlass.range(nj):
        f = j + NF
        if f < nj:
            s = f % NF
            cute.arch.mbarrier_wait(mb + FEMPTY + s, (f // NF - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mb + FFULL + s, f_bytes)
            _act_stage(
                tpf, tpd, tPfg, tPfs, tPug, tPus, tPtg, tPts, blk0 + f, s, mb + FFULL + s, PRO, FKc
            )
        b = j + NS
        if b < nj:
            s = b % NS
            cute.arch.mbarrier_wait(mb + WEMPTY + s, (b // NS - 1) % 2)
            if lead:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + WFULL + s, 2 * w_bytes)
            _w_stage(twj, tWg, tWs, blk0 + b, s, mb + WFULL + s, KS, PRO, FKc)


@cute.kernel
def gemm_2c_kernel(
    tiled_mma: cute.TiledMma,
    tw0: cute.CopyAtom,
    mw0: cute.Tensor,
    tw1: cute.CopyAtom,
    mw1: cute.Tensor,
    tpf: cute.CopyAtom,
    mpf: cute.Tensor,
    tpd: cute.CopyAtom,
    mpd: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nkt0: I32,
    nunits: I32,
    nsplit: I32,
    mdp: I32,
    w_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout,
    f_layout: cute.ComposedLayout,
    BW: cutlass.Constexpr,
    BKR: cutlass.Constexpr,
    FKN: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    DPS: cutlass.Constexpr = False,
    CL: cutlass.Constexpr = 1,
):
    wi = cute.arch.warp_idx()
    wi = cute.arch.make_warp_uniform(wi)
    lane = cute.arch.lane_idx()
    tid, _, _ = cute.arch.thread_idx()
    bx, by, z = cute.arch.block_idx()
    crank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    rank = crank % 2
    pbase = crank - rank
    lead = rank == 0
    lead_cnt = I32(1) - rank
    cmask = I32(3) << pbase
    nsp = nsplit
    sk = I32(0)
    if cutlass.const_expr(DPS):
        if by >= mdp:
            q = by - mdp
            by = mdp + q // nsplit
            z = q - q // nsplit * nsplit
            sk = I32(1)
        else:
            nsp = I32(1)
    kt = bx // 2
    mt = by * 2 + rank
    TMA_WARP = NWK
    MMA_WARP = NWK + 1
    G = GROUP_ROWS // BKR
    KS = BKR // 16
    NCH = BW // EPI_C // 4
    job = I32(0)
    ktl = kt
    if cutlass.const_expr(TWO):
        if kt >= nkt0:
            job = I32(1)
            ktl = kt - nkt0
    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tpf)
        if cutlass.const_expr(PRO == 2):
            cpasync.prefetch_descriptor(tpd)
        if job == 0:
            cpasync.prefetch_descriptor(tw0)
        elif cutlass.const_expr(TWO):
            cpasync.prefetch_descriptor(tw1)
    smem = cutlass.utils.SmemAllocator()
    rW = smem.allocate_tensor(BF16, w_layout.outer, byte_alignment=1024)
    sW = cute.make_tensor(cute.recast_ptr(rW.iterator, w_layout.inner, dtype=BF16), w_layout.outer)
    fP = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    fU = fP
    fT = fP
    if cutlass.const_expr(PRO == 2):
        fU = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
        fT = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    rPh = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPm = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPl = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    NBAR = 2 * NS + 2 * NF + 2 * NB + 4
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    WFULL = 0
    WEMPTY = NS
    FFULL = 2 * NS
    FEMPTY = 2 * NS + NF
    B16_FULL = 2 * NS + 2 * NF
    B16_EMPTY = B16_FULL + NB
    ACC_FULL = B16_EMPTY + NB
    ACC_EMPTY = ACC_FULL + 2
    mb = s_mb.iterator
    TMEM_COLS = 32
    while TMEM_COLS < 2 * BW:
        TMEM_COLS *= 2
    if tid == 0:
        for i in cutlass.range_constexpr(NS):
            cute.arch.mbarrier_init(mb + WFULL + i, 1)
            cute.arch.mbarrier_init(mb + WEMPTY + i, 1)
        for i in cutlass.range_constexpr(NF):
            cute.arch.mbarrier_init(mb + FFULL + i, 1)
            cute.arch.mbarrier_init(mb + FEMPTY + i, NWK)
        for i in cutlass.range_constexpr(NB):
            cute.arch.mbarrier_init(mb + B16_FULL + i, NWK + lead_cnt)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, NWK + lead_cnt)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive_relaxed()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.alloc_tmem(TMEM_COLS, s_tm.iterator, is_two_cta=True)
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((UM, BW)))
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    tAcc1 = cute.make_tensor(tmem_ptr + BW, acc_fake.layout)
    blk0 = z * nunits // nsp
    nj = (z + 1) * nunits // nsp - blk0
    ngrp = (nj + G - 1) // G
    if wi == TMA_WARP:
        gPf = cute.local_tile(mpf, (UM, FKN), (mt, None))
        tPfs, tPfg = cpasync.tma_partition(
            tpf, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPf, 0, 2)
        )
        tPus, tPug = cpasync.tma_partition(
            tpf, 0, cute.make_layout(1), cute.group_modes(fU, 0, 2), cute.group_modes(gPf, 0, 2)
        )
        gPd = cute.local_tile(mpd, (UM, FKN), (mt, None))
        tPts, tPtg = cpasync.tma_partition(
            tpd, 0, cute.make_layout(1), cute.group_modes(fT, 0, 2), cute.group_modes(gPd, 0, 2)
        )
        w_bytes = BW // 2 * BKR * 2
        f_bytes = UM * FKN * 4 * (3 if PRO == 2 else 1)
        if job == 0:
            _produce_2c(
                tiled_mma,
                tw0,
                mw0,
                sW,
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                mb,
                blk0,
                nj,
                ktl,
                w_bytes,
                f_bytes,
                KS,
                NS,
                NF,
                PRO,
                FKN,
                BW,
                lead,
            )
        elif cutlass.const_expr(TWO):
            _produce_2c(
                tiled_mma,
                tw1,
                mw1,
                sW,
                tpf,
                tpd,
                tPfg,
                tPfs,
                tPug,
                tPus,
                tPtg,
                tPts,
                mb,
                blk0,
                nj,
                ktl,
                w_bytes,
                f_bytes,
                KS,
                NS,
                NF,
                PRO,
                FKN,
                BW,
                lead,
            )
    elif wi == MMA_WARP and not lead:
        LAGF = NB + G - 1
        for j in cutlass.range(nj):
            if j >= LAGF + G - 1:
                if (j - LAGF) % G == G - 1:
                    gf = (j - LAGF) // G
                    cute.arch.mbarrier_wait(mb + ACC_EMPTY + gf % 2, gf // 2 % 2)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(mb + ACC_EMPTY + gf % 2, pbase)
            cute.arch.mbarrier_wait(mb + B16_FULL + j % NB, j // NB % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(mb + B16_FULL + j % NB, pbase)
        gt = I32(0)
        if nj >= LAGF:
            gt = (nj - LAGF) // G
        for gf in cutlass.range(gt, ngrp):
            cute.arch.mbarrier_wait(mb + ACC_EMPTY + gf % 2, gf // 2 % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(mb + ACC_EMPTY + gf % 2, pbase)
    elif wi == MMA_WARP:
        sPh = cute.make_tensor(
            cute.recast_ptr(rPh.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPm = cute.make_tensor(
            cute.recast_ptr(rPm.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPl = cute.make_tensor(
            cute.recast_ptr(rPl.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        uW = tiled_mma.make_fragment_B(sW)
        uP = (
            tiled_mma.make_fragment_A(sPl),
            tiled_mma.make_fragment_A(sPm),
            tiled_mma.make_fragment_A(sPh),
        )
        for j in cutlass.range(nj):
            s = j % NS
            sb = j % NB
            g = j // G
            slot = g % 2
            accf = j % G != 0
            if j % G == 0 and g >= 2:
                cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, (g - 2) // 2 % 2)
            cute.arch.mbarrier_wait(mb + WFULL + s, j // NS % 2)
            cute.arch.mbarrier_wait(mb + B16_FULL + sb, j // NB % 2)
            for pi in cutlass.range_constexpr(3):
                for q in cutlass.range_constexpr(KS):
                    if cutlass.const_expr(pi == 0 and q == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, accf)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    if slot == 0:
                        cute.gemm(
                            tiled_mma,
                            tAcc0,
                            uP[pi][None, None, q, sb],
                            uW[None, None, 0, s * KS + q],
                            tAcc0,
                        )
                    else:
                        cute.gemm(
                            tiled_mma,
                            tAcc1,
                            uP[pi][None, None, q, sb],
                            uW[None, None, 0, s * KS + q],
                            tAcc1,
                        )
            with cute.arch.elect_one():
                tcgen05.commit(mb + B16_EMPTY + sb, cmask, tcgen05.CtaGroup.TWO)
                tcgen05.commit(mb + WEMPTY + s, cmask, tcgen05.CtaGroup.TWO)
            if j % G == G - 1 or j == nj - 1:
                with cute.arch.elect_one():
                    tcgen05.commit(mb + ACC_FULL + slot, cmask, tcgen05.CtaGroup.TWO)
    elif wi < NWK:
        wg = wi // 4
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI_C),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((UM, BW))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
        racc.fill(0.0)
        fbase = fP.iterator.toint()
        ubase = fU.iterator.toint()
        tbase = fT.iterator.toint()
        hbase = rPh.iterator.toint()
        mbase = rPm.iterator.toint()
        lbase = rPl.iterator.toint()
        L2E = F32(1.4426950408889634)
        if cutlass.const_expr(PRO == 2):
            r = (wi * 32 + lane) // 4
            kc = lane % 4
        else:
            r = tid % UM
            kc = tid // UM
        LAG = NB + G - 1
        for jb in cutlass.range(ngrp):
            for c in cutlass.range_constexpr(G):
                j = jb * G + c
                if j < nj:
                    s = j % NF
                    sb = j % NB
                    cute.arch.mbarrier_wait(mb + FFULL + s, j // NF % 2)
                    if j >= NB:
                        cute.arch.mbarrier_wait(mb + B16_EMPTY + sb, (j // NB - 1) % 2)
                    if j >= LAG:
                        _drain_chunk(
                            tld,
                            tLd_s0,
                            tLd_s1,
                            racc,
                            vt,
                            mb,
                            jb + (c - LAG - (c - LAG) % G) // G,
                            lane,
                            wg,
                            (c - LAG) % G,
                            G,
                            ACC_FULL,
                            ACC_EMPTY,
                        )
                    fo = s * (UM * FKN * 4)
                    po = sb * (UM * BKR * 2)
                    if cutlass.const_expr(PRO == 2):
                        rg = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        ru = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        rt = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        rg.store(_ldf4s64(fbase + fo, r, kc))
                        ru.store(_ldf4s64(ubase + fo, r, kc))
                        rt.store(_ldf4s64(tbase + fo, r, kc))
                        pg = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        pu = cute.make_rmem_tensor(cute.make_layout(4), F32)
                        for i in cutlass.range_constexpr(4):
                            gg = rg[i]
                            sg = cute.arch.rcp_approx(
                                F32(1.0) + cute.math.exp2(-gg * L2E, fastmath=True)
                            )
                            ts = rt[i] * sg
                            pg[i] = ts * ru[i] * (F32(1.0) + gg * (F32(1.0) - sg))
                            pu[i] = ts * gg
                        sw = r >> 1 & 3
                        og = r * 64 + ((kc >> 1 ^ sw) << 4) + (kc & 1) * 8
                        ou = r * 64 + (((kc >> 1) + 2 ^ sw) << 4) + (kc & 1) * 8
                        _split_st4(pg.load(), hbase + po, mbase + po, lbase + po, og)
                        _split_st4(pu.load(), hbase + po, mbase + po, lbase + po, ou)
                    else:
                        _split_st(
                            _ldf8(fbase + fo, r, 2 * kc),
                            hbase + po,
                            mbase + po,
                            lbase + po,
                            _pc_off(r, kc, BKR),
                        )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(mb + B16_FULL + sb)
                        cute.arch.mbarrier_arrive(mb + FEMPTY + s)
        t0 = nj - LAG
        if t0 < 0:
            t0 = I32(0)
        for gp in cutlass.range(t0 // G, ngrp):
            for c in cutlass.range_constexpr(G):
                if gp * G + c >= t0:
                    _drain_chunk(
                        tld, tLd_s0, tLd_s1, racc, vt, mb, gp, lane, wg, c, G, ACC_FULL, ACC_EMPTY
                    )
        if nsplit > CL:
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * NWK)
        sbase = rW.iterator.toint()
        for jj in cutlass.range_constexpr(NCH):
            cc = tLd_c[None, None, 4 * jj + wg][0]
            dst = cute.make_tensor(
                cute.make_ptr(
                    F32,
                    sbase + (cc[0] * SO_PITCH + cc[1]) * 4,
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(EPI_C),
            )
            cute.autovec_copy(racc[None, jj], dst)
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * NWK)
        cute.arch.griddepcontrol_wait()
        ex, ey, ez = cute.arch.block_idx()
        em = ey * 2 + rank
        ek = ex // 2
        if cutlass.const_expr(DPS):
            if sk == 0:
                _store_staged(out0, sbase, z, mt * UM, kt * BW, wi, lane, BW)
            else:
                _store_staged(out1, sbase, z, mt * UM, kt * BW, wi, lane, BW)
        elif cutlass.const_expr(CL > 1):
            pass
        elif cutlass.const_expr(TWO):
            if ek >= nkt0:
                _store_staged(out1, sbase, ez, em * UM, (ek - nkt0) * BW, wi, lane, BW)
            else:
                _store_staged(out0, sbase, ez, em * UM, ek * BW, wi, lane, BW)
        else:
            _store_staged(out0, sbase, ez, em * UM, ek * BW, wi, lane, BW)
    if cutlass.const_expr(CL > 1):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wi < NWK:
            if job == 0:
                _ns_cluster_reduce(
                    out0,
                    rW.iterator.toint(),
                    z % CL,
                    z // CL,
                    mt * UM,
                    ktl * BW,
                    tid,
                    BW,
                    CL,
                    2,
                    rank,
                )
            elif cutlass.const_expr(TWO):
                _ns_cluster_reduce(
                    out1,
                    rW.iterator.toint(),
                    z % CL,
                    z // CL,
                    mt * UM,
                    ktl * BW,
                    tid,
                    BW,
                    CL,
                    2,
                    rank,
                )
    cute.arch.cluster_arrive_relaxed()
    cute.arch.cluster_wait()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS, is_two_cta=True)
    cute.arch.griddepcontrol_wait()


@cute.jit
def gemm_2c_host(
    w0: cute.Tensor,
    w1: cute.Tensor,
    pf: cute.Tensor,
    pd: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nsplit: I32,
    stream,
    BW: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    mdp: I32 = 0,
    DPS: cutlass.Constexpr = False,
    CL: cutlass.Constexpr = 1,
):
    BKR = 32
    FKN = 16 if PRO == 2 else 32
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.K, OperandMajorMode.MN, F32, tcgen05.CtaGroup.TWO, (2 * UM, BW)
    )
    KS = BKR // 16
    w_layout = sm100_utils.make_smem_layout_b(tiled_mma, (2 * UM, BW, 16), BF16, NS * KS)
    p_layout = sm100_utils.make_smem_layout_a(tiled_mma, (2 * UM, BW, BKR), BF16, NB)
    f_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (UM, FKN), F32, NF)
    f_one = sm100_utils.make_smem_layout(OperandMajorMode.K, (UM, FKN), F32, 1)
    w_one = cute.slice_(w_layout, (None, None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
    tw0, mw0 = cute.nvgpu.make_tiled_tma_atom_B(
        op, w0, w_one, (2 * UM, BW, 16), tiled_mma, (2, 1, 1, 1)
    )
    tw1, mw1 = cute.nvgpu.make_tiled_tma_atom_B(
        op, w1, w_one, (2 * UM, BW, 16), tiled_mma, (2, 1, 1, 1)
    )
    tpf, mpf = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pf, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    tpd, mpd = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pd, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    K0 = w0.shape[0]
    N = w0.shape[1]
    M = pf.shape[0]
    nkt0 = (K0 + BW - 1) // BW
    nkt = nkt0
    if cutlass.const_expr(TWO):
        nkt = nkt0 + (w1.shape[0] + BW - 1) // BW
    nmt = (M + 2 * UM - 1) // (2 * UM)
    gemm_2c_kernel(
        tiled_mma,
        tw0,
        mw0,
        tw1,
        mw1,
        tpf,
        mpf,
        tpd,
        mpd,
        out0,
        out1,
        I32(nkt0),
        I32(N // BKR),
        nsplit,
        mdp,
        w_layout,
        p_layout,
        f_layout,
        BW,
        BKR,
        FKN,
        NS,
        NF,
        NB,
        TWO,
        PRO,
        DPS,
        CL,
    ).launch(
        grid=(2 * nkt, mdp + (nmt - mdp) * nsplit, 1) if DPS else (2 * nkt, nmt, nsplit),
        block=(32 * (NWK + 2), 1, 1),
        cluster=(2, 1, CL),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=1,
    )


RED_THR = 128
RED_B = 16


@cute.jit
def _pns_coord(t, nkt, nkt0, TWO: cutlass.Constexpr):
    kta = t % nkt
    mt = t // nkt
    job = I32(0)
    ktl = kta
    if cutlass.const_expr(TWO):
        if kta >= nkt0:
            job = I32(1)
            ktl = kta - nkt0
    return job, ktl, mt


@cute.jit
def _pns_wload(
    tiled_mma: cute.TiledMma,
    twj: cute.CopyAtom,
    mwj: cute.Tensor,
    sW: cute.Tensor,
    mb,
    ktl,
    jg,
    nj,
    w_bytes,
    KS: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    BW: cutlass.Constexpr,
):
    gW = tiled_mma.get_slice(0).partition_B(cute.local_tile(mwj, (BW, 16), (ktl, None)))
    tWs, tWg = cpasync.tma_partition(
        twj, 0, cute.make_layout(1), cute.group_modes(sW, 0, 3), cute.group_modes(gW, 0, 3)
    )
    for jl in cutlass.range(nj):
        j = jg + jl
        s = j % NS
        if j >= NS:
            cute.arch.mbarrier_wait(mb + NS + s, (j // NS - 1) % 2)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mb + s, w_bytes)
        _w_stage(twj, tWg, tWs, jl, s, mb + s, KS, 0, 32)


@cute.jit
def _pns_store(
    out: cute.Tensor, racc: cute.Tensor, tLd_c: cute.Tensor, m0, k0, wg, NCH: cutlass.Constexpr
):
    M = out.shape[1]
    KO = out.shape[2]
    for jj in cutlass.range_constexpr(NCH):
        cc = tLd_c[None, None, 4 * jj + wg][0]
        mm = m0 + cc[0]
        kk = k0 + cc[1]
        if mm < M and kk < KO:
            off = I64(mm) * I64(out.stride[1]) + I64(kk)
            dst = cute.make_tensor(
                cute.make_ptr(F32, out.iterator.toint() + off * 4, out.memspace, assumed_align=32),
                cute.make_layout(EPI_C),
            )
            cute.autovec_copy(racc[None, jj], dst)


@cute.jit
def _pns_epi(
    out0: cute.Tensor,
    out1: cute.Tensor,
    racc: cute.Tensor,
    tLd_c: cute.Tensor,
    t,
    nkt,
    nkt0,
    wg,
    NCH: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    BW: cutlass.Constexpr,
):
    job, ktl, mt = _pns_coord(t, nkt, nkt0, TWO)
    if job == 0:
        _pns_store(out0, racc, tLd_c, mt * UM, ktl * BW, wg, NCH)
    elif cutlass.const_expr(TWO):
        _pns_store(out1, racc, tLd_c, mt * UM, ktl * BW, wg, NCH)
    racc.fill(0.0)


@cute.kernel
def gemm_pns_kernel(
    tiled_mma: cute.TiledMma,
    tw0: cute.CopyAtom,
    mw0: cute.Tensor,
    tw1: cute.CopyAtom,
    mw1: cute.Tensor,
    tpf: cute.CopyAtom,
    mpf: cute.Tensor,
    tpg: cute.CopyAtom,
    mpg: cute.Tensor,
    tpk: cute.CopyAtom,
    mpk: cute.Tensor,
    tpv: cute.CopyAtom,
    mpv: cute.Tensor,
    hq: I32,
    gwb: I32,
    out0: cute.Tensor,
    out1: cute.Tensor,
    nkt0: I32,
    nkt: I32,
    ntiles: I32,
    nj: I32,
    w_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout,
    f_layout: cute.ComposedLayout,
    BW: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PRO: cutlass.Constexpr = 0,
):
    wi = cute.arch.warp_idx()
    wi = cute.arch.make_warp_uniform(wi)
    lane = cute.arch.lane_idx()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    ngrid, _, _ = cute.arch.grid_dim()
    BKR = 32
    FKN = 32
    W_WARP = NWK
    MMA_WARP = NWK + 1
    P_WARP = NWK + 2
    G = GROUP_ROWS // BKR
    KS = BKR // 16
    NCH = BW // EPI_C // 4
    ntl = (ntiles - bid + ngrid - 1) // ngrid
    if wi == W_WARP:
        cpasync.prefetch_descriptor(tw0)
        if cutlass.const_expr(TWO):
            cpasync.prefetch_descriptor(tw1)
    if wi == P_WARP:
        cpasync.prefetch_descriptor(tpf)
        if cutlass.const_expr(PRO == 3):
            cpasync.prefetch_descriptor(tpg)
            cpasync.prefetch_descriptor(tpk)
            cpasync.prefetch_descriptor(tpv)
    smem = cutlass.utils.SmemAllocator()
    rW = smem.allocate_tensor(BF16, w_layout.outer, byte_alignment=1024)
    sW = cute.make_tensor(cute.recast_ptr(rW.iterator, w_layout.inner, dtype=BF16), w_layout.outer)
    fP = smem.allocate_tensor(F32, f_layout.outer, byte_alignment=1024, swizzle=f_layout.inner)
    rPh = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPm = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    rPl = smem.allocate_tensor(BF16, p_layout.outer, byte_alignment=1024)
    NBAR = 2 * NS + 2 * NF + 2 * NB + 4
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    WFULL = 0
    WEMPTY = NS
    FFULL = 2 * NS
    FEMPTY = 2 * NS + NF
    B16_FULL = 2 * NS + 2 * NF
    B16_EMPTY = B16_FULL + NB
    ACC_FULL = B16_EMPTY + NB
    ACC_EMPTY = ACC_FULL + 2
    mb = s_mb.iterator
    if wi == 0:
        cute.arch.alloc_tmem(512, s_tm.iterator)
    if tid == 0:
        for i in cutlass.range_constexpr(NS):
            cute.arch.mbarrier_init(mb + WFULL + i, 1)
            cute.arch.mbarrier_init(mb + WEMPTY + i, 1)
        for i in cutlass.range_constexpr(NF):
            cute.arch.mbarrier_init(mb + FFULL + i, 1)
            cute.arch.mbarrier_init(mb + FEMPTY + i, NWK)
        for i in cutlass.range_constexpr(NB):
            cute.arch.mbarrier_init(mb + B16_FULL + i, NWK)
            cute.arch.mbarrier_init(mb + B16_EMPTY + i, 1)
        for i in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, NWK)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
    if wi == 0:
        cute.arch.relinquish_tmem_alloc_permit()
    acc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((UM, BW)))
    tAcc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
    tAcc1 = cute.make_tensor(tmem_ptr + BW, acc_fake.layout)
    w_bytes = BW * BKR * 2
    f_bytes = UM * FKN * 4
    if wi == W_WARP:
        for i in cutlass.range(ntl):
            job, ktl, mt = _pns_coord(bid + i * ngrid, nkt, nkt0, TWO)
            if job == 0:
                _pns_wload(tiled_mma, tw0, mw0, sW, mb, ktl, i * nj, nj, w_bytes, KS, NS, BW)
            elif cutlass.const_expr(TWO):
                _pns_wload(tiled_mma, tw1, mw1, sW, mb, ktl, i * nj, nj, w_bytes, KS, NS, BW)
    elif wi == P_WARP:
        cute.arch.griddepcontrol_wait()
        for i in cutlass.range(ntl):
            job, ktl, mt = _pns_coord(bid + i * ngrid, nkt, nkt0, TWO)
            gPf = cute.local_tile(mpf, (UM, FKN), (mt, None))
            tPfs, tPfg = cpasync.tma_partition(
                tpf, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPf, 0, 2)
            )
            gPg = cute.local_tile(mpg, (UM, FKN), (mt, None))
            _gs, tPgg = cpasync.tma_partition(
                tpg, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPg, 0, 2)
            )
            gPk = cute.local_tile(mpk, (UM, FKN), (mt, None))
            _ks, tPkg = cpasync.tma_partition(
                tpk, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPk, 0, 2)
            )
            gPv = cute.local_tile(mpv, (UM, FKN), (mt, None, None))
            _vs, tPvg = cpasync.tma_partition(
                tpv, 0, cute.make_layout(1), cute.group_modes(fP, 0, 2), cute.group_modes(gPv, 0, 2)
            )
            for jl in cutlass.range(nj):
                j = i * nj + jl
                s = j % NF
                if j >= NF:
                    cute.arch.mbarrier_wait(mb + FEMPTY + s, (j // NF - 1) % 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mb + FFULL + s, f_bytes)
                if cutlass.const_expr(PRO == 3):
                    _act_stage_qkv(
                        tpf,
                        tPfg,
                        tpg,
                        tPgg,
                        tpk,
                        tPkg,
                        tpv,
                        tPvg,
                        tPfs,
                        jl,
                        s,
                        mb + FFULL + s,
                        hq,
                        gwb,
                        FKN,
                    )
                else:
                    cute.copy(tpf, tPfg[None, jl], tPfs[None, s], tma_bar_ptr=mb + FFULL + s)
    elif wi == MMA_WARP:
        sPh = cute.make_tensor(
            cute.recast_ptr(rPh.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPm = cute.make_tensor(
            cute.recast_ptr(rPm.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        sPl = cute.make_tensor(
            cute.recast_ptr(rPl.iterator, p_layout.inner, dtype=BF16), p_layout.outer
        )
        uW = tiled_mma.make_fragment_B(sW)
        uP = (
            tiled_mma.make_fragment_A(sPl),
            tiled_mma.make_fragment_A(sPm),
            tiled_mma.make_fragment_A(sPh),
        )
        for j in cutlass.range(ntl * nj):
            s = j % NS
            sb = j % NB
            g = j // G
            slot = g % 2
            accf = j % G != 0
            if j % G == 0 and g >= 2:
                cute.arch.mbarrier_wait(mb + ACC_EMPTY + slot, (g - 2) // 2 % 2)
            cute.arch.mbarrier_wait(mb + WFULL + s, j // NS % 2)
            cute.arch.mbarrier_wait(mb + B16_FULL + sb, j // NB % 2)
            for pi in cutlass.range_constexpr(3):
                for q in cutlass.range_constexpr(KS):
                    if cutlass.const_expr(pi == 0 and q == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, accf)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    if slot == 0:
                        cute.gemm(
                            tiled_mma,
                            tAcc0,
                            uP[pi][None, None, q, sb],
                            uW[None, None, 0, s * KS + q],
                            tAcc0,
                        )
                    else:
                        cute.gemm(
                            tiled_mma,
                            tAcc1,
                            uP[pi][None, None, q, sb],
                            uW[None, None, 0, s * KS + q],
                            tAcc1,
                        )
            with cute.arch.elect_one():
                tcgen05.commit(mb + B16_EMPTY + sb)
                tcgen05.commit(mb + WEMPTY + s)
            if j % G == G - 1:
                with cute.arch.elect_one():
                    tcgen05.commit(mb + ACC_FULL + slot)
    elif wi < NWK:
        wg = wi // 4
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), F32)
        epi_tiler = ((cute.size(tAcc0, mode=[0, 0]), EPI_C),)
        tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi_tiler)[None, 0])
        thr_ld = tld.get_slice(tid % 128)
        cC_epi = cute.zipped_divide(
            tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((UM, BW))), epi_tiler
        )
        tLd_c = thr_ld.partition_D(cC_epi)
        tLd_s0 = thr_ld.partition_S(cute.zipped_divide(tAcc0, epi_tiler))
        tLd_s1 = thr_ld.partition_S(cute.zipped_divide(tAcc1, epi_tiler))
        vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
        racc = cute.make_rmem_tensor((cute.size(vt), NCH), F32)
        racc.fill(0.0)
        fbase = fP.iterator.toint()
        hbase = rPh.iterator.toint()
        mbase = rPm.iterator.toint()
        lbase = rPl.iterator.toint()
        r = tid % UM
        kc = tid // UM
        LAG = NB + 3
        ntot = ntl * nj
        gpt = nj // G
        gleft = gpt
        ti = I32(0)
        cute.arch.griddepcontrol_wait()
        for jb in cutlass.range(ntot // G):
            for c in cutlass.range_constexpr(G):
                j = jb * G + c
                s = j % NF
                sb = j % NB
                if j >= LAG:
                    _drain_chunk_p(
                        tld,
                        tLd_s0,
                        tLd_s1,
                        racc,
                        vt,
                        mb,
                        jb + (c - LAG - (c - LAG) % G) // G,
                        lane,
                        wg,
                        (c - LAG) % G,
                        G,
                        ACC_FULL,
                        ACC_EMPTY,
                    )
                    if cutlass.const_expr((c - LAG) % G == G - 1):
                        gleft = gleft - 1
                        if gleft == 0:
                            _pns_epi(
                                out0,
                                out1,
                                racc,
                                tLd_c,
                                bid + ti * ngrid,
                                nkt,
                                nkt0,
                                wg,
                                NCH,
                                TWO,
                                BW,
                            )
                            ti = ti + 1
                            gleft = gpt
                cute.arch.mbarrier_wait(mb + FFULL + s, j // NF % 2)
                if j >= NB:
                    cute.arch.mbarrier_wait(mb + B16_EMPTY + sb, (j // NB - 1) % 2)
                _split_st(
                    _ldf8(fbase + s * (UM * FKN * 4), r, 2 * kc),
                    hbase + sb * (UM * BKR * 2),
                    mbase + sb * (UM * BKR * 2),
                    lbase + sb * (UM * BKR * 2),
                    _pc_off(r, kc, BKR),
                )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(mb + B16_FULL + sb)
                    cute.arch.mbarrier_arrive(mb + FEMPTY + s)
        t0 = ntot - LAG
        if t0 < 0:
            t0 = I32(0)
        for gp in cutlass.range(t0 // G, ntot // G):
            for c in cutlass.range_constexpr(G):
                if gp * G + c >= t0:
                    _drain_chunk_p(
                        tld, tLd_s0, tLd_s1, racc, vt, mb, gp, lane, wg, c, G, ACC_FULL, ACC_EMPTY
                    )
                    if cutlass.const_expr(c == G - 1):
                        gleft = gleft - 1
                        if gleft == 0:
                            _pns_epi(
                                out0,
                                out1,
                                racc,
                                tLd_c,
                                bid + ti * ngrid,
                                nkt,
                                nkt0,
                                wg,
                                NCH,
                                TWO,
                                BW,
                            )
                            ti = ti + 1
                            gleft = gpt
    cute.arch.barrier()
    if wi == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 512)
    cute.arch.griddepcontrol_wait()


@cute.jit
def gemm_pns_host(
    w0: cute.Tensor,
    w1: cute.Tensor,
    pf: cute.Tensor,
    pg: cute.Tensor,
    pk: cute.Tensor,
    pv: cute.Tensor,
    out0: cute.Tensor,
    out1: cute.Tensor,
    ngrid: I32,
    hq: I32,
    stream,
    BW: cutlass.Constexpr,
    NS: cutlass.Constexpr,
    NF: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    TWO: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
    PRO: cutlass.Constexpr = 0,
):
    BKR = 32
    FKN = 32
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.K, OperandMajorMode.MN, F32, tcgen05.CtaGroup.ONE, (UM, BW)
    )
    KS = BKR // 16
    w_layout = sm100_utils.make_smem_layout_b(tiled_mma, (UM, BW, 16), BF16, NS * KS)
    p_layout = sm100_utils.make_smem_layout_a(tiled_mma, (UM, BW, BKR), BF16, NB)
    f_layout = sm100_utils.make_smem_layout(OperandMajorMode.K, (UM, FKN), F32, NF)
    f_one = sm100_utils.make_smem_layout(OperandMajorMode.K, (UM, FKN), F32, 1)
    w_one = cute.slice_(w_layout, (None, None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
    tw0, mw0 = cute.nvgpu.make_tiled_tma_atom_B(op, w0, w_one, (UM, BW, 16), tiled_mma)
    tw1, mw1 = cute.nvgpu.make_tiled_tma_atom_B(op, w1, w_one, (UM, BW, 16), tiled_mma)
    tpf, mpf = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pf, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    tpg, mpg = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pg, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    tpk, mpk = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pk, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    pvm = cute.make_tensor(pv.iterator, cute.select(pv.layout, mode=[1, 2, 0]))
    tpv, mpv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), pvm, cute.slice_(f_one, (None, None, 0)), (UM, FKN)
    )
    K0 = w0.shape[0]
    N = w0.shape[1]
    M = pf.shape[0]
    nkt0 = (K0 + BW - 1) // BW
    nkt = nkt0
    if cutlass.const_expr(TWO):
        nkt = nkt0 + (w1.shape[0] + BW - 1) // BW
    nmt = (M + UM - 1) // UM
    gemm_pns_kernel(
        tiled_mma,
        tw0,
        mw0,
        tw1,
        mw1,
        tpf,
        mpf,
        tpg,
        mpg,
        tpk,
        mpk,
        tpv,
        mpv,
        hq,
        I32(pg.shape[1] // DH),
        out0,
        out1,
        I32(nkt0),
        I32(nkt),
        I32(nkt * nmt),
        I32(N // BKR),
        w_layout,
        p_layout,
        f_layout,
        BW,
        NS,
        NF,
        NB,
        TWO,
        PRO,
    ).launch(
        grid=(ngrid, 1, 1),
        block=(32 * (NWK + 3), 1, 1),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=1,
    )


@cute.jit
def _red_part(ws: cute.Tensor, v, s0, s1, acc: cute.Tensor, LB: cutlass.Constexpr):
    lds = I64(ws.stride[0])
    off = I64(v) * 4
    acc.store(_ld4(ws, I64(s0) * lds + off))
    buf = cute.make_rmem_tensor(cute.make_layout((4, LB)), F32)
    nb = (s1 - s0 - 1 + LB - 1) // LB
    for bb in cutlass.range(nb):
        z0 = s0 + 1 + bb * LB
        for q in cutlass.range_constexpr(LB):
            if z0 + q < s1:
                buf[None, q].store(_ld4(ws, I64(z0 + q) * lds + off))
        for q in cutlass.range_constexpr(LB):
            if z0 + q < s1:
                acc.store(acc.load() + buf[None, q].load())


@cute.kernel
def reduce_kernel(
    ws0: cute.Tensor,
    y0: cute.Tensor,
    ws1: cute.Tensor,
    y1: cute.Tensor,
    n0: I64,
    n1: I64,
    RG: cutlass.Constexpr,
    LB: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    S = ws0.shape[0]
    VPC = RED_THR // RG
    lv = tid % VPC
    g = tid // VPC
    v = I64(bid) * VPC + lv
    s0 = g * S // RG
    s1 = (g + 1) * S // RG
    acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    acc.fill(0.0)
    cute.arch.griddepcontrol_wait()
    if v < n0 // 4:
        _red_part(ws0, v, s0, s1, acc, LB)
    elif v < (n0 + n1) // 4:
        _red_part(ws1, v - n0 // 4, s0, s1, acc, LB)
    if cutlass.const_expr(RG == 1):
        if v < n0 // 4:
            _st4(y0, v * 4, acc.load())
        elif v < (n0 + n1) // 4:
            _st4(y1, (v - n0 // 4) * 4, acc.load())
    else:
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(F32, cute.make_layout((4, VPC, RG)), byte_alignment=16)
        red[None, lv, g].store(acc.load())
        cute.arch.barrier()
        if g == 0:
            for q in cutlass.range_constexpr(1, RG):
                acc.store(acc.load() + red[None, lv, q].load())
            if v < n0 // 4:
                _st4(y0, v * 4, acc.load())
            elif v < (n0 + n1) // 4:
                _st4(y1, (v - n0 // 4) * 4, acc.load())
    cute.arch.griddepcontrol_wait()


@cute.jit
def reduce_host(
    ws0: cute.Tensor,
    y0: cute.Tensor,
    ws1: cute.Tensor,
    y1: cute.Tensor,
    n0: I64,
    n1: I64,
    stream,
    RG: cutlass.Constexpr,
    LB: cutlass.Constexpr,
):
    tot = (n0 + n1) // 4
    vpc = RED_THR // RG
    reduce_kernel(ws0, y0, ws1, y1, n0, n1, RG, LB).launch(
        grid=(I32((tot + vpc - 1) // vpc), 1, 1), block=(RED_THR, 1, 1), stream=stream, use_pdl=True
    )


_CACHE: dict = {}
_OPTS = "--enable-tvm-ffi"
_NSM: dict = {}


def _nsm(dev) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]


def _sym(div=1):
    return cute.sym_int64(divisibility=div)


def _f32_2d():
    return make_fake_tensor(F32, (_sym(), _sym()), stride=(_sym(4), 1), assumed_align=16)


def _get_prep(pdl: bool, qk: bool = False, r: int = PREP_R, nw: int = PREP_WARPS):
    key = ("prep", pdl, qk, r, nw)
    fn = _CACHE.get(key)
    if fn is None:
        f3 = [
            make_fake_tensor(
                F32, (_sym(), _sym(), _sym(4)), stride=(_sym(4), _sym(4), 1), assumed_align=16
            )
            for _ in range(3)
        ]
        fg = [make_fake_tensor(F32, (_sym(),), stride=(1,), assumed_align=16) for _ in range(2)]
        fp = make_fake_tensor(F32, (_sym(), _sym(DH)), stride=(_sym(4), 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            prep_host,
            *f3,
            _f32_2d(),
            _f32_2d(),
            _f32_2d(),
            *fg,
            fp,
            I32(0),
            F32(0.0),
            stream,
            pdl,
            qk,
            r,
            nw,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


def _get_swiglu(pdl: bool):
    key = ("swiglu", pdl)
    fn = _CACHE.get(key)
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(swiglu_host, _f32_2d(), _f32_2d(), _f32_2d(), stream, pdl, options=_OPTS)
        _CACHE[key] = fn
    return fn


_CFG = {
    16: (16, 32, 8, 4, 4, 2, 2),
    32: (32, 32, 10, 2, 4, 4, 1),
    64: (64, 32, 8, 3, 4, 8, 1),
    128: (128, 32, 5, 3, 8, 8, 1),
}
_CFG_S = {16: (16, 32, 5, 2, 4, 2, 2)}
_CFG_GU = {16: (16, 64, 8, 2, 4, 2, 1), 32: (32, 64, 6, 2, 4, 4, 1), 64: (64, 64, 3, 2, 4, 8, 1)}

_WIDE = {
    (16, 32, 8, 4, 4, 2, 2): ((16, 32, 4, 2, 4, 2, 4),),
    (16, 32, 12, 2, 4, 2, 1): ((16, 32, 4, 2, 4, 2, 4), (16, 32, 8, 2, 4, 2, 2)),
    (32, 32, 10, 2, 4, 4, 1): ((32, 32, 3, 2, 4, 4, 4), (32, 32, 6, 2, 4, 4, 2)),
    (64, 32, 8, 3, 4, 8, 1): ((64, 32, 4, 2, 4, 8, 2),),
    (16, 64, 8, 2, 4, 2, 1): ((16, 64, 4, 2, 4, 2, 2),),
    (32, 64, 6, 2, 4, 4, 1): ((32, 64, 3, 2, 4, 4, 2),),
}

_SPLITW = {(64, 2048, 192, 1280, 0): 4}


def _split_warps(cfg, key):
    spw = _SPLITW.get(key)
    if spw is None or cfg[4] + spw + 2 > 16 or (cfg[0] * (cfg[1] // 8) * cfg[6]) % (32 * spw):
        return cfg
    return cfg[:5] + (spw,) + cfg[6:]


def _wide(cfg, n, ns):
    if cfg not in _WIDE:
        return cfg
    best = cfg
    bc = -(-(n // (cfg[1] * cfg[6])) // ns) * (1 + cfg[6])
    for c in _WIDE[cfg]:
        cc = -(-(n // (c[1] * c[6])) // ns) * (1 + c[6])
        if cc < bc or (cc == bc and c[6] > best[6]):
            best, bc = c, cc
    return best


def _get_gemm(cfg, two: bool, cl: int, pdl: bool, pro: int, nunits: int, nsplit: int):
    key = ("gemm", cfg, two, cl, pdl, pro, nunits, nsplit)
    fn = _CACHE.get(key)
    if fn is None:
        BN, BKR, NS, NB, EW, SPW, SUB = cfg
        k, n = (_sym(), _sym(GROUP_ROWS))
        fw0 = make_fake_tensor(BF16, (k, n), stride=(1, _sym(8)), assumed_align=16)
        k2 = _sym()
        fw1 = make_fake_tensor(BF16, (k2, n), stride=(1, _sym(8)), assumed_align=16)
        m = _sym()
        fpf = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpd = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fo0 = make_fake_tensor(F32, (_sym(), m, k), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        fo1 = make_fake_tensor(F32, (_sym(), m, k2), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            gemm_host,
            fw0,
            fw1,
            fpf,
            fpd,
            fo0,
            fo1,
            stream,
            BN,
            BKR,
            NS,
            NB,
            EW,
            SPW,
            two,
            cl,
            pdl,
            pro,
            SUB,
            BN <= 64,
            nunits,
            nsplit,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


_CFG_NS = {0: (256, 5, 4, 3), 2: (256, 3, 4, 3), 3: (256, 3, 6, 3)}
NS_GRP_MAP = {}
_DPS_PLANS: dict = {}


def _dps_plan(m, k0, n, grp, nsm, pair=1):
    """data-parallel full tiles + a split-K tail in one launch: (mdp M-blocks of full tiles, tail split s) when the list-scheduled makespan plus the tail's partial-sum round trip beats the uniform plan; None otherwise."""
    key = (m, k0, n, grp, nsm, pair)
    if key in _DPS_PLANS:
        return _DPS_PLANS[key]
    nkt = -(-k0 // 256)
    nmt = -(-m // (UM * pair))
    nsm = nsm // pair
    tiles = nkt * nmt
    c = n / 32 * 0.55
    best = None
    if nsm < tiles <= 8 * nsm:

        def t_red(s, rows):
            return 2.0 + (2 * s + 1) * rows * k0 * 4.0 / 6000000.0

        base = -(-tiles * grp // nsm) / grp * c + (t_red(grp, m) if grp > 1 else 0.0)
        for s in range(2, 7):
            for mdp in range(nmt - 1, max(0, nmt - 2 * nsm // nkt) - 1, -1):
                h = [0.0] * nsm
                for _ in range(mdp * nkt):
                    heapq.heappush(h, heapq.heappop(h) + 1.0)
                for _ in range((tiles - mdp * nkt) * s):
                    heapq.heappush(h, heapq.heappop(h) + 1.0 / s)
                t = max(h) * c + t_red(s, m - mdp * UM * pair)
                if t < base * 0.93 and (best is None or t < best[0]):
                    best = (t, mdp, s)
    _DPS_PLANS[key] = None if best is None else (best[1], best[2])
    return _DPS_PLANS[key]


def _cl3_fits(tiles, nsm):
    """3-CTA reduce clusters only when they take no more waves than the plain grid (~90% of the SMs host them)."""
    return -(-tiles // int(0.9 * nsm / 3)) <= -(-tiles * 3 // nsm)


def _get_gemm_ns(
    two: bool,
    pdl: bool,
    pro: int,
    nunits: int,
    nsplit: int,
    cl: int = 1,
    dps: bool = False,
    narrow: bool = False,
    es: bool = False,
):
    key = ("gemm_ns", two, pdl, pro, nunits, nsplit, cl, dps, narrow, es)
    fn = _CACHE.get(key)
    if fn is None:
        BW, NS, NF, NB = _CFG_NS[pro]
        if two and pro == 0:
            NS, NF = (3, 6)
        if narrow:
            BW = 128
        k, n = (_sym(), _sym(GROUP_ROWS))
        fw0 = make_fake_tensor(BF16, (k, n), stride=(1, _sym(8)), assumed_align=16)
        k2 = _sym()
        fw1 = make_fake_tensor(BF16, (k2, n), stride=(1, _sym(8)), assumed_align=16)
        m = _sym()
        fpf = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpd = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpg = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpk = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpv = make_fake_tensor(
            F32, (_sym(), m, _sym()), stride=(_sym(4), _sym(4), 1), assumed_align=16
        )
        fo0 = make_fake_tensor(F32, (_sym(), m, k), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        fo1 = make_fake_tensor(F32, (_sym(), m, k2), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            gemm_ns_host,
            fw0,
            fw1,
            fpf,
            fpd,
            fpg,
            fpk,
            fpv,
            fo0,
            fo1,
            I32(0),
            stream,
            BW,
            NS,
            NF,
            NB,
            two,
            pdl,
            pro,
            nunits,
            nsplit,
            cl,
            I32(0),
            dps,
            es,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


def _get_gemm_2c(two: bool, pdl: bool, pro: int, dps: bool = False, cl: int = 1):
    key = ("gemm_2c", two, pdl, pro, dps, cl)
    fn = _CACHE.get(key)
    if fn is None:
        BW, NS, NF, NB = _CFG_2C[pro]
        k, n = (_sym(), _sym(GROUP_ROWS))
        fw0 = make_fake_tensor(BF16, (k, n), stride=(1, _sym(8)), assumed_align=16)
        k2 = _sym()
        fw1 = make_fake_tensor(BF16, (k2, n), stride=(1, _sym(8)), assumed_align=16)
        m = _sym()
        fpf = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpd = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fo0 = make_fake_tensor(F32, (_sym(), m, k), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        fo1 = make_fake_tensor(F32, (_sym(), m, k2), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            gemm_2c_host,
            fw0,
            fw1,
            fpf,
            fpd,
            fo0,
            fo1,
            I32(1),
            stream,
            BW,
            NS,
            NF,
            NB,
            two,
            pdl,
            pro,
            I32(0),
            dps,
            cl,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


_CFG_2C = {0: (256, 5, 4, 3), 2: (256, 3, 4, 3)}


def _get_gemm_pns(two: bool, pdl: bool, pro: int = 0):
    key = ("gemm_pns", two, pdl, pro)
    fn = _CACHE.get(key)
    if fn is None:
        BW, NS, NF, NB = _CFG_PNS
        k, n = (_sym(), _sym(GROUP_ROWS))
        fw0 = make_fake_tensor(BF16, (k, n), stride=(1, _sym(8)), assumed_align=16)
        k2 = _sym()
        fw1 = make_fake_tensor(BF16, (k2, n), stride=(1, _sym(8)), assumed_align=16)
        m = _sym()
        fpf = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpg = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpk = make_fake_tensor(F32, (m, _sym()), stride=(_sym(4), 1), assumed_align=16)
        fpv = make_fake_tensor(
            F32, (_sym(), m, _sym()), stride=(_sym(4), _sym(4), 1), assumed_align=16
        )
        fo0 = make_fake_tensor(F32, (_sym(), m, k), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        fo1 = make_fake_tensor(F32, (_sym(), m, k2), stride=(_sym(4), _sym(4), 1), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            gemm_pns_host,
            fw0,
            fw1,
            fpf,
            fpg,
            fpk,
            fpv,
            fo0,
            fo1,
            I32(1),
            I32(0),
            stream,
            BW,
            NS,
            NF,
            NB,
            two,
            pdl,
            pro,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


_CFG_PNS = (256, 4, 4, 4)


def _get_reduce(rg: int, s: int = RED_B + 1):
    lb = 4 if s <= 12 else RED_B
    key = ("reduce", rg, lb)
    fn = _CACHE.get(key)
    if fn is None:
        fy0 = make_fake_tensor(F32, (_sym(4),), stride=(1,), assumed_align=16)
        fy1 = make_fake_tensor(F32, (_sym(4),), stride=(1,), assumed_align=16)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            reduce_host,
            _f32_2d(),
            fy0,
            _f32_2d(),
            fy1,
            I64(0),
            I64(0),
            stream,
            rg,
            lb,
            options=_OPTS,
        )
        _CACHE[key] = fn
    return fn


_CL_CAP = {1: 1.0, 2: 0.97, 3: 0.93, 4: 0.87, 8: 0.82}
_PLANS: dict = {}


def _plan(m, k, k2, n, pro, nsm, nsq=False):
    key = (m, k, k2, n, pro, nsm, nsq)
    p = _PLANS.get(key)
    if p is None:
        p = _PLANS[key] = _plan_model(m, k, k2, n, pro, nsm, nsq)
    return p


def _plan_model(m, k, k2, n, pro, nsm, nsq=False):
    if nsq and 512 < m <= 1024 and k <= 512 and n <= 3584:
        return (None, 1, 9)
    if nsq and 64 < m <= 128 and n <= 4096 and (n <= 3584 or k <= 1024):
        t32 = -(-k // UM) * -(-m // 32)
        c = max([c for c in (1, 2, 3, 4) if t32 * c <= 128] or [0])
        if c:
            return (_CFG[32], c, 1)
    hi16 = m == 16 and pro == 0 and not nsq and (k >= 8192 or (k2 > 0 and k >= 2048))
    cfgs = _CFG_S if hi16 else _CFG_GU if pro == 2 else _CFG
    abytes = 12.0 if pro == 2 else 4.0
    best = None

    def t_red(grp):
        return 0.0 if grp == 1 else 2.0 + (2 * grp + 1) * m * (k + k2) * 4.0 / 6000000.0

    for bn in (16, 32, 64, 128):
        if bn > 16 and m <= bn // 2 or bn not in cfgs:
            continue
        cfg = cfgs[bn]
        bkr = cfg[1] * cfg[6]
        nkt = -(-k // UM) + -(-k2 // UM)
        nmt = -(-m // bn)
        tiles = nkt * nmt
        nblk = n // bkr
        hbm = 2.0 * n * (k + k2) + abytes * n * m + 4.0 * m * (k + k2)
        l2 = 2.0 * n * (k + k2) * nmt + abytes * n * bn * nmt * nkt
        c_blk = (0.12 + 0.0037 * bn) * (bkr / 32.0) * (1.5 if pro == 2 else 1.0)
        occ = 2 if hi16 else 1
        for cl in (1, 2, 3, 4, 8):
            if cl == 8 and occ == 2:
                continue
            for grp in range(1, nblk // cl + 1):
                s = cl * grp
                ctas = tiles * s
                if s > 1 and ctas > int(_CL_CAP[cl] * nsm) * occ:
                    break
                waves = -(-ctas // (nsm * occ))
                kb = -(-nblk // s)
                act = min(ctas, nsm * occ)
                t_mem = hbm / min(6400000.0, act * 48000.0) + l2 / (act * 120000.0)
                t = (
                    max(waves * kb * c_blk, t_mem)
                    + t_red(grp)
                    + (0.3 if cl > 1 else 0.0)
                    + 1.0 * waves
                )
                if best is None or t < best[0] - 1e-09:
                    best = (t, cfg, cl, grp)
    if pro == 2 and m == 128 and (1024 <= k < 1536):
        return (best[1], best[2], best[3])
    if (
        not nsq
        and pro == 0
        and k2 == 0
        and 128 < m <= 256
        and best[1] is not None
        and not isinstance(best[1], int)
        and best[1][0] == 128
        and -(-k // UM) * -(-m // 64) <= 120
    ):
        return (_CFG[64], 1, 1)
    if m >= 128:
        small = nsq and m <= 128 and (n >= 2048) and (k < 1536 or n <= 4096)
        if small:
            best = None
        bw = _CFG_NS[pro][0]
        tiles = (-(-k // bw) + -(-k2 // bw)) * -(-m // UM)
        nblk = n // 32
        c_blk = 0.88 if pro == 2 else 0.75
        eff1 = tiles / (nsm * -(-tiles // nsm))
        for grp in range(1, 49 if small else 17):
            ctas = tiles * grp
            waves = -(-ctas // nsm)
            if grp > 1 and ctas > nsm:
                if not (
                    eff1 < 0.75
                    and ctas / (nsm * waves) >= 0.8
                    and (
                        -(-nblk // grp) >= 96
                        or (tiles * 10 < 7 * nsm and grp == 3 and ctas / (nsm * waves) >= 0.9)
                    )
                ):
                    continue
            t = waves * -(-nblk // grp) * c_blk + t_red(grp) + 1.5 * waves
            if best is None or t < best[0] - 1e-09:
                best = (t, None, 1, grp)
        if (
            k2 == 0
            and 640 <= k <= 896
            and (pro == 0 and n >= 8192 or (pro == 2 and n >= 6144))
            and (4096 <= m <= 8192)
            and (3 * m * k <= 1 << 28)
        ):
            best = (best[0], None, 1, 3)
    if (
        k2 > 0
        and 64 < m <= 128
        and best[1] is not None
        and not isinstance(best[1], int)
        and best[1][0] >= 64
    ):
        t32 = (-(-k // UM) + -(-k2 // UM)) * -(-m // 32)
        c = max([c for c in (1, 2, 3, 4) if t32 * c <= (nsm if c == 2 else 120)] or [0])
        if c:
            return (_CFG[32], c, 1)
    return (best[1], best[2], best[3])


_OVR = {
    (16, 3072, 288, 2048, 0, False): (_CFG_S[16], 8, 1),
    (64, 768, 0, 10752, 0, True): (_CFG[32], 1, 12),
    (64, 3072, 0, 768, 0, False): (_CFG[32], 2, 1),
    (64, 3072, 288, 768, 0, False): (_CFG[32], 2, 1),
    (256, 768, 0, 14336, 0, True): (None, 1, 24),
    (64, 12288, 0, 4096, 0, False): (None, 1, 3),
    (128, 1024, 96, 1024, 0, False): (_CFG[16], 2, 1),
    (64, 2048, 192, 1280, 0, False): (_CFG[16], 2, 1),
    (64, 1024, 0, 3584, 0, True): (_CFG[16], 4, 1),
    (64, 1024, 0, 8192, 2, False): (_CFG_GU[64], 1, 16),
    (64, 1280, 0, 10240, 2, False): (_CFG_GU[64], 1, 14),
    (64, 768, 0, 6144, 2, False): ((32, 64, 3, 2, 4, 8, 2), 8, 1),
    (128, 4096, 0, 1024, 0, False): (_CFG[32], 1, 1),
    (256, 4096, 0, 1024, 0, False): (_CFG[64], 1, 1),
    (128, 5120, 0, 1280, 0, False): (_CFG[64], 1, 1),
    (384, 4096, 0, 1024, 0, False): (None, 1, 2),
    (384, 5120, 0, 1280, 0, False): (None, 1, 2),
    (512, 3072, 0, 768, 0, False): (None, 1, 2),
    (512, 4096, 0, 1024, 0, False): (None, 1, 2),
    (384, 2048, 192, 1280, 0, False): (_CFG[64], 1, 1),
    (256, 1024, 96, 1024, 0, False): (_CFG[32], 2, 1),
    (256, 1024, 96, 768, 0, False): (_CFG[32], 2, 1),
    (64, 1280, 0, 7168, 0, True): (_CFG[32], 6, 1),
    (384, 768, 0, 3584, 0, True): (_CFG[32], 2, 1),
    (256, 1024, 0, 3584, 0, True): (_CFG[32], 2, 1),
    (256, 768, 0, 3584, 0, True): (_CFG[32], 2, 1),
    (256, 768, 0, 2048, 0, True): (_CFG[32], 2, 1),
    (256, 1024, 0, 2048, 0, True): (_CFG[32], 2, 1),
}


def _early_split(pro, two, m, k0):
    """split producers of the wide-stage engine form the bf16 pieces before waiting for the slot (used for the qkv operand below M 8192 and the single-output plain dgrad; not the two-output o/dv path or the M 16384 C-rung qkv)"""
    if pro == 3:
        return not (m >= 8192 and k0 <= 768)
    return pro == 0 and not two


def _defer_ws(defer, s, m, k0, dev):
    """The caller's workspace for a deferred reduce (checked), else a fresh one."""
    if defer is not None and getattr(defer, "ws", None) is not None:
        ws = defer.ws
        if (
            tuple(ws.shape) != (s, m, k0)
            or ws.dtype != torch.float32
            or not ws.is_contiguous()
            or ws.device != dev
        ):
            raise ValueError(
                f"defer: workspace {tuple(ws.shape)}, expected contiguous fp32 {(s, m, k0)}"
            )
        return ws
    return torch.empty((s, m, k0), dtype=torch.float32, device=dev)


def gemm3(
    pf,
    pd,
    w,
    w2,
    y,
    y2,
    pro,
    pdl,
    nsq=False,
    src=None,
    pns=False,
    two_cta=False,
    pre=None,
    force_cluster2=False,
    defer=None,
):
    """``defer``: ``defer.query`` returns the split-K workspace spec ``(S, RG, H0)`` of this call's route (None: no reduce launch) without launching anything; ``defer.ws`` (an (S, M, K) fp32 buffer of that spec) makes the split GEMM write its partials there and SKIPS the reduce (rows [0, H0) of ``y`` are written directly; the consumer sums rows [H0, M) in the reduce's order: ``layer_bwd_three_term_prologue_rows._dn_grouped``)."""
    m = y.shape[0]
    n, k0 = w.shape
    two = w2 is not None
    k1 = w2.shape[1] if two else 0
    nsm = _nsm(y.device)
    plan_pro = 0 if pro == 3 else pro
    cfg, cl, grp = _plan(m, k0, k1, n, plan_pro, nsm, nsq)
    override = _OVR.get((m, k0, k1, n, plan_pro, nsq))
    if override is not None:
        cfg, cl, grp = override
    if pro == 3 and m == 128 and k0 == 2048 and grp == 16:
        if n == 3584:
            grp = 12
        elif n == 6144 or n == 14336:
            grp = 14
    if force_cluster2:
        cfg, cl, grp = None, 1, 2
    ncl = 1
    wt0 = w.t()
    wt1 = w2.t() if two else wt0
    if pro == 0 and two_cta:
        cfg, cl, grp, pns = None, 1, 1, False
        fn = _get_gemm_2c(two, pdl, 0, False, 1)
    elif cfg is None and pro in (0, 3) and pns:
        fn = None
        grp = 1
    elif cfg is None:
        pg, pk, pv, hq = src if pro == 3 else (pf, pf, pf.unsqueeze(0), 0)
        narrow = pro == 3 and m <= 128 and k0 <= 1024
        grp = (36 if k0 < 640 else 24) if narrow else NS_GRP_MAP.get(grp, grp)
        ctas = (-(-k0 // 256) + -(-k1 // 256)) * -(-m // UM) * grp
        if force_cluster2 and ctas <= nsm:
            ncl = 2
        elif (
            grp in (2, 4)
            and ctas <= min(nsm, 32 * grp if grp == 4 else 64 * grp)
            or (grp == 3 and _cl3_fits(ctas // grp, nsm))
        ):
            ncl = grp
        no_dps = pro == 3 and m == 16384 and k0 == 2048
        dps = (
            _dps_plan(m, k0, n, grp, nsm)
            if (ncl == 1 or ncl == 3) and not two and pro in (0, 3) and not no_dps
            else None
        )
        if dps is not None:
            mdp, s = dps
            spec = (
                (s, 1 if s <= RED_B + 1 else 2, mdp * UM) if defer is not None and not two else None
            )
            if spec is not None and getattr(defer, "query", False):
                return spec
            fd = _get_gemm_ns(
                two, pdl, pro, n // 32, s, 1, True, False, _early_split(pro, two, m, k0)
            )
            ws = _defer_ws(defer if spec is not None else None, s, m, k0, y.device)
            r0 = mdp * UM * k0
            a = (ws.view(s, -1)[:, r0:], y.view(-1)[r0:])
            fr = _get_reduce(1 if s <= RED_B + 1 else 2, s)
            y1 = y.view(1, m, k0)
            if pre is not None:
                pre()
            fd(wt0, wt0, pf, pd, pg, pk, pv, y1, ws, hq, mdp)
            if spec is not None:
                return spec
            fr(*a, *a, m * k0 - r0, 0)
            return
        f0 = _get_gemm_ns(
            two, pdl, pro, n // 32, grp, ncl, False, narrow, _early_split(pro, two, m, k0)
        )

        def fn(*a):
            return f0(*a[:4], pg, pk, pv, *a[4:6], hq)

    else:
        cfg = _split_warps(_wide(cfg, n, cl * grp), (m, k0, k1, n, pro))
        fn = _get_gemm(cfg, two, cl, pdl, pro, n // (cfg[1] * cfg[6]), cl * grp)
    nsplit = cl * grp
    if grp == 1 or ncl == grp:
        if defer is not None and getattr(defer, "query", False):
            return None
        out0 = y.view(1, m, k0)
        out1 = y2.view(1, m, k1) if two else out0
        if cfg is None and pro == 0 and pns:
            nt = (-(-k0 // 256) + -(-k1 // 256)) * -(-m // UM)
            fp = _get_gemm_pns(two, pdl)
            if pre is not None:
                pre()
            fp(wt0, wt1, pf, pf, pf, pf.unsqueeze(0), out0, out1, min(nt, nsm), 0)
            return
        if cfg is None and pro == 3 and pns:
            nt = -(-k0 // 256) * -(-m // UM)
            pg, pk, pv, hq = src
            fp = _get_gemm_pns(two, pdl, 3)
            if pre is not None:
                pre()
            fp(wt0, wt1, pf, pg, pk, pv, out0, out1, min(nt, nsm), hq)
            return
        if pre is not None:
            pre()
        if cfg is None:
            fn(wt0, wt1, pf, pd, out0, out1, nsplit)
        else:
            fn(wt0, wt1, pf, pd, out0, out1)
        return
    dev = y.device
    rg = 1 if grp <= RED_B + 1 else 2 if grp <= 2 * RED_B + 2 else 4
    spec = (grp, rg, 0) if defer is not None and not two and y.is_contiguous() else None
    if spec is not None and getattr(defer, "query", False):
        return spec
    ws0 = _defer_ws(defer if spec is not None else None, grp, m, k0, dev)
    ws1 = torch.empty((grp, m, k1), dtype=torch.float32, device=dev) if two else ws0
    yc = y if y.is_contiguous() else torch.empty(y.shape, dtype=y.dtype, device=dev)
    y2c = (
        (y2 if y2.is_contiguous() else torch.empty(y2.shape, dtype=y2.dtype, device=dev))
        if two
        else None
    )
    ra = (
        ws0.view(grp, -1),
        yc.view(-1),
        ws1.view(grp, -1),
        y2c.view(-1) if two else yc.view(-1),
        m * k0,
        m * k1 if two else 0,
    )
    fr = _get_reduce(rg, grp)
    if pre is not None:
        pre()
    if cfg is None:
        fn(wt0, wt1, pf, pd, ws0, ws1, nsplit)
    else:
        fn(wt0, wt1, pf, pd, ws0, ws1)
    if spec is not None:
        return spec
    fr(*ra)
    if yc is not y:
        y.copy_(yc)
    if two and y2c is not y2:
        y2.copy_(y2c)


def qkv_norm_bwd(dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, pdl):
    m = qk.shape[0]
    n = w.shape[0]
    hq = int(hq)
    nsm = _nsm(dx.device)
    prep_r = 1 if 64 < m <= 128 else 4 if m >= 512 else PREP_R
    if _plan(m, w.shape[1], 0, n, 0, nsm, True)[0] is None:
        p = torch.empty((m, 2 * hq * DH), dtype=torch.float32, device=dx.device)
        fp = _get_prep(pdl, True, prep_r, 16 if 64 < m <= 128 else PREP_WARPS)
        pns = (
            m >= 16384
            and w.shape[1] == 2048
            and n <= 3584
            and -(-w.shape[1] // 256) * -(-m // UM) >= nsm
        )
        gemm3(
            p,
            p,
            w,
            None,
            dx,
            None,
            3,
            True,
            nsq=True,
            src=(dgq, dgk, dv, hq),
            pns=pns,
            pre=lambda: fp(dq, dk, dv, dgq, dgk, qk, g_q, g_k, p, hq, eps),
        )
        return
    p = torch.empty((m, n), dtype=torch.float32, device=dx.device)
    fp = _get_prep(pdl, False, prep_r, 16 if 64 < m <= 128 else PREP_WARPS)
    gemm3(
        p,
        p,
        w,
        None,
        dx,
        None,
        0,
        True,
        nsq=True,
        pre=lambda: fp(dq, dk, dv, dgq, dgk, qk, g_q, g_k, p, hq, eps),
    )


def o_dv_bwd(dy, w_o, w_dv, go, gd, pdl, pns=False):
    gemm3(dy, dy, w_o, w_dv, go, gd, 0, pdl, pns=pns)


def o_dv_bwd_cluster2(dy, w_o, w_dv, go, gd, pdl):
    gemm3(dy, dy, w_o, w_dv, go, gd, 0, pdl, force_cluster2=True)


def gate_up_bwd(dh, gu, w, dx, pdl, defer=None):
    return gemm3(gu, dh, w, None, dx, None, 2, pdl, defer=defer)


def down_bwd(dy, w, dh, pdl, pns=False, two_cta=False):
    gemm3(dy, dy, w, None, dh, None, 0, pdl, pns=pns, two_cta=two_cta)
