# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FUSED_EMBEDDING embedding backward (B0-B6) in CuTe DSL for sm_80."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Boolean, Float32, Float64, Int32, Uint32, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

NB = 128
HD = 512
LOG2E = 1.4426950408889634


def _block_allreduce(vals, red, nw):
    """Sum each value of ``vals`` over the CTA; every thread gets the totals (fixed order)."""
    warp = cute.arch.warp_idx()
    for i in range(len(vals)):
        red[warp, i] = cute.arch.warp_reduction_sum(vals[i])
    cute.arch.barrier()
    outs = []
    for i in range(len(vals)):
        s = red[0, i]
        for w in range(1, nw):
            s = s + red[w, i]
        outs.append(s)
    cute.arch.barrier()
    return outs


def _block_allmax(v, red, nw):
    """Max of v over the CTA (every thread gets it)."""
    warp = cute.arch.warp_idx()
    red[warp, 0] = cute.arch.warp_reduction_max(v)
    cute.arch.barrier()
    m = red[0, 0]
    for w in range(1, nw):
        m = cute.arch.fmax(m, red[w, 0])
    cute.arch.barrier()
    return m


def _sigmoid(v):
    return cute.arch.rcp_approx(Float32(1.0) + cute.math.exp2(-v * Float32(LOG2E), fastmath=True))


NT_ROW = 128


@cute.kernel
def _k_rowprep1(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    node_pre: cute.Tensor,
    g_in0: cute.Tensor,
    g_node: cute.Tensor,
    amask: cute.Tensor,
    dnp: cute.Tensor,
    dnpP: cute.Tensor,
    eps: Float32,
    ws_dpos: cute.Tensor,
    vflat: cute.Tensor,
    sflat: cute.Tensor,
    wr: cute.Tensor,
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    zbuf: cute.Tensor,
    nz: Int32,
    wn: cute.Tensor,
    wnP: cute.Tensor,
    w2: cute.Tensor,
    w2P: cute.Tensor,
    zf: cute.Tensor,
    zd: cute.Tensor,
    rs1: cute.Tensor,
    NV: cutlass.Constexpr,
    PL: cutlass.Constexpr,
    H16: cutlass.Constexpr,
):
    """B0 + B1 elementwise for one row held in registers (NV = ceil(D / 512) element pairs per thread) -> dnp (fp32, or with PL its bf16 hi / mid / lo planes); per-call workspace zeroing, readout stacking and (PL) the bf16 planes of w_node[:, D:] and w_post2."""
    tid, _, _ = cute.arch.thread_idx()
    rb, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    m_rows = dx0.shape[0]
    live = rb < m_rows
    r = rb
    if rb >= m_rows:
        r = m_rows - 1
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout((NT_ROW // 32, 4), stride=(4, 1)), 16)
    tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
    tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))
    d_ = dx0.shape[1]
    inv_d = Float32(1.0) / Float32(d_)
    am = amask[r] != 0
    xs = []
    gs = []
    dxs = []
    ns = []
    gns = []
    for j in cutlass.range_constexpr(NV):
        k = 2 * (tid + j * NT_ROW)
        kc = k
        if k >= d_:
            kc = 0
        for e in cutlass.range_constexpr(2):
            x = x0[r, kc + e]
            gd = g_in0[kc + e] * dxn0[r, kc + e]
            dxv = dx0[r, kc + e]
            npv = node_pre[r, kc + e]
            gn = g_node[kc + e]
            if k >= d_:
                x = Float32(0.0)
                gd = Float32(0.0)
                dxv = Float32(0.0)
                npv = Float32(0.0)
            xs.append(x)
            gs.append(gd)
            dxs.append(dxv)
            ns.append(npv)
            gns.append(gn)
    s_xx = Float32(0.0)
    s_xgd = Float32(0.0)
    s_vv = Float32(0.0)
    for j in cutlass.range_constexpr(2 * NV):
        s_xx = s_xx + xs[j] * xs[j]
        s_xgd = s_xgd + xs[j] * gs[j]
        v = ns[j] * _sigmoid(ns[j])
        s_vv = s_vv + v * v
    tot = _block_allreduce([s_xx, s_xgd, s_vv], red, NT_ROW // 32)
    r0 = cute.math.rsqrt(tot[0] * inv_d + eps)
    s0 = r0 * (tot[1] * inv_d)
    r1 = cute.math.rsqrt(tot[2] * inv_d + eps)
    amf = Float32(0.0)
    if am:
        amf = Float32(1.0)
    dXs = []
    s_vgd = Float32(0.0)
    for j in cutlass.range_constexpr(2 * NV):
        dX = (dxs[j] + r0 * (gs[j] - xs[j] * r0 * s0)) * amf
        dXs.append(dX * gns[j])
        v = ns[j] * _sigmoid(ns[j])
        s_vgd = s_vgd + v * dX * gns[j]
    tot2 = _block_allreduce([s_vgd], red, NT_ROW // 32)
    s1 = r1 * (tot2[0] * inv_d)
    outs = []
    for j in cutlass.range_constexpr(2 * NV):
        npv = ns[j]
        sg = _sigmoid(npv)
        v = npv * sg
        ds = sg * (Float32(1.0) + npv * (Float32(1.0) - sg))
        outs.append(r1 * (dXs[j] - v * r1 * s1) * ds)
    if const_expr(H16):
        tmpH = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float16)
        tmpHU = cute.make_tensor(cute.recast_ptr(tmpH.iterator, dtype=Uint32), cute.make_layout(2))
        mloc = Float32(0.0)
        for j in cutlass.range_constexpr(2 * NV):
            mloc = cute.arch.fmax(mloc, cute.arch.fmax(outs[j], -outs[j]))
        mx = _block_allmax(mloc, red, NT_ROW // 32)
        sc, inv = _p2scale(mx, tmpU, tmpF)
        for j in cutlass.range_constexpr(NV):
            q = tid + j * NT_ROW
            if 2 * q < d_:
                hw, lw = _split2h(outs[2 * j] * sc, outs[2 * j + 1] * sc, tmpH, tmpHU)
                if live:
                    dnpP[0, r, q] = hw
                    dnpP[1, r, q] = lw
        if tid == 0:
            if live:
                rs1[r] = inv
    else:
        for j in cutlass.range_constexpr(NV):
            q = tid + j * NT_ROW
            if 2 * q < d_:
                if live:
                    if const_expr(PL):
                        wh, wm, wl = _split2w(outs[2 * j], outs[2 * j + 1], tmpU, tmpF)
                        dnpP[0, r, q] = wh
                        dnpP[1, r, q] = wm
                        dnpP[2, r, q] = wl
                    else:
                        dnp[r, 2 * q] = outs[2 * j]
                        dnp[r, 2 * q + 1] = outs[2 * j + 1]
    if tid < 3:
        if live:
            ws_dpos[r, tid] = Float64(0.0)
    nvz = vflat.shape[0]
    for i in cutlass.range(rb * NT_ROW + tid, nvz, nblk * NT_ROW, unroll=4):
        vflat[i] = Float32(0.0)
    nsz = sflat.shape[0]
    for i in cutlass.range(rb * NT_ROW + tid, nsz, nblk * NT_ROW, unroll=4):
        sflat[i] = Float32(0.0)
    for i in cutlass.range(rb * NT_ROW + tid, nz, nblk * NT_ROW, unroll=8):
        zbuf[i] = Float32(0.0)
    nzf = zf.shape[0]
    for i in cutlass.range(rb * NT_ROW + tid, nzf, nblk * NT_ROW, unroll=4):
        zf[i] = Float32(0.0)
    nzd = zd.shape[0]
    for i in cutlass.range(rb * NT_ROW + tid, nzd, nblk * NT_ROW, unroll=4):
        zd[i] = Float64(0.0)
    nw = HD * NB
    for i in cutlass.range(rb * NT_ROW + tid, nw, nblk * NT_ROW, unroll=4):
        rr = i // NB
        cc = i - rr * NB
        a0 = w_occ0[rr, cc]
        a1 = w_mom0[rr, cc]
        a2 = w_occ1[rr, cc]
        a3 = w_mom1[rr, cc]
        wr[i] = a0
        wr[nw + i] = a1
        wr[2 * nw + i] = a2
        wr[3 * nw + i] = a3


@cute.kernel
def _k_wprep(wn: cute.Tensor, wnP: cute.Tensor, w2: cute.Tensor, w2P: cute.Tensor):
    """bf16 hi / mid / lo planes of the B operands (K x N, N contiguous), one float4 per thread: w_node[:, D:] (D x D) then w_post2 (D x 1024)."""
    tid, _, _ = cute.arch.thread_idx()
    b, _, _ = cute.arch.block_idx()
    tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
    tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))
    d_ = wn.shape[0]
    q4 = b * NT_ROW + tid
    dq = d_ // 4
    nq_wn = d_ * dq
    if q4 < nq_wn:
        rr = q4 // dq
        cc = 4 * (q4 - rr * dq)
        wa, wb, wc = _split2w(wn[rr, cc], wn[rr, cc + 1], tmpU, tmpF)
        wd, we, wf = _split2w(wn[rr, cc + 2], wn[rr, cc + 3], tmpU, tmpF)
        wnP[0, rr, cc // 2] = wa
        wnP[0, rr, cc // 2 + 1] = wd
        wnP[1, rr, cc // 2] = wb
        wnP[1, rr, cc // 2 + 1] = we
        wnP[2, rr, cc // 2] = wc
        wnP[2, rr, cc // 2 + 1] = wf
    else:
        q2 = q4 - nq_wn
        if q2 < d_ * (HD // 2):
            rr = q2 // (HD // 2)
            cc = 4 * (q2 - rr * (HD // 2))
            wa, wb, wc = _split2w(w2[rr, cc], w2[rr, cc + 1], tmpU, tmpF)
            wd, we, wf = _split2w(w2[rr, cc + 2], w2[rr, cc + 3], tmpU, tmpF)
            w2P[0, rr, cc // 2] = wa
            w2P[0, rr, cc // 2 + 1] = wd
            w2P[1, rr, cc // 2] = wb
            w2P[1, rr, cc // 2 + 1] = we
            w2P[2, rr, cc // 2] = wc
            w2P[2, rr, cc // 2 + 1] = wf


@cute.jit
def _wprep(wn, wnP, w2, w2P, stream: cuda.CUstream):
    d_ = wn.shape[0]
    nq = d_ * (d_ // 4) + d_ * (HD // 2)
    _k_wprep(wn, wnP, w2, w2P).launch(
        grid=[(nq + NT_ROW - 1) // NT_ROW, 1, 1], block=[NT_ROW, 1, 1], stream=stream
    )


@cute.jit
def _rowprep1(
    dx0,
    dxn0,
    x0,
    node_pre,
    g_in0,
    g_node,
    amask,
    dnp,
    dnpP,
    eps: Float32,
    ws_dpos,
    vflat,
    sflat,
    wr,
    w_occ0,
    w_mom0,
    w_occ1,
    w_mom1,
    zbuf,
    nz: Int32,
    wn,
    wnP,
    w2,
    w2P,
    zf,
    zd,
    rs1,
    nblk: Int32,
    NV: cutlass.Constexpr,
    PL: cutlass.Constexpr,
    H16: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_rowprep1(
        dx0,
        dxn0,
        x0,
        node_pre,
        g_in0,
        g_node,
        amask,
        dnp,
        dnpP,
        eps,
        ws_dpos,
        vflat,
        sflat,
        wr,
        w_occ0,
        w_mom0,
        w_occ1,
        w_mom1,
        zbuf,
        nz,
        wn,
        wnP,
        w2,
        w2P,
        zf,
        zd,
        rs1,
        NV,
        PL,
        H16,
    ).launch(grid=[nblk, 1, 1], block=[NT_ROW, 1, 1], stream=stream)


@cute.kernel
def _k_rowprep2(
    ddn: cute.Tensor,
    p2_pre: cute.Tensor,
    g_disp: cute.Tensor,
    dp2: cute.Tensor,
    dp2P: cute.Tensor,
    eps: Float32,
    rs2: cute.Tensor,
    u2: cute.Tensor,
    iu2: cute.Tensor,
    smax2: cute.Tensor,
    NV: cutlass.Constexpr,
    PL: cutlass.Constexpr,
    H16: cutlass.Constexpr,
):
    """B2 elementwise for one row held in registers -> dp2 (fp32 or bf16 planes)."""
    tid, _, _ = cute.arch.thread_idx()
    r, _, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout((NT_ROW // 32, 4), stride=(4, 1)), 16)
    tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
    tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))
    d_ = ddn.shape[1]
    inv_d = Float32(1.0) / Float32(d_)
    ps = []
    cs = []
    for j in cutlass.range_constexpr(NV):
        k = 2 * (tid + j * NT_ROW)
        kc = k
        if k >= d_:
            kc = 0
        for e in cutlass.range_constexpr(2):
            p = p2_pre[r, kc + e]
            c = g_disp[kc + e] * ddn[r, kc + e]
            if k >= d_:
                p = Float32(0.0)
                c = Float32(0.0)
            ps.append(p)
            cs.append(c)
    s_vv = Float32(0.0)
    s_vgd = Float32(0.0)
    for j in cutlass.range_constexpr(2 * NV):
        v = ps[j] * _sigmoid(ps[j])
        s_vv = s_vv + v * v
        s_vgd = s_vgd + v * cs[j]
    tot = _block_allreduce([s_vv, s_vgd], red, NT_ROW // 32)
    r2 = cute.math.rsqrt(tot[0] * inv_d + eps)
    s2 = r2 * (tot[1] * inv_d)
    outs = []
    for j in cutlass.range_constexpr(2 * NV):
        p = ps[j]
        sg = _sigmoid(p)
        v = p * sg
        ds = sg * (Float32(1.0) + p * (Float32(1.0) - sg))
        outs.append(r2 * (cs[j] - v * r2 * s2) * ds)
    if const_expr(H16):
        tmpH = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float16)
        tmpHU = cute.make_tensor(cute.recast_ptr(tmpH.iterator, dtype=Uint32), cute.make_layout(2))
        mloc = Float32(0.0)
        l1 = Float32(0.0)
        for j in cutlass.range_constexpr(2 * NV):
            av = cute.arch.fmax(outs[j], -outs[j])
            mloc = cute.arch.fmax(mloc, av)
            l1 = l1 + av
        wm2 = Float32(0.0)
        nsm2 = smax2.shape[0]
        for q in cutlass.range(tid, nsm2, NT_ROW):
            wm2 = cute.arch.fmax(wm2, smax2[q])
        mx = _block_allmax(mloc, red, NT_ROW // 32)
        wmx = _block_allmax(wm2, red, NT_ROW // 32)
        l1t = _block_allreduce([l1], red, NT_ROW // 32)
        sc, inv = _p2scale(mx, tmpU, tmpF)
        for j in cutlass.range_constexpr(NV):
            q = tid + j * NT_ROW
            if 2 * q < d_:
                hw, lw = _split2h(outs[2 * j] * sc, outs[2 * j + 1] * sc, tmpH, tmpHU)
                dp2P[0, r, q] = hw
                dp2P[1, r, q] = lw
        su, isu = _p2scale(Float32(1.125) * l1t[0] * wmx, tmpU, tmpF)
        if tid == 0:
            rs2[r] = inv
            u2[r] = su
            iu2[r] = isu
    else:
        for j in cutlass.range_constexpr(NV):
            q = tid + j * NT_ROW
            if 2 * q < d_:
                if const_expr(PL):
                    wh, wm, wl = _split2w(outs[2 * j], outs[2 * j + 1], tmpU, tmpF)
                    dp2P[0, r, q] = wh
                    dp2P[1, r, q] = wm
                    dp2P[2, r, q] = wl
                else:
                    dp2[r, 2 * q] = outs[2 * j]
                    dp2[r, 2 * q + 1] = outs[2 * j + 1]


@cute.jit
def _rowprep2(
    ddn,
    p2_pre,
    g_disp,
    dp2,
    dp2P,
    eps: Float32,
    rs2,
    u2,
    iu2,
    smax2,
    NV: cutlass.Constexpr,
    PL: cutlass.Constexpr,
    H16: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_rowprep2(ddn, p2_pre, g_disp, dp2, dp2P, eps, rs2, u2, iu2, smax2, NV, PL, H16).launch(
        grid=[ddn.shape[0], 1, 1], block=[NT_ROW, 1, 1], stream=stream
    )


NT_CS = 1024
CS_W = 32
CS_RG = NT_CS // (CS_W // 2)


@cute.jit
def _cs_strip(
    w: cute.Tensor,
    wp: cute.Tensor,
    cinv: cute.Tensor,
    smax: cute.Tensor,
    b: Int32,
    red: cute.Tensor,
    cmx: cute.Tensor,
):
    """One CS_W-column strip of a (K, N) fp32 weight -> fp16 hi / lo planes wp (2, K, N / 2) (f16x2 words) under exact per-column power-of-two scales (max |column| * scale in [2^14, 2^15)); the inverse scales to cinv, the strip's max |w| to smax[b]."""
    tid, _, _ = cute.arch.thread_idx()
    tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
    tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))
    tmpH = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float16)
    tmpHU = cute.make_tensor(cute.recast_ptr(tmpH.iterator, dtype=Uint32), cute.make_layout(2))
    cp = tid % (CS_W // 2)
    rg = tid // (CS_W // 2)
    n0 = b * CS_W + 2 * cp
    k_ = w.shape[0]
    m0 = Float32(0.0)
    m1 = Float32(0.0)
    for k in cutlass.range(rg, k_, CS_RG, unroll=4):
        a0 = w[k, n0]
        a1 = w[k, n0 + 1]
        m0 = cute.arch.fmax(m0, cute.arch.fmax(a0, -a0))
        m1 = cute.arch.fmax(m1, cute.arch.fmax(a1, -a1))
    red[rg, 2 * cp] = m0
    red[rg, 2 * cp + 1] = m1
    cute.arch.barrier()
    if tid < CS_W:
        cm = red[0, tid]
        for q in cutlass.range_constexpr(1, CS_RG):
            cm = cute.arch.fmax(cm, red[q, tid])
        cmx[tid] = cm
    cute.arch.barrier()
    c0 = cmx[2 * cp]
    c1 = cmx[2 * cp + 1]
    s0, i0 = _p2scale(c0, tmpU, tmpF)
    s1, i1 = _p2scale(c1, tmpU, tmpF)
    for k in cutlass.range(rg, k_, CS_RG, unroll=4):
        hw, lw = _split2h(w[k, n0] * s0, w[k, n0 + 1] * s1, tmpH, tmpHU)
        wp[0, k, b * (CS_W // 2) + cp] = hw
        wp[1, k, b * (CS_W // 2) + cp] = lw
    if rg == 0:
        cinv[n0] = i0
        cinv[n0 + 1] = i1
    if tid == 0:
        sm = cmx[0]
        for q in cutlass.range_constexpr(1, CS_W):
            sm = cute.arch.fmax(sm, cmx[q])
        smax[b] = sm


@cute.kernel
def _k_cs3(
    w1: cute.Tensor,
    p1: cute.Tensor,
    c1: cute.Tensor,
    x1: cute.Tensor,
    w2: cute.Tensor,
    p2: cute.Tensor,
    c2: cute.Tensor,
    x2: cute.Tensor,
    w3: cute.Tensor,
    p3: cute.Tensor,
    c3: cute.Tensor,
    x3: cute.Tensor,
):
    """Three column-scaled splits in one launch (CTA-uniform role by strip index, like FusedPP)."""
    b, _, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(Float32, cute.make_layout((CS_RG, CS_W), stride=(CS_W, 1)), 16)
    cmx = smem.allocate_tensor(Float32, cute.make_layout((CS_W,)), 16)
    n1 = w1.shape[1] // CS_W
    n2 = w2.shape[1] // CS_W
    if b < n1:
        _cs_strip(w1, p1, c1, x1, b, red, cmx)
    else:
        if b < n1 + n2:
            _cs_strip(w2, p2, c2, x2, b - n1, red, cmx)
        else:
            _cs_strip(w3, p3, c3, x3, b - n1 - n2, red, cmx)


@cute.jit
def _cs3(w1, p1, c1, x1, w2, p2, c2, x2, w3, p3, c3, x3, stream: cuda.CUstream):
    nb = (w1.shape[1] + w2.shape[1] + w3.shape[1]) // CS_W
    _k_cs3(w1, p1, c1, x1, w2, p2, c2, x2, w3, p3, c3, x3).launch(
        grid=[nb, 1, 1], block=[NT_CS, 1, 1], stream=stream
    )


EPI_PLAIN, EPI_ROWMASK, EPI_DSILU, EPI_READOUT = 0, 1, 2, 3


_HI = 0xFFFF0000
_RND = 0x8000


def _split3(fu, ff, wh, wm, wl, tmpU, tmpF, offs):
    """fp32 -> three bf16 pieces (hi, mid, lo; each rounded to nearest on the bit pattern, residuals exact in fp32: x = hi + mid + lo to ~2^-25 relative), packed in pairs into the bf16 MMA fragments (memory order)."""
    for o in offs:
        hs = []
        ms = []
        ls = []
        for e in range(2):
            xu = fu[o + e]
            xf = ff[o + e]
            hu = (xu + Uint32(_RND)) & Uint32(_HI)
            tmpU[0] = hu
            r1 = xf - tmpF[0]
            tmpF[1] = r1
            mu = (tmpU[1] + Uint32(_RND)) & Uint32(_HI)
            tmpU[2] = mu
            r2 = r1 - tmpF[2]
            tmpF[3] = r2
            lu = (tmpU[3] + Uint32(_RND)) & Uint32(_HI)
            hs.append(hu)
            ms.append(mu)
            ls.append(lu)
        wh[o >> 1] = (hs[0] >> Uint32(16)) | hs[1]
        wm[o >> 1] = (ms[0] >> Uint32(16)) | ms[1]
        wl[o >> 1] = (ls[0] >> Uint32(16)) | ls[1]


def _split2w(x0, x1, tmpU, tmpF):
    """Two fp32 values -> packed bf16x2 words (hi, mid, lo): round to nearest on the bit pattern, exact residuals (x = hi + mid + lo to ~2^-25 relative)."""
    hs = []
    ms = []
    ls = []
    for x in (x0, x1):
        tmpF[0] = x
        xu = tmpU[0]
        hu = (xu + Uint32(_RND)) & Uint32(_HI)
        tmpU[1] = hu
        r1 = x - tmpF[1]
        tmpF[2] = r1
        mu = (tmpU[2] + Uint32(_RND)) & Uint32(_HI)
        tmpU[3] = mu
        r2 = r1 - tmpF[3]
        tmpF[0] = r2
        lu = (tmpU[0] + Uint32(_RND)) & Uint32(_HI)
        hs.append(hu)
        ms.append(mu)
        ls.append(lu)
    return (
        (hs[0] >> Uint32(16)) | hs[1],
        (ms[0] >> Uint32(16)) | ms[1],
        (ls[0] >> Uint32(16)) | ls[1],
    )


def _split2h(x0, x1, tmpH, tmpHU):
    """Two fp32 values (already scaled into the fp16 range) -> packed f16x2 words (hi, lo): hi = rn16(x), lo = rn16(x - hi) (x = hi + lo to ~2^-23 relative; the residual is exact in fp32)."""
    h0 = cutlass.Float16(x0)
    h1 = cutlass.Float16(x1)
    l0 = cutlass.Float16(x0 - Float32(h0))
    l1 = cutlass.Float16(x1 - Float32(h1))
    tmpH[0] = h0
    tmpH[1] = h1
    tmpH[2] = l0
    tmpH[3] = l1
    return tmpHU[0], tmpHU[1]


def _p2scale(mx, tmpU, tmpF):
    """Exact power-of-two (scale, inverse) from the data: mx * scale in [2^14, 2^15) (mx >= 0; the biased exponent is clamped to [30, 254] so both stay normal fp32)."""
    tmpF[0] = cute.arch.fmin(cute.arch.fmax(mx, Float32(2.0**-97)), Float32(2.0**127))
    e = (tmpU[0] >> Uint32(23)) & Uint32(0xFF)
    tmpU[1] = (Uint32(268) - e) << Uint32(23)
    tmpU[2] = (e - Uint32(14)) << Uint32(23)
    return tmpF[1], tmpF[2]


def _split4_store(rf, ru, base, tmpU, tmpF, su, w0, pstride):
    """Split the 4 consecutive fp32 values rf[base .. base + 3] into bf16 hi / mid / lo (round to nearest on the bit pattern, exact fp32 residuals) and store them as 2 packed words per plane at word offset w0 of the Uint32 view ``su`` (planes ``pstride`` words apart)."""
    for q in range(2):
        hs = []
        ms = []
        ls = []
        for e in range(2):
            xu = ru[base + 2 * q + e]
            xf = rf[base + 2 * q + e]
            hu = (xu + Uint32(_RND)) & Uint32(_HI)
            tmpU[0] = hu
            r1 = xf - tmpF[0]
            tmpF[1] = r1
            mu = (tmpU[1] + Uint32(_RND)) & Uint32(_HI)
            tmpU[2] = mu
            r2 = r1 - tmpF[2]
            tmpF[3] = r2
            lu = (tmpU[3] + Uint32(_RND)) & Uint32(_HI)
            hs.append(hu)
            ms.append(mu)
            ls.append(lu)
        su[w0 + q] = (hs[0] >> Uint32(16)) | hs[1]
        su[w0 + pstride + q] = (ms[0] >> Uint32(16)) | ms[1]
        su[w0 + 2 * pstride + q] = (ls[0] >> Uint32(16)) | ls[1]


@cute.jit
def _epilogue(
    acc,
    tCcC,
    tCgC,
    mC: cute.Tensor,
    mP: cute.Tensor,
    mAux: cute.Tensor,
    mRow: cute.Tensor,
    m_total: Int32,
    tmpU,
    tmpF,
    epi: cutlass.Constexpr,
    split: cutlass.Constexpr,
    pout: cutlass.Constexpr,
):
    """Row mask / silu'(h_pre) / readout scaling, then fp32 stores (atomic adds when split-K) or, with ``pout``, the bf16 hi / mid / lo planes of the result (mP: (3, M, N / 2) packed words)."""
    n_acc = cute.size(acc)
    for i in cutlass.range_constexpr(n_acc):
        crd = tCcC[i]
        row = crd[0]
        col = crd[1]
        rowc = row
        if row >= m_total:
            rowc = m_total - 1
        v = acc[i]
        if const_expr(epi == EPI_ROWMASK):
            if mRow[rowc] == 0:
                v = Float32(0.0)
        elif const_expr(epi == EPI_DSILU):
            hp = mAux[rowc, col]
            sg = _sigmoid(hp)
            v = v * (sg * (Float32(1.0) + hp * (Float32(1.0) - sg)))
        elif const_expr(epi == EPI_READOUT):
            s = col // NB
            nn = col - s * NB
            g = s // 4
            j = s - g * 4
            oc = mAux[rowc, g * NB + nn]
            f = -Float32(1.0)
            if j == 0:
                f = cute.arch.rcp_approx(Float32(1.0) + oc)
                if oc < Float32(0.0):
                    f = Float32(0.0)
            v = v * f
        acc[i] = v
    if const_expr(pout):
        for i in cutlass.range_constexpr(n_acc // 2):
            crd = tCcC[2 * i]
            row = crd[0]
            col = crd[1]
            if row < m_total:
                wh, wm, wl = _split2w(acc[2 * i], acc[2 * i + 1], tmpU, tmpF)
                mP[0, row, col // 2] = wh
                mP[1, row, col // 2] = wm
                mP[2, row, col // 2] = wl
    else:
        for i in cutlass.range_constexpr(n_acc):
            crd = tCcC[i]
            row = crd[0]
            col = crd[1]
            if row < m_total:
                if const_expr(split > 1):
                    cute.arch.atomic_add(mC.iterator + cute.crd2idx((row, col), mC.layout), acc[i])
                else:
                    tCgC[i] = acc[i]


class QGemm:
    """C = A @ B on the tensor cores in gemm_core's six_term mode from operands that are ALREADY split into bf16 hi / mid / lo planes by their producers (A: (M, K, 3) K-major, B: (N, K, 3) N-major)."""

    def __init__(self, bm, bn, wm, wn, stages, epi, pout):
        self.bm, self.bn, self.bk = bm, bn, 32
        self.wm, self.wn = wm, wn
        self.threads = wm * wn * 32
        self.stages = stages
        self.epi = epi
        self.pout = pout
        self.split = 1
        self.lda_s = self.bk + 8
        self.ldb_s = bn + 8

    def smem_elems(self):
        """bf16 elements of the S-stage A / B plane buffers."""
        return (self.bm * self.lda_s + self.bk * self.ldb_s) * 3 * self.stages

    def prep(self, mA, mC):
        """Static copy / MMA objects, smem layouts and the grid of this GEMM (N = mC.shape[1])."""
        bm, bn, bk, T, S = self.bm, self.bn, self.bk, self.threads, self.stages
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        tA = cute.make_layout((T // 4, 4), stride=(4, 1))
        vA = cute.make_layout((1, 8))
        nb8 = bn // 8
        tB = cute.make_layout((nb8, T // nb8), stride=(1, nb8))
        vB = cute.make_layout((8, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(atom, tA, vA)
        tiled_copy_B = cute.make_tiled_copy_tv(atom, tB, vB)
        pa = bm * self.lda_s
        pb = bk * self.ldb_s
        sA_layout = cute.make_layout((bm, bk, 3, S), stride=(self.lda_s, 1, pa, 3 * pa))
        sB_layout = cute.make_layout((bn, bk, 3, S), stride=(1, self.ldb_s, pb, 3 * pb))
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        gx = (mA.shape[0] + bm - 1) // bm
        gy = mC.shape[1] // bn
        return sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma, gx, gy, 1

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        stream: cuda.CUstream,
    ):
        sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma, gx, gy, gz = self.prep(mA, mC)
        self.kernel(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(grid=[gx, gy, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        sbase = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(self.smem_elems()), 16)
        self.body(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
            bidx,
            bidy,
            bidz,
            sbase,
        )

    @cute.jit
    def body(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        bidx: Int32,
        bidy: Int32,
        bidz: Int32,
        sbase: cute.Tensor,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.stages
        tidx, _, _ = cute.arch.thread_idx()
        thr_mma = tiled_mma.get_slice(tidx)
        m_total = mA.shape[0]
        sA = cute.make_tensor(sbase.iterator, sA_layout)
        sB = cute.make_tensor(sbase.iterator + cute.cosize(sA_layout), sB_layout)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = []
        tAsA = []
        tBgB = []
        tBsB = []
        for p in cutlass.range_constexpr(3):
            gA = cute.local_tile(mA[None, None, p], tiler=(bm, bk), coord=(bidx, None))
            gB = cute.local_tile(mB[None, None, p], tiler=(bn, bk), coord=(bidy, None))
            tAgA.append(thr_copy_A.partition_S(gA))
            tAsA.append(thr_copy_A.partition_D(sA[None, None, p, None]))
            tBgB.append(thr_copy_B.partition_S(gB))
            tBsB.append(thr_copy_B.partition_D(sB[None, None, p, None]))
        mcA = cute.make_identity_tensor((mA.shape[0], mA.shape[1]))
        cA = cute.local_tile(mcA, tiler=(bm, bk), coord=(bidx, None))
        tAcA = thr_copy_A.partition_S(cA)
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAsA[0].shape[0][1], cute.size(tAsA[0], mode=[1]), cute.size(tAsA[0], mode=[2])),
                stride=(cute.size(tAsA[0], mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in cutlass.range_constexpr(tApA.shape[0]):
            for m in cutlass.range_constexpr(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], m_total)

        for st in cutlass.range_constexpr(S - 1):
            if st < k_tiles:
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tiled_copy_A,
                        tAgA[p][None, None, None, st],
                        tAsA[p][None, None, None, st],
                        pred=tApA,
                    )
                    cute.copy(
                        tiled_copy_B, tBgB[p][None, None, None, st], tBsB[p][None, None, None, st]
                    )
            cute.arch.cp_async_commit_group()

        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16),
            tiled_mma,
        )
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), cutlass.BFloat16),
            tiled_mma,
        )
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        tCsA = thr_s2r_A.partition_S(sA)
        tCsB = thr_s2r_B.partition_S(sB)
        tCsA_m = thr_mma.partition_A(sA[None, None, 0, 0])
        tCsB_m = thr_mma.partition_B(sB[None, None, 0, 0])
        rAh = tiled_mma.make_fragment_A(tCsA_m)
        rAm = tiled_mma.make_fragment_A(tCsA_m)
        rAl = tiled_mma.make_fragment_A(tCsA_m)
        rBh = tiled_mma.make_fragment_B(tCsB_m)
        rBm = tiled_mma.make_fragment_B(tCsB_m)
        rBl = tiled_mma.make_fragment_B(tCsB_m)
        rAh_v = thr_s2r_A.retile(rAh)
        rAm_v = thr_s2r_A.retile(rAm)
        rAl_v = thr_s2r_A.retile(rAl)
        rBh_v = thr_s2r_B.retile(rBh)
        rBm_v = thr_s2r_B.retile(rBm)
        rBl_v = thr_s2r_B.retile(rBl)
        gC = cute.local_tile(mC, tiler=(bm, bn), coord=(bidx, bidy))
        tCgC = thr_mma.partition_C(gC)
        acc = tiled_mma.make_fragment_C(tCgC)
        part = tiled_mma.make_fragment_C(tCgC)
        acc.fill(0.0)
        k_block_max = cute.size(rAh, mode=[2])
        tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
        tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))

        for kt in cutlass.range(k_tiles):
            cute.arch.cp_async_wait_group(S - 2)
            cute.arch.barrier()
            stage = kt % S
            nk = kt + S - 1
            if nk < k_tiles:
                ws = nk % S
                for p in cutlass.range_constexpr(3):
                    cute.copy(
                        tiled_copy_A,
                        tAgA[p][None, None, None, nk],
                        tAsA[p][None, None, None, ws],
                        pred=tApA,
                    )
                    cute.copy(
                        tiled_copy_B, tBgB[p][None, None, None, nk], tBsB[p][None, None, None, ws]
                    )
            cute.arch.cp_async_commit_group()
            part.fill(0.0)
            for kb in cutlass.range_constexpr(k_block_max):
                cute.copy(s2r_A, tCsA[None, None, kb, 0, stage], rAh_v[None, None, kb])
                cute.copy(s2r_A, tCsA[None, None, kb, 1, stage], rAm_v[None, None, kb])
                cute.copy(s2r_A, tCsA[None, None, kb, 2, stage], rAl_v[None, None, kb])
                cute.copy(s2r_B, tCsB[None, None, kb, 0, stage], rBh_v[None, None, kb])
                cute.copy(s2r_B, tCsB[None, None, kb, 1, stage], rBm_v[None, None, kb])
                cute.copy(s2r_B, tCsB[None, None, kb, 2, stage], rBl_v[None, None, kb])
                cute.gemm(tiled_mma, part, rAm[None, None, kb], rBm[None, None, kb], part)
                cute.gemm(tiled_mma, part, rAh[None, None, kb], rBl[None, None, kb], part)
                cute.gemm(tiled_mma, part, rAl[None, None, kb], rBh[None, None, kb], part)
                cute.gemm(tiled_mma, part, rAh[None, None, kb], rBm[None, None, kb], part)
                cute.gemm(tiled_mma, part, rAm[None, None, kb], rBh[None, None, kb], part)
                cute.gemm(tiled_mma, part, rAh[None, None, kb], rBh[None, None, kb], part)
            acc.store(acc.load() + part.load())
        cute.arch.cp_async_wait_group(0)

        mcC = cute.make_identity_tensor(mC.shape)
        cC = cute.local_tile(mcC, tiler=(bm, bn), coord=(bidx, bidy))
        tCcC = thr_mma.partition_C(cC)
        _epilogue(acc, tCcC, tCgC, mC, mP, mAux, mRow, m_total, tmpU, tmpF, self.epi, 1, self.pout)


@cute.jit
def _epilogue_h(
    acc,
    tCcC,
    tCgC,
    mC: cute.Tensor,
    mP: cute.Tensor,
    mAux: cute.Tensor,
    mRow: cute.Tensor,
    mRs: cute.Tensor,
    mCs: cute.Tensor,
    mU: cute.Tensor,
    m_total: Int32,
    tmpU,
    tmpF,
    tmpH,
    tmpHU,
    epi: cutlass.Constexpr,
    pout: cutlass.Constexpr,
):
    """HGemm epilogue: undo the exact power-of-two operand scales (row: mRs[row], column: mCs[col]), then the row mask / silu'(h_pre) / readout scaling; fp32 stores, or (pout) fp16 hi / lo planes of the result under the output row scale mU[row] (mP: (2, M, N / 2) f16x2 words)."""
    n_acc = cute.size(acc)
    for i in cutlass.range_constexpr(n_acc):
        crd = tCcC[i]
        row = crd[0]
        col = crd[1]
        rowc = row
        if row >= m_total:
            rowc = m_total - 1
        v = acc[i] * (mRs[rowc] * mCs[col])
        if const_expr(epi == EPI_ROWMASK):
            if mRow[rowc] == 0:
                v = Float32(0.0)
        elif const_expr(epi == EPI_DSILU):
            hp = mAux[rowc, col]
            sg = _sigmoid(hp)
            v = v * (sg * (Float32(1.0) + hp * (Float32(1.0) - sg)))
        elif const_expr(epi == EPI_READOUT):
            s = col // NB
            nn = col - s * NB
            g = s // 4
            j = s - g * 4
            oc = mAux[rowc, g * NB + nn]
            f = -Float32(1.0)
            if j == 0:
                f = cute.arch.rcp_approx(Float32(1.0) + oc)
                if oc < Float32(0.0):
                    f = Float32(0.0)
            v = v * f
        acc[i] = v
    if const_expr(pout):
        for i in cutlass.range_constexpr(n_acc // 2):
            crd = tCcC[2 * i]
            row = crd[0]
            col = crd[1]
            if row < m_total:
                u = mU[row]
                hw, lw = _split2h(acc[2 * i] * u, acc[2 * i + 1] * u, tmpH, tmpHU)
                mP[0, row, col // 2] = hw
                mP[1, row, col // 2] = lw
    else:
        for i in cutlass.range_constexpr(n_acc):
            crd = tCcC[i]
            row = crd[0]
            if row < m_total:
                tCgC[i] = acc[i]


class HGemm:
    """C = A @ B on the tensor cores from fp16 hi / lo planes under exact power-of-two scales (A: (M, K, 2) K-major, row-scaled; B: (N, K, 2) N-major, column-scaled), produced by the operands' producers: three products per k16 (hl, lh, hh: the 3xTF32 structure with fp16 pieces) into a partial fp32 accumulator promoted every k-tile (32 k) into the fp32 accumulator; the epilogue undoes the scales exactly."""

    def __init__(self, bm, bn, wm, wn, stages, epi, pout, pipe=True):
        self.pipe = pipe
        self.bm, self.bn, self.bk = bm, bn, 32
        self.wm, self.wn = wm, wn
        self.threads = wm * wn * 32
        self.stages = stages
        self.epi = epi
        self.pout = pout
        self.lda_s = self.bk
        self.ldb_s = bn + 8

    def smem_elems(self):
        return (self.bm * self.lda_s + self.bk * self.ldb_s) * 2 * self.stages

    def prep(self, mA, mC):
        bm, bn, bk, T, S = self.bm, self.bn, self.bk, self.threads, self.stages
        atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), cutlass.Float16, num_bits_per_copy=128
        )
        tA = cute.make_layout((T // 4, 4), stride=(4, 1))
        vA = cute.make_layout((1, 8))
        nb8 = bn // 8
        tB = cute.make_layout((nb8, T // nb8), stride=(1, nb8))
        vB = cute.make_layout((8, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(atom, tA, vA)
        tiled_copy_B = cute.make_tiled_copy_tv(atom, tB, vB)
        pa = bm * self.lda_s
        pb = bk * self.ldb_s
        sA_layout = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 3),
            0,
            cute.make_layout((bm, bk, 2, S), stride=(self.lda_s, 1, pa, 2 * pa)),
        )
        sB_layout = cute.make_layout((bn, bk, 2, S), stride=(1, self.ldb_s, pb, 2 * pb))
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        gx = (mA.shape[0] + bm - 1) // bm
        gy = mC.shape[1] // bn
        return sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma, gx, gy

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        mRs: cute.Tensor,
        mCs: cute.Tensor,
        mU: cute.Tensor,
        k_tiles: Int32,
        nctas: Int32,
        stream: cuda.CUstream,
    ):
        sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma, gx, gy = self.prep(mA, mC)
        self.kernel(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            mRs,
            mCs,
            mU,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(grid=[nctas, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.jit
    def _prologue(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tile: Int32,
        gy: Int32,
        k_tiles: Int32,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
    ):
        """cp.async of the first S - 1 k-tiles of tile ``tile`` (S - 1 commit groups)."""
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.stages
        tidx, _, _ = cute.arch.thread_idx()
        bidx = tile // gy
        bidy = tile - bidx * gy
        m_total = mA.shape[0]
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = []
        tAsA = []
        tBgB = []
        tBsB = []
        for p in cutlass.range_constexpr(2):
            gA = cute.local_tile(mA[None, None, p], tiler=(bm, bk), coord=(bidx, None))
            gB = cute.local_tile(mB[None, None, p], tiler=(bn, bk), coord=(bidy, None))
            tAgA.append(thr_copy_A.partition_S(gA))
            tAsA.append(thr_copy_A.partition_D(sA[None, None, p, None]))
            tBgB.append(thr_copy_B.partition_S(gB))
            tBsB.append(thr_copy_B.partition_D(sB[None, None, p, None]))
        mcA = cute.make_identity_tensor((mA.shape[0], mA.shape[1]))
        cA = cute.local_tile(mcA, tiler=(bm, bk), coord=(bidx, None))
        tAcA = thr_copy_A.partition_S(cA)
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAsA[0].shape[0][1], cute.size(tAsA[0], mode=[1]), cute.size(tAsA[0], mode=[2])),
                stride=(cute.size(tAsA[0], mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in cutlass.range_constexpr(tApA.shape[0]):
            for m in cutlass.range_constexpr(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], m_total)
        for st in cutlass.range_constexpr(S - 1):
            if st < k_tiles:
                for p in cutlass.range_constexpr(2):
                    cute.copy(
                        tiled_copy_A,
                        tAgA[p][None, None, None, st],
                        tAsA[p][None, None, None, st],
                        pred=tApA,
                    )
                    cute.copy(
                        tiled_copy_B, tBgB[p][None, None, None, st], tBsB[p][None, None, None, st]
                    )
            cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        mRs: cute.Tensor,
        mCs: cute.Tensor,
        mU: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.stages
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        tidx, _, _ = cute.arch.thread_idx()
        smem = utils.SmemAllocator()
        sbase = smem.allocate_tensor(cutlass.Float16, cute.make_layout(self.smem_elems()), 16)
        thr_mma = tiled_mma.get_slice(tidx)
        m_total = mA.shape[0]
        gx = (m_total + bm - 1) // bm
        gy = mC.shape[1] // bn
        total = gx * gy
        sA = cute.make_tensor(sbase.iterator, sA_layout)
        sB = cute.make_tensor(sbase.iterator + cute.cosize(sA_layout), sB_layout)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)

        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16),
            tiled_mma,
        )
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), cutlass.Float16),
            tiled_mma,
        )
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        tCsA = thr_s2r_A.partition_S(sA)
        tCsB = thr_s2r_B.partition_S(sB)
        tCsA_m = thr_mma.partition_A(sA[None, None, 0, 0])
        tCsB_m = thr_mma.partition_B(sB[None, None, 0, 0])
        rAh = tiled_mma.make_fragment_A(tCsA_m)
        rAl = tiled_mma.make_fragment_A(tCsA_m)
        rBh = tiled_mma.make_fragment_B(tCsB_m)
        rBl = tiled_mma.make_fragment_B(tCsB_m)
        rAh_v = thr_s2r_A.retile(rAh)
        rAl_v = thr_s2r_A.retile(rAl)
        rBh_v = thr_s2r_B.retile(rBh)
        rBl_v = thr_s2r_B.retile(rBl)
        gC0 = cute.local_tile(mC, tiler=(bm, bn), coord=(0, 0))
        tCgC0 = thr_mma.partition_C(gC0)
        acc = tiled_mma.make_fragment_C(tCgC0)
        part = tiled_mma.make_fragment_C(tCgC0)
        k_block_max = cute.size(rAh, mode=[2])
        tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
        tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))
        tmpH = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float16)
        tmpHU = cute.make_tensor(cute.recast_ptr(tmpH.iterator, dtype=Uint32), cute.make_layout(2))

        self._prologue(mA, mB, sA, sB, bid, gy, k_tiles, tiled_copy_A, tiled_copy_B)
        for tile in cutlass.range(bid, total, nblk):
            bidx = tile // gy
            bidy = tile - bidx * gy
            tAgA = []
            tAsA = []
            tBgB = []
            tBsB = []
            for p in cutlass.range_constexpr(2):
                gA = cute.local_tile(mA[None, None, p], tiler=(bm, bk), coord=(bidx, None))
                gB = cute.local_tile(mB[None, None, p], tiler=(bn, bk), coord=(bidy, None))
                tAgA.append(thr_copy_A.partition_S(gA))
                tAsA.append(thr_copy_A.partition_D(sA[None, None, p, None]))
                tBgB.append(thr_copy_B.partition_S(gB))
                tBsB.append(thr_copy_B.partition_D(sB[None, None, p, None]))
            mcA = cute.make_identity_tensor((mA.shape[0], mA.shape[1]))
            cA = cute.local_tile(mcA, tiler=(bm, bk), coord=(bidx, None))
            tAcA = thr_copy_A.partition_S(cA)
            tApA = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        tAsA[0].shape[0][1],
                        cute.size(tAsA[0], mode=[1]),
                        cute.size(tAsA[0], mode=[2]),
                    ),
                    stride=(cute.size(tAsA[0], mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for rest_v in cutlass.range_constexpr(tApA.shape[0]):
                for m in cutlass.range_constexpr(tApA.shape[1]):
                    tApA[rest_v, m, 0] = cute.elem_less(tAcA[(0, rest_v), m, 0, 0][0], m_total)
            acc.fill(0.0)
            if const_expr(not self.pipe):
                for kt in cutlass.range(k_tiles):
                    cute.arch.cp_async_wait_group(S - 2)
                    cute.arch.barrier()
                    stage = kt % S
                    nk = kt + S - 1
                    if nk < k_tiles:
                        ws = nk % S
                        for p in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_A,
                                tAgA[p][None, None, None, nk],
                                tAsA[p][None, None, None, ws],
                                pred=tApA,
                            )
                            cute.copy(
                                tiled_copy_B,
                                tBgB[p][None, None, None, nk],
                                tBsB[p][None, None, None, ws],
                            )
                    cute.arch.cp_async_commit_group()
                    part.fill(0.0)
                    for kb in cutlass.range_constexpr(k_block_max):
                        cute.copy(s2r_A, tCsA[None, None, kb, 0, stage], rAh_v[None, None, kb])
                        cute.copy(s2r_A, tCsA[None, None, kb, 1, stage], rAl_v[None, None, kb])
                        cute.copy(s2r_B, tCsB[None, None, kb, 0, stage], rBh_v[None, None, kb])
                        cute.copy(s2r_B, tCsB[None, None, kb, 1, stage], rBl_v[None, None, kb])
                        cute.gemm(tiled_mma, part, rAh[None, None, kb], rBl[None, None, kb], part)
                        cute.gemm(tiled_mma, part, rAl[None, None, kb], rBh[None, None, kb], part)
                        cute.gemm(tiled_mma, part, rAh[None, None, kb], rBh[None, None, kb], part)
                    acc.store(acc.load() + part.load())
            if const_expr(self.pipe):
                cute.arch.cp_async_wait_group(S - 2)
                cute.arch.barrier()
                cute.copy(s2r_A, tCsA[None, None, 0, 0, 0], rAh_v[None, None, 0])
                cute.copy(s2r_A, tCsA[None, None, 0, 1, 0], rAl_v[None, None, 0])
                cute.copy(s2r_B, tCsB[None, None, 0, 0, 0], rBh_v[None, None, 0])
                cute.copy(s2r_B, tCsB[None, None, 0, 1, 0], rBl_v[None, None, 0])
                for kt in cutlass.range(k_tiles):
                    stage = kt % S
                    nstage = (kt + 1) % S
                    part.fill(0.0)
                    for kb in cutlass.range_constexpr(k_block_max):
                        if const_expr(kb == k_block_max - 1):
                            cute.arch.cp_async_wait_group(S - 2)
                            cute.arch.barrier()
                            cute.copy(s2r_A, tCsA[None, None, 0, 0, nstage], rAh_v[None, None, 0])
                            cute.copy(s2r_A, tCsA[None, None, 0, 1, nstage], rAl_v[None, None, 0])
                            cute.copy(s2r_B, tCsB[None, None, 0, 0, nstage], rBh_v[None, None, 0])
                            cute.copy(s2r_B, tCsB[None, None, 0, 1, nstage], rBl_v[None, None, 0])
                        else:
                            cute.copy(
                                s2r_A, tCsA[None, None, kb + 1, 0, stage], rAh_v[None, None, kb + 1]
                            )
                            cute.copy(
                                s2r_A, tCsA[None, None, kb + 1, 1, stage], rAl_v[None, None, kb + 1]
                            )
                            cute.copy(
                                s2r_B, tCsB[None, None, kb + 1, 0, stage], rBh_v[None, None, kb + 1]
                            )
                            cute.copy(
                                s2r_B, tCsB[None, None, kb + 1, 1, stage], rBl_v[None, None, kb + 1]
                            )
                        if const_expr(kb == 0):
                            nk = kt + S - 1
                            if nk < k_tiles:
                                ws = nk % S
                                for p in cutlass.range_constexpr(2):
                                    cute.copy(
                                        tiled_copy_A,
                                        tAgA[p][None, None, None, nk],
                                        tAsA[p][None, None, None, ws],
                                        pred=tApA,
                                    )
                                    cute.copy(
                                        tiled_copy_B,
                                        tBgB[p][None, None, None, nk],
                                        tBsB[p][None, None, None, ws],
                                    )
                            cute.arch.cp_async_commit_group()
                        cute.gemm(tiled_mma, part, rAh[None, None, kb], rBl[None, None, kb], part)
                        cute.gemm(tiled_mma, part, rAl[None, None, kb], rBh[None, None, kb], part)
                        cute.gemm(tiled_mma, part, rAh[None, None, kb], rBh[None, None, kb], part)
                    acc.store(acc.load() + part.load())
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            tn = tile + nblk
            if tn < total:
                self._prologue(mA, mB, sA, sB, tn, gy, k_tiles, tiled_copy_A, tiled_copy_B)
            gC = cute.local_tile(mC, tiler=(bm, bn), coord=(bidx, bidy))
            tCgC = thr_mma.partition_C(gC)
            mcC = cute.make_identity_tensor(mC.shape)
            cC = cute.local_tile(mcC, tiler=(bm, bn), coord=(bidx, bidy))
            tCcC = thr_mma.partition_C(cC)
            _epilogue_h(
                acc,
                tCcC,
                tCgC,
                mC,
                mP,
                mAux,
                mRow,
                mRs,
                mCs,
                mU,
                m_total,
                tmpU,
                tmpF,
                tmpH,
                tmpHU,
                self.epi,
                self.pout,
            )
        cute.arch.cp_async_wait_group(0)


class PGemm:
    """C (M, N) = A (M, K) @ B (K, N), B given as the (N, K) view (N contiguous); fp32 in / fp32 out on the tensor cores in gemm_core's six_term mode."""

    def __init__(self, bm, bn, wm, wn, epi, batched, split, pout=False, bk=32):
        self.bm, self.bn, self.bk = bm, bn, bk
        self.wm, self.wn = wm, wn
        self.threads = wm * wn * 32
        self.epi = epi
        self.batched = batched
        self.split = split
        self.pout = pout
        self.lda_s = self.bk + 8
        self.ldb_s = bn + 8

    def smem_elems(self):
        """bf16 elements of the double-buffered A / B planes."""
        return (self.bm * self.lda_s + self.bk * self.ldb_s) * 3 * 2

    def prep(self, mA, mC):
        """Static copy / MMA objects, smem layouts and the grid of this GEMM."""
        bm, bn, bk, T = self.bm, self.bn, self.bk, self.threads
        atom_g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        ka4 = bk // 4
        tA = cute.make_layout((T // ka4, ka4), stride=(ka4, 1))
        vA = cute.make_layout((1, 4))
        nb4 = bn // 4
        tB = cute.make_layout((nb4, T // nb4), stride=(1, nb4))
        vB = cute.make_layout((4, 1))
        tiled_g2r_A = cute.make_tiled_copy_tv(atom_g, tA, vA)
        tiled_g2r_B = cute.make_tiled_copy_tv(atom_g, tB, vB)
        pa = bm * self.lda_s
        pb = bk * self.ldb_s
        sA_layout = cute.make_layout((bm, bk, 3, 2), stride=(self.lda_s, 1, pa, 3 * pa))
        sB_layout = cute.make_layout((bn, bk, 3, 2), stride=(1, self.ldb_s, pb, 3 * pb))
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        gx = (mA.shape[0] + bm - 1) // bm
        if self.batched:
            gy = NB // bn
            gz = 8 * self.split
        else:
            gy = mC.shape[1] // bn
            gz = self.split
        return sA_layout, sB_layout, tiled_g2r_A, tiled_g2r_B, tiled_mma, gx, gy, gz

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        stream: cuda.CUstream,
    ):
        sA_layout, sB_layout, tiled_g2r_A, tiled_g2r_B, tiled_mma, gx, gy, gz = self.prep(mA, mC)
        self.kernel(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_g2r_A,
            tiled_g2r_B,
            tiled_mma,
        ).launch(grid=[gx, gy, gz], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_g2r_A: cute.TiledCopy,
        tiled_g2r_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        sbase = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(self.smem_elems()), 16)
        self.body(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_g2r_A,
            tiled_g2r_B,
            tiled_mma,
            bidx,
            bidy,
            bidz,
            sbase,
        )

    @cute.jit
    def body(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_g2r_A: cute.TiledCopy,
        tiled_g2r_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        bidx: Int32,
        bidy: Int32,
        bidz: Int32,
        sbase: cute.Tensor,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        tidx, _, _ = cute.arch.thread_idx()
        thr_mma = tiled_mma.get_slice(tidx)
        kta0 = Int32(0)
        ktb0 = Int32(0)
        ncol_tile = bidy
        mBv = mB
        if const_expr(self.batched):
            bz = bidz // self.split
            sp = bidz - bz * self.split
            kta0 = bz * (HD // bk) + sp * k_tiles
            ktb0 = sp * k_tiles
            ncol_tile = bz * (NB // bn) + bidy
            widx = (bz // 4) * 2 + ((bz % 4) + 3) // 4
            mBv = mB[None, None, widx]
        else:
            kta0 = bidz * k_tiles
            ktb0 = bidz * k_tiles
        gA = cute.local_tile(mA, tiler=(bm, bk), coord=(bidx, None))
        gB = cute.local_tile(mBv, tiler=(bn, bk), coord=(bidy, None))
        gC = cute.local_tile(mC, tiler=(bm, bn), coord=(bidx, ncol_tile))

        sA = cute.make_tensor(sbase.iterator, sA_layout)
        sB = cute.make_tensor(sbase.iterator + cute.cosize(sA_layout), sB_layout)
        sAu = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=Uint32),
            cute.make_layout(cute.cosize(sA_layout) // 2),
        )
        sBu = cute.make_tensor(
            cute.recast_ptr(sB.iterator, dtype=Uint32),
            cute.make_layout(cute.cosize(sB_layout) // 2),
        )
        pwa = (bm * self.lda_s) // 2
        pwb = (bk * self.ldb_s) // 2

        thr_g2r_A = tiled_g2r_A.get_slice(tidx)
        thr_g2r_B = tiled_g2r_B.get_slice(tidx)
        tAgA = thr_g2r_A.partition_S(gA)
        tBgB = thr_g2r_B.partition_S(gB)
        rA0 = cute.make_fragment_like(tAgA[None, None, None, 0])
        rB0 = cute.make_fragment_like(tBgB[None, None, None, 0])
        rA1 = cute.make_fragment_like(tAgA[None, None, None, 0])
        rB1 = cute.make_fragment_like(tBgB[None, None, None, 0])
        nrA = cute.size(rA0)
        nrB = cute.size(rB0)
        rAf = [cute.make_tensor(t.iterator, cute.make_layout(nrA)) for t in (rA0, rA1)]
        rAu = [
            cute.make_tensor(cute.recast_ptr(t.iterator, dtype=Uint32), cute.make_layout(nrA))
            for t in (rA0, rA1)
        ]
        rBf = [cute.make_tensor(t.iterator, cute.make_layout(nrB)) for t in (rB0, rB1)]
        rBu = [
            cute.make_tensor(cute.recast_ptr(t.iterator, dtype=Uint32), cute.make_layout(nrB))
            for t in (rB0, rB1)
        ]
        rAs = [rA0, rA1]
        rBs = [rB0, rB1]
        tAcA = thr_g2r_A.partition_S(cute.make_identity_tensor((bm, bk)))
        tBcB = thr_g2r_B.partition_S(cute.make_identity_tensor((bn, bk)))
        m_total = mA.shape[0]
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in cutlass.range_constexpr(tApA.shape[0]):
            for m in cutlass.range_constexpr(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(bidx * bm + tAcA[(0, rest_v), m, 0][0], m_total)
        tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
        tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))

        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16),
            tiled_mma,
        )
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), cutlass.BFloat16),
            tiled_mma,
        )
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        tCsA = thr_s2r_A.partition_S(sA)
        tCsB = thr_s2r_B.partition_S(sB)
        tCsA_m = thr_mma.partition_A(sA[None, None, 0, 0])
        tCsB_m = thr_mma.partition_B(sB[None, None, 0, 0])
        rAh = tiled_mma.make_fragment_A(tCsA_m)
        rAm = tiled_mma.make_fragment_A(tCsA_m)
        rAl = tiled_mma.make_fragment_A(tCsA_m)
        rBh = tiled_mma.make_fragment_B(tCsB_m)
        rBm = tiled_mma.make_fragment_B(tCsB_m)
        rBl = tiled_mma.make_fragment_B(tCsB_m)
        rAh_v = thr_s2r_A.retile(rAh)
        rAm_v = thr_s2r_A.retile(rAm)
        rAl_v = thr_s2r_A.retile(rAl)
        rBh_v = thr_s2r_B.retile(rBh)
        rBm_v = thr_s2r_B.retile(rBm)
        rBl_v = thr_s2r_B.retile(rBl)
        tCgC = thr_mma.partition_C(gC)
        acc = tiled_mma.make_fragment_C(tCgC)
        part = tiled_mma.make_fragment_C(tCgC)
        acc.fill(0.0)
        k_block_max = cute.size(rAh, mode=[2])

        rA0.fill(0.0)
        rA1.fill(0.0)
        cute.copy(tiled_g2r_A, tAgA[None, None, None, kta0], rA0, pred=tApA)
        cute.copy(tiled_g2r_B, tBgB[None, None, None, ktb0], rB0)
        cute.copy(tiled_g2r_A, tAgA[None, None, None, kta0 + 1], rA1, pred=tApA)
        cute.copy(tiled_g2r_B, tBgB[None, None, None, ktb0 + 1], rB1)
        for kp in cutlass.range(0, k_tiles, 2):
            for st in cutlass.range_constexpr(2):
                kt = kp + st
                for i in cutlass.range_constexpr(nrA // 4):
                    crd = tAcA[i * 4]
                    w0 = st * 3 * pwa + (crd[0] * self.lda_s + crd[1]) // 2
                    _split4_store(rAf[st], rAu[st], i * 4, tmpU, tmpF, sAu, w0, pwa)
                for i in cutlass.range_constexpr(nrB // 4):
                    crd = tBcB[i * 4]
                    w0 = st * 3 * pwb + (crd[1] * self.ldb_s + crd[0]) // 2
                    _split4_store(rBf[st], rBu[st], i * 4, tmpU, tmpF, sBu, w0, pwb)
                if kt + 2 < k_tiles:
                    cute.copy(
                        tiled_g2r_A, tAgA[None, None, None, kta0 + kt + 2], rAs[st], pred=tApA
                    )
                    cute.copy(tiled_g2r_B, tBgB[None, None, None, ktb0 + kt + 2], rBs[st])
                cute.arch.barrier()
                part.fill(0.0)
                for kb in cutlass.range_constexpr(k_block_max):
                    cute.copy(s2r_A, tCsA[None, None, kb, 0, st], rAh_v[None, None, kb])
                    cute.copy(s2r_A, tCsA[None, None, kb, 1, st], rAm_v[None, None, kb])
                    cute.copy(s2r_A, tCsA[None, None, kb, 2, st], rAl_v[None, None, kb])
                    cute.copy(s2r_B, tCsB[None, None, kb, 0, st], rBh_v[None, None, kb])
                    cute.copy(s2r_B, tCsB[None, None, kb, 1, st], rBm_v[None, None, kb])
                    cute.copy(s2r_B, tCsB[None, None, kb, 2, st], rBl_v[None, None, kb])
                    cute.gemm(tiled_mma, part, rAm[None, None, kb], rBm[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBl[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAl[None, None, kb], rBh[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBm[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAm[None, None, kb], rBh[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBh[None, None, kb], part)
                acc.store(acc.load() + part.load())

        mcC = cute.make_identity_tensor(mC.shape)
        cC = cute.local_tile(mcC, tiler=(bm, bn), coord=(bidx, ncol_tile))
        tCcC = thr_mma.partition_C(cC)
        _epilogue(
            acc,
            tCcC,
            tCgC,
            mC,
            mP,
            mAux,
            mRow,
            m_total,
            tmpU,
            tmpF,
            self.epi,
            self.split,
            self.pout,
        )


_R16 = 0x1000
_M16 = 0xFFFFE000


def _hsplit_store(rf, base, sc, tmpU, tmpF, tmpH, tmpHU, su, w0, pstride):
    """Scale the 4 consecutive fp32 values rf[base .. base + 3] by the exact powers of two sc[0 .. 3] and split each scaled value xs into fp16 hi = xs rounded to 11 significant bits and lo = rn16(xs - hi) (exact fp32 residual); store them as 2 packed f16x2 words per plane at word offset w0 of ``su`` (planes ``pstride`` words apart)."""
    for e in range(4):
        xs = rf[base + e] * sc[e]
        tmpF[0] = xs
        tmpU[1] = (tmpU[0] + Uint32(_R16)) & Uint32(_M16)
        hf = tmpF[1]
        tmpH[e] = cutlass.Float16(hf)
        tmpH[4 + e] = cutlass.Float16(xs - hf)
    su[w0] = tmpHU[0]
    su[w0 + 1] = tmpHU[1]
    su[w0 + pstride] = tmpHU[2]
    su[w0 + pstride + 1] = tmpHU[3]


class SGemm:
    """C (M, N) = A (M, K) @ B (K, N), B given as the (N, K) view (N contiguous); fp32 in / fp32 out on the fp16 tensor cores."""

    def __init__(self, bm, bn, wm, wn, epi, batched, split, pout=False, bk=32):
        assert not pout  # noqa: S101
        self.bm, self.bn, self.bk = bm, bn, bk
        self.wm, self.wn = wm, wn
        self.threads = wm * wn * 32
        self.epi = epi
        self.batched = batched
        self.split = split
        self.pout = False
        self.lda_s = self.bk + 8
        self.ldb_s = bn + 8
        if not (self.threads % (bn // 4) == 0 and bk % (self.threads // (bn // 4)) == 0):
            raise AssertionError

    def plane_elems(self):
        """fp16 elements of the double-buffered hi / lo A / B planes."""
        return (self.bm * self.lda_s + self.bk * self.ldb_s) * 2 * 2

    def smem_elems(self):
        """16-bit elements: the planes, then the fp32 inverse scales (2 stages x (bm + bn))."""
        return self.plane_elems() + 2 * 2 * (self.bm + self.bn)

    def prep(self, mA, mC):
        bm, bn, bk, T = self.bm, self.bn, self.bk, self.threads
        atom_g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        ka4 = bk // 4
        tA = cute.make_layout((T // ka4, ka4), stride=(ka4, 1))
        vA = cute.make_layout((1, 4))
        nb4 = bn // 4
        ktb = T // nb4
        tB = cute.make_layout((nb4, ktb), stride=(ktb, 1))
        vB = cute.make_layout((4, 1))
        tiled_g2r_A = cute.make_tiled_copy_tv(atom_g, tA, vA)
        tiled_g2r_B = cute.make_tiled_copy_tv(atom_g, tB, vB)
        pa = bm * self.lda_s
        pb = bk * self.ldb_s
        sA_layout = cute.make_layout((bm, bk, 2, 2), stride=(self.lda_s, 1, pa, 2 * pa))
        sB_layout = cute.make_layout((bn, bk, 2, 2), stride=(1, self.ldb_s, pb, 2 * pb))
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        gx = (mA.shape[0] + bm - 1) // bm
        if self.batched:
            gy = NB // bn
            gz = 8 * self.split
        else:
            gy = mC.shape[1] // bn
            gz = self.split
        return sA_layout, sB_layout, tiled_g2r_A, tiled_g2r_B, tiled_mma, gx, gy, gz

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        stream: cuda.CUstream,
    ):
        sA_layout, sB_layout, tiled_g2r_A, tiled_g2r_B, tiled_mma, gx, gy, gz = self.prep(mA, mC)
        self.kernel(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_g2r_A,
            tiled_g2r_B,
            tiled_mma,
        ).launch(
            grid=[gx, gy, gz],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=SG_MIN_BLOCKS,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_g2r_A: cute.TiledCopy,
        tiled_g2r_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        sbase = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(self.smem_elems()), 16)
        self.body(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_g2r_A,
            tiled_g2r_B,
            tiled_mma,
            bidx,
            bidy,
            bidz,
            sbase,
        )

    @cute.jit
    def body(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_g2r_A: cute.TiledCopy,
        tiled_g2r_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        bidx: Int32,
        bidy: Int32,
        bidz: Int32,
        sbase: cute.Tensor,
    ):
        bm, bn, bk = self.bm, self.bn, self.bk
        ka4 = bk // 4
        ktb = self.threads // (bn // 4)
        tidx, _, _ = cute.arch.thread_idx()
        thr_mma = tiled_mma.get_slice(tidx)
        kta0 = Int32(0)
        ktb0 = Int32(0)
        ncol_tile = bidy
        mBv = mB
        if const_expr(self.batched):
            bz = bidz // self.split
            sp = bidz - bz * self.split
            kta0 = bz * (HD // bk) + sp * k_tiles
            ktb0 = sp * k_tiles
            ncol_tile = bz * (NB // bn) + bidy
            widx = (bz // 4) * 2 + ((bz % 4) + 3) // 4
            mBv = mB[None, None, widx]
        else:
            kta0 = bidz * k_tiles
            ktb0 = bidz * k_tiles
        gA = cute.local_tile(mA, tiler=(bm, bk), coord=(bidx, None))
        gB = cute.local_tile(mBv, tiler=(bn, bk), coord=(bidy, None))
        gC = cute.local_tile(mC, tiler=(bm, bn), coord=(bidx, ncol_tile))

        s16 = cute.recast_ptr(sbase.iterator, dtype=cutlass.Float16)
        sA = cute.make_tensor(s16, sA_layout)
        sB = cute.make_tensor(s16 + cute.cosize(sA_layout), sB_layout)
        sAu = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=Uint32),
            cute.make_layout(cute.cosize(sA_layout) // 2),
        )
        sBu = cute.make_tensor(
            cute.recast_ptr(sB.iterator, dtype=Uint32),
            cute.make_layout(cute.cosize(sB_layout) // 2),
        )
        sS = cute.make_tensor(
            cute.recast_ptr(sbase.iterator + self.plane_elems(), dtype=Float32),
            cute.make_layout((bm + bn, 2), stride=(1, bm + bn)),
        )
        pwa = (bm * self.lda_s) // 2
        pwb = (bk * self.ldb_s) // 2

        thr_g2r_A = tiled_g2r_A.get_slice(tidx)
        thr_g2r_B = tiled_g2r_B.get_slice(tidx)
        tAgA = thr_g2r_A.partition_S(gA)
        tBgB = thr_g2r_B.partition_S(gB)
        rA0 = cute.make_fragment_like(tAgA[None, None, None, 0])
        rB0 = cute.make_fragment_like(tBgB[None, None, None, 0])
        rA1 = cute.make_fragment_like(tAgA[None, None, None, 0])
        rB1 = cute.make_fragment_like(tBgB[None, None, None, 0])
        nrA = cute.size(rA0)
        nrB = cute.size(rB0)
        rAf = [cute.make_tensor(t.iterator, cute.make_layout(nrA)) for t in (rA0, rA1)]
        rBf = [cute.make_tensor(t.iterator, cute.make_layout(nrB)) for t in (rB0, rB1)]
        rAs = [rA0, rA1]
        rBs = [rB0, rB1]
        tAcA = thr_g2r_A.partition_S(cute.make_identity_tensor((bm, bk)))
        tBcB = thr_g2r_B.partition_S(cute.make_identity_tensor((bn, bk)))
        m_total = mA.shape[0]
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in cutlass.range_constexpr(tApA.shape[0]):
            for m in cutlass.range_constexpr(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(bidx * bm + tAcA[(0, rest_v), m, 0][0], m_total)
        tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
        tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))
        tmpH = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float16)
        tmpHU = cute.make_tensor(cute.recast_ptr(tmpH.iterator, dtype=Uint32), cute.make_layout(4))

        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16),
            tiled_mma,
        )
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), cutlass.Float16),
            tiled_mma,
        )
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        tCsA = thr_s2r_A.partition_S(sA)
        tCsB = thr_s2r_B.partition_S(sB)
        tCsA_m = thr_mma.partition_A(sA[None, None, 0, 0])
        tCsB_m = thr_mma.partition_B(sB[None, None, 0, 0])
        rAh = tiled_mma.make_fragment_A(tCsA_m)
        rAl = tiled_mma.make_fragment_A(tCsA_m)
        rBh = tiled_mma.make_fragment_B(tCsB_m)
        rBl = tiled_mma.make_fragment_B(tCsB_m)
        rAh_v = thr_s2r_A.retile(rAh)
        rAl_v = thr_s2r_A.retile(rAl)
        rBh_v = thr_s2r_B.retile(rBh)
        rBl_v = thr_s2r_B.retile(rBl)
        tCgC = thr_mma.partition_C(gC)
        acc = tiled_mma.make_fragment_C(tCgC)
        part = tiled_mma.make_fragment_C(tCgC)
        acc.fill(0.0)
        nva = cute.size(acc, mode=[0])
        nmi = cute.size(acc, mode=[1])
        nni = cute.size(acc, mode=[2])
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((bm, bn)))
        k_block_max = cute.size(rAh, mode=[2])
        nsb = nrB // 4

        rA0.fill(0.0)
        rA1.fill(0.0)
        cute.copy(tiled_g2r_A, tAgA[None, None, None, kta0], rA0, pred=tApA)
        cute.copy(tiled_g2r_B, tBgB[None, None, None, ktb0], rB0)
        cute.copy(tiled_g2r_A, tAgA[None, None, None, kta0 + 1], rA1, pred=tApA)
        cute.copy(tiled_g2r_B, tBgB[None, None, None, ktb0 + 1], rB1)
        for kp in cutlass.range(0, k_tiles, 2):
            for st in cutlass.range_constexpr(2):
                kt = kp + st
                for i in cutlass.range_constexpr(nrA // 4):
                    mx = Float32(0.0)
                    for e in cutlass.range_constexpr(4):
                        a = rAf[st][i * 4 + e]
                        mx = cute.arch.fmax(mx, cute.arch.fmax(a, -a))
                    mx = cute.arch.warp_reduction_max(mx, threads_in_group=ka4)
                    sa, ia = _p2scale(mx, tmpU, tmpF)
                    crd = tAcA[i * 4]
                    w0 = st * 2 * pwa + (crd[0] * self.lda_s + crd[1]) // 2
                    _hsplit_store(
                        rAf[st], i * 4, (sa, sa, sa, sa), tmpU, tmpF, tmpH, tmpHU, sAu, w0, pwa
                    )
                    if crd[1] == 0:
                        sS[crd[0], st] = ia
                sbs = []
                ibs = []
                for v in cutlass.range_constexpr(4):
                    mx = Float32(0.0)
                    for j in cutlass.range_constexpr(nsb):
                        b = rBf[st][j * 4 + v]
                        mx = cute.arch.fmax(mx, cute.arch.fmax(b, -b))
                    mx = cute.arch.warp_reduction_max(mx, threads_in_group=ktb)
                    sb, ib = _p2scale(mx, tmpU, tmpF)
                    sbs.append(sb)
                    ibs.append(ib)
                for j in cutlass.range_constexpr(nsb):
                    crd = tBcB[j * 4]
                    w0 = st * 2 * pwb + (crd[1] * self.ldb_s + crd[0]) // 2
                    _hsplit_store(rBf[st], j * 4, sbs, tmpU, tmpF, tmpH, tmpHU, sBu, w0, pwb)
                crb = tBcB[0]
                if crb[1] == 0:
                    for v in cutlass.range_constexpr(4):
                        sS[bm + crb[0] + v, st] = ibs[v]
                if kt + 2 < k_tiles:
                    cute.copy(
                        tiled_g2r_A, tAgA[None, None, None, kta0 + kt + 2], rAs[st], pred=tApA
                    )
                    cute.copy(tiled_g2r_B, tBgB[None, None, None, ktb0 + kt + 2], rBs[st])
                cute.arch.barrier()
                part.fill(0.0)
                for kb in cutlass.range_constexpr(k_block_max):
                    cute.copy(s2r_A, tCsA[None, None, kb, 0, st], rAh_v[None, None, kb])
                    cute.copy(s2r_A, tCsA[None, None, kb, 1, st], rAl_v[None, None, kb])
                    cute.copy(s2r_B, tCsB[None, None, kb, 0, st], rBh_v[None, None, kb])
                    cute.copy(s2r_B, tCsB[None, None, kb, 1, st], rBl_v[None, None, kb])
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBl[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAl[None, None, kb], rBh[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBh[None, None, kb], part)
                rsc = []
                csc = []
                for v in cutlass.range_constexpr(nva):
                    for mi in cutlass.range_constexpr(nmi):
                        rsc.append(sS[tCcL[v, mi, 0][0], st])  # noqa: PERF401
                    for ni in cutlass.range_constexpr(nni):
                        csc.append(sS[bm + tCcL[v, 0, ni][1], st])  # noqa: PERF401
                for v in cutlass.range_constexpr(nva):
                    for mi in cutlass.range_constexpr(nmi):
                        for ni in cutlass.range_constexpr(nni):
                            acc[v, mi, ni] = (
                                part[v, mi, ni] * (rsc[v * nmi + mi] * csc[v * nni + ni])
                                + acc[v, mi, ni]
                            )

        mcC = cute.make_identity_tensor(mC.shape)
        cC = cute.local_tile(mcC, tiler=(bm, bn), coord=(bidx, ncol_tile))
        tCcC = thr_mma.partition_C(cC)
        _epilogue(
            acc,
            tCcC,
            tCgC,
            mC,
            mP,
            mAux,
            mRow,
            m_total,
            tmpU,
            tmpF,
            self.epi,
            self.split,
            self.pout,
        )


class TGemm:
    """C (M, N) = A (M, K) @ B (K, N), B given as the (N, K) view (N contiguous); fp32 in / fp32 out on the tensor cores in 3xTF32 mode: the fp32 tiles stream into shared memory unchanged (cp.async multistage pipeline); every warp loads its fragments as fp32 and splits each value in registers into tf32 hi (rounded to 11 significant bits on the bit pattern) + lo (the exact fp32 residual, read by the tensor core as tf32) -- both pieces keep fp32's exponent range, so no scaling is involved -- and issues the three products (hl, lh, hh) per k8 into a partial fp32 accumulator promoted into the fp32 accumulator every 2 k-tiles (64 k)."""

    def __init__(self, bm, bn, wm, wn, epi, batched, split, pout=False, bk=32, stages=3):
        if not (not pout and bk == 32):
            raise AssertionError
        self.bm, self.bn, self.bk = bm, bn, bk
        self.wm, self.wn = wm, wn
        self.threads = wm * wn * 32
        self.stages = stages
        self.epi = epi
        self.batched = batched
        self.split = split
        self.pout = False
        self.lda_s = bk + 4
        self.ldb_s = bn + 8

    def smem_elems(self):
        """16-bit elements of the fp32 multistage A / B tiles."""
        return (self.bm * self.lda_s + self.bk * self.ldb_s) * self.stages * 2

    def prep(self, mA, mC):
        bm, bn, bk, T, S = self.bm, self.bn, self.bk, self.threads, self.stages
        atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=128)
        ka4 = bk // 4
        tA = cute.make_layout((T // ka4, ka4), stride=(ka4, 1))
        vA = cute.make_layout((1, 4))
        nb4 = bn // 4
        tB = cute.make_layout((nb4, T // nb4), stride=(1, nb4))
        vB = cute.make_layout((4, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(atom, tA, vA)
        tiled_copy_B = cute.make_tiled_copy_tv(atom, tB, vB)
        pa = bm * self.lda_s
        pb = bk * self.ldb_s
        sA_layout = cute.make_layout((bm, bk, S), stride=(self.lda_s, 1, pa))
        sB_layout = cute.make_layout((bn, bk, S), stride=(1, self.ldb_s, pb))
        op = cute.nvgpu.warp.MmaTF32Op((16, 8, 8))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 8),
        )
        gx = (mA.shape[0] + bm - 1) // bm
        if self.batched:
            gy = NB // bn
            gz = 8 * self.split
        else:
            gy = mC.shape[1] // bn
            gz = self.split
        return sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma, gx, gy, gz

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        stream: cuda.CUstream,
    ):
        sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma, gx, gy, gz = self.prep(mA, mC)
        self.kernel(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
        ).launch(
            grid=[gx, gy, gz],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=TG_MIN_BLOCKS,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        sbase = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(self.smem_elems()), 16)
        self.body(
            mA,
            mB,
            mC,
            mP,
            mAux,
            mRow,
            k_tiles,
            sA_layout,
            sB_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_mma,
            bidx,
            bidy,
            bidz,
            sbase,
        )

    @cute.jit
    def body(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mP: cute.Tensor,
        mAux: cute.Tensor,
        mRow: cute.Tensor,
        k_tiles: Int32,
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        bidx: Int32,
        bidy: Int32,
        bidz: Int32,
        sbase: cute.Tensor,
    ):
        bm, bn, bk, S = self.bm, self.bn, self.bk, self.stages
        tidx, _, _ = cute.arch.thread_idx()
        thr_mma = tiled_mma.get_slice(tidx)
        kta0 = Int32(0)
        ktb0 = Int32(0)
        ncol_tile = bidy
        mBv = mB
        if const_expr(self.batched):
            bz = bidz // self.split
            sp = bidz - bz * self.split
            kta0 = bz * (HD // bk) + sp * k_tiles
            ktb0 = sp * k_tiles
            ncol_tile = bz * (NB // bn) + bidy
            widx = (bz // 4) * 2 + ((bz % 4) + 3) // 4
            mBv = mB[None, None, widx]
        else:
            kta0 = bidz * k_tiles
            ktb0 = bidz * k_tiles
        gA = cute.local_tile(mA, tiler=(bm, bk), coord=(bidx, None))
        gB = cute.local_tile(mBv, tiler=(bn, bk), coord=(bidy, None))
        gC = cute.local_tile(mC, tiler=(bm, bn), coord=(bidx, ncol_tile))

        s32 = cute.recast_ptr(sbase.iterator, dtype=Float32)
        sA = cute.make_tensor(s32, sA_layout)
        sB = cute.make_tensor(s32 + cute.cosize(sA_layout), sB_layout)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)
        tAcA = thr_copy_A.partition_S(cute.make_identity_tensor((bm, bk)))
        m_total = mA.shape[0]
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            cutlass.Boolean,
        )
        for rest_v in cutlass.range_constexpr(tApA.shape[0]):
            for m in cutlass.range_constexpr(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(bidx * bm + tAcA[(0, rest_v), m, 0][0], m_total)
        tmpU = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
        tmpF = cute.make_tensor(cute.recast_ptr(tmpU.iterator, dtype=Float32), cute.make_layout(4))

        tCsA_m = thr_mma.partition_A(sA[None, None, 0])
        tCsB_m = thr_mma.partition_B(sB[None, None, 0])
        rAh = tiled_mma.make_fragment_A(tCsA_m)
        rAl = tiled_mma.make_fragment_A(tCsA_m)
        rBh = tiled_mma.make_fragment_B(tCsB_m)
        rBl = tiled_mma.make_fragment_B(tCsB_m)
        rAhF = cute.make_tensor(cute.recast_ptr(rAh.iterator, dtype=Float32), rAh.layout)
        rAhU = cute.make_tensor(cute.recast_ptr(rAh.iterator, dtype=Uint32), rAh.layout)
        rAlF = cute.make_tensor(cute.recast_ptr(rAl.iterator, dtype=Float32), rAl.layout)
        rBhF = cute.make_tensor(cute.recast_ptr(rBh.iterator, dtype=Float32), rBh.layout)
        rBhU = cute.make_tensor(cute.recast_ptr(rBh.iterator, dtype=Uint32), rBh.layout)
        rBlF = cute.make_tensor(cute.recast_ptr(rBl.iterator, dtype=Float32), rBl.layout)
        s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32), tiled_mma
        )
        s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32), tiled_mma
        )
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        rAhF_v = thr_s2r_A.retile(rAhF)
        rBhF_v = thr_s2r_B.retile(rBhF)
        tCgC = thr_mma.partition_C(gC)
        acc = tiled_mma.make_fragment_C(tCgC)
        part = tiled_mma.make_fragment_C(tCgC)
        acc.fill(0.0)
        k_block_max = cute.size(rAh, mode=[2])

        for st in cutlass.range_constexpr(S - 1):
            if st < k_tiles:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, kta0 + st],
                    tAsA[None, None, None, st],
                    pred=tApA,
                )
                cute.copy(
                    tiled_copy_B, tBgB[None, None, None, ktb0 + st], tBsB[None, None, None, st]
                )
            cute.arch.cp_async_commit_group()
        for kp in cutlass.range(0, k_tiles, 2):
            for st in cutlass.range_constexpr(2):
                kt = kp + st
                cute.arch.cp_async_wait_group(S - 2)
                cute.arch.barrier()
                stage = kt % S
                nk = kt + S - 1
                if nk < k_tiles:
                    ws = nk % S
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, None, kta0 + nk],
                        tAsA[None, None, None, ws],
                        pred=tApA,
                    )
                    cute.copy(
                        tiled_copy_B, tBgB[None, None, None, ktb0 + nk], tBsB[None, None, None, ws]
                    )
                cute.arch.cp_async_commit_group()
                if const_expr(st == 0):
                    part.fill(0.0)
                tCsA_s = thr_s2r_A.partition_S(sA[None, None, stage])
                tCsB_s = thr_s2r_B.partition_S(sB[None, None, stage])
                for kb in cutlass.range_constexpr(k_block_max):
                    cute.copy(s2r_A, tCsA_s[None, None, kb], rAhF_v[None, None, kb])
                    cute.copy(s2r_B, tCsB_s[None, None, kb], rBhF_v[None, None, kb])
                    rAhFk = rAhF[None, None, kb]
                    rAhUk = rAhU[None, None, kb]
                    rAlFk = rAlF[None, None, kb]
                    rBhFk = rBhF[None, None, kb]
                    rBhUk = rBhU[None, None, kb]
                    rBlFk = rBlF[None, None, kb]
                    for i in cutlass.range_constexpr(cute.size(rAhFk)):
                        x = rAhFk[i]
                        hu = (rAhUk[i] + Uint32(_R16)) & Uint32(_M16)
                        rAhUk[i] = hu
                        rAlFk[i] = x - rAhFk[i]
                    for i in cutlass.range_constexpr(cute.size(rBhFk)):
                        x = rBhFk[i]
                        hu = (rBhUk[i] + Uint32(_R16)) & Uint32(_M16)
                        rBhUk[i] = hu
                        rBlFk[i] = x - rBhFk[i]
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBl[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAl[None, None, kb], rBh[None, None, kb], part)
                    cute.gemm(tiled_mma, part, rAh[None, None, kb], rBh[None, None, kb], part)
                if const_expr(st == 1):
                    acc.store(acc.load() + part.load())
        cute.arch.cp_async_wait_group(0)

        mcC = cute.make_identity_tensor(mC.shape)
        cC = cute.local_tile(mcC, tiler=(bm, bn), coord=(bidx, ncol_tile))
        tCcC = thr_mma.partition_C(cC)
        _epilogue(
            acc,
            tCcC,
            tCgC,
            mC,
            mP,
            mAux,
            mRow,
            m_total,
            tmpU,
            tmpF,
            self.epi,
            self.split,
            self.pout,
        )


class FusedPP:
    """Two independent PGemm launches as ONE launch (horizontal fusion): CTAs [0, n1) run g1's tiles, the rest g2's (the role is CTA-uniform; both roles alias one shared-memory buffer)."""

    def __init__(self, g1, g2):
        self.g1 = g1
        self.g2 = g2
        if g1.threads != g2.threads:
            raise AssertionError

    @cute.jit
    def __call__(
        self,
        mA1: cute.Tensor,
        mB1: cute.Tensor,
        mC1: cute.Tensor,
        mP1: cute.Tensor,
        mAux1: cute.Tensor,
        mRow1: cute.Tensor,
        kt1: Int32,
        mA2: cute.Tensor,
        mB2: cute.Tensor,
        mC2: cute.Tensor,
        mP2: cute.Tensor,
        mAux2: cute.Tensor,
        mRow2: cute.Tensor,
        kt2: Int32,
        stream: cuda.CUstream,
    ):
        sA1, sB1, cA1, cB1, mma1, gx1, gy1, gz1 = self.g1.prep(mA1, mC1)
        sA2, sB2, cA2, cB2, mma2, gx2, gy2, gz2 = self.g2.prep(mA2, mC2)
        n1 = gx1 * gy1 * gz1
        n2 = gx2 * gy2 * gz2
        self.kernel(
            mA1,
            mB1,
            mC1,
            mP1,
            mAux1,
            mRow1,
            kt1,
            sA1,
            sB1,
            cA1,
            cB1,
            mma1,
            gx1,
            gy1,
            n1,
            mA2,
            mB2,
            mC2,
            mP2,
            mAux2,
            mRow2,
            kt2,
            sA2,
            sB2,
            cA2,
            cB2,
            mma2,
            gx2,
            gy2,
        ).launch(
            grid=[n1 + n2, 1, 1],
            block=[self.g1.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=(
                SG_MIN_BLOCKS
                if isinstance(self.g1, SGemm)
                else (TG_MIN_BLOCKS if isinstance(self.g1, TGemm) else 0)
            ),
        )

    @cute.kernel
    def kernel(
        self,
        mA1: cute.Tensor,
        mB1: cute.Tensor,
        mC1: cute.Tensor,
        mP1: cute.Tensor,
        mAux1: cute.Tensor,
        mRow1: cute.Tensor,
        kt1: Int32,
        sA1: cute.Layout,
        sB1: cute.Layout,
        cA1: cute.TiledCopy,
        cB1: cute.TiledCopy,
        mma1: cute.TiledMma,
        gx1: Int32,
        gy1: Int32,
        n1: Int32,
        mA2: cute.Tensor,
        mB2: cute.Tensor,
        mC2: cute.Tensor,
        mP2: cute.Tensor,
        mAux2: cute.Tensor,
        mRow2: cute.Tensor,
        kt2: Int32,
        sA2: cute.Layout,
        sB2: cute.Layout,
        cA2: cute.TiledCopy,
        cB2: cute.TiledCopy,
        mma2: cute.TiledMma,
        gx2: Int32,
        gy2: Int32,
    ):
        lin, _, _ = cute.arch.block_idx()
        ne = max(self.g1.smem_elems(), self.g2.smem_elems())
        smem = utils.SmemAllocator()
        sbase = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(ne), 16)
        if lin < n1:
            bx = lin % gx1
            t = lin // gx1
            by = t % gy1
            bz = t // gy1
            self.g1.body(
                mA1, mB1, mC1, mP1, mAux1, mRow1, kt1, sA1, sB1, cA1, cB1, mma1, bx, by, bz, sbase
            )
        else:
            l2 = lin - n1
            bx = l2 % gx2
            t = l2 // gx2
            by = t % gy2
            bz = t // gy2
            self.g2.body(
                mA2, mB2, mC2, mP2, mAux2, mRow2, kt2, sA2, sB2, cA2, cB2, mma2, bx, by, bz, sbase
            )


NT_MOM = 128
WPR = 4
RPC = (NT_MOM // 32) // WPR


@cute.jit
def _count_below(sc: cute.Tensor, g: Int32, x: Float32, strict: cutlass.Constexpr):
    """Number of grid centres below x (strict: c < x, else c <= x) for an ascending grid (branch-free binary search over the 128 centres)."""
    base = Int32(0)
    for k in cutlass.range_constexpr(7):
        half = 64 >> k
        c = sc[g, base + (half - 1), 0]
        if const_expr(strict):
            if c < x:
                base = base + half
        else:
            if c <= x:
                base = base + half
    c = sc[g, base, 0]
    if base == NB - 1:
        if const_expr(strict):
            if c < x:
                base = base + 1
        else:
            if c <= x:
                base = base + 1
    return base


@cute.jit
def _pair_grad(
    rx,
    ry,
    rz,
    d,
    dlo: Float32,
    sq: cute.Tensor,
    sc: cute.Tensor,
    w: Int32,
    g: Int32,
    envc: Float32,
    enva: Float32,
    envb: Float32,
    srt: Boolean,
    marg: Float32,
):
    """t(r) = (A + Cv ."""
    tx = Float32(0.0)
    ty = Float32(0.0)
    tz = Float32(0.0)
    x = d / envc
    if x < Float32(1.0):
        xm = cute.arch.fmax(x, Float32(1e-30))
        lx = cute.math.log2(xm, fastmath=True)
        xa = cute.math.exp2(enva * lx, fastmath=True)
        base = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
        lb = cute.math.log2(base, fastmath=True)
        env = cute.math.exp2(envb * lb, fastmath=True)
        denv = (
            -envb
            * cute.math.exp2((envb - Float32(1.0)) * lb, fastmath=True)
            * enva
            * (xa / xm)
            / envc
        )
        a_ = Float32(0.0)
        cx = Float32(0.0)
        cy = Float32(0.0)
        cz = Float32(0.0)
        bx = Float32(0.0)
        by = Float32(0.0)
        bz = Float32(0.0)
        m_lo = Int32(0)
        m_hi = Int32(NB)
        if srt:
            m_lo = _count_below(sc, g, d - marg, True)
            m_hi = _count_below(sc, g, d + marg, False)
        for m in cutlass.range(m_lo, m_hi, unroll=2):
            iw = sc[g, m, 1]
            z = ((d - sc[g, m, 0]) + dlo) * iw
            if cute.arch.fmax(z, -z) < Float32(8.0):
                gg = cute.math.exp2(Float32(-0.5 * LOG2E) * z * z, fastmath=True)
                wv = gg * env
                wp = (-(z * iw) * env + denv) * gg
                a_ = a_ + sq[w, g, m, 0] * wp
                mx = sq[w, g, m, 1]
                my = sq[w, g, m, 2]
                mz = sq[w, g, m, 3]
                cx = cx + mx * wp
                cy = cy + my * wp
                cz = cz + mz * wp
                bx = bx + mx * wv
                by = by + my * wv
                bz = bz + mz * wv
        f = (a_ + cx * rx + cy * ry + cz * rz) / d
        tx = f * rx + bx
        ty = f * ry + by
        tz = f * rz + bz
    return tx, ty, tz


@cute.kernel
def _k_moments(
    gq: cute.Tensor,
    d_nbr: cute.Tensor,
    dpos_acc: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    cen: cute.Tensor,
    wid: cute.Tensor,
    envp: cute.Tensor,
    far: Float32,
    ws_dpos: cute.Tensor,
    ws_row: cute.Tensor,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    ws_col: cute.Tensor,
    WIDE: cutlass.Constexpr = False,
    TILES: cutlass.Constexpr = False,
    OWN: cutlass.Constexpr = False,
):
    """TILES: the group-1 pack sweep visits only the 128-column tiles the row's tile lists in the dense tile CSR (``tile_rowptr`` (P, T + 1), ``tile_cols`` (P, T * T): tile pairs within the dense cutoff, same-sample ranges overlapping), so the cost is O(N x tiles in range) instead of O(N^2); a row whose tile lists nothing (an unbuilt CSR) keeps the full sweep."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    w = cute.arch.warp_idx()
    n_ = nbr_dist.shape[1]
    c_ = nbr_dist.shape[2]
    m_ = nbr_dist.shape[0] * n_
    smem = utils.SmemAllocator()
    sq = smem.allocate_tensor(
        Float32, cute.make_layout((RPC, 2, NB, 4), stride=(8 * NB, 4 * NB, 4, 1)), 16
    )
    lpart = smem.allocate_tensor(Float64, cute.make_layout((12, NT_MOM), stride=(NT_MOM, 1)), 16)
    wpart = smem.allocate_tensor(Float64, cute.make_layout((12, WPR), stride=(WPR, 1)), 16)
    ginfo = smem.allocate_tensor(
        Float32,
        cute.make_layout((2, 2, NT_MOM // 32), stride=(2 * (NT_MOM // 32), NT_MOM // 32, 1)),
        16,
    )
    sc = smem.allocate_tensor(Float32, cute.make_layout((2, NB, 2), stride=(2 * NB, 2, 1)), 16)
    for e0 in cutlass.range_constexpr(2 * NB // NT_MOM):
        e = tid + e0 * NT_MOM
        gg = e // NB
        mm = e - gg * NB
        sc[gg, mm, 0] = cen[gg, mm]
        sc[gg, mm, 1] = Float32(1.0) / wid[gg, mm]
    wr_ = w // WPR
    sub = w - wr_ * WPR
    r = bidx * RPC + wr_
    rc = r
    if r >= m_:
        rc = m_ - 1
    for e0 in cutlass.range_constexpr(8 * NB // (32 * WPR)):
        e = lane + 32 * sub + e0 * 32 * WPR
        sq[wr_, e // (4 * NB), e % NB, (e // NB) % 4] = gq[rc, e]
    for gg in cutlass.range_constexpr(2):
        mm = tid % NB
        cn = cen[gg, mm]
        ok = Float32(1.0)
        if mm < NB - 1:
            if cen[gg, mm + 1] < cn:
                ok = Float32(0.0)
        okw = cute.arch.warp_reduction(ok, lambda a, b: cute.arch.fmin(a, b))
        wv = wid[gg, mm]
        wmx = cute.arch.warp_reduction_max(cute.arch.fmax(wv, -wv))
        ginfo[gg, 0, w] = okw
        ginfo[gg, 1, w] = wmx
    cute.arch.barrier()
    srt0 = ginfo[0, 0, 0] != Float32(0.0)
    srt1 = ginfo[1, 0, 0] != Float32(0.0)
    wm0 = ginfo[0, 1, 0]
    wm1 = ginfo[1, 1, 0]
    for q in cutlass.range_constexpr(1, NT_MOM // 32):
        srt0 = srt0 & (ginfo[0, 0, q] != Float32(0.0))
        srt1 = srt1 & (ginfo[1, 0, q] != Float32(0.0))
        wm0 = cute.arch.fmax(wm0, ginfo[0, 1, q])
        wm1 = cute.arch.fmax(wm1, ginfo[1, 1, q])
    marg0 = Float32(8.0) * wm0 * Float32(1.0001) + Float32(1e-5)
    marg1 = Float32(8.0) * wm1 * Float32(1.0001) + Float32(1e-5)
    p = r // n_
    i = r - p * n_
    am = amask[p, i] != 0
    si = sid[p, i]
    gm0 = gmask[p, i, 0]
    gm1 = gmask[p, i, 1]
    pix = pos[p, i, 0]
    piy = pos[p, i, 1]
    piz = pos[p, i, 2]
    c0 = envp[0, 0]
    a0 = envp[0, 1]
    b0 = envp[0, 2]
    c1 = envp[1, 0]
    a1 = envp[1, 1]
    b1 = envp[1, 2]
    amf = Float32(0.0)
    if am:
        amf = Float32(1.0)
    rsx = Float64(0.0)
    rsy = Float64(0.0)
    rsz = Float64(0.0)
    v0 = Float64(0.0)
    v1 = Float64(0.0)
    v2 = Float64(0.0)
    v3 = Float64(0.0)
    v4 = Float64(0.0)
    v5 = Float64(0.0)
    v6 = Float64(0.0)
    v7 = Float64(0.0)
    v8 = Float64(0.0)
    for c in cutlass.range(lane + 32 * sub, c_, 32 * WPR):
        dist = nbr_dist[p, i, c]
        if dist < far:
            rx = nbr_disp[p, i, c, 0]
            ry = nbr_disp[p, i, c, 1]
            rz = nbr_disp[p, i, c, 2]
            gx = d_nbr[p, i, c, 0]
            gy = d_nbr[p, i, c, 1]
            gz = d_nbr[p, i, c, 2]
            j = nbr_col[p, i, c]
            if dist > Float32(0.0):
                wl = gm0 != Float32(0.0)
                if cutlass.const_expr(WIDE):
                    wl = wl | (gm1 != Float32(0.0))
                if wl:
                    d64 = cute.math.sqrt(
                        Float64(rx) * Float64(rx)
                        + Float64(ry) * Float64(ry)
                        + Float64(rz) * Float64(rz)
                    )
                    dh = Float32(d64)
                    dl = Float32(d64 - Float64(dh))
                    if gm0 != Float32(0.0):
                        tx, ty, tz = _pair_grad(
                            rx, ry, rz, dh, dl, sq, sc, wr_, Int32(0), c0, a0, b0, srt0, marg0
                        )
                        gx = gx + gm0 * tx
                        gy = gy + gm0 * ty
                        gz = gz + gm0 * tz
                    if cutlass.const_expr(WIDE):
                        if gm1 != Float32(0.0):
                            tx1, ty1, tz1 = _pair_grad(
                                rx, ry, rz, dh, dl, sq, sc, wr_, Int32(1), c1, a1, b1, srt1, marg1
                            )
                            gx = gx + gm1 * tx1
                            gy = gy + gm1 * ty1
                            gz = gz + gm1 * tz1
            gxd = Float64(gx)
            gyd = Float64(gy)
            gzd = Float64(gz)
            rsx = rsx + gxd
            rsy = rsy + gyd
            rsz = rsz + gzd
            ex = Float64(amf * rx)
            ey = Float64(amf * ry)
            ez = Float64(amf * rz)
            if cutlass.const_expr(OWN):
                cute.arch.atomic_add(ws_col.iterator + j * 3, -gxd)
                cute.arch.atomic_add(ws_col.iterator + j * 3 + 1, -gyd)
                cute.arch.atomic_add(ws_col.iterator + j * 3 + 2, -gzd)
            else:
                gj = p * n_ + j
                cute.arch.atomic_add(ws_dpos.iterator + gj * 3, -gxd)
                cute.arch.atomic_add(ws_dpos.iterator + gj * 3 + 1, -gyd)
                cute.arch.atomic_add(ws_dpos.iterator + gj * 3 + 2, -gzd)
                amj = Float32(0.0)
                if amask[p, j] != 0:
                    amj = Float32(1.0)
                dam = amf - amj
                ex = Float64(amf * rx) + Float64(dam) * Float64(pos[p, j, 0])
                ey = Float64(amf * ry) + Float64(dam) * Float64(pos[p, j, 1])
                ez = Float64(amf * rz) + Float64(dam) * Float64(pos[p, j, 2])
            v0 = v0 + ex * gxd
            v1 = v1 + ex * gyd
            v2 = v2 + ex * gzd
            v3 = v3 + ey * gxd
            v4 = v4 + ey * gyd
            v5 = v5 + ey * gzd
            v6 = v6 + ez * gxd
            v7 = v7 + ez * gyd
            v8 = v8 + ez * gzd
    if cutlass.const_expr(not WIDE) and gm1 != Float32(0.0):
        if am:
            if si >= 0:
                nt_ = (n_ + 127) // 128
                nk = nt_
                lo_t = Int32(0)
                use_t = Boolean(False)
                if cutlass.const_expr(TILES):
                    lo_t = tile_rowptr[p, i // 128]
                    hi_t = tile_rowptr[p, i // 128 + 1]
                    if hi_t > lo_t:
                        use_t = Boolean(True)
                        nk = hi_t - lo_t
                for kk in cutlass.range(nk):
                    bt = kk
                    if cutlass.const_expr(TILES):
                        if use_t:
                            bt = tile_cols[p, lo_t + kk]
                    j = bt * 128 + lane + 32 * sub
                    if j < n_:
                        if j != i:
                            if amask[p, j] != 0:
                                if sid[p, j] == si:
                                    pjx = pos[p, j, 0]
                                    pjy = pos[p, j, 1]
                                    pjz = pos[p, j, 2]
                                    rxd = Float64(pix) - Float64(pjx)
                                    ryd = Float64(piy) - Float64(pjy)
                                    rzd = Float64(piz) - Float64(pjz)
                                    d2d = rxd * rxd + ryd * ryd + rzd * rzd
                                    if d2d < Float64(1e-30):
                                        d2d = Float64(1e-30)
                                    d64 = cute.math.sqrt(d2d)
                                    dh = Float32(d64)
                                    dl = Float32(d64 - Float64(dh))
                                    rx = Float32(rxd)
                                    ry = Float32(ryd)
                                    rz = Float32(rzd)
                                    tx, ty, tz = _pair_grad(
                                        rx,
                                        ry,
                                        rz,
                                        dh,
                                        dl,
                                        sq,
                                        sc,
                                        wr_,
                                        Int32(1),
                                        c1,
                                        a1,
                                        b1,
                                        srt1,
                                        marg1,
                                    )
                                    tx = gm1 * tx
                                    ty = gm1 * ty
                                    tz = gm1 * tz
                                    txd = Float64(tx)
                                    tyd = Float64(ty)
                                    tzd = Float64(tz)
                                    rsx = rsx + txd
                                    rsy = rsy + tyd
                                    rsz = rsz + tzd
                                    gj = p * n_ + j
                                    cute.arch.atomic_add(ws_dpos.iterator + gj * 3, -txd)
                                    cute.arch.atomic_add(ws_dpos.iterator + gj * 3 + 1, -tyd)
                                    cute.arch.atomic_add(ws_dpos.iterator + gj * 3 + 2, -tzd)
                                    v0 = v0 + rxd * txd
                                    v1 = v1 + rxd * tyd
                                    v2 = v2 + rxd * tzd
                                    v3 = v3 + ryd * txd
                                    v4 = v4 + ryd * tyd
                                    v5 = v5 + ryd * tzd
                                    v6 = v6 + rzd * txd
                                    v7 = v7 + rzd * tyd
                                    v8 = v8 + rzd * tzd
    vals = [rsx, rsy, rsz, v0, v1, v2, v3, v4, v5, v6, v7, v8]
    for q in cutlass.range_constexpr(12):
        lpart[q, tid] = vals[q]
    cute.arch.barrier()
    if tid < 12 * WPR:
        qc = tid % 12
        wq = tid // 12
        t = lpart[qc, wq * 32]
        for ln in cutlass.range_constexpr(1, 32):
            t = t + lpart[qc, wq * 32 + ln]
        wpart[qc, wq] = t
    cute.arch.barrier()
    if tid < 12:
        tot = wpart[tid, 0]
        for q in cutlass.range_constexpr(1, WPR):
            tot = tot + wpart[tid, q]
        if tid < 3:
            cute.arch.atomic_add(ws_dpos.iterator + r * 3 + tid, tot + Float64(dpos_acc[p, i, tid]))
        else:
            e = (tid - 3) // 3
            f = tid - 3 - 3 * e
            val = tot + Float64(pos[p, i, e]) * Float64(dpos_acc[p, i, f])
            if not am:
                val = Float64(0.0)
            ws_row[r, tid - 3] = val


RPC_O = NT_MOM // 32


@cute.kernel
def _k_moments_own(
    gq: cute.Tensor,
    d_nbr: cute.Tensor,
    dpos_acc: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    cen: cute.Tensor,
    wid: cute.Tensor,
    envp: cute.Tensor,
    far: Float32,
    ws_dpos: cute.Tensor,
    ws_row: cute.Tensor,
    ws_col: cute.Tensor,
):
    """Owned-row B4 + B5 + the strain shares, ONE WARP PER ROW (4 rows per CTA): both groups over the row's live list slots (group 1 with its own tables / envelope), the column terms into the column-sized ws_col (fp64 atomics), the row sums + dpos_acc into ws_dpos[r] and the row's strain share nbr_disp (x) G + pos (x) dpos_acc into ws_row[r] (the 12 lane partials reduced by a fixed-order fp64 butterfly; no barrier after the slot loop)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    w = cute.arch.warp_idx()
    n_ = nbr_dist.shape[1]
    c_ = nbr_dist.shape[2]
    m_ = nbr_dist.shape[0] * n_
    smem = utils.SmemAllocator()
    sq = smem.allocate_tensor(
        Float32, cute.make_layout((RPC_O, 2, NB, 4), stride=(8 * NB, 4 * NB, 4, 1)), 16
    )
    ginfo = smem.allocate_tensor(
        Float32,
        cute.make_layout((2, 2, NT_MOM // 32), stride=(2 * (NT_MOM // 32), NT_MOM // 32, 1)),
        16,
    )
    sc = smem.allocate_tensor(Float32, cute.make_layout((2, NB, 2), stride=(2 * NB, 2, 1)), 16)
    for e0 in cutlass.range_constexpr(2 * NB // NT_MOM):
        e = tid + e0 * NT_MOM
        gg = e // NB
        mm = e - gg * NB
        sc[gg, mm, 0] = cen[gg, mm]
        sc[gg, mm, 1] = Float32(1.0) / wid[gg, mm]
    r = bidx * RPC_O + w
    rc = r
    if r >= m_:
        rc = m_ - 1
    for e0 in cutlass.range_constexpr(8 * NB // 32):
        e = lane + 32 * e0
        sq[w, e // (4 * NB), e % NB, (e // NB) % 4] = gq[rc, e]
    for gg in cutlass.range_constexpr(2):
        mm = tid % NB
        cn = cen[gg, mm]
        ok = Float32(1.0)
        if mm < NB - 1:
            if cen[gg, mm + 1] < cn:
                ok = Float32(0.0)
        okw = cute.arch.warp_reduction(ok, lambda a, b: cute.arch.fmin(a, b))
        wv = wid[gg, mm]
        wmx = cute.arch.warp_reduction_max(cute.arch.fmax(wv, -wv))
        ginfo[gg, 0, w] = okw
        ginfo[gg, 1, w] = wmx
    cute.arch.barrier()
    srt0 = ginfo[0, 0, 0] != Float32(0.0)
    srt1 = ginfo[1, 0, 0] != Float32(0.0)
    wm0 = ginfo[0, 1, 0]
    wm1 = ginfo[1, 1, 0]
    for q in cutlass.range_constexpr(1, NT_MOM // 32):
        srt0 = srt0 & (ginfo[0, 0, q] != Float32(0.0))
        srt1 = srt1 & (ginfo[1, 0, q] != Float32(0.0))
        wm0 = cute.arch.fmax(wm0, ginfo[0, 1, q])
        wm1 = cute.arch.fmax(wm1, ginfo[1, 1, q])
    marg0 = Float32(8.0) * wm0 * Float32(1.0001) + Float32(1e-5)
    marg1 = Float32(8.0) * wm1 * Float32(1.0001) + Float32(1e-5)
    p = rc // n_
    i = rc - p * n_
    am = amask[p, i] != 0
    gm0 = gmask[p, i, 0]
    gm1 = gmask[p, i, 1]
    c0 = envp[0, 0]
    a0 = envp[0, 1]
    b0 = envp[0, 2]
    c1 = envp[1, 0]
    a1 = envp[1, 1]
    b1 = envp[1, 2]
    amf = Float32(0.0)
    if am:
        amf = Float32(1.0)
    rsx = Float64(0.0)
    rsy = Float64(0.0)
    rsz = Float64(0.0)
    v0 = Float64(0.0)
    v1 = Float64(0.0)
    v2 = Float64(0.0)
    v3 = Float64(0.0)
    v4 = Float64(0.0)
    v5 = Float64(0.0)
    v6 = Float64(0.0)
    v7 = Float64(0.0)
    v8 = Float64(0.0)
    for c in cutlass.range(lane, c_, 32):
        dist = nbr_dist[p, i, c]
        if dist < far:
            rx = nbr_disp[p, i, c, 0]
            ry = nbr_disp[p, i, c, 1]
            rz = nbr_disp[p, i, c, 2]
            gx = d_nbr[p, i, c, 0]
            gy = d_nbr[p, i, c, 1]
            gz = d_nbr[p, i, c, 2]
            j = nbr_col[p, i, c]
            if dist > Float32(0.0):
                if (gm0 != Float32(0.0)) | (gm1 != Float32(0.0)):
                    d64 = cute.math.sqrt(
                        Float64(rx) * Float64(rx)
                        + Float64(ry) * Float64(ry)
                        + Float64(rz) * Float64(rz)
                    )
                    dh = Float32(d64)
                    dl = Float32(d64 - Float64(dh))
                    if gm0 != Float32(0.0):
                        tx, ty, tz = _pair_grad(
                            rx, ry, rz, dh, dl, sq, sc, w, Int32(0), c0, a0, b0, srt0, marg0
                        )
                        gx = gx + gm0 * tx
                        gy = gy + gm0 * ty
                        gz = gz + gm0 * tz
                    if gm1 != Float32(0.0):
                        tx1, ty1, tz1 = _pair_grad(
                            rx, ry, rz, dh, dl, sq, sc, w, Int32(1), c1, a1, b1, srt1, marg1
                        )
                        gx = gx + gm1 * tx1
                        gy = gy + gm1 * ty1
                        gz = gz + gm1 * tz1
            gxd = Float64(gx)
            gyd = Float64(gy)
            gzd = Float64(gz)
            rsx = rsx + gxd
            rsy = rsy + gyd
            rsz = rsz + gzd
            cute.arch.atomic_add(ws_col.iterator + j * 3, -gxd)
            cute.arch.atomic_add(ws_col.iterator + j * 3 + 1, -gyd)
            cute.arch.atomic_add(ws_col.iterator + j * 3 + 2, -gzd)
            ex = Float64(amf * rx)
            ey = Float64(amf * ry)
            ez = Float64(amf * rz)
            v0 = v0 + ex * gxd
            v1 = v1 + ex * gyd
            v2 = v2 + ex * gzd
            v3 = v3 + ey * gxd
            v4 = v4 + ey * gyd
            v5 = v5 + ey * gzd
            v6 = v6 + ez * gxd
            v7 = v7 + ez * gyd
            v8 = v8 + ez * gzd
    vals = [rsx, rsy, rsz, v0, v1, v2, v3, v4, v5, v6, v7, v8]
    tots = [cute.arch.warp_reduction_sum(vals[q]) for q in range(12)]
    if r < m_:
        for q in cutlass.range_constexpr(12):
            if lane == q:
                if const_expr(q < 3):
                    ws_dpos[r, q] = tots[q] + Float64(dpos_acc[p, i, q])
                else:
                    vq = tots[q] + Float64(pos[p, i, (q - 3) // 3]) * Float64(
                        dpos_acc[p, i, (q - 3) % 3]
                    )
                    if not am:
                        vq = Float64(0.0)
                    ws_row[r, q - 3] = vq


@cute.jit
def _moments_own(
    gq,
    d_nbr,
    dpos_acc,
    pos,
    amask,
    sid,
    gmask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    cen,
    wid,
    envp,
    far: Float32,
    ws_dpos,
    ws_row,
    ws_col,
    stream: cuda.CUstream,
):
    m_ = nbr_dist.shape[0] * nbr_dist.shape[1]
    _k_moments_own(
        gq,
        d_nbr,
        dpos_acc,
        pos,
        amask,
        sid,
        gmask,
        nbr_disp,
        nbr_dist,
        nbr_col,
        cen,
        wid,
        envp,
        far,
        ws_dpos,
        ws_row,
        ws_col,
    ).launch(grid=[(m_ + RPC_O - 1) // RPC_O, 1, 1], block=[NT_MOM, 1, 1], stream=stream)


@cute.jit
def _moments(
    gq,
    d_nbr,
    dpos_acc,
    pos,
    amask,
    sid,
    gmask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    cen,
    wid,
    envp,
    far: Float32,
    ws_dpos,
    ws_row,
    tile_rowptr,
    tile_cols,
    ws_col,
    WIDE: cutlass.Constexpr,
    TILES: cutlass.Constexpr,
    OWN: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    m_ = nbr_dist.shape[0] * nbr_dist.shape[1]
    _k_moments(
        gq,
        d_nbr,
        dpos_acc,
        pos,
        amask,
        sid,
        gmask,
        nbr_disp,
        nbr_dist,
        nbr_col,
        cen,
        wid,
        envp,
        far,
        ws_dpos,
        ws_row,
        tile_rowptr,
        tile_cols,
        ws_col,
        WIDE,
        TILES,
        OWN,
    ).launch(grid=[(m_ + RPC - 1) // RPC, 1, 1], block=[NT_MOM, 1, 1], stream=stream)


@cute.kernel
def _k_finish(
    ws_dpos: cute.Tensor,
    ws_row: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    dpos: cute.Tensor,
    forces: cute.Tensor,
    cell: cute.Tensor,
    virial: cute.Tensor,
    stress: cute.Tensor,
    NT_FIN: cutlass.Constexpr,
    NSTEP: cutlass.Constexpr,
):
    """One CTA per pack: dpos / forces per row (exact 0 off-atom) and, per sample (a contiguous run of equal raw ids within the pack), the fp64 sum of the rows' strain shares in a FIXED order (a segmented Hillis-Steele scan over chunks of NT_FIN rows, the open run carried across chunks in order), then the symmetrised virial and the stress (Voigt(virial) / |det cell|, exact 0 on a singular cell) by raw id."""
    tid, _, _ = cute.arch.thread_idx()
    p, _, _ = cute.arch.block_idx()
    n_ = amask.shape[1]
    smem = utils.SmemAllocator()
    sv = smem.allocate_tensor(Float64, cute.make_layout((9, NT_FIN), stride=(NT_FIN, 1)), 16)
    sf = smem.allocate_tensor(Int32, cute.make_layout((NT_FIN,)), 16)
    carry = smem.allocate_tensor(Float64, cute.make_layout((10,)), 16)
    if tid < 10:
        carry[tid] = Float64(0.0)
    cute.arch.barrier()
    nch = (n_ + NT_FIN - 1) // NT_FIN
    for ch in cutlass.range(nch):
        i = ch * NT_FIN + tid
        ic = i
        if i >= n_:
            ic = n_ - 1
        r = p * n_ + ic
        am = amask[p, ic] != 0
        si = sid[p, ic]
        mem = Int32(0)
        if am:
            if i < n_:
                if si >= 0:
                    mem = Int32(1)
        if i < n_:
            dx = Float32(0.0)
            dy = Float32(0.0)
            dz = Float32(0.0)
            if am:
                dx = Float32(ws_dpos[r, 0])
                dy = Float32(ws_dpos[r, 1])
                dz = Float32(ws_dpos[r, 2])
            dpos[p, i, 0] = dx
            dpos[p, i, 1] = dy
            dpos[p, i, 2] = dz
            forces[p, i, 0] = -dx
            forces[p, i, 1] = -dy
            forces[p, i, 2] = -dz
        cont = Int32(0)
        nxt = Int32(0)
        if mem != 0:
            if i > 0:
                if amask[p, i - 1] != 0:
                    if sid[p, i - 1] == si:
                        cont = Int32(1)
            if i + 1 < n_:
                if amask[p, i + 1] != 0:
                    if sid[p, i + 1] == si:
                        nxt = Int32(1)
        memf = Float64(0.0)
        if mem != 0:
            memf = Float64(1.0)
        vs = [memf * ws_row[r, q] for q in range(9)]
        cf = Float64(0.0)
        if tid == 0:
            if cont != 0:
                cf = Float64(1.0)
        vs = [vs[q] + cf * carry[1 + q] for q in range(9)]
        head = Int32(1)
        if cont != 0:
            if tid > 0:
                head = Int32(0)
        for k in cutlass.range_constexpr(NSTEP):
            off = 1 << k
            for q in cutlass.range_constexpr(9):
                sv[q, tid] = vs[q]
            sf[tid] = head
            cute.arch.barrier()
            src = tid - off
            if src < 0:
                src = 0
            tk = Float64(0.0)
            nh = head
            if tid >= off:
                if head == 0:
                    tk = Float64(1.0)
                    nh = sf[src]
            vs = [vs[q] + tk * sv[q, src] for q in range(9)]
            head = nh
            cute.arch.barrier()
        if mem != 0:
            if nxt == 0:
                vir = []
                for e in cutlass.range_constexpr(3):
                    for f in cutlass.range_constexpr(3):
                        vir.append(Float64(0.5) * (vs[e * 3 + f] + vs[f * 3 + e]))  # noqa: PERF401
                for k in cutlass.range_constexpr(9):
                    virial[si, k // 3, k % 3] = Float32(vir[k])
                cl = [Float64(cell[si, k // 3, k % 3]) for k in range(9)]
                ax, ay, az = cl[0], cl[1], cl[2]
                bx, by, bz = cl[3], cl[4], cl[5]
                cx, cy, cz = cl[6], cl[7], cl[8]
                det = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
                la = cute.math.sqrt(Float32(ax * ax + ay * ay + az * az))
                lb = cute.math.sqrt(Float32(bx * bx + by * by + bz * bz))
                lc = cute.math.sqrt(Float32(cx * cx + cy * cy + cz * cz))
                scale = Float64(la) * Float64(lb) * Float64(lc)
                if scale < Float64(1e-6):
                    scale = Float64(1e-6)
                adet = det
                if adet < Float64(0.0):
                    adet = -adet
                vol = adet
                if vol < Float64(1e-12):
                    vol = Float64(1e-12)
                sing = adet / scale < Float64(1e-6)
                iv = Float64(1.0) / vol
                voigt = (0, 4, 8, 5, 2, 1)
                for q in cutlass.range_constexpr(6):
                    val = Float32(vir[voigt[q]] * iv)
                    if sing:
                        val = Float32(0.0)
                    stress[si, q] = val
            else:
                if tid == NT_FIN - 1:
                    carry[0] = Float64(si)
                    for q in cutlass.range_constexpr(9):
                        carry[1 + q] = vs[q]
        cute.arch.barrier()


@cute.jit
def _finish(
    ws_dpos,
    ws_row,
    amask,
    sid,
    dpos,
    forces,
    cell,
    virial,
    stress,
    NT_FIN: cutlass.Constexpr,
    NSTEP: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_finish(
        ws_dpos, ws_row, amask, sid, dpos, forces, cell, virial, stress, NT_FIN, NSTEP
    ).launch(grid=[amask.shape[0], 1, 1], block=[NT_FIN, 1, 1], stream=stream)


NT_FO = 256


@cute.kernel
def _k_finish_own(
    ws_dpos: cute.Tensor,
    ws_row: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    dpos: cute.Tensor,
    forces: cute.Tensor,
    ws_col: cute.Tensor,
    dpos_col: cute.Tensor,
    vacc: cute.Tensor,
):
    """Owned-row mode, one chunk of NT_FO rows per CTA: dpos (= direct + row sum, exact 0 off-atom) and forces per row; per sample run inside the chunk the fixed-order fp64 segmented scan of the rows' strain shares, whose run totals are added (fp64 atomics: one per chunk and sample, a blocked order) into vacc (S, 9) (zeroed by K1); and the column sums: dpos_col = fp32(ws_col) (grid-stride over every element; ws_col already holds minus the column sum)."""
    tid, _, _ = cute.arch.thread_idx()
    b, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    n_ = amask.shape[1]
    m_ = amask.shape[0] * n_
    smem = utils.SmemAllocator()
    sv = smem.allocate_tensor(Float64, cute.make_layout((9, NT_FO), stride=(NT_FO, 1)), 16)
    sf = smem.allocate_tensor(Int32, cute.make_layout((NT_FO,)), 16)
    r = b * NT_FO + tid
    rc = r
    if r >= m_:
        rc = m_ - 1
    p = rc // n_
    i = rc - p * n_
    am = amask[p, i] != 0
    si = sid[p, i]
    mem = Int32(0)
    if am:
        if r < m_:
            if si >= 0:
                mem = Int32(1)
    if r < m_:
        dx = Float32(0.0)
        dy = Float32(0.0)
        dz = Float32(0.0)
        if am:
            dx = Float32(ws_dpos[rc, 0])
            dy = Float32(ws_dpos[rc, 1])
            dz = Float32(ws_dpos[rc, 2])
        dpos[p, i, 0] = dx
        dpos[p, i, 1] = dy
        dpos[p, i, 2] = dz
        forces[p, i, 0] = -dx
        forces[p, i, 1] = -dy
        forces[p, i, 2] = -dz
    cont = Int32(0)
    nxt = Int32(0)
    if mem != 0:
        if tid > 0:
            if i > 0:
                if amask[p, i - 1] != 0:
                    if sid[p, i - 1] == si:
                        cont = Int32(1)
        if tid < NT_FO - 1:
            if i + 1 < n_:
                if amask[p, i + 1] != 0:
                    if sid[p, i + 1] == si:
                        nxt = Int32(1)
    memf = Float64(0.0)
    if mem != 0:
        memf = Float64(1.0)
    vs = [memf * ws_row[rc, q] for q in range(9)]
    head = Int32(1)
    if cont != 0:
        head = Int32(0)
    for k in cutlass.range_constexpr(8):
        off = 1 << k
        for q in cutlass.range_constexpr(9):
            sv[q, tid] = vs[q]
        sf[tid] = head
        cute.arch.barrier()
        src = tid - off
        if src < 0:
            src = 0
        tk = Float64(0.0)
        nh = head
        if tid >= off:
            if head == 0:
                tk = Float64(1.0)
                nh = sf[src]
        vs = [vs[q] + tk * sv[q, src] for q in range(9)]
        head = nh
        cute.arch.barrier()
    if mem != 0:
        if nxt == 0:
            for q in cutlass.range_constexpr(9):
                cute.arch.atomic_add(vacc.iterator + si * 9 + q, vs[q])
    ncol = dpos_col.shape[0]
    for e in cutlass.range(b * NT_FO + tid, ncol, nblk * NT_FO, unroll=4):
        dpos_col[e] = Float32(ws_col[e])


@cute.kernel
def _k_vfin(vacc: cute.Tensor, virial: cute.Tensor):
    """virial[s] = sym(vacc[s]) for every sample id (vacc is 0 for ids no atom carries)."""
    tid, _, _ = cute.arch.thread_idx()
    b, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    nv = virial.shape[0]
    for e in cutlass.range(b * NT_FO + tid, nv, nblk * NT_FO):
        s = e // 9
        k = e - s * 9
        ee = k // 3
        ff = k - ee * 3
        virial[e] = Float32(Float64(0.5) * (vacc[s * 9 + ee * 3 + ff] + vacc[s * 9 + ff * 3 + ee]))


@cute.jit
def _finish_own(
    ws_dpos,
    ws_row,
    amask,
    sid,
    dpos,
    forces,
    ws_col,
    dpos_col,
    vacc,
    virial,
    nblk: Int32,
    stream: cuda.CUstream,
):
    _k_finish_own(ws_dpos, ws_row, amask, sid, dpos, forces, ws_col, dpos_col, vacc).launch(
        grid=[nblk, 1, 1], block=[NT_FO, 1, 1], stream=stream
    )
    nv = virial.shape[0]
    _k_vfin(vacc, virial).launch(
        grid=[(nv + NT_FO - 1) // NT_FO, 1, 1], block=[NT_FO, 1, 1], stream=stream
    )


_compiled = {}
_COMPILE_ONLY = False


_DT = {
    torch.float32: Float32,
    torch.int32: Int32,
    torch.float64: Float64,
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.uint32: Uint32,
}


def _dyn(t, align=16, div=1):
    """A fake tensor with dynamic shape / strides (stride-1 modes static) for compile-once-per-variant; ``div`` declares the divisibility of the non-unit strides (16-byte vector copies)."""
    shape = tuple(cute.SymInt() for _ in t.shape)
    stride = tuple(1 if st == 1 else cute.SymInt(divisibility=div) for st in t.stride())
    return make_fake_tensor(_DT[t.dtype], shape, stride, assumed_align=align)


def _get(key, fn, *args):
    c = _compiled.get(key)
    if c is None:
        if _COMPILE_ONLY:
            print("compiling", key, flush=True)
        c = cute.compile(
            fn, *args, make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi"
        )
        _compiled[key] = c
    return c


def _plan(mrows, n, k_total, nsm, batched, waves=None):
    """Tile / split-K choice per GEMM shape class: 64 x 64 tiles."""
    bm, bn = 64, 64
    tiles = ((mrows + bm - 1) // bm) * (n // bn)
    if batched:
        tiles = ((mrows + bm - 1) // bm) * (NB // bn) * 8
    k_tiles = k_total // 32
    ok = [
        sp
        for sp in range(1, k_tiles + 1)
        if not k_tiles % sp and not (k_tiles // sp) % 2 and k_tiles // sp >= 2
    ]
    split = 1
    if waves is None:
        long_ = [sp for sp in ok if k_tiles // sp >= 8 and tiles * sp <= 4 * nsm]
        if long_ and tiles * max(long_) >= nsm:
            split = max(long_)
            return bm, bn, split, k_tiles // split
    for sp in ok:
        if tiles * sp <= (_WAVES if waves is None else waves) * nsm:
            split = sp
    return bm, bn, split, k_tiles // split


_PLAN_CACHE = {}
_T_OVH = 2.0
_T_SLOTS = 3


def _balance(jobs, nsm, slots=None):
    """Makespan of CTA costs dispatched in launch order: each CTA goes to the SM whose slot frees earliest (lowest index on ties, _T_SLOTS resident CTAs per SM), and an SM works through its resident CTAs' tensor work in turn."""
    import heapq

    if slots is None:
        slots = _T_SLOTS
    free = [(0.0, i) for i in range(nsm)]
    heapq.heapify(free)
    pend = [[] for _ in range(nsm)]
    load = [0.0] * nsm
    mk = 0.0
    for dur in jobs:
        t, i = heapq.heappop(free)
        p = [f for f in pend[i] if f > t]
        fin = max(load[i], t) + dur
        load[i] = fin
        p.append(fin)
        p.sort()
        pend[i] = p
        mk = max(mk, fin)
        heapq.heappush(free, (t if len(p) < slots else p[0], i))
    return mk


def _balance_ll(jobs, nsm):
    """Greedy least-loaded assignment of CTA costs to nsm SMs: the makespan (a standalone launch whose CTAs are few and latency-bound: fewer, longer CTAs win ties)."""
    import heapq

    h = [(0.0, i) for i in range(nsm)]
    heapq.heapify(h)
    for dur in jobs:
        load, i = heapq.heappop(h)
        heapq.heappush(h, (load + dur, i))
    return max(load for load, _ in h)


def _plan_t(mrows, n, k_total, nsm, batched):
    """TGemm split-K plan (64 x 64 tiles, any divisor of the k-tile count): the split whose greedy per-SM load (every CTA costs its k-tiles + _T_OVH) is smallest; ties -> fewer CTAs (fewer split-K atomics)."""
    key = ("t", mrows, n, k_total, nsm, batched)
    r = _PLAN_CACHE.get(key)
    if r is None:
        bm, bn = 64, 64
        tiles = ((mrows + bm - 1) // bm) * ((NB // bn) * 8 if batched else n // bn)
        k_tiles = k_total // 32
        best = None
        for sp in range(1, k_tiles + 1):
            if k_tiles % sp or (k_tiles // sp) % 2:
                continue
            kpc = k_tiles // sp
            cand = (_balance_ll([kpc + _T_OVH] * (tiles * sp), nsm), tiles * sp, sp)
            if best is None or cand < best:
                best = cand
        r = (bm, bn, best[2], k_tiles // best[2])
        _PLAN_CACHE[key] = r
    return r


def _plan_fused(mrows, d_, nsm):
    """G1's split and the CTA order of the fused G1 + W' fold launch (TGemm): the G1 CTAs and the 256 fold CTAs of HD / 32 k-tiles are dispatched (in either order) over the SMs by _balance; the (split, order) with the smallest modelled makespan wins -> (bm, bn, split, k-tiles per CTA, fold_first)."""
    key = ("f", mrows, d_, nsm)
    r = _PLAN_CACHE.get(key)
    if r is None:
        tiles = ((mrows + 63) // 64) * (d_ // 64)
        k_tiles = d_ // 32
        fold = [HD // 32 + _T_OVH] * (((2 * HD) // 64) * (NB // 64) * 8)
        best = None
        for sp in range(1, k_tiles + 1):
            if k_tiles % sp or (k_tiles // sp) % 2:
                continue
            kpc = k_tiles // sp
            g1 = [kpc + _T_OVH] * (tiles * sp)
            for fold_first in (True, False):
                jobs = fold + g1 if fold_first else g1 + fold
                cand = (_balance(jobs, nsm), tiles * sp, sp, fold_first)
                if best is None or cand < best:
                    best = cand
        r = (64, 64, best[2], k_tiles // best[2], best[3])
        _PLAN_CACHE[key] = r
    return r


def _mk_fgemm(bm, bn, epi, batched, split, bk):
    """The fp32-operand GEMM object of kind GK."""
    if GK == "t":
        return TGemm(bm, bn, _TWM, _TWN, epi, batched, split, False, bk, TG_STAGES)
    return SGemm(bm, bn, _SWM, _SWN, epi, batched, split, False, bk)


def _dummy(dtype, shape, dev):
    """A never-accessed placeholder argument of the right rank / dtype (compile-time-disabled code paths)."""
    return torch.empty(1, dtype=dtype, device=dev).as_strided(shape, (0,) * len(shape))


def _gemm(tag, a, b_nk, c, aux, row, k_total, epi, batched, nsm, plan=None, planes=None, bk=32):
    bm, bn, split, kt = (
        plan if plan is not None else _plan(a.shape[0], c.shape[1], k_total, nsm, batched)
    )
    kt = kt * 32 // bk
    pout = planes is not None
    p = planes if pout else _dummy(torch.uint32, (3, 1, 1), a.device)
    sg = USE_SG and not pout
    if not (kt % 2 == 0 and kt >= 2):
        raise AssertionError("PGemm / TGemm run an even number (>= 2) of k-tiles per CTA")

    key = ("pgemm", tag, bm, bn, epi, batched, split, pout, bk, sg, GK)
    fn = _compiled.get(key)
    if fn is None:
        if _COMPILE_ONLY:
            print("compiling", key, flush=True)
        g = (
            _mk_fgemm(bm, bn, epi, batched, split, bk)
            if sg
            else PGemm(bm, bn, _WM, _WN, epi, batched, split, pout, bk)
        )
        fn = cute.compile(
            g,
            _dyn(a, 16, 4),
            _dyn(b_nk, 16, 4),
            _dyn(c, 16, 4),
            _dyn(p, 4),
            _dyn(aux, 16, 4),
            _dyn(row, 4),
            Int32(kt),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    if not _COMPILE_ONLY:
        fn(a, b_nk, c, p, aux, row, kt)


_QS = 2
BIG_M = 1024
QCFG_BIG = (128, 128, 2, 4, 2)
HCFG = (128, 128, 2, 4, 3)
HCFG1 = (128, 128, 2, 4, 3)
HCFG2 = (128, 128, 2, 4, 3)
HCFG3 = (128, 128, 2, 4, 3)
HG_CTAS_PER_SM = 1
HG_NOPIPE = ()
_FOLD_MIN = 128
USE_SG = True
GK = "t"
TG_MIN_BLOCKS = 3
TG_STAGES = 2
_TWM, _TWN = 2, 2
_SWM, _SWN = 2, 4
SG_MIN_BLOCKS = 2
_FBK = 16
_WAVES = 2
K1_MIN_CTAS = 4


def _qgemm(tag, a3, b3, c, planes, aux, row, k_total, epi, cfg=(64, 64, 2, 2, _QS)):
    """QGemm on pre-split planes: a3 (M, K, 3) bf16, b3 (N, K, 3) bf16 (N contiguous); cfg = (bm, bn, wm, wn, stages)."""
    pout = planes is not None
    p = planes if pout else _dummy(torch.uint32, (3, 1, 1), a3.device)
    key = ("qgemm", tag, epi, pout, cfg)
    fn = _compiled.get(key)
    if fn is None:
        if _COMPILE_ONLY:
            print("compiling", key, flush=True)
        g = QGemm(*cfg[:4], cfg[4], epi, pout)
        fn = cute.compile(
            g,
            _dyn(a3, 16, 8),
            _dyn(b3, 16, 8),
            _dyn(c, 16, 4),
            _dyn(p, 4),
            _dyn(aux, 16, 4),
            _dyn(row, 4),
            Int32(k_total // 32),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    if not _COMPILE_ONLY:
        fn(a3, b3, c, p, aux, row, k_total // 32)


def _fused_g1_fold(a1, b1, c1, row, k1_total, plan1, af, bf, cf, auxf, planf, fold_first=False):
    """G1 (split-K, row-masked) and the fp32 W' fold (batched readouts, BK = _FBK) in one launch."""
    bm1, bn1, sp1, kt1 = plan1
    bmf, bnf, spf, ktf = planf
    fbk = 32 if USE_SG else _FBK
    ktf = ktf * 32 // fbk
    dev = a1.device
    pd = _dummy(torch.uint32, (3, 1, 1), dev)
    key = ("fused_g1_fold", bm1, bn1, sp1, bmf, bnf, spf, fbk, USE_SG, GK, fold_first)
    fn = _compiled.get(key)
    if fn is None:
        if _COMPILE_ONLY:
            print("compiling", key, flush=True)
        if USE_SG:
            g1 = _mk_fgemm(bm1, bn1, EPI_ROWMASK, False, sp1, 32)
            gf = _mk_fgemm(bmf, bnf, EPI_PLAIN, True, spf, fbk)
        else:
            g1 = PGemm(bm1, bn1, _WM, _WN, EPI_ROWMASK, False, sp1, False, 32)
            gf = PGemm(bmf, bnf, _WM, _WN, EPI_PLAIN, True, spf, False, fbk)
        if fold_first:
            fz = FusedPP(gf, g1)
            fn = cute.compile(
                fz,
                _dyn(af, 16, 4),
                _dyn(bf, 16, 4),
                _dyn(cf, 16, 4),
                _dyn(pd, 4),
                _dyn(auxf, 16, 4),
                _dyn(row, 4),
                Int32(ktf),
                _dyn(a1, 16, 4),
                _dyn(b1, 16, 4),
                _dyn(c1, 16, 4),
                _dyn(pd, 4),
                _dyn(c1, 16, 4),
                _dyn(row, 4),
                Int32(kt1),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
        else:
            fz = FusedPP(g1, gf)
            fn = cute.compile(
                fz,
                _dyn(a1, 16, 4),
                _dyn(b1, 16, 4),
                _dyn(c1, 16, 4),
                _dyn(pd, 4),
                _dyn(c1, 16, 4),
                _dyn(row, 4),
                Int32(kt1),
                _dyn(af, 16, 4),
                _dyn(bf, 16, 4),
                _dyn(cf, 16, 4),
                _dyn(pd, 4),
                _dyn(auxf, 16, 4),
                _dyn(row, 4),
                Int32(ktf),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
        _compiled[key] = fn
    if not _COMPILE_ONLY:
        if fold_first:
            fn(af, bf, cf, pd, auxf, row, ktf, a1, b1, c1, pd, c1, row, kt1)
        else:
            fn(a1, b1, c1, pd, c1, row, kt1, af, bf, cf, pd, auxf, row, ktf)


def _foldp(af, bf, cf_dummy, pf, auxf, row, planf):
    """The plane-emitting W' fold (PGemm, BK = _FBK) as its own launch (the big-M path)."""
    bmf, bnf, spf, ktf = planf
    ktf = ktf * 32 // _FBK
    dev = af.device
    _dummy(torch.uint32, (3, 1, 1), dev)
    key = ("foldp", bmf, bnf, spf, _FBK)
    fn = _compiled.get(key)
    if fn is None:
        gf = PGemm(bmf, bnf, _WM, _WN, EPI_PLAIN, True, spf, True, _FBK)
        fn = cute.compile(
            gf,
            _dyn(af, 16, 4),
            _dyn(bf, 16, 4),
            _dyn(cf_dummy, 16, 4),
            _dyn(pf, 4),
            _dyn(auxf, 16, 4),
            _dyn(row, 4),
            Int32(ktf),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    if not _COMPILE_ONLY:
        fn(af, bf, cf_dummy, pf, auxf, row, ktf)


def _fold32(af, bf, cf, auxf, row, planf):
    """The fp32 W' fold (PGemm batched, BK = _FBK) as its own launch: cf (2 HD, 8 NB) fp32."""
    bmf, bnf, spf, ktf = planf
    fbk = 32 if USE_SG else _FBK
    ktf = ktf * 32 // fbk
    pd = _dummy(torch.uint32, (3, 1, 1), af.device)
    key = ("fold32", bmf, bnf, spf, fbk, USE_SG, GK)
    fn = _compiled.get(key)
    if fn is None:
        gf = (
            _mk_fgemm(bmf, bnf, EPI_PLAIN, True, spf, fbk)
            if USE_SG
            else PGemm(bmf, bnf, _WM, _WN, EPI_PLAIN, True, spf, False, fbk)
        )
        fn = cute.compile(
            gf,
            _dyn(af, 16, 4),
            _dyn(bf, 16, 4),
            _dyn(cf, 16, 4),
            _dyn(pd, 4),
            _dyn(auxf, 16, 4),
            _dyn(row, 4),
            Int32(ktf),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    if not _COMPILE_ONLY:
        fn(af, bf, cf, pd, auxf, row, ktf)


def _hgemm(tag, a2, b2, c, planes, aux, row, rs, cs, u, k_total, epi, cfg):
    """HGemm on fp16 hi / lo planes: a2 (M, K, 2), b2 (N, K, 2) (N contiguous); cfg = (bm, bn, wm, wn, stages)."""
    pout = planes is not None
    p = planes if pout else _dummy(torch.uint32, (2, 1, 1), a2.device)
    key = ("hgemm", tag, epi, pout, cfg)
    fn = _compiled.get(key)
    if fn is None:
        cls = type("HGemm_%s_%dx%d_w%dx%d_s%d" % ((tag,) + tuple(cfg)), (HGemm,), {})
        g = cls(*cfg[:4], cfg[4], epi, pout, tag not in HG_NOPIPE)
        fn = cute.compile(
            g,
            _dyn(a2, 16, 8),
            _dyn(b2, 16, 8),
            _dyn(c, 16, 4),
            _dyn(p, 4),
            _dyn(aux, 16, 4),
            _dyn(row, 4),
            _dyn(rs, 4),
            _dyn(cs, 4),
            _dyn(u, 4),
            Int32(k_total // 32),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    ntiles = ((int(a2.shape[0]) + cfg[0] - 1) // cfg[0]) * (int(c.shape[1]) // cfg[1])
    nctas = min(ntiles, _num_sms(a2.device) * HG_CTAS_PER_SM)
    if not _COMPILE_ONLY:
        fn(a2, b2, c, p, aux, row, rs, cs, u, k_total // 32, nctas)


def _fused_qg1_foldp(a3, b3, c1, row, k1_total, af, bf, cf_dummy, pf, auxf, planf):
    """G1 on bf16 planes (QGemm) and the plane-emitting W' fold (PGemm, BK = _FBK) in one launch."""
    bmf, bnf, spf, ktf = planf
    ktf = ktf * 32 // _FBK
    dev = a3.device
    pd = _dummy(torch.uint32, (3, 1, 1), dev)
    key = ("fused_qg1_foldp", _QS, bmf, bnf, spf, _FBK)
    fn = _compiled.get(key)
    if fn is None:
        if _COMPILE_ONLY:
            print("compiling", key, flush=True)
        g1 = QGemm(64, 64, 2, 2, _QS, EPI_ROWMASK, False)
        gf = PGemm(bmf, bnf, _WM, _WN, EPI_PLAIN, True, spf, True, _FBK)
        fz = FusedPP(g1, gf)
        fn = cute.compile(
            fz,
            _dyn(a3, 16, 8),
            _dyn(b3, 16, 8),
            _dyn(c1, 16, 4),
            _dyn(pd, 4),
            _dyn(c1, 16, 4),
            _dyn(row, 4),
            Int32(k1_total // 32),
            _dyn(af, 16, 4),
            _dyn(bf, 16, 4),
            _dyn(cf_dummy, 16, 4),
            _dyn(pf, 4),
            _dyn(auxf, 16, 4),
            _dyn(row, 4),
            Int32(ktf),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    if not _COMPILE_ONLY:
        fn(a3, b3, c1, pd, c1, row, k1_total // 32, af, bf, cf_dummy, pf, auxf, row, ktf)


_NSM = {}
_WM, _WN = 2, 2


TILES_MIN_N = 4096


def _uses_tiles(nbr_dist, tile_rowptr, tile_cols):
    p, n = int(nbr_dist.shape[0]), int(nbr_dist.shape[1])
    t = (n + 127) // 128
    return (
        n >= TILES_MIN_N
        and tile_rowptr is not None
        and tile_cols is not None
        and tuple(tile_rowptr.shape) == (p, t + 1)
        and tuple(tile_cols.shape) == (p, t * t)
    )


def _num_sms(dev):
    n = _NSM.get(dev)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count if dev.type == "cuda" else 1
        _NSM[dev] = n
    return n


_LONG_RANGE_CUT: dict = {}


def _wide_check(nbr_dist, env_params, list_cutoff):
    """Wide-group-over-the-list mode (the sm100 contract): P = 1, M > 16, and every wide group's cutoff <= the list cutoff (the list holds every pair inside it): else the group would silently miss pairs."""
    p, n = int(nbr_dist.shape[0]), int(nbr_dist.shape[1])
    m = p * n
    if p != 1 or not 16 < m:
        raise ValueError(f"long_range_from_list: needs P=1 and M > 16 (got P={p}, M={m})")
    lc = float(list_cutoff)
    key = (env_params.data_ptr(), env_params._version, lc)
    if key not in _LONG_RANGE_CUT:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "long_range_from_list: the env_params check must run once outside graph capture"
            )
        cut = float(env_params.detach().reshape(-1, 3)[1:, 0].max())
        if not cut <= lc:
            raise ValueError(
                f"long_range_from_list: wide-group cutoff {cut} A exceeds the list cutoff {lc} A"
            )
        _LONG_RANGE_CUT[key] = cut


def _route_plan(m_, d_, nsm):
    """The HOST route of one owned-row ``run``: the GEMM path (bf16 planes / fp16 hi-lo big tiles / the TGemm-SGemm split-K plans), the fold and its order."""
    planes = m_ >= 512
    big = m_ >= BIG_M and d_ % 128 == 0
    qcfg = QCFG_BIG if big else (64, 64, 2, 2, _QS)
    fold = m_ >= _FOLD_MIN
    fold_first = False
    if USE_SG and not planes:
        if fold:
            pf_ = _plan_fused(m_, d_, nsm)
            p1 = pf_[:4]
            fold_first = pf_[4]
        else:
            p1 = _plan_t(m_, d_, d_, nsm, False)
        p2 = _plan_t(m_, 2 * HD, d_, nsm, False)
        if fold:
            p3 = _plan_t(m_, 8 * NB, 2 * HD, nsm, False)
            p4 = None
        else:
            p3 = _plan_t(m_, 8 * HD, 2 * HD, nsm, False)
            p4 = _plan_t(m_, 8 * NB, HD, nsm, True)
    else:
        p1 = _plan(m_, d_, d_, nsm, False, 2 if fold else None)
        p2 = _plan(m_, 2 * HD, d_, nsm, False)
        if fold:
            p3 = _plan(m_, 8 * NB, 2 * HD, nsm, False)
            p4 = None
        else:
            p3 = _plan(m_, 8 * HD, 2 * HD, nsm, False)
            p4 = _plan(m_, 8 * NB, HD, nsm, True)
    if planes:
        p1 = p2 = p3 = (64, 64, 1, 0)
    splits = (p1[2] > 1, p2[2] > 1, (not fold) and p3[2] > 1, (p3 if fold else p4)[2] > 1)
    return {
        "planes": planes,
        "big": big,
        "qcfg": qcfg,
        "fold": fold,
        "fold_first": fold_first,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
        "splits": splits,
        "sg": bool(USE_SG and not planes),
    }


def route_name(r):
    """A short name of ``_route_plan``'s route."""
    f = ["h16_big" if r["big"] else ("planes" if r["planes"] else ("tgemm" if r["sg"] else "gemm"))]
    f += ["fold" + ("_first" if r["fold_first"] else "") if r["fold"] else "nofold"]
    f += [f"split{i + 1}" for i, sp in enumerate(r["splits"]) if sp]
    f += [
        f"g{i + 1}_{q[0]}x{q[1]}"
        for i, q in enumerate((r["p1"], r["p2"], r["p3"], r["p4"]))
        if q is not None and not r["planes"]
    ]
    return "+".join(f)


@torch.no_grad()
def run(
    dx0,
    dxn0,
    d_nbr_disp,
    dpos_acc,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    pos,
    cell,
    amask,
    sid,
    group_mask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    tile_rowptr,
    tile_cols,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    list_cutoff,
    owned_rows,
    row_off,
    pos_col,
    dpos,
    virial,
    forces,
    stress,
    dpos_col,
):
    if int(owned_rows) != 1:
        raise ValueError(f"owned_mode.run serves owned_rows = 1 only (got {owned_rows})")
    own = int(owned_rows) != 0
    long_range_from_list = own
    p_, n_, c_ = (int(s) for s in nbr_dist.shape)
    m_ = p_ * n_
    d_ = int(x0.shape[1])
    s_tot = int(cell.shape[0])
    dev = x0.device
    eps_f = float(eps)
    far = 2.0 * float(list_cutoff)

    f32 = torch.float32
    bf16 = torch.bfloat16
    u32 = torch.uint32
    nsm = _num_sms(dev)
    r = _route_plan(m_, d_, nsm)
    planes, big, qcfg, fold, fold_first = (
        r["planes"],
        r["big"],
        r["qcfg"],
        r["fold"],
        r["fold_first"],
    )
    p1, p2, p3, p4 = r["p1"], r["p2"], r["p3"], r["p4"]
    n_ddn, n_dhp, n_df, n_gq = m_ * d_, m_ * 2 * HD, (0 if fold else m_ * 8 * HD), m_ * 8 * NB
    n_dnp = 0 if planes else m_ * d_
    wsf = torch.empty(n_ddn + n_dhp + n_df + n_gq + 2 * n_dnp, dtype=f32, device=dev)
    o = 0
    ddn = wsf[o : o + n_ddn].view(m_, d_)
    o += n_ddn
    dhp = wsf[o : o + n_dhp].view(m_, 2 * HD)
    o += n_dhp
    df = wsf[o : o + n_df].view(m_, 8 * HD) if not fold else None
    o += n_df
    gq = wsf[o : o + n_gq].view(m_, 8 * NB)
    o += n_gq
    f16 = torch.float16
    h16 = big
    if h16:
        dnp = _dummy(f32, (m_, d_), dev)
        dp2 = _dummy(f32, (m_, d_), dev)
        dnpP = torch.empty(2, m_, d_, dtype=f16, device=dev)
        dp2P = torch.empty(2, m_, d_, dtype=f16, device=dev)
        dhpP = torch.empty(2, m_, 2 * HD, dtype=f16, device=dev)
        wnP = torch.empty(2, d_, d_, dtype=f16, device=dev)
        w2P = torch.empty(2, d_, 2 * HD, dtype=f16, device=dev)
        wfP = torch.empty(2, 2 * HD, 8 * NB, dtype=f16, device=dev)
        wf32 = torch.empty(2 * HD, 8 * NB, dtype=f32, device=dev)
        cinv = torch.empty(d_ + 2 * HD + 8 * NB, dtype=f32, device=dev)
        smax = torch.empty(d_ // CS_W + (2 * HD) // CS_W + (8 * NB) // CS_W, dtype=f32, device=dev)
        rsv = torch.empty(4, m_, dtype=f32, device=dev)
        dnpU, dp2U = dnpP.view(u32), dp2P.view(u32)
        wnU = w2U = _dummy(u32, (3, 1, 1), dev)
    elif planes:
        dnp = _dummy(f32, (m_, d_), dev)
        dp2 = _dummy(f32, (m_, d_), dev)
        dnpP = torch.empty(3, m_, d_, dtype=bf16, device=dev)
        dp2P = torch.empty(3, m_, d_, dtype=bf16, device=dev)
        dhpP = torch.empty(3, m_, 2 * HD, dtype=bf16, device=dev)
        wnP = torch.empty(3, d_, d_, dtype=bf16, device=dev)
        w2P = torch.empty(3, d_, 2 * HD, dtype=bf16, device=dev)
        wfP = torch.empty(3, 2 * HD, 8 * NB, dtype=bf16, device=dev)
        dnpU, dp2U, wnU, w2U = dnpP.view(u32), dp2P.view(u32), wnP.view(u32), w2P.view(u32)
    else:
        dnp = wsf[o : o + n_dnp].view(m_, d_)
        o += n_dnp
        dp2 = wsf[o : o + n_dnp].view(m_, d_)
        dnpU = dp2U = wnU = w2U = _dummy(u32, (3, 1, 1), dev)
    splits = [p1[2] > 1, p2[2] > 1, (not fold) and p3[2] > 1, (p3 if fold else p4)[2] > 1]
    ends = [n_ddn, n_ddn + n_dhp, n_ddn + n_dhp + n_df, n_ddn + n_dhp + n_df + n_gq]
    nz = max([e for e, sp in zip(ends, splits) if sp], default=0)
    wr = torch.empty(4, HD, NB, dtype=f32, device=dev)
    ws_dpos = torch.empty(m_, 3, dtype=torch.float64, device=dev)
    ws_row = torch.empty(m_, 9, dtype=torch.float64, device=dev)
    vflat = virial.view(-1)
    sflat = stress.view(-1)
    nc_ = int(dpos_col.shape[0])
    if own:
        wsd = torch.empty(nc_ * 3 + s_tot * 9, dtype=torch.float64, device=dev)
        ws_col = wsd[: nc_ * 3]
        vacc = wsd[nc_ * 3 :]
        zf = torch.empty(1, dtype=f32, device=dev)
        zd = wsd
    else:
        ws_col = torch.empty(1, dtype=torch.float64, device=dev)
        zf = dpos_col.view(-1)
        zd = torch.empty(1, dtype=torch.float64, device=dev)

    am_flat = amask.view(m_)
    wn = w_node[:, d_:]

    nv = (d_ + 2 * NT_ROW - 1) // (2 * NT_ROW)
    if h16:
        rs1, rs2, u2, iu2 = rsv[0], rsv[1], rsv[2], rsv[3]
        smax2 = smax[d_ // CS_W : d_ // CS_W + (2 * HD) // CS_W]
    else:
        rs1 = rs2 = u2 = iu2 = smax2 = torch.empty(1, dtype=f32, device=dev)
    k1 = _get(
        ("rowprep1", nv, planes, h16),
        _rowprep1,
        _dyn(dx0),
        _dyn(dxn0),
        _dyn(x0),
        _dyn(node_pre),
        _dyn(g_in0),
        _dyn(g_node),
        _dyn(am_flat, 4),
        _dyn(dnp),
        _dyn(dnpU, 4),
        Float32(eps_f),
        _dyn(ws_dpos, 8),
        _dyn(vflat),
        _dyn(sflat),
        _dyn(wr.view(-1)),
        _dyn(w_occ0),
        _dyn(w_mom0),
        _dyn(w_occ1),
        _dyn(w_mom1),
        _dyn(wsf),
        Int32(nz),
        _dyn(wn),
        _dyn(wnU, 4),
        _dyn(w_post2),
        _dyn(w2U, 4),
        _dyn(zf),
        _dyn(zd, 8),
        _dyn(rs1, 4),
        Int32(1),
        nv,
        planes,
        h16,
    )
    k1_blocks = max(m_, K1_MIN_CTAS * nsm)
    if not _COMPILE_ONLY:
        k1(
            dx0,
            dxn0,
            x0,
            node_pre,
            g_in0,
            g_node,
            am_flat,
            dnp,
            dnpU,
            eps_f,
            ws_dpos,
            vflat,
            sflat,
            wr.view(-1),
            w_occ0,
            w_mom0,
            w_occ1,
            w_mom1,
            wsf,
            nz,
            wn,
            wnU,
            w_post2,
            w2U,
            zf,
            zd,
            rs1,
            k1_blocks,
        )
    k3 = _get(
        ("rowprep2", nv, planes, h16),
        _rowprep2,
        _dyn(ddn),
        _dyn(p2_pre),
        _dyn(g_disp),
        _dyn(dp2),
        _dyn(dp2U, 4),
        Float32(eps_f),
        _dyn(rs2, 4),
        _dyn(u2, 4),
        _dyn(iu2, 4),
        _dyn(smax2, 4),
        nv,
        planes,
        h16,
    )
    occ2 = occ.view(m_, 2 * NB)
    if h16:
        planf = _plan(2 * HD, 8 * NB, HD, nsm, True)[:2] + (1, HD // 32)
        _fold32(w_post1, wr.permute(2, 1, 0), wf32, occ2, am_flat, planf)
        cn, c2, cf = cinv[:d_], cinv[d_ : d_ + 2 * HD], cinv[d_ + 2 * HD :]
        sn = smax[: d_ // CS_W]
        sf_ = smax[d_ // CS_W + (2 * HD) // CS_W :]
        wnPU, w2PU, wfPU = wnP.view(u32), w2P.view(u32), wfP.view(u32)
        kcs = _get(
            ("cs3",),
            _cs3,
            _dyn(wn),
            _dyn(wnPU, 4),
            _dyn(cn, 4),
            _dyn(sn, 4),
            _dyn(w_post2),
            _dyn(w2PU, 4),
            _dyn(c2, 4),
            _dyn(smax2, 4),
            _dyn(wf32),
            _dyn(wfPU, 4),
            _dyn(cf, 4),
            _dyn(sf_, 4),
        )
        if not _COMPILE_ONLY:
            kcs(wn, wnPU, cn, sn, w_post2, w2PU, c2, smax2, wf32, wfPU, cf, sf_)
        _hgemm(
            "g1",
            dnpP.permute(1, 2, 0),
            wnP.permute(2, 1, 0),
            ddn,
            None,
            ddn,
            am_flat,
            rs1,
            cn,
            rs1,
            d_,
            EPI_ROWMASK,
            HCFG1,
        )
        if not _COMPILE_ONLY:
            k3(ddn, p2_pre, g_disp, dp2, dp2U, eps_f, rs2, u2, iu2, smax2)
        _hgemm(
            "g2",
            dp2P.permute(1, 2, 0),
            w2P.permute(2, 1, 0),
            _dummy(f32, (m_, 2 * HD), dev),
            dhpP.view(u32),
            h_pre,
            am_flat,
            rs2,
            c2,
            u2,
            d_,
            EPI_DSILU,
            HCFG2,
        )
        _hgemm(
            "g3f",
            dhpP.permute(1, 2, 0),
            wfP.permute(2, 1, 0),
            gq,
            None,
            occ2,
            am_flat,
            iu2,
            cf,
            iu2,
            2 * HD,
            EPI_READOUT,
            HCFG3,
        )
    elif planes:
        kw = _get(("wprep",), _wprep, _dyn(wn), _dyn(wnU, 4), _dyn(w_post2), _dyn(w2U, 4))
        if not _COMPILE_ONLY:
            kw(wn, wnU, w_post2, w2U)
        planf = _plan(2 * HD, 8 * NB, HD, nsm, True)[:2] + (1, HD // 32)
        if big:
            _foldp(
                w_post1,
                wr.permute(2, 1, 0),
                _dummy(f32, (2 * HD, 8 * NB), dev),
                wfP.view(u32),
                occ2,
                am_flat,
                planf,
            )
            _qgemm(
                "g1",
                dnpP.permute(1, 2, 0),
                wnP.permute(2, 1, 0),
                ddn,
                None,
                ddn,
                am_flat,
                d_,
                EPI_ROWMASK,
                qcfg,
            )
        else:
            _fused_qg1_foldp(
                dnpP.permute(1, 2, 0),
                wnP.permute(2, 1, 0),
                ddn,
                am_flat,
                d_,
                w_post1,
                wr.permute(2, 1, 0),
                _dummy(f32, (2 * HD, 8 * NB), dev),
                wfP.view(u32),
                occ2,
                planf,
            )
        if not _COMPILE_ONLY:
            k3(ddn, p2_pre, g_disp, dp2, dp2U, eps_f, rs2, u2, iu2, smax2)
        _qgemm(
            "g2",
            dp2P.permute(1, 2, 0),
            w2P.permute(2, 1, 0),
            _dummy(f32, (m_, 2 * HD), dev),
            dhpP.view(u32),
            h_pre,
            am_flat,
            d_,
            EPI_DSILU,
            qcfg,
        )
        _qgemm(
            "g3f",
            dhpP.permute(1, 2, 0),
            wfP.permute(2, 1, 0),
            gq,
            None,
            occ2,
            am_flat,
            2 * HD,
            EPI_READOUT,
            qcfg,
        )
    else:
        if fold:
            wf = torch.empty(2 * HD, 8 * NB, dtype=f32, device=dev)
            _fused_g1_fold(
                dnp,
                wn.t(),
                ddn,
                am_flat,
                d_,
                p1,
                w_post1,
                wr.permute(2, 1, 0),
                wf,
                occ2,
                _plan(2 * HD, 8 * NB, HD, nsm, True)[:2] + (1, HD // 32),
                fold_first,
            )
        else:
            _gemm("g1", dnp, wn.t(), ddn, ddn, am_flat, d_, EPI_ROWMASK, False, nsm, p1)
        if not _COMPILE_ONLY:
            k3(ddn, p2_pre, g_disp, dp2, dp2U, eps_f, rs2, u2, iu2, smax2)
        _gemm("g2", dp2, w_post2.t(), dhp, h_pre, am_flat, d_, EPI_DSILU, False, nsm, p2)
        if fold:
            _gemm("g3f", dhp, wf.t(), gq, occ2, am_flat, 2 * HD, EPI_READOUT, False, nsm, p3)
        else:
            _gemm("g3", dhp, w_post1.t(), df, df, am_flat, 2 * HD, EPI_PLAIN, False, nsm, p3)
            _gemm("g4", df, wr.permute(2, 1, 0), gq, occ2, am_flat, HD, EPI_READOUT, True, nsm, p4)

    tiles = _uses_tiles(nbr_dist, tile_rowptr, tile_cols) and not long_range_from_list
    trp, tcl = (tile_rowptr, tile_cols) if tiles else (amask, amask)
    if own:
        k7o = _get(
            ("moments_own",),
            _moments_own,
            _dyn(gq),
            _dyn(d_nbr_disp),
            _dyn(dpos_acc),
            _dyn(pos),
            _dyn(amask, 4),
            _dyn(sid, 4),
            _dyn(group_mask),
            _dyn(nbr_disp),
            _dyn(nbr_dist),
            _dyn(nbr_col, 4),
            _dyn(rbf_centers),
            _dyn(rbf_widths),
            _dyn(env_params),
            Float32(far),
            _dyn(ws_dpos, 8),
            _dyn(ws_row, 8),
            _dyn(ws_col, 8),
        )
        if not _COMPILE_ONLY:
            k7o(
                gq,
                d_nbr_disp,
                dpos_acc,
                pos,
                amask,
                sid,
                group_mask,
                nbr_disp,
                nbr_dist,
                nbr_col,
                rbf_centers,
                rbf_widths,
                env_params,
                far,
                ws_dpos,
                ws_row,
                ws_col,
            )
        k8o = _get(
            ("finish_own",),
            _finish_own,
            _dyn(ws_dpos, 8),
            _dyn(ws_row, 8),
            _dyn(amask, 4),
            _dyn(sid, 4),
            _dyn(dpos),
            _dyn(forces),
            _dyn(ws_col, 8),
            _dyn(dpos_col.view(-1)),
            _dyn(vacc, 8),
            _dyn(vflat),
            Int32(1),
        )
        fo_blocks = max((m_ + NT_FO - 1) // NT_FO, 2 * nsm)
        if not _COMPILE_ONLY:
            k8o(
                ws_dpos,
                ws_row,
                amask,
                sid,
                dpos,
                forces,
                ws_col,
                dpos_col.view(-1),
                vacc,
                vflat,
                fo_blocks,
            )
        return
    k7 = _get(
        ("moments", bool(long_range_from_list), tiles, own),
        _moments,
        _dyn(gq),
        _dyn(d_nbr_disp),
        _dyn(dpos_acc),
        _dyn(pos),
        _dyn(amask, 4),
        _dyn(sid, 4),
        _dyn(group_mask),
        _dyn(nbr_disp),
        _dyn(nbr_dist),
        _dyn(nbr_col, 4),
        _dyn(rbf_centers),
        _dyn(rbf_widths),
        _dyn(env_params),
        Float32(far),
        _dyn(ws_dpos, 8),
        _dyn(ws_row, 8),
        _dyn(trp, 4),
        _dyn(tcl, 4),
        _dyn(ws_col, 8),
        bool(long_range_from_list),
        tiles,
        own,
    )
    if not _COMPILE_ONLY:
        k7(
            gq,
            d_nbr_disp,
            dpos_acc,
            pos,
            amask,
            sid,
            group_mask,
            nbr_disp,
            nbr_dist,
            nbr_col,
            rbf_centers,
            rbf_widths,
            env_params,
            far,
            ws_dpos,
            ws_row,
            trp,
            tcl,
            ws_col,
        )
    if own:
        k8o = _get(
            ("finish_own",),
            _finish_own,
            _dyn(ws_dpos, 8),
            _dyn(ws_row, 8),
            _dyn(amask, 4),
            _dyn(sid, 4),
            _dyn(dpos),
            _dyn(forces),
            _dyn(ws_col, 8),
            _dyn(dpos_col.view(-1)),
            _dyn(vacc, 8),
            _dyn(vflat),
            Int32(1),
        )
        fo_blocks = max((m_ + NT_FO - 1) // NT_FO, 2 * nsm)
        if not _COMPILE_ONLY:
            k8o(
                ws_dpos,
                ws_row,
                amask,
                sid,
                dpos,
                forces,
                ws_col,
                dpos_col.view(-1),
                vacc,
                vflat,
                fo_blocks,
            )
        return
    nt_fin = 64 if n_ <= 64 else (128 if n_ <= 128 else 256)
    k8 = _get(
        ("finish", nt_fin),
        _finish,
        _dyn(ws_dpos, 8),
        _dyn(ws_row, 8),
        _dyn(amask, 4),
        _dyn(sid, 4),
        _dyn(dpos),
        _dyn(forces),
        _dyn(cell),
        _dyn(virial),
        _dyn(stress),
        nt_fin,
        nt_fin.bit_length() - 1,
    )
    if not _COMPILE_ONLY:
        k8(ws_dpos, ws_row, amask, sid, dpos, forces, cell, virial, stress)
