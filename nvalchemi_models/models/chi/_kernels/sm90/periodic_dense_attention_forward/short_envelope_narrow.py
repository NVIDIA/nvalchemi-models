# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import from_dlpack

F32 = Float32
I32 = Int32

DH = 128
RT = 128
CT = 32
LCAP = 32 * CT
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
EMPTY = -1.0e30


@cute.jit
def _fmax(a, b):
    return a if a > b else b


@cute.jit
def _tanh_pos(y):
    return 1.0 - 2.0 * cute.arch.rcp_approx(cute.math.exp2(2.0 * y * LOG2E, fastmath=True) + 1.0)


@cute.jit
def _cap(x):
    a = x if x >= 0.0 else -x
    mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
    sat = mag if x > 0.0 else -mag
    return x if a <= CAP_KNEE else sat


@cute.jit
def _ld4(addr, frag):
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((4,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _ld1(addr):
    return cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,))
    )[0]


@cute.jit
def _low_bit(m):
    """Index of the lowest set bit of a nonzero Int32."""
    return 31 - Int32(cute.arch.clz(m & (Int32(0) - m)))


@cute.kernel
def _mask_kernel(
    mrp: cute.Tensor, mlb: cute.Tensor, moff: cute.Tensor, mpair: cute.Tensor, mmeta: cute.Tensor
):
    tidx, _, _ = cute.arch.thread_idx()
    gb, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NL = mpair.shape[0]
    P = mpair.shape[1]
    CAPT = mmeta.shape[1]
    TR1 = mrp.shape[2]
    g = gb % CAPT
    z = gb // CAPT
    smem = cutlass.utils.SmemAllocator()
    sE = smem.allocate_tensor(Int32, cute.make_layout((RT,)), 16)
    sS = smem.allocate_tensor(Int32, cute.make_layout((RT,)), 16)
    sR = smem.allocate_tensor(Int32, cute.make_layout((RT,)), 16)
    sE[tidx] = Int32(0)
    sS[tidx] = Int32(0)
    sR[tidx] = Int32(0)
    cute.arch.barrier()
    if z < NL * P:
        li = z // P
        pk = z % P
        if g < mrp[li, pk, TR1 - 1]:
            lo = Int32(moff[li, pk, g])
            hi = Int32(moff[li, pk, g + 1])
            for e in cutlass.range(lo + tidx, hi, RT, unroll=1):
                pr = mpair[li, pk, e]
                rr = pr >> 5
                cute.arch.atomic_or(sE.iterator + rr, Int32(1) << (pr & 31))
                rprev = Int32(-1)
                if e > lo:
                    rprev = mpair[li, pk, e - 1] >> 5
                if rr != rprev:
                    sS[rr] = e
                rnext = Int32(-1)
                if e + 1 < hi:
                    rnext = mpair[li, pk, e + 1] >> 5
                if rr != rnext:
                    sR[rr] = e + 1
    cute.arch.barrier()
    if z < NL * P:
        li = z // P
        pk = z % P
        if g < mrp[li, pk, TR1 - 1]:
            warp = tidx // 32
            lane = tidx % 32
            tb = mlb.iterator.toint() + 4 * (
                Int64(li) * mlb.stride[0]
                + Int64(pk) * mlb.stride[1]
                + Int64(g) * mlb.stride[2]
                + Int64(lane)
            )
            mine = Int32(0)
            for it in cutlass.range_constexpr(4):
                v8 = cute.make_rmem_tensor((8,), F32)
                for u in cutlass.range_constexpr(8):
                    rr = 32 * warp + 8 * it + u
                    v8[u] = _ld1(tb + 4 * Int64(rr) * mlb.stride[3])
                for u in cutlass.range_constexpr(8):
                    bal = cute.arch.vote_ballot_sync(v8[u] > F32(0.5 * EMPTY))
                    if lane == 8 * it + u:
                        mine = bal
            r = 32 * warp + lane
            ev = sE[r]
            md = cute.make_rmem_tensor((4,), Int32)
            md[0] = mine | ev
            md[1] = ev
            md[2] = sS[r]
            md[3] = sR[r]
            cute.autovec_copy(md, cute.local_tile(mmeta[z, g, r, None], (4,), (0,)))


@cute.kernel
def _sp_kernel(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mmeta: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    HPWc: cutlass.Constexpr,
    Bc: cutlass.Constexpr,
    SPLc: cutlass.Constexpr,
    WPBc: cutlass.Constexpr,
):
    LPH = 32 // HPWc
    NU = HPWc
    LGL = {32: 5, 16: 4, 8: 3, 4: 2}[LPH]
    tidx, _, _ = cute.arch.thread_idx()
    bx, hg, z = cute.arch.block_idx()
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    li = z // P
    pk = z % P
    lane = tidx % 32
    warp = tidx // 32
    hh = lane // LPH
    dc = lane % LPH
    RPB = WPBc // SPLc
    i = bx * RPB + warp // SPLc
    sp = warp % SPLc
    NX = NU * 4 + 1
    smem = cutlass.utils.SmemAllocator()
    sL = smem.allocate_tensor(Int32, cute.make_layout((WPBc, LCAP), stride=(LCAP, 1)), 16)
    sX = smem.allocate_tensor(
        F32, cute.make_layout((WPBc if SPLc > 1 else 1, 32, NX), stride=(32 * NX, NX, 1)), 16
    )
    m1 = mprm[li, 1, 3]
    m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
    mref2 = m_ref * LOG2E
    cute.arch.griddepcontrol_wait()
    h = hg * HPWc + hh
    acc = cute.make_rmem_tensor((NU * 4,), F32)
    acc.fill(0.0)
    lsum = F32(0.0)
    if i < N:
        a = i // RT
        r = i % RT
        r32 = r * CT
        hc = h if h < HD else HD - 1
        qbase = mq.iterator.toint()
        kbase = mk.iterator.toint()
        vbase = mv.iterator.toint()
        qr = cute.make_rmem_tensor((NU * 4,), F32)
        qo = (
            Int64(li) * mq.stride[0]
            + Int64(pk) * mq.stride[1]
            + Int64(hc) * mq.stride[2]
            + Int64(i) * mq.stride[3]
            + Int64(4 * dc)
        )
        for u in cutlass.range_constexpr(NU):
            _ld4(
                qbase + 4 * (qo + 4 * LPH * u),
                cute.make_tensor(qr.iterator + 4 * u, cute.make_layout(4)),
            )
        kb0 = kbase + 4 * (
            Int64(li) * mk.stride[0]
            + Int64(pk) * mk.stride[1]
            + Int64(hc) * mk.stride[2]
            + Int64(4 * dc)
        )
        vb0 = vbase + 4 * (
            Int64(li) * mv.stride[0]
            + Int64(pk) * mv.stride[1]
            + Int64(hc) * mv.stride[2]
            + Int64(4 * dc)
        )
        sk3 = Int64(4) * mk.stride[3]
        sv3 = Int64(4) * mv.stride[3]
        lbb0 = mlb.iterator.toint() + 4 * (
            Int64(li) * mlb.stride[0] + Int64(pk) * mlb.stride[1] + Int64(r) * mlb.stride[3]
        )
        slb2 = Int64(4) * mlb.stride[2]
        kr = cute.make_rmem_tensor((Bc * NU * 4,), F32)
        vr = cute.make_rmem_tensor((Bc * NU * 4,), F32)
        lbs = cute.make_rmem_tensor((Bc,), F32)
        eps = cute.make_rmem_tensor((Bc,), Int32)
        ets = cute.make_rmem_tensor((Bc,), F32)
        ebs = cute.make_rmem_tensor((Bc,), F32)
        rp_lo = mrp[li, pk, a]
        rp_hi = mrp[li, pk, a + 1]
        for gb in cutlass.range(rp_lo, rp_hi, 32, unroll=1):
            gl = gb + lane
            mlv = Int32(0)
            mev = Int32(0)
            colv = Int32(0)
            rsv = Int32(0)
            rev = Int32(0)
            if gl < rp_hi:
                md = cute.make_rmem_tensor((4,), Int32)
                cute.autovec_copy(cute.local_tile(mmeta[z, gl, r, None], (4,), (0,)), md)
                mlv = md[0]
                mev = md[1]
                colv = mcols[li, pk, gl] * CT
                rsv = md[2]
                rev = md[3]
            cnt = Int32(cute.arch.popc(mlv))
            incl = cnt
            for s in cutlass.range_constexpr(5):
                tu = cute.arch.shuffle_sync_up(incl, 1 << s)
                if lane >= (1 << s):
                    incl = incl + tu
            L = cute.arch.shuffle_sync(incl, 31)
            if L > 0:
                k = incl - cnt
                m = mlv
                while m != Int32(0):
                    c = _low_bit(m)
                    sL[warp, k] = (lane << 5) | c
                    m = m & (m - 1)
                    k = k + 1
                cute.arch.sync_warp()
                for p0 in cutlass.range(sp * Bc, L, SPLc * Bc, unroll=1):
                    bands = []
                    cs = []
                    oks = []
                    for b in cutlass.range_constexpr(Bc):
                        p = p0 + b
                        ok = p < L
                        key = sL[warp, p if ok else L - 1]
                        t = key >> 5
                        c = key & 31
                        col = cute.arch.shuffle_sync(colv, t)
                        me_t = cute.arch.shuffle_sync(mev, t)
                        rs_t = cute.arch.shuffle_sync(rsv, t)
                        re_t = cute.arch.shuffle_sync(rev, t)
                        j = col + c
                        lbs[b] = _ld1(lbb0 + Int64(gb + t) * slb2 + Int64(4 * c))
                        ko = kb0 + Int64(j) * sk3
                        vo = vb0 + Int64(j) * sv3
                        for u in cutlass.range_constexpr(NU):
                            _ld4(
                                ko + 16 * LPH * u,
                                cute.make_tensor(
                                    kr.iterator + 4 * (b * NU + u), cute.make_layout(4)
                                ),
                            )
                        for u in cutlass.range_constexpr(NU):
                            _ld4(
                                vo + 16 * LPH * u,
                                cute.make_tensor(
                                    vr.iterator + 4 * (b * NU + u), cute.make_layout(4)
                                ),
                            )
                        band = ok & (((me_t >> c) & 1) != Int32(0))
                        eps[b] = Int32(-1)
                        ets[b] = F32(0.0)
                        ebs[b] = F32(0.0)
                        if band:
                            if rs_t + lane < re_t:
                                eps[b] = mpair[li, pk, rs_t + lane]
                                ets[b] = mt[li, pk, rs_t + lane]
                                ebs[b] = mb[li, pk, rs_t + lane]
                        bands.append((band, rs_t, re_t))
                        cs.append(c)
                        oks.append(ok)
                    for b in cutlass.range_constexpr(Bc):
                        d0 = qr[0] * kr[4 * b * NU + 0]
                        d1 = qr[1] * kr[4 * b * NU + 1]
                        d2 = qr[2] * kr[4 * b * NU + 2]
                        d3 = qr[3] * kr[4 * b * NU + 3]
                        for u in cutlass.range_constexpr(1, NU):
                            d0 = d0 + qr[4 * u + 0] * kr[4 * (b * NU + u) + 0]
                            d1 = d1 + qr[4 * u + 1] * kr[4 * (b * NU + u) + 1]
                            d2 = d2 + qr[4 * u + 2] * kr[4 * (b * NU + u) + 2]
                            d3 = d3 + qr[4 * u + 3] * kr[4 * (b * NU + u) + 3]
                        d = (d0 + d1) + (d2 + d3)
                        for s in cutlass.range_constexpr(LGL):
                            d = d + cute.arch.shuffle_sync_bfly(d, 1 << s)
                        x = d * scale
                        if cute.arch.vote_any_sync((x > CAP_KNEE) | (x < -CAP_KNEE)):
                            x = _cap(x)
                        c2 = x * LOG2E
                        pv = cute.math.exp2(c2 + lbs[b] - mref2, fastmath=True)
                        band, rs_t, re_t = bands[b]
                        if band:
                            tgt = r32 + cs[b]
                            hits = cute.arch.vote_ballot_sync(eps[b] == tgt)
                            while hits != Int32(0):
                                src = _low_bit(hits)
                                hits = hits & (hits - 1)
                                tt = cute.arch.shuffle_sync(ets[b], src)
                                bv = cute.arch.shuffle_sync(ebs[b], src)
                                pv = pv + cute.math.exp2(tt * c2 + bv - mref2, fastmath=True)
                            for eb in cutlass.range(rs_t + 32, re_t, 32, unroll=1):
                                e = eb + lane
                                pe = Int32(-1)
                                te = F32(0.0)
                                be = F32(0.0)
                                if e < re_t:
                                    pe = mpair[li, pk, e]
                                    te = mt[li, pk, e]
                                    be = mb[li, pk, e]
                                hits2 = cute.arch.vote_ballot_sync(pe == tgt)
                                while hits2 != Int32(0):
                                    src = _low_bit(hits2)
                                    hits2 = hits2 & (hits2 - 1)
                                    tt = cute.arch.shuffle_sync(te, src)
                                    bv = cute.arch.shuffle_sync(be, src)
                                    pv = pv + cute.math.exp2(tt * c2 + bv - mref2, fastmath=True)
                        pv = pv if oks[b] else F32(0.0)
                        lsum = lsum + pv
                        for u in cutlass.range_constexpr(NU * 4):
                            acc[u] = acc[u] + pv * vr[4 * b * NU + u]
                cute.arch.sync_warp()
    if const_expr(SPLc > 1):
        if i < N:
            for u in cutlass.range_constexpr(NU * 4):
                sX[warp, lane, u] = acc[u]
            sX[warp, lane, NU * 4] = lsum
        cute.arch.barrier()
        if i < N:
            if sp == 0:
                for s2 in cutlass.range_constexpr(1, SPLc):
                    for u in cutlass.range_constexpr(NU * 4):
                        acc[u] = acc[u] + sX[warp + s2, lane, u]
                    lsum = lsum + sX[warp + s2, lane, NU * 4]
    if i < N:
        if (h < HD) & (sp == 0):
            anyv = lsum > 0.0
            inv = (1.0 / lsum) if anyv else F32(0.0)
            obase = mo.iterator.toint()
            oo = (
                Int64(li) * mo.stride[0]
                + Int64(pk) * mo.stride[1]
                + Int64(i) * mo.stride[2]
                + Int64(h) * mo.stride[3]
                + Int64(4 * dc)
            )
            for u in cutlass.range_constexpr(NU):
                o4 = cute.make_rmem_tensor((4,), F32)
                for w in cutlass.range_constexpr(4):
                    o4[w] = acc[4 * u + w] * inv
                cute.autovec_copy(
                    o4,
                    cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            obase + 4 * (oo + 4 * LPH * u),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((4,)),
                    ),
                )
            if dc == 0:
                mlse[li, pk, h, i] = (
                    (m_ref + cute.math.log(_fmax(lsum, F32(1e-30)))) if anyv else F32(0.0)
                )


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mmeta: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    stream: cuda.CUstream,
    HPWc: cutlass.Constexpr,
    MINBc: cutlass.Constexpr,
    Bc: cutlass.Constexpr,
    SPLc: cutlass.Constexpr,
    WPBc: cutlass.Constexpr,
):
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    CAPT = mmeta.shape[1]
    _mask_kernel(mrp, mlb, moff, mpair, mmeta).launch(
        grid=(NL * P * CAPT, 1, 1), block=(RT, 1, 1), stream=stream
    )
    RPB = WPBc // SPLc
    _sp_kernel(
        mq,
        mk,
        mv,
        mrp,
        mcols,
        mlb,
        mpair,
        mt,
        mb,
        mmeta,
        mprm,
        mo,
        mlse,
        scale,
        HPWc,
        Bc,
        SPLc,
        WPBc,
    ).launch(
        grid=((N + RPB - 1) // RPB, (HD + HPWc - 1) // HPWc, NL * P),
        block=(32 * WPBc, 1, 1),
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=MINBc,
    )


_COMPILED = {}
_SMS = {}


def _sm_count(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SMS[idx]


def _ct(t, ld, align=16, static=False):
    view = from_dlpack(t.detach(), assumed_align=align)
    return view if static else view.mark_layout_dynamic(leading_dim=ld)


def _config(Z, N, HD, sms):
    w1 = Z * N * ((HD + 3) // 4)
    spl = 4 if w1 < 8 * sms else (2 if w1 < 24 * sms else 1)
    if N == 1008 and HD == 4:
        spl = 2
    return 4, 1, 2, spl, 8


def setup(context):
    ax = context["axes"]
    dev = torch.device(context["device"])
    NL, P, CAPT = (int(ax[k]) for k in ("NL", "P", "CAPT"))
    shp = (NL * P, CAPT, RT)
    return {
        "state": {"meta": torch.empty((*shp, 4), dtype=torch.int32, device=dev)},
        "input_buffers": {},
    }


def run(
    q,
    k,
    v,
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
    state,
    o,
    lse,
):
    if int(periodic) != 1:
        raise NotImplementedError("periodic dense forward only (periodic = 1)")
    NL, P, HD, N, _ = (int(x) for x in q.shape)
    Z = NL * P
    CAPE = int(pt_pair.shape[2])
    static = HD == 4 and N == 1008 and CAPE == 15261
    args = (
        _ct(q, 4, static=static),
        _ct(k, 4, static=static),
        _ct(v, 4, static=static),
        _ct(pt_rowptr, 2, 4, static),
        _ct(pt_cols, 2, 4, static),
        _ct(pt_lb, 4, static=static),
        _ct(pt_off, 2, 8, static),
        _ct(pt_pair, 2, 4, static),
        _ct(pt_t, 2, 4, static),
        _ct(pt_b, 2, 4, static),
        _ct(state["meta"], 3, static=static),
        _ct(params, 2, 4, static),
        _ct(o, 4, static=static),
        _ct(lse, 3, 4, static),
    )
    scal = (F32(float(scale)),)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    hpw, bpr, minb, spl, wpb = _config(Z, N, HD, _sm_count(q.device))
    raw = (
        q,
        k,
        v,
        pt_rowptr,
        pt_cols,
        pt_lb,
        pt_off,
        pt_pair,
        pt_t,
        pt_b,
        state["meta"],
        params,
        o,
        lse,
    )
    layout_key = (
        tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in raw) if static else None
    )
    key = ("sp2", hpw, minb, bpr, spl, wpb, layout_key)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, *scal, stream, hpw, minb, bpr, spl, wpb)
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
