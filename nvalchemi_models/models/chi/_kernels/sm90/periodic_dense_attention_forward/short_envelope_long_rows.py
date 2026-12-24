# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import from_dlpack

F32 = Float32
I32 = Int32

DH = 128
RT = 128
CT = 32
WPB = 5
HPW = 4
MINB = 4
TB = 4
GRP_T = 256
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
def _wsum(x):
    for s in cutlass.range_constexpr(5):
        x = x + cute.arch.shuffle_sync_bfly(x, 1 << s)
    return x


@cute.jit
def _wor(x):
    for s in cutlass.range_constexpr(5):
        x = x | cute.arch.shuffle_sync_bfly(x, 1 << s)
    return x


@cute.jit
def _ld4(addr, frag):
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((4,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.kernel
def _grp_kernel(moff: cute.Tensor, mpair: cute.Tensor, mgrp: cute.Tensor, QB: I32):
    tidx, _, _ = cute.arch.thread_idx()
    gb, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NL = mpair.shape[0]
    P = mpair.shape[1]
    CAPT = mgrp.shape[1]
    qb = gb % QB
    zg = gb // QB
    g = zg % CAPT
    z = zg // CAPT
    if z < NL * P:
        li = z // P
        pk = z % P
        lo = Int32(moff[li, pk, g])
        hi = Int32(moff[li, pk, g + 1])
        ch = (hi - lo + QB - 1) // QB
        a0 = lo + qb * ch
        a1 = a0 + ch
        a1 = a1 if a1 < hi else hi
        for e in cutlass.range(a0 + tidx, a1, GRP_T, unroll=1):
            gr = mpair[li, pk, e] >> 9
            gp = Int32(-1)
            if e > lo:
                gp = mpair[li, pk, e - 1] >> 9
            if gr != gp:
                for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                    mgrp[z, g, k] = e
        if qb == QB - 1:
            if tidx == 0:
                gl = Int32(-1)
                if hi > lo:
                    gl = mpair[li, pk, hi - 1] >> 9
                for k in cutlass.range(gl + 1, 9, unroll=1):
                    mgrp[z, g, k] = hi


@cute.kernel
def _mask_kernel(
    mrp: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mmeta: cute.Tensor,
    mgrp: cute.Tensor,
):
    tidx, _, _ = cute.arch.thread_idx()
    g, z, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NL = mpair.shape[0]
    P = mpair.shape[1]
    TR1 = mrp.shape[2]
    mmetau = cute.recast_tensor(mmeta, Uint64)
    smem = cutlass.utils.SmemAllocator()
    sE = smem.allocate_tensor(Int32, cute.make_layout((RT,)), 16)
    sE[tidx] = Int32(0)
    cute.arch.barrier()
    if z < NL * P:
        li = z // P
        pk = z % P
        if g < mrp[li, pk, TR1 - 1]:
            lo = Int32(moff[li, pk, g])
            hi = Int32(moff[li, pk, g + 1])
            for e in cutlass.range(lo + tidx, hi, RT, unroll=1):
                pr = mpair[li, pk, e]
                cute.arch.atomic_or(sE.iterator + (pr >> 5), Int32(1) << (pr & 31))
                gr = pr >> 9
                gp = Int32(-1)
                if e > lo:
                    gp = mpair[li, pk, e - 1] >> 9
                if gr != gp:
                    for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                        mgrp[z, g, k] = e
            if tidx == 0:
                gl = Int32(-1)
                if hi > lo:
                    gl = mpair[li, pk, hi - 1] >> 9
                for k in cutlass.range(gl + 1, 9, unroll=1):
                    mgrp[z, g, k] = hi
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
                    v8[u] = cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            tb + 4 * Int64(rr) * mlb.stride[3],
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        cute.make_layout((1,)),
                    )[0]
                for u in cutlass.range_constexpr(8):
                    bal = cute.arch.vote_ballot_sync(v8[u] > F32(0.5 * EMPTY))
                    if lane == 8 * it + u:
                        mine = bal
            r = 32 * warp + lane
            ev = sE[r]
            word = Uint64(Uint32(mine | ev)) | (Uint64(Uint32(ev)) << 32)
            mmetau[z, g, r] = word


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
    mgrp: cute.Tensor,
    mmeta: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    HPWc: cutlass.Constexpr,
    PBc: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, hg, z = cute.arch.block_idx()
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    li = z // P
    pk = z % P
    lane = tidx % 32
    hhg = lane // 8
    dc = lane % 8
    i = bx * WPB + tidx // 32
    m1 = mprm[li, 1, 3]
    m_ref = F32(CAP_KNEE + CAP_W) + _fmax(m1, F32(0.0))
    mref2 = m_ref * LOG2E
    mmetau = cute.recast_tensor(mmeta, Uint64)
    cute.arch.griddepcontrol_wait()
    if i < N:
        a = i // RT
        r = i % RT
        kg = r // 16
        qbase = mq.iterator.toint()
        kbase = mk.iterator.toint()
        vbase = mv.iterator.toint()
        h = hg * HPWc + hhg
        hc = h if h < HD else HD - 1
        qr = cute.make_rmem_tensor((16,), F32)
        qo = (
            Int64(li) * mq.stride[0]
            + Int64(pk) * mq.stride[1]
            + Int64(hc) * mq.stride[2]
            + Int64(i) * mq.stride[3]
            + Int64(4 * dc)
        )
        for u in cutlass.range_constexpr(4):
            _ld4(
                qbase + 4 * (qo + 32 * u),
                cute.make_tensor(qr.iterator + 4 * u, cute.make_layout(4)),
            )
        acc = cute.make_rmem_tensor((16,), F32)
        acc.fill(0.0)
        lsum = F32(0.0)
        kr = cute.make_rmem_tensor((16,), F32)
        vr = cute.make_rmem_tensor((16,), F32)
        koff0 = (
            Int64(li) * mk.stride[0]
            + Int64(pk) * mk.stride[1]
            + Int64(hc) * mk.stride[2]
            + Int64(4 * dc)
        )
        voff0 = (
            Int64(li) * mv.stride[0]
            + Int64(pk) * mv.stride[1]
            + Int64(hc) * mv.stride[2]
            + Int64(4 * dc)
        )
        kbh = kbase + 4 * koff0
        vbh = vbase + 4 * voff0
        sk3 = Int64(4) * mk.stride[3]
        sv3 = Int64(4) * mv.stride[3]
        lbrow = (
            Int64(li) * mlb.stride[0]
            + Int64(pk) * mlb.stride[1]
            + Int64(r) * mlb.stride[3]
            + Int64(lane)
        )
        lbbase = mlb.iterator.toint()
        rp_lo = mrp[li, pk, a]
        rp_hi = mrp[li, pk, a + 1]
        r32 = r * CT
        for gb in cutlass.range(rp_lo, rp_hi, 32, unroll=1):
            gl = gb + lane
            mlv = Int32(0)
            mev = Int32(0)
            colv = Int32(0)
            if gl < rp_hi:
                word = mmetau[z, gl, r]
                mlv = Int32(Uint32(word))
                mev = Int32(Uint32(word >> 32))
                colv = mcols[li, pk, gl] * CT
            tbits = cute.arch.vote_ballot_sync(mlv != Int32(0))
            while tbits != Int32(0):
                t = 31 - Int32(cute.arch.clz(tbits))
                tbits = tbits ^ (Int32(1) << t)
                if True:
                    g = gb + t
                    lmask = cute.arch.shuffle_sync(mlv, t)
                    emask = cute.arch.shuffle_sync(mev, t)
                    col0 = cute.arch.shuffle_sync(colv, t)
                    lbv = cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            lbbase + 4 * (lbrow + Int64(g) * mlb.stride[2]),
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        cute.make_layout((1,)),
                    )[0]
                    e0 = Int32(0)
                    e1 = Int32(0)
                    ep0 = Int32(-1)
                    et0 = F32(0.0)
                    eb0 = F32(0.0)
                    if emask != Int32(0):
                        e0 = mgrp[z, g, kg]
                        e1 = mgrp[z, g, kg + 1]
                        if e0 + lane < e1:
                            ep0 = mpair[li, pk, e0 + lane]
                            et0 = mt[li, pk, e0 + lane]
                            eb0 = mb[li, pk, e0 + lane]
                    while lmask != Int32(0):
                        ca = 31 - Int32(cute.arch.clz(lmask))
                        lmask = lmask ^ (Int32(1) << ca)
                        j = col0 + ca
                        jk = Int64(j) * sk3
                        jv = Int64(j) * sv3
                        for u in cutlass.range_constexpr(4):
                            _ld4(
                                kbh + jk + 128 * u,
                                cute.make_tensor(kr.iterator + 4 * u, cute.make_layout(4)),
                            )
                            _ld4(
                                vbh + jv + 128 * u,
                                cute.make_tensor(vr.iterator + 4 * u, cute.make_layout(4)),
                            )
                        d0 = qr[0] * kr[0] + qr[1] * kr[1] + qr[2] * kr[2] + qr[3] * kr[3]
                        d1 = qr[4] * kr[4] + qr[5] * kr[5] + qr[6] * kr[6] + qr[7] * kr[7]
                        d2 = qr[8] * kr[8] + qr[9] * kr[9] + qr[10] * kr[10] + qr[11] * kr[11]
                        d3 = qr[12] * kr[12] + qr[13] * kr[13] + qr[14] * kr[14] + qr[15] * kr[15]
                        dx = (d0 + d1) + (d2 + d3)
                        for s in cutlass.range_constexpr(3):
                            dx = dx + cute.arch.shuffle_sync_bfly(dx, 1 << s)
                        xs = dx * scale
                        if cute.arch.vote_any_sync((xs > CAP_KNEE) | (xs < -CAP_KNEE)):
                            xs = _cap(xs)
                        c2 = xs * LOG2E
                        lbc = cute.arch.shuffle_sync(lbv, ca)
                        pv = cute.math.exp2(c2 + lbc - mref2, fastmath=True)
                        if ((emask >> ca) & 1) != 0:
                            tgt = r32 + ca
                            hits = cute.arch.vote_ballot_sync(ep0 == tgt)
                            while hits != Int32(0):
                                src = 31 - Int32(cute.arch.clz(hits & (Int32(0) - hits)))
                                hits = hits & (hits - 1)
                                tt = cute.arch.shuffle_sync(et0, src)
                                bv = cute.arch.shuffle_sync(eb0, src)
                                pv = pv + cute.math.exp2(tt * c2 + bv - mref2, fastmath=True)
                            for eb in cutlass.range(e0 + 32, e1, 32, unroll=1):
                                e = eb + lane
                                pe = Int32(-1)
                                te = F32(0.0)
                                be = F32(0.0)
                                if e < e1:
                                    pe = mpair[li, pk, e]
                                    te = mt[li, pk, e]
                                    be = mb[li, pk, e]
                                hits2 = cute.arch.vote_ballot_sync(pe == tgt)
                                while hits2 != Int32(0):
                                    src = 31 - Int32(cute.arch.clz(hits2 & (Int32(0) - hits2)))
                                    hits2 = hits2 & (hits2 - 1)
                                    tt = cute.arch.shuffle_sync(te, src)
                                    bv = cute.arch.shuffle_sync(be, src)
                                    pv = pv + cute.math.exp2(tt * c2 + bv - mref2, fastmath=True)
                        lsum = lsum + pv
                        for u in cutlass.range_constexpr(16):
                            acc[u] = acc[u] + pv * vr[u]
        obase = mo.iterator.toint()
        if h < HD:
            anyv = lsum > 0.0
            inv = (1.0 / lsum) if anyv else F32(0.0)
            oo = (
                Int64(li) * mo.stride[0]
                + Int64(pk) * mo.stride[1]
                + Int64(i) * mo.stride[2]
                + Int64(h) * mo.stride[3]
                + Int64(4 * dc)
            )
            for u in cutlass.range_constexpr(4):
                o4 = cute.make_rmem_tensor((4,), F32)
                for x in cutlass.range_constexpr(4):
                    o4[x] = acc[4 * u + x] * inv
                cute.autovec_copy(
                    o4,
                    cute.make_tensor(
                        cute.make_ptr(
                            F32, obase + 4 * (oo + 32 * u), cute.AddressSpace.gmem, assumed_align=16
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
    mgrp: cute.Tensor,
    mmeta: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    scale: F32,
    NGB: I32,
    QB: I32,
    NG: I32,
    stream: cuda.CUstream,
    HPWc: cutlass.Constexpr,
    MINBc: cutlass.Constexpr,
    PBc: cutlass.Constexpr,
):
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    _mask_kernel(mrp, mlb, moff, mpair, mmeta, mgrp).launch(
        grid=(NG, NL * P, 1), block=(RT, 1, 1), stream=stream
    )
    _sp_kernel(
        mq, mk, mv, mrp, mcols, mlb, mpair, mt, mb, mgrp, mmeta, mprm, mo, mlse, scale, HPWc, PBc
    ).launch(
        grid=((N + WPB - 1) // WPB, (HD + HPWc - 1) // HPWc, NL * P),
        block=(32 * WPB, 1, 1),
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


def setup(context):
    ax = context["axes"]
    dev = torch.device(context["device"])
    NL, P, CAPT = (int(ax[k]) for k in ("NL", "P", "CAPT"))
    counts = (context.get("setup_inputs") or {}).get("pt_counts")
    ng = CAPT
    if counts is not None:
        ng = max(1, min(CAPT, int(torch.as_tensor(counts).detach().cpu()[..., 0].max())))
    return {
        "state": {
            "ng": ng,
            "grp": torch.empty((NL * P, CAPT, 16), dtype=torch.int32, device=dev),
            "meta": torch.empty((NL * P, CAPT, RT), dtype=torch.int64, device=dev),
        },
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
    CAPT = int(pt_cols.shape[2])
    CAPE = int(pt_pair.shape[2])
    Z = NL * P
    static = HD == 12 and ((N == 4096 and CAPE == 44969) or (N == 8176 and CAPE == 197248))
    QB = max(1, min(8, -(-CAPE // (CAPT * 1024))))
    NGB = Z * CAPT * QB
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
        _ct(state["grp"], 2, static=static),
        _ct(state["meta"], 2, static=static),
        _ct(params, 2, 4, static),
        _ct(o, 4, static=static),
        _ct(lse, 3, 4, static),
    )
    scal = (F32(float(scale)), I32(NGB), I32(QB), I32(state["ng"]))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    hpw, minb = (4, 4)
    if Z * ((N + WPB - 1) // WPB) * ((HD + hpw - 1) // hpw) <= _sm_count(q.device):
        minb = 1
    pb = 2 if hpw <= 2 else 1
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
        state["grp"],
        state["meta"],
        params,
        o,
        lse,
    )
    layout_key = (
        tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in raw) if static else None
    )
    key = ("sp", hpw, minb, pb, layout_key)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, *scal, stream, hpw, minb, pb)
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
