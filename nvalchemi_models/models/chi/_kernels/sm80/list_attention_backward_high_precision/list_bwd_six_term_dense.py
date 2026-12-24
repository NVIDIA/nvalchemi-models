# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float64, Int32, Int64
from cutlass.cute.nvgpu import warp

DH = 128
BC = 64
BR = 32
NWN = 4
NTD = 64 * NWN
TPR = NTD // 128
HARD = -1.0e4
LN2 = 0.6931471805599453
CAPK = 8.0
PB6 = (2, 1, 0)
PA6 = ((0,), (1, 0), (2, 1, 0))


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + Int64(off_elems) * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def fabs_(x):
    return cute.arch.fmax(x, -x)


@cute.jit
def taper_fn_r(d, c, rdl):
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * u * (Float32(1.0) - u) * rdl
    return t, tp


@cute.jit
def soft_tanh_f(y):
    e = cute.math.exp(Float32(-2.0) * y, fastmath=True)
    ep = Float32(1.0) + e
    rp = cute.arch.rcp_approx(ep)
    return (Float32(1.0) - e) * rp, Float32(4.0) * e * rp * rp


@cute.jit
def cap_fn_f(x):
    ax = fabs_(x)
    big = ax > Float32(CAPK)
    th, sech2 = soft_tanh_f(cute.arch.fmax((ax - Float32(CAPK)) * Float32(0.5), Float32(0.0)))
    y = Float32(CAPK) + Float32(2.0) * th
    ys = y if x >= Float32(0.0) else -y
    c = ys if big else x
    g = sech2 if big else Float32(1.0)
    return c, g


@cute.jit
def _less_key(ac: Int32, av: Float32, ai: Int32, bc: Int32, bv: Float32, bi: Int32):
    an = av != av
    bn = bv != bv
    vals_less = ((not an) and bn) or (((not an) and (not bn)) and (av < bv))
    vals_equal = (an and bn) or (((not an) and (not bn)) and (av == bv))
    return (ac < bc) or ((ac == bc) and (vals_less or (vals_equal and (ai < bi))))


@cute.jit
def spatial_permute(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    sQ: cute.Tensor,
    sCF: cute.Tensor,
    N: Int64,
    p: Int32,
    key0: Int64,
    tid: Int32,
):
    qi = cute.recast_ptr(sQ.iterator, dtype=Int32)
    si0 = cute.make_tensor(qi, cute.make_layout(128))
    si1 = cute.make_tensor(qi + 128, cute.make_layout(128))
    sv0 = cute.make_tensor(cute.recast_ptr(qi + 256, dtype=Float32), cute.make_layout(128))
    sv1 = cute.make_tensor(cute.recast_ptr(qi + 384, dtype=Float32), cute.make_layout(128))
    sc0 = cute.make_tensor(qi + 512, cute.make_layout(128))
    sc1 = cute.make_tensor(qi + 640, cute.make_layout(128))
    boxes = cute.make_tensor(cute.recast_ptr(qi + 768, dtype=Float32), cute.make_layout(24))
    cf_i = cute.make_tensor(cute.recast_ptr(sCF.iterator, dtype=Int32), cute.make_layout(128 * 4))
    col = key0 + Int64(tid)
    lane = cute.arch.lane_idx()
    warp_i = cute.arch.warp_idx()
    cat = Int32(2)
    x = Float32(0.0)
    y = Float32(0.0)
    z = Float32(0.0)
    if tid < Int32(128):
        if col < N:
            cat = Int32(1)
            if mAm[Int64(p) * N + col] != Int32(0):
                cat = Int32(0)
                x = mPos[(Int64(p) * N + col) * Int64(3) + Int64(0)]
                y = mPos[(Int64(p) * N + col) * Int64(3) + Int64(1)]
                z = mPos[(Int64(p) * N + col) * Int64(3) + Int64(2)]
    big = Float32(3.0e38)
    lx = x if cat == Int32(0) else big
    ly = y if cat == Int32(0) else big
    lz = z if cat == Int32(0) else big
    hx = x if cat == Int32(0) else -big
    hy = y if cat == Int32(0) else -big
    hz = z if cat == Int32(0) else -big
    for shift in cutlass.range_constexpr(5):
        lx = cute.arch.fmin(lx, cute.arch.shuffle_sync_bfly(lx, offset=16 >> shift))
        ly = cute.arch.fmin(ly, cute.arch.shuffle_sync_bfly(ly, offset=16 >> shift))
        lz = cute.arch.fmin(lz, cute.arch.shuffle_sync_bfly(lz, offset=16 >> shift))
        hx = cute.arch.fmax(hx, cute.arch.shuffle_sync_bfly(hx, offset=16 >> shift))
        hy = cute.arch.fmax(hy, cute.arch.shuffle_sync_bfly(hy, offset=16 >> shift))
        hz = cute.arch.fmax(hz, cute.arch.shuffle_sync_bfly(hz, offset=16 >> shift))
    if (lane == Int32(0)) and (warp_i < Int32(4)):
        boxes[warp_i * 6 + 0] = lx
        boxes[warp_i * 6 + 1] = ly
        boxes[warp_i * 6 + 2] = lz
        boxes[warp_i * 6 + 3] = hx
        boxes[warp_i * 6 + 4] = hy
        boxes[warp_i * 6 + 5] = hz
    cute.arch.barrier()
    lx = boxes[0]
    ly = boxes[1]
    lz = boxes[2]
    hx = boxes[3]
    hy = boxes[4]
    hz = boxes[5]
    for w in cutlass.range_constexpr(1, 4):
        lx = cute.arch.fmin(lx, boxes[w * 6 + 0])
        ly = cute.arch.fmin(ly, boxes[w * 6 + 1])
        lz = cute.arch.fmin(lz, boxes[w * 6 + 2])
        hx = cute.arch.fmax(hx, boxes[w * 6 + 3])
        hy = cute.arch.fmax(hy, boxes[w * 6 + 4])
        hz = cute.arch.fmax(hz, boxes[w * 6 + 5])
    axis = Int32(0)
    width = hx - lx
    if hy - ly > width:
        axis = Int32(1)
        width = hy - ly
    if hz - lz > width:
        axis = Int32(2)
    value = x if axis == Int32(0) else (y if axis == Int32(1) else z)
    idx = tid
    for lgk in cutlass.range_constexpr(1, 8):
        for step in cutlass.range_constexpr(lgk):
            lg_j = lgk - 1 - step
            partner = tid ^ (1 << lg_j)
            oi = idx
            ov = value
            oc = cat
            if cutlass.const_expr(lg_j >= 5):
                if tid < Int32(128):
                    if cutlass.const_expr(lgk == 6 or lg_j == 5):
                        si0[tid] = idx
                        sv0[tid] = value
                        sc0[tid] = cat
                    else:
                        si1[tid] = idx
                        sv1[tid] = value
                        sc1[tid] = cat
                cute.arch.barrier()
                if tid < Int32(128):
                    if cutlass.const_expr(lgk == 6 or lg_j == 5):
                        oi = si0[partner]
                        ov = sv0[partner]
                        oc = sc0[partner]
                    else:
                        oi = si1[partner]
                        ov = sv1[partner]
                        oc = sc1[partner]
            else:
                if tid < Int32(128):
                    oi = cute.arch.shuffle_sync_bfly(idx, offset=1 << lg_j)
                    ov = cute.arch.shuffle_sync_bfly(value, offset=1 << lg_j)
                    oc = cute.arch.shuffle_sync_bfly(cat, offset=1 << lg_j)
            if tid < Int32(128):
                other_less = _less_key(oc, ov, oi, cat, value, idx)
                own_less = _less_key(cat, value, idx, oc, ov, oi)
                low = (tid & (1 << lg_j)) == Int32(0)
                asc = (tid & (1 << lgk)) == Int32(0)
                take_other = other_less if low == asc else own_less
                idx = oi if take_other else idx
                value = ov if take_other else value
                cat = oc if take_other else cat
    if tid < Int32(128):
        si1[tid] = idx
    cute.arch.barrier()
    if tid < Int32(128):
        cf_i[tid * 4 + 3] = si1[tid]
    cute.arch.barrier()


@cute.jit
def env_fn_rf(d, rd, c, rc, a, b):
    x = d * rc
    inside = x < Float32(1.0)
    xm = cute.arch.fmax(x, Float32(1e-30))
    xs = xm if inside else Float32(0.5)
    lx2 = cute.math.log2(xs, fastmath=True)
    xa = cute.math.exp2(a * lx2, fastmath=True)
    inner = Float32(1.0) - xa
    ipos = inner > Float32(0.0)
    li2 = cute.math.log2(inner if ipos else Float32(1.0), fastmath=True)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * li2, fastmath=True) if ipos else Float32(0.0)
    env0 = (ipm1 * inner) if ipos else Float32(0.0)
    g = b * ipm1 * a * xa
    xg = x > Float32(1e-30)
    z = Float32(0.0)
    env = env0 if inside else z
    edd = (-g * rd) if (inside and xg) else z
    edc = (g * rc) if (inside and xg) else z
    eda = (-b * ipm1 * xa * (lx2 * Float32(LN2))) if inside else z
    edb = (env0 * (li2 * Float32(LN2))) if inside else z
    return env, edd, edc, eda, edb


def _split3(src, n):
    xf = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for i in range(n):
        xf[i] = src[i]
    hb = cute.make_rmem_tensor(cute.make_layout(n), BFloat16)
    hb.store(xf.load().to(BFloat16))
    hw = cute.recast_tensor(hb, Int32)
    r1 = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for e in range(n // 2):
        r1[2 * e] = xf[2 * e] - (hw[e] << 16).bitcast(Float32)
        r1[2 * e + 1] = xf[2 * e + 1] - (hw[e] & Int32(-65536)).bitcast(Float32)
    mb = cute.make_rmem_tensor(cute.make_layout(n), BFloat16)
    mb.store(r1.load().to(BFloat16))
    mw = cute.recast_tensor(mb, Int32)
    r2 = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for e in range(n // 2):
        r2[2 * e] = r1[2 * e] - (mw[e] << 16).bitcast(Float32)
        r2[2 * e + 1] = r1[2 * e + 1] - (mw[e] & Int32(-65536)).bitcast(Float32)
    lb = cute.make_rmem_tensor(cute.make_layout(n), BFloat16)
    lb.store(r2.load().to(BFloat16))
    return (
        cute.make_tensor(hb.iterator, src.layout),
        cute.make_tensor(mb.iterator, src.layout),
        cute.make_tensor(lb.iterator, src.layout),
    )


def _x6_terms(tiled_mma, accs, chain_of, rA, rB, kk, on_term=None):
    term = 0
    for gi in range(3):
        pb = PB6[gi]
        for pa in PA6[gi]:
            acc = accs[chain_of(term)]
            cute.gemm(tiled_mma, acc, rA[pa][None, None, kk], rB[pb][None, None, kk], acc)
            if on_term is not None:
                on_term(kk, term)
            term += 1


def _x6_gemm(
    tiled_mma,
    accs,
    chain_of,
    cpa,
    tsa,
    va,
    ra,
    cpb,
    tsb,
    vb,
    rb,
    nk,
    after=None,
    on_term=None,
    preloaded=False,
    tail_load=None,
    preloaded_b=False,
    preloaded_a=False,
):
    def load(kk):
        for pc in range(3):
            cute.copy(cpa, tsa[None, None, kk, pc], va[pc][None, None, kk])
            cute.copy(cpb, tsb[None, None, kk, pc], vb[pc][None, None, kk])

    if not preloaded:
        if preloaded_b:
            for pc in range(3):
                cute.copy(cpa, tsa[None, None, 0, pc], va[pc][None, None, 0])
        elif preloaded_a:
            for pc in range(3):
                cute.copy(cpb, tsb[None, None, 0, pc], vb[pc][None, None, 0])
        else:
            load(0)
    for kk in range(nk):
        if kk + 1 < nk:
            load(kk + 1)
        elif tail_load is not None:
            tail_load()
        _x6_terms(tiled_mma, accs, lambda t, kk=kk: chain_of(t, kk), ra, rb, kk, on_term)
        if after is not None:
            after(kk)


def _loadb0(cpb, tsb, vb):
    for pc in range(3):
        cute.copy(cpb, tsb[None, None, 0, pc], vb[pc][None, None, 0])


def _load0(cpa, tsa, va, cpb, tsb, vb):
    for pc in range(3):
        cute.copy(cpa, tsa[None, None, 0, pc], va[pc][None, None, 0])
        cute.copy(cpb, tsb[None, None, 0, pc], vb[pc][None, None, 0])


def _fold01(accs, kk, kmid):
    if kk == kmid - 1:
        accs[0].store(accs[0].load() + accs[1].load())


def _dq_rows(sList, qh, warp_i, dqbase, sdq_n, nqr):
    return [
        dqbase + Int64(sList[(qh + Int32(warp_i * nqr + qi)) & Int32(255)]) * Int64(sdq_n)
        for qi in range(nqr)
    ]


def _flush_dq(i, nh, mDq, gqa, sQst, warp_i, lane):
    nqr = len(gqa)
    ne = nqr * (DH // 32)
    for el in range(i * ne // nh, (i + 1) * ne // nh):
        qi = el // (DH // 32)
        qj = el % (DH // 32)
        cute.arch.atomic_add(
            mDq.iterator + (gqa[qi] + Int64(qj * 32 + lane)),
            sQst[warp_i * nqr + qi, qj * 32 + lane],
        )


@cute.jit
def ld_rows(
    mX: cute.Tensor,
    base: Int64,
    sn: Int32,
    r0: Int32,
    nlim: Int32,
    f4: cute.Tensor,
    thr_cp: cute.TiledCopy,
    ROWS: cutlass.Constexpr[int],
):
    tc = thr_cp.partition_D(cute.make_identity_tensor((ROWS, DH)))
    for m in cutlass.range_constexpr(cute.size(tc, mode=[1])):
        crd = tc[(0, m, 0)]
        rr = r0 + crd[0]
        rr = rr if rr < nlim else nlim - Int32(1)
        off = base + Int64(rr) * Int64(sn) + Int64(crd[1])
        cute.autovec_copy(
            cute.make_tensor(gptr(mX, off, Float32, 16), cute.make_layout(4)), f4[None, m]
        )


@cute.jit
def ld_keys_local(
    mX: cute.Tensor,
    sCF: cute.Tensor,
    base: Int64,
    sn: Int32,
    r0: Int32,
    nlim: Int32,
    f4: cute.Tensor,
    thr_cp: cute.TiledCopy,
    ROWS: cutlass.Constexpr[int],
):
    cf_i = cute.make_tensor(cute.recast_ptr(sCF.iterator, dtype=Int32), cute.make_layout(ROWS * 4))
    tc = thr_cp.partition_D(cute.make_identity_tensor((ROWS, DH)))
    for m in cutlass.range_constexpr(cute.size(tc, mode=[1])):
        crd = tc[(0, m, 0)]
        logical = r0 + crd[0]
        original = nlim - Int32(1)
        if logical < nlim:
            original = r0 + cf_i[Int32(crd[0]) * Int32(4) + Int32(3)]
        off = base + Int64(original) * Int64(sn) + Int64(crd[1])
        cute.autovec_copy(
            cute.make_tensor(gptr(mX, off, Float32, 16), cute.make_layout(4)), f4[None, m]
        )


@cute.kernel
def k_sort128(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mRp: cute.Tensor,
    wPerm: cute.Tensor,
    N: Int32,
    TR: Int32,
    NT: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    tile = bid % NT
    p = bid // NT
    rb = Int64(p) * (Int64(TR) + Int64(1))
    if mRp[rb] != mRp[rb + Int64(TR)]:
        smem = cutlass.utils.SmemAllocator()
        scratch = smem.allocate_tensor(Int32, cute.make_layout(792), byte_alignment=16)
        records = smem.allocate_tensor(Int32, cute.make_layout(128 * 4), byte_alignment=16)
        tilebase = Int64(tile) * Int64(128)
        spatial_permute(mPos, mAm, scratch, records, Int64(N), p, tilebase, tid)
        if tid < Int32(128):
            logical = tilebase + Int64(tid)
            if logical < Int64(N):
                ri = cute.make_tensor(
                    cute.recast_ptr(records.iterator, dtype=Int32), cute.make_layout(128 * 4)
                )
                wPerm[Int64(p) * Int64(N) + logical] = ri[tid * 4 + 3]


@cute.jit
def ld_rows_g(
    mX: cute.Tensor,
    base: Int64,
    sn: Int32,
    sL: cute.Tensor,
    qh: Int32,
    nrow: Int32,
    rdef: Int32,
    f4: cute.Tensor,
    thr_cp: cute.TiledCopy,
    ROWS: cutlass.Constexpr[int],
):
    tc = thr_cp.partition_D(cute.make_identity_tensor((ROWS, DH)))
    for m in cutlass.range_constexpr(cute.size(tc, mode=[1])):
        crd = tc[(0, m, 0)]
        rs = crd[0]
        rv = sL[(qh + rs) & 255]
        rr = rv if rs < nrow else rdef
        off = base + Int64(rr) * Int64(sn) + Int64(crd[1])
        cute.autovec_copy(
            cute.make_tensor(gptr(mX, off, Float32, 16), cute.make_layout(4)), f4[None, m]
        )


@cute.jit
def st_split(f4: cute.Tensor, sX: cute.Tensor, thr_cp: cute.TiledCopy):
    tsx = thr_cp.partition_D(sX)
    NM = cute.size(tsx, mode=[1])
    hi, mid, lo = _split3(f4, 4 * NM)
    pcs = (hi, mid, lo)
    for pc in cutlass.range_constexpr(3):
        for m in cutlass.range_constexpr(NM):
            rv = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            for e in cutlass.range_constexpr(4):
                rv[e] = pcs[pc][e, m]
            cute.copy(thr_cp, rv, tsx[None, m, 0, pc])


@cute.jit
def ld_step(
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    mHm: cute.Tensor,
    mLse: cute.Tensor,
    wDelD: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPos: cute.Tensor,
    qbase: Int64,
    gbase: Int64,
    sq_n: Int32,
    sgo_n: Int32,
    sL: cute.Tensor,
    qh: Int32,
    nrow: Int32,
    fQ: cute.Tensor,
    fG: cute.Tensor,
    fR: cute.Tensor,
    fI: cute.Tensor,
    thr_cp: cute.TiledCopy,
    tid: Int32,
    p: Int32,
    h: Int32,
    hd: Int32,
    NR: Int32,
    N: Int32,
    row0: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    ROWS: cutlass.Constexpr[int],
):
    rdef = sL[qh & 255]
    ld_rows_g(mQ, qbase, sq_n, sL, qh, nrow, rdef, fQ, thr_cp, ROWS)
    ld_rows_g(mGo, gbase, sgo_n, sL, qh, nrow, rdef, fG, thr_cp, ROWS)
    if tid < ROWS:
        for c in cutlass.range_constexpr(6):
            fR[c] = Float32(0.0)
        fI[0] = Int32(0)
        fI[1] = Int32(-1)
        if tid < nrow:
            srr = sL[(qh + tid) & 255]
            fR[2] = mHm[(p * NR + srr) * H + h]
            fR[0] = mLse[(p * H + h) * NR + srr]
            fR[1] = wDelD[(p * (H - HL) + hd) * NR + srr]
            gi = row0 + srr
            fI[0] = mAm[p * N + gi]
            fI[1] = mSid[p * N + gi]
            fR[3] = mPos[(p * N + gi) * 3 + 0]
            fR[4] = mPos[(p * N + gi) * 3 + 1]
            fR[5] = mPos[(p * N + gi) * 3 + 2]


@cute.jit
def st_step(
    fQ: cute.Tensor,
    fG: cute.Tensor,
    fR: cute.Tensor,
    fI: cute.Tensor,
    sQ: cute.Tensor,
    sG: cute.Tensor,
    sRF: cute.Tensor,
    sRI: cute.Tensor,
    thr_cp: cute.TiledCopy,
    tid: Int32,
    ROWS: cutlass.Constexpr[int],
):
    if tid < ROWS:
        for c in cutlass.range_constexpr(6):
            sRF[tid * 8 + c] = fR[c]
        sRI[tid * 2 + 0] = fI[0]
        sRI[tid * 2 + 1] = fI[1]
    st_split(fQ, sQ, thr_cp)
    st_split(fG, sG, thr_cp)


@cute.kernel
def k_dmma(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGo: cute.Tensor,
    mLse: cute.Tensor,
    mHm: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDposw: cute.Tensor,
    wDelD: cute.Tensor,
    wPerm: cute.Tensor,
    wMask: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    scale: Float64,
    RS: Int32,
    NKB: Int32,
    sq_p: Int32,
    sq_h: Int32,
    sq_n: Int32,
    sk_p: Int32,
    sk_h: Int32,
    sk_n: Int32,
    sv_p: Int32,
    sv_h: Int32,
    sv_n: Int32,
    sgo_p: Int32,
    sgo_n: Int32,
    sgo_h: Int32,
    sdq_p: Int32,
    sdq_h: Int32,
    sdq_n: Int32,
    sdk_p: Int32,
    sdk_h: Int32,
    sdk_n: Int32,
    sdv_p: Int32,
    sdv_h: Int32,
    sdv_n: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    WG: cutlass.Constexpr[bool],
    WP: cutlass.Constexpr[bool],
    BC: cutlass.Constexpr[int],
    MSK: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    MSKR = Int32(1) if cutlass.const_expr(MSK) else Int32(0)
    if W < Int32(0):
        MSKR = Int32(1) - MSKR
    bid, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp_i = cute.arch.warp_idx()
    kb_lin = bid % NKB
    hd = (bid // NKB) % HL
    pz = bid // (NKB * HL)
    p = pz // RS
    split = pz % RS
    h = HL + hd

    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_ordered_layout((8, 64), order=(1, 0))
    )
    lKV = cute.tile_to_shape(atom, (BC, DH, 3), (0, 1, 2))
    lQG = cute.tile_to_shape(atom, (BR, DH, 3), (0, 1, 2))
    atomP = atom
    if cutlass.const_expr(BC == 32):
        atomP = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 3), 0, cute.make_ordered_layout((8, 32), order=(1, 0))
        )
    lPX = cute.tile_to_shape(atomP, (BR, BC, 3), (0, 1, 2))
    smem = cutlass.utils.SmemAllocator()
    sK = smem.allocate_tensor(BFloat16, lKV, byte_alignment=1024)
    sV = smem.allocate_tensor(BFloat16, lKV, byte_alignment=1024)
    sQ = smem.allocate_tensor(BFloat16, lQG, byte_alignment=1024)
    sG = smem.allocate_tensor(BFloat16, lQG, byte_alignment=1024)
    sP = smem.allocate_tensor(BFloat16, lPX, byte_alignment=1024)
    sRF = smem.allocate_tensor(Float32, cute.make_layout(BR * 8), byte_alignment=16)
    sRI = smem.allocate_tensor(Int32, cute.make_layout(BR * 2), byte_alignment=16)
    sCF = smem.allocate_tensor(Float32, cute.make_layout(BC * 4), byte_alignment=16)
    sCFI = cute.make_tensor(cute.recast_ptr(sCF.iterator, dtype=Int32), cute.make_layout(BC * 4))
    sCI = smem.allocate_tensor(Int32, cute.make_layout(BC * 2), byte_alignment=16)
    sDpc = smem.allocate_tensor(Float32, cute.make_layout(BC * 4), byte_alignment=16)
    sList = smem.allocate_tensor(Int32, cute.make_layout(256), byte_alignment=16)
    sRp = smem.allocate_tensor(Int32, cute.make_layout(40), byte_alignment=16)
    sMsk = smem.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)
    sEnt = smem.allocate_tensor(Int64, cute.make_layout(32), byte_alignment=16)
    sMW = smem.allocate_tensor(Int32, cute.make_layout(128), byte_alignment=16)
    sWc = smem.allocate_tensor(Int32, cute.make_layout(NTD // 32), byte_alignment=16)
    sBox = smem.allocate_tensor(Float32, cute.make_layout(8 * (NTD // 32)), byte_alignment=16)
    sRed = smem.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=16)

    KPT = 128 // BC
    kb = kb_lin
    if (
        (TR >= Int32(16))
        and (TR <= Int32(256))
        and (NR == N)
        and (row0 == Int32(0))
        and (TR == (N + Int32(127)) // Int32(128))
    ):
        sCnt = cute.make_tensor(cute.recast_ptr(sQ.iterator, dtype=Int32), cute.make_layout(296))
        if tid < 33:
            sCnt[256 + tid] = Int32(0)
        cute.arch.barrier()
        for t in cutlass.range(tid, TR, NTD):
            cv = mRp[p * (TR + 1) + t + 1] - mRp[p * (TR + 1) + t]
            bn = Int32(1) + (cv >> 3)
            bn = bn if bn < Int32(33) else Int32(32)
            bn = bn if t < TR - Int32(1) else Int32(0)
            sCnt[t] = bn
            cute.arch.atomic_add(sCnt.iterator + 256 + bn, Int32(1))
        cute.arch.barrier()
        rq = kb_lin // KPT
        target = Int32(0)
        local = Int32(0)
        higher = Int32(0)
        for bi in cutlass.range_constexpr(33):
            bn = Int32(32 - bi)
            cnt = sCnt[256 + bn]
            if (rq >= higher) and (rq < higher + cnt):
                target = bn
                local = rq - higher
            higher = higher + cnt
        mt = (tid < TR) and (sCnt[tid if tid < TR else Int32(0)] == target)
        bal = cute.arch.vote_ballot_sync(mt)
        pre = cute.arch.popc(bal & ((Int32(1) << lane) - Int32(1)))
        if lane == 0:
            sWc[warp_i] = cute.arch.popc(bal)
        cute.arch.barrier()
        base = Int32(0)
        for w in cutlass.range_constexpr(NTD // 32):
            base = base + (sWc[w] if w < warp_i else Int32(0))
        if mt and (base + pre == local):
            sMsk[2] = tid
        cute.arch.barrier()
        kb = sMsk[2] * KPT + kb_lin % KPT
        cute.arch.barrier()
    key0 = kb * BC

    def tview(t):
        return cute.composition(
            t, cute.make_ordered_layout((t.shape[1], t.shape[0], t.shape[2]), order=(1, 0, 2))
        )

    sQt = tview(sQ)
    sGt = tview(sG)
    sKt = tview(sK)
    sPt = tview(sP)

    tiled_mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), (2, NWN, 1), permutation_mnk=(32, BC, 16)
    )
    thr = tiled_mma.get_slice(tid)
    ld_n = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
    ld_t = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
    cpA = cute.make_tiled_copy_A(ld_n, tiled_mma).get_slice(tid)
    cpB = cute.make_tiled_copy_B(ld_n, tiled_mma).get_slice(tid)
    cpAt = cute.make_tiled_copy_A(ld_t, tiled_mma).get_slice(tid)
    cpBt = cute.make_tiled_copy_B(ld_t, tiled_mma).get_slice(tid)
    r2s_t = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32), tiled_mma
    )
    r2s = r2s_t.get_slice(tid)
    g2s_t = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=64),
        cute.make_ordered_layout((NTD // 32, 32), order=(1, 0)),
        cute.make_layout((1, 4)),
    )
    g2s = g2s_t.get_slice(tid)

    rQ = [thr.make_fragment_A(thr.partition_A(sQ[None, None, pc])) for pc in range(3)]
    rG = [thr.make_fragment_A(thr.partition_A(sG[None, None, pc])) for pc in range(3)]
    rK = [thr.make_fragment_B(thr.partition_B(sK[None, None, pc])) for pc in range(3)]
    rV = [thr.make_fragment_B(thr.partition_B(sV[None, None, pc])) for pc in range(3)]
    rPt = [thr.make_fragment_A(thr.partition_A(sPt[None, None, pc])) for pc in range(3)]
    rGt = [thr.make_fragment_B(thr.partition_B(sGt[None, None, pc])) for pc in range(3)]
    rX = [thr.make_fragment_A(thr.partition_A(sP[None, None, pc])) for pc in range(3)]
    rKt = [thr.make_fragment_B(thr.partition_B(sKt[None, None, pc])) for pc in range(3)]
    vQ = [cpA.retile(t) for t in rQ]
    vG = [cpA.retile(t) for t in rG]
    vK = [cpB.retile(t) for t in rK]
    vV = [cpB.retile(t) for t in rV]
    vPt = [cpAt.retile(t) for t in rPt]
    vGt = [cpBt.retile(t) for t in rGt]
    vX = [cpA.retile(t) for t in rX]
    vKt = [cpBt.retile(t) for t in rKt]
    tSsQ = cpA.partition_S(sQ)
    tSsG = cpA.partition_S(sG)
    tSsK = cpB.partition_S(sK)
    tSsV = cpB.partition_S(sV)
    tVsPt = cpAt.partition_S(sPt)
    tVsGt = cpBt.partition_S(sGt)
    tKsQt = cpBt.partition_S(sQt)
    tQsX = cpA.partition_S(sP)
    tQsKt = cpBt.partition_S(sKt)
    tPsP = r2s.partition_D(sP)
    sQst = cute.make_tensor(
        cute.recast_ptr(sG.iterator, dtype=Float32), cute.make_layout((BR, DH), stride=(DH + 8, 1))
    )
    r2q_t = cute.make_tiled_copy_C(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64), tiled_mma
    )
    r2q = r2q_t.get_slice(tid)
    tQst = r2q.partition_D(sQst)

    cS = cute.make_identity_tensor((BR, BC))
    tScS = thr.partition_C(cS)
    cKV = cute.make_identity_tensor((BC, DH))
    _tKVc = thr.partition_C(cKV)
    cDQ = cute.make_identity_tensor((BR, DH))
    _tDQc = thr.partition_C(cDQ)

    accdK = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BC, DH)))
    accdV = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BC, DH)))
    accdK.fill(0.0)
    accdV.fill(0.0)
    NE = cute.size(tScS)
    NKT = NE // 2
    colacc = cute.make_rmem_tensor(cute.make_layout((NKT, 3)), Float32)
    for kc in cutlass.range_constexpr(NKT):
        for k3 in cutlass.range_constexpr(3):
            colacc[kc, k3] = Float32(0.0)
    dpc = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)

    c1 = mPar[4]
    a1 = mPar[5]
    b1 = mPar[6]
    m1 = mPar[7]
    dl = mPar[8]
    rdl = Float32(1.0) / dl
    rc1 = Float32(1.0) / c1
    thr2 = (c1 * Float32(1.0001)) * (c1 * Float32(1.0001))
    scl = Float32(scale)

    rpa = mRp[p * (TR + 1)]
    rpb = mRp[p * (TR + 1) + TR]
    if rpa != rpb:
        BIG = Float32(3.0e38)
        bx0 = BIG
        by0 = BIG
        bz0 = BIG
        bx1 = -BIG
        by1 = -BIG
        bz1 = -BIG
        if tid < BC:
            logical = key0 + tid
            jj = logical
            delta = Int32(0)
            if cutlass.const_expr(MSK):
                if logical < N:
                    original_local = wPerm[Int64(p) * Int64(N) + Int64(logical)]
                    delta = original_local - key0 % Int32(128)
                    jj = key0 + delta
                sCFI[tid * 4 + 3] = delta
            amv = Int32(0)
            sdv = Int32(-1)
            px = Float32(0.0)
            py = Float32(0.0)
            pz_ = Float32(0.0)
            if jj < N:
                amv = mAm[p * N + jj]
                sdv = mSid[p * N + jj]
                px = mPos[(p * N + jj) * 3 + 0]
                py = mPos[(p * N + jj) * 3 + 1]
                pz_ = mPos[(p * N + jj) * 3 + 2]
            sCI[tid * 2 + 0] = amv
            sCI[tid * 2 + 1] = sdv
            sCF[tid * 4 + 0] = px
            sCF[tid * 4 + 1] = py
            sCF[tid * 4 + 2] = pz_
            for c in cutlass.range_constexpr(4):
                sDpc[tid * 4 + c] = Float32(0.0)
            if (amv != Int32(0)) and (sdv >= Int32(0)):
                bx0 = px
                by0 = py
                bz0 = pz_
                bx1 = px
                by1 = py
                bz1 = pz_
        for o in cutlass.range_constexpr(5):
            bx0 = cute.arch.fmin(bx0, cute.arch.shuffle_sync_bfly(bx0, offset=16 >> o))
            by0 = cute.arch.fmin(by0, cute.arch.shuffle_sync_bfly(by0, offset=16 >> o))
            bz0 = cute.arch.fmin(bz0, cute.arch.shuffle_sync_bfly(bz0, offset=16 >> o))
            bx1 = cute.arch.fmax(bx1, cute.arch.shuffle_sync_bfly(bx1, offset=16 >> o))
            by1 = cute.arch.fmax(by1, cute.arch.shuffle_sync_bfly(by1, offset=16 >> o))
            bz1 = cute.arch.fmax(bz1, cute.arch.shuffle_sync_bfly(bz1, offset=16 >> o))
        if lane == 0:
            sBox[warp_i * 8 + 0] = bx0
            sBox[warp_i * 8 + 1] = by0
            sBox[warp_i * 8 + 2] = bz0
            sBox[warp_i * 8 + 3] = bx1
            sBox[warp_i * 8 + 4] = by1
            sBox[warp_i * 8 + 5] = bz1
        for ie in cutlass.range(tid, 256, NTD):
            sList[ie] = Int32(0)
        cute.arch.barrier()
        kbase = Int64(p) * Int64(sk_p) + Int64(h) * Int64(sk_h)
        vbase = Int64(p) * Int64(sv_p) + Int64(h) * Int64(sv_h)
        fK = cute.make_rmem_tensor(cute.make_layout((4, BC * DH // (4 * NTD))), Float32)
        if cutlass.const_expr(MSK):
            ld_keys_local(mK, sCF, kbase, sk_n, key0, N, fK, g2s, BC)
        else:
            ld_rows(mK, kbase, sk_n, key0, N, fK, g2s, BC)
        st_split(fK, sK, g2s)
        if cutlass.const_expr(MSK):
            ld_keys_local(mV, sCF, vbase, sv_n, key0, N, fK, g2s, BC)
        else:
            ld_rows(mV, vbase, sv_n, key0, N, fK, g2s, BC)
        st_split(fK, sV, g2s)
        qbase = Int64(p) * Int64(sq_p) + Int64(h) * Int64(sq_h)
        gbase = Int64(p) * Int64(sgo_p) + Int64(h) * Int64(sgo_h)
        dqbase = Int64(p) * Int64(sdq_p) + Int64(h) * Int64(sdq_h)
        fQ = cute.make_rmem_tensor(cute.make_layout((4, BR * DH // (4 * NTD))), Float32)
        fG = cute.make_rmem_tensor(cute.make_layout((4, BR * DH // (4 * NTD))), Float32)
        fR = cute.make_rmem_tensor(cute.make_layout(6), Float32)
        fI = cute.make_rmem_tensor(cute.make_layout(2), Int32)
        blx = sBox[0]
        bly = sBox[1]
        blz = sBox[2]
        bhx = sBox[3]
        bhy = sBox[4]
        bhz = sBox[5]
        for w in cutlass.range_constexpr(1, BC // 32):
            blx = cute.arch.fmin(blx, sBox[w * 8 + 0])
            bly = cute.arch.fmin(bly, sBox[w * 8 + 1])
            blz = cute.arch.fmin(blz, sBox[w * 8 + 2])
            bhx = cute.arch.fmax(bhx, sBox[w * 8 + 3])
            bhy = cute.arch.fmax(bhy, sBox[w * 8 + 4])
            bhz = cute.arch.fmax(bhz, sBox[w * 8 + 5])

        tb = key0 // 128
        a = Int32(0)
        qh = Int32(0)
        qn = Int32(0)
        js = Int32(0)
        cmask = Int32(0)
        tile_split = Int32(0)
        if RS > Int32(1):
            if TR >= RS * Int32(4):
                tile_split = Int32(1)
        listed = Int32(0)
        pf = Int32(0)
        jsr = Int32(0)
        rem = TR
        while rem > Int32(0):
            if (qn >= Int32(2 * BR)) or (a >= TR):
                nrow = qn if qn < BR else Int32(BR)
                if (tile_split != Int32(0)) or (jsr == split):
                    if pf == Int32(0):
                        ld_step(
                            mQ,
                            mGo,
                            mHm,
                            mLse,
                            wDelD,
                            mAm,
                            mSid,
                            mPos,
                            qbase,
                            gbase,
                            sq_n,
                            sgo_n,
                            sList,
                            qh,
                            nrow,
                            fQ,
                            fG,
                            fR,
                            fI,
                            g2s,
                            tid,
                            p,
                            h,
                            hd,
                            NR,
                            N,
                            row0,
                            H,
                            HL,
                            BR,
                        )
                    st_step(fQ, fG, fR, fI, sQ, sG, sRF, sRI, g2s, tid, BR)
                    cute.arch.barrier()
                    accS = [
                        tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BR, BC)))
                        for _ in range(4)
                    ]
                    accD = [
                        tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BR, BC)))
                        for _ in range(4)
                    ]
                    for ci in cutlass.range_constexpr(4):
                        accS[ci].fill(0.0)
                        accD[ci].fill(0.0)
                    _x6_gemm(
                        tiled_mma,
                        accS,
                        lambda t, kk: ((t ^ kk) & 1) + (2 if kk >= DH // 32 else 0),
                        cpA,
                        tSsQ,
                        vQ,
                        rQ,
                        cpB,
                        tSsK,
                        vK,
                        rK,
                        DH // 16,
                        lambda kk: _fold01(accS, kk, DH // 32),
                        tail_load=lambda: _load0(cpA, tSsG, vG, cpB, tSsV, vV),
                    )
                    accS[0].store(accS[0].load() + (accS[2].load() + accS[3].load()))
                    _x6_gemm(
                        tiled_mma,
                        accD,
                        lambda t, kk: ((t ^ kk) & 1) + (2 if kk >= DH // 32 else 0),
                        cpA,
                        tSsG,
                        vG,
                        rG,
                        cpB,
                        tSsV,
                        vV,
                        rV,
                        DH // 16,
                        lambda kk: _fold01(accD, kk, DH // 32),
                        preloaded=True,
                    )
                    accD[0].store(accD[0].load() + (accD[2].load() + accD[3].load()))
                    sv_ = accS[0]
                    dv_ = accD[0]
                    rP = cute.make_rmem_tensor(sv_.layout, Float32)
                    rXf = cute.make_rmem_tensor(sv_.layout, Float32)
                    rowacc = cute.make_rmem_tensor(cute.make_layout((2, 3)), Float32)
                    for e in cutlass.range_constexpr(6):
                        rowacc[e % 2, e // 2] = Float32(0.0)
                    rfv = cute.make_rmem_tensor(cute.make_layout((2, 6)), Float32)
                    riv = cute.make_rmem_tensor(cute.make_layout((2, 2)), Int32)
                    cfv = cute.make_rmem_tensor(cute.make_layout((NKT, 3)), Float32)
                    civ = cute.make_rmem_tensor(cute.make_layout((NKT, 2)), Int32)
                    for rh in cutlass.range_constexpr(2):
                        row = tScS[rh * 2][0]
                        for c in cutlass.range_constexpr(6):
                            rfv[rh, c] = sRF[row * 8 + c]
                        riv[rh, 0] = sRI[row * 2 + 0]
                        riv[rh, 1] = sRI[row * 2 + 1]
                    for kc in cutlass.range_constexpr(NKT):
                        key = tScS[(kc % 2) + 4 * (kc // 2)][1]
                        for c in cutlass.range_constexpr(3):
                            cfv[kc, c] = sCF[key * 4 + c]
                        civ[kc, 0] = sCI[key * 2 + 0]
                        civ[kc, 1] = sCI[key * 2 + 1]
                    cxa = cute.make_rmem_tensor(cute.make_layout(NE), Float32)
                    cxda = cute.make_rmem_tensor(cute.make_layout(NE), Float32)
                    nbig = Int32(0)
                    for e in cutlass.range_constexpr(NE):
                        xe = sv_[e] * scl
                        cxa[e] = xe
                        cxda[e] = Float32(1.0)
                        nbig = nbig | (Int32(1) if fabs_(xe) > Float32(CAPK) else Int32(0))
                    if cute.arch.vote_any_sync(nbig != Int32(0)):
                        for e in cutlass.range_constexpr(NE):
                            cxe, cxde = cap_fn_f(sv_[e] * scl)
                            cxa[e] = cxe
                            cxda[e] = cxde
                    for e in cutlass.range_constexpr(NE):
                        rh = (e // 2) % 2
                        kc = (e % 2) + 2 * (e // 4)
                        lse_r = rfv[rh, 0]
                        del_r = rfv[rh, 1]
                        hm_r = rfv[rh, 2]
                        am_r = riv[rh, 0]
                        sd_r = riv[rh, 1]
                        am_c = civ[kc, 0]
                        sd_c = civ[kc, 1]
                        ddx = rfv[rh, 3] - cfv[kc, 0]
                        ddy = rfv[rh, 4] - cfv[kc, 1]
                        ddz = rfv[rh, 5] - cfv[kc, 2]
                        d2 = ddx * ddx + ddy * ddy + ddz * ddz
                        dpos_ = d2 > Float32(1e-12)
                        rdist = cute.math.rsqrt(
                            d2 if dpos_ else Float32(1.0), approx=True, ftz=True
                        )
                        dist = (d2 * rdist) if dpos_ else Float32(0.0)
                        valid = (
                            (am_r != Int32(0))
                            and (am_c != Int32(0))
                            and (sd_r == sd_c)
                            and (sd_r >= Int32(0))
                        )
                        act = (hm_r != Float32(0.0)) and valid
                        env1, edd1, edc1, eda1, edb1 = env_fn_rf(dist, rdist, c1, rc1, a1, b1)
                        inwin = env1 > Float32(0.0)
                        tt, ttp = taper_fn_r(dist, c1, rdl)
                        cx = cxa[e]
                        cxd = cxda[e]
                        sc = (tt * cx + m1 * (Float32(1.0) - env1)) if inwin else Float32(HARD)
                        pe = cute.math.exp(sc - lse_r, fastmath=True)
                        pv = pe if act else Float32(0.0)
                        dsv = pv * (dv_[e] - del_r)
                        ain = act and inwin
                        dxv = (dsv * tt * cxd) if ain else Float32(0.0)
                        rP[e] = pv
                        rXf[e] = dxv
                        if cutlass.const_expr(WG):
                            agd = ain and dpos_
                            ddv = dsv * (cx * ttp - m1 * edd1) * rdist
                            tdx = (ddv * ddx) if agd else Float32(0.0)
                            tdy = (ddv * ddy) if agd else Float32(0.0)
                            tdz = (ddv * ddz) if agd else Float32(0.0)
                            rowacc[rh, 0] = rowacc[rh, 0] + tdx
                            rowacc[rh, 1] = rowacc[rh, 1] + tdy
                            rowacc[rh, 2] = rowacc[rh, 2] + tdz
                            colacc[kc, 0] = colacc[kc, 0] - tdx
                            colacc[kc, 1] = colacc[kc, 1] - tdy
                            colacc[kc, 2] = colacc[kc, 2] - tdz
                        if cutlass.const_expr(WP):
                            dpc = dpc + ((dsv * (-cx * ttp - m1 * edc1)) if ain else Float32(0.0))
                            dpa = dpa + ((dsv * (-m1 * eda1)) if ain else Float32(0.0))
                            dpb = dpb + ((dsv * (-m1 * edb1)) if ain else Float32(0.0))
                    if cutlass.const_expr(WG):
                        for rh in cutlass.range_constexpr(2):
                            for k3 in cutlass.range_constexpr(3):
                                v_ = rowacc[rh, k3]
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                                rowacc[rh, k3] = v_
                        if lane % 4 == 0:
                            for rh in cutlass.range_constexpr(2):
                                row = tScS[rh * 2][0]
                                if row < nrow:
                                    gpr_ = sList[(qh + row) & 255]
                                    for k3 in cutlass.range_constexpr(3):
                                        cute.arch.atomic_add(
                                            mDposw.iterator + ((p * N + row0 + gpr_) * 3 + k3),
                                            rowacc[rh, k3],
                                        )
                    ph, pm, pl = _split3(rP, NE)
                    pps = (ph, pm, pl)
                    for pc in cutlass.range_constexpr(3):
                        cute.copy(r2s, r2s.retile(pps[pc]), tPsP[None, None, None, pc])
                    cute.arch.barrier()
                    part = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BC, DH)))
                    part.fill(0.0)
                    _x6_gemm(
                        tiled_mma,
                        [part],
                        lambda t, kk: 0,
                        cpAt,
                        tVsPt,
                        vPt,
                        rPt,
                        cpBt,
                        tVsGt,
                        vGt,
                        rGt,
                        BR // 16,
                    )
                    accdV.store(accdV.load() + part.load())
                    cute.arch.barrier()
                    xh, xm, xl = _split3(rXf, NE)
                    xps = (xh, xm, xl)
                    for pc in cutlass.range_constexpr(3):
                        cute.copy(r2s, r2s.retile(xps[pc]), tPsP[None, None, None, pc])
                    cute.arch.barrier()
                    accQ = [
                        tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BR, DH)))
                        for _ in range(2)
                    ]
                    accQ[0].fill(0.0)
                    accQ[1].fill(0.0)
                    _x6_gemm(
                        tiled_mma,
                        accQ,
                        lambda t, kk: kk // 2,
                        cpA,
                        tQsX,
                        vX,
                        rX,
                        cpBt,
                        tQsKt,
                        vKt,
                        rKt,
                        BC // 16,
                        tail_load=lambda: _loadb0(cpBt, tKsQt, vGt),
                    )
                    accQ[0].store((accQ[0].load() + accQ[1].load()) * scl)
                    cute.copy(r2q, r2q.retile(accQ[0]), tQst)
                    pf = Int32(0)
                    if (qn - nrow >= Int32(BR)) and ((tile_split != Int32(0)) or (RS == Int32(1))):
                        ld_step(
                            mQ,
                            mGo,
                            mHm,
                            mLse,
                            wDelD,
                            mAm,
                            mSid,
                            mPos,
                            qbase,
                            gbase,
                            sq_n,
                            sgo_n,
                            sList,
                            (qh + Int32(BR)) & Int32(255),
                            Int32(BR),
                            fQ,
                            fG,
                            fR,
                            fI,
                            g2s,
                            tid,
                            p,
                            h,
                            hd,
                            NR,
                            N,
                            row0,
                            H,
                            HL,
                            BR,
                        )
                        pf = Int32(1)
                    cute.arch.barrier()
                    gqa = _dq_rows(sList, qh, warp_i, dqbase, sdq_n, BR // (NTD // 32))
                    flush_el = lambda kk, t: _flush_dq(  # noqa: E731
                        kk * 6 + t, 6 * (BR // 16), mDq, gqa, sQst, warp_i, lane
                    )  # noqa: E731
                    part.fill(0.0)
                    _x6_gemm(
                        tiled_mma,
                        [part],
                        lambda t, kk: 0,
                        cpAt,
                        tVsPt,
                        vPt,
                        rPt,
                        cpBt,
                        tKsQt,
                        vGt,
                        rGt,
                        BR // 16,
                        None,
                        flush_el,
                        preloaded_b=True,
                    )
                    accdK.store(accdK.load() + part.load())
                    cute.arch.barrier()
                js = js + Int32(1)
                jsr = jsr + Int32(1)
                jsr = jsr if jsr < RS else Int32(0)
                qh = (qh + Int32(BR)) & Int32(255)
                qn = qn - nrow
            else:
                if (a % 32) == Int32(0):
                    msl = (a // 32) % 2
                    if tid < 33:
                        ti = a + tid
                        ti = ti if ti < TR else TR
                        sRp[tid] = mRp[p * (TR + 1) + ti]
                    if tid == 0:
                        sMsk[msl] = Int32(0)
                    cute.arch.barrier()
                    e0 = sRp[0]
                    e1 = sRp[32]
                    for ce in cutlass.range(e0 + tid, e1, NTD, unroll=4):
                        if mCols[p * W + ce] == tb:
                            clo = Int32(0)
                            for si in cutlass.range_constexpr(5):
                                if sRp[clo + (16 >> si)] <= ce:
                                    clo = clo + (16 >> si)
                            cute.arch.atomic_or(sMsk.iterator + msl, Int32(1) << clo)
                            if MSKR != Int32(0):
                                sEnt[clo] = (
                                    (Int64(p) * Int64(W) + Int64(ce)) * Int64(KPT)
                                    + Int64((key0 % 128) // BC)
                                ) * Int64(4)
                    cute.arch.barrier()
                    cmask = sMsk[msl]
                    if MSKR != Int32(0):
                        if tid < 128:
                            if ((cmask >> (tid // 4)) & Int32(1)) != Int32(0):
                                sMW[tid] = wMask[sEnt[tid // 4] + Int64(tid % 4)]
                        cute.arch.barrier()
                mine = Int32(0)
                if ((cmask >> (a % 32)) & Int32(1)) != Int32(0):
                    mine = Int32(1)
                    if tile_split != Int32(0):
                        if listed != split:
                            mine = Int32(0)
                        listed = listed + Int32(1)
                        listed = listed if listed < RS else Int32(0)
                if mine != Int32(0):
                    crr = a * 128 + tid // TPR
                    found = Int32(0)
                    live = Int32(0)
                    own = Int32(0)
                    if MSKR != Int32(0):
                        crr = a * 128 + warp_i * 32 + lane
                        if warp_i < Int32(4):
                            wv = sMW[(a % 32) * 4 + warp_i]
                            found = (wv >> lane) & Int32(1)
                            live = found
                            own = Int32(1)
                    else:
                        crr = a * 128 + tid // TPR
                        cci = Int32(0)
                        cnz = Int32(0)
                        cpx = Float32(0.0)
                        cpy = Float32(0.0)
                        cpz = Float32(0.0)
                        csd = Int32(-1)
                        if crr < NR:
                            chm = mHm[(p * NR + crr) * H + h]
                            clse = mLse[(p * H + h) * NR + crr]
                            cgi = row0 + crr
                            cam = mAm[p * N + cgi]
                            csd = mSid[p * N + cgi]
                            cpx = mPos[(p * N + cgi) * 3 + 0]
                            cpy = mPos[(p * N + cgi) * 3 + 1]
                            cpz = mPos[(p * N + cgi) * 3 + 2]
                            if (Float32(HARD) - clse) >= Float32(-120.0):
                                cnz = Int32(1)
                            gx = cute.arch.fmax(cute.arch.fmax(blx - cpx, cpx - bhx), Float32(0.0))
                            gy = cute.arch.fmax(cute.arch.fmax(bly - cpy, cpy - bhy), Float32(0.0))
                            gz = cute.arch.fmax(cute.arch.fmax(blz - cpz, cpz - bhz), Float32(0.0))
                            d2b = gx * gx + gy * gy + gz * gz
                            if (chm != Float32(0.0)) and (cam != Int32(0)) and (csd >= Int32(0)):
                                if (cnz != Int32(0)) or (d2b < thr2):
                                    cci = Int32(1)
                        found = Int32(0)
                        pending = Int32(0)
                        if cute.arch.vote_any_sync(cci != Int32(0)):
                            pending = Int32(1)
                        for kg in cutlass.range_constexpr((BC // TPR) // 8):
                            for _ in cutlass.range(pending):
                                if (cci != Int32(0)) and (found == Int32(0)):
                                    for ki in cutlass.range_constexpr(8):
                                        ckey = (tid % TPR) * (BC // TPR) + (kg * 8 + ki)
                                        cdx = cpx - sCF[ckey * 4 + 0]
                                        cdy = cpy - sCF[ckey * 4 + 1]
                                        cdz = cpz - sCF[ckey * 4 + 2]
                                        cd2 = cdx * cdx + cdy * cdy + cdz * cdz
                                        cok = (
                                            (sCI[ckey * 2 + 0] != Int32(0))
                                            and (sCI[ckey * 2 + 1] == csd)
                                            and ((cd2 < thr2) or (cnz != Int32(0)))
                                        )
                                        found = found | (Int32(1) if cok else Int32(0))
                                if cute.arch.vote_all_sync(
                                    (cci == Int32(0)) or (found != Int32(0))
                                ):
                                    pending = Int32(0)
                        live = found | cute.arch.shuffle_sync_bfly(found, offset=1)
                        own = Int32(1) if (lane % TPR) == Int32(0) else Int32(0)
                    bal = cute.arch.vote_ballot_sync((live & own) != Int32(0))
                    pre = cute.arch.popc(bal & ((Int32(1) << lane) - Int32(1)))
                    if lane == 0:
                        sWc[warp_i] = cute.arch.popc(bal)
                    cute.arch.barrier()
                    cbase = Int32(0)
                    ctot = Int32(0)
                    for w in cutlass.range_constexpr(NTD // 32):
                        cwv = sWc[w]
                        ctot = ctot + cwv
                        cbase = cbase + (cwv if w < warp_i else Int32(0))
                    if (live & own) != Int32(0):
                        sList[(qh + qn + cbase + pre) & 255] = crr
                    cute.arch.barrier()
                    qn = qn + ctot
                a = a + Int32(1)
            rem = (TR - a) + qn
        cute.arch.barrier()
        sKst = cute.make_tensor(
            cute.recast_ptr(sK.iterator, dtype=Float32),
            cute.make_layout((BC, DH), stride=(DH + 8, 1)),
        )
        sVst = cute.make_tensor(
            cute.recast_ptr(sV.iterator, dtype=Float32),
            cute.make_layout((BC, DH), stride=(DH + 8, 1)),
        )
        accdK.store(accdK.load() * scl)
        cute.copy(r2q, r2q.retile(accdK), r2q.partition_D(sKst))
        cute.copy(r2q, r2q.retile(accdV), r2q.partition_D(sVst))
        cute.arch.barrier()
        dkbase = Int64(p) * Int64(sdk_p) + Int64(h) * Int64(sdk_h)
        dvbase = Int64(p) * Int64(sdv_p) + Int64(h) * Int64(sdv_h)
        for qi in cutlass.range_constexpr(BC // (NTD // 32)):
            srow = warp_i * (BC // (NTD // 32)) + qi
            logical = key0 + srow
            if logical < N:
                jj = logical
                if cutlass.const_expr(MSK):
                    jj = key0 + sCFI[srow * 4 + 3]
                okb = dkbase + Int64(jj) * Int64(sdk_n)
                ovb = dvbase + Int64(jj) * Int64(sdv_n)
                for qj in cutlass.range_constexpr(DH // 32):
                    col = qj * 32 + lane
                    if RS == Int32(1):
                        (mDk.iterator + (okb + Int64(col))).store(sKst[srow, col])
                        (mDv.iterator + (ovb + Int64(col))).store(sVst[srow, col])
                    else:
                        cute.arch.atomic_add(mDk.iterator + (okb + Int64(col)), sKst[srow, col])
                        cute.arch.atomic_add(mDv.iterator + (ovb + Int64(col)), sVst[srow, col])
        if cutlass.const_expr(WG):
            for kc in cutlass.range_constexpr(NKT):
                for k3 in cutlass.range_constexpr(3):
                    v_ = colacc[kc, k3]
                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=4)
                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=8)
                    v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=16)
                    colacc[kc, k3] = v_
            if lane < 4:
                for kc in cutlass.range_constexpr(NKT):
                    key = tScS[(kc % 2) + 4 * (kc // 2)][1]
                    for k3 in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(sDpc.iterator + (key * 4 + k3), colacc[kc, k3])
            cute.arch.barrier()
            if tid < BC * 3:
                kc_ = tid // 3
                k3 = tid % 3
                logical = key0 + kc_
                if logical < N:
                    jc_ = logical
                    if cutlass.const_expr(MSK):
                        jc_ = key0 + sCFI[kc_ * 4 + 3]
                    vsum = sDpc[kc_ * 4 + k3]
                    cute.arch.atomic_add(mDposw.iterator + ((p * N + jc_) * 3 + k3), vsum)
        if cutlass.const_expr(WP):
            for o in cutlass.range_constexpr(5):
                dpc = dpc + cute.arch.shuffle_sync_bfly(dpc, offset=16 >> o)
                dpa = dpa + cute.arch.shuffle_sync_bfly(dpa, offset=16 >> o)
                dpb = dpb + cute.arch.shuffle_sync_bfly(dpb, offset=16 >> o)
            if lane == 0:
                sRed[warp_i * 3 + 0] = dpc
                sRed[warp_i * 3 + 1] = dpa
                sRed[warp_i * 3 + 2] = dpb
            cute.arch.barrier()
            if tid < 3:
                acc = Float32(0.0)
                for ww in cutlass.range_constexpr(NTD // 32):
                    acc = acc + sRed[ww * 3 + tid]
                cute.arch.atomic_add(mDpar.iterator + (p * 6 + 3 + tid), acc)


@cute.kernel
def k_dcls(
    mHm: cute.Tensor,
    mLse: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    wPerm: cute.Tensor,
    wMask: cute.Tensor,
    N: Int32,
    NR: Int32,
    row0: Int32,
    TR: Int32,
    W: Int32,
    ES: Int32,
    H: cutlass.Constexpr[int],
    HL: cutlass.Constexpr[int],
    BC: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    warp_i = cute.arch.warp_idx()
    KPT = 128 // BC
    es = bid % ES
    p = (bid // ES) // TR
    a = (bid // ES) % TR
    smem = cutlass.utils.SmemAllocator()
    sKF = smem.allocate_tensor(Float32, cute.make_layout(128 * 4), byte_alignment=16)
    sKI = smem.allocate_tensor(Int32, cute.make_layout(128 * 2), byte_alignment=16)
    sBx = smem.allocate_tensor(Float32, cute.make_layout(4 * 8), byte_alignment=16)
    c1 = mPar[4]
    thr2 = (c1 * Float32(1.0001)) * (c1 * Float32(1.0001))
    r = tid % 128
    crr = a * 128 + r
    rok = Int32(0)
    cnz = Int32(0)
    cpx = Float32(0.0)
    cpy = Float32(0.0)
    cpz = Float32(0.0)
    csd = Int32(-1)
    if crr < NR:
        anyh = Int32(0)
        for hh in cutlass.range_constexpr(HL, H):
            if mHm[(p * NR + crr) * H + hh] != Float32(0.0):
                anyh = Int32(1)
                if (Float32(HARD) - mLse[(p * H + hh) * NR + crr]) >= Float32(-120.0):
                    cnz = Int32(1)
        cgi = row0 + crr
        cam = mAm[p * N + cgi]
        csd = mSid[p * N + cgi]
        cpx = mPos[(p * N + cgi) * 3 + 0]
        cpy = mPos[(p * N + cgi) * 3 + 1]
        cpz = mPos[(p * N + cgi) * 3 + 2]
        if (anyh != Int32(0)) and (cam != Int32(0)) and (csd >= Int32(0)):
            rok = Int32(1)
    e0 = mRp[p * (TR + 1) + a]
    e1 = mRp[p * (TR + 1) + a + 1]
    for e in cutlass.range(e0 + es, e1, ES):
        tb = mCols[p * W + e]
        if tid < 128:
            logical = Int64(tb) * Int64(128) + Int64(tid)
            jj = logical
            if logical < Int64(N):
                jj = Int64(tb) * Int64(128) + Int64(wPerm[Int64(p) * Int64(N) + logical])
            amv = Int32(0)
            sdv = Int32(-1)
            px = Float32(0.0)
            py = Float32(0.0)
            pz_ = Float32(0.0)
            if jj < N:
                amv = mAm[p * N + jj]
                sdv = mSid[p * N + jj]
                px = mPos[(p * N + jj) * 3 + 0]
                py = mPos[(p * N + jj) * 3 + 1]
                pz_ = mPos[(p * N + jj) * 3 + 2]
            sKI[tid * 2 + 0] = amv
            sKI[tid * 2 + 1] = sdv
            sKF[tid * 4 + 0] = px
            sKF[tid * 4 + 1] = py
            sKF[tid * 4 + 2] = pz_
            BIG = Float32(3.0e38)
            bx0 = BIG
            by0 = BIG
            bz0 = BIG
            bx1 = -BIG
            by1 = -BIG
            bz1 = -BIG
            if (amv != Int32(0)) and (sdv >= Int32(0)):
                bx0 = px
                by0 = py
                bz0 = pz_
                bx1 = px
                by1 = py
                bz1 = pz_
            for o in cutlass.range_constexpr(5):
                bx0 = cute.arch.fmin(bx0, cute.arch.shuffle_sync_bfly(bx0, offset=16 >> o))
                by0 = cute.arch.fmin(by0, cute.arch.shuffle_sync_bfly(by0, offset=16 >> o))
                bz0 = cute.arch.fmin(bz0, cute.arch.shuffle_sync_bfly(bz0, offset=16 >> o))
                bx1 = cute.arch.fmax(bx1, cute.arch.shuffle_sync_bfly(bx1, offset=16 >> o))
                by1 = cute.arch.fmax(by1, cute.arch.shuffle_sync_bfly(by1, offset=16 >> o))
                bz1 = cute.arch.fmax(bz1, cute.arch.shuffle_sync_bfly(bz1, offset=16 >> o))
            if lane == 0:
                sBx[warp_i * 8 + 0] = bx0
                sBx[warp_i * 8 + 1] = by0
                sBx[warp_i * 8 + 2] = bz0
                sBx[warp_i * 8 + 3] = bx1
                sBx[warp_i * 8 + 4] = by1
                sBx[warp_i * 8 + 5] = bz1
        cute.arch.barrier()
        for kq in cutlass.range_constexpr((KPT + 1) // 2):
            kh = tid // 128 + 2 * kq
            if kh < KPT:
                w0 = kh * (BC // 32)
                blx = sBx[w0 * 8 + 0]
                bly = sBx[w0 * 8 + 1]
                blz = sBx[w0 * 8 + 2]
                bhx = sBx[w0 * 8 + 3]
                bhy = sBx[w0 * 8 + 4]
                bhz = sBx[w0 * 8 + 5]
                for w in cutlass.range_constexpr(1, BC // 32):
                    blx = cute.arch.fmin(blx, sBx[(w0 + w) * 8 + 0])
                    bly = cute.arch.fmin(bly, sBx[(w0 + w) * 8 + 1])
                    blz = cute.arch.fmin(blz, sBx[(w0 + w) * 8 + 2])
                    bhx = cute.arch.fmax(bhx, sBx[(w0 + w) * 8 + 3])
                    bhy = cute.arch.fmax(bhy, sBx[(w0 + w) * 8 + 4])
                    bhz = cute.arch.fmax(bhz, sBx[(w0 + w) * 8 + 5])
                gx = cute.arch.fmax(cute.arch.fmax(blx - cpx, cpx - bhx), Float32(0.0))
                gy = cute.arch.fmax(cute.arch.fmax(bly - cpy, cpy - bhy), Float32(0.0))
                gz = cute.arch.fmax(cute.arch.fmax(blz - cpz, cpz - bhz), Float32(0.0))
                d2b = gx * gx + gy * gy + gz * gz
                cci = Int32(0)
                if rok != Int32(0):
                    if (cnz != Int32(0)) or (d2b < thr2):
                        cci = Int32(1)
                found = Int32(0)
                pending = Int32(0)
                if cute.arch.vote_any_sync(cci != Int32(0)):
                    pending = Int32(1)
                for kg in cutlass.range_constexpr(BC // 8):
                    for _ in cutlass.range(pending):
                        if (cci != Int32(0)) and (found == Int32(0)):
                            for ki in cutlass.range_constexpr(8):
                                ckey = kh * BC + kg * 8 + ki
                                cdx = cpx - sKF[ckey * 4 + 0]
                                cdy = cpy - sKF[ckey * 4 + 1]
                                cdz = cpz - sKF[ckey * 4 + 2]
                                cd2 = cdx * cdx + cdy * cdy + cdz * cdz
                                cok = (
                                    (sKI[ckey * 2 + 0] != Int32(0))
                                    and (sKI[ckey * 2 + 1] == csd)
                                    and ((cd2 < thr2) or (cnz != Int32(0)))
                                )
                                found = found | (Int32(1) if cok else Int32(0))
                        if cute.arch.vote_all_sync((cci == Int32(0)) or (found != Int32(0))):
                            pending = Int32(0)
                bal = cute.arch.vote_ballot_sync(found != Int32(0))
                if lane == 0:
                    wMask[
                        (Int64(p) * Int64(W) + Int64(e)) * Int64(KPT * 4)
                        + Int64(kh * 4 + (warp_i % 4))
                    ] = bal
        cute.arch.barrier()
