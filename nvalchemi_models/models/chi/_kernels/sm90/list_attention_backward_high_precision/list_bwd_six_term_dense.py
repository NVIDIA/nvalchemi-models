# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.base_dsl.array import LoadCacheModifier as _LCM
from cutlass.cute.nvgpu import warp
from cutlass.experimental import primitives as prims

DH = 128
CAP_KNEE = 8.0
CAP_W = 2.0
EPS2 = 1e-12
DM_T = 256
DM_C = 64
GW = 4
GT = 128
DM_BR = 16
PLD = 136
VLD = 136
SLD = 24
PB6 = (2, 1, 0)
PA6 = ((0,), (1, 0), (2, 1, 0))
SMALL_A = (2, 0, 1, 1, 0)
SMALL_B = (0, 2, 1, 0, 1)
TC_T = 1024
CH = 128


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def ld4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)), frag)


@cute.jit
def atom1(t: cute.Tensor, off, v):
    cute.arch.atomic_add(t.iterator + off, v, scope="gpu")


@cute.jit
def atom2(t: cute.Tensor, off, a, b):
    v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    v2[0] = a
    v2[1] = b
    cute.arch.atomic_add(gptr(t, off, Float32, 8), v2.load(), scope="gpu")


@cute.jit
def wsum(v):
    for o in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << o)
    return v


@cute.jit
def fabs(x):
    return cute.arch.fmax(x, -x)


@cute.jit
def cap_fn(x):
    ax = fabs(x)
    c = x
    g = Float32(1.0)
    if ax > Float32(CAP_KNEE):
        e = cute.math.exp((ax - Float32(CAP_KNEE)) * Float32(-2.0 / CAP_W), fastmath=True)
        r = cute.arch.rcp_approx(Float32(1.0) + e)
        y = Float32(CAP_KNEE) + Float32(CAP_W) * ((Float32(1.0) - e) * r)
        c = y if x >= Float32(0.0) else -y
        g = Float32(4.0) * e * r * r
    return c, g


@cute.jit
def taper_fn(d, c, rdl):
    u = cute.arch.fmin(cute.arch.fmax((d - c) * rdl + Float32(1.0), Float32(0.0)), Float32(1.0))
    t = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
    tp = Float32(-6.0) * rdl * u * (Float32(1.0) - u)
    return t, tp


@cute.jit
def cap_bf(x):
    ax = fabs(x)
    big = ax > Float32(CAP_KNEE)
    e = cute.math.exp((ax - Float32(CAP_KNEE)) * Float32(-2.0 / CAP_W), fastmath=True)
    r = cute.arch.rcp_approx(Float32(1.0) + e)
    y = Float32(CAP_KNEE) + Float32(CAP_W) * ((Float32(1.0) - e) * r)
    ys = y if x >= Float32(0.0) else -y
    c = ys if big else x
    g4e = Float32(4.0) * e * r * r
    g = g4e if big else Float32(1.0)
    return c, g


@cute.jit
def envelope_bf(d2, d2z, rinv, rc, l2rc, a, b):
    l2x = Float32(0.5) * cute.math.log2(d2 if d2z else Float32(1.0), approx=True, ftz=True) + l2rc
    xa0 = cute.math.exp2(a * l2x, approx=True, ftz=True)
    xa = xa0 if d2z else Float32(0.0)
    inner = Float32(1.0) - xa
    pos = inner > Float32(0.0)
    l2i = cute.math.log2(inner if pos else Float32(1.0), approx=True, ftz=True)
    ipm1 = cute.math.exp2((b - Float32(1.0)) * l2i, approx=True, ftz=True)
    env0 = ipm1 * inner
    env = env0 if pos else Float32(0.0)
    om = Float32(1.0) - env
    g = b * a * ipm1
    ed0 = -g * xa * rinv
    ec0 = g * xa * rc
    ea0 = -b * ipm1 * xa * (l2x * Float32(0.6931471805599453))
    eb0 = env * (l2i * Float32(0.6931471805599453))
    ed = ed0 if pos else Float32(0.0)
    ec = ec0 if pos else Float32(0.0)
    ea = ea0 if pos else Float32(0.0)
    eb = eb0 if pos else Float32(0.0)
    return env, om, ed, ec, ea, eb


@cute.jit
def bf2_word(v: cute.TensorSSA):
    wv = cute.make_rmem_tensor(cute.make_layout(1), Int32)
    wv.store(cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(v), (2,), BFloat16).bitcast(Int32))
    w = wv[0]
    u = cute.make_rmem_tensor(cute.make_layout(2), Int32)
    u[0] = w << 16
    u[1] = w & Int32(-65536)
    return w, u.load().bitcast(Float32)


@cute.jit
def split3w(
    src: cute.Tensor, hw: cute.Tensor, mw: cute.Tensor, lw: cute.Tensor, n: cutlass.Constexpr[int]
):
    f2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    for e in cutlass.range_constexpr(n // 2):
        f2[0] = src[2 * e]
        f2[1] = src[2 * e + 1]
        x = f2.load()
        wh, hf = bf2_word(x)
        r1 = x - hf
        wm, mf = bf2_word(r1)
        r2 = r1 - mf
        u2 = cute.make_rmem_tensor(cute.make_layout(1), Int32)
        u2.store(cute.TensorSSA(cute.arch.cvt_f32x2_bf16x2(r2), (2,), BFloat16).bitcast(Int32))
        hw[e] = wh
        mw[e] = wm
        lw[e] = u2[0]


@cute.jit
def store_split4(src: cute.Tensor, base: cute.Tensor, off: Int32, pstride: Int32):
    w = cute.make_rmem_tensor(cute.make_layout((2, 3)), Int32)
    split3w(src, w[None, 0], w[None, 1], w[None, 2], 4)
    for pc in cutlass.range_constexpr(3):
        dst = cute.make_tensor(
            base.iterator + cute.assume(off + Int32(pc) * pstride, divby=4), cute.make_layout(4)
        )
        cute.recast_tensor(dst, Int32).store(w[None, pc].load())


@cute.jit
def prep_body(
    bq,
    mRowptr: cute.Tensor,
    mCols: cute.Tensor,
    mCp: cute.Tensor,
    mTrow: cute.Tensor,
    mTre: cute.Tensor,
    mMsk: cute.Tensor,
    mPar: cute.Tensor,
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mHm: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mRf: cute.Tensor,
    P: Int32,
    N: Int64,
    NR: Int32,
    row0: Int32,
    H: Int32,
    HL: Int32,
    TR: Int32,
    T: Int32,
    W: Int64,
    NRB: Int32,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
):
    if bq < P:
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        p64 = Int64(bq)
        base = p64 * (Int64(2) * Int64(T) + Int64(1))
        fl = base + Int64(T) + Int64(1)
        rp = p64 * Int64(TR + 1)
        t = Int32(tidx)
        while t < Int32(2) * T + Int32(1):
            st(mCp, base + Int64(t), Int32(0))
            t = t + Int32(TC_T)
        cute.arch.barrier()
        ne = ld(mRowptr, rp + Int64(TR))
        e = Int32(tidx)
        while e < ne:
            b = ld(mCols, p64 * W + Int64(e))
            if b >= 0 and b < T:
                cute.arch.atomic_add(mCp.iterator + (fl + Int64(b)), Int32(1), scope="gpu")
            e = e + Int32(TC_T)
        cute.arch.barrier()
        if tidx < 32:
            run = Int32(0)
            c0 = Int32(0)
            while c0 < T:
                b = c0 + lane
                v = Int32(0)
                if b < T:
                    v = ld(mCp, fl + Int64(b))
                x = v
                for o in cutlass.range_constexpr(5):
                    y = cute.arch.shuffle_sync_up(x, offset=1 << o)
                    if lane >= (1 << o):
                        x = x + y
                if b < T:
                    st(mCp, base + Int64(b) + Int64(1), run + x)
                    st(mCp, fl + Int64(b), Int32(0))
                run = run + cute.arch.shuffle_sync(x, 31)
                c0 = c0 + Int32(32)
        cute.arch.barrier()
        U = Int32((N + Int64(63)) // Int64(64))
        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Int32, cute.make_layout(1024 + 32), byte_alignment=16)
        wid = tidx // 32
        sH[tidx] = Int32(0)
        mx = Int32(0)
        b = Int32(tidx)
        while b < T:
            c = ld(mCp, base + Int64(b) + Int64(1)) - ld(mCp, base + Int64(b))
            mx = c if c > mx else mx
            b = b + Int32(TC_T)
        for o in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_bfly(mx, offset=1 << o)
            mx = y if y > mx else mx
        if lane == 0:
            sH[1024 + wid] = mx
        cute.arch.barrier()
        mx = Int32(1)
        for w_ in cutlass.range_constexpr(32):
            v = sH[1024 + w_]
            mx = v if v > mx else mx
        b = Int32(tidx)
        while b < U:
            c = ld(mCp, base + Int64(b // 2) + Int64(1)) - ld(mCp, base + Int64(b // 2))
            cute.arch.atomic_add(
                sH.iterator + (Int32(1023) - (c * Int32(1023)) // mx), Int32(1), scope="cta"
            )
            b = b + Int32(TC_T)
        cute.arch.barrier()
        if tidx < 32:
            hs = Int32(0)
            for k in cutlass.range_constexpr(32):
                hs = hs + sH[lane * 32 + k]
            x = hs
            for o in cutlass.range_constexpr(5):
                y = cute.arch.shuffle_sync_up(x, offset=1 << o)
                if lane >= (1 << o):
                    x = x + y
            ex = x - hs
            for k in cutlass.range_constexpr(32):
                v = sH[lane * 32 + k]
                sH[lane * 32 + k] = ex
                ex = ex + v
        cute.arch.barrier()
        pbase = Int64(P) * (Int64(2) * Int64(T) + Int64(1)) + p64 * Int64(2) * Int64(T)
        b = Int32(tidx)
        while b < U:
            c = ld(mCp, base + Int64(b // 2) + Int64(1)) - ld(mCp, base + Int64(b // 2))
            slot = cute.arch.atomic_add(
                sH.iterator + (Int32(1023) - (c * Int32(1023)) // mx), Int32(1), scope="cta"
            )
            st(mCp, pbase + Int64(slot), b)
            b = b + Int32(TC_T)
        e = Int32(tidx)
        while e < ne:
            b = ld(mCols, p64 * W + Int64(e))
            if b >= 0 and b < T:
                lo = Int32(0)
                hi = TR
                while hi - lo > Int32(1):
                    md = (lo + hi) // Int32(2)
                    if ld(mRowptr, rp + Int64(md)) <= e:
                        lo = md
                    else:
                        hi = md
                slot = cute.arch.atomic_add(mCp.iterator + (fl + Int64(b)), Int32(1), scope="gpu")
                tpos = p64 * W + Int64(ld(mCp, base + Int64(b)) + slot)
                st(mTrow, tpos, lo)
                st(mTre, tpos, e)
            e = e + Int32(TC_T)

    elif bq >= P + NRB:
        lane = cute.arch.lane_idx()
        tidx, _, _ = cute.arch.thread_idx()
        item = (Int64(bq) - Int64(P) - Int64(NRB)) * Int64(TC_T // 32) + Int64(tidx // 32)
        if item < Int64(P) * W * Int64(2):
            p64 = item // (W * Int64(2))
            rem = item - p64 * W * Int64(2)
            e = Int32(rem // Int64(2))
            hf = Int32(rem % Int64(2))
            rp = p64 * Int64(TR + 1)
            ne = ld(mRowptr, rp + Int64(TR))
            if e < ne:
                b = ld(mCols, p64 * W + Int64(e))
                if b >= 0 and b < T:
                    lo = Int32(0)
                    hi = TR
                    while hi - lo > Int32(1):
                        md = (lo + hi) // Int32(2)
                        if ld(mRowptr, rp + Int64(md)) <= e:
                            lo = md
                        else:
                            hi = md
                    c1 = ld(mPar, 4)
                    thr = (c1 * c1) * Float32(1.0001)
                    csd = cute.make_rmem_tensor(cute.make_layout(2), Int32)
                    cps = cute.make_rmem_tensor(cute.make_layout((3, 2)), Float32)
                    for m in cutlass.range_constexpr(2):
                        j = Int64(b) * Int64(128) + Int64(
                            hf * 64 + 16 * (lane // 8) + 2 * (lane % 8) + m
                        )
                        csd[m] = Int32(-2)
                        cps[0, m] = Float32(0.0)
                        cps[1, m] = Float32(0.0)
                        cps[2, m] = Float32(0.0)
                        if j < N:
                            jrow = p64 * N + j
                            if ld(mAmask, jrow) != 0:
                                sj = ld(mSid, jrow)
                                if sj >= 0:
                                    csd[m] = sj
                                cps[0, m] = ld(mPos, jrow * Int64(3))
                                cps[1, m] = ld(mPos, jrow * Int64(3) + Int64(1))
                                cps[2, m] = ld(mPos, jrow * Int64(3) + Int64(2))
                    word = Int32(0)
                    for t in cutlass.range_constexpr(8):
                        i = lo * Int32(128) + Int32(16 * t) + (lane % 16)
                        rsd = Int32(-3)
                        rx0 = Float32(0.0)
                        ry0 = Float32(0.0)
                        rz0 = Float32(0.0)
                        if i < NR:
                            prow = p64 * N + Int64(row0) + Int64(i)
                            if ld(mAmask, prow) != 0:
                                sv = ld(mSid, prow)
                                if sv >= 0:
                                    rsd = sv
                                    rx0 = ld(mPos, prow * Int64(3))
                                    ry0 = ld(mPos, prow * Int64(3) + Int64(1))
                                    rz0 = ld(mPos, prow * Int64(3) + Int64(2))
                        live = Int32(0)
                        for r in cutlass.range_constexpr(16):
                            sr = cute.arch.shuffle_sync(rsd, r)
                            px = cute.arch.shuffle_sync(rx0, r)
                            py = cute.arch.shuffle_sync(ry0, r)
                            pz = cute.arch.shuffle_sync(rz0, r)
                            for m in cutlass.range_constexpr(2):
                                rx = px - cps[0, m]
                                ry = py - cps[1, m]
                                rz = pz - cps[2, m]
                                ok = (sr == csd[m]) & (rx * rx + ry * ry + rz * rz < thr)
                                live = live | (Int32(1) if ok else Int32(0))
                        bal = cute.arch.vote_ballot_sync(live != 0)
                        for sl in cutlass.range_constexpr(4):
                            if ((bal >> Int32(8 * sl)) & Int32(255)) != Int32(0):
                                word = word | Int32(((1 << (4 * t + sl)) ^ 0x80000000) - 0x80000000)
                    if lane == 0:
                        st(mMsk, (p64 * W + Int64(e)) * Int64(2) + Int64(hf), word)

    else:
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        HD = Int64(H) - Int64(HL)
        gw = (Int64(bq) - Int64(P)) * Int64(TC_T // 32) + Int64(tidx // 32)
        NRP = Int64(TR) * Int64(128)
        if gw < Int64(P) * HD * NRP:
            i64 = gw % NRP
            ph = gw // NRP
            hd = ph % HD
            p64 = ph // HD
            h64 = Int64(HL) + hd
            prow = p64 * N + Int64(row0) + i64
            sdv = Int32(-1)
            hm = Float32(0.0)
            amr = Int32(0)
            if i64 < Int64(NR):
                sdv = ld(mSid, prow)
                hm = ld(mHm, (p64 * Int64(NR) + i64) * Int64(H) + h64)
                amr = ld(mAmask, prow)
            rsd = Int32(-3)
            px = Float32(0.0)
            py = Float32(0.0)
            pz = Float32(0.0)
            lsv = Float32(0.0)
            dl = Float32(0.0)
            if amr != 0 and sdv >= 0 and hm != Float32(0.0):
                rsd = sdv
                px = ld(mPos, prow * Int64(3))
                py = ld(mPos, prow * Int64(3) + Int64(1))
                pz = ld(mPos, prow * Int64(3) + Int64(2))
                lsv = ld(mLse, (p64 * Int64(H) + h64) * Int64(NR) + i64)
                g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                o4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                ld4(mGo, p64 * sgo_p + i64 * sgo_n + h64 * sgo_h + Int64(4 * lane), g4)
                ld4(
                    mO32,
                    ((p64 * Int64(NR) + i64) * Int64(H) + h64) * Int64(DH) + Int64(4 * lane),
                    o4,
                )
                for e in cutlass.range_constexpr(4):
                    g4[e] = g4[e] * hm
                dl = (g4[0] * o4[0] + g4[1] * o4[1]) + (g4[2] * o4[2] + g4[3] * o4[3])
                dl = wsum(dl)
            if lane == 0:
                ro = gw * Int64(8)
                st(mRf, ro, px)
                st(mRf, ro + Int64(1), py)
                st(mRf, ro + Int64(2), pz)
                st(mRf, ro + Int64(3), lsv)
                st(mRf, ro + Int64(4), dl)
                st(mRf, ro + Int64(5), hm if rsd >= 0 else Float32(0.0))
                st(cute.recast_tensor(mRf, Int32), ro + Int64(6), rsd)
                st(mRf, ro + Int64(7), Float32(0.0))


@cute.jit
def stage_step(
    i0n,
    rbo,
    mRf: cute.Tensor,
    mQ: cute.Tensor,
    mGo: cute.Tensor,
    sStg: cute.Tensor,
    sRf: cute.Tensor,
    gstg,
    p64,
    h64,
    NR,
    rbase,
    sq_p,
    sq_h,
    sq_n,
    sgo_p,
    sgo_n,
    sgo_h,
    gt,
):
    if gt < 2 * DM_BR:
        prims.cp_async_shared_global(
            gptr(sRf, Int64((rbo + gt // 2) * 8 + 4 * (gt % 2)), Float32, 16),
            gptr(mRf, (rbase + Int64(i0n + gt // 2)) * Int64(8) + Int64(4 * (gt % 2)), Float32, 16),
            16,
            _LCM.CG,
        )
    for u in cutlass.range_constexpr(DM_BR * 32 // GT):
        idx = gt + GT * u
        r = idx // 32
        k4 = idx % 32
        i = i0n + r
        nb = 16 if i < NR else 0
        ic = i if i < NR else NR - 1
        prims.cp_async_shared_global(
            gptr(sStg, Int64(gstg + r * DH + 4 * k4), Float32, 16),
            gptr(mQ, p64 * sq_p + h64 * sq_h + Int64(ic) * sq_n + Int64(4 * k4), Float32, 16),
            16,
            _LCM.CG,
            cp_size=nb,
        )
        prims.cp_async_shared_global(
            gptr(sStg, Int64(gstg + DM_BR * DH + r * DH + 4 * k4), Float32, 16),
            gptr(mGo, p64 * sgo_p + Int64(ic) * sgo_n + h64 * sgo_h + Int64(4 * k4), Float32, 16),
            16,
            _LCM.CG,
            cp_size=nb,
        )
    cute.arch.cp_async_commit_group()


@cute.kernel
def k_dmma(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mPos: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mPar: cute.Tensor,
    mHm: cute.Tensor,
    mLse: cute.Tensor,
    mGo: cute.Tensor,
    mO32: cute.Tensor,
    mCp: cute.Tensor,
    mTrow: cute.Tensor,
    mTre: cute.Tensor,
    mMsk: cute.Tensor,
    mRf: cute.Tensor,
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDpar: cute.Tensor,
    mDpos: cute.Tensor,
    N: Int64,
    NR: Int32,
    row0: Int32,
    H: Int32,
    HL: Int32,
    T: Int32,
    T_R: Int32,
    W: Int64,
    NSPL: Int32,
    scale: Float32,
    sq_p: Int64,
    sq_h: Int64,
    sq_n: Int64,
    sk_p: Int64,
    sk_h: Int64,
    sk_n: Int64,
    sv_p: Int64,
    sv_h: Int64,
    sv_n: Int64,
    sgo_p: Int64,
    sgo_n: Int64,
    sgo_h: Int64,
    sdq_p: Int64,
    sdq_h: Int64,
    sdq_n: Int64,
    sdk_p: Int64,
    sdk_h: Int64,
    sdk_n: Int64,
    sdv_p: Int64,
    sdv_h: Int64,
    sdv_n: Int64,
    WANT_GEOM: cutlass.Constexpr[bool],
    WANT_PARAMS: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    wid = tidx // 32
    grp = wid // GW
    wl = wid % GW
    gt = tidx % GT
    g = lane // 4
    tq = lane % 4
    bx, _, bp = cute.arch.block_idx()
    HD = H - HL
    by = bx % HD
    bsl = bx // HD
    slt = bsl // NSPL
    spl = bsl % NSPL
    p64 = Int64(bp)
    h64 = Int64(HL) + Int64(by)
    bid = Int32(1) + grp

    smem = cutlass.utils.SmemAllocator()
    sKr = smem.allocate_tensor(BFloat16, cute.make_layout(3 * DM_C * PLD), byte_alignment=16)
    sVr = smem.allocate_tensor(BFloat16, cute.make_layout(3 * DM_C * PLD), byte_alignment=16)
    sQa = smem.allocate_tensor(BFloat16, cute.make_layout(2 * 3 * DM_BR * PLD), byte_alignment=16)
    sGa = smem.allocate_tensor(BFloat16, cute.make_layout(2 * 3 * DM_BR * PLD), byte_alignment=16)
    sSa_ = smem.allocate_tensor(BFloat16, cute.make_layout(2 * 3 * DM_C * SLD), byte_alignment=16)
    sStg = smem.allocate_tensor(Float32, cute.make_layout(2 * 2 * DM_BR * DH), byte_alignment=16)
    sRfa = smem.allocate_tensor(Float32, cute.make_layout(2 * 2 * DM_BR * 8), byte_alignment=16)
    sRga = smem.allocate_tensor(Float32, cute.make_layout(2 * GW * DM_BR * 3), byte_alignment=16)
    sLa = smem.allocate_tensor(Int32, cute.make_layout(2 * CH * 8), byte_alignment=16)
    sCp = smem.allocate_tensor(Float32, cute.make_layout(DM_C * 4), byte_alignment=16)
    sCpi = cute.recast_tensor(sCp, Int32)
    sCnta = smem.allocate_tensor(Int32, cute.make_layout(2 * GW), byte_alignment=16)
    sQr = cute.make_tensor(
        sQa.iterator + cute.assume(grp * (3 * DM_BR * PLD), divby=8),
        cute.make_layout(3 * DM_BR * PLD),
    )
    sGr = cute.make_tensor(
        sGa.iterator + cute.assume(grp * (3 * DM_BR * PLD), divby=8),
        cute.make_layout(3 * DM_BR * PLD),
    )
    sSr = cute.make_tensor(
        sSa_.iterator + cute.assume(grp * (3 * DM_C * SLD), divby=8),
        cute.make_layout(3 * DM_C * SLD),
    )
    sRf = cute.make_tensor(
        sRfa.iterator + cute.assume(grp * (2 * DM_BR * 8), divby=8), cute.make_layout(2 * DM_BR * 8)
    )
    sRii = cute.recast_tensor(sRf, Int32)
    sL = cute.make_tensor(
        sLa.iterator + cute.assume(grp * (CH * 8), divby=8), cute.make_layout(CH * 8)
    )
    sRg = cute.make_tensor(
        sRga.iterator + cute.assume(grp * (GW * DM_BR * 3), divby=8),
        cute.make_layout(GW * DM_BR * 3),
    )
    gstg = grp * (2 * DM_BR * DH)

    f4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    g4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    for u in cutlass.range_constexpr((2 * 3 * DM_C * SLD + DM_T - 1) // DM_T):
        if tidx + DM_T * u < 2 * 3 * DM_C * SLD:
            sSa_[tidx + DM_T * u] = BFloat16(0.0)
    colg = cute.make_rmem_tensor(cute.make_layout((3, 2)), Float32)
    colg.fill(0.0)
    c1 = ld(mPar, 4)
    rc1 = Float32(1.0) / c1
    l2rc1 = cute.math.log2(rc1)
    a1 = ld(mPar, 5)
    b1 = ld(mPar, 6)
    m1 = ld(mPar, 7)
    rdl = Float32(1.0) / ld(mPar, 8)
    c1sq = c1 * c1
    dpc = Float32(0.0)
    dpa = Float32(0.0)
    dpb = Float32(0.0)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    _, _, gz = cute.arch.grid_dim()
    bt = ld(
        mCp, Int64(gz) * (Int64(2) * Int64(T) + Int64(1)) + p64 * Int64(2) * Int64(T) + Int64(slt)
    )
    j0 = Int64(bt) * Int64(DM_C)
    if tidx < DM_C:
        j = j0 + Int64(tidx)
        csd = Int32(-2)
        cx0 = Float32(0.0)
        cy0 = Float32(0.0)
        cz0 = Float32(0.0)
        if j < N:
            jrow = p64 * N + j
            if ld(mAmask, jrow) != 0:
                sj = ld(mSid, jrow)
                if sj >= 0:
                    csd = sj
                cx0 = ld(mPos, jrow * Int64(3))
                cy0 = ld(mPos, jrow * Int64(3) + Int64(1))
                cz0 = ld(mPos, jrow * Int64(3) + Int64(2))
        sCp[tidx * 4] = cx0
        sCp[tidx * 4 + 1] = cy0
        sCp[tidx * 4 + 2] = cz0
        sCpi[tidx * 4 + 3] = csd
    cbase = p64 * (Int64(2) * Int64(T) + Int64(1))
    b128 = Int64(bt // 2)
    hf64 = Int64(bt % 2)
    cbeg = ld(mCp, cbase + b128)
    cend = ld(mCp, cbase + b128 + Int64(1))
    nen = cend - cbeg
    if j0 >= N:
        nen = Int32(0)
    ens = nen if nen > Int32(0) else Int32(1)
    ES = NSPL if NSPL < ens else ens
    SS = NSPL // ES
    q = spl // ES
    per = (nen + ES - Int32(1)) // ES
    walk0 = (spl % ES) * per
    walk1 = walk0 + per
    if walk1 > nen:
        walk1 = nen
    if walk0 > nen:
        walk0 = nen
    if SS > Int32(1):
        if walk1 > walk0:
            l_sw = ld(
                mMsk, (p64 * W + Int64(ld(mTre, p64 * W + Int64(cbeg + walk0)))) * Int64(2) + hf64
            )
            l_lv = Int32(0)
            for t in cutlass.range_constexpr(8):
                if ((l_sw >> Int32(4 * t)) & Int32(15)) != Int32(0):
                    l_lv = l_lv + Int32(1)
            l_ss = (l_lv + Int32(1)) // Int32(2)
            if l_ss < Int32(1):
                l_ss = Int32(1)
            if l_ss < SS:
                SS = l_ss
    if q >= SS:
        walk0 = nen
        walk1 = nen
    k0 = Int32(2) * q + grp
    kS = Int32(2) * SS
    if walk1 > walk0:
        kq = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
        vq = cute.make_rmem_tensor(cute.make_layout((4, 4)), Float32)
        for ub in cutlass.range_constexpr(DM_C * 32 // DM_T // 4):
            for uu in cutlass.range_constexpr(4):
                idx = tidx + DM_T * (4 * ub + uu)
                j = j0 + Int64(idx // 32)
                kq[None, uu].fill(0.0)
                vq[None, uu].fill(0.0)
                if j < N:
                    ld4(
                        mK, p64 * sk_p + h64 * sk_h + j * sk_n + Int64(4 * (idx % 32)), kq[None, uu]
                    )
                    ld4(
                        mV, p64 * sv_p + h64 * sv_h + j * sv_n + Int64(4 * (idx % 32)), vq[None, uu]
                    )
            for uu in cutlass.range_constexpr(4):
                idx = tidx + DM_T * (4 * ub + uu)
                cl = idx // 32
                k4 = idx % 32
                for e in cutlass.range_constexpr(4):
                    f4[e] = kq[e, uu]
                store_split4(f4, sKr, Int32(cl * PLD + 4 * k4), Int32(DM_C * PLD))
                store_split4(vq[None, uu], sVr, Int32(cl * PLD + 4 * k4), Int32(DM_C * PLD))
    tiled_mma = cute.make_tiled_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)))
    thr = tiled_mma.get_slice(lane)
    cpA = cute.make_tiled_copy_A(
        cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
        tiled_mma,
    ).get_slice(lane)
    cpAt = cute.make_tiled_copy_A(
        cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16),
        tiled_mma,
    ).get_slice(lane)
    bcopy_mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), permutation_mnk=(16, 16, 16)
    )
    cpB = cute.make_tiled_copy_B(
        cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
        bcopy_mma,
    ).get_slice(lane)
    cpBt = cute.make_tiled_copy_B(
        cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16),
        bcopy_mma,
    ).get_slice(lane)
    sKw = cute.make_tensor(
        sKr.iterator + cute.assume(16 * wl * PLD, divby=8),
        cute.make_layout((16, DH, 3), stride=(PLD, 1, DM_C * PLD)),
    )
    sQv = cute.make_tensor(
        sQr.iterator, cute.make_layout((DM_BR, DH, 3), stride=(PLD, 1, DM_BR * PLD))
    )
    sGv = cute.make_tensor(
        sGr.iterator, cute.make_layout((DM_BR, DH, 3), stride=(PLD, 1, DM_BR * PLD))
    )
    kA = [tiled_mma.make_fragment_A(thr.partition_A(sKw[None, None, pc])) for pc in range(3)]
    sVw = cute.make_tensor(
        sVr.iterator + cute.assume(16 * wl * PLD, divby=8),
        cute.make_layout((16, DH, 3), stride=(PLD, 1, DM_C * PLD)),
    )
    vA = [tiled_mma.make_fragment_A(thr.partition_A(sVw[None, None, pc])) for pc in range(3)]
    s_vA = cpA.partition_S(sVw)
    r_vA = [cpA.retile(vA[pc]) for pc in range(3)]
    qB = [tiled_mma.make_fragment_B(thr.partition_B(sQv[None, None, pc])) for pc in range(3)]
    gB = [tiled_mma.make_fragment_B(thr.partition_B(sGv[None, None, pc])) for pc in range(3)]
    s_kA = cpA.partition_S(sKw)
    s_qB = cpB.partition_S(sQv)
    s_gB = cpB.partition_S(sGv)
    r_kA = [cpA.retile(kA[pc]) for pc in range(3)]
    r_qB = [cpB.retile(qB[pc]) for pc in range(3)]
    r_gB = [cpB.retile(gB[pc]) for pc in range(3)]
    aproto = thr.partition_A(
        cute.make_tensor(sKr.iterator, cute.make_layout((16, 16), stride=(PLD, 1)))
    )
    pA = [tiled_mma.make_fragment_A(aproto) for _ in range(3)]
    xA = [tiled_mma.make_fragment_A(aproto) for _ in range(3)]
    sSv = cute.make_tensor(
        sSr.iterator, cute.make_layout((DM_BR, DM_C, 3), stride=(1, SLD, DM_C * SLD))
    )
    sKt = cute.make_tensor(
        sKr.iterator + cute.assume(32 * wl, divby=8),
        cute.make_layout((32, DM_C, 3), stride=(1, PLD, DM_C * PLD)),
    )
    dsA = [tiled_mma.make_fragment_A(thr.partition_A(sSv[None, None, pc])) for pc in range(3)]
    ktB = [tiled_mma.make_fragment_B(thr.partition_B(sKt[None, None, pc])) for pc in range(3)]
    s_dsA = cpAt.partition_S(sSv)
    s_ktB = cpBt.partition_S(sKt)
    r_dsA = [cpAt.retile(dsA[pc]) for pc in range(3)]
    r_ktB = [cpBt.retile(ktB[pc]) for pc in range(3)]

    accV = [
        tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16))) for _ in range(DH // 16)
    ]
    accK = [
        tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16))) for _ in range(DH // 16)
    ]
    for nt in cutlass.range_constexpr(DH // 16):
        accV[nt].fill(0.0)
        accK[nt].fill(0.0)
    accS = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, DM_BR)))
    accD = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, DM_BR)))
    accS2 = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, DM_BR)))
    accD2 = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, DM_BR)))
    part = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, DM_BR)))
    partD = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, DM_BR)))
    partV = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16)))
    partK = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16)))
    pT = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    xT = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    rowg = cute.make_rmem_tensor(cute.make_layout((3, 4)), Float32)
    accQ = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((DM_BR, 32)))
    pQa = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((DM_BR, 32)))
    anyw = Int32(0)
    rbase = (p64 * (Int64(H) - Int64(HL)) + Int64(by)) * (Int64(T_R) * Int64(128))
    cute.arch.barrier()

    for ch in cutlass.range(walk0, walk1, CH):
        l_cn = walk1 - ch
        if l_cn > CH:
            l_cn = Int32(CH)
        cute.arch.barrier(barrier_id=bid, number_of_threads=GT)
        l_ea = Int32(0)
        l_wd = Int32(0)
        l_nz = Int32(0)
        if gt < l_cn:
            l_tp = p64 * W + Int64(cbeg + ch + gt)
            l_ea = ld(mTrow, l_tp)
            l_wd = ld(mMsk, (p64 * W + Int64(ld(mTre, l_tp))) * Int64(2) + hf64)
            for t in cutlass.range_constexpr(8):
                if ((l_wd >> Int32(4 * t)) & Int32(15)) != Int32(0):
                    l_nz = l_nz | Int32(1 << t)
        l_cnt = cute.arch.popc(l_nz)
        l_xs = l_cnt
        for o in cutlass.range_constexpr(5):
            l_ys = cute.arch.shuffle_sync_up(l_xs, offset=1 << o)
            if lane >= (1 << o):
                l_xs = l_xs + l_ys
        if lane == 31:
            sCnta[grp * GW + wl] = l_xs
        cute.arch.barrier(barrier_id=bid, number_of_threads=GT)
        l_nl = Int32(0)
        l_wo = Int32(0)
        for w_ in cutlass.range_constexpr(GW):
            l_vw = sCnta[grp * GW + w_]
            l_nl = l_nl + l_vw
            l_wo = l_wo + (l_vw if Int32(w_) < wl else Int32(0))
        l_off = l_wo + l_xs - l_cnt
        for t in cutlass.range_constexpr(8):
            if ((l_nz >> Int32(t)) & Int32(1)) != Int32(0):
                sL[l_off] = (l_ea * Int32(128) + Int32(16 * t)) | (
                    ((l_wd >> Int32(4 * t)) & Int32(15)) << Int32(24)
                )
                l_off = l_off + Int32(1)
        cute.arch.barrier(barrier_id=bid, number_of_threads=GT)
        if k0 < l_nl:
            stage_step(
                sL[k0] & Int32(0xFFFFFF),
                Int32(0),
                mRf,
                mQ,
                mGo,
                sStg,
                sRf,
                gstg,
                p64,
                h64,
                NR,
                rbase,
                sq_p,
                sq_h,
                sq_n,
                sgo_p,
                sgo_n,
                sgo_h,
                gt,
            )
        par = Int32(0)
        for kst in cutlass.range(k0, l_nl, kS):
            itm = sL[kst]
            i0 = itm & Int32(0xFFFFFF)
            rb = par * DM_BR
            nib = (itm >> Int32(24)) & Int32(15)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=bid, number_of_threads=GT)
            for u in cutlass.range_constexpr(DM_BR * 32 // GT):
                idx = gt + GT * u
                r = idx // 32
                k4 = idx % 32
                hmr = sRf[(rb + r) * 8 + 5]
                for e in cutlass.range_constexpr(4):
                    f4[e] = sStg[gstg + r * DH + 4 * k4 + e]
                    g4[e] = sStg[gstg + DM_BR * DH + r * DH + 4 * k4 + e] * hmr
                store_split4(f4, sQr, Int32(r * PLD + 4 * k4), Int32(DM_BR * PLD))
                store_split4(g4, sGr, Int32(r * PLD + 4 * k4), Int32(DM_BR * PLD))
            cute.arch.barrier(barrier_id=bid, number_of_threads=GT)
            cact = nib
            actw = (nib >> wl) & Int32(1)
            if kst + kS < l_nl:
                stage_step(
                    sL[kst + kS] & Int32(0xFFFFFF),
                    DM_BR - rb,
                    mRf,
                    mQ,
                    mGo,
                    sStg,
                    sRf,
                    gstg,
                    p64,
                    h64,
                    NR,
                    rbase,
                    sq_p,
                    sq_h,
                    sq_n,
                    sgo_p,
                    sgo_n,
                    sgo_h,
                    gt,
                )
            if actw != 0:
                anyw = Int32(1)
                accS.fill(0.0)
                accD.fill(0.0)
                accS2.fill(0.0)
                accD2.fill(0.0)
                part.fill(0.0)
                partD.fill(0.0)
                for kk in cutlass.range_constexpr(DH // 16):
                    for pc in cutlass.range_constexpr(3):
                        cute.copy(cpA, s_kA[None, None, kk, pc], r_kA[pc][None, None, kk])
                        cute.copy(cpA, s_vA[None, None, kk, pc], r_vA[pc][None, None, kk])
                        cute.copy(cpB, s_qB[None, None, kk, pc], r_qB[pc][None, None, kk])
                        cute.copy(cpB, s_gB[None, None, kk, pc], r_gB[pc][None, None, kk])
                    tS = accS if kk % 2 == 0 else accS2
                    tD = accD if kk % 2 == 0 else accD2
                    for term in cutlass.range_constexpr(5):
                        pa = SMALL_A[term]
                        pb = SMALL_B[term]
                        cute.gemm(tiled_mma, tS, kA[pa][None, None, kk], qB[pb][None, None, kk], tS)
                        cute.gemm(tiled_mma, tD, vA[pa][None, None, kk], gB[pb][None, None, kk], tD)
                    cute.gemm(tiled_mma, part, kA[0][None, None, kk], qB[0][None, None, kk], part)
                    cute.gemm(tiled_mma, partD, vA[0][None, None, kk], gB[0][None, None, kk], partD)
                accS.store((accS.load() + accS2.load()) + part.load())
                accD.store((accD.load() + accD2.load()) + partD.load())
                rowg.fill(0.0)
                for f in cutlass.range_constexpr(8):
                    v_ = f % 4
                    nt = f // 4
                    m = v_ // 2
                    rr = (v_ % 2) + 2 * nt
                    r = 2 * tq + (v_ % 2) + 8 * nt
                    rro = (rb + r) * 8
                    cco = 16 * wl + g + 8 * m
                    same = sRii[(rb + r) * 8 + 6] == sCpi[cco * 4 + 3]
                    rx = sRf[rro] - sCp[cco * 4]
                    ry = sRf[rro + 1] - sCp[cco * 4 + 1]
                    rz = sRf[rro + 2] - sCp[cco * 4 + 2]
                    d2 = rx * rx + ry * ry + rz * rz
                    d2z = d2 > Float32(EPS2)
                    rinv0 = cute.math.rsqrt(d2 if d2z else Float32(1.0), fastmath=True)
                    rinv = rinv0 if d2z else Float32(0.0)
                    d = d2 * rinv
                    env, om, ed, ec, ea, eb = envelope_bf(d2, d2z, rinv, rc1, l2rc1, a1, b1)
                    plive = same & (d2 < c1sq) & (env > Float32(0.0))
                    tt, tp = taper_fn(d, c1, rdl)
                    cx, cg = cap_bf(accS[f] * scale)
                    pv0 = cute.math.exp(tt * cx + m1 * om - sRf[rro + 3], fastmath=True)
                    pv = pv0 if plive else Float32(0.0)
                    dz = pv * (accD[f] - sRf[rro + 4])
                    dxx = dz * tt * cg * scale
                    dt = dz * cx
                    denv = -m1 * dz
                    if cutlass.const_expr(WANT_GEOM):
                        dd = denv * ed + dt * tp
                        rd0 = dd * rinv
                        rd = rd0 if plive else Float32(0.0)
                        rowg[0, rr] = rowg[0, rr] + rd * rx
                        rowg[1, rr] = rowg[1, rr] + rd * ry
                        rowg[2, rr] = rowg[2, rr] + rd * rz
                        colg[0, m] = colg[0, m] - rd * rx
                        colg[1, m] = colg[1, m] - rd * ry
                        colg[2, m] = colg[2, m] - rd * rz
                    if cutlass.const_expr(WANT_PARAMS):
                        pc0 = denv * ec - dt * tp
                        pa0 = denv * ea
                        pb0 = denv * eb
                        dpc = dpc + (pc0 if plive else Float32(0.0))
                        dpa = dpa + (pa0 if plive else Float32(0.0))
                        dpb = dpb + (pb0 if plive else Float32(0.0))
                    pT[f] = pv
                    xT[f] = dxx
                pw = [
                    cute.recast_tensor(
                        cute.make_tensor(pA[pc].iterator, cute.make_layout(8)), Int32
                    )
                    for pc in range(3)
                ]
                xw = [
                    cute.recast_tensor(
                        cute.make_tensor(xA[pc].iterator, cute.make_layout(8)), Int32
                    )
                    for pc in range(3)
                ]
                split3w(pT, pw[0], pw[1], pw[2], 8)
                split3w(xT, xw[0], xw[1], xw[2], 8)
                for f2_ in cutlass.range_constexpr(4):
                    f = 2 * f2_
                    v_ = f % 4
                    nt = f // 4
                    cl = 16 * wl + g + 8 * (v_ // 2)
                    r = 2 * tq + 8 * nt
                    for pc in cutlass.range_constexpr(3):
                        sw = cute.make_tensor(
                            sSr.iterator + cute.assume(pc * (DM_C * SLD) + cl * SLD + r, divby=2),
                            cute.make_layout(2),
                        )
                        cute.recast_tensor(sw, Int32)[0] = xw[pc][f2_]
                for np_ in cutlass.range_constexpr(DH // 16):
                    sGt = cute.make_tensor(
                        sGr.iterator + 16 * np_,
                        cute.make_layout((16, DM_BR, 3), stride=(1, PLD, DM_BR * PLD)),
                    )
                    sQt = cute.make_tensor(
                        sQr.iterator + 16 * np_,
                        cute.make_layout((16, DM_BR, 3), stride=(1, PLD, DM_BR * PLD)),
                    )
                    gtB = [
                        tiled_mma.make_fragment_B(thr.partition_B(sGt[None, None, pc]))
                        for pc in range(3)
                    ]
                    qtB = [
                        tiled_mma.make_fragment_B(thr.partition_B(sQt[None, None, pc]))
                        for pc in range(3)
                    ]
                    s_gt = cpBt.partition_S(sGt)
                    s_qt = cpBt.partition_S(sQt)
                    for pc in cutlass.range_constexpr(3):
                        cute.copy(cpBt, s_gt[None, None, None, pc], cpBt.retile(gtB[pc]))
                        cute.copy(cpBt, s_qt[None, None, None, pc], cpBt.retile(qtB[pc]))
                    partV.fill(0.0)
                    partK.fill(0.0)
                    for gi in cutlass.range_constexpr(3):
                        pb = PB6[gi]
                        for ai in cutlass.range_constexpr(len(PA6[gi])):
                            pa = PA6[gi][ai]
                            cute.gemm(tiled_mma, partV, pA[pa], gtB[pb], partV)
                            cute.gemm(tiled_mma, partK, xA[pa], qtB[pb], partK)
                    accV[np_].store(accV[np_].load() + partV.load())
                    accK[np_].store(accK[np_].load() + partK.load())
                if cutlass.const_expr(WANT_GEOM):
                    rv = cute.make_rmem_tensor(cute.make_layout(12), Float32)
                    for rr in cutlass.range_constexpr(4):
                        for k3 in cutlass.range_constexpr(3):
                            rv[3 * rr + k3] = rowg[k3, rr]
                    b4 = (lane & Int32(16)) != Int32(0)
                    for e in cutlass.range_constexpr(6):
                        snd = rv[e] if b4 else rv[6 + e]
                        kep = rv[6 + e] if b4 else rv[e]
                        rv[e] = kep + cute.arch.shuffle_sync_bfly(snd, offset=16)
                    b3 = (lane & Int32(8)) != Int32(0)
                    for e in cutlass.range_constexpr(3):
                        snd = rv[e] if b3 else rv[3 + e]
                        kep = rv[3 + e] if b3 else rv[e]
                        rv[e] = kep + cute.arch.shuffle_sync_bfly(snd, offset=8)
                    for e in cutlass.range_constexpr(3):
                        rv[e] = rv[e] + cute.arch.shuffle_sync_bfly(rv[e], offset=4)
                    if (lane & Int32(4)) == Int32(0):
                        rrl = Int32(2) * ((lane >> Int32(4)) & Int32(1)) + (
                            (lane >> Int32(3)) & Int32(1)
                        )
                        r = Int32(2) * tq + (rrl & Int32(1)) + Int32(8) * (rrl >> Int32(1))
                        for k3 in cutlass.range_constexpr(3):
                            sRg[(wl * DM_BR + r) * 3 + k3] = rv[k3]
            cute.arch.barrier(barrier_id=bid, number_of_threads=GT)
            if cact != 0:
                accQ.fill(0.0)
                pQa.fill(0.0)
                for kc in cutlass.range_constexpr(DM_C // 16):
                    if ((nib >> Int32(kc)) & Int32(1)) != 0:
                        for pc in cutlass.range_constexpr(3):
                            cute.copy(cpAt, s_dsA[None, None, kc, pc], r_dsA[pc][None, None, kc])
                            cute.copy(cpBt, s_ktB[None, None, kc, pc], r_ktB[pc][None, None, kc])
                        for term in cutlass.range_constexpr(5):
                            cute.gemm(
                                tiled_mma,
                                accQ,
                                dsA[SMALL_A[term]][None, None, kc],
                                ktB[SMALL_B[term]][None, None, kc],
                                accQ,
                            )
                        cute.gemm(
                            tiled_mma, pQa, dsA[0][None, None, kc], ktB[0][None, None, kc], pQa
                        )
                accQ.store(accQ.load() + pQa.load())
                for row_half in cutlass.range_constexpr(2):
                    r = g + 8 * row_half
                    if sRii[(rb + r) * 8 + 6] >= 0:
                        q_row_base = (
                            p64 * sdq_p
                            + h64 * sdq_h
                            + Int64(i0 + r) * sdq_n
                            + Int64(32 * wl + 2 * tq)
                        )
                        for feat_tile in cutlass.range_constexpr(4):
                            f = 4 * feat_tile + 2 * row_half
                            atom2(mDq, q_row_base + Int64(8 * feat_tile), accQ[f], accQ[f + 1])
                if cutlass.const_expr(WANT_GEOM):
                    if gt < DM_BR * 3:
                        r = gt // 3
                        k3 = gt % 3
                        tot = Float32(0.0)
                        for w_ in cutlass.range_constexpr(GW):
                            if ((nib >> Int32(w_)) & Int32(1)) != 0:
                                tot = tot + sRg[(w_ * DM_BR + r) * 3 + k3]
                        if tot != Float32(0.0):
                            atom1(
                                mDpos,
                                (p64 * N + Int64(row0) + Int64(i0 + r)) * Int64(3) + Int64(k3),
                                tot,
                            )
            par = Int32(1) - par
    if anyw != 0:
        for col_half in cutlass.range_constexpr(2):
            j = j0 + Int64(16 * wl + g + 8 * col_half)
            if j < N:
                k_row_base = p64 * sdk_p + h64 * sdk_h + j * sdk_n + Int64(2 * tq)
                v_row_base = p64 * sdv_p + h64 * sdv_h + j * sdv_n + Int64(2 * tq)
                for np_ in cutlass.range_constexpr(DH // 16):
                    for feat_half in cutlass.range_constexpr(2):
                        f = 4 * feat_half + 2 * col_half
                        feat_off64 = Int64(16 * np_ + 8 * feat_half)
                        atom2(mDk, k_row_base + feat_off64, accK[np_][f], accK[np_][f + 1])
                        atom2(mDv, v_row_base + feat_off64, accV[np_][f], accV[np_][f + 1])
    if cutlass.const_expr(WANT_GEOM):
        for m in cutlass.range_constexpr(2):
            for k3 in cutlass.range_constexpr(3):
                v_ = colg[k3, m]
                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=1)
                v_ = v_ + cute.arch.shuffle_sync_bfly(v_, offset=2)
                colg[k3, m] = v_
        if tq == 0:
            for m in cutlass.range_constexpr(2):
                j = j0 + Int64(16 * wl + g + 8 * m)
                if j < N:
                    for k3 in cutlass.range_constexpr(3):
                        if colg[k3, m] != Float32(0.0):
                            atom1(mDpos, (p64 * N + j) * Int64(3) + Int64(k3), colg[k3, m])
    if cutlass.const_expr(WANT_PARAMS):
        dpc = wsum(dpc)
        dpa = wsum(dpa)
        dpb = wsum(dpb)
        if lane == 0:
            if dpc != Float32(0.0):
                atom1(mDpar, p64 * Int64(6) + Int64(3), dpc)
            if dpa != Float32(0.0):
                atom1(mDpar, p64 * Int64(6) + Int64(4), dpa)
            if dpb != Float32(0.0):
                atom1(mDpar, p64 * Int64(6) + Int64(5), dpb)
