# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_80) PROLOGUE kernels of the sp (bf16) layer backward; the GEMMs run on cuBLASLt in the release layer."""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

DH = 128
_RT = 256
_NCH = 4
BF16, F32 = cutlass.BFloat16, cutlass.Float32


def _warp_sum(v):
    for o in (16, 8, 4, 2, 1):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=o)
    return v


@cute.jit
def _vec4(row: cute.Tensor, c: cutlass.Int32):
    """The 4-element chunk c of a row (innermost stride 1)."""
    return cute.local_tile(row, (4,), (c,))


@cute.kernel
def _p5_kernel(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mDgq: cute.Tensor,
    mDgk: cute.Tensor,
    mQk: cute.Tensor,
    mGq: cute.Tensor,
    mGk: cute.Tensor,
    mP: cute.Tensor,
    eps: cutlass.Float32,
):
    """grid (M, ceil(2 hq / 8) + 1): y < last: one warp per (q / k, head) RMSNorm backward; y == last: pass-through."""
    tidx, _, _ = cute.arch.thread_idx()
    m, by, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    hq = mDq.shape[0]
    gw = mDgq.shape[1]
    qd = hq * DH
    nhb = (2 * hq + 7) // 8
    inv_dh = cutlass.Float32(1.0 / DH)
    if by < nhb:
        t = by * 8 + warp
        if t < 2 * hq:
            blk = t // hq
            h = t - blk * hq
            xs = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            ds = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            gs = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
            xs.store(_vec4(mQk[m, None], (blk * qd + h * DH) // 4 + lane).load())
            if blk == 0:
                ds.store(_vec4(mDq[h, m, None], lane).load().to(F32))
                gs.store(_vec4(mGq, lane).load())
            else:
                ds.store(_vec4(mDk[h, m, None], lane).load().to(F32))
                gs.store(_vec4(mGk, lane).load())
            sxx = cutlass.Float32(0.0)
            sdot = cutlass.Float32(0.0)
            for e in cutlass.range_constexpr(4):
                wg = ds[e] * gs[e]
                ds[e] = wg
                sxx = sxx + xs[e] * xs[e]
                sdot = sdot + wg * xs[e]
            sxx = _warp_sum(sxx)
            sdot = _warp_sum(sdot)
            inv = cute.math.rsqrt(sxx * inv_dh + eps)
            s2 = inv * inv * (sdot * inv_dh)
            for e in cutlass.range_constexpr(4):
                xs[e] = inv * (ds[e] - xs[e] * s2)
            _vec4(mP[m, None], (blk * (qd + gw) + h * DH) // 4 + lane).store(xs.load().to(BF16))
    else:
        rP = mP[m, None]
        for c in cutlass.range(tidx, gw // 4, _RT, unroll=2):
            _vec4(rP, qd // 4 + c).store(_vec4(mDgq[m, None], c).load().to(BF16))
            _vec4(rP, (3 * qd + gw) // 4 + c).store(_vec4(mDgk[m, None], c).load().to(BF16))
        for c in cutlass.range(tidx, qd // 4, _RT, unroll=4):
            h = c // (DH // 4)
            cc = c - h * (DH // 4)
            _vec4(rP, (2 * qd + gw) // 4 + c).store(_vec4(mDv[h, m, None], cc).load())


@cute.jit
def _p5(mDq, mDk, mDv, mDgq, mDgk, mQk, mGq, mGk, mP, eps: cutlass.Float32, stream):
    nhb = (2 * mDq.shape[0] + 7) // 8
    _p5_kernel(mDq, mDk, mDv, mDgq, mDgk, mQk, mGq, mGk, mP, eps).launch(
        grid=(mQk.shape[0], nhb + 1, 1), block=(_RT, 1, 1), stream=stream
    )


@cute.kernel
def _p4_kernel(mDh: cute.Tensor, mGu: cute.Tensor, mP: cute.Tensor):
    """P[:, 256 j + o] = dg, P[:, 256 j + 128 + o] = du (w_gu interleaved by 128 rows); CTA (m, y): blocks 8 y .. 8 y + 7, thread t: 4 channels o = 4 (t % 32) .. of block 8 y + t // 32."""
    tidx, _, _ = cute.arch.thread_idx()
    m, by, _ = cute.arch.block_idx()
    nblk = mDh.shape[1] // 128
    j = by * 8 + tidx // 32
    q = tidx % 32
    if j < nblk:
        rG, rD, rP = mGu[m, None], mDh[m, None], mP[m, None]
        g = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        u = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        t = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        g.store(_vec4(rG, 64 * j + q).load().to(F32))
        u.store(_vec4(rG, 64 * j + 32 + q).load().to(F32))
        t.store(_vec4(rD, 32 * j + q).load().to(F32))
        dg = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        du = cute.make_rmem_tensor(cute.make_layout((4,)), F32)
        for e in cutlass.range_constexpr(4):
            sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-g[e]))
            dg[e] = t[e] * u[e] * (sg * (cutlass.Float32(1.0) + g[e] * (cutlass.Float32(1.0) - sg)))
            du[e] = t[e] * (g[e] * sg)
        _vec4(rP, 64 * j + q).store(dg.load().to(BF16))
        _vec4(rP, 64 * j + 32 + q).store(du.load().to(BF16))


@cute.jit
def _p4(mDh, mGu, mP, stream):
    nb = (mDh.shape[1] // 128 + 7) // 8
    _p4_kernel(mDh, mGu, mP).launch(grid=(mGu.shape[0], nb, 1), block=(_RT, 1, 1), stream=stream)


@cute.kernel
def _p3_kernel(
    mDn: cute.Tensor,
    mXv: cute.Tensor,
    mYb: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mSc: cute.Tensor,
    mDxr: cute.Tensor,
    mMask: cute.Tensor,
    mDt: cute.Tensor,
    mA: cute.Tensor,
    eps: cutlass.Float32,
    has_sc: cutlass.Constexpr,
    has_dxr: cutlass.Constexpr,
):
    """One CTA per row: the row lives in registers; three fixed-order block reductions; dt_out and A written once."""
    tidx, _, _ = cute.arch.thread_idx()
    m, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)), 16)
    d = mXv.shape[1]
    fd = cutlass.Float32(d)
    rX, rN, rY, rR, rDt, rA = (
        mXv[m, None],
        mDn[m, None],
        mYb[m, None],
        mDxr[m, None],
        mDt[m, None],
        mA[m, None],
    )
    xs = cute.make_rmem_tensor(cute.make_layout((4, _NCH)), F32)
    ns = cute.make_rmem_tensor(cute.make_layout((4, _NCH)), F32)
    ys = cute.make_rmem_tensor(cute.make_layout((4, _NCH)), F32)
    gas = cute.make_rmem_tensor(cute.make_layout((4, _NCH)), F32)
    gbs = cute.make_rmem_tensor(cute.make_layout((4, _NCH)), F32)
    rs = cute.make_rmem_tensor(cute.make_layout((4, _NCH)), F32)
    xs.fill(0.0)
    ns.fill(0.0)
    ys.fill(0.0)
    gas.fill(0.0)
    gbs.fill(0.0)
    rs.fill(0.0)
    sc = cutlass.Float32(1.0)
    if cutlass.const_expr(has_sc):
        sc = mSc[0]
    for e in cutlass.range_constexpr(_NCH):
        c = tidx + e * _RT
        if c * 4 < d:
            xs[None, e].store(_vec4(rX, c).load())
            ns[None, e].store(_vec4(rN, c).load())
            ys[None, e].store(_vec4(rY, c).load())
            gas[None, e].store(_vec4(mGa, c).load())
            gbs[None, e].store(_vec4(mGb, c).load())
            if cutlass.const_expr(has_dxr):
                rs[None, e].store(_vec4(rR, c).load())
    sxx = cutlass.Float32(0.0)
    sxgd = cutlass.Float32(0.0)
    syy = cutlass.Float32(0.0)
    for e in cutlass.range_constexpr(_NCH):
        for v in cutlass.range_constexpr(4):
            x = xs[v, e]
            gdn = gbs[v, e] * ns[v, e]
            ns[v, e] = gdn
            sxx = sxx + x * x
            sxgd = sxgd + x * gdn
            syy = syy + ys[v, e] * ys[v, e]
    sxx = _warp_sum(sxx)
    sxgd = _warp_sum(sxgd)
    syy = _warp_sum(syy)
    if lane == 0:
        red[warp] = sxx
        red[8 + warp] = sxgd
        red[16 + warp] = syy
    cute.arch.barrier()
    sxx = red[0]
    sxgd = red[8]
    syy = red[16]
    for w in cutlass.range_constexpr(1, 8):
        sxx = sxx + red[w]
        sxgd = sxgd + red[8 + w]
        syy = syy + red[16 + w]
    rv = cute.math.rsqrt(sxx / fd + eps)
    cv = rv * (sxgd / fd)
    ry = cute.math.rsqrt(syy / fd + eps)

    s2 = cutlass.Float32(0.0)
    for e in cutlass.range_constexpr(_NCH):
        for v in cutlass.range_constexpr(4):
            dv = rv * (ns[v, e] - xs[v, e] * rv * cv)
            if cutlass.const_expr(has_dxr):
                dv = dv + rs[v, e]
            if cutlass.const_expr(has_sc):
                dv = dv * sc
            rs[v, e] = dv
    if mMask[m] == 0:
        rs.fill(0.0)
    for e in cutlass.range_constexpr(_NCH):
        c = tidx + e * _RT
        if c * 4 < d:
            _vec4(rDt, c).store(rs[None, e].load())
        for v in cutlass.range_constexpr(4):
            s2 = s2 + ys[v, e] * gas[v, e] * rs[v, e]
    s2 = _warp_sum(s2)
    if lane == 0:
        red[24 + warp] = s2
    cute.arch.barrier()
    s2 = red[24]
    for w in cutlass.range_constexpr(1, 8):
        s2 = s2 + red[24 + w]
    cy = ry * (s2 / fd)

    for e in cutlass.range_constexpr(_NCH):
        for v in cutlass.range_constexpr(4):
            xs[v, e] = ry * (gas[v, e] * rs[v, e] - ys[v, e] * ry * cy)
    if mMask[m] == 0:
        xs.fill(0.0)
    for e in cutlass.range_constexpr(_NCH):
        c = tidx + e * _RT
        if c * 4 < d:
            _vec4(rA, c).store(xs[None, e].load().to(BF16))


@cute.jit
def _p3(mDn, mXv, mYb, mGa, mGb, mSc, mDxr, mMask, mDt, mA, eps: cutlass.Float32,
        has_sc: cutlass.Constexpr, has_dxr: cutlass.Constexpr, stream):  # fmt: skip
    _p3_kernel(mDn, mXv, mYb, mGa, mGb, mSc, mDxr, mMask, mDt, mA, eps, has_sc, has_dxr).launch(
        grid=(mXv.shape[0], 1, 1), block=(_RT, 1, 1), stream=stream
    )


_cache = {}


def _sym(div=1):
    return cute.SymInt(divisibility=div)


def _rows(dtype, m, cols, ld_div):
    """(m, cols) with a dynamic row stride (a multiple of ``ld_div``), innermost stride 1."""
    return make_fake_tensor(dtype, (m, cols), (_sym(ld_div), 1), assumed_align=16)


def _fake2(dtype, div0, div1, align=16):
    r, c = _sym(div0), _sym(div1)
    return make_fake_tensor(dtype, (r, c), (c, 1), assumed_align=align)


def _fake1(dtype, div0, align=4):
    return make_fake_tensor(dtype, (_sym(div0),), (1,), assumed_align=align)


def _compile(key, build):
    fn = _cache.get(key)
    if fn is None:
        fn = build()
        _cache[key] = fn
    return fn


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


def _inner1(*ts):
    return all(t.stride(-1) == 1 for t in ts)


def run_p5_bf16(dq, dk, dv, dgq, dgk, qk, g_q, g_k, hq, eps, p, *, pdl=False):
    """P5: ``p`` (M, 3 hq 128 + 2 gw) bf16 = the packed [q | gq | k | v | gk] cotangent of the qkv GEMM's output."""
    hq = int(hq)
    m = qk.shape[0]
    gw = dgq.shape[1]
    qd = hq * DH
    n = 3 * qd + 2 * gw
    _check(4 <= hq <= 32 and hq % 4 == 0 and gw % 4 == 0 and m >= 1, "P5: hq / gw out of scope")
    for t in (dq, dk, dv):
        _check(t.dim() == 3 and t.shape[0] == hq and t.shape[1] >= m and t.shape[2] == DH and t.dtype == torch.bfloat16,
               "P5: dq / dk / dv must be (hq, >= M, 128) bf16")  # fmt: skip
        _check(
            t.stride(1) % 8 == 0 and t.stride(0) % 8 == 0,
            "P5: dq / dk / dv strides must be multiples of 8",
        )
    for t in (dgq, dgk):
        _check(
            t.dim() == 2 and t.shape[0] >= m and t.shape[1] == gw and t.dtype == torch.float32,
            "P5: dgq / dgk shape",
        )
        _check(t.stride(0) % 4 == 0, "P5: dgq / dgk row stride must be a multiple of 4")
    _check(
        tuple(qk.shape) == (m, 2 * qd) and qk.dtype == torch.float32 and qk.stride(0) % 4 == 0,
        "P5: qk shape",
    )
    _check(tuple(g_q.shape) == (DH,) and tuple(g_k.shape) == (DH,) and g_q.is_contiguous() and g_k.is_contiguous(),
           "P5: g_q / g_k shape")  # fmt: skip
    _check(
        tuple(p.shape) == (m, n) and p.dtype == torch.bfloat16 and p.stride(0) % 8 == 0,
        "P5: p shape",
    )
    _check(_inner1(dq, dk, dv, dgq, dgk, qk, p), "P5: innermost strides must be 1")

    def build():
        h_, m_, g_ = _sym(4), _sym(1), _sym(4)

        def heads():
            return make_fake_tensor(
                BF16, (h_, _sym(1), DH), (_sym(8), _sym(8), 1), assumed_align=16
            )

        def vec():
            return make_fake_tensor(F32, (DH,), (1,), assumed_align=4)

        return cute.compile(
            _p5, heads(), heads(), heads(), _rows(F32, _sym(1), g_, 4), _rows(F32, _sym(1), g_, 4),
            _rows(F32, m_, _sym(4), 4), vec(), vec(), _rows(BF16, m_, _sym(4), 8), cutlass.Float32(1e-6),
            _stream(), options="--enable-tvm-ffi",
        )  # fmt: skip

    _compile(("p5",), build)(dq, dk, dv, dgq, dgk, qk, g_q, g_k, p, float(eps))


def run_p4_bf16(dh, gu, p, *, pdl=False):
    """P4: ``p`` (M, 2 I) bf16 = the SwiGLU backward of the saved ``gu`` (M, 2 I) under the cotangent ``dh`` (M, I)."""
    m, i = dh.shape
    _check(i % 128 == 0 and i > 0, "P4: I must be a positive multiple of 128")
    _check(dh.dtype == gu.dtype == p.dtype == torch.bfloat16, "P4: dh / gu / p must be bf16")
    _check(tuple(gu.shape) == (m, 2 * i) and tuple(p.shape) == (m, 2 * i), "P4: gu / p shape")
    _check(_inner1(dh, gu, p) and all(t.stride(0) % 8 == 0 for t in (dh, gu, p)), "P4: strides")

    def build():
        m_ = _sym(1)
        return cute.compile(
            _p4, _rows(BF16, m_, _sym(128), 8), _rows(BF16, m_, _sym(256), 8), _rows(BF16, m_, _sym(256), 8),
            _stream(), options="--enable-tvm-ffi",
        )  # fmt: skip

    _compile(("p4",), build)(dh, gu, p)


def run_p3_bf16(p3, a, *, pdl=False):
    """P3: ``a`` (M, D) bf16 = the residual-norm backward operand of attention_output_backward / mlp_down_backward (rounded once), ``dt_out`` (M, D) fp32 written too."""
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    m, d = x_v.shape
    _check(d % 128 == 0 and 128 <= d <= 4096, "P3: D must be a multiple of 128 up to 4096")
    _check(m % 16 == 0, "P3: M must be a multiple of 16")
    has_sc, has_dxr = scalar is not None, dx_res is not None
    rows = (dn, x_v, y_br, dt_out) + ((dx_res,) if has_dxr else ())
    _check(all(tuple(t.shape) == (m, d) and t.dtype == torch.float32 and t.is_contiguous() for t in rows),
           "P3: dn / v / y_br / dx_res / dt_out must be (M, D) fp32 contiguous")  # fmt: skip
    _check(tuple(g_a.shape) == (d,) and tuple(g_b.shape) == (d,) and g_a.dtype == g_b.dtype == torch.float32,
           "P3: g_a / g_b shape")  # fmt: skip
    _check(
        not has_sc or (scalar.numel() == 1 and scalar.dtype == torch.float32), "P3: scalar shape"
    )
    _check(
        tuple(mask.shape) == (m,) and mask.dtype == torch.int32, "P3: row_mask must be (M,) int32"
    )
    _check(
        tuple(a.shape) == (m, d) and a.dtype == torch.bfloat16 and a.is_contiguous(),
        "P3: a must be (M, D) bf16 contiguous",
    )

    def build():
        def f():
            return _fake2(F32, 16, 128)

        return cute.compile(
            _p3, f(), f(), f(), _fake1(F32, 128), _fake1(F32, 128), _fake1(F32, 1), f(), _fake1(cutlass.Int32, 16),
            f(), _fake2(BF16, 16, 128), cutlass.Float32(1e-6), has_sc, has_dxr, _stream(), options="--enable-tvm-ffi",
        )  # fmt: skip

    _compile(("p3", has_sc, has_dxr), build)(
        dn,
        x_v,
        y_br,
        g_a,
        g_b,
        scalar if has_sc else g_a,
        dx_res if has_dxr else dn,
        mask,
        dt_out,
        a,
        float(eps),
    )
