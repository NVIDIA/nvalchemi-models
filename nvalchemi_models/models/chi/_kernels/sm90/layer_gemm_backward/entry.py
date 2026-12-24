# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hopper (sm_90a) sp backward: the GEMM OPERAND prologues only (the GEMMs run on cuBLASLt in the release layer)."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_tensor

DH = 128
_F32, _BF16, _I32 = cutlass.Float32, cutlass.BFloat16, cutlass.Int32
_LIM = 1 << 31
_MAX_ROWS = 131072
_CACHE = {}


def _fake(dtype, ndim, div=8):
    """Fake row-major tensor: dynamic shape and strides (row strides divisible by `div` elements), 16 B aligned."""
    shape = tuple(cute.sym_int() for _ in range(ndim))
    stride = tuple(cute.sym_int64(divisibility=div) for _ in range(ndim - 1)) + (1,)
    return make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _compiled(key, build):
    fn = _CACHE.get(key)
    if fn is None:
        fn = _CACHE[key] = build(*key[1:])
    return fn


def _pad_smem(threads):
    """Pad row kernels so their aggregate resident-SMEM footprint stays near 192 KiB."""
    warps = threads // 32
    blocks = max(1, min(64 // warps, 51 // warps, 32))
    return max(1, 192 // blocks - 1) * 1024


def _ld4(t, coord):
    r = cute.make_rmem_tensor(cute.make_layout((1, 4)), t.element_type)
    cute.autovec_copy(cute.local_tile(t, (1, 4), coord), r)
    return r


def _ld4v(t, idx):
    r = cute.make_rmem_tensor(cute.make_layout((4,)), t.element_type)
    cute.autovec_copy(cute.local_tile(t, (4,), (idx,)), r)
    return r


def _ldnf(t, coord, n: cutlass.Constexpr):
    r = cute.make_rmem_tensor(cute.make_layout((1, n)), t.element_type)
    cute.autovec_copy(cute.local_tile(t, (1, n), coord), r)
    f = cute.make_rmem_tensor(cute.make_layout((1, n)), _F32)
    f.store(r.load().to(_F32))
    return f


def _store(v, mP, n: cutlass.Constexpr, coord):
    """Round the fp32 register values ONCE to the destination's element type and store them."""
    o = cute.make_rmem_tensor(cute.make_layout((1, n)), mP.element_type)
    o.store(v.load().to(mP.element_type))
    cute.autovec_copy(o, cute.local_tile(mP, (1, n), coord))


@cute.jit
def _allreduce2(v0, v1, red, base, warp, lane, nwarps):
    """Fixed-order CTA sums of two values: butterfly in the warp (bitwise identical in every lane), then the warp partials summed in warp order by every thread."""
    v0 = cute.arch.warp_reduction_sum(v0)
    v1 = cute.arch.warp_reduction_sum(v1)
    if lane == 0:
        red[base + warp] = v0
        red[base + 32 + warp] = v1
    cute.arch.sync_threads()
    t0 = red[base]
    t1 = red[base + 32]
    for w in cutlass.range(1, nwarps):
        t0 = t0 + red[base + w]
        t1 = t1 + red[base + 32 + w]
    return t0, t1


def _ldn(t, coord, n: cutlass.Constexpr):
    r = cute.make_rmem_tensor(cute.make_layout((1, n)), t.element_type)
    cute.autovec_copy(cute.local_tile(t, (1, n), coord), r)
    return r


def _ldnv(t, idx, n: cutlass.Constexpr):
    r = cute.make_rmem_tensor(cute.make_layout((n,)), t.element_type)
    cute.autovec_copy(cute.local_tile(t, (n,), (idx,)), r)
    return r


class P3Rows:
    """One CTA per row, D / 4 threads, 4 consecutive channels per thread."""

    def __init__(self, vec, has_sc, has_dxr, pdl):
        self.vec, self.has_sc, self.has_dxr, self.pdl = vec, has_sc, has_dxr, pdl

    @cute.jit
    def __call__(
        self, mDn, mXv, mYbr, mGa, mGb, mSc, mDxr, mMask, mDt, mA, eps: cutlass.Float32, stream
    ):
        self.kernel(mDn, mXv, mYbr, mGa, mGb, mSc, mDxr, mMask, mDt, mA, eps).launch(
            grid=[mDn.shape[0], 1, 1],
            block=[mDn.shape[1] // self.vec, 1, 1],
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, mDn, mXv, mYbr, mGa, mGb, mSc, mDxr, mMask, mDt, mA, eps: cutlass.Float32):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        d = mDn.shape[1]
        nwarps = d // (32 * self.vec)
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(_F32, cute.make_layout((128,)), byte_alignment=16)

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        x = _ldn(mXv, (row, tidx), self.vec)
        dn = _ldn(mDn, (row, tidx), self.vec)
        y = _ldn(mYbr, (row, tidx), self.vec)
        gb = _ldnv(mGb, tidx, self.vec)
        ga = _ldnv(mGa, tidx, self.vec)
        xr = x
        if cutlass.const_expr(self.has_dxr):
            xr = _ldn(mDxr, (row, tidx), self.vec)
        sc = cutlass.Float32(1.0)
        if cutlass.const_expr(self.has_sc):
            sc = mSc[0]
        live = mMask[row] != 0
        inv_d = cutlass.Float32(1.0) / cutlass.Float32(d)

        s1 = x[0, 0] * x[0, 0]
        s2 = x[0, 0] * gb[0] * dn[0, 0]
        for j in cutlass.range_constexpr(1, self.vec):
            s1 = s1 + x[0, j] * x[0, j]
            s2 = s2 + x[0, j] * gb[j] * dn[0, j]
        s1, s2 = _allreduce2(s1, s2, red, 0, warp, lane, nwarps)
        r1 = cute.math.rsqrt(s1 * inv_d + eps, fastmath=True)
        c1 = r1 * (s2 * inv_d)

        t = cute.make_rmem_tensor(cute.make_layout((1, self.vec)), _F32)
        for j in cutlass.range_constexpr(self.vec):
            v = r1 * (gb[j] * dn[0, j] - x[0, j] * r1 * c1)
            if cutlass.const_expr(self.has_dxr):
                v = v + xr[0, j]
            if cutlass.const_expr(self.has_sc):
                v = v * sc
            t[0, j] = cutlass.Float32(cutlass.select_(live, v, cutlass.Float32(0.0)))
        cute.autovec_copy(t, cute.local_tile(mDt, (1, self.vec), (row, tidx)))

        s3 = y[0, 0] * y[0, 0]
        s4 = y[0, 0] * ga[0] * t[0, 0]
        for j in cutlass.range_constexpr(1, self.vec):
            s3 = s3 + y[0, j] * y[0, j]
            s4 = s4 + y[0, j] * ga[j] * t[0, j]
        s3, s4 = _allreduce2(s3, s4, red, 64, warp, lane, nwarps)
        r2 = cute.math.rsqrt(s3 * inv_d + eps, fastmath=True)
        c2 = r2 * (s4 * inv_d)
        a = cute.make_rmem_tensor(cute.make_layout((1, self.vec)), _F32)
        for j in cutlass.range_constexpr(self.vec):
            v = r2 * (ga[j] * t[0, j] - y[0, j] * r2 * c2)
            a[0, j] = cutlass.Float32(cutlass.select_(live, v, cutlass.Float32(0.0)))
        _store(a, mA, self.vec, (row, tidx))


class GuPro:
    """P (M, 2I) in w_gu's interleaved row order: block b = [dg_b | du_b], s = sigmoid(g), dg = dh * u * (s * (1 + g * (1 - s))), du = dh * (g * s)."""

    def __init__(self, pdl):
        self.pdl = pdl

    @cute.jit
    def __call__(self, mDh, mGu, mP, stream):
        nb = mDh.shape[1] // 128
        self.kernel(mDh, mGu, mP).launch(
            grid=[mDh.shape[0], (nb + 3) // 4, 1], block=[128, 1, 1], smem=_pad_smem(128), stream=stream,
            use_pdl=self.pdl,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, mDh, mGu, mP):
        tidx, _, _ = cute.arch.thread_idx()
        row, bx, _ = cute.arch.block_idx()
        nb = mDh.shape[1] // 128
        b = bx * 4 + tidx // 32
        lane = tidx % 32
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if b < nb:
            vec = 4
            hs = 32
            d = _ldnf(mDh, (row, b * hs + lane), vec)
            g = _ldnf(mGu, (row, b * 2 * hs + lane), vec)
            u = _ldnf(mGu, (row, b * 2 * hs + hs + lane), vec)
            dg = cute.make_rmem_tensor(cute.make_layout((1, vec)), _F32)
            du = cute.make_rmem_tensor(cute.make_layout((1, vec)), _F32)
            for j in cutlass.range_constexpr(vec):
                gj = g[0, j]
                s = cutlass.Float32(1.0) / (
                    cutlass.Float32(1.0)
                    + cute.exp2(gj * cutlass.Float32(-1.4426950408889634), fastmath=True)
                )
                dg[0, j] = (
                    d[0, j]
                    * u[0, j]
                    * (s * (cutlass.Float32(1.0) + gj * (cutlass.Float32(1.0) - s)))
                )
                du[0, j] = d[0, j] * (gj * s)
            _store(dg, mP, vec, (row, b * 2 * hs + lane))
            _store(du, mP, vec, (row, b * 2 * hs + hs + lane))


class QkvPro:
    """P (M, N), columns [q | gq | k | v | gk] (w_qkv's row order): q / k per-head RMSNorm backward inv * (wg - x * (inv * inv * mean(wg * x))), inv = rsqrt(mean(x^2) + eps), wg = dy * g; gq, v, gk pass through."""

    def __init__(self, pdl, pad, rows=1):
        self.pdl, self.pad, self.rows = pdl, pad, rows

    @cute.jit
    def __call__(self, mDq, mDk, mDv, mDgq, mDgk, mQk, mGq, mGk, mP, eps: cutlass.Float32, stream):
        nseg = mP.shape[1] // 128
        self.kernel(mDq, mDk, mDv, mDgq, mDgk, mQk, mGq, mGk, mP, eps).launch(
            grid=[mP.shape[0] // self.rows, (nseg + 7) // 8, 1], block=[256, 1, 1], smem=self.pad, stream=stream,
            use_pdl=self.pdl,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, mDq, mDk, mDv, mDgq, mDgk, mQk, mGq, mGk, mP, eps: cutlass.Float32):
        tidx, _, _ = cute.arch.thread_idx()
        rb, bx, _ = cute.arch.block_idx()
        hq = mDq.shape[0]
        nseg = mP.shape[1] // 128
        gseg = mDgq.shape[1] // 128
        seg = bx * 8 + tidx // 32
        lane = tidx % 32
        row0 = rb * self.rows
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if seg < nseg:
            col = seg * 32 + lane
            if seg < hq:
                self.norm_store(mQk, seg * 32 + lane, mDq, seg, row0, lane, mGq, eps, mP, col)
            elif seg < hq + gseg:
                self.copy_store(mDgq, row0, (seg - hq) * 32 + lane, mP, col)
            elif seg < 2 * hq + gseg:
                h = seg - hq - gseg
                self.norm_store(mQk, (hq + h) * 32 + lane, mDk, h, row0, lane, mGk, eps, mP, col)
            elif seg < 3 * hq + gseg:
                self.dv_store(mDv, seg - 2 * hq - gseg, row0, lane, mP, col)
            else:
                self.copy_store(mDgk, row0, (seg - 3 * hq - gseg) * 32 + lane, mP, col)

    @cute.jit
    def norm_store(self, mQk, xcol, mD, h, row0, lane, mG, eps: cutlass.Float32, mP, col):
        outs = [cute.make_rmem_tensor(cute.make_layout((1, 4)), _F32) for _ in range(self.rows)]
        self.norm(mQk, xcol, mD, h, row0, lane, mG, eps, outs)
        for r in cutlass.range_constexpr(self.rows):
            _store(outs[r], mP, 4, (row0 + r, col))

    @cute.jit
    def copy_store(self, mS, row0, scol, mP, col):
        outs = [cute.make_rmem_tensor(cute.make_layout((1, 4)), _F32) for _ in range(self.rows)]
        for r in cutlass.range_constexpr(self.rows):
            cute.autovec_copy(cute.local_tile(mS, (1, 4), (row0 + r, scol)), outs[r])
        for r in cutlass.range_constexpr(self.rows):
            _store(outs[r], mP, 4, (row0 + r, col))

    @cute.jit
    def dv_store(self, mDv, h, row0, lane, mP, col):
        outs = [cute.make_rmem_tensor(cute.make_layout((1, 4)), _F32) for _ in range(self.rows)]
        dvs = [cute.make_rmem_tensor(cute.make_layout((1, 1, 4)), _BF16) for _ in range(self.rows)]
        for r in cutlass.range_constexpr(self.rows):
            cute.autovec_copy(cute.local_tile(mDv, (1, 1, 4), (h, row0 + r, lane)), dvs[r])
        for r in cutlass.range_constexpr(self.rows):
            for j in cutlass.range_constexpr(4):
                outs[r][0, j] = cutlass.Float32(dvs[r][0, 0, j])
        for r in cutlass.range_constexpr(self.rows):
            _store(outs[r], mP, 4, (row0 + r, col))

    @cute.jit
    def norm(self, mQk, xcol, mD, h, row0, lane, mG, eps: cutlass.Float32, outs):
        xs = []
        dds = []
        for r in cutlass.range_constexpr(self.rows):
            xs.append(_ld4(mQk, (row0 + r, xcol)))
            dd = cute.make_rmem_tensor(cute.make_layout((1, 1, 4)), _BF16)
            cute.autovec_copy(cute.local_tile(mD, (1, 1, 4), (h, row0 + r, lane)), dd)
            dds.append(dd)
        g = _ld4v(mG, lane)
        wgs, sxs, sws = [], [], []
        for r in cutlass.range_constexpr(self.rows):
            x = xs[r]
            wg = cute.make_rmem_tensor(cute.make_layout((1, 4)), _F32)
            for j in cutlass.range_constexpr(4):
                wg[0, j] = cutlass.Float32(dds[r][0, 0, j]) * g[j]
            sx = x[0, 0] * x[0, 0]
            sw = wg[0, 0] * x[0, 0]
            for j in cutlass.range_constexpr(1, 4):
                sx = sx + x[0, j] * x[0, j]
                sw = sw + wg[0, j] * x[0, j]
            wgs.append(wg)
            sxs.append(sx)
            sws.append(sw)
        for r in cutlass.range_constexpr(self.rows):
            sxs[r] = cute.arch.warp_reduction_sum(sxs[r])
            sws[r] = cute.arch.warp_reduction_sum(sws[r])
        inv_n = cutlass.Float32(1.0 / DH)
        for r in cutlass.range_constexpr(self.rows):
            x = xs[r]
            inv = cute.math.rsqrt(sxs[r] * inv_n + eps, fastmath=True)
            dot = sws[r] * inv_n
            for j in cutlass.range_constexpr(4):
                outs[r][0, j] = inv * (wgs[r][0, j] - x[0, j] * (inv * inv * dot))


def _build_p3(vec, has_sc, has_dxr, pdl):
    return cute.compile(
        P3Rows(vec, has_sc, has_dxr, pdl), _fake(_F32, 2), _fake(_F32, 2), _fake(_F32, 2), _fake(_F32, 1),
        _fake(_F32, 1), _fake(_F32, 1) if has_sc else None, _fake(_F32, 2) if has_dxr else None, _fake(_I32, 1),
        _fake(_F32, 2), _fake(_BF16, 2), cutlass.Float32(1e-6), _stream(), options="--enable-tvm-ffi",
    )  # fmt: skip


def _build_qkv(pdl, pad, rows):
    return cute.compile(
        QkvPro(pdl, pad, rows), _fake(_BF16, 3), _fake(_BF16, 3), _fake(_BF16, 3), _fake(_F32, 2), _fake(_F32, 2),
        _fake(_F32, 2), _fake(_F32, 1), _fake(_F32, 1), _fake(_BF16, 2), cutlass.Float32(1e-6), _stream(),
        options="--enable-tvm-ffi",
    )  # fmt: skip


def _build_gu(pdl):
    return cute.compile(
        GuPro(pdl),
        _fake(_BF16, 2),
        _fake(_BF16, 2),
        _fake(_BF16, 2),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _check_m(m):
    if m < 16 or m > _MAX_ROWS or m % 16:
        raise ValueError(f"rows M={m} outside scope (16 <= M <= {_MAX_ROWS}, M % 16 == 0)")


def _check(t, shape, dtype, name):
    if tuple(t.shape) != tuple(shape) or t.dtype != dtype or t.stride(-1) != 1:
        raise ValueError(
            f"{name}: expected {dtype} {tuple(shape)} with unit last stride, got {t.dtype} {tuple(t.shape)}"
        )


def _check_p(p, m, n):
    _check(p, (m, n), torch.bfloat16, "p")
    if not p.is_contiguous():
        raise ValueError("p must be row-major contiguous")
    if m * n > _LIM:
        raise ValueError("p would exceed 2^31 elements")


def run_p5_bf16(dq, dk, dv, dgq, dgk, qk, g_q, g_k, hq, eps, p, *, pdl=False):
    """P5 -> ``p``: dq / dk / dv (hq, M, DH) bf16 head-major (unit last stride), dgq / dgk (M, gw) fp32, qk (M, 2 hq DH) fp32 (the forward's pre-norm save), g_q / g_k (DH,) fp32; ``p`` (M, 3 hq DH + 2 gw) bf16 contiguous."""
    hq = int(hq)
    m, gw = int(qk.shape[0]), int(dgq.shape[1])
    _check_m(m)
    if hq < 4 or hq > 32 or hq % 4 or gw % 256 or gw <= 0:
        raise ValueError("qkv_norm_bwd head geometry outside scope")
    for t, name in ((dq, "dq"), (dk, "dk"), (dv, "dv")):
        _check(t, (hq, m, DH), torch.bfloat16, name)
    _check(dgq, (m, gw), torch.float32, "dgq")
    _check(dgk, (m, gw), torch.float32, "dgk")
    _check(qk, (m, 2 * hq * DH), torch.float32, "qk")
    _check(g_q, (DH,), torch.float32, "g_q")
    _check(g_k, (DH,), torch.float32, "g_k")
    n = 3 * hq * DH + 2 * gw
    _check_p(p, m, n)
    _compiled(("qkv", False, 0, 1), _build_qkv)(dq, dk, dv, dgq, dgk, qk, g_q, g_k, p, float(eps))


def run_p4_bf16(dh, gu, p, *, pdl=False):
    """P4 -> ``p``: dh (M, I) bf16, gu (M, 2I) bf16 (the forward's gate_up save, w_gu's interleaved order); ``p`` (M, 2I) bf16 contiguous."""
    m, i = int(gu.shape[0]), int(dh.shape[1])
    _check_m(m)
    if i % 128 or i <= 0:
        raise ValueError("gate_up_bwd shape outside scope")
    _check(dh, (m, i), torch.bfloat16, "dh")
    _check(gu, (m, 2 * i), torch.bfloat16, "gu")
    _check_p(p, m, 2 * i)
    _compiled(("gu", False), _build_gu)(dh, gu, p)


def run_p3_bf16(p3, a, *, pdl=False):
    """P3 -> ``a`` (M, D) bf16 contiguous (plain rows) and ``dt_out`` (M, D) fp32."""
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    m, n = int(x_v.shape[0]), int(x_v.shape[1])
    _check_m(m)
    if n % 128 or n > 4096 or n < 128:
        raise ValueError(f"P3 width D={n} outside scope (multiple of 128, <= 4096)")
    for t, name in ((dn, "dn"), (x_v, "v"), (y_br, "y_br"), (dt_out, "dt_out")):
        _check(t, (m, n), torch.float32, name)
    _check(g_a, (n,), torch.float32, "g_a")
    _check(g_b, (n,), torch.float32, "g_b")
    if scalar is not None:
        _check(scalar, (1,), torch.float32, "scalar")
    if dx_res is not None:
        _check(dx_res, (m, n), torch.float32, "dx_res")
    _check(mask, (m,), torch.int32, "row_mask")
    _check_p(a, m, n)
    key = ("p3", 4, scalar is not None, dx_res is not None, False)
    _compiled(key, _build_p3)(dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out, a, float(eps))
