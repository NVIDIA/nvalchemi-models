# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The P2 prologue rows kernel (CuTe DSL): the A operand of the qkv_norm / gate_up GEMM from the residual stream."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

VEC = 4
D_MAX = 4096
ZR = 4


def _shape(d, nc, rp=1):
    """(TPR, CTA): threads per row (``nc`` 16-byte chunks per array per thread) and threads per CTA (>= 128): the 128-thread row group times ``rp`` row groups per CTA (fewer, fatter CTAs leave more SMs free for the PDL-launched GEMM's prologue while this kernel runs; the per-row thread count and the reduction order are unchanged)."""
    tpr = d // (VEC * nc)
    return tpr, (128 if tpr < 128 and 128 % tpr == 0 else tpr) * rp


@cute.jit
def _row_sum(
    val: Float32,
    s_red: cute.Tensor,
    base: cutlass.Constexpr,
    sub: Int32,
    w: Int32,
    lane: Int32,
    NW: cutlass.Constexpr,
    RP: cutlass.Constexpr,
) -> Float32:
    """Fixed-order sum over the TPR threads of a row: warp butterfly, then the row's warps in index order."""
    val = cute.arch.warp_reduction_sum(val)
    tot = val
    if const_expr(NW > 1):
        if lane == 0:
            s_red[base + sub * NW + w] = val
        if const_expr(RP > 1):
            cute.arch.barrier(barrier_id=sub, number_of_threads=NW * 32)
        else:
            cute.arch.barrier()
        tot = s_red[base + sub * NW]
        for i in cutlass.range_constexpr(1, NW):
            tot = tot + s_red[base + sub * NW + i]
    return tot


@cute.jit
def _row_norm(
    val: Float32,
    s_red: cute.Tensor,
    base: cutlass.Constexpr,
    sub: Int32,
    w: Int32,
    lane: Int32,
    NW: cutlass.Constexpr,
    RP: cutlass.Constexpr,
    D: cutlass.Constexpr,
    FAST: cutlass.Constexpr,
    eps: Float32,
) -> Float32:
    """Fixed-order row sum followed by rsqrt; wide rows publish one owner-computed normalized scalar."""
    val = cute.arch.warp_reduction_sum(val)
    tot = val
    if const_expr(NW > 1):
        if lane == 0:
            s_red[base + sub * NW + w] = val
        if const_expr(RP > 1):
            cute.arch.barrier(barrier_id=sub, number_of_threads=NW * 32)
        else:
            cute.arch.barrier()
        if const_expr(FAST):
            tot = Float32(0.0)
            if lane == 0:
                tot = s_red[base + sub * NW]
                for i in cutlass.range_constexpr(1, NW):
                    tot = tot + s_red[base + sub * NW + i]
                tot = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
            norm = cute.arch.shuffle_sync(tot, 0)
        else:
            tot = s_red[base + sub * NW]
            for i in cutlass.range_constexpr(1, NW):
                tot = tot + s_red[base + sub * NW + i]
            norm = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
    else:
        norm = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
    return norm


@cute.jit
def _rows(
    mX: cute.Tensor,
    mY: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mScal: cute.Tensor,
    mMask: cute.Tensor,
    mV: cute.Tensor,
    mA: cute.Tensor,
    mRs: cute.Tensor,
    eps: Float32,
    rb: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    NC: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    WA: cutlass.Constexpr,
    SHARE: cutlass.Constexpr,
    RP: cutlass.Constexpr,
    CHAIN: cutlass.Constexpr = False,
    FAST: cutlass.Constexpr = False,
):
    """The P2 rows of row-CTA ``rb``: every load issued up front, two fixed-order row sums, masked rows -> +0.0."""
    TPR, CTA = _shape(D, NC, RP)
    RPC = CTA // TPR
    NW = TPR // 32
    NV = NC * VEC
    sub = tidx // TPR
    t = tidx % TPR
    w = t // 32
    lane = tidx % 32
    row = rb * RPC + sub
    NCH = NC * TPR
    GPT = (NCH + CTA - 1) // CTA
    smem = cutlass.utils.SmemAllocator()
    s_red = smem.allocate_tensor(Float32, cute.make_layout(2 * RPC * NW), byte_alignment=16)
    s_ga = smem.allocate_tensor(
        Float32, cute.make_layout(D if PRO >= 2 and SHARE else VEC), byte_alignment=16
    )
    s_gb = smem.allocate_tensor(
        Float32, cute.make_layout(D if WA and SHARE else VEC), byte_alignment=16
    )

    xr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    g4 = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
    gar = cute.make_rmem_tensor(cute.make_layout(NV if PRO >= 2 and not SHARE else VEC), Float32)
    gbr = cute.make_rmem_tensor(cute.make_layout(NV if WA and not SHARE else VEC), Float32)
    xrow = mX[row, None]
    for c in cutlass.range_constexpr(NC):
        cute.autovec_copy(
            cute.local_tile(xrow, (VEC,), (c * TPR + t,)), cute.local_tile(xr, (VEC,), (c,))
        )
    if const_expr(PRO >= 2):
        yr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        yrow = mY[row, None]
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(
                cute.local_tile(yrow, (VEC,), (c * TPR + t,)), cute.local_tile(yr, (VEC,), (c,))
            )
    if const_expr(SHARE):
        for c in cutlass.range_constexpr(GPT):
            ci = c * CTA + tidx
            if ci < NCH:
                if const_expr(PRO >= 2):
                    cute.autovec_copy(cute.local_tile(mGa, (VEC,), (ci,)), g4)
                    cute.autovec_copy(g4, cute.local_tile(s_ga, (VEC,), (ci,)))
                if const_expr(WA):
                    cute.autovec_copy(cute.local_tile(mGb, (VEC,), (ci,)), g4)
                    cute.autovec_copy(g4, cute.local_tile(s_gb, (VEC,), (ci,)))
    else:
        if const_expr(PRO >= 2):
            for c in cutlass.range_constexpr(NC):
                cute.autovec_copy(
                    cute.local_tile(mGa, (VEC,), (c * TPR + t,)), cute.local_tile(gar, (VEC,), (c,))
                )
        if const_expr(WA):
            for c in cutlass.range_constexpr(NC):
                cute.autovec_copy(
                    cute.local_tile(mGb, (VEC,), (c * TPR + t,)), cute.local_tile(gbr, (VEC,), (c,))
                )
    if const_expr(SHARE and NW == 1):
        cute.arch.barrier()
    mk = mMask[row]
    sc = Float32(1.0)
    if const_expr(PRO == 3):
        sc = mScal[0]

    if const_expr(PRO >= 2):
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(NV):
            ss = ss + yr[i] * yr[i]
        if const_expr(CHAIN):
            ry = _row_norm(ss, s_red, 0, sub, w, lane, NW, RP, D, FAST, eps)
        else:
            ss = _row_sum(ss, s_red, 0, sub, w, lane, NW, RP)
            ry = cute.math.rsqrt(ss / Float32(D) + eps)
        for c in cutlass.range_constexpr(NC):
            if const_expr(SHARE):
                cute.autovec_copy(cute.local_tile(s_ga, (VEC,), (c * TPR + t,)), g4)
            else:
                cute.autovec_copy(cute.local_tile(gar, (VEC,), (c,)), g4)
            for j in cutlass.range_constexpr(VEC // 2):
                i = c * VEC + 2 * j
                t0, t1 = cute.arch.mul_packed_f32x2((yr[i], yr[i + 1]), (ry, ry))
                t0, t1 = cute.arch.mul_packed_f32x2((t0, t1), (g4[2 * j], g4[2 * j + 1]))
                v0, v1 = cute.arch.add_packed_f32x2((xr[i], xr[i + 1]), (t0, t1))
                if const_expr(PRO == 3):
                    v0, v1 = cute.arch.mul_packed_f32x2((v0, v1), (sc, sc))
                xr[i], xr[i + 1] = v0, v1
        if mk == 0:
            for i in cutlass.range_constexpr(NV):
                xr[i] = Float32(0.0)
        if const_expr(not CHAIN):
            vrow = mV[row, None]
            for c in cutlass.range_constexpr(NC):
                cute.autovec_copy(
                    cute.local_tile(xr, (VEC,), (c,)), cute.local_tile(vrow, (VEC,), (c * TPR + t,))
                )
    sv = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        sv = sv + xr[i] * xr[i]
    if const_expr(CHAIN):
        rv = _row_norm(sv, s_red, RPC * NW, sub, w, lane, NW, RP, D, FAST, eps)
        if const_expr(PRO >= 2):
            vrow = mV[row, None]
            for c in cutlass.range_constexpr(NC):
                cute.autovec_copy(
                    cute.local_tile(xr, (VEC,), (c,)), cute.local_tile(vrow, (VEC,), (c * TPR + t,))
                )
    else:
        sv = _row_sum(sv, s_red, RPC * NW, sub, w, lane, NW, RP)
        rv = cute.math.rsqrt(sv / Float32(D) + eps)
    if const_expr(WA):
        for c in cutlass.range_constexpr(NC):
            if const_expr(SHARE):
                cute.autovec_copy(cute.local_tile(s_gb, (VEC,), (c * TPR + t,)), g4)
            else:
                cute.autovec_copy(cute.local_tile(gbr, (VEC,), (c,)), g4)
            for j in cutlass.range_constexpr(VEC // 2):
                i = c * VEC + 2 * j
                t0, t1 = cute.arch.mul_packed_f32x2((xr[i], xr[i + 1]), (rv, rv))
                a0, a1 = cute.arch.mul_packed_f32x2((t0, t1), (g4[2 * j], g4[2 * j + 1]))
                xr[i], xr[i + 1] = a0, a1
        if mk == 0:
            for i in cutlass.range_constexpr(NV):
                xr[i] = Float32(0.0)
        arow = mA[row, None]
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(
                cute.local_tile(xr, (VEC,), (c,)), cute.local_tile(arow, (VEC,), (c * TPR + t,))
            )
    else:
        if t == 0:
            if mk == 0:
                rv = Float32(0.0)
            mRs[row] = rv


@cute.jit
def _dead_zero(
    mYo: cute.Tensor, hq: Int32, gw: Int32, zb: Int32, tidx: Int32, CTA: cutlass.Constexpr
):
    """Zero-only CTA ``zb``: the 3 dead-head blocks (hq DH columns each, at qd, 3 qd + GW, 5 qd + GW) of rows ZR zb .. ZR zb + ZR - 1 of the scatter output."""
    qd = hq * 128
    q4 = hq * 32
    z4 = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
    z4.fill(0.0)
    for r in cutlass.range_constexpr(ZR):
        yrow = mYo[zb * ZR + r, None]
        for seg in cutlass.range_constexpr(3):
            b4 = (qd + 2 * seg * qd) // VEC
            if const_expr(seg > 0):
                b4 = b4 + gw // VEC
            for c in cutlass.range(tidx, q4, CTA):
                cute.autovec_copy(z4, cute.local_tile(yrow, (VEC,), (b4 + c,)))


@cute.kernel
def _p2_kernel(
    mX: cute.Tensor,
    mY: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mScal: cute.Tensor,
    mMask: cute.Tensor,
    mV: cute.Tensor,
    mA: cute.Tensor,
    mRs: cute.Tensor,
    mYo: cute.Tensor,
    eps: Float32,
    hq: Int32,
    gw: Int32,
    nz: Int32,
    D: cutlass.Constexpr,
    NC: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    SCAT: cutlass.Constexpr,
    WA: cutlass.Constexpr,
    SHARE: cutlass.Constexpr,
    RP: cutlass.Constexpr,
    CHAIN: cutlass.Constexpr = False,
    FAST: cutlass.Constexpr = False,
):
    """Blocks [0, nz): zero-only CTAs (scatter); blocks [nz, nz + M / RPC): row CTAs."""
    cute.arch.griddepcontrol_launch_dependents()
    _, CTA = _shape(D, NC, RP)
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if const_expr(SCAT and PRO >= 1):
        if bidx < nz:
            _dead_zero(mYo, hq, gw, bidx, tidx, CTA)
        else:
            _rows(
                mX,
                mY,
                mGa,
                mGb,
                mScal,
                mMask,
                mV,
                mA,
                mRs,
                eps,
                bidx - nz,
                tidx,
                D,
                NC,
                PRO,
                WA,
                SHARE,
                RP,
                CHAIN,
                FAST,
            )
    elif const_expr(SCAT):
        _dead_zero(mYo, hq, gw, bidx, tidx, CTA)
    else:
        _rows(
            mX,
            mY,
            mGa,
            mGb,
            mScal,
            mMask,
            mV,
            mA,
            mRs,
            eps,
            bidx,
            tidx,
            D,
            NC,
            PRO,
            WA,
            SHARE,
            RP,
            CHAIN,
            FAST,
        )


def _make_host(D, NC, PRO, SCAT, WA, SHARE, RP, CHAIN=False, FAST=False):
    TPR, CTA = _shape(D, NC, RP)

    @cute.jit
    def host(
        mX: cute.Tensor,
        mY: cute.Tensor,
        mGa: cute.Tensor,
        mGb: cute.Tensor,
        mScal: cute.Tensor,
        mMask: cute.Tensor,
        mV: cute.Tensor,
        mA: cute.Tensor,
        mRs: cute.Tensor,
        mYo: cute.Tensor,
        M: Int32,
        eps: Float32,
        hq: Int32,
        gw: Int32,
        stream,
    ):
        nz = M // ZR if SCAT else M * 0
        nr = M // (CTA // TPR) if PRO >= 1 else M * 0
        _p2_kernel(
            mX,
            mY,
            mGa,
            mGb,
            mScal,
            mMask,
            mV,
            mA,
            mRs,
            mYo,
            eps,
            hq,
            gw,
            nz,
            D,
            NC,
            PRO,
            SCAT,
            WA,
            SHARE,
            RP,
            CHAIN,
            FAST,
        ).launch(grid=[nz + nr, 1, 1], block=[CTA, 1, 1], stream=stream)

    return host


_CACHE = {}


def _compiled(D, NC, PRO, SCAT, WA=True, SHARE=False, RP=1, CHAIN=False, FAST=False):
    key = (D, NC, PRO, SCAT, WA, SHARE, RP) + ((CHAIN, FAST) if CHAIN else ())
    fn = _CACHE.get(key)
    if fn is None:
        m = cute.sym_int()
        rs = (D if PRO else cute.sym_int64(), 1)
        fx, fy, fv, fa = (
            make_fake_tensor(Float32, (m, D), stride=rs, assumed_align=16) for _ in range(4)
        )
        fga, fgb = (
            make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=16) for _ in range(2)
        )
        fsc = make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4)
        fmk = make_fake_tensor(
            Int32, (m,), stride=(1 if PRO else cute.sym_int64(),), assumed_align=4
        )
        frs = make_fake_tensor(Float32, (cute.sym_int(),), stride=(1,), assumed_align=4)
        fyo = make_fake_tensor(
            Float32,
            (m, cute.sym_int()),
            stride=(cute.sym_int64(divisibility=128), 1),
            assumed_align=16,
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host(D, NC, PRO, SCAT, WA, SHARE, RP, CHAIN, FAST),
            fx,
            fy,
            fga,
            fgb,
            fsc,
            fmk,
            fv,
            fa,
            frs,
            fyo,
            Int32(16),
            Float32(1e-6),
            Int32(12),
            Int32(768),
            stream,
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    return fn


def _rp(m, d, nc):
    """Row groups per CTA: up to four at M <= 512 (M / RPC CTAs leave most SMs free for the GEMM's PDL prologue; the per-row thread count, loads and reduction order are unchanged), one beyond, always a divisor of 16 / RPC0 and a CTA of <= 1024 threads."""
    tpr, cta1 = _shape(d, nc)
    rpc0 = cta1 // tpr
    if m > 512:
        return 1
    for rp in (4, 2):
        if cta1 * rp <= 1024 and (16 % (rpc0 * rp)) == 0:
            return rp
    return 1


def _nc(m, d, chain=False):
    """16-byte chunks per array per thread: up to four (fewer, fatter threads: cheaper row sums and fewer warps per row, every load still issued up front), one when D does not tile into >= 128-thread rows; ``chain``: three at the 64-row D = 768 shape."""
    if chain and m == 64 and d == 768:
        return 3
    for nc in (4, 2):
        if d % (VEC * 32 * nc) == 0 and d // (VEC * nc) >= 128:
            return nc
    return 1


def _dense(name, t, shape):
    if (
        t.dtype != torch.float32
        or tuple(t.shape) != tuple(shape)
        or not t.is_contiguous()
        or t.data_ptr() % 16
    ):
        raise ValueError(
            f"{name}: expected a contiguous 16-byte aligned fp32 {tuple(shape)}, got {tuple(t.shape)}"
        )


def _dead(dead, m):
    """``(y, hq, gw)`` of a scatter call: validated, or a placeholder when not scattering."""
    if dead is None:
        return None, 0, 0
    y, hq, gw = dead
    hq, gw = int(hq), int(gw)
    if (
        y.dtype != torch.float32
        or y.dim() != 2
        or y.shape[0] != m
        or y.shape[1] != 6 * hq * 128 + 2 * gw
        or y.stride(1) != 1
        or y.stride(0) % 128
        or y.data_ptr() % 16
    ):
        raise ValueError("scatter y must be fp32 (M, 6 hq DH + 2 GW), rows 16-byte aligned")
    return y, hq, gw


def run_p2(p2, ws, dead=None, rs=None, rp=1, chain=False):
    """``ws (M, D)`` fp32 = the A operand of ``p2 = (pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out)``; ``v_out`` = v for PRO >= 2; ``dead = (y, hq, gw)``: also zero the scatter dead-head columns of ``y``."""
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    pro = int(pro)
    if pro not in (1, 2, 3):
        raise ValueError(f"PRO {pro} outside 1 .. 3")
    if x_res.dim() != 2:
        raise ValueError("x_res must be 2-D")
    m, d = int(x_res.shape[0]), int(x_res.shape[1])
    if d % 128 or not 0 < d <= D_MAX or m % 16 or m < 16 or m * d > (1 << 31):
        raise ValueError(
            f"P2 rows ({m}, {d}) outside the contract (D a multiple of 128 up to {D_MAX}, M a multiple of 16)"
        )
    _dense("x_res", x_res, (m, d))
    _dense("g_b", g_b, (d,))
    wa = rs is None
    if wa:
        _dense("ws", ws, (m, d))
    else:
        if rs.dtype != torch.float32 or tuple(rs.shape) != (m,) or not rs.is_contiguous():
            raise ValueError("rs must be fp32 (M,)")
        ws = x_res
    if mask.dtype != torch.int32 or tuple(mask.shape) != (m,) or not mask.is_contiguous():
        raise ValueError("mask must be int32 (M,)")
    if pro >= 2:
        _dense("y_br", y_br, (m, d))
        _dense("g_a", g_a, (d,))
        _dense("v_out", v_out, (m, d))
        if v_out.data_ptr() in (x_res.data_ptr(), y_br.data_ptr()):
            raise ValueError("v_out must not alias an input")
    else:
        y_br, g_a, v_out = x_res, g_b, ws
    if pro == 3:
        if scalar is None or scalar.dtype != torch.float32 or scalar.numel() != 1:
            raise ValueError("PRO 3 takes a 1-element fp32 scalar")
    else:
        scalar = g_b[:1]
    yo, hq, gw = _dead(dead, m)
    share = 1024 <= m <= 4096
    nc = _nc(m, d, chain)
    rp = min(_rp(m, d, nc), rp) if rp > 1 else 1
    fast = chain and m == 128 and d == 1280
    _compiled(d, nc, pro, yo is not None, wa, share, rp, chain, fast)(
        x_res,
        y_br,
        g_a,
        g_b,
        scalar,
        mask,
        v_out,
        ws,
        g_b if wa else rs,
        ws if yo is None else yo,
        m,
        float(eps),
        hq,
        gw,
    )
