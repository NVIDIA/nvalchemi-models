# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The P2 prologue rows kernel of the layer forward GEMMs (CuTe DSL): the bf16 A operand of the qkv_norm / gate_up GEMM from the residual stream, plus (scatter rows) the exact zeros of the dead-head columns, in ONE launch."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

VEC = 4
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
VECB = 8
D_MAX = 4096
ZR = 4
DH = 128
RPT_MIN_M = 256


def _shape(d, nc):
    """(TPR, CTA): threads per row (``nc`` 16-byte chunks per array per thread) and threads per CTA (>= 96)."""
    tpr = d // (VEC * nc)
    return tpr, (128 if tpr < 128 and 128 % tpr == 0 else tpr)


@cute.jit
def _ldr(src_row: cute.Tensor, dst: cute.Tensor, c: Int32):
    """16-byte row-stream load of chunk ``c`` under the L2 evict-first policy (the rows are read once)."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=VEC * 32)
    cute.copy(
        atom,
        cute.local_tile(src_row, (VEC,), (c,)),
        dst,
        cache_policy=cutlass.Int64(L2_EVICT_FIRST),
    )


@cute.jit
def _sta(src: cute.Tensor, dst_row: cute.Tensor, c: Int32):
    """8-byte bf16 store of chunk ``c`` of the A workspace under the L2 evict-last policy (the GEMM re-reads it)."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=VEC * 16)
    cute.copy(
        atom, src, cute.local_tile(dst_row, (VEC,), (c,)), cache_policy=cutlass.Int64(L2_EVICT_LAST)
    )


@cute.jit
def _row_sum(
    val: Float32,
    s_red: cute.Tensor,
    base: cutlass.Constexpr,
    sub: Int32,
    w: Int32,
    lane: Int32,
    NW: cutlass.Constexpr,
) -> Float32:
    """Fixed-order sum over the TPR threads of a row."""
    val = cute.arch.warp_reduction_sum(val)
    tot = val
    if const_expr(NW > 1):
        if lane == 0:
            s_red[base + sub * NW + w] = val
        cute.arch.barrier()
        tot = s_red[base + sub * NW]
        for i in cutlass.range_constexpr(1, NW):
            tot = tot + s_red[base + sub * NW + i]
    return tot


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
    eps: Float32,
    rb: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    NC: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
):
    """Original one-row producer, retained unchanged for all existing routes."""
    TPR, CTA = _shape(D, NC)
    RPC = CTA // TPR
    NW = TPR // 32
    NV = NC * VEC
    sub = tidx // TPR
    t = tidx % TPR
    w = t // 32
    lane = tidx % 32
    row = rb * RPC + sub
    smem = cutlass.utils.SmemAllocator()
    s_red = smem.allocate_tensor(Float32, cute.make_layout(2 * RPC * NW), byte_alignment=16)

    xr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    g4 = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
    gar = cute.make_rmem_tensor(cute.make_layout(NV if PRO >= 2 else VEC), Float32)
    gbr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    xrow = mX[row, None]
    for c in cutlass.range_constexpr(NC):
        _ldr(xrow, cute.local_tile(xr, (VEC,), (c,)), c * TPR + t)
    if const_expr(PRO >= 2):
        yr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
        yrow = mY[row, None]
        for c in cutlass.range_constexpr(NC):
            _ldr(yrow, cute.local_tile(yr, (VEC,), (c,)), c * TPR + t)
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(
                cute.local_tile(mGa, (VEC,), (c * TPR + t,)), cute.local_tile(gar, (VEC,), (c,))
            )
    for c in cutlass.range_constexpr(NC):
        cute.autovec_copy(
            cute.local_tile(mGb, (VEC,), (c * TPR + t,)), cute.local_tile(gbr, (VEC,), (c,))
        )
    mk = mMask[row]
    sc = Float32(1.0)
    if const_expr(PRO == 3):
        sc = mScal[0]

    if const_expr(PRO >= 2):
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(NV):
            ss = ss + yr[i] * yr[i]
        ss = _row_sum(ss, s_red, 0, sub, w, lane, NW)
        ry = cute.math.rsqrt(ss / Float32(D) + eps)
        for c in cutlass.range_constexpr(NC):
            for j in cutlass.range_constexpr(VEC):
                i = c * VEC + j
                tt = yr[i] * ry
                tt = tt * gar[i]
                v = xr[i] + tt
                if const_expr(PRO == 3):
                    v = v * sc
                xr[i] = v
        if mk == 0:
            for i in cutlass.range_constexpr(NV):
                xr[i] = Float32(0.0)
        vrow = mV[row, None]
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(
                cute.local_tile(xr, (VEC,), (c,)), cute.local_tile(vrow, (VEC,), (c * TPR + t,))
            )
    sv = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        sv = sv + xr[i] * xr[i]
    sv = _row_sum(sv, s_red, RPC * NW, sub, w, lane, NW)
    rv = cute.math.rsqrt(sv / Float32(D) + eps)
    arow = mA[row, None]
    for c in cutlass.range_constexpr(NC):
        for j in cutlass.range_constexpr(VEC):
            i = c * VEC + j
            tt = xr[i] * rv
            g4[j] = tt * gbr[i]
        if mk == 0:
            for j in cutlass.range_constexpr(VEC):
                g4[j] = Float32(0.0)
        nb = cute.make_rmem_tensor(cute.make_layout(VEC), BFloat16)
        nb.store(g4.load().to(BFloat16))
        _sta(nb, arow, c * TPR + t)


@cute.jit
def _row_sums(
    vals,
    s_red: cute.Tensor,
    base: cutlass.Constexpr,
    sub: Int32,
    w: Int32,
    lane: Int32,
    NW: cutlass.Constexpr,
    RPC: cutlass.Constexpr,
):
    """Fixed-order sums over the TPR threads of each of the thread group's rows."""
    RPT = len(vals)
    for r in cutlass.range_constexpr(RPT):
        vals[r] = cute.arch.warp_reduction_sum(vals[r])
    if const_expr(NW > 1):
        if lane == 0:
            for r in cutlass.range_constexpr(RPT):
                s_red[base + (r * RPC + sub) * NW + w] = vals[r]
        cute.arch.barrier()
        for r in cutlass.range_constexpr(RPT):
            tot = s_red[base + (r * RPC + sub) * NW]
            for i in cutlass.range_constexpr(1, NW):
                tot = tot + s_red[base + (r * RPC + sub) * NW + i]
            vals[r] = tot
    return vals


@cute.jit
def _rows_rpt(
    mX: cute.Tensor,
    mY: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mScal: cute.Tensor,
    mMask: cute.Tensor,
    mV: cute.Tensor,
    mA: cute.Tensor,
    eps: Float32,
    rb: Int32,
    tidx: Int32,
    D: cutlass.Constexpr,
    NC: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
):
    """The P2 rows of row-CTA ``rb`` with RPT rows per thread group."""
    TPR, CTA = _shape(D, NC)
    RPC = CTA // TPR
    NW = TPR // 32
    NV = NC * VEC
    sub = tidx // TPR
    t = tidx % TPR
    w = t // 32
    lane = tidx % 32
    row0 = (rb * RPC + sub) * RPT
    smem = cutlass.utils.SmemAllocator()
    s_red = smem.allocate_tensor(Float32, cute.make_layout(2 * RPT * RPC * NW), byte_alignment=16)

    xr = [cute.make_rmem_tensor(cute.make_layout(NV), Float32) for _ in range(RPT)]
    g4 = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
    gar = cute.make_rmem_tensor(cute.make_layout(NV if PRO >= 2 else VEC), Float32)
    gbr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    if const_expr(PRO >= 2):
        yr = [cute.make_rmem_tensor(cute.make_layout(NV), Float32) for _ in range(RPT)]
    for r in cutlass.range_constexpr(RPT):
        xrow = mX[row0 + r, None]
        for c in cutlass.range_constexpr(NC):
            _ldr(xrow, cute.local_tile(xr[r], (VEC,), (c,)), c * TPR + t)
    if const_expr(PRO >= 2):
        for r in cutlass.range_constexpr(RPT):
            yrow = mY[row0 + r, None]
            for c in cutlass.range_constexpr(NC):
                _ldr(yrow, cute.local_tile(yr[r], (VEC,), (c,)), c * TPR + t)
    if const_expr(PRO >= 2):
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(
                cute.local_tile(mGa, (VEC,), (c * TPR + t,)), cute.local_tile(gar, (VEC,), (c,))
            )
    for c in cutlass.range_constexpr(NC):
        cute.autovec_copy(
            cute.local_tile(mGb, (VEC,), (c * TPR + t,)), cute.local_tile(gbr, (VEC,), (c,))
        )
    mk = [mMask[row0 + r] for r in range(RPT)]
    sc = Float32(1.0)
    if const_expr(PRO == 3):
        sc = mScal[0]

    if const_expr(PRO >= 2):
        ss = [Float32(0.0) for _ in range(RPT)]
        for r in cutlass.range_constexpr(RPT):
            for i in cutlass.range_constexpr(NV):
                ss[r] = ss[r] + yr[r][i] * yr[r][i]
        ss = _row_sums(ss, s_red, 0, sub, w, lane, NW, RPC)
        for r in cutlass.range_constexpr(RPT):
            ry = cute.math.rsqrt(ss[r] / Float32(D) + eps)
            for c in cutlass.range_constexpr(NC):
                for j in cutlass.range_constexpr(VEC):
                    i = c * VEC + j
                    tt = yr[r][i] * ry
                    tt = tt * gar[i]
                    v = xr[r][i] + tt
                    if const_expr(PRO == 3):
                        v = v * sc
                    xr[r][i] = v
            if mk[r] == 0:
                for i in cutlass.range_constexpr(NV):
                    xr[r][i] = Float32(0.0)
            vrow = mV[row0 + r, None]
            for c in cutlass.range_constexpr(NC):
                cute.autovec_copy(
                    cute.local_tile(xr[r], (VEC,), (c,)),
                    cute.local_tile(vrow, (VEC,), (c * TPR + t,)),
                )
    sv = [Float32(0.0) for _ in range(RPT)]
    for r in cutlass.range_constexpr(RPT):
        for i in cutlass.range_constexpr(NV):
            sv[r] = sv[r] + xr[r][i] * xr[r][i]
    sv = _row_sums(sv, s_red, RPT * RPC * NW, sub, w, lane, NW, RPC)
    for r in cutlass.range_constexpr(RPT):
        rv = cute.math.rsqrt(sv[r] / Float32(D) + eps)
        arow = mA[row0 + r, None]
        for c in cutlass.range_constexpr(NC):
            for j in cutlass.range_constexpr(VEC):
                i = c * VEC + j
                tt = xr[r][i] * rv
                g4[j] = tt * gbr[i]
            if mk[r] == 0:
                for j in cutlass.range_constexpr(VEC):
                    g4[j] = Float32(0.0)
            nb = cute.make_rmem_tensor(cute.make_layout(VEC), BFloat16)
            nb.store(g4.load().to(BFloat16))
            _sta(nb, arow, c * TPR + t)


@cute.jit
def _dead_zero(
    mYo: cute.Tensor, hq: Int32, gw: Int32, zb: Int32, tidx: Int32, CTA: cutlass.Constexpr
):
    """Zero-only CTA ``zb``: the 3 dead-head blocks (hq DH columns each, at ql, 3 ql + GW, 5 ql + GW; ql = hq DH) of rows ZR zb .. ZR zb + ZR - 1 of the bf16 scatter output, 16-byte stores."""
    ql = hq * DH
    q8 = hq * (DH // VECB)
    z8 = cute.make_rmem_tensor(cute.make_layout(VECB), BFloat16)
    for i in cutlass.range_constexpr(VECB):
        z8[i] = BFloat16(0.0)
    for r in cutlass.range_constexpr(ZR):
        yrow = mYo[zb * ZR + r, None]
        for seg in cutlass.range_constexpr(3):
            b8 = (ql + 2 * seg * ql) // VECB
            if const_expr(seg > 0):
                b8 = b8 + gw // VECB
            for c in cutlass.range(tidx, q8, CTA):
                cute.autovec_copy(z8, cute.local_tile(yrow, (VECB,), (b8 + c,)))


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
    mYo: cute.Tensor,
    eps: Float32,
    hq: Int32,
    gw: Int32,
    nz: Int32,
    D: cutlass.Constexpr,
    NC: cutlass.Constexpr,
    PRO: cutlass.Constexpr,
    SCAT: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
):
    """For D=768 scatter, row CTAs precede zero-only CTAs so the dependent GEMM can begin its weight prologue sooner."""
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    TPR, CTA = _shape(D, NC)
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if const_expr(SCAT):
        if const_expr(D == 768):
            nr = mA.shape[0] // ((CTA // TPR) * RPT)
            if bidx < nr:
                if const_expr(RPT == 1):
                    _rows(mX, mY, mGa, mGb, mScal, mMask, mV, mA, eps, bidx, tidx, D, NC, PRO)
                else:
                    _rows_rpt(
                        mX, mY, mGa, mGb, mScal, mMask, mV, mA, eps, bidx, tidx, D, NC, PRO, RPT
                    )
            else:
                _dead_zero(mYo, hq, gw, bidx - nr, tidx, CTA)
        else:
            if bidx < nz:
                _dead_zero(mYo, hq, gw, bidx, tidx, CTA)
            else:
                if const_expr(RPT == 1):
                    _rows(mX, mY, mGa, mGb, mScal, mMask, mV, mA, eps, bidx - nz, tidx, D, NC, PRO)
                else:
                    _rows_rpt(
                        mX,
                        mY,
                        mGa,
                        mGb,
                        mScal,
                        mMask,
                        mV,
                        mA,
                        eps,
                        bidx - nz,
                        tidx,
                        D,
                        NC,
                        PRO,
                        RPT,
                    )
    else:
        if const_expr(RPT == 1):
            _rows(mX, mY, mGa, mGb, mScal, mMask, mV, mA, eps, bidx, tidx, D, NC, PRO)
        else:
            _rows_rpt(mX, mY, mGa, mGb, mScal, mMask, mV, mA, eps, bidx, tidx, D, NC, PRO, RPT)


def _make_host(D, NC, PRO, SCAT, RPT):
    TPR, CTA = _shape(D, NC)
    RPC = CTA // TPR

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
        mYo: cute.Tensor,
        M: Int32,
        eps: Float32,
        hq: Int32,
        gw: Int32,
        stream,
    ):
        nz = M // ZR if SCAT else M * 0
        nr = M // (RPC * RPT)
        _p2_kernel(
            mX, mY, mGa, mGb, mScal, mMask, mV, mA, mYo, eps, hq, gw, nz, D, NC, PRO, SCAT, RPT
        ).launch(grid=[nz + nr, 1, 1], block=[CTA, 1, 1], stream=stream)

    return host


_CACHE: dict = {}


def _compiled(D, NC, PRO, SCAT, RPT):
    key = (D, NC, PRO, SCAT, RPT)
    fn = _CACHE.get(key)
    if fn is None:
        m = cute.sym_int()
        fx, fy, fv = (
            make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=16) for _ in range(3)
        )
        fa = make_fake_tensor(BFloat16, (m, D), stride=(D, 1), assumed_align=16)
        fga, fgb = (
            make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=16) for _ in range(2)
        )
        fsc = make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4)
        fmk = make_fake_tensor(Int32, (m,), stride=(1,), assumed_align=4)
        fyo = make_fake_tensor(
            BFloat16,
            (m, cute.sym_int()),
            stride=(cute.sym_int64(divisibility=128), 1),
            assumed_align=16,
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host(D, NC, PRO, SCAT, RPT),
            fx,
            fy,
            fga,
            fgb,
            fsc,
            fmk,
            fv,
            fa,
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


def _nc(d, scat=False, m=0):
    """16-byte chunks per array per thread: up to four (fewer, fatter threads: cheaper row sums and fewer warps per row, every load still issued up front), one when D does not tile into >= 128-thread rows."""
    if d == 768:
        return d // (VEC * 32)
    if d == 1024 and m <= 64:
        return 2
    if d == 1024 and m <= 384:
        return 4
    if d == 1280 and m <= 384:
        return 5
    for nc in (4, 2):
        if d % (VEC * 32 * nc) == 0 and d // (VEC * nc) >= 128:
            return nc
    return 1


def _rpt(m, d):
    """Two consecutive rows per group at the measured M=256/1024 deep-row regimes."""
    return 2 if ((m in (RPT_MIN_M, 1024) and d >= 1024) or (m == 384 and d == 1280)) else 1


def _dense(name, t, shape, dtype=torch.float32):
    if (
        t.dtype != dtype
        or tuple(t.shape) != tuple(shape)
        or not t.is_contiguous()
        or t.data_ptr() % 16
    ):
        raise ValueError(
            f"{name}: expected a contiguous 16-byte aligned {dtype} {tuple(shape)}, got {tuple(t.shape)} {t.dtype}"
        )


def _dead(dead, m):
    """``(y, hq, gw)`` of a scatter call: validated, or a placeholder when not scattering."""
    if dead is None:
        return None, 0, 0
    y, hq, gw = dead
    hq, gw = int(hq), int(gw)
    if (
        y.dtype != torch.bfloat16
        or y.dim() != 2
        or y.shape[0] != m
        or y.shape[1] != 6 * hq * DH + 2 * gw
        or y.stride(1) != 1
        or y.stride(0) % 128
        or gw % 128
        or y.data_ptr() % 16
    ):
        raise ValueError("scatter y must be bf16 (M, 6 hq DH + 2 GW), rows 256-byte aligned")
    return y, hq, gw


def run_p2(p2, ws, dead=None, rowfirst=False):
    """``ws (M, D)`` bf16 = the A operand of ``p2 = (pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out)``; ``v_out`` = v for PRO >= 2; ``dead = (y, hq, gw)``: also zero the scatter dead-head columns of the bf16 ``y``."""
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
    _dense("ws", ws, (m, d), torch.bfloat16)
    if mask.dtype != torch.int32 or tuple(mask.shape) != (m,) or not mask.is_contiguous():
        raise ValueError("mask must be int32 (M,)")
    if pro >= 2:
        _dense("y_br", y_br, (m, d))
        _dense("g_a", g_a, (d,))
        _dense("v_out", v_out, (m, d))
        if v_out.data_ptr() in (x_res.data_ptr(), y_br.data_ptr()):
            raise ValueError("v_out must not alias an input")
    else:
        y_br, g_a, v_out = x_res, g_b, x_res
    if pro == 3:
        if scalar is None or scalar.dtype != torch.float32 or scalar.numel() != 1:
            raise ValueError("PRO 3 takes a 1-element fp32 scalar")
    else:
        scalar = g_b[:1]
    yo, hq, gw = _dead(dead, m)
    scat = yo is not None
    one_warp_768 = scat or rowfirst
    _compiled(d, _nc(d, one_warp_768, m), pro, scat, _rpt(m, d))(
        x_res,
        y_br,
        g_a,
        g_b,
        scalar,
        mask,
        v_out,
        ws,
        ws if yo is None else yo,
        m,
        float(eps),
        hq,
        gw,
    )
