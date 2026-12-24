# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""first_layer_input_norm_backward on Hopper / Ampere: layer 0's PLAIN input-norm backward (rows), CuTe DSL."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

VEC = 4
CH = 32 * VEC
D_MAX = 4096
ALIGN = 16


def _split(d: int):
    """(warps per row, chunks per warp): 4 warps per row when the chunk count allows it, else 2 chunks per warp, else one chunk per warp."""
    nc = d // CH
    if d == 2048:
        return 8, 2
    if nc % 4 == 0:
        return 4, nc // 4
    if nc % 2 == 0 and nc // 2 <= 16:
        return nc // 2, 2
    return nc, 1


@cute.jit
def _chunk(row: cute.Tensor, idx: Int32) -> cute.Tensor:
    return cute.local_tile(row, (VEC,), (idx,))


@cute.kernel
def _p3_in_kernel(
    mDn: cute.Tensor,
    mX: cute.Tensor,
    mG: cute.Tensor,
    mDxr: cute.Tensor,
    mMask: cute.Tensor,
    mDx: cute.Tensor,
    eps: Float32,
    D: cutlass.Constexpr[int],
    WPR: cutlass.Constexpr[int],
    CPW: cutlass.Constexpr[int],
    has_dxr: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    warp = tidx // 32
    NV = CPW * VEC
    smem = cutlass.utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(2 * WPR), byte_alignment=16)
    xv = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dn = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    gb = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dv = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    xrow = mX[row, None]
    nrow = mDn[row, None]
    live = mMask[row] != 0
    for c in cutlass.range_constexpr(CPW):
        idx = (warp * CPW + c) * 32 + lane
        cute.autovec_copy(_chunk(xrow, idx), cute.local_tile(xv, (VEC,), (c,)))
        cute.autovec_copy(_chunk(nrow, idx), cute.local_tile(dn, (VEC,), (c,)))
        cute.autovec_copy(_chunk(mG, idx), cute.local_tile(gb, (VEC,), (c,)))
        if const_expr(has_dxr):
            cute.autovec_copy(_chunk(mDxr[row, None], idx), cute.local_tile(dv, (VEC,), (c,)))
    ss = Float32(0.0)
    sd = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        ss = ss + xv[i] * xv[i]
        sd = sd + xv[i] * (gb[i] * dn[i])
    ss = cute.arch.warp_reduction_sum(ss)
    sd = cute.arch.warp_reduction_sum(sd)
    if lane == 0:
        sred[warp] = ss
        sred[WPR + warp] = sd
    cute.arch.barrier()
    ss = Float32(0.0)
    sd = Float32(0.0)
    for w in cutlass.range_constexpr(WPR):
        ss = ss + sred[w]
        sd = sd + sred[WPR + w]
    r = cute.math.rsqrt(ss / Float32(D) + eps)
    cb = r * (sd / Float32(D))
    out = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    for i in cutlass.range_constexpr(NV):
        v = r * (gb[i] * dn[i] - xv[i] * r * cb)
        if const_expr(has_dxr):
            v = v + dv[i]
        out[i] = v
    if not live:
        for i in cutlass.range_constexpr(NV):
            out[i] = Float32(0.0)
    dxrow = mDx[row, None]
    for c in cutlass.range_constexpr(CPW):
        idx = (warp * CPW + c) * 32 + lane
        cute.autovec_copy(cute.local_tile(out, (VEC,), (c,)), _chunk(dxrow, idx))


def _make_host_in(D: int, WPR: int, CPW: int, has_dxr: bool):
    @cute.jit
    def host(
        mDn: cute.Tensor,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDxr: cute.Tensor,
        mMask: cute.Tensor,
        mDx: cute.Tensor,
        M: Int32,
        eps: Float32,
        stream,
    ):
        _p3_in_kernel(mDn, mX, mG, mDxr, mMask, mDx, eps, D, WPR, CPW, has_dxr).launch(
            grid=[M, 1, 1],
            block=[32 * WPR, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
        )

    return host


_CACHE_IN: dict = {}


def _compiled_in(D: int, has_dxr: bool):
    key = (D, has_dxr)
    fn = _CACHE_IN.get(key)
    if fn is None:
        wpr, cpw = _split(D)
        m = cute.sym_int()

        def row2():
            return make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=ALIGN)

        fg = make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=ALIGN)
        fmk = make_fake_tensor(Int32, (m,), stride=(1,), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host_in(D, wpr, cpw, has_dxr), row2(), row2(), fg, row2(), fmk, row2(), Int32(1), Float32(1e-6), stream,
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE_IN[key] = fn
    return fn


def supports_p3_in(m: int, d: int) -> bool:
    return d % CH == 0 and 0 < d <= D_MAX and m >= 16 and m % 16 == 0 and m * d <= (1 << 31)


def _dense(name, t, dtype, shape, align=ALIGN):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype or not t.is_cuda:
        raise ValueError(f"{name}: expected a CUDA {dtype} tensor")
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: shape {tuple(t.shape)}, contract {tuple(shape)}")
    if not t.is_contiguous() or t.data_ptr() % align:
        raise ValueError(f"{name}: must be contiguous and {align}-byte aligned")


def run_p3_in(dn, x, g, dx_res, mask, eps, dx):
    """dx = ([dx_res +] rmsbwd(x, g, dn)); exact zeros where mask == 0 (the plain input-norm backward; every input is read before the row is written, so ``dx`` may alias an input)."""
    m, d = int(x.shape[0]), int(x.shape[1])
    if not supports_p3_in(m, d):
        raise ValueError(
            f"M = {m}, D = {d}: the P3 input-norm rows take M % 16 == 0 and D a multiple of {CH} up to {D_MAX}"
        )
    for name, t in (("dn", dn), ("x", x), ("dx", dx)):
        _dense(name, t, torch.float32, (m, d))
    _dense("g", g, torch.float32, (d,))
    _dense("mask", mask, torch.int32, (m,), 4)
    has_dxr = dx_res is not None
    if has_dxr:
        _dense("dx_res", dx_res, torch.float32, (m, d))
    _compiled_in(d, has_dxr)(dn, x, g, dx_res if has_dxr else dn, mask, dx, m, float(eps))


@cute.kernel
def _p3_kernel(
    mDn: cute.Tensor,
    mV: cute.Tensor,
    mY: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mDxr: cute.Tensor,
    mMask: cute.Tensor,
    mScal: cute.Tensor,
    mDy: cute.Tensor,
    mDx: cute.Tensor,
    eps: Float32,
    D: cutlass.Constexpr[int],
    WPR: cutlass.Constexpr[int],
    CPW: cutlass.Constexpr[int],
    has_dxr: cutlass.Constexpr[bool],
    has_scale: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    warp = tidx // 32
    NV = CPW * VEC
    smem = cutlass.utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(4 * WPR), byte_alignment=16)
    vv = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dn = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    yy = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    gb = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    ga = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dxr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    live = mMask[row] != 0
    for c in cutlass.range_constexpr(CPW):
        idx = (warp * CPW + c) * 32 + lane
        cute.autovec_copy(_chunk(mV[row, None], idx), cute.local_tile(vv, (VEC,), (c,)))
        cute.autovec_copy(_chunk(mDn[row, None], idx), cute.local_tile(dn, (VEC,), (c,)))
        cute.autovec_copy(_chunk(mY[row, None], idx), cute.local_tile(yy, (VEC,), (c,)))
        cute.autovec_copy(_chunk(mGb, idx), cute.local_tile(gb, (VEC,), (c,)))
        cute.autovec_copy(_chunk(mGa, idx), cute.local_tile(ga, (VEC,), (c,)))
        if const_expr(has_dxr):
            cute.autovec_copy(_chunk(mDxr[row, None], idx), cute.local_tile(dxr, (VEC,), (c,)))
    scale = Float32(1.0)
    if const_expr(has_scale):
        scale = mScal[0]
    ss = Float32(0.0)
    sd = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        ss = ss + vv[i] * vv[i]
        sd = sd + vv[i] * (gb[i] * dn[i])
    ss = cute.arch.warp_reduction_sum(ss)
    sd = cute.arch.warp_reduction_sum(sd)
    if lane == 0:
        sred[warp] = ss
        sred[WPR + warp] = sd
    cute.arch.barrier()
    ss = Float32(0.0)
    sd = Float32(0.0)
    for w in cutlass.range_constexpr(WPR):
        ss = ss + sred[w]
        sd = sd + sred[WPR + w]
    r = cute.math.rsqrt(ss / Float32(D) + eps)
    cb = r * (sd / Float32(D))
    dv = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    for i in cutlass.range_constexpr(NV):
        t = r * (gb[i] * dn[i] - vv[i] * r * cb)
        if const_expr(has_dxr):
            t = t + dxr[i]
        if const_expr(has_scale):
            t = t * scale
        dv[i] = t
    if not live:
        for i in cutlass.range_constexpr(NV):
            dv[i] = Float32(0.0)
    ss = Float32(0.0)
    sd = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        ss = ss + yy[i] * yy[i]
        sd = sd + yy[i] * (ga[i] * dv[i])
    ss = cute.arch.warp_reduction_sum(ss)
    sd = cute.arch.warp_reduction_sum(sd)
    if lane == 0:
        sred[2 * WPR + warp] = ss
        sred[3 * WPR + warp] = sd
    cute.arch.barrier()
    ss = Float32(0.0)
    sd = Float32(0.0)
    for w in cutlass.range_constexpr(WPR):
        ss = ss + sred[2 * WPR + w]
        sd = sd + sred[3 * WPR + w]
    r = cute.math.rsqrt(ss / Float32(D) + eps)
    cb = r * (sd / Float32(D))
    dy = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    for i in cutlass.range_constexpr(NV):
        t = r * (ga[i] * dv[i] - yy[i] * r * cb)
        dy[i] = t
    if not live:
        for i in cutlass.range_constexpr(NV):
            dy[i] = Float32(0.0)
    for c in cutlass.range_constexpr(CPW):
        idx = (warp * CPW + c) * 32 + lane
        cute.autovec_copy(cute.local_tile(dv, (VEC,), (c,)), _chunk(mDx[row, None], idx))
        cute.autovec_copy(cute.local_tile(dy, (VEC,), (c,)), _chunk(mDy[row, None], idx))


def _make_host_p3(D: int, WPR: int, CPW: int, has_dxr: bool, has_scale: bool):
    @cute.jit
    def host(
        mDn: cute.Tensor,
        mV: cute.Tensor,
        mY: cute.Tensor,
        mGa: cute.Tensor,
        mGb: cute.Tensor,
        mDxr: cute.Tensor,
        mMask: cute.Tensor,
        mScal: cute.Tensor,
        mDy: cute.Tensor,
        mDx: cute.Tensor,
        M: Int32,
        eps: Float32,
        stream,
    ):
        _p3_kernel(
            mDn,
            mV,
            mY,
            mGa,
            mGb,
            mDxr,
            mMask,
            mScal,
            mDy,
            mDx,
            eps,
            D,
            WPR,
            CPW,
            has_dxr,
            has_scale,
        ).launch(
            grid=[M, 1, 1],
            block=[32 * WPR, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=1,
        )

    return host


_CACHE_P3: dict = {}


def _compiled_p3(D: int, has_dxr: bool, has_scale: bool):
    key = (D, has_dxr, has_scale)
    fn = _CACHE_P3.get(key)
    if fn is None:
        wpr, cpw = _split(D)
        m = cute.sym_int()

        def row2():
            return make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=ALIGN)

        fg = make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=ALIGN)
        fs = make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4)
        fmk = make_fake_tensor(Int32, (m,), stride=(1,), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host_p3(D, wpr, cpw, has_dxr, has_scale), row2(), row2(), row2(), fg, fg, row2(), fmk, fs, row2(), row2(), Int32(1), Float32(1e-6), stream,
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE_P3[key] = fn
    return fn


def p3_contract(dn, v, y, g_a, g_b, scalar, dx_res, mask, a_out, dt_out) -> str | None:
    """None when ``run_p3`` takes this call, else why not (the caller then runs the torch twin and records the reason)."""
    if v.dim() != 2:
        return "v must be 2-D"
    m, d = int(v.shape[0]), int(v.shape[1])
    if not supports_p3_in(m, d):
        return f"shape m={m} d={d} outside the kernel's contract (rows % 16, D % 128 <= {D_MAX})"
    ops = [
        ("dn", dn, (m, d)),
        ("v", v, (m, d)),
        ("y", y, (m, d)),
        ("a_out", a_out, (m, d)),
        ("dt_out", dt_out, (m, d)),
        ("g_a", g_a, (d,)),
        ("g_b", g_b, (d,)),
    ]
    if dx_res is not None:
        ops.append(("dx_res", dx_res, (m, d)))
    for name, t, shape in ops:
        if (
            t.dtype != torch.float32
            or tuple(t.shape) != shape
            or not t.is_cuda
            or not t.is_contiguous()
            or t.data_ptr() % ALIGN
        ):
            return f"{name}: not a contiguous 16-byte aligned CUDA fp32 tensor of shape {shape}"
    if mask.dtype != torch.int32 or tuple(mask.shape) != (m,) or not mask.is_contiguous():
        return "mask must be int32 (M,)"
    if scalar is not None and (scalar.dtype != torch.float32 or scalar.numel() != 1):
        return "scalar must be a 1-element fp32 tensor"
    return None


def run_p3(dn, v, y, g_a, g_b, scalar, dx_res, mask, eps, a_out, dt_out):
    """The residual-norms backward rows: ``dt_out = rmsbwd(v, g_b, dn) [+ dx_res] [* scalar]``, ``a_out = rmsbwd(y, g_a, dt_out)``, exact zeros on dead rows."""
    why = p3_contract(dn, v, y, g_a, g_b, scalar, dx_res, mask, a_out, dt_out)
    if why is not None:
        raise ValueError(f"run_p3: {why}")
    has_dxr, has_scale = dx_res is not None, scalar is not None
    m, d = int(v.shape[0]), int(v.shape[1])
    _compiled_p3(d, has_dxr, has_scale)(
        dn,
        v,
        y,
        g_a,
        g_b,
        dx_res if has_dxr else dn,
        mask,
        scalar if has_scale else g_b[:1],
        a_out,
        dt_out,
        m,
        float(eps),
    )
