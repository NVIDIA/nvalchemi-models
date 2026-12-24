# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P3 prologue rows of the high-precision layer backward GEMMs (the residual-norm backward in front of the three_term GEMM), CuTe DSL."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

VEC = 4
CH = 32 * VEC
D_MAX = 4096
ALIGN = 16
M_ONE = 256


def _split(d: int, two: bool, narrow: bool):
    """(warps per row, chunks per warp): 4 warps per row when the chunk count allows it (128-thread CTAs: the register file then holds >= 7 rows per SM at D 2048, one wave of 1024 rows), else 2 chunks per warp, else one chunk per warp."""
    nc = d // CH
    if two and d == 4096:
        return 8, 4
    if not two and d == 2048:
        return (16, 1) if narrow else (8, 2)
    if nc % 4 == 0:
        return 4, nc // 4
    if nc % 2 == 0 and nc // 2 <= 16:
        return nc // 2, 2
    return nc, 1


def _mbpm(nv: int, two: bool):
    """minimum resident CTAs per SM handed to the compiler (its register cap): the two-phase variant trades a few registers for rows in flight; the one-round-trip small-M variant keeps the compiler free."""
    if not two:
        return 1
    return 8 if nv <= 16 else 4


@cute.jit
def _chunk(row: cute.Tensor, idx: Int32) -> cute.Tensor:
    return cute.local_tile(row, (VEC,), (idx,))


@cute.jit
def _dn_grouped(
    mWs: cute.Tensor,
    r,
    M,
    idx,
    dst: cute.Tensor,
    S: cutlass.Constexpr[int],
    RG: cutlass.Constexpr[int],
):
    """The dn chunk ``idx`` of row ``r`` as the producer's skipped ``reduce_kernel`` would have written it: ``RG`` groups of contiguous split slices ``[g S / RG, (g + 1) S / RG)``, each summed from 0.0 in slice order, then the group sums added in group order (bitwise the reduced fp32 row)."""
    t = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
    acc = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
    for g in cutlass.range_constexpr(RG):
        p = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
        for i in cutlass.range_constexpr(VEC):
            p[i] = Float32(0.0)
        for sl in cutlass.range_constexpr(g * S // RG, (g + 1) * S // RG):
            cute.autovec_copy(_chunk(mWs[sl * M + r, None], idx), t)
            for i in cutlass.range_constexpr(VEC):
                p[i] = p[i] + t[i]
        if const_expr(g == 0):
            for i in cutlass.range_constexpr(VEC):
                acc[i] = p[i]
        else:
            for i in cutlass.range_constexpr(VEC):
                acc[i] = acc[i] + p[i]
    cute.autovec_copy(acc, dst)


@cute.kernel
def _p3_kernel(
    mDn: cute.Tensor,
    mXv: cute.Tensor,
    mYb: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mScal: cute.Tensor,
    mDxr: cute.Tensor,
    mMask: cute.Tensor,
    mDy: cute.Tensor,
    mDt: cute.Tensor,
    mWs: cute.Tensor,
    H0: Int32,
    eps: Float32,
    D: cutlass.Constexpr[int],
    WPR: cutlass.Constexpr[int],
    CPW: cutlass.Constexpr[int],
    has_scalar: cutlass.Constexpr[bool],
    has_dxr: cutlass.Constexpr[bool],
    TWO: cutlass.Constexpr[bool],
    EARLY_R2: cutlass.Constexpr[bool],
    DN_S: cutlass.Constexpr[int] = 0,
    DN_RG: cutlass.Constexpr[int] = 1,
):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    warp = tidx // 32
    NV = CPW * VEC
    smem = cutlass.utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(4 * WPR), byte_alignment=16)

    xv = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dn = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    gb = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    yb = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    ga = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dv = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    xrow = mXv[row, None]
    nrow = mDn[row, None]
    yrow = mYb[row, None]
    live = mMask[row] != 0
    sc = Float32(1.0)
    if const_expr(has_scalar):
        sc = mScal[0]
    for c in cutlass.range_constexpr(CPW):
        idx = (warp * CPW + c) * 32 + lane
        cute.autovec_copy(_chunk(xrow, idx), cute.local_tile(xv, (VEC,), (c,)))
        if const_expr(DN_S == 0):
            cute.autovec_copy(_chunk(nrow, idx), cute.local_tile(dn, (VEC,), (c,)))
        else:
            if row < H0:
                cute.autovec_copy(_chunk(nrow, idx), cute.local_tile(dn, (VEC,), (c,)))
            else:
                _dn_grouped(
                    mWs, row, mMask.shape[0], idx, cute.local_tile(dn, (VEC,), (c,)), DN_S, DN_RG
                )
        cute.autovec_copy(_chunk(mGb, idx), cute.local_tile(gb, (VEC,), (c,)))
        if const_expr(not TWO):
            cute.autovec_copy(_chunk(yrow, idx), cute.local_tile(yb, (VEC,), (c,)))
            cute.autovec_copy(_chunk(mGa, idx), cute.local_tile(ga, (VEC,), (c,)))
            if const_expr(has_dxr):
                cute.autovec_copy(_chunk(mDxr[row, None], idx), cute.local_tile(dv, (VEC,), (c,)))

    ss = Float32(0.0)
    sd = Float32(0.0)
    ss2 = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        ss = ss + xv[i] * xv[i]
        sd = sd + xv[i] * (gb[i] * dn[i])
        if const_expr(not TWO):
            ss2 = ss2 + yb[i] * yb[i]
    ss = cute.arch.warp_reduction_sum(ss)
    sd = cute.arch.warp_reduction_sum(sd)
    if const_expr(not TWO):
        ss2 = cute.arch.warp_reduction_sum(ss2)
    if lane == 0:
        sred[warp] = ss
        sred[WPR + warp] = sd
        if const_expr(not TWO):
            sred[2 * WPR + warp] = ss2
    cute.arch.barrier()
    ss = Float32(0.0)
    sd = Float32(0.0)
    if const_expr(not TWO):
        ss2 = Float32(0.0)
    for w in cutlass.range_constexpr(WPR):
        ss = ss + sred[w]
        sd = sd + sred[WPR + w]
        if const_expr(not TWO):
            ss2 = ss2 + sred[2 * WPR + w]
    r = cute.math.rsqrt(ss / Float32(D) + eps)
    cb = r * (sd / Float32(D))
    if const_expr(EARLY_R2):
        r2 = cute.math.rsqrt(ss2 / Float32(D) + eps)
    if const_expr(TWO):
        for c in cutlass.range_constexpr(CPW):
            idx = (warp * CPW + c) * 32 + lane
            if const_expr(has_dxr):
                cute.autovec_copy(_chunk(mDxr[row, None], idx), cute.local_tile(dv, (VEC,), (c,)))
    for i in cutlass.range_constexpr(NV):
        v = r * (gb[i] * dn[i] - xv[i] * r * cb)
        if const_expr(has_dxr):
            v = v + dv[i]
        if const_expr(has_scalar):
            v = v * sc
        dv[i] = v
    if const_expr(TWO):
        for c in cutlass.range_constexpr(CPW):
            idx = (warp * CPW + c) * 32 + lane
            cute.autovec_copy(_chunk(yrow, idx), cute.local_tile(yb, (VEC,), (c,)))
            cute.autovec_copy(_chunk(mGa, idx), cute.local_tile(ga, (VEC,), (c,)))
    dtrow = mDt[row, None]
    dyrow = mDy[row, None]
    out = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    if live:
        for c in cutlass.range_constexpr(CPW):
            idx = (warp * CPW + c) * 32 + lane
            cute.autovec_copy(cute.local_tile(dv, (VEC,), (c,)), _chunk(dtrow, idx))
    else:
        for i in cutlass.range_constexpr(NV):
            out[i] = Float32(0.0)
        for c in cutlass.range_constexpr(CPW):
            idx = (warp * CPW + c) * 32 + lane
            cute.autovec_copy(cute.local_tile(out, (VEC,), (c,)), _chunk(dtrow, idx))

    sd2 = Float32(0.0)
    for i in cutlass.range_constexpr(NV):
        if const_expr(TWO):
            ss2 = ss2 + yb[i] * yb[i]
        sd2 = sd2 + yb[i] * (ga[i] * dv[i])
    if const_expr(TWO):
        ss2 = cute.arch.warp_reduction_sum(ss2)
    sd2 = cute.arch.warp_reduction_sum(sd2)
    if lane == 0:
        if const_expr(TWO):
            sred[2 * WPR + warp] = ss2
        sred[3 * WPR + warp] = sd2
    cute.arch.barrier()
    if const_expr(TWO):
        ss2 = Float32(0.0)
    sd2 = Float32(0.0)
    for w in cutlass.range_constexpr(WPR):
        if const_expr(TWO):
            ss2 = ss2 + sred[2 * WPR + w]
        sd2 = sd2 + sred[3 * WPR + w]
    if const_expr(not EARLY_R2):
        r2 = cute.math.rsqrt(ss2 / Float32(D) + eps)
    cb2 = r2 * (sd2 / Float32(D))

    if live:
        for i in cutlass.range_constexpr(NV):
            out[i] = r2 * (ga[i] * dv[i] - yb[i] * r2 * cb2)
        for c in cutlass.range_constexpr(CPW):
            idx = (warp * CPW + c) * 32 + lane
            cute.autovec_copy(cute.local_tile(out, (VEC,), (c,)), _chunk(dyrow, idx))
    else:
        for i in cutlass.range_constexpr(NV):
            out[i] = Float32(0.0)
        for c in cutlass.range_constexpr(CPW):
            idx = (warp * CPW + c) * 32 + lane
            cute.autovec_copy(cute.local_tile(out, (VEC,), (c,)), _chunk(dyrow, idx))
    cute.arch.griddepcontrol_wait()


def _make_host(
    D: int,
    WPR: int,
    CPW: int,
    has_scalar: bool,
    has_dxr: bool,
    two: bool,
    early_r2: bool,
    mbpm: int,
    dn_s: int = 0,
    dn_rg: int = 1,
):
    @cute.jit
    def host(
        mDn: cute.Tensor,
        mXv: cute.Tensor,
        mYb: cute.Tensor,
        mGa: cute.Tensor,
        mGb: cute.Tensor,
        mScal: cute.Tensor,
        mDxr: cute.Tensor,
        mMask: cute.Tensor,
        mDy: cute.Tensor,
        mDt: cute.Tensor,
        mWs: cute.Tensor,
        H0: Int32,
        M: Int32,
        eps: Float32,
        stream,
    ):
        _p3_kernel(
            mDn,
            mXv,
            mYb,
            mGa,
            mGb,
            mScal,
            mDxr,
            mMask,
            mDy,
            mDt,
            mWs,
            H0,
            eps,
            D,
            WPR,
            CPW,
            has_scalar,
            has_dxr,
            two,
            early_r2,
            dn_s,
            dn_rg,
        ).launch(
            grid=[M, 1, 1],
            block=[32 * WPR, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=mbpm,
        )

    return host


_CACHE: dict = {}


def _compiled(
    D: int, has_scalar: bool, has_dxr: bool, two: bool, narrow: bool, early_r2: bool, dn=(0, 1)
):
    key = (D, has_scalar, has_dxr, two, narrow, early_r2, dn)
    fn = _CACHE.get(key)
    if fn is None:
        wpr, cpw = _split(D, two, narrow)
        mbpm = 4 if two and D == 4096 else _mbpm(cpw * VEC, two)
        m = cute.sym_int()

        def row2():
            return make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=ALIGN)

        fga = make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=ALIGN)
        fgb = make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=ALIGN)
        fsc = make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4)
        fmk = make_fake_tensor(Int32, (m,), stride=(1,), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host(D, wpr, cpw, has_scalar, has_dxr, two, early_r2, mbpm, *dn),
            row2(), row2(), row2(), fga, fgb, fsc, row2(), fmk, row2(), row2(),
            make_fake_tensor(Float32, (cute.sym_int(), D), stride=(D, 1), assumed_align=ALIGN), Int32(0), Int32(1),
            Float32(1e-6), stream,
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[key] = fn
    return fn


def _dense(name, t, dtype, shape, align=ALIGN):
    if not isinstance(t, torch.Tensor) or t.dtype != dtype or not t.is_cuda:
        raise ValueError(f"{name}: expected a CUDA {dtype} tensor")
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: shape {tuple(t.shape)}, contract {tuple(shape)}")
    if not t.is_contiguous() or t.data_ptr() % align:
        raise ValueError(f"{name}: must be contiguous and {align}-byte aligned")


def _deferred_args(dn, m, d):
    """(dn tensor, workspace view, H0, (S, RG)) of a plain or deferred ``dn`` (``DeferredDn``: the producer's partials)."""
    if getattr(dn, "is_deferred_dn", False):
        ws = dn.ws
        if ws.dtype != torch.float32 or not ws.is_contiguous() or tuple(ws.shape) != (dn.ns, m, d):
            raise ValueError(
                f"deferred dn: workspace {tuple(ws.shape)} {ws.dtype}, expected contiguous fp32 {(dn.ns, m, d)}"
            )
        return dn.direct, ws.view(dn.ns * m, d), int(dn.h0), (int(dn.ns), int(dn.rg))
    return dn, dn, 0, (0, 1)


def run_p3(dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, eps, dy, dt_out):
    """dt_out = ([dx_res +] rmsbwd(x_v, g_b, dn)) [* scalar]; dy = rmsbwd(y_br, g_a, dt_out); exact zeros where mask == 0."""
    m, d = int(x_v.shape[0]), int(x_v.shape[1])
    dn, ws, h0, dnc = _deferred_args(dn, m, d)
    if d % CH or not 0 < d <= D_MAX:
        raise ValueError(f"D = {d}: the P3 rows take a multiple of {CH} up to {D_MAX}")
    if m % 16 or m < 16 or m * d > (1 << 31):
        raise ValueError(f"M = {m}: a multiple of 16 with M x D below 2^31")
    for name, t in (("dn", dn), ("x_v", x_v), ("y_br", y_br), ("dy", dy), ("dt_out", dt_out)):
        _dense(name, t, torch.float32, (m, d))
    _dense("g_a", g_a, torch.float32, (d,))
    _dense("g_b", g_b, torch.float32, (d,))
    _dense("mask", mask, torch.int32, (m,), 4)
    has_dxr = dx_res is not None
    if has_dxr:
        _dense("dx_res", dx_res, torch.float32, (m, d))
    has_scalar = scalar is not None
    if has_scalar:
        _dense("scalar", scalar, torch.float32, (1,), 4)
    for name, t in (("dn", dn), ("x_v", x_v), ("y_br", y_br), ("dx_res", dx_res)):
        if t is not None and t.data_ptr() == dt_out.data_ptr():
            raise ValueError(f"dt_out must not alias {name}")
    two = m > M_ONE and not (d <= 1280 and m <= 4096)
    narrow = not two and d == 2048 and m == 16 and not has_scalar
    early_r2 = d == 768 and 256 <= m <= 4096
    fn = _compiled(d, has_scalar, has_dxr, two, narrow, early_r2, dnc)
    fn(
        dn,
        x_v,
        y_br,
        g_a,
        g_b,
        scalar if has_scalar else g_a[:1],
        dx_res if has_dxr else dn,
        mask,
        dy,
        dt_out,
        ws,
        h0,
        m,
        float(eps),
    )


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
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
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
    cute.arch.griddepcontrol_wait()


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
        wpr, cpw = _split(D, False, False)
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
