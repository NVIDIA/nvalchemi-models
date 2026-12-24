# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P3 prologue rows kernels of the default-class layer backward GEMMs (CuTe DSL): the residual-norm backward fused with the single bf16 rounding of the GEMM operand."""

from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, const_expr
from cutlass.cute.runtime import make_fake_tensor

KMAX = 4
L2_EVICT_LAST = 0x14F0000000000000
L2_EVICT_FIRST = 0x12F0000000000000
PRO_CARVEOUT = 100


@cute.jit
def _chunk(
    t: cute.Tensor, c, lt: Int32, TPR: cutlass.Constexpr[int], V: cutlass.Constexpr[int]
) -> cute.Tensor:
    return cute.local_tile(t, (V,), (c * TPR + lt,))


@cute.jit
def _load_row(src: cute.Tensor, dst: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int], TPR: cutlass.Constexpr[int],
              V: cutlass.Constexpr[int]):  # fmt: skip
    for c in cutlass.range_constexpr(NC):
        cute.autovec_copy(_chunk(src, c, lt, TPR, V), cute.local_tile(dst, (V,), (c,)))


@cute.jit
def _load_row_streaming(src: cute.Tensor, dst: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int],
                        TPR: cutlass.Constexpr[int], V: cutlass.Constexpr[int]):  # fmt: skip
    atom = cute.make_copy_atom(
        cute.nvgpu.common.CopyG2ROp(),
        Float32,
        num_bits_per_copy=32 * V,
        load_cache_mode=cute.nvgpu.common.LoadCacheMode.STREAMING,
    )
    for c in cutlass.range_constexpr(NC):
        cute.copy(atom, _chunk(src, c, lt, TPR, V), cute.local_tile(dst, (V,), (c,)))


@cute.jit
def _store_row_persisting(src: cute.Tensor, dst: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int],
                          TPR: cutlass.Constexpr[int], V: cutlass.Constexpr[int]):  # fmt: skip
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyR2GOp(), dst.element_type, num_bits_per_copy=V * dst.element_type.width
    )
    for c in cutlass.range_constexpr(NC):
        cute.copy(
            atom,
            cute.local_tile(src, (V,), (c,)),
            _chunk(dst, c, lt, TPR, V),
            cache_policy=cutlass.Int64(L2_EVICT_LAST),
        )


@cute.jit
def _store_row_evict_first(src: cute.Tensor, dst: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int],
                           TPR: cutlass.Constexpr[int], V: cutlass.Constexpr[int]):  # fmt: skip
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyR2GOp(), dst.element_type, num_bits_per_copy=V * dst.element_type.width
    )
    for c in cutlass.range_constexpr(NC):
        cute.copy(
            atom,
            cute.local_tile(src, (V,), (c,)),
            _chunk(dst, c, lt, TPR, V),
            cache_policy=cutlass.Int64(L2_EVICT_FIRST),
        )


@cute.jit
def _store_row(src: cute.Tensor, dst: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int], TPR: cutlass.Constexpr[int],
               V: cutlass.Constexpr[int]):  # fmt: skip
    for c in cutlass.range_constexpr(NC):
        cute.autovec_copy(cute.local_tile(src, (V,), (c,)), _chunk(dst, c, lt, TPR, V))


@cute.jit
def _zero_row(dst: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int], TPR: cutlass.Constexpr[int],
              V: cutlass.Constexpr[int]):  # fmt: skip
    z = cute.make_rmem_tensor(cute.make_layout(V), Float32)
    for i in cutlass.range_constexpr(V):
        z[i] = Float32(0.0)
    if const_expr(dst.element_type == BFloat16):
        zb = cute.make_rmem_tensor(cute.make_layout(V), BFloat16)
        zb.store(z.load().to(BFloat16))
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(zb, _chunk(dst, c, lt, TPR, V))
    else:
        for c in cutlass.range_constexpr(NC):
            cute.autovec_copy(z, _chunk(dst, c, lt, TPR, V))


@cute.jit
def _zero_regs(t: cute.Tensor, n: cutlass.Constexpr[int]):
    for i in cutlass.range_constexpr(n):
        t[i] = Float32(0.0)


@cute.jit
def _row_math(
    vr,
    dnr,
    drr,
    yr,
    ga,
    gb,
    gt,
    mGa,
    mGb,
    sred,
    base1,
    base2,
    lane,
    wr,
    lt,
    mScal,
    eps,
    lv,
    row,
    mDt,
    mP,
    D: cutlass.Constexpr[int],
    NC: cutlass.Constexpr[int],
    TPR: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    WPR: cutlass.Constexpr[int],
    GE: cutlass.Constexpr[bool],
    HAS_SCAL: cutlass.Constexpr[bool],
    HAS_DR: cutlass.Constexpr[bool],
    PERSIST: cutlass.Constexpr[bool],
    DT_EF: cutlass.Constexpr[bool],
):
    """The row's arithmetic from registers: dt -> mDt[row], dy -> mP[row] (zeros when lv == 0, nothing when lv == 2)."""
    NV = NC * V
    fma2 = cute.arch.fma_packed_f32x2
    mul2 = cute.arch.mul_packed_f32x2
    ss0 = Float32(0.0)
    ss1 = Float32(0.0)
    sd0 = Float32(0.0)
    sd1 = Float32(0.0)
    sy0 = Float32(0.0)
    sy1 = Float32(0.0)
    for c in cutlass.range_constexpr(NC):
        gc = cute.local_tile(gb, (V,), (c,))
        if const_expr(not GE):
            cute.autovec_copy(_chunk(mGb, c, lt, TPR, V), gt)
            gc = gt
        for i in cutlass.range_constexpr(0, V, 2):
            k = c * V + i
            v2 = (vr[k], vr[k + 1])
            y2 = (yr[k], yr[k + 1])
            ss0, ss1 = fma2(v2, v2, (ss0, ss1))
            gd0, gd1 = mul2((gc[i], gc[i + 1]), (dnr[k], dnr[k + 1]))
            dnr[k] = gd0
            dnr[k + 1] = gd1
            sd0, sd1 = fma2(v2, (gd0, gd1), (sd0, sd1))
            sy0, sy1 = fma2(y2, y2, (sy0, sy1))
    ss = ss0 + ss1
    sd = sd0 + sd1
    sy = sy0 + sy1
    ss = cute.arch.warp_reduction_sum(ss)
    sd = cute.arch.warp_reduction_sum(sd)
    sy = cute.arch.warp_reduction_sum(sy)
    if const_expr(WPR > 1):
        if lane == 0:
            sred[base1 + wr * KMAX] = ss
            sred[base1 + wr * KMAX + 1] = sd
            sred[base1 + wr * KMAX + 2] = sy
        cute.arch.barrier()
        ss = sred[base1]
        sd = sred[base1 + 1]
        sy = sred[base1 + 2]
        for w in cutlass.range_constexpr(1, WPR):
            ss = ss + sred[base1 + w * KMAX]
            sd = sd + sred[base1 + w * KMAX + 1]
            sy = sy + sred[base1 + w * KMAX + 2]
    inv_d = Float32(1.0 / D)
    r = cute.math.rsqrt(ss * inv_d + eps)
    cb = r * (sd * inv_d)
    nrcb = Float32(0.0) - r * cb
    sc = Float32(1.0)
    if const_expr(HAS_SCAL):
        sc = mScal[0]
    sd20 = Float32(0.0)
    sd21 = Float32(0.0)
    for c in cutlass.range_constexpr(NC):
        gc = cute.local_tile(ga, (V,), (c,))
        if const_expr(not GE):
            cute.autovec_copy(_chunk(mGa, c, lt, TPR, V), gt)
            gc = gt
        for i in cutlass.range_constexpr(0, V, 2):
            k = c * V + i
            t0, t1 = fma2((nrcb, nrcb), (vr[k], vr[k + 1]), (dnr[k], dnr[k + 1]))
            if const_expr(HAS_DR):
                d0, d1 = fma2((r, r), (t0, t1), (drr[k], drr[k + 1]))
            else:
                d0, d1 = mul2((r, r), (t0, t1))
            if const_expr(HAS_SCAL):
                d0, d1 = mul2((d0, d1), (sc, sc))
            vr[k] = d0
            vr[k + 1] = d1
            u0, u1 = mul2((gc[i], gc[i + 1]), (d0, d1))
            dnr[k] = u0
            dnr[k + 1] = u1
            sd20, sd21 = fma2((yr[k], yr[k + 1]), (u0, u1), (sd20, sd21))
    if lv == 1:
        if const_expr(DT_EF):
            _store_row_evict_first(vr, mDt[row, None], lt, NC, TPR, V)
        else:
            _store_row(vr, mDt[row, None], lt, NC, TPR, V)
    sd2 = sd20 + sd21
    sd2 = cute.arch.warp_reduction_sum(sd2)
    if const_expr(WPR > 1):
        if lane == 0:
            sred[base2 + wr * KMAX] = sd2
        cute.arch.barrier()
        sd2 = sred[base2]
        for w in cutlass.range_constexpr(1, WPR):
            sd2 = sd2 + sred[base2 + w * KMAX]
    r2 = cute.math.rsqrt(sy * inv_d + eps)
    cb2 = r2 * (sd2 * inv_d)
    nr2cb2 = Float32(0.0) - r2 * cb2
    for k in cutlass.range_constexpr(0, NV, 2):
        t0, t1 = fma2((nr2cb2, nr2cb2), (yr[k], yr[k + 1]), (dnr[k], dnr[k + 1]))
        y0, y1 = mul2((r2, r2), (t0, t1))
        yr[k] = y0
        yr[k + 1] = y1
    if lv == 1:
        if const_expr(mP.element_type == BFloat16):
            pb = cute.make_rmem_tensor(cute.make_layout(NV), BFloat16)
            pb.store(yr.load().to(BFloat16))
            if const_expr(PERSIST):
                _store_row_persisting(pb, mP[row, None], lt, NC, TPR, V)
            else:
                _store_row(pb, mP[row, None], lt, NC, TPR, V)
        else:
            _store_row(yr, mP[row, None], lt, NC, TPR, V)
    elif lv == 0:
        _zero_row(mDt[row, None], lt, NC, TPR, V)
        _zero_row(mP[row, None], lt, NC, TPR, V)


RED_SLICES = 8


@cute.jit
def _ld(
    src: cute.Tensor, dst: cute.Tensor, STREAM: cutlass.Constexpr[bool], V: cutlass.Constexpr[int]
):
    if const_expr(STREAM):
        atom = cute.make_copy_atom(
            cute.nvgpu.common.CopyG2ROp(),
            Float32,
            num_bits_per_copy=32 * V,
            load_cache_mode=cute.nvgpu.common.LoadCacheMode.STREAMING,
        )
        cute.copy(atom, src, dst)
    else:
        cute.autovec_copy(src, dst)


@cute.jit
def _load_dn_ws(mWs: cute.Tensor, r, T, dnr: cute.Tensor, lt: Int32, NC: cutlass.Constexpr[int],
                TPR: cutlass.Constexpr[int], V: cutlass.Constexpr[int], NS: cutlass.Constexpr[int],
                SL: cutlass.Constexpr[bool], STREAM: cutlass.Constexpr[bool]):  # fmt: skip
    """dn row `r` of the producer's split-K workspace (NS slices of T rows, slice s = rows [s T, (s + 1) T) of mWs) summed in the producer reduce's order, so that dn is bitwise the fp32 row the skipped reduce launch would have written: SL False (`_reduce_kernel_flat[_static]`): acc = ws[0]; acc += ws[s], s = 1 .. NS - 1; SL True (`_reduce_kernel_sliced`): p_w = 0 + ws[w] + ws[w + 8] + ... (w = 0 .. 7), dn = p_0 + p_1 + ... + p_7."""
    t = cute.make_rmem_tensor(cute.make_layout(V), Float32)
    for c in cutlass.range_constexpr(NC):
        d = cute.local_tile(dnr, (V,), (c,))
        if const_expr(not SL):
            _ld(_chunk(mWs[r, None], c, lt, TPR, V), d, STREAM, V)
            for s in cutlass.range_constexpr(1, NS):
                _ld(_chunk(mWs[s * T + r, None], c, lt, TPR, V), t, STREAM, V)
                for i in cutlass.range_constexpr(V):
                    d[i] = d[i] + t[i]
        else:
            p = cute.make_rmem_tensor(cute.make_layout(RED_SLICES * V), Float32)
            for w in cutlass.range_constexpr(RED_SLICES):
                for i in cutlass.range_constexpr(V):
                    p[w * V + i] = Float32(0.0)
                for s in cutlass.range_constexpr(w, NS, RED_SLICES):
                    _ld(_chunk(mWs[s * T + r, None], c, lt, TPR, V), t, STREAM, V)
                    for i in cutlass.range_constexpr(V):
                        p[w * V + i] = p[w * V + i] + t[i]
            for i in cutlass.range_constexpr(V):
                acc = p[i]
                for w in cutlass.range_constexpr(1, RED_SLICES):
                    acc = acc + p[w * V + i]
                d[i] = acc


@cute.kernel
def _p3_rows_kernel(
    mDn: cute.Tensor,
    mXv: cute.Tensor,
    mYb: cute.Tensor,
    mDr: cute.Tensor,
    mGa: cute.Tensor,
    mGb: cute.Tensor,
    mScal: cute.Tensor,
    mMask: cute.Tensor,
    mDt: cute.Tensor,
    mP: cute.Tensor,
    mWs: cute.Tensor,
    M: Int32,
    T: Int32,
    eps: Float32,
    D: cutlass.Constexpr[int],
    HAS_SCAL: cutlass.Constexpr[bool],
    HAS_DR: cutlass.Constexpr[bool],
    WPR: cutlass.Constexpr[int],
    RPC: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    GE: cutlass.Constexpr[bool],
    STREAM: cutlass.Constexpr[bool],
    PERSIST: cutlass.Constexpr[bool],
    DT_EF: cutlass.Constexpr[bool],
    DN_NS: cutlass.Constexpr[int],
    DN_SL: cutlass.Constexpr[bool],
    DN_TAIL: cutlass.Constexpr[bool],
):
    TPR = 32 * WPR
    NC = D // (V * TPR)
    NV = NC * V
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    warp = tidx // 32
    lane = tidx % 32
    rg = warp // WPR
    wr = warp % WPR
    lt = tidx % TPR
    row = bidx * RPC + rg

    smem = cutlass.utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(2 * RPC * WPR * KMAX), byte_alignment=16)
    base1 = rg * WPR * KMAX
    base2 = (RPC + rg) * WPR * KMAX

    lv = Int32(2)
    if row < M:
        lv = Int32(0)
        if mMask[row] != 0:
            lv = Int32(1)
    rowc = cutlass.min(row, M - 1)

    gt = cute.make_rmem_tensor(cute.make_layout(V), Float32)
    ga = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    gb = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    if const_expr(GE):
        _load_row(mGa, ga, lt, NC, TPR, V)
        _load_row(mGb, gb, lt, NC, TPR, V)

    vr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    dnr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    drr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    yr = cute.make_rmem_tensor(cute.make_layout(NV), Float32)
    if row < M:
        if const_expr(STREAM):
            _load_row_streaming(mXv[row, None], vr, lt, NC, TPR, V)
            if const_expr(DN_NS == 0):
                _load_row_streaming(mDn[row, None], dnr, lt, NC, TPR, V)
            if const_expr(HAS_DR):
                _load_row_streaming(mDr[row, None], drr, lt, NC, TPR, V)
            _load_row_streaming(mYb[row, None], yr, lt, NC, TPR, V)
        else:
            _load_row(mXv[row, None], vr, lt, NC, TPR, V)
            if const_expr(DN_NS == 0):
                _load_row(mDn[row, None], dnr, lt, NC, TPR, V)
            if const_expr(HAS_DR):
                _load_row(mDr[row, None], drr, lt, NC, TPR, V)
            _load_row(mYb[row, None], yr, lt, NC, TPR, V)
        if const_expr(DN_NS > 0):
            h0 = M - T
            if const_expr(DN_TAIL):
                if row < h0:
                    _load_row(mDn[row, None], dnr, lt, NC, TPR, V)
                else:
                    _load_dn_ws(mWs, row - h0, T, dnr, lt, NC, TPR, V, DN_NS, DN_SL, STREAM)
            else:
                _load_dn_ws(mWs, row, T, dnr, lt, NC, TPR, V, DN_NS, DN_SL, STREAM)
    else:
        _zero_regs(vr, NV)
        _zero_regs(dnr, NV)
        _zero_regs(drr, NV)
        _zero_regs(yr, NV)
    _row_math(
        vr,
        dnr,
        drr,
        yr,
        ga,
        gb,
        gt,
        mGa,
        mGb,
        sred,
        base1,
        base2,
        lane,
        wr,
        lt,
        mScal,
        eps,
        lv,
        rowc,
        mDt,
        mP,
        D,
        NC,
        TPR,
        V,
        WPR,
        GE,
        HAS_SCAL,
        HAS_DR,
        PERSIST,
        DT_EF,
    )


@cute.jit
def launch_rows(
    mDn,
    mXv,
    mYb,
    mDr,
    mGa,
    mGb,
    mScal,
    mMask,
    mDt,
    mP,
    mWs,
    T,
    M,
    eps,
    stream,
    cfg: cutlass.Constexpr,
):
    """The rows launch from inside a host graph: always the first launch of the call, plain (never PDL)."""
    D, HAS_SCAL, HAS_DR, WPR, RPC, V, GE, _, STREAM, PERSIST, DT_EF, DN = cfg
    _p3_rows_kernel(
        mDn, mXv, mYb, mDr, mGa, mGb, mScal, mMask, mDt, mP, mWs, M, T, eps, D, HAS_SCAL, HAS_DR, WPR, RPC, V, GE,
        STREAM, PERSIST, DT_EF, DN[0], DN[1], DN[2],
    ).launch(grid=[cute.ceil_div(M, RPC), 1, 1], block=[32 * WPR * RPC, 1, 1], stream=stream,
             preferred_smem_carveout=PRO_CARVEOUT)  # fmt: skip


def _wpr(D: int, V: int, F: int) -> int:
    """Warps per row so that each thread holds about F floats per row array (V-wide chunks)."""
    n = D // (32 * V)
    nc = max(1, F // V)
    w = 1
    for c in range(1, min(n, 32) + 1):
        if n % c == 0 and n // c >= nc:
            w = c
    return w


FAT_LATE_GAINS = False
FAT_F_2048 = 16
FAT_F_2048_MAX_M = 1 << 30
SMALL_F_NARROW = 4
STREAM_LOADS = True
PERSIST_P = True
FAT_M = 512


class DeferredDn(NamedTuple):
    """`dn` handed over as the producer's split-K workspace instead of the reduced fp32 row (the producer skipped its reduce launch): ws (ns, T, cols) fp32 holds the ns partials of the LAST T rows (T = M unless `direct` is given: then rows [0, M - T) of dn are the plain fp32 rows of `direct`, (M, D)); `sliced` = the sliced reduce's order."""

    ws: torch.Tensor
    ns: int
    sliced: bool
    direct: torch.Tensor | None = None


def _dn_class(dn):
    if isinstance(dn, DeferredDn):
        return (int(dn.ns), bool(dn.sliced), dn.direct is not None)
    return (0, False, False)


def rows_cfg(p3, m, d, out_bf16):
    """The compile-time class of the rows launch: (D, HAS_SCAL, HAS_DR, WPR, RPC, V, GE, out_bf16)."""
    if d % 128 != 0 or d > 4096 or d <= 0:
        raise ValueError(f"P3: D = {d} not a multiple of 128 up to 4096")
    hs = p3[6] is not None
    hd = p3[7] is not None
    if m >= FAT_M:
        f = FAT_F_2048 if d <= 2048 and m < FAT_F_2048_MAX_M else 32
    else:
        f = 16 if d >= 2048 or m >= 256 else SMALL_F_NARROW
    stream = STREAM_LOADS and _stream_rule(d, m, hs)
    persist = PERSIST_P and _persist_rule(d, m)
    dt_ef = _dt_ef_rule(d, m)
    return (
        d,
        hs,
        hd,
        _wpr(d, 4, f),
        1,
        4,
        m < FAT_M or not FAT_LATE_GAINS,
        out_bf16,
        stream,
        persist,
        dt_ef,
        _dn_class(p3[1]),
    )


def _stream_rule(d, m, hs):
    return d == 2048 and m >= 2048 and (hs or m <= 4096)


def _persist_rule(d, m):
    return m >= 1024


def _dt_ef_rule(d, m):
    return False


def rows_fakes(cfg):
    """Fake tensors of the rows operands (dn, x_v, y_br, dx_res, g_a, g_b, scalar, mask, dt_out, P, ws) + T for cute.compile."""
    d, v, out_bf16 = cfg[0], cfg[5], cfg[7]
    m = cute.sym_int()
    al = 4 * v

    def row2(dt=Float32):
        return make_fake_tensor(dt, (m, d), stride=(d, 1), assumed_align=al)

    return [
        row2(),
        row2(),
        row2(),
        row2(),
        make_fake_tensor(Float32, (d,), stride=(1,), assumed_align=al),
        make_fake_tensor(Float32, (d,), stride=(1,), assumed_align=al),
        make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4),
        make_fake_tensor(Int32, (m,), stride=(1,), assumed_align=4),
        row2(),
        row2(BFloat16 if out_bf16 else Float32),
        make_fake_tensor(
            Float32,
            (cute.sym_int(), cute.sym_int()),
            stride=(cute.sym_int64(divisibility=4), 1),
            assumed_align=16,
        ),
        Int32(1),
    ]


_ONE: dict = {}


def _one(device):
    t = _ONE.get(device)
    if t is None:
        t = _ONE[device] = torch.ones(1, dtype=torch.float32, device=device)
    return t


def rows_args(p3, P):
    """The real tensors in `rows_fakes` order (`dx_res` / `scalar` None -> harmless stand-ins; a plain `dn` stands in for the workspace, a DeferredDn without `direct` lends `x_v` as the never-read dn)."""
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    m = int(x_v.shape[0])
    if isinstance(dn, DeferredDn):
        ns, t, cols = (int(x) for x in dn.ws.shape)
        if ns != dn.ns or t > m or (dn.direct is None and t != m) or cols < int(x_v.shape[1]):
            raise ValueError(
                f"P3: deferred dn workspace {tuple(dn.ws.shape)} does not fit ns {dn.ns}, M {m}"
            )
        ws, T = dn.ws.view(ns * t, cols), t
        dn = dn.direct if dn.direct is not None else x_v
    else:
        ws, T = dn, m
    return [
        dn,
        x_v,
        y_br,
        dx_res if dx_res is not None else dn,
        g_a,
        g_b,
        scalar if scalar is not None else _one(x_v.device),
        mask,
        dt_out,
        P,
        ws,
        T,
    ]


_CACHE: dict = {}
