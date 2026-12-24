# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Single-launch outer backward for small / mid M (hidden kind, x (M, D) fp32), CuTe DSL.
#
# Entry 3 (bwd_outer): dxo = r (g dyo - xh c), c = mean(g dyo xh); dgo = sum_rows dyo xh.
#   ONE launch, two CTA roles split by block index (CTA-uniform, no cross-CTA communication):
#   * column CTAs (blocks 0 .. NCOL-1): dgo over a CW-wide column slice for EVERY row, from the inputs alone:
#     dgo[c] = sum_rows dyo[row, c] x[row, c] rstd_in[row] (rstd_in = fp32 of the exact rstd, a producer
#     guarantee) -- per-thread fp32 row-strided partials, then a fixed-order smem sum; dgo written directly.
#   * row CTAs: RPC rows each, the row register resident, one-pass row sums, dxo.
#   No zero kernel, no atomics, deterministic. Both roles meet ONE CTA-wide barrier call site.
import cutlass
import cutlass.cute as cute
from arch_gate import NO_CLUSTER, NO_PDL, gdc_launch_dependents, gdc_wait  # noqa: F401
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

_GMEM = cute.AddressSpace.gmem


def _gview(addr, elem_off, n, align):
    p = cute.make_ptr(Float32, addr + elem_off * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bfly(vals, width):
    o = width // 2
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


@cute.kernel
def _outer_split_kernel(
    mX: cute.Tensor,  # (M, D)
    mG: cute.Tensor,  # (D,)
    mDY: cute.Tensor,  # (M, D) dyo
    mRin: cute.Tensor,  # (M,) rstd_in
    mO: cute.Tensor,  # (M, D) dxo
    mDg: cute.Tensor,  # (D,) dgo
    M: Int32,
    eps: Float32,
    D: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    WPR: cutlass.Constexpr,
    RPC: cutlass.Constexpr,
    CW: cutlass.Constexpr,
    U: cutlass.Constexpr,
    USE_RIN: cutlass.Constexpr,
    PDL_WAIT: cutlass.Constexpr,
    TRIGGER: cutlass.Constexpr,
):
    if const_expr(TRIGGER):
        gdc_launch_dependents()
    NCOL = D // CW
    TPR = 32 * WPR
    NTH = TPR * RPC
    TPC = CW // 4  # column role: threads per row (16-byte vectors)
    RL = NTH // TPC  # column role: row lanes
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    inv_d = Float32(1.0 / D)
    xa = mX.iterator.toint()
    da = mDY.iterator.toint()
    oa = mO.iterator.toint()

    smem = cutlass.utils.SmemAllocator()
    sCol = smem.allocate_tensor(Float32, cute.make_layout((CW, RL)), byte_alignment=16)
    sRed = None
    if const_expr(WPR > 1):
        sRed = smem.allocate_tensor(
            Float32, cute.make_layout((1 if USE_RIN else 2, WPR, RPC)), byte_alignment=16
        )

    is_col = bidx < NCOL
    # ---- row role state
    rg = tidx // TPR
    t = tidx - rg * TPR
    wr = t // 32
    cols = [(v * TPR + t) * VEC for v in range(NV)]
    fx = [cute.make_rmem_tensor((VEC,), Float32) for v in range(NV)]
    fd = [cute.make_rmem_tensor((VEC,), Float32) for v in range(NV)]
    gv = [cute.make_rmem_tensor((VEC,), Float32) for v in range(NV)]
    s0 = Float32(0.0)
    s1 = Float32(0.0)
    rin = Float32(0.0)
    row = (bidx - NCOL) * RPC + rg
    roff = Int64(0)
    # ---- column role state
    ccol = bidx * CW + (tidx % TPC) * 4
    rl = tidx // TPC
    acc = cute.make_rmem_tensor((4,), Float32)
    acc.fill(0.0)

    if is_col:
        nit = (M + RL * U - 1) // (RL * U)
        xs = [cute.make_rmem_tensor((4,), Float32) for u in range(U)]
        ds = [cute.make_rmem_tensor((4,), Float32) for u in range(U)]
        rs = cute.make_rmem_tensor((U,), Float32)
        for it in cutlass.range(nit):
            base = it * (RL * U) + rl
            for u in cutlass.range_constexpr(U):
                rr = cutlass.min(base + u * RL, M - 1)
                off = Int64(rr) * Int64(D) + Int64(ccol)
                cute.autovec_copy(_gview(xa, off, 4, 16), xs[u])
                cute.autovec_copy(_gview(da, off, 4, 16), ds[u])
                rs[u] = mRin[rr]
            for u in cutlass.range_constexpr(U):
                if base + u * RL < M:
                    for j in cutlass.range_constexpr(4):
                        acc[j] = acc[j] + ds[u][j] * (xs[u][j] * rs[u])
        for j in cutlass.range_constexpr(4):
            sCol[(tidx % TPC) * 4 + j, rl] = acc[j]
    else:
        lrow = cutlass.min(row, M - 1)
        roff = Int64(lrow) * Int64(D)
        if const_expr(USE_RIN):
            rin = mRin[lrow]
        for v in cutlass.range_constexpr(NV):
            cute.autovec_copy(_gview(xa, roff + Int64(cols[v]), VEC, 4 * VEC), fx[v])
            cute.autovec_copy(_gview(da, roff + Int64(cols[v]), VEC, 4 * VEC), fd[v])
            cute.autovec_copy(_gview(mG.iterator.toint(), Int64(cols[v]), VEC, 4 * VEC), gv[v])
        for v in cutlass.range_constexpr(NV):
            for j in cutlass.range_constexpr(VEC):
                xv = fx[v][j]
                if const_expr(not USE_RIN):
                    s0 = s0 + xv * xv
                s1 = s1 + (gv[v][j] * fd[v][j]) * xv
        if const_expr(USE_RIN):
            s1 = _bfly([s1], 32)[0]
        else:
            s0, s1 = _bfly([s0, s1], 32)
        if const_expr(WPR > 1):
            if lane == 0:
                if const_expr(USE_RIN):
                    sRed[0, wr, rg] = s1
                else:
                    sRed[0, wr, rg] = s0
                    sRed[1, wr, rg] = s1

    cute.arch.sync_threads()  # the one CTA-wide barrier (every thread of every CTA, both roles)

    if is_col:
        if tidx < CW:
            tot = sCol[tidx, 0]
            for l in cutlass.range_constexpr(1, RL):  # noqa: E741
                tot = tot + sCol[tidx, l]
            mDg[bidx * CW + tidx] = tot
    else:
        if const_expr(WPR > 1):
            if const_expr(USE_RIN):
                a1 = sRed[0, 0, rg]
                for w in cutlass.range_constexpr(1, WPR):
                    a1 = a1 + sRed[0, w, rg]
                s1 = a1
            else:
                a0 = sRed[0, 0, rg]
                a1 = sRed[1, 0, rg]
                for w in cutlass.range_constexpr(1, WPR):
                    a0 = a0 + sRed[0, w, rg]
                    a1 = a1 + sRed[1, w, rg]
                s0, s1 = a0, a1
        if const_expr(USE_RIN):
            r = rin
        else:
            ms = s0 * inv_d + eps
            r = cute.math.rsqrt(ms)
            r = r + Float32(0.5) * r * (Float32(1.0) - ms * r * r)
        c = r * (s1 * inv_d)
        if row < M:
            for v in cutlass.range_constexpr(NV):
                o = cute.make_rmem_tensor((VEC,), Float32)
                for j in cutlass.range_constexpr(VEC):
                    xh = fx[v][j] * r
                    o[j] = r * (gv[v][j] * fd[v][j] - xh * c)
                cute.autovec_copy(o, _gview(oa, roff + Int64(cols[v]), VEC, 4 * VEC))
    if const_expr(PDL_WAIT):
        gdc_wait()  # completes only after its predecessor


def _outer_cfg(D, M):
    """(VEC, NV, WPR, RPC, CW, U) of the split outer kernel: row CTAs of RPC rows (VEC-wide vectors, WPR warps per
    row, at most 24 fp32 per thread per row tensor), column CTAs of CW columns; more threads per CTA as M grows (the
    column CTAs stream every row)."""
    nth = 64 if D <= 1024 and M <= 64 else (128 if M <= 512 else (512 if D <= 1024 else 256))
    CW, U = 16, 8
    VEC = 8 if (D // 8) % 32 == 0 else 4
    q = D // (32 * VEC)
    WPR = q
    for w in range(1, q + 1):
        if q % w == 0 and (q // w) * VEC <= 24:
            WPR = w
            break
    NV = q // WPR
    RPC = max(1, nth // (32 * WPR))
    return VEC, NV, WPR, RPC, CW, U


_cache = {}


def outer_split_fn(D, M, pdl_launch, pdl_wait, trigger):
    VEC, NV, WPR, RPC, CW, U = _outer_cfg(D, M)
    use_rin = D >= 1280 and M >= 128
    key = ("osplit", D, VEC, NV, WPR, RPC, CW, U, use_rin, pdl_launch, pdl_wait, trigger)
    fn = _cache.get(key)
    if fn is None:
        nth = 32 * WPR * RPC
        red = 1 if use_rin else 2
        smem = CW * (nth // (CW // 4)) * 4 + (red * WPR * RPC * 4 if WPR > 1 else 0) + 64

        @cute.jit
        def host(mX, mG, mDY, mRin, mO, mDg, M: Int32, eps: Float32, grid: Int32, stream):
            _outer_split_kernel(
                mX,
                mG,
                mDY,
                mRin,
                mO,
                mDg,
                M,
                eps,
                D,
                VEC,
                NV,
                WPR,
                RPC,
                CW,
                U,
                use_rin,
                pdl_wait,
                trigger,
            ).launch(
                grid=[grid, 1, 1],
                block=[nth, 1, 1],
                smem=smem,
                stream=stream,
                use_pdl=(pdl_launch and not NO_PDL),
            )

        m = cute.sym_int()
        rows = lambda: make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=32)  # noqa: E731
        vec = lambda: make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=32)  # noqa: E731
        fn = cute.compile(
            host,
            rows(),
            vec(),
            rows(),
            make_fake_tensor(Float32, (m,), stride=(1,), assumed_align=4),
            rows(),
            vec(),
            Int32(1),
            Float32(1e-6),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn, RPC, D // CW


def launch_outer_split(x, g, dyo, rstd_in, dxo, dgo, eps, first, last):
    M, D = x.shape
    fn, RPC, ncol = outer_split_fn(D, M, not first, not first, not last)
    grid = ncol + (M + RPC - 1) // RPC
    fn(x, g, dyo, rstd_in, dxo, dgo, M, eps, grid)
