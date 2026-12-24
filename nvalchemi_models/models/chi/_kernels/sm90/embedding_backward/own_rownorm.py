# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized row kernels of the readout chain: D / 4 threads per row."""

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float16, Float32, Float64, Int32, Int64
from cutlass.utils import SmemAllocator


@cute.jit
def _sigmoid(v: Float32):
    e = cute.exp2(-v * Float32(1.4426950408889634), approx=True)
    return cute.rcp(Float32(1.0) + e, approx=True)


@cute.jit
def _load4(t: cute.Tensor, idx):
    """Four consecutive fp32 values t[4 idx : 4 idx + 4] of a 1-D view."""
    frag = cute.make_rmem_tensor((4,), Float32)
    cute.autovec_copy(cute.local_tile(t, (4,), (idx,)), frag)
    return frag


@cute.jit
def _pow2_f32(e):
    """2**e as fp32 for e in [-126, 127] (exact)."""
    return (Int32(e + 127) << 23).bitcast(Float32)


@cute.jit
def _pow2_f64(e):
    """2**e as fp64, built from its exponent bits (exact for |e| <= 1022)."""
    return (Int64(e + 1023) << 52).bitcast(Float64)


@cute.jit
def _scale_exponent(m: Float32):
    """Exponent e such that m * 2**e lies in [2**14, 2**15) (0 for m == 0)."""
    e = Int32(0)
    if m > Float32(0.0):
        field = (m.bitcast(Int32) >> 23) & Int32(255)
        if field == Int32(0):
            field = (((m * _pow2_f32(64)).bitcast(Int32) >> 23) & Int32(255)) - Int32(64)
        e = Int32(141) - field
    return e


@cute.jit
def _store_planes4_f16(P: cute.Tensor, row, idx, vals: cute.Tensor, e):
    """Scale four fp32 values by 2**e and split into fp16 hi / lo pieces."""
    hi = cute.make_rmem_tensor((4,), Float16)
    lo = cute.make_rmem_tensor((4,), Float16)
    e1 = e >> 1
    s1 = _pow2_f32(e1)
    s2 = _pow2_f32(e - e1)
    for i in cutlass.range_constexpr(4):
        x = (vals[i] * s1) * s2
        h = x.to(Float16)
        hi[i] = h
        lo[i] = (x - h.to(Float32)).to(Float16)
    cute.autovec_copy(hi, cute.local_tile(P[0, row, None], (4,), (idx,)))
    cute.autovec_copy(lo, cute.local_tile(P[1, row, None], (4,), (idx,)))


@cute.jit
def _cta_max(v: Float32, parts: cute.Tensor, tid, NW: cutlass.Constexpr):
    for shift in cutlass.range_constexpr(5):
        v = cute.max(v, cute.arch.shuffle_sync_bfly(v, 16 >> shift))
    if tid % 32 == 0:
        parts[tid // 32] = v
    cute.arch.sync_threads()
    a = Float32(0.0)
    for w in cutlass.range_constexpr(NW):
        a = cute.max(a, parts[w])
    return a


@cute.jit
def _cta_sum2(v0: Float32, v1: Float32, parts: cute.Tensor, tid, NW: cutlass.Constexpr):
    for shift in cutlass.range_constexpr(5):
        v0 = v0 + cute.arch.shuffle_sync_bfly(v0, 16 >> shift)
        v1 = v1 + cute.arch.shuffle_sync_bfly(v1, 16 >> shift)
    if tid % 32 == 0:
        parts[tid // 32, 0] = v0
        parts[tid // 32, 1] = v1
    cute.arch.sync_threads()
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    for w in cutlass.range_constexpr(NW):
        a0 = a0 + parts[w, 0]
        a1 = a1 + parts[w, 1]
    return a0, a1


@cute.kernel
def _norm01_vec(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    node: cute.Tensor,
    gin: cute.Tensor,
    gn: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    tile_live: cute.Tensor,
    group_mask: cute.Tensor,
    model_support: cute.Tensor,
    row_exp: cute.Tensor,
    D: cutlass.Constexpr,
    REP: cutlass.Constexpr = 1,
):
    """B0 (layer-0 input norm) + B1 (node norm) backward -> dnp planes."""
    NT = D // (4 * REP)
    NW = NT // 32
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    M = x0.shape[0]
    if row % 64 == 0:
        if tid < 32:
            live = Boolean(False)
            live0 = Boolean(False)
            live1 = Boolean(False)
            for half in cutlass.range_constexpr(2):
                rr = row + tid + half * 32
                if rr < M:
                    atom = am[rr] != 0
                    live = live | atom
                    live0 = live0 | (atom & (group_mask[rr, 0] != Float32(0.0)))
                    live1 = live1 | (atom & (group_mask[rr, 1] != Float32(0.0)))
            any_live = cute.arch.vote_any_sync(live)
            any0 = cute.arch.vote_any_sync(live0)
            any1 = cute.arch.vote_any_sync(live1)
            if tid == 0:
                support = model_support[0]
                flags = Int32(any_live)
                flags = flags | ((Int32(any0) * (support & 3)) << 1)
                flags = flags | ((Int32(any1) * (support & 12)) << 1)
                tile_live[row // 64] = flags
    linear = row * NT + tid
    stride = M * NT
    for index in cutlass.range(linear, cute.size(acc_pos), stride):
        (acc_pos.iterator + Int64(index)).store(Float64(0.0))
    for index in cutlass.range(linear, cute.size(acc_vir), stride):
        (acc_vir.iterator + Int64(index)).store(Float64(0.0))
    res = cute.make_rmem_tensor((4 * REP,), Float32)
    res.fill(Float32(0.0))
    exponent = Int32(0)
    if am[row] != 0:
        smem = SmemAllocator()
        part0 = smem.allocate_tensor(Float32, cute.make_layout((NW, 2), stride=(2, 1)))
        part1 = smem.allocate_tensor(Float32, cute.make_layout((NW, 2), stride=(2, 1)))
        x = cute.make_rmem_tensor((4 * REP,), Float32)
        c = cute.make_rmem_tensor((4 * REP,), Float32)
        d0 = cute.make_rmem_tensor((4 * REP,), Float32)
        z = cute.make_rmem_tensor((4 * REP,), Float32)
        gg = cute.make_rmem_tensor((4 * REP,), Float32)
        for r in cutlass.range_constexpr(REP):
            xr = _load4(x0[row, None], tid + r * NT)
            cr = _load4(dxn0[row, None], tid + r * NT)
            dr = _load4(dx0[row, None], tid + r * NT)
            zr = _load4(node[row, None], tid + r * NT)
            gir = _load4(gin, tid + r * NT)
            ggr = _load4(gn, tid + r * NT)
            for i in cutlass.range_constexpr(4):
                x[r * 4 + i] = xr[i]
                c[r * 4 + i] = gir[i] * cr[i]
                d0[r * 4 + i] = dr[i]
                z[r * 4 + i] = zr[i]
                gg[r * 4 + i] = ggr[i]
        sx = Float32(0.0)
        sxc = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            sx = cute.fma(x[i], x[i], sx)
            sxc = cute.fma(x[i], c[i], sxc)
        tx, tc = _cta_sum2(sx, sxc, part0, tid, NW)
        rx = cute.rsqrt(tx / Float32(D) + eps)
        xc = tc / Float32(D)
        sn = Float32(0.0)
        snc = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            dd = d0[i] + rx * (c[i] - x[i] * rx * rx * xc)
            zz = z[i]
            s = _sigmoid(zz)
            v = zz * s
            g2 = gg[i] * dd
            x[i] = v
            c[i] = g2
            d0[i] = s * (Float32(1.0) + zz * (Float32(1.0) - s))
            sn = cute.fma(v, v, sn)
            snc = cute.fma(v, g2, snc)
        tn, tnc = _cta_sum2(sn, snc, part1, tid, NW)
        rn = cute.rsqrt(tn / Float32(D) + eps)
        nc = tnc / Float32(D)
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            res[i] = rn * (c[i] - x[i] * rn * rn * nc) * d0[i]
            amax = cute.max(amax, cute.abs(res[i]))
        part2 = smem.allocate_tensor(Float32, cute.make_layout(NW))
        exponent = _scale_exponent(_cta_max(amax, part2, tid, NW))
    for r in cutlass.range_constexpr(REP):
        piece = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            piece[i] = res[r * 4 + i]
        _store_planes4_f16(out, row, tid + r * NT, piece, exponent)
    if tid == 0:
        row_exp[row] = exponent
    cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def _norm2_vec(
    ddn: cute.Tensor,
    p2: cute.Tensor,
    gain: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    in_row_exp: cute.Tensor,
    in_col_exp: cute.Tensor,
    row_exp: cute.Tensor,
    D: cutlass.Constexpr,
    REP: cutlass.Constexpr = 1,
):
    """Fixed-order split-K sum of ddn, B2 (disp norm) backward -> dp2 planes."""
    NT = D // (4 * REP)
    NW = NT // 32
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    live = am[row] != 0
    z = cute.make_rmem_tensor((4 * REP,), Float32)
    g = cute.make_rmem_tensor((4 * REP,), Float32)
    fd = cute.make_rmem_tensor((4 * REP,), Float32)
    sv = Float32(0.0)
    if live:
        for r in cutlass.range_constexpr(REP):
            z0 = _load4(p2[row, None], tid + r * NT)
            gg = _load4(gain, tid + r * NT)
            for i in cutlass.range_constexpr(4):
                zz = z0[i]
                s = _sigmoid(zz)
                v = zz * s
                z[r * 4 + i] = v
                g[r * 4 + i] = gg[i]
                fd[r * 4 + i] = s * (Float32(1.0) + zz * (Float32(1.0) - s))
                sv = cute.fma(v, v, sv)
    cute.arch.griddepcontrol_wait()
    res = cute.make_rmem_tensor((4 * REP,), Float32)
    res.fill(Float32(0.0))
    exponent = Int32(0)
    if live:
        smem = SmemAllocator()
        parts = smem.allocate_tensor(Float32, cute.make_layout((NW, 2), stride=(2, 1)))
        er = in_row_exp[row]
        dv = cute.make_rmem_tensor((4 * REP,), Float32)
        if cutlass.const_expr(ddn.shape[0] == 1):
            h1 = (-er) >> 1
            f1 = _pow2_f32(h1)
            f2 = _pow2_f32(-er - h1)
            for r in cutlass.range_constexpr(REP):
                pv = _load4(ddn[0, row, None], tid + r * NT)
                for i in cutlass.range_constexpr(4):
                    dv[r * 4 + i] = (pv[i] * f1) * f2
        else:
            acc = cute.make_rmem_tensor((4 * REP,), Float64)
            acc.fill(Float64(0.0))
            for split in cutlass.range_constexpr(ddn.shape[0]):
                for r in cutlass.range_constexpr(REP):
                    pv = _load4(ddn[split, row, None], tid + r * NT)
                    for i in cutlass.range_constexpr(4):
                        acc[r * 4 + i] = acc[r * 4 + i] + Float64(pv[i])
            for i in cutlass.range_constexpr(4 * REP):
                dv[i] = Float32(acc[i] * _pow2_f64(-er))
        sc = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            gc = g[i] * dv[i]
            g[i] = gc
            sc = cute.fma(z[i], gc, sc)
        tv, tc = _cta_sum2(sv, sc, parts, tid, NW)
        r_ = cute.rsqrt(tv / Float32(D) + eps)
        vc = tc / Float32(D)
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            res[i] = r_ * (g[i] - z[i] * r_ * r_ * vc) * fd[i]
            amax = cute.max(amax, cute.abs(res[i]))
        part2 = smem.allocate_tensor(Float32, cute.make_layout(NW))
        exponent = _scale_exponent(_cta_max(amax, part2, tid, NW))
    for r in cutlass.range_constexpr(REP):
        piece = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            piece[i] = res[r * 4 + i]
        _store_planes4_f16(out, row, tid + r * NT, piece, exponent)
    if tid == 0:
        row_exp[row] = exponent
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _dsilu(v: Float32):
    s = _sigmoid(v)
    return s * (Float32(1.0) + v * (Float32(1.0) - s))


@cute.kernel
def _reduce_bound_f16(
    partial: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    in_row_exp: cute.Tensor,
    in_col_exp: cute.Tensor,
    minimum_fused_embedding: cute.Tensor,
    row_exp: cute.Tensor,
    LOG_K: cutlass.Constexpr,
    EARLY: cutlass.Constexpr,
):
    """Fixed-order FP64 split sum, with a conservative operand-derived scale."""
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    N = partial.shape[2]
    q = block * 128 + tid
    row = q // (N // 4)
    idx = q - row * (N // 4)
    derivative = cute.make_rmem_tensor((4,), Float32)
    ec = cute.make_rmem_tensor((4,), Int32)
    if row < partial.shape[1]:
        h = _load4(H[row, None], idx)
        for i in cutlass.range_constexpr(4):
            derivative[i] = _dsilu(h[i])
        cute.autovec_copy(cute.local_tile(in_col_exp, (4,), (idx,)), ec)
    minimum = minimum_fused_embedding[0]
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(EARLY):
        cute.arch.griddepcontrol_launch_dependents()
    if row < partial.shape[1]:
        er = in_row_exp[row]
        exponent = cute.max(Int32(-113), cute.min(Int32(163), er + minimum - Int32(17 + LOG_K)))
        acc = cute.make_rmem_tensor((4,), Float64)
        acc.fill(Float64(0.0))
        for split in cutlass.range_constexpr(partial.shape[0]):
            pv = _load4(partial[split, row, None], idx)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + Float64(pv[i])
        res = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            res[i] = Float32(acc[i] * _pow2_f64(-(er + ec[i]))) * derivative[i]
        _store_planes4_f16(C, row, idx, res, exponent)
        if idx == 0:
            row_exp[row] = exponent
    if cutlass.const_expr(not EARLY):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def reduce_rows_f16(
    partial: cute.Tensor,
    H: cute.Tensor,
    C: cute.Tensor,
    in_row_exp: cute.Tensor,
    in_col_exp: cute.Tensor,
    minimum_fused_embedding: cute.Tensor,
    row_exp: cute.Tensor,
    LOG_K: cutlass.Constexpr,
    EARLY: cutlass.Constexpr,
    stream,
):
    _reduce_bound_f16(
        partial, H, C, in_row_exp, in_col_exp, minimum_fused_embedding, row_exp, LOG_K, EARLY
    ).launch(
        grid=((partial.shape[1] * (partial.shape[2] // 4) + 127) // 128, 1, 1),
        block=(128, 1, 1),
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def norm01_vec(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    node: cute.Tensor,
    gin: cute.Tensor,
    gn: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    tile_live: cute.Tensor,
    group_mask: cute.Tensor,
    model_support: cute.Tensor,
    row_exp: cute.Tensor,
    D: cutlass.Constexpr,
    stream,
    REP: cutlass.Constexpr = 1,
):
    _norm01_vec(
        dx0,
        dxn0,
        x0,
        node,
        gin,
        gn,
        am,
        out,
        eps,
        acc_pos,
        acc_vir,
        tile_live,
        group_mask,
        model_support,
        row_exp,
        D,
        REP,
    ).launch(grid=(x0.shape[0], 1, 1), block=(D // (4 * REP), 1, 1), stream=stream)


@cute.jit
def norm2_vec(
    ddn: cute.Tensor,
    p2: cute.Tensor,
    gain: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    in_row_exp: cute.Tensor,
    in_col_exp: cute.Tensor,
    row_exp: cute.Tensor,
    D: cutlass.Constexpr,
    stream,
    REP: cutlass.Constexpr = 1,
):
    _norm2_vec(ddn, p2, gain, am, out, eps, in_row_exp, in_col_exp, row_exp, D, REP).launch(
        grid=(p2.shape[0], 1, 1), block=(D // (4 * REP), 1, 1), stream=stream, use_pdl=True
    )


@cute.kernel
def _norm01_vec_flagdefer(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    node: cute.Tensor,
    gin: cute.Tensor,
    gn: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    tile_live: cute.Tensor,
    group_mask: cute.Tensor,
    model_support: cute.Tensor,
    row_exp: cute.Tensor,
    D: cutlass.Constexpr,
    REP: cutlass.Constexpr = 1,
):
    """B0 (layer-0 input norm) + B1 (node norm) backward -> dnp planes."""
    NT = D // (4 * REP)
    NW = NT // 32
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    M = x0.shape[0]
    fa = cute.make_rmem_tensor((2,), Int32)
    f0 = cute.make_rmem_tensor((2,), Float32)
    f1 = cute.make_rmem_tensor((2,), Float32)
    fa.fill(Int32(0))
    f0.fill(Float32(0.0))
    f1.fill(Float32(0.0))
    if row % 64 == 0:
        if tid < 32:
            for half in cutlass.range_constexpr(2):
                rr = row + tid + half * 32
                if rr < M:
                    fa[half] = am[rr]
                    f0[half] = group_mask[rr, 0]
                    f1[half] = group_mask[rr, 1]
    linear = row * NT + tid
    stride = M * NT
    for index in cutlass.range(linear, cute.size(acc_pos), stride):
        (acc_pos.iterator + Int64(index)).store(Float64(0.0))
    for index in cutlass.range(linear, cute.size(acc_vir), stride):
        (acc_vir.iterator + Int64(index)).store(Float64(0.0))
    res = cute.make_rmem_tensor((4 * REP,), Float32)
    res.fill(Float32(0.0))
    exponent = Int32(0)
    if am[row] != 0:
        smem = SmemAllocator()
        part0 = smem.allocate_tensor(Float32, cute.make_layout((NW, 2), stride=(2, 1)))
        part1 = smem.allocate_tensor(Float32, cute.make_layout((NW, 2), stride=(2, 1)))
        x = cute.make_rmem_tensor((4 * REP,), Float32)
        c = cute.make_rmem_tensor((4 * REP,), Float32)
        d0 = cute.make_rmem_tensor((4 * REP,), Float32)
        z = cute.make_rmem_tensor((4 * REP,), Float32)
        gg = cute.make_rmem_tensor((4 * REP,), Float32)
        for r in cutlass.range_constexpr(REP):
            xr = _load4(x0[row, None], tid + r * NT)
            cr = _load4(dxn0[row, None], tid + r * NT)
            dr = _load4(dx0[row, None], tid + r * NT)
            zr = _load4(node[row, None], tid + r * NT)
            gir = _load4(gin, tid + r * NT)
            ggr = _load4(gn, tid + r * NT)
            for i in cutlass.range_constexpr(4):
                x[r * 4 + i] = xr[i]
                c[r * 4 + i] = gir[i] * cr[i]
                d0[r * 4 + i] = dr[i]
                z[r * 4 + i] = zr[i]
                gg[r * 4 + i] = ggr[i]
        sx = Float32(0.0)
        sxc = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            sx = cute.fma(x[i], x[i], sx)
            sxc = cute.fma(x[i], c[i], sxc)
        tx, tc = _cta_sum2(sx, sxc, part0, tid, NW)
        rx = cute.rsqrt(tx / Float32(D) + eps)
        xc = tc / Float32(D)
        sn = Float32(0.0)
        snc = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            dd = d0[i] + rx * (c[i] - x[i] * rx * rx * xc)
            zz = z[i]
            s = _sigmoid(zz)
            v = zz * s
            g2 = gg[i] * dd
            x[i] = v
            c[i] = g2
            d0[i] = s * (Float32(1.0) + zz * (Float32(1.0) - s))
            sn = cute.fma(v, v, sn)
            snc = cute.fma(v, g2, snc)
        tn, tnc = _cta_sum2(sn, snc, part1, tid, NW)
        rn = cute.rsqrt(tn / Float32(D) + eps)
        nc = tnc / Float32(D)
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(4 * REP):
            res[i] = rn * (c[i] - x[i] * rn * rn * nc) * d0[i]
            amax = cute.max(amax, cute.abs(res[i]))
        part2 = smem.allocate_tensor(Float32, cute.make_layout(NW))
        exponent = _scale_exponent(_cta_max(amax, part2, tid, NW))
    for r in cutlass.range_constexpr(REP):
        piece = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            piece[i] = res[r * 4 + i]
        _store_planes4_f16(out, row, tid + r * NT, piece, exponent)
    if tid == 0:
        row_exp[row] = exponent
    if row % 64 == 0:
        if tid < 32:
            live = Boolean(False)
            live0 = Boolean(False)
            live1 = Boolean(False)
            for half in cutlass.range_constexpr(2):
                atom = fa[half] != 0
                live = live | atom
                live0 = live0 | (atom & (f0[half] != Float32(0.0)))
                live1 = live1 | (atom & (f1[half] != Float32(0.0)))
            any_live = cute.arch.vote_any_sync(live)
            any0 = cute.arch.vote_any_sync(live0)
            any1 = cute.arch.vote_any_sync(live1)
            if tid == 0:
                support = model_support[0]
                flags = Int32(any_live)
                flags = flags | ((Int32(any0) * (support & 3)) << 1)
                flags = flags | ((Int32(any1) * (support & 12)) << 1)
                tile_live[row // 64] = flags
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def norm01_vec_flagdefer(
    dx0: cute.Tensor,
    dxn0: cute.Tensor,
    x0: cute.Tensor,
    node: cute.Tensor,
    gin: cute.Tensor,
    gn: cute.Tensor,
    am: cute.Tensor,
    out: cute.Tensor,
    eps: Float32,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    tile_live: cute.Tensor,
    group_mask: cute.Tensor,
    model_support: cute.Tensor,
    row_exp: cute.Tensor,
    D: cutlass.Constexpr,
    stream,
    REP: cutlass.Constexpr = 1,
):
    _norm01_vec_flagdefer(
        dx0,
        dxn0,
        x0,
        node,
        gin,
        gn,
        am,
        out,
        eps,
        acc_pos,
        acc_vir,
        tile_live,
        group_mask,
        model_support,
        row_exp,
        D,
        REP,
    ).launch(grid=(x0.shape[0], 1, 1), block=(D // (4 * REP), 1, 1), stream=stream)
