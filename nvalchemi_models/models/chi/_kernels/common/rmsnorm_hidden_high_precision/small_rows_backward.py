# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Outer backward (entry 3) of the hidden RMSNorm as ONE launch, CuTe DSL: no zero kernel, no atomics.
#
# dgo[j] = sum_m dyo[m, j] xh[m, j] = sum_m dyo[m, j] x[m, j] rstd_in[m] needs no row statistic beyond the saved rstd
# (contract: rstd_in = fp32 of the exact 1 / sqrt(mean(x^2) + eps)), so the column sums are taken by their own CTAs of
# the same grid, independent of the row CTAs:
#   * CTAs 0 .. NC - 1 (column CTAs): CTA j owns the CW columns [j CW, (j + 1) CW). Thread (p, c) takes the float4
#     column chunk c of the rows p, p + P, ... (UNR rows' loads in flight per step), accumulates dyo x rstd_in in fp32;
#     the P row-phase partials are then summed in smem in a fixed order and the CTA writes its dgo columns.
#   * CTAs NC .. (row CTAs): one tile of RPC rows each, TPR = 32 WPR threads per row (VEC-wide vectors, NV per thread):
#     the row sums sum x^2 and sum (g dyo) x in one pass (warp butterflies, then for WPR > 1 an smem exchange behind
#     the CTA's named barrier), dxo = r (g dyo - xh c) with r recomputed from x.
# Every CTA takes one branch as a whole (the branch is CTA-uniform); each branch syncs on its own named barrier.
import cutlass
import cutlass.cute as cute
import row_helpers as rh
from arch_gate import NO_CLUSTER, NO_PDL, gdc_launch_dependents, gdc_wait  # noqa: F401
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor


def _ldh(src, dst, VEC):
    """Global row fragment -> registers with L2 evict-first; each force row is read once."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=32 * VEC)
    cute.copy(atom, src, dst, cache_policy=Int64(rh._EVICT_FIRST))


@cute.kernel
def _small_rows_kernel(
    mX: cute.Tensor,  # (M, D) fp32
    mG: cute.Tensor,  # (D,)
    mDY: cute.Tensor,  # (M, D) dyo
    mR: cute.Tensor,  # (M,) rstd_in
    mO: cute.Tensor,  # (M, D) dxo
    mDg: cute.Tensor,  # (D,) dgo
    M: Int32,
    eps: Float32,
    NC: Int32,
    D: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    WPR: cutlass.Constexpr,
    RPC: cutlass.Constexpr,
    CW: cutlass.Constexpr,
    UNR: cutlass.Constexpr,
    USE_RIN: cutlass.Constexpr,
    PDL_WAIT: cutlass.Constexpr,
    TRIGGER: cutlass.Constexpr,
):
    # PDL (rule 11c): reads only the caller's inputs and writes only dxo / dgo, which no other kernel of the call
    # touches; as a programmatic dependent it waits for its predecessor before it completes.
    if const_expr(TRIGGER):
        gdc_launch_dependents()
    NTHR = 32 * WPR * RPC
    TPR = 32 * WPR
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    inv_d = Float32(1.0 / D)

    smem = cutlass.utils.SmemAllocator()
    sCol = None
    NCH = 1
    P = 1
    if const_expr(CW > 0):
        NCH = CW // 4  # float4 chunks per column CTA
        P = NTHR // NCH  # row phases per column CTA
        sCol = smem.allocate_tensor(Float32, cute.make_layout((CW, P)), byte_alignment=16)
    sRed = None
    if const_expr(WPR > 1):
        sRed = smem.allocate_tensor(
            Float32, cute.make_layout((1 if USE_RIN else 2, WPR, RPC)), byte_alignment=16
        )

    if const_expr(CW > 0):
        if bidx < NC:
            # ---- column CTA
            c = tidx % NCH
            p = tidx // NCH
            coff = Int64(bidx * CW + c * 4)
            acc = cute.make_rmem_tensor((4,), Float32)
            acc.fill(0.0)
            xa = mX.iterator.toint()
            da = mDY.iterator.toint()
            for base in cutlass.range(p, M, P * UNR, unroll=1):
                xs = []
                ds = []
                ws = []
                for u in cutlass.range_constexpr(UNR):
                    # rows past M (the last step's tail) stay zero: predicated loads, issued back to back
                    fx = cute.make_rmem_tensor((4,), Float32)
                    fd = cute.make_rmem_tensor((4,), Float32)
                    fx.fill(0.0)
                    fd.fill(0.0)
                    wv = Float32(0.0)
                    m = base + u * P
                    if m < M:
                        cute.autovec_copy(rh._gview(xa, Int64(m) * Int64(D) + coff, 4, 16), fx)
                        cute.autovec_copy(rh._gview(da, Int64(m) * Int64(D) + coff, 4, 16), fd)
                        wv = mR[m]
                    xs.append(fx)
                    ds.append(fd)
                    ws.append(wv)
                for u in cutlass.range_constexpr(UNR):
                    for j in cutlass.range_constexpr(4):
                        acc[j] = acc[j] + ds[u][j] * (xs[u][j] * ws[u])
            cute.autovec_copy(acc, cute.local_tile(sCol[None, p], (4,), (c,)))
            cute.arch.barrier(barrier_id=2, number_of_threads=NTHR)
            if tidx < NCH:
                tot = cute.make_rmem_tensor((4,), Float32)
                tmp = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.local_tile(sCol[None, 0], (4,), (tidx,)), tot)
                for q in cutlass.range_constexpr(1, P):
                    cute.autovec_copy(cute.local_tile(sCol[None, q], (4,), (tidx,)), tmp)
                    for j in cutlass.range_constexpr(4):
                        tot[j] = tot[j] + tmp[j]
                cute.autovec_copy(tot, cute.local_tile(mDg, (4,), (bidx * NCH + tidx,)))
        else:
            # ---- row CTA: rows (bidx - NC) * RPC + rg
            rg = tidx // TPR
            t = tidx - rg * TPR
            wr = t // 32
            row = (bidx - NC) * RPC + rg
            lrow = cutlass.min(row, M - 1)
            roff = Int64(lrow) * Int64(D)
            rin = Float32(0.0)
            if const_expr(USE_RIN):
                if lane == 0:
                    rin = mR[lrow]
                rin = cute.arch.shuffle_sync(rin, 0)
            cols = [(v * TPR + t) * VEC for v in range(NV)]
            fx = []
            fd = []
            gv = []
            for v in cutlass.range_constexpr(NV):
                a = cute.make_rmem_tensor((VEC,), Float32)
                b = cute.make_rmem_tensor((VEC,), Float32)
                gg = cute.make_rmem_tensor((VEC,), Float32)
                cute.autovec_copy(
                    rh._gview(mX.iterator.toint(), roff + Int64(cols[v]), VEC, 4 * VEC), a
                )
                cute.autovec_copy(
                    rh._gview(mDY.iterator.toint(), roff + Int64(cols[v]), VEC, 4 * VEC), b
                )
                cute.autovec_copy(rh._gview(mG.iterator.toint(), Int64(cols[v]), VEC, 4 * VEC), gg)
                fx.append(a)
                fd.append(b)
                gv.append(gg)
            s0 = Float32(0.0)
            s1 = Float32(0.0)
            for v in cutlass.range_constexpr(NV):
                for j in cutlass.range_constexpr(VEC):
                    xv = fx[v][j]
                    if const_expr(not USE_RIN):
                        s0 = s0 + xv * xv
                    s1 = s1 + (gv[v][j] * fd[v][j]) * xv
            if const_expr(USE_RIN):
                s1 = rh._bfly([s1], 32)[0]
            else:
                sv = rh._bfly([s0, s1], 32)
                s0, s1 = sv[0], sv[1]
            if const_expr(WPR > 1):
                if lane == 0:
                    if const_expr(USE_RIN):
                        sRed[0, wr, rg] = s1
                    else:
                        sRed[0, wr, rg] = s0
                        sRed[1, wr, rg] = s1
                cute.arch.barrier(barrier_id=1, number_of_threads=NTHR)
                if const_expr(USE_RIN):
                    s1 = sRed[0, 0, rg]
                    for w in cutlass.range_constexpr(1, WPR):
                        s1 = s1 + sRed[0, w, rg]
                else:
                    s0 = sRed[0, 0, rg]
                    s1 = sRed[1, 0, rg]
                    for w in cutlass.range_constexpr(1, WPR):
                        s0 = s0 + sRed[0, w, rg]
                        s1 = s1 + sRed[1, w, rg]
            if const_expr(USE_RIN):
                r = rin
            else:
                ms = s0 * inv_d + eps
                r = cute.math.rsqrt(ms)
                r = r + Float32(0.5) * r * (Float32(1.0) - ms * r * r)
            cc = r * (s1 * inv_d)
            if row < M:
                for v in cutlass.range_constexpr(NV):
                    o = cute.make_rmem_tensor((VEC,), Float32)
                    for j in cutlass.range_constexpr(VEC):
                        o[j] = r * (gv[v][j] * fd[v][j] - (fx[v][j] * r) * cc)
                    rh._st(o, mO.iterator.toint(), Int64(row) * Int64(D) + Int64(cols[v]), VEC)
    else:
        # ---- row CTA: rows (bidx - NC) * RPC + rg
        rg = tidx // TPR
        t = tidx - rg * TPR
        wr = t // 32
        row = bidx * RPC + rg
        lrow = cutlass.min(row, M - 1)
        roff = Int64(lrow) * Int64(D)
        rin = Float32(0.0)
        if const_expr(USE_RIN):
            if lane == 0:
                rin = mR[lrow]
            rin = cute.arch.shuffle_sync(rin, 0)
        cols = [(v * TPR + t) * VEC for v in range(NV)]
        fx = []
        fd = []
        gv = []
        for v in cutlass.range_constexpr(NV):
            a = cute.make_rmem_tensor((VEC,), Float32)
            b = cute.make_rmem_tensor((VEC,), Float32)
            gg = cute.make_rmem_tensor((VEC,), Float32)
            _ldh(rh._gview(mX.iterator.toint(), roff + Int64(cols[v]), VEC, 4 * VEC), a, VEC)
            _ldh(rh._gview(mDY.iterator.toint(), roff + Int64(cols[v]), VEC, 4 * VEC), b, VEC)
            cute.autovec_copy(rh._gview(mG.iterator.toint(), Int64(cols[v]), VEC, 4 * VEC), gg)
            fx.append(a)
            fd.append(b)
            gv.append(gg)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        for v in cutlass.range_constexpr(NV):
            for j in cutlass.range_constexpr(VEC):
                xv = fx[v][j]
                if const_expr(not USE_RIN):
                    s0 = s0 + xv * xv
                s1 = s1 + (gv[v][j] * fd[v][j]) * xv
        if const_expr(USE_RIN):
            s1 = rh._bfly([s1], 32)[0]
        else:
            sv = rh._bfly([s0, s1], 32)
            s0, s1 = sv[0], sv[1]
        if const_expr(WPR > 1):
            if lane == 0:
                if const_expr(USE_RIN):
                    sRed[0, wr, rg] = s1
                else:
                    sRed[0, wr, rg] = s0
                    sRed[1, wr, rg] = s1
            cute.arch.barrier(barrier_id=1, number_of_threads=NTHR)
            if const_expr(USE_RIN):
                s1 = sRed[0, 0, rg]
                for w in cutlass.range_constexpr(1, WPR):
                    s1 = s1 + sRed[0, w, rg]
            else:
                s0 = sRed[0, 0, rg]
                s1 = sRed[1, 0, rg]
                for w in cutlass.range_constexpr(1, WPR):
                    s0 = s0 + sRed[0, w, rg]
                    s1 = s1 + sRed[1, w, rg]
        if const_expr(USE_RIN):
            r = rin
        else:
            ms = s0 * inv_d + eps
            r = cute.math.rsqrt(ms)
            r = r + Float32(0.5) * r * (Float32(1.0) - ms * r * r)
        cc = r * (s1 * inv_d)
        if row < M:
            for v in cutlass.range_constexpr(NV):
                o = cute.make_rmem_tensor((VEC,), Float32)
                for j in cutlass.range_constexpr(VEC):
                    o[j] = r * (gv[v][j] * fd[v][j] - (fx[v][j] * r) * cc)
                rh._st(o, mO.iterator.toint(), Int64(row) * Int64(D) + Int64(cols[v]), VEC)
    if const_expr(PDL_WAIT):
        gdc_wait()  # completes only after its predecessor


# (D, entry) -> [(M max, (vmax, CW, UNR, VEC, NTHR))]: vmax fp32 per row-CTA thread per row tensor, CW columns per
# column CTA (0: no column CTAs -- entry 2), UNR rows' loads in flight per column thread, VEC-wide row vectors, CTA size
_TABLE = {
    (2048, 3): [(128, (8, 64, 4, 8, 256)), (2048, (16, 32, 8, 8, 256))],
    (768, 3): [(128, (4, 32, 4, 4, 192)), (512, (24, 16, 8, 8, 128)), (2048, (24, 16, 16, 8, 256))],
    (2048, 2): [(8192, (8, 0, 1, 8, 256))],
    (768, 2): [(128, (8, 0, 1, 8, 192)), (512, (4, 0, 1, 4, 192)), (8192, (8, 0, 1, 8, 96))],
}


def _cfg(D, M, ent):
    """(VEC, NV, WPR, RPC, CW, UNR, NTHR) or None: the table's config for (D, entry) and M; otherwise (entry 3 only)
    32-byte vectors, the fewest warps per row with <= 24 fp32 per thread per row tensor, 256-thread CTAs, CW = 16 / 8
    columns per column CTA."""
    sel = None
    for mmax, c in _TABLE.get((D, ent), []):
        if M <= mmax:
            sel = c
            break
    if sel is None:
        if ent != 3:
            return None
        sel = (24, 16 if M <= 512 else 8, 4 if M <= 512 else 8, 8, 256)
    vmax, CW, UNR, vec, nthr = sel
    VEC = vec if (D // vec) % 32 == 0 else 4
    q = D // (32 * VEC)
    WPR = None
    for w in range(1, q + 1):
        if q % w == 0 and (q // w) * VEC <= vmax:
            WPR = w
            break
    if WPR is None or nthr % (32 * WPR) or (CW and (D % CW or nthr % (CW // 4))):
        return None
    return VEC, q // WPR, WPR, nthr // (32 * WPR), CW, UNR, nthr


def supported(D, M, ent=3):
    return D % 128 == 0 and _cfg(D, M, ent) is not None


_cache = {}


def _small_rows_fn(D, M, ent, pdl, trigger):
    VEC, NV, WPR, RPC, CW, UNR, nthr = _cfg(D, M, ent)
    use_rin = (ent == 2 and D in (768, 2048) and M <= 512) or (
        ent == 3 and D == 2048 and 128 <= M <= 512
    )
    key = (D, VEC, NV, WPR, RPC, CW, UNR, use_rin, pdl, trigger)
    fn = _cache.get(key)
    if fn is None:
        red = 1 if use_rin else 2
        smem = (
            (CW * (nthr // (CW // 4)) * 4 if CW else 0)
            + (red * WPR * RPC * 4 if WPR > 1 else 0)
            + 128
        )

        @cute.jit
        def host(mX, mG, mDY, mR, mO, mDg, M: Int32, eps: Float32, NC: Int32, grid: Int32, stream):
            _small_rows_kernel(
                mX,
                mG,
                mDY,
                mR,
                mO,
                mDg,
                M,
                eps,
                NC,
                D,
                VEC,
                NV,
                WPR,
                RPC,
                CW,
                UNR,
                use_rin,
                pdl,
                trigger,
            ).launch(
                grid=[grid, 1, 1],
                block=[nthr, 1, 1],
                smem=smem,
                stream=stream,
                use_pdl=(pdl and not NO_PDL),
            )

        m = cute.sym_int()

        def rows():
            return make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=32)

        def vec():
            return make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=32)

        fn = cute.compile(
            host, rows(), vec(), rows(), make_fake_tensor(Float32, (m,), stride=(1,), assumed_align=4), rows(),
            vec(), Int32(1), Float32(1e-6), Int32(1), Int32(1), make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _cache[key] = fn
    return fn, RPC, CW


def launch(x, g, dyo, rstd_in, dxo, dgo, eps, first, last):
    """Entry 3 in one launch (a plain launch when first of run(), else a programmatic dependent)."""
    M, D = x.shape
    fn, RPC, CW = _small_rows_fn(D, M, 3, not first, not last)
    NC = D // CW
    fn(x, g, dyo, rstd_in, dxo, dgo, M, eps, NC, NC + (M + RPC - 1) // RPC)


def launch_force(x, g, dy, rstd_in, dx, eps, first, last):
    """Entry 2 on the row CTAs alone (dx = r (g dy - xh c)); the column-role arguments (rstd_in, g in dgo's place)
    are never touched by a grid without column CTAs."""
    M, D = x.shape
    fn, RPC, _ = _small_rows_fn(D, M, 2, not first, not last)
    fn(x, g, dy, rstd_in, dx, g, M, eps, 0, (M + RPC - 1) // RPC)
