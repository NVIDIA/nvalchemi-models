# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# fp32 hidden RMSNorm, hidden kind (x (M, D) fp32), CuTe DSL.
#
#   r = rsqrt(mean(x^2) + eps), xh = x r, u = g dy
#   1 fwd        y = g xh, rstd = r
#   2 bwd_force  dx  = r (u - xh c),                    c = mean(u xh)
#   3 bwd_outer  dxo = r (uo - xh co),  dgo = sum_rows dyo xh
#
# One persistent row kernel per entry: TPR = 32 * WPR threads own one row (each thread VEC-wide vectors, NV of them:
# columns (v * TPR + t) * VEC), RPC rows per CTA step, the CTA strides over row tiles. The row sums (sum x^2 and the
# dot products) are taken in ONE pass over the register-resident row: warp butterflies, then (WPR > 1) a
# double-buffered smem exchange behind one CTA barrier per step (same thread set every step: the trip count depends
# only on the CTA index). r is recomputed from x. Only entry 2 (bwd_force) is launched from this file.
import cutlass
import cutlass.cute as cute
import torch
from arch_gate import NO_CLUSTER, NO_PDL  # noqa: F401
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

_GMEM = cute.AddressSpace.gmem
_THREADS = 256  # persistent row kernel (below _ROW_ONESHOT_M): CTA size
_ROW_ONESHOT_M = (
    2048  # entries 1 / 2 from this M: one row tile per CTA (no persistence / prefetch), small CTAs,
)
#                         no register cap (below it: persistent 256-thread CTAs with the next tile prefetched)
_ROW_THREADS = 128  # entries 1 / 2: CTA size
_ROW_VMAX = (
    24  # entries 1 / 2: fp32 per thread per row tensor (D = 768: a warp per row, no barrier)
)
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000


def _gview(addr, elem_off, n, align):
    """(n,) fp32 global tensor at byte address addr + 4 * elem_off, with an asserted alignment."""
    p = cute.make_ptr(Float32, addr + elem_off * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bfly(vals, width):
    o = width // 2
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


def _st(o, addr, elem_off, VEC):
    """Store the (VEC,) fp32 fragment o at byte address addr + 4 * elem_off (VEC * 4-byte aligned), streaming."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=32 * VEC)
    cute.copy(atom, o, _gview(addr, elem_off, VEC, 4 * VEC), cache_policy=Int64(_EVICT_LAST))


def _frag(NT, NV, VEC):
    return [[cute.make_rmem_tensor((VEC,), Float32) for v in range(NV)] for k in range(NT)]


def _load(fr, tile, RPC, rg, M, D, NT, NV, VEC, addrs, cols):
    """The NT row tensors of this thread's row of ``tile`` (row clamped to M - 1: loads in bounds, stores predicated)."""
    lrow = cutlass.min(tile * RPC + rg, M - 1)
    roff = Int64(lrow) * Int64(D)
    for k in range(NT):
        for v in range(NV):
            atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=32 * VEC)
            cute.copy(
                atom,
                _gview(addrs[k], roff + Int64(cols[v]), VEC, 4 * VEC),
                fr[k][v],
                cache_policy=Int64(_EVICT_FIRST),
            )


# ---------------------------------------------------------------------------------------------------------- row kernel
@cute.kernel
def _row_kernel(
    mX: cute.Tensor,  # (M, D) fp32
    mG: cute.Tensor,  # (D,)
    mDY: cute.Tensor,  # (M, D) cotangent dy
    mA: cute.Tensor,  # (M, D) ddx (unused: part of the shared host signature)
    mDDG: cute.Tensor,  # (D,) ddg (unused)
    mO1: cute.Tensor,  # (M, D) dx
    mO2: cute.Tensor,  # (M, D) (unused)
    mRstd: cute.Tensor,  # (M,) (unused)
    mDg: cute.Tensor,  # (D,) (unused)
    M: Int32,
    eps: Float32,
    ntiles: Int32,
    D: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    WPR: cutlass.Constexpr,
    RPC: cutlass.Constexpr,
    PIPE: cutlass.Constexpr,
):
    TPR = 32 * WPR
    AL = 4 * VEC
    NT = 2  # row tensors read: x, dy
    NK = 2  # row sums: x.x, u.x
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    rg = tidx // TPR
    t = tidx - rg * TPR
    wr = t // 32
    lane = tidx % 32
    inv_d = Float32(1.0 / D)
    cols = [(v * TPR + t) * VEC for v in range(NV)]
    addrs = [mX.iterator.toint(), mDY.iterator.toint(), mA.iterator.toint()]

    smem = cutlass.utils.SmemAllocator()
    sRed = None
    if const_expr(WPR > 1):
        sRed = smem.allocate_tensor(
            Float32,
            cute.make_layout((NK, WPR, RPC, 2), stride=(1, NK, NK * WPR, NK * WPR * RPC)),
            byte_alignment=16,
        )

    # per-column vectors, register resident for the whole CTA
    gv = []
    for v in cutlass.range_constexpr(NV):
        f = cute.make_rmem_tensor((VEC,), Float32)
        cute.autovec_copy(_gview(mG.iterator.toint(), Int64(cols[v]), VEC, AL), f)
        gv.append(f)
    fa = _frag(NT, NV, VEC)
    fb = _frag(NT, NV, VEC) if const_expr(PIPE) else None
    if const_expr(PIPE):
        if bidx < ntiles:
            _load(fa, bidx, RPC, rg, M, D, NT, NV, VEC, addrs, cols)

    it = Int32(0)
    for tile in cutlass.range(bidx, ntiles, gdim):
        if const_expr(not PIPE):
            _load(fa, tile, RPC, rg, M, D, NT, NV, VEC, addrs, cols)
        li = tile * RPC + rg
        row = li
        roff = Int64(row) * Int64(D)
        fx = fa[0]
        # ---- one pass: the row sums
        s = [Float32(0.0) for k in range(NK)]
        for v in cutlass.range_constexpr(NV):
            for j in cutlass.range_constexpr(VEC):
                xv = fx[v][j]
                s[0] = s[0] + xv * xv
                uv = gv[v][j] * fa[1][v][j]
                s[1] = s[1] + uv * xv
        s = _bfly(s, 32)
        if const_expr(PIPE):
            # next tile's loads go out before the barrier / the epilogue (CTA-uniform condition, no barrier inside)
            if tile + gdim < ntiles:
                _load(fb, tile + gdim, RPC, rg, M, D, NT, NV, VEC, addrs, cols)
        if const_expr(WPR > 1):
            buf = it % 2
            if lane == 0:
                for k in cutlass.range_constexpr(NK):
                    sRed[k, wr, rg, buf] = s[k]
            cute.arch.sync_threads()
            it = it + 1
            for k in cutlass.range_constexpr(NK):
                tot = sRed[k, 0, rg, buf]
                for w in cutlass.range_constexpr(1, WPR):
                    tot = tot + sRed[k, w, rg, buf]
                s[k] = tot
        # ---- row statistics
        ms = s[0] * inv_d + eps
        r = cute.math.rsqrt(ms)
        # one Newton step: r (1 + (1 - ms r^2) / 2)
        r = r + Float32(0.5) * r * (Float32(1.0) - ms * r * r)
        if li < M:
            c = r * (s[1] * inv_d)
            for v in cutlass.range_constexpr(NV):
                o = cute.make_rmem_tensor((VEC,), Float32)
                for j in cutlass.range_constexpr(VEC):
                    xh = fx[v][j] * r
                    dyv = fa[1][v][j]
                    o[j] = r * (gv[v][j] * dyv - xh * c)
                _st(o, mO1.iterator.toint(), roff + Int64(cols[v]), VEC)
        if const_expr(PIPE):
            for k in cutlass.range_constexpr(NT):
                for v in cutlass.range_constexpr(NV):
                    for j in cutlass.range_constexpr(VEC):
                        fa[k][v][j] = fb[k][v][j]


# ---------------------------------------------------------------------------------------------------------- host side
def _config(D: int, oneshot: bool = False):
    """(VEC, NV, WPR, RPC): 256-bit vectors where a warp's columns stay 32-byte aligned, the fewest warps per row
    with at most 16 (one-shot: _ROW_VMAX) fp32 per thread per row tensor, RPC rows per CTA step."""
    VEC = 8 if (D // 8) % 32 == 0 else 4
    q = D // (32 * VEC)
    vmax = _ROW_VMAX if oneshot else 16
    WPR = q
    for w in range(1, q + 1):
        if q % w == 0 and (q // w) * VEC <= vmax:
            WPR = w
            break
    NV = q // WPR
    RPC = max(1, (_ROW_THREADS if oneshot else _THREADS) // (32 * WPR))
    return VEC, NV, WPR, RPC


def _plan(D: int, oneshot: bool = False):
    """(VEC, NV, WPR, RPC, threads, resident CTAs per SM, prefetch, smem bytes) of the row kernel. The register budget
    (65536 / (CTAs x threads)) is kept above an estimate of the live row data with a generous margin: a local-memory
    spill costs far more than a resident CTA buys."""
    VEC, NV, WPR, RPC = _config(D, oneshot)
    NT = 2
    NK = 2
    vals = NV * VEC
    pipe = not oneshot
    regs = NT * vals * (2 if pipe else 1) + vals
    regs += 32
    nthr = 32 * WPR * RPC
    ctas = max(1, min(65536 // (regs * nthr), 2048 // nthr))
    if oneshot:
        ctas = 0  # one row tile per CTA and no register cap: the block scheduler keeps the SMs full
    smem = (NK * WPR * RPC * 2 * 4 if WPR > 1 else 0) + 128
    return VEC, NV, WPR, RPC, nthr, ctas, pipe, smem


_cache = {}
_nsm = {}


def _num_sms(dev):
    n = _nsm.get(dev)
    if n is None:
        n = _nsm[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


def _row_fn(D, oneshot):
    key = ("row", D, oneshot)
    fn = _cache.get(key)
    if fn is None:
        VEC, NV, WPR, RPC, nthr, minb, pipe, smem = _plan(D, oneshot)

        @cute.jit
        def host(
            mX,
            mG,
            mDY,
            mA,
            mDDG,
            mO1,
            mO2,
            mRstd,
            mDg,
            M: Int32,
            eps: Float32,
            ntiles: Int32,
            grid: Int32,
            stream,
        ):
            _row_kernel(
                mX,
                mG,
                mDY,
                mA,
                mDDG,
                mO1,
                mO2,
                mRstd,
                mDg,
                M,
                eps,
                ntiles,
                D,
                VEC,
                NV,
                WPR,
                RPC,
                pipe,
            ).launch(
                grid=[grid, 1, 1],
                block=[nthr, 1, 1],
                smem=smem,
                stream=stream,
                use_pdl=False,
                min_blocks_per_mp=minb,
            )

        m = cute.sym_int()

        def rows():
            return make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=32)

        def vec():
            return make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=32)

        fn = cute.compile(
            host, rows(), vec(), rows(), rows(), vec(), rows(), rows(),
            make_fake_tensor(Float32, (m,), stride=(1,), assumed_align=4), vec(),
            Int32(1), Float32(1e-6), Int32(1), Int32(1), make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _cache[key] = fn
    return fn


def _launch(x, g, cot, ddx, ddg, o1, o2, rstd, dg, eps):
    """Entry 2's kernel: a plain launch (the only kernel of run(): no PDL), L2 policies on."""
    M, D = x.shape
    oneshot = M >= _ROW_ONESHOT_M
    VEC, NV, WPR, RPC, nthr, ctas, pipe, smem = _plan(D, oneshot)
    ntiles = (M + RPC - 1) // RPC
    grid = min(ntiles, _num_sms(x.device) * ctas) if ctas else ntiles
    fn = _row_fn(D, oneshot)
    fn(x, g, cot, ddx, ddg, o1, o2, rstd, dg, M, eps, ntiles, grid)


def run(
    x,
    g,
    dy,
    dyo,
    ddx,
    ddg,
    rstd_in,
    gen_code,
    eps,
    entry,
    has_ddg,
    y,
    rstd,
    dx,
    dxo,
    dgo,
    d_dy,
    dx2,
    dg2,
):
    """Destination passing: writes the outputs of ``entry`` 2 (bwd_force) only. ``rstd_in`` is not read (r is
    recomputed from x)."""
    e = int(entry)
    if e != 2:
        raise ValueError(f"entry {e} is not in the contract (only 2, bwd_force)")
    eps = float(eps)
    M = x.shape[0]
    if M == 0:
        return
    _launch(x, g, dy, x, g, dx, dx, rstd_in, g, eps)
