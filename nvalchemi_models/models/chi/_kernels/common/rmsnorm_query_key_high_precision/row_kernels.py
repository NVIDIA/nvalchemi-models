# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Twice-differentiable per-head RMSNorm (head kind), CuTe DSL, fp32 throughout.
#
#   row s = (m, h) of DH elements: x[m, h, c] at x_base + m RS + h HS + c (the fused-QKV view), one gain g (DH,)
#   r = rsqrt(mean(x^2) + eps), xh = x r, u = g dy
#   1 fwd        y = g xh, rstd = r
#   2 bwd_force  dx  = r (u - xh c),            c = mean(u xh)
#   3 bwd_outer  dxo = r (uo - xh co), dgo = sum_rows dyo xh
#   4 dbl        d_dy = r g (a - A xh) [+ ddg xh], dx2 = r^2 ((3 A c - B) xh - c a - A u) [+ r (w - W xh)],
#                dg2 = sum_rows r dy (a - A xh)         (a = ddx, A = mean(a xh), B = mean(u a), w = ddg dy, W = mean(w xh))
#
# One row kernel per entry. LPR = DH / 8 lanes own one head row, each lane 8 consecutive columns (one 32-byte vector when 32-byte aligned, two 16-byte vectors otherwise); K row groups per warp
# iteration (K by row-count class: 1-2 for the latency-bound small sizes, 2-4 for the bandwidth-bound large ones); the
# row sums are lane-group butterflies; fp32 opmath; entries 2-4 read rstd_in.
# Only the forward and the force-leg backward (entries 1 / 2) are routed here (the gain gradient entry 3 is
# gain_gradient_kernels, entry 4 the op rmsnorm_double_backward_high_precision); run() refuses every other entry, and
# every call is one plain launch that never triggers.
import cutlass
import cutlass.cute as cute
import l2_policy as L2
from arch_gate import NO_CLUSTER, NO_PDL  # noqa: F401
from cutlass import BFloat16, Float32, Int32, Int64, const_expr  # noqa: F401
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

_GMEM = cute.AddressSpace.gmem
_CLX = 2  # launches use clusters of _CLX CTAs (grids padded): faster CTA dispatch; padding CTAs store nothing
_RECOMP_FORCE = True


def _fv(addr, eoff, n, align):
    """(n,) fp32 global view at byte address addr + 4 * eoff."""
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bv(addr, eoff, n, align):
    """(n,) bf16 global view at byte address addr + 2 * eoff."""
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bfly(vals, width):
    o = width // 2
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


@cute.jit
def _ld8f(f: cute.Tensor, addr: Int64, eoff: Int64, a32: cutlass.Constexpr):
    """f (8,) fp32 <- 8 fp32 at element offset eoff (32-byte aligned: one vector; else two 16-byte vectors)."""
    if const_expr(a32):
        cute.autovec_copy(_fv(addr, eoff, 8, 32), f)
    else:
        cute.autovec_copy(_fv(addr, eoff, 4, 16), cute.local_tile(f, (4,), (0,)))
        cute.autovec_copy(_fv(addr, eoff + 4, 4, 16), cute.local_tile(f, (4,), (1,)))


@cute.jit
def _st8f(f: cute.Tensor, addr: Int64, eoff: Int64, a32: cutlass.Constexpr):
    if const_expr(a32):
        cute.autovec_copy(f, _fv(addr, eoff, 8, 32))
    else:
        cute.autovec_copy(cute.local_tile(f, (4,), (0,)), _fv(addr, eoff, 4, 16))
        cute.autovec_copy(cute.local_tile(f, (4,), (1,)), _fv(addr, eoff + 4, 4, 16))


class _RowKernel:
    """ENTRY 1 / 2 over S = M * H head rows. LPR lanes per row (G = 32 / LPR rows per warp group), K groups per warp
    iteration, WARPS warps per CTA; CTAs walk chunks of WARPS*K*G rows (grid-stride, bounded by the input)."""

    def __init__(self, entry, dh, a32, warps, k):
        self.entry, self.dh, self.a32 = entry, dh, a32
        self.warps, self.k = warps, k
        self.lpr = dh // 8
        self.g = 32 // self.lpr

    def rows_per_cta(self):
        return self.warps * self.k * self.g

    @cute.jit
    def __call__(
        self,
        mG: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        dgaddr: Int64,
        raddr: Int64,
        o1addr: Int64,
        o2addr: Int64,
        paddr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        S: Int32,
        nchunks: Int32,
        grid: Int32,
        eps: Float32,
        stream,
    ):
        fdh = cute.fast_divmod_create_divisor_v2(H)
        # min_blocks_per_mp=1: no register cap (the DSL's default target would have
        # serialised the K rows' loads)
        self.kernel(
            mG,
            xaddr,
            dyaddr,
            aaddr,
            dgaddr,
            raddr,
            o1addr,
            o2addr,
            paddr,
            fdh,
            H,
            RS,
            HS,
            S,
            nchunks,
            eps,
        ).launch(
            grid=[grid, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=0,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=False,
            cluster=(None if NO_CLUSTER else [_CLX, 1, 1]),
        )

    @cute.kernel
    def kernel(
        self,
        mG: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        dgaddr: Int64,
        raddr: Int64,
        o1addr: Int64,
        o2addr: Int64,
        paddr: Int64,
        fdh: cute.FastDivmodDivisorV2,
        H: Int32,
        RS: Int32,
        HS: Int32,
        S: Int32,
        nchunks: Int32,
        eps: Float32,
    ):
        ENTRY, DH, A32 = self.entry, self.dh, self.a32
        RECOMP = (
            ENTRY == 2 and _RECOMP_FORCE
        )  # r from the row's own sum of squares (rstd_in not read)
        gaddr = mG.iterator.toint()
        LPR, G, K, WARPS = self.lpr, self.g, self.k, self.warps
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        warp = tidx // 32
        grp = lane // LPR
        ll = lane % LPR
        col0 = ll * 8
        inv_n = Float32(1.0) / Float32(DH)

        # the gain: this lane's 8 columns, register resident
        fg = cute.make_rmem_tensor((8,), Float32)
        _ld8f(fg, gaddr, Int64(col0), A32)

        SPW = K * G
        RPC = WARPS * SPW
        for chunk in cutlass.range(bidx, nchunks, gdim):
            s0 = chunk * RPC + warp * SPW + grp
            lpol, spol = L2.pols(ENTRY, DH, s0, S)  # L2 policies of this chunk's rows
            # ---- loads: every load of the K rows is issued before any use (one memory round trip per iteration)
            fx = []
            fdb = []
            fdy = []
            rin = []
            for i in cutlass.range_constexpr(K):
                sl = cutlass.min(
                    s0 + i * G, S - 1
                )  # clamped: loads always in bounds, stores predicated
                m, hh = divmod(sl, fdh)  # m = sl // H, hh = sl % H (host-computed divisor)
                xoff = Int64(m) * Int64(RS) + Int64(hh) * Int64(HS) + Int64(col0)
                tx = cute.make_rmem_tensor((8,), Float32)
                L2.ld8f(tx, xaddr, xoff, A32, lpol)
                fx.append(tx)
                if const_expr(ENTRY != 1):
                    bd = cute.make_rmem_tensor((8,), Float32)
                    L2.ld8b(bd, dyaddr, Int64(sl) * Int64(DH) + Int64(col0), lpol)
                    fdb.append(bd)
            if const_expr(ENTRY != 1):
                for i in cutlass.range_constexpr(K):
                    td = cute.make_rmem_tensor((8,), Float32)
                    td.store(fdb[i].load().to(Float32))  # bf16 is exact in fp32
                    fdy.append(td)

            # ---- row sums (this lane's 8 columns, then the LPR-lane butterfly)
            part = []
            for i in cutlass.range_constexpr(K):
                fdi = fdy[i] if const_expr(ENTRY != 1) else fx[i]
                if const_expr(ENTRY == 1):
                    ss = Float32(0.0)
                    for j in cutlass.range_constexpr(8):
                        ss = ss + fx[i][j] * fx[i][j]
                    part.append(ss)
                else:
                    dt = Float32(0.0)
                    for j in cutlass.range_constexpr(8):
                        dt = dt + (fg[j] * fdi[j]) * fx[i][j]
                    part.append(dt)
                    ss = Float32(0.0)
                    for j in cutlass.range_constexpr(8):
                        ss = ss + fx[i][j] * fx[i][j]
                    part.append(ss)
            part = _bfly(part, LPR)
            NQ = len(part) // K
            if const_expr(RECOMP):
                for i in cutlass.range_constexpr(K):
                    v = part[NQ * i + NQ - 1] * inv_n + eps
                    r0 = cute.math.rsqrt(v, fastmath=True)
                    rin.append(
                        r0 * (Float32(1.5) - (Float32(0.5) * v) * (r0 * r0))
                    )  # one Newton step: ~1 ulp

            # ---- epilogue
            for i in cutlass.range_constexpr(K):
                s = s0 + i * G
                ooff = Int64(s) * Int64(DH) + Int64(col0)
                fde = fdy[i] if const_expr(ENTRY != 1) else fx[i]
                if const_expr(ENTRY == 1):
                    r = cute.math.rsqrt(part[i] * inv_n + eps)
                    o = cute.make_rmem_tensor((8,), Float32)
                    for j in cutlass.range_constexpr(8):
                        o[j] = fg[j] * (fx[i][j] * r)
                    ob = cute.make_rmem_tensor((8,), Float32)
                    ob.store(o.load().to(Float32))
                    if s < S:
                        L2.st8b(ob, o1addr, ooff, spol)
                        if ll == 0:
                            rpo = cute.make_ptr(
                                Float32, o2addr + Int64(s) * 4, _GMEM, assumed_align=4
                            )
                            rpo.store(r)
                else:
                    r = rin[i]
                    b = r * r * r * part[NQ * i] * inv_n  # r^2 c, c = r mean(u x)
                    o = cute.make_rmem_tensor((8,), Float32)
                    for j in cutlass.range_constexpr(8):
                        o[j] = r * (fg[j] * fde[j]) - b * fx[i][j]
                    if s < S:
                        L2.st8f(o, o1addr, ooff, A32, spol)


# ----------------------------------------------------------------------------------------------------------------
_cache = {}
# entry -> (warps, K rows per lane group) per row-count class: small (latency-bound: one row per lane group, many
# small CTAs), mid, large (bandwidth-bound: rows in flight)
_CFG = [
    {1: (4, 1), 2: (4, 1)},
    {1: (4, 2), 2: (4, 2)},
    {1: (4, 4), 2: (4, 2)},
]
_S_CLASS = (
    8192,
    65536,
)  # head rows: class 0 below the first bound, class 1 below the second, else class 2


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _fake_vec():
    """(n,) fp32 contiguous fake tensor: the device / stream anchor of the TVM-FFI call."""
    return make_fake_compact_tensor(Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16)


def _size_class(S):
    for i, b in enumerate(_S_CLASS):
        if S < b:
            return i
    return len(_S_CLASS)


def _get_row(entry, dh, a32, cls):
    key = ("row", entry, dh, a32, cls)
    ent = _cache.get(key)
    if ent is None:
        warps, k = _CFG[cls][entry]
        op = _RowKernel(entry, dh, a32, warps, k)
        z = Int64(0)
        fn = cute.compile(
            op,
            _fake_vec(),
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(1e-6),
            _stream(),
            options="--enable-tvm-ffi",
        )
        ent = (fn, op.rows_per_cta())
        _cache[key] = ent
    return ent


def _launch(entry, x, g, dyv, ddx, ddg, rstd_in, o1, o2, eps, a32):
    """One entry's launch: a plain launch (the only kernel of run(); it never triggers dependents)."""
    M, H, DH = x.shape
    RS, HS = x.stride(0), x.stride(1)
    S = M * H
    cls = _size_class(S)
    fn, rpc = _get_row(entry, DH, a32, cls)
    nchunks = (S + rpc - 1) // rpc
    grid = nchunks
    paddr = 0
    grid = (
        (grid + _CLX - 1) // _CLX * _CLX
    )  # whole clusters (the CTAs past the last chunk store nothing)
    fn(
        g,
        x.data_ptr(),
        dyv.data_ptr(),
        ddx.data_ptr(),
        ddg.data_ptr(),
        rstd_in.data_ptr(),
        o1.data_ptr(),
        o2.data_ptr(),
        paddr,
        H,
        RS,
        HS,
        S,
        nchunks,
        grid,
        float(eps),
    )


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
    """Destination passing: writes the outputs of ``entry`` 1 (fwd) or 2 (bwd_force); entries 3 / 4 are
    not routed here."""
    del gen_code
    e, eps = int(entry), float(eps)
    if e not in (1, 2):
        raise ValueError(f"entry {e} is not in the contract (only 1 fwd, 2 bwd_force)")
    M, H, DH = x.shape
    a32 = (
        x.stride(0) % 8 == 0
        and x.stride(1) % 8 == 0
        and ddx.stride(0) % 8 == 0
        and ddx.stride(1) % 8 == 0
        and x.data_ptr() % 32 == 0
        and ddx.data_ptr() % 32 == 0
        and g.data_ptr() % 32 == 0
        and ddg.data_ptr() % 32 == 0
        and dx.data_ptr() % 32 == 0
        and dxo.data_ptr() % 32 == 0
        and dx2.data_ptr() % 32 == 0
    )
    if e == 1:
        _launch(1, x, g, dy, ddx, ddg, rstd_in, y, rstd, eps, a32)
    else:
        _launch(2, x, g, dy, ddx, ddg, rstd_in, dx, dx, eps, a32)
