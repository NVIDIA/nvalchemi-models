# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

_GMEM = cute.AddressSpace.gmem
_PDL = True


def _fv(addr, eoff, n, align):
    """(n,) fp32 global view at byte address addr + 4 * eoff."""
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bv(addr, eoff, n, align):
    """(n,) bf16 global view at byte address addr + 2 * eoff."""
    p = cute.make_ptr(BFloat16, addr + eoff * 2, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _two_sum(s, c, t):
    s2 = s + t
    bp = s2 - s
    e = (s - (s2 - bp)) + (t - bp)
    return s2, c + e


def _bfly(vals, width):
    o = width // 2
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


def _g2r(dtype, bits):
    """global -> register copy atom with the streaming (.cs, evict-first) cache hint: single-use row inputs."""
    return cute.make_copy_atom(
        cute.nvgpu.common.CopyG2ROp(),
        dtype,
        num_bits_per_copy=bits,
        load_cache_mode=cute.nvgpu.common.LoadCacheMode.STREAMING,
    )


def _g2r_pol(dtype, bits):
    """global -> register copy atom whose L2 eviction policy is given per copy (cache_policy)."""
    return cute.make_copy_atom(cute.nvgpu.common.CopyG2ROp(), dtype, num_bits_per_copy=bits)


def _r2g_pol(dtype, bits):
    """register -> global copy atom whose L2 eviction policy is given per copy (cache_policy)."""
    return cute.make_copy_atom(cute.nvgpu.common.CopyR2GOp(), dtype, num_bits_per_copy=bits)


POL_NORMAL = 0x1000000000000000
POL_FIRST = 0x12F0000000000000  # evict_first: single-use streams
POL_LAST = 0x14F0000000000000  # evict_last: the outputs stay L2 resident for their consumer


@cute.jit
def _ld8f(
    f: cute.Tensor,
    addr: Int64,
    eoff: Int64,
    a32: cutlass.Constexpr,
    cs: cutlass.Constexpr,
    hint: cutlass.Constexpr,
    pol: Int64,
):
    """f (8,) fp32 <- 8 fp32 at element offset eoff (32-byte aligned: one vector; else two 16-byte vectors);
    cs: streaming loads; hint: loads carrying the L2 policy pol."""
    if const_expr(hint):
        if const_expr(a32):
            cute.copy(_g2r_pol(Float32, 256), _fv(addr, eoff, 8, 32), f, cache_policy=pol)
        else:
            cute.copy(
                _g2r_pol(Float32, 128),
                _fv(addr, eoff, 4, 16),
                cute.local_tile(f, (4,), (0,)),
                cache_policy=pol,
            )
            cute.copy(
                _g2r_pol(Float32, 128),
                _fv(addr, eoff + 4, 4, 16),
                cute.local_tile(f, (4,), (1,)),
                cache_policy=pol,
            )
    elif const_expr(cs):
        if const_expr(a32):
            cute.copy(_g2r(Float32, 256), _fv(addr, eoff, 8, 32), f)
        else:
            cute.copy(_g2r(Float32, 128), _fv(addr, eoff, 4, 16), cute.local_tile(f, (4,), (0,)))
            cute.copy(
                _g2r(Float32, 128), _fv(addr, eoff + 4, 4, 16), cute.local_tile(f, (4,), (1,))
            )
    elif const_expr(a32):
        cute.autovec_copy(_fv(addr, eoff, 8, 32), f)
    else:
        cute.autovec_copy(_fv(addr, eoff, 4, 16), cute.local_tile(f, (4,), (0,)))
        cute.autovec_copy(_fv(addr, eoff + 4, 4, 16), cute.local_tile(f, (4,), (1,)))


@cute.jit
def _ld8b(
    f: cute.Tensor,
    addr: Int64,
    eoff: Int64,
    cs: cutlass.Constexpr,
    hint: cutlass.Constexpr,
    pol: Int64,
):
    """f (8,) bf16 <- 8 bf16 at element offset eoff (one 16-byte vector); cs: streaming load; hint: policy pol."""
    if const_expr(hint):
        cute.copy(_g2r_pol(BFloat16, 128), _bv(addr, eoff, 8, 16), f, cache_policy=pol)
    elif const_expr(cs):
        cute.copy(_g2r(BFloat16, 128), _bv(addr, eoff, 8, 16), f)
    else:
        cute.autovec_copy(_bv(addr, eoff, 8, 16), f)


@cute.jit
def _st8f(
    f: cute.Tensor,
    addr: Int64,
    eoff: Int64,
    a32: cutlass.Constexpr,
    hint: cutlass.Constexpr,
    pol: Int64,
):
    if const_expr(hint):
        if const_expr(a32):
            cute.copy(_r2g_pol(Float32, 256), f, _fv(addr, eoff, 8, 32), cache_policy=pol)
        else:
            cute.copy(
                _r2g_pol(Float32, 128),
                cute.local_tile(f, (4,), (0,)),
                _fv(addr, eoff, 4, 16),
                cache_policy=pol,
            )
            cute.copy(
                _r2g_pol(Float32, 128),
                cute.local_tile(f, (4,), (1,)),
                _fv(addr, eoff + 4, 4, 16),
                cache_policy=pol,
            )
    elif const_expr(a32):
        cute.autovec_copy(f, _fv(addr, eoff, 8, 32))
    else:
        cute.autovec_copy(cute.local_tile(f, (4,), (0,)), _fv(addr, eoff, 4, 16))
        cute.autovec_copy(cute.local_tile(f, (4,), (1,)), _fv(addr, eoff + 4, 4, 16))


@cute.jit
def _ld8x(
    f: cute.Tensor,
    addr: Int64,
    eoff: Int64,
    a32: cutlass.Constexpr,
    cs: cutlass.Constexpr,
    hint: cutlass.Constexpr,
    pol: Int64,
):
    """f (8,) fp32 <- 8 bf16 at element offset eoff (32-byte layout: one 16-byte vector; else two 8-byte vectors)."""
    b = cute.make_rmem_tensor((8,), BFloat16)
    if const_expr(a32):
        _ld8b(b, addr, eoff, cs, hint, pol)
    else:
        cute.autovec_copy(_bv(addr, eoff, 4, 8), cute.local_tile(b, (4,), (0,)))
        cute.autovec_copy(_bv(addr, eoff + 4, 4, 8), cute.local_tile(b, (4,), (1,)))
    f.store(b.load().to(Float32))


@cute.jit
def _rnd8(f: cute.Tensor):
    """In place: f (8,) fp32 <- float(bf16(f)) (RNE): the gain is used as its bf16 value."""
    b = cute.make_rmem_tensor((8,), BFloat16)
    b.store(f.load().to(BFloat16))
    f.store(b.load().to(Float32))


@cute.jit
def _st8b(f: cute.Tensor, addr: Int64, eoff: Int64, hint: cutlass.Constexpr, pol: Int64):
    if const_expr(hint):
        cute.copy(_r2g_pol(BFloat16, 128), f, _bv(addr, eoff, 8, 16), cache_policy=pol)
    else:
        cute.autovec_copy(f, _bv(addr, eoff, 8, 16))


@cute.jit
def _load_rows(
    ENTRY: cutlass.Constexpr,
    DH: cutlass.Constexpr,
    A32: cutlass.Constexpr,
    FDIV: cutlass.Constexpr,
    K: cutlass.Constexpr,
    G: cutlass.Constexpr,
    WARPS: cutlass.Constexpr,
    CS: cutlass.Constexpr,
    HINT: cutlass.Constexpr,
    LP0: cutlass.Constexpr,
    LP1: cutlass.Constexpr,
    pth: Int32,
    xaddr: Int64,
    dyaddr: Int64,
    aaddr: Int64,
    raddr: Int64,
    fdh: cute.FastDivmodDivisorV2,
    H: Int32,
    RS: Int32,
    HS: Int32,
    S: Int32,
    chunk: Int32,
    warp: Int32,
    grp: Int32,
    col0: Int32,
    fx: cute.Tensor,
    fdb: cute.Tensor,
    fa: cute.Tensor,
    rin: cute.Tensor,
):
    """Issues the loads of this lane group's K rows of chunk `chunk` into the register buffers fx / fdb / fa (K * 8,)
    and rin (K,): every load before any use (one memory round trip per chunk). Rows are clamped to S - 1 (loads
    always in bounds; the stores are predicated)."""
    SPW = K * G
    RPC = WARPS * SPW
    s0 = chunk * RPC + warp * SPW + grp
    lpol = Int64(LP0)
    if const_expr(HINT and LP0 != LP1):
        lpol = Int64(cutlass.select_(s0 >= pth, Int64(LP1), Int64(LP0)))
    for i in cutlass.range_constexpr(K):
        sl = cutlass.min(s0 + i * G, S - 1)
        if const_expr(FDIV):
            m, hh = divmod(sl, fdh)  # m = sl // H, hh = sl % H (host-computed divisor)
        else:
            m = sl // H
            hh = sl - m * H
        xoff = Int64(m) * Int64(RS) + Int64(hh) * Int64(HS) + Int64(col0)
        _ld8x(cute.local_tile(fx, (8,), (i,)), xaddr, xoff, A32, CS, HINT, lpol)
        if const_expr(ENTRY != 1):
            _ld8b(
                cute.local_tile(fdb, (8,), (i,)),
                dyaddr,
                Int64(sl) * Int64(DH) + Int64(col0),
                CS,
                HINT,
                lpol,
            )
            rpi = cute.make_ptr(Float32, raddr + Int64(sl) * 4, _GMEM, assumed_align=4)
            rin[i] = rpi.load()
        if const_expr(ENTRY == 4):
            _ld8x(cute.local_tile(fa, (8,), (i,)), aaddr, xoff, A32, CS, HINT, lpol)


@cute.jit
def _compute_rows(
    ENTRY: cutlass.Constexpr,
    DH: cutlass.Constexpr,
    A32: cutlass.Constexpr,
    K: cutlass.Constexpr,
    G: cutlass.Constexpr,
    WARPS: cutlass.Constexpr,
    DG: cutlass.Constexpr,
    LPR: cutlass.Constexpr,
    HINT: cutlass.Constexpr,
    SP0: cutlass.Constexpr,
    SP1: cutlass.Constexpr,
    pth: Int32,
    o1addr: Int64,
    o2addr: Int64,
    S: Int32,
    eps: Float32,
    fg: cute.Tensor,
    accS: cute.Tensor,
    chunk: Int32,
    warp: Int32,
    grp: Int32,
    ll: Int32,
    col0: Int32,
    inv_n: Float32,
    fx: cute.Tensor,
    fdb: cute.Tensor,
    fa: cute.Tensor,
    rin: cute.Tensor,
):
    """The row sums and the epilogue of the K rows of chunk `chunk` held in fx / fdb / fa / rin (stores predicated
    on s < S; gain-gradient column partials accumulated into accS). The bf16 cotangent is converted at each use
    (the packed row stays live, the fp32 copy does not)."""
    SPW = K * G
    RPC = WARPS * SPW
    s0 = chunk * RPC + warp * SPW + grp
    spol = Int64(SP0)
    if const_expr(HINT and SP0 != SP1):
        spol = Int64(cutlass.select_(s0 >= pth, Int64(SP1), Int64(SP0)))
    part = []
    for i in cutlass.range_constexpr(K):
        if const_expr(ENTRY != 1):
            fdi = cute.make_rmem_tensor((8,), Float32)
            fdi.store(cute.local_tile(fdb, (8,), (i,)).load().to(Float32))  # bf16 is exact in fp32
        if const_expr(ENTRY == 1):
            ss = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                ss = ss + fx[i * 8 + j] * fx[i * 8 + j]
            part.append(ss)
        elif const_expr(ENTRY in (2, 3)):
            dt = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                dt = dt + (fg[j] * fdi[j]) * fx[i * 8 + j]
            part.append(dt)
        else:
            dt = Float32(0.0)
            da = Float32(0.0)
            db = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                u = fg[j] * fdi[j]
                dt = dt + u * fx[i * 8 + j]
                da = da + fa[i * 8 + j] * fx[i * 8 + j]
                db = db + u * fa[i * 8 + j]
            part.append(dt)
            part.append(da)
            part.append(db)
    part = _bfly(part, LPR)
    NQ = len(part) // K

    for i in cutlass.range_constexpr(K):
        s = s0 + i * G
        ooff = Int64(s) * Int64(DH) + Int64(col0)
        if const_expr(ENTRY != 1):
            fde = cute.make_rmem_tensor((8,), Float32)
            fde.store(cute.local_tile(fdb, (8,), (i,)).load().to(Float32))
        if const_expr(ENTRY == 1):
            r = cute.math.rsqrt(part[i] * inv_n + eps)
            o = cute.make_rmem_tensor((8,), Float32)
            for j in cutlass.range_constexpr(8):
                o[j] = fg[j] * (fx[i * 8 + j] * r)
            ob = cute.make_rmem_tensor((8,), BFloat16)
            ob.store(o.load().to(BFloat16))
            if s < S:
                _st8b(ob, o1addr, ooff, HINT, spol)
                if ll == 0:
                    rpo = cute.make_ptr(Float32, o2addr + Int64(s) * 4, _GMEM, assumed_align=4)
                    rpo.store(r)
        elif const_expr(ENTRY in (2, 3)):
            r = rin[i]
            b = r * r * r * part[i] * inv_n  # r^2 c, c = r mean(u x)
            o = cute.make_rmem_tensor((8,), Float32)
            for j in cutlass.range_constexpr(8):
                o[j] = r * (fg[j] * fde[j]) - b * fx[i * 8 + j]
            if s < S:
                if const_expr(ENTRY == 2):
                    _rnd8(o)
                _st8f(o, o1addr, ooff, A32, HINT, spol)
                if const_expr(DG):
                    for j in cutlass.range_constexpr(8):
                        accS[j] = accS[j] + fde[j] * (fx[i * 8 + j] * r)
        else:
            r = rin[i]
            r2 = r * r
            c = r * part[NQ * i] * inv_n  # mean(u xh)
            A = r * part[NQ * i + 1] * inv_n  # mean(a xh)
            B = part[NQ * i + 2] * inv_n  # mean(u a)
            q1 = r2 * r * (Float32(3.0) * A * c - B)
            q2 = r2 * c
            q3 = r2 * A
            o1 = cute.make_rmem_tensor((8,), Float32)
            o2 = cute.make_rmem_tensor((8,), Float32)
            for j in cutlass.range_constexpr(8):
                xv = fx[i * 8 + j]
                dv = fde[j]
                av = fa[i * 8 + j]
                u = fg[j] * dv
                p = r * av - q3 * xv  # r (a - A xh)
                t1 = fg[j] * p
                t2 = q1 * xv - q2 * av - q3 * u
                o1[j] = t1
                o2[j] = t2
            ob = cute.make_rmem_tensor((8,), BFloat16)
            ob.store(o1.load().to(BFloat16))
            if s < S:
                _st8b(ob, o1addr, ooff, HINT, spol)
                _st8f(o2, o2addr, ooff, A32, HINT, spol)
                for j in cutlass.range_constexpr(8):
                    accS[j] = accS[j] + fde[j] * (r * fa[i * 8 + j] - q3 * fx[i * 8 + j])


def _bufs(K):
    """One chunk's register buffers: x rows, packed bf16 cotangent rows, ddx rows (K * 8,) and rstd_in (K,)."""
    fx = cute.make_rmem_tensor((K * 8,), Float32)
    fdb = cute.make_rmem_tensor((K * 8,), BFloat16)
    fa = cute.make_rmem_tensor((K * 8,), Float32)
    rin = cute.make_rmem_tensor((K,), Float32)
    return fx, fdb, fa, rin


@cute.jit
def _row_body(
    ENTRY: cutlass.Constexpr,
    DH: cutlass.Constexpr,
    A32: cutlass.Constexpr,
    FDIV: cutlass.Constexpr,
    K: cutlass.Constexpr,
    G: cutlass.Constexpr,
    WARPS: cutlass.Constexpr,
    DG: cutlass.Constexpr,
    LPR: cutlass.Constexpr,
    CS: cutlass.Constexpr,
    HINT: cutlass.Constexpr,
    LP0: cutlass.Constexpr,
    LP1: cutlass.Constexpr,
    SP0: cutlass.Constexpr,
    SP1: cutlass.Constexpr,
    pth: Int32,
    xaddr: Int64,
    dyaddr: Int64,
    aaddr: Int64,
    raddr: Int64,
    o1addr: Int64,
    o2addr: Int64,
    fdh: cute.FastDivmodDivisorV2,
    H: Int32,
    RS: Int32,
    HS: Int32,
    S: Int32,
    eps: Float32,
    fg: cute.Tensor,
    accS: cute.Tensor,
    chunk: Int32,
    warp: Int32,
    grp: Int32,
    ll: Int32,
    col0: Int32,
    inv_n: Float32,
    QUEUE: cutlass.Constexpr,
    caddr: Int64,
    sTk: cute.Tensor,
    it: Int32,
    gdim: Int32,
    tidx: Int32,
):
    """One chunk of WARPS * K * G head rows: loads, then (QUEUE: from the third chunk of the CTA on, thread 0 fetches
    the CTA's next ticket from the work counter while the loads are in flight) the row sums and the epilogue."""
    fx, fdb, fa, rin = _bufs(K)
    _load_rows(
        ENTRY,
        DH,
        A32,
        FDIV,
        K,
        G,
        WARPS,
        CS,
        HINT,
        LP0,
        LP1,
        pth,
        xaddr,
        dyaddr,
        aaddr,
        raddr,
        fdh,
        H,
        RS,
        HS,
        S,
        chunk,
        warp,
        grp,
        col0,
        fx,
        fdb,
        fa,
        rin,
    )
    if const_expr(QUEUE):
        if it >= 2:  # CTA-uniform
            if it == 2:
                cute.arch.griddepcontrol_wait()
            if tidx == 0:
                cptr = cute.make_ptr(Int32, caddr, _GMEM, assumed_align=4)
                tk = cute.arch.atomic_add(cptr, Int32(1))
                sTk[it % 2] = tk + 3 * gdim  # published to the CTA by the barrier after the chunk
    _compute_rows(
        ENTRY,
        DH,
        A32,
        K,
        G,
        WARPS,
        DG,
        LPR,
        HINT,
        SP0,
        SP1,
        pth,
        o1addr,
        o2addr,
        S,
        eps,
        fg,
        accS,
        chunk,
        warp,
        grp,
        ll,
        col0,
        inv_n,
        fx,
        fdb,
        fa,
        rin,
    )


class _RowKernel:
    """ENTRY 1-4 over S = M * H head rows. LPR lanes per row (G = 32 / LPR rows per warp group), K groups per warp
    iteration, WARPS warps per CTA; CTAs walk chunks of WARPS*K*G rows (grid-stride, bounded by the input).
    Gain-gradient entries: persistent grid, dynamic chunk queue (work counter), fp32 atomics into dg at the end."""

    def __init__(self, entry, dh, a32, warps, k, bps, queue, oneshot, stream, pdl, pol):
        self.entry, self.dh, self.a32 = entry, dh, a32
        self.pol = pol  # None, or (load policy, store policy, tail load policy, tail store policy) of the row copies
        self.warps, self.k, self.bps = warps, k, bps
        self.queue = queue  # gain gradients on large inputs: chunks beyond the third come from the work counter
        self.oneshot = oneshot  # gain gradients on small inputs: the grid covers every chunk
        self.stream = stream  # streaming (.cs) loads of the single-use row inputs
        self.pdl = pdl  # launched as a programmatic dependent of the stream predecessor
        self.lpr = dh // 8
        self.g = 32 // self.lpr
        self.dg = entry in (
            3,
            4,
        )  # gain gradient: PDL-launched behind the zero kernel, fp32 atomics at the end

    def rows_per_cta(self):
        return self.warps * self.k * self.g

    def smem_bytes(self):
        if not self.dg:
            return 0
        return self.warps * self.g * self.dh * 4 + 64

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
        caddr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        S: Int32,
        nchunks: Int32,
        grid: Int32,
        pth: Int32,
        eps: Float32,
        stream,
    ):
        fdh = cute.fast_divmod_create_divisor_v2(H)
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
            caddr,
            fdh,
            H,
            RS,
            HS,
            S,
            nchunks,
            pth,
            eps,
        ).launch(
            grid=[grid, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            min_blocks_per_mp=self.bps,
            use_pdl=self.pdl,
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
        caddr: Int64,
        fdh: cute.FastDivmodDivisorV2,
        H: Int32,
        RS: Int32,
        HS: Int32,
        S: Int32,
        nchunks: Int32,
        pth: Int32,
        eps: Float32,
    ):
        ENTRY, DH, A32 = self.entry, self.dh, self.a32
        HINT = self.pol is not None
        LP0, SP0, LP1, SP1 = self.pol if HINT else (0, 0, 0, 0)
        FDIV = True
        gaddr = mG.iterator.toint()
        LPR, G, K, WARPS, DG = self.lpr, self.g, self.k, self.warps, self.dg
        QUEUE = self.dg and self.queue
        ONESHOT = (not self.dg) or self.oneshot  # one chunk per CTA
        CS = self.stream
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        warp = tidx // 32
        grp = lane // LPR
        ll = lane % LPR
        col0 = ll * 8
        inv_n = Float32(1.0) / Float32(DH)

        fg = cute.make_rmem_tensor((8,), Float32)
        _ld8f(fg, gaddr, Int64(col0), A32, False, False, Int64(0))
        _rnd8(fg)

        accS = cute.make_rmem_tensor(
            (8,), Float32
        )  # gain-gradient column partials of this lane's 8 columns
        sAcc = None
        sTk = None
        if const_expr(DG):
            accS.fill(0.0)
            smem = cutlass.utils.SmemAllocator()
            sAcc = smem.allocate_tensor(
                Float32, cute.make_layout((WARPS * G, DH), stride=(DH, 1)), byte_alignment=32
            )
            if const_expr(QUEUE):
                sTk = smem.allocate_tensor(
                    Int32, cute.make_layout((2,)), byte_alignment=16
                )  # the next chunk (x2)

        if const_expr(ONESHOT):
            _row_body(
                ENTRY,
                DH,
                A32,
                FDIV,
                K,
                G,
                WARPS,
                DG,
                LPR,
                CS,
                HINT,
                LP0,
                LP1,
                SP0,
                SP1,
                pth,
                xaddr,
                dyaddr,
                aaddr,
                raddr,
                o1addr,
                o2addr,
                fdh,
                H,
                RS,
                HS,
                S,
                eps,
                fg,
                accS,
                Int32(bidx),
                warp,
                grp,
                ll,
                col0,
                inv_n,
                False,
                caddr,
                accS,
                Int32(0),
                gdim,
                tidx,
            )
        else:
            chunk = Int32(bidx)
            it = Int32(0)
            while chunk < nchunks:  # CTA-uniform
                if const_expr(QUEUE):
                    _row_body(
                        ENTRY,
                        DH,
                        A32,
                        FDIV,
                        K,
                        G,
                        WARPS,
                        DG,
                        LPR,
                        CS,
                        HINT,
                        LP0,
                        LP1,
                        SP0,
                        SP1,
                        pth,
                        xaddr,
                        dyaddr,
                        aaddr,
                        raddr,
                        o1addr,
                        o2addr,
                        fdh,
                        H,
                        RS,
                        HS,
                        S,
                        eps,
                        fg,
                        accS,
                        chunk,
                        warp,
                        grp,
                        ll,
                        col0,
                        inv_n,
                        True,
                        caddr,
                        sTk,
                        it,
                        gdim,
                        tidx,
                    )
                    cute.arch.sync_threads()  # publishes the ticket (every thread; CTA-uniform trip count)
                    nxt = sTk[it % 2]
                    chunk = (chunk + gdim) if it < 2 else nxt
                else:
                    _row_body(
                        ENTRY,
                        DH,
                        A32,
                        FDIV,
                        K,
                        G,
                        WARPS,
                        DG,
                        LPR,
                        CS,
                        HINT,
                        LP0,
                        LP1,
                        SP0,
                        SP1,
                        pth,
                        xaddr,
                        dyaddr,
                        aaddr,
                        raddr,
                        o1addr,
                        o2addr,
                        fdh,
                        H,
                        RS,
                        HS,
                        S,
                        eps,
                        fg,
                        accS,
                        chunk,
                        warp,
                        grp,
                        ll,
                        col0,
                        inv_n,
                        False,
                        caddr,
                        accS,
                        it,
                        gdim,
                        tidx,
                    )
                    chunk = chunk + gdim
                it = it + 1

        if const_expr(DG):
            slot = warp * G + grp
            cute.autovec_copy(accS, cute.local_tile(sAcc[slot, None], (8,), (ll,)))
            cute.arch.sync_threads()  # reached by every thread of the CTA
            if const_expr(_PDL):
                cute.arch.griddepcontrol_wait()
            SLOTS = WARPS * G
            if (
                tidx < DH
            ):  # warp-uniform (DH is a multiple of 32): one column per thread, TwoSum over the slots
                tsum = Float32(0.0)
                tcmp = Float32(0.0)
                for w in cutlass.range_constexpr(SLOTS):
                    tsum, tcmp = _two_sum(tsum, tcmp, sAcc[w, tidx])
                tsum = tsum + tcmp
                t1 = cute.arch.shuffle_sync_down(tsum, offset=1)
                t2 = cute.arch.shuffle_sync_down(tsum, offset=2)
                t3 = cute.arch.shuffle_sync_down(tsum, offset=3)
                if lane % 4 == 0:
                    tv = cute.make_rmem_tensor((4,), Float32)
                    tv[0] = tsum
                    tv[1] = t1
                    tv[2] = t2
                    tv[3] = t3
                    pp0 = cute.make_ptr(Float32, paddr + Int64(tidx) * 4, _GMEM, assumed_align=16)
                    cute.arch.atomic_add(pp0, tv.load(), scope="gpu")


def _prefetch_row(addr, nbytes):
    """prefetch.global.L2 of the 128-byte lines of one head row (nbytes from byte address addr)."""
    for q in range(max(1, nbytes // 128)):
        p = cute.make_ptr(Float32, addr + q * 128, _GMEM, assumed_align=16)
        cute.arch.prefetch(p.llvm_ptr, cache_level="L2")


class _Zero:
    """The first launch of a gain-gradient entry (a plain launch): CTA 0
    writes dg = 0 and the entry's work counter = 0 (neither buffer is touched by an earlier kernel of the call);
    its dependents may launch at once. While the row kernel's dependent launch is in flight, every CTA issues L2
    prefetches of the first npf head rows of the entry's own inputs (x, the bf16 cotangent, ddx for the double
    backward, rstd_in). Nothing else is written."""

    TPB = 128

    def __init__(self, dh, entry):
        self.dh, self.entry = dh, entry

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,
        caddr: Int64,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        raddr: Int64,
        gaddr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        npf: Int32,
        nblk: Int32,
        stream,
    ):
        self.kernel(mO, caddr, xaddr, dyaddr, aaddr, raddr, gaddr, H, RS, HS, npf).launch(
            grid=[nblk, 1, 1], block=[self.TPB, 1, 1], stream=stream, use_pdl=False
        )

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        caddr: Int64,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        raddr: Int64,
        gaddr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        npf: Int32,
    ):
        DH, TPB = self.dh, self.TPB
        if const_expr(_PDL):
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if bidx == 0:
            if tidx < DH:
                mO[tidx] = Float32(0.0)
            if tidx == 0:
                cp = cute.make_ptr(Int32, caddr, _GMEM, assumed_align=4)
                cp.store(Int32(0))
                _prefetch_row(gaddr, DH * 4)  # the gain: every row-kernel CTA loads it first
        for sr in cutlass.range(bidx * TPB + tidx, npf, gdim * TPB):
            m = sr // H
            hh = sr - m * H
            xb = (Int64(m) * Int64(RS) + Int64(hh) * Int64(HS)) * 2
            _prefetch_row(xaddr + xb, DH * 2)
            _prefetch_row(dyaddr + Int64(sr) * (DH * 2), DH * 2)
            if const_expr(self.entry == 4):
                _prefetch_row(aaddr + xb, DH * 2)
            if sr % 32 == 0:
                _prefetch_row(raddr + Int64(sr) * 4, 128)  # rstd_in of rows sr .. sr + 31


_cache = {}
_sm_count = {}
_counters = {}
_CFG = [
    {1: (8, 1, 1, 0, 0), 2: (8, 1, 1, 0, 0), 3: (8, 1, 2, 0, 0), 4: (8, 1, 2, 0, 0)},
    {1: (8, 1, 1, 0, 0), 2: (8, 1, 1, 0, 0), 3: (8, 2, 2, 0, 0), 4: (8, 2, 2, 0, 0)},
    {1: (4, 2, 1, 0, 1), 2: (4, 2, 1, 0, 1), 3: (8, 2, 2, 0, 1), 4: (8, 2, 2, 0, 1)},
    {1: (4, 4, 1, 0, 1), 2: (4, 2, 1, 0, 1), 3: (8, 4, 2, 0, 1), 4: (4, 2, 4, 0, 1)},
    {1: (4, 4, 1, 0, 0), 2: (4, 2, 1, 0, 0), 3: (8, 4, 2, 1, 0), 4: (4, 2, 4, 1, 0)},
]
_S_CLASS = (
    2048,
    8192,
    65536,
    131072,
)  # head rows: class i below the i-th bound, else the last class
_POL_TAIL = (POL_NORMAL, POL_LAST, POL_FIRST, POL_LAST, 80 << 20)
_POL_ALL = (
    POL_FIRST,
    POL_LAST,
    POL_FIRST,
    POL_LAST,
    1 << 40,
)  # the whole launch in the tail regime
_POL = [None, None, None, _POL_ALL, _POL_TAIL]
_OUT_BYTES = {1: 2, 2: 4, 3: 4, 4: 6}  # output bytes per row element and entry


def _num_sms(dev):
    n = _sm_count.get(dev)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _sm_count[dev] = n
    return n


def _counter(entry, dev):
    """The entry's work counter (one int32 per entry and device; zeroed by the entry's zero kernel every call)."""
    k = (entry, str(dev))
    t = _counters.get(k)
    if t is None:
        t = torch.empty(
            4, dtype=torch.int32, device=dev
        )  # reset by the entry's zero kernel every call
        _counters[k] = t
    return t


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


def _policy(cls):
    """(load, store, tail load, tail store) policies and the tail's output bytes of a class, or None."""
    p = _POL[cls]
    if p is None:
        return None, 0
    return p[:4], p[4]


def _cfg(cls, entry):
    """The row-kernel configuration (warps, k, bps, queue, stream) of a (size class, entry)."""
    return _CFG[cls][entry]


def _get_row(entry, dh, a32, cls, pdl, oneshot, pol):
    key = ("row", entry, dh, a32, cls, pdl, oneshot, pol)
    ent = _cache.get(key)
    if ent is None:
        warps, k, bps, queue, stream = _cfg(cls, entry)
        op = _RowKernel(entry, dh, a32, warps, k, bps, queue, oneshot, stream, pdl, pol)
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
            z,
            Int32(1),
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
        ent = (fn, op.rows_per_cta(), bps)
        _cache[key] = ent
    return ent


def _get_zero(dh, entry):
    key = ("zero", dh, entry)
    fn = _cache.get(key)
    if fn is None:
        z = Int64(0)
        fn = cute.compile(
            _Zero(dh, entry),
            _fake_vec(),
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
            _stream(),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


_PF_ROWS = 4096  # head rows the zero launch prefetches into L2
_PF_ROWS_TINY = 4096  # ... for the tiny class


def _launch(entry, x, g, dyv, ddx, ddg, rstd_in, o1, o2, dgout, has_ddg, eps, a32):
    """One entry's launches. PDL chain: the zero kernel of a gain-gradient entry is plain, its row kernel
    a programmatic dependent (every kernel reads only caller inputs and writes only its entry's outputs; the
    gain-gradient row kernel waits before touching the counter and dg); the other entries are one plain launch."""
    if has_ddg:  # a third derivative no trainer takes: refused
        raise ValueError(
            "rmsnorm_query_key sm100: has_ddg = 1 (entry 4 with a gain cotangent) is not supported"
        )
    M, H, DH = x.shape
    RS, HS = x.stride(0), x.stride(1)
    S = M * H
    dg = entry in (3, 4)
    cls = _size_class(S)
    oneshot = False
    dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
    w0, k0, b0, _, _ = _cfg(cls, entry)
    if dg:
        g0 = 32 // (DH // 8)
        oneshot = (S + w0 * k0 * g0 - 1) // (w0 * k0 * g0) <= _num_sms(dev) * b0
    pol, tail = _policy(cls)
    fn, rpc, bps = _get_row(entry, DH, a32, cls, pdl=dg, oneshot=oneshot, pol=pol)
    nchunks = (S + rpc - 1) // rpc
    pth = max(0, S - min(S, tail // (DH * _OUT_BYTES[entry])))  # first row of the tail regime
    if dg:
        grid = (
            nchunks if oneshot else min(nchunks, _num_sms(dev) * bps)
        )  # one chunk per CTA / persistent
        cnt = _counter(entry, x.device)
        paddr = dgout.data_ptr()
        caddr = cnt.data_ptr()
        npf = min(S, _PF_ROWS_TINY if cls == 0 else _PF_ROWS)
        nblk = max(1, min(_num_sms(dev), (npf + _Zero.TPB - 1) // _Zero.TPB))
        _get_zero(DH, entry)(
            dgout,
            caddr,
            x.data_ptr(),
            dyv.data_ptr(),
            ddx.data_ptr(),
            rstd_in.data_ptr(),
            g.data_ptr(),
            H,
            RS,
            HS,
            npf,
            nblk,
        )
    else:
        grid = nchunks  # one chunk per CTA
        paddr = 0
        caddr = 0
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
        caddr,
        H,
        RS,
        HS,
        S,
        nchunks,
        grid,
        pth,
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
    """Destination passing: writes the outputs of ``entry`` (1 fwd, 2 bwd_force, 3 bwd_outer, 4 dbl)."""
    del gen_code
    e, eps, hd = int(entry), float(eps), int(has_ddg)
    if e not in (1, 2, 3, 4):
        raise ValueError(f"entry {e} is not in the contract (1-4)")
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
        _launch(1, x, g, dy, ddx, ddg, rstd_in, y, rstd, None, 0, eps, a32)
    elif e == 2:
        _launch(2, x, g, dy, ddx, ddg, rstd_in, dx, dx, None, 0, eps, a32)
    elif e == 3:
        _launch(3, x, g, dyo, ddx, ddg, rstd_in, dxo, dxo, dgo, 0, eps, a32)
    else:
        _launch(4, x, g, dy, ddx, ddg, rstd_in, d_dy, dx2, dg2, hd, eps, a32)
