# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Twice-differentiable per-head RMSNorm (head kind), CuTe DSL: the gain-gradient entry (3 bwd_outer) on a persistent
# grid with a hybrid static / dynamic warp schedule.
#
#   row s = (m, h) of DH elements: x[m, h, c] at x_base + m RS + h HS + c (the fused-QKV view), one gain g (DH,)
#   r = rstd_in, xh = x r, u = g dy
#   3 bwd_outer  dxo = r (uo - xh co), dgo = sum_rows dyo xh
#
# Launches (a plain zero launch, no trigger of a later launch of the call): a 1-CTA zero kernel (dg = 0 and the NQ work counters = 0; triggers its dependents at once), then the row
# kernel as its programmatic dependent. LPR = DH / 8 lanes own one head row (8 consecutive columns per lane), G = 32 /
# LPR rows per warp group, K groups per warp chunk (SPW = K G rows). The grid is one resident wave (CTAs per SM fixed
# by min_blocks_per_mp); warp gw (of nw) first walks the static warp chunks gw, gw + nw, ... (ns rounds, every warp the
# same count, the whole grid sweeping the rows in address order), then waits on the zero kernel (griddepcontrol_wait)
# and takes the remaining warp chunks from its home queue q = gw % NQ (queue q owns the chunks base + q + NQ k; one
# int32 counter per queue in its own 128-byte line, one atomic ticket per chunk, fetched one chunk ahead): the tail is
# balanced at warp-chunk granularity while the gain gradient keeps one atomic deposit per CTA. No thread waits on
# another CTA (a counter only hands out indices); every loop is bounded by the input (each grab advances a counter).
# Gain gradient: per-thread fp32 column accumulators -> smem -> one CTA barrier (every thread) -> TwoSum over the
# slots -> 4 columns gathered by warp shuffles -> one 16-byte fp32 vector atomic per 4 columns.
import cutlass
import cutlass.cute as cute
import l2_policy as L2
import torch
from arch_gate import (  # noqa: F401
    NO_CLUSTER,
    NO_PDL,
    atomic_add_vec,
    gdc_launch_dependents,
    gdc_wait,
    prefetch_l2,
)
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

_GMEM = cute.AddressSpace.gmem
_CLX = 2  # launches use clusters of _CLX CTAs (grids padded): faster CTA dispatch; padding CTAs store nothing


def _fv(addr, eoff, n, align):
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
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


@cute.jit
def _ld8f(f: cute.Tensor, addr: Int64, eoff: Int64, a32: cutlass.Constexpr):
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


class _DynGainKernel:
    def __init__(self, dh, a32, warps, k, bps, nq, recomp):
        self.dh, self.a32 = dh, a32
        self.nq = nq
        self.recomp = recomp
        self.warps, self.k, self.bps = warps, k, bps
        self.lpr = dh // 8
        self.g = 32 // self.lpr

    def smem_bytes(self):
        return self.warps * self.dh * 4 + 64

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
        nwch: Int32,
        ns: Int32,
        grid: Int32,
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
            nwch,
            ns,
            eps,
        ).launch(
            grid=[grid, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=(True and not NO_PDL),
            min_blocks_per_mp=self.bps,
            cluster=(None if NO_CLUSTER else [_CLX, 1, 1]),
        )

    @cute.jit
    def _chunk(
        self,
        c: Int32,
        grp: Int32,
        col0: Int32,
        fdh: cute.FastDivmodDivisorV2,
        fg: cute.Tensor,
        accS: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        raddr: Int64,
        o1addr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        S: Int32,
        eps: Float32,
    ):
        """One warp chunk: rows c SPW + i G + grp, i < K (loads clamped in bounds, stores predicated)."""
        DH, A32 = self.dh, self.a32
        LPR, G, K = self.lpr, self.g, self.k
        RECOMP = (
            self.recomp
        )  # r recomputed from the row (one more butterfly sum) instead of read from rstd_in
        inv_n = Float32(1.0) / Float32(DH)
        s0 = c * (K * G) + grp
        lpol, spol = L2.pols(3, DH, s0, S)  # L2 policies of this chunk's rows
        fx = []
        fdb = []
        rin = []
        for i in cutlass.range_constexpr(K):
            sl = cutlass.min(s0 + i * G, S - 1)
            m, hh = divmod(sl, fdh)
            xoff = Int64(m) * Int64(RS) + Int64(hh) * Int64(HS) + Int64(col0)
            tx = cute.make_rmem_tensor((8,), Float32)
            L2.ld8f(tx, xaddr, xoff, A32, lpol)
            fx.append(tx)
            bd = cute.make_rmem_tensor((8,), Float32)
            L2.ld8b(bd, dyaddr, Int64(sl) * Int64(DH) + Int64(col0), lpol)
            fdb.append(bd)
            if const_expr(not RECOMP):
                rpi = cute.make_ptr(Float32, raddr + Int64(sl) * 4, _GMEM, assumed_align=4)
                rin.append(rpi.load())
        part = []
        for i in cutlass.range_constexpr(K):
            fdi = fdb[i]
            dt = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                dt = dt + (fg[j] * fdi[j]) * fx[i][j]
            part.append(dt)
            if const_expr(RECOMP):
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

        for i in cutlass.range_constexpr(K):
            s = s0 + i * G
            ooff = Int64(s) * Int64(DH) + Int64(col0)
            fde = fdb[i]
            r = rin[i]
            b = r * r * r * part[NQ * i] * inv_n  # r^2 c, c = r mean(u x)
            o = cute.make_rmem_tensor((8,), Float32)
            for j in cutlass.range_constexpr(8):
                o[j] = r * (fg[j] * fde[j]) - b * fx[i][j]
            if s < S:
                L2.st8f(o, o1addr, ooff, A32, spol)
                for j in cutlass.range_constexpr(8):
                    accS[j] = accS[j] + fde[j] * (fx[i][j] * r)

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
        nwch: Int32,
        ns: Int32,
        eps: Float32,
    ):
        DH, A32 = self.dh, self.a32
        gaddr = mG.iterator.toint()
        LPR, G, WARPS = self.lpr, self.g, self.warps  # noqa: F841
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        warp = tidx // 32
        grp = lane // LPR
        ll = lane % LPR
        col0 = ll * 8

        fg = cute.make_rmem_tensor((8,), Float32)
        _ld8f(fg, gaddr, Int64(col0), A32)
        accS = cute.make_rmem_tensor((8,), Float32)
        accS.fill(0.0)
        smem = cutlass.utils.SmemAllocator()
        sAcc = smem.allocate_tensor(
            Float32, cute.make_layout((WARPS, DH), stride=(DH, 1)), byte_alignment=32
        )

        nw = gdim * WARPS
        gw = bidx * WARPS + warp
        # ---- static phase: ns rounds of warp chunks gw + i nw (ns nw <= nwch: every chunk index in range)
        for i in cutlass.range(ns - 1, unroll=1):
            self._chunk(
                gw + i * nw,
                grp,
                col0,
                fdh,
                fg,
                accS,
                xaddr,
                dyaddr,
                raddr,
                o1addr,
                H,
                RS,
                HS,
                S,
                eps,
            )
        # ---- the zero kernel (dg = 0, counters = 0) has completed and is visible after this wait (every thread)
        gdc_wait()
        # ---- dynamic phase: the chunks from base on form NQ interleaved queues (queue q: base + q + NQ k), one
        # int32 counter per queue in its own 128-byte line; a warp drains its home queue q = gw % NQ (every queue is
        # served by an even share of the warps of every SM), its next chunk fetched one chunk ahead. Bounded:
        # every grab advances the queue's counter.
        NQ = self.nq
        base = ns * nw
        q = gw % NQ
        cptr = cute.make_ptr(Int32, caddr + Int64(q) * 128, _GMEM, assumed_align=4)
        got = Int32(0)
        if lane == 0:
            got = cute.arch.atomic_add(cptr, Int32(1), scope="gpu")
        if ns > 0:
            self._chunk(
                gw + (ns - 1) * nw,
                grp,
                col0,
                fdh,
                fg,
                accS,
                xaddr,
                dyaddr,
                raddr,
                o1addr,
                H,
                RS,
                HS,
                S,
                eps,
            )
        c = base + q + NQ * cute.arch.shuffle_sync(got, 0)
        while c < nwch:
            nxt = Int32(0)
            if lane == 0:
                nxt = cute.arch.atomic_add(cptr, Int32(1), scope="gpu")
            self._chunk(
                c, grp, col0, fdh, fg, accS, xaddr, dyaddr, raddr, o1addr, H, RS, HS, S, eps
            )
            c = base + q + NQ * cute.arch.shuffle_sync(nxt, 0)

        # ---- Fold same-column row groups in registers, then reduce one slot per warp through shared memory.
        o = LPR
        while o < 32:
            for j in cutlass.range_constexpr(8):
                accS[j] = accS[j] + cute.arch.shuffle_sync_bfly(accS[j], offset=o)
            o *= 2
        if grp == 0:
            cute.autovec_copy(accS, cute.local_tile(sAcc[warp, None], (8,), (ll,)))
        cute.arch.sync_threads()  # the only barrier: reached by every thread of the CTA
        if tidx < DH:
            tsum = Float32(0.0)
            tcmp = Float32(0.0)
            for w in cutlass.range_constexpr(WARPS):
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
                atomic_add_vec(pp0, tv, scope="gpu")


class _Zero2:
    """dg = 0 and the work counters = 0 (CTA 0): the first launch of the gain-gradient entry (a plain launch); its
    dependents may launch at once (they touch both only after their griddepcontrol_wait). While the row kernel's
    dependent launch is in flight, every thread issues L2 prefetches of one of the first npf head rows (the row
    kernel's first static round): x and the bf16 cotangent; prefetches only, nothing is read into registers."""

    TPB = 128

    def __init__(self, dh):
        self.dh = dh

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,
        mC: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        npf: Int32,
        nblk: Int32,
        stream,
    ):
        self.kernel(mO, mC, xaddr, dyaddr, aaddr, H, RS, HS, npf).launch(
            grid=[nblk, 1, 1],
            block=[self.TPB, 1, 1],
            stream=stream,
            use_pdl=False,
            cluster=(None if NO_CLUSTER else [_CLX, 1, 1]),
        )

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mC: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        H: Int32,
        RS: Int32,
        HS: Int32,
        npf: Int32,
    ):
        DH = self.dh
        gdc_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx == 0:
            if tidx < DH:
                mO[tidx] = Float32(0.0)
            if tidx < _NQ:
                mC[tidx * 32] = Int32(0)
        s = bidx * self.TPB + tidx
        if s < npf:
            m = s // H
            hh = s - m * H
            xb = (Int64(m) * Int64(RS) + Int64(hh) * Int64(HS)) * 4
            for q in cutlass.range_constexpr(DH * 4 // 128):
                prefetch_l2(
                    cute.make_ptr(Float32, xaddr + xb + q * 128, _GMEM, assumed_align=16).llvm_ptr,
                    cache_level="L2",
                )
            for q in cutlass.range_constexpr(DH * 4 // 128):
                prefetch_l2(
                    cute.make_ptr(
                        Float32, dyaddr + Int64(s) * (DH * 4) + q * 128, _GMEM, assumed_align=16
                    ).llvm_ptr,
                    cache_level="L2",
                )


# ----------------------------------------------------------------------------------------------------------------
_cache = {}
_sm_count = {}
# (warps, K, CTAs per SM); the static share of the warp chunks; the number of dynamic queues
_CFG = (8, 3, 2)
_STATIC_FRAC = 0.75
_PF_ROWS = 4096  # head rows the zero launch prefetches into L2
_NQ = 16  # dynamic queues (one int32 counter per 128-byte line)


def _num_sms(dev):
    n = _sm_count.get(dev)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _sm_count[dev] = n
    return n


def _counter(dev):
    """Private per-call work counters, zeroed by this call's zero kernel."""
    t = torch.empty((_NQ * 32,), dtype=torch.int32, device=torch.device("cuda", dev))
    t.record_stream(torch.cuda.current_stream(dev))
    return t


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _fake_vec(dt=Float32):
    return make_fake_compact_tensor(dt, (cute.sym_int(),), stride_order=(0,), assumed_align=16)


def _get_row(dh, a32, recomp):
    key = ("row", dh, a32, recomp)
    ent = _cache.get(key)
    if ent is None:
        warps, k, bps = _CFG
        op = _DynGainKernel(dh, a32, warps, k, bps, _NQ, recomp)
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
        ent = (fn, warps, k * (32 // (dh // 8)), bps)
        _cache[key] = ent
    return ent


def _get_zero(dh):
    key = ("zero", dh)
    fn = _cache.get(key)
    if fn is None:
        z = Int64(0)
        fn = cute.compile(
            _Zero2(dh),
            _fake_vec(),
            _fake_vec(Int32),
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


def launch_gain(x, g, dyv, ddx, ddg, rstd_in, o1, o2, dgout, eps, a32):
    M, H, DH = x.shape
    RS, HS = x.stride(0), x.stride(1)
    S = M * H
    dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
    # the largest outer class streams better without the rstd_in gather; the mid class measured the opposite
    fn, warps, spw, bps = _get_row(DH, a32, recomp=S > 400000)
    nwch = (S + spw - 1) // spw
    grid = _num_sms(dev) * bps
    grid = (grid + _CLX - 1) // _CLX * _CLX  # whole clusters
    nw = grid * warps
    # The largest outer reduction benefits from a larger dynamically balanced
    # tail than the mid-large route, while still keeping most warp chunks static.
    static_frac = 0.60 if S > 400000 else _STATIC_FRAC
    if S <= 131072:
        static_frac = 1.0
    ns = int(static_frac * nwch) // nw
    if ns * nw > nwch:
        ns = nwch // nw
    ctr = _counter(dev)
    pf_rows = 8192 if S > 400000 else _PF_ROWS
    npf = min(S, pf_rows)
    nblk = max(1, (npf + _Zero2.TPB - 1) // _Zero2.TPB)
    nblk = (nblk + _CLX - 1) // _CLX * _CLX
    _get_zero(DH)(dgout, ctr, x.data_ptr(), dyv.data_ptr(), ddx.data_ptr(), H, RS, HS, npf, nblk)
    fn(
        g,
        x.data_ptr(),
        dyv.data_ptr(),
        ddx.data_ptr(),
        ddg.data_ptr(),
        rstd_in.data_ptr(),
        o1.data_ptr(),
        o2.data_ptr(),
        dgout.data_ptr(),
        ctr.data_ptr(),
        H,
        RS,
        HS,
        S,
        nwch,
        ns,
        grid,
        float(eps),
    )


def _a32(x, g, ddx, ddg, dxo, dx2):
    return (
        x.stride(0) % 8 == 0
        and x.stride(1) % 8 == 0
        and ddx.stride(0) % 8 == 0
        and ddx.stride(1) % 8 == 0
        and x.data_ptr() % 32 == 0
        and ddx.data_ptr() % 32 == 0
        and g.data_ptr() % 32 == 0
        and ddg.data_ptr() % 32 == 0
        and dxo.data_ptr() % 32 == 0
        and dx2.data_ptr() % 32 == 0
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
    """Standalone gain-gradient entry 3 (bwd_outer); the double backward is the op rmsnorm_double_backward_high_precision."""
    del gen_code
    e, eps = int(entry), float(eps)
    if e != 3:
        raise ValueError(f"entry {e} is not in the contract (only 3, bwd_outer)")
    a32 = _a32(x, g, ddx, ddg, dxo, dx2)
    launch_gain(x, g, dyo, ddx, ddg, rstd_in, dxo, dxo, dgo, eps, a32)
