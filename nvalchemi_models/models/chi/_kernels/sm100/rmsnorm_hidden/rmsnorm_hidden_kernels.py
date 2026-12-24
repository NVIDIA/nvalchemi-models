# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Twice-differentiable RMSNorm, HIDDEN kind, bf16-backbone rounding (``rms_norm_bf16``), CuTe DSL.
#
#   forward   y = RNE16( RNE16(x) * rsqrt(mean(RNE16(x)^2) + eps) * RNE16(g) )          (x fp32 (M, D), y bf16)
#   with x16 = RNE16(x), g16 = RNE16(g), r = rsqrt(mean(x16^2) + eps), xh = x16 r, u = g16 dy (fp32 products, fp32 sums):
#   1 fwd        y = bf16(g16 xh), rstd = r
#   2 bwd_force  dx  = RNE16( r (u - xh c) ),                c = mean(u xh)                      (fp32 container)
#   3 bwd_outer  dxo = r (uo - xh co),                       dgo = sum_rows dyo xh                (UNROUNDED pieces)
#   4 dbl        d_dy = bf16( r g16 (a - A xh) ),  a = RNE16(ddx), A = mean(a xh), B = mean(u a),
#                dx2 = r^2 ((3 A c - B) xh - c a - A u),  dg2 = sum_rows r dy (a - A xh)   (UNROUNDED)
#                (entry 4 refuses has_ddg = 1: the gain-cotangent terms are not computed)
# ``dy`` / ``dyo`` are bf16 (the cotangent of the bf16 ``y``), ``d_dy`` bf16; the force-leg ``dx`` is an fp32 tensor holding
# the bf16 rounding. ``dxo`` / ``dx2`` / ``dgo`` / ``dg2`` are fp32 and UNROUNDED: in torch's chain the outer-backward and
# double-backward pieces of x (and of g) meet at one fp32 accumulation that the cast's backward rounds ONCE, which the
# caller reproduces (a rounding node that sums the pieces and rounds once). The roundings are those of the chain at every level.
#
#
# One persistent row kernel per entry (grid = min(rows / 8, 2 x SMs) CTAs of 8 warps): a warp owns one row at a time, lane l
# holds the 4-element chunks at columns (32 j + l) * 4, two passes over the row, the row sums are warp butterflies (their
# order, and every per-element expression, are those of the plain two-pass formulation).
# Tuning: the loads of a batch of vectors are all issued before any use or store
# (a store between two loads made the compiler serialise the row's 16 round trips), the row stays in registers between the
# passes when it is one batch (x read once), the rounded gain lives in a shared-memory table, and the gain-gradient
# accumulators of entries 3 / 4 live in shared memory too, which leaves the registers for two resident CTAs per SM.
# Gain gradients: the 8 warps of a CTA sum their column accumulators in shared memory in the shape of a balanced tree,
# ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)), and write ONE partial row per CTA to a per-call workspace (torch.empty:
# stream-ordered, graph-safe, no process-global state); a second kernel sums the partial rows in a FIXED order (blocks of 8
# rows as balanced trees = the upper levels of a 64-row tree, the blocks in sequence: a purely serial chain over the partial
# rows loses precision at M 14350 x D 256) -- deterministic, no atomics, no counters.
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

_GMEM = cute.AddressSpace.gmem
_WARPS = 8  # warps per CTA (one row per warp at a time)
_CTAS_PER_SM = 2
_SV_CAP = {1: 16, 2: 8, 3: 8, 4: 4}  # vectors (4 columns per lane) per load batch, by entry
_FENCE_V = 4  # vectors between the scheduling fences inside a batch (register-pressure control)
_SM_ACC_MAX_D = 2048  # entries 3 / 4 keep the per-warp gain accumulators in shared memory up to this D (8 warps x D x 4 B)
_FIN_B = 8  # finalize: partial rows (one per CTA) summed in balanced trees of this many, the trees in a fixed sequential order
_FIN_C = 32  # finalize: columns per CTA
_FIN_S = 32  # finalize: row slices per CTA (blocks reduced in parallel)


def _fv(addr, eoff, n, align):
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bv(addr, eoff, n, align):
    p = cute.make_ptr(BFloat16, addr + eoff * 2, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


@cute.jit
def _rne(v: cute.Tensor):
    """In place: v <- float(bf16(v)) (round to nearest even), v a (4,) fp32 register tensor."""
    t = cute.make_rmem_tensor((4,), BFloat16)
    t.store(v.load().to(BFloat16))
    v.store(t.load().to(Float32))


@cute.jit
def _ld_f32(addr: Int64, eoff: Int64, rnd: cutlass.Constexpr):
    """(4,) fp32 register tensor <- 4 fp32 at element offset eoff (16-byte aligned), optionally rounded to bf16."""
    t = cute.make_rmem_tensor((4,), Float32)
    cute.autovec_copy(_fv(addr, eoff, 4, 16), t)
    if const_expr(rnd):
        _rne(t)
    return t


@cute.jit
def _st_bf16(v: cute.Tensor, addr: Int64, eoff: Int64):
    """4 bf16 (RNE of the fp32 register tensor v) -> element offset eoff (8-byte aligned)."""
    b = cute.make_rmem_tensor((4,), BFloat16)
    b.store(v.load().to(BFloat16))
    cute.autovec_copy(b, _bv(addr, eoff, 4, 8))


@cute.jit
def _st_f32_rne(v: cute.Tensor, addr: Int64, eoff: Int64):
    """4 fp32 holding the bf16 rounding of v -> element offset eoff (16-byte aligned)."""
    _rne(v)
    cute.autovec_copy(v, _fv(addr, eoff, 4, 16))


@cute.jit
def _st_f32(v: cute.Tensor, addr: Int64, eoff: Int64):
    """4 fp32 (unrounded) -> element offset eoff (16-byte aligned)."""
    cute.autovec_copy(v, _fv(addr, eoff, 4, 16))


@cute.jit
def _raw_f32(addr: Int64, eoff: Int64):
    """(4,) fp32 register tensor <- 4 fp32 at element offset eoff (16-byte aligned), as stored (the batched-load form)."""
    t = cute.make_rmem_tensor((4,), Float32)
    cute.autovec_copy(_fv(addr, eoff, 4, 16), t)
    return t


@cute.jit
def _raw_bf16(addr: Int64, eoff: Int64):
    """(4,) bf16 register tensor <- 4 bf16 at element offset eoff (8-byte aligned)."""
    b = cute.make_rmem_tensor((4,), BFloat16)
    cute.autovec_copy(_bv(addr, eoff, 4, 8), b)
    return b


@cute.jit
def _to_f32(b: cute.Tensor):
    t = cute.make_rmem_tensor((4,), Float32)
    t.store(b.load().to(Float32))
    return t


@cute.jit
def _rnd16(v: cute.Tensor):
    """(4,) bf16 register tensor holding RNE16 of the (4,) fp32 tensor v (the rounded value is exactly a bf16)."""
    t = cute.make_rmem_tensor((4,), BFloat16)
    t.store(v.load().to(BFloat16))
    return t


def _bfly(vals):
    o = 16
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


def _load_batch(entry, sv, xaddr, dyaddr, aaddr, s0, roff, lane):
    """The raw loads of the vectors s0 .. s0 + sv of a row (x; dy for entries 2-4; a for entry 4), all issued together."""
    xs, ds, as_ = [], [], []
    for jj in range(sv):
        col = Int64((32 * (s0 + jj) + lane) * 4)
        xs.append(_raw_f32(xaddr, roff + col))
        if entry != 1:
            ds.append(_raw_bf16(dyaddr, roff + col))
        if entry == 4:
            as_.append(_raw_f32(aaddr, roff + col))
    return xs, ds, as_


def _sm4(sacc, w, col, d):
    """The (4,) shared-memory view at warp w's accumulator region (D floats per warp), column col."""
    return cute.make_tensor(sacc.iterator + (w * d + col), cute.make_layout((4,)))


def _smg(sg, which, col, d):
    """The (4,) bf16 shared-memory view of table ``which`` (0: RNE16(g), 1: RNE16(ddg)) at column col."""
    return cute.make_tensor(sg.iterator + (which * d + col), cute.make_layout((4,)))


def _tab4(sg, which, col, d):
    """(4,) fp32 register tensor <- the bf16 table values (exact)."""
    b = cute.make_rmem_tensor((4,), BFloat16)
    cute.autovec_copy(_smg(sg, which, col, d), b)
    return _to_f32(b)


def _divisor_le(n, cap):
    """The largest divisor of n that is <= cap."""
    return max(v for v in range(1, cap + 1) if n % v == 0)


def _tree_sum(vals):
    """Balanced pairwise fp32 sum of a Python list of values (trace-time unrolled)."""
    while len(vals) > 1:
        vals = [vals[j] + vals[j + 1] for j in range(0, len(vals), 2)]
    return vals[0]


def _rsqrt_nr(v):
    """rsqrt of v: the hardware estimate plus one Newton step (~1 ulp)."""
    r0 = cute.math.rsqrt(v, fastmath=True)
    return r0 * (Float32(1.5) - (Float32(0.5) * v) * (r0 * r0))


class _RowKernel:
    """ENTRY 1-4 over M rows of D = 128 NV columns; one warp per row, persistent grid-stride over rows."""

    def __init__(self, entry, d):
        self.entry, self.d = entry, d
        self.nv = d // 128
        self.dg = entry in (3, 4)
        if self.dg and d > _SM_ACC_MAX_D:
            # Entries 3 / 4 keep the gain accumulators in shared memory: D above the bound is outside the contract.
            raise ValueError(
                f"rmsnorm_hidden sm100: entries 3 / 4 support D <= {_SM_ACC_MAX_D}, got D {d}"
            )
        self.sv = _divisor_le(self.nv, _SV_CAP[entry])  # vectors per load batch

    def sm_bytes(self):
        """Shared memory of ``kernel_b``: (entries 3 / 4) 8 warps' accumulators + the rounded gain."""
        return ((_WARPS * self.d if self.dg else 4) * 4) + self.d * 2 + 128

    @cute.jit
    def __call__(
        self,
        mG: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        ddgaddr: Int64,
        raddr: Int64,
        o1addr: Int64,
        o2addr: Int64,
        paddr: Int64,
        M: Int32,
        grid: Int32,
        eps: Float32,
        stream,
    ):
        self.kernel_b(
            mG, xaddr, dyaddr, aaddr, ddgaddr, raddr, o1addr, o2addr, paddr, M, eps
        ).launch(
            grid=[grid, 1, 1],
            block=[_WARPS * 32, 1, 1],
            smem=self.sm_bytes(),
            stream=stream,
            min_blocks_per_mp=2,
        )

    @cute.kernel
    def kernel_b(
        self,
        mG: cute.Tensor,
        xaddr: Int64,
        dyaddr: Int64,
        aaddr: Int64,
        ddgaddr: Int64,
        raddr: Int64,
        o1addr: Int64,
        o2addr: Int64,
        paddr: Int64,
        M: Int32,
        eps: Float32,
    ):
        """The batched variant (entries 1 / 2 for every D, 3 / 4 for D <= 2048): the arithmetic of :meth:`kernel`, with
        (a) every load of a batch of SV vectors issued before any use / store of it (a store between two loads makes the
        compiler serialise them; ``sync_warp`` keeps the next batch's loads from being hoisted over this batch's use),
        (b) the row kept in registers between the two passes when it is ONE batch (x read once), (c) the rounded gain
        (and ddg) read from a shared-memory table instead of per-row global loads, and (d) for entries 3 / 4 the per-warp
        gain accumulators in shared memory (8 warps x D x 4 B), so the registers allow two resident CTAs per SM. Each
        thread only touches its own columns of its warp's accumulator region until the final in-place tree."""
        ENTRY, D, NV, SV, DG = self.entry, self.d, self.nv, self.sv, self.dg
        ONE = SV == NV  # the whole row is one batch: pass 2 reuses pass 1's registers
        gaddr = mG.iterator.toint()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = tidx % 32
        warp = tidx // 32
        inv_n = Float32(1.0) / Float32(D)
        wid = bidx * _WARPS + warp
        nwarps = gdim * _WARPS
        NA = _WARPS if DG else 0  # accumulator regions, then the g table (D floats)
        smem = cutlass.utils.SmemAllocator()
        sm = smem.allocate_tensor(
            Float32, cute.make_layout((NA * D if DG else 4,)), byte_alignment=16
        )
        sg = smem.allocate_tensor(BFloat16, cute.make_layout((D,)), byte_alignment=16)
        if const_expr(DG):
            zero = cute.make_rmem_tensor((4,), Float32)
            zero.fill(0.0)
            for j in cutlass.range_constexpr(NV):
                cute.autovec_copy(zero, _sm4(sm, warp, (32 * j + lane) * 4, D))
        if warp == 0:  # g16 once per CTA: read back per row by every warp, never held in registers
            for j in cutlass.range_constexpr(NV):
                col = (32 * j + lane) * 4
                cute.autovec_copy(_rnd16(_raw_f32(gaddr, Int64(col))), _smg(sg, 0, col, D))
        cute.arch.sync_threads()

        for row in cutlass.range(wid, M, nwarps):
            roff = Int64(row) * Int64(D)
            # ---- pass 1: the row sums
            ss = Float32(0.0)
            dt = Float32(0.0)
            da = Float32(0.0)
            db = Float32(0.0)
            kept = []
            for s0 in cutlass.range_constexpr(0, NV, SV):
                cute.arch.sync_warp()  # the loads of one batch are not hoisted above the previous batch's use
                xs, ds, as_ = _load_batch(ENTRY, SV, xaddr, dyaddr, aaddr, s0, roff, lane)
                xk, ak = (
                    [],
                    [],
                )  # RNE16(x) / RNE16(a) as bf16 (exact): what pass 2 reuses when the row is one batch
                for jj in cutlass.range_constexpr(SV):
                    if const_expr(jj > 0 and jj % _FENCE_V == 0):
                        cute.arch.sync_warp()  # the table reads of later vectors are not hoisted into the registers of the loads
                    xb = _rnd16(xs[jj])
                    xk.append(xb)
                    xv = _to_f32(xb)
                    if const_expr(ENTRY == 1):
                        for k in cutlass.range_constexpr(4):
                            ss = ss + xv[k] * xv[k]
                    else:
                        gv = _tab4(sg, 0, (32 * (s0 + jj) + lane) * 4, D)
                        dv = _to_f32(
                            ds[jj]
                        )  # bf16 -> fp32 is exact: converted per use, kept as bf16 (half the registers)
                        if const_expr(ENTRY == 4):
                            ab = _rnd16(as_[jj])
                            ak.append(ab)
                            av = _to_f32(ab)
                        for k in cutlass.range_constexpr(4):
                            u = gv[k] * dv[k]
                            dt = dt + u * xv[k]
                            if const_expr(ENTRY == 4):
                                da = da + av[k] * xv[k]
                                db = db + u * av[k]
                if const_expr(ONE):
                    kept = (xk, ds, ak)
            if const_expr(ENTRY == 1):
                ss = _bfly([ss])[0]
                r = _rsqrt_nr(ss * inv_n + eps)
                if lane == 0:
                    cute.make_ptr(Float32, o2addr + Int64(row) * 4, _GMEM, assumed_align=4).store(r)
            else:
                rp = cute.make_ptr(Float32, raddr + Int64(row) * 4, _GMEM, assumed_align=4)
                r = rp.load()
                if const_expr(ENTRY == 4):
                    dt, da, db = _bfly([dt, da, db])
                else:
                    dt = _bfly([dt])[0]
            # ---- pass 2: the outputs (and the gain-gradient accumulators)
            if const_expr(ENTRY in (2, 3)):
                b = r * r * r * dt * inv_n  # r^2 c with c = r mean(u x)
            elif const_expr(ENTRY == 4):
                r2 = r * r
                c = r * dt * inv_n
                A = r * da * inv_n
                B = db * inv_n
                q1 = r2 * r * (Float32(3.0) * A * c - B)
                q2 = r2 * c
                q3 = r2 * A
            for s0 in cutlass.range_constexpr(0, NV, SV):
                if const_expr(ONE):
                    xs, ds, as_ = kept
                else:
                    cute.arch.sync_warp()
                    xs, ds, as_ = _load_batch(ENTRY, SV, xaddr, dyaddr, aaddr, s0, roff, lane)
                for jj in cutlass.range_constexpr(SV):
                    if const_expr(jj > 0 and jj % _FENCE_V == 0):
                        cute.arch.sync_warp()
                    j = s0 + jj
                    col = Int64((32 * j + lane) * 4)
                    gv = _tab4(sg, 0, (32 * j + lane) * 4, D)
                    if const_expr(ONE):
                        xv = _to_f32(xs[jj])
                    else:
                        xv = xs[jj]
                        _rne(xv)
                    if const_expr(ENTRY != 1):
                        dv = _to_f32(ds[jj])
                    if const_expr(DG):
                        sa = _sm4(sm, warp, (32 * j + lane) * 4, D)
                        ac = cute.make_rmem_tensor((4,), Float32)
                        cute.autovec_copy(sa, ac)
                    if const_expr(ENTRY == 1):
                        o = cute.make_rmem_tensor((4,), Float32)
                        for k in cutlass.range_constexpr(4):
                            o[k] = (xv[k] * r) * gv[k]
                        _st_bf16(o, o1addr, roff + col)
                    elif const_expr(ENTRY in (2, 3)):
                        o = cute.make_rmem_tensor((4,), Float32)
                        for k in cutlass.range_constexpr(4):
                            o[k] = r * (gv[k] * dv[k]) - b * xv[k]
                            if const_expr(DG):
                                ac[k] = ac[k] + dv[k] * (xv[k] * r)
                        if const_expr(ENTRY == 2):
                            _st_f32_rne(
                                o, o1addr, roff + col
                            )  # the force-leg dx: RNE16 in its fp32 container
                        else:
                            cute.autovec_copy(ac, sa)
                            _st_f32(
                                o, o1addr, roff + col
                            )  # dxo: the unrounded piece (the caller rounds the sum)
                    else:
                        if const_expr(ONE):
                            av = _to_f32(as_[jj])
                        else:
                            av = as_[jj]
                            _rne(av)
                        o1 = cute.make_rmem_tensor((4,), Float32)
                        o2 = cute.make_rmem_tensor((4,), Float32)
                        for k in cutlass.range_constexpr(4):
                            u = gv[k] * dv[k]
                            p = r * av[k] - q3 * xv[k]  # r (a - A xh)
                            t1 = gv[k] * p
                            t2 = q1 * xv[k] - q2 * av[k] - q3 * u
                            o1[k] = t1
                            o2[k] = t2
                            ac[k] = ac[k] + dv[k] * p
                        cute.autovec_copy(ac, sa)
                        _st_bf16(o1, o1addr, roff + col)
                        _st_f32(o2, o2addr, roff + col)  # dx2: the unrounded piece
        if const_expr(DG):
            # ---- the CTA's gain partial: the 8 warps' accumulators summed in place in the finalize tree's shape,
            # ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)); ONE partial row per CTA
            cute.arch.sync_threads()
            for stage in cutlass.range_constexpr(3):
                step = 1 << stage
                if warp % (2 * step) == 0:
                    for j in cutlass.range_constexpr(NV):
                        col = (32 * j + lane) * 4
                        tv = cute.make_rmem_tensor((4,), Float32)
                        ov = cute.make_rmem_tensor((4,), Float32)
                        cute.autovec_copy(_sm4(sm, warp, col, D), tv)
                        cute.autovec_copy(_sm4(sm, warp + step, col, D), ov)
                        for k in cutlass.range_constexpr(4):
                            tv[k] = tv[k] + ov[k]
                        cute.autovec_copy(tv, _sm4(sm, warp, col, D))
                cute.arch.sync_threads()
            if warp == 0:
                poff = Int64(bidx) * Int64(D)
                for j in cutlass.range_constexpr(NV):
                    col = (32 * j + lane) * 4
                    tv = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(_sm4(sm, 0, col, D), tv)
                    cute.autovec_copy(tv, _fv(paddr, poff + Int64(col), 4, 16))


class _Finalize:
    """dg[c] = sum_p part[p, c] over the P per-CTA partial rows, UNROUNDED, in a fixed order: rows in blocks of 8 (a balanced
    tree each: the shape of a 64-row tree, whose lower three levels the row kernel's shared-memory
    reduction already did), the blocks summed in sequence. One CTA per 32 columns; its 32 row slices each reduce one block
    per pass (the loads of a pass are independent), then the 8 column threads add the 32 block sums in block order."""

    def __init__(self, d):
        self.d = d

    @cute.jit
    def __call__(self, mO: cute.Tensor, paddr: Int64, P: Int32, stream):
        self.kernel(mO, paddr, P).launch(
            grid=[self.d // _FIN_C, 1, 1],
            block=[_FIN_C // 4 * _FIN_S, 1, 1],
            smem=_FIN_S * _FIN_C * 4 + 64,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mO: cute.Tensor, paddr: Int64, P: Int32):
        D = self.d
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cv = tidx % (_FIN_C // 4)  # the 4-column vector of this thread
        sl = tidx // (_FIN_C // 4)  # its row slice
        col = Int64(bidx * _FIN_C + cv * 4)
        smem = cutlass.utils.SmemAllocator()
        sblk = smem.allocate_tensor(
            Float32, cute.make_layout((_FIN_S, _FIN_C), stride=(_FIN_C, 1)), byte_alignment=16
        )
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0.0)
        nblk = (P + (_FIN_B - 1)) // _FIN_B
        for base in cutlass.range(0, nblk, _FIN_S):
            blk = base + sl
            vals = []
            for i in cutlass.range_constexpr(_FIN_B):
                idx = blk * _FIN_B + i
                v = cute.make_rmem_tensor((4,), Float32)
                v.fill(0.0)
                if idx < P:
                    cute.autovec_copy(_fv(paddr, Int64(idx) * Int64(D) + col, 4, 16), v)
                vals.append(v)
            tot = cute.make_rmem_tensor((4,), Float32)
            for k in cutlass.range_constexpr(4):
                tot[k] = _tree_sum([vals[i][k] for i in range(_FIN_B)])
            cute.autovec_copy(
                tot,
                cute.make_tensor(sblk.iterator + (sl * _FIN_C + cv * 4), cute.make_layout((4,))),
            )
            cute.arch.sync_threads()
            if sl == 0:
                for t in cutlass.range_constexpr(_FIN_S):
                    if (base + t) < nblk:
                        for k in cutlass.range_constexpr(4):
                            acc[k] = acc[k] + sblk[t, cv * 4 + k]
            cute.arch.sync_threads()
        if sl == 0:
            cute.autovec_copy(
                acc,
                cute.make_tensor(mO.iterator + (bidx * _FIN_C + cv * 4), cute.make_layout((4,))),
            )


# ----------------------------------------------------------------------------------------------------------------
_cache = {}
_sm_count = {}


def _num_sms(dev):
    n = _sm_count.get(dev)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _sm_count[dev] = n
    return n


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _fake_vec():
    return make_fake_compact_tensor(Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16)


def _get_row(entry, d):
    key = ("row", entry, d)
    fn = _cache.get(key)
    if fn is None:
        z = Int64(0)
        fn = cute.compile(
            _RowKernel(entry, d),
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
            Float32(1e-6),
            _stream(),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def _get_fin(d):
    key = ("fin", d)
    fn = _cache.get(key)
    if fn is None:
        fn = cute.compile(
            _Finalize(d), _fake_vec(), Int64(0), Int32(1), _stream(), options="--enable-tvm-ffi"
        )
        _cache[key] = fn
    return fn


def _launch(entry, x, g, dy, ddx, ddg, rstd_in, o1, o2, dgout, has_ddg, eps):
    if has_ddg:  # the gain-cotangent terms of entry 4 are not computed
        raise ValueError(
            "rmsnorm_hidden sm100: has_ddg = 1 (entry 4 with a gain cotangent) is not supported"
        )
    M, D = x.shape
    dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
    grid = max(1, min((M + _WARPS - 1) // _WARPS, _num_sms(dev) * _CTAS_PER_SM))
    part = None
    paddr = 0
    if entry in (3, 4):
        part = torch.empty((grid, D), dtype=torch.float32, device=x.device)
        paddr = part.data_ptr()
    _get_row(entry, D)(
        g,
        x.data_ptr(),
        dy.data_ptr(),
        ddx.data_ptr(),
        ddg.data_ptr(),
        rstd_in.data_ptr(),
        o1.data_ptr(),
        o2.data_ptr(),
        paddr,
        M,
        grid,
        float(eps),
    )
    if part is not None:
        _get_fin(D)(dgout, paddr, grid)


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
    if e == 1:
        _launch(1, x, g, dy, ddx, ddg, rstd_in, y, rstd, None, 0, eps)
    elif e == 2:
        _launch(2, x, g, dy, ddx, ddg, rstd_in, dx, dx, None, 0, eps)
    elif e == 3:
        _launch(3, x, g, dyo, ddx, ddg, rstd_in, dxo, dxo, dgo, 0, eps)
    elif e == 4:
        _launch(4, x, g, dy, ddx, ddg, rstd_in, d_dy, dx2, dg2, hd, eps)
    else:
        raise ValueError(f"rmsnorm_hidden serves entries 1-4, got entry {e}")
