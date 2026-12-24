# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# RMSNorm double backward (fp32 opmath), ONE CuTe DSL row kernel for both norm kinds + one dg2 finalize.
#
#   row s = (m, h) of DH elements; x / ddx at m RS + h HS (+ c), dy / d_dy / dx2 at s DH (+ c); r = rstd[s]
#   c = r mean(u x), A = r mean(a x), B = mean(u a)      (u = g dy, a = ddx)
#   d_dy = r g (a - A r x)
#   dx2  = r^3 (3 A c - B) x - r^2 c a - r^2 A u
#   dg2  = sum_rows r dy (a - A r x)
#   (the ddg terms of has_ddg = 1 are not computed: run() refuses has_ddg = 1)
#
# Row kernel (persistent, one CTA per SM, warp specialised): a producer warp streams blocks of RPB consecutive rows
# (x, dy, ddx rows, one bulk copy each) into an NSTAGE-deep shared-memory ring (full / empty mbarriers, transaction
# counts); NCW consumer warps hold a row with T threads (NQ 4-element chunks per thread, SL = 32 NCW / T row slots, KS
# rows per slot per block), take the row sums (T-lane butterflies, then for T > 32 a double-buffered smem exchange
# behind one consumer barrier), release the stage and store d_dy / dx2 straight from registers. Blocks are walked
# grid-stride (static schedule: deterministic). dg2: per-thread fp32 column partials in registers -> smem -> slots
# summed in a fixed order -> one partial row per CTA; the finalize kernel (programmatic dependent launch) sums the CTA
# rows in a fixed order. No atomics anywhere.
#
# Specialised by constexprs derived from the shape only (row length class -> threads per row, chunks per thread, rows
# per block, ring depth); dtype-generic: row tensors are staged in their own dtype and converted to fp32 by _cvt_in,
# outputs rounded once by _st.
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

_GMEM = cute.AddressSpace.gmem
_POL_LAST = 0x14F0000000000000  # public CuTe L2 evict-last policy encoding


def _gview(dt, addr, eoff, n, align):
    p = cute.make_ptr(dt, addr + eoff * (dt.width // 8), _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _ld(dst, dt, addr, eoff, n, abytes):
    """dst (n,) fp32 <- n elements of dt in global memory at element offset eoff."""
    bits = min(n * dt.width, abytes * 8, 256)
    nv = bits // dt.width
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), dt, num_bits_per_copy=bits)
    buf = dst
    if const_expr(dt is not Float32):
        buf = cute.make_rmem_tensor((n,), dt)
    for q in range(n // nv):
        cute.copy(
            atom, _gview(dt, addr, eoff + q * nv, nv, bits // 8), cute.local_tile(buf, (nv,), (q,))
        )
    if const_expr(dt is not Float32):
        dst.store(buf.load().to(Float32))


def _cvt_in(dst, dt, ssrc):
    """dst (n,) fp32 <- smem chunk ssrc (n,) of dt."""
    if const_expr(dt is Float32):
        cute.autovec_copy(ssrc, dst)
    else:
        buf = cute.make_rmem_tensor(dst.shape, dt)
        cute.autovec_copy(ssrc, buf)
        dst.store(buf.load().to(Float32))


def _st(src, dt, addr, eoff, n):
    """n elements of dt at element offset eoff <- src (n,) fp32 (rounded once)."""
    bits = min(n * dt.width, 256)
    nv = bits // dt.width
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), dt, num_bits_per_copy=bits)
    buf = src
    if const_expr(dt is not Float32):
        buf = cute.make_rmem_tensor((n,), dt)
        buf.store(src.load().to(dt))
    for q in range(n // nv):
        cute.copy(
            atom, cute.local_tile(buf, (nv,), (q,)), _gview(dt, addr, eoff + q * nv, nv, bits // 8)
        )


def _st_stream(src, dt, addr, eoff, n):
    """Row-output store retained in L2 for the next training-step consumer."""
    bits = min(n * dt.width, 256)
    nv = bits // dt.width
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), dt, num_bits_per_copy=bits)
    buf = src
    if const_expr(dt is not Float32):
        buf = cute.make_rmem_tensor((n,), dt)
        buf.store(src.load().to(dt))
    for q in range(n // nv):
        cute.copy(
            atom,
            cute.local_tile(buf, (nv,), (q,)),
            _gview(dt, addr, eoff + q * nv, nv, bits // 8),
            cache_policy=Int64(_POL_LAST),
        )


_RN = cute.math.RoundingMode.NEAREST_EVEN


def _kahan(acc, cmp, j, term):
    """acc[j] += term with Kahan compensation in cmp[j] (explicit .rn adds: never reassociated / contracted)."""
    y = cute.math.add(term, -cmp[j], rounding=_RN)
    t = cute.math.add(acc[j], y, rounding=_RN)
    cmp[j] = cute.math.add(cute.math.add(t, -acc[j], rounding=_RN), -y, rounding=_RN)
    acc[j] = t


def _bfly(vals, width):
    o = width // 2
    while o >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
        o //= 2
    return vals


def _rs_reduce(vals, lane, width):
    """Reduce-scatter several independent lane sums while preserving each butterfly tree."""
    n = 1
    while n < len(vals):
        n *= 2
    vals = list(vals) + [Float32(0.0)] * (n - len(vals))
    off = width // 2
    while len(vals) > 1:
        half = len(vals) // 2
        hi = (lane & off) != 0
        nxt = []
        for q in range(half):
            keep = Float32(cutlass.select_(hi, vals[half + q], vals[q]))
            send = Float32(cutlass.select_(hi, vals[q], vals[half + q]))
            nxt.append(keep + cute.arch.shuffle_sync_bfly(send, offset=off))
        vals = nxt
        off //= 2
    v = vals[0]
    while off >= 1:
        v = v + cute.arch.shuffle_sync_bfly(v, offset=off)
        off //= 2
    return v, width // n


def _bulk(atom, src, dst, bar):
    """One bulk copy global -> shared completing on mbarrier bar."""
    cute.copy(atom, src, dst, mbar_ptr=bar)


def _issue_rows(DX, DH, RPB, blk, S, fdh, RS, HS, ARS, AHS, xaddr, aaddr, atom_x, sx, sa, bar):
    """One bulk copy per x / ddx row of block blk into a ring stage (row index clamped: in bounds, constant tx)."""
    for i in range(RPB):
        sc = cutlass.min(blk * RPB + i, S - 1)
        m, hh = divmod(sc, fdh)
        xo = Int64(m) * Int64(RS) + Int64(hh) * Int64(HS)
        ao = Int64(m) * Int64(ARS) + Int64(hh) * Int64(AHS)
        _bulk(atom_x, _gview(DX, xaddr, xo, DH, 16), cute.local_tile(sx, (DH,), (i,)), bar)
        _bulk(atom_x, _gview(DX, aaddr, ao, DH, 16), cute.local_tile(sa, (DH,), (i,)), bar)


def _issue_dy_rows(DY, DH, RPB, blk, S, dyaddr, atom_y, sd, bar):
    for i in range(RPB):
        sc = cutlass.min(blk * RPB + i, S - 1)
        _bulk(
            atom_y,
            _gview(DY, dyaddr, Int64(sc) * Int64(DH), DH, 16),
            cute.local_tile(sd, (DH,), (i,)),
            bar,
        )


class _Dbl:
    """The row kernel (see the header)."""

    VEC = 4  # elements per chunk (16 B of fp32 in smem and in global stores)

    def __init__(self, dt_x, dt_y, dh, t, nq, ks, ncw, nstage):
        self.dt_x, self.dt_y = dt_x, dt_y
        self.dh, self.t, self.nq, self.ks, self.ncw, self.nstage = dh, t, nq, ks, ncw, nstage
        self.nct = 32 * ncw
        self.nthr = self.nct + 32
        self.sl = self.nct // t
        self.rpb = self.sl * ks
        self.wpr = max(1, t // 32)
        self.nk = 3
        self.tx = self.rpb * dh * (2 * dt_x.width + dt_y.width) // 8

    def smem_bytes(self):
        ring = self.nstage * self.tx
        acc = 0  # the dg2 column partials reuse the ring after the main loop
        red = self.ks * self.nk * self.wpr * self.sl * 2 * 4 if self.wpr > 1 else 0
        return ring + acc + red + 2 * self.nstage * 8 + 1024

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
        H: Int32,
        RS: Int32,
        HS: Int32,
        ARS: Int32,
        AHS: Int32,
        S: Int32,
        nblk: Int32,
        XC: Int32,
        grid: Int32,
        stream,
    ):
        fdh = cute.fast_divmod_create_divisor_v2(H)
        self.kernel(
            mG,
            xaddr,
            dyaddr,
            aaddr,
            ddgaddr,
            raddr,
            o1addr,
            o2addr,
            paddr,
            fdh,
            RS,
            HS,
            ARS,
            AHS,
            S,
            nblk,
            XC,
        ).launch(
            grid=[grid, 1, 1],
            block=[self.nthr, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            min_blocks_per_mp=CTAS,
            cluster=[CLUSTER, 1, 1],
        )

    @cute.kernel
    def kernel(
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
        fdh: cute.FastDivmodDivisorV2,
        RS: Int32,
        HS: Int32,
        ARS: Int32,
        AHS: Int32,
        S: Int32,
        nblk: Int32,
        XC: Int32,
    ):
        DX, DY = self.dt_x, self.dt_y
        DH, T, NQ, KS, NCW, NST, NCT = (
            self.dh,
            self.t,
            self.nq,
            self.ks,
            self.ncw,
            self.nstage,
            self.nct,
        )
        SL, RPB, WPR, NK, VEC = self.sl, self.rpb, self.wpr, self.nk, self.VEC
        # the finalize (programmatic dependent) may launch at once: it reads the partials only after its wait
        cute.arch.griddepcontrol_launch_dependents()
        gaddr = mG.iterator.toint()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(tidx // 32)

        smem = cutlass.utils.SmemAllocator()
        bars = smem.allocate_array(Int64, 2 * NST, byte_alignment=8)
        sX = smem.allocate_tensor(DX, cute.make_layout((RPB * DH, NST)), byte_alignment=128)
        sD = smem.allocate_tensor(DY, cute.make_layout((RPB * DH, NST)), byte_alignment=128)
        sA = smem.allocate_tensor(DX, cute.make_layout((RPB * DH, NST)), byte_alignment=128)
        sRed = None
        if const_expr(WPR > 1):
            sRed = smem.allocate_tensor(
                Float32, cute.make_layout((KS * NK, WPR, SL, 2)), byte_alignment=16
            )

        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=bars,
            num_stages=NST,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NCW),
            tx_count=self.tx,
        )

        if warp == NCW:
            # ---------------- producer warp: one bulk copy per row and tensor into the ring
            atom_x = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), DX)
            atom_y = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), DY)
            pst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NST)
            blk = bidx
            while blk < nblk:
                pipe.producer_acquire(pst)
                bar = pipe.producer_get_barrier(pst)
                with cute.arch.elect_one():
                    if const_expr(RPB > 1):
                        if blk * RPB + RPB <= S:
                            # a whole block: dy (and x / ddx when their rows are contiguous) in one copy each
                            bo = Int64(blk) * Int64(RPB * DH)
                            _bulk(
                                atom_y,
                                _gview(DY, dyaddr, bo, RPB * DH, 16),
                                sD[None, pst.index],
                                bar,
                            )
                            if XC != 0:
                                _bulk(
                                    atom_x,
                                    _gview(DX, xaddr, bo, RPB * DH, 16),
                                    sX[None, pst.index],
                                    bar,
                                )
                                _bulk(
                                    atom_x,
                                    _gview(DX, aaddr, bo, RPB * DH, 16),
                                    sA[None, pst.index],
                                    bar,
                                )
                            else:
                                _issue_rows(
                                    DX,
                                    DH,
                                    RPB,
                                    blk,
                                    S,
                                    fdh,
                                    RS,
                                    HS,
                                    ARS,
                                    AHS,
                                    xaddr,
                                    aaddr,
                                    atom_x,
                                    sX[None, pst.index],
                                    sA[None, pst.index],
                                    bar,
                                )
                        else:
                            _issue_rows(
                                DX,
                                DH,
                                RPB,
                                blk,
                                S,
                                fdh,
                                RS,
                                HS,
                                ARS,
                                AHS,
                                xaddr,
                                aaddr,
                                atom_x,
                                sX[None, pst.index],
                                sA[None, pst.index],
                                bar,
                            )
                            _issue_dy_rows(
                                DY, DH, RPB, blk, S, dyaddr, atom_y, sD[None, pst.index], bar
                            )
                    else:
                        _issue_rows(
                            DX,
                            DH,
                            RPB,
                            blk,
                            S,
                            fdh,
                            RS,
                            HS,
                            ARS,
                            AHS,
                            xaddr,
                            aaddr,
                            atom_x,
                            sX[None, pst.index],
                            sA[None, pst.index],
                            bar,
                        )
                        _issue_dy_rows(
                            DY, DH, RPB, blk, S, dyaddr, atom_y, sD[None, pst.index], bar
                        )
                pst.advance()
                blk = blk + gdim
        else:
            # ---------------- consumer warps
            slot = tidx // T
            t = tidx - slot * T
            lane = tidx % 32
            wr = t // 32
            inv_n = Float32(1.0 / DH)
            ch = [q * T + t for q in range(NQ)]  # this thread's 4-element chunks of a row
            fg = []
            acc = []
            cmp = []  # Kahan compensations of the dg2 column partials (a thread sums thousands of rows)
            for q in cutlass.range_constexpr(NQ):
                f = cute.make_rmem_tensor((VEC,), Float32)
                _ld(f, Float32, gaddr, Int64(ch[q] * VEC), VEC, 16)
                fg.append(f)
                a0 = cute.make_rmem_tensor((VEC,), Float32)
                a0.fill(0.0)
                acc.append(a0)
                if const_expr(SL > 1):
                    c0 = cute.make_rmem_tensor((VEC,), Float32)
                    c0.fill(0.0)
                    cmp.append(c0)
            fx = [[cute.make_rmem_tensor((VEC,), Float32) for q in range(NQ)] for k in range(KS)]
            fd = [[cute.make_rmem_tensor((VEC,), Float32) for q in range(NQ)] for k in range(KS)]
            fa = [[cute.make_rmem_tensor((VEC,), Float32) for q in range(NQ)] for k in range(KS)]
            rn = cute.make_rmem_tensor((KS,), Float32)
            rc = cute.make_rmem_tensor((KS,), Float32)
            for k in cutlass.range_constexpr(KS):
                sr = cutlass.min(bidx * RPB + k * SL + slot, S - 1)
                rn[k] = cute.make_ptr(Float32, raddr + Int64(sr) * 4, _GMEM, assumed_align=4).load()
            cst = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NST)
            blk = bidx
            it = Int32(0)
            while blk < nblk:  # CTA-uniform trip count (the producer walks the same blocks)
                nb = blk + gdim
                for k in cutlass.range_constexpr(KS):
                    rc[k] = rn[k]
                    sr = cutlass.min(
                        nb * RPB + k * SL + slot, S - 1
                    )  # next block's r, one block ahead
                    rn[k] = cute.make_ptr(
                        Float32, raddr + Int64(sr) * 4, _GMEM, assumed_align=4
                    ).load()
                pipe.consumer_wait(cst)
                for k in cutlass.range_constexpr(KS):
                    rb = (k * SL + slot) * (DH // VEC)
                    for q in cutlass.range_constexpr(NQ):
                        _cvt_in(
                            fx[k][q],
                            DX,
                            cute.local_tile(sX[None, cst.index], (VEC,), (rb + ch[q],)),
                        )
                        _cvt_in(
                            fd[k][q],
                            DY,
                            cute.local_tile(sD[None, cst.index], (VEC,), (rb + ch[q],)),
                        )
                        _cvt_in(
                            fa[k][q],
                            DX,
                            cute.local_tile(sA[None, cst.index], (VEC,), (rb + ch[q],)),
                        )
                # ---- per-thread partial row sums (they consume every staged value before the release)
                part = []
                for k in cutlass.range_constexpr(KS):
                    sc_ = Float32(0.0)
                    sa_ = Float32(0.0)
                    sb_ = Float32(0.0)
                    for q in cutlass.range_constexpr(NQ):
                        for j in cutlass.range_constexpr(VEC):
                            xv = fx[k][q][j]
                            dv = fd[k][q][j]
                            av = fa[k][q][j]
                            u = fg[q][j] * dv
                            sc_ = sc_ + u * xv
                            sa_ = sa_ + av * xv
                            sb_ = sb_ + u * av
                    part.append(sc_)
                    part.append(sa_)
                    part.append(sb_)
                cute.arch.sync_warp()
                pipe.consumer_release(cst)
                cst.advance()
                rv, grp = _rs_reduce(part, lane, min(T, 32))
                if const_expr(WPR > 1):
                    buf = it % 2
                    if lane % grp == 0:
                        q = lane // grp
                        if q < KS * NK:
                            sRed[q, wr, slot, buf] = rv
                    cute.arch.barrier(barrier_id=1, number_of_threads=NCT)
                    part = []
                    for q in cutlass.range_constexpr(KS * NK):
                        tot = sRed[q, 0, slot, buf]
                        for w in cutlass.range_constexpr(1, WPR):
                            tot = tot + sRed[q, w, slot, buf]
                        part.append(tot)
                    it = it + 1
                else:
                    base = (lane // T) * T
                    part = [cute.arch.shuffle_sync(rv, base + q * grp) for q in range(KS * NK)]
                # ---- outputs
                for k in cutlass.range_constexpr(KS):
                    s = blk * RPB + k * SL + slot
                    r = rc[k]
                    r2 = r * r
                    c = r * (part[NK * k] * inv_n)
                    A = r * (part[NK * k + 1] * inv_n)
                    B = part[NK * k + 2] * inv_n
                    K3 = (Float32(3.0) * A * c - B) * r2 * r
                    C2 = r2 * c
                    A2 = r2 * A
                    Ar = A * r
                    oo = Int64(s) * Int64(DH)
                    if s < S:
                        for q in cutlass.range_constexpr(NQ):
                            out = cute.make_rmem_tensor((VEC,), Float32)
                            for j in cutlass.range_constexpr(VEC):
                                xv = fx[k][q][j]
                                dv = fd[k][q][j]
                                av = fa[k][q][j]
                                gj = fg[q][j]
                                pa = av - Ar * xv
                                t1 = (r * gj) * pa
                                out[j] = t1
                                term = (r * dv) * pa
                                if const_expr(SL == 1):
                                    acc[q][j] = acc[q][j] + term
                                else:
                                    _kahan(acc[q], cmp[q], j, term)
                            _st_stream(out, DY, o1addr, oo + Int64(ch[q] * VEC), VEC)
                            for j in cutlass.range_constexpr(VEC):
                                xv = fx[k][q][j]
                                dv = fd[k][q][j]
                                av = fa[k][q][j]
                                gj = fg[q][j]
                                t2 = K3 * xv - C2 * av - A2 * (gj * dv)
                                out[j] = t2
                            _st_stream(out, DY, o2addr, oo + Int64(ch[q] * VEC), VEC)
                blk = nb

            # ---- this CTA's dg2 partial: slots summed in a fixed order, one row of the workspace. With one slot,
            # each consumer thread already owns disjoint aligned vectors, so bypass the idle ring and its barriers.
            if const_expr(SL == 1):
                for q in cutlass.range_constexpr(NQ):
                    _st(acc[q], Float32, paddr, Int64(bidx) * Int64(DH) + Int64(ch[q] * VEC), VEC)
            else:
                sAcc = cute.make_tensor(
                    cute.recast_ptr(sX.iterator, dtype=Float32), cute.make_layout((DH, SL))
                )
                cute.arch.barrier(barrier_id=2, number_of_threads=NCT)
                for q in cutlass.range_constexpr(NQ):
                    for j in cutlass.range_constexpr(VEC):
                        acc[q][j] = acc[q][j] - cmp[q][j]
                    cute.autovec_copy(acc[q], cute.local_tile(sAcc[None, slot], (VEC,), (ch[q],)))
                cute.arch.barrier(barrier_id=2, number_of_threads=NCT)
                for q in cutlass.range_constexpr((DH + NCT - 1) // NCT):
                    col = tidx + q * NCT
                    if col < DH:
                        tot = sAcc[col, 0]
                        for w in cutlass.range_constexpr(1, SL):
                            tot = tot + sAcc[col, w]
                        cute.make_ptr(
                            Float32,
                            paddr + (Int64(bidx) * Int64(DH) + Int64(col)) * 4,
                            _GMEM,
                            assumed_align=4,
                        ).store(tot)


class _Fin:
    """dg2[c] = sum over the row kernel's CTA partial rows in a fixed order. A CTA takes CW columns
    per partial row); its NW warps x 32 lanes split the rows (lane p of warp w sums rows w 32 + p + k NW 32), a warp
    butterfly and an in-order sum over the warps finish the column."""

    NW = 5

    def __init__(self, dh, dt_g):
        self.dh, self.dt_g = dh, dt_g
        q = max(1, (dh + 159) // 160)
        self.cw = 1 << ((q - 1).bit_length())

    @cute.jit
    def __call__(self, paddr: Int64, mDg: cute.Tensor, nrows: Int32, stream):
        self.kernel(paddr, mDg, nrows).launch(
            grid=[self.dh // self.cw, 1, 1],
            block=[32 * self.NW, 1, 1],
            smem=self.NW * self.cw * 4 + 64,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, paddr: Int64, mDg: cute.Tensor, nrows: Int32):
        DH, CW, NW = self.dh, self.cw, self.NW
        dgaddr = mDg.iterator.toint()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        sP = smem.allocate_tensor(Float32, cute.make_layout((CW, NW)), byte_alignment=16)
        col = bidx * CW
        a = cute.make_rmem_tensor((CW,), Float32)
        a.fill(0.0)
        b = cute.make_rmem_tensor((CW,), Float32)
        # the row kernel's partials are complete and visible past this wait (every thread)
        cute.arch.griddepcontrol_wait()
        for p in cutlass.range(tidx, nrows, 32 * NW, unroll=4):
            _ld(b, Float32, paddr, Int64(p) * Int64(DH) + Int64(col), CW, 32)
            for j in cutlass.range_constexpr(CW):
                a[j] = a[j] + b[j]
        v = _bfly([a[j] for j in range(CW)], 32)
        if lane == 0:
            for j in cutlass.range_constexpr(CW):
                sP[j, warp] = v[j]
        cute.arch.barrier()
        if tidx < CW:
            tot = sP[tidx, 0]
            for w in cutlass.range_constexpr(1, NW):
                tot = tot + sP[tidx, w]
            o = cute.make_rmem_tensor((1,), Float32)
            o[0] = tot
            _st(o, self.dt_g, dgaddr, Int64(col + tidx), 1)


# ---------------------------------------------------------------------------------------------------------- host
NCW_MIN = 8  # consumer warps
STAGE_ELEMS = (
    2048  # row elements per tensor per ring stage (rows per block = max(slots, this / DH))
)
SMEM_RING = 216 * 1024  # ring bytes per SM
NST_MAX = 5  # best measured depth for the production memory stream
CTAS = 1  # CTAs per SM (the ring is split between them)
CLUSTER = 2  # launch scheduling cluster; the padded CTAs contribute zero workspace rows

_cache = {}
_nsm = {}
_ws = {}


def _geom(dh):
    """(T, NQ, NCW): T threads per row (a power of two <= 32, or whole warps), NQ 4-element chunks per thread, NCW
    consumer warps (whole rows per CTA pass)."""
    q = dh // 4
    if q <= 32:
        return q, 1, NCW_MIN
    w = q // 32
    nq = 1
    while (w % nq != 0) or (w // nq > NCW_MIN):
        nq += 1
    if nq > 4:  # rows of an odd number of warps: one chunk per thread, one warp per 32 chunks
        nq = 1
    t = 32 * (w // nq)
    ncw = max(NCW_MIN, t // 32)
    while (32 * ncw) % t != 0:
        ncw += 1
    return t, nq, ncw


def _fake_vec():
    return make_fake_compact_tensor(Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16)


def _num_sms(dev):
    n = _nsm.get(dev)
    if n is None:
        n = _nsm[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


def _row_fn(dh):
    key = ("row", dh)
    ent = _cache.get(key)
    if ent is None:
        t, nq, ncw = _geom(dh)
        sl = 32 * ncw // t
        ks = max(1, STAGE_ELEMS // dh // sl)
        stage = sl * ks * dh * 12
        nst = max(2, min(NST_MAX, SMEM_RING // CTAS // stage))
        op = _Dbl(Float32, Float32, dh, t, nq, ks, ncw, nst)
        z = Int64(0)
        i = Int32(1)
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
            i,
            i,
            i,
            i,
            i,
            i,
            i,
            i,
            i,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        ent = (fn, op.rpb)
        _cache[key] = ent
    return ent


def _fin_fn(dh):
    key = ("fin", dh)
    fn = _cache.get(key)
    if fn is None:
        fn = cute.compile(
            _Fin(dh, Float32),
            Int64(0),
            _fake_vec(),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def _workspace(dev, n):
    w = _ws.get(dev)
    if w is None or w.numel() < n:
        w = _ws[dev] = torch.empty((n,), dtype=torch.float32, device=dev)
    return w


def run(dy, x, g, ddx, ddg, rstd, eps, has_ddg, d_dy, dx2, dg2):
    del eps  # r is the given rstd (the forward's saved fp32 r)
    if int(has_ddg):
        raise ValueError("rmsnorm_double_backward_high_precision: has_ddg = 1 is not supported")
    M, H, DH = x.shape
    S = M * H
    RS, HS = x.stride(0), x.stride(1)
    ARS, AHS = ddx.stride(0), ddx.stride(1)
    dev = x.device
    fn, rpb = _row_fn(DH)
    nblk = (S + rpb - 1) // rpb
    grid = max(1, min(nblk, _num_sms(dev) * CTAS))
    grid = ((grid + CLUSTER - 1) // CLUSTER) * CLUSTER
    ws = _workspace(dev, grid * DH)
    # x / ddx rows contiguous (row s at s DH): whole blocks are one bulk copy per tensor
    xc = int(HS == DH and RS == H * DH and AHS == DH and ARS == H * DH)
    fn(
        g,
        x.data_ptr(),
        dy.data_ptr(),
        ddx.data_ptr(),
        ddg.data_ptr(),
        rstd.data_ptr(),
        d_dy.data_ptr(),
        dx2.data_ptr(),
        ws.data_ptr(),
        H,
        RS,
        HS,
        ARS,
        AHS,
        S,
        nblk,
        xc,
        grid,
    )
    _fin_fn(DH)(ws.data_ptr(), dg2, grid)
