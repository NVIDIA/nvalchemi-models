# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""bf16-backbone RMSNorm (head kind) for A100: forward / force-leg backward / outer backward / double backward, CuTe DSL.

One row kernel per entry (entry / DH / has_ddg / lanes-per-row / gating are constexprs, M / H / strides runtime): LPR lanes own one (token, head) row,
4-element (8-byte) chunks per lane; the row offsets advance incrementally (64-bit) through the strided fused-QKV view and the next row group is prefetched
into registers; output rows are stored with an L2 evict_last cache policy. Row sums use exact fp32 products, fp32 4-term groups combined in fp64 and an fp64 butterfly. The gain gradients (entries 3 / 4) are
accumulated per lane in fp64 over every row the lane visits, reduced per CTA in a fixed order into an fp64 partial row, and a small finalize kernel sums
the CTA partials in a fixed order (deterministic).

Gated reads (force / outer backward: dy gates x and rstd; double backward without ddg: ddx gates x, dy and rstd): the gate tensor runs two row
groups ahead and the other inputs one group ahead, both issued at the top of the iteration before the current group is unpacked. A row whose gate is
all zero (+-0) has exactly-zero outputs and contributes 0 to the gain gradient (force / outer: u = 0, c = 0; double backward: a = 0, so A = B = 0 and
pa = 0), so its other inputs are not read and zeros stand in for them (the same arithmetic then gives the same zeros); a full-warp double-backward
row with a zero gate skips the row math and stores its exact zeros."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint32, const_expr


class RmsNormHead:
    def __init__(
        self,
        entry: int,
        dh: int,
        hd: int,
        lpr: int,
        warps: int,
        cps: int,
        skip: bool,
        regcap: bool,
        evf: bool = False,
        narrow: bool = False,
        grouped: bool = False,
        ordinary: bool = False,
    ):
        self.entry, self.dh, self.hd, self.lpr, self.warps, self.cps, self.regcap = (
            entry,
            dh,
            hd,
            lpr,
            warps,
            cps,
            regcap,
        )
        self.idx_type = Int32 if narrow else Int64
        self.grouped, self.ordinary = grouped, ordinary
        # small problems (whole traffic about the L2 size): inputs loaded evict_first so the L2 keeps the dirty output lines
        self.evf = evf
        # gated reads: entries 2 / 3 (dy gates x and rstd) or 4 without ddg (ddx gates x, dy and rstd)
        self.skip = skip and (entry in (2, 3) or (entry == 4 and hd == 0))
        self.fl = 16 if narrow else (4 if entry == 3 else 7)
        self.epl = dh // lpr
        self.nj = self.epl // 4
        self.rpw = 32 // lpr
        self.red = entry >= 3
        self.lpr_log = lpr.bit_length() - 1
        self.rpw_log = self.rpw.bit_length() - 1

    @cute.jit
    def __call__(
        self,
        mX,
        mG,
        mDY,
        mDDX,
        mDDG,
        mRstd,
        mY,
        mRo,
        mOut,
        mDdy,
        mPart,
        mGout,
        eps: Float32,
        nctas: Int32,
        stream,
    ):
        smem_bytes = self.dh * self.warps * 8 if const_expr(self.red) else 0
        if const_expr(self.entry == 1 and self.grouped):
            self.forward_groupcursor(mX, mG, mY, mRo, eps).launch(
                grid=[nctas, 1, 1], block=[self.warps * 32, 1, 1], stream=stream
            )
        elif const_expr(self.regcap):
            # register cap from the intended residency (cps CTAs per SM)
            self.kernel(mX, mG, mDY, mDDX, mDDG, mRstd, mY, mRo, mOut, mDdy, mPart, eps).launch(
                grid=[nctas, 1, 1],
                block=[self.warps * 32, 1, 1],
                smem=smem_bytes,
                stream=stream,
                min_blocks_per_mp=self.cps,
                preferred_smem_carveout=50,
            )
        else:
            self.kernel(mX, mG, mDY, mDDX, mDDG, mRstd, mY, mRo, mOut, mDdy, mPart, eps).launch(
                grid=[nctas, 1, 1], block=[self.warps * 32, 1, 1], smem=smem_bytes, stream=stream
            )
        if const_expr(self.red):
            self.finalize(mPart, mGout).launch(
                grid=[self.dh // 4, 1, 1], block=[256, 1, 1], smem=32 * 8, stream=stream
            )

    # ------------------------------------------------------------------------------------------ helpers
    @cute.jit
    def load_row(self, mT, frag, off):
        # off: element offset of the lane's first chunk; chunk j sits 4 * LPR elements further
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), mT.element_type, num_bits_per_copy=4 * mT.element_type.width
        )
        for j in cutlass.range_constexpr(self.nj):
            o = cute.assume(off + j * 4 * self.lpr, divby=4)
            if const_expr(self.evf):
                cute.copy(
                    atom,
                    cute.make_tensor(mT.iterator + o, cute.make_layout(4)),
                    frag[None, j],
                    cache_policy=Int64(_L2_EVICT_FIRST),
                )
            elif const_expr(self.entry == 3 or self.ordinary):
                cute.autovec_copy(
                    cute.make_tensor(mT.iterator + o, cute.make_layout(4)), frag[None, j]
                )
            else:
                cute.copy(
                    atom,
                    cute.make_tensor(mT.iterator + o, cute.make_layout(4)),
                    frag[None, j],
                    cache_policy=Int64(_L2_EVICT_LAST),
                )

    @cute.jit
    def store_row(self, frag, mT, off):
        # output rows are stored with an L2 evict_last policy: the dirty output lines outlive the streamed (evict_normal) input lines in L2,
        # so fewer of them are written back while the kernel runs
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), mT.element_type, num_bits_per_copy=4 * mT.element_type.width
        )
        for j in cutlass.range_constexpr(self.nj):
            o = cute.assume(off + j * 4 * self.lpr, divby=4)
            cute.copy(
                atom,
                frag[None, j],
                cute.make_tensor(mT.iterator + o, cute.make_layout(4)),
                cache_policy=Int64(_L2_EVICT_LAST),
            )

    @cute.jit
    def load_gate(self, mDY, mDDX, frag, ox, oc):
        if const_expr(self.entry == 4):
            self.load_row(mDDX, frag, ox)
        else:
            self.load_row(mDY, frag, oc)

    @cute.jit
    def load_deps(self, mX, mDY, fx, fdy, ox, oc):
        self.load_row(mX, fx, ox)
        if const_expr(self.entry == 4):
            self.load_row(mDY, fdy, oc)

    @cute.jit
    def gate_flag(self, frag, rsub):
        # True iff some element of the lane's row (LPR lanes) is nonzero (+-0 count as zero); warp-collective
        w = cute.recast_tensor(frag, Uint32)
        o = w[0, 0] | w[1, 0]
        for j in cutlass.range_constexpr(1, self.nj):
            o = o | w[0, j] | w[1, j]
        nz = (o & Uint32(0x7FFF7FFF)) != Uint32(0)
        mask = Uint32(cute.arch.vote_ballot_sync(nz))
        res = mask != Uint32(0)
        if const_expr(self.lpr < 32):
            res = ((mask >> Uint32(rsub * self.lpr)) & Uint32((1 << self.lpr) - 1)) != Uint32(0)
        return res

    @cute.jit
    def unpack(self, frag):
        # bf16 (4, NJ) -> fp32 (4, NJ): element 2i is the low half of word i, 2i+1 the high half
        rw = cute.recast_tensor(frag, Uint32)
        out = cute.make_rmem_tensor((4, self.nj), Float32)
        for j in cutlass.range_constexpr(self.nj):
            for i in cutlass.range_constexpr(2):
                w = rw[i, j]
                out[2 * i, j] = (w << 16).bitcast(Float32)
                out[2 * i + 1, j] = (w & Uint32(0xFFFF0000)).bitcast(Float32)
        return out

    @cute.jit
    def load_gain(self, mV, l):  # noqa: E741
        gr = cute.make_rmem_tensor((4, self.nj), Float32)
        for j in cutlass.range_constexpr(self.nj):
            cute.autovec_copy(cute.local_tile(mV, (4,), (j * self.lpr + l,)), gr[None, j])
        g16 = cute.make_rmem_tensor((4, self.nj), Float32)
        for j in cutlass.range_constexpr(self.nj):
            for k in cutlass.range_constexpr(4):
                g16[k, j] = Float32(BFloat16(gr[k, j]))
        return g16

    @cute.jit
    def row_sum(self, t):
        # t (4, NJ) fp32 terms -> fp32 4-term groups, fp64 combine, fp64 butterfly over the row's lanes
        s = Float64(((t[0, 0] + t[1, 0]) + t[2, 0]) + t[3, 0])
        for j in cutlass.range_constexpr(1, self.nj):
            s = s + Float64(((t[0, j] + t[1, j]) + t[2, j]) + t[3, j])
        return s

    @cute.jit
    def row_sum32(self, t):
        s = ((t[0, 0] + t[1, 0]) + t[2, 0]) + t[3, 0]
        for j in cutlass.range_constexpr(1, self.nj):
            s = s + (((t[0, j] + t[1, j]) + t[2, j]) + t[3, j])
        return s

    @cute.jit
    def bfly(self, s):
        for o in cutlass.range_constexpr(self.lpr_log):
            s = s + cute.arch.shuffle_sync_bfly(s, offset=self.lpr >> (o + 1))
        return s

    @cute.kernel
    def forward_groupcursor(
        self, mX: cute.Tensor, mG: cute.Tensor, mY: cute.Tensor, mRo: cute.Tensor, eps: Float32
    ):
        # H % RPW == 0: a warp's row group cannot straddle a token. Its
        # token/head cursor is uniform; only lane_delta varies per subrow.
        LPR, NJ, RPW, DH = self.lpr, self.nj, self.rpw, self.dh
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp, lane = tidx // 32, tidx % 32
        l, rsub = lane % LPR, lane // LPR  # noqa: E741
        M, H = mX.shape[0], mX.shape[1]
        RS, HS = self.idx_type(mX.stride[0]), self.idx_type(mX.stride[1])
        n_rows = M * H
        n_groups = n_rows // RPW
        gw = cute.arch.make_warp_uniform(bidx * self.warps + warp)
        total_w = cute.arch.make_warp_uniform(gdim * self.warps)
        row0 = cute.arch.make_warp_uniform(gw * RPW)
        step = cute.arch.make_warp_uniform(total_w * RPW)
        m0 = cute.arch.make_warp_uniform(row0 // H)
        h0 = cute.arch.make_warp_uniform(row0 - m0 * H)
        dq = cute.arch.make_warp_uniform(step // H)
        dr = cute.arch.make_warp_uniform(step - dq * H)
        inc_a = self.idx_type(dq) * RS + self.idx_type(dr) * HS
        inc_w = RS - self.idx_type(H) * HS
        offbase = self.idx_type(m0) * RS + self.idx_type(h0) * HS
        lane_delta = self.idx_type(rsub) * HS + self.idx_type(4 * l)
        mRo1 = cute.make_tensor(mRo.iterator, cute.make_layout(n_rows))
        g16 = self.load_gain(mG, l)
        bx = cute.make_rmem_tensor((4, NJ), BFloat16)
        bx.fill(0.0)
        if row0 < n_rows:
            self.load_row(mX, bx, offbase + lane_delta)
        for grp in cutlass.range(gw, n_groups, total_w):
            row0 = cute.arch.make_warp_uniform(grp * RPW)
            xf = self.unpack(bx)
            offbase = offbase + inc_a
            h0 = h0 + dr
            if h0 >= H:
                h0 = h0 - H
                offbase = offbase + inc_w
            if row0 + step < n_rows:
                self.load_row(mX, bx, offbase + lane_delta)
            else:
                bx.fill(0.0)
            t = cute.make_rmem_tensor((4, NJ), Float32)
            for j in cutlass.range_constexpr(NJ):
                for k in cutlass.range_constexpr(4):
                    t[k, j] = xf[k, j] * xf[k, j]
            s = self.bfly(self.row_sum32(t))
            v = cute.fma(s, Float32(1.0 / DH), eps)
            r = cute.math.rsqrt(v, fastmath=True)
            ry = cute.make_rmem_tensor((4, NJ), BFloat16)
            for j in cutlass.range_constexpr(NJ):
                for k in cutlass.range_constexpr(4):
                    ry[k, j] = BFloat16((xf[k, j] * r) * g16[k, j])
            offy = self.idx_type(row0 + rsub) * DH + self.idx_type(4 * l)
            self.store_row(ry, mY, offy)
            if l == 0:
                mRo1[row0 + rsub] = r

    @cute.jit
    def gated_loop23(
        self,
        mX,
        mDY,
        mRs,
        mOut,
        g16,
        acc,
        row,
        offx,
        h,
        step,
        dr,
        inc_a,
        inc_w,
        n_rows,
        n_groups,
        gw,
        total_w,
        l,  # noqa: E741
        rsub,
        inv_dh,
    ):
        # entries 2 / 3: dy (contiguous) runs two row groups ahead, x and rstd one group ahead and only for rows whose dy is not all zero;
        # one strided cursor (offx, h) tracks the x row of the next group, contiguous offsets come from the row index
        LPR, NJ, DH, E = self.lpr, self.nj, self.dh, self.entry
        H = mX.shape[1]
        d0 = cute.make_rmem_tensor((4, NJ), BFloat16)
        d1 = cute.make_rmem_tensor((4, NJ), BFloat16)
        d2 = cute.make_rmem_tensor((4, NJ), BFloat16)
        x0 = cute.make_rmem_tensor((4, NJ), BFloat16)
        x1 = cute.make_rmem_tensor((4, NJ), BFloat16)
        d0.fill(0.0)
        d1.fill(0.0)
        x0.fill(0.0)
        r0 = Float32(0.0)
        r1 = Float32(0.0)
        if row < n_rows:
            self.load_row(mDY, d0, self.idx_type(row) * DH + self.idx_type(4 * l))
        if row + step < n_rows:
            self.load_row(mDY, d1, self.idx_type(row + step) * DH + self.idx_type(4 * l))
        if self.gate_flag(d0, rsub):
            self.load_row(mX, x0, offx)
            r0 = mRs[row]
        offx = offx + inc_a
        h = h + dr
        if h >= H:
            h = h - H
            offx = offx + inc_w
        for grp in cutlass.range(gw, n_groups, total_w):
            d2.fill(0.0)
            if row + 2 * step < n_rows:
                self.load_row(mDY, d2, self.idx_type(row + 2 * step) * DH + self.idx_type(4 * l))
            x1.fill(0.0)
            r1 = Float32(0.0)
            if self.gate_flag(d1, rsub):
                self.load_row(mX, x1, offx)
                r1 = mRs[row + step]
            offx = offx + inc_a
            h = h + dr
            if h >= H:
                h = h - H
                offx = offx + inc_w
            valid = row < n_rows
            offc = self.idx_type(row) * DH + self.idx_type(4 * l)
            xf = self.unpack(x0)
            dyf = self.unpack(d0)
            r = r0
            rd = Float64(r)
            sd = Float64(0.0)
            for j in cutlass.range_constexpr(NJ):
                t0 = (g16[0, j] * dyf[0, j]) * xf[0, j]
                t1 = (g16[1, j] * dyf[1, j]) * xf[1, j]
                t2 = (g16[2, j] * dyf[2, j]) * xf[2, j]
                t3 = (g16[3, j] * dyf[3, j]) * xf[3, j]
                if const_expr(j == 0):
                    sd = Float64(((t0 + t1) + t2) + t3)
                else:
                    sd = sd + Float64(((t0 + t1) + t2) + t3)
            if const_expr(E == 3):
                # gain-gradient FMAs fill the fp64 shuffle dependency slots
                for o in cutlass.range_constexpr(self.lpr_log):
                    peer = cute.arch.shuffle_sync_bfly(sd, offset=LPR >> (o + 1))
                    if const_expr(o < 4):
                        for j in cutlass.range_constexpr(NJ):
                            acc[o, j] = cute.fma(Float64(dyf[o, j] * xf[o, j]), rd, acc[o, j])
                    sd = sd + peer
                for k in cutlass.range_constexpr(self.lpr_log, 4):
                    for j in cutlass.range_constexpr(NJ):
                        acc[k, j] = cute.fma(Float64(dyf[k, j] * xf[k, j]), rd, acc[k, j])
            else:
                sd = self.bfly(sd)
            c = Float32(sd * inv_dh * rd)
            if const_expr(E == 2):
                rb = cute.make_rmem_tensor((4, NJ), BFloat16)
                for j in cutlass.range_constexpr(NJ):
                    for k in cutlass.range_constexpr(4):
                        rb[k, j] = BFloat16(cute.fma(-(xf[k, j] * r), c, g16[k, j] * dyf[k, j]) * r)
                ro = self.unpack(rb)
                if valid:
                    self.store_row(ro, mOut, offc)
            else:
                cr = c * r
                ro = cute.make_rmem_tensor((4, NJ), Float32)
                for j in cutlass.range_constexpr(NJ):
                    for k in cutlass.range_constexpr(4):
                        ro[k, j] = cute.fma(-xf[k, j], cr, g16[k, j] * dyf[k, j]) * r
                if valid:
                    self.store_row(ro, mOut, offc)
            d0.store(d1.load())
            d1.store(d2.load())
            x0.store(x1.load())
            r0 = r1
            row = row + step

    # ------------------------------------------------------------------------------------------ main kernel
    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY,
        mDDX,
        mDDG,
        mRstd,
        mY,
        mRo,
        mOut,
        mDdy,
        mPart,
        eps: Float32,
    ):
        LPR, NJ, RPW, DH = self.lpr, self.nj, self.rpw, self.dh
        E = self.entry
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = tidx // 32
        lane = tidx % 32
        l = lane % LPR  # noqa: E741
        rsub = lane // LPR
        M = mX.shape[0]
        H = mX.shape[1]
        RS = self.idx_type(mX.stride[0])
        HS = self.idx_type(mX.stride[1])
        n_rows = M * H
        n_groups = (n_rows + RPW - 1) // RPW
        gw = bidx * self.warps + warp
        total_w = gdim * self.warps

        # per-lane columns: col(j, k) = j * 4 * LPR + 4 * l + k
        g16 = self.load_gain(mG, l)
        q16 = None
        if const_expr(E == 4 and self.hd == 1):
            q16 = self.load_gain(mDDG, l)
        smem = cutlass.utils.SmemAllocator()
        sbuf = None
        if const_expr(self.red):
            sbuf = smem.allocate_tensor(
                Float64, cute.make_layout((DH, self.warps)), byte_alignment=16
            )
        acc = None
        if const_expr(self.red):
            acc = cute.make_rmem_tensor((4, NJ), Float64)
            acc.fill(0.0)

        # row bookkeeping: row = m * H + h advances by `step` rows per iteration; the strided offset advances by inc_a (+ inc_w when h wraps)
        row = gw * RPW + rsub
        m = row // H
        h = row - m * H
        step = total_w * RPW
        dq = step // H
        dr = step - dq * H
        inc_a = self.idx_type(dq) * RS + self.idx_type(dr) * HS
        inc_w = RS - self.idx_type(H) * HS
        offx = self.idx_type(m) * RS + self.idx_type(h) * HS + self.idx_type(4 * l)
        offc = self.idx_type(row) * DH + self.idx_type(4 * l)
        inc_c = self.idx_type(step) * DH
        inv_dh = 1.0 / DH
        mRs = None
        if const_expr(E >= 2):
            mRs = cute.make_tensor(mRstd.iterator, cute.make_layout(n_rows))
        mRo1 = None
        if const_expr(E == 1):
            mRo1 = cute.make_tensor(mRo.iterator, cute.make_layout(n_rows))

        bx = cute.make_rmem_tensor((4, NJ), BFloat16)
        bdy = cute.make_rmem_tensor((4, NJ), BFloat16) if const_expr(E >= 2) else None
        ba = cute.make_rmem_tensor((4, NJ), BFloat16) if const_expr(E == 4) else None
        br = Float32(0.0)
        bx.fill(0.0)
        if const_expr(E >= 2):
            bdy.fill(0.0)
        if const_expr(E == 4):
            ba.fill(0.0)
        if const_expr(self.skip and E != 4):
            self.gated_loop23(
                mX,
                mDY,
                mRs,
                mOut,
                g16,
                acc,
                row,
                offx,
                h,
                step,
                dr,
                inc_a,
                inc_w,
                n_rows,
                n_groups,
                gw,
                total_w,
                l,
                rsub,
                inv_dh,
            )
        else:
            # gated reads (entries 2 / 3: dy gates x and rstd; entry 4 without ddg: ddx gates x, dy and rstd). A row whose gate is all zero
            # has exactly-zero outputs, so its other inputs are not read: zeros stand in for them and the same arithmetic yields the same exact
            # zeros. The gate runs two row groups ahead of the compute cursor (g1: row + step, g2: row + 2 step), the other inputs one group
            # ahead (d1*, r1), and both are issued at the top of the iteration, before the current group is unpacked.
            SK = self.skip
            gcur = None
            g1 = None
            g2 = None
            d1x = None
            d1y = None
            nz0 = row < n_rows
            nz1 = row < n_rows
            r1 = Float32(0.0)
            off1 = offx
            offa = offx
            if const_expr(SK):
                gcur = ba if const_expr(E == 4) else bdy
                g1 = cute.make_rmem_tensor((4, NJ), BFloat16)
                g2 = cute.make_rmem_tensor((4, NJ), BFloat16)
                d1x = cute.make_rmem_tensor((4, NJ), BFloat16)
                g1.fill(0.0)
                g2.fill(0.0)
                d1x.fill(0.0)
                if const_expr(E == 4):
                    d1y = cute.make_rmem_tensor((4, NJ), BFloat16)
                    d1y.fill(0.0)
                # strided offsets: off1 of row + step, offa (with h) of row + 2 step
                off1 = offx + inc_a
                h = h + dr
                if h >= H:
                    h = h - H
                    off1 = off1 + inc_w
                offa = off1 + inc_a
                h = h + dr
                if h >= H:
                    h = h - H
                    offa = offa + inc_w
                if row < n_rows:
                    self.load_gate(mDY, mDDX, gcur, offx, offc)
                if row + step < n_rows:
                    self.load_gate(mDY, mDDX, g1, off1, offc + inc_c)
                nz0 = self.gate_flag(gcur, rsub)
                if nz0:
                    self.load_deps(mX, mDY, bx, bdy, offx, offc)
                    br = mRs[row]
            else:
                if row < n_rows:
                    self.load_row(mX, bx, offx)
                    if const_expr(E >= 2):
                        self.load_row(mDY, bdy, offc)
                        br = mRs[row]
                    if const_expr(E == 4):
                        self.load_row(mDDX, ba, offx)

            for grp in cutlass.range(gw, n_groups, total_w):
                if const_expr(SK):
                    g2.fill(0.0)
                    if row + 2 * step < n_rows:
                        self.load_gate(mDY, mDDX, g2, offa, offc + 2 * inc_c)
                    d1x.fill(0.0)
                    if const_expr(E == 4):
                        d1y.fill(0.0)
                    r1 = Float32(0.0)
                    nz1 = self.gate_flag(g1, rsub)
                    if nz1:
                        self.load_deps(mX, mDY, d1x, d1y, off1, offc + inc_c)
                        r1 = mRs[row + step]
                    off1 = offa
                    offa = offa + inc_a
                    h = h + dr
                    if h >= H:
                        h = h - H
                        offa = offa + inc_w
                valid = row < n_rows
                xf = self.unpack(bx)
                dyf = None
                af = None
                r = br
                if const_expr(E >= 2):
                    dyf = self.unpack(bdy)
                if const_expr(E == 4):
                    af = self.unpack(ba)
                row_c = row
                offc_c = offc
                live = nz0
                if const_expr(SK):
                    # the next group becomes current
                    gcur.store(g1.load())
                    g1.store(g2.load())
                    bx.store(d1x.load())
                    if const_expr(E == 4):
                        bdy.store(d1y.load())
                    br = r1
                    nz0 = nz1
                    row = row + step
                    offc = offc + inc_c
                else:
                    row = row + step
                    offc = offc + inc_c
                    offx = offx + inc_a
                    h = h + dr
                    if h >= H:
                        h = h - H
                        offx = offx + inc_w
                    if row < n_rows:
                        self.load_row(mX, bx, offx)
                        if const_expr(E >= 2):
                            self.load_row(mDY, bdy, offc)
                            br = mRs[row]
                        if const_expr(E == 4):
                            self.load_row(mDDX, ba, offx)
                    else:
                        bx.fill(0.0)
                        if const_expr(E >= 2):
                            bdy.fill(0.0)
                        if const_expr(E == 4):
                            ba.fill(0.0)

                if const_expr(E == 1):
                    t = cute.make_rmem_tensor((4, NJ), Float32)
                    for j in cutlass.range_constexpr(NJ):
                        for k in cutlass.range_constexpr(4):
                            t[k, j] = xf[k, j] * xf[k, j]
                    sd = self.bfly(self.row_sum32(t))
                    v = cute.fma(sd, Float32(inv_dh), eps)
                    r = cute.math.rsqrt(v, fastmath=True)
                    ry = cute.make_rmem_tensor((4, NJ), BFloat16)
                    for j in cutlass.range_constexpr(NJ):
                        for k in cutlass.range_constexpr(4):
                            ry[k, j] = BFloat16((xf[k, j] * r) * g16[k, j])
                    if valid:
                        self.store_row(ry, mY, offc_c)
                        if l == 0:
                            mRo1[row_c] = r
                elif const_expr(E == 2 or E == 3):
                    rd = Float64(r)
                    sd = Float64(0.0)
                    for j in cutlass.range_constexpr(NJ):
                        t0 = (g16[0, j] * dyf[0, j]) * xf[0, j]
                        t1 = (g16[1, j] * dyf[1, j]) * xf[1, j]
                        t2 = (g16[2, j] * dyf[2, j]) * xf[2, j]
                        t3 = (g16[3, j] * dyf[3, j]) * xf[3, j]
                        if const_expr(j == 0):
                            sd = Float64(((t0 + t1) + t2) + t3)
                        else:
                            sd = sd + Float64(((t0 + t1) + t2) + t3)
                    if const_expr(E == 3):
                        # Fill the fp64 shuffle dependency slots with independent
                        # gain-gradient FMAs without changing either reduction.
                        for o in cutlass.range_constexpr(self.lpr_log):
                            peer = cute.arch.shuffle_sync_bfly(sd, offset=LPR >> (o + 1))
                            if const_expr(o < 4):
                                for j in cutlass.range_constexpr(NJ):
                                    acc[o, j] = cute.fma(
                                        Float64(dyf[o, j] * xf[o, j]), rd, acc[o, j]
                                    )
                            sd = sd + peer
                        for k in cutlass.range_constexpr(self.lpr_log, 4):
                            for j in cutlass.range_constexpr(NJ):
                                acc[k, j] = cute.fma(Float64(dyf[k, j] * xf[k, j]), rd, acc[k, j])
                    else:
                        sd = self.bfly(sd)
                    c = Float32(sd * inv_dh * rd)
                    if const_expr(E == 2):
                        rb = cute.make_rmem_tensor((4, NJ), BFloat16)
                        for j in cutlass.range_constexpr(NJ):
                            for k in cutlass.range_constexpr(4):
                                rb[k, j] = BFloat16(
                                    cute.fma(-(xf[k, j] * r), c, g16[k, j] * dyf[k, j]) * r
                                )
                        ro = self.unpack(rb)
                        if valid:
                            self.store_row(ro, mOut, offc_c)
                    else:
                        cr = c * r
                        ro = cute.make_rmem_tensor((4, NJ), Float32)
                        for j in cutlass.range_constexpr(NJ):
                            for k in cutlass.range_constexpr(4):
                                ro[k, j] = cute.fma(-xf[k, j], cr, g16[k, j] * dyf[k, j]) * r
                        if valid:
                            self.store_row(ro, mOut, offc_c)
                else:
                    if const_expr(SK and LPR == 32):
                        # one full warp per row: an all-zero ddx row (a = 0, so A = B-term = pa = 0) is skipped as a whole, warp-uniformly,
                        # and stores its exact-zero d_dy / dx2 (no gain contribution)
                        if live:
                            rd = Float64(r)
                            u = cute.make_rmem_tensor((4, NJ), Float32)
                            tc = cute.make_rmem_tensor((4, NJ), Float32)
                            ta = cute.make_rmem_tensor((4, NJ), Float32)
                            tb = cute.make_rmem_tensor((4, NJ), Float32)
                            tw = cute.make_rmem_tensor((4, NJ), Float32)
                            for j in cutlass.range_constexpr(NJ):
                                for k in cutlass.range_constexpr(4):
                                    u[k, j] = g16[k, j] * dyf[k, j]
                                    tc[k, j] = u[k, j] * xf[k, j]
                                    ta[k, j] = af[k, j] * xf[k, j]
                                    tb[k, j] = u[k, j] * af[k, j]
                                    if const_expr(self.hd == 1):
                                        tw[k, j] = (q16[k, j] * dyf[k, j]) * xf[k, j]
                            sc = self.row_sum(tc)
                            sa = self.row_sum(ta)
                            sb = self.row_sum(tb)
                            sw = Float64(0.0)
                            if const_expr(self.hd == 1):
                                sw = self.row_sum(tw)
                            for o in cutlass.range_constexpr(self.lpr_log):
                                off = LPR >> (o + 1)
                                sc = sc + cute.arch.shuffle_sync_bfly(sc, offset=off)
                                sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=off)
                                sb = sb + cute.arch.shuffle_sync_bfly(sb, offset=off)
                                if const_expr(self.hd == 1):
                                    sw = sw + cute.arch.shuffle_sync_bfly(sw, offset=off)
                            c64 = sc * inv_dh * rd
                            a64 = sa * inv_dh * rd
                            b64 = sb * inv_dh
                            kk = Float32(3.0 * a64 * c64 - b64)
                            c = Float32(c64)
                            A = Float32(a64)
                            W = Float32(sw * inv_dh * rd)
                            rr = r * r
                            ro = cute.make_rmem_tensor((4, NJ), Float32)
                            rdd = cute.make_rmem_tensor((4, NJ), BFloat16)
                            for j in cutlass.range_constexpr(NJ):
                                for k in cutlass.range_constexpr(4):
                                    xh = xf[k, j] * r
                                    pa = cute.fma(-A, xh, af[k, j])
                                    ddy = (r * g16[k, j]) * pa
                                    t = cute.fma(kk, xh, -(c * af[k, j]))
                                    t = cute.fma(-A, u[k, j], t)
                                    dx2 = rr * t
                                    if const_expr(self.hd == 1):
                                        w = q16[k, j] * dyf[k, j]
                                        ddy = cute.fma(q16[k, j], xh, ddy)
                                        dx2 = cute.fma(r, cute.fma(-W, xh, w), dx2)
                                    rdd[k, j] = BFloat16(ddy)
                                    ro[k, j] = dx2
                                    acc[k, j] = cute.fma(Float64(dyf[k, j] * pa), rd, acc[k, j])
                            if valid:
                                self.store_row(rdd, mDdy, offc_c)
                                self.store_row(ro, mOut, offc_c)
                        else:
                            ro = cute.make_rmem_tensor((4, NJ), Float32)
                            rdd = cute.make_rmem_tensor((4, NJ), BFloat16)
                            ro.fill(0.0)
                            rdd.fill(0.0)
                            if valid:
                                self.store_row(rdd, mDdy, offc_c)
                                self.store_row(ro, mOut, offc_c)
                    else:
                        rd = Float64(r)
                        u = cute.make_rmem_tensor((4, NJ), Float32)
                        tc = cute.make_rmem_tensor((4, NJ), Float32)
                        ta = cute.make_rmem_tensor((4, NJ), Float32)
                        tb = cute.make_rmem_tensor((4, NJ), Float32)
                        tw = cute.make_rmem_tensor((4, NJ), Float32)
                        for j in cutlass.range_constexpr(NJ):
                            for k in cutlass.range_constexpr(4):
                                u[k, j] = g16[k, j] * dyf[k, j]
                                tc[k, j] = u[k, j] * xf[k, j]
                                ta[k, j] = af[k, j] * xf[k, j]
                                tb[k, j] = u[k, j] * af[k, j]
                                if const_expr(self.hd == 1):
                                    tw[k, j] = (q16[k, j] * dyf[k, j]) * xf[k, j]
                        sc = self.row_sum(tc)
                        sa = self.row_sum(ta)
                        sb = self.row_sum(tb)
                        sw = Float64(0.0)
                        if const_expr(self.hd == 1):
                            sw = self.row_sum(tw)
                        for o in cutlass.range_constexpr(self.lpr_log):
                            off = LPR >> (o + 1)
                            sc = sc + cute.arch.shuffle_sync_bfly(sc, offset=off)
                            sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=off)
                            sb = sb + cute.arch.shuffle_sync_bfly(sb, offset=off)
                            if const_expr(self.hd == 1):
                                sw = sw + cute.arch.shuffle_sync_bfly(sw, offset=off)
                        c64 = sc * inv_dh * rd
                        a64 = sa * inv_dh * rd
                        b64 = sb * inv_dh
                        kk = Float32(3.0 * a64 * c64 - b64)
                        c = Float32(c64)
                        A = Float32(a64)
                        W = Float32(sw * inv_dh * rd)
                        rr = r * r
                        ro = cute.make_rmem_tensor((4, NJ), Float32)
                        rdd = cute.make_rmem_tensor((4, NJ), BFloat16)
                        for j in cutlass.range_constexpr(NJ):
                            for k in cutlass.range_constexpr(4):
                                xh = xf[k, j] * r
                                pa = cute.fma(-A, xh, af[k, j])
                                ddy = (r * g16[k, j]) * pa
                                t = cute.fma(kk, xh, -(c * af[k, j]))
                                t = cute.fma(-A, u[k, j], t)
                                dx2 = rr * t
                                if const_expr(self.hd == 1):
                                    w = q16[k, j] * dyf[k, j]
                                    ddy = cute.fma(q16[k, j], xh, ddy)
                                    dx2 = cute.fma(r, cute.fma(-W, xh, w), dx2)
                                rdd[k, j] = BFloat16(ddy)
                                ro[k, j] = dx2
                                acc[k, j] = cute.fma(Float64(dyf[k, j] * pa), rd, acc[k, j])
                        if valid:
                            self.store_row(rdd, mDdy, offc_c)
                            self.store_row(ro, mOut, offc_c)

        if const_expr(self.red):
            # rows of the warp sharing the same columns: fold over rsub, then over warps in a fixed order
            for o in cutlass.range_constexpr(self.rpw_log):
                for j in cutlass.range_constexpr(NJ):
                    for k in cutlass.range_constexpr(4):
                        acc[k, j] = acc[k, j] + cute.arch.shuffle_sync_bfly(
                            acc[k, j], offset=LPR << o
                        )
            if rsub == 0:
                for j in cutlass.range_constexpr(NJ):
                    for k in cutlass.range_constexpr(4):
                        sbuf[j * 4 * LPR + 4 * l + k, warp] = acc[k, j]
            cute.arch.barrier()
            if tidx < DH:
                s = Float64(0.0)
                for w in cutlass.range_constexpr(self.warps):
                    s = s + sbuf[tidx, w]
                mPart[bidx, tidx] = s

    @cute.kernel
    def finalize(self, mPart: cute.Tensor, mGout: cute.Tensor):
        # CTA b sums columns 4b..4b+3 over the P CTA partials: 64 slices x 4 columns, then a two-level fixed-order fold
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        P = mPart.shape[0]
        cl = tidx % 4
        sl = tidx // 4
        col = bidx * 4 + cl
        s = Float64(0.0)
        for blk in cutlass.range(0, P, 64 * self.fl):
            # Never fetch a duplicate clamped tail. Keep independent predicated
            # loads in registers, then use a fixed balanced FP64 fold.
            v = cute.make_rmem_tensor((self.fl,), Float64)
            v.fill(0.0)
            for i in cutlass.range_constexpr(self.fl):
                pi = blk + sl + 64 * i
                if pi < P:
                    v[i] = mPart[pi, col]
            for stage in cutlass.range_constexpr((self.fl - 1).bit_length()):
                for i in cutlass.range_constexpr(self.fl):
                    if const_expr(i % (2 << stage) == 0 and i + (1 << stage) < self.fl):
                        v[i] = v[i] + v[i + (1 << stage)]
            s = s + v[0]
        # Fold the eight row slices within each warp before touching shared memory.
        for off in cutlass.range_constexpr(3):
            s = s + cute.arch.shuffle_sync_bfly(s, offset=4 << off)
        smem = cutlass.utils.SmemAllocator()
        sbuf = smem.allocate_tensor(Float64, cute.make_layout((4, 8)), byte_alignment=16)
        warp = tidx // 32
        if tidx % 32 < 4:
            sbuf[cl, warp] = s
        cute.arch.barrier()
        if tidx < 32:
            t = sbuf[cl, sl]
            for off in cutlass.range_constexpr(3):
                t = t + cute.arch.shuffle_sync_bfly(t, offset=4 << off)
            if tidx < 4:
                mGout[bidx * 4 + tidx] = Float32(t)


# ------------------------------------------------------------------------------------------------ host side
# entry -> (lanes per row, warps per CTA, CTAs per SM, gated reads, register cap from the residency)
_CFG = {
    1: (8, 4, 8, False, False),
    2: (16, 4, 8, True, False),
    3: (16, 12, 2, True, True),
    4: (32, 8, 4, True, False),
}
# force backward on small problems: the dense (ungated) schedule, the gate's extra dependent load does not pay off there
_CFG_FORCE_SMALL = (16, 4, 10, False, False)
_GATE_MIN_ROWS = 1 << 17
# L2 cache-policy descriptor (createpolicy.fractional.L2::evict_last, fraction 1.0) for the output stores
_L2_EVICT_LAST = 0x14F0000000000000
# (createpolicy.fractional.L2::evict_first, fraction 1.0) for the inputs of small outer / double backward problems
_L2_EVICT_FIRST = 0x12F0000000000000
_EVF_MAX_ROWS = 1 << 16
_compiled = {}
_sms = {}


def _num_sms(dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _sms:
        _sms[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _sms[idx]


def _fake_strided(dt, M, H, dh):
    return cute.runtime.make_fake_tensor(
        dt,
        (M, H, dh),
        stride=(cute.sym_int64(divisibility=4), cute.sym_int64(divisibility=4), 1),
        assumed_align=16,
    )


def _fake_contig(dt, shape):
    return cute.runtime.make_fake_compact_tensor(
        dt, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=16
    )


def _get(entry, dh, hd, cfg, evf, narrow=False, grouped=False, ordinary=False):
    key = (entry, dh, hd, cfg, evf, narrow, grouped, ordinary)
    if key not in _compiled:
        lpr, warps, cps, skip, regcap = cfg
        M, H, P = cute.sym_int(), cute.sym_int(), cute.sym_int()
        x = _fake_strided(BFloat16, M, H, dh)
        g = _fake_contig(Float32, (dh,))
        dy = _fake_contig(BFloat16, (M, H, dh)) if entry >= 2 else None
        ddx = _fake_strided(BFloat16, M, H, dh) if entry == 4 else None
        ddg = _fake_contig(Float32, (dh,)) if (entry == 4 and hd) else None
        rstd = _fake_contig(Float32, (M, H)) if entry >= 2 else None
        y = _fake_contig(BFloat16, (M, H, dh)) if entry == 1 else None
        ro = _fake_contig(Float32, (M, H)) if entry == 1 else None
        out = _fake_contig(Float32, (M, H, dh)) if entry >= 2 else None
        ddy = _fake_contig(BFloat16, (M, H, dh)) if entry == 4 else None
        part = _fake_contig(Float64, (P, dh)) if entry >= 3 else None
        gout = _fake_contig(Float32, (dh,)) if entry >= 3 else None
        _compiled[key] = cute.compile(
            RmsNormHead(
                entry, dh, hd, lpr, warps, cps, skip, regcap, evf, narrow, grouped, ordinary
            ),
            x,
            g,
            dy,
            ddx,
            ddg,
            rstd,
            y,
            ro,
            out,
            ddy,
            part,
            gout,
            Float32(1e-6),
            Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return _compiled[key]


def run(x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2):
    e, hd = int(entry), int(has_ddg)
    M, H, dh = x.shape
    if e != 4:
        hd = 0
    cfg = _CFG[e]
    if e == 2 and M * H < _GATE_MIN_ROWS:
        cfg = _CFG_FORCE_SMALL
    narrow = False
    if e == 4 and not hd and dh == 128 and M * H > _EVF_MAX_ROWS:
        # Include the two prefetched rows and the final cursor advance in
        # this conservative signed-offset bound; otherwise keep the wide path.
        trial = (32, 4, 9, True, False)
        max_step = _num_sms(x.device) * trial[1] * trial[2]
        strided_bound = (
            (M + 3 * max_step + 1) * abs(x.stride(0))
            + (H + 3 * max_step + 1) * abs(x.stride(1))
            + dh
        )
        contig_bound = (M * H + 3 * max_step + 1) * dh
        narrow = max(strided_bound, contig_bound) < (1 << 30)
        if narrow:
            cfg = trial
    if cfg[0] * 4 > dh:  # at least one 4-element chunk per lane
        cfg = (dh // 4,) + tuple(cfg[1:])
    lpr, warps, cps = cfg[:3]
    rpw = 32 // lpr
    n_groups = (M * H + rpw - 1) // rpw
    resident = _num_sms(x.device) * cps
    waves = 1
    if e <= 2:
        # no gain partials: oversubscribe large problems (several waves of shorter CTAs) so the block scheduler balances the SMs,
        # keep about two forward or three force row groups per warp
        groups_per_warp = 2 if e == 1 else 3
        waves = min(16, max(1, n_groups // (resident * warps) // groups_per_warp))
    nctas = max(1, min(resident * waves, (n_groups + warps - 1) // warps))
    if e == 1:
        rs, hs = x.stride()[:2]
        step = nctas * warps * rpw
        strided_bound = (M + (step + rpw + H - 1) // H + 3) * abs(rs) + 2 * H * abs(hs) + dh
        contig_bound = (M * H + step + rpw) * dh
        narrow = max(strided_bound, contig_bound) < (1 << 29)
    grouped = e == 1 and H % rpw == 0
    ordinary = e == 4 and _EVF_MAX_ROWS < M * H < (1 << 18)
    fn = _get(e, dh, hd, tuple(cfg), e >= 3 and M * H <= _EVF_MAX_ROWS, narrow, grouped, ordinary)
    part = torch.empty((nctas, dh), dtype=torch.float64, device=x.device) if e >= 3 else None
    if e == 1:
        fn(x, g, None, None, None, None, y, rstd_o, None, None, None, None, eps, nctas)
    elif e == 2:
        fn(x, g, dy, None, None, rstd, None, None, dx, None, None, None, eps, nctas)
    elif e == 3:
        fn(x, g, dy, None, None, rstd, None, None, dxo, None, part, dgo, eps, nctas)
    else:
        fn(x, g, dy, ddx, ddg if hd else None, rstd, None, None, dx2, d_dy, part, dg2, eps, nctas)
