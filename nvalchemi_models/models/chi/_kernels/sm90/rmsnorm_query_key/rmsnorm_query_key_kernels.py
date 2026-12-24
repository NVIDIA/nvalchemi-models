# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# bf16-backbone RMSNorm (head kind): forward / force-leg backward / outer backward / double backward.
# One CuTe DSL row kernel per entry (shared source, entry constexprs). Small reduction calls use a
# deterministic PDL finalizer; large entry-3/4 calls zero the gain output then deposit fp32 atomics.
#
# Entry 1: ForwardCpAsync, a persistent multi-stage per-thread cp.async ring, 16 elements per lane.
# Entries 2 / 3 (RingBwdGated) and entry 4 with has_ddg == 0 (RingBwdGated4) gate the x (and dy)
# copies of a row on its cotangent (dy, resp. ddx) having landed non-zero: an all-zero cotangent row
# makes every output of the row and its gain term exactly zero for any finite x, so its x (and dy) are
# never read; the rings are zero-initialised so skipped slots hold finite values and the unchanged row
# arithmetic produces the exact zeros.  Entry 4 with has_ddg == 1 uses the ungated RingBwd.
# RingBwd: a persistent per-thread cp.async ring over x / dy (/ ddx) with 16 lanes per row;
# every lane copies and later consumes only its own 8-byte bf16 granules, so the row loop needs no
# barrier.  The row's saved rstd is loaded into a register one iteration ahead.  Persistent grid =
# SMs x CTAs/SM (register budget forced by min_blocks_per_mp); the iterations of all CTAs sweep one
# compact front of the tensors; (token, head) of a row is tracked incrementally.
# All per-element products feeding the row reductions are formed from the bf16 values (x16, a,
# u = g16 dy) so they are exact in fp32; xh = x16 r is only formed where the formulas need it.
# Gain gradients: per-thread fp64 accumulators -> warp shuffle -> CTA smem combine. Small dgo/dg2 calls
# write fp64 partial rows for Finalize64 (fixed-order fp64 tree); large calls convert each CTA partial
# once to fp32 and atomic-add it after a CuTe zero kernel (vector deposits for dgo).
# Output stores (y, rstd_o, dx, dxo, d_dy, dx2) carry an L2::evict_last cache-policy hint: the outputs
# are consumed by the next op of the training step, so they are kept L2-resident ahead of the
# once-read inputs.

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_fake_tensor
from cutlass.runtime import make_fake_stream

FWD_THREADS = 256
FWD_CPS = 4
FWD_STAGES = 5
FWD_VEC = 16
# createpolicy.fractional.L2::evict_last (fraction 1.0) cache-policy descriptor for the output stores
L2_EVICT_LAST = 0x14F0000000000000
# entry -> (threads per CTA, ring stages, CTAs per SM) of the backward ring kernel
_RING_CFG = {2: (256, 4, 4), 3: (256, 5, 3), 4: (128, 3, 4)}
# entries 2 / 3 with zero-dy gating: (threads per CTA, x lead, dy lead, CTAs per SM); None = ungated RingBwd
_GATE_CFG = {2: (256, 2, 4, 4), 3: (256, 2, 4, 3)}
# entry 4 with has_ddg == 0 and zero-ddx gating: (threads per CTA, x / dy lead, ddx lead, CTAs per SM)
_GATE4_CFG = (128, 2, 4, 4)
TAIL_STATIC_FRAC = 0.96
TAIL_CHUNK_BWD = 2
TAIL_MIN_ITERS = 16
DBL_TAIL_STATIC_FRAC = 0.97
DBL_TAIL_CHUNK = 4
DBL_TAIL_MIN_ITERS = 64
OUTER_TAIL_STATIC_FRAC = 0.97
OUTER_TAIL_CHUNK = 4
OUTER_TAIL_MIN_ITERS = 40
TAIL_STAGE_GAIN = False


def _fwd_fma_sum(x):
    """Four short fp32 FMA chains over exact bf16-square products."""
    s0 = x[0] * x[0]
    s1 = x[1] * x[1]
    s2 = x[2] * x[2]
    s3 = x[3] * x[3]
    for k in range(4, len(x), 4):
        s0 = cute.fma(x[k], x[k], s0)
        s1 = cute.fma(x[k + 1], x[k + 1], s1)
        s2 = cute.fma(x[k + 2], x[k + 2], s2)
        s3 = cute.fma(x[k + 3], x[k + 3], s3)
    return (s0 + s1) + (s2 + s3)


def _fwd_row_sum(s, tpr):
    off = tpr // 2
    while off >= 1:
        s = s + cute.arch.shuffle_sync_bfly(s, offset=off)
        off //= 2
    return s


class ForwardCpAsync:
    """Entry 1: persistent FWD_STAGES-stage per-thread cp.async ring; TPR = DH / 16 lanes per row."""

    def __init__(self, dh: int, chunk: int):
        self.dh = dh
        self.chunk = chunk
        self.vec = min(FWD_VEC, dh // 2)
        self.nch = self.vec // chunk
        self.tpr = dh // self.vec
        self.rpc = FWD_THREADS // self.tpr

    def _issue(self, mX, sIn, atom, tidx, lane, stage, m, h, M):
        ml = cutlass.min(m, M - 1)
        for c in range(self.nch):
            cute.copy(
                atom,
                cute.local_tile(mX[ml, h, None], (self.chunk,), (lane + c * self.tpr,)),
                sIn[None, tidx, c, stage],
            )

    def _load(self, sIn, tidx, stage, dst):
        tmp = cute.make_rmem_tensor((self.chunk,), BFloat16)
        for c in range(self.nch):
            cute.autovec_copy(sIn[None, tidx, c, stage], tmp)
            v = tmp.load().to(Float32)
            for j in range(self.chunk):
                dst[c * self.chunk + j] = v[j]

    def _store(self, atom, src, flat, cbase):
        for c in range(self.nch):
            cute.copy(
                atom,
                cute.local_tile(src, (self.chunk,), (c,)),
                cute.local_tile(flat, (self.chunk,), (cbase + c * self.tpr,)),
                cache_policy=Int64(L2_EVICT_LAST),
            )

    @cute.jit
    def __call__(self, mX, mG, mY, mR, eps: Float32, grid_n: Int32, stream):
        self.kernel(mX, mG, mY, mR, eps).launch(
            grid=[grid_n, 1, 1],
            block=[FWD_THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=FWD_CPS,
        )

    @cute.kernel
    def kernel(
        self, mX: cute.Tensor, mG: cute.Tensor, mY: cute.Tensor, mR: cute.Tensor, eps: Float32
    ):
        DH = self.dh
        TPR = self.tpr
        RPC = self.rpc
        S = FWD_STAGES
        VEC = self.vec
        NCH = self.nch
        inv_dh = Float32(1.0 / DH)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        M = mX.shape[0]
        H = mX.shape[1]
        nrows = M * H
        lane = tidx % TPR
        rib = tidx // TPR

        smem = utils.SmemAllocator()
        sIn = smem.allocate_tensor(
            BFloat16, cute.make_layout((self.chunk, FWD_THREADS, NCH, S)), byte_alignment=16
        )
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=self.chunk * BFloat16.width
        )
        st_y = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=self.chunk * BFloat16.width
        )
        st_r = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=32)

        ngroups = (nrows + (RPC - 1)) // RPC
        n_iter = (ngroups - bidx + (gdim - 1)) // gdim
        step = gdim * RPC
        dm_step = step // H
        dh_step = step - dm_step * H
        row0 = bidx * RPC + rib
        m_iss = row0 // H
        h_iss = row0 - m_iss * H

        # Prologue: (S - 1) groups in flight before anything else touches global memory.
        for s in cutlass.range_constexpr(S - 1):
            if s < n_iter:
                self._issue(mX, sIn, atom, tidx, lane, s, m_iss, h_iss, M)
            cute.arch.cp_async_commit_group()
            h_iss = h_iss + dh_step
            m_iss = m_iss + dm_step
            if h_iss >= H:
                h_iss = h_iss - H
                m_iss = m_iss + 1

        # The gain, rounded exactly once to bf16 and kept in fp32.
        gq = cute.make_rmem_tensor((VEC,), Float32)
        rG = cute.make_rmem_tensor((self.chunk,), Float32)
        for c in cutlass.range_constexpr(NCH):
            cute.autovec_copy(cute.local_tile(mG, (self.chunk,), (lane + c * TPR,)), rG)
            for j in cutlass.range_constexpr(self.chunk):
                gq[c * self.chunk + j] = rG[j]
        gq.store(gq.load().to(BFloat16).to(Float32))

        out = cute.make_tensor(mY.iterator, cute.make_layout((nrows * DH,)))
        out_r = cute.make_tensor(mR.iterator, cute.make_layout((nrows,)))
        for i in cutlass.range(n_iter, unroll=1):
            jn = i + (S - 1)
            if jn < n_iter:
                self._issue(mX, sIn, atom, tidx, lane, jn % S, m_iss, h_iss, M)
            cute.arch.cp_async_commit_group()
            h_iss = h_iss + dh_step
            m_iss = m_iss + dm_step
            if h_iss >= H:
                h_iss = h_iss - H
                m_iss = m_iss + 1
            cute.arch.cp_async_wait_group(S - 1)

            stage = i % S
            ridx = (bidx + i * gdim) * RPC + rib
            valid = ridx < nrows
            cbase = ridx * (DH // self.chunk) + lane
            xf = cute.make_rmem_tensor((VEC,), Float32)
            self._load(sIn, tidx, stage, xf)
            ss = _fwd_row_sum(_fwd_fma_sum([xf[k] for k in range(VEC)]), TPR)
            v = cute.fma(ss, inv_dh, eps)
            r0 = cute.rsqrt(v, approx=True)
            hh = v * r0
            ee = cute.fma(-hh, r0, Float32(1.0))
            r1 = cute.fma(r0 * Float32(0.5), ee, r0)
            fo = cute.make_rmem_tensor((VEC,), Float32)
            for k in cutlass.range_constexpr(VEC):
                fo[k] = (xf[k] * gq[k]) * r1
            ob = cute.make_rmem_tensor((VEC,), BFloat16)
            ob.store(fo.load().to(BFloat16))
            if valid:
                self._store(st_y, ob, out, cbase)
                if lane == 0:
                    rr1 = cute.make_rmem_tensor((1,), Float32)
                    rr1[0] = r1
                    cute.copy(
                        st_r,
                        rr1,
                        cute.local_tile(out_r, (1,), (ridx,)),
                        cache_policy=Int64(L2_EVICT_LAST),
                    )

        cute.arch.cp_async_wait_group(0)


class RingBwd:
    """Entries 2 / 3 / 4: strict-fp32 backward row kernel with a per-thread S-stage cp.async ring.

    Sixteen lanes own each row (DH = 64 or 128): lane lr holds the 4-element chunks at columns
    (k * 16 + lr) * 4, so every warp load is 128 contiguous bytes per row and every fp32 store
    256.  x / dy / (ddx) travel through the ring; the lane that issues a copy is the only lane
    that reads its shared-memory slot, so commit / wait groups are sufficient and the row loop
    has no barrier.  The row's saved rstd is register-prefetched one iteration ahead.  Entries
    3 / 4 keep per-thread fp64 gain accumulators, combined in a fixed order into one fp64
    partial row per CTA.
    """

    def __init__(
        self,
        entry: int,
        has_ddg: bool,
        dh: int,
        nt: int,
        stages: int,
        cps: int,
        atomic: bool = False,
    ):
        assert dh in (64, 128) and entry in (2, 3, 4)  # noqa: S101
        assert not atomic or entry >= 3  # noqa: S101
        self.entry = entry
        self.has_ddg = has_ddg and entry == 4
        self.atomic = atomic
        self.dh = dh
        self.nt = nt
        self.tpr = 16
        self.vec = dh // self.tpr
        self.rpc = nt // self.tpr
        self.nw = nt // 32
        self.cw = 4
        self.nch = self.vec // self.cw
        self.stages = stages
        self.cps = cps

    def _ld(self, g_row, r_frag, lr):
        for k in range(self.nch):
            cute.autovec_copy(
                cute.local_tile(g_row, (self.cw,), (k * self.tpr + lr,)),
                cute.local_tile(r_frag, (self.cw,), (k,)),
            )

    def _st(self, atom, r_frag, g_row, lr):
        for k in range(self.nch):
            cute.copy(
                atom,
                cute.local_tile(r_frag, (self.cw,), (k,)),
                cute.local_tile(g_row, (self.cw,), (k * self.tpr + lr,)),
                cache_policy=Int64(L2_EVICT_LAST),
            )

    def _col(self, e, lr):
        return ((e // self.cw) * self.tpr + lr) * self.cw + (e % self.cw)

    @cute.jit
    def _issue(self, mX, mDy, mDdx, sX, sDy, sDdx, atom, tidx, lr, stage, row, m, h, nrows, mtok):
        rowc = row
        mc = m
        hc = h
        if row >= nrows:
            rowc = nrows - 1
            mc = mtok - 1
            hc = mX.shape[1] - 1
        for k in range(self.nch):
            tile = (self.cw,)
            coord = (k * self.tpr + lr,)
            cute.copy(
                atom, cute.local_tile(mX[mc, hc, None], tile, coord), sX[None, tidx, k, stage]
            )
            cute.copy(
                atom, cute.local_tile(mDy[rowc, None], tile, coord), sDy[None, tidx, k, stage]
            )
            if const_expr(self.entry == 4):
                cute.copy(
                    atom,
                    cute.local_tile(mDdx[mc, hc, None], tile, coord),
                    sDdx[None, tidx, k, stage],
                )

    def _load(self, smem_tensor, tidx, stage, dst):
        tmp = cute.make_rmem_tensor((self.cw,), BFloat16)
        for k in range(self.nch):
            cute.autovec_copy(smem_tensor[None, tidx, k, stage], tmp)
            v = tmp.load().to(Float32)
            for j in range(self.cw):
                dst[k * self.cw + j] = v[j]

    @cute.jit
    def __call__(
        self, mX, mG, mDy, mDdx, mDdg, mRstd, mO1, mO2, mWs, eps: Float32, grid_ctas: Int32, stream
    ):
        self.kernel(mX, mG, mDy, mDdx, mDdg, mRstd, mO1, mO2, mWs, eps).launch(
            grid=[grid_ctas, 1, 1],
            block=[self.nt, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.cps,
            use_pdl=self.atomic,
        )

    @cute.kernel
    def kernel(
        self, mX: cute.Tensor, mG: cute.Tensor, mDy, mDdx, mDdg, mRstd, mO1, mO2, mWs, eps: Float32
    ):
        E = const_expr(self.entry)
        VEC = const_expr(self.vec)
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        DH = const_expr(self.dh)
        HD = const_expr(self.has_ddg)
        S = const_expr(self.stages)
        NT = const_expr(self.nt)
        inv_dh = Float32(1.0 / self.dh)  # noqa: F841

        if const_expr(self.atomic):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        slot = tidx // TPR
        lr = tidx % TPR
        mtok = mX.shape[0]
        H = mX.shape[1]
        nrows = mtok * H

        smem = utils.SmemAllocator()
        stage_layout = cute.make_layout((self.cw, NT, self.nch, S))
        sX = smem.allocate_tensor(BFloat16, stage_layout, byte_alignment=16)
        sDy = smem.allocate_tensor(BFloat16, stage_layout, byte_alignment=16)
        sDdx = None
        if const_expr(E == 4):
            sDdx = smem.allocate_tensor(BFloat16, stage_layout, byte_alignment=16)
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=self.cw * BFloat16.width
        )
        st32 = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=self.cw * Float32.width
        )
        st16 = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=self.cw * BFloat16.width
        )

        ngroups = (nrows + (RPC - 1)) // RPC
        n_iter = (ngroups - bidx + (gdim - 1)) // gdim
        step = gdim * RPC
        dm_step = step // H
        dh_step = step - dm_step * H
        row_iss = bidx * RPC + slot
        m_iss = row_iss // H
        h_iss = row_iss - m_iss * H

        # Prologue: (S - 1) groups in flight before anything else touches global memory.
        for s in cutlass.range_constexpr(S - 1):
            if s < n_iter:
                self._issue(
                    mX,
                    mDy,
                    mDdx,
                    sX,
                    sDy,
                    sDdx,
                    atom,
                    tidx,
                    lr,
                    s,
                    row_iss,
                    m_iss,
                    h_iss,
                    nrows,
                    mtok,
                )
            cute.arch.cp_async_commit_group()
            row_iss = row_iss + step
            h_iss = h_iss + dh_step
            m_iss = m_iss + dm_step
            if h_iss >= H:
                h_iss = h_iss - H
                m_iss = m_iss + 1

        # Gain and optional ddg are rounded exactly once to bf16, then kept in fp32 (loaded after the
        # prologue so the first row loads are not queued behind them).
        rg = cute.make_rmem_tensor((VEC,), Float32)
        self._ld(mG, rg, lr)
        g16 = rg.load().to(BFloat16).to(Float32)
        q16 = None
        if const_expr(HD):
            rq = cute.make_rmem_tensor((VEC,), Float32)
            self._ld(mDdg, rq, lr)
            q16 = rq.load().to(BFloat16).to(Float32)

        acc64 = None
        if const_expr(E >= 3):
            acc64 = cute.make_rmem_tensor((VEC,), Float64)
            acc64.fill(0.0)
        rb16 = cute.make_rmem_tensor((VEC,), BFloat16)
        rf32 = cute.make_rmem_tensor((VEC,), Float32)

        r_nxt = mRstd[cutlass.min(bidx * RPC + slot, nrows - 1)]
        for it in cutlass.range(n_iter, unroll=1):
            row = (bidx + it * gdim) * RPC + slot
            valid = row < nrows
            # the row's rstd was loaded one iteration ahead; fetch the next one now
            r = r_nxt
            r_nxt = mRstd[cutlass.min(row + gdim * RPC, nrows - 1)]
            future = it + (S - 1)
            if future < n_iter:
                self._issue(
                    mX,
                    mDy,
                    mDdx,
                    sX,
                    sDy,
                    sDdx,
                    atom,
                    tidx,
                    lr,
                    future % S,
                    row_iss,
                    m_iss,
                    h_iss,
                    nrows,
                    mtok,
                )
            cute.arch.cp_async_commit_group()
            row_iss = row_iss + step
            h_iss = h_iss + dh_step
            m_iss = m_iss + dm_step
            if h_iss >= H:
                h_iss = h_iss - H
                m_iss = m_iss + 1
            cute.arch.cp_async_wait_group(S - 1)

            stage = it % S
            x = cute.make_rmem_tensor((VEC,), Float32)
            dy = cute.make_rmem_tensor((VEC,), Float32)
            self._load(sX, tidx, stage, x)
            self._load(sDy, tidx, stage, dy)
            a = None
            if const_expr(E == 4):
                a = cute.make_rmem_tensor((VEC,), Float32)
                self._load(sDdx, tidx, stage, a)

            u = cute.make_rmem_tensor((VEC,), Float32)
            for i in cutlass.range_constexpr(VEC):
                u[i] = g16[i] * dy[i]
            su = Float32(0.0)
            for i in cutlass.range_constexpr(VEC):
                su = cute.fma(u[i], x[i], su)
            if const_expr(E <= 3):
                for o in cutlass.range_constexpr(4):
                    su = su + cute.arch.shuffle_sync_bfly(su, offset=1 << o)
                c = (su * inv_dh) * r
                kk = c * r
                for i in cutlass.range_constexpr(VEC):
                    t = cute.fma(-x[i], kk, u[i])
                    rf32[i] = r * t
                if const_expr(E == 2):
                    rb16.store(rf32.load().to(BFloat16))
                    rf32.store(rb16.load().to(Float32))
                if valid:
                    self._st(st32, rf32, mO1[row, None], lr)
                    if const_expr(E == 3):
                        r64 = Float64(r)
                        for i in cutlass.range_constexpr(VEC):
                            # dy * x16 is exact in fp32; the r scaling and the sum are fp64
                            acc64[i] = cute.fma(Float64(dy[i] * x[i]), r64, acc64[i])
            else:
                sa = Float32(0.0)
                sb = Float32(0.0)
                sw = Float32(0.0)
                for i in cutlass.range_constexpr(VEC):
                    sa = cute.fma(a[i], x[i], sa)
                    sb = cute.fma(u[i], a[i], sb)
                if const_expr(HD):
                    for i in cutlass.range_constexpr(VEC):
                        sw = cute.fma(q16[i] * dy[i], x[i], sw)
                for o in cutlass.range_constexpr(4):
                    su = su + cute.arch.shuffle_sync_bfly(su, offset=1 << o)
                    sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=1 << o)
                    sb = sb + cute.arch.shuffle_sync_bfly(sb, offset=1 << o)
                    if const_expr(HD):
                        sw = sw + cute.arch.shuffle_sync_bfly(sw, offset=1 << o)
                c = (su * inv_dh) * r
                A = (sa * inv_dh) * r
                B = sb * inv_dh
                Ar = A * r
                coefr = cute.fma(Float32(3.0) * A, c, -B) * r
                Wr = Float32(0.0)
                if const_expr(HD):
                    Wr = ((sw * inv_dh) * r) * r
                pa = cute.make_rmem_tensor((VEC,), Float32)
                for i in cutlass.range_constexpr(VEC):
                    pa[i] = cute.fma(-x[i], Ar, a[i])
                for i in cutlass.range_constexpr(VEC):
                    inner = g16[i] * pa[i]
                    if const_expr(HD):
                        inner = cute.fma(q16[i], x[i], inner)
                    rf32[i] = r * inner
                rb16.store(rf32.load().to(BFloat16))
                for i in cutlass.range_constexpr(VEC):
                    t = coefr * x[i]
                    t = cute.fma(-c, a[i], t)
                    t = cute.fma(-A, u[i], t)
                    if const_expr(HD):
                        ddg_term = cute.fma(-Wr, x[i], q16[i] * dy[i])
                        rf32[i] = r * cute.fma(r, t, ddg_term)
                    else:
                        rf32[i] = r * (r * t)
                if valid:
                    self._st(st16, rb16, mO2[row, None], lr)
                    self._st(st32, rf32, mO1[row, None], lr)
                    r64 = Float64(r)
                    for i in cutlass.range_constexpr(VEC):
                        acc64[i] = cute.fma(Float64(dy[i] * pa[i]), r64, acc64[i])

        # The drain is required even when a short trip count leaves groups empty.
        cute.arch.cp_async_wait_group(0)

        if const_expr(E >= 3):
            # fp64 partials: the two row slots of a warp, then the warps in order, one fp64 row per CTA
            for i in cutlass.range_constexpr(VEC):
                acc64[i] = acc64[i] + cute.arch.shuffle_sync_bfly(acc64[i], offset=TPR)
            sAcc64 = smem.allocate_tensor(
                Float64, cute.make_layout((self.nw, DH), stride=(DH, 1)), byte_alignment=16
            )
            warp = tidx // 32
            lane = tidx % 32
            if lane < TPR:
                for i in cutlass.range_constexpr(VEC):
                    sAcc64[warp, self._col(i, lr)] = acc64[i]
            cute.arch.barrier()
            if tidx < DH:
                f = sAcc64[0, tidx]
                for w in cutlass.range_constexpr(1, self.nw):
                    f = f + sAcc64[w, tidx]
                if const_expr(self.atomic):
                    cute.arch.atomic_add(mWs.iterator + tidx, Float32(f), scope="gpu")
                else:
                    mWs[bidx, tidx] = f
            if const_expr(not self.atomic):
                cute.arch.barrier()
                # after this CTA's final stores: let the (PDL) finalize kernel launch
                cute.arch.griddepcontrol_launch_dependents()


class RingBwdGated:
    """Entries 2 / 3 with zero-cotangent gating.  A row whose dy is all zero has u = 0 and c = 0, so dx /
    dxo = r (u - xh c) and its gain term dy xh are exactly zero for ANY finite x: its x is never read.
    dy runs LD row groups ahead in its own ring, x LX groups ahead in another; x(j) is issued only after
    dy(j) has landed and is non-zero (packed bf16 magnitude bits and a half-warp ballot, so denormals count).
    The x ring is zero-initialised once, so a skipped slot still holds finite values (zeros or an
    earlier row's x) and the unchanged row arithmetic yields the exact zeros.  Copies stay own-granule
    (the issuing lane is the only reader), so commit / wait groups suffice and there is no barrier.
    Entry 3 has compile-time deterministic-workspace and atomic-deposit epilogues selected by row count."""

    def __init__(
        self,
        entry: int,
        dh: int,
        nt: int,
        lx: int,
        ld: int,
        cps: int,
        atomic: bool = False,
        tail_sched: bool = False,
        stage_gain: bool = False,
    ):
        assert dh in (64, 128) and entry in (2, 3) and ld >= 2 * lx and lx >= 1  # noqa: S101
        assert not atomic or entry == 3  # noqa: S101
        self.entry = entry
        self.atomic = atomic
        self.tail_sched = tail_sched
        self.stage_gain = stage_gain
        self.packed_smem = entry == 2
        self.dh = dh
        self.nt = nt
        self.tpr = 16
        self.vec = dh // self.tpr
        self.rpc = nt // self.tpr
        self.nw = nt // 32
        self.cw = 4
        self.nch = self.vec // self.cw
        self.lx = lx
        self.ld = ld
        self.cps = cps

    def _col(self, e, lr):
        return ((e // self.cw) * self.tpr + lr) * self.cw + (e % self.cw)

    def _ld(self, g_row, r_frag, lr):
        for k in range(self.nch):
            cute.autovec_copy(
                cute.local_tile(g_row, (self.cw,), (k * self.tpr + lr,)),
                cute.local_tile(r_frag, (self.cw,), (k,)),
            )

    def _st(self, atom, r_frag, g_row, lr):
        for k in range(self.nch):
            cute.copy(
                atom,
                cute.local_tile(r_frag, (self.cw,), (k,)),
                cute.local_tile(g_row, (self.cw,), (k * self.tpr + lr,)),
                cache_policy=Int64(L2_EVICT_LAST),
            )

    def _load(self, smem_tensor, tidx, stage, dst):
        if const_expr(self.packed_smem):
            tmp = cute.make_rmem_tensor((self.vec,), BFloat16)
            cute.autovec_copy(smem_tensor[None, tidx, stage], tmp)
            dst.store(tmp.load().to(Float32))
        else:
            tmp = cute.make_rmem_tensor((self.cw,), BFloat16)
            for k in range(self.nch):
                cute.autovec_copy(smem_tensor[None, tidx, k, stage], tmp)
                v = tmp.load().to(Float32)
                for j in range(self.cw):
                    dst[k * self.cw + j] = v[j]

    @cute.jit
    def __call__(
        self,
        mX,
        mG,
        mDy,
        mDdx,
        mDdg,
        mRstd,
        mO1,
        mO2,
        mWs,
        eps: Float32,
        n_pers: Int32,
        n_stat: Int32,
        chunk_g: Int32,
        grid_ctas: Int32,
        stream,
    ):
        self.kernel(mX, mG, mDy, mRstd, mO1, mWs, eps, n_pers, n_stat, chunk_g).launch(
            grid=[grid_ctas, 1, 1],
            block=[self.nt, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.cps,
            use_pdl=self.atomic,
        )

    @cute.jit
    def _issue_d(self, q, ctx, gmem, shared, atom):
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        SD = const_expr(self.ld + 1)
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mDy = gmem[2]
        sDy = shared[1]
        row_d = (bidx + q * gdim) * RPC + slot
        rowc = cutlass.min(row_d, nrows - 1)
        for k in cutlass.range_constexpr(self.nch):
            src = cute.local_tile(mDy[rowc, None], (self.cw,), (k * TPR + lr,))
            if const_expr(self.packed_smem):
                cute.copy(atom, src, cute.local_tile(sDy[None, tidx, q % SD], (self.cw,), (k,)))
            else:
                cute.copy(atom, src, sDy[None, tidx, k, q % SD])

    @cute.jit
    def _issue_x(self, j, ctx, gmem, shared, atom, m_x, h_x):
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        SX = const_expr(self.lx + 1)
        SD = const_expr(self.ld + 1)
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mX, mG, mDy, mRstd, mO1 = gmem
        sX, sDy, sLive = shared
        # Inspect packed bf16 magnitude bits without fp32 conversions.
        # Both enclosing conditions are CTA-uniform, so every lane
        # participates in this one full-warp ballot.  Select the
        # 16-lane half that owns this row after the vote.
        packed = cute.make_rmem_tensor((self.cw // 2,), Int32)
        magnitude = Int32(0)
        for k in cutlass.range_constexpr(self.nch):
            if const_expr(self.packed_smem):
                chunk = cute.local_tile(sDy[None, tidx, j % SD], (self.cw,), (k,))
            else:
                chunk = sDy[None, tidx, k, j % SD]
            sbits = cute.recast_tensor(chunk, Int32)
            cute.autovec_copy(sbits, packed)
            for p in cutlass.range_constexpr(self.cw // 2):
                magnitude = magnitude | packed[p]
        ballot = cute.arch.vote_ballot_sync((magnitude & Int32(0x7FFF7FFF)) != Int32(0))
        live = ((ballot >> (tidx & 16)) & Int32(0xFFFF)) != Int32(0)
        if const_expr(self.entry == 2):
            sLive[tidx, j % SX] = Int32(live)
        row_j = (bidx + j * gdim) * RPC + slot
        mc = m_x
        hc = h_x
        if row_j >= nrows:
            mc = mtok - 1
            hc = H - 1
        if live:
            for k in cutlass.range_constexpr(self.nch):
                src = cute.local_tile(mX[mc, hc, None], (self.cw,), (k * TPR + lr,))
                if const_expr(self.packed_smem):
                    cute.copy(atom, src, cute.local_tile(sX[None, tidx, j % SX], (self.cw,), (k,)))
                else:
                    cute.copy(atom, src, sX[None, tidx, k, j % SX])
        h_x = h_x + dh_step
        m_x = m_x + dm_step
        if h_x >= H:
            h_x = h_x - H
            m_x = m_x + 1
        return m_x, h_x

    @cute.jit
    def _compute(self, q, ctx, gmem, shared, atoms, regs, r_nxt):
        E = const_expr(self.entry)
        VEC = const_expr(self.vec)
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        LX = const_expr(self.lx)  # noqa: F841
        LD = const_expr(self.ld)
        SX = const_expr(self.lx + 1)
        SD = const_expr(self.ld + 1)
        inv_dh = Float32(1.0 / self.dh)  # noqa: F841
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mX, mG, mDy, mRstd, mO1 = gmem
        sX, sDy, sLive = shared
        atom, st32 = atoms
        rg, acc64, rf32, rb16 = regs
        t = q - LD
        cute.arch.cp_async_wait_group(2 * LX)
        row = (bidx + t * gdim) * RPC + slot
        valid = row < nrows
        r = r_nxt
        r_nxt = mRstd[cutlass.min(row + gdim * RPC, nrows - 1)]
        if const_expr(E == 2):
            live = sLive[tidx, t % SX] != Int32(0)
        else:
            live = True
        x = cute.make_rmem_tensor((VEC,), Float32)
        dy = cute.make_rmem_tensor((VEC,), Float32)
        u = cute.make_rmem_tensor((VEC,), Float32)
        su = Float32(0.0)
        if live:
            self._load(sX, tidx, t % SX, x)
            self._load(sDy, tidx, t % SD, dy)
            for i in cutlass.range_constexpr(VEC):
                u[i] = rg[i] * dy[i]
            for i in cutlass.range_constexpr(VEC):
                su = cute.fma(u[i], x[i], su)
        # Every warp lane reaches the default full-mask shuffle. The butterfly offsets stay inside
        # each 16-lane row; a dead half contributes the zero initialized above.
        for o in cutlass.range_constexpr(4):
            su = su + cute.arch.shuffle_sync_bfly(su, offset=1 << o)
        if live:
            c = (su * inv_dh) * r
            kk = c * r
            for i in cutlass.range_constexpr(VEC):
                tt = cute.fma(-x[i], kk, u[i])
                rf32[i] = r * tt
            if valid:
                if const_expr(E == 3):
                    r64 = Float64(r)
                    for i in cutlass.range_constexpr(VEC):
                        acc64[i] = cute.fma(Float64(dy[i] * x[i]), r64, acc64[i])
        else:
            rf32.fill(0.0)
        if const_expr(E == 2):
            rb16.store(rf32.load().to(BFloat16))
            rf32.store(rb16.load().to(Float32))
        if valid:
            self._st(st32, rf32, mO1[row, None], lr)
        return r_nxt

    @cute.jit
    def _step(
        self,
        q,
        n_iter,
        ctx,
        gmem,
        shared,
        atoms,
        regs,
        cursors,
        sG,
        main_cta,
        phase: cutlass.Constexpr[int],
        first: cutlass.Constexpr[bool],
    ):
        # phase0 prologue: checked issue, no compute;
        # phase1 steady: all three operations in range;
        # phase2 drain: no dy issue, checked x issue, unconditional compute.
        LX = const_expr(self.lx)  # noqa: F841
        LD = const_expr(self.ld)
        RPC = const_expr(self.rpc)
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mX, mG, mDy, mRstd, mO1 = gmem
        atom, st32 = atoms
        rg, acc64, rf32, rb16 = regs
        m_x, h_x, r_nxt = cursors
        if const_expr(phase == 1):
            self._issue_d(q, ctx, gmem, shared, atom)
        elif const_expr(phase == 0):
            if q < n_iter:
                self._issue_d(q, ctx, gmem, shared, atom)
        cute.arch.cp_async_commit_group()
        if const_expr(first):
            if const_expr(self.stage_gain):
                if main_cta:
                    if tidx < self.dh // self.cw:
                        gt = cute.make_rmem_tensor((self.cw,), Float32)
                        cute.autovec_copy(cute.local_tile(mG, (self.cw,), (tidx,)), gt)
                        gt.store(gt.load().to(BFloat16).to(Float32))
                        cute.autovec_copy(gt, cute.local_tile(sG, (self.cw,), (tidx,)))
                    cute.arch.barrier()
                    self._ld(sG, rg, lr)
                else:
                    self._ld(mG, rg, lr)
                    rg.store(rg.load().to(BFloat16).to(Float32))
            else:
                self._ld(mG, rg, lr)
                rg.store(rg.load().to(BFloat16).to(Float32))
            r_nxt = mRstd[cutlass.min(bidx * RPC + slot, nrows - 1)]
        cute.arch.cp_async_wait_group(2 * (LD - LX))
        j = q - (LD - LX)
        if const_expr(phase == 1):
            m_x, h_x = self._issue_x(j, ctx, gmem, shared, atom, m_x, h_x)
        elif const_expr(phase == 0):
            if j >= 0:
                if j < n_iter:
                    m_x, h_x = self._issue_x(j, ctx, gmem, shared, atom, m_x, h_x)
        else:
            if j < n_iter:
                m_x, h_x = self._issue_x(j, ctx, gmem, shared, atom, m_x, h_x)
        cute.arch.cp_async_commit_group()
        if const_expr(phase != 0):
            r_nxt = self._compute(q, ctx, gmem, shared, atoms, regs, r_nxt)
        return m_x, h_x, r_nxt

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDy,
        mRstd,
        mO1,
        mWs,
        eps: Float32,
        n_pers: Int32,
        n_stat: Int32,
        chunk_g: Int32,
    ):
        E = const_expr(self.entry)
        VEC = const_expr(self.vec)
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        DH = const_expr(self.dh)
        NT = const_expr(self.nt)
        LX = const_expr(self.lx)  # noqa: F841
        LD = const_expr(self.ld)
        SX = const_expr(self.lx + 1)
        SD = const_expr(self.ld + 1)
        inv_dh = Float32(1.0 / self.dh)  # noqa: F841

        if const_expr(self.atomic):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        slot = tidx // TPR
        lr = tidx % TPR
        mtok = mX.shape[0]
        H = mX.shape[1]
        nrows = mtok * H

        smem = utils.SmemAllocator()
        if const_expr(self.packed_smem):
            sX = smem.allocate_tensor(BFloat16, cute.make_layout((VEC, NT, SX)), byte_alignment=16)
            sDy = smem.allocate_tensor(BFloat16, cute.make_layout((VEC, NT, SD)), byte_alignment=16)
        else:
            sX = smem.allocate_tensor(
                BFloat16, cute.make_layout((self.cw, NT, self.nch, SX)), byte_alignment=16
            )
            sDy = smem.allocate_tensor(
                BFloat16, cute.make_layout((self.cw, NT, self.nch, SD)), byte_alignment=16
            )
        sLive = None
        if const_expr(E == 2):
            sLive = smem.allocate_tensor(Int32, cute.make_layout((NT, SX)), byte_alignment=4)
        sG = None
        if const_expr(self.stage_gain):
            sG = smem.allocate_tensor(Float32, cute.make_layout((DH,)), byte_alignment=16)
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=self.cw * BFloat16.width
        )
        st32 = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=self.cw * Float32.width
        )

        # zero-initialise this thread's own x slots (finite contents for rows whose x is skipped)
        zb = cute.make_rmem_tensor((self.vec if self.packed_smem else self.cw,), BFloat16)
        zb.fill(0.0)
        for s in cutlass.range_constexpr(SX):
            if const_expr(self.packed_smem):
                cute.autovec_copy(zb, sX[None, tidx, s])
            else:
                for k in cutlass.range_constexpr(self.nch):
                    cute.autovec_copy(zb, sX[None, tidx, k, s])

        ngroups = (nrows + (RPC - 1)) // RPC
        g0 = bidx
        gstep = gdim
        n_iter = (ngroups - bidx + (gdim - 1)) // gdim
        if const_expr(self.tail_sched):
            gstep = n_pers
            n_iter = cutlass.min(n_stat, (ngroups - bidx + (n_pers - 1)) // n_pers)
            if bidx >= n_pers:
                g0 = n_pers * n_stat + (bidx - n_pers) * chunk_g
                gstep = 1
                n_iter = cutlass.max(cutlass.min(chunk_g, ngroups - g0), 0)
        step = gstep * RPC
        dm_step = step // H
        dh_step = step - dm_step * H
        # (token, head) of this thread's row in the next x row group to issue
        row_x0 = g0 * RPC + slot
        m_x = row_x0 // H
        h_x = row_x0 - m_x * H

        rg = cute.make_rmem_tensor((VEC,), Float32)
        acc64 = None
        if const_expr(E == 3):
            acc64 = cute.make_rmem_tensor((VEC,), Float64)
            acc64.fill(0.0)
        rf32 = cute.make_rmem_tensor((VEC,), Float32)
        rb16 = cute.make_rmem_tensor((VEC,), BFloat16)
        r_nxt = Float32(0.0)

        # Separate pipeline phases remove redundant q/j/t range checks
        # from the steady loop while retaining exact commit/wait ordering.
        ctx = (tidx, slot, lr, g0, gstep, mtok, H, nrows, dm_step, dh_step)
        gmem = (mX, mG, mDy, mRstd, mO1)
        shared = (sX, sDy, sLive)
        atoms = (atom, st32)
        regs = (rg, acc64, rf32, rb16)
        main_cta = g0 < n_pers
        for q in cutlass.range_constexpr(LD):
            m_x, h_x, r_nxt = self._step(
                Int32(q),
                n_iter,
                ctx,
                gmem,
                shared,
                atoms,
                regs,
                (m_x, h_x, r_nxt),
                sG,
                main_cta,
                0,
                q == 0,
            )
        for q in cutlass.range(LD, n_iter, unroll=1):
            m_x, h_x, r_nxt = self._step(
                q,
                n_iter,
                ctx,
                gmem,
                shared,
                atoms,
                regs,
                (m_x, h_x, r_nxt),
                sG,
                main_cta,
                1,
                False,
            )
        for q in cutlass.range(cutlass.max(LD, n_iter), n_iter + LD, unroll=1):
            m_x, h_x, r_nxt = self._step(
                q,
                n_iter,
                ctx,
                gmem,
                shared,
                atoms,
                regs,
                (m_x, h_x, r_nxt),
                sG,
                main_cta,
                2,
                False,
            )

        cute.arch.cp_async_wait_group(0)

        if const_expr(E == 3):
            for i in cutlass.range_constexpr(VEC):
                acc64[i] = acc64[i] + cute.arch.shuffle_sync_bfly(acc64[i], offset=TPR)
            sAcc64 = smem.allocate_tensor(
                Float64, cute.make_layout((self.nw, DH), stride=(DH, 1)), byte_alignment=16
            )
            warp = tidx // 32
            lane = tidx % 32
            if lane < TPR:
                for i in cutlass.range_constexpr(VEC):
                    sAcc64[warp, self._col(i, lr)] = acc64[i]
            cute.arch.barrier()
            if const_expr(self.atomic):
                if tidx < DH // 2:
                    vals = cute.make_rmem_tensor((2,), Float32)
                    for j in cutlass.range_constexpr(2):
                        col = tidx * 2 + j
                        f = sAcc64[0, col]
                        for w in cutlass.range_constexpr(1, self.nw):
                            f = f + sAcc64[w, col]
                        vals[j] = Float32(f)
                    cute.arch.atomic_add(mWs.iterator + tidx * 2, vals.load(), scope="gpu")
            else:
                if tidx < DH:
                    f = sAcc64[0, tidx]
                    for w in cutlass.range_constexpr(1, self.nw):
                        f = f + sAcc64[w, tidx]
                    mWs[bidx, tidx] = f
                cute.arch.barrier()
                # after this CTA's final stores: let the (PDL) finalize kernel launch
                cute.arch.griddepcontrol_launch_dependents()


class RingBwdGated4:
    """Entry 4 with has_ddg == 0 and zero-cotangent gating.  A row whose ddx is all zero has a = 0, so
    A = B = 0, pa = 0 and d_dy = r g16 pa, dx2 = r^2 ((3 A c - B) xh - c a - A u) and its gain term r dy pa
    are exactly zero for ANY finite x / dy: its x and dy are never read.  ddx runs LD row groups ahead,
    x / dy LX groups ahead and are issued only after the row's ddx has landed and is non-zero (16-lane
    packed-bf16 ballot over magnitude bits).  The x / dy rings are zero-initialised once so skipped slots
    hold finite values.  Own-granule copies: commit / wait groups only, no barrier in the row loop."""

    def __init__(
        self,
        dh: int,
        nt: int,
        lx: int,
        ld: int,
        cps: int,
        atomic: bool = False,
        compute_gate: bool = False,
        tail_sched: bool = False,
    ):
        assert dh in (64, 128) and ld >= 2 * lx and lx >= 1  # noqa: S101
        self.atomic = atomic
        self.compute_gate = compute_gate
        self.tail_sched = tail_sched
        self.dh = dh
        self.nt = nt
        self.tpr = 16
        self.vec = dh // self.tpr
        self.rpc = nt // self.tpr
        self.nw = nt // 32
        self.cw = 4
        self.nch = self.vec // self.cw
        self.lx = lx
        self.ld = ld
        self.cps = cps

    def _col(self, e, lr):
        return ((e // self.cw) * self.tpr + lr) * self.cw + (e % self.cw)

    def _ld(self, g_row, r_frag, lr):
        for k in range(self.nch):
            cute.autovec_copy(
                cute.local_tile(g_row, (self.cw,), (k * self.tpr + lr,)),
                cute.local_tile(r_frag, (self.cw,), (k,)),
            )

    def _st(self, atom, r_frag, g_row, lr):
        for k in range(self.nch):
            cute.copy(
                atom,
                cute.local_tile(r_frag, (self.cw,), (k,)),
                cute.local_tile(g_row, (self.cw,), (k * self.tpr + lr,)),
                cache_policy=Int64(L2_EVICT_LAST),
            )

    def _load(self, smem_tensor, tidx, stage, dst):
        tmp = cute.make_rmem_tensor((self.cw,), BFloat16)
        for k in range(self.nch):
            cute.autovec_copy(smem_tensor[None, tidx, k, stage], tmp)
            v = tmp.load().to(Float32)
            for j in range(self.cw):
                dst[k * self.cw + j] = v[j]

    @cute.jit
    def __call__(
        self,
        mX,
        mG,
        mDy,
        mDdx,
        mDdg,
        mRstd,
        mO1,
        mO2,
        mWs,
        eps: Float32,
        n_pers: Int32,
        n_stat: Int32,
        chunk_g: Int32,
        grid_ctas: Int32,
        stream,
    ):
        self.kernel(mX, mG, mDy, mDdx, mRstd, mO1, mO2, mWs, eps, n_pers, n_stat, chunk_g).launch(
            grid=[grid_ctas, 1, 1],
            block=[self.nt, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.cps,
            use_pdl=self.atomic,
        )

    @cute.jit
    def _issue_a(self, q, ctx, gmem, shared, atom, m_a, h_a):
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        SD = const_expr(self.ld + 1)
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mDdx = gmem[3]
        sA = shared[2]
        row_a = (bidx + q * gdim) * RPC + slot
        mc = m_a
        hc = h_a
        if row_a >= nrows:
            mc = mtok - 1
            hc = H - 1
        for k in cutlass.range_constexpr(self.nch):
            cute.copy(
                atom,
                cute.local_tile(mDdx[mc, hc, None], (self.cw,), (k * TPR + lr,)),
                sA[None, tidx, k, q % SD],
            )
        h_a = h_a + dh_step
        m_a = m_a + dm_step
        if h_a >= H:
            h_a = h_a - H
            m_a = m_a + 1
        return m_a, h_a

    @cute.jit
    def _issue_xy(self, j, ctx, gmem, shared, atom, m_x, h_x):
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        SX = const_expr(self.lx + 1)
        SD = const_expr(self.ld + 1)
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mX, mG, mDy, mDdx, mRstd, mO1, mO2 = gmem
        sX, sDy, sA, sLive = shared
        packed = cute.make_rmem_tensor((self.cw // 2,), Int32)
        magnitude = Int32(0)
        for k in cutlass.range_constexpr(self.nch):
            sbits = cute.recast_tensor(sA[None, tidx, k, j % SD], Int32)
            cute.autovec_copy(sbits, packed)
            for p in cutlass.range_constexpr(self.cw // 2):
                magnitude = magnitude | packed[p]
        ballot = cute.arch.vote_ballot_sync((magnitude & Int32(0x7FFF7FFF)) != Int32(0))
        live = ((ballot >> (tidx & 16)) & Int32(0xFFFF)) != Int32(0)
        if const_expr(self.compute_gate):
            sLive[tidx, j % SX] = Int32(live)
        row_j = (bidx + j * gdim) * RPC + slot
        rowc = cutlass.min(row_j, nrows - 1)
        mc = m_x
        hc = h_x
        if row_j >= nrows:
            mc = mtok - 1
            hc = H - 1
        if live:
            for k in cutlass.range_constexpr(self.nch):
                cute.copy(
                    atom,
                    cute.local_tile(mX[mc, hc, None], (self.cw,), (k * TPR + lr,)),
                    sX[None, tidx, k, j % SX],
                )
                cute.copy(
                    atom,
                    cute.local_tile(mDy[rowc, None], (self.cw,), (k * TPR + lr,)),
                    sDy[None, tidx, k, j % SX],
                )
        h_x = h_x + dh_step
        m_x = m_x + dm_step
        if h_x >= H:
            h_x = h_x - H
            m_x = m_x + 1
        return m_x, h_x

    @cute.jit
    def _compute(self, q, ctx, gmem, shared, atoms, regs, r_nxt):
        VEC = const_expr(self.vec)
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        LX = const_expr(self.lx)  # noqa: F841
        LD = const_expr(self.ld)
        SX = const_expr(self.lx + 1)
        SD = const_expr(self.ld + 1)
        inv_dh = Float32(1.0 / self.dh)  # noqa: F841
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mX, mG, mDy, mDdx, mRstd, mO1, mO2 = gmem
        sX, sDy, sA, sLive = shared
        atom, st32, st16 = atoms
        rg, acc64, rf32, rb16 = regs
        t = q - LD
        cute.arch.cp_async_wait_group(2 * LX)
        row = (bidx + t * gdim) * RPC + slot
        valid = row < nrows
        r = r_nxt
        r_nxt = mRstd[cutlass.min(row + gdim * RPC, nrows - 1)]
        live = True
        if const_expr(self.compute_gate):
            live = sLive[tidx, t % SX] != Int32(0)
        x = cute.make_rmem_tensor((VEC,), Float32)
        dy = cute.make_rmem_tensor((VEC,), Float32)
        a = cute.make_rmem_tensor((VEC,), Float32)
        u = cute.make_rmem_tensor((VEC,), Float32)
        su = Float32(0.0)
        sa = Float32(0.0)
        sb = Float32(0.0)
        if live:
            self._load(sX, tidx, t % SX, x)
            self._load(sDy, tidx, t % SX, dy)
            self._load(sA, tidx, t % SD, a)
            for i in cutlass.range_constexpr(VEC):
                u[i] = rg[i] * dy[i]
            for i in cutlass.range_constexpr(VEC):
                su = cute.fma(u[i], x[i], su)
                sa = cute.fma(a[i], x[i], sa)
                sb = cute.fma(u[i], a[i], sb)
        for o in cutlass.range_constexpr(4):
            su = su + cute.arch.shuffle_sync_bfly(su, offset=1 << o)
            sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=1 << o)
            sb = sb + cute.arch.shuffle_sync_bfly(sb, offset=1 << o)
        if live:
            c = (su * inv_dh) * r
            A = (sa * inv_dh) * r
            B = sb * inv_dh
            Ar = A * r
            coefr = cute.fma(Float32(3.0) * A, c, -B) * r
            pa = cute.make_rmem_tensor((VEC,), Float32)
            for i in cutlass.range_constexpr(VEC):
                pa[i] = cute.fma(-x[i], Ar, a[i])
            for i in cutlass.range_constexpr(VEC):
                rf32[i] = r * (rg[i] * pa[i])
            rb16.store(rf32.load().to(BFloat16))
            for i in cutlass.range_constexpr(VEC):
                tt = coefr * x[i]
                tt = cute.fma(-c, a[i], tt)
                tt = cute.fma(-A, u[i], tt)
                rf32[i] = r * (r * tt)
            if valid:
                r64 = Float64(r)
                for i in cutlass.range_constexpr(VEC):
                    acc64[i] = cute.fma(Float64(dy[i] * pa[i]), r64, acc64[i])
        else:
            rf32.fill(0.0)
            rb16.fill(0.0)
        if valid:
            self._st(st16, rb16, mO2[row, None], lr)
            self._st(st32, rf32, mO1[row, None], lr)
        return r_nxt

    @cute.jit
    def _step(
        self,
        q,
        n_iter,
        ctx,
        gmem,
        shared,
        atoms,
        regs,
        cursors,
        phase: cutlass.Constexpr[int],
        first: cutlass.Constexpr[bool],
    ):
        # phase 0: short prologue; 1: steady q,j,t all valid; 2: drain.
        LX = const_expr(self.lx)  # noqa: F841
        LD = const_expr(self.ld)
        RPC = const_expr(self.rpc)
        tidx, slot, lr, bidx, gdim, mtok, H, nrows, dm_step, dh_step = ctx
        mX, mG, mDy, mDdx, mRstd, mO1, mO2 = gmem
        atom, st32, st16 = atoms
        rg, acc64, rf32, rb16 = regs
        m_a, h_a, m_x, h_x, r_nxt = cursors
        if const_expr(phase == 1):
            m_a, h_a = self._issue_a(q, ctx, gmem, shared, atom, m_a, h_a)
        elif const_expr(phase == 0):
            if q < n_iter:
                m_a, h_a = self._issue_a(q, ctx, gmem, shared, atom, m_a, h_a)
        cute.arch.cp_async_commit_group()
        if const_expr(first):
            self._ld(mG, rg, lr)
            rg.store(rg.load().to(BFloat16).to(Float32))
            r_nxt = mRstd[cutlass.min(bidx * RPC + slot, nrows - 1)]
        cute.arch.cp_async_wait_group(2 * (LD - LX))
        j = q - (LD - LX)
        if const_expr(phase == 1):
            m_x, h_x = self._issue_xy(j, ctx, gmem, shared, atom, m_x, h_x)
        elif const_expr(phase == 0):
            if j >= 0:
                if j < n_iter:
                    m_x, h_x = self._issue_xy(j, ctx, gmem, shared, atom, m_x, h_x)
        else:
            if j < n_iter:
                m_x, h_x = self._issue_xy(j, ctx, gmem, shared, atom, m_x, h_x)
        cute.arch.cp_async_commit_group()
        if const_expr(phase != 0):
            r_nxt = self._compute(q, ctx, gmem, shared, atoms, regs, r_nxt)
        return m_a, h_a, m_x, h_x, r_nxt

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDy,
        mDdx,
        mRstd,
        mO1,
        mO2,
        mWs,
        eps: Float32,
        n_pers: Int32,
        n_stat: Int32,
        chunk_g: Int32,
    ):
        VEC = const_expr(self.vec)
        TPR = const_expr(self.tpr)  # noqa: F841
        RPC = const_expr(self.rpc)
        DH = const_expr(self.dh)
        NT = const_expr(self.nt)
        LX = const_expr(self.lx)  # noqa: F841
        LD = const_expr(self.ld)
        SX = const_expr(self.lx + 1)
        SD = const_expr(self.ld + 1)
        inv_dh = Float32(1.0 / self.dh)  # noqa: F841

        if const_expr(self.atomic):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        slot = tidx // TPR
        lr = tidx % TPR
        mtok = mX.shape[0]
        H = mX.shape[1]
        nrows = mtok * H

        smem = utils.SmemAllocator()
        sX = smem.allocate_tensor(
            BFloat16, cute.make_layout((self.cw, NT, self.nch, SX)), byte_alignment=16
        )
        sDy = smem.allocate_tensor(
            BFloat16, cute.make_layout((self.cw, NT, self.nch, SX)), byte_alignment=16
        )
        sA = smem.allocate_tensor(
            BFloat16, cute.make_layout((self.cw, NT, self.nch, SD)), byte_alignment=16
        )
        sLive = None
        if const_expr(self.compute_gate):
            sLive = smem.allocate_tensor(Int32, cute.make_layout((NT, SX)), byte_alignment=4)
        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=self.cw * BFloat16.width
        )
        st32 = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=self.cw * Float32.width
        )
        st16 = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=self.cw * BFloat16.width
        )

        # zero-initialise this thread's own x / dy slots (finite contents for rows that are skipped)
        zb = cute.make_rmem_tensor((self.cw,), BFloat16)
        zb.fill(0.0)
        for s in cutlass.range_constexpr(SX):
            for k in cutlass.range_constexpr(self.nch):
                cute.autovec_copy(zb, sX[None, tidx, k, s])
                cute.autovec_copy(zb, sDy[None, tidx, k, s])

        ngroups = (nrows + (RPC - 1)) // RPC
        g0 = bidx
        gstep = gdim
        n_iter = (ngroups - bidx + (gdim - 1)) // gdim
        if const_expr(self.tail_sched):
            gstep = n_pers
            n_iter = cutlass.min(n_stat, (ngroups - bidx + (n_pers - 1)) // n_pers)
            if bidx >= n_pers:
                g0 = n_pers * n_stat + (bidx - n_pers) * chunk_g
                gstep = 1
                n_iter = cutlass.max(cutlass.min(chunk_g, ngroups - g0), 0)
        step = gstep * RPC
        dm_step = step // H
        dh_step = step - dm_step * H
        # (token, head) of this thread's row in the next ddx (a_) and x (x_) row group to issue
        row0 = g0 * RPC + slot
        m_a = row0 // H
        h_a = row0 - m_a * H
        m_x = m_a
        h_x = h_a

        rg = cute.make_rmem_tensor((VEC,), Float32)
        acc64 = cute.make_rmem_tensor((VEC,), Float64)
        acc64.fill(0.0)
        rf32 = cute.make_rmem_tensor((VEC,), Float32)
        rb16 = cute.make_rmem_tensor((VEC,), BFloat16)
        r_nxt = Float32(0.0)

        # Fixed tuples carry tensors/fragments through inlined phase helpers;
        # only the scalar cursors and prefetched rstd are loop-carried returns.
        ctx = (tidx, slot, lr, g0, gstep, mtok, H, nrows, dm_step, dh_step)
        gmem = (mX, mG, mDy, mDdx, mRstd, mO1, mO2)
        shared = (sX, sDy, sA, sLive)
        atoms = (atom, st32, st16)
        regs = (rg, acc64, rf32, rb16)
        for q in cutlass.range_constexpr(LD):
            m_a, h_a, m_x, h_x, r_nxt = self._step(
                Int32(q),
                n_iter,
                ctx,
                gmem,
                shared,
                atoms,
                regs,
                (m_a, h_a, m_x, h_x, r_nxt),
                0,
                q == 0,
            )
        for q in cutlass.range(LD, n_iter, unroll=1):
            m_a, h_a, m_x, h_x, r_nxt = self._step(
                q,
                n_iter,
                ctx,
                gmem,
                shared,
                atoms,
                regs,
                (m_a, h_a, m_x, h_x, r_nxt),
                1,
                False,
            )
        for q in cutlass.range(cutlass.max(LD, n_iter), n_iter + LD, unroll=1):
            m_a, h_a, m_x, h_x, r_nxt = self._step(
                q,
                n_iter,
                ctx,
                gmem,
                shared,
                atoms,
                regs,
                (m_a, h_a, m_x, h_x, r_nxt),
                2,
                False,
            )

        cute.arch.cp_async_wait_group(0)

        for i in cutlass.range_constexpr(VEC):
            acc64[i] = acc64[i] + cute.arch.shuffle_sync_bfly(acc64[i], offset=TPR)
        sAcc64 = smem.allocate_tensor(
            Float64, cute.make_layout((self.nw, DH), stride=(DH, 1)), byte_alignment=16
        )
        warp = tidx // 32
        lane = tidx % 32
        if lane < TPR:
            for i in cutlass.range_constexpr(VEC):
                sAcc64[warp, self._col(i, lr)] = acc64[i]
        cute.arch.barrier()
        if tidx < DH:
            f = sAcc64[0, tidx]
            for w in cutlass.range_constexpr(1, self.nw):
                f = f + sAcc64[w, tidx]
            if const_expr(self.atomic):
                cute.arch.atomic_add(mWs.iterator + tidx, Float32(f), scope="gpu")
            else:
                mWs[bidx, tidx] = f
        if const_expr(not self.atomic):
            cute.arch.barrier()
            # after this CTA's final stores: let the (PDL) finalize kernel launch
            cute.arch.griddepcontrol_launch_dependents()


class ZeroGrad:
    """First non-PDL launch: initialize a gain-gradient destination for atomic deposits."""

    def __init__(self, dh: int):
        self.dh = dh

    @cute.jit
    def __call__(self, mOut: cute.Tensor, stream):
        self.kernel(mOut).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mOut: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < self.dh:
            mOut[tidx] = Float32(0.0)
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()


class Finalize64:
    """dg[j] = sum over the per-CTA fp64 partial rows, fixed reduction tree (deterministic), rounded
    once to fp32.  PDL-launched: griddepcontrol_wait before the first global read.  CTA = CPC columns x
    LN row lanes, FU partial rows of loads in flight per thread, a butterfly over the row lanes of a
    warp, a smem hop and a fixed-order sum over the warps."""

    def __init__(self, dh: int, fu: int = 8, nt: int = 512, cpc: int = 8):
        self.dh = dh
        self.nt = nt
        self.cpc = cpc
        self.lanes = nt // cpc
        self.nw = nt // 32
        self.fu = fu
        assert 32 % cpc == 0 and dh % cpc == 0 and self.nw >= 2  # noqa: S101

    @cute.jit
    def __call__(self, mWs: cute.Tensor, mOut: cute.Tensor, stream):
        self.kernel(mWs, mOut).launch(
            grid=[self.dh // self.cpc, 1, 1], block=[self.nt, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, mWs: cute.Tensor, mOut: cute.Tensor):
        cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        FU = const_expr(self.fu)
        LN = const_expr(self.lanes)
        NW = const_expr(self.nw)
        CPC = const_expr(self.cpc)
        WL = const_expr(32 // self.cpc)  # row lanes per warp
        c = tidx % CPC
        rl = tidx // CPC
        col = bidx * CPC + c
        npart = mWs.shape[0]
        acc = Float64(0.0)
        v = cute.make_rmem_tensor((FU,), Float64)
        nch = (npart + (LN * FU - 1)) // (LN * FU)
        for ch in cutlass.range(nch):
            for u in cutlass.range_constexpr(FU):
                p = (ch * FU + u) * LN + rl
                pc = p
                if p >= npart:
                    pc = npart - 1
                v[u] = mWs[pc, col]
            for u in cutlass.range_constexpr(FU):
                p = (ch * FU + u) * LN + rl
                if p < npart:
                    acc = acc + v[u]
        for j in cutlass.range_constexpr(int(math.log2(WL))):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=CPC << j)
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        sAcc = smem.allocate_tensor(
            Float64, cute.make_layout((NW, CPC), stride=(CPC, 1)), byte_alignment=16
        )
        if lane < CPC:
            sAcc[warp, lane] = acc
        cute.arch.barrier()
        if warp == 0:
            if lane < CPC:
                a2 = sAcc[0, lane]
                for w in cutlass.range_constexpr(1, NW):
                    a2 = a2 + sAcc[w, lane]
                mOut[bidx * CPC + lane] = a2.to(Float32)


# ---------------------------------------------------------------------------------------------- host
_FWD_CACHE = {}
_RING_CACHE = {}


def _sm_count(dev):
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_properties(key).multi_processor_count


def _balanced_grid(groups, cap):
    """Keep the minimum iteration count while avoiding a sparse final persistent sweep."""
    grid = min(groups, cap)
    if groups > grid:
        niter = (groups + grid - 1) // grid
        grid = (groups + niter - 1) // niter
    return grid


def _fake_strided(dt, dh):
    # x / ddx: 8-byte (4-element) chunks only need RS, HS % 4 == 0 (the declared scope)
    m = cute.sym_int()
    h = cute.sym_int()
    rs = cute.sym_int64(divisibility=4)
    hs = cute.sym_int64(divisibility=4)
    return make_fake_tensor(dt, (m, h, dh), stride=(rs, hs, 1), assumed_align=8)


def _fake_rows(dt, dh, r=None):
    r = cute.sym_int() if r is None else r
    return make_fake_tensor(dt, (r, dh), stride=(dh, 1), assumed_align=16)


def _get_compiled_fwd(dh, chunk):
    key = (dh, chunk)
    fn = _FWD_CACHE.get(key)
    if fn is not None:
        return fn
    kern = ForwardCpAsync(dh, chunk)
    m, h = cute.sym_int(), cute.sym_int()
    rs = cute.sym_int64(divisibility=chunk)
    hs = cute.sym_int64(divisibility=chunk)
    yrs = cute.sym_int64(divisibility=8)
    yhs = cute.sym_int64(divisibility=8)
    fx = make_fake_tensor(BFloat16, (m, h, dh), stride=(rs, hs, 1), assumed_align=2 * chunk)
    fg = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
    fy = make_fake_tensor(BFloat16, (m, h, dh), stride=(yrs, yhs, 1), assumed_align=16)
    fr = make_fake_tensor(Float32, (m, h), stride=(cute.sym_int64(), 1), assumed_align=4)
    compiled = cute.compile(
        kern,
        fx,
        fg,
        fy,
        fr,
        Float32(1e-6),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    fn = (compiled, kern.rpc)
    _FWD_CACHE[key] = fn
    return fn


def _get_compiled_ring(entry, hd, dh, n_sm, atomic=False, compute_gate=False, tail_sched=False):
    atomic = bool(atomic) if entry >= 3 else False
    compute_gate = bool(compute_gate) if entry == 4 and not hd else False
    tail_sched = bool(tail_sched) if entry in (2, 3) or (entry == 4 and not hd) else False
    stage_gain = bool(TAIL_STAGE_GAIN and tail_sched and entry in (2, 3))
    key = (
        entry,
        int(hd),
        dh,
        int(atomic),
        int(compute_gate),
        int(tail_sched),
        int(stage_gain),
        n_sm,
    )
    fn = _RING_CACHE.get(key)
    if fn is not None:
        return fn
    nt, stages, cps = _RING_CFG[entry]
    gcfg = _GATE_CFG.get(entry)
    if entry == 4 and not hd and _GATE4_CFG is not None:
        nt, lx, ld, cps = _GATE4_CFG
        k = RingBwdGated4(
            dh,
            nt,
            lx,
            ld,
            cps,
            atomic=atomic,
            compute_gate=compute_gate,
            tail_sched=tail_sched,
        )
    elif gcfg is not None:
        nt, lx, ld, cps = gcfg
        k = RingBwdGated(
            entry,
            dh,
            nt,
            lx,
            ld,
            cps,
            atomic=atomic,
            tail_sched=tail_sched,
            stage_gain=stage_gain,
        )
    else:
        k = RingBwd(entry, bool(hd), dh, nt, stages, cps, atomic=atomic)
    fx = _fake_strided(BFloat16, dh)
    fg = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
    r = cute.sym_int()
    fdy = _fake_rows(BFloat16, dh, r)
    frs = make_fake_tensor(Float32, (r,), stride=(1,), assumed_align=4)
    fdd = fddg = fo2 = fws = None
    fo1 = _fake_rows(Float32, dh, r)
    if entry == 4:
        fdd = _fake_strided(BFloat16, dh)
        fo2 = _fake_rows(BFloat16, dh, r)
        if hd:
            fddg = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
    if entry == 3:
        if atomic:
            fws = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
        else:
            fws = make_fake_tensor(Float64, (cute.sym_int(), dh), stride=(dh, 1), assumed_align=16)
    elif entry == 4:
        if atomic:
            fws = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
        else:
            fws = make_fake_tensor(Float64, (cute.sym_int(), dh), stride=(dh, 1), assumed_align=16)
    extra = (Int32(1), Int32(1), Int32(1)) if isinstance(k, (RingBwdGated, RingBwdGated4)) else ()
    row_fn = cute.compile(
        k,
        fx,
        fg,
        fdy,
        fdd,
        fddg,
        frs,
        fo1,
        fo2,
        fws,
        Float32(1e-6),
        *extra,
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    aux_fn = None
    if entry >= 3 and atomic:
        zk = ZeroGrad(dh)
        fout = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
        aux_fn = cute.compile(
            zk, fout, make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi"
        )
    elif entry >= 3:
        # one pass of FU partial rows per thread for the device-sized grid (the loop covers any count)
        fnt, fcpc = 512, 8
        lanes = fnt // fcpc
        fu = max(1, min(16, (n_sm * cps + lanes - 1) // lanes))
        fk = Finalize64(dh, fu=fu, nt=fnt, cpc=fcpc)
        fws2 = make_fake_tensor(Float64, (cute.sym_int(), dh), stride=(dh, 1), assumed_align=16)
        fout = make_fake_tensor(Float32, (dh,), stride=(1,), assumed_align=16)
        aux_fn = cute.compile(
            fk,
            fws2,
            fout,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    fn = (row_fn, aux_fn, k.rpc, cps)
    _RING_CACHE[key] = fn
    return fn


def _probe_jobs(which="all"):
    """Compile-only probe (GPU-less host): every class of kernel this file can launch."""
    jobs = []
    if which in ("all", "fwd"):
        jobs += [
            ("fwd", lambda: _get_compiled_fwd(128, 8)),
            ("fwd64", lambda: _get_compiled_fwd(64, 4)),
        ]
    for e in (2, 3, 4):
        if which in ("all", str(e)):
            jobs.append(("ring%d" % e, lambda e=e: _get_compiled_ring(e, 0, 128, 132)))
    if which in ("all", "3"):
        jobs.append(("ring3_atomic", lambda: _get_compiled_ring(3, 0, 128, 132, atomic=True)))
    if which in ("all", "4hd"):
        jobs.append(("ring4hd", lambda: _get_compiled_ring(4, 1, 128, 132)))
        jobs.append(("ring4hd_atomic", lambda: _get_compiled_ring(4, 1, 128, 132, atomic=True)))
    if which in ("all", "4"):
        jobs.append(("ring4_atomic", lambda: _get_compiled_ring(4, 0, 128, 132, atomic=True)))
    if which in ("all", "dh64"):
        jobs += [
            ("ring%d_64" % e, lambda e=e: _get_compiled_ring(e, 0, 64, 132)) for e in (2, 3, 4)
        ]
        jobs.append(("ring3_atomic_64", lambda: _get_compiled_ring(3, 0, 64, 132, atomic=True)))
        jobs.append(("ring4_atomic_64", lambda: _get_compiled_ring(4, 0, 64, 132, atomic=True)))
    return jobs


def run(x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2):
    e = int(entry)
    hd = int(has_ddg) if e == 4 else 0
    M, H, DH = x.shape
    R = M * H
    if R == 0:
        return
    n_sm = _sm_count(x.device)
    eps = float(eps)
    if e == 1:
        rs, hs, _ = x.stride()
        chunk = 8 if rs % 8 == 0 and hs % 8 == 0 else 4
        fwd_fn, rpc = _get_compiled_fwd(DH, chunk)
        grid = min((R + rpc - 1) // rpc, n_sm * FWD_CPS)
        fwd_fn(x, g, y, rstd_o, eps, grid)
        return
    atomic = (e == 3 and R >= 32768) or (e == 4 and R >= 131072)
    compute_gate = False
    tail_sched = False
    if e in (2, 3):
        ntp, _, _, cpsp = _GATE_CFG[e]
        rpcp = ntp // 16
        ngroups_probe = (R + rpcp - 1) // rpcp
        grid_probe = min(ngroups_probe, n_sm * cpsp)
        if e == 2:
            tail_sched = ngroups_probe >= TAIL_MIN_ITERS * grid_probe
        else:
            tail_sched = atomic and ngroups_probe >= OUTER_TAIL_MIN_ITERS * grid_probe
    elif e == 4 and not hd and atomic:
        nt4, _, _, cps4 = _GATE4_CFG
        rpc4 = nt4 // 16
        ngroups4_probe = (R + rpc4 - 1) // rpc4
        grid4_probe = min(ngroups4_probe, n_sm * cps4)
        tail_sched = ngroups4_probe >= DBL_TAIL_MIN_ITERS * grid4_probe
    row_fn, aux_fn, rpc, cps = _get_compiled_ring(
        e,
        hd,
        DH,
        n_sm,
        atomic=atomic,
        compute_gate=compute_gate,
        tail_sched=tail_sched,
    )
    grid = min((R + rpc - 1) // rpc, n_sm * cps)
    if e in (2, 3):
        ngroups = (R + rpc - 1) // rpc
        n_stat = (ngroups + grid - 1) // grid
        n_extra = 0
        chunk = TAIL_CHUNK_BWD
        if e == 2 and ngroups >= TAIL_MIN_ITERS * grid:
            n_stat = int(TAIL_STATIC_FRAC * ngroups / grid)
            n_extra = (ngroups - grid * n_stat + TAIL_CHUNK_BWD - 1) // TAIL_CHUNK_BWD
        elif e == 3 and atomic and ngroups >= OUTER_TAIL_MIN_ITERS * grid:
            chunk = OUTER_TAIL_CHUNK
            n_stat = int(OUTER_TAIL_STATIC_FRAC * ngroups / grid)
            n_extra = (ngroups - grid * n_stat + chunk - 1) // chunk
        sched = (grid, n_stat, chunk, grid + n_extra)
    if e == 4 and not hd:
        ngroups4 = (R + rpc - 1) // rpc
        n_stat4 = (ngroups4 + grid - 1) // grid
        n_extra4 = 0
        if atomic and ngroups4 >= DBL_TAIL_MIN_ITERS * grid:
            n_stat4 = int(DBL_TAIL_STATIC_FRAC * ngroups4 / grid)
            n_extra4 = (ngroups4 - grid * n_stat4 + DBL_TAIL_CHUNK - 1) // DBL_TAIL_CHUNK
        sched4 = (grid, n_stat4, DBL_TAIL_CHUNK, grid + n_extra4)
    if e == 2:
        row_fn(
            x, g, dy.view(R, DH), None, None, rstd.view(R), dx.view(R, DH), None, None, eps, *sched
        )
    elif e == 3:
        if atomic:
            aux_fn(dgo)
            row_fn(
                x,
                g,
                dy.view(R, DH),
                None,
                None,
                rstd.view(R),
                dxo.view(R, DH),
                None,
                dgo,
                eps,
                *sched,
            )
        else:
            ws = torch.empty((grid, DH), dtype=torch.float64, device=x.device)
            row_fn(
                x,
                g,
                dy.view(R, DH),
                None,
                None,
                rstd.view(R),
                dxo.view(R, DH),
                None,
                ws,
                eps,
                *sched,
            )
            aux_fn(ws, dgo)
    else:
        if atomic:
            aux_fn(dg2)
            if hd:
                row_fn(
                    x,
                    g,
                    dy.view(R, DH),
                    ddx,
                    ddg,
                    rstd.view(R),
                    dx2.view(R, DH),
                    d_dy.view(R, DH),
                    dg2,
                    eps,
                    grid,
                )
            else:
                row_fn(
                    x,
                    g,
                    dy.view(R, DH),
                    ddx,
                    None,
                    rstd.view(R),
                    dx2.view(R, DH),
                    d_dy.view(R, DH),
                    dg2,
                    eps,
                    *sched4,
                )
        else:
            ws = torch.empty((grid, DH), dtype=torch.float64, device=x.device)
            if hd:
                row_fn(
                    x,
                    g,
                    dy.view(R, DH),
                    ddx,
                    ddg,
                    rstd.view(R),
                    dx2.view(R, DH),
                    d_dy.view(R, DH),
                    ws,
                    eps,
                    grid,
                )
            else:
                row_fn(
                    x,
                    g,
                    dy.view(R, DH),
                    ddx,
                    None,
                    rstd.view(R),
                    dx2.view(R, DH),
                    d_dy.view(R, DH),
                    ws,
                    eps,
                    *sched4,
                )
            aux_fn(ws, dg2)
