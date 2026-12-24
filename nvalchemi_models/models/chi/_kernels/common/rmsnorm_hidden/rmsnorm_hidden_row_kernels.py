# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""bf16-backbone RMSNorm: forward, force, outer and double backward.

Entries 1-2 use one-row CTAs. Entry 3 uses persistent row groups with a positive-step
loop and next-row register prefetch. Entry 4 combines persistent static streams with
bounded tail CTAs, shared gain staging and lane-varying rstd prefetch.

Inputs are rounded to bf16 before FP32 row math. Fixed-order warp and shared-memory
reductions form the row statistics; FP64 coefficients protect unrounded backward
outputs. Default outer/double-backward gain gradients accumulate the FP32 row terms
in native FP64, merge row groups in fixed order and use a deterministic FP64 finalize.
The L2-resident outer path instead uses independent row/gain CTA roles and FP32 Kahan
gain accumulation with a fixed-order FP64 merge. The small-row accuracy path uses
FP64 row formulas. No reduction order depends on block scheduling.
"""

import operator

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Uint32, const_expr

_VEC = 4  # elements per vector access (16 B of fp32)


def _rne16(v):
    return v.to(BFloat16).to(Float32)


@cute.jit
def _rne16_packed(v):
    """Standard RNE narrowing, packed in pairs before exact FP32 widening."""
    packed = v.to(BFloat16).bitcast(Uint32)
    out = cute.make_rmem_tensor(v.shape, Float32)
    for i in cutlass.range_constexpr(cute.size(v.shape) // 2):
        pair = packed[i]
        c0 = cute.idx2crd(2 * i, v.shape)
        c1 = cute.idx2crd(2 * i + 1, v.shape)
        out[c0] = (pair << Uint32(16)).bitcast(Float32)
        out[c1] = (pair & Uint32(0xFFFF0000)).bitcast(Float32)
    return out.load()


class _RowKernel:
    """Entries 1-2: one-row forward and force CTAs.
    Each T-thread row group owns NV four-element vectors.
    Row statistics use warp shuffles and a fixed-order shared-memory merge."""

    def __init__(
        self,
        entry: int,
        has_ddg: int,
        threads: int,
        nv: int,
        ctas_per_sm: int,
        groups: int = 1,
        stages: int = 0,
        rows: int = 2,
        full: int = 0,
        compact: int = 0,
    ):
        self.compact = compact
        self.full = full
        self.rows = rows
        self.groups = groups
        self.entry = entry
        self.threads = threads
        self.nv = nv
        self.warps = threads // 32
        self.ctas_per_sm = ctas_per_sm

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mR: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float32,
        inv_d: Float64,
        grid_n: Int32,
        stream,
    ):
        nr, dh = mX.shape
        compact_layout = cute.make_layout((nr, dh), stride=(dh, 1))
        if const_expr(self.compact == 1):
            mX = cute.make_tensor(mX.iterator, compact_layout)
        mO1 = cute.make_tensor(mO1.iterator, compact_layout)
        if const_expr(self.entry >= 2):
            mDY = cute.make_tensor(mDY.iterator, compact_layout)
        self.kernel(mX, mG, mDY, mDDX, mQ, mR, mO1, mO2, mRO, mPart, eps, inv_d).launch(
            grid=[grid_n, 1, 1],
            block=[self.threads * self.groups, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mR: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float32,
        inv_d: Float64,
    ):
        E = const_expr(self.entry)
        NV = const_expr(self.nv)
        T = const_expr(self.threads)
        W = const_expr(self.warps)
        R = const_expr(self.groups)
        FULL = const_expr(self.full == 1)
        PAIRED = const_expr(E == 2 and FULL)
        tidx_c, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        warp_c = cute.arch.warp_idx()
        grp = tidx_c // T
        tidx = tidx_c - grp * T
        warp = warp_c - grp * W
        vid = bidx * R + grp
        vgdim = gdim * R
        M = mX.shape[0]
        DH = mX.shape[1]
        Df = Float32(DH)
        smem = cutlass.utils.SmemAllocator()
        RC = const_expr(4)
        RW = const_expr(W)
        red = smem.allocate_tensor(Float32, cute.make_layout((RC, RW, 2, R)), byte_alignment=16)
        vidx = [tidx + j * T for j in range(NV)]
        if const_expr(FULL):
            valid = [True for j in range(NV)]
        else:
            valid = [vidx[j] * _VEC < DH for j in range(NV)]
        g16 = None
        if const_expr(not PAIRED):
            frG = cute.make_rmem_tensor((_VEC, NV), Float32)
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(cute.local_tile(mG, (_VEC,), (vidx[j],)), frG[None, j])
                else:
                    frG[None, j].fill(0.0)
            g16 = _rne16(frG.load())
        nX = cute.make_rmem_tensor((_VEC, NV), Float32)
        nDY = None
        if const_expr(E >= 2):
            nDY = cute.make_rmem_tensor((_VEC, NV), BFloat16)
        row0 = cutlass.min(vid, M - 1)
        gx0 = mX[row0, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gx0, (_VEC,), (vidx[j],)), nX[None, j])
            else:
                nX[None, j].fill(0.0)
        if const_expr(E >= 2):
            gdy0 = mDY[row0, None]
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(cute.local_tile(gdy0, (_VEC,), (vidx[j],)), nDY[None, j])
                else:
                    nDY[None, j].fill(0.0)
        nR = Float32(0.0)
        if const_expr(E >= 2):
            nR = mR[cutlass.min(vid, M - 1)]
        if const_expr(PAIRED):
            frG = cute.make_rmem_tensor((_VEC, NV), Float32)
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(cute.local_tile(mG, (_VEC,), (vidx[j],)), frG[None, j])
                else:
                    frG[None, j].fill(0.0)
            g16 = _rne16_packed(frG.load())
        buf = Int32(0)
        for row in cutlass.range(vid, M, vgdim, unroll=1):
            x16 = None
            dyf = None
            r = nR
            if const_expr(PAIRED):
                x16 = _rne16_packed(nX.load())
            else:
                x16 = _rne16(nX.load())
            if const_expr(E >= 2):
                dyf = nDY.load().to(Float32)
            nrow = row + vgdim
            if const_expr(self.rows != 1) and nrow < M:
                gxn = mX[nrow, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gxn, (_VEC,), (vidx[j],)), nX[None, j])
                if const_expr(E >= 2):
                    gdyn = mDY[nrow, None]
                    for j in cutlass.range_constexpr(NV):
                        if valid[j]:
                            cute.autovec_copy(
                                cute.local_tile(gdyn, (_VEC,), (vidx[j],)), nDY[None, j]
                            )
                if const_expr(E >= 2):
                    nR = mR[nrow]
            u = None
            if const_expr(E >= 2):
                u = g16 * dyf
            if const_expr(E == 1):
                p0 = (x16 * x16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            else:
                p0 = (u * x16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            p0 = cute.arch.warp_reduction(p0, operator.add)
            s0 = p0
            if const_expr(W > 1):
                if lane == 0:
                    red[0, warp, buf, grp] = p0
                if const_expr(R == 1):
                    cute.arch.barrier()
                else:
                    cute.arch.barrier(barrier_id=grp + 1, number_of_threads=T)
                s0 = red[0, 0, buf, grp]
                for w in cutlass.range_constexpr(1, W):
                    s0 = s0 + red[0, w, buf, grp]
            buf = buf ^ 1
            gO1 = mO1[row, None]
            if const_expr(E == 1):
                r = cute.rsqrt(s0 / Df + eps)
                yv = x16 * g16 * r
                oY = cute.make_rmem_tensor((_VEC, NV), BFloat16)
                oY.store(yv.to(BFloat16))
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(oY[None, j], cute.local_tile(gO1, (_VEC,), (vidx[j],)))
                if tidx == 0:
                    mRO[row] = r
            else:
                kk = r * r * r * s0 / Df
                dxv = r * u - x16 * kk
                oD = cute.make_rmem_tensor((_VEC, NV), Float32)
                oD.store(_rne16(dxv))
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(oD[None, j], cute.local_tile(gO1, (_VEC,), (vidx[j],)))


class _OuterPositive:
    """Entry 3: persistent outer-backward row groups with a positive-step loop.
    Next-row register prefetch overlaps work; native FP64 gain sums
    merge over row groups in fixed order before deterministic finalization."""

    def __init__(
        self,
        entry: int,
        has_ddg: int,
        threads: int,
        nv: int,
        ctas_per_sm: int,
        groups: int = 1,
        stages: int = 0,
        rows: int = 2,
        full: int = 0,
        compact: int = 0,
    ):
        self.compact = compact
        self.full = full
        self.rows = rows
        self.groups = groups
        self.threads = threads
        self.nv = nv
        self.warps = threads // 32
        self.ctas_per_sm = ctas_per_sm

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mR: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float32,
        inv_d: Float64,
        grid_n: Int32,
        stream,
    ):
        nr, dh = mX.shape
        compact_layout = cute.make_layout((nr, dh), stride=(dh, 1))
        if const_expr(self.compact == 1):
            mX = cute.make_tensor(mX.iterator, compact_layout)
        mO1 = cute.make_tensor(mO1.iterator, compact_layout)
        mDY = cute.make_tensor(mDY.iterator, compact_layout)
        mPart = cute.make_tensor(mPart.iterator, cute.make_layout((grid_n, dh), stride=(dh, 1)))
        self.kernel(mX, mG, mDY, mDDX, mQ, mR, mO1, mO2, mRO, mPart, eps, inv_d).launch(
            grid=[grid_n, 1, 1],
            block=[self.threads * self.groups, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mR: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float32,
        inv_d: Float64,
    ):
        NV = const_expr(self.nv)
        T = const_expr(self.threads)
        W = const_expr(self.warps)
        R = const_expr(self.groups)
        FULL = const_expr(self.full == 1)
        tidx_c, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        warp_c = cute.arch.warp_idx()
        grp = tidx_c // T
        tidx = tidx_c - grp * T
        warp = warp_c - grp * W
        vid = bidx * R + grp
        vgdim = gdim * R
        M = mX.shape[0]
        DH = mX.shape[1]
        smem = cutlass.utils.SmemAllocator()
        RC = const_expr(1)
        RW = const_expr((W + 3) // 4 * 4)
        red = smem.allocate_tensor(Float32, cute.make_layout((RC, RW, 2, R)), byte_alignment=16)
        sP = None
        if const_expr(R > 1):
            sP = smem.allocate_tensor(
                Float32, cute.make_layout((_VEC, T, NV, R)), byte_alignment=16
            )
        vidx = [tidx + j * T for j in range(NV)]
        if const_expr(FULL):
            valid = [True for j in range(NV)]
        else:
            valid = [vidx[j] * _VEC < DH for j in range(NV)]
        frG = cute.make_rmem_tensor((_VEC, NV), Float32)
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(mG, (_VEC,), (vidx[j],)), frG[None, j])
            else:
                frG[None, j].fill(0.0)
        if const_expr(T >= 160):
            g16 = _rne16_packed(frG.load())
        else:
            g16 = _rne16(frG.load())
        nX = cute.make_rmem_tensor((_VEC, NV), Float32)
        nDY = cute.make_rmem_tensor((_VEC, NV), BFloat16)
        acc = cute.make_rmem_tensor((_VEC, NV), Float64)
        acc.fill(0.0)
        row0 = cutlass.min(vid, M - 1)
        gx0 = mX[row0, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gx0, (_VEC,), (vidx[j],)), nX[None, j])
            else:
                nX[None, j].fill(0.0)
        gdy0 = mDY[row0, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gdy0, (_VEC,), (vidx[j],)), nDY[None, j])
            else:
                nDY[None, j].fill(0.0)
        nR = Float32(0.0)
        nR = mR[cutlass.min(vid, M - 1)]
        buf = Int32(0)
        row = vid
        while row < M:
            r = nR
            if const_expr(T >= 160):
                x16 = _rne16_packed(nX.load())
            else:
                x16 = _rne16(nX.load())
            dyf = nDY.load().to(Float32)
            nrow = row + vgdim
            if const_expr(self.rows != 1) and nrow < M:
                gxn = mX[nrow, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gxn, (_VEC,), (vidx[j],)), nX[None, j])
                gdyn = mDY[nrow, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gdyn, (_VEC,), (vidx[j],)), nDY[None, j])
                nR = mR[nrow]
            t = dyf * x16 * r
            acc.store(acc.load() + t.to(Float64))
            u = g16 * dyf
            p0 = (u * x16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            p0 = cute.arch.warp_reduction(p0, operator.add)
            s0 = p0
            if const_expr(W > 1):
                if lane == 0:
                    red[0, warp, buf, grp] = p0
                if const_expr(R == 1):
                    cute.arch.barrier()
                else:
                    cute.arch.barrier(barrier_id=grp + 1, number_of_threads=T)
                dense_red = red[0, None, buf, grp]
                if const_expr(T >= 512 and NV > 1):
                    warp_chunk = cute.make_rmem_tensor((4,), Float32)
                    cute.autovec_copy(cute.local_tile(dense_red, (4,), (0,)), warp_chunk)
                    s0 = warp_chunk[0]
                    for w in cutlass.range_constexpr(1, 4):
                        s0 = s0 + warp_chunk[w]
                    for q in cutlass.range(1, W // 4, unroll=1):
                        cute.autovec_copy(cute.local_tile(dense_red, (4,), (q,)), warp_chunk)
                        for w in cutlass.range_constexpr(4):
                            s0 = s0 + warp_chunk[w]
                    for q in cutlass.range_constexpr(W % 4):
                        s0 = s0 + dense_red[W // 4 * 4 + q]
                else:
                    warp_sums = cute.make_rmem_tensor((W,), Float32)
                    for q in cutlass.range_constexpr(W // 4):
                        cute.autovec_copy(
                            cute.local_tile(dense_red, (4,), (q,)),
                            cute.local_tile(warp_sums, (4,), (q,)),
                        )
                    for q in cutlass.range_constexpr(W % 4):
                        warp_sums[W // 4 * 4 + q] = dense_red[W // 4 * 4 + q]
                    s0 = warp_sums[0]
                    for w in cutlass.range_constexpr(1, W):
                        s0 = s0 + warp_sums[w]
            buf = buf ^ 1
            gO1 = mO1[row, None]
            rd = Float64(r)
            kk = Float32(rd * rd * rd * Float64(s0) * inv_d)
            dxv = r * u - x16 * kk
            oD = cute.make_rmem_tensor((_VEC, NV), Float32)
            oD.store(dxv)
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(oD[None, j], cute.local_tile(gO1, (_VEC,), (vidx[j],)))
            row = nrow
        oP = cute.make_rmem_tensor((_VEC, NV), Float32)
        oP.store(acc.load().to(Float32))
        gP = mPart[bidx, None]
        if const_expr(R == 1):
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(oP[None, j], cute.local_tile(gP, (_VEC,), (vidx[j],)))
        else:
            for j in cutlass.range_constexpr(NV):
                cute.autovec_copy(oP[None, j], sP[None, tidx, j, grp])
            cute.arch.barrier()
            if grp == 0:
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        for k in cutlass.range_constexpr(_VEC):
                            if const_expr(R == 2):
                                oP[k, j] = sP[k, tidx, j, 0] + sP[k, tidx, j, 1]
                            else:
                                t = Float64(sP[k, tidx, j, 0])
                                for q in cutlass.range_constexpr(1, R):
                                    t = t + Float64(sP[k, tidx, j, q])
                                oP[k, j] = Float32(t)
                        cute.autovec_copy(oP[None, j], cute.local_tile(gP, (_VEC,), (vidx[j],)))


class _RowKernelT:
    """Entry 4: persistent static streams plus bounded hardware-scheduled tail CTAs.
    Each T-thread row group owns NV 4-element vectors. Static CTA bidx streams
    bidx*R+grp + k*nstat*R below ms; a tail CTA owns its fixed R*Q-row interval."""

    def __init__(
        self,
        entry: int,
        has_ddg: int,
        threads: int,
        nv: int,
        ctas_per_sm: int,
        groups: int = 1,
        rows: int = 2,
        q: int = 1,
        gsm: int = 0,
        full: int = 0,
        compact: int = 0,
    ):
        self.compact = compact
        self.full = full
        self.gsm = gsm
        self.rows = rows
        self.q = q
        self.groups = groups
        self.entry = entry
        self.has_ddg = has_ddg
        self.threads = threads
        self.nv = nv
        self.warps = threads // 32
        self.ctas_per_sm = ctas_per_sm
        self.nval = 4 if has_ddg else 3

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mR: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float32,
        inv_d: Float64,
        grid_n: Int32,
        nstat: Int32,
        ms: Int32,
        stream,
    ):
        nr, dh = mX.shape
        compact_layout = cute.make_layout((nr, dh), stride=(dh, 1))
        if const_expr(self.compact == 1):
            mX = cute.make_tensor(mX.iterator, compact_layout)
        mO1 = cute.make_tensor(mO1.iterator, compact_layout)
        mDY = cute.make_tensor(mDY.iterator, compact_layout)
        mO2 = cute.make_tensor(mO2.iterator, compact_layout)
        if const_expr(self.compact == 1):
            mDDX = cute.make_tensor(mDDX.iterator, compact_layout)
        mPart = cute.make_tensor(mPart.iterator, cute.make_layout((grid_n, dh), stride=(dh, 1)))
        self.kernel(mX, mG, mDY, mDDX, mQ, mR, mO1, mO2, mRO, mPart, eps, inv_d, nstat, ms).launch(
            grid=[grid_n, 1, 1],
            block=[self.threads * self.groups, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mR: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float32,
        inv_d: Float64,
        nstat: Int32,
        ms: Int32,
    ):
        HD = const_expr(self.has_ddg == 1)
        NV = const_expr(self.nv)
        T = const_expr(self.threads)
        W = const_expr(self.warps)
        NVAL = const_expr(self.nval)
        R = const_expr(self.groups)
        Q = const_expr(self.q)
        FULL = const_expr(self.full == 1)
        tidx_c, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp_c = cute.arch.warp_idx()
        grp = tidx_c // T
        tidx = tidx_c - grp * T
        warp = warp_c - grp * W
        M = mX.shape[0]
        DH = mX.shape[1]
        start = bidx * R + grp
        end = ms
        step = nstat * R
        if bidx >= nstat:
            tbase = ms + (bidx - nstat) * (R * Q)
            start = tbase + grp
            end = cutlass.min(tbase + R * Q, M)
            step = Int32(R)
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((4, W, 2, R)), byte_alignment=16)
        sP = None
        if const_expr(R > 1):
            sP = smem.allocate_tensor(
                Float32, cute.make_layout((_VEC, T, NV, R)), byte_alignment=16
            )
        vidx = [tidx + j * T for j in range(NV)]
        if const_expr(FULL):
            valid = [True for j in range(NV)]
        else:
            valid = [vidx[j] * _VEC < DH for j in range(NV)]
        GSM = const_expr(self.gsm)
        sG = None
        sQ = None
        if const_expr(GSM):
            sG = smem.allocate_tensor(Float32, cute.make_layout((_VEC, T, NV)), byte_alignment=16)
            if const_expr(HD):
                sQ = smem.allocate_tensor(
                    Float32, cute.make_layout((_VEC, T, NV)), byte_alignment=16
                )
        frG = cute.make_rmem_tensor((_VEC, NV), Float32)
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(mG, (_VEC,), (vidx[j],)), frG[None, j])
            else:
                frG[None, j].fill(0.0)
        g16 = _rne16_packed(frG.load())
        q16 = None
        frQ = None
        if const_expr(HD):
            frQ = cute.make_rmem_tensor((_VEC, NV), Float32)
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(cute.local_tile(mQ, (_VEC,), (vidx[j],)), frQ[None, j])
                else:
                    frQ[None, j].fill(0.0)
            q16 = _rne16_packed(frQ.load())
        if const_expr(GSM):
            if grp == 0:
                frG.store(g16)
                for j in cutlass.range_constexpr(NV):
                    cute.autovec_copy(frG[None, j], sG[None, tidx, j])
                if const_expr(HD):
                    frQ.store(q16)
                    for j in cutlass.range_constexpr(NV):
                        cute.autovec_copy(frQ[None, j], sQ[None, tidx, j])
            cute.arch.barrier()
        nX = cute.make_rmem_tensor((_VEC, NV), Float32)
        nDY = cute.make_rmem_tensor((_VEC, NV), BFloat16)
        nDDX = cute.make_rmem_tensor((_VEC, NV), Float32)
        # FP64 sum of the existing FP32 per-row gain terms. The state has
        # the same bit width as the previous FP32 Kahan sum/correction pair.
        acc = cute.make_rmem_tensor((_VEC, NV), Float64)
        acc.fill(0.0)
        row0 = cutlass.min(start, M - 1)
        gx0 = mX[row0, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gx0, (_VEC,), (vidx[j],)), nX[None, j])
            else:
                nX[None, j].fill(0.0)
        gdy0 = mDY[row0, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gdy0, (_VEC,), (vidx[j],)), nDY[None, j])
            else:
                nDY[None, j].fill(0.0)
        gdd0 = mDDX[row0, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gdd0, (_VEC,), (vidx[j],)), nDDX[None, j])
            else:
                nDDX[None, j].fill(0.0)
        nR = Float32(0.0)
        nR = mR[cutlass.min(row0 + lane, M - 1)]
        buf = Int32(0)
        for row in cutlass.range(start, end, step, unroll=1):
            r = nR
            r = cute.arch.shuffle_sync(nR, 0)
            rd = Float64(r)
            r2d = rd * rd
            r3d = r2d * rd
            x16 = _rne16_packed(nX.load())
            dyf = nDY.load().to(Float32)
            a16 = _rne16_packed(nDDX.load())
            nrow = row + step
            if const_expr(self.rows != 1) and nrow < end:
                gxn = mX[nrow, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gxn, (_VEC,), (vidx[j],)), nX[None, j])
                gdyn = mDY[nrow, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gdyn, (_VEC,), (vidx[j],)), nDY[None, j])
                gddn = mDDX[nrow, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gddn, (_VEC,), (vidx[j],)), nDDX[None, j])
                nR = mR[cutlass.min(nrow + lane, M - 1)]
            if const_expr(GSM):
                for j in cutlass.range_constexpr(NV):
                    cute.autovec_copy(sG[None, tidx, j], frG[None, j])
                g16 = frG.load()
                if const_expr(HD):
                    for j in cutlass.range_constexpr(NV):
                        cute.autovec_copy(sQ[None, tidx, j], frQ[None, j])
                    q16 = frQ.load()
            u = g16 * dyf
            p0 = (u * x16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            p1 = (a16 * x16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            p2 = (u * a16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            p3 = Float32(0.0)
            if const_expr(HD):
                p3 = (q16 * dyf * x16).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            RSC = const_expr(W > 1)
            if const_expr(not RSC):
                p0 = cute.arch.warp_reduction(p0, operator.add)
                p1 = cute.arch.warp_reduction(p1, operator.add)
                p2 = cute.arch.warp_reduction(p2, operator.add)
                if const_expr(NVAL > 3):
                    p3 = cute.arch.warp_reduction(p3, operator.add)
            s0 = p0
            s1 = p1
            s2 = p2
            s3 = p3
            if const_expr(W > 1):
                if const_expr(RSC):
                    ka = p0
                    sa = p2
                    if lane >= 16:
                        ka = p2
                        sa = p0
                    ka = ka + cute.arch.shuffle_sync_bfly(sa, offset=16)
                    if const_expr(HD):
                        kb = p1
                        sb = p3
                        if lane >= 16:
                            kb = p3
                            sb = p1
                        kb = kb + cute.arch.shuffle_sync_bfly(sb, offset=16)
                    else:
                        # The fourth octet is unused for HD0. Let it carry a
                        # duplicate p1 subtotal so all full-width slots exist.
                        kb = p1 + cute.arch.shuffle_sync_bfly(p1, offset=16)
                    kv = ka
                    sv = kb
                    if lane & 8 != 0:
                        kv = kb
                        sv = ka
                    kv = kv + cute.arch.shuffle_sync_bfly(sv, offset=8)
                    kv = kv + cute.arch.shuffle_sync_bfly(kv, offset=4)
                    kv = kv + cute.arch.shuffle_sync_bfly(kv, offset=2)
                    kv = kv + cute.arch.shuffle_sync_bfly(kv, offset=1)
                    if lane & 7 == 0:
                        if const_expr(NVAL > 3 or (NV == 2 and W in (8, 16))):
                            red[lane >> 3, warp, buf, grp] = kv
                        elif lane < 24:
                            red[lane >> 3, warp, buf, grp] = kv
                elif lane == 0:
                    red[0, warp, buf, grp] = p0
                if const_expr(R == 1):
                    cute.arch.barrier()
                else:
                    cute.arch.barrier(barrier_id=grp + 1, number_of_threads=T)
                if const_expr(NV == 2 and 3 <= W <= 16):
                    stat_id = lane % 4
                    stat_warp = lane // 4
                    if const_expr(not HD and W in (8, 16)):
                        stat_value = Float64(red[stat_id, stat_warp, buf, grp])
                        if const_expr(W > 8):
                            stat_value = stat_value + Float64(red[stat_id, stat_warp + 8, buf, grp])
                    else:
                        stat_value = Float64(0.0)
                        if stat_warp < W and stat_id < NVAL:
                            stat_value = Float64(red[stat_id, stat_warp, buf, grp])
                        if const_expr(W > 8):
                            if stat_warp + 8 < W and stat_id < NVAL:
                                stat_value = stat_value + Float64(
                                    red[stat_id, stat_warp + 8, buf, grp]
                                )
                    stat_value = stat_value + cute.arch.shuffle_sync_bfly(stat_value, offset=4)
                    stat_value = stat_value + cute.arch.shuffle_sync_bfly(stat_value, offset=8)
                    stat_value = stat_value + cute.arch.shuffle_sync_bfly(stat_value, offset=16)
                    stat32 = Float32(stat_value)
                    s0 = cute.arch.shuffle_sync(stat32, 0)
                    s1 = cute.arch.shuffle_sync(stat32, 1)
                    s2 = cute.arch.shuffle_sync(stat32, 2)
                    if const_expr(NVAL > 3):
                        s3 = cute.arch.shuffle_sync(stat32, 3)
                else:
                    s0 = red[0, 0, buf, grp]
                    s1 = red[1, 0, buf, grp]
                    s2 = red[2, 0, buf, grp]
                    if const_expr(NVAL > 3):
                        s3 = red[3, 0, buf, grp]
                    for w in cutlass.range_constexpr(1, W):
                        s0 = s0 + red[0, w, buf, grp]
                        s1 = s1 + red[1, w, buf, grp]
                        s2 = s2 + red[2, w, buf, grp]
                        if const_expr(NVAL > 3):
                            s3 = s3 + red[3, w, buf, grp]
            buf = buf ^ 1
            gO1 = mO1[row, None]
            Ad = rd * Float64(s1) * inv_d
            cd = rd * Float64(s0) * inv_d
            Bd = Float64(s2) * inv_d
            alphad = r3d * (Float64(3.0) * Ad * cd - Bd)
            if const_expr(HD):
                alphad = alphad - r2d * (rd * Float64(s3) * inv_d)
            Ar = Float32(rd * Ad)
            alpha = Float32(alphad)
            beta = Float32(r2d * cd)
            gamma = Float32(r2d * Ad)
            pa = a16 - x16 * Ar
            if const_expr(HD):
                ddy = (g16 * pa + q16 * x16) * r
            else:
                ddy = g16 * pa * r
            dx2v = x16 * alpha - a16 * beta - u * gamma
            if const_expr(HD):
                dx2v = dx2v + q16 * dyf * r
            oB = cute.make_rmem_tensor((_VEC, NV), BFloat16)
            oB.store(ddy.to(BFloat16))
            oF = cute.make_rmem_tensor((_VEC, NV), Float32)
            oF.store(dx2v)
            gO2 = mO2[row, None]
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(oB[None, j], cute.local_tile(gO1, (_VEC,), (vidx[j],)))
                    cute.autovec_copy(oF[None, j], cute.local_tile(gO2, (_VEC,), (vidx[j],)))
            t = dyf * r * pa
            acc.store(acc.load() + t.to(Float64))
        oP = cute.make_rmem_tensor((_VEC, NV), Float32)
        oP.store(acc.load().to(Float32))
        gP = mPart[bidx, None]
        if const_expr(R == 1):
            for j in cutlass.range_constexpr(NV):
                if valid[j]:
                    cute.autovec_copy(oP[None, j], cute.local_tile(gP, (_VEC,), (vidx[j],)))
        else:
            for j in cutlass.range_constexpr(NV):
                cute.autovec_copy(oP[None, j], sP[None, tidx, j, grp])
            cute.arch.barrier()
            if grp == 0:
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        for k in cutlass.range_constexpr(_VEC):
                            if const_expr(R == 2):
                                oP[k, j] = sP[k, tidx, j, 0] + sP[k, tidx, j, 1]
                            else:
                                t = Float64(sP[k, tidx, j, 0])
                                for q in cutlass.range_constexpr(1, R):
                                    t = t + Float64(sP[k, tidx, j, q])
                                oP[k, j] = Float32(t)
                        cute.autovec_copy(oP[None, j], cute.local_tile(gP, (_VEC,), (vidx[j],)))


class _Finalize:
    """out[col] = sum over the G partial rows in fp64 (fixed order), rounded once to fp32.  CTA = FW warps x C
    columns: lane l reads column l % C of partial rows (warp-slot) * (32 / C) + l / C + k * STEP, B independent
    loads per batch, batches in row order; the per-thread fp64 sums are then added in (lane-row, warp) order."""

    def __init__(self, fw: int, cols: int, batch: int):
        self.fw = fw
        self.cols = cols
        self.batch = batch

    @cute.jit
    def __call__(self, mPart: cute.Tensor, mOut: cute.Tensor, stream):
        DH = mPart.shape[1]
        self.kernel(mPart, mOut).launch(
            grid=[DH // self.cols, 1, 1], block=[self.fw * 32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, mPart: cute.Tensor, mOut: cute.Tensor):
        FW = const_expr(self.fw)
        C = const_expr(self.cols)
        B = const_expr(self.batch)
        RPW = const_expr(32 // C)
        STEP = const_expr(FW * RPW)
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        G = mPart.shape[0]
        cl = lane % C
        rl = lane // C
        col = bidx * C + cl

        smem = cutlass.utils.SmemAllocator()
        sS = smem.allocate_tensor(Float64, cute.make_layout((C, FW)), byte_alignment=16)

        base = warp * RPW + rl
        s = Float64(0.0)
        nb = (G + B * STEP - 1) // (B * STEP)
        for bi in cutlass.range(0, nb, 1, unroll=1):
            r0 = base + bi * (B * STEP)
            vals = []
            for i in cutlass.range_constexpr(B):
                vals.append(mPart[cutlass.min(r0 + i * STEP, G - 1), col])  # noqa: PERF401
            for i in cutlass.range_constexpr(B):
                v = vals[i]
                if r0 + i * STEP >= G:
                    v = Float32(0.0)
                s = s + Float64(v)
        # lanes holding the same column (l % C) combine with a fixed xor tree, then the warps in index order
        off = C
        while off < 32:
            s = s + cute.arch.shuffle_sync_bfly(s, offset=off)
            off = off * 2
        if rl == 0:
            sS[cl, warp] = s
        cute.arch.barrier()
        if warp == 0:
            if lane < C:
                t = sS[lane, 0]
                for w in cutlass.range_constexpr(1, FW):
                    t = t + sS[lane, w]
                mOut[bidx * C + lane] = Float32(t)


# ------------------------------------------------------------------------------------------------ host
_THREADS_PER_SM = {1: 1280, 2: 1024, 3: 768, 4: 512}
_STAGES = {
    1: 0,
    2: 0,
    3: 0,
    4: 0,
}  # cp.async ring depth per entry (0: two-row CTAs / register prefetch)
_NV = {
    1: 4,
    2: 4,
    3: 2,
    4: 2,
}  # 4-element vectors per thread per row (row group = 32 * DH / (128 nv) threads)
_RING_SMEM = 150 * 1024  # bytes of cp.async ring per CTA (A100: 164 KB of shared memory per SM)
_FIN_WARPS = 9
_FIN_COLS = 16
_FIN_BATCH = {3: 6, 4: 6}  # loads per lane per batch; runtime loop handles all partial rows
_ROWS = {1: 1, 2: 1}  # rows per CTA of the non-persistent fwd / force kernels
_TAIL_FRAC = {4: 0.035}  # dbl: share of the rows left to the hardware-scheduled tail CTAs
_TAIL_Q = {4: 2}  # rows per row group of a tail CTA
_TAIL_MIN_ROWS = 24  # tail CTAs only when the static row streams average at least this many rows
_compiled = {}


def _cfg(entry: int, dh: int):
    """DH bucket -> (threads per row group, vectors per thread, CTAs per SM, row groups per CTA, ring stages)."""
    if entry == 3 and dh > 2048:
        return 512, (dh + 2047) // 2048, 2, 1, 0
    if entry == 4 and dh > 2048:
        return 512, (dh + 2047) // 2048, 1, 1, 0
    chunks = dh // 128  # 128-column chunks: one per warp per vector step
    nvt = _NV[entry]
    if chunks <= 8 * nvt:
        nv = nvt
        threads = 32 * ((chunks + nvt - 1) // nvt)
    else:
        threads = 256
        nv = (chunks + 7) // 8
    budget = _THREADS_PER_SM[entry]
    stages = _STAGES[entry]
    if (
        entry >= 3 or stages >= 2
    ):  # one CTA per SM holding several row groups: fewer gain-gradient partial rows
        groups = max(1, min(budget // threads, 15 if threads > 32 else 32))
        if stages >= 2:
            per = (threads * nv * _VEC) * {1: 4, 2: 6, 3: 6, 4: 10}[
                entry
            ] + threads * 4  # bytes per group-stage
            while stages > 2 and groups * stages * per > _RING_SMEM:
                stages -= 1
            while groups > 1 and groups * stages * per > _RING_SMEM:
                groups -= 1
            if groups * stages * per > _RING_SMEM:
                stages = 0
        return threads, nv, 1, groups, stages
    ctas = max(1, min(budget // threads, 32))
    return threads, nv, ctas, 1, 0


def _fake_rows(dtype, stride_div):
    m, d, rs = cute.sym_int(), cute.sym_int(divisibility=128), cute.sym_int(divisibility=stride_div)
    return cute.runtime.make_fake_tensor(dtype, (m, d), stride=(rs, 1), assumed_align=16)


def _fake_input_rows(dtype, stride_div):
    # Only x/ddx may be strided in scope.  Keep their row stride 64-bit
    # for the full dynamic address range without compiling per M or stride value.
    m, d = cute.sym_int(), cute.sym_int(divisibility=128)
    rs = cute.sym_int64(divisibility=stride_div)
    return cute.runtime.make_fake_tensor(dtype, (m, d), stride=(rs, 1), assumed_align=16)


def _fake_vec():
    return cute.runtime.make_fake_compact_tensor(Float32, (cute.sym_int(),), assumed_align=16)


def _get_row_kernel(entry: int, has_ddg: int, dh: int, compact: int = 0):
    threads, nv, ctas, groups, stages = _cfg(entry, dh)
    rows = _ROWS.get(entry, 2) if (entry <= 2 and stages == 0) else 2
    tail = entry in _TAIL_FRAC
    full = int(dh == threads * nv * _VEC)
    key = ("row", entry, has_ddg, threads, nv, ctas, groups, stages, rows, tail, full, compact)
    fn = _compiled.get(key)
    if fn is None:
        if tail:
            k = _RowKernelT(
                entry, has_ddg, threads, nv, ctas, groups, rows, _TAIL_Q[entry], 1, full, compact
            )
        elif entry == 3:
            k = _OuterPositive(
                entry, has_ddg, threads, nv, ctas, groups, stages, rows, full, compact
            )
        else:
            k = _RowKernel(entry, has_ddg, threads, nv, ctas, groups, stages, rows, full, compact)
        input_align = 1 if compact == 2 else 4
        fX = _fake_input_rows(Float32, input_align)
        fG = _fake_vec()
        fDY = _fake_rows(BFloat16, 128) if entry >= 2 else None
        fDDX = _fake_input_rows(Float32, input_align) if entry == 4 else None
        fQ = _fake_vec() if (entry == 4 and has_ddg) else None
        fR = _fake_vec() if entry >= 2 else None
        if entry == 1:
            fO1, fO2, fRO = _fake_rows(BFloat16, 128), None, _fake_vec()
        elif entry in (2, 3):
            fO1, fO2, fRO = _fake_rows(Float32, 128), None, None
        else:
            fO1, fO2, fRO = _fake_rows(BFloat16, 128), _fake_rows(Float32, 128), None
        fP = _fake_rows(Float32, 128) if entry >= 3 else None
        extra = (Int32(1), Int32(1)) if tail else ()
        fn = cute.compile(
            k,
            fX,
            fG,
            fDY,
            fDDX,
            fQ,
            fR,
            fO1,
            fO2,
            fRO,
            fP,
            Float32(1e-6),
            Float64(1.0),
            Int32(1),
            *extra,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    return fn, ctas, groups, stages


def _get_finalize(entry: int):
    key = ("fin", _FIN_WARPS, _FIN_COLS, _FIN_BATCH[entry])
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            _Finalize(_FIN_WARPS, _FIN_COLS, _FIN_BATCH[entry]),
            _fake_rows(Float32, 128),
            _fake_vec(),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    return fn


def _num_sms(dev) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_properties(idx).multi_processor_count


def _split(e: int, m: int, groups: int, q: int, sms: int):
    """rows -> (static rows ms, persistent CTAs nstat, grid): the first ms rows go to nstat <= sms persistent CTAs
    (row group v takes rows v, v + V, ...; V = nstat * groups), the rest to tail CTAs of groups * q rows."""
    blk = groups * q
    tail = int(m * _TAIL_FRAC[e])
    if (
        m < _TAIL_MIN_ROWS * sms * groups
    ):  # short static streams: little imbalance to absorb, tail CTAs cost more
        tail = 0
    tail = min(m, sms * blk, ((tail + blk - 1) // blk) * blk)
    ms = m - tail
    nstat = min(sms, (ms + groups - 1) // groups)
    ntail = (tail + blk - 1) // blk
    return ms, nstat, nstat + ntail


def run(x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2):
    e = int(entry)
    hd = int(has_ddg) if e == 4 else 0
    m, h, dh = x.shape
    if m == 0:
        return
    compact = int(x.stride(0) == dh and (e != 4 or ddx.stride(0) == dh))
    if x.stride(0) % 4 != 0 or (e == 4 and ddx.stride(0) % 4 != 0):
        compact = 2  # Fully dynamic input row strides; vector copies infer scalar alignment.
    fn, ctas, groups, stages = _get_row_kernel(e, hd, dh, compact)
    vmax = _num_sms(x.device) * ctas * groups  # row streams (row groups) resident on the device
    rows_per_stream = (m + vmax - 1) // vmax
    streams = (
        m + rows_per_stream - 1
    ) // rows_per_stream  # balanced: rows_per_stream or one fewer each
    grid = (streams + groups - 1) // groups
    if e in (1, 2) and stages == 0:
        grid = (m + _ROWS[e] - 1) // _ROWS[e]
    x2 = x[:, 0, :]
    inv_d = 1.0 / float(dh)
    if e == 1:
        fn(
            x2,
            g,
            None,
            None,
            None,
            None,
            y[:, 0, :],
            None,
            rstd_o[:, 0],
            None,
            float(eps),
            inv_d,
            grid,
        )
    elif e == 2:
        fn(
            x2,
            g,
            dy[:, 0, :],
            None,
            None,
            rstd[:, 0],
            dx[:, 0, :],
            None,
            None,
            None,
            float(eps),
            inv_d,
            grid,
        )
    elif e == 3:
        part = torch.empty((grid, dh), dtype=torch.float32, device=x.device)
        fn(
            x2,
            g,
            dy[:, 0, :],
            None,
            None,
            rstd[:, 0],
            dxo[:, 0, :],
            None,
            None,
            part,
            float(eps),
            inv_d,
            grid,
        )
        _get_finalize(3)(part, dgo)
    elif e == 4:
        ms, nstat, grid = _split(e, m, groups, _TAIL_Q[e], _num_sms(x.device))
        part = torch.empty((grid, dh), dtype=torch.float32, device=x.device)
        fn(
            x2,
            g,
            dy[:, 0, :],
            ddx[:, 0, :],
            ddg if hd else None,
            rstd[:, 0],
            d_dy[:, 0, :],
            dx2[:, 0, :],
            None,
            part,
            float(eps),
            inv_d,
            grid,
            nstat,
            ms,
        )
        _get_finalize(4)(part, dg2)
    else:
        raise ValueError(f"entry {entry} not in 1..4")


class _CacheOuter:
    """One heterogeneous launch for outer backward when the x/dy read set fits in L2.

    Row CTAs compute dxo.  Independent column CTAs compute dgo directly over every row, using Kahan state
    and a deterministic fp64 CTA merge.  The dgo formula has no dependency on the dxo row statistic, so the
    two CTA roles require no communication.  Gain CTAs get the first block ids as a cache-warming heuristic;
    correctness does not depend on the scheduler issuing or completing either role first.
    """

    def __init__(
        self,
        threads_per_row: int,
        nv: int,
        cols: int = 16,
        batch: int = 8,
        compact: int = 0,
        full: int = 0,
    ):
        self.full = full
        self.compact = compact
        self.threads_per_row = threads_per_row
        self.nv = nv
        self.cols = cols
        self.batch = batch

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mR: cute.Tensor,
        mDX: cute.Tensor,
        mDG: cute.Tensor,
        inv_d: Float64,
        row_blocks: Int32,
        grid_n: Int32,
        stream,
    ):
        nr, dh = mX.shape
        compact_layout = cute.make_layout((nr, dh), stride=(dh, 1))
        if const_expr(self.compact):
            mX = cute.make_tensor(mX.iterator, compact_layout)
        mDY = cute.make_tensor(mDY.iterator, compact_layout)
        mDX = cute.make_tensor(mDX.iterator, compact_layout)
        self.kernel(mX, mG, mDY, mR, mDX, mDG, inv_d, row_blocks, grid_n).launch(
            grid=[grid_n, 1, 1],
            block=[256, 1, 1],
            min_blocks_per_mp=2,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mR: cute.Tensor,
        mDX: cute.Tensor,
        mDG: cute.Tensor,
        inv_d: Float64,
        row_blocks: Int32,
        grid_n: Int32,
    ):
        T = const_expr(self.threads_per_row)
        W = const_expr(self.threads_per_row // 32)
        NV = const_expr(self.nv)
        RG = const_expr(256 // self.threads_per_row)
        C = const_expr(self.cols)
        B = const_expr(self.batch)
        V = const_expr(4)
        CP = const_expr(self.cols // V)
        RP = const_expr(256 // CP)
        MR = const_expr(256 // self.cols)
        bidx, _, _ = cute.arch.block_idx()
        tidx_c, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        M = mX.shape[0]
        DH = mX.shape[1]
        gain_blocks = DH // C

        # Gain CTAs own the initial DH/C block ids; row CTAs follow contiguously.  This gives the gain
        # input pass a scheduling head start when the read set fits in L2, without any cross-CTA wait,
        # ordering requirement, or M-specific compilation.
        gain_before = bidx
        is_gain = bidx < gain_blocks

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((W, RG)), byte_alignment=16)
        gain_part = smem.allocate_tensor(
            Float32,
            cute.make_layout((C, RP), stride=(RP + 1, 1)),
            byte_alignment=16,
        )

        if is_gain:
            # One thread owns four adjacent columns, and every warp requests eight independent rows.
            # Eight vector loads per lane expose 48KiB of x/dy requests per CTA batch on teacher rows.
            col_lane = tidx_c % CP
            col = gain_before * C + col_lane * V
            vec_id = col // V
            row_lane = tidx_c // CP
            sx = cute.make_rmem_tensor((V, B), Float32)
            sy = cute.make_rmem_tensor((V, B), BFloat16)
            sr = cute.make_rmem_tensor((B,), Float32)
            acc = cute.make_rmem_tensor((V,), Float32)
            cmp = cute.make_rmem_tensor((V,), Float32)
            acc.fill(0.0)
            cmp.fill(0.0)
            for base in cutlass.range(row_lane, M, RP * B, unroll=1):
                for j in cutlass.range_constexpr(B):
                    row = base + j * RP
                    if row < M:
                        gx = mX[row, None]
                        gdy = mDY[row, None]
                        cute.autovec_copy(cute.local_tile(gx, (V,), (vec_id,)), sx[None, j])
                        cute.autovec_copy(cute.local_tile(gdy, (V,), (vec_id,)), sy[None, j])
                        sr[j] = mR[row]
                    else:
                        sx[None, j].fill(0.0)
                        sy[None, j].fill(0.0)
                        sr[j] = Float32(0.0)
                for j in cutlass.range_constexpr(B):
                    xv = _rne16(sx[None, j].load())
                    dyv = sy[None, j].load().to(Float32)
                    value = (dyv * xv) * sr[j]
                    yk = value - cmp.load()
                    sk = acc.load() + yk
                    cmp.store((sk - acc.load()) - yk)
                    acc.store(sk)
            partial = acc.load() - cmp.load()
            for j in cutlass.range_constexpr(V):
                gain_part[col_lane * V + j, row_lane] = partial[j]
            cute.arch.barrier()

            # All threads participate in the merge: each half warp reduces one output column.
            # Each lane first combines four row-lane partials, followed by a fixed FP64 butterfly.
            merge_col = tidx_c // MR
            merge_row = tidx_c % MR
            total = Float64(gain_part[merge_col, merge_row])
            for j in cutlass.range_constexpr(1, RP // MR):
                total = total + Float64(gain_part[merge_col, merge_row + j * MR])
            total = cute.arch.warp_reduction(total, operator.add, threads_in_group=MR)
            if merge_row == 0:
                mDG[gain_before * C + merge_col] = Float32(total)
        else:
            row_block = bidx - gain_blocks
            grp = tidx_c // T
            tidx = tidx_c - grp * T
            warp = tidx // 32
            row = row_block * RG + grp
            if row < M:
                vidx = [tidx + j * T for j in range(NV)]
                if const_expr(self.full):
                    valid = [True for j in range(NV)]
                else:
                    valid = [vidx[j] * _VEC < DH for j in range(NV)]
                frX = cute.make_rmem_tensor((_VEC, NV), Float32)
                frDY = cute.make_rmem_tensor((_VEC, NV), BFloat16)
                frU = cute.make_rmem_tensor((_VEC, NV), Float32)
                gx = mX[row, None]
                gdy = mDY[row, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(gx, (_VEC,), (vidx[j],)), frX[None, j])
                        cute.autovec_copy(cute.local_tile(gdy, (_VEC,), (vidx[j],)), frDY[None, j])
                    else:
                        frX[None, j].fill(0.0)
                        frDY[None, j].fill(0.0)
                r = mR[row]
                # Reuse the eventual u fragment to batch all gain loads before conversions.  No extra
                # full fragment remains live after g16 * dy is formed.
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        cute.autovec_copy(cute.local_tile(mG, (_VEC,), (vidx[j],)), frU[None, j])
                    else:
                        frU[None, j].fill(0.0)
                frX.store(_rne16(frX.load()))
                frU.store(_rne16(frU.load()) * frDY.load().to(Float32))
                stat = (frU.load() * frX.load()).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                stat = cute.arch.warp_reduction(stat, operator.add)
                if const_expr(W > 1):
                    if lane == 0:
                        red[warp, grp] = stat
                    cute.arch.barrier(barrier_id=grp + 1, number_of_threads=T)
                    stat = red[0, grp]
                    for w in cutlass.range_constexpr(1, W):
                        stat = stat + red[w, grp]
                rd = Float64(r)
                kk = Float32(rd * rd * rd * Float64(stat) * inv_d)
                out = cute.make_rmem_tensor((_VEC,), Float32)
                go = mDX[row, None]
                for j in cutlass.range_constexpr(NV):
                    if valid[j]:
                        out.store(r * frU[None, j].load() - frX[None, j].load() * kk)
                        cute.autovec_copy(out, cute.local_tile(go, (_VEC,), (vidx[j],)))


def _cache_outer_cfg(dh: int):
    # Power-of-two row groups exactly fill the 256-thread CTA used by both roles.
    threads = 32
    while threads < 256 and 4 * threads * _VEC < dh:
        threads *= 2
    nv = (dh + _VEC * threads - 1) // (_VEC * threads)
    return threads, nv


def _get_cache_outer(dh: int, input_align: int = 4, compact: int = 0):
    threads, nv = _cache_outer_cfg(dh)
    full = int(dh == threads * nv * _VEC)
    key = ("cache_outer_gainfirst", threads, nv, 16, 4, input_align, compact, full)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            _CacheOuter(threads, nv, batch=4, compact=compact, full=full),
            _fake_input_rows(Float32, input_align),
            _fake_vec(),
            _fake_rows(BFloat16, 128),
            _fake_vec(),
            _fake_rows(Float32, 128),
            _fake_vec(),
            Float64(1.0),
            Int32(1),
            Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    return fn, 256 // threads


_run_default = run


def run(x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2):
    m, h, dh = x.shape
    # The extra x/dy pass is intended for a cache-resident input read set.  Larger sets retain the
    # checkpoint's one-pass row/gain-partial pipeline.  This is a capacity choice, independent of content.
    if int(entry) == 3 and m > 0 and m * h * dh * 6 <= 32 * 1024 * 1024:
        input_align = 1 if x.stride(0) % 4 != 0 else 4
        fn, groups = _get_cache_outer(dh, input_align, int(x.stride(0) == dh))
        row_blocks = (m + groups - 1) // groups
        grid_n = row_blocks + dh // 16
        inv_d = 1.0 / float(dh)
        fn(x[:, 0, :], g, dy[:, 0, :], rstd[:, 0], dxo[:, 0, :], dgo, inv_d, row_blocks, grid_n)
    else:
        _run_default(
            x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2
        )


@cute.jit
def _round64_bf16(v: Float64):
    """One RNE64->bf16 rounding, via a round-to-odd FP32 intermediary.

    Public Numeric.to() has no directed-rounding argument. Correct its nearest
    FP32 result by one bit when it rounded away from zero, then mark every
    inexact result odd. The final conversion cannot suffer double rounding.
    """
    f = Float32(v)
    back = Float64(f)
    bits = f.bitcast(Uint32)
    if back != v:
        if cute.abs(back) > cute.abs(v):
            bits = bits - Uint32(1)
        bits = bits | Uint32(1)
    return bits.bitcast(Float32).to(BFloat16)


class _AccurateSmall:
    """One CTA per row, FP64 row statistics/formulas, exact bf16 rounding.

    Small tensors make a single bf16 mismatch significant. This path recomputes
    the norm rather than using the saved FP32 rstd. Gain-gradient row terms are
    rounded once to FP32 and reduced by the existing deterministic FP64 kernel.
    """

    def __init__(self, entry: int, has_ddg: int, threads: int, nv: int):
        self.entry = entry
        self.has_ddg = has_ddg
        self.threads = threads
        self.nv = nv
        self.warps = threads // 32

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float64,
        rows: Int32,
        stream,
    ):
        self.kernel(mX, mG, mDY, mDDX, mQ, mO1, mO2, mRO, mPart, eps).launch(
            grid=[rows, 1, 1],
            block=[self.threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDY: cute.Tensor,
        mDDX: cute.Tensor,
        mQ: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mRO: cute.Tensor,
        mPart: cute.Tensor,
        eps: Float64,
    ):
        E = const_expr(self.entry)
        HD = const_expr(self.has_ddg == 1)
        T = const_expr(self.threads)
        W = const_expr(self.warps)
        NV = const_expr(self.nv)
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        DH = mX.shape[1]
        dd = Float64(DH)

        # The two phases use separate shared buffers, so a fast warp cannot
        # overwrite norm partials while another warp still reads them.
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float64, cute.make_layout((4, W, 2)), byte_alignment=16)

        cols = [tidx + j * T for j in range(NV)]
        valid = [cols[j] * 4 < DH for j in range(NV)]
        sx = cute.make_rmem_tensor((4, NV), Float32)
        sg = cute.make_rmem_tensor((4, NV), Float32)
        sy = None
        sa = None
        sq = None
        if const_expr(E >= 2):
            sy = cute.make_rmem_tensor((4, NV), BFloat16)
        if const_expr(E == 4):
            sa = cute.make_rmem_tensor((4, NV), Float32)
            if const_expr(HD):
                sq = cute.make_rmem_tensor((4, NV), Float32)

        gx = mX[row, None]
        gdy = None
        ga = None
        if const_expr(E >= 2):
            gdy = mDY[row, None]
        if const_expr(E == 4):
            ga = mDDX[row, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(cute.local_tile(gx, (4,), (cols[j],)), sx[None, j])
                cute.autovec_copy(cute.local_tile(mG, (4,), (cols[j],)), sg[None, j])
                if const_expr(E >= 2):
                    cute.autovec_copy(cute.local_tile(gdy, (4,), (cols[j],)), sy[None, j])
                if const_expr(E == 4):
                    cute.autovec_copy(cute.local_tile(ga, (4,), (cols[j],)), sa[None, j])
                    if const_expr(HD):
                        cute.autovec_copy(cute.local_tile(mQ, (4,), (cols[j],)), sq[None, j])
            else:
                sx[None, j].fill(0.0)
                sg[None, j].fill(0.0)
                if const_expr(E >= 2):
                    sy[None, j].fill(0.0)
                if const_expr(E == 4):
                    sa[None, j].fill(0.0)
                    if const_expr(HD):
                        sq[None, j].fill(0.0)
        sx.store(_rne16(sx.load()))
        sg.store(_rne16(sg.load()))
        if const_expr(E == 4):
            sa.store(_rne16(sa.load()))
            if const_expr(HD):
                sq.store(_rne16(sq.load()))

        # Norm phase. Input squares and all additions use FP64.
        pxx = Float64(0.0)
        for j in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(4):
                xx = Float64(sx[k, j])
                pxx = pxx + xx * xx
        pxx = cute.arch.warp_reduction(pxx, operator.add)
        sumxx = pxx
        if const_expr(W > 1):
            if lane == 0:
                red[0, warp, 0] = pxx
            cute.arch.barrier()
            sumxx = red[0, 0, 0]
            for w in cutlass.range_constexpr(1, W):
                sumxx = sumxx + red[0, w, 0]
        r = Float64(1.0) / cute.sqrt(sumxx / dd + eps)

        # Cotangent phase matches the oracle's normalized-x formulas.
        c = Float64(0.0)
        am = Float64(0.0)
        bm = Float64(0.0)
        wm = Float64(0.0)
        if const_expr(E >= 2):
            p0 = Float64(0.0)
            p1 = Float64(0.0)
            p2 = Float64(0.0)
            p3 = Float64(0.0)
            for j in cutlass.range_constexpr(NV):
                for k in cutlass.range_constexpr(4):
                    xh = Float64(sx[k, j]) * r
                    dyv = Float64(sy[k, j].to(Float32))
                    u = Float64(sg[k, j]) * dyv
                    p0 = p0 + u * xh
                    if const_expr(E == 4):
                        av = Float64(sa[k, j])
                        p1 = p1 + av * xh
                        p2 = p2 + u * av
                        if const_expr(HD):
                            wv = Float64(sq[k, j]) * dyv
                            p3 = p3 + wv * xh
            p0 = cute.arch.warp_reduction(p0, operator.add)
            if const_expr(E == 4):
                p1 = cute.arch.warp_reduction(p1, operator.add)
                p2 = cute.arch.warp_reduction(p2, operator.add)
                if const_expr(HD):
                    p3 = cute.arch.warp_reduction(p3, operator.add)
            s0 = p0
            s1 = p1
            s2 = p2
            s3 = p3
            if const_expr(W > 1):
                if lane == 0:
                    red[0, warp, 1] = p0
                    if const_expr(E == 4):
                        red[1, warp, 1] = p1
                        red[2, warp, 1] = p2
                        if const_expr(HD):
                            red[3, warp, 1] = p3
                cute.arch.barrier()
                s0 = red[0, 0, 1]
                if const_expr(E == 4):
                    s1 = red[1, 0, 1]
                    s2 = red[2, 0, 1]
                    if const_expr(HD):
                        s3 = red[3, 0, 1]
                for w in cutlass.range_constexpr(1, W):
                    s0 = s0 + red[0, w, 1]
                    if const_expr(E == 4):
                        s1 = s1 + red[1, w, 1]
                        s2 = s2 + red[2, w, 1]
                        if const_expr(HD):
                            s3 = s3 + red[3, w, 1]
            c = s0 / dd
            if const_expr(E == 4):
                am = s1 / dd
                bm = s2 / dd
                if const_expr(HD):
                    wm = s3 / dd

        out1 = None
        if const_expr(E == 1 or E == 4):
            out1 = cute.make_rmem_tensor((4, NV), BFloat16)
        else:
            out1 = cute.make_rmem_tensor((4, NV), Float32)
        out2 = None
        gain = None
        if const_expr(E == 4):
            out2 = cute.make_rmem_tensor((4, NV), Float32)
        if const_expr(E >= 3):
            gain = cute.make_rmem_tensor((4, NV), Float32)
        for j in cutlass.range_constexpr(NV):
            for k in cutlass.range_constexpr(4):
                xh = Float64(sx[k, j]) * r
                gv = Float64(sg[k, j])
                if const_expr(E == 1):
                    out1[k, j] = _round64_bf16(xh * gv)
                else:
                    dyv = Float64(sy[k, j].to(Float32))
                    u = gv * dyv
                    if const_expr(E <= 3):
                        dxv = r * (u - xh * c)
                        if const_expr(E == 2):
                            out1[k, j] = _round64_bf16(dxv).to(Float32)
                        else:
                            out1[k, j] = Float32(dxv)
                            gain[k, j] = Float32(dyv * xh)
                    else:
                        av = Float64(sa[k, j])
                        pa = av - am * xh
                        ddy = (r * gv) * pa
                        dx2v = (r * r) * ((Float64(3.0) * am * c - bm) * xh - c * av - am * u)
                        if const_expr(HD):
                            qv = Float64(sq[k, j])
                            wv = qv * dyv
                            ddy = ddy + qv * xh
                            dx2v = dx2v + r * (wv - wm * xh)
                        out1[k, j] = _round64_bf16(ddy)
                        out2[k, j] = Float32(dx2v)
                        gain[k, j] = Float32((r * dyv) * pa)

        go1 = mO1[row, None]
        go2 = None
        gp = None
        if const_expr(E == 4):
            go2 = mO2[row, None]
        if const_expr(E >= 3):
            gp = mPart[row, None]
        for j in cutlass.range_constexpr(NV):
            if valid[j]:
                cute.autovec_copy(out1[None, j], cute.local_tile(go1, (4,), (cols[j],)))
                if const_expr(E == 4):
                    cute.autovec_copy(out2[None, j], cute.local_tile(go2, (4,), (cols[j],)))
                if const_expr(E >= 3):
                    cute.autovec_copy(gain[None, j], cute.local_tile(gp, (4,), (cols[j],)))
        if const_expr(E == 1):
            if tidx == 0:
                mRO[row] = Float32(r)


def _get_accurate_small(entry: int, has_ddg: int, dh: int, input_align: int = 4):
    threads = 32
    while threads < 256 and threads * 4 < dh:
        threads *= 2
    nv = (dh + threads * 4 - 1) // (threads * 4)
    key = ("accurate_small", entry, has_ddg, threads, nv, input_align)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(
            _AccurateSmall(entry, has_ddg, threads, nv),
            _fake_input_rows(Float32, input_align),
            _fake_vec(),
            _fake_rows(BFloat16, 128) if entry >= 2 else None,
            _fake_input_rows(Float32, input_align) if entry == 4 else None,
            _fake_vec() if entry == 4 and has_ddg else None,
            _fake_rows(BFloat16 if entry in (1, 4) else Float32, 128),
            _fake_rows(Float32, 128) if entry == 4 else None,
            _fake_vec() if entry == 1 else None,
            _fake_rows(Float32, 128) if entry >= 3 else None,
            Float64(1e-6),
            Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    return fn


_run_cache4 = run


def run(x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2):
    m, h, dh = x.shape
    if m > 0 and m * h * dh <= 128 * 1024:
        e = int(entry)
        hd = int(has_ddg) if e == 4 else 0
        if e not in (1, 2, 3, 4):
            raise ValueError(f"entry {entry} not in 1..4")
        input_align = 1 if x.stride(0) % 4 != 0 or (e == 4 and ddx.stride(0) % 4 != 0) else 4
        fn = _get_accurate_small(e, hd, dh, input_align)
        out1 = (y if e == 1 else dx if e == 2 else dxo if e == 3 else d_dy)[:, 0, :]
        out2 = dx2[:, 0, :] if e == 4 else None
        ro = rstd_o[:, 0] if e == 1 else None
        gain = dgo if e == 3 else dg2 if e == 4 else None
        part = None
        if e >= 3:
            part = (
                gain.view(1, dh)
                if m == 1
                else torch.empty((m, dh), dtype=torch.float32, device=x.device)
            )
        fn(
            x[:, 0, :],
            g,
            dy[:, 0, :] if e >= 2 else None,
            ddx[:, 0, :] if e == 4 else None,
            ddg if hd else None,
            out1,
            out2,
            ro,
            part,
            float(eps),
            m,
        )
        if e >= 3 and m > 1:
            _get_finalize(e)(part, gain)
    else:
        _run_cache4(
            x, g, dy, ddx, ddg, rstd, eps, entry, has_ddg, y, rstd_o, dx, dxo, dgo, d_dy, dx2, dg2
        )
