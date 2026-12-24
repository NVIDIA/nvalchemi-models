# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_80) named entries of the high-precision (three-term) layer forward GEMMs (``layer_gemm_forward_high_precision``), called through the op's entry table."""

import cutlass
import cutlass.cute as cute
import prologue_rows_plain as R  # noqa: F401
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Uint32, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

DH = 128
NB = 64
CD = 24
BLK = 128
LIM = 1 << 31

PH_QKV, PH_ODV, PH_GU, PH_DOWN = 0, 1, 2, 3


@cute.jit
def _split3(xs, th, tl, tu, rs):
    """Exact RNE split x = h + l + ul of an fp32 fragment into three bf16 MMA fragments."""
    n2 = cute.size(xs) // 2
    th.store(xs.load().to(BFloat16))
    wh = cute.recast_tensor(th, Uint32)
    for i in cutlass.range_constexpr(n2):
        w = wh[i]
        rs[2 * i] = xs[2 * i] - (w << 16).bitcast(Float32)
        rs[2 * i + 1] = xs[2 * i + 1] - (w & Uint32(0xFFFF0000)).bitcast(Float32)
    tl.store(rs.load().to(BFloat16))
    wl = cute.recast_tensor(tl, Uint32)
    for i in cutlass.range_constexpr(n2):
        w = wl[i]
        rs[2 * i] = rs[2 * i] - (w << 16).bitcast(Float32)
        rs[2 * i + 1] = rs[2 * i + 1] - (w & Uint32(0xFFFF0000)).bitcast(Float32)
    tu.store(rs.load().to(BFloat16))


@cute.jit
def _sum_partials(
    mP, nsplit: cutlass.Constexpr, thrE, tile_shape: cutlass.Constexpr, m_tile, c_tile, em, fc
):
    """fc = sum_s P[s] (fixed order s = 0 .. nsplit - 1) of this thread's chunk ``em`` of tile (m_tile, c_tile)."""
    ft = cute.make_fragment_like(fc)
    for s in cutlass.range_constexpr(nsplit):
        tP = thrE.partition_S(cute.local_tile(mP[s, None, None], tile_shape, (m_tile, c_tile)))
        if const_expr(s == 0):
            cute.autovec_copy(tP[None, em, 0], fc)
        else:
            cute.autovec_copy(tP[None, em, 0], ft)
            fc.store(fc.load() + ft.load())


def _slices(sC):
    """The accumulator tiles of sC: one (bm, bn) tile, or the per-k-group tiles of a (bm, bn, kgroups) tensor."""
    if len(sC.shape) == 2:
        return [sC]
    return [sC[None, None, g] for g in range(cute.size(sC, mode=[2]))]


def _sum_slices(tEs, em, fc):
    """fc = the fixed-order sum (k-group 0, 1, ...) of this thread's chunk ``em`` of the per-k-group smem accumulator tiles."""
    cute.autovec_copy(tEs[0][None, em, 0], fc)
    if len(tEs) > 1:
        ft = cute.make_fragment_like(fc)
        for g in range(1, len(tEs)):
            cute.autovec_copy(tEs[g][None, em, 0], ft)
            fc.store(fc.load() + ft.load())


@cute.jit
def _epilogue(
    phase: cutlass.Constexpr,
    scatter: cutlass.Constexpr,
    save: cutlass.Constexpr,
    bm: cutlass.Constexpr,
    bn: cutlass.Constexpr,
    nthr: cutlass.Constexpr,
    nsplit: cutlass.Constexpr,
    sC,
    mP,
    mY,
    mYS,
    mGq,
    mGk,
    hq: Int32,
    eps: Float32,
    m_tile,
    n_tile,
    M,
    N,
    tidx,
    gq_pre=None,
    gk_pre=None,
):
    """Row-coalesced fused epilogue of one (bm, bn) accumulator tile, read from smem (sC, nsplit 1) or as the fixed-order sum of the split-K partials mP[s] (nsplit > 1)."""
    atom_e = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
    if const_expr(phase == PH_GU):
        half = bn // 2
        tpr = half // 4
        rpp = nthr // tpr
        tcpE = cute.make_tiled_copy_tv(
            atom_e, cute.make_layout((rpp, tpr), stride=(tpr, 1)), cute.make_layout((1, 4))
        )
        thrE = tcpE.get_slice(tidx)
        tEgY = thrE.partition_D(cute.local_tile(mY, (bm, half), (m_tile, n_tile)))
        tEcI = thrE.partition_S(cute.make_identity_tensor((bm, half)))
        per = BLK // half
        j = n_tile // per
        cb = n_tile % per
        if const_expr(save):
            tEgSG = thrE.partition_D(cute.local_tile(mYS, (bm, half), (m_tile, 2 * per * j + cb)))
            tEgSU = thrE.partition_D(
                cute.local_tile(mYS, (bm, half), (m_tile, 2 * per * j + per + cb))
            )
        if const_expr(nsplit == 1):
            tEsG = [thrE.partition_S(cute.local_tile(s, (bm, half), (0, 0))) for s in _slices(sC)]
            tEsU = [thrE.partition_S(cute.local_tile(s, (bm, half), (0, 1))) for s in _slices(sC)]
        for em in cutlass.range_constexpr(cute.size(tEgY, mode=[1])):
            row = m_tile * bm + tEcI[(0, 0), em, 0][0]
            fg = cute.make_fragment_like(tEgY[None, em, 0], Float32)
            fu = cute.make_fragment_like(tEgY[None, em, 0], Float32)
            if row < M:
                if const_expr(nsplit == 1):
                    _sum_slices(tEsG, em, fg)
                    _sum_slices(tEsU, em, fu)
                else:
                    _sum_partials(mP, nsplit, thrE, (bm, half), m_tile, 2 * n_tile, em, fg)
                    _sum_partials(mP, nsplit, thrE, (bm, half), m_tile, 2 * n_tile + 1, em, fu)
                fd = cute.make_fragment_like(fg)
                fd.store(1.0 + cute.math.exp(-fg.load(), fastmath=True))
                fo = cute.make_fragment_like(fg)
                for i in cutlass.range_constexpr(cute.size(fo)):
                    fo[i] = fg[i] * cute.arch.rcp_approx(fd[i]) * fu[i]
                cute.autovec_copy(fo, tEgY[None, em, 0])
                if const_expr(save):
                    cute.autovec_copy(fg, tEgSG[None, em, 0])
                    cute.autovec_copy(fu, tEgSU[None, em, 0])
    else:
        tpr = bn // 4
        rpp = nthr // tpr
        tcpE = cute.make_tiled_copy_tv(
            atom_e, cute.make_layout((rpp, tpr), stride=(tpr, 1)), cute.make_layout((1, 4))
        )
        thrE = tcpE.get_slice(tidx)
        tEcI = thrE.partition_S(cute.make_identity_tensor((bm, bn)))
        if const_expr(nsplit == 1):
            tEsC = [thrE.partition_S(s) for s in _slices(sC)]
        if const_expr(phase == PH_QKV):
            qd = hq * DH
            gw = (N - 3 * qd) // 2
            n0 = n_tile * bn
            is_q = n0 < qd
            is_k = (n0 >= qd + gw) & (n0 < 2 * qd + gw)
            is_norm = is_q | is_k
            yoff = Int32(0)
            doff = Int32(0)
            if const_expr(scatter):
                if n0 >= qd:
                    yoff = qd
                if n0 >= 2 * qd + gw:
                    yoff = 2 * qd
                if n0 >= 3 * qd + gw:
                    yoff = 3 * qd
                doff = yoff + qd
                if is_k:
                    doff = 2 * qd
            has_dead = (n0 < qd) | ((n0 >= qd + gw) & (n0 < 3 * qd + gw))
            tEgY = thrE.partition_D(cute.local_tile(mY, (bm, bn), (m_tile, (n0 + yoff) // bn)))
            if const_expr(scatter):
                tEgD = thrE.partition_D(cute.local_tile(mY, (bm, bn), (m_tile, (n0 + doff) // bn)))
            if const_expr(save):
                soff = Int32(0)
                if is_k:
                    soff = gw
                tEgS = thrE.partition_D(cute.local_tile(mYS, (bm, bn), (m_tile, (n0 - soff) // bn)))
            lane_c = (tidx % tpr) * 4
            gain = cute.make_fragment_like(tEgY[None, 0, 0], Float32)
            for i in cutlass.range_constexpr(4):
                if const_expr(gq_pre is None):
                    gq = mGq[lane_c + i]
                    gk = mGk[lane_c + i]
                else:
                    gq = gq_pre[i]
                    gk = gk_pre[i]
                gain[i] = gq
                if is_k:
                    gain[i] = gk
            fz = cute.make_fragment_like(tEgY[None, 0, 0], Float32)
            fz.fill(0.0)
            for em in cutlass.range_constexpr(cute.size(tEgY, mode=[1])):
                row = m_tile * bm + tEcI[(0, 0), em, 0][0]
                fc = cute.make_fragment_like(tEgY[None, em, 0], Float32)
                fc.fill(0.0)
                if row < M:
                    if const_expr(nsplit == 1):
                        _sum_slices(tEsC, em, fc)
                    else:
                        _sum_partials(mP, nsplit, thrE, (bm, bn), m_tile, n_tile, em, fc)
                v = fc.load()
                fo = cute.make_fragment_like(fc)
                fo.store(v)
                if is_norm:
                    ss = (v * v).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                    for off in cutlass.range_constexpr(5):
                        ss = ss + cute.arch.shuffle_sync_bfly(ss, 16 >> off)
                    rr = cute.math.rsqrt(ss * (1.0 / DH) + eps, fastmath=True)
                    fo.store(v * rr * gain.load())
                if row < M:
                    cute.autovec_copy(fo, tEgY[None, em, 0])
                    if const_expr(save):
                        if is_norm:
                            cute.autovec_copy(fc, tEgS[None, em, 0])
                    if const_expr(scatter):
                        if has_dead:
                            cute.autovec_copy(fz, tEgD[None, em, 0])
        else:
            tEgY = thrE.partition_D(cute.local_tile(mY, (bm, bn), (m_tile, n_tile)))
            for em in cutlass.range_constexpr(cute.size(tEgY, mode=[1])):
                row = m_tile * bm + tEcI[(0, 0), em, 0][0]
                fc = cute.make_fragment_like(tEgY[None, em, 0], Float32)
                if row < M:
                    if const_expr(nsplit == 1):
                        _sum_slices(tEsC, em, fc)
                    else:
                        _sum_partials(mP, nsplit, thrE, (bm, bn), m_tile, n_tile, em, fc)
                    cute.autovec_copy(fc, tEgY[None, em, 0])


def _flex_ethr(bm, bn, nthr):
    """Epilogue threads of a flex tile: rpp rows x bn / 4 float4 columns per pass, rpp a power of two dividing bm, whole warps."""
    tpr = bn // 4
    rpp = 1
    while 2 * rpp * tpr <= nthr and bm % (2 * rpp) == 0:
        rpp *= 2
    assert (rpp * tpr) % 32 == 0  # noqa: S101
    return rpp * tpr


@cute.jit
def _epilogue_flex(
    bm: cutlass.Constexpr,
    bn: cutlass.Constexpr,
    ethr: cutlass.Constexpr,
    sC,
    mY,
    m_tile,
    n_tile,
    M,
    N,
    tidx,
):
    """Plain (o_dv / down) epilogue of a flex tile: the fixed-order k-group sum of each float4 chunk, stored when its row is < M and its columns are < N (N % 16 == 0, so a chunk is wholly inside or outside)."""
    atom_e = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
    tpr = bn // 4
    tcpE = cute.make_tiled_copy_tv(
        atom_e, cute.make_layout((ethr // tpr, tpr), stride=(tpr, 1)), cute.make_layout((1, 4))
    )
    thrE = tcpE.get_slice(tidx)
    tEgY = thrE.partition_D(cute.local_tile(mY, (bm, bn), (m_tile, n_tile)))
    tEcI = thrE.partition_S(cute.make_identity_tensor((bm, bn)))
    tEsC = [thrE.partition_S(s) for s in _slices(sC)]
    col_ok = n_tile * bn + tEcI[(0, 0), 0, 0][1] < N
    for em in cutlass.range_constexpr(cute.size(tEgY, mode=[1])):
        row = m_tile * bm + tEcI[(0, 0), em, 0][0]
        fc = cute.make_fragment_like(tEgY[None, em, 0], Float32)
        if (row < M) & col_ok:
            _sum_slices(tEsC, em, fc)
            cute.autovec_copy(fc, tEgY[None, em, 0])


@cute.jit
def _epilogue_gflex(
    save: cutlass.Constexpr,
    bm: cutlass.Constexpr,
    bn: cutlass.Constexpr,
    ethr: cutlass.Constexpr,
    sC,
    mY,
    mYS,
    m_tile,
    n_tile,
    M,
    N,
    tidx,
):
    """gate_up epilogue of a flex tile (bn / 2 output columns, accumulator columns [gate | up]): h = SiLU(g) u into the contiguous output columns; the save state (g, u) goes to the interleaved 128-column blocks of ys, addressed per float4 chunk (a chunk never straddles a block)."""
    half = bn // 2
    atom_e = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
    tpr = half // 4
    tcpE = cute.make_tiled_copy_tv(
        atom_e, cute.make_layout((ethr // tpr, tpr), stride=(tpr, 1)), cute.make_layout((1, 4))
    )
    thrE = tcpE.get_slice(tidx)
    tEgY = thrE.partition_D(cute.local_tile(mY, (bm, half), (m_tile, n_tile)))
    tEcI = thrE.partition_S(cute.make_identity_tensor((bm, half)))
    tEsG = [thrE.partition_S(cute.local_tile(s, (bm, half), (0, 0))) for s in _slices(sC)]
    tEsU = [thrE.partition_S(cute.local_tile(s, (bm, half), (0, 1))) for s in _slices(sC)]
    oc = n_tile * half + tEcI[(0, 0), 0, 0][1]
    col_ok = oc * 2 < N
    gcol = 256 * (oc >> 7) + (oc & (BLK - 1))
    for em in cutlass.range_constexpr(cute.size(tEgY, mode=[1])):
        row = m_tile * bm + tEcI[(0, 0), em, 0][0]
        fg = cute.make_fragment_like(tEgY[None, em, 0], Float32)
        fu = cute.make_fragment_like(tEgY[None, em, 0], Float32)
        if (row < M) & col_ok:
            _sum_slices(tEsG, em, fg)
            _sum_slices(tEsU, em, fu)
            fd = cute.make_fragment_like(fg)
            fd.store(1.0 + cute.math.exp(-fg.load(), fastmath=True))
            fo = cute.make_fragment_like(fg)
            for i in cutlass.range_constexpr(cute.size(fo)):
                fo[i] = fg[i] * cute.arch.rcp_approx(fd[i]) * fu[i]
            cute.autovec_copy(fo, tEgY[None, em, 0])
            if const_expr(save):
                base = cute.assume(row * mYS.layout.stride[0] + gcol, divby=4)
                cute.autovec_copy(
                    fg,
                    cute.make_tensor((mYS.iterator + base).align(16), cute.make_layout(fg.shape)),
                )
                cute.autovec_copy(
                    fu,
                    cute.make_tensor(
                        (mYS.iterator + (base + BLK)).align(16), cute.make_layout(fu.shape)
                    ),
                )


class _Gemm:
    """acc = A @ W^T [+ A2 @ W2^T] with A fp32 (split on chip into 3 bf16 terms) and W bf16 as given."""

    def __init__(
        self,
        phase,
        scatter,
        save,
        has_a2,
        bm,
        bn,
        wm,
        wn,
        stages,
        nsplit,
        bk,
        kgroups,
        ktail=False,
        p2=0,
        kres=0,
        group_m=8,
    ):
        self.phase, self.scatter, self.save, self.has_a2, self.ktail = (
            phase,
            scatter,
            save,
            has_a2,
            ktail,
        )
        self.p2, self.kres = p2, kres
        self.bm, self.bn, self.wm, self.wn, self.stages, self.nsplit = (
            bm,
            bn,
            wm,
            wn,
            stages,
            nsplit,
        )
        self.bk, self.kgroups = bk, kgroups
        self.gp = kgroups > 1 and bm == 32 and not has_a2 and p2 == 0
        self.bkt = bk // kgroups if self.gp else bk
        self.nslot = stages * kgroups if self.gp else stages
        self.gthr = wm * wn * 32
        self.nthr = self.gthr * kgroups
        self.cthr = self.gthr if self.gp else self.nthr
        self.group_m = group_m
        self.flex = bn & (bn - 1) != 0
        self.gflex = self.flex and phase == PH_GU
        if not (not self.flex or (phase in (PH_ODV, PH_DOWN, PH_GU) and nsplit == 1 and p2 == 0)):
            raise AssertionError(
                "assertion failed: not self.flex or (phase in (PH_ODV, PH_DOWN, PH_GU) and nsplit == 1 and (p2 == 0))"
            )
        if not (not self.gflex or not (has_a2 or ktail)):
            raise AssertionError("assertion failed: not self.gflex or not (has_a2 or ktail)")
        if not (bm % (wm * 16) == 0 and bn % (wn * 16) == 0):
            raise AssertionError("assertion failed: bm % (wm * 16) == 0 and bn % (wn * 16) == 0")
        if not (bk % (32 * kgroups) == 0):
            raise AssertionError("assertion failed: bk % (32 * kgroups) == 0")
        self.pk = min(bk // 16 // kgroups, 4)

    @cute.jit
    def __call__(
        self,
        mA,
        mW,
        mA2,
        mW2,
        mY,
        mYS,
        mGq,
        mGk,
        mP,
        hq: Int32,
        eps: Float32,
        mX,
        mYb,
        mGa,
        mGb,
        mS,
        mMask,
        mV,
        eps2: Float32,
        stream,
    ):
        bm, bn, _S, nthr, bk = self.bm, self.bn, self.stages, self.nthr, self.bkt
        a_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 2), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
        if const_expr(self.p2 > 0):
            sA_layout = cute.tile_to_shape(a_atom, (bm, bk, self.kres // bk), (0, 1, 2))
        else:
            sA_layout = cute.tile_to_shape(a_atom, (bm, bk, self.nslot), (0, 1, 2))
        if const_expr(bk == 32):
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
            )
        else:
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
        sB_layout = cute.tile_to_shape(b_atom, (bn, bk, self.nslot), (0, 1, 2))
        sC_layout = cute.make_layout((bm, bn, self.kgroups), stride=(bn + 8, 1, bm * (bn + 8)))

        g2s = cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
        atom_a = cute.make_copy_atom(g2s, Float32, num_bits_per_copy=128)
        gthr = self.cthr
        ca = bk // 4
        tcpA = cute.make_tiled_copy_tv(
            atom_a, cute.make_layout((gthr // ca, ca), stride=(ca, 1)), cute.make_layout((1, 4))
        )
        atom_b = cute.make_copy_atom(g2s, BFloat16, num_bits_per_copy=128)
        cb = bk // 8
        tcpB = cute.make_tiled_copy_tv(
            atom_b, cute.make_layout((gthr // cb, cb), stride=(cb, 1)), cute.make_layout((1, 8))
        )

        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )

        if const_expr(self.p2 > 0):
            m_tiles = (mX.shape[0] + bm - 1) // bm
        else:
            m_tiles = (mA.shape[0] + bm - 1) // bm
        n_tiles = (mW.shape[0] + bn - 1) // bn
        if const_expr(bm >= 64):
            grid = (m_tiles * n_tiles * self.nsplit, 1, 1)
        else:
            grid = (m_tiles, n_tiles, self.nsplit)
        self.kernel(
            hq,
            eps,
            eps2,
            mA,
            mW,
            mA2,
            mW2,
            mY,
            mYS,
            mGq,
            mGk,
            mP,
            mX,
            mYb,
            mGa,
            mGb,
            mS,
            mMask,
            mV,
            sA_layout,
            sB_layout,
            sC_layout,
            tcpA,
            tcpB,
            tiled_mma,
        ).launch(grid=grid, block=(nthr, 1, 1), stream=stream)

    @cute.jit
    def _load(
        self,
        t,
        s,
        kt1,
        K,
        K2,
        a_chk,
        b_chk,
        tcpA,
        tcpB,
        tAgA,
        tBgB,
        tAgA2,
        tBgB2,
        tAsA,
        tBsB,
        tApA,
        tBpB=None,
        gat=None,
    ):
        """cp.async of k-tile t (main operand, then the o_dv tail) into stage s."""
        BK = self.bkt
        if const_expr(self.gflex):
            mW, offs, oks = gat
            atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                BFloat16,
                num_bits_per_copy=128,
            )
            cute.copy(tcpA, tAgA[None, None, None, t], tAsA[None, None, None, s], pred=tApA)
            for j in cutlass.range_constexpr(len(offs)):
                if oks[j]:
                    dst = tBsB[None, j, None, s]
                    cute.copy(
                        atom,
                        cute.make_tensor(
                            (mW.iterator + (offs[j] + t * BK)).align(16),
                            cute.make_layout(dst.shape),
                        ),
                        dst,
                    )
        elif const_expr(self.p2 > 0):
            cute.copy(tcpB, tBgB[None, None, None, t], tBsB[None, None, None, s])
        elif t < kt1:
            if const_expr(self.ktail):
                if t * BK + a_chk * 32 < K:
                    cute.copy(tcpA, tAgA[None, None, None, t], tAsA[None, None, None, s], pred=tApA)
                else:
                    tAsA[None, None, None, s].fill(0.0)
                if t * BK + b_chk * 32 < K:
                    cute.copy(tcpB, tBgB[None, None, None, t], tBsB[None, None, None, s], pred=tBpB)
                else:
                    tBsB[None, None, None, s].fill(0.0)
            else:
                cute.copy(tcpA, tAgA[None, None, None, t], tAsA[None, None, None, s], pred=tApA)
                cute.copy(tcpB, tBgB[None, None, None, t], tBsB[None, None, None, s], pred=tBpB)
        else:
            if const_expr(self.has_a2):
                l2 = t - kt1
                if const_expr(self.ktail):
                    if l2 * BK + a_chk * 32 < K2:
                        cute.copy(
                            tcpA, tAgA2[None, None, None, l2], tAsA[None, None, None, s], pred=tApA
                        )
                    else:
                        tAsA[None, None, None, s].fill(0.0)
                    if l2 * BK + b_chk * 32 < K2:
                        cute.copy(
                            tcpB, tBgB2[None, None, None, l2], tBsB[None, None, None, s], pred=tBpB
                        )
                    else:
                        tBsB[None, None, None, s].fill(0.0)
                else:
                    cute.copy(
                        tcpA, tAgA2[None, None, None, l2], tAsA[None, None, None, s], pred=tApA
                    )
                    cute.copy(
                        tcpB, tBgB2[None, None, None, l2], tBsB[None, None, None, s], pred=tBpB
                    )

    @cute.jit
    def _p2_prologue(
        self, sA, mX, mYb, mGa, mGb, mS, mMask, mV, eps2: Float32, m_tile, n_tile, M, tidx
    ):
        """The P2 prologue of the CTA's bm rows, fused: warp w computes rows w + 8 i (two at a time, their loads issued together); lane l holds the float4 chunks at columns 4 l + 128 j of a row, and every row statistic is the fixed-order sum (chunk order inside the lane, then the xor-butterfly: identical in every lane and in every CTA of the row block)."""
        pro, K, bm, BK = self.p2, self.kres, self.bm, self.bkt
        nch = K // 128
        warp = tidx // 32
        lane = tidx % 32
        inv_k = Float32(1.0 / K)
        gv_a = (
            cute.make_tensor(mGa.iterator, cute.make_layout((1, K), stride=(0, 1)))
            if pro >= 2
            else None
        )
        gv_b = cute.make_tensor(mGb.iterator, cute.make_layout((1, K), stride=(0, 1)))
        fga = [
            cute.make_rmem_tensor(cute.make_layout((1, 4), stride=(4, 1)), Float32)
            for j in range(nch)
        ]
        fgb = [
            cute.make_rmem_tensor(cute.make_layout((1, 4), stride=(4, 1)), Float32)
            for j in range(nch)
        ]
        for j in cutlass.range_constexpr(nch):
            if const_expr(pro >= 2):
                cute.autovec_copy(cute.local_tile(gv_a, (1, 4), (0, lane + 32 * j)), fga[j])
            cute.autovec_copy(cute.local_tile(gv_b, (1, 4), (0, lane + 32 * j)), fgb[j])
        for rp in cutlass.range_constexpr(bm // 16):
            rows = [rp * 16 + warp, rp * 16 + 8 + warp]
            fx = [
                [
                    cute.make_rmem_tensor(cute.make_layout((1, 4), stride=(4, 1)), Float32)
                    for j in range(nch)
                ]
                for h in range(2)
            ]
            fy = [
                [
                    cute.make_rmem_tensor(cute.make_layout((1, 4), stride=(4, 1)), Float32)
                    for j in range(nch)
                ]
                for h in range(2)
            ]
            for h in cutlass.range_constexpr(2):
                grow = m_tile * bm + rows[h]
                if grow < M:
                    for j in cutlass.range_constexpr(nch):
                        cute.autovec_copy(
                            cute.local_tile(mX, (1, 4), (grow, lane + 32 * j)), fx[h][j]
                        )
                        if const_expr(pro >= 2):
                            cute.autovec_copy(
                                cute.local_tile(mYb, (1, 4), (grow, lane + 32 * j)), fy[h][j]
                            )
            for h in cutlass.range_constexpr(2):
                r = rows[h]
                grow = m_tile * bm + r
                ok = grow < M
                live = ok
                if ok:
                    live = mMask[grow] != 0
                if const_expr(pro >= 2):
                    ss = Float32(0.0)
                    for j in cutlass.range_constexpr(nch):
                        t = fy[h][j].load()
                        ss = ss + (t * t).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                    for off in cutlass.range_constexpr(5):
                        ss = ss + cute.arch.shuffle_sync_bfly(ss, 16 >> off)
                    r1 = cute.math.rsqrt(ss * inv_k + eps2, fastmath=True)
                    for j in cutlass.range_constexpr(nch):
                        v = fx[h][j].load() + fy[h][j].load() * r1 * fga[j].load()
                        if const_expr(pro == 3):
                            v = v * mS[0]
                        fx[h][j].store(v)
                ss2 = Float32(0.0)
                for j in cutlass.range_constexpr(nch):
                    t = fx[h][j].load()
                    ss2 = ss2 + (t * t).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                for off in cutlass.range_constexpr(5):
                    ss2 = ss2 + cute.arch.shuffle_sync_bfly(ss2, 16 >> off)
                r2 = cute.math.rsqrt(ss2 * inv_k + eps2, fastmath=True)
                for j in cutlass.range_constexpr(nch):
                    fo = cute.make_rmem_tensor(cute.make_layout((1, 4), stride=(4, 1)), Float32)
                    fo.store(fx[h][j].load() * r2 * fgb[j].load())
                    if not live:
                        fx[h][j].fill(0.0)
                        fo.fill(0.0)
                    col = (lane + 32 * j) * 4
                    cute.autovec_copy(
                        fo, cute.local_tile(sA[None, None, col // BK], (1, 4), (r, (col % BK) // 4))
                    )
                    if const_expr(pro >= 2):
                        if ok:
                            if n_tile == 0:
                                cute.autovec_copy(
                                    fx[h][j], cute.local_tile(mV, (1, 4), (grow, lane + 32 * j))
                                )

    @cute.kernel
    def kernel(
        self,
        hq: Int32,
        eps: Float32,
        eps2: Float32,
        mA,
        mW,
        mA2,
        mW2,
        mY,
        mYS,
        mGq,
        mGk,
        mP,
        mX,
        mYb,
        mGa,
        mGb,
        mS,
        mMask,
        mV,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        sC_layout: cute.Layout,
        tcpA: cute.TiledCopy,
        tcpB: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm, bn, S, nthr, BK = self.bm, self.bn, self.stages, self.nthr, self.bkt
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        kgrp = tidx // self.gthr
        mtid = tidx % self.gthr
        ctid = tidx
        if const_expr(self.gp):
            ctid = mtid
        gq_pre = None
        gk_pre = None
        if const_expr(self.phase == PH_QKV and self.nsplit == 1 and self.bm >= 64):
            gq_pre = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gk_pre = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(cute.local_tile(mGq, (4,), (tidx % 32,)), gq_pre)
            cute.autovec_copy(cute.local_tile(mGk, (4,), (tidx % 32,)), gk_pre)
        if const_expr(self.p2 > 0):
            M = mX.shape[0]
            K = self.kres
        else:
            M = mA.shape[0]
            K = mA.shape[1]
        N = mW.shape[0]

        split = Int32(0)
        if const_expr(bm >= 64):
            pid = bx
            m_tiles = (M + bm - 1) // bm
            n_tiles = (N + bn - 1) // bn
            n_mn = m_tiles * n_tiles
            if const_expr(self.nsplit > 1):
                split = pid // n_mn
                pid = pid % n_mn
        if const_expr(bm == 128 and bn == 128):
            n_in_group = self.group_m * n_tiles
            gid = pid // n_in_group
            first_m = gid * self.group_m
            gsz = m_tiles - first_m
            if gsz > self.group_m:
                gsz = self.group_m
            m_tile = first_m + (pid % n_in_group) % gsz
            n_tile = (pid % n_in_group) // gsz
        elif const_expr(bm >= 64):
            m_tile = pid % m_tiles
            n_tile = pid // m_tiles
        else:
            m_tile = bx
            n_tile = by
            if const_expr(self.nsplit > 1):
                split = bz

        if const_expr(self.p2 == 0):
            gA = cute.local_tile(mA, (bm, BK), (m_tile, None))
        if const_expr(self.gflex):
            gW = None
        elif const_expr(self.phase == PH_GU):
            half = bn // 2
            per = BLK // half
            sW = mW.layout.stride[0]
            wv = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((half, 2), (per, N // 256), K),
                    stride=((sW, BLK * sW), (half * sW, 256 * sW), 1),
                ),
            )
            gW = cute.local_tile(wv[None, n_tile, None], (bn, BK), (0, None))
        else:
            gW = cute.local_tile(mW, (bn, BK), (n_tile, None))
        kt1 = (K + BK - 1) // BK
        kt_total = kt1
        K2 = Int32(0)
        if const_expr(self.has_a2):
            gA2 = cute.local_tile(mA2, (bm, BK), (m_tile, None))
            gW2 = cute.local_tile(mW2, (bn, BK), (n_tile, None))
            K2 = mA2.shape[1]
            kt_total = kt1 + (K2 + BK - 1) // BK
        a_chk = ((ctid % (BK // 4)) * 4) // 32
        b_chk = ((ctid % (BK // 8)) * 8) // 32
        t_begin = 0
        t_end = kt_total
        if const_expr(self.nsplit > 1):
            t_begin = split * kt_total // self.nsplit
            t_end = (split + 1) * kt_total // self.nsplit
        slot0 = 0
        if const_expr(self.gp):
            nt = t_end - t_begin
            t_end = t_begin + (kgrp + 1) * nt // self.kgroups
            t_begin = t_begin + kgrp * nt // self.kgroups
            slot0 = kgrp * S

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sA_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 128]

        @cute.struct
        class SharedC:
            c: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sC_layout)], 128]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(
            max(SharedAB.size_in_bytes(), SharedC.size_in_bytes()), byte_alignment=128
        )
        sA = SharedAB(storage).a.get_tensor(sA_layout)
        sB = SharedAB(storage).b.get_tensor(sB_layout)
        sC = SharedC(storage).c.get_tensor(sC_layout)

        thr_cpA = tcpA.get_slice(ctid)
        thr_cpB = tcpB.get_slice(ctid)
        tAsA = thr_cpA.partition_D(sA)
        tBgB = None
        if const_expr(not self.gflex):
            tBgB = thr_cpB.partition_S(gW)
        tBsB = thr_cpB.partition_D(sB)
        tAgA = None
        tApA = None
        tAgA2 = None
        tBgB2 = None
        if const_expr(self.has_a2):
            tAgA2 = thr_cpA.partition_S(gA2)
            tBgB2 = thr_cpB.partition_S(gW2)

        if const_expr(self.p2 == 0):
            tAgA = thr_cpA.partition_S(gA)
            cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (bm, BK), (m_tile, None))
            tAcA = thr_cpA.partition_S(cA)
            tApA = cute.make_rmem_tensor(
                cute.make_layout(
                    (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                    stride=(cute.size(tAgA, mode=[1]), 1, 0),
                ),
                Boolean,
            )
            for rv in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rv, m, 0] = cute.elem_less(tAcA[(0, rv), m, 0, 0][0], M)

            if M % bm != 0:
                for s in cutlass.range_constexpr(S):
                    tAsA[None, None, None, slot0 + s].fill(0.0)
                cute.arch.sync_threads()
        tBpB = None
        gat = None
        if const_expr(self.gflex):
            half = bn // 2
            cb = BK // 8
            rpp = self.cthr // cb
            sW = mW.layout.stride[0]
            ch = ctid % cb
            offs = []
            oks = []
            for j in cutlass.range_constexpr(bn // rpp):
                r = ctid // cb + j * rpp
                oc = n_tile * half + r % half
                wrow = 256 * (oc >> 7) + (oc & (BLK - 1)) + BLK * (r // half)
                offs.append(cute.assume(wrow * sW + ch * 8, divby=8))
                oks.append(oc * 2 < N)
            gat = (mW, offs, oks)
            if (n_tile + 1) * bn > N:
                for s in cutlass.range_constexpr(S):
                    tBsB[None, None, None, slot0 + s].fill(0.0)
                cute.arch.sync_threads()
        elif const_expr(self.flex):
            cB = cute.local_tile(cute.make_identity_tensor(mW.shape), (bn, BK), (n_tile, None))
            tBcB = thr_cpB.partition_S(cB)
            tBpB = cute.make_rmem_tensor(
                cute.make_layout(
                    (tBgB.shape[0][1], cute.size(tBgB, mode=[1]), cute.size(tBgB, mode=[2])),
                    stride=(cute.size(tBgB, mode=[1]), 1, 0),
                ),
                Boolean,
            )
            for rv in range(tBpB.shape[0]):
                for m in range(tBpB.shape[1]):
                    tBpB[rv, m, 0] = cute.elem_less(tBcB[(0, rv), m, 0, 0][0], N)
            if (n_tile + 1) * bn > N:
                for s in cutlass.range_constexpr(S):
                    tBsB[None, None, None, slot0 + s].fill(0.0)
                cute.arch.sync_threads()

        load_idx = t_begin
        for s in cutlass.range_constexpr(S - 1):
            if load_idx < t_end:
                self._load(
                    load_idx,
                    slot0 + s,
                    kt1,
                    K,
                    K2,
                    a_chk,
                    b_chk,
                    tcpA,
                    tcpB,
                    tAgA,
                    tBgB,
                    tAgA2,
                    tBgB2,
                    tAsA,
                    tBsB,
                    tApA,
                    tBpB,
                    gat,
                )
            cute.arch.cp_async_commit_group()
            load_idx = load_idx + 1
        if const_expr(self.p2 > 0):
            self._p2_prologue(sA, mX, mYb, mGa, mGb, mS, mMask, mV, eps2, m_tile, n_tile, M, tidx)

        thr_mma = tiled_mma.get_slice(mtid)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCsC = thr_mma.partition_C(sC[None, None, 0])
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        acc = tiled_mma.make_fragment_C(tCsC)
        part = tiled_mma.make_fragment_C(tCsC)
        acc.fill(0.0)
        tCrAf = cute.make_fragment_like(tCrA, Float32)
        tAh = cute.make_fragment_like(tCrA[None, None, 0])
        tAl = cute.make_fragment_like(tCrA[None, None, 0])
        tAu = cute.make_fragment_like(tCrA[None, None, 0])
        tRes = cute.make_fragment_like(tCrA[None, None, 0], Float32)

        s2rA = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
            tiled_mma,
        )
        s2rB = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16), tiled_mma
        )
        thr_s2rA = s2rA.get_slice(mtid)
        thr_s2rB = s2rB.get_slice(mtid)
        tXsA = thr_s2rA.partition_S(sA)
        tXrA = thr_s2rA.retile(tCrAf)
        tXsB = thr_s2rB.partition_S(sB)
        tXrB = thr_s2rB.retile(tCrB)

        nkb = cute.size(tCrA, mode=[2])
        kb0 = 0
        if const_expr(not self.gp):
            nkb = nkb // self.kgroups
            kb0 = kgrp * nkb
        smem_read = 0
        smem_write = S - 1
        if const_expr(self.p2 > 0):
            tXsA_p = tXsA[None, None, None, t_begin]
        else:
            tXsA_p = tXsA[None, None, None, slot0]
        tXsB_p = tXsB[None, None, None, slot0]
        cute.arch.cp_async_wait_group(S - 2)
        cute.arch.sync_threads()
        cute.copy(s2rA, tXsA_p[None, None, kb0], tXrA[None, None, 0])
        cute.copy(s2rB, tXsB_p[None, None, kb0], tXrB[None, None, 0])

        for t in range(t_begin, t_end):
            for kb in cutlass.range_constexpr(nkb):
                if const_expr(kb == nkb - 1):
                    if const_expr(self.p2 > 0):
                        tn = t + 1
                        if tn == t_end:
                            tn = t
                        tXsA_p = tXsA[None, None, None, tn]
                    else:
                        tXsA_p = tXsA[None, None, None, slot0 + smem_read]
                    tXsB_p = tXsB[None, None, None, slot0 + smem_read]
                    cute.arch.cp_async_wait_group(S - 2)
                    if const_expr(self.gp):
                        cute.arch.barrier(barrier_id=1 + kgrp, number_of_threads=self.gthr)
                    else:
                        cute.arch.sync_threads()
                kbn = (kb + 1) % nkb
                cute.copy(s2rA, tXsA_p[None, None, kb0 + kbn], tXrA[None, None, kbn])
                cute.copy(s2rB, tXsB_p[None, None, kb0 + kbn], tXrB[None, None, kbn])
                if const_expr(kb == 0):
                    if load_idx < t_end:
                        self._load(
                            load_idx,
                            slot0 + smem_write,
                            kt1,
                            K,
                            K2,
                            a_chk,
                            b_chk,
                            tcpA,
                            tcpB,
                            tAgA,
                            tBgB,
                            tAgA2,
                            tBgB2,
                            tAsA,
                            tBsB,
                            tApA,
                            tBpB,
                            gat,
                        )
                    load_idx = load_idx + 1
                    cute.arch.cp_async_commit_group()
                    smem_write = smem_read
                    smem_read = smem_read + 1
                    if smem_read == S:
                        smem_read = 0
                _split3(tCrAf[None, None, kb], tAh, tAl, tAu, tRes)
                if const_expr(kb % self.pk == 0):
                    part.fill(0.0)
                cute.gemm(tiled_mma, part, tAh, tCrB[None, None, kb], part)
                cute.gemm(tiled_mma, part, tAl, tCrB[None, None, kb], part)
                cute.gemm(tiled_mma, part, tAu, tCrB[None, None, kb], part)
                if const_expr(kb % self.pk == self.pk - 1):
                    acc.store(acc.load() + part.load())

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        cute.autovec_copy(acc, thr_mma.partition_C(sC[None, None, kgrp]))
        cute.arch.sync_threads()
        if const_expr(self.gflex):
            ethr = _flex_ethr(bm, bn // 2, nthr)
            if tidx < ethr:
                _epilogue_gflex(self.save, bm, bn, ethr, sC, mY, mYS, m_tile, n_tile, M, N, tidx)
        elif const_expr(self.flex):
            ethr = _flex_ethr(bm, bn, nthr)
            if tidx < ethr:
                _epilogue_flex(bm, bn, ethr, sC, mY, m_tile, n_tile, M, N, tidx)
        elif const_expr(self.nsplit == 1):
            _epilogue(
                self.phase,
                self.scatter,
                self.save,
                bm,
                bn,
                nthr,
                1,
                sC,
                None,
                mY,
                mYS,
                mGq,
                mGk,
                hq,
                eps,
                m_tile,
                n_tile,
                M,
                N,
                tidx,
                gq_pre,
                gk_pre,
            )
        else:
            _epilogue(
                PH_DOWN,
                False,
                False,
                bm,
                bn,
                nthr,
                1,
                sC,
                None,
                mP[split, None, None],
                None,
                None,
                None,
                hq,
                eps,
                m_tile,
                n_tile,
                M,
                N,
                tidx,
            )


class _GemmWP:
    """Direct (one-launch) schedule for small M with warp-private pipelines: the CTA tile (16 wm, wt wn) is computed by eight warps, warp (mw, nw, g) owns the 16 x wt sub-tile (mw, nw) (wt 64, or 32 for o_dv / down) over the contiguous range g of the 32-k chunks of K (+ K2), streamed through its own cp.async ring (no CTA barrier in the mainloop: warps synchronise only with themselves)."""

    def __init__(self, phase, scatter, save, has_a2, wm, wn, stages, wt=64, group_m=8):
        self.phase, self.scatter, self.save, self.has_a2 = phase, scatter, save, has_a2
        self.wm, self.wn, self.kg, self.stages, self.wt = wm, wn, 8 // (wm * wn), stages, wt
        self.bm, self.bn, self.nthr, self.group_m = 16 * wm, wt * wn, 256, group_m
        self.ethr = min(256, self.bm * self.bn // 4)
        if not (wm * wn * self.kg == 8 and (wt == 64 or phase in (PH_ODV, PH_DOWN))):
            raise AssertionError(
                "assertion failed: wm * wn * self.kg == 8 and (wt == 64 or phase in (PH_ODV, PH_DOWN))"
            )

    @cute.jit
    def __call__(self, mA, mW, mA2, mW2, mY, mYS, mGq, mGk, hq: Int32, eps: Float32, stream):
        S = self.stages
        a_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 2), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
        sA_layout = cute.tile_to_shape(a_atom, (16, 32, 8 * S), (0, 1, 2))
        b_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
        sB_layout = cute.tile_to_shape(b_atom, (self.wt, 32, 8 * S), (0, 1, 2))
        sC_layout = cute.make_layout(
            (self.bm, self.bn, self.kg), stride=(self.bn + 8, 1, self.bm * (self.bn + 8))
        )
        g2s = cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
        tcpA = cute.make_tiled_copy_tv(
            cute.make_copy_atom(g2s, Float32, num_bits_per_copy=128),
            cute.make_layout((4, 8), stride=(8, 1)),
            cute.make_layout((1, 4)),
        )
        tcpB = cute.make_tiled_copy_tv(
            cute.make_copy_atom(g2s, BFloat16, num_bits_per_copy=128),
            cute.make_layout((8, 4), stride=(4, 1)),
            cute.make_layout((1, 8)),
        )
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16)
        )
        m_tiles = (mA.shape[0] + self.bm - 1) // self.bm
        n_tiles = mW.shape[0] // self.bn
        self.kernel(
            hq,
            eps,
            mA,
            mW,
            mA2,
            mW2,
            mY,
            mYS,
            mGq,
            mGk,
            sA_layout,
            sB_layout,
            sC_layout,
            tcpA,
            tcpB,
            tiled_mma,
        ).launch(grid=(m_tiles, n_tiles, 1), block=(self.nthr, 1, 1), stream=stream)

    @cute.jit
    def _load(self, c, st, C1, tcpA, tcpB, tAgA, tBgB, tAgA2, tBgB2, tAsA, tBsB, tApA):
        """cp.async of the 32-k chunk c (main operand, then the o_dv tail) into this warp's stage st."""
        if c < C1:
            cute.copy(tcpA, tAgA[None, None, None, c], tAsA[None, None, None, st], pred=tApA)
            cute.copy(tcpB, tBgB[None, None, None, c], tBsB[None, None, None, st])
        else:
            if const_expr(self.has_a2):
                cute.copy(
                    tcpA, tAgA2[None, None, None, c - C1], tAsA[None, None, None, st], pred=tApA
                )
                cute.copy(tcpB, tBgB2[None, None, None, c - C1], tBsB[None, None, None, st])

    @cute.kernel
    def kernel(
        self,
        hq: Int32,
        eps: Float32,
        mA,
        mW,
        mA2,
        mW2,
        mY,
        mYS,
        mGq,
        mGk,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        sC_layout: cute.Layout,
        tcpA: cute.TiledCopy,
        tcpB: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm, bn, S, wm, wn, kg = self.bm, self.bn, self.stages, self.wm, self.wn, self.kg
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        mw = warp % wm
        nw = (warp // wm) % wn
        g = warp // (wm * wn)
        M = mA.shape[0]
        K = mA.shape[1]
        N = mW.shape[0]

        m_tile = bx
        n_tile = by

        mrow = m_tile * wm + mw
        gA = cute.local_tile(mA, (16, 32), (mrow, None))
        if const_expr(self.phase == PH_GU):
            half = bn // 2
            per = BLK // half
            sW = mW.layout.stride[0]
            wv = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((half, 2), (per, N // 256), K),
                    stride=((sW, BLK * sW), (half * sW, 256 * sW), 1),
                ),
            )
            gW = cute.local_tile(wv[None, n_tile, None], (64, 32), (nw, None))
        else:
            gW = cute.local_tile(mW, (self.wt, 32), (n_tile * wn + nw, None))
        C1 = K // 32
        C = C1
        if const_expr(self.has_a2):
            C = C1 + mA2.shape[1] // 32
        c_lo = g * C // kg
        c_hi = (g + 1) * C // kg
        nmy = c_hi - c_lo

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sA_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 128]

        @cute.struct
        class SharedC:
            c: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sC_layout)], 128]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(
            max(SharedAB.size_in_bytes(), SharedC.size_in_bytes()), byte_alignment=128
        )
        sA = SharedAB(storage).a.get_tensor(sA_layout)
        sB = SharedAB(storage).b.get_tensor(sB_layout)
        sC = SharedC(storage).c.get_tensor(sC_layout)

        thr_cpA = tcpA.get_slice(lane)
        thr_cpB = tcpB.get_slice(lane)
        tAgA = thr_cpA.partition_S(gA)
        tAsA = thr_cpA.partition_D(sA)
        tBgB = thr_cpB.partition_S(gW)
        tBsB = thr_cpB.partition_D(sB)
        tAgA2 = None
        tBgB2 = None
        if const_expr(self.has_a2):
            tAgA2 = thr_cpA.partition_S(cute.local_tile(mA2, (16, 32), (mrow, None)))
            tBgB2 = thr_cpB.partition_S(
                cute.local_tile(mW2, (self.wt, 32), (n_tile * wn + nw, None))
            )
        cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (16, 32), (mrow, None))
        tAcA = thr_cpA.partition_S(cA)
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            Boolean,
        )
        for rv in range(tApA.shape[0]):
            for m in range(tApA.shape[1]):
                tApA[rv, m, 0] = cute.elem_less(tAcA[(0, rv), m, 0, 0][0], M)

        if M % bm != 0:
            for s in cutlass.range_constexpr(S):
                tAsA[None, None, None, warp * S + s].fill(0.0)
            cute.arch.sync_warp()

        for s in cutlass.range_constexpr(S - 1):
            if s < nmy:
                self._load(
                    c_lo + s,
                    warp * S + s,
                    C1,
                    tcpA,
                    tcpB,
                    tAgA,
                    tBgB,
                    tAgA2,
                    tBgB2,
                    tAsA,
                    tBsB,
                    tApA,
                )
            cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(lane)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        sCw = cute.local_tile(sC[None, None, g], (16, self.wt), (mw, nw))
        tCsC = thr_mma.partition_C(sCw)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        acc = tiled_mma.make_fragment_C(tCsC)
        part = tiled_mma.make_fragment_C(tCsC)
        acc.fill(0.0)
        tCrAf = cute.make_fragment_like(tCrA, Float32)
        tAh = cute.make_fragment_like(tCrA[None, None, 0])
        tAl = cute.make_fragment_like(tCrA[None, None, 0])
        tAu = cute.make_fragment_like(tCrA[None, None, 0])
        tRes = cute.make_fragment_like(tCrA[None, None, 0], Float32)
        s2rA = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
            tiled_mma,
        )
        s2rB = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16), tiled_mma
        )
        thr_s2rA = s2rA.get_slice(lane)
        thr_s2rB = s2rB.get_slice(lane)
        tXsA = thr_s2rA.partition_S(sA)
        tXrA = thr_s2rA.retile(tCrAf)
        tXsB = thr_s2rB.partition_S(sB)
        tXrB = thr_s2rB.retile(tCrB)

        rd = 0
        wr = S - 1
        for i in range(nmy):
            cute.arch.cp_async_wait_group(S - 2)
            cute.arch.sync_warp()
            for kb in cutlass.range_constexpr(2):
                cute.copy(s2rA, tXsA[None, None, kb, warp * S + rd], tXrA[None, None, kb])
                cute.copy(s2rB, tXsB[None, None, kb, warp * S + rd], tXrB[None, None, kb])
            if i + S - 1 < nmy:
                self._load(
                    c_lo + i + S - 1,
                    warp * S + wr,
                    C1,
                    tcpA,
                    tcpB,
                    tAgA,
                    tBgB,
                    tAgA2,
                    tBgB2,
                    tAsA,
                    tBsB,
                    tApA,
                )
            cute.arch.cp_async_commit_group()
            wr = rd
            rd = rd + 1
            if rd == S:
                rd = 0
            for kb in cutlass.range_constexpr(2):
                _split3(tCrAf[None, None, kb], tAh, tAl, tAu, tRes)
                if const_expr(kb == 0):
                    part.fill(0.0)
                cute.gemm(tiled_mma, part, tAh, tCrB[None, None, kb], part)
                cute.gemm(tiled_mma, part, tAl, tCrB[None, None, kb], part)
                cute.gemm(tiled_mma, part, tAu, tCrB[None, None, kb], part)
            acc.store(acc.load() + part.load())

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        cute.autovec_copy(acc, tCsC)
        cute.arch.sync_threads()
        if const_expr(self.ethr == self.nthr):
            _epilogue(
                self.phase,
                self.scatter,
                self.save,
                bm,
                bn,
                self.nthr,
                1,
                sC,
                None,
                mY,
                mYS,
                mGq,
                mGk,
                hq,
                eps,
                m_tile,
                n_tile,
                M,
                N,
                tidx,
            )
        else:
            if tidx < self.ethr:
                _epilogue(
                    self.phase,
                    self.scatter,
                    self.save,
                    bm,
                    bn,
                    self.ethr,
                    1,
                    sC,
                    None,
                    mY,
                    mYS,
                    mGq,
                    mGk,
                    hq,
                    eps,
                    m_tile,
                    n_tile,
                    M,
                    N,
                    tidx,
                )


class _Reduce:
    """Fixed-order sum of the split-K partials + the fused epilogue; one CTA per (bm, bn) output tile."""

    def __init__(self, phase, scatter, save, bm, bn, nsplit):
        self.phase, self.scatter, self.save, self.bm, self.bn, self.nsplit = (
            phase,
            scatter,
            save,
            bm,
            bn,
            nsplit,
        )
        self.nthr = 256

    @cute.jit
    def __call__(self, mP, mY, mYS, mGq, mGk, hq: Int32, eps: Float32, stream):
        m_tiles = (mP.shape[1] + self.bm - 1) // self.bm
        n_tiles = mP.shape[2] // self.bn
        self.kernel(hq, eps, mP, mY, mYS, mGq, mGk).launch(
            grid=(m_tiles, n_tiles, 1), block=(self.nthr, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, hq: Int32, eps: Float32, mP, mY, mYS, mGq, mGk):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, _ = cute.arch.block_idx()
        M = mP.shape[1]
        N = mP.shape[2]
        _epilogue(
            self.phase,
            self.scatter,
            self.save,
            self.bm,
            self.bn,
            self.nthr,
            self.nsplit,
            None,
            mP,
            mY,
            mYS,
            mGq,
            mGk,
            hq,
            eps,
            m_tile,
            n_tile,
            M,
            N,
            tidx,
        )


class _GemmSK:
    """Stream-K schedule of the same mainloop for grids that cannot fill the machine with whole tiles: CTA c of G takes the contiguous unit range [U c / G, U (c + 1) / G) of the U = tiles x k-tiles (tile-major) iteration space; the accumulator of every tile segment it covers is written straight from registers, in fragment order (16 coalesced float4 rows per thread), to the slot P[t * cmax + (c - c_lo(t))] of tile t (c_lo(t) = its first contributor); the _FixSK kernel sums each tile's contributors in CTA order and runs the fused epilogue."""

    def __init__(self, phase, has_a2, bm, bn, wm, wn, stages, bk=32, hs=False):
        self.phase, self.has_a2 = phase, has_a2
        self.hs = hs
        self.bm, self.bn, self.wm, self.wn, self.stages = bm, bn, wm, wn, stages
        self.nthr = wm * wn * 32
        self.bk = bk
        self.pk = min(bk // 16, 4)
        if not (not (has_a2 and bk != 32)):
            raise AssertionError("assertion failed: not (has_a2 and bk != 32)")

    @cute.jit
    def __call__(self, mA, mW, mA2, mW2, mP, sk_cmax: Int32, stream):
        bm, bn, S, nthr, bk = self.bm, self.bn, self.stages, self.nthr, self.bk
        a_atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 2), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
        sA_layout = cute.tile_to_shape(a_atom, (bm, bk, S), (0, 1, 2))
        if const_expr(bk == 32):
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
            )
        else:
            b_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
        sB_layout = cute.tile_to_shape(b_atom, (bn, bk, S), (0, 1, 2))
        g2s = cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL)
        tcpA = cute.make_tiled_copy_tv(
            cute.make_copy_atom(g2s, Float32, num_bits_per_copy=128),
            cute.make_layout((nthr // 8, 8), stride=(8, 1)),
            cute.make_layout((1, 4)),
        )
        tcpB = cute.make_tiled_copy_tv(
            cute.make_copy_atom(g2s, BFloat16, num_bits_per_copy=128),
            cute.make_layout((nthr // 4, 4), stride=(4, 1)),
            cute.make_layout((1, 8)),
        )
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.wm, self.wn, 1)),
            permutation_mnk=(self.wm * 16, self.wn * 16, 16),
        )
        self.kernel(
            sk_cmax, mA, mW, mA2, mW2, mP, sA_layout, sB_layout, tcpA, tcpB, tiled_mma
        ).launch(grid=(NUM_SM, 1, 1), block=(nthr, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        sk_cmax: Int32,
        mA,
        mW,
        mA2,
        mW2,
        mP,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tcpA: cute.TiledCopy,
        tcpB: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bm, bn, S, BK = self.bm, self.bn, self.stages, self.bk
        tidx, _, _ = cute.arch.thread_idx()
        c, _, _ = cute.arch.block_idx()
        M = mA.shape[0]
        K = mA.shape[1]
        N = mW.shape[0]
        m_tiles = (M + bm - 1) // bm
        kt1 = K // BK
        kt = kt1
        if const_expr(self.has_a2):
            kt = kt1 + mA2.shape[1] // BK
        U = m_tiles * (N // bn) * kt
        if const_expr(self.hs):
            h_begin = (2 * U * c) // NUM_SM
            h_end = (2 * U * (c + 1)) // NUM_SM
            u_begin = h_begin // 2
            u_end = (h_end + 1) // 2
        else:
            u_begin = (U * c) // NUM_SM
            u_end = (U * (c + 1)) // NUM_SM
        t_first = u_begin // kt
        n_seg = Int32(0)
        if u_end > u_begin:
            n_seg = (u_end - 1) // kt - t_first + 1

        gA = cute.local_tile(mA, (bm, BK), (None, None))
        if const_expr(self.phase == PH_GU):
            half = bn // 2
            per = BLK // half
            sW = mW.layout.stride[0]
            gW = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((half, 2), BK, (per, N // 256), kt1),
                    stride=((sW, BLK * sW), 1, (half * sW, 256 * sW), BK),
                ),
            )
        else:
            gW = cute.local_tile(mW, (bn, BK), (None, None))
        cA = cute.local_tile(cute.make_identity_tensor(mA.shape), (bm, BK), (None, None))

        @cute.struct
        class SharedAB:
            a: cute.struct.Align[cute.struct.MemRange[Float32, cute.cosize(sA_layout)], 128]
            b: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 128]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedAB.size_in_bytes(), byte_alignment=128)
        sA = SharedAB(storage).a.get_tensor(sA_layout)
        sB = SharedAB(storage).b.get_tensor(sB_layout)

        thr_cpA = tcpA.get_slice(tidx)
        thr_cpB = tcpB.get_slice(tidx)
        tAgA = thr_cpA.partition_S(gA)
        tAcA = thr_cpA.partition_S(cA)
        tAsA = thr_cpA.partition_D(sA)
        tBgB = thr_cpB.partition_S(gW)
        tBsB = thr_cpB.partition_D(sB)
        if const_expr(self.has_a2):
            tAgA2 = thr_cpA.partition_S(cute.local_tile(mA2, (bm, BK), (None, None)))
            tBgB2 = thr_cpB.partition_S(cute.local_tile(mW2, (bn, BK), (None, None)))
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
                stride=(cute.size(tAgA, mode=[1]), 1, 0),
            ),
            Boolean,
        )
        if M % bm != 0:
            tAsA.fill(0.0)
            cute.arch.sync_threads()

        load_u = u_begin
        lk = u_begin - t_first * kt
        ml = t_first % m_tiles
        nl = t_first // m_tiles
        for s in cutlass.range_constexpr(S - 1):
            if load_u < u_end:
                for rv in cutlass.range_constexpr(cute.size(tApA, mode=[0])):
                    for m in cutlass.range_constexpr(cute.size(tApA, mode=[1])):
                        tApA[rv, m, 0] = cute.elem_less(tAcA[(0, rv), m, 0, ml, 0][0], M)
                if lk < kt1:
                    cute.copy(
                        tcpA, tAgA[None, None, None, ml, lk], tAsA[None, None, None, s], pred=tApA
                    )
                    cute.copy(tcpB, tBgB[None, None, None, nl, lk], tBsB[None, None, None, s])
                else:
                    if const_expr(self.has_a2):
                        cute.copy(
                            tcpA,
                            tAgA2[None, None, None, ml, lk - kt1],
                            tAsA[None, None, None, s],
                            pred=tApA,
                        )
                        cute.copy(
                            tcpB, tBgB2[None, None, None, nl, lk - kt1], tBsB[None, None, None, s]
                        )
            cute.arch.cp_async_commit_group()
            load_u = load_u + 1
            lk = lk + 1
            if lk == kt:
                lk = 0
                ml = ml + 1
                if ml == m_tiles:
                    ml = 0
                    nl = nl + 1

        thr_mma = tiled_mma.get_slice(tidx)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        acc = tiled_mma.make_fragment_C(thr_mma.partition_shape_C((bm, bn)))
        nfr = cute.size(acc) // 4
        accv = cute.make_tensor(acc.iterator, cute.make_layout((nfr, 4), stride=(4, 1)))
        part = cute.make_fragment_like(acc)
        acc.fill(0.0)
        tCrAf = cute.make_fragment_like(tCrA, Float32)
        tAh = cute.make_fragment_like(tCrA[None, None, 0])
        tAl = cute.make_fragment_like(tCrA[None, None, 0])
        tAu = cute.make_fragment_like(tCrA[None, None, 0])
        tRes = cute.make_fragment_like(tCrA[None, None, 0], Float32)
        s2rA = cute.make_tiled_copy_A(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64),
            tiled_mma,
        )
        s2rB = cute.make_tiled_copy_B(
            cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16), tiled_mma
        )
        thr_s2rA = s2rA.get_slice(tidx)
        thr_s2rB = s2rB.get_slice(tidx)
        tXsA = thr_s2rA.partition_S(sA)
        tXrA = thr_s2rA.retile(tCrAf)
        tXsB = thr_s2rB.partition_S(sB)
        tXrB = thr_s2rB.retile(tCrB)

        nkb = cute.size(tCrA, mode=[2])
        smem_read = 0
        smem_write = S - 1
        tXsA_p = tXsA[None, None, None, 0]
        tXsB_p = tXsB[None, None, None, 0]
        cute.arch.cp_async_wait_group(S - 2)
        cute.arch.sync_threads()
        cute.copy(s2rA, tXsA_p[None, None, 0], tXrA[None, None, 0])
        cute.copy(s2rB, tXsB_p[None, None, 0], tXrB[None, None, 0])

        u = u_begin
        for seg in range(n_seg):
            seg_end = (t_first + seg + 1) * kt
            if seg_end > u_end:
                seg_end = u_end
            for _uu in range(u, seg_end):
                kb_lo = Int32(0)
                kb_hi = Int32(nkb)
                if const_expr(self.hs):
                    if 2 * _uu < h_begin:
                        kb_lo = Int32(nkb // 2)
                    if 2 * _uu + 2 > h_end:
                        kb_hi = Int32(nkb // 2)
                for kb in cutlass.range_constexpr(nkb):
                    if const_expr(kb == nkb - 1):
                        tXsA_p = tXsA[None, None, None, smem_read]
                        tXsB_p = tXsB[None, None, None, smem_read]
                        cute.arch.cp_async_wait_group(S - 2)
                        cute.arch.sync_threads()
                    kbn = (kb + 1) % nkb
                    cute.copy(s2rA, tXsA_p[None, None, kbn], tXrA[None, None, kbn])
                    cute.copy(s2rB, tXsB_p[None, None, kbn], tXrB[None, None, kbn])
                    if const_expr(kb == 0):
                        if load_u < u_end:
                            for rv in cutlass.range_constexpr(cute.size(tApA, mode=[0])):
                                for m in cutlass.range_constexpr(cute.size(tApA, mode=[1])):
                                    tApA[rv, m, 0] = cute.elem_less(
                                        tAcA[(0, rv), m, 0, ml, 0][0], M
                                    )
                            if lk < kt1:
                                cute.copy(
                                    tcpA,
                                    tAgA[None, None, None, ml, lk],
                                    tAsA[None, None, None, smem_write],
                                    pred=tApA,
                                )
                                cute.copy(
                                    tcpB,
                                    tBgB[None, None, None, nl, lk],
                                    tBsB[None, None, None, smem_write],
                                )
                            else:
                                if const_expr(self.has_a2):
                                    cute.copy(
                                        tcpA,
                                        tAgA2[None, None, None, ml, lk - kt1],
                                        tAsA[None, None, None, smem_write],
                                        pred=tApA,
                                    )
                                    cute.copy(
                                        tcpB,
                                        tBgB2[None, None, None, nl, lk - kt1],
                                        tBsB[None, None, None, smem_write],
                                    )
                        load_u = load_u + 1
                        lk = lk + 1
                        if lk == kt:
                            lk = 0
                            ml = ml + 1
                            if ml == m_tiles:
                                ml = 0
                                nl = nl + 1
                        cute.arch.cp_async_commit_group()
                        smem_write = smem_read
                        smem_read = smem_read + 1
                        if smem_read == S:
                            smem_read = 0
                    if const_expr(kb % self.pk == 0):
                        part.fill(0.0)
                    if const_expr(self.hs):
                        if (kb_lo <= kb) & (kb < kb_hi):
                            _split3(tCrAf[None, None, kb], tAh, tAl, tAu, tRes)
                            cute.gemm(tiled_mma, part, tAh, tCrB[None, None, kb], part)
                            cute.gemm(tiled_mma, part, tAl, tCrB[None, None, kb], part)
                            cute.gemm(tiled_mma, part, tAu, tCrB[None, None, kb], part)
                    else:
                        _split3(tCrAf[None, None, kb], tAh, tAl, tAu, tRes)
                        cute.gemm(tiled_mma, part, tAh, tCrB[None, None, kb], part)
                        cute.gemm(tiled_mma, part, tAl, tCrB[None, None, kb], part)
                        cute.gemm(tiled_mma, part, tAu, tCrB[None, None, kb], part)
                    if const_expr(kb % self.pk == self.pk - 1):
                        acc.store(acc.load() + part.load())
            t = t_first + seg
            if const_expr(self.hs):
                c_lo = (NUM_SM * (2 * t * kt + 1) + 2 * U - 1) // (2 * U) - 1
            else:
                c_lo = (NUM_SM * (t * kt + 1) + U - 1) // U - 1
            cute.autovec_copy(accv, mP[t * sk_cmax + c - c_lo, tidx // 32, None, tidx % 32, None])
            acc.fill(0.0)
            u = seg_end
        cute.arch.cp_async_wait_group(0)


class _FixSK:
    """Stream-K fix-up: one 256-thread CTA per (tile, 16-row block = warp row m of the GEMM CTA)."""

    def __init__(self, phase, scatter, save, bm, bn, wm, wn, cmax, hs=False):
        self.phase, self.scatter, self.save, self.bm, self.bn = phase, scatter, save, bm, bn
        self.hs = hs
        self.wm, self.wn, self.cmax = wm, wn, cmax
        self.nthr = 256
        self.nfr = bn // wn // 8
        self.vpt = wn * self.nfr // 8

    @cute.jit
    def __call__(
        self, mP, mY, mYS, mGq, mGk, hq: Int32, eps: Float32, sk_kt: Int32, sk_n: Int32, stream
    ):
        m_tiles = (mY.shape[0] + self.bm - 1) // self.bm
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((1, self.wn, 1)), permutation_mnk=(16, self.wn * 16, 16)
        )
        sC_layout = cute.make_layout((16, self.bn), stride=(self.bn + 8, 1))
        self.kernel(hq, eps, sk_kt, sk_n, mP, mY, mYS, mGq, mGk, sC_layout, tiled_mma).launch(
            grid=(self.wm, m_tiles, sk_n // self.bn), block=(self.nthr, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        hq: Int32,
        eps: Float32,
        kt: Int32,
        N: Int32,
        mP,
        mY,
        mYS,
        mGq,
        mGk,
        sC_layout: cute.Layout,
        tiled_mma: cute.TiledMma,
    ):
        vpt = self.vpt
        tidx, _, _ = cute.arch.thread_idx()
        rb, m_tile, n_tile = cute.arch.block_idx()
        M = mY.shape[0]
        m_tiles = (M + self.bm - 1) // self.bm
        t = n_tile * m_tiles + m_tile
        U = m_tiles * (N // self.bn) * kt
        if const_expr(self.hs):
            kt = 2 * kt
            U = 2 * U
        c_lo = (NUM_SM * (t * kt + 1) + U - 1) // U - 1
        c_hi = (NUM_SM * ((t + 1) * kt) + U - 1) // U - 1
        fw = tidx // 32
        lane = tidx % 32
        nl = (fw * vpt) // self.nfr
        r0 = (fw * vpt) % self.nfr
        w = rb + self.wm * nl
        gq_pre = None
        gk_pre = None
        if const_expr(self.phase == PH_QKV):
            gq_pre = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            gk_pre = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            cute.autovec_copy(cute.local_tile(mGq, (4,), (tidx % 32,)), gq_pre)
            cute.autovec_copy(cute.local_tile(mGk, (4,), (tidx % 32,)), gk_pre)
        ncon = c_hi - c_lo + 1
        base = t * self.cmax
        ch = min(self.cmax, 6)
        fts = []
        for j in cutlass.range_constexpr(ch):
            fts.append(cute.make_rmem_tensor(cute.make_layout((vpt, 4), stride=(4, 1)), Float32))
            if const_expr(j == 0):
                cute.autovec_copy(
                    cute.local_tile(mP[base, w, None, lane, None], (vpt, 4), (r0 // vpt, 0)), fts[0]
                )
            else:
                if j < ncon:
                    cute.autovec_copy(
                        cute.local_tile(
                            mP[base + j, w, None, lane, None], (vpt, 4), (r0 // vpt, 0)
                        ),
                        fts[j],
                    )
        fc = cute.make_rmem_tensor(cute.make_layout((vpt, 4), stride=(4, 1)), Float32)
        fc.store(fts[0].load())
        for j in cutlass.range_constexpr(1, ch):
            if j < ncon:
                fc.store(fc.load() + fts[j].load())
        if const_expr(self.cmax > ch):
            for jb in cutlass.range(ch, ncon, ch):
                for j in cutlass.range_constexpr(ch):
                    if jb + j < ncon:
                        cute.autovec_copy(
                            cute.local_tile(
                                mP[base + jb + j, w, None, lane, None], (vpt, 4), (r0 // vpt, 0)
                            ),
                            fts[j],
                        )
                for j in cutlass.range_constexpr(ch):
                    if jb + j < ncon:
                        fc.store(fc.load() + fts[j].load())

        smem = cutlass.utils.SmemAllocator()
        sC = smem.allocate_tensor(Float32, sC_layout, byte_alignment=128)
        tCsC = tiled_mma.get_slice(nl * 32 + lane).partition_C(sC)
        for e in cutlass.range_constexpr(vpt * 4):
            tCsC[r0 * 4 + e] = fc[e // 4, e % 4]
        cute.arch.sync_threads()
        _epilogue(
            self.phase,
            self.scatter,
            self.save,
            16,
            self.bn,
            self.nthr,
            1,
            sC,
            None,
            mY,
            mYS,
            mGq,
            mGk,
            hq,
            eps,
            m_tile * self.wm + rb,
            n_tile,
            M,
            N,
            tidx,
            gq_pre,
            gk_pre,
        )


class _Rows:
    """P2 prologue: one CTA of at most 128 threads per row (one or more float4 chunks per thread); fixed-order block reductions (warp xor-butterfly, then the per-warp sums in warp order, identical in every thread)."""

    def __init__(self, pro, k):
        self.pro, self.k = pro, k
        self.nvec = k // 4
        self.nthr = min(self.nvec, 128)
        self.chunks = (self.nvec + self.nthr - 1) // self.nthr

    @cute.jit
    def __call__(self, eps: Float32, mX, mYb, mGa, mGb, mS, mMask, mV, mAo, stream):
        self.kernel(eps, mX, mYb, mGa, mGb, mS, mMask, mV, mAo).launch(
            grid=(mX.shape[0], 1, 1), block=(self.nthr, 1, 1), stream=stream
        )

    @cute.jit
    def _block_sum(self, val: Float32, red, warp, lane, nw):
        for off in cutlass.range_constexpr(5):
            val = val + cute.arch.shuffle_sync_bfly(val, 16 >> off)
        if lane == 0:
            red[warp] = val
        cute.arch.sync_threads()
        tot = red[0]
        for i in cutlass.range_constexpr(1, nw):
            tot = tot + red[i]
        return tot

    @cute.kernel
    def kernel(self, eps: Float32, mX, mYb, mGa, mGb, mS, mMask, mV, mAo):
        pro, K, nvec, nthr, chunks = self.pro, self.k, self.nvec, self.nthr, self.chunks
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        nw = nthr // 32
        warp = tidx // 32
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        red1 = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
        red2 = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
        inv_k = Float32(1.0 / K)
        live = mMask[row] != 0
        sc = Float32(1.0)
        if const_expr(pro == 3):
            sc = mS[0]
        gb = cute.make_tensor(mGb.iterator, cute.make_layout((1, K), stride=(0, 1)))
        fxs = []
        fgbs = []
        for c in cutlass.range_constexpr(chunks):
            j = tidx + c * nthr
            fx = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            fgb = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            fx.fill(0.0)
            fgb.fill(0.0)
            if j < nvec:
                cute.autovec_copy(cute.local_tile(mX, (1, 4), (row, j)), fx)
                cute.autovec_copy(cute.local_tile(gb, (1, 4), (0, j)), fgb)
            fxs.append(fx)
            fgbs.append(fgb)
        if const_expr(pro == 1):
            ss = Float32(0.0)
            for c in cutlass.range_constexpr(chunks):
                x = fxs[c].load()
                ss = ss + (x * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            ss = self._block_sum(ss, red1, warp, lane, nw)
            r2 = cute.math.rsqrt(ss * inv_k + eps, fastmath=True)
            for c in cutlass.range_constexpr(chunks):
                j = tidx + c * nthr
                fo = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                fo.store(fxs[c].load() * r2 * fgbs[c].load())
                if not live:
                    fo.fill(0.0)
                if j < nvec:
                    cute.autovec_copy(fo, cute.local_tile(mAo, (1, 4), (row, j)))
        else:
            ga = cute.make_tensor(mGa.iterator, cute.make_layout((1, K), stride=(0, 1)))
            fys = []
            fgas = []
            ss = Float32(0.0)
            for c in cutlass.range_constexpr(chunks):
                j = tidx + c * nthr
                fy = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                fga = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                fy.fill(0.0)
                fga.fill(0.0)
                if j < nvec:
                    cute.autovec_copy(cute.local_tile(mYb, (1, 4), (row, j)), fy)
                    cute.autovec_copy(cute.local_tile(ga, (1, 4), (0, j)), fga)
                y = fy.load()
                ss = ss + (y * y).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                fys.append(fy)
                fgas.append(fga)
            ss = self._block_sum(ss, red1, warp, lane, nw)
            r1 = cute.math.rsqrt(ss * inv_k + eps, fastmath=True)
            fvs = []
            ss2 = Float32(0.0)
            for c in cutlass.range_constexpr(chunks):
                v = fxs[c].load() + fys[c].load() * r1 * fgas[c].load()
                if const_expr(pro == 3):
                    v = v * sc
                fv = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                fv.store(v)
                ss2 = ss2 + (v * v).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                fvs.append(fv)
            ss2 = self._block_sum(ss2, red2, warp, lane, nw)
            r2 = cute.math.rsqrt(ss2 * inv_k + eps, fastmath=True)
            for c in cutlass.range_constexpr(chunks):
                j = tidx + c * nthr
                fv = fvs[c]
                fo = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                fo.store(fv.load() * r2 * fgbs[c].load())
                if not live:
                    fv.fill(0.0)
                    fo.fill(0.0)
                if j < nvec:
                    cute.autovec_copy(fv, cute.local_tile(mV, (1, 4), (row, j)))
                    cute.autovec_copy(fo, cute.local_tile(mAo, (1, 4), (row, j)))


_CACHE = {}


def _f2(dtype, div):
    """Fake row-major 2-D tensor (rows, cols) with cols % div == 0, 16-B aligned rows."""
    return make_fake_tensor(
        dtype,
        (cute.sym_int(), cute.sym_int(divisibility=div)),
        stride=(cute.sym_int64(divisibility=div), 1),
        assumed_align=16,
    )


def _f1(dtype, div):
    return make_fake_tensor(dtype, (cute.sym_int(divisibility=div),), stride=(1,), assumed_align=16)


def _f3(dtype, div):
    return make_fake_tensor(
        dtype,
        (cute.sym_int(), cute.sym_int(), cute.sym_int(divisibility=div)),
        stride=(cute.sym_int64(divisibility=div), cute.sym_int64(divisibility=div), 1),
        assumed_align=16,
    )


def _compile(key, obj, *args):
    fn = _CACHE.get(key)
    if fn is None:
        fn = cute.compile(
            obj, *args, make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi"
        )
        _CACHE[key] = fn
    return fn


def _fk(dtype, k, div):
    """Fake row-major 2-D operand (rows, k): k static (k > 0) for the o_dv kernels, whose K / K2 segment and zero-fill tests then fold to constants; dynamic (k = 0, cols % div == 0) elsewhere."""
    if k:
        return make_fake_tensor(dtype, (cute.sym_int(), k), stride=(k, 1), assumed_align=16)
    return _f2(dtype, div)


def _gemm(phase, scatter, save, has_a2, cfg, k, k2, ktail=False, p2=0, kres=0):
    if not has_a2:
        k = k2 = 0
    nsplit = cfg[5]
    fused = nsplit == 1

    def fr():
        return make_fake_tensor(Float32, (cute.sym_int(), kres), stride=(kres, 1), assumed_align=16)

    def fv():
        return make_fake_tensor(Float32, (kres,), stride=(1,), assumed_align=16)

    return _compile(
        ("gemm", phase, scatter, save, has_a2, cfg, k, k2, ktail, p2, kres),
        _Gemm(phase, scatter, save, has_a2, *cfg, ktail=ktail, p2=p2, kres=kres),
        None if p2 else _fk(Float32, k, 32),
        _fk(BFloat16, k, 32),
        _fk(Float32, k2, 32) if has_a2 else None,
        _fk(BFloat16, k2, 32) if has_a2 else None,
        _f2(Float32, 64) if fused else None,
        _f2(Float32, 64) if (fused and save) else None,
        _f1(Float32, 4) if (fused and phase == PH_QKV) else None,
        _f1(Float32, 4) if (fused and phase == PH_QKV) else None,
        None if fused else _f3(Float32, 128),
        Int32(0),
        Float32(0.0),
        fr() if p2 else None,
        fr() if p2 >= 2 else None,
        fv() if p2 >= 2 else None,
        fv() if p2 else None,
        make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4) if p2 == 3 else None,
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,), assumed_align=4) if p2 else None,
        fr() if p2 >= 2 else None,
        Float32(0.0),
    )


def _gemm_wp(phase, scatter, save, has_a2, wm, wn, stages, wt, k, k2):
    if not has_a2:
        k = k2 = 0
    return _compile(
        ("gemm_wp", phase, scatter, save, has_a2, wm, wn, stages, wt, k, k2),
        _GemmWP(phase, scatter, save, has_a2, wm, wn, stages, wt),
        _fk(Float32, k, 32),
        _fk(BFloat16, k, 32),
        _fk(Float32, k2, 32) if has_a2 else None,
        _fk(BFloat16, k2, 32) if has_a2 else None,
        _f2(Float32, 64),
        _f2(Float32, 64) if save else None,
        _f1(Float32, 4) if phase == PH_QKV else None,
        _f1(Float32, 4) if phase == PH_QKV else None,
        Int32(0),
        Float32(0.0),
    )


def _reduce(phase, scatter, save, bm, bn, nsplit):
    return _compile(
        ("reduce", phase, scatter, save, bm, bn, nsplit),
        _Reduce(phase, scatter, save, bm, bn, nsplit),
        _f3(Float32, 128),
        _f2(Float32, 64),
        _f2(Float32, 64) if save else None,
        _f1(Float32, 4) if phase == PH_QKV else None,
        _f1(Float32, 4) if phase == PH_QKV else None,
        Int32(0),
        Float32(0.0),
    )


def _fslots(nw, nfr):
    """Stream-K partial slots (slots, warp, float4 row, lane, 4) in fragment order: static tile shape, dynamic slot count."""
    return make_fake_tensor(
        Float32,
        (cute.sym_int(), nw, nfr, 32, 4),
        stride=(nw * nfr * 128, nfr * 128, 128, 4, 1),
        assumed_align=16,
    )


def _gemm_sk(phase, has_a2, bm, bn, wm, wn, bk, k, k2, hs=False):
    if not has_a2:
        k = k2 = 0
    stages = 4 if bk == 32 else 3
    return _compile(
        ("gemm_sk", phase, has_a2, bm, bn, wm, wn, bk, k, k2, hs),
        _GemmSK(phase, has_a2, bm, bn, wm, wn, stages, bk, hs),
        _fk(Float32, k, 32),
        _fk(BFloat16, k, 32),
        _fk(Float32, k2, 32) if has_a2 else None,
        _fk(BFloat16, k2, 32) if has_a2 else None,
        _fslots(wm * wn, bn // wn // 8),
        Int32(0),
    )


def _fix_sk(phase, scatter, save, bm, bn, wm, wn, cmax, hs=False):
    return _compile(
        ("fix_sk", phase, scatter, save, bm, bn, wm, wn, cmax, hs),
        _FixSK(phase, scatter, save, bm, bn, wm, wn, cmax, hs),
        _fslots(wm * wn, bn // wn // 8),
        _f2(Float32, 64),
        _f2(Float32, 64) if save else None,
        _f1(Float32, 4) if phase == PH_QKV else None,
        _f1(Float32, 4) if phase == PH_QKV else None,
        Int32(0),
        Float32(0.0),
        Int32(0),
        Int32(0),
    )


def _rows(pro, k):
    def fr():
        return make_fake_tensor(Float32, (cute.sym_int(), k), stride=(k, 1), assumed_align=16)

    def fv():
        return make_fake_tensor(Float32, (k,), stride=(1,), assumed_align=16)

    return _compile(
        ("rows", pro, k),
        _Rows(pro, k),
        Float32(0.0),
        fr(),
        fr() if pro >= 2 else None,
        fv() if pro >= 2 else None,
        fv(),
        make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4) if pro == 3 else None,
        make_fake_tensor(Int32, (cute.sym_int(),), stride=(1,), assumed_align=4),
        fr() if pro >= 2 else None,
        fr(),
    )


NUM_SM = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _cfg(m, n, k, has_a2, k2):
    """(bm, bn, wm, wn, stages, nsplit, bk, kgroups) per shape class."""
    big_tiles = -(-m // 128) * (n // 128)
    if big_tiles >= NUM_SM:
        return (128, 128, 4, 2, 4, 1, 32, 1)
    tiles = -(-m // 64) * (n // 128)
    if has_a2:
        kt = (k + k2) // 32
        ns = max(1, min(NUM_SM // tiles, kt // 2, 16))
        return (64, 128, 4, 1, 4, ns, 32, 1)
    kt = k // 64
    ns = max(1, min(NUM_SM // tiles, kt // 2, 16))
    return (64, 128, 4, 1, 4, ns, 64, 2)


_CMAX = {}


def _sk_cmax(nt, kt, g):
    """Most stream-K contributors of any tile: CTAs c_lo(t) .. c_hi(t) cover the units t kt .. (t + 1) kt - 1."""
    key = (nt, kt, g)
    if key not in _CMAX:
        u = nt * kt
        _CMAX[key] = max(
            (g * ((t + 1) * kt) + u - 1) // u - (g * (t * kt + 1) + u - 1) // u + 1
            for t in range(nt)
        )
    return _CMAX[key]


SK_MAX_M = 1024
SK_WM, SK_WN = 4, 1
SK_MIN_UNITS = 6
SK_WAVE_EFF = 0.96
SK_64K_UNITS = 8
SK_DOWN_SMALL_UNITS = 10
SK_HALF_WORK = 10
SK_HALF_WORK_GU = 8


_KG_CFGS = (
    (16, 64, 1, 1, 3, 1, 256, 8),
    (32, 64, 2, 1, 4, 1, 128, 4),
    (64, 64, 4, 1, 4, 1, 64, 2),
    (16, 128, 1, 2, 3, 1, 128, 4),
    (32, 128, 2, 2, 4, 1, 64, 2),
    (64, 64, 4, 1, 3, 1, 128, 2),
    (32, 128, 2, 2, 3, 1, 128, 2),
    (32, 48, 2, 1, 4, 1, 128, 4),
    (32, 80, 2, 1, 3, 1, 128, 4),
    (32, 96, 2, 1, 3, 1, 128, 4),
    (64, 48, 4, 1, 3, 1, 128, 2),
    (64, 80, 4, 1, 3, 1, 128, 2),
    (64, 96, 4, 1, 4, 1, 64, 2),
)
_WP_CFGS = ((1, 1, 64), (2, 1, 64), (4, 1, 64), (1, 2, 64), (2, 2, 64), (1, 1, 32))
_KG_MODEL = (
    (8.0, 0.50),
    (10.3, 0.73),
    (9.5, 0.70),
    (6.5, 0.59),
    (8.1, 0.70),
    (9.5, 0.73),
    (8.1, 0.73),
    (10.3, 0.71),
    (9.0, 0.73),
    (9.0, 0.73),
    (9.5, 0.70),
    (9.0, 0.72),
    (9.0, 0.72),
)
_WP_MODEL = ((7.2, 0.55), (6.6, 0.56), (7.0, 0.54), (7.2, 0.60), (7.0, 0.50), (7.2, 0.50))
SPLIT_FIXED, SPLIT_EFF, STREAM_EFF = 14.9, 0.727, 0.6
P2_SAVE = 3.0
SMEM_FUSED = 160 * 1024
_NO_P2 = (None, None, None, None, None, None, None, 0.0)
CLK = 1065.0


def _direct_cfg(phase, m, n, k, k2, fuse_p2=0):
    """The fastest direct (one-launch, no split workspace, no fix-up) schedule by the latency model: ('kg', cfg) or ('wp', (wm, wn)); None when one wave cannot cover the grid or the split / stream-K route is predicted faster."""

    def cyc(bm, bn):
        return bm * bn * (k + k2) * 3 / 2048 * 2

    head = phase in (PH_QKV, PH_GU)
    best = None
    for c, (fix, eff) in zip(_KG_CFGS, _KG_MODEL):
        bm, bn = c[0], c[1]
        flex = bn & (bn - 1) != 0
        if -(-m // bm) * -(-n // bn) > NUM_SM or (phase == PH_QKV and bn != 128):
            continue
        if phase == PH_GU and (bn != 128 and not flex or flex and (k % c[6] or bm != 64)):
            continue
        if flex and phase == PH_DOWN and (bm > 32 or k > 4096):
            continue
        if c[6] // c[7] == 64 and k2 and not flex:
            continue
        t = fix + cyc(bm, bn) / (CLK * eff)
        if best is None or t < best[0]:
            best = (t, ("kg", c))
    for (wm, wn, wt), (fix, eff) in zip(_WP_CFGS, _WP_MODEL):
        bm, bn = 16 * wm, wt * wn
        if (head and bn != 128) or -(-m // bm) * (n // bn) > NUM_SM:
            continue
        t = fix + cyc(bm, bn) / (CLK * eff)
        if best is None or t < best[0]:
            best = (t, ("wp", (wm, wn, wt)))
    split = SPLIT_FIXED + cyc(m, n) / (NUM_SM * CLK * (STREAM_EFF if head else SPLIT_EFF))
    if fuse_p2 and head:
        alt = split if best is None else min(split, best[0])
        for c, (fix, eff) in zip(_KG_CFGS, _KG_MODEL):
            bm, bn, bk = c[0], c[1], c[6]
            if (
                bm > (32 if fuse_p2 == 1 else 16)
                or bn != 128
                or k > 768
                or -(-m // bm) * (n // bn) > NUM_SM
                or k % bk != 0
            ):
                continue
            stages = [s for s in (4, 3) if bm * k * 4 + s * bn * bk * 2 <= SMEM_FUSED]
            if not stages:
                continue
            t = fix + cyc(bm, bn) / (CLK * eff) - P2_SAVE
            if t < alt:
                alt = t
                best = (t, ("p2", c[:4] + (stages[0],) + c[5:]))
        if best is not None and best[1][0] == "p2":
            return best[1]
    if best is None or best[0] > split:
        return None
    return best[1]


def _launch(phase, scatter, save, a, w, a2, w2, y, ys, g_q, g_k, hq, eps, sk_first=False):
    m, k = a.shape
    n = w.shape[0]
    k2 = a2.shape[1] if a2 is not None else 0
    route = None if sk_first else _direct_cfg(phase, m, n, k, k2)
    if route is not None:
        kind, c = route
        if kind == "wp":
            _gemm_wp(phase, scatter, save, a2 is not None, c[0], c[1], 3, c[2], k, k2)(
                a, w, a2, w2, y, ys, g_q, g_k, hq, eps
            )
        else:
            _gemm(phase, scatter, save, a2 is not None, c, k, k2, k % c[6] != 0 or k2 % c[6] != 0)(
                a, w, a2, w2, y, ys, g_q, g_k, None, hq, eps, *_NO_P2
            )
        return
    big = -(-m // 128) * (n // 128)
    if (
        not sk_first
        and phase == PH_GU
        and big < NUM_SM
        and big * 100 >= 85 * NUM_SM
        and k2 == 0
        and k % 64 == 0
    ):
        c = (128, 128, 4, 2, 3, 1, 64, 1)
        _gemm(phase, scatter, save, False, c, k, 0)(
            a, w, None, None, y, ys, g_q, g_k, None, hq, eps, *_NO_P2
        )
        return
    tiles = -(-m // 64) * (n // 128)
    kt = (k + k2) // 32
    u = tiles * kt
    use_stream = not (
        (phase == PH_DOWN and m == 128 and n >= 1024 and n <= 1280)
        or (phase == PH_GU and m == 128 and n <= 6144)
    )
    ragged = big >= 2 * NUM_SM and big / (-(-big // NUM_SM) * NUM_SM) < SK_WAVE_EFF
    if phase == PH_DOWN and m < 128 and u < SK_DOWN_SMALL_UNITS * 2 * NUM_SM:
        use_stream = False
    if phase == PH_QKV and scatter and tiles >= 80 and tiles <= NUM_SM and k <= 1024:
        use_stream = False
    if m <= 64 and tiles <= NUM_SM and phase == PH_GU:
        use_stream = False
    if sk_first or (
        use_stream
        and m <= SK_MAX_M
        and (big < 2 * NUM_SM or ragged)
        and u >= SK_MIN_UNITS * 2 * NUM_SM
    ):
        if m < 128 or (
            a2 is None
            and m * n * k
            <= (SK_HALF_WORK_GU if phase == PH_GU else SK_HALF_WORK) * 128 * 128 * 64 * NUM_SM
        ):
            sk_bm, sk_bn, sk_wm, sk_wn = 64, 128, 4, 2
        else:
            sk_bm, sk_bn, sk_wm, sk_wn = 128, 128, 8, 1
        sk_bk = 32
        if a2 is None and (
            sk_bm == 64 or -(-m // sk_bm) * (n // sk_bn) * (k // 64) >= SK_64K_UNITS * NUM_SM
        ):
            sk_bk = 64
        kt = (k + k2) // sk_bk
        sk_u = -(-m // sk_bm) * (n // sk_bn) * kt
        nt = sk_u // kt
        _chk(sk_u * NUM_SM < LIM, "stream-K unit space over 2^31")
        hs = sk_bm == 64 and sk_bk == 64 and sk_u >= NUM_SM
        cmax = _sk_cmax(nt, 2 * kt if hs else kt, NUM_SM)
        _chk(nt * cmax * sk_bm * sk_bn <= LIM, "stream-K workspace over 2^31 elements")
        p = torch.empty(
            (nt * cmax, sk_wm * sk_wn, sk_bn // sk_wn // 8, 32, 4),
            dtype=torch.float32,
            device=a.device,
        )
        _gemm_sk(phase, a2 is not None, sk_bm, sk_bn, sk_wm, sk_wn, sk_bk, k, k2, hs)(
            a, w, a2, w2, p, cmax
        )
        _fix_sk(phase, scatter, save, sk_bm, sk_bn, sk_wm, sk_wn, cmax, hs)(
            p, y, ys, g_q, g_k, hq, eps, kt, n
        )
        return
    cfg = _cfg(m, n, k, a2 is not None, k2)
    nsplit = cfg[5]
    if nsplit == 1:
        _gemm(phase, scatter, save, a2 is not None, cfg, k, k2)(
            a, w, a2, w2, y, ys, g_q, g_k, None, hq, eps, *_NO_P2
        )
        return
    _chk(nsplit * m * n <= LIM, "split-K workspace over 2^31 elements")
    p = torch.empty((nsplit, m, n), dtype=torch.float32, device=a.device)
    _gemm(phase, scatter, save, a2 is not None, cfg, k, k2)(
        a, w, a2, w2, None, None, None, None, p, hq, eps, *_NO_P2
    )
    _reduce(phase, scatter, save, 16 if phase == PH_GU else 8, 128, nsplit)(
        p, y, ys, g_q, g_k, hq, eps
    )


def _chk(cond, msg):
    if not cond:
        raise ValueError(msg)


def _chk_t(t, dtype, shape, name):
    _chk(
        t is not None and t.dtype == dtype and tuple(t.shape) == tuple(shape),
        f"{name}: expected {dtype} {tuple(shape)}, got "
        f"{None if t is None else (t.dtype, tuple(t.shape))}",
    )
    _chk(t.is_cuda and t.is_contiguous(), f"{name}: must be a contiguous CUDA tensor")


def _check_common(m, k, n):
    _chk(
        16 <= m <= 131072 and m % 16 == 0,
        f"M {m} outside the scope (a multiple of 16 in [16, 131072])",
    )
    _chk(64 <= k <= 16384 and k % 64 == 0, f"K {k} outside the scope (a multiple of 64 <= 16384)")
    _chk(
        128 <= n <= 32768 and n % 128 == 0, f"N {n} outside the scope (a multiple of 128 <= 32768)"
    )


def _launch_p2(phase, scatter, save, p2, m, k, dev, w, y, ys, g_q, g_k, hq, eps):
    """PRO >= 1: the P2 prologue fused into a direct k-group tile when the latency model prefers it, else the rows kernel (fp32 A workspace) followed by the GEMM route of the shape."""
    _p2_check(p2, m, k)
    pro, eps2, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    pro = int(pro)
    sk_first = phase == PH_QKV and k >= 1024 and m <= 128
    route = _direct_cfg(phase, m, w.shape[0], k, 0, fuse_p2=int(p2[0]))
    if route is not None and route[0] == "p2" and not sk_first:
        _gemm(phase, scatter, save, False, route[1], k, 0, False, pro, k)(
            None,
            w,
            None,
            None,
            y,
            ys,
            g_q,
            g_k,
            None,
            hq,
            eps,
            x_res,
            y_br if pro >= 2 else None,
            g_a if pro >= 2 else None,
            g_b,
            scalar if pro == 3 else None,
            mask,
            v_out if pro >= 2 else None,
            float(eps2),
        )
        return
    a = torch.empty((m, k), dtype=torch.float32, device=dev)
    _rows(pro, k)(
        float(eps2),
        x_res,
        y_br if pro >= 2 else None,
        g_a if pro >= 2 else None,
        g_b,
        scalar if pro == 3 else None,
        mask,
        v_out if pro >= 2 else None,
        a,
    )
    _launch(phase, scatter, save, a, w, None, None, y, ys, g_q, g_k, hq, eps, sk_first)


def _p2_check(p2, m, k):
    """Scope / shape checks of the P2 inputs (ValueError before any launch)."""
    pro, eps, x_res, y_br, g_a, g_b, scalar, mask, v_out = p2
    pro = int(pro)
    _chk(pro in (1, 2, 3), f"PRO {pro} outside 1..3")
    _chk(k % 128 == 0 and k <= 4096, f"P2: K = D {k} must be a multiple of 128 <= 4096")
    _chk_t(x_res, torch.float32, (m, k), "x_res")
    _chk_t(g_b, torch.float32, (k,), "g_b")
    _chk_t(mask, torch.int32, (m,), "mask")
    if pro >= 2:
        _chk_t(y_br, torch.float32, (m, k), "y_br")
        _chk_t(g_a, torch.float32, (k,), "g_a")
        _chk_t(v_out, torch.float32, (m, k), "v_out")
        for t in (x_res, y_br, g_a, g_b, mask):
            _chk(v_out.data_ptr() != t.data_ptr(), "v_out must not alias an input")
    if pro == 3:
        _chk(
            scalar is not None and scalar.numel() == 1 and scalar.dtype == torch.float32,
            "PRO 3: scalar must be one fp32 element",
        )
    _chk(m * k <= LIM, "M * K over 2^31 elements")


def _rows_of(x, p2):
    if p2 is not None:
        return p2[2].shape[0], p2[2].shape[1], p2[2].device
    return x.shape[0], x.shape[1], x.device


def run_qkv_norm(x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, p2=None):
    hq = int(hq)
    m, k, dev = _rows_of(x, p2)
    n = w.shape[0]
    _check_common(m, k, n)
    _chk(4 <= hq <= 32 and hq % 4 == 0, f"hq {hq} outside the scope")
    qd = hq * DH
    gwid = n - 3 * qd
    _chk(gwid > 0 and gwid % 2 == 0, f"qkv_norm: N {n} != 3 HQ DH + 2 GW")
    gw = gwid // 2
    _chk(
        gw % NB == 0 and 4 <= gw // NB <= 16 and (gw // NB) % 4 == 0,
        f"qkv_norm: GW {gw} outside the scope",
    )
    _chk_t(w, torch.bfloat16, (n, k), "w")
    _chk_t(g_q, torch.float32, (DH,), "g_q")
    _chk_t(g_k, torch.float32, (DH,), "g_k")
    if scatter:
        _chk(hq <= 16, "scatter needs hq <= 16")
    ny = n + 3 * qd if scatter else n
    _chk_t(y, torch.float32, (m, ny), "y")
    _chk(m * ny <= LIM, "M * NY over 2^31 elements")
    if save is not None:
        _chk_t(save, torch.float32, (m, 2 * qd), "save")
    if p2 is not None:
        _launch_p2(
            PH_QKV,
            bool(scatter),
            save is not None,
            p2,
            m,
            k,
            dev,
            w,
            y,
            save,
            g_q,
            g_k,
            hq,
            float(eps),
        )
        return
    _chk_t(x, torch.float32, (m, k), "x")
    _chk(m * k <= LIM, "M * K over 2^31 elements")
    _launch(
        PH_QKV, bool(scatter), save is not None, x, w, None, None, y, save, g_q, g_k, hq, float(eps)
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    m, k = o.shape
    n = w_o.shape[0]
    _check_common(m, k, n)
    k2 = w_dv.shape[1]
    _chk(
        k2 % CD == 0 and 4 <= k2 // CD <= 16 and (k2 // CD) % 4 == 0,
        f"o_dv: K2 {k2} outside the scope",
    )
    _chk_t(o, torch.float32, (m, k), "o")
    _chk_t(w_o, torch.bfloat16, (n, k), "w_o")
    _chk_t(dmom, torch.float32, (m, k2), "dmom")
    _chk_t(w_dv, torch.bfloat16, (n, k2), "w_dv")
    _chk_t(y, torch.float32, (m, n), "y")
    _chk(m * k <= LIM and m * n <= LIM, "activation over 2^31 elements")
    _launch(PH_ODV, False, False, o, w_o, dmom, w_dv, y, None, None, None, 0, 0.0)


def run_gate_up(x, w, h, *, pdl=False, save=None, p2=None):
    m, k, dev = _rows_of(x, p2)
    n = w.shape[0]
    _check_common(m, k, n)
    _chk(n % 256 == 0, f"gate_up: N {n} must be a multiple of 256")
    _chk_t(w, torch.bfloat16, (n, k), "w")
    _chk_t(h, torch.float32, (m, n // 2), "h")
    if save is not None:
        _chk_t(save, torch.float32, (m, n), "save")
        _chk(m * n <= LIM, "M * NS over 2^31 elements")
    if p2 is not None:
        _launch_p2(PH_GU, False, save is not None, p2, m, k, dev, w, h, save, None, None, 0, 0.0)
        return
    _chk_t(x, torch.float32, (m, k), "x")
    _chk(m * k <= LIM, "M * K over 2^31 elements")
    _launch(PH_GU, False, save is not None, x, w, None, None, h, save, None, None, 0, 0.0)


def run_down(h, w, y, *, pdl=False):
    m, k = h.shape
    n = w.shape[0]
    _check_common(m, k, n)
    _chk_t(h, torch.float32, (m, k), "h")
    _chk_t(w, torch.bfloat16, (n, k), "w")
    _chk_t(y, torch.float32, (m, n), "y")
    _chk(m * k <= LIM and m * n <= LIM, "activation over 2^31 elements")
    _launch(PH_DOWN, False, False, h, w, None, None, y, None, None, None, 0, 0.0)
