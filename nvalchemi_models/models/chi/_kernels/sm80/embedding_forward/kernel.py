# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chi v3 FUSED_EMBEDDING embedding forward (moments -> readout -> embeddings -> x0 / xn0) in CuTe DSL for sm_80."""

import math
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64
from cutlass.cute.runtime import from_dlpack

NB = 128
TILES_MIN_N = 4096
HD = 512
KX = 8 * NB
HD2 = 2 * HD
ZMAX = 110
SPIN_ZERO = -100.0
Z_SKIP = 8.0
D2_TINY = 1e-30
ROW_THREADS = 256
KPAD = 32


def _rt(d):
    return ROW_THREADS if d % ROW_THREADS == 0 else 128


def _rt_asm(d):
    return 128 if d <= 1280 else _rt(d)


def _silu(v):
    return v * cute.rcp(
        Float32(1.0) + cute.exp2(-v * Float32(1.4426950408889634), fastmath=True), approx=True
    )


@cute.jit
def _store_split3(mT: cute.Tensor, row, col, x: Float32):
    h = x.to(BFloat16)
    r1 = x - h.to(Float32)
    m = r1.to(BFloat16)
    r2 = r1 - m.to(Float32)
    lo = r2.to(BFloat16)
    mT[row, 0, col] = h
    mT[row, 1, col] = m
    mT[row, 2, col] = lo


@cute.jit
def _exp_gauss64(a: Float64):
    tm = a * Float64(1.4426950408889634) + Float64(6755399441055744.0)
    kf = tm - Float64(6755399441055744.0)
    r = a - kf * Float64(0.6931471805599453)
    r = r - kf * Float64(2.3190468138462996e-17)
    coeff = (
        0.9999999999997623,
        0.9999999999806229,
        0.5000000000618229,
        0.16666666885447928,
        0.04166666422004523,
        0.008333267031838176,
        0.0013889178645112186,
        0.00019915422067676104,
        2.4727215914715237e-05,
    )
    p = Float64(coeff[8])
    for j in cutlass.range_constexpr(7, -1, -1):
        p = p * r + Float64(coeff[j])
    ki = tm.bitcast(Int64) - Int64(0x4338000000000000)
    sc = ((ki + Int64(1023)) << Int64(52)).bitcast(Float64)
    return p * sc


@cute.jit
def _exp64(a: Float64):
    res = Float64(0.0)
    if a > Float64(-708.0):
        res = _exp_gauss64(a)
    return res


@cute.jit
def _log64(x: Float64):
    y0 = Float64(cute.math.log(Float32(x), fastmath=True))
    return y0 + (x * _exp_gauss64(-y0) - Float64(1.0))


@cute.jit
def _envelope64_fast(x: Float64, a: Float64, b: Float64):
    res = Float64(0.0)
    if x < Float64(1.0):
        xm = x
        if xm < Float64(1e-30):
            xm = Float64(1e-30)
        t = Float64(1.0) - _exp64(a * _log64(xm))
        if t > Float64(0.0):
            res = _exp64(b * _log64(t))
    return res


@cute.jit
def _log1p64_fast(x: Float64):
    u = Float64(1.0) + x
    dl = x - (u - Float64(1.0))
    return _log64(u) + dl * Float64(cute.arch.rcp_approx(Float32(u)))


@cute.kernel
def _k_moments(
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mGm: cute.Tensor,
    mKcwt: cute.Tensor,
    mKiw: cute.Tensor,
    mKinv: cute.Tensor,
    mEnv: cute.Tensor,
    mKpos: cute.Tensor,
    mKlen: cute.Tensor,
    mKq: cute.Tensor,
    mX: cute.Tensor,
    mOcc: cute.Tensor,
    mZ: cute.Tensor,
    mCharge: cute.Tensor,
    mSpin: cute.Tensor,
    mDsid: cute.Tensor,
    mRowF: cute.Tensor,
    mRowI: cute.Tensor,
    far: Float32,
    hp: Int32,
    npack: Int32,
    cap: Int32,
    nrows: Int32,
    mpad: Int32,
    MQ: cutlass.Constexpr,
    GMAJ: cutlass.Constexpr,
    WIDE: cutlass.Constexpr = False,
    mTrp: cute.Tensor = None,
    mTcl: cute.Tensor = None,
    TILES: cutlass.Constexpr = False,
):
    MT = MQ * NB
    NW = MT // 32
    tid, _, _ = cute.arch.thread_idx()
    g, rin, pk = cute.arch.block_idx()
    if cutlass.const_expr(GMAJ):
        rin, g, pk = cute.arch.block_idx()
    base = pk * npack
    row = base + rin
    lane = tid % 32
    warp = tid // 32
    smem = utils.SmemAllocator()
    sD = smem.allocate_tensor(Float64, cute.make_layout(MT), 16)
    sE = smem.allocate_tensor(Float64, cute.make_layout(MT), 16)
    sX = smem.allocate_tensor(Float64, cute.make_layout(MT), 16)
    sY = smem.allocate_tensor(Float64, cute.make_layout(MT), 16)
    sZ = smem.allocate_tensor(Float64, cute.make_layout(MT), 16)
    sD32 = smem.allocate_tensor(Float32, cute.make_layout(MT), 16)
    sR = smem.allocate_tensor(Float64, cute.make_layout((4, MT), stride=(MT, 1)), 16)
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(NW), 16)
    live_row = row < nrows
    gm = Float32(0.0)
    am = Int32(0)
    sid_i = Int32(-1)
    pix32 = Float32(0.0)
    piy32 = Float32(0.0)
    piz32 = Float32(0.0)
    if live_row:
        gm = mGm[row, g]
        am = mAm[row]
        sid_i = mSid[row]
        if g == 1:
            pix32 = mPos[row, 0]
            piy32 = mPos[row, 1]
            piz32 = mPos[row, 2]
    lg = mKlen[g]
    cm = mKcwt[g, 0, tid]
    wm = mKcwt[g, 1, tid]
    iw64 = mKiw[g, tid]
    ecut = mEnv[g, 0]
    iecut = mEnv[g, 1]
    ealp = mEnv[g, 2]
    ebet = mEnv[g, 3]
    kinv = Int32(0)
    kpos = Int32(0)
    if tid < NB:
        kinv = mKinv[g, tid]
        kpos = mKpos[g, tid]
    lst = g == 0
    if cutlass.const_expr(WIDE):
        lst = g >= 0
    nlen = npack
    if lst:
        nlen = cap
    kq = mKq[g, tid]
    csr_n = Int32(0)
    csr_base = Int32(0)
    cb = Int32(0)
    if cutlass.const_expr(TILES):
        if g == 1:
            if live_row:
                nt_ = (npack + 127) // 128
                lo_ = mTrp[pk * (nt_ + 1) + rin // 128]
                hi_ = mTrp[pk * (nt_ + 1) + rin // 128 + 1]
                if hi_ > lo_:
                    csr_n = hi_ - lo_
                    csr_base = pk * nt_ * nt_ + lo_
                    cb = mTcl[csr_base] * 128
    v0 = Float32(0.0)
    v1 = Float32(0.0)
    v2 = Float32(0.0)
    v3 = Float32(0.0)
    sj = Int32(-2)
    aj = Int32(0)
    if live_row:
        if cb + tid < nlen:
            if lst:
                v0 = mDist[row, tid]
                v1 = mDisp[row, 3 * tid]
                v2 = mDisp[row, 3 * tid + 1]
                v3 = mDisp[row, 3 * tid + 2]
            else:
                sj = mSid[base + cb + tid]
                aj = mAm[base + cb + tid]
                v1 = mPos[base + cb + tid, 0]
                v2 = mPos[base + cb + tid, 1]
                v3 = mPos[base + cb + tid, 2]
    rcq = Float32(0.0)
    rsq = Float32(0.0)
    rdi = Int32(0)
    rzi = Int32(0)
    if g == 0:
        if tid == 0:
            if live_row:
                s_ = sid_i
                if s_ < 0:
                    s_ = Int32(0)
                rcq = mCharge[s_]
                rsq = mSpin[s_]
                rdi = mDsid[s_]
                rzi = Int32(mZ[row])
    qn = kq >> 12
    qp = kq & Int32(4095)
    active = qp < qn
    cm64 = Float64(cm)
    lim0 = Float32(Z_SKIP) * wm + Float32(1e-5) * (Float32(1.0) + cute.abs(cm))
    dlim = ecut * Float64(1.0 + 1e-9)
    pix = Float64(pix32)
    piy = Float64(piy32)
    piz = Float64(piz32)
    acc_o = Float64(0.0)
    acc_x = Float64(0.0)
    acc_y = Float64(0.0)
    acc_z = Float64(0.0)
    if gm != Float32(0.0):
        nch = (nlen + MT - 1) // MT
        if cutlass.const_expr(TILES):
            if csr_n > 0:
                nch = csr_n
        for ch in range(nch):
            j = ch * MT + tid
            if cutlass.const_expr(TILES):
                if csr_n > 0:
                    j = mTcl[csr_base + ch] * 128 + tid
            if cutlass.const_expr(MQ != 1):
                if ch > 0:
                    if j < nlen:
                        if lst:
                            v0 = mDist[row, j]
                            v1 = mDisp[row, 3 * j]
                            v2 = mDisp[row, 3 * j + 1]
                            v3 = mDisp[row, 3 * j + 2]
                        else:
                            sj = mSid[base + j]
                            aj = mAm[base + j]
                            v1 = mPos[base + j, 0]
                            v2 = mPos[base + j, 1]
                            v3 = mPos[base + j, 2]
            d64 = Float64(0.0)
            rx = Float64(0.0)
            ry = Float64(0.0)
            rz = Float64(0.0)
            pred = False
            if j < nlen:
                if lst:
                    if v0 < far:
                        rx = Float64(v1)
                        ry = Float64(v2)
                        rz = Float64(v3)
                        d64 = cute.math.sqrt(rx * rx + ry * ry + rz * rz)
                        pred = d64 < dlim
                else:
                    if sj == sid_i:
                        if aj != 0:
                            if sid_i >= 0:
                                if am != 0:
                                    rx = pix - Float64(v1)
                                    ry = piy - Float64(v2)
                                    rz = piz - Float64(v3)
                                    d2 = rx * rx + ry * ry + rz * rz
                                    if d2 < Float64(D2_TINY):
                                        d2 = Float64(D2_TINY)
                                    d64 = cute.math.sqrt(d2)
                                    pred = d64 < dlim
            jn = j + MT
            if cutlass.const_expr(TILES):
                if csr_n > 0:
                    jn = Int32(0x7FFFFFFF)
                    if ch + 1 < csr_n:
                        jn = mTcl[csr_base + ch + 1] * 128 + tid
            if cutlass.const_expr(MQ == 1):
                if jn < nlen:
                    if lst:
                        v0 = mDist[row, jn]
                        v1 = mDisp[row, 3 * jn]
                        v2 = mDisp[row, 3 * jn + 1]
                        v3 = mDisp[row, 3 * jn + 2]
                    else:
                        sj = mSid[base + jn]
                        aj = mAm[base + jn]
                        v1 = mPos[base + jn, 0]
                        v2 = mPos[base + jn, 1]
                        v3 = mPos[base + jn, 2]
            bal = cute.arch.vote_ballot_sync(pred)
            ltm = Int32(0x7FFFFFFF) >> (31 - lane)
            rank = cute.arch.popc(bal & ltm)
            if lane == 0:
                sCnt[warp] = cute.arch.popc(bal)
            cute.arch.barrier()
            off = Int32(0)
            tot = Int32(0)
            for w in cutlass.range_constexpr(NW):
                cw = sCnt[w]
                if w < warp:
                    off = off + cw
                tot = tot + cw
            if pred:
                k = off + rank
                sD[k] = d64
                sX[k] = rx
                sY[k] = ry
                sZ[k] = rz
                sD32[k] = Float32(d64)
            cute.arch.barrier()
            if tid < tot:
                sE[tid] = _envelope64_fast(sD[tid] * iecut, ealp, ebet)
            cute.arch.barrier()
            if active:
                for s in range(qp, tot, qn):
                    d32 = sD32[s]
                    if cute.abs(d32 - cm) < lim0 + Float32(1e-5) * d32:
                        zz = (sD[s] - cm64) * iw64
                        if cute.abs(zz) < Float64(Z_SKIP):
                            gw = _exp_gauss64(Float64(-0.5) * zz * zz)
                            wt = gw * sE[s]
                            acc_o = acc_o + wt
                            acc_x = acc_x + wt * sX[s]
                            acc_y = acc_y + wt * sY[s]
                            acc_z = acc_z + wt * sZ[s]
            cute.arch.barrier()
    lgx = lg
    if row >= mpad:
        lgx = Int32(0)
    if gm == Float32(0.0):
        if tid < lgx:
            col = g * HD + tid
            _store_split3(mX, row, col, Float32(0.0))
            _store_split3(mX, row, col + lg, Float32(0.0))
            _store_split3(mX, row, col + 2 * lg, Float32(0.0))
            _store_split3(mX, row, col + 3 * lg, Float32(0.0))
        if live_row:
            if tid < NB:
                mOcc[row, g * NB + tid] = Float32(0.0)
    else:
        if qn > 1:
            if qp > 0:
                sR[0, tid] = acc_o
                sR[1, tid] = acc_x
                sR[2, tid] = acc_y
                sR[3, tid] = acc_z
            cute.arch.barrier()
        if tid < lgx:
            to = acc_o
            tx = acc_x
            ty = acc_y
            tz = acc_z
            for qq in range(1, qn):
                to = to + sR[0, qq * lg + tid]
                tx = tx + sR[1, qq * lg + tid]
                ty = ty + sR[2, qq * lg + tid]
                tz = tz + sR[3, qq * lg + tid]
            lo = to
            if lo < Float64(0.0):
                lo = Float64(0.0)
            col = g * HD + tid
            l1p = Float32(_log1p64_fast(lo))
            _store_split3(mX, row, col, l1p)
            _store_split3(mX, row, col + lg, Float32(-tx))
            _store_split3(mX, row, col + 2 * lg, Float32(-ty))
            _store_split3(mX, row, col + 3 * lg, Float32(-tz))
            if live_row:
                ov = Float32(0.0)
                if hp != 0:
                    ov = Float32(to)
                mOcc[row, g * NB + kinv] = ov
        if tid < NB:
            if kpos < 0:
                if live_row:
                    mOcc[row, g * NB + tid] = Float32(0.0)
    npad = ((4 * lg + KPAD - 1) // KPAD) * KPAD - 4 * lg
    if row >= mpad:
        npad = Int32(0)
    if tid < npad:
        _store_split3(mX, row, g * HD + 4 * lg + tid, Float32(0.0))
    if g == 0:
        if tid == 0:
            if live_row:
                af = Float32(0.0)
                if am != 0:
                    af = Float32(1.0)
                c_ = rcq * af
                sp_ = rsq * af
                if sp_ == Float32(0.0):
                    sp_ = Float32(SPIN_ZERO)
                mRowF[row, 0] = c_
                mRowF[row, 1] = sp_
                mRowI[row, 0] = rdi
                mRowI[row, 1] = rzi


GRID_Y_MAX = 65535


def _moments_gmaj(mq, mp, n, num_sms):
    """Launch layout of the moments kernel: the default grid is (2, n, packs) with the row-in-pack index in grid.y, which CUDA caps at 65535, so a pack of n >= 65536 rows was CUDA_ERROR_INVALID_VALUE on the A100; GMAJ puts that index in grid.x (the kernel body indexes both layouts)."""
    return (mq == 3 and 2 * mp > 2 * num_sms) or n > GRID_Y_MAX


@cute.jit
def moments_launch(
    mDisp,
    mDist,
    mPos,
    mAm,
    mSid,
    mGm,
    mKcwt,
    mKiw,
    mKinv,
    mEnv,
    mKpos,
    mKlen,
    mKq,
    mX,
    mOcc,
    mZ,
    mCharge,
    mSpin,
    mDsid,
    mRowF,
    mRowI,
    far: Float32,
    hp: Int32,
    npack: Int32,
    cap: Int32,
    nrows: Int32,
    mpad: Int32,
    npk: Int32,
    MQ: cutlass.Constexpr,
    MINB: cutlass.Constexpr,
    GMAJ: cutlass.Constexpr,
    WIDE: cutlass.Constexpr,
    mTrp,
    mTcl,
    TILES: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    k = _k_moments(
        mDisp,
        mDist,
        mPos,
        mAm,
        mSid,
        mGm,
        mKcwt,
        mKiw,
        mKinv,
        mEnv,
        mKpos,
        mKlen,
        mKq,
        mX,
        mOcc,
        mZ,
        mCharge,
        mSpin,
        mDsid,
        mRowF,
        mRowI,
        far,
        hp,
        npack,
        cap,
        nrows,
        mpad,
        MQ,
        GMAJ,
        WIDE,
        mTrp,
        mTcl,
        TILES,
    )
    grid = [npack, 2, npk] if GMAJ else [2, npack, npk]
    if cutlass.const_expr(MINB > 0):
        k.launch(grid=grid, block=[MQ * NB, 1, 1], min_blocks_per_mp=MINB, stream=stream)
    else:
        k.launch(grid=grid, block=[MQ * NB, 1, 1], stream=stream)


class SixTermGemm:
    """C[s] = A[:, ks] @ B[:, ks]^T for the K-slice ks of split s."""

    def __init__(self, n, k, bm, bn, bk=32, stages=3, wm=2, wn=2, copy_threads=None):
        self.N, self.K = n, k
        self.bM, self.bN, self.bK = bm, bn, bk
        self.cta_tiler = (bm, bn, bk)
        self.stages = stages
        self.wm, self.wn = wm, wn
        self.threads = wm * wn * 32
        self.copy_threads = self.threads if copy_threads is None else copy_threads
        self.promote_tiles = max(1, 64 // bk)

    def _smem_layout(self, rows):
        major = min(self.bK, 64)
        swz_bits = min(int(math.log2(major * 16 // 128)), 3)
        swz = cute.make_swizzle(swz_bits, 4, 3)
        atom = cute.make_layout((8, major), stride=(major, 1))
        layout = cute.tile_to_shape(atom, (rows, self.bK, self.stages), (0, 1, 2))
        return layout, swz

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mGm: cute.Tensor,
        mAm: cute.Tensor,
        mKt: cute.Tensor,
        mBias: cute.Tensor,
        mOut: cute.Tensor,
        mPre: cute.Tensor,
        mStat: cute.Tensor,
        nrows: Int32,
        kt_per: Int32,
        nsplit: Int32,
        hp: Int32,
        KSKIP: cutlass.Constexpr,
        LIVE: cutlass.Constexpr,
        MINB: cutlass.Constexpr,
        ALT: cutlass.Constexpr,
        EPI: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        sA_layout, sA_swz = self._smem_layout(self.bM)
        sB_layout, sB_swz = self._smem_layout(self.bN)
        atom_async = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        tpr = self.bK // 8
        thr_layout = cute.make_layout((self.copy_threads // tpr, tpr), stride=(tpr, 1))
        val_layout = cute.make_layout((1, 8))
        tiled_copy = cute.make_tiled_copy_tv(atom_async, thr_layout, val_layout)
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        perm = (self.wm * 16, self.wn * 16, 16)
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((self.wm, self.wn, 1)), permutation_mnk=perm
        )
        mA = cute.make_tensor(
            mA.iterator, cute.make_layout((mA.shape[0], 3, self.K), stride=(3 * self.K, self.K, 1))
        )
        mB = cute.make_tensor(
            mB.iterator, cute.make_layout((self.N, 3, self.K), stride=(3 * self.K, self.K, 1))
        )
        mC = cute.make_tensor(
            mC.iterator,
            cute.make_layout(
                (mC.shape[0], mA.shape[0], self.N), stride=(mA.shape[0] * self.N, self.N, 1)
            ),
        )
        gm_ = mA.shape[0] // self.bM
        gn_ = self.N // self.bN
        mOut = cute.make_tensor(
            mOut.iterator,
            cute.make_layout((mA.shape[0], 3, self.N), stride=(3 * self.N, self.N, 1)),
        )
        self.kernel(
            mA,
            mB,
            mC,
            mGm,
            mAm,
            mKt,
            mBias,
            mOut,
            mPre,
            mStat,
            nrows,
            hp,
            sA_layout,
            sA_swz,
            sB_layout,
            sB_swz,
            tiled_copy,
            tiled_mma,
            nsplit,
            KSKIP,
            LIVE,
            ALT,
            EPI,
        ).launch(
            grid=[gm_, gn_, nsplit],
            block=[self.threads, 1, 1],
            min_blocks_per_mp=MINB,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mGm: cute.Tensor,
        mAm: cute.Tensor,
        mKt: cute.Tensor,
        mBias: cute.Tensor,
        mOut: cute.Tensor,
        mPre: cute.Tensor,
        mStat: cute.Tensor,
        nrows: Int32,
        hp: Int32,
        sA_layout: cute.Layout,
        sA_swz: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swz: cute.Swizzle,
        tiled_copy: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        nsplit: Int32,
        KSKIP: cutlass.Constexpr,
        LIVE: cutlass.Constexpr,
        ALT: cutlass.Constexpr,
        EPI: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        tiler_coord = (bidx, bidy, None)

        @cute.struct
        class SharedStorage:
            a0: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 16]
            a1: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 16]
            a2: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 16]
            b0: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 16]
            b1: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 16]
            b2: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 16]
            flag: cute.struct.Align[cute.struct.MemRange[Int32, 32], 16]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sA = [
            st.a0.get_tensor(sA_layout, swizzle=sA_swz),
            st.a1.get_tensor(sA_layout, swizzle=sA_swz),
            st.a2.get_tensor(sA_layout, swizzle=sA_swz),
        ]
        sB = [
            st.b0.get_tensor(sB_layout, swizzle=sB_swz),
            st.b1.get_tensor(sB_layout, swizzle=sB_swz),
            st.b2.get_tensor(sB_layout, swizzle=sB_swz),
        ]

        copy_tid = tidx
        if cutlass.const_expr(self.copy_threads != self.threads):
            copy_tid = tidx % self.copy_threads
        thr_copy = tiled_copy.get_slice(copy_tid)
        tAgA = []
        tAsA = []
        tBgB = []
        tBsB = []
        for p in cutlass.range_constexpr(3):
            gA = cute.local_tile(
                mA[None, p, None], tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1)
            )
            gB = cute.local_tile(
                mB[None, p, None], tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1)
            )
            gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
            gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
            tAgA.append(thr_copy.partition_S(gA))
            tAsA.append(thr_copy.partition_D(sA[p]))
            tBgB.append(thr_copy.partition_S(gB))
            tBsB.append(thr_copy.partition_D(sB[p]))

        kt_full = Int32(self.K // self.bK)
        kt_lim = kt_full
        kt0 = kt_full
        koff = Int32(0)
        lv = False
        g1 = False
        if cutlass.const_expr(KSKIP):
            kt0 = mKt[0]
            kt1 = mKt[1]
        if cutlass.const_expr(LIVE or KSKIP):
            r = bidx * self.bM + tidx
            if tidx < self.bM:
                if r < nrows:
                    if cutlass.const_expr(LIVE):
                        lv = mAm[r] != 0
                    else:
                        lv = True
                    if cutlass.const_expr(KSKIP):
                        g1 = mGm[r, 1] != Float32(0.0)
        spec_kt = Int32(0)
        if kt_full > bidz:
            spec_kt = (kt_full - bidz + nsplit - 1) // nsplit
        for s in cutlass.range_constexpr(self.stages - 1):
            if s < spec_kt:
                kj = bidz + s * nsplit
                if tidx < self.copy_threads:
                    for p in cutlass.range_constexpr(3):
                        cute.copy(
                            tiled_copy, tAgA[p][None, None, None, kj], tAsA[p][None, None, None, s]
                        )
                        cute.copy(
                            tiled_copy, tBgB[p][None, None, None, kj], tBsB[p][None, None, None, s]
                        )
            cute.arch.cp_async_commit_group()
        if cutlass.const_expr(KSKIP):
            koff = Int32((self.K // 2) // self.bK) - kt0
            kt_lim = kt0 + kt1
        if cutlass.const_expr(LIVE or KSKIP):
            sflag = st.flag.get_tensor(cute.make_layout(32))
            anyl = cute.arch.vote_any_sync(lv)
            anyg = cute.arch.vote_any_sync(g1)
            fv = Int32(0)
            if anyl:
                fv = fv | Int32(1)
            if anyg:
                fv = fv | Int32(2)
            if tidx % 32 == 0:
                sflag[tidx // 32] = fv
            cute.arch.sync_threads()
            fl = Int32(0)
            for w in cutlass.range_constexpr(self.threads // 32):
                fl = fl | sflag[w]
            if cutlass.const_expr(KSKIP):
                if (fl & 2) == 0:
                    kt_lim = kt0
            if (fl & 1) == 0:
                kt_lim = Int32(0)
        my_kt = Int32(0)
        if kt_lim > bidz:
            my_kt = (kt_lim - bidz + nsplit - 1) // nsplit
        if cutlass.const_expr(KSKIP):
            npro = my_kt
            if npro > self.stages - 1:
                npro = Int32(self.stages - 1)
            if npro > 0:
                if bidz + (npro - 1) * nsplit >= kt0:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    for s in cutlass.range_constexpr(self.stages - 1):
                        if s < my_kt:
                            kj = bidz + s * nsplit
                            if kj >= kt0:
                                kj = kj + koff
                            if tidx < self.copy_threads:
                                for p in cutlass.range_constexpr(3):
                                    cute.copy(
                                        tiled_copy,
                                        tAgA[p][None, None, None, kj],
                                        tAsA[p][None, None, None, s],
                                    )
                                    cute.copy(
                                        tiled_copy,
                                        tBgB[p][None, None, None, kj],
                                        tBsB[p][None, None, None, s],
                                    )
                        cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(tidx)
        mCs = mC[bidz, None, None]
        gC = cute.local_tile(mCs, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None))
        tCgC = thr_mma.partition_C(gC)
        acc = tiled_mma.make_fragment_C(tCgC)
        part_a = tiled_mma.make_fragment_C(tCgC)
        part_b = tiled_mma.make_fragment_C(tCgC)
        acc.fill(0.0)
        if cutlass.const_expr(ALT):
            part_b.fill(0.0)

        atom_s2r = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        s2r_A = cute.make_tiled_copy_A(atom_s2r, tiled_mma)
        s2r_B = cute.make_tiled_copy_B(atom_s2r, tiled_mma)
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        tCrA = []
        tCrB = []
        tCsA_v = []
        tCrA_v = []
        tCsB_v = []
        tCrB_v = []
        for p in cutlass.range_constexpr(3):
            tCsA = thr_mma.partition_A(sA[p])
            tCsB = thr_mma.partition_B(sB[p])
            rA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            rB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrA.append(rA)
            tCrB.append(rB)
            tCsA_v.append(thr_s2r_A.partition_S(sA[p]))
            tCrA_v.append(thr_s2r_A.retile(rA))
            tCsB_v.append(thr_s2r_B.partition_S(sB[p]))
            tCrB_v.append(thr_s2r_B.retile(rB))

        num_k_block = cute.size(tCrA[0], mode=[2])
        smem_pipe_read = Int32(0)
        smem_pipe_write = Int32(self.stages - 1)
        prods = [(1, 1), (0, 2), (2, 0), (0, 1), (1, 0), (0, 0)]

        cute.arch.cp_async_wait_group(self.stages - 2)
        cute.arch.sync_threads()
        for p in cutlass.range_constexpr(3):
            cute.copy(s2r_A, tCsA_v[p][None, None, 0, 0], tCrA_v[p][None, None, 0])
            cute.copy(s2r_B, tCsB_v[p][None, None, 0, 0], tCrB_v[p][None, None, 0])

        for k_tile in range(my_kt):
            for k_block in cutlass.range_constexpr(num_k_block):
                if k_block == num_k_block - 1:
                    cute.arch.cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                k_next = (k_block + 1) % num_k_block
                smem_pipe_load = smem_pipe_read
                if k_block == 0:
                    nk = k_tile + self.stages - 1
                    if nk < my_kt:
                        kj = bidz + nk * nsplit
                        if kj >= kt0:
                            kj = kj + koff
                        if tidx < self.copy_threads:
                            for p in cutlass.range_constexpr(3):
                                cute.copy(
                                    tiled_copy,
                                    tAgA[p][None, None, None, kj],
                                    tAsA[p][None, None, None, smem_pipe_write],
                                )
                                cute.copy(
                                    tiled_copy,
                                    tBgB[p][None, None, None, kj],
                                    tBsB[p][None, None, None, smem_pipe_write],
                                )
                    cute.arch.cp_async_commit_group()
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == self.stages:
                        smem_pipe_read = Int32(0)
                part = part_a
                prev = part_a
                if cutlass.const_expr(ALT):
                    part = part_a if k_block % 2 == 0 else part_b
                    prev = part_b if k_block % 2 == 0 else part_a
                part.fill(0.0)
                for pr in cutlass.range_constexpr(6):
                    pa, pb = prods[pr]
                    cute.gemm(
                        tiled_mma,
                        part,
                        tCrA[pa][None, None, k_block],
                        tCrB[pb][None, None, k_block],
                        part,
                    )
                    p = pr // 2
                    if pr % 2 == 0:
                        cute.copy(
                            s2r_A,
                            tCsA_v[p][None, None, k_next, smem_pipe_load],
                            tCrA_v[p][None, None, k_next],
                        )
                    else:
                        cute.copy(
                            s2r_B,
                            tCsB_v[p][None, None, k_next, smem_pipe_load],
                            tCrB_v[p][None, None, k_next],
                        )
                if cutlass.const_expr(ALT):
                    acc.store(acc.load() + prev.load())
                else:
                    acc.store(acc.load() + part.load())

        if cutlass.const_expr(ALT):
            acc.store(acc.load() + part_b.load())
        cute.arch.cp_async_wait_group(0)
        if cutlass.const_expr(EPI == 0):
            cute.autovec_copy(acc, tCgC)
        else:
            tCcC = thr_mma.partition_C(cute.make_identity_tensor((self.bM, self.bN)))
            nel = cute.size(acc)
            row0 = bidx * self.bM
            col0 = bidy * self.bN
            sEpi = smem.allocate_tensor(
                Float32, cute.make_layout((self.bM, self.bN), stride=(self.bN + 8, 1)), 16
            )
            for i in cutlass.range_constexpr(nel):
                rr_ = tCcC[i][0]
                cc_ = tCcC[i][1]
                sEpi[rr_, cc_] = acc[i]
            TPR = self.bN // 4
            NPASS = (self.bM * TPR) // self.threads
            kp = cute.make_rmem_tensor(cute.make_layout(NPASS), Int32)
            kp.fill(0)
            if hp != 0:
                for j in cutlass.range_constexpr(NPASS):
                    save_linear = tidx + j * self.threads
                    save_row = save_linear // TPR
                    if row0 + save_row < nrows:
                        kp[j] = mAm[row0 + save_row]
            cute.arch.sync_threads()
            vf = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            af = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            hb = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            mb = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            lb = cute.make_rmem_tensor(cute.make_layout(4), BFloat16)
            for j in cutlass.range_constexpr(NPASS):
                epi_linear = tidx + j * self.threads
                epi_row = epi_linear // TPR
                c4 = (epi_linear % TPR) * 4
                grow = row0 + epi_row
                gcol = col0 + c4
                sv = cute.local_tile(sEpi[epi_row, None], (4,), (c4 // 4,))
                cute.autovec_copy(cute.make_tensor(sv.iterator.align(16), sv.layout), vf)
                for e in cutlass.range_constexpr(4):
                    af[e] = _silu(vf[e])
                if cutlass.const_expr(EPI == 2):
                    ss4 = Float32(0.0)
                    for e in cutlass.range_constexpr(4):
                        ss4 = ss4 + af[e] * af[e]
                    sEpi[epi_row, c4] = ss4
                a4 = af.load()
                h4 = a4.to(BFloat16)
                r4 = a4 - h4.to(Float32)
                m4 = r4.to(BFloat16)
                l4 = (r4 - m4.to(Float32)).to(BFloat16)
                hb.store(h4)
                mb.store(m4)
                lb.store(l4)
                for p in cutlass.range_constexpr(3):
                    gv = cute.local_tile(mOut[grow, p, None], (4,), (gcol // 4,))
                    gv = cute.make_tensor(gv.iterator.align(8), gv.layout)
                    if cutlass.const_expr(p == 0):
                        cute.autovec_copy(hb, gv)
                    elif cutlass.const_expr(p == 1):
                        cute.autovec_copy(mb, gv)
                    else:
                        cute.autovec_copy(lb, gv)
                if grow < nrows:
                    if kp[j] == 0:
                        vf.fill(0.0)
                    pv = cute.local_tile(mPre[grow, None], (4,), (gcol // 4,))
                    cute.autovec_copy(vf, cute.make_tensor(pv.iterator.align(16), pv.layout))
            if cutlass.const_expr(EPI == 2):
                cute.arch.sync_threads()
                if tidx < self.bM:
                    grow = row0 + tidx
                    if grow < nrows:
                        tot = Float64(0.0)
                        for q in cutlass.range_constexpr(self.bN // 4):
                            tot = tot + Float64(sEpi[tidx, q * 4])
                        mStat[bidy, grow] = tot

    @cute.jit
    def call_sk(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        U: Int32,
        nctas: Int32,
        MINB: cutlass.Constexpr,
        ALT: cutlass.Constexpr,
        PROMO32: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        sA_layout, sA_swz = self._smem_layout(self.bM)
        sB_layout, sB_swz = self._smem_layout(self.bN)
        atom_async = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            BFloat16,
            num_bits_per_copy=128,
        )
        tpr = self.bK // 8
        thr_layout = cute.make_layout((self.threads // tpr, tpr), stride=(tpr, 1))
        val_layout = cute.make_layout((1, 8))
        tiled_copy = cute.make_tiled_copy_tv(atom_async, thr_layout, val_layout)
        op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        perm = (self.wm * 16, self.wn * 16, 16)
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((self.wm, self.wn, 1)), permutation_mnk=perm
        )
        mA = cute.make_tensor(
            mA.iterator, cute.make_layout((mA.shape[0], 3, self.K), stride=(3 * self.K, self.K, 1))
        )
        mB = cute.make_tensor(
            mB.iterator, cute.make_layout((self.N, 3, self.K), stride=(3 * self.K, self.K, 1))
        )
        mC = cute.make_tensor(
            mC.iterator,
            cute.make_layout(
                (mC.shape[0], mA.shape[0], self.N), stride=(mA.shape[0] * self.N, self.N, 1)
            ),
        )
        self.kernel_sk(
            mA, mB, mC, U, sA_layout, sA_swz, sB_layout, sB_swz, tiled_copy, tiled_mma, ALT, PROMO32
        ).launch(
            grid=[nctas, 1, 1], block=[self.threads, 1, 1], min_blocks_per_mp=MINB, stream=stream
        )

    @cute.kernel
    def kernel_sk(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        U: Int32,
        sA_layout: cute.Layout,
        sA_swz: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_swz: cute.Swizzle,
        tiled_copy: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        ALT: cutlass.Constexpr,
        PROMO32: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        KT = self.K // self.bK
        gn_ = self.N // self.bN
        ntiles = (mA.shape[0] // self.bM) * gn_
        u0 = cta * U
        u1 = u0 + U
        if u1 > ntiles * KT:
            u1 = ntiles * KT

        @cute.struct
        class SharedStorage:
            a0: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 16]
            a1: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 16]
            a2: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)], 16]
            b0: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 16]
            b1: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 16]
            b2: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)], 16]

        smem = utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sA = [
            st.a0.get_tensor(sA_layout, swizzle=sA_swz),
            st.a1.get_tensor(sA_layout, swizzle=sA_swz),
            st.a2.get_tensor(sA_layout, swizzle=sA_swz),
        ]
        sB = [
            st.b0.get_tensor(sB_layout, swizzle=sB_swz),
            st.b1.get_tensor(sB_layout, swizzle=sB_swz),
            st.b2.get_tensor(sB_layout, swizzle=sB_swz),
        ]
        thr_copy = tiled_copy.get_slice(tidx)
        tAsA = []
        tBsB = []
        for p in cutlass.range_constexpr(3):
            tAsA.append(thr_copy.partition_D(sA[p]))
            tBsB.append(thr_copy.partition_D(sB[p]))
        thr_mma = tiled_mma.get_slice(tidx)
        atom_s2r = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        s2r_A = cute.make_tiled_copy_A(atom_s2r, tiled_mma)
        s2r_B = cute.make_tiled_copy_B(atom_s2r, tiled_mma)
        thr_s2r_A = s2r_A.get_slice(tidx)
        thr_s2r_B = s2r_B.get_slice(tidx)
        tCrA = []
        tCrB = []
        tCsA_v = []
        tCrA_v = []
        tCsB_v = []
        tCrB_v = []
        for p in cutlass.range_constexpr(3):
            tCsA = thr_mma.partition_A(sA[p])
            tCsB = thr_mma.partition_B(sB[p])
            rA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            rB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrA.append(rA)
            tCrB.append(rB)
            tCsA_v.append(thr_s2r_A.partition_S(sA[p]))
            tCrA_v.append(thr_s2r_A.retile(rA))
            tCsB_v.append(thr_s2r_B.partition_S(sB[p]))
            tCrB_v.append(thr_s2r_B.retile(rB))
        num_k_block = cute.size(tCrA[0], mode=[2])
        prods = [(1, 1), (0, 2), (2, 0), (0, 1), (1, 0), (0, 0)]
        gC0 = cute.local_tile(
            mC[0, None, None], tiler=self.cta_tiler, coord=(0, 0, None), proj=(1, 1, None)
        )
        acc = tiled_mma.make_fragment_C(thr_mma.partition_C(gC0))
        part_a = tiled_mma.make_fragment_C(thr_mma.partition_C(gC0))
        part_b = tiled_mma.make_fragment_C(thr_mma.partition_C(gC0))

        nu = u1 - u0
        if nu < 0:
            nu = Int32(0)

        for s in cutlass.range_constexpr(self.stages - 1):
            if s < nu:
                gu_l = u0 + s
                t_l = gu_l // KT
                kk_l = gu_l - t_l * KT
                tm_l = t_l // gn_
                tn_l = t_l - tm_l * gn_
                for p in cutlass.range_constexpr(3):
                    gA = cute.local_tile(
                        mA[None, p, None],
                        tiler=self.cta_tiler,
                        coord=(tm_l, tn_l, None),
                        proj=(1, None, 1),
                    )
                    gB = cute.local_tile(
                        mB[None, p, None],
                        tiler=self.cta_tiler,
                        coord=(tm_l, tn_l, None),
                        proj=(None, 1, 1),
                    )
                    gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
                    gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
                    cute.copy(
                        tiled_copy,
                        thr_copy.partition_S(gA)[None, None, None, kk_l],
                        tAsA[p][None, None, None, s],
                    )
                    cute.copy(
                        tiled_copy,
                        thr_copy.partition_S(gB)[None, None, None, kk_l],
                        tBsB[p][None, None, None, s],
                    )
            cute.arch.cp_async_commit_group()
        acc.fill(0.0)
        if cutlass.const_expr(ALT):
            part_b.fill(0.0)
        smem_pipe_read = Int32(0)
        smem_pipe_write = Int32(self.stages - 1)
        cute.arch.cp_async_wait_group(self.stages - 2)
        cute.arch.sync_threads()
        for p in cutlass.range_constexpr(3):
            cute.copy(s2r_A, tCsA_v[p][None, None, 0, 0], tCrA_v[p][None, None, 0])
            cute.copy(s2r_B, tCsB_v[p][None, None, 0, 0], tCrB_v[p][None, None, 0])
        for j in range(nu):
            for k_block in cutlass.range_constexpr(num_k_block):
                if k_block == num_k_block - 1:
                    cute.arch.cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                k_next = (k_block + 1) % num_k_block
                smem_pipe_load = smem_pipe_read
                if cutlass.const_expr(k_block != 0 and k_block != num_k_block - 1):
                    smem_pipe_load = smem_pipe_write
                if k_block == 0:
                    nj = j + self.stages - 1
                    if nj < nu:
                        gu_l = u0 + nj
                        t_l = gu_l // KT
                        kk_l = gu_l - t_l * KT
                        tm_l = t_l // gn_
                        tn_l = t_l - tm_l * gn_
                        for p in cutlass.range_constexpr(3):
                            gA = cute.local_tile(
                                mA[None, p, None],
                                tiler=self.cta_tiler,
                                coord=(tm_l, tn_l, None),
                                proj=(1, None, 1),
                            )
                            gB = cute.local_tile(
                                mB[None, p, None],
                                tiler=self.cta_tiler,
                                coord=(tm_l, tn_l, None),
                                proj=(None, 1, 1),
                            )
                            gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
                            gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
                            cute.copy(
                                tiled_copy,
                                thr_copy.partition_S(gA)[None, None, None, kk_l],
                                tAsA[p][None, None, None, smem_pipe_write],
                            )
                            cute.copy(
                                tiled_copy,
                                thr_copy.partition_S(gB)[None, None, None, kk_l],
                                tBsB[p][None, None, None, smem_pipe_write],
                            )

                    cute.arch.cp_async_commit_group()
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == self.stages:
                        smem_pipe_read = Int32(0)
                part = part_a
                prev = part_a
                if cutlass.const_expr(ALT):
                    part = part_a if k_block % 2 == 0 else part_b
                    prev = part_b if k_block % 2 == 0 else part_a
                if cutlass.const_expr(not PROMO32 or k_block % 2 == 0):
                    part.fill(0.0)
                for pr in cutlass.range_constexpr(6):
                    pa, pb = prods[pr]
                    cute.gemm(
                        tiled_mma,
                        part,
                        tCrA[pa][None, None, k_block],
                        tCrB[pb][None, None, k_block],
                        part,
                    )
                    p = pr // 2
                    if pr % 2 == 0:
                        cute.copy(
                            s2r_A,
                            tCsA_v[p][None, None, k_next, smem_pipe_load],
                            tCrA_v[p][None, None, k_next],
                        )
                    else:
                        cute.copy(
                            s2r_B,
                            tCsB_v[p][None, None, k_next, smem_pipe_load],
                            tCrB_v[p][None, None, k_next],
                        )
                if cutlass.const_expr(ALT):
                    acc.store(acc.load() + prev.load())
                else:
                    if cutlass.const_expr(not PROMO32 or k_block % 2 == 1):
                        acc.store(acc.load() + part.load())
            gu = u0 + j
            endf = Int32(0)
            if (gu + 1) % KT == 0:
                endf = Int32(1)
            if j == nu - 1:
                endf = Int32(1)
            if endf != 0:
                if cutlass.const_expr(ALT):
                    acc.store(acc.load() + part_b.load())
                    part_b.fill(0.0)
                t = gu // KT
                slot = cta - (t * KT) // U
                tile_coord = (t // gn_, t % gn_, None)
                gC = cute.local_tile(
                    mC[slot, None, None], tiler=self.cta_tiler, coord=tile_coord, proj=(1, 1, None)
                )
                cute.autovec_copy(acc, thr_mma.partition_C(gC))
                acc.fill(0.0)
        cute.arch.cp_async_wait_group(0)


@cute.jit
def _sum_parts(mP: cute.Tensor, row, n, NS: cutlass.Constexpr, SK: cutlass.Constexpr):
    v = mP[0, row, n]
    if cutlass.const_expr(SK is None):
        for s in cutlass.range_constexpr(1, NS):
            v = v + mP[s, row, n]
    else:
        su, skt, sbm, sbn, sgn = SK
        t = (row // sbm) * sgn + n // sbn
        ns = ((t + 1) * skt - 1) // su - (t * skt) // su + 1
        for s in cutlass.range_constexpr(1, NS):
            on = Int32(s < ns)
            v = v + Float32(on) * mP[s * on, row, n]
    return v


@cute.kernel
def _k_r1(
    mP: cute.Tensor,
    mB1: cute.Tensor,
    mH: cute.Tensor,
    mHpre: cute.Tensor,
    mAm: cute.Tensor,
    hp: Int32,
    nrows: Int32,
    NS: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    row, part, _ = cute.arch.block_idx()
    NIT = HD2 // (2 * ROW_THREADS)
    hv = cute.make_rmem_tensor(cute.make_layout(NIT), Float32)
    amv = Int32(0)
    if row < nrows:
        amv = mAm[row]
    for it in cutlass.range_constexpr(NIT):
        n = (it * 2 + part) * ROW_THREADS + tid
        h = mP[0, row, n]
        for s in cutlass.range_constexpr(1, NS):
            h = h + mP[s, row, n]
        hv[it] = h + mB1[n]
    for it in cutlass.range_constexpr(NIT):
        n = (it * 2 + part) * ROW_THREADS + tid
        h = hv[it]
        _store_split3(mH, row, n, _silu(h))
        if row < nrows:
            o = Float32(0.0)
            if hp != 0:
                if amv != 0:
                    o = h
            mHpre[row, n] = o


@cute.jit
def r1_launch(
    mP,
    mB1,
    mH,
    mHpre,
    mAm,
    hp: Int32,
    nrows: Int32,
    mpad: Int32,
    NS: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_r1(mP, mB1, mH, mHpre, mAm, hp, nrows, NS).launch(
        grid=[mpad, 2, 1], block=[ROW_THREADS, 1, 1], stream=stream
    )


@cute.kernel
def _k_r2(
    mP: cute.Tensor,
    mA3: cute.Tensor,
    mP2pre: cute.Tensor,
    mRr: cute.Tensor,
    mAm: cute.Tensor,
    eps: Float32,
    hp: Int32,
    nrows: Int32,
    NS: cutlass.Constexpr,
    D: cutlass.Constexpr,
    SK: cutlass.Constexpr,
):
    RT = _rt(D)
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    NPT = D // RT
    smem = utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout(RT // 32), 16)
    pv = cute.make_rmem_tensor(cute.make_layout(NPT), Float32)
    amv = Int32(0)
    if row < nrows:
        amv = mAm[row]
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        pv[it] = _sum_parts(mP, row, n, NS, SK)
    ss = Float32(0.0)
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        p = pv[it]
        a = _silu(p)
        _store_split3(mA3, row, n, a)
        ss = ss + a * a
        if row < nrows:
            o = Float32(0.0)
            if hp != 0:
                if amv != 0:
                    o = p
            mP2pre[row, n] = o
    ss = cute.arch.warp_reduction_sum(ss)
    if tid % 32 == 0:
        sred[tid // 32] = ss
    cute.arch.barrier()
    if tid == 0:
        tot = Float32(0.0)
        for w in cutlass.range_constexpr(RT // 32):
            tot = tot + sred[w]
        mRr[row] = _rms_scale(Float64(tot), eps, D)


@cute.jit
def r2_launch(
    mP,
    mA3,
    mP2pre,
    mRr,
    mAm,
    eps: Float32,
    hp: Int32,
    nrows: Int32,
    mpad: Int32,
    NS: cutlass.Constexpr,
    D: cutlass.Constexpr,
    SK: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_r2(mP, mA3, mP2pre, mRr, mAm, eps, hp, nrows, NS, D, SK).launch(
        grid=[mpad, 1, 1], block=[_rt(D), 1, 1], stream=stream
    )


@cute.jit
def _rms_scale(ss: Float64, eps: Float32, D: cutlass.Constexpr):
    xv = ss * Float64(1.0 / D) + Float64(eps)
    y = Float64(cute.math.rsqrt(Float32(xv)))
    y = y * (Float64(1.5) - Float64(0.5) * xv * y * y)
    return Float32(y)


@cute.kernel
def _k_asm(
    mP: cute.Tensor,
    mRr: cute.Tensor,
    mStat: cute.Tensor,
    mAn: cute.Tensor,
    mCsv: cute.Tensor,
    mCsq: cute.Tensor,
    mAm: cute.Tensor,
    mRowF: cute.Tensor,
    mRowI: cute.Tensor,
    mGnode: cute.Tensor,
    mGcs: cute.Tensor,
    mWds: cute.Tensor,
    mGin: cute.Tensor,
    mX0: cute.Tensor,
    mXsp: cute.Tensor,
    mXec: cute.Tensor,
    mNpre: cute.Tensor,
    eps: Float32,
    hp: Int32,
    NS: cutlass.Constexpr,
    D: cutlass.Constexpr,
    R: cutlass.Constexpr,
    SK: cutlass.Constexpr,
    STATW: cutlass.Constexpr,
    R2FUSED: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    blk, _, _ = cute.arch.block_idx()
    RT = _rt_asm(D)
    NPT = D // RT
    NW = RT // 32
    smem = utils.SmemAllocator()
    sred = smem.allocate_tensor(Float32, cute.make_layout((3 * R, NW), stride=(NW, 1)), 16)
    srr = smem.allocate_tensor(Float32, cute.make_layout(R), 16)
    lane = tid % 32
    warp = tid // 32
    amf = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    cq = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    sq = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    rc = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    rs = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    rr = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    zi = cute.make_rmem_tensor(cute.make_layout(R), Int32)
    dsr = cute.make_rmem_tensor(cute.make_layout(R), Int32)
    for r in cutlass.range_constexpr(R):
        row = blk * R + r
        a = Float32(0.0)
        if mAm[row] != 0:
            a = Float32(1.0)
        amf[r] = a
        zi[r] = mRowI[row, 1]
        if cutlass.const_expr(not R2FUSED):
            rr[r] = mRr[row]
        c = mRowF[row, 0]
        sp = mRowF[row, 1]
        cq[r] = c
        sq[r] = sp
        dsr[r] = mRowI[row, 0]
        c64 = Float64(c)
        s64 = Float64(sp)
        ssc = (c64 * mCsq[0] + Float64(2.0) * mCsq[1]) * c64 + mCsq[2]
        sss = (s64 * mCsq[3] + Float64(2.0) * mCsq[4]) * s64 + mCsq[5]
        rc[r] = _rms_scale(ssc, eps, D)
        rs[r] = _rms_scale(sss, eps, D)
    if cutlass.const_expr(R2FUSED):
        if tid < R:
            row = blk * R + tid
            ss2 = Float64(0.0)
            for q in cutlass.range_constexpr(D // STATW):
                ss2 = ss2 + mStat[q, row]
            srr[tid] = _rms_scale(ss2, eps, D)
        cute.arch.barrier()
        for r in cutlass.range_constexpr(R):
            rr[r] = srr[r]
    tn = cute.make_rmem_tensor(cute.make_layout((R, NPT), stride=(NPT, 1)), Float32)
    tu = cute.make_rmem_tensor(cute.make_layout((R, NPT), stride=(NPT, 1)), Float32)
    ssn = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    ssu = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    ssn.fill(0.0)
    ssu.fill(0.0)
    gnv = cute.make_rmem_tensor(cute.make_layout(NPT), Float32)
    gcv = cute.make_rmem_tensor(cute.make_layout(NPT), Float32)
    dsv = cute.make_rmem_tensor(cute.make_layout((R, NPT), stride=(NPT, 1)), Float32)
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        for r in cutlass.range_constexpr(R):
            row = blk * R + r
            tn[r, it] = _sum_parts(mP, row, n, NS, SK)
            tu[r, it] = mAn[zi[r], n]
            dsv[r, it] = mWds[dsr[r], n]
        gnv[it] = mGnode[n]
        gcv[it] = mGcs[n]
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        v0 = mCsv[0, n]
        v1 = mCsv[1, n]
        v2 = mCsv[2, n]
        v3 = mCsv[3, n]
        for r in cutlass.range_constexpr(R):
            u = rc[r] * (cq[r] * v0 + v1) + rs[r] * (sq[r] * v2 + v3)
            v = _silu(u)
            npv = Float32(0.0)
            if amf[r] != Float32(0.0):
                npv = tu[r, it] + rr[r] * tn[r, it]
            tu[r, it] = v
            ssu[r] = ssu[r] + v * v
            tn[r, it] = npv
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        for r in cutlass.range_constexpr(R):
            row = blk * R + r
            npv = tn[r, it]
            nsv = Float32(0.0)
            if hp != 0:
                nsv = npv
            mNpre[row, n] = nsv
            t = _silu(npv)
            tn[r, it] = t
            ssn[r] = ssn[r] + t * t
    for r in cutlass.range_constexpr(R):
        a = cute.arch.warp_reduction_sum(ssn[r])
        b = cute.arch.warp_reduction_sum(ssu[r])
        if lane == 0:
            sred[2 * r, warp] = a
            sred[2 * r + 1, warp] = b
    cute.arch.barrier()
    rn = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    ru = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    for r in cutlass.range_constexpr(R):
        a = Float32(0.0)
        b = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            a = a + sred[2 * r, w]
            b = b + sred[2 * r + 1, w]
        rn[r] = _rms_scale(Float64(a), eps, D)
        ru[r] = _rms_scale(Float64(b), eps, D)
    ssx = cute.make_rmem_tensor(cute.make_layout(R), Float32)
    ssx.fill(0.0)
    for it in cutlass.range_constexpr(NPT):
        gn = gnv[it]
        gc = gcv[it]
        for r in cutlass.range_constexpr(R):
            node = tn[r, it] * rn[r] * gn
            cs = tu[r, it] * ru[r] * gc * amf[r]
            ds = dsv[r, it] * amf[r]
            x = ((node + ds) + cs) * amf[r]
            tn[r, it] = x
            ssx[r] = ssx[r] + x * x
    gin = cute.make_rmem_tensor(cute.make_layout(NPT), Float32)
    for it in cutlass.range_constexpr(NPT):
        gin[it] = mGin[it * RT + tid]
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        for r in cutlass.range_constexpr(R):
            mX0[blk * R + r, n] = tn[r, it]
    for r in cutlass.range_constexpr(R):
        a = cute.arch.warp_reduction_sum(ssx[r])
        if lane == 0:
            sred[2 * R + r, warp] = a
    cute.arch.barrier()
    for r in cutlass.range_constexpr(R):
        a = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            a = a + sred[2 * R + r, w]
        rn[r] = _rms_scale(Float64(a), eps, D)
    for it in cutlass.range_constexpr(NPT):
        n = it * RT + tid
        gi = gin[it]
        for r in cutlass.range_constexpr(R):
            row = blk * R + r
            xn = Float32(0.0)
            if amf[r] != Float32(0.0):
                xn = tn[r, it] * rn[r] * gi
            xe = Float32(0.0)
            xs = Float32(0.0)
            if hp == 1:
                xe = xn
            else:
                xs = xn
            mXec[row, n] = xe
            mXsp[row, n] = xs.to(BFloat16)


@cute.jit
def asm_launch(
    mP,
    mRr,
    mStat,
    mAn,
    mCsv,
    mCsq,
    mAm,
    mRowF,
    mRowI,
    mGnode,
    mGcs,
    mWds,
    mGin,
    mX0,
    mXsp,
    mXec,
    mNpre,
    eps: Float32,
    hp: Int32,
    nblk: Int32,
    NS: cutlass.Constexpr,
    D: cutlass.Constexpr,
    R: cutlass.Constexpr,
    SK: cutlass.Constexpr,
    STATW: cutlass.Constexpr,
    R2FUSED: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_asm(
        mP,
        mRr,
        mStat,
        mAn,
        mCsv,
        mCsq,
        mAm,
        mRowF,
        mRowI,
        mGnode,
        mGcs,
        mWds,
        mGin,
        mX0,
        mXsp,
        mXec,
        mNpre,
        eps,
        hp,
        NS,
        D,
        R,
        SK,
        STATW,
        R2FUSED,
    ).launch(grid=[nblk, 1, 1], block=[_rt_asm(D), 1, 1], stream=stream)


@cute.kernel
def _k_fold(
    mW1: cute.Tensor,
    mBlk: cute.Tensor,
    mWp: cute.Tensor,
    mKpos: cute.Tensor,
    mKlen: cute.Tensor,
    cin: Int32,
    g: Int32,
    f: Int32,
):
    k, _, _ = cute.arch.thread_idx()
    n, _, _ = cute.arch.block_idx()
    kp = mKpos[g, k]
    if kp >= 0:
        acc = Float64(0.0)
        for j in range(HD):
            acc = acc + Float64(mW1[n, cin + j]) * Float64(mBlk[j, k])
        _store_split3_64(mWp, n, g * HD + f * mKlen[g] + kp, acc)


@cute.jit
def _store_split3_64(mT: cute.Tensor, row, col, x: Float64):
    h = Float32(x).to(BFloat16)
    r1 = x - Float64(h.to(Float32))
    m = Float32(r1).to(BFloat16)
    r2 = r1 - Float64(m.to(Float32))
    lo = Float32(r2).to(BFloat16)
    mT[row, 0, col] = h
    mT[row, 1, col] = m
    mT[row, 2, col] = lo


@cute.jit
def fold_launch(
    mW1, mBlk, mWp, mKpos, mKlen, cin: Int32, g: Int32, f: Int32, stream: cuda.CUstream
):
    _k_fold(mW1, mBlk, mWp, mKpos, mKlen, cin, g, f).launch(
        grid=[HD2, 1, 1], block=[NB, 1, 1], stream=stream
    )


@cute.kernel
def _k_live(
    mCen: cute.Tensor,
    mWid: cute.Tensor,
    mEnv: cute.Tensor,
    mKpos: cute.Tensor,
    mKlen: cute.Tensor,
    mKt: cute.Tensor,
    mKinv: cute.Tensor,
    mKcw: cute.Tensor,
):
    m, _, _ = cute.arch.thread_idx()
    g, _, _ = cute.arch.block_idx()
    lane = m % 32
    warp = m // 32
    smem = utils.SmemAllocator()
    sc = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
    c = Float64(mEnv[g, 0])
    cm = Float64(mCen[g, m])
    w8 = Float64(Z_SKIP) * Float64(mWid[g, m]) * Float64(1.0 + 1e-6)
    live = True
    if cm - w8 >= c * Float64(1.0 + 1e-6) + Float64(1e-6):
        live = False
    if cm + w8 <= Float64(-1e-6):
        live = False
    bal = cute.arch.vote_ballot_sync(live)
    ltm = Int32(0x7FFFFFFF) >> (31 - lane)
    rank = cute.arch.popc(bal & ltm)
    if lane == 0:
        sc[warp] = cute.arch.popc(bal)
    mKinv[g, m] = Int32(-1)
    cute.arch.barrier()
    off = Int32(0)
    tot = Int32(0)
    for w in cutlass.range_constexpr(4):
        cw = sc[w]
        if w < warp:
            off = off + cw
        tot = tot + cw
    kp = Int32(-1)
    if live:
        kp = off + rank
        mKinv[g, kp] = m
        mKcw[g, 0, kp] = mCen[g, m]
        mKcw[g, 1, kp] = mWid[g, m]
    mKpos[g, m] = kp
    if m == 0:
        mKlen[g] = tot
        mKt[g] = (4 * tot + KPAD - 1) // KPAD


@cute.jit
def live_launch(mCen, mWid, mEnv, mKpos, mKlen, mKt, mKinv, mKcw, stream: cuda.CUstream):
    _k_live(mCen, mWid, mEnv, mKpos, mKlen, mKt, mKinv, mKcw).launch(
        grid=[2, 1, 1], block=[NB, 1, 1], stream=stream
    )


@cute.kernel
def _k_kcwt(
    mKcw: cute.Tensor,
    mKlen: cute.Tensor,
    mEnv: cute.Tensor,
    mKcwt: cute.Tensor,
    mKiw: cute.Tensor,
    mEnvd: cute.Tensor,
    mKq: cute.Tensor,
):
    t, _, _ = cute.arch.thread_idx()
    g, q, _ = cute.arch.block_idx()
    mt = (q + 1) * NB
    lg = mKlen[g]
    c = Float32(0.0)
    w = Float32(1.0)
    if lg > 0:
        if t < mt:
            if t // lg < mt // lg:
                c = mKcw[g, 0, t % lg]
                w = mKcw[g, 1, t % lg]
    mKcwt[q, g, 0, t] = c
    mKcwt[q, g, 1, t] = w
    mKiw[q, g, t] = Float64(1.0) / Float64(w)
    kq = Int32(0)
    if lg > 0:
        kq = (t // lg) + ((mt // lg) << 12)
    mKq[q, g, t] = kq
    if q == 0:
        if t == 0:
            ec64 = Float64(mEnv[g, 0])
            mEnvd[g, 0] = ec64
            mEnvd[g, 1] = Float64(1.0) / ec64
            mEnvd[g, 2] = Float64(mEnv[g, 1])
            mEnvd[g, 3] = Float64(mEnv[g, 2])


@cute.jit
def kcwt_launch(mKcw, mKlen, mEnv, mKcwt, mKiw, mEnvd, mKq, stream: cuda.CUstream):
    _k_kcwt(mKcw, mKlen, mEnv, mKcwt, mKiw, mEnvd, mKq).launch(
        grid=[2, 3, 1], block=[3 * NB, 1, 1], stream=stream
    )


@cute.kernel
def _k_zero16(mT: cute.Tensor, n: Int32):
    tid, _, _ = cute.arch.thread_idx()
    b, _, _ = cute.arch.block_idx()
    i = b * 256 + tid
    if i < n:
        mT[i] = BFloat16(0.0)


@cute.jit
def zero16_launch(mT, n: Int32, nblk: Int32, stream: cuda.CUstream):
    _k_zero16(mT, n).launch(grid=[nblk, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _k_split(
    mW: cute.Tensor,
    mG: cute.Tensor,
    mOut: cute.Tensor,
    koff: Int32,
    K: cutlass.Constexpr,
    SCALE: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    n, _, _ = cute.arch.block_idx()
    for it in cutlass.range_constexpr(K // _rt(K)):
        k = it * _rt(K) + tid
        v = Float64(mW[n, koff + k])
        if cutlass.const_expr(SCALE):
            v = v * Float64(mG[k])
        _store_split3_64(mOut, n, k, v)


@cute.jit
def split_launch(
    mW,
    mG,
    mOut,
    koff: Int32,
    nrows: Int32,
    K: cutlass.Constexpr,
    SCALE: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _k_split(mW, mG, mOut, koff, K, SCALE).launch(
        grid=[nrows, 1, 1], block=[_rt(K), 1, 1], stream=stream
    )


@cute.kernel
def _k_an64(
    mWa: cute.Tensor, mGa: cute.Tensor, mAn64: cute.Tensor, eps: Float32, D: cutlass.Constexpr
):
    tid, _, _ = cute.arch.thread_idx()
    z, _, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    RT = _rt(D)
    sred = smem.allocate_tensor(Float64, cute.make_layout(RT), 16)
    ss = Float64(0.0)
    for it in cutlass.range_constexpr(D // RT):
        v = Float64(mWa[z, it * RT + tid])
        ss = ss + v * v
    sred[tid] = ss
    cute.arch.barrier()
    tot = Float64(0.0)
    for w in cutlass.range_constexpr(RT):
        tot = tot + sred[w]
    r = Float64(1.0) / cute.math.sqrt(tot / Float64(D) + Float64(eps))
    for it in cutlass.range_constexpr(D // RT):
        k = it * RT + tid
        mAn64[z, k] = Float64(mWa[z, k]) * r * Float64(mGa[k])


@cute.jit
def an64_launch(mWa, mGa, mAn64, eps: Float32, D: cutlass.Constexpr, stream: cuda.CUstream):
    _k_an64(mWa, mGa, mAn64, eps, D).launch(grid=[ZMAX, 1, 1], block=[_rt(D), 1, 1], stream=stream)


@cute.kernel
def _k_antab(mAn64: cute.Tensor, mWn: cute.Tensor, mAn: cute.Tensor, D: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    n, z, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    sred = smem.allocate_tensor(Float64, cute.make_layout(32), 16)
    acc = Float64(0.0)
    for it in range(D // 32):
        k = it * 32 + tid
        acc = acc + mAn64[z, k] * Float64(mWn[n, k])
    sred[tid] = acc
    cute.arch.barrier()
    if tid == 0:
        tot = Float64(0.0)
        for w in cutlass.range_constexpr(32):
            tot = tot + sred[w]
        mAn[z, n] = Float32(tot)


@cute.jit
def antab_launch(mAn64, mWn, mAn, D: cutlass.Constexpr, stream: cuda.CUstream):
    _k_antab(mAn64, mWn, mAn, D).launch(grid=[D, ZMAX, 1], block=[32, 1, 1], stream=stream)


@cute.kernel
def _k_csv(
    mWcs: cute.Tensor,
    mGch: cute.Tensor,
    mWch: cute.Tensor,
    mBch: cute.Tensor,
    mGsp: cute.Tensor,
    mWsp: cute.Tensor,
    mBsp: cute.Tensor,
    mCsv: cute.Tensor,
    D: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    n, _, _ = cute.arch.block_idx()
    smem = utils.SmemAllocator()
    sred = smem.allocate_tensor(Float64, cute.make_layout((4, 32), stride=(32, 1)), 16)
    a0 = Float64(0.0)
    a1 = Float64(0.0)
    a2 = Float64(0.0)
    a3 = Float64(0.0)
    for it in range(D // 32):
        k = it * 32 + tid
        wc = Float64(mWcs[n, k]) * Float64(mGch[k])
        ws = Float64(mWcs[n, D + k]) * Float64(mGsp[k])
        a0 = a0 + wc * Float64(mWch[k])
        a1 = a1 + wc * Float64(mBch[k])
        a2 = a2 + ws * Float64(mWsp[k])
        a3 = a3 + ws * Float64(mBsp[k])
    sred[0, tid] = a0
    sred[1, tid] = a1
    sred[2, tid] = a2
    sred[3, tid] = a3
    cute.arch.barrier()
    if tid < 4:
        tot = Float64(0.0)
        for w in cutlass.range_constexpr(32):
            tot = tot + sred[tid, w]
        mCsv[tid, n] = Float32(tot)


@cute.jit
def csv_launch(
    mWcs, mGch, mWch, mBch, mGsp, mWsp, mBsp, mCsv, D: cutlass.Constexpr, stream: cuda.CUstream
):
    _k_csv(mWcs, mGch, mWch, mBch, mGsp, mWsp, mBsp, mCsv, D).launch(
        grid=[D, 1, 1], block=[32, 1, 1], stream=stream
    )


@cute.kernel
def _k_csq(
    mWch: cute.Tensor,
    mBch: cute.Tensor,
    mWsp: cute.Tensor,
    mBsp: cute.Tensor,
    mCsq: cute.Tensor,
    D: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    if tid < 6:
        acc = Float64(0.0)
        for k in range(D):
            a = Float64(0.0)
            b = Float64(0.0)
            if tid < 3:
                a = Float64(mWch[k])
                b = Float64(mBch[k])
            else:
                a = Float64(mWsp[k])
                b = Float64(mBsp[k])
            q = tid % 3
            x = a
            y = a
            if q == 1:
                y = b
            if q == 2:
                x = b
                y = b
            acc = acc + x * y
        mCsq[tid] = acc


@cute.jit
def csq_launch(mWch, mBch, mWsp, mBsp, mCsq, D: cutlass.Constexpr, stream: cuda.CUstream):
    _k_csq(mWch, mBch, mWsp, mBsp, mCsq, D).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


_COMPILED = {}
_PREP = []  # [(weakrefs of the weight tensors, versions, eps, prep dict)] most recent last (bounded)
_ARENA = {}
_retired = []
_GEMMS = {}


def _forget_prep(_ref):
    """A weakref callback: the prepared entries of a weight set die with its weights (the cache holds them weakly)."""
    _PREP[:] = [e for e in _PREP if all(r() is not None for r in e[0])]


def _grow(name, shape, dtype, dev):
    """A ``shape`` view of the (name, device) buffer, grown to a power of two when it is too small (the old one retired, never freed here)."""
    numel = 1
    for s in shape:
        numel *= int(s)
    key = (name, str(dev))
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev)
        _ARENA[key] = buf
    return buf[:numel].view(*shape)


def _ct(t):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic()


_SK = ()


def _cs(t):
    return from_dlpack(t, assumed_align=16)


def _get_compiled(key, fn, *args):
    f = _COMPILED.get(key)
    if f is None:
        f = cute.compile(fn, *args)
        _COMPILED[key] = f
    return f


_CFG_SMALL = (64, 64, 2, 4, 3, 32)
_CFG_MID = (64, 64, 2, 2, 3, 32)
_CFG_BIG = (128, 64, 4, 2, 3, 32)
_CFG_F2_96 = (64, 96, 4, 2, 3, 32)


def _split_cost(cfg, mp, n, k, eff=1.0):
    bm, bn, bk = cfg[0], cfg[1], cfg[5]
    tiles = (mp // bm) * (n // bn)
    kt = k // bk
    nsm = _num_sms()
    t_k = eff * (bm * bn * bk * 6) / (1024.0 * 1.0e3)
    best = None
    for s in range(1, 9):
        kt_per = (kt + s - 1) // s
        if s > 1 and kt_per < 2:
            break
        se = (kt + kt_per - 1) // kt_per
        cost = ((tiles * se + nsm - 1) // nsm) * kt_per * t_k + (se - 1) * mp * n * 8 / 1.5e6
        if best is None or cost < best[0] - 1e-9:
            best = (cost, se, kt_per)
    return best


def _gemm_cfg(mp, n, k, d):
    if mp <= 256:
        return _CFG_MID
    cb = _split_cost(_CFG_BIG, mp, n, k, 0.92)
    cm = _split_cost(_CFG_MID, mp, n, k, 1.0)
    return _CFG_BIG if cb[0] <= cm[0] else _CFG_MID


def _gemm_obj(cfg, n, k):
    key = cfg + (n, k)
    g = _GEMMS.get(key)
    if g is None:
        bm, bn, wm, wn, st, bk = cfg
        copy_threads = 128 if cfg == _CFG_F2_96 else None
        g = SixTermGemm(n, k, bm, bn, bk, st, wm, wn, copy_threads)
        _GEMMS[key] = g
    return g


_NUM_SMS = None


def _num_sms():
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _NUM_SMS


def _pick_split(mp, n, k, d):
    c = _split_cost(_gemm_cfg(mp, n, k, d), mp, n, k)
    return c[1], c[2]


def _launch_gemm(
    A,
    B,
    C,
    kt,
    split,
    mp,
    gm,
    am,
    nrows,
    kskip,
    d,
    stream,
    epi=0,
    bias=None,
    out=None,
    pre=None,
    stat=None,
    hp=0,
    cfg_override=None,
):
    k = int(A.shape[2])
    n = int(B.shape[0])
    cfg = _gemm_cfg(mp, n, k, d) if cfg_override is None else cfg_override
    nsplit, kt_per = split
    g = _gemm_obj(cfg, n, k)
    if epi == 0:
        bias, out, pre, stat = gm.view(-1), A, gm, gm
    else:
        bias = gm.view(-1)
    args = (
        _cs(A),
        _cs(B),
        _cs(C),
        _cs(gm),
        _cs(am),
        _cs(kt),
        _cs(bias),
        _cs(out),
        _cs(pre),
        _cs(stat),
        Int32(nrows),
        Int32(kt_per),
        Int32(nsplit),
        Int32(hp),
    )
    live = mp <= 256
    minb = 1
    alt = True
    f = _get_compiled(
        ("gemm", n, k, kskip, live, minb, alt, epi) + cfg + _SK,
        g,
        *args,
        kskip,
        live,
        minb,
        alt,
        epi,
        stream,
    )
    f(*args, stream)


_CFG_SK64 = (128, 64, 4, 2, 2, 64)


def _sk_cfg(n):
    return _CFG_SK64 if n >= 2048 else _CFG_BIG


def _sk_plan(mp, n, k):
    cfg = _sk_cfg(n)
    bm, bn, bk = cfg[0], cfg[1], cfg[5]
    gn = n // bn
    tiles = (mp // bm) * gn
    kt = k // bk
    units = tiles * kt
    nsm = _num_sms()
    u = (units + nsm - 1) // nsm
    nctas = (units + u - 1) // u
    ns = max(((t + 1) * kt - 1) // u - (t * kt) // u + 1 for t in range(tiles))
    return (u, kt, bm, bn, gn), nctas, ns


def _use_sk(mp, n, k, d):
    if mp <= 256:
        return False
    plan = _sk_plan(mp, n, k)
    cfg = _gemm_cfg(mp, n, k, d)
    _, se, kt_per = _split_cost(cfg, mp, n, k)
    tiles = (mp // cfg[0]) * (n // cfg[1])
    waves = (tiles * se + _num_sms() - 1) // _num_sms()
    alt = waves * kt_per * (1.0 if cfg == _CFG_BIG else 0.6)
    return plan[0][0] * (_sk_cfg(n)[5] // _CFG_BIG[5]) <= alt


def _launch_gemm_sk(A, B, C, plan, stream):
    k = int(A.shape[2])
    n = int(B.shape[0])
    sk, nctas, _ = plan
    cfg = _sk_cfg(n)
    g = _gemm_obj(cfg, n, k)
    args = (_cs(A), _cs(B), _cs(C), Int32(sk[0]), Int32(nctas))
    promo32 = n >= 2048
    f = _get_compiled(
        ("gemm_sk", n, k, promo32) + cfg + _SK, g.call_sk, *args, 1, not promo32, promo32, stream
    )
    f(*args, stream)


def _prep_weights(
    w_atom,
    g_atom,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    w_charge,
    b_charge,
    g_charge,
    w_spin,
    b_spin,
    g_spin,
    w_cs,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    stream,
):
    keyt = (
        w_atom,
        g_atom,
        w_mom0,
        w_occ0,
        w_mom1,
        w_occ1,
        w_post1,
        w_post2,
        g_disp,
        w_node,
        w_charge,
        b_charge,
        g_charge,
        w_spin,
        b_spin,
        g_spin,
        w_cs,
        rbf_centers,
        rbf_widths,
        env_params,
    )
    vers = tuple(int(t._version) for t in keyt)
    for ent in _PREP:
        if ent[2] == eps and ent[1] == vers and all(r() is b for r, b in zip(ent[0], keyt)):
            return ent[3]
    d = int(w_atom.shape[1])
    dev = w_atom.device
    f32 = torch.float32
    bf = torch.bfloat16
    wp = torch.empty(HD2, 3, KX, dtype=bf, device=dev)
    w2p = torch.empty(d, 3, HD2, dtype=bf, device=dev)
    wn2 = torch.empty(d, 3, d, dtype=bf, device=dev)
    an64 = torch.empty(ZMAX, d, dtype=torch.float64, device=dev)
    antab = torch.empty(ZMAX, d, dtype=f32, device=dev)
    csv = torch.empty(4, d, dtype=f32, device=dev)
    kpos = torch.empty(2, NB, dtype=torch.int32, device=dev)
    klen = torch.empty(2, dtype=torch.int32, device=dev)
    kt = torch.empty(2, dtype=torch.int32, device=dev)
    kinv = torch.empty(2, NB, dtype=torch.int32, device=dev)
    kcw = torch.empty(2, 2, NB, dtype=torch.float32, device=dev)
    largs = (
        _ct(rbf_centers),
        _ct(rbf_widths),
        _ct(env_params),
        _ct(kpos),
        _ct(klen),
        _ct(kt),
        _ct(kinv),
        _ct(kcw),
        stream,
    )
    _get_compiled(("live",), live_launch, *largs)(*largs)
    kcwt = torch.empty(3, 2, 2, 3 * NB, dtype=torch.float32, device=dev)
    kiw = torch.empty(3, 2, 3 * NB, dtype=torch.float64, device=dev)
    envd = torch.empty(2, 4, dtype=torch.float64, device=dev)
    kq = torch.empty(3, 2, 3 * NB, dtype=torch.int32, device=dev)
    kargs = (_ct(kcw), _ct(klen), _ct(env_params), _ct(kcwt), _ct(kiw), _ct(envd), _ct(kq), stream)
    _get_compiled(("kcwt",), kcwt_launch, *kargs)(*kargs)
    nz = wp.numel()
    zargs = (_ct(wp.view(-1)), Int32(nz), Int32((nz + 255) // 256), stream)
    _get_compiled(("zero16",), zero16_launch, *zargs)(*zargs)
    blocks = [
        (w_occ0, 0),
        (w_mom0, 1),
        (w_mom0, 2),
        (w_mom0, 3),
        (w_occ1, 4),
        (w_mom1, 5),
        (w_mom1, 6),
        (w_mom1, 7),
    ]
    for blk, b in blocks:
        args = (
            _ct(w_post1),
            _ct(blk),
            _ct(wp),
            _ct(kpos),
            _ct(klen),
            Int32(b * HD),
            Int32(b // 4),
            Int32(b % 4),
            stream,
        )
        _get_compiled(("fold",), fold_launch, *args)(*args)
    sa = (_ct(w_post2), _ct(g_disp), _ct(w2p), Int32(0), Int32(d))
    _get_compiled(("split", HD2, False), split_launch, *sa, HD2, False, stream)(*sa, stream)
    sa = (_ct(w_node), _ct(g_disp), _ct(wn2), Int32(d), Int32(d))
    _get_compiled(("split", d, True), split_launch, *sa, d, True, stream)(*sa, stream)
    fan = _get_compiled(
        ("an64", d), an64_launch, _ct(w_atom), _ct(g_atom), _ct(an64), Float32(eps), d, stream
    )
    fan(_ct(w_atom), _ct(g_atom), _ct(an64), Float32(eps), stream)
    fat = _get_compiled(("antab", d), antab_launch, _ct(an64), _ct(w_node), _ct(antab), d, stream)
    fat(_ct(an64), _ct(w_node), _ct(antab), stream)
    wch = w_charge.view(-1)
    wsp = w_spin.view(-1)
    cargs = (
        _ct(w_cs),
        _ct(g_charge),
        _ct(wch),
        _ct(b_charge),
        _ct(g_spin),
        _ct(wsp),
        _ct(b_spin),
        _ct(csv),
    )
    fcs = _get_compiled(("csv", d), csv_launch, *cargs, d, stream)
    fcs(*cargs, stream)
    csq = torch.empty(6, dtype=torch.float64, device=dev)
    qargs = (_ct(wch), _ct(b_charge), _ct(wsp), _ct(b_spin), _ct(csq))
    _get_compiled(("csq", d), csq_launch, *qargs, d, stream)(*qargs, stream)
    prep = {
        "wp": wp,
        "w2p": w2p,
        "wn2": wn2,
        "antab": antab,
        "csv": csv,
        "an64": an64,
        "csq": csq,
        "kpos": kpos,
        "klen": klen,
        "kt": kt,
        "kinv": kinv,
        "kcw": kcw,
        "kcwt": kcwt,
        "kiw": kiw,
        "envd": envd,
        "kq": kq,
    }
    _PREP.append((tuple(weakref.ref(t, _forget_prep) for t in keyt), vers, eps, prep))
    while len(_PREP) > 2:
        _retired.append(_PREP.pop(0))
    return prep


def _workspace(mp, d, s1, s2, s3, dev):
    """The row buffers of one call: views of one grow-only power-of-two buffer per (name, device) shared by every shape."""
    f32 = torch.float32
    bf = torch.bfloat16
    return {
        "X": _grow("X", (mp, 3, KX), bf, dev),
        "P1": _grow("P1", (s1, mp, HD2), f32, dev),
        "H": _grow("H", (mp, 3, HD2), bf, dev),
        "P2": _grow("P2", (s2, mp, d), f32, dev),
        "A3": _grow("A3", (mp, 3, d), bf, dev),
        "S2": _grow("S2", (d // 64, mp), torch.float64, dev),
        "RR": _grow("RR", (mp,), f32, dev),
        "P3": _grow("P3", (s3, mp, d), f32, dev),
        "RF": _grow("RF", (mp, 2), f32, dev),
        "RI": _grow("RI", (mp, 2), torch.int32, dev),
    }


def _scalar(v):
    if isinstance(v, torch.Tensor):
        return v.item() if v.device.type == "cpu" else float(v)
    return v


def run(
    nbr_disp,
    nbr_dist,
    pos,
    amask,
    sid,
    Z,
    group_mask,
    tile_rowptr,
    tile_cols,
    charge,
    spin,
    dataset_id,
    w_atom,
    g_atom,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    b_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    w_charge,
    b_charge,
    g_charge,
    w_spin,
    b_spin,
    g_spin,
    w_cs,
    g_cs,
    w_ds,
    rbf_centers,
    rbf_widths,
    env_params,
    g_in0,
    eps,
    list_cutoff,
    hp,
    x0,
    xn0_default,
    xn0_hp,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    *,
    long_range_from_list=False,
):
    p, n, c = (int(s) for s in nbr_dist.shape)
    m = p * n
    d = int(w_atom.shape[1])
    dev = nbr_dist.device
    eps = float(_scalar(eps))
    far = 2.0 * float(_scalar(list_cutoff))
    hp = int(_scalar(hp))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    prep = _prep_weights(
        w_atom,
        g_atom,
        w_mom0,
        w_occ0,
        w_mom1,
        w_occ1,
        w_post1,
        w_post2,
        g_disp,
        w_node,
        w_charge,
        b_charge,
        g_charge,
        w_spin,
        b_spin,
        g_spin,
        w_cs,
        rbf_centers,
        rbf_widths,
        env_params,
        eps,
        stream,
    )
    bm = 64 if m <= 256 else 128
    mp = ((m + bm - 1) // bm) * bm
    s1 = _pick_split(mp, HD2, KX, d)
    base_s2 = _pick_split(mp, d, HD2, d)
    sk2 = _sk_plan(mp, d, HD2) if _use_sk(mp, d, HD2, d) else None
    sk3 = _sk_plan(mp, d, d) if _use_sk(mp, d, d, d) else None
    s2 = (sk2[2], 0) if sk2 is not None else base_s2
    s3 = (sk3[2], 0) if sk3 is not None else _pick_split(mp, d, d, d)
    cfg2 = _gemm_cfg(mp, d, HD2, d)
    grid96 = (mp // 64) * (d // 96) if mp % 64 == 0 and d % 96 == 0 else _num_sms() + 1
    fuse96 = mp > 256 and d % 96 == 0 and grid96 <= _num_sms()
    grid2 = (mp // cfg2[0]) * (d // cfg2[1])
    fuse2 = not fuse96 and base_s2[0] == 1 and cfg2[1] == 64 and grid2 <= _num_sms()
    fused2 = fuse2 or fuse96
    statw = 96 if fuse96 else 64
    ws = _workspace(mp, d, s1[0], s2[0], s3[0], dev)
    global _SK
    _SK = (p, n, c, d, mp, int(charge.shape[0]))

    disp2 = nbr_disp.view(m, c * 3)
    dist2 = nbr_dist.view(m, c)
    pos2 = pos.view(m, 3)
    am1 = amask.view(m)
    sid1 = sid.view(m)
    z1 = Z.view(m)
    gm2 = group_mask.view(m, 2)
    occ2 = occ.view(m, 2 * NB)

    mq = 3 if m <= 128 else (2 if m <= 256 else 1)
    minb = 8 if mq == 1 else 0
    margs = (
        _cs(disp2),
        _cs(dist2),
        _cs(pos2),
        _cs(am1),
        _cs(sid1),
        _cs(gm2),
        _cs(prep["kcwt"][mq - 1]),
        _cs(prep["kiw"][mq - 1]),
        _cs(prep["kinv"]),
        _cs(prep["envd"]),
        _cs(prep["kpos"]),
        _cs(prep["klen"]),
        _cs(prep["kq"][mq - 1]),
        _cs(ws["X"]),
        _cs(occ2),
        _cs(z1),
        _cs(charge),
        _cs(spin),
        _cs(dataset_id),
        _cs(ws["RF"]),
        _cs(ws["RI"]),
    )
    sargs = (
        Float32(far),
        Int32(hp),
        Int32(n),
        Int32(c),
        Int32(m),
        Int32(mp),
        Int32((mp + n - 1) // n),
    )
    gmaj = _moments_gmaj(mq, mp, n, _num_sms())
    n_t = (n + 127) // 128
    tiles = (
        mq == 1
        and n >= TILES_MIN_N
        and not long_range_from_list
        and tuple(tile_rowptr.shape) == (p, n_t + 1)
        and tuple(tile_cols.shape) == (p, n_t * n_t)
    )
    trp, tcl = (tile_rowptr.view(-1), tile_cols.view(-1)) if tiles else (am1, am1)
    targs = (_cs(trp), _cs(tcl))
    _get_compiled(
        ("mom", mq, minb, gmaj, bool(long_range_from_list), tiles) + _SK,
        moments_launch,
        *margs,
        *sargs,
        mq,
        minb,
        gmaj,
        bool(long_range_from_list),
        *targs,
        tiles,
        stream,
    )(*margs, *sargs, *targs, stream)

    _launch_gemm(ws["X"], prep["wp"], ws["P1"], prep["kt"], s1, mp, gm2, am1, m, True, d, stream)
    r1a = (
        _cs(ws["P1"]),
        _cs(b_post1),
        _cs(ws["H"]),
        _cs(h_pre),
        _cs(am1),
        Int32(hp),
        Int32(m),
        Int32(mp),
    )
    _get_compiled(("r1", s1[0]) + _SK, r1_launch, *r1a, s1[0], stream)(*r1a, stream)

    if fuse96:
        split96 = (1, HD2 // _CFG_F2_96[5])
        _launch_gemm(
            ws["H"],
            prep["w2p"],
            ws["P2"],
            prep["kt"],
            split96,
            mp,
            gm2,
            am1,
            m,
            False,
            d,
            stream,
            epi=2,
            out=ws["A3"],
            pre=p2_pre,
            stat=ws["S2"],
            hp=hp,
            cfg_override=_CFG_F2_96,
        )
    elif fuse2:
        _launch_gemm(
            ws["H"],
            prep["w2p"],
            ws["P2"],
            prep["kt"],
            base_s2,
            mp,
            gm2,
            am1,
            m,
            False,
            d,
            stream,
            epi=2,
            out=ws["A3"],
            pre=p2_pre,
            stat=ws["S2"],
            hp=hp,
        )
    elif sk2 is not None:
        _launch_gemm_sk(ws["H"], prep["w2p"], ws["P2"], sk2, stream)
    else:
        _launch_gemm(
            ws["H"], prep["w2p"], ws["P2"], prep["kt"], s2, mp, gm2, am1, m, False, d, stream
        )

    if not fused2:
        r2t = (
            _cs(ws["P2"]),
            _cs(ws["A3"]),
            _cs(p2_pre),
            _cs(ws["RR"]),
            _cs(am1),
            Float32(eps),
            Int32(hp),
            Int32(m),
            Int32(mp),
        )
        skc2 = sk2[0] if sk2 is not None else None
        _get_compiled(("r2", s2[0], d, skc2) + _SK, r2_launch, *r2t, s2[0], d, skc2, stream)(
            *r2t, stream
        )

    if sk3 is not None:
        _launch_gemm_sk(ws["A3"], prep["wn2"], ws["P3"], sk3, stream)
    else:
        _launch_gemm(
            ws["A3"], prep["wn2"], ws["P3"], prep["kt"], s3, mp, gm2, am1, m, False, d, stream
        )

    rpc = 1
    at = (
        _cs(ws["P3"]),
        _cs(ws["RR"]),
        _cs(ws["S2"]),
        _cs(prep["antab"]),
        _cs(prep["csv"]),
        _cs(prep["csq"]),
        _cs(am1),
        _cs(ws["RF"]),
        _cs(ws["RI"]),
        _cs(g_node),
        _cs(g_cs),
        _cs(w_ds),
        _cs(g_in0),
        _cs(x0),
        _cs(xn0_default),
        _cs(xn0_hp),
        _cs(node_pre),
        Float32(eps),
        Int32(hp),
        Int32(m // rpc),
    )
    skc3 = sk3[0] if sk3 is not None else None
    _get_compiled(
        ("asm", s3[0], d, rpc, skc3, statw, fused2) + _SK,
        asm_launch,
        *at,
        s3[0],
        d,
        rpc,
        skc3,
        statw,
        fused2,
        stream,
    )(*at, stream)
