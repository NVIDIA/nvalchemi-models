# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chi image-list builder r2 -- small packs (N <= 32 * KW columns), CuTe DSL, B300."""

import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream
from large_rows import MARGIN_ABS, MARGIN_REL, N_CAP, _add, _fma, _mul, _sub, _write_slot

Float32 = cutlass.Float32
Int32 = cutlass.Int32
Int64 = cutlass.Int64
Boolean = cutlass.Boolean
RN = cute.math.RoundingMode.NEAREST_EVEN

KW = 12
NMAXS = 32 * KW
NTHR = KW * 32


@cute.jit
def _pair_geom(
    px: Float32,
    py: Float32,
    pz: Float32,
    xj: Float32,
    yj: Float32,
    zj: Float32,
    v00: Float32,
    v01: Float32,
    v02: Float32,
    v10: Float32,
    v11: Float32,
    v12: Float32,
    v20: Float32,
    v21: Float32,
    v22: Float32,
    m00: Float32,
    m01: Float32,
    m02: Float32,
    m10: Float32,
    m11: Float32,
    m12: Float32,
    m20: Float32,
    m21: Float32,
    m22: Float32,
    q0: Float32,
    q1: Float32,
    q2: Float32,
    R0: Float32,
    R1: Float32,
    R2: Float32,
    nc0: Int32,
    nc1: Int32,
    nc2: Int32,
):
    """Pinned b of one pair and its clipped shift window [lo_k, hi_k] (the row window n_k in [-nc_k, nc_k], limited to |w_k + n_k| <= R_k: every listed image has |w_k + n_k| <= |r| |inv[:, k]| < R_k)."""
    d0 = _sub(px, xj)
    d1 = _sub(py, yj)
    d2 = _sub(pz, zj)
    f0 = _fma(d2, v20, _fma(d1, v10, _mul(d0, v00)))
    f1 = _fma(d2, v21, _fma(d1, v11, _mul(d0, v01)))
    f2 = _fma(d2, v22, _fma(d1, v12, _mul(d0, v02)))
    w0 = _fma(-cute.math.roundeven(f0), q0, f0)
    w1 = _fma(-cute.math.roundeven(f1), q1, f1)
    w2 = _fma(-cute.math.roundeven(f2), q2, f2)
    b0 = _fma(w2, m20, _fma(w1, m10, _mul(w0, m00)))
    b1 = _fma(w2, m21, _fma(w1, m11, _mul(w0, m01)))
    b2 = _fma(w2, m22, _fma(w1, m12, _mul(w0, m02)))
    lo0 = cute.math.max(Int32(cute.math.ceil(-R0 - w0)), -nc0)
    hi0 = cute.math.min(Int32(cute.math.floor(R0 - w0)), nc0)
    lo1 = cute.math.max(Int32(cute.math.ceil(-R1 - w1)), -nc1)
    hi1 = cute.math.min(Int32(cute.math.floor(R1 - w1)), nc1)
    lo2 = cute.math.max(Int32(cute.math.ceil(-R2 - w2)), -nc2)
    hi2 = cute.math.min(Int32(cute.math.floor(R2 - w2)), nc2)
    return b0, b1, b2, lo0, hi0, lo1, hi1, lo2, hi2


@cute.jit
def _pad_cta(
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    row_c: Int64,
    a: Int32,
    b: Int32,
    t: Int32,
    far: Float32,
):
    """Padding slots [a, b) of the row by the NTHR threads of the CTA (b % 4 == 0, 16-byte aligned rows): <= 3 head slots scalar, then 16-byte stores."""
    a4 = (a + 3) & (-4)
    a4 = a4 if a4 < b else b
    sh = a + t
    if sh < a4:
        fDist[row_c + Int64(sh)] = far
        fCol[row_c + Int64(sh)] = Int32(0)
    fh = a * 3 + t
    if fh < a4 * 3:
        fDisp[row_c * 3 + Int64(fh)] = Float32(0.0)
    far4 = cutlass.Vector.from_elements((far, far, far, far), dtype=Float32).ir_value()
    zf4 = cutlass.Vector.from_elements(
        (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)), dtype=Float32
    ).ir_value()
    zi4 = cutlass.Vector.from_elements(
        (Int32(0), Int32(0), Int32(0), Int32(0)), dtype=Int32
    ).ir_value()
    dist_base = fDist.iterator.toint() + (row_c + Int64(a4)) * 4
    col_base = fCol.iterator.toint() + (row_c + Int64(a4)) * 4
    nv = (b - a4) >> 2
    for v in cutlass.range(t, nv, NTHR):
        o = Int64(v) * 16
        cute.arch.store(
            cute.make_ptr(Float32, dist_base + o, cute.AddressSpace.gmem, assumed_align=16), far4
        )
        cute.arch.store(
            cute.make_ptr(Int32, col_base + o, cute.AddressSpace.gmem, assumed_align=16), zi4
        )
    disp_base = fDisp.iterator.toint() + (row_c + Int64(a4)) * 12
    nv3 = ((b - a4) * 3) >> 2
    for v in cutlass.range(t, nv3, NTHR):
        o = Int64(v) * 16
        cute.arch.store(
            cute.make_ptr(Float32, disp_base + o, cute.AddressSpace.gmem, assumed_align=16), zf4
        )


@cute.kernel
def _small_kernel(
    fPos: cute.Tensor,
    fCell: cute.Tensor,
    fInv: cute.Tensor,
    fPbc: cute.Tensor,
    fAmask: cute.Tensor,
    fSid: cute.Tensor,
    fDisp: cute.Tensor,
    fDist: cute.Tensor,
    fCol: cute.Tensor,
    fCount: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    rc: Float32,
    rc2: Float32,
    far: Float32,
):
    bx, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    w = cute.arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    sX = smem.allocate_tensor(Float32, cute.make_layout(4 * NMAXS), byte_alignment=16)
    sWc = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
    if tid < N:
        kl = Int64(tid)
        sk = fSid[kl]
        key = sk if (fAmask[kl] == 1) & (sk >= 0) else Int32(-1)
        sX[tid] = fPos[kl * 3 + 0]
        sX[tid + NMAXS] = fPos[kl * 3 + 1]
        sX[tid + 2 * NMAXS] = fPos[kl * 3 + 2]
        sX[tid + 3 * NMAXS] = cutlass.Vector.from_elements((key,), dtype=Int32).bitcast(Float32)[0]
    rg = bx
    il = Int64(row0) + Int64(rg)
    s_i = fSid[il]
    rvalid = (fAmask[il] == 1) & (s_i >= 0)
    px = fPos[il * 3 + 0]
    py = fPos[il * 3 + 1]
    pz = fPos[il * 3 + 2]
    v00 = fInv[il * 9 + 0]
    v01 = fInv[il * 9 + 1]
    v02 = fInv[il * 9 + 2]
    v10 = fInv[il * 9 + 3]
    v11 = fInv[il * 9 + 4]
    v12 = fInv[il * 9 + 5]
    v20 = fInv[il * 9 + 6]
    v21 = fInv[il * 9 + 7]
    v22 = fInv[il * 9 + 8]
    m00 = fCell[il * 9 + 0]
    m01 = fCell[il * 9 + 1]
    m02 = fCell[il * 9 + 2]
    m10 = fCell[il * 9 + 3]
    m11 = fCell[il * 9 + 4]
    m12 = fCell[il * 9 + 5]
    m20 = fCell[il * 9 + 6]
    m21 = fCell[il * 9 + 7]
    m22 = fCell[il * 9 + 8]
    q0 = fPbc[il * 3 + 0]
    q1 = fPbc[il * 3 + 1]
    q2 = fPbc[il * 3 + 2]
    rec0 = cute.math.sqrt(_add(_add(_mul(v00, v00), _mul(v10, v10)), _mul(v20, v20)), rounding=RN)
    rec1 = cute.math.sqrt(_add(_add(_mul(v01, v01), _mul(v11, v11)), _mul(v21, v21)), rounding=RN)
    rec2 = cute.math.sqrt(_add(_add(_mul(v02, v02), _mul(v12, v12)), _mul(v22, v22)), rounding=RN)
    nc0 = Int32(
        _mul(cute.math.min(cute.math.floor(_add(_mul(rc, rec0), Float32(0.5))), Float32(N_CAP)), q0)
    )
    nc1 = Int32(
        _mul(cute.math.min(cute.math.floor(_add(_mul(rc, rec1), Float32(0.5))), Float32(N_CAP)), q1)
    )
    nc2 = Int32(
        _mul(cute.math.min(cute.math.floor(_add(_mul(rc, rec2), Float32(0.5))), Float32(N_CAP)), q2)
    )
    R0 = rc * rec0 * (1.0 + MARGIN_REL) + MARGIN_ABS
    R1 = rc * rec1 * (1.0 + MARGIN_REL) + MARGIN_ABS
    R2 = rc * rec2 * (1.0 + MARGIN_REL) + MARGIN_ABS
    e00 = _mul(m00, q0)
    e01 = _mul(m01, q0)
    e02 = _mul(m02, q0)
    e10 = _mul(m10, q1)
    e11 = _mul(m11, q1)
    e12 = _mul(m12, q1)
    e20 = _mul(m20, q2)
    e21 = _mul(m21, q2)
    e22 = _mul(m22, q2)
    cute.arch.sync_threads()
    j = w * 32 + lane
    jc = j if j < N else Int32(0)
    xj = sX[jc]
    yj = sX[jc + NMAXS]
    zj = sX[jc + 2 * NMAXS]
    kj = cutlass.Vector.from_elements((sX[jc + 3 * NMAXS],), dtype=Float32).bitcast(Int32)[0]
    vj = rvalid & (j < N) & (kj == s_i)
    b0 = Float32(0.0)
    b1 = Float32(0.0)
    b2 = Float32(0.0)
    lo0 = Int32(0)
    hi0 = Int32(-1)
    lo1 = Int32(0)
    hi1 = Int32(-1)
    lo2 = Int32(0)
    hi2 = Int32(-1)
    nimg = Int32(0)
    if vj:
        b0, b1, b2, lo0, hi0, lo1, hi1, lo2, hi2 = _pair_geom(
            px,
            py,
            pz,
            xj,
            yj,
            zj,
            v00,
            v01,
            v02,
            v10,
            v11,
            v12,
            v20,
            v21,
            v22,
            m00,
            m01,
            m02,
            m10,
            m11,
            m12,
            m20,
            m21,
            m22,
            q0,
            q1,
            q2,
            R0,
            R1,
            R2,
            nc0,
            nc1,
            nc2,
        )
        for n0 in cutlass.range(lo0, hi0 + 1):
            a0 = Float32(n0)
            for n1 in cutlass.range(lo1, hi1 + 1):
                a1 = Float32(n1)
                p0 = _fma(a1, e10, _mul(a0, e00))
                p1 = _fma(a1, e11, _mul(a0, e01))
                p2 = _fma(a1, e12, _mul(a0, e02))
                for n2 in cutlass.range(lo2, hi2 + 1):
                    a2 = Float32(n2)
                    r0 = _add(b0, _fma(a2, e20, p0))
                    r1 = _add(b1, _fma(a2, e21, p1))
                    r2 = _add(b2, _fma(a2, e22, p2))
                    dd = _add(_add(_mul(r0, r0), _mul(r2, r2)), _mul(r1, r1))
                    if dd < rc2:
                        nimg = nimg + 1
    incl = nimg
    for sft in cutlass.range_constexpr(5):
        off = 1 << sft
        y = cute.arch.shuffle_sync_up(incl, off)
        incl = incl + (y if lane >= off else Int32(0))
    if lane == 31:
        sWc[w] = incl
    cute.arch.sync_threads()
    wc = sWc[lane] if lane < KW else Int32(0)
    woff = cute.arch.warp_redux_sync(wc if lane < w else Int32(0), "add")
    cnt = cute.arch.warp_redux_sync(wc, "add")
    row_c = Int64(rg) * Int64(C)
    slot = woff + incl - nimg
    if nimg > 0:
        kk = Int32(0)
        for n0 in cutlass.range(lo0, hi0 + 1):
            a0 = Float32(n0)
            for n1 in cutlass.range(lo1, hi1 + 1):
                a1 = Float32(n1)
                p0 = _fma(a1, e10, _mul(a0, e00))
                p1 = _fma(a1, e11, _mul(a0, e01))
                p2 = _fma(a1, e12, _mul(a0, e02))
                for n2 in cutlass.range(lo2, hi2 + 1):
                    a2 = Float32(n2)
                    r0 = _add(b0, _fma(a2, e20, p0))
                    r1 = _add(b1, _fma(a2, e21, p1))
                    r2 = _add(b2, _fma(a2, e22, p2))
                    dd = _add(_add(_mul(r0, r0), _mul(r2, r2)), _mul(r1, r1))
                    if dd < rc2:
                        if slot + kk < C:
                            _write_slot(fDisp, fDist, fCol, row_c, slot + kk, r0, r1, r2, dd, j)
                        kk = kk + 1
    a = cnt if cnt < C else C
    _pad_cta(fDisp, fDist, fCol, row_c, a, C, tid, far)
    if tid == 0:
        fCount[Int64(rg)] = cnt


@cute.jit
def _host(
    mPos: cute.Tensor,
    mCell: cute.Tensor,
    mInv: cute.Tensor,
    mPbc: cute.Tensor,
    mAmask: cute.Tensor,
    mSid: cute.Tensor,
    mDisp: cute.Tensor,
    mDist: cute.Tensor,
    mCol: cute.Tensor,
    mCount: cute.Tensor,
    N: Int32,
    NR: Int32,
    C: Int32,
    row0: Int32,
    rc: Float32,
    rc2: Float32,
    far: Float32,
    stream: cuda.CUstream,
):
    N64 = Int64(N)
    NR64 = Int64(NR)
    C64 = Int64(C)
    fPos = cute.make_tensor(mPos.iterator, cute.make_layout(N64 * 3))
    fCell = cute.make_tensor(mCell.iterator, cute.make_layout(N64 * 9))
    fInv = cute.make_tensor(mInv.iterator, cute.make_layout(N64 * 9))
    fPbc = cute.make_tensor(mPbc.iterator, cute.make_layout(N64 * 3))
    fAmask = cute.make_tensor(mAmask.iterator, cute.make_layout(N64))
    fSid = cute.make_tensor(mSid.iterator, cute.make_layout(N64))
    fDisp = cute.make_tensor(mDisp.iterator, cute.make_layout(NR64 * C64 * 3))
    fDist = cute.make_tensor(mDist.iterator, cute.make_layout(NR64 * C64))
    fCol = cute.make_tensor(mCol.iterator, cute.make_layout(NR64 * C64))
    fCount = cute.make_tensor(mCount.iterator, cute.make_layout(NR64))
    _small_kernel(
        fPos,
        fCell,
        fInv,
        fPbc,
        fAmask,
        fSid,
        fDisp,
        fDist,
        fCol,
        fCount,
        N,
        NR,
        C,
        row0,
        rc,
        rc2,
        far,
    ).launch(grid=(NR, 1, 1), block=(NTHR, 1, 1), stream=stream)


_compiled = {}


def _get(kw):
    fn = _compiled.get(kw)
    if fn is None:
        global KW, NMAXS, NTHR
        KW = kw
        NMAXS = 32 * KW
        NTHR = KW * 32
        f32, i32 = cutlass.Float32, cutlass.Int32
        N = cute.SymInt()
        NR = cute.SymInt()
        C = cute.SymInt()

        def fake(dt, shape):
            return make_fake_compact_tensor(
                dt, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=16
            )

        args = (
            fake(f32, (N, 3)),
            fake(f32, (N, 3, 3)),
            fake(f32, (N, 3, 3)),
            fake(f32, (N, 3)),
            fake(i32, (N,)),
            fake(i32, (N,)),
            fake(f32, (NR, C, 3)),
            fake(f32, (NR, C)),
            fake(i32, (NR, C)),
            fake(i32, (NR,)),
            Int32(1),
            Int32(1),
            Int32(32),
            Int32(0),
            Float32(6.0),
            Float32(36.0),
            Float32(12.0),
            make_fake_stream(use_tvm_ffi_env_stream=True),
        )
        fn = cute.compile(_host, *args, options="--enable-tvm-ffi")
        _compiled[kw] = fn
    return fn


def _f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


@torch.no_grad()
def run(pos, cell, inv, pbc, amask, sid, cutoff, C, row0, NR, nbr_disp, nbr_dist, nbr_col, nbr_cnt):
    N = int(amask.shape[0])
    cut = float(cutoff)
    rc2 = _f32(cut * cut)
    far = _f32(2.0 * cut)
    kw = 12 if N <= 128 else (10 if N <= 320 else 11)
    fn = _get(kw)
    fn(
        pos,
        cell,
        inv,
        pbc,
        amask,
        sid,
        nbr_disp,
        nbr_dist,
        nbr_col,
        nbr_cnt,
        N,
        int(NR),
        int(C),
        int(row0),
        cut,
        rc2,
        far,
    )
