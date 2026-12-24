# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dense head group's tile-pair CSR (``tile_csr.build_tile_csr``, method ``dense``) as ONE CuTe DSL launch."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

__all__ = ["T_MAX", "available", "run", "supports", "tile_csr"]

NT = 1024
NW = NT // 32
T_MAX = 4096
EMPTY_SMIN = 1 << 30
RN = cute.math.RoundingMode.NEAREST_EVEN


@cute.jit
def _warp_incl_scan(v: Int32, lane: Int32) -> Int32:
    for o in cutlass.range_constexpr(5):
        nb = cute.arch.shuffle_sync_up(v, offset=1 << o)
        if lane >= (1 << o):
            v = v + nb
    return v


@cute.jit
def _gap(lo_a: Float32, hi_a: Float32, lo_b: Float32, hi_b: Float32) -> Float32:
    """``max(max(lo_a - hi_b, 0), max(lo_b - hi_a, 0))``: torch's clamp_min / maximum (no NaN reaches here)."""
    g1 = lo_a - hi_b
    if g1 < Float32(0.0):
        g1 = Float32(0.0)
    g2 = lo_b - hi_a
    if g2 < Float32(0.0):
        g2 = Float32(0.0)
    g = g1
    if g2 > g1:
        g = g2
    return g


@cute.jit
def _keep(
    mF: cute.Tensor,
    mI: cute.Tensor,
    b: Int32,
    c: Int32,
    rlo0: Float32,
    rlo1: Float32,
    rlo2: Float32,
    rhi0: Float32,
    rhi1: Float32,
    rhi2: Float32,
    rsmin: Int32,
    rsmax: Int32,
    cutoff: Float32,
) -> Int32:
    """1 when the row tile (box ``rlo / rhi``, samples ``[rsmin, rsmax]``) and column tile ``c`` of pack ``b`` are listed: the torch builder's test, rounding for rounding."""
    keep = Int32(0)
    if rsmin <= mI[b, c, 1]:
        if mI[b, c, 0] <= rsmax:
            gx = _gap(rlo0, rhi0, mF[b, c, 0], mF[b, c, 3])
            gy = _gap(rlo1, rhi1, mF[b, c, 1], mF[b, c, 4])
            gz = _gap(rlo2, rhi2, mF[b, c, 2], mF[b, c, 5])
            sx = cute.math.mul(gx, gx, rounding=RN)
            sy = cute.math.mul(gy, gy, rounding=RN)
            sz = cute.math.mul(gz, gz, rounding=RN)
            d = cute.math.sqrt(
                cute.math.add(cute.math.add(sx, sz, rounding=RN), sy, rounding=RN), rounding=RN
            )
            if d < cutoff:
                keep = Int32(1)
    return keep


@cute.kernel
def _tile_csr_kernel(
    mPos: cute.Tensor,
    mAm: cute.Tensor,
    mSid: cute.Tensor,
    mDl: cute.Tensor,
    mRp: cute.Tensor,
    mCols: cute.Tensor,
    mF: cute.Tensor,
    mI: cute.Tensor,
    mBits: cute.Tensor,
    N: Int32,
    T: Int32,
    cutoff: Float32,
    TILE: cutlass.Constexpr[int],
):
    b, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()

    smem = cutlass.utils.SmemAllocator()
    sCnt = smem.allocate_tensor(Int32, cute.make_layout(T_MAX), byte_alignment=16)
    sOff = smem.allocate_tensor(Int32, cute.make_layout(T_MAX + 1), byte_alignment=16)

    for t in cutlass.range(warp, T, NW):
        lo0 = Float32(float("inf"))
        lo1 = Float32(float("inf"))
        lo2 = Float32(float("inf"))
        hi0 = Float32(float("-inf"))
        hi1 = Float32(float("-inf"))
        hi2 = Float32(float("-inf"))
        smin = Int32(EMPTY_SMIN)
        smax = Int32(-1)
        for k in cutlass.range_constexpr(TILE // 32):
            i = t * TILE + k * 32 + lane
            if i < N:
                if mAm[b, i] != Int32(0):
                    if mDl[b, i] > Int32(0):
                        x = mPos[b, i, 0]
                        y = mPos[b, i, 1]
                        z = mPos[b, i, 2]
                        s = mSid[b, i]
                        if x < lo0:
                            lo0 = x
                        if y < lo1:
                            lo1 = y
                        if z < lo2:
                            lo2 = z
                        if x > hi0:
                            hi0 = x
                        if y > hi1:
                            hi1 = y
                        if z > hi2:
                            hi2 = z
                        if s < smin:
                            smin = s
                        if s > smax:
                            smax = s
        for o in cutlass.range_constexpr(5):
            v = cute.arch.shuffle_sync_bfly(lo0, offset=16 >> o)
            if v < lo0:
                lo0 = v
            v = cute.arch.shuffle_sync_bfly(lo1, offset=16 >> o)
            if v < lo1:
                lo1 = v
            v = cute.arch.shuffle_sync_bfly(lo2, offset=16 >> o)
            if v < lo2:
                lo2 = v
            v = cute.arch.shuffle_sync_bfly(hi0, offset=16 >> o)
            if v > hi0:
                hi0 = v
            v = cute.arch.shuffle_sync_bfly(hi1, offset=16 >> o)
            if v > hi1:
                hi1 = v
            v = cute.arch.shuffle_sync_bfly(hi2, offset=16 >> o)
            if v > hi2:
                hi2 = v
            w = cute.arch.shuffle_sync_bfly(smin, offset=16 >> o)
            if w < smin:
                smin = w
            w = cute.arch.shuffle_sync_bfly(smax, offset=16 >> o)
            if w > smax:
                smax = w
        if lane == 0:
            mF[b, t, 0] = lo0
            mF[b, t, 1] = lo1
            mF[b, t, 2] = lo2
            mF[b, t, 3] = hi0
            mF[b, t, 4] = hi1
            mF[b, t, 5] = hi2
            mI[b, t, 0] = smin
            mI[b, t, 1] = smax
    cute.arch.sync_threads()

    for a in cutlass.range(warp, T, NW):
        rlo0 = mF[b, a, 0]
        rlo1 = mF[b, a, 1]
        rlo2 = mF[b, a, 2]
        rhi0 = mF[b, a, 3]
        rhi1 = mF[b, a, 4]
        rhi2 = mF[b, a, 5]
        rsmin = mI[b, a, 0]
        rsmax = mI[b, a, 1]
        cnt = Int32(0)
        for c0 in cutlass.range(0, T, 32):
            c = c0 + lane
            kp = Int32(0)
            if c < T:
                kp = _keep(mF, mI, b, c, rlo0, rlo1, rlo2, rhi0, rhi1, rhi2, rsmin, rsmax, cutoff)
            bal = cute.arch.vote_ballot_sync(kp != Int32(0))
            if lane == 0:
                mBits[b, a, c0 >> 5] = Int32(bal)
            cnt = cnt + cute.arch.popc(bal)
        if lane == 0:
            sCnt[a] = cnt
    cute.arch.sync_threads()

    if warp == 0:
        carry = Int32(0)
        for ch in cutlass.range(0, T, 32):
            a = ch + lane
            v = Int32(0)
            if a < T:
                v = sCnt[a]
            inc = _warp_incl_scan(v, lane)
            if a < T:
                sOff[a] = carry + inc - v
                mRp[b, a + 1] = carry + inc
            carry = carry + cute.arch.shuffle_sync(inc, 31)
        if lane == 0:
            sOff[T] = carry
            mRp[b, 0] = Int32(0)
    cute.arch.sync_threads()

    lt = cute.arch.lanemask_lt()
    for a in cutlass.range(warp, T, NW):
        wpos = sOff[a]
        for c0 in cutlass.range(0, T, 32):
            bal = mBits[b, a, c0 >> 5]
            if (bal >> lane) & Int32(1) != Int32(0):
                mCols[b, wpos + cute.arch.popc(bal & lt)] = c0 + lane
            wpos = wpos + cute.arch.popc(bal)

    nnz = sOff[T]
    for k in cutlass.range(nnz + tid, T * T, NT):
        mCols[b, k] = Int32(-1)


def _make_host(TILE: int):
    @cute.jit
    def host(
        mPos: cute.Tensor,
        mAm: cute.Tensor,
        mSid: cute.Tensor,
        mDl: cute.Tensor,
        mRp: cute.Tensor,
        mCols: cute.Tensor,
        mF: cute.Tensor,
        mI: cute.Tensor,
        mBits: cute.Tensor,
        P: Int32,
        N: Int32,
        T: Int32,
        cutoff: Float32,
        stream,
    ):
        _tile_csr_kernel(
            mPos, mAm, mSid, mDl, mRp, mCols, mF, mI, mBits, N, T, cutoff, TILE
        ).launch(grid=[P, 1, 1], block=[NT, 1, 1], stream=stream)

    return host


_CACHE: dict = {}


def _compiled(tile: int):
    fn = _CACHE.get(tile)
    if fn is None:
        p, n, t, t1, tt, w = (cute.sym_int() for _ in range(6))
        fpos = make_fake_tensor(Float32, (p, n, 3), stride=(n * 3, 3, 1), assumed_align=4)
        fam = make_fake_tensor(Int32, (p, n), stride=(n, 1), assumed_align=4)
        fsid = make_fake_tensor(Int32, (p, n), stride=(n, 1), assumed_align=4)
        fdl = make_fake_tensor(Int32, (p, n), stride=(n, 1), assumed_align=4)
        frp = make_fake_tensor(Int32, (p, t1), stride=(t1, 1), assumed_align=4)
        fcols = make_fake_tensor(Int32, (p, tt), stride=(tt, 1), assumed_align=4)
        ff = make_fake_tensor(Float32, (p, t, 6), stride=(t * 6, 6, 1), assumed_align=4)
        fi = make_fake_tensor(Int32, (p, t, 2), stride=(t * 2, 2, 1), assumed_align=4)
        fb = make_fake_tensor(Int32, (p, t, w), stride=(t * w, w, 1), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host(tile), fpos, fam, fsid, fdl, frp, fcols, ff, fi, fb, Int32(1), Int32(1), Int32(1), Float32(1.0),
            stream, options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[tile] = fn
    return fn


def available() -> bool:
    """The DSL imported (this module did) and a CUDA device is present."""
    return torch.cuda.is_available()


def supports(
    pos: torch.Tensor,
    amask: torch.Tensor,
    sid: torch.Tensor,
    dense_live: torch.Tensor,
    tile: int = 128,
) -> bool:
    """Whether :func:`tile_csr` takes these inputs (else the caller runs the torch builder)."""
    if pos.dim() != 3 or not pos.is_cuda:
        return False
    p, n = int(pos.shape[0]), int(pos.shape[1])
    t = (n + tile - 1) // tile if tile > 0 else 0
    return (
        pos.dtype == torch.float32
        and tuple(pos.shape) == (p, n, 3)
        and all(
            x.dtype == torch.int32 and tuple(x.shape) == (p, n) and x.is_cuda and x.is_contiguous()
            for x in (amask, sid, dense_live)
        )
        and pos.is_contiguous()
        and tile > 0
        and tile % 32 == 0
        and tile <= 1024
        and 0 < t <= T_MAX
        and p > 0
        and p * max(t * t, n * 3) < 2**31
    )


def run(
    pos, amask, sid, dense_live, cutoff: float, rowptr, cols, fbox, ibox, bits, tile: int = 128
) -> None:
    """Destination-passing entry (shapes in the module docstring)."""
    if not supports(pos, amask, sid, dense_live, tile):
        raise ValueError(
            f"tile_csr: unsupported inputs (pos {tuple(pos.shape)} {pos.dtype}, amask {amask.dtype}, sid {sid.dtype}, "
            f"dense_live {dense_live.dtype}, tile {tile}; see supports())"
        )
    p, n = int(pos.shape[0]), int(pos.shape[1])
    t = (n + tile - 1) // tile
    for name, x, dt, shape in (
        ("rowptr", rowptr, torch.int32, (p, t + 1)),
        ("cols", cols, torch.int32, (p, t * t)),
        ("fbox", fbox, torch.float32, (p, t, 6)),
        ("ibox", ibox, torch.int32, (p, t, 2)),
        ("bits", bits, torch.int32, (p, t, (t + 31) // 32)),
    ):
        if (
            x.dtype != dt
            or tuple(x.shape) != shape
            or not x.is_contiguous()
            or x.device != pos.device
        ):
            raise ValueError(
                f"tile_csr: {name} must be a contiguous {shape} {dt} tensor on {pos.device}"
            )
    _compiled(int(tile))(
        pos, amask, sid, dense_live, rowptr, cols, fbox, ibox, bits, p, n, t, float(cutoff)
    )


def tile_csr(pos, amask, sid, dense_live, cutoff: float, tile: int = 128):
    """Allocating wrapper: ``(rowptr (P, T + 1), cols (P, T * T))`` int32."""
    p, n = int(pos.shape[0]), int(pos.shape[1])
    t = (n + tile - 1) // tile
    dev = pos.device
    rowptr = torch.empty((p, t + 1), dtype=torch.int32, device=dev)
    cols = torch.empty((p, t * t), dtype=torch.int32, device=dev)
    fbox = torch.empty((p, t, 6), dtype=torch.float32, device=dev)
    ibox = torch.empty((p, t, 2), dtype=torch.int32, device=dev)
    bits = torch.empty((p, t, (t + 31) // 32), dtype=torch.int32, device=dev)
    run(pos, amask, sid, dense_live, cutoff, rowptr, cols, fbox, ibox, bits, tile)
    return rowptr, cols
