# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H) of the Chi v3 list-attention backward, CuTe DSL on B300."""

import cutlass
import cutlass.cute as cute
import torch  # noqa: F401
from cutlass import Float32, Int32, Int64

DH_ = 128
BK = 64
BQ = 64
NT = 512
TX = 32
TY = 16
KQ = BK // TX
KR = BK // TY
QR = BQ // TY
DV = DH_ // (TX * 4)
RS_ = 4
KS_ = 8
LD = DH_ + 4
LDP = BK + 4
TRW_MAX = 512
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
LIST_EPS = 1e-12
CSR_TILE = 128


@cute.jit
def ld(t: cute.Tensor, off):
    return (t.iterator + off).load()


@cute.jit
def st(t: cute.Tensor, off, v):
    (t.iterator + off).store(v)


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def ld4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)), frag)


@cute.jit
def st4(t: cute.Tensor, off, frag: cute.Tensor):
    cute.autovec_copy(frag, cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)))


@cute.jit
def st4z(t: cute.Tensor, off, frag: cute.Tensor):
    zst = cute.make_copy_atom(
        cute.nvgpu.CopyR2GOp(),
        Float32,
        num_bits_per_copy=128,
        store_cache_mode=cute.nvgpu.StoreCacheMode.STREAMING,
    )
    cute.copy(zst, frag, cute.make_tensor(gptr(t, off, Float32, 16), cute.make_layout(4)))


@cute.jit
def block_ranges(
    s_r: cute.Tensor, ok, sd: Int32, px: Float32, py: Float32, pz: Float32, wi: Int32, lane: Int32
):
    """Per warp (warps 0 / 1 of a 64-entry block): [min sid, max sid] and the bounding box of the live entries -> s_r[8 wi .. 8 wi + 7] = (min sid, max sid, lo x, lo y, lo z, hi x, hi y, hi z); an empty warp gives min > max."""
    vals = [
        Float32(sd) if ok else Float32(3e38),
        Float32(sd) if ok else Float32(-3e38),
        px if ok else Float32(3e38),
        py if ok else Float32(3e38),
        pz if ok else Float32(3e38),
        px if ok else Float32(-3e38),
        py if ok else Float32(-3e38),
        pz if ok else Float32(-3e38),
    ]
    for o in cutlass.range_constexpr(5):
        for c in cutlass.range_constexpr(8):
            if cutlass.const_expr(c in (0, 2, 3, 4)):
                vals[c] = cute.arch.fmin(vals[c], cute.arch.shuffle_sync_bfly(vals[c], 1 << o))
            else:
                vals[c] = cute.arch.fmax(vals[c], cute.arch.shuffle_sync_bfly(vals[c], 1 << o))
    if lane == 0:
        for c in cutlass.range_constexpr(8):
            s_r[wi * 8 + c] = vals[c]


_COMPILED = {}
_MAX_FLAT_EXTENT = (1 << 31) - 1
_I32_MAX = (1 << 31) - 1
_TARGS = (
    [(Float32, 16)] * 6
    + [(Float32, 4), (Int32, 4), (Int32, 4), (Float32, 4), (Float32, 4), (Int32, 4), (Int32, 4)]
    + [(Float32, 16)] * 3
    + [(Float32, 4), (Float32, 4), (Float32, 4)]
)
_NSTRIDES = 21


def _bit(k):
    return Int32((1 << k) if k < 31 else -(1 << 31))


@cute.jit
def key_match64(s_ks: cute.Tensor, rs: Int32):
    """Bits (keys 0-31, keys 32-63) of the 64-key block whose sample id EQUALS ``rs`` (``rs < 0``: none)."""
    m0 = Int32(0)
    m1 = Int32(0)
    if rs >= 0:
        for k4 in cutlass.range_constexpr(16):
            v4 = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            cute.autovec_copy(
                cute.make_tensor(gptr(s_ks, Int32(4 * k4), Int32, 16), cute.make_layout(4)), v4
            )
            for t in cutlass.range_constexpr(4):
                k = 4 * k4 + t
                if v4[t] == rs:
                    if cutlass.const_expr(k < 32):
                        m0 = m0 | _bit(k)
                    else:
                        m1 = m1 | _bit(k - 32)
    return m0, m1


@cute.jit
def warp_or(v: Int32):
    for o in cutlass.range_constexpr(5):
        v = v | cute.arch.shuffle_sync_bfly(v, 1 << o)
    return v


@cute.jit
def _hibits(x: Int32):
    """Index of the highest set bit + 1 (0 for x == 0)."""
    s = x | (x >> 1)
    s = s | (s >> 2)
    s = s | (s >> 4)
    s = s | (s >> 8)
    s = s | (s >> 16)
    return cute.arch.popc(s)


@cute.jit
def mask_span64(m0: Int32, m1: Int32):
    """[first, last + 1) of the set bits of the 64-bit mask (m1:m0); (64, 0) when empty."""
    lo = Int32(64)
    hi = Int32(0)
    if m0 != 0:
        lo = cute.arch.popc((m0 & -m0) - Int32(1))
    elif m1 != 0:
        lo = Int32(32) + cute.arch.popc((m1 & -m1) - Int32(1))
    if m1 != 0:
        hi = Int32(32) + _hibits(m1)
    elif m0 != 0:
        hi = _hibits(m0)
    return lo, hi
