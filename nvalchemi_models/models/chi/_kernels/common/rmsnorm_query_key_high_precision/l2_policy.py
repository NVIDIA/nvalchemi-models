# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# L2 cache policies of the row loads / stores (shared by the row and gain-gradient kernels).
#
# Every row input is read exactly once, every output written once. The row kernels pass an explicit L2 cache policy
# (the createpolicy.fractional encodings, fraction 1.0) on their 16 / 32-byte row loads and stores, in two phases
# selected per chunk at run time: the bulk of the rows (phase 0) and the rows from `pth` on (phase 1, the last
# `tail` output bytes). Outputs are stored evict-last (they stay L2 resident for the consumer kernel instead of
# displacing the input stream); in phase 1 the inputs are also loaded evict-first, so the outputs written last are
# the lines the L2 keeps.
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int64  # noqa: F401

_GMEM = cute.AddressSpace.gmem

POL_NORMAL = 0x1000000000000000
POL_FIRST = 0x12F0000000000000
POL_LAST = 0x14F0000000000000

# entry -> (phase-0 load, phase-0 store, phase-1 load, phase-1 store, phase-1 output bytes)
L2POL = {e: (POL_NORMAL, POL_LAST, POL_FIRST, POL_LAST, 80 << 20) for e in (1, 2, 3, 4)}
# entry + 10: a kernel followed by another launch of the same run(): its outputs are
# written back during the following kernels anyway, so no evict-first tail phase (the inputs keep normal priority)
L2POL.update({e + 10: (POL_NORMAL, POL_LAST, POL_NORMAL, POL_LAST, 0) for e in (1, 2, 3, 4)})
_OUT_BYTES = {1: 4, 2: 4, 3: 4, 4: 8}  # output bytes per row element
_OUT_BYTES.update({e + 10: _OUT_BYTES[e] for e in (1, 2, 3, 4)})


def _fv(addr, eoff, n, align):
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _bv(addr, eoff, n, align):
    p = cute.make_ptr(Float32, addr + eoff * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(p, cute.make_layout((n,)))


def _g2r(dtype, bits):
    return cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), dtype, num_bits_per_copy=bits)


def _r2g(dtype, bits):
    return cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), dtype, num_bits_per_copy=bits)


def select(row, pth, p0, p1):
    """The policy of a chunk starting at head row `row`."""
    return Int64(cutlass.select_(row >= pth, p1, p0))


def ld8f(f, addr, eoff, a32, pol):
    """f (8,) fp32 <- 8 fp32 at element offset eoff (32-byte aligned: one vector; else two 16-byte vectors)."""
    if a32:
        cute.copy(_g2r(Float32, 256), _fv(addr, eoff, 8, 32), f, cache_policy=pol)
    else:
        cute.copy(
            _g2r(Float32, 128),
            _fv(addr, eoff, 4, 16),
            cute.local_tile(f, (4,), (0,)),
            cache_policy=pol,
        )
        cute.copy(
            _g2r(Float32, 128),
            _fv(addr, eoff + 4, 4, 16),
            cute.local_tile(f, (4,), (1,)),
            cache_policy=pol,
        )


def ld8b(f, addr, eoff, pol):
    """f (8,) bf16 <- 8 bf16 at element offset eoff (one 16-byte vector)."""
    cute.copy(_g2r(Float32, 256), _bv(addr, eoff, 8, 32), f, cache_policy=pol)


def st8f(f, addr, eoff, a32, pol):
    if a32:
        cute.copy(_r2g(Float32, 256), f, _fv(addr, eoff, 8, 32), cache_policy=pol)
    else:
        cute.copy(
            _r2g(Float32, 128),
            cute.local_tile(f, (4,), (0,)),
            _fv(addr, eoff, 4, 16),
            cache_policy=pol,
        )
        cute.copy(
            _r2g(Float32, 128),
            cute.local_tile(f, (4,), (1,)),
            _fv(addr, eoff + 4, 4, 16),
            cache_policy=pol,
        )


def st8b(f, addr, eoff, pol):
    cute.copy(_r2g(Float32, 256), f, _bv(addr, eoff, 8, 32), cache_policy=pol)


def pols(entry, dh, row, S):
    """(load policy, store policy) of the rows from `row` on, of a launch over S head rows (compile-time policy
    table, run-time phase)."""
    lp0, sp0, lp1, sp1, tail = L2POL[entry]
    rows = tail // (dh * _OUT_BYTES[entry]) if tail > 0 else 0
    if rows == 0 or (lp0 == lp1 and sp0 == sp1):
        return Int64(lp0), Int64(sp0)
    ph1 = row >= S - rows
    return (
        Int64(cutlass.select_(ph1, Int64(lp1), Int64(lp0))),
        Int64(cutlass.select_(ph1, Int64(sp1), Int64(sp0))),
    )
