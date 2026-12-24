# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed f32x2 arithmetic with a scalar fallback for architectures without it (Hopper / Ampere)."""

import cutlass.cute as cute
import torch
from cutlass import Float32

RN = cute.math.RoundingMode.NEAREST_EVEN


def _scalar() -> bool:
    return torch.cuda.get_device_capability()[0] < 10


def pk_add(a, b):
    if _scalar():
        return (cute.math.add(a[0], b[0], rounding=RN), cute.math.add(a[1], b[1], rounding=RN))
    return cute.arch.add_packed_f32x2(a, b, rnd="rn")


def pk_sub(a, b):
    if _scalar():
        return (cute.math.add(a[0], -b[0], rounding=RN), cute.math.add(a[1], -b[1], rounding=RN))
    return cute.arch.sub_packed_f32x2(a, b, rnd="rn")


FLT_MIN = 1.17549435e-38


@cute.jit
def _flush(x):
    """Flush-to-zero on one f32: a subnormal becomes a zero of the same sign (x * 0 keeps the sign), normals / zeros / inf / NaN pass."""
    keep = Float32(1.0) if cute.arch.fmax(x, -x) >= Float32(FLT_MIN) else Float32(0.0)
    return x * keep


def pk_mul(a, b, ftz=False):
    """Packed mul."""
    if _scalar():
        if ftz:
            a, b = (_flush(a[0]), _flush(a[1])), (_flush(b[0]), _flush(b[1]))
            r = (cute.math.mul(a[0], b[0], rounding=RN), cute.math.mul(a[1], b[1], rounding=RN))
            return (_flush(r[0]), _flush(r[1]))
        return (cute.math.mul(a[0], b[0], rounding=RN), cute.math.mul(a[1], b[1], rounding=RN))
    if ftz:
        return cute.arch.mul_packed_f32x2(a, b, rnd="rn", ftz=True)
    return cute.arch.mul_packed_f32x2(a, b, rnd="rn")


def pk_fma(a, b, c):
    if _scalar():
        return (
            cute.math.fma(a[0], b[0], c[0], rounding=RN),
            cute.math.fma(a[1], b[1], c[1], rounding=RN),
        )
    return cute.arch.fma_packed_f32x2(a, b, c, rnd="rn")


def wfmin(v):
    """Warp-wide f32 min: ``redux.f32`` on sm_100+ (unchanged IR), else a shuffle butterfly + fmin (exact on finite values)."""
    if _scalar():
        for o in range(5):
            v = cute.arch.fmin(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> o))
        return v
    return cute.arch.warp_redux_sync(v, "fmin")


def wfmax(v):
    """Warp-wide f32 max, as :func:`wfmin`."""
    if _scalar():
        for o in range(5):
            v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> o))
        return v
    return cute.arch.warp_redux_sync(v, "fmax")
