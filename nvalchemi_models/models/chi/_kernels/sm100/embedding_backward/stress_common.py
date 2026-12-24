# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cutlass.cute as cute
from cutlass import Float32, Int32

SINGULAR_TOL = 1e-6
VOL_MIN = 1e-12


@cute.jit
def stress_rv(cell: cute.Tensor, s: Int32) -> Float32:
    a0 = cell[s * 9]
    a1 = cell[s * 9 + 1]
    a2 = cell[s * 9 + 2]
    b0 = cell[s * 9 + 3]
    b1 = cell[s * 9 + 4]
    b2 = cell[s * 9 + 5]
    c0 = cell[s * 9 + 6]
    c1 = cell[s * 9 + 7]
    c2 = cell[s * 9 + 8]
    det = a0 * (b1 * c2 - b2 * c1) + a1 * (b2 * c0 - b0 * c2) + a2 * (b0 * c1 - b1 * c0)
    adet = cute.arch.fmax(det, -det)
    rv = Float32(0.0)
    if adet != Float32(0.0):
        la = cute.math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
        lb = cute.math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
        lc = cute.math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        scale = cute.arch.fmax(la * lb * lc, Float32(SINGULAR_TOL))
        rv = Float32(1.0) / cute.arch.fmax(adet, Float32(VOL_MIN))
        if adet / scale < Float32(SINGULAR_TOL):
            rv = Float32(0.0)
    return rv


@cute.jit
def put_stress(
    cell: cute.Tensor,
    stress: cute.Tensor,
    s: Int32,
    xx: Float32,
    yy: Float32,
    zz: Float32,
    yz: Float32,
    xz: Float32,
    xy: Float32,
):
    rv = stress_rv(cell, s)
    o0 = xx * rv
    o1 = yy * rv
    o2 = zz * rv
    o3 = yz * rv
    o4 = xz * rv
    o5 = xy * rv
    if rv == Float32(0.0):
        o0 = Float32(0.0)
        o1 = Float32(0.0)
        o2 = Float32(0.0)
        o3 = Float32(0.0)
        o4 = Float32(0.0)
        o5 = Float32(0.0)
    stress[s * 6] = o0
    stress[s * 6 + 1] = o1
    stress[s * 6 + 2] = o2
    stress[s * 6 + 3] = o3
    stress[s * 6 + 4] = o4
    stress[s * 6 + 5] = o5


@cute.jit
def add_stress_rv(
    stress: cute.Tensor,
    s: Int32,
    rv: Float32,
    xx: Float32,
    yy: Float32,
    zz: Float32,
    yz: Float32,
    xz: Float32,
    xy: Float32,
):
    if rv != Float32(0.0):
        o0 = xx * rv
        o1 = yy * rv
        o2 = zz * rv
        o3 = yz * rv
        o4 = xz * rv
        o5 = xy * rv
        base = s * 6
        off4 = base
        off2 = base + 4
        a0 = o0
        a1 = o1
        a2 = o2
        a3 = o3
        b0 = o4
        b1 = o5
        if s % 2 != 0:
            off4 = base + 2
            off2 = base
            a0 = o2
            a1 = o3
            a2 = o4
            a3 = o5
            b0 = o0
            b1 = o1
        v4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        v2 = cute.make_rmem_tensor(cute.make_layout(2), Float32)
        v4[0] = a0
        v4[1] = a1
        v4[2] = a2
        v4[3] = a3
        v2[0] = b0
        v2[1] = b1
        cute.arch.atomic_add(stress.iterator + off4, v4.load(), scope="gpu")
        cute.arch.atomic_add(stress.iterator + off2, v2.load(), scope="gpu")
