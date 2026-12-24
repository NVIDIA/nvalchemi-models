# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aligned AoS band accesses shared by both dense tile classes."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64
from cutlass.experimental import primitives as prims


@cute.jit
def band_ptr(t: cute.Tensor, off: Int64):
    return cute.make_ptr(Float32, t.iterator.toint() + off * Int64(4), t.memspace, assumed_align=8)


@cute.jit
def add_band(t: cute.Tensor, off: Int64, dt: Float32, db: Float32):
    frag = cute.make_rmem_tensor(cute.make_layout(2), Float32)
    frag[0] = dt
    frag[1] = db
    cute.arch.atomic_add(band_ptr(t, off), frag.load(), sem="relaxed", scope="gpu")


@cute.jit
def load_band4(t: cute.Tensor, off: Int64):
    ptr = cute.make_ptr(Float32, t.iterator.toint() + off * Int64(4), t.memspace, assumed_align=32)
    frag = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    v8 = prims.load_ext(ptr, dtype=Float32, count=8, cache_modifier=prims.LoadCacheModifier.CG)
    for e in cutlass.range_constexpr(8):
        frag[e] = v8[e]
    return frag
