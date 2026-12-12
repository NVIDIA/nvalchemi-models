# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-neutral three-piece BF16 decomposition for FastF32."""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims


@cutlass.dsl_user_op
def split_fp32(
    value: cutlass.Float32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> tuple[cutlass.BFloat16, cutlass.BFloat16, cutlass.BFloat16]:
    """Return the leading, residual, and tiny BF16 pieces using RNE casts."""
    big = value.to(cutlass.BFloat16, loc=loc, ip=ip)
    residual1 = value - big.to(cutlass.Float32, loc=loc, ip=ip)
    small = residual1.to(cutlass.BFloat16, loc=loc, ip=ip)
    residual2 = residual1 - small.to(cutlass.Float32, loc=loc, ip=ip)
    tiny = residual2.to(cutlass.BFloat16, loc=loc, ip=ip)
    return big, small, tiny


@cutlass.dsl_user_op
def split_fp32_pair(
    value0: cutlass.Float32,
    value1: cutlass.Float32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> tuple[
    cutlass.BFloat16,
    cutlass.BFloat16,
    cutlass.BFloat16,
    cutlass.BFloat16,
    cutlass.BFloat16,
    cutlass.BFloat16,
]:
    """Decompose two FP32 values with non-saturating packed BF16x2 RNE casts."""
    # The converter consumes high then low and returns low then high. Do not
    # use the satfinite architectural convenience conversion: scalar RNE
    # rounds the leading piece to infinity at the BF16 overflow boundary.
    values = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    values[0] = value1
    values[1] = value0
    values_ssa = values.load()
    big = prims.convert(values_ssa, cutlass.BFloat16, rnd="rn", sat=None, loc=loc, ip=ip)
    big_word = big.bitcast(cutlass.Uint32)[0]
    big_float0 = (big_word << cutlass.Uint32(16)).bitcast(cutlass.Float32)
    big_float1 = (big_word & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)

    residual1 = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    residual1[0] = value1 - big_float1
    residual1[1] = value0 - big_float0
    residual1_ssa = residual1.load()
    small = prims.convert(residual1_ssa, cutlass.BFloat16, rnd="rn", sat=None, loc=loc, ip=ip)
    small_word = small.bitcast(cutlass.Uint32)[0]
    small_float0 = (small_word << cutlass.Uint32(16)).bitcast(cutlass.Float32)
    small_float1 = (small_word & cutlass.Uint32(0xFFFF0000)).bitcast(cutlass.Float32)

    residual2 = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    residual2[0] = residual1_ssa[0] - small_float1
    residual2[1] = residual1_ssa[1] - small_float0
    tiny = prims.convert(residual2.load(), cutlass.BFloat16, rnd="rn", sat=None, loc=loc, ip=ip)
    return big[0], big[1], small[0], small[1], tiny[0], tiny[1]


@cute.jit
def split_fp32_vector(value):
    """Split an FP32 register vector using three RNE residual conversions."""
    p0 = value.to(cutlass.BFloat16)
    residual1 = value - p0.to(cutlass.Float32)
    p1 = residual1.to(cutlass.BFloat16)
    p2 = (residual1 - p1.to(cutlass.Float32)).to(cutlass.BFloat16)
    return p0, p1, p2


@cute.jit
def split_fp32_fragment(
    source: cute.Tensor,
    p0: cute.Tensor,
    p1: cute.Tensor,
    p2: cute.Tensor,
) -> None:
    """Fill even-sized register fragments in packed-pair traversal order.

    Source and destination fragments must share shape and contain an even
    number of elements.
    """
    for pair_idx in cutlass.range_constexpr(cute.size(p0) // 2):
        value_idx0 = pair_idx * 2
        value_idx1 = value_idx0 + 1
        fragment_coord0 = cute.idx2crd(value_idx0, p0.shape)
        fragment_coord1 = cute.idx2crd(value_idx1, p0.shape)
        p00, p01, p10, p11, p20, p21 = split_fp32_pair(
            source[fragment_coord0], source[fragment_coord1]
        )
        p0[fragment_coord0] = p00
        p0[fragment_coord1] = p01
        p1[fragment_coord0] = p10
        p1[fragment_coord1] = p11
        p2[fragment_coord0] = p20
        p2[fragment_coord1] = p21


__all__ = ("split_fp32", "split_fp32_pair", "split_fp32_vector", "split_fp32_fragment")
