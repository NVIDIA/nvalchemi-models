# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 partial sums shared by the matched radial-FC3 kernels."""

import cutlass
import cutlass.cute as cute


@cute.jit
def add_partial(total: cute.Tensor, partial: cute.Tensor):
    """Call only after all WGMMA writers of partial have retired."""
    for index in cutlass.range_constexpr(cute.size(total)):
        total[index] = cute.math.add(
            total[index],
            partial[index],
            rounding=cute.math.RoundingMode.NEAREST_EVEN,
            ftz=False,
        )


# Fixed-scale calls use 256 for both operands. Row-scaled calls use the
# producer scale for the live operand and supply their own correction factor.
PRODUCT_UNSCALE = 2.0**-16


def split_scaled_fp16(values, scale=256.0):
    scaled = values * cutlass.Float32(scale)
    leading = scaled.to(cutlass.Float16)
    return leading, (scaled - leading.to(cutlass.Float32)).to(cutlass.Float16)


@cute.jit
def store_row_max_bits(maxima, row, value, lane, lanes: cutlass.Constexpr):
    """Merge this visitor's disjoint channel subset into its warp-owned row.

    The existing full-VG handoff barrier separates updates from different
    visitors. Within one VG, steps own disjoint rows; only one lane writes
    each reduced value. Positive FP32 bit ordering retains nonfinite inputs.
    """
    if cutlass.const_expr(lanes == 8):
        for bit in cutlass.range_constexpr(3):
            other = cute.arch.shuffle_sync_bfly(value, offset=1 << bit)
            value = cutlass.max(value, other)
    else:
        # Both reductions execute in every lane with the default full mask.
        # Magnitude bits are nonnegative, so zero excludes the other row.
        lower = value if lane < 16 else cutlass.Int32(0)
        upper = cutlass.Int32(0) if lane < 16 else value
        lower = cute.arch.warp_redux_sync(lower, kind="max")
        upper = cute.arch.warp_redux_sync(upper, kind="max")
        value = lower if lane < 16 else upper
    if lane % lanes == 0:
        maxima[row] = cutlass.max(maxima[row], value)


@cute.jit
def merge_owned_row_max_bits(maxima, row, value, lane, lanes: cutlass.Constexpr):
    """Merge one visitor into the register owned by each of this warp's rows.

    Lanes 0..15 retain rows 0..15 across all visitors. Every lane participates
    in the full-mask collectives; the final predicate only guards a register
    update. The unchanged shared-memory helper remains available to N64.
    """
    row_base = (row & cutlass.Int32(15)) - lane // lanes
    delta = lane - row_base
    if cutlass.const_expr(lanes == 8):
        for bit in cutlass.range_constexpr(3):
            other = cute.arch.shuffle_sync_bfly(value, offset=1 << bit)
            value = cutlass.max(value, other)
        value = cute.arch.shuffle_sync(value, (delta & cutlass.Int32(3)) * 8)
    else:
        lower = value if lane < 16 else cutlass.Int32(0)
        upper = cutlass.Int32(0) if lane < 16 else value
        lower = cute.arch.warp_redux_sync(lower, kind="max")
        upper = cute.arch.warp_redux_sync(upper, kind="max")
        value = lower if (delta & cutlass.Int32(1)) == 0 else upper
    if delta.bitcast(cutlass.Uint32) < cutlass.Uint32(32 // lanes):
        maxima[0] = cutlass.max(maxima[0], value)


@cute.jit
def rescale_rows(acc: cute.Tensor, factor0, factor1):
    """Correct the two rows of a public m64n128 FP32 accumulator."""
    for column in cutlass.range_constexpr(16):
        for row in cutlass.range_constexpr(2):
            factor = factor0 if row == 0 else factor1
            part = acc[((None, row, column), 0, 0)]
            part.store(part.load() * factor)


@cute.jit
def add_scaled_partial(total: cute.Tensor, partial: cute.Tensor, factor0, factor1):
    """Correct a retired native K32 partial before the existing FP32 fold.

    Each 128-channel radial group has its own row scale. The accumulator
    remains in original units across groups; no additional wait is needed.
    """
    for column in cutlass.range_constexpr(16):
        for row in cutlass.range_constexpr(2):
            factor = factor0 if row == 0 else factor1
            for adjacent in cutlass.range_constexpr(2):
                index = ((adjacent, row, column), 0, 0)
                total[index] = cute.math.fma(
                    partial[index],
                    factor,
                    total[index],
                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                    ftz=False,
                )
