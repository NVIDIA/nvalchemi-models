# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Power-of-two scales produced alongside FP32 operand rows."""

import cutlass
import cutlass.cute as cute


@cute.jit
def row_scale_from_amax(amax: cutlass.Float32) -> cutlass.Float32:
    """Place a finite row maximum in [8192, 16384), with bounded exponents.

    The remaining factor-of-two headroom permits the complex 3M sum. The
    physical FP32 values stay unchanged; only the FP16 consumer applies this
    scale. Zero rows retain the original scale. Nonfinite inputs are propagated
    by the consumer instead of being clipped or converted to finite values.
    """
    bits = amax.bitcast(cutlass.Uint32)
    exponent_bits = bits & cutlass.Uint32(0x7F800000)
    # Unsigned throughout: exponent field 267 can set the sign bit before clamping.
    scale_bits = cutlass.Uint32(0x85800000) - exponent_bits
    if scale_bits < cutlass.Uint32(0x0D800000):
        scale_bits = cutlass.Uint32(0x0D800000)
    if scale_bits > cutlass.Uint32(0x71800000):
        scale_bits = cutlass.Uint32(0x71800000)
    scale = scale_bits.bitcast(cutlass.Float32)
    if amax == cutlass.Float32(0.0):
        scale = cutlass.Float32(256.0)
    if exponent_bits == cutlass.Uint32(0x7F800000):
        scale = cutlass.Float32(1.0)
    return scale


@cute.jit
def row_unscale_factor(scale: cutlass.Float32) -> cutlass.Float32:
    """Return exactly 1/(256*scale) for our producer's bounded row scales.

    The caller supplies scale=2**e with e in [-100,100], including the
    producer's zero/nonfinite fallbacks. Its FP32 exponent bits are e+127;
    the result's exponent is 119-e. Both values are positive normals, so
    subtracting the bit pattern constructs the exact result without division.
    This helper is not a reciprocal for arbitrary FP32 inputs.
    """
    bits = scale.bitcast(cutlass.Uint32)
    return (cutlass.Uint32(0x7B000000) - bits).bitcast(cutlass.Float32)
