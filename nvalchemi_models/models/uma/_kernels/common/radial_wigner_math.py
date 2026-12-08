# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register-local math shared by the fused SM80 and SM90 radial/Wigner schedules.

The schedules own loads, fragment layouts, synchronization, and reductions.
These helpers expand at compile time without an intermediate global tensor.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

# (first node-feature row, row count, (output mode, output row, Wigner offset)).
PAIRS = (
    (0, 1, ((0, 0, 0),)),
    (1, 3, ((0, 1, 4),)),
    (4, 5, ((0, 2, 20),)),
    (1, 3, ((1, 0, 7), (1, 2, 1))),
    (4, 5, ((1, 1, 25), (1, 3, 15))),
    (4, 5, ((2, 0, 30), (2, 1, 10))),
)


@cute.jit
def _zero_like(value):
    if cutlass.const_expr(isinstance(value, cute.TensorSSA)):
        zero = cute.full(value.shape, 0.0, cutlass.Float32)
    else:
        zero = cutlass.Float32(0.0)
    return zero


@cute.jit
def ordered_dot(lhs, rhs, rows: cutlass.Constexpr, zero_init: cutlass.Constexpr = False):
    """Preserve each schedule's operand order and left-to-right FP32 sum."""
    if cutlass.const_expr(zero_init):
        result = _zero_like(lhs[0])
        for j in cutlass.range_constexpr(rows):
            result = result + lhs[j] * rhs[j]
    else:
        result = lhs[0] * rhs[0]
        for j in cutlass.range_constexpr(1, rows):
            result = result + lhs[j] * rhs[j]
    return result


@cute.jit
def ordered_dot_pair(
    lhs, rhs_a, rhs_b, rows: cutlass.Constexpr, zero_init: cutlass.Constexpr = False
):
    """Keep two rotations interleaved, as in the SM80 adjoint schedule."""
    if cutlass.const_expr(zero_init):
        result_a = _zero_like(lhs[0])
        result_b = _zero_like(lhs[0])
        for j in cutlass.range_constexpr(rows):
            result_a = result_a + lhs[j] * rhs_a[j]
            result_b = result_b + lhs[j] * rhs_b[j]
    else:
        result_a = lhs[0] * rhs_a[0]
        result_b = lhs[0] * rhs_b[0]
        for j in cutlass.range_constexpr(1, rows):
            result_a = result_a + lhs[j] * rhs_a[j]
            result_b = result_b + lhs[j] * rhs_b[j]
    return result_a, result_b


@cute.jit
def local_adjoint(grad, radial, rotated):
    """Return one radial-gradient term and the rotation's incoming gradient."""
    return grad * rotated, grad * radial


@cute.jit
def radial_wigner_epilogue(s_wigner, edge_row, pair: cutlass.Constexpr, features, radial, bias):
    """Bias, ordered rotation, then radial scaling for four register channels.

    Each output term finishes before the next term starts; callers retain all
    feature/radial staging, output stores, and synchronization.
    """
    rows = PAIRS[pair][1]
    radial_bias = cute.make_rmem_tensor((4,), cutlass.Float32)
    for channel in cutlass.range_constexpr(4):
        radial_bias[channel] = radial[channel] + bias[channel]
    outputs = []
    for term in cutlass.range_constexpr(len(PAIRS[pair][2])):
        output = cute.make_rmem_tensor((4,), cutlass.Float32)
        first = PAIRS[pair][2][term][2]
        coefficients = tuple(s_wigner[(edge_row, first + j)] for j in range(rows))
        for channel in cutlass.range_constexpr(4):
            values = tuple(features[j][channel] for j in range(rows))
            output[channel] = ordered_dot(coefficients, values, rows)
        for channel in cutlass.range_constexpr(4):
            output[channel] = radial_bias[channel] * output[channel]
        outputs.append(output)
    return tuple(outputs)
