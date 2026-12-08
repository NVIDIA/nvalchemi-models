# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-neutral BF16x6 MMA and five-product residual composition."""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute


@cutlass.dsl_user_op
def accumulate_bf16x6_tile(
    tiled_mma,
    accumulator,
    a_big,
    a_small,
    a_tiny,
    b_big,
    b_small,
    b_tiny,
    *,
    loc: Any = None,
    ip: Any = None,
) -> None:
    """Accumulate the six retained products from smallest to largest."""
    cute.gemm(
        tiled_mma,
        accumulator,
        a_tiny,
        b_big,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_small,
        b_small,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_big,
        b_tiny,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_small,
        b_big,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_big,
        b_small,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_big,
        b_big,
        accumulator,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def accumulate_bf16x6_residual(
    tiled_mma,
    accumulator,
    a_big,
    a_small,
    a_tiny,
    b_big,
    b_small,
    b_tiny,
    *,
    loc: Any = None,
    ip: Any = None,
) -> None:
    """Issue five correction products; caller owns accumulator and synchronization.

    The leading ``a_big * b_big`` product is deliberately left to the caller.
    Reading/resetting the residual requires retiring asynchronous MMA first.
    """
    cute.gemm(
        tiled_mma,
        accumulator,
        a_tiny,
        b_big,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_small,
        b_small,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_big,
        b_tiny,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_small,
        b_big,
        accumulator,
        loc=loc,
        ip=ip,
    )
    cute.gemm(
        tiled_mma,
        accumulator,
        a_big,
        b_small,
        accumulator,
        loc=loc,
        ip=ip,
    )


__all__ = ("accumulate_bf16x6_tile", "accumulate_bf16x6_residual")
