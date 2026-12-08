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
