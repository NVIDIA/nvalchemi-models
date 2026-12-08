# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Register-only degree-one expressions adapted from FairChem's UMA adjoint.

Origin: FairChem release ``fairchem_core-2.23.0``,
commit ``db9b17fc6eff8bd167fc2174fddc8f43bab34629``,
``src/fairchem/core/models/uma/triton/kernels.py::wigner_conv1_fused_bwd_kernel``.
The original FairChem portions remain MIT; NVIDIA modifications are licensed under
``Apache-2.0``. The inherited MIT license is reproduced in
``.licenses/FairChem-MIT.txt``. CuTe memory operations and schedules stay with
the callers.
"""

from __future__ import annotations

from typing import Any

import cutlass


@cutlass.dsl_user_op
def _degree_one_rotation(
    w11: cutlass.Float32,
    w12: cutlass.Float32,
    w13: cutlass.Float32,
    w21: cutlass.Float32,
    w22: cutlass.Float32,
    w23: cutlass.Float32,
    w31: cutlass.Float32,
    w32: cutlass.Float32,
    w33: cutlass.Float32,
    x1: cutlass.Float32,
    x2: cutlass.Float32,
    x3: cutlass.Float32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> tuple[cutlass.Float32, cutlass.Float32, cutlass.Float32]:
    """Emit the three retained rotation expressions in row order."""
    y1 = w11 * x1 + w12 * x2 + w13 * x3
    y2 = w21 * x1 + w22 * x2 + w23 * x3
    y3 = w31 * x1 + w32 * x2 + w33 * x3
    return y1, y2, y3


@cutlass.dsl_user_op
def _degree_one_transpose_adjoint(
    w11: cutlass.Float32,
    w12: cutlass.Float32,
    w13: cutlass.Float32,
    w21: cutlass.Float32,
    w22: cutlass.Float32,
    w23: cutlass.Float32,
    w31: cutlass.Float32,
    w32: cutlass.Float32,
    w33: cutlass.Float32,
    gy1: cutlass.Float32,
    gy2: cutlass.Float32,
    gy3: cutlass.Float32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> tuple[cutlass.Float32, cutlass.Float32, cutlass.Float32]:
    """Emit the three retained transpose-adjoint expressions in row order."""
    dx1 = w11 * gy1 + w21 * gy2 + w31 * gy3
    dx2 = w12 * gy1 + w22 * gy2 + w32 * gy3
    dx3 = w13 * gy1 + w23 * gy2 + w33 * gy3
    return dx1, dx2, dx3
