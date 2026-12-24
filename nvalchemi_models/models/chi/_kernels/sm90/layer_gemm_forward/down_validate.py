# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Input validators of the sm90 sp fwd kernels: the ONE source (entry.py imports them from here, and the f7_* down-GEMM modules too: the bundle loader pops sibling modules from sys.modules after the load, so they must not `import main` at call time)."""

MAX_ROWS = 131072
MAX_ACTIVATION_ELEMENTS = 1 << 31


def _numel_from_shape(t):
    total = 1
    for extent in t.shape:
        total *= int(extent)
    return total


def _check_activation(t, name):
    if t is not None and _numel_from_shape(t) > MAX_ACTIVATION_ELEMENTS:
        raise ValueError(f"{name} exceeds the 2^31-element activation limit")


def _validate_gemm_inputs(x, w, *, n_multiple=128):
    if x is None or w is None or len(x.shape) != 2 or len(w.shape) != 2:
        raise ValueError("GEMM operands must be rank-2")
    m, k = int(x.shape[0]), int(x.shape[1])
    n, wk = int(w.shape[0]), int(w.shape[1])
    if m < 16 or m > MAX_ROWS or m % 16:
        raise ValueError("M is outside the declared [16, 131072] multiple-of-16 scope")
    if k < 64 or k > 16384 or k % 64 or wk != k:
        raise ValueError("K is outside scope or inconsistent with the weight")
    if n < n_multiple or n > 32768 or n % n_multiple:
        raise ValueError("N is outside the declared scope")
    _check_activation(x, "activation")
    return m, n, k


def _validate_matrix(t, rows, cols, name):
    if t is None or len(t.shape) != 2 or tuple(t.shape) != (rows, cols):
        raise ValueError(f"{name} has an out-of-scope shape")
    _check_activation(t, name)
