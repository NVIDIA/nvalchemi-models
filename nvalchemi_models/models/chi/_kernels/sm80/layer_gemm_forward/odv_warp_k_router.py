# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""o_dv router between the merged / static-span / unified engines and ``odv_tile96``."""

import torch
from odv_planning import _plan, _tile_cost
from refusal import BundleUnsupported


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    if any(t.dim() != 2 for t in (o, dmom, w_o, w_dv, y)):
        raise ValueError("o_dv operands must be matrices")
    m, k = o.shape
    n, kw = w_o.shape
    k2 = w_dv.shape[1]
    if not (
        o.dtype == torch.bfloat16
        and w_o.dtype == torch.bfloat16
        and dmom.dtype == torch.float32
        and w_dv.dtype == torch.bfloat16
        and y.dtype == torch.float32
    ):
        raise ValueError("o_dv operand dtypes")
    if not (
        16 <= m <= 131072
        and m % 16 == 0
        and 512 <= k <= 4096
        and k % 512 == 0
        and kw == k
        and 128 <= n <= 32768
        and n % 128 == 0
        and k2 in (96, 192, 288, 384)
        and k // 128 in (k2 // 24, 2 * (k2 // 24))
    ):
        raise ValueError("o_dv geometry outside contract")
    if dmom.shape != (m, k2) or w_dv.shape != (n, k2) or y.shape != (m, n):
        raise ValueError("o_dv operand shapes")
    if max(m * k, m * k2, m * n) > 2**31:
        raise ValueError("o_dv activation-side element limit")
    tensors = o, w_o, dmom, w_dv, y
    if any(t.stride(1) != 1 or t.stride(0) * t.element_size() % 16 for t in tensors):
        raise ValueError("o_dv requires contiguous columns and 16-byte-aligned rows")
    bm, bn, bk, wm, wn, wk, stages = _plan(m, n, k, k2)
    cfg = (bm, bn, 128, wm, wn, wk, max(2, stages // 2))
    narrow_waves = ((m // bm) * (n // bn) + 107) // 108
    wide_waves = ((m // 128) * (n // 128) + 107) // 108
    if m >= 256 and m % 128 == 0 and wk == 1 and 1.6 * wide_waves < narrow_waves:
        cfg = (128, 128, 64, 4, 2, 1, 4)
        bm = 128
    bm0, bn0, bk0, wm0, wn0, wk0, stages0 = cfg
    if m % 96 == 0 and wk0 == 1:
        current_cost = _tile_cost(m, n, k, k2, bm0, bn0, wk0)
        middle_cost = _tile_cost(m, n, k, k2, 96, 128, 1)
        if middle_cost < current_cost:
            cfg = (96, 128, 64, 2, 4, 1, 4)
            bm = 96
    bm, bn, bk, wm, wn, wk, stages = cfg
    tail_tiles = (k2 + 63) // 64
    main_bytes = (bm + bn) * bk * stages * 2
    reduction_bytes = max(1, 2 * (wk - 1) * bm * (bn + 8)) * 4
    tail_bytes = (bm * 4 + bn * 2) * 64 * tail_tiles
    total_bytes = max(main_bytes, reduction_bytes) + tail_bytes
    ctas = (m // bm) * (n // bn)
    if (
        m % bm
        or ctas > 108
        or total_bytes > 160 * 1024
        or tail_tiles > k // bk
        or bk < 16 * wk
        or 64 < 16 * wk
    ):
        return odv_tile96.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
    raise BundleUnsupported(
        f"small_m_gemm_fwd sm80: no o_dv route for m={m} n={n} k={k} k2={k2} "
        "(N <= 512 is outside the release envelope)",
        "small_m_fwd_sm80_odv_narrow_n",
    )


import odv_tile96  # noqa: E402
