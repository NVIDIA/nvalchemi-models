# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm_80) entry of the fast weight gradient (``weight_gradient_fast``).

``run(a, b, trans, r, m, n, a_ld, a_off, b_ld, b_off, y)``: y (M, N) = A^T B with A[i, j] = a[a_off + i a_ld + j] (R x M)
and B[i, j] = b[b_off + i b_ld + j] (R x N) on flat fp32 buffers, ``trans`` 3 = two bf16 pieces each split on chip,
ah.bh + ah.bl + al.bh. The kernel module takes the contract ``run(x, dy, row_mask, variant, m, n, r, x_ld, x_off, dy_ld,
dy_off, dw)`` with x = b (R x N), dy = a (R x M), dw = y, variant 4 (every row live: the mask is never read, so a view
of ``a`` stands in for it)."""

import three_term_mma as _plan
import torch


def run(a, b, trans, r, m, n, a_ld, a_off, b_ld, b_off, y):
    if int(trans) != 3:
        raise ValueError(f"trans must be 3 (the three-product split), got {trans}")
    R = int(r)
    if a.dtype != torch.float32 or a.dim() != 1 or a.numel() < R:
        raise ValueError("a must be a flat fp32 CUDA buffer")
    live = a.view(torch.int8)[:R]  # variant 4 never reads the row mask
    return _plan.run(b, a, live, 4, m, n, r, b_ld, b_off, a_ld, a_off, y)
