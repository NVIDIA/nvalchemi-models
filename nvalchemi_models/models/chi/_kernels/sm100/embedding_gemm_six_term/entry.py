# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The x6 family on Blackwell: the plain y = A (w_hi + w_mid + w_lo)^T (``run_plain``) on ONE engine (plain, + the K % 8 pad copy) for every layout class, and the weight pre-split."""

import plain
import weight_split


def run_plain(a, w_hi, w_mid, w_lo, variant, y, *, pdl=False):
    """Phase 6: ``y[:, :N] = A @ (w_hi + w_mid + w_lo)^T`` (A (M, K) = ``a`` or, A_MN, the transpose of the (K, M) memory of ``a``; the planes (N, K) K-contiguous or, B_NMAJOR, the (K, N) memory of each plane; LDC: ``y`` (M, NY >= N), only ``y[:, :N]`` is written)."""
    a_mn, b_nm = (variant >> 5) & 1, (variant >> 6) & 1
    m, k = a.shape
    n = w_hi.shape[1] if b_nm else w_hi.shape[0]
    a_l = a.reshape(k, m).t() if a_mn else a
    if b_nm:
        bh, bm, bl = w_hi.t(), w_mid.t(), w_lo.t()
    else:
        bh, bm, bl = w_hi, w_mid, w_lo
    if (not b_nm) and k % 8 != 0:
        ph, pm, pl = plain.pad_planes(bh, bm, bl)
        plain.gemm(a_l, ph, pm, pl, y, n, a_mn, True, pdl=True)
    else:
        plain.gemm(a_l, bh, bm, bl, y, n, a_mn, not b_nm, pdl=pdl)


def split(x, h, m, lo):
    """Flat contiguous fp32 ``x`` (numel % 8 == 0, 16-byte base) -> bf16 ``h`` / ``m`` / ``l`` (``x = h + m + l`` exactly, RN-even)."""
    weight_split.split(x, h, m, lo)
