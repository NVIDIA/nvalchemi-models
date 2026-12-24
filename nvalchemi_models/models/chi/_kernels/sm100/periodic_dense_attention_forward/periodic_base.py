# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
HD = 12
DH_ = 128


def out_args(o, lse, nl, p_, n):
    """``o (NL, P, N, HD0, DH)`` / ``lse (NL, P, HD0, N)`` as the kernels' flat fp32 views plus their five element strides and the head count ``hd0``: ``o`` (merged layer x pack, row, head), ``lse`` (merged layer x pack, head); the row's DH elements and the lse's N rows are unit stride."""
    hd0 = o.shape[3]
    if (
        o.stride(4) != 1
        or lse.stride(3) != 1
        or o.shape[:2] != lse.shape[:2]
        or (lse.shape[2] != hd0)
        or (not 1 <= hd0 <= HD)
        or (nl != 1 and (o.stride(0) != p_ * o.stride(1) or lse.stride(0) != p_ * lse.stride(1)))
    ):
        raise ValueError(
            f"periodic tiles forward: o / lse strides {tuple(o.stride())} / {tuple(lse.stride())} (heads {hd0}) are not writable (unit inner stride, layers x packs mergeable, 1 <= heads <= {HD})"
        )
    ostr = (o.stride(1), o.stride(2), o.stride(3), lse.stride(1), lse.stride(2), hd0)
    span_o = (nl * p_ - 1) * ostr[0] + (n - 1) * ostr[1] + (hd0 - 1) * ostr[2] + DH_
    span_l = (nl * p_ - 1) * ostr[3] + (hd0 - 1) * ostr[4] + n
    return (o.as_strided((span_o,), (1,)), lse.as_strided((span_l,), (1,)), ostr)
