# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high-precision MLP chain's P2 rows kernel: ``layer_fwd_three_term_prologue_rows`` with ``chain=True`` (row norms by the fast rsqrt of the mean, ``v_out`` stored after the second reduction, a lane-0 broadcast of the norm at (M, D) = (128, 1280), three chunks per thread at the 64-row D = 768 shape)."""

import layer_fwd_three_term_prologue_rows as _p


def run_p2(p2, ws, dead=None, rs=None, rp=1):
    """``layer_fwd_three_term_prologue_rows.run_p2`` on the chain's build."""
    _p.run_p2(p2, ws, dead, rs=rs, rp=rp, chain=True)
