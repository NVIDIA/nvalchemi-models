# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Common-geometry list builder: small_rows at N <= 350, large_rows for every other call (any capacity C)."""

import large_rows
import small_rows

LAST_ROUTE = None


def run(pos, cell, inv, pbc, amask, sid, cutoff, C, row0, NR, nbr_disp, nbr_dist, nbr_col, nbr_cnt):
    global LAST_ROUTE
    n = int(pos.shape[0])
    cap = int(C)
    if n <= 350:
        LAST_ROUTE = "small_rows"
        small_rows.run(
            pos,
            cell,
            inv,
            pbc,
            amask,
            sid,
            cutoff,
            cap,
            row0,
            NR,
            nbr_disp,
            nbr_dist,
            nbr_col,
            nbr_cnt,
        )
    else:
        LAST_ROUTE = "large_rows"
        large_rows.run(
            pos,
            cell,
            inv,
            pbc,
            amask,
            sid,
            cutoff,
            cap,
            row0,
            NR,
            nbr_disp,
            nbr_dist,
            nbr_col,
            nbr_cnt,
        )
