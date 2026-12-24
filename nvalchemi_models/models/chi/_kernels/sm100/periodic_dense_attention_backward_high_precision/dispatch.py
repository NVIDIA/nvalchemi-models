# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shape dispatch for the contract-v3 dense-head periodic attention backward (NL = 1, one layer per call)."""

from periodic_bwd_six_term_large_n import run as run_tc_ws
from periodic_bwd_six_term_small_n import run as run_small3


def run(
    q,
    k,
    v,
    o,
    lse,
    do,
    pos,
    cell,
    amask,
    sid,
    params,
    tile_rowptr,
    tile_cols,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    scale,
    delta,
    periodic,
    layout,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):
    args = (
        q,
        k,
        v,
        o,
        lse,
        do,
        pos,
        cell,
        amask,
        sid,
        params,
        tile_rowptr,
        tile_cols,
        pt_rowptr,
        pt_cols,
        pt_lb,
        pt_off,
        pt_pair,
        pt_t,
        pt_b,
        pt_counts,
        scale,
        delta,
        periodic,
        layout,
        dq,
        dk,
        dv,
        dlb,
        dent_t,
        dent_b,
    )
    n = q.shape[3]
    nl = q.shape[0]
    if nl != 1:
        raise ValueError(
            "periodic tiles backward: NL > 1 is not shipped (the release step runs one layer per call)"
        )
    if n <= 128:
        run_small3(*args)
    else:
        run_tc_ws(*args)
