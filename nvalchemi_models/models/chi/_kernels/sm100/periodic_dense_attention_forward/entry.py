# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DPS dispatcher: the presplit tcgen05 path for every row count."""

import periodic_presplit as presplit


def setup(context):
    """Allocate bindable q/k/v and the presplit images."""
    return presplit.setup(context)


def run(
    q,
    k,
    v,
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
    state,
    o,
    lse,
):
    if int(periodic) != 1:
        raise ValueError("this solution implements the periodic table mode only")
    presplit.run(
        q,
        k,
        v,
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
        state,
        o,
        lse,
    )
