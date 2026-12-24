# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import column_large_n
import sparse


def setup(context):
    return sparse.setup(context)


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
    state,
    dq,
    dk,
    dv,
    dlb,
    dent_t,
    dent_b,
):
    nl, np_, hd, n, _ = q.shape
    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    nlp = nl * np_
    per_zh = capt * 4096 * 10 + cape * 2 * 4
    nz = nlp
    hg = hd
    lim = (1 << 31) - 1

    def fits(nz_, hg_):
        return (
            nz_ * hg_ * per_zh <= (12 << 30)
            and nz_ * capt * hg_ * 12288 <= lim
            and nz_ * hg_ * cape <= lim
            and nz_ * capt * 4100 <= lim
        )

    while hg > 1 and not fits(nz, hg):
        hg = (hg + 1) // 2
    while nz > 1 and not fits(nz, hg):
        nz = (nz + 1) // 2
    column_ok = capt <= 262144 and nlp * n <= 131072 and o.stride(2) <= 64 * 128 and fits(nz, hg)
    use_other = column_ok and (n == 2048 or n == 4096 or n >= 8064)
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
        state,
        dq,
        dk,
        dv,
        dlb,
        dent_t,
        dent_b,
    )
    if use_other:
        column_large_n.run(*args)
    else:
        sparse.run(*args)
