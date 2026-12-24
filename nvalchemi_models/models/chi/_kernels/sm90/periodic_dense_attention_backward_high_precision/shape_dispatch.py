# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import mid_n
import mma_dispatch
import tensor_core
import tensor_core_large_n


def setup(context):
    return mma_dispatch.setup(context)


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
    if nl * np_ != 1 or hd != 12 or n % 128:
        raise ValueError(
            f"periodic tiles bwd sm_90: NL {nl} / P {np_} / HD {hd} / N {n} outside NL P 1, HD 12, N % 128 == 0"
        )
    capt = pt_cols.shape[-1]
    cape = pt_pair.shape[-1]
    nlp = nl * np_
    lim = (1 << 31) - 1
    leader_ok = capt <= 174762 and nlp * n <= 131072 and o.stride(2) <= 64 * 128
    wgmma_ok = leader_ok and nlp * capt * 4100 <= lim and nlp * cape * hd * 4 <= lim
    use_mma = not wgmma_ok
    use_hybrid = (
        not leader_ok
        or (nl == 1 and n <= 160)
        or (n == 2048 and hd == 12)
        or (n >= 2560 and not (hd == 12 and n <= 4096))
    )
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
    if not use_mma:
        if n >= 8064:
            tensor_core_large_n.run(*args)
        else:
            tensor_core.run(*args)
    elif use_hybrid:
        mma_dispatch.run(*args)
    else:
        mid_n.run(*args)
