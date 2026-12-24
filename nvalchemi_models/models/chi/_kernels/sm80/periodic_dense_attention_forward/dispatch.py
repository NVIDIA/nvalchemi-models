# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Periodic dense-head forward (contract-v3 tile tables), sm_80, padded release rows (HD 12, NL 1, N a multiple of 128): entry point."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import periodic_fwd_general  # noqa: E402
import short_envelope  # noqa: E402
import streamed  # noqa: E402

NB_C1 = 6.5


def _mode(axes, c1_max):
    nl, n, hd = int(axes["NL"]), int(axes["N"]), int(axes["HD"])
    if c1_max <= NB_C1:
        return "short_envelope"
    if (n == 3072 and hd == 12) or (nl == 1 and hd == 12 and n in (2048, 8064)):
        return "stream"
    return "new"


_IMPL = {"short_envelope": short_envelope, "stream": streamed, "new": periodic_fwd_general}


def setup(context):
    ax = context["axes"]
    if int(ax["NL"]) != 1 or int(ax["HD"]) != 12 or int(ax["N"]) % 128:
        raise ValueError(
            f"periodic tiles fwd sm_80: NL {ax['NL']} / HD {ax['HD']} / N {ax['N']} outside NL 1, HD 12, N % 128 == 0"
        )
    prm = context["setup_inputs"]["params"]
    c1_max = float(prm[:, 1, 0].float().max().item())
    mode = _mode(context["axes"], c1_max)
    payload = _IMPL[mode].setup(context)
    return {
        "state": {"mode": mode, "inner": payload["state"]},
        "input_buffers": payload.get("input_buffers", {}),
    }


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
    _IMPL[state["mode"]].run(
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
        state["inner"],
        o,
        lse,
    )
