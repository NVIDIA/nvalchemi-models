# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact periodic dense-head attention forward on contract-v3 tile-sparse tables (Hopper, CuTe DSL, six_term)."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import compact  # noqa: E402
import pipelined  # noqa: E402
import short_envelope  # noqa: E402
import tiny  # noqa: E402
import tiny_dense  # noqa: E402


def _route(ax, c1max):
    n, cape, hd = int(ax["N"]), int(ax["CAPE"]), int(ax["HD"])
    if tiny.eligible(ax) and int(ax["NL"]) * int(ax["P"]) == 1:
        return "tinyv" if cape > 10000 else "tiny"
    if c1max <= 5.0 and n >= 512:
        return "sp"
    if hd == 12 and n >= 4096 and cape <= 25 * n:
        return "compact"
    if n > 8192:
        return "leader"
    if hd == 12 and n == 4096:
        return "leader"
    if n <= 1008 and cape > 0.30 * n * n:
        return "wave4"
    if n == 2688 and cape > 0.20 * n * n:
        return "wave4"
    return "leader"


class _Pipelined:
    """The software-pipelined six_term kernel with an NWIN-window band scan."""

    def __init__(self, nwin):
        self.nwin = nwin

    def setup(self, context):
        return pipelined.setup(context, self.nwin)

    def run(self, *args):
        pipelined.run(*args)


_IMPL = {
    "wave4": _Pipelined(4),
    "leader": _Pipelined(2),
    "compact": compact,
    "sp": short_envelope,
    "tiny": tiny,
    "tinyv": tiny_dense,
}


def _c1max(context):
    try:
        return float(context["setup_inputs"]["params"][:, 1, 0].max())
    except Exception:  # noqa: BLE001
        return float("inf")


def setup(context):
    ax = context["axes"]
    if int(ax["NL"]) * int(ax["P"]) != 1 or int(ax["HD"]) != 12 or int(ax["N"]) % 128:
        raise ValueError(
            f"periodic tiles fwd sm_90: NL {ax['NL']} / P {ax['P']} / HD {ax['HD']} / N {ax['N']} outside NL P 1, HD 12, N % 128 == 0"
        )
    route = _route(context["axes"], _c1max(context))
    built = _IMPL[route].setup(context)
    return {
        "state": {"route": route, "inner": built["state"]},
        "input_buffers": built.get("input_buffers", {}),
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
    _IMPL[state["route"]].run(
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
