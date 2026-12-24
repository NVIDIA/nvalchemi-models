# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Short-envelope (live-pair, exact fp32) route: rows that fill the GPU with warps keep short_envelope_wide (8 Morton-consecutive rows per CTA share their K / V lines in L1: the path is bound by the L2 -> SM traffic of the per-pair K / V rows); rows that give few warps take short_envelope_narrow (8 lanes per head, batched pair round trips, a row's live pairs split over 2 / 4 warps), where the per-warp chain of round trips is the latency of the grid."""

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import short_envelope_long_rows  # noqa: E402
import short_envelope_narrow  # noqa: E402
import short_envelope_wide  # noqa: E402


def _pick(ax, dev):
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(idx).multi_processor_count
    Z, N, HD = int(ax["NL"]) * int(ax["P"]), int(ax["N"]), int(ax["HD"])
    w = Z * N * ((HD + 3) // 4)
    if HD == 12 and N >= 4096:
        return short_envelope_long_rows
    if w >= 24 * sms:
        return short_envelope_wide
    return short_envelope_narrow


def setup(context):
    impl = _pick(context["axes"], torch.device(context["device"]))
    built = impl.setup(context)
    return {
        "state": {"impl": impl.__name__, "inner": built["state"]},
        "input_buffers": built.get("input_buffers", {}),
    }


_IMPL = {
    "short_envelope_wide": short_envelope_wide,
    "short_envelope_long_rows": short_envelope_long_rows,
    "short_envelope_narrow": short_envelope_narrow,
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
    _IMPL[state["impl"]].run(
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
