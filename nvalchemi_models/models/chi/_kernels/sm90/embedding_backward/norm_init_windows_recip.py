# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First norm with per-call fp64 Gaussian reciprocal widths and window bounds."""

import cutlass
import cutlass.cute as cute
from cutlass import Float64


@cute.jit
def _prepare_windows(centres: cute.Tensor, widths: cute.Tensor, windows: cute.Tensor, thread):
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    c0 = Float64(centres[0, thread])
    w0 = Float64(widths[0, thread])
    c1 = Float64(centres[1, thread])
    w1 = Float64(widths[1, thread])
    h0 = c0 + Float64(8.0) * w0
    l0 = c0 - Float64(8.0) * w0
    h1 = c1 + Float64(8.0) * w1
    l1 = c1 - Float64(8.0) * w1
    for shift in cutlass.range_constexpr(5):
        step = 1 << shift
        ph0 = cute.arch.shuffle_sync_up(h0, step)
        pl0 = cute.arch.shuffle_sync_down(l0, step)
        ph1 = cute.arch.shuffle_sync_up(h1, step)
        pl1 = cute.arch.shuffle_sync_down(l1, step)
        if lane >= step:
            if ph0 > h0:
                h0 = ph0
            if ph1 > h1:
                h1 = ph1
        if lane + step < 32:
            if pl0 < l0:
                l0 = pl0
            if pl1 < l1:
                l1 = pl1
    corners = cute.arch.alloc_smem(Float64, 16, alignment=16)
    if lane == 31:
        (corners + warp * 4).store(h0)
        (corners + warp * 4 + 2).store(h1)
    if lane == 0:
        (corners + warp * 4 + 1).store(l0)
        (corners + warp * 4 + 3).store(l1)
    cute.arch.sync_threads()
    for other_warp in cutlass.range_constexpr(4):
        if other_warp < warp:
            ph0 = (corners + other_warp * 4).load()
            ph1 = (corners + other_warp * 4 + 2).load()
            if ph0 > h0:
                h0 = ph0
            if ph1 > h1:
                h1 = ph1
        if other_warp > warp:
            pl0 = (corners + other_warp * 4 + 1).load()
            pl1 = (corners + other_warp * 4 + 3).load()
            if pl0 < l0:
                l0 = pl0
            if pl1 < l1:
                l1 = pl1
    windows[0, 0, thread] = c0
    windows[0, 1, thread] = w0
    windows[0, 2, thread] = h0
    windows[0, 3, thread] = l0
    windows[0, 4, thread] = Float64(1.0) / w0
    windows[1, 0, thread] = c1
    windows[1, 1, thread] = w1
    windows[1, 2, thread] = h1
    windows[1, 3, thread] = l1
    windows[1, 4, thread] = Float64(1.0) / w1
