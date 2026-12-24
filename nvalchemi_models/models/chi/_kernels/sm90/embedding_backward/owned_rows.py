# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned-row helpers of the FUSED_EMBEDDING embedding backward (graph-parallel MD chunk call, P = 1)."""

import cutlass.cute as cute
from cutlass import Float32, Float64, Int32, Int64


@cute.jit
def _pick3(lane, a, b, c):
    v = a
    if lane == 1:
        v = b
    if lane == 2:
        v = c
    return v


@cute.jit
def _pick6(lane, a, b, c, d, e, f):
    v = a
    if lane == 1:
        v = b
    if lane == 2:
        v = c
    if lane == 3:
        v = d
    if lane == 4:
        v = e
    if lane == 5:
        v = f
    return v


@cute.kernel
def _owned_finish(
    acc_col: cute.Tensor,
    acc_vir: cute.Tensor,
    dpos_col: cute.Tensor,
    virial: cute.Tensor,
    stress: cute.Tensor,
    NC: Int32,
    S: Int32,
):
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    column_blocks = (NC * 3 + 255) // 256
    cute.arch.griddepcontrol_wait()
    if block < column_blocks:
        index = Int64(block) * 256 + Int64(tid)
        if index < Int64(NC) * 3:
            (dpos_col.iterator + index).store(Float32((acc_col.iterator + index).load()))
    else:
        sample = (block - column_blocks) * 8 + warp
        value = Float64(0.0)
        if (sample < S) & (lane < 6):
            value = (acc_vir.iterator + Int64(sample) * 6 + lane).load()
            (stress.iterator + Int64(sample) * 6 + lane).store(Float32(0.0))
        row = lane // 3
        col = lane % 3
        component = Int32(5)
        if row == col:
            component = row
        elif row + col == 3:
            component = Int32(3)
        elif row + col == 2:
            component = Int32(4)
        symmetric = cute.arch.shuffle_sync(value, component)
        if (sample < S) & (lane < 9):
            (virial.iterator + Int64(sample) * 9 + lane).store(Float32(symmetric))
