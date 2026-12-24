# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coalesced output components and one input-prefetching warp per sample."""

import cutlass.cute as cute
from cutlass import Boolean, Float32, Float64, Int32, Int64


@cute.kernel
def _finish_accumulators(
    cell: cute.Tensor,
    amask: cute.Tensor,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    dpos: cute.Tensor,
    virial: cute.Tensor,
    forces: cute.Tensor,
    stress: cute.Tensor,
    M: Int32,
    S: Int32,
):
    block, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    position_blocks = (M * 3 + 127) // 128
    position_task = block < position_blocks
    index = block * 128 + tid
    sample = (block - position_blocks) * 4 + warp
    live = Boolean(False)
    invvol = Float64(0.0)
    if position_task:
        if index < M * 3:
            live = (amask.iterator + index // 3).load() != 0
    else:
        element = Float64(0.0)
        if (sample < S) & (lane < 9):
            element = Float64((cell.iterator + Int64(sample) * 9 + lane).load())
        a0 = cute.arch.shuffle_sync(element, 0)
        a1 = cute.arch.shuffle_sync(element, 1)
        a2 = cute.arch.shuffle_sync(element, 2)
        b0 = cute.arch.shuffle_sync(element, 3)
        b1 = cute.arch.shuffle_sync(element, 4)
        b2 = cute.arch.shuffle_sync(element, 5)
        c0 = cute.arch.shuffle_sync(element, 6)
        c1 = cute.arch.shuffle_sync(element, 7)
        c2 = cute.arch.shuffle_sync(element, 8)
        det = a0 * (b1 * c2 - b2 * c1) + a1 * (b2 * c0 - b0 * c2) + a2 * (b0 * c1 - b1 * c0)
        scale = cute.sqrt(
            (a0 * a0 + a1 * a1 + a2 * a2)
            * (b0 * b0 + b1 * b1 + b2 * b2)
            * (c0 * c0 + c1 * c1 + c2 * c2)
        )
        scale = cute.max(scale, Float64(1.0e-6))
        periodic = cute.abs(det) >= Float64(1.0e-6) * scale
        if periodic:
            volume = cute.max(cute.abs(det), Float64(1.0e-12))
            invvol = Float64(1.0) / volume
    cute.arch.griddepcontrol_wait()
    if position_task:
        if index < M * 3:
            value = Float32(0.0)
            if live:
                value = Float32((acc_pos.iterator + Int64(index)).load())
            (dpos.iterator + Int64(index)).store(value)
            (forces.iterator + Int64(index)).store(-value)
    else:
        value = Float64(0.0)
        if (sample < S) & (lane < 6):
            value = (acc_vir.iterator + Int64(sample) * 6 + lane).load()
            (stress.iterator + Int64(sample) * 6 + lane).store(Float32(value * invvol))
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
