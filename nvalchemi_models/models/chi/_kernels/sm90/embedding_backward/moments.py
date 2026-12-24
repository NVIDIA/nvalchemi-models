# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe-only displacement-moments adjoint, with the incoming geometry cotangents."""

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Float64, Int32, Int64


@cute.jit
def _sum_warp(value: Float32):
    for shift in cutlass.range_constexpr(5):
        value = value + cute.arch.shuffle_sync_bfly(value, 16 >> shift)
    return value


@cute.jit
def _envelope(distance: Float32, cutoff: Float32, alpha: Float32, beta: Float32):
    x = cute.arch.fmax(distance / cutoff, Float32(1.0e-30))
    xa = cute.math.exp2(alpha * cute.math.log2(x, fastmath=True), fastmath=True)
    base = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
    env = Float32(0.0)
    denv = Float32(0.0)
    if base > Float32(0.0):
        bprev = cute.math.exp2(
            (beta - Float32(1.0)) * cute.math.log2(base, fastmath=True), fastmath=True
        )
        env = base * bprev
        denv = -(alpha * beta) * xa * bprev / (x * cutoff)
    return env, denv


@cute.jit
def _contract_pair(
    distance: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    env: Float32,
    denv: Float32,
    table: cute.Tensor,
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    peer: Int64,
    mask_i: Float32,
    mask_j: Float32,
    lane: Int32,
    PEER: cutlass.Constexpr,
):
    radial = Float32(0.0)
    bx = Float32(0.0)
    by = Float32(0.0)
    bz = Float32(0.0)
    for piece in cutlass.range_constexpr(4):
        inv_width = table[piece, 5]
        z = (distance - table[piece, 4]) * inv_width
        if cute.math.abs(z) < Float32(8.0):
            gaussian = cute.math.exp2(Float32(-0.7213475204444817) * z * z, fastmath=True)
            weight = env * gaussian
            deriv = gaussian * (denv - (env * z) * inv_width)
            go = table[piece, 0] * mask_i
            gx = table[piece, 1] * mask_i
            gy = table[piece, 2] * mask_i
            gz = table[piece, 3] * mask_i
            if cutlass.const_expr(PEER):
                centre = lane + piece * 32
                other = (peer * 2 + 1) * 128 + Int64(centre)
                go = go + (gocc.iterator + other).load() * mask_j
                gx = gx - (gmom.iterator + other * 3).load() * mask_j
                gy = gy - (gmom.iterator + other * 3 + 1).load() * mask_j
                gz = gz - (gmom.iterator + other * 3 + 2).load() * mask_j
            contraction = go + (gx * rx + gy * ry + gz * rz)
            radial = radial + deriv * contraction
            bx = bx + weight * gx
            by = by + weight * gy
            bz = bz + weight * gz
    radial = _sum_warp(radial) / distance
    bx = _sum_warp(bx)
    by = _sum_warp(by)
    bz = _sum_warp(bz)
    return radial * rx + bx, radial * ry + by, radial * rz + bz


@cute.kernel
def moments_kernel(
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    out_list: cute.Tensor,
    out_direct: cute.Tensor,
    M: Int32,
    N: Int32,
    C: Int32,
    list_cutoff: Float32,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    group = Int32(0)
    row = block
    if block >= M:
        row = block - M
        group = Int32(1)
    row64 = Int64(row)
    row_live = (amask.iterator + row64).load() != 0
    raw_id = (sid.iterator + row64).load()
    mask_i = (group_mask.iterator + row64 * 2 + Int64(group)).load()

    table = cute.make_rmem_tensor((4, 6), Float32)
    for piece in cutlass.range_constexpr(4):
        centre = lane + piece * 32
        parameter = group * 128 + centre
        own = (row64 * 2 + Int64(group)) * 128 + Int64(centre)
        table[piece, 0] = (gocc.iterator + own).load()
        table[piece, 1] = (gmom.iterator + own * 3).load()
        table[piece, 2] = (gmom.iterator + own * 3 + 1).load()
        table[piece, 3] = (gmom.iterator + own * 3 + 2).load()
        table[piece, 4] = (centres.iterator + parameter).load()
        table[piece, 5] = Float32(1.0) / (widths.iterator + parameter).load()
    cutoff = (env_params.iterator + group * 3).load()
    alpha = (env_params.iterator + group * 3 + 1).load()
    beta = (env_params.iterator + group * 3 + 2).load()

    if group == 0:
        for slot in cutlass.range(warp, C, 4):
            offset = row64 * Int64(C) + Int64(slot)
            distance = (nbr_dist.iterator + offset).load()
            live = row_live & (distance < Float32(2.0) * list_cutoff)
            fx = Float32(0.0)
            fy = Float32(0.0)
            fz = Float32(0.0)
            if live:
                if (distance > Float32(0.0)) & (distance < cutoff) & (mask_i != Float32(0.0)):
                    rx = (nbr_disp.iterator + offset * 3).load()
                    ry = (nbr_disp.iterator + offset * 3 + 1).load()
                    rz = (nbr_disp.iterator + offset * 3 + 2).load()
                    env, denv = _envelope(distance, cutoff, alpha, beta)
                    fx, fy, fz = _contract_pair(
                        distance,
                        rx,
                        ry,
                        rz,
                        env,
                        denv,
                        table,
                        gocc,
                        gmom,
                        Int64(0),
                        mask_i,
                        Float32(0.0),
                        lane,
                        False,
                    )
                fx = fx + (incoming_list.iterator + offset * 3).load()
                fy = fy + (incoming_list.iterator + offset * 3 + 1).load()
                fz = fz + (incoming_list.iterator + offset * 3 + 2).load()
            if lane == 0:
                (out_list.iterator + offset * 3).store(fx)
                (out_list.iterator + offset * 3 + 1).store(fy)
                (out_list.iterator + offset * 3 + 2).store(fz)
    else:
        ax = Float64(0.0)
        ay = Float64(0.0)
        az = Float64(0.0)
        if row_live & (raw_id >= 0):
            px = (pos.iterator + row64 * 3).load()
            py = (pos.iterator + row64 * 3 + 1).load()
            pz = (pos.iterator + row64 * 3 + 2).load()
            pack_start = Int64(row // N) * Int64(N)
            for column in cutlass.range(warp, N, 4):
                peer = pack_start + Int64(column)
                same = ((amask.iterator + peer).load() != 0) & (
                    (sid.iterator + peer).load() == raw_id
                )
                mask_j = (group_mask.iterator + peer * 2 + 1).load()
                if same & (peer != row64) & ((mask_i != Float32(0.0)) | (mask_j != Float32(0.0))):
                    rx = px - (pos.iterator + peer * 3).load()
                    ry = py - (pos.iterator + peer * 3 + 1).load()
                    rz = pz - (pos.iterator + peer * 3 + 2).load()
                    distance2 = rx * rx + ry * ry + rz * rz
                    distance = cute.math.sqrt(cute.arch.fmax(distance2, Float32(1.0e-30)))
                    if distance < cutoff:
                        env, denv = _envelope(distance, cutoff, alpha, beta)
                        fx, fy, fz = _contract_pair(
                            distance,
                            rx,
                            ry,
                            rz,
                            env,
                            denv,
                            table,
                            gocc,
                            gmom,
                            peer,
                            mask_i,
                            mask_j,
                            lane,
                            True,
                        )
                        ax = ax + Float64(fx)
                        ay = ay + Float64(fy)
                        az = az + Float64(fz)
        partial = cute.arch.alloc_smem(Float64, 12, alignment=16)
        if lane == 0:
            (partial + warp * 3).store(ax)
            (partial + warp * 3 + 1).store(ay)
            (partial + warp * 3 + 2).store(az)
        cute.arch.sync_threads()
        if thread < 3:
            total = Float64(0.0)
            for part in cutlass.range_constexpr(4):
                total = total + (partial + part * 3 + thread).load()
            value = Float32(0.0)
            if row_live:
                value = Float32(total) + (incoming_direct.iterator + row64 * 3 + thread).load()
            (out_direct.iterator + row64 * 3 + thread).store(value)


@cute.jit
def moments_launch(
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    out_list: cute.Tensor,
    out_direct: cute.Tensor,
    list_cutoff: Float32,
    stream: cuda.CUstream,
):
    p, n, c = nbr_dist.shape
    m = p * n
    moments_kernel(
        gocc,
        gmom,
        nbr_disp,
        nbr_dist,
        pos,
        amask,
        sid,
        centres,
        widths,
        env_params,
        group_mask,
        incoming_list,
        incoming_direct,
        out_list,
        out_direct,
        Int32(m),
        Int32(n),
        Int32(c),
        list_cutoff,
    ).launch(grid=(2 * m, 1, 1), block=(128, 1, 1), stream=stream)
