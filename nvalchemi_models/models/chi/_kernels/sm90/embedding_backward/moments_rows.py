# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cooperative thread-pair moments with conservative model-only distance-bin spans."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Float64, Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from finish_parallel import _finish_accumulators
from moments import _envelope
from rbf_model_bins_cache import BIN_COUNT

ROW_KERNEL = 15


@cute.jit
def _pow2_f64(exponent):
    """Exact power of two for the combined FP32 operand scale exponents."""
    return (Int64(exponent + 1023) << 52).bitcast(Float64)


@cute.jit
def _sum_warp64(value: Float64, GROUP_LOG2: cutlass.Constexpr):
    for shift in cutlass.range_constexpr(5 - GROUP_LOG2):
        value = value + cute.arch.shuffle_sync_bfly(value, 16 >> shift)
    return value


@cute.jit
def _thread_pair(
    distance: Float64,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    env: Float32,
    denv: Float32,
    centres: cute.Tensor,
    grads: cute.Tensor,
    bins: cute.Pointer,
    bin_scale: Float64,
    moment_live: Boolean,
    GROUP_LOG2: cutlass.Constexpr,
):
    STRIDE = 1 << GROUP_LOG2
    CHUNK = 8 if GROUP_LOG2 == 0 else 4
    radial = Float64(0.0)
    bx = Float64(0.0)
    by = Float64(0.0)
    bz = Float64(0.0)
    if moment_live:
        index = Int32(distance * bin_scale)
        index = cute.min(cute.max(index, Int32(0)), Int32(BIN_COUNT - 1))
        lower = (bins + index * 2).load()
        end_lower = (bins + index * 2 + 1).load()
        d_hi = Float32(distance)
        d_lo = Float32(distance - Float64(d_hi))
        cfrag = cute.make_rmem_tensor((2,), Float32)
        gfrag = cute.make_rmem_tensor((4,), Float32)
        per_lane = (end_lower - lower + STRIDE - 1) // STRIDE
        start = lower + (cute.arch.lane_idx() % STRIDE) * per_lane
        stop = cute.min(start + per_lane, end_lower)
        for base in cutlass.range(start, stop, CHUNK, unroll=1):
            pr = Float32(0.0)
            px = Float32(0.0)
            py = Float32(0.0)
            pz = Float32(0.0)
            for k in cutlass.range_constexpr(CHUNK):
                centre = base + k
                if centre < stop:
                    cute.autovec_copy(centres[centre, None], cfrag)
                    mu_hi = cfrag[0]
                    inv_width = cfrag[1]
                    s = d_hi - mu_hi
                    bb = s - d_hi
                    err = (d_hi - (s - bb)) + (-mu_hi - bb)
                    z = (s + (err + d_lo)) * inv_width
                    if cute.math.abs(z) < Float32(8.0):
                        gaussian = cute.math.exp2(
                            Float32(-0.7213475204444817) * z * z, fastmath=True
                        )
                        weight = env * gaussian
                        deriv = gaussian * (denv - (env * z) * inv_width)
                        cute.autovec_copy(grads[centre, None], gfrag)
                        contraction = gfrag[0] + (gfrag[1] * rx + gfrag[2] * ry + gfrag[3] * rz)
                        pr = cute.fma(deriv, contraction, pr)
                        px = cute.fma(weight, gfrag[1], px)
                        py = cute.fma(weight, gfrag[2], py)
                        pz = cute.fma(weight, gfrag[3], pz)
            radial = radial + Float64(pr)
            bx = bx + Float64(px)
            by = by + Float64(py)
            bz = bz + Float64(pz)
    for shift in cutlass.range_constexpr(GROUP_LOG2):
        radial = radial + cute.arch.shuffle_sync_bfly(radial, 1 << shift)
        bx = bx + cute.arch.shuffle_sync_bfly(bx, 1 << shift)
        by = by + cute.arch.shuffle_sync_bfly(by, 1 << shift)
        bz = bz + cute.arch.shuffle_sync_bfly(bz, 1 << shift)
    factor = Float64(0.0)
    if moment_live:
        if (distance >= Float64(2.0**-126)) & (distance <= Float64(2.0**126)):
            inv_distance = Float64(cute.rcp(Float32(distance), approx=True))
            inv_distance = inv_distance * cute.fma(-distance, inv_distance, Float64(2.0))
            factor = radial * inv_distance
        else:
            factor = radial / distance
    return (
        Float32(factor * Float64(rx) + bx),
        Float32(factor * Float64(ry) + by),
        Float32(factor * Float64(rz) + bz),
    )


@cute.kernel
def _threadpair_compute(
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    cell: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    windows: cute.Tensor,
    bins: cute.Tensor,
    bin_scales: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    M: Int32,
    N: Int32,
    C: Int32,
    list_cutoff: Float32,
    GROUP_LOG2: cutlass.Constexpr,
    SCALED_GOCC: cutlass.Constexpr,
):
    cute.arch.griddepcontrol_launch_dependents()
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    THREADS = 128
    GL = GROUP_LOG2 // 4
    GD = GROUP_LOG2 % 4
    PAIRS_L = THREADS >> GL
    PAIRS_D = THREADS >> GD
    chunks_list = (C + PAIRS_L - 1) // PAIRS_L
    chunks_dense = (N + PAIRS_D - 1) // PAIRS_D
    chunks = chunks_list + chunks_dense
    row = block // chunks
    chunk = block % chunks
    group = Int32(0)
    if chunk >= chunks_list:
        group = Int32(1)
        chunk = chunk - chunks_list
    row64 = Int64(row)
    row_live = (amask.iterator + row64).load() != 0
    sample = (sid.iterator + row64).load()
    mask = (group_mask.iterator + row64 * 2 + Int64(group)).load()
    active = row_live & (mask != Float32(0.0))
    pack_start = Int64(row // N) * Int64(N)
    work = row_live & ((group == 0) | (mask != Float32(0.0)))
    base_slot = chunk * PAIRS_L
    if work:
        if group == 0:
            first_q = (nbr_dist.iterator + row64 * Int64(C) + Int64(base_slot)).load()
            work = first_q < Float32(2.0) * list_cutoff
        else:
            lo = N
            hi = Int32(-1)
            for j in cutlass.range(lane, N, 32, unroll=4):
                col = pack_start + Int64(j)
                if ((amask.iterator + col).load() != 0) & ((sid.iterator + col).load() == sample):
                    lo = cute.min(lo, j)
                    hi = cute.max(hi, j)
            for shift in cutlass.range_constexpr(5):
                lo = cute.min(lo, cute.arch.shuffle_sync_bfly(lo, 16 >> shift))
                hi = cute.max(hi, cute.arch.shuffle_sync_bfly(hi, 16 >> shift))
            base_slot = lo + chunk * PAIRS_D
            work = base_slot <= hi
    if (block == 0) & (work == Boolean(False)):
        cute.arch.griddepcontrol_wait()
    if work:
        px = (pos.iterator + row64 * 3).load()
        py = (pos.iterator + row64 * 3 + 1).load()
        pz = (pos.iterator + row64 * 3 + 2).load()
        cutoff = (env_params.iterator + group * 3).load()
        alpha = (env_params.iterator + group * 3 + 1).load()
        beta = (env_params.iterator + group * 3 + 2).load()
        bin_scale = (bin_scales.iterator + group).load()

        pair_live = Boolean(False)
        moment_live = Boolean(False)
        column = Int64(0)
        offset = Int64(0)
        dx, dy, dz = Float32(0.0), Float32(0.0), Float32(0.0)
        ix, iy, iz = Float32(0.0), Float32(0.0), Float32(0.0)
        rx, ry, rz = Float64(0.0), Float64(0.0), Float64(0.0)
        distance = Float64(1.0)
        env, denv = Float32(0.0), Float32(0.0)
        lane_shift = Int32(GL)
        if group != 0:
            lane_shift = Int32(GD)
        slot = base_slot + (thread >> lane_shift)
        if group == 0:
            if slot < C:
                offset = row64 * Int64(C) + Int64(slot)
                q = (nbr_dist.iterator + offset).load()
                pair_live = row_live & (q < Float32(2.0) * list_cutoff)
                if pair_live:
                    dx = (nbr_disp.iterator + offset * 3).load()
                    dy = (nbr_disp.iterator + offset * 3 + 1).load()
                    dz = (nbr_disp.iterator + offset * 3 + 2).load()
                    column = pack_start + Int64((nbr_col.iterator + offset).load())
                    rx, ry, rz = Float64(dx), Float64(dy), Float64(dz)
                    if (thread & ((Int32(1) << lane_shift) - 1)) == 0:
                        ix = (incoming_list.iterator + offset * 3).load()
                        iy = (incoming_list.iterator + offset * 3 + 1).load()
                        iz = (incoming_list.iterator + offset * 3 + 2).load()
                    if active & (q > Float32(0.0)):
                        distance = cute.sqrt(
                            Float64(dx) * Float64(dx)
                            + Float64(dy) * Float64(dy)
                            + Float64(dz) * Float64(dz)
                        )
                        moment_live = Float32(distance) < cutoff
        else:
            if active & (slot < N):
                column = pack_start + Int64(slot)
                same = ((amask.iterator + column).load() != 0) & (
                    (sid.iterator + column).load() == sample
                )
                if same & (column != row64):
                    rx = Float64(px) - Float64((pos.iterator + column * 3).load())
                    ry = Float64(py) - Float64((pos.iterator + column * 3 + 1).load())
                    rz = Float64(pz) - Float64((pos.iterator + column * 3 + 2).load())
                    distance = cute.sqrt(cute.max(rx * rx + ry * ry + rz * rz, Float64(1.0e-30)))
                    pair_live = Float32(distance) < cutoff
                    moment_live = pair_live
                    dx, dy, dz = Float32(rx), Float32(ry), Float32(rz)
        if moment_live:
            env, denv = _envelope(Float32(distance), cutoff, alpha, beta)
        cute.arch.griddepcontrol_wait()
        shared_centres = cute.arch.alloc_smem(Float32, 256, alignment=16)
        shared_grads = cute.arch.alloc_smem(Float32, 512, alignment=16)
        shared_bins = cute.arch.alloc_smem(Int32, BIN_COUNT * 2, alignment=16)
        centres = cute.make_tensor(shared_centres, cute.make_layout((128, 2), stride=(2, 1)))
        grads = cute.make_tensor(shared_grads, cute.make_layout((128, 4), stride=(4, 1)))
        if active:
            for piece in cutlass.range_constexpr(BIN_COUNT * 2 // 128):
                index = thread + piece * 128
                value = (bins.iterator + group * BIN_COUNT * 2 + index).load()
                (shared_bins + index).store(value)
            so = Float64(0.0)
            sx = Float64(0.0)
            sy = Float64(0.0)
            sz = Float64(0.0)
            base = group * 512 + thread
            for split in cutlass.range_constexpr(gocc.shape[0]):
                so = so + Float64(gocc[split, row, base])
                sx = sx + Float64(gocc[split, row, base + 128])
                sy = sy + Float64(gocc[split, row, base + 256])
                sz = sz + Float64(gocc[split, row, base + 384])
            if cutlass.const_expr(SCALED_GOCC):
                er = ER[row]
                so = so * _pow2_f64(-(er + EC[base]))
                sx = sx * _pow2_f64(-(er + EC[base + 128]))
                sy = sy * _pow2_f64(-(er + EC[base + 256]))
                sz = sz * _pow2_f64(-(er + EC[base + 384]))
            oc = gmom[row, group, thread]
            vo = Float32(0.0)
            if oc >= Float32(0.0):
                vo = Float32(so) / (Float32(1.0) + oc)
            gpack = cute.make_rmem_tensor((4,), Float32)
            gpack[0] = vo * mask
            gpack[1] = -Float32(sx) * mask
            gpack[2] = -Float32(sy) * mask
            gpack[3] = -Float32(sz) * mask
            cute.autovec_copy(gpack, grads[thread, None])
            record = cute.make_rmem_tensor((2,), Float32)
            cute.autovec_copy(windows[group, thread, None], record)
            cute.autovec_copy(record, centres[thread, None])
        cute.arch.sync_threads()

        ax = Float64(0.0)
        ay = Float64(0.0)
        az = Float64(0.0)
        vxx = Float64(0.0)
        vyy = Float64(0.0)
        vzz = Float64(0.0)
        vyz = Float64(0.0)
        vxz = Float64(0.0)
        vxy = Float64(0.0)
        fx, fy, fz = Float32(0.0), Float32(0.0), Float32(0.0)
        if group == 0:
            if cutlass.const_expr(GL > 0):
                fx, fy, fz = _thread_pair(
                    distance,
                    dx,
                    dy,
                    dz,
                    env,
                    denv,
                    centres,
                    grads,
                    shared_bins,
                    bin_scale,
                    moment_live,
                    GL,
                )
            else:
                if moment_live:
                    fx, fy, fz = _thread_pair(
                        distance,
                        dx,
                        dy,
                        dz,
                        env,
                        denv,
                        centres,
                        grads,
                        shared_bins,
                        bin_scale,
                        Boolean(True),
                        0,
                    )
        else:
            if cutlass.const_expr(GD > 0):
                fx, fy, fz = _thread_pair(
                    distance,
                    dx,
                    dy,
                    dz,
                    env,
                    denv,
                    centres,
                    grads,
                    shared_bins,
                    bin_scale,
                    moment_live,
                    GD,
                )
            else:
                if moment_live:
                    fx, fy, fz = _thread_pair(
                        distance,
                        dx,
                        dy,
                        dz,
                        env,
                        denv,
                        centres,
                        grads,
                        shared_bins,
                        bin_scale,
                        Boolean(True),
                        0,
                    )
        if pair_live & ((thread & ((Int32(1) << lane_shift) - 1)) == 0):
            gx, gy, gz = Float64(fx), Float64(fy), Float64(fz)
            if group == 0:
                gx = gx + Float64(ix)
                gy = gy + Float64(iy)
                gz = gz + Float64(iz)
            if gx != Float64(0.0):
                cute.arch.atomic_add(acc_pos.iterator + column * 3, -gx, scope="gpu")
            if gy != Float64(0.0):
                cute.arch.atomic_add(acc_pos.iterator + column * 3 + 1, -gy, scope="gpu")
            if gz != Float64(0.0):
                cute.arch.atomic_add(acc_pos.iterator + column * 3 + 2, -gz, scope="gpu")
            ax, ay, az = gx, gy, gz
            vxx, vyy, vzz = rx * gx, ry * gy, rz * gz
            vyz = Float64(0.5) * (ry * gz + rz * gy)
            vxz = Float64(0.5) * (rx * gz + rz * gx)
            vxy = Float64(0.5) * (rx * gy + ry * gx)
        ax = _sum_warp64(ax, 0)
        ay = _sum_warp64(ay, 0)
        az = _sum_warp64(az, 0)
        vxx = _sum_warp64(vxx, 0)
        vyy = _sum_warp64(vyy, 0)
        vzz = _sum_warp64(vzz, 0)
        vyz = _sum_warp64(vyz, 0)
        vxz = _sum_warp64(vxz, 0)
        vxy = _sum_warp64(vxy, 0)
        partial = cute.arch.alloc_smem(Float64, 36, alignment=16)
        if lane == 0:
            (partial + warp * 9).store(ax)
            (partial + warp * 9 + 1).store(ay)
            (partial + warp * 9 + 2).store(az)
            (partial + warp * 9 + 3).store(vxx)
            (partial + warp * 9 + 4).store(vyy)
            (partial + warp * 9 + 5).store(vzz)
            (partial + warp * 9 + 6).store(vyz)
            (partial + warp * 9 + 7).store(vxz)
            (partial + warp * 9 + 8).store(vxy)
        cute.arch.sync_threads()
        if (thread < 9) & row_live:
            total = Float64(0.0)
            for part in cutlass.range_constexpr(4):
                total = total + (partial + part * 9 + thread).load()
            if (group == 0) & (chunk == 0):
                direct_x = Float64((incoming_direct.iterator + row64 * 3).load())
                direct_y = Float64((incoming_direct.iterator + row64 * 3 + 1).load())
                direct_z = Float64((incoming_direct.iterator + row64 * 3 + 2).load())
                if thread == 0:
                    total = total + direct_x
                if thread == 1:
                    total = total + direct_y
                if thread == 2:
                    total = total + direct_z
                if thread == 3:
                    total = total + Float64(px) * direct_x
                if thread == 4:
                    total = total + Float64(py) * direct_y
                if thread == 5:
                    total = total + Float64(pz) * direct_z
                if thread == 6:
                    total = total + Float64(0.5) * (Float64(py) * direct_z + Float64(pz) * direct_y)
                if thread == 7:
                    total = total + Float64(0.5) * (Float64(px) * direct_z + Float64(pz) * direct_x)
                if thread == 8:
                    total = total + Float64(0.5) * (Float64(px) * direct_y + Float64(py) * direct_x)
            if total != Float64(0.0):
                if thread < 3:
                    cute.arch.atomic_add(
                        acc_pos.iterator + row64 * 3 + Int64(thread), total, scope="gpu"
                    )
                else:
                    cute.arch.atomic_add(
                        acc_vir.iterator + Int64(sample) * 6 + Int64(thread - 3), total, scope="gpu"
                    )


@cute.jit
def _fill_group_tables(
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    windows: cute.Tensor,
    bins: cute.Tensor,
    row,
    group: cutlass.Constexpr,
    mask: Float32,
    thread,
    centres: cute.Tensor,
    grads: cute.Tensor,
    shared_bins: cute.Pointer,
    SCALED_GOCC: cutlass.Constexpr,
):
    """One group's per-row cotangent table, centre table and bin windows."""
    for piece in cutlass.range_constexpr(BIN_COUNT * 2 // 128):
        index = thread + piece * 128
        value = (bins.iterator + group * BIN_COUNT * 2 + index).load()
        (shared_bins + index).store(value)
    so = Float64(0.0)
    sx = Float64(0.0)
    sy = Float64(0.0)
    sz = Float64(0.0)
    base = group * 512 + thread
    for split in cutlass.range_constexpr(gocc.shape[0]):
        so = so + Float64(gocc[split, row, base])
        sx = sx + Float64(gocc[split, row, base + 128])
        sy = sy + Float64(gocc[split, row, base + 256])
        sz = sz + Float64(gocc[split, row, base + 384])
    if cutlass.const_expr(SCALED_GOCC):
        er = ER[row]
        so = so * _pow2_f64(-(er + EC[base]))
        sx = sx * _pow2_f64(-(er + EC[base + 128]))
        sy = sy * _pow2_f64(-(er + EC[base + 256]))
        sz = sz * _pow2_f64(-(er + EC[base + 384]))
    oc = gmom[row, group, thread]
    vo = Float32(0.0)
    if oc >= Float32(0.0):
        vo = Float32(so) / (Float32(1.0) + oc)
    gpack = cute.make_rmem_tensor((4,), Float32)
    gpack[0] = vo * mask
    gpack[1] = -Float32(sx) * mask
    gpack[2] = -Float32(sy) * mask
    gpack[3] = -Float32(sz) * mask
    cute.autovec_copy(gpack, grads[thread, None])
    record = cute.make_rmem_tensor((2,), Float32)
    cute.autovec_copy(windows[group, thread, None], record)
    cute.autovec_copy(record, centres[thread, None])


@cute.jit
def _list_load(
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    incoming_list: cute.Tensor,
    row64,
    slot,
    C,
    live_limit: Float32,
):
    """Input-only loads of one image-list slot (independent of each other)."""
    q = live_limit
    dx, dy, dz = Float32(0.0), Float32(0.0), Float32(0.0)
    ix, iy, iz = Float32(0.0), Float32(0.0), Float32(0.0)
    col = Int32(0)
    if slot < C:
        offset = row64 * Int64(C) + Int64(slot)
        q = (nbr_dist.iterator + offset).load()
        dx = (nbr_disp.iterator + offset * 3).load()
        dy = (nbr_disp.iterator + offset * 3 + 1).load()
        dz = (nbr_disp.iterator + offset * 3 + 2).load()
        col = (nbr_col.iterator + offset).load()
        ix = (incoming_list.iterator + offset * 3).load()
        iy = (incoming_list.iterator + offset * 3 + 1).load()
        iz = (incoming_list.iterator + offset * 3 + 2).load()
    return q, dx, dy, dz, col, ix, iy, iz


@cute.jit
def _dense_load(pos: cute.Tensor, amask: cute.Tensor, sid: cute.Tensor, pack_start, j, N, sample):
    """Input-only loads of one pack column; same-sample flag and position."""
    same = Boolean(False)
    qx, qy, qz = Float32(0.0), Float32(0.0), Float32(0.0)
    if j < N:
        column = pack_start + Int64(j)
        live = (amask.iterator + column).load() != 0
        sj = (sid.iterator + column).load()
        qx = (pos.iterator + column * 3).load()
        qy = (pos.iterator + column * 3 + 1).load()
        qz = (pos.iterator + column * 3 + 2).load()
        same = live & (sj == sample)
    return same, qx, qy, qz


@cute.jit
def _list_force(
    q: Float32,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    ix: Float32,
    iy: Float32,
    iz: Float32,
    live_limit: Float32,
    moments: Boolean,
    cutoff: Float32,
    alpha: Float32,
    beta: Float32,
    bin_scale: Float64,
    centres: cute.Tensor,
    grads: cute.Tensor,
    bins: cute.Pointer,
):
    """G = d_nbr_disp + g0 for one live list slot (zero when not live)."""
    pair_live = q < live_limit
    moment_live = Boolean(False)
    distance = Float64(1.0)
    if pair_live & moments & (q > Float32(0.0)):
        distance = cute.sqrt(
            Float64(dx) * Float64(dx) + Float64(dy) * Float64(dy) + Float64(dz) * Float64(dz)
        )
        moment_live = Float32(distance) < cutoff
    fx, fy, fz = Float32(0.0), Float32(0.0), Float32(0.0)
    if moment_live:
        env, denv = _envelope(Float32(distance), cutoff, alpha, beta)
        fx, fy, fz = _thread_pair(
            distance, dx, dy, dz, env, denv, centres, grads, bins, bin_scale, Boolean(True), 0
        )
    gx, gy, gz = Float64(0.0), Float64(0.0), Float64(0.0)
    if pair_live:
        gx = Float64(fx) + Float64(ix)
        gy = Float64(fy) + Float64(iy)
        gz = Float64(fz) + Float64(iz)
    return pair_live, gx, gy, gz


@cute.jit
def _list_wide(
    q: Float32,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    live_limit: Float32,
    moments: Boolean,
    cutoff: Float32,
    alpha: Float32,
    beta: Float32,
    bin_scale: Float64,
    centres: cute.Tensor,
    grads: cute.Tensor,
    bins: cute.Pointer,
):
    """``long_range_from_list``: the wide group's term T_1 for one list slot (its own cutoff / tables; zero when not live or outside the wide cutoff)."""
    moment_live = Boolean(False)
    distance = Float64(1.0)
    if (q < live_limit) & moments & (q > Float32(0.0)):
        distance = cute.sqrt(
            Float64(dx) * Float64(dx) + Float64(dy) * Float64(dy) + Float64(dz) * Float64(dz)
        )
        moment_live = Float32(distance) < cutoff
    fx, fy, fz = Float32(0.0), Float32(0.0), Float32(0.0)
    if moment_live:
        env, denv = _envelope(Float32(distance), cutoff, alpha, beta)
        fx, fy, fz = _thread_pair(
            distance, dx, dy, dz, env, denv, centres, grads, bins, bin_scale, Boolean(True), 0
        )
    return Float64(fx), Float64(fy), Float64(fz)


@cute.jit
def _dense_force(
    same: Boolean,
    own: Boolean,
    px: Float32,
    py: Float32,
    pz: Float32,
    qx: Float32,
    qy: Float32,
    qz: Float32,
    cutoff: Float32,
    alpha: Float32,
    beta: Float32,
    bin_scale: Float64,
    centres: cute.Tensor,
    grads: cute.Tensor,
    bins: cute.Pointer,
):
    """T_ij for one same-sample column (zero outside the cutoff / sample)."""
    moment_live = Boolean(False)
    rx, ry, rz = Float64(0.0), Float64(0.0), Float64(0.0)
    distance = Float64(1.0)
    if same & (~own):
        rx = Float64(px) - Float64(qx)
        ry = Float64(py) - Float64(qy)
        rz = Float64(pz) - Float64(qz)
        distance = cute.sqrt(cute.max(rx * rx + ry * ry + rz * rz, Float64(1.0e-30)))
        moment_live = Float32(distance) < cutoff
    gx, gy, gz = Float64(0.0), Float64(0.0), Float64(0.0)
    if moment_live:
        env, denv = _envelope(Float32(distance), cutoff, alpha, beta)
        fx, fy, fz = _thread_pair(
            distance,
            Float32(rx),
            Float32(ry),
            Float32(rz),
            env,
            denv,
            centres,
            grads,
            bins,
            bin_scale,
            Boolean(True),
            0,
        )
        gx, gy, gz = Float64(fx), Float64(fy), Float64(fz)
    return moment_live, rx, ry, rz, gx, gy, gz


@cute.jit
def _scatter_column(acc_pos: cute.Tensor, column, gx: Float64, gy: Float64, gz: Float64):
    if gx != Float64(0.0):
        cute.arch.atomic_add(acc_pos.iterator + column * 3, -gx, scope="gpu")
    if gy != Float64(0.0):
        cute.arch.atomic_add(acc_pos.iterator + column * 3 + 1, -gy, scope="gpu")
    if gz != Float64(0.0):
        cute.arch.atomic_add(acc_pos.iterator + column * 3 + 2, -gz, scope="gpu")


@cute.kernel
def _row_compute(
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    cell: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    windows: cute.Tensor,
    bins: cute.Tensor,
    bin_scales: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    M: Int32,
    N: Int32,
    C: Int32,
    list_cutoff: Float32,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    SCALED_GOCC: cutlass.Constexpr,
    WIDE: cutlass.Constexpr = False,
    TILES: cutlass.Constexpr = False,
):
    """``TILES``: the dense group walks only the column tiles the row's tile lists in the dense tile CSR (``tile_rowptr`` / ``tile_cols``, 128-atom tiles, kept when the tile boxes are within the dense cutoff and the sample ranges overlap), not every pack column: the large-N cost is O(N x tiles in range) instead of O(N^2)."""
    cute.arch.griddepcontrol_launch_dependents()
    row, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    row64 = Int64(row)
    pack_start = Int64(row // N) * Int64(N)
    live_limit = Float32(2.0) * list_cutoff
    row_live = (amask.iterator + row64).load() != 0
    sample = (sid.iterator + row64).load()
    mask0 = (group_mask.iterator + row64 * 2).load()
    mask1 = (group_mask.iterator + row64 * 2 + 1).load()
    px = (pos.iterator + row64 * 3).load()
    py = (pos.iterator + row64 * 3 + 1).load()
    pz = (pos.iterator + row64 * 3 + 2).load()
    q0, dx0, dy0, dz0, col0, ix0, iy0, iz0 = _list_load(
        nbr_disp, nbr_dist, nbr_col, incoming_list, row64, thread, C, live_limit
    )
    same0, qx0, qy0, qz0 = _dense_load(pos, amask, sid, pack_start, thread, N, sample)
    same1, qx1, qy1, qz1 = _dense_load(pos, amask, sid, pack_start, thread + 128, N, sample)
    if (row == 0) & (row_live == Boolean(False)):
        cute.arch.griddepcontrol_wait()
    if row_live:
        direct_x = Float64((incoming_direct.iterator + row64 * 3).load())
        direct_y = Float64((incoming_direct.iterator + row64 * 3 + 1).load())
        direct_z = Float64((incoming_direct.iterator + row64 * 3 + 2).load())
        cutoff = (env_params.iterator + 0).load()
        alpha = (env_params.iterator + 1).load()
        beta = (env_params.iterator + 2).load()
        cutoff1 = (env_params.iterator + 3).load()
        alpha1 = (env_params.iterator + 4).load()
        beta1 = (env_params.iterator + 5).load()
        has0 = mask0 != Float32(0.0)
        has1 = mask1 != Float32(0.0)
        bin_scale = (bin_scales.iterator + 0).load()
        bin_scale1 = (bin_scales.iterator + 1).load()
        cute.arch.griddepcontrol_wait()
        shared_centres = cute.arch.alloc_smem(Float32, 512, alignment=16)
        shared_grads = cute.arch.alloc_smem(Float32, 1024, alignment=16)
        shared_bins = cute.arch.alloc_smem(Int32, BIN_COUNT * 4, alignment=16)
        centres0 = cute.make_tensor(shared_centres, cute.make_layout((128, 2), stride=(2, 1)))
        grads0 = cute.make_tensor(shared_grads, cute.make_layout((128, 4), stride=(4, 1)))
        centres1 = cute.make_tensor(shared_centres + 256, cute.make_layout((128, 2), stride=(2, 1)))
        grads1 = cute.make_tensor(shared_grads + 512, cute.make_layout((128, 4), stride=(4, 1)))
        bins0 = shared_bins
        bins1 = shared_bins + BIN_COUNT * 2
        if has0:
            _fill_group_tables(
                gocc,
                gmom,
                ER,
                EC,
                windows,
                bins,
                row,
                0,
                mask0,
                thread,
                centres0,
                grads0,
                bins0,
                SCALED_GOCC,
            )
        if has1:
            _fill_group_tables(
                gocc,
                gmom,
                ER,
                EC,
                windows,
                bins,
                row,
                1,
                mask1,
                thread,
                centres1,
                grads1,
                bins1,
                SCALED_GOCC,
            )
        cute.arch.sync_threads()

        ax = Float64(0.0)
        ay = Float64(0.0)
        az = Float64(0.0)
        vxx = Float64(0.0)
        vyy = Float64(0.0)
        vzz = Float64(0.0)
        vyz = Float64(0.0)
        vxz = Float64(0.0)
        vxy = Float64(0.0)

        for chunk in cutlass.range((C + 127) // 128, unroll=1):
            q, dx, dy, dz, col, ix, iy, iz = q0, dx0, dy0, dz0, col0, ix0, iy0, iz0
            first_q = (nbr_dist.iterator + row64 * Int64(C) + Int64(chunk * 128)).load()
            if (chunk > 0) & (first_q < live_limit):
                q, dx, dy, dz, col, ix, iy, iz = _list_load(
                    nbr_disp,
                    nbr_dist,
                    nbr_col,
                    incoming_list,
                    row64,
                    chunk * 128 + thread,
                    C,
                    live_limit,
                )
            if first_q < live_limit:
                pair_live, gx, gy, gz = _list_force(
                    q,
                    dx,
                    dy,
                    dz,
                    ix,
                    iy,
                    iz,
                    live_limit,
                    has0,
                    cutoff,
                    alpha,
                    beta,
                    bin_scale,
                    centres0,
                    grads0,
                    bins0,
                )
                if cutlass.const_expr(WIDE):
                    wx, wy, wz = _list_wide(
                        q,
                        dx,
                        dy,
                        dz,
                        live_limit,
                        has1,
                        cutoff1,
                        alpha1,
                        beta1,
                        bin_scale1,
                        centres1,
                        grads1,
                        bins1,
                    )
                    gx = gx + wx
                    gy = gy + wy
                    gz = gz + wz
                if pair_live:
                    _scatter_column(acc_pos, pack_start + Int64(col), gx, gy, gz)
                    rx, ry, rz = Float64(dx), Float64(dy), Float64(dz)
                    ax = ax + gx
                    ay = ay + gy
                    az = az + gz
                    vxx = vxx + rx * gx
                    vyy = vyy + ry * gy
                    vzz = vzz + rz * gz
                    vyz = vyz + Float64(0.5) * (ry * gz + rz * gy)
                    vxz = vxz + Float64(0.5) * (rx * gz + rz * gx)
                    vxy = vxy + Float64(0.5) * (rx * gy + ry * gx)

        if cutlass.const_expr(not WIDE) and has1:
            nt = (N + 127) // 128
            nk = nt
            first = Int64(0)
            tiles_base = Int64(0)
            use_csr = Boolean(False)
            if cutlass.const_expr(TILES):
                pack = Int64(row // N)
                a_tile = (row - Int32(pack) * N) // 128
                lo = (tile_rowptr.iterator + pack * Int64(nt + 1) + Int64(a_tile)).load()
                hi = (tile_rowptr.iterator + pack * Int64(nt + 1) + Int64(a_tile) + 1).load()
                if hi > lo:
                    use_csr = Boolean(True)
                    nk = hi - lo
                    first = Int64(lo)
                    tiles_base = pack * Int64(nt) * Int64(nt)
            for idx in cutlass.range(nk, unroll=1):
                chunk = idx
                if cutlass.const_expr(TILES):
                    if use_csr:
                        chunk = (tile_cols.iterator + tiles_base + first + Int64(idx)).load()
                j = chunk * 128 + thread
                same, qx, qy, qz = same0, qx0, qy0, qz0
                pre1 = (chunk == 1) & (~use_csr)
                pre0 = (chunk == 0) & (~use_csr)
                if pre1:
                    same, qx, qy, qz = same1, qx1, qy1, qz1
                if (~pre0) & (~pre1):
                    same, qx, qy, qz = _dense_load(pos, amask, sid, pack_start, j, N, sample)
                live, rx, ry, rz, gx, gy, gz = _dense_force(
                    same,
                    pack_start + Int64(j) == row64,
                    px,
                    py,
                    pz,
                    qx,
                    qy,
                    qz,
                    cutoff1,
                    alpha1,
                    beta1,
                    bin_scale1,
                    centres1,
                    grads1,
                    bins1,
                )
                if live:
                    _scatter_column(acc_pos, pack_start + Int64(j), gx, gy, gz)
                    ax = ax + gx
                    ay = ay + gy
                    az = az + gz
                    vxx = vxx + rx * gx
                    vyy = vyy + ry * gy
                    vzz = vzz + rz * gz
                    vyz = vyz + Float64(0.5) * (ry * gz + rz * gy)
                    vxz = vxz + Float64(0.5) * (rx * gz + rz * gx)
                    vxy = vxy + Float64(0.5) * (rx * gy + ry * gx)

        ax = _sum_warp64(ax, 0)
        ay = _sum_warp64(ay, 0)
        az = _sum_warp64(az, 0)
        vxx = _sum_warp64(vxx, 0)
        vyy = _sum_warp64(vyy, 0)
        vzz = _sum_warp64(vzz, 0)
        vyz = _sum_warp64(vyz, 0)
        vxz = _sum_warp64(vxz, 0)
        vxy = _sum_warp64(vxy, 0)
        partial = cute.arch.alloc_smem(Float64, 36, alignment=16)
        if lane == 0:
            (partial + warp * 9).store(ax)
            (partial + warp * 9 + 1).store(ay)
            (partial + warp * 9 + 2).store(az)
            (partial + warp * 9 + 3).store(vxx)
            (partial + warp * 9 + 4).store(vyy)
            (partial + warp * 9 + 5).store(vzz)
            (partial + warp * 9 + 6).store(vyz)
            (partial + warp * 9 + 7).store(vxz)
            (partial + warp * 9 + 8).store(vxy)
        cute.arch.sync_threads()
        if thread < 9:
            total = Float64(0.0)
            for part in cutlass.range_constexpr(4):
                total = total + (partial + part * 9 + thread).load()
            if thread == 0:
                total = total + direct_x
            if thread == 1:
                total = total + direct_y
            if thread == 2:
                total = total + direct_z
            if thread == 3:
                total = total + Float64(px) * direct_x
            if thread == 4:
                total = total + Float64(py) * direct_y
            if thread == 5:
                total = total + Float64(pz) * direct_z
            if thread == 6:
                total = total + Float64(0.5) * (Float64(py) * direct_z + Float64(pz) * direct_y)
            if thread == 7:
                total = total + Float64(0.5) * (Float64(px) * direct_z + Float64(pz) * direct_x)
            if thread == 8:
                total = total + Float64(0.5) * (Float64(px) * direct_y + Float64(py) * direct_x)
            if total != Float64(0.0):
                if thread < 3:
                    cute.arch.atomic_add(
                        acc_pos.iterator + row64 * 3 + Int64(thread), total, scope="gpu"
                    )
                else:
                    cute.arch.atomic_add(
                        acc_vir.iterator + Int64(sample) * 6 + Int64(thread - 3), total, scope="gpu"
                    )


@cute.jit
def preinitialized_launch(
    gocc: cute.Tensor,
    gmom: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    cell: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    windows: cute.Tensor,
    bins: cute.Tensor,
    bin_scales: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    acc_pos: cute.Tensor,
    acc_vir: cute.Tensor,
    dpos: cute.Tensor,
    virial: cute.Tensor,
    forces: cute.Tensor,
    stress: cute.Tensor,
    M: Int32,
    N: Int32,
    C: Int32,
    S: Int32,
    list_cutoff: Float32,
    tile_rowptr: cute.Tensor,
    tile_cols: cute.Tensor,
    GROUP_LOG2: cutlass.Constexpr,
    SCALED_GOCC: cutlass.Constexpr,
    WIDE: cutlass.Constexpr,
    TILES: cutlass.Constexpr,
    stream,
):
    THREADS = 128
    if cutlass.const_expr(GROUP_LOG2 == ROW_KERNEL):
        _row_compute(
            gocc,
            gmom,
            ER,
            EC,
            nbr_disp,
            nbr_dist,
            nbr_col,
            pos,
            cell,
            amask,
            sid,
            windows,
            bins,
            bin_scales,
            env_params,
            group_mask,
            incoming_list,
            incoming_direct,
            acc_pos,
            acc_vir,
            M,
            N,
            C,
            list_cutoff,
            tile_rowptr,
            tile_cols,
            SCALED_GOCC,
            WIDE,
            TILES,
        ).launch(grid=(M, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=True)
    else:
        PAIRS_L = THREADS >> (GROUP_LOG2 // 4)
        PAIRS_D = THREADS >> (GROUP_LOG2 % 4)
        _threadpair_compute(
            gocc,
            gmom,
            ER,
            EC,
            nbr_disp,
            nbr_dist,
            nbr_col,
            pos,
            cell,
            amask,
            sid,
            windows,
            bins,
            bin_scales,
            env_params,
            group_mask,
            incoming_list,
            incoming_direct,
            acc_pos,
            acc_vir,
            M,
            N,
            C,
            list_cutoff,
            GROUP_LOG2,
            SCALED_GOCC,
        ).launch(
            grid=(M * ((C + PAIRS_L - 1) // PAIRS_L + (N + PAIRS_D - 1) // PAIRS_D), 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )
    _finish_accumulators(cell, amask, acc_pos, acc_vir, dpos, virial, forces, stress, M, S).launch(
        grid=((M * 3 + 127) // 128 + (S + 3) // 4, 1, 1),
        block=(128, 1, 1),
        stream=stream,
        use_pdl=True,
    )


_COMPILED = {}


def _compiled(splits, group_log2, scaled_gocc, wide=False, tiles=False):
    key = (splits, group_log2, scaled_gocc, wide, tiles)
    if key not in _COMPILED:
        m, c, s = cute.sym_int(), cute.sym_int(), cute.sym_int()

        def fake(dtype, shape, stride):
            return make_fake_tensor(dtype, shape, stride=stride, assumed_align=dtype.width // 8)

        row = fake(Float32, (m, 3), (3, 1))
        cell = fake(Float32, (s, 3, 3), (9, 3, 1))
        ids = fake(Int32, (m,), (1,))
        disp = fake(Float32, (m, c, 3), (c * 3, 3, 1))
        dist = fake(Float32, (m, c), (c, 1))
        col = fake(Int32, (m, c), (c, 1))
        go = fake(Float32, (splits, m, 1024), (m * 1024, 1024, 1))
        gm = fake(Float32, (m, 2, 128), (256, 128, 1))
        cols_exp = fake(Int32, (go.shape[2],), (1,))
        windows = make_fake_tensor(Float32, (2, 128, 2), stride=(256, 2, 1), assumed_align=16)
        bins = fake(Int32, (2, BIN_COUNT, 2), (BIN_COUNT * 2, 2, 1))
        bin_scales = fake(Float64, (2,), (1,))
        env = fake(Float32, (2, 3), (3, 1))
        mask = fake(Float32, (m, 2), (2, 1))
        ap = fake(Float64, (m, 3), (3, 1))
        av = fake(Float64, (s, 6), (6, 1))
        stress = fake(Float32, (s, 6), (6, 1))
        tp = fake(Int32, (cute.sym_int(),), (1,))
        tc = fake(Int32, (cute.sym_int(),), (1,))
        _COMPILED[key] = cute.compile(
            preinitialized_launch,
            go,
            gm,
            ids,
            cols_exp,
            disp,
            dist,
            col,
            row,
            cell,
            ids,
            ids,
            windows,
            bins,
            bin_scales,
            env,
            mask,
            disp,
            row,
            ap,
            av,
            row,
            cell,
            row,
            stress,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(1),
            tp,
            tc,
            group_log2,
            scaled_gocc,
            wide,
            tiles,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return _COMPILED[key]


TILES_MIN_N = 4096


def uses_tiles(nbr_dist, tile_rowptr, tile_cols):
    """The dense group walks the tile CSR (large packs whose CSR has the layout ``geom_prep`` builds: (P, T + 1) row pointers, (P, T * T) columns)."""
    p, n, _ = map(int, nbr_dist.shape)
    t = (n + 127) // 128
    return (
        n >= TILES_MIN_N
        and tile_rowptr is not None
        and tile_cols is not None
        and tuple(tile_rowptr.shape) == (p, t + 1)
        and tuple(tile_cols.shape) == (p, t * t)
    )


def uses_row_kernel(nbr_dist, pos):
    p, n, c = map(int, nbr_dist.shape)
    m = p * n
    base_ctas = m * ((c + 127) // 128 + (n + 127) // 128)
    sms = torch.cuda.get_device_properties(pos.device).multi_processor_count
    return sms * 12 <= base_ctas and m < 1280 and c <= 128


def run_preinitialized(
    gocc,
    gmom,
    ER,
    EC,
    scaled_gocc,
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    cell,
    amask,
    sid,
    centres,
    widths,
    env_params,
    group_mask,
    list_cutoff,
    incoming_list,
    incoming_direct,
    dpos,
    virial,
    forces,
    stress,
    acc_pos,
    acc_vir,
    windows,
    bins,
    bin_scales,
    long_range_from_list=False,
    tile_rowptr=None,
    tile_cols=None,
):
    p, n, c = map(int, nbr_dist.shape)
    m = p * n
    s = int(cell.shape[0])
    base_ctas = m * ((c + 127) // 128 + (n + 127) // 128)
    sms = torch.cuda.get_device_properties(pos.device).multi_processor_count
    lanes_list = 2 if base_ctas < sms * 8 else 0
    lanes_dense = 2 if base_ctas < sms * 1.75 else 0
    group_log2 = lanes_list * 4 + lanes_dense
    tiles = uses_tiles(nbr_dist, tile_rowptr, tile_cols) and not long_range_from_list
    if base_ctas >= sms * 8 or long_range_from_list or tiles:
        group_log2 = ROW_KERNEL
    tp = (tile_rowptr.view(-1), tile_cols.view(-1)) if tiles else (amask.view(-1), amask.view(-1))
    _compiled(int(gocc.shape[0]), group_log2, bool(scaled_gocc), bool(long_range_from_list), tiles)(
        gocc,
        gmom.view(m, 2, 128),
        ER,
        EC,
        nbr_disp.view(m, c, 3),
        nbr_dist.view(m, c),
        nbr_col.view(m, c),
        pos.view(m, 3),
        cell,
        amask.view(m),
        sid.view(m),
        windows,
        bins,
        bin_scales,
        env_params,
        group_mask.view(m, 2),
        incoming_list.view(m, c, 3),
        incoming_direct.view(m, 3),
        acc_pos,
        acc_vir,
        dpos.view(m, 3),
        virial,
        forces.view(m, 3),
        stress,
        m,
        n,
        c,
        s,
        float(list_cutoff),
        tp[0],
        tp[1],
    )
