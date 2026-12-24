# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owned-row geometry with a per-warp (slot, group) work queue (graph-parallel MD chunk call, P = 1)."""

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Float64, Int16, Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from fold_pruned import MAP_COUNT, MAP_INV, MAP_OFFSET, MAP_WIDTH
from moments_rows import _pow2_f64, _sum_warp64
from owned_rows import _owned_finish, _pick3, _pick6
from rbf_model_bins_cache import BIN_COUNT

WARPS = 4
QCAP = 112


@cute.jit
def _envelope_rcp(
    distance: Float32, cutoff: Float32, inv_cutoff: Float32, alpha: Float32, beta: Float32
):
    """moments._envelope with the two fp32 divisions replaced by a precomputed 1 / cutoff and an approximate reciprocal of the distance (0 < distance < cutoff)."""
    x = cute.arch.fmax(distance * inv_cutoff, Float32(1.0e-30))
    xa = cute.math.exp2(alpha * cute.math.log2(x, fastmath=True), fastmath=True)
    base = cute.arch.fmax(Float32(1.0) - xa, Float32(0.0))
    env = Float32(0.0)
    denv = Float32(0.0)
    if base > Float32(0.0):
        bprev = cute.math.exp2(
            (beta - Float32(1.0)) * cute.math.log2(base, fastmath=True), fastmath=True
        )
        env = base * bprev
        denv = -(alpha * beta) * xa * bprev * cute.arch.rcp_approx(x * cutoff)
    return env, denv


@cute.jit
def _centre_term(
    centre,
    d: Float32,
    rx: Float32,
    ry: Float32,
    rz: Float32,
    centres: cute.Tensor,
    grads: cute.Tensor,
    t: Float32,
    u: Float32,
    bx: Float32,
    by: Float32,
    bz: Float32,
):
    """One candidate centre m: with g = exp(-z^2 / 2) (dropped for |z| >= 8) and c = gocc_m + gmom_m ."""
    cfrag = cute.make_rmem_tensor((2,), Float32)
    gfrag = cute.make_rmem_tensor((4,), Float32)
    cute.autovec_copy(centres[centre, None], cfrag)
    mu = cfrag[0]
    inv_width = cfrag[1]
    z = (d - mu) * inv_width
    if cute.math.abs(z) < Float32(8.0):
        gaussian = cute.math.exp2(Float32(-0.7213475204444817) * z * z, fastmath=True)
        cute.autovec_copy(grads[centre, None], gfrag)
        contraction = gfrag[0] + (gfrag[1] * rx + gfrag[2] * ry + gfrag[3] * rz)
        gc = gaussian * contraction
        t = t + gc
        u = cute.fma(gc, z * inv_width, u)
        bx = cute.fma(gaussian, gfrag[1], bx)
        by = cute.fma(gaussian, gfrag[2], by)
        bz = cute.fma(gaussian, gfrag[3], bz)
    return t, u, bx, by, bz


@cute.jit
def _fill_table(
    gocc: cute.Tensor,
    gocc4: cute.Tensor,
    occ: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    smap: cute.Pointer,
    row,
    lane,
    group: cutlass.Constexpr,
    mask: Float32,
    grads: cute.Tensor,
    SCALED_GOCC: cutlass.Constexpr,
):
    """The row's cotangent table of one group in original centre order (dead centres keep the CTA's zero fill)."""
    length = Int32((smap + group * MAP_WIDTH + MAP_COUNT).load())
    group_offset = Int32((smap + group * MAP_WIDTH + MAP_OFFSET).load())
    centre = cute.make_rmem_tensor((4,), Int32)
    occs = cute.make_rmem_tensor((4,), Float32)
    vals = cute.make_rmem_tensor((4, 4), Float32)
    for j in cutlass.range_constexpr(4):
        i = lane + 32 * j
        m = Int32((smap + group * MAP_WIDTH + MAP_INV + i).load())
        centre[j] = m
        occs[j] = occ[row, group, cute.max(m, Int32(0))]
        if cutlass.const_expr(SCALED_GOCC):
            if i < length:
                er = ER[row]
                for k in cutlass.range_constexpr(4):
                    col = group_offset + 4 * i + k
                    s = Float64(0.0)
                    for split in cutlass.range_constexpr(gocc.shape[0]):
                        s = s + Float64(gocc[split, row, col])
                    vals[k, j] = Float32(s * _pow2_f64(-(er + EC[col])))
        else:
            cute.autovec_copy(gocc4[row, (group_offset >> 2) + i, None], vals[None, j])
    for j in cutlass.range_constexpr(4):
        i = lane + 32 * j
        if i < length:
            vo = Float32(0.0)
            if occs[j] >= Float32(0.0):
                vo = vals[0, j] / (Float32(1.0) + occs[j])
            gpack = cute.make_rmem_tensor((4,), Float32)
            gpack[0] = vo * mask
            gpack[1] = -vals[1, j] * mask
            gpack[2] = -vals[2, j] * mask
            gpack[3] = -vals[3, j] * mask
            cute.autovec_copy(gpack, grads[group * 128 + centre[j], None])


@cute.jit
def _item(
    queue_f: cute.Tensor,
    queue_i: cute.Tensor,
    slot,
    valid,
    shared_centres: cute.Pointer,
    shared_bins: cute.Pointer,
    grads_base: cute.Pointer,
    cutoff0: Float32,
    inv_cutoff0: Float32,
    alpha0: Float32,
    beta0: Float32,
    bin_scale0: Float64,
    cutoff1: Float32,
    inv_cutoff1: Float32,
    alpha1: Float32,
    beta1: Float32,
    bin_scale1: Float64,
    acc_col: cute.Tensor,
    row_scale: Float64,
    ax: Float64,
    ay: Float64,
    az: Float64,
    vxx: Float64,
    vyy: Float64,
    vzz: Float64,
    vyz: Float64,
    vxz: Float64,
    vxy: Float64,
):
    """One queue item: group g's moments gradient G_g at one pair, added to the column, the row sum and the virial."""
    if valid:
        rec = cute.make_rmem_tensor((4,), Float32)
        cute.autovec_copy(queue_f[slot, None], rec)
        rx = rec[0]
        ry = rec[1]
        rz = rec[2]
        d32 = rec[3]
        code = queue_i[slot]
        wide = code < Int32(0)
        col = code
        cutoff = cutoff0
        inv_cutoff = inv_cutoff0
        alpha = alpha0
        beta = beta0
        bin_scale = bin_scale0
        group = Int32(0)
        if wide:
            col = Int32(-1) - code
            cutoff = cutoff1
            inv_cutoff = inv_cutoff1
            alpha = alpha1
            beta = beta1
            bin_scale = bin_scale1
            group = Int32(1)
        env, denv = _envelope_rcp(d32, cutoff, inv_cutoff, alpha, beta)
        centres = cute.make_tensor(
            shared_centres + group * 256, cute.make_layout((128, 2), stride=(2, 1))
        )
        grads = cute.make_tensor(
            grads_base + group * 512, cute.make_layout((128, 4), stride=(4, 1))
        )
        bins = shared_bins + group * (BIN_COUNT * 2)
        distance = Float64(d32)
        index = Int32(distance * bin_scale)
        index = cute.min(cute.max(index, Int32(0)), Int32(BIN_COUNT - 1))
        lower = Int32((bins + index * 2).load())
        end = Int32((bins + index * 2 + 1).load())
        ta, ua, bxa, bya, bza = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        tb, ub, bxb, byb, bzb = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        pairs = (end - lower) // 2
        for k in cutlass.range(pairs, unroll=1):
            centre = lower + 2 * k
            ta, ua, bxa, bya, bza = _centre_term(
                centre, d32, rx, ry, rz, centres, grads, ta, ua, bxa, bya, bza
            )
            tb, ub, bxb, byb, bzb = _centre_term(
                centre + 1, d32, rx, ry, rz, centres, grads, tb, ub, bxb, byb, bzb
            )
        if lower + 2 * pairs < end:
            ta, ua, bxa, bya, bza = _centre_term(
                end - 1, d32, rx, ry, rz, centres, grads, ta, ua, bxa, bya, bza
            )
        e64 = Float64(env)
        radial = Float64(denv) * Float64(ta + tb) - e64 * Float64(ua + ub)
        factor = Float64(0.0)
        if (distance >= Float64(2.0**-126)) & (distance <= Float64(2.0**126)):
            inv_distance = Float64(cute.rcp(d32, approx=True))
            inv_distance = inv_distance * cute.fma(-distance, inv_distance, Float64(2.0))
            factor = radial * inv_distance
        else:
            factor = radial / distance
        sx = Float64(rx)
        sy = Float64(ry)
        sz = Float64(rz)
        gx = (e64 * Float64(bxa + bxb) + factor * sx) * row_scale
        gy = (e64 * Float64(bya + byb) + factor * sy) * row_scale
        gz = (e64 * Float64(bza + bzb) + factor * sz) * row_scale
        column = Int64(col)
        if gx != Float64(0.0):
            cute.arch.atomic_add(acc_col.iterator + column * 3, -gx, scope="gpu")
        if gy != Float64(0.0):
            cute.arch.atomic_add(acc_col.iterator + column * 3 + 1, -gy, scope="gpu")
        if gz != Float64(0.0):
            cute.arch.atomic_add(acc_col.iterator + column * 3 + 2, -gz, scope="gpu")
        ax = ax + gx
        ay = ay + gy
        az = az + gz
        vxx = vxx + sx * gx
        vyy = vyy + sy * gy
        vzz = vzz + sz * gz
        vyz = vyz + Float64(0.5) * (sy * gz + sz * gy)
        vxz = vxz + Float64(0.5) * (sx * gz + sz * gx)
        vxy = vxy + Float64(0.5) * (sx * gy + sy * gx)
    return ax, ay, az, vxx, vyy, vzz, vyz, vxz, vxy


@cute.jit
def _ring(position):
    """Ring slot of a queue position in [0, 2 QCAP)."""
    slot = position
    if slot >= Int32(QCAP):
        slot = slot - Int32(QCAP)
    return slot


@cute.jit
def _flush_virial(
    acc_vir: cute.Tensor,
    sample,
    lane,
    vxx: Float64,
    vyy: Float64,
    vzz: Float64,
    vyz: Float64,
    vxz: Float64,
    vxy: Float64,
):
    vxx = _sum_warp64(vxx, 0)
    vyy = _sum_warp64(vyy, 0)
    vzz = _sum_warp64(vzz, 0)
    vyz = _sum_warp64(vyz, 0)
    vxz = _sum_warp64(vxz, 0)
    vxy = _sum_warp64(vxy, 0)
    if lane < 6:
        v = _pick6(lane, vxx, vyy, vzz, vyz, vxz, vxy)
        if v != Float64(0.0):
            cute.arch.atomic_add(acc_vir.iterator + Int64(sample) * 6 + Int64(lane), v, scope="gpu")


@cute.kernel
def _owned_queue_rows(
    gocc: cute.Tensor,
    occ: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    windows: cute.Tensor,
    bins: cute.Tensor,
    bin_scales: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    fold_map: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    acc_col: cute.Tensor,
    acc_vir: cute.Tensor,
    dpos: cute.Tensor,
    forces: cute.Tensor,
    M: Int32,
    C: Int32,
    list_cutoff: Float32,
    SCALED_GOCC: cutlass.Constexpr,
    ROWS_PER_WARP: cutlass.Constexpr,
):
    cute.arch.griddepcontrol_launch_dependents()
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    live_limit = Float32(2.0) * list_cutoff
    shared_centres = cute.arch.alloc_smem(Float32, 512, alignment=16)
    shared_bins = cute.arch.alloc_smem(Int16, BIN_COUNT * 4, alignment=16)
    shared_map = cute.arch.alloc_smem(Int16, 2 * MAP_WIDTH, alignment=16)
    shared_grads = cute.arch.alloc_smem(Float32, WARPS * 1024, alignment=16)
    shared_qf = cute.arch.alloc_smem(Float32, WARPS * QCAP * 4, alignment=16)
    shared_qi = cute.arch.alloc_smem(Int32, WARPS * QCAP, alignment=16)
    for piece in cutlass.range_constexpr(BIN_COUNT * 4 // (WARPS * 32)):
        index = thread + piece * (WARPS * 32)
        (shared_bins + index).store(Int16((bins.iterator + index).load()))
    for piece in cutlass.range_constexpr(512 // (WARPS * 32)):
        index = thread + piece * (WARPS * 32)
        (shared_centres + index).store((windows.iterator + index).load())
    for piece in cutlass.range_constexpr((2 * MAP_WIDTH + WARPS * 32 - 1) // (WARPS * 32)):
        index = thread + piece * (WARPS * 32)
        if index < 2 * MAP_WIDTH:
            (shared_map + index).store(Int16((fold_map.iterator + index).load()))
    zero4 = cute.make_rmem_tensor((4,), Float32)
    zero4.fill(0.0)
    all_grads = cute.make_tensor(shared_grads, cute.make_layout((WARPS * 256, 4), stride=(4, 1)))
    for piece in cutlass.range_constexpr(WARPS * 256 // (WARPS * 32)):
        cute.autovec_copy(zero4, all_grads[thread + piece * (WARPS * 32), None])
    cutoff0 = (env_params.iterator + 0).load()
    alpha0 = (env_params.iterator + 1).load()
    beta0 = (env_params.iterator + 2).load()
    cutoff1 = (env_params.iterator + 3).load()
    alpha1 = (env_params.iterator + 4).load()
    beta1 = (env_params.iterator + 5).load()
    bin_scale0 = (bin_scales.iterator + 0).load()
    bin_scale1 = (bin_scales.iterator + 1).load()
    inv_cutoff0 = Float32(1.0) / cutoff0
    inv_cutoff1 = Float32(1.0) / cutoff1
    cute.arch.sync_threads()
    grads_base = shared_grads + warp * 1024
    grads = cute.make_tensor(grads_base, cute.make_layout((256, 4), stride=(4, 1)))
    queue_f = cute.make_tensor(
        shared_qf + warp * (QCAP * 4), cute.make_layout((QCAP, 4), stride=(4, 1))
    )
    queue_i = cute.make_tensor(shared_qi + warp * QCAP, cute.make_layout((QCAP,), stride=(1,)))
    gocc4 = cute.make_tensor(gocc.iterator, cute.make_layout((M, 256, 4), stride=(1024, 4, 1)))
    lane_below = (Int32(1) << lane) - Int32(1)
    cute.arch.griddepcontrol_wait()

    vxx = Float64(0.0)
    vyy = Float64(0.0)
    vzz = Float64(0.0)
    vyz = Float64(0.0)
    vxz = Float64(0.0)
    vxy = Float64(0.0)
    current = Int32(-1)
    first_row = (block * WARPS + warp) * ROWS_PER_WARP
    for r in cutlass.range(ROWS_PER_WARP, unroll=1):
        row = first_row + r
        if row < M:
            row64 = Int64(row)
            row_live = (amask.iterator + row64).load() != 0
            if row_live:
                sample = (sid.iterator + row64).load()
                if sample != current:
                    if current >= Int32(0):
                        _flush_virial(acc_vir, current, lane, vxx, vyy, vzz, vyz, vxz, vxy)
                    vxx = Float64(0.0)
                    vyy = Float64(0.0)
                    vzz = Float64(0.0)
                    vyz = Float64(0.0)
                    vxz = Float64(0.0)
                    vxy = Float64(0.0)
                    current = sample
                mask0 = (group_mask.iterator + row64 * 2).load()
                mask1 = (group_mask.iterator + row64 * 2 + 1).load()
                has0 = mask0 != Float32(0.0)
                has1 = mask1 != Float32(0.0)
                cute.arch.sync_warp()
                q_next = live_limit
                if lane < C:
                    q_next = (nbr_dist.iterator + row64 * Int64(C) + Int64(lane)).load()
                if has0:
                    _fill_table(
                        gocc,
                        gocc4,
                        occ,
                        ER,
                        EC,
                        shared_map,
                        row,
                        lane,
                        0,
                        mask0,
                        grads,
                        SCALED_GOCC,
                    )
                if has1:
                    _fill_table(
                        gocc,
                        gocc4,
                        occ,
                        ER,
                        EC,
                        shared_map,
                        row,
                        lane,
                        1,
                        mask1,
                        grads,
                        SCALED_GOCC,
                    )
                cute.arch.sync_warp()

                row_scale = Float64(1.0)
                if cutlass.const_expr(not SCALED_GOCC):
                    row_scale = _pow2_f64(-ER[row])
                ax = Float64(0.0)
                ay = Float64(0.0)
                az = Float64(0.0)
                pending = Int32(0)
                head = Int32(0)
                for step in cutlass.range((C + 31) // 32, unroll=1):
                    q = q_next
                    first_q = cute.arch.shuffle_sync(q, 0)
                    if first_q < live_limit:
                        nslot = (step + 1) * 32 + lane
                        q_next = live_limit
                        if nslot < C:
                            q_next = (nbr_dist.iterator + row64 * Int64(C) + Int64(nslot)).load()
                        offset = row64 * Int64(C) + Int64(step * 32 + lane)
                        pair_live = q < live_limit
                        dx, dy, dz = Float32(0.0), Float32(0.0), Float32(0.0)
                        ix, iy, iz = Float32(0.0), Float32(0.0), Float32(0.0)
                        col = Int32(0)
                        if pair_live:
                            dx = (nbr_disp.iterator + offset * 3).load()
                            dy = (nbr_disp.iterator + offset * 3 + 1).load()
                            dz = (nbr_disp.iterator + offset * 3 + 2).load()
                            col = (nbr_col.iterator + offset).load()
                            ix = (incoming_list.iterator + offset * 3).load()
                            iy = (incoming_list.iterator + offset * 3 + 1).load()
                            iz = (incoming_list.iterator + offset * 3 + 2).load()
                        if pair_live & (
                            (ix != Float32(0.0)) | (iy != Float32(0.0)) | (iz != Float32(0.0))
                        ):
                            gx = Float64(ix)
                            gy = Float64(iy)
                            gz = Float64(iz)
                            column = Int64(col)
                            cute.arch.atomic_add(acc_col.iterator + column * 3, -gx, scope="gpu")
                            cute.arch.atomic_add(
                                acc_col.iterator + column * 3 + 1, -gy, scope="gpu"
                            )
                            cute.arch.atomic_add(
                                acc_col.iterator + column * 3 + 2, -gz, scope="gpu"
                            )
                            sx = Float64(dx)
                            sy = Float64(dy)
                            sz = Float64(dz)
                            ax = ax + gx
                            ay = ay + gy
                            az = az + gz
                            vxx = vxx + sx * gx
                            vyy = vyy + sy * gy
                            vzz = vzz + sz * gz
                            vyz = vyz + Float64(0.5) * (sy * gz + sz * gy)
                            vxz = vxz + Float64(0.5) * (sx * gz + sz * gx)
                            vxy = vxy + Float64(0.5) * (sx * gy + sy * gx)
                        moment = pair_live & (q > Float32(0.0))
                        act0 = moment & has0 & (q < cutoff0)
                        act1 = moment & has1 & (q < cutoff1)
                        ballot0 = cute.arch.vote_ballot_sync(act0)
                        ballot1 = cute.arch.vote_ballot_sync(act1)
                        count0 = Int32(cute.arch.popc(ballot0))
                        rec = cute.make_rmem_tensor((4,), Float32)
                        rec[0] = dx
                        rec[1] = dy
                        rec[2] = dz
                        rec[3] = q
                        cute.arch.sync_warp()
                        if act0:
                            p0 = _ring(pending + Int32(cute.arch.popc(ballot0 & lane_below)))
                            cute.autovec_copy(rec, queue_f[p0, None])
                            queue_i[p0] = col
                        if act1:
                            p1 = _ring(
                                pending + count0 + Int32(cute.arch.popc(ballot1 & lane_below))
                            )
                            cute.autovec_copy(rec, queue_f[p1, None])
                            queue_i[p1] = Int32(-1) - col
                        pending = pending + count0 + Int32(cute.arch.popc(ballot1))
                        cute.arch.sync_warp()
                        rounds = (pending - head) // 32
                        for rr in cutlass.range(rounds, unroll=1):
                            ax, ay, az, vxx, vyy, vzz, vyz, vxz, vxy = _item(
                                queue_f,
                                queue_i,
                                _ring(head + lane),
                                Boolean(True),
                                shared_centres,
                                shared_bins,
                                grads_base,
                                cutoff0,
                                inv_cutoff0,
                                alpha0,
                                beta0,
                                bin_scale0,
                                cutoff1,
                                inv_cutoff1,
                                alpha1,
                                beta1,
                                bin_scale1,
                                acc_col,
                                row_scale,
                                ax,
                                ay,
                                az,
                                vxx,
                                vyy,
                                vzz,
                                vyz,
                                vxz,
                                vxy,
                            )
                            head = head + Int32(32)
                        if head >= Int32(QCAP):
                            head = head - Int32(QCAP)
                            pending = pending - Int32(QCAP)
                if pending > head:
                    ax, ay, az, vxx, vyy, vzz, vyz, vxz, vxy = _item(
                        queue_f,
                        queue_i,
                        _ring(head + lane),
                        (head + lane) < pending,
                        shared_centres,
                        shared_bins,
                        grads_base,
                        cutoff0,
                        inv_cutoff0,
                        alpha0,
                        beta0,
                        bin_scale0,
                        cutoff1,
                        inv_cutoff1,
                        alpha1,
                        beta1,
                        bin_scale1,
                        acc_col,
                        row_scale,
                        ax,
                        ay,
                        az,
                        vxx,
                        vyy,
                        vzz,
                        vyz,
                        vxz,
                        vxy,
                    )
                direct_x = Float64((incoming_direct.iterator + row64 * 3).load())
                direct_y = Float64((incoming_direct.iterator + row64 * 3 + 1).load())
                direct_z = Float64((incoming_direct.iterator + row64 * 3 + 2).load())
                if lane == 0:
                    px = Float64((pos.iterator + row64 * 3).load())
                    py = Float64((pos.iterator + row64 * 3 + 1).load())
                    pz = Float64((pos.iterator + row64 * 3 + 2).load())
                    vxx = vxx + px * direct_x
                    vyy = vyy + py * direct_y
                    vzz = vzz + pz * direct_z
                    vyz = vyz + Float64(0.5) * (py * direct_z + pz * direct_y)
                    vxz = vxz + Float64(0.5) * (px * direct_z + pz * direct_x)
                    vxy = vxy + Float64(0.5) * (px * direct_y + py * direct_x)
                ax = _sum_warp64(ax, 0)
                ay = _sum_warp64(ay, 0)
                az = _sum_warp64(az, 0)
                if lane < 3:
                    total = _pick3(lane, ax + direct_x, ay + direct_y, az + direct_z)
                    (dpos.iterator + row64 * 3 + Int64(lane)).store(Float32(total))
                    (forces.iterator + row64 * 3 + Int64(lane)).store(Float32(0.0))
            else:
                if lane < 3:
                    (dpos.iterator + row64 * 3 + Int64(lane)).store(Float32(0.0))
                    (forces.iterator + row64 * 3 + Int64(lane)).store(Float32(0.0))
    if current >= Int32(0):
        _flush_virial(acc_vir, current, lane, vxx, vyy, vzz, vyz, vxz, vxy)


@cute.jit
def owned_queue_launch(
    gocc: cute.Tensor,
    occ: cute.Tensor,
    ER: cute.Tensor,
    EC: cute.Tensor,
    nbr_disp: cute.Tensor,
    nbr_dist: cute.Tensor,
    nbr_col: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    windows: cute.Tensor,
    bins: cute.Tensor,
    bin_scales: cute.Tensor,
    env_params: cute.Tensor,
    group_mask: cute.Tensor,
    fold_map: cute.Tensor,
    incoming_list: cute.Tensor,
    incoming_direct: cute.Tensor,
    acc_col: cute.Tensor,
    acc_vir: cute.Tensor,
    dpos: cute.Tensor,
    dpos_col: cute.Tensor,
    virial: cute.Tensor,
    forces: cute.Tensor,
    stress: cute.Tensor,
    M: Int32,
    C: Int32,
    NC: Int32,
    S: Int32,
    list_cutoff: Float32,
    SCALED_GOCC: cutlass.Constexpr,
    ROWS_PER_WARP: cutlass.Constexpr,
    stream,
):
    rows_per_cta = WARPS * ROWS_PER_WARP
    _owned_queue_rows(
        gocc,
        occ,
        ER,
        EC,
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        windows,
        bins,
        bin_scales,
        env_params,
        group_mask,
        fold_map,
        incoming_list,
        incoming_direct,
        acc_col,
        acc_vir,
        dpos,
        forces,
        M,
        C,
        list_cutoff,
        SCALED_GOCC,
        ROWS_PER_WARP,
    ).launch(
        grid=((M + rows_per_cta - 1) // rows_per_cta, 1, 1),
        block=(WARPS * 32, 1, 1),
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=7,
        preferred_smem_carveout=100,
    )
    _owned_finish(acc_col, acc_vir, dpos_col, virial, stress, NC, S).launch(
        grid=((NC * 3 + 255) // 256 + (S + 7) // 8, 1, 1),
        block=(256, 1, 1),
        stream=stream,
        use_pdl=True,
    )


_COMPILED = {}


def _compiled(splits, scaled_gocc, rows_per_warp):
    key = (splits, scaled_gocc, rows_per_warp)
    if key not in _COMPILED:
        m, c, s, nc = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()

        def fake(dtype, shape, stride, align=None):
            return make_fake_tensor(
                dtype, shape, stride=stride, assumed_align=align or dtype.width // 8
            )

        row = fake(Float32, (m, 3), (3, 1))
        ids = fake(Int32, (m,), (1,))
        disp = fake(Float32, (m, c, 3), (c * 3, 3, 1))
        dist = fake(Float32, (m, c), (c, 1))
        col = fake(Int32, (m, c), (c, 1))
        go = fake(Float32, (splits, m, 1024), (m * 1024, 1024, 1), 16)
        oc = fake(Float32, (m, 2, 128), (256, 128, 1))
        cols_exp = fake(Int32, (1024,), (1,))
        windows = make_fake_tensor(Float32, (2, 128, 2), stride=(256, 2, 1), assumed_align=16)
        bins = fake(Int32, (2, BIN_COUNT, 2), (BIN_COUNT * 2, 2, 1))
        bin_scales = fake(Float64, (2,), (1,))
        env = fake(Float32, (2, 3), (3, 1))
        mask = fake(Float32, (m, 2), (2, 1))
        fmap = fake(Int32, (2, MAP_WIDTH), (MAP_WIDTH, 1))
        acol = fake(Float64, (nc, 3), (3, 1))
        av = fake(Float64, (s, 6), (6, 1))
        dcol = fake(Float32, (nc, 3), (3, 1))
        vir = fake(Float32, (s, 3, 3), (9, 3, 1))
        st = fake(Float32, (s, 6), (6, 1))
        _COMPILED[key] = cute.compile(
            owned_queue_launch,
            go,
            oc,
            ids,
            cols_exp,
            disp,
            dist,
            col,
            row,
            ids,
            ids,
            windows,
            bins,
            bin_scales,
            env,
            mask,
            fmap,
            disp,
            row,
            acol,
            av,
            row,
            dcol,
            vir,
            row,
            st,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Float32(1),
            scaled_gocc,
            rows_per_warp,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    return _COMPILED[key]


def run_owned_queue(
    gocc,
    occ,
    ER,
    EC,
    scaled_gocc,
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    env_params,
    group_mask,
    list_cutoff,
    incoming_list,
    incoming_direct,
    acc_col,
    acc_vir,
    dpos,
    dpos_col,
    virial,
    forces,
    stress,
    windows,
    bins,
    bin_scales,
    fold_map,
):
    p, n, c = map(int, nbr_dist.shape)
    m = p * n
    s = int(virial.shape[0])
    nc = int(dpos_col.shape[0])
    rows_per_warp = 2 if m >= 32768 else 1
    _compiled(int(gocc.shape[0]), bool(scaled_gocc), rows_per_warp)(
        gocc,
        occ.view(m, 2, 128),
        ER,
        EC,
        nbr_disp.view(m, c, 3),
        nbr_dist.view(m, c),
        nbr_col.view(m, c),
        pos.view(m, 3),
        amask.view(m),
        sid.view(m),
        windows,
        bins,
        bin_scales,
        env_params,
        group_mask.view(m, 2),
        fold_map,
        incoming_list.view(m, c, 3),
        incoming_direct.view(m, 3),
        acc_col,
        acc_vir,
        dpos.view(m, 3),
        dpos_col,
        virial,
        forces.view(m, 3),
        stress,
        m,
        c,
        nc,
        s,
        float(list_cutoff),
    )
