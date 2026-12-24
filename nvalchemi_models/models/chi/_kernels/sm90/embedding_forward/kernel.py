# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chi v3 FUSED_EMBEDDING embedding forward (moments + readout + first norm) in CuTe DSL for H100."""

import math
import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack

F32 = cutlass.Float32
BF = cutlass.BFloat16
F64 = cutlass.Float64
I32 = cutlass.Int32

NB = 128
G = 2
HD = 512
HD2 = 1024
HD8 = 4096
ZMAX = 110


@cute.jit
def _silu(v: F32) -> F32:
    return v / (F32(1.0) + cute.math.exp(-v))


@cute.jit
def _warp_sum(v: F32) -> F32:
    for i in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> i)
    return v


@cute.jit
def _block_sum(v: F32, s_red: cute.Tensor, tid: I32, nwarps: cutlass.Constexpr) -> F32:
    """CTA-wide sum (fixed order)."""
    w = _warp_sum(v)
    lane = tid % 32
    wid = tid // 32
    if lane == 0:
        s_red[wid] = w
    cute.arch.sync_threads()
    t = F32(0.0)
    if lane < nwarps:
        t = s_red[lane]
    t = _warp_sum(t)
    cute.arch.sync_threads()
    return t


@cute.jit
def _store_a_planes(x: F32, planes: cute.Tensor, index: I32, plane_stride: I32):
    """Split exactly the producer's final RN fp32 value, in the original residual order."""
    h = x.to(BF)
    r = x - h.to(F32)
    m = r.to(BF)
    ln = (r - m.to(F32)).to(BF)
    planes[index] = h
    planes[plane_stride + index] = m
    planes[2 * plane_stride + index] = ln


@cute.jit
def _exp64(a: F64) -> F64:
    """exp(a) for a in [-700, 0], with an F64 degree-7 reduced-interval polynomial."""
    shifted = a * F64(1.4426950408889634) + F64(6755399441055744.0)
    kf = shifted - F64(6755399441055744.0)
    r = cute.math.fma(-kf, F64(6.93147180369123816490e-01), a)
    r = cute.math.fma(-kf, F64(1.90821492927058770002e-10), r)
    p = F64(0.00019915869191389535)
    p = cute.math.fma(p, r, F64(0.0013948580818093912))
    p = cute.math.fma(p, r, F64(0.008333266093189582))
    p = cute.math.fma(p, r, F64(0.04166621827440191))
    p = cute.math.fma(p, r, F64(0.16666666891074364))
    p = cute.math.fma(p, r, F64(0.5000000107749384))
    p = cute.math.fma(p, r, F64(0.9999999999797808))
    p = cute.math.fma(p, r, F64(1.0))
    ki = shifted.bitcast(cutlass.Int64) - cutlass.Int64(0x4338000000000000)
    scale = ((ki + cutlass.Int64(1023)) << cutlass.Int64(52)).bitcast(F64)
    return p * scale


@cute.jit
def _rcp64(x: F64) -> F64:
    """1/x for normal fp32-range values via a fp32 seed and two fp64 Newton steps."""
    y = cute.math.rcp(x.to(F32), approx=True, ftz=True).to(F64)
    y = cute.math.fma(y, cute.math.fma(-x, y, F64(1.0)), y)
    y = cute.math.fma(y, cute.math.fma(-x, y, F64(1.0)), y)
    return y


@cute.jit
def _log64(x: F64) -> F64:
    """ln(x) for x in [1e-30, 2^60], fp64: an fp32 seed y0 (absolute error < 1e-6) and one Newton step y1 = y0 + (x e^-y0 - 1) on the polynomial exp (quadratic: absolute error ~1e-13 or below)."""
    y0 = cute.math.log(x.to(F32), fastmath=True).to(F64)
    ey = _exp64(-y0)
    return y0 + cute.math.fma(x, ey, F64(-1.0))


@cute.jit
def _rsqrt64(x: F64) -> F64:
    """1 / sqrt(x) in fp64."""
    r = F64(0.0)
    if x > F64(1e-30) and x < F64(1e30):
        y = cute.math.rsqrt(x.to(F32), fastmath=True).to(F64)
        h = cute.math.fma(-(x * y), y, F64(1.0))
        y = cute.math.fma(y * F64(0.5), h, y)
        h = cute.math.fma(-(x * y), y, F64(1.0))
        r = cute.math.fma(y * F64(0.5), h, y)
    else:
        r = F64(1.0) / cute.math.sqrt(x)
    return r


@cute.jit
def _envelope64(d: F64, ic: F64, a: F64, b: F64) -> F64:
    """(1 - (d / c)^a)^b for d < c, else 0, in fp64 (ic = 1 / c)."""
    x = d * ic
    env = F64(0.0)
    if x < F64(1.0):
        xm = x if x > F64(1e-30) else F64(1e-30)
        t1 = a * _log64(xm)
        pw = F64(0.0)
        if t1 > F64(-700.0):
            pw = _exp64(t1)
        base = F64(1.0) - pw
        if base > F64(0.0):
            t2 = b * _log64(base)
            if t2 > F64(-700.0):
                env = _exp64(t2)
    return env


@cute.jit
def _publish_warp_compact_runs(
    s_f64: cute.Tensor,
    s_count: cute.Tensor,
    tid: I32,
    d64: F64,
    env: F64,
    rx: F64,
    ry: F64,
    rz: F64,
    MT: cutlass.Constexpr,
):
    """Compact only exact-zero envelopes, independently inside each warp/SG."""
    SG = MT // 128
    lane = tid % 32
    warp = tid // 32
    group = lane % SG
    active = env != F64(0.0)
    bits = cute.arch.vote_ballot_sync(active).to(cutlass.Uint32)
    pattern = cutlass.Uint32(0xFFFFFFFF // ((1 << SG) - 1))
    group_mask = pattern << group.to(cutlass.Uint32)
    below = (cutlass.Uint32(1) << lane.to(cutlass.Uint32)) - cutlass.Uint32(1)
    group_bits = bits & group_mask
    count = cute.arch.popc(group_bits)
    rank = cute.arch.popc(group_bits & below)
    if lane < SG:
        s_count[warp * SG + group] = count
    if active:
        slot = warp * 32 + group * (32 // SG) + rank
        s_f64[slot] = d64
        s_f64[MT + slot] = env
        s_f64[2 * MT + slot] = rx
        s_f64[3 * MT + slot] = ry
        s_f64[4 * MT + slot] = rz
    cute.arch.sync_threads()


@cute.jit
def _center_loop(
    s_f64: cute.Tensor,
    s_count: cute.Tensor,
    n_ent: I32,
    sg: I32,
    c64: F64,
    iw64: F64,
    acc_o: F64,
    acc_x: F64,
    acc_y: F64,
    acc_z: F64,
    MT: cutlass.Constexpr,
):
    """The SG slot subsequence with only exact-zero terms removed, two entries per step."""
    SG = MT // 128
    n_runs = (n_ent + 31) // 32
    for warp in cutlass.range(n_runs):
        count = s_count[warp * SG + sg]
        start = warp * 32 + sg * (32 // SG)
        npair = (count + 1) // 2
        for jp in cutlass.range(npair):
            e0 = start + 2 * jp
            has1 = 2 * jp + 1 < count
            e1 = e0 + 1 if has1 else e0
            t0 = (s_f64[e0] - c64) * iw64
            t1 = (s_f64[e1] - c64) * iw64
            q0 = t0 * t0
            q1 = t1 * t1
            a0 = q0 < F64(64.0)
            a1 = (q1 < F64(64.0)) and has1
            if a0 or a1:
                g0 = _exp64(F64(-0.5) * (q0 if a0 else F64(0.0)))
                g1 = _exp64(F64(-0.5) * (q1 if a1 else F64(0.0)))
                g0 = g0 * s_f64[MT + e0] if a0 else F64(0.0)
                g1 = g1 * s_f64[MT + e1] if a1 else F64(0.0)
                if a0:
                    acc_o = acc_o + g0
                    acc_x = acc_x + g0 * s_f64[2 * MT + e0]
                    acc_y = acc_y + g0 * s_f64[3 * MT + e0]
                    acc_z = acc_z + g0 * s_f64[4 * MT + e0]
                if a1:
                    acc_o = acc_o + g1
                    acc_x = acc_x + g1 * s_f64[2 * MT + e1]
                    acc_y = acc_y + g1 * s_f64[3 * MT + e1]
                    acc_z = acc_z + g1 * s_f64[4 * MT + e1]
    return acc_o, acc_x, acc_y, acc_z


@cute.jit
def _left_extent(sid: cute.Tensor, base: I32, local_row: I32, sid_i: I32, lane: I32) -> I32:
    """First pack-local index of the raw-id run that ends at local_row (one full warp, two ballots)."""
    total_left = local_row + 1
    step_left = (total_left + 31) // 32
    start_left = lane * step_left
    end_left = (lane + 1) * step_left - 1
    end_left = end_left if end_left < total_left else total_left - 1
    end_false = False
    if start_left < total_left:
        end_false = sid[base + end_left] != sid_i
    false_blocks = cute.arch.popc(cute.arch.vote_ballot_sync(end_false))
    first_block = false_blocks * step_left
    fine_false = False
    fine_left = first_block + lane
    if lane < step_left and fine_left < total_left:
        fine_false = sid[base + fine_left] != sid_i
    false_tail = cute.arch.popc(cute.arch.vote_ballot_sync(fine_false))
    return first_block + false_tail


@cute.jit
def _right_extent(
    sid: cute.Tensor, base: I32, local_row: I32, sid_i: I32, lane: I32, n_pack: cutlass.Constexpr
) -> I32:
    """Exclusive end of a contiguous raw-id run, by a reversed two-ballot search."""
    total_right = I32(n_pack) - local_row
    step_right = (total_right + I32(31)) // I32(32)
    start_right = lane * step_right
    end_right = (lane + I32(1)) * step_right - I32(1)
    end_right = end_right if end_right < total_right else total_right - I32(1)
    end_false = False
    if start_right < total_right:
        end_false = sid[base + I32(n_pack - 1) - end_right] != sid_i
    false_blocks = cute.arch.popc(cute.arch.vote_ballot_sync(end_false))
    first_block = false_blocks * step_right
    fine_false = False
    fine_right = first_block + lane
    if lane < step_right and fine_right < total_right:
        fine_false = sid[base + I32(n_pack - 1) - fine_right] != sid_i
    false_tail = cute.arch.popc(cute.arch.vote_ballot_sync(fine_false))
    return I32(n_pack) - (first_block + false_tail)


@cute.jit
def _leader_cs(
    charge: cute.Tensor,
    spin: cute.Tensor,
    u_vec: cute.Tensor,
    g_cs: cute.Tensor,
    cs64_out: cute.Tensor,
    scratch: cute.Tensor,
    row: I32,
    sr: I32,
    tid: I32,
    eps: F32,
    D: cutlass.Constexpr,
    MT: cutlass.Constexpr,
):
    """The sample's charge / spin embedding at its leader row (CTA-uniform call)."""
    NF = (D + MT - 1) // MT
    chg = charge[sr].to(F64)
    sp32 = spin[sr]
    sp32 = F32(-100.0) if sp32 == F32(0.0) else sp32
    spn = sp32.to(F64)
    qc = (chg * chg * u_vec[4 * D] + F64(2.0) * chg * u_vec[4 * D + 1]) + u_vec[4 * D + 2]
    qs = (spn * spn * u_vec[4 * D + 3] + F64(2.0) * spn * u_vec[4 * D + 4]) + u_vec[4 * D + 5]
    inv_d = F64(1.0 / D)
    rc = _rsqrt64(qc * inv_d + eps.to(F64))
    rs = _rsqrt64(qs * inv_d + eps.to(F64))
    CH = 4
    ss_cs = F64(0.0)
    for c0 in cutlass.range_constexpr(0, NF, CH):
        cn = min(CH, NF - c0)
        uq = []
        for c in cutlass.range_constexpr(c0, c0 + cn):
            o = c * MT + tid
            oc = o
            if cutlass.const_expr(D % MT != 0):
                oc = o if o < D else I32(D - 1)
            uq.append((u_vec[oc], u_vec[D + oc], u_vec[2 * D + oc], u_vec[3 * D + oc]))
        for k in cutlass.range_constexpr(cn):
            o = (c0 + k) * MT + tid
            cs_pre = rc * (chg * uq[k][0] + uq[k][1]) + rs * (spn * uq[k][2] + uq[k][3])
            act = _silu64(cs_pre)
            if cutlass.const_expr(D % MT != 0):
                act = act if o < D else F64(0.0)
            ss_cs = ss_cs + act * act
            if cutlass.const_expr(D % MT != 0):
                if o < D:
                    cs64_out[row * D + o] = act
            else:
                cs64_out[row * D + o] = act
    cs_sum = _block_sums64((ss_cs,), scratch, tid, MT)
    r_cs = _rnorm64(cs_sum[0], F64(D), eps)
    for c0 in cutlass.range_constexpr(0, NF, CH):
        cn = min(CH, NF - c0)
        vq = []
        for c in cutlass.range_constexpr(c0, c0 + cn):
            o = c * MT + tid
            oc = o
            if cutlass.const_expr(D % MT != 0):
                oc = o if o < D else I32(D - 1)
            vq.append((cs64_out[row * D + oc], g_cs[oc]))
        for k in cutlass.range_constexpr(cn):
            o = (c0 + k) * MT + tid
            if cutlass.const_expr(D % MT != 0):
                if o < D:
                    cs64_out[row * D + o] = (vq[k][0] * r_cs) * vq[k][1].to(F64)
            else:
                cs64_out[row * D + o] = (vq[k][0] * r_cs) * vq[k][1].to(F64)


@cute.kernel
def center_map_kernel(
    cen: cute.Tensor,
    wid: cute.Tensor,
    envp: cute.Tensor,
    source_rank: cute.Tensor,
    packed_source: cute.Tensor,
    center_meta: cute.Tensor,
):
    """Stable weight-only map of centers whose Gaussian support intersects the envelope."""
    tid, _, _ = cute.arch.thread_idx()
    grp = tid // NB
    lane = tid % 32
    warp = tid // 32
    c = cen[tid].to(F64)
    w = wid[tid].to(F64)
    cutoff = envp[grp * 3].to(F64)
    active = ((c + F64(8.0) * w) > F64(0.0)) and ((c - F64(8.0) * w) < cutoff)
    bits = cute.arch.vote_ballot_sync(active)
    nwarp = cute.arch.popc(bits).to(I32)
    before = (cutlass.Uint32(1) << lane.to(cutlass.Uint32)) - cutlass.Uint32(1)
    rank = cute.arch.popc(bits & before).to(I32)
    smem = cutlass.utils.SmemAllocator()
    counts = smem.allocate_tensor(I32, cute.make_layout(8), 16)
    if lane == 0:
        counts[warp] = nwarp
    cute.arch.sync_threads()
    count = I32(0)
    for widx in cutlass.range_constexpr(4):
        n = counts[grp * 4 + widx]
        count = count + n
        if widx < warp % 4:
            rank = rank + n
    source_rank[tid] = rank if active else I32(-1)
    if active:
        packed_source[grp * NB + rank] = tid % NB
    if tid % NB == 0:
        center_meta[grp] = count
        center_meta[2 + grp] = (count * 4 + 63) // 64


@cute.jit
def center_map_launch(
    cen, wid, envp, source_rank, packed_source, center_meta, stream: cuda.CUstream
):
    center_map_kernel(cen, wid, envp, source_rank, packed_source, center_meta).launch(
        grid=(1, 1, 1), block=(2 * NB, 1, 1), stream=stream
    )


@cute.kernel
def moments_kernel(
    disp: cute.Tensor,
    dist: cute.Tensor,
    pos: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    gmask: cute.Tensor,
    cen: cute.Tensor,
    wid: cute.Tensor,
    envp: cute.Tensor,
    occ_out: cute.Tensor,
    mo_out: cute.Tensor,
    source_rank: cute.Tensor,
    center_meta: cute.Tensor,
    u_vec: cute.Tensor,
    charge: cute.Tensor,
    spin: cute.Tensor,
    g_cs: cute.Tensor,
    cs64_out: cute.Tensor,
    leader_out: cute.Tensor,
    n_pack: cutlass.Constexpr,
    c_cap: I32,
    far: F32,
    M: I32,
    Mp: I32,
    eps: F32,
    D: cutlass.Constexpr,
    write_occ: cutlass.Constexpr,
    MT: cutlass.Constexpr,
    packed: cutlass.Constexpr,
    g1_first: cutlass.Constexpr,
    lead_first: cutlass.Constexpr,
    WIDE: cutlass.Constexpr = False,
    tile_rowptr: cute.Tensor = None,
    tile_cols: cute.Tensor = None,
    TILES: cutlass.Constexpr = False,
):
    cute.arch.griddepcontrol_launch_dependents()
    SG = MT // 128
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    s_f64 = smem.allocate_tensor(F64, cute.make_layout(5 * MT), 16)
    s_count = smem.allocate_tensor(I32, cute.make_layout((MT // 32) * SG), 16)
    s_pad = smem.allocate_tensor(I32, cute.make_layout(MT // 32), 16)

    lead_bid = bid - 2 * Mp
    work_bid = bid
    if cutlass.const_expr(lead_first):
        lead_bid = bid
        work_bid = bid - Mp
    if lead_bid >= 0 and lead_bid < Mp:
        crow = lead_bid
        cvrow = crow < M
        crr = crow if cvrow else I32(0)
        cprev = crr - 1 if crr > 0 else I32(0)
        c_am = amask[crr]
        c_sid = sid[crr]
        c_sp = sid[cprev]
        c_leader = cvrow and (c_am != 0) and ((crr == 0) or (c_sp != c_sid))
        cute.arch.griddepcontrol_wait()
        if c_leader:
            _leader_cs(charge, spin, u_vec, g_cs, cs64_out, s_f64, crow, c_sid, tid, eps, D, MT)
    else:
        if cutlass.const_expr(g1_first):
            grp = I32(1) if work_bid < Mp else I32(0)
        else:
            grp = I32(0) if work_bid < Mp else I32(1)
        row = work_bid if work_bid < Mp else work_bid - Mp
        vrow = row < M
        rr = row if vrow else I32(0)
        lst = grp == 0
        if cutlass.const_expr(WIDE):
            lst = grp >= 0
        sg = tid // 128
        m = tid % 128
        lane = tid % 32
        warp = tid // 32
        pack = rr // n_pack
        pbase = pack * n_pack
        am_i = amask[rr]
        sid_i = sid[rr]
        gm = gmask[rr * 2 + grp]
        gm = gm if vrow else F32(0.0)
        c32 = cen[grp * 128 + m]
        w32 = wid[grp * 128 + m]
        ec32 = envp[grp * 3]
        ea32 = envp[grp * 3 + 1]
        eb32 = envp[grp * 3 + 2]
        g1_base = pbase
        g1_count = I32(n_pack)
        if cutlass.const_expr(n_pack > MT and not WIDE):
            if grp == I32(1) and gm != F32(0.0):
                if tid < I32(32):
                    first = _left_extent(sid, pbase, rr - pbase, sid_i, tid)
                    last = _right_extent(sid, pbase, rr - pbase, sid_i, tid, n_pack)
                    if tid == I32(0):
                        s_pad[0] = first
                        s_pad[1] = last
                cute.arch.sync_threads()
                g1_base = pbase + s_pad[0]
                g1_count = s_pad[1] - s_pad[0]
        use_csr = I32(0)
        csr_lo = I32(0)
        csr_n = I32(0)
        if cutlass.const_expr(TILES):
            if grp == I32(1) and gm != F32(0.0):
                nt_ = (n_pack + 127) // 128
                a_t = (rr - pbase) // 128
                lo_ = tile_rowptr[pack * (nt_ + 1) + a_t]
                hi_ = tile_rowptr[pack * (nt_ + 1) + a_t + 1]
                if hi_ > lo_:
                    use_csr = I32(1)
                    csr_lo = pack * nt_ * nt_ + lo_
                    csr_n = hi_ - lo_
        cq = far
        cx = F32(0.0)
        cy = F32(0.0)
        cz = F32(0.0)
        ca = I32(0)
        cs_ = I32(-1)
        pix32 = F32(0.0)
        piy32 = F32(0.0)
        piz32 = F32(0.0)
        if lst:
            if gm != F32(0.0) and tid < c_cap:
                base0 = (rr * c_cap + tid) * 3
                cq = dist[rr * c_cap + tid]
                cx = disp[base0]
                cy = disp[base0 + 1]
                cz = disp[base0 + 2]
        else:
            if gm != F32(0.0):
                pix32 = pos[rr * 3]
                piy32 = pos[rr * 3 + 1]
                piz32 = pos[rr * 3 + 2]
                if use_csr != I32(0):
                    jl0 = tile_cols[csr_lo] * 128 + tid
                    if jl0 < n_pack:
                        j0 = pbase + jl0
                        ca = amask[j0]
                        cs_ = sid[j0]
                        cx = pos[j0 * 3]
                        cy = pos[j0 * 3 + 1]
                        cz = pos[j0 * 3 + 2]
                elif tid < g1_count:
                    j0 = g1_base + tid
                    if cutlass.const_expr(n_pack > MT):
                        ca = I32(1)
                        cs_ = sid_i
                    else:
                        ca = amask[j0]
                        cs_ = sid[j0]
                    cx = pos[j0 * 3]
                    cy = pos[j0 * 3 + 1]
                    cz = pos[j0 * 3 + 2]
        vrow and (am_i != 0)
        gm = gm if vrow else F32(0.0)
        o0 = F64(0.0)
        x0 = F64(0.0)
        y0 = F64(0.0)
        z0 = F64(0.0)
        if gm != F32(0.0):
            c64 = c32.to(F64)
            iw64 = _rcp64(w32.to(F64))
            ec = ec32.to(F64)
            ic = _rcp64(ec)
            ea = ea32.to(F64)
            eb = eb32.to(F64)
            cutoff2 = ec * ec
            cutoff2 = cutoff2 + cutoff2 * F64(7.105427357601002e-15)
            if ic == F64(0.0):
                cutoff2 = F64(math.inf)
            active_center = ((c64 + F64(8.0) * w32.to(F64)) > F64(0.0)) and (
                (c64 - F64(8.0) * w32.to(F64)) < ec
            )
            if lst:
                n_ch = (c_cap + MT - 1) // MT
                more = I32(1)
                for ch in cutlass.range(n_ch):
                    if more != I32(0):
                        nq = far
                        nx = F32(0.0)
                        ny = F32(0.0)
                        nz = F32(0.0)
                        ln = (ch + 1) * MT + tid
                        if ln < c_cap:
                            basen = (rr * c_cap + ln) * 3
                            nq = dist[rr * c_cap + ln]
                            nx = disp[basen]
                            ny = disp[basen + 1]
                            nz = disp[basen + 2]
                        d64 = F64(0.0)
                        env = F64(0.0)
                        rx = F64(0.0)
                        ry = F64(0.0)
                        rz = F64(0.0)
                        pad = not (cq < far)
                        if not pad:
                            rx = cx.to(F64)
                            ry = cy.to(F64)
                            rz = cz.to(F64)
                            d2 = rx * rx + ry * ry + rz * rz
                            if d2 < cutoff2:
                                d64 = cute.math.sqrt(d2)
                                env = _envelope64(d64, ic, ea, eb)
                        has_pad = cute.arch.vote_ballot_sync(pad) != cutlass.Uint32(0)
                        if lane == 0:
                            s_pad[warp] = I32(1) if has_pad else I32(0)
                        _publish_warp_compact_runs(s_f64, s_count, tid, d64, env, rx, ry, rz, MT)
                        n_ent = c_cap - ch * MT
                        n_ent = n_ent if n_ent < MT else I32(MT)
                        if active_center:
                            o0, x0, y0, z0 = _center_loop(
                                s_f64, s_count, n_ent, sg, c64, iw64, o0, x0, y0, z0, MT
                            )
                        npad = I32(0)
                        for w in cutlass.range_constexpr(MT // 32):
                            npad = npad + s_pad[w]
                        more = I32(1) if npad == I32(0) else I32(0)
                        cute.arch.sync_threads()
                        cq = nq
                        cx = nx
                        cy = ny
                        cz = nz
            else:
                pix = pix32.to(F64)
                piy = piy32.to(F64)
                piz = piz32.to(F64)
                ok_i = (am_i != 0) and (sid_i >= 0)
                n_ch1 = (g1_count + MT - 1) // MT
                if use_csr != I32(0):
                    n_ch1 = csr_n
                for ch1 in cutlass.range(n_ch1):
                    na = I32(0)
                    ns = I32(-1)
                    nx1 = F32(0.0)
                    ny1 = F32(0.0)
                    nz1 = F32(0.0)
                    if use_csr != I32(0):
                        if ch1 + 1 < csr_n:
                            jln = tile_cols[csr_lo + ch1 + 1] * 128 + tid
                            if jln < n_pack:
                                jg = pbase + jln
                                na = amask[jg]
                                ns = sid[jg]
                                nx1 = pos[jg * 3]
                                ny1 = pos[jg * 3 + 1]
                                nz1 = pos[jg * 3 + 2]
                    else:
                        jn = (ch1 + 1) * MT + tid
                        if jn < g1_count:
                            jg = g1_base + jn
                            if cutlass.const_expr(n_pack > MT):
                                na = I32(1)
                                ns = sid_i
                            else:
                                na = amask[jg]
                                ns = sid[jg]
                            nx1 = pos[jg * 3]
                            ny1 = pos[jg * 3 + 1]
                            nz1 = pos[jg * 3 + 2]
                    d641 = F64(0.0)
                    env1 = F64(0.0)
                    rx1 = F64(0.0)
                    ry1 = F64(0.0)
                    rz1 = F64(0.0)
                    if ok_i and ca != 0 and cs_ >= 0 and cs_ == sid_i:
                        rx1 = pix - cx.to(F64)
                        ry1 = piy - cy.to(F64)
                        rz1 = piz - cz.to(F64)
                        d2 = rx1 * rx1 + ry1 * ry1 + rz1 * rz1
                        d2 = d2 if d2 > F64(1e-30) else F64(1e-30)
                        if d2 < cutoff2:
                            d641 = cute.math.sqrt(d2)
                            env1 = _envelope64(d641, ic, ea, eb)
                    _publish_warp_compact_runs(s_f64, s_count, tid, d641, env1, rx1, ry1, rz1, MT)
                    n_ent1 = g1_count - ch1 * MT
                    if use_csr != I32(0):
                        n_ent1 = n_pack - tile_cols[csr_lo + ch1] * 128
                    n_ent1 = n_ent1 if n_ent1 < MT else I32(MT)
                    if active_center:
                        o0, x0, y0, z0 = _center_loop(
                            s_f64, s_count, n_ent1, sg, c64, iw64, o0, x0, y0, z0, MT
                        )
                    cute.arch.sync_threads()
                    ca = na
                    cs_ = ns
                    cx = nx1
                    cy = ny1
                    cz = nz1
        if cutlass.const_expr(SG > 1):
            s_f64[tid] = o0
            s_f64[MT + tid] = x0
            s_f64[2 * MT + tid] = y0
            s_f64[3 * MT + tid] = z0
            cute.arch.sync_threads()
        if cutlass.const_expr(packed):
            cute.arch.griddepcontrol_wait()
        if tid < 128:
            gg = gm.to(F64)
            if cutlass.const_expr(SG > 1):
                tot = [s_f64[v * MT + tid] for v in range(4)]
                for q in cutlass.range_constexpr(1, SG):
                    tot = [tot[v] + s_f64[v * MT + q * 128 + tid] for v in range(4)]
            else:
                tot = [o0, x0, y0, z0]
            tot = [tot[v] * gg for v in range(4)]
            if vrow:
                if cutlass.const_expr(write_occ):
                    occ_out[row * 256 + grp * 128 + tid] = tot[0].to(F32)
                else:
                    occ_out[row * 256 + grp * 128 + tid] = F32(0.0)
            l0 = tot[0] if tot[0] > F64(0.0) else F64(0.0)
            plane_stride = Mp * 1024
            lp = F64(0.0)
            if l0 > F64(0.0):
                u1 = F64(1.0) + l0
                lp = _log64(u1) + (l0 - (u1 - F64(1.0))) * _rcp64(u1)
            if cutlass.const_expr(packed):
                packed_rank = source_rank[grp * NB + tid]
                group_offset = I32(0) if grp == 0 else center_meta[2] * 64
                group_count = center_meta[grp]
                center_stride = (center_meta[2 + grp] * 64) // 4
                if packed_rank >= I32(0):
                    mb = row * 1024 + group_offset + packed_rank
                    _store_a_planes(lp.to(F32), mo_out, mb, plane_stride)
                    _store_a_planes((-tot[1]).to(F32), mo_out, mb + center_stride, plane_stride)
                    _store_a_planes((-tot[2]).to(F32), mo_out, mb + 2 * center_stride, plane_stride)
                    _store_a_planes((-tot[3]).to(F32), mo_out, mb + 3 * center_stride, plane_stride)
                tail_center = group_count + tid
                if tail_center < center_stride:
                    mb = row * 1024 + group_offset + tail_center
                    _store_a_planes(F32(0.0), mo_out, mb, plane_stride)
                    _store_a_planes(F32(0.0), mo_out, mb + center_stride, plane_stride)
                    _store_a_planes(F32(0.0), mo_out, mb + 2 * center_stride, plane_stride)
                    _store_a_planes(F32(0.0), mo_out, mb + 3 * center_stride, plane_stride)
            else:
                mb = row * 1024 + grp * 512 + tid
                _store_a_planes(lp.to(F32), mo_out, mb, plane_stride)
                _store_a_planes((-tot[1]).to(F32), mo_out, mb + 128, plane_stride)
                _store_a_planes((-tot[2]).to(F32), mo_out, mb + 256, plane_stride)
                _store_a_planes((-tot[3]).to(F32), mo_out, mb + 384, plane_stride)
        if cutlass.const_expr(not packed):
            cute.arch.griddepcontrol_wait()


@cute.jit
def moments_launch(
    disp,
    dist,
    pos,
    amask,
    sid,
    gmask,
    cen,
    wid,
    envp,
    occ_out,
    mo_out,
    source_rank,
    center_meta,
    u_vec,
    charge,
    spin,
    g_cs,
    cs64_out,
    leader_out,
    n_pack: cutlass.Constexpr,
    c_cap: I32,
    far: F32,
    M: I32,
    Mp: I32,
    eps: F32,
    D: cutlass.Constexpr,
    write_occ: cutlass.Constexpr,
    MT: cutlass.Constexpr,
    packed: cutlass.Constexpr,
    g1_first: cutlass.Constexpr,
    lead_first: cutlass.Constexpr,
    pdl: cutlass.Constexpr,
    WIDE: cutlass.Constexpr,
    tile_rowptr,
    tile_cols,
    TILES: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    moments_kernel(
        disp,
        dist,
        pos,
        amask,
        sid,
        gmask,
        cen,
        wid,
        envp,
        occ_out,
        mo_out,
        source_rank,
        center_meta,
        u_vec,
        charge,
        spin,
        g_cs,
        cs64_out,
        leader_out,
        n_pack,
        c_cap,
        far,
        M,
        Mp,
        eps,
        D,
        write_occ,
        MT,
        packed,
        g1_first,
        lead_first,
        WIDE,
        tile_rowptr,
        tile_cols,
        TILES,
    ).launch(
        grid=(3 * Mp, 1, 1),
        block=(MT, 1, 1),
        stream=stream,
        use_pdl=pdl,
        min_blocks_per_mp=(8 if MT == 128 else (4 if MT == 256 else 2)),
    )


PT = 256


@cute.kernel
def prep_kernel(
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    w8: cute.Tensor,
    w_cs: cute.Tensor,
    w_charge: cute.Tensor,
    b_charge: cute.Tensor,
    g_charge: cute.Tensor,
    w_spin: cute.Tensor,
    b_spin: cute.Tensor,
    g_spin: cute.Tensor,
    u_out: cute.Tensor,
    w_atom: cute.Tensor,
    g_atom: cute.Tensor,
    an_tab: cute.Tensor,
    D: I32,
    n_cs_ctas: I32,
    zmax: I32,
    eps: F32,
    fold: cutlass.Constexpr,
    table: cutlass.Constexpr,
):
    """Per-call weight-only operands: U1..U4 of charge_spin_linear, the stacked (or transposed, for the W' fold) readout weights, and (table mode) the atomic-embedding rows rms(w_atom[z], g_atom) of the node table."""
    MT = PT
    MT // 128
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    smem.allocate_tensor(F32, cute.make_layout(64), 16)
    s_f64 = smem.allocate_tensor(F64, cute.make_layout(16 * PT + 128), 16)
    pb = bid
    if pb < n_cs_ctas + 32:
        if pb < n_cs_ctas:
            acc = [F64(0.0) for _ in range(16)]
            for it in cutlass.range((D + PT - 1) // PT, unroll=2):
                kk = it * PT + tid
                if kk < D:
                    gc = g_charge[kk].to(F64)
                    gs = g_spin[kk].to(F64)
                    sc = [
                        w_charge[kk].to(F64) * gc,
                        b_charge[kk].to(F64) * gc,
                        w_spin[kk].to(F64) * gs,
                        b_spin[kk].to(F64) * gs,
                    ]
                    for r in cutlass.range_constexpr(4):
                        orow = pb * 4 + r
                        orow = orow if orow < D else D - 1
                        wc = w_cs[orow * (2 * D) + kk].to(F64)
                        ws = w_cs[orow * (2 * D) + D + kk].to(F64)
                        acc[r * 4] = acc[r * 4] + sc[0] * wc
                        acc[r * 4 + 1] = acc[r * 4 + 1] + sc[1] * wc
                        acc[r * 4 + 2] = acc[r * 4 + 2] + sc[2] * ws
                        acc[r * 4 + 3] = acc[r * 4 + 3] + sc[3] * ws
            for v in cutlass.range_constexpr(16):
                s_f64[v * PT + tid] = acc[v]
            cute.arch.sync_threads()
            if tid < 128:
                vv = tid // 8
                part = tid % 8
                ps_ = s_f64[vv * PT + part * 32]
                for i in cutlass.range_constexpr(1, 32):
                    ps_ = ps_ + s_f64[vv * PT + part * 32 + i]
                s_f64[16 * PT + tid] = ps_
            cute.arch.sync_threads()
            if tid < 16:
                tsum = s_f64[16 * PT + tid * 8]
                for i in cutlass.range_constexpr(1, 8):
                    tsum = tsum + s_f64[16 * PT + tid * 8 + i]
                o = pb * 4 + tid // 4
                if o < D:
                    u_out[(tid % 4) * D + o] = tsum
        elif cutlass.const_expr(fold):
            cb = pb - n_cs_ctas
            for it in cutlass.range_constexpr(2048 // MT):
                f = (cb * (2048 // MT) + it) * MT + tid
                e = (f % 512) * 128 + f // 512
                v0 = w_occ0[e]
                v1 = w_mom0[e]
                v2 = w_occ1[e]
                v3 = w_mom1[e]
                w8[f] = v0
                w8[65536 + f] = v1
                w8[2 * 65536 + f] = v1
                w8[3 * 65536 + f] = v1
                w8[4 * 65536 + f] = v2
                w8[5 * 65536 + f] = v3
                w8[6 * 65536 + f] = v3
                w8[7 * 65536 + f] = v3
        else:
            cb = pb - n_cs_ctas
            for it in cutlass.range_constexpr(2048 // MT):
                e = (cb * (2048 // MT) + it) * MT + tid
                v0 = w_occ0[e]
                v1 = w_mom0[e]
                v2 = w_occ1[e]
                v3 = w_mom1[e]
                w8[e] = v0
                w8[65536 + e] = v1
                w8[2 * 65536 + e] = v1
                w8[3 * 65536 + e] = v1
                w8[4 * 65536 + e] = v2
                w8[5 * 65536 + e] = v3
                w8[6 * 65536 + e] = v3
                w8[7 * 65536 + e] = v3
    elif pb == n_cs_ctas + 32:
        q = [F64(0.0) for _ in range(6)]
        for k in cutlass.range((D + PT - 1) // PT):
            o = k * PT + tid
            if o < D:
                wcd = w_charge[o].to(F64)
                bcd = b_charge[o].to(F64)
                wsd = w_spin[o].to(F64)
                bsd = b_spin[o].to(F64)
                q = [
                    q[0] + wcd * wcd,
                    q[1] + wcd * bcd,
                    q[2] + bcd * bcd,
                    q[3] + wsd * wsd,
                    q[4] + wsd * bsd,
                    q[5] + bsd * bsd,
                ]
        for j in cutlass.range_constexpr(6):
            s_f64[j * PT + tid] = q[j]
        cute.arch.sync_threads()
        if tid < 6:
            tq = F64(0.0)
            for t in cutlass.range(PT, unroll=8):
                tq = tq + s_f64[tid * PT + t]
            u_out[4 * D + tid] = tq
    else:
        if cutlass.const_expr(table):
            z = pb - n_cs_ctas - 33
            ss = F64(0.0)
            if z < zmax:
                for k in cutlass.range((D + PT - 1) // PT):
                    o = k * PT + tid
                    if o < D:
                        a = w_atom[z * D + o].to(F64)
                        ss = ss + a * a
            tot = _block_sums64((ss,), s_f64, tid, PT)
            r_a = _rnorm64(tot[0], D.to(F64), eps)
            for k in cutlass.range((D + PT - 1) // PT):
                o = k * PT + tid
                if o < D:
                    v = F32(0.0)
                    if z < zmax:
                        v = ((w_atom[z * D + o].to(F64) * r_a) * g_atom[o].to(F64)).to(F32)
                    an_tab[z * D + o] = v


@cute.jit
def prep_launch(
    w_occ0,
    w_mom0,
    w_occ1,
    w_mom1,
    w8,
    w_cs,
    w_charge,
    b_charge,
    g_charge,
    w_spin,
    b_spin,
    g_spin,
    u_out,
    w_atom,
    g_atom,
    an_tab,
    D: I32,
    n_cs_ctas: I32,
    zmax: I32,
    eps: F32,
    fold: cutlass.Constexpr,
    table: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    n_tab = 128 if cutlass.const_expr(table) else 0
    prep_kernel(
        w_occ0,
        w_mom0,
        w_occ1,
        w_mom1,
        w8,
        w_cs,
        w_charge,
        b_charge,
        g_charge,
        w_spin,
        b_spin,
        g_spin,
        u_out,
        w_atom,
        g_atom,
        an_tab,
        D,
        n_cs_ctas,
        zmax,
        eps,
        fold,
        table,
    ).launch(grid=(n_cs_ctas + 33 + n_tab, 1, 1), block=(PT, 1, 1), stream=stream)


@cute.kernel
def split_b_kernel(src: cute.Tensor, planes: cute.Tensor, n: I32, k: I32):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    i = bx * 256 + tx
    if i < n * k:
        row = i // k
        col = i % k
        x = src[row, col]
        h = x.to(cutlass.BFloat16)
        r = x - h.to(F32)
        m = r.to(cutlass.BFloat16)
        ln = (r - m.to(F32)).to(cutlass.BFloat16)
        planes[0, row, col] = h
        planes[1, row, col] = m
        planes[2, row, col] = ln


@cute.jit
def split_b_launch(src, planes, n: I32, k: I32, stream: cuda.CUstream):
    split_b_kernel(src, planes, n, k).launch(
        grid=((n * k + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
    )


_PRODUCTS = ((1, 1), (0, 2), (2, 0), (0, 1), (1, 0), (0, 0))


class G6:
    """C[:, :, s] = A[:, k-split s] @ B[:, k-split s]^T, A (Mp, K, 3) / B (N, K, 3): bf16 planes (hi, mid, lo), K-major; C (Mp, N, S) fp32."""

    def __init__(
        self,
        bM: int = 64,
        bN: int = 64,
        stages: int = 2,
        f1_mask: bool = False,
        f1_packed: bool = False,
        b_early: bool = False,
        wgn: int = 1,
        n_tail: bool = False,
        dedicated_producer: bool = True,
    ):
        self.bM, self.bN, self.bK = bM, bN, 64
        self.stages = stages
        self.f1_mask = f1_mask
        self.f1_packed = f1_packed
        self.b_early = b_early
        self.wgn = wgn
        self.n_tail = n_tail
        self.dedicated_producer = dedicated_producer
        self.nwg = (bM // 64) * wgn
        self.consumer_threads = 128 * self.nwg
        self.producer_warp = self.consumer_threads // 32 if dedicated_producer else 0
        self.threads = self.consumer_threads + (32 if dedicated_producer else 0)
        self.tile = (self.bM, self.bN, self.bK)

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        ktiles: I32,
        gmask: cute.Tensor,
        center_meta: cute.Tensor,
        M: I32,
        stream: cuda.CUstream,
    ):
        mC = cute.make_tensor(
            mC.iterator,
            cute.make_layout(
                mC.shape,
                stride=(
                    cute.assume(mC.layout.stride[0], divby=2),
                    1,
                    cute.assume(mC.layout.stride[2], divby=2),
                ),
            ),
        )
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            BF,
            BF,
            OperandMajorMode.K,
            OperandMajorMode.K,
            F32,
            (self.bM // 64, self.wgn, 1),
            tiler_mn=(64, self.bN // self.wgn),
        )
        a_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, self.tile, BF, 3 * self.stages
        )
        b_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, self.tile, BF, 3 * self.stages
        )
        a_slab = cute.cosize(cute.slice_(a_layout.outer, (None, None, 0)))
        b_slab = cute.cosize(cute.slice_(b_layout.outer, (None, None, 0)))
        a_box = cute.make_composed_layout(
            a_layout.inner,
            0,
            cute.make_layout(
                (a_layout.outer.shape[0], a_layout.outer.shape[1], 3),
                stride=(a_layout.outer.stride[0], a_layout.outer.stride[1], a_slab),
            ),
        )
        b_box = cute.make_composed_layout(
            b_layout.inner,
            0,
            cute.make_layout(
                (b_layout.outer.shape[0], b_layout.outer.shape[1], 3),
                stride=(b_layout.outer.stride[0], b_layout.outer.stride[1], b_slab),
            ),
        )
        tma_a, tA = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mA, a_box, (self.bM, self.bK, 3)
        )
        tma_b, tB = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), mB, b_box, (self.bN, self.bK, 3)
        )

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            group_bits: cute.struct.MemRange[I32, 8]
            sA: cute.struct.Align[cute.struct.MemRange[BF, cute.cosize(a_layout)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[BF, cute.cosize(b_layout)], 1024]

        self.shared_storage = SharedStorage
        grid_n = mC.shape[1] // self.bN
        if cutlass.const_expr(self.n_tail):
            grid_n = (mC.shape[1] + self.bN - 1) // self.bN
        grid = (mC.shape[0] // self.bM, grid_n, mC.shape[2])
        self.kernel(
            tma_a, tA, tma_b, tB, mC, tiled_mma, a_layout, b_layout, ktiles, gmask, center_meta, M
        ).launch(grid=grid, block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        mC3: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        ktiles: I32,
        gmask: cute.Tensor,
        center_meta: cute.Tensor,
        M: I32,
    ):
        if cutlass.const_expr(self.f1_packed and not self.b_early):
            cute.arch.griddepcontrol_wait()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        if warp_idx == self.producer_warp:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_b)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        active_groups = I32(3)
        if cutlass.const_expr(self.f1_mask):
            s_groups = storage.group_bits.get_tensor(cute.make_layout(8))
            if warp_idx < self.bM // 32:
                row = bidx * self.bM + tidx
                g0 = F32(0.0)
                g1 = F32(0.0)
                if row < M:
                    g0 = gmask[row * 2]
                    g1 = gmask[row * 2 + 1]
                ballot0 = cute.arch.vote_ballot_sync(g0 != F32(0.0))
                ballot1 = cute.arch.vote_ballot_sync(g1 != F32(0.0))
                bits0 = I32(1) if ballot0 != I32(0) else I32(0)
                bits1 = I32(2) if ballot1 != I32(0) else I32(0)
                if tidx % 32 == 0:
                    s_groups[warp_idx] = bits0 | bits1
            cute.arch.sync_threads()
            active_groups = s_groups[0]
            for wq in cutlass.range_constexpr(1, self.bM // 32):
                active_groups = active_groups | s_groups[wq]
        a_tile_bytes = cute.size_in_bytes(BF, cute.slice_(a_layout, (None, None, 0)))
        b_tile_bytes = cute.size_in_bytes(BF, cute.slice_(b_layout, (None, None, 0)))
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.nwg if self.dedicated_producer else self.threads // 32
            ),
            tx_count=3 * (a_tile_bytes + b_tile_bytes),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        a_slab = cute.cosize(cute.slice_(a_layout.outer, (None, None, 0)))
        b_slab = cute.cosize(cute.slice_(b_layout.outer, (None, None, 0)))
        sA_box = cute.make_tensor(
            sA.iterator,
            cute.make_layout(
                (a_layout.outer.shape[0], a_layout.outer.shape[1], 3, self.stages),
                stride=(a_layout.outer.stride[0], a_layout.outer.stride[1], a_slab, 3 * a_slab),
            ),
        )
        sB_box = cute.make_tensor(
            sB.iterator,
            cute.make_layout(
                (b_layout.outer.shape[0], b_layout.outer.shape[1], 3, self.stages),
                stride=(b_layout.outer.stride[0], b_layout.outer.stride[1], b_slab, 3 * b_slab),
            ),
        )
        gA = cute.local_tile(mA, (self.bM, self.bK, 3), (bidx, None, 0))
        gB = cute.local_tile(mB, (self.bN, self.bK, 3), (bidy, None, 0))
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA_box, 0, 3),
            cute.group_modes(gA, 0, 3),
        )
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB_box, 0, 3),
            cute.group_modes(gB, 0, 3),
        )

        if cutlass.const_expr(not self.dedicated_producer):
            wg_l = cute.arch.make_warp_uniform(tidx // 128)
            thr_mma_l = tiled_mma.get_slice(cute.make_layout(self.nwg, stride=128)(wg_l))
            mC_l = mC3[None, None, bidz]
            gC_l = cute.local_tile(mC_l, self.tile, (bidx, bidy, None), proj=(1, 1, None))
            tCgC_l = tiled_mma.get_slice(tidx).partition_C(gC_l)
            tCsA_l = thr_mma_l.partition_A(sA)
            tCsB_l = thr_mma_l.partition_B(sB)
            tCrA_l = tiled_mma.make_fragment_A(tCsA_l)
            tCrB_l = tiled_mma.make_fragment_B(tCsB_l)
            acc_l = cute.make_rmem_tensor(tCgC_l.shape, F32)
            tacc_l = cute.make_rmem_tensor(tCgC_l.shape, F32)
            acc_l.fill(0.0)
            nkb_l = cute.size(tCrA_l, mode=[2])

        pipeline.pipeline_init_wait(cluster_shape_mn=(1, 1))
        nsplit = mC3.shape[2]
        k0 = (bidz * ktiles) // nsplit
        kend = ((bidz + I32(1)) * ktiles) // nsplit
        kps = kend - k0
        if cutlass.const_expr(self.f1_mask):
            has0 = (active_groups & I32(1)) != I32(0)
            has1 = (active_groups & I32(2)) != I32(0)
            tiles0 = (
                center_meta[2] if cutlass.const_expr(self.f1_packed) else I32((4 * NB) // self.bK)
            )
            tiles1 = (
                center_meta[3] if cutlass.const_expr(self.f1_packed) else I32((4 * NB) // self.bK)
            )
            nactive = (tiles0 if has0 else I32(0)) + (tiles1 if has1 else I32(0))
            offset = tiles0 if (has1 and not has0) else I32(0)
            start = (bidz * nactive) // nsplit
            end = ((bidz + I32(1)) * nactive) // nsplit
            k0 = offset + start
            kps = end - start
        prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
        npre = kps if kps < self.stages else self.stages
        if cutlass.const_expr(self.b_early):
            b_pre = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            if warp_idx == self.producer_warp:
                for _ in cutlass.range(npre, unroll=1):
                    pipe.producer_acquire(b_pre)
                    bar = pipe.producer_get_barrier(b_pre)
                    cute.copy(
                        tma_b,
                        tBgB[(None, k0 + b_pre.count)],
                        tBsB[(None, b_pre.index)],
                        tma_bar_ptr=bar,
                    )
                    b_pre.advance()

        if cutlass.const_expr(not (self.f1_packed and not self.b_early)):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.producer_warp:
            for _ in cutlass.range(npre, unroll=1):
                if cutlass.const_expr(not self.b_early):
                    pipe.producer_acquire(prod_state)
                bar = pipe.producer_get_barrier(prod_state)
                cute.copy(
                    tma_a,
                    tAgA[(None, k0 + prod_state.count)],
                    tAsA[(None, prod_state.index)],
                    tma_bar_ptr=bar,
                )
                if cutlass.const_expr(not self.b_early):
                    cute.copy(
                        tma_b,
                        tBgB[(None, k0 + prod_state.count)],
                        tBsB[(None, prod_state.index)],
                        tma_bar_ptr=bar,
                    )
                pipe.producer_commit(prod_state)
                prod_state.advance()

        if cutlass.const_expr(self.dedicated_producer):
            if warp_idx == self.producer_warp:
                for _ in cutlass.range(kps - npre, unroll=1):
                    pipe.producer_acquire(prod_state)
                    bar = pipe.producer_get_barrier(prod_state)
                    cute.copy(
                        tma_a,
                        tAgA[(None, k0 + prod_state.count)],
                        tAsA[(None, prod_state.index)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, k0 + prod_state.count)],
                        tBsB[(None, prod_state.index)],
                        tma_bar_ptr=bar,
                    )
                    pipe.producer_commit(prod_state)
                    prod_state.advance()
                pipe.producer_tail(prod_state)
            else:
                wg = cute.arch.make_warp_uniform(tidx // 128)
                thr_mma = tiled_mma.get_slice(cute.make_layout(self.nwg, stride=128)(wg))
                mC = mC3[None, None, bidz]
                gC = cute.local_tile(mC, self.tile, (bidx, bidy, None), proj=(1, 1, None))
                tCgC = tiled_mma.get_slice(tidx).partition_C(gC)
                tCsA = thr_mma.partition_A(sA)
                tCsB = thr_mma.partition_B(sB)
                tCrA = tiled_mma.make_fragment_A(tCsA)
                tCrB = tiled_mma.make_fragment_B(tCsB)
                acc = cute.make_rmem_tensor(tCgC.shape, F32)
                tacc = cute.make_rmem_tensor(tCgC.shape, F32)
                acc.fill(0.0)
                nkb = cute.size(tCrA, mode=[2])

                read_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.stages
                )
                for _ in cutlass.range(kps, unroll=1):
                    pipe.consumer_wait(read_state)
                    cute.nvgpu.warpgroup.fence()
                    st = read_state.index
                    for pr in cutlass.range_constexpr(6):
                        pa, pb = _PRODUCTS[pr]
                        for kb in cutlass.range_constexpr(nkb):
                            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, pr != 0 or kb != 0)
                            cute.gemm(
                                tiled_mma,
                                tacc,
                                tCrA[(None, None, kb, st * 3 + pa)],
                                tCrB[(None, None, kb, st * 3 + pb)],
                                tacc,
                            )
                    cute.nvgpu.warpgroup.commit_group()
                    cute.nvgpu.warpgroup.wait_group(0)
                    for i in cutlass.range_constexpr(cute.size(acc)):
                        acc[i] = acc[i] + tacc[i]
                    if warp_idx % 4 == 0:
                        pipe.consumer_release(read_state)
                    read_state.advance()

                atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=64)
                if cutlass.const_expr(self.n_tail):
                    if bidy * self.bN + wg * 64 < mC3.shape[1]:
                        cute.copy(atom, acc, tCgC)
                else:
                    cute.copy(atom, acc, tCgC)
        else:
            read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.stages
            )
            for _ in cutlass.range(kps, unroll=1):
                pipe.consumer_wait(read_state)
                cute.nvgpu.warpgroup.fence()
                st = read_state.index
                for pr in cutlass.range_constexpr(6):
                    pa, pb = _PRODUCTS[pr]
                    for kb in cutlass.range_constexpr(nkb_l):
                        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, pr != 0 or kb != 0)
                        cute.gemm(
                            tiled_mma,
                            tacc_l,
                            tCrA_l[(None, None, kb, st * 3 + pa)],
                            tCrB_l[(None, None, kb, st * 3 + pb)],
                            tacc_l,
                        )
                cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                for i in cutlass.range_constexpr(cute.size(acc_l)):
                    acc_l[i] = acc_l[i] + tacc_l[i]
                pipe.consumer_release(read_state)
                read_state.advance()
                if warp_idx == 0 and prod_state.count < kps:
                    pipe.producer_acquire(prod_state)
                    bar = pipe.producer_get_barrier(prod_state)
                    cute.copy(
                        tma_a,
                        tAgA[(None, k0 + prod_state.count)],
                        tAsA[(None, prod_state.index)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        tma_b,
                        tBgB[(None, k0 + prod_state.count)],
                        tBsB[(None, prod_state.index)],
                        tma_bar_ptr=bar,
                    )
                    pipe.producer_commit(prod_state)
                    prod_state.advance()

            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=64)
            if cutlass.const_expr(self.n_tail):
                if bidy * self.bN + wg_l * 64 < mC3.shape[1]:
                    cute.copy(atom, acc_l, tCgC_l)
            else:
                cute.copy(atom, acc_l, tCgC_l)


@cute.jit
def _warp_sum64(v: F64) -> F64:
    for i in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> i)
    return v


@cute.jit
def _block_sums64(vals, s64: cute.Tensor, tid: I32, RT: cutlass.Constexpr):
    """All-thread fp64 sums, deterministic two-level butterfly."""
    nv = len(vals)
    nw = RT // 32
    lane = tid % 32
    warp = tid // 32
    partials = [_warp_sum64(vals[j]) for j in range(nv)]
    if lane == 0:
        for j in cutlass.range_constexpr(nv):
            s64[warp * nv + j] = partials[j]
    cute.arch.sync_threads()

    totals = [F64(0.0) for _ in range(nv)]
    if lane < nw:
        totals = [s64[lane * nv + j] for j in range(nv)]
    totals = [_warp_sum64(totals[j]) for j in range(nv)]

    cute.arch.sync_threads()
    return totals


@cute.jit
def _block_rnorms64(vals, s64: cute.Tensor, tid: I32, RT: cutlass.Constexpr, n: F64, eps: F32):
    """Fixed-order CTA sums followed by one FP64 reciprocal norm per CTA."""
    nv = len(vals)
    nw = RT // 32
    lane = tid % 32
    warp = tid // 32
    partials = [_warp_sum64(vals[j]) for j in range(nv)]
    if lane == 0:
        for j in cutlass.range_constexpr(nv):
            s64[warp * nv + j] = partials[j]
    cute.arch.sync_threads()

    if warp == 0:
        totals = [F64(0.0) for _ in range(nv)]
        if lane < nw:
            totals = [s64[lane * nv + j] for j in range(nv)]
        for step in cutlass.range_constexpr((nw - 1).bit_length()):
            offset = (1 << ((nw - 1).bit_length() - 1)) >> step
            totals = [
                totals[j] + cute.arch.shuffle_sync_bfly(totals[j], offset=offset) for j in range(nv)
            ]
        if lane == 0:
            for j in cutlass.range_constexpr(nv):
                s64[j] = _rnorm64(totals[j], n, eps)
    cute.arch.sync_threads()
    return [s64[j] for j in range(nv)]


@cute.jit
def _silu64(v: F64) -> F64:
    """Stable SiLU: exponentiate -abs(v) (polynomial fp64 exp; below -700 the exponential underflows to an exact 0), with no clipping or saturation."""
    na = -cute.math.abs(v)
    e = F64(0.0)
    if na > F64(-700.0):
        e = _exp64(na)
    d = F64(1.0) + e
    y = cute.math.fma(d, F64(-8.0 / 17.0), F64(24.0 / 17.0))
    for _ in cutlass.range_constexpr(4):
        y = cute.math.fma(y, cute.math.fma(-d, y, F64(1.0)), y)
    value = v * y
    if v < F64(0.0):
        value = value * e
    return value


@cute.jit
def _rnorm64(ss: F64, n: F64, eps: F32) -> F64:
    """1 / sqrt(ss / n + eps) in fp64 (fp32-seeded Newton reciprocal square root, see _rsqrt64)."""
    return _rsqrt64(ss * (F64(1.0) / n) + eps.to(F64))


@cute.jit
def _row_vector_view(
    t: cute.Tensor, start: I32, count: cutlass.Constexpr, dtype: cutlass.Constexpr
):
    nbytes = min(16, count * dtype.width // 8)
    ptr = cute.make_ptr(
        dtype, (t.iterator + start).toint(), cute.AddressSpace.gmem, assumed_align=nbytes
    )
    return cute.make_tensor(ptr, cute.make_layout(count))


@cute.jit
def _store_row_plane_vectors(
    src: cute.Tensor, planes: cute.Tensor, index: I32, plane_stride: I32, RPT: cutlass.Constexpr
):
    x = src.load()
    h = x.to(BF)
    r = x - h.to(F32)
    m = r.to(BF)
    ln = (r - m.to(F32)).to(BF)
    rb = cute.make_rmem_tensor(RPT, BF)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), BF, num_bits_per_copy=min(128, 16 * RPT)
    )
    rb.store(h)
    gh = _row_vector_view(planes, index, RPT, BF)
    cute.copy(atom, rb, gh)
    rb.store(m)
    gm = _row_vector_view(planes, plane_stride + index, RPT, BF)
    cute.copy(atom, rb, gm)
    rb.store(ln)
    gl = _row_vector_view(planes, 2 * plane_stride + index, RPT, BF)
    cute.copy(atom, rb, gl)


@cute.kernel
def row1_kernel(
    part: cute.Tensor,
    bias: cute.Tensor,
    amask: cute.Tensor,
    h_out: cute.Tensor,
    a1_out: cute.Tensor,
    M: I32,
    Mp: I32,
    S: cutlass.Constexpr,
    save: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    col = tid * RPT
    vrow = row < M
    rr = row if vrow else I32(0)
    live = (amask[rr] != 0) and vrow
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=min(128, 32 * RPT)
    )
    rb = cute.make_rmem_tensor(RPT, F32)
    rp = cute.make_rmem_tensor(RPT, F32)
    rh = cute.make_rmem_tensor(RPT, F32)
    ra = cute.make_rmem_tensor(RPT, F32)
    gb = _row_vector_view(bias, col, RPT, F32)
    cute.copy(atom, gb, rb)
    bs = rb.load().to(F64)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if live:
        gp = _row_vector_view(part, row * HD2 + col, RPT, F32)
        cute.copy(atom, gp, rp)
        hs = rp.load().to(F64)
        for split in cutlass.range_constexpr(1, S):
            gp = _row_vector_view(part, (split * Mp + row) * HD2 + col, RPT, F32)
            cute.copy(atom, gp, rp)
            hs = hs + rp.load().to(F64)
        hv = hs + bs
        if cutlass.const_expr(save):
            rh.store(hv.to(F32))
        else:
            rh.fill(0.0)
        for c in cutlass.range_constexpr(RPT):
            ra[c] = _silu64(hv[c]).to(F32)
    else:
        rh.fill(0.0)
        ra.fill(0.0)
    if vrow:
        gh = _row_vector_view(h_out, row * HD2 + col, RPT, F32)
        cute.copy(atom, rh, gh)
    _store_row_plane_vectors(ra, a1_out, row * HD2 + col, Mp * HD2, RPT)


@cute.jit
def row1_launch(
    part,
    bias,
    amask,
    h_out,
    a1_out,
    M: I32,
    Mp: I32,
    S: cutlass.Constexpr,
    save: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    row1_kernel(part, bias, amask, h_out, a1_out, M, Mp, S, save, RPT).launch(
        grid=(Mp, 1, 1), block=(HD2 // RPT, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=1
    )


@cute.kernel
def row2_kernel(
    part: cute.Tensor,
    amask: cute.Tensor,
    Z32: cute.Tensor,
    w_atom: cute.Tensor,
    g_atom: cute.Tensor,
    g_disp: cute.Tensor,
    p2_out: cute.Tensor,
    a3_out: cute.Tensor,
    M: I32,
    Mp: I32,
    eps: F32,
    D: cutlass.Constexpr,
    S: cutlass.Constexpr,
    save: cutlass.Constexpr,
    table: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
):
    RT = D // RPT
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    col = tid * RPT
    smem = cutlass.utils.SmemAllocator()
    s64 = smem.allocate_tensor(F64, cute.make_layout(2 * 32), 16)
    vrow = row < M
    rr = row if vrow else I32(0)
    live = (amask[rr] != 0) and vrow
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=min(128, 32 * RPT)
    )
    rgd = cute.make_rmem_tensor(RPT, F32)
    ggd = _row_vector_view(g_disp, col, RPT, F32)
    cute.copy(atom, ggd, rgd)
    gd = rgd.load()
    if cutlass.const_expr(not table):
        z = Z32[rr * 2]
        rga = cute.make_rmem_tensor(RPT, F32)
        rav = cute.make_rmem_tensor(RPT, F32)
        gga = _row_vector_view(g_atom, col, RPT, F32)
        gav = _row_vector_view(w_atom, z * D + col, RPT, F32)
        cute.copy(atom, gga, rga)
        cute.copy(atom, gav, rav)
        ga = rga.load()
        a64 = rav.load().to(F64)
    rp = cute.make_rmem_tensor(RPT, F32)
    rsave = cute.make_rmem_tensor(RPT, F32)
    rd = cute.make_rmem_tensor(RPT, F32)
    vs = cute.make_rmem_tensor(RPT, F64)
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    if live:
        gp = _row_vector_view(part, row * D + col, RPT, F32)
        cute.copy(atom, gp, rp)
        ps = rp.load().to(F64)
        for split in cutlass.range_constexpr(1, S):
            gp = _row_vector_view(part, (split * Mp + row) * D + col, RPT, F32)
            cute.copy(atom, gp, rp)
            ps = ps + rp.load().to(F64)
        for c in cutlass.range_constexpr(RPT):
            vs[c] = _silu64(ps[c])
        if cutlass.const_expr(save):
            rsave.store(ps.to(F32))
        else:
            rsave.fill(0.0)
        gsave = _row_vector_view(p2_out, row * D + col, RPT, F32)
        cute.copy(atom, rsave, gsave)
        ss_d = F64(0.0)
        for c in cutlass.range_constexpr(RPT):
            ss_d = ss_d + vs[c] * vs[c]
        if cutlass.const_expr(table):
            r_d = _block_rnorms64((ss_d,), s64, tid, RT, F64(D), eps)[0]
        else:
            ss_a = F64(0.0)
            for c in cutlass.range_constexpr(RPT):
                ss_a = ss_a + a64[c] * a64[c]
            rn = _block_rnorms64((ss_d, ss_a), s64, tid, RT, F64(D), eps)
            r_d = rn[0]
            r_a = rn[1]
        for c in cutlass.range_constexpr(RPT):
            rd[c] = ((vs[c] * r_d) * gd[c].to(F64)).to(F32)
        if cutlass.const_expr(table):
            _store_row_plane_vectors(rd, a3_out, row * D + col, Mp * D, RPT)
        else:
            _store_row_plane_vectors(rd, a3_out, row * 2 * D + D + col, Mp * 2 * D, RPT)
            ra = cute.make_rmem_tensor(RPT, F32)
            for c in cutlass.range_constexpr(RPT):
                ra[c] = ((a64[c] * r_a) * ga[c].to(F64)).to(F32)
            _store_row_plane_vectors(ra, a3_out, row * 2 * D + col, Mp * 2 * D, RPT)
    else:
        rsave.fill(0.0)
        rd.fill(0.0)
        if vrow:
            gsave = _row_vector_view(p2_out, row * D + col, RPT, F32)
            cute.copy(atom, rsave, gsave)
        if cutlass.const_expr(table):
            _store_row_plane_vectors(rd, a3_out, row * D + col, Mp * D, RPT)
        else:
            _store_row_plane_vectors(rd, a3_out, row * 2 * D + col, Mp * 2 * D, RPT)
            _store_row_plane_vectors(rd, a3_out, row * 2 * D + D + col, Mp * 2 * D, RPT)


@cute.jit
def row2_launch(
    part,
    amask,
    Z32,
    w_atom,
    g_atom,
    g_disp,
    p2_out,
    a3_out,
    M: I32,
    Mp: I32,
    eps: F32,
    D: cutlass.Constexpr,
    S: cutlass.Constexpr,
    save: cutlass.Constexpr,
    table: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    row2_kernel(
        part, amask, Z32, w_atom, g_atom, g_disp, p2_out, a3_out, M, Mp, eps, D, S, save, table, RPT
    ).launch(
        grid=(Mp, 1, 1), block=(D // RPT, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=1
    )


@cute.kernel
def row3_kernel(
    part: cute.Tensor,
    amask: cute.Tensor,
    sid: cute.Tensor,
    charge: cute.Tensor,
    spin: cute.Tensor,
    dataset_id: cute.Tensor,
    g_node: cute.Tensor,
    w_charge: cute.Tensor,
    b_charge: cute.Tensor,
    w_spin: cute.Tensor,
    b_spin: cute.Tensor,
    u_vec: cute.Tensor,
    g_cs: cute.Tensor,
    w_ds: cute.Tensor,
    g_in0: cute.Tensor,
    node_out: cute.Tensor,
    x0_out: cute.Tensor,
    xsp_out: cute.Tensor,
    xec_out: cute.Tensor,
    tpart: cute.Tensor,
    Z32: cute.Tensor,
    M: I32,
    Mp: I32,
    eps: F32,
    D: cutlass.Constexpr,
    S: cutlass.Constexpr,
    save: cutlass.Constexpr,
    wsp: cutlass.Constexpr,
    wec: cutlass.Constexpr,
    St: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
    cs64: cute.Tensor,
    leader_map: cute.Tensor,
    n_pack: cutlass.Constexpr,
):
    RT = D // RPT
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    col = tid * RPT
    smem = cutlass.utils.SmemAllocator()
    s64 = smem.allocate_tensor(F64, cute.make_layout(2 * 32), 16)
    sr = sid[row]
    live = amask[row] != 0
    sc = sr if sr > 0 else I32(0)
    dsid = dataset_id[sc]
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=min(128, 32 * RPT)
    )
    atom64 = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), F64, num_bits_per_copy=min(128, 64 * RPT)
    )
    atomb = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), BF, num_bits_per_copy=min(128, 16 * RPT)
    )
    rgn = cute.make_rmem_tensor(RPT, F32)
    rgi = cute.make_rmem_tensor(RPT, F32)
    rds = cute.make_rmem_tensor(RPT, F32)
    ggn = _row_vector_view(g_node, col, RPT, F32)
    ggi = _row_vector_view(g_in0, col, RPT, F32)
    gds = _row_vector_view(w_ds, dsid * D + col, RPT, F32)
    cute.copy(atom, ggn, rgn)
    cute.copy(atom, ggi, rgi)
    cute.copy(atom, gds, rds)
    gn = rgn.load()
    gi = rgi.load()
    dsv = rds.load()
    zr = I32(0)
    if cutlass.const_expr(St > 0):
        zr = Z32[row * 2]
    s_lead = smem.allocate_tensor(I32, cute.make_layout(2), 8)
    if tid < 32:
        lpack = row // n_pack
        lbase = lpack * n_pack
        lfirst = lbase + _left_extent(sid, lbase, row - lbase, sr, tid)
        if tid == 0:
            s_lead[0] = lfirst
    cute.arch.sync_threads()
    rp = cute.make_rmem_tensor(RPT, F32)
    rpre = cute.make_rmem_tensor(RPT, F32)
    rxs = cute.make_rmem_tensor(RPT, F32)
    rxn = cute.make_rmem_tensor(RPT, F32)
    rxb = cute.make_rmem_tensor(RPT, BF)
    raux = cute.make_rmem_tensor(RPT, F64)
    rus = cute.make_rmem_tensor(RPT, F64)
    cute.arch.griddepcontrol_wait()
    if live:
        leader = s_lead[0]
        gcs = _row_vector_view(cs64, leader * D + col, RPT, F64)
        cute.copy(atom64, gcs, raux)
        csv = raux.load()
        gp = _row_vector_view(part, row * D + col, RPT, F32)
        cute.copy(atom, gp, rp)
        ps = rp.load().to(F64)
        for split in cutlass.range_constexpr(1, S):
            gp = _row_vector_view(part, (split * Mp + row) * D + col, RPT, F32)
            cute.copy(atom, gp, rp)
            ps = ps + rp.load().to(F64)
        if cutlass.const_expr(St > 0):
            gt = _row_vector_view(tpart, zr * D + col, RPT, F64)
            cute.copy(atom64, gt, raux)
            ts = raux.load()
            for split in cutlass.range_constexpr(1, St):
                gt = _row_vector_view(tpart, (split * 128 + zr) * D + col, RPT, F64)
                cute.copy(atom64, gt, raux)
                ts = ts + raux.load()
            ps = ts + ps
        for c in cutlass.range_constexpr(RPT):
            rus[c] = _silu64(ps[c])
        if cutlass.const_expr(save):
            rpre.store(ps.to(F32))
        else:
            rpre.fill(0.0)
        gpre = _row_vector_view(node_out, row * D + col, RPT, F32)
        cute.copy(atom, rpre, gpre)
        ss_u = F64(0.0)
        for c in cutlass.range_constexpr(RPT):
            ss_u = ss_u + rus[c] * rus[c]
        r_u = _block_rnorms64((ss_u,), s64, tid, RT, F64(D), eps)[0]
        for c in cutlass.range_constexpr(RPT):
            rxs[c] = ((((rus[c] * r_u) * gn[c].to(F64)) + dsv[c].to(F64)) + csv[c]).to(F32)
        gx = _row_vector_view(x0_out, row * D + col, RPT, F32)
        cute.copy(atom, rxs, gx)
        ss_x = F64(0.0)
        for c in cutlass.range_constexpr(RPT):
            ss_x = ss_x + rxs[c].to(F64) * rxs[c].to(F64)
        s_xnorm = cute.make_tensor(s64.iterator + 32, cute.make_layout(32))
        r_x = _block_rnorms64((ss_x,), s_xnorm, tid, RT, F64(D), eps)[0]
        for c in cutlass.range_constexpr(RPT):
            rxn[c] = ((rxs[c].to(F64) * r_x) * gi[c].to(F64)).to(F32)
        if cutlass.const_expr(wsp):
            rxb.store(rxn.load().to(BF))
        else:
            rxb.fill(0.0)
        if cutlass.const_expr(not wec):
            rxn.fill(0.0)
        gsp = _row_vector_view(xsp_out, row * D + col, RPT, BF)
        gec = _row_vector_view(xec_out, row * D + col, RPT, F32)
        cute.copy(atomb, rxb, gsp)
        cute.copy(atom, rxn, gec)
    else:
        rpre.fill(0.0)
        rxb.fill(0.0)
        gpre = _row_vector_view(node_out, row * D + col, RPT, F32)
        gx = _row_vector_view(x0_out, row * D + col, RPT, F32)
        gsp = _row_vector_view(xsp_out, row * D + col, RPT, BF)
        gec = _row_vector_view(xec_out, row * D + col, RPT, F32)
        cute.copy(atom, rpre, gpre)
        cute.copy(atom, rpre, gx)
        cute.copy(atomb, rxb, gsp)
        cute.copy(atom, rpre, gec)


@cute.jit
def row3_launch(
    part,
    amask,
    sid,
    charge,
    spin,
    dataset_id,
    g_node,
    w_charge,
    b_charge,
    w_spin,
    b_spin,
    u_vec,
    g_cs,
    w_ds,
    g_in0,
    node_out,
    x0_out,
    xsp_out,
    xec_out,
    tpart,
    Z32,
    M: I32,
    Mp: I32,
    eps: F32,
    D: cutlass.Constexpr,
    S: cutlass.Constexpr,
    save: cutlass.Constexpr,
    wsp: cutlass.Constexpr,
    wec: cutlass.Constexpr,
    St: cutlass.Constexpr,
    RPT: cutlass.Constexpr,
    cs64,
    leader_map,
    minb: cutlass.Constexpr,
    n_pack: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    row3_kernel(
        part,
        amask,
        sid,
        charge,
        spin,
        dataset_id,
        g_node,
        w_charge,
        b_charge,
        w_spin,
        b_spin,
        u_vec,
        g_cs,
        w_ds,
        g_in0,
        node_out,
        x0_out,
        xsp_out,
        xec_out,
        tpart,
        Z32,
        M,
        Mp,
        eps,
        D,
        S,
        save,
        wsp,
        wec,
        St,
        RPT,
        cs64,
        leader_map,
        n_pack,
    ).launch(
        grid=(M, 1, 1), block=(D // RPT, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=minb
    )


@cute.kernel
def fold_readout64_kernel(
    w_occ0: cute.Tensor,
    w_mom0: cute.Tensor,
    w_occ1: cute.Tensor,
    w_mom1: cute.Tensor,
    w_post1: cute.Tensor,
    wf_out: cute.Tensor,
    packed_source: cute.Tensor,
    center_meta: cute.Tensor,
    packed: cutlass.Constexpr,
):
    """W'[o,b,m] = sum_h Wpost1[o,b,h] Wbasis[b,h,m], in fp64."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    f = bid * PT + tid
    if f < HD2 * 8 * NB:
        col = f % (8 * NB)
        o = f // (8 * NB)
        acc = F64(0.0)
        m = col % NB
        b = col // NB
        valid = True
        if cutlass.const_expr(packed):
            cols0 = center_meta[2] * 64
            cols1 = center_meta[3] * 64
            grp = I32(0) if col < cols0 else I32(1)
            local_col = col if grp == 0 else col - cols0
            center_stride = (center_meta[grp] + 15) // 16 * 16
            valid = False
            if col < cols0 + cols1 and center_stride > I32(0):
                rank = local_col % center_stride
                comp = local_col // center_stride
                if rank < center_meta[grp]:
                    m = packed_source[grp * NB + rank]
                    b = grp * 4 + comp
                    valid = True
        if valid:
            for h in cutlass.range(HD, unroll=1):
                i = h * NB + m
                basis = F64(0.0)
                if b == 0:
                    basis = w_occ0[i].to(F64)
                elif b < 4:
                    basis = w_mom0[i].to(F64)
                elif b == 4:
                    basis = w_occ1[i].to(F64)
                else:
                    basis = w_mom1[i].to(F64)
                post = w_post1[o * HD8 + b * HD + h].to(F64)
                acc = cute.math.fma(post, basis, acc)
        wf_out[f] = acc.to(wf_out.element_type)


@cute.jit
def fold_readout64_launch(
    w_occ0,
    w_mom0,
    w_occ1,
    w_mom1,
    w_post1,
    wf_out,
    packed_source,
    center_meta,
    packed: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    fold_readout64_kernel(
        w_occ0, w_mom0, w_occ1, w_mom1, w_post1, wf_out, packed_source, center_meta, packed
    ).launch(grid=((HD2 * 8 * NB + PT - 1) // PT, 1, 1), block=(PT, 1, 1), stream=stream)


@cute.kernel
def atomic_rows64_kernel(
    w_atom: cute.Tensor, g_atom: cute.Tensor, an_out: cute.Tensor, D: I32, zmax: I32, eps: F32
):
    """an[z,k] = w_atom[z,k] / sqrt(mean(w_atom[z,:]^2)+eps) * g_atom[k]."""
    tid, _, _ = cute.arch.thread_idx()
    z, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    ss = smem.allocate_tensor(F64, cute.make_layout(PT + 1), 16)
    local_sum = F64(0.0)
    n_it = (D + PT - 1) // PT
    for it in cutlass.range(n_it, unroll=1):
        k = it * PT + tid
        if z < zmax and k < D:
            v = w_atom[z * D + k].to(F64)
            local_sum = cute.math.fma(v, v, local_sum)
    ss[tid] = local_sum
    cute.arch.sync_threads()
    if tid == 0:
        total = F64(0.0)
        for t in cutlass.range(PT, unroll=1):
            total = total + ss[t]
        ss[PT] = F64(1.0) / cute.math.sqrt(total / D.to(F64) + eps.to(F64))
    cute.arch.sync_threads()
    inv_rms = ss[PT]
    for it in cutlass.range(n_it, unroll=1):
        k = it * PT + tid
        if k < D:
            value = F64(0.0)
            if z < zmax:
                value = (w_atom[z * D + k].to(F64) * inv_rms) * g_atom[k].to(F64)
            an_out[z * D + k] = value.to(an_out.element_type)


@cute.jit
def atomic_rows64_launch(
    w_atom, g_atom, an_out, D: I32, zmax: I32, table_rows: I32, eps: F32, stream: cuda.CUstream
):
    atomic_rows64_kernel(w_atom, g_atom, an_out, D, zmax, eps).launch(
        grid=(table_rows, 1, 1), block=(PT, 1, 1), stream=stream
    )


@cute.kernel
def node_atomic64_kernel(
    an64: cute.Tensor,
    w_node: cute.Tensor,
    atom_pre_out: cute.Tensor,
    D: I32,
    zmax: I32,
    table_rows: I32,
):
    """T[z,o] = sum_k an64[z,k] * w_node[o,k], atomic half only."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    f = bid * PT + tid
    if f < table_rows * D:
        z = f // D
        o = f % D
        acc = F64(0.0)
        if z < zmax:
            for k in cutlass.range(D, unroll=1):
                a = an64[z * D + k].to(F64)
                b = w_node[o * (2 * D) + k].to(F64)
                acc = cute.math.fma(a, b, acc)
        atom_pre_out[f] = acc.to(atom_pre_out.element_type)


@cute.jit
def node_atomic64_launch(
    an64, w_node, atom_pre_out, D: I32, zmax: I32, table_rows: I32, stream: cuda.CUstream
):
    node_atomic64_kernel(an64, w_node, atom_pre_out, D, zmax, table_rows).launch(
        grid=((table_rows * D + PT - 1) // PT, 1, 1), block=(PT, 1, 1), stream=stream
    )


_COMPILED = {}
_WS = {}
_WEIGHT_ENTRIES = 4
_ARENA = {}
_retired = []


def _grow(name, shape, dtype, dev):
    """A ``shape`` view of the (name, device) buffer, grown to a power of two when it is too small (the old one retired, never freed here)."""
    numel = 1
    for s in shape:
        numel *= int(s)
    key = (name, str(dev))
    buf = _ARENA.get(key)
    if buf is None or buf.numel() < numel or buf.dtype != dtype:
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty((1 << max(int(numel) - 1, 1).bit_length(),), dtype=dtype, device=dev)
        _ARENA[key] = buf
    return buf[:numel].view(*shape)


_SM_COUNT = {}
_WEIGHTS = {}  # wkey -> (weakrefs of the weight inputs, versions, properties)


def _forget_weight_set(wkey):
    """A weakref callback: the entries of one weight set die with its weights."""

    def forget(_ref):
        prev = _WEIGHTS.get(wkey)
        if prev is not None and any(r() is None for r in prev[0]):
            del _WEIGHTS[wkey]
            _WS.pop(wkey, None)

    return forget


TILES_MIN_N = 4096


def _t(x):
    """1-D or N-D dynamic-layout CuTe view of a torch tensor (no copy)."""
    return from_dlpack(x, assumed_align=4).mark_layout_dynamic()


def _t64(x):
    """Own FP64 allocation, passed at base address (CUDA allocation >=256B)."""
    return from_dlpack(x, assumed_align=16).mark_layout_dynamic()


def _t3(x):
    return from_dlpack(x, assumed_align=16).mark_layout_dynamic(leading_dim=1)


def _compile(key, fn, *args):
    c = _COMPILED.get(key)
    if c is None:
        c = cute.compile(fn, *args)
        _COMPILED[key] = c
    return c


def _sm_count(dev):
    n = _SM_COUNT.get(dev)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _SM_COUNT[dev] = n
    return n


def _plan(Mp, N, K, nsm):
    """Balance CTA startup, k64 work, and split-partial write/read traffic."""
    default_n = 64 if Mp <= 64 or (Mp <= 128 and N <= 1280) else 128
    bM, bN = 64, default_n
    resident_ctas = 1
    stages = 3
    tiles = (Mp // bM) * ((N + bN - 1) // bN)
    ktiles = K // 64
    startup_ktiles = stages + 1
    partial_io_bytes = 2 * bM * bN * 4
    operand_stage_bytes = 3 * (bM + bN) * 64 * 2

    def cost(split):
        capacity = resident_ctas * nsm
        waves = (tiles * split + capacity - 1) // capacity
        cta_work = waves * ((ktiles + split - 1) // split + startup_ktiles)
        partial_work = (split - 1) * tiles * partial_io_bytes / (nsm * operand_stage_bytes)
        return cta_work + partial_work, waves, split

    split_limit = max(1, min(16, K // 128))
    S = min(range(1, split_limit + 1), key=cost)
    ctas = tiles * S
    if Mp % 128 == 0 and N % 128 == 0 and ctas <= nsm and 100 * ctas < 85 * nsm:
        tiles2 = (Mp // 128) * (N // 128)
        S2 = max(1, min(nsm // tiles2, ktiles // 2))
        if 10 * tiles2 * S2 > 11 * ctas:
            return 128, 128, S2, 2, 1
    return bM, bN, S, stages, bN // 64


def _rows192(plan, Mp, N, K, nsm):
    """Deep grids whose 64-row tiling quantizes badly: 192-row CTAs (three m64 warpgroups sharing each B tile) with N / 16-wide columns, two stages."""
    bM, bN, S, stages, wgn = plan
    if not (Mp % 192 == 0 and Mp >= 3 * 192 and N % 128 == 0):
        return plan
    bn3 = N // 16
    if bn3 > 96:
        return plan
    kt = K // 64

    def span(bm, bn, s, nct):
        return ((nct + nsm - 1) // nsm) * ((kt + s - 1) // s) * bm * bn

    tiles = (Mp // bM) * ((N + bN - 1) // bN)
    cur = span(bM, bN, S, tiles * S)
    t3 = (Mp // 192) * 16
    best = None
    for s3 in range(1, max(1, min(16, K // 128)) + 1):
        if t3 * s3 <= nsm:
            v = span(192, bn3, s3, t3 * s3)
            if best is None or v < best[0]:
                best = (v, s3)
    if best is not None and 100 * best[0] < 92 * cur:
        return 192, bn3, best[1], 2, 1
    return plan


def _narrow_plan(plan, Mp, N, K, nsm):
    """Single-wave refinement: a narrower 64-row tile (N a multiple of 16 dividing the width) can fill more of the device and cut the per-k64 issue time."""
    bM, bN, S, stages, wgn = plan
    tiles = (Mp // bM) * (N // bN)
    if bM != 64 or tiles * S > nsm:
        return plan
    kt = K // 64

    def tk(w, g):
        return g * max(w / g / 2.0, (2048.0 + 32.0 * w / g) / 128.0)

    def cost(w, g, s):
        return ((kt + s - 1) // s) * tk(w, g) + 8.0 * s

    best = (cost(bN, wgn, S), bN, S, wgn)
    for w in (48,):
        if N % w != 0 or w >= bN:
            continue
        for s in (S,):
            if (Mp // 64) * (N // w) * s > nsm:
                break
            c = cost(w, 1, s)
            if c < best[0] - 1e-9:
                best = (c, w, s, 1)
    _, w, s, g = best
    return 64, w, s, stages, g


def _wavefill_plan(plan, Mp, N, K, nsm):
    """Refine an under-filled shallow wave without shape-specific dispatch."""
    bM, bN, S, stages, wgn = plan
    tiles = (Mp // bM) * (N // bN)
    current_ctas = tiles * S
    if bM != 64 or Mp < 4 * 64 or Mp >= 4 * nsm or current_ctas > nsm:
        return plan
    kt = K // 64

    def tk(w, g):
        return g * max(w / g / 2.0, (2048.0 + 32.0 * w / g) / 128.0)

    def cost(w, g, s):
        return ((kt + s - 1) // s) * tk(w, g) + 8.0 * s

    current_cost = cost(bN, wgn, S)
    choices = []
    split_limit = max(1, min(16, K // 128))
    for w in range(48, 193, 16):
        if N % w != 0:
            continue
        g = max(1, w // 64)
        nt = (Mp // 64) * (N // w)
        for s in range(1, split_limit + 1):
            ctas = nt * s
            if ctas <= nsm:
                choices.append((cost(w, g, s), w, s, g, ctas))
    if not choices:
        return plan
    best_cost = min(v[0] for v in choices)
    near = [v for v in choices if v[0] <= 1.05 * best_cost]
    candidate = max(near, key=lambda v: (v[1], v[4]))
    c, w, s, g, ctas = candidate
    if c <= 0.95 * current_cost and ctas >= current_ctas:
        return 64, w, s, (2 if w > 128 else stages), g
    return plan


def _gemm_planes(
    A4,
    planes,
    C3,
    plan,
    stream,
    f1_group_mask=None,
    f1_M=0,
    f1_center_meta=None,
    f1_packed=False,
    b_early=False,
):
    bM, bN, _, stages, wgn = plan
    M, N = int(C3.shape[0]), int(C3.shape[1])
    K = int(A4.shape[1])
    A3 = A4.as_strided((M, K, 3), (A4.stride(0), 1, A4.stride(3)))
    B3 = planes.as_strided((N, K, 3), (K, 1, N * K))
    a, b, c = _t3(A3), _t3(B3), _t3(C3)
    ktiles = I32(K // 64)
    f1_mask = f1_group_mask is not None
    gm = _t(f1_group_mask.view(-1)) if f1_mask else _t(planes)
    cm = _t(f1_center_meta) if f1_packed else gm
    live_M = I32(f1_M)
    n_tail = N % bN != 0
    dedicated_producer = M <= 2 * 64
    for early_mode in (False, True):
        _compile(
            ("g6", bM, bN, stages, wgn, f1_mask, f1_packed, early_mode, n_tail, dedicated_producer),
            G6(
                bM=bM,
                bN=bN,
                stages=stages,
                f1_mask=f1_mask,
                f1_packed=f1_packed,
                b_early=early_mode,
                wgn=wgn,
                n_tail=n_tail,
                dedicated_producer=dedicated_producer,
            ),
            a,
            b,
            c,
            ktiles,
            gm,
            cm,
            live_M,
            stream,
        )
    fn = _compile(
        ("g6", bM, bN, stages, wgn, f1_mask, f1_packed, b_early, n_tail, dedicated_producer),
        G6(
            bM=bM,
            bN=bN,
            stages=stages,
            f1_mask=f1_mask,
            f1_packed=f1_packed,
            b_early=b_early,
            wgn=wgn,
            n_tail=n_tail,
            dedicated_producer=dedicated_producer,
        ),
        a,
        b,
        c,
        ktiles,
        gm,
        cm,
        live_M,
        stream,
    )
    fn(a, b, c, ktiles, gm, cm, live_M, stream)


def _activation_views(planes, part, M, N, K, S):
    """Keep the full K operand; the C partial axis alone carries the split count."""
    A4 = planes.as_strided((M, K, 1, 3), (K, 1, K, M * K))
    C3 = part[: S * M * N].view(S, M, N).permute(1, 2, 0)
    return A4, C3


def _split_weights(src, planes, stream):
    N, K = (int(x) for x in src.shape)
    a = _t3(src)
    b = from_dlpack(planes.view(3, N, K), assumed_align=16).mark_layout_dynamic(leading_dim=2)
    fn = _compile(("split_weights",), split_b_launch, a, b, I32(N), I32(K), stream)
    fn(a, b, I32(N), I32(K), stream)


def run(
    nbr_disp,
    nbr_dist,
    pos,
    amask,
    sid,
    Z,
    group_mask,
    tile_rowptr,
    tile_cols,
    charge,
    spin,
    dataset_id,
    w_atom,
    g_atom,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    b_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    w_charge,
    b_charge,
    g_charge,
    w_spin,
    b_spin,
    g_spin,
    w_cs,
    g_cs,
    w_ds,
    rbf_centers,
    rbf_widths,
    env_params,
    g_in0,
    eps,
    list_cutoff,
    hp,
    x0,
    xn0_default,
    xn0_hp,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    *,
    long_range_from_list=False,
):
    P, N, C = (int(s) for s in nbr_dist.shape)
    M = P * N
    D = int(w_atom.shape[1])
    dev = nbr_dist.device
    hp = int(hp)
    save = hp in (1, 2)
    wsp = hp in (0, 2)
    wec = hp == 1
    eps_f = float(eps)
    far = 2.0 * float(list_cutoff)
    nsm = _sm_count(dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    packed = M >= nsm

    Mp = (M + 63) // 64 * 64
    rpt1 = rpt23 = 4
    plan1 = _plan(Mp, HD2, HD8, nsm)
    plan2 = _plan(Mp, D, HD2, nsm)
    plan3 = _plan(Mp, D, 2 * D, nsm)
    fold = True
    table = True
    if fold:
        plan1 = _plan(Mp, HD2, 8 * NB, nsm)
    if table:
        plan3 = _plan(Mp, D, D, nsm)
    plan1 = _rows192(plan1, Mp, HD2, 8 * NB, nsm)
    plan2 = _rows192(
        _wavefill_plan(_narrow_plan(plan2, Mp, D, HD2, nsm), Mp, D, HD2, nsm), Mp, D, HD2, nsm
    )
    plan3 = _rows192(
        _wavefill_plan(
            _narrow_plan(plan3, Mp, D, D if table else 2 * D, nsm),
            Mp,
            D,
            D if table else 2 * D,
            nsm,
        ),
        Mp,
        D,
        D if table else 2 * D,
        nsm,
    )
    smax = max(plan1[2] * HD2, plan2[2] * D, plan3[2] * D)

    weight_inputs = (
        w_atom,
        g_atom,
        w_occ0,
        w_mom0,
        w_occ1,
        w_mom1,
        w_post1,
        w_post2,
        w_node,
        w_cs,
        w_charge,
        b_charge,
        g_charge,
        w_spin,
        b_spin,
        g_spin,
        rbf_centers,
        rbf_widths,
        env_params,
    )
    versions = tuple(t._version for t in weight_inputs)
    wkey = (str(dev), D, packed, tuple(id(t) for t in weight_inputs))
    ws = _WS.get(wkey)
    if ws is None:
        f32 = dict(dtype=torch.float32, device=dev)
        f64 = dict(dtype=torch.float64, device=dev)
        ws = dict(
            center_rank=torch.empty(2 * NB, dtype=torch.int32, device=dev),
            center_source=torch.empty(2 * NB, dtype=torch.int32, device=dev),
            center_meta=torch.empty(4, dtype=torch.int32, device=dev),
            w8=torch.empty(8 * HD * NB, **f32),
            wf=torch.empty(HD2 * 8 * NB, **f32),
            u=torch.empty(4 * D + 8, dtype=torch.float64, device=dev),
            an_tab=torch.empty(128 * D, **f64),
            tpart=torch.empty(128 * D, **f64),
            f1_planes=torch.empty(3 * HD2 * 8 * NB, dtype=torch.bfloat16, device=dev),
            f2_planes=torch.empty(3 * D * HD2, dtype=torch.bfloat16, device=dev),
            f3_planes=torch.empty(3 * D * D, dtype=torch.bfloat16, device=dev),
        )
        _WS[wkey] = ws
        while len(_WS) > _WEIGHT_ENTRIES:
            old = next(iter(_WS))
            _retired.append(_WS.pop(old))
            _WEIGHTS.pop(old, None)
    ws = dict(ws)
    ws["mo"] = _grow("mo", (3 * Mp * 8 * NB,), torch.bfloat16, dev)
    ws["cs64"] = _grow("cs64", (Mp * D,), torch.float64, dev)
    ws["leader"] = _grow("leader", (Mp,), torch.int32, dev)
    ws["part"] = _grow("part", (smax * Mp,), torch.float32, dev)
    ws["a1"] = _grow("a1", (3 * Mp * HD2,), torch.bfloat16, dev)
    ws["a3"] = _grow("a3", (3 * Mp * (D if table else 2 * D),), torch.bfloat16, dev)
    properties = (eps_f, fold, table, tuple(tuple(t.shape) for t in weight_inputs))
    previous = _WEIGHTS.get(wkey)
    prepare = not (
        previous is not None
        and previous[1] == versions
        and previous[2] == properties
        and all(r() is b for r, b in zip(previous[0], weight_inputs))
    )
    if prepare and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "FUSED_EMBEDDING forward: the weights changed (or were never prepared) inside a CUDA-graph capture; run the forward once "
            "eagerly after loading / modifying the weights, before the capture"
        )
    if prepare and packed:
        map_args = [
            _t(rbf_centers.view(-1)),
            _t(rbf_widths.view(-1)),
            _t(env_params.view(-1)),
            _t(ws["center_rank"]),
            _t(ws["center_source"]),
            _t(ws["center_meta"]),
        ]
        map_fn = _compile(("center_map",), center_map_launch, *map_args, stream)
        map_fn(*map_args, stream)
    n_cs = (D + 3) // 4
    args = [
        _t(w_occ0.view(-1)),
        _t(w_mom0.view(-1)),
        _t(w_occ1.view(-1)),
        _t(w_mom1.view(-1)),
        _t(ws["w8"]),
        _t(w_cs.view(-1)),
        _t(w_charge.view(-1)),
        _t(b_charge),
        _t(g_charge),
        _t(w_spin.view(-1)),
        _t(b_spin),
        _t(g_spin),
        _t64(ws["u"]),
        _t(w_atom.view(-1)),
        _t(g_atom),
        _t64(ws["an_tab"]),
    ]
    sc = [I32(D), I32(n_cs), I32(int(w_atom.shape[0])), F32(eps_f)]
    if prepare:
        k = _compile(("prep", fold, False), prep_launch, *args, *sc, fold, False, stream)
        k(*args, *sc, stream)

    mt = 128
    args = [
        _t(nbr_disp.view(-1)),
        _t(nbr_dist.view(-1)),
        _t(pos.view(-1)),
        _t(amask.view(-1)),
        _t(sid.view(-1)),
        _t(group_mask.view(-1)),
        _t(rbf_centers.view(-1)),
        _t(rbf_widths.view(-1)),
        _t(env_params.view(-1)),
        _t(occ.view(-1)),
        _t(ws["mo"]),
        _t(ws["center_rank"]),
        _t(ws["center_meta"]),
        _t64(ws["u"]),
        _t(charge),
        _t(spin),
        _t(g_cs),
        _t64(ws["cs64"]),
        _t(ws["leader"]),
    ]
    sc = [I32(C), F32(far), I32(M), I32(Mp), F32(eps_f)]
    g1_first = C < N and not long_range_from_list
    lead_first = D >= 1024 and Mp >= 4 * nsm
    n_t = (N + 127) // 128
    tiles = (
        mt == 128
        and N >= TILES_MIN_N
        and not long_range_from_list
        and tuple(tile_rowptr.shape) == (P, n_t + 1)
        and tuple(tile_cols.shape) == (P, n_t * n_t)
    )
    trp, tcl = (
        (tile_rowptr.view(-1), tile_cols.view(-1)) if tiles else (amask.view(-1), amask.view(-1))
    )
    targs = [_t(trp), _t(tcl)]
    _compile(
        (
            "mom_early_cs",
            N,
            D,
            save,
            mt,
            packed,
            g1_first,
            lead_first,
            False,
            long_range_from_list,
            tiles,
        ),
        moments_launch,
        *args,
        N,
        *sc,
        D,
        save,
        mt,
        packed,
        g1_first,
        lead_first,
        False,
        long_range_from_list,
        *targs,
        tiles,
        stream,
    )
    _compile(
        (
            "mom_early_cs",
            N,
            D,
            save,
            mt,
            packed,
            g1_first,
            lead_first,
            True,
            long_range_from_list,
            tiles,
        ),
        moments_launch,
        *args,
        N,
        *sc,
        D,
        save,
        mt,
        packed,
        g1_first,
        lead_first,
        True,
        long_range_from_list,
        *targs,
        tiles,
        stream,
    )
    k = _compile(
        (
            "mom_early_cs",
            N,
            D,
            save,
            mt,
            packed,
            g1_first,
            lead_first,
            prepare,
            long_range_from_list,
            tiles,
        ),
        moments_launch,
        *args,
        N,
        *sc,
        D,
        save,
        mt,
        packed,
        g1_first,
        lead_first,
        prepare,
        long_range_from_list,
        *targs,
        tiles,
        stream,
    )
    k(*args, *sc, *targs, stream)

    if table and prepare:
        args64 = [_t(w_atom.view(-1)), _t(g_atom), _t64(ws["an_tab"])]
        sc64 = [I32(D), I32(int(w_atom.shape[0])), I32(128), F32(eps_f)]
        k64 = _compile(("atomic_rows64",), atomic_rows64_launch, *args64, *sc64, stream)
        k64(*args64, *sc64, stream)
        args64 = [_t64(ws["an_tab"]), _t(w_node.view(-1)), _t64(ws["tpart"])]
        sc64 = [I32(D), I32(int(w_atom.shape[0])), I32(128)]
        k64 = _compile(("node_atomic64",), node_atomic64_launch, *args64, *sc64, stream)
        k64(*args64, *sc64, stream)

    if fold:
        if prepare:
            args64 = [
                _t(w_occ0.view(-1)),
                _t(w_mom0.view(-1)),
                _t(w_occ1.view(-1)),
                _t(w_mom1.view(-1)),
                _t(w_post1.view(-1)),
                _t(ws["wf"]),
                _t(ws["center_source"]),
                _t(ws["center_meta"]),
            ]
            k64 = _compile(
                ("fold_readout64", packed), fold_readout64_launch, *args64, packed, stream
            )
            k64(*args64, stream)
            _split_weights(ws["wf"].view(HD2, 8 * NB), ws["f1_planes"], stream)
            _split_weights(w_post2, ws["f2_planes"], stream)
            _split_weights(w_node[:, D:], ws["f3_planes"], stream)
        S1 = plan1[2]
        A4, C3 = _activation_views(ws["mo"], ws["part"], Mp, HD2, 8 * NB, S1)
        _gemm_planes(
            A4,
            ws["f1_planes"],
            C3,
            plan1,
            stream,
            f1_group_mask=group_mask,
            f1_M=M,
            f1_center_meta=ws["center_meta"],
            f1_packed=packed,
            b_early=not prepare,
        )
    h_t = h_pre.view(-1)
    args = [_t(ws["part"]), _t(b_post1), _t(amask.view(-1)), _t(h_t), _t(ws["a1"])]
    k = _compile(
        ("row1", S1, save, rpt1), row1_launch, *args, I32(M), I32(Mp), S1, save, rpt1, stream
    )
    k(*args, I32(M), I32(Mp), stream)

    S2 = plan2[2]
    A4, C3 = _activation_views(ws["a1"], ws["part"], Mp, D, HD2, S2)
    _gemm_planes(A4, ws["f2_planes"], C3, plan2, stream, b_early=not prepare)
    p2_t = p2_pre.view(-1)
    args = [
        _t(ws["part"]),
        _t(amask.view(-1)),
        _t(Z.view(-1).view(torch.int32)),
        _t(w_atom.view(-1)),
        _t(g_atom),
        _t(g_disp),
        _t(p2_t),
        _t(ws["a3"]),
    ]
    k = _compile(
        ("row2_no_cs", D, S2, save, table, rpt23),
        row2_launch,
        *args,
        I32(M),
        I32(Mp),
        F32(eps_f),
        D,
        S2,
        save,
        table,
        rpt23,
        stream,
    )
    k(*args, I32(M), I32(Mp), F32(eps_f), stream)

    S3 = plan3[2]
    A4, C3 = _activation_views(ws["a3"], ws["part"], Mp, D, D if table else 2 * D, S3)
    _gemm_planes(A4, ws["f3_planes"], C3, plan3, stream, b_early=not prepare)
    nd_t = node_pre.view(-1)
    xsp_t = xn0_default.view(-1)
    xec_t = xn0_hp.view(-1)
    args = [
        _t(ws["part"]),
        _t(amask.view(-1)),
        _t(sid.view(-1)),
        _t(charge),
        _t(spin),
        _t(dataset_id),
        _t(g_node),
        _t(w_charge.view(-1)),
        _t(b_charge),
        _t(w_spin.view(-1)),
        _t(b_spin),
        _t64(ws["u"]),
        _t(g_cs),
        _t(w_ds.view(-1)),
        _t(g_in0),
        _t(nd_t),
        _t(x0.view(-1)),
        _t(xsp_t),
        _t(xec_t),
        _t64(ws["tpart"]),
        _t(Z.view(-1).view(torch.int32)),
    ]
    St = 1 if table else 0
    minb3 = max(1, 1024 // (D // rpt23)) if M >= 4 * nsm else 1
    k = _compile(
        ("row3", D, S3, save, wsp, wec, St, rpt23, minb3, N),
        row3_launch,
        *args,
        I32(M),
        I32(Mp),
        F32(eps_f),
        D,
        S3,
        save,
        wsp,
        wec,
        St,
        rpt23,
        _t64(ws["cs64"]),
        _t(ws["leader"]),
        minb3,
        N,
        stream,
    )
    k(*args, I32(M), I32(Mp), F32(eps_f), _t64(ws["cs64"]), _t(ws["leader"]), stream)

    if prepare:
        torch.cuda.current_stream().synchronize()
    if previous is not None and all(r() is b for r, b in zip(previous[0], weight_inputs)):
        refs = previous[0]
    else:
        forget = _forget_weight_set(wkey)
        refs = tuple(weakref.ref(t, forget) for t in weight_inputs)
    _WEIGHTS[wkey] = (refs, versions, properties)
