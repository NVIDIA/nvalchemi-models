# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lean convolution kernels: the radial weights are precomputed per pair (kernels/radial.py), so the
forward and backward kernels only run the SIMT tensor product (no MMA phase, no h2 staging, far fewer
live registers).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.experimental import primitives as prims

from .conv2 import chunks_by_slice, chunks_by_triple, slot_table, triples_of
from .conv_bwd_pair import _negated, p_l2_even
from .conv_bwd_pair import chunks_slice as _chunks_slice_pair
from .conv_bwd_pair import group_by_slice as _group_pair
from .conv_fwd import _L3, BWD_CLASSES, BWD_GR64, JW, TE, _sh_off, path_t, tp_bwd


def _ld4(addr):
    """Four consecutive fp32 values at a 16-byte aligned global address (one vector load)."""
    ptr = cute.make_ptr(cutlass.Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
    v = prims.load_ext(ptr.llvm_ptr, dtype=cutlass.Float32, count=4)
    return v[0], v[1], v[2], v[3]


@cute.jit
def _issue_lean(
    tiles: cute.Tensor,
    src: cute.Tensor,
    pid: cute.Tensor,
    Y: cute.Tensor,
    sY: cute.Tensor,
    sS: cute.Tensor,
    sP: cute.Tensor,
    ti: cutlass.Int32,
    buf: cutlass.Int32,
    tid: cutlass.Int32,
    NT: cutlass.Constexpr,
    tt: cute.Tensor = None,
    sT: cute.Tensor = None,
):
    e0 = tiles[ti, 0]
    nv = tiles[ti, 1]
    for i in cutlass.range(tid, TE * 4, NT):
        e = i // 4
        c = i % 4
        ge = e0 + e
        sz = cutlass.Int32(16)
        if e >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sY.iterator + ((buf * TE + e) * 16 + c * 4),
            Y.iterator + (ge * 16 + c * 4),
            16,
            "cg",
            cp_size=sz,
        )
    if tid < TE:
        ge = e0 + tid
        sz = cutlass.Int32(4)
        if tid >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sS.iterator + (buf * TE + tid), src.iterator + ge, 4, "ca", cp_size=sz
        )
        prims.cp_async_shared_global(
            sP.iterator + (buf * TE + tid), pid.iterator + ge, 4, "ca", cp_size=sz
        )
        if cutlass.const_expr(sT is not None):
            prims.cp_async_shared_global(
                sT.iterator + (buf * TE + tid), tt.iterator + ge, 4, "ca", cp_size=sz
            )
    cute.arch.cp_async_commit_group()


def make_conv_fwd_lean(lay, units_per_cta=4, UNROLL=2, min_blocks=0, chunking="slice", table=False):
    """table=False: ``pid`` is each edge's pair and ``Wg`` the [pairs, n_w] radial weights.
    table=True: ``pid`` is each edge's table row, ``tt`` its t in [0, 1), and ``Wg`` the coefficients of
    radial_table.RadialTable ([rows, n_w, 4]); the weight is evaluated per edge from one 16-byte load."""
    TABLE = bool(table)
    UNITS = units_per_cta
    NT = 32 * UNITS
    chunks = chunks_by_triple(lay, UNITS) if chunking == "triple" else chunks_by_slice(lay, UNITS)
    n_chunks = len(chunks)
    triples = triples_of(lay)
    slots = slot_table(lay, chunks, UNITS, triples)
    cols = torch.tensor(
        sum([[u.col for u in ch] + [0] * (UNITS - len(ch)) for ch in chunks], []), dtype=torch.int32
    )
    n_w = lay.n_w

    @cute.kernel
    def kernel(
        tiles: cute.Tensor,
        blocks: cute.Tensor,
        src: cute.Tensor,
        pid: cute.Tensor,
        tt: cute.Tensor,
        Wg: cute.Tensor,
        Y: cute.Tensor,
        x1: cute.Tensor,
        Cols: cute.Tensor,
        St: cute.Tensor,
        agg: cute.Tensor,
        N: cutlass.Int32,
        Nagg: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        blk, chunk, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        smem = cutlass.memory.SmemAllocator()
        sY = smem.allocate_tensor(cutlass.Float32, _L3(2, TE, 16), 16)
        sS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        sP = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        wbase = Wg.iterator.toint()
        sT = None
        if cutlass.const_expr(TABLE):
            sT = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((2, TE), stride=(TE, 1)), 16
            )

        slot = chunk * UNITS + warp
        trip = St[slot, 0]
        in_cum = St[slot, 1]
        U = St[slot, 2]
        u0 = St[slot, 3]
        out_cum = St[slot, 4]
        K_out = St[slot, 5]
        out_off = St[slot, 6]
        wcol = Cols[slot] + lane
        nacc = cute.make_rmem_tensor(cute.make_layout(7), cutlass.Float32)
        for i in cutlass.range_constexpr(7):
            nacc[i] = cutlass.Float32(0.0)
        xb = N * in_cum + u0 + lane
        ob = Nagg * out_cum + out_off + u0 + lane  # agg may be a node chunk (tile nodes are local)

        t_begin = blocks[blk]
        t_end = blocks[blk + 1]
        if t_begin < t_end:
            _issue_lean(tiles, src, pid, Y, sY, sS, sP, t_begin, cutlass.Int32(0), tid, NT, tt, sT)
        for ti in cutlass.range(t_begin, t_end):
            buf = (ti - t_begin) % 2
            if ti + 1 < t_end:
                _issue_lean(tiles, src, pid, Y, sY, sS, sP, ti + 1, 1 - buf, tid, NT, tt, sT)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            node = tiles[ti, 2]
            last = tiles[ti, 3]
            nv = tiles[ti, 1]
            if trip >= 0:
                for k_, tr in enumerate(triples):
                    if trip == k_:
                        d1 = 2 * tr.l1 + 1
                        d3 = 2 * tr.l3 + 1
                        xs_ = d1 * U
                        for e in cutlass.range(0, nv, UNROLL):
                            xs = []
                            for k in cutlass.range_constexpr(UNROLL):
                                xo = xb + sS[buf, e + k] * xs_
                                xs.append([x1[xo + m1 * U] for m1 in range(d1)])
                            for k in cutlass.range_constexpr(UNROLL):
                                yv = [sY[buf, e + k, c] for c in range(16)]
                                tv = path_t(tr, xs[k], yv)
                                if cutlass.const_expr(TABLE):
                                    tk = sT[buf, e + k]
                                    ca, cb, cc, cd = _ld4(
                                        wbase + cutlass.Int64(sP[buf, e + k] * n_w + wcol) * 16
                                    )
                                    w = ca + tk * (cb + tk * (cc + tk * cd))
                                else:
                                    w = Wg[sP[buf, e + k] * n_w + wcol]
                                for m3 in cutlass.range_constexpr(d3):
                                    nacc[m3] = nacc[m3] + w * tv[m3]
                        if last != 0:
                            ns = node * (d3 * K_out)
                            for m3 in cutlass.range_constexpr(d3):
                                agg[ob + ns + m3 * K_out] = nacc[m3]
                                nacc[m3] = cutlass.Float32(0.0)
                cute.arch.sync_warp()
            cute.arch.sync_threads()

    @cute.jit
    def launch(
        tiles: cute.Tensor,
        blocks: cute.Tensor,
        src: cute.Tensor,
        pid: cute.Tensor,
        tt: cute.Tensor,
        Wg: cute.Tensor,
        Y: cute.Tensor,
        x1: cute.Tensor,
        Cols: cute.Tensor,
        St: cute.Tensor,
        agg: cute.Tensor,
        N: cutlass.Int32,
        Nagg: cutlass.Int32,
        n_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(tiles, blocks, src, pid, tt, Wg, Y, x1, Cols, St, agg, N, Nagg).launch(
            stream=stream,
            grid=[n_blocks, n_chunks, 1],
            block=[NT, 1, 1],
            min_blocks_per_mp=min_blocks,
        )

    return launch, chunks, slots, cols


# ---------------------------------------------------------------- lean pair backward


@cute.jit
def _issue_lean_pair(
    e0: cutlass.Int32,
    nv: cutlass.Int32,
    src: cute.Tensor,
    dst: cute.Tensor,
    Y: cute.Tensor,
    J: cute.Tensor,
    sY: cute.Tensor,
    sJ: cute.Tensor,
    sS: cute.Tensor,
    sD: cute.Tensor,
    buf: cutlass.Int32,
    tid: cutlass.Int32,
    NT: cutlass.Constexpr,
):
    for i in cutlass.range(tid, TE * 4, NT):
        e = i // 4
        c = i % 4
        ge = e0 + e
        sz = cutlass.Int32(16)
        if e >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sY.iterator + ((buf * TE + e) * 16 + c * 4),
            Y.iterator + (ge * 16 + c * 4),
            16,
            "cg",
            cp_size=sz,
        )
    for i in cutlass.range(tid, TE * (JW // 4), NT):
        e = i // (JW // 4)
        c = i % (JW // 4)
        ge = e0 + e
        sz = cutlass.Int32(16)
        if e >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sJ.iterator + ((buf * TE + e) * JW + c * 4),
            J.iterator + (ge * JW + c * 4),
            16,
            "cg",
            cp_size=sz,
        )
    if tid < TE:
        ge = e0 + tid
        sz = cutlass.Int32(4)
        if tid >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sS.iterator + (buf * TE + tid), src.iterator + ge, 4, "ca", cp_size=sz
        )
        prims.cp_async_shared_global(
            sD.iterator + (buf * TE + tid), dst.iterator + ge, 4, "ca", cp_size=sz
        )
    cute.arch.cp_async_commit_group()


def make_conv_bwd_pair_lean(
    lay,
    need_gx1=True,
    NW=8,
    min_blocks=2,
    TPB=16,
    DIRS=2,
    gr64=None,
    table=False,
    combine=False,
):
    """table=True: ``Wg`` holds the table coefficients ([rows, n_w, 4]) and ``Wpg`` each pair's (row, t, 1/h)
    as three floats; W and dW/dr are evaluated per pair from one 16-byte load.

    combine=True (DIRS=2): the pair's two edges get one gradient, on the canonical edge, and the reverse
    edge's row of ``fr`` is left untouched (zero). The reverse vector is the exact negative of the canonical
    one, so dE/dvec of the pair is G0 - G1: its radial part is the sum of both edges' dE/dr and its angular
    part sum_k (gy0 + gy1)[k] J0[k] (the reverse edge's angular gradient is sum gy1 (-J0)). Forces and stress
    derived from positions are unchanged; the edge-direction reduction and its atomics run once per pair."""
    TABLE = bool(table)
    COMBINE = bool(combine) and DIRS == 2
    if TABLE and not BWD_CLASSES:
        raise ValueError("the table backward needs the class-factored tensor-product backward")
    GR64 = BWD_GR64 if gr64 is None else bool(gr64)  # ∂E/∂r summed in fp64 (fr must then be fp64)
    # DIRS=1: only direction 0 (the canonical edge) of each pair, for pairs whose reverse
    # direction belongs to another node chunk
    n_w = lay.n_w
    chunks = _chunks_slice_pair(lay, NW)
    n_chunks = len(chunks)
    NT = 32 * NW
    EPW = TE // NW
    ga_off = []
    for ch in chunks:
        offs, o = [], 0
        for u in ch:
            offs.append(o)
            o += 2 * u.p.l3 + 1
        ga_off.append(offs)
    groups = [_group_pair(ch) for ch in chunks]
    # per-chunk x staging: each slice of the chunk occupies d1*32 floats of the edge's row
    xoffs = []
    for gr in groups:
        offs, o = [], 0
        for (ib, u0), _ in gr:
            offs.append(o)
            o += lay.x[ib].d * 32
        xoffs.append((offs, o))
    XW = max(o for _, o in xoffs)
    XS = XW + 4

    @cute.jit
    def _issue_x(
        tiles: cute.Tensor,
        src: cute.Tensor,
        x1: cute.Tensor,
        sX: cute.Tensor,
        ti: cutlass.Int32,
        buf: cutlass.Int32,
        tid: cutlass.Int32,
        chunk: cutlass.Int32,
        N: cutlass.Int32,
    ):
        """cp.async the tile's x1[src] rows for every slice of the chunk (16B pieces);
        joins the commit group issued right after."""
        e0 = tiles[ti, 0]
        nv = tiles[ti, 1]
        for ci, gr in enumerate(groups):
            if chunk == ci:
                for si, ((ib, u0), _) in enumerate(gr):
                    gb = lay.x[ib]
                    npc = gb.d * 8  # 16-byte pieces per edge for this slice
                    for i in cutlass.range(tid, TE * npc, NT):
                        e = i // npc
                        r = i % npc
                        m1 = r // 8
                        c4 = r % 8
                        sz = cutlass.Int32(16)
                        j = cutlass.Int32(0)
                        if e < nv:
                            j = src[e0 + e]
                        else:
                            sz = cutlass.Int32(0)
                        prims.cp_async_shared_global(
                            sX.iterator
                            + ((buf * TE + e) * XS + xoffs[ci][0][si] + m1 * 32 + c4 * 4),
                            x1.iterator
                            + (N * gb.cum + j * (gb.d * gb.K) + m1 * gb.K + u0 + c4 * 4),
                            16,
                            "cg",
                            cp_size=sz,
                        )

    @cute.kernel
    def kernel(
        dst: cute.Tensor,
        src: cute.Tensor,
        eidx: cute.Tensor,
        Wg: cute.Tensor,
        Wpg: cute.Tensor,
        Y: cute.Tensor,
        J: cute.Tensor,
        x1: cute.Tensor,
        gagg: cute.Tensor,
        gx1: cute.Tensor,
        fr: cute.Tensor,
        N: cutlass.Int32,
        E: cutlass.Int32,
        n0: cutlass.Int32,
        n1: cutlass.Int32,
        Nagg: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        blk, chunk, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        smem = cutlass.memory.SmemAllocator()
        sY = smem.allocate_tensor(cutlass.Float32, _L3(2, TE, 16), 16)
        sJ = smem.allocate_tensor(cutlass.Float32, _L3(2, TE, JW), 16)
        sS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        sD = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        hi16 = (lane // 16) % 2
        hi8 = (lane // 8) % 2
        wbase = Wg.iterator.toint()

        t_begin = blk * TPB
        t_end = cutlass.min(t_begin + TPB, (E + TE - 1) // TE)
        if t_begin < t_end:
            _issue_lean_pair(
                t_begin * TE,
                cutlass.min(TE, E - t_begin * TE),
                src,
                dst,
                Y,
                J,
                sY,
                sJ,
                sS,
                sD,
                cutlass.Int32(0),
                tid,
                NT,
            )
        for ti in cutlass.range(t_begin, t_end):
            buf = (ti - t_begin) % 2
            if ti + 1 < t_end:
                _issue_lean_pair(
                    (ti + 1) * TE,
                    cutlass.min(TE, E - (ti + 1) * TE),
                    src,
                    dst,
                    Y,
                    J,
                    sY,
                    sJ,
                    sS,
                    sD,
                    1 - buf,
                    tid,
                    NT,
                )
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            e0 = ti * TE
            nv = cutlass.min(TE, E - e0)
            cute.arch.sync_threads()
            # ---- phase 2: warp → pairs; both directions of each pair, all slices and paths ----
            for ci, ch in enumerate(chunks):
                if chunk == ci:
                    for k in cutlass.range_constexpr(EPW):
                        e = warp * EPW + k
                        ev = e < nv
                        ee = e
                        if e >= nv:
                            ee = 0
                        y0 = [sY[buf, ee, c] for c in range(16)]
                        if cutlass.const_expr(TABLE):
                            loc = (e0 + ee) * 3
                            qrow = cutlass.Int64(cutlass.Int32(Wpg[loc]) * n_w + lane) * 16 + wbase
                            tq = Wpg[loc + 1]
                            ihq = Wpg[loc + 2]
                        pend = []
                        for dirn in cutlass.range_constexpr(DIRS):
                            # direction 0: the canonical edge (dst ← src); 1: its reverse (src ← dst)
                            j = sS[buf, ee] if dirn == 0 else sD[buf, ee]
                            dn = sD[buf, ee] if dirn == 0 else sS[buf, ee]
                            dn = dn - n0
                            if (dn < 0) | (dn >= n1 - n0):
                                dn = Nagg - 1  # endpoint outside the gagg range: its zero row
                            yv = y0  # reverse direction: Y(−û) = (−1)^l2 Y(û), folded into the CG constants
                            if cutlass.const_expr(not COMBINE or dirn == 0):
                                gy = {}
                                rsum = cutlass.Float64(0.0) if GR64 else cutlass.Float32(0.0)
                            for (ib, u0_), members in groups[ci]:
                                gb = lay.x[ib]
                                xo = N * gb.cum + u0_ + lane + j * (gb.d * gb.K)
                                xv = [x1[xo + m1 * gb.K] for m1 in range(gb.d)]
                                gx = [None] * gb.d
                                for ui, un in members:
                                    p = un.p if dirn == 0 or p_l2_even(un.p) else _negated(un.p)
                                    d3 = 2 * p.l3 + 1
                                    mb = lay.mid[p.out_block]
                                    gob = (
                                        Nagg * mb.cum
                                        + dn * (mb.d * mb.K)
                                        + p.out_off
                                        + un.u0
                                        + lane
                                    )
                                    ga = [gagg[gob + m3 * mb.K] for m3 in range(d3)]
                                    if cutlass.const_expr(TABLE):
                                        ca, cb, cc, cd = _ld4(qrow + un.col * 16)
                                        wv = ca + tq * (cb + tq * (cc + tq * cd))
                                    else:
                                        wv = Wg[(e0 + ee) * n_w + un.col + lane]
                                    if cutlass.const_expr(TABLE and BWD_CLASSES):
                                        gw = tp_bwd(p, xv, yv, ga, wv, gx, gy)
                                        _, cb, cc, cd = _ld4(qrow + un.col * 16)
                                        wpv = (
                                            cb
                                            + tq
                                            * (
                                                cutlass.Float32(2.0) * cc
                                                + cutlass.Float32(3.0) * tq * cd
                                            )
                                        ) * ihq
                                        rsum = rsum + (
                                            cutlass.Float64(gw * wpv) if GR64 else gw * wpv
                                        )
                                    elif cutlass.const_expr(BWD_CLASSES):
                                        gw = tp_bwd(p, xv, yv, ga, wv, gx, gy)
                                        rsum = rsum + (
                                            cutlass.Float64(
                                                gw * Wpg[(e0 + ee) * n_w + un.col + lane]
                                            )
                                            if GR64
                                            else gw * Wpg[(e0 + ee) * n_w + un.col + lane]
                                        )
                                    else:
                                        tv = path_t(p, xv, yv)
                                        gw = cutlass.Float32(0.0)
                                        for m3 in cutlass.range_constexpr(d3):
                                            gw = gw + ga[m3] * tv[m3]
                                        rsum = rsum + (
                                            cutlass.Float64(
                                                gw * Wpg[(e0 + ee) * n_w + un.col + lane]
                                            )
                                            if GR64
                                            else gw * Wpg[(e0 + ee) * n_w + un.col + lane]
                                        )
                                        gt = [wv * ga[m3] for m3 in range(d3)]
                                        for m1, m2, m3, c in p.cg:
                                            qv = cutlass.Float32(c) * gt[m3]
                                            tx = qv * yv[_sh_off(p.l2) + m2]
                                            ty = qv * xv[m1]
                                            gx[m1] = tx if gx[m1] is None else gx[m1] + tx
                                            kk_ = (p.l2, m2)
                                            gy[kk_] = ty if kk_ not in gy else gy[kk_] + ty
                                if cutlass.const_expr(need_gx1):
                                    if ev:
                                        for m1 in cutlass.range_constexpr(gb.d):
                                            if cutlass.const_expr(gx[m1] is not None):
                                                cute.arch.atomic_add(
                                                    gx1.iterator + (xo + m1 * gb.K), gx[m1]
                                                )
                            if cutlass.const_expr(not COMBINE or dirn == DIRS - 1):
                                ecol = 0 if COMBINE else dirn
                                fy = [cutlass.Float32(0.0)] * 3
                                for (l2, m2), v in gy.items():
                                    sgn = (
                                        -1.0 if (dirn == 1 and not COMBINE) else 1.0
                                    )  # s(l2)·(−1)^(l2−1) = −1 for the reverse edge
                                    for k3 in cutlass.range_constexpr(3):
                                        jv = sJ[buf, ee, (_sh_off(l2) + m2) * 3 + k3]
                                        fy[k3] = fy[k3] + v * (jv if sgn > 0 else -jv)
                                k0, k1, s0, s1 = (
                                    (cutlass.Float32(0.0) if GR64 else rsum),
                                    fy[0],
                                    fy[1],
                                    fy[2],
                                )
                                if hi16 == 1:
                                    k0, k1, s0, s1 = (
                                        fy[1],
                                        fy[2],
                                        (cutlass.Float32(0.0) if GR64 else rsum),
                                        fy[0],
                                    )
                                k0 = k0 + cute.arch.shuffle_sync_bfly(s0, 16)
                                k1 = k1 + cute.arch.shuffle_sync_bfly(s1, 16)
                                kv, sv = k0, k1
                                if hi8 == 1:
                                    kv, sv = k1, k0
                                v = kv + cute.arch.shuffle_sync_bfly(sv, 8)
                                v = v + cute.arch.shuffle_sync_bfly(v, 4)
                                v = v + cute.arch.shuffle_sync_bfly(v, 2)
                                v = v + cute.arch.shuffle_sync_bfly(v, 1)
                                if cutlass.const_expr(GR64):
                                    r64 = rsum + cute.arch.shuffle_sync_bfly(rsum, 16)
                                    r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 8)
                                    r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 4)
                                    r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 2)
                                    r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 1)
                                    pend.append(
                                        (
                                            ev,
                                            eidx[e0 + ee, ecol] * 4 + lane // 8,
                                            v,
                                            (lane % 8 == 0) & (lane >= 8),
                                        )
                                    )
                                    pend.append((ev, eidx[e0 + ee, ecol] * 4, r64, lane == 0))
                                else:
                                    pend.append(
                                        (ev, eidx[e0 + ee, ecol] * 4 + lane // 8, v, lane % 8 == 0)
                                    )
                        for item in pend:
                            if cutlass.const_expr(len(item) == 3):
                                ev_, off, val = item
                                if ev_:
                                    cute.arch.atomic_add(gx1.iterator + off, val)
                            else:
                                ev_, off, val, lead = item
                                if ev_:
                                    if lead:
                                        cute.arch.atomic_add(
                                            fr.iterator + off, fr.element_type(val)
                                        )
            cute.arch.sync_threads()

    @cute.jit
    def launch(
        dst: cute.Tensor,
        src: cute.Tensor,
        eidx: cute.Tensor,
        Wg: cute.Tensor,
        Wpg: cute.Tensor,
        Y: cute.Tensor,
        J: cute.Tensor,
        x1: cute.Tensor,
        gagg: cute.Tensor,
        gx1: cute.Tensor,
        fr: cute.Tensor,
        N: cutlass.Int32,
        E: cutlass.Int32,
        n0: cutlass.Int32,
        n1: cutlass.Int32,
        Nagg: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        n_tiles = (E + TE - 1) // TE
        kernel(dst, src, eidx, Wg, Wpg, Y, J, x1, gagg, gx1, fr, N, E, n0, n1, Nagg).launch(
            stream=stream,
            grid=[(n_tiles + TPB - 1) // TPB, n_chunks, 1],
            block=[NT, 1, 1],
            min_blocks_per_mp=min_blocks,
        )

    return launch, chunks, NW
