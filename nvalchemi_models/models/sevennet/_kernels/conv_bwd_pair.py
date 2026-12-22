# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused convolution backward, slice-major over undirected edge PAIRS (v7).

Each tile holds TE canonical edges e (e < rev[e]); w and w′ depend only on |r|, so they are
computed once per pair on tensor cores and used for both directions. The reverse edge uses
Y(−û) = (−1)^l Y(û) and ∂Y/∂û(−û) = (−1)^(l−1) ∂Y/∂û(û). Arrays h2s, h2ps, Y, J, src, dst are
in pair order; eidx[p] = (edge index of e, edge index of rev[e]) addresses fr.

(Original v4 description follows.)

A chunk holds ≤ NW units (paths × 32-channel slices), grouped by input slice; small slices
are packed together. Per node-aligned tile of TE edges:
  phase 1  warp k computes w and w′ = (dh2/dr) @ W3 for unit k on tensor cores (3-term fp16
           split, fresh accumulator per k16 step) → shared memory;
  phase 2  warps re-map to edges (TE/NW each) and loop over every slice and path of the
           chunk: x1[src] is loaded once per (edge, slice), grad_x1 is accumulated over the
           slice's paths in registers and written with one global atomic per element, and
           the radial (Σ grad_w·w′) and angular (Σ grad_Y·∂Y/∂û) sums are reduced over lanes
           once per edge (6-shuffle reduce-scatter) → fr[e] (global atomics, 4 per edge).
No shared-memory atomics (they compile to CAS loops on sm_90).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims

from .conv_fwd import _L3, BWD_GR64, H_STRIDE, JW, KP, Unit, _sh_off, path_t
from .mma import mma16816, mma16816_z

TE = 16  # contiguous edges per tile (tiles cross node boundaries; no padding)
NT8 = TE // 8


@cute.jit
def _issue_edges(
    e0: cutlass.Int32,
    nv: cutlass.Int32,
    src: cute.Tensor,
    dst: cute.Tensor,
    h2s: cute.Tensor,
    h2ps: cute.Tensor,
    Y: cute.Tensor,
    J: cute.Tensor,
    sH: cute.Tensor,
    sHp: cute.Tensor,
    sY: cute.Tensor,
    sJ: cute.Tensor,
    sS: cute.Tensor,
    sD: cute.Tensor,
    buf: cutlass.Int32,
    tid: cutlass.Int32,
    NT: cutlass.Constexpr,
):
    for i in cutlass.range(tid, TE * 16, NT):
        e = i // 16
        c = i % 16
        ge = e0 + e
        sz = cutlass.Int32(16)
        if e >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sH.iterator + ((buf * TE + e) * H_STRIDE + c * 4),
            h2s.iterator + (ge * 64 + c * 4),
            16,
            "cg",
            cp_size=sz,
        )
        prims.cp_async_shared_global(
            sHp.iterator + ((buf * TE + e) * H_STRIDE + c * 4),
            h2ps.iterator + (ge * 64 + c * 4),
            16,
            "cg",
            cp_size=sz,
        )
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


def p_l2_even(p):
    return p.l2 % 2 == 0


class _Neg:
    """A path whose CG constants are negated (reverse edge with odd l2)."""

    def __init__(self, p):
        self.l2, self.l3, self.out_block, self.out_off = p.l2, p.l3, p.out_block, p.out_off
        self.cg = [(m1, m2, m3, -c) for (m1, m2, m3, c) in p.cg]


_NEG = {}


def _negated(p):
    if id(p) not in _NEG:
        _NEG[id(p)] = _Neg(p)
    return _NEG[id(p)]


def chunks_slice(lay, nw=8):
    slices = {}
    for g in lay.groups:
        for pi, p in enumerate(g.paths):
            for u0 in range(0, g.mul, 32):
                slices.setdefault((g.in_block, u0), []).append(Unit(g, pi, p, u0))
    parts = []
    for us in slices.values():
        n = (len(us) + nw - 1) // nw
        per = (len(us) + n - 1) // n
        parts.extend(us[i : i + per] for i in range(0, len(us), per))
    parts.sort(key=lambda c: -len(c))
    chunks = []
    for part in parts:
        for ch in chunks:
            if len(ch) + len(part) <= nw:
                ch.extend(part)
                break
        else:
            chunks.append(list(part))
    chunks.sort(key=lambda c: -sum(u.cost for u in c))
    return chunks


def group_by_slice(ch):
    out = {}
    for ui, un in enumerate(ch):
        out.setdefault((un.g.in_block, un.u0), []).append((ui, un))
    return list(out.items())


def make_conv_bwd_pair(lay, need_gx1=True, NW=8, min_blocks=2, skip=(), TPB=16):
    chunks = chunks_slice(lay, NW)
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
    groups = [group_by_slice(ch) for ch in chunks]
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
        h2s: cute.Tensor,
        h2ps: cute.Tensor,
        Y: cute.Tensor,
        J: cute.Tensor,
        x1: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        gagg: cute.Tensor,
        gx1: cute.Tensor,
        fr: cute.Tensor,
        N: cutlass.Int32,
        E: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        blk, chunk, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        gq = lane // 4
        tq = lane % 4
        smem = cutlass.memory.SmemAllocator()
        sH = smem.allocate_tensor(cutlass.Int32, _L3(2, TE, H_STRIDE), 16)
        sHp = smem.allocate_tensor(cutlass.Int32, _L3(2, TE, H_STRIDE), 16)
        sY = smem.allocate_tensor(cutlass.Float32, _L3(2, TE, 16), 16)
        sJ = smem.allocate_tensor(cutlass.Float32, _L3(2, TE, JW), 16)
        sS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        sW = smem.allocate_tensor(cutlass.Float32, _L3(NW, TE, 33), 16)
        sWp = smem.allocate_tensor(cutlass.Float32, _L3(NW, TE, 33), 16)
        sD = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        hi16 = (lane // 16) % 2
        hi8 = (lane // 8) % 2

        slot = chunk * NW + warp
        # hi halves of the A fragments stay in registers; lo halves live in smem (lane-private)
        af = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Int32)
        sAL = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NW * 32 * 32), 16)
        for mk in cutlass.range_constexpr(8):
            for q in cutlass.range_constexpr(4):
                af[mk * 4 + q] = Wf[slot, lane, mk * 8 + q]
                sAL[(warp * 32 + mk * 4 + q) * 32 + lane] = Wf[slot, lane, mk * 8 + 4 + q]
        inv = [Winv[slot, lane, j] for j in range(4)]
        n_units = cutlass.Int32(0)
        for ci, ch in enumerate(chunks):
            if chunk == ci:
                n_units = cutlass.Int32(len(ch))

        t_begin = blk * TPB
        t_end = cutlass.min(t_begin + TPB, (E + TE - 1) // TE)
        if t_begin < t_end:
            _issue_edges(
                t_begin * TE,
                cutlass.min(TE, E - t_begin * TE),
                src,
                dst,
                h2s,
                h2ps,
                Y,
                J,
                sH,
                sHp,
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
                _issue_edges(
                    (ti + 1) * TE,
                    cutlass.min(TE, E - (ti + 1) * TE),
                    src,
                    dst,
                    h2s,
                    h2ps,
                    Y,
                    J,
                    sH,
                    sHp,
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
            # ---- phase 1: w, w′ of this warp's unit ----
            if warp < n_units and "p1" not in skip:
                acc = cute.make_rmem_tensor(cute.make_layout(8 * NT8), cutlass.Float32)
                accp = cute.make_rmem_tensor(cute.make_layout(8 * NT8), cutlass.Float32)
                for i in cutlass.range_constexpr(8 * NT8):
                    acc[i] = cutlass.Float32(0.0)
                    accp[i] = cutlass.Float32(0.0)
                for kk in cutlass.range_constexpr(4):
                    for nt in cutlass.range_constexpr(NT8):
                        r_ = nt * 8 + gq
                        bh0 = sH[buf, r_, kk * 8 + tq]
                        bh1 = sH[buf, r_, kk * 8 + tq + 4]
                        bl0 = sH[buf, r_, KP + kk * 8 + tq]
                        bl1 = sH[buf, r_, KP + kk * 8 + tq + 4]
                        ph0 = sHp[buf, r_, kk * 8 + tq]
                        ph1 = sHp[buf, r_, kk * 8 + tq + 4]
                        pl0 = sHp[buf, r_, KP + kk * 8 + tq]
                        pl1 = sHp[buf, r_, KP + kk * 8 + tq + 4]
                        for mt in cutlass.range_constexpr(2):
                            mk = mt * 4 + kk
                            o = (mt * NT8 + nt) * 4
                            a0, a1, a2, a3 = (
                                af[mk * 4],
                                af[mk * 4 + 1],
                                af[mk * 4 + 2],
                                af[mk * 4 + 3],
                            )
                            lb = (warp * 32 + mk * 4) * 32 + lane
                            c0, c1, c2, c3 = sAL[lb], sAL[lb + 32], sAL[lb + 64], sAL[lb + 96]
                            r = mma16816_z(a0, a1, a2, a3, bh0, bh1)
                            r = mma16816(a0, a1, a2, a3, bl0, bl1, r[0], r[1], r[2], r[3])
                            r = mma16816(c0, c1, c2, c3, bh0, bh1, r[0], r[1], r[2], r[3])
                            for q in cutlass.range_constexpr(4):
                                acc[o + q] = acc[o + q] + r[q]
                            r = mma16816_z(a0, a1, a2, a3, ph0, ph1)
                            r = mma16816(a0, a1, a2, a3, pl0, pl1, r[0], r[1], r[2], r[3])
                            r = mma16816(c0, c1, c2, c3, ph0, ph1, r[0], r[1], r[2], r[3])
                            for q in cutlass.range_constexpr(4):
                                accp[o + q] = accp[o + q] + r[q]
                for mt in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(NT8):
                        for q in cutlass.range_constexpr(4):
                            ch_ = mt * 16 + gq + (8 if q >= 2 else 0)
                            le = nt * 8 + 2 * tq + (q % 2)
                            jc = mt * 2 + (1 if q >= 2 else 0)
                            sW[warp, le, ch_] = acc[(mt * NT8 + nt) * 4 + q] * inv[jc]
                            sWp[warp, le, ch_] = accp[(mt * NT8 + nt) * 4 + q] * inv[jc]
            cute.arch.sync_threads()
            # ---- phase 2: warp → pairs; both directions of each pair, all slices and paths ----
            for ci, ch in enumerate(chunks):
                if chunk == ci:
                    for k in cutlass.range_constexpr(0 if "p2" in skip else EPW):
                        e = warp * EPW + k
                        ev = e < nv
                        ee = e
                        if e >= nv:
                            ee = 0
                        y0 = [sY[buf, ee, c] for c in range(16)]
                        pend = []
                        for dirn in cutlass.range_constexpr(2):
                            # direction 0: the canonical edge (dst ← src); 1: its reverse (src ← dst)
                            j = sS[buf, ee] if dirn == 0 else sD[buf, ee]
                            dn = sD[buf, ee] if dirn == 0 else sS[buf, ee]
                            yv = y0  # reverse direction: Y(−û) = (−1)^l2 Y(û), folded into the CG constants
                            gy = {}
                            rsum = cutlass.Float64(0.0) if BWD_GR64 else cutlass.Float32(0.0)
                            for (ib, u0_), members in groups[ci]:
                                gb = lay.x[ib]
                                xo = N * gb.cum + u0_ + lane + j * (gb.d * gb.K)
                                xv = [x1[xo + m1 * gb.K] for m1 in range(gb.d)]
                                gx = [None] * gb.d
                                for ui, un in members:
                                    p = un.p if dirn == 0 or p_l2_even(un.p) else _negated(un.p)
                                    d3 = 2 * p.l3 + 1
                                    tv = path_t(p, xv, yv)
                                    mb = lay.mid[p.out_block]
                                    gob = N * mb.cum + dn * (mb.d * mb.K) + p.out_off + un.u0 + lane
                                    ga = [gagg[gob + m3 * mb.K] for m3 in range(d3)]
                                    wv = sW[ui, ee, lane]
                                    gw = cutlass.Float32(0.0)
                                    for m3 in cutlass.range_constexpr(d3):
                                        gw = gw + ga[m3] * tv[m3]
                                    rsum = rsum + (
                                        cutlass.Float64(gw * sWp[ui, ee, lane])
                                        if BWD_GR64
                                        else gw * sWp[ui, ee, lane]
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
                            fy = [cutlass.Float32(0.0)] * 3
                            for (l2, m2), v in gy.items():
                                sgn = (
                                    -1.0 if dirn == 1 else 1.0
                                )  # s(l2)·(−1)^(l2−1) = −1 for the reverse edge
                                for k3 in cutlass.range_constexpr(3):
                                    jv = sJ[buf, ee, (_sh_off(l2) + m2) * 3 + k3]
                                    fy[k3] = fy[k3] + v * (jv if sgn > 0 else -jv)
                            k0, k1, s0, s1 = (
                                (cutlass.Float32(0.0) if BWD_GR64 else rsum),
                                fy[0],
                                fy[1],
                                fy[2],
                            )
                            if hi16 == 1:
                                k0, k1, s0, s1 = (
                                    fy[1],
                                    fy[2],
                                    (cutlass.Float32(0.0) if BWD_GR64 else rsum),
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
                            if cutlass.const_expr(BWD_GR64):
                                r64 = rsum + cute.arch.shuffle_sync_bfly(rsum, 16)
                                r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 8)
                                r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 4)
                                r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 2)
                                r64 = r64 + cute.arch.shuffle_sync_bfly(r64, 1)
                                pend.append(
                                    (
                                        ev,
                                        eidx[e0 + ee, dirn] * 4 + lane // 8,
                                        v,
                                        (lane % 8 == 0) & (lane >= 8),
                                    )
                                )
                                pend.append((ev, eidx[e0 + ee, dirn] * 4, r64, lane == 0))
                            else:
                                pend.append(
                                    (ev, eidx[e0 + ee, dirn] * 4 + lane // 8, v, lane % 8 == 0)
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
        h2s: cute.Tensor,
        h2ps: cute.Tensor,
        Y: cute.Tensor,
        J: cute.Tensor,
        x1: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        gagg: cute.Tensor,
        gx1: cute.Tensor,
        fr: cute.Tensor,
        N: cutlass.Int32,
        E: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        n_tiles = (E + TE - 1) // TE
        kernel(dst, src, eidx, h2s, h2ps, Y, J, x1, Wf, Winv, gagg, gx1, fr, N, E).launch(
            stream=stream,
            grid=[(n_tiles + TPB - 1) // TPB, n_chunks, 1],
            block=[NT, 1, 1],
            min_blocks_per_mp=min_blocks,
        )

    return launch, chunks, NW
