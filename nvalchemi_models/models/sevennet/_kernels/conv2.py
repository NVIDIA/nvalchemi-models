# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused convolution kernels, code-shared version (v3).

Same algorithms as conv_fwd.py / conv_bwd.py (v2), but the generated code no longer has a
specialized copy per unit:
  - the radial MMA is one code path shared by all warps;
  - the TP code depends only on the CG triple (l1, l2, l3); unit-specific offsets (input
    block, channel slice, output block/offset, smem slice) are runtime values read from a
    per-warp slot table.
This cuts the kernel size (and compile time) several-fold and keeps the instruction
working set of a CTA small. The grid is chunk-major so co-resident CTAs share code.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.experimental import primitives as prims

from .conv_fwd import (
    _L3,
    H_STRIDE,
    KP,
    TE,
    Unit,
    issue_tile,
    path_t,
)
from .mma import mma16816, mma16816_z

NT8 = TE // 8  # n8 tiles per edge tile
NSLOT = 8  # ints per slot: triple, in_cum, U, u0, out_cum, K_out, out_off, slice


@cute.jit
def issue_tile_ind(
    tiles: cute.Tensor,
    src: cute.Tensor,
    hrow: cute.Tensor,
    h2s: cute.Tensor,
    Y: cute.Tensor,
    sH: cute.Tensor,
    sY: cute.Tensor,
    sS: cute.Tensor,
    ti: cutlass.Int32,
    buf: cutlass.Int32,
    tid: cutlass.Int32,
    NT: cutlass.Constexpr,
):
    """issue_tile, but the h2 row of edge e is h2s[hrow[e]] (radial MLP evaluated once per pair)."""
    e0 = tiles[ti, 0]
    nv = tiles[ti, 1]
    for i in cutlass.range(tid, TE * 16, NT):
        e = i // 16
        c = i % 16
        sz = cutlass.Int32(16)
        hr = cutlass.Int32(0)
        if e < nv:
            hr = hrow[e0 + e]
        else:
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sH.iterator + ((buf * TE + e) * H_STRIDE + c * 4),
            h2s.iterator + (hr * 64 + c * 4),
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
    if tid < TE:
        ge = e0 + tid
        sz = cutlass.Int32(4)
        if tid >= nv:
            ge = e0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sS.iterator + (buf * TE + tid), src.iterator + ge, 4, "ca", cp_size=sz
        )
    cute.arch.cp_async_commit_group()


class Triple:
    def __init__(self, l1, l2, l3, cg):
        self.l1, self.l2, self.l3, self.cg = l1, l2, l3, cg


def triples_of(lay):
    out = {}
    for g in lay.groups:
        for p in g.paths:
            key = (g.l1, p.l2, p.l3)
            if key not in out:
                out[key] = Triple(g.l1, p.l2, p.l3, p.cg)
    return list(out.values())


def chunks_by_triple(lay, units_per_cta):
    """Units sorted by triple (then cost) so a CTA's warps usually run the same code."""
    units = [
        Unit(g, pi, p, u0)
        for g in lay.groups
        for pi, p in enumerate(g.paths)
        for u0 in range(0, g.mul, 32)
    ]
    units.sort(key=lambda u: (-(u.cost), u.g.l1, u.p.l2, u.p.l3))
    return [units[i : i + units_per_cta] for i in range(0, len(units), units_per_cta)]


def chunks_by_slice(lay, units_per_cta):
    """Units of the same input slice (input irrep × 32 channels) share a CTA, so their x1[src]
    gathers for a tile hit L1; parts of different slices are packed when they fit."""
    sl = {}
    for g in lay.groups:
        for pi, p in enumerate(g.paths):
            for u0 in range(0, g.mul, 32):
                sl.setdefault((g.in_block, u0), []).append(Unit(g, pi, p, u0))
    parts = []
    for us in sl.values():
        us.sort(key=lambda u: (u.p.l2, u.p.l3))
        parts.extend(us[i : i + units_per_cta] for i in range(0, len(us), units_per_cta))
    parts.sort(key=lambda c: -len(c))
    chunks = []
    for part in parts:
        for ch in chunks:
            if len(ch) + len(part) <= units_per_cta:
                ch.extend(part)
                break
        else:
            chunks.append(list(part))
    return chunks


def slot_table(lay, chunks, units_per_cta, triples, chunk_slices=None):
    tid = {(t.l1, t.l2, t.l3): i for i, t in enumerate(triples)}
    tab = torch.full((len(chunks) * units_per_cta, NSLOT), -1, dtype=torch.int32)
    for ci, ch in enumerate(chunks):
        for wi, u in enumerate(ch):
            xb, mb = lay.x[u.g.in_block], lay.mid[u.p.out_block]
            si = chunk_slices[ci].index((u.g.in_block, u.u0)) if chunk_slices else 0
            tab[ci * units_per_cta + wi] = torch.tensor(
                [tid[(u.g.l1, u.p.l2, u.p.l3)], xb.cum, xb.K, u.u0, mb.cum, mb.K, u.p.out_off, si],
                dtype=torch.int32,
            )
    return tab


# ------------------------------------------------------------------ forward
def make_conv_fwd(
    lay, units_per_cta=4, UNROLL=2, LOLO=False, min_blocks=0, indirect=False, chunking="triple"
):
    UNITS = units_per_cta
    NT = 32 * UNITS
    chunks = chunks_by_triple(lay, UNITS) if chunking == "triple" else chunks_by_slice(lay, UNITS)
    n_chunks = len(chunks)
    triples = triples_of(lay)
    slots = slot_table(lay, chunks, UNITS, triples)

    @cute.kernel
    def kernel(
        tiles: cute.Tensor,
        blocks: cute.Tensor,
        src: cute.Tensor,
        hrow: cute.Tensor,
        h2s: cute.Tensor,
        Y: cute.Tensor,
        x1: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        St: cute.Tensor,
        agg: cute.Tensor,
        N: cutlass.Int32,
        Nagg: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        blk, chunk, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        gq = lane // 4
        tq = lane % 4
        smem = cutlass.memory.SmemAllocator()
        sH = smem.allocate_tensor(cutlass.Int32, _L3(2, TE, H_STRIDE), 16)
        sY = smem.allocate_tensor(cutlass.Float32, _L3(2, TE, 16), 16)
        sS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        sW = smem.allocate_tensor(cutlass.Float32, _L3(UNITS, TE, 33), 16)

        slot = chunk * UNITS + warp
        trip = St[slot, 0]
        in_cum = St[slot, 1]
        U = St[slot, 2]
        u0 = St[slot, 3]
        out_cum = St[slot, 4]
        K_out = St[slot, 5]
        out_off = St[slot, 6]
        af = cute.make_rmem_tensor(cute.make_layout(64), cutlass.Int32)
        for i in cutlass.range_constexpr(64):
            af[i] = Wf[slot, lane, i]
        inv = [Winv[slot, lane, j] for j in range(4)]
        nacc = cute.make_rmem_tensor(cute.make_layout(7), cutlass.Float32)
        for i in cutlass.range_constexpr(7):
            nacc[i] = cutlass.Float32(0.0)
        xb = N * in_cum + u0 + lane
        ob = Nagg * out_cum + out_off + u0 + lane  # agg may be a node chunk (tile nodes are local)

        t_begin = blocks[blk]
        t_end = blocks[blk + 1]
        if t_begin < t_end:
            if cutlass.const_expr(indirect):
                issue_tile_ind(
                    tiles, src, hrow, h2s, Y, sH, sY, sS, t_begin, cutlass.Int32(0), tid, NT
                )
            else:
                issue_tile(tiles, src, h2s, Y, sH, sY, sS, t_begin, cutlass.Int32(0), tid, NT)
        for ti in cutlass.range(t_begin, t_end):
            buf = (ti - t_begin) % 2
            if ti + 1 < t_end:
                if cutlass.const_expr(indirect):
                    issue_tile_ind(tiles, src, hrow, h2s, Y, sH, sY, sS, ti + 1, 1 - buf, tid, NT)
                else:
                    issue_tile(tiles, src, h2s, Y, sH, sY, sS, ti + 1, 1 - buf, tid, NT)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            node = tiles[ti, 2]
            last = tiles[ti, 3]
            nv = tiles[ti, 1]
            if trip >= 0:
                acc = cute.make_rmem_tensor(cute.make_layout(8 * NT8), cutlass.Float32)
                for i in cutlass.range_constexpr(8 * NT8):
                    acc[i] = cutlass.Float32(0.0)
                for kk in cutlass.range_constexpr(4):
                    for nt in cutlass.range_constexpr(NT8):
                        r_ = nt * 8 + gq
                        bh0 = sH[buf, r_, kk * 8 + tq]
                        bh1 = sH[buf, r_, kk * 8 + tq + 4]
                        bl0 = sH[buf, r_, KP + kk * 8 + tq]
                        bl1 = sH[buf, r_, KP + kk * 8 + tq + 4]
                        for mt in cutlass.range_constexpr(2):
                            base = (mt * 4 + kk) * 8
                            o = (mt * NT8 + nt) * 4
                            r = mma16816_z(
                                af[base], af[base + 1], af[base + 2], af[base + 3], bh0, bh1
                            )
                            r = mma16816(
                                af[base],
                                af[base + 1],
                                af[base + 2],
                                af[base + 3],
                                bl0,
                                bl1,
                                r[0],
                                r[1],
                                r[2],
                                r[3],
                            )
                            r = mma16816(
                                af[base + 4],
                                af[base + 5],
                                af[base + 6],
                                af[base + 7],
                                bh0,
                                bh1,
                                r[0],
                                r[1],
                                r[2],
                                r[3],
                            )
                            if LOLO:
                                r = mma16816(
                                    af[base + 4],
                                    af[base + 5],
                                    af[base + 6],
                                    af[base + 7],
                                    bl0,
                                    bl1,
                                    r[0],
                                    r[1],
                                    r[2],
                                    r[3],
                                )
                            for q in cutlass.range_constexpr(4):
                                acc[o + q] = acc[o + q] + r[q]  # IEEE add across k16 steps
                for mt in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(NT8):
                        for q in cutlass.range_constexpr(4):
                            ch = mt * 16 + gq + (8 if q >= 2 else 0)
                            le = nt * 8 + 2 * tq + (q % 2)
                            jc = mt * 2 + (1 if q >= 2 else 0)
                            sW[warp, le, ch] = acc[(mt * NT8 + nt) * 4 + q] * inv[jc]
                cute.arch.sync_warp()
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
                                w = sW[warp, e + k, lane]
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
        hrow: cute.Tensor,
        h2s: cute.Tensor,
        Y: cute.Tensor,
        x1: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        St: cute.Tensor,
        agg: cute.Tensor,
        N: cutlass.Int32,
        Nagg: cutlass.Int32,
        n_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(tiles, blocks, src, hrow, h2s, Y, x1, Wf, Winv, St, agg, N, Nagg).launch(
            stream=stream,
            grid=[n_blocks, n_chunks, 1],
            block=[NT, 1, 1],
            min_blocks_per_mp=min_blocks,
        )

    return launch, chunks, slots


# ------------------------------------------------------------------ backward
