# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused convolution forward (v2): radial GEMM on tensor cores + TP from the accumulators.

Per warp, a "unit" = one TP path × 32 output channels = 32 radial columns.
The GEMM is transposed so each warp's weights are the A operand and stay in registers:
    wᵀ[32 ch, TE edges] = W3ᵀ[32 ch, 64] @ h2ᵀ[64, TE]
using mma.sync m16n8k16 with the 3-term fp16 split (hi·hi + hi·lo + lo·hi, ~22 bits).
After the MMA, lane (g, q) holds w for channels {g, g+8, g+16, g+24} and edges
{2q, 2q+1, 8+2q, 9+2q} of the tile, and runs the TP for exactly those pairs; node sums are
reduced across the 4 q-lanes with shuffles at the node's last tile.

Tiles are node-aligned (TE=16 edges of one dst node, zero-padded), precomputed per graph.
CTA = (chunk of UNITS warps, block of tiles whose boundaries fall on node boundaries);
h2/Y/src tiles are double-buffered in shared memory with cp.async.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.experimental import primitives as prims

from .mma import mma16816

TE = 16
NH = 64
KP = NH // 2
H_STRIDE = 2 * KP + 4  # int32 per edge row in smem: 32 hi pairs, 32 lo pairs, pad


def _sh_off(ell):
    return ell * ell


class Unit:
    def __init__(self, g, pi, p, u0):
        self.g, self.p, self.u0 = g, p, u0
        self.col = g.col0 + pi * g.mul + u0
        self.cost = (2 * g.l1 + 1) * (2 * p.l2 + 1) + len(p.cg) + (2 * p.l3 + 1)


def make_chunks(lay, units_per_cta):
    units = [
        Unit(g, pi, p, u0)
        for g in lay.groups
        for pi, p in enumerate(g.paths)
        for u0 in range(0, g.mul, 32)
    ]
    units.sort(key=lambda u: -u.cost)
    return [units[i : i + units_per_cta] for i in range(0, len(units), units_per_cta)]


def split_f16(x):
    hi = x.to(torch.float16)
    lo = (x - hi.to(x.dtype)).to(torch.float16)
    return hi, lo


def pack_unit_weights(w3, chunks, units_per_cta):
    """Per-lane A fragments of every unit: int32 [n_chunks*units_per_cta, 32 lanes, 64],
    plus per-lane inverse column scales [.., 32, 4] for channels g, g+8, g+16, g+24."""
    dev = w3.device
    n_slots = len(chunks) * units_per_cta
    frag = torch.zeros(n_slots, 32, 64, dtype=torch.int32, device=dev)
    inv = torch.zeros(n_slots, 32, 4, dtype=torch.float32, device=dev)
    lane = torch.arange(32, device=dev)
    gq, tq = lane // 4, lane % 4
    for ci, ch in enumerate(chunks):
        for wi, un in enumerate(ch):
            W = w3.double()[:, un.col : un.col + 32].T  # [32 ch, 64 k]
            amax = W.abs().amax(1)
            s = torch.where(
                amax > 0, torch.floor(torch.log2(amax.clamp(min=1e-300))), torch.zeros_like(amax)
            )
            Ws = W * torch.pow(2.0, -s)[:, None]
            hi, lo = split_f16(Ws)
            hp = hi.contiguous().view(torch.int32)  # [32, 32 kpairs]
            lp = lo.contiguous().view(torch.int32)
            slot = ci * units_per_cta + wi
            for mt in range(2):
                for kk in range(4):
                    for q in range(4):
                        row = mt * 16 + gq + (8 if q in (1, 3) else 0)
                        kp = kk * 8 + tq + (4 if q in (2, 3) else 0)
                        base = (mt * 4 + kk) * 8
                        frag[slot, :, base + q] = hp[row, kp]
                        frag[slot, :, base + 4 + q] = lp[row, kp]
            sc = torch.pow(2.0, s).float()
            for j in range(4):
                inv[slot, :, j] = sc[gq + 8 * j]
    return frag, inv


def build_tiles(row_ptr, n_blocks_hint, n_tiles=None):
    """Node-aligned tiles [T, 4] = (edge_start, n_valid, node, is_last) and block starts.

    Blocks start at node starts, about ``ceil(T / n_blocks_hint)`` tiles apart. With ``n_tiles``
    (T, known to the caller) nothing is read back: the block table then has its largest possible
    length, the unused trailing blocks empty (they start and end at T)."""
    rp = row_ptr.long()
    dev = rp.device
    deg = rp[1:] - rp[:-1]
    nt = torch.clamp((deg + TE - 1) // TE, min=1)
    N = deg.shape[0]
    node = torch.repeat_interleave(torch.arange(N, device=dev), nt, output_size=n_tiles)
    first = torch.cumsum(nt, 0) - nt  # every node has a tile: its first tile, increasing
    k = torch.arange(node.shape[0], device=dev) - first[node]
    e0 = rp[node] + k * TE
    nv = torch.clamp(rp[node + 1] - e0, min=0, max=TE)
    last = (k == nt[node] - 1).long()
    tiles = torch.stack([e0, nv, node, last], 1).to(torch.int32).contiguous()
    T = tiles.shape[0]
    target = max(1, (T + n_blocks_hint - 1) // n_blocks_hint)
    # node n starts a block when a multiple of target lies in (first[n-1], first[n]]; node 0 always
    fb = torch.div(first, target, rounding_mode="floor")
    starts = torch.ones(N, dtype=torch.bool, device=dev)
    starts[1:] = fb[1:] != fb[:-1]
    if n_tiles is None:
        blocks = torch.cat([first[starts], first.new_full((1,), T)])
        return tiles, blocks.to(torch.int32).contiguous()
    nb = (T + target - 1) // target  # at most one start per multiple of target
    slot = torch.where(starts, torch.cumsum(starts, 0) - 1, nb + 1)
    blocks = first.new_full((nb + 2,), T).scatter_(0, slot, first)
    return tiles, blocks[: nb + 1].to(torch.int32).contiguous()


def path_t(p, xv, yv):
    """t[m3] = Σ C[m1,m2,m3] x[m1] Y[m2] (static CG). Each product x[m1]·Y[m2] is consumed by all
    its m3 entries right after it is formed, so at most one product is live (low register use)."""
    d3 = 2 * p.l3 + 1
    t = [None] * d3
    by_pair = {}
    for m1, m2, m3, c in p.cg:
        by_pair.setdefault((m1, m2), []).append((m3, c))
    for (m1, m2), ent in sorted(by_pair.items()):
        prod = xv[m1] * yv[_sh_off(p.l2) + m2]
        for m3, c in ent:
            term = cutlass.Float32(c) * prod
            t[m3] = term if t[m3] is None else t[m3] + term
    return [v if v is not None else cutlass.Float32(0.0) for v in t]


def _madd(acc, a, b, sgn):
    """acc ± a·b (a single FFMA either way)."""
    if acc is None:
        return a * b if sgn > 0 else -(a * b)
    return acc + a * b if sgn > 0 else acc - a * b


# Backward TP form: 1 (default) per CG class (tp_bwd); 0: per CG nonzero with the forward product
# recomputed for the weight gradient (the earlier form, kept for A/B tests).
BWD_CLASSES = True
# ∂E/∂r per edge sums thousands of same-sign products: accumulate it in fp64 (per lane, warp butterfly,
# atomics into an fp64 fr) when set. FastEngine allocates fr in fp64 accordingly.
BWD_GR64 = False
_CLS = {}


def cg_classes(p):
    """[(((m3, c), ...), [(m1, m2, sign), ...])]: the (m1, m2) pairs of the path whose coefficient
    vectors over m3 are equal up to sign, so one contraction with the output gradient serves them all."""
    if id(p) not in _CLS:
        vec = {}
        for m1, m2, m3, c in p.cg:
            vec.setdefault((m1, m2), {})[m3] = c
        cl = {}
        for pr, v in sorted(vec.items()):
            ks = sorted(v)
            s = 1.0 if v[ks[0]] > 0 else -1.0
            sig = tuple((k, round(s * v[k], 12)) for k in ks)
            if sig not in cl:
                cl[sig] = (tuple((k, s * v[k]) for k in ks), [])
            cl[sig][1].append((pr[0], pr[1], s))
        _CLS[id(p)] = (p, list(cl.values()))  # holds p so its id stays unique
    return _CLS[id(p)][1]


def tp_bwd(p, xv, yv, ga, wv, gx, gy):
    """Backward of one path for one edge and channel, given the output gradient ga[m3] and weight wv.

    Per CG class q = Σ_k c_k·ga[k] once; per (m1, m2) pair a[m1] ± Y[m2]·q and b[m2] ± x[m1]·q. Then
    gx[m1] += wv·a[m1] and gy[(l2, m2)] += wv·b[m2] in place, and the weight gradient Σ_m1 x[m1]·a[m1]
    is returned, so the forward product is not recomputed.
    """
    av = [None] * len(xv)
    bv = [None] * (2 * p.l2 + 1)
    for kv, mem in cg_classes(p):
        q = None
        for m3, c in kv:
            q = cutlass.Float32(c) * ga[m3] if q is None else q + cutlass.Float32(c) * ga[m3]
        for m1, m2, sg in mem:
            av[m1] = _madd(av[m1], yv[_sh_off(p.l2) + m2], q, sg)
            bv[m2] = _madd(bv[m2], xv[m1], q, sg)
    gw = None
    for m1, a in enumerate(av):
        if a is not None:
            gw = xv[m1] * a if gw is None else gw + xv[m1] * a
            gx[m1] = wv * a if gx[m1] is None else gx[m1] + wv * a
    for m2, b in enumerate(bv):
        if b is not None:
            k = (p.l2, m2)
            gy[k] = wv * b if k not in gy else gy[k] + wv * b
    return gw


@cute.jit
def issue_tile(
    tiles: cute.Tensor,
    src: cute.Tensor,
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
    """cp.async the tile's h2 (fp16 hi/lo), Y and src into buffer `buf` (zero-fill past nv)."""
    e0 = tiles[ti, 0]
    nv = tiles[ti, 1]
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


def make_conv_fwd(lay, units_per_cta=4, UNROLL=2, skip_mma=False, skip_tp=False):
    UNITS = units_per_cta
    NT = 32 * UNITS
    chunks = make_chunks(lay, UNITS)
    n_chunks = len(chunks)
    x_cum = [b.cum for b in lay.x]
    mid = [(b.d, b.K, b.cum) for b in lay.mid]

    @cute.kernel
    def kernel(
        tiles: cute.Tensor,
        blocks: cute.Tensor,
        src: cute.Tensor,
        h2s: cute.Tensor,
        Y: cute.Tensor,
        x1: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        agg: cute.Tensor,
        N: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        blk, chunk, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        gq = lane // 4
        tq = lane % 4
        smem = cutlass.memory.SmemAllocator()
        sH = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((2, TE, H_STRIDE), stride=(TE * H_STRIDE, H_STRIDE, 1)),
            16,
        )
        sY = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((2, TE, 16), stride=(TE * 16, 16, 1)), 16
        )
        sS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, TE), stride=(TE, 1)), 16)
        sW = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((UNITS, TE, 33), stride=(TE * 33, 33, 1)), 16
        )

        # this warp's A fragments (W3 slice of its unit) and channel scales
        slot = chunk * UNITS + warp
        af = cute.make_rmem_tensor(cute.make_layout(64), cutlass.Int32)
        for i in cutlass.range_constexpr(64):
            af[i] = Wf[slot, lane, i]
        inv = [Winv[slot, lane, j] for j in range(4)]

        t_begin = blocks[blk]
        t_end = blocks[blk + 1]

        nacc = cute.make_rmem_tensor(cute.make_layout(7), cutlass.Float32)
        for i in cutlass.range_constexpr(7):
            nacc[i] = cutlass.Float32(0.0)

        if t_begin < t_end:
            issue_tile(tiles, src, h2s, Y, sH, sY, sS, t_begin, cutlass.Int32(0), tid, NT)
        for ti in cutlass.range(t_begin, t_end):
            buf = (ti - t_begin) % 2
            if ti + 1 < t_end:
                issue_tile(tiles, src, h2s, Y, sH, sY, sS, ti + 1, 1 - buf, tid, NT)
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            node = tiles[ti, 2]
            last = tiles[ti, 3]

            for ci, ch in enumerate(chunks):
                if chunk == ci:
                    for wi, un in enumerate(ch):
                        if warp == wi:
                            g, p = un.g, un.p
                            d1 = 2 * g.l1 + 1
                            d3 = 2 * p.l3 + 1
                            U = g.mul
                            # MMA: acc[(mt*2 + nt)*4 + q]
                            acc = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
                            for i in cutlass.range_constexpr(16):
                                acc[i] = cutlass.Float32(0.0)
                            for kk in cutlass.range_constexpr(0 if skip_mma else 4):
                                for nt in cutlass.range_constexpr(2):
                                    bh0 = sH[buf, nt * 8 + gq, kk * 8 + tq]
                                    bh1 = sH[buf, nt * 8 + gq, kk * 8 + tq + 4]
                                    bl0 = sH[buf, nt * 8 + gq, KP + kk * 8 + tq]
                                    bl1 = sH[buf, nt * 8 + gq, KP + kk * 8 + tq + 4]
                                    for mt in cutlass.range_constexpr(2):
                                        base = (mt * 4 + kk) * 8
                                        o = (mt * 2 + nt) * 4
                                        r = mma16816(
                                            af[base],
                                            af[base + 1],
                                            af[base + 2],
                                            af[base + 3],
                                            bh0,
                                            bh1,
                                            acc[o],
                                            acc[o + 1],
                                            acc[o + 2],
                                            acc[o + 3],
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
                                        for q in cutlass.range_constexpr(4):
                                            acc[o + q] = r[q]
                            # w tile → this warp's private smem slice: sW[warp, edge, ch]
                            for mt in cutlass.range_constexpr(2):
                                for nt in cutlass.range_constexpr(2):
                                    for q in cutlass.range_constexpr(4):
                                        ch = mt * 16 + gq + (8 if q >= 2 else 0)
                                        le = nt * 8 + 2 * tq + (q % 2)
                                        jc = mt * 2 + (1 if q >= 2 else 0)
                                        sW[warp, le, ch] = acc[(mt * 2 + nt) * 4 + q] * inv[jc]
                            cute.arch.sync_warp()
                            # TP: lane = channel, loop over the tile's valid edges
                            xb = N * x_cum[g.in_block] + un.u0 + lane
                            nv = tiles[ti, 1]
                            # 4 edges per step: issue all gathers first (padded edges have w = 0)
                            for e in cutlass.range(0, 0 if skip_tp else nv, UNROLL):
                                xs = []
                                for k in cutlass.range_constexpr(UNROLL):
                                    xo = xb + sS[buf, e + k] * (d1 * U)
                                    xs.append([x1[xo + m1 * U] for m1 in range(d1)])
                                for k in cutlass.range_constexpr(UNROLL):
                                    yv = [sY[buf, e + k, c] for c in range(16)]
                                    tv = path_t(p, xs[k], yv)
                                    w = sW[warp, e + k, lane]
                                    for m3 in cutlass.range_constexpr(d3):
                                        nacc[m3] = nacc[m3] + w * tv[m3]
                            cute.arch.sync_warp()
                            if last != 0:
                                d3o, K, cum = mid[p.out_block]
                                for m3 in cutlass.range_constexpr(d3):
                                    agg[
                                        N * cum + (node * d3o + m3) * K + p.out_off + un.u0 + lane
                                    ] = nacc[m3]
                                    nacc[m3] = cutlass.Float32(0.0)
            cute.arch.sync_threads()

    @cute.jit
    def launch(
        tiles: cute.Tensor,
        blocks: cute.Tensor,
        src: cute.Tensor,
        h2s: cute.Tensor,
        Y: cute.Tensor,
        x1: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        agg: cute.Tensor,
        N: cutlass.Int32,
        n_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(tiles, blocks, src, h2s, Y, x1, Wf, Winv, agg, N).launch(
            stream=stream, grid=[n_blocks, n_chunks, 1], block=[NT, 1, 1]
        )

    return launch, chunks


JW = 48  # floats of dY/du per edge (16 components x 3)


def _L3(a, b, c):
    return cute.make_layout((a, b, c), stride=(b * c, c, 1))
