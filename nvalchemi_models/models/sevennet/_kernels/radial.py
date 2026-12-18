# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Radial weights for every edge pair and layer, precomputed in one dense tensor-core GEMM.

    W[p, c]  = Σ_k h2[p, k]  W3[k, c]        (radial weights of pair p, column c)
    Wp[p, c] = Σ_k h2'[p, k] W3[k, c]        (d/dr of the radial weights)

w depends only on |r|, so both directed edges of a pair share it and the forward and backward
passes read it instead of recomputing it. The GEMM uses the same 3-term fp16 split as the conv
kernels (hi·hi + hi·lo + lo·hi, fresh accumulator per k16 step).

Decomposition: a warp owns 32 columns (its W3 slice stays in registers as mma A fragments);
a CTA owns 8 such column units and streams tiles of 16 pairs through a cp.async double buffer;
results go through a per-warp smem transpose so global stores are 128-byte rows.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims

from .conv_fwd import _L3, H_STRIDE, KP, pack_unit_weights
from .mma import mma16816, mma16816_z

TE = 16  # pairs per tile (default)
UNITS = 8
NT = 32 * UNITS


class _Col:
    def __init__(self, col):
        self.col = col


def column_chunks(n_w):
    units = [_Col(c) for c in range(0, n_w, 32)]
    return [units[i : i + UNITS] for i in range(0, len(units), UNITS)]


def pack(w3):
    """A fragments for every 32-column unit of a layer's W3 [64, n_w]."""
    chunks = column_chunks(w3.shape[1])
    frag, inv = pack_unit_weights(w3, chunks, UNITS)
    return frag, inv, len(chunks)


def _make_issue(TE, deriv=True):
    @cute.jit
    def _issue(
        h2s: cute.Tensor,
        h2ps: cute.Tensor,
        sH: cute.Tensor,
        sHp: cute.Tensor,
        p0: cutlass.Int32,
        nv: cutlass.Int32,
        buf: cutlass.Int32,
        tid: cutlass.Int32,
    ):
        _issue_body(h2s, h2ps, sH, sHp, p0, nv, buf, tid, TE, deriv)

    return _issue


@cute.jit
def _issue_body(
    h2s: cute.Tensor,
    h2ps: cute.Tensor,
    sH: cute.Tensor,
    sHp: cute.Tensor,
    p0: cutlass.Int32,
    nv: cutlass.Int32,
    buf: cutlass.Int32,
    tid: cutlass.Int32,
    TE: cutlass.Constexpr,
    deriv: cutlass.Constexpr = True,
):
    for i in cutlass.range(tid, TE * 16, NT):
        e = i // 16
        c = i % 16
        ge = p0 + e
        sz = cutlass.Int32(16)
        if e >= nv:
            ge = p0
            sz = cutlass.Int32(0)
        prims.cp_async_shared_global(
            sH.iterator + ((buf * TE + e) * H_STRIDE + c * 4),
            h2s.iterator + (ge * 64 + c * 4),
            16,
            "cg",
            cp_size=sz,
        )
        if cutlass.const_expr(deriv):
            prims.cp_async_shared_global(
                sHp.iterator + ((buf * TE + e) * H_STRIDE + c * 4),
                h2ps.iterator + (ge * 64 + c * 4),
                16,
                "cg",
                cp_size=sz,
            )
    cute.arch.cp_async_commit_group()


def make_radial(n_w, tiles_per_cta=16, TE=16, deriv=True):
    """deriv=False computes W only (h2ps and Wp are ignored)."""
    NT8 = TE // 8
    _issue_t = _make_issue(TE, deriv)
    n_chunks = (n_w // 32 + UNITS - 1) // UNITS
    TPC = tiles_per_cta

    @cute.kernel
    def kernel(
        h2s: cute.Tensor,
        h2ps: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        W: cute.Tensor,
        Wp: cute.Tensor,
        P: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        chunk, blk, _ = cute.arch.block_idx()  # column chunk fastest: h2 rows shared in L2
        warp = tid // 32
        lane = tid % 32
        gq = lane // 4
        tq = lane % 4
        smem = cutlass.memory.SmemAllocator()
        sH = smem.allocate_tensor(cutlass.Int32, _L3(2, TE, H_STRIDE), 16)
        sHp = smem.allocate_tensor(cutlass.Int32, _L3(2, TE, H_STRIDE), 16)
        sW = smem.allocate_tensor(cutlass.Float32, _L3(UNITS, TE, 33), 16)
        sWp = smem.allocate_tensor(cutlass.Float32, _L3(UNITS, TE, 33), 16)
        slot = chunk * UNITS + warp
        col0 = slot * 32
        af = cute.make_rmem_tensor(cute.make_layout(64), cutlass.Int32)
        for i in cutlass.range_constexpr(64):
            af[i] = Wf[slot, lane, i]
        inv = [Winv[slot, lane, j] for j in range(4)]
        n_tiles = (P + TE - 1) // TE
        t_begin = blk * TPC
        t_end = cutlass.min(t_begin + TPC, n_tiles)
        if t_begin < t_end:
            _issue_t(
                h2s,
                h2ps,
                sH,
                sHp,
                t_begin * TE,
                cutlass.min(TE, P - t_begin * TE),
                cutlass.Int32(0),
                tid,
            )
        for ti in cutlass.range(t_begin, t_end):
            buf = (ti - t_begin) % 2
            if ti + 1 < t_end:
                _issue_t(
                    h2s,
                    h2ps,
                    sH,
                    sHp,
                    (ti + 1) * TE,
                    cutlass.min(TE, P - (ti + 1) * TE),
                    1 - buf,
                    tid,
                )
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            p0 = ti * TE
            nv = cutlass.min(TE, P - p0)
            if col0 < n_w:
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
                        for mt in cutlass.range_constexpr(2):
                            base = (mt * 4 + kk) * 8
                            o = (mt * NT8 + nt) * 4
                            a0, a1, a2, a3 = af[base], af[base + 1], af[base + 2], af[base + 3]
                            c0, c1, c2, c3 = af[base + 4], af[base + 5], af[base + 6], af[base + 7]
                            r = mma16816_z(a0, a1, a2, a3, bh0, bh1)
                            r = mma16816(a0, a1, a2, a3, bl0, bl1, r[0], r[1], r[2], r[3])
                            r = mma16816(c0, c1, c2, c3, bh0, bh1, r[0], r[1], r[2], r[3])
                            for q in cutlass.range_constexpr(4):
                                acc[o + q] = acc[o + q] + r[q]
                            if cutlass.const_expr(deriv):
                                ph0 = sHp[buf, r_, kk * 8 + tq]
                                ph1 = sHp[buf, r_, kk * 8 + tq + 4]
                                pl0 = sHp[buf, r_, KP + kk * 8 + tq]
                                pl1 = sHp[buf, r_, KP + kk * 8 + tq + 4]
                                r = mma16816_z(a0, a1, a2, a3, ph0, ph1)
                                r = mma16816(a0, a1, a2, a3, pl0, pl1, r[0], r[1], r[2], r[3])
                                r = mma16816(c0, c1, c2, c3, ph0, ph1, r[0], r[1], r[2], r[3])
                                for q in cutlass.range_constexpr(4):
                                    accp[o + q] = accp[o + q] + r[q]
                for mt in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(NT8):
                        for q in cutlass.range_constexpr(4):
                            ch = mt * 16 + gq + (8 if q >= 2 else 0)
                            le = nt * 8 + 2 * tq + (q % 2)
                            jc = mt * 2 + (1 if q >= 2 else 0)
                            sW[warp, le, ch] = acc[(mt * NT8 + nt) * 4 + q] * inv[jc]
                            if cutlass.const_expr(deriv):
                                sWp[warp, le, ch] = accp[(mt * NT8 + nt) * 4 + q] * inv[jc]
                cute.arch.sync_warp()
                for e in cutlass.range(0, nv):
                    W[(p0 + e) * n_w + col0 + lane] = sW[warp, e, lane]
                    if cutlass.const_expr(deriv):
                        Wp[(p0 + e) * n_w + col0 + lane] = sWp[warp, e, lane]
            cute.arch.sync_threads()

    @cute.jit
    def launch(
        h2s: cute.Tensor,
        h2ps: cute.Tensor,
        Wf: cute.Tensor,
        Winv: cute.Tensor,
        W: cute.Tensor,
        Wp: cute.Tensor,
        P: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        n_tiles = (P + TE - 1) // TE
        kernel(h2s, h2ps, Wf, Winv, W, Wp, P).launch(
            stream=stream, grid=[n_chunks, (n_tiles + TPC - 1) // TPC, 1], block=[NT, 1, 1]
        )

    return launch
