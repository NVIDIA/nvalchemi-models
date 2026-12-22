# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Radial MLP of every layer in one launch, written as the operand rows of the radial weights.

For pair p and layer t (W0[t]: 8 x 64, W1[t]: 64 x 64, both fp32):

    h1  = silu(emb[p] @ W0[t])                 h1' = silu'(emb[p] @ W0[t]) * (demb[p] @ W0[t])
    h2  = silu(h1 @ W1[t])                     h2' = silu'(h1 @ W1[t]) * (h1' @ W1[t])

H[t, p] holds h2 as fp16 hi/lo pairs in the layout of the consumer: 96 words [lo | hi | hi] for the
tensor-core GEMM (kernels/radial_gemm.py) or 64 words [hi | lo] for kernels/radial.py; H'[t, p] holds
h2' likewise. This is the work of two torch GEMMs per layer, the activation pass and the split pass of
kernels/edge.py, without their [P, 64] intermediates in global memory: the kernel reads 64 bytes per
pair and writes the operand rows.

Grid: (tiles of 64 pairs) x layers, 256 threads per CTA. The first layer of the tile goes to shared
memory (hidden-major); the second is a 64 x 64 x 64 SIMT GEMM in which thread (tr, tc) owns outputs
rows 4tr..4tr+3, columns 4tc..4tc+3; its epilogue activates, splits and stores them.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from .edge import _silu_parts, split_pair

BM = 64  # pairs per tile
NH = 64  # hidden width (both layers)
NT = 256
PAD = 4  # row padding of the shared-memory tiles (keeps 16-byte alignment, staggers the banks)


def make_radial_mlp(n_layers, hw=96):
    """hw: int32 words per operand row, 96 ([lo | hi | hi]) or 64 ([hi | lo])."""
    if hw not in (96, 64):
        raise ValueError(f"unsupported operand row width {hw}")
    # word offsets of the copies of the hi and lo halves within a row
    hi_at, lo_at = ((32, 64), (0,)) if hw == 96 else ((0,), (32,))

    @cute.kernel
    def kernel(
        emb: cute.Tensor,
        demb: cute.Tensor,
        W0: cute.Tensor,
        W1: cute.Tensor,
        H: cute.Tensor,
        Hp: cute.Tensor,
        M: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        tile, t, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        lay = cute.make_layout((NH, BM + PAD), stride=(BM + PAD, 1))
        sA = smem.allocate_tensor(cutlass.Float32, lay, 16)  # h1  [hidden, pair]
        sAp = smem.allocate_tensor(cutlass.Float32, lay, 16)  # h1' [hidden, pair]
        sB = smem.allocate_tensor(cutlass.Float32, lay, 16)  # W1[t] [hidden, column]
        r0 = tile * BM

        # ---- first layer: thread → hidden unit tid % 64, pairs tid // 64 + 4q ----
        h = tid % NH
        w0 = [W0[(t * 8 + k) * NH + h] for k in range(8)]
        for q in cutlass.range_constexpr(BM // 4):
            r = tid // NH + 4 * q
            g = r0 + r
            if g >= M:
                g = M - 1
            a = emb[g * 8] * w0[0]
            ap = demb[g * 8] * w0[0]
            for k in cutlass.range_constexpr(1, 8):
                a = a + emb[g * 8 + k] * w0[k]
                ap = ap + demb[g * 8 + k] * w0[k]
            h1, d1 = _silu_parts(a)
            sA[h, r] = h1
            sAp[h, r] = d1 * ap
        for i in cutlass.range(tid, NH * NH, NT):
            k = i // NH
            c = i % NH
            sB[k, c] = W1[(t * NH + k) * NH + c]
        cute.arch.sync_threads()

        # ---- second layer: 4 x 4 outputs per thread, value and derivative ----
        tr = tid // 16
        tc = tid % 16
        acc = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
        accp = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
        for q in cutlass.range_constexpr(16):
            acc[q] = cutlass.Float32(0.0)
            accp[q] = cutlass.Float32(0.0)
        for k0 in cutlass.range(0, NH, 16):
            # one 64-term fp32 chain per output, the summation order of the cuBLAS GEMM this replaces
            for kk in cutlass.range_constexpr(16):
                k = k0 + kk
                a4 = [sA[k, tr * 4 + i] for i in range(4)]
                p4 = [sAp[k, tr * 4 + i] for i in range(4)]
                b4 = [sB[k, tc * 4 + j] for j in range(4)]
                for i in cutlass.range_constexpr(4):
                    for j in cutlass.range_constexpr(4):
                        acc[i * 4 + j] = acc[i * 4 + j] + a4[i] * b4[j]
                        accp[i * 4 + j] = accp[i * 4 + j] + p4[i] * b4[j]

        # ---- activation, fp16 hi/lo split, operand rows ----
        for i in cutlass.range_constexpr(4):
            r = r0 + tr * 4 + i
            if r < M:
                for w in cutlass.range_constexpr(2):
                    x0 = acc[i * 4 + 2 * w]
                    x1 = acc[i * 4 + 2 * w + 1]
                    v0, d0 = _silu_parts(x0)
                    v1, d1 = _silu_parts(x1)
                    hi, lo = split_pair(v0, v1)
                    hi2, lo2 = split_pair(d0 * accp[i * 4 + 2 * w], d1 * accp[i * 4 + 2 * w + 1])
                    o = (t * M + r) * hw + tc * 2 + w
                    for off in hi_at:
                        H[o + off] = hi
                        Hp[o + off] = hi2
                    for off in lo_at:
                        H[o + off] = lo
                        Hp[o + off] = lo2

    @cute.jit
    def launch(
        emb: cute.Tensor,
        demb: cute.Tensor,
        W0: cute.Tensor,
        W1: cute.Tensor,
        H: cute.Tensor,
        Hp: cute.Tensor,
        M: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(emb, demb, W0, W1, H, Hp, M).launch(
            stream=stream, grid=[(M + BM - 1) // BM, n_layers, 1], block=[NT, 1, 1]
        )

    return launch
