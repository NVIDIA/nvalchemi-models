# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Flat scalar split-K fixup for latency-bound small contiguous outputs."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

F32 = cutlass.Float32


class _ReduceFlatScalar:
    def __init__(self, nsplit):
        self.nsplit = nsplit

    @cute.jit
    def __call__(self, ws, y, y2, n0: cutlass.Int32, stream: cuda.CUstream):
        total = cute.assume(ws.shape[1] * ws.shape[2], divby=256)
        self.kernel(total, ws.iterator, y.iterator).launch(
            grid=[total // 256, 1, 1], block=[256, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, total: cutlass.Int32, p_ws: cute.Pointer, p_y: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = bidx * 256 + tidx
        total = cute.assume(total, divby=256)
        ws = cute.make_tensor(p_ws, cute.make_layout((self.nsplit, total), stride=(total, 1)))
        y = cute.make_tensor(p_y, cute.make_layout((total,)))
        vals = cute.make_rmem_tensor((self.nsplit,), F32)
        for s in cutlass.range_constexpr(self.nsplit):
            vals[s] = ws[s, idx]
        acc = vals[0]
        for s in cutlass.range_constexpr(1, self.nsplit):
            acc = acc + vals[s]
        y[idx] = acc
