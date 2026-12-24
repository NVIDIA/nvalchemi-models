# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute


class ReduceWgrad:
    def __init__(self, m, n, splits):
        self.size, self.splits = m * n, splits

    @cute.jit
    def __call__(self, workspace: cute.Tensor, output: cute.Tensor, stream):
        partials = cute.make_tensor(
            workspace.iterator, cute.make_layout((self.size, self.splits), stride=(1, self.size))
        )
        out = cute.make_tensor(output.iterator, cute.make_layout((self.size,)))
        self.kernel(partials, out).launch(
            grid=(cute.ceil_div(self.size, 512), 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, partials: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        start = bid * 512 + tid * 4
        if start < self.size:
            value = cute.make_rmem_tensor((4,), cutlass.Float32)
            first = cute.make_tensor(partials.iterator + start, cute.make_layout((4,)))
            cute.autovec_copy(first, value)
            for sid in cutlass.range_constexpr(1, self.splits):
                next_value = cute.make_rmem_tensor((4,), cutlass.Float32)
                src = cute.make_tensor(
                    partials.iterator + sid * self.size + start, cute.make_layout((4,))
                )
                cute.autovec_copy(src, next_value)
                value.store(value.load() + next_value.load())
            dst = cute.make_tensor(out.iterator + start, cute.make_layout((4,)))
            cute.autovec_copy(value, dst)
