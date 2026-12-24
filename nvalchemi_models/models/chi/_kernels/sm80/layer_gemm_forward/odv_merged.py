# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync, warp  # noqa: F401
from cutlass.cute.runtime import from_dlpack

SHORT_ACCUM = True

_compiled = {}

from odv_merged_kernel import _kernel  # noqa: E402


@cute.jit
def _host(
    a,
    b,
    a2,
    b2,
    y,
    stream: cuda.CUstream,
    BM: cutlass.Constexpr,
    BN: cutlass.Constexpr,
    BK: cutlass.Constexpr,
    WM: cutlass.Constexpr,
    WN: cutlass.Constexpr,
    WK: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    K: cutlass.Constexpr,
    K2: cutlass.Constexpr,
    SHORT: cutlass.Constexpr,
    GM: cutlass.Constexpr,
):
    _kernel(a, b, a2, b2, y, BM, BN, BK, WM, WN, WK, STAGES, K, K2, SHORT, GM).launch(
        grid=(GM, b.shape[0] // BN, a.shape[0] // BM // GM),
        block=(WM * WN * WK * 32, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
    )


from odv_planning import (  # noqa: E402
    _plan,  # noqa: E402
    _tile_cost,  # noqa: E402
)


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    if any(t.dim() != 2 for t in (o, dmom, w_o, w_dv, y)):
        raise ValueError("o_dv operands must be matrices")
    m, k = o.shape
    n, kw = w_o.shape
    k2 = w_dv.shape[1]
    if not (
        o.dtype == torch.bfloat16
        and w_o.dtype == torch.bfloat16
        and dmom.dtype == torch.float32
        and w_dv.dtype == torch.bfloat16
        and y.dtype == torch.float32
    ):
        raise ValueError("o_dv operand dtypes")
    if not (
        16 <= m <= 131072
        and m % 16 == 0
        and 512 <= k <= 4096
        and k % 512 == 0
        and kw == k
        and 128 <= n <= 32768
        and n % 128 == 0
        and k2 in (96, 192, 288, 384)
        and k // 128 in (k2 // 24, 2 * (k2 // 24))
    ):
        raise ValueError("o_dv geometry outside contract")
    if dmom.shape != (m, k2) or w_dv.shape != (n, k2) or y.shape != (m, n):
        raise ValueError("o_dv operand shapes")
    if max(m * k, m * k2, m * n) > 2**31:
        raise ValueError("o_dv activation-side element limit")
    tensors = o, w_o, dmom, w_dv, y
    if any(t.stride(1) != 1 or t.stride(0) * t.element_size() % 16 for t in tensors):
        raise ValueError("o_dv requires contiguous columns and 16-byte-aligned rows")
    bm, bn, bk, wm, wn, wk, stages = _plan(m, n, k, k2)
    cfg = (bm, bn, 128, wm, wn, wk, max(2, stages // 2))
    narrow_waves = ((m // bm) * (n // bn) + 107) // 108
    wide_waves = ((m // 128) * (n // 128) + 107) // 108
    if m >= 256 and m % 128 == 0 and wk == 1 and 1.6 * wide_waves < narrow_waves:
        cfg = (128, 128, 64, 4, 2, 1, 4)
        bm = 128
    bm0, bn0, bk0, wm0, wn0, wk0, stages0 = cfg
    if m % 96 == 0 and wk0 == 1:
        current_cost = _tile_cost(m, n, k, k2, bm0, bn0, wk0)
        middle_cost = _tile_cost(m, n, k, k2, 96, 128, 1)
        if middle_cost < current_cost:
            cfg = (96, 128, 64, 2, 4, 1, 4)
            bm = 96
    bm, bn, bk, wm, wn, wk, stages = cfg
    main_bytes = (bm + bn) * bk * stages * 2
    reduction_bytes = max(1, 2 * (wk - 1) * bm * (bn + 8)) * 4
    if (
        bk != 128
        or 64 < 16 * wk
        or stages < 2
        or stages > k // bk
        or max(main_bytes, reduction_bytes) > 160 * 1024
    ):
        pass
        return odv_warp_k_router.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
    gm = max(g for g in range(1, 9) if (m // bm) % g == 0)
    key = tuple((tuple(t.shape), tuple(t.stride())) for t in tensors), cfg, SHORT_ACCUM
    args = tuple(from_dlpack(t, assumed_align=16) for t in tensors)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = _compiled.get(key)
    if fn is None:
        bm, bn, bk, wm, wn, wk, stages = cfg
        fn = cute.compile(
            _host,
            *args,
            stream,
            BM=bm,
            BN=bn,
            BK=bk,
            WM=wm,
            WN=wn,
            WK=wk,
            STAGES=stages,
            K=k,
            K2=k2,
            SHORT=SHORT_ACCUM,
            GM=gm,
        )
        _compiled[key] = fn
    fn(*args, stream)


import odv_warp_k_router  # noqa: E402
