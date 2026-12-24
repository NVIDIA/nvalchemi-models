# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Gain-gradient zero kernel with an L2 prefetch of the row kernel's first rows, CuTe DSL.
#
# dg = 0 (CTA 0), and every CTA issues prefetch.global.L2 for its share of the 128-byte lines of the first NROWS rows of
# the two row tensors (x, dyo) the row kernel launched right after it (PDL) reads first: the row kernel's start-up (its launch
# behind this kernel) overlaps the DRAM fetch of those rows. The prefetches change no memory contents. It lets its
# dependent launch at once: the dependent touches dg only after its own griddepcontrol_wait (the zeros complete and
# visible). Used by forward_outer_ring's entry-3 launch (two tensors, a plain launch).
import cutlass
import cutlass.cute as cute
from arch_gate import NO_CLUSTER, NO_PDL, gdc_launch_dependents, prefetch_l2  # noqa: F401
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

_GMEM = cute.AddressSpace.gmem
_NTHR = 256
_CAP_BYTES = 1 << 40  # (no cap: the first wave of rows measured best)
_FRAC_ALL = 0.5
_FRAC_PART = 1.0


@cute.kernel
def _zero_prefetch_kernel(
    mDg: cute.Tensor,
    mX: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
    mCnt: cute.Tensor,
    NROWS: Int32,
    D: cutlass.Constexpr,
):
    gdc_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    if bidx == 0:
        z = cute.make_rmem_tensor((4,), Float32)
        z.fill(0.0)
        for i in cutlass.range_constexpr((D // 4 + _NTHR - 1) // _NTHR):
            c4 = tidx + i * _NTHR
            if c4 < D // 4:
                cute.autovec_copy(z, cute.local_tile(mDg, (4,), (c4,)))
    LPR = D // 32  # 128-byte lines per row
    addrs = [mX.iterator.toint(), mB.iterator.toint(), mC.iterator.toint()]
    total = NROWS * LPR
    for l in cutlass.range(bidx * _NTHR + tidx, total, gdim * _NTHR, unroll=1):  # noqa: E741
        off = Int64(l) * Int64(32)
        for k in cutlass.range_constexpr(2):
            p = cute.make_ptr(Float32, addrs[k] + off * 4, _GMEM, assumed_align=128)
            prefetch_l2(p, cache_level="L2")


_cache = {}


def _fn(D):
    key = D
    fn = _cache.get(key)
    if fn is None:

        @cute.jit
        def host(mDg, mX, mB, mC, mCnt, NROWS: Int32, grid: Int32, stream):
            _zero_prefetch_kernel(mDg, mX, mB, mC, mCnt, NROWS, D).launch(
                grid=[grid, 1, 1], block=[_NTHR, 1, 1], stream=stream, use_pdl=False
            )

        m = cute.sym_int()
        rows = lambda: make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=32)  # noqa: E731
        fn = cute.compile(
            host,
            make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=32),
            rows(),
            rows(),
            rows(),
            make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=32),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def launch(dg, x, b, c, nrows, lines_per_thread=4):
    """dg = 0 and an L2 prefetch of rows [0, nrows) of x and b (c is not read)."""
    D = dg.shape[0]
    if nrows >= int(x.shape[0]):
        if D > 1024:
            # the first wave covers every row: prefetch only its first part (the zero kernel completes, and with it
            # the row kernel's wait before its atomics, before the whole problem has streamed into L2)
            nrows = int(nrows * _FRAC_ALL)
    else:
        nrows = int(nrows * _FRAC_PART)
    nrows = max(0, min(int(nrows), int(x.shape[0]), _CAP_BYTES // (2 * D * 4)))
    total = nrows * (D // 32)
    grid = max(1, min(1024, -(-total // (_NTHR * lines_per_thread))))
    _fn(D)(dg, x, b, c, dg, nrows, grid)
