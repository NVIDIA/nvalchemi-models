# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, const_expr

DH = 128
BM = 128
BK = 64
RED_THREADS = 256
OUT_WS = 0
OUT_F32 = 1
OUT_BF16 = 2
USE_PDL = True


def _epi_dst(thr_mma, thr_copy, mOut, tiler, coord, epi_tiler):
    gC = cute.local_tile(mOut, tiler, (coord[0], coord[1], None), proj=(1, 1, None))
    return thr_copy.partition_D(cute.zipped_divide(thr_mma.partition_C(gC), epi_tiler))


def _vec4(t):
    return cute.zipped_divide(t, (1, 4))


def _flat8(t):
    return cute.zipped_divide(cute.make_tensor(t.iterator, cute.make_layout(cute.size(t))), (8,))


@cute.jit
def _norm8(x, t, g, eps):
    wg = t * g
    ss = cute.arch.warp_reduction_sum(
        (x * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0), threads_in_group=16
    )
    sd = cute.arch.warp_reduction_sum(
        (wg * x).reduce(cute.ReductionOp.ADD, Float32(0.0), 0), threads_in_group=16
    )
    inv = cute.math.rsqrt(ss * Float32(1.0 / DH) + eps, fastmath=True)
    c = inv * inv * (sd * Float32(1.0 / DH))
    return inv * (wg - x * c)


@cute.kernel
def _reduce_kernel_flat(
    mWS: cute.Tensor,
    mY16: cute.Tensor,
    mY32: cute.Tensor,
    nsplit: Int32,
    M: Int32,
    nc4: Int32,
    k16_4: Int32,
    mode: cutlass.Constexpr,
    flat_threads: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * flat_threads + tidx
    cute.arch.griddepcontrol_wait()
    if idx < M * nc4:
        m = idx // nc4
        c4 = idx - m * nc4
        gWS = _vec4(mWS)
        src0 = gWS[(None, (m, c4))]
        acc = cute.make_fragment_like(src0)
        acc.store(src0.load())
        for s in cutlass.range(1, nsplit, unroll=8):
            acc.store(acc.load() + gWS[(None, (s * M + m, c4))].load())
        v = acc.load()
        if const_expr(mode == 0):
            _vec4(mY32)[(None, (m, c4))].store(v)
        elif const_expr(mode == 1):
            _vec4(mY16)[(None, (m, c4))].store(v.to(BFloat16))
        else:
            if c4 < k16_4:
                _vec4(mY16)[(None, (m, c4))].store(v.to(BFloat16))
            else:
                _vec4(mY32)[(None, (m, c4 - k16_4))].store(v)


@cute.kernel
def _reduce_kernel_flat_static(
    mWS: cute.Tensor,
    mY16: cute.Tensor,
    mY32: cute.Tensor,
    M: Int32,
    nc4: Int32,
    k16_4: Int32,
    mode: cutlass.Constexpr,
    nsplit: cutlass.Constexpr,
    flat_threads: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * flat_threads + tidx
    cute.arch.griddepcontrol_wait()
    if idx < M * nc4:
        m = idx // nc4
        c4 = idx - m * nc4
        gWS = _vec4(mWS)
        src0 = gWS[(None, (m, c4))]
        acc = cute.make_fragment_like(src0)
        acc.store(src0.load())
        for s in cutlass.range_constexpr(1, nsplit):
            acc.store(acc.load() + gWS[(None, (s * M + m, c4))].load())
        v = acc.load()
        if const_expr(mode == 0):
            _vec4(mY32)[(None, (m, c4))].store(v)
        elif const_expr(mode == 1):
            _vec4(mY16)[(None, (m, c4))].store(v.to(BFloat16))
        else:
            if c4 < k16_4:
                _vec4(mY16)[(None, (m, c4))].store(v.to(BFloat16))
            else:
                _vec4(mY32)[(None, (m, c4 - k16_4))].store(v)


RED_SLICES = RED_THREADS // 32


@cute.kernel
def _reduce_kernel_sliced(
    mWS: cute.Tensor,
    mY16: cute.Tensor,
    mY32: cute.Tensor,
    nsplit: Int32,
    M: Int32,
    nc4: Int32,
    k16_4: Int32,
    mode: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tidx % 32
    w = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    smem = utils.SmemAllocator()
    red = smem.allocate_tensor(
        Float32, cute.make_layout((RED_SLICES, 32, 4), stride=(128, 4, 1)), byte_alignment=16
    )
    cute.arch.griddepcontrol_wait()
    c = bidx * 32 + lane
    valid = c < M * nc4
    m = c // nc4
    c4 = c - m * nc4
    gWS = _vec4(mWS)
    acc = cute.make_fragment_like(gWS[(None, (0, 0))])
    for i in cutlass.range_constexpr(4):
        acc[i] = Float32(0.0)
    if valid:
        for s in cutlass.range(w, nsplit, RED_SLICES, unroll=8):
            acc.store(acc.load() + gWS[(None, (s * M + m, c4))].load())
    for i in cutlass.range_constexpr(4):
        red[w, lane, i] = acc[i]
    cute.arch.barrier()
    if w == 0:
        if valid:
            out = cute.make_fragment_like(gWS[(None, (0, 0))])
            for i in cutlass.range_constexpr(4):
                t = red[0, lane, i]
                for j in cutlass.range_constexpr(1, RED_SLICES):
                    t = t + red[j, lane, i]
                out[i] = t
            v = out.load()
            if const_expr(mode == 0):
                _vec4(mY32)[(None, (m, c4))].store(v)
            elif const_expr(mode == 1):
                _vec4(mY16)[(None, (m, c4))].store(v.to(BFloat16))
            else:
                if c4 < k16_4:
                    _vec4(mY16)[(None, (m, c4))].store(v.to(BFloat16))
                else:
                    _vec4(mY32)[(None, (m, c4 - k16_4))].store(v)


def _launch_reduce(
    ws,
    y16,
    y32,
    M,
    nc4,
    k16_4,
    mode,
    stream,
    sliced=False,
    nsplit_static=0,
    flat_threads=RED_THREADS,
    pdl=True,
):
    nsplit = ws.shape[0]
    total = M * nc4
    mWS = cute.make_tensor(
        ws.iterator,
        cute.make_layout((ws.shape[0] * ws.shape[1], ws.shape[2]), stride=(ws.layout.stride[1], 1)),
    )
    if const_expr(sliced):
        _reduce_kernel_sliced(mWS, y16, y32, nsplit, M, nc4, k16_4, mode).launch(
            grid=[(total + 31) // 32, 1, 1],
            block=[RED_THREADS, 1, 1],
            stream=stream,
            use_pdl=USE_PDL and pdl,
        )
    elif const_expr(nsplit_static > 0):
        _reduce_kernel_flat_static(
            mWS, y16, y32, M, nc4, k16_4, mode, nsplit_static, flat_threads
        ).launch(
            grid=[(total + flat_threads - 1) // flat_threads, 1, 1],
            block=[flat_threads, 1, 1],
            stream=stream,
            use_pdl=USE_PDL and pdl,
        )
    else:
        _reduce_kernel_flat(mWS, y16, y32, nsplit, M, nc4, k16_4, mode, flat_threads).launch(
            grid=[(total + flat_threads - 1) // flat_threads, 1, 1],
            block=[flat_threads, 1, 1],
            stream=stream,
            use_pdl=USE_PDL and pdl,
        )


def _wview(w):
    return cute.make_tensor(w.iterator, cute.select(w.layout, mode=[1, 0]))


def _wsview(ws):
    return cute.make_tensor(ws.iterator, cute.select(ws.layout, mode=[2, 1, 0]))
