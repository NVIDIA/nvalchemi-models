# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The graph-parallel gradient chunk's COLUMN SCATTER-ADD: ONE CuTe DSL launch, no atomics."""

from __future__ import annotations

import cutlass
import torch
from cutlass import cute
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

__all__ = ["available", "run", "supports"]

THREADS_PER_ROW = 32
ROWS_PER_CTA = 4
TILE = THREADS_PER_ROW * 4


@cute.kernel
def _scatter_kernel(
    dst: cute.Tensor,
    src: cute.Tensor,
    idx: cute.Tensor,
    live: cute.Tensor,
    d: cutlass.Constexpr,
    threads_per_row: cutlass.Constexpr,
    rows_per_cta: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    row = bid * rows_per_cta + tid // threads_per_row
    lane = tid % threads_per_row
    body_tiles = d // (threads_per_row * 4)
    if row < src.shape[0]:
        if live[row]:
            dr = cutlass.Int64(idx[row])
            head = cutlass.Int32(dr & 3)
            tail = (4 - head) & 3
            first = cutlass.Float32(0.0)
            last = cutlass.Float32(0.0)
            if lane < head:
                first = dst[dr, lane] + src[row, lane]
            if lane < tail:
                col = d - 4 + head + lane
                last = dst[dr, col] + src[row, col]
            values = cute.make_rmem_tensor((4, body_tiles), cutlass.Float32)
            for k in cutlass.range_constexpr(body_tiles):
                if k < body_tiles - 1:
                    col = head + lane * 4 + k * (threads_per_row * 4)
                    raw = dst.iterator + dr * (d + 3) + col
                    ptr = cute.make_ptr(
                        cutlass.Float32, raw.toint(), cutlass.AddressSpace.gmem, assumed_align=16
                    )
                    gd = cute.make_tensor(ptr, cute.make_layout(4))
                    frag = values[(None, k)]
                    cute.autovec_copy(gd, frag)
                    for j in cutlass.range_constexpr(4):
                        values[j, k] = values[j, k] + src[row, col + j]
                else:
                    if head == 0 or lane < threads_per_row - 1:
                        col = head + lane * 4 + k * (threads_per_row * 4)
                        raw = dst.iterator + dr * (d + 3) + col
                        ptr = cute.make_ptr(
                            cutlass.Float32,
                            raw.toint(),
                            cutlass.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        gd = cute.make_tensor(ptr, cute.make_layout(4))
                        frag = values[(None, k)]
                        cute.autovec_copy(gd, frag)
                        for j in cutlass.range_constexpr(4):
                            values[j, k] = values[j, k] + src[row, col + j]
            for k in cutlass.range_constexpr(body_tiles):
                if k < body_tiles - 1:
                    col = head + lane * 4 + k * (threads_per_row * 4)
                    raw = dst.iterator + dr * (d + 3) + col
                    ptr = cute.make_ptr(
                        cutlass.Float32, raw.toint(), cutlass.AddressSpace.gmem, assumed_align=16
                    )
                    gd = cute.make_tensor(ptr, cute.make_layout(4))
                    cute.autovec_copy(values[(None, k)], gd)
                else:
                    if head == 0 or lane < threads_per_row - 1:
                        col = head + lane * 4 + k * (threads_per_row * 4)
                        raw = dst.iterator + dr * (d + 3) + col
                        ptr = cute.make_ptr(
                            cutlass.Float32,
                            raw.toint(),
                            cutlass.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        gd = cute.make_tensor(ptr, cute.make_layout(4))
                        cute.autovec_copy(values[(None, k)], gd)
            if lane < head:
                dst[dr, lane] = first
            if lane < tail:
                col = d - 4 + head + lane
                dst[dr, col] = last


@cute.jit
def _host(
    dst: cute.Tensor,
    src: cute.Tensor,
    idx: cute.Tensor,
    live: cute.Tensor,
    stream,
    d: cutlass.Constexpr,
):
    _scatter_kernel(dst, src, idx, live, d, THREADS_PER_ROW, ROWS_PER_CTA).launch(
        grid=((src.shape[0] + ROWS_PER_CTA - 1) // ROWS_PER_CTA, 1, 1),
        block=(THREADS_PER_ROW * ROWS_PER_CTA, 1, 1),
        stream=stream,
    )


_CACHE: dict = {}


def _compiled(d: int, idx32: bool = False):
    fn = _CACHE.get((d, idx32))
    if fn is None:
        n, m = cute.sym_int(), cute.sym_int()
        fdst = make_fake_tensor(cutlass.Float32, (n, d + 3), stride=(d + 3, 1), assumed_align=16)
        fsrc = make_fake_tensor(cutlass.Float32, (m, d), stride=(d, 1), assumed_align=16)
        fidx = make_fake_tensor(
            cutlass.Int32 if idx32 else cutlass.Int64,
            (m,),
            stride=(1,),
            assumed_align=4 if idx32 else 8,
        )
        flive = make_fake_tensor(cutlass.Boolean, (m,), stride=(1,), assumed_align=1)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = _CACHE[(d, idx32)] = cute.compile(
            _host, fdst, fsrc, fidx, flive, stream, d, options="--enable-tvm-ffi"
        )
    return fn


def available() -> bool:
    """The DSL imported (this module did) and a CUDA device is present."""
    return torch.cuda.is_available()


def supports(dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor, live: torch.Tensor) -> bool:
    """Whether :func:`run` takes these inputs (else the caller runs its torch path): dtypes, contiguous ``(N, D + 3)`` / ``(M, D)`` with ``D`` a multiple of 128, 16-byte aligned bases."""
    if not (dst.dim() == 2 and src.dim() == 2):
        return False
    m, d = int(src.shape[0]), int(src.shape[1])
    return (
        dst.is_cuda
        and dst.dtype == torch.float32
        and src.dtype == torch.float32
        and idx.dtype in (torch.int64, torch.int32)
        and live.dtype == torch.bool
        and dst.device == src.device == idx.device == live.device
        and d > 0
        and d % TILE == 0
        and int(dst.shape[1]) == d + 3
        and tuple(idx.shape) == (m,)
        and tuple(live.shape) == (m,)
        and dst.is_contiguous()
        and src.is_contiguous()
        and idx.is_contiguous()
        and live.is_contiguous()
        and 0 < m < 2**31 - 64
        and 0 < int(dst.shape[0]) < 2**40
        and dst.data_ptr() % 16 == 0
        and src.data_ptr() % 16 == 0
        and idx.data_ptr() % idx.element_size() == 0
    )


def run(dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor, live: torch.Tensor) -> None:
    """Destination-passing entry (contract in the module docstring)."""
    if not supports(dst, src, idx, live):
        raise ValueError(
            f"list_col_scatter: unsupported inputs (dst {tuple(dst.shape)} {dst.dtype}, src {tuple(src.shape)} {src.dtype}, idx {tuple(idx.shape)} {idx.dtype}, "
            f"live {tuple(live.shape)} {live.dtype}; see supports())"
        )
    _compiled(int(src.shape[1]), idx.dtype == torch.int32)(dst, src, idx, live)
