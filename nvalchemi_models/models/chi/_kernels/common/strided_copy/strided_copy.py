# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Elementwise strided copy / dtype convert and the tiles route's per-step virial flush: CuTe DSL, CUDA cores only."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

__all__ = ["gather_rows", "refill", "run", "supports", "virial_flush"]

I32 = cutlass.Int32
I64 = cutlass.Int64
F32 = cutlass.Float32
GMEM = cute.AddressSpace.gmem
NT = 256
MAX_DIMS = 5
_DT = {
    torch.float64: cutlass.Float64,
    torch.float32: cutlass.Float32,
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.int32: cutlass.Int32,
}


@cute.kernel
def _copy_kernel(src: cute.Pointer, dst: cute.Pointer, n1: I64, n2: I64, n3: I64, n4: I64, s0: I64, s1: I64, s2: I64, s3: I64, s4: I64,
                 d0: I64, d1: I64, d2: I64, d3: I64, d4: I64, total: I64):  # fmt: skip
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    i = I64(bx) * NT + I64(tx)
    if i < total:
        r = i
        c4 = r % n4
        r = r // n4
        c3 = r % n3
        r = r // n3
        c2 = r % n2
        r = r // n2
        c1 = r % n1
        c0 = r // n1
        so = c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3 + c4 * s4
        do = c0 * d0 + c1 * d1 + c2 * d2 + c3 * d3 + c4 * d4
        ms = cute.make_tensor(src + so, cute.make_layout(1))
        md = cute.make_tensor(dst + do, cute.make_layout(1))
        md[0] = ms[0].to(md.element_type)


@cute.jit
def _copy_host(src: cute.Pointer, dst: cute.Pointer, n1: I64, n2: I64, n3: I64, n4: I64, s0: I64, s1: I64, s2: I64, s3: I64, s4: I64,
               d0: I64, d1: I64, d2: I64, d3: I64, d4: I64, total: I64, grid: I32, stream: cuda.CUstream):  # fmt: skip
    _copy_kernel(src, dst, n1, n2, n3, n4, s0, s1, s2, s3, s4, d0, d1, d2, d3, d4, total).launch(
        grid=[grid, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.kernel
def _refill_kernel(
    ps: cute.Pointer, pd: cute.Pointer, cs: cute.Pointer, cd: cute.Pointer, npos: I32, ntot: I32
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    i = bx * NT + tx
    if i < npos:
        ms = cute.make_tensor(ps + i, cute.make_layout(1))
        md = cute.make_tensor(pd + i, cute.make_layout(1))
        md[0] = ms[0].to(md.element_type)
    elif i < ntot:
        ms = cute.make_tensor(cs + (i - npos), cute.make_layout(1))
        md = cute.make_tensor(cd + (i - npos), cute.make_layout(1))
        md[0] = ms[0].to(md.element_type)


@cute.jit
def _refill_host(
    ps: cute.Pointer,
    pd: cute.Pointer,
    cs: cute.Pointer,
    cd: cute.Pointer,
    npos: I32,
    ntot: I32,
    stream: cuda.CUstream,
):
    _refill_kernel(ps, pd, cs, cd, npos, ntot).launch(
        grid=[(ntot + NT - 1) // NT, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.kernel
def _gather_kernel(
    src: cute.Pointer,
    dst: cute.Pointer,
    idx: cute.Pointer,
    w: I64,
    ss0: I64,
    ss1: I64,
    ds0: I64,
    ds1: I64,
    total: I64,
):
    bx, _, _ = cute.arch.block_idx()
    tx, _, _ = cute.arch.thread_idx()
    i = I64(bx) * NT + I64(tx)
    if i < total:
        r = i // w
        c = i % w
        mi = cute.make_tensor(idx + r, cute.make_layout(1))
        j = I64(mi[0])
        if j >= 0:
            ms = cute.make_tensor(src + (j * ss0 + c * ss1), cute.make_layout(1))
            md = cute.make_tensor(dst + (r * ds0 + c * ds1), cute.make_layout(1))
            md[0] = ms[0].to(md.element_type)


@cute.jit
def _gather_host(src: cute.Pointer, dst: cute.Pointer, idx: cute.Pointer, w: I64, ss0: I64, ss1: I64, ds0: I64, ds1: I64, total: I64,
                 grid: I32, stream: cuda.CUstream):  # fmt: skip
    _gather_kernel(src, dst, idx, w, ss0, ss1, ds0, ds1, total).launch(
        grid=[grid, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.kernel
def _virial_kernel(vir: cute.Pointer, cell: cute.Pointer, stack: cute.Pointer, nl: I32):
    tx, _, _ = cute.arch.thread_idx()
    mv = cute.make_tensor(vir, cute.make_layout((3, 3), stride=(3, 1)))
    mc = cute.make_tensor(cell, cute.make_layout((3, 3), stride=(3, 1)))
    if tx < 9:
        ii = tx // 3
        jj = tx % 3
        acc = F32(0.0)
        for k in cutlass.range_constexpr(3):
            sk = F32(0.0)
            for li in cutlass.range(nl, unroll=1):
                ms = cute.make_tensor(stack + I64(li) * 9, cute.make_layout((3, 3), stride=(3, 1)))
                sk = sk + ms[k, jj]
            acc = acc + mc[k, ii] * sk
        mv[ii, jj] = mv[ii, jj] + acc
    cute.arch.sync_threads()
    mz = cute.make_tensor(stack, cute.make_layout(nl * 9))
    for e in cutlass.range(tx, nl * 9, 64, unroll=1):
        mz[e] = F32(0.0)


@cute.jit
def _virial_host(
    vir: cute.Pointer, cell: cute.Pointer, stack: cute.Pointer, nl: I32, stream: cuda.CUstream
):
    _virial_kernel(vir, cell, stack, nl).launch(grid=[1, 1, 1], block=[64, 1, 1], stream=stream)


_COMPILED: dict = {}
_STREAMS: dict = {}


def supports(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """The copy's contract: CUDA, equal shapes of <= 5 dims, dtypes in the table, the same device."""
    return (
        dst.is_cuda
        and src.is_cuda
        and dst.device == src.device
        and tuple(dst.shape) == tuple(src.shape)
        and dst.dim() <= MAX_DIMS
        and dst.dtype in _DT
        and src.dtype in _DT
    )


def _pad(t: torch.Tensor) -> tuple[list[int], list[int]]:
    k = MAX_DIMS - t.dim()
    return [1] * k + list(t.shape), [0] * k + list(t.stride())


def _ptr(t: torch.Tensor):
    return make_ptr(_DT[t.dtype], t.data_ptr(), GMEM, assumed_align=t.element_size())


def run(dst: torch.Tensor, src: torch.Tensor) -> None:
    """``dst[...] = src[...]`` (cast to ``dst.dtype``), one launch; see :func:`supports`."""
    if not supports(dst, src):
        raise ValueError(
            f"strided_copy: unsupported {tuple(dst.shape)} {dst.dtype} <- {tuple(src.shape)} {src.dtype} ({dst.device} / {src.device})"
        )
    total = dst.numel()
    if total == 0:
        return
    shp, ss = _pad(src)
    _, ds = _pad(dst)
    grid = (total + NT - 1) // NT
    stream = cuda.CUstream(torch.cuda.current_stream(dst.device).cuda_stream)
    args = [
        _ptr(src),
        _ptr(dst),
        *(I64(x) for x in shp[1:]),
        *(I64(x) for x in ss),
        *(I64(x) for x in ds),
        I64(total),
        I32(grid),
    ]
    key = ("copy", src.dtype, dst.dtype)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = cute.compile(_copy_host, *args, stream)
    fn(*args, stream)


def refill(
    pos_dst: torch.Tensor,
    pos_src: torch.Tensor,
    cell_dst: torch.Tensor | None = None,
    cell_src: torch.Tensor | None = None,
) -> None:
    """``pos_dst[...] = pos_src[...]`` and (when given) ``cell_dst[...] = cell_src[...]``, each cast to its destination's dtype, in ONE launch (also for equal dtypes: no driver memcpy, which the zero-torch-ops record counts as a memcpy node)."""
    cell = cell_src is not None
    ops = (pos_dst, pos_src, cell_dst, cell_src) if cell else (pos_dst, pos_src)
    ok = (
        all(
            t.is_cuda and t.is_contiguous() and t.dtype in _DT and t.device == pos_dst.device
            for t in ops
        )
        and pos_dst.numel() == pos_src.numel()
        and (not cell or cell_dst.numel() == cell_src.numel())
    )
    if not ok:
        raise ValueError(
            "strided_copy.refill: operands must be contiguous CUDA tensors of the table's dtypes, equal numel per pair"
        )
    npos = pos_dst.numel()
    ntot = npos + (cell_dst.numel() if cell else 0)
    if ntot == 0:
        return
    h = torch.cuda.current_stream(pos_dst.device).cuda_stream
    stream = _STREAMS.get(h)
    if stream is None:
        stream = _STREAMS[h] = cuda.CUstream(h)
    cd, cs = (cell_dst, cell_src) if cell else (pos_dst, pos_src)
    args = [_ptr(pos_src), _ptr(pos_dst), _ptr(cs), _ptr(cd), I32(npos), I32(ntot)]
    key = ("refill", pos_src.dtype, pos_dst.dtype, cs.dtype, cd.dtype)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = cute.compile(_refill_host, *args, stream)
    fn(*args, stream)


def gather_rows(dst: torch.Tensor, src: torch.Tensor, idx: torch.Tensor) -> None:
    """``dst[r] = src[idx[r]]`` where ``idx[r] >= 0`` (rows with ``idx[r] < 0`` keep their values), cast to ``dst.dtype``; one launch, no host sync (capture-safe)."""
    ok = (
        dst.is_cuda
        and src.device == dst.device == idx.device
        and dst.dim() == src.dim() == 2
        and dst.shape[1] == src.shape[1]
        and idx.dtype == torch.int32
        and idx.dim() == 1
        and idx.is_contiguous()
        and idx.shape[0] == dst.shape[0]
        and dst.dtype in _DT
        and src.dtype in _DT
    )
    if not ok:
        raise ValueError(
            f"strided_copy.gather_rows: unsupported {tuple(dst.shape)} {dst.dtype} <- {tuple(src.shape)} {src.dtype} [{idx.dtype}]"
        )
    total = dst.numel()
    if total == 0:
        return
    grid = (total + NT - 1) // NT
    stream = cuda.CUstream(torch.cuda.current_stream(dst.device).cuda_stream)
    args = [_ptr(src), _ptr(dst), _ptr(idx), I64(int(dst.shape[1])), I64(src.stride(0)), I64(src.stride(1)), I64(dst.stride(0)),
            I64(dst.stride(1)), I64(total), I32(grid)]  # fmt: skip
    key = ("gather", src.dtype, dst.dtype)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = cute.compile(_gather_host, *args, stream)
    fn(*args, stream)


def virial_flush(virial: torch.Tensor, tcell: torch.Tensor, stack: torch.Tensor) -> None:
    """``virial += tcell^T @ stack.sum(0)[0]`` then ``stack.zero_()``: fp32, contiguous ``virial (3, 3)``, ``tcell (3, 3)``, ``stack (L, 1, 3, 3)``."""
    for name, t, shape in (("virial", virial, (3, 3)), ("tcell", tcell, (3, 3))):
        if (
            t.dtype != torch.float32
            or not t.is_contiguous()
            or tuple(t.shape) != shape
            or not t.is_cuda
        ):
            raise ValueError(
                f"strided_copy.virial_flush: {name} must be a contiguous fp32 CUDA {shape}, got {tuple(t.shape)} {t.dtype}"
            )
    if (
        stack.dtype != torch.float32
        or not stack.is_contiguous()
        or tuple(stack.shape[1:]) != (1, 3, 3)
        or not stack.is_cuda
    ):
        raise ValueError(
            f"strided_copy.virial_flush: stack must be a contiguous fp32 CUDA (L, 1, 3, 3), got {tuple(stack.shape)} {stack.dtype}"
        )
    stream = cuda.CUstream(torch.cuda.current_stream(virial.device).cuda_stream)
    args = [_ptr(virial), _ptr(tcell), _ptr(stack), I32(int(stack.shape[0]))]
    fn = _COMPILED.get("virial")
    if fn is None:
        fn = _COMPILED["virial"] = cute.compile(_virial_host, *args, stream)
    fn(*args, stream)
