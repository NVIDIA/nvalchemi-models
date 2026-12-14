# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Produce power-of-two scales for live grouped GEMM rows on the GPU."""

import threading
from typing import Any, Literal

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
)

_THREADS = 128
_ROWS_PER_CTA = _THREADS // 32
_CACHE: dict[tuple[int, int], Any] = {}
_LOCK = threading.RLock()


@cute.jit
def _warp_row_scale(magnitude: cutlass.Uint32) -> cutlass.Float32:
    for offset in (16, 8, 4, 2, 1):
        magnitude = cutlass.max(
            magnitude,
            cute.arch.shuffle_sync_bfly(magnitude, offset=offset),
        )
    exponent = magnitude & cutlass.Uint32(0x7F800000)
    # Target [8192, 16384) for normal values. Both this scale and its
    # reciprocal combined with the x256 weight scale must stay normal.
    bits = cutlass.Uint32(0x85800000) - exponent
    bits = cutlass.max(bits, cutlass.Uint32(0x06800000))
    bits = cutlass.min(bits, cutlass.Uint32(0x7A800000))
    if magnitude == cutlass.Uint32(0):
        bits = cutlass.Uint32(0x43800000)
    if exponent == cutlass.Uint32(0x7F800000):
        bits = cutlass.Uint32(0x3F800000)
    return bits.bitcast(cutlass.Float32)


@cute.jit
def _magnitude(value: cutlass.Float32) -> cutlass.Uint32:
    return value.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)


class _ScaleRows:
    def __init__(self, width: int) -> None:
        self.width = width

    @cute.jit
    def __call__(self, source: cute.Tensor, scale: cute.Tensor, stream: CUstream) -> None:
        self.kernel(source, scale).launch(
            grid=(cute.ceil_div(source.shape[0], _ROWS_PER_CTA), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, source: cute.Tensor, scale: cute.Tensor) -> None:
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        row = block * _ROWS_PER_CTA + tid // 32
        lane = tid % 32
        if row < source.shape[0]:
            magnitude = cutlass.Uint32(0)
            for index in cutlass.range_constexpr(self.width // 32):
                value = source[(row, lane + 32 * index)]
                magnitude = cutlass.max(magnitude, _magnitude(value))
            value = _warp_row_scale(magnitude)
            if lane == 0:
                scale[row] = value


@cached_kernel(_CACHE, _LOCK)
def _compile(key: tuple[int, int]) -> Any:
    _, width = key
    rows = cute.sym_int32()
    return compile_kernel(
        cute.compile,
        _ScaleRows(width),
        make_fake_tensor(cutlass.Float32, (rows, width), (width, 1), assumed_align=16),
        make_fake_tensor(cutlass.Float32, (rows,), (1,), assumed_align=16),
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )


def scale_rows(source: torch.Tensor, stream: CUstream) -> torch.Tensor:
    """Compute a scale for each contiguous FP32 row on the caller's stream."""
    scales = source.new_empty((source.shape[0],))
    _compile((source.get_device(), source.shape[1]))(source, scales, stream)
    return scales


_Producer = Literal["pack", "radial", "complex_dx"]
_ProducerKey = tuple[
    int,
    _Producer,
    int,
    int,
    int,
    tuple[int, ...],
    tuple[int, ...] | None,
]
_PRODUCER_CACHE: dict[_ProducerKey, Any] = {}
_PRODUCER_LOCK = threading.RLock()


class _ProduceRows:
    def __init__(self, mode: _Producer, inner: int, width: int, vector: int) -> None:
        self.mode = mode
        self.inner = inner
        self.width = width
        self.vector = vector

    @cute.jit
    def __call__(
        self,
        source: cute.Tensor,
        auxiliary: cute.Tensor | None,
        output: cute.Tensor,
        scales: cute.Tensor,
        stream: CUstream,
    ) -> None:
        work = source.shape[0] if cutlass.const_expr(self.mode == "complex_dx") else output.shape[0]
        self.kernel(source, auxiliary, output, scales).launch(
            grid=(cute.ceil_div(work, _ROWS_PER_CTA), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        auxiliary: cute.Tensor | None,
        output: cute.Tensor,
        scales: cute.Tensor,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        row = block * _ROWS_PER_CTA + tid // 32
        lane = tid % 32
        magnitude = cutlass.Uint32(0)
        fragment = cute.make_layout(self.vector)
        values = cute.make_rmem_tensor(fragment, cutlass.Float32)
        if cutlass.const_expr(self.mode == "complex_dx"):
            if row < source.shape[0]:
                real_row = source[(cutlass.Int64(row), 0, None)]
                imag_row = auxiliary[(cutlass.Int64(row), 0, None)]
                dst0 = output[(row * 2, None)]
                dst1 = output[(row * 2 + 1, None)]
                half_tiles = self.width // self.vector
                for chunk in cutlass.range_constexpr(half_tiles // 32):
                    tile = lane + 32 * chunk
                    cute.autovec_copy(cute.local_tile(real_row, (self.vector,), (tile,)), values)
                    for i in cutlass.range_constexpr(self.vector):
                        magnitude = cutlass.max(magnitude, _magnitude(values[i]))
                    cute.autovec_copy(values, cute.local_tile(dst0, (self.vector,), (tile,)))
                    for i in cutlass.range_constexpr(self.vector):
                        values[i] = -values[i]
                    cute.autovec_copy(
                        values, cute.local_tile(dst1, (self.vector,), (half_tiles + tile,))
                    )

                    cute.autovec_copy(cute.local_tile(imag_row, (self.vector,), (tile,)), values)
                    for i in cutlass.range_constexpr(self.vector):
                        magnitude = cutlass.max(magnitude, _magnitude(values[i]))
                    cute.autovec_copy(
                        values, cute.local_tile(dst0, (self.vector,), (half_tiles + tile,))
                    )
                    cute.autovec_copy(values, cute.local_tile(dst1, (self.vector,), (tile,)))
                scale = _warp_row_scale(magnitude)
                if lane == 0:
                    scales[row * 2] = scale
                    scales[row * 2 + 1] = scale
        elif row < output.shape[0]:
            edge = cutlass.Int64(row // self.inner)
            component = row % self.inner
            source_row = source[(edge, component, None)]
            target_row = output[(row, None)]
            if cutlass.const_expr(self.mode == "radial"):
                radial_row = auxiliary[(edge, 0, None)]
                radial_values = cute.make_rmem_tensor(fragment, cutlass.Float32)
            for chunk in cutlass.range_constexpr(self.width // (32 * self.vector)):
                tile = lane + 32 * chunk
                cute.autovec_copy(cute.local_tile(source_row, (self.vector,), (tile,)), values)
                if cutlass.const_expr(self.mode == "radial"):
                    cute.autovec_copy(
                        cute.local_tile(radial_row, (self.vector,), (tile,)), radial_values
                    )
                    values.store(values.load() * radial_values.load())
                for i in cutlass.range_constexpr(self.vector):
                    magnitude = cutlass.max(magnitude, _magnitude(values[i]))
                cute.autovec_copy(values, cute.local_tile(target_row, (self.vector,), (tile,)))
            scale = _warp_row_scale(magnitude)
            if lane == 0:
                scales[row] = scale


@cached_kernel(_PRODUCER_CACHE, _PRODUCER_LOCK)
def _compile_producer(key: _ProducerKey) -> Any:
    _, mode, inner, width, vector, input_stride, auxiliary_stride = key
    edges = cute.sym_int32()
    rows = cute.sym_int32()
    output_width = 2 * width if mode == "complex_dx" else width
    alignment = 4 * vector
    return compile_kernel(
        cute.compile,
        _ProduceRows(mode, inner, width, vector),
        make_fake_tensor(
            cutlass.Float32, (edges, inner, width), input_stride, assumed_align=alignment
        ),
        None
        if auxiliary_stride is None
        else make_fake_tensor(
            cutlass.Float32, (edges, 1, width), auxiliary_stride, assumed_align=alignment
        ),
        make_fake_tensor(
            cutlass.Float32, (rows, output_width), (output_width, 1), assumed_align=16
        ),
        make_fake_tensor(cutlass.Float32, (rows,), (1,), assumed_align=16),
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )


def _row_vectors(tensor: torch.Tensor, vector: int) -> bool:
    return (
        tensor.stride(-1) == 1
        and tensor.data_ptr() % (4 * vector) == 0
        and all(stride % vector == 0 for stride in tensor.stride()[:-1])
    )


def _produce(
    source: torch.Tensor,
    auxiliary: torch.Tensor | None,
    mode: _Producer,
) -> tuple[torch.Tensor, torch.Tensor]:
    edges, inner, width = source.shape
    rows, output_width = (2 * edges, 2 * width) if mode == "complex_dx" else (edges * inner, width)
    output = source.new_empty((rows, output_width))
    scales = source.new_empty((rows,))
    vector = 4 if width % 128 == 0 else 2
    if not _row_vectors(source, vector) or (
        auxiliary is not None and not _row_vectors(auxiliary, vector)
    ):
        vector = 1
    key = (
        source.get_device(),
        mode,
        inner,
        width,
        vector,
        source.stride(),
        None if auxiliary is None else auxiliary.stride(),
    )
    with torch.cuda.device(source.device):
        stream = CUstream(current_cuda_stream_handle(source.device))
        _compile_producer(key)(source, auxiliary, output, scales, stream)
    return output, scales


def pack_scaled_rows(
    source: torch.Tensor,
    radial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack rank-two or rank-three rows, optionally multiplying per-edge radial weights."""
    if source.ndim == 2:
        source = source.unsqueeze(1)
    return _produce(
        source,
        None if radial is None else radial.unsqueeze(1),
        "pack" if radial is None else "radial",
    )


def complex_dx_scaled_rows(
    grad_real: torch.Tensor,
    grad_imag: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write [dReal, dImag] and [dImag, -dReal] per edge with their common scale."""
    edges = grad_real.shape[0]
    return _produce(
        grad_real.reshape(edges, 1, -1),
        grad_imag.reshape(edges, 1, -1),
        "complex_dx",
    )
