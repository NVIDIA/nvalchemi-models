# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adjoints of AIMNet2 scalar and projected-vector invariants."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute
from cutlass.torch import current_stream

from nvalchemi_models._kernels.fastf32.runtime import cached_kernel

from ._compile import fake_flat_tensor
from ._dispatch import _INT32_MAX

_SCALARS = 16
_COMPONENTS = 4
_PROJECTIONS = 12
_VECTORS = 3
_WARP_SIZE = 32
_PROJECTED_VJP_SERIAL_P = 0
_PROJECTED_VJP_LANE_P = 1
_ProjectionKernelKey = tuple[int, str, int, tuple[int, int], type[cutlass.Integer]]
_COMPILED: dict[_ProjectionKernelKey, Callable[..., None]] = {}
_LOCK = Lock()


@cute.kernel
def _projected_vjp_kernel(
    projected: cute.Tensor,
    projection: cute.Tensor,
    grad_output: cute.Tensor,
    grad_moments: cute.Tensor,
    rows: cutlass.Integer,
    channels: cutlass.Constexpr[int],
    grad_output_row_stride: cutlass.Int32,
    schedule: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
):
    offset_type = type(rows)
    thread = cute.arch.thread_idx()[0]
    block = offset_type(cute.arch.block_idx()[0])

    if schedule == _PROJECTED_VJP_SERIAL_P:
        index = block * threads + thread
        count = rows * channels * _SCALARS
        if index < count:
            radial = index % _SCALARS
            channel = (index // _SCALARS) % channels
            row = index // (channels * _SCALARS)
            h_row = row * grad_output_row_stride
            h_scalar = grad_output[h_row + channel * _SCALARS + radial]
            h_vector = h_row + channels * _SCALARS + channel * _PROJECTIONS
            y_row = channel * (rows * _VECTORS * _PROJECTIONS) + row * _VECTORS * _PROJECTIONS
            p_row = channel * (_SCALARS * _PROJECTIONS) + radial * _PROJECTIONS
            moment_row = (row * channels + channel) * _SCALARS * _COMPONENTS
            grad_moments[moment_row + radial * _COMPONENTS] = h_scalar
            accum_x = cutlass.Float32(0.0)
            accum_y = cutlass.Float32(0.0)
            accum_z = cutlass.Float32(0.0)
            for vector in cutlass.range_constexpr(_PROJECTIONS):
                projection_value = projection[p_row + vector]
                vector_cotangent = grad_output[h_vector + vector]
                projected_vector = y_row + vector
                norm_seed_x = cutlass.Float32(2.0) * projected[projected_vector] * vector_cotangent
                norm_seed_y = (
                    cutlass.Float32(2.0)
                    * projected[projected_vector + _PROJECTIONS]
                    * vector_cotangent
                )
                norm_seed_z = (
                    cutlass.Float32(2.0)
                    * projected[projected_vector + 2 * _PROJECTIONS]
                    * vector_cotangent
                )
                accum_x += norm_seed_x * projection_value
                accum_y += norm_seed_y * projection_value
                accum_z += norm_seed_z * projection_value
            output_index = moment_row + radial * _COMPONENTS
            grad_moments[output_index + 1] = accum_x
            grad_moments[output_index + 2] = accum_y
            grad_moments[output_index + 3] = accum_z
    else:
        lane = thread % 16
        warp_lane = thread % _WARP_SIZE
        group = block * (threads // 16) + thread // 16
        row = group // channels
        channel = group % channels
        group_base = (warp_lane // 16) * 16
        y_row = channel * (rows * _VECTORS * _PROJECTIONS) + row * _VECTORS * _PROJECTIONS
        h_row = row * grad_output_row_stride
        h_vector = h_row + channels * _SCALARS + channel * _PROJECTIONS
        qx = cutlass.Float32(0.0)
        qy = cutlass.Float32(0.0)
        qz = cutlass.Float32(0.0)
        if row < rows and lane < _PROJECTIONS:
            qx = cutlass.Float32(2.0) * projected[y_row + lane] * grad_output[h_vector + lane]
            qy = (
                cutlass.Float32(2.0)
                * projected[y_row + _PROJECTIONS + lane]
                * grad_output[h_vector + lane]
            )
            qz = (
                cutlass.Float32(2.0)
                * projected[y_row + 2 * _PROJECTIONS + lane]
                * grad_output[h_vector + lane]
            )

        accum_x = cutlass.Float32(0.0)
        accum_y = cutlass.Float32(0.0)
        accum_z = cutlass.Float32(0.0)
        p_row = channel * (_SCALARS * _PROJECTIONS) + lane * _PROJECTIONS
        for vector in cutlass.range_constexpr(_PROJECTIONS):
            # shuffle_sync uses idx semantics by default; every warp lane reaches all 12 shuffles.
            source_lane = group_base + vector
            seed_x = cute.arch.shuffle_sync(
                qx, offset=source_lane, mask=-1, mask_and_clamp=_WARP_SIZE - 1
            )
            seed_y = cute.arch.shuffle_sync(
                qy, offset=source_lane, mask=-1, mask_and_clamp=_WARP_SIZE - 1
            )
            seed_z = cute.arch.shuffle_sync(
                qz, offset=source_lane, mask=-1, mask_and_clamp=_WARP_SIZE - 1
            )
            accum_x += seed_x * projection[p_row + vector]
            accum_y += seed_y * projection[p_row + vector]
            accum_z += seed_z * projection[p_row + vector]

        if row < rows:
            h_scalar = grad_output[h_row + channel * _SCALARS + lane]
            moment_row = (row * channels + channel) * _SCALARS * _COMPONENTS
            output_index = moment_row + lane * _COMPONENTS
            grad_moments[output_index] = h_scalar
            grad_moments[output_index + 1] = accum_x
            grad_moments[output_index + 2] = accum_y
            grad_moments[output_index + 3] = accum_z


@cute.jit
def _projected_vjp_launcher(
    rows: cutlass.Integer,
    projected: cute.Tensor,
    projection: cute.Tensor,
    grad_output: cute.Tensor,
    grad_moments: cute.Tensor,
    channels: cutlass.Constexpr[int],
    grad_output_row_stride: cutlass.Int32,
    schedule: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    count = rows * channels * _SCALARS
    grid_x = cutlass.Int32(cute.ceil_div(count, threads))
    _projected_vjp_kernel(
        projected,
        projection,
        grad_output,
        grad_moments,
        rows,
        channels,
        grad_output_row_stride,
        schedule,
        threads,
    ).launch(
        grid=(grid_x, 1, 1),
        block=(threads, 1, 1),
        stream=stream,
    )


def _compile_projected_vjp(
    channels: int,
    schedule: str,
    threads: int,
    capability: tuple[int, int],
    offset_type: type[cutlass.Integer] = cutlass.Int32,
) -> Callable[..., None]:
    return _compile_for_key((channels, schedule, threads, capability, offset_type))


@cached_kernel(_COMPILED, _LOCK)
def _compile_for_key(key: _ProjectionKernelKey) -> Callable[..., None]:
    channels, schedule, threads, capability, offset_type = key
    schedule_id = {
        "serial_p": _PROJECTED_VJP_SERIAL_P,
        "lane_p": _PROJECTED_VJP_LANE_P,
    }[schedule]
    return cute.compile(
        _projected_vjp_launcher,
        offset_type(0),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32, channels * _SCALARS * _PROJECTIONS),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32),
        channels,
        cutlass.Int32(0),
        schedule_id,
        threads,
        cute.runtime.make_fake_stream(),
        options=f"--enable-tvm-ffi --gpu-arch sm_{capability[0]}{capability[1]}",
    )


def launch_projected_vjp(
    projected: torch.Tensor,
    projection: torch.Tensor,
    grad_output_storage: torch.Tensor,
    grad_moments: torch.Tensor,
    *,
    channels: int,
    grad_output_row_stride: int,
    schedule: str,
    threads: int,
) -> None:
    """Launch the projection adjoint on a cotangent prepared by the caller."""
    rows = grad_moments.shape[0]
    wide = max(grad_moments.numel(), grad_output_storage.numel()) > _INT32_MAX
    compiled = _compile_projected_vjp(
        channels,
        schedule,
        threads,
        torch.cuda.get_device_capability(projected.device),
        cutlass.Int64 if wide else cutlass.Int32,
    )
    compiled(
        rows,
        projected.view(-1),
        projection.view(-1),
        grad_output_storage.view(-1),
        grad_moments.view(-1),
        grad_output_row_stride,
        current_stream(),
    )
