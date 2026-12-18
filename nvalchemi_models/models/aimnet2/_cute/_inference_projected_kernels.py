# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe producer for the projected atomic environment and charge moments."""

from __future__ import annotations

import math
from collections.abc import Callable
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute.math as cmath
import torch
from cutlass import cute
from cutlass.torch import current_stream

from nvalchemi_models._kernels.fastf32.runtime import cached_kernel

from ._compile import fake_flat_tensor, select_offset_type

_RADIALS = 16
_PROJECTED_COMPONENTS = 12
_PROJECTED_EPILOGUE_SHARED_FLOATS = 16 * 3 * 16
_ProjectedKernelKey = tuple[int, tuple[int, int], bool, int, int, int, type[cutlass.Integer]]
_COMPILED: dict[_ProjectedKernelKey, Callable[..., None]] = {}
_LOCK = Lock()


@cute.kernel
def _counted_projected_kernel(
    features: cute.Tensor,
    charge: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    num_neighbors: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    projection: cute.Tensor,
    environment: cute.Tensor,
    projected: cute.Tensor,
    charge_moments: cute.Tensor,
    rows: cutlass.Integer,
    capacity: cutlass.Constexpr[int],
    trusted_counts: cutlass.Constexpr[bool],
    consumer_unroll: cutlass.Constexpr[int],
    charge_channels: cutlass.Constexpr[int],
    radial_pitch: cutlass.Constexpr[int],
):
    """Stage one row's radial basis, then compute its 16-channel moments."""
    offset_type = type(rows)
    thread = cute.arch.thread_idx()[0]
    row = offset_type(cute.arch.block_idx()[0])

    shared_float_count = capacity * (radial_pitch + 3)
    shared_float_ptr = cute.arch.alloc_smem(cutlass.Float32, shared_float_count, alignment=16)
    shared_neighbor_ptr = cute.arch.alloc_smem(cutlass.Int32, capacity, alignment=16)
    shared_floats = cute.make_tensor(
        shared_float_ptr,
        cute.make_layout((shared_float_count,), stride=(1,)),
    )
    shared_neighbors = cute.make_tensor(
        shared_neighbor_ptr,
        cute.make_layout((capacity,), stride=(1,)),
    )

    limit = cutlass.Int32(capacity)
    if cutlass.const_expr(trusted_counts):
        # Diagnostics may be disabled. The consumer can only access slots
        # initialized by this producer, even for a malformed input count.
        count = num_neighbors[row]
        if count < 0:
            limit = cutlass.Int32(0)
        elif count < capacity:
            limit = count

    # In the uncounted route a row sentinel marks the start of the suffix.
    # Other invalid IDs inside the prefix use the inactive (skip) marker.
    staging_active = cutlass.Boolean(True)
    slot = cutlass.Int32(thread)
    while slot < limit and staging_active:
        edge = row * capacity + slot
        neighbor = neighbors[edge]
        if cutlass.const_expr(not trusted_counts):
            staging_active = neighbor != rows
        candidate = cutlass.Int32(-2)
        distance = cutlass.Float32(0.0)
        unit_x = cutlass.Float32(0.0)
        unit_y = cutlass.Float32(0.0)
        unit_z = cutlass.Float32(0.0)
        if staging_active:
            candidate = cutlass.Int32(-1)
            if valid[edge]:
                candidate_cutoff = cutoff[0]
                candidate_distance = distances[edge]
                if candidate_distance < candidate_cutoff:
                    candidate = neighbor
                    distance = candidate_distance
                    unit_x = unit_vectors[edge * 3]
                    unit_y = unit_vectors[edge * 3 + 1]
                    unit_z = unit_vectors[edge * 3 + 2]

        shared_neighbors[slot] = candidate
        if candidate >= 0:
            meta_offset = capacity * radial_pitch + slot * 3
            shared_floats[meta_offset] = unit_x
            shared_floats[meta_offset + 1] = unit_y
            shared_floats[meta_offset + 2] = unit_z
            edge_width = width[0]
            edge_cutoff = cutoff[0]
            theta = cutlass.Float32(math.pi) * distance / edge_cutoff
            envelope = cutlass.Float32(0.5) * (cmath.cos(theta) + cutlass.Float32(1.0))
            for radial in cutlass.range_constexpr(_RADIALS):
                delta = distance - centers[radial]
                gaussian = cmath.exp(-edge_width * delta * delta)
                shared_floats[slot * radial_pitch + radial] = gaussian * envelope
        slot += 128

    cute.arch.sync_threads()

    warp = thread // 32
    lane = thread % 32
    radial = lane % _RADIALS
    channel_parity = lane // _RADIALS
    channel_0 = warp * 4 + channel_parity
    channel_1 = channel_0 + 2
    accumulator_00 = cutlass.Float32(0.0)
    accumulator_01 = cutlass.Float32(0.0)
    accumulator_02 = cutlass.Float32(0.0)
    accumulator_03 = cutlass.Float32(0.0)
    accumulator_10 = cutlass.Float32(0.0)
    accumulator_11 = cutlass.Float32(0.0)
    accumulator_12 = cutlass.Float32(0.0)
    accumulator_13 = cutlass.Float32(0.0)

    charge_channel = thread // _RADIALS
    charge_0 = cutlass.Float32(0.0)
    charge_x = cutlass.Float32(0.0)
    charge_y = cutlass.Float32(0.0)
    charge_z = cutlass.Float32(0.0)

    active = cutlass.Boolean(True)
    slot = cutlass.Int32(0)
    while slot < limit and active:
        for _item in cutlass.range_constexpr(consumer_unroll):
            if slot < limit and active:
                neighbor = shared_neighbors[slot]
                if cutlass.const_expr(not trusted_counts):
                    active = neighbor != -2
                if neighbor >= 0:
                    radial_value = shared_floats[slot * radial_pitch + radial]
                    meta_offset = capacity * radial_pitch + slot * 3
                    unit_x = shared_floats[meta_offset]
                    unit_y = shared_floats[meta_offset + 1]
                    unit_z = shared_floats[meta_offset + 2]
                    feature_0 = features[
                        offset_type(neighbor) * 256 + channel_0 * _RADIALS + radial
                    ]
                    feature_1 = features[
                        offset_type(neighbor) * 256 + channel_1 * _RADIALS + radial
                    ]
                    basis_x = radial_value * unit_x
                    basis_y = radial_value * unit_y
                    basis_z = radial_value * unit_z
                    accumulator_00 += feature_0 * radial_value
                    accumulator_01 += feature_0 * basis_x
                    accumulator_02 += feature_0 * basis_y
                    accumulator_03 += feature_0 * basis_z
                    accumulator_10 += feature_1 * radial_value
                    accumulator_11 += feature_1 * basis_x
                    accumulator_12 += feature_1 * basis_y
                    accumulator_13 += feature_1 * basis_z
                    if cutlass.const_expr(charge_channels > 0):  # noqa: SIM102 - DSL static outer branch
                        if thread < charge_channels * _RADIALS:
                            charge_value = charge[
                                offset_type(neighbor) * charge_channels + charge_channel
                            ]
                            charge_0 += charge_value * radial_value
                            charge_x += charge_value * basis_x
                            charge_y += charge_value * basis_y
                            charge_z += charge_value * basis_z
                slot += 1

    if cutlass.const_expr(charge_channels > 0):  # noqa: SIM102 - DSL static outer branch
        if thread < charge_channels * _RADIALS:
            charge_output = ((row * charge_channels + charge_channel) * _RADIALS + radial) * 4
            charge_moments[charge_output] = charge_0
            charge_moments[charge_output + 1] = charge_x
            charge_moments[charge_output + 2] = charge_y
            charge_moments[charge_output + 3] = charge_z

    scalar_0_index = row * 448 + channel_0 * _RADIALS + radial
    scalar_1_index = row * 448 + channel_1 * _RADIALS + radial
    environment[scalar_0_index] = accumulator_00
    environment[scalar_1_index] = accumulator_10

    vector_shared_ptr = cute.arch.alloc_smem(
        cutlass.Float32, _PROJECTED_EPILOGUE_SHARED_FLOATS, alignment=16
    )
    vector_shared = cute.make_tensor(
        vector_shared_ptr,
        cute.make_layout((_PROJECTED_EPILOGUE_SHARED_FLOATS,), stride=(1,)),
    )
    vector_shared[channel_0 * 48 + radial] = accumulator_01
    vector_shared[channel_0 * 48 + 16 + radial] = accumulator_02
    vector_shared[channel_0 * 48 + 32 + radial] = accumulator_03
    vector_shared[channel_1 * 48 + radial] = accumulator_11
    vector_shared[channel_1 * 48 + 16 + radial] = accumulator_12
    vector_shared[channel_1 * 48 + 32 + radial] = accumulator_13

    cute.arch.sync_threads()

    projection_component = radial
    if projection_component < _PROJECTED_COMPONENTS:
        projected_0_x = cutlass.Float32(0.0)
        projected_0_y = cutlass.Float32(0.0)
        projected_0_z = cutlass.Float32(0.0)
        projected_1_x = cutlass.Float32(0.0)
        projected_1_y = cutlass.Float32(0.0)
        projected_1_z = cutlass.Float32(0.0)
        for projection_radial in cutlass.range_constexpr(_RADIALS):
            projection_0_base = channel_0 * 192 + projection_radial * 12
            projection_1_base = channel_1 * 192 + projection_radial * 12
            projected_0_x += (
                vector_shared[channel_0 * 48 + projection_radial]
                * projection[projection_0_base + projection_component]
            )
            projected_0_y += (
                vector_shared[channel_0 * 48 + 16 + projection_radial]
                * projection[projection_0_base + projection_component]
            )
            projected_0_z += (
                vector_shared[channel_0 * 48 + 32 + projection_radial]
                * projection[projection_0_base + projection_component]
            )
            projected_1_x += (
                vector_shared[channel_1 * 48 + projection_radial]
                * projection[projection_1_base + projection_component]
            )
            projected_1_y += (
                vector_shared[channel_1 * 48 + 16 + projection_radial]
                * projection[projection_1_base + projection_component]
            )
            projected_1_z += (
                vector_shared[channel_1 * 48 + 32 + projection_radial]
                * projection[projection_1_base + projection_component]
            )

        projected_0_base = channel_0 * (rows * 36) + row * 36 + projection_component
        projected_1_base = channel_1 * (rows * 36) + row * 36 + projection_component
        projected[projected_0_base] = projected_0_x
        projected[projected_0_base + 12] = projected_0_y
        projected[projected_0_base + 24] = projected_0_z
        projected[projected_1_base] = projected_1_x
        projected[projected_1_base + 12] = projected_1_y
        projected[projected_1_base + 24] = projected_1_z
        norm_0 = (
            projected_0_x * projected_0_x
            + projected_0_y * projected_0_y
            + projected_0_z * projected_0_z
        )
        norm_1 = (
            projected_1_x * projected_1_x
            + projected_1_y * projected_1_y
            + projected_1_z * projected_1_z
        )
        environment[row * 448 + 256 + channel_0 * 12 + projection_component] = norm_0
        environment[row * 448 + 256 + channel_1 * 12 + projection_component] = norm_1


@cute.jit
def _counted_projected_launcher(
    rows: cutlass.Integer,
    features: cute.Tensor,
    charge: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    num_neighbors: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    projection: cute.Tensor,
    environment: cute.Tensor,
    projected: cute.Tensor,
    charge_moments: cute.Tensor,
    capacity: cutlass.Constexpr[int],
    trusted_counts: cutlass.Constexpr[bool],
    consumer_unroll: cutlass.Constexpr[int],
    charge_channels: cutlass.Constexpr[int],
    radial_pitch: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    _counted_projected_kernel(
        features,
        charge,
        neighbors,
        distances,
        unit_vectors,
        valid,
        num_neighbors,
        centers,
        width,
        cutoff,
        projection,
        environment,
        projected,
        charge_moments,
        rows,
        capacity,
        trusted_counts,
        consumer_unroll,
        charge_channels,
        radial_pitch,
    ).launch(grid=(cutlass.Int32(rows), 1, 1), block=(128, 1, 1), stream=stream)


def compile_kernel(
    capacity: int,
    capability: tuple[int, int],
    *,
    trusted_counts: bool,
    consumer_unroll: int,
    charge_channels: int = 0,
    radial_pitch: int = 16,
    offset_type: type[cutlass.Integer] = cutlass.Int32,
) -> Callable[..., None]:
    """Compile fake operands for an explicit architecture without using CUDA."""
    if type(radial_pitch) is not int or radial_pitch not in (16, 18):
        raise ValueError("radial_pitch must be 16 or 18")
    if type(trusted_counts) is not bool or consumer_unroll not in (1, 2):
        raise ValueError("expected boolean trusted_counts and consumer_unroll in (1, 2)")
    if charge_channels not in (0, 1, 2):
        raise ValueError("charge_channels must be 0, 1, or 2")
    key = (
        capacity,
        tuple(capability),
        trusted_counts,
        consumer_unroll,
        charge_channels,
        radial_pitch,
        offset_type,
    )
    return _compile_for_key(key)


@cached_kernel(_COMPILED, _LOCK)
def _compile_for_key(key: _ProjectedKernelKey) -> Callable[..., None]:
    (
        capacity,
        capability,
        trusted_counts,
        consumer_unroll,
        charge_channels,
        radial_pitch,
        offset_type,
    ) = key
    edge_count = cute.sym_int64()
    return cute.compile(
        _counted_projected_launcher,
        offset_type(0),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Int32, edge_count),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Boolean, edge_count),
        fake_flat_tensor(cutlass.Int32, cute.sym_int32()),
        fake_flat_tensor(cutlass.Float32, 16),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, 16 * 16 * 12),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32),
        capacity,
        trusted_counts,
        consumer_unroll,
        charge_channels,
        radial_pitch,
        cute.runtime.make_fake_stream(),
        options=f"--enable-tvm-ffi --gpu-arch sm_{capability[0]}{capability[1]}",
    )


def launch(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    unit_vectors: torch.Tensor,
    valid: torch.Tensor,
    num_neighbors: torch.Tensor | None,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    projection: torch.Tensor,
    environment: torch.Tensor,
    projected: torch.Tensor,
    *,
    trusted_counts: bool,
    consumer_unroll: int,
    charge: torch.Tensor | None = None,
    charge_moments: torch.Tensor | None = None,
    radial_pitch: int = 16,
) -> None:
    """Launch on the caller's PyTorch stream using caller-supplied geometry.

    Counted launches use ``num_neighbors`` to bound each row's prefix.
    Uncounted launches use the prepared neighbor sentinel to locate padding.
    """
    rows, capacity = neighbors.shape
    charge_channels = 0 if charge is None else charge.shape[1]
    compiled = compile_kernel(
        capacity,
        torch.cuda.get_device_capability(features.device),
        trusted_counts=trusted_counts,
        consumer_unroll=consumer_unroll,
        charge_channels=charge_channels,
        radial_pitch=radial_pitch,
        offset_type=select_offset_type(rows, capacity),
    )
    # Reuse existing int32 storage because the kernel skips count loads.
    counts = num_neighbors if trusted_counts else neighbors.view(-1)[:rows]
    # Disabled charge arguments are compile-time dead. Their row-sized FFI
    # views alias existing storage, just like the unused count argument.
    charge_flat = features.view(-1)[:rows] if charge is None else charge.view(-1)
    charge_output = (
        features.view(-1)[: rows * 64] if charge_moments is None else charge_moments.view(-1)
    )
    compiled(
        rows,
        features.view(-1),
        charge_flat,
        neighbors.view(-1),
        distances.view(-1),
        unit_vectors.view(-1),
        valid.view(-1),
        counts.view(-1),
        centers.view(-1),
        width.view(-1),
        cutoff.view(-1),
        projection.view(-1),
        environment.view(-1),
        projected.view(-1),
        charge_output,
        current_stream(),
    )
