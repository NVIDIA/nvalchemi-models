# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe adjoints for paired atomic and charge environments."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import cute
from cutlass.torch import current_stream

from nvalchemi_models._kernels.fastf32.runtime import cached_kernel

from ._compile import fake_flat_tensor, select_offset_type
from ._inference_radial_basis import _basis_terms

_RADIALS = 16
_COMPONENTS = 4
_LANES_PER_EDGE = 16
_PairedKernelKey = tuple[int, int, int, tuple[int, int], type[cutlass.Integer]]
_COMPILED: dict[_PairedKernelKey, Callable[..., None]] = {}
_LOCK = Lock()


@cute.kernel
def _paired_projected_first_kernel(
    atomic_features: cute.Tensor,
    atomic_grad_output: cute.Tensor,
    charge_features: cute.Tensor,
    charge_grad_output: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_charge: cute.Tensor,
    grad_distances: cute.Tensor,
    grad_unit_vectors: cute.Tensor,
    rows: cutlass.Integer,
    capacity: cutlass.Constexpr[int],
    edges_per_cta: cutlass.Constexpr[int],
    charge_channels: cutlass.Constexpr[int],
):
    offset_type = type(rows)
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid % _LANES_PER_EDGE
    edge = offset_type(bid) * edges_per_cta + tid // _LANES_PER_EDGE
    edge_count = rows * capacity
    row = edge // capacity

    neighbor = cutlass.Int32(rows)
    charge_partial_0 = cutlass.Float32(0.0)
    charge_partial_1 = cutlass.Float32(0.0)
    distance_partial = cutlass.Float32(0.0)
    unit_x_partial = cutlass.Float32(0.0)
    unit_y_partial = cutlass.Float32(0.0)
    unit_z_partial = cutlass.Float32(0.0)

    if edge < edge_count:
        neighbor = neighbors[edge]
        if valid[edge] and neighbor >= 0 and neighbor < rows:
            distance = distances[edge]
            cutoff_value = cutoff[0]
            if distance < cutoff_value:
                unit_x = unit_vectors[edge * 3]
                unit_y = unit_vectors[edge * 3 + 1]
                unit_z = unit_vectors[edge * 3 + 2]

                atomic_a0 = cutlass.Float32(0.0)
                atomic_ax = cutlass.Float32(0.0)
                atomic_ay = cutlass.Float32(0.0)
                atomic_az = cutlass.Float32(0.0)
                for channel in cutlass.range_constexpr(16):
                    feature_index = (offset_type(neighbor) * 16 + channel) * _RADIALS + lane
                    moment_index = (row * 16 + channel) * _RADIALS + lane
                    feature = atomic_features[feature_index]
                    grad_index = moment_index * _COMPONENTS
                    atomic_a0 += feature * atomic_grad_output[grad_index]
                    atomic_ax += feature * atomic_grad_output[grad_index + 1]
                    atomic_ay += feature * atomic_grad_output[grad_index + 2]
                    atomic_az += feature * atomic_grad_output[grad_index + 3]

                value, first = _basis_terms(distance, centers[lane], width[0], cutoff_value)
                a0 = atomic_a0
                ax = atomic_ax
                ay = atomic_ay
                az = atomic_az
                for channel in cutlass.range_constexpr(charge_channels):
                    charge_value = charge_features[
                        offset_type(neighbor) * charge_channels + channel
                    ]
                    charge_index = ((row * charge_channels + channel) * _RADIALS + lane) * 4
                    g0 = charge_grad_output[charge_index]
                    gx = charge_grad_output[charge_index + 1]
                    gy = charge_grad_output[charge_index + 2]
                    gz = charge_grad_output[charge_index + 3]
                    a0 += charge_value * g0
                    ax += charge_value * gx
                    ay += charge_value * gy
                    az += charge_value * gz
                    charge_partial = g0 * value
                    charge_partial += gx * (value * unit_x)
                    charge_partial += gy * (value * unit_y)
                    charge_partial += gz * (value * unit_z)
                    if cutlass.const_expr(channel == 0):
                        charge_partial_0 = charge_partial
                    else:
                        charge_partial_1 = charge_partial

                distance_partial = first * (a0 + unit_x * ax + unit_y * ay + unit_z * az)
                unit_x_partial = value * ax
                unit_y_partial = value * ay
                unit_z_partial = value * az

    distance_sum = cute.arch.warp_reduction_sum(distance_partial, threads_in_group=_LANES_PER_EDGE)
    unit_x_sum = cute.arch.warp_reduction_sum(unit_x_partial, threads_in_group=_LANES_PER_EDGE)
    unit_y_sum = cute.arch.warp_reduction_sum(unit_y_partial, threads_in_group=_LANES_PER_EDGE)
    unit_z_sum = cute.arch.warp_reduction_sum(unit_z_partial, threads_in_group=_LANES_PER_EDGE)

    charge_sum_0 = cute.arch.warp_reduction_sum(charge_partial_0, threads_in_group=_LANES_PER_EDGE)
    charge_sum_1 = cutlass.Float32(0.0)
    if cutlass.const_expr(charge_channels == 2):
        charge_sum_1 = cute.arch.warp_reduction_sum(
            charge_partial_1, threads_in_group=_LANES_PER_EDGE
        )
    if lane == 0 and edge < edge_count and neighbor >= 0 and neighbor < rows:
        cute.arch.atomic_add(
            grad_charge.iterator + offset_type(neighbor) * charge_channels,
            charge_sum_0,
            sem="relaxed",
            scope="gpu",
        )
        if cutlass.const_expr(charge_channels == 2):
            cute.arch.atomic_add(
                grad_charge.iterator + offset_type(neighbor) * charge_channels + 1,
                charge_sum_1,
                sem="relaxed",
                scope="gpu",
            )

    if lane == 0 and edge < edge_count:
        grad_distances[edge] = distance_sum
        grad_unit_vectors[edge * 3] = unit_x_sum
        grad_unit_vectors[edge * 3 + 1] = unit_y_sum
        grad_unit_vectors[edge * 3 + 2] = unit_z_sum


@cute.jit
def _paired_projected_first_launcher(
    rows: cutlass.Integer,
    features: cute.Tensor,
    atomic_grad: cute.Tensor,
    charge: cute.Tensor,
    charge_grad: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    directions: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_charge: cute.Tensor,
    grad_distances: cute.Tensor,
    grad_directions: cute.Tensor,
    capacity: cutlass.Constexpr[int],
    edges_per_cta: cutlass.Constexpr[int],
    charge_channels: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    _paired_projected_first_kernel(
        features,
        atomic_grad,
        charge,
        charge_grad,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        grad_charge,
        grad_distances,
        grad_directions,
        rows,
        capacity,
        edges_per_cta,
        charge_channels,
    ).launch(
        grid=(cutlass.Int32(cute.ceil_div(rows * capacity, edges_per_cta)), 1, 1),
        block=(16 * edges_per_cta, 1, 1),
        stream=stream,
    )


def compile_first(
    capacity: int,
    charge_channels: int,
    edges_per_cta: int,
    capability: tuple[int, int],
    offset_type: type[cutlass.Integer] = cutlass.Int32,
) -> Callable[..., None]:
    """Compile the charge and geometry adjoint for an explicit architecture."""
    if charge_channels not in (1, 2) or edges_per_cta not in (8, 16):
        raise ValueError("paired adjoint requires 1 or 2 charge channels and 8 or 16 edges per CTA")
    key = (capacity, charge_channels, edges_per_cta, tuple(capability), offset_type)
    return _compile_first_for_key(key)


@cached_kernel(_COMPILED, _LOCK)
def _compile_first_for_key(key: _PairedKernelKey) -> Callable[..., None]:
    capacity, charge_channels, edges_per_cta, capability, offset_type = key
    feature_elements = cute.sym_int64()
    charge_elements = cute.sym_int64()
    edge_count = cute.sym_int64()
    direction_elements = cute.sym_int64()
    return cute.compile(
        _paired_projected_first_launcher,
        offset_type(0),
        fake_flat_tensor(cutlass.Float32, feature_elements),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32, charge_elements),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Int32, edge_count),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32, direction_elements),
        fake_flat_tensor(cutlass.Boolean, edge_count),
        fake_flat_tensor(cutlass.Float32, _RADIALS),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, charge_elements),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32, direction_elements),
        capacity,
        edges_per_cta,
        charge_channels,
        cute.runtime.make_fake_stream(),
        options=f"--enable-tvm-ffi --gpu-arch sm_{capability[0]}{capability[1]}",
    )


def launch_first(
    features: torch.Tensor,
    atomic_grad: torch.Tensor,
    charge: torch.Tensor,
    charge_grad: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    grad_charge: torch.Tensor,
    grad_distances: torch.Tensor,
    grad_directions: torch.Tensor,
    *,
    edges_per_cta: int,
) -> None:
    """Write geometry gradients and accumulate charge gradients.

    The caller supplies contiguous CUDA tensors and zeroes ``grad_charge``
    before each launch. Neighbor indices are int32, the validity mask is
    bool, and the remaining operands are float32.
    """
    rows, capacity = neighbors.shape
    compiled = compile_first(
        capacity,
        charge.shape[1],
        edges_per_cta,
        torch.cuda.get_device_capability(features.device),
        select_offset_type(rows, capacity),
    )
    compiled(
        rows,
        *(
            value.view(-1)
            for value in (
                features,
                atomic_grad,
                charge,
                charge_grad,
                neighbors,
                distances,
                directions,
                valid,
                centers,
                width,
                cutoff,
                grad_charge,
                grad_distances,
                grad_directions,
            )
        ),
        current_stream(),
    )


_COMPILED_REUSE: dict[_PairedKernelKey, Callable[..., None]] = {}
_REUSE_LOCK = Lock()


@cute.kernel
def _paired_projected_feature_first_kernel(
    atomic_features: cute.Tensor,
    atomic_grad_output: cute.Tensor,
    charge_features: cute.Tensor,
    charge_grad_output: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_features: cute.Tensor,
    grad_charge: cute.Tensor,
    grad_distances: cute.Tensor,
    grad_unit_vectors: cute.Tensor,
    rows: cutlass.Integer,
    capacity: cutlass.Constexpr[int],
    edges_per_cta: cutlass.Constexpr[int],
    charge_channels: cutlass.Constexpr[int],
):
    offset_type = type(rows)
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid % _LANES_PER_EDGE
    edge = offset_type(bid) * edges_per_cta + tid // _LANES_PER_EDGE
    edge_count = rows * capacity
    row = edge // capacity

    neighbor = cutlass.Int32(rows)
    charge_partial_0 = cutlass.Float32(0.0)
    charge_partial_1 = cutlass.Float32(0.0)
    distance_partial = cutlass.Float32(0.0)
    unit_x_partial = cutlass.Float32(0.0)
    unit_y_partial = cutlass.Float32(0.0)
    unit_z_partial = cutlass.Float32(0.0)

    if edge < edge_count:
        neighbor = neighbors[edge]
        if valid[edge] and neighbor >= 0 and neighbor < rows:
            distance = distances[edge]
            cutoff_value = cutoff[0]
            if distance < cutoff_value:
                unit_x = unit_vectors[edge * 3]
                unit_y = unit_vectors[edge * 3 + 1]
                unit_z = unit_vectors[edge * 3 + 2]

                value, first = _basis_terms(distance, centers[lane], width[0], cutoff_value)
                basis_x = value * unit_x
                basis_y = value * unit_y
                basis_z = value * unit_z

                atomic_a0 = cutlass.Float32(0.0)
                atomic_ax = cutlass.Float32(0.0)
                atomic_ay = cutlass.Float32(0.0)
                atomic_az = cutlass.Float32(0.0)
                for channel in cutlass.range_constexpr(16):
                    feature_index = (offset_type(neighbor) * 16 + channel) * _RADIALS + lane
                    moment_index = (row * 16 + channel) * _RADIALS + lane
                    feature = atomic_features[feature_index]
                    grad_index = moment_index * _COMPONENTS
                    g0 = atomic_grad_output[grad_index]
                    gx = atomic_grad_output[grad_index + 1]
                    gy = atomic_grad_output[grad_index + 2]
                    gz = atomic_grad_output[grad_index + 3]
                    atomic_a0 += feature * g0
                    atomic_ax += feature * gx
                    atomic_ay += feature * gy
                    atomic_az += feature * gz
                    contribution = g0 * value + gx * basis_x + gy * basis_y + gz * basis_z
                    cute.arch.atomic_add(
                        grad_features.iterator + feature_index,
                        contribution,
                        sem="relaxed",
                        scope="gpu",
                    )

                a0 = atomic_a0
                ax = atomic_ax
                ay = atomic_ay
                az = atomic_az
                for channel in cutlass.range_constexpr(charge_channels):
                    charge_value = charge_features[
                        offset_type(neighbor) * charge_channels + channel
                    ]
                    charge_index = ((row * charge_channels + channel) * _RADIALS + lane) * 4
                    g0 = charge_grad_output[charge_index]
                    gx = charge_grad_output[charge_index + 1]
                    gy = charge_grad_output[charge_index + 2]
                    gz = charge_grad_output[charge_index + 3]
                    a0 += charge_value * g0
                    ax += charge_value * gx
                    ay += charge_value * gy
                    az += charge_value * gz
                    charge_partial = g0 * value
                    charge_partial += gx * (value * unit_x)
                    charge_partial += gy * (value * unit_y)
                    charge_partial += gz * (value * unit_z)
                    if cutlass.const_expr(channel == 0):
                        charge_partial_0 = charge_partial
                    else:
                        charge_partial_1 = charge_partial

                distance_partial = first * (a0 + unit_x * ax + unit_y * ay + unit_z * az)
                unit_x_partial = value * ax
                unit_y_partial = value * ay
                unit_z_partial = value * az

    distance_sum = cute.arch.warp_reduction_sum(distance_partial, threads_in_group=_LANES_PER_EDGE)
    unit_x_sum = cute.arch.warp_reduction_sum(unit_x_partial, threads_in_group=_LANES_PER_EDGE)
    unit_y_sum = cute.arch.warp_reduction_sum(unit_y_partial, threads_in_group=_LANES_PER_EDGE)
    unit_z_sum = cute.arch.warp_reduction_sum(unit_z_partial, threads_in_group=_LANES_PER_EDGE)

    charge_sum_0 = cute.arch.warp_reduction_sum(charge_partial_0, threads_in_group=_LANES_PER_EDGE)
    charge_sum_1 = cutlass.Float32(0.0)
    if cutlass.const_expr(charge_channels == 2):
        charge_sum_1 = cute.arch.warp_reduction_sum(
            charge_partial_1, threads_in_group=_LANES_PER_EDGE
        )
    if lane == 0 and edge < edge_count and neighbor >= 0 and neighbor < rows:
        cute.arch.atomic_add(
            grad_charge.iterator + offset_type(neighbor) * charge_channels,
            charge_sum_0,
            sem="relaxed",
            scope="gpu",
        )
        if cutlass.const_expr(charge_channels == 2):
            cute.arch.atomic_add(
                grad_charge.iterator + offset_type(neighbor) * charge_channels + 1,
                charge_sum_1,
                sem="relaxed",
                scope="gpu",
            )

    if lane == 0 and edge < edge_count:
        grad_distances[edge] = distance_sum
        grad_unit_vectors[edge * 3] = unit_x_sum
        grad_unit_vectors[edge * 3 + 1] = unit_y_sum
        grad_unit_vectors[edge * 3 + 2] = unit_z_sum


@cute.jit
def _paired_projected_feature_first_launcher(
    rows: cutlass.Integer,
    features: cute.Tensor,
    atomic_grad: cute.Tensor,
    charge: cute.Tensor,
    charge_grad: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    directions: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_features: cute.Tensor,
    grad_charge: cute.Tensor,
    grad_distances: cute.Tensor,
    grad_directions: cute.Tensor,
    capacity: cutlass.Constexpr[int],
    edges_per_cta: cutlass.Constexpr[int],
    charge_channels: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    _paired_projected_feature_first_kernel(
        features,
        atomic_grad,
        charge,
        charge_grad,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        grad_features,
        grad_charge,
        grad_distances,
        grad_directions,
        rows,
        capacity,
        edges_per_cta,
        charge_channels,
    ).launch(
        grid=(cutlass.Int32(cute.ceil_div(rows * capacity, edges_per_cta)), 1, 1),
        block=(16 * edges_per_cta, 1, 1),
        stream=stream,
    )


def compile_first_with_features(
    capacity: int,
    charge_channels: int,
    edges_per_cta: int,
    capability: tuple[int, int],
    offset_type: type[cutlass.Integer] = cutlass.Int32,
) -> Callable[..., None]:
    """Compile the combined feature, charge, and geometry adjoint."""
    if charge_channels not in (1, 2) or edges_per_cta not in (4, 8, 16):
        raise ValueError(
            "fused paired adjoint requires 1 or 2 charge channels and 4, 8, or 16 edges per CTA"
        )
    key = (capacity, charge_channels, edges_per_cta, tuple(capability), offset_type)
    return _compile_first_with_features_for_key(key)


@cached_kernel(_COMPILED_REUSE, _REUSE_LOCK)
def _compile_first_with_features_for_key(key: _PairedKernelKey) -> Callable[..., None]:
    capacity, charge_channels, edges_per_cta, capability, offset_type = key
    feature_elements = cute.sym_int64()
    charge_elements = cute.sym_int64()
    edge_count = cute.sym_int64()
    direction_elements = cute.sym_int64()
    return cute.compile(
        _paired_projected_feature_first_launcher,
        offset_type(0),
        fake_flat_tensor(cutlass.Float32, feature_elements),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32, charge_elements),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Int32, edge_count),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32, direction_elements),
        fake_flat_tensor(cutlass.Boolean, edge_count),
        fake_flat_tensor(cutlass.Float32, _RADIALS),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, feature_elements),
        fake_flat_tensor(cutlass.Float32, charge_elements),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32, direction_elements),
        capacity,
        edges_per_cta,
        charge_channels,
        cute.runtime.make_fake_stream(),
        options=f"--enable-tvm-ffi --gpu-arch sm_{capability[0]}{capability[1]}",
    )


def launch_first_with_features(
    features: torch.Tensor,
    atomic_grad: torch.Tensor,
    charge: torch.Tensor,
    charge_grad: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    grad_features: torch.Tensor,
    grad_charge: torch.Tensor,
    grad_distances: torch.Tensor,
    grad_directions: torch.Tensor,
    *,
    edges_per_cta: int,
) -> None:
    """Write geometry gradients and accumulate feature and charge gradients.

    The caller supplies contiguous CUDA tensors and zeroes ``grad_features``
    and ``grad_charge``
    before each launch. Neighbor indices are int32, the validity mask is
    bool, and the remaining operands are float32.
    """
    rows, capacity = neighbors.shape
    compiled = compile_first_with_features(
        capacity,
        charge.shape[1],
        edges_per_cta,
        torch.cuda.get_device_capability(features.device),
        select_offset_type(rows, capacity),
    )
    compiled(
        rows,
        *(
            value.view(-1)
            for value in (
                features,
                atomic_grad,
                charge,
                charge_grad,
                neighbors,
                distances,
                directions,
                valid,
                centers,
                width,
                cutoff,
                grad_features,
                grad_charge,
                grad_distances,
                grad_directions,
            )
        ),
        current_stream(),
    )
