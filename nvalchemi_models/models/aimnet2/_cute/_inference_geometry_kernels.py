# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distance and direction adjoints for the first AIMNet2 interaction."""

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
_COMPONENTS = 4
_GeometryKernelKey = tuple[int, int, tuple[int, int], type[cutlass.Integer]]
_SINGLE_RADIAL_PULLBACK_COMPILED: dict[_GeometryKernelKey, Callable[..., None]] = {}
_LOCK = Lock()


@cute.kernel
def _single_radial_pullback_edge_kernel(
    features: cute.Tensor,
    grad_moments: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_distances: cute.Tensor,
    grad_unit_vectors: cute.Tensor,
    rows: cutlass.Integer,
    capacity: cutlass.Constexpr[int],
    block_size: cutlass.Constexpr[int],
):
    """Fuse one C16 basis VJP and radial pullback per edge subgroup."""
    offset_type = type(rows)
    thread = cute.arch.thread_idx()[0]
    lane = thread % 32
    radial = lane % _RADIALS
    edge_group = thread // _RADIALS
    edge = offset_type(cute.arch.block_idx()[0]) * (block_size // _RADIALS) + edge_group
    in_bounds = edge < rows * capacity
    leader_lane = lane - radial

    neighbor = cutlass.Int32(-1)
    distance = cutlass.Float32(0.0)
    unit_x = cutlass.Float32(0.0)
    unit_y = cutlass.Float32(0.0)
    unit_z = cutlass.Float32(0.0)
    edge_width = cutlass.Float32(0.0)
    edge_cutoff = cutlass.Float32(0.0)
    if in_bounds and radial == 0:  # noqa: SIM102 - keep out-of-range tensor access guarded
        if valid[edge]:
            candidate = neighbors[edge]
            if candidate >= 0 and candidate < rows:
                neighbor = candidate
                distance = distances[edge]
                unit_x = unit_vectors[edge * 3]
                unit_y = unit_vectors[edge * 3 + 1]
                unit_z = unit_vectors[edge * 3 + 2]
                edge_width = width[0]
                edge_cutoff = cutoff[0]

    neighbor = cute.arch.shuffle_sync(neighbor, offset=leader_lane, mask=-1, mask_and_clamp=31)
    distance = cute.arch.shuffle_sync(distance, offset=leader_lane, mask=-1, mask_and_clamp=31)
    unit_x = cute.arch.shuffle_sync(unit_x, offset=leader_lane, mask=-1, mask_and_clamp=31)
    unit_y = cute.arch.shuffle_sync(unit_y, offset=leader_lane, mask=-1, mask_and_clamp=31)
    unit_z = cute.arch.shuffle_sync(unit_z, offset=leader_lane, mask=-1, mask_and_clamp=31)
    edge_width = cute.arch.shuffle_sync(edge_width, offset=leader_lane, mask=-1, mask_and_clamp=31)
    edge_cutoff = cute.arch.shuffle_sync(
        edge_cutoff, offset=leader_lane, mask=-1, mask_and_clamp=31
    )

    edge_active = in_bounds and neighbor >= 0 and distance < edge_cutoff
    envelope = cutlass.Float32(0.0)
    envelope_prime = cutlass.Float32(0.0)
    if edge_active and radial == 0:
        theta = cutlass.Float32(math.pi) * distance / edge_cutoff
        envelope = cutlass.Float32(0.5) * (cmath.cos(theta) + cutlass.Float32(1.0))
        envelope_prime = (
            -cutlass.Float32(0.5) * cutlass.Float32(math.pi) * cmath.sin(theta) / edge_cutoff
        )
    envelope = cute.arch.shuffle_sync(envelope, offset=leader_lane, mask=-1, mask_and_clamp=31)
    envelope_prime = cute.arch.shuffle_sync(
        envelope_prime, offset=leader_lane, mask=-1, mask_and_clamp=31
    )

    grad_distance = cutlass.Float32(0.0)
    grad_x = cutlass.Float32(0.0)
    grad_y = cutlass.Float32(0.0)
    grad_z = cutlass.Float32(0.0)
    if edge_active:
        for channel in cutlass.range_constexpr(16):
            feature = features[offset_type(neighbor) * 256 + channel * _RADIALS + radial]
            grad_base = (edge // capacity * 16 + channel) * 64 + radial * _COMPONENTS
            basis_0 = grad_moments[grad_base]
            basis_x = grad_moments[grad_base + 1]
            basis_y = grad_moments[grad_base + 2]
            basis_z = grad_moments[grad_base + 3]
            grad_distance += feature * basis_0
            grad_x += feature * basis_x
            grad_y += feature * basis_y
            grad_z += feature * basis_z

        delta = distance - centers[radial]
        gaussian = cmath.exp(-edge_width * delta * delta)
        basis_value = gaussian * envelope
        basis_first = gaussian * (
            -cutlass.Float32(2.0) * edge_width * delta * envelope + envelope_prime
        )
        grad_distance = basis_first * (
            grad_distance + unit_x * grad_x + unit_y * grad_y + unit_z * grad_z
        )
        grad_x *= basis_value
        grad_y *= basis_value
        grad_z *= basis_value

    for offset in (8, 4, 2, 1):
        grad_distance += cute.arch.shuffle_sync_bfly(
            grad_distance, offset=offset, mask=-1, mask_and_clamp=31
        )
        grad_x += cute.arch.shuffle_sync_bfly(grad_x, offset=offset, mask=-1, mask_and_clamp=31)
        grad_y += cute.arch.shuffle_sync_bfly(grad_y, offset=offset, mask=-1, mask_and_clamp=31)
        grad_z += cute.arch.shuffle_sync_bfly(grad_z, offset=offset, mask=-1, mask_and_clamp=31)

    if in_bounds and radial == 0:
        grad_distances[edge] = grad_distance
        grad_unit_vectors[edge * 3] = grad_x
        grad_unit_vectors[edge * 3 + 1] = grad_y
        grad_unit_vectors[edge * 3 + 2] = grad_z


@cute.jit
def _single_radial_pullback_edge_launcher(
    rows: cutlass.Integer,
    features: cute.Tensor,
    grad_moments: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_distances: cute.Tensor,
    grad_unit_vectors: cute.Tensor,
    capacity: cutlass.Constexpr[int],
    block_size: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    _single_radial_pullback_edge_kernel(
        features,
        grad_moments,
        neighbors,
        distances,
        unit_vectors,
        valid,
        centers,
        width,
        cutoff,
        grad_distances,
        grad_unit_vectors,
        rows,
        capacity,
        block_size,
    ).launch(
        grid=(cutlass.Int32(cute.ceil_div(rows * capacity, block_size // _RADIALS)), 1, 1),
        block=(block_size, 1, 1),
        stream=stream,
    )


def _compile_single_radial_pullback(
    capacity: int,
    block_size: int,
    capability: tuple[int, int],
    offset_type: type[cutlass.Integer] = cutlass.Int32,
) -> Callable[..., None]:
    return _compile_for_key((capacity, block_size, capability, offset_type))


@cached_kernel(_SINGLE_RADIAL_PULLBACK_COMPILED, _LOCK)
def _compile_for_key(key: _GeometryKernelKey) -> Callable[..., None]:
    capacity, block_size, capability, offset_type = key
    edge_count = cute.sym_int64()
    direction_elements = cute.sym_int64()
    return cute.compile(
        _single_radial_pullback_edge_launcher,
        offset_type(0),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Int32, edge_count),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32, direction_elements),
        fake_flat_tensor(cutlass.Boolean, edge_count),
        fake_flat_tensor(cutlass.Float32, _RADIALS),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32, direction_elements),
        capacity,
        block_size,
        cute.runtime.make_fake_stream(),
        options=f"--enable-tvm-ffi --gpu-arch sm_{capability[0]}{capability[1]}",
    )


def launch_single_radial_pullback(
    features: torch.Tensor,
    grad_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    unit_vectors: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    grad_distances: torch.Tensor,
    grad_unit_vectors: torch.Tensor,
    *,
    block_size: int,
) -> None:
    """Write distance and direction gradients for the first environment."""
    rows, capacity = neighbors.shape
    capability = torch.cuda.get_device_capability(features.device)
    _compile_single_radial_pullback(
        capacity, block_size, capability, select_offset_type(rows, capacity)
    )(
        rows,
        features.view(-1),
        grad_moments.view(-1),
        neighbors.view(-1),
        distances.view(-1),
        unit_vectors.view(-1),
        valid.view(-1),
        centers.view(-1),
        width.view(-1),
        cutoff.view(-1),
        grad_distances.view(-1),
        grad_unit_vectors.view(-1),
        current_stream(),
    )
