# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic-feature adjoints that recompute the radial basis in shared memory."""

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
from ._dispatch import _FEATURE_ADJOINT_STAGE_SLOTS

_RADIALS = 16
_COMPONENTS = 4
_CHANNELS = 16
_WARP_SIZE = 32
_SHARED_CHANNEL_TILE = 2
_RADIAL_RECOMPUTE_BLOCK_SIZE = 256
_FeatureKernelKey = tuple[int, tuple[int, int], type[cutlass.Integer]]
_COMPILED: dict[_FeatureKernelKey, Callable[..., None]] = {}
_LOCK = Lock()


@cute.kernel
def _radial_recompute_outgoing_feature_vjp_kernel(
    grad_output: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_features: cute.Tensor,
    rows: cutlass.Integer,
    capacity: cutlass.Constexpr[int],
):
    """Recompute and stage expanded radial B values before the C16 scatter."""
    offset_type = type(rows)
    thread = cute.arch.thread_idx()[0]
    row = offset_type(cute.arch.block_idx()[0])
    warp = thread // _WARP_SIZE
    lane = thread % _WARP_SIZE

    # Producer ownership is one half-warp per staged edge and one lane per radial.
    producer_slot = thread // _RADIALS
    radial = thread % _RADIALS
    leader_lane = lane - radial

    shared_basis_ptr = cute.arch.alloc_smem(
        cutlass.Float32,
        _FEATURE_ADJOINT_STAGE_SLOTS * _COMPONENTS * _RADIALS,
        alignment=16,
    )
    shared_neighbors_ptr = cute.arch.alloc_smem(
        cutlass.Int32, _FEATURE_ADJOINT_STAGE_SLOTS, alignment=16
    )
    shared_basis = cute.make_tensor(
        shared_basis_ptr,
        cute.make_layout(
            (_FEATURE_ADJOINT_STAGE_SLOTS, _COMPONENTS, _RADIALS),
            stride=(_COMPONENTS * _RADIALS, _RADIALS, 1),
        ),
    )
    shared_neighbors = cute.make_tensor(
        shared_neighbors_ptr,
        cute.make_layout((_FEATURE_ADJOINT_STAGE_SLOTS,), stride=(1,)),
    )

    consumer_radial = lane % (_WARP_SIZE // _SHARED_CHANNEL_TILE)
    channel_lane = lane // (_WARP_SIZE // _SHARED_CHANNEL_TILE)
    channel = warp * _SHARED_CHANNEL_TILE + channel_lane
    grad_index = ((row * _CHANNELS + channel) * _RADIALS + consumer_radial) * _COMPONENTS
    grad_0 = grad_output[grad_index]
    grad_1 = grad_output[grad_index + 1]
    grad_2 = grad_output[grad_index + 2]
    grad_3 = grad_output[grad_index + 3]
    for stage_index in range(cute.ceil_div(capacity, _FEATURE_ADJOINT_STAGE_SLOTS)):
        stage_start = stage_index * _FEATURE_ADJOINT_STAGE_SLOTS
        global_slot = stage_start + producer_slot

        neighbor = cutlass.Int32(rows)
        distance = cutlass.Float32(0.0)
        unit_x = cutlass.Float32(0.0)
        unit_y = cutlass.Float32(0.0)
        unit_z = cutlass.Float32(0.0)
        edge_width = cutlass.Float32(0.0)
        edge_cutoff = cutlass.Float32(0.0)
        if global_slot < capacity and radial == 0:
            edge_index = row * capacity + global_slot
            candidate = neighbors[edge_index]
            if candidate < 0:
                neighbor = candidate
            elif valid[edge_index] and candidate < rows:
                neighbor = candidate
                distance = distances[edge_index]
                unit_x = unit_vectors[edge_index * 3]
                unit_y = unit_vectors[edge_index * 3 + 1]
                unit_z = unit_vectors[edge_index * 3 + 2]
                edge_width = width[0]
                edge_cutoff = cutoff[0]

        neighbor = cute.arch.shuffle_sync(
            neighbor,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )
        distance = cute.arch.shuffle_sync(
            distance,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )
        unit_x = cute.arch.shuffle_sync(
            unit_x,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )
        unit_y = cute.arch.shuffle_sync(
            unit_y,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )
        unit_z = cute.arch.shuffle_sync(
            unit_z,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )
        edge_width = cute.arch.shuffle_sync(
            edge_width,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )
        edge_cutoff = cute.arch.shuffle_sync(
            edge_cutoff,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )

        edge_active = global_slot < capacity and neighbor >= 0 and neighbor < rows
        edge_active = edge_active and distance < edge_cutoff
        envelope = cutlass.Float32(0.0)
        if edge_active and radial == 0:
            theta = cutlass.Float32(math.pi) * distance / edge_cutoff
            envelope = cutlass.Float32(0.5) * (cmath.cos(theta) + cutlass.Float32(1.0))
        envelope = cute.arch.shuffle_sync(
            envelope,
            offset=leader_lane,
            mask=-1,
            mask_and_clamp=_WARP_SIZE - 1,
        )

        basis_0 = cutlass.Float32(0.0)
        basis_1 = cutlass.Float32(0.0)
        basis_2 = cutlass.Float32(0.0)
        basis_3 = cutlass.Float32(0.0)
        if edge_active:
            delta = distance - centers[radial]
            gaussian = cmath.exp(-edge_width * delta * delta)
            basis_0 = gaussian * envelope
            basis_1 = basis_0 * unit_x
            basis_2 = basis_0 * unit_y
            basis_3 = basis_0 * unit_z

        if radial == 0:
            shared_neighbors[producer_slot] = neighbor
        shared_basis[(producer_slot, 0, radial)] = basis_0
        shared_basis[(producer_slot, 1, radial)] = basis_1
        shared_basis[(producer_slot, 2, radial)] = basis_2
        shared_basis[(producer_slot, 3, radial)] = basis_3

        # Publish both neighbor metadata and the expanded B tile together.
        cute.arch.sync_threads()

        active = cutlass.Boolean(True)
        for local_slot in range(_FEATURE_ADJOINT_STAGE_SLOTS):
            global_consumer_slot = stage_start + local_slot
            if active and global_consumer_slot < capacity:
                consumer_neighbor = shared_neighbors[local_slot]
                # The producer writes exactly ``rows`` for an invalid positive
                # index or the row tail. Negative interior holes must be skipped
                # without terminating this scan, so only the exact sentinel ends it.
                if consumer_neighbor == rows:
                    active = False
                if active and consumer_neighbor >= 0:
                    basis_0 = shared_basis[(local_slot, 0, consumer_radial)]
                    basis_1 = shared_basis[(local_slot, 1, consumer_radial)]
                    basis_2 = shared_basis[(local_slot, 2, consumer_radial)]
                    basis_3 = shared_basis[(local_slot, 3, consumer_radial)]
                    contribution = (
                        grad_0 * basis_0 + grad_1 * basis_1 + grad_2 * basis_2 + grad_3 * basis_3
                    )
                    output_index = (
                        offset_type(consumer_neighbor) * (_CHANNELS * _RADIALS)
                        + channel * _RADIALS
                        + consumer_radial
                    )
                    cute.arch.atomic_add(
                        grad_features.iterator + output_index,
                        contribution,
                        sem="relaxed",
                        scope="gpu",
                    )

        # All warps finish consuming this B tile before shared storage is reused.
        cute.arch.sync_threads()


@cute.jit
def _radial_recompute_outgoing_feature_vjp_launcher(
    rows: cutlass.Integer,
    grad_output: cute.Tensor,
    neighbors: cute.Tensor,
    distances: cute.Tensor,
    unit_vectors: cute.Tensor,
    valid: cute.Tensor,
    centers: cute.Tensor,
    width: cute.Tensor,
    cutoff: cute.Tensor,
    grad_features: cute.Tensor,
    capacity: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    _radial_recompute_outgoing_feature_vjp_kernel(
        grad_output,
        neighbors,
        distances,
        unit_vectors,
        valid,
        centers,
        width,
        cutoff,
        grad_features,
        rows,
        capacity,
    ).launch(
        grid=(cutlass.Int32(rows), 1, 1),
        block=(_RADIAL_RECOMPUTE_BLOCK_SIZE, 1, 1),
        stream=stream,
    )


def _compile_radial_recompute_outgoing_feature_vjp(
    capacity: int,
    capability: tuple[int, int],
    offset_type: type[cutlass.Integer] = cutlass.Int32,
) -> Callable[..., None]:
    return _compile_for_key((capacity, capability, offset_type))


@cached_kernel(_COMPILED, _LOCK)
def _compile_for_key(key: _FeatureKernelKey) -> Callable[..., None]:
    capacity, capability, offset_type = key
    edge_count = cute.sym_int64()
    return cute.compile(
        _radial_recompute_outgoing_feature_vjp_launcher,
        offset_type(0),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Int32, edge_count),
        fake_flat_tensor(cutlass.Float32, edge_count),
        fake_flat_tensor(cutlass.Float32),
        fake_flat_tensor(cutlass.Boolean, edge_count),
        fake_flat_tensor(cutlass.Float32, _RADIALS),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32, 1),
        fake_flat_tensor(cutlass.Float32),
        capacity,
        cute.runtime.make_fake_stream(),
        options=f"--enable-tvm-ffi --gpu-arch sm_{capability[0]}{capability[1]}",
    )


def launch_radial_recompute_outgoing_feature_vjp(
    grad_output: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    unit_vectors: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    grad_features: torch.Tensor,
) -> None:
    """Recompute a tile of radial values before scattering feature gradients.

    The row length sentinel ends traversal. The input matrix provides a valid
    neighbor prefix, or marks inactive interior slots with -1.
    """
    rows, capacity = neighbors.shape
    if rows <= 0 or capacity <= 0:
        raise ValueError("radial recompute feature VJP requires N>0 and K>0")
    capability = torch.cuda.get_device_capability(grad_output.device)
    _compile_radial_recompute_outgoing_feature_vjp(
        capacity, capability, select_offset_type(rows, capacity)
    )(
        rows,
        grad_output.view(-1),
        neighbors.view(-1),
        distances.view(-1),
        unit_vectors.view(-1),
        valid.view(-1),
        centers.view(-1),
        width.view(-1),
        cutoff.view(-1),
        grad_features.view(-1),
        current_stream(),
    )
