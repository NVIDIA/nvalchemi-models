# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA operators and first-order input derivatives for AIMNet2 inference."""

from __future__ import annotations

import torch
from torch.autograd.function import FunctionCtx

from . import (
    _inference_convsv_feature_vjp_kernels,
    _inference_geometry_kernels,
    _inference_invariants_kernels,
    _inference_paired_projected_kernels,
    _inference_projected_kernels,
)
from ._dispatch import _INT32_MAX

_ENVIRONMENT_COLUMNS = 448


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_initial_environment", mutates_args=(), device_types="cuda"
)
def initial_environment(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    counts: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    projection: torch.Tensor,
    projection_schedule: str,
    projection_threads: int,
    geometry_threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the first atomic environment and save the projected vectors."""
    environment, projected = _allocate_atomic_environment(features)
    with torch.cuda.device(features.device):
        _inference_projected_kernels.launch(
            features,
            neighbors,
            distances,
            directions,
            valid,
            counts,
            centers,
            width,
            cutoff,
            projection,
            environment,
            projected,
            trusted_counts=True,
            consumer_unroll=1,
        )
    return environment, projected


def _allocate_atomic_environment(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = features.shape[0]
    return features.new_empty((rows, _ENVIRONMENT_COLUMNS)), features.new_empty((16, rows * 3, 12))


@initial_environment.register_fake
def _initial_fake(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    counts: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    projection: torch.Tensor,
    projection_schedule: str,
    projection_threads: int,
    geometry_threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_atomic_environment(features)


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_paired_environment", mutates_args=(), device_types="cuda"
)
def paired_environment(
    features: torch.Tensor,
    charge: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    counts: torch.Tensor | None,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    projection: torch.Tensor,
    unroll: int,
    radial_pitch: int,
    fused_reverse_edges: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the atomic environment, projected vectors, and charge moments."""
    environment, projected, charge_moments = _allocate_paired_environment(features, charge)
    with torch.cuda.device(features.device):
        _inference_projected_kernels.launch(
            features,
            neighbors,
            distances,
            directions,
            valid,
            counts,
            centers,
            width,
            cutoff,
            projection,
            environment,
            projected,
            trusted_counts=counts is not None,
            consumer_unroll=unroll,
            charge=charge,
            charge_moments=charge_moments,
            radial_pitch=radial_pitch,
        )
    return environment, projected, charge_moments


@paired_environment.register_fake
def _paired_fake(
    features: torch.Tensor,
    charge: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    counts: torch.Tensor | None,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    projection: torch.Tensor,
    unroll: int,
    radial_pitch: int,
    fused_reverse_edges: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _allocate_paired_environment(features, charge)


def _allocate_paired_environment(
    features: torch.Tensor, charge: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    environment, projected = _allocate_atomic_environment(features)
    return environment, projected, charge.new_empty((charge.shape[0], charge.shape[1], 16, 4))


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_projection_adjoint", mutates_args=(), device_types="cuda"
)
def _projection_adjoint(
    projected: torch.Tensor,
    projection: torch.Tensor,
    grad_environment: torch.Tensor,
    schedule: str,
    threads: int,
    direct_packing: bool,
) -> torch.Tensor:
    """Differentiate the atomic invariants with respect to the atomic moments."""
    storage, stride = _prepare_projection_cotangent(grad_environment, direct_packing=direct_packing)
    grad_moments = _allocate_moment_gradient(projected, grad_environment)
    with torch.cuda.device(projected.device):
        _inference_invariants_kernels.launch_projected_vjp(
            projected,
            projection,
            storage,
            grad_moments,
            channels=16,
            grad_output_row_stride=stride,
            schedule=schedule,
            threads=threads,
        )
    return grad_moments


def _prepare_projection_cotangent(
    grad_environment: torch.Tensor, *, direct_packing: bool
) -> tuple[torch.Tensor, int]:
    """Expose the cotangent's flat storage with a signed 32-bit row stride."""
    rows, columns = grad_environment.shape
    if columns != _ENVIRONMENT_COLUMNS:
        raise ValueError(f"AIMNet2 environment cotangent must have {_ENVIRONMENT_COLUMNS} columns")
    stride = grad_environment.stride(0)
    span = (rows - 1) * stride + columns
    if direct_packing and grad_environment.stride(1) == 1 and columns <= stride <= _INT32_MAX:
        storage = grad_environment.as_strided(
            (span,), (1,), storage_offset=grad_environment.storage_offset()
        )
        return storage, stride

    # A singleton row can retain its original stride through contiguous().
    return grad_environment.contiguous().view(-1), columns


@_projection_adjoint.register_fake
def _projection_fake(
    projected: torch.Tensor,
    projection: torch.Tensor,
    grad_environment: torch.Tensor,
    schedule: str,
    threads: int,
    direct_packing: bool,
) -> torch.Tensor:
    return _allocate_moment_gradient(projected, grad_environment)


def _allocate_moment_gradient(
    projected: torch.Tensor, grad_environment: torch.Tensor
) -> torch.Tensor:
    return projected.new_empty((grad_environment.shape[0], 16, 16, 4))


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_initial_geometry_adjoint",
    mutates_args=(),
    device_types="cuda",
)
def _initial_geometry_adjoint(
    features: torch.Tensor,
    grad_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate first-interaction moment gradients to distances and directions."""
    grad_distances, grad_directions = _allocate_geometry_gradients(distances, directions)
    with torch.cuda.device(features.device):
        _inference_geometry_kernels.launch_single_radial_pullback(
            features,
            grad_moments,
            neighbors,
            distances,
            directions,
            valid,
            centers,
            width,
            cutoff,
            grad_distances,
            grad_directions,
            block_size=threads,
        )
    return grad_distances, grad_directions


@_initial_geometry_adjoint.register_fake
def _initial_geometry_fake(
    features: torch.Tensor,
    grad_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    threads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_geometry_gradients(distances, directions)


def _allocate_geometry_gradients(
    distances: torch.Tensor, directions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return distances.new_empty(distances.shape), directions.new_empty(directions.shape)


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_feature_adjoint", mutates_args=(), device_types="cuda"
)
def _feature_adjoint(
    grad_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
) -> torch.Tensor:
    """Propagate atomic-moment gradients to the atomic features."""
    grad_features = grad_moments.new_empty(grad_moments.shape[:-1]).zero_()
    with torch.cuda.device(grad_moments.device):
        _inference_convsv_feature_vjp_kernels.launch_radial_recompute_outgoing_feature_vjp(
            grad_moments,
            neighbors,
            distances,
            directions,
            valid,
            centers,
            width,
            cutoff,
            grad_features,
        )
    return grad_features


@_feature_adjoint.register_fake
def _feature_fake(
    grad_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
) -> torch.Tensor:
    return grad_moments.new_empty(grad_moments.shape[:-1])


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_paired_adjoint", mutates_args=(), device_types="cuda"
)
def _paired_adjoint(
    features: torch.Tensor,
    charge: torch.Tensor,
    grad_moments: torch.Tensor,
    grad_charge_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute charge and geometry gradients from atomic and charge moments."""
    grad_charge, grad_distances, grad_directions = _allocate_paired_gradients(
        charge, distances, directions
    )
    grad_charge.zero_()
    with torch.cuda.device(features.device):
        _inference_paired_projected_kernels.launch_first(
            features,
            grad_moments,
            charge,
            grad_charge_moments,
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
            edges_per_cta=8,
        )
    return grad_charge, grad_distances, grad_directions


@_paired_adjoint.register_fake
def _paired_adjoint_fake(
    features: torch.Tensor,
    charge: torch.Tensor,
    grad_moments: torch.Tensor,
    grad_charge_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _allocate_paired_gradients(charge, distances, directions)


def _allocate_paired_gradients(
    charge: torch.Tensor, distances: torch.Tensor, directions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return charge.new_empty(charge.shape), *_allocate_geometry_gradients(distances, directions)


@torch.library.custom_op(
    "nvalchemi_models::aimnet2_cute_fused_paired_adjoint", mutates_args=(), device_types="cuda"
)
def _fused_paired_adjoint(
    features: torch.Tensor,
    charge: torch.Tensor,
    grad_moments: torch.Tensor,
    grad_charge_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    edges_per_cta: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute atomic-feature, charge, and geometry gradients in one launch."""
    grad_features = features.new_empty(features.shape)
    grad_charge, grad_distances, grad_directions = _allocate_paired_gradients(
        charge, distances, directions
    )
    grad_features.zero_()
    grad_charge.zero_()
    with torch.cuda.device(features.device):
        _inference_paired_projected_kernels.launch_first_with_features(
            features,
            grad_moments,
            charge,
            grad_charge_moments,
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
            edges_per_cta=edges_per_cta,
        )
    return grad_features, grad_charge, grad_distances, grad_directions


@_fused_paired_adjoint.register_fake
def _fused_paired_fake(
    features: torch.Tensor,
    charge: torch.Tensor,
    grad_moments: torch.Tensor,
    grad_charge_moments: torch.Tensor,
    neighbors: torch.Tensor,
    distances: torch.Tensor,
    directions: torch.Tensor,
    valid: torch.Tensor,
    centers: torch.Tensor,
    width: torch.Tensor,
    cutoff: torch.Tensor,
    edges_per_cta: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return features.new_empty(features.shape), *_allocate_paired_gradients(
        charge, distances, directions
    )


def _initial_setup(
    ctx: FunctionCtx, inputs: tuple[object, ...], output: tuple[torch.Tensor, ...]
) -> None:
    features, neighbors, distances, directions, valid, _, centers, width, cutoff, projection = (
        inputs[:10]
    )
    ctx.save_for_backward(
        features,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        projection,
        output[1],
    )
    ctx.launch = inputs[10:]
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


@torch.compiler.allow_in_graph
def _initial_backward(
    ctx: FunctionCtx, grad_environment: torch.Tensor | None, grad_projected: None
) -> tuple[torch.Tensor | None, ...]:
    if torch.is_grad_enabled():
        raise NotImplementedError("AIMNet2 CuTe inference supports first input adjoints only")
    need_distances, need_directions = ctx.needs_input_grad[2:4]
    if grad_environment is None or not (need_distances or need_directions):
        return (None,) * 13
    (
        features,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        projection,
        projected,
    ) = ctx.saved_tensors
    projection_schedule, projection_threads, geometry_threads = ctx.launch
    grad_moments = _projection_adjoint(
        projected,
        projection,
        grad_environment,
        projection_schedule,
        projection_threads,
        False,
    )
    grad_distances, grad_directions = _initial_geometry_adjoint(
        features,
        grad_moments,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        geometry_threads,
    )
    return (
        None,
        None,
        grad_distances if need_distances else None,
        grad_directions if need_directions else None,
        *((None,) * 9),
    )


initial_environment.register_autograd(_initial_backward, setup_context=_initial_setup)


def _paired_setup(
    ctx: FunctionCtx, inputs: tuple[object, ...], output: tuple[torch.Tensor, ...]
) -> None:
    (
        features,
        charge,
        neighbors,
        distances,
        directions,
        valid,
        _,
        centers,
        width,
        cutoff,
        projection,
    ) = inputs[:11]
    ctx.save_for_backward(
        features,
        charge,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        projection,
        output[1],
    )
    ctx.fused_edges = inputs[13]
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


@torch.compiler.allow_in_graph
def _paired_backward(
    ctx: FunctionCtx,
    grad_environment: torch.Tensor | None,
    grad_projected: None,
    grad_charge_moments: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    if torch.is_grad_enabled():
        raise NotImplementedError("AIMNet2 CuTe inference supports first input adjoints only")
    if grad_environment is None and grad_charge_moments is None:
        return (None,) * 14
    (
        features,
        charge,
        neighbors,
        distances,
        directions,
        valid,
        centers,
        width,
        cutoff,
        projection,
        projected,
    ) = ctx.saved_tensors
    fused_edges = ctx.fused_edges
    need_features, need_charge, _, need_distances, need_directions = ctx.needs_input_grad[:5]
    grad_moments = (
        features.new_zeros((*features.shape, 4))
        if grad_environment is None
        else _projection_adjoint(projected, projection, grad_environment, "lane_p", 128, True)
    )
    geometry = (neighbors, distances, directions, valid, centers, width, cutoff)
    grad_features = grad_charge = grad_distances = grad_directions = None
    if (
        fused_edges
        and need_features
        and need_charge
        and need_distances
        and need_directions
        and grad_environment is not None
        and grad_charge_moments is not None
    ):
        grad_features, grad_charge, grad_distances, grad_directions = _fused_paired_adjoint(
            features,
            charge,
            grad_moments,
            grad_charge_moments.contiguous(),
            *geometry,
            fused_edges,
        )
    else:
        if need_features:
            grad_features = (
                torch.zeros_like(features)
                if grad_environment is None
                else _feature_adjoint(grad_moments, *geometry)
            )
        if need_charge or need_distances or need_directions:
            grad_charge, grad_distances, grad_directions = _paired_adjoint(
                features,
                charge,
                grad_moments,
                charge.new_zeros((*charge.shape, 16, 4))
                if grad_charge_moments is None
                else grad_charge_moments.contiguous(),
                *geometry,
            )
    return (
        grad_features,
        grad_charge if need_charge else None,
        None,
        grad_distances if need_distances else None,
        grad_directions if need_directions else None,
        *((None,) * 9),
    )


paired_environment.register_autograd(_paired_backward, setup_context=_paired_setup)
