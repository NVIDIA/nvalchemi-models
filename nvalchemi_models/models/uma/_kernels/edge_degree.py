# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched CuTe edge-degree rotation, segmented reduction, and adjoint."""

from __future__ import annotations

import torch
from torch import Tensor

from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, get_uma_spec

# Stable aliases retained for UMA-S callers that predate the shared spec.
SPHERE_CHANNELS = UMA_S.sphere_channels
M0_COEFFICIENTS = UMA_S.m_degree_counts[0]
LMAX2_WIDTH = UMA_S.full_rows
WIGNER_WIDTH = UMA_S.compact_wigner_width
RADIAL_WIDTH = UMA_S.edge_degree_radial_width
RESCALE_FACTOR = UMA_S.edge_degree_rescale


def _validate_common_inputs(
    x: Tensor,
    radial: Tensor,
    wigner: Tensor,
    *,
    spec: UMASpec,
) -> None:
    if x.ndim != 3 or tuple(x.shape[1:]) != (
        spec.full_rows,
        spec.sphere_channels,
    ):
        raise ValueError(f"x must have shape [nodes, {spec.full_rows}, {spec.sphere_channels}]")
    if radial.ndim != 2 or tuple(radial.shape[1:]) != (spec.edge_degree_radial_width,):
        raise ValueError(f"radial must have shape [edges, {spec.edge_degree_radial_width}]")
    if wigner.shape != (radial.shape[0], spec.compact_wigner_width):
        raise ValueError(f"wigner must have shape [edges, {spec.compact_wigner_width}]")

    for name, tensor in (("x", x), ("radial", radial), ("wigner", wigner)):
        if tensor.dtype != torch.float32 or not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA float32 tensor")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device != x.device:
            raise ValueError("all edge-degree tensors must share a CUDA device")


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_edge_degree_segmented_backward",
    mutates_args=(),
    device_types="cuda",
)
def edge_degree_segmented_backward_op(
    grad_node: Tensor,
    radial: Tensor,
    wigner: Tensor,
    scatter_target: Tensor,
    spec_key: str = UMA_S.key,
) -> tuple[Tensor, Tensor]:
    """Return edge-owned radial and compact-Wigner gradients from CuTe."""
    scatter_target = compact_indices(scatter_target, name="scatter_target")
    spec = get_uma_spec(spec_key)
    _validate_common_inputs(grad_node, radial, wigner, spec=spec)
    if (
        scatter_target.shape != (radial.shape[0],)
        or scatter_target.dtype != torch.int32
        or not scatter_target.is_contiguous()
        or scatter_target.device != radial.device
    ):
        raise ValueError("scatter_target must be a contiguous CUDA int32 tensor with shape [edges]")

    # Keep CuTe/TVM-FFI opaque to Dynamo and optional outside this backend.
    from nvalchemi_models.models.uma._kernels.common.edge_degree import (
        run_edge_degree_backward,
    )

    return run_edge_degree_backward(
        grad_node,
        radial,
        wigner,
        scatter_target,
        spec=spec,
    )


@edge_degree_segmented_backward_op.register_fake
def _fake_edge_degree_segmented_backward(
    grad_node: Tensor,
    radial: Tensor,
    wigner: Tensor,
    scatter_target: Tensor,
    spec_key: str = UMA_S.key,
) -> tuple[Tensor, Tensor]:
    del grad_node, scatter_target, spec_key
    return radial.new_empty(radial.shape), wigner.new_empty(wigner.shape)


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_edge_degree_segmented",
    mutates_args=(),
    device_types="cuda",
)
def edge_degree_segmented_op(
    x: Tensor,
    radial: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    scatter_target: Tensor,
    spec_key: str = UMA_S.key,
) -> Tensor:
    """Add the compact inverse-Wigner radial reduction directly to node rows.

    ``target_row_ptr`` must describe this target-major ``scatter_target`` tensor.
    Forward uses the CSR boundaries; backward uses the saved edge targets so all
    generated gradients have unique writers.
    """
    target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
    scatter_target = compact_indices(scatter_target, name="scatter_target")
    spec = get_uma_spec(spec_key)
    _validate_common_inputs(x, radial, wigner, spec=spec)
    if (
        target_row_ptr.shape != (x.shape[0] + 1,)
        or target_row_ptr.dtype != torch.int32
        or not target_row_ptr.is_contiguous()
        or target_row_ptr.device != x.device
    ):
        raise ValueError(
            "target_row_ptr must be a contiguous CUDA int32 tensor with shape [nodes + 1]"
        )
    if (
        scatter_target.shape != (radial.shape[0],)
        or scatter_target.dtype != torch.int32
        or not scatter_target.is_contiguous()
        or scatter_target.device != x.device
    ):
        raise ValueError("scatter_target must be a contiguous CUDA int32 tensor with shape [edges]")

    from nvalchemi_models.models.uma._kernels.common.edge_degree import (
        run_edge_degree_forward,
    )

    return run_edge_degree_forward(
        x,
        radial,
        wigner,
        target_row_ptr,
        spec=spec,
    )


@edge_degree_segmented_op.register_fake
def _fake_edge_degree_segmented(
    x: Tensor,
    radial: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    scatter_target: Tensor,
    spec_key: str = UMA_S.key,
) -> Tensor:
    del radial, wigner, target_row_ptr, scatter_target, spec_key
    return x.new_empty(x.shape)


def _setup_edge_degree_context(
    ctx: object,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, str],
    output: Tensor,
) -> None:
    del output
    _x, radial, wigner, _target_row_ptr, scatter_target, spec_key = inputs
    ctx.save_for_backward(radial, wigner, scatter_target)  # type: ignore[attr-defined]
    ctx.spec_key = spec_key  # type: ignore[attr-defined]


def _edge_degree_backward(
    ctx: object,
    grad_node: Tensor,
) -> tuple[Tensor, Tensor, Tensor, None, None, None]:
    if torch.is_grad_enabled():
        raise RuntimeError("the UMA edge-degree boundary is first-derivative-only")
    radial, wigner, scatter_target = ctx.saved_tensors  # type: ignore[attr-defined]
    grad_radial, grad_wigner = edge_degree_segmented_backward_op(
        grad_node.contiguous(),
        radial,
        wigner,
        scatter_target,
        ctx.spec_key,  # type: ignore[attr-defined]
    )
    # The node input is an identity residual, so its adjoint needs no launch.
    return grad_node, grad_radial, grad_wigner, None, None, None


edge_degree_segmented_op.register_autograd(
    _edge_degree_backward,
    setup_context=_setup_edge_degree_context,
)


__all__ = [
    "LMAX2_WIDTH",
    "M0_COEFFICIENTS",
    "RADIAL_WIDTH",
    "RESCALE_FACTOR",
    "SPHERE_CHANNELS",
    "WIGNER_WIDTH",
    "edge_degree_segmented_backward_op",
    "edge_degree_segmented_op",
]
