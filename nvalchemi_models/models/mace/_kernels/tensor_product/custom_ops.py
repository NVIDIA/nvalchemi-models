# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-driven custom-op boundaries for FastF32 tensor products."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import guard_int

from .specs import forward_spec_for_descriptor, vjp_spec_for_descriptor


def _validate_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
    descriptor: str,
    channels: int,
) -> None:
    """Validate one dynamic exact-row forward launch."""
    spec = forward_spec_for_descriptor(descriptor, channels)
    floating = (pair_weights, node_features, edge_features)
    indices = (sender, directed_to_pair, row_ptr, edge_ids)
    if any(tensor.device.type != "cuda" or tensor.dtype != torch.float32 for tensor in floating):
        raise TypeError("tensor-product forward values must be CUDA float32 tensors")
    if any(tensor.device != pair_weights.device for tensor in (*floating, *indices)):
        raise ValueError("all tensor-product forward tensors must share one CUDA device")
    if any(tensor.dtype != torch.int32 for tensor in indices):
        raise TypeError("tensor-product forward indices must use int32")
    if any(tensor.requires_grad for tensor in (*floating, *indices)):
        raise ValueError("tensor-product forward inputs must be detached")
    if any(not tensor.is_contiguous() for tensor in (*floating, *indices)):
        raise ValueError("tensor-product forward inputs must be contiguous")

    node_count = node_features.shape[0]
    edge_count = edge_features.shape[0]
    pair_count = pair_weights.shape[0]
    expected = (
        ("pair_weights", pair_weights, (pair_count, spec.weight_width)),
        ("node_features", node_features, (node_count, spec.node_width)),
        ("edge_features", edge_features, (edge_count, spec.edge_width)),
        ("sender", sender, (edge_count,)),
        ("directed_to_pair", directed_to_pair, (edge_count,)),
        ("row_ptr", row_ptr, (node_count + 1,)),
        ("edge_ids", edge_ids, (edge_count,)),
    )
    for name, tensor, shape in expected:
        if tensor.ndim != len(shape) or tensor.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if node_count == 0:
        raise ValueError("tensor-product forward requires at least one node")
    if edge_count == 0 or edge_count != 2 * pair_count:
        raise ValueError("edge rows must be the positive pair-major extent 2 * pair_count")


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_tensor_product_forward",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_tensor_product_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    """Run one strict-FP32 descriptor-selected forward contraction."""
    channels = guard_int(channels)
    _validate_forward(
        pair_weights,
        node_features,
        edge_features,
        sender,
        directed_to_pair,
        row_ptr,
        edge_ids,
        descriptor,
        channels,
    )
    from .forward import run_receiver_owned_forward

    return run_receiver_owned_forward(
        pair_weights,
        node_features,
        edge_features,
        sender,
        directed_to_pair,
        row_ptr,
        edge_ids,
        interaction_spec=forward_spec_for_descriptor(descriptor, channels),
    )


@fastf32_tensor_product_forward.register_fake
def _fake_fastf32_tensor_product_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    del pair_weights, edge_features, sender, directed_to_pair, row_ptr, edge_ids
    spec = forward_spec_for_descriptor(descriptor, guard_int(channels))
    return node_features.new_empty((node_features.shape[0], spec.output_width))


def _validate_node_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    directed_to_pair: Tensor,
    descriptor: str,
    channels: int,
) -> None:
    """Validate one dynamic exact-row dNode+dSH launch."""
    spec = vjp_spec_for_descriptor(descriptor, channels)
    floating = (grad_output, pair_weights, node_features, edge_features)
    indices = (sender, receiver, directed_to_pair)
    if any(tensor.device.type != "cuda" or tensor.dtype != torch.float32 for tensor in floating):
        raise TypeError("tensor-product VJP values must be CUDA float32 tensors")
    if any(tensor.device != grad_output.device for tensor in (*floating, *indices)):
        raise ValueError("all tensor-product VJP tensors must share one CUDA device")
    if any(tensor.dtype != torch.int32 for tensor in indices):
        raise TypeError("tensor-product VJP indices must use int32")
    if any(tensor.requires_grad for tensor in (*floating, *indices)):
        raise ValueError("tensor-product VJP inputs must be detached")

    node_count = node_features.shape[0]
    edge_count = edge_features.shape[0]
    pair_count = pair_weights.shape[0]
    expected = (
        ("grad_output", grad_output, (node_count, spec.output_width)),
        ("pair_weights", pair_weights, (pair_count, spec.weight_width)),
        ("node_features", node_features, (node_count, spec.node_width)),
        ("edge_features", edge_features, (edge_count, spec.edge_width)),
        ("sender", sender, (edge_count,)),
        ("receiver", receiver, (edge_count,)),
        ("directed_to_pair", directed_to_pair, (edge_count,)),
    )
    for name, tensor, shape in expected:
        if tensor.ndim != len(shape) or tensor.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if node_count == 0:
        raise ValueError("tensor-product VJP requires at least one node")
    if edge_count == 0 or edge_count != 2 * pair_count:
        raise ValueError("edge rows must be the positive pair-major extent 2 * pair_count")


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_tensor_product_node_edge_vjp",
    mutates_args=(),
    device_types="cuda",
)
def fastf32_tensor_product_node_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    directed_to_pair: Tensor,
    descriptor: str,
    channels: int,
) -> tuple[Tensor, Tensor]:
    """Return strict-FP32 ``(dNode, dSH)`` for one canonical descriptor."""
    channels = guard_int(channels)
    tensors = (
        grad_output.contiguous(),
        pair_weights.contiguous(),
        node_features.contiguous(),
        edge_features.contiguous(),
        sender.contiguous(),
        receiver.contiguous(),
        directed_to_pair.contiguous(),
    )
    _validate_node_edge_vjp(*tensors, descriptor, channels)
    from .backward import run_edge_owned_vjp

    grad_output, pair_weights, node_features, edge_features, sender, receiver, mapping = tensors
    return run_edge_owned_vjp(
        pair_weights,
        node_features,
        edge_features,
        grad_output,
        sender,
        receiver,
        mapping,
        spec=vjp_spec_for_descriptor(descriptor, channels),
    )


@fastf32_tensor_product_node_edge_vjp.register_fake
def _fake_fastf32_tensor_product_node_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    directed_to_pair: Tensor,
    descriptor: str,
    channels: int,
) -> tuple[Tensor, Tensor]:
    del pair_weights, sender, receiver, directed_to_pair
    spec = vjp_spec_for_descriptor(descriptor, guard_int(channels))
    return (
        grad_output.new_empty((node_features.shape[0], spec.node_width)),
        edge_features.new_empty((edge_features.shape[0], spec.edge_width)),
    )


__all__ = (
    "fastf32_tensor_product_forward",
    "fastf32_tensor_product_node_edge_vjp",
)
