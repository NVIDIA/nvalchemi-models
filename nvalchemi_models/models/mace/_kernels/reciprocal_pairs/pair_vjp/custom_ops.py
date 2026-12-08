# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible boundary for the MACE pair-major direct VJP."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import guard_int

from .specs import UniformPathSpec, descriptor_spec

PAIRS_PER_CTA_BY_DESCRIPTOR = {
    "simple_l3_c96": 8,
    "simple_l3_c128": 8,
    "mixed_l3_c128": 1,
}


def pairs_per_cta_for_descriptor(descriptor: str, channels: int) -> int:
    """Return the explicit, separately sweepable schedule for one descriptor."""
    spec = descriptor_spec(descriptor, channels)
    return PAIRS_PER_CTA_BY_DESCRIPTOR[spec.descriptor]


def _validate_for_spec(
    grad_output: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    spec: UniformPathSpec,
) -> None:
    """Validate the common strict-FP32 tensor ABI against one descriptor."""
    floating = (grad_output, node_features, edge_features)
    indices = (sender, receiver)
    if any(tensor.device.type != "cuda" or tensor.dtype != torch.float32 for tensor in floating):
        raise TypeError("pair-weight VJP values must be CUDA float32 tensors")
    if any(tensor.device != grad_output.device for tensor in (*floating, *indices)):
        raise ValueError("all pair-weight VJP tensors must share one CUDA device")
    if any(tensor.dtype != torch.int32 for tensor in indices):
        raise TypeError("pair-weight VJP indices must use int32")
    if grad_output.ndim != 2 or grad_output.shape[1] != spec.output_width:
        raise ValueError(f"grad_output must have shape [nodes, {spec.output_width}]")
    if node_features.ndim != 2 or node_features.shape[1] != spec.node_width:
        raise ValueError(f"node_features must have shape [nodes, {spec.node_width}]")
    if grad_output.shape[0] != node_features.shape[0]:
        raise ValueError("grad_output and node_features must have the same node rows")
    if edge_features.ndim != 2 or edge_features.shape[1] != spec.edge_width:
        raise ValueError(f"edge_features must have shape [2P, {spec.edge_width}]")
    if edge_features.shape[0] == 0 or edge_features.shape[0] % 2:
        raise ValueError(
            "edge_features must contain positive pair-major [forward P][reverse P] rows"
        )
    if sender.ndim != 1 or receiver.ndim != 1:
        raise ValueError("sender and receiver must be rank-one")
    if sender.shape[0] != edge_features.shape[0] or receiver.shape[0] != edge_features.shape[0]:
        raise ValueError("edge features and endpoint indices must have the same row count")
    if any(tensor.requires_grad for tensor in (*floating, *indices)):
        raise ValueError("the opaque pair-weight VJP inputs must be detached")


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_pair_weight_vjp_descriptor",
    mutates_args=(),
    device_types="cuda",
)
def pair_weight_vjp_descriptor(
    grad_output: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    """Compute dW using an algebra/channel identity independent of layer order."""
    channels = guard_int(channels)
    spec = descriptor_spec(descriptor, channels)
    grad_output = grad_output.contiguous()
    node_features = node_features.contiguous()
    edge_features = edge_features.contiguous()
    sender = sender.contiguous()
    receiver = receiver.contiguous()
    _validate_for_spec(
        grad_output,
        node_features,
        edge_features,
        sender,
        receiver,
        spec,
    )
    from ._cute import run_pair_weight_vjp

    return run_pair_weight_vjp(
        grad_output,
        node_features,
        edge_features,
        sender,
        receiver,
        descriptor=spec.descriptor,
        channels=spec.channels,
        pairs_per_cta=pairs_per_cta_for_descriptor(spec.descriptor, spec.channels),
    )


@pair_weight_vjp_descriptor.register_fake
def _fake_pair_weight_vjp_descriptor(
    grad_output: Tensor,
    node_features: Tensor,
    edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    del node_features, sender, receiver
    spec = descriptor_spec(descriptor, guard_int(channels))
    return grad_output.new_empty((edge_features.shape[0] // 2, spec.weight_width))


__all__ = (
    "PAIRS_PER_CTA_BY_DESCRIPTOR",
    "pair_weight_vjp_descriptor",
    "pairs_per_cta_for_descriptor",
)
