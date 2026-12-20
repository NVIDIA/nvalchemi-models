# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict-FP32 tensor products consuming one spherical-harmonic row per pair."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.fx.experimental.symbolic_shapes import guard_int

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp._cute import (
    run_pair_weight_vjp,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.custom_ops import (
    pairs_per_cta_for_descriptor,
)

from .backward import run_pair_owned_vjp
from .forward import run_receiver_owned_forward
from .specs import forward_spec_for_descriptor, vjp_spec_for_descriptor

PAIR_FEATURE_FORWARD_BACKEND = "mace_receiver_owned_pair_feature_forward_fp32"
PAIR_FEATURE_WEIGHT_VJP_BACKEND = "mace_pair_major_direct_pair_weight_vjp"
PAIR_FEATURE_NODE_EDGE_VJP_BACKEND = "mace_pair_owned_strict_fp32"


def _validate_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
    descriptor: str,
    channels: int,
) -> None:
    spec = forward_spec_for_descriptor(descriptor, channels)
    pair_count = pair_weights.shape[0]
    node_count = node_features.shape[0]
    edge_count = sender.shape[0]
    floating = (pair_weights, node_features, pair_edge_features)
    indices = (sender, directed_to_pair, row_ptr, edge_ids)
    if any(tensor.device.type != "cuda" or tensor.dtype != torch.float32 for tensor in floating):
        raise TypeError("pair-feature TP values must be CUDA float32 tensors")
    if any(tensor.device != pair_weights.device for tensor in (*floating, *indices)):
        raise ValueError("all pair-feature TP tensors must share one CUDA device")
    if any(tensor.dtype != torch.int32 for tensor in indices):
        raise TypeError("pair-feature TP indices must use int32")
    expected = (
        ("pair_weights", pair_weights, (pair_count, spec.weight_width)),
        ("node_features", node_features, (node_count, spec.node_width)),
        ("pair_edge_features", pair_edge_features, (pair_count, spec.edge_width)),
        ("sender", sender, (edge_count,)),
        ("directed_to_pair", directed_to_pair, (edge_count,)),
        ("row_ptr", row_ptr, (node_count + 1,)),
        ("edge_ids", edge_ids, (edge_count,)),
    )
    for name, tensor, shape in expected:
        if tensor.ndim != len(shape) or tensor.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if node_count == 0 or pair_count == 0 or edge_count != 2 * pair_count:
        raise ValueError("pair-feature TP requires N > 0 and E = 2P > 0")
    if any(tensor.requires_grad for tensor in (*floating, *indices)):
        raise ValueError("pair-feature TP forward inputs must be detached")
    if any(not tensor.is_contiguous() for tensor in (*floating, *indices)):
        raise ValueError("pair-feature TP forward inputs must be contiguous")


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_pair_feature_tensor_product_forward",
    mutates_args=(),
    device_types="cuda",
)
def pair_feature_tensor_product_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    """Run receiver-owned forward while deriving reverse SH by parity."""
    channels = guard_int(channels)
    _validate_forward(
        pair_weights,
        node_features,
        pair_edge_features,
        sender,
        directed_to_pair,
        row_ptr,
        edge_ids,
        descriptor,
        channels,
    )
    return run_receiver_owned_forward(
        pair_weights,
        node_features,
        pair_edge_features,
        sender,
        directed_to_pair,
        row_ptr,
        edge_ids,
        interaction_spec=forward_spec_for_descriptor(descriptor, channels),
        pair_features=True,
    )


@pair_feature_tensor_product_forward.register_fake
def _fake_forward(
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    directed_to_pair: Tensor,
    row_ptr: Tensor,
    edge_ids: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    del pair_weights, pair_edge_features, sender, directed_to_pair, row_ptr, edge_ids
    spec = forward_spec_for_descriptor(descriptor, guard_int(channels))
    return node_features.new_empty((node_features.shape[0], spec.output_width))


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_pair_feature_weight_vjp",
    mutates_args=(),
    device_types="cuda",
)
def pair_feature_weight_vjp(
    grad_output: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    """Return pair-weight adjoints using parity-derived reverse SH."""
    channels = guard_int(channels)
    spec = vjp_spec_for_descriptor(descriptor, channels)
    pair_count = pair_edge_features.shape[0]
    edge_count = sender.shape[0]
    tensors = (
        grad_output.contiguous(),
        node_features.contiguous(),
        pair_edge_features.contiguous(),
        sender.contiguous(),
        receiver.contiguous(),
    )
    grad_output, node_features, pair_edge_features, sender, receiver = tensors
    if grad_output.shape != (node_features.shape[0], spec.output_width):
        raise ValueError("grad_output shape changed")
    if node_features.shape[1] != spec.node_width:
        raise ValueError("node feature width changed")
    if pair_edge_features.shape != (pair_count, spec.edge_width):
        raise ValueError("pair SH shape changed")
    if edge_count != 2 * pair_count or receiver.shape != (edge_count,):
        raise ValueError("pair-feature endpoints must contain E = 2P rows")
    return run_pair_weight_vjp(
        grad_output,
        node_features,
        pair_edge_features,
        sender,
        receiver,
        descriptor=spec.descriptor,
        channels=spec.channels,
        pairs_per_cta=pairs_per_cta_for_descriptor(spec.descriptor, spec.channels),
        pair_features=True,
    )


@pair_feature_weight_vjp.register_fake
def _fake_weight_vjp(
    grad_output: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    del node_features, sender, receiver
    spec = vjp_spec_for_descriptor(descriptor, guard_int(channels))
    return grad_output.new_empty((pair_edge_features.shape[0], spec.weight_width))


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_pair_feature_node_edge_vjp",
    mutates_args=(),
    device_types="cuda",
)
def pair_feature_node_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> tuple[Tensor, Tensor]:
    """Return strict-FP32 ``(dNode, dPairSH)`` from both directions."""
    channels = guard_int(channels)
    tensors = (
        grad_output.contiguous(),
        pair_weights.contiguous(),
        node_features.contiguous(),
        pair_edge_features.contiguous(),
        sender.contiguous(),
        receiver.contiguous(),
    )
    grad_output, pair_weights, node_features, pair_edge_features, sender, receiver = tensors
    grad_node, grad_edge = run_pair_owned_vjp(
        pair_weights,
        node_features,
        pair_edge_features,
        grad_output,
        sender,
        receiver,
        spec=vjp_spec_for_descriptor(descriptor, channels),
    )
    assert grad_node is not None  # noqa: S101 - full VJP always returns dNode
    return grad_node, grad_edge


@pair_feature_node_edge_vjp.register_fake
def _fake_node_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> tuple[Tensor, Tensor]:
    vjp_spec_for_descriptor(descriptor, guard_int(channels))
    del grad_output, pair_weights, sender, receiver
    return torch.empty_like(node_features), torch.empty_like(pair_edge_features)


@torch.library.custom_op(
    "nvalchemi_models::mace_fastf32_pair_feature_edge_vjp",
    mutates_args=(),
    device_types="cuda",
)
def pair_feature_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    """Compute only dPairSH when the input node features are frozen."""
    _, grad_edge = run_pair_owned_vjp(
        pair_weights.contiguous(),
        node_features.contiguous(),
        pair_edge_features.contiguous(),
        grad_output.contiguous(),
        sender.contiguous(),
        receiver.contiguous(),
        spec=vjp_spec_for_descriptor(descriptor, guard_int(channels)),
        compute_node_grad=False,
    )
    return grad_edge


@pair_feature_edge_vjp.register_fake
def _fake_edge_vjp(
    grad_output: Tensor,
    pair_weights: Tensor,
    node_features: Tensor,
    pair_edge_features: Tensor,
    sender: Tensor,
    receiver: Tensor,
    descriptor: str,
    channels: int,
) -> Tensor:
    vjp_spec_for_descriptor(descriptor, guard_int(channels))
    return torch.empty_like(pair_edge_features)


class PairFeatureTensorProductGradientBridge(torch.autograd.Function):
    """Attach direct pair-feature operand adjoints to the opaque forward."""

    @staticmethod
    def forward(
        ctx: Any,
        raw_output: Tensor,
        pair_weights: Tensor,
        node_features: Tensor,
        pair_edge_features: Tensor,
        sender: Tensor,
        receiver: Tensor,
        descriptor: str,
        channels: int,
    ) -> Tensor:
        """Return the opaque forward result while saving differentiable operands."""
        ctx.descriptor = descriptor
        ctx.channels = channels
        ctx.save_for_backward(
            pair_weights.detach(),
            node_features.detach(),
            pair_edge_features.detach(),
            sender,
            receiver,
        )
        return raw_output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Any, ...]:
        """Compute the three first-order pair-feature operand adjoints."""
        pair_weights, node_features, pair_edge_features, sender, receiver = ctx.saved_tensors
        detached = grad_output.detach()
        operands = (
            detached,
            pair_weights,
            node_features,
            pair_edge_features,
            sender,
            receiver,
            ctx.descriptor,
            ctx.channels,
        )
        # Frozen species embeddings need no dNode; later interactions can use
        # the same descriptor but depend on geometry through earlier layers.
        if ctx.needs_input_grad[2]:
            grad_node, grad_pair_edge = pair_feature_node_edge_vjp(*operands)
        else:
            grad_node = None
            grad_pair_edge = pair_feature_edge_vjp(*operands)
        grad_pair_weights = pair_feature_weight_vjp(
            detached,
            node_features,
            pair_edge_features,
            sender,
            receiver,
            ctx.descriptor,
            ctx.channels,
        )
        return None, grad_pair_weights, grad_node, grad_pair_edge, None, None, None, None


__all__ = (
    "PAIR_FEATURE_FORWARD_BACKEND",
    "PAIR_FEATURE_NODE_EDGE_VJP_BACKEND",
    "PAIR_FEATURE_WEIGHT_VJP_BACKEND",
    "PairFeatureTensorProductGradientBridge",
    "pair_feature_edge_vjp",
    "pair_feature_node_edge_vjp",
    "pair_feature_tensor_product_forward",
    "pair_feature_weight_vjp",
)
