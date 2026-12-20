# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A100 numerical and dynamic-shape gates for direct reciprocal features."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
    _cute as pair_weight_cute,
)
from nvalchemi_models.models.mace._kernels.tensor_product import (
    backward as pair_backward_cute,
)
from nvalchemi_models.models.mace._kernels.tensor_product import (
    build_receiver_csr_scatter_add,
)
from nvalchemi_models.models.mace._kernels.tensor_product import (
    forward as pair_forward_cute,
)
from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
    pair_feature_edge_vjp,
    pair_feature_node_edge_vjp,
    pair_feature_tensor_product_forward,
    pair_feature_weight_vjp,
)
from nvalchemi_models.models.mace._kernels.tensor_product.specs import (
    forward_spec_for_descriptor,
)

SPHERICAL_HARMONIC_PARITY = (
    1.0,
    -1.0,
    -1.0,
    -1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
    -1.0,
)


def _require_a100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (8, 0):
        pytest.skip("an exact SM80 GPU is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def _reference(
    pair_weights: torch.Tensor,
    node_features: torch.Tensor,
    pair_edge_features: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    descriptor: str,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    spec = forward_spec_for_descriptor(descriptor, channels)
    parity = pair_edge_features.new_tensor(SPHERICAL_HARMONIC_PARITY)
    directed_edge = torch.cat(
        (pair_edge_features, pair_edge_features * parity),
        dim=0,
    )
    pair_ids = torch.arange(
        pair_weights.shape[0],
        dtype=torch.int64,
        device=pair_weights.device,
    ).repeat(2)
    source_node = node_features.index_select(0, sender.to(torch.int64))
    directed_weight = pair_weights.index_select(0, pair_ids)
    output = node_features.new_zeros((node_features.shape[0], spec.output_width))
    for path in spec.paths:
        node_slice = slice(path.node * spec.channels, (path.node + 1) * spec.channels)
        weight_slice = slice(
            path.weight * spec.channels,
            (path.weight + 1) * spec.channels,
        )
        output_slice = slice(
            path.output * spec.channels,
            (path.output + 1) * spec.channels,
        )
        contribution = (
            directed_weight[:, weight_slice]
            * source_node[:, node_slice]
            * directed_edge[:, path.edge : path.edge + 1]
            * float(path.coefficient)
        )
        output[:, output_slice].index_add_(0, receiver.to(torch.int64), contribution)
    gradients = torch.autograd.grad(
        output,
        (pair_weights, node_features, pair_edge_features),
        grad_output,
    )
    return output, gradients[0], gradients[1], gradients[2]


@pytest.mark.cuda
@pytest.mark.exact_capability(8, 0)
@pytest.mark.parametrize(
    ("descriptor", "channels"),
    (
        ("simple_l3_c96", 96),
        ("simple_l3_c128", 128),
        ("mixed_l3_c128", 128),
    ),
)
def test_direct_pair_features_match_reference_and_reuse_dynamic_artifacts(
    descriptor: str,
    channels: int,
) -> None:
    """Run A/B/A graph sizes through one exact-SM80 artifact per operation."""
    device = _require_a100()
    spec = forward_spec_for_descriptor(descriptor, channels)
    caches = (
        pair_forward_cute._get_compiled,
        pair_backward_cute._get_pair_compiled,
        pair_weight_cute._get_compiled,
    )
    torch.cuda.synchronize(device)
    for cache in caches:
        cache.clear()

    for nodes, pairs, seed in (
        (9, 19, 91 + channels),
        (13, 27, 101 + channels),
        (9, 19, 91 + channels),
    ):
        generator = torch.Generator(device=device).manual_seed(seed)

        def values(
            *shape: int,
            requires_grad: bool = False,
            generator: torch.Generator = generator,
        ) -> torch.Tensor:
            return (
                (
                    0.125
                    * torch.randn(
                        shape,
                        generator=generator,
                        device=device,
                        dtype=torch.float32,
                    )
                )
                .contiguous()
                .requires_grad_(requires_grad)
            )

        forward_sender = torch.randint(
            nodes,
            (pairs,),
            generator=generator,
            device=device,
            dtype=torch.int32,
        )
        forward_receiver = torch.randint(
            nodes,
            (pairs,),
            generator=generator,
            device=device,
            dtype=torch.int32,
        )
        sender = torch.cat((forward_sender, forward_receiver)).contiguous()
        receiver = torch.cat((forward_receiver, forward_sender)).contiguous()
        mapping = torch.arange(pairs, device=device, dtype=torch.int32).repeat(2)
        pair_weights = values(pairs, spec.weight_width, requires_grad=True)
        node_features = values(nodes, spec.node_width, requires_grad=True)
        pair_edge = values(pairs, spec.edge_width, requires_grad=True)
        grad_output = values(nodes, spec.output_width)
        expected = _reference(
            pair_weights,
            node_features,
            pair_edge,
            sender,
            receiver,
            grad_output,
            descriptor=descriptor,
            channels=channels,
        )
        row_ptr, edge_ids = build_receiver_csr_scatter_add(receiver, node_count=nodes)
        actual_output = pair_feature_tensor_product_forward(
            pair_weights.detach(),
            node_features.detach(),
            pair_edge.detach(),
            sender,
            mapping,
            row_ptr,
            edge_ids,
            descriptor,
            channels,
        )
        actual_weight = pair_feature_weight_vjp(
            grad_output,
            node_features.detach(),
            pair_edge.detach(),
            sender,
            receiver,
            descriptor,
            channels,
        )
        vjp_inputs = (
            grad_output,
            pair_weights.detach(),
            node_features.detach(),
            pair_edge.detach(),
            sender,
            receiver,
            descriptor,
            channels,
        )
        actual_node, actual_edge = pair_feature_node_edge_vjp(*vjp_inputs)
        edge_only = pair_feature_edge_vjp(*vjp_inputs)
        torch.cuda.synchronize(device)

        torch.testing.assert_close(actual_output, expected[0], rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(actual_weight, expected[1], rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(actual_node, expected[2], rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(actual_edge, expected[3], rtol=5e-5, atol=5e-5)
        torch.testing.assert_close(edge_only, expected[3], rtol=5e-5, atol=5e-5)

    # One forward, two backward signatures (with/without dNode), one weight VJP.
    assert tuple(cache.cache_info().currsize for cache in caches) == (1, 2, 1)
