# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM90 numerical and dynamic-graph tests for production tensor products."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
    descriptor_spec as pair_weight_spec_for_descriptor,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
    pair_weight_vjp_descriptor,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.reference import (
    pair_weight_vjp_reference,
)
from nvalchemi_models.models.mace._kernels.tensor_product import backward as _backward_cute
from nvalchemi_models.models.mace._kernels.tensor_product import (
    build_receiver_csr_scatter_add,
    fastf32_tensor_product_forward,
    fastf32_tensor_product_node_edge_vjp,
)
from nvalchemi_models.models.mace._kernels.tensor_product import forward as _forward_cute
from nvalchemi_models.models.mace._kernels.tensor_product.specs import (
    EdgeOwnedVJPSpec,
    InteractionForwardSpec,
    forward_spec_for_descriptor,
    vjp_spec_for_descriptor,
)

_ARCHITECTURE_CASES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)

pytestmark = pytest.mark.cuda


@pytest.fixture(params=_ARCHITECTURE_CASES)
def tensor_product_device(request: pytest.FixtureRequest) -> torch.device:
    """Select one exact architecture supported by strict-FP32 TP kernels."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    expected_capability = request.param
    if capability != expected_capability:
        pytest.skip(
            f"requires exact sm_{expected_capability[0]}{expected_capability[1]}, "
            f"found sm_{capability[0]}{capability[1]}"
        )
    return device


@dataclass(frozen=True, slots=True)
class _GraphOperands:
    """One exact-size reciprocal graph and its strict-FP32 operands."""

    pair_weights: torch.Tensor
    node_features: torch.Tensor
    edge_features: torch.Tensor
    grad_output: torch.Tensor
    sender: torch.Tensor
    receiver: torch.Tensor
    directed_to_pair: torch.Tensor

    @property
    def node_count(self) -> int:
        return self.node_features.shape[0]

    @property
    def edge_count(self) -> int:
        return self.edge_features.shape[0]

    @property
    def pair_count(self) -> int:
        return self.pair_weights.shape[0]


def _reciprocal_operands(
    node_count: int,
    pair_count: int,
    *,
    spec: EdgeOwnedVJPSpec,
    seed: int,
) -> _GraphOperands:
    """Build pair-major ``[forward P][reverse P]`` rows without padding."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)

    def values(*shape: int) -> torch.Tensor:
        return (
            0.125
            * torch.randn(
                *shape,
                generator=generator,
                dtype=torch.float32,
                device=device,
            )
        ).contiguous()

    forward_sender = torch.randint(
        node_count,
        (pair_count,),
        generator=generator,
        dtype=torch.int32,
        device=device,
    )
    forward_receiver = torch.randint(
        node_count,
        (pair_count,),
        generator=generator,
        dtype=torch.int32,
        device=device,
    )
    sender = torch.cat((forward_sender, forward_receiver)).contiguous()
    receiver = torch.cat((forward_receiver, forward_sender)).contiguous()
    directed_to_pair = torch.arange(
        pair_count,
        dtype=torch.int32,
        device=device,
    ).repeat(2)
    return _GraphOperands(
        pair_weights=values(pair_count, spec.weight_width),
        node_features=values(node_count, spec.node_width),
        edge_features=values(2 * pair_count, spec.edge_width),
        grad_output=values(node_count, spec.output_width),
        sender=sender,
        receiver=receiver,
        directed_to_pair=directed_to_pair,
    )


def _forward_reference(
    operands: _GraphOperands,
    *,
    spec: InteractionForwardSpec,
) -> torch.Tensor:
    """Evaluate the production descriptor as transparent FP32 PyTorch algebra."""
    source_node = operands.node_features.index_select(
        0,
        operands.sender.to(torch.int64),
    )
    edge_weight = operands.pair_weights.index_select(
        0,
        operands.directed_to_pair.to(torch.int64),
    )
    receiver = operands.receiver.to(torch.int64)
    output = operands.node_features.new_zeros((operands.node_count, spec.output_width))

    for path in spec.paths:
        node_slice = slice(
            path.node * spec.channels,
            (path.node + 1) * spec.channels,
        )
        weight_slice = slice(
            path.weight * spec.channels,
            (path.weight + 1) * spec.channels,
        )
        output_slice = slice(
            path.output * spec.channels,
            (path.output + 1) * spec.channels,
        )
        contribution = (
            edge_weight[:, weight_slice]
            * source_node[:, node_slice]
            * operands.edge_features[:, path.edge : path.edge + 1]
            * float(path.coefficient)
        )
        output[:, output_slice].index_add_(0, receiver, contribution)
    return output


def _node_edge_vjp_reference(
    operands: _GraphOperands,
    *,
    spec: EdgeOwnedVJPSpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate production ``(dNode, dSH)`` as readable FP32 PyTorch algebra."""
    sender = operands.sender.to(torch.int64)
    receiver = operands.receiver.to(torch.int64)
    source_node = operands.node_features.index_select(0, sender)
    receiver_grad = operands.grad_output.index_select(0, receiver)
    edge_weight = operands.pair_weights.index_select(
        0,
        operands.directed_to_pair.to(torch.int64),
    )
    grad_node = torch.zeros_like(operands.node_features)
    grad_edge = torch.zeros_like(operands.edge_features)

    for path in spec.paths:
        weight_slice = slice(
            path.weight * spec.channels,
            (path.weight + 1) * spec.channels,
        )
        node_slice = slice(
            path.node * spec.channels,
            (path.node + 1) * spec.channels,
        )
        output_slice = slice(
            path.output * spec.channels,
            (path.output + 1) * spec.channels,
        )
        channel_factor = (
            float(path.coefficient) * edge_weight[:, weight_slice] * receiver_grad[:, output_slice]
        )
        grad_node[:, node_slice].index_add_(
            0,
            sender,
            channel_factor * operands.edge_features[:, path.edge : path.edge + 1],
        )
        grad_edge[:, path.edge].add_(torch.sum(channel_factor * source_node[:, node_slice], dim=1))
    return grad_node, grad_edge


def _run_and_check_exact_graph(
    operands: _GraphOperands,
    *,
    descriptor: str,
    channels: int,
) -> None:
    """Check forward and all three operand VJPs with exact runtime row counts."""
    forward_spec = forward_spec_for_descriptor(descriptor, channels)
    backward_spec = vjp_spec_for_descriptor(descriptor, channels)
    row_ptr, edge_ids = build_receiver_csr_scatter_add(
        operands.receiver,
        node_count=operands.node_count,
    )

    expected_forward = _forward_reference(operands, spec=forward_spec)
    actual_forward = fastf32_tensor_product_forward(
        operands.pair_weights,
        operands.node_features,
        operands.edge_features,
        operands.sender,
        operands.directed_to_pair,
        row_ptr,
        edge_ids,
        descriptor,
        channels,
    )
    expected_node, expected_edge = _node_edge_vjp_reference(
        operands,
        spec=backward_spec,
    )
    actual_node, actual_edge = fastf32_tensor_product_node_edge_vjp(
        operands.grad_output,
        operands.pair_weights,
        operands.node_features,
        operands.edge_features,
        operands.sender,
        operands.receiver,
        operands.directed_to_pair,
        descriptor,
        channels,
    )
    pair_spec = pair_weight_spec_for_descriptor(descriptor, channels)
    expected_pair = pair_weight_vjp_reference(
        operands.grad_output,
        operands.node_features,
        operands.edge_features,
        operands.sender,
        operands.receiver,
        pair_spec,
    )
    actual_pair = pair_weight_vjp_descriptor(
        operands.grad_output,
        operands.node_features,
        operands.edge_features,
        operands.sender,
        operands.receiver,
        descriptor,
        channels,
    )
    torch.cuda.synchronize()

    # Every public result has the real N, E, or P extent. No capacity rows are
    # accepted by the oracle or hidden in a caller-owned padded output.
    assert row_ptr.shape == (operands.node_count + 1,)
    assert edge_ids.shape == (operands.edge_count,)
    assert actual_forward.shape == (operands.node_count, forward_spec.output_width)
    assert actual_node.shape == (operands.node_count, backward_spec.node_width)
    assert actual_edge.shape == (operands.edge_count, backward_spec.edge_width)
    assert actual_pair.shape == (operands.pair_count, backward_spec.weight_width)

    torch.testing.assert_close(actual_forward, expected_forward, rtol=5.0e-5, atol=5.0e-5)
    torch.testing.assert_close(actual_node, expected_node, rtol=5.0e-5, atol=5.0e-5)
    torch.testing.assert_close(actual_edge, expected_edge, rtol=5.0e-5, atol=5.0e-5)
    torch.testing.assert_close(actual_pair, expected_pair, rtol=3.0e-5, atol=3.0e-5)


@pytest.mark.parametrize(
    ("descriptor", "channels"),
    (
        ("simple_l3_c96", 96),
        ("simple_l3_c128", 128),
        ("mixed_l3_c128", 128),
    ),
    ids=("simple-c96", "simple-c128", "mixed-c128"),
)
def test_complete_tensor_product_matches_reference_across_dynamic_graphs(
    descriptor: str,
    channels: int,
    tensor_product_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse one artifact after N, E, P, endpoints, and input values all change."""
    torch.cuda.synchronize(tensor_product_device)

    def observe(get, seen):
        def lookup(key):
            seen.add(key.descriptor[0])
            return get(key)

        return lookup

    forward = _forward_cute._get_compiled
    backward = _backward_cute._get_compiled
    forward.clear()
    backward.clear()
    forward_descriptors = set()
    backward_descriptors = set()
    monkeypatch.setattr(_forward_cute, "_get_compiled", observe(forward, forward_descriptors))
    monkeypatch.setattr(_backward_cute, "_get_compiled", observe(backward, backward_descriptors))

    # Both graphs have irregular, non-tile-aligned sizes. The second graph is
    # independently generated, so it changes topology as well as every extent.
    for node_count, pair_count, seed in (
        (9, 19, 20260920 + channels),
        (13, 27, 20260921 + channels),
    ):
        operands = _reciprocal_operands(
            node_count,
            pair_count,
            spec=vjp_spec_for_descriptor(descriptor, channels),
            seed=seed,
        )
        _run_and_check_exact_graph(
            operands,
            descriptor=descriptor,
            channels=channels,
        )

        assert forward.cache_info().currsize == backward.cache_info().currsize == 1
        assert forward_descriptors == backward_descriptors == {descriptor}
