# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autograd contracts for the production MACE FastF32 tensor product."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.mace._kernels.tensor_product import autograd, reciprocal_features


def test_frozen_node_features_skip_node_vjp(monkeypatch: pytest.MonkeyPatch) -> None:
    """The species-only input needs pair and edge derivatives, but no node reduction."""
    weights = torch.ones((2, 4), requires_grad=True)
    nodes = torch.ones((3, 2))
    edges = torch.ones((2, 3), requires_grad=True)
    sender = torch.tensor([0, 1, 1, 2], dtype=torch.int32)
    receiver = torch.tensor([1, 2, 0, 1], dtype=torch.int32)

    def unexpected_node_gradient(*_args: object) -> None:
        pytest.fail("frozen nodes must not launch the combined node/edge VJP")

    monkeypatch.setattr(reciprocal_features, "pair_feature_node_edge_vjp", unexpected_node_gradient)
    monkeypatch.setattr(
        reciprocal_features, "pair_feature_edge_vjp", lambda *_: torch.full_like(edges, 2.0)
    )
    monkeypatch.setattr(
        reciprocal_features, "pair_feature_weight_vjp", lambda *_: torch.full_like(weights, 3.0)
    )
    output = reciprocal_features.PairFeatureTensorProductGradientBridge.apply(
        torch.zeros((3, 5)), weights, nodes, edges, sender, receiver, "simple_l3_c128", 128
    )
    output.sum().backward()
    torch.testing.assert_close(weights.grad, torch.full_like(weights, 3.0))
    torch.testing.assert_close(edges.grad, torch.full_like(edges, 2.0))


def test_bridge_routes_each_operand_gradient_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replace the opaque forward's full backward without reaching raw output."""
    generator = torch.Generator().manual_seed(1701)
    raw_output = torch.randn((3, 5), generator=generator, requires_grad=True)
    pair_weights = torch.randn((2, 7), generator=generator, requires_grad=True)
    node_features = torch.randn((3, 4), generator=generator, requires_grad=True)
    edge_features = torch.randn((4, 6), generator=generator, requires_grad=True)
    sender = torch.tensor((0, 1, 2, 0), dtype=torch.int32)
    receiver = torch.tensor((1, 2, 0, 2), dtype=torch.int32)
    directed_to_pair = torch.tensor((0, 1, 0, 1), dtype=torch.int32)
    output_adjoint = torch.randn(raw_output.shape, generator=generator)
    expected_pair = torch.full_like(pair_weights, 2.0)
    expected_node = torch.full_like(node_features, 3.0)
    expected_edge = torch.full_like(edge_features, 4.0)
    weight_calls: list[tuple[object, ...]] = []
    node_edge_calls: list[tuple[object, ...]] = []

    def fake_pair_weight_vjp(*args: object) -> torch.Tensor:
        weight_calls.append(args)
        return expected_pair

    def fake_node_edge_vjp(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
        node_edge_calls.append(args)
        return expected_node, expected_edge

    monkeypatch.setattr(autograd, "pair_weight_vjp_descriptor", fake_pair_weight_vjp)
    monkeypatch.setattr(
        autograd,
        "fastf32_tensor_product_node_edge_vjp",
        fake_node_edge_vjp,
    )

    output = autograd.FastF32TensorProductGradientBridge.apply(
        raw_output,
        pair_weights,
        node_features,
        edge_features,
        sender,
        receiver,
        directed_to_pair,
        "mixed_l3_c128",
        128,
    )
    output.backward(output_adjoint)

    assert len(weight_calls) == 1
    assert len(node_edge_calls) == 1
    weight_args = weight_calls[0]
    node_edge_args = node_edge_calls[0]

    # Both VJPs must consume the same detached dY and saved live graph tensors.
    assert weight_args[0] is node_edge_args[0]
    assert isinstance(weight_args[0], torch.Tensor)
    assert not weight_args[0].requires_grad
    torch.testing.assert_close(weight_args[0], output_adjoint)
    for actual, expected in zip(
        weight_args[1:5],
        node_edge_args[2:6],
        strict=True,
    ):
        assert isinstance(actual, torch.Tensor)
        assert isinstance(expected, torch.Tensor)
        assert actual.data_ptr() == expected.data_ptr()
    assert weight_args[5:] == ("mixed_l3_c128", 128)
    for actual, expected in zip(
        node_edge_args[1:7],
        (
            pair_weights,
            node_features,
            edge_features,
            sender,
            receiver,
            directed_to_pair,
        ),
        strict=True,
    ):
        assert isinstance(actual, torch.Tensor)
        assert actual.data_ptr() == expected.data_ptr()
    assert node_edge_args[7:] == ("mixed_l3_c128", 128)
    assert all(
        isinstance(value, torch.Tensor) and not value.requires_grad for value in node_edge_args[1:4]
    )

    # These are the first four backward return slots: raw, weights, nodes, edges.
    assert raw_output.grad is None
    torch.testing.assert_close(pair_weights.grad, expected_pair)
    torch.testing.assert_close(node_features.grad, expected_node)
    torch.testing.assert_close(edge_features.grad, expected_edge)


def test_bridge_is_once_differentiable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A force VJP is intentionally a terminal first derivative."""
    raw_output = torch.randn((2, 2), requires_grad=True)
    pair_weights = torch.randn((1, 3), requires_grad=True)
    node_features = torch.randn((2, 4), requires_grad=True)
    edge_features = torch.randn((2, 5), requires_grad=True)
    sender = torch.tensor((0, 1), dtype=torch.int32)
    receiver = torch.tensor((1, 0), dtype=torch.int32)
    directed_to_pair = torch.tensor((0, 0), dtype=torch.int32)

    def fake_pair_weight_vjp(
        grad_output: torch.Tensor,
        *_args: object,
    ) -> torch.Tensor:
        return grad_output.sum().expand_as(pair_weights)

    def fake_node_edge_vjp(
        grad_output: torch.Tensor,
        *_args: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            grad_output.sum().expand_as(node_features),
            grad_output.sum().expand_as(edge_features),
        )

    monkeypatch.setattr(autograd, "pair_weight_vjp_descriptor", fake_pair_weight_vjp)
    monkeypatch.setattr(
        autograd,
        "fastf32_tensor_product_node_edge_vjp",
        fake_node_edge_vjp,
    )

    output = autograd.FastF32TensorProductGradientBridge.apply(
        raw_output,
        pair_weights,
        node_features,
        edge_features,
        sender,
        receiver,
        directed_to_pair,
        "simple_l3_c96",
        96,
    )
    (first_derivative,) = torch.autograd.grad(
        output.square().sum(),
        (pair_weights,),
        create_graph=True,
    )

    assert first_derivative.requires_grad
    with pytest.raises(RuntimeError, match="once_differentiable"):
        first_derivative.sum().backward()
