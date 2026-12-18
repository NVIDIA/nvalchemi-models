# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise portable AIMNet2-NSE assembly and its differentiable adjoint."""

from __future__ import annotations

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from nvalchemi_models.models.aimnet2._interaction_input import portable_interaction_input
from nvalchemi_models.models.aimnet2._local_environment import scalar_vector_invariants


def _operands(rows, *, features=3, radials=2, vectors=4, dtype=torch.float64):
    generator = torch.Generator().manual_seed(29)

    def tensor(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype, requires_grad=True)

    return (
        tensor(rows, features, radials),
        tensor(rows, features * (radials + vectors)),
        tensor(rows, 2),
        tensor(rows, 2, radials, 4),
        tensor(2, radials, vectors),
    )


def _reference(features, atomic, channels, moments, projection):
    charge_environment = scalar_vector_invariants(moments, projection)
    return torch.cat((features.flatten(start_dim=1), atomic, channels, charge_environment), dim=-1)


@pytest.mark.parametrize("rows", (0, 15))
def test_portable_interaction_input_matches_reference_layout_and_adjoint(rows: int) -> None:
    operands = _operands(rows, features=16, radials=16, vectors=12, dtype=torch.float32)
    expected = _reference(*operands)
    actual = portable_interaction_input(*operands)
    assert actual.shape == (rows, 762)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    cotangent = torch.randn(rows, 1524)[:, ::2]
    actual_gradients = torch.autograd.grad(actual, operands, cotangent)
    expected_gradients = torch.autograd.grad(expected, operands, cotangent)
    torch.testing.assert_close(actual_gradients, expected_gradients)


def test_portable_interaction_input_has_differentiable_adjoint() -> None:
    operands = _operands(2, features=1, radials=2, vectors=1)
    assert torch.autograd.gradcheck(portable_interaction_input, operands)
    assert torch.autograd.gradgradcheck(portable_interaction_input, operands)


@pytest.mark.compile
def test_portable_interaction_input_compiles_symbolic_mixed_derivatives() -> None:
    def derivative(assembly, operands):
        result = assembly(*operands)
        return torch.autograd.grad(result.square().sum(), operands, create_graph=True)

    graph = make_fx(
        lambda *operands: derivative(portable_interaction_input, operands), tracing_mode="symbolic"
    )(*_operands(5))
    forward_op = torch.ops.nvalchemi_models.aimnet2_portable_interaction_input.default
    assert sum(node.target == forward_op for node in graph.graph.nodes) == 1
    compiled = torch.compile(graph, dynamic=True, fullgraph=True)

    for rows in (5, 7):
        operands = _operands(rows)
        actual = compiled(*operands)
        expected = derivative(_reference, operands)
        torch.testing.assert_close(actual, expected)
        # Differentiate the traced first adjoint through Inductor with respect
        # to both operands of the projected charge vectors.
        actual_mixed = torch.autograd.grad(actual[3].square().sum(), operands[4])
        expected_mixed = torch.autograd.grad(expected[3].square().sum(), operands[4])
        torch.testing.assert_close(actual_mixed, expected_mixed)
