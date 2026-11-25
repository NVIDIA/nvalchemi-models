# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Observable contracts for UMA's local indexed linear layer."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from nvalchemi_models.models.uma._layers import IndexedLinear


def test_indexed_linear_selects_one_row_and_matches_input_and_weight_gradients() -> None:
    torch.manual_seed(23)
    layer = IndexedLinear(3, 4, 5)
    values = torch.randn(6, 3, requires_grad=True)
    index = torch.tensor(3, dtype=torch.int32)

    output = layer(values, index)
    expected = F.linear(values, layer.weight[3], layer.bias)
    torch.testing.assert_close(output, expected)

    observed = torch.autograd.grad(
        output.square().sum(), (values, layer.weight, layer.bias), retain_graph=True
    )
    reference = torch.autograd.grad(expected.square().sum(), (values, layer.weight, layer.bias))
    for actual, wanted in zip(observed, reference, strict=True):
        torch.testing.assert_close(actual, wanted)
    torch.testing.assert_close(observed[1][:3], torch.zeros_like(observed[1][:3]))
    torch.testing.assert_close(observed[1][4:], torch.zeros_like(observed[1][4:]))
