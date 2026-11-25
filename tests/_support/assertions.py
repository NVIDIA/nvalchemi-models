# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small public-output and gradient assertions shared by family tests."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def assert_outputs_close(
    actual: Mapping[str, torch.Tensor], expected: Mapping[str, torch.Tensor]
) -> None:
    """Compare output names and tensors without imposing family normalization."""
    assert tuple(actual) == tuple(expected)
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name])


def parameter_gradients(model: torch.nn.Module, outputs: Mapping[str, torch.Tensor]):
    """Return energy-loss gradients for the model's trainable parameters."""
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    assert parameters
    return torch.autograd.grad(outputs["energy"].square().sum(), parameters, allow_unused=True)


def assert_gradients_are_meaningful(gradients) -> None:
    """Require at least one finite, nonzero parameter gradient."""
    assert any(
        gradient is not None
        and bool(torch.isfinite(gradient).all())
        and bool(torch.count_nonzero(gradient))
        for gradient in gradients
    )


def assert_gradients_close(actual, expected) -> None:
    """Compare gradient tuples while preserving unused-parameter distinctions."""
    assert len(actual) == len(expected)
    for observed, reference in zip(actual, expected, strict=True):
        if reference is None:
            assert observed is None
        else:
            assert observed is not None
            torch.testing.assert_close(observed, reference)
