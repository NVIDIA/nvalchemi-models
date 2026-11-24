# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled geometry derivatives retain symbolic element-count metadata."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import derive
from nvalchemi_models.geometry import coo_geometry


class _PairEnergy(nn.Module):
    """Expose a trainable pair energy through the shared derivative boundary."""

    def __init__(self) -> None:
        """Register the scalar coefficient whose derivative graph is checked."""
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.7))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return energy and graph-preserving coordinate and strain derivatives."""
        inputs, geometry = coo_geometry(batch, forces=True, stress=True)
        energy = (inputs["edge_vectors"].square().sum() * self.scale).reshape(1, 1)
        return {
            "energy": energy,
            **derive(energy, geometry, forces=True, stress=True, create_graph=True),
        }


def _batch(nodes: int) -> dict[str, torch.Tensor]:
    """Build one periodic ring with a variable number of atoms and edges."""
    indices = torch.arange(nodes, dtype=torch.int32)
    return {
        "atomic_numbers": torch.ones(nodes, dtype=torch.int32),
        "positions": torch.arange(nodes * 3, dtype=torch.float32).reshape(nodes, 3) / 10,
        "batch_idx": torch.zeros(nodes, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, nodes], dtype=torch.int32),
        "edge_index": torch.stack((indices, indices.roll(1))),
        "cell": torch.eye(3).unsqueeze(0) * 4,
        "pbc": torch.ones((1, 3), dtype=torch.bool),
    }


@pytest.mark.compile
def test_compiled_strain_derivatives_preserve_dynamic_sizes_and_parameter_gradients() -> None:
    """Keep fullgraph force/stress values and parameter gradients at changing sizes."""
    model = _PairEnergy()
    # Three atoms exercise the failing size-specialized metadata path.
    compiled = compile_calculation(model, _batch(3), fullgraph=True)
    for nodes in (3, 5):
        batch = _batch(nodes)
        expected = model(batch)
        actual = compiled(batch)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
        expected_loss = sum(value.square().sum() for value in expected.values())
        actual_loss = sum(value.square().sum() for value in actual.values())
        (expected_gradient,) = torch.autograd.grad(expected_loss, model.scale)
        (actual_gradient,) = torch.autograd.grad(actual_loss, model.scale)
        torch.testing.assert_close(actual_gradient, expected_gradient)
