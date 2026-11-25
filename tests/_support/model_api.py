# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small public-contract fixtures for geometry and explicit output recipes."""

from __future__ import annotations

import torch

from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)


def tensor(shape: str, quantity: str = "energy", unit: str = "eV") -> TensorSpec:
    """Create a float32 tensor declaration for a public-contract fixture."""
    return TensorSpec(shape=shape, native_dtype=torch.float32, quantity=quantity, unit=unit)


def spec(outputs=None, **kwargs) -> ModelSpec:
    """Build a minimal no-neighbor model spec with optional output overrides."""
    return ModelSpec(
        representation=RepresentationSpec(name="ordinary", assumptions=()),
        neighbors=(),
        required_inputs=frozenset(),
        optional_inputs=frozenset(),
        tensors={},
        conditioning={},
        outputs=outputs
        if outputs is not None
        else {
            "energy": DirectOutput(tensor=tensor("[B,1]")),
            "forces": ForcesFromEnergy(),
            "stress": StressFromEnergy(),
        },
        **kwargs,
    )


def batch(*, dtype=torch.float32, trailing=False) -> dict[str, torch.Tensor]:
    """Return a two-atom periodic COO batch, optionally with an empty final system."""
    return {
        "atomic_numbers": torch.tensor([1, 6], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2, 2] if trailing else [0, 2], dtype=torch.int32),
        "positions": torch.tensor([[0.2, -0.1, 0.3], [1.1, 0.4, -0.2]], dtype=dtype),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "cell": torch.tensor(
            [[[2.0, 0.3, 0.1], [0.2, 2.5, 0.4], [0.1, 0.2, 3.0]]]
            + ([[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]] if trailing else []),
            dtype=dtype,
        ),
        "edge_shifts": torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32),
    }
