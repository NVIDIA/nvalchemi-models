# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small learnable anisotropic edge energy used only for runtime contracts."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)


class AnalyticalEdgeEnergy(nn.Module):
    """Weighted quadratic-plus-quartic energy with three live scalar parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.7, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(0.04, dtype=torch.float32))
        self.c = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose live parameters in the low-level runtime's explicit state tuple."""
        return (self.a, self.b, self.c)

    @staticmethod
    def energy_call(
        *,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        shifts: torch.Tensor,
        batch: torch.Tensor,
        batch_ptr: torch.Tensor,
        num_graphs: int,
        edge_vectors: torch.Tensor,
        edge_distances: torch.Tensor,
        state_tensors: tuple[torch.Tensor, ...],
        edge_weights: torch.Tensor,
    ) -> torch.Tensor:
        del atomic_numbers, positions, shifts
        a, b, c = state_tensors
        vectors = edge_vectors
        distances = edge_distances
        weights = edge_weights
        matrix = torch.tensor(
            ((1.5, 0.25, -0.15), (0.25, 0.9, 0.2), (-0.15, 0.2, 1.2)),
            dtype=vectors.dtype,
            device=vectors.device,
        )
        quadratic = torch.einsum("ei,ij,ej->e", vectors, matrix, vectors)
        edge_energy = weights * (0.5 * a * quadratic + 0.25 * b * distances.pow(4))
        edge_system = batch.index_select(0, edge_index[0].to(torch.long)).to(torch.long)
        energy = torch.zeros((num_graphs,), dtype=torch.float64, device=vectors.device)
        energy.index_add_(0, edge_system, edge_energy.to(torch.float64))
        counts = (batch_ptr[1:] - batch_ptr[:-1]).to(c.dtype)
        atomic_energy = c * counts
        return energy + atomic_energy.to(torch.float64)


def fresh_analytical_energy_call(**kwargs: Any) -> torch.Tensor:
    """Functional entry point for tests that pass explicit state tensors."""
    return AnalyticalEdgeEnergy.energy_call(**kwargs)


_ANALYTICAL_TENSORS = {
    "atomic_numbers": TensorSpec(
        shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
    ),
    "batch_idx": TensorSpec(
        shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
    ),
    "batch_ptr": TensorSpec(
        shape="[B+1]", native_dtype=torch.int32, quantity="system_pointer", unit=None
    ),
    "edge_index": TensorSpec(
        shape="[2,E]", native_dtype=torch.int32, quantity="edge_index", unit=None
    ),
    "edge_vectors": TensorSpec(
        shape="[E,3]", native_dtype=torch.float32, quantity="edge_vector", unit="Angstrom"
    ),
    "edge_weights": TensorSpec(
        shape="[E]", native_dtype=torch.float32, quantity="edge_weight", unit=None
    ),
    "edge_distances": TensorSpec(
        shape="[E]", native_dtype=torch.float32, quantity="edge_distance", unit="Angstrom"
    ),
}
_ANALYTICAL_ENERGY = TensorSpec(
    shape="[B,1]", native_dtype=torch.float64, quantity="energy", unit="eV"
)
_ANALYTICAL_SPEC = ModelSpec(
    representation=RepresentationSpec(name="ordinary", assumptions=()),
    neighbors=(
        NeighborSpec(
            name="pairs",
            layout="coo",
            cutoff=6.0,
            direction="receiver_minus_sender",
            shifts="lattice_or_cartesian",
            padding="none",
        ),
    ),
    required_inputs=frozenset(
        {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors", "edge_weights"}
    ),
    optional_inputs=frozenset({"edge_distances"}),
    tensors=_ANALYTICAL_TENSORS,
    conditioning={},
    outputs={
        "energy": DirectOutput(tensor=_ANALYTICAL_ENERGY),
        "forces": ForcesFromEnergy(),
        "stress": StressFromEnergy(),
    },
)


class AnalyticalPotential(nn.Module):
    """Expose the analytical energy fixture through Models' public runner contract.

    Parameters
    ----------
    validate_inputs : bool, default False
        Enable supplied-distance and geometry diagnostics at the public runner
        boundary.
    """

    spec = _ANALYTICAL_SPEC
    canonical_derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=True,
        parameter_gradients=True,
        force_stress_parameter_gradients=True,
    )
    canonical_transforms = TransformSupport(
        dynamic_fx=True,
        compilation=True,
        halo=False,
        fullgraph_forward_required=True,
        fullgraph_derivatives_required=True,
    )

    def __init__(self, *, validate_inputs: bool = False) -> None:
        """Initialize the fixture model and its live scale buffer."""
        super().__init__()
        self.energy = AnalyticalEdgeEnergy()
        self.register_buffer("energy_scale", torch.tensor(1.0, dtype=torch.float32))
        self.validate_inputs = validate_inputs

    @property
    def a(self) -> nn.Parameter:
        """Return the live quadratic energy coefficient."""
        return self.energy.a

    @property
    def b(self) -> nn.Parameter:
        """Return the live quartic energy coefficient."""
        return self.energy.b

    @property
    def c(self) -> nn.Parameter:
        """Return the live per-atom energy coefficient."""
        return self.energy.c

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return the three live trainable coefficients in the oracle order."""
        return self.energy.state_tensors()

    def validate_prepared_inputs(
        self, inputs: dict[str, torch.Tensor], *, check_values: bool
    ) -> None:
        """Validate the fixture's tensor-only prepared input mapping."""
        del check_values
        missing = self.spec.required_inputs - inputs.keys()
        unknown = inputs.keys() - (self.spec.required_inputs | self.spec.optional_inputs)
        if missing or unknown:
            raise ValueError(
                f"analytical prepared inputs mismatch; missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}"
            )

    def forward(
        self, inputs: dict[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        """Evaluate analytical energy from a prepared public geometry mapping.

        Parameters
        ----------
        inputs : dict of str to torch.Tensor
            Prepared COO fields including ``edge_vectors [E,3]`` in Angstrom.
        halo : object or None, optional
            Unsupported halo context; included to match the public callable shape.

        Returns
        -------
        dict of str to torch.Tensor
            Direct ``energy [B,1]`` in eV.

        Raises
        ------
        ValueError
            If an unsupported halo context is supplied.
        """
        if halo is not None:
            raise ValueError("the analytical test potential does not support halo execution")
        vectors = inputs["edge_vectors"]
        distances = inputs.get("edge_distances")
        if distances is None:
            distances = torch.linalg.vector_norm(vectors, dim=-1)
        empty_positions = vectors.new_empty((0, 3))
        empty_shifts = vectors.new_empty((0, 3))
        energy = fresh_analytical_energy_call(
            atomic_numbers=inputs["atomic_numbers"],
            positions=empty_positions,
            edge_index=inputs["edge_index"],
            shifts=empty_shifts,
            batch=inputs["batch_idx"],
            batch_ptr=inputs["batch_ptr"],
            num_graphs=inputs["batch_ptr"].shape[0] - 1,
            edge_vectors=vectors,
            edge_distances=distances,
            state_tensors=self.state_tensors(),
            edge_weights=inputs["edge_weights"],
        )
        return {"energy": (energy * self.energy_scale).reshape(-1, 1)}
