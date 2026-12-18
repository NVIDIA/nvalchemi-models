# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed COO test models and specialized owners for execution and composition."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
from torch import nn

from nvalchemi_models.execution import (
    DerivativeSupport,
    TransformSupport,
    _OperationBinding,
    _OperationCandidate,
    prepare_execution,
)
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)


@dataclass(frozen=True)
class _GeometryConstruction:
    """Version marker used to reconstruct the COO derivative fixture."""

    version: int = 1


class _ChargeEnergy(nn.Module):
    """Add differentiable predicted-charge pair energy for a two-atom fixture."""

    def forward(self, batch, geometry, outputs):
        del batch
        distance = torch.linalg.vector_norm(geometry.positions[1] - geometry.positions[0])
        return {"energy": (outputs["charges"][0] * outputs["charges"][1] / distance).reshape(1, 1)}


class _GeometryToyModel(nn.Module):
    """Typed COO energy fixture for complete prepared derivative runners."""

    def __init__(self) -> None:
        """Initialize a trainable quadratic energy with an uncopied default buffer."""
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("offset", torch.tensor(0.5), persistent=False)
        self._spec = ModelSpec(
            representation=RepresentationSpec(name="pair", assumptions=()),
            neighbors=(
                NeighborSpec(
                    name="pairs",
                    layout="coo",
                    cutoff=5.0,
                    direction="receiver_minus_sender",
                    shifts="lattice_or_cartesian",
                    padding="none",
                ),
            ),
            required_inputs=frozenset(
                {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors"}
            ),
            optional_inputs=frozenset({"edge_distances"}),
            tensors={
                "atomic_numbers": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
                ),
                "batch_idx": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="graph_index", unit=None
                ),
                "batch_ptr": TensorSpec(
                    shape="[B+1]", native_dtype=torch.int32, quantity="graph_pointer", unit=None
                ),
                "edge_index": TensorSpec(
                    shape="[2,E]", native_dtype=torch.int32, quantity="edge_index", unit=None
                ),
                "edge_vectors": TensorSpec(
                    shape="[E,3]",
                    native_dtype=torch.float32,
                    quantity="edge_vector",
                    unit="Angstrom",
                ),
                "edge_distances": TensorSpec(
                    shape="[E]",
                    native_dtype=torch.float32,
                    quantity="edge_distance",
                    unit="Angstrom",
                ),
            },
            conditioning={},
            outputs={
                "energy": DirectOutput(
                    tensor=TensorSpec(
                        shape="[B,1]", native_dtype=torch.float32, quantity="energy", unit="eV"
                    )
                ),
                "forces": ForcesFromEnergy(),
            },
        )
        self._derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=True,
            force_stress_parameter_gradients=True,
        )
        self._transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=False,
        )

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable COO energy/force contract."""
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Declare first input adjoints and parameter-gradient support."""
        return self._derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Declare compilation support for complete derivative factories."""
        return self._transforms

    @classmethod
    def from_construction(
        cls,
        construction: _GeometryConstruction,
        *,
        device: torch.device | None = None,
        validate_inputs: bool = False,
    ) -> _GeometryToyModel:
        """Rebuild the same typed pair-energy model for specialized state."""
        if construction.version != 1:
            raise ValueError("unsupported geometry construction")
        del validate_inputs
        model = cls()
        return model if device is None else model.to(device=device)

    def export_construction(self) -> _GeometryConstruction:
        """Export the versioned construction needed by specialized execution."""
        return _GeometryConstruction()

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Reject incomplete prepared COO mappings."""
        del check_values
        missing = self.spec.required_inputs - inputs.keys()
        if missing:
            raise ValueError(f"prepared geometry inputs are missing: {sorted(missing)}")

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Return a quadratic COO energy whose coordinate derivative is nonzero."""
        if halo is not None:
            raise ValueError("halo is unsupported")
        energy = self.scale * inputs["edge_vectors"].square().sum() + self.offset
        return {"energy": energy.reshape(1, 1)}


class _OptimizedModel(_GeometryToyModel):
    """Native source whose private snapshot can build static packs."""

    def __init__(self):
        super().__init__()
        self._spec = replace(
            self.spec,
            tensors={
                name: replace(tensor, convertible_dtypes=("int",))
                if name in {"batch_idx", "batch_ptr", "edge_index"}
                else tensor
                for name, tensor in self.spec.tensors.items()
            },
            outputs={**self.spec.outputs, "stress": StressFromEnergy()},
        )

    def _prepare_optimized_execution(self, *, example_inputs):
        torch.rand(1)  # Setup must not advance application RNG streams.
        return _StaticOwner(self)


class _StaticOwner(nn.Module):
    """Read-only packs shared by independent predictor owners."""

    compilation = False

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.spec = model.spec
        self.canonical_derivatives = model.canonical_derivatives
        self.canonical_transforms = replace(
            model.canonical_transforms,
            compilation=self.compilation,
            fullgraph_forward_required=self.compilation,
            fullgraph_derivatives_required=self.compilation,
        )

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _bind_optimized_execution(self, *, example_batch, request):
        torch.rand(1)
        if example_batch.get("fail_binding", False):
            raise ValueError("synthetic binding failure")
        return _BoundOwner(self, example_batch)


class _BoundOwner(nn.Module):
    """Registered numerics plus predictor-local input guard state."""

    def __init__(self, packs, batch):
        super().__init__()
        self.packs = packs
        self.spec = packs.spec
        self.canonical_derivatives = packs.canonical_derivatives
        self.canonical_transforms = packs.canonical_transforms
        self.register_buffer("species", batch["atomic_numbers"].clone())
        self.scale_version = packs.model.scale._version
        self.checked_batches = 0
        self.reject_independent = False

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.packs.validate_prepared_inputs(inputs, check_values=check_values)

    def __deepcopy__(self, memo):
        duplicate = type(self).__new__(type(self))
        memo[id(self)] = duplicate
        duplicate.__dict__.update(copy.deepcopy(self.__dict__, memo))
        duplicate.scale_version = duplicate.packs.model.scale._version
        return duplicate

    def _validate_optimized_state(self):
        if self.packs.model.scale._version != self.scale_version:
            raise RuntimeError("packed weights changed")

    def _validate_optimized_batch(self, batch):
        self.checked_batches += 1
        if not torch.equal(batch["atomic_numbers"], self.species):
            raise ValueError("bound species changed")
        if self.reject_independent and ("edge_vectors" in batch or "edge_distances" in batch):
            raise ValueError("this family requires positions")
        if batch["edge_index"].numel() and bool((batch["edge_index"] > 100).any()):
            raise ValueError("invalid raw edge indices")

    def _prepare_optimized_batch(self, batch):
        # Non-idempotent transformation proves it runs once, before geometry.
        transformed = dict(batch)
        transformed["edge_index"] = torch.cat((batch["edge_index"], batch["edge_index"]), dim=1)
        for name in ("edge_shifts", "edge_vectors", "edge_distances"):
            if name in batch:
                transformed[name] = torch.cat((batch[name], batch[name]), dim=0)
        return transformed

    def _energy(self, inputs):
        return self.packs.model(inputs)

    def _build_execution_operations(self, *, mode, state, example_inputs):
        return (
            _OperationBinding(
                path="energy",
                canonical_name="native",
                canonical=self._energy,
                alternatives=(
                    _OperationCandidate(
                        name="toy.optimized",
                        operation=self._energy,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                        numerical_policy="toy-fp32",
                        restrictions=("fixed species",),
                    ),
                ),
            ),
        )

    def _forward_with_operations(self, inputs, *, operation_table, halo=None):
        return operation_table["energy"](inputs)


def _batch(species=1, *, index_dtype=torch.int64):
    return {
        "atomic_numbers": torch.tensor([species, species], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=index_dtype),
        "batch_ptr": torch.tensor([0, 2], dtype=index_dtype),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=index_dtype),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }


def _execution():
    return prepare_execution(_OptimizedModel().eval(), mode="optimized", state="specialized")
