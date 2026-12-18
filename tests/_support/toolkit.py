# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared synthetic model and graph fixtures for optional Toolkit integration tests."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

import torch
from nvalchemi.data import AtomicData

from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.models.aimnet2 import AIMNet2Model
from nvalchemi_models.models.mace import MACEModel
from nvalchemi_models.models.sevennet import SevenNetModel
from nvalchemi_models.models.uma import UMAModel
from nvalchemi_models.specs import (
    ConditioningSpec,
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)
from tests._support.family import FamilyCase


def _to_toolkit(case: FamilyCase, tensors: Mapping[str, torch.Tensor]) -> AtomicData:
    """Encode one canonical fixture as the pinned Toolkit single-system object."""
    values: dict[str, torch.Tensor] = {
        "positions": tensors["positions"],
        "atomic_numbers": tensors["atomic_numbers"].to(torch.int64),
        "cell": tensors["cell"],
        "pbc": torch.tensor(((True, True, True),), device=tensors["positions"].device),
    }
    if case.capabilities.layout == "coo":
        values["neighbor_list"] = tensors["edge_index"].transpose(0, 1).to(torch.int64)
        shifts = tensors.get("edge_shifts")
        if shifts is not None:
            key = "neighbor_list_shifts" if not shifts.is_floating_point() else "shifts"
            values[key] = shifts
    else:
        values["neighbor_matrix"] = tensors["neighbor_matrix"].to(torch.int64)
        values["num_neighbors"] = tensors["num_neighbors"].to(torch.int64)
        shifts = tensors.get("neighbor_matrix_shifts")
        if shifts is not None:
            values["neighbor_matrix_shifts"] = shifts
    for name in ("charge", "spin"):
        if name in tensors:
            values[name] = tensors[name].reshape(1, 1).to(torch.float32)
    if "task_index" in tensors:
        values["task_index"] = tensors["task_index"]
    return AtomicData(**values)


def _toy_spec(family: str, layout: str) -> ModelSpec:
    """Describe a small energy model using the public Models contract records."""
    tensors = {
        "atomic_numbers": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
        ),
        "batch_idx": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
        ),
        "batch_ptr": TensorSpec(
            shape="[B+1]", native_dtype=torch.int32, quantity="atom_offset", unit=None
        ),
    }
    if layout == "coo":
        tensors.update(
            {
                "edge_index": TensorSpec(
                    shape="[2,E]", native_dtype=torch.int32, quantity="atom_index", unit=None
                ),
                "edge_vectors": TensorSpec(
                    shape="[E,3]",
                    native_dtype=torch.float32,
                    quantity="receiver_minus_sender",
                    unit="Angstrom",
                ),
            }
        )
        neighbor = NeighborSpec(
            name="main",
            layout="coo",
            cutoff=3.0,
            direction="receiver_minus_sender",
            shifts="lattice_or_cartesian",
            padding="none",
        )
        required = {"atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "edge_vectors"}
    else:
        tensors.update(
            {
                "neighbor_matrix": TensorSpec(
                    shape="[N,K]",
                    native_dtype=torch.int32,
                    quantity="neighbor_atom_index",
                    unit=None,
                ),
                "num_neighbors": TensorSpec(
                    shape="[N]",
                    native_dtype=torch.int32,
                    quantity="valid_neighbor_count",
                    unit=None,
                ),
                "matrix_vectors": TensorSpec(
                    shape="[N,K,3]",
                    native_dtype=torch.float32,
                    quantity="neighbor_minus_central",
                    unit="Angstrom",
                ),
            }
        )
        neighbor = NeighborSpec(
            name="main",
            layout="matrix",
            cutoff=3.0,
            direction="neighbor_minus_central",
            shifts="lattice_or_cartesian",
            padding="valid_prefix",
        )
        required = {
            "atomic_numbers",
            "batch_idx",
            "batch_ptr",
            "neighbor_matrix",
            "num_neighbors",
            "matrix_vectors",
        }
    conditioning = {}
    for name in ("charge", "spin"):
        if family in {"aimnet2", "uma"}:
            tensors[name] = TensorSpec(
                shape="[B]",
                native_dtype=torch.float32 if family == "aimnet2" else torch.int32,
                quantity=name,
                unit="e" if name == "charge" else None,
                convertible_dtypes=("int", "real") if family == "uma" else (),
            )
            conditioning[name] = ConditioningSpec(
                meaning=f"synthetic {name}",
                omission=(
                    "forbidden" if family == "aimnet2" and name == "charge" else "model_default"
                ),
                domain="finite test values",
            )
            if family == "aimnet2" and name == "charge":
                required.add(name)
    if family == "uma":
        tensors["task_index"] = TensorSpec(
            shape="[]", native_dtype=torch.int32, quantity="task", unit=None
        )
        required.add("task_index")
    return ModelSpec(
        representation=RepresentationSpec(name="synthetic", assumptions=()),
        neighbors=(neighbor,),
        required_inputs=frozenset(required),
        optional_inputs=frozenset(conditioning)
        - frozenset(name for name in conditioning if name in required),
        tensors={name: tensors[name] for name in required | set(conditioning)},
        conditioning=conditioning,
        outputs={
            "energy": DirectOutput(
                tensor=TensorSpec(
                    shape="[B,1]", native_dtype=torch.float32, quantity="energy", unit="eV"
                )
            ),
            "forces": ForcesFromEnergy(),
            "stress": StressFromEnergy(),
        },
    )


class _ToyNative(torch.nn.Module):
    """Methods for concrete-type toy models used by wrapper-boundary checks."""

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
        fullgraph_forward_required=False,
        fullgraph_derivatives_required=False,
    )

    def __init__(self, family: str = "sevennet", layout: str = "coo") -> None:
        torch.nn.Module.__init__(self)
        self.toy_family = family
        self._spec = _toy_spec(family, layout)
        self._config = _ToyConfig(
            num_tasks=2,
            num_public_tasks=2,
            task_names=("task-a", "task-b"),
            charge_min=-2,
            charge_max=2,
            spin_multiplicity_min=1,
            spin_multiplicity_max=4,
        )
        self._validate_input_flag = False
        self.scale = torch.nn.Parameter(torch.tensor(0.7))

    def export_construction(self):
        """Return the toy construction needed by the public snapshot protocol."""
        return (self.toy_family, self.spec.neighbors[0].layout)

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        """Reconstruct independent registered state for ownership checks."""
        result = cls(*construction).to(device)
        result._validate_input_flag = validate_inputs
        return result

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool
    ) -> None:
        """Validate the toy model's public tensor-key contract."""
        del check_values
        missing = self.spec.required_inputs - inputs.keys()
        unknown = inputs.keys() - (self.spec.required_inputs | self.spec.optional_inputs)
        if missing or unknown:
            raise ValueError(
                f"toy prepared inputs mismatch; missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}"
            )

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        """Return graph energies with connected geometry and trainable scale."""
        batch_size = inputs["batch_ptr"].shape[0] - 1
        if "edge_vectors" in inputs:
            edge_index = inputs["edge_index"].to(torch.long)
            edge_values = inputs["edge_vectors"].square().sum(-1)
            groups = inputs["batch_idx"][edge_index[0]].to(torch.long)
            graph_energy = edge_values.new_zeros(batch_size).index_add(0, groups, edge_values)
        else:
            atom_values = inputs["matrix_vectors"].square().sum(dim=(1, 2))
            graph_energy = atom_values.new_zeros(batch_size).index_add(
                0, inputs["batch_idx"].to(torch.long), atom_values
            )
        energy = (self.scale * graph_energy).reshape(batch_size, 1)
        charge = inputs.get("charge")
        if charge is None:
            energy = energy + 0.25
        else:
            energy = energy + charge.reshape(batch_size, 1).to(energy.dtype) * 0.25
        task_index = inputs.get("task_index")
        if task_index is not None:
            energy = energy + task_index.to(energy.dtype).reshape(1, 1) * 0.5
        return {"energy": energy}


class _ToyConfig(SimpleNamespace):
    """Expose the public task-name lookup used by the native UMA config."""

    def task_index(self, name: str) -> int:
        try:
            return self.task_names.index(name)
        except ValueError as error:
            raise ValueError(f"unknown UMA task: {name}") from error


_TOY_ARCHITECTURES = {
    "aimnet2": AIMNet2Model,
    "mace": MACEModel,
    "sevennet": SevenNetModel,
    "uma": UMAModel,
}
_TOY_MODEL_TYPES = {
    family: type(
        f"_Toy{family.title().replace('_', '')}Model",
        (architecture,),
        {
            "__module__": __name__,
            "__init__": _ToyNative.__init__,
            "canonical_derivatives": _ToyNative.canonical_derivatives,
            "export_construction": _ToyNative.export_construction,
            "from_construction": _ToyNative.__dict__["from_construction"],
            "canonical_transforms": _ToyNative.canonical_transforms,
            "validate_prepared_inputs": _ToyNative.validate_prepared_inputs,
            "forward": _ToyNative.forward,
        },
    )
    for family, architecture in _TOY_ARCHITECTURES.items()
}


def _toy_native(family: str = "sevennet", layout: str = "coo") -> torch.nn.Module:
    """Build a cheap fixture satisfying one wrapper's concrete model boundary."""
    return _TOY_MODEL_TYPES[family](family, layout)


def _toy_data(
    *, family: str = "sevennet", layout: str = "coo", charge: torch.Tensor | None = None
) -> AtomicData:
    """Build a single Toolkit graph for the chosen synthetic family boundary."""
    values: dict[str, torch.Tensor] = {
        "positions": torch.tensor(((0.0, 0.0, 0.0), (1.1, 0.3, 0.2)), dtype=torch.float32),
        "atomic_numbers": torch.tensor((1, 8), dtype=torch.int64),
        "cell": torch.eye(3, dtype=torch.float32).mul(8.0).unsqueeze(0),
        "pbc": torch.tensor(((True, True, True),)),
    }
    if layout == "coo":
        values["neighbor_list"] = torch.tensor(((0, 1), (1, 0)), dtype=torch.int32)
        values["neighbor_list_shifts"] = torch.zeros((2, 3), dtype=torch.int32)
    else:
        values["neighbor_matrix"] = torch.tensor(((1,), (0,)), dtype=torch.int32)
        values["num_neighbors"] = torch.ones(2, dtype=torch.int32)
        values["neighbor_matrix_shifts"] = torch.zeros((2, 1, 3), dtype=torch.int32)
    if charge is not None:
        values["charge"] = charge.reshape(1, 1).to(torch.float32)
    if family in {"aimnet2", "uma"} and charge is None:
        if family == "aimnet2":
            values["charge"] = torch.zeros((1, 1), dtype=torch.float32)
    if family == "uma":
        values["task_index"] = torch.tensor(0, dtype=torch.int32)
    return AtomicData(**values)
