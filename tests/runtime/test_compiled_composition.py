# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public composition and live-state contracts for compiled calculations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import pytest
import torch
from torch import nn
from torch._functorch import config as functorch_config
from torch.fx import Graph, GraphModule

import nvalchemi_models.compilation as compilation
import nvalchemi_models.runners as shared_runners
from nvalchemi_models._runtime.compile import _decompose_silu_backward
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import derive, resolve_outputs
from nvalchemi_models.execution import (
    DerivativeSupport,
    TransformSupport,
    _OperationBinding,
    _OperationCandidate,
    prepare_execution,
)
from nvalchemi_models.geometry import GeometryContext, coo_geometry, matrix_geometry
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    StressFromEnergy,
    TensorSpec,
)


def _tensor(shape: str, quantity: str, unit: str | None = None) -> TensorSpec:
    return TensorSpec(shape=shape, native_dtype=torch.float32, quantity=quantity, unit=unit)


def _composition_spec(*, energy_dtype: torch.dtype = torch.float32) -> ModelSpec:
    return ModelSpec(
        representation=RepresentationSpec(name="ordinary", assumptions=()),
        neighbors=(),
        required_inputs=frozenset(
            {"atomic_numbers", "positions", "batch_idx", "batch_ptr", "edge_index"}
        ),
        optional_inputs=frozenset({"cell", "pbc", "edge_shifts"}),
        tensors={
            "atomic_numbers": _tensor("[N]", "atomic number"),
            "positions": _tensor("[N,3]", "position", "angstrom"),
            "batch_idx": _tensor("[N]", "system index"),
            "batch_ptr": _tensor("[B+1]", "system pointer"),
            "edge_index": _tensor("[2,E]", "edge index"),
            "cell": _tensor("[B,3,3]", "cell", "angstrom"),
            "pbc": _tensor("[B,3]", "periodic boundary condition"),
            "edge_shifts": _tensor("[E,3]", "image shift", "angstrom"),
        },
        conditioning={},
        outputs={
            "energy": DirectOutput(
                tensor=TensorSpec(
                    shape="[B,1]", native_dtype=energy_dtype, quantity="energy", unit="eV"
                )
            ),
            "forces": ForcesFromEnergy(),
            "stress": StressFromEnergy(),
        },
    )


def _batch(
    *,
    nodes: int = 4,
    edges: int = 4,
    systems: int = 2,
    width: int = 3,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    device = torch.device(device)
    positions = torch.arange(nodes * 3, device=device, dtype=torch.float32).reshape(nodes, 3)
    positions = positions / max(nodes * 3, 1) + 0.1
    counts = torch.full((systems,), nodes // systems, dtype=torch.int32, device=device)
    counts[: nodes % systems] += 1
    batch_ptr = torch.cat(
        (torch.zeros(1, dtype=torch.int32, device=device), counts.cumsum(0).to(torch.int32))
    )
    batch_idx = torch.repeat_interleave(
        torch.arange(systems, device=device, dtype=torch.int32), counts.long()
    )
    source = torch.arange(edges, device=device, dtype=torch.int32) % nodes
    system = batch_idx.index_select(0, source.long()).long()
    end = batch_ptr.index_select(0, system + 1)
    start = batch_ptr.index_select(0, system)
    target = torch.where(
        source + 1 < end,
        source + 1,
        torch.where(source > start, source - 1, source),
    )
    edge_index = torch.stack((source, target))
    return {
        "atomic_numbers": torch.where(torch.arange(nodes, device=device) % 2 == 0, 1, 8).to(
            torch.int32
        ),
        "positions": positions,
        "batch_idx": batch_idx,
        "batch_ptr": batch_ptr,
        "edge_index": edge_index,
        "cell": torch.eye(3, device=device).expand(systems, 3, 3) * 4,
        "pbc": torch.ones((systems, 3), dtype=torch.bool, device=device),
        "features": torch.ones((nodes, width), device=device),
        "edge_features": torch.ones((edges, 3), device=device),
    }


def _matrix_batch(width: int, *, systems: int = 3) -> dict[str, torch.Tensor]:
    nodes = 2 * systems
    batch = _batch(nodes=nodes, edges=0, systems=systems)
    del batch["edge_index"], batch["features"], batch["edge_features"]
    centers = torch.arange(nodes, dtype=torch.int32)
    neighbors = torch.where(centers.remainder(2) == 0, centers + 1, centers - 1)
    batch["neighbor_matrix"] = neighbors[:, None].expand(-1, width).clone()
    batch["num_neighbors"] = torch.full((nodes,), width, dtype=torch.int32)
    batch["neighbor_matrix_shifts"] = torch.zeros((nodes, width, 3), dtype=torch.int32)
    return batch


class _StateCalculation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.weight_alias = self.weight
        self.register_buffer("offset", torch.tensor(3.0), persistent=False)
        self.offset_alias = self.offset
        self.forward_calls = 0

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.forward_calls += 1
        value = batch["features"].sum() * self.weight
        value = value + batch["features"].sum() * self.weight_alias
        value = value + self.offset + self.offset_alias
        value = value + batch["edge_features"].sum()
        value = value + batch["batch_idx"].sum() + batch["batch_ptr"].sum()
        if "task" in batch:
            value = value + batch["task"].sum()
        return {"energy": value}


class _MatrixGeometryCalculation(nn.Module):
    def forward(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        inputs, geometry = matrix_geometry(batch, forces=True)
        per_atom = inputs["matrix_vectors"].square().sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
        energy = per_atom.new_zeros((geometry.batch_ptr.shape[0] - 1, 1))
        energy = energy.index_add(0, geometry.batch_idx.long(), per_atom)
        return {
            "energy": energy,
            **derive(energy, geometry, forces=True, stress=False, create_graph=True),
        }


class _NativeEnergy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.7))
        self.register_buffer("offset", torch.tensor(0.2), persistent=False)

    def forward(self, geometry: GeometryContext) -> torch.Tensor:
        per_atom = geometry.positions.square().sum(-1, keepdim=True) * self.scale
        energy = per_atom.new_zeros((geometry.batch_ptr.shape[0] - 1, 1))
        energy = energy.index_add(0, geometry.batch_idx.long(), per_atom)
        return energy + self.offset


class _ExternalEnergy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.3))
        self.register_buffer("default", torch.tensor(0.4), persistent=False)

    def forward(self, geometry: GeometryContext) -> torch.Tensor:
        per_atom = geometry.positions[:, :1].pow(3) * self.scale
        energy = per_atom.new_zeros((geometry.batch_ptr.shape[0] - 1, 1))
        energy = energy.index_add(0, geometry.batch_idx.long(), per_atom)
        return energy + self.default


class _ComposedEnergy(nn.Module):
    def __init__(self, *, fullgraph_derivatives: bool = False) -> None:
        super().__init__()
        self.native = _NativeEnergy()
        self.external = _ExternalEnergy()
        self.spec = _composition_spec()
        self.canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=True,
            force_stress_parameter_gradients=True,
        )
        self.canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=fullgraph_derivatives,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        del inputs, check_values

    def forward(
        self, batch: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> Mapping[str, torch.Tensor]:
        del halo
        inputs, geometry = coo_geometry(batch, forces=True, stress=True)
        energy = self.native(geometry) + self.external(geometry)
        return resolve_outputs(
            {"energy": energy},
            geometry,
            PotentialRequest(("energy", "forces", "stress")),
            spec=self.spec,
            create_graph=True,
        )


class _DirectForcesCalculation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.spec = ModelSpec(
            representation=RepresentationSpec(name="ordinary", assumptions=()),
            neighbors=(),
            required_inputs=frozenset({"atomic_numbers", "positions", "batch_idx", "batch_ptr"}),
            optional_inputs=frozenset(),
            tensors={
                "atomic_numbers": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
                ),
                "positions": _tensor("[N,3]", "position", "angstrom"),
                "batch_idx": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
                ),
                "batch_ptr": TensorSpec(
                    shape="[B+1]", native_dtype=torch.int32, quantity="atom_offset", unit=None
                ),
            },
            conditioning={},
            outputs={"forces": DirectOutput(tensor=_tensor("[N,3]", "force", "eV/angstrom"))},
        )
        self.canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=False,
            parameter_gradients=True,
            force_stress_parameter_gradients=False,
        )
        self.canonical_transforms = TransformSupport(
            dynamic_fx=False,
            compilation=False,
            halo=True,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=False,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        del inputs, check_values

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> Mapping[str, torch.Tensor]:
        del halo
        with torch.enable_grad():
            return {"forces": inputs["positions"] * self.weight}


class _AssignableDirectEnergy(nn.Module):
    """Reconstructable direct-energy model for live/specialized compile tests."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.5))
        self.register_buffer("offset", torch.tensor(0.25))
        self.spec = ModelSpec(
            representation=RepresentationSpec(name="ordinary", assumptions=()),
            neighbors=(),
            required_inputs=frozenset({"atomic_numbers", "batch_idx", "batch_ptr"}),
            optional_inputs=frozenset(),
            tensors={
                "atomic_numbers": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
                ),
                "batch_idx": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
                ),
                "batch_ptr": TensorSpec(
                    shape="[B+1]", native_dtype=torch.int32, quantity="atom_offset", unit=None
                ),
            },
            conditioning={},
            outputs={"energy": DirectOutput(tensor=_tensor("[B,1]", "energy", "eV"))},
        )
        self.canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=False,
            parameter_gradients=True,
            force_stress_parameter_gradients=False,
        )
        self.canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=False,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        del inputs, check_values

    def export_construction(self) -> _AssignableConstruction:
        """Export the versioned record required by specialized preparation."""
        return _AssignableConstruction()

    @classmethod
    def from_construction(
        cls,
        construction: _AssignableConstruction,
        *,
        device: torch.device | None = None,
        validate_inputs: bool = False,
    ) -> _AssignableDirectEnergy:
        """Rebuild the direct model from its typed construction record."""
        if construction.version != 1:
            raise ValueError("unsupported assignable construction")
        del validate_inputs
        model = cls()
        return model if device is None else model.to(device=device)

    def _outputs_with_state(
        self,
        inputs: Mapping[str, torch.Tensor],
        scale: torch.Tensor,
        offset: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        atom_values = inputs["atomic_numbers"].to(torch.float64) * scale + offset
        num_systems = inputs["batch_ptr"].shape[0] - 1
        energy = atom_values.new_zeros((num_systems, 1))
        energy = energy.index_add(0, inputs["batch_idx"].long(), atom_values[:, None])
        return {"energy": energy}

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        del halo
        return self._outputs_with_state(inputs, self.scale, self.offset)


@dataclass(frozen=True)
class _AssignableConstruction:
    """Minimal stable construction record for the assignable model fixture."""

    version: int = 1


class _TraceMutationAssignableDirectEnergy(_AssignableDirectEnergy):
    """Mutate specialized trace state to verify hidden-constant write guards."""

    def __init__(self) -> None:
        """Start with trace mutations disabled for typed reconstruction."""
        super().__init__()
        self.trace_mutation: str | None = None

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> dict[str, torch.Tensor]:
        """Change private trace values or mode before evaluating the route."""
        if self.trace_mutation == "buffer":
            self.offset.add_(1.0)
        elif self.trace_mutation == "mode":
            self.train()
        return super().forward(inputs, halo=halo)


class _BoundOffsetOperation(nn.Module):
    """Expose a stateful bound transform as an ordinary registered submodule."""

    observed_owner_ids: list[int] = []

    def __init__(self) -> None:
        """Initialize the private offset consumed by the selected transform."""
        super().__init__()
        self.register_buffer("offset", torch.tensor(0.125), persistent=False)

    def forward(self, energy: torch.Tensor) -> torch.Tensor:
        """Record the transform owner and add its registered offset."""
        type(self).observed_owner_ids.append(id(self))
        return energy + self.offset


class _BoundOperationDirectEnergy(_AssignableDirectEnergy):
    """Use a selected submodule method that follows the copied snapshot."""

    def __init__(self) -> None:
        """Register the submodule that owns the optional energy transform."""
        super().__init__()
        self.bound_operation = _BoundOffsetOperation()

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Select a bound method that reads the specialized module's offset."""
        del mode, state, example_inputs
        return (
            _OperationBinding(
                path="energy_transform",
                canonical_name="canonical.identity",
                canonical=self._canonical_energy,
                alternatives=(
                    _OperationCandidate(
                        name="candidate.bound_offset",
                        operation=self.bound_operation.forward,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                ),
            ),
        )

    def _canonical_energy(self, energy: torch.Tensor) -> torch.Tensor:
        """Preserve the canonical energy when no candidate is selected."""
        return energy

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, Callable[..., torch.Tensor]] | None = None,
        halo: object | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply the invocation-local bound operation to the canonical energy."""
        energy = super().forward(inputs, halo=halo)["energy"]
        operation = (operation_table or {}).get("energy_transform", self._canonical_energy)
        return {"energy": operation(energy)}

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the canonical route when no operation table is supplied."""
        return self._forward_with_operations(inputs, halo=halo)


class _CompleteEnergy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.7))
        self.validate_inputs = False
        self.forward_calls = 0
        self.spec = ModelSpec(
            representation=RepresentationSpec(name="ordinary", assumptions=()),
            neighbors=(
                NeighborSpec(
                    name="main",
                    layout="coo",
                    cutoff=4.0,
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
                    shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
                ),
                "batch_ptr": TensorSpec(
                    shape="[B+1]", native_dtype=torch.int32, quantity="atom_offset", unit=None
                ),
                "edge_index": TensorSpec(
                    shape="[2,E]", native_dtype=torch.int32, quantity="atom_index", unit=None
                ),
                "edge_vectors": _tensor("[E,3]", "receiver_minus_sender", "angstrom"),
                "edge_distances": _tensor("[E]", "edge_distance", "angstrom"),
            },
            conditioning={},
            outputs={
                "energy": DirectOutput(tensor=_tensor("[B,1]", "energy", "eV")),
                "forces": ForcesFromEnergy(),
            },
        )
        self.canonical_derivatives = DerivativeSupport(
            forward=True,
            input_adjoints=True,
            parameter_gradients=True,
            force_stress_parameter_gradients=True,
        )
        self.canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=False,
        )

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        if check_values and "edge_distances" in inputs:
            distances = inputs["edge_distances"]
            reference = torch.linalg.vector_norm(inputs["edge_vectors"], dim=-1)
            if not torch.isfinite(distances).all() or not torch.allclose(
                distances, reference, rtol=1e-5, atol=1e-6
            ):
                raise ValueError("edge_distances must match edge_vectors norms")

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> dict[str, torch.Tensor]:
        del halo
        self.forward_calls += 1
        vectors = inputs["edge_vectors"]
        distances = inputs.get("edge_distances")
        if distances is None:
            distances = torch.linalg.vector_norm(vectors, dim=-1)
        edge_energy = (vectors.square().sum(dim=-1) + 0.37 * distances.square())[
            :, None
        ] * self.scale
        edge_systems = inputs["batch_idx"].index_select(0, inputs["edge_index"][0].long()).long()
        energy = edge_energy.new_zeros((inputs["batch_ptr"].shape[0] - 1, 1))
        energy = energy.index_add(0, edge_systems, edge_energy)
        return {"energy": energy}


def _independent_edge_batch(
    *, distance_scale: float = 1.0, detach_distances: bool = False
) -> dict[str, torch.Tensor]:
    edge_vectors = torch.tensor(
        [[0.3, -0.4, 0.2], [-0.2, 0.5, 0.1]],
        dtype=torch.float32,
        requires_grad=True,
    )
    edge_distances = torch.linalg.vector_norm(edge_vectors, dim=-1) * distance_scale
    if detach_distances:
        edge_distances = edge_distances.detach().requires_grad_()
    return {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_vectors": edge_vectors,
        "edge_distances": edge_distances,
    }


def test_predictor_preserves_supplied_distance_graph_for_repeated_derivatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_donation_setting = functorch_config.donated_buffer
    model = _CompleteEnergy()
    batch = _independent_edge_batch(distance_scale=1.4)
    distance_source = torch.tensor(0.25, requires_grad=True)
    batch["edge_distances"] = batch["edge_distances"] + distance_source * 0
    request = PotentialRequest(("energy", "forces"))
    monkeypatch.setattr(
        shared_runners,
        "create_compiled_runner",
        lambda current_model, *, fullgraph=False: current_model,
    )
    predictor = make_predictor(model, batch, request, freeze_parameters=False)

    reference_inputs, reference_geometry = coo_geometry(
        batch, mode="independent_edges", forces=True
    )
    expected_raw = model(reference_inputs)
    expected = resolve_outputs(
        expected_raw,
        reference_geometry,
        request,
        spec=model.spec,
        create_graph=False,
        retain_graph=True,
    )
    snapshot = {name: value.detach().clone() for name, value in batch.items()}
    first = predictor(batch)
    second = predictor(batch)
    omitted = {name: value for name, value in batch.items() if name != "edge_distances"}
    without_distances = predictor(omitted)

    for outputs in (first, second):
        for name in request.outputs:
            torch.testing.assert_close(outputs[name], expected[name])
        assert all(not value.requires_grad and value.grad_fn is None for value in outputs.values())
    assert not torch.allclose(first["energy"], without_distances["energy"])
    assert not torch.allclose(first["forces"], without_distances["forces"])
    assert batch["edge_vectors"].grad is None
    assert distance_source.grad is None
    assert functorch_config.donated_buffer is original_donation_setting
    for name, value in batch.items():
        torch.testing.assert_close(value, snapshot[name])


def test_supplied_distance_derivative_diagnostics_check_values_and_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_donation_setting = functorch_config.donated_buffer
    monkeypatch.setattr(
        shared_runners,
        "create_compiled_runner",
        lambda current_model, *, fullgraph=False: current_model,
    )
    request = PotentialRequest(("forces",))

    valid_model = _CompleteEnergy()
    valid_model.validate_inputs = True
    valid_batch = _independent_edge_batch()
    valid_predictor = make_predictor(valid_model, valid_batch, request, freeze_parameters=False)
    assert torch.isfinite(valid_predictor(valid_batch)["forces"]).all()

    wrong_values = _independent_edge_batch(distance_scale=1.2)
    with pytest.raises(ValueError, match="edge_distances must match edge_vectors norms"):
        make_predictor(valid_model, wrong_values, request, freeze_parameters=False)

    disconnected_graph = _independent_edge_batch(detach_distances=True)
    disconnected_predictor = make_predictor(
        valid_model, disconnected_graph, request, freeze_parameters=False
    )
    with pytest.raises(ValueError, match="supplied-distance graph is inconsistent"):
        disconnected_predictor(disconnected_graph)
    assert functorch_config.donated_buffer is original_donation_setting


def test_complete_and_training_derived_runners_reject_supplied_distances_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CompleteEnergy()
    supplied = _independent_edge_batch()
    omitted = {name: value for name, value in supplied.items() if name != "edge_distances"}
    request = PotentialRequest(("forces",))
    compile_calls: list[nn.Module] = []

    def capture_complete(calculation: nn.Module, example_batch, *, fullgraph: bool = False):
        del example_batch, fullgraph
        compile_calls.append(calculation)
        return calculation

    monkeypatch.setattr(shared_runners, "compile_calculation", capture_complete)
    with pytest.raises(ValueError, match="do not accept supplied edge_distances"):
        make_predictor(model, supplied, request, compile_derivatives=True, freeze_parameters=False)
    with pytest.raises(ValueError, match="do not accept supplied edge_distances"):
        make_training_runner(model, supplied, request)
    assert not compile_calls
    assert model.forward_calls == 0

    predictor = make_predictor(
        model, omitted, request, compile_derivatives=True, freeze_parameters=False
    )
    assert len(compile_calls) == 1
    model.scale = nn.Parameter(model.scale.detach() + 0.2)
    with pytest.raises(ValueError, match="do not accept supplied edge_distances"):
        predictor(supplied)
    assert len(compile_calls) == 1
    assert model.forward_calls == 0

    outputs = predictor(omitted)
    assert len(compile_calls) == 2
    assert model.forward_calls == 1
    assert torch.isfinite(outputs["forces"]).all()

    runner = make_training_runner(model, omitted, request)
    assert len(compile_calls) == 3
    before = model.forward_calls
    with pytest.raises(ValueError, match="do not accept supplied edge_distances"):
        runner(supplied)
    assert len(compile_calls) == 3
    assert model.forward_calls == before


def test_energy_only_runners_accept_and_use_supplied_distances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CompleteEnergy()
    batch = _independent_edge_batch(distance_scale=1.4)
    omitted = {name: value for name, value in batch.items() if name != "edge_distances"}
    monkeypatch.setattr(
        shared_runners,
        "create_compiled_runner",
        lambda current_model, *, fullgraph=False: current_model,
    )
    request = PotentialRequest(("energy",))
    predictor = make_predictor(model, batch, request, freeze_parameters=False)
    supplied_energy = predictor(batch)["energy"]
    omitted_energy = predictor(omitted)["energy"]
    assert not torch.allclose(supplied_energy, omitted_energy)

    runner = make_training_runner(model, batch, request)
    outputs = runner(batch)
    outputs["energy"].sum().backward()
    assert model.scale.grad is not None and torch.isfinite(model.scale.grad)


def test_direct_forces_need_no_energy_adjoints_and_halo_predictor_detaches() -> None:
    model = _DirectForcesCalculation()
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "positions": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    request = PotentialRequest(("forces",))
    trainability = model.weight.requires_grad
    mode = model.training

    predictor = make_predictor(model, batch, request, freeze_parameters=False)
    prediction = predictor(batch, halo=object())
    assert not prediction["forces"].requires_grad
    assert prediction["forces"].shape == (2, 3)

    runner = make_training_runner(model, batch, request)
    outputs = runner(batch, halo=object())
    outputs["forces"].square().sum().backward()
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad)
    assert model.weight.requires_grad is trainability
    assert model.training is mode


def test_predictor_rebuilds_raw_compilation_after_assign_true_replaces_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _AssignableDirectEnergy()
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 1, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1, 3], dtype=torch.int32),
    }
    compiled_state: list[tuple[torch.Tensor, torch.Tensor]] = []

    def capture_state(current_model: _AssignableDirectEnergy, *, fullgraph: bool = False):
        del fullgraph
        state = (current_model.scale, current_model.offset)
        compiled_state.append(state)
        return lambda inputs, halo=None: current_model._outputs_with_state(
            inputs, state[0], state[1]
        )

    monkeypatch.setattr(shared_runners, "create_compiled_runner", capture_state)
    predictor = make_predictor(model, batch, PotentialRequest(("energy",)), freeze_parameters=False)
    original_output = predictor(batch)["energy"]
    old_scale, old_offset = model.scale, model.offset
    replacement_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    replacement_state["scale"].add_(0.5)
    replacement_state["offset"].add_(0.25)
    model.load_state_dict(replacement_state, assign=True)

    outputs = predictor(batch)
    expected = model(batch)["energy"]

    assert len(compiled_state) == 2
    assert compiled_state[-1][0] is model.scale and model.scale is not old_scale
    assert compiled_state[-1][1] is model.offset and model.offset is not old_offset
    torch.testing.assert_close(outputs["energy"], expected)
    assert not torch.allclose(original_output, outputs["energy"])


def test_rejected_halo_does_not_rebuild_predictor_after_assign_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _AssignableDirectEnergy()
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 1, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1, 3], dtype=torch.int32),
    }
    compiled_states: list[tuple[torch.Tensor, torch.Tensor]] = []
    execution_calls = 0

    def capture_state(current_model: _AssignableDirectEnergy, *, fullgraph: bool = False):
        del fullgraph
        state = (current_model.scale, current_model.offset)
        compiled_states.append(state)

        def execute(inputs: Mapping[str, torch.Tensor], halo: object | None = None):
            nonlocal execution_calls
            del halo
            execution_calls += 1
            return current_model._outputs_with_state(inputs, state[0], state[1])

        return execute

    monkeypatch.setattr(shared_runners, "create_compiled_runner", capture_state)
    predictor = make_predictor(model, batch, PotentialRequest(("energy",)), freeze_parameters=False)
    initial = predictor(batch)["energy"]
    previous_compile_count = len(compiled_states)
    previous_execution_count = execution_calls

    replacement_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    replacement_state["scale"].add_(0.5)
    replacement_state["offset"].add_(0.25)
    model.load_state_dict(replacement_state, assign=True)

    with pytest.raises(ValueError, match="does not support halo contexts"):
        predictor(batch, halo=object())

    assert len(compiled_states) == previous_compile_count
    assert execution_calls == previous_execution_count

    updated = predictor(batch)["energy"]
    expected = model(batch)["energy"]
    assert len(compiled_states) == previous_compile_count + 1
    assert execution_calls == previous_execution_count + 1
    assert compiled_states[-1][0] is model.scale
    assert compiled_states[-1][1] is model.offset
    torch.testing.assert_close(updated, expected)
    assert not torch.allclose(initial, updated)


def test_predictor_replacement_rejects_mode_metadata_and_trainability_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }

    for change in ("mode", "metadata", "trainability"):
        model = _AssignableDirectEnergy()
        model.eval()
        monkeypatch.setattr(
            shared_runners,
            "create_compiled_runner",
            lambda current_model, *, fullgraph=False: current_model,
        )
        predictor = make_predictor(
            model, batch, PotentialRequest(("energy",)), freeze_parameters=False
        )
        if change == "mode":
            model.train()
        elif change == "metadata":
            model.scale = nn.Parameter(torch.ones(2))
        else:
            model.scale.requires_grad_(False)

        with pytest.raises(RuntimeError, match="state structure, metadata, or trainability"):
            predictor(batch)


def test_training_runner_keeps_tensor_identity_replacement_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _AssignableDirectEnergy()
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    monkeypatch.setattr(
        shared_runners,
        "create_compiled_runner",
        lambda current_model, *, fullgraph=False: current_model,
    )
    runner = make_training_runner(model, batch, PotentialRequest(("energy",)))
    model.scale = nn.Parameter(model.scale.detach().clone())

    with pytest.raises(RuntimeError, match="state structure, metadata, or trainability"):
        runner(batch)


def test_complete_predictor_rebuilds_from_current_model_and_batch_after_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CompleteEnergy()
    batch = _batch()
    batch.pop("features")
    batch.pop("edge_features")
    specialized_state: list[tuple[int, dict[str, torch.Tensor]]] = []

    def use_eager_complete_calculation(
        calculation: nn.Module,
        example_batch: Mapping[str, torch.Tensor],
        *,
        fullgraph: bool = False,
    ):
        del fullgraph
        specialized_state.append((id(calculation.model.scale), dict(example_batch)))
        return calculation

    monkeypatch.setattr(shared_runners, "compile_calculation", use_eager_complete_calculation)
    predictor = make_predictor(
        model,
        batch,
        PotentialRequest(("forces",)),
        compile_derivatives=True,
        freeze_parameters=False,
    )
    original = predictor(batch)["forces"]
    model.scale = nn.Parameter(model.scale.detach() + 0.2)

    actual = predictor(batch)["forces"]
    inputs, geometry = coo_geometry(batch, forces=True)
    expected = resolve_outputs(
        model(inputs),
        geometry,
        PotentialRequest(("forces",)),
        spec=model.spec,
        create_graph=False,
    )["forces"]

    assert len(specialized_state) == 2
    assert specialized_state[-1][0] == id(model.scale)
    assert set(specialized_state[-1][1]) == set(batch)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(original, actual)


@pytest.mark.parametrize("output", ("forces", "stress"))
def test_derived_derivative_training_requires_force_stress_parameter_gradients(
    output: str,
) -> None:
    model = _ComposedEnergy()
    model.canonical_derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=True,
        parameter_gradients=True,
        force_stress_parameter_gradients=False,
    )

    with pytest.raises(ValueError, match="energy-derived forces or stress"):
        make_training_runner(model, _batch(), PotentialRequest((output,)))


def test_symbolic_inputs_and_live_alias_state_survive_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled_graphs: list[object] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        compiled_graphs.append((graph, fullgraph))
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)
    model = _StateCalculation()
    example = _batch(nodes=4, edges=5, systems=2, width=3)
    calculate = compile_calculation(model, example)

    changed = _batch(nodes=6, edges=7, systems=3, width=5)
    result = calculate(changed)["energy"]
    expected = (
        changed["features"].sum() * model.weight * 2
        + model.offset * 2
        + changed["edge_features"].sum()
        + changed["batch_idx"].sum()
        + changed["batch_ptr"].sum()
    )
    torch.testing.assert_close(result, expected)
    result.backward()
    torch.testing.assert_close(model.weight.grad, changed["features"].sum() * 2)
    model.weight.grad = None
    assert len(compiled_graphs) == 1
    lifted_graph = compiled_graphs[0][0]
    assert not tuple(lifted_graph.named_parameters(remove_duplicate=False))
    assert not tuple(lifted_graph.named_buffers(remove_duplicate=False))
    assert model.forward_calls == 0

    with torch.no_grad():
        model.weight.add_(1)
        model.offset.add_(2)
    updated = calculate(changed)["energy"]
    torch.testing.assert_close(
        updated,
        changed["features"].sum() * model.weight * 2
        + model.offset * 2
        + changed["edge_features"].sum()
        + changed["batch_idx"].sum()
        + changed["batch_ptr"].sum(),
    )

    optional = dict(changed)
    optional["task"] = torch.tensor([2.0])
    calculate(optional)
    empty = _batch(nodes=1, edges=0, systems=1, width=1)
    calculate(empty)
    assert len(compiled_graphs) == 3
    assert model.forward_calls == 0


def test_compiled_composition_lifts_live_prepared_state_and_keeps_capture_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lift live state and retain isolated specialized values as graph constants."""
    graphs: list[GraphModule] = []

    def use_fx_graph(graph: GraphModule, *, fullgraph: bool = False) -> GraphModule:
        """Return the trace graph while retaining it for state-ownership checks."""
        del fullgraph
        graphs.append(graph)
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 1, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1, 3], dtype=torch.int32),
    }

    class PreparedComposition(nn.Module):
        """Register the canonical model while calling its prepared wrapper."""

        def __init__(self, native: _AssignableDirectEnergy, execution: object) -> None:
            """Store the native child and its prepared callable as ordinary state."""
            super().__init__()
            self.native = native
            self.execution = execution

        def forward(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Evaluate through the selected prepared callable."""
            return self.execution(inputs)

    live_model = _AssignableDirectEnergy().eval()
    live_execution = prepare_execution(live_model, state="live")
    live_calculation = PreparedComposition(live_model, live_execution)
    calculate_live = compile_calculation(live_calculation, batch)
    initial_live = calculate_live(batch)["energy"]
    assert graphs
    assert tuple(graphs[-1].named_parameters()) == ()

    with torch.no_grad():
        live_model.scale.add_(0.75)
        live_model.offset.add_(0.5)
    updated_live = calculate_live(batch)["energy"]
    torch.testing.assert_close(updated_live, live_model(batch)["energy"])
    assert not torch.allclose(initial_live, updated_live)

    live_model.scale = nn.Parameter(torch.tensor(9.0))
    with pytest.raises(RuntimeError, match="state, module structure or mode changed"):
        calculate_live(batch)

    specialized_model = _AssignableDirectEnergy().eval()
    specialized_execution = prepare_execution(specialized_model, state="specialized")
    specialized_calculation = PreparedComposition(specialized_model, specialized_execution)
    calculate_specialized = compile_calculation(specialized_calculation, batch)
    specialized_value = calculate_specialized(batch)["energy"]
    specialized_graph = graphs[-1]
    graph_parameters = tuple(specialized_graph.named_parameters())
    assert len(graph_parameters) == 1
    assert graph_parameters[0][1].untyped_storage().data_ptr() != (
        specialized_execution._call_model.scale.untyped_storage().data_ptr()
    )
    torch.testing.assert_close(
        graph_parameters[0][1].detach(), specialized_execution._call_model.scale.detach()
    )

    with torch.no_grad():
        specialized_model.scale.add_(3.0)
        specialized_model.offset.add_(2.0)
    torch.testing.assert_close(calculate_specialized(batch)["energy"], specialized_value)
    assert not torch.allclose(specialized_value, specialized_model(batch)["energy"])
    specialized_model.train()
    with pytest.raises(RuntimeError, match="calculation state, module structure or mode changed"):
        calculate_specialized(batch)


@pytest.mark.parametrize(
    ("behavior", "message"),
    (
        ("buffer", "cannot mutate registered parameter or buffer state"),
        ("mode", "prepared execution state, structure or mode changed during tracing"),
    ),
)
def test_compiler_rejects_hidden_specialized_state_changes(
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
    message: str,
) -> None:
    """Reject hidden specialized tensor writes and module-mode changes."""

    class SpecializedComposition(nn.Module):
        """Register the source while keeping the specialized execution as an attribute."""

        def __init__(self, native: nn.Module, execution: object) -> None:
            """Retain both references used by the ordinary caller-authored route."""
            super().__init__()
            self.native = native
            self.execution = execution

        def forward(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Evaluate only through the specialized prepared callable."""
            return self.execution(inputs)

    def backend_must_not_run(*args: object, **kwargs: object) -> None:
        """Fail if an unguarded hidden-state write reaches backend compilation."""
        del args, kwargs
        pytest.fail("specialized constant mutation reached backend compilation")

    monkeypatch.setattr(compilation, "create_compiled_runner", backend_must_not_run)
    source = _TraceMutationAssignableDirectEnergy().eval()
    execution = prepare_execution(source, state="specialized")
    snapshot = execution._call_model
    batch = _batch(nodes=2, edges=1, systems=1)
    expected = execution(batch)["energy"]
    snapshot.trace_mutation = behavior
    calculation = SpecializedComposition(source, execution)
    source_offset = source.offset.detach().clone()
    snapshot_offset = snapshot.offset.detach().clone()
    source_modes = tuple(module.training for module in source.modules())
    snapshot_modes = tuple(module.training for module in snapshot.modules())

    with pytest.raises(ValueError, match=message):
        compile_calculation(calculation, batch)

    torch.testing.assert_close(source.offset, source_offset)
    torch.testing.assert_close(snapshot.offset, snapshot_offset)
    assert tuple(module.training for module in source.modules()) == source_modes
    assert tuple(module.training for module in snapshot.modules()) == snapshot_modes
    snapshot.trace_mutation = None
    torch.testing.assert_close(execution(batch)["energy"], expected)


def test_specialized_bound_operation_follows_its_temporary_trace_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copy a bound operation with its specialized module through the trace memo."""

    class BoundOperationComposition(nn.Module):
        """Register the source and invoke its independent specialized operation."""

        def __init__(self, native: nn.Module, execution: object) -> None:
            """Store the source child and ordinary prepared-callable attribute."""
            super().__init__()
            self.native = native
            self.execution = execution

        def forward(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Return the selected prepared energy."""
            return self.execution(inputs)

    def use_fx_graph(graph: GraphModule, *, fullgraph: bool = False) -> GraphModule:
        """Return the real symbolic graph for specialized-state checks."""
        del fullgraph
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)
    source = _BoundOperationDirectEnergy().eval()
    execution = prepare_execution(source, state="specialized")
    snapshot = execution._call_model
    assert execution._report.operations[0].selected == "candidate.bound_offset"
    _BoundOffsetOperation.observed_owner_ids.clear()
    calculation = BoundOperationComposition(source, execution)
    batch = _batch(nodes=2, edges=1, systems=1)

    compiled = compile_calculation(calculation, batch)

    assert _BoundOffsetOperation.observed_owner_ids
    assert set(_BoundOffsetOperation.observed_owner_ids).isdisjoint(
        {id(source), id(snapshot), id(snapshot.bound_operation)}
    )
    expected = compiled(batch)["energy"]
    with torch.no_grad():
        source.scale.add_(3.0)
        source.offset.add_(2.0)
    torch.testing.assert_close(compiled(batch)["energy"], expected)


@pytest.mark.parametrize("change", ("mode", "replacement"))
def test_compiler_rejects_stale_live_prepared_execution_before_tracing(
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Reject a stale live callable before deepcopy can refresh its trace guard."""

    class PreparedCalculation(nn.Module):
        """Register a model and retain its previously prepared live callable."""

        def __init__(self, native: _AssignableDirectEnergy, execution: object) -> None:
            """Attach both values needed by the compiler's association check."""
            super().__init__()
            self.native = native
            self.execution = execution

        def forward(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Invoke the prepared execution on direct tensor inputs."""
            return self.execution(batch)

    model = _AssignableDirectEnergy().eval()
    execution = prepare_execution(model, state="live")
    calculation = PreparedCalculation(model, execution)
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    if change == "mode":
        model.train()
    else:
        model.scale = nn.Parameter(torch.tensor(7.0))

    def tracing_is_unexpected(*args: object, **kwargs: object) -> None:
        """Fail if stale state reaches backend compilation."""
        del args, kwargs
        pytest.fail("stale prepared execution reached backend compilation")

    monkeypatch.setattr(compilation, "create_compiled_runner", tracing_is_unexpected)
    with pytest.raises(RuntimeError, match="prepare_execution again"):
        compile_calculation(calculation, batch)


def test_compiler_rejects_unregistered_prepared_association() -> None:
    """Require caller-owned calculations to register a prepared callable's model."""

    class UnregisteredCalculation(nn.Module):
        """Retain a prepared callable without registering its associated model."""

        def __init__(self, execution: object) -> None:
            """Store only the callable to make its model association hidden."""
            super().__init__()
            self.execution = execution

        def forward(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Invoke the prepared callable without a registered model child."""
            return self.execution(batch)

    model = _AssignableDirectEnergy().eval()
    calculation = UnregisteredCalculation(prepare_execution(model, state="live"))
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    with pytest.raises(ValueError, match="must be associated with a model registered"):
        compile_calculation(calculation, batch)


def test_compiled_composition_supports_coexisting_live_and_specialized_executions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combine live and specialized values in one calculation and retain both semantics."""

    def use_fx_graph(graph: GraphModule, *, fullgraph: bool = False) -> GraphModule:
        """Keep symbolic capture while avoiding backend compilation in this contract."""
        del fullgraph
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 1, 1], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1, 3], dtype=torch.int32),
    }

    class CoexistingComposition(nn.Module):
        """Call two state policies against the same registered native child."""

        def __init__(self, native: _AssignableDirectEnergy) -> None:
            """Attach the live model and prepare both state policies."""
            super().__init__()
            self.native = native
            self.live = prepare_execution(native, state="live")
            self.specialized = prepare_execution(native, state="specialized")

        def forward(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Sum live and independently specialized energy outputs."""
            live_energy = self.live(inputs)["energy"]
            specialized_energy = self.specialized(inputs)["energy"]
            return {"energy": live_energy + specialized_energy}

    model = _AssignableDirectEnergy().eval()
    calculation = CoexistingComposition(model)
    compiled = compile_calculation(calculation, batch)
    specialized_value = calculation.specialized(batch)["energy"]
    before = compiled(batch)["energy"]

    with torch.no_grad():
        model.scale.add_(0.75)
        model.offset.add_(0.5)
    after = compiled(batch)["energy"]
    torch.testing.assert_close(after, model(batch)["energy"] + specialized_value)
    assert not torch.allclose(before, after)


def test_matrix_geometry_neighbor_width_is_symbolic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled_graphs: list[object] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        compiled_graphs.append((graph, fullgraph))
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)
    calculation = _MatrixGeometryCalculation()
    first = _matrix_batch(width=3)
    calculate = compile_calculation(calculation, first)
    second = _matrix_batch(width=5, systems=4)
    outputs = calculate(second)
    narrower = calculate(_matrix_batch(width=2, systems=4))

    assert outputs["energy"].shape == (4, 1)
    assert outputs["forces"].shape == (8, 3)
    assert narrower["energy"].shape == (4, 1)
    assert len(compiled_graphs) == 1


def test_shape_guards_select_truthful_symbolic_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled_graphs: list[object] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        compiled_graphs.append((graph, fullgraph))
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)

    class ShapeBranch(nn.Module):
        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            return batch["features"] * (2 if batch["features"].shape[0] > 3 else 3)

    calculate = compile_calculation(
        ShapeBranch(), {"features": torch.ones((4, 2), dtype=torch.float32)}
    )
    torch.testing.assert_close(
        calculate({"features": torch.ones((5, 2), dtype=torch.float32)}),
        torch.full((5, 2), 2.0),
    )
    torch.testing.assert_close(
        calculate({"features": torch.ones((2, 2), dtype=torch.float32)}),
        torch.full((2, 2), 3.0),
    )
    torch.testing.assert_close(
        calculate({"features": torch.ones((3, 2), dtype=torch.float32)}),
        torch.full((3, 2), 3.0),
    )
    torch.testing.assert_close(
        calculate({"features": torch.ones((6, 2), dtype=torch.float32)}),
        torch.full((6, 2), 2.0),
    )
    assert len(compiled_graphs) == 2


@pytest.mark.parametrize("initial_requires_grad", (False, True))
def test_requires_grad_selects_truthful_symbolic_variants(
    monkeypatch: pytest.MonkeyPatch, initial_requires_grad: bool
) -> None:
    compiled_graphs: list[object] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        compiled_graphs.append((graph, fullgraph))
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)

    class RequiresGradBranch(nn.Module):
        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            value = batch["x"]
            return value * (2 if value.requires_grad else 3)

    base = torch.tensor((1.25, -0.5), dtype=torch.float32)
    initial = base.detach().requires_grad_(initial_requires_grad)
    calculate = compile_calculation(RequiresGradBranch(), {"x": initial})
    flags = (True, False, True) if initial_requires_grad else (False, True, False)

    for requires_grad in flags:
        value = base.detach().requires_grad_(requires_grad)
        result = calculate({"x": value})
        scale = 2 if requires_grad else 3
        torch.testing.assert_close(result, value * scale)
        if requires_grad:
            gradient = torch.autograd.grad(result.sum(), value)[0]
            torch.testing.assert_close(gradient, torch.full_like(value, scale))
        else:
            assert not result.requires_grad

    assert len(compiled_graphs) == 2


@pytest.mark.parametrize("initial_requires_grad", (False, True))
@pytest.mark.cuda
@pytest.mark.compile
def test_requires_grad_variants_run_with_real_cuda_compiler(
    monkeypatch: pytest.MonkeyPatch, initial_requires_grad: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    compiled_runners: list[object] = []
    real_compile_runner = compilation.create_compiled_runner

    def record_runner(graph: object, *, fullgraph: bool = False):
        runner = real_compile_runner(graph, fullgraph=fullgraph)
        compiled_runners.append(runner)
        return runner

    monkeypatch.setattr(compilation, "create_compiled_runner", record_runner)

    class RequiresGradBranch(nn.Module):
        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            value = batch["x"]
            return value * (2 if value.requires_grad else 3)

    base = torch.tensor((1.25, -0.5), dtype=torch.float32, device="cuda")
    initial = base.detach().requires_grad_(initial_requires_grad)
    calculate = compile_calculation(RequiresGradBranch(), {"x": initial})
    flags = (True, False, True) if initial_requires_grad else (False, True, False)

    for requires_grad in flags:
        value = base.detach().requires_grad_(requires_grad)
        result = calculate({"x": value})
        scale = 2 if requires_grad else 3
        torch.testing.assert_close(result, value * scale)
        if requires_grad:
            gradient = torch.autograd.grad(result.sum(), value)[0]
            torch.testing.assert_close(gradient, torch.full_like(value, scale))
        else:
            assert not result.requires_grad

    assert len(compiled_runners) == 2


def test_compile_rejects_forward_unsupported_declaration_before_tracing() -> None:
    class ForwardUnsupported(nn.Module):
        spec = _composition_spec()
        canonical_derivatives = DerivativeSupport(
            forward=False,
            input_adjoints=False,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
        canonical_transforms = TransformSupport(
            dynamic_fx=True,
            compilation=True,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=False,
        )

        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            del batch
            raise AssertionError("unsupported numerical forward must not be entered")

    with pytest.raises(ValueError, match="does not support canonical forward"):
        compile_calculation(ForwardUnsupported(), _batch())


@pytest.mark.parametrize("predicate", ("stride", "contiguous"))
def test_layout_guards_select_truthful_symbolic_variants(
    monkeypatch: pytest.MonkeyPatch, predicate: str
) -> None:
    compiled_graphs: list[object] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        compiled_graphs.append((graph, fullgraph))
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)

    class LayoutBranch(nn.Module):
        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            value = batch["x"]
            predicate_value = (
                value.stride(0) == 3 if predicate == "stride" else value.is_contiguous()
            )
            return value * (2 if predicate_value else 3)

    contiguous = torch.ones((4, 3), dtype=torch.float32)
    transposed = torch.ones((3, 4), dtype=torch.float32).mT
    padded = torch.empty_strided((4, 3), (5, 1), dtype=torch.float32).fill_(1)
    calculate = compile_calculation(LayoutBranch(), {"x": contiguous})

    torch.testing.assert_close(calculate({"x": contiguous}), contiguous * 2)
    torch.testing.assert_close(calculate({"x": transposed}), transposed * 3)
    torch.testing.assert_close(calculate({"x": padded}), padded * 3)
    assert len(compiled_graphs) == 3

    wider = torch.ones((4, 5), dtype=torch.float32)
    wider_again = torch.ones((4, 7), dtype=torch.float32)
    multiplier = 2 if predicate == "contiguous" else 3
    torch.testing.assert_close(calculate({"x": wider}), wider * multiplier)
    torch.testing.assert_close(calculate({"x": wider_again}), wider_again * multiplier)
    assert len(compiled_graphs) == (4 if predicate == "stride" else 3)


def test_storage_offset_selects_truthful_symbolic_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled_graphs: list[object] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        compiled_graphs.append((graph, fullgraph))
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)

    class OffsetBranch(nn.Module):
        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            value = batch["x"]
            return value * (2 if value.storage_offset() == 0 else 3)

    contiguous = torch.ones((4, 4), dtype=torch.float32)
    offset = torch.ones((5, 4), dtype=torch.float32)[1:]
    assert contiguous.shape == offset.shape
    assert contiguous.stride() == offset.stride()
    assert contiguous.storage_offset() != offset.storage_offset()
    calculate = compile_calculation(OffsetBranch(), {"x": contiguous})

    torch.testing.assert_close(calculate({"x": contiguous}), contiguous * 2)
    torch.testing.assert_close(calculate({"x": offset}), offset * 3)
    assert len(compiled_graphs) == 2


def test_actual_compiler_preserves_composed_derivative_and_parameter_gradients() -> None:
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile is unavailable")
    model = _ComposedEnergy()
    batch = _batch()
    calculate = compile_calculation(model, batch)
    eager_outputs = model(batch)
    eager_loss = eager_outputs["forces"].square().sum() + eager_outputs["stress"].square().sum()
    eager_loss.backward()
    eager_native_gradient = model.native.scale.grad.detach().clone()
    eager_external_gradient = model.external.scale.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    outputs = calculate(batch)

    assert tuple(outputs) == ("energy", "forces", "stress")
    assert outputs["energy"].shape == (2, 1)
    assert outputs["forces"].shape == (4, 3)
    assert outputs["stress"].shape == (2, 3, 3)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(outputs[name], eager_outputs[name], rtol=2e-3, atol=2e-5)
    loss = outputs["forces"].square().sum() + outputs["stress"].square().sum()
    loss.backward()
    assert model.native.scale.grad is not None
    assert model.external.scale.grad is not None
    assert torch.isfinite(model.native.scale.grad)
    assert torch.isfinite(model.external.scale.grad)
    torch.testing.assert_close(model.native.scale.grad, eager_native_gradient, rtol=2e-3, atol=2e-5)
    torch.testing.assert_close(
        model.external.scale.grad, eager_external_gradient, rtol=2e-3, atol=2e-5
    )


def test_silu_backward_decomposition_supports_compiled_higher_derivatives() -> None:
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile is unavailable")

    graph = Graph()
    grad_output = graph.placeholder("grad_output")
    value = graph.placeholder("value")
    backward = graph.call_function(torch.ops.aten.silu_backward.default, (grad_output, value))
    graph.output(backward)
    graph_module = GraphModule(nn.Module(), graph)
    _decompose_silu_backward(graph_module)

    assert all(
        node.target is not torch.ops.aten.silu_backward.default for node in graph_module.graph.nodes
    )
    compiled = torch.compile(graph_module, fullgraph=True)
    grad_input = torch.tensor([0.7, -1.2, 0.3], requires_grad=True)
    input_value = torch.tensor([-1.1, 0.2, 2.0], requires_grad=True)
    probe = torch.tensor([1.0, -0.5, 0.25])
    actual = compiled(grad_input, input_value)
    actual_gradients = torch.autograd.grad((actual * probe).sum(), (grad_input, input_value))

    reference_grad = grad_input.detach().clone().requires_grad_(True)
    reference_value = input_value.detach().clone().requires_grad_(True)
    silu_gradient = torch.autograd.grad(
        torch.nn.functional.silu(reference_value).sum(), reference_value, create_graph=True
    )[0]
    reference = reference_grad * silu_gradient
    reference_gradients = torch.autograd.grad(
        (reference * probe).sum(), (reference_grad, reference_value)
    )

    torch.testing.assert_close(
        actual.detach(),
        torch.ops.aten.silu_backward.default(grad_input.detach(), input_value.detach()),
    )
    for actual_gradient, reference_gradient in zip(
        actual_gradients, reference_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, reference_gradient)


def test_required_fullgraph_policy_comes_from_derivative_declaration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings: list[bool] = []

    def use_fx_graph(graph: object, *, fullgraph: bool = False):
        settings.append(fullgraph)
        return graph

    monkeypatch.setattr(compilation, "create_compiled_runner", use_fx_graph)
    model = _ComposedEnergy(fullgraph_derivatives=True)
    compile_calculation(model, _batch(), fullgraph=False)
    assert settings == [True]


def test_state_mutation_and_hidden_detached_alias_are_rejected_without_mutation() -> None:
    class Mutating(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("count", torch.tensor(2.0), persistent=False)

        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            self.count.add_(1)
            return batch["features"] + self.count

    mutating = Mutating()
    with pytest.raises(ValueError, match="cannot mutate registered"):
        compile_calculation(mutating, {"features": torch.ones(2)})
    torch.testing.assert_close(mutating.count, torch.tensor(2.0))

    class ReplacingBuffer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("offset", torch.tensor(2.0), persistent=False)

        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            self.offset = self.offset + 1
            return batch["features"] * self.offset

    replacing = ReplacingBuffer()
    with pytest.raises(ValueError, match="cannot replace registered"):
        compile_calculation(replacing, {"features": torch.ones(2)})
    torch.testing.assert_close(replacing.offset, torch.tensor(2.0))

    class ForeachMutating(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("offset", torch.tensor(2.0), persistent=False)

        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            torch._foreach_add_([self.offset], 1)
            return batch["features"] * self.offset

    foreach_mutating = ForeachMutating()
    with pytest.raises(ValueError, match="cannot mutate registered"):
        compile_calculation(foreach_mutating, {"features": torch.ones(2)})
    torch.testing.assert_close(foreach_mutating.offset, torch.tensor(2.0))

    class HiddenAlias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(2.0))
            self.cached_weight = self.weight.detach()

        def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
            return batch["features"] * self.cached_weight

    with pytest.raises(ValueError, match="detached alias"):
        compile_calculation(HiddenAlias(), {"features": torch.ones(2)})


@pytest.mark.cuda
def test_actual_sevennet_mapping_route_keeps_native_and_external_live_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    class SevenNetComposition(nn.Module):
        def __init__(self, native: nn.Module) -> None:
            super().__init__()
            self.native = native
            self.external = _ExternalEnergy().to("cuda")
            self.spec = _composition_spec(
                energy_dtype=native.spec.outputs["energy"].tensor.native_dtype
            )
            self.canonical_derivatives = DerivativeSupport(
                forward=True,
                input_adjoints=True,
                parameter_gradients=True,
                force_stress_parameter_gradients=True,
            )
            self.canonical_transforms = TransformSupport(
                dynamic_fx=True,
                compilation=True,
                halo=False,
                fullgraph_forward_required=False,
                fullgraph_derivatives_required=False,
            )

        def forward(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            inputs, geometry = coo_geometry(batch, forces=True, stress=True)
            raw = self.native(inputs)
            energy = raw["energy"] + self.external(geometry)
            return resolve_outputs(
                {"energy": energy},
                geometry,
                PotentialRequest(("energy", "forces", "stress")),
                spec=self.spec,
                create_graph=True,
            )

    native = SevenNetModel(
        SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4),
        device="cuda",
        validate_inputs=False,
    ).eval()
    model = SevenNetComposition(native)
    batch = _batch(device="cuda")
    batch.pop("features")
    batch.pop("edge_features")
    real_compile_runner = compilation.create_compiled_runner
    graph_policies: list[bool] = []

    def record_policy(graph: object, *, fullgraph: bool = False):
        graph_policies.append(fullgraph)
        return real_compile_runner(graph, fullgraph=fullgraph)

    monkeypatch.setattr(compilation, "create_compiled_runner", record_policy)
    calculate = compile_calculation(model, batch, fullgraph=False)
    assert graph_policies == [False]

    eager_outputs = model(batch)
    outputs = calculate(batch)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(outputs[name], eager_outputs[name], rtol=2e-3, atol=2e-5)
    eager_loss = eager_outputs["forces"].square().sum() + eager_outputs["stress"].square().sum()
    eager_loss.backward()
    native_parameter = next(
        parameter
        for parameter in native.parameters()
        if parameter.requires_grad and parameter.grad is not None
    )
    eager_native_gradient = native_parameter.grad.detach().clone()
    eager_external_gradient = model.external.scale.grad.detach().clone()
    assert torch.isfinite(eager_native_gradient).all()
    assert torch.isfinite(eager_external_gradient)
    model.zero_grad(set_to_none=True)

    loss = outputs["forces"].square().sum() + outputs["stress"].square().sum()
    loss.backward()
    assert native_parameter.grad is not None
    assert model.external.scale.grad is not None
    assert torch.isfinite(native_parameter.grad).all()
    assert torch.isfinite(model.external.scale.grad)
    torch.testing.assert_close(native_parameter.grad, eager_native_gradient, rtol=2e-3, atol=2e-5)
    torch.testing.assert_close(
        model.external.scale.grad, eager_external_gradient, rtol=2e-3, atol=2e-5
    )

    live_updates = (
        (native_parameter, 0.01),
        (native.radial_embedding.basis.prefactor, 0.1),
        (model.external.scale, 0.2),
        (model.external.default, 0.5),
    )
    before = outputs["energy"].detach().clone()
    for state, increment in live_updates:
        with torch.no_grad():
            state.add_(increment)
        after = calculate(batch)["energy"]
        assert not torch.allclose(before, after)
        before = after.detach().clone()


@pytest.mark.cuda
def test_actual_mace_mapping_composition_keeps_gradients_and_live_state() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    class MACEComposition(nn.Module):
        def __init__(self, native: MACEModel) -> None:
            super().__init__()
            self.native = native
            self.external = _ExternalEnergy().to("cuda")
            self.spec = native.spec
            self.canonical_derivatives = native.canonical_derivatives
            self.canonical_transforms = native.canonical_transforms

        def forward(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            inputs, geometry = coo_geometry(batch, forces=True, stress=True)
            native_outputs = self.native(inputs)
            energy = native_outputs["energy"] + self.external(geometry)
            return resolve_outputs(
                {"energy": energy},
                geometry,
                PotentialRequest(("energy", "forces", "stress")),
                spec=self.spec,
                create_graph=True,
            )

    native = MACEModel(
        MACEConfig(
            atomic_numbers=(1, 8),
            hidden_irreps="4x0e + 4x1o",
            num_interactions=1,
            correlation=2,
            radial_mlp_hidden_channels=(8,),
        ),
        device="cuda",
        validate_inputs=False,
    ).eval()
    model = MACEComposition(native)
    batch = _batch(device="cuda")
    batch.pop("features")
    batch.pop("edge_features")
    calculate = compile_calculation(model, batch, fullgraph=True)

    request = PotentialRequest(("energy", "forces", "stress"))
    eager_outputs = model(batch)
    outputs = calculate(batch)
    for name in request.outputs:
        torch.testing.assert_close(outputs[name], eager_outputs[name], rtol=2e-3, atol=2e-5)

    def mixed_loss(values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return (
            values["energy"].square().sum()
            + 0.1 * values["forces"].square().sum()
            + 0.05 * values["stress"].square().sum()
        )

    model.zero_grad(set_to_none=True)
    mixed_loss(eager_outputs).backward()
    eager_gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    assert eager_gradients
    native_gradient_names = tuple(name for name in eager_gradients if name.startswith("native."))
    assert native_gradient_names
    assert "external.scale" in eager_gradients
    assert all(torch.isfinite(gradient).all() for gradient in eager_gradients.values())

    model.zero_grad(set_to_none=True)
    mixed_loss(outputs).backward()
    compiled_gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    assert compiled_gradients.keys() == eager_gradients.keys()
    assert all(torch.isfinite(gradient).all() for gradient in compiled_gradients.values())
    for name, expected in eager_gradients.items():
        torch.testing.assert_close(
            compiled_gradients[name], expected, rtol=2e-3, atol=2e-5, msg=name
        )

    before = outputs["energy"].detach().clone()
    for parameter in (
        dict(model.named_parameters())[native_gradient_names[0]],
        model.external.scale,
    ):
        with torch.no_grad():
            parameter.add_(0.01)
        updated = calculate(batch)["energy"]
        assert not torch.allclose(before, updated)
        before = updated.detach().clone()


@pytest.mark.parametrize("build_grad_enabled", [False, True])
def test_compiled_derivatives_preserve_capture_and_replay_contexts(
    monkeypatch: pytest.MonkeyPatch, build_grad_enabled: bool
) -> None:
    captured: list[GraphModule] = []

    def compile_fx(graph: GraphModule, *, fullgraph: bool = False):
        assert fullgraph
        captured.append(graph)
        return torch.compile(graph, backend="eager", dynamic=True, fullgraph=True)

    monkeypatch.setattr(compilation, "create_compiled_runner", compile_fx)
    model = _ComposedEnergy()
    batch = _batch()
    expected = model(batch)
    with torch.set_grad_enabled(build_grad_enabled):
        calculate = compile_calculation(model, batch, fullgraph=True)
        initial = calculate(batch)
    for name in expected:
        torch.testing.assert_close(initial[name], expected[name])
    assert len(captured) == 1

    for inference, enabled in ((False, True), (False, False), (True, False), (True, True)):
        with torch.inference_mode(inference), torch.set_grad_enabled(enabled):
            actual = calculate(batch)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name])
    assert len(captured) == 1

    variant = {**batch, "features": batch["features"].double()}
    with torch.no_grad():
        actual = calculate(variant)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert len(captured) == 2

    inference_variant = {**batch, "features": batch["features"].half()}
    for enabled in (False, True):
        with torch.inference_mode(), torch.set_grad_enabled(enabled):
            with pytest.raises(RuntimeError, match="Energy-derived outputs do not support"):
                compile_calculation(model, batch, fullgraph=True)
            with pytest.raises(RuntimeError, match="Energy-derived outputs do not support"):
                calculate(inference_variant)
    assert len(captured) == 2
    actual = calculate(inference_variant)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    assert len(captured) == 3


@pytest.mark.parametrize("compile_derivatives", [False, True])
@pytest.mark.parametrize("mode", ["positions", "independent_edges"])
def test_derivative_predictor_owns_context_for_setup_rebuild_and_diagnostics(
    monkeypatch: pytest.MonkeyPatch, compile_derivatives: bool, mode: str
) -> None:
    def compile_eager(model, *, fullgraph: bool = False):
        return torch.compile(model, backend="eager", dynamic=True, fullgraph=fullgraph)

    monkeypatch.setattr(compilation, "create_compiled_runner", compile_eager)
    monkeypatch.setattr(shared_runners, "create_compiled_runner", compile_eager)
    model = _CompleteEnergy().eval()
    model.spec = replace(model.spec, outputs={**model.spec.outputs, "stress": StressFromEnergy()})
    model.validate_inputs = True
    batch = {
        name: value for name, value in _batch().items() if name not in {"features", "edge_features"}
    }
    if mode == "independent_edges":
        prepared, _ = coo_geometry(batch)
        batch["edge_vectors"] = prepared["edge_vectors"]
        del batch["positions"]
    request = PotentialRequest(("energy", "forces", "stress"))
    inputs, geometry = coo_geometry(batch, mode=mode, forces=True, stress=True)
    expected = resolve_outputs(
        model(inputs), geometry, request, spec=model.spec, create_graph=False
    )

    with torch.no_grad():
        predictor = make_predictor(
            model, batch, request, compile_derivatives=compile_derivatives, freeze_parameters=False
        )
        initial = predictor(batch)
        model.scale = nn.Parameter(model.scale.detach() * 2)
        replaced = predictor(batch)
    for name in request.outputs:
        torch.testing.assert_close(initial[name], expected[name])
        torch.testing.assert_close(replaced[name], expected[name] * 2)
        assert not replaced[name].requires_grad
    assert expected["forces"].abs().sum() > 0
    assert expected["stress"].abs().sum() > 0

    geometry_key = "positions" if mode == "positions" else "edge_vectors"
    nonfinite = {**batch, geometry_key: batch[geometry_key].clone()}
    nonfinite[geometry_key][0, 0] = torch.nan
    with torch.no_grad(), pytest.raises(ValueError, match="vectors must be finite"):
        predictor(nonfinite)
    missing_cell = {name: value for name, value in batch.items() if name != "cell"}
    with torch.no_grad(), pytest.raises(ValueError, match="derived stress requires cell"):
        predictor(missing_cell)


def test_training_derivative_runner_owns_context_for_setup_and_parameter_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        compilation,
        "create_compiled_runner",
        lambda model, *, fullgraph=False: torch.compile(
            model, backend="eager", dynamic=True, fullgraph=fullgraph
        ),
    )
    model = _CompleteEnergy()
    model.spec = replace(model.spec, outputs={**model.spec.outputs, "stress": StressFromEnergy()})
    model.validate_inputs = True
    batch = {
        name: value for name, value in _batch().items() if name not in {"features", "edge_features"}
    }
    request = PotentialRequest(("forces", "stress"))
    with torch.no_grad():
        runner = make_training_runner(model, batch, request)
        outputs = runner(batch)
    loss = sum(value.square().sum() for value in outputs.values())
    loss.backward()
    assert model.scale.grad is not None
    assert torch.isfinite(model.scale.grad)
    assert model.scale.grad.abs() > 0
