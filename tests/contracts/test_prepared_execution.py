# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public prepared-execution contracts with a typed deterministic fixture."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial

import pytest
import torch
from torch import nn

import nvalchemi_models.compilation as shared_compilation
import nvalchemi_models.runners as shared_runners
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import (
    DerivativeSupport,
    TransformSupport,
    _OperationBinding,
    _OperationCandidate,
    prepare_execution,
)
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    TensorSpec,
)


def _tensor(shape: str, quantity: str, unit: str | None = None) -> TensorSpec:
    """Build a float32 tensor declaration for the synthetic model contracts."""
    return TensorSpec(shape=shape, native_dtype=torch.float32, quantity=quantity, unit=unit)


_UNSAFE_OPERATION_TENSOR = torch.tensor(2.0)
_UNSAFE_OPERATION_MODULE = nn.Identity()


@dataclass(frozen=True)
class _ToyConstruction:
    """Version marker used to reconstruct the non-neighbor fixture."""

    version: int = 1


@dataclass(frozen=True)
class _GeometryConstruction:
    """Version marker used to reconstruct the COO derivative fixture."""

    version: int = 1


class _ModeFactor(nn.Module):
    """Make per-module train/eval state numerically observable."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Scale values differently in training and evaluation modes."""
        return values * (2.0 if self.training else 3.0)


class _ToyModel(nn.Module):
    """Small model with a nonpersistent consumed default and typed rebuild."""

    def __init__(self, *, fail_builder: bool = False) -> None:
        """Initialize live state and declarations for the prepared-call contracts."""
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("default_offset", torch.tensor(1.0), persistent=False)
        self.mode_factor = _ModeFactor()
        self.fail_builder = fail_builder
        self._spec = ModelSpec(
            representation=RepresentationSpec(name="toy", assumptions=()),
            neighbors=(),
            required_inputs=frozenset({"features"}),
            optional_inputs=frozenset({"batch_idx", "batch_ptr"}),
            tensors={
                "features": _tensor("[N]", "feature"),
                "batch_idx": TensorSpec(
                    shape="[N]", native_dtype=torch.int32, quantity="graph_index", unit=None
                ),
                "batch_ptr": TensorSpec(
                    shape="[B+1]", native_dtype=torch.int32, quantity="graph_pointer", unit=None
                ),
            },
            conditioning={},
            outputs={
                "energy": DirectOutput(tensor=_tensor("[B,1]", "energy", "eV")),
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
        """Return the immutable synthetic mapping contract."""
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Declare the fixture's forward, input and parameter-gradient support."""
        return self._derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Declare the fixture's dynamic-FX and compilation support."""
        return self._transforms

    @classmethod
    def from_construction(
        cls,
        construction: _ToyConstruction,
        *,
        device: torch.device | None = None,
        validate_inputs: bool = False,
    ) -> _ToyModel:
        """Rebuild the model from its versioned typed construction record."""
        if construction.version != 1:
            raise ValueError("unsupported toy construction")
        del validate_inputs
        model = cls()
        return model if device is None else model.to(device=device)

    def export_construction(self) -> _ToyConstruction:
        """Export the typed record required for specialized execution."""
        return _ToyConstruction()

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Check the consumed feature input and optional finite-value diagnostics."""
        if not isinstance(inputs, Mapping) or "features" not in inputs:
            raise ValueError("features are required")
        if check_values and not torch.isfinite(inputs["features"]).all():
            raise ValueError("features must be finite")

    def _canonical_operation(self, values: torch.Tensor) -> torch.Tensor:
        """Return the fixture's unchanged canonical feature operation."""
        return values

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Build no substitutions, or raise to test preparation failure atomicity."""
        del mode, state, example_inputs
        if self.fail_builder:
            raise RuntimeError("synthetic operation builder failed")
        return ()

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, object] | None = None,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Apply the invocation-local feature operation before energy assembly."""
        del halo
        operation = self._canonical_operation
        if operation_table is not None:
            operation = operation_table.get("feature_transform", operation)
        values = self.mode_factor(operation(inputs["features"]))
        return {"energy": (values.sum() * self.weight + self.default_offset).reshape(1, 1)}

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Evaluate the canonical fixture through its private operation seam."""
        return self._forward_with_operations(inputs, halo=halo)


@dataclass(frozen=True)
class _ForwardOnlyConstruction:
    """Version marker used to reconstruct the forward-only fixture."""

    version: int = 1


class _ForwardOnlyModel(nn.Module):
    """Canonical-only fixture with no private prepared-operation fallback."""

    _spec = _ToyModel().spec
    _derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=False,
        parameter_gradients=False,
        force_stress_parameter_gradients=False,
    )
    _transforms = TransformSupport(
        dynamic_fx=True,
        compilation=True,
        halo=False,
        fullgraph_forward_required=True,
        fullgraph_derivatives_required=False,
    )

    @property
    def spec(self) -> ModelSpec:
        """Return the immutable synthetic mapping contract."""
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Declare direct forward support without derivative guarantees."""
        return self._derivatives

    @property
    def canonical_transforms(self) -> TransformSupport:
        """Declare the forward route's compilation support."""
        return self._transforms

    @classmethod
    def from_construction(
        cls,
        construction: _ForwardOnlyConstruction,
        *,
        device: torch.device | None = None,
        validate_inputs: bool = False,
    ) -> _ForwardOnlyModel:
        """Rebuild the fixture from its typed construction record."""
        if construction.version != 1:
            raise ValueError("unsupported forward-only construction")
        del validate_inputs
        model = cls()
        return model if device is None else model.to(device=device)

    def export_construction(self) -> _ForwardOnlyConstruction:
        """Export the typed record required for specialized execution."""
        return _ForwardOnlyConstruction()

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Check the required feature tensor and optional finite values."""
        if not isinstance(inputs, Mapping) or "features" not in inputs:
            raise ValueError("features are required")
        if check_values and not torch.isfinite(inputs["features"]).all():
            raise ValueError("features must be finite")

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Return direct energy through the model's only numerical entry point."""
        del halo
        return {"energy": (inputs["features"].sum() * 2.0).reshape(1, 1)}


class _CountedOperation(nn.Module):
    """Track whether compiler validation invokes a candidate prematurely."""

    def __init__(self) -> None:
        """Start with no operation calls recorded."""
        super().__init__()
        self.invocations = 0

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Count and return the input unchanged."""
        self.invocations += 1
        return values


class _GlobalTensorOperation(_CountedOperation):
    """Reference a forbidden module-global tensor from a registered method."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Count and scale by the direct global tensor reference."""
        self.invocations += 1
        return values * _UNSAFE_OPERATION_TENSOR


class _GlobalModuleOperation(_CountedOperation):
    """Reference a forbidden module instance from a registered method."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Count and call the direct global module instance."""
        self.invocations += 1
        return _UNSAFE_OPERATION_MODULE(values)


class _InjectedOperationToyModel(_ToyModel):
    """Expose one supplied callable for compiler-binding rejection contracts."""

    def __init__(self, operation: Callable[..., torch.Tensor] | None = None) -> None:
        """Store a candidate and initialize its invocation counter."""
        super().__init__()
        self.private_operation = operation
        self.operation_invocations = 0

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Select the supplied callable without adapting or invoking it."""
        del mode, state, example_inputs
        return (
            _OperationBinding(
                path="feature_transform",
                canonical_name="canonical.identity",
                canonical=self._canonical_operation,
                alternatives=(
                    _OperationCandidate(
                        name="candidate.injected",
                        operation=self.private_operation,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                ),
            ),
        )

    def _counted_identity(self, values: torch.Tensor) -> torch.Tensor:
        """Count a callback that must remain untouched during compiler preflight."""
        self.operation_invocations += 1
        return values

    def _stateful_default(
        self,
        values: torch.Tensor,
        cache: list[int] = [],
    ) -> torch.Tensor:
        """Expose mutable default state for the compiler-binding guard."""
        cache.append(1)
        self.operation_invocations += 1
        return values


class _ClosureMutatingToyModel(_InjectedOperationToyModel):
    """Capture the reconstructed model in an unsafe selected operation."""

    def __init__(self) -> None:
        """Create a closure that changes only its bound call model when invoked."""
        super().__init__()

        def mutate_snapshot(values: torch.Tensor) -> torch.Tensor:
            """Count the call and mutate this model's nonpersistent default."""
            self.operation_invocations += 1
            self.default_offset.add_(1.0)
            return values

        self.private_operation = mutate_snapshot


def _operation_owner_for(kind: str, model: _InjectedOperationToyModel) -> nn.Module:
    """Attach or create the registered owner used by one unsafe candidate case."""
    if kind == "closure":
        assert isinstance(model, _ClosureMutatingToyModel)
        return model
    if kind == "partial":
        model.private_operation = partial(model._counted_identity)
        return model
    if kind == "unrelated-owner":
        owner = _CountedOperation()
        model.private_operation = owner.forward
        return owner
    if kind == "mutable-default":
        model.private_operation = model._stateful_default
        return model
    if kind == "global-tensor":
        owner = _GlobalTensorOperation()
        model.operation_owner = owner
        model.private_operation = owner.forward
        return owner
    if kind == "global-module":
        owner = _GlobalModuleOperation()
        model.operation_owner = owner
        model.private_operation = owner.forward
        return owner
    raise AssertionError(f"unknown test operation kind: {kind}")


class _PreparedToyCalculation(nn.Module):
    """Register a model and invoke its prepared callable for compile tests."""

    def __init__(self, model: nn.Module, execution: object) -> None:
        """Store the canonical child and prepared execution attribute."""
        super().__init__()
        self.model = model
        self.execution = execution

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """Return the selected operation route's output mapping."""
        return self.execution(inputs)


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


class _TraceMutationGeometryToyModel(_GeometryToyModel):
    """Inject controlled state or mode changes into a private trace copy."""

    def __init__(self) -> None:
        """Initialize the geometry fixture with tracing mutations disabled."""
        super().__init__()
        self.trace_behavior: str | None = None

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Apply the requested trace-only mutation before returning pair energy."""
        if self.trace_behavior in {"buffer", "raise_after_buffer"}:
            self.offset.add_(1.0)
        if self.trace_behavior == "mode":
            self.train()
        if self.trace_behavior == "raise_after_buffer":
            raise RuntimeError("trace failed after changing its private buffer")
        return super().forward(inputs, halo=halo)


class _FullgraphGeometryToyModel(_GeometryToyModel):
    """Select an operation with forward-only fullgraph requirements."""

    def __init__(self) -> None:
        """Register the scalar operation used by the optional forward route."""
        super().__init__()
        self.edge_candidate = _ScaledOperation(1.0)

    def _canonical_edge_operation(self, values: torch.Tensor) -> torch.Tensor:
        """Keep edge vectors unchanged on the canonical operation path."""
        return values

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Select an identity candidate whose raw route requires one graph."""
        del mode, state, example_inputs
        return (
            _OperationBinding(
                path="edge_transform",
                canonical_name="canonical.edges",
                canonical=self._canonical_edge_operation,
                alternatives=(
                    _OperationCandidate(
                        name="candidate.fullgraph_forward",
                        operation=self.edge_candidate.forward,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=TransformSupport(
                            dynamic_fx=True,
                            compilation=True,
                            halo=False,
                            fullgraph_forward_required=True,
                            fullgraph_derivatives_required=False,
                        ),
                    ),
                ),
            ),
        )

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, Callable[..., torch.Tensor]] | None = None,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Evaluate the quadratic edge energy through the selected operation."""
        if halo is not None:
            raise ValueError("halo is unsupported")
        values = inputs["edge_vectors"]
        if operation_table is not None:
            values = operation_table.get("edge_transform", self._canonical_edge_operation)(values)
        energy = self.scale * values.square().sum() + self.offset
        return {"energy": energy.reshape(1, 1)}

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Evaluate the canonical edge path when no private table is supplied."""
        return self._forward_with_operations(inputs, operation_table=None, halo=halo)


class _ScaledOperation(nn.Module):
    """Registered scalar feature transform for synthetic adapter tests."""

    def __init__(self, scale: float) -> None:
        """Store the invocation's fixed feature multiplier."""
        super().__init__()
        self.scale = scale

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Apply the selected multiplier without mutating model state."""
        return values * self.scale


class _OptionalToyModel(_ToyModel):
    """Expose eligible and coordinated ineligible operation candidates."""

    def __init__(self, *, grouped: bool = False) -> None:
        """Select whether the fixture declares a coordinated operation group."""
        super().__init__()
        self.grouped = grouped
        self.operation_candidates = nn.ModuleDict(
            {
                "fast": _ScaledOperation(5.0),
                "scaled": _ScaledOperation(4.0),
                "live": _ScaledOperation(2.0),
                "specialized": _ScaledOperation(4.0),
            }
        )

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Declare a standalone candidate or a group with one unavailable member."""
        del mode, state, example_inputs
        if self.grouped:
            return (
                _OperationBinding(
                    path="feature_transform",
                    canonical_name="canonical.identity",
                    canonical=self._canonical_operation,
                    alternatives=(
                        _OperationCandidate(
                            name="candidate.fast",
                            operation=self.operation_candidates["fast"].forward,
                            eligibility="eligible",
                            group="coordinated",
                            derivatives=self.canonical_derivatives,
                            transforms=self.canonical_transforms,
                        ),
                        _OperationCandidate(
                            name="candidate.unavailable",
                            operation=None,
                            eligibility="ineligible",
                            reason="shape contract was not met",
                            group="coordinated",
                        ),
                    ),
                ),
            )
        return (
            _OperationBinding(
                path="feature_transform",
                canonical_name="canonical.identity",
                canonical=self._canonical_operation,
                alternatives=(
                    _OperationCandidate(
                        name="candidate.scaled",
                        operation=self.operation_candidates["scaled"].forward,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                ),
            ),
        )


class _CrossBindingGroupToyModel(_ToyModel):
    """Expose one group that competes with a preferred standalone candidate."""

    def __init__(self) -> None:
        """Register every optional operation used by the competing paths."""
        super().__init__()
        self.operation_candidates = nn.ModuleDict(
            {
                "independent": _ScaledOperation(2.0),
                "group_features": _ScaledOperation(5.0),
                "group_energy": _ScaledOperation(7.0),
            }
        )

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Declare a two-path group whose first path prefers another candidate."""
        del mode, state, example_inputs
        return (
            _OperationBinding(
                path="feature_transform",
                canonical_name="canonical.features",
                canonical=self._canonical_operation,
                alternatives=(
                    _OperationCandidate(
                        name="candidate.independent",
                        operation=self.operation_candidates["independent"].forward,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                    _OperationCandidate(
                        name="candidate.group_features",
                        operation=self.operation_candidates["group_features"].forward,
                        eligibility="eligible",
                        group="paired",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                ),
            ),
            _OperationBinding(
                path="energy_transform",
                canonical_name="canonical.energy",
                canonical=self._canonical_operation,
                alternatives=(
                    _OperationCandidate(
                        name="candidate.group_energy",
                        operation=self.operation_candidates["group_energy"].forward,
                        eligibility="eligible",
                        group="paired",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                ),
            ),
        )

    def _forward_with_operations(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        operation_table: Mapping[str, Callable[..., torch.Tensor]] | None = None,
        halo: object | None = None,
    ) -> Mapping[str, torch.Tensor]:
        """Apply both selected operation paths to the synthetic energy."""
        if halo is not None:
            raise ValueError("halo is unsupported")
        operations = operation_table or {}
        features = operations.get("feature_transform", self._canonical_operation)(
            inputs["features"]
        )
        features = self.mode_factor(features)
        energy = features.sum() * self.weight + self.default_offset
        energy = operations.get("energy_transform", self._canonical_operation)(energy)
        return {"energy": energy.reshape(1, 1)}


class _StateSpecificOptionalToyModel(_OptionalToyModel):
    """Give live and specialized callables distinct, invocation-local operations."""

    def _build_execution_operations(
        self,
        *,
        mode: str,
        state: str,
        example_inputs: Mapping[str, torch.Tensor] | None,
    ) -> tuple[_OperationBinding, ...]:
        """Select a deterministic candidate based on the prepared state owner."""
        del mode, example_inputs
        name = f"candidate.{state}"
        return (
            _OperationBinding(
                path="feature_transform",
                canonical_name="canonical.identity",
                canonical=self._canonical_operation,
                alternatives=(
                    _OperationCandidate(
                        name=name,
                        operation=self.operation_candidates[state].forward,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                    ),
                ),
            ),
        )


def _inputs() -> dict[str, torch.Tensor]:
    """Return features with an input gradient enabled for adjoint checks."""
    return {"features": torch.tensor([0.5, 1.5], requires_grad=True)}


def test_public_support_records_validate_consistent_capabilities() -> None:
    """Reject derivative and fullgraph guarantees whose prerequisites are absent."""
    with pytest.raises(ValueError, match="requires forward"):
        DerivativeSupport(
            forward=False,
            input_adjoints=True,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
    with pytest.raises(ValueError, match="fullgraph requirements need compilation"):
        TransformSupport(
            dynamic_fx=True,
            compilation=False,
            halo=False,
            fullgraph_forward_required=True,
            fullgraph_derivatives_required=False,
        )


def test_live_execution_observes_values_and_rejects_structure_or_mode_changes() -> None:
    """Observe live in-place updates while rejecting replacement and mode changes."""
    model = _ToyModel().eval()
    execution = prepare_execution(model, state="live")
    batch = _inputs()
    first = execution(batch)["energy"]
    with torch.no_grad():
        model.weight.add_(1.0)
        model.default_offset.add_(2.0)
    second = execution(batch)["energy"]
    torch.testing.assert_close(second - first, torch.tensor([[8.0]]))

    model.weight = nn.Parameter(torch.tensor(8.0))
    with pytest.raises(RuntimeError, match="prepare_execution again"):
        execution(batch)

    model = _ToyModel()
    mode_execution = prepare_execution(model, state="live")
    model.eval()
    with pytest.raises(RuntimeError, match="modes or registered state changed"):
        mode_execution(batch)


def test_specialized_execution_copies_nonpersistent_defaults_and_keeps_input_gradients() -> None:
    """Keep specialized outputs stable while preserving input gradients and modes."""
    model = _ToyModel().eval()
    with torch.no_grad():
        model.default_offset.fill_(7.0)
    execution = prepare_execution(model, state="specialized")
    assert execution.report.derivatives.parameter_gradients is False
    assert execution.report.derivatives.input_adjoints is True

    batch = _inputs()
    output = execution(batch)["energy"]
    input_gradient = torch.autograd.grad(output.sum(), batch["features"])[0]
    torch.testing.assert_close(input_gradient, torch.full_like(batch["features"], 6.0))
    assert model.weight.grad is None

    with torch.no_grad():
        model.weight.add_(4.0)
        model.default_offset.sub_(5.0)
    model.train()
    torch.testing.assert_close(execution(batch)["energy"], output)


def test_capture_rejects_source_mutation_during_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a source tensor version change during typed snapshot construction."""
    model = _ToyModel().eval()
    export = model.export_construction

    def mutate_while_exporting() -> _ToyConstruction:
        """Change a source parameter between capture's coherence snapshots."""
        with torch.no_grad():
            model.weight.add_(1.0)
        return export()

    monkeypatch.setattr(model, "export_construction", mutate_while_exporting)
    with pytest.raises(
        RuntimeError, match="canonical model state changed during specialized preparation"
    ):
        prepare_execution(model, state="specialized")


def test_coexisting_live_and_specialized_executions_keep_independent_value_semantics() -> None:
    """Allow one live route and multiple snapshots to coexist over one model."""
    model = _ToyModel().eval()
    live = prepare_execution(model, state="live")
    specialized_before_update = prepare_execution(model, state="specialized")
    inputs = _inputs()
    live_initial = live(inputs)["energy"]
    specialized_initial = specialized_before_update(inputs)["energy"]

    with torch.no_grad():
        model.weight.add_(1.5)
        model.default_offset.add_(2.0)
    specialized_after_update = prepare_execution(model, state="specialized")
    live_updated = live(inputs)["energy"]

    torch.testing.assert_close(specialized_before_update(inputs)["energy"], specialized_initial)
    assert not torch.allclose(live_initial, live_updated)
    assert not torch.allclose(specialized_initial, specialized_after_update(inputs)["energy"])
    assert live.report.state == "live"
    assert specialized_before_update.report.state == "specialized"
    assert specialized_after_update.report.state == "specialized"


def test_prepared_execution_runs_through_predictor_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve live and specialized semantics when a predictor owns preparation."""
    monkeypatch.setattr(shared_runners, "create_compiled_runner", lambda model, **_: model)
    model = _ToyModel().eval()
    live = prepare_execution(model, state="live")
    specialized = prepare_execution(model, state="specialized")
    batch = {
        "features": torch.tensor([0.5, 1.5]),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    request = PotentialRequest(("energy",))
    live_predictor = make_predictor(live, batch, request, freeze_parameters=False)
    specialized_predictor = make_predictor(specialized, batch, request, freeze_parameters=False)
    specialized_value = specialized_predictor(batch)["energy"]

    with torch.no_grad():
        model.weight.add_(1.5)
        model.default_offset.add_(2.0)
    torch.testing.assert_close(specialized_predictor(batch)["energy"], specialized_value)
    assert not torch.allclose(live_predictor(batch)["energy"], specialized_value)


@pytest.mark.compile
@pytest.mark.parametrize("state", ("live", "specialized"))
def test_prepared_empty_operations_compile_through_predictor_factory(
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    """Run canonical-only prepared execution through the public compiled predictor."""
    compile_requests: list[bool] = []

    def compile_with_eager_backend(model: nn.Module, *, fullgraph: bool = False) -> nn.Module:
        """Keep Dynamo capture active while using its CPU eager backend."""
        compile_requests.append(fullgraph)
        return torch.compile(model, backend="eager", dynamic=True, fullgraph=fullgraph)

    monkeypatch.setattr(shared_runners, "create_compiled_runner", compile_with_eager_backend)
    model = _ForwardOnlyModel().eval()
    execution = prepare_execution(model, state=state)
    batch = {
        "features": torch.tensor([0.5, 1.5]),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }

    assert execution._report.operations == ()
    predictor = make_predictor(
        execution, batch, PotentialRequest(("energy",)), freeze_parameters=False
    )

    torch.testing.assert_close(predictor(batch)["energy"], torch.tensor([[4.0]]))
    assert compile_requests == [True]


@pytest.mark.parametrize("factory", ("predictor", "training"))
def test_compiled_runner_factories_guard_selected_operations_before_compilation(
    monkeypatch: pytest.MonkeyPatch,
    factory: str,
) -> None:
    """Guard raw-core convenience compilation while preserving direct calls."""
    model = _ClosureMutatingToyModel().eval()
    execution = prepare_execution(
        model,
        state="specialized" if factory == "predictor" else "live",
    )
    call_model = execution._call_model
    batch = _inputs()
    runner_batch = {
        **batch,
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    direct_output = execution(batch)
    assert "energy" in direct_output
    assert call_model.operation_invocations == 1
    torch.testing.assert_close(call_model.default_offset, torch.tensor(2.0))
    if call_model is not model:
        torch.testing.assert_close(model.default_offset, torch.tensor(1.0))

    def compilation_must_not_start(*args: object, **kwargs: object) -> None:
        """Prove operation validation precedes the compiler boundary."""
        del args, kwargs
        pytest.fail("unsupported selected operation reached compiled runner creation")

    monkeypatch.setattr(shared_runners, "create_compiled_runner", compilation_must_not_start)
    request = PotentialRequest(("energy",))
    with pytest.raises(
        TypeError,
        match="prepared operation 'feature_transform'.*unsupported",
    ):
        if factory == "predictor":
            make_predictor(execution, runner_batch, request, freeze_parameters=False)
        else:
            make_training_runner(execution, runner_batch, request)

    assert call_model.operation_invocations == 1
    torch.testing.assert_close(call_model.default_offset, torch.tensor(2.0))
    if call_model is not model:
        torch.testing.assert_close(model.default_offset, torch.tensor(1.0))
    assert "energy" in execution(batch)
    assert call_model.operation_invocations == 2
    torch.testing.assert_close(call_model.default_offset, torch.tensor(3.0))
    if call_model is not model:
        torch.testing.assert_close(model.default_offset, torch.tensor(1.0))


def test_compiled_runner_factory_accepts_registered_bound_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compile a convenience predictor with an operation owned by a child module."""
    monkeypatch.setattr(shared_runners, "create_compiled_runner", lambda model, **_: model)
    model = _OptionalToyModel().eval()
    execution = prepare_execution(model, state="live")
    batch = _inputs()
    expected = execution(batch)["energy"]
    runner_batch = {
        **batch,
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }

    predictor = make_predictor(
        execution, runner_batch, PotentialRequest(("energy",)), freeze_parameters=False
    )

    torch.testing.assert_close(predictor(runner_batch)["energy"], expected)


def test_specialized_execution_registers_its_snapshot_in_complete_derivative_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Register the specialized child while preserving the caller's source association."""
    model = _GeometryToyModel().eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }
    registered_models: list[nn.Module] = []
    registered_executions: list[object] = []

    def use_complete_calculation(
        calculation: nn.Module,
        _example_batch: Mapping[str, torch.Tensor],
        *,
        fullgraph: bool = False,
    ) -> nn.Module:
        """Retain the calculation to exercise its public complete-callable path."""
        del fullgraph
        registered_models.append(calculation.model)
        registered_executions.append(calculation.execution)
        return calculation

    monkeypatch.setattr(shared_runners, "compile_calculation", use_complete_calculation)
    request = PotentialRequest(("forces",))
    live = prepare_execution(model, state="live")
    specialized = prepare_execution(model, state="specialized")
    live_predictor = make_predictor(
        live, batch, request, compile_derivatives=True, freeze_parameters=False
    )
    specialized_predictor = make_predictor(
        specialized, batch, request, compile_derivatives=True, freeze_parameters=False
    )
    live_before = live_predictor(batch)["forces"]
    specialized_before = specialized_predictor(batch)["forces"]

    with torch.no_grad():
        model.scale.add_(1.0)
        model.offset.add_(2.0)
    live_after = live_predictor(batch)["forces"]
    specialized_after = specialized_predictor(batch)["forces"]

    assert len(registered_models) == 2
    assert registered_models[0] is model
    assert registered_models[1] is specialized._call_model
    assert registered_executions[0] is live
    assert registered_executions[1] is not specialized
    assert registered_executions[1]._canonical_model is registered_models[1]
    assert registered_executions[1]._call_model is registered_models[1]
    assert registered_executions[1]._signature == specialized._signature
    assert not torch.allclose(live_before, live_after)
    torch.testing.assert_close(specialized_after, specialized_before)


def test_specialized_compiled_force_predictor_ignores_source_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep complete specialized forces fixed after source mode and state changes."""
    model = _GeometryToyModel().eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }
    backend_policies: list[bool] = []
    compiled_graphs: list[nn.Module] = []

    def use_fx_graph(graph: nn.Module, *, fullgraph: bool = False) -> nn.Module:
        """Keep the actual complete calculation FX trace executable on CPU."""
        backend_policies.append(fullgraph)
        compiled_graphs.append(graph)
        return graph

    monkeypatch.setattr(shared_compilation, "create_compiled_runner", use_fx_graph)
    execution = prepare_execution(model, state="specialized")

    def setup_must_not_repeat(*args: object, **kwargs: object) -> None:
        """Fail if runner construction recaptures state or selects operations."""
        del args, kwargs
        pytest.fail("specialized construction or operation selection was repeated")

    snapshot = execution._call_model
    monkeypatch.setattr(model, "export_construction", setup_must_not_repeat)
    monkeypatch.setattr(snapshot, "export_construction", setup_must_not_repeat)
    monkeypatch.setattr(model, "_build_execution_operations", setup_must_not_repeat, raising=False)
    monkeypatch.setattr(
        snapshot,
        "_build_execution_operations",
        setup_must_not_repeat,
        raising=False,
    )
    predictor = make_predictor(
        execution,
        batch,
        PotentialRequest(("forces",)),
        compile_derivatives=True,
        freeze_parameters=False,
    )
    before = predictor(batch)["forces"]
    assert len(backend_policies) == 1
    assert len(compiled_graphs) == 1
    assert not tuple(compiled_graphs[0].named_parameters(remove_duplicate=False))
    assert not tuple(compiled_graphs[0].named_buffers(remove_duplicate=False))

    model.train()
    model.scale.requires_grad_(False)
    with torch.no_grad():
        model.scale.add_(4.0)
        model.offset.add_(3.0)
    model.scale = nn.Parameter(torch.tensor(19.0))

    after = predictor(batch)["forces"]
    torch.testing.assert_close(after, before)
    assert len(backend_policies) == 1

    # A new periodic-input variant must keep the original nonzero force values,
    # even though the source now has a different mode and replacement parameter.
    periodic = {
        **batch,
        "cell": torch.eye(3).unsqueeze(0) * 4,
        "pbc": torch.ones((1, 3), dtype=torch.bool),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32),
    }
    torch.testing.assert_close(predictor(periodic)["forces"], before)
    torch.testing.assert_close(predictor(batch)["forces"], before)
    assert len(backend_policies) == 2


@pytest.mark.parametrize(
    ("behavior", "message"),
    (
        ("buffer", "cannot mutate registered parameter or buffer state"),
        ("mode", "state, structure or mode changed during tracing"),
        ("raise_after_buffer", "trace failed after changing its private buffer"),
    ),
)
def test_specialized_complete_predictor_isolates_trace_mutations(
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
    message: str,
) -> None:
    """Reject trace mutations without changing the caller's specialized execution."""

    def use_fx_graph(graph: nn.Module, *, fullgraph: bool = False) -> nn.Module:
        """Keep the symbolic force graph executable on CPU."""
        del fullgraph
        return graph

    monkeypatch.setattr(shared_compilation, "create_compiled_runner", use_fx_graph)
    model = _TraceMutationGeometryToyModel().eval()
    execution = prepare_execution(model, state="specialized")
    snapshot = execution._call_model
    raw_batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }
    model_inputs = {
        "atomic_numbers": raw_batch["atomic_numbers"],
        "batch_idx": raw_batch["batch_idx"],
        "batch_ptr": raw_batch["batch_ptr"],
        "edge_index": raw_batch["edge_index"],
        "edge_vectors": raw_batch["positions"][1:] - raw_batch["positions"][:1],
    }

    def registered_values(module: nn.Module) -> dict[str, torch.Tensor]:
        """Copy registered tensors for caller/source failure-isolation checks."""
        return {
            name: value.detach().clone()
            for name, value in (list(module.named_parameters()) + list(module.named_buffers()))
        }

    source_values = registered_values(model)
    snapshot_values = registered_values(snapshot)
    source_modes = tuple(module.training for module in model.modules())
    snapshot_modes = tuple(module.training for module in snapshot.modules())
    expected = execution(model_inputs)["energy"]
    snapshot.trace_behavior = behavior

    with pytest.raises((RuntimeError, ValueError), match=message):
        make_predictor(
            execution,
            raw_batch,
            PotentialRequest(("forces",)),
            compile_derivatives=True,
            freeze_parameters=False,
        )

    snapshot.trace_behavior = None
    assert tuple(module.training for module in model.modules()) == source_modes
    assert tuple(module.training for module in snapshot.modules()) == snapshot_modes
    for name, value in registered_values(model).items():
        torch.testing.assert_close(value, source_values[name])
    for name, value in registered_values(snapshot).items():
        torch.testing.assert_close(value, snapshot_values[name])
    torch.testing.assert_close(execution(model_inputs)["energy"], expected)


@pytest.mark.parametrize("change", ("mode", "replacement"))
def test_live_compiled_force_predictor_rejects_stale_prepared_source(
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Reject live prepared execution after mode or registered-identity change."""

    def use_fx_graph(graph: nn.Module, *, fullgraph: bool = False) -> nn.Module:
        """Keep symbolic complete-calculation graphs executable on CPU."""
        del fullgraph
        return graph

    monkeypatch.setattr(shared_compilation, "create_compiled_runner", use_fx_graph)
    model = _GeometryToyModel().eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }
    predictor = make_predictor(
        prepare_execution(model, state="live"),
        batch,
        PotentialRequest(("forces",)),
        compile_derivatives=True,
        freeze_parameters=False,
    )
    if change == "mode":
        model.train()
    else:
        model.scale = nn.Parameter(torch.tensor(4.0))

    with pytest.raises(RuntimeError, match="prepare_execution again"):
        predictor(batch)


def test_unknown_mode_and_invalid_inputs_fail_explicitly() -> None:
    """Reject unimplemented modes and unsupported halo inputs."""
    model = _ToyModel()
    with pytest.raises(ValueError, match="unknown or unavailable execution mode"):
        prepare_execution(model, mode="auto")
    execution = prepare_execution(model, state="live")
    with pytest.raises(ValueError, match="does not support halo"):
        execution(_inputs(), halo=object())


def test_failed_preparation_does_not_change_existing_execution() -> None:
    """Propagate builder failure without invalidating an already prepared call."""
    model = _ToyModel()
    execution = prepare_execution(model, state="live")
    expected = execution(_inputs())["energy"]
    model.fail_builder = True
    with pytest.raises(RuntimeError, match="builder failed"):
        prepare_execution(model, state="live")
    torch.testing.assert_close(execution(_inputs())["energy"], expected)


def test_eligible_private_operation_is_selected_through_public_preparation() -> None:
    """Select and report a synthetic eligible operation through the public API."""
    model = _OptionalToyModel().eval()
    execution = prepare_execution(model, state="live")
    selection = execution._report.operations[0]
    assert selection.path == "feature_transform"
    assert selection.selected == "candidate.scaled"
    assert selection.alternatives[1].eligibility == "eligible"
    expected = ((torch.tensor([0.5, 1.5]) * 4.0) * 3.0).sum() * model.weight
    expected = expected + model.default_offset
    torch.testing.assert_close(execution(_inputs())["energy"].squeeze(), expected)


def test_coexisting_executions_keep_operation_bindings_invocation_local() -> None:
    """Keep different live/specialized candidate tables isolated on the same model."""
    model = _StateSpecificOptionalToyModel().eval()
    live = prepare_execution(model, state="live")
    specialized = prepare_execution(model, state="specialized")
    inputs = _inputs()

    live_value = live(inputs)["energy"]
    specialized_value = specialized(inputs)["energy"]
    assert live._report.operations[0].selected == "candidate.live"
    assert specialized._report.operations[0].selected == "candidate.specialized"
    torch.testing.assert_close(live(inputs)["energy"], live_value)
    torch.testing.assert_close(specialized(inputs)["energy"], specialized_value)


def test_ineligible_member_disables_its_coordinated_candidate_group() -> None:
    """Fall back atomically and explain why the eligible group member was skipped."""
    model = _OptionalToyModel(grouped=True).eval()
    execution = prepare_execution(model, state="live")
    selection = execution._report.operations[0]
    assert selection.selected == "canonical.identity"
    assert "coordinated group 'coordinated' disabled" in selection.alternatives[1].reason
    assert selection.alternatives[-1].reason == "shape contract was not met"
    torch.testing.assert_close(execution(_inputs())["energy"], model(_inputs())["energy"])


def test_preferred_candidate_disables_coordinated_group_across_bindings() -> None:
    """Fall back on every path when a competing first choice breaks a group."""
    model = _CrossBindingGroupToyModel().eval()
    execution = prepare_execution(model, state="live")
    selections = {selection.path: selection for selection in execution._report.operations}

    assert selections["feature_transform"].selected == "candidate.independent"
    assert selections["energy_transform"].selected == "canonical.energy"
    for selection in selections.values():
        group_alternative = next(
            alternative
            for alternative in selection.alternatives
            if alternative.name.startswith("candidate.group_")
        )
        assert "not selected atomically" in group_alternative.reason
        assert "member path 'feature_transform' prefers 'candidate.independent'" in (
            group_alternative.reason
        )

    features = _inputs()["features"]
    expected = ((features * 2.0).sum() * 3.0 * model.weight + model.default_offset).reshape(1, 1)
    torch.testing.assert_close(execution(_inputs())["energy"], expected)


@pytest.mark.parametrize(("forces", "expected_fullgraph"), ((False, True), (True, False)))
def test_compiler_fullgraph_policy_includes_prepared_route(
    monkeypatch: pytest.MonkeyPatch,
    forces: bool,
    expected_fullgraph: bool,
) -> None:
    """Apply selected prepared fullgraph guarantees to the active route only."""
    model = _FullgraphGeometryToyModel().eval()
    execution = prepare_execution(model, state="live")
    batch = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }
    policies: list[bool] = []

    def use_fx_graph(graph: nn.Module, *, fullgraph: bool = False) -> nn.Module:
        """Record the compile policy and keep the symbolic graph executable."""
        policies.append(fullgraph)
        return graph

    class PreparedGeometryCalculation(nn.Module):
        """Register canonical state and call the selected prepared execution."""

        def __init__(self) -> None:
            """Store the native child, prepared callable and route choice."""
            super().__init__()
            self.native = model
            self.execution = execution

        def forward(self, raw_batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
            """Build geometry and optionally resolve an energy-derived force."""
            inputs, geometry = coo_geometry(raw_batch, forces=forces)
            outputs = self.execution(inputs)
            if not forces:
                return outputs
            return resolve_outputs(
                outputs,
                geometry,
                PotentialRequest(("forces",)),
                spec=model.spec,
                create_graph=False,
            )

    calculation = PreparedGeometryCalculation()
    monkeypatch.setattr(shared_compilation, "create_compiled_runner", use_fx_graph)
    calculate = compile_calculation(calculation, batch, fullgraph=False)

    assert policies == [expected_fullgraph]
    actual = calculate(batch)
    expected = calculation(batch)
    assert tuple(actual) == tuple(expected)
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name])


def test_factory_rejects_an_unsupported_energy_derivative_from_report() -> None:
    """Reject a force request when the selected execution lacks input adjoints."""
    model = _ToyModel()
    model._derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=False,
        parameter_gradients=True,
        force_stress_parameter_gradients=False,
    )
    execution = prepare_execution(model, state="live")
    with pytest.raises(ValueError, match="does not support requested input derivatives"):
        make_predictor(
            execution,
            {"features": torch.ones(2)},
            PotentialRequest(("forces",)),
            freeze_parameters=False,
        )


@pytest.mark.parametrize(
    "kind",
    (
        "closure",
        "partial",
        "unrelated-owner",
        "mutable-default",
        "global-tensor",
        "global-module",
    ),
)
def test_compiler_rejects_unsafe_selected_operation_before_invocation(kind: str) -> None:
    """Reject hidden candidate state before tracing can invoke its callback."""
    model: _InjectedOperationToyModel
    if kind == "closure":
        model = _ClosureMutatingToyModel()
    else:
        model = _InjectedOperationToyModel()
    owner = _operation_owner_for(kind, model)
    execution = prepare_execution(model, state="specialized" if kind == "closure" else "live")
    assert execution._report.operations[0].selected == "candidate.injected"
    calculation = _PreparedToyCalculation(model, execution)

    with pytest.raises(
        TypeError,
        match="prepared operation 'feature_transform'.*unsupported",
    ):
        compile_calculation(calculation, {"features": torch.ones(2)})

    if isinstance(owner, _CountedOperation):
        assert owner.invocations == 0
    if kind in {"closure", "partial", "mutable-default"}:
        assert model.operation_invocations == 0
    if kind == "closure":
        snapshot = execution._call_model
        assert snapshot is not model
        assert snapshot.operation_invocations == 0
        torch.testing.assert_close(model.default_offset, torch.tensor(1.0))
        torch.testing.assert_close(snapshot.default_offset, torch.tensor(1.0))
    if kind == "mutable-default":
        assert model._stateful_default.__func__.__defaults__ == ([],)


def test_default_specialized_execution_preserves_canonical_ownership_and_public_report() -> None:
    """Default preparation owns frozen state and leaves canonical optimizer tensors live."""
    from dataclasses import fields

    model = _ToyModel().train()
    model.mode_factor.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    parameter = model.weight
    buffer = model.default_offset
    modes = tuple(module.training for module in model.modules())
    execution = prepare_execution(model)

    assert execution.report.state == "specialized"
    assert {field.name for field in fields(execution.report)} == {
        "state",
        "derivatives",
        "transforms",
        "selected_implementations",
    }
    assert execution.report.selected_implementations == ()
    assert model.weight is parameter is optimizer.param_groups[0]["params"][0]
    assert model.default_offset is buffer
    assert model.weight.requires_grad
    assert tuple(module.training for module in model.modules()) == modes
    assert tuple(module.training for module in execution._call_model.modules()) == modes
    assert execution._call_model.weight is not parameter
    assert execution._call_model.default_offset is not buffer
    assert not execution._call_model.weight.requires_grad
    before = execution(_inputs())["energy"]
    with torch.no_grad():
        parameter.add_(4)
        buffer.add_(8)
    torch.testing.assert_close(execution(_inputs())["energy"], before)


def test_validate_execution_checks_association_freshness_and_explicit_training_intent() -> None:
    """Validation checks declarations without rebuilding or modifying guarded state."""
    from nvalchemi_models.execution import validate_execution

    model = _ToyModel().eval()
    live = prepare_execution(model, state="live")
    specialized = prepare_execution(model)
    signature = live._signature
    parameter = model.weight
    request = PotentialRequest(("energy",))
    assert validate_execution(model, request, execution=live, training=True) is None
    assert validate_execution(model, request, training=True) is None
    assert validate_execution(model, request, execution=specialized) is None
    with pytest.raises(ValueError, match="parameter gradients"):
        validate_execution(model, request, execution=specialized, training=True)
    with pytest.raises(ValueError, match="exact model"):
        validate_execution(_ToyModel(), request, execution=live)
    with pytest.raises(ValueError, match="requested outputs"):
        validate_execution(model, PotentialRequest(("unknown",)), execution=live)
    with pytest.raises(TypeError, match="training must be boolean"):
        validate_execution(model, request, training=1)
    assert live._signature is signature
    assert model.weight is parameter and parameter.requires_grad
    model.train()
    with pytest.raises(RuntimeError, match="prepare_execution again"):
        validate_execution(model, request, execution=live)
    # The independent snapshot remains valid after source mode changes.
    assert validate_execution(model, request, execution=specialized) is None


def test_prepared_predictor_freezing_requires_opt_out_or_prior_freeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared factories never mutate trainability guarded by preparation."""
    monkeypatch.setattr(shared_runners, "create_compiled_runner", lambda fn, **kwargs: fn)
    model = _ToyModel().eval()
    execution = prepare_execution(model, state="live")
    batch = {
        **_inputs(),
        "batch_idx": torch.zeros(2, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
    }
    request = PotentialRequest(("energy",))
    parameter = model.weight
    with pytest.raises(ValueError, match="freeze_parameters=False.*prepare_execution again"):
        make_predictor(execution, batch, request)
    assert model.weight is parameter and parameter.requires_grad
    execution._validate_current_state()
    predictor = make_predictor(execution, batch, request, freeze_parameters=False)
    assert not predictor(batch)["energy"].requires_grad
    assert parameter.requires_grad
    model.requires_grad_(False)
    frozen = prepare_execution(model, state="live")
    assert not make_predictor(frozen, batch, request)(batch)["energy"].requires_grad
    assert not make_predictor(prepare_execution(_ToyModel()), batch, request)(batch)[
        "energy"
    ].requires_grad


@pytest.mark.parametrize(
    ("input_adjoints", "parameter_gradients", "outputs", "training", "message"),
    (
        (False, True, ("forces",), False, "requested input derivatives"),
        (True, False, ("energy",), True, "parameter gradients"),
        (True, True, ("forces",), True, "parameter gradients through energy-derived"),
    ),
)
def test_validate_execution_checks_declared_derivatives_for_the_requested_route(
    input_adjoints: bool,
    parameter_gradients: bool,
    outputs: tuple[str, ...],
    training: bool,
    message: str,
) -> None:
    """Apply declared derivative limits to each public request, independently of eval mode."""
    from nvalchemi_models.execution import validate_execution

    model = _ToyModel().eval()
    model._derivatives = DerivativeSupport(
        forward=True,
        input_adjoints=input_adjoints,
        parameter_gradients=parameter_gradients,
        force_stress_parameter_gradients=False,
    )
    execution = prepare_execution(model, state="live")
    for selected in (None, execution):
        assert validate_execution(model, PotentialRequest(("energy",)), execution=selected) is None
        with pytest.raises(ValueError, match=message):
            validate_execution(
                model, PotentialRequest(outputs), execution=selected, training=training
            )
