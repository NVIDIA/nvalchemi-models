# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default predictors compile geometry while resolving derivatives outside."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
import torch
from torch._dynamo.exc import Unsupported
from torch.fx.experimental.proxy_tensor import get_proxy_mode

import nvalchemi_models.runners as runners
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import derive
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import TensorSpec
from tests._support.analytical import AnalyticalPotential
from tests._support.analytical_reference import reference
from tests._support.family import GeometryInputMode, encode_coo_batch
from tests._support.scenarios import (
    DERIVATIVE_VALUE_SCENARIO,
    PERIODIC_THREE_SYSTEMS,
    GraphScenario,
)


@dataclass(frozen=True)
class _AnalyticalConstruction:
    """Typed construction marker for the independently specialized test model."""


class _ConstructiblePotential(AnalyticalPotential):
    """Add independent reconstruction to the analytical geometry fixture."""

    def export_construction(self) -> _AnalyticalConstruction:
        """Export the fixture's parameter-free construction record."""
        return _AnalyticalConstruction()

    @classmethod
    def from_construction(
        cls,
        construction: _AnalyticalConstruction,
        *,
        device: torch.device | None = None,
        validate_inputs: bool = False,
    ) -> _ConstructiblePotential:
        """Reconstruct identical modules before specialized state is copied."""
        assert isinstance(construction, _AnalyticalConstruction)
        return cls(validate_inputs=validate_inputs).to(device=device)


class _ConditionedPotential(AnalyticalPotential):
    """Expose custom metadata validation and observable strain-like input names."""

    def __init__(self) -> None:
        """Declare optional graph conditioning and legitimate private-looking keys."""
        super().__init__()
        names = {"conditioning", "_runner_strain", "_runner_strain_"}
        tensors = dict(self.spec.tensors)
        tensors.update(
            {
                name: TensorSpec(shape="[B]", native_dtype=torch.float32, quantity=name, unit=None)
                for name in names
            }
        )
        self.spec = replace(
            self.spec, optional_inputs=self.spec.optional_inputs | names, tensors=tensors
        )

    def validate_prepared_inputs(self, inputs, *, check_values: bool = False) -> None:
        """Require custom conditioning metadata before a prepared forward."""
        super().validate_prepared_inputs(inputs, check_values=check_values)
        value = inputs.get("conditioning")
        if value is not None and (
            value.shape != (inputs["batch_ptr"].shape[0] - 1,) or not value.is_floating_point()
        ):
            raise ValueError("conditioning must be floating [B]")

    def forward(self, inputs, *, halo=None):
        """Make declared strain-like inputs numerically visible in model energy."""
        outputs = super().forward(inputs, halo=halo)
        for name in ("_runner_strain", "_runner_strain_"):
            if name in inputs:
                outputs["energy"] = outputs["energy"] + inputs[name].reshape(-1, 1)
        return outputs


class _ComposedPotential(torch.nn.Module):
    """Call a registered child through its live prepared execution."""

    def __init__(self, native: AnalyticalPotential, storage: str) -> None:
        """Register the child and bind its prepared execution."""
        super().__init__()
        self.native = native
        execution = prepare_execution(native, state="live")
        self.storage = storage
        if storage == "direct":
            self.execution = execution
        elif storage == "list":
            self.executions = [execution]
        elif storage == "tuple":
            self.executions = (execution,)
        elif storage == "dict":
            self.executions = {"call": execution}
        elif storage == "set":
            self.executions = {execution}
        elif storage == "frozenset":
            self.executions = frozenset((execution,))
        else:
            shared = {"call": execution}
            cycle = [shared]
            cycle.append(cycle)
            shared["cycle"] = cycle
            self.executions = [(shared, shared)]
        self.spec = native.spec
        self.canonical_derivatives = native.canonical_derivatives
        self.canonical_transforms = native.canonical_transforms

    def validate_prepared_inputs(self, inputs, *, check_values: bool = False) -> None:
        """Validate inputs against the registered child's contract."""
        self.native.validate_prepared_inputs(inputs, check_values=check_values)

    def forward(self, inputs, *, halo=None):
        """Evaluate the child through its prepared execution."""
        if self.storage == "direct":
            execution = self.execution
        elif self.storage in ("list", "tuple"):
            execution = self.executions[0]
        elif self.storage == "dict":
            execution = self.executions["call"]
        elif self.storage in ("set", "frozenset"):
            execution = next(iter(self.executions))
        else:
            execution = self.executions[0][0]["call"]
        return execution(inputs, halo=halo)


def _batch(scenario: GraphScenario, mode: GeometryInputMode) -> dict[str, torch.Tensor]:
    """Encode ordinary raw inputs without supplying a distance graph."""
    batch = encode_coo_batch(scenario, torch.device("cpu"), mode)
    batch["edge_weights"] = torch.tensor(scenario.edge_weights, dtype=torch.float32)
    if mode == "edge_vectors":
        batch.pop("positions")
        batch.pop("edge_distances")
    return batch


@pytest.mark.parametrize("forces", (False, True))
def test_position_cell_virial_accumulates_in_fp64_before_late_scaling(forces: bool) -> None:
    batch = {
        "atomic_numbers": torch.ones(3, dtype=torch.int32),
        "positions": torch.tensor([[1e8, 0.0, 0.0], [1.0, 0.0, 0.0], [-1e8, 0.0, 0.0]]),
        "cell": torch.diag(torch.tensor([2.0, 3.0, 4.0])).unsqueeze(0),
        "batch_idx": torch.zeros(3, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32),
        "edge_index": torch.empty((2, 0), dtype=torch.int32),
        "edge_weights": torch.empty(0, dtype=torch.float32),
    }
    scale = torch.tensor(1.342, dtype=torch.float32)
    owned, geometry = runners._geometry_calculation_inputs(
        batch,
        AnalyticalPotential.spec,
        forces=forces,
        stress=True,
        geometry_mode="positions",
        position_cell_stress=True,
    )
    geometry = replace(
        geometry, _derivative_scale=scale, _derivative_seed=scale.double().reciprocal()
    )
    raw = owned["positions"][:, 0].sum().double() + owned["cell"][0, 0, 0].double() * 2
    physical = (raw * scale.double()).reshape(1, 1)
    actual = derive(physical, geometry, forces=forces, stress=True, create_graph=False)
    expected = torch.zeros(1, 3, 3, dtype=torch.float64)
    expected[0, 0, 0] = 5.0 / 24.0
    torch.testing.assert_close(actual["stress"], (expected * scale).float(), atol=0, rtol=0)
    if forces:
        expected_forces = torch.tensor([[-1.0, 0.0, 0.0]]).repeat(3, 1) * scale
        torch.testing.assert_close(actual["forces"], expected_forces, atol=0, rtol=0)
    assert not batch["positions"].requires_grad
    assert not batch["cell"].requires_grad


@pytest.mark.compile
@pytest.mark.parametrize("initial_mode", ("lattice_shifts", "edge_vectors"))
def test_default_predictor_rejects_changed_geometry_mode_before_compilation(
    initial_mode: GeometryInputMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject either COO mode change before invoking a compiled calculation."""
    model = AnalyticalPotential().eval()
    predictor = runners.make_predictor(
        model, _batch(PERIODIC_THREE_SYSTEMS, initial_mode), PotentialRequest(("energy",))
    )

    def compilation_must_not_start(*args, **kwargs):
        """Require mode validation before any lazy compiler invocation."""
        del args, kwargs
        pytest.fail("changed geometry mode reached compilation")

    monkeypatch.setattr(runners, "create_compiled_runner", compilation_must_not_start)
    other_mode = "edge_vectors" if initial_mode == "lattice_shifts" else "lattice_shifts"
    with pytest.raises(ValueError, match="geometry mode must match"):
        predictor(_batch(PERIODIC_THREE_SYSTEMS, other_mode))


@pytest.mark.cuda
@pytest.mark.compile
def test_default_matrix_predictor_compiles_both_shift_encodings() -> None:
    """Reuse actual AIMNet2 compiled geometry across cell and Cartesian variants."""
    from tests._support.families import AIMNET2

    device = torch.device("cuda")
    model = AIMNET2.make_model(device, validate_inputs=False).eval()
    lattice = AIMNET2.encode(PERIODIC_THREE_SYSTEMS, device, "lattice_shifts")
    cartesian = dict(lattice)
    cell = cartesian.pop("cell").index_select(0, lattice["batch_idx"].long())
    cartesian["neighbor_matrix_shifts"] = torch.einsum(
        "nki,nij->nkj", lattice["neighbor_matrix_shifts"].float(), cell
    )
    for initial, other in ((lattice, cartesian), (cartesian, lattice)):
        predictor = model.make_predictor(initial, PotentialRequest(("energy",)))
        expected = predictor(initial)["energy"]
        torch.testing.assert_close(predictor(other)["energy"], expected)
        torch.testing.assert_close(predictor(initial)["energy"], expected)


@pytest.mark.compile
@pytest.mark.parametrize("mode", ("lattice_shifts", "cartesian_shifts", "edge_vectors"))
def test_default_predictor_compiles_geometry_with_eager_derivatives(
    mode: GeometryInputMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep geometry in capture across changing sizes, isolated atoms and live state."""
    eager_geometry_calls = []
    resolutions = []
    original_geometry = runners.coo_geometry
    original_resolve = runners.resolve_outputs

    def inspect_geometry(*args, **kwargs):
        """Record actual eager geometry execution while allowing symbolic tracing."""
        if not torch.compiler.is_compiling() and get_proxy_mode() is None:
            eager_geometry_calls.append(True)
        return original_geometry(*args, **kwargs)

    def inspect_resolution(*args, **kwargs):
        """Require derivative resolution to remain outside the compiled forward."""
        assert get_proxy_mode() is None
        assert not torch.compiler.is_compiling()
        resolutions.append(True)
        return original_resolve(*args, **kwargs)

    monkeypatch.setattr(runners, "coo_geometry", inspect_geometry)
    monkeypatch.setattr(runners, "resolve_outputs", inspect_resolution)
    model = AnalyticalPotential().eval()
    request = PotentialRequest(
        ("energy", "forces") if mode == "cartesian_shifts" else ("energy", "forces", "stress")
    )
    predictor = runners.make_predictor(model, _batch(PERIODIC_THREE_SYSTEMS, mode), request)
    eager_geometry_calls.clear()
    isolated = replace(
        DERIVATIVE_VALUE_SCENARIO,
        edge_pairs=(),
        lattice_shifts=(),
        cartesian_shifts=(),
        edge_weights=(),
    )
    for scenario in (PERIODIC_THREE_SYSTEMS, DERIVATIVE_VALUE_SCENARIO, isolated):
        batch = _batch(scenario, mode)
        name = "edge_vectors" if mode == "edge_vectors" else "positions"
        batch[name].requires_grad_(True)
        expected = reference(
            scenario,
            mode,
            a=float(model.a.detach()),
            b=float(model.b.detach()),
            c=float(model.c.detach()),
        )
        for _ in range(2):
            outputs = predictor(batch)
            for output in request.outputs:
                target = getattr(expected, output).reshape_as(outputs[output]).to(outputs[output])
                torch.testing.assert_close(
                    outputs[output], target * model.energy_scale, rtol=3e-5, atol=3e-5
                )
                assert not outputs[output].requires_grad
            assert batch[name].grad is None
        with torch.no_grad():
            model.energy_scale.add_(0.25)
    assert not eager_geometry_calls
    assert len(resolutions) == 6

    invalid = _batch(PERIODIC_THREE_SYSTEMS, mode)
    invalid.pop("batch_idx")
    with pytest.raises(ValueError, match="missing required keys"):
        predictor(invalid)

    invalid = _batch(PERIODIC_THREE_SYSTEMS, mode)
    invalid[name] = invalid[name][:, :2]
    with pytest.raises(ValueError, match="floating.*3|edge_vectors.*shape.*3"):
        predictor(invalid)


@pytest.mark.compile
def test_default_energy_predictor_supports_inference_and_replaced_state() -> None:
    """Compile ordinary geometry under inference mode and rebuild replaced state."""
    model = AnalyticalPotential().eval()
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    predictor = runners.make_predictor(model, batch, PotentialRequest(("energy",)))
    expected = reference(PERIODIC_THREE_SYSTEMS, "lattice_shifts").energy.reshape(-1, 1)
    with torch.inference_mode():
        first = predictor(batch)["energy"]
        torch.testing.assert_close(first, expected.to(first), rtol=3e-5, atol=3e-5)
        assert not first.requires_grad

    replacement = {name: value.detach().clone() for name, value in model.state_dict().items()}
    replacement["energy_scale"].fill_(1.5)
    model.load_state_dict(replacement, assign=True)
    predictor.validate_state()
    with torch.inference_mode():
        second = predictor(batch)["energy"]
        torch.testing.assert_close(second, 1.5 * expected.to(second), rtol=3e-5, atol=3e-5)


@pytest.mark.compile
def test_complete_plain_predictor_audits_assign_replacement_before_rebuild() -> None:
    model = AnalyticalPotential().eval()
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    predictor = runners.make_predictor(
        model, batch, PotentialRequest(("energy", "forces")), compile_derivatives=True
    )
    original = predictor(batch)
    replacement = {name: value.detach().clone() for name, value in model.state_dict().items()}
    replacement["energy_scale"].mul_(2)
    model.load_state_dict(replacement, assign=True)
    predictor.validate_state()
    assert predictor.report.selected_implementations == ()
    for name, actual in predictor(batch).items():
        torch.testing.assert_close(actual, original[name] * 2)


@pytest.mark.compile
def test_default_predictor_requires_compilation_without_dynamic_fx() -> None:
    """Keep ordinary prediction available to models declaring only compilation."""
    model = AnalyticalPotential().eval()
    model.canonical_transforms = replace(model.canonical_transforms, dynamic_fx=False)
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    predictor = runners.make_predictor(
        model, batch, PotentialRequest(("energy", "forces", "stress"))
    )
    expected = reference(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    for name, output in predictor(batch).items():
        target = getattr(expected, name).reshape_as(output).to(output)
        torch.testing.assert_close(output, target, rtol=3e-5, atol=3e-5)


@pytest.mark.compile
@pytest.mark.parametrize(
    "change", ("mode", "replacement", "storage", "storage_size", "offset", "trainability")
)
def test_default_geometry_predictor_preserves_prepared_state_semantics(change: str) -> None:
    """Keep live values, specialized isolation and prepared stale guards with geometry."""
    model = _ConstructiblePotential().eval()
    if change == "offset":
        model.energy_scale = torch.ones(2)[0]
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    request = PotentialRequest(("energy", "forces", "stress"))
    live = runners.make_predictor(
        prepare_execution(model, state="live"), batch, request, freeze_parameters=False
    )
    specialized = runners.make_predictor(
        prepare_execution(model, state="specialized"), batch, request
    )
    before = specialized(batch)
    for name, value in live(batch).items():
        torch.testing.assert_close(value, before[name])
    with torch.no_grad():
        model.energy_scale.mul_(1.5)
    for name, value in live(batch).items():
        torch.testing.assert_close(value, 1.5 * before[name])
        torch.testing.assert_close(specialized(batch)[name], before[name])
    if change == "mode":
        model.train()
    elif change == "replacement":
        model.energy_scale = model.energy_scale.clone()
    elif change == "storage":
        with torch.no_grad():
            model.energy_scale.set_(model.energy_scale.clone())
    elif change == "storage_size":
        model.energy_scale.untyped_storage().resize_(2 * model.energy_scale.element_size())
    elif change == "offset":
        with torch.no_grad():
            model.energy_scale.set_(
                model.energy_scale.untyped_storage(), storage_offset=1, size=(), stride=()
            )
            model.energy_scale.fill_(1.5)
    else:
        model.a.requires_grad_(False)
    with pytest.raises(RuntimeError, match="state|mode|stale"):
        live(batch)
    for name, value in specialized(batch).items():
        torch.testing.assert_close(value, before[name])
    refreshed = runners.make_predictor(
        prepare_execution(model, state="live"), batch, request, freeze_parameters=False
    )
    for name, value in refreshed(batch).items():
        torch.testing.assert_close(value, 1.5 * before[name])


@pytest.mark.compile
@pytest.mark.parametrize("when", ("before_setup", "after_replay"))
@pytest.mark.parametrize(
    "storage", ("direct", "list", "tuple", "dict", "set", "frozenset", "cycle")
)
@pytest.mark.parametrize("route", ("predictor", "calculation"))
def test_default_geometry_predictor_rejects_stale_prepared_children(
    when: str, storage: str, route: str
) -> None:
    """Reject stale prepared children before setup and compiled replay."""
    model = _ComposedPotential(AnalyticalPotential().eval(), storage).eval()
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    inputs, _ = coo_geometry(batch)
    request = PotentialRequest(("energy",))
    if when == "after_replay":
        if route == "predictor":
            run = runners.make_predictor(model, batch, request, freeze_parameters=False)
            run(batch)
        else:
            run = compile_calculation(model, inputs, fullgraph=True)
            run(inputs)
    model.native.energy_scale = model.native.energy_scale.clone() * 2
    with pytest.raises(RuntimeError, match="prepare_execution again"):
        model(inputs)
    with pytest.raises(RuntimeError, match="prepare_execution again|state.*changed"):
        if when == "before_setup":
            if route == "predictor":
                runners.make_predictor(model, batch, request, freeze_parameters=False)
            else:
                compile_calculation(model, inputs, fullgraph=True)
        else:
            run(batch if route == "predictor" else inputs)


@pytest.mark.compile
@pytest.mark.parametrize("outputs", (("energy",), ("energy", "stress")))
def test_default_predictor_rejects_undeclared_strain_inputs(outputs: tuple[str, ...]) -> None:
    """Reject caller keys resembling internal strain for energy and stress requests."""
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    predictor = runners.make_predictor(
        AnalyticalPotential().eval(), batch, PotentialRequest(outputs)
    )
    predictor(batch)
    for name in ("_runner_strain", "_runner_strain_"):
        with pytest.raises(ValueError, match="undeclared keys"):
            predictor({**batch, name: torch.ones_like(batch["cell"])})


@pytest.mark.compile
def test_default_predictor_preserves_declared_strain_names_and_custom_validation() -> None:
    """Preserve legitimate model fields and custom metadata errors after capture."""
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    model = _ConditionedPotential().eval()
    predictor = runners.make_predictor(model, batch, PotentialRequest(("energy", "stress")))
    ordinary = predictor(batch)
    supplied = {
        **batch,
        "_runner_strain": torch.full((batch["cell"].shape[0],), 0.25),
        "_runner_strain_": torch.full((batch["cell"].shape[0],), 0.5),
    }
    outputs = predictor(supplied)
    torch.testing.assert_close(outputs["energy"], ordinary["energy"] + 0.75)
    torch.testing.assert_close(outputs["stress"], ordinary["stress"])
    for value in (torch.zeros((1, 1)), torch.zeros(batch["cell"].shape[0], dtype=torch.int64)):
        with pytest.raises(ValueError, match="conditioning must.*(shape|dtype|floating)"):
            predictor({**batch, "conditioning": value})


def test_default_geometry_predictor_propagates_compiler_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate failed inputs without replacing a genuine compiler failure by outputs."""
    failure = Unsupported("deliberate compiler failure")

    def failed_compilation(*args, **kwargs):
        """Return a compiler callable that cannot produce any outputs."""
        del args, kwargs

        def fail(*args, **kwargs):
            """Fail before any numerical model forward executes."""
            del args, kwargs
            raise failure

        return fail

    monkeypatch.setattr(runners, "create_compiled_runner", failed_compilation)
    batch = _batch(PERIODIC_THREE_SYSTEMS, "lattice_shifts")
    predictor = runners.make_predictor(
        AnalyticalPotential().eval(), batch, PotentialRequest(("energy",))
    )
    with pytest.raises(Unsupported, match="deliberate compiler failure") as error:
        predictor(batch)
    assert error.value is failure


@pytest.mark.compile
@pytest.mark.parametrize("initial_distances", (False, True))
def test_default_predictor_preserves_optional_supplied_distance_graph(
    initial_distances: bool,
) -> None:
    """Retain caller distance graphs across repeated calls and either initial variant."""
    model = AnalyticalPotential().eval()
    batch = _batch(PERIODIC_THREE_SYSTEMS, "edge_vectors")
    batch["edge_vectors"].requires_grad_(True)
    supplied = {**batch, "edge_distances": 1.4 * batch["edge_vectors"].norm(dim=-1)}
    request = PotentialRequest(("energy", "forces", "stress"))
    predictor = runners.make_predictor(model, supplied if initial_distances else batch, request)
    ordinary = predictor(batch)
    first = predictor(supplied)
    second = predictor(supplied)
    restored = predictor(batch)
    for name in request.outputs:
        torch.testing.assert_close(first[name], second[name])
        torch.testing.assert_close(ordinary[name], restored[name])
        assert not first[name].requires_grad
    assert not torch.allclose(first["energy"], ordinary["energy"])
    assert not torch.allclose(first["forces"], ordinary["forces"])
    assert batch["edge_vectors"].grad is None
