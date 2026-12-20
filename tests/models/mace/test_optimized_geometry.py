# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private MACE geometry routes, with host packs and real FX derivatives."""

import copy
from dataclasses import replace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import nvalchemi_models.compilation as compilation
import nvalchemi_models.runners as runners
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import _validate_optimized_owner, prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace._backends.fastf32.execution import _MACEBoundOwner
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from nvalchemi_models.specs import StressFromEnergy
from tests._support.model_api import batch as periodic_batch
from tests.models.mace.test_optimized_owner import _Native
from tests.models.mace.test_optimized_owner import backend as _owner_backend


@pytest.fixture
def backend(monkeypatch):
    yield from _owner_backend.__wrapped__(monkeypatch)


class _PeriodicNative(_Native):
    def __init__(self):
        super().__init__()
        self._spec = replace(self.spec, outputs={**self.spec.outputs, "stress": StressFromEnergy()})


class _RepeatingOwner(_MACEBoundOwner):
    def _prepare_optimized_batch(self, batch):
        transformed = _MACEBoundOwner._prepare_optimized_batch(self, batch)
        transformed["edge_index"] = transformed["edge_index"].repeat_interleave(2, dim=1)
        if "edge_shifts" in transformed:
            transformed["edge_shifts"] = transformed["edge_shifts"].repeat_interleave(2, dim=0)
        return transformed


class _BatchedNative(_PeriodicNative):
    def _forward_impl(self, edges, prepared, vectors, distances=None, **options):
        atoms, energy = _Native._forward_impl(self, edges, prepared, vectors, distances, **options)
        return atoms, torch.cat((energy, energy.new_zeros(prepared.num_graphs - 1)))


def _execution():
    return prepare_execution(_PeriodicNative().eval(), mode="optimized", state="specialized")


@pytest.mark.parametrize("complete", (False, True), ids=("separate", "complete"))
@pytest.mark.parametrize(
    "outputs", (("energy", "forces"), ("energy", "forces", "stress")), ids=("ef", "efs")
)
def test_live_predictor_accepts_inference_batch_indices(backend, monkeypatch, complete, outputs):
    from nvalchemi_models._runtime import compile as runtime_compiler
    from nvalchemi_models.models.mace import model
    from nvalchemi_models.models.mace._kernels.indexed_skip import variable_schedule
    from nvalchemi_models.nn._graph import sum_nodes_by_graph
    from nvalchemi_models.nn._species import SpeciesLookup

    class LiveNative(_PeriodicNative):
        _prepare_inputs = model.MACEModel._prepare_inputs

        def __init__(self):
            super().__init__()
            self.species_lookup = SpeciesLookup((1, 6))

        def _forward_impl(self, edges, prepared, vectors, distances=None, **options):
            atoms, _ = super()._forward_impl(edges, prepared, vectors, distances, **options)
            return atoms, sum_nodes_by_graph(atoms, prepared.batch_idx, prepared.num_graphs)

    class HostSchedule(torch.nn.Module):
        plans = counts = groups = zero_backward = ()

        def bind(self, species):
            return variable_schedule._LiveSystemPlan(species.shape[0], ())

    # Exercise the real router and derivative runners with the CPU model and schedule.
    monkeypatch.setattr(model, "MACEModel", LiveNative)
    monkeypatch.setattr(variable_schedule, "VariableSkipSchedule", lambda _: HostSchedule())
    monkeypatch.setattr(
        runtime_compiler,
        "_default_inductor_backend",
        lambda options: lambda graph, inputs: graph.forward,
    )
    batch = periodic_batch()
    execution = prepare_execution(LiveNative().eval(), mode="optimized")
    predictor = make_predictor(
        execution, batch, PotentialRequest(outputs), compile_derivatives=complete
    )
    expected = predictor(batch)
    assert predictor.variable is None
    for _ in range(2):
        with torch.inference_mode():
            labels = batch["batch_idx"].clone()
        live = {**batch, "batch_idx": labels}
        torch.testing.assert_close(predictor(live), expected)
        assert live["batch_idx"] is labels and torch.is_inference(labels)
        assert predictor.variable is not None


def _owner(batch):
    return _execution()._call_model._bind_optimized_execution(
        example_batch=batch, request=PotentialRequest(("energy", "forces", "stress"))
    )


def _private(owner, batch, *, forces=True, stress=True, diagnostics=False):
    paired = owner._prepare_optimized_batch(batch)
    return owner._prepare_optimized_geometry(
        paired, forces=forces, stress=stress, diagnostics=diagnostics
    )


@pytest.mark.parametrize("stress", (False, True))
def test_private_geometry_uses_current_single_cell_and_owned_edge_target(backend, stress):
    batch = periodic_batch()
    owner = _owner(batch)
    for factor in (1.0, 1.3):
        live = {**batch, "cell": batch["cell"] * factor}
        inputs, geometry = _private(owner, live, stress=stress)
        d = live["positions"][1] - live["positions"][0] + live["cell"][0, 0]
        torch.testing.assert_close(inputs["edge_vectors"], torch.stack((d, -d)))
        assert geometry.mode == ("independent_edges" if stress else "positions")
        assert geometry._single_system
        assert geometry._strain_target is None
        if stress:
            assert geometry._edge_target.is_leaf
            assert geometry._edge_target.requires_grad
            assert geometry._position_target is None
        assert not batch["positions"].requires_grad


@pytest.mark.parametrize("pbc", (None, (True, False, False), (False, False, False)))
@pytest.mark.parametrize("self_images", (False, True))
def test_private_edge_derivatives_match_literal_triclinic_sign_volume_and_pbc(
    backend, pbc, self_images
):
    batch = periodic_batch()
    if pbc is not None:
        batch["pbc"] = torch.tensor([pbc])
    if self_images:
        batch["edge_index"] = torch.zeros((2, 2), dtype=torch.int32)
    owner = _owner(batch)
    inputs, geometry = _private(owner, batch)
    raw = owner._energy(inputs)
    actual = resolve_outputs(
        raw,
        geometry,
        PotentialRequest(("energy", "forces", "stress")),
        spec=owner.spec,
        create_graph=False,
    )
    d = batch["cell"][0, 0]
    if not self_images:
        d = d + batch["positions"][1] - batch["positions"][0]
    scale = owner.packs.model.scale.detach()
    expected_force = (
        torch.zeros_like(batch["positions"])
        if self_images
        else torch.stack((4 * scale * d, -4 * scale * d))
    )
    expected_stress = 4 * scale * torch.outer(d, d) / torch.linalg.det(batch["cell"][0]).abs()
    if pbc is not None and not any(pbc):
        expected_stress = torch.zeros_like(expected_stress)
    torch.testing.assert_close(actual["forces"], expected_force)
    torch.testing.assert_close(actual["stress"], expected_stress[None])


@pytest.mark.parametrize("invalid", ("missing_cell", "cell_shape", "float_images", "singular"))
def test_private_geometry_preserves_cell_shift_and_volume_errors(backend, invalid):
    batch = periodic_batch()
    owner = _owner(batch)
    if invalid == "missing_cell":
        batch.pop("cell")
    elif invalid == "cell_shape":
        batch["cell"] = batch["cell"].repeat(2, 1, 1)
    elif invalid == "float_images":
        batch["edge_shifts"] = batch["edge_shifts"].float()
    else:
        batch["cell"] = torch.zeros_like(batch["cell"])
    with pytest.raises(ValueError, match="cell|integer|volume"):
        inputs, geometry = _private(owner, batch)
        resolve_outputs(
            owner._energy(inputs),
            geometry,
            PotentialRequest(("stress",)),
            spec=owner.spec,
            create_graph=False,
        )


def test_single_system_proof_is_not_a_hot_tensor_value_query(backend, monkeypatch):
    batch = periodic_batch()
    owner = _owner(batch)
    paired = owner._prepare_optimized_batch(batch)

    def forbidden(*args, **kwargs):
        raise AssertionError("geometry re-read immutable partition values")

    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    monkeypatch.setattr(torch, "equal", forbidden)
    owner._prepare_optimized_geometry(paired, forces=True, stress=True, diagnostics=False)


@pytest.mark.parametrize("default", (False, True))
def test_force_and_stress_match_independent_finite_differences(backend, monkeypatch, default):
    batch = periodic_batch()
    if default:
        monkeypatch.setattr(runners, "create_compiled_runner", lambda graph, **kwargs: graph)
        predictor = make_predictor(
            _execution(), batch, PotentialRequest(("forces", "stress")), auto_convert_inputs=True
        )
        actual = predictor(batch)
        owner = predictor._model
    else:
        owner = _owner(batch)
        inputs, geometry = _private(owner, batch)
        actual = resolve_outputs(
            owner._energy(inputs),
            geometry,
            PotentialRequest(("forces", "stress")),
            spec=owner.spec,
            create_graph=False,
        )
    positions, cell = batch["positions"].double(), batch["cell"][0].double()
    shifts, edges = batch["edge_shifts"].double(), batch["edge_index"].long()
    scale = float(owner.packs.model.scale.detach())

    def energy(p, c):
        vectors = p[edges[1]] - p[edges[0]] + shifts @ c
        return scale * vectors.square().sum()

    step = 1e-5
    force = torch.empty_like(positions)
    stress = torch.empty_like(cell)
    for atom in range(2):
        for axis in range(3):
            delta = torch.zeros_like(positions)
            delta[atom, axis] = step
            force[atom, axis] = -(
                energy(positions + delta, cell) - energy(positions - delta, cell)
            ) / (2 * step)
    for row in range(3):
        for column in range(3):
            strain = torch.zeros_like(cell)
            strain[row, column] = step
            strain = (strain + strain.mT) * 0.5
            plus, minus = torch.eye(3).double() + strain, torch.eye(3).double() - strain
            stress[row, column] = (
                energy(positions @ plus, cell @ plus) - energy(positions @ minus, cell @ minus)
            ) / (2 * step * torch.linalg.det(cell).abs())
    torch.testing.assert_close(actual["forces"].double(), force, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual["stress"][0].double(), stress, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("case", ("negative", "masked_singular", "nonfinite"))
def test_private_geometry_retains_safe_volume_and_finite_diagnostic_policy(backend, case):
    batch = periodic_batch()
    owner = _owner(batch)
    if case == "negative":
        batch["cell"][0, 2].neg_()
    elif case == "masked_singular":
        batch["cell"].zero_()
        batch["pbc"] = torch.zeros((1, 3), dtype=torch.bool)
    else:
        batch["cell"][0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            _private(owner, batch, diagnostics=True)
        return
    inputs, geometry = _private(owner, batch)
    actual = resolve_outputs(
        owner._energy(inputs),
        geometry,
        PotentialRequest(("stress",)),
        spec=owner.spec,
        create_graph=False,
    )
    assert torch.isfinite(actual["stress"]).all()
    if case == "masked_singular":
        torch.testing.assert_close(actual["stress"], torch.zeros((1, 3, 3)))
    else:
        assert actual["stress"][0, 0, 0] > 0


@pytest.mark.parametrize("singular", (False, True))
@pytest.mark.parametrize("masked", (False, True))
def test_constant_unused_edge_energy_still_validates_volume_and_returns_zero_derivatives(
    backend, singular, masked
):
    batch = periodic_batch()
    if singular:
        batch["cell"].zero_()
    if masked:
        batch["pbc"] = torch.zeros((1, 3), dtype=torch.bool)
    owner = _owner(batch)
    _, geometry = _private(owner, batch)
    raw = {"energy": torch.ones((1, 1))}
    if singular and not masked:
        with pytest.raises(ValueError, match="volume"):
            resolve_outputs(
                raw,
                geometry,
                PotentialRequest(("forces", "stress")),
                spec=owner.spec,
                create_graph=False,
            )
    else:
        result = resolve_outputs(
            raw,
            geometry,
            PotentialRequest(("forces", "stress")),
            spec=owner.spec,
            create_graph=False,
        )
        torch.testing.assert_close(result["forces"], torch.zeros((2, 3)))
        torch.testing.assert_close(result["stress"], torch.zeros((1, 3, 3)))


def test_bound_geometry_capability_survives_independent_copy(backend):
    batch = periodic_batch()
    owner = _owner(batch)
    duplicate = copy.deepcopy(owner)
    with torch.no_grad():
        owner.atomic_numbers.add_(1)
        owner.packs.model.scale.add_(100)
    duplicate._validate_optimized_state()
    inputs, geometry = _private(duplicate, batch)
    assert geometry._single_system
    assert geometry.mode == "independent_edges"
    assert duplicate.atomic_numbers.data_ptr() != owner.atomic_numbers.data_ptr()
    torch.testing.assert_close(
        duplicate._energy(inputs)["energy"],
        (
            duplicate.packs.model.scale * inputs["edge_vectors"].square().sum()
            + duplicate.packs.model.offset
        ).reshape(1, 1),
    )


def test_geometry_hook_must_be_registered_owner_method(backend, monkeypatch):
    owner = _owner(periodic_batch())
    monkeypatch.setattr(owner, "_prepare_optimized_geometry", lambda *args, **kwargs: None)
    with pytest.raises(TypeError, match="registered module bound method"):
        _validate_optimized_owner(owner, spec=owner.spec)


@pytest.mark.parametrize("change", ("groups", "pointer", "multi", "no_cell"))
def test_unproven_or_nonperiodic_geometry_keeps_generic_strain(backend, change):
    batch = periodic_batch()
    if change == "groups":
        batch["batch_idx"][1] = 1
    elif change == "pointer":
        batch["batch_ptr"][0] = 1
    elif change == "multi":
        batch = periodic_batch(trailing=True)
    else:
        batch.pop("cell")
        batch["edge_shifts"] = batch["edge_shifts"].float()
    owner = _owner(batch)
    if change == "groups":
        with pytest.raises((IndexError, RuntimeError)):
            _private(owner, batch)
    elif change == "no_cell":
        _, geometry = _private(owner, batch, stress=False)
        assert not geometry._single_system
        assert geometry.mode == "positions"
    else:
        _, geometry = _private(owner, batch)
        assert not geometry._single_system
        assert geometry._strain_target is not None


def test_public_geometry_keeps_position_and_cell_energy_derivatives(backend):
    batch = periodic_batch()
    inputs, geometry = coo_geometry(batch, forces=True, stress=True)
    owner = _owner(batch)
    a, b = 0.3, 0.7
    raw = owner._energy(inputs)
    raw["energy"] = (
        raw["energy"] + a * geometry.positions.square().sum() + b * geometry.cell.square().sum()
    )
    result = resolve_outputs(
        raw, geometry, PotentialRequest(("forces", "stress")), spec=owner.spec, create_graph=False
    )
    d = batch["positions"][1] - batch["positions"][0] + batch["cell"][0, 0]
    scale = owner.packs.model.scale.detach()
    expected_force = torch.stack((4 * scale * d, -4 * scale * d)) - 2 * a * batch["positions"]
    virial = (
        4 * scale * torch.outer(d, d)
        + 2 * a * batch["positions"].mT @ batch["positions"]
        + 2 * b * (batch["cell"].mT @ batch["cell"])[0]
    )
    torch.testing.assert_close(result["forces"], expected_force)
    torch.testing.assert_close(
        result["stress"], virial[None] / torch.linalg.det(batch["cell"]).abs()[:, None, None]
    )
    assert geometry.mode == "positions"
    assert not geometry._single_system


@pytest.mark.parametrize("stress", (False, True))
def test_default_generated_forward_uses_one_cell_without_detaching_targets(
    backend, monkeypatch, stress
):
    """The real default calculation specializes shifts, not derivative targets."""
    graphs = []

    def compile_graph(calculation, **kwargs):
        if not isinstance(calculation, runners._GeometryCalculation):
            return calculation
        graph = None

        def run(batch, strain):
            nonlocal graph
            if graph is None:
                graph = make_fx(calculation, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
                    batch, strain
                )
                graphs.append(graph)
            return graph(batch, strain)

        return run

    monkeypatch.setattr(runners, "create_compiled_runner", compile_graph)
    batch = periodic_batch()
    request = PotentialRequest(("energy", "forces", "stress") if stress else ("energy", "forces"))
    predictor = make_predictor(_execution(), batch, request, auto_convert_inputs=True)
    result = predictor(batch)
    d = batch["positions"][1] - batch["positions"][0] + batch["cell"][0, 0]
    scale = predictor._model.packs.model.scale.detach()
    torch.testing.assert_close(result["forces"], torch.stack((4 * scale * d, -4 * scale * d)))
    if stress:
        torch.testing.assert_close(
            result["stress"],
            (4 * scale * torch.outer(d, d) / torch.linalg.det(batch["cell"][0]).abs())[None],
        )
    assert len(graphs) == 1
    nodes = tuple(graphs[0].graph.nodes)
    assert any(node.target == torch.ops.aten.mm.default for node in nodes)
    matrix_gathers = [
        node
        for node in nodes
        if node.target == torch.ops.aten.index_select.default and node.args[0].meta["val"].ndim == 3
    ]
    # Stress still gathers the externally owned strain per atom. It must not
    # additionally gather a cell matrix per edge to convert image shifts.
    assert len(matrix_gathers) == int(stress)
    assert "derivative geometry: positions/strain" in " ".join(predictor.report.restrictions)


@pytest.mark.parametrize("case", ("single", "multi", "masked", "cartesian", "no_images"))
def test_default_geometry_agrees_with_shared_strain_and_fallbacks(backend, monkeypatch, case):
    monkeypatch.setattr(runners, "create_compiled_runner", lambda graph, **kwargs: graph)
    batch = periodic_batch(trailing=case == "multi")
    if case == "multi":
        batch["atomic_numbers"] = batch["atomic_numbers"].repeat(2)
        batch["positions"] = torch.cat((batch["positions"], batch["positions"] + 0.4))
        batch["batch_idx"] = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        batch["batch_ptr"] = torch.tensor([0, 2, 4], dtype=torch.int32)
        batch["edge_index"] = torch.cat((batch["edge_index"], batch["edge_index"] + 2), dim=1)
        batch["edge_shifts"] = batch["edge_shifts"].repeat(2, 1)
    elif case == "masked":
        batch["pbc"] = torch.zeros((1, 3), dtype=torch.bool)
    elif case == "cartesian":
        batch.pop("cell")
        batch["edge_shifts"] = batch["edge_shifts"].float() * 0.25
    elif case == "no_images":
        batch.pop("edge_shifts")
    stress = case != "cartesian"
    request = PotentialRequest(("energy", "forces", "stress") if stress else ("energy", "forces"))
    native = _BatchedNative() if case == "multi" else _PeriodicNative()
    execution = prepare_execution(native.eval(), mode="optimized", state="specialized")
    predictor = make_predictor(execution, batch, request, auto_convert_inputs=True)
    for factor in (1.0, 1.2):
        live = {**batch, "positions": (batch["positions"] * factor).requires_grad_(True)}
        if "cell" in batch:
            live["cell"] = (batch["cell"] * factor).requires_grad_(True)
        actual = predictor(live)
        paired = predictor._model._prepare_optimized_batch(live)
        inputs, geometry = coo_geometry(paired, forces=True, stress=stress)
        assert geometry.mode == "positions"
        assert geometry._position_target is not None
        assert (geometry._strain_target is not None) == stress
        expected = resolve_outputs(
            predictor._model._energy(inputs),
            geometry,
            request,
            spec=predictor._model.spec,
            create_graph=False,
        )
        for name in request.outputs:
            torch.testing.assert_close(actual[name], expected[name])
            assert not actual[name].requires_grad
        assert live["positions"].grad is None
        assert not batch["positions"].requires_grad


@pytest.mark.parametrize("state", ("plain", "live", "specialized"))
def test_canonical_generated_forward_never_uses_private_geometry(monkeypatch, state):
    def forbidden(*args, **kwargs):
        raise AssertionError("canonical execution used an optimized geometry hook")

    monkeypatch.setattr(_PeriodicNative, "_prepare_optimized_geometry", forbidden, raising=False)
    monkeypatch.setattr(runners, "create_compiled_runner", lambda graph, **kwargs: graph)
    batch = periodic_batch()
    model = _PeriodicNative().eval().requires_grad_(False)
    execution = model if state == "plain" else prepare_execution(model, state=state)
    predictor = make_predictor(
        execution, batch, PotentialRequest(("energy", "forces", "stress")), auto_convert_inputs=True
    )
    result = predictor(batch)
    d = batch["positions"][1] - batch["positions"][0] + batch["cell"][0, 0]
    scale = predictor._model.scale.detach()
    torch.testing.assert_close(result["forces"], torch.stack((4 * scale * d, -4 * scale * d)))
    torch.testing.assert_close(
        result["stress"],
        (4 * scale * torch.outer(d, d) / torch.linalg.det(batch["cell"][0]).abs())[None],
    )


@pytest.mark.parametrize("complete", (False, True))
def test_real_compiled_routes_have_live_edges_cells_and_truthful_report(
    backend, monkeypatch, complete
):
    graphs = []

    def compile_graph(graph, **kwargs):
        graphs.append(graph)
        return torch.compile(graph, backend="eager", fullgraph=True, dynamic=True)

    monkeypatch.setattr(compilation, "create_compiled_runner", compile_graph)
    if not complete:
        monkeypatch.setattr(runners, "create_compiled_runner", compile_graph)
    batch = periodic_batch()
    predictor = make_predictor(
        _execution(),
        batch,
        PotentialRequest(("energy", "forces", "stress")),
        compile_derivatives=complete,
        auto_convert_inputs=True,
    )
    for count, factor, image in ((1, 1.0, 1), (2, 1.2, 2), (3, 0.9, 0), (1, 1.1, None)):
        live = {
            **batch,
            "edge_index": batch["edge_index"].flip(1).repeat(1, count),
            "cell": batch["cell"] * factor,
        }
        if image is not None:
            live["edge_shifts"] = batch["edge_shifts"].flip(0).repeat(count, 1) * image
        else:
            live.pop("edge_shifts")
        result = predictor(live)
        d = live["positions"][1] - live["positions"][0] + (image or 0) * live["cell"][0, 0]
        scale = predictor._model.packs.model.scale.detach()
        torch.testing.assert_close(
            result["forces"], count * torch.stack((4 * scale * d, -4 * scale * d))
        )
        torch.testing.assert_close(
            result["stress"],
            (count * 4 * scale * torch.outer(d, d) / torch.linalg.det(live["cell"][0]).abs())[None],
        )
    expected_route = "independent_edges" if complete else "positions/strain"
    assert any(expected_route in item for item in predictor.report.restrictions)
    if complete:
        assert graphs
        assert any(node.target == torch.ops.aten.mm.default for node in graphs[0].graph.nodes)


def test_multi_system_complete_fallback_reports_position_strain(backend, monkeypatch):
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    execution = prepare_execution(_BatchedNative().eval(), mode="optimized", state="specialized")
    batch = periodic_batch(trailing=True)
    predictor = make_predictor(
        execution,
        batch,
        PotentialRequest(("forces", "stress")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )
    result = predictor(batch)
    assert result["stress"].shape == (2, 3, 3)
    torch.testing.assert_close(result["stress"][1], torch.zeros((3, 3)))
    assert "derivative geometry: positions/strain" in predictor.report.restrictions


@pytest.mark.parametrize("complete", (False, True))
def test_geometry_transforms_raw_graph_exactly_once(backend, monkeypatch, complete):
    monkeypatch.setattr(backend, "_MACEBoundOwner", _RepeatingOwner)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kwargs: graph)
    monkeypatch.setattr(runners, "create_compiled_runner", lambda graph, **kwargs: graph)
    batch = periodic_batch()
    predictor = make_predictor(
        _execution(),
        batch,
        PotentialRequest(("energy", "forces", "stress")),
        compile_derivatives=complete,
        auto_convert_inputs=True,
    )
    for count in (1, 2, 3):
        live = {
            **batch,
            "edge_index": batch["edge_index"].repeat(1, count),
            "edge_shifts": batch["edge_shifts"].repeat(count, 1),
        }
        result = predictor(live)
        d = batch["positions"][1] - batch["positions"][0] + batch["cell"][0, 0]
        scale = predictor._model.packs.model.scale.detach()
        expected = 4 * count * scale * d.square().sum() + predictor._model.packs.model.offset
        torch.testing.assert_close(result["energy"], expected.reshape(1, 1))
