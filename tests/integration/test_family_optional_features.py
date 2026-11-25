# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused numerical and compiler checks for UMA, MACE, and SevenNet features."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.nn._pair_potentials import ZBLRepulsion
from nvalchemi_models.nn._radial.cutoffs import polynomial_cutoff
from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import MACE, SEVENNET
from tests._support.family_runtime import (
    compare_outputs,
    compare_parameter_gradients,
    raw_energy_efs,
)
from tests._support.family_test_data import family_batch


def _small_mace_config(**updates) -> MACEConfig:
    """Build the small two-species MACE configuration used by focused tests."""
    return MACEConfig(
        atomic_numbers=(1, 8),
        hidden_irreps="4x0e + 4x1o",
        correlation=2,
        radial_mlp_hidden_channels=(8,),
        **updates,
    )


@pytest.mark.cuda
@pytest.mark.compile
def test_two_interaction_mace_predictor_and_training_keep_residual_gradients() -> None:
    device = torch.device("cuda")
    batch = family_batch(MACE, device)
    # Leave num_interactions at its public default of two. The main lifecycle
    # profile deliberately remains the cheaper one-interaction model.
    model = MACEModel(_small_mace_config(), device=device).eval()
    request = PotentialRequest(("energy", "forces", "stress"))
    expected = raw_energy_efs(MACE, model, batch, create_graph=False)
    predictor = model.make_predictor(batch, request, freeze_parameters=False)
    compare_outputs(predictor(batch), expected, energy_atol=1e-5, energy_rtol=1.3e-6)

    runner = model.make_training_runner(batch, request)
    compare_outputs(runner(batch), expected, energy_atol=1e-5, energy_rtol=1.3e-6)
    names = tuple(name for name, value in model.named_parameters() if value.requires_grad)
    for output_name in ("energy", "forces"):
        actual = runner(batch)
        expected = raw_energy_efs(MACE, model, batch, create_graph=True)
        # Normalize each loss per output component, as in the family training
        # checks, so its gradient scale does not grow with atom/component count.
        gradients = compare_parameter_gradients(
            model,
            actual[output_name].square().mean(),
            expected[output_name].square().mean(),
            require_nonzero=True,
            allow_materialized_zero=(
                frozenset({"energy_head.bias"}) if output_name == "forces" else frozenset()
            ),
        )
        # A dropped residual could make eager and compiled agree. Requiring a
        # nonzero loss gradient through its weights discriminates that failure.
        assert any(
            name.startswith("interactions.1.skip_tp.")
            and gradient is not None
            and bool(torch.count_nonzero(gradient))
            for name, gradient in zip(names, gradients, strict=True)
        ), output_name


@pytest.mark.cuda
@pytest.mark.compile
def test_mace_pair_repulsion_adds_unscaled_energy_and_force_after_calibration() -> None:
    device = torch.device("cuda")
    config = _small_mace_config(
        num_interactions=1,
        pair_repulsion=True,
        energy_scale=2.5,
        atomic_energy_bias=0.75,
        self_atomic_energies=(-1.25, -2.5),
    )
    model = MACEModel(config, device=device).eval()
    baseline = MACEModel(config.model_copy(update={"pair_repulsion": False}), device=device).eval()
    baseline.load_state_dict(
        {name: value for name, value in model.state_dict().items() if name in baseline.state_dict()}
    )
    batch = family_batch(MACE, device)
    # The ordinary H-O fixture is outside the 0.31 + 0.66 angstrom envelope.
    batch["positions"] = batch["positions"] * 0.45
    positions = batch["positions"].detach().clone().requires_grad_(True)
    edges = batch["edge_index"].to(torch.long)
    distances = torch.linalg.vector_norm(positions[edges[1]] - positions[edges[0]], dim=-1)

    def ho_envelope(distances, z_sender, z_receiver):
        # Independent literal H-O cutoff; use the shared ZBL component as the
        # reference for model wiring rather than reimplementing its screening.
        return polynomial_cutoff(distances, 0.97, config.cutoff_exponent)

    pair_atomic = ZBLRepulsion(envelope=ho_envelope).to(device)(
        distances, batch["atomic_numbers"], edges
    )
    pair_energy = pair_atomic.double().sum().reshape(1, 1)
    pair_force = -torch.autograd.grad(pair_energy.sum(), positions)[0]
    assert pair_energy.item() > 0.1
    assert pair_force.abs().max().item() > 0.1

    with_pair = raw_energy_efs(MACE, model, batch, create_graph=False)
    without_pair = raw_energy_efs(MACE, baseline, batch, create_graph=False)
    torch.testing.assert_close(with_pair["energy"] - without_pair["energy"], pair_energy)
    torch.testing.assert_close(with_pair["forces"] - without_pair["forces"], pair_force)
    # Nonunit scale plus identical bias/reference state makes scaling the pair
    # offset together with neural energy fail the difference assertions above.
    predictor = model.make_predictor(batch, PotentialRequest(("energy", "forces", "stress")))
    compare_outputs(predictor(batch), with_pair, energy_atol=1e-5, energy_rtol=1.3e-6)


_MODAL_PATHS = (
    pytest.param("use_modal_self_inter_intro", "self_interaction_1", id="intro"),
    pytest.param("use_modal_self_inter_outro", "self_interaction_2", id="outro"),
    pytest.param("use_modal_output_block", "energy_readout_hidden", id="output"),
)


def _modal_config(**flags) -> SevenNetConfig:
    """Build a tiny two-task SevenNet configuration with optional modal modules."""
    return SevenNetConfig(
        atomic_numbers=(1, 8),
        hidden_channels=4,
        num_interactions=1,
        task_names=("first", "second"),
        # Identical calibration for both tasks isolates neural modal injection.
        energy_scale_layout="scalar",
        atomic_energy_bias_layout="scalar",
        energy_scale=1.0,
        atomic_energy_bias=0.0,
        **flags,
    )


@pytest.mark.parametrize(("flag", "parameter_path"), _MODAL_PATHS)
def test_sevennet_each_modal_injection_changes_real_energy_and_parameter_gradients(
    flag: str, parameter_path: str, naive_sevennet_backend: None
) -> None:
    device = torch.device("cpu")
    model = SevenNetModel(_modal_config(**{flag: True}), device=device).eval()
    batch = family_batch(SEVENNET, device)
    energies = []
    gradients = []
    parameters = tuple(
        parameter for name, parameter in model.named_parameters() if parameter_path in name
    )
    assert parameters
    for task in (0, 1, 0):
        prepared, _ = coo_geometry(
            {**batch, "task_index": torch.tensor(task, dtype=torch.int32)}, mode="positions"
        )
        outputs = model(prepared)
        energy = outputs["energy"]
        energies.append(energy.detach())
        gradients.append(torch.autograd.grad(energy.square().sum(), parameters))
    assert (energies[0] - energies[1]).abs().max().item() > 1e-5
    torch.testing.assert_close(energies[0], energies[2], rtol=0, atol=0)
    assert any(bool(torch.count_nonzero(value)) for value in gradients[0])
    assert any(
        (first - second).abs().max().item() > 1e-6
        for first, second in zip(gradients[0], gradients[1], strict=True)
    )


@pytest.mark.cuda
@pytest.mark.compile
def test_sevennet_compiled_predictor_reuses_real_modal_tasks_zero_one_zero() -> None:
    device = torch.device("cuda")
    model = SevenNetModel(
        _modal_config(
            use_modal_self_inter_intro=True,
            use_modal_self_inter_outro=True,
            use_modal_output_block=True,
        ),
        device=device,
    ).eval()
    batch = family_batch(SEVENNET, device)
    batch["task_index"] = torch.tensor(0, dtype=torch.int32, device=device)
    predictor = model.make_predictor(batch, PotentialRequest(("energy", "forces", "stress")))
    outputs = []
    for task in (0, 1, 0):
        batch["task_index"].fill_(task)
        expected = raw_energy_efs(SEVENNET, model, batch, create_graph=False)
        actual = predictor(batch)
        compare_outputs(actual, expected)
        outputs.append({name: value.detach().clone() for name, value in actual.items()})
    assert (outputs[0]["energy"] - outputs[1]["energy"]).abs().max().item() > 1e-5
    compare_outputs(outputs[2], outputs[0])


def _small_uma_config(*, lmax: int = 1, mmax: int = 1) -> UMAConfig:
    """Build the small UMA configuration used by local compiler and gradient tests."""
    return UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=3,
        num_interactions=1,
        num_experts=2,
        lmax=lmax,
        mmax=mmax,
        num_radial_basis=4,
        radial_mlp_hidden_channels=(5,),
        task_names=("test",),
        conditioning_slots=("unused", "test"),
        public_to_conditioning=(1,),
        readout_slots=("unused", "test"),
        public_to_readout=(1,),
        charge_min=-2,
        charge_max=2,
        charge_index_offset=2,
        spin_multiplicity_min=0,
        spin_multiplicity_max=2,
    )


def _inputs(*, empty_edges: bool = False) -> dict[str, torch.Tensor]:
    """Create a CPU UMA COO batch, optionally with no directed edges."""
    edge_pairs = (
        torch.empty((0, 2), dtype=torch.int32)
        if empty_edges
        else torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    )
    return {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "edge_index": edge_pairs.mT,
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "charge": torch.tensor([0], dtype=torch.int32),
        "spin": torch.tensor([0], dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }


def _uma_config() -> UMAConfig:
    """Build the two-task UMA configuration used by compiled feature checks."""
    return UMAConfig(
        element_table_size=4,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=1,
        mmax=1,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        mole_dropout=0.0,
        composition_dropout=0.0,
        random_gamma=False,
        task_names=("task-a", "task-b"),
        conditioning_slots=("slot-a", "slot-b"),
        public_to_conditioning=(0, 1),
        readout_slots=("readout-a", "readout-b"),
        public_to_readout=(0, 1),
        energy_scale=(1.0, 1.0),
        system_energy_offset=(0.0, 0.5),
    )


def _uma_eager_efs(
    model: UMAModel, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute differentiable eager E/F/S references for a periodic COO batch.

    Parameters
    ----------
    model : UMAModel
        UMA model evaluated with its current live parameters.
    batch : dict[str, torch.Tensor]
        Raw COO fixture with float32 positions and nonsingular float32 cells
        for fully periodic systems.

    Returns
    -------
    tuple of torch.Tensor
        Energy ``[B]`` in float64 eV, forces ``[N, 3]`` in float32 eV/Angstrom,
        and tensile-positive stress ``[B, 3, 3]`` in float32 eV/Angstrom cubed.

    Notes
    -----
    This helper is scoped to fully periodic test fixtures; it does not define
    general partial-PBC stress behavior. The derivative calculation creates
    and retains its graph so mixed geometry and parameter losses can be
    differentiated afterward.
    """
    inputs, geometry = coo_geometry(batch, forces=True, stress=True)
    energy = model(inputs)["energy"].reshape(-1)
    position_gradient, strain_gradient = torch.autograd.grad(
        energy.sum(),
        (geometry._position_target, geometry._strain_target),
        create_graph=True,
        retain_graph=True,
    )
    forces = -position_gradient
    stress = strain_gradient / torch.linalg.det(geometry._reference_cell).abs().view(-1, 1, 1)
    return energy, forces, stress


def _uma_direct_energy(model: UMAModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Evaluate the prepared UMA core's total energy for a raw COO fixture."""
    inputs, _geometry = coo_geometry(batch)
    return model(inputs)["energy"].reshape(-1)


def _uma_edge_batch(*, device: torch.device) -> dict[str, torch.Tensor]:
    """Build a fully periodic two-atom UMA COO batch on ``device``."""
    return {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32, device=device),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], dtype=torch.float32, device=device
        ),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device),
        "edge_shifts": torch.zeros((2, 3), dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
        "cell": torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0) * 8,
        "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
        "charge": torch.zeros(1, dtype=torch.int32, device=device),
        "spin": torch.zeros(1, dtype=torch.int32, device=device),
        "task_index": torch.tensor(0, dtype=torch.int32, device=device),
    }


def _uma_empty_batch(num_graphs: int, *, device: torch.device) -> dict[str, torch.Tensor]:
    """Build fully periodic one-atom systems with empty COO edge lists."""
    return {
        "atomic_numbers": torch.ones(num_graphs, dtype=torch.int32, device=device),
        "positions": torch.arange(num_graphs, dtype=torch.float32, device=device)[:, None].expand(
            -1, 3
        ),
        "edge_index": torch.empty((2, 0), dtype=torch.int32, device=device),
        "edge_shifts": torch.empty((0, 3), dtype=torch.int32, device=device),
        "batch_idx": torch.arange(num_graphs, dtype=torch.int32, device=device),
        "batch_ptr": torch.arange(num_graphs + 1, dtype=torch.int32, device=device),
        "cell": torch.eye(3, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .repeat(num_graphs, 1, 1)
        * 8,
        "pbc": torch.ones((num_graphs, 3), dtype=torch.bool, device=device),
        "charge": torch.zeros(num_graphs, dtype=torch.int32, device=device),
        "spin": torch.zeros(num_graphs, dtype=torch.int32, device=device),
        "task_index": torch.tensor(0, dtype=torch.int32, device=device),
    }


def _uma_multi_graph_batch(num_graphs: int, *, device: torch.device) -> dict[str, torch.Tensor]:
    """Build fully periodic two-atom systems with bidirectional COO edges."""
    base_positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.3, 0.2]], dtype=torch.float32, device=device
    )
    offsets = torch.arange(num_graphs, dtype=torch.float32, device=device)[:, None, None]
    positions = (base_positions.unsqueeze(0) + offsets * 2.0).reshape(-1, 3)
    nodes = 2 * torch.arange(num_graphs, dtype=torch.int32, device=device)
    forward_edges = torch.stack((nodes, nodes + 1), dim=1)
    edge_index = torch.stack((forward_edges, forward_edges.flip(1)), dim=1).reshape(-1, 2).mT
    return {
        "atomic_numbers": torch.ones(2 * num_graphs, dtype=torch.int32, device=device),
        "positions": positions,
        "edge_index": edge_index,
        "edge_shifts": torch.zeros((2 * num_graphs, 3), dtype=torch.int32, device=device),
        "batch_idx": torch.arange(num_graphs, dtype=torch.int32, device=device).repeat_interleave(
            2
        ),
        "batch_ptr": 2 * torch.arange(num_graphs + 1, dtype=torch.int32, device=device),
        "cell": torch.eye(3, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .repeat(num_graphs, 1, 1)
        * 8,
        "pbc": torch.ones((num_graphs, 3), dtype=torch.bool, device=device),
        "charge": torch.zeros(num_graphs, dtype=torch.int32, device=device),
        "spin": torch.zeros(num_graphs, dtype=torch.int32, device=device),
        "task_index": torch.tensor(0, dtype=torch.int32, device=device),
    }


@pytest.mark.compile
@pytest.mark.slow
def test_checked_uma_force_runner_traces_derivatives_without_host_value_checks() -> None:
    model = UMAModel(_uma_config(), device="cpu", validate_inputs=True).eval()
    batch = _uma_edge_batch(device=torch.device("cpu"))
    runner = model.make_training_runner(batch, PotentialRequest(("forces",)))

    outputs = runner(batch)
    assert outputs["forces"].shape == (2, 3)
    outputs["forces"].square().mean().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.compile
def test_degree_four_cpu_fullgraph_capture() -> None:
    """Exercise raw Dynamo capture using the eager backend, without code generation."""
    torch.manual_seed(321)
    config = _uma_config().model_copy(update={"lmax": 4, "mmax": 2})
    model = UMAModel(config, device="cpu").eval()
    batch = _uma_edge_batch(device=torch.device("cpu"))
    captured = torch.compile(model, backend="eager", fullgraph=True)
    inputs, _geometry = coo_geometry(batch)
    captured_outputs = captured(inputs)
    eager_outputs = model(inputs)
    for name in ("energy", "atomic_energies"):
        torch.testing.assert_close(captured_outputs[name], eager_outputs[name])


@pytest.mark.compile
@pytest.mark.parametrize(
    "device",
    (
        pytest.param("cpu", marks=pytest.mark.slow, id="cpu"),
        pytest.param("cuda", marks=pytest.mark.cuda, id="cuda"),
    ),
)
def test_degree_four_inductor_factories_and_parameter_gradients(device: str) -> None:
    """Check Inductor factories against eager periodic E/F/S and training."""
    torch.manual_seed(321)
    config = _uma_config().model_copy(update={"lmax": 4, "mmax": 2})
    model = UMAModel(config, device=device).eval()
    batch = _uma_edge_batch(device=torch.device(device))
    # Nonzero lattice shifts make periodic geometry and cell derivatives live.
    batch["edge_shifts"] = torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32, device=device)
    batch["cell"] = torch.eye(3, device=device).unsqueeze(0) * 2
    request = PotentialRequest(("energy", "forces", "stress"))
    names = ("energy", "forces", "stress")
    expected_outputs = _uma_eager_efs(model, batch)
    for compile_derivatives in (False, True):
        predictor = model.make_predictor(
            batch, request, compile_derivatives=compile_derivatives, freeze_parameters=False
        )
        outputs = predictor(batch)
        for name, expected in zip(names, expected_outputs, strict=True):
            torch.testing.assert_close(
                outputs[name].reshape_as(expected), expected, rtol=1e-3, atol=1e-5
            )

    runner = model.make_training_runner(batch, request)
    named_parameters = tuple(
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    parameters = tuple(parameter for _, parameter in named_parameters)
    for output_index, output_name in enumerate(names):
        eager_output = _uma_eager_efs(model, batch)[output_index]
        compiled_output = runner(batch)[output_name].reshape_as(eager_output)
        torch.testing.assert_close(compiled_output, eager_output, rtol=1e-3, atol=1e-5)
        # Normalize each loss so stress gradients cannot pass by falling below
        # the absolute tolerance merely because stress has small physical units.
        scale = eager_output.detach().square().mean().clamp_min(1e-20)
        eager_gradients = torch.autograd.grad(
            eager_output.square().mean() / scale, parameters, allow_unused=True
        )
        compiled_gradients = torch.autograd.grad(
            compiled_output.square().mean() / scale, parameters, allow_unused=True
        )
        assert any(
            name.startswith("backbone.") and gradient is not None and gradient.abs().max() > 1e-4
            for (name, _), gradient in zip(named_parameters, eager_gradients, strict=True)
            if gradient is not None and gradient.numel()
        )
        for (name, parameter), actual, expected in zip(
            named_parameters, compiled_gradients, eager_gradients, strict=True
        ):
            if name == "energy_readout.energy_block.4.bias":
                actual = torch.zeros_like(parameter) if actual is None else actual
                expected = torch.zeros_like(parameter) if expected is None else expected
            else:
                assert (actual is None) == (expected is None), (
                    f"compiled/eager gradient presence differs for {name}"
                )
                if actual is None:
                    continue
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.compile
def test_independent_predictors_have_independent_compile_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_compile = torch.compile

    def compile_eager(fn: object, **kwargs: object) -> object:
        return original_compile(fn, backend="eager", **kwargs)

    # Exercise Dynamo's real guard/cache accounting without repeating native
    # code generation for nine independent public inference wrappers.
    monkeypatch.setattr(torch, "compile", compile_eager)
    batch = _uma_empty_batch(1, device=torch.device("cpu"))
    predictors = []
    references = []
    for width in range(4, 13):
        model = UMAModel(
            _uma_config().model_copy(update={"sphere_channels": width}), device="cpu"
        ).eval()
        with torch.no_grad():
            references.append(_uma_direct_energy(model, batch).reshape(-1, 1))
        predictor = model.make_predictor(batch, PotentialRequest())
        torch.testing.assert_close(predictor(batch)["energy"], references[-1])
        predictors.append(predictor)
    torch.testing.assert_close(predictors[0](batch)["energy"], references[0])


@pytest.mark.compile
@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
def test_uma_absent_conditioning_uses_live_task_defaults_in_compiled_callable(
    monkeypatch: pytest.MonkeyPatch,
    device_name: str,
) -> None:
    from torch._dynamo.utils import counters

    original_compile = torch.compile

    def compile_eager(fn: object, **kwargs: object) -> object:
        return original_compile(fn, backend="eager", **kwargs)

    if device_name == "cpu":
        monkeypatch.setattr(torch, "compile", compile_eager)
    config = _uma_config().model_copy(
        update={"default_charge": (0, 1), "default_spin_multiplicity": (1, 2)}
    )
    device = torch.device(device_name)
    model = UMAModel(config, device=device).eval()
    batch = _uma_edge_batch(device=device)
    batch.pop("charge")
    batch.pop("spin")
    baseline_graph_count = int(counters["stats"]["unique_graphs"])
    predictor = model.make_predictor(batch, PotentialRequest(), freeze_parameters=False)
    runner = model.make_training_runner(batch, PotentialRequest(("energy",)))

    graph_counts: list[int] = []
    for task_index in (0, 1, 0):
        current = {
            **batch,
            "task_index": torch.tensor(task_index, dtype=torch.int32, device=device),
        }
        expected = _uma_direct_energy(model, current).reshape(-1, 1)
        for call in (predictor, runner):
            observed = call(current)["energy"]
            torch.testing.assert_close(observed, expected)
        graph_counts.append(int(counters["stats"]["unique_graphs"]))

    assert graph_counts[0] > baseline_graph_count
    assert graph_counts == [graph_counts[0]] * len(graph_counts)

    task_one = {
        **batch,
        "task_index": torch.tensor(1, dtype=torch.int32, device=device),
    }
    explicit_zero = {
        **task_one,
        "charge": torch.zeros(1, dtype=torch.int32, device=device),
        "spin": torch.zeros(1, dtype=torch.int32, device=device),
    }
    explicit_zero_predictor = model.make_predictor(
        explicit_zero, PotentialRequest(), freeze_parameters=False
    )
    omitted_energy = predictor(task_one)["energy"]
    explicit_zero_energy = explicit_zero_predictor(explicit_zero)["energy"]
    assert not torch.allclose(omitted_energy, explicit_zero_energy, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(_uma_direct_energy(model, task_one).reshape(-1, 1), omitted_energy)
    torch.testing.assert_close(
        _uma_direct_energy(model, explicit_zero).reshape(-1, 1), explicit_zero_energy
    )


@pytest.mark.compile
@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_uma_conditioning_shape_and_dtype_normalization_precedes_compilation(
    compile_derivatives: bool,
    device_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch._dynamo.utils import counters

    original_compile = torch.compile
    compiled_graphs: list[object] = []
    compile_invocations = 0

    def count_graphs(graph_module: object, _example_inputs: object) -> object:
        compiled_graphs.append(graph_module)
        return graph_module.forward  # type: ignore[attr-defined]

    def compile_counting(fn: object, **options: object) -> object:
        nonlocal compile_invocations
        compile_invocations += 1
        return original_compile(fn, backend=count_graphs, **options)

    if device_name == "cpu":
        monkeypatch.setattr(torch, "compile", compile_counting)
    device = torch.device(device_name)
    model = UMAModel(_uma_config(), device=device, validate_inputs=True).eval()
    batch = _uma_edge_batch(device=device)
    request = PotentialRequest(("energy", "forces")) if compile_derivatives else PotentialRequest()
    predictor = model.make_predictor(
        batch,
        request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
        freeze_parameters=False,
    )
    training_runner = model.make_training_runner(batch, request, auto_convert_inputs=True)

    def graph_count() -> int:
        if device_name == "cpu":
            return len(compiled_graphs)
        return int(counters["stats"]["unique_graphs"])

    baseline_graph_count = graph_count()
    expected = _uma_direct_energy(model, batch).reshape(-1, 1)
    expected_forces = _uma_eager_efs(model, batch)[1] if compile_derivatives else None
    initial_outputs = predictor(batch)
    torch.testing.assert_close(initial_outputs["energy"], expected)
    if expected_forces is not None:
        torch.testing.assert_close(initial_outputs["forces"], expected_forces)
    training_outputs = training_runner(batch)
    torch.testing.assert_close(training_outputs["energy"], expected)
    if expected_forces is not None:
        torch.testing.assert_close(training_outputs["forces"], expected_forces)

    warmed_graph_count = graph_count()
    assert warmed_graph_count > baseline_graph_count

    variants = (
        {
            **batch,
            "charge": batch["charge"].to(torch.float64).reshape(1, 1),
            "spin": batch["spin"].to(torch.float32).reshape(1, 1),
        },
        {
            **batch,
            "charge": batch["charge"].to(torch.int64),
            "spin": batch["spin"].to(torch.int64),
        },
    )
    for variant in variants:
        outputs = predictor(variant)
        torch.testing.assert_close(outputs["energy"], expected)
        if expected_forces is not None:
            torch.testing.assert_close(outputs["forces"], expected_forces)
        training_outputs = training_runner(variant)
        torch.testing.assert_close(training_outputs["energy"], expected)
        if expected_forces is not None:
            torch.testing.assert_close(training_outputs["forces"], expected_forces)
        assert graph_count() == warmed_graph_count

    if compile_derivatives and device_name == "cpu":
        # Replacing parameters invalidates the cached complete calculation.
        replacement = {name: value.detach().clone() for name, value in model.state_dict().items()}
        model.load_state_dict(replacement, assign=True)
        compile_count_before_rebuild = compile_invocations
        rebuilt_outputs = predictor(batch)
        torch.testing.assert_close(rebuilt_outputs["energy"], expected)
        torch.testing.assert_close(rebuilt_outputs["forces"], expected_forces)
        assert compile_invocations > compile_count_before_rebuild


@pytest.mark.compile
@pytest.mark.slow
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_uma_inference_no_grad_initial_and_lazy_geometry(compile_derivatives: bool) -> None:
    model = UMAModel(_uma_config(), device="cpu").eval()
    batch = _uma_edge_batch(device=torch.device("cpu"))
    expected = _uma_eager_efs(model, batch)
    modes = tuple(module.training for module in model.modules())
    trainability = tuple(parameter.requires_grad for parameter in model.parameters())
    with torch.no_grad():
        predictor = model.make_predictor(
            batch,
            PotentialRequest(("energy", "forces", "stress")),
            compile_derivatives=compile_derivatives,
            freeze_parameters=False,
        )
        actual = predictor(batch)
        # The new empty-edge branch is first traced inside no_grad.
        empty = predictor(_uma_empty_batch(2, device=torch.device("cpu")))
    for name, reference in zip(("energy", "forces", "stress"), expected, strict=True):
        torch.testing.assert_close(actual[name].reshape_as(reference), reference)
        assert not actual[name].requires_grad
        assert actual[name].grad_fn is None
        assert empty[name].grad_fn is None
    assert torch.count_nonzero(empty["forces"]) == 0
    assert torch.count_nonzero(empty["stress"]) == 0
    assert modes == tuple(module.training for module in model.modules())
    assert trainability == tuple(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.cuda
@pytest.mark.compile
def test_uma_live_conditioning_changes_energy_without_value_retrace() -> None:
    from torch._dynamo.utils import counters

    device = torch.device("cuda")
    batch = _uma_multi_graph_batch(2, device=device)
    # Match the replacement tensor's ownership so only routing values change.
    batch["edge_index"] = batch["edge_index"].clone()
    model = UMAModel(_uma_config(), device=device).eval()
    baseline_graph_count = int(counters["stats"]["unique_graphs"])
    predictor = model.make_predictor(batch, PotentialRequest(("energy",)))

    base = predictor(batch)["energy"]
    warmed_graph_count = int(counters["stats"]["unique_graphs"])
    assert warmed_graph_count > baseline_graph_count

    regrouped_edge_index = batch["edge_index"].clone()
    regrouped_edge_index.copy_(
        torch.tensor([[2, 3, 2, 3], [3, 2, 3, 2]], dtype=torch.int32, device=device)
    )
    assert regrouped_edge_index.shape == batch["edge_index"].shape
    assert regrouped_edge_index.stride() == batch["edge_index"].stride()
    assert regrouped_edge_index.dtype == batch["edge_index"].dtype
    assert regrouped_edge_index.device == batch["edge_index"].device
    regrouped = {
        **batch,
        "edge_index": regrouped_edge_index,
    }
    regrouped_energy = predictor(regrouped)["energy"]
    raw_regrouped_energy = _uma_direct_energy(model, regrouped).reshape(-1, 1)
    torch.testing.assert_close(regrouped_energy, raw_regrouped_energy)
    assert not torch.allclose(regrouped_energy, base, rtol=1e-6, atol=1e-8)

    charge_batch = {**batch, "charge": torch.tensor([1, 0], dtype=torch.int32, device=device)}
    spin_batch = {**batch, "spin": torch.tensor([1, 0], dtype=torch.int32, device=device)}
    task_batch = {**batch, "task_index": torch.tensor(1, dtype=torch.int32, device=device)}
    charge_energy = predictor(charge_batch)["energy"]
    spin_energy = predictor(spin_batch)["energy"]
    task_energy = predictor(task_batch)["energy"]

    assert not torch.allclose(charge_energy, base, rtol=1e-6, atol=1e-8)
    assert not torch.allclose(spin_energy, base, rtol=1e-6, atol=1e-8)
    assert not torch.allclose(task_energy, base, rtol=1e-6, atol=1e-8)
    assert int(counters["stats"]["unique_graphs"]) == warmed_graph_count


@pytest.mark.compile
@pytest.mark.parametrize("presence", ((False, False), (False, True), (True, False), (True, True)))
@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
@pytest.mark.parametrize("validate_inputs", (False, True))
def test_uma_predictor_and_training_runner_accept_optional_conditioning_variants(
    presence: tuple[bool, bool],
    device_name: str,
    validate_inputs: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_compile = torch.compile

    def compile_eager(fn: object, **kwargs: object) -> object:
        return original_compile(fn, backend="eager", **kwargs)

    if device_name == "cpu":
        monkeypatch.setattr(torch, "compile", compile_eager)
    device = torch.device(device_name)
    model = UMAModel(_uma_config(), device=device, validate_inputs=validate_inputs).eval()
    batch = _uma_edge_batch(device=device)
    names = ("charge", "spin")
    for name, present in zip(names, presence, strict=True):
        if not present:
            batch.pop(name)

    strict_predictor = model.make_predictor(batch, PotentialRequest(), freeze_parameters=False)
    with pytest.raises(TypeError, match="charge must be a tensor"):
        strict_predictor({**batch, "charge": None})

    predictor = model.make_predictor(
        batch, PotentialRequest(), auto_convert_inputs=True, freeze_parameters=False
    )
    runner = model.make_training_runner(
        batch, PotentialRequest(("energy",)), auto_convert_inputs=True
    )
    expected = _uma_direct_energy(model, batch).reshape(-1, 1)
    omitted_batch = {name: value for name, value in batch.items() if name not in names}
    expected_omitted = _uma_direct_energy(model, omitted_batch).reshape(-1, 1)
    none_batch = dict(batch)
    for name in names:
        none_batch[name] = None
    for call in (predictor, runner):
        torch.testing.assert_close(call(batch)["energy"], expected)
        torch.testing.assert_close(call(none_batch)["energy"], expected_omitted)

    for field_index, name in enumerate(names):
        changed_presence = dict(batch)
        if presence[field_index]:
            changed_presence.pop(name)
        else:
            changed_presence[name] = torch.zeros(1, dtype=torch.int32, device=device)
        for call in (predictor, runner):
            expected_variant = _uma_direct_energy(model, changed_presence).reshape(-1, 1)
            torch.testing.assert_close(call(changed_presence)["energy"], expected_variant)


@pytest.mark.compile
def test_cpu_fullgraph_fx_capture_preserves_training_randomness_and_eval_determinism() -> None:
    """Exercise the public call through CPU FX capture, not Inductor compilation."""
    config = _small_uma_config().model_copy(
        update={
            "mole_dropout": 0.5,
            "composition_dropout": 0.5,
            "random_gamma": True,
        }
    )
    model = UMAModel(config, device="cpu").train()
    original_trainability = tuple(parameter.requires_grad for parameter in model.parameters())

    def backend(graph_module, _example_inputs):
        """Execute the captured FX graph directly as a bounded CPU compile check."""
        return graph_module.forward

    compiled = torch.compile(model, backend=backend, fullgraph=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(222)
        args, _geometry = coo_geometry(_inputs())
        training_energies = torch.stack([compiled(args)["energy"] for _ in range(8)])

        assert model.training is True
        assert tuple(parameter.requires_grad for parameter in model.parameters()) == (
            original_trainability
        )
        assert torch.unique(training_energies).numel() > 1

        model.eval()
        evaluation_energies = torch.stack([compiled(args)["energy"] for _ in range(3)])
        assert torch.equal(evaluation_energies[0], evaluation_energies[1])
        assert torch.equal(evaluation_energies[1], evaluation_energies[2])
        assert model.training is False
        assert tuple(parameter.requires_grad for parameter in model.parameters()) == (
            original_trainability
        )


@pytest.mark.compile
@pytest.mark.slow
@pytest.mark.parametrize("output_name", ("energy", "forces", "stress"))
def test_uma_training_runner_builds_requested_graph_while_model_stays_eval(
    output_name: str,
) -> None:
    model = UMAModel(_uma_config(), device="cpu", validate_inputs=True).eval()
    next(model.parameters()).requires_grad_(False)
    reference_batch = _uma_edge_batch(device=torch.device("cpu"))
    expected = dict(
        zip(("energy", "forces", "stress"), _uma_eager_efs(model, reference_batch), strict=True)
    )
    batch = dict(reference_batch)
    if output_name != "stress":
        batch.pop("cell")
        batch["edge_shifts"] = batch["edge_shifts"].to(dtype=batch["positions"].dtype)
    request = PotentialRequest((output_name,))
    modes = tuple(module.training for module in model.modules())
    trainability = tuple(parameter.requires_grad for parameter in model.parameters())
    with torch.no_grad():
        runner = model.make_training_runner(batch, request)
        actual = runner(batch)
        model.make_predictor(batch, PotentialRequest(), freeze_parameters=False)
    assert list(actual) == [output_name]
    torch.testing.assert_close(
        actual[output_name].reshape_as(expected[output_name]), expected[output_name]
    )
    assert actual[output_name].requires_grad
    actual[output_name].square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    assert modes == tuple(module.training for module in model.modules())
    assert trainability == tuple(parameter.requires_grad for parameter in model.parameters())


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_uma_empty_first_factory_traces_nonempty_graph_afterward(
    compile_derivatives: bool,
) -> None:
    device = torch.device("cuda")
    model = UMAModel(_uma_config(), device=device).eval()
    empty = _uma_empty_batch(2, device=device)
    predictor = model.make_predictor(
        empty,
        PotentialRequest(("energy", "forces", "stress")),
        compile_derivatives=compile_derivatives,
    )
    empty_outputs = predictor(empty)
    assert torch.count_nonzero(empty_outputs["forces"]) == 0
    assert torch.count_nonzero(empty_outputs["stress"]) == 0

    nonempty = _uma_multi_graph_batch(3, device=device)
    actual = predictor(nonempty)
    for name, reference in zip(
        ("energy", "forces", "stress"), _uma_eager_efs(model, nonempty), strict=True
    ):
        torch.testing.assert_close(actual[name].reshape_as(reference), reference)

    reordered = dict(nonempty)
    edge_order = torch.tensor([1, 0, 3, 2, 5, 4], device=device)
    reordered["edge_index"] = nonempty["edge_index"].index_select(1, edge_order)
    reordered["edge_shifts"] = nonempty["edge_shifts"].index_select(0, edge_order)
    reordered_actual = predictor(reordered)
    for name, reference in zip(
        ("energy", "forces", "stress"), _uma_eager_efs(model, reordered), strict=True
    ):
        torch.testing.assert_close(reordered_actual[name].reshape_as(reference), reference)


@pytest.mark.cuda
@pytest.mark.compile
def test_uma_empty_edge_training_force_and_stress_losses_backward() -> None:
    model = UMAModel(_uma_config(), device="cuda").train()
    batch = _uma_empty_batch(2, device=torch.device("cuda"))
    runner = model.make_training_runner(batch, PotentialRequest(("energy", "forces", "stress")))

    for output_name in ("forces", "stress"):
        for offset_target in (False, True):
            outputs = runner(batch)
            output = outputs[output_name]
            assert torch.count_nonzero(output) == 0
            target = torch.ones_like(output) if offset_target else torch.zeros_like(output)
            (output - target).square().mean().backward()
            for parameter in model.parameters():
                if parameter.grad is not None:
                    assert torch.isfinite(parameter.grad).all()
                    assert torch.count_nonzero(parameter.grad) == 0
            model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("freeze_parameters", (True, False))
def test_sevennet_conveniences_convert_inputs_and_preserve_requested_trainability(
    monkeypatch: pytest.MonkeyPatch,
    naive_sevennet_backend: None,
    freeze_parameters: bool,
) -> None:
    """Exercise convenience forwarding with real SevenNet values and gradients on CPU."""
    from nvalchemi_models import runners

    monkeypatch.setattr(runners, "create_compiled_runner", lambda fn, **kwargs: fn)
    monkeypatch.setattr(
        runners, "compile_calculation", lambda calculation, *args, **kwargs: calculation
    )
    model = SevenNetModel(_modal_config(), device="cpu").eval()
    batch = {
        **family_batch(SEVENNET, torch.device("cpu")),
        "task_index": torch.tensor(0, dtype=torch.int32),
    }
    prepared, _ = coo_geometry(batch)
    expected = model(prepared)["energy"].detach()
    wide = {
        name: value.to(torch.int64) if value.dtype == torch.int32 else value
        for name, value in batch.items()
    }
    parameters = tuple(model.parameters())
    flags = tuple(parameter.requires_grad for parameter in parameters)
    modes = tuple(module.training for module in model.modules())
    with pytest.raises(ValueError, match="native dtype"):
        model.make_predictor(wide, PotentialRequest(), freeze_parameters=False)
    predictor = model.make_predictor(
        wide, PotentialRequest(), auto_convert_inputs=True, freeze_parameters=freeze_parameters
    )
    torch.testing.assert_close(predictor(wide)["energy"], expected)
    assert all(
        actual is original for actual, original in zip(model.parameters(), parameters, strict=True)
    )
    assert tuple(parameter.requires_grad for parameter in parameters) == (
        (False,) * len(parameters) if freeze_parameters else flags
    )
    assert tuple(module.training for module in model.modules()) == modes
    assert wide["atomic_numbers"].dtype == torch.int64
    if not freeze_parameters:
        training = model.make_training_runner(wide, PotentialRequest(), auto_convert_inputs=True)
        energy = training(wide)["energy"]
        torch.testing.assert_close(energy.detach(), expected)
        energy.sum().backward()
        assert any(
            parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
            for parameter in parameters
        )
