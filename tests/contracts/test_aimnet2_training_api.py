# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public differentiable-training contracts for native AIMNet2."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models import compilation, runners
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models.aimnet2 import AIMNet2Config, AIMNet2Model
from nvalchemi_models.potentials import PotentialRequest


def _config(
    *, variant: str = "aimnet2-nse", atomic_numbers: tuple[int, ...] = (1,)
) -> AIMNet2Config:
    """Build a compact base or NSE configuration for training tests."""
    return AIMNet2Config(
        variant=variant,
        atomic_numbers=atomic_numbers,
        element_table_size=16,
        cutoff=3.0,
        short_range_coulomb_cutoff=2.5,
        radial_start=0.5,
        num_radial_basis=2,
        feature_channels=2,
        num_vector_combinations=1,
        interaction_mlp_hidden_channels=((4,), (4,)),
        aim_channels=3,
        readout_mlp_hidden_channels=(2,),
    )


def _batch(
    *, periodic: bool, device: torch.device, atomic_numbers: tuple[int, int] = (1, 1)
) -> dict[str, torch.Tensor]:
    """Build a two-atom raw matrix batch with optional periodic geometry."""
    batch = {
        "atomic_numbers": torch.tensor(atomic_numbers, dtype=torch.int32, device=device),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.2, 0.1]], dtype=torch.float32, device=device
        ),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32, device=device),
        "neighbor_matrix_shifts": torch.zeros(
            (2, 1, 3), dtype=torch.int32 if periodic else torch.float32, device=device
        ),
        "num_neighbors": torch.ones(2, dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
        "charge": torch.zeros(1, dtype=torch.float32, device=device),
        "spin": torch.zeros(1, dtype=torch.float32, device=device),
    }
    if periodic:
        batch["cell"] = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0) * 8.0
    return batch


def _raw_outputs(
    model: AIMNet2Model,
    batch: dict[str, torch.Tensor],
    *,
    positions: torch.Tensor,
    cell: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the eager core after preparing one raw matrix batch.

    Parameters
    ----------
    model : AIMNet2Model
        Model used for the prepared-mapping forward.
    batch : dict[str, torch.Tensor]
        Raw matrix batch containing atom, conditioning, and geometry inputs.
    positions : torch.Tensor
        Position target with shape ``[N,3]`` for this reference call.
    cell : torch.Tensor or None, optional
        Replacement cell with shape ``[B,3,3]`` for a strained reference.

    Returns
    -------
    dict[str, torch.Tensor]
        Direct outputs from the eager prepared-core call.
    """
    inputs = {**batch, "positions": positions}
    if cell is not None:
        inputs["cell"] = cell
    prepared, _geometry = matrix_geometry(inputs, validate_inputs=model.validate_inputs)
    return model(prepared)


def _parameter_gradients(
    model: AIMNet2Model, loss: torch.Tensor
) -> tuple[torch.Tensor | None, ...]:
    """Compute finite gradients for every trainable model parameter.

    Parameters
    ----------
    model : AIMNet2Model
        Model whose trainable parameters receive gradients.
    loss : torch.Tensor
        Scalar differentiable loss.

    Returns
    -------
    tuple[torch.Tensor or None, ...]
        Gradients in parameter iteration order. ``None`` marks an unused
        parameter; at least one finite, nonzero gradient is required.
    """
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradients = list(torch.autograd.grad(loss, parameters, allow_unused=True))
    assert any(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    assert any(torch.count_nonzero(gradient) for gradient in gradients if gradient is not None)
    return tuple(gradients)


def _assert_parameter_gradients_match(
    model: AIMNet2Model,
    actual_loss: torch.Tensor,
    reference_loss: torch.Tensor,
) -> None:
    """Compare runner and eager-core gradients, including unused parameters.

    Parameters
    ----------
    model : AIMNet2Model
        Model shared by both calculations.
    actual_loss, reference_loss : torch.Tensor
        Scalar losses from the training runner and eager prepared-core path.

    Notes
    -----
    Missing gradients are equivalent only when the other route's gradient is
    absent or exactly zero; materialized gradients use ``rtol=1e-3`` and
    ``atol=1e-5``.
    """
    actual = _parameter_gradients(model, actual_loss)
    reference = _parameter_gradients(model, reference_loss)
    assert len(actual) == len(reference)
    for actual_gradient, reference_gradient in zip(actual, reference, strict=True):
        if actual_gradient is None:
            assert reference_gradient is None or not torch.count_nonzero(reference_gradient)
        elif reference_gradient is None:
            assert not torch.count_nonzero(actual_gradient)
        else:
            torch.testing.assert_close(
                actual_gradient,
                reference_gradient,
                rtol=1.0e-3,
                atol=1.0e-5,
            )


def test_base_aimnet2_training_runner_returns_direct_zero_spin_charges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = AIMNet2Model(_config(variant="aimnet2"), device="cpu")
    batch = _batch(periodic=False, device=torch.device("cpu"))

    def capture_compiled(_model, *, fullgraph):
        def evaluate(inputs, *, halo=None):
            assert halo is None
            return {
                "spin_charges": inputs["atomic_numbers"].new_zeros(
                    inputs["atomic_numbers"].shape[0], dtype=torch.float32
                )
            }

        return evaluate

    monkeypatch.setattr(runners, "create_compiled_runner", capture_compiled)
    runner = model.make_training_runner(batch, PotentialRequest(("spin_charges",)))

    outputs = runner(batch)
    assert list(outputs) == ["spin_charges"]
    torch.testing.assert_close(outputs["spin_charges"], torch.zeros((2,)))


def test_training_runner_rejects_inference_mode_at_construction() -> None:
    model = AIMNet2Model(_config(), device="cpu")

    batch = _batch(periodic=False, device=torch.device("cpu"))
    with torch.inference_mode(), pytest.raises(RuntimeError, match="torch.inference_mode"):
        model.make_training_runner(batch, PotentialRequest())


@pytest.mark.parametrize("validate_inputs", (False, True))
def test_training_runner_mode_guard_is_independent_of_value_diagnostics(
    validate_inputs: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = AIMNet2Model(_config(), device="cpu", validate_inputs=validate_inputs).eval()
    batch = _batch(periodic=False, device=torch.device("cpu"))

    def capture_compiled(_model, *, fullgraph):
        def evaluate(inputs, *, halo=None):
            assert halo is None
            batch_size = inputs["batch_ptr"].shape[0] - 1
            return {"energy": inputs["charge"].new_ones((batch_size, 1), dtype=torch.float64)}

        return evaluate

    monkeypatch.setattr(runners, "create_compiled_runner", capture_compiled)
    runner = model.make_training_runner(batch, PotentialRequest())
    model.train()
    with pytest.raises(RuntimeError, match="module modes changed"):
        runner(batch)


@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
@pytest.mark.parametrize("validate_inputs", (False, True))
def test_training_runner_reuses_matrix_route_across_shift_encodings(
    validate_inputs: bool, device_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device(device_name)
    model = AIMNet2Model(_config(), device=device, validate_inputs=validate_inputs).eval()

    def capture_compiled(_model, *, fullgraph):
        def evaluate(inputs, *, halo=None):
            assert halo is None
            row_energy = inputs["matrix_vectors"].square().sum(dim=(-1, -2))
            energy = torch.zeros(
                (inputs["batch_ptr"].shape[0] - 1,), dtype=torch.float64, device=device
            ).index_add(0, inputs["batch_idx"].long(), row_energy.to(torch.float64))
            return {"energy": energy[:, None]}

        return evaluate

    monkeypatch.setattr(runners, "create_compiled_runner", capture_compiled)
    lattice = _batch(periodic=True, device=device)
    lattice["cell"] = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0) * 2.0
    lattice["neighbor_matrix_shifts"] = torch.tensor(
        [[[-1, 0, 0]], [[1, 0, 0]]], dtype=torch.int32, device=device
    )
    cartesian = {
        **{name: value for name, value in lattice.items() if name != "cell"},
        "neighbor_matrix_shifts": lattice["neighbor_matrix_shifts"].to(torch.float32)
        @ lattice["cell"][0],
    }
    for seed, first, second in (
        (lattice, lattice, cartesian),
        (cartesian, cartesian, lattice),
    ):
        runner = model.make_training_runner(seed, PotentialRequest(("energy",)))
        torch.testing.assert_close(
            runner(first)["energy"], runner(second)["energy"], rtol=0, atol=0
        )


@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
@pytest.mark.parametrize("validate_inputs", (False, True))
@pytest.mark.parametrize("invalid_field", ("missing_cell", "empty_cell", "shift_dtype"))
def test_training_stress_requires_cell_and_lattice_shifts_on_every_call(
    validate_inputs: bool,
    device_name: str,
    invalid_field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device(device_name)
    model = AIMNet2Model(_config(), device=device, validate_inputs=validate_inputs).eval()

    def capture_complete(_calculation, _example_batch, *, fullgraph):
        def evaluate(batch):
            _inputs, geometry = matrix_geometry(batch, forces=True, stress=True)
            return {
                "stress": torch.zeros(
                    (geometry.batch_ptr.shape[0] - 1, 3, 3), device=device, dtype=torch.float32
                )
            }

        return evaluate

    monkeypatch.setattr(runners, "compile_calculation", capture_complete)
    batch = _batch(periodic=True, device=device)
    runner = model.make_training_runner(batch, PotentialRequest(("stress",)))
    invalid_batch = dict(batch)
    if invalid_field == "missing_cell":
        invalid_batch.pop("cell")
    elif invalid_field == "empty_cell":
        invalid_batch["cell"] = torch.empty((0, 3, 3), dtype=torch.float32, device=device)
    else:
        invalid_batch["neighbor_matrix_shifts"] = batch["neighbor_matrix_shifts"].to(
            dtype=torch.float32
        )

    with pytest.raises(ValueError, match="cell|shifts"):
        runner(invalid_batch)


@pytest.mark.cuda
@pytest.mark.compile
def test_training_runner_supports_nonperiodic_forces_and_shift_encoding_variants() -> None:
    model = AIMNet2Model(_config(), validate_inputs=True).cuda().train()
    lattice_batch = _batch(periodic=True, device=torch.device("cuda"))
    lattice_batch["cell"] = torch.eye(3, dtype=torch.float32, device="cuda").unsqueeze(0) * 2.0
    lattice_batch["neighbor_matrix_shifts"] = torch.tensor(
        [[[-1, 0, 0]], [[1, 0, 0]]], dtype=torch.int32, device="cuda"
    )
    batch = {
        **{name: value for name, value in lattice_batch.items() if name != "cell"},
        "neighbor_matrix_shifts": lattice_batch["neighbor_matrix_shifts"].to(torch.float32)
        @ lattice_batch["cell"][0],
    }
    initial_modes = tuple(module.training for module in model.modules())
    initial_trainability = tuple(parameter.requires_grad for parameter in model.parameters())
    runner = model.make_training_runner(batch, PotentialRequest(("forces",)))

    outputs = runner(batch)
    reference_positions = batch["positions"].detach().requires_grad_(True)
    reference_energy = _raw_outputs(model, batch, positions=reference_positions)["energy"]
    reference_forces = -torch.autograd.grad(
        reference_energy.sum(), reference_positions, create_graph=True, retain_graph=True
    )[0]

    assert list(outputs) == ["forces"]
    assert outputs["forces"].shape == (2, 3)
    torch.testing.assert_close(outputs["forces"], reference_forces)

    _assert_parameter_gradients_match(
        model,
        outputs["forces"].square().mean(),
        reference_forces.square().mean(),
    )
    assert tuple(module.training for module in model.modules()) == initial_modes
    assert (
        tuple(parameter.requires_grad for parameter in model.parameters()) == initial_trainability
    )

    cartesian_from_lattice = runner(lattice_batch)
    lattice_runner = model.make_training_runner(lattice_batch, PotentialRequest(("forces",)))
    lattice_outputs = lattice_runner(lattice_batch)
    torch.testing.assert_close(
        outputs["forces"], cartesian_from_lattice["forces"], rtol=1e-5, atol=1e-6
    )
    lattice_from_cartesian = lattice_runner(batch)
    torch.testing.assert_close(
        lattice_outputs["forces"], lattice_from_cartesian["forces"], rtol=1e-5, atol=1e-6
    )

    model.eval()
    with pytest.raises(RuntimeError, match="modes changed"):
        runner(batch)


@pytest.mark.cuda
@pytest.mark.compile
def test_training_runner_returns_periodic_stress_matching_raw_energy_derivative() -> None:
    model = AIMNet2Model(_config(), validate_inputs=True).cuda().train()
    batch = _batch(periodic=True, device=torch.device("cuda"))
    runner = model.make_training_runner(batch, PotentialRequest(("stress",)))

    outputs = runner(batch)
    strain = torch.zeros((1, 3, 3), dtype=batch["positions"].dtype, device="cuda")
    strain.requires_grad_(True)
    deformation = torch.eye(3, device="cuda") + 0.5 * (strain + strain.mT)
    positions = torch.einsum("ni,nij->nj", batch["positions"], deformation[batch["batch_idx"]])
    cell = batch["cell"] @ deformation
    reference_energy = _raw_outputs(model, batch, positions=positions, cell=cell)["energy"]
    reference_stress = torch.autograd.grad(
        reference_energy.sum(), strain, create_graph=True, retain_graph=True
    )[0] / torch.det(batch["cell"]).abs().view(-1, 1, 1)

    assert list(outputs) == ["stress"]
    assert outputs["stress"].shape == (1, 3, 3)
    torch.testing.assert_close(outputs["stress"], reference_stress)
    _assert_parameter_gradients_match(
        model,
        outputs["stress"].square().mean(),
        reference_stress.square().mean(),
    )


@pytest.mark.cuda
@pytest.mark.compile
def test_training_runner_selects_nse_charge_extensions_with_parameter_graphs() -> None:
    model = AIMNet2Model(_config(atomic_numbers=(1, 8))).cuda().train()
    batch = _batch(periodic=False, device=torch.device("cuda"), atomic_numbers=(1, 8))
    batch["spin"][:] = 1.0
    runner = model.make_training_runner(batch, PotentialRequest(("spin_charges", "charges")))

    outputs = runner(batch)
    reference = _raw_outputs(model, batch, positions=batch["positions"])

    assert list(outputs) == ["charges", "spin_charges"]
    assert outputs["charges"].shape == outputs["spin_charges"].shape == (2,)
    torch.testing.assert_close(outputs["charges"], reference["charges"])
    torch.testing.assert_close(outputs["spin_charges"], reference["spin_charges"])
    _assert_parameter_gradients_match(
        model,
        outputs["charges"].square().mean() + outputs["spin_charges"].square().mean(),
        reference["charges"].square().mean() + reference["spin_charges"].square().mean(),
    )
    with torch.inference_mode(), pytest.raises(RuntimeError, match="torch.inference_mode"):
        runner(batch)


def _dynamic_matrix_batches(
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], tuple[dict[str, torch.Tensor], ...]]:
    """Build matrix batches varying systems, atoms, and neighbor width.

    Parameters
    ----------
    device : torch.device
        Device for every generated tensor.

    Returns
    -------
    tuple[dict[str, torch.Tensor], tuple[dict[str, torch.Tensor], ...]]
        Periodic original batch and compatible variants with changed ``B``,
        ``N``, or ``K``, including zero neighbor width.
    """
    original = {
        "atomic_numbers": torch.ones(4, dtype=torch.int32, device=device),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.2, 0.1], [2.0, 0.3, 0.2], [3.0, 0.5, 0.4]],
            dtype=torch.float32,
            device=device,
        ),
        "neighbor_matrix": torch.tensor([[1], [0], [-1], [-1]], dtype=torch.int32, device=device),
        "neighbor_matrix_shifts": torch.zeros((4, 1, 3), dtype=torch.int32, device=device),
        "num_neighbors": torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(4, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 4], dtype=torch.int32, device=device),
        "cell": torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0) * 8.0,
        "charge": torch.zeros(1, dtype=torch.float32, device=device),
        "spin": torch.zeros(1, dtype=torch.float32, device=device),
    }
    two_systems = {
        **original,
        "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        "cell": original["cell"].repeat(2, 1, 1),
        "charge": torch.zeros(2, dtype=torch.float32, device=device),
        "spin": torch.zeros(2, dtype=torch.float32, device=device),
    }
    wider_matrix = {
        **two_systems,
        "neighbor_matrix": torch.cat(
            (
                two_systems["neighbor_matrix"],
                torch.full((4, 1), -1, dtype=torch.int32, device=device),
            ),
            dim=1,
        ),
        "neighbor_matrix_shifts": torch.cat(
            (
                two_systems["neighbor_matrix_shifts"],
                torch.zeros((4, 1, 3), dtype=torch.int32, device=device),
            ),
            dim=1,
        ),
    }
    more_atoms = {
        **wider_matrix,
        "atomic_numbers": torch.cat(
            (wider_matrix["atomic_numbers"], torch.ones(1, dtype=torch.int32, device=device))
        ),
        "positions": torch.cat(
            (
                wider_matrix["positions"],
                torch.tensor([[4.0, 0.6, 0.5]], dtype=torch.float32, device=device),
            )
        ),
        "neighbor_matrix": torch.cat(
            (
                wider_matrix["neighbor_matrix"],
                torch.full((1, 2), -1, dtype=torch.int32, device=device),
            )
        ),
        "neighbor_matrix_shifts": torch.cat(
            (
                wider_matrix["neighbor_matrix_shifts"],
                torch.zeros((1, 2, 3), dtype=torch.int32, device=device),
            )
        ),
        "num_neighbors": torch.cat(
            (wider_matrix["num_neighbors"], torch.zeros(1, dtype=torch.int32, device=device))
        ),
        "batch_idx": torch.cat(
            (wider_matrix["batch_idx"], torch.ones(1, dtype=torch.int32, device=device))
        ),
        "batch_ptr": torch.tensor([0, 2, 5], dtype=torch.int32, device=device),
    }
    zero_width = {
        **original,
        "neighbor_matrix": torch.empty((4, 0), dtype=torch.int32, device=device),
        "neighbor_matrix_shifts": torch.empty((4, 0, 3), dtype=torch.int32, device=device),
        "num_neighbors": torch.zeros(4, dtype=torch.int32, device=device),
    }
    return original, (two_systems, wider_matrix, more_atoms, zero_width, original)


def test_runner_converts_declared_conditioning_shapes_and_dtypes_before_core_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = AIMNet2Model(_config(), device="cpu")
    original = _batch(periodic=False, device=torch.device("cpu"))
    original["charge"] = torch.tensor([[0.25]], dtype=torch.float64)
    original["spin"] = torch.tensor([[-0.5]], dtype=torch.float64)
    observed: list[tuple[torch.Size, torch.Size, torch.dtype, torch.dtype, float, float]] = []

    def evaluate(inputs, *, halo=None):
        """Record conditioning metadata received by the model forward."""
        assert halo is None
        observed.append(
            (
                inputs["charge"].shape,
                inputs["spin"].shape,
                inputs["charge"].dtype,
                inputs["spin"].dtype,
                float(inputs["charge"][0]),
                float(inputs["spin"][0]),
            )
        )
        return {"energy": torch.zeros((inputs["batch_ptr"].shape[0] - 1, 1), dtype=torch.float64)}

    monkeypatch.setattr(model, "forward", evaluate)
    monkeypatch.setattr(runners, "create_compiled_runner", lambda calculation, **_: calculation)
    with pytest.raises(ValueError, match="charge must have native shape"):
        model.make_predictor(original, PotentialRequest(("energy",)))
    predictor = model.make_predictor(
        original,
        PotentialRequest(("energy",)),
        auto_convert_inputs=True,
    )
    predictor(original)
    flattened = {
        **original,
        "charge": original["charge"].reshape(-1),
        "spin": original["spin"].reshape(-1),
    }
    predictor(flattened)
    assert observed == [
        (torch.Size((1,)), torch.Size((1,)), torch.float32, torch.float32, 0.25, -0.5),
        (torch.Size((1,)), torch.Size((1,)), torch.float32, torch.float32, 0.25, -0.5),
    ]
    assert original["charge"].shape == (1, 1) and original["charge"].dtype == torch.float64
    assert original["spin"].shape == (1, 1) and original["spin"].dtype == torch.float64


def test_training_runner_preserves_gradients_through_conditioning_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = AIMNet2Model(_config(), device="cpu")
    batch = _batch(periodic=False, device=torch.device("cpu"))
    charge = torch.tensor([[0.25]], dtype=torch.float64, requires_grad=True)
    spin = torch.tensor([[-0.5]], dtype=torch.float64, requires_grad=True)
    batch["charge"] = charge
    batch["spin"] = spin

    def evaluate(inputs, *, halo=None):
        """Expose the converted conditioning graph as a scalar model output."""
        assert halo is None
        energy = (inputs["charge"].sum() + inputs["spin"].sum()).to(torch.float64)
        return {"energy": energy.reshape(1, 1)}

    monkeypatch.setattr(model, "forward", evaluate)
    monkeypatch.setattr(runners, "create_compiled_runner", lambda calculation, **_: calculation)
    runner = model.make_training_runner(
        batch,
        PotentialRequest(("energy",)),
        auto_convert_inputs=True,
    )

    energy = runner(batch)["energy"]
    torch.testing.assert_close(energy, torch.tensor([[-0.25]], dtype=torch.float64))
    energy.sum().backward()
    torch.testing.assert_close(charge.grad, torch.ones_like(charge))
    torch.testing.assert_close(spin.grad, torch.ones_like(spin))


def _eager_efs(
    model: AIMNet2Model, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute eager AIMNet2 energy, forces, and tensile-positive stress.

    Parameters
    ----------
    model : AIMNet2Model
        Model evaluated through prepared matrix mappings.
    batch : dict[str, torch.Tensor]
        Periodic matrix batch with positions, cell, and atom-to-system data.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Energy ``[B,1]`` in float64 eV, forces ``[N,3]`` in float32 eV/Angstrom,
        and tensile-positive stress ``[B,3,3]`` in float32 eV/Angstrom cubed.

    Notes
    -----
    The fixture must be fully periodic. Strain gradients are normalized by each
    cell's absolute volume.
    """
    positions = batch["positions"].detach().clone().requires_grad_(True)
    energy = _raw_outputs(model, batch, positions=positions)["energy"]
    forces = -torch.autograd.grad(energy.sum(), positions, create_graph=True)[0]

    strain = torch.zeros(
        (batch["cell"].shape[0], 3, 3), dtype=positions.dtype, device=positions.device
    ).requires_grad_(True)
    deformation = torch.eye(3, dtype=positions.dtype, device=positions.device) + 0.5 * (
        strain + strain.mT
    )
    deformed_positions = torch.einsum(
        "ni,nij->nj", batch["positions"], deformation[batch["batch_idx"].long()]
    )
    deformed_cell = batch["cell"] @ deformation
    strained_energy = _raw_outputs(model, batch, positions=deformed_positions, cell=deformed_cell)[
        "energy"
    ]
    stress = torch.autograd.grad(strained_energy.sum(), strain, create_graph=True)[0]
    stress = stress / torch.det(batch["cell"]).abs().view(-1, 1, 1)
    return energy, forces, stress


def _assert_gradients_match(
    model: AIMNet2Model,
    actual_loss: torch.Tensor,
    expected_loss: torch.Tensor,
    *,
    require_charge_projection: bool = False,
) -> None:
    """Check runner parameter gradients against the eager mapping reference.

    Parameters
    ----------
    model : AIMNet2Model
        Model whose trainable parameters are compared.
    actual_loss, expected_loss : torch.Tensor
        Scalar losses from the runner and eager prepared-core paths.
    require_charge_projection : bool, default False
        Require finite, nonzero charge-projection gradients and compare them
        with a tighter absolute tolerance.

    Notes
    -----
    The comparison preserves missing-versus-zero gradient semantics and uses
    ``rtol=1e-3`` and ``atol=1e-5`` for materialized gradients.
    """
    named_parameters = tuple(
        (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    if require_charge_projection:
        assert any(name == "charge_projection" for name, _ in named_parameters)
    parameters = tuple(parameter for _, parameter in named_parameters)
    actual_gradients = torch.autograd.grad(actual_loss, parameters, allow_unused=True)
    expected_gradients = torch.autograd.grad(expected_loss, parameters, allow_unused=True)
    for (name, _), actual, expected in zip(
        named_parameters, actual_gradients, expected_gradients, strict=True
    ):
        if require_charge_projection and name == "charge_projection":
            assert actual is not None and expected is not None
            for gradient in (actual, expected):
                assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-9)
            continue
        if actual is None and expected is None:
            continue
        if actual is None:
            assert expected is not None and torch.count_nonzero(expected) == 0, name
        elif expected is None:
            assert torch.count_nonzero(actual) == 0, name
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_matrix_predictor_reuses_one_runner_across_independent_sizes(
    compile_derivatives: bool,
) -> None:
    device = torch.device("cuda")
    original, batches = _dynamic_matrix_batches(device)
    model = AIMNet2Model(_config(), device=device).eval()
    request = PotentialRequest(("energy", "forces", "stress"))
    predictor = model.make_predictor(original, request, compile_derivatives=compile_derivatives)

    for batch in batches:
        actual = predictor(batch)
        expected = _eager_efs(model, batch)
        for name, reference in zip(("energy", "forces", "stress"), expected, strict=True):
            torch.testing.assert_close(actual[name].reshape_as(reference), reference)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_nonperiodic_matrix_predictor_reuses_one_runner_across_sizes(
    compile_derivatives: bool,
) -> None:
    device = torch.device("cuda")
    original, batches = _dynamic_matrix_batches(device)

    def nonperiodic(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            **{name: value for name, value in batch.items() if name != "cell"},
            "neighbor_matrix_shifts": batch["neighbor_matrix_shifts"].to(torch.float32),
        }

    original = nonperiodic(original)
    batches = tuple(nonperiodic(batch) for batch in batches)
    model = AIMNet2Model(_config(), device=device).eval()
    request = PotentialRequest(("energy", "forces"))
    predictor = model.make_predictor(original, request, compile_derivatives=compile_derivatives)

    for batch in batches:
        actual = predictor(batch)
        positions = batch["positions"].detach().clone().requires_grad_(True)
        reference_energy = _raw_outputs(model, batch, positions=positions)["energy"]
        reference_forces = -torch.autograd.grad(
            reference_energy.sum(), positions, create_graph=True
        )[0]
        torch.testing.assert_close(actual["energy"].reshape_as(reference_energy), reference_energy)
        torch.testing.assert_close(actual["forces"], reference_forces)


@pytest.mark.cuda
@pytest.mark.compile
def test_matrix_training_runner_handles_dynamic_sizes_and_parameter_gradients() -> None:
    device = torch.device("cuda")
    original, batches = _dynamic_matrix_batches(device)
    model = AIMNet2Model(_config(), device=device).eval()
    request = PotentialRequest(("energy", "forces", "stress"))
    runner = model.make_training_runner(original, request)
    grown_outputs: dict[str, torch.Tensor] | None = None
    grown_reference: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    for batch in batches:
        actual = runner(batch)
        expected = _eager_efs(model, batch)
        for name, reference in zip(("energy", "forces", "stress"), expected, strict=True):
            torch.testing.assert_close(actual[name].reshape_as(reference), reference)
        if batch["positions"].shape[0] > original["positions"].shape[0]:
            grown_outputs = actual
            grown_reference = expected

    assert grown_outputs is not None
    assert grown_reference is not None
    loss = (
        grown_outputs["energy"].square().mean()
        + grown_outputs["forces"].square().mean()
        + grown_outputs["stress"].square().mean()
    )
    reference_loss = (
        grown_reference[0].square().mean()
        + grown_reference[1].square().mean()
        + grown_reference[2].square().mean()
    )
    _assert_gradients_match(model, loss, reference_loss)


@pytest.mark.cuda
@pytest.mark.compile
def test_nse_training_runner_preserves_mixed_charge_projection_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    original, batches = _dynamic_matrix_batches(device)
    config = AIMNet2Config(
        atomic_numbers=(1, 8),
        element_table_size=16,
        cutoff=3.0,
        short_range_coulomb_cutoff=2.5,
        radial_start=0.5,
        interaction_mlp_hidden_channels=((4,), (4,), (4,)),
        aim_channels=3,
        readout_mlp_hidden_channels=(2,),
    )
    model = AIMNet2Model(config, device=device).eval()
    for batch in batches:
        batch["atomic_numbers"][1] = 8
        batch["charge"].fill_(0.3)
        batch["spin"].fill_(0.4)

    original_compile = compilation.create_compiled_runner
    operator = torch.ops.nvalchemi_models.aimnet2_portable_interaction_input.default
    forward_counts = []

    def compile_fullgraph(graph, **kwargs):
        forward_counts.append(sum(node.target == operator for node in graph.graph.nodes))
        return original_compile(graph, **{**kwargs, "fullgraph": True})

    monkeypatch.setattr(compilation, "create_compiled_runner", compile_fullgraph)
    request = PotentialRequest(("energy", "forces", "stress"))
    runner = model.make_training_runner(original, request)
    grown_outputs: dict[str, torch.Tensor] | None = None
    grown_reference: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    for batch in batches:
        actual = runner(batch)
        expected = _eager_efs(model, batch)
        for name, reference in zip(("energy", "forces", "stress"), expected, strict=True):
            # The network's per-atom energies are FP32 before graph reduction.
            tolerances = {"rtol": 1e-5, "atol": 1e-6} if name == "energy" else {}
            torch.testing.assert_close(actual[name].reshape_as(reference), reference, **tolerances)
        if batch["positions"].shape[0] > original["positions"].shape[0]:
            grown_outputs = actual
            grown_reference = expected

    assert grown_outputs is not None
    assert grown_reference is not None
    assert set(forward_counts) == {2}

    # A derivative-only loss exercises the mixed geometry/parameter graph.
    loss = grown_outputs["forces"].square().mean() + grown_outputs["stress"].square().mean()
    reference_loss = grown_reference[1].square().mean() + grown_reference[2].square().mean()
    _assert_gradients_match(model, loss, reference_loss, require_charge_projection=True)
