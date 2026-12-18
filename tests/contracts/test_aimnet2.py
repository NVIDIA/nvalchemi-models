# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public AIMNet2 configuration, matrix-input, and charge contracts."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models import load_model, runners, save_model
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models._checkpoint import (
    canonical_model_inventory,
    restore_canonical_state,
    validate_canonical_inventory,
    write_native_checkpoint,
)
from nvalchemi_models.models.aimnet2 import AIMNet2Config, AIMNet2Model
from nvalchemi_models.models.aimnet2._charge import nse
from nvalchemi_models.models.aimnet2.checkpoint import AIMNet2Construction
from nvalchemi_models.potentials import PotentialRequest
from tests._support.native_checkpoints import native_state, read_native_file


def _config(*, variant: str = "aimnet2-nse") -> AIMNet2Config:
    """Build the small base or NSE configuration used by contract tests."""
    return AIMNet2Config(
        variant=variant,
        atomic_numbers=(1, 8),
        element_table_size=16,
        cutoff=3.0,
        short_range_coulomb_cutoff=2.5,
        radial_start=0.5,
        num_radial_basis=2,
        feature_channels=2,
        num_vector_combinations=1,
        interaction_mlp_hidden_channels=((4,), (4,), (4,)),
        aim_channels=3,
        readout_mlp_hidden_channels=(2,),
    )


def _matrix_batch(device: torch.device) -> dict[str, torch.Tensor]:
    """Build a two-atom, one-system matrix batch on ``device``."""
    return {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32, device=device),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=device),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32, device=device),
        "neighbor_matrix_shifts": torch.zeros((2, 1, 3), device=device),
        "num_neighbors": torch.ones(2, dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
    }


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_config_rejects_removed_dtype_field(dtype: str) -> None:
    assert "dtype" not in AIMNet2Config.model_fields
    with pytest.raises(ValidationError):
        AIMNet2Config(atomic_numbers=(1, 8), dtype=dtype)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("atomic_energy_shifts", ()),
        ("num_radial", 2),
        ("interaction_hidden", ((4,), (4,))),
        ("readout_hidden", (2,)),
        ("num_types", 16),
    ),
)
def test_config_rejects_obsolete_vocabulary(field: str, value: object) -> None:
    with pytest.raises(ValidationError, match=field):
        AIMNet2Config(atomic_numbers=(1, 8), **{field: value})


def test_config_derives_interaction_count_without_serializing_it() -> None:
    config = _config()

    assert config.num_interactions == len(config.interaction_mlp_hidden_channels) == 3
    assert "num_interactions" not in AIMNet2Config.model_fields
    assert "num_interactions" not in config.model_dump()


def test_config_infers_element_table_and_radial_basis_defaults() -> None:
    config = AIMNet2Config(atomic_numbers=(1, 8))

    assert config.element_table_size == 9
    assert config.num_radial_basis == 16
    assert config.radial_centers is not None
    assert len(config.radial_centers) == config.num_radial_basis
    assert config.radial_width is not None


@pytest.mark.parametrize("freeze_mode", ("all", "partial"))
def test_public_checkpoint_helpers_roundtrip_cpu_model_state_and_flags(
    tmp_path, freeze_mode: str
) -> None:
    config = _config().model_copy(update={"self_atomic_energies": (-1.25, -2.5)})
    model = AIMNet2Model(config, device="cpu")
    parameter = next(model.parameters())
    if freeze_mode == "all":
        model.requires_grad_(False)
    else:
        parameter.requires_grad_(False)
    with torch.no_grad():
        parameter.add_(0.125)
    model._source_provenance = {"source": "public-checkpoint-test", "revision": 3}
    inventory = canonical_model_inventory(model)
    state = native_state(model)
    path = tmp_path / "aimnet2-public-checkpoint.safetensors"
    save_model(model, path)
    envelope, loaded_state = read_native_file(path)

    assert envelope["envelope_version"] == 1
    assert envelope["model_type"] == "aimnet2"
    assert envelope["construction_version"] == 1
    serialized_config = envelope["construction"]["config"]
    assert serialized_config == model.config.model_dump(mode="json")
    assert serialized_config["element_table_size"] == 16
    assert serialized_config["num_radial_basis"] == 2
    assert serialized_config["interaction_mlp_hidden_channels"] == [[4], [4], [4]]
    assert serialized_config["readout_mlp_hidden_channels"] == [2]
    assert serialized_config["self_atomic_energies"] == [-1.25, -2.5]
    assert not {
        "atomic_energy_shifts",
        "num_radial",
        "interaction_hidden",
        "readout_hidden",
        "num_types",
    }.intersection(serialized_config)
    assert envelope["provenance"] == model._source_provenance
    assert envelope["tensor_inventory"] == {
        name: {**entry, "shape": list(entry["shape"])} for name, entry in inventory.items()
    }
    assert "dtype" not in envelope["construction"]["config"]
    parameter_name = next(name for name, value in model.named_parameters() if value is parameter)
    assert inventory[parameter_name]["requires_grad"] is False
    validate_canonical_inventory(inventory, state)
    for name, tensor in state.items():
        torch.testing.assert_close(loaded_state[name], tensor.detach())

    invalid_construction = model.export_construction().model_dump(mode="json")
    invalid_construction["config"]["dtype"] = "float32"
    with pytest.raises(ValidationError):
        AIMNet2Construction.model_validate(invalid_construction)

    restored = load_model(path, device="cpu")
    assert restored.training is False
    assert restored._source_provenance == model._source_provenance
    restored_parameters = dict(restored.named_parameters())
    source_parameters = dict(model.named_parameters())
    assert restored_parameters.keys() == source_parameters.keys()
    for name, source in source_parameters.items():
        assert restored_parameters[name].requires_grad == source.requires_grad
        torch.testing.assert_close(restored_parameters[name], source)


def test_rejected_checkpoint_inventory_preserves_aimnet2_values_and_trainability() -> None:
    source = AIMNet2Model(_config(), device="cpu")
    source.requires_grad_(False)
    inventory = canonical_model_inventory(source)
    tensors = native_state(source)
    parameter_name = next(name for name, _ in source.named_parameters())
    original_shape = inventory[parameter_name]["shape"]
    mismatched_shape = (original_shape[0] + 1, *original_shape[1:])
    inventory[parameter_name]["shape"] = mismatched_shape
    tensors[parameter_name] = torch.zeros(mismatched_shape, dtype=tensors[parameter_name].dtype)

    target = AIMNet2Model(_config(), device="cpu")
    next(target.parameters()).requires_grad_(False)
    trainability_before = {
        name: parameter.requires_grad for name, parameter in target.named_parameters()
    }
    state_before = {name: value.detach().clone() for name, value in target.state_dict().items()}

    with pytest.raises(ValueError, match="canonical tensor kind or shape mismatch"):
        restore_canonical_state(target, tensors, inventory)

    assert {
        name: parameter.requires_grad for name, parameter in target.named_parameters()
    } == trainability_before
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, state_before[name], rtol=0, atol=0)


def test_double_neural_checkpoint_is_rejected_before_state_load(tmp_path) -> None:
    model = AIMNet2Model(_config(), device="cpu")
    inventory = canonical_model_inventory(model)
    state = native_state(model)
    double_state: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if tensor.is_floating_point():
            inventory[name]["dtype"] = "float64"
            double_state[name] = (
                tensor.detach().to(torch.float64).requires_grad_(tensor.requires_grad)
            )
        else:
            double_state[name] = tensor.detach()

    path = tmp_path / "double-neural-state.safetensors"
    write_native_checkpoint(
        path,
        model_type="aimnet2",
        construction_version=1,
        construction=model.export_construction().model_dump(mode="json"),
        tensors=double_state,
        inventory=inventory,
    )

    with pytest.raises(ValueError, match="canonical tensor dtype mismatch"):
        AIMNet2Model.from_checkpoint(path, device="cpu")


def test_base_predictor_keeps_optional_spin_presence_live_without_scalar_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("predictor extracted an optional conditioning scalar")
            return func(*args, **(kwargs or {}))

    model = AIMNet2Model(_config(variant="aimnet2"), device="cpu").eval()
    batch = _matrix_batch(torch.device("cpu"))
    batch["charge"] = torch.zeros(1)

    def evaluate(inputs, *, halo=None):
        """Expose optional spin handling through prepared model outputs."""
        assert halo is None
        batch_size = inputs["batch_ptr"].shape[0] - 1
        energy = inputs["charge"].new_zeros((batch_size, 1), dtype=torch.float64)
        return {
            "energy": energy,
            "spin_charges": inputs["atomic_numbers"].new_zeros(
                inputs["atomic_numbers"].shape[0], dtype=torch.float32
            ),
        }

    monkeypatch.setattr(model, "forward", evaluate)
    monkeypatch.setattr(runners, "create_compiled_runner", lambda calculation, **_: calculation)
    predictor = model.make_predictor(batch, PotentialRequest(("energy", "spin_charges")))

    with RejectScalarExtraction():
        absent = predictor(batch)
        present = predictor({**batch, "spin": torch.tensor([4.0])})

    torch.testing.assert_close(absent["energy"], torch.zeros((1, 1), dtype=torch.float64))
    torch.testing.assert_close(present["energy"], absent["energy"])
    torch.testing.assert_close(absent["spin_charges"], torch.zeros((2,)))
    torch.testing.assert_close(present["spin_charges"], absent["spin_charges"])


@pytest.mark.parametrize("validate_inputs", (False, True))
@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
def test_predictor_reuses_matrix_runner_across_shift_encodings(
    validate_inputs: bool, device_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device(device_name)
    model = AIMNet2Model(_config(), device=device, validate_inputs=validate_inputs).eval()

    def evaluate(inputs, *, halo=None):
        """Expose prepared matrix geometry through a simple observable energy."""
        assert halo is None
        row_energy = inputs["matrix_vectors"].square().sum(dim=(-1, -2))
        energy = torch.zeros(
            (inputs["batch_ptr"].shape[0] - 1,), dtype=torch.float64, device=device
        ).index_add(0, inputs["batch_idx"].long(), row_energy.to(torch.float64))
        return {"energy": energy[:, None]}

    monkeypatch.setattr(model, "forward", evaluate)
    monkeypatch.setattr(runners, "create_compiled_runner", lambda calculation, **_: calculation)
    seed = _matrix_batch(device)
    seed["charge"] = torch.zeros(1, device=device)
    seed["spin"] = torch.zeros(1, device=device)
    cell = torch.eye(3, device=device).unsqueeze(0) * 2.0
    lattice = {
        **seed,
        "cell": cell,
        "neighbor_matrix_shifts": torch.tensor(
            [[[-1, 0, 0]], [[1, 0, 0]]], dtype=torch.int32, device=device
        ),
    }
    cartesian = {
        **{name: value for name, value in lattice.items() if name != "cell"},
        "neighbor_matrix_shifts": lattice["neighbor_matrix_shifts"].to(torch.float32) @ cell[0],
    }

    lattice_seeded = model.make_predictor(lattice, PotentialRequest(("energy",)))
    cartesian_seeded = model.make_predictor(cartesian, PotentialRequest(("energy",)))
    for first, second in (
        (lattice_seeded(lattice), lattice_seeded(cartesian)),
        (cartesian_seeded(cartesian), cartesian_seeded(lattice)),
    ):
        torch.testing.assert_close(first["energy"], second["energy"], rtol=0, atol=0)


@pytest.mark.parametrize("device_name", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
@pytest.mark.parametrize("validate_inputs", (False, True))
@pytest.mark.parametrize("invalid_cell", ("missing", "empty"))
def test_stress_predictor_rejects_missing_or_empty_cell_on_every_call(
    validate_inputs: bool,
    device_name: str,
    invalid_cell: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device(device_name)
    model = AIMNet2Model(_config(), device=device, validate_inputs=validate_inputs).eval()

    def unused_runner(*_args: object, **_kwargs: object) -> object:
        pytest.fail("invalid stress geometry reached the compiled runner")

    monkeypatch.setattr(runners, "create_compiled_runner", lambda *_args, **_kwargs: unused_runner)
    batch = _matrix_batch(device)
    batch.update(
        charge=torch.zeros(1, device=device),
        spin=torch.zeros(1, device=device),
        cell=torch.eye(3, device=device).unsqueeze(0),
        neighbor_matrix_shifts=torch.zeros((2, 1, 3), dtype=torch.int32, device=device),
    )
    predictor = model.make_predictor(batch, PotentialRequest(("stress",)))
    invalid_batch = dict(batch)
    if invalid_cell == "missing":
        invalid_batch.pop("cell")
    else:
        invalid_batch["cell"] = torch.empty((0, 3, 3), device=device)

    with pytest.raises(ValueError, match="cell|shifts"):
        predictor(invalid_batch)


@pytest.mark.parametrize("variant", ("aimnet2", "aimnet2-nse"))
def test_config_uses_atomic_numbers(variant: str) -> None:
    config = _config(variant=variant)

    assert config.atomic_numbers == (1, 8)
    assert config.variant == variant
    with pytest.raises(ValidationError):
        AIMNet2Config(atomic_numbers=(1, 8), elements=(1, 8))


def test_spec_documents_contiguous_matrix_batch_groups() -> None:
    model = AIMNet2Model(_config(), device="cpu")

    assert any(
        "batch_idx" in assumption
        and "contiguous system groups" in assumption
        and "batch_ptr" in assumption
        for assumption in model.spec.representation.assumptions
    )


@pytest.mark.parametrize("atomic_number", (-8, 16))
def test_enabled_value_diagnostics_reject_atomic_numbers_outside_table(
    atomic_number: int,
) -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("disabled value diagnostics extracted a tensor scalar")
            return func(*args, **(kwargs or {}))

    model = AIMNet2Model(_config(variant="aimnet2"), device="cpu", validate_inputs=True).eval()
    batch = _matrix_batch(torch.device("cpu"))
    batch["atomic_numbers"][0] = atomic_number
    batch["charge"] = torch.zeros(1)
    inputs, _geometry = matrix_geometry(batch)

    with RejectScalarExtraction():
        model.validate_prepared_inputs(inputs, check_values=False)
    with pytest.raises(ValueError, match="atomic_numbers must lie within"):
        model(inputs)


@pytest.mark.cuda
@pytest.mark.parametrize("compile_derivatives", (False, True))
def test_prepared_model_and_predictor_accept_the_canonical_matrix_batch(
    compile_derivatives: bool,
) -> None:
    model = AIMNet2Model(_config(), validate_inputs=True).cuda().eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 8, 1], dtype=torch.int32, device="cuda"),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device="cuda"
        ),
        "neighbor_matrix": torch.tensor([[1, 2], [0, 3], [0, 3]], dtype=torch.int32, device="cuda"),
        "neighbor_matrix_shifts": torch.zeros((3, 2, 3), dtype=torch.int32, device="cuda"),
        "num_neighbors": torch.tensor([2, 1, 1], dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(3, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
        "charge": torch.zeros(1, device="cuda"),
        "spin": torch.zeros(1, device="cuda"),
        "cell": torch.eye(3, device="cuda").unsqueeze(0) * 8,
    }
    inputs, _geometry = matrix_geometry(batch, validate_inputs=True)
    raw = model(inputs)
    atomic_energy = raw["atomic_energies"]
    local_energy = raw["energy"]
    charges = raw["charges"]
    spin_charges = raw["spin_charges"]
    assert atomic_energy.shape == charges.shape == spin_charges.shape == (3,)
    assert local_energy.shape == (1, 1)
    assert atomic_energy.dtype == local_energy.dtype == torch.float64
    assert charges.dtype == spin_charges.dtype == batch["positions"].dtype

    outputs = model.make_predictor(
        batch,
        PotentialRequest(("spin_charges", "charges", "energy", "forces", "stress")),
        compile_derivatives=compile_derivatives,
    )(batch)
    assert list(outputs) == ["charges", "energy", "forces", "spin_charges", "stress"]
    assert outputs["energy"].shape == (1, 1)
    assert outputs["forces"].shape == (3, 3)
    assert outputs["stress"].shape == (1, 3, 3)
    assert outputs["charges"].shape == outputs["spin_charges"].shape == (3,)
    assert outputs["energy"].dtype == torch.float64
    assert (
        outputs["forces"].dtype
        == outputs["stress"].dtype
        == outputs["charges"].dtype
        == outputs["spin_charges"].dtype
        == batch["positions"].dtype
    )


@pytest.mark.cuda
def test_matrix_core_requires_prepared_grouping_and_rejects_inconsistent_counts() -> None:
    model = AIMNet2Model(_config(), validate_inputs=True).cuda().eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32, device="cuda"),
        "positions": torch.zeros((2, 3), device="cuda"),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32, device="cuda"),
        "neighbor_matrix_shifts": torch.zeros((2, 1, 3), dtype=torch.int32, device="cuda"),
        "num_neighbors": torch.ones(2, dtype=torch.int32, device="cuda"),
        "cell": torch.eye(3, device="cuda").unsqueeze(0),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        "charge": torch.zeros(1, device="cuda"),
        "spin": torch.zeros(1, device="cuda"),
    }
    inputs, _geometry = matrix_geometry(batch, validate_inputs=True)
    with pytest.raises(ValueError, match="missing required keys.*batch_idx"):
        model.validate_prepared_inputs(
            {key: value for key, value in inputs.items() if key != "batch_idx"},
            check_values=True,
        )
    with pytest.raises(ValueError, match="num_neighbors"):
        model.validate_prepared_inputs(
            {**inputs, "num_neighbors": torch.tensor([2, 1], dtype=torch.int32, device="cuda")},
            check_values=True,
        )


@pytest.mark.cuda
def test_base_aimnet2_returns_zero_spin_charges_and_accepts_cartesian_matrix_shifts() -> None:
    model = AIMNet2Model(_config(variant="aimnet2"), validate_inputs=True).cuda().eval()
    batch = {
        "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32, device="cuda"),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device="cuda"),
        "neighbor_matrix": torch.tensor([[1], [0]], dtype=torch.int32, device="cuda"),
        "neighbor_matrix_shifts": torch.zeros((2, 1, 3), device="cuda"),
        "num_neighbors": torch.ones(2, dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        "charge": torch.zeros(1, device="cuda"),
        "spin": torch.zeros(1, device="cuda"),
    }
    inputs, _geometry = matrix_geometry(batch, validate_inputs=True)
    outputs = model(inputs)
    atomic_energy = outputs["atomic_energies"]
    local_energy = outputs["energy"]
    charges = outputs["charges"]
    spin_charges = outputs["spin_charges"]
    assert atomic_energy.shape == charges.shape == spin_charges.shape == (2,)
    assert torch.equal(spin_charges, torch.zeros_like(charges))
    assert local_energy.shape == (1, 1)
    outputs = model.make_predictor(batch, PotentialRequest(("energy", "forces")))(batch)
    assert outputs["energy"].shape == (1, 1)
    assert outputs["forces"].shape == (2, 3)
    with pytest.raises(ValueError, match="stress"):
        model.make_predictor(batch, PotentialRequest(("stress",)))


@pytest.mark.parametrize(
    ("field", "shape", "dtype", "variant"),
    (
        ("charge", (1,), torch.float64, "aimnet2-nse"),
        ("charge", (1,), torch.int32, "aimnet2-nse"),
        ("charge", (1, 1), torch.float32, "aimnet2-nse"),
        ("spin", (1,), torch.float64, "aimnet2-nse"),
        ("spin", (1,), torch.int32, "aimnet2-nse"),
        ("spin", (1, 1), torch.float32, "aimnet2-nse"),
        ("spin", (1,), torch.float64, "aimnet2"),
    ),
)
def test_core_requires_native_conditioning_without_runner_preparation(
    field: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    variant: str,
) -> None:
    model = AIMNet2Model(_config(variant=variant), device="cpu")
    batch = {
        **_matrix_batch(torch.device("cpu")),
        "charge": torch.zeros(1),
        "spin": torch.zeros(1),
    }
    batch[field] = torch.zeros(shape, dtype=dtype)
    inputs, _geometry = matrix_geometry(batch)

    with pytest.raises(ValueError, match=f"{field} must"):
        model.validate_prepared_inputs(inputs)


def test_cpu_value_diagnostics_accept_native_int32_index_fields() -> None:
    model = AIMNet2Model(_config(), device="cpu", validate_inputs=True).eval()
    batch = _matrix_batch(torch.device("cpu"))
    batch.update(charge=torch.zeros(1), spin=torch.zeros(1))
    inputs, _geometry = matrix_geometry(batch, validate_inputs=True)

    model.validate_prepared_inputs(inputs, check_values=True)


def test_nse_single_large_graph_charge_correction_matches_double_precision() -> None:
    charges = torch.tensor(
        [[-0.73, 0.13], [0.28, -0.02], [0.28, -0.09]], dtype=torch.float32
    ).repeat(20_000, 1)
    flexibility = torch.tensor([[0.8, 1.1], [0.45, 0.7], [0.62, 0.83]], dtype=torch.float32).repeat(
        20_000, 1
    )
    targets = torch.tensor([[0.375, -0.5]], dtype=torch.float32)
    indices = torch.zeros(charges.shape[0], dtype=torch.int32)
    actual = nse(targets, charges, flexibility, indices)

    values = charges.double()
    squared = flexibility.double().square()
    residual = targets.double() - values.sum(dim=0)
    expected = values + squared * residual / (squared.sum(dim=0) + 1e-6)
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=2e-7)
    torch.testing.assert_close(actual.double().sum(dim=0), expected.sum(dim=0), rtol=0, atol=6e-3)


def test_nse_single_large_graph_gradients_match_double_precision() -> None:
    charges = (
        torch.tensor(
            [[-0.73, 0.13], [0.28, -0.02], [0.28, -0.09], [0.32, -0.11]], dtype=torch.float32
        )
        .repeat(15_000, 1)
        .requires_grad_()
    )
    flexibility = (
        torch.tensor([[0.8, 1.1], [0.45, 0.7], [0.62, 0.83], [0.12, 0.92]], dtype=torch.float32)
        .repeat(15_000, 1)
        .requires_grad_()
    )
    targets = torch.tensor([[0.375, -0.5]], dtype=torch.float32, requires_grad=True)
    indices = torch.zeros(charges.shape[0], dtype=torch.int32)
    actual = nse(targets, charges, flexibility, indices)
    cotangent = torch.tensor(
        [[0.2, -0.7], [0.36, 0.26], [0.06, -0.04], [0.01, 0.63]], dtype=torch.float32
    ).repeat(15_000, 1)

    values = charges.double()
    squared = flexibility.double().square()
    residual = targets.double() - values.sum(dim=0, keepdim=True)
    expected = values + squared * residual / (squared.sum(dim=0, keepdim=True) + 1e-6)
    actual_gradients = torch.autograd.grad(actual, (targets, charges, flexibility), cotangent)
    expected_gradients = torch.autograd.grad(
        expected, (targets, charges, flexibility), cotangent.double()
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(
            actual_gradient.double(), expected_gradient.double(), rtol=0, atol=1e-6
        )


@pytest.mark.parametrize(
    ("groups", "dtype"),
    ((1, torch.float32), (1, torch.float64), (3, torch.float32)),
)
def test_nse_charge_correction_preserves_indexed_graphs_and_input_adjoints(
    groups: int, dtype: torch.dtype
) -> None:
    indices = torch.tensor([0, groups - 1, 0, groups - 1], dtype=torch.int32)
    charges = torch.tensor(
        [[0.1, 0.4], [-0.3, -0.25], [0.05, 0.3], [0.2, 0.8]], dtype=dtype, requires_grad=True
    )
    flexibility = torch.tensor(
        [[0.0, 0.3], [0.0, 0.5], [0.0, -0.1], [0.0, 0.95]], dtype=dtype, requires_grad=True
    )
    targets = torch.linspace(-0.5, 0.5, groups * 2, dtype=dtype).reshape(groups, 2).requires_grad_()
    epsilon = 0.125
    actual = nse(targets, charges, flexibility, indices, epsilon=epsilon)

    membership = (torch.arange(groups)[:, None] == indices).to(torch.float64)
    values, squared = charges.double(), flexibility.double().square()
    total_flexibility = membership.T @ (membership @ squared)
    residual = membership.T @ (targets.double() - membership @ values)
    expected = (values + squared * residual / (total_flexibility + epsilon)).to(dtype)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[:, 0], charges[:, 0], rtol=0, atol=0)

    inputs = (targets, charges, flexibility)
    cotangent = torch.linspace(0.1, 0.8, charges.numel(), dtype=dtype).reshape_as(charges)
    actual_grad = torch.autograd.grad(actual, inputs, cotangent, create_graph=True)
    expected_grad = torch.autograd.grad(expected, inputs, cotangent, create_graph=True)
    torch.testing.assert_close(actual_grad, expected_grad)
    actual_mixed = torch.autograd.grad(actual_grad[1].square().sum(), flexibility)
    expected_mixed = torch.autograd.grad(expected_grad[1].square().sum(), flexibility)
    torch.testing.assert_close(actual_mixed, expected_mixed)


@pytest.mark.cuda
def test_aimnet2_base_ignores_optional_spin_and_nse_requires_it() -> None:
    base = AIMNet2Model(_config(variant="aimnet2"), device="cuda").eval()
    batch = {**_matrix_batch(torch.device("cuda")), "charge": torch.zeros(1, device="cuda")}
    with_spin, _geometry = matrix_geometry(
        {**batch, "spin": torch.tensor([4.0], device="cuda")}, validate_inputs=True
    )
    without_spin, _geometry = matrix_geometry(batch, validate_inputs=True)
    with_spin_outputs = base(with_spin)
    without_spin_outputs = base(without_spin)
    for name in with_spin_outputs:
        torch.testing.assert_close(with_spin_outputs[name], without_spin_outputs[name])

    nse = AIMNet2Model(_config(), device="cuda", validate_inputs=True)
    with pytest.raises(ValueError, match="missing required keys.*spin"):
        nse(without_spin)
