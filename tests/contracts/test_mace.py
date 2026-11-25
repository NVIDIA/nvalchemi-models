# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public MACE-MPA-0 configuration and runtime contracts."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from nvalchemi_models import runners as shared_runners
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models._checkpoint import (
    canonical_model_inventory,
    restore_canonical_state,
    validate_canonical_inventory,
    write_native_checkpoint,
)
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from nvalchemi_models.models.mace.checkpoint import MACEConstruction
from nvalchemi_models.potentials import PotentialRequest
from tests._support.native_checkpoints import native_state, read_native_file

_MACE_EXCLUDED_STATE = (".f.m.graphs.",)


def _mace_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return MACE's canonical persistent tensors, excluding cuEquivariance caches."""
    return native_state(model, excluded_name_markers=_MACE_EXCLUDED_STATE)


def _mace_inventory(model: torch.nn.Module) -> dict[str, dict[str, object]]:
    """Describe MACE's serialized parameters and persistent buffers."""
    return canonical_model_inventory(model, excluded_name_markers=_MACE_EXCLUDED_STATE)


def test_mpa_config_accepts_atomic_numbers_and_rejects_unknown_fields() -> None:
    config = MACEConfig(atomic_numbers=(1, 6), hidden_irreps="4x0e + 4x1o")

    assert config.atomic_numbers == (1, 6)
    assert "dtype" not in MACEConfig.model_fields
    with pytest.raises(ValidationError):
        MACEConfig(atomic_numbers=(1, 6), unknown=True)


def test_mace_config_serializes_the_public_configuration_vocabulary() -> None:
    serialized = MACEConstruction(config=MACEConfig(atomic_numbers=(1, 6))).model_dump(mode="json")[
        "config"
    ]

    assert {
        "self_atomic_energies",
        "atomic_energy_bias",
        "num_radial_basis",
        "radial_mlp_hidden_channels",
    }.issubset(serialized)
    assert not {
        "atomic_energies",
        "energy_shift",
        "num_bessel",
        "radial_mlp",
    }.intersection(serialized)


@pytest.mark.parametrize(
    "obsolete_field",
    ("atomic_energies", "energy_shift", "num_bessel", "radial_mlp"),
)
def test_mace_config_rejects_obsolete_configuration_names(obsolete_field: str) -> None:
    with pytest.raises(ValidationError):
        MACEConfig.model_validate({"atomic_numbers": (1,), obsolete_field: 1})


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_mace_config_rejects_removed_dtype_field(dtype: str) -> None:
    with pytest.raises(ValidationError):
        MACEConfig(atomic_numbers=(1,), dtype=dtype)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_mace_conversion_recipe_rejects_dtype_option(dtype: str) -> None:
    from tools.conversion import mace as conversion
    from tools.converter import ExportBundle

    with pytest.raises(ValueError, match="MACE recipe does not support options"):
        conversion.map_export(ExportBundle(tensors={}, metadata={}), {"dtype": dtype})


class _MACECheckpointModel(nn.Module):
    """Model-shaped CPU fixture for the public serialization operations."""

    def __init__(self, config: MACEConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Linear(2, 1)
        self.register_buffer("offset", torch.tensor([0.25]))
        self._source_provenance = {"source": "public-checkpoint-test", "revision": 3}


def test_mace_native_envelope_roundtrip_cpu_state_and_provenance(tmp_path) -> None:
    config = MACEConfig(atomic_numbers=(1,), hidden_irreps="4x0e + 4x1o")
    model = _MACECheckpointModel(config)
    model.projection.bias.requires_grad_(False)
    with torch.no_grad():
        model.projection.weight.copy_(torch.tensor([[1.25, -2.5]]))
        model.projection.bias.fill_(0.75)
        model.offset.fill_(1.5)

    state = _mace_state(model)
    inventory = _mace_inventory(model)
    path = tmp_path / "mace-public-checkpoint.safetensors"
    write_native_checkpoint(
        path,
        model_type="test.mace",
        construction_version=1,
        construction={"config": config.model_dump(mode="json")},
        tensors=state,
        inventory=inventory,
        provenance=model._source_provenance,
    )
    envelope, loaded_state = read_native_file(path)

    assert envelope["model_type"] == "test.mace"
    assert envelope["construction"]["config"] == config.model_dump(mode="json")
    assert envelope["provenance"] == model._source_provenance
    assert set(state) == set(inventory)
    assert inventory["projection.bias"]["requires_grad"] is False
    assert inventory["projection.weight"]["requires_grad"] is True

    validate_canonical_inventory(inventory, state)
    with pytest.raises(ValueError, match="tensor inventory mismatch"):
        validate_canonical_inventory(inventory, {**state, "unexpected": torch.ones(1)})

    restored = _MACECheckpointModel(config)
    restore_canonical_state(restored, loaded_state, inventory)
    assert restored.projection.bias.requires_grad is False
    assert restored.projection.weight.requires_grad is True
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], expected)


def test_mace_double_neural_checkpoint_is_rejected_before_state_load(tmp_path) -> None:
    model = _MACECheckpointModel(MACEConfig(atomic_numbers=(1,)))
    construction = model.config.model_dump(mode="json")
    inventory = canonical_model_inventory(model)
    state = native_state(model)
    assert "dtype" not in construction
    double_state = {}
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
        model_type="test.mace",
        construction_version=1,
        construction={"config": construction},
        tensors=double_state,
        inventory=inventory,
    )
    _envelope, loaded_state = read_native_file(path)

    target = _MACECheckpointModel(MACEConfig(atomic_numbers=(1,)))
    target_before = {name: value.detach().clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="canonical tensor dtype mismatch"):
        restore_canonical_state(target, loaded_state, inventory)
    for name, value in target.state_dict().items():
        assert value.dtype == target_before[name].dtype == torch.float32
        torch.testing.assert_close(value, target_before[name], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_mace_metadata_rejects_removed_config_dtype(dtype: str) -> None:
    construction = {"config": MACEConfig(atomic_numbers=(1,)).model_dump(mode="json")}
    assert "dtype" not in construction["config"]
    construction["config"]["dtype"] = dtype

    with pytest.raises(ValidationError):
        MACEConstruction.model_validate(construction)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "conversion",
    ("double", "half", "bfloat16", "to_double", "type_float", "integer_only", "bool_only"),
)
def test_mace_rejects_precision_changes_before_mutating_state(conversion: str) -> None:
    model = MACEModel(
        MACEConfig(
            atomic_numbers=(1,),
            self_atomic_energies=(1.0 + 2.0**-40,),
            hidden_irreps="4x0e + 4x1o",
            num_interactions=1,
            correlation=2,
            radial_mlp_hidden_channels=(8,),
        ),
        device="cuda",
    )
    model.register_buffer("precision_bool", torch.tensor([True], device="cuda"))
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    parameters = dict(model.named_parameters())
    gradients = {name: parameter.grad for name, parameter in parameters.items()}
    state = {name: value.clone() for name, value in model.state_dict().items()}
    buffers = dict(model.named_buffers())
    buffer_values = {name: value.clone() for name, value in buffers.items()}
    transforms = {
        "double": lambda: model.double(),
        "half": lambda: model.half(),
        "bfloat16": lambda: model.bfloat16(),
        "to_double": lambda: model.to(dtype=torch.float64),
        "type_float": lambda: model.type(torch.float32),
        "integer_only": lambda: model._apply(
            lambda tensor: tensor.to(torch.int64) if tensor.dtype == torch.int32 else tensor
        ),
        "bool_only": lambda: model._apply(
            lambda tensor: tensor.to(torch.int32) if tensor.dtype == torch.bool else tensor
        ),
    }

    with pytest.raises(ValueError, match="float32 neural state.*unchanged integer/bool"):
        transforms[conversion]()

    assert model.model_dtype == torch.float32
    for name, parameter in model.named_parameters():
        assert parameter is parameters[name]
        assert parameter.grad is gradients[name]
        assert torch.equal(parameter.grad, torch.ones_like(parameter))
    for name, buffer in model.named_buffers():
        assert buffer is buffers[name]
        expected = buffer_values[name]
        assert buffer.dtype == expected.dtype and buffer.device == expected.device
        assert torch.equal(buffer, expected)
    for name, actual in model.state_dict().items():
        expected = state[name]
        assert actual.dtype == expected.dtype and actual.device == expected.device
        assert torch.equal(actual, expected)


@pytest.mark.cuda
def test_mace_supported_moves_preserve_precision_identity_and_checkpoint(tmp_path) -> None:
    model = MACEModel(
        MACEConfig(
            atomic_numbers=(1,),
            self_atomic_energies=(1.0 + 2.0**-40,),
            hidden_irreps="4x0e + 4x1o",
            num_interactions=1,
            correlation=2,
            radial_mlp_hidden_channels=(8,),
        ),
        device="cuda",
    )
    model.energy_head.graph_offset = torch.tensor(
        [0.5 + 2.0**-40], dtype=torch.float64, device="cuda"
    )
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    parameters = dict(model.named_parameters())
    state = {name: value.cpu() for name, value in _mace_state(model).items()}
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]],
        device="cuda",
        dtype=torch.float64,
        requires_grad=True,
    )
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": positions,
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
    }
    prepared, _geometry = coo_geometry(batch, mode="positions")
    outputs = model(prepared)
    atomic_energy, total_energy = outputs["atomic_energies"], outputs["energy"]
    assert atomic_energy.dtype == total_energy.dtype == torch.float64
    assert atomic_energy.shape == (2,)
    assert total_energy.shape == (1, 1)
    geometry_gradient = torch.autograd.grad(total_energy.sum(), positions)[0]
    assert geometry_gradient.dtype == positions.dtype
    assert torch.isfinite(geometry_gradient).all()
    baseline = (atomic_energy.detach().clone(), total_energy.detach().clone())

    for move in (
        lambda: model.float(),
        lambda: model.to(dtype=torch.float32),
        lambda: model.cpu(),
        lambda: model.cuda(),
    ):
        assert move() is model
        for name, parameter in model.named_parameters():
            assert parameter is parameters[name]
            assert parameter.dtype == torch.float32
            assert torch.equal(parameter.grad, torch.ones_like(parameter))
        assert model.energy_head.reference.dtype == torch.float64
        assert model.energy_head.graph_offset.dtype == torch.float64
        for name, actual in _mace_state(model).items():
            expected = state[name]
            assert actual.dtype == expected.dtype
            assert torch.equal(actual.cpu(), expected)

    moved_outputs = model(prepared)
    for actual, expected in zip(
        (moved_outputs["atomic_energies"], moved_outputs["energy"]), baseline, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Graph offsets are an optional shared-head feature, not MACE configuration.
    model.energy_head.graph_offset = None
    without_graph_offset = model(prepared)
    checkpoint_outputs = tuple(
        without_graph_offset[name].detach().clone() for name in ("atomic_energies", "energy")
    )
    model.node_embedding.weight.requires_grad_(False)
    path = tmp_path / "float32-native.safetensors"
    model._source_provenance = {"source": "float32-move-test", "revision": 4}
    model.save_checkpoint(path)
    restored = MACEModel.from_checkpoint(path, device="cuda")
    assert restored.training is False
    assert all(not child.training for child in restored.modules())
    assert restored._source_provenance == model._source_provenance
    assert restored.model_dtype == torch.float32
    restored_outputs = restored(prepared)
    for actual, expected in zip(
        (restored_outputs["atomic_energies"], restored_outputs["energy"]),
        checkpoint_outputs,
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, actual in _mace_state(restored).items():
        expected = _mace_state(model)[name]
        assert torch.equal(actual, expected)
        assert actual.requires_grad == expected.requires_grad


@pytest.mark.cuda
def test_rejected_checkpoint_inventory_preserves_mace_values_and_trainability() -> None:
    config = MACEConfig(
        atomic_numbers=(1,),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )
    source = MACEModel(config, device="cuda")
    source.requires_grad_(False)
    tensors = _mace_state(source)
    inventory = {name: dict(entry) for name, entry in _mace_inventory(source).items()}
    parameter_name = next(name for name, _ in source.named_parameters())
    original_shape = inventory[parameter_name]["shape"]
    mismatched_shape = (original_shape[0] + 1, *original_shape[1:])
    inventory[parameter_name]["shape"] = mismatched_shape
    tensors[parameter_name] = torch.zeros(
        mismatched_shape, dtype=tensors[parameter_name].dtype, device="cuda"
    )

    target = MACEModel(config, device="cuda")
    next(target.parameters()).requires_grad_(False)
    trainability_before = {
        name: parameter.requires_grad for name, parameter in target.named_parameters()
    }
    state_before = {name: value.detach().clone() for name, value in target.state_dict().items()}

    with pytest.raises(ValueError, match="canonical tensor kind or shape mismatch"):
        restore_canonical_state(
            target, tensors, inventory, excluded_name_markers=_MACE_EXCLUDED_STATE
        )

    assert {
        name: parameter.requires_grad for name, parameter in target.named_parameters()
    } == trainability_before
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, state_before[name], rtol=0, atol=0)


@pytest.mark.cuda
def test_fully_frozen_mace_checkpoint_roundtrip_preserves_trainability(tmp_path) -> None:
    config = MACEConfig(
        atomic_numbers=(1,),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )
    model = MACEModel(config, device="cuda")
    model.requires_grad_(False)
    path = tmp_path / "fully-frozen-mace.safetensors"

    model.save_checkpoint(path)
    restored = MACEModel.from_checkpoint(path, device="cuda")

    assert all(not parameter.requires_grad for parameter in restored.parameters())
    for name, value in _mace_state(restored).items():
        expected = _mace_state(model)[name]
        assert value.requires_grad is False
        torch.testing.assert_close(value, expected)


@pytest.mark.cuda
def test_raw_model_and_predictor_use_the_canonical_graph_boundary() -> None:
    model = MACEModel(
        MACEConfig(
            atomic_numbers=(1, 6),
            hidden_irreps="4x0e + 4x1o",
            num_interactions=1,
            correlation=2,
            radial_mlp_hidden_channels=(8,),
        ),
        device="cuda",
    ).train()
    batch = {
        "atomic_numbers": torch.tensor([6, 1, 1], dtype=torch.int32, device="cuda"),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda"
        ),
        "edge_index": torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]], dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(3, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
    }

    prepared, _geometry = coo_geometry(batch, mode="positions")
    raw_outputs = model(prepared)
    node_energy, total_energy = raw_outputs["atomic_energies"], raw_outputs["energy"]
    assert tuple(raw_outputs) == ("energy", "atomic_energies")
    assert node_energy.shape == (3,)
    assert total_energy.shape == (1, 1)
    assert node_energy.dtype == total_energy.dtype == torch.float64
    torch.testing.assert_close(model(prepared)["atomic_energies"], node_energy)
    torch.testing.assert_close(model(prepared)["energy"], total_energy)
    total_energy.sum().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        model(**batch)

    outputs = model.eval().make_predictor(batch, PotentialRequest(("forces", "energy")))(batch)
    assert list(outputs) == ["energy", "forces"]
    assert outputs["energy"].shape == (1, 1)
    assert outputs["forces"].shape == (3, 3)
    assert outputs["energy"].dtype == torch.float64
    assert outputs["forces"].dtype == batch["positions"].dtype


@pytest.mark.cuda
def test_prepared_mace_core_accepts_transposed_coo_view_and_optional_distances() -> None:
    model = MACEModel(
        MACEConfig(
            atomic_numbers=(1,),
            hidden_irreps="4x0e + 4x1o",
            num_interactions=1,
            correlation=2,
            radial_mlp_hidden_channels=(8,),
        ),
        device="cuda",
        validate_inputs=True,
    ).eval()
    toolkit_neighbor_list = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda")
    edge_index = toolkit_neighbor_list.mT
    assert not edge_index.is_contiguous()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]], dtype=torch.float32, device="cuda"
        ),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
        "edge_index": edge_index,
    }
    inputs, _geometry = coo_geometry(batch, mode="positions")
    assert inputs["edge_index"].stride() == edge_index.stride()
    assert not inputs["edge_index"].is_contiguous()
    without_distances = model(inputs)

    with_distances_input = {
        **inputs,
        "edge_distances": torch.linalg.vector_norm(inputs["edge_vectors"], dim=-1),
    }
    with_distances = model(with_distances_input)
    assert tuple(without_distances) == ("energy", "atomic_energies")
    assert without_distances["energy"].shape == (1, 1)
    assert without_distances["atomic_energies"].shape == (2,)
    assert without_distances["energy"].dtype is torch.float64
    assert without_distances["atomic_energies"].dtype is torch.float64
    for name in without_distances:
        torch.testing.assert_close(with_distances[name], without_distances[name], rtol=0, atol=0)

    mismatched = dict(with_distances_input)
    mismatched["edge_distances"] = with_distances_input["edge_distances"] + 0.1
    with pytest.raises(ValueError, match="edge_distances must match edge_vectors norms"):
        model(mismatched)


@pytest.mark.cuda
def test_prepared_mace_core_requires_batch_metadata_and_rejects_raw_geometry() -> None:
    model = MACEModel(
        MACEConfig(atomic_numbers=(1,), hidden_irreps="4x0e + 4x1o"), device="cuda"
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": torch.zeros((2, 3), device="cuda"),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
    }
    prepared, _geometry = coo_geometry(batch, mode="positions")
    with pytest.raises(ValueError, match="missing required keys.*batch_idx"):
        model({key: value for key, value in prepared.items() if key != "batch_idx"})
    with pytest.raises(ValueError, match="undeclared keys.*positions"):
        model({**prepared, "positions": batch["positions"]})
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        model(**batch)


@pytest.mark.cuda
@pytest.mark.parametrize("validate_inputs", (False, True))
@pytest.mark.parametrize("factory", ("predictor", "training"))
def test_graph_factories_reject_geometry_changes_before_runner_execution(
    validate_inputs: bool,
    factory: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = MACEModel(
        MACEConfig(
            atomic_numbers=(1,),
            hidden_irreps="4x0e + 4x1o",
            num_interactions=1,
            correlation=2,
            radial_mlp_hidden_channels=(8,),
        ),
        device="cuda",
        validate_inputs=validate_inputs,
    ).eval()
    batch = {
        "atomic_numbers": torch.ones(2, dtype=torch.int32, device="cuda"),
        "positions": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device="cuda"),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device="cuda"),
        "edge_shifts": torch.zeros((2, 3), device="cuda"),
        "batch_idx": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
    }
    request = PotentialRequest(("energy",))

    monkeypatch.setattr(shared_runners, "create_compiled_runner", lambda model, **_kwargs: model)
    monkeypatch.setattr(
        shared_runners, "compile_calculation", lambda calculation, *_a, **_k: calculation
    )
    model_calls = 0
    original_forward = model.forward

    def tracked_forward(inputs, *, halo=None):
        nonlocal model_calls
        model_calls += 1
        return original_forward(inputs, halo=halo)

    monkeypatch.setattr(model, "forward", tracked_forward)
    factory_call = model.make_predictor if factory == "predictor" else model.make_training_runner
    runner = factory_call(batch, request)
    edge_index = batch["edge_index"].to(torch.long)
    independent_batch = {
        name: value for name, value in batch.items() if name not in {"positions", "edge_shifts"}
    }
    independent_batch["edge_vectors"] = (
        batch["positions"].index_select(0, edge_index[1])
        - batch["positions"].index_select(0, edge_index[0])
    ).to(torch.float32)

    with pytest.raises(ValueError, match="geometry mode must match"):
        runner(independent_batch)
    assert model_calls == 0
