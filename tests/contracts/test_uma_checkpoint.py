# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native UMA checkpoint schema and representation round trips."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nvalchemi_models.models._checkpoint import (
    canonical_model_inventory,
    read_native_checkpoint,
    restore_canonical_state,
    write_native_checkpoint,
)
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.models.uma.checkpoint import UMAConstruction
from nvalchemi_models.models.uma.config import UMAMergeConditioning
from tests._support.native_checkpoints import native_state, read_native_file, rewrite_native_file


def _config() -> UMAConfig:
    return UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=0,
        mmax=0,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4, 4),
        task_names=("task-a",),
        conditioning_slots=("conditioning-a",),
        public_to_conditioning=(0,),
        readout_slots=("readout-a",),
        public_to_readout=(0,),
        energy_scale=(1.25,),
        system_energy_offset=(0.0,),
        self_atomic_energies=((0.0,) * 10,),
    )


def _assert_state_equal(left: torch.nn.Module, right: torch.nn.Module) -> None:
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert left_state.keys() == right_state.keys()
    for name in left_state:
        assert left_state[name].dtype == right_state[name].dtype
        torch.testing.assert_close(left_state[name], right_state[name], rtol=0.0, atol=0.0)


def _replace_source_provenance(checkpoint: Path, provenance: dict[str, object]) -> None:
    """Replace the descriptive provenance mapping in a native test checkpoint."""
    rewrite_native_file(
        checkpoint, lambda envelope, _tensors: envelope.__setitem__("provenance", provenance)
    )


def _replace_inventory_dtype(checkpoint: Path) -> None:
    """Change one declared tensor dtype while preserving the safetensors payload."""

    def update(envelope, _tensors) -> None:
        name = next(iter(envelope["tensor_inventory"]))
        dtype = envelope["tensor_inventory"][name]["dtype"]
        envelope["tensor_inventory"][name]["dtype"] = "float64" if dtype != "float64" else "float32"

    rewrite_native_file(checkpoint, update)


def _source_provenance(checkpoint: Path) -> dict[str, object]:
    envelope, _ = read_native_file(checkpoint)
    return envelope["provenance"]


def _checkpoint_metadata(checkpoint: Path) -> dict[str, object]:
    envelope, _ = read_native_file(checkpoint)
    return envelope


@pytest.mark.parametrize(("lmax", "mmax"), ((0, 0), (4, 2)))
def test_unmerged_checkpoint_roundtrip_preserves_spectral_state(tmp_path, lmax, mmax) -> None:
    model = UMAModel(_config().model_copy(update={"lmax": lmax, "mmax": mmax}), device="cpu")
    empty_weights = [value for value in model.state_dict().values() if value.numel() == 0]
    assert bool(empty_weights) == (lmax == 0)

    path = tmp_path / "uma-unmerged.safetensors"
    model.save_checkpoint(str(path))
    metadata = _checkpoint_metadata(path)
    restored = UMAModel.from_checkpoint(path, device="cpu")
    tensor_names = set(read_native_checkpoint(path)[1])

    assert metadata["model_type"] == "uma"
    assert metadata["construction_version"] == 1
    assert metadata["construction"]["representation"] == "unmerged"
    assert metadata["construction"]["merge_conditioning"] is None
    assert metadata["construction"]["config"]["lmax"] == lmax
    assert not restored.is_merged
    _assert_state_equal(model, restored)
    assert tensor_names == set(restored.state_dict())
    assert set(metadata["tensor_inventory"]) == tensor_names
    named_parameters = dict(model.named_parameters())
    for name, value in model.state_dict().items():
        inventory = metadata["tensor_inventory"][name]
        assert inventory["shape"] == list(value.shape)
        assert inventory["dtype"] == str(value.dtype).removeprefix("torch.")
        if name in named_parameters:
            assert inventory["kind"] == "parameter"
            assert inventory["requires_grad"] is named_parameters[name].requires_grad
        else:
            assert inventory["kind"] == "buffer"
            assert "requires_grad" not in inventory
        assert torch.isfinite(value).all()


def test_checkpoint_save_rejects_unsupported_cast_and_preserves_calibration_precision(
    tmp_path: Path,
) -> None:
    config = _config().model_copy(update={"system_energy_offset": (0.25,)})
    model = UMAModel(config, device="cpu")
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    parameter_values = {name: value.detach().clone() for name, value in parameters.items()}
    buffer_values = {name: value.detach().clone() for name, value in buffers.items()}
    for parameter in parameters.values():
        parameter.grad = torch.ones_like(parameter)

    with pytest.raises(ValueError, match="float32 neural state"):
        model.to(dtype=torch.float64)

    assert model.energy_head.scale.dtype == torch.float32
    assert model.energy_head.reference is not None
    assert model.energy_head.reference.dtype == torch.float64
    assert model.energy_head.graph_offset is not None
    assert model.energy_head.graph_offset.dtype == torch.float64

    for name, parameter in model.named_parameters():
        assert parameter is parameters[name]
        assert parameter.dtype == torch.float32
        torch.testing.assert_close(parameter, parameter_values[name], rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, torch.ones_like(parameter), rtol=0, atol=0)
    for name, buffer in model.named_buffers():
        assert buffer is buffers[name]
        assert buffer.dtype == buffer_values[name].dtype
        torch.testing.assert_close(buffer, buffer_values[name], rtol=0, atol=0)

    path = tmp_path / "supported-uma.safetensors"
    model.save_checkpoint(path)
    metadata = _checkpoint_metadata(path)
    assert metadata["construction"]["config"] == config.model_dump(mode="json")


def test_checkpoint_load_rejects_forged_tensor_inventory(tmp_path: Path) -> None:
    path = tmp_path / "uma-forged-inventory.safetensors"
    UMAModel(_config(), device="cpu").save_checkpoint(path)
    _replace_inventory_dtype(path)

    with pytest.raises(ValueError, match="dtype mismatch"):
        UMAModel.from_checkpoint(path, device="cpu")


@pytest.mark.parametrize("freeze_mode", ["all", "partial"])
def test_unmerged_checkpoint_roundtrip_preserves_parameter_trainability(
    tmp_path, freeze_mode: str
) -> None:
    model = UMAModel(_config(), device="cpu")
    named_parameters = tuple(model.named_parameters())
    if freeze_mode == "all":
        model.requires_grad_(False)
    else:
        named_parameters[0][1].requires_grad_(False)

    path = tmp_path / f"uma-unmerged-{freeze_mode}.safetensors"
    model.save_checkpoint(str(path))
    metadata = _checkpoint_metadata(path)
    restored = UMAModel.from_checkpoint(path, device="cpu")

    expected_trainability = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    actual_trainability = {
        name: parameter.requires_grad for name, parameter in restored.named_parameters()
    }
    assert actual_trainability == expected_trainability
    assert {
        name: metadata["tensor_inventory"][name]["requires_grad"] for name in expected_trainability
    } == expected_trainability
    _assert_state_equal(model, restored)


@pytest.mark.parametrize(("lmax", "mmax"), ((0, 0), (4, 2)))
def test_merged_checkpoint_roundtrip_builds_dense_state_directly(tmp_path, lmax, mmax) -> None:
    config = _config().model_copy(update={"lmax": lmax, "mmax": mmax})
    model = UMAModel(config, device="cpu").merge_mole(
        atomic_numbers=torch.tensor([1, 1, 8], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    conditioning = model.merge_conditioning
    assert conditioning is not None
    path = tmp_path / "uma-merged.safetensors"
    model.save_checkpoint(str(path))
    metadata = _checkpoint_metadata(path)
    restored = UMAModel.from_checkpoint(path, device="cpu")

    assert metadata["construction"]["representation"] == "merged"
    assert conditioning is not None
    assert metadata["construction"]["merge_conditioning"] == conditioning.model_dump(mode="json")
    assert metadata["construction"]["merge_conditioning"] == {
        "atomic_numbers": [1, 8],
        "counts": [2, 1],
        "charge": 0,
        "spin_multiplicity": 1,
        "task_index": 0,
    }
    parameters = dict(model.named_parameters())
    assert set(metadata["tensor_inventory"]) == set(model.state_dict())
    for name, value in model.state_dict().items():
        assert metadata["tensor_inventory"][name]["shape"] == list(value.shape)
        assert metadata["tensor_inventory"][name]["dtype"] == str(value.dtype).removeprefix(
            "torch."
        )
        entry = metadata["tensor_inventory"][name]
        if name in parameters:
            assert entry["kind"] == "parameter"
            assert entry["requires_grad"] is parameters[name].requires_grad
        else:
            assert entry["kind"] == "buffer"
            assert "requires_grad" not in entry
    assert restored.is_merged
    assert restored.training is False
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    assert restored.backbone.routing_mlp is None
    assert restored.backbone.composition_embedding is None
    _assert_state_equal(model, restored)


def test_merged_checkpoint_rejects_trainable_inventory_before_mutation(tmp_path) -> None:
    config = _config()
    source = UMAModel(config, device="cpu").merge_mole(
        atomic_numbers=torch.tensor([1, 1, 8], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    path = tmp_path / "uma-merged-frozen.safetensors"
    source.save_checkpoint(path)
    envelope, tensors = read_native_checkpoint(path)

    target = UMAModel(config, device="cpu").merge_mole(
        atomic_numbers=torch.tensor([1, 1, 8], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    parameters = dict(target.named_parameters())
    name = next(iter(parameters))
    inventory = envelope.tensor_inventory
    inventory[name]["requires_grad"] = True
    state_before = {key: value.detach().clone() for key, value in target.state_dict().items()}
    trainability_before = {key: value.requires_grad for key, value in parameters.items()}

    with pytest.raises(ValueError, match="checkpoint trainability violates model representation"):
        restore_canonical_state(target, tensors, inventory)

    assert {key: value.requires_grad for key, value in parameters.items()} == trainability_before
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, state_before[key], rtol=0, atol=0)


def test_merge_preserves_unknown_source_provenance_through_public_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    provenance = {
        "future_extension": {
            "nested": ["preserve", 23, {"enabled": True}],
            "nullable": None,
        }
    }
    source = UMAModel(_config(), device="cpu")
    source_path = tmp_path / "uma-source.safetensors"
    source.save_checkpoint(source_path)
    _replace_source_provenance(source_path, provenance)

    loaded = UMAModel.from_checkpoint(source_path, device="cpu")
    merged = loaded.merge_mole(
        atomic_numbers=torch.tensor([1, 1, 8], dtype=torch.int32),
        charge=torch.tensor(0, dtype=torch.int32),
        spin=torch.tensor(0, dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    merged_path = tmp_path / "uma-merged-provenance.safetensors"
    merged.save_checkpoint(merged_path)
    assert _source_provenance(merged_path) == provenance

    reloaded = UMAModel.from_checkpoint(merged_path, device="cpu")
    resaved_path = tmp_path / "uma-merged-provenance-resaved.safetensors"
    reloaded.save_checkpoint(resaved_path)
    assert _source_provenance(resaved_path) == provenance


@pytest.mark.parametrize(
    "changes",
    [
        {"representation": "merged"},
        {
            "representation": "unmerged",
            "merge_conditioning": {
                "atomic_numbers": (1,),
                "counts": (1,),
                "charge": 0,
                "spin_multiplicity": 1,
                "task_index": 0,
            },
        },
        {"unrecognized": "metadata"},
    ],
)
def test_checkpoint_metadata_rejects_invalid_representation_and_extra_fields(changes) -> None:
    construction = {"config": _config().model_dump(mode="python")}
    construction.update(changes)
    with pytest.raises(ValueError):
        UMAConstruction.model_validate(construction)


def test_merge_conditioning_bounds_match_model_and_checkpoint_metadata() -> None:
    config = _config()
    source = UMAModel(config, device="cpu")
    conditioning = UMAMergeConditioning(
        atomic_numbers=(1,),
        counts=(1,),
        charge=config.charge_max + 1,
        spin_multiplicity=1,
        task_index=0,
    )

    with pytest.raises(ValueError, match="merge conditioning charge is outside"):
        source.merge_mole(
            atomic_numbers=torch.tensor([1], dtype=torch.int32),
            charge=torch.tensor(config.charge_max + 1, dtype=torch.int32),
            spin=torch.tensor(0, dtype=torch.int32),
            task_index=torch.tensor(0, dtype=torch.int32),
        )

    construction = source.export_construction().model_dump(mode="python")
    construction["representation"] = "merged"
    construction["merge_conditioning"] = conditioning.model_dump(mode="python")
    with pytest.raises(ValueError, match="merge conditioning charge is outside"):
        UMAConstruction.model_validate(construction)


def test_checkpoint_saver_rejects_payload_inventory_mismatch(tmp_path) -> None:
    model = UMAModel(_config(), device="cpu")
    inventory = canonical_model_inventory(model)
    tensors = native_state(model)
    tensors.pop(next(iter(tensors)))
    with pytest.raises(ValueError, match="tensor inventory mismatch"):
        write_native_checkpoint(
            tmp_path / "invalid.safetensors",
            model_type="uma",
            construction_version=1,
            construction=model.export_construction().model_dump(mode="json"),
            tensors=tensors,
            inventory=inventory,
        )


def test_prepared_validation_checks_model_precision_before_execution() -> None:
    model = UMAModel(_config(), device="cpu")
    model.backbone.distance_expansion.centers = model.backbone.distance_expansion.centers.to(
        dtype=torch.float64
    )
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    parameter_ids = {name: id(value) for name, value in parameters.items()}
    buffer_ids = {name: id(value) for name, value in buffers.items()}
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    inputs = {
        "atomic_numbers": torch.tensor([1], dtype=torch.int32),
        "batch_idx": torch.tensor([0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 1], dtype=torch.int32),
        "edge_index": torch.empty((2, 0), dtype=torch.int32),
        "task_index": torch.tensor(0, dtype=torch.int32),
        "edge_vectors": torch.empty((0, 3), dtype=torch.float32),
    }

    with pytest.raises(TypeError, match="UMA neural buffers require float32"):
        model.validate_prepared_inputs(inputs, check_values=True)

    assert {name: id(value) for name, value in model.named_parameters()} == parameter_ids
    assert {name: id(value) for name, value in model.named_buffers()} == buffer_ids
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_merge_conditioning_requires_sorted_elements_and_positive_counts() -> None:
    with pytest.raises(ValueError, match="sorted and unique"):
        UMAMergeConditioning(
            atomic_numbers=(8, 1),
            counts=(1, 2),
            charge=0,
            spin_multiplicity=1,
            task_index=0,
        )
    with pytest.raises(ValueError, match="positive"):
        UMAMergeConditioning(
            atomic_numbers=(1,),
            counts=(0,),
            charge=0,
            spin_multiplicity=1,
            task_index=0,
        )
