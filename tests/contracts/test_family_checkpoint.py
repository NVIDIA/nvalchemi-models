# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public family checkpoint and construction contracts."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_type_hints

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nvalchemi_models import load_model, save_model
from nvalchemi_models.models import (
    AIMNet2Model,
    MACEModel,
    NativeModel,
    SevenNetModel,
)
from nvalchemi_models.models.uma import UMAModel
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.runners import make_predictor, make_training_runner
from tests._support.families import AIMNET2, FAMILY_CASES, MACE, SEVENNET, UMA
from tests._support.family import FamilyCase
from tests._support.family_test_data import family_batch


def _rewrite_checkpoint(
    checkpoint: Path,
    update: Callable[[dict[str, Any], dict[str, torch.Tensor]], None],
) -> None:
    """Rewrite the shared envelope while retaining the checkpoint payload."""
    key = "nvalchemi_models.native"
    with safe_open(str(checkpoint), framework="pt", device="cpu") as saved:
        metadata = dict(saved.metadata() or {})
        tensors = {name: saved.get_tensor(name).contiguous() for name in saved.keys()}
    envelope = json.loads(metadata[key])
    update(envelope, tensors)
    metadata[key] = json.dumps(envelope, sort_keys=True, separators=(",", ":"))
    save_file(tensors, str(checkpoint), metadata=metadata)


def _replace_checkpoint_source_provenance(
    checkpoint: Path,
    provenance: dict[str, object],
) -> None:
    """Replace descriptive provenance without changing canonical tensors."""

    def update(envelope: dict[str, Any], _tensors: dict[str, torch.Tensor]) -> None:
        envelope["provenance"] = provenance

    _rewrite_checkpoint(checkpoint, update)


@pytest.mark.parametrize("model_type", (AIMNet2Model, MACEModel, SevenNetModel, UMAModel))
@pytest.mark.parametrize("metadata", ({}, {"unrelated": "metadata"}))
def test_public_loader_rejects_missing_native_checkpoint_metadata(
    tmp_path: Path, model_type: type[NativeModel], metadata: dict[str, str]
) -> None:
    path = tmp_path / "malformed.safetensors"
    save_file({"not_a_native_checkpoint": torch.ones(1)}, str(path), metadata=metadata)

    with pytest.raises(
        ValueError,
        match=(
            "Missing 'nvalchemi_models\\.native' metadata\\.\\n"
            "Expected a native nvalchemi_models checkpoint\\.\\n"
            "For upstream checkpoints, see the conversion guide\\."
        ),
    ):
        model_type.from_checkpoint(path, device="cpu", validate_inputs=True)


@pytest.mark.parametrize(
    ("malformation", "message"),
    (
        (
            "schema_version",
            "unsupported native checkpoint envelope version",
        ),
        ("inventory_shape", "tensor inventory shape must be an integer sequence"),
        ("inventory_dtype", "tensor inventory dtype must be a non-empty string"),
        ("inventory_trainability", "tensor inventory requires_grad must be a boolean"),
        ("payload_shape", "shape mismatch for"),
        ("payload_dtype", "dtype mismatch for"),
        ("payload_nonfinite", "non-finite tensor"),
    ),
    ids=(
        "schema_version",
        "inventory_shape",
        "inventory_dtype",
        "inventory_trainability",
        "payload_shape",
        "payload_dtype",
        "payload_nonfinite",
    ),
)
def test_sevennet_public_loader_rejects_malformed_inventory_and_payload(
    tmp_path: Path,
    naive_sevennet_backend: None,
    malformation: str,
    message: str,
) -> None:
    model = SEVENNET.make_model(torch.device("cpu"))
    checkpoint = tmp_path / "malformed-sevennet.safetensors"
    model.save_checkpoint(checkpoint)

    def corrupt(envelope: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
        name = next(key for key, tensor in tensors.items() if tensor.is_floating_point())
        inventory = envelope["tensor_inventory"][name]
        if malformation == "schema_version":
            envelope["envelope_version"] = 999
        elif malformation == "inventory_shape":
            inventory["shape"] = None
        elif malformation == "inventory_dtype":
            inventory["dtype"] = ""
        elif malformation == "inventory_trainability":
            inventory["requires_grad"] = "false"
        elif malformation == "payload_shape":
            tensors[name] = tensors[name].unsqueeze(0)
        elif malformation == "payload_dtype":
            tensors[name] = tensors[name].to(torch.float64)
        elif malformation == "payload_nonfinite":
            corrupted = tensors[name].reshape(-1).clone()
            corrupted[0] = torch.nan
            tensors[name] = corrupted.reshape(tensors[name].shape)

    _rewrite_checkpoint(checkpoint, corrupt)

    with pytest.raises(ValueError, match=message):
        SevenNetModel.from_checkpoint(checkpoint, device="cpu")


def _exercise_native_lifecycle(
    model: NativeModel,
    batch: dict[str, torch.Tensor],
    request: PotentialRequest,
    save_path: str | Path,
    load_path: str | Path,
) -> tuple[
    Callable[[Any], PotentialOutputs],
    Callable[[Any], PotentialOutputs],
    NativeModel,
]:
    """Exercise the shared lifecycle through a typing-only NativeModel consumer."""
    config = model.config
    device = model.device
    assert next(model.parameters()).device == device
    assert model.to(device) is model

    predictor = make_predictor(model.eval(), batch, request, freeze_parameters=False)
    runner = make_training_runner(model.train(), batch, request)
    save_model(model, save_path)
    restored = load_model(load_path)
    assert model.config == config
    return predictor, runner, restored


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    ("family", "state_includes_buffers"),
    ((AIMNET2, True), (MACE, True), (SEVENNET, False), (UMA, True)),
    ids=("aimnet2", "mace", "sevennet", "uma"),
)
def test_all_families_save_updated_state_and_load_in_eval(
    family: FamilyCase, state_includes_buffers: bool, tmp_path: Path
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    model = family.make_model(device, validate_inputs=True)
    assert model.device == device
    frozen = next(parameter for parameter in model.parameters() if parameter.requires_grad)
    frozen.requires_grad_(False)
    with torch.no_grad():
        frozen.add_(0.125)
        model.energy_head.scale.add_(0.125)
    model.train()

    checkpoint = tmp_path / f"{family.name}.safetensors"
    batch = family_batch(family, device)
    predictor, runner, restored = _exercise_native_lifecycle(
        model,
        batch,
        PotentialRequest(("energy",)),
        str(checkpoint),
        checkpoint,
    )

    with safe_open(str(checkpoint), framework="pt", device="cpu") as saved:
        metadata = json.loads(saved.metadata()["nvalchemi_models.native"])
        saved_names = set(saved.keys())
        assert saved_names == set(metadata["tensor_inventory"])
        assert set(dict(model.named_parameters())) <= saved_names
        source_state = model.state_dict()
        if state_includes_buffers:
            assert saved_names == set(source_state)
        for name in saved_names:
            torch.testing.assert_close(saved.get_tensor(name), source_state[name].cpu())
    assert metadata["envelope_version"] == 1
    assert metadata["model_type"] == family.name
    assert metadata["construction_version"] == 1
    assert "config" in metadata["construction"]
    assert "tensor_inventory" in metadata
    assert metadata["provenance"] == {}

    model.eval()
    with pytest.raises(RuntimeError):
        runner(batch)
    with torch.no_grad():
        predictor_outputs = predictor(batch)
    assert list(predictor_outputs) == ["energy"]
    assert predictor_outputs["energy"].shape == (1, 1)
    assert restored.device == device
    assert restored.training is False
    assert restored.config == model.config
    source_state = model.state_dict()
    restored_state = restored.state_dict()
    assert restored_state.keys() == source_state.keys()
    for name, source in source_state.items():
        torch.testing.assert_close(restored_state[name], source)
    source_parameters = dict(model.named_parameters())
    restored_parameters = dict(restored.named_parameters())
    assert restored_parameters.keys() == source_parameters.keys()
    for name, source in source_parameters.items():
        assert restored_parameters[name].requires_grad == source.requires_grad

    unknown_provenance = {
        "future_extension": {
            "nested": ["retained", 17, {"active": True}],
            "nullable": None,
        }
    }
    _replace_checkpoint_source_provenance(checkpoint, unknown_provenance)
    provenance_restored = type(model).from_checkpoint(checkpoint)
    roundtrip = tmp_path / f"{family.name}-provenance-roundtrip.safetensors"
    provenance_restored.save_checkpoint(roundtrip)

    with safe_open(str(roundtrip), framework="pt", device="cpu") as saved:
        metadata = json.loads(saved.metadata()["nvalchemi_models.native"])
    assert metadata["provenance"] == unknown_provenance
    provenance_state = provenance_restored.state_dict()
    assert provenance_state.keys() == source_state.keys()
    torch.testing.assert_close(
        provenance_state["energy_head.scale"], source_state["energy_head.scale"], rtol=0.0, atol=0.0
    )
    for name, source in source_state.items():
        torch.testing.assert_close(provenance_state[name], source)
    provenance_parameters = dict(provenance_restored.named_parameters())
    assert provenance_parameters.keys() == source_parameters.keys()
    for name, source in source_parameters.items():
        assert provenance_parameters[name].requires_grad == source.requires_grad

    # The already-created predictor must read live parameters after an optimizer
    # update, then continue to read state after assign=True replaces them.
    trainable_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.SGD(trainable_parameters, lr=0.01)
    with torch.no_grad():
        before_step = predictor(batch)["energy"].detach().clone()
    optimizer.zero_grad(set_to_none=True)
    family.evaluate_energy(model, batch).sum().backward()
    gradient_signals = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and parameter.grad is not None
        and bool(torch.count_nonzero(parameter.grad))
    }
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
        for parameter in trainable_parameters
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        after_step = predictor(batch)["energy"].detach().clone()
    assert not torch.equal(after_step, before_step)

    parameter_name, gradient = max(
        gradient_signals.items(), key=lambda item: item[1].abs().max().item()
    )
    parameter_before_assign = dict(model.named_parameters())[parameter_name]
    assigned_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    flat_index = int(gradient.abs().reshape(-1).argmax().item())
    direction = gradient.reshape(-1)[flat_index].sign()
    assigned_state[parameter_name].reshape(-1)[flat_index] += 0.25 * direction
    model.load_state_dict(assigned_state, assign=True)
    assert dict(model.named_parameters())[parameter_name] is not parameter_before_assign
    with torch.no_grad():
        after_assign = predictor(batch)["energy"].detach().clone()
        raw_after_assign = family.evaluate_energy(model, batch).reshape_as(after_assign)
    assert not torch.equal(after_assign, after_step)
    torch.testing.assert_close(after_assign, raw_after_assign)


def test_public_constructor_and_loader_signatures_are_uniform() -> None:
    for model_type in (AIMNet2Model, MACEModel, SevenNetModel, UMAModel):
        constructor = inspect.signature(model_type).parameters
        assert constructor["config"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert constructor["device"].kind is inspect.Parameter.KEYWORD_ONLY
        assert constructor["device"].default is None
        assert constructor["validate_inputs"].kind is inspect.Parameter.KEYWORD_ONLY
        assert constructor["validate_inputs"].default is False

        loader = inspect.signature(model_type.from_checkpoint).parameters
        assert loader["path"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert loader["device"].kind is inspect.Parameter.KEYWORD_ONLY
        assert loader["device"].default is None
        assert loader["validate_inputs"].kind is inspect.Parameter.KEYWORD_ONLY
        assert loader["validate_inputs"].default is False
        assert get_type_hints(model_type.from_checkpoint)["path"] == str | Path

        forward = inspect.signature(model_type.forward).parameters
        assert forward["inputs"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert forward["halo"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize(
    "family",
    tuple(family for family in FAMILY_CASES if family.capabilities.supports_cpu_construction),
    ids=lambda family: family.name,
)
def test_cpu_supported_families_accept_explicit_cpu(family: FamilyCase) -> None:
    model = family.make_model(torch.device("cpu"))
    assert model.device == torch.device("cpu")


def test_sevennet_accepts_meta_device() -> None:
    model = SEVENNET.make_model(torch.device("meta"))
    assert model.device == torch.device("meta")


def test_sevennet_meta_checkpoint_load_assigns_cpu_payload_and_restores_flags(
    tmp_path: Path,
    naive_sevennet_backend: None,
) -> None:
    model = SEVENNET.make_model(torch.device("cpu"))
    parameters = tuple(model.parameters())
    frozen, trainable = parameters[:2]
    frozen.requires_grad_(False)
    with torch.no_grad():
        frozen.add_(0.125)
        trainable.add_(0.25)
    checkpoint = tmp_path / "sevennet-meta-load.safetensors"
    model.save_checkpoint(checkpoint)

    restored = SevenNetModel.from_checkpoint(checkpoint, device="meta")
    cpu_restored = SevenNetModel.from_checkpoint(checkpoint, device="cpu")

    assert restored.training is False
    assert restored.device == torch.device("cpu")
    assert all(parameter.device.type == "cpu" for _, parameter in restored.named_parameters())
    assert all(buffer.device.type == "cpu" for _, buffer in restored.named_buffers())
    source_state = model.state_dict()
    restored_state = restored.state_dict()
    assert restored_state.keys() == source_state.keys()
    assert all(value.device.type == "cpu" for value in restored_state.values())
    for name, source in source_state.items():
        torch.testing.assert_close(restored_state[name], source)
    source_parameters = dict(model.named_parameters())
    restored_parameters = dict(restored.named_parameters())
    assert restored_parameters.keys() == source_parameters.keys()
    for name, source in source_parameters.items():
        assert restored_parameters[name].requires_grad == source.requires_grad
    batch = family_batch(SEVENNET, torch.device("cpu"))
    with torch.no_grad():
        expected = SEVENNET.evaluate_outputs(model, batch)
        cpu_outputs = SEVENNET.evaluate_outputs(cpu_restored, batch)
        meta_outputs = SEVENNET.evaluate_outputs(restored, batch)
    assert cpu_outputs.keys() == meta_outputs.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(cpu_outputs[name], expected[name])
        torch.testing.assert_close(meta_outputs[name], expected[name])


@pytest.mark.parametrize("family", FAMILY_CASES, ids=lambda family: family.name)
def test_omitted_device_requires_cuda(family: FamilyCase, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="(?i)cuda"):
        family.model_factory(None, False)  # type: ignore[arg-type]


def test_mace_rejects_explicit_cpu() -> None:
    with pytest.raises(RuntimeError, match="(?i)cuda"):
        MACE.make_model(torch.device("cpu"))
