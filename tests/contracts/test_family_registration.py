# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public registration and common checkpoint contracts for external families."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, get_type_hints
from uuid import uuid4

import pytest
import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

import nvalchemi_models.registry as registry
from nvalchemi_models import load_model, save_model
from nvalchemi_models.models import _checkpoint as checkpoint_module
from nvalchemi_models.models._checkpoint import (
    canonical_model_inventory,
    read_native_checkpoint,
    restore_canonical_state,
    write_native_checkpoint,
)
from nvalchemi_models.models.protocols import NativeModel
from nvalchemi_models.registry import register_model_type
from tests._support.installed_family import write_external_family_package


class _RegistrationConstruction(BaseModel):
    """Small schema shared by registration-contract fixtures."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    scale: float = 1.0


def _load_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Import a uniquely named test extension from outside the source package."""
    token = uuid4().hex
    module_name = f"external_family_{token}"
    model_type = f"test_extensions.external_{token}"
    write_external_family_package(
        tmp_path,
        module_name=module_name,
        model_type=model_type,
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    return importlib.import_module(module_name), model_type


def _rewrite_native_checkpoint(
    path: Path,
    update,
) -> None:
    """Rewrite the native JSON envelope and payload for a negative contract case."""
    header_key = "nvalchemi_models.native"
    with safe_open(path, framework="pt", device="cpu") as saved:
        metadata = dict(saved.metadata() or {})
        tensors = {name: saved.get_tensor(name).contiguous() for name in saved.keys()}
    envelope = json.loads(metadata[header_key])
    update(envelope, tensors)
    metadata[header_key] = json.dumps(envelope, sort_keys=True, separators=(",", ":"))
    save_file(tensors, path, metadata=metadata)


def test_external_registration_roundtrip_preserves_aliases_and_trainability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, model_type = _load_extension(tmp_path, monkeypatch)
    register_model_type(
        model_type,
        model_class=extension.ExternalModel,
        construction_type=extension.Construction,
        construction_version=1,
    )
    model = extension.ExternalModel(extension.Construction(scale=2.0), device="cpu")
    assert model.scale is model.scale_alias
    assert model.offset is model.offset_alias
    model.scale.requires_grad_(False)
    with torch.no_grad():
        model.scale.fill_(3.25)
        model.scratch.fill_(9.0)
    model.train()

    checkpoint = tmp_path / "external.safetensors"
    save_model(model, checkpoint, provenance={"source": "test fixture"})
    restored = load_model(checkpoint, device="cpu")

    assert type(restored) is extension.ExternalModel
    assert restored.training is False
    assert restored.scale is restored.scale_alias
    assert restored.offset is restored.offset_alias
    assert restored.scale.requires_grad is False
    assert "scratch" not in restored.state_dict()
    torch.testing.assert_close(restored.scratch, torch.tensor([4.0]))
    assert restored._source_provenance == {"source": "test fixture"}
    torch.testing.assert_close(restored.scale, torch.tensor([3.25]))

    inputs = {
        "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 2], dtype=torch.int32),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        "edge_vectors": torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 2.0]]),
    }
    torch.testing.assert_close(
        restored(inputs)["energy"],
        model.eval()(inputs)["energy"],
    )


def test_registration_is_idempotent_namespaced_and_conflict_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, model_type = _load_extension(tmp_path, monkeypatch)
    kwargs = {
        "model_class": extension.ExternalModel,
        "construction_type": extension.Construction,
        "construction_version": 1,
    }
    register_model_type(model_type, **kwargs)
    register_model_type(model_type, **kwargs)

    class DifferentConstruction(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

    class DifferentModel(extension.ExternalModel):
        """Valid alternate class used to isolate the duplicate-ID policy."""

    with pytest.raises(ValueError, match="conflicting registration"):
        register_model_type(
            model_type,
            model_class=DifferentModel,
            construction_type=DifferentConstruction,
            construction_version=1,
        )
    with pytest.raises(ValueError, match="conflicting registration"):
        register_model_type(
            model_type,
            construction_type=DifferentConstruction,
            construction_version=1,
        )(DifferentModel)
    with pytest.raises(ValueError, match="must be namespaced"):
        register_model_type(
            "unqualified",
            model_class=extension.ExternalModel,
            construction_type=extension.Construction,
            construction_version=1,
        )
    with pytest.raises(ValueError, match="reserved for its built-in model"):
        register_model_type(
            "mace",
            model_class=extension.ExternalModel,
            construction_type=extension.Construction,
            construction_version=1,
        )


def test_registration_rejects_reusing_a_concrete_model_type_without_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, model_type = _load_extension(tmp_path, monkeypatch)
    kwargs = {
        "model_class": extension.ExternalModel,
        "construction_type": extension.Construction,
        "construction_version": 1,
    }
    register_model_type(model_type, **kwargs)
    before = dict(registry._REGISTRY)

    with pytest.raises(ValueError, match="already registered"):
        register_model_type(f"{model_type}.duplicate", **kwargs)

    assert registry._REGISTRY == before
    checkpoint = tmp_path / "unique-family.safetensors"
    save_model(extension.ExternalModel(extension.Construction(), device="cpu"), checkpoint)
    envelope, _tensors = read_native_checkpoint(checkpoint)
    assert envelope.model_type == model_type


def test_registration_uses_native_model_class_annotation() -> None:
    assert get_type_hints(register_model_type)["model_class"] == type[NativeModel[Any]] | None


@pytest.mark.parametrize("decorator_form", (False, True), ids=("explicit", "decorator"))
@pytest.mark.parametrize(
    ("construction_type", "construction_version", "message"),
    (
        (type("MutableConstruction", (BaseModel,), {}), 1, "frozen and forbid extra fields"),
        (
            type(
                "ExtraAllowedConstruction",
                (BaseModel,),
                {"model_config": ConfigDict(frozen=True, extra="allow")},
            ),
            1,
            "frozen and forbid extra fields",
        ),
        (_RegistrationConstruction, True, "positive integer"),
        (_RegistrationConstruction, 0, "positive integer"),
        (_RegistrationConstruction, -1, "positive integer"),
    ),
    ids=(
        "mutable-schema",
        "extra-allowed-schema",
        "boolean-version",
        "zero-version",
        "negative-version",
    ),
)
def test_registration_forms_validate_construction_schema_and_version_equally(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    construction_type: type[BaseModel],
    construction_version: int,
    message: str,
    decorator_form: bool,
) -> None:
    extension, _registered_type = _load_extension(tmp_path, monkeypatch)
    model_type = f"test_extensions.invalid_{uuid4().hex}"

    with pytest.raises(ValueError, match=message):
        if decorator_form:
            decorator = register_model_type(
                model_type,
                construction_type=construction_type,
                construction_version=construction_version,
            )
            decorator(extension.ExternalModel)
        else:
            register_model_type(
                model_type,
                model_class=extension.ExternalModel,
                construction_type=construction_type,
                construction_version=construction_version,
            )


@pytest.mark.parametrize("decorator_form", (False, True), ids=("explicit", "decorator"))
def test_registration_requires_both_construction_methods(decorator_form: bool) -> None:
    class MissingExport(nn.Module):
        @classmethod
        def from_construction(cls, construction, *, device=None, validate_inputs=False):
            del construction, device, validate_inputs
            return cls()

    class MissingReconstruction(nn.Module):
        def export_construction(self):
            return _RegistrationConstruction()

    for index, model_class in enumerate((MissingExport, MissingReconstruction)):
        model_type = f"test_extensions.incomplete_{uuid4().hex}_{index}"
        with pytest.raises(ValueError, match="export_construction and from_construction"):
            if decorator_form:
                register_model_type(
                    model_type,
                    construction_type=_RegistrationConstruction,
                    construction_version=1,
                )(model_class)
            else:
                register_model_type(
                    model_type,
                    model_class=model_class,
                    construction_type=_RegistrationConstruction,
                    construction_version=1,
                )


def test_decorator_registration_is_lazy_and_spec_less_models_roundtrip(tmp_path: Path) -> None:
    class CheckpointOnlyModel(nn.Module):
        construction_count = 0

        def __init__(self, construction, *, device="cpu"):
            super().__init__()
            type(self).construction_count += 1
            self.construction = construction
            self.weight = nn.Parameter(torch.tensor([construction.scale], device=device))

        def export_construction(self):
            return self.construction

        @classmethod
        def from_construction(cls, construction, *, device=None, validate_inputs=False):
            del validate_inputs
            return cls(construction, device="cpu" if device is None else device)

    model_type = f"test_extensions.checkpoint_only_{uuid4().hex}"
    decorated = register_model_type(
        model_type,
        construction_type=_RegistrationConstruction,
        construction_version=1,
    )(CheckpointOnlyModel)

    assert decorated is CheckpointOnlyModel
    assert CheckpointOnlyModel.construction_count == 0

    model = CheckpointOnlyModel(_RegistrationConstruction(scale=2.5))
    checkpoint = tmp_path / "checkpoint-only.safetensors"
    save_model(model, checkpoint)
    restored = load_model(checkpoint, device="cpu")

    assert type(restored) is CheckpointOnlyModel
    assert not hasattr(restored, "spec")
    torch.testing.assert_close(restored.weight, model.weight)


def test_loader_does_not_import_an_unknown_model_type_from_checkpoint_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, _family_id = _load_extension(tmp_path, monkeypatch)
    checkpoint = tmp_path / "unknown.safetensors"
    model = extension.ExternalModel(extension.Construction(), device="cpu")
    save_model(model, checkpoint)

    def change_model_type(envelope, _tensors) -> None:
        envelope["model_type"] = "not_installed.unknown_model"

    _rewrite_native_checkpoint(checkpoint, change_model_type)
    with pytest.raises(ValueError, match="import its installed extension"):
        load_model(checkpoint, device="cpu")


def test_loader_checks_construction_version_before_calling_extension_constructor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, _family_id = _load_extension(tmp_path, monkeypatch)
    checkpoint = tmp_path / "unsupported-version.safetensors"
    save_model(extension.ExternalModel(extension.Construction(), device="cpu"), checkpoint)

    def change_version(envelope, _tensors) -> None:
        envelope["construction_version"] = 2

    _rewrite_native_checkpoint(checkpoint, change_version)

    def unexpected_construction(*_args, **_kwargs):
        raise AssertionError("unsupported version reached model construction")

    monkeypatch.setattr(extension.ExternalModel, "from_construction", unexpected_construction)
    with pytest.raises(ValueError, match="unsupported .* construction version"):
        load_model(checkpoint, device="cpu")


def test_loader_rejects_boolean_tensor_dimensions_in_checkpoint_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, _family_id = _load_extension(tmp_path, monkeypatch)
    checkpoint = tmp_path / "boolean-dimension.safetensors"
    save_model(extension.ExternalModel(extension.Construction(), device="cpu"), checkpoint)

    def corrupt(envelope, _tensors) -> None:
        envelope["tensor_inventory"]["scale"]["shape"] = [True]

    _rewrite_native_checkpoint(checkpoint, corrupt)
    with pytest.raises(ValueError, match="tensor inventory shape must be an integer sequence"):
        load_model(checkpoint, device="cpu")


@pytest.mark.parametrize(
    ("corruption", "message"),
    (
        ("alias_value", "checkpoint alias values disagree"),
        ("alias_trainability", "checkpoint alias trainability disagrees"),
        ("alias_kind", "canonical tensor kind or shape mismatch"),
    ),
)
def test_external_loader_rejects_inconsistent_canonical_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
    message: str,
) -> None:
    extension, _family_id = _load_extension(tmp_path, monkeypatch)
    checkpoint = tmp_path / f"alias-{corruption}.safetensors"
    save_model(extension.ExternalModel(extension.Construction(), device="cpu"), checkpoint)

    def corrupt(envelope, tensors) -> None:
        if corruption == "alias_value":
            tensors["scale_alias"] = tensors["scale_alias"] + 1.0
        elif corruption == "alias_trainability":
            envelope["tensor_inventory"]["scale_alias"]["requires_grad"] = False
        else:
            alias_inventory = envelope["tensor_inventory"]["scale_alias"]
            alias_inventory["kind"] = "buffer"
            alias_inventory.pop("requires_grad")

    _rewrite_native_checkpoint(checkpoint, corrupt)
    with pytest.raises(ValueError, match=message):
        load_model(checkpoint, device="cpu")


def test_common_checkpoint_codec_accepts_an_empty_canonical_inventory(tmp_path: Path) -> None:
    checkpoint = tmp_path / "stateless.safetensors"
    write_native_checkpoint(
        checkpoint,
        model_type="test_extensions.stateless",
        construction_version=1,
        construction={},
        tensors={},
        inventory={},
    )
    envelope, tensors = read_native_checkpoint(checkpoint)
    assert envelope.model_type == "test_extensions.stateless"
    assert envelope.tensor_inventory == {}
    assert tensors == {}


def test_common_checkpoint_writer_copies_strided_and_aliased_cpu_payloads(
    tmp_path: Path,
) -> None:
    shared = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    tensors = {
        "contiguous": torch.tensor([10.0, 11.0]),
        "transposed": shared.mT,
        "offset": shared.reshape(-1)[2:8],
        "alias_a": shared[1],
        "alias_b": shared[1].view(2, 2),
    }
    expected = {name: tensor.clone() for name, tensor in tensors.items()}
    assert not tensors["transposed"].is_contiguous()
    assert tensors["offset"].storage_offset() != 0
    assert tensors["alias_a"].data_ptr() == tensors["alias_b"].data_ptr()
    trainability = {"contiguous": True, "transposed": False, "alias_a": True, "alias_b": False}
    inventory = {
        name: {
            "shape": tuple(tensor.shape),
            "dtype": "float32",
            "kind": "parameter" if name in trainability else "buffer",
            **({"requires_grad": trainability[name]} if name in trainability else {}),
        }
        for name, tensor in tensors.items()
    }

    checkpoint = tmp_path / "strided.safetensors"
    write_native_checkpoint(
        checkpoint,
        model_type="test_extensions.strided",
        construction_version=1,
        construction={"layout": "views"},
        tensors=tensors,
        inventory=inventory,
        provenance={"source": "test fixture"},
    )
    shared.add_(100)
    tensors["contiguous"].add_(100)

    envelope, payload = read_native_checkpoint(checkpoint)
    assert envelope.tensor_inventory == inventory
    assert envelope.provenance == {"source": "test fixture"}
    for name, value in payload.items():
        torch.testing.assert_close(value, expected[name])
        assert value.is_contiguous() and value.storage_offset() == 0
    storage_pointers = {value.data_ptr() for value in payload.values()}
    assert len(storage_pointers) == len(payload)


@pytest.mark.cuda
def test_common_checkpoint_writer_copies_cuda_views_to_independent_cpu_payloads(
    tmp_path: Path,
) -> None:
    shared = torch.arange(12, dtype=torch.float32, device="cuda").reshape(3, 4)
    tensors = {
        "contiguous": shared,
        "transposed": shared.mT,
        "offset": shared.reshape(-1)[2:8],
    }
    expected = {name: tensor.to(device="cpu", copy=True) for name, tensor in tensors.items()}
    inventory = {
        name: {"shape": tuple(tensor.shape), "dtype": "float32", "kind": "buffer"}
        for name, tensor in tensors.items()
    }

    checkpoint = tmp_path / "cuda-views.safetensors"
    write_native_checkpoint(
        checkpoint,
        model_type="test_extensions.cuda_views",
        construction_version=1,
        construction={},
        tensors=tensors,
        inventory=inventory,
    )
    shared.add_(100)

    _envelope, payload = read_native_checkpoint(checkpoint)
    for name, value in payload.items():
        torch.testing.assert_close(value, expected[name])
        assert value.device.type == "cpu"
        assert value.is_contiguous() and value.storage_offset() == 0
    storage_pointers = {value.data_ptr() for value in payload.values()}
    assert len(storage_pointers) == len(payload)


def test_checkpoint_write_preserves_original_error_if_temp_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "existing.safetensors"
    original_contents = b"existing checkpoint"
    checkpoint.write_bytes(original_contents)

    def fail_save(*_args, **_kwargs) -> None:
        raise RuntimeError("original save failure")

    def fail_unlink(_path) -> None:
        raise PermissionError("temporary cleanup failure")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_module, "save_file", fail_save)
        patch.setattr(checkpoint_module.os, "unlink", fail_unlink)
        with pytest.raises(RuntimeError, match="original save failure"):
            write_native_checkpoint(
                checkpoint,
                model_type="test_extensions.stateless",
                construction_version=1,
                construction={},
                tensors={},
                inventory={},
            )

    assert checkpoint.read_bytes() == original_contents
    temporary_files = list(tmp_path.glob(f".{checkpoint.name}.*.tmp"))
    assert len(temporary_files) == 1
    temporary_files[0].unlink()


def test_canonical_restore_rejects_shared_payload_storage_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension, _family_id = _load_extension(tmp_path, monkeypatch)
    model = extension.ExternalModel(extension.Construction(), device="cpu")
    inventory = canonical_model_inventory(model)
    shared = model.state_dict(keep_vars=True)
    original = model.scale.detach().clone()

    with pytest.raises(ValueError, match="shared storage tensors"):
        restore_canonical_state(model, shared, inventory)
    torch.testing.assert_close(model.scale, original)


class _AliasedConstruction(BaseModel):
    """Construction exercising object, strided-storage and frozen-mask contracts."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    width: int = 2
    scale: float = Field(default=1.0, gt=0)
    layout: str = "overlap"
    frozen: bool = False


class _AliasedModel(nn.Module):
    """Small native fixture whose views are established solely by construction."""

    def __init__(self, construction: _AliasedConstruction, *, device="cpu") -> None:
        super().__init__()
        self.construction = construction
        self.independent = nn.Parameter(torch.rand(construction.width, device=device))
        backing = torch.arange(construction.width**2 + 1, dtype=torch.float32, device=device)
        backing *= construction.scale
        self.weight = nn.Parameter(
            backing[:-1].reshape(construction.width, construction.width),
            requires_grad=not construction.frozen,
        )
        self.tied = self.weight
        self.same_view = nn.Parameter(self.weight.detach())
        self.partial = nn.Parameter(backing[1 : 1 + construction.width], requires_grad=False)
        self.register_buffer("transposed", self.weight.detach().T)
        self.register_buffer("stepped", backing[1::2])
        if construction.layout == "internal":
            self.register_buffer("expanded", backing[:1].expand(3))
            self.register_buffer("standalone_expanded", torch.ones(1, device=device).expand(3))
        if construction.layout == "reinterpret":
            self.register_buffer("bits", backing.view(torch.int32))
        if construction.layout == "logical":
            self.register_buffer("negative", backing._neg_view())
            complex_backing = torch.complex(backing, backing + 1)
            self.register_buffer("complex", complex_backing)
            self.register_buffer("conjugate", complex_backing.conj())

    def export_construction(self) -> _AliasedConstruction:
        """Return the current semantic construction record."""
        return self.construction

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        """Construct canonical state on the explicitly requested device."""
        del validate_inputs
        return cls(construction, device="cpu" if device is None else device)


@pytest.fixture
def aliased_family() -> type[_AliasedModel]:
    """Register a fresh concrete fixture type without affecting other tests."""
    model_type = type(f"AliasedModel_{uuid4().hex}", (_AliasedModel,), {})
    register_model_type(
        f"test_extensions.aliases_{uuid4().hex}",
        model_class=model_type,
        construction_type=_AliasedConstruction,
        construction_version=1,
    )
    return model_type


@pytest.mark.parametrize("assign", (False, True))
@pytest.mark.parametrize("layout", ("overlap", "internal", "reinterpret", "logical"))
def test_storage_views_roundtrip_without_collapsing_parameter_objects(
    tmp_path: Path, aliased_family: type[_AliasedModel], assign: bool, layout: str
) -> None:
    model = aliased_family(_AliasedConstruction(layout=layout))
    with torch.no_grad():
        model.weight.add_(10)
    model.independent.requires_grad_(False)
    checkpoint = tmp_path / "views.safetensors"
    save_model(model, checkpoint)
    restored = load_model(checkpoint, device="meta" if assign else "cpu")

    assert restored.weight is restored.tied
    assert restored.weight is not restored.same_view
    assert restored.partial.requires_grad is False
    assert restored.independent.requires_grad is False
    assert restored.same_view.requires_grad is True
    source = model.state_dict(keep_vars=True)
    actual = restored.state_dict(keep_vars=True)
    for name in source:
        torch.testing.assert_close(actual[name], source[name], rtol=0, atol=0)
        assert actual[name].stride() == source[name].stride()
        assert actual[name].storage_offset() == source[name].storage_offset()
        assert actual[name].is_conj() == source[name].is_conj()
        assert actual[name].is_neg() == source[name].is_neg()
        for other in source:
            assert (
                actual[name].untyped_storage()._cdata == actual[other].untyped_storage()._cdata
            ) == (source[name].untyped_storage()._cdata == source[other].untyped_storage()._cdata)
    if layout == "internal":
        assert restored.standalone_expanded.stride() == (0,)
    (restored.weight.sum() + restored.tied.sum() + 3 * restored.same_view.sum()).backward()
    torch.testing.assert_close(restored.weight.grad, torch.full_like(restored.weight, 2))
    torch.testing.assert_close(restored.same_view.grad, torch.full_like(restored.same_view, 3))
    assert restored.partial.grad is None


@pytest.mark.parametrize("assign", (False, True))
@pytest.mark.parametrize("layout", ("overlap", "internal", "reinterpret", "logical"))
def test_conflicting_storage_views_are_rejected_before_any_model_mutation(
    aliased_family: type[_AliasedModel], layout: str, assign: bool
) -> None:
    model = aliased_family(_AliasedConstruction(layout=layout))
    state = model.state_dict(keep_vars=True)
    original = {name: value.detach().clone() for name, value in state.items()}
    inventory = canonical_model_inventory(model)
    tensors = {name: value.clone() for name, value in original.items()}
    tensors["independent"].fill_(123)
    if layout == "overlap":
        tensors["transposed"][1, 0] += 1
    elif layout == "internal":
        tensors["standalone_expanded"][1] += 1
    elif layout == "reinterpret":
        tensors["bits"][0] += 1
    else:
        tensors["conjugate"][0] += 1j
    inventory["independent"]["requires_grad"] = False

    with pytest.raises(ValueError, match="checkpoint storage alias values disagree"):
        restore_canonical_state(model, tensors, inventory, assign=assign)
    assert model.independent.requires_grad is True
    for name, value in model.state_dict(keep_vars=True).items():
        assert value is state[name]
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "corruption",
    ("construction", "mandatory_freeze", "object_tie", "storage_view", "internal_view"),
)
def test_save_checks_live_representation_before_replacing_a_valid_destination(
    tmp_path: Path, aliased_family: type[_AliasedModel], corruption: str
) -> None:
    model = aliased_family(_AliasedConstruction(frozen=True, layout="internal"))
    checkpoint = tmp_path / "existing.safetensors"
    save_model(model, checkpoint)
    valid = checkpoint.read_bytes()
    if corruption == "construction":
        model.construction = _AliasedConstruction(width=3, frozen=True)
    elif corruption == "mandatory_freeze":
        model.weight.requires_grad_(True)
    elif corruption == "object_tie":
        model.tied = nn.Parameter(model.weight.detach(), requires_grad=False)
    elif corruption == "storage_view":
        model.same_view = nn.Parameter(model.same_view.detach().clone())
    else:
        model.standalone_expanded = torch.tensor([1.0, 2.0, 3.0])

    before_rng = torch.random.get_rng_state()
    with pytest.raises(ValueError):
        save_model(model, checkpoint)
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    assert checkpoint.read_bytes() == valid
    restored = load_model(checkpoint, device="cpu")
    assert restored.weight.shape == (2, 2)
    assert restored.weight.requires_grad is False


def test_save_validation_preserves_rng_and_allows_additional_freezing(
    tmp_path: Path, aliased_family: type[_AliasedModel]
) -> None:
    model = aliased_family(_AliasedConstruction())
    model.weight.requires_grad_(False)
    before_rng = torch.random.get_rng_state()
    checkpoint = tmp_path / "frozen.safetensors"
    save_model(model, checkpoint)
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    restored = load_model(checkpoint, device="cpu")
    assert restored.weight.requires_grad is False
    assert restored.same_view.requires_grad is True


def test_stateless_save_uses_the_family_default_and_preserves_rng(tmp_path: Path) -> None:
    """No tensor device implies the registered constructor's existing default."""

    class StatelessModel(nn.Module):
        def export_construction(self):
            return _AliasedConstruction()

        @classmethod
        def from_construction(cls, construction, *, device=None, validate_inputs=False):
            del construction, validate_inputs
            assert device is None
            torch.rand(1)
            return cls()

    register_model_type(
        f"test_extensions.stateless_{uuid4().hex}",
        model_class=StatelessModel,
        construction_type=_AliasedConstruction,
        construction_version=1,
    )
    before_rng = torch.random.get_rng_state()
    checkpoint = tmp_path / "stateless.safetensors"
    save_model(StatelessModel(), checkpoint)
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    assert isinstance(load_model(checkpoint), StatelessModel)


def test_save_revalidates_bypassed_frozen_construction_before_replacement(
    tmp_path: Path, aliased_family: type[_AliasedModel]
) -> None:
    """A frozen record can still contain invalid values via unchecked copying."""
    model = aliased_family(_AliasedConstruction())
    checkpoint = tmp_path / "validated.safetensors"
    save_model(model, checkpoint)
    original = checkpoint.read_bytes()
    model.construction = model.construction.model_copy(update={"scale": -1.0})

    with pytest.raises(ValueError, match="greater than 0"):
        save_model(model, checkpoint)
    assert checkpoint.read_bytes() == original
    restored = load_model(checkpoint, device="cpu")
    assert restored.export_construction().scale == 1.0
    torch.testing.assert_close(restored.weight, model.weight)


@pytest.mark.parametrize("assign", (False, True))
def test_parameter_buffer_object_ties_roundtrip_when_buffer_is_encountered_first(
    tmp_path: Path, assign: bool
) -> None:
    """Mixed registration kinds retain their construction-established Parameter."""

    class MixedAliasModel(nn.Module):
        def __init__(self, construction, *, device="cpu"):
            super().__init__()
            self.construction = construction
            self.block = nn.Module()
            self.block.weight = nn.Parameter(torch.ones(construction.width, device=device))
            self.block.weight_alias = self.block.weight
            self.register_buffer("buffer_alias", self.block.weight)

        def export_construction(self):
            return self.construction

        @classmethod
        def from_construction(cls, construction, *, device=None, validate_inputs=False):
            del validate_inputs
            return cls(construction, device="cpu" if device is None else device)

    register_model_type(
        f"test_extensions.mixed_aliases_{uuid4().hex}",
        model_class=MixedAliasModel,
        construction_type=_AliasedConstruction,
        construction_version=1,
    )
    model = MixedAliasModel(_AliasedConstruction())
    assert next(iter(model.state_dict())) == "buffer_alias"
    model.block.weight.requires_grad_(False)
    with torch.no_grad():
        model.block.weight.add_(3)
    checkpoint = tmp_path / "mixed-aliases.safetensors"
    save_model(model, checkpoint)
    restored = load_model(checkpoint, device="meta" if assign else "cpu")

    assert restored.buffer_alias is restored.block.weight is restored.block.weight_alias
    assert isinstance(restored.buffer_alias, nn.Parameter)
    assert restored.buffer_alias.requires_grad is False
    assert "buffer_alias" in dict(restored.named_buffers())
    assert "block.weight" in dict(restored.named_parameters())
    torch.testing.assert_close(restored.buffer_alias, model.buffer_alias)
