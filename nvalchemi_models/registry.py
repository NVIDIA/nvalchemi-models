# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit registry for native model reconstruction."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, overload

import torch
from pydantic import BaseModel
from torch import nn

from nvalchemi_models.models._checkpoint import (
    _state_alias_signature,
    _validate_model_inventory,
    canonical_model_inventory,
    read_native_checkpoint,
    restore_canonical_state,
    validate_canonical_inventory,
    write_native_checkpoint,
)
from nvalchemi_models.models.protocols import NativeModel

__all__ = ("register_model_type",)


@dataclass(frozen=True, slots=True)
class _ModelTypeRegistration:
    """Concrete model and versioned construction schema for one model type."""

    model_class: type[nn.Module]
    construction_type: type[BaseModel]
    construction_version: int
    excluded_name_markers: tuple[str, ...] = ()


_BUILTIN_MODEL_MODULES = {
    "aimnet2": "nvalchemi_models.models.aimnet2",
    "chi": "nvalchemi_models.models.chi",
    "mace": "nvalchemi_models.models.mace",
    "sevennet": "nvalchemi_models.models.sevennet",
    "uma": "nvalchemi_models.models.uma",
}
_BUILTIN_MODEL_CLASSES = {
    "aimnet2": "AIMNet2Model",
    "chi": "ChiModel",
    "mace": "MACEModel",
    "sevennet": "SevenNetModel",
    "uma": "UMAModel",
}
_BUILTIN_EXCLUDED_NAME_MARKERS = {
    "mace": (".f.m.graphs.",),
    "sevennet": (".f.m.graphs.",),
}
_REGISTRY: dict[str, _ModelTypeRegistration] = {}
_ModelClass = TypeVar("_ModelClass", bound=type[nn.Module])


def _validate_model_type_id(model_type: str) -> None:
    """Require non-empty dotted identifier segments suitable for stable IDs."""
    if not isinstance(model_type, str) or not model_type:
        raise ValueError("model_type must be a non-empty dotted identifier")
    segments = model_type.split(".")
    if any(not segment.isidentifier() for segment in segments):
        raise ValueError("model_type must contain non-empty identifier segments")


def _validate_registration(
    model_type: str,
    *,
    model_class: type[nn.Module],
    construction_type: type[BaseModel],
    construction_version: int,
) -> _ModelTypeRegistration:
    """Validate a registration without constructing a model instance."""
    _validate_model_type_id(model_type)
    if not isinstance(model_class, type) or not issubclass(model_class, nn.Module):
        raise TypeError("model_class must be a torch.nn.Module subclass")
    if not callable(getattr(model_class, "export_construction", None)) or not callable(
        getattr(model_class, "from_construction", None)
    ):
        raise ValueError("model_class must implement export_construction and from_construction")
    if not isinstance(construction_type, type) or not issubclass(construction_type, BaseModel):
        raise TypeError("construction_type must be a pydantic.BaseModel subclass")
    construction_config = construction_type.model_config
    if (
        construction_config.get("extra") != "forbid"
        or construction_config.get("frozen") is not True
    ):
        raise ValueError("construction_type must be frozen and forbid extra fields")
    if type(construction_version) is not int or construction_version < 1:
        raise ValueError("construction_version must be a positive integer")
    if model_type not in _BUILTIN_MODEL_MODULES and len(model_type.split(".")) < 2:
        raise ValueError("external model_type identifiers must be namespaced")
    if model_type in _BUILTIN_MODEL_MODULES:
        expected_module = f"{_BUILTIN_MODEL_MODULES[model_type]}.model"
        expected_class = _BUILTIN_MODEL_CLASSES[model_type]
        if model_class.__module__ != expected_module or model_class.__name__ != expected_class:
            raise ValueError(f"model_type {model_type!r} is reserved for its built-in model")
    return _ModelTypeRegistration(
        model_class,
        construction_type,
        construction_version,
        _BUILTIN_EXCLUDED_NAME_MARKERS.get(model_type, ()),
    )


def _register_model_type(
    model_type: str,
    *,
    model_class: type[nn.Module],
    construction_type: type[BaseModel],
    construction_version: int,
) -> None:
    """Apply the common validation and duplicate policy for both call forms."""
    candidate = _validate_registration(
        model_type,
        model_class=model_class,
        construction_type=construction_type,
        construction_version=construction_version,
    )
    existing = _REGISTRY.get(model_type)
    if existing is not None:
        if existing == candidate:
            return
        if model_type in _BUILTIN_MODEL_MODULES:
            raise ValueError(f"cannot replace built-in model_type {model_type!r}")
        raise ValueError(f"conflicting registration for model_type {model_type!r}")
    registered_id = next(
        (
            identifier
            for identifier, registration in _REGISTRY.items()
            if registration.model_class is model_class
        ),
        None,
    )
    if registered_id is not None:
        raise ValueError(
            f"model class {model_class.__qualname__!r} is already registered "
            f"under model_type {registered_id!r}"
        )
    _REGISTRY[model_type] = candidate


@overload
def register_model_type(
    model_type: str,
    *,
    model_class: type[NativeModel[Any]],
    construction_type: type[BaseModel],
    construction_version: int,
) -> None: ...


@overload
def register_model_type(
    model_type: str,
    *,
    construction_type: type[BaseModel],
    construction_version: int,
) -> Callable[[_ModelClass], _ModelClass]: ...


def register_model_type(
    model_type: str,
    *,
    model_class: type[NativeModel[Any]] | None = None,
    construction_type: type[BaseModel],
    construction_version: int,
) -> None | Callable[[_ModelClass], _ModelClass]:
    """Register an explicitly imported native model type and its schema.

    Parameters
    ----------
    model_type : str
        Stable native implementation identifier. Third-party identifiers must be namespaced,
        for example ``"my_lab.custom_model"``.
    model_class : type[NativeModel] or None, default=None
        Concrete ``torch.nn.Module`` class implementing
        ``export_construction()`` and ``from_construction()``. A class used
        only for checkpoint reconstruction need not define ``ModelSpec`` or
        other execution declarations. Omit this argument to use the function
        as a class decorator.
    construction_type : type of pydantic.BaseModel
        Pydantic construction schema accepted by the model. Set
        ``model_config = ConfigDict(frozen=True, extra="forbid")``.
        Registration rejects schemas without either setting.
    construction_version : int
        Positive version of the construction record.

    Raises
    ------
    TypeError
        If ``model_class`` is not a ``torch.nn.Module`` subclass or
        ``construction_type`` is not a ``pydantic.BaseModel`` subclass.
    ValueError
        If ``model_class`` lacks either construction method, the construction
        schema has the wrong configuration, the identifier/version is invalid,
        the class is already registered under another ID, or the registration
        conflicts with an existing ID.

    Notes
    -----
    Decorator and explicit-call forms use identical validation. The decorator
    returns the class unchanged. Third-party modules must be imported explicitly;
    checkpoint contents never trigger their import. A model class has one ID.
    Repeating the same class, construction type and version is idempotent.
    """
    if model_class is None:

        def decorate(cls: _ModelClass) -> _ModelClass:
            _register_model_type(
                model_type,
                model_class=cls,
                construction_type=construction_type,
                construction_version=construction_version,
            )
            return cls

        return decorate
    _register_model_type(
        model_type,
        model_class=model_class,
        construction_type=construction_type,
        construction_version=construction_version,
    )
    return None


def _model_type_registration(model_type: str) -> _ModelTypeRegistration:
    """Return a registration, importing only the matching built-in package."""
    _validate_model_type_id(model_type)
    registration = _REGISTRY.get(model_type)
    if registration is None and model_type in _BUILTIN_MODEL_MODULES:
        importlib.import_module(_BUILTIN_MODEL_MODULES[model_type])
        registration = _REGISTRY.get(model_type)
    if registration is None:
        raise ValueError(
            f"unknown native model_type {model_type!r}; import its installed extension "
            "before loading the checkpoint"
        )
    return registration


def _model_type_registration_for_model(
    model: nn.Module,
) -> tuple[str, _ModelTypeRegistration]:
    """Find the unique registration whose concrete model class matches."""
    matches = [
        (model_type, registration)
        for model_type, registration in _REGISTRY.items()
        if type(model) is registration.model_class
    ]
    if len(matches) != 1:
        raise ValueError("model class must have exactly one native model_type registration")
    return matches[0]


def _load_registered_model(
    path: str | Path,
    *,
    device: torch.device | str | None,
    validate_inputs: bool,
    expected_model_type: type[nn.Module] | None = None,
) -> NativeModel[Any]:
    """Load and restore one checkpoint through its explicit model registration.

    Parameters
    ----------
    path : str or pathlib.Path
        Native checkpoint containing the shared envelope.
    device : torch.device, str, or None
        Requested construction and tensor-loading device, or ``None`` to use
        the registered model default.
    validate_inputs : bool
        Whether the model enables optional eager value diagnostics on prepared
        inputs. Structural validation remains mandatory.
    expected_model_type : type[torch.nn.Module] or None
        Optional concrete class constraint used by a model's convenience
        ``from_checkpoint`` delegate.

    Returns
    -------
    NativeModel
        Freshly constructed model with canonical tensors, saved parameter
        trainability and provenance restored, returned in evaluation mode.

    Raises
    ------
    FileNotFoundError
        If the checkpoint path does not exist.
    ValueError
        If the envelope, registration, construction version, concrete model, or
        canonical state is invalid.
    OSError
        If reading the checkpoint fails.
    RuntimeError
        If construction or state restoration fails for the requested device.

    Notes
    -----
    Only built-in identifiers or an already explicitly registered extension
    are considered. Header strings never trigger third-party imports or select
    arbitrary Python code.
    """
    envelope, tensors = read_native_checkpoint(path)
    registration = _model_type_registration(envelope.model_type)
    if expected_model_type is not None and registration.model_class is not expected_model_type:
        raise ValueError(
            f"checkpoint model_type {envelope.model_type!r} does not match "
            f"{expected_model_type.__name__}"
        )
    if envelope.construction_version != registration.construction_version:
        raise ValueError(
            f"unsupported {envelope.model_type!r} construction version: "
            f"{envelope.construction_version}"
        )
    construction = registration.construction_type.model_validate(envelope.construction)
    model = registration.model_class.from_construction(
        construction,
        device=device,
        validate_inputs=validate_inputs,
    )
    assign = device is not None and torch.device(device).type == "meta"
    restore_canonical_state(
        model,
        tensors,
        envelope.tensor_inventory,
        assign=assign,
        excluded_name_markers=registration.excluded_name_markers,
    )
    setattr(model, "_source_provenance", dict(envelope.provenance))
    return model.eval()


def load_model(
    path: str | Path,
    *,
    device: torch.device | str | None = None,
    validate_inputs: bool = False,
) -> NativeModel[Any]:
    """Load one checkpoint through a built-in or explicitly imported registration.

    Parameters
    ----------
    path : str or pathlib.Path
        Native safetensors checkpoint containing the shared envelope.
    device : torch.device or str or None, optional
        Device supported by the registered model. ``None`` uses that model's
        existing construction-device policy.
    validate_inputs : bool, default=False
        Enable the model's optional eager value diagnostics on prepared inputs.

    Returns
    -------
    NativeModel
        Concrete restored model in evaluation mode with saved trainability and
        provenance restored.

    Raises
    ------
    FileNotFoundError
        If the checkpoint path does not exist.
    ValueError
        If envelope, registration, construction data or canonical state is invalid.
    OSError
        If reading the checkpoint fails.
    RuntimeError
        If the model cannot construct on the requested device.

    Notes
    -----
    Import a third-party extension explicitly before loading. Checkpoint strings
    never trigger third-party imports. SevenNet's existing ``device="meta"``
    policy constructs on CPU before assigning checkpoint tensors.
    """
    return _load_registered_model(
        path,
        device=device,
        validate_inputs=validate_inputs,
    )


def save_model(
    model: NativeModel[Any],
    path: str | Path,
    *,
    provenance: Mapping[str, object] | None = None,
) -> None:
    """Atomically save a registered model's live construction and tensor state.

    Parameters
    ----------
    model : NativeModel
        Concrete registered model whose current semantic construction and state
        are serialized.
    path : str or pathlib.Path
        Destination native safetensors path. Existing files are replaced only
        after the staged checkpoint is fully validated and written.
    provenance : mapping of str to JSON value or None, optional
        Descriptive finite JSON metadata. ``None`` preserves attached provenance
        or writes an empty object.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If model is not registered or exports the wrong construction record.
    ValueError
        If construction, provenance or tensor state is invalid.
    OSError
        If the staged checkpoint cannot be written or replaced.

    Notes
    -----
    Before writing, ``save_model`` builds a temporary model from the exported
    construction and checks that its parameter inventory and aliasing match the
    live model. The temporary model uses a live canonical tensor's device, or
    the model type's default for stateless models. Validation preserves CPU and
    applicable initialized accelerator Torch RNG state. Extension constructors
    remain responsible for their own external side effects.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    model_type, registration = _model_type_registration_for_model(model)
    construction = model.export_construction()
    if type(construction) is not registration.construction_type:
        raise TypeError(
            f"export_construction must return the construction type registered for {model_type!r}"
        )
    construction_data = construction.model_dump(mode="json")
    construction = registration.construction_type.model_validate(construction_data)
    inventory = canonical_model_inventory(
        model,
        excluded_name_markers=registration.excluded_name_markers,
    )
    state = model.state_dict(keep_vars=True)
    tensors = {name: state[name] for name in inventory}
    validate_canonical_inventory(inventory, tensors)
    construction_device = next((tensor.device for tensor in tensors.values()), None)
    if construction_device is None:
        # Respect a stateless family's own default without initializing devices
        # solely to snapshot random state.
        rng_backend = "cuda"
        rng_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    else:
        rng_backend = "cuda" if construction_device.type == "cpu" else construction_device.type
        rng_devices = [] if construction_device.type == "cpu" else [construction_device]
    with torch.random.fork_rng(
        devices=rng_devices,
        device_type=rng_backend,
    ):
        reference = registration.model_class.from_construction(
            construction, device=construction_device, validate_inputs=False
        )
    _validate_model_inventory(
        reference, inventory, excluded_name_markers=registration.excluded_name_markers
    )
    reference_state = reference.state_dict(keep_vars=True)
    if _state_alias_signature(tensors) != _state_alias_signature(
        {name: reference_state[name] for name in inventory}
    ):
        raise ValueError("live model aliases do not match exported construction")
    del reference, reference_state
    if provenance is None:
        current_provenance = getattr(model, "_source_provenance", {})
        if not isinstance(current_provenance, Mapping):
            raise ValueError("model provenance must be a mapping")
        provenance_data = dict(current_provenance)
    else:
        provenance_data = dict(provenance)
    write_native_checkpoint(
        path,
        model_type=model_type,
        construction_version=registration.construction_version,
        construction=construction_data,
        tensors=tensors,
        inventory=inventory,
        provenance=provenance_data,
    )
