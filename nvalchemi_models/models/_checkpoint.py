# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared native safetensors codec and tensor-inventory helpers.

Each model family owns its metadata schema and model reconstruction, but native
checkpoints all have the same transport contract: one JSON header field and an
exact, finite tensor inventory. Keeping that byte-level plumbing here avoids
subtly different implementations of the same safety boundary.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

type TensorInventoryEntry = dict[str, Any]
"""Canonical JSON metadata for one tensor: shape, dtype, and trainability."""

_NATIVE_HEADER_KEY = "nvalchemi_models.native"


@dataclass(frozen=True, slots=True)
class NativeEnvelope:
    """Registry-neutral parsed contents of a native checkpoint header."""

    envelope_version: int
    model_type: str
    construction_version: int
    construction: dict[str, Any]
    tensor_inventory: dict[str, TensorInventoryEntry]
    provenance: dict[str, Any]


def canonical_model_inventory(
    model: torch.nn.Module, *, excluded_name_markers: tuple[str, ...] = ()
) -> dict[str, TensorInventoryEntry]:
    """Describe the model's canonical persistent parameters and buffers.

    Parameters
    ----------
    model : torch.nn.Module
        Constructed model whose persistent state defines the checkpoint payload.
    excluded_name_markers : tuple of str, default=()
        Name substrings identifying derived buffers omitted from the canonical
        inventory. Nonpersistent buffers are omitted by ``state_dict`` itself.

    Returns
    -------
    dict[str, TensorInventoryEntry]
        Name-sorted entries containing shape, dtype and state kind, plus the
        current ``requires_grad`` flag for parameters. Duplicate names that
        reference the same registered tensor object preserve exact object ties.

    Raises
    ------
    ValueError
        If a state entry is not a tensor or cannot be classified unambiguously
        as a parameter or persistent buffer.
    """
    state = model.state_dict(keep_vars=True)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    state_names = set(state)
    parameter_names = set(parameters)
    buffer_names = set(buffers)
    if parameter_names & buffer_names or not state_names <= parameter_names | buffer_names:
        raise ValueError("model state does not have an unambiguous parameter/buffer inventory")
    inventory: dict[str, TensorInventoryEntry] = {}
    for name in sorted(state):
        if any(marker in name for marker in excluded_name_markers):
            continue
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"model state contains a non-tensor entry: {name}")
        if name in parameters:
            inventory[name] = {
                "shape": tuple(tensor.shape),
                "dtype": dtype_name(tensor),
                "kind": "parameter",
                "requires_grad": bool(parameters[name].requires_grad),
            }
        elif name in buffers:
            inventory[name] = {
                "shape": tuple(tensor.shape),
                "dtype": dtype_name(tensor),
                "kind": "buffer",
            }
    return inventory


def validate_canonical_inventory(
    inventory: Mapping[str, TensorInventoryEntry],
    tensors: Mapping[str, torch.Tensor],
    *,
    reject_shared_storage: bool = False,
) -> None:
    """Validate one canonical tensor payload against its metadata inventory.

    Parameters
    ----------
    inventory : mapping of str to TensorInventoryEntry
        Expected canonical names, state kinds, shapes, dtypes, and parameter
        trainability.
    tensors : mapping of str to torch.Tensor
        Payload to compare with the inventory.
    reject_shared_storage : bool, default=False
        Reject distinct payload entries backed by the same non-empty storage.
        Model aliases are represented by duplicate, independently serialized
        tensor values; the reconstructed model restores their object identity.

    Raises
    ------
    ValueError
        If names, metadata, tensor values, or requested storage constraints do
        not match.
    """
    if set(tensors) != set(inventory):
        raise ValueError(
            f"tensor inventory mismatch: missing={sorted(set(inventory) - set(tensors))}, "
            f"extra={sorted(set(tensors) - set(inventory))}"
        )
    storage_names: dict[tuple[str, int], str] = {}
    for name, expected in inventory.items():
        if not isinstance(name, str) or not isinstance(expected, dict):
            raise ValueError(f"invalid tensor inventory entry: {name}")
        kind = expected.get("kind")
        allowed = (
            {"shape", "dtype", "kind", "requires_grad"}
            if kind == "parameter"
            else {"shape", "dtype", "kind"}
        )
        if kind not in {"parameter", "buffer"} or set(expected) != allowed:
            raise ValueError(f"invalid tensor inventory entry: {name}")
        if kind == "parameter":
            inventory_requires_grad(expected)
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
            raise ValueError(f"invalid checkpoint tensor: {name}")
        if tuple(tensor.shape) != inventory_shape(expected):
            raise ValueError(f"shape mismatch for {name}")
        if dtype_name(tensor) != inventory_dtype(expected):
            raise ValueError(f"dtype mismatch for {name}")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ValueError(f"non-finite tensor: {name}")
        if reject_shared_storage and tensor.numel() > 0:
            storage = (str(tensor.device), tensor.untyped_storage().data_ptr())
            if storage in storage_names:
                raise ValueError(f"shared storage tensors: {storage_names[storage]}, {name}")
            storage_names[storage] = name


def _validate_envelope_object(value: object) -> NativeEnvelope:
    """Validate and normalize one registry-neutral native envelope object.

    Parameters
    ----------
    value : object
        JSON-decoded metadata value from the single native header field.

    Returns
    -------
    NativeEnvelope
        Validated envelope with tensor shapes normalized to tuples. Model
        construction schemas are deliberately left to the explicit registry.

    Raises
    ------
    ValueError
        If fields, versions, construction/provenance JSON, or tensor inventory
        metadata do not satisfy the shared envelope contract.

    Notes
    -----
    The input mapping is not mutated. Empty tensor inventories are valid for
    stateless models; payload matching is checked when tensors are read.
    """
    required = {
        "envelope_version",
        "model_type",
        "construction_version",
        "construction",
        "tensor_inventory",
    }
    if not isinstance(value, dict) or not required <= value.keys():
        raise ValueError("invalid native checkpoint envelope")
    if value.keys() - (required | {"provenance"}):
        raise ValueError("unknown native checkpoint envelope fields")
    envelope_version = value["envelope_version"]
    construction_version = value["construction_version"]
    model_type = value["model_type"]
    construction = value["construction"]
    inventory = value["tensor_inventory"]
    provenance = value.get("provenance", {})
    if type(envelope_version) is not int or envelope_version < 1:
        raise ValueError("envelope_version must be a positive integer")
    if type(construction_version) is not int or construction_version < 1:
        raise ValueError("construction_version must be a positive integer")
    if not isinstance(model_type, str) or not model_type:
        raise ValueError("model_type must be a non-empty string")
    if not isinstance(construction, dict):
        raise ValueError("construction must be a JSON object")
    if not isinstance(inventory, dict):
        raise ValueError("tensor_inventory must be a JSON object")
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be a JSON object")
    _validate_json_object(provenance, "provenance")
    _validate_json_object(construction, "construction")
    normalized = normalize_tensor_inventory(inventory)
    # Validate the shape/kind metadata independently of the tensor payload.
    for name, entry in normalized.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise ValueError("tensor_inventory entries must have non-empty names and objects")
        kind = entry.get("kind")
        expected_keys = (
            {"shape", "dtype", "kind", "requires_grad"}
            if kind == "parameter"
            else {"shape", "dtype", "kind"}
        )
        if kind not in {"parameter", "buffer"} or set(entry) != expected_keys:
            raise ValueError(f"invalid tensor inventory entry: {name}")
        shape = inventory_shape(entry)
        if any(size < 0 for size in shape):
            raise ValueError(f"invalid tensor shape for {name}")
        inventory_dtype(entry)
        if kind == "parameter":
            inventory_requires_grad(entry)
    return NativeEnvelope(
        envelope_version=envelope_version,
        model_type=model_type,
        construction_version=construction_version,
        construction=construction,
        tensor_inventory=normalized,
        provenance=provenance,
    )


def _validate_json_object(value: dict[str, Any], name: str) -> None:
    """Require strict finite JSON values and string object keys."""

    def visit(item: object) -> None:
        if item is None or isinstance(item, str | bool | int):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"{name} must contain only finite JSON values")
            return
        if isinstance(item, list):
            for child in item:
                visit(child)
            return
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError(f"{name} object keys must be strings")
            for child in item.values():
                visit(child)
            return
        raise ValueError(f"{name} must contain only finite JSON values")

    visit(value)


def _reject_json_constant(value: str) -> None:
    """Reject JavaScript-style non-finite constants accepted by json.loads."""
    raise ValueError(f"invalid JSON constant {value}")


def read_native_checkpoint(
    path: str | Path, *, device: torch.device | str | None = None
) -> tuple[NativeEnvelope, dict[str, torch.Tensor]]:
    """Read a v1 native envelope and its validated tensor payload."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing checkpoint file: {checkpoint_path}")
    with safe_open(checkpoint_path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    if metadata is None or _NATIVE_HEADER_KEY not in metadata:
        raise ValueError(
            "Missing 'nvalchemi_models.native' metadata.\n"
            "Expected a native nvalchemi_models checkpoint.\n"
            "For upstream checkpoints, see the conversion guide."
        )
    unknown = set(metadata) - {_NATIVE_HEADER_KEY}
    if unknown:
        raise ValueError(f"unknown checkpoint header metadata: {sorted(unknown)}")
    try:
        envelope = _validate_envelope_object(
            json.loads(
                metadata[_NATIVE_HEADER_KEY],
                parse_constant=_reject_json_constant,
            )
        )
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid native checkpoint JSON metadata") from error
    if envelope.envelope_version != 1:
        raise ValueError(
            f"unsupported native checkpoint envelope version: {envelope.envelope_version}"
        )
    load_device = str(device) if device is not None else "cpu"
    if load_device == "meta":
        raise ValueError("native checkpoint payload cannot be loaded onto meta")
    with safe_open(checkpoint_path, framework="pt", device=load_device) as handle:
        tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    validate_canonical_inventory(envelope.tensor_inventory, tensors, reject_shared_storage=True)
    return envelope, tensors


def restore_canonical_state(
    model: torch.nn.Module,
    tensors: Mapping[str, torch.Tensor],
    inventory: Mapping[str, TensorInventoryEntry],
    *,
    assign: bool = False,
    excluded_name_markers: tuple[str, ...] = (),
) -> None:
    """Validate and restore a model's canonical tensor state and trainability.

    Parameters
    ----------
    model : torch.nn.Module
        Freshly constructed model whose canonical representation must match the
        saved inventory.
    tensors : mapping of str to torch.Tensor
        Loaded canonical tensor payload. Names, shapes, dtypes, kinds, finite
        values, and independent storage are checked before assignment.
    inventory : mapping of str to TensorInventoryEntry
        Saved parameter/buffer metadata, including parameter trainability.
    assign : bool, default=False
        Pass ``assign=True`` to ``load_state_dict``. When assignment replaces
        state tensors, shared storage views are reconstructed and registered
        object ties are rebound without merging distinct parameter objects.
    excluded_name_markers : tuple of str, default=()
        Derived-state name markers excluded from the model's canonical inventory.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the payload or model representation differs in names, kind, shape,
        dtype, overlapping alias values, or trainability constraints.

    Notes
    -----
    The function validates the complete canonical mapping before loading it.
    After loading, it applies saved ``requires_grad`` values to parameters; it
    does not change module training/evaluation mode.
    """
    validate_canonical_inventory(inventory, tensors, reject_shared_storage=True)
    _validate_model_inventory(model, inventory, excluded_name_markers=excluded_name_markers)

    state = model.state_dict(keep_vars=True)
    aliases: dict[int, list[str]] = {}
    canonical_names = set(inventory)
    for name, tensor in state.items():
        if name not in canonical_names:
            continue
        aliases.setdefault(id(tensor), []).append(name)
    alias_groups: list[list[str]] = []
    for names in aliases.values():
        if len(names) > 1:
            alias_groups.append(names)
            first = tensors[names[0]]
            for name in names[1:]:
                if not torch.equal(first, tensors[name]):
                    raise ValueError(f"checkpoint alias values disagree: {names[0]}, {name}")
            parameter_names = [name for name in names if inventory[name]["kind"] == "parameter"]
            if parameter_names:
                first_parameter = parameter_names[0]
                for name in parameter_names[1:]:
                    if (
                        inventory[first_parameter]["requires_grad"]
                        != inventory[name]["requires_grad"]
                    ):
                        raise ValueError(
                            f"checkpoint alias trainability disagrees: {first_parameter}, {name}"
                        )

    # Prepare shared backing before touching model state. Serialized entries have
    # independent storage, so their overlapping bytes must agree explicitly.
    restored_views, storage_updates = _prepare_storage_aliases(state, tensors, assign=assign)
    complete_state = model.state_dict()
    complete_state.update(tensors)
    complete_state.update(restored_views)
    model.load_state_dict(complete_state, strict=True, assign=assign)
    with torch.no_grad():
        for backing, offsets, values in storage_updates:
            backing.index_copy_(0, offsets.to(backing.device), values.to(backing.device))
    if assign:
        for names in alias_groups:
            shared_name = next(
                (name for name in names if inventory[name]["kind"] == "parameter"), names[0]
            )
            shared = _registered_state_value(model, shared_name)
            for name in names:
                _set_registered_state_value(model, name, shared, kind=inventory[name]["kind"])
    trainability = {
        name: entry["requires_grad"]
        for name, entry in inventory.items()
        if entry["kind"] == "parameter"
    }
    apply_trainability(model, trainability)


def _validate_model_inventory(
    model: torch.nn.Module,
    inventory: Mapping[str, TensorInventoryEntry],
    *,
    excluded_name_markers: tuple[str, ...] = (),
) -> None:
    """Check canonical metadata against independently constructed model state.

    Parameters
    ----------
    model : torch.nn.Module
        Model establishing canonical names, types, shapes and mandatory freezing.
    inventory : mapping of str to TensorInventoryEntry
        Validated metadata to check against that representation.
    excluded_name_markers : tuple of str, default=()
        Derived-state markers omitted from canonical state.

    Raises
    ------
    ValueError
        If canonical metadata or mandatory frozen masks disagree. Additional
        freezing of a normally trainable parameter is permitted.
    """
    actual = canonical_model_inventory(model, excluded_name_markers=excluded_name_markers)
    if set(actual) != set(inventory):
        raise ValueError("checkpoint inventory does not match canonical model state")
    for name, entry in inventory.items():
        current = actual[name]
        if current["kind"] != entry["kind"] or current["shape"] != inventory_shape(entry):
            raise ValueError(f"canonical tensor kind or shape mismatch for {name}")
        if current["dtype"] != inventory_dtype(entry):
            raise ValueError(f"canonical tensor dtype mismatch for {name}")
        if entry["kind"] == "parameter" and not current["requires_grad"] and entry["requires_grad"]:
            raise ValueError(f"checkpoint trainability violates model representation for {name}")


def _storage_groups(state: Mapping[str, torch.Tensor]) -> list[list[str]]:
    """Group state names by storage identity, including unallocated meta storage."""
    groups: dict[tuple[torch.device, int], list[str]] = {}
    for name, tensor in state.items():
        key = (tensor.device, tensor.untyped_storage()._cdata)
        groups.setdefault(key, []).append(name)
    return list(groups.values())


def _state_alias_signature(state: Mapping[str, torch.Tensor]) -> tuple[object, ...]:
    """Describe object ties and shared views independently of storage addresses.

    Parameters
    ----------
    state : mapping of str to torch.Tensor
        Canonical registered state with live tensor objects retained.

    Returns
    -------
    tuple of object
        Object-tie groups and storage-view groups, including internal overlap.
        View strides and relative byte offsets distinguish partial, transposed
        and reinterpreted aliases.
    """
    objects: dict[int, list[str]] = {}
    for name in sorted(state):
        objects.setdefault(id(state[name]), []).append(name)
    object_ties = tuple(sorted(tuple(names) for names in objects.values() if len(names) > 1))
    storage_views = []
    for names in _storage_groups(state):
        if len(names) == 1:
            tensor = state[names[0]]
            overlap = torch._debug_has_internal_overlap(tensor)
            if overlap == 0:
                continue
            if overlap == 2:
                offsets = _tensor_byte_offsets(tensor)
                if offsets.unique().numel() == offsets.numel():
                    continue
        origin = min(state[name].storage_offset() * state[name].element_size() for name in names)
        storage_views.append(
            tuple(
                (
                    name,
                    state[name].stride(),
                    state[name].storage_offset() * state[name].element_size() - origin,
                    state[name].is_conj(),
                    state[name].is_neg(),
                )
                for name in sorted(names)
            )
        )
    return object_ties, tuple(sorted(storage_views))


def _tensor_byte_offsets(tensor: torch.Tensor) -> torch.Tensor:
    """Map a strided tensor's logical bytes to underlying storage offsets.

    Parameters
    ----------
    tensor : torch.Tensor
        Constructed view whose shape, strides and offset define byte positions.
        No tensor values or allocated backing are needed, including on meta.

    Returns
    -------
    torch.Tensor
        Flat CPU int64 offsets in logical contiguous byte order. Duplicate
        offsets represent internal overlap and are retained for validation.
    """
    offsets = torch.full(
        tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64, device="cpu"
    )
    for dimension, (size, stride) in enumerate(zip(tensor.shape, tensor.stride(), strict=True)):
        shape = [1] * tensor.ndim
        shape[dimension] = size
        offsets += torch.arange(size, dtype=torch.int64, device="cpu").reshape(shape) * stride
    return (
        offsets.reshape(-1, 1) * tensor.element_size()
        + torch.arange(tensor.element_size(), dtype=torch.int64, device="cpu")
    ).reshape(-1)


def _prepare_storage_aliases(
    state: Mapping[str, torch.Tensor],
    tensors: Mapping[str, torch.Tensor],
    *,
    assign: bool,
) -> tuple[dict[str, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Validate overlapping payload bytes and prepare construction-defined views.

    Parameters
    ----------
    state : mapping of str to torch.Tensor
        Constructed state retaining original registered tensor objects.
    tensors : mapping of str to torch.Tensor
        Independent, validated serialized copies of canonical state.
    assign : bool
        Whether restoration replaces registered tensors or copies into them.

    Returns
    -------
    dict of str to torch.Tensor
        Shared views for assignment, or original views for in-place restoration.
    list of tuple of torch.Tensor
        In-place backing, unique byte offsets and values to copy after loading.

    Raises
    ------
    ValueError
        If any overlapping bytes disagree, including internal overlap within a
        single tensor. Dtype reinterpretation is compared byte for byte after
        accounting for construction-established conjugate and negative views.

    Notes
    -----
    Only shared storage or possible internal overlap needs byte reconciliation.
    No existing model storage is mutated here. Distinct tensor objects remain
    distinct even when their complete views coincide.
    """
    views: dict[str, torch.Tensor] = {}
    updates = []
    canonical = {name: state[name] for name in tensors}
    for names in _storage_groups(canonical):
        first = canonical[names[0]]
        if len(names) == 1 and torch._debug_has_internal_overlap(first) == 0:
            continue
        offsets = torch.cat([_tensor_byte_offsets(canonical[name]) for name in names])
        byte_values = []
        for name in names:
            value = tensors[name].detach().cpu()
            # Convert logical values back to the constructor's physical storage.
            if canonical[name].is_conj():
                value = value.conj()
            if canonical[name].is_neg():
                value = value.neg()
            byte_values.append(
                value.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8)
            )
        values = torch.cat(byte_values)
        offsets, order = offsets.sort()
        values = values[order]
        repeated = offsets[1:] == offsets[:-1]
        if bool((repeated & (values[1:] != values[:-1])).any()):
            raise ValueError(f"checkpoint storage alias values disagree: {', '.join(names)}")
        unique = torch.ones(offsets.numel(), dtype=torch.bool, device="cpu")
        unique[1:] = ~repeated
        offsets, values = offsets[unique], values[unique]
        if assign:
            backing = torch.zeros(first.untyped_storage().nbytes(), dtype=torch.uint8, device="cpu")
            backing.index_copy_(0, offsets, values)
            backing = backing.to(tensors[names[0]].device)
            for name in names:
                original = canonical[name]
                view = torch.empty(0, dtype=original.dtype, device=backing.device).set_(
                    backing.untyped_storage(),
                    original.storage_offset(),
                    original.shape,
                    original.stride(),
                )
                if original.is_conj():
                    view = view.conj()
                if original.is_neg():
                    view = view._neg_view()
                views[name] = view
        else:
            backing = torch.empty(0, dtype=torch.uint8, device=first.device).set_(
                first.untyped_storage(), 0, (first.untyped_storage().nbytes(),), (1,)
            )
            updates.append((backing, offsets, values))
            # Loading a tensor onto itself avoids copy_ rejecting internal overlap.
            views.update({name: canonical[name] for name in names})
    return views, updates


def _registered_state_value(model: torch.nn.Module, name: str) -> torch.Tensor:
    """Resolve one named parameter or persistent buffer after state loading."""
    module_path, _, local_name = name.rpartition(".")
    module = model.get_submodule(module_path) if module_path else model
    value = module._parameters.get(local_name)
    if value is None:
        value = module._buffers.get(local_name)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"canonical state entry is not registered after load: {name}")
    return value


def _set_registered_state_value(
    model: torch.nn.Module, name: str, value: torch.Tensor, *, kind: str
) -> None:
    """Restore an alias with its original parameter or buffer registration."""
    module_path, _, local_name = name.rpartition(".")
    module = model.get_submodule(module_path) if module_path else model
    if local_name not in module._parameters and local_name not in module._buffers:
        raise ValueError(f"canonical state entry is not registered after load: {name}")
    if kind == "parameter":
        module._buffers.pop(local_name, None)
        module._parameters[local_name] = value  # type: ignore[assignment]
    else:
        # load_state_dict(assign=True) can promote a Parameter-valued buffer.
        module._parameters.pop(local_name, None)
        module._buffers[local_name] = value


def write_native_checkpoint(
    path: str | Path,
    *,
    model_type: str,
    construction_version: int,
    construction: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    inventory: Mapping[str, TensorInventoryEntry],
    provenance: Mapping[str, Any] | None = None,
) -> None:
    """Validate and atomically write a canonical v1 native checkpoint.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination safetensors path. A staged file is created in the same
        directory so replacement is atomic on the destination filesystem.
    model_type : str
        Explicit registered model type stored in the envelope.
    construction_version : int
        Positive model construction-record version.
    construction : mapping of str to JSON value
        Semantic construction data validated as finite JSON.
    tensors : mapping of str to torch.Tensor
        Canonical payload to serialize. Values are detached, copied to CPU,
        made contiguous, and checked against the inventory.
    inventory : mapping of str to TensorInventoryEntry
        Exact parameter/buffer metadata for the payload.
    provenance : mapping of str to JSON value or None, optional
        Descriptive finite JSON metadata; ``None`` writes an empty object.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If construction, provenance, inventory, or staged checkpoint validation
        fails.
    OSError
        If staging, synchronization, or replacement fails. A cleanup error after
        another failure is suppressed so the original exception is propagated.

    Notes
    -----
    An existing destination is replaced only after the staged file has passed
    a read-back validation. Failures before replacement leave it unchanged.
    """
    envelope = {
        "envelope_version": 1,
        "model_type": model_type,
        "construction_version": construction_version,
        "construction": dict(construction),
        "tensor_inventory": {
            name: {
                **entry,
                "shape": list(entry["shape"]),
            }
            for name, entry in inventory.items()
        },
        "provenance": dict(provenance or {}),
    }
    _validate_json_object(envelope["construction"], "construction")
    _validate_json_object(envelope["provenance"], "provenance")
    parsed = _validate_envelope_object(envelope)
    validate_canonical_inventory(parsed.tensor_inventory, tensors)
    canonical = {
        name: tensors[name]
        .detach()
        .to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        .requires_grad_(
            parsed.tensor_inventory[name]["kind"] == "parameter"
            and parsed.tensor_inventory[name]["requires_grad"]
        )
        for name in sorted(tensors)
    }
    validate_canonical_inventory(parsed.tensor_inventory, canonical, reject_shared_storage=True)
    serialized = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        save_file(canonical, temporary_name, metadata={_NATIVE_HEADER_KEY: serialized})
        with open(temporary_name, "rb") as staged:
            os.fsync(staged.fileno())
        staged_envelope, staged_tensors = read_native_checkpoint(temporary_name)
        if staged_envelope != parsed or set(staged_tensors) != set(canonical):
            raise ValueError("staged native checkpoint failed validation")
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def dtype_name(tensor: torch.Tensor) -> str:
    """Return the stable safetensors spelling for a tensor dtype.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor whose dtype is to be encoded.

    Returns
    -------
    str
        Dtype name without the ``"torch."`` prefix.
    """
    return str(tensor.dtype).removeprefix("torch.")


def apply_trainability(model: torch.nn.Module, trainability: Mapping[str, bool]) -> None:
    """Apply validated trainability flags to matching model parameters."""
    for name, parameter in model.named_parameters():
        if name in trainability:
            parameter.requires_grad_(trainability[name])


def normalize_tensor_inventory(
    inventory: dict[str, TensorInventoryEntry],
) -> dict[str, TensorInventoryEntry]:
    """Normalize JSON-loaded shapes to the in-memory tuple representation.

    Parameters
    ----------
    inventory : dict[str, TensorInventoryEntry]
        Checkpoint inventory whose JSON list shapes may need conversion.

    Returns
    -------
    dict[str, TensorInventoryEntry]
        Inventory with list-valued shapes normalized to tuples.
    """
    return {
        name: {
            **entry,
            "shape": tuple(entry["shape"])
            if isinstance(entry, dict) and isinstance(entry.get("shape"), list)
            else entry.get("shape"),
        }
        if isinstance(entry, dict)
        else entry
        for name, entry in inventory.items()
    }


def inventory_shape(entry: TensorInventoryEntry) -> tuple[int, ...]:
    """Return the stored shape while validating it against payload use.

    Parameters
    ----------
    entry : TensorInventoryEntry
        Metadata for one tensor in a checkpoint inventory.

    Returns
    -------
    tuple of int
        Validated tensor dimensions.
    """
    shape = entry.get("shape")
    if not isinstance(shape, list | tuple) or any(type(size) is not int for size in shape):
        raise ValueError("tensor inventory shape must be an integer sequence")
    return tuple(shape)


def inventory_dtype(entry: TensorInventoryEntry) -> str:
    """Return a stored dtype name.

    Parameters
    ----------
    entry : TensorInventoryEntry
        Metadata for one tensor in a checkpoint inventory.

    Returns
    -------
    str
        Non-empty Torch dtype spelling stored in the entry.
    """
    dtype = entry.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        raise ValueError("tensor inventory dtype must be a non-empty string")
    return dtype


def inventory_requires_grad(entry: TensorInventoryEntry) -> bool:
    """Return a stored trainability flag.

    Parameters
    ----------
    entry : TensorInventoryEntry
        Metadata for one tensor in a checkpoint inventory.

    Returns
    -------
    bool
        Whether the corresponding model state is trainable.
    """
    requires_grad = entry.get("requires_grad")
    if not isinstance(requires_grad, bool):
        raise ValueError("tensor inventory requires_grad must be a boolean")
    return requires_grad
