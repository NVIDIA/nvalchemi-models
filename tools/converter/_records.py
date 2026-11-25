# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public immutable records for application-supplied conversion recipes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import torch
from pydantic import BaseModel


def _nonempty_string(value: object, field: str) -> str:
    """Return one non-empty string value or identify its invalid field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _validate_worker_entry(entry: str, *, allow_relative_file: bool = False) -> None:
    """Validate an explicit module or file entry and its callable name.

    Parameters
    ----------
    entry : str
        Worker entry in ``module:callable`` or file form.
    allow_relative_file : bool, default=False
        Whether recipe records may retain a relative file path for later
        resolution by the conversion driver.

    Raises
    ------
    ValueError
        If the target or callable name is malformed.
    """
    if entry.count(":") != 1:
        raise ValueError("entry must be an explicit module:callable or absolute-file:callable")
    target, callable_name = entry.split(":", 1)
    if not callable_name or not all(part.isidentifier() for part in callable_name.split(".")):
        raise ValueError("entry callable must be a dotted Python identifier")
    if target.startswith("/"):
        if not Path(target).is_absolute():
            raise ValueError("file entry must be absolute")
    elif allow_relative_file and ("/" in target or target.endswith(".py")):
        pass
    elif not target or not all(part.isidentifier() for part in target.split(".")):
        raise ValueError("entry module must be a dotted Python module name")


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    """Copy a string sequence to the tuple representation used by records."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be a sequence of strings")
    result = tuple(value)
    for item in result:
        _nonempty_string(item, field)
    return result


def _string_set(value: object, field: str) -> frozenset[str]:
    """Copy and validate a set of non-empty string keys."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (set, frozenset)):
        raise TypeError(f"{field} must be a set of strings")
    result = frozenset(value)
    for item in result:
        _nonempty_string(item, field)
    return result


def _string_mapping(value: object, field: str) -> dict[str, object]:
    """Copy a mapping after validating its non-empty string keys."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping")
    result = dict(value)
    for key in result:
        _nonempty_string(key, f"{field} keys")
    return result


def _reason_mapping(value: object, field: str) -> Mapping[str, str]:
    """Copy reasons into a read-only mapping and reject empty explanations."""
    items = _string_mapping(value, field)
    for key, reason in items.items():
        _nonempty_string(reason, f"{field}[{key!r}]")
    return MappingProxyType(items)


def _number_mapping(value: object, field: str, *, nonnegative: bool = False) -> Mapping[str, float]:
    """Copy finite numeric values as floats, optionally requiring nonnegative values."""
    items = _string_mapping(value, field)
    normalized: dict[str, float] = {}
    for key, number in items.items():
        if type(number) not in (float, int):
            raise ValueError(f"{field}[{key!r}] must be a finite number")
        try:
            converted = float(number)
        except OverflowError as error:
            raise ValueError(f"{field}[{key!r}] must fit in a finite float") from error
        if not math.isfinite(converted):
            raise ValueError(f"{field}[{key!r}] must be a finite number")
        if nonnegative and converted < 0:
            raise ValueError(f"{field}[{key!r}] must be non-negative")
        normalized[key] = converted
    return MappingProxyType(normalized)


def _device_mapping(value: object, field: str) -> Mapping[str, str]:
    """Copy non-empty device spellings into a read-only mapping."""
    items = _string_mapping(value, field)
    for key, device in items.items():
        _nonempty_string(device, f"{field}[{key!r}]")
    return MappingProxyType(items)


def _tensor_mapping(value: object, field: str) -> Mapping[str, torch.Tensor]:
    """Copy a mapping whose values all hold named torch tensors."""
    items = _string_mapping(value, field)
    for key, tensor in items.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{field}[{key!r}] must be a torch.Tensor")
    return MappingProxyType(items)


def _boolean_mapping(value: object, field: str) -> Mapping[str, bool]:
    """Copy a mapping of parameter names to strict boolean trainability flags."""
    items = _string_mapping(value, field)
    for key, trainable in items.items():
        if type(trainable) is not bool:
            raise TypeError(f"{field}[{key!r}] must be a bool")
    return MappingProxyType(items)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImplementationIdentity:
    """Declare the files whose contents define one conversion implementation.

    Parameters
    ----------
    name : str
        Stable identity name recorded in conversion provenance.
    revision : str
        Maintainer-controlled revision for this implementation.
    root : pathlib.Path
        Local root used to resolve ``files``; the absolute location is provenance.
    files : tuple[str, ...]
        Explicit relative paths to all semantic implementation files.
    """

    name: str
    revision: str
    root: Path
    files: tuple[str, ...]

    def __post_init__(self) -> None:
        _nonempty_string(self.name, "name")
        _nonempty_string(self.revision, "revision")
        if not isinstance(self.root, Path):
            raise TypeError("root must be a pathlib.Path")
        files = _string_tuple(self.files, "files")
        if not files:
            raise ValueError("files must include at least one implementation file")
        object.__setattr__(self, "files", files)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExportBundle:
    """Hold the upstream tensors and JSON metadata supplied to a mapper.

    Parameters
    ----------
    tensors : Mapping[str, torch.Tensor]
        Named tensors emitted by the upstream extractor.
    metadata : Mapping[str, object]
        Decoded extractor metadata, including the export schema version.
    """

    tensors: Mapping[str, torch.Tensor]
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensors", _tensor_mapping(self.tensors, "tensors"))
        object.__setattr__(
            self, "metadata", MappingProxyType(_string_mapping(self.metadata, "metadata"))
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Coverage:
    """Account for every source tensor and every canonical target tensor.

    Parameters
    ----------
    consumed_source : frozenset[str]
        Source tensor names used to create mapped target tensors.
    dropped_source : Mapping[str, str]
        Source tensor names intentionally omitted and their specific reasons.
    mapped_target : frozenset[str]
        Canonical target names explicitly mapped from source tensors.
    reconstructed_target : Mapping[str, str]
        Deterministically produced target names and the rule used for each.

    Notes
    -----
    ``consumed_source`` and ``dropped_source`` must be disjoint and together
    cover every extracted tensor. ``mapped_target`` and
    ``reconstructed_target`` must be disjoint and together cover every canonical
    target tensor. Construction checks disjointness; the conversion driver
    checks that both inventories are complete.
    """

    consumed_source: frozenset[str]
    dropped_source: Mapping[str, str]
    mapped_target: frozenset[str]
    reconstructed_target: Mapping[str, str]

    def __post_init__(self) -> None:
        consumed = _string_set(self.consumed_source, "consumed_source")
        dropped = _reason_mapping(self.dropped_source, "dropped_source")
        mapped = _string_set(self.mapped_target, "mapped_target")
        reconstructed = _reason_mapping(self.reconstructed_target, "reconstructed_target")
        if consumed.intersection(dropped):
            raise ValueError("consumed_source and dropped_source must be disjoint")
        if mapped.intersection(reconstructed):
            raise ValueError("mapped_target and reconstructed_target must be disjoint")
        object.__setattr__(self, "consumed_source", consumed)
        object.__setattr__(self, "dropped_source", dropped)
        object.__setattr__(self, "mapped_target", mapped)
        object.__setattr__(self, "reconstructed_target", reconstructed)


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversionResult:
    """Return a typed native construction and explicitly produced state.

    Parameters
    ----------
    model_type : str
        Registered native model type targeted by the recipe.
    construction_version : int
        Version of the model type's construction schema.
    construction : pydantic.BaseModel
        Validated model construction record.
    state_dict : Mapping[str, torch.Tensor]
        Only tensors explicitly mapped or deterministically reconstructed.
    parameter_trainability : Mapping[str, bool]
        Complete trainability mask for canonical target parameters, independent
        of the ``requires_grad`` state of mapped tensor values.
    coverage : Coverage
        Two-sided source and target tensor accounting.
    """

    model_type: str
    construction_version: int
    construction: BaseModel
    state_dict: Mapping[str, torch.Tensor]
    parameter_trainability: Mapping[str, bool]
    coverage: Coverage

    def __post_init__(self) -> None:
        _nonempty_string(self.model_type, "model_type")
        if type(self.construction_version) is not int or self.construction_version < 1:
            raise ValueError("construction_version must be a positive integer")
        if not isinstance(self.construction, BaseModel):
            raise TypeError("construction must be a pydantic.BaseModel")
        if not isinstance(self.coverage, Coverage):
            raise TypeError("coverage must be a Coverage record")
        object.__setattr__(self, "state_dict", _tensor_mapping(self.state_dict, "state_dict"))
        object.__setattr__(
            self,
            "parameter_trainability",
            _boolean_mapping(self.parameter_trainability, "parameter_trainability"),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class QualificationResult:
    """Report one recipe's numerical qualification outcome.

    Parameters
    ----------
    status : {'passed', 'failed', 'skipped'}
        Qualification outcome for the declared comparison routes.
    routes : tuple[str, ...]
        Routes actually evaluated.
    metrics : Mapping[str, float]
        Measured comparison values.
    tolerances : Mapping[str, float]
        Tolerances applied to the corresponding measurements.
    devices : Mapping[str, str]
        Comparison role to policy device spelling.
    reason : str or None
        Explanation for a failed or skipped outcome.
    """

    status: Literal["passed", "failed", "skipped"]
    routes: tuple[str, ...]
    metrics: Mapping[str, float]
    tolerances: Mapping[str, float]
    devices: Mapping[str, str]
    reason: str | None

    def __post_init__(self) -> None:
        if self.status not in ("passed", "failed", "skipped"):
            raise ValueError("status must be 'passed', 'failed', or 'skipped'")
        routes = _string_tuple(self.routes, "routes")
        object.__setattr__(self, "routes", routes)
        object.__setattr__(self, "metrics", _number_mapping(self.metrics, "metrics"))
        object.__setattr__(
            self, "tolerances", _number_mapping(self.tolerances, "tolerances", nonnegative=True)
        )
        object.__setattr__(self, "devices", _device_mapping(self.devices, "devices"))
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("reason must be a string or None")


@dataclass(frozen=True, slots=True, kw_only=True)
class QualificationPolicy:
    """Freeze the comparison contract before conversion cache lookup.

    Parameters
    ----------
    routes : tuple[str, ...]
        Required numerical routes.
    comparator_revision : str
        Revision of the recipe's comparison procedure.
    tolerances : Mapping[str, float]
        Per-metric finite, non-negative accepted errors.
    devices : Mapping[str, str]
        Explicit comparison role to policy device spelling.
    """

    routes: tuple[str, ...]
    comparator_revision: str
    tolerances: Mapping[str, float]
    devices: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "routes", _string_tuple(self.routes, "routes"))
        _nonempty_string(self.comparator_revision, "comparator_revision")
        object.__setattr__(
            self,
            "tolerances",
            _number_mapping(self.tolerances, "tolerances", nonnegative=True),
        )
        object.__setattr__(self, "devices", _device_mapping(self.devices, "devices"))


@dataclass(frozen=True, slots=True, kw_only=True)
class QualificationContext:
    """Provide verified source and staged candidate paths to a qualifier.

    Parameters
    ----------
    source : pathlib.Path
        Verified original upstream checkpoint.
    source_sha256 : str
        Lowercase SHA-256 digest of ``source``.
    upstream_python : pathlib.Path
        Selected interpreter for reference evaluation.
    candidate_checkpoint : pathlib.Path
        Existing staged native checkpoint being qualified.
    work_dir : pathlib.Path
        Directory for recipe-owned qualification artifacts.
    """

    source: Path
    source_sha256: str
    upstream_python: Path
    candidate_checkpoint: Path
    work_dir: Path

    def __post_init__(self) -> None:
        for field in ("source", "upstream_python", "candidate_checkpoint", "work_dir"):
            if not isinstance(getattr(self, field), Path):
                raise TypeError(f"{field} must be a pathlib.Path")
        digest = _nonempty_string(self.source_sha256, "source_sha256")
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("source_sha256 must be a lowercase SHA-256 hex digest")


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversionRecipe:
    """Define one fixed target, extractor, mapper and qualification policy.

    Parameters
    ----------
    name : str
        Stable recipe name included in conversion identity.
    revision : str
        Recipe revision included in conversion identity.
    model_type : str
        Registered native reconstruction target.
    construction_version : int
        Target model construction schema version.
    construction_device : str
        Device spelling used for structural target construction.
    qualification : QualificationPolicy
        Fixed numerical routes, comparison tolerances and devices.
    extractor : str
        Explicit ``module:callable`` or absolute ``file:callable`` worker entry.
    identities : tuple[ImplementationIdentity, ...]
        Declared semantic code files included in conversion identity.
    map_export : Callable
        Callback ``map_export(bundle: ExportBundle, options: Mapping[str, object])
        -> ConversionResult`` mapping source tensors to native construction/state.
    qualify : Callable or None
        Optional callback ``qualify(bundle: ExportBundle, context: QualificationContext,
        options: Mapping[str, object]) -> QualificationResult`` comparing the staged
        candidate against its source before publication.
    """

    name: str
    revision: str
    model_type: str
    construction_version: int
    construction_device: str
    qualification: QualificationPolicy
    extractor: str
    identities: tuple[ImplementationIdentity, ...]
    map_export: Callable[[ExportBundle, Mapping[str, object]], ConversionResult]
    qualify: (
        Callable[[ExportBundle, QualificationContext, Mapping[str, object]], QualificationResult]
        | None
    )

    def __post_init__(self) -> None:
        _nonempty_string(self.name, "name")
        _nonempty_string(self.revision, "revision")
        _nonempty_string(self.model_type, "model_type")
        _nonempty_string(self.construction_device, "construction_device")
        if type(self.construction_version) is not int or self.construction_version < 1:
            raise ValueError("construction_version must be a positive integer")
        if not isinstance(self.qualification, QualificationPolicy):
            raise TypeError("qualification must be a QualificationPolicy")
        _nonempty_string(self.extractor, "extractor")
        _validate_worker_entry(self.extractor, allow_relative_file=True)
        identities = tuple(self.identities)
        if any(not isinstance(identity, ImplementationIdentity) for identity in identities):
            raise TypeError("identities must contain ImplementationIdentity records")
        if not identities:
            raise ValueError("identities must include semantic implementation files")
        if not callable(self.map_export):
            raise TypeError("map_export must be callable")
        if self.qualify is not None and not callable(self.qualify):
            raise TypeError("qualify must be callable or None")
        object.__setattr__(self, "identities", identities)
