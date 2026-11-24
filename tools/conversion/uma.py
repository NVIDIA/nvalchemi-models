# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Convert supported conservative FairChem UMA exports to native checkpoints."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy
import torch

from nvalchemi_models.models._checkpoint import canonical_model_inventory
from nvalchemi_models.models.uma.checkpoint import UMAConstruction
from nvalchemi_models.models.uma.config import UMAConfig
from nvalchemi_models.models.uma.model import UMAModel
from tools.conversion._uma_source_metadata import (
    SUPPORTED_MOE_HEAD_WRAPPER,
    SUPPORTED_SINGLE_HEAD_WRAPPER,
    source_conditioning_defaults,
    source_dataset_mappings,
    validate_source_architecture,
)
from tools.converter import ConversionResult, Coverage, ExportBundle

_SOURCE_READOUT_PREFIX = "output_heads.energyandforcehead.head."
_NATIVE_READOUT_PREFIX = "energy_readout."
_SOURCE_HEAD_PREFIX = "output_heads.energyandforcehead.head.energy_block."
_SOURCE_DATASET_EMBEDDING_PREFIX = "backbone.dataset_embedding.dataset_emb_dict."
_SHARED_READOUT_SLOT = "__shared_readout__"
_RADIAL_MLP_PATHS = (
    re.compile(r"^(backbone\.edge_degree_embedding\.rad_func)\.net(?=\.)"),
    re.compile(r"^(backbone\.blocks\.\d+\.edge_wise\.so2_conv_1\.rad_func)\.net(?=\.)"),
)
_UNUSED_WIGNER_SHAPES = {degree: (2 * degree + 1, 2 * degree + 1) for degree in range(5)}
_RECONSTRUCTED_NATIVE_KEYS = frozenset(
    {
        "energy_head.scale",
        "energy_head.supported_atomic_numbers",
        "energy_head.reference",
        "energy_head.graph_offset",
        "backbone.envelope.cutoff",
        "backbone.envelope.order",
    }
)


@dataclass(frozen=True)
class StateMapping:
    """Auditable result of transferring a UMA source state to native tensors.

    Attributes
    ----------
    state : dict[str, torch.Tensor]
        Native parameter and buffer values produced by the transfer.
    consumed_source : frozenset[str]
        Source keys copied, used to build a packed embedding, or explicitly
        recognized as supported auxiliary data.
    mapped_native : frozenset[str]
        Native keys copied or packed from source tensors.
    reconstructed_native : frozenset[str]
        Native keys initialized from configuration or the native model defaults.
    discarded_auxiliary : frozenset[str]
        Supported source Wigner tensor keys consumed without a native counterpart.
    """

    state: dict[str, torch.Tensor]
    consumed_source: frozenset[str]
    mapped_native: frozenset[str]
    reconstructed_native: frozenset[str]
    discarded_auxiliary: frozenset[str]


def _number(value: object, *, path: str) -> float:
    """Validate one finite numeric configuration value.

    Parameters
    ----------
    value : object
        Exported configuration value to validate.
    path : str
        Configuration path included in validation errors.

    Returns
    -------
    float
        The validated value converted to a Python float.

    Raises
    ------
    ValueError
        If the value is boolean, nonnumeric, or nonfinite.
    """
    if not isinstance(value, int | float | numpy.number) or isinstance(value, bool):
        raise ValueError(f"{path} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{path} must be finite")
    return result


def _integer(value: object, *, path: str, minimum: int = 0) -> int:
    """Validate an integer configuration value against its lower bound.

    Parameters
    ----------
    value : object
        Exported configuration value to validate.
    path : str
        Configuration path included in validation errors.
    minimum : int, default=0
        Smallest accepted value.

    Returns
    -------
    int
        The validated value.

    Raises
    ------
    ValueError
        If the value is not an integer, is boolean, or is below ``minimum``.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{path} must be an integer >= {minimum}")
    return value


def _mapping(value: object, *, path: str) -> dict[str, str]:
    """Validate a nonempty dataset-name map whose targets are registered rows.

    Parameters
    ----------
    value : object
        Exported dataset mapping to validate.
    path : str
        Configuration path included in validation errors.

    Returns
    -------
    dict[str, str]
        A copy mapping nonempty source names to registered nonempty row names.

    Raises
    ------
    ValueError
        If the value is empty, contains invalid names, or maps to an unregistered
        target.
    """
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path} must be a non-empty mapping")
    if any(
        not isinstance(name, str) or not name or not isinstance(target, str) or not target
        for name, target in value.items()
    ):
        raise ValueError(f"{path} must map non-empty names to non-empty names")
    result = dict(value)
    if not set(result.values()).issubset(result):
        raise ValueError(f"{path} targets must name registered dataset rows")
    return result


def _task_dataset_names(task: Mapping[str, Any], *, path: str) -> tuple[str, ...]:
    """Read the nonempty dataset list from one exported task definition.

    Parameters
    ----------
    task : Mapping[str, Any]
        Exported task record.
    path : str
        Task path included in validation errors.

    Returns
    -------
    tuple[str, ...]
        Dataset names in their exported order.

    Raises
    ------
    ValueError
        If ``datasets`` is not a nonempty list of nonempty strings.
    """
    datasets = task.get("datasets")
    if (
        not isinstance(datasets, list)
        or not datasets
        or any(not isinstance(name, str) or not name for name in datasets)
    ):
        raise ValueError(f"{path}.datasets must contain non-empty names")
    return tuple(datasets)


def _energy_tasks(
    raw_tasks: object,
    *,
    config: Mapping[str, Any],
    backbone_mapping: Mapping[str, str],
    head_mapping: Mapping[str, str],
) -> tuple[tuple[str, ...], dict[str, Mapping[str, Any]]]:
    """Resolve public tasks to unique system-level energy task records.

    Parameters
    ----------
    raw_tasks : object
        Task definitions exported from the source model.
    config : Mapping[str, Any]
        Exported model configuration, optionally declaring ``public_tasks``.
    backbone_mapping : Mapping[str, str]
        Public task names and their backbone conditioning slots.
    head_mapping : Mapping[str, str]
        Public task names and their readout dataset targets.

    Returns
    -------
    tuple[tuple[str, ...], dict[str, Mapping[str, Any]]]
        The ordered public task names and the system-energy task record for each
        dataset named by a source task.

    Raises
    ------
    ValueError
        If task definitions are empty or ambiguous, or a public task has no
        matching energy definition or source dataset mapping.
    """
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("exported tasks must be a non-empty array")
    energy_by_dataset: dict[str, Mapping[str, Any]] = {}
    for index, task in enumerate(raw_tasks):
        if not isinstance(task, Mapping):
            raise ValueError(f"tasks[{index}] must be an object")
        if task.get("property") != "energy" or task.get("level") != "system":
            continue
        for dataset in _task_dataset_names(task, path=f"tasks[{index}]"):
            if dataset in energy_by_dataset:
                raise ValueError(f"multiple system-energy task definitions name {dataset!r}")
            energy_by_dataset[dataset] = task

    declared = config.get("public_tasks")
    if declared is None:
        public_tasks = tuple(energy_by_dataset)
    else:
        if (
            not isinstance(declared, list | tuple)
            or not declared
            or any(not isinstance(name, str) or not name for name in declared)
        ):
            raise ValueError("model_config.public_tasks must contain non-empty names")
        public_tasks = tuple(declared)
        if len(set(public_tasks)) != len(public_tasks):
            raise ValueError("model_config.public_tasks must be unique")

    if not public_tasks:
        raise ValueError("source has no usable system-energy public tasks")
    missing_definitions = sorted(set(public_tasks) - set(energy_by_dataset))
    if missing_definitions:
        raise ValueError(
            f"public task names have no system-energy task definition: {missing_definitions}"
        )
    missing_backbone = sorted(set(public_tasks) - set(backbone_mapping))
    missing_head = sorted(set(public_tasks) - set(head_mapping))
    if missing_backbone or missing_head:
        raise ValueError(
            "public tasks are not present in source dataset maps: "
            f"backbone={missing_backbone}, head={missing_head}"
        )
    return public_tasks, energy_by_dataset


def _normalizer(task: Mapping[str, Any], *, name: str) -> tuple[float, float]:
    """Read a task's finite energy mean and positive RMS scale.

    Parameters
    ----------
    task : Mapping[str, Any]
        Exported system-energy task definition.
    name : str
        Public task name used in validation errors.

    Returns
    -------
    tuple[float, float]
        Energy mean and RMS deviation, in that order.

    Raises
    ------
    ValueError
        If the task has no supported normalizer or its RMS deviation is not
        positive.
    """
    normalizer = task.get("normalizer")
    if not isinstance(normalizer, Mapping):
        raise ValueError(f"task {name!r} has no supported normalizer object")
    mean = _number(normalizer.get("mean"), path=f"task {name}.normalizer.mean")
    rmsd = _number(normalizer.get("rmsd"), path=f"task {name}.normalizer.rmsd")
    if rmsd <= 0:
        raise ValueError(f"task {name!r} normalizer.rmsd must be positive")
    return mean, rmsd


def _element_reference(
    task: Mapping[str, Any], *, name: str, max_num_elements: int
) -> tuple[float, ...]:
    """Read one task's float64 elemental reference row.

    Parameters
    ----------
    task : Mapping[str, Any]
        Exported system-energy task definition.
    name : str
        Public task name used in validation errors.
    max_num_elements : int
        Required number of entries in the exported reference row.

    Returns
    -------
    tuple[float, ...]
        Elemental reference energies; an all-zero row when the task omits them.

    Raises
    ------
    ValueError
        If the exported object type, tensor dtype, or row length is unsupported.
    """
    reference = task.get("element_references")
    if reference is None:
        return (0.0,) * max_num_elements
    if not isinstance(reference, Mapping) or reference.get("_target_") != (
        "fairchem.core.modules.normalization.element_references.ElementReferences"
    ):
        raise ValueError(f"task {name!r} has an unsupported element-reference definition")
    values = reference.get("element_references")
    if not isinstance(values, Mapping) or values.get("_target_") not in {
        None,
        "torch.DoubleTensor",
        "torch.float64",
    }:
        raise ValueError(f"task {name!r} element references must be a float64 tensor")
    arguments = values.get("_args_")
    if not isinstance(arguments, list) or len(arguments) != 1:
        raise ValueError(f"task {name!r} element references need one positional array")
    row = arguments[0]
    if not isinstance(row, list) or len(row) != max_num_elements:
        raise ValueError(f"task {name!r} element references must have {max_num_elements} entries")
    return tuple(
        _number(value, path=f"task {name}.element_references[{index}]")
        for index, value in enumerate(row)
    )


def _unused_readout_slots(targets: tuple[str, ...], row_count: int) -> tuple[str, ...]:
    """Pad readout target names to the source head's expert-row count.

    Parameters
    ----------
    targets : tuple[str, ...]
        Sorted unique dataset targets used by public tasks.
    row_count : int
        Number of expert rows in the exported readout weights.

    Returns
    -------
    tuple[str, ...]
        ``targets`` followed by unique placeholder names for unused rows.

    Raises
    ------
    ValueError
        If the public targets require more rows than the source head contains.
    """
    if len(targets) > row_count:
        raise ValueError("source head has fewer expert rows than its unique dataset targets")
    slots = list(targets)
    used = set(slots)
    for row_index in range(len(slots), row_count):
        label = f"__unused_readout_row_{row_index}__"
        while label in used:
            label += "_"
        slots.append(label)
        used.add(label)
    return tuple(slots)


def _head_layout(
    tensors: Mapping[str, torch.Tensor], *, head_mapping: Mapping[str, str]
) -> tuple[int, bool]:
    """Return the source readout row count and whether its weights are shared.

    Parameters
    ----------
    tensors : Mapping[str, torch.Tensor]
        Exported source state tensors.

    Returns
    -------
    tuple[int, bool]
        Native readout row count and whether the source has one shared head.

    Raises
    ------
    ValueError
        If matching weights are absent, have mixed/unsupported layouts, or their
        expert row counts differ.
    """
    expert_weights = [
        tensor
        for name, tensor in tensors.items()
        if name.startswith(_SOURCE_HEAD_PREFIX) and name.endswith(".weights")
    ]
    shared_weights = [
        tensor
        for name, tensor in tensors.items()
        if name.startswith(_SOURCE_HEAD_PREFIX) and name.endswith(".weight")
    ]
    if bool(expert_weights) == bool(shared_weights):
        raise ValueError("source energy head must use one supported readout weight layout")
    if expert_weights:
        if any(tensor.ndim != 3 for tensor in expert_weights):
            raise ValueError("source energy head expert weights must have rank three")
        row_counts = {int(tensor.shape[0]) for tensor in expert_weights}
        if len(row_counts) != 1:
            raise ValueError("source energy head linear layers have inconsistent expert rows")
        row_count = row_counts.pop()
        if row_count != len(head_mapping):
            raise ValueError(
                "source output-head rows do not match the source mapping-key count: "
                f"rows={row_count}, mapping_keys={len(head_mapping)}"
            )
        return row_count, False
    if any(tensor.ndim != 2 for tensor in shared_weights):
        raise ValueError("source shared energy-head weights must have rank two")
    return 1, True


def _derive_config(
    exported: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]
) -> tuple[UMAConfig, dict[str, Any]]:
    """Derive the supported native UMA config and retained source provenance.

    The conversion preserves the exported task order, conditioning and readout
    mappings, task normalization and elemental references, float32 source weights, and
    charge/spin embedding ranges. Unsupported architecture and task metadata are
    rejected before the native state is built.

    Parameters
    ----------
    exported : Mapping[str, Any]
        Metadata envelope produced by the isolated upstream exporter.
    tensors : Mapping[str, torch.Tensor]
        Exported EMA state tensors checked for float32 weights and used to derive
        readout layout.

    Returns
    -------
    tuple[UMAConfig, dict[str, Any]]
        Native configuration and source provenance containing the export schema,
        source digest and class, upstream config, task definitions, and dataset maps.

    Raises
    ------
    ValueError
        If required model, task, mapping, calibration, source dtype, or conditioning
        metadata is missing or unsupported.
    """
    raw_config = exported.get("config")
    if not isinstance(raw_config, Mapping):
        raise ValueError("upstream export is missing its model config")
    validate_source_architecture(exported.get("source_model_config", raw_config))
    validate_source_architecture(raw_config)
    backbone = raw_config.get("backbone")
    heads = raw_config.get("heads")
    if not isinstance(backbone, Mapping) or not isinstance(heads, Mapping):
        raise ValueError("upstream model config requires backbone and heads")
    head_config = heads.get("energyandforcehead")
    if not isinstance(head_config, Mapping):
        raise ValueError("upstream model config has no energyandforcehead")
    head_wrapper = head_config.get("module")

    resolved_backbone_mapping, resolved_head_mapping = source_dataset_mappings(raw_config)
    backbone_mapping = _mapping(
        exported.get("dataset_mapping", resolved_backbone_mapping),
        path="backbone.dataset_mapping",
    )
    head_mapping = _mapping(
        exported.get("head_dataset_mapping", resolved_head_mapping),
        path="heads.energyandforcehead.dataset_mapping",
    )
    if resolved_backbone_mapping != backbone_mapping:
        raise ValueError("exported and configured backbone dataset maps disagree")
    if resolved_head_mapping != head_mapping:
        raise ValueError("exported and configured head dataset maps disagree")
    public_tasks, energy_tasks = _energy_tasks(
        exported.get("tasks"),
        config=raw_config,
        backbone_mapping=backbone_mapping,
        head_mapping=head_mapping,
    )

    conditioning_slots = tuple(sorted(backbone_mapping))
    conditioning_slot_index = {name: index for index, name in enumerate(conditioning_slots)}
    public_to_conditioning = tuple(
        conditioning_slot_index[backbone_mapping[name]] for name in public_tasks
    )

    readout_targets = tuple(sorted(set(head_mapping.values())))
    readout_row_count, shared_head = _head_layout(tensors, head_mapping=head_mapping)
    if (head_wrapper == SUPPORTED_SINGLE_HEAD_WRAPPER) != shared_head:
        if head_wrapper == SUPPORTED_SINGLE_HEAD_WRAPPER:
            raise ValueError("single-head wrapper requires shared rank-two energy-head tensors")
        if head_wrapper == SUPPORTED_MOE_HEAD_WRAPPER:
            raise ValueError("MoE head wrapper requires expert-batched rank-three energy tensors")
        raise ValueError("source energy-head wrapper and tensor layout disagree")
    if shared_head:
        readout_slots = (_SHARED_READOUT_SLOT,)
        public_to_readout = (0,) * len(public_tasks)
    else:
        readout_slots = _unused_readout_slots(readout_targets, readout_row_count)
        readout_target_index = {name: index for index, name in enumerate(readout_targets)}
        public_to_readout = tuple(readout_target_index[head_mapping[name]] for name in public_tasks)

    max_num_elements = _integer(
        backbone.get("max_num_elements"), path="backbone.max_num_elements", minimum=1
    )
    energy_rows = [energy_tasks[name] for name in public_tasks]
    calibration = [
        _normalizer(task, name=name) for name, task in zip(public_tasks, energy_rows, strict=True)
    ]
    output_offsets = tuple(mean for mean, _ in calibration)
    output_scales = tuple(rmsd for _, rmsd in calibration)
    references = tuple(
        _element_reference(task, name=name, max_num_elements=max_num_elements)
        for name, task in zip(public_tasks, energy_rows, strict=True)
    )
    source_embedding = tensors.get("backbone.sphere_embedding.weight")
    if source_embedding is None or not source_embedding.is_floating_point():
        raise ValueError("source has no floating-point sphere-embedding weight")
    for name, tensor in tensors.items():
        if name.startswith("backbone.Jd_"):
            continue
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(f"source weight {name} must use float32; found {tensor.dtype}")

    charge_weight = tensors.get("backbone.charge_embedding.rand_emb.weight")
    spin_weight = tensors.get("backbone.spin_embedding.rand_emb.weight")
    if charge_weight is None or spin_weight is None:
        raise ValueError("source conditioning embeddings must use random charge/spin tables")
    charge_offset, spin_multiplicity_offset = 100, 0
    charge_min = -charge_offset
    charge_max = int(charge_weight.shape[0]) - charge_offset - 1
    spin_multiplicity_min = -spin_multiplicity_offset
    spin_multiplicity_max = int(spin_weight.shape[0]) - spin_multiplicity_offset - 1
    if charge_max < charge_min or spin_multiplicity_max < spin_multiplicity_min:
        raise ValueError("source charge/spin embedding tables do not cover their offsets")

    task_definitions = exported.get("tasks")
    stress_tasks = tuple(
        name
        for task in task_definitions
        if isinstance(task, Mapping)
        and task.get("property") == "stress"
        and task.get("level") == "system"
        for name in _task_dataset_names(task, path="stress task")
        if name in public_tasks
    )
    if len(set(stress_tasks)) != len(stress_tasks):
        raise ValueError("source has duplicate stress task definitions")

    config = UMAConfig(
        element_table_size=max_num_elements,
        sphere_channels=_integer(
            backbone.get("sphere_channels"), path="backbone.sphere_channels", minimum=1
        ),
        hidden_channels=_integer(
            backbone.get("hidden_channels"), path="backbone.hidden_channels", minimum=1
        ),
        num_interactions=_integer(
            backbone.get("num_layers"), path="backbone.num_layers", minimum=1
        ),
        num_experts=_integer(backbone.get("num_experts"), path="backbone.num_experts", minimum=1),
        lmax=_integer(backbone.get("lmax"), path="backbone.lmax"),
        mmax=_integer(backbone.get("mmax"), path="backbone.mmax"),
        num_radial_basis=_integer(
            backbone.get("num_distance_basis"), path="backbone.num_distance_basis", minimum=1
        ),
        cutoff=_number(backbone.get("cutoff"), path="backbone.cutoff"),
        charge_balanced_channels=source_conditioning_defaults(backbone)[1],
        charge_min=charge_min,
        charge_max=charge_max,
        charge_index_offset=charge_offset,
        spin_multiplicity_min=spin_multiplicity_min,
        spin_multiplicity_max=spin_multiplicity_max,
        spin_multiplicity_index_offset=spin_multiplicity_offset,
        coefficient_floor=0.005,
        mole_dropout=_number(backbone.get("moe_dropout", 0.0), path="backbone.moe_dropout"),
        composition_dropout=_number(
            backbone.get("composition_dropout", 0.0), path="backbone.composition_dropout"
        ),
        random_gamma=bool(backbone.get("use_quaternion_wigner", True)),
        task_names=public_tasks,
        default_charge=(0,) * len(public_tasks),
        default_spin_multiplicity=tuple(1 if name == "omol" else 0 for name in public_tasks),
        conditioning_slots=conditioning_slots,
        public_to_conditioning=public_to_conditioning,
        readout_slots=readout_slots,
        public_to_readout=public_to_readout,
        energy_scale=() if all(value == 1.0 for value in output_scales) else output_scales,
        system_energy_offset=()
        if all(value == 0.0 for value in output_offsets)
        else output_offsets,
        self_atomic_energies=references,
        radial_endpoint="include",
        radial_width_coefficient=0.125,
        radial_mlp_hidden_channels=(
            _integer(
                backbone.get("edge_channels", backbone.get("sphere_channels")),
                path="backbone.edge_channels",
                minimum=1,
            ),
            _integer(
                backbone.get("edge_channels", backbone.get("sphere_channels")),
                path="backbone.edge_channels",
                minimum=1,
            ),
        ),
        edge_degree_rescale=5.0,
        normalization_eps=1e-5,
        cutoff_exponent=5,
    )
    provenance = {
        "export_schema_version": exported.get("schema_version"),
        "source_sha256": exported.get("source_sha256"),
        "source_model_class": exported.get("source_model_class"),
        "upstream_model_config": raw_config,
        "source_model_config": exported.get("source_model_config", raw_config),
        "dataset_emb_grad": source_conditioning_defaults(backbone)[0],
        "charge_balanced_channels": list(source_conditioning_defaults(backbone)[1]),
        "shared_energy_head": shared_head,
        "task_definitions": task_definitions,
        "stress_supervised_tasks": list(stress_tasks),
        "backbone_dataset_mapping": backbone_mapping,
        "head_dataset_mapping": head_mapping,
    }
    return config, provenance


def _source_name_to_native(name: str) -> str:
    """Translate one supported UMA source parameter name to its native key.

    Parameters
    ----------
    name : str
        Exported source state key.

    Returns
    -------
    str
        Native key with the source readout prefix, two supported radial MLP
        wrapper paths, and plural weight suffixes mapped to native spellings;
        other names pass through unchanged.
    """
    if name.startswith(_SOURCE_READOUT_PREFIX):
        name = f"{_NATIVE_READOUT_PREFIX}{name[len(_SOURCE_READOUT_PREFIX) :]}"
    for path in _RADIAL_MLP_PATHS:
        name = path.sub(r"\1", name, count=1)
    if name.startswith("backbone.spin_embedding."):
        name = f"backbone.spin_multiplicity_embedding.{name[len('backbone.spin_embedding.') :]}"
    if name.endswith(".weights"):
        return f"{name[: -len('.weights')]}.weight"
    return name


def _discarded_wigner_auxiliary(name: str, tensor: torch.Tensor, *, lmax: int) -> bool:
    """Recognize a supported source Wigner tensor with no native state entry.

    Parameters
    ----------
    name : str
        Exported source state key.
    tensor : torch.Tensor
        Tensor associated with ``name``.
    lmax : int
        Highest angular degree supported by the exported model.

    Returns
    -------
    bool
        Whether the key is a recognized float64 source Wigner auxiliary tensor.

    Raises
    ------
    ValueError
        If a Wigner-prefixed key has an invalid degree, shape, or dtype.
    """
    prefix = "backbone.Jd_"
    if not name.startswith(prefix):
        return False
    suffix = name[len(prefix) :]
    if not suffix.isdigit():
        raise ValueError(f"unrecognized source Wigner auxiliary tensor: {name}")
    degree = int(suffix)
    expected = _UNUSED_WIGNER_SHAPES.get(degree)
    if degree > lmax or expected is None or tuple(tensor.shape) != expected:
        raise ValueError(f"unsupported source Wigner auxiliary tensor: {name}")
    if tensor.dtype != torch.float64:
        raise ValueError(f"source Wigner auxiliary tensor has unexpected dtype: {name}")
    return True


def map_source_state(
    source: Mapping[str, torch.Tensor],
    native_model: UMAModel,
    *,
    conditioning_slots: tuple[str, ...],
    lmax: int,
    dataset_emb_grad: bool = True,
) -> StateMapping:
    """Transfer the complete exported EMA state into the native UMA inventory.

    Each source tensor must map to one native tensor, a packed conditioning row,
    or a recognized source Wigner auxiliary. Only the configured calibration and
    documented native defaults may be reconstructed; any other missing or
    unconsumed key is an error.

    Parameters
    ----------
    source : Mapping[str, torch.Tensor]
        Exported UMA EMA state keyed by upstream parameter name.
    native_model : UMAModel
        Constructed model whose state inventory and parameter trainability define
        the native destination.
    conditioning_slots : tuple[str, ...]
        Ordered source dataset rows used to pack the native conditioning embedding.
    lmax : int
        Maximum supported spherical-harmonic degree for source Wigner auxiliaries.

    Returns
    -------
    StateMapping
        Native state plus consumed-source, mapped-native, reconstructed-native,
        and explicitly discarded-auxiliary key sets.

    Raises
    ------
    ValueError
        If a source name, tensor shape or dtype, conditioning row, native mapping,
        or required inventory entry is unsupported or inconsistent.
    """
    native_model.backbone.dataset_embedding.requires_grad_(dataset_emb_grad)
    native = native_model.state_dict()
    native_parameters = dict(native_model.named_parameters())
    consumed: set[str] = set()
    mapped: set[str] = set()
    discarded: set[str] = set()
    dataset_rows: dict[str, torch.Tensor] = {}
    for source_name, tensor in source.items():
        if _discarded_wigner_auxiliary(source_name, tensor, lmax=lmax):
            discarded.add(source_name)
            consumed.add(source_name)
            continue
        if source_name.startswith(_SOURCE_DATASET_EMBEDDING_PREFIX):
            suffix = source_name[len(_SOURCE_DATASET_EMBEDDING_PREFIX) :]
            if not suffix.endswith(".weight"):
                raise ValueError(f"unsupported source dataset-embedding tensor: {source_name}")
            slot = suffix[: -len(".weight")]
            if not slot or slot not in conditioning_slots or slot in dataset_rows:
                raise ValueError(
                    f"unexpected or duplicate source dataset embedding row: {source_name}"
                )
            if tensor.ndim != 2 or tensor.shape[0] != 1:
                raise ValueError(f"source dataset embedding must have shape (1, C): {source_name}")
            dataset_rows[slot] = tensor
            consumed.add(source_name)
            continue

        native_name = _source_name_to_native(source_name)
        if native_name not in native:
            raise ValueError(f"source tensor has no native mapping: {source_name}")
        if native_name in mapped:
            raise ValueError(f"multiple source tensors map to {native_name}")
        expected = native[native_name]
        mapped_tensor = tensor
        if (
            native_name.startswith(_NATIVE_READOUT_PREFIX)
            and expected.ndim == tensor.ndim + 1
            and tuple(tensor.shape) == tuple(expected.shape[1:])
        ):
            mapped_tensor = tensor.unsqueeze(0).expand_as(expected)
        if tuple(mapped_tensor.shape) != tuple(expected.shape):
            raise ValueError(
                f"shape mismatch for {source_name} -> {native_name}: "
                f"source={tuple(mapped_tensor.shape)}, native={tuple(expected.shape)}"
            )
        if mapped_tensor.dtype != expected.dtype:
            raise ValueError(
                f"dtype mismatch for {source_name} -> {native_name}: "
                f"source={tensor.dtype}, native={expected.dtype}"
            )
        native[native_name] = mapped_tensor.detach().requires_grad_(
            native_parameters[native_name].requires_grad
            if native_name in native_parameters
            else False
        )
        mapped.add(native_name)
        consumed.add(source_name)

    if set(dataset_rows) != set(conditioning_slots):
        raise ValueError(
            "source dataset embedding rows do not match the configured conditioning slots: "
            f"missing={sorted(set(conditioning_slots) - set(dataset_rows))}, "
            f"extra={sorted(set(dataset_rows) - set(conditioning_slots))}"
        )
    dataset_embedding = torch.cat([dataset_rows[slot] for slot in conditioning_slots], dim=0)
    target_embedding_name = "backbone.dataset_embedding.weight"
    target_embedding = native[target_embedding_name]
    if tuple(dataset_embedding.shape) != tuple(target_embedding.shape):
        raise ValueError("packed dataset-embedding table does not match native shape")
    if dataset_embedding.dtype != target_embedding.dtype:
        raise ValueError("packed dataset-embedding table does not match native dtype")
    native[target_embedding_name] = dataset_embedding.detach().requires_grad_(
        native_parameters[target_embedding_name].requires_grad
    )
    mapped.add(target_embedding_name)

    expected_names = set(native)
    reconstructed = expected_names - mapped
    invalid_reconstructed = reconstructed - _RECONSTRUCTED_NATIVE_KEYS
    if invalid_reconstructed:
        raise ValueError(f"native state has unmapped tensors: {sorted(invalid_reconstructed)}")
    required_reconstructed = {
        "energy_head.scale",
        "energy_head.supported_atomic_numbers",
        "energy_head.reference",
    }
    if not required_reconstructed.issubset(reconstructed):
        raise ValueError("native UMA calibration tensors are missing from checkpoint state")
    if consumed != set(source):
        raise ValueError(
            f"source inventory was not fully consumed: {sorted(set(source) - consumed)}"
        )
    return StateMapping(
        state=native,
        consumed_source=frozenset(consumed),
        mapped_native=frozenset(mapped),
        reconstructed_native=frozenset(reconstructed),
        discarded_auxiliary=frozenset(discarded),
    )


def map_export(bundle: ExportBundle, options: Mapping[str, object]) -> ConversionResult:
    """Map an isolated FairChem export to typed UMA construction and state.

    Parameters
    ----------
    bundle : ExportBundle
        Declarative source metadata and CPU tensor state emitted by the isolated
        FairChem worker.
    options : mapping of str to object
        Optional public ``task`` selection; other options are unsupported.

    Returns
    -------
    ConversionResult
        Native UMA construction, mapped/reconstructed canonical tensors,
        parameter trainability, and complete source/target coverage.

    Raises
    ------
    ValueError
        If options, source architecture, task selection, dataset metadata, or
        tensor mappings are unsupported or incomplete.
    RuntimeError
        If the exported source state cannot be fully accounted for.
    """
    unknown = set(options) - {"task"}
    if unknown:
        raise ValueError(f"UMA recipe does not support options: {sorted(unknown)}")
    if bundle.metadata.get("family") != "uma":
        raise ValueError("upstream export is not a UMA checkpoint")
    config, provenance = _derive_config(bundle.metadata, bundle.tensors)
    selected_task = options.get("task")
    if selected_task is not None and selected_task not in config.task_names:
        raise ValueError(f"UMA task is not present in the source export: {selected_task!r}")
    dataset_emb_grad = provenance.get("dataset_emb_grad")
    if type(dataset_emb_grad) is not bool:
        raise ValueError("UMA source dataset_emb_grad must be a boolean")
    construction = UMAConstruction(config=config)
    model = UMAModel.from_construction(construction, device="cpu", validate_inputs=False)
    mapped = map_source_state(
        bundle.tensors,
        model,
        conditioning_slots=config.conditioning_slots,
        lmax=config.lmax,
        dataset_emb_grad=dataset_emb_grad,
    )
    inventory = canonical_model_inventory(model)
    if set(mapped.state) != set(inventory):
        raise ValueError("UMA mapped state differs from canonical target inventory")
    dropped = {
        name: "source Wigner coefficients are regenerated from the native irreps configuration"
        for name in mapped.discarded_auxiliary
    }
    reconstructed_reasons = {
        "energy_head.scale": "derived from exported task normalizers",
        "energy_head.supported_atomic_numbers": "derived from UMAConfig.element_table_size",
        "energy_head.reference": "derived from exported task elemental references",
        "energy_head.graph_offset": "native graph calibration default",
        "backbone.envelope.cutoff": "derived from UMAConfig.cutoff",
        "backbone.envelope.order": "derived from the native UMA envelope definition",
    }
    reconstructed = {name: reconstructed_reasons[name] for name in mapped.reconstructed_native}
    coverage = Coverage(
        consumed_source=mapped.consumed_source - mapped.discarded_auxiliary,
        dropped_source=dropped,
        mapped_target=mapped.mapped_native,
        reconstructed_target=reconstructed,
    )
    parameter_trainability = {
        name: entry["requires_grad"]
        for name, entry in inventory.items()
        if entry["kind"] == "parameter"
    }
    return ConversionResult(
        model_type="uma",
        construction_version=1,
        construction=construction,
        state_dict=mapped.state,
        coverage=coverage,
        parameter_trainability=parameter_trainability,
    )
