# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared, lightweight handling for FairChem UMA source checkpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SUPPORTED_BACKBONE = "fairchem.core.models.uma.escn_moe.eSCNMDMoeBackbone"
SUPPORTED_HEAD = "fairchem.core.models.uma.escn_md.MLP_EFS_Head"
SUPPORTED_SINGLE_HEAD_WRAPPER = "fairchem.core.models.uma.escn_moe.DatasetSpecificSingleHeadWrapper"
SUPPORTED_MOE_HEAD_WRAPPER = "fairchem.core.models.uma.escn_moe.DatasetSpecificMoEWrapper"
_HEAD_PATH_TRANSLATIONS = {
    "fairchem.core.models.puma.escn_moe.DatasetSpecificSingleHeadWrapper": (
        SUPPORTED_SINGLE_HEAD_WRAPPER
    ),
    "fairchem.core.models.puma.escn_md.MLP_EFS_Head": SUPPORTED_HEAD,
}
_SUPPORTED_HEAD_WRAPPERS = {
    SUPPORTED_SINGLE_HEAD_WRAPPER,
    SUPPORTED_MOE_HEAD_WRAPPER,
}


def _get(value: object, key: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def source_model_config(checkpoint: object) -> object:
    """Return a checkpoint's model configuration without loading a predictor."""
    if not hasattr(checkpoint, "model_config"):
        raise ValueError("source is not a FairChem MLIPInferenceCheckpoint")
    return checkpoint.model_config


def validate_source_architecture(config: object) -> dict[str, object]:
    """Validate original source class paths and return only required overrides.

    Class paths are checked before this function produces any compatibility
    override. The returned mapping is intended for FairChem's in-memory config
    merge; the source checkpoint is never rewritten.
    """
    backbone = _get(config, "backbone")
    heads = _get(config, "heads")
    if not isinstance(backbone, Mapping) and not hasattr(backbone, "get"):
        raise ValueError("checkpoint model_config requires a backbone object")
    if not isinstance(heads, Mapping) and not hasattr(heads, "get"):
        raise ValueError("checkpoint model_config requires a heads object")
    backbone_class = _get(backbone, "model")
    if backbone_class != SUPPORTED_BACKBONE:
        raise ValueError(f"unsupported UMA backbone class: {backbone_class!r}")
    head = _get(heads, "energyandforcehead")
    if head is None:
        raise ValueError("checkpoint must contain the energyandforcehead configuration")
    original_module = _get(head, "module")
    original_head = _get(head, "head_cls")
    normalized_module = _HEAD_PATH_TRANSLATIONS.get(original_module, original_module)
    normalized_head = _HEAD_PATH_TRANSLATIONS.get(original_head, original_head)
    if normalized_module not in _SUPPORTED_HEAD_WRAPPERS:
        raise ValueError(f"unsupported UMA energy-head wrapper class: {original_module!r}")
    if normalized_head != SUPPORTED_HEAD:
        raise ValueError(f"unsupported UMA energy-head class: {original_head!r}")

    head_overrides = {}
    if normalized_module != original_module:
        head_overrides["module"] = normalized_module
    if normalized_head != original_head:
        head_overrides["head_cls"] = normalized_head
    if not head_overrides:
        return {}
    return {"heads": {"energyandforcehead": head_overrides}}


def source_conditioning_defaults(backbone: object) -> tuple[bool, tuple[int, ...]]:
    """Resolve source trainability and charge-channel defaults.

    FairChem defaults an absent dataset embedding gradient flag to false and an
    absent or null charge-balanced channel list to no correction.
    """
    dataset_emb_grad = _get(backbone, "dataset_emb_grad", False)
    if not isinstance(dataset_emb_grad, bool):
        raise ValueError("backbone.dataset_emb_grad must be a boolean")
    channels = _get(backbone, "charge_balanced_channels")
    if channels is None:
        return dataset_emb_grad, ()
    if not isinstance(channels, Sequence) or isinstance(channels, str):
        raise ValueError("backbone.charge_balanced_channels must be null or a channel list")
    result = tuple(channels)
    if result not in ((), (0, 1, 2)) or any(
        not isinstance(channel, int) or isinstance(channel, bool) for channel in result
    ):
        raise ValueError("only charge_balanced_channels=[] or [0, 1, 2] are supported")
    return dataset_emb_grad, result


def _validated_map(value: object, *, path: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path} must be a non-empty dataset mapping")
    result = dict(value)
    if any(
        not isinstance(name, str) or not name or not isinstance(target, str) or not target
        for name, target in result.items()
    ):
        raise ValueError(f"{path} must map non-empty dataset names to non-empty names")
    if not set(result.values()).issubset(result):
        raise ValueError(f"{path} targets must name registered dataset rows")
    return result


def _identity_map(value: object, *, path: str) -> dict[str, str]:
    if not isinstance(value, Sequence) or isinstance(value, str) or not value:
        raise ValueError(f"{path} must contain dataset names")
    names = tuple(value)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{path} must contain non-empty dataset names")
    if len(set(names)) != len(names):
        raise ValueError(f"{path} must contain unique dataset names")
    return {name: name for name in names}


def source_dataset_mappings(config: object) -> tuple[dict[str, str], dict[str, str]]:
    """Resolve source conditioning and readout rows from mappings or name lists."""
    backbone = _get(config, "backbone")
    heads = _get(config, "heads")
    head = _get(heads, "energyandforcehead")
    if head is None:
        raise ValueError("checkpoint must contain the energyandforcehead configuration")

    backbone_mapping = _get(backbone, "dataset_mapping")
    backbone_list = _get(backbone, "dataset_list")
    if backbone_mapping is not None and backbone_list is not None:
        raise ValueError("backbone cannot provide both dataset_mapping and dataset_list")
    if backbone_mapping is None:
        backbone_mapping = _identity_map(backbone_list, path="backbone.dataset_list")
    else:
        backbone_mapping = _validated_map(backbone_mapping, path="backbone.dataset_mapping")

    head_mapping = _get(head, "dataset_mapping")
    dataset_names = _get(head, "dataset_names")
    if head_mapping is not None and dataset_names is not None:
        raise ValueError("energyandforcehead cannot provide both dataset_mapping and dataset_names")
    if head_mapping is None:
        head_mapping = _identity_map(dataset_names, path="heads.energyandforcehead.dataset_names")
    else:
        head_mapping = _validated_map(head_mapping, path="heads.energyandforcehead.dataset_mapping")
    return backbone_mapping, head_mapping


def source_predictor_configuration(
    checkpoint_path: str | Path,
) -> tuple[dict[str, object], bool, tuple[int, ...]]:
    """Resolve source overrides/defaults from mmap metadata before prediction."""
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    config = source_model_config(checkpoint)
    backbone = _get(config, "backbone")
    dataset_emb_grad, charge_balanced_channels = source_conditioning_defaults(backbone)
    overrides = validate_source_architecture(config)
    backbone_overrides = {
        "dataset_emb_grad": dataset_emb_grad,
        "charge_balanced_channels": list(charge_balanced_channels),
    }
    if "backbone" in overrides:
        overrides["backbone"] = {**overrides["backbone"], **backbone_overrides}
    else:
        overrides["backbone"] = backbone_overrides
    return overrides, dataset_emb_grad, charge_balanced_channels


def _task_value(task: object, name: str) -> object:
    if isinstance(task, Mapping):
        return task.get(name)
    return getattr(task, name, None)


def source_tasks_for_dataset(
    tasks: Mapping[str, object] | Sequence[object],
    dataset: str,
    properties: Sequence[str] = ("energy", "forces", "stress"),
) -> dict[str, object]:
    """Resolve exactly one FairChem task per requested dataset property."""
    expected_levels = {"energy": "system", "forces": "atom", "stress": "system"}
    values = tuple(tasks.values()) if isinstance(tasks, Mapping) else tuple(tasks)
    result: dict[str, object] = {}
    for property_name in properties:
        try:
            expected_level = expected_levels[property_name]
        except KeyError as error:
            raise ValueError(f"unsupported UMA source property: {property_name!r}") from error
        matches = [
            task
            for task in values
            if _task_value(task, "property") == property_name
            and dataset in (_task_value(task, "datasets") or ())
            and _task_value(task, "level") == expected_level
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one {expected_level!r}-level {property_name!r} task for dataset "
                f"{dataset!r}, found {len(matches)}"
            )
        result[property_name] = matches[0]
    return result


def select_source_outputs(
    outputs: Mapping[str, Any], tasks: Mapping[str, object]
) -> dict[str, Any]:
    """Select per-property values from a FairChem prediction dictionary."""
    selected = {}
    for property_name, task in tasks.items():
        task_name = _task_value(task, "name")
        key = task_name if task_name in outputs else property_name
        if key not in outputs:
            raise ValueError(f"FairChem prediction omitted task {task_name!r}")
        selected[property_name] = outputs[key]
    return selected


def physical_source_outputs(
    output: Mapping[str, Any], data: Any, tasks: Mapping[str, object]
) -> dict[str, Any]:
    """Undo source task normalization and references without detaching gradients."""
    physical = {}
    for property_name, task in tasks.items():
        task_name = _task_value(task, "name")
        task_property = _task_value(task, "property")
        task_output = output.get(task_name)
        if not isinstance(task_output, Mapping) or task_property not in task_output:
            raise ValueError(f"FairChem model omitted {task_name}.{task_property}")
        value = _task_value(task, "normalizer").denorm(task_output[task_property])
        references = _task_value(task, "element_references")
        if references is not None:
            value = references.undo_refs(data, value)
        physical[property_name] = value
    return physical


def freeze_source_dataset_embedding(model: Any, *, trainable: bool) -> None:
    """Set source dataset-embedding trainability after broad model toggles."""
    backbone = getattr(model, "backbone", None)
    if backbone is None and hasattr(model, "module"):
        backbone = getattr(model.module, "backbone", None)
    embedding = getattr(backbone, "dataset_embedding", None)
    if embedding is None:
        raise ValueError("source model has no dataset embedding")
    embedding.requires_grad_(trainable)
