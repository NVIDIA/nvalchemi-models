# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Pure metadata checks shared by the UMA recipe and upstream extractor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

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
_SUPPORTED_HEAD_WRAPPERS = {SUPPORTED_SINGLE_HEAD_WRAPPER, SUPPORTED_MOE_HEAD_WRAPPER}


def _get(value: object, key: str, default: object = None) -> object:
    """Read a named field from either a mapping or an attribute record."""
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def validate_source_architecture(config: object) -> dict[str, object]:
    """Validate supported UMA classes and produce only known path overrides.

    Parameters
    ----------
    config : object
        Mapping-like or attribute-backed checkpoint model configuration with
        ``backbone`` and ``heads.energyandforcehead`` entries.

    Returns
    -------
    dict[str, object]
        Empty mapping for canonical paths, or a head-only override mapping for
        the explicitly supported PUMA-to-UMA class-path translations.

    Raises
    ------
    ValueError
        If required entries are missing or identify an unsupported backbone,
        energy-head wrapper, or head class.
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
    """Read supported dataset-embedding and charge-channel settings.

    Parameters
    ----------
    backbone : object
        Mapping-like or attribute-backed UMA backbone configuration.

    Returns
    -------
    tuple[bool, tuple[int, ...]]
        Dataset-embedding gradient flag and the supported charge-balanced
        channel indices, with absent channels represented by an empty tuple.

    Raises
    ------
    ValueError
        If the gradient flag is not boolean or the channel declaration is not
        one of the supported empty or ``(0, 1, 2)`` values.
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
    """Validate an explicit source-dataset to registered-row mapping."""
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
    """Build an identity mapping from a unique ordered dataset-name list."""
    if not isinstance(value, Sequence) or isinstance(value, str) or not value:
        raise ValueError(f"{path} must contain dataset names")
    names = tuple(value)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{path} must contain non-empty dataset names")
    if len(set(names)) != len(names):
        raise ValueError(f"{path} must contain unique dataset names")
    return {name: name for name in names}


def source_dataset_mappings(config: object) -> tuple[dict[str, str], dict[str, str]]:
    """Resolve conditioning and readout dataset maps from source config forms.

    Parameters
    ----------
    config : object
        Mapping-like or attribute-backed UMA model configuration with backbone
        and energy-and-force-head dataset declarations.

    Returns
    -------
    tuple[dict[str, str], dict[str, str]]
        Backbone conditioning map and readout-head map, each mapping source names
        to registered dataset rows.

    Raises
    ------
    ValueError
        If a section supplies both mapping and list forms, omits a required list,
        or declares invalid/unknown target rows.
    """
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


def qualification_source_provenance(provenance: Mapping[str, object]) -> dict[str, object]:
    """Read UMA source identity from the current shared conversion record.

    The shared conversion driver owns the source path and digest. Declarative
    exporter metadata is checked against the recorded export envelope, but its
    embedded digest never replaces the driver's digest.

    Parameters
    ----------
    provenance : mapping of str to object
        Native checkpoint provenance containing the shared conversion record.

    Returns
    -------
    dict[str, object]
        Normalized source digest, model class and export schema version from
        shared conversion provenance, or an empty mapping when it is absent.

    Raises
    ------
    ValueError
        If current shared conversion fields are malformed or disagree with the
        declarative exporter metadata.
    """
    conversion = provenance.get("conversion")
    if not isinstance(conversion, Mapping):
        return {}
    source = conversion.get("source")
    export = conversion.get("export")
    if not isinstance(source, Mapping) or not isinstance(export, Mapping):
        raise ValueError("UMA conversion provenance is missing source or export identity")
    source_sha256 = source.get("sha256")
    source_model_class = export.get("source_model_class")
    schema_version = export.get("schema_version")
    metadata = export.get("metadata")
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdef" for character in source_sha256)
    ):
        raise ValueError("UMA conversion provenance has an invalid source digest")
    if not isinstance(source_model_class, str) or not source_model_class.strip():
        raise ValueError("UMA conversion provenance has no source model class")
    if type(schema_version) is not int or schema_version < 1:
        raise ValueError("UMA conversion provenance has an invalid export schema version")
    if not isinstance(metadata, Mapping):
        raise ValueError("UMA conversion provenance has no declarative export metadata")
    if metadata.get("schema_version") != schema_version:
        raise ValueError("UMA export metadata schema differs from its provenance envelope")
    if metadata.get("source_model_class") != source_model_class:
        raise ValueError("UMA export metadata class differs from its provenance envelope")
    metadata_digest = metadata.get("source_sha256")
    if metadata_digest is not None and metadata_digest != source_sha256:
        raise ValueError("UMA exporter digest differs from the driver-verified source digest")
    return {
        "source_sha256": source_sha256,
        "source_model_class": source_model_class,
        "export_schema_version": schema_version,
    }


def stress_supervised_tasks(
    provenance: Mapping[str, object], *, public_tasks: Sequence[str]
) -> tuple[str, ...]:
    """Resolve public tasks supervised by system-level source stress labels.

    Parameters
    ----------
    provenance : mapping of str to object
        Current shared conversion provenance containing declarative export task
        metadata.
    public_tasks : sequence of str
        Task names exposed by the native UMA construction.

    Returns
    -------
    tuple[str, ...]
        Ordered unique public task names with system-level stress supervision.
        Missing task declarations produce an empty tuple.

    Raises
    ------
    ValueError
        If task metadata is malformed or repeats a stress task.
    """
    conversion = provenance.get("conversion")
    export = conversion.get("export") if isinstance(conversion, Mapping) else None
    metadata = export.get("metadata") if isinstance(export, Mapping) else None
    tasks = metadata.get("tasks") if isinstance(metadata, Mapping) else None
    if tasks is None:
        # Keep identity admission ahead of the supervision gate. An absent task
        # declaration yields no qualified stress tasks and is rejected by the
        # existing UMA qualification prerequisite after its identity report has
        # been written.
        return ()
    if not isinstance(tasks, list):
        raise ValueError("UMA checkpoint provenance task definitions are invalid")
    supervised = tuple(
        name
        for task in tasks
        if isinstance(task, Mapping)
        and task.get("property") == "stress"
        and task.get("level") == "system"
        for name in _task_datasets(task)
        if name in public_tasks
    )
    if len(set(supervised)) != len(supervised):
        raise ValueError("UMA source has duplicate stress task definitions")
    return supervised


def _task_datasets(task: Mapping[str, object]) -> tuple[str, ...]:
    """Return nonempty dataset names from one declarative source task.

    Raises
    ------
    ValueError
        If ``datasets`` is absent, empty, or contains invalid names.
    """
    datasets = task.get("datasets")
    if (
        not isinstance(datasets, list)
        or not datasets
        or any(not isinstance(name, str) or not name for name in datasets)
    ):
        raise ValueError("UMA source task datasets must contain non-empty names")
    return tuple(datasets)
