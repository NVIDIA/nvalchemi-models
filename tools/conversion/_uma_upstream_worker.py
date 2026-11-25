# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export one trusted FairChem UMA checkpoint into a pickle-free transfer packet."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path

_WORKER_DIRECTORY = str(Path(__file__).resolve().parent)
if _WORKER_DIRECTORY not in sys.path:
    sys.path.insert(0, _WORKER_DIRECTORY)

import torch  # noqa: E402
from _uma_source_metadata import (  # noqa: E402
    SUPPORTED_BACKBONE,
    SUPPORTED_HEAD,
    SUPPORTED_MOE_HEAD_WRAPPER,
    SUPPORTED_SINGLE_HEAD_WRAPPER,
    source_conditioning_defaults,
    source_dataset_mappings,
    validate_source_architecture,
)
from safetensors.torch import save_file  # noqa: E402

_SUPPORTED_BACKBONE = SUPPORTED_BACKBONE
_SUPPORTED_HEAD = SUPPORTED_HEAD
_SUPPORTED_HEAD_WRAPPER = SUPPORTED_MOE_HEAD_WRAPPER
_SUPPORTED_SINGLE_HEAD_WRAPPER = SUPPORTED_SINGLE_HEAD_WRAPPER
_SUPPORTED_ELEMENT_REFERENCES = (
    "fairchem.core.modules.normalization.element_references.ElementReferences"
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest of a checkpoint without loading its contents.

    Parameters
    ----------
    path : pathlib.Path
        Local source checkpoint.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plain(value: object) -> object:
    """Convert supported FairChem metadata values to plain JSON-compatible data.

    Parameters
    ----------
    value : object
        OmegaConf container, mapping, sequence, tensor-like value, dtype, device,
        or JSON scalar from the source checkpoint metadata.

    Returns
    -------
    object
        Recursively converted mapping, list, scalar, or string representation.

    Raises
    ------
    TypeError
        If the value has no supported metadata representation.
    """
    try:
        from omegaconf import OmegaConf
    except ModuleNotFoundError:
        OmegaConf = None
    if OmegaConf is not None and OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, torch.device):
        return str(value)
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    raise TypeError(f"unsupported FairChem export metadata value: {type(value).__name__}")


def _mapping(value: object, *, path: str) -> dict[str, str]:
    """Validate one source dataset-to-conditioning or readout map.

    Parameters
    ----------
    value : object
        Exported dataset mapping to validate.
    path : str
        Configuration path included in validation errors.

    Returns
    -------
    dict[str, str]
        Copy mapping registered source names to registered target rows.

    Raises
    ------
    ValueError
        If the mapping is empty, contains invalid names, or targets an unregistered
        row.
    """
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path} must be a non-empty dataset mapping")
    if any(
        not isinstance(name, str) or not name or not isinstance(target, str) or not target
        for name, target in value.items()
    ):
        raise ValueError(f"{path} must map non-empty dataset names to non-empty names")
    result = dict(value)
    if not set(result.values()).issubset(result):
        raise ValueError(f"{path} targets must name registered dataset rows")
    return result


def _validate_model_id(model_id: object) -> None:
    """Validate that source composition routing uses the supported normalization."""
    if model_id == "UMA-S-1.2":
        raise ValueError("source composition routing must normalize by the number of atoms")


def _validate_supported_architecture(config: object) -> tuple[dict[str, str], dict[str, str]]:
    """Accept only the supported conservative FairChem UMA architecture.

    The check restricts conversion to the eSCN MoE backbone, learned charge/spin
    embeddings, dataset embeddings with source trainability, composition-conditioned
    SO(2) routing, and the extensive conservative energy head. Direct force/stress
    heads and unsupported architecture variants are rejected before tensor export.

    Parameters
    ----------
    config : object
        Source ``model_config`` value.

    Returns
    -------
    tuple[dict[str, str], dict[str, str]]
        Backbone dataset conditioning map and energy-head readout map.

    Raises
    ------
    ValueError
        If the config is malformed or selects an architecture outside this fixed
        conversion contract.
    """
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint model_config must be an object")
    class_overrides = validate_source_architecture(config)
    backbone = config.get("backbone")
    heads = config.get("heads")
    if not isinstance(backbone, Mapping) or not isinstance(heads, Mapping):
        raise ValueError("checkpoint model_config requires backbone and heads objects")
    _validate_model_id(config.get("model_id", backbone.get("model_id")))
    if backbone.get("model") != _SUPPORTED_BACKBONE:
        raise ValueError("only FairChem eSCNMDMoeBackbone checkpoints are supported")
    if backbone.get("ff_type") != "spectral":
        raise ValueError("only the conservative spectral feed-forward branch is supported")
    if backbone.get("act_type") != "gate":
        raise ValueError("only the gated UMA activation branch is supported")
    if bool(backbone.get("direct_forces", False)):
        raise ValueError("direct-force UMA checkpoints are unsupported")
    if bool(backbone.get("direct_stress", False)):
        raise ValueError("direct-stress UMA checkpoints are unsupported")
    if not bool(backbone.get("regress_forces", True)):
        raise ValueError("UMA source checkpoint does not enable conservative force regression")
    if backbone.get("distance_function", "gaussian") != "gaussian":
        raise ValueError("only Gaussian UMA distance bases are supported")
    if backbone.get("norm_type", "rms_norm_sh") != "rms_norm_sh":
        raise ValueError("only spherical RMS normalization is supported")
    if backbone.get("chg_spin_emb_type", "pos_emb") != "rand_emb":
        raise ValueError("only learned random charge/spin embeddings are supported")
    if backbone.get("cs_emb_grad", False) is not True:
        raise ValueError("frozen charge/spin embeddings are unsupported")
    if backbone.get("use_dataset_embedding", True) is not True:
        raise ValueError("UMA source must enable dataset conditioning embeddings")
    if backbone.get("use_composition_embedding", False) is not True:
        raise ValueError("only composition-conditioned MoE routing is supported")
    if backbone.get("use_global_embedding", False) is not False:
        raise ValueError("global-embedding UMA checkpoints are unsupported")
    if backbone.get("use_quaternion_wigner", True) is not True:
        raise ValueError("only the analytic quaternion Wigner branch is supported")
    source_conditioning_defaults(backbone)
    if backbone.get("spin_balanced_channels") not in (None, []):
        raise ValueError("source spin-balanced channels are unsupported")
    if backbone.get("moe_expert_coefficient_norm", "softmax") != "softmax":
        raise ValueError("only softmax-normalized UMA expert routing is supported")
    if backbone.get("moe_type", "so2") != "so2":
        raise ValueError("only SO(2) mixture-of-experts layers are supported")
    if backbone.get("moe_single", False) is not False:
        raise ValueError("single-expert UMA routing is unsupported")
    if backbone.get("moe_layer_type", "pytorch") != "pytorch":
        raise ValueError("only PyTorch-backed UMA expert layers are supported")

    head = heads.get("energyandforcehead")
    if not isinstance(head, Mapping):
        raise ValueError("checkpoint must contain the energyandforcehead configuration")
    normalized_module = (
        class_overrides.get("heads", {})
        .get("energyandforcehead", {})
        .get("module", head.get("module"))
    )
    if normalized_module not in {_SUPPORTED_HEAD_WRAPPER, _SUPPORTED_SINGLE_HEAD_WRAPPER}:
        raise ValueError("only the dataset-specific UMA energy-head wrappers are supported")
    head_kwargs = head.get("head_kwargs", {})
    if not isinstance(head_kwargs, Mapping):
        raise ValueError("energyandforcehead.head_kwargs must be an object")
    if head_kwargs.get("reduce", "sum") != "sum":
        raise ValueError("only extensive sum-reduced UMA energy heads are supported")
    if head_kwargs.get("wrap_property", False):
        raise ValueError("wrapped UMA energy outputs are unsupported")

    backbone_mapping, head_mapping = source_dataset_mappings(config)
    return backbone_mapping, head_mapping


def _validate_tasks(tasks: object) -> list[dict[str, object]]:
    """Convert the checkpoint's nonempty task table to plain metadata records.

    Parameters
    ----------
    tasks : object
        Source ``tasks_config`` sequence.

    Returns
    -------
    list[dict[str, object]]
        JSON-compatible task definitions in their original order.

    Raises
    ------
    ValueError
        If the task table is empty or any task does not convert to a mapping.
    """
    plain_tasks = _plain(tasks)
    if not isinstance(plain_tasks, list) or not plain_tasks:
        raise ValueError("checkpoint tasks_config must be a non-empty sequence")
    result: list[dict[str, object]] = []
    for index, task in enumerate(plain_tasks):
        if not isinstance(task, dict):
            raise ValueError(f"tasks_config[{index}] must be an object")
        result.append(task)
    return result


def export(source: Path, state_output: Path, metadata_output: Path, *, schema_version: int) -> None:
    """Export the trusted UMA EMA state with matching config, tasks, and provenance.

    This worker reads the trusted FairChem checkpoint in the isolated upstream
    environment, validates the supported architecture, and writes detached CPU EMA
    tensors as safetensors. JSON metadata retains the source digest, model config,
    dataset mappings, and task definitions from that same checkpoint.

    Parameters
    ----------
    source : pathlib.Path
        Trusted local FairChem ``MLIPInferenceCheckpoint`` file.
    state_output : pathlib.Path
        Destination for the normalized EMA safetensors state.
    metadata_output : pathlib.Path
        Destination for matching architecture, mapping, task, and source metadata.
    schema_version : int
        Export schema version supplied by the installed conversion driver.

    Raises
    ------
    ValueError
        If the checkpoint is not a supported FairChem UMA checkpoint or its EMA
        state and metadata are malformed.
    """
    source_hash = _sha256(source)
    checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    required = ("model_config", "ema_state_dict", "tasks_config")
    if any(not hasattr(checkpoint, name) for name in required):
        raise ValueError("source is not a FairChem MLIPInferenceCheckpoint")

    original_config = _plain(checkpoint.model_config)
    _validate_model_id(getattr(checkpoint, "model_id", None))
    backbone_mapping, head_mapping = _validate_supported_architecture(original_config)
    config = json.loads(json.dumps(original_config))
    overrides = validate_source_architecture(config)
    head_overrides = overrides.get("heads", {}).get("energyandforcehead", {})
    if head_overrides:
        config["heads"]["energyandforcehead"].update(head_overrides)
    tasks = _validate_tasks(checkpoint.tasks_config)
    ema = checkpoint.ema_state_dict
    if not isinstance(ema, Mapping) or not ema:
        raise ValueError("source EMA state must be a non-empty tensor mapping")
    tensors: dict[str, torch.Tensor] = {}
    for source_name, tensor in ema.items():
        if source_name == "n_averaged":
            continue
        if not isinstance(source_name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("source EMA state must contain named tensors only")
        name = source_name.removeprefix("module.")
        if name in tensors:
            raise ValueError(f"duplicate EMA tensor after prefix normalization: {name}")
        tensors[name] = tensor.detach().cpu().contiguous()
    if not tensors:
        raise ValueError("source EMA state has no model tensors")

    state_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(state_output))
    metadata_output.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "family": "uma",
                "source_model_class": type(checkpoint).__name__,
                "source_sha256": source_hash,
                "config": config,
                "source_model_config": original_config,
                "dataset_mapping": backbone_mapping,
                "head_dataset_mapping": head_mapping,
                "tasks": tasks,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _job_paths(job: object) -> tuple[Path, Path, Path, int]:
    """Validate the shared extraction job and return its fixed output paths."""
    required = {"source", "output_dir", "options", "export_schema_version"}
    if not isinstance(job, Mapping) or set(job) != required:
        raise ValueError(f"extractor job must contain exactly {sorted(required)}")
    source, output_dir = job["source"], job["output_dir"]
    version = job["export_schema_version"]
    if not isinstance(source, str) or not Path(source).is_absolute():
        raise ValueError("extractor source must be an absolute path string")
    if not isinstance(output_dir, str) or not Path(output_dir).is_absolute():
        raise ValueError("extractor output_dir must be an absolute path string")
    if not isinstance(job["options"], Mapping):
        raise ValueError("extractor options must be a JSON object")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError("export_schema_version must be a positive integer")
    directory = Path(output_dir)
    return Path(source), directory / "state.safetensors", directory / "metadata.json", version


def extract(job: dict[str, object]) -> None:
    """Export one verified UMA checkpoint in the selected upstream process.

    Parameters
    ----------
    job : dict[str, object]
        Exact shared extractor job with absolute ``source`` and ``output_dir``
        paths, a JSON-object ``options`` value, and a positive
        ``export_schema_version``.

    Returns
    -------
    None
        Writes the CPU tensor state and JSON construction metadata under
        ``output_dir``.

    Raises
    ------
    ValueError
        If the job or exported UMA configuration/state is unsupported.

    Notes
    -----
    Trusted upstream loading and output errors propagate to the shared conversion
    driver.
    """
    source, state_output, metadata_output, version = _job_paths(job)
    export(source, state_output, metadata_output, schema_version=version)
