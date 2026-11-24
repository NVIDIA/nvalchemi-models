# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export one trusted AIMNetCentral release in its locked environment."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import save_file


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


def export(source: Path, state_output: Path, metadata_output: Path, *, schema_version: int) -> None:
    """Export AIMNetCentral tensors and the construction fields used natively.

    The release is loaded with ``weights_only=True``. Its named tensor state is
    written as safetensors, while the supported Coulomb envelope and element list
    are written to a small JSON metadata file.

    Parameters
    ----------
    source : pathlib.Path
        Trusted local AIMNetCentral release file.
    state_output : pathlib.Path
        Destination for the detached CPU tensor state.
    metadata_output : pathlib.Path
        Destination for the supported model-construction metadata.
    schema_version : int
        Export schema version supplied by the installed conversion driver.

    Raises
    ------
    ValueError
        If the source payload, tensor state, or construction fields are unsupported.
    """
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("AIMNetCentral release must be a mapping")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("AIMNetCentral release must contain a non-empty state_dict")
    tensors = {
        name: value.detach().cpu().contiguous()
        for name, value in state.items()
        if isinstance(name, str) and isinstance(value, torch.Tensor)
    }
    if len(tensors) != len(state):
        raise ValueError("AIMNetCentral state_dict must contain only named tensors")
    envelope = payload.get("coulomb_sr_envelope")
    elements = payload.get("implemented_species")
    if envelope not in {"exp", "cosine"} or not isinstance(elements, list | tuple):
        raise ValueError("AIMNetCentral release has unsupported construction fields")
    state_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(state_output))
    metadata_output.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "family": "aimnet2",
                "source_model_class": "AIMNetCentralRelease",
                "config": {
                    "coulomb_sr_envelope": envelope,
                    "implemented_species": [int(value) for value in elements],
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )


def extract(job: dict[str, object]) -> None:
    """Export one verified AIMNetCentral release in the selected upstream process.

    Parameters
    ----------
    job : dict[str, object]
        Exact shared extractor job with absolute ``source`` and ``output_dir``
        paths, a JSON-object ``options`` value, and a positive
        ``export_schema_version``.

    Returns
    -------
    None
        Writes ``state.safetensors`` and ``metadata.json`` under ``output_dir``.

    Raises
    ------
    ValueError
        If the job fields or the AIMNetCentral source payload are unsupported.

    Notes
    -----
    Source loading and safetensors or metadata write errors propagate to the
    shared conversion driver.
    """
    source, state_output, metadata_output, version = _job_paths(job)
    export(source, state_output, metadata_output, schema_version=version)
