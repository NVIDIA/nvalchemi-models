# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared internal values for family capacity-benchmark adapters."""

from __future__ import annotations

import copy
import csv
import importlib.metadata
import io
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import torch


class EFSResult(NamedTuple):
    """Benchmark-only energy, force, and stress result.

    This remains tuple-compatible for the existing timing closures while giving
    the three positional outputs one shared, named contract.  It is not part of
    the public model API; predictors continue to return requested-output maps.

    Attributes
    ----------
    energy : torch.Tensor
        Per-structure energy values returned by the predictor.
    forces : torch.Tensor or None
        Cartesian force values, or ``None`` when forces were not requested.
    stress : torch.Tensor or None
        Stress values, or ``None`` when stress was not requested.
    """

    energy: torch.Tensor
    forces: torch.Tensor | None
    stress: torch.Tensor | None


def efs_result(outputs: Mapping[str, torch.Tensor]) -> EFSResult:
    """Adapt one native predictor mapping to the benchmark result contract.

    Parameters
    ----------
    outputs : Mapping[str, torch.Tensor]
        Native predictor outputs keyed by ``energy``, ``forces``, and ``stress``;
        energy is required and the other requested quantities are optional.

    Returns
    -------
    EFSResult
        Named energy, force, and stress tensors in the benchmark's tuple-compatible
        result structure.
    """
    return EFSResult(outputs["energy"], outputs.get("forces"), outputs.get("stress"))


def finite_flat(value: torch.Tensor, name: str) -> list[float]:
    """Detach one observable to a flat finite JSON-compatible list.

    Parameters
    ----------
    value : torch.Tensor
        Observable tensor to serialize.
    name : str
        Observable name used in validation errors.

    Returns
    -------
    list[float]
        Flattened values copied to CPU as Python floats.

    Raises
    ------
    ValueError
        If the tensor is empty or contains non-finite values.
    """
    flat = value.detach().reshape(-1)
    if flat.numel() == 0 or not bool(torch.isfinite(flat).all()):
        raise ValueError(f"{name} is missing or non-finite")
    return [float(item) for item in flat.cpu().tolist()]


def runtime_versions(device: str | None = None) -> dict[str, str]:
    """Capture runtime and accelerator identity for interpreting a benchmark row.

    Parameters
    ----------
    device : str or None, optional
        Requested Torch device. A CUDA device is resolved through its logical
        Torch properties and its UUID is used to query driver metadata. If
        omitted, metadata covers all GPUs reported by ``nvidia-smi``.

    Returns
    -------
    dict[str, str]
        Python, PyTorch, CUDA runtime, optional package, and available GPU/driver
        version strings. Unavailable package or GPU metadata is reported as
        ``"unavailable"``. Device metadata is best-effort and does not prevent
        producing a result row.
    """
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda or "unavailable",
    }
    for package in ("jax", "warp-lang", "cuequivariance", "cuequivariance-torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    versions.update(gpu_name="unavailable", gpu_uuid="unavailable", cuda_driver="unavailable")
    if device is None:
        try:
            # Fixed diagnostic argv uses the driver-installed nvidia-smi; no shell is involved.
            completed = subprocess.run(  # noqa: S603, S607
                [  # noqa: S607
                    "nvidia-smi",
                    "--query-gpu=name,uuid,driver_version",
                    "--format=csv,noheader",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if completed.returncode != 0:
                return versions
            parsed = list(csv.reader(io.StringIO(completed.stdout or "")))
            entries = [tuple(part.strip() for part in row) for row in parsed if row]
            if not entries or any(len(item) != 3 for item in entries):
                return versions
            versions["gpu_name"] = ";".join(item[0] for item in entries)
            versions["gpu_uuid"] = ";".join(item[1] for item in entries)
            versions["cuda_driver"] = ";".join(item[2] for item in entries)
        except Exception:  # noqa: BLE001
            return versions
        return versions

    try:
        requested = torch.device(device)
        if requested.type != "cuda" or not torch.cuda.is_available():
            return versions
        logical_index = torch.cuda.current_device() if requested.index is None else requested.index
        properties = torch.cuda.get_device_properties(logical_index)
        name = _metadata_text(getattr(properties, "name", None))
        uuid = _metadata_text(getattr(properties, "uuid", None))
        if name is not None:
            versions["gpu_name"] = name
        if uuid is None:
            return versions
        versions["gpu_uuid"] = uuid

        # Query by Torch's UUID identity; visible logical ordinals need not equal
        # driver ordinals when CUDA visibility has been reordered.
        completed = subprocess.run(  # noqa: S603, S607
            [  # noqa: S607
                "nvidia-smi",
                "--query-gpu=uuid,driver_version",
                "--format=csv,noheader",
                "--id",
                uuid,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if completed.returncode != 0:
            return versions
        rows = list(csv.reader(io.StringIO(completed.stdout or "")))
        parsed = [tuple(part.strip() for part in row) for row in rows if row]
        if len(parsed) != 1 or len(parsed[0]) != 2:
            return versions
        returned_uuid, driver_version = parsed[0]
        if returned_uuid.casefold() != uuid.casefold():
            return versions
        driver = _metadata_text(driver_version)
        if driver is not None:
            versions["cuda_driver"] = driver
    except Exception:  # noqa: BLE001
        # Runtime metadata is diagnostic only; it must never hide a benchmark
        # failure or prevent its row from being written.
        return versions
    return versions


def _metadata_text(value: Any) -> str | None:
    """Return non-empty metadata as text, tolerating byte-valued Torch UUIDs."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).strip() if value is not None else ""
    if not text or text.casefold() in {"none", "n/a", "unavailable"}:
        return None
    return text


def _time_cuda(
    device: torch.device,
    run: Callable[[], Any],
    reset: Callable[[], None],
    atom_count: int,
    timing: Mapping[str, Any],
) -> dict[str, Any]:
    """Warm then time calls in milliseconds on the requested device's current stream.

    ``reset`` runs before each warmup and sample, outside the recorded interval.
    Sampling stops only after both configured minima are met.
    """
    device = torch.device(device)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        for _ in range(int(timing["warmups"])):
            reset()
            run()

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        samples: list[float] = []
        elapsed_ms = 0.0
        minimum_samples = int(timing["samples"])
        minimum_elapsed_ms = float(timing.get("min_elapsed_ms", 0))
        while len(samples) < minimum_samples or elapsed_ms < minimum_elapsed_ms:
            reset()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            run()
            end.record(stream)
            torch.cuda.synchronize(device)
            sample_ms = float(start.elapsed_time(end))
            samples.append(sample_ms)
            elapsed_ms += sample_ms

        peak = torch.cuda.max_memory_allocated(device)
    median = float(statistics.median(samples))
    return {
        "samples_ms": samples,
        "median_ms": median,
        "throughput_atoms_per_s": atom_count * 1000.0 / median,
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak,
        "incremental_allocated_bytes": max(0, peak - baseline),
    }


def capture_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    state_device: torch.device | str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Capture model and optimizer state before an independent training point.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose current parameters and buffers define the pristine state.
    optimizer : torch.optim.Optimizer
        Optimizer whose current state is captured with the model.
    state_device : torch.device or str or None, optional
        Device for copied tensors. ``None`` preserves the tensors' current devices.

    Returns
    -------
    tuple[dict[str, torch.Tensor], dict[str, object]]
        Deep copies of the model and optimizer state dictionaries, respectively.
    """
    if state_device is None:
        return copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())

    def copy_to(value: object) -> object:
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=state_device, copy=True)
        if isinstance(value, dict):
            return {key: copy_to(item) for key, item in value.items()}
        if isinstance(value, list):
            return [copy_to(item) for item in value]
        if isinstance(value, tuple):
            return tuple(copy_to(item) for item in value)
        return copy.deepcopy(value)

    source_model_state = model.state_dict()
    model_state = type(source_model_state)()
    for key, value in source_model_state.items():
        model_state[key] = copy_to(value)
    metadata = getattr(source_model_state, "_metadata", None)
    if metadata is not None:
        model_state._metadata = copy.deepcopy(metadata)
    optimizer_state = copy_to(optimizer.state_dict())
    return model_state, optimizer_state


def restore_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    model_state: dict[str, torch.Tensor],
    optimizer_state: dict[str, object],
    *,
    copy_model_state: bool = True,
) -> None:
    """Restore captured state without allowing optimizer updates to mutate snapshots.

    Parameters
    ----------
    model : torch.nn.Module
        Model to restore.
    optimizer : torch.optim.Optimizer
        Optimizer to restore.
    model_state : dict[str, torch.Tensor]
        Snapshot previously captured from the model.
    optimizer_state : dict[str, object]
        Snapshot previously captured from the optimizer.
    copy_model_state : bool, optional
        Deep-copy the model snapshot before passing it to ``load_state_dict``.
        Set false to avoid that preliminary deep copy; ``load_state_dict`` still
        copies values into the model. Optimizer state is always deep-copied before
        loading so subsequent updates cannot mutate the captured snapshot.
    """
    model.load_state_dict(copy.deepcopy(model_state) if copy_model_state else model_state)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))


def progress(message: str) -> None:
    """Report live benchmark state on stderr without changing JSONL or child output.

    Parameters
    ----------
    message : str
        Progress text to prefix and write as one flushed stderr line.
    """
    print(f"[capacity] {message}", file=sys.stderr, flush=True)


def request_label(request: Mapping[str, Any]) -> str:
    """Format model, implementation, mode, and atom-count progress identity.

    Parameters
    ----------
    request : collections.abc.Mapping[str, Any]
        Point request or result mapping.

    Returns
    -------
    str
        Compact human-readable identity, using fallback labels for missing fields.
    """
    implementation = request.get("implementation", "unknown")
    if implementation == "upstream":
        implementation = "upstream reference"
    elif implementation == "native":
        implementation = "native candidate"
    return (
        f"model={request.get('model', 'unknown')} "
        f"{implementation} {request.get('mode', 'unknown')} "
        f"atoms={request.get('atom_count', 'n/a')}"
    )
