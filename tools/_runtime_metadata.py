# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime and accelerator identity for qualification and benchmarking."""

from __future__ import annotations

import csv
import importlib.metadata
import io
import subprocess
import sys
from typing import Any

import torch


def torch_runtime_versions() -> dict[str, str]:
    """Read the active PyTorch build and its CUDA runtime version."""
    return {"torch": str(torch.__version__), "cuda_runtime": torch.version.cuda or "unavailable"}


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
    versions = {"python": sys.version.split()[0], **torch_runtime_versions()}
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
