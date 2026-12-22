# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact capability selection for MACE-owned optimized kernels."""

from dataclasses import dataclass
from functools import cache
from typing import Literal

import torch

from nvalchemi_models._kernels.fastf32.registry import SM80, SM90, load_backend_spec

_BACKEND_MODULES = {
    SM80: "nvalchemi_models.models.mace._kernels.sm80.backend",
    SM90: "nvalchemi_models.models.mace._kernels.sm90.backend",
}

INDEXED_SKIP_SM80 = "mace_bf16x6_indexed_skip_sm80"
INDEXED_SKIP_SM90 = "mace_bf16x6_indexed_skip_sm90"
EXACT_K64_SM80 = "mace_bf16x6_exact_k64_hmma_cpasync_sm80"
EXACT_K64_SM90 = "mace_bf16x6_exact_k64_rs_wgmma_sm90"


@dataclass(frozen=True, slots=True)
class MACEBackend:
    """Telemetry and lazy module paths for a qualified MACE target."""

    capability: tuple[int, int]
    name: Literal["sm80", "sm90"]
    indexed_skip_name: str
    indexed_skip_module: str
    exact_k64_name: str
    exact_k64_module: str


def supports_capability(capability: tuple[int, int]) -> bool:
    return capability in _BACKEND_MODULES


@cache
def get_backend_for_capability(capability: tuple[int, int]) -> MACEBackend:
    return load_backend_spec(capability, _BACKEND_MODULES, MACEBackend)


def query_capability(device: torch.device, *, operation: str) -> tuple[int, int]:
    """Query CUDA without importing device kernels; retain operation diagnostics."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"{operation} requires a CUDA device")
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception as error:
        raise RuntimeError(f"{operation} could not query the CUDA device capability") from error
    return int(major), int(minor)


def require_backend(capability: tuple[int, int], *, operation: str) -> MACEBackend:
    if not supports_capability(capability):
        major, minor = capability
        raise RuntimeError(
            f"{operation} supports only exact SM80 and SM90 devices; found sm_{major}{minor}"
        )
    return get_backend_for_capability(capability)
