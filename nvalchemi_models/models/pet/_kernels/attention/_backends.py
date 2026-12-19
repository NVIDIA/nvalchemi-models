# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select the PET attention kernels for a CUDA device.

``BACKENDS`` maps each supported CUDA compute capability to a backend
declaration. :func:`backend_for` checks availability and opt-in settings.
:func:`load_backend` loads the runtime named by the selected declaration.

The runtime provides ``core_forward`` and ``core_dx`` for packed token rows,
plus ``unavailable_reason()`` for reporting missing requirements. The
declaration lists supported core modes with the default first. The backward
kernel returns per-head attention bias gradients.

``_ops`` validates inputs, runs the projection GEMMs, and sums the bias
gradients over heads. The backend declaration supplies the fallback GEMM mode.
"""

from __future__ import annotations

__all__ = (
    "BACKENDS",
    "AttentionBackend",
    "attention_backend_unsupported_reason",
    "backend_for",
    "load_backend",
)

import importlib
from functools import lru_cache
from types import ModuleType

import torch

from nvalchemi_models.models.pet._kernels._attention_backend import AttentionBackend
from nvalchemi_models.models.pet._kernels.sm80.backend import (
    ATTENTION_BACKEND as SM80_ATTENTION_BACKEND,
)
from nvalchemi_models.models.pet._kernels.sm90.backend import (
    ATTENTION_BACKEND as SM90_ATTENTION_BACKEND,
)
from nvalchemi_models.models.pet._kernels.sm120.backend import (
    ATTENTION_BACKEND as SM120_ATTENTION_BACKEND,
)

REQUIRED = ("core_forward", "core_dx", "unavailable_reason")

BACKENDS: dict[tuple[int, int], AttentionBackend] = {
    backend.capability: backend
    for backend in (SM80_ATTENTION_BACKEND, SM90_ATTENTION_BACKEND, SM120_ATTENTION_BACKEND)
}


def _capability(device: torch.device | None) -> tuple[int, int]:
    return tuple(torch.cuda.get_device_capability(device))  # type: ignore[return-value]


@lru_cache(maxsize=None)
def _load(module: str) -> ModuleType:
    loaded = importlib.import_module(module)
    missing = [name for name in REQUIRED if not callable(getattr(loaded, name, None))]
    if missing:
        raise RuntimeError(f"{module} does not implement {', '.join(missing)}")
    return loaded


def load_backend(backend: AttentionBackend) -> ModuleType:
    """Load the runtime and check that it provides the required functions."""
    return _load(backend.module)


def attention_backend_unsupported_reason(device: torch.device | None = None) -> str | None:
    """Explain why attention is unavailable on ``device``, or return ``None``."""
    if not torch.cuda.is_available():
        return "fused PET attention needs CUDA"
    if device is not None and torch.device(device).type != "cuda":
        return f"fused PET attention needs a CUDA device, got {device}"
    capability = _capability(device)
    backend = BACKENDS.get(capability)
    if backend is None or not backend.enabled:
        supported = ", ".join(f"sm{m}{n}" for (m, n), b in sorted(BACKENDS.items()) if b.enabled)
        reason = (
            f"fused PET attention has no backend for sm{capability[0]}{capability[1]} "
            f"(supported: {supported})"
        )
        if backend is not None:
            reason += f"; set {backend.opt_in}=1 to enable the opt-in {backend.name}"
        return reason
    return load_backend(backend).unavailable_reason()


def backend_for(device: torch.device | None = None) -> AttentionBackend:
    """Return the backend for ``device`` or raise with the reason it is unavailable."""
    reason = attention_backend_unsupported_reason(device)
    if reason is not None:
        raise RuntimeError(reason)
    return BACKENDS[_capability(device)]
