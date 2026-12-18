# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime evidence shared by the AIMNet2 qualifier and capacity adapter."""

from __future__ import annotations

import importlib.metadata
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import torch

from tools._runtime_metadata import torch_runtime_versions

if TYPE_CHECKING:
    from nvalchemi_models.execution import _PreparedExecution

AIMNet2ExecutionMode = Literal["canonical", "optimized"]

_CUTE_OP_PREFIX = "nvalchemi_models::aimnet2_cute_"
_WARP_CONV_ADJOINT = "nvalchemi_models::conv_sv_2d_sp_bwd"
_WARP_CONV_OPS = {"nvalchemi_models::conv_sv_2d_sp_fwd", _WARP_CONV_ADJOINT}
_PORTABLE_INTERACTION_OP = "nvalchemi_models::aimnet2_portable_interaction_input"
_COMPILER_ENVIRONMENT = (
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCHINDUCTOR_FORCE_DISABLE_CACHES",
    "TORCHINDUCTOR_FX_GRAPH_CACHE",
    "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE",
    "TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE",
    "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE",
    "TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE",
    "TRITON_CACHE_DIR",
    "TRITON_CACHE_MANAGER",
    "TRITON_HOME",
    "TRITON_OVERRIDE_ARCH",
    "TRITON_KERNEL_OVERRIDE",
    "TRITON_MOCK_PTX_VERSION",
    "TRITON_PTXAS_PATH",
    "TRITON_PTXAS_BLACKWELL_PATH",
    "TRITON_REMOTE_CACHE_BACKEND",
    "PTXAS_OPTIONS",
    "DISABLE_PTXAS_OPT",
    "WARP_CACHE_PATH",
    "CUTE_DSL_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "CUDA_CACHE_DISABLE",
)


class AIMNet2RouteUnavailable(RuntimeError):
    """The selected device has no AIMNet2 optimized route."""


def prepare_aimnet2_execution(
    model: torch.nn.Module, *, mode: AIMNet2ExecutionMode
) -> _PreparedExecution:
    """Translate the runtime's unsupported-device condition for tool callers."""
    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.models.aimnet2._cute._dispatch import (
        _AIMNet2OptimizedRouteUnavailable,
    )

    try:
        return prepare_execution(model, mode=mode, state="specialized")
    except _AIMNet2OptimizedRouteUnavailable as error:
        if mode != "optimized":
            raise
        raise AIMNet2RouteUnavailable(str(error)) from error


def _validate_selection(selected: tuple[str, ...], mode: AIMNet2ExecutionMode) -> None:
    if (mode, selected) not in (("canonical", ()), ("optimized", ("cute", "cute"))):
        raise ValueError(f"unexpected AIMNet2 implementation selection for {mode}: {selected!r}")


def configured_interaction_input(
    model_variant: str, selected: tuple[str, ...], *, mode: AIMNet2ExecutionMode
) -> str | None:
    """Describe the prepared NSE layout independently of any replay fallback."""
    _validate_selection(selected, mode)
    if model_variant == "aimnet2-nse":
        return "norms_first" if selected else "protected"
    if model_variant != "aimnet2":
        raise ValueError(f"unexpected AIMNet2 model variant: {model_variant!r}")
    return None


def aimnet2_runtime(
    *, nse_interaction_policy: str | None = None
) -> tuple[dict[str, str], dict[str, Any]]:
    """Capture child package versions, compiler settings, and the configured layout."""
    versions = torch_runtime_versions()
    for package, module in (("triton", "triton"), ("nvidia-cutlass-dsl", "cutlass")):
        version = getattr(sys.modules.get(module), "__version__", None)
        if version is None:
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "unavailable"
        versions[package] = str(version)
    return versions, {
        "compiler_environment": {name: os.environ.get(name) for name in _COMPILER_ENVIRONMENT},
        "configured_nse_interaction_input": nse_interaction_policy,
    }


def observe_backend(
    run: Callable[[], object],
    selected: tuple[str, ...],
    *,
    mode: AIMNet2ExecutionMode,
    neighbor_capacity: int,
) -> dict[str, Any]:
    """Identify the AIMNet2 forward and adjoint operators in a separate warmed call."""
    _validate_selection(selected, mode)
    optimized = mode == "optimized"
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as replay:
        run()
    observed = {event.key for event in replay.key_averages()}
    cute_ops = {
        name.removeprefix(_CUTE_OP_PREFIX) for name in observed if name.startswith(_CUTE_OP_PREFIX)
    }
    warp_ops = observed & _WARP_CONV_OPS
    required_cute_ops = {
        "initial_environment",
        "paired_environment",
        "initial_geometry_adjoint",
        "projection_adjoint",
    }
    paired_adjoint = (
        "fused_paired_adjoint" in cute_ops
        or {
            "feature_adjoint",
            "paired_adjoint",
        }
        <= cute_ops
    )
    if neighbor_capacity == 0:
        # Empty matrices can elide convolution entirely.
        if cute_ops:
            raise ValueError("unexpected CuTe execution on empty matrix")
        backend = "empty"
    elif optimized and not warp_ops and required_cute_ops <= cute_ops and paired_adjoint:
        backend = "cute"
    # The compiled NSE replay can expose only ConvSV backward in the CPU trace.
    # Its CUDA implementation launches Warp and is exclusive to the canonical route.
    elif not cute_ops and _WARP_CONV_ADJOINT in warp_ops:
        backend = "canonical_warp"
    else:
        raise ValueError(
            f"unexpected AIMNet2 forward/adjoint operators: CuTe={sorted(cute_ops)}, "
            f"Warp={sorted(warp_ops)}"
        )
    return {
        "backend": backend,
        "fallback": optimized and backend in {"canonical_warp", "empty"},
        "selected_implementations": list(selected),
        "cute_operators": sorted(cute_ops),
        "warp_operators": sorted(warp_ops),
        "nse_interaction_operators": sorted(observed & {_PORTABLE_INTERACTION_OP}),
        "neighbor_capacity": neighbor_capacity,
        "compile_derivatives": True,
        "cuda_graphs": torch._inductor.config.triton.cudagraphs,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
