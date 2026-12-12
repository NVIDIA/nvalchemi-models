# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable dispatcher for architecture-native UMA CuTe kernels.

Each operation resolves one complete backend from the reference tensor. Forward
and backward therefore cannot mix architecture families or framework fallbacks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from nvalchemi_models.models.uma._kernels._registry import (
    get_backend,
    import_backend_component,
    require_backend_uma_spec,
)
from nvalchemi_models.models.uma._kernels.conv1 import (
    DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    DEFAULT_CONV1_SCHEDULER_POLICY,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec

if TYPE_CHECKING:
    from types import ModuleType

    from nvalchemi_models._kernels.fastf32.linear.plan import CTACapPerSM, SchedulerPolicy


def _native_module(
    reference: torch.Tensor,
    spec: UMASpec,
) -> tuple[ModuleType, UMASpec]:
    """Load the complete Conv1 implementation matching ``reference.device``."""
    if not isinstance(reference, torch.Tensor):
        raise TypeError("Conv1 reference must be a torch.Tensor")
    if reference.device.type != "cuda":
        raise ValueError("Conv1 tensors must be CUDA tensors")
    backend = get_backend(reference.device)
    canonical = require_backend_uma_spec(backend, spec)
    return import_backend_component(backend, "conv1_module"), canonical


def _shared_radial_component(
    reference: torch.Tensor,
    spec: UMASpec,
) -> tuple[ModuleType, UMASpec]:
    """Load the matched dual-radial implementation for one CUDA tensor."""
    if not isinstance(reference, torch.Tensor):
        raise TypeError("dual-radial reference must be a torch.Tensor")
    if reference.device.type != "cuda":
        raise ValueError("dual-radial tensors must be CUDA tensors")
    backend = get_backend(reference.device)
    canonical = require_backend_uma_spec(backend, spec)
    return import_backend_component(backend, "dual_radial_w1_module"), canonical


def supports_radial_element_partials(backend, spec: UMASpec) -> bool:
    """Require the matched element forward and compact RBF adjoint together."""
    if spec.key != "uma-s":
        return False
    module = import_backend_component(backend, "dual_radial_w1_module")
    return callable(getattr(module, "run_element_forward", None)) and callable(
        getattr(module, "run_rbf_backward", None)
    )


def run_element_forward(
    source,
    source_ids,
    target_ids,
    partials,
    weight_big,
    weight_small,
    bias,
    *,
    partial_index=-1,
):
    """Use one backend for raw element preparation and live RBF inference."""
    module, _ = _shared_radial_component(source, UMA_S)
    return module.run_element_forward(
        source,
        source_ids,
        target_ids,
        partials,
        weight_big,
        weight_small,
        bias,
        partial_index=partial_index,
    )


def run_rbf_backward(grad_edge, grad_message, weight_big, weight_small):
    """Return the matching native first32-input derivative."""
    module, spec = _shared_radial_component(grad_edge, UMA_S)
    return module.run_rbf_backward(
        grad_edge,
        grad_message,
        weight_big,
        weight_small,
        spec=spec,
    )


def run_conv1_forward(
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    bias: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
    block_k: int,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    native_forward: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the complete native Conv1 forward implementation."""
    module, spec = _native_module(m0, spec)
    native_options = {} if native_forward is None else {"native_forward": native_forward}
    if row_scale is not None:
        native_options["row_scale"] = row_scale
    return module.run_conv1_forward(
        m0,
        m1,
        m2,
        weight_big_gnk,
        weight_small_gnk,
        bias,
        spec=spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        **native_options,
    )


def run_conv1_gate_adjoint_out(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> None:
    """Fill raw Conv1 gradients with the selected native gate adjoint."""
    module, spec = _native_module(grad_output, spec)
    module.run_conv1_gate_adjoint_out(
        grad_output,
        output,
        auxiliary,
        raw0,
        raw1,
        raw2,
        spec=spec,
    )


def run_conv1_dx_out(
    raw0: torch.Tensor,
    raw1: torch.Tensor,
    raw2: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    dm0: torch.Tensor,
    dm1: torch.Tensor,
    dm2: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
    block_k: int,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    native_backward_big: torch.Tensor | None = None,
    native_backward_small: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
) -> None:
    """Fill source gradients with the complete native Conv1 dX path."""
    module, spec = _native_module(raw0, spec)
    native_options = (
        {}
        if native_backward_big is None and native_backward_small is None
        else {
            "native_backward_big": native_backward_big,
            "native_backward_small": native_backward_small,
        }
    )
    if row_scale is not None:
        native_options["row_scale"] = row_scale
    module.run_conv1_dx_out(
        raw0,
        raw1,
        raw2,
        weight_big_gnk,
        weight_small_gnk,
        dm0,
        dm1,
        dm2,
        spec=spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        **native_options,
    )


def run_conv1_backward(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
    block_k: int,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    native_backward_big: torch.Tensor | None = None,
    native_backward_small: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the complete native gate-adjoint and Conv1 dX implementation."""
    module, spec = _native_module(grad_output, spec)
    native_options = (
        {}
        if native_backward_big is None and native_backward_small is None
        else {
            "native_backward_big": native_backward_big,
            "native_backward_small": native_backward_small,
        }
    )
    return module.run_conv1_backward(
        grad_output,
        output,
        auxiliary,
        weight_big_gnk,
        weight_small_gnk,
        spec=spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        **native_options,
    )


def run_dual_radial_w1_forward(
    source: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    bias: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run dual-radial W1 forward with the device-native CuTe kernel."""
    module, spec = _shared_radial_component(source, spec)
    return module.run_dual_radial_w1_forward(
        source,
        weight_big,
        weight_small,
        bias,
        spec=spec,
    )


def run_dual_radial_w1_backward(
    grad_edge: torch.Tensor,
    grad_message: torch.Tensor,
    weight_big: torch.Tensor,
    weight_small: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> torch.Tensor:
    """Run the matched dual-radial W1 source adjoint."""
    module, spec = _shared_radial_component(grad_edge, spec)
    return module.run_dual_radial_w1_backward(
        grad_edge,
        grad_message,
        weight_big,
        weight_small,
        spec=spec,
    )


__all__ = [
    "supports_radial_element_partials",
    "run_element_forward",
    "run_rbf_backward",
    "run_conv1_backward",
    "run_conv1_dx_out",
    "run_conv1_forward",
    "run_conv1_gate_adjoint_out",
    "run_dual_radial_w1_backward",
    "run_dual_radial_w1_forward",
]
