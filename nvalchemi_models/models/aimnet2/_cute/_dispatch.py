# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device launch settings and matrix bounds for AIMNet2 CuTe inference."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

_FEATURE_ADJOINT_STAGE_SLOTS = 16
_INT32_MAX = (1 << 31) - 1


class _AIMNet2OptimizedRouteUnavailable(ValueError):
    """The device has no eligible AIMNet2 CuTe route."""


@dataclass(frozen=True, slots=True)
class InferenceRoute:
    """Launch controls for the prepared AIMNet2 operations."""

    initial_projection_schedule: str = "serial_p"
    initial_projection_threads: int = 256
    initial_geometry_threads: int = 256
    paired_counted: bool = True
    paired_unroll: int = 1
    paired_radial_pitch: int = 16
    paired_fused_reverse_edges: int = 8


_BASE = InferenceRoute()
_NSE = replace(_BASE, paired_counted=False)


@dataclass(frozen=True, slots=True)
class _DeviceRoutes:
    capability: tuple[int, int]
    base: InferenceRoute = _BASE
    nse: InferenceRoute = _NSE
    multiprocessors: int | None = None


_AMPERE_SM80 = _DeviceRoutes((8, 0))
_AMPERE_SM86 = _DeviceRoutes((8, 6), nse=replace(_NSE, paired_fused_reverse_edges=16))
_HOPPER_BASE = replace(_BASE, initial_geometry_threads=128)
_HOPPER_NSE = replace(_HOPPER_BASE, paired_radial_pitch=18)
_HOPPER = _DeviceRoutes((9, 0), _HOPPER_BASE, _HOPPER_NSE)
_H200 = _DeviceRoutes(
    (9, 0),
    replace(_HOPPER_BASE, paired_fused_reverse_edges=4),
    replace(_HOPPER_NSE, paired_fused_reverse_edges=4),
)
_ADA_BASE = replace(
    _BASE,
    initial_projection_threads=128,
    initial_geometry_threads=512,
    paired_fused_reverse_edges=16,
)
_ADA_NSE = replace(_ADA_BASE, paired_counted=False)
_ADA = _DeviceRoutes((8, 9), _ADA_BASE, _ADA_NSE)
_BLACKWELL = _DeviceRoutes(
    (10, 0),
    replace(_BASE, initial_projection_schedule="lane_p", initial_projection_threads=128),
    replace(
        _BASE,
        initial_projection_schedule="lane_p",
        initial_projection_threads=128,
        paired_radial_pitch=18,
    ),
)
_BLACKWELL_ULTRA = _DeviceRoutes((10, 3), _HOPPER_BASE, _HOPPER_NSE)
_BLACKWELL_RTX_NSE = replace(_NSE, paired_unroll=2)
_BLACKWELL_RTX = _DeviceRoutes((12, 0), nse=_BLACKWELL_RTX_NSE)

# These are the CUDA targets built by the AIMNet2 inference kernels.
_ARCHITECTURE_ROUTES = {
    routes.capability: routes
    for routes in (
        _AMPERE_SM80,
        _AMPERE_SM86,
        _ADA,
        _HOPPER,
        _BLACKWELL,
        _BLACKWELL_ULTRA,
        _BLACKWELL_RTX,
    )
}

# A zero fused edge count uses the separate feature and geometry adjoints.
_DEVICE_ROUTES = {
    "nvidia a10": _AMPERE_SM86,
    "nvidia a30": _DeviceRoutes((8, 0), nse=_BASE),
    "nvidia a40": _DeviceRoutes(
        (8, 6),
        replace(_BASE, paired_fused_reverse_edges=4),
        replace(_NSE, paired_fused_reverse_edges=16),
    ),
    "nvidia a100 80gb pcie": _AMPERE_SM80,
    "nvidia a100-pcie-40gb": _AMPERE_SM80,
    "nvidia a100-sxm4-40gb": _AMPERE_SM80,
    "nvidia a100-sxm4-80gb": _AMPERE_SM80,
    "nvidia b200": _BLACKWELL,
    "nvidia b300 sxm6 ac": _BLACKWELL_ULTRA,
    "nvidia geforce rtx 4090": _DeviceRoutes(
        (8, 9),
        replace(_ADA_BASE, paired_fused_reverse_edges=0),
        replace(_ADA_NSE, paired_fused_reverse_edges=0),
    ),
    "nvidia geforce rtx 5080": _DeviceRoutes(
        (12, 0),
        replace(_BASE, paired_fused_reverse_edges=0),
        replace(_BLACKWELL_RTX_NSE, paired_fused_reverse_edges=0),
    ),
    "nvidia geforce rtx 5090": _BLACKWELL_RTX,
    "nvidia gh200 480gb": _HOPPER,
    "nvidia h100 80gb hbm3": replace(_HOPPER, multiprocessors=132),
    "nvidia h100 nvl": _HOPPER,
    "nvidia h100 pcie": _HOPPER,
    "nvidia h200": _H200,
    "nvidia h200 nvl": _H200,
    "nvidia l4": _ADA,
    "nvidia l20": _DeviceRoutes((8, 9), replace(_ADA_BASE, paired_fused_reverse_edges=0), _ADA_NSE),
    "nvidia l40": _DeviceRoutes(
        (8, 9),
        replace(_BASE, paired_fused_reverse_edges=16),
        replace(_NSE, paired_fused_reverse_edges=16),
    ),
    "nvidia l40s": _DeviceRoutes(
        (8, 9),
        replace(_BASE, paired_fused_reverse_edges=0),
        replace(_NSE, paired_fused_reverse_edges=0),
    ),
    "nvidia rtx 6000 ada generation": _ADA,
    "nvidia rtx pro 6000 blackwell server edition": _BLACKWELL_RTX,
    "nvidia rtx pro 6000 blackwell workstation edition": _BLACKWELL_RTX,
}


def select_route(
    device_name: str,
    capability: tuple[int, int],
    charge_channels: int,
    *,
    multiprocessor_count: int | None = None,
) -> InferenceRoute | None:
    """Resolve a device profile for the model's charge variant."""
    routes = _DEVICE_ROUTES.get(device_name.casefold())
    if routes is None:
        routes = _ARCHITECTURE_ROUTES.get(capability)
    if (
        routes is None
        or capability != routes.capability
        or (routes.multiprocessors is not None and multiprocessor_count != routes.multiprocessors)
    ):
        return None
    if charge_channels == 1:
        return routes.base
    if charge_channels == 2:
        return routes.nse
    return None


def _aligned_bytes(elements: int | torch.SymInt) -> int | torch.SymInt:
    return ((4 * elements + 15) // 16) * 16


def supports_shape(
    shape: tuple[int, int] | torch.Size, route: InferenceRoute, shared_memory_limit: int
) -> bool:
    """Guard each selected kernel's compact layouts and single-axis launches."""
    rows, capacity = shape
    # Even with 64-bit offsets, CUDA grid.x limits the number of blocks.
    # The paired projection uses two blocks per atom (256 values, 128 threads).
    # Each geometry block processes one edge per 16 threads. The split paired
    # adjoint handles eight edges per block when the fused schedule is disabled.
    edges_per_block = min(
        route.initial_geometry_threads // 16, route.paired_fused_reverse_edges or 8
    )
    feature_stage_bytes = _aligned_bytes(_FEATURE_ADJOINT_STAGE_SLOTS * 16 * 4) + _aligned_bytes(
        _FEATURE_ADJOINT_STAGE_SLOTS
    )
    # Aligned row data, neighbor IDs and projected-vector scratch.
    projected_stage_bytes = (
        _aligned_bytes(capacity * (route.paired_radial_pitch + 3)) + _aligned_bytes(capacity) + 3072
    )
    return (
        rows > 0
        and capacity > 0
        and rows * 2 <= _INT32_MAX
        and rows * capacity <= _INT32_MAX * edges_per_block
        and feature_stage_bytes <= shared_memory_limit
        and projected_stage_bytes <= shared_memory_limit
    )
