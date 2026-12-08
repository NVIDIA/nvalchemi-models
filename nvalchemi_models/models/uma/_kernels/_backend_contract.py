# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture backend metadata used by the lazy kernel registry."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RadialFC3Schedule:
    """Host-side launch settings for the native radial FC3 implementation."""

    forward_block_k: int
    backward_block_k: int
    forward_cta_cap_per_sm: int
    backward_cta_cap_per_sm: int

    def __post_init__(self) -> None:
        for name in (
            "forward_block_k",
            "backward_block_k",
            "forward_cta_cap_per_sm",
            "backward_cta_cap_per_sm",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class BackendSpec:
    """Modules and runtime metadata for one complete native implementation."""

    name: str
    capability: tuple[int, int]
    supported_uma_spec_keys: tuple[str, ...]
    conv1_module: str
    conv1_runtime_name: str
    conv1_route_tile_rows: int
    conv1_forward_launches: int
    conv1_backward_launches: int
    dual_radial_w1_module: str
    dual_radial_w1_runtime_name: str
    dual_radial_w1_backward_launches: int
    radial_fc3_schedule: RadialFC3Schedule
    policy_module: str
    radial_wigner_module: str | None = None
    conv1_launch_overrides: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.radial_fc3_schedule, RadialFC3Schedule):
            raise TypeError("radial_fc3_schedule must be a RadialFC3Schedule")
        if not isinstance(self.policy_module, str):
            raise TypeError("policy_module must be a module path string")
        if not self.policy_module:
            raise ValueError("policy_module must not be empty")
        if self.radial_wigner_module is not None:
            if not isinstance(self.radial_wigner_module, str):
                raise TypeError("radial_wigner_module must be a module path string or None")
            if not self.radial_wigner_module:
                raise ValueError("radial_wigner_module must not be empty")
        if not self.supported_uma_spec_keys:
            raise ValueError("a native backend must support at least one UMA spec")
        if any(type(key) is not str for key in self.supported_uma_spec_keys):
            raise TypeError("supported UMA spec keys must be strings")
        if len(set(self.supported_uma_spec_keys)) != len(self.supported_uma_spec_keys):
            raise ValueError("supported UMA spec keys must be unique")
        if self.conv1_route_tile_rows <= 0:
            raise ValueError("conv1_route_tile_rows must be positive")

    def supports_uma_spec(self, key: str) -> bool:
        """Return whether this architecture implements the registered spec."""
        return key in self.supported_uma_spec_keys

    def conv1_launches(self, spec_key: str) -> tuple[int, int]:
        """Report physical launches for a spec-specific Conv1 schedule."""
        for key, forward, backward in self.conv1_launch_overrides:
            if key == spec_key:
                return forward, backward
        return self.conv1_forward_launches, self.conv1_backward_launches


__all__ = ["BackendSpec", "RadialFC3Schedule"]
