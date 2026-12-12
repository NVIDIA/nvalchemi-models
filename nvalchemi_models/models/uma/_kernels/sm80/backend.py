# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete native SM80 FastF32 backend declaration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nvalchemi_models.models.uma._kernels._backend_contract import BackendSpec, RadialFC3Schedule
from nvalchemi_models.models.uma._kernels.spec import UMA_S

if TYPE_CHECKING:
    from nvalchemi_models.models.uma._kernels.spec import UMASpec

BACKEND = BackendSpec(
    name="sm80",
    capability=(8, 0),
    supported_uma_spec_keys=("uma-s", "uma-m"),
    conv1_module="nvalchemi_models.models.uma._kernels.sm80.conv1",
    conv1_runtime_name=("bf16x6_uma_conv1_sm80_hmma_cpasync_gate_bundled_3m_bm64"),
    conv1_route_tile_rows=64,
    conv1_forward_launches=2,
    conv1_backward_launches=3,
    # UMA-M retains the generic one-launch forward and three-leaf dX.
    conv1_launch_overrides=(("uma-m", 1, 4),),
    dual_radial_w1_module="nvalchemi_models.models.uma._kernels.sm80.dual_radial_w1",
    dual_radial_w1_runtime_name=("bf16x6_uma_dual_radial_w1_sm80_hmma_fwd_bn128_dx_bn128_bn32"),
    dual_radial_w1_backward_launches=2,
    radial_fc3_schedule=RadialFC3Schedule(
        forward_block_k=32,
        backward_block_k=32,
        forward_cta_cap_per_sm=2,
        backward_cta_cap_per_sm=1,
    ),
    policy_module="nvalchemi_models.models.uma._kernels.sm80.backend",
    radial_wigner_module="nvalchemi_models.models.uma._kernels.sm80.radial_wigner",
)


def validate_conv1_options(
    *,
    spec: UMASpec,
    block_k: int,
    scheduler_policy: str,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
) -> None:
    """Reject options not implemented by the native SM80 Conv1 schedules."""
    if block_k != 32:
        raise ValueError("SM80 Conv1 requires block_k=32")
    if scheduler_policy != "balanced":
        raise ValueError("SM80 Conv1 requires scheduler_policy='balanced'")
    if forward_cta_cap_per_sm not in (1, 2):
        raise ValueError("SM80 Conv1 requires forward_cta_cap_per_sm to be 1 or 2")
    if backward_cta_cap_per_sm not in (1, 2):
        raise ValueError("SM80 Conv1 requires backward_cta_cap_per_sm to be 1 or 2")


def conv1_runtime_launches(
    spec: UMASpec,
    *,
    block_k: int,
    scheduler_policy: str,
    backward_cta_cap_per_sm: int,
) -> tuple[int, int]:
    """Report the physical launches for this model's native Conv1 schedule."""
    return BACKEND.conv1_launches(spec.key)


def dual_radial_w1_backward_launches(spec: UMASpec) -> int:
    """The dual-radial input tail requires its own SM80 dX launch."""
    return 1 + int(bool(spec.dual_radial_w1_input_tail))


def post_reduce_private_aggregate_blocks(spec: UMASpec) -> int:
    """Retain four private aggregate blocks for the native UMA-S adjoint."""
    return 4 if spec.cache_key == UMA_S.cache_key else 0


__all__ = [
    "BACKEND",
    "conv1_runtime_launches",
    "post_reduce_private_aggregate_blocks",
    "dual_radial_w1_backward_launches",
    "validate_conv1_options",
]
