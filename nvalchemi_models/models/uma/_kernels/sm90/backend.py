# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete native SM90 FastF32 backend declaration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nvalchemi_models.models.uma._kernels._backend_contract import BackendSpec, RadialFC3Schedule

if TYPE_CHECKING:
    from nvalchemi_models.models.uma._kernels.spec import UMASpec

BACKEND = BackendSpec(
    name="sm90",
    capability=(9, 0),
    supported_uma_spec_keys=("uma-s",),
    conv1_module="nvalchemi_models.models.uma._kernels.sm90.conv1",
    conv1_runtime_name="fp16x3_uma_conv1_sm90_persistent_rs_wgmma_3m",
    conv1_route_tile_rows=128,
    conv1_forward_launches=1,
    # Upper bound: gate adjoint plus three dX leaves; dense paths may launch fewer.
    conv1_backward_launches=4,
    dual_radial_w1_module="nvalchemi_models.models.uma._kernels.sm90.dual_radial_w1",
    dual_radial_w1_runtime_name="bf16x6_uma_dual_radial_w1_rs_bn128_k288",
    dual_radial_w1_backward_launches=1,
    radial_fc3_schedule=RadialFC3Schedule(
        forward_block_k=64,
        backward_block_k=32,
        forward_cta_cap_per_sm=3,
        backward_cta_cap_per_sm=1,
    ),
    policy_module="nvalchemi_models.models.uma._kernels.sm90.backend",
    radial_wigner_module="nvalchemi_models.models.uma._kernels.sm90.radial_wigner",
)


def validate_conv1_options(
    *,
    spec: UMASpec,
    block_k: int,
    scheduler_policy: str,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
) -> None:
    """Require the maintained matched Conv1 forward and dX schedules."""
    if (
        block_k != 32
        or scheduler_policy != "balanced"
        or forward_cta_cap_per_sm != 2
        or backward_cta_cap_per_sm != 2
    ):
        raise ValueError(
            "SM90 Conv1 requires block_k=32, scheduler_policy='balanced', "
            "and forward/backward_cta_cap_per_sm=2"
        )


def conv1_runtime_launches(
    spec: UMASpec,
    *,
    block_k: int,
    scheduler_policy: str,
    backward_cta_cap_per_sm: int,
) -> tuple[int, int]:
    """Report maximum launch counts across the maintained native Conv1 schedules."""
    return BACKEND.conv1_launches(spec.key)


def dual_radial_w1_backward_launches(spec: UMASpec) -> int:
    """Return the native SM90 dual-radial adjoint's single launch."""
    return BACKEND.dual_radial_w1_backward_launches


def post_reduce_private_aggregate_blocks(spec: UMASpec) -> int:
    """Return zero private aggregate blocks for the SM90 post-reduction adjoint."""
    return 0


__all__ = [
    "BACKEND",
    "conv1_runtime_launches",
    "post_reduce_private_aggregate_blocks",
    "dual_radial_w1_backward_launches",
    "validate_conv1_options",
]
