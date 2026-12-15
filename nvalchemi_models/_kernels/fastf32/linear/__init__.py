# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete, model-neutral FastF32 linear operations."""

from nvalchemi_models._kernels.fastf32.linear.fp16x3 import FP16x3Linear
from nvalchemi_models._kernels.fastf32.linear.module import (
    FastF32Linear,
)
from nvalchemi_models._kernels.fastf32.linear.module import (
    _require_cuda_tensor as _require_cuda_tensor,
)
from nvalchemi_models._kernels.fastf32.linear.plan import (
    BoundPreparedGroupedLinear,
    CTACapPerSM,
    GroupedLinearOperands,
    GroupedLinearPath,
    GroupedLinearRuntimeInfo,
    PreparedGroupedLinear,
    SchedulerPolicy,
    prepare_block_diagonal_linear,
    prepare_dense_linear,
    prepare_grouped_linear,
)
from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
    PreparedRouteSchedule,
    RouteScheduleOperands,
    build_route_row_schedule_device,
)

__all__ = (
    "BoundPreparedGroupedLinear",
    "CTACapPerSM",
    "FP16x3Linear",
    "FastF32Linear",
    "GroupedLinearOperands",
    "GroupedLinearPath",
    "GroupedLinearRuntimeInfo",
    "PreparedGroupedLinear",
    "PreparedRouteSchedule",
    "RouteScheduleOperands",
    "SchedulerPolicy",
    "build_route_row_schedule_device",
    "prepare_block_diagonal_linear",
    "prepare_dense_linear",
    "prepare_grouped_linear",
)
