# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal dispatch for plan-owned grouped BF16x6 kernel state.

This module accepts packed weights and raw work tables, so it is deliberately
not a supported user API. Prepared plans validate and own that state before a
compiler-visible custom operator reaches this launcher.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nvalchemi_models._kernels.fastf32.linear._registry import (
    get_backend,
    import_backend_component,
)

if TYPE_CHECKING:
    import torch

    from nvalchemi_models._kernels.fastf32.linear.plan import SchedulerPolicy


def _run_prepared_direction(
    source: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    work_table: torch.Tensor,
    *,
    block_k: int,
    max_contributions: int,
    output_width: int,
    bias: torch.Tensor | None = None,
    scheduler_policy: SchedulerPolicy | None = None,
    cta_cap_per_sm: int = 1,
    row_tiles: torch.Tensor | None = None,
    route_count: int = 1,
    groups_per_route: int | None = None,
    path_width: int = 128,
) -> torch.Tensor:
    """Launch trusted state owned by a validated prepared plan."""
    backend = get_backend(source.device)
    native_module = import_backend_component(backend, "grouped_gemm_module")
    run_native = native_module.run_direction

    return run_native(
        source,
        weight_big_gnk,
        weight_small_gnk,
        work_table,
        block_k=block_k,
        max_contributions=max_contributions,
        output_width=output_width,
        bias=bias,
        scheduler_policy=scheduler_policy,
        cta_cap_per_sm=cta_cap_per_sm,
        row_tiles=row_tiles,
        route_count=route_count,
        groups_per_route=groups_per_route,
        path_width=path_width,
    )


__all__ = ()
