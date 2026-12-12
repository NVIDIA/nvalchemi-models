# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact route-row schedules for complete FastF32 linear kernels.

Every tensor-core tile belongs to exactly one routing weight.  The descriptor
therefore expands system row boundaries into architecture-sized tiles without
padding or materializing per-row route IDs.  Rows are ordered by route so a
persistent visitor retains useful packed-weight locality in L2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

_TILE_FIELDS = 4
_KERNEL_TILE_ROWS = 64
_SUPPORTED_TILE_ROWS = (64, 128)
_INT32_MAX = 2**31 - 1
_CONSTRUCTION_TOKEN = object()


def _plain_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    if value > _INT32_MAX:
        raise ValueError(f"{name} exceeds the int32 kernel range")
    return value


def _tensor_version(name: str, tensor: torch.Tensor) -> int:
    try:
        return int(tensor._version)
    except RuntimeError as error:
        raise ValueError(
            f"{name} must track a PyTorch version counter; create it outside "
            "torch.inference_mode() and use torch.no_grad() for compiled schedules"
        ) from error


def _positive_shape_size(name: str, value: int | torch.SymInt) -> int | torch.SymInt:
    """Validate shape-derived sizes without specializing symbolic dimensions."""
    if isinstance(value, bool) or not isinstance(value, int | torch.SymInt):
        raise TypeError(f"{name} must be an integer")
    if isinstance(value, int):
        return _plain_positive_int(name, value)
    torch._check(value > 0, lambda: f"{name} must be positive")
    torch._check(value <= _INT32_MAX, lambda: f"{name} exceeds the int32 kernel range")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class RouteScheduleOperands:
    """Read-only borrowed route table and its matching version sentinel."""

    table: torch.Tensor = field(repr=False)
    version_sentinel: torch.Tensor = field(repr=False)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PreparedRouteSchedule:
    """Opaque, fixed-layout ownership table for one routed linear call shape.

    Instances are created only by :func:`build_route_row_schedule_device`.
    The ready-made linear verifies this schedule's metadata and mutation
    counter before launching. Native kernel authors can borrow the guarded
    table via `operands()`; the ready-made linear still only accepts a
    builder-owned schedule, never raw descriptor tensors.
    """

    _table: torch.Tensor = field(repr=False)
    _version_sentinel: torch.Tensor = field(repr=False)
    _operands: RouteScheduleOperands = field(repr=False)
    rows: int | torch.SymInt
    row_capacity: int | torch.SymInt
    route_count: int
    tile_rows: int
    device: torch.device

    def __init__(
        self,
        table: torch.Tensor,
        version_sentinel: torch.Tensor,
        *,
        rows: int | torch.SymInt,
        row_capacity: int | torch.SymInt,
        route_count: int,
        tile_rows: int,
        token: object,
    ) -> None:
        """Initialize one builder-owned schedule capability."""
        if token is not _CONSTRUCTION_TOKEN:
            raise TypeError(
                "PreparedRouteSchedule instances must be created with "
                "build_route_row_schedule_device()"
            )
        object.__setattr__(self, "_table", table)
        object.__setattr__(self, "_version_sentinel", version_sentinel)
        object.__setattr__(self, "_operands", RouteScheduleOperands(table, version_sentinel))
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "row_capacity", row_capacity)
        object.__setattr__(self, "route_count", route_count)
        object.__setattr__(self, "tile_rows", tile_rows)
        object.__setattr__(self, "device", table.device)

    @property
    def tile_capacity(self) -> int | torch.SymInt:
        """Return the fixed number of active-or-sentinel descriptor slots."""
        return self._table.shape[0]

    def check(self) -> None:
        """Reject mutation or metadata replacement before an eager launch."""
        if self._table.device != self.device:
            raise RuntimeError("route schedule table device changed after preparation")
        if _tensor_version("route schedule table", self._table) != _tensor_version(
            "route schedule sentinel",
            self._version_sentinel,
        ):
            raise RuntimeError("route schedule table was modified after preparation")

    _check_unchanged = check

    def operands(self) -> RouteScheduleOperands:
        """Return the cached table and sentinel without checking their versions."""
        return self._operands

    def _guard_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the table and matching version sentinel for a custom op."""
        return self._table, self._version_sentinel


def build_route_row_schedule_device(
    row_ptr: torch.Tensor,
    system_to_route: torch.Tensor,
    *,
    rows: int | torch.SymInt,
    row_capacity: int | torch.SymInt,
    route_count: int,
    tile_rows: int = _KERNEL_TILE_ROWS,
) -> PreparedRouteSchedule:
    """Build an opaque fixed-capacity route schedule without a host transfer.

    ``rows`` must equal ``row_ptr[-1]`` and ``row_capacity`` is its static
    upper bound. The table
    capacity ``ceil(row_capacity / tile_rows) + systems - 1`` bounds every
    independently tiled partition. Slots past the exact runtime tile count
    have ``valid_rows == 0`` and are ignored by the persistent visitor. This
    avoids a device-to-host sync when edge counts change between MD graphs.
    ``tile_rows`` may be 64 (shared grouped GEMM/SM80) or 128 (SM90 UMA
    Conv1); consumers still validate their own required tile size. Shape-derived
    ``rows`` and ``row_capacity`` remain symbolic during tracing. Compile/FX
    tracing under ``torch.inference_mode()`` is unsupported because AOT can
    remove the version-tracking allocation context. Consumer guards reject
    unversioned schedules before kernel dispatch; use ``torch.no_grad()``.
    """
    if not isinstance(row_ptr, torch.Tensor) or not isinstance(system_to_route, torch.Tensor):
        raise TypeError("row_ptr and system_to_route must be tensors")
    if row_ptr.device.type != "cuda" or system_to_route.device != row_ptr.device:
        raise ValueError("row_ptr and system_to_route must share a CUDA device")
    if row_ptr.ndim != 1 or system_to_route.ndim != 1:
        raise ValueError("row_ptr and system_to_route must be one-dimensional")
    if row_ptr.dtype not in (torch.int32, torch.int64):
        raise TypeError("row_ptr must contain int32 or int64 values")
    if system_to_route.dtype not in (torch.int32, torch.int64):
        raise TypeError("system_to_route must contain int32 or int64 values")
    if row_ptr.shape[0] != system_to_route.shape[0] + 1:
        raise ValueError("row_ptr must contain one more entry than system_to_route")
    rows = _positive_shape_size("rows", rows)
    row_capacity = _positive_shape_size("row_capacity", row_capacity)
    route_count = _plain_positive_int("route_count", route_count)
    tile_rows = _plain_positive_int("tile_rows", tile_rows)
    if isinstance(rows, int) and isinstance(row_capacity, int):
        if rows > row_capacity:
            raise ValueError("rows must not exceed row_capacity")
    else:
        torch._check(rows <= row_capacity, lambda: "rows must not exceed row_capacity")
    if tile_rows not in _SUPPORTED_TILE_ROWS:
        raise ValueError("tile_rows must equal a supported kernel tile size 64 or 128")

    systems = system_to_route.shape[0]
    if systems == 0:
        raise ValueError("a route schedule must contain at least one system")

    table, version_sentinel = _build_route_row_table(
        row_ptr,
        system_to_route,
        rows=rows,
        row_capacity=row_capacity,
        route_count=route_count,
        tile_rows=tile_rows,
    )
    return PreparedRouteSchedule(
        table,
        version_sentinel,
        rows=rows,
        row_capacity=row_capacity,
        route_count=route_count,
        tile_rows=tile_rows,
        token=_CONSTRUCTION_TOKEN,
    )


def _build_route_row_table(
    row_ptr: torch.Tensor,
    system_to_route: torch.Tensor,
    *,
    rows: int | torch.SymInt,
    row_capacity: int | torch.SymInt,
    route_count: int,
    tile_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fresh table/guard tensors with device-independent tensor operations."""
    if not torch.compiler.is_compiling() and torch.is_inference_mode_enabled():
        message = (
            "Route schedule tracing does not support torch.inference_mode(); "
            "use torch.no_grad() so compiled schedules retain mutation guards"
        )
        from torch.fx.experimental.proxy_tensor import get_proxy_mode

        if get_proxy_mode() is not None:
            raise RuntimeError(message)
    systems = system_to_route.shape[0]
    starts = row_ptr.narrow(0, 0, systems)
    ends = row_ptr.narrow(0, 1, systems)
    # Async checks preserve graph capture and avoid synchronizing metadata back
    # to Python.  Internal callers may omit repeated checks after validation.
    torch._assert_async(row_ptr.select(0, 0) == 0, "row_ptr must start at zero")
    torch._assert_async(
        row_ptr.select(0, -1) == rows,
        "row_ptr[-1] must equal rows",
    )
    torch._assert_async(
        torch.all(ends >= starts),
        "row_ptr must be nondecreasing",
    )
    torch._assert_async(
        torch.all(system_to_route >= 0),
        "route IDs must be non-negative",
    )
    torch._assert_async(
        torch.all(system_to_route < route_count),
        "route IDs must be smaller than route_count",
    )

    with torch.inference_mode(False):
        sizes = ends - starts
        tiles_per_system = torch.div(
            sizes + tile_rows - 1,
            tile_rows,
            rounding_mode="floor",
        )
        tile_ptr = torch.cat((tiles_per_system.new_zeros(1), tiles_per_system.cumsum(0)))
        capacity = (row_capacity + tile_rows - 1) // tile_rows + systems - 1
        slots = torch.arange(capacity, dtype=row_ptr.dtype, device=row_ptr.device)
        active_count = tile_ptr.select(0, -1)
        active = slots < active_count

        # Clamp sentinel slots before gather; valid_rows is set to zero below.
        system = torch.searchsorted(tile_ptr.narrow(0, 1, systems), slots, right=True).clamp_max(
            systems - 1
        )
        local_tile = slots - tile_ptr.index_select(0, system)
        row_begin = row_ptr.index_select(0, system) + local_tile * tile_rows
        remaining = row_ptr.index_select(0, system + 1) - row_begin
        valid_rows = remaining.clamp(min=0, max=tile_rows)
        zeros = torch.zeros_like(row_begin)
        row_begin = torch.where(active, row_begin, zeros)
        valid_rows = torch.where(active, valid_rows, zeros)
        route = torch.where(active, system_to_route.index_select(0, system), zeros)
        table = torch.stack((row_begin, valid_rows, route, zeros), dim=1)

        # Stable route-major ordering retains row order within each route while
        # moving unused capacity slots to the end.
        sentinel_key = torch.iinfo(torch.int64).max
        sort_key = torch.where(active, route.to(torch.int64), sentinel_key)
        order = torch.argsort(sort_key, stable=True)
        table = table.index_select(0, order).to(dtype=torch.int32).contiguous()
        version_sentinel = torch.empty(0, dtype=torch.uint8, device=table.device)
    # Both outputs are fresh non-view allocations, never modified in place, so
    # their initial version counters match at zero. Reading _version here would
    # specialize tensor state during Dynamo/make_fx rather than build a fresh
    # per-call guard. Eager consumers and custom ops still check this pair.
    return table, version_sentinel


__all__ = ("PreparedRouteSchedule", "RouteScheduleOperands", "build_route_row_schedule_device")
