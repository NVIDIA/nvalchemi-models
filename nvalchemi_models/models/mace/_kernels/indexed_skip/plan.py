# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static planning for MACE species-indexed BF16x6 linears.

Checkpoint preparation packs every route exactly once. Binding a system later
sorts its categorical row routes and builds direction-specific task tables;
it never selects or repacks weights. The bound object enters one
compiler-visible CuTe launch for forward and one source-adjoint launch for dX.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real

import torch

from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import (
    pack_bf16x6_weights,
)
from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX,
    TensorGuard,
    custom_op_guard_state,
    is_compiler_visible_tracing,
    require_plain_int,
    validate_block_k,
    validate_cuda_autocast_disabled,
    validate_flattened_address_range,
    validate_packed_group_range,
    validate_tensor_alignment,
)
from nvalchemi_models.models.mace._kernels.indexed_skip.custom_ops import (
    fastf32_indexed_linear,
)
from nvalchemi_models.models.mace._kernels.indexed_skip.dispatch import (
    BACKEND_SM80,
    BACKEND_SM90,
    backend_for_device,
    validate_block_ks,
)

TILE_ROWS = 64
PATH_WIDTH = 128
_SUPPORTED_PATH_WIDTHS = frozenset({96, PATH_WIDTH})


def _path_width(name: str, value: object) -> int:
    value = require_plain_int(name, value, positive=True)
    if value not in _SUPPORTED_PATH_WIDTHS:
        supported = ", ".join(str(width) for width in sorted(_SUPPORTED_PATH_WIDTHS))
        raise ValueError(f"{name} must be one of: {supported}")
    return value


@dataclass(frozen=True, slots=True)
class IndexedLinearPath:
    """One route-indexed square path, optionally repeated by component."""

    input_offset: int
    output_offset: int
    repeat_count: int = 1
    coefficient: float = 1.0
    path_width: int = PATH_WIDTH

    def __post_init__(self) -> None:
        """Validate and canonicalize one indexed path."""
        require_plain_int("input_offset", self.input_offset)
        require_plain_int("output_offset", self.output_offset)
        require_plain_int("repeat_count", self.repeat_count, positive=True)
        path_width = _path_width("path_width", self.path_width)
        if self.input_offset % path_width:
            raise ValueError(f"input_offset must be a multiple of {path_width}")
        if self.output_offset % path_width:
            raise ValueError(f"output_offset must be a multiple of {path_width}")
        if isinstance(self.coefficient, bool) or not isinstance(self.coefficient, Real):
            raise TypeError("coefficient must be a real number")
        coefficient = float(self.coefficient)
        if not math.isfinite(coefficient):
            raise ValueError("coefficient must be finite")
        object.__setattr__(self, "coefficient", coefficient)
        component_width = self.repeat_count * path_width
        if self.input_offset > INT32_MAX - component_width:
            raise ValueError("path input components exceed the int32 kernel range")
        if self.output_offset > INT32_MAX - component_width:
            raise ValueError("path output components exceed the int32 kernel range")


@dataclass(frozen=True, slots=True)
class _DirectionComponent:
    destination_offset: int
    local_group: int
    source_offset: int


def _validate_paths(
    paths: Sequence[IndexedLinearPath],
    *,
    input_width: int,
    output_width: int,
) -> tuple[IndexedLinearPath, ...]:
    specs = tuple(paths)
    if not specs:
        raise ValueError("paths must contain at least one IndexedLinearPath")
    if any(not isinstance(path, IndexedLinearPath) for path in specs):
        raise TypeError("every path must be an IndexedLinearPath")
    path_width = specs[0].path_width
    if any(path.path_width != path_width for path in specs):
        raise ValueError("all indexed paths must use the same path_width")
    if input_width % path_width or output_width % path_width:
        raise ValueError(
            f"input_width and output_width must be multiples of path_width={path_width}"
        )
    for index, path in enumerate(specs):
        input_stop = path.input_offset + path.repeat_count * path_width
        output_stop = path.output_offset + path.repeat_count * path_width
        if input_stop > input_width:
            raise ValueError(f"paths[{index}] components exceed input_width={input_width}")
        if output_stop > output_width:
            raise ValueError(f"paths[{index}] components exceed output_width={output_width}")
    return specs


def _make_direction_components(
    paths: tuple[IndexedLinearPath, ...],
    *,
    backward: bool,
    destination_width: int,
) -> tuple[_DirectionComponent, ...]:
    """Build the direct-store path map used by the old indexed task schedule."""
    if not paths:
        raise ValueError("paths must contain at least one IndexedLinearPath")
    path_width = paths[0].path_width
    if any(path.path_width != path_width for path in paths):
        raise ValueError("all indexed paths must use the same path_width")
    contributions: dict[int, tuple[int, int]] = {}
    for local_group, path in enumerate(paths):
        for component in range(path.repeat_count):
            input_offset = path.input_offset + component * path_width
            output_offset = path.output_offset + component * path_width
            source_offset, destination_offset = (
                (output_offset, input_offset) if backward else (input_offset, output_offset)
            )
            if destination_offset in contributions:
                direction = "input adjoint" if backward else "forward"
                raise ValueError(
                    f"indexed {direction} supports at most one path per destination block; "
                    f"duplicate at channel {destination_offset}"
                )
            contributions[destination_offset] = (local_group, source_offset)

    result: list[_DirectionComponent] = []
    for destination_offset in range(0, destination_width, path_width):
        contribution = contributions.get(destination_offset)
        if contribution is None:
            if not backward:
                raise ValueError(
                    "expanded indexed paths must cover the forward destination exactly; "
                    f"missing block at channel {destination_offset}"
                )
            local_group, source_offset = -1, 0
        else:
            local_group, source_offset = contribution
        result.append(
            _DirectionComponent(
                destination_offset=destination_offset,
                local_group=local_group,
                source_offset=source_offset,
            )
        )
    return tuple(result)


def _validate_weight_banks(
    weights: Sequence[torch.Tensor],
    *,
    path_count: int,
    path_width: int,
) -> tuple[tuple[torch.Tensor, ...], int, tuple[TensorGuard, ...]]:
    path_width = _path_width("path_width", path_width)
    if isinstance(weights, torch.Tensor):
        raise TypeError("weights must be a sequence of route banks")
    banks = tuple(weights)
    if len(banks) != path_count:
        raise ValueError("weights and paths must have the same non-zero length")

    device: torch.device | None = None
    route_count: int | None = None
    guards: list[TensorGuard] = []
    for index, bank in enumerate(banks):
        name = f"weights[{index}]"
        if not isinstance(bank, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if bank.device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA tensor")
        if bank.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if bank.ndim != 3 or tuple(bank.shape[1:]) != (path_width, path_width):
            raise ValueError(f"{name} must have shape [routes, {path_width}, {path_width}]")
        if int(bank.shape[0]) <= 0:
            raise ValueError(f"{name} must contain at least one route")
        if bank.requires_grad:
            raise ValueError(f"{name} must be frozen (requires_grad=False)")
        if any(stride <= 0 for stride in bank.stride()):
            raise ValueError(f"{name} must have positive strides")
        if device is None:
            device = bank.device
            route_count = int(bank.shape[0])
        elif bank.device != device:
            raise ValueError("all indexed weight banks must share one CUDA device")
        elif int(bank.shape[0]) != route_count:
            raise ValueError("all indexed weight banks must contain the same routes")
        guards.append(TensorGuard.capture(name, bank))

    assert route_count is not None  # noqa: S101 - validated nonempty bank invariant
    validate_packed_group_range(
        route_count=route_count,
        groups_per_route=len(banks),
        path_width=path_width,
    )
    return banks, route_count, tuple(guards)


def _capture_guard_sources(
    guard_sources: Sequence[torch.Tensor] | None,
    *,
    device: torch.device,
) -> tuple[TensorGuard, ...] | None:
    if guard_sources is None:
        return None
    if isinstance(guard_sources, torch.Tensor):
        raise TypeError("guard_sources must be a sequence of tensors")
    sources = tuple(guard_sources)
    if not sources:
        raise ValueError("guard_sources must be non-empty when provided")
    guards: list[TensorGuard] = []
    for index, source in enumerate(sources):
        name = f"guard_sources[{index}]"
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if source.device != device or source.device.type != "cuda":
            raise ValueError(f"{name} must share the indexed weight CUDA device")
        if source.requires_grad:
            raise ValueError(f"{name} must be frozen (requires_grad=False)")
        guards.append(TensorGuard.capture(name, source))
    return tuple(guards)


@dataclass(frozen=True, slots=True)
class _PreparedWeightPack:
    forward_big: torch.Tensor = field(repr=False)
    forward_small: torch.Tensor = field(repr=False)
    backward_big: torch.Tensor = field(repr=False)
    backward_small: torch.Tensor = field(repr=False)
    source_guards: tuple[TensorGuard, ...] = field(repr=False)
    derived_guards: tuple[TensorGuard, ...] = field(repr=False)

    @property
    def device(self) -> torch.device:
        return self.forward_big.device

    def check(self) -> None:
        for guard in (*self.source_guards, *self.derived_guards):
            guard.check()


def _pack_all_routes(
    banks: tuple[torch.Tensor, ...],
    paths: tuple[IndexedLinearPath, ...],
    *,
    path_width: int,
    source_guards: tuple[TensorGuard, ...],
) -> _PreparedWeightPack:
    """Pack `[route, path, K, N]` without selecting occupied routes."""
    with torch.inference_mode(False):
        scaled = torch.stack(
            [bank * path.coefficient for bank, path in zip(banks, paths, strict=True)],
            dim=1,
        )
        route_count, groups_per_route = scaled.shape[:2]
        canonical_kn = scaled.contiguous().reshape(
            route_count * groups_per_route,
            path_width,
            path_width,
        )
        backward = pack_bf16x6_weights(
            canonical_kn,
            name="all-route coefficient-scaled indexed weights",
        )
        forward = backward.transpose_last_two()

    derived = (
        forward.leading,
        forward.residuals,
        backward.leading,
        backward.residuals,
    )
    return _PreparedWeightPack(
        forward_big=forward.leading,
        forward_small=forward.residuals,
        backward_big=backward.leading,
        backward_small=backward.residuals,
        source_guards=source_guards,
        derived_guards=tuple(
            TensorGuard.capture(name, tensor)
            for name, tensor in zip(
                (
                    "packed forward leading weights",
                    "packed forward residual weights",
                    "packed backward leading weights",
                    "packed backward residual weights",
                ),
                derived,
                strict=True,
            )
        ),
    )


@dataclass(frozen=True, slots=True)
class _PreparedSystemSchedule:
    """One fixed species order represented as full tensor-core route tiles."""

    permutation: torch.Tensor = field(repr=False)
    forward_tasks: torch.Tensor = field(repr=False)
    backward_tasks: torch.Tensor = field(repr=False)
    species_guard: TensorGuard = field(repr=False)
    derived_guards: tuple[TensorGuard, ...] = field(repr=False)
    route_counts: tuple[int, ...]
    occupied_routes: tuple[int, ...]
    rows: int
    all_tiles_full: bool
    backward_zero_fill_task_count: int

    def check(self) -> None:
        self.species_guard.check()
        for guard in self.derived_guards:
            guard.check()


def _task_rows(
    route_counts: tuple[int, ...],
    components: tuple[_DirectionComponent, ...],
    *,
    groups_per_route: int,
) -> tuple[list[tuple[int, int, int, int, int]], int]:
    """Build real GEMM tasks and count logical zero destination tiles.

    A backward-only component with ``local_group < 0`` has no contributing
    path.  Its logical destination tile is counted but deliberately omitted
    from the launch table; the input-adjoint allocation supplies those zeros.
    """
    rows: list[tuple[int, int, int, int, int]] = []
    omitted_zero_tile_count = 0
    sorted_start = 0
    for route, count in enumerate(route_counts):
        if count == 0:
            continue
        for component in components:
            for tile_start in range(sorted_start, sorted_start + count, TILE_ROWS):
                valid_rows = min(TILE_ROWS, sorted_start + count - tile_start)
                if component.local_group < 0:
                    omitted_zero_tile_count += 1
                    continue
                group = route * groups_per_route + component.local_group
                rows.append(
                    (
                        tile_start,
                        valid_rows,
                        component.destination_offset,
                        group,
                        component.source_offset,
                    )
                )
        sorted_start += count
    return rows, omitted_zero_tile_count


def _bind_schedule(
    plan: PreparedIndexedLinear,
    species: torch.Tensor,
) -> _PreparedSystemSchedule:
    if not isinstance(species, torch.Tensor):
        raise TypeError("species must be a torch.Tensor")
    if species.device != plan.device or species.device.type != "cuda":
        raise ValueError("species and prepared indexed weights must share one CUDA device")
    if species.dtype not in (torch.int32, torch.int64):
        raise TypeError("species must contain int32 or int64 route IDs")
    if species.ndim != 1 or int(species.shape[0]) <= 0:
        raise ValueError("species must be a non-empty vector")
    if int(species.numel()) > INT32_MAX:
        raise ValueError("species row count exceeds the int32 kernel range")
    if species.requires_grad:
        raise ValueError("species must not require gradients")

    plan._check_prepared()
    species_guard = TensorGuard.capture("bound species", species)
    with torch.inference_mode(False):
        species_i64 = species.to(dtype=torch.int64).contiguous()
        minimum = int(species_i64.min().item())
        maximum = int(species_i64.max().item())
        if minimum < 0 or maximum >= plan.route_count:
            raise ValueError(
                f"species route IDs must lie in [0, {plan.route_count}); "
                f"observed [{minimum}, {maximum}]"
            )
        counts_tensor = torch.bincount(species_i64, minlength=plan.route_count)
        route_counts = tuple(int(value) for value in counts_tensor.cpu().tolist())
        permutation = torch.argsort(species_i64, stable=True).to(torch.int32).contiguous()

    occupied_routes = tuple(route for route, count in enumerate(route_counts) if count > 0)
    forward_rows, _ = _task_rows(
        route_counts,
        plan._forward_components,
        groups_per_route=plan.groups_per_route,
    )
    backward_rows, backward_zero_fill = _task_rows(
        route_counts,
        plan._backward_components,
        groups_per_route=plan.groups_per_route,
    )
    if not forward_rows or not backward_rows:
        raise ValueError("indexed task tables must contain at least one task")
    if len(forward_rows) > INT32_MAX or len(backward_rows) > INT32_MAX:
        raise ValueError("indexed task count exceeds the int32 kernel range")
    with torch.inference_mode(False):
        forward_tasks = (
            torch.tensor(
                forward_rows,
                dtype=torch.int32,
                device=plan.device,
            )
            .reshape(-1, 5)
            .contiguous()
        )
        backward_tasks = (
            torch.tensor(
                backward_rows,
                dtype=torch.int32,
                device=plan.device,
            )
            .reshape(-1, 5)
            .contiguous()
        )

    species_guard.check()
    plan._check_prepared()
    tensors = (permutation, forward_tasks, backward_tasks)
    guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in zip(
            ("bound permutation", "bound forward tasks", "bound backward tasks"),
            tensors,
            strict=True,
        )
    )
    return _PreparedSystemSchedule(
        permutation=permutation,
        forward_tasks=forward_tasks,
        backward_tasks=backward_tasks,
        species_guard=species_guard,
        derived_guards=guards,
        route_counts=route_counts,
        occupied_routes=occupied_routes,
        rows=int(species.numel()),
        all_tiles_full=all(count % TILE_ROWS == 0 for count in route_counts if count),
        backward_zero_fill_task_count=backward_zero_fill,
    )


@dataclass(frozen=True, slots=True)
class IndexedBF16x6RuntimeInfo:
    """Auditable checkpoint-pack and fixed-system task-table sizes.

    ``backward_task_count`` counts launched real GEMM tiles.
    ``backward_zero_fill_task_count`` counts logical zero destination tiles
    omitted from that table and supplied by zero-initializing the dX result.
    """

    backend: str
    prepare_calls: int
    bind_calls: int
    route_count: int
    occupied_routes: tuple[int, ...]
    rows: int
    packed_group_count: int
    forward_task_count: int
    backward_task_count: int
    backward_zero_fill_task_count: int
    path_width: int
    block_k: int
    backward_block_k: int
    all_tiles_full: bool


@dataclass(frozen=True, slots=True)
class PreparedIndexedLinear:
    """All-route checkpoint state reusable across fixed-system bindings."""

    paths: tuple[IndexedLinearPath, ...]
    route_count: int
    input_width: int
    output_width: int
    path_width: int
    block_k: int
    backward_block_k: int
    _weights: _PreparedWeightPack = field(repr=False)
    _forward_components: tuple[_DirectionComponent, ...] = field(repr=False)
    _backward_components: tuple[_DirectionComponent, ...] = field(repr=False)

    @property
    def backend(self) -> str:
        """Return the MACE indexed kernel backend name."""
        return backend_for_device(self.device)

    @property
    def device(self) -> torch.device:
        """Return the CUDA device that owns the packed checkpoint state."""
        return self._weights.device

    @property
    def groups_per_route(self) -> int:
        """Return the number of independently weighted paths per route."""
        return len(self.paths)

    @property
    def packed_group_count(self) -> int:
        """Return the total number of all-route packed matrices."""
        return self.route_count * self.groups_per_route

    def _check_prepared(self) -> None:
        self._weights.check()

    def bind(self, species: torch.Tensor) -> BoundPreparedIndexedLinear:
        """Bind one immutable row ordering without repacking checkpoint weights."""
        return BoundPreparedIndexedLinear(self, _bind_schedule(self, species))


@dataclass(frozen=True, slots=True)
class BoundPreparedIndexedLinear:
    """One prepared all-route linear bound to one exact species tensor."""

    plan: PreparedIndexedLinear
    _schedule: _PreparedSystemSchedule = field(repr=False)

    @property
    def backend(self) -> str:
        """Return the MACE indexed kernel backend name."""
        return self.plan.backend

    @property
    def rows(self) -> int:
        """Return the number of rows in the bound system."""
        return self._schedule.rows

    @property
    def input_width(self) -> int:
        """Return the flattened source width."""
        return self.plan.input_width

    @property
    def output_width(self) -> int:
        """Return the flattened destination width."""
        return self.plan.output_width

    @property
    def bound_species(self) -> torch.Tensor:
        """Return the exact categorical tensor authenticated during binding."""
        return self._schedule.species_guard.source

    def runtime_info(self) -> IndexedBF16x6RuntimeInfo:
        """Return immutable pack and bound-schedule metadata."""
        return IndexedBF16x6RuntimeInfo(
            backend=self.backend,
            prepare_calls=1,
            bind_calls=1,
            route_count=self.plan.route_count,
            occupied_routes=self._schedule.occupied_routes,
            rows=self.rows,
            packed_group_count=self.plan.packed_group_count,
            forward_task_count=int(self._schedule.forward_tasks.shape[0]),
            backward_task_count=int(self._schedule.backward_tasks.shape[0]),
            backward_zero_fill_task_count=self._schedule.backward_zero_fill_task_count,
            path_width=self.plan.path_width,
            block_k=self.plan.block_k,
            backward_block_k=self.plan.backward_block_k,
            all_tiles_full=self._schedule.all_tiles_full,
        )

    def _check_prepared(self) -> None:
        self.plan._check_prepared()
        self._schedule.check()

    def _validate_source(self, source: torch.Tensor) -> None:
        if not isinstance(source, torch.Tensor):
            raise TypeError("source must be a torch.Tensor")
        if source.device != self.plan.device or source.device.type != "cuda":
            raise ValueError("source and indexed BF16x6 state must share one CUDA device")
        if source.dtype != torch.float32:
            raise TypeError("source must have dtype torch.float32")
        if source.ndim != 2 or source.shape[0] != self.rows:
            raise ValueError(f"source must have shape [{self.rows}, {self.input_width}]")
        if source.shape[1] != self.input_width:
            raise ValueError(f"source must have shape [{self.rows}, {self.input_width}]")
        if not source.is_contiguous():
            raise ValueError("source must be contiguous")
        if not is_compiler_visible_tracing():
            validate_tensor_alignment(source, name="indexed BF16x6 source")
            validate_flattened_address_range(
                rows=int(source.shape[0]),
                width=max(self.input_width, self.output_width),
                name="indexed BF16x6 source",
            )

    def _call(
        self,
        source: torch.Tensor,
        *,
        bound_weight: torch.Tensor | None = None,
        weight_binding_metadata: tuple[int, ...] = (),
    ) -> torch.Tensor:
        compiling = is_compiler_visible_tracing()
        if not compiling:
            validate_cuda_autocast_disabled()
            self._check_prepared()
        self._validate_source(source)
        guard_tensors, guard_sentinels = custom_op_guard_state(
            self.plan._weights.source_guards,
            self.plan._weights.derived_guards,
            (self._schedule.species_guard,),
            self._schedule.derived_guards,
        )
        return fastf32_indexed_linear(
            source,
            self.plan._weights.forward_big,
            self.plan._weights.forward_small,
            self.plan._weights.backward_big,
            self.plan._weights.backward_small,
            self._schedule.permutation,
            self._schedule.forward_tasks,
            self._schedule.backward_tasks,
            bound_weight,
            list(weight_binding_metadata),
            self.plan.block_k,
            self.plan.backward_block_k,
            self.input_width,
            self.output_width,
            self.plan.path_width,
            self.plan.route_count,
            self.plan.groups_per_route,
            self._schedule.all_tiles_full,
            self._schedule.backward_zero_fill_task_count > 0,
            guard_tensors,
            guard_sentinels,
        )

    def _call_from_module(
        self,
        source: torch.Tensor,
        *,
        weight: torch.Tensor,
        weight_binding_metadata: tuple[int, ...],
    ) -> torch.Tensor:
        """Expose a live native parameter to Dynamo while using its frozen pack."""
        return self._call(
            source,
            bound_weight=weight,
            weight_binding_metadata=weight_binding_metadata,
        )

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        """Apply the bound one-launch indexed forward."""
        return self._call(source)


def prepare_indexed_linear(
    weights: Sequence[torch.Tensor],
    paths: Sequence[IndexedLinearPath],
    input_width: int,
    output_width: int,
    *,
    block_k: int = 32,
    backward_block_k: int | None = None,
    guard_sources: Sequence[torch.Tensor] | None = None,
) -> PreparedIndexedLinear:
    """Pack every route once and prepare direct-store forward/dX path maps.

    Each item in ``weights`` is a canonical FP32 ``[route, K, N]`` bank for the
    corresponding path.  No route is selected here: even routes absent from the
    first bound system remain packed and can be reused by later bindings.
    """
    input_width = require_plain_int("input_width", input_width, positive=True)
    output_width = require_plain_int("output_width", output_width, positive=True)
    block_k = validate_block_k(block_k, name="block_k")
    backward_block_k = (
        block_k
        if backward_block_k is None
        else validate_block_k(backward_block_k, name="backward_block_k")
    )
    specs = _validate_paths(
        paths,
        input_width=input_width,
        output_width=output_width,
    )
    path_width = specs[0].path_width
    if path_width % block_k:
        raise ValueError(f"block_k={block_k} must divide path_width={path_width}")
    if path_width % backward_block_k:
        raise ValueError(f"backward_block_k={backward_block_k} must divide path_width={path_width}")
    banks, route_count, bank_guards = _validate_weight_banks(
        weights,
        path_count=len(specs),
        path_width=path_width,
    )
    validate_block_ks(
        banks[0].device,
        block_k=block_k,
        backward_block_k=backward_block_k,
        path_width=path_width,
    )
    explicit_guards = _capture_guard_sources(
        guard_sources,
        device=banks[0].device,
    )
    source_guards = bank_guards if explicit_guards is None else explicit_guards
    packed = _pack_all_routes(
        banks,
        specs,
        path_width=path_width,
        source_guards=source_guards,
    )
    for guard in (*bank_guards, *source_guards):
        guard.check()
    forward_components = _make_direction_components(
        specs,
        backward=False,
        destination_width=output_width,
    )
    backward_components = _make_direction_components(
        specs,
        backward=True,
        destination_width=input_width,
    )
    return PreparedIndexedLinear(
        paths=specs,
        route_count=route_count,
        input_width=input_width,
        output_width=output_width,
        path_width=path_width,
        block_k=block_k,
        backward_block_k=backward_block_k,
        _weights=packed,
        _forward_components=forward_components,
        _backward_components=backward_components,
    )


# Keep both spellings while the MACE adapter migrates to the explicit grouped name.
prepare_indexed_grouped_linear = prepare_indexed_linear


__all__ = [
    "BACKEND_SM80",
    "BACKEND_SM90",
    "PATH_WIDTH",
    "TILE_ROWS",
    "BoundPreparedIndexedLinear",
    "IndexedBF16x6RuntimeInfo",
    "IndexedLinearPath",
    "PreparedIndexedLinear",
    "prepare_indexed_grouped_linear",
    "prepare_indexed_linear",
]
