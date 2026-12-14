# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Static planning for architecture-native grouped forward and input dX.

Preparation folds path coefficients into frozen square matrices, packs their
residual representations, and builds the forward and reverse reduction tables.
Adaptive FP16x3 computes row scales for each call before launching the GEMM.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Literal, cast

import torch

from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import (
    pack_bf16x6_weights,
)
from nvalchemi_models._kernels.fastf32.linear._registry import (
    get_backend,
    import_backend_component,
)
from nvalchemi_models._kernels.fastf32.linear._validation import (
    _INT32_MAX,
    _is_compiler_visible_tracing,
    _validate_cuda_autocast_disabled,
    _validate_flattened_address_range,
    _validate_packed_group_range,
    _validate_tensor_alignment,
)
from nvalchemi_models._kernels.fastf32.linear.custom_ops import fastf32_grouped_linear
from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
    PreparedRouteSchedule,
)
from nvalchemi_models._kernels.fastf32.validation import (
    CallCounters as _CallCounters,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TensorGuard as _TensorGuard,
)
from nvalchemi_models._kernels.fastf32.validation import (
    custom_op_guard_state as _custom_op_guard_state,
)
from nvalchemi_models._kernels.fastf32.validation import (
    require_plain_int as _require_plain_int,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_block_k as _validate_block_k,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

TILE_ROWS = 64
PATH_WIDTH = 128
_SUPPORTED_PATH_WIDTHS = frozenset({96, PATH_WIDTH})
GROUPED_SM80_BACKEND = "bf16x6_grouped_sm80_hmma_cpasync_bn128"
GROUPED_SM90_BACKEND = "bf16x6_grouped_rs_bn128"
# Retain the original SM90 name for callers that use the legacy constant.
BACKEND = GROUPED_SM90_BACKEND

SchedulerPolicy = Literal["nvidia", "balanced"]
CTACapPerSM = Literal[1, 2, 3, 4]
GroupedArithmetic = Literal["bf16x6", "fp16x3"]


def _validate_path_width(value: object, *, name: str = "path_width") -> int:
    """Return one qualified compile-time grouped-path width."""
    path_width = _require_plain_int(name, value, positive=True)
    if path_width not in _SUPPORTED_PATH_WIDTHS:
        supported = ", ".join(str(width) for width in sorted(_SUPPORTED_PATH_WIDTHS))
        raise ValueError(f"{name} must be one of: {supported}")
    return path_width


def _resolve_backward_block_k(
    block_k: int,
    backward_block_k: object | None,
) -> int:
    if backward_block_k is None:
        return block_k
    return _validate_block_k(backward_block_k, name="backward_block_k")


def _validate_cta_cap_per_sm(name: str, value: object) -> CTACapPerSM:
    value = _require_plain_int(name, value, positive=True)
    if value > 4:
        raise ValueError(f"{name} must be between 1 and 4")
    return cast("CTACapPerSM", value)


def _validate_scheduler_policy(value: object) -> SchedulerPolicy | None:
    if value not in (None, "nvidia", "balanced"):
        raise ValueError("scheduler_policy must be None, 'nvidia', or 'balanced'")
    return cast("SchedulerPolicy | None", value)


@dataclass(frozen=True, slots=True)
class GroupedLinearPath:
    """Describe one shared-weight square repeated linear path.

    Offsets are FP32 element offsets in one row of the flat source and
    destination. ``repeat_count`` expands a path into adjacent components, each
    ``path_width`` channels wide, that reuse the same matrix. Preparation folds the
    scalar ``coefficient`` into that frozen matrix.
    """

    input_offset: int
    output_offset: int
    repeat_count: int = 1
    coefficient: float = 1.0
    path_width: int = PATH_WIDTH

    def __post_init__(self) -> None:
        """Validate and canonicalize one path description."""
        _require_plain_int("input_offset", self.input_offset)
        _require_plain_int("output_offset", self.output_offset)
        _require_plain_int("repeat_count", self.repeat_count, positive=True)
        path_width = _validate_path_width(self.path_width)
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
        if self.input_offset > _INT32_MAX - component_width:
            raise ValueError("path input components exceed the int32 kernel range")
        if self.output_offset > _INT32_MAX - component_width:
            raise ValueError("path output components exceed the int32 kernel range")


@dataclass(frozen=True, slots=True)
class GroupedLinearRuntimeInfo:
    """Snapshot of one prepared plan's routing and launch intentions."""

    backend: str
    prepare_calls: int
    forward_calls: int
    backward_calls: int
    fallback_calls: int
    group_count: int
    expanded_path_count: int
    path_width: int
    block_k: int
    backward_block_k: int
    forward_cta_cap_per_sm: CTACapPerSM
    backward_cta_cap_per_sm: CTACapPerSM


def _runtime_backend(device: torch.device) -> str:
    """Return the grouped implementation selected by the prepared device."""
    return get_backend(device).grouped_gemm_runtime_name


def _validate_backend_tuning(
    device: torch.device,
    *,
    block_k: int,
    backward_block_k: int,
    forward_cta_cap_per_sm: int,
    backward_cta_cap_per_sm: int,
) -> None:
    """Reject launch bounds that cannot reside on the selected architecture."""
    backend = get_backend(device)
    for direction, direction_block_k, requested in (
        ("forward", block_k, forward_cta_cap_per_sm),
        ("backward", backward_block_k, backward_cta_cap_per_sm),
    ):
        maximum = backend.maximum_persistent_cta_cap(direction_block_k)
        if requested > maximum:
            raise ValueError(
                f"{backend.name} {direction} with block_k={direction_block_k} supports "
                f"cta_cap_per_sm <= {maximum}; got {requested}"
            )


def _load_grouped_backend(device: torch.device) -> Callable[..., torch.Tensor]:
    """Validate and return the selected complete kernel's launch function."""
    from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime

    backend = get_backend(device)
    require_cute_runtime(device)
    native_module = import_backend_component(backend, "grouped_gemm_module")
    if getattr(native_module, "CUTE_AVAILABLE", None) is not True:
        import_error = getattr(native_module, "_IMPORT_ERROR", None)
        detail = ""
        if isinstance(import_error, BaseException):
            detail = f": {type(import_error).__name__}: {import_error}"
        raise RuntimeError(
            f"{backend.grouped_gemm_module} could not load its CuTe implementation{detail}"
        ) from (import_error if isinstance(import_error, BaseException) else None)
    run_direction = getattr(native_module, "run_direction", None)
    if not callable(run_direction):
        raise RuntimeError(f"{backend.grouped_gemm_module} does not export callable run_direction")
    return run_direction


def _validate_paths(
    paths: Sequence[GroupedLinearPath],
    *,
    group_count: int,
    input_width: int,
    output_width: int,
) -> tuple[GroupedLinearPath, ...]:
    specs = tuple(paths)
    if not specs or len(specs) != group_count:
        raise ValueError("weights and paths must have the same non-zero length")
    if any(not isinstance(path, GroupedLinearPath) for path in specs):
        raise TypeError("every path must be a GroupedLinearPath")

    path_width = specs[0].path_width
    if any(path.path_width != path_width for path in specs):
        raise ValueError("all grouped paths must use the same path_width")
    if input_width % path_width or output_width % path_width:
        raise ValueError(
            f"input_width and output_width must be multiples of path_width={path_width}"
        )

    for index, path in enumerate(specs):
        input_stop = path.input_offset + path.repeat_count * path_width
        output_stop = path.output_offset + path.repeat_count * path_width
        if input_stop > input_width:
            raise ValueError(f"paths[{index}] input components exceed input_width={input_width}")
        if output_stop > output_width:
            raise ValueError(f"paths[{index}] output components exceed output_width={output_width}")
    return specs


def _validate_weights(
    weights: Sequence[torch.Tensor],
    *,
    path_width: int,
) -> tuple[tuple[torch.Tensor, ...], int, tuple[_TensorGuard, ...]]:
    path_width = _validate_path_width(path_width)
    if isinstance(weights, torch.Tensor):
        raise TypeError("weights must be a sequence of square path matrices or route banks")
    tensors = tuple(weights)
    if not tensors:
        raise ValueError("weights must contain at least one tensor")
    if len(tensors) > _INT32_MAX:
        raise ValueError("the number of weights exceeds the int32 kernel range")

    first_device: torch.device | None = None
    route_count: int | None = None
    banks: list[torch.Tensor] = []
    guards: list[_TensorGuard] = []
    for index, weight in enumerate(tensors):
        name = f"weights[{index}]"
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if weight.device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA tensor")
        if weight.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if weight.ndim == 2 and tuple(weight.shape) == (path_width, path_width):
            bank = weight.unsqueeze(0)
        elif weight.ndim == 3 and tuple(weight.shape[1:]) == (
            path_width,
            path_width,
        ):
            bank = weight
        else:
            raise ValueError(
                f"{name} must have shape [{path_width},{path_width}] or "
                f"[routes,{path_width},{path_width}]"
            )
        if any(stride <= 0 for stride in weight.stride()):
            raise ValueError(f"{name} must have positive strides")
        if weight.requires_grad:
            raise ValueError(f"{name} must be frozen (requires_grad=False)")
        if first_device is None:
            first_device = weight.device
        elif weight.device != first_device:
            raise ValueError("all weights must be on the same CUDA device")
        if route_count is None:
            route_count = int(bank.shape[0])
            if route_count <= 0:
                raise ValueError("at least one route is required")
        elif int(bank.shape[0]) != route_count:
            raise ValueError("all weight banks must contain the same routes")
        banks.append(bank)
        guards.append(_TensorGuard.capture(name, weight))

    assert route_count is not None  # noqa: S101 - nonempty validated tensor sequence
    _validate_packed_group_range(
        route_count=route_count,
        groups_per_route=len(tensors),
        path_width=path_width,
    )
    return tuple(banks), route_count, tuple(guards)


def _validate_bias_metadata(
    bias: torch.Tensor | None,
    *,
    output_width: int,
    device: torch.device,
) -> None:
    """Validate an optional frozen dense-linear bias without packing it."""
    if bias is None:
        return
    if not isinstance(bias, torch.Tensor):
        raise TypeError("bias must be a torch.Tensor or None")
    if bias.dtype != torch.float32:
        raise TypeError("bias must have dtype torch.float32")
    if bias.ndim != 1 or tuple(bias.shape) != (output_width,):
        raise ValueError(f"bias must have shape [{output_width}]")
    if bias.device != device:
        raise ValueError("bias and weight must share a device")
    if bias.requires_grad:
        raise ValueError("bias must be frozen (requires_grad=False)")


def _prepare_bias(
    bias: torch.Tensor | None,
    *,
    output_width: int,
    device: torch.device,
    retain_source_guard: bool = True,
) -> tuple[torch.Tensor | None, tuple[_TensorGuard, ...]]:
    """Copy an optional bias into an aligned immutable epilogue buffer."""
    _validate_bias_metadata(bias, output_width=output_width, device=device)
    if bias is None:
        return None, ()
    if bias.device.type != "cuda":
        raise ValueError("bias must be a CUDA tensor")

    source_guard = _TensorGuard.capture("source bias", bias)
    # Clone even a contiguous offset view so the kernel always receives an
    # independently aligned vector while stale-state checks retain the source.
    with torch.inference_mode(False):
        packed_bias = bias.clone(memory_format=torch.contiguous_format)
    packed_guard = _TensorGuard.capture("packed bias", packed_bias)
    source_guard.check()
    guards = (source_guard, packed_guard) if retain_source_guard else (packed_guard,)
    return packed_bias, guards


def _pack_weights(
    weights: tuple[torch.Tensor, ...],
    paths: tuple[GroupedLinearPath, ...],
    *,
    path_width: int = PATH_WIDTH,
    arithmetic: GroupedArithmetic = "bf16x6",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Canonical matrices are [input, output].  A direction kernel consumes
    # [destination, source], hence forward transposes and dX does not.
    # [route, local_group, K, N] is flattened route-major. For one route this
    # is byte-for-byte the established [group, K, N] packing order.
    with torch.inference_mode(False):
        scaled = torch.stack(
            [weight * path.coefficient for weight, path in zip(weights, paths, strict=True)],
            dim=1,
        )
        route_count, groups_per_route = scaled.shape[:2]
        canonical = scaled.contiguous().reshape(
            route_count * groups_per_route,
            path_width,
            path_width,
        )
        if arithmetic == "fp16x3":
            scaled = canonical * 256.0
            leading = scaled.to(torch.float16)
            if not bool(torch.isfinite(leading).all().item()):
                raise ValueError("scaled grouped FP16x3 weights must be finite and fit FP16")
            residual = (scaled - leading.float()).to(torch.float16)
            return (
                leading.transpose(-2, -1).contiguous(),
                residual.transpose(-2, -1).contiguous(),
                leading,
                residual,
            )
        backward = pack_bf16x6_weights(
            canonical,
            name="coefficient-scaled weights",
        )
        forward = backward.transpose_last_two()
        return (
            forward.leading,
            forward.residuals,
            backward.leading,
            backward.residuals,
        )


@dataclass(frozen=True, slots=True)
class _PreparedWeightPack:
    """Immutable forward/dX weights with stale-state guards."""

    forward_big: torch.Tensor = field(repr=False)
    forward_small: torch.Tensor = field(repr=False)
    backward_big: torch.Tensor = field(repr=False)
    backward_small: torch.Tensor = field(repr=False)
    route_count: int
    source_guards: tuple[_TensorGuard, ...] = field(repr=False)
    derived_guards: tuple[_TensorGuard, ...] = field(repr=False)

    @property
    def device(self) -> torch.device:
        return self.forward_big.device

    def check(self) -> None:
        for guard in (*self.source_guards, *self.derived_guards):
            guard.check()


def _prepare_weight_pack(
    weights: Sequence[torch.Tensor],
    paths: tuple[GroupedLinearPath, ...],
    *,
    path_width: int,
    guard_sources: Sequence[torch.Tensor] | None = None,
    retain_source_guards: bool = True,
    arithmetic: GroupedArithmetic = "bf16x6",
) -> tuple[_PreparedWeightPack, Callable[..., torch.Tensor]]:
    """Split canonical frozen weights once for matched forward and dX."""
    tensors, route_count, block_guards = _validate_weights(weights, path_width=path_width)
    if arithmetic == "fp16x3" and (
        route_count < 2 or _runtime_backend(tensors[0].device) != GROUPED_SM90_BACKEND
    ):
        raise ValueError("adaptive grouped FP16x3 requires a multi-route SM90 plan")
    run_direction = _load_grouped_backend(tensors[0].device)
    if len(tensors) != len(paths):
        raise ValueError("weights and paths must have the same non-zero length")
    if guard_sources is None:
        source_guards = block_guards
    else:
        source_guards = tuple(
            _TensorGuard.capture(f"source weights[{index}]", tensor)
            for index, tensor in enumerate(guard_sources)
        )
    forward_big, forward_small, backward_big, backward_small = _pack_weights(
        tensors,
        paths,
        path_width=path_width,
        arithmetic=arithmetic,
    )
    # Recheck every block once to catch mutation during preparation. Runtime
    # can retain fewer root-equivalent guards for specialized dense matrices.
    for guard in (*block_guards, *source_guards):
        guard.check()
    derived_guards = tuple(
        _TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("packed forward weight_big", forward_big),
            ("packed forward weight_small", forward_small),
            ("packed backward weight_big", backward_big),
            ("packed backward weight_small", backward_small),
        )
    )
    return (
        _PreparedWeightPack(
            forward_big=forward_big,
            forward_small=forward_small,
            backward_big=backward_big,
            backward_small=backward_small,
            route_count=route_count,
            source_guards=source_guards if retain_source_guards else (),
            derived_guards=derived_guards,
        ),
        run_direction,
    )


def _make_work_table(
    paths: tuple[GroupedLinearPath, ...],
    *,
    backward: bool,
    destination_width: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if not paths:
        raise ValueError("paths must contain at least one grouped path")
    path_width = paths[0].path_width
    if any(path.path_width != path_width for path in paths):
        raise ValueError("all grouped paths must use the same path_width")
    contributions: dict[int, list[tuple[int, int]]] = {
        offset: [] for offset in range(0, destination_width, path_width)
    }
    for group_index, path in enumerate(paths):
        for component in range(path.repeat_count):
            input_offset = path.input_offset + component * path_width
            output_offset = path.output_offset + component * path_width
            if backward:
                input_offset, output_offset = output_offset, input_offset
            contributions[output_offset].append((group_index, input_offset))

    max_contributions = max(1, *(len(items) for items in contributions.values()))
    rows: list[list[int]] = []
    for output_offset, items in contributions.items():
        row = [output_offset, len(items)]
        for group_index, input_offset in items:
            row.extend((group_index, input_offset))
        row.extend((-1, 0) * (max_contributions - len(items)))
        rows.append(row)
    with torch.inference_mode(False):
        table = torch.tensor(rows, dtype=torch.int32, device=device)
    return table.reshape(len(rows), 2 + 2 * max_contributions).contiguous(), max_contributions


class _GroupedLinearAutograd(torch.autograd.Function):
    """Attach the one-launch source adjoint to the frozen forward."""

    @staticmethod
    def forward(
        ctx: object,
        source: torch.Tensor,
        row_tiles: torch.Tensor | None,
        plan: PreparedGroupedLinear,
    ) -> torch.Tensor:
        ctx.plan = plan  # type: ignore[attr-defined]
        ctx.has_row_tiles = row_tiles is not None  # type: ignore[attr-defined]
        if row_tiles is not None:
            ctx.save_for_backward(row_tiles)
        return plan._run_forward(source.detach(), row_tiles)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: object,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        _validate_cuda_autocast_disabled()
        plan = ctx.plan  # type: ignore[attr-defined]
        row_tiles = None
        if ctx.has_row_tiles:  # type: ignore[attr-defined]
            (row_tiles,) = ctx.saved_tensors
        return plan._run_backward(grad_output.contiguous(), row_tiles), None, None


@dataclass(frozen=True, slots=True, eq=False)
class GroupedLinearOperands:
    """Borrowed, read-only operands for composing a native grouped linear.

    These tensors remain owned by the prepared plan. Don't mutate or replace
    them. The guard tuples are paired inputs for
    :func:`nvalchemi_models._kernels.fastf32.validation.check_guard_versions`.
    A routed kernel must also validate its schedule and guard its table.
    """

    forward_big: torch.Tensor = field(repr=False)
    forward_small: torch.Tensor = field(repr=False)
    forward_work: torch.Tensor = field(repr=False)
    forward_max_contributions: int
    backward_big: torch.Tensor = field(repr=False)
    backward_small: torch.Tensor = field(repr=False)
    backward_work: torch.Tensor = field(repr=False)
    backward_max_contributions: int
    bias: torch.Tensor | None = field(repr=False)
    guard_tensors: tuple[torch.Tensor, ...] = field(repr=False)
    guard_sentinels: tuple[torch.Tensor, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class PreparedGroupedLinear:
    """Prepared grouped linear and input adjoint.

    Weights are frozen and autograd is provided only for ``source``.  The
    source row count may vary between calls and must remain positive.  Complete
    64-row tiles use the unpredicated fast path; at most one final partial tile
    is predicated.  Requesting a second derivative fails in the custom backward.
    """

    paths: tuple[GroupedLinearPath, ...]
    route_count: int
    input_width: int
    output_width: int
    path_width: int
    block_k: int
    backward_block_k: int
    scheduler_policy: SchedulerPolicy | None
    forward_cta_cap_per_sm: CTACapPerSM
    backward_cta_cap_per_sm: CTACapPerSM
    _weights: _PreparedWeightPack = field(repr=False)
    _forward_work: torch.Tensor = field(repr=False)
    _forward_max_contributions: int
    _backward_work: torch.Tensor = field(repr=False)
    _backward_max_contributions: int
    _work_guards: tuple[_TensorGuard, ...] = field(repr=False)
    _bias: torch.Tensor | None = field(repr=False)
    _bias_guards: tuple[_TensorGuard, ...] = field(repr=False)
    _run_direction: Callable[..., torch.Tensor] = field(repr=False, compare=False)
    _counters: _CallCounters = field(repr=False, compare=False)
    _operands: GroupedLinearOperands = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        guards, sentinels = _custom_op_guard_state(
            self._weights.source_guards,
            self._weights.derived_guards,
            self._work_guards,
            self._bias_guards,
        )
        object.__setattr__(
            self,
            "_operands",
            GroupedLinearOperands(
                forward_big=self._weights.forward_big,
                forward_small=self._weights.forward_small,
                forward_work=self._forward_work,
                forward_max_contributions=self._forward_max_contributions,
                backward_big=self._weights.backward_big,
                backward_small=self._weights.backward_small,
                backward_work=self._backward_work,
                backward_max_contributions=self._backward_max_contributions,
                bias=self._bias,
                guard_tensors=tuple(guards),
                guard_sentinels=tuple(sentinels),
            ),
        )

    def operands(self, schedule: PreparedRouteSchedule | None = None) -> GroupedLinearOperands:
        """Return the same operand record on every call, without a guard walk.

        If supplied, check the schedule's compatibility with this plan.
        Schedule-owned tensors are available through `schedule.operands()`.
        Call `check()` and `schedule.check()` for explicit eager mutation
        checks or pass their paired guard tensors to a compiled native op.
        """
        if schedule is not None:
            self._validate_route_schedule_metadata(schedule)
        return self._operands

    @property
    def arithmetic(self) -> GroupedArithmetic:
        """Return the arithmetic used by the frozen weight pack."""
        return "fp16x3" if self._weights.forward_big.dtype == torch.float16 else "bf16x6"

    @property
    def backend(self) -> str:
        """Return the runtime implementation selected for the prepared operands."""
        if self.arithmetic == "fp16x3":
            return "fp16x3_grouped_rs_bn128"
        return _runtime_backend(self._weights.device)

    @property
    def group_count(self) -> int:
        """Return the total number of packed groups across all routes."""
        return self.route_count * self.groups_per_route

    @property
    def groups_per_route(self) -> int:
        """Return the number of logical weight groups in each route."""
        return len(self.paths)

    @property
    def expanded_path_count(self) -> int:
        """Return the path count after expanding irrep components."""
        return sum(path.repeat_count for path in self.paths)

    @property
    def forward_work_count(self) -> int:
        """Return the number of destination blocks in the forward table."""
        return int(self._forward_work.shape[0])

    @property
    def backward_work_count(self) -> int:
        """Return the number of destination blocks in the adjoint table."""
        return int(self._backward_work.shape[0])

    @property
    def has_bias(self) -> bool:
        """Return whether the forward epilogue adds a prepared bias."""
        return self._bias is not None

    def runtime_info(self) -> GroupedLinearRuntimeInfo:
        """Return a snapshot of backend, tuning, and eager call counters."""
        return GroupedLinearRuntimeInfo(
            backend=self.backend,
            prepare_calls=1,
            forward_calls=self._counters.forward_calls,
            backward_calls=self._counters.backward_calls,
            fallback_calls=0,
            group_count=self.group_count,
            expanded_path_count=self.expanded_path_count,
            path_width=self.path_width,
            block_k=self.block_k,
            backward_block_k=self.backward_block_k,
            forward_cta_cap_per_sm=self.forward_cta_cap_per_sm,
            backward_cta_cap_per_sm=self.backward_cta_cap_per_sm,
        )

    def check(self) -> None:
        """Audit the frozen sources, packed buffers, and work-table identities."""
        self._weights.check()
        for guard in (*self._work_guards, *self._bias_guards):
            guard.check()

    _check_prepared = check

    def _validate_source(self, source: torch.Tensor, *, width: int, name: str) -> None:
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if source.device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA tensor")
        if source.device != self._weights.device:
            raise ValueError(f"{name} and prepared weights must share a CUDA device")
        if source.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if source.ndim != 2 or int(source.shape[1]) != width:
            raise ValueError(f"{name} must have shape [rows, {width}]")
        rows = int(source.shape[0])
        if rows <= 0:
            raise ValueError(f"{name} must contain at least one row")
        _validate_flattened_address_range(
            rows=rows,
            width=max(self.input_width, self.output_width),
            name=name,
        )
        if not source.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        _validate_tensor_alignment(source, name=name)

    def _validate_row_tiles(self, row_tiles: torch.Tensor | None) -> None:
        """Validate a private table already authenticated by its schedule."""
        if row_tiles is None:
            if self.route_count > 1:
                raise ValueError("multiple routes require a non-empty row schedule")
            return
        if row_tiles.device != self._weights.device:
            raise ValueError("row tiles and prepared weights must share a CUDA device")
        if row_tiles.dtype != torch.int32 or row_tiles.ndim != 2:
            raise ValueError("row tiles must be a rank-two int32 tensor")
        if row_tiles.shape[1] != 4 or not row_tiles.is_contiguous():
            raise ValueError("row tiles must be contiguous with shape [tiles,4]")
        if self.route_count == 1:
            raise ValueError("the one-route specialization does not consume row tiles")
        if self.route_count > 1 and row_tiles.shape[0] == 0:
            raise ValueError("multiple routes require a non-empty row schedule")

    def _validate_route_schedule_metadata(self, schedule: PreparedRouteSchedule) -> None:
        """Validate fixed host metadata before binding an opaque schedule."""
        if not isinstance(schedule, PreparedRouteSchedule):
            raise TypeError("schedule must be created with build_route_row_schedule_device()")
        if self.route_count == 1:
            raise ValueError("the one-route specialization does not use a route schedule")
        if schedule.route_count != self.route_count:
            raise ValueError("route schedule route_count does not match the prepared weight banks")
        if schedule.tile_rows != TILE_ROWS:
            raise ValueError(f"route schedule tile_rows must equal {TILE_ROWS}")
        if schedule.device != self._weights.device:
            raise ValueError("route schedule and prepared weights must share a CUDA device")

    def _validate_route_schedule(self, schedule: PreparedRouteSchedule) -> None:
        # Use the shared method to retain the legacy validation entry point.
        PreparedGroupedLinear._validate_route_schedule_metadata(self, schedule)
        schedule.check()

    def bind_route_schedule(
        self,
        schedule: PreparedRouteSchedule,
    ) -> BoundPreparedGroupedLinear:
        """Bind an authenticated fixed system layout to a routed weight plan."""
        return BoundPreparedGroupedLinear(self, schedule)

    def _run_forward(
        self,
        source: torch.Tensor,
        row_tiles: torch.Tensor | None = None,
        *,
        input_scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._check_prepared()
        self._validate_source(source, width=self.input_width, name="source")
        self._validate_row_tiles(row_tiles)
        result = self._run_direction(
            source.detach(),
            self._weights.forward_big,
            self._weights.forward_small,
            self._forward_work,
            block_k=self.block_k,
            max_contributions=self._forward_max_contributions,
            output_width=self.output_width,
            bias=self._bias,
            scheduler_policy=self.scheduler_policy,
            cta_cap_per_sm=self.forward_cta_cap_per_sm,
            row_tiles=row_tiles,
            input_scales=input_scales,
            route_count=self.route_count,
            groups_per_route=self.groups_per_route,
            path_width=self.path_width,
        )
        self._counters.forward_calls += 1
        return result

    def _run_backward(
        self,
        grad_output: torch.Tensor,
        row_tiles: torch.Tensor | None = None,
        *,
        input_scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._check_prepared()
        self._validate_source(
            grad_output,
            width=self.output_width,
            name="grad_output",
        )
        self._validate_row_tiles(row_tiles)
        result = self._run_direction(
            grad_output.detach(),
            self._weights.backward_big,
            self._weights.backward_small,
            self._backward_work,
            block_k=self.backward_block_k,
            max_contributions=self._backward_max_contributions,
            output_width=self.input_width,
            scheduler_policy=self.scheduler_policy,
            cta_cap_per_sm=self.backward_cta_cap_per_sm,
            row_tiles=row_tiles,
            input_scales=input_scales,
            route_count=self.route_count,
            groups_per_route=self.groups_per_route,
            path_width=self.path_width,
        )
        self._counters.backward_calls += 1
        return result

    def _call(
        self,
        source: torch.Tensor,
        row_tiles: torch.Tensor | None,
        schedule_guard: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        bound_weight: torch.Tensor | None = None,
        bound_bias: torch.Tensor | None = None,
        weight_binding_metadata: tuple[int, ...] = (),
        bias_binding_metadata: tuple[int, ...] = (),
        autocast_checked: bool = False,
    ) -> torch.Tensor:
        """Apply one authenticated routed or ordinary prepared forward."""
        compiling = _is_compiler_visible_tracing()
        if not compiling and not autocast_checked:
            _validate_cuda_autocast_disabled()
        if compiling:
            self._validate_row_tiles(row_tiles)
            # Expose tensor-owned plan state while keeping TVM-FFI opaque.
            guard_tensors = list(self._operands.guard_tensors)
            guard_sentinels = list(self._operands.guard_sentinels)
            if schedule_guard is not None:
                schedule_table, schedule_sentinel = schedule_guard
                guard_tensors.append(schedule_table)
                guard_sentinels.append(schedule_sentinel)
            return fastf32_grouped_linear(
                source,
                self._weights.forward_big,
                self._weights.forward_small,
                self._forward_work,
                self._weights.backward_big,
                self._weights.backward_small,
                self._backward_work,
                row_tiles,
                self._bias,
                bound_weight,
                bound_bias,
                list(weight_binding_metadata),
                list(bias_binding_metadata),
                self.block_k,
                self.backward_block_k,
                self._forward_max_contributions,
                self._backward_max_contributions,
                self.input_width,
                self.output_width,
                self.path_width,
                "" if self.scheduler_policy is None else self.scheduler_policy,
                self.groups_per_route,
                self.route_count,
                self.forward_cta_cap_per_sm,
                self.backward_cta_cap_per_sm,
                guard_tensors,
                guard_sentinels,
            )
        if isinstance(source, torch.Tensor) and source.requires_grad:
            return _GroupedLinearAutograd.apply(source, row_tiles, self)
        return self._run_forward(source, row_tiles)

    def _call_from_module(
        self,
        source: torch.Tensor,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        weight_binding_metadata: tuple[int, ...],
        bias_binding_metadata: tuple[int, ...],
    ) -> torch.Tensor:
        """Apply a one-route adapter while exposing live parameters to Dynamo."""
        if self.route_count != 1:
            raise RuntimeError("a bound FastF32 module requires a one-route prepared plan")
        return self._call(
            source,
            None,
            None,
            bound_weight=weight,
            bound_bias=bias,
            weight_binding_metadata=weight_binding_metadata,
            bias_binding_metadata=bias_binding_metadata,
        )

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        """Apply a one-route plan; routed plans must bind a prepared schedule."""
        if self.route_count != 1:
            raise RuntimeError(
                "a multi-route plan must call bind_route_schedule() before execution"
            )
        return self._call(source, None, None)


@dataclass(frozen=True, slots=True)
class BoundPreparedGroupedLinear:
    """A routed FastF32 plan bound to one validated system-row layout."""

    plan: PreparedGroupedLinear
    schedule: PreparedRouteSchedule

    def __post_init__(self) -> None:
        """Reject manually mismatched plan and schedule pairs."""
        if not isinstance(self.plan, PreparedGroupedLinear):
            raise TypeError("plan must be a PreparedGroupedLinear")
        self.plan._validate_route_schedule(self.schedule)

    @property
    def backend(self) -> str:
        """Return the architecture implementation selected by the plan."""
        return self.plan.backend

    def runtime_info(self) -> GroupedLinearRuntimeInfo:
        """Return the underlying plan's runtime counters and tuning."""
        return self.plan.runtime_info()

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        """Apply the routed plan to the exact row layout bound at preparation."""
        if not isinstance(source, torch.Tensor):
            raise TypeError("source must be a torch.Tensor")
        if source.ndim == 0 or source.shape[0] != self.schedule.rows:
            raise ValueError(f"source must contain the bound row count {self.schedule.rows}")
        if not torch.compiler.is_compiling():
            self.schedule._check_unchanged()
        table, sentinel = self.schedule._guard_state()
        return self.plan._call(source, table, (table, sentinel))


def _finish_grouped_linear_preparation(
    tensors: tuple[torch.Tensor, ...],
    paths: Sequence[GroupedLinearPath],
    input_width: int,
    output_width: int,
    block_k: int,
    backward_block_k: int,
    *,
    forward_cta_cap_per_sm: CTACapPerSM = 1,
    backward_cta_cap_per_sm: CTACapPerSM = 1,
    scheduler_policy: SchedulerPolicy | None = None,
    guard_sources: Sequence[torch.Tensor] | None = None,
    retain_source_guards: bool = True,
    bias: torch.Tensor | None = None,
    arithmetic: GroupedArithmetic = "bf16x6",
) -> PreparedGroupedLinear:
    """Build tables and packs after public argument validation."""
    if not isinstance(retain_source_guards, bool):
        raise TypeError("retain_source_guards must be a bool")
    scheduler_policy = _validate_scheduler_policy(scheduler_policy)
    forward_cta_cap_per_sm = _validate_cta_cap_per_sm(
        "forward_cta_cap_per_sm",
        forward_cta_cap_per_sm,
    )
    backward_cta_cap_per_sm = _validate_cta_cap_per_sm(
        "backward_cta_cap_per_sm",
        backward_cta_cap_per_sm,
    )
    specs = _validate_paths(
        paths,
        group_count=len(tensors),
        input_width=input_width,
        output_width=output_width,
    )
    path_width = specs[0].path_width
    if path_width % block_k:
        raise ValueError(f"block_k={block_k} must divide path_width={path_width}")
    if path_width % backward_block_k:
        raise ValueError(f"backward_block_k={backward_block_k} must divide path_width={path_width}")
    packed_weights, run_direction = _prepare_weight_pack(
        tensors,
        specs,
        path_width=path_width,
        guard_sources=guard_sources,
        retain_source_guards=retain_source_guards,
        arithmetic=arithmetic,
    )
    _validate_backend_tuning(
        packed_weights.device,
        block_k=block_k,
        backward_block_k=backward_block_k,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )
    if packed_weights.route_count > 1 and scheduler_policy is None:
        scheduler_policy = "balanced"
    device = packed_weights.device
    packed_bias, bias_guards = _prepare_bias(
        bias,
        output_width=output_width,
        device=device,
        retain_source_guard=retain_source_guards,
    )
    forward_work, forward_max = _make_work_table(
        specs,
        backward=False,
        destination_width=output_width,
        device=device,
    )
    backward_work, backward_max = _make_work_table(
        specs,
        backward=True,
        destination_width=input_width,
        device=device,
    )

    work_guards = tuple(
        _TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("prepared forward work table", forward_work),
            ("prepared backward work table", backward_work),
        )
    )
    return PreparedGroupedLinear(
        paths=specs,
        route_count=packed_weights.route_count,
        input_width=input_width,
        output_width=output_width,
        path_width=path_width,
        block_k=block_k,
        backward_block_k=backward_block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        _weights=packed_weights,
        _forward_work=forward_work,
        _forward_max_contributions=forward_max,
        _backward_work=backward_work,
        _backward_max_contributions=backward_max,
        _work_guards=work_guards,
        _bias=packed_bias,
        _bias_guards=bias_guards,
        _run_direction=run_direction,
        _counters=_CallCounters(),
    )


def prepare_grouped_linear(
    weights: Sequence[torch.Tensor],
    paths: Sequence[GroupedLinearPath],
    input_width: int,
    output_width: int,
    *,
    block_k: int = 32,
    backward_block_k: int | None = None,
    scheduler_policy: SchedulerPolicy | None = None,
    forward_cta_cap_per_sm: CTACapPerSM = 1,
    backward_cta_cap_per_sm: CTACapPerSM = 1,
) -> PreparedGroupedLinear:
    """Prepare a frozen grouped linear and its transposed source adjoint.

    ``weights[g]`` is either the canonical FP32 matrix ``[input, output]`` for
    ``paths[g]`` or a route bank ``[route, input, output]``. All path banks
    must contain the same routes. Packed groups are route-major: every path
    for route 0 precedes every path for route 1. Matrices use the shared
    ``path_width`` declared by every path in the plan and
    must not require a gradient. Overlapping output paths are reduced inside
    the one launch. ``backward_block_k`` defaults to the forward ``block_k``.
    """
    input_width = _require_plain_int("input_width", input_width, positive=True)
    output_width = _require_plain_int("output_width", output_width, positive=True)
    block_k = _validate_block_k(block_k)
    backward_block_k = _resolve_backward_block_k(block_k, backward_block_k)
    if isinstance(weights, torch.Tensor):
        raise TypeError("weights must be a sequence of square path matrices or route banks")
    return _finish_grouped_linear_preparation(
        tuple(weights),
        paths,
        input_width,
        output_width,
        block_k,
        backward_block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )


def prepare_dense_linear(
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    block_k: int = 32,
    backward_block_k: int | None = None,
    forward_cta_cap_per_sm: CTACapPerSM = 1,
    backward_cta_cap_per_sm: CTACapPerSM = 1,
    scheduler_policy: SchedulerPolicy | None = None,
    retain_source_guards: bool = True,
    arithmetic: GroupedArithmetic = "bf16x6",
) -> PreparedGroupedLinear:
    """Prepare one frozen dense FP32 linear and its source adjoint.

    Args:
        weight: Canonical ``[input_width, output_width]`` matrix or route-major
            ``[route, input_width, output_width]`` bank. Both widths must be
            positive multiples of 128.
        bias: Optional frozen FP32 vector with ``output_width`` elements. It is
            added in the forward kernel epilogue and does not alter dX.
        block_k: K tile for the forward kernel.
        backward_block_k: K tile for dX. Defaults to ``block_k``.
        forward_cta_cap_per_sm: Maximum persistent forward CTAs per SM.
        backward_cta_cap_per_sm: Maximum persistent dX CTAs per SM.
        retain_source_guards: Keep references to the canonical source weight
            and bias for runtime mutation checks. Set this false only when the
            caller intentionally discards one-time route banks after packing.
        arithmetic: Opt into adaptive FP16x3 for multi-route SM90 plans. Live
            inputs and adjoints use per-row scales. Frozen weights must fit
            in FP16 after multiplication by 256.

    Returns
    -------
        A matched architecture-native forward and dX plan.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if arithmetic not in ("bf16x6", "fp16x3"):
        raise ValueError("arithmetic must be 'bf16x6' or 'fp16x3'")
    block_k = _validate_block_k(block_k)
    backward_block_k = _resolve_backward_block_k(block_k, backward_block_k)
    forward_cta_cap_per_sm = _validate_cta_cap_per_sm(
        "forward_cta_cap_per_sm",
        forward_cta_cap_per_sm,
    )
    backward_cta_cap_per_sm = _validate_cta_cap_per_sm(
        "backward_cta_cap_per_sm",
        backward_cta_cap_per_sm,
    )
    if weight.ndim not in (2, 3):
        raise ValueError("weight must have shape [input,output] or [route,input,output]")
    input_width, output_width = (int(value) for value in weight.shape[-2:])
    input_width = _require_plain_int("input_width", input_width, positive=True)
    output_width = _require_plain_int("output_width", output_width, positive=True)
    if input_width % PATH_WIDTH or output_width % PATH_WIDTH:
        raise ValueError("dense linear widths must be multiples of 128")
    _validate_bias_metadata(
        bias,
        output_width=output_width,
        device=weight.device,
    )

    blocks: list[torch.Tensor] = []
    paths: list[GroupedLinearPath] = []
    for output_offset in range(0, output_width, PATH_WIDTH):
        for input_offset in range(0, input_width, PATH_WIDTH):
            blocks.append(
                weight[
                    ...,
                    input_offset : input_offset + PATH_WIDTH,
                    output_offset : output_offset + PATH_WIDTH,
                ]
            )
            paths.append(
                GroupedLinearPath(
                    input_offset=input_offset,
                    output_offset=output_offset,
                )
            )
    return _finish_grouped_linear_preparation(
        tuple(blocks),
        paths,
        input_width,
        output_width,
        block_k,
        backward_block_k,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        scheduler_policy=scheduler_policy,
        guard_sources=(weight,),
        retain_source_guards=retain_source_guards,
        bias=bias,
        arithmetic=arithmetic,
    )


def _expand_block_diagonal_matrices(
    weights: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], tuple[GroupedLinearPath, ...], int, int]:
    """Expand dense matrices into ordered 128-square blocks and paths."""
    if isinstance(weights, torch.Tensor):
        raise TypeError("weights must be a sequence of matrices")
    matrices = tuple(weights)
    if not matrices:
        raise ValueError("weights must contain at least one matrix")

    blocks: list[torch.Tensor] = []
    paths: list[GroupedLinearPath] = []
    input_width = 0
    output_width = 0
    for index, weight in enumerate(matrices):
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"weights[{index}] must be a torch.Tensor")
        if weight.ndim not in (2, 3):
            raise ValueError(f"weights[{index}] must have shape [K,N] or [route,K,N]")
        matrix_input, matrix_output = (int(value) for value in weight.shape[-2:])
        if matrix_input <= 0 or matrix_output <= 0:
            raise ValueError(f"weights[{index}] dimensions must be positive")
        if matrix_input % PATH_WIDTH or matrix_output % PATH_WIDTH:
            raise ValueError(f"weights[{index}] dimensions must be multiples of 128")

        for output_offset in range(0, matrix_output, PATH_WIDTH):
            for input_offset in range(0, matrix_input, PATH_WIDTH):
                blocks.append(
                    weight[
                        ...,
                        input_offset : input_offset + PATH_WIDTH,
                        output_offset : output_offset + PATH_WIDTH,
                    ]
                )
                paths.append(
                    GroupedLinearPath(
                        input_offset=input_width + input_offset,
                        output_offset=output_width + output_offset,
                    )
                )
        input_width += matrix_input
        output_width += matrix_output

    return blocks, tuple(paths), input_width, output_width


def prepare_block_diagonal_linear(
    weights: Sequence[torch.Tensor],
    *,
    block_k: int = 32,
    backward_block_k: int | None = None,
) -> PreparedGroupedLinear:
    """Prepare consecutive dense matrices as one block-diagonal operation.

    Each matrix uses its own consecutive source and destination segment.  The
    returned plan launches the complete block-diagonal forward or source
    adjoint once, without materializing a large zero-padded weight matrix.
    Inputs may be ``[input, output]`` matrices or route-major
    ``[route, input, output]`` banks; every bank must share a route count.
    ``backward_block_k`` defaults to the forward ``block_k``.
    """
    if isinstance(weights, torch.Tensor):
        raise TypeError("weights must be a sequence of matrices")
    matrices = tuple(weights)
    block_k = _validate_block_k(block_k)
    backward_block_k = _resolve_backward_block_k(block_k, backward_block_k)
    blocks, paths, input_width, output_width = _expand_block_diagonal_matrices(matrices)
    return _finish_grouped_linear_preparation(
        tuple(blocks),
        paths,
        input_width,
        output_width,
        block_k,
        backward_block_k,
        guard_sources=matrices,
    )


__all__ = (
    "BACKEND",
    "GROUPED_SM80_BACKEND",
    "GROUPED_SM90_BACKEND",
    "PATH_WIDTH",
    "TILE_ROWS",
    "CTACapPerSM",
    "BoundPreparedGroupedLinear",
    "GroupedLinearPath",
    "GroupedLinearOperands",
    "GroupedLinearRuntimeInfo",
    "PreparedGroupedLinear",
    "SchedulerPolicy",
    "prepare_block_diagonal_linear",
    "prepare_dense_linear",
    "prepare_grouped_linear",
)
