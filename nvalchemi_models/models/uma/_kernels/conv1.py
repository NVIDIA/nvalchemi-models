# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Prepared FastF32 plan for gated UMA SO(2) Conv1.

The real m=0 matrix and Gaussian three-product m>0 matrices are packed once as
uniform 128-by-128 paths shared by both native implementations. SM80 uses
HMMA/cp.async with spec-specific forward and dX schedules. SM90 retains its
tuned UMA-S scaled-FP16x3 WGMMA/TMA path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from nvalchemi_models._kernels.fastf32.linear.plan import CTACapPerSM, SchedulerPolicy
from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
    PreparedRouteSchedule,
    build_route_row_schedule_device,
)
from nvalchemi_models._kernels.fastf32.validation import (
    is_compiler_visible_tracing,
)
from nvalchemi_models.models.uma._kernels._prepared import (
    CallCounters,
    PreparedWeightPack,
    TensorGuard,
    custom_op_guard_state,
    expand_block_diagonal_matrices,
    prepare_weight_pack,
    validate_block_k,
)
from nvalchemi_models.models.uma._kernels._registry import (
    get_backend,
    get_backend_name,
    import_backend_component,
    require_backend_uma_spec,
)
from nvalchemi_models.models.uma._kernels.custom_ops import uma_grouped_conv1
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, canonicalize_uma_spec

if TYPE_CHECKING:
    from collections.abc import Sequence


# Compatibility aliases for callers that target the original UMA-S contract.
CONV1_GEMM_INPUT_WIDTHS = UMA_S.conv1_input_widths
CONV1_GEMM_OUTPUT_WIDTHS = UMA_S.conv1_raw_output_widths
CONV1_ACTIVATED_WIDTH = UMA_S.conv1_activated_width
CONV1_ADJOINT_AUX_WIDTH = UMA_S.conv1_auxiliary_width
CONV1_GATE_INDEX = UMA_S.conv1_gate_index
CONV1_PACKED_WEIGHT_BLOCKS = UMA_S.conv1_packed_weight_blocks
CONV1_FORWARD_ROW_TILE = 128
CONV1_BACKWARD_ROW_TILE = 128
# Compatibility alias: historically the public row tile described forward.
CONV1_ROW_TILE = CONV1_FORWARD_ROW_TILE
DEFAULT_CONV1_BLOCK_K = 32
DEFAULT_CONV1_SCHEDULER_POLICY: SchedulerPolicy = "balanced"
DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM: CTACapPerSM = 2
DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM: CTACapPerSM = 2
CONV1_SM80_BACKEND = "bf16x6_uma_conv1_sm80_hmma_cpasync_gate_bundled_3m_bm64"
CONV1_SM90_BACKEND = "fp16x3_uma_conv1_sm90_persistent_rs_wgmma_3m"
# Retain the original architecture-independent alias for compatibility.
CONV1_BACKEND = CONV1_SM90_BACKEND


def _runtime_contract(
    device: torch.device,
    spec: UMASpec,
    *,
    block_k: int = DEFAULT_CONV1_BLOCK_K,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
) -> tuple[str, int, int]:
    """Return native backend metadata and physical direct-plan launches."""
    backend = get_backend(device)
    policy = import_backend_component(backend, "policy_module")
    forward, backward = policy.conv1_runtime_launches(
        spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )
    return backend.conv1_runtime_name, forward, backward


def _validate_native_runtime_options(
    device: torch.device,
    *,
    spec: UMASpec,
    block_k: int,
    scheduler_policy: SchedulerPolicy,
    forward_cta_cap_per_sm: CTACapPerSM,
    backward_cta_cap_per_sm: CTACapPerSM,
) -> None:
    """Reject unsupported native schedules before packing the frozen weights."""
    # Preserve the existing validation order for CPU metadata-only failures;
    # valid plans are CUDA-only and are checked by the packer below.
    if device.type != "cuda":
        return
    backend = get_backend(device)
    get_backend_name(device)
    require_backend_uma_spec(backend, spec)
    policy = import_backend_component(backend, "policy_module")
    policy.validate_conv1_options(
        spec=spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )


def _gaussian_complex_components(
    matrix: torch.Tensor,
    *,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract A, A+B, and B-A from canonical [[A,B],[-B,A]]."""
    input_half = int(matrix.shape[-2]) // 2
    output_half = int(matrix.shape[-1]) // 2
    a = matrix[..., :input_half, :output_half]
    b = matrix[..., :input_half, output_half:]
    if not torch.equal(matrix[..., input_half:, :output_half], -b) or not torch.equal(
        matrix[..., input_half:, output_half:],
        a,
    ):
        raise ValueError(f"{name} must have canonical SO(2) block structure")
    return a, (a + b).contiguous(), (b - a).contiguous()


def effective_conv1_forward_cta_cap_per_sm(
    rows: int,
    configured_cap: CTACapPerSM,
) -> CTACapPerSM:
    """Select the measured full-tile or tail-safe forward launch cap."""
    if rows <= 0:
        raise ValueError("rows must be positive")
    if configured_cap not in (1, 2, 3):
        raise ValueError("configured_cap must be 1, 2, or 3")
    if rows % CONV1_FORWARD_ROW_TILE == 0 and configured_cap == 3:
        return 2
    return configured_cap


@dataclass(frozen=True, slots=True)
class UMASConv1RuntimeInfo:
    """Snapshot of counters and configured maximum launch caps."""

    backend: str
    prepare_calls: int
    forward_calls: int
    backward_calls: int
    fallback_calls: int
    forward_launches_per_call: int
    backward_launches_per_call: int
    group_count: int
    packed_weight_blocks: int
    block_k: int
    scheduler_policy: SchedulerPolicy
    forward_cta_cap_per_sm: CTACapPerSM
    backward_cta_cap_per_sm: CTACapPerSM


class _UMASConv1Autograd(torch.autograd.Function):
    """Attach the fused activation adjoint and matched grouped dX."""

    @staticmethod
    def forward(
        ctx: object,
        m0: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        row_tiles: torch.Tensor | None,
        plan: PreparedUMASConv1,
    ) -> torch.Tensor:
        output, auxiliary = plan._run_forward(m0, m1, m2, row_tiles)
        ctx.plan = plan  # type: ignore[attr-defined]
        ctx.row_tiles = row_tiles  # type: ignore[attr-defined]
        ctx.save_for_backward(output, auxiliary)  # type: ignore[attr-defined]
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: object,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        output, auxiliary = ctx.saved_tensors  # type: ignore[attr-defined]
        plan = ctx.plan  # type: ignore[attr-defined]
        dm0, dm1, dm2 = plan._run_backward(
            grad_output.contiguous(),
            output,
            auxiliary,
            ctx.row_tiles,  # type: ignore[attr-defined]
        )
        return dm0, dm1, dm2, None, None


@dataclass(frozen=True, slots=True)
class _Conv1Operands:
    """Cached read-only operands used by the matched post-reduce boundary."""

    weights: PreparedWeightPack
    bias: torch.Tensor
    bias_guards: tuple[TensorGuard, ...]
    native_forward: torch.Tensor | None
    native_backward_big: torch.Tensor | None
    native_backward_small: torch.Tensor | None
    native_guards: tuple[TensorGuard, ...]


@dataclass(frozen=True, slots=True)
class PreparedUMASConv1:
    """Prepared gated forward and matched native source-adjoint path."""

    spec: UMASpec
    route_count: int
    block_k: int
    scheduler_policy: SchedulerPolicy
    forward_cta_cap_per_sm: CTACapPerSM
    backward_cta_cap_per_sm: CTACapPerSM
    route_tile_rows: int
    _weights: PreparedWeightPack = field(repr=False)
    _bias: torch.Tensor = field(repr=False)
    _bias_guards: tuple[TensorGuard, ...] = field(repr=False)
    _counters: CallCounters = field(repr=False, compare=False)
    _native_forward: torch.Tensor | None = field(default=None, repr=False)
    _native_backward_big: torch.Tensor | None = field(default=None, repr=False)
    _native_backward_small: torch.Tensor | None = field(default=None, repr=False)
    _native_guards: tuple[TensorGuard, ...] = field(default=(), repr=False)
    _family_operands: _Conv1Operands = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_family_operands",
            _Conv1Operands(
                self._weights,
                self._bias,
                self._bias_guards,
                self._native_forward,
                self._native_backward_big,
                self._native_backward_small,
                self._native_guards,
            ),
        )

    @property
    def family_operands(self) -> _Conv1Operands:
        """Return the immutable internal fusion view prepared with this plan."""
        return self._family_operands

    def family_route_state(
        self,
        schedule: PreparedRouteSchedule | None,
        *,
        rows: int,
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], list[torch.Tensor]]:
        """Authenticate the Conv1 row schedule for an internal matched fusion."""
        return self._route_state(schedule, rows=rows)

    def prepare_route_schedule(
        self,
        row_ptr: torch.Tensor,
        system_to_route: torch.Tensor,
        *,
        rows: int | torch.SymInt,
        row_capacity: int | torch.SymInt | None = None,
    ) -> PreparedRouteSchedule:
        """Build this plan's edge schedule from per-system edge offsets and route IDs."""
        return build_route_row_schedule_device(
            row_ptr,
            system_to_route,
            rows=rows,
            row_capacity=rows if row_capacity is None else row_capacity,
            route_count=self.route_count,
            tile_rows=self.route_tile_rows,
        )

    @property
    def backend(self) -> str:
        """Return the backend metadata for this kernel contract."""
        backend, _, _ = _runtime_contract(self.device, self.spec)
        return backend

    @property
    def device(self) -> torch.device:
        """Return the device metadata for this kernel contract."""
        return self._weights.device

    def effective_forward_cta_cap_per_sm(self, rows: int) -> CTACapPerSM:
        """Return the compiled forward cap selected for this row shape."""
        return effective_conv1_forward_cta_cap_per_sm(
            rows,
            self.forward_cta_cap_per_sm,
        )

    def runtime_info(self) -> UMASConv1RuntimeInfo:
        """Return the runtime info metadata for this kernel contract."""
        backend, forward_launches, backward_launches = _runtime_contract(
            self.device,
            self.spec,
            block_k=self.block_k,
            scheduler_policy=self.scheduler_policy,
            backward_cta_cap_per_sm=self.backward_cta_cap_per_sm,
        )
        if backend == CONV1_SM80_BACKEND and self._native_backward_big is not None:
            backward_launches -= 1  # Frozen SM80 plans do not relaunch the weight packer.
        return UMASConv1RuntimeInfo(
            backend=backend,
            prepare_calls=1,
            forward_calls=self._counters.forward_calls,
            backward_calls=self._counters.backward_calls,
            fallback_calls=0,
            forward_launches_per_call=forward_launches,
            backward_launches_per_call=backward_launches,
            group_count=3,
            packed_weight_blocks=self.spec.conv1_packed_weight_blocks,
            block_k=self.block_k,
            scheduler_policy=self.scheduler_policy,
            forward_cta_cap_per_sm=self.forward_cta_cap_per_sm,
            backward_cta_cap_per_sm=self.backward_cta_cap_per_sm,
        )

    def _check_prepared(self) -> None:
        self._weights.check()
        for guard in (*self._bias_guards, *self._native_guards):
            guard.check()

    def _validate_source(
        self,
        source: torch.Tensor,
        *,
        width: int,
        rows: int | None,
        name: str,
    ) -> int:
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if source.device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA tensor")
        if source.device != self._bias.device:
            raise ValueError(f"{name} and prepared weights must share a CUDA device")
        if source.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if source.ndim != 2 or tuple(source.shape[1:]) != (width,):
            raise ValueError(f"{name} must have shape [rows, {width}]")
        observed_rows = int(source.shape[0])
        if observed_rows <= 0:
            raise ValueError(f"{name} must contain at least one row")
        if rows is not None and observed_rows != rows:
            raise ValueError("all conv1 tensors must have the same row count")
        if not source.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        return observed_rows

    def _validate_forward_sources(
        self,
        m0: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
    ) -> None:
        rows = self._validate_source(
            m0,
            width=self.spec.conv1_input_widths[0],
            rows=None,
            name="m0",
        )
        self._validate_source(
            m1,
            width=self.spec.conv1_input_widths[1],
            rows=rows,
            name="m1",
        )
        self._validate_source(
            m2,
            width=self.spec.conv1_input_widths[2],
            rows=rows,
            name="m2",
        )

    def _validate_row_tiles(self, row_tiles: torch.Tensor | None) -> None:
        if row_tiles is None:
            if self.route_count > 1:
                raise ValueError("multiple Conv1 routes require a row schedule")
            return
        if self.route_count == 1:
            raise ValueError("the one-route Conv1 specialization uses no row schedule")
        if row_tiles.device != self.device or row_tiles.dtype != torch.int32:
            raise ValueError("Conv1 row tiles must be int32 on the prepared device")
        if row_tiles.ndim != 2 or tuple(row_tiles.shape[1:]) != (4,):
            raise ValueError("Conv1 row tiles must have shape [tiles,4]")
        if row_tiles.shape[0] <= 0 or not row_tiles.is_contiguous():
            raise ValueError("Conv1 row tiles must be non-empty and contiguous")

    def _route_state(
        self,
        schedule: PreparedRouteSchedule | None,
        *,
        rows: int,
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], list[torch.Tensor]]:
        """Authenticate a call-local schedule without exposing raw tables publicly."""
        if schedule is None:
            if self.route_count > 1:
                raise ValueError("multiple Conv1 routes require a row schedule")
            return None, [], []
        if not isinstance(schedule, PreparedRouteSchedule):
            raise TypeError("row_tiles must be a PreparedRouteSchedule")
        if self.route_count == 1:
            raise ValueError("the one-route Conv1 specialization uses no row schedule")
        if schedule.route_count != self.route_count or schedule.device != self.device:
            raise ValueError("Conv1 route schedule must match the prepared routes and device")
        if schedule.rows != rows:
            raise ValueError("Conv1 route schedule row count does not match the call")
        expected_rows = self.route_tile_rows
        if schedule.tile_rows != expected_rows:
            raise ValueError(f"Conv1 route schedule tile_rows must equal {expected_rows}")
        if not is_compiler_visible_tracing():
            schedule.check()
        route = schedule.operands()
        table, sentinel = route.table, route.version_sentinel
        return table, [table], [sentinel]

    def _run_forward(
        self,
        m0: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        row_tiles: PreparedRouteSchedule | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_prepared()
        self._validate_forward_sources(m0, m1, m2)
        row_tiles, _, _ = self._route_state(row_tiles, rows=m0.shape[0])
        self._validate_row_tiles(row_tiles)
        from nvalchemi_models.models.uma._kernels.dispatch import (
            run_conv1_forward,
        )

        result = run_conv1_forward(
            m0.detach(),
            m1.detach(),
            m2.detach(),
            self._weights.forward_big,
            self._weights.forward_small,
            self._bias,
            spec=self.spec,
            block_k=self.block_k,
            scheduler_policy=self.scheduler_policy,
            forward_cta_cap_per_sm=self.forward_cta_cap_per_sm,
            row_tiles=row_tiles,
            route_count=self.route_count,
            native_forward=self._native_forward,
        )
        self._counters.forward_calls += 1
        return result

    def _run_backward(
        self,
        grad_output: torch.Tensor,
        output: torch.Tensor,
        auxiliary: torch.Tensor,
        row_tiles: PreparedRouteSchedule | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._check_prepared()
        rows = self._validate_source(
            grad_output,
            width=self.spec.conv1_activated_width,
            rows=None,
            name="grad_output",
        )
        self._validate_source(
            output,
            width=self.spec.conv1_activated_width,
            rows=rows,
            name="output",
        )
        row_tiles, _, _ = self._route_state(row_tiles, rows=rows)
        self._validate_row_tiles(row_tiles)
        self._validate_source(
            auxiliary,
            width=self.spec.conv1_auxiliary_width,
            rows=rows,
            name="auxiliary",
        )
        from nvalchemi_models.models.uma._kernels.dispatch import (
            run_conv1_backward,
        )

        packed = run_conv1_backward(
            grad_output.detach(),
            output.detach(),
            auxiliary.detach(),
            self._weights.backward_big,
            self._weights.backward_small,
            spec=self.spec,
            block_k=self.block_k,
            scheduler_policy=self.scheduler_policy,
            backward_cta_cap_per_sm=self.backward_cta_cap_per_sm,
            row_tiles=row_tiles,
            route_count=self.route_count,
            native_backward_big=self._native_backward_big,
            native_backward_small=self._native_backward_small,
        )
        element_counts = tuple(rows * width for width in self.spec.conv1_input_widths)
        flat_grads = packed.split(element_counts)
        result = tuple(
            flat.view(rows, width)
            for flat, width in zip(
                flat_grads,
                self.spec.conv1_input_widths,
                strict=True,
            )
        )
        self._counters.backward_calls += 1
        return result

    def __call__(
        self,
        m0: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        row_tiles: PreparedRouteSchedule | None = None,
    ) -> torch.Tensor:
        """Apply the prepared forward with its matched input adjoint."""
        if is_compiler_visible_tracing():
            table, route_guards, route_sentinels = self._route_state(row_tiles, rows=m0.shape[0])
            guard_tensors, guard_sentinels = custom_op_guard_state(
                self._weights.source_guards,
                self._weights.derived_guards,
                self._bias_guards,
                self._native_guards,
            )
            guard_tensors.extend(route_guards)
            guard_sentinels.extend(route_sentinels)
            output, _ = uma_grouped_conv1(
                m0,
                m1,
                m2,
                self._weights.forward_big,
                self._weights.forward_small,
                self._weights.backward_big,
                self._weights.backward_small,
                table,
                self._bias,
                self.block_k,
                self.scheduler_policy,
                self.forward_cta_cap_per_sm,
                self.backward_cta_cap_per_sm,
                self.spec.key,
                self.spec.conv1_activated_width,
                self.spec.conv1_auxiliary_width,
                self.route_count,
                guard_tensors,
                guard_sentinels,
                self._native_forward,
                self._native_backward_big,
                self._native_backward_small,
            )
            return output
        if any(source.requires_grad for source in (m0, m1, m2)):
            return _UMASConv1Autograd.apply(m0, m1, m2, row_tiles, self)
        output, _ = self._run_forward(m0, m1, m2, row_tiles)
        return output


def prepare_uma_conv1(
    weights: Sequence[torch.Tensor],
    bias: torch.Tensor,
    *,
    spec: UMASpec,
    block_k: int = DEFAULT_CONV1_BLOCK_K,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
    retain_source_guards: bool = True,
) -> PreparedUMASConv1:
    """Prepare matched architecture-native Conv1 for frozen weights."""
    spec = canonicalize_uma_spec(spec)
    if not isinstance(retain_source_guards, bool):
        raise TypeError("retain_source_guards must be a bool")
    if isinstance(weights, torch.Tensor):
        raise TypeError("weights must be a sequence of three matrices")
    matrices = tuple(weights)
    if len(matrices) != 3:
        raise ValueError("gated conv1 requires exactly three weights")
    if any(not isinstance(weight, torch.Tensor) for weight in matrices):
        raise TypeError("every gated conv1 weight must be a torch.Tensor")
    if any(weight.ndim not in (2, 3) for weight in matrices):
        raise ValueError("gated Conv1 weights must be matrices or route banks")
    shapes = tuple(tuple(int(value) for value in weight.shape[-2:]) for weight in matrices)
    route_counts = tuple(1 if weight.ndim == 2 else int(weight.shape[0]) for weight in matrices)
    if len(set(route_counts)) != 1 or route_counts[0] < 1:
        raise ValueError("every gated Conv1 weight must contain the same routes")
    expected_shapes = spec.conv1_gemm_shapes
    if shapes != expected_shapes:
        raise ValueError(f"gated conv1 weights must have shapes {expected_shapes}, found {shapes}")
    block_k = validate_block_k(block_k)
    if scheduler_policy not in ("nvidia", "balanced"):
        raise ValueError("scheduler_policy must be 'nvidia' or 'balanced'")
    if forward_cta_cap_per_sm not in (1, 2, 3):
        raise ValueError("forward_cta_cap_per_sm must be 1, 2, or 3")
    if backward_cta_cap_per_sm not in (1, 2):
        raise ValueError("backward_cta_cap_per_sm must be 1 or 2")
    if block_k == 64 and forward_cta_cap_per_sm != 1:
        raise ValueError("forward_cta_cap_per_sm > 1 requires block_k=32")
    if block_k == 64 and backward_cta_cap_per_sm != 1:
        raise ValueError("backward_cta_cap_per_sm > 1 requires block_k=32")
    _validate_native_runtime_options(
        matrices[0].device,
        spec=spec,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )
    # Each complex multiply uses three real GEMMs instead of the four encoded
    # by [[A,B],[-B,A]]. The source matrices remain guarded as one prepared unit.
    m1_components = _gaussian_complex_components(matrices[1], name="weights[1]")
    m2_components = _gaussian_complex_components(matrices[2], name="weights[2]")
    blocks, paths, _, _ = expand_block_diagonal_matrices(
        (matrices[0], *m1_components, *m2_components)
    )
    if len(blocks) != spec.conv1_packed_weight_blocks:
        raise RuntimeError("unexpected Gaussian conv1 weight-pack size")
    if matrices[0].device.type == "cuda" and get_backend_name(matrices[0].device) == "sm90":
        from nvalchemi_models.models.uma._kernels._fp16x3 import (  # noqa: PLC0415
            prepare_fp16x3_weights,
        )

        packed_weights = prepare_fp16x3_weights(
            blocks,
            paths,
            path_width=128,
            guard_sources=matrices,
            retain_source_guards=retain_source_guards,
        )
    else:
        packed_weights, _ = prepare_weight_pack(
            blocks,
            paths,
            path_width=128,
            guard_sources=matrices,
            retain_source_guards=retain_source_guards,
        )

    if not isinstance(bias, torch.Tensor):
        raise TypeError("bias must be a torch.Tensor")
    if bias.device.type != "cuda":
        raise ValueError("bias must be a CUDA tensor")
    if bias.device != matrices[0].device:
        raise ValueError("bias and weights must share a CUDA device")
    if bias.dtype != torch.float32:
        raise TypeError("bias must have dtype torch.float32")
    expected_bias_shape = (spec.conv1_raw_output_widths[0],)
    if bias.ndim != 1 or tuple(bias.shape) != expected_bias_shape:
        raise ValueError(f"bias must have shape {list(expected_bias_shape)}")
    if bias.requires_grad:
        raise ValueError("bias must be frozen (requires_grad=False)")
    source_bias_guard = TensorGuard.capture("conv1 bias", bias)
    # The packed plan must own independent storage when its canonical route
    # bank is intentionally released by the model wrapper.
    packed_bias = bias.clone(memory_format=torch.contiguous_format)
    packed_bias_guard = TensorGuard.capture("packed conv1 bias", packed_bias)
    source_bias_guard.check()
    bias_guards = (
        (source_bias_guard, packed_bias_guard) if retain_source_guards else (packed_bias_guard,)
    )

    native_forward = native_backward_big = native_backward_small = None
    native_guards = ()
    backend = get_backend(packed_weights.device)
    if spec == UMA_S:
        if backend.name == "sm80":
            from nvalchemi_models.models.uma._kernels.sm80.conv1.backward_grouped import (  # noqa: PLC0415
                prepare_backward_weights,
            )
            from nvalchemi_models.models.uma._kernels.sm80.conv1.scheduled_forward import (  # noqa: PLC0415
                prepare_forward_weights,
            )
        else:
            from nvalchemi_models.models.uma._kernels.sm90.conv1.backward import (  # noqa: PLC0415
                prepare_backward_weights,
            )
            from nvalchemi_models.models.uma._kernels.sm90.conv1.forward import (  # noqa: PLC0415
                prepare_forward_weights,
            )

        native_forward = prepare_forward_weights(
            packed_weights.forward_big, packed_weights.forward_small
        )
        native_backward_big, native_backward_small = prepare_backward_weights(
            packed_weights.backward_big, packed_weights.backward_small
        )
        native_guards = tuple(
            TensorGuard.capture(name, tensor)
            for name, tensor in (
                ("native Conv1 forward weights", native_forward),
                ("native Conv1 backward big weights", native_backward_big),
                ("native Conv1 backward small weights", native_backward_small),
            )
        )
        packed_weights.check()

    return PreparedUMASConv1(
        spec=spec,
        route_count=route_counts[0],
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        route_tile_rows=backend.conv1_route_tile_rows,
        _weights=packed_weights,
        _bias=packed_bias,
        _bias_guards=bias_guards,
        _counters=CallCounters(),
        _native_forward=native_forward,
        _native_backward_big=native_backward_big,
        _native_backward_small=native_backward_small,
        _native_guards=native_guards,
    )


def prepare_uma_s_conv1(
    weights: Sequence[torch.Tensor],
    bias: torch.Tensor,
    *,
    block_k: int = DEFAULT_CONV1_BLOCK_K,
    scheduler_policy: SchedulerPolicy = DEFAULT_CONV1_SCHEDULER_POLICY,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM,
) -> PreparedUMASConv1:
    """Compatibility wrapper for the original UMA-S Conv1 API."""
    return prepare_uma_conv1(
        weights,
        bias,
        spec=UMA_S,
        block_k=block_k,
        scheduler_policy=scheduler_policy,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )


__all__ = [
    "CONV1_ACTIVATED_WIDTH",
    "CONV1_ADJOINT_AUX_WIDTH",
    "CONV1_BACKEND",
    "CONV1_BACKWARD_ROW_TILE",
    "CONV1_FORWARD_ROW_TILE",
    "CONV1_GATE_INDEX",
    "CONV1_GEMM_INPUT_WIDTHS",
    "CONV1_GEMM_OUTPUT_WIDTHS",
    "CONV1_PACKED_WEIGHT_BLOCKS",
    "CONV1_ROW_TILE",
    "CONV1_SM80_BACKEND",
    "CONV1_SM90_BACKEND",
    "DEFAULT_CONV1_BACKWARD_CTA_CAP_PER_SM",
    "DEFAULT_CONV1_BLOCK_K",
    "DEFAULT_CONV1_FORWARD_CTA_CAP_PER_SM",
    "DEFAULT_CONV1_SCHEDULER_POLICY",
    "CTACapPerSM",
    "PreparedUMASConv1",
    "SchedulerPolicy",
    "UMASConv1RuntimeInfo",
    "effective_conv1_forward_cta_cap_per_sm",
    "prepare_uma_conv1",
    "prepare_uma_s_conv1",
]
