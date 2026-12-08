# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-time preparation for paired exact-K64 BF16x6 forward and dX."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import (
    PackedBF16x6Weights,
    pack_bf16x6_weights,
)
from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX,
    CallCounters,
    TensorGuard,
    custom_op_guard_state,
    is_compiler_visible_tracing,
    validate_cuda_autocast_disabled,
    validate_flattened_address_range,
    validate_tensor_alignment,
)

from .custom_ops import fastf32_exact_k64
from .dispatch import BACKEND_SM80, BACKEND_SM90, backend_for_device
from .shapes import INPUT_WIDTH, SUPPORTED_OUTPUT_WIDTHS

# Backward-compatible name for callers that explicitly refer to the original
# Hopper implementation. New runtime telemetry is selected from the device.
BACKEND = BACKEND_SM90


def _validate_effective_weight(weight: torch.Tensor) -> tuple[int, torch.device]:
    if not isinstance(weight, torch.Tensor):
        raise TypeError("effective_weight must be a torch.Tensor")
    if weight.device.type != "cuda":
        raise ValueError("effective_weight must be a CUDA tensor")
    if weight.dtype != torch.float32:
        raise TypeError("effective_weight must have dtype torch.float32")
    if weight.ndim != 2 or int(weight.shape[0]) != INPUT_WIDTH:
        raise ValueError("effective_weight must have shape [64, output_width]")
    output_width = int(weight.shape[1])
    if output_width not in SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(SUPPORTED_OUTPUT_WIDTHS))
        raise ValueError(f"effective_weight output width must be one of: {choices}")
    if weight.requires_grad:
        raise ValueError("effective_weight must be frozen")
    if any(stride <= 0 for stride in weight.stride()):
        raise ValueError("effective_weight must have positive strides")
    if not bool(torch.isfinite(weight).all().item()):
        raise ValueError("effective_weight must contain only finite values")
    capability = torch.cuda.get_device_capability(weight.device)
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError("MACE exact-K64 BF16x6 requires exact compute capability sm_80 or sm_90")
    return output_width, weight.device


def _capture_source_guards(
    effective_weight: torch.Tensor,
    guard_sources: Sequence[torch.Tensor] | None,
) -> tuple[TensorGuard, ...]:
    if guard_sources is None:
        sources = (effective_weight,)
        names = ("effective weight",)
    else:
        if isinstance(guard_sources, torch.Tensor):
            raise TypeError("guard_sources must be a sequence of tensors")
        sources = tuple(guard_sources)
        if not sources:
            raise ValueError("guard_sources must be non-empty when provided")
        names = tuple(f"guard_sources[{index}]" for index in range(len(sources)))
    guards: list[TensorGuard] = []
    for name, source in zip(names, sources, strict=True):
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if source.device != effective_weight.device or source.device.type != "cuda":
            raise ValueError(f"{name} must share the effective-weight CUDA device")
        if source.requires_grad:
            raise ValueError(f"{name} must be frozen")
        guards.append(TensorGuard.capture(name, source))
    return tuple(guards)


@dataclass(frozen=True, slots=True)
class ExactK64RuntimeInfo:
    """Auditable shape and eager-launch counters for one prepared projection."""

    backend: str
    prepare_calls: int
    forward_calls: int
    backward_calls: int
    fallback_calls: int
    input_width: int
    output_width: int


class _ExactK64EagerAutograd(torch.autograd.Function):
    """Attach direct eager dX while keeping packed weights outside autograd."""

    @staticmethod
    def forward(
        ctx: Any,
        source: torch.Tensor,
        plan: PreparedExactK64Projection,
    ) -> torch.Tensor:
        ctx.plan = plan
        return plan._run_forward(source.detach())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        validate_cuda_autocast_disabled()
        plan = ctx.plan
        return plan._run_dx(grad_output.contiguous()), None


@dataclass(frozen=True, slots=True)
class PreparedExactK64Projection:
    """Frozen exact-K64 BF16x6 projection with paired forward and source dX."""

    output_width: int
    _forward: PackedBF16x6Weights = field(repr=False)
    _dx: PackedBF16x6Weights = field(repr=False)
    _source_guards: tuple[TensorGuard, ...] = field(repr=False)
    _derived_guards: tuple[TensorGuard, ...] = field(repr=False)
    _counters: CallCounters = field(repr=False, compare=False)

    @property
    def backend(self) -> str:
        """Return the implementation selected for the prepared CUDA device."""
        return backend_for_device(self.device)

    @property
    def input_width(self) -> int:
        """Return the fixed radial hidden width."""
        return INPUT_WIDTH

    @property
    def device(self) -> torch.device:
        """Return the CUDA device owning the packed weights."""
        return self._forward.leading.device

    def runtime_info(self) -> ExactK64RuntimeInfo:
        """Return immutable shape metadata and eager call counts."""
        return ExactK64RuntimeInfo(
            backend=self.backend,
            prepare_calls=1,
            forward_calls=self._counters.forward_calls,
            backward_calls=self._counters.backward_calls,
            fallback_calls=0,
            input_width=self.input_width,
            output_width=self.output_width,
        )

    def _check_prepared(self) -> None:
        for guard in (*self._source_guards, *self._derived_guards):
            guard.check()

    def _planes(
        self,
        packed: PackedBF16x6Weights,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if packed.group_count != 1:
            raise RuntimeError("exact-K64 packed state must contain exactly one group")
        return packed.leading[0], packed.small[0], packed.tiny[0]

    def _validate_source(self, source: torch.Tensor, *, width: int, name: str) -> None:
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if source.device != self.device or source.device.type != "cuda":
            raise ValueError(f"{name} and exact-K64 weights must share one CUDA device")
        if source.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if source.ndim != 2 or source.shape[1] != width:
            raise ValueError(f"{name} must have shape [rows, {width}]")
        if not source.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if not is_compiler_visible_tracing():
            rows = int(source.shape[0])
            if rows <= 0:
                raise ValueError(f"{name} must contain at least one row")
            if rows > INT32_MAX // max(self.input_width, self.output_width):
                raise ValueError(f"{name} row count exceeds the safe int32 address range")
            validate_tensor_alignment(source, name=name)
            validate_flattened_address_range(
                rows=rows,
                width=max(self.input_width, self.output_width),
                name=name,
            )

    def _run_forward(self, source: torch.Tensor) -> torch.Tensor:
        self._check_prepared()
        self._validate_source(source, width=self.input_width, name="exact-K64 source")
        from .dispatch import (
            run_forward,
        )

        result = run_forward(source.detach(), *self._planes(self._forward))
        self._counters.forward_calls += 1
        return result

    def _run_dx(self, grad_output: torch.Tensor) -> torch.Tensor:
        self._check_prepared()
        self._validate_source(
            grad_output,
            width=self.output_width,
            name="exact-K64 grad_output",
        )
        from .dispatch import (
            run_dx,
        )

        result = run_dx(grad_output.detach(), *self._planes(self._dx))
        self._counters.backward_calls += 1
        return result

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
        self._validate_source(source, width=self.input_width, name="exact-K64 source")
        if compiling:
            guard_tensors, guard_sentinels = custom_op_guard_state(
                self._source_guards,
                self._derived_guards,
            )
            return fastf32_exact_k64(
                source,
                *self._planes(self._forward),
                *self._planes(self._dx),
                bound_weight,
                list(weight_binding_metadata),
                self.output_width,
                guard_tensors,
                guard_sentinels,
            )
        if source.requires_grad:
            return _ExactK64EagerAutograd.apply(source, self)
        return self._run_forward(source)

    def _call_from_module(
        self,
        source: torch.Tensor,
        *,
        weight: torch.Tensor,
        weight_binding_metadata: tuple[int, ...],
    ) -> torch.Tensor:
        """Expose the live native parameter while consuming its frozen pack."""
        return self._call(
            source,
            bound_weight=weight,
            weight_binding_metadata=weight_binding_metadata,
        )

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        """Apply one exact-K64 forward with its registered source adjoint."""
        return self._call(source)


def prepare_exact_k64_projection(
    effective_weight: torch.Tensor,
    *,
    name: str = "exact-K64 projection",
    guard_sources: Sequence[torch.Tensor] | None = None,
) -> PreparedExactK64Projection:
    """Pack one frozen ``[64,N]`` FP32 weight for exact forward and dX."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    output_width, _device = _validate_effective_weight(effective_weight)
    source_guards = _capture_source_guards(effective_weight, guard_sources)
    for guard in source_guards:
        guard.check()

    with torch.inference_mode(False), torch.no_grad():
        canonical = effective_weight.unsqueeze(0).contiguous()
        dx = pack_bf16x6_weights(canonical, name=f"{name} effective weight")
        forward = dx.transpose_last_two()

    for guard in source_guards:
        guard.check()
    derived = (
        forward.leading,
        forward.residuals,
        dx.leading,
        dx.residuals,
    )
    derived_guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in zip(
            (
                f"{name} packed forward leading weights",
                f"{name} packed forward residual weights",
                f"{name} packed dX leading weights",
                f"{name} packed dX residual weights",
            ),
            derived,
            strict=True,
        )
    )
    return PreparedExactK64Projection(
        output_width=output_width,
        _forward=forward,
        _dx=dx,
        _source_guards=source_guards,
        _derived_guards=derived_guards,
        _counters=CallCounters(),
    )


__all__ = (
    "BACKEND",
    "BACKEND_SM80",
    "BACKEND_SM90",
    "ExactK64RuntimeInfo",
    "INPUT_WIDTH",
    "PreparedExactK64Projection",
    "SUPPORTED_OUTPUT_WIDTHS",
    "prepare_exact_k64_projection",
)
