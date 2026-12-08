# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared matched BF16x6 kernel for UMA's two radial stems.

The edge-degree and message-passing radial networks consume the same
spec-defined edge row.  This module prepares their frozen first-layer matrices
as one output-block operation:

* ``edge = source @ edge_weight + edge_bias``;
* ``message = source @ message_weight + message_bias``.

Forward writes two independent contiguous outputs in one CuTe launch.  The
registered adjoint consumes both output gradients and writes the unique source
gradient.  SM80 derives its full-block and optional tail launches from the
immutable UMA spec; SM90 retains its UMA-S-only implementation.  Weights and
biases are deliberately frozen; the only differentiable argument is ``source``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import pack_bf16x6_weights
from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    is_compiler_visible_tracing,
)
from nvalchemi_models.models.uma._kernels._prepared import (
    CallCounters,
    TensorGuard,
    custom_op_guard_state,
)
from nvalchemi_models.models.uma._kernels._registry import (
    get_backend,
    import_backend_component,
    require_backend_uma_spec,
)
from nvalchemi_models.models.uma._kernels.spec import (
    BF16X6_PATH_WIDTH,
    UMA_S,
    UMASpec,
    canonicalize_uma_spec,
    get_uma_spec,
)

# Stable aliases retained for UMA-S callers that predate the shared spec.
DUAL_RADIAL_W1_INPUT_WIDTH = UMA_S.dual_radial_w1_input_width
DUAL_RADIAL_W1_EDGE_WIDTH = UMA_S.dual_radial_w1_edge_width
DUAL_RADIAL_W1_MESSAGE_WIDTH = UMA_S.dual_radial_w1_message_width
DUAL_RADIAL_W1_OUTPUT_WIDTH = UMA_S.dual_radial_w1_output_width
DUAL_RADIAL_W1_PATH_WIDTH = BF16X6_PATH_WIDTH
DUAL_RADIAL_W1_INPUT_BLOCKS = UMA_S.dual_radial_w1_input_blocks
DUAL_RADIAL_W1_OUTPUT_BLOCKS = UMA_S.dual_radial_w1_output_blocks
DUAL_RADIAL_W1_PACKED_WEIGHT_BLOCKS = UMA_S.dual_radial_w1_packed_weight_blocks
DUAL_RADIAL_W1_BLOCK_K = 32
DUAL_RADIAL_W1_SM80_BACKEND = "bf16x6_uma_dual_radial_w1_sm80_hmma_fwd_bn128_dx_bn128_bn32"
DUAL_RADIAL_W1_SM90_BACKEND = "bf16x6_uma_dual_radial_w1_rs_bn128_k288"
# UMA-S default alias; architecture selection uses the registry below.
DUAL_RADIAL_W1_BACKEND = DUAL_RADIAL_W1_SM90_BACKEND


def _runtime_contract(
    device: torch.device,
    *,
    spec: UMASpec,
) -> tuple[str, int]:
    """Return the native backend name and physical dX launch count."""
    backend = get_backend(device)
    require_backend_uma_spec(backend, spec)
    policy = import_backend_component(backend, "policy_module")
    backward_launches = policy.dual_radial_w1_backward_launches(spec)
    return backend.dual_radial_w1_runtime_name, backward_launches


def _validate_frozen_matrix(
    tensor: Tensor,
    *,
    name: str,
    shape: tuple[int, int],
    device: torch.device | None,
) -> torch.device:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 2 or tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
    if any(stride <= 0 for stride in tensor.stride()):
        raise ValueError(f"{name} must have positive strides")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be frozen (requires_grad=False)")
    if device is not None and tensor.device != device:
        raise ValueError("all dual-radial weights and biases must share a device")
    return tensor.device


def _validate_frozen_bias(
    tensor: Tensor,
    *,
    name: str,
    width: int,
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor")
    if tensor.device != device:
        raise ValueError("all dual-radial weights and biases must share a device")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 1 or tuple(tensor.shape) != (width,):
        raise ValueError(f"{name} must have shape [{width}]")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be frozen (requires_grad=False)")


def _padded_canonical_blocks(
    edge_weight: Tensor,
    message_weight: Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> Tensor:
    """Return output-major canonical [input, output] 128-square blocks.

    A partial final input block is zero-filled once here so architecture-native
    weight packs remain uniform.  The generated kernel executes only the
    logical BK32 tiles selected by the spec.
    """
    spec = canonicalize_uma_spec(spec)
    path_width = BF16X6_PATH_WIDTH
    blocks: list[Tensor] = []
    for output_block in range(spec.dual_radial_w1_output_blocks):
        if output_block == 0:
            output_slice = edge_weight
        else:
            message_begin = (output_block - 1) * path_width
            output_slice = message_weight[
                :,
                message_begin : message_begin + path_width,
            ]
        for input_block in range(spec.dual_radial_w1_input_blocks):
            input_begin = input_block * path_width
            input_end = min(
                input_begin + path_width,
                spec.dual_radial_w1_input_width,
            )
            logical = output_slice[input_begin:input_end]
            if logical.shape[0] == path_width:
                blocks.append(logical.contiguous())
            else:
                padded = torch.zeros(
                    (path_width, path_width),
                    dtype=torch.float32,
                    device=logical.device,
                )
                padded[: logical.shape[0]].copy_(logical)
                blocks.append(padded)
    return torch.stack(blocks, dim=0).contiguous()


@dataclass(frozen=True, slots=True)
class DualRadialW1RuntimeInfo:
    """Counters and static launch contract for one prepared plan."""

    backend: str
    prepare_calls: int
    forward_calls: int
    backward_calls: int
    fallback_calls: int
    forward_launches_per_call: int
    backward_launches_per_call: int
    packed_weight_blocks: int
    block_k: int


# Keep registered operator IDs stable for existing compiled/exported callers.
# Python modules and entry points use "dual" to distinguish the two outputs.
@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_shared_radial_w1_dx",
    mutates_args=(),
    device_types="cuda",
)
def uma_dual_radial_w1_dx(
    grad_edge: Tensor,
    grad_message: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    spec_key: str = UMA_S.key,
) -> Tensor:
    """Run the matched architecture-native adjoint for the shared input."""
    spec = get_uma_spec(spec_key)
    check_guard_versions(guard_tensors, guard_sentinels)
    from nvalchemi_models.models.uma._kernels.dispatch import (
        run_dual_radial_w1_backward,
    )

    return run_dual_radial_w1_backward(
        grad_edge.detach().contiguous(),
        grad_message.detach().contiguous(),
        backward_big,
        backward_small,
        spec=spec,
    )


@uma_dual_radial_w1_dx.register_fake
def _fake_uma_dual_radial_w1_dx(
    grad_edge: Tensor,
    grad_message: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    spec_key: str = UMA_S.key,
) -> Tensor:
    spec = get_uma_spec(spec_key)
    del grad_message, backward_big, backward_small, guard_tensors, guard_sentinels
    return grad_edge.new_empty((grad_edge.shape[0], spec.dual_radial_w1_input_width))


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_shared_radial_w1",
    mutates_args=(),
    device_types="cuda",
)
def uma_dual_radial_w1(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    bias: Tensor,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    spec_key: str = UMA_S.key,
) -> tuple[Tensor, Tensor]:
    """Return edge and message stem outputs from one opaque CuTe launch."""
    spec = get_uma_spec(spec_key)
    check_guard_versions(guard_tensors, guard_sentinels)
    del backward_big, backward_small
    from nvalchemi_models.models.uma._kernels.dispatch import (
        run_dual_radial_w1_forward,
    )

    return run_dual_radial_w1_forward(
        source.detach(),
        forward_big,
        forward_small,
        bias,
        spec=spec,
    )


@uma_dual_radial_w1.register_fake
def _fake_uma_dual_radial_w1(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    bias: Tensor,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    spec_key: str = UMA_S.key,
) -> tuple[Tensor, Tensor]:
    spec = get_uma_spec(spec_key)
    del forward_big, forward_small, backward_big, backward_small, bias
    del guard_tensors, guard_sentinels
    rows = source.shape[0]
    return (
        source.new_empty((rows, spec.dual_radial_w1_edge_width)),
        source.new_empty((rows, spec.dual_radial_w1_message_width)),
    )


def _setup_dual_radial_w1_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[Tensor, Tensor],
) -> None:
    del output
    (
        _source,
        _forward_big,
        _forward_small,
        backward_big,
        backward_small,
        _bias,
        guard_tensors,
        guard_sentinels,
        spec_key,
    ) = inputs
    ctx.save_for_backward(
        backward_big,
        backward_small,
        *guard_tensors,
        *guard_sentinels,
    )
    ctx.guard_count = len(guard_tensors)
    ctx.spec_key = spec_key


def _dual_radial_w1_backward(
    ctx: Any,
    grad_edge: Tensor,
    grad_message: Tensor,
) -> tuple[Any, ...]:
    if torch.is_grad_enabled():
        raise RuntimeError("the UMA dual-radial boundary is first-derivative-only")
    saved_tensors = ctx.saved_tensors
    backward_big, backward_small = saved_tensors[:2]
    guard_begin = 2
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved_tensors[guard_begin:guard_end])
    guard_sentinels = list(saved_tensors[guard_end:])
    grad_source = uma_dual_radial_w1_dx(
        grad_edge.contiguous(),
        grad_message.contiguous(),
        backward_big,
        backward_small,
        guard_tensors,
        guard_sentinels,
        ctx.spec_key,
    )
    gradients: tuple[Any, ...] = (
        grad_source,
        None,
        None,
        None,
        None,
        None,
        [None] * ctx.guard_count,
        [None] * ctx.guard_count,
    )
    # Torch removes a positional argument equal to its schema default before
    # wrapping Tensor-list custom ops. Return the spec slot only when it was
    # retained (UMA-M); the default UMA-S call has no corresponding slot.
    if ctx.spec_key != UMA_S.key:
        gradients += (None,)
    return gradients


uma_dual_radial_w1.register_autograd(
    _dual_radial_w1_backward,
    setup_context=_setup_dual_radial_w1_context,
)


class _DualRadialW1Autograd(torch.autograd.Function):
    """Count eager launches while attaching the matched source adjoint."""

    @staticmethod
    def forward(
        ctx: Any,
        source: Tensor,
        plan: PreparedUMADualRadialW1,
    ) -> tuple[Tensor, Tensor]:
        ctx.plan = plan
        return plan._run_forward(source.detach())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: Any,
        grad_edge: Tensor,
        grad_message: Tensor,
    ) -> tuple[Tensor, None]:
        plan = ctx.plan
        grad_source = plan._run_backward(
            grad_edge.contiguous(),
            grad_message.contiguous(),
        )
        return grad_source, None


@dataclass(frozen=True, slots=True)
class _DualRadialOperands:
    """Immutable internal view consumed by cached element and RBF fusions."""

    forward_big: Tensor
    forward_small: Tensor
    backward_big: Tensor
    backward_small: Tensor
    bias: Tensor
    source_guards: tuple[TensorGuard, ...]
    derived_guards: tuple[TensorGuard, ...]


@dataclass(frozen=True, slots=True)
class PreparedUMADualRadialW1:
    """Immutable packed shared-stem plan with source-only autograd."""

    spec: UMASpec
    _forward_big: Tensor = field(repr=False)
    _forward_small: Tensor = field(repr=False)
    _backward_big: Tensor = field(repr=False)
    _backward_small: Tensor = field(repr=False)
    _bias: Tensor = field(repr=False)
    _source_guards: tuple[TensorGuard, ...] = field(repr=False)
    _derived_guards: tuple[TensorGuard, ...] = field(repr=False)
    _counters: CallCounters = field(repr=False, compare=False)
    _family_operands: _DualRadialOperands = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_family_operands",
            _DualRadialOperands(
                self._forward_big,
                self._forward_small,
                self._backward_big,
                self._backward_small,
                self._bias,
                self._source_guards,
                self._derived_guards,
            ),
        )

    @property
    def family_operands(self) -> _DualRadialOperands:
        """Return the cached operands for internal matched family fusions."""
        return self._family_operands

    @property
    def backend(self) -> str:
        """Return the backend metadata for this kernel contract."""
        backend, _ = _runtime_contract(self.device, spec=self.spec)
        return backend

    @property
    def device(self) -> torch.device:
        """Return the device metadata for this kernel contract."""
        return self._forward_big.device

    def runtime_info(self) -> DualRadialW1RuntimeInfo:
        """Return the runtime info metadata for this kernel contract."""
        backend, backward_launches = _runtime_contract(
            self.device,
            spec=self.spec,
        )
        return DualRadialW1RuntimeInfo(
            backend=backend,
            prepare_calls=1,
            forward_calls=self._counters.forward_calls,
            backward_calls=self._counters.backward_calls,
            fallback_calls=0,
            forward_launches_per_call=1,
            backward_launches_per_call=backward_launches,
            packed_weight_blocks=self.spec.dual_radial_w1_packed_weight_blocks,
            block_k=DUAL_RADIAL_W1_BLOCK_K,
        )

    def _check_prepared(self) -> None:
        for guard in (*self._source_guards, *self._derived_guards):
            guard.check()

    def _validate_matrix(
        self,
        tensor: Tensor,
        *,
        name: str,
        width: int,
        rows: int | None = None,
    ) -> int:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA tensor")
        if tensor.device != self.device:
            raise ValueError(f"{name} and prepared weights must share a CUDA device")
        if tensor.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")
        if tensor.ndim != 2 or tuple(tensor.shape[1:]) != (width,):
            raise ValueError(f"{name} must have shape [edges, {width}]")
        observed_rows = int(tensor.shape[0])
        if rows is not None and observed_rows != rows:
            raise ValueError("both dual-radial gradients must have the same rows")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        return observed_rows

    def _run_forward(self, source: Tensor) -> tuple[Tensor, Tensor]:
        self._check_prepared()
        self._validate_matrix(
            source,
            name="source",
            width=self.spec.dual_radial_w1_input_width,
        )
        from nvalchemi_models.models.uma._kernels.dispatch import (
            run_dual_radial_w1_forward,
        )

        result = run_dual_radial_w1_forward(
            source.detach(),
            self._forward_big,
            self._forward_small,
            self._bias,
            spec=self.spec,
        )
        self._counters.forward_calls += 1
        return result

    def _run_backward(
        self,
        grad_edge: Tensor,
        grad_message: Tensor,
    ) -> Tensor:
        self._check_prepared()
        rows = self._validate_matrix(
            grad_edge,
            name="grad_edge",
            width=self.spec.dual_radial_w1_edge_width,
        )
        self._validate_matrix(
            grad_message,
            name="grad_message",
            width=self.spec.dual_radial_w1_message_width,
            rows=rows,
        )
        from nvalchemi_models.models.uma._kernels.dispatch import (
            run_dual_radial_w1_backward,
        )

        result = run_dual_radial_w1_backward(
            grad_edge.detach(),
            grad_message.detach(),
            self._backward_big,
            self._backward_small,
            spec=self.spec,
        )
        self._counters.backward_calls += 1
        return result

    def __call__(self, source: Tensor) -> tuple[Tensor, Tensor]:
        """Apply the prepared forward with its matched input adjoint."""
        if is_compiler_visible_tracing():
            guard_tensors, guard_sentinels = custom_op_guard_state(
                self._source_guards,
                self._derived_guards,
            )
            return uma_dual_radial_w1(
                source,
                self._forward_big,
                self._forward_small,
                self._backward_big,
                self._backward_small,
                self._bias,
                guard_tensors,
                guard_sentinels,
                self.spec.key,
            )

        if isinstance(source, torch.Tensor) and source.requires_grad:
            return _DualRadialW1Autograd.apply(source, self)
        return self._run_forward(source)


def prepare_uma_dual_radial_w1(
    edge_weight: Tensor,
    edge_bias: Tensor,
    message_weight: Tensor,
    message_bias: Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> PreparedUMADualRadialW1:
    """Pack the two frozen canonical W1 matrices for matched CuTe execution.

    Args:
        edge_weight: Canonical spec-defined edge-degree first-layer matrix.
        edge_bias: Frozen edge-degree bias.
        message_weight: Canonical spec-defined message-radial matrix.
        message_bias: Frozen message-radial bias.
        spec: Immutable UMA geometry; omitted calls retain UMA-S behavior.
    """
    spec = canonicalize_uma_spec(spec)
    device = _validate_frozen_matrix(
        edge_weight,
        name="edge_weight",
        shape=(
            spec.dual_radial_w1_input_width,
            spec.dual_radial_w1_edge_width,
        ),
        device=None,
    )
    _validate_frozen_matrix(
        message_weight,
        name="message_weight",
        shape=(
            spec.dual_radial_w1_input_width,
            spec.dual_radial_w1_message_width,
        ),
        device=device,
    )
    _validate_frozen_bias(
        edge_bias,
        name="edge_bias",
        width=spec.dual_radial_w1_edge_width,
        device=device,
    )
    _validate_frozen_bias(
        message_bias,
        name="message_bias",
        width=spec.dual_radial_w1_message_width,
        device=device,
    )

    source_guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("dual-radial edge weight", edge_weight),
            ("dual-radial message weight", message_weight),
            ("dual-radial edge bias", edge_bias),
            ("dual-radial message bias", message_bias),
        )
    )
    canonical_blocks = _padded_canonical_blocks(
        edge_weight,
        message_weight,
        spec=spec,
    )
    expected_pack_shape = (
        spec.dual_radial_w1_packed_weight_blocks,
        BF16X6_PATH_WIDTH,
        BF16X6_PATH_WIDTH,
    )
    if tuple(canonical_blocks.shape) != expected_pack_shape:
        raise RuntimeError(
            "dual-radial weight pack has shape "
            f"{tuple(canonical_blocks.shape)}, expected {expected_pack_shape}"
        )
    if not bool(torch.isfinite(canonical_blocks).all().item()):
        raise ValueError("dual-radial weights must be finite")

    forward_nk = canonical_blocks.transpose(1, 2).contiguous()
    backward_nk = canonical_blocks.contiguous()
    forward_pack = pack_bf16x6_weights(forward_nk)
    backward_pack = pack_bf16x6_weights(backward_nk)
    forward_big, forward_small = forward_pack.leading, forward_pack.residuals
    backward_big, backward_small = backward_pack.leading, backward_pack.residuals
    packed_bias = torch.cat((edge_bias, message_bias)).contiguous()
    if not bool(torch.isfinite(packed_bias).all().item()):
        raise ValueError("dual-radial biases must be finite")

    for guard in source_guards:
        guard.check()
    derived_guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("dual-radial packed forward weight_big", forward_big),
            ("dual-radial packed forward weight_small", forward_small),
            ("dual-radial packed backward weight_big", backward_big),
            ("dual-radial packed backward weight_small", backward_small),
            ("dual-radial packed bias", packed_bias),
        )
    )
    return PreparedUMADualRadialW1(
        spec=spec,
        _forward_big=forward_big,
        _forward_small=forward_small,
        _backward_big=backward_big,
        _backward_small=backward_small,
        _bias=packed_bias,
        _source_guards=source_guards,
        _derived_guards=derived_guards,
        _counters=CallCounters(),
    )


__all__ = [
    "DUAL_RADIAL_W1_BACKEND",
    "DUAL_RADIAL_W1_BLOCK_K",
    "DUAL_RADIAL_W1_EDGE_WIDTH",
    "DUAL_RADIAL_W1_INPUT_WIDTH",
    "DUAL_RADIAL_W1_MESSAGE_WIDTH",
    "DUAL_RADIAL_W1_OUTPUT_WIDTH",
    "DUAL_RADIAL_W1_PACKED_WEIGHT_BLOCKS",
    "DUAL_RADIAL_W1_SM80_BACKEND",
    "DUAL_RADIAL_W1_SM90_BACKEND",
    "PreparedUMADualRadialW1",
    "DualRadialW1RuntimeInfo",
    "prepare_uma_dual_radial_w1",
    "uma_dual_radial_w1",
    "uma_dual_radial_w1_dx",
]
