# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common host validation and frozen-state guards for FastF32 kernels."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.fx.experimental.proxy_tensor import get_innermost_proxy_mode

from nvalchemi_models._runtime.compilation_context import trace_module_is_validated

INT32_MAX = 2**31 - 1
_DEFAULT_PATH_WIDTH = 128
_SUPPORTED_BLOCK_K = frozenset({32, 64})
TENSOR_ALIGNMENT = 16

_HOOK_REGISTRIES = (
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_state_dict_pre_hooks",
    "_state_dict_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
)


def _require_cuda_tensor(name: str, tensor: torch.Tensor) -> None:
    """Reject tensors that cannot be consumed by the CUDA-only backend."""
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor")


def validate_frozen_linear(
    module: nn.Module,
    *,
    require_cuda_tensor: Callable[[str, torch.Tensor], None] = _require_cuda_tensor,
) -> tuple[nn.Parameter, nn.Parameter | None]:
    """Return the frozen CUDA parameters of a plain linear layer in eval mode."""
    if type(module) is not nn.Linear:
        raise TypeError(
            "module must be exactly torch.nn.Linear; subclasses cannot be "
            "converted without knowing their forward semantics"
        )
    if module.training:
        raise RuntimeError("source nn.Linear must be in eval mode before conversion")
    if "forward" in module.__dict__:
        raise ValueError("source nn.Linear must not have a monkey-patched forward")
    if set(module._parameters) != {"weight", "bias"}:
        raise ValueError("source nn.Linear must register only weight and bias")
    if module._buffers:
        raise ValueError("source nn.Linear must not have registered buffers")
    if module._modules:
        raise ValueError("source nn.Linear must not have child modules")
    if any(getattr(module, name, None) for name in _HOOK_REGISTRIES):
        raise ValueError(
            "source nn.Linear must not have module or state-dict hooks; "
            "conversion would discard their semantics"
        )

    weight = module.weight
    if not isinstance(weight, nn.Parameter):
        raise TypeError("source nn.Linear weight must be an nn.Parameter")
    if weight.requires_grad:
        raise RuntimeError("source nn.Linear weight must be frozen (requires_grad=False)")
    if weight.dtype != torch.float32:
        raise TypeError("source nn.Linear weight must have dtype torch.float32")
    if weight.ndim != 2 or tuple(weight.shape) != (
        module.out_features,
        module.in_features,
    ):
        raise ValueError("source nn.Linear weight shape does not match its feature sizes")
    if module.in_features <= 0 or module.out_features <= 0:
        raise ValueError("source nn.Linear feature sizes must be positive")
    if any(stride <= 0 for stride in weight.stride()):
        raise ValueError("source nn.Linear weight must have positive strides")
    require_cuda_tensor("source nn.Linear weight", weight)

    bias = module.bias
    if bias is not None:
        if not isinstance(bias, nn.Parameter):
            raise TypeError("source nn.Linear bias must be an nn.Parameter or None")
        if bias.requires_grad:
            raise RuntimeError("source nn.Linear bias must be frozen (requires_grad=False)")
        if bias.dtype != torch.float32:
            raise TypeError("source nn.Linear bias must have dtype torch.float32")
        if bias.ndim != 1 or tuple(bias.shape) != (module.out_features,):
            raise ValueError("source nn.Linear bias shape does not match out_features")
        if bias.device != weight.device:
            raise ValueError("source nn.Linear weight and bias must share a CUDA device")
        require_cuda_tensor("source nn.Linear bias", bias)

    return weight, bias


def require_plain_int(name: str, value: object, *, positive: bool = False) -> int:
    """Validate an ordinary Python integer used by a kernel plan."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must be non-negative")
    if value > INT32_MAX:
        raise ValueError(f"{name} exceeds the int32 kernel range")
    return value


def validate_block_k(block_k: object, *, name: str = "block_k") -> int:
    """Validate a supported grouped/indexed GEMM reduction tile."""
    block_k = require_plain_int(name, block_k, positive=True)
    if block_k not in _SUPPORTED_BLOCK_K:
        raise ValueError(f"{name} must be 32 or 64")
    return block_k


def is_compiler_visible_tracing() -> bool:
    """Return whether tensor work must stay visible to a graph tracer."""
    return torch.compiler.is_compiling() or get_innermost_proxy_mode() is not None


def cuda_autocast_enabled() -> bool:
    """Report CUDA autocast for launchers that supply their own diagnostics."""
    try:
        return bool(torch.is_autocast_enabled("cuda"))
    except TypeError:  # pragma: no cover - older PyTorch compatibility
        return bool(torch.is_autocast_enabled())


def validate_cuda_autocast_disabled() -> None:
    """Reject CUDA autocast with a host-only check before native dispatch."""
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError("CUDA autocast is unsupported for FastF32")


def validate_tensor_alignment(tensor: Tensor, *, name: str) -> None:
    """Reject unusual offset storage that violates the native load contract."""
    if tensor.data_ptr() % TENSOR_ALIGNMENT:
        raise ValueError(f"{name} must be {TENSOR_ALIGNMENT}-byte aligned")


def validate_flattened_address_range(*, rows: int, width: int, name: str) -> None:
    """Keep every row-major element offset representable by the kernel ABI."""
    if rows > INT32_MAX // width:
        raise ValueError(
            f"{name} row count exceeds the safe int32 flattened-address range for width {width}"
        )


def validate_packed_group_range(
    *,
    route_count: int,
    groups_per_route: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
) -> None:
    """Keep the largest packed-weight group offset representable by int32."""
    if route_count <= 0 or groups_per_route <= 0:
        raise ValueError("route_count and groups_per_route must be positive")
    if path_width <= 0:
        raise ValueError("path_width must be positive")
    maximum_packed_groups = INT32_MAX // (path_width * path_width)
    if route_count > maximum_packed_groups // groups_per_route:
        raise ValueError("route_count * groups_per_route exceeds the safe int32 packed-group range")


def parameter_binding_metadata(tensor: Tensor) -> tuple[int, ...]:
    """Capture TensorImpl, storage, and view identity without reading device data."""
    # ``_cdata`` is intentionally isolated here. PyTorch has no public
    # TensorImpl identity API, while storage/data pointers alone cannot detect a
    # replacement Parameter that aliases the same storage.
    return (
        int(tensor._cdata),
        int(tensor.untyped_storage()._cdata),
        int(tensor.data_ptr()),
        int(tensor.storage_offset()),
        *(int(value) for value in tensor.shape),
        *(int(value) for value in tensor.stride()),
    )


def check_parameter_binding(
    weight: Tensor | None,
    bias: Tensor | None,
    weight_metadata: list[int],
    bias_metadata: list[int],
    *,
    input_width: int,
    output_width: int,
    device: torch.device,
) -> None:
    """Fail closed when a compiled adapter no longer owns its packed parameters.

    The captured metadata already contains the exact shape and stride.  Do not
    impose a dense ``nn.Linear`` shape here: model adapters such as MACE retain
    their native flat checkpoint parameter while using the same compiled
    lifetime guard.
    """
    if not weight_metadata:
        if weight is not None or bias is not None or bias_metadata:
            raise RuntimeError("FastF32 parameter binding metadata is inconsistent")
        return

    rebuild = "rebuild the prepared FastF32 adapter"
    if weight is None:
        raise RuntimeError(f"FastF32 bound weight was removed after preparation; {rebuild}")
    if (
        weight.dtype != torch.float32
        or weight.device != device
        or weight.requires_grad
        or parameter_binding_metadata(weight) != tuple(weight_metadata)
    ):
        raise RuntimeError(
            f"FastF32 bound weight was replaced or rebound after preparation; {rebuild}"
        )

    if not bias_metadata:
        if bias is not None:
            raise RuntimeError(f"FastF32 bound bias was added after preparation; {rebuild}")
        return
    if bias is None:
        raise RuntimeError(f"FastF32 bound bias was removed after preparation; {rebuild}")
    if (
        bias.dtype != torch.float32
        or bias.device != device
        or bias.requires_grad
        or parameter_binding_metadata(bias) != tuple(bias_metadata)
    ):
        raise RuntimeError(
            f"FastF32 bound bias was replaced or rebound after preparation; {rebuild}"
        )


def _tensor_version(name: str, tensor: torch.Tensor) -> int:
    try:
        return int(tensor._version)
    except RuntimeError as error:
        raise ValueError(
            f"{name} must track a PyTorch version counter; create it outside torch.inference_mode()"
        ) from error


def _tensor_signature(name: str, tensor: torch.Tensor) -> tuple[object, ...]:
    return (
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        int(tensor.storage_offset()),
        int(tensor.data_ptr()),
        bool(tensor.requires_grad),
        _tensor_version(name, tensor),
    )


@dataclass(frozen=True, slots=True)
class ParameterBinding:
    """Identity and storage snapshot for the parameters packed by one plan."""

    weight: weakref.ReferenceType[nn.Parameter]
    weight_signature: tuple[object, ...]
    weight_binding_metadata: tuple[int, ...]
    bias: weakref.ReferenceType[nn.Parameter] | None
    bias_signature: tuple[object, ...] | None
    bias_binding_metadata: tuple[int, ...]

    @classmethod
    def capture(
        cls,
        weight: nn.Parameter,
        bias: nn.Parameter | None,
    ) -> ParameterBinding:
        return cls(
            weight=weakref.ref(weight),
            weight_signature=_tensor_signature("weight", weight),
            weight_binding_metadata=parameter_binding_metadata(weight),
            bias=None if bias is None else weakref.ref(bias),
            bias_signature=None if bias is None else _tensor_signature("bias", bias),
            bias_binding_metadata=() if bias is None else parameter_binding_metadata(bias),
        )

    def check(self, module: nn.Linear) -> None:
        """Validate the parameters registered on a ``FastF32Linear``."""
        self.check_tensors(
            module.weight,
            module.bias,
            adapter_name="FastF32Linear",
            rebuild="rebuild it with FastF32Linear.from_linear()",
        )

    def check_tensors(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        adapter_name: str,
        rebuild: str,
    ) -> None:
        """Validate live tensors for any prepared one-route model adapter."""
        if self.weight() is not weight:
            raise RuntimeError(f"{adapter_name} weight was replaced after preparation; {rebuild}")
        if _tensor_signature("weight", weight) != self.weight_signature:
            raise RuntimeError(f"{adapter_name} weight changed after preparation; {rebuild}")

        if self.bias is None:
            if bias is not None:
                raise RuntimeError(f"{adapter_name} bias was added after preparation; {rebuild}")
            return
        if self.bias() is not bias:
            raise RuntimeError(f"{adapter_name} bias was replaced after preparation; {rebuild}")
        assert bias is not None  # noqa: S101 - invariant after captured-bias identity check
        if _tensor_signature("bias", bias) != self.bias_signature:
            raise RuntimeError(f"{adapter_name} bias changed after preparation; {rebuild}")

    def check_source(
        self,
        weight: nn.Parameter,
        bias: nn.Parameter | None,
    ) -> None:
        """Reject parameter changes while the planner was packing weights."""
        if self.weight() is not weight:
            raise RuntimeError("source nn.Linear weight was replaced during preparation")
        if _tensor_signature("weight", weight) != self.weight_signature:
            raise RuntimeError("source nn.Linear weight changed during preparation")
        if self.bias is None:
            if bias is not None:
                raise RuntimeError("source nn.Linear bias was added during preparation")
            return
        if self.bias() is not bias:
            raise RuntimeError("source nn.Linear bias was replaced during preparation")
        assert bias is not None  # noqa: S101 - invariant after captured-bias identity check
        if _tensor_signature("bias", bias) != self.bias_signature:
            raise RuntimeError("source nn.Linear bias changed during preparation")


def _root_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return the oldest PyTorch view base while preserving object identity."""
    root = tensor
    seen = {id(root)}
    while isinstance(root._base, torch.Tensor):
        root = root._base
        if id(root) in seen:
            raise RuntimeError("unexpected cycle in the PyTorch tensor view chain")
        seen.add(id(root))
    return root


def _view_signature(tensor: torch.Tensor) -> tuple[object, ...]:
    return (
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        int(tensor.storage_offset()),
        int(tensor.data_ptr()),
        bool(tensor.requires_grad),
    )


@dataclass(frozen=True, slots=True)
class TensorGuard:
    """Keep a tensor and its root alive and reject stale prepared state."""

    name: str
    source: torch.Tensor
    root: torch.Tensor
    source_version: int
    root_version: int
    view_signature: tuple[object, ...]
    version_sentinel: torch.Tensor

    @classmethod
    def capture(cls, name: str, source: torch.Tensor) -> TensorGuard:
        root = _root_tensor(source)
        source_version = _tensor_version(name, source)
        # A zero-element tensor provides an independent version counter.  The
        # custom-op dispatcher may shift every input version uniformly, so the
        # compiled path compares counters rather than absolute integers.
        with torch.inference_mode(False):
            version_sentinel = torch.empty(
                0,
                dtype=torch.uint8,
                device=source.device,
            )
        if source_version:
            set_version = getattr(torch._C._autograd, "_unsafe_set_version_counter", None)
            if set_version is not None:
                try:
                    # Only initialize our fresh, unshared sentinel. Never reset
                    # a source counter or hide a mutation from autograd.
                    set_version([version_sentinel], [source_version])
                except (AttributeError, RuntimeError, TypeError):
                    pass
            if int(version_sentinel._version) != source_version:
                # Retain compatibility if this optional Torch API is absent,
                # raises, or does not implement the expected counter semantics.
                with torch.inference_mode(False):
                    version_sentinel = torch.empty_like(version_sentinel)
                for _ in range(source_version):
                    torch.autograd.graph.increment_version(version_sentinel)
        return cls(
            name=name,
            source=source,
            root=root,
            source_version=source_version,
            root_version=_tensor_version(name, root),
            view_signature=_view_signature(source),
            version_sentinel=version_sentinel,
        )

    def check(self) -> None:
        if _root_tensor(self.source) is not self.root:
            raise RuntimeError(f"{self.name} view identity changed after preparation")
        if _view_signature(self.source) != self.view_signature:
            raise RuntimeError(f"{self.name} view metadata changed after preparation")
        if _tensor_version(self.name, self.source) != self.source_version:
            raise RuntimeError(f"{self.name} was modified after preparation")
        if _tensor_version(self.name, self.root) != self.root_version:
            raise RuntimeError(f"the root tensor of {self.name} was modified after preparation")


def custom_op_guard_state(
    *guard_groups: tuple[TensorGuard, ...],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Flatten prepared tensors and their independent version sentinels."""
    guards = tuple(guard for group in guard_groups for guard in group)
    return (
        [guard.source for guard in guards],
        [guard.version_sentinel for guard in guards],
    )


@dataclass(slots=True)
class CallCounters:
    """Count eager plan launches outside compiled execution."""

    forward_calls: int = 0
    backward_calls: int = 0


def check_guard_versions(
    guard_tensors: Sequence[Tensor],
    guard_sentinels: Sequence[Tensor],
) -> None:
    """Reject prepared state that changed after its one-time packing step."""
    if len(guard_tensors) != len(guard_sentinels):
        raise RuntimeError("prepared tensor guard metadata is inconsistent")
    for index, (tensor, sentinel) in enumerate(zip(guard_tensors, guard_sentinels, strict=True)):
        try:
            current_version = int(tensor._version)
            expected_version = int(sentinel._version)
        except RuntimeError as error:
            raise RuntimeError(
                f"prepared tensor {index} no longer has a version counter; "
                "create prepared state outside torch.inference_mode() and use "
                "torch.no_grad() for compiled routed calls"
            ) from error
        if tensor.requires_grad:
            raise RuntimeError(f"prepared tensor {index} requires gradients after preparation")
        if current_version != expected_version:
            raise RuntimeError(
                f"prepared tensor {index} was modified after preparation "
                f"(expected version {expected_version}, found {current_version})"
            )


def register_packed_parameter_guards(module: nn.Module, sources: list[Tensor]) -> tuple[int, ...]:
    """Save version markers and tensor identities for compiled packed projections.

    Parameters
    ----------
    module : torch.nn.Module
        Adapter on which to register non-persistent version sentinel buffers.
    sources : list of torch.Tensor
        Source parameters in the order used by the compiled guard.

    Returns
    -------
    tuple of int
        Alternating TensorImpl identities and data pointers for the source parameters.
    """
    identities = []
    for index, source in enumerate(sources):
        marker = TensorGuard.capture("packed parameter", source).version_sentinel
        module.register_buffer(f"_parameter_sentinel_{index}", marker, persistent=False)
        identities.extend((int(source._cdata), source.data_ptr()))
    return tuple(identities)


def packed_parameter_guard_inputs(
    module: nn.Module, sources: list[Tensor], identities: tuple[int, ...]
) -> tuple[list[Tensor], list[int] | None]:
    """Pass live parameters and their saved version markers to a compiled kernel.

    Parameters
    ----------
    module : torch.nn.Module
        Adapter holding the registered version sentinel buffers.
    sources : list of torch.Tensor
        Live source parameters in registration order.
    identities : tuple of int
        Alternating TensorImpl identities and data pointers captured at registration.

    Returns
    -------
    guards : list of torch.Tensor
        Source parameters followed by their sentinels. Empty when the calculation
        runner validates this FX trace copy.
    guard_identities : list of int or None
        Saved identities for direct Torch compilation. None during FX tracing
        or when the calculation runner handles validation.
    """
    compiling = torch.compiler.is_compiling()
    if not compiling and trace_module_is_validated(module):
        return [], None
    markers = [
        getattr(module, f"_parameter_sentinel_{index}") for index in range(len(identities) // 2)
    ]
    # Symbolic FX capture can lift the original module's state into a graph
    # traced from a copy. The calculation runner checks identity in that case.
    return sources + markers, list(identities) if compiling else None


def check_packed_parameter_bindings(
    guards: list[Tensor],
    identities: list[int] | None,
    rebuild: str,
) -> None:
    """Check the live parameters against their saved identities and version markers.

    Parameters
    ----------
    guards : list of torch.Tensor
        Live source parameters followed by their independent version sentinels.
    identities : list of int or None
        Alternating saved TensorImpl identities and data pointers. None skips
        identity checks while retaining version and frozen-state checks.
    rebuild : str
        Instructions for rebuilding stale state, included in error messages.

    Returns
    -------
    None
        Return normally when the packed parameter bindings remain valid.
    """
    if len(guards) % 2 or (identities is not None and len(guards) != len(identities)):
        raise RuntimeError(f"packed parameters changed after preparation; {rebuild}")
    count = len(guards) // 2
    # The first half of the list contains live parameters. The second holds
    # independent counters, so a uniform shift by the dispatcher cancels out.
    for index in range(count):
        source, marker = guards[index], guards[count + index]
        if (
            source.requires_grad
            or source.is_inference()
            or source._version != marker._version
            or (
                identities is not None
                and (
                    source._cdata != identities[2 * index]
                    or source.data_ptr() != identities[2 * index + 1]
                )
            )
        ):
            raise RuntimeError(f"packed parameters changed after preparation; {rebuild}")


def register_guarded_packed_op(
    name: str,
    kernel: Callable[..., Any],
    fake_kernel: Callable[..., Any],
    setup_context: Callable[..., None],
    backward: Callable[..., tuple[Any, ...]],
    *,
    rebuild: str,
) -> None:
    """Add standalone checks while keeping the numerical operator's schema.

    The two guard arguments come first so the kernel's optional output
    arguments keep their defaults.

    Parameters
    ----------
    name : str
        Qualified custom operator name, including its namespace.
    kernel : callable
        Numerical implementation to run after checking the source parameters.
    fake_kernel : callable
        Fake implementation that describes outputs without running the kernel.
    setup_context : callable
        Autograd setup function receiving the numerical inputs and output.
    backward : callable
        Backward function accepting needs_input_grad for the numerical inputs.
    rebuild : str
        Instructions for rebuilding stale state, included in guard errors.

    Returns
    -------
    None
        Register the guarded operator, its fake implementation, and autograd support.
    """
    schema = torch.library.infer_schema(kernel, mutates_args=())

    @torch.library.custom_op(
        name,
        mutates_args=(),
        schema=f"(Tensor[] guard_tensors, SymInt[]? guard_identities, {schema[1:]}",
    )
    def guarded(guard_tensors, guard_identities, *args, **kwargs):
        check_packed_parameter_bindings(guard_tensors, guard_identities, rebuild)
        return kernel(*args, **kwargs)

    @guarded.register_fake
    def fake_guarded(guard_tensors, guard_identities, *args, **kwargs):
        return fake_kernel(*args, **kwargs)

    def setup_guarded_context(ctx, inputs, output):
        ctx.guard_count = len(inputs[0])
        setup_context(ctx, inputs[2:], output)

    def guarded_backward(ctx, *grads):
        kernel_grads = backward(ctx, *grads, needs_input_grad=ctx.needs_input_grad[2:])
        return [None] * ctx.guard_count, None, *kernel_grads

    guarded.register_autograd(guarded_backward, setup_context=setup_guarded_context)


__all__ = (
    "CallCounters",
    "INT32_MAX",
    "ParameterBinding",
    "TENSOR_ALIGNMENT",
    "TensorGuard",
    "check_guard_versions",
    "check_packed_parameter_bindings",
    "check_parameter_binding",
    "cuda_autocast_enabled",
    "custom_op_guard_state",
    "is_compiler_visible_tracing",
    "packed_parameter_guard_inputs",
    "parameter_binding_metadata",
    "register_guarded_packed_op",
    "register_packed_parameter_guards",
    "require_plain_int",
    "validate_block_k",
    "validate_cuda_autocast_disabled",
    "validate_flattened_address_range",
    "validate_packed_group_range",
    "validate_tensor_alignment",
)
