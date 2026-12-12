# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen ``torch.nn.Linear`` adapter for the shared FastF32 kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Never

import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    is_compiler_visible_tracing,
)
from nvalchemi_models._kernels.fastf32.validation import (
    validate_cuda_autocast_disabled as _validate_cuda_autocast_disabled,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from nvalchemi_models._kernels.fastf32.linear.plan import (
        GroupedLinearRuntimeInfo,
        PreparedGroupedLinear,
    )

__all__ = ("FastF32Linear",)

# Existing adapters may still import the earlier helper name.
_ParameterBinding = ParameterBinding


_PATH_WIDTH = 128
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


def _validate_plain_linear(
    module: nn.Linear,
    *,
    require_cuda_tensor: Callable[[str, torch.Tensor], None],
) -> tuple[nn.Parameter, nn.Parameter | None]:
    """Validate conversion without changing any source-module state."""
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
    if module.in_features % _PATH_WIDTH or module.out_features % _PATH_WIDTH:
        raise ValueError("source nn.Linear feature sizes must be multiples of 128")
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


class FastF32Linear(nn.Linear):
    """Prepared FastF32 replacement for one frozen FP32 ``nn.Linear``.

    Construct instances with :meth:`from_linear`. The source weight and bias
    parameters are registered directly on the replacement, so parameter
    identity and the native ``weight``/``bias`` state-dict keys are preserved.
    FastF32 supplies gradients only for the input; parameter gradients,
    training, moving the prepared module, and second derivatives are not
    supported. Source activations and input-adjoint gradients require
    16-byte-aligned CUDA storage; normal PyTorch CUDA allocations satisfy this.
    Prepared instances cannot be deep-copied directly or through a parent
    module. Deep-copy the source layer or model before converting its layers.
    """

    _fastf32_plan: PreparedGroupedLinear
    _fastf32_binding: _ParameterBinding

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reject direct construction; adapt an already-loaded frozen layer."""
        del args, kwargs
        raise TypeError("FastF32Linear must be constructed with FastF32Linear.from_linear()")

    @classmethod
    def from_linear(
        cls,
        module: nn.Linear,
        *,
        block_k: int = 32,
        backward_block_k: int | None = None,
        scheduler_policy: Literal["nvidia", "balanced"] | None = None,
        forward_cta_cap_per_sm: Literal[1, 2, 3, 4] = 1,
        backward_cta_cap_per_sm: Literal[1, 2, 3, 4] = 1,
    ) -> FastF32Linear:
        """Prepare an eligible ``nn.Linear`` without copying its parameters.

        The source must already be frozen, in evaluation mode, on CUDA, and
        use FP32 parameters. Both feature widths must be positive multiples of
        128. Preparation happens before the replacement is created, so a
        failure leaves ``module`` untouched.
        """
        if cls is not FastF32Linear:
            raise TypeError("FastF32Linear.from_linear() cannot construct subclasses")
        if not isinstance(module, nn.Linear):
            raise TypeError("module must be a torch.nn.Linear")
        if isinstance(module, FastF32Linear):
            module._validate_prepared_state()
            return module

        # Resolve through the package facade so legacy callers that replace the
        # private planner hooks for structural testing continue to work after
        # ``linear.py`` became the ``linear`` package.
        from nvalchemi_models._kernels.fastf32 import linear as linear_api

        weight, bias = _validate_plain_linear(
            module,
            require_cuda_tensor=linear_api._require_cuda_tensor,
        )
        before = _ParameterBinding.capture(weight, bias)

        # torch.nn.Linear stores [output, input]; the shared planner consumes
        # the canonical matrix [input, output]. This is a view, not a copy.
        plan = linear_api.prepare_dense_linear(
            weight.transpose(0, 1),
            bias=bias,
            block_k=block_k,
            backward_block_k=backward_block_k,
            scheduler_policy=scheduler_policy,
            forward_cta_cap_per_sm=forward_cta_cap_per_sm,
            backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        )
        before.check_source(weight, bias)

        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.in_features = module.in_features
        converted.out_features = module.out_features
        converted.register_parameter("weight", weight)
        converted.register_parameter("bias", bias)
        object.__setattr__(converted, "_fastf32_plan", plan)
        object.__setattr__(converted, "_fastf32_binding", before)
        nn.Module.train(converted, False)
        return converted

    @property
    def backend(self) -> str:
        """Return the architecture implementation chosen for this plan."""
        self._validate_prepared_state()
        return self._fastf32_plan.backend

    def runtime_info(self) -> GroupedLinearRuntimeInfo:
        """Return routing, tuning, and call counters for the prepared plan."""
        self._validate_prepared_state()
        return self._fastf32_plan.runtime_info()

    def train(self, mode: bool = True) -> FastF32Linear:
        """Keep the adapter in evaluation mode and reject training use."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("FastF32Linear is inference-only and cannot enter train mode")
        return super().train(False)

    def __deepcopy__(self, memo: dict[int, object]) -> Never:
        """Reject copies that would separate this adapter from its prepared plan."""
        del memo
        raise RuntimeError(
            "a prepared FastF32Linear cannot be deep-copied; deep-copy the source "
            "nn.Linear or model before converting it with FastF32Linear.from_linear()"
        )

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> FastF32Linear:
        del fn, recurse
        raise RuntimeError(
            "a prepared FastF32Linear cannot be moved or converted; "
            "move the source nn.Linear first, then call from_linear() again"
        )

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("FastF32Linear must remain in eval mode")
        # The compiled custom op receives the live parameters explicitly and
        # checks their captured identity. Keep pointer inspection out of tracing;
        # it is performed inside the opaque op at execution time.
        if not is_compiler_visible_tracing():
            self._fastf32_binding.check(self)

    def _validate_input(self, input: torch.Tensor) -> None:
        from nvalchemi_models._kernels.fastf32 import linear as linear_api

        if not isinstance(input, torch.Tensor):
            raise TypeError("input must be a torch.Tensor")
        if input.ndim == 0:
            raise ValueError("input must have at least one dimension")
        if input.shape[-1] != self.in_features:
            raise ValueError(f"input final dimension must equal in_features={self.in_features}")
        if input.dtype != torch.float32:
            raise TypeError("input must have dtype torch.float32")
        linear_api._require_cuda_tensor("input", input)
        if input.device != self.weight.device:
            raise ValueError("input and FastF32Linear parameters must share a CUDA device")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply FastF32 to the final axis of an arbitrary-rank input."""
        compiling = is_compiler_visible_tracing()
        if not compiling:
            # Check before a noncontiguous input could require a CUDA copy.
            _validate_cuda_autocast_disabled()
        self._validate_prepared_state()
        self._validate_input(input)
        if input.numel() == 0:
            # Keep the input adjoint connected without launching FastF32. A
            # compiled empty branch has no custom-op parameter binding guard;
            # model consumers must validate prepared state before graph entry.
            return F.linear(input, self.weight, self.bias)
        leading_shape = input.shape[:-1]
        source = input.reshape(-1, self.in_features).contiguous()
        if compiling:
            output = self._fastf32_plan._call_from_module(
                source,
                weight=self.weight,
                bias=self.bias,
                weight_binding_metadata=self._fastf32_binding.weight_binding_metadata,
                bias_binding_metadata=self._fastf32_binding.bias_binding_metadata,
            )
        else:
            # The module already performed the host check before this point.
            output = self._fastf32_plan._call(
                source,
                None,
                None,
                autocast_checked=True,
            )
        return output.reshape(*leading_shape, self.out_features)
