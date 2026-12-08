# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the two-launch SM80 radial chain for MACE FastF32."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models._kernels.fastf32.bf16x6 import pack_bf16x6_weights
from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    TensorGuard,
    custom_op_guard_state,
    is_compiler_visible_tracing,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    _HOOK_REGISTRIES,
    _PairRowsFullyConnectedNet,
)
from nvalchemi_models.models.mace._kernels.radial.exact_k64.plan import (
    PreparedExactK64Projection,
)
from nvalchemi_models.models.mace._kernels.radial.hidden_chain import (
    BACKEND,
    BACKWARD_BACKEND,
    FORWARD_BACKEND,
    hidden_radial_chain,
)
from nvalchemi_models.nn._o3.nonlinear import (
    _SILU_NORMALIZE2MOM as SILU_NORMALIZE2MOM,
)
from nvalchemi_models.nn._o3.nonlinear import (
    FullyConnectedNet,
    _Layer,
)

_TARGETS = (
    ("interactions.0.conv_tp_weights", 512),
    ("interactions.1.conv_tp_weights", 1280),
)
_INSTALL_ATTRIBUTE = "_fastf32_hidden_radial_install_info"


class _UnsupportedHiddenRadialConfiguration(RuntimeError):
    """Expected source mismatch that leaves the qualified SM80 stack unchanged."""


@dataclass(frozen=True, slots=True)
class _Plan:
    hidden_forward: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    hidden_dx: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    final_plan: PreparedExactK64Projection
    bindings: tuple[ParameterBinding, ParameterBinding, ParameterBinding]
    binding_metadata: tuple[int, ...]
    binding_offsets: tuple[int, ...]
    source_guards: tuple[TensorGuard, ...]
    derived_guards: tuple[TensorGuard, ...]
    hidden_semantics: tuple[tuple[object, ...], ...]

    def check_guards(self) -> None:
        for guard in (*self.source_guards, *self.derived_guards):
            guard.check()


@dataclass(frozen=True, slots=True)
class HiddenRadialChainInstallInfo:
    """Record the two MACE radial MLPs using hidden-chain plus exact-K64."""

    backend: str
    hidden_forward_backend: str
    hidden_backward_backend: str
    exact_k64_backend: str
    module_names: tuple[str, ...]
    output_widths: tuple[int, ...]
    forward_launches_per_mlp: int = 2
    backward_launches_per_mlp: int = 2


class _HiddenRadialMLP(_PairRowsFullyConnectedNet):
    _hidden_radial_plan: _Plan

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("hidden radial wrappers are created only during installation")

    @classmethod
    def from_source(cls, source: _PairRowsFullyConnectedNet, plan: _Plan) -> _HiddenRadialMLP:
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.hs = list(source.hs)
        for index in range(4):
            converted.add_module(f"layer{index}", getattr(source, f"layer{index}"))
        object.__setattr__(converted, "_hidden_radial_plan", plan)
        object.__setattr__(
            converted,
            "_fastf32_direct_pair_features",
            bool(getattr(source, "_fastf32_direct_pair_features", False)),
        )
        nn.Module.train(converted, False)
        return converted

    def forward(self, edge_features: torch.Tensor) -> torch.Tensor:
        compiling = is_compiler_visible_tracing()
        self._validate_prepared_state()
        if not compiling:
            validate_cuda_autocast_disabled()
            if edge_features.ndim != 2 or edge_features.shape[1] != 10:
                raise ValueError("hidden radial input must have shape [pair_rows, 10]")
            if edge_features.shape[0] <= 0:
                raise ValueError("hidden radial input must contain positive rows")
        if not getattr(self, "_fastf32_direct_pair_features", False):
            raise RuntimeError("hidden radial chain requires direct reciprocal-pair features")

        plan = self._hidden_radial_plan
        bound_weights = [getattr(self, f"layer{index}").weight for index in range(3)]
        guard_tensors, guard_sentinels = custom_op_guard_state(
            plan.source_guards,
            plan.derived_guards,
        )
        hidden, _derivatives = hidden_radial_chain(
            edge_features,
            *plan.hidden_forward,
            *plan.hidden_dx,
            bound_weights,
            list(plan.binding_metadata),
            list(plan.binding_offsets),
            guard_tensors,
            guard_sentinels,
        )
        return self.layer3(hidden)

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("a prepared hidden radial chain must remain in evaluation mode")
        for index, expected in enumerate(self._hidden_radial_plan.hidden_semantics):
            layer = getattr(self, f"layer{index}")
            actual = (
                type(layer),
                layer.act,
                layer.h_in,
                layer.h_out,
                layer.var_in,
                layer.var_out,
            )
            if actual != expected:
                raise RuntimeError(f"hidden radial semantics changed at layer {index}")
        self.layer3._validate_prepared_state()
        if self.layer3._exact_k64_plan is not self._hidden_radial_plan.final_plan:
            raise RuntimeError("the exact-K64 plan changed after hidden radial preparation")
        if not is_compiler_visible_tracing():
            for index, binding in enumerate(self._hidden_radial_plan.bindings):
                binding.check_tensors(
                    getattr(self, f"layer{index}").weight,
                    None,
                    adapter_name=f"FastF32 hidden radial layer {index}",
                    rebuild="reload the checkpoint and prepare captured mode='optimized'",
                )
            self._hidden_radial_plan.check_guards()

    def train(self, mode: bool = True) -> _HiddenRadialMLP:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a prepared hidden radial chain cannot enter training mode")
        return super().train(False)

    def _apply(self, fn: object, recurse: bool = True) -> _HiddenRadialMLP:
        del fn, recurse
        raise RuntimeError(
            "a prepared hidden radial chain cannot be moved or converted; "
            "reload the checkpoint and prepare captured mode='optimized'"
        )


def _validate_hidden_layer_contract(
    name: str,
    source: FullyConnectedNet,
    output_width: int,
) -> None:
    """Validate architecture-neutral hidden-layer math and checkpoint state."""
    expected_widths = [10, 64, 64, 64, output_width]
    if source.training or source.hs != expected_widths:
        raise _UnsupportedHiddenRadialConfiguration(
            f"unexpected radial MLP at {name}: expected {expected_widths}"
        )
    if set(source._modules) != {f"layer{index}" for index in range(4)}:
        raise _UnsupportedHiddenRadialConfiguration(f"unexpected radial child layout at {name}")
    if source._parameters or source._buffers or "forward" in source.__dict__:
        raise _UnsupportedHiddenRadialConfiguration(f"unexpected radial root state at {name}")
    if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedHiddenRadialConfiguration(f"unexpected radial root hooks at {name}")

    for index, (input_width, hidden_width) in enumerate(
        zip(expected_widths[:3], expected_widths[1:4], strict=True)
    ):
        layer = getattr(source, f"layer{index}")
        if type(layer) is not _Layer:
            raise _UnsupportedHiddenRadialConfiguration(
                f"unexpected hidden radial layer type at {name}.layer{index}"
            )
        try:
            closure = inspect.getclosurevars(layer.act)
        except TypeError:
            closure = None
        normalized_silu = (
            closure is not None
            and closure.nonlocals.get("act") is F.silu
            and closure.nonlocals.get("cst") == SILU_NORMALIZE2MOM
        )
        if (
            layer.h_in != input_width
            or layer.h_out != hidden_width
            or not normalized_silu
            or not isinstance(layer.var_in, Real)
            or not isinstance(layer.var_out, Real)
            or float(layer.var_in) != 1.0
            or float(layer.var_out) != 1.0
        ):
            raise _UnsupportedHiddenRadialConfiguration(
                f"unexpected hidden radial semantics at {name}.layer{index}"
            )
        if (
            layer.training
            or set(layer._parameters) != {"weight"}
            or layer._modules
            or layer._buffers
            or not isinstance(layer.weight, nn.Parameter)
            or layer.weight.requires_grad
            or layer.weight.dtype != torch.float32
            or layer.weight.device.type != "cuda"
            or tuple(layer.weight.shape) != (input_width, hidden_width)
            or "forward" in layer.__dict__
            or any(getattr(layer, registry, None) for registry in _HOOK_REGISTRIES)
        ):
            raise _UnsupportedHiddenRadialConfiguration(
                f"unexpected hidden radial state at {name}.layer{index}"
            )


def _validate_native_hidden_layers(
    name: str,
    source: FullyConnectedNet,
    output_width: int,
) -> None:
    """Validate the native radial MLP seen by mutation-free MPA preflight."""
    if type(source) is not FullyConnectedNet:
        actual = "missing" if source is None else type(source).__name__
        raise _UnsupportedHiddenRadialConfiguration(
            f"expected a native FullyConnectedNet at {name}; got {actual}"
        )
    _validate_hidden_layer_contract(name, source, output_width)


def _validate_hidden_layers(
    name: str,
    source: FullyConnectedNet,
    output_width: int,
) -> None:
    """Validate the reciprocal wrapper consumed by hidden-chain installation."""
    if not isinstance(source, _PairRowsFullyConnectedNet):
        actual = "missing" if source is None else type(source).__name__
        raise _UnsupportedHiddenRadialConfiguration(
            f"expected a reciprocal-pair radial MLP at {name}; got {actual}"
        )
    _validate_hidden_layer_contract(name, source, output_width)


def _validate_source(name: str, source: FullyConnectedNet, output_width: int) -> None:
    _validate_hidden_layers(name, source, output_width)
    if not getattr(source, "_fastf32_direct_pair_features", False):
        raise RuntimeError(f"direct reciprocal-pair features are missing at {name}")
    if not hasattr(source.layer3, "_exact_k64_plan"):
        raise RuntimeError(f"exact-K64 plan missing at {name}.layer3")
    source.layer3._validate_prepared_state()


def _prepare_plan(source: FullyConnectedNet) -> _Plan:
    bindings = tuple(
        ParameterBinding.capture(getattr(source, f"layer{index}").weight, None)
        for index in range(3)
    )
    source_guards = tuple(
        TensorGuard.capture(
            f"hidden radial source weight {index}",
            getattr(source, f"layer{index}").weight,
        )
        for index in range(3)
    )
    with torch.inference_mode(False), torch.no_grad():
        canonical = torch.zeros(
            (3, 64, 64),
            dtype=torch.float32,
            device=source.layer0.weight.device,
        )
        for index, input_width in enumerate((10, 64, 64)):
            layer = getattr(source, f"layer{index}")
            divisor = math.sqrt(input_width * float(layer.var_in))
            canonical[index, :input_width, :].copy_(layer.weight.detach() / divisor)
        hidden_dx_pack = pack_bf16x6_weights(canonical, name="hidden radial weights")
        hidden_forward_pack = hidden_dx_pack.transpose_last_two()
    for index, binding in enumerate(bindings):
        binding.check_source(getattr(source, f"layer{index}").weight, None)

    derived_guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("hidden radial forward leading weights", hidden_forward_pack.leading),
            ("hidden radial forward residual weights", hidden_forward_pack.residuals),
            ("hidden radial dX leading weights", hidden_dx_pack.leading),
            ("hidden radial dX residual weights", hidden_dx_pack.residuals),
        )
    )
    binding_metadata: list[int] = []
    binding_offsets = [0]
    for binding in bindings:
        binding_metadata.extend(binding.weight_binding_metadata)
        binding_offsets.append(len(binding_metadata))
    return _Plan(
        hidden_forward=(
            hidden_forward_pack.leading,
            hidden_forward_pack.small,
            hidden_forward_pack.tiny,
        ),
        hidden_dx=(hidden_dx_pack.leading, hidden_dx_pack.small, hidden_dx_pack.tiny),
        final_plan=source.layer3._exact_k64_plan,
        bindings=bindings,  # type: ignore[arg-type]
        binding_metadata=tuple(binding_metadata),
        binding_offsets=tuple(binding_offsets),
        source_guards=source_guards,
        derived_guards=derived_guards,
        hidden_semantics=tuple(
            (
                type(layer),
                layer.act,
                layer.h_in,
                layer.h_out,
                layer.var_in,
                layer.var_out,
            )
            for layer in (source.layer0, source.layer1, source.layer2)
        ),
    )


def _validate_prerequisites(model: nn.Module) -> str:
    from nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64.adapter import (
        validate_exact_k64_radial_projection,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.features import (
        validate_fastf32_reciprocal_features,
    )
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if getattr(model, "inference_mode", None) != "fastf32" or model.training:
        raise RuntimeError("requires a frozen captured optimized model")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("the hidden radial chain requires a float32 MACE model")
    if model.device.type != "cuda":
        raise ValueError("the hidden radial chain requires a CUDA model")
    if torch.cuda.get_device_capability(model.device) != (8, 0):
        raise RuntimeError("the hidden radial chain requires exact SM80")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("the hidden radial chain requires frozen model parameters")
    if getattr(model, "_fastf32_full_radial_install_info", None) is not None:
        raise RuntimeError("the full radial chain is already installed")
    exact_info = validate_exact_k64_radial_projection(model)
    validate_fastf32_reciprocal_features(model)
    return exact_info.backend


def _state_identity(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor], tuple[str, ...]]:
    return dict(model.named_parameters()), dict(model.named_buffers()), tuple(model.state_dict())


def install_fastf32_hidden_radial_chain(model: nn.Module) -> HiddenRadialChainInstallInfo:
    """Replace both prepared SM80 radial MLPs with the two-launch path."""
    exact_backend = _validate_prerequisites(model)
    if getattr(model, _INSTALL_ATTRIBUTE, None) is not None:
        raise RuntimeError("the FastF32 hidden radial chain is already installed")

    staged = []
    for name, output_width in _TARGETS:
        source = model.get_submodule(name)
        if not isinstance(source, _PairRowsFullyConnectedNet):
            raise TypeError(f"unexpected radial module at {name}: {type(source).__name__}")
        _validate_source(name, source, output_width)
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        wrapper = _HiddenRadialMLP.from_source(source, _prepare_plan(source))
        staged.append((parent, attribute, source, wrapper))

    info = HiddenRadialChainInstallInfo(
        backend=BACKEND,
        hidden_forward_backend=FORWARD_BACKEND,
        hidden_backward_backend=BACKWARD_BACKEND,
        exact_k64_backend=exact_backend,
        module_names=tuple(name for name, _width in _TARGETS),
        output_widths=tuple(width for _name, width in _TARGETS),
    )
    parameters_before, buffers_before, state_keys_before = _state_identity(model)
    modules_before = dict(model.named_modules())
    committed = []
    try:
        for parent, attribute, source, wrapper in staged:
            if getattr(parent, attribute) is not source:
                raise RuntimeError("radial ownership changed while staging")
            setattr(parent, attribute, wrapper)
            committed.append((parent, attribute, source))

        parameters_after, buffers_after, state_keys_after = _state_identity(model)
        if parameters_after.keys() != parameters_before.keys() or any(
            parameters_after[name] is not value for name, value in parameters_before.items()
        ):
            raise RuntimeError("hidden radial installation changed parameter identities")
        if buffers_after.keys() != buffers_before.keys() or any(
            buffers_after[name] is not value for name, value in buffers_before.items()
        ):
            raise RuntimeError("hidden radial installation changed buffer identities")
        if state_keys_after != state_keys_before:
            raise RuntimeError("hidden radial installation changed state-dict keys")
        modules_after = dict(model.named_modules())
        if modules_after.keys() != modules_before.keys():
            raise RuntimeError("hidden radial installation changed the module tree")
        replacements = {
            name: item[3] for (name, _width), item in zip(_TARGETS, staged, strict=True)
        }
        for name, module in modules_before.items():
            expected = replacements.get(name, module)
            if modules_after[name] is not expected:
                raise RuntimeError(f"hidden radial unexpectedly replaced module {name}")
        object.__setattr__(model, _INSTALL_ATTRIBUTE, info)
        if validate_fastf32_hidden_radial_chain(model) is not info:
            raise RuntimeError("hidden radial validation returned another install record")
    except BaseException:
        for parent, attribute, source in reversed(committed):
            setattr(parent, attribute, source)
        if hasattr(model, _INSTALL_ATTRIBUTE):
            object.__delattr__(model, _INSTALL_ATTRIBUTE)
        raise
    return info


def validate_fastf32_hidden_radial_chain(model: nn.Module) -> HiddenRadialChainInstallInfo:
    """Validate the two-launch installation and all immutable plans."""
    exact_backend = _validate_prerequisites(model)
    info = getattr(model, _INSTALL_ATTRIBUTE, None)
    if not isinstance(info, HiddenRadialChainInstallInfo):
        raise RuntimeError("the FastF32 hidden radial chain is not completely installed")
    if (
        info.backend != BACKEND
        or info.hidden_forward_backend != FORWARD_BACKEND
        or info.hidden_backward_backend != BACKWARD_BACKEND
        or info.exact_k64_backend != exact_backend
        or info.module_names != tuple(name for name, _width in _TARGETS)
        or info.output_widths != tuple(width for _name, width in _TARGETS)
        or info.forward_launches_per_mlp != 2
        or info.backward_launches_per_mlp != 2
    ):
        raise RuntimeError("the hidden radial install record is inconsistent")
    for name, output_width in _TARGETS:
        module = model.get_submodule(name)
        if not isinstance(module, _HiddenRadialMLP):
            raise RuntimeError(f"the hidden radial wrapper is missing at {name}")
        if module.hs != [10, 64, 64, 64, output_width]:
            raise RuntimeError(f"the hidden radial widths changed at {name}")
        module._validate_prepared_state()
        if not getattr(module, "_fastf32_direct_pair_features", False):
            raise RuntimeError(f"the direct-pair mode changed at {name}")
    return info


__all__ = (
    "HiddenRadialChainInstallInfo",
    "install_fastf32_hidden_radial_chain",
    "validate_fastf32_hidden_radial_chain",
)
