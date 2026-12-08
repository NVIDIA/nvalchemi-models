# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install descriptor-qualified fused BF16x6 MACE radial chains."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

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
from nvalchemi_models.models.mace._kernels.radial.full_chain import (
    full_radial_chain,
)
from nvalchemi_models.models.mace._kernels.radial.full_chain.shapes import (
    SUPPORTED_INPUT_WIDTHS,
    SUPPORTED_OUTPUT_WIDTHS,
)
from nvalchemi_models.nn._o3.nonlinear import (
    _SILU_NORMALIZE2MOM as SILU_NORMALIZE2MOM,
)
from nvalchemi_models.nn._o3.nonlinear import (
    FullyConnectedNet,
    _Layer,
)

_INSTALL_ATTRIBUTE = "_fastf32_full_radial_install_info"

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec


class _UnsupportedFullRadialConfiguration(RuntimeError):
    """Expected source mismatch that leaves the earlier FastF32 stack usable."""


@dataclass(frozen=True, slots=True)
class _Plan:
    input_width: int
    output_width: int
    hidden_forward: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    hidden_dx: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    final_forward: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    final_dx: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    final_plan: PreparedExactK64Projection
    bindings: tuple[
        ParameterBinding,
        ParameterBinding,
        ParameterBinding,
        ParameterBinding,
    ]
    binding_metadata: tuple[int, ...]
    binding_offsets: tuple[int, ...]
    source_guards: tuple[TensorGuard, ...]
    derived_guards: tuple[TensorGuard, ...]
    hidden_semantics: tuple[tuple[object, ...], ...]

    def check_guards(self) -> None:
        """Reject mutated source or packed state before eager dispatch."""
        for guard in (*self.source_guards, *self.derived_guards):
            guard.check()


@dataclass(frozen=True, slots=True)
class FullRadialChainInstallInfo:
    """Record every descriptor-selected radial MLP replaced by the fused chain."""

    backend: str
    mace_spec: MACESpec
    module_names: tuple[str, ...]
    input_widths: tuple[int, ...]
    output_widths: tuple[int, ...]
    direct_pair_features: bool
    topology_inputs: tuple[str, ...] = ()


class _FullRadialMLP(_PairRowsFullyConnectedNet):
    _full_radial_plan: _Plan

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("fused radial wrappers are created only during FastF32 installation")

    @classmethod
    def from_source(cls, source: _PairRowsFullyConnectedNet, plan: _Plan) -> _FullRadialMLP:
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.hs = list(source.hs)
        for index in range(4):
            converted.add_module(f"layer{index}", getattr(source, f"layer{index}"))
        object.__setattr__(converted, "_full_radial_plan", plan)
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
        plan = self._full_radial_plan
        if not compiling:
            validate_cuda_autocast_disabled()
            if edge_features.ndim != 2 or edge_features.shape[1] != plan.input_width:
                raise ValueError(
                    f"full radial input must have shape [directed_rows, {plan.input_width}]"
                )
            if edge_features.shape[0] <= 0:
                raise ValueError("full radial input must contain positive rows")
            if (
                not getattr(self, "_fastf32_direct_pair_features", False)
                and edge_features.shape[0] % 2
            ):
                raise ValueError("full radial input must contain reciprocal directed rows")
        if getattr(self, "_fastf32_direct_pair_features", False):
            source = edge_features
        else:
            source = edge_features[: edge_features.shape[0] // 2]
        bound_weights = [getattr(self, f"layer{index}").weight for index in range(4)]
        guard_tensors, guard_sentinels = custom_op_guard_state(
            plan.source_guards,
            plan.derived_guards,
        )
        output, _derivatives = full_radial_chain(
            source,
            *plan.hidden_forward,
            *plan.hidden_dx,
            *plan.final_forward,
            *plan.final_dx,
            plan.input_width,
            plan.output_width,
            bound_weights,
            list(plan.binding_metadata),
            list(plan.binding_offsets),
            guard_tensors,
            guard_sentinels,
        )
        return output

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("a prepared full radial chain must remain in evaluation mode")
        for index, expected in enumerate(self._full_radial_plan.hidden_semantics):
            layer = getattr(self, f"layer{index}")
            actual = (type(layer), layer.act, layer.h_in, layer.h_out, layer.var_in, layer.var_out)
            if actual != expected:
                raise RuntimeError(f"full radial hidden semantics changed at layer {index}")
        self.layer3._validate_prepared_state()
        if self.layer3._exact_k64_plan is not self._full_radial_plan.final_plan:
            raise RuntimeError("the exact-K64 plan changed after full radial preparation")
        if not is_compiler_visible_tracing():
            for index, binding in enumerate(self._full_radial_plan.bindings):
                binding.check_tensors(
                    getattr(self, f"layer{index}").weight,
                    None,
                    adapter_name=f"FastF32 full radial layer {index}",
                    rebuild="reload the checkpoint and prepare captured mode='optimized'",
                )
            self._full_radial_plan.check_guards()

    def train(self, mode: bool = True) -> _FullRadialMLP:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a prepared full radial chain cannot enter training mode")
        return super().train(False)

    def _apply(self, fn: object, recurse: bool = True) -> _FullRadialMLP:
        del fn, recurse
        raise RuntimeError(
            "a prepared full radial chain cannot be moved or converted; "
            "reload the checkpoint and prepare captured mode='optimized'"
        )


def _validate_hidden_layer_contract(
    name: str,
    source: FullyConnectedNet,
    widths: tuple[int, ...],
) -> None:
    """Validate architecture-neutral hidden-layer math and checkpoint state."""
    if (
        len(widths) != 5
        or widths[0] not in SUPPORTED_INPUT_WIDTHS
        or widths[1:4] != (64, 64, 64)
        or widths[4] not in SUPPORTED_OUTPUT_WIDTHS
    ):
        raise _UnsupportedFullRadialConfiguration(
            f"unsupported full radial widths at {name}: {widths!r}"
        )
    expected_widths = list(widths)
    if source.training or source.hs != expected_widths:
        raise _UnsupportedFullRadialConfiguration(
            f"unexpected radial MLP at {name}: expected {expected_widths}"
        )
    if set(source._modules) != {f"layer{index}" for index in range(4)}:
        raise _UnsupportedFullRadialConfiguration(f"unexpected radial child layout at {name}")
    for index, (input_width, hidden_width) in enumerate(
        zip(expected_widths[:3], expected_widths[1:4], strict=True)
    ):
        layer = getattr(source, f"layer{index}")
        if type(layer) is not _Layer:
            raise _UnsupportedFullRadialConfiguration(
                f"unexpected hidden radial layer type at {name}.layer{index}"
            )
        try:
            activation_closure = inspect.getclosurevars(layer.act)
        except TypeError:
            activation_closure = None
        normalized_silu = (
            activation_closure is not None
            and activation_closure.nonlocals.get("act") is F.silu
            and activation_closure.nonlocals.get("cst") == SILU_NORMALIZE2MOM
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
            raise _UnsupportedFullRadialConfiguration(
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
            raise _UnsupportedFullRadialConfiguration(
                f"unexpected hidden radial state at {name}.layer{index}"
            )


def _validate_native_hidden_mlp(
    name: str,
    source: FullyConnectedNet,
    widths: tuple[int, ...],
) -> None:
    """Validate a native radial MLP during mutation-free preflight."""
    if type(source) is not FullyConnectedNet:
        actual = "missing" if source is None else type(source).__name__
        raise _UnsupportedFullRadialConfiguration(
            f"expected a native FullyConnectedNet at {name}; got {actual}"
        )
    _validate_hidden_layer_contract(name, source, widths)


def _validate_plain_hidden_mlp(
    name: str,
    source: FullyConnectedNet,
    widths: tuple[int, ...],
) -> None:
    """Validate the reciprocal wrapper consumed by full-chain installation."""
    if not isinstance(source, _PairRowsFullyConnectedNet):
        actual = "missing" if source is None else type(source).__name__
        raise _UnsupportedFullRadialConfiguration(
            f"expected a reciprocal-pair radial MLP at {name}; got {actual}"
        )
    _validate_hidden_layer_contract(name, source, widths)


def _validate_source(
    name: str,
    source: FullyConnectedNet,
    widths: tuple[int, ...],
) -> None:
    """Require the prepared direct-pair and exact-K64 radial MLP."""
    _validate_plain_hidden_mlp(name, source, widths)
    if not getattr(source, "_fastf32_direct_pair_features", False):
        raise RuntimeError(f"direct reciprocal-pair features are missing at {name}")
    if not hasattr(source.layer3, "_exact_k64_plan"):
        raise RuntimeError(f"exact-K64 plan missing at {name}.layer3")


def _prepare_plan(source: FullyConnectedNet, widths: tuple[int, ...]) -> _Plan:
    input_width = widths[0]
    output_width = widths[-1]
    canonical = torch.zeros((3, 64, 64), dtype=torch.float32, device=source.layer0.weight.device)
    bindings = tuple(
        ParameterBinding.capture(getattr(source, f"layer{index}").weight, None)
        for index in range(4)
    )
    hidden_source_guards = tuple(
        TensorGuard.capture(
            f"full radial hidden source weight {index}",
            getattr(source, f"layer{index}").weight,
        )
        for index in range(3)
    )
    with torch.inference_mode(False), torch.no_grad():
        for index, layer_input_width in enumerate((input_width, 64, 64)):
            layer = getattr(source, f"layer{index}")
            divisor = math.sqrt(layer_input_width * float(layer.var_in))
            canonical[index, :layer_input_width, :].copy_(layer.weight.detach() / divisor)
        hidden_dx_pack = pack_bf16x6_weights(canonical, name="full radial hidden weights")
        hidden_forward_pack = hidden_dx_pack.transpose_last_two()
    for index, binding in enumerate(bindings):
        binding.check_source(getattr(source, f"layer{index}").weight, None)
    final = source.layer3._exact_k64_plan
    final._check_prepared()
    hidden_derived_guards = tuple(
        TensorGuard.capture(name, tensor)
        for name, tensor in (
            ("full radial hidden forward leading weights", hidden_forward_pack.leading),
            ("full radial hidden forward residual weights", hidden_forward_pack.residuals),
            ("full radial hidden dX leading weights", hidden_dx_pack.leading),
            ("full radial hidden dX residual weights", hidden_dx_pack.residuals),
        )
    )
    binding_metadata: list[int] = []
    binding_offsets = [0]
    for binding in bindings:
        binding_metadata.extend(binding.weight_binding_metadata)
        binding_offsets.append(len(binding_metadata))
    return _Plan(
        input_width=input_width,
        output_width=output_width,
        hidden_forward=(
            hidden_forward_pack.leading,
            hidden_forward_pack.small,
            hidden_forward_pack.tiny,
        ),
        hidden_dx=(hidden_dx_pack.leading, hidden_dx_pack.small, hidden_dx_pack.tiny),
        final_forward=final._planes(final._forward),
        final_dx=final._planes(final._dx),
        final_plan=final,
        bindings=bindings,
        binding_metadata=tuple(binding_metadata),
        binding_offsets=tuple(binding_offsets),
        source_guards=(*hidden_source_guards, *final._source_guards),
        derived_guards=(*hidden_derived_guards, *final._derived_guards),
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


def _validate_prerequisites(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> MACESpec:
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
        raise TypeError("the full radial chain requires a float32 MACE model")
    if model.device.type != "cuda":
        raise ValueError("the full radial chain requires a CUDA model")
    if torch.cuda.get_device_capability(model.device) != (9, 0):
        raise RuntimeError("the full radial chain requires an SM90 GPU")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("the full radial chain requires frozen model parameters")
    exact_info = validate_exact_k64_radial_projection(model, mace_spec=mace_spec)
    validate_fastf32_reciprocal_features(model)
    return exact_info.mace_spec


def _state_identity(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor], tuple[str, ...]]:
    return dict(model.named_parameters()), dict(model.named_buffers()), tuple(model.state_dict())


def install_fastf32_full_radial_chain(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> FullRadialChainInstallInfo:
    """Replace descriptor-selected prepared radial MLPs without changing state."""
    resolved_spec = _validate_prerequisites(model, mace_spec=mace_spec)
    if getattr(model, _INSTALL_ATTRIBUTE, None) is not None:
        raise RuntimeError("the FastF32 full radial chain is already installed")
    names = resolved_spec.radial_mlp_module_names
    radial_widths = resolved_spec.radial_mlp_widths
    if (
        not names
        or len(names) != len(radial_widths)
        or len(names) != resolved_spec.num_interactions
    ):
        raise _UnsupportedFullRadialConfiguration(
            "MACESpec full-radial target extents are inconsistent"
        )
    staged = []
    direct_pair_features: bool | None = None
    for name, widths in zip(names, radial_widths, strict=True):
        source = model.get_submodule(name)
        if not isinstance(source, _PairRowsFullyConnectedNet):
            raise TypeError(f"unexpected radial module at {name}: {type(source).__name__}")
        _validate_source(name, source, widths)
        source_direct = bool(getattr(source, "_fastf32_direct_pair_features", False))
        if direct_pair_features is None:
            direct_pair_features = source_direct
        elif source_direct != direct_pair_features:
            raise RuntimeError("radial MLPs disagree on direct pair-feature mode")
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        wrapper = _FullRadialMLP.from_source(
            source,
            _prepare_plan(source, widths),
        )
        staged.append((parent, attribute, source, wrapper))
    info = FullRadialChainInstallInfo(
        backend="mace_full_radial_chain_bf16x6_sm90",
        mace_spec=resolved_spec,
        module_names=names,
        input_widths=tuple(widths[0] for widths in radial_widths),
        output_widths=tuple(widths[-1] for widths in radial_widths),
        direct_pair_features=bool(direct_pair_features),
    )
    if not info.direct_pair_features:
        raise RuntimeError("the full radial chain requires direct reciprocal-pair features")
    parameters_before, buffers_before, state_keys_before = _state_identity(model)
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
            raise RuntimeError("full radial installation changed parameter identities")
        if buffers_after.keys() != buffers_before.keys() or any(
            buffers_after[name] is not value for name, value in buffers_before.items()
        ):
            raise RuntimeError("full radial installation changed buffer identities")
        if state_keys_after != state_keys_before:
            raise RuntimeError("full radial installation changed state-dict keys")
        object.__setattr__(model, _INSTALL_ATTRIBUTE, info)
        if validate_fastf32_full_radial_chain(model) is not info:
            raise RuntimeError("full radial validation returned another install record")
    except BaseException:
        for parent, attribute, source in reversed(committed):
            setattr(parent, attribute, source)
        if hasattr(model, _INSTALL_ATTRIBUTE):
            object.__delattr__(model, _INSTALL_ATTRIBUTE)
        raise
    return info


def validate_fastf32_full_radial_chain(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> FullRadialChainInstallInfo:
    """Validate installed descriptor-selected wrappers and immutable plans."""
    info = getattr(model, _INSTALL_ATTRIBUTE, None)
    if not isinstance(info, FullRadialChainInstallInfo):
        raise RuntimeError("the FastF32 full radial chain is not completely installed")
    resolved_spec = _validate_prerequisites(model, mace_spec=mace_spec)
    if info.mace_spec is not resolved_spec:
        raise RuntimeError("the full radial install record belongs to another MACESpec")
    if info.backend != "mace_full_radial_chain_bf16x6_sm90":
        raise RuntimeError("the full radial install record has an unexpected backend")
    names = resolved_spec.radial_mlp_module_names
    radial_widths = resolved_spec.radial_mlp_widths
    if info.module_names != names:
        raise RuntimeError("the full radial install record has unexpected module names")
    if info.input_widths != tuple(widths[0] for widths in radial_widths):
        raise RuntimeError("the full radial install record has unexpected input widths")
    if info.output_widths != tuple(widths[-1] for widths in radial_widths):
        raise RuntimeError("the full radial install record has unexpected output widths")
    for name, widths in zip(names, radial_widths, strict=True):
        input_width, output_width = widths[0], widths[-1]
        module = model.get_submodule(name)
        if not isinstance(module, _FullRadialMLP):
            raise RuntimeError(f"the fused radial wrapper is missing at {name}")
        if tuple(module.hs) != widths:
            raise RuntimeError(f"the fused radial widths changed at {name}")
        plan = module._full_radial_plan
        if plan.input_width != input_width or plan.output_width != output_width:
            raise RuntimeError(f"the fused radial plan width changed at {name}")
        module._validate_prepared_state()
        direct = bool(getattr(module, "_fastf32_direct_pair_features", False))
        if direct is not info.direct_pair_features:
            raise RuntimeError(f"the direct-pair mode changed at {name}")
    return info


__all__ = (
    "FullRadialChainInstallInfo",
    "install_fastf32_full_radial_chain",
    "validate_fastf32_full_radial_chain",
)
