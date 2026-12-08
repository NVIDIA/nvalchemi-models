# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install shared prepared symmetric contractions on compatible FastF32 MACE models."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cuequivariance_torch as cuet
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import (
    TensorGuard,
    is_compiler_visible_tracing,
    parameter_binding_metadata,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.models.mace._kernels.symmetric_contraction import (
    PreparedUniform1DPlan,
    fastf32_uniform_1d,
    prepare_uniform_1d_plan,
    register_uniform_1d_plan,
)
from nvalchemi_models.models.mace._kernels.symmetric_contraction.custom_ops import (
    _plan_for_key,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec

_INSTALL_INFO_ATTRIBUTE = "_fastf32_symmetric_contraction_install_info"
_FORWARD_OP = "nvalchemi_models::mace_fastf32_uniform_1d"
_BACKWARD_OP = "nvalchemi_models::mace_fastf32_uniform_1d_dx"
_BACKEND = "mace_cached_uniform_1d_symmetric_contraction"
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
_SOURCE_ATTRIBUTES = (
    "contraction_degree",
    "irreps_in",
    "irreps_out",
    "etp",
    "weight_shape",
    "num_elements",
    "method",
)
_MISSING = object()


class _UnsupportedSymmetricContractionConfiguration(ValueError):
    """The source is not a compatible frozen cuEq symmetric contraction."""


def _require_api_callable(name: str, function: Any, positional_count: int) -> Callable[..., Any]:
    """Check public callable metadata without invoking the native operation."""
    requirement = "requires a compatible cuequivariance-ops-torch installation"
    if not callable(function):
        raise _UnsupportedSymmetricContractionConfiguration(
            f"cached symmetric contraction {requirement}: {name} must be callable"
        )
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        # Native extension callables may expose no inspectable signature. This
        # optional check cannot establish ABI compatibility for future builds.
        return function
    try:
        signature.bind(*((_MISSING,) * positional_count))
    except TypeError as error:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"cached symmetric contraction {requirement}: {name} must accept "
            f"{positional_count} positional arguments ({error})"
        ) from error
    return function


def _load_uniform_1d_api() -> tuple[Any, Callable[..., Any]]:
    """Load and check private cuEq capabilities only during setup/preflight."""
    modules = []
    for name in ("cuequivariance_ops_torch._ext", "cuequivariance_ops_torch._sm107_guard"):
        try:
            modules.append(importlib.import_module(name))
        except (ImportError, OSError) as error:
            raise _UnsupportedSymmetricContractionConfiguration(
                "cached symmetric contraction requires a compatible "
                f"cuequivariance-ops-torch installation: cannot import {name}: {error}"
            ) from error
    ext, guard_module = modules
    _require_api_callable(
        "cuequivariance_ops_torch._ext.uniform_1d.run",
        getattr(getattr(ext, "uniform_1d", None), "run", None),
        21,
    )
    guard = _require_api_callable(
        "cuequivariance_ops_torch._sm107_guard._require_rubin_build",
        getattr(guard_module, "_require_rubin_build", None),
        1,
    )
    return ext, guard


@dataclass(frozen=True, slots=True)
class FastF32SymmetricContractionInstallInfo:
    """Static record for the shared cached-dispatch symmetric contractions."""

    backend: str
    mace_spec: MACESpec
    module_names: tuple[str, ...]
    forward_ops: tuple[str, ...]
    backward_ops: tuple[str, ...]
    input_widths: tuple[int, ...]
    output_widths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _PreparedTarget:
    """One replacement staged before any model mutation."""

    name: str
    layer: int
    parent: nn.Module
    attribute: str
    source: nn.Module
    replacement: _FastF32SymmetricContraction
    plan: PreparedUniform1DPlan


def _validate_source(name: str, source: Any, layer: int) -> None:
    """Validate the mutation-free outer-module contract used by the adapter."""
    ext, _guard = _load_uniform_1d_api()
    if type(source) is not cuet.SymmetricContraction:
        actual = "missing" if source is None else type(source).__name__
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must be an unmodified cuEq SymmetricContraction; got {actual}"
        )
    if source.training:
        raise _UnsupportedSymmetricContractionConfiguration(f"{name} must be in eval mode")
    if "forward" in source.__dict__:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must not have a monkey-patched forward"
        )
    if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must not have module or state-dict hooks"
        )
    if set(source._parameters) != {"weight"}:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must register only its cuEq weight parameter"
        )
    if set(source._buffers) != {"projection"}:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must register the original-MACE projection buffer"
        )
    if set(source._modules) != {"transpose_in", "transpose_out", "f"}:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} has an unexpected cuEq child-module inventory"
        )
    if source.weight.requires_grad:
        raise _UnsupportedSymmetricContractionConfiguration(f"{name}.weight must be frozen")
    if source.weight.device.type != "cuda" or source.weight.dtype != torch.float32:
        raise _UnsupportedSymmetricContractionConfiguration(f"{name}.weight must be CUDA FP32")
    if source.projection is None:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must use the original-MACE projection"
        )
    if source.projection.device != source.weight.device or source.projection.dtype != torch.float32:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name}.projection must be CUDA FP32 on the model device"
        )
    if source.projection.requires_grad:
        raise _UnsupportedSymmetricContractionConfiguration(f"{name}.projection must be frozen")
    if source.weight.ndim != 3 or source.projection.ndim != 2:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} has unsupported weight or projection ranks"
        )
    if source.weight.shape[1] != source.projection.shape[0]:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} weight and projection dimensions disagree"
        )
    primitive = getattr(getattr(source, "f", None), "m", None)
    if primitive is None or getattr(source.f, "method", None) != "uniform_1d":
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} must use the cuEq uniform_1d primitive"
        )
    if "forward" in source.f.__dict__ or any(
        getattr(source.f, registry, None) for registry in _HOOK_REGISTRIES
    ):
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name}.f must not have a monkey-patched forward or hooks"
        )
    if (
        int(getattr(primitive, "num_inputs", -1)) != 2
        or int(getattr(primitive, "num_outputs", -1)) != 1
    ):
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} has an unsupported uniform_1d input/output contract"
        )
    if layer not in (0, 1):
        raise _UnsupportedSymmetricContractionConfiguration(
            "only product layers 0 and 1 are supported"
        )
    projected_shape = (
        int(source.weight.shape[0]),
        int(source.projection.shape[1]) * int(source.weight.shape[2]),
    )
    projected_placeholder = torch.empty(
        projected_shape,
        dtype=torch.float32,
        device="meta",
    )
    try:
        prepare_uniform_1d_plan(layer, primitive, projected_placeholder, ext)
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as error:
        raise _UnsupportedSymmetricContractionConfiguration(
            f"{name} has an unsupported uniform_1d descriptor: {error}"
        ) from error


class _FastF32SymmetricContraction(cuet.SymmetricContraction):
    """Retain cuEq state while bypassing its repeated generic Python dispatch."""

    _fastf32_layer: int
    _fastf32_plan: PreparedUniform1DPlan
    _fastf32_projected_weight: torch.Tensor
    _fastf32_guards: tuple[TensorGuard, ...]
    _fastf32_weight_binding_metadata: tuple[int, ...]
    _fastf32_projection_binding_metadata: tuple[int, ...]
    _fastf32_projected_binding_metadata: tuple[int, ...]

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("FastF32 symmetric-contraction wrappers are installation-only")

    @classmethod
    def from_prepared(
        cls,
        source: cuet.SymmetricContraction,
        *,
        layer: int,
        plan: PreparedUniform1DPlan,
        projected_weight: torch.Tensor,
    ) -> _FastF32SymmetricContraction:
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        for attribute in _SOURCE_ATTRIBUTES:
            object.__setattr__(converted, attribute, getattr(source, attribute))
        for name, parameter in source._parameters.items():
            converted.register_parameter(name, parameter)
        for name, buffer in source._buffers.items():
            converted.register_buffer(
                name,
                buffer,
                persistent=name not in source._non_persistent_buffers_set,
            )
        for name, module in source._modules.items():
            converted.add_module(name, module)
        object.__setattr__(converted, "_fastf32_layer", layer)
        object.__setattr__(converted, "_fastf32_plan", plan)
        object.__setattr__(converted, "_fastf32_projected_weight", projected_weight)
        object.__setattr__(
            converted,
            "_fastf32_guards",
            (
                TensorGuard.capture(
                    f"products.{layer}.symmetric_contractions.weight",
                    source.weight,
                ),
                TensorGuard.capture(
                    f"products.{layer}.symmetric_contractions.projection",
                    source.projection,
                ),
                TensorGuard.capture(
                    f"products.{layer}.symmetric_contractions.projected_weight",
                    projected_weight,
                ),
            ),
        )
        object.__setattr__(
            converted,
            "_fastf32_weight_binding_metadata",
            parameter_binding_metadata(source.weight),
        )
        object.__setattr__(
            converted,
            "_fastf32_projection_binding_metadata",
            parameter_binding_metadata(source.projection),
        )
        object.__setattr__(
            converted,
            "_fastf32_projected_binding_metadata",
            parameter_binding_metadata(projected_weight),
        )
        nn.Module.train(converted, False)
        return converted

    def train(self, mode: bool = True) -> _FastF32SymmetricContraction:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a FastF32 symmetric contraction cannot enter training mode")
        return super().train(False)

    def requires_grad_(self, requires_grad: bool = True) -> _FastF32SymmetricContraction:
        if not isinstance(requires_grad, bool):
            raise TypeError("requires_grad must be a bool")
        if requires_grad:
            raise RuntimeError("a FastF32 symmetric contraction cannot enable parameter gradients")
        return super().requires_grad_(False)

    def _apply(self, fn: Any, recurse: bool = True) -> _FastF32SymmetricContraction:
        del fn, recurse
        raise RuntimeError(
            "a prepared MACE FastF32 model cannot be moved or converted; reload the checkpoint"
        )

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("a FastF32 symmetric contraction must remain in eval mode")
        for guard in self._fastf32_guards:
            guard.check()
        registered = _plan_for_key(self._fastf32_plan.key)
        if registered.signature != self._fastf32_plan.signature:
            raise RuntimeError("the cached uniform_1d descriptor changed")

    def forward(self, features: torch.Tensor, species_index: torch.Tensor) -> torch.Tensor:
        """Run one dynamic number of atom rows through the cached cuEq path."""
        compiling = is_compiler_visible_tracing()
        if not compiling:
            validate_cuda_autocast_disabled()
            self._validate_prepared_state()
            if not isinstance(features, torch.Tensor) or features.ndim != 2:
                raise TypeError("symmetric-contraction features must be a rank-two tensor")
            if features.shape[1] != self._fastf32_plan.input_width:
                raise ValueError(
                    "symmetric-contraction feature width must equal "
                    f"{self._fastf32_plan.input_width}"
                )
            if features.dtype != torch.float32 or features.device != self.weight.device:
                raise TypeError("symmetric-contraction features must be CUDA FP32")
            if not isinstance(species_index, torch.Tensor) or species_index.ndim != 1:
                raise TypeError("species_index must be a rank-one tensor")
            if species_index.shape[0] != features.shape[0]:
                raise ValueError("species_index must contain one entry per atom row")
            if species_index.dtype != torch.int32 or species_index.device != features.device:
                raise TypeError("species_index must be CUDA int32 on the feature device")

        transposed = self.transpose_in(features)
        guard_tensors = [
            self.weight,
            self.projection,
            self._fastf32_projected_weight,
        ]
        guard_sentinels = [guard.version_sentinel for guard in self._fastf32_guards]
        output = fastf32_uniform_1d(
            self._fastf32_projected_weight,
            transposed,
            species_index,
            self.weight,
            self.projection,
            list(self._fastf32_weight_binding_metadata),
            list(self._fastf32_projection_binding_metadata),
            list(self._fastf32_projected_binding_metadata),
            self._fastf32_plan.key,
            self._fastf32_plan.output_width,
            guard_tensors,
            guard_sentinels,
        )
        return self.transpose_out(output)


def _resolve_mace_spec(
    model: MACEModel,
    mace_spec: MACESpec | None = None,
) -> MACESpec:
    """Return the exact immutable spec installed by the base FastF32 backend."""
    from nvalchemi_models.models.mace.spec import MACESpec

    installed = getattr(model, "_fastf32_mace_spec", None)
    resolved = installed if mace_spec is None else mace_spec
    if not isinstance(resolved, MACESpec):
        raise RuntimeError("FastF32 symmetric contractions require an installed MACESpec")
    if installed is not resolved:
        raise RuntimeError("FastF32 symmetric contractions received a stale MACESpec")
    names = resolved.symmetric_contraction_module_names
    if resolved.message_passing is None or not names or len(names) != resolved.num_interactions:
        raise _UnsupportedSymmetricContractionConfiguration(
            "MACESpec symmetric-contraction target extents are inconsistent"
        )
    return resolved


def _validate_model(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> MACESpec:
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if model.training:
        raise RuntimeError("FastF32 symmetric contractions require an evaluation model")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("FastF32 symmetric contractions require a float32 model")
    if model.device.type != "cuda":
        raise ValueError("FastF32 symmetric contractions require a CUDA model")
    if torch.cuda.get_device_capability(model.device) != (9, 0):
        raise RuntimeError("FastF32 symmetric contractions currently require an exact SM90 GPU")
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("FastF32 symmetric contractions require installed optimized MACE packs")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("FastF32 symmetric contractions require frozen parameters")
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("FastF32 symmetric contractions are already installed")
    return _resolve_mace_spec(model, mace_spec)


def _prepare_target(
    model: MACEModel,
    name: str,
    layer: int,
    ext: Any,
    require_rubin_build: Callable[..., Any],
) -> _PreparedTarget:
    source = model.get_submodule(name)
    _validate_source(name, source, layer)
    parent_name, _, attribute = name.rpartition(".")
    parent = model.get_submodule(parent_name)
    if getattr(parent, attribute) is not source:
        raise RuntimeError(f"MACE module ownership changed at {name}")

    require_rubin_build(source.weight.device)
    source_guards = (
        TensorGuard.capture(f"{name}.weight", source.weight),
        TensorGuard.capture(f"{name}.projection", source.projection),
    )
    with torch.inference_mode(False), torch.no_grad():
        projected_weight = torch.einsum(
            "zau,ab->zbu",
            source.weight,
            source.projection,
        ).flatten(1)
        projected_weight = projected_weight.contiguous().detach()
    for guard in source_guards:
        guard.check()
    primitive = source.f.m
    plan = prepare_uniform_1d_plan(layer, primitive, projected_weight, ext)
    replacement = _FastF32SymmetricContraction.from_prepared(
        source,
        layer=layer,
        plan=plan,
        projected_weight=projected_weight,
    )
    return _PreparedTarget(
        name=name,
        layer=layer,
        parent=parent,
        attribute=attribute,
        source=source,
        replacement=replacement,
        plan=plan,
    )


def _same_named_objects(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return actual.keys() == expected.keys() and all(
        actual[name] is value for name, value in expected.items()
    )


def _commit(
    model: MACEModel,
    targets: tuple[_PreparedTarget, ...],
    info: FastF32SymmetricContractionInstallInfo,
) -> None:
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    state_before = dict(model.state_dict(keep_vars=True))
    modules_before = dict(model.named_modules())
    training_before = {name: module.training for name, module in modules_before.items()}
    mode_before = getattr(model, "inference_mode", _MISSING)
    mace_spec_before = getattr(model, "_fastf32_mace_spec", _MISSING)
    info_before = getattr(model, _INSTALL_INFO_ATTRIBUTE, _MISSING)
    committed: list[_PreparedTarget] = []
    try:
        for target in targets:
            register_uniform_1d_plan(target.plan)
        for target in targets:
            if getattr(target.parent, target.attribute) is not target.source:
                raise RuntimeError(f"MACE module changed while staging {target.name}")
            setattr(target.parent, target.attribute, target.replacement)
            committed.append(target)

        if not _same_named_objects(dict(model.named_parameters()), parameters_before):
            raise RuntimeError("symmetric-contraction installation changed parameter identities")
        if not _same_named_objects(dict(model.named_buffers()), buffers_before):
            raise RuntimeError("symmetric-contraction installation changed buffer identities")
        if not _same_named_objects(dict(model.state_dict(keep_vars=True)), state_before):
            raise RuntimeError("symmetric-contraction installation changed checkpoint state")
        modules_after = dict(model.named_modules())
        if modules_after.keys() != modules_before.keys():
            raise RuntimeError("symmetric-contraction installation changed the module tree")
        replacements = {target.name: target.replacement for target in targets}
        for name, module in modules_before.items():
            if modules_after[name] is not replacements.get(name, module):
                raise RuntimeError(
                    f"symmetric-contraction installation unexpectedly replaced {name}"
                )
        if {name: module.training for name, module in modules_after.items()} != training_before:
            raise RuntimeError("symmetric-contraction installation changed training flags")
        if getattr(model, "inference_mode", _MISSING) != mode_before:
            raise RuntimeError("symmetric-contraction installation changed inference mode")
        if getattr(model, "_fastf32_mace_spec", _MISSING) is not mace_spec_before:
            raise RuntimeError("symmetric-contraction installation changed the installed MACESpec")
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
        if validate_fastf32_symmetric_contractions(model) is not info:
            raise RuntimeError("symmetric-contraction validation returned another record")
    except BaseException:
        for target in reversed(committed):
            setattr(target.parent, target.attribute, target.source)
        if info_before is _MISSING:
            if hasattr(model, _INSTALL_INFO_ATTRIBUTE):
                object.__delattr__(model, _INSTALL_INFO_ATTRIBUTE)
        else:
            object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info_before)
        raise


def install_fastf32_symmetric_contractions(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> FastF32SymmetricContractionInstallInfo:
    """Prepare projected weights and install shared cached-dispatch wrappers."""
    resolved_spec = _validate_model(model, mace_spec=mace_spec)
    ext, require_rubin_build = _load_uniform_1d_api()

    names = resolved_spec.symmetric_contraction_module_names
    targets = tuple(
        _prepare_target(model, name, layer, ext, require_rubin_build)
        for layer, name in enumerate(names)
    )
    info = FastF32SymmetricContractionInstallInfo(
        backend=_BACKEND,
        mace_spec=resolved_spec,
        module_names=names,
        forward_ops=(_FORWARD_OP,) * len(names),
        backward_ops=(_BACKWARD_OP,) * len(names),
        input_widths=tuple(target.plan.input_width for target in targets),
        output_widths=tuple(target.plan.output_width for target in targets),
    )
    _commit(model, targets, info)
    return validate_fastf32_symmetric_contractions(model, mace_spec=resolved_spec)


def validate_fastf32_symmetric_contractions(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> FastF32SymmetricContractionInstallInfo:
    """Validate every wrapper and its shared process-level descriptor."""
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, FastF32SymmetricContractionInstallInfo):
        raise RuntimeError("FastF32 symmetric contractions are not completely installed")
    resolved_spec = _resolve_mace_spec(model, mace_spec)
    if info.mace_spec is not resolved_spec:
        raise RuntimeError("symmetric-contraction install record belongs to another MACESpec")
    names = resolved_spec.symmetric_contraction_module_names
    if info.backend != _BACKEND:
        raise RuntimeError("FastF32 symmetric-contraction backend metadata changed")
    if info.module_names != names:
        raise RuntimeError("FastF32 symmetric-contraction module metadata changed")
    if info.forward_ops != (_FORWARD_OP,) * len(names):
        raise RuntimeError("FastF32 symmetric-contraction forward-op metadata changed")
    if info.backward_ops != (_BACKWARD_OP,) * len(names):
        raise RuntimeError("FastF32 symmetric-contraction backward-op metadata changed")
    input_widths: list[int] = []
    output_widths: list[int] = []
    for layer, name in enumerate(names):
        module = model.get_submodule(name)
        if type(module) is not _FastF32SymmetricContraction:
            raise RuntimeError(f"FastF32 symmetric-contraction replacement is missing at {name}")
        if module._fastf32_layer != layer:
            raise RuntimeError(f"symmetric-contraction layer metadata changed at {name}")
        module._validate_prepared_state()
        registered = _plan_for_key(module._fastf32_plan.key)
        if registered.signature != module._fastf32_plan.signature:
            raise RuntimeError(f"symmetric-contraction plan changed at {name}")
        input_widths.append(module._fastf32_plan.input_width)
        output_widths.append(module._fastf32_plan.output_width)
    if info.input_widths != tuple(input_widths):
        raise RuntimeError("FastF32 symmetric-contraction input-width metadata changed")
    if info.output_widths != tuple(output_widths):
        raise RuntimeError("FastF32 symmetric-contraction output-width metadata changed")
    return info


def symmetric_contractions_are_installed(model: nn.Module) -> bool:
    """Return whether all cached-dispatch wrappers are installed."""
    return isinstance(
        getattr(model, _INSTALL_INFO_ATTRIBUTE, None),
        FastF32SymmetricContractionInstallInfo,
    )


__all__ = (
    "FastF32SymmetricContractionInstallInfo",
    "install_fastf32_symmetric_contractions",
    "symmetric_contractions_are_installed",
    "validate_fastf32_symmetric_contractions",
)
