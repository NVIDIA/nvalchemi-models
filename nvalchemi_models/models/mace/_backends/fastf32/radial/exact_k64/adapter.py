# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install descriptor-qualified exact-K64 BF16x6 radial projections."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    is_compiler_visible_tracing,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    validate_fastf32_reciprocal_radial,
)
from nvalchemi_models.models.mace._kernels.radial.exact_k64 import (
    BACKEND_SM80,
    BACKEND_SM90,
    INPUT_WIDTH,
    SUPPORTED_OUTPUT_WIDTHS,
    ExactK64RuntimeInfo,
    PreparedExactK64Projection,
    prepare_exact_k64_projection,
)
from nvalchemi_models.nn._o3.nonlinear import _Layer

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec

_INSTALL_INFO_ATTRIBUTE = "_fastf32_exact_k64_radial_install_info"
_MISSING = object()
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


class _UnsupportedExactK64Configuration(RuntimeError):
    """Expected source-layer mismatch that leaves base FastF32 usable."""


@dataclass(frozen=True, slots=True)
class ExactK64MACEInstallInfo:
    """Record every descriptor-selected slot replaced by exact-K64."""

    backend: str
    mace_spec: MACESpec
    module_names: tuple[str, ...]
    output_widths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ExactK64MACEModuleRuntimeInfo:
    """Runtime snapshot for one named radial output projection."""

    name: str
    runtime: ExactK64RuntimeInfo


@dataclass(frozen=True, slots=True)
class ExactK64MACERuntimeInfo:
    """Runtime snapshots for one complete descriptor-selected installation."""

    backend: str
    modules: tuple[ExactK64MACEModuleRuntimeInfo, ...]


@dataclass(frozen=True, slots=True)
class _Target:
    name: str
    output_width: int
    parent: nn.Module
    attribute: str
    source: _Layer


@dataclass(frozen=True, slots=True)
class _StagedTarget:
    target: _Target
    replacement: _ExactK64RadialProjection


def _validate_plain_layer(name: str, source: _Layer, output_width: int) -> float:
    """Validate the exact final radial-layer semantics and return its divisor."""
    if output_width not in SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(SUPPORTED_OUTPUT_WIDTHS))
        raise _UnsupportedExactK64Configuration(
            f"{name} output width must be one of: {choices}; got {output_width}"
        )
    if type(source) is not _Layer:
        raise _UnsupportedExactK64Configuration(f"{name} must be exactly the native radial _Layer")
    if source.training:
        raise _UnsupportedExactK64Configuration(f"{name} must be in evaluation mode")
    if "forward" in source.__dict__:
        raise _UnsupportedExactK64Configuration(f"{name} must not have a monkey-patched forward")
    if source._modules or source._buffers or set(source._parameters) != {"weight"}:
        raise _UnsupportedExactK64Configuration(f"{name} has an unexpected registered-state layout")
    if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedExactK64Configuration(f"{name} must not have module or state-dict hooks")
    if source.h_in != INPUT_WIDTH or source.h_out != output_width:
        raise _UnsupportedExactK64Configuration(
            f"{name} must have widths {INPUT_WIDTH}->{output_width}"
        )
    if source.act is not None:
        raise _UnsupportedExactK64Configuration(
            f"{name} must be the activation-free final radial layer"
        )
    if not isinstance(source.var_in, Real) or not isinstance(source.var_out, Real):
        raise _UnsupportedExactK64Configuration(f"{name} variance metadata must be real numbers")
    var_in, var_out = float(source.var_in), float(source.var_out)
    if not math.isfinite(var_in) or not math.isfinite(var_out) or var_in <= 0 or var_out <= 0:
        raise _UnsupportedExactK64Configuration(
            f"{name} variance metadata must be finite and positive"
        )
    if not isinstance(source.weight, nn.Parameter):
        raise _UnsupportedExactK64Configuration(f"{name}.weight must be an nn.Parameter")
    if source.weight.requires_grad:
        raise _UnsupportedExactK64Configuration(f"{name}.weight must be frozen")
    if source.weight.device.type != "cuda" or source.weight.dtype != torch.float32:
        raise _UnsupportedExactK64Configuration(f"{name}.weight must be a CUDA float32 tensor")
    if tuple(source.weight.shape) != (INPUT_WIDTH, output_width):
        raise _UnsupportedExactK64Configuration(
            f"{name}.weight must have shape [{INPUT_WIDTH}, {output_width}]"
        )
    return math.sqrt(INPUT_WIDTH * var_in / var_out)


class _ExactK64RadialProjection(_Layer):
    """Prepared final radial layer retaining the checkpoint Parameter exactly."""

    _exact_k64_plan: PreparedExactK64Projection
    _exact_k64_binding: ParameterBinding
    _exact_k64_name: str
    _exact_k64_semantics: tuple[object, ...]

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("exact-K64 radial layers are created only during installation")

    @classmethod
    def from_prepared(
        cls,
        name: str,
        source: _Layer,
        plan: PreparedExactK64Projection,
        binding: ParameterBinding,
    ) -> _ExactK64RadialProjection:
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.act = source.act
        converted.h_in = source.h_in
        converted.h_out = source.h_out
        converted.var_in = source.var_in
        converted.var_out = source.var_out
        converted.register_parameter("weight", source.weight)
        object.__setattr__(converted, "_exact_k64_plan", plan)
        object.__setattr__(converted, "_exact_k64_binding", binding)
        object.__setattr__(converted, "_exact_k64_name", name)
        object.__setattr__(
            converted,
            "_exact_k64_semantics",
            (source.act, source.h_in, source.h_out, source.var_in, source.var_out),
        )
        nn.Module.train(converted, False)
        return converted

    @property
    def backend(self) -> str:
        return self.runtime_info().backend

    def runtime_info(self) -> ExactK64RuntimeInfo:
        self._validate_prepared_state()
        return self._exact_k64_plan.runtime_info()

    def train(self, mode: bool = True) -> _ExactK64RadialProjection:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a prepared exact-K64 radial layer cannot enter training mode")
        return super().train(False)

    def _apply(self, fn: Any, recurse: bool = True) -> _ExactK64RadialProjection:
        del fn, recurse
        raise RuntimeError(
            "a prepared exact-K64 radial layer cannot be moved or converted; "
            "reload and reinstall the backend"
        )

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("an exact-K64 radial layer must remain in evaluation mode")
        if (
            self.act,
            self.h_in,
            self.h_out,
            self.var_in,
            self.var_out,
        ) != self._exact_k64_semantics:
            raise RuntimeError(
                f"{self._exact_k64_name} semantics changed after exact-K64 preparation"
            )
        if not is_compiler_visible_tracing():
            self._exact_k64_binding.check_tensors(
                self.weight,
                None,
                adapter_name=f"exact-K64 radial layer {self._exact_k64_name}",
                rebuild="reload and reinstall the backend",
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compiling = is_compiler_visible_tracing()
        if not compiling:
            validate_cuda_autocast_disabled()
        self._validate_prepared_state()
        if not isinstance(x, torch.Tensor):
            raise TypeError("exact-K64 radial input must be a torch.Tensor")
        if x.ndim == 0 or x.shape[-1] != self.h_in:
            raise ValueError(f"exact-K64 radial input final dimension must equal {self.h_in}")
        if x.dtype != torch.float32:
            raise TypeError("exact-K64 radial input must have dtype torch.float32")
        if x.device != self.weight.device or x.device.type != "cuda":
            raise ValueError("exact-K64 radial input must be on the model CUDA device")
        leading_shape = x.shape[:-1]
        source = x.reshape(-1, self.h_in).contiguous()
        if not compiling and source.shape[0] <= 0:
            raise ValueError("exact-K64 radial input must contain at least one row")
        if compiling:
            output = self._exact_k64_plan._call_from_module(
                source,
                weight=self.weight,
                weight_binding_metadata=self._exact_k64_binding.weight_binding_metadata,
            )
        else:
            output = self._exact_k64_plan(source)
        return output.reshape(*leading_shape, self.h_out)


def _collect_targets(
    model: MACEModel,
    mace_spec: MACESpec,
) -> tuple[_Target, ...]:
    names = mace_spec.radial_projection_module_names
    output_widths = mace_spec.radial_output_widths
    if not names or len(names) != len(output_widths) or len(names) != mace_spec.num_interactions:
        raise _UnsupportedExactK64Configuration(
            "MACESpec exact-K64 target extents are inconsistent"
        )
    named = dict(model.named_modules())
    targets: list[_Target] = []
    for name, output_width in zip(names, output_widths, strict=True):
        source = named.get(name)
        if type(source) is not _Layer:
            actual = "missing" if source is None else type(source).__name__
            raise RuntimeError(f"expected native final radial _Layer at {name}; got {actual}")
        _validate_plain_layer(name, source, output_width)
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if getattr(parent, attribute) is not source:
            raise RuntimeError(f"MACE radial module ownership changed at {name}")
        targets.append(_Target(name, output_width, parent, attribute, source))
    return tuple(targets)


def _stage_target(target: _Target) -> _StagedTarget:
    divisor = _validate_plain_layer(target.name, target.source, target.output_width)
    binding = ParameterBinding.capture(target.source.weight, None)
    with torch.inference_mode(False), torch.no_grad():
        effective_weight = (target.source.weight.detach() / divisor).contiguous()
    plan = prepare_exact_k64_projection(
        effective_weight,
        guard_sources=(target.source.weight,),
    )
    binding.check_source(target.source.weight, None)
    return _StagedTarget(
        target=target,
        replacement=_ExactK64RadialProjection.from_prepared(
            target.name,
            target.source,
            plan,
            binding,
        ),
    )


def _state_identity(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor], tuple[str, ...]]:
    return dict(model.named_parameters()), dict(model.named_buffers()), tuple(model.state_dict())


def _commit_staged(
    model: MACEModel,
    staged: tuple[_StagedTarget, ...],
    install_info: ExactK64MACEInstallInfo,
) -> ExactK64MACEInstallInfo:
    parameters_before, buffers_before, state_keys_before = _state_identity(model)
    modules_before = dict(model.named_modules())
    info_before = getattr(model, _INSTALL_INFO_ATTRIBUTE, _MISSING)
    mode_before = getattr(model, "inference_mode", _MISSING)
    mace_spec_before = getattr(model, "_fastf32_mace_spec", _MISSING)
    prerequisite_before = getattr(
        model,
        "_fastf32_reciprocal_radial_install_info",
        _MISSING,
    )
    committed: list[_StagedTarget] = []
    try:
        for item in staged:
            if getattr(item.target.parent, item.target.attribute) is not item.target.source:
                raise RuntimeError(f"MACE radial module changed while staging {item.target.name}")
            setattr(item.target.parent, item.target.attribute, item.replacement)
            committed.append(item)

        parameters_after, buffers_after, state_keys_after = _state_identity(model)
        if parameters_after.keys() != parameters_before.keys() or any(
            parameters_after[name] is not value for name, value in parameters_before.items()
        ):
            raise RuntimeError("exact-K64 installation changed parameter identities")
        if buffers_after.keys() != buffers_before.keys() or any(
            buffers_after[name] is not value for name, value in buffers_before.items()
        ):
            raise RuntimeError("exact-K64 installation changed buffer identities")
        if state_keys_after != state_keys_before:
            raise RuntimeError("exact-K64 installation changed state-dict keys")
        modules_after = dict(model.named_modules())
        if modules_after.keys() != modules_before.keys():
            raise RuntimeError("exact-K64 installation changed the MACE module tree")
        replacements = {item.target.name: item.replacement for item in staged}
        for name, module in modules_before.items():
            expected = replacements.get(name, module)
            if modules_after[name] is not expected:
                raise RuntimeError(f"exact-K64 unexpectedly replaced MACE module {name}")
        if getattr(model, "inference_mode", _MISSING) != mode_before:
            raise RuntimeError("exact-K64 installation changed the public MACE inference mode")
        if getattr(model, "_fastf32_mace_spec", _MISSING) is not mace_spec_before:
            raise RuntimeError("exact-K64 installation changed the installed MACESpec")
        prerequisite_after = getattr(
            model,
            "_fastf32_reciprocal_radial_install_info",
            _MISSING,
        )
        if prerequisite_after is not prerequisite_before:
            raise RuntimeError("exact-K64 installation changed reciprocal radial state")
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, install_info)
        validated = validate_exact_k64_radial_projection(
            model,
            mace_spec=install_info.mace_spec,
        )
        if validated is not install_info:
            raise RuntimeError("exact-K64 validation returned another install record")
        return validated
    except BaseException:
        for item in reversed(committed):
            setattr(item.target.parent, item.target.attribute, item.target.source)
        if info_before is _MISSING:
            if hasattr(model, _INSTALL_INFO_ATTRIBUTE):
                object.__delattr__(model, _INSTALL_INFO_ATTRIBUTE)
        else:
            object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info_before)
        raise


def _validate_prerequisites(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> MACESpec:
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if model.training:
        raise RuntimeError("exact-K64 radial projection requires an evaluation model")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("exact-K64 radial projection requires a float32 MACE model")
    if model.device.type != "cuda":
        raise ValueError("exact-K64 radial projection requires a CUDA MACE model")
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("exact-K64 radial projection requires installed optimized MACE packs")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("exact-K64 radial projection requires frozen model parameters")
    reciprocal_info = validate_fastf32_reciprocal_radial(model, mace_spec=mace_spec)
    resolved_spec = reciprocal_info.mace_spec
    if mace_spec is not None and resolved_spec is not mace_spec:
        raise RuntimeError("exact-K64 radial projection received a stale MACESpec")
    return resolved_spec


def install_exact_k64_radial_projection(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> ExactK64MACEInstallInfo:
    """Install all descriptor-selected projections on an existing FastF32 model."""
    resolved_spec = _validate_prerequisites(model, mace_spec=mace_spec)
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("exact-K64 radial projection is already installed")
    targets = _collect_targets(model, resolved_spec)
    staged = tuple(_stage_target(target) for target in targets)
    backends = {item.replacement.backend for item in staged}
    if len(backends) != 1 or not backends.issubset({BACKEND_SM80, BACKEND_SM90}):
        raise RuntimeError("exact-K64 radial plans returned inconsistent backends")
    backend = next(iter(backends))
    info = ExactK64MACEInstallInfo(
        backend=backend,
        mace_spec=resolved_spec,
        module_names=tuple(target.name for target in targets),
        output_widths=tuple(target.output_width for target in targets),
    )
    return _commit_staged(model, staged, info)


def validate_exact_k64_radial_projection(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> ExactK64MACEInstallInfo:
    """Validate X6 prerequisites and every recorded replacement slot."""
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, ExactK64MACEInstallInfo):
        raise RuntimeError("exact-K64 radial projection is not completely installed")
    resolved_spec = _validate_prerequisites(model, mace_spec=mace_spec)
    if info.mace_spec is not resolved_spec:
        raise RuntimeError("exact-K64 radial install record belongs to another MACESpec")
    expected_names = resolved_spec.radial_projection_module_names
    expected_widths = resolved_spec.radial_output_widths
    if (
        info.backend not in {BACKEND_SM80, BACKEND_SM90}
        or info.module_names != expected_names
        or info.output_widths != expected_widths
    ):
        raise RuntimeError("exact-K64 radial install record is inconsistent")
    backends: set[str] = set()
    for name, output_width in zip(expected_names, expected_widths, strict=True):
        module = model.get_submodule(name)
        if not isinstance(module, _ExactK64RadialProjection):
            raise RuntimeError(f"exact-K64 radial replacement is missing at {name}")
        if module.h_in != INPUT_WIDTH or module.h_out != output_width:
            raise RuntimeError(f"exact-K64 radial widths changed at {name}")
        runtime = module.runtime_info()
        if runtime.input_width != INPUT_WIDTH or runtime.output_width != output_width:
            raise RuntimeError(f"exact-K64 radial plan shape changed at {name}")
        backends.add(runtime.backend)
    if backends != {info.backend}:
        raise RuntimeError("exact-K64 radial modules report inconsistent backends")
    return info


def exact_k64_radial_runtime_info(model: MACEModel) -> ExactK64MACERuntimeInfo:
    """Return runtime snapshots after validating descriptor-selected state."""
    info = validate_exact_k64_radial_projection(model)
    modules: list[ExactK64MACEModuleRuntimeInfo] = []
    backends: set[str] = set()
    for name, output_width in zip(info.module_names, info.output_widths, strict=True):
        module = model.get_submodule(name)
        if not isinstance(module, _ExactK64RadialProjection):
            raise RuntimeError(f"exact-K64 radial replacement is missing at {name}")
        runtime = module.runtime_info()
        if runtime.input_width != INPUT_WIDTH or runtime.output_width != output_width:
            raise RuntimeError(f"exact-K64 radial runtime shape changed at {name}")
        modules.append(ExactK64MACEModuleRuntimeInfo(name=name, runtime=runtime))
        backends.add(runtime.backend)
    if backends != {info.backend}:
        raise RuntimeError("exact-K64 radial runtime no longer matches its install record")
    return ExactK64MACERuntimeInfo(backend=info.backend, modules=tuple(modules))


__all__ = (
    "ExactK64MACEInstallInfo",
    "ExactK64MACEModuleRuntimeInfo",
    "ExactK64MACERuntimeInfo",
    "exact_k64_radial_runtime_info",
    "install_exact_k64_radial_projection",
    "validate_exact_k64_radial_projection",
)
