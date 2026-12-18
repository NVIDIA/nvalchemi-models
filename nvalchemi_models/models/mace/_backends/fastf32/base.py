# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE adapter for the shared FastF32 grouped-linear kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.linear import (
    GroupedLinearPath,
    GroupedLinearRuntimeInfo,
    PreparedGroupedLinear,
    prepare_grouped_linear,
)
from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    is_compiler_visible_tracing,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.nn._o3.linear import EquivariantLinear

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec

_SUPPORTED_PATH_WIDTHS = frozenset({96, 128})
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
_MISSING = object()


@dataclass(frozen=True, slots=True)
class FastF32MACEInstallInfo:
    """Structural record for one completely installed MACE backend."""

    backend: str
    mace_spec: MACESpec
    module_names: tuple[str, ...]
    module_roles: tuple[str, ...]
    indexed_backend: str | None = None
    indexed_module_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FastF32MACEModuleRuntimeInfo:
    """Runtime counters for one named MACE equivariant linear."""

    name: str
    role: str
    runtime: GroupedLinearRuntimeInfo


@dataclass(frozen=True, slots=True)
class FastF32MACERuntimeInfo:
    """Auditable runtime snapshot for every installed MACE linear."""

    backend: str
    modules: tuple[FastF32MACEModuleRuntimeInfo, ...]
    indexed_backend: str | None = None
    indexed_module_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Target:
    """One unmodified model slot selected for staged replacement."""

    name: str
    role: str
    parent: nn.Module
    attribute: str
    source: EquivariantLinear


@dataclass(frozen=True, slots=True)
class _StagedTarget:
    """One fully prepared replacement that is not yet attached to the model."""

    target: _Target
    replacement: _FastF32EquivariantLinear


def _validate_model(model: MACEModel, mace_spec: MACESpec) -> None:
    """Reject model lifecycles and topologies outside the initial backend."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a MACE torch.nn.Module")
    if model.training:
        raise RuntimeError("MACE FastF32 requires a model in evaluation mode")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("MACE FastF32 requires a float32 model")
    if mace_spec.model_dtype != "float32":
        raise TypeError("MACE FastF32 requires a float32 MACESpec")
    if model.device.type != "cuda":
        raise ValueError("MACE FastF32 requires a CUDA model")
    if mace_spec.cueq_layout != "ir_mul":
        raise ValueError("MACE FastF32 requires the ir_mul layout")
    if mace_spec.num_interactions != 2:
        raise ValueError("MACE FastF32 currently supports exactly two interaction/product stages")
    if not mace_spec.shared_linear_module_names:
        raise ValueError("MACE FastF32 requires at least one shared linear")
    if len(mace_spec.shared_linear_module_names) != len(mace_spec.shared_linear_roles):
        raise ValueError("the MACE spec has inconsistent shared-linear metadata")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MACE FastF32 requires frozen model parameters")


def _collect_targets(model: MACEModel, mace_spec: MACESpec) -> tuple[_Target, ...]:
    """Find the spec-declared shared-weight linears without changing the model."""
    named = dict(model.named_modules())
    targets: list[_Target] = []
    for name, role in zip(
        mace_spec.shared_linear_module_names,
        mace_spec.shared_linear_roles,
        strict=True,
    ):
        source = named.get(name)
        if type(source) is not EquivariantLinear:
            actual = "missing" if source is None else type(source).__name__
            raise RuntimeError(
                f"MACE FastF32 expected native EquivariantLinear at {name}; got {actual}"
            )
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if getattr(parent, attribute) is not source:
            raise RuntimeError(f"MACE FastF32 module ownership changed at {name}")
        targets.append(
            _Target(
                name=name,
                role=role,
                parent=parent,
                attribute=attribute,
                source=source,
            )
        )
    return tuple(targets)


def _validate_plain_equivariant_linear(name: str, linear: EquivariantLinear) -> None:
    """Ensure replacing ``linear`` cannot discard custom module semantics."""
    if linear.training:
        raise RuntimeError(f"{name} must be in evaluation mode")
    if "forward" in linear.__dict__:
        raise ValueError(f"{name} must not have a monkey-patched forward")
    if linear._modules:
        raise ValueError(f"{name} must not have child modules")
    if set(linear._parameters) != {"weight"}:
        raise ValueError(f"{name} must register only its native weight parameter")
    if set(linear._buffers) != {"bias", "output_mask"}:
        raise ValueError(f"{name} has an unexpected native buffer set")
    if any(getattr(linear, registry, None) for registry in _HOOK_REGISTRIES):
        raise ValueError(f"{name} must not have module or state-dict hooks")
    if linear.layout != "ir_mul":
        raise ValueError(f"{name} must use the ir_mul layout")
    if not isinstance(linear.weight, nn.Parameter):
        raise TypeError(f"{name}.weight must be an nn.Parameter")
    if linear.weight.requires_grad:
        raise RuntimeError(f"{name}.weight must be frozen")
    if linear.weight.device.type != "cuda" or linear.weight.dtype != torch.float32:
        raise TypeError(f"{name}.weight must be a CUDA float32 tensor")
    if linear.weight.ndim != 1 or linear.weight.numel() != linear.weight_numel:
        raise ValueError(f"{name}.weight does not match its native flat path layout")
    if linear.bias_numel != 0 or linear.bias.numel() != 0:
        raise ValueError(f"{name} contains bias paths, which MACE FastF32 does not support")


def _paths_from_equivariant_linear(
    name: str,
    linear: EquivariantLinear,
) -> tuple[tuple[torch.Tensor, ...], tuple[GroupedLinearPath, ...]]:
    """Translate native instruction order into one shared-width path plan."""
    _validate_plain_equivariant_linear(name, linear)
    input_slices = linear.irreps_in.slices()
    output_slices = linear.irreps_out.slices()
    flat_weight = linear.weight.reshape(-1)
    weight_offset = 0
    weights: list[torch.Tensor] = []
    paths: list[GroupedLinearPath] = []
    path_width: int | None = None

    for instruction_index, instruction in enumerate(linear.instructions):
        if instruction.i_in == -1:
            raise ValueError(f"{name} instruction {instruction_index} is an unsupported bias path")
        if (
            len(instruction.path_shape) != 2
            or instruction.path_shape[0] != instruction.path_shape[1]
        ):
            raise ValueError(
                f"{name} instruction {instruction_index} must own one square weight block"
            )
        instruction_width = instruction.path_shape[0]
        if instruction_width not in _SUPPORTED_PATH_WIDTHS:
            raise ValueError(
                f"{name} instruction {instruction_index} has unsupported path width "
                f"{instruction_width}; expected 96 or 128"
            )
        if path_width is None:
            path_width = instruction_width
        elif instruction_width != path_width:
            raise ValueError(f"{name} mixes grouped path widths in one linear")
        if not (0 <= instruction.i_in < len(linear.irreps_in)):
            raise ValueError(f"{name} instruction {instruction_index} has an invalid input group")
        if not (0 <= instruction.i_out < len(linear.irreps_out)):
            raise ValueError(f"{name} instruction {instruction_index} has an invalid output group")

        mul_in, ir_in = linear.irreps_in.items[instruction.i_in]
        mul_out, ir_out = linear.irreps_out.items[instruction.i_out]
        if mul_in != path_width or mul_out != path_width or ir_in != ir_out:
            raise ValueError(
                f"{name} instruction {instruction_index} is not a "
                f"{path_width}-channel equal-irrep path"
            )
        input_offset = input_slices[instruction.i_in].start
        output_offset = output_slices[instruction.i_out].start
        if input_offset is None or output_offset is None:
            raise ValueError(f"{name} instruction {instruction_index} has an open-ended slice")
        if input_offset % path_width or output_offset % path_width:
            raise ValueError(f"{name} instruction {instruction_index} has an unaligned path offset")

        path_numel = math.prod(instruction.path_shape)
        weights.append(
            flat_weight.narrow(0, weight_offset, path_numel).reshape(
                path_width,
                path_width,
            )
        )
        paths.append(
            GroupedLinearPath(
                input_offset=input_offset,
                output_offset=output_offset,
                repeat_count=ir_in.dim,
                coefficient=instruction.path_weight,
                path_width=path_width,
            )
        )
        weight_offset += path_numel

    if not paths:
        raise ValueError(f"{name} contains no weighted paths")
    if path_width is None:
        raise AssertionError
    if weight_offset != linear.weight_numel or weight_offset != linear.weight.numel():
        raise ValueError(f"{name} instruction order does not consume its complete flat weight")
    if linear.irreps_in.dim % path_width or linear.irreps_out.dim % path_width:
        raise ValueError(f"{name} input and output widths must be multiples of {path_width}")
    return tuple(weights), tuple(paths)


class _FastF32EquivariantLinear(EquivariantLinear):
    """Prepared one-route replacement retaining one native MACE flat weight."""

    _fastf32_plan: PreparedGroupedLinear
    _fastf32_binding: ParameterBinding
    _fastf32_name: str

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reject direct construction; instances are built from staged native modules."""
        del args, kwargs
        raise TypeError("MACE FastF32 linears are created only during backend installation")

    @classmethod
    def from_prepared(
        cls,
        name: str,
        source: EquivariantLinear,
        plan: PreparedGroupedLinear,
        binding: ParameterBinding,
    ) -> _FastF32EquivariantLinear:
        """Create a detached replacement without modifying ``source`` or its parent."""
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.layout = source.layout
        converted.irreps_in = source.irreps_in
        converted.irreps_out = source.irreps_out
        converted.instructions = source.instructions
        converted.weight_numel = source.weight_numel
        converted.bias_numel = source.bias_numel
        converted.register_parameter("weight", source.weight)
        for buffer_name, buffer in source._buffers.items():
            converted.register_buffer(
                buffer_name,
                buffer,
                persistent=buffer_name not in source._non_persistent_buffers_set,
            )
        object.__setattr__(converted, "_fastf32_plan", plan)
        object.__setattr__(converted, "_fastf32_binding", binding)
        object.__setattr__(converted, "_fastf32_name", name)
        nn.Module.train(converted, False)
        return converted

    @property
    def backend(self) -> str:
        """Return the architecture-specific shared-kernel backend name."""
        self._validate_prepared_state()
        return self._fastf32_plan.backend

    def runtime_info(self) -> GroupedLinearRuntimeInfo:
        """Return this path plan's preparation and launch counters."""
        self._validate_prepared_state()
        return self._fastf32_plan.runtime_info()

    def train(self, mode: bool = True) -> _FastF32EquivariantLinear:
        """Keep the prepared adapter in evaluation mode."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a prepared MACE FastF32 model cannot enter training mode")
        return super().train(False)

    def _apply(self, fn: Any, recurse: bool = True) -> _FastF32EquivariantLinear:
        del fn, recurse
        raise RuntimeError(
            "a prepared MACE FastF32 model cannot be moved or converted; reload the checkpoint"
        )

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("a MACE FastF32 linear must remain in evaluation mode")
        if not is_compiler_visible_tracing():
            self._fastf32_binding.check_tensors(
                self.weight,
                None,
                adapter_name=f"MACE FastF32 linear {self._fastf32_name}",
                rebuild="reload the checkpoint and prepare captured mode='optimized'",
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the prepared grouped operation to the final feature axis."""
        compiling = is_compiler_visible_tracing()
        if not compiling:
            validate_cuda_autocast_disabled()
        self._validate_prepared_state()
        if not isinstance(features, torch.Tensor):
            raise TypeError("MACE FastF32 input must be a torch.Tensor")
        if features.ndim == 0 or features.shape[-1] != self.irreps_in.dim:
            raise ValueError(f"MACE FastF32 input final dimension must equal {self.irreps_in.dim}")
        if features.dtype != torch.float32:
            raise TypeError("MACE FastF32 input must have dtype torch.float32")
        if features.device != self.weight.device or features.device.type != "cuda":
            raise ValueError("MACE FastF32 input must be on the model CUDA device")
        leading_shape = features.shape[:-1]
        source = features.reshape(-1, self.irreps_in.dim).contiguous()
        if compiling:
            output = self._fastf32_plan._call_from_module(
                source,
                weight=self.weight,
                bias=None,
                weight_binding_metadata=self._fastf32_binding.weight_binding_metadata,
                bias_binding_metadata=(),
            )
        else:
            output = self._fastf32_plan(source)
        return output.reshape(*leading_shape, self.irreps_out.dim)


def _stage_target(target: _Target) -> _StagedTarget:
    """Prepare one plan and detached replacement without touching its model slot."""
    weights, paths = _paths_from_equivariant_linear(target.name, target.source)
    binding = ParameterBinding.capture(target.source.weight, None)
    plan = prepare_grouped_linear(
        weights,
        paths,
        input_width=target.source.irreps_in.dim,
        output_width=target.source.irreps_out.dim,
        block_k=32,
        backward_block_k=32,
        forward_cta_cap_per_sm=1,
        backward_cta_cap_per_sm=1,
    )
    binding.check_source(target.source.weight, None)
    replacement = _FastF32EquivariantLinear.from_prepared(
        target.name,
        target.source,
        plan,
        binding,
    )
    return _StagedTarget(target=target, replacement=replacement)


def _module_state_identity(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor]]:
    """Capture names and identities that staged replacement must preserve."""
    return dict(model.named_parameters()), dict(model.named_buffers())


def _supports_indexed_skips(model: MACEModel, mace_spec: MACESpec) -> bool:
    """Enable indexed skips only for an exact device and implemented model geometry."""
    from nvalchemi_models.models.mace._kernels.indexed_skip.dispatch import (
        supports_device,
    )

    if not supports_device(model.device):
        return False
    from nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter import (
        _supports_indexed_skip_install,
    )

    return _supports_indexed_skip_install(model, mace_spec=mace_spec)


def _commit_staged(
    model: MACEModel,
    staged: tuple[_StagedTarget, ...],
    install_info: FastF32MACEInstallInfo,
    indexed_install: Any | None = None,
) -> None:
    """Attach replacements and lifecycle state as one rollback-safe transaction."""
    parameters_before, buffers_before = _module_state_identity(model)
    state_keys_before = tuple(model.state_dict())
    mode_before = getattr(model, "inference_mode", _MISSING)
    info_before = getattr(model, "_fastf32_install_info", _MISSING)
    spec_before = getattr(model, "_fastf32_mace_spec", _MISSING)
    indexed_info_before = getattr(model, "_fastf32_indexed_skip_install_info", _MISSING)
    indexed_token_before = getattr(model, "_fastf32_indexed_skip_install_token", _MISSING)
    indexed_staged = () if indexed_install is None else indexed_install.staged
    committed: list[Any] = []
    try:
        for item in (*staged, *indexed_staged):
            if getattr(item.target.parent, item.target.attribute) is not item.target.source:
                raise RuntimeError(f"MACE module changed while preparing {item.target.name}")
            setattr(item.target.parent, item.target.attribute, item.replacement)
            committed.append(item)

        parameters_after, buffers_after = _module_state_identity(model)
        if parameters_after.keys() != parameters_before.keys() or any(
            parameters_after[name] is not parameter for name, parameter in parameters_before.items()
        ):
            raise RuntimeError("MACE FastF32 installation changed parameter names or identities")
        if buffers_after.keys() != buffers_before.keys() or any(
            buffers_after[name] is not buffer for name, buffer in buffers_before.items()
        ):
            raise RuntimeError("MACE FastF32 installation changed buffer names or identities")
        if tuple(model.state_dict()) != state_keys_before:
            raise RuntimeError("MACE FastF32 installation changed state-dict keys")

        object.__setattr__(model, "_fastf32_install_info", install_info)
        object.__setattr__(model, "_fastf32_mace_spec", install_info.mace_spec)
        if indexed_install is not None:
            object.__setattr__(
                model,
                "_fastf32_indexed_skip_install_info",
                indexed_install.info,
            )
            object.__setattr__(
                model,
                "_fastf32_indexed_skip_install_token",
                indexed_install.token,
            )
        object.__setattr__(model, "inference_mode", "fastf32")
    except BaseException:
        for item in reversed(committed):
            setattr(item.target.parent, item.target.attribute, item.target.source)
        if info_before is _MISSING:
            if hasattr(model, "_fastf32_install_info"):
                object.__delattr__(model, "_fastf32_install_info")
        else:
            object.__setattr__(model, "_fastf32_install_info", info_before)
        if spec_before is _MISSING:
            if hasattr(model, "_fastf32_mace_spec"):
                object.__delattr__(model, "_fastf32_mace_spec")
        else:
            object.__setattr__(model, "_fastf32_mace_spec", spec_before)
        for attribute, previous in (
            ("_fastf32_indexed_skip_install_info", indexed_info_before),
            ("_fastf32_indexed_skip_install_token", indexed_token_before),
        ):
            if previous is _MISSING:
                if hasattr(model, attribute):
                    object.__delattr__(model, attribute)
            else:
                object.__setattr__(model, attribute, previous)
        if mode_before is _MISSING:
            if hasattr(model, "inference_mode"):
                object.__delattr__(model, "inference_mode")
        else:
            object.__setattr__(model, "inference_mode", mode_before)
        raise


def _install_fastf32_from_spec(
    model: MACEModel,
    *,
    mace_spec: MACESpec,
) -> FastF32MACEInstallInfo:
    """Install on a private captured snapshot using its normalized structure.

    The optimized execution owner is the sole production caller. Lifecycle
    admission, freezing, and predictor ownership remain at that boundary.
    """
    from nvalchemi_models.models.mace.spec import MACESpec as _MACESpec

    if not isinstance(mace_spec, _MACESpec):
        raise TypeError("mace_spec must be a MACESpec")
    _validate_model(model, mace_spec)
    targets = _collect_targets(model, mace_spec)
    staged = tuple(_stage_target(target) for target in targets)
    indexed_install = None
    if _supports_indexed_skips(model, mace_spec):
        from nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter import (
            _prepare_indexed_skip_install,
        )

        indexed_install = _prepare_indexed_skip_install(model, mace_spec=mace_spec)
    backends = {item.replacement._fastf32_plan.backend for item in staged}
    if len(backends) != 1:
        raise RuntimeError("MACE FastF32 preparation returned inconsistent architecture backends")
    install_info = FastF32MACEInstallInfo(
        backend=next(iter(backends)),
        mace_spec=mace_spec,
        module_names=tuple(target.name for target in targets),
        module_roles=tuple(target.role for target in targets),
        indexed_backend=None if indexed_install is None else indexed_install.info.backend,
        indexed_module_names=() if indexed_install is None else indexed_install.info.module_names,
    )
    _commit_staged(model, staged, install_info, indexed_install)
    return install_info


def fastf32_runtime_info(model: MACEModel) -> FastF32MACERuntimeInfo:
    """Return named counters after verifying that all six adapters remain installed."""
    install_info = getattr(model, "_fastf32_install_info", None)
    if not isinstance(install_info, FastF32MACEInstallInfo):
        raise RuntimeError("MACE FastF32 is not completely installed")
    if getattr(model, "_fastf32_mace_spec", None) is not install_info.mace_spec:
        raise RuntimeError("installed MACE FastF32 MACESpec identity changed")
    modules: list[FastF32MACEModuleRuntimeInfo] = []
    backend: str | None = None
    named = dict(model.named_modules())
    if len(install_info.module_names) != len(install_info.module_roles):
        raise RuntimeError("installed MACE FastF32 linear metadata is inconsistent")
    for name, role in zip(
        install_info.module_names,
        install_info.module_roles,
        strict=True,
    ):
        linear = named.get(name)
        if not isinstance(linear, _FastF32EquivariantLinear):
            raise RuntimeError(f"{name} is not a prepared MACE FastF32 linear")
        runtime = linear.runtime_info()
        if backend is None:
            backend = runtime.backend
        elif runtime.backend != backend:
            raise RuntimeError("installed MACE FastF32 linears report inconsistent backends")
        modules.append(FastF32MACEModuleRuntimeInfo(name=name, role=role, runtime=runtime))
    if backend is None:
        raise AssertionError
    if backend != install_info.backend:
        raise RuntimeError("installed MACE FastF32 linear backend metadata is inconsistent")
    indexed_module_names: tuple[str, ...] = ()
    if install_info.indexed_backend is not None:
        from nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter import (
            _installed_skip_modules,
        )

        indexed = _installed_skip_modules(model)
        indexed_module_names = tuple(module._fastf32_name for module in indexed)
        if indexed_module_names != install_info.indexed_module_names:
            raise RuntimeError("installed MACE FastF32 indexed module metadata is inconsistent")
        if any(module.backend != install_info.indexed_backend for module in indexed):
            raise RuntimeError("installed MACE FastF32 indexed backends are inconsistent")
    return FastF32MACERuntimeInfo(
        backend=backend,
        modules=tuple(modules),
        indexed_backend=install_info.indexed_backend,
        indexed_module_names=indexed_module_names,
    )


__all__ = (
    "FastF32MACEInstallInfo",
    "FastF32MACEModuleRuntimeInfo",
    "FastF32MACERuntimeInfo",
    "fastf32_runtime_info",
)
