# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE lifecycle adapter for FastF32 species-indexed skip linears.

Checkpoint weights are packed once when FastF32 is installed on a model.  A
predictor later binds those immutable packed weights to its own atom ordering.
The bound row schedules therefore belong to the predictor, not to the shared
model, so two predictors may safely use different systems with one model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import (
    ParameterBinding,
    is_compiler_visible_tracing,
    validate_cuda_autocast_disabled,
)
from nvalchemi_models.models.mace._kernels.indexed_skip import (
    BoundPreparedIndexedLinear,
    IndexedBF16x6RuntimeInfo,
    IndexedLinearPath,
    PreparedIndexedLinear,
    prepare_indexed_linear,
)
from nvalchemi_models.nn._o3.linear import EquivariantLinear, SpeciesEquivariantLinear
from nvalchemi_models.nn._species import SpeciesLookup

INDEX_DTYPE = torch.int32

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec

_SUPPORTED_PATH_WIDTHS = frozenset({96, 128})
_INSTALL_INFO_ATTRIBUTE = "_fastf32_indexed_skip_install_info"
# Private attribute-name sentinel, not a credential or authentication token.
_INSTALL_TOKEN_ATTRIBUTE = "_fastf32_indexed_skip_install_token"  # noqa: S105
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


class _UnsupportedIndexedSkipGeometry(ValueError):
    """Expected path geometry that the current indexed kernels do not implement."""


@dataclass(frozen=True, slots=True)
class _IndexedSkipPathDescriptor:
    """Mutation-free translation metadata shared by preflight and preparation."""

    weight_offset: int
    path_numel: int
    input_offset: int
    output_offset: int
    repeat_count: int
    coefficient: float
    path_width: int


@dataclass(frozen=True, slots=True)
class FastF32MACEIndexedSkipInstallInfo:
    """Static packed-weight state installed on one FastF32 MACE model."""

    backend: str
    module_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _AtomicNumbersContract:
    """Immutable atom ordering accepted by one predictor-owned binding."""

    source: torch.Tensor = field(repr=False)
    source_signature: tuple[object, ...] = field(repr=False)
    values: tuple[int, ...]

    @classmethod
    def capture(cls, tensor: torch.Tensor) -> _AtomicNumbersContract:
        return cls(
            source=tensor,
            source_signature=_source_signature(tensor),
            values=_atomic_number_values(tensor),
        )

    def validate(self, tensor: torch.Tensor) -> None:
        """Accept the original unchanged tensor or a fresh value-identical tensor."""
        _validate_atomic_number_tensor(tensor, expected_device=self.source.device)
        if tensor is self.source:
            if _source_signature(tensor) != self.source_signature:
                raise RuntimeError(
                    "atomic_numbers changed after this FastF32 predictor was created; "
                    "create a new predictor for the changed system"
                )
            if self.source_signature[-1] is None and _atomic_number_values(tensor) != self.values:
                raise RuntimeError(
                    "atomic_numbers changed after this FastF32 predictor was created; "
                    "create a new predictor for the changed system"
                )
            return
        if _atomic_number_values(tensor) != self.values:
            raise RuntimeError(
                "atomic_numbers count, species, or ordering does not match this FastF32 "
                "predictor; create a new predictor for the changed system"
            )


@dataclass(frozen=True, slots=True)
class _ElementLookupContract:
    """Identity/version guard for the model lookup used to derive route IDs."""

    source: torch.Tensor = field(repr=False)
    module: SpeciesLookup = field(repr=False)
    source_signature: tuple[object, ...] = field(repr=False)
    values: tuple[int, ...]

    @classmethod
    def capture(cls, module: SpeciesLookup) -> _ElementLookupContract:
        tensor = module.lookup
        return cls(
            source=tensor,
            module=module,
            source_signature=_source_signature(tensor),
            values=_atomic_number_values(tensor),
        )

    def validate(self, module: SpeciesLookup) -> None:
        """Reject model lookup changes before executing a predictor schedule."""
        tensor = getattr(module, "lookup", None)
        if (
            module is not self.module
            or tensor is not self.source
            or _source_signature(tensor) != self.source_signature
            or (
                self.source_signature[-1] is None
                and _atomic_number_values(self.source) != self.values
            )
        ):
            raise RuntimeError(
                "the MACE element lookup changed after FastF32 binding; reload the model and "
                "create a new predictor"
            )


@dataclass(frozen=True, slots=True)
class FastF32MACESystemPlan:
    """Two immutable indexed-skip schedules owned by one MACE predictor."""

    module_names: tuple[str, ...]
    bound_skips: tuple[BoundPreparedIndexedLinear, ...] = field(repr=False)
    atomic_numbers: _AtomicNumbersContract = field(repr=False)
    element_lookup: _ElementLookupContract = field(repr=False)
    _install_token: object = field(repr=False)

    @property
    def rows(self) -> int:
        """Return the fixed atom-row extent authenticated for this predictor."""
        rows = {bound.rows for bound in self.bound_skips}
        if len(rows) != 1:
            raise RuntimeError("the FastF32 predictor has inconsistent indexed row extents")
        return next(iter(rows))


@dataclass(frozen=True, slots=True)
class FastF32MACEIndexedSkipRuntimeInfo:
    """One predictor binding's auditable indexed-skip schedule metadata."""

    backend: str
    rows: int
    module_names: tuple[str, ...]
    modules: tuple[IndexedBF16x6RuntimeInfo, ...]


@dataclass(frozen=True, slots=True)
class _Target:
    """One native MACE skip slot selected for staged replacement."""

    name: str
    parent: nn.Module
    attribute: str
    source: SpeciesEquivariantLinear


@dataclass(frozen=True, slots=True)
class _StagedTarget:
    """One packed, unbound skip replacement not yet attached to the model."""

    target: _Target
    replacement: _FastF32SpeciesEquivariantLinear


@dataclass(frozen=True, slots=True)
class _PreparedIndexedSkipInstall:
    """Complete staged indexed-skip portion of an atomic FastF32 install."""

    staged: tuple[_StagedTarget, ...]
    info: FastF32MACEIndexedSkipInstallInfo
    token: object = field(repr=False)


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Return a version counter when PyTorch exposes one for this input tensor."""
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def _source_signature(tensor: torch.Tensor) -> tuple[object, ...]:
    return (
        tensor.device,
        tensor.dtype,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        int(tensor.storage_offset()),
        int(tensor.data_ptr()),
        bool(tensor.requires_grad),
        _tensor_version(tensor),
    )


def _atomic_number_values(tensor: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(value) for value in tensor.detach().to(device="cpu").tolist())


def _validate_atomic_number_tensor(
    atomic_numbers: torch.Tensor,
    *,
    expected_device: torch.device,
) -> None:
    if not isinstance(atomic_numbers, torch.Tensor):
        raise TypeError("atomic_numbers must be a torch.Tensor")
    if atomic_numbers.ndim != 1 or atomic_numbers.numel() == 0:
        raise ValueError("atomic_numbers must be a non-empty one-dimensional tensor")
    if atomic_numbers.dtype != INDEX_DTYPE:
        raise TypeError(f"atomic_numbers must have dtype {INDEX_DTYPE}")
    if atomic_numbers.device != expected_device:
        raise ValueError("atomic_numbers must be on the MACE model CUDA device")
    if atomic_numbers.requires_grad:
        raise ValueError("atomic_numbers must not require gradients")


def _collect_targets(
    model: MACEModel,
    mace_spec: MACESpec,
) -> tuple[_Target, ...]:
    """Find the native species-indexed skips declared by ``mace_spec``."""
    named = dict(model.named_modules())
    targets: list[_Target] = []
    for name in mace_spec.indexed_skip_module_names:
        source = named.get(name)
        if type(source) is not SpeciesEquivariantLinear:
            actual = "missing" if source is None else type(source).__name__
            raise RuntimeError(
                f"MACE FastF32 expected native SpeciesEquivariantLinear at {name}; got {actual}"
            )
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if getattr(parent, attribute) is not source:
            raise RuntimeError(f"MACE module ownership changed at {name}")
        targets.append(_Target(name=name, parent=parent, attribute=attribute, source=source))
    return tuple(targets)


def _validate_plain_indexed_skip(name: str, source: SpeciesEquivariantLinear) -> None:
    """Reject source semantics that the prepared replacement cannot retain."""
    if source.training:
        raise RuntimeError(f"{name} must be in evaluation mode")
    if "forward" in source.__dict__:
        raise ValueError(f"{name} must not have a monkey-patched forward")
    if set(source._modules) != {"linear"}:
        raise ValueError(f"{name} must own only its native linear child")
    if type(source.linear) is not EquivariantLinear:
        raise TypeError(f"{name}.linear must be exactly EquivariantLinear")
    if set(source._parameters) != {"weight"} or source._buffers:
        raise ValueError(f"{name} has an unexpected parameter or buffer set")
    if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
        raise ValueError(f"{name} must not have module or state-dict hooks")
    if source.linear.layout != "ir_mul":
        raise ValueError(f"{name} must use the ir_mul layout")
    if source.linear.weight is not None:
        raise ValueError(f"{name}.linear must use the top-level per-species weight")
    if source.linear.bias_numel != 0 or source.linear.bias.numel() != 0:
        raise ValueError(f"{name} contains unsupported bias paths")
    if not isinstance(source.weight, nn.Parameter):
        raise TypeError(f"{name}.weight must be an nn.Parameter")
    if source.weight.requires_grad:
        raise RuntimeError(f"{name}.weight must be frozen")
    if source.weight.device.type != "cuda" or source.weight.dtype != torch.float32:
        raise TypeError(f"{name}.weight must be a CUDA float32 tensor")
    expected_shape = (source.num_species, source.linear_weight_numel)
    if source.weight.ndim != 2 or tuple(source.weight.shape) != expected_shape:
        raise ValueError(f"{name}.weight does not match its native species/path layout")
    if isinstance(source.num_species, bool) or source.num_species <= 0:
        raise ValueError(f"{name} species count must be positive")
    if source.linear_weight_numel != source.linear.weight_numel:
        raise ValueError(f"{name} linear weight size metadata is inconsistent")
    expected_scale = source.num_species**-0.5
    if not math.isclose(source.output_scale, expected_scale, rel_tol=0.0, abs_tol=0.0):
        raise ValueError(f"{name} has an unexpected species output scale")


def _describe_indexed_skip_paths(
    name: str,
    source: SpeciesEquivariantLinear,
) -> tuple[_IndexedSkipPathDescriptor, ...]:
    """Validate native path order and describe one supported indexed route bank."""
    _validate_plain_indexed_skip(name, source)
    input_slices = source.linear.irreps_in.slices()
    output_slices = source.linear.irreps_out.slices()
    weight_offset = 0
    descriptors: list[_IndexedSkipPathDescriptor] = []
    unsupported_geometry: str | None = None
    path_width: int | None = None

    for instruction_index, instruction in enumerate(source.linear.instructions):
        if instruction.i_in == -1:
            raise ValueError(f"{name} instruction {instruction_index} is an unsupported bias path")
        instruction_width: int | None = None
        if (
            len(instruction.path_shape) == 2
            and instruction.path_shape[0] == instruction.path_shape[1]
        ):
            instruction_width = instruction.path_shape[0]
        if instruction_width not in _SUPPORTED_PATH_WIDTHS:
            if unsupported_geometry is None:
                unsupported_geometry = (
                    f"{name} instruction {instruction_index} must own one supported square "
                    "weight block (96 or 128 channels)"
                )
        elif path_width is None:
            path_width = instruction_width
        elif instruction_width != path_width and unsupported_geometry is None:
            unsupported_geometry = f"{name} mixes indexed path widths in one linear"
        if not (0 <= instruction.i_in < len(source.linear.irreps_in)):
            raise ValueError(f"{name} instruction {instruction_index} has an invalid input group")
        if not (0 <= instruction.i_out < len(source.linear.irreps_out)):
            raise ValueError(f"{name} instruction {instruction_index} has an invalid output group")

        mul_in, ir_in = source.linear.irreps_in.items[instruction.i_in]
        mul_out, ir_out = source.linear.irreps_out.items[instruction.i_out]
        if (
            instruction_width is not None
            and (mul_in != instruction_width or mul_out != instruction_width or ir_in != ir_out)
            and unsupported_geometry is None
        ):
            unsupported_geometry = (
                f"{name} instruction {instruction_index} is not a "
                f"{instruction_width}-channel equal-irrep path"
            )
        input_offset = input_slices[instruction.i_in].start
        output_offset = output_slices[instruction.i_out].start
        if input_offset is None or output_offset is None:
            raise ValueError(f"{name} instruction {instruction_index} has an open-ended slice")
        if (
            instruction_width is not None
            and (input_offset % instruction_width or output_offset % instruction_width)
            and unsupported_geometry is None
        ):
            unsupported_geometry = (
                f"{name} instruction {instruction_index} has an unaligned path offset"
            )

        coefficient = instruction.path_weight * source.output_scale
        if isinstance(coefficient, bool) or not isinstance(coefficient, Real):
            raise TypeError(
                f"{name} instruction {instruction_index} coefficient must be a real number"
            )
        coefficient = float(coefficient)
        if not math.isfinite(coefficient):
            raise ValueError(f"{name} instruction {instruction_index} coefficient must be finite")

        path_numel = math.prod(instruction.path_shape)
        descriptors.append(
            _IndexedSkipPathDescriptor(
                weight_offset=weight_offset,
                path_numel=path_numel,
                input_offset=input_offset,
                output_offset=output_offset,
                repeat_count=ir_in.dim,
                coefficient=coefficient,
                path_width=mul_in,
            )
        )
        weight_offset += path_numel

    if not descriptors:
        raise ValueError(f"{name} contains no weighted paths")
    if weight_offset != source.linear_weight_numel or weight_offset != source.weight.shape[1]:
        raise ValueError(f"{name} instructions do not consume the complete species weight table")
    if (
        path_width is not None
        and (source.irreps_in.dim % path_width or source.irreps_out.dim % path_width)
        and unsupported_geometry is None
    ):
        unsupported_geometry = f"{name} input and output widths must be multiples of {path_width}"
    if unsupported_geometry is not None:
        raise _UnsupportedIndexedSkipGeometry(unsupported_geometry)
    return tuple(descriptors)


def _paths_from_indexed_skip(
    name: str,
    source: SpeciesEquivariantLinear,
) -> tuple[tuple[torch.Tensor, ...], tuple[IndexedLinearPath, ...]]:
    """Translate shared descriptors to per-species square route banks."""
    descriptors = _describe_indexed_skip_paths(name, source)
    weights = tuple(
        source.weight.narrow(1, descriptor.weight_offset, descriptor.path_numel).reshape(
            source.num_species,
            descriptor.path_width,
            descriptor.path_width,
        )
        for descriptor in descriptors
    )
    paths = tuple(
        IndexedLinearPath(
            input_offset=descriptor.input_offset,
            output_offset=descriptor.output_offset,
            repeat_count=descriptor.repeat_count,
            coefficient=descriptor.coefficient,
            path_width=descriptor.path_width,
        )
        for descriptor in descriptors
    )
    return tuple(weights), tuple(paths)


def _supports_indexed_skip_install(model: MACEModel, *, mace_spec: MACESpec) -> bool:
    """Check exact indexed-kernel geometry without packing weights or mutating ``model``.

    Only a geometry the current kernels do not implement is a normal ``False`` result.
    Broken ownership, lifecycle, or weight metadata continues to raise at installation.
    """
    targets = _collect_targets(model, mace_spec)
    if not targets:
        return False
    supported = True
    for target in targets:
        try:
            _describe_indexed_skip_paths(target.name, target.source)
        except _UnsupportedIndexedSkipGeometry:
            supported = False
    return supported


class _FastF32SpeciesEquivariantLinear(SpeciesEquivariantLinear):
    """MACE skip with static packed weights and an optional predictor plan."""

    _fastf32_prepared: PreparedIndexedLinear
    _fastf32_binding: ParameterBinding
    _fastf32_name: str

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("MACE FastF32 indexed skips are created only during installation")

    @classmethod
    def from_prepared(
        cls,
        name: str,
        source: SpeciesEquivariantLinear,
        prepared: PreparedIndexedLinear,
        binding: ParameterBinding,
    ) -> _FastF32SpeciesEquivariantLinear:
        """Create one detached adapter while preserving registered state identity."""
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.irreps_in = source.irreps_in
        converted.irreps_out = source.irreps_out
        converted.num_species = source.num_species
        converted.linear_weight_numel = source.linear_weight_numel
        converted.output_scale = source.output_scale
        converted.register_parameter("weight", source.weight)
        converted.add_module("linear", source.linear)
        object.__setattr__(converted, "_fastf32_prepared", prepared)
        object.__setattr__(converted, "_fastf32_binding", binding)
        object.__setattr__(converted, "_fastf32_name", name)
        nn.Module.train(converted, False)
        return converted

    @property
    def backend(self) -> str:
        """Return the architecture-specific indexed backend name."""
        self._validate_prepared_state()
        return self._fastf32_prepared.backend

    def train(self, mode: bool = True) -> _FastF32SpeciesEquivariantLinear:
        """Keep a prepared FastF32 skip in evaluation mode."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a prepared MACE FastF32 indexed skip cannot enter training mode")
        return super().train(False)

    def _apply(self, fn: Any, recurse: bool = True) -> _FastF32SpeciesEquivariantLinear:
        del fn, recurse
        raise RuntimeError(
            "a prepared MACE FastF32 model cannot be moved or converted; reload the checkpoint"
        )

    def _validate_prepared_state(self) -> None:
        if self.training:
            raise RuntimeError("a MACE FastF32 indexed skip must remain in evaluation mode")
        if not is_compiler_visible_tracing():
            self._fastf32_binding.check_tensors(
                self.weight,
                None,
                adapter_name=f"MACE FastF32 indexed skip {self._fastf32_name}",
                rebuild="reload the checkpoint and prepare captured mode='optimized'",
            )

    def _native_forward(
        self,
        features: torch.Tensor,
        species_index: torch.Tensor,
    ) -> torch.Tensor:
        """Preserve raw-model behavior when no predictor-owned plan is supplied."""
        selected_weight = torch.index_select(self.weight, 0, species_index)
        return self.linear(features, weight=selected_weight) * self.output_scale

    def forward(
        self,
        features: torch.Tensor,
        species_index: torch.Tensor,
        *,
        _fastf32_plan: BoundPreparedIndexedLinear | None = None,
    ) -> torch.Tensor:
        """Use a predictor plan, or retain the native operation for raw calls."""
        compiling = is_compiler_visible_tracing()
        if not compiling:
            validate_cuda_autocast_disabled()
        self._validate_prepared_state()
        if _fastf32_plan is None:
            return self._native_forward(features, species_index)
        if _fastf32_plan.plan is not self._fastf32_prepared:
            raise RuntimeError(
                f"the FastF32 system plan does not belong to {self._fastf32_name}; "
                "create a new predictor from this model"
            )
        if not isinstance(features, torch.Tensor):
            raise TypeError("MACE FastF32 indexed input must be a torch.Tensor")
        if features.ndim == 0 or features.shape[-1] != self.irreps_in.dim:
            raise ValueError(
                f"MACE FastF32 indexed input final dimension must equal {self.irreps_in.dim}"
            )
        if features.dtype != torch.float32:
            raise TypeError("MACE FastF32 indexed input must have dtype torch.float32")
        if features.device != self.weight.device or features.device.type != "cuda":
            raise ValueError("MACE FastF32 indexed input must be on the model CUDA device")
        if species_index.ndim != 1 or species_index.shape[0] != _fastf32_plan.rows:
            raise ValueError(
                f"species_index must have shape ({_fastf32_plan.rows},) for this predictor"
            )
        if species_index.dtype != INDEX_DTYPE or species_index.device != self.weight.device:
            raise TypeError("species_index must be int32 on the model CUDA device")
        if not compiling and not torch.equal(species_index, _fastf32_plan.bound_species):
            raise RuntimeError(
                "species_index does not match this FastF32 predictor; create a new predictor"
            )
        leading_shape = features.shape[:-1]
        source = features.reshape(-1, self.irreps_in.dim).contiguous()
        if source.shape[0] != _fastf32_plan.rows:
            raise ValueError(f"MACE FastF32 indexed input must contain {_fastf32_plan.rows} rows")
        if compiling:
            output = _fastf32_plan._call_from_module(
                source,
                weight=self.weight,
                weight_binding_metadata=self._fastf32_binding.weight_binding_metadata,
            )
        else:
            output = _fastf32_plan(source)
        return output.reshape(*leading_shape, self.irreps_out.dim)


def _stage_target(target: _Target) -> _StagedTarget:
    """Pack every species route without binding a system row schedule."""
    weights, paths = _paths_from_indexed_skip(target.name, target.source)
    binding = ParameterBinding.capture(target.source.weight, None)
    prepared = prepare_indexed_linear(
        weights,
        paths,
        input_width=target.source.irreps_in.dim,
        output_width=target.source.irreps_out.dim,
        block_k=32,
        backward_block_k=32,
        guard_sources=(target.source.weight,),
    )
    binding.check_source(target.source.weight, None)
    replacement = _FastF32SpeciesEquivariantLinear.from_prepared(
        target.name,
        target.source,
        prepared,
        binding,
    )
    return _StagedTarget(target=target, replacement=replacement)


def _prepare_indexed_skip_install(
    model: MACEModel,
    *,
    mace_spec: MACESpec,
) -> _PreparedIndexedSkipInstall:
    """Stage both static skip packs for the outer atomic FastF32 transaction."""
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("MACE FastF32 indexed skips are already installed")
    targets = _collect_targets(model, mace_spec)
    staged = tuple(_stage_target(target) for target in targets)
    backends = {item.replacement.backend for item in staged}
    if len(backends) != 1:
        raise RuntimeError("MACE FastF32 indexed preparation returned inconsistent backends")
    return _PreparedIndexedSkipInstall(
        staged=staged,
        info=FastF32MACEIndexedSkipInstallInfo(
            backend=next(iter(backends)),
            module_names=tuple(target.name for target in targets),
        ),
        token=object(),
    )


def _installed_skip_modules(model: MACEModel) -> tuple[_FastF32SpeciesEquivariantLinear, ...]:
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, FastF32MACEIndexedSkipInstallInfo):
        raise RuntimeError(
            "the MACE FastF32 indexed backend is incomplete; reload the checkpoint with "
            "captured mode='optimized'"
        )
    modules: list[_FastF32SpeciesEquivariantLinear] = []
    for name in info.module_names:
        module = model.get_submodule(name)
        if not isinstance(module, _FastF32SpeciesEquivariantLinear):
            raise RuntimeError(f"the MACE FastF32 indexed adapter is missing at {name}")
        modules.append(module)
    return tuple(modules)


def bind_fastf32_system(
    model: MACEModel,
    atomic_numbers: torch.Tensor,
) -> FastF32MACESystemPlan:
    """Build predictor-owned row schedules without repacking model weights."""
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("FastF32 system plans require installed optimized MACE packs")
    _validate_atomic_number_tensor(atomic_numbers, expected_device=model.device)
    modules = _installed_skip_modules(model)
    token = getattr(model, _INSTALL_TOKEN_ATTRIBUTE, None)
    if token is None:
        raise RuntimeError("the MACE FastF32 indexed install token is missing")
    lookup = model.species_lookup
    if type(lookup) is not SpeciesLookup:
        raise TypeError("MACE FastF32 requires the native SpeciesLookup module")
    # Check membership before lookup, even when optional native diagnostics are off.
    # Never narrow caller input before this check: negative/unknown species must
    # not create a legal-looking route by indexing or integer conversion.
    if bool((atomic_numbers <= 0).any()) or bool((atomic_numbers >= lookup.lookup.numel()).any()):
        raise ValueError("atomic number is not present in config.atomic_numbers")
    with torch.inference_mode(False):
        species_index = lookup(atomic_numbers).contiguous()
    if bool((species_index < 0).any()):
        raise ValueError("atomic number is not present in config.atomic_numbers")
    bound = tuple(module._fastf32_prepared.bind(species_index) for module in modules)
    rows = {item.rows for item in bound}
    if rows != {atomic_numbers.shape[0]}:
        raise RuntimeError("MACE FastF32 indexed schedules have inconsistent row counts")
    return FastF32MACESystemPlan(
        module_names=tuple(module._fastf32_name for module in modules),
        bound_skips=bound,
        atomic_numbers=_AtomicNumbersContract.capture(atomic_numbers),
        element_lookup=_ElementLookupContract.capture(lookup),
        _install_token=token,
    )


def validate_fastf32_system_plan(
    model: MACEModel,
    plan: FastF32MACESystemPlan,
    atomic_numbers: torch.Tensor,
) -> None:
    """Reject a changed system before its predictor executes a stale row schedule."""
    if not isinstance(plan, FastF32MACESystemPlan):
        raise TypeError("plan must be a FastF32MACESystemPlan")
    if getattr(model, _INSTALL_TOKEN_ATTRIBUTE, None) is not plan._install_token:
        raise RuntimeError(
            "the FastF32 system plan belongs to another model; create a new predictor"
        )
    plan.element_lookup.validate(model.species_lookup)
    plan.atomic_numbers.validate(atomic_numbers)


def fastf32_indexed_skip_runtime_info(
    model: MACEModel,
    plan: FastF32MACESystemPlan,
) -> FastF32MACEIndexedSkipRuntimeInfo:
    """Return pack/bind/task counters for one predictor-owned system plan."""
    validate_fastf32_system_plan(model, plan, plan.atomic_numbers.source)
    modules = _installed_skip_modules(model)
    if plan.module_names != tuple(module._fastf32_name for module in modules):
        raise RuntimeError("the FastF32 indexed module set changed; create a new predictor")
    if len(plan.bound_skips) != len(modules) or any(
        bound.plan is not module._fastf32_prepared
        for bound, module in zip(plan.bound_skips, modules, strict=True)
    ):
        raise RuntimeError("the FastF32 packed skip state changed; create a new predictor")
    runtime = tuple(bound.runtime_info() for bound in plan.bound_skips)
    backends = {item.backend for item in runtime}
    rows = {item.rows for item in runtime}
    if len(backends) != 1 or len(rows) != 1:
        raise RuntimeError("the FastF32 predictor reports inconsistent indexed schedules")
    return FastF32MACEIndexedSkipRuntimeInfo(
        backend=next(iter(backends)),
        rows=next(iter(rows)),
        module_names=plan.module_names,
        modules=runtime,
    )


__all__ = (
    "FastF32MACEIndexedSkipInstallInfo",
    "FastF32MACEIndexedSkipRuntimeInfo",
    "FastF32MACESystemPlan",
    "bind_fastf32_system",
    "fastf32_indexed_skip_runtime_info",
    "validate_fastf32_system_plan",
)
