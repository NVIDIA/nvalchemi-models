# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-driven MACE adapter for topology-independent reciprocal radial reuse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import is_compiler_visible_tracing
from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    pair_major_edge_to_pair,
)
from nvalchemi_models.models.mace._layers import (
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
)
from nvalchemi_models.nn._cueq.ops import BucketedSegmentedPolynomial
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet
from nvalchemi_models.nn._radial.basis import BesselBasis
from nvalchemi_models.nn._radial.cutoffs import PolynomialCutoff
from nvalchemi_models.nn._radial.embedding import RadialEmbedding
from nvalchemi_models.nn._radial.transforms import AgnesiTransform

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec

_INSTALL_INFO_ATTRIBUTE = "_fastf32_reciprocal_radial_install_info"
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


class _UnsupportedReciprocalRadialConfiguration(RuntimeError):
    """Expected source-model mismatch that leaves base FastF32 usable."""


@dataclass(frozen=True, slots=True)
class FastF32ReciprocalRadialInstallInfo:
    """Static installation record containing deliberately no graph state."""

    backend: str
    layout: str
    mace_spec: MACESpec
    interaction_normalization: Literal["avg_num_neighbors", "density"]
    distance_transform: Literal["None", "Agnesi"]
    mlp_module_names: tuple[str, ...]
    mlp_widths: tuple[tuple[int, ...], ...]
    segmented_module_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Target:
    """One detached replacement staged for a rollback-safe install."""

    name: str
    parent: nn.Module
    attribute: str
    source: nn.Module
    replacement: nn.Module


def _state_identity(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor], tuple[str, ...]]:
    return dict(model.named_parameters()), dict(model.named_buffers()), tuple(model.state_dict())


def _resolve_mace_spec(
    model: MACEModel,
    mace_spec: MACESpec | None = None,
) -> MACESpec:
    """Return the exact immutable spec installed by the base FastF32 backend."""
    from nvalchemi_models.models.mace.spec import MACESpec

    installed = getattr(model, "_fastf32_mace_spec", None)
    resolved = installed if mace_spec is None else mace_spec
    if not isinstance(resolved, MACESpec):
        raise RuntimeError("MACE reciprocal radial FastF32 requires an installed MACESpec")
    if installed is not resolved:
        raise RuntimeError("MACE reciprocal radial FastF32 received a stale MACESpec")
    if resolved.message_passing is None:
        raise _UnsupportedReciprocalRadialConfiguration(
            "MACESpec has no normalized message-passing structure"
        )
    if not resolved.radial_mlp_module_names:
        raise _UnsupportedReciprocalRadialConfiguration("MACESpec contains no radial MLP targets")
    if not (
        len(resolved.radial_mlp_module_names)
        == len(resolved.radial_mlp_widths)
        == len(resolved.tensor_product_module_names)
        == resolved.num_interactions
    ):
        raise _UnsupportedReciprocalRadialConfiguration(
            "MACESpec reciprocal-radial target extents are inconsistent"
        )
    return resolved


def _validate_model(model: MACEModel) -> None:
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if model.training:
        raise RuntimeError("MACE reciprocal radial FastF32 requires evaluation mode")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("MACE reciprocal radial FastF32 requires a float32 model")
    if model.device.type != "cuda":
        raise ValueError("MACE reciprocal radial FastF32 requires a CUDA model")
    capability = torch.cuda.get_device_capability(model.device)
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError("MACE reciprocal radial FastF32 requires an exact SM80 or SM90 GPU")
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("MACE reciprocal radial reuse requires installed optimized MACE packs")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MACE reciprocal radial FastF32 requires frozen parameters")
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("MACE reciprocal radial FastF32 is already installed")


def _validate_symmetric_radial_embedding(
    model: MACEModel,
    mace_spec: MACESpec | None = None,
) -> None:
    """Require an exact distance-symmetric embedding described by ``MACESpec``."""
    mace_spec = _resolve_mace_spec(model, mace_spec)
    radial_embedding = getattr(model, "radial_embedding", None)
    if type(radial_embedding) is not RadialEmbedding:
        actual = "missing" if radial_embedding is None else type(radial_embedding).__name__
        raise _UnsupportedReciprocalRadialConfiguration(
            f"radial_embedding must be exactly RadialEmbedding; got {actual}"
        )
    if radial_embedding.apply_cutoff is not True:
        raise _UnsupportedReciprocalRadialConfiguration(
            "radial_embedding must use apply_cutoff=True"
        )
    transform = radial_embedding.transform
    if mace_spec.distance_transform == "Agnesi":
        if type(transform) is not AgnesiTransform:
            actual = "None" if transform is None else type(transform).__name__
            raise _UnsupportedReciprocalRadialConfiguration(
                "MACESpec distance_transform='Agnesi' requires "
                f"exactly AgnesiTransform; got {actual}"
            )
    elif mace_spec.distance_transform == "None":
        if transform is not None:
            raise _UnsupportedReciprocalRadialConfiguration(
                "MACESpec distance_transform='None' requires transform=None; "
                f"got {type(transform).__name__}"
            )
    else:
        raise _UnsupportedReciprocalRadialConfiguration(
            "reciprocal radial reuse does not support MACESpec distance_transform="
            f"{mace_spec.distance_transform!r}"
        )
    for attribute, expected_type in (
        ("basis", BesselBasis),
        ("cutoff", PolynomialCutoff),
    ):
        module = getattr(radial_embedding, attribute, None)
        if type(module) is not expected_type:
            actual = "missing" if module is None else type(module).__name__
            raise _UnsupportedReciprocalRadialConfiguration(
                f"radial_embedding.{attribute} must be exactly "
                f"{expected_type.__name__}; got {actual}"
            )
    if radial_embedding.basis.frequencies.ndim != 1 or (
        radial_embedding.basis.frequencies.numel() != mace_spec.num_radial_basis
    ):
        raise _UnsupportedReciprocalRadialConfiguration(
            "radial_embedding.basis width does not match MACESpec.num_radial_basis"
        )
    checked_modules: list[tuple[str, nn.Module]] = [
        ("radial_embedding", radial_embedding),
        ("radial_embedding.basis", radial_embedding.basis),
        ("radial_embedding.cutoff", radial_embedding.cutoff),
    ]
    if transform is not None:
        checked_modules.append(("radial_embedding.transform", transform))
    for name, module in checked_modules:
        if "forward" in module.__dict__:
            raise _UnsupportedReciprocalRadialConfiguration(f"{name} has a monkey-patched forward")
        if any(getattr(module, registry, None) for registry in _HOOK_REGISTRIES):
            raise _UnsupportedReciprocalRadialConfiguration(
                f"{name} has hooks that can break reciprocal symmetry"
            )


def _qualified_type_name(value: object) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _validate_interactions(
    model: MACEModel,
    mace_spec: MACESpec | None = None,
) -> Literal["avg_num_neighbors", "density"]:
    """Validate one exact native interaction pair and return its normalization."""
    mace_spec = _resolve_mace_spec(model, mace_spec)
    interactions = tuple(getattr(model, "interactions", ()))
    supported: tuple[
        tuple[
            Literal["avg_num_neighbors", "density"],
            tuple[type[nn.Module], type[nn.Module]],
        ],
        ...,
    ] = (
        (
            "density",
            (
                RealAgnosticDensityInteractionBlock,
                RealAgnosticDensityResidualInteractionBlock,
            ),
        ),
    )
    if len(interactions) != mace_spec.num_interactions:
        raise _UnsupportedReciprocalRadialConfiguration(
            "live interaction count does not match MACESpec.num_interactions"
        )
    actual_types = tuple(type(interaction) for interaction in interactions)
    actual_names = tuple(_qualified_type_name(interaction) for interaction in interactions)
    if actual_names != mace_spec.interaction_module_types:
        raise _UnsupportedReciprocalRadialConfiguration(
            "live interaction types do not match the installed MACESpec"
        )
    for normalization, expected_types in supported:
        if actual_types == expected_types:
            return normalization
    rendered = ", ".join(interaction_type.__name__ for interaction_type in actual_types)
    raise _UnsupportedReciprocalRadialConfiguration(
        "reciprocal radial reuse requires the exact current native density "
        f"interaction pair; got ({rendered})"
    )


def _validate_plain_mlp(
    name: str,
    source: FullyConnectedNet,
    widths: tuple[int, ...],
) -> None:
    if type(source) is not FullyConnectedNet:
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} must be exactly FullyConnectedNet")
    if source.training:
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} must be in evaluation mode")
    if tuple(source.hs) != widths:
        raise _UnsupportedReciprocalRadialConfiguration(
            f"{name} widths changed: expected {widths}, got {tuple(source.hs)}"
        )
    expected_children = {f"layer{index}" for index in range(len(widths) - 1)}
    if set(source._modules) != expected_children or source._parameters or source._buffers:
        raise _UnsupportedReciprocalRadialConfiguration(
            f"{name} has an unexpected registered-state layout"
        )
    if "forward" in source.__dict__:
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} has a monkey-patched forward")
    if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} has hooks that cannot be retained")


class _PairRowsFullyConnectedNet(FullyConnectedNet):
    """Evaluate an unchanged radial MLP on the forward half of 2P rows."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("pair-row radial MLPs are created only during FastF32 installation")

    @classmethod
    def from_source(cls, source: FullyConnectedNet) -> _PairRowsFullyConnectedNet:
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.hs = list(source.hs)
        for name, child in source._modules.items():
            converted.add_module(name, child)
        nn.Module.train(converted, False)
        return converted

    def train(self, mode: bool = True) -> _PairRowsFullyConnectedNet:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a reciprocal-radial MLP cannot enter training mode")
        return super().train(False)

    def forward(self, edge_features: torch.Tensor) -> torch.Tensor:
        if not is_compiler_visible_tracing():
            if edge_features.ndim != 2:
                raise ValueError("pair-major radial features must be rank two")
            if edge_features.shape[0] == 0:
                raise ValueError("pair-major radial features require positive rows")
            if (
                not getattr(self, "_fastf32_direct_pair_features", False)
                and edge_features.shape[0] % 2
            ):
                raise ValueError("pair-major radial features require positive 2P rows")
        if getattr(self, "_fastf32_direct_pair_features", False):
            return super().forward(edge_features)
        pair_count = edge_features.shape[0] // 2
        return super().forward(edge_features[:pair_count])


class _PairIndexedSegmentedPolynomial(BucketedSegmentedPolynomial):
    """Index pair weights arithmetically while retaining native cuEq autograd."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("pair-indexed cuEq modules are created only during installation")

    @classmethod
    def from_source(
        cls,
        source: BucketedSegmentedPolynomial,
    ) -> _PairIndexedSegmentedPolynomial:
        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.add_module("segmented_polynomial", source.segmented_polynomial)
        converted.bucket_size = source.bucket_size
        converted.always_pad = source.always_pad
        nn.Module.train(converted, False)
        return converted

    def train(self, mode: bool = True) -> _PairIndexedSegmentedPolynomial:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a pair-indexed cuEq module cannot enter training mode")
        return super().train(False)

    def forward(
        self,
        inputs: Any,
        input_indices: Any = None,
        output_shapes: Any = None,
        output_indices: Any = None,
        *,
        _exact_rows: int | None = None,
    ) -> Any:
        if not isinstance(inputs, tuple | list) or len(inputs) != 3:
            raise RuntimeError("pair-indexed cuEq expects exactly three operands")
        if not isinstance(input_indices, dict) or set(input_indices) != {1}:
            raise RuntimeError("pair-indexed cuEq expects only the native sender index")
        if not isinstance(output_indices, dict) or set(output_indices) != {0}:
            raise RuntimeError("pair-indexed cuEq expects exactly one receiver index")

        pair_weights, node_features, edge_features = inputs
        sender = input_indices[1]
        receiver = output_indices[0]
        pair_count = pair_weights.shape[0]
        if _exact_rows is not None:
            if isinstance(_exact_rows, bool) or not isinstance(_exact_rows, int):
                raise TypeError("_exact_rows must be an integer")
            if _exact_rows <= 0:
                raise ValueError("_exact_rows must be positive")
            if not is_compiler_visible_tracing() and node_features.shape[0] != _exact_rows:
                raise RuntimeError(
                    f"exact-row execution expected {_exact_rows} rows, "
                    f"received {node_features.shape[0]}"
                )
        if not is_compiler_visible_tracing():
            if pair_weights.ndim != 2 or pair_count == 0:
                raise ValueError("radial weights must contain positive rank-two pair rows")
            if sender.ndim != 1 or sender.shape[0] != 2 * pair_count:
                raise ValueError("sender must contain [forward P][reverse P] directed rows")
            if receiver.ndim != 1 or receiver.shape[0] != sender.shape[0]:
                raise ValueError("receiver must contain one row per directed edge")
            if edge_features.shape[0] != sender.shape[0]:
                raise ValueError("edge attributes and endpoint indices must have equal rows")
            if sender.dtype != torch.int32 or receiver.dtype != torch.int32:
                raise TypeError("MACE pair-indexed cuEq endpoints must use int32")

        directed_to_pair = pair_major_edge_to_pair(
            pair_count,
            dtype=torch.int32,
            device=pair_weights.device,
        )
        forwarded_indices = {0: directed_to_pair, 1: sender}
        if _exact_rows is None:
            outputs = super().forward(
                inputs,
                forwarded_indices,
                output_shapes,
                output_indices,
            )
        else:
            # A bound predictor supplies the authenticated atom extent. The
            # canonical MR17 wrapper has no exact-row keyword; call its same
            # underlying polynomial directly to retain the donor no-pad route.
            outputs = self.segmented_polynomial(
                inputs,
                forwarded_indices,
                output_shapes,
                output_indices,
            )
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise RuntimeError("MACE pair-indexed cuEq expected one output")
        return outputs


def _validate_segmented_source(name: str, source: nn.Module) -> None:
    if type(source) is not BucketedSegmentedPolynomial:
        actual = "missing" if source is None else type(source).__name__
        raise _UnsupportedReciprocalRadialConfiguration(
            f"{name} must be exactly BucketedSegmentedPolynomial; got {actual}"
        )
    if source.training:
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} must be in evaluation mode")
    if set(source._modules) != {"segmented_polynomial"} or source._parameters or source._buffers:
        raise _UnsupportedReciprocalRadialConfiguration(
            f"{name} has an unexpected registered-state layout"
        )
    if "forward" in source.__dict__:
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} has a monkey-patched forward")
    if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedReciprocalRadialConfiguration(f"{name} has hooks that cannot be retained")


def _collect_targets(
    model: MACEModel,
    mace_spec: MACESpec,
) -> tuple[_Target, ...]:
    named = dict(model.named_modules())
    targets: list[_Target] = []
    for name, widths in zip(
        mace_spec.radial_mlp_module_names,
        mace_spec.radial_mlp_widths,
        strict=True,
    ):
        source = named.get(name)
        _validate_plain_mlp(name, source, widths)
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if getattr(parent, attribute) is not source:
            raise RuntimeError(f"MACE module ownership changed at {name}")
        targets.append(
            _Target(
                name=name,
                parent=parent,
                attribute=attribute,
                source=source,
                replacement=_PairRowsFullyConnectedNet.from_source(source),
            )
        )
    for name in mace_spec.tensor_product_module_names:
        source = named.get(name)
        _validate_segmented_source(name, source)
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if getattr(parent, attribute) is not source:
            raise RuntimeError(f"MACE module ownership changed at {name}")
        if not isinstance(source, BucketedSegmentedPolynomial):
            raise AssertionError
        targets.append(
            _Target(
                name=name,
                parent=parent,
                attribute=attribute,
                source=source,
                replacement=_PairIndexedSegmentedPolynomial.from_source(source),
            )
        )
    return tuple(targets)


def _commit(
    model: MACEModel,
    targets: tuple[_Target, ...],
    info: FastF32ReciprocalRadialInstallInfo,
) -> FastF32ReciprocalRadialInstallInfo:
    parameters_before, buffers_before, state_keys_before = _state_identity(model)
    info_before = getattr(model, _INSTALL_INFO_ATTRIBUTE, _MISSING)
    committed: list[_Target] = []
    try:
        for target in targets:
            if getattr(target.parent, target.attribute) is not target.source:
                raise RuntimeError(f"MACE module changed while preparing {target.name}")
            setattr(target.parent, target.attribute, target.replacement)
            committed.append(target)

        parameters_after, buffers_after, state_keys_after = _state_identity(model)
        if parameters_after.keys() != parameters_before.keys() or any(
            parameters_after[name] is not value for name, value in parameters_before.items()
        ):
            raise RuntimeError("reciprocal radial installation changed parameter identities")
        if buffers_after.keys() != buffers_before.keys() or any(
            buffers_after[name] is not value for name, value in buffers_before.items()
        ):
            raise RuntimeError("reciprocal radial installation changed buffer identities")
        if state_keys_after != state_keys_before:
            raise RuntimeError("reciprocal radial installation changed state-dict keys")
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
        validated = validate_fastf32_reciprocal_radial(
            model,
            mace_spec=info.mace_spec,
        )
        if validated is not info:
            raise RuntimeError("reciprocal radial validation returned another install record")
        return validated
    except BaseException:
        for target in reversed(committed):
            setattr(target.parent, target.attribute, target.source)
        if info_before is _MISSING:
            if hasattr(model, _INSTALL_INFO_ATTRIBUTE):
                object.__delattr__(model, _INSTALL_INFO_ATTRIBUTE)
        else:
            object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info_before)
        raise


def install_fastf32_reciprocal_radial(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> FastF32ReciprocalRadialInstallInfo:
    """Install descriptor-qualified pair-major radial reuse with native cuEq autograd."""
    mace_spec = _resolve_mace_spec(model, mace_spec)
    _validate_model(model)
    _validate_symmetric_radial_embedding(model, mace_spec)
    interaction_normalization = _validate_interactions(model, mace_spec)
    targets = _collect_targets(model, mace_spec)
    info = FastF32ReciprocalRadialInstallInfo(
        backend="mace_pair_major_reciprocal_radial",
        layout="[forward P][reverse P]",
        mace_spec=mace_spec,
        interaction_normalization=interaction_normalization,
        distance_transform=mace_spec.distance_transform,
        mlp_module_names=mace_spec.radial_mlp_module_names,
        mlp_widths=mace_spec.radial_mlp_widths,
        segmented_module_names=mace_spec.tensor_product_module_names,
    )
    return _commit(model, targets, info)


def validate_fastf32_reciprocal_radial(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> FastF32ReciprocalRadialInstallInfo:
    """Validate static installation state without inspecting an MD graph."""
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, FastF32ReciprocalRadialInstallInfo):
        raise RuntimeError("MACE reciprocal radial FastF32 is not completely installed")
    resolved_spec = _resolve_mace_spec(model, mace_spec)
    if info.mace_spec is not resolved_spec:
        raise RuntimeError("reciprocal radial install record belongs to another MACESpec")
    _validate_symmetric_radial_embedding(model, resolved_spec)
    interaction_normalization = _validate_interactions(model, resolved_spec)
    expected_record = {
        "backend": "mace_pair_major_reciprocal_radial",
        "layout": "[forward P][reverse P]",
        "interaction_normalization": interaction_normalization,
        "distance_transform": resolved_spec.distance_transform,
        "mlp_module_names": resolved_spec.radial_mlp_module_names,
        "mlp_widths": resolved_spec.radial_mlp_widths,
        "segmented_module_names": resolved_spec.tensor_product_module_names,
    }
    if any(getattr(info, name) != value for name, value in expected_record.items()):
        raise RuntimeError("MACE reciprocal radial install record changed")
    mlps = tuple(model.get_submodule(name) for name in info.mlp_module_names)
    segmented = tuple(model.get_submodule(name) for name in info.segmented_module_names)
    for name, module, widths in zip(
        info.mlp_module_names,
        mlps,
        info.mlp_widths,
        strict=True,
    ):
        if not isinstance(module, _PairRowsFullyConnectedNet) or tuple(module.hs) != widths:
            raise RuntimeError(f"reciprocal radial MLP replacement changed at {name}")
    if not all(isinstance(module, _PairIndexedSegmentedPolynomial) for module in segmented):
        raise RuntimeError("a pair-indexed cuEq replacement is missing")
    return info


def reciprocal_radial_is_installed(model: nn.Module) -> bool:
    """Return whether the topology-independent reciprocal stack is active."""
    return isinstance(
        getattr(model, _INSTALL_INFO_ATTRIBUTE, None),
        FastF32ReciprocalRadialInstallInfo,
    )


__all__ = (
    "FastF32ReciprocalRadialInstallInfo",
    "install_fastf32_reciprocal_radial",
    "reciprocal_radial_is_installed",
    "validate_fastf32_reciprocal_radial",
)
