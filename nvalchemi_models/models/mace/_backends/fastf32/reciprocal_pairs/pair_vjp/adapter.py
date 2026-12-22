# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the direct pair-weight VJP on descriptor-qualified reciprocal MACE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import is_compiler_visible_tracing
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    FastF32ReciprocalRadialInstallInfo,
    _PairIndexedSegmentedPolynomial,
    _state_identity,
    validate_fastf32_reciprocal_radial,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.bridge import (
    PairWeightGradientBridge,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.custom_ops import (
    pairs_per_cta_for_descriptor,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
    UniformPathSpec,
    derive_and_validate_spec,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel

_INSTALL_INFO_ATTRIBUTE = "_fastf32_pair_vjp_install_info"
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
class FastF32PairVJPInstallInfo:
    """Static installation record containing no graph or topology tensors."""

    backend: str
    module_names: tuple[str, ...]
    pairs_per_cta_by_layer: tuple[int, int]
    descriptor_ids: tuple[str, ...] = ()
    channels_by_layer: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _Target:
    """One replacement staged before the model is mutated."""

    name: str
    parent: nn.Module
    attribute: str
    source: _PairIndexedSegmentedPolynomial
    spec: UniformPathSpec
    replacement: _DirectPairVJPSegmentedPolynomial


class _DirectPairVJPSegmentedPolynomial(_PairIndexedSegmentedPolynomial):
    """Keep native cuEq node/edge adjoints and replace only radial-weight dW."""

    _fastf32_layer: int
    _fastf32_descriptor: str
    _fastf32_channels: int

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("direct pair-VJP modules are created only during installation")

    @classmethod
    def from_source(
        cls,
        source: _PairIndexedSegmentedPolynomial,
        *,
        layer: int,
        spec: UniformPathSpec,
    ) -> _DirectPairVJPSegmentedPolynomial:
        """Reuse the exact prepared cuEq child without copying checkpoint state."""
        if type(source) is not _PairIndexedSegmentedPolynomial:
            raise TypeError("direct pair VJP requires an unmodified reciprocal wrapper")
        if source.training:
            raise RuntimeError("the reciprocal cuEq wrapper must be in evaluation mode")
        if (
            set(source._modules) != {"segmented_polynomial"}
            or source._parameters
            or source._buffers
        ):
            raise RuntimeError("the reciprocal cuEq wrapper has unexpected state")
        if "forward" in source.__dict__:
            raise RuntimeError("the reciprocal cuEq wrapper has a monkey-patched forward")
        if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
            raise RuntimeError("the reciprocal cuEq wrapper has hooks that cannot be retained")

        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.add_module("segmented_polynomial", source.segmented_polynomial)
        converted.bucket_size = source.bucket_size
        converted.always_pad = source.always_pad
        object.__setattr__(converted, "_fastf32_layer", layer)
        object.__setattr__(converted, "_fastf32_descriptor", spec.descriptor)
        object.__setattr__(converted, "_fastf32_channels", spec.channels)
        nn.Module.train(converted, False)
        return converted

    def train(self, mode: bool = True) -> _DirectPairVJPSegmentedPolynomial:
        """Keep the direct derivative inference-only."""
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a direct pair-VJP module cannot enter training mode")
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
        """Detach native dW, run cuEq, and splice in the arithmetic-pair VJP."""
        if not isinstance(inputs, tuple | list) or len(inputs) != 3:
            raise RuntimeError("direct pair VJP expects exactly three cuEq operands")
        if not isinstance(input_indices, dict) or set(input_indices) != {1}:
            raise RuntimeError("direct pair VJP expects only the native sender index")
        if not isinstance(output_indices, dict) or set(output_indices) != {0}:
            raise RuntimeError("direct pair VJP expects exactly one receiver index")

        pair_weights, node_features, edge_features = inputs
        sender = input_indices[1]
        receiver = output_indices[0]
        forwarded_inputs = list(inputs)
        forwarded_inputs[0] = pair_weights.detach()
        if _exact_rows is None:
            outputs = super().forward(
                forwarded_inputs,
                input_indices,
                output_shapes,
                output_indices,
            )
        else:
            outputs = super().forward(
                forwarded_inputs,
                input_indices,
                output_shapes,
                output_indices,
                _exact_rows=_exact_rows,
            )
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise RuntimeError("direct pair VJP expected one cuEq output")
        if not is_compiler_visible_tracing() and outputs[0].shape[0] != node_features.shape[0]:
            raise RuntimeError("direct pair VJP changed the node output extent")
        return [
            PairWeightGradientBridge.apply(
                outputs[0],
                pair_weights,
                node_features,
                edge_features,
                sender,
                receiver,
                self._fastf32_descriptor,
                self._fastf32_channels,
            )
        ]


def _validate_prerequisites(
    model: MACEModel,
) -> FastF32ReciprocalRadialInstallInfo:
    """Require a frozen SM80/SM90 reciprocal-radial FastF32 model."""
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if model.training:
        raise RuntimeError("MACE direct pair VJP requires an evaluation model")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("MACE direct pair VJP requires a float32 model")
    if model.device.type != "cuda":
        raise ValueError("MACE direct pair VJP requires a CUDA model")
    if torch.cuda.get_device_capability(model.device) not in ((8, 0), (9, 0)):
        raise RuntimeError("MACE direct pair VJP requires an exact SM80 or SM90 GPU")
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("MACE direct pair VJP requires installed optimized MACE packs")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MACE direct pair VJP requires frozen model parameters")
    reciprocal_info = validate_fastf32_reciprocal_radial(model)
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("MACE direct pair VJP is already installed")
    return reciprocal_info


def _collect_targets(
    model: MACEModel,
    module_names: tuple[str, ...],
) -> tuple[_Target, ...]:
    """Validate every descriptor-selected tensor product and stage its wrapper."""
    named = dict(model.named_modules())
    targets: list[_Target] = []
    for layer, name in enumerate(module_names):
        source = named.get(name)
        if type(source) is not _PairIndexedSegmentedPolynomial:
            actual = "missing" if source is None else type(source).__name__
            raise TypeError(
                f"{name} must be the unmodified reciprocal-radial wrapper; got {actual}"
            )
        spec = derive_and_validate_spec(source.segmented_polynomial)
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
                spec=spec,
                replacement=_DirectPairVJPSegmentedPolynomial.from_source(
                    source,
                    layer=layer,
                    spec=spec,
                ),
            )
        )
    return tuple(targets)


def _commit(
    model: MACEModel,
    targets: tuple[_Target, ...],
    info: FastF32PairVJPInstallInfo,
) -> None:
    """Install atomically while preserving checkpoint and prerequisite state."""
    parameters_before, buffers_before, keys_before = _state_identity(model)
    modules_before = dict(model.named_modules())
    mode_before = getattr(model, "inference_mode", _MISSING)
    reciprocal_before = getattr(
        model,
        "_fastf32_reciprocal_radial_install_info",
        _MISSING,
    )
    info_before = getattr(model, _INSTALL_INFO_ATTRIBUTE, _MISSING)
    committed: list[_Target] = []
    try:
        for target in targets:
            if getattr(target.parent, target.attribute) is not target.source:
                raise RuntimeError(f"MACE module changed while staging {target.name}")
            setattr(target.parent, target.attribute, target.replacement)
            committed.append(target)

        parameters_after, buffers_after, keys_after = _state_identity(model)
        if parameters_after.keys() != parameters_before.keys() or any(
            parameters_after[name] is not value for name, value in parameters_before.items()
        ):
            raise RuntimeError("direct pair-VJP installation changed parameter identities")
        if buffers_after.keys() != buffers_before.keys() or any(
            buffers_after[name] is not value for name, value in buffers_before.items()
        ):
            raise RuntimeError("direct pair-VJP installation changed buffer identities")
        if keys_after != keys_before:
            raise RuntimeError("direct pair-VJP installation changed state-dict keys")
        modules_after = dict(model.named_modules())
        if modules_after.keys() != modules_before.keys():
            raise RuntimeError("direct pair-VJP installation changed the MACE module tree")
        replacements = {target.name: target.replacement for target in targets}
        for name, module in modules_before.items():
            if modules_after[name] is not replacements.get(name, module):
                raise RuntimeError(f"direct pair VJP unexpectedly replaced MACE module {name}")
        if getattr(model, "inference_mode", _MISSING) != mode_before:
            raise RuntimeError("direct pair-VJP installation changed the inference mode")
        if (
            getattr(model, "_fastf32_reciprocal_radial_install_info", _MISSING)
            is not reciprocal_before
        ):
            raise RuntimeError("direct pair-VJP installation changed reciprocal state")
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
        if validate_fastf32_pair_vjp(model) is not info:
            raise RuntimeError("direct pair-VJP validation returned another install record")
    except BaseException:
        for target in reversed(committed):
            setattr(target.parent, target.attribute, target.source)
        if info_before is _MISSING:
            if hasattr(model, _INSTALL_INFO_ATTRIBUTE):
                object.__delattr__(model, _INSTALL_INFO_ATTRIBUTE)
        else:
            object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info_before)
        raise


def install_fastf32_pair_vjp(model: MACEModel) -> FastF32PairVJPInstallInfo:
    """Replace only reciprocal pair-weight dW with the direct CuTe derivative."""
    reciprocal_info = _validate_prerequisites(model)
    module_names = reciprocal_info.segmented_module_names
    targets = _collect_targets(model, module_names)
    info = FastF32PairVJPInstallInfo(
        backend="mace_pair_major_direct_pair_weight_vjp",
        module_names=module_names,
        pairs_per_cta_by_layer=tuple(
            pairs_per_cta_for_descriptor(target.spec.descriptor, target.spec.channels)
            for target in targets
        ),
        descriptor_ids=tuple(target.spec.descriptor for target in targets),
        channels_by_layer=tuple(target.spec.channels for target in targets),
    )
    _commit(model, targets, info)
    return validate_fastf32_pair_vjp(model)


def validate_fastf32_pair_vjp(model: MACEModel) -> FastF32PairVJPInstallInfo:
    """Validate direct pair dWeight ownership, including exact TP composition."""
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, FastF32PairVJPInstallInfo):
        raise RuntimeError("MACE direct pair VJP is not completely installed")
    reciprocal_info = validate_fastf32_reciprocal_radial(model)
    if info.backend != "mace_pair_major_direct_pair_weight_vjp" or info.module_names != (
        reciprocal_info.segmented_module_names
    ):
        raise RuntimeError("MACE direct pair-VJP install record changed")
    if not (
        len(info.descriptor_ids)
        == len(info.channels_by_layer)
        == len(info.pairs_per_cta_by_layer)
        == len(info.module_names)
    ):
        raise RuntimeError("MACE direct pair-VJP install record changed")
    expected_type: type[_DirectPairVJPSegmentedPolynomial] = _DirectPairVJPSegmentedPolynomial
    tensor_product_marker = getattr(
        model,
        "_fastf32_tensor_product_install_info",
        _MISSING,
    )
    if tensor_product_marker is not _MISSING:
        # Import lazily: the complete TP backend itself builds on this adapter.
        # An exact marker plus exact wrapper type is accepted; arbitrary
        # subclasses remain invalid.
        from nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter import (
            FastF32TensorProductInstallInfo,
            _FastF32TensorProductSegmentedPolynomial,
            _install_info,
        )

        exact_marker_type = type(tensor_product_marker) is FastF32TensorProductInstallInfo
        if not exact_marker_type or tensor_product_marker != _install_info(info.module_names):
            raise RuntimeError("complete tensor-product install record is inconsistent")
        expected_type = _FastF32TensorProductSegmentedPolynomial

    for layer, name in enumerate(info.module_names):
        module = model.get_submodule(name)
        if type(module) is not expected_type:
            raise RuntimeError(f"direct pair-VJP replacement is missing at {name}")
        if module._fastf32_layer != layer:
            raise RuntimeError(f"direct pair-VJP layer metadata changed at {name}")
        if expected_type is _DirectPairVJPSegmentedPolynomial:
            if (
                module._fastf32_descriptor != info.descriptor_ids[layer]
                or module._fastf32_channels != info.channels_by_layer[layer]
            ):
                raise RuntimeError(f"direct pair-VJP descriptor metadata changed at {name}")
        spec = derive_and_validate_spec(
            module.segmented_polynomial,
            descriptor=info.descriptor_ids[layer],
            channels=info.channels_by_layer[layer],
        )
        if info.pairs_per_cta_by_layer[layer] != pairs_per_cta_for_descriptor(
            spec.descriptor,
            spec.channels,
        ):
            raise RuntimeError(f"direct pair-VJP schedule changed at {name}")
    return info


def pair_vjp_is_installed(model: nn.Module) -> bool:
    """Return whether the direct pair-weight derivative is active."""
    return isinstance(
        getattr(model, _INSTALL_INFO_ATTRIBUTE, None),
        FastF32PairVJPInstallInfo,
    )


__all__ = (
    "FastF32PairVJPInstallInfo",
    "install_fastf32_pair_vjp",
    "pair_vjp_is_installed",
    "validate_fastf32_pair_vjp",
)
