# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install strict-FP32 tensor products on descriptor-qualified FastF32 MACE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import is_compiler_visible_tracing
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    FastF32ReciprocalRadialInstallInfo,
    validate_fastf32_reciprocal_radial,
)
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.pair_vjp.adapter import (
    _HOOK_REGISTRIES,
    FastF32PairVJPInstallInfo,
    _DirectPairVJPSegmentedPolynomial,
    validate_fastf32_pair_vjp,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    pair_major_edge_to_pair,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.custom_ops import (
    pairs_per_cta_for_descriptor,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
    derive_and_validate_spec,
)
from nvalchemi_models.models.mace._kernels.tensor_product import (
    FastF32TensorProductGradientBridge,
    build_receiver_csr_scatter_add,
    fastf32_tensor_product_forward,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel

_INSTALL_INFO_ATTRIBUTE = "_fastf32_tensor_product_install_info"
_PREREQUISITE_INFO_ATTRIBUTES = (
    "_fastf32_reciprocal_radial_install_info",
    "_fastf32_pair_vjp_install_info",
    "_fastf32_exact_k64_radial_install_info",
)
_MISSING = object()
i1_fused_pair_feature_forward: Any | None = None
pair_feature_tensor_product_forward: Any | None = None
PairFeatureTensorProductGradientBridge: Any | None = None


def _load_pair_feature_ops() -> None:
    """Resolve architecture-shared pair-feature callables before compilation."""
    global PairFeatureTensorProductGradientBridge
    global pair_feature_tensor_product_forward
    if (
        pair_feature_tensor_product_forward is not None
        and PairFeatureTensorProductGradientBridge is not None
    ):
        return
    from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
        PairFeatureTensorProductGradientBridge as pair_feature_bridge,
    )
    from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
        pair_feature_tensor_product_forward as pair_feature_forward,
    )

    pair_feature_tensor_product_forward = pair_feature_forward
    PairFeatureTensorProductGradientBridge = pair_feature_bridge


def _load_sm90_fused_i1_forward() -> None:
    """Resolve the separately qualified SM90 interaction-1 fused forward."""
    global i1_fused_pair_feature_forward
    if i1_fused_pair_feature_forward is not None:
        return
    from nvalchemi_models.models.mace._kernels.tensor_product.i1_fused import (
        i1_fused_pair_feature_forward as fused_forward,
    )

    i1_fused_pair_feature_forward = fused_forward


@dataclass(frozen=True, slots=True)
class FastF32TensorProductInstallInfo:
    """Static installation record containing no graph or topology tensors."""

    backend: str
    module_names: tuple[str, ...]
    layers: tuple[int, ...]
    forward_backend: str
    weight_vjp_backend: str
    node_edge_vjp_backend: str
    receiver_schedule: str


@dataclass(frozen=True, slots=True)
class _Target:
    """One validated replacement staged before model mutation."""

    name: str
    layer: int
    parent: nn.Module
    attribute: str
    source: _DirectPairVJPSegmentedPolynomial
    replacement: _FastF32TensorProductSegmentedPolynomial


class _FastF32TensorProductSegmentedPolynomial(_DirectPairVJPSegmentedPolynomial):
    """Own strict-FP32 forward and adjoints for one canonical descriptor."""

    _fastf32_layer: int
    _fastf32_descriptor: str
    _fastf32_channels: int

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("FastF32 tensor-product wrappers are installation-only")

    @classmethod
    def from_source(
        cls,
        source: _DirectPairVJPSegmentedPolynomial,
        *,
        layer: int,
    ) -> _FastF32TensorProductSegmentedPolynomial:
        """Retain the exact cuEq child as inert registered checkpoint state."""
        if type(source) is not _DirectPairVJPSegmentedPolynomial:
            raise TypeError("complete tensor products require an unmodified pair-VJP wrapper")
        if source.training:
            raise RuntimeError("the pair-VJP wrapper must be in evaluation mode")
        if getattr(source, "_fastf32_layer", None) != layer:
            raise RuntimeError(f"pair-VJP layer metadata changed for layer {layer}")
        descriptor = getattr(source, "_fastf32_descriptor", None)
        channels = getattr(source, "_fastf32_channels", None)
        if not isinstance(descriptor, str) or (
            isinstance(channels, bool) or not isinstance(channels, int)
        ):
            raise RuntimeError(f"pair-VJP descriptor metadata changed for layer {layer}")
        if (
            set(source._modules) != {"segmented_polynomial"}
            or source._parameters
            or source._buffers
        ):
            raise RuntimeError("the pair-VJP wrapper has unexpected state")
        if "forward" in source.__dict__:
            raise RuntimeError("the pair-VJP wrapper has a monkey-patched forward")
        if any(getattr(source, registry, None) for registry in _HOOK_REGISTRIES):
            raise RuntimeError("the pair-VJP wrapper has hooks that cannot be retained")
        spec = derive_and_validate_spec(
            source.segmented_polynomial,
            descriptor=descriptor,
            channels=channels,
        )

        converted = cls.__new__(cls)
        nn.Module.__init__(converted)
        converted.add_module("segmented_polynomial", source.segmented_polynomial)
        converted.bucket_size = source.bucket_size
        converted.always_pad = source.always_pad
        object.__setattr__(converted, "_fastf32_layer", layer)
        object.__setattr__(converted, "_fastf32_descriptor", spec.descriptor)
        object.__setattr__(converted, "_fastf32_channels", spec.channels)
        object.__setattr__(converted, "_fastf32_use_fused_i1_forward", False)
        nn.Module.train(converted, False)
        return converted

    def train(self, mode: bool = True) -> _FastF32TensorProductSegmentedPolynomial:
        if not isinstance(mode, bool):
            raise TypeError("mode must be a bool")
        if mode:
            raise RuntimeError("a FastF32 tensor-product wrapper cannot enter training mode")
        return super().train(False)

    def forward(
        self,
        inputs: Any,
        input_indices: Any = None,
        output_shapes: Any = None,
        output_indices: Any = None,
        *,
        _exact_rows: int | None = None,
        _fastf32_pair_features: bool = False,
    ) -> Any:
        """Run this layer on the current exact node/edge/pair extents."""
        if not isinstance(inputs, tuple | list) or len(inputs) != 3:
            raise RuntimeError("FastF32 tensor products expect exactly three operands")
        if not isinstance(input_indices, dict) or set(input_indices) != {1}:
            raise RuntimeError("FastF32 tensor products expect only the sender index")
        if not isinstance(output_indices, dict) or set(output_indices) != {0}:
            raise RuntimeError("FastF32 tensor products expect exactly one receiver index")
        if not isinstance(output_shapes, dict) or set(output_shapes) != {0}:
            raise RuntimeError("FastF32 tensor products expect exactly one output shape")

        pair_weights, node_features, edge_features = inputs
        sender = input_indices[1]
        receiver = output_indices[0]
        if output_shapes[0] is not node_features:
            raise RuntimeError("cuEq output shape must alias the node-feature operand")
        if _exact_rows is not None:
            if isinstance(_exact_rows, bool) or not isinstance(_exact_rows, (int, torch.SymInt)):
                raise TypeError("_exact_rows must be an integer")
            if _exact_rows <= 0:
                raise ValueError("_exact_rows must be positive")

        pair_count = pair_weights.shape[0]
        direct_pair_features = getattr(self, "_fastf32_direct_pair_features", False)
        if _fastf32_pair_features is not direct_pair_features:
            raise RuntimeError("tensor-product pair-feature activation is inconsistent")
        if not is_compiler_visible_tracing():
            if pair_weights.ndim != 2 or pair_count == 0:
                raise ValueError("radial weights must contain positive rank-two pair rows")
            if sender.ndim != 1 or sender.shape[0] != 2 * pair_count:
                raise ValueError("sender must contain [forward P][reverse P] directed rows")
            if receiver.ndim != 1 or receiver.shape[0] != sender.shape[0]:
                raise ValueError("receiver must contain one row per directed edge")
            expected_edge_rows = pair_count if direct_pair_features else sender.shape[0]
            if edge_features.ndim != 2 or edge_features.shape[0] != expected_edge_rows:
                raise ValueError("edge attributes and endpoint indices must have equal rows")
            if sender.dtype != torch.int32 or receiver.dtype != torch.int32:
                raise TypeError("FastF32 tensor-product endpoints must use int32")
            if _exact_rows is not None and node_features.shape[0] != _exact_rows:
                raise RuntimeError(
                    f"exact-row execution expected {_exact_rows} rows, "
                    f"received {node_features.shape[0]}"
                )

        # This mapping and receiver grouping are rebuilt from the live graph.
        # N, E, and P are runtime values and never enter a CuTe compile key.
        directed_to_pair = pair_major_edge_to_pair(
            pair_count,
            dtype=torch.int32,
            device=pair_weights.device,
        ).contiguous()
        pair_weights_detached = pair_weights.detach().contiguous()
        node_features_detached = node_features.detach().contiguous()
        edge_features_detached = edge_features.detach().contiguous()
        sender_contiguous = sender.contiguous()
        receiver_contiguous = receiver.contiguous()
        row_ptr, edge_ids = build_receiver_csr_scatter_add(
            receiver_contiguous,
            node_count=node_features.shape[0],
        )
        fused_i1 = (
            direct_pair_features
            and self._fastf32_descriptor == "mixed_l3_c128"
            and getattr(self, "_fastf32_use_fused_i1_forward", False)
        )
        if fused_i1:
            if i1_fused_pair_feature_forward is None:
                raise RuntimeError("the fused pair-feature forward was not loaded at installation")
            output = i1_fused_pair_feature_forward(
                pair_weights_detached,
                node_features_detached,
                edge_features_detached,
                sender_contiguous,
                directed_to_pair,
                row_ptr.contiguous(),
                edge_ids.contiguous(),
            )
        elif direct_pair_features:
            if pair_feature_tensor_product_forward is None:
                raise RuntimeError("the pair-feature forward was not loaded at installation")
            output = pair_feature_tensor_product_forward(
                pair_weights_detached,
                node_features_detached,
                edge_features_detached,
                sender_contiguous,
                directed_to_pair,
                row_ptr.contiguous(),
                edge_ids.contiguous(),
                self._fastf32_descriptor,
                self._fastf32_channels,
            )
        else:
            output = fastf32_tensor_product_forward(
                pair_weights_detached,
                node_features_detached,
                edge_features_detached,
                sender_contiguous,
                directed_to_pair,
                row_ptr.contiguous(),
                edge_ids.contiguous(),
                self._fastf32_descriptor,
                self._fastf32_channels,
            )
        if not is_compiler_visible_tracing() and output.shape[0] != node_features.shape[0]:
            raise RuntimeError("FastF32 tensor-product forward changed the node extent")
        if direct_pair_features:
            if PairFeatureTensorProductGradientBridge is None:
                raise RuntimeError("the pair-feature bridge was not loaded at installation")
            bridge = PairFeatureTensorProductGradientBridge
        else:
            bridge = FastF32TensorProductGradientBridge
        bridge_arguments: tuple[Any, ...] = (
            output,
            pair_weights,
            node_features,
            edge_features,
            sender_contiguous,
            receiver_contiguous,
        )
        if not direct_pair_features:
            bridge_arguments = (*bridge_arguments, directed_to_pair)
        return [
            bridge.apply(
                *bridge_arguments,
                self._fastf32_descriptor,
                self._fastf32_channels,
            )
        ]


def _validate_prerequisites(
    model: MACEModel,
) -> FastF32ReciprocalRadialInstallInfo:
    """Require reciprocal reuse, C2, and C3 on qualified SM80/SM90 devices."""
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if model.training:
        raise RuntimeError("FastF32 tensor products require an evaluation model")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("FastF32 tensor products require a float32 model")
    if model.device.type != "cuda":
        raise ValueError("FastF32 tensor products require a CUDA model")
    capability = torch.cuda.get_device_capability(model.device)
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError("FastF32 tensor products require an exact SM80 or SM90 GPU")
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("FastF32 tensor products require installed optimized MACE packs")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("FastF32 tensor products require frozen model parameters")
    reciprocal_info = validate_fastf32_reciprocal_radial(model)
    validate_fastf32_pair_vjp(model)
    _validate_exact_k64_if_required(model, capability)
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("FastF32 tensor products are already installed")
    return reciprocal_info


def _validate_exact_k64_if_required(
    model: MACEModel,
    capability: tuple[int, int] | None = None,
) -> None:
    """Require the architecture-qualified C3 adapter before installing C4."""
    if capability is None:
        capability = torch.cuda.get_device_capability(model.device)
    if capability not in ((8, 0), (9, 0)):
        return
    from nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64.adapter import (
        validate_exact_k64_radial_projection,
    )

    validate_exact_k64_radial_projection(model)


def _collect_targets(
    model: MACEModel,
    module_names: tuple[str, ...],
) -> tuple[_Target, ...]:
    """Validate and stage both layer wrappers before changing the model."""
    targets: list[_Target] = []
    for layer, name in enumerate(module_names):
        source = model.get_submodule(name)
        if type(source) is not _DirectPairVJPSegmentedPolynomial:
            actual = type(source).__name__
            raise TypeError(f"{name} must be the exact pair-VJP wrapper; got {actual}")
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if getattr(parent, attribute) is not source:
            raise RuntimeError(f"MACE module ownership changed at {name}")
        targets.append(
            _Target(
                name=name,
                layer=layer,
                parent=parent,
                attribute=attribute,
                source=source,
                replacement=_FastF32TensorProductSegmentedPolynomial.from_source(
                    source,
                    layer=layer,
                ),
            )
        )
    return tuple(targets)


def _same_named_objects(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return actual.keys() == expected.keys() and all(
        actual[name] is value for name, value in expected.items()
    )


def _state_identity(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Capture every registered tensor and checkpoint value by identity."""
    return (
        dict(model.named_parameters()),
        dict(model.named_buffers()),
        dict(model.state_dict(keep_vars=True)),
    )


def _commit(
    model: MACEModel,
    targets: tuple[_Target, ...],
    info: FastF32TensorProductInstallInfo,
) -> None:
    """Replace both wrappers atomically while preserving all checkpoint state."""
    parameters_before, buffers_before, state_before = _state_identity(model)
    modules_before = dict(model.named_modules())
    training_before = {name: module.training for name, module in modules_before.items()}
    mode_before = getattr(model, "inference_mode", _MISSING)
    prerequisite_markers = {
        name: getattr(model, name, _MISSING) for name in _PREREQUISITE_INFO_ATTRIBUTES
    }
    info_before = getattr(model, _INSTALL_INFO_ATTRIBUTE, _MISSING)
    committed: list[_Target] = []
    try:
        for target in targets:
            if getattr(target.parent, target.attribute) is not target.source:
                raise RuntimeError(f"MACE module changed while staging {target.name}")
            setattr(target.parent, target.attribute, target.replacement)
            committed.append(target)

        parameters_after, buffers_after, state_after = _state_identity(model)
        if not _same_named_objects(parameters_after, parameters_before):
            raise RuntimeError("tensor-product installation changed parameter identities")
        if not _same_named_objects(buffers_after, buffers_before):
            raise RuntimeError("tensor-product installation changed buffer identities")
        if not _same_named_objects(state_after, state_before):
            raise RuntimeError("tensor-product installation changed checkpoint state")
        modules_after = dict(model.named_modules())
        if modules_after.keys() != modules_before.keys():
            raise RuntimeError("tensor-product installation changed the MACE module tree")
        replacements = {target.name: target.replacement for target in targets}
        for name, module in modules_before.items():
            if modules_after[name] is not replacements.get(name, module):
                raise RuntimeError(f"tensor-product installation unexpectedly replaced {name}")
        if {name: module.training for name, module in modules_after.items()} != training_before:
            raise RuntimeError("tensor-product installation changed module training flags")
        if getattr(model, "inference_mode", _MISSING) != mode_before:
            raise RuntimeError("tensor-product installation changed inference mode")
        for name, marker in prerequisite_markers.items():
            if getattr(model, name, _MISSING) is not marker:
                raise RuntimeError(f"tensor-product installation changed {name}")
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
        if validate_fastf32_tensor_products(model) is not info:
            raise RuntimeError("tensor-product validation returned another install record")
    except BaseException:
        for target in reversed(committed):
            setattr(target.parent, target.attribute, target.source)
        if info_before is _MISSING:
            if hasattr(model, _INSTALL_INFO_ATTRIBUTE):
                object.__delattr__(model, _INSTALL_INFO_ATTRIBUTE)
        else:
            object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info_before)
        raise


def _install_info(module_names: tuple[str, ...]) -> FastF32TensorProductInstallInfo:
    """Build the immutable record for the exact validated model targets."""
    return FastF32TensorProductInstallInfo(
        backend="mace_fastf32_complete_tensor_product",
        module_names=module_names,
        layers=tuple(range(len(module_names))),
        forward_backend="mace_receiver_owned_strict_fp32",
        weight_vjp_backend="mace_pair_major_direct_pair_weight_vjp",
        node_edge_vjp_backend="mace_edge_owned_strict_fp32",
        receiver_schedule=(
            "per_layer_compiler_visible_int32_scatter_add_cumsum_stable_argsort_each_call"
        ),
    )


def install_fastf32_tensor_products(
    model: MACEModel,
) -> FastF32TensorProductInstallInfo:
    """Install strict-FP32 forward and backward for every validated MACE TP."""
    reciprocal_info = _validate_prerequisites(model)
    info = _install_info(reciprocal_info.segmented_module_names)
    targets = _collect_targets(model, info.module_names)
    _commit(model, targets, info)
    return validate_fastf32_tensor_products(model)


def validate_fastf32_tensor_products(
    model: MACEModel,
) -> FastF32TensorProductInstallInfo:
    """Validate all wrappers, architecture prerequisites, and exact descriptors."""
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, FastF32TensorProductInstallInfo):
        raise RuntimeError("FastF32 tensor products are not completely installed")
    reciprocal_info = validate_fastf32_reciprocal_radial(model)
    expected_info = _install_info(reciprocal_info.segmented_module_names)
    if info != expected_info:
        raise RuntimeError("FastF32 tensor-product install record changed")
    validate_fastf32_pair_vjp(model)
    _validate_exact_k64_if_required(model)

    pair_info = getattr(model, "_fastf32_pair_vjp_install_info", None)
    if not isinstance(pair_info, FastF32PairVJPInstallInfo):
        raise RuntimeError("direct pair-VJP install record changed")
    if (
        pair_info.backend != info.weight_vjp_backend
        or pair_info.module_names != info.module_names
        or not (
            len(pair_info.descriptor_ids)
            == len(pair_info.channels_by_layer)
            == len(pair_info.pairs_per_cta_by_layer)
            == len(info.module_names)
        )
    ):
        raise RuntimeError("direct pair-VJP install record is inconsistent")

    for layer, name in enumerate(info.module_names):
        module = model.get_submodule(name)
        if type(module) is not _FastF32TensorProductSegmentedPolynomial:
            raise RuntimeError(f"FastF32 tensor-product replacement is missing at {name}")
        if module._fastf32_layer != layer:
            raise RuntimeError(f"tensor-product layer metadata changed at {name}")
        descriptor = pair_info.descriptor_ids[layer]
        channels = pair_info.channels_by_layer[layer]
        if module._fastf32_descriptor != descriptor or module._fastf32_channels != channels:
            raise RuntimeError(f"tensor-product descriptor metadata changed at {name}")
        spec = derive_and_validate_spec(
            module.segmented_polynomial,
            descriptor=descriptor,
            channels=channels,
        )
        if pair_info.pairs_per_cta_by_layer[layer] != pairs_per_cta_for_descriptor(
            spec.descriptor,
            spec.channels,
        ):
            raise RuntimeError(f"direct pair-VJP schedule changed at {name}")
    return info


def tensor_products_are_installed(model: nn.Module) -> bool:
    """Return whether the complete production TP marker is present."""
    return isinstance(
        getattr(model, _INSTALL_INFO_ATTRIBUTE, None),
        FastF32TensorProductInstallInfo,
    )


__all__ = (
    "FastF32TensorProductInstallInfo",
    "install_fastf32_tensor_products",
    "tensor_products_are_installed",
    "validate_fastf32_tensor_products",
)
