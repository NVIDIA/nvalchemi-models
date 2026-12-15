# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptor-qualified MACE adapter for direct reciprocal edge features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    _PairRowsFullyConnectedNet,
    validate_fastf32_reciprocal_radial,
)
from nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter import (
    _FastF32TensorProductSegmentedPolynomial,
    _load_pair_feature_ops,
    _load_sm90_fused_i1_forward,
    validate_fastf32_tensor_products,
)
from nvalchemi_models.models.mace._kernels.tensor_product.reciprocal_features import (
    PAIR_FEATURE_FORWARD_BACKEND,
    PAIR_FEATURE_NODE_EDGE_VJP_BACKEND,
    PAIR_FEATURE_WEIGHT_VJP_BACKEND,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel

_INSTALL_INFO_ATTRIBUTE = "_fastf32_reciprocal_features_install_info"
_MISSING = object()


@dataclass(frozen=True, slots=True)
class FastF32ReciprocalFeaturesInstallInfo:
    """Static installation record containing no graph or topology state."""

    backend: str
    layout: str
    radial_module_names: tuple[str, ...]
    tensor_product_module_names: tuple[str, ...]
    direct_pair_features: bool = True
    topology_inputs: tuple[str, ...] = ()
    i1_forward_backend: str = PAIR_FEATURE_FORWARD_BACKEND
    pair_feature_weight_vjp_backend: str = PAIR_FEATURE_WEIGHT_VJP_BACKEND
    pair_feature_node_edge_vjp_backend: str = PAIR_FEATURE_NODE_EDGE_VJP_BACKEND


def _device_capability(model: MACEModel) -> tuple[int, int]:
    """Return the exact architecture selecting the interaction-1 schedule."""
    return torch.cuda.get_device_capability(model.device)


def _prepare_pair_feature_ops(
    model: MACEModel,
    tensor_product_modules: tuple[_FastF32TensorProductSegmentedPolynomial, ...],
) -> tuple[str, bool]:
    """Load pair kernels and select I1 fusion from the live layer descriptor."""
    capability = _device_capability(model)
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError("direct reciprocal features require exact SM80 or SM90")
    _load_pair_feature_ops()
    use_fused_i1 = (
        capability == (9, 0)
        and len(tensor_product_modules) > 1
        and tensor_product_modules[1]._fastf32_descriptor == "mixed_l3_c128"
    )
    if not use_fused_i1:
        return PAIR_FEATURE_FORWARD_BACKEND, False

    _load_sm90_fused_i1_forward()
    from nvalchemi_models.models.mace._kernels.tensor_product.i1_fused import (
        FORWARD_BACKEND,
    )

    return FORWARD_BACKEND, True


def _restore_attribute(module: object, name: str, previous: object) -> None:
    if previous is _MISSING:
        if hasattr(module, name):
            object.__delattr__(module, name)
    else:
        object.__setattr__(module, name, previous)


def install_fastf32_reciprocal_features(
    model: MACEModel,
) -> FastF32ReciprocalFeaturesInstallInfo:
    """Make both radial and tensor-product wrappers consume exact ``P`` rows."""
    if getattr(model, _INSTALL_INFO_ATTRIBUTE, None) is not None:
        raise RuntimeError("MACE reciprocal features are already installed")
    reciprocal_info = validate_fastf32_reciprocal_radial(model)
    tensor_product_info = validate_fastf32_tensor_products(model)
    radial_names = reciprocal_info.mlp_module_names
    tensor_product_names = reciprocal_info.segmented_module_names
    if tensor_product_info.module_names != tensor_product_names:
        raise RuntimeError("tensor-product targets differ from reciprocal-radial targets")
    radial_modules = tuple(model.get_submodule(name) for name in radial_names)
    tensor_product_modules = tuple(model.get_submodule(name) for name in tensor_product_names)
    for name, module in zip(radial_names, radial_modules, strict=True):
        if type(module) is not _PairRowsFullyConnectedNet:
            raise RuntimeError(f"unexpected reciprocal radial wrapper at {name}")
    for name, module in zip(tensor_product_names, tensor_product_modules, strict=True):
        if type(module) is not _FastF32TensorProductSegmentedPolynomial:
            raise RuntimeError(f"unexpected tensor-product wrapper at {name}")
    i1_forward_backend, use_fused_i1 = _prepare_pair_feature_ops(
        model,
        tensor_product_modules,
    )
    info = FastF32ReciprocalFeaturesInstallInfo(
        backend="mace_pair_major_direct_reciprocal_features",
        layout="[forward P][reverse P]",
        radial_module_names=radial_names,
        tensor_product_module_names=tensor_product_names,
        i1_forward_backend=i1_forward_backend,
    )
    info_before = getattr(model, _INSTALL_INFO_ATTRIBUTE, _MISSING)
    previous_attributes: list[tuple[object, str, object]] = []
    try:
        for module in (*radial_modules, *tensor_product_modules):
            name = "_fastf32_direct_pair_features"
            previous_attributes.append((module, name, getattr(module, name, _MISSING)))
            object.__setattr__(module, name, True)
        for layer, module in enumerate(tensor_product_modules):
            name = "_fastf32_use_fused_i1_forward"
            previous_attributes.append((module, name, getattr(module, name, _MISSING)))
            object.__setattr__(module, name, use_fused_i1 and layer == 1)
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
        return validate_fastf32_reciprocal_features(model)
    except BaseException:
        for module, name, previous in reversed(previous_attributes):
            _restore_attribute(module, name, previous)
        _restore_attribute(model, _INSTALL_INFO_ATTRIBUTE, info_before)
        raise


def validate_fastf32_reciprocal_features(
    model: MACEModel,
) -> FastF32ReciprocalFeaturesInstallInfo:
    """Validate direct-pair activation without inspecting a live graph."""
    info = getattr(model, _INSTALL_INFO_ATTRIBUTE, None)
    if not isinstance(info, FastF32ReciprocalFeaturesInstallInfo):
        raise RuntimeError("MACE reciprocal features are not completely installed")
    reciprocal_info = validate_fastf32_reciprocal_radial(model)
    tensor_product_info = validate_fastf32_tensor_products(model)
    radial_names = reciprocal_info.mlp_module_names
    tensor_product_names = reciprocal_info.segmented_module_names
    if tensor_product_info.module_names != tensor_product_names:
        raise RuntimeError("tensor-product targets differ from reciprocal-radial targets")
    tensor_product_modules = tuple(model.get_submodule(name) for name in tensor_product_names)
    for name, module in zip(tensor_product_names, tensor_product_modules, strict=True):
        if type(module) is not _FastF32TensorProductSegmentedPolynomial:
            raise RuntimeError(f"unexpected tensor-product wrapper at {name}")
    i1_forward_backend, use_fused_i1 = _prepare_pair_feature_ops(
        model,
        tensor_product_modules,
    )
    if (
        info.backend != "mace_pair_major_direct_reciprocal_features"
        or info.layout != "[forward P][reverse P]"
        or info.direct_pair_features is not True
        or info.topology_inputs != ()
        or info.radial_module_names != radial_names
        or info.tensor_product_module_names != tensor_product_names
        or info.i1_forward_backend != i1_forward_backend
        or info.pair_feature_weight_vjp_backend != PAIR_FEATURE_WEIGHT_VJP_BACKEND
        or info.pair_feature_node_edge_vjp_backend != PAIR_FEATURE_NODE_EDGE_VJP_BACKEND
    ):
        raise RuntimeError("the direct-pair tensor-product record changed")
    for name in radial_names:
        module = model.get_submodule(name)
        if not isinstance(module, _PairRowsFullyConnectedNet) or not getattr(
            module, "_fastf32_direct_pair_features", False
        ):
            raise RuntimeError(f"direct reciprocal radial activation changed at {name}")
    for layer, (name, module) in enumerate(
        zip(tensor_product_names, tensor_product_modules, strict=True)
    ):
        if not getattr(module, "_fastf32_direct_pair_features", False):
            raise RuntimeError(f"direct tensor-product activation changed at {name}")
        expected_fused = use_fused_i1 and layer == 1
        if getattr(module, "_fastf32_use_fused_i1_forward", False) is not expected_fused:
            raise RuntimeError(f"pair-feature forward selection changed at {name}")
    return info


def reciprocal_features_are_installed(model: object) -> bool:
    """Return whether direct reciprocal features have a complete marker."""
    return isinstance(
        getattr(model, _INSTALL_INFO_ATTRIBUTE, None),
        FastF32ReciprocalFeaturesInstallInfo,
    )


__all__ = (
    "FastF32ReciprocalFeaturesInstallInfo",
    "install_fastf32_reciprocal_features",
    "reciprocal_features_are_installed",
    "validate_fastf32_reciprocal_features",
)
