# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Automatic MACE FastF32 components selected from normalized model structure."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from nvalchemi_models.models.mace._kernels._registry import (
    get_backend_for_capability,
    supports_capability,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.mace.model import MACEModel
    from nvalchemi_models.models.mace.spec import MACESpec

_INSTALL_INFO_ATTRIBUTE = "_fastf32_mpa_install_info"
_COMPONENT_INFO_ATTRIBUTES = (
    "_fastf32_reciprocal_radial_install_info",
    "_fastf32_pair_vjp_install_info",
    "_fastf32_exact_k64_radial_install_info",
    "_fastf32_tensor_product_install_info",
    "_fastf32_reciprocal_features_install_info",
    "_fastf32_hidden_radial_install_info",
    "_fastf32_full_radial_install_info",
    "_fastf32_symmetric_contraction_install_info",
)
_BASE_INFO_ATTRIBUTES = (
    "_fastf32_install_info",
    "_fastf32_indexed_skip_install_info",
    "_fastf32_indexed_skip_install_token",
    "_fastf32_mace_spec",
)
_MPA0_CONFIG_REQUIREMENTS = {
    "num_interactions": 2,
    "correlation": 3,
    "num_radial_basis": 10,
    "radial_mlp_hidden_channels": (64, 64, 64),
    "distance_transform": "Agnesi",
}
_MPA0_RADIAL_WIDTHS = (
    (10, 64, 64, 64, 512),
    (10, 64, 64, 64, 1280),
)
_TENSOR_PRODUCT_DESCRIPTORS_BY_RADIAL_OUTPUT_WIDTHS = {
    (384, 384): ("simple_l3_c96", "simple_l3_c96"),
    (512, 1280): ("simple_l3_c128", "mixed_l3_c128"),
}
_MISSING = object()


@dataclass(frozen=True, slots=True)
class _FastF32MPACompatibility:
    """Result of one mutation-free architecture-specific compatibility check."""

    supported: bool
    mace_spec: MACESpec
    architecture: Literal["sm80", "sm90"] | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class _FastF32MPAInstallInfo:
    """Completion marker for one architecture-qualified, topology-independent stack."""

    backend: str
    mace_spec: MACESpec
    architecture: Literal["sm80", "sm90"]
    reciprocal_radial_backend: str
    pair_vjp_backend: str
    exact_k64_backend: str
    tensor_product_backend: str
    reciprocal_features_backend: str
    full_radial_backend: str | None
    hidden_radial_backend: str | None
    symmetric_contraction_backend: str | None
    i1_forward_backend: str
    pair_feature_weight_vjp_backend: str
    pair_feature_node_edge_vjp_backend: str


@dataclass(frozen=True, slots=True)
class _RootSlot:
    """One original C1 root retained only for an in-progress transaction."""

    name: str
    parent: nn.Module
    attribute: str
    source: nn.Module


@dataclass(frozen=True, slots=True)
class _ModelSnapshot:
    """Base-FastF32 state needed to prove or restore one atomic install."""

    roots: tuple[_RootSlot, ...]
    parameters: dict[str, nn.Parameter]
    buffers: dict[str, torch.Tensor]
    state: dict[str, torch.Tensor]
    modules: dict[str, nn.Module]
    training: dict[str, bool]
    inference_mode: object
    attributes: dict[str, object]


@dataclass(frozen=True, slots=True)
class _ComponentAPI:
    """Lazy component imports kept outside default and unsupported paths."""

    install_reciprocal: Callable[[Any], Any]
    validate_reciprocal: Callable[[Any], Any]
    install_pair_vjp: Callable[[Any], Any]
    validate_pair_vjp: Callable[[Any], Any]
    install_exact_k64: Callable[[Any], Any]
    validate_exact_k64: Callable[[Any], Any]
    install_tensor_products: Callable[[Any], Any]
    validate_tensor_products: Callable[[Any], Any]
    install_reciprocal_features: Callable[[Any], Any]
    validate_reciprocal_features: Callable[[Any], Any]
    install_full_radial: Callable[[Any], Any]
    validate_full_radial: Callable[[Any], Any]
    install_symmetric_contractions: Callable[[Any], Any]
    validate_symmetric_contractions: Callable[[Any], Any]


@dataclass(frozen=True, slots=True)
class _SM80ComponentAPI:
    """The complete C0-C4, direct-pair, and split-radial SM80 API."""

    install_reciprocal: Callable[[Any], Any]
    validate_reciprocal: Callable[[Any], Any]
    install_pair_vjp: Callable[[Any], Any]
    validate_pair_vjp: Callable[[Any], Any]
    install_exact_k64: Callable[[Any], Any]
    validate_exact_k64: Callable[[Any], Any]
    install_tensor_products: Callable[[Any], Any]
    validate_tensor_products: Callable[[Any], Any]
    install_reciprocal_features: Callable[[Any], Any]
    validate_reciprocal_features: Callable[[Any], Any]
    install_hidden_radial: Callable[[Any], Any]
    validate_hidden_radial: Callable[[Any], Any]


@dataclass(frozen=True, slots=True)
class _SM90ComponentRecords:
    """Install records for the complete SM90 MPA stack."""

    reciprocal: Any
    pair_vjp: Any
    exact_k64: Any
    tensor_products: Any
    reciprocal_features: Any
    full_radial: Any
    symmetric_contractions: Any


def _device_capability(model: MACEModel) -> tuple[int, int]:
    """Return the CUDA capability used by architecture-qualified components."""
    return torch.cuda.get_device_capability(model.device)


def _validate_base_fastf32(model: MACEModel) -> None:
    """Require a complete frozen base backend before considering extensions."""
    from nvalchemi_models.models.mace._backends.fastf32.base import fastf32_runtime_info
    from nvalchemi_models.models.mace.model import MACEModel

    if not isinstance(model, MACEModel):
        raise TypeError("model must be a MACEModel")
    if getattr(model, "inference_mode", None) != "fastf32":
        raise RuntimeError("MACE FastF32 extensions require installed optimized MACE packs")
    if model.training:
        raise RuntimeError("MACE FastF32 extensions require evaluation mode")
    if getattr(model, "model_dtype", None) != torch.float32:
        raise TypeError("MACE FastF32 extensions require a float32 model")
    if model.device.type != "cuda":
        raise ValueError("MACE FastF32 extensions require a CUDA model")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("MACE FastF32 extensions require frozen model parameters")
    if any(
        getattr(model, attribute, None) is not None
        for attribute in (
            _INSTALL_INFO_ATTRIBUTE,
            *_COMPONENT_INFO_ATTRIBUTES,
        )
    ):
        raise RuntimeError("MACE FastF32 extensions are already partially or completely installed")
    fastf32_runtime_info(model)


def _cheap_compatibility_reason(mace_spec: MACESpec) -> str | None:
    """Reject obvious non-MPA specs before importing the MPA extensions."""
    for name, expected in _MPA0_CONFIG_REQUIREMENTS.items():
        actual = getattr(mace_spec, name)
        if actual != expected:
            return f"MACESpec.{name} must be {expected!r}; got {actual!r}"
    if mace_spec.message_passing is None:
        return "MACESpec has no normalized MPA message-passing structure"
    if mace_spec.radial_mlp_widths != _MPA0_RADIAL_WIDTHS:
        return (
            f"MACESpec.radial_mlp_widths must be {_MPA0_RADIAL_WIDTHS!r}; "
            f"got {mace_spec.radial_mlp_widths!r}"
        )
    return None


def _expected_unsupported_reason(
    label: str,
    check: Callable[[], None],
    exception_type: type[Exception],
) -> str | None:
    """Translate only a component's explicit compatibility exception."""
    try:
        check()
    except exception_type as error:
        return f"{label}: {error}"
    return None


def _reciprocal_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect only the architecture-neutral C0+C1 source contracts."""
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs import (
        adapter as reciprocal,
    )

    checks = (
        (
            "radial embedding",
            lambda: reciprocal._validate_symmetric_radial_embedding(model),
        ),
        ("interaction topology", lambda: reciprocal._validate_interactions(model)),
    )
    for label, check in checks:
        reason = _expected_unsupported_reason(
            label,
            check,
            reciprocal._UnsupportedReciprocalRadialConfiguration,
        )
        if reason is not None:
            return reason

    named = dict(model.named_modules())
    for name, widths in zip(
        mace_spec.radial_mlp_module_names,
        mace_spec.radial_mlp_widths,
        strict=True,
    ):
        source = named.get(name)
        reason = _expected_unsupported_reason(
            name,
            lambda name=name, source=source, widths=widths: reciprocal._validate_plain_mlp(
                name,
                source,
                widths,
            ),
            reciprocal._UnsupportedReciprocalRadialConfiguration,
        )
        if reason is not None:
            return reason

    for name in mace_spec.tensor_product_module_names:
        source = named.get(name)
        reason = _expected_unsupported_reason(
            name,
            lambda name=name, source=source: reciprocal._validate_segmented_source(name, source),
            reciprocal._UnsupportedReciprocalRadialConfiguration,
        )
        if reason is not None:
            return reason
    return None


def _tensor_product_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect C0+C1 and match each live strict-FP32 descriptor structurally."""
    from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
        _UnsupportedPairVJPDescriptor,
        derive_and_validate_spec,
    )

    reason = _reciprocal_compatibility_reason(model, mace_spec)
    if reason is not None:
        return reason

    expected_descriptors = _TENSOR_PRODUCT_DESCRIPTORS_BY_RADIAL_OUTPUT_WIDTHS.get(
        mace_spec.radial_output_widths
    )
    if expected_descriptors is None:
        return (
            f"unsupported tensor-product radial output widths: {mace_spec.radial_output_widths!r}"
        )
    if len(mace_spec.tensor_product_module_names) != len(expected_descriptors):
        return (
            "MACESpec tensor-product count does not match the radial profile: "
            f"expected {len(expected_descriptors)}, got "
            f"{len(mace_spec.tensor_product_module_names)}"
        )

    named = dict(model.named_modules())
    for name, expected_descriptor in zip(
        mace_spec.tensor_product_module_names,
        expected_descriptors,
        strict=True,
    ):
        source = named.get(name)
        reason = _expected_unsupported_reason(
            f"{name} descriptor",
            lambda source=source, expected_descriptor=expected_descriptor: derive_and_validate_spec(
                source.segmented_polynomial,
                descriptor=expected_descriptor,
            ),
            _UnsupportedPairVJPDescriptor,
        )
        if reason is not None:
            return reason
    return None


def _exact_k64_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect both exact-K64 final radial projections without mutation."""
    from nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64 import adapter as exact_k64

    named = dict(model.named_modules())
    for name, output_width in zip(
        mace_spec.radial_projection_module_names,
        mace_spec.radial_output_widths,
        strict=True,
    ):
        source = named.get(name)
        reason = _expected_unsupported_reason(
            name,
            lambda name=name, output_width=output_width, source=source: (
                exact_k64._validate_plain_layer(name, source, output_width)
            ),
            exact_k64._UnsupportedExactK64Configuration,
        )
        if reason is not None:
            return reason
    return None


def _sm80_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect the complete SM80 C0-C4 and split-radial source contracts."""
    from nvalchemi_models.models.mace._backends.fastf32.radial.hidden_chain import (
        adapter as hidden_radial,
    )

    reason = _tensor_product_compatibility_reason(model, mace_spec)
    if reason is not None:
        return reason

    named = dict(model.named_modules())
    for name, output_width in zip(
        mace_spec.radial_mlp_module_names,
        mace_spec.radial_output_widths,
        strict=True,
    ):
        source = named.get(name)
        reason = _expected_unsupported_reason(
            f"{name} hidden layers",
            lambda name=name, source=source, output_width=output_width: (
                hidden_radial._validate_native_hidden_layers(name, source, output_width)
            ),
            hidden_radial._UnsupportedHiddenRadialConfiguration,
        )
        if reason is not None:
            return reason
    return _exact_k64_compatibility_reason(model, mace_spec)


def _symmetric_contraction_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect the two native cuEq product contractions without mutation."""
    from nvalchemi_models.models.mace._backends.fastf32.symmetric_contraction import (
        adapter as symmetric,
    )

    named = dict(model.named_modules())
    for layer, name in enumerate(mace_spec.symmetric_contraction_module_names):
        source = named.get(name)
        reason = _expected_unsupported_reason(
            name,
            lambda name=name, source=source, layer=layer: symmetric._validate_source(
                name,
                source,
                layer,
            ),
            symmetric._UnsupportedSymmetricContractionConfiguration,
        )
        if reason is not None:
            return reason
    return None


def _full_radial_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect descriptor-selected full-radial sources without mutation."""
    from nvalchemi_models.models.mace._backends.fastf32.radial.full_chain import (
        adapter as full_radial,
    )

    named = dict(model.named_modules())
    for name, widths in zip(
        mace_spec.radial_mlp_module_names,
        mace_spec.radial_mlp_widths,
        strict=True,
    ):
        source = named.get(name)
        reason = _expected_unsupported_reason(
            f"{name} hidden layers",
            lambda name=name, source=source, widths=widths: full_radial._validate_native_hidden_mlp(
                name, source, widths
            ),
            full_radial._UnsupportedFullRadialConfiguration,
        )
        if reason is not None:
            return reason
    return None


def _full_compatibility_reason(
    model: MACEModel,
    mace_spec: MACESpec,
) -> str | None:
    """Inspect every SM90 MPA source contract without constructing replacements."""
    reason = _tensor_product_compatibility_reason(model, mace_spec)
    if reason is not None:
        return reason

    reason = _full_radial_compatibility_reason(model, mace_spec)
    if reason is not None:
        return reason

    reason = _exact_k64_compatibility_reason(model, mace_spec)
    if reason is not None:
        return reason
    return _symmetric_contraction_compatibility_reason(model, mace_spec)


def _preflight_fastf32_mpa(
    model: MACEModel,
    mace_spec: MACESpec | None = None,
) -> _FastF32MPACompatibility:
    """Check one immutable MACE spec on the exact target architecture."""
    if mace_spec is None:
        mace_spec = getattr(model, "_fastf32_mace_spec", None)
    from nvalchemi_models.models.mace.spec import MACESpec as _MACESpec

    if not isinstance(mace_spec, _MACESpec):
        raise RuntimeError("MPA FastF32 preflight requires a MACESpec")
    _validate_base_fastf32(model)
    if getattr(model, "_fastf32_mace_spec", None) is not mace_spec:
        raise RuntimeError("MPA FastF32 preflight requires the pre-install MACESpec")
    capability = _device_capability(model)
    if not supports_capability(capability):
        return _FastF32MPACompatibility(
            supported=False,
            mace_spec=mace_spec,
            architecture=None,
            reason="the MPA FastF32 extensions require an exact SM80 or SM90 device",
        )
    architecture = get_backend_for_capability(capability).name
    reason = _cheap_compatibility_reason(mace_spec)
    if reason is None:
        reason = (
            _sm80_compatibility_reason(model, mace_spec)
            if architecture == "sm80"
            else _full_compatibility_reason(model, mace_spec)
        )
    return _FastF32MPACompatibility(
        supported=reason is None,
        mace_spec=mace_spec,
        architecture=architecture,
        reason=reason,
    )


def _sm80_component_api() -> _SM80ComponentAPI:
    """Import the complete SM80 C0-C4, pair-feature, and radial stack."""
    from nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64.adapter import (
        install_exact_k64_radial_projection,
        validate_exact_k64_radial_projection,
    )
    from nvalchemi_models.models.mace._backends.fastf32.radial.hidden_chain.adapter import (
        install_fastf32_hidden_radial_chain,
        validate_fastf32_hidden_radial_chain,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
        install_fastf32_reciprocal_radial,
        validate_fastf32_reciprocal_radial,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.features import (
        install_fastf32_reciprocal_features,
        validate_fastf32_reciprocal_features,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.pair_vjp.adapter import (
        install_fastf32_pair_vjp,
        validate_fastf32_pair_vjp,
    )
    from nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter import (
        install_fastf32_tensor_products,
        validate_fastf32_tensor_products,
    )

    return _SM80ComponentAPI(
        install_reciprocal=install_fastf32_reciprocal_radial,
        validate_reciprocal=validate_fastf32_reciprocal_radial,
        install_pair_vjp=install_fastf32_pair_vjp,
        validate_pair_vjp=validate_fastf32_pair_vjp,
        install_exact_k64=install_exact_k64_radial_projection,
        validate_exact_k64=validate_exact_k64_radial_projection,
        install_tensor_products=install_fastf32_tensor_products,
        validate_tensor_products=validate_fastf32_tensor_products,
        install_reciprocal_features=install_fastf32_reciprocal_features,
        validate_reciprocal_features=validate_fastf32_reciprocal_features,
        install_hidden_radial=install_fastf32_hidden_radial_chain,
        validate_hidden_radial=validate_fastf32_hidden_radial_chain,
    )


def _component_api() -> _ComponentAPI:
    """Import implementation modules only for a positively screened model."""
    from nvalchemi_models.models.mace._backends.fastf32.radial.exact_k64.adapter import (
        install_exact_k64_radial_projection,
        validate_exact_k64_radial_projection,
    )
    from nvalchemi_models.models.mace._backends.fastf32.radial.full_chain.adapter import (
        install_fastf32_full_radial_chain,
        validate_fastf32_full_radial_chain,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
        install_fastf32_reciprocal_radial,
        validate_fastf32_reciprocal_radial,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.features import (
        install_fastf32_reciprocal_features,
        validate_fastf32_reciprocal_features,
    )
    from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.pair_vjp.adapter import (
        install_fastf32_pair_vjp,
        validate_fastf32_pair_vjp,
    )
    from nvalchemi_models.models.mace._backends.fastf32.symmetric_contraction.adapter import (
        install_fastf32_symmetric_contractions,
        validate_fastf32_symmetric_contractions,
    )
    from nvalchemi_models.models.mace._backends.fastf32.tensor_product.adapter import (
        install_fastf32_tensor_products,
        validate_fastf32_tensor_products,
    )

    return _ComponentAPI(
        install_reciprocal=install_fastf32_reciprocal_radial,
        validate_reciprocal=validate_fastf32_reciprocal_radial,
        install_pair_vjp=install_fastf32_pair_vjp,
        validate_pair_vjp=validate_fastf32_pair_vjp,
        install_exact_k64=install_exact_k64_radial_projection,
        validate_exact_k64=validate_exact_k64_radial_projection,
        install_tensor_products=install_fastf32_tensor_products,
        validate_tensor_products=validate_fastf32_tensor_products,
        install_reciprocal_features=install_fastf32_reciprocal_features,
        validate_reciprocal_features=validate_fastf32_reciprocal_features,
        install_full_radial=install_fastf32_full_radial_chain,
        validate_full_radial=validate_fastf32_full_radial_chain,
        install_symmetric_contractions=install_fastf32_symmetric_contractions,
        validate_symmetric_contractions=validate_fastf32_symmetric_contractions,
    )


def _install_and_validate_sm90_components(
    model: MACEModel,
    api: _ComponentAPI,
) -> _SM90ComponentRecords:
    """Install and validate the seven components of the SM90 MPA stack."""
    reciprocal = api.install_reciprocal(model)
    pair_vjp = api.install_pair_vjp(model)
    exact_k64 = api.install_exact_k64(model)
    tensor_products = api.install_tensor_products(model)
    reciprocal_features = api.install_reciprocal_features(model)
    full_radial = api.install_full_radial(model)
    symmetric_contractions = api.install_symmetric_contractions(model)

    if api.validate_reciprocal(model) is not reciprocal:
        raise RuntimeError("reciprocal radial validation returned another install record")
    if api.validate_pair_vjp(model) is not pair_vjp:
        raise RuntimeError("direct pair-VJP validation returned another install record")
    if api.validate_exact_k64(model) is not exact_k64:
        raise RuntimeError("exact-K64 validation returned another install record")
    if api.validate_tensor_products(model) is not tensor_products:
        raise RuntimeError("tensor-product validation returned another install record")
    if api.validate_reciprocal_features(model) is not reciprocal_features:
        raise RuntimeError("reciprocal-feature validation returned another install record")
    if api.validate_full_radial(model) is not full_radial:
        raise RuntimeError("full-radial validation returned another install record")
    if api.validate_symmetric_contractions(model) is not symmetric_contractions:
        raise RuntimeError("symmetric-contraction validation returned another install record")

    return _SM90ComponentRecords(
        reciprocal=reciprocal,
        pair_vjp=pair_vjp,
        exact_k64=exact_k64,
        tensor_products=tensor_products,
        reciprocal_features=reciprocal_features,
        full_radial=full_radial,
        symmetric_contractions=symmetric_contractions,
    )


def _capture_snapshot(model: MACEModel, mace_spec: MACESpec) -> _ModelSnapshot:
    """Capture exact base state without retaining it after installation returns."""
    roots: list[_RootSlot] = []
    for name in mace_spec.transaction_root_module_names:
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        source = getattr(parent, attribute)
        if not isinstance(source, nn.Module):
            raise RuntimeError(f"expected a module at {name}")
        roots.append(_RootSlot(name, parent, attribute, source))
    modules = dict(model.named_modules())
    attributes = {
        name: getattr(model, name, _MISSING)
        for name in (
            *_BASE_INFO_ATTRIBUTES,
            *_COMPONENT_INFO_ATTRIBUTES,
            _INSTALL_INFO_ATTRIBUTE,
        )
    }
    return _ModelSnapshot(
        roots=tuple(roots),
        parameters=dict(model.named_parameters()),
        buffers=dict(model.named_buffers()),
        state=dict(model.state_dict(keep_vars=True)),
        modules=modules,
        training={name: module.training for name, module in modules.items()},
        inference_mode=getattr(model, "inference_mode", _MISSING),
        attributes=attributes,
    )


def _restore_attribute(model: MACEModel, name: str, previous: object) -> None:
    if previous is _MISSING:
        if hasattr(model, name):
            object.__delattr__(model, name)
    else:
        object.__setattr__(model, name, previous)


def _restore_snapshot(model: MACEModel, snapshot: _ModelSnapshot) -> None:
    """Restore the exact base model after any positive-preflight failure."""
    for root in reversed(snapshot.roots):
        setattr(root.parent, root.attribute, root.source)
    for name, previous in snapshot.attributes.items():
        _restore_attribute(model, name, previous)
    _restore_attribute(model, "inference_mode", snapshot.inference_mode)
    _assert_exact_snapshot(model, snapshot)


def _same_named_objects(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return actual.keys() == expected.keys() and all(
        actual[name] is value for name, value in expected.items()
    )


def _assert_exact_snapshot(model: MACEModel, snapshot: _ModelSnapshot) -> None:
    """Prove rollback recovered the exact pre-extension model identities."""
    if not _same_named_objects(dict(model.named_parameters()), snapshot.parameters):
        raise RuntimeError("MACE FastF32 rollback did not restore parameter identities")
    if not _same_named_objects(dict(model.named_buffers()), snapshot.buffers):
        raise RuntimeError("MACE FastF32 rollback did not restore buffer identities")
    if not _same_named_objects(dict(model.state_dict(keep_vars=True)), snapshot.state):
        raise RuntimeError("MACE FastF32 rollback did not restore checkpoint state")
    modules = dict(model.named_modules())
    if not _same_named_objects(modules, snapshot.modules):
        raise RuntimeError("MACE FastF32 rollback did not restore the base module tree")
    if {name: module.training for name, module in modules.items()} != snapshot.training:
        raise RuntimeError("MACE FastF32 rollback did not restore module training flags")
    if getattr(model, "inference_mode", _MISSING) != snapshot.inference_mode:
        raise RuntimeError("MACE FastF32 rollback did not restore inference mode")
    for name, previous in snapshot.attributes.items():
        if getattr(model, name, _MISSING) is not previous:
            raise RuntimeError(f"MACE FastF32 rollback did not restore {name}")


def _assert_base_state_preserved(model: MACEModel, snapshot: _ModelSnapshot) -> None:
    """Ensure successful extension installation changed no checkpoint tensor state."""
    if not _same_named_objects(dict(model.named_parameters()), snapshot.parameters):
        raise RuntimeError("MACE FastF32 installation changed parameter identities")
    if not _same_named_objects(dict(model.named_buffers()), snapshot.buffers):
        raise RuntimeError("MACE FastF32 installation changed buffer identities")
    if not _same_named_objects(dict(model.state_dict(keep_vars=True)), snapshot.state):
        raise RuntimeError("MACE FastF32 installation changed checkpoint state")
    if getattr(model, "inference_mode", _MISSING) != snapshot.inference_mode:
        raise RuntimeError("MACE FastF32 installation changed inference mode")
    for name in _BASE_INFO_ATTRIBUTES:
        if getattr(model, name, _MISSING) is not snapshot.attributes[name]:
            raise RuntimeError(f"MACE FastF32 installation changed base state {name}")


def _install_fastf32_mpa_if_compatible(
    model: MACEModel,
    *,
    mace_spec: MACESpec | None = None,
) -> _FastF32MPAInstallInfo | None:
    """Atomically install the spec-qualified stack or retain base FastF32."""
    if mace_spec is None:
        mace_spec = getattr(model, "_fastf32_mace_spec", None)
    from nvalchemi_models.models.mace.spec import MACESpec as _MACESpec

    if not isinstance(mace_spec, _MACESpec):
        raise RuntimeError("MPA FastF32 installation requires a MACESpec")
    if getattr(model, "_fastf32_mace_spec", None) is not mace_spec:
        raise RuntimeError("MPA FastF32 installation received a stale MACESpec")
    compatibility = _preflight_fastf32_mpa(model)
    if compatibility.mace_spec is not mace_spec:
        raise RuntimeError("MPA FastF32 preflight returned another MACESpec")
    if not compatibility.supported:
        return None
    if compatibility.architecture not in ("sm80", "sm90"):
        raise RuntimeError("a supported MACE FastF32 spec has no target architecture")

    snapshot = _capture_snapshot(model, compatibility.mace_spec)
    try:
        if compatibility.architecture == "sm80":
            api = _sm80_component_api()
            reciprocal_info = api.install_reciprocal(model)
            pair_vjp_info = api.install_pair_vjp(model)
            exact_k64_info = api.install_exact_k64(model)
            tensor_product_info = api.install_tensor_products(model)
            reciprocal_features_info = api.install_reciprocal_features(model)
            hidden_radial_info = api.install_hidden_radial(model)
            if api.validate_reciprocal(model) is not reciprocal_info:
                raise RuntimeError("reciprocal radial validation returned another install record")
            if api.validate_pair_vjp(model) is not pair_vjp_info:
                raise RuntimeError("direct pair-VJP validation returned another install record")
            if api.validate_exact_k64(model) is not exact_k64_info:
                raise RuntimeError("exact-K64 validation returned another install record")
            if api.validate_tensor_products(model) is not tensor_product_info:
                raise RuntimeError("tensor-product validation returned another install record")
            if api.validate_reciprocal_features(model) is not reciprocal_features_info:
                raise RuntimeError("reciprocal-feature validation returned another install record")
            if api.validate_hidden_radial(model) is not hidden_radial_info:
                raise RuntimeError("hidden-radial validation returned another install record")
            _assert_base_state_preserved(model, snapshot)
            info = _FastF32MPAInstallInfo(
                backend="mace_mpa_fastf32",
                mace_spec=compatibility.mace_spec,
                architecture=compatibility.architecture,
                reciprocal_radial_backend=reciprocal_info.backend,
                pair_vjp_backend=pair_vjp_info.backend,
                exact_k64_backend=exact_k64_info.backend,
                tensor_product_backend=tensor_product_info.backend,
                reciprocal_features_backend=reciprocal_features_info.backend,
                full_radial_backend=None,
                hidden_radial_backend=hidden_radial_info.backend,
                symmetric_contraction_backend=None,
                i1_forward_backend=reciprocal_features_info.i1_forward_backend,
                pair_feature_weight_vjp_backend=(
                    reciprocal_features_info.pair_feature_weight_vjp_backend
                ),
                pair_feature_node_edge_vjp_backend=(
                    reciprocal_features_info.pair_feature_node_edge_vjp_backend
                ),
            )
            object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
            return info

        components = _install_and_validate_sm90_components(model, _component_api())
        _assert_base_state_preserved(model, snapshot)

        info = _FastF32MPAInstallInfo(
            backend="mace_mpa_fastf32",
            mace_spec=compatibility.mace_spec,
            architecture=compatibility.architecture,
            reciprocal_radial_backend=components.reciprocal.backend,
            pair_vjp_backend=components.pair_vjp.backend,
            exact_k64_backend=components.exact_k64.backend,
            tensor_product_backend=components.tensor_products.backend,
            reciprocal_features_backend=components.reciprocal_features.backend,
            full_radial_backend=components.full_radial.backend,
            hidden_radial_backend=None,
            symmetric_contraction_backend=components.symmetric_contractions.backend,
            i1_forward_backend=components.reciprocal_features.i1_forward_backend,
            pair_feature_weight_vjp_backend=(
                components.reciprocal_features.pair_feature_weight_vjp_backend
            ),
            pair_feature_node_edge_vjp_backend=(
                components.reciprocal_features.pair_feature_node_edge_vjp_backend
            ),
        )
        object.__setattr__(model, _INSTALL_INFO_ATTRIBUTE, info)
        return info
    # Components may already be attached when cancellation arrives. Restore
    # even for KeyboardInterrupt/SystemExit, then immediately re-raise.
    except BaseException:
        try:
            _restore_snapshot(model, snapshot)
        except BaseException as rollback_error:
            raise RuntimeError(
                "MPA FastF32 installation failed and exact base rollback also failed"
            ) from rollback_error
        raise


def _fastf32_mpa_is_installed(model: nn.Module) -> bool:
    """Return whether an architecture-qualified automatic MPA stack is installed."""
    return isinstance(getattr(model, _INSTALL_INFO_ATTRIBUTE, None), _FastF32MPAInstallInfo)


__all__: tuple[str, ...] = ()
