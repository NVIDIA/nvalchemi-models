# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable coordination data for one loaded native MACE model.

``MACEConfig`` records serialized checkpoint settings. ``MACESpec`` records
normalized model structure after the native modules have been built. It owns
no tensors, module references, CUDA target, or per-system graph state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


class MACESpecError(RuntimeError):
    """The loaded model cannot be represented by the base MACE spec schema."""


@dataclass(frozen=True, slots=True)
class MACEMessagePassingSpec:
    """Normalized interaction/product structure used by specialized backends."""

    radial_mlp_module_names: tuple[str, ...]
    radial_projection_module_names: tuple[str, ...]
    tensor_product_module_names: tuple[str, ...]
    symmetric_contraction_module_names: tuple[str, ...]
    radial_mlp_widths: tuple[tuple[int, ...], ...]

    @property
    def radial_output_widths(self) -> tuple[int, ...]:
        """Return the final output width of every interaction radial MLP."""
        return tuple(widths[-1] for widths in self.radial_mlp_widths)

    @property
    def transaction_root_module_names(self) -> tuple[str, ...]:
        """Return roots a specialized backend may replace transactionally."""
        return (
            *self.radial_mlp_module_names,
            *self.tensor_product_module_names,
            *self.symmetric_contraction_module_names,
        )


@dataclass(frozen=True, slots=True)
class MACESpec:
    """Device- and system-independent coordination data for one loaded model.

    This first layer centralizes stable configuration, module ownership, and
    target paths. Each operation still validates its detailed irreps and
    polynomial descriptor before installing an optimized implementation.
    """

    model_dtype: str
    cueq_layout: str
    atomic_numbers: tuple[int, ...]
    hidden_irreps: str
    num_interactions: int
    correlation: int
    num_radial_basis: int
    radial_mlp_hidden_channels: tuple[int, ...]
    distance_transform: str
    interaction_module_types: tuple[str, ...]
    product_module_types: tuple[str, ...]
    shared_linear_module_names: tuple[str, ...]
    shared_linear_roles: tuple[str, ...]
    indexed_skip_module_names: tuple[str, ...]
    message_passing: MACEMessagePassingSpec | None

    @property
    def radial_mlp_module_names(self) -> tuple[str, ...]:
        """Return normalized radial MLP paths, if that structure is available."""
        return () if self.message_passing is None else self.message_passing.radial_mlp_module_names

    @property
    def radial_projection_module_names(self) -> tuple[str, ...]:
        """Return normalized final radial projection paths."""
        return (
            ()
            if self.message_passing is None
            else self.message_passing.radial_projection_module_names
        )

    @property
    def tensor_product_module_names(self) -> tuple[str, ...]:
        """Return normalized interaction tensor-product paths."""
        return (
            () if self.message_passing is None else self.message_passing.tensor_product_module_names
        )

    @property
    def symmetric_contraction_module_names(self) -> tuple[str, ...]:
        """Return normalized product contraction paths."""
        return (
            ()
            if self.message_passing is None
            else self.message_passing.symmetric_contraction_module_names
        )

    @property
    def radial_mlp_widths(self) -> tuple[tuple[int, ...], ...]:
        """Return normalized radial MLP widths."""
        return () if self.message_passing is None else self.message_passing.radial_mlp_widths

    @property
    def radial_output_widths(self) -> tuple[int, ...]:
        """Return the final output width of every normalized radial MLP."""
        return () if self.message_passing is None else self.message_passing.radial_output_widths

    @property
    def transaction_root_module_names(self) -> tuple[str, ...]:
        """Return normalized roots a specialized backend may replace."""
        return (
            ()
            if self.message_passing is None
            else self.message_passing.transaction_root_module_names
        )


_MISSING = object()


def _qualified_type_name(value: object) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MACESpecError(f"{label} must be a positive integer; got {value!r}")
    return value


def _positive_int_tuple(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list | tuple) or not value:
        raise MACESpecError(f"{label} must be a non-empty integer sequence; got {value!r}")
    return tuple(_positive_int(item, f"{label}[{index}]") for index, item in enumerate(value))


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MACESpecError(f"{label} must be a non-empty string; got {value!r}")
    return value


def _submodule(model: nn.Module, name: str) -> nn.Module:
    try:
        module = model.get_submodule(name)
    except (AttributeError, KeyError) as error:
        raise MACESpecError(f"the loaded MACE model is missing module {name}") from error
    return module


def _derive_message_passing_spec(
    model: nn.Module,
    *,
    num_interactions: int,
    num_radial_basis: int,
) -> MACEMessagePassingSpec | None:
    """Return normalized specialized structure, or ``None`` when unavailable."""
    radial_names = tuple(
        f"interactions.{index}.conv_tp_weights" for index in range(num_interactions)
    )
    tensor_product_names = tuple(
        f"interactions.{index}.conv_tp.segmented_polynomial" for index in range(num_interactions)
    )
    symmetric_names = tuple(
        f"products.{index}.symmetric_contractions" for index in range(num_interactions)
    )
    radial_widths: list[tuple[int, ...]] = []
    radial_projection_names: list[str] = []
    try:
        for name in (*tensor_product_names, *symmetric_names):
            _submodule(model, name)
        for name in radial_names:
            module = _submodule(model, name)
            widths = _positive_int_tuple(getattr(module, "hs", _MISSING), f"{name}.hs")
            if len(widths) < 2:
                raise MACESpecError(f"{name}.hs must describe at least one linear layer")
            if widths[0] != num_radial_basis:
                raise MACESpecError(
                    f"{name}.hs begins with {widths[0]}, not config.num_radial_basis={num_radial_basis}"
                )
            projection_name = f"{name}.layer{len(widths) - 2}"
            _submodule(model, projection_name)
            radial_widths.append(widths)
            radial_projection_names.append(projection_name)
    except MACESpecError:
        return None

    return MACEMessagePassingSpec(
        radial_mlp_module_names=radial_names,
        radial_projection_module_names=tuple(radial_projection_names),
        tensor_product_module_names=tensor_product_names,
        symmetric_contraction_module_names=symmetric_names,
        radial_mlp_widths=tuple(radial_widths),
    )


def derive_mace_spec(model: nn.Module) -> MACESpec:
    """Inspect one untouched loaded model and return immutable structural facts.

    The derivation reads checkpoint-static configuration and module metadata
    only. It never reads atom rows, edge rows, neighbor lists, or predictor
    bindings. A model that lacks the normalized specialized structure still
    receives a base spec with ``message_passing=None``.
    """
    config = getattr(model, "config", None)
    if config is None:
        raise MACESpecError("the loaded MACE model has no config")

    num_interactions = _positive_int(
        getattr(config, "num_interactions", _MISSING),
        "config.num_interactions",
    )
    num_radial_basis = _positive_int(
        getattr(config, "num_radial_basis", _MISSING),
        "config.num_radial_basis",
    )
    correlation = _positive_int(
        getattr(config, "correlation", _MISSING),
        "config.correlation",
    )
    radial_mlp_hidden_channels = _positive_int_tuple(
        getattr(config, "radial_mlp_hidden_channels", _MISSING),
        "config.radial_mlp_hidden_channels",
    )
    atomic_numbers = _positive_int_tuple(
        getattr(config, "atomic_numbers", _MISSING),
        "config.atomic_numbers",
    )
    if len(set(atomic_numbers)) != len(atomic_numbers):
        raise MACESpecError("config.atomic_numbers must be unique")
    if tuple(sorted(atomic_numbers)) != atomic_numbers:
        raise MACESpecError("config.atomic_numbers must be sorted ascending")

    hidden_irreps = _string(
        getattr(config, "hidden_irreps", _MISSING),
        "config.hidden_irreps",
    )
    distance_transform = _string(
        getattr(config, "distance_transform", _MISSING),
        "config.distance_transform",
    )
    actual_dtype = getattr(model, "model_dtype", _MISSING)
    if actual_dtype is _MISSING:
        raise MACESpecError("the loaded MACE model has no dtype metadata")
    model_dtype = str(actual_dtype).removeprefix("torch.")
    if not model_dtype:
        raise MACESpecError("the loaded MACE model has empty dtype metadata")
    cueq_layout = _string(
        getattr(getattr(model, "cueq_config", None), "layout_str", _MISSING),
        "cueq_config.layout_str",
    )

    interactions = tuple(getattr(model, "interactions", ()))
    products = tuple(getattr(model, "products", ()))
    if len(interactions) != num_interactions:
        raise MACESpecError(
            "the interaction module count does not match config.num_interactions: "
            f"{len(interactions)} != {num_interactions}"
        )
    if len(products) != num_interactions:
        raise MACESpecError(
            "the product module count does not match config.num_interactions: "
            f"{len(products)} != {num_interactions}"
        )

    indexed_names = tuple(f"interactions.{index}.skip_tp" for index in range(num_interactions))
    shared_names = (
        *(f"interactions.{index}.linear" for index in range(num_interactions)),
        *(f"interactions.{index}.linear_up" for index in range(num_interactions)),
        *(f"products.{index}.linear" for index in range(num_interactions)),
    )
    shared_roles = (
        *("main" for _ in range(num_interactions)),
        *("auxiliary" for _ in range(2 * num_interactions)),
    )
    for name in (*shared_names, *indexed_names):
        _submodule(model, name)

    return MACESpec(
        model_dtype=model_dtype,
        cueq_layout=cueq_layout,
        atomic_numbers=atomic_numbers,
        hidden_irreps=hidden_irreps,
        num_interactions=num_interactions,
        correlation=correlation,
        num_radial_basis=num_radial_basis,
        radial_mlp_hidden_channels=radial_mlp_hidden_channels,
        distance_transform=distance_transform,
        interaction_module_types=tuple(_qualified_type_name(item) for item in interactions),
        product_module_types=tuple(_qualified_type_name(item) for item in products),
        shared_linear_module_names=tuple(shared_names),
        shared_linear_roles=tuple(shared_roles),
        indexed_skip_module_names=indexed_names,
        message_passing=_derive_message_passing_spec(
            model,
            num_interactions=num_interactions,
            num_radial_basis=num_radial_basis,
        ),
    )


__all__ = (
    "MACEMessagePassingSpec",
    "MACESpec",
    "MACESpecError",
    "derive_mace_spec",
)
