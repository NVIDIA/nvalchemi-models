# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical MACE uniform-polynomial descriptors used by the direct pair VJP.

The CuTe launch table is derived from the installed cuEquivariance descriptor,
then compared path-for-path with these locked checkpoint contracts.  This keeps
the custom derivative honest: a descriptor upgrade fails installation instead
of silently applying the old derivative to new model algebra.

The descriptor identity belongs to the algebra and channel width, not to a
model's interaction ordinal.  Thus two interactions with the same live cuEq
descriptor share one compiled C2 artifact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

_OUTER_MODULE = "cuequivariance_torch.primitives.segmented_polynomial"
_OUTER_CLASS = "SegmentedPolynomial"
_INNER_MODULE = "cuequivariance_torch.primitives.segmented_polynomial_uniform_1d"
_INNER_CLASS = "SegmentedPolynomialFromUniform1dJit"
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


class _UnsupportedPairVJPDescriptor(RuntimeError):
    """Expected mismatch against the canonical direct-VJP descriptors."""


@dataclass(frozen=True, slots=True)
class UniformPath:
    """One scalar path through weight, node, edge, and output segments."""

    weight: int
    node: int
    edge: int
    output: int
    coefficient: float


@dataclass(frozen=True, slots=True)
class UniformPathAlgebra:
    """Channel-independent scalar-path algebra for one uniform polynomial."""

    identity: str
    weight_segments: int
    node_segments: int
    edge_segments: int
    output_segments: int
    paths: tuple[UniformPath, ...]


@dataclass(frozen=True, slots=True)
class UniformPathSpec:
    """Canonical descriptor: one algebra instantiated at one channel width."""

    descriptor: str
    channels: int
    algebra: UniformPathAlgebra
    legacy_layer: int

    @property
    def layer(self) -> int:
        """Return the historical MPA lookup index for compatibility only."""
        return self.legacy_layer

    @property
    def weight_segments(self) -> int:
        """Return the number of radial-weight segments."""
        return self.algebra.weight_segments

    @property
    def node_segments(self) -> int:
        """Return the number of node-feature segments."""
        return self.algebra.node_segments

    @property
    def edge_segments(self) -> int:
        """Return the number of scalar edge-feature segments."""
        return self.algebra.edge_segments

    @property
    def output_segments(self) -> int:
        """Return the number of output-adjoint segments."""
        return self.algebra.output_segments

    @property
    def paths(self) -> tuple[UniformPath, ...]:
        """Return the descriptor's shared scalar paths."""
        return self.algebra.paths

    @property
    def weight_width(self) -> int:
        """Flattened pair-weight width."""
        return self.weight_segments * self.channels

    @property
    def node_width(self) -> int:
        """Flattened node-feature width."""
        return self.node_segments * self.channels

    @property
    def edge_width(self) -> int:
        """Flattened scalar edge-feature width."""
        return self.edge_segments

    @property
    def output_width(self) -> int:
        """Flattened output/adjoint width."""
        return self.output_segments * self.channels


_LAYER0_PATHS = tuple(
    UniformPath(weight, 0, edge, edge, 1.0)
    for weight, edges in ((0, (0,)), (1, range(1, 4)), (2, range(4, 9)), (3, range(9, 16)))
    for edge in edges
)

_LAYER1_RAW = (
    (0, 0, 0, 0, 1.0),
    (2, 0, 1, 2, 0.9999999999999999),
    (2, 0, 2, 3, 1.0000000000000002),
    (2, 0, 3, 4, 0.9999999999999999),
    (5, 0, 4, 11, 1.0),
    (5, 0, 5, 12, 1.0),
    (5, 0, 6, 13, 1.0000000000000002),
    (5, 0, 7, 14, 1.0),
    (5, 0, 8, 15, 1.0),
    (8, 0, 9, 26, 0.9999999999999999),
    (8, 0, 10, 27, 0.9999999999999999),
    (8, 0, 11, 28, 0.9999999999999999),
    (8, 0, 12, 29, 1.0000000000000002),
    (8, 0, 13, 30, 0.9999999999999999),
    (8, 0, 14, 31, 0.9999999999999999),
    (8, 0, 15, 32, 0.9999999999999999),
    (3, 1, 0, 5, 0.9999999999999999),
    (3, 2, 0, 6, 1.0000000000000002),
    (3, 3, 0, 7, 0.9999999999999999),
    (1, 1, 1, 1, 0.5773502691896257),
    (1, 2, 2, 1, 0.5773502691896258),
    (1, 3, 3, 1, 0.5773502691896257),
    (6, 1, 1, 18, -0.40824829046386296),
    (6, 1, 1, 20, -0.7071067811865475),
    (6, 1, 2, 17, 0.7071067811865476),
    (6, 1, 3, 16, 0.7071067811865475),
    (6, 2, 1, 17, 0.7071067811865476),
    (6, 2, 2, 18, 0.8164965809277261),
    (6, 2, 3, 19, 0.7071067811865476),
    (6, 3, 1, 16, 0.7071067811865475),
    (6, 3, 2, 19, 0.7071067811865476),
    (6, 3, 3, 18, -0.40824829046386296),
    (6, 3, 3, 20, 0.7071067811865475),
    (4, 1, 4, 10, 0.5477225575051661),
    (4, 1, 5, 9, 0.5477225575051661),
    (4, 1, 6, 8, -0.31622776601683794),
    (4, 1, 8, 8, -0.5477225575051661),
    (4, 2, 5, 8, 0.5477225575051661),
    (4, 2, 6, 9, 0.632455532033676),
    (4, 2, 7, 10, 0.5477225575051661),
    (4, 3, 4, 8, 0.5477225575051661),
    (4, 3, 6, 10, -0.31622776601683794),
    (4, 3, 7, 9, 0.5477225575051661),
    (4, 3, 8, 10, 0.5477225575051661),
    (9, 1, 4, 37, -0.18257418583505533),
    (9, 1, 4, 39, -0.7071067811865475),
    (9, 1, 5, 36, -0.4472135954999579),
    (9, 1, 5, 38, -0.5773502691896257),
    (9, 1, 6, 35, 0.6324555320336759),
    (9, 1, 7, 34, 0.5773502691896257),
    (9, 1, 8, 33, 0.7071067811865475),
    (9, 1, 8, 35, 0.18257418583505533),
    (9, 2, 4, 34, 0.5773502691896257),
    (9, 2, 5, 35, 0.7302967433402214),
    (9, 2, 6, 36, 0.7745966692414836),
    (9, 2, 7, 37, 0.7302967433402214),
    (9, 2, 8, 38, 0.5773502691896257),
    (9, 3, 4, 33, 0.7071067811865475),
    (9, 3, 4, 35, -0.18257418583505533),
    (9, 3, 5, 34, 0.5773502691896257),
    (9, 3, 6, 37, 0.6324555320336759),
    (9, 3, 7, 36, -0.4472135954999579),
    (9, 3, 7, 38, 0.5773502691896257),
    (9, 3, 8, 37, -0.18257418583505533),
    (9, 3, 8, 39, 0.7071067811865475),
    (7, 1, 9, 25, 0.5976143046671968),
    (7, 1, 10, 24, 0.4879500364742666),
    (7, 1, 11, 23, 0.5345224838248488),
    (7, 1, 11, 25, 0.15430334996209188),
    (7, 1, 12, 22, -0.3779644730092272),
    (7, 1, 13, 21, -0.15430334996209188),
    (7, 1, 14, 22, -0.4879500364742666),
    (7, 1, 15, 21, -0.5976143046671968),
    (7, 2, 10, 21, 0.4879500364742666),
    (7, 2, 11, 22, 0.6172133998483676),
    (7, 2, 12, 23, 0.6546536707079772),
    (7, 2, 13, 24, 0.6172133998483676),
    (7, 2, 14, 25, 0.4879500364742666),
    (7, 3, 9, 21, 0.5976143046671968),
    (7, 3, 10, 22, 0.4879500364742666),
    (7, 3, 11, 21, -0.15430334996209188),
    (7, 3, 12, 24, -0.3779644730092272),
    (7, 3, 13, 23, 0.5345224838248488),
    (7, 3, 13, 25, -0.15430334996209188),
    (7, 3, 14, 24, 0.4879500364742666),
    (7, 3, 15, 25, 0.5976143046671968),
)

SIMPLE_L3_ALGEBRA = UniformPathAlgebra(
    identity="simple_l3",
    weight_segments=4,
    node_segments=1,
    edge_segments=16,
    output_segments=16,
    paths=_LAYER0_PATHS,
)
MIXED_L3_ALGEBRA = UniformPathAlgebra(
    identity="mixed_l3",
    weight_segments=10,
    node_segments=4,
    edge_segments=16,
    output_segments=40,
    paths=tuple(UniformPath(*path) for path in _LAYER1_RAW),
)

SIMPLE_L3_C96 = UniformPathSpec(
    descriptor="simple_l3_c96",
    channels=96,
    algebra=SIMPLE_L3_ALGEBRA,
    legacy_layer=0,
)
SIMPLE_L3_C128 = UniformPathSpec(
    descriptor="simple_l3_c128",
    channels=128,
    algebra=SIMPLE_L3_ALGEBRA,
    legacy_layer=0,
)
MIXED_L3_C128 = UniformPathSpec(
    descriptor="mixed_l3_c128",
    channels=128,
    algebra=MIXED_L3_ALGEBRA,
    legacy_layer=1,
)

DESCRIPTOR_SPECS = MappingProxyType(
    {spec.descriptor: spec for spec in (SIMPLE_L3_C96, SIMPLE_L3_C128, MIXED_L3_C128)}
)

# Compatibility table for the existing MPA tensor-product backend.  New C2
# code keys compilation by ``spec.descriptor`` and ``spec.channels`` instead.
LAYER_SPECS = (
    SIMPLE_L3_C128,
    MIXED_L3_C128,
)


def _is_exact_inner(module: Any) -> bool:
    return type(module).__module__ == _INNER_MODULE and type(module).__name__ == _INNER_CLASS


def _validate_inner_behavior(module: Any) -> None:
    """Reject runtime behavior that is absent from the locked descriptor."""
    if "forward" in getattr(module, "__dict__", {}):
        raise _UnsupportedPairVJPDescriptor("the inner cuEq primitive has a monkey-patched forward")
    if any(getattr(module, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedPairVJPDescriptor(
            "the inner cuEq primitive has hooks that can change its behavior"
        )


def _unwrap_uniform_module(module: Any) -> Any:
    """Accept either the exact inner primitive or its exact public wrapper."""
    if _is_exact_inner(module):
        _validate_inner_behavior(module)
        return module
    if type(module).__module__ != _OUTER_MODULE or type(module).__name__ != _OUTER_CLASS:
        raise _UnsupportedPairVJPDescriptor("expected the exact cuEq uniform_1d primitive")
    if getattr(module, "method", None) != "uniform_1d":
        raise _UnsupportedPairVJPDescriptor(
            "the outer cuEq segmented polynomial must select uniform_1d"
        )
    if int(getattr(module, "num_inputs", -1)) != 3 or int(getattr(module, "num_outputs", -1)) != 1:
        raise _UnsupportedPairVJPDescriptor(
            "the outer cuEq wrapper changed its input/output contract"
        )
    inner = getattr(module, "m", None)
    if not _is_exact_inner(inner):
        actual = "missing" if inner is None else f"{type(inner).__module__}.{type(inner).__name__}"
        raise _UnsupportedPairVJPDescriptor(
            f"the outer cuEq wrapper has an unexpected implementation: {actual}"
        )
    if getattr(module, "_modules", None) != {"m": inner}:
        raise _UnsupportedPairVJPDescriptor(
            "the outer cuEq wrapper has an unexpected child-module layout"
        )
    if getattr(module, "_parameters", None) or getattr(module, "_buffers", None):
        raise _UnsupportedPairVJPDescriptor(
            "the outer cuEq wrapper owns unexpected registered state"
        )
    if "forward" in getattr(module, "__dict__", {}):
        raise _UnsupportedPairVJPDescriptor("the outer cuEq wrapper has a monkey-patched forward")
    if any(getattr(module, registry, None) for registry in _HOOK_REGISTRIES):
        raise _UnsupportedPairVJPDescriptor(
            "the outer cuEq wrapper has hooks that can change its behavior"
        )
    _validate_inner_behavior(inner)
    return inner


def _extract_descriptor_paths(module: Any) -> tuple[UniformPath, ...]:
    """Extract the single uniform operation without importing cuEq internals."""
    if not _is_exact_inner(module):
        raise _UnsupportedPairVJPDescriptor("unexpected cuEq uniform_1d primitive class")
    if int(module.num_inputs) != 3 or int(module.num_outputs) != 1:
        raise _UnsupportedPairVJPDescriptor("expected a three-input, one-output cuEq polynomial")
    if list(module.num_operands) != [4] or int(module.num_operations) != 1:
        raise _UnsupportedPairVJPDescriptor("expected one four-operand cuEq polynomial operation")
    if tuple(int(value) for value in module.operations) != (0, 1, 2, 3):
        raise _UnsupportedPairVJPDescriptor("cuEq operation buffer order changed")
    starts = tuple(int(value) for value in module.path_indices_start)
    coefficient_starts = tuple(int(value) for value in module.path_coefficients_start)
    if starts != (0,) or coefficient_starts != (0,):
        raise _UnsupportedPairVJPDescriptor("cuEq operation path boundaries changed")
    flattened = tuple(int(value) for value in module.path_indices)
    coefficients = tuple(float(value) for value in module.path_coefficients)
    if len(flattened) != 4 * len(coefficients):
        raise _UnsupportedPairVJPDescriptor("cuEq path index width changed")
    return tuple(
        UniformPath(*flattened[offset : offset + 4], coefficients[offset // 4])
        for offset in range(0, len(flattened), 4)
    )


def descriptor_spec(descriptor: str, channels: int | None = None) -> UniformPathSpec:
    """Return one canonical descriptor and validate its explicit channel ABI."""
    if not isinstance(descriptor, str):
        raise TypeError("descriptor must be a string")
    try:
        spec = DESCRIPTOR_SPECS[descriptor]
    except KeyError as error:
        choices = ", ".join(DESCRIPTOR_SPECS)
        raise ValueError(f"descriptor must be one of: {choices}") from error
    if channels is not None:
        if isinstance(channels, bool) or not isinstance(channels, int):
            raise TypeError("channels must be an integer")
        if channels != spec.channels:
            raise ValueError(
                f"descriptor {descriptor} requires {spec.channels} channels, got {channels}"
            )
    return spec


def _paths_match(
    actual_paths: tuple[UniformPath, ...],
    expected_paths: tuple[UniformPath, ...],
) -> tuple[bool, int | None]:
    """Compare exact path indices and tightly bounded descriptor coefficients."""
    if len(actual_paths) != len(expected_paths):
        return False, None
    for index, (actual, wanted) in enumerate(zip(actual_paths, expected_paths, strict=True)):
        actual_indices = (actual.weight, actual.node, actual.edge, actual.output)
        wanted_indices = (wanted.weight, wanted.node, wanted.edge, wanted.output)
        if actual_indices != wanted_indices or not math.isclose(
            actual.coefficient,
            wanted.coefficient,
            rel_tol=0.0,
            abs_tol=1.0e-14,
        ):
            return False, index
    return True, None


def derive_and_validate_spec(
    module: Any,
    layer: int | None = None,
    *,
    descriptor: str | None = None,
    channels: int | None = None,
) -> UniformPathSpec:
    """Derive the exact live descriptor, optionally requiring one identity.

    ``layer`` is retained only for historical MPA call sites. Descriptor-driven
    C2 installation leaves it unset, so the model's interaction ordinal never
    becomes a compilation identity.
    """
    if layer is not None:
        if (
            isinstance(layer, bool)
            or not isinstance(layer, int)
            or not 0 <= layer < len(LAYER_SPECS)
        ):
            raise ValueError("layer must be 0 or 1")
        if descriptor is not None or channels is not None:
            raise ValueError("layer cannot be combined with descriptor or channels")
        required = LAYER_SPECS[layer]
    elif descriptor is not None:
        required = descriptor_spec(descriptor, channels)
    elif channels is not None:
        raise ValueError("channels requires a descriptor")
    else:
        required = None

    label = f"layer {layer}" if layer is not None else "live"
    try:
        inner = _unwrap_uniform_module(module)
        actual_paths = _extract_descriptor_paths(inner)
        math_dtype = inner.math_dtype
        actual_segments = tuple(int(value) for value in inner.buffer_num_segments)
        operand_extent = int(inner.operand_extent)
        buffer_dim = tuple(int(value) for value in inner.buffer_dim)
        dtypes = list(inner.dtypes)
        num_paths = list(inner.num_paths)
    except _UnsupportedPairVJPDescriptor:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError) as error:
        raise _UnsupportedPairVJPDescriptor(
            f"cuEq {label} descriptor schema could not be parsed: {error}"
        ) from error
    if math_dtype != torch.float32:
        raise _UnsupportedPairVJPDescriptor(f"cuEq {label} must use float32 math")
    if buffer_dim != (1, 1, 0, 1) or dtypes != [0, 1, 2, 0] or num_paths != [len(actual_paths)]:
        raise _UnsupportedPairVJPDescriptor(
            "cuEq segment layout changed: "
            f"extent={operand_extent}, dims={buffer_dim}, "
            f"segments={actual_segments}, dtypes={dtypes}, paths={num_paths}"
        )

    candidates = (required,) if required is not None else tuple(DESCRIPTOR_SPECS.values())
    matches: list[UniformPathSpec] = []
    first_path_mismatch: tuple[UniformPathSpec, int | None] | None = None
    for candidate in candidates:
        expected_segments = (
            candidate.weight_segments,
            candidate.node_segments,
            candidate.edge_segments,
            candidate.output_segments,
        )
        if operand_extent != candidate.channels or actual_segments != expected_segments:
            continue
        matched, mismatch_index = _paths_match(actual_paths, candidate.paths)
        if matched:
            matches.append(candidate)
        elif first_path_mismatch is None:
            first_path_mismatch = (candidate, mismatch_index)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        identities = ", ".join(spec.descriptor for spec in matches)
        raise _UnsupportedPairVJPDescriptor(
            f"cuEq descriptor is ambiguous across canonical identities: {identities}"
        )

    if first_path_mismatch is not None:
        expected, mismatch_index = first_path_mismatch
        if mismatch_index is None:
            detail = f"expected {len(expected.paths)}, got {len(actual_paths)} paths"
        else:
            detail = (
                f"scalar path {mismatch_index} changed: expected "
                f"{expected.paths[mismatch_index]}, got {actual_paths[mismatch_index]}"
            )
        raise _UnsupportedPairVJPDescriptor(
            f"cuEq descriptor {expected.descriptor} changed: {detail}"
        )

    expected_name = required.descriptor if required is not None else "a canonical descriptor"
    raise _UnsupportedPairVJPDescriptor(
        "unsupported cuEq descriptor: "
        f"expected {expected_name}, got extent={operand_extent}, segments={actual_segments}, "
        f"paths={len(actual_paths)}"
    )


def layer_spec(layer: int) -> UniformPathSpec:
    """Return one immutable locked path specification."""
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < len(LAYER_SPECS):
        raise ValueError("layer must be 0 or 1")
    return LAYER_SPECS[layer]


__all__ = (
    "DESCRIPTOR_SPECS",
    "LAYER_SPECS",
    "MIXED_L3_ALGEBRA",
    "MIXED_L3_C128",
    "SIMPLE_L3_ALGEBRA",
    "SIMPLE_L3_C96",
    "SIMPLE_L3_C128",
    "UniformPath",
    "UniformPathAlgebra",
    "UniformPathSpec",
    "descriptor_spec",
    "derive_and_validate_spec",
    "layer_spec",
)
