# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable scientific contracts for prepared atomistic model inputs and outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = (
    "ModelSpec",
    "TensorSpec",
    "NeighborSpec",
    "ConditioningSpec",
    "RepresentationSpec",
    "DirectOutput",
    "ForcesFromEnergy",
    "StressFromEnergy",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorSpec:
    """Describe a tensor's shape, dtype, physical quantity and unit.

    Parameters
    ----------
    shape : str
        Documented symbolic shape, for example ``"[B,1]"``.
    native_dtype : torch.dtype
        Required native dtype, for example ``torch.float32``.
    convertible_shapes : tuple of str, optional
        Explicitly supported input shapes, enabled through input conversion.
    convertible_dtypes : tuple of torch.dtype or {"int", "real"}, optional
        Supported source dtypes, enabled through input conversion. ``"int"``
        comprises int8, int16, int32, int64, and uint8; ``"real"`` comprises
        float16, bfloat16, float32, and float64. Other dtypes require a concrete
        declaration.
    quantity : str
        Scientific quantity, for example ``"energy"``.
    unit : str or None
        Physical unit, or None for dimensionless quantities.
    """

    shape: str
    native_dtype: torch.dtype
    quantity: str
    unit: str | None
    convertible_shapes: tuple[str, ...] = ()
    convertible_dtypes: tuple[torch.dtype | Literal["int", "real"], ...] = ()

    def __post_init__(self) -> None:
        """Require nonempty descriptive fields and a valid optional unit."""
        if any(not isinstance(value, str) or not value for value in (self.shape, self.quantity)):
            raise ValueError("tensor shape and quantity must be nonempty strings")
        if not isinstance(self.native_dtype, torch.dtype):
            raise TypeError("tensor native_dtype must be a concrete torch.dtype")
        object.__setattr__(self, "convertible_shapes", tuple(self.convertible_shapes))
        object.__setattr__(self, "convertible_dtypes", tuple(self.convertible_dtypes))
        if any(not isinstance(shape, str) or not shape for shape in self.convertible_shapes):
            raise ValueError("convertible shapes must be nonempty strings")
        if any(
            not isinstance(dtype, torch.dtype) and dtype not in ("int", "real")
            for dtype in self.convertible_dtypes
        ):
            raise ValueError("convertible dtypes must be concrete torch.dtype values or int/real")
        if self.unit is not None and (not isinstance(self.unit, str) or not self.unit):
            raise ValueError("tensor unit must be a nonempty string or None")


@dataclass(frozen=True, slots=True, kw_only=True)
class NeighborSpec:
    """Describe one required neighbor relation without owning neighbor tensors.

    Parameters
    ----------
    name : str
        Relation identifier.
    layout : {"coo", "matrix"}
        Prepared neighbor layout.
    cutoff : float
        Required input radius in Angstrom; finite and positive.
    direction : {"receiver_minus_sender", "neighbor_minus_central"}
        Vector orientation for this layout.
    shifts : {"lattice_or_cartesian"}
        Supported image displacement convention.
    padding : {"none", "valid_prefix"}
        Padding convention.

    Notes
    -----
    COO layout requires ``direction="receiver_minus_sender"`` and
    ``padding="none"``. Matrix layout requires
    ``direction="neighbor_minus_central"`` and ``padding="valid_prefix"``.
    Both layouts require ``shifts="lattice_or_cartesian"``.
    """

    name: str
    layout: Literal["coo", "matrix"]
    cutoff: float
    direction: Literal["receiver_minus_sender", "neighbor_minus_central"]
    shifts: Literal["lattice_or_cartesian"]
    padding: Literal["none", "valid_prefix"]

    def __post_init__(self) -> None:
        """Enforce layout-specific direction, padding, and finite positive cutoff."""
        if not isinstance(self.cutoff, (float, int)) or isinstance(self.cutoff, bool):
            raise TypeError("neighbor cutoff must be a real number")
        if not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("neighbor cutoff must be finite and positive")
        if not isinstance(self.name, str) or not self.name or self.layout not in {"coo", "matrix"}:
            raise ValueError("neighbor relation requires a name and coo or matrix layout")
        expected = (
            ("receiver_minus_sender", "none")
            if self.layout == "coo"
            else ("neighbor_minus_central", "valid_prefix")
        )
        if (self.direction, self.padding) != expected or self.shifts != "lattice_or_cartesian":
            raise ValueError("neighbor direction, padding or shifts conflict with layout")


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditioningSpec:
    """Describe accepted scientific conditioning and its omission behavior.

    Parameters
    ----------
    meaning : str
        Scientific interpretation.
    omission : {"forbidden", "model_default", "none"}
        Meaning of an absent input; defaults refer to execution state.
    domain : str
        Exact human-readable accepted domain.
    """

    meaning: str
    omission: Literal["forbidden", "model_default", "none"]
    domain: str

    def __post_init__(self) -> None:
        """Validate the declared omission behavior."""
        if self.omission not in {"forbidden", "model_default", "none"}:
            raise ValueError("unknown conditioning omission policy")


@dataclass(frozen=True, slots=True, kw_only=True)
class RepresentationSpec:
    """Describe a model representation's fixed scientific assumptions.

    Parameters
    ----------
    name : str
        Representation name, for example ``"ordinary"``.
    assumptions : tuple of str
        Fixed assumptions without tensors or live numerical defaults.
    """

    name: str
    assumptions: tuple[str, ...]

    def __post_init__(self) -> None:
        """Freeze assumptions as a tuple and validate all representation labels."""
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        if (
            not isinstance(self.name, str)
            or not self.name
            or any(not isinstance(value, str) or not value for value in self.assumptions)
        ):
            raise ValueError("representation name and assumptions must be nonempty strings")


@dataclass(frozen=True, slots=True, kw_only=True)
class DirectOutput:
    """Declare a complete direct output.

    Parameters
    ----------
    tensor : TensorSpec
        Shape, dtype, scientific quantity and final physical unit.
    """

    tensor: TensorSpec

    def __post_init__(self) -> None:
        """Require the direct output to reference a ``TensorSpec`` record."""
        if not isinstance(self.tensor, TensorSpec):
            raise TypeError("direct output tensor must be a TensorSpec record")
        if self.tensor.convertible_shapes or self.tensor.convertible_dtypes:
            raise ValueError("output tensors cannot declare input conversions")


@dataclass(frozen=True, slots=True, kw_only=True)
class ForcesFromEnergy:
    """Declare negative position derivatives with an optional direct contribution.

    Parameters
    ----------
    source : str, optional
        Declared direct ``[B,1]`` energy key, by default ``"energy"``.
    contribution : str or None, optional
        Declared direct float32 ``[N,3]`` contribution in eV/Angstrom.

    Notes
    -----
    ``ModelSpec`` accepts this recipe only under ``"forces"``, with shape
    ``[N,3]`` and units eV/Angstrom. Its source must be a declared direct
    ``[B,1]`` energy output in eV.
    """

    source: str = "energy"
    contribution: str | None = None
    wrt: ClassVar[Literal["positions"]] = "positions"


@dataclass(frozen=True, slots=True, kw_only=True)
class StressFromEnergy:
    """Declare symmetric strain derivatives with an optional direct contribution.

    Parameters
    ----------
    source : str, optional
        Declared direct ``[B,1]`` energy key, by default ``"energy"``.
    contribution : str or None, optional
        Declared direct float32 ``[B,3,3]`` contribution in eV/Angstrom cubed.

    Notes
    -----
    ``ModelSpec`` accepts this recipe only under ``"stress"``, with shape
    ``[B,3,3]`` and units eV/Angstrom cubed. Its source must be a declared
    direct ``[B,1]`` energy output in eV.
    """

    source: str = "energy"
    contribution: str | None = None
    wrt: ClassVar[Literal["strain"]] = "strain"


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelSpec:
    """Describe accepted prepared tensors and explicit output relationships.

    Parameters
    ----------
    representation : RepresentationSpec
        Fixed scientific representation.
    neighbors : tuple of NeighborSpec
        Required neighbor relations; empty for a model without neighbors.
    required_inputs, optional_inputs : frozenset of str
        Disjoint accepted input names.
    tensors : mapping of str to TensorSpec
        Declarations for exactly the accepted input names.
    conditioning : mapping of str to ConditioningSpec
        Conditioning subset whose omission policies agree with accepted inputs.
    outputs : mapping of str to DirectOutput or ForcesFromEnergy or StressFromEnergy
        Direct outputs and one-level derivative recipes. Maps and collections
        are copied into owned immutable containers.

    Raises
    ------
    TypeError
        If descriptive records or tensor declarations have unsupported types.
    ValueError
        If declarations are incomplete or an output recipe is inconsistent.

    Notes
    -----
    Accepted input names are the exact union of required and optional fields.
    A force or stress recipe names a direct ``[B,1]`` eV energy source and may
    add one direct contribution with the destination's required shape, float32
    dtype, and physical unit. The record contains no live model state or
    numerical defaults.

    Examples
    --------
    A direct energy output can be declared without any family-specific runtime
    object:

    >>> import torch
    >>> from nvalchemi_models.specs import (
    ...     DirectOutput, ModelSpec, RepresentationSpec, TensorSpec
    ... )
    >>> energy = TensorSpec(
    ...     shape="[B,1]", native_dtype=torch.float64, quantity="energy", unit="eV"
    ... )
    >>> spec = ModelSpec(
    ...     representation=RepresentationSpec(name="ordinary", assumptions=()),
    ...     neighbors=(),
    ...     required_inputs=frozenset(),
    ...     optional_inputs=frozenset(),
    ...     tensors={},
    ...     conditioning={},
    ...     outputs={"energy": DirectOutput(tensor=energy)},
    ... )
    >>> spec.outputs["energy"].tensor.shape
    '[B,1]'
    """

    representation: RepresentationSpec
    neighbors: tuple[NeighborSpec, ...]
    required_inputs: frozenset[str]
    optional_inputs: frozenset[str]
    tensors: Mapping[str, TensorSpec]
    conditioning: Mapping[str, ConditioningSpec]
    outputs: Mapping[str, DirectOutput | ForcesFromEnergy | StressFromEnergy]

    def __post_init__(self) -> None:
        """Freeze caller mappings and enforce cross-field recipe invariants."""
        object.__setattr__(self, "neighbors", tuple(self.neighbors))
        for name in ("required_inputs", "optional_inputs"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        for name in ("tensors", "conditioning", "outputs"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if not isinstance(self.representation, RepresentationSpec) or any(
            not isinstance(value, NeighborSpec) for value in self.neighbors
        ):
            raise TypeError("representation and neighbors must use their descriptive spec records")
        if any(not isinstance(key, str) or not key for key in (*self.tensors, *self.outputs)):
            raise ValueError("input and output names must be nonempty strings")
        if any(not isinstance(value, TensorSpec) for value in self.tensors.values()):
            raise TypeError("input tensor declarations must be TensorSpec records")
        if self.required_inputs & self.optional_inputs:
            raise ValueError("required and optional inputs must be disjoint")
        if set(self.tensors) != self.required_inputs | self.optional_inputs:
            raise ValueError("tensor declarations must match all accepted inputs")
        for key, condition in self.conditioning.items():
            if key not in self.tensors:
                raise ValueError(f"conditioning {key!r} must name an accepted input")
            if (condition.omission == "forbidden") != (key in self.required_inputs):
                raise ValueError(f"conditioning {key!r} omission conflicts with accepted inputs")
        for key, recipe in self.outputs.items():
            if isinstance(recipe, DirectOutput):
                continue
            if isinstance(recipe, ForcesFromEnergy):
                destination, shape, unit = "forces", "[N,3]", "eV/Angstrom"
            elif isinstance(recipe, StressFromEnergy):
                destination, shape, unit = "stress", "[B,3,3]", "eV/Angstrom^3"
            else:
                raise ValueError(f"unsupported output recipe for {key!r}")
            if key != destination:
                raise ValueError(f"derivative destination must be {destination!r}")
            source = self.outputs.get(recipe.source)
            if not isinstance(source, DirectOutput) or (
                source.tensor.shape.replace(" ", "") != "[B,1]"
                or source.tensor.quantity != "energy"
                or source.tensor.unit != "eV"
            ):
                raise ValueError(f"derivative source {recipe.source!r} must be direct [B,1] energy")
            if recipe.contribution is not None:
                contribution = self.outputs.get(recipe.contribution)
                if not isinstance(contribution, DirectOutput) or (
                    contribution.tensor.shape.replace(" ", "") != shape
                    or contribution.tensor.unit != unit
                    or contribution.tensor.native_dtype != torch.float32
                ):
                    raise ValueError(
                        f"contribution {recipe.contribution!r} must match {destination} shape, dtype and units"
                    )
