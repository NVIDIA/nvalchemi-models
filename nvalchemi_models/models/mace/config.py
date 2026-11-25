# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public configuration for the native MACE-MPA-0 model."""

from __future__ import annotations

__all__ = ("MACEConfig",)

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

_MAX_SUPPORTED_ATOMIC_NUMBER = 118
_DISTANCE_TRANSFORMS = frozenset({"None", "Agnesi"})


class MACEConfig(BaseModel):
    """Authored controls for one MACE-MPA-0 model.

    The runtime has one fixed MPA-0 topology: residual agnostic interactions,
    original-MACE symmetric contractions, SiLU nonlinear readouts, and one
    energy head. Upstream class names, feature toggles, and head metadata are
    conversion details rather than native configuration.

    Parameters
    ----------
    atomic_numbers : tuple[int, ...], required
        Sorted, unique atomic numbers supported by the model. These values have
        no physical unit; their order defines the element-table indices used
        by ``self_atomic_energies`` and the per-element energy head.
    hidden_irreps : str, default="16x0e + 16x1o + 16x2e"
        Irreducible representations retained for hidden node features; unitless.
    num_interactions : int, default=2
        Number of repeated MACE interaction blocks; a count with no unit.
    correlation : int, default=3
        Product correlation order used by each interaction; values above 4 are
        unsupported by this implementation; a dimensionless order.
    num_radial_basis : int, default=8
        Number of Bessel radial basis functions; a count with no unit.
    radial_mlp_hidden_channels : tuple[int, ...], default=(64, 64, 64)
        Hidden widths of the radial MLP, listed from input to output; channel
        counts have no physical unit.
    cutoff_exponent : int, default=5
        Polynomial cutoff-envelope order; a dimensionless integer.
    cutoff : float, default=5.0
        Neighbor cutoff radius in Angstrom. The radial embedding uses this
        value as the upper distance bound.
    distance_transform : {"None", "Agnesi"}, default="None"
        Optional transform applied by the radial embedding. This string-valued
        choice has no physical unit.
    avg_num_neighbors : float, default=1.0
        Average neighbor count used to normalize interaction features; a
        dimensionless count.
    self_atomic_energies : tuple[float, ...], default=()
        Per-element additive energy baselines in eV, indexed in the same order
        as ``atomic_numbers``. Values may come from isolated-atom calculations
        or fitting; an empty tuple (the default) supplies no baseline.
    energy_scale : float, default=1.0
        Initial multiplicative energy calibration; dimensionless.
    atomic_energy_bias : float, default=0.0
        Initial per-element additive bias in eV. Every configured element
        starts from this value, and the model's bias parameters remain
        trainable.
    pair_repulsion : bool, default=False
        Whether to add the built-in ZBL pair-repulsion term. This flag has no
        physical unit.

    Raises
    ------
    ValueError
        If the atomic-number vocabulary, radial widths, energy table, or model
        options are internally inconsistent.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    atomic_numbers: tuple[PositiveInt, ...]
    hidden_irreps: str = "16x0e + 16x1o + 16x2e"
    num_interactions: PositiveInt = 2
    correlation: PositiveInt = Field(default=3, le=4)
    num_radial_basis: PositiveInt = 8
    radial_mlp_hidden_channels: tuple[PositiveInt, ...] = (64, 64, 64)
    cutoff_exponent: PositiveInt = 5
    cutoff: PositiveFloat = 5.0
    distance_transform: str = "None"
    avg_num_neighbors: PositiveFloat = 1.0
    self_atomic_energies: tuple[float, ...] = ()
    energy_scale: float = 1.0
    atomic_energy_bias: float = 0.0
    pair_repulsion: bool = False

    @model_validator(mode="after")
    def _validate_config(self) -> Self:
        """Enforce chemical-table and MPA authoring invariants."""
        if not self.atomic_numbers:
            raise ValueError("atomic_numbers must be non-empty")
        if len(set(self.atomic_numbers)) != len(self.atomic_numbers):
            raise ValueError("atomic_numbers must be unique")
        if list(self.atomic_numbers) != sorted(self.atomic_numbers):
            raise ValueError("atomic_numbers must be sorted ascending")
        if self.atomic_numbers[-1] > _MAX_SUPPORTED_ATOMIC_NUMBER:
            raise ValueError(
                "atomic_numbers must be within the supported atomic-number range "
                f"1..{_MAX_SUPPORTED_ATOMIC_NUMBER}"
            )
        if not self.radial_mlp_hidden_channels:
            raise ValueError("radial_mlp_hidden_channels must be non-empty")
        if self.self_atomic_energies and len(self.self_atomic_energies) != len(self.atomic_numbers):
            raise ValueError("self_atomic_energies length must match atomic_numbers length")
        if self.distance_transform not in _DISTANCE_TRANSFORMS:
            raise ValueError(f"unsupported distance_transform: {self.distance_transform}")
        return self
