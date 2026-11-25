# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated architecture configuration for native AIMNet2 models.

The configuration separates the declared type vocabulary from lookup-table
capacity and stores the resolved shifted-Gaussian basis parameters. This makes
a native configuration self-contained without assuming an upstream table size.
"""

from __future__ import annotations

__all__ = ("AIMNet2Config",)

from typing import Any, Literal, Self

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from nvalchemi_models.nn._radial._gaussian import (
    uniform_shifted_gaussian_centers,
    uniform_shifted_gaussian_width,
)
from nvalchemi_models.nn._radial.cutoffs import CutoffFunctionConfig


class AIMNet2Config(BaseModel):
    """Frozen architecture configuration for AIMNet2 and AIMNet2-NSE.

    Parameters
    ----------
    variant : {"aimnet2", "aimnet2-nse"}, optional
        Architecture variant. The default is ``"aimnet2-nse"``; this setting
        selects the charge/spin channels and the default Coulomb cutoff. Units
        are not applicable.
    atomic_numbers : tuple[int, ...]
        Required, sorted, unique atomic numbers supported by the model. Values
        are atomic-number indices and are not assigned a physical unit.
    self_atomic_energies : tuple[float, ...], optional
        Additive per-element reference energies in eV, in the same order as
        ``atomic_numbers``. The default is an empty tuple, which applies no
        reference shift.
    cutoff : float, optional
        Outer radial cutoff in Angstrom. The default is ``5.0``.
    radial_start : float, optional
        Lower bound in Angstrom used to infer shifted-Gaussian centers and
        width. It must be less than ``cutoff``; the default is ``0.8``.
    num_radial_basis : int, optional
        Number of shifted-Gaussian basis functions. The default is ``16``. When
        centers or width are inferred, this count determines their spacing.
    radial_centers : tuple[float, ...] or None, optional
        Shifted-Gaussian center positions in Angstrom, with one value per
        radial basis function. ``None`` (the default) infers uniformly spaced
        centers from ``radial_start`` to below ``cutoff`` using the native
        scalar-AEV convention.
    radial_width : float or None, optional
        Shared shifted-Gaussian width in inverse Angstrom squared. ``None``
        (the default) infers the width from the radial interval and basis count.
    feature_channels : int, optional
        Scalar feature channels per element. The default is ``16``; this is a
        dimensionless channel count.
    num_vector_combinations : int, optional
        Number of vector combinations in the local-environment features. The
        default is ``12``; this is a dimensionless feature count.
    interaction_mlp_hidden_channels : tuple[tuple[int, ...], ...], optional
        Hidden channel widths for each interaction pass, in execution order.
        The default is ``((512, 380), (512, 380), (512, 380, 380))``. Each
        value is a dimensionless channel count; the number of inner tuples
        determines the derived ``num_interactions``.
    aim_channels : int, optional
        Output channel count of the final interaction MLP. The default is
        ``256``; this is a dimensionless channel count.
    readout_mlp_hidden_channels : tuple[int, ...], optional
        Hidden channel widths in each per-atom energy readout. The default is
        ``(128, 128)``; values are dimensionless channel counts.
    short_range_coulomb_cutoff : float or None, optional
        Screening radius in Angstrom for the local short-range Coulomb term.
        ``None`` (the default) selects ``4.6`` for ``"aimnet2"`` and ``4.2``
        for ``"aimnet2-nse"``; the resolved value is stored in the config.
    short_range_coulomb_cutoff_function : CutoffFunctionConfig, optional
        Serializable built-in envelope applied to the short-range Coulomb
        term. The default is ``kind="exponential"``, ``order=5``, and no
        onset. For an XPLOR envelope, ``onset`` is required in Angstrom; the
        ``order`` count applies only to a polynomial envelope.
    element_table_size : int or None, optional
        Capacity of the atomic-number-indexed embedding and support table,
        including padding index zero. ``None`` (the default) infers
        ``max(atomic_numbers) + 1``. The value is a dimensionless table-entry
        count and must exceed every declared atomic number.

    Attributes
    ----------
    num_interactions : int
        Read-only derived count of interaction passes, equal to the number of
        inner tuples in ``interaction_mlp_hidden_channels``. Units are not
        applicable; it is not a separately serialized configuration field.

    Raises
    ------
    ValueError
        If the type vocabulary, table capacity, basis parameters, or network
        layout is internally inconsistent.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Literal["aimnet2", "aimnet2-nse"] = "aimnet2-nse"
    atomic_numbers: tuple[PositiveInt, ...]
    self_atomic_energies: tuple[float, ...] = ()
    cutoff: PositiveFloat = 5.0
    radial_start: NonNegativeFloat = 0.8
    num_radial_basis: PositiveInt = 16
    radial_centers: tuple[NonNegativeFloat, ...] | None = None
    radial_width: PositiveFloat | None = None
    feature_channels: PositiveInt = 16
    num_vector_combinations: PositiveInt = 12
    interaction_mlp_hidden_channels: tuple[tuple[PositiveInt, ...], ...] = (
        (512, 380),
        (512, 380),
        (512, 380, 380),
    )
    aim_channels: PositiveInt = 256
    readout_mlp_hidden_channels: tuple[PositiveInt, ...] = (128, 128)
    short_range_coulomb_cutoff: PositiveFloat | None = None
    short_range_coulomb_cutoff_function: CutoffFunctionConfig = CutoffFunctionConfig()
    element_table_size: PositiveInt | None = None

    @property
    def num_interactions(self) -> int:
        """Return the number of configured interaction passes."""
        return len(self.interaction_mlp_hidden_channels)

    @model_validator(mode="before")
    @classmethod
    def _resolve_variant_defaults(cls, data: Any) -> Any:
        """Resolve variant and scalar-AEV defaults before field validation.

        Parameters
        ----------
        data : Any
            Raw Pydantic input.

        Returns
        -------
        Any
            Input with inferable cutoff, capacity, centers, and width filled in;
            malformed values are left for Pydantic's field diagnostics.
        """
        if not isinstance(data, dict):
            return data
        if data.get("short_range_coulomb_cutoff") is None:
            data = data.copy()
            data["short_range_coulomb_cutoff"] = 4.6 if data.get("variant") == "aimnet2" else 4.2
        atomic_numbers = data.get("atomic_numbers")
        if (
            data.get("element_table_size") is None
            and isinstance(atomic_numbers, list | tuple)
            and atomic_numbers
        ):
            data = data.copy()
            data["element_table_size"] = max(atomic_numbers) + 1
        start = data.get("radial_start", 0.8)
        cutoff = data.get("cutoff", 5.0)
        num_radial_basis = data.get("num_radial_basis", 16)
        if (
            isinstance(start, int | float)
            and not isinstance(start, bool)
            and isinstance(cutoff, int | float)
            and not isinstance(cutoff, bool)
            and isinstance(num_radial_basis, int)
            and not isinstance(num_radial_basis, bool)
            and 0 <= start < cutoff
            and num_radial_basis > 0
        ):
            data = data.copy()
            if data.get("radial_centers") is None:
                centers = uniform_shifted_gaussian_centers(
                    start, cutoff, num_radial_basis, dtype=torch.float32
                )
                data["radial_centers"] = tuple(float(value) for value in centers)
            if data.get("radial_width") is None:
                data["radial_width"] = float(
                    uniform_shifted_gaussian_width(
                        start, cutoff, num_radial_basis, dtype=torch.float32
                    )
                )
        return data

    @model_validator(mode="after")
    def _validate_fields(self) -> Self:
        """Check relationships that involve multiple configuration fields.

        Returns
        -------
        AIMNet2Config
            This validated configuration.

        Raises
        ------
        ValueError
            If vocabulary capacity, radial settings, or architecture settings
            violate the native AIMNet2 contract.
        """
        if not self.atomic_numbers:
            raise ValueError("atomic_numbers must be non-empty")
        if tuple(sorted(self.atomic_numbers)) != self.atomic_numbers:
            raise ValueError("atomic_numbers must be sorted")
        if len(set(self.atomic_numbers)) != len(self.atomic_numbers):
            raise ValueError("atomic_numbers must be unique")
        if self.element_table_size is None or self.element_table_size <= self.atomic_numbers[-1]:
            raise ValueError("element_table_size must exceed every declared atomic number")
        if self.self_atomic_energies and len(self.self_atomic_energies) != len(self.atomic_numbers):
            raise ValueError("self_atomic_energies length must match atomic_numbers")
        if self.radial_start >= self.cutoff:
            raise ValueError("radial_start must be less than cutoff")
        if self.radial_centers is not None and len(self.radial_centers) != self.num_radial_basis:
            raise ValueError("radial_centers length must match num_radial_basis")
        if self.short_range_coulomb_cutoff is None or self.short_range_coulomb_cutoff > self.cutoff:
            raise ValueError("short_range_coulomb_cutoff must not exceed cutoff")
        if (
            self.short_range_coulomb_cutoff_function.kind == "xplor"
            and self.short_range_coulomb_cutoff_function.onset >= self.short_range_coulomb_cutoff
        ):
            raise ValueError("short-range Coulomb XPLOR onset must be less than its cutoff")
        if self.num_interactions < 2:
            raise ValueError("interaction_mlp_hidden_channels must contain at least two passes")
        if any(not widths for widths in self.interaction_mlp_hidden_channels):
            raise ValueError("each interaction pass must have at least one hidden channel")
        return self
