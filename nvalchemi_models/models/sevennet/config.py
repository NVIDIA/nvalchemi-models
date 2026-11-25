# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated configuration for the native SevenNet runtime."""

from __future__ import annotations

__all__ = ("SevenNetConfig",)

from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    model_validator,
)

from nvalchemi_models.nn._radial.cutoffs import CutoffFunctionConfig

SelfConnectionKind = Literal["linear", "nequip"]
AffineLayout = Literal["scalar", "atomic_number", "task", "task_atomic_number"]
AffineParameters = float | tuple[float, ...] | tuple[tuple[float, ...], ...]


class SevenNetConfig(BaseModel):
    """Frozen architecture, task, and energy-calibration settings for SevenNet.

    Fields
    ------
    atomic_numbers : tuple of int, required
        Unique supported atomic numbers. Atomic number is dimensionless. Tuple
        order defines compact species-table order; per-element calibration
        values are supplied in this order and looked up by the actual atomic
        number. A zero entry may reserve a checkpoint padding row, but zero is
        not a valid runtime atom.
    cutoff : float, default=4.5
        Radial neighbor cutoff in Angstrom. Edges at or beyond this distance
        contribute no radial interaction.
    hidden_channels : int, default=16
        Dimensionless multiplicity for scalar node features at the first and
        last interaction stages. It also sets the multiplicity used to infer
        ``hidden_irreps`` when that field is omitted.
    lmax : int, default=2
        Default maximum angular degree. Used for both node and edge features
        when their respective limits remain ``-1``; must be in ``[0, 3]``.
    lmax_node : int, default=-1
        Maximum node angular degree, dimensionless. ``-1`` means infer the
        value from ``lmax``; the frozen config stores the resolved value.
    lmax_edge : int, default=-1
        Maximum edge spherical-harmonic degree, dimensionless. ``-1`` means
        infer the value from ``lmax``; the frozen config stores the resolved
        value.
    hidden_irreps : str or None, default=None
        Intermediate node representation. When omitted, infer one irrep for
        each degree from zero through ``lmax_node``, using ``hidden_channels``
        and ``is_parity``. Irrep multiplicities and degrees are dimensionless.
    manual_irreps : tuple of str, default=()
        Optional explicit stage representations. When nonempty, provide one
        entry for the initial node embedding and one for each interaction
        output, so its length is ``num_interactions + 1``. Tuple index zero is
        the input stage; index ``i + 1`` is the output stage of interaction
        ``i``. An empty tuple selects the inferred stage schedule.
    num_interactions : int, default=3
        Positive, dimensionless count of repeated SevenNet interaction blocks.
        It controls the number of stage transitions and the lengths of
        per-interaction settings.
    is_parity : bool, default=True
        Whether irreps retain O(3) parity labels. ``True`` selects the parity-
        aware group; ``False`` uses SO(3) features without parity distinction.
    num_radial_basis : int, default=8
        Positive, dimensionless number of Bessel radial basis functions per
        edge. It sets the radial feature width consumed by each interaction.
    cutoff_function : CutoffFunctionConfig, default polynomial order 6
        Radial envelope configuration applied with ``cutoff``. Any distance
        parameters, such as an XPLOR onset, use Angstrom. The default is a
        polynomial cutoff of order six.
    self_connection_type : str or tuple of str, default="nequip"
        Input self-connection used by each interaction: ``"nequip"`` selects
        a species-conditioned equivariant map and ``"linear"`` selects a
        shared equivariant map. A single string is repeated for all blocks; a
        tuple has one entry per block, indexed in interaction order.
    task_names : tuple of str, default=()
        Ordered, unique task names. An empty tuple means one implicit task and
        no runtime task selector. Otherwise, runtime ``task_index`` is a
        dimensionless, zero-based index into this tuple.
    use_modal_self_inter_intro : bool, default=False
        When enabled, concatenate the selected task features before each
        interaction's first self-interaction. Requires nonempty ``task_names``.
    use_modal_self_inter_outro : bool, default=False
        When enabled, concatenate the selected task features before each
        interaction's second self-interaction. Requires nonempty ``task_names``.
    use_modal_output_block : bool, default=False
        When enabled, concatenate the selected task features with node
        features at the energy readout. Requires nonempty ``task_names``.
    energy_scale_layout : str, default="atomic_number"
        Layout for ``energy_scale``: ``"scalar"``, ``"atomic_number"``,
        ``"task"``, or ``"task_atomic_number"``. Element entries follow
        ``atomic_numbers`` order and are looked up by actual atomic number;
        task entries follow ``task_names`` order (or the sole implicit task).
        The respective shapes are scalar, ``[elements]``, ``[tasks]``, and
        ``[tasks, elements]``.
    atomic_energy_bias_layout : str, default="atomic_number"
        Layout for ``atomic_energy_bias``, with the same supported axes and
        indexing rules and shapes as ``energy_scale_layout``.
    energy_scale : float, tuple of float, tuple of tuple of float, or None,
        default=None
        Dimensionless multiplicative calibration of learned atomic energies.
        ``None`` resolves to unit values in ``energy_scale_layout``. Values
        are ordered by the layout's axes.
    atomic_energy_bias : float, tuple of float, tuple of tuple of float, or
        None, default=None
        Additive per-atom energy calibration in eV. ``None`` resolves to zero
        values in ``atomic_energy_bias_layout``. Values are ordered by the
        layout's axes.
    train_energy_scale : bool, default=False
        Whether the resolved energy-scale table is trainable. ``False`` keeps
        it fixed; ``True`` enables parameter gradients.
    train_atomic_energy_bias : bool, default=False
        Whether the resolved atomic-energy-bias table is trainable. With this
        flag false, a nonzero table remains fixed and an all-zero table is
        omitted from the energy head.
    conv_denominators : tuple of float or None, default=None
        Positive, dimensionless message denominators, one per interaction in
        block order. ``None`` resolves to ``1.0`` for each interaction.
    train_denominator : bool, default=False
        Whether each resolved message denominator is trainable. The flag
        applies to all interaction blocks.

    Notes
    -----
    The model configuration is immutable and rejects unknown fields. The
    resolved field values, including inferred representations and expanded
    calibration defaults, are used in the versioned construction record.
    Renamed pre-release fields are not accepted as aliases.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Several published SevenNet checkpoints reserve index 0 as a padding
    # entry in this lookup table.  It is checkpoint metadata, not a claim that
    # atomic number 0 is a valid atom in a runtime batch.
    atomic_numbers: tuple[NonNegativeInt, ...]
    cutoff: PositiveFloat = 4.5
    hidden_channels: PositiveInt = 16
    lmax: int = 2
    lmax_node: int = -1
    lmax_edge: int = -1
    hidden_irreps: str | None = None
    manual_irreps: tuple[str, ...] = ()
    num_interactions: PositiveInt = 3
    is_parity: bool = True
    num_radial_basis: PositiveInt = 8
    cutoff_function: CutoffFunctionConfig = Field(
        default_factory=lambda: CutoffFunctionConfig(kind="polynomial", order=6)
    )
    self_connection_type: SelfConnectionKind | tuple[SelfConnectionKind, ...] = "nequip"
    task_names: tuple[str, ...] = ()
    use_modal_self_inter_intro: bool = False
    use_modal_self_inter_outro: bool = False
    use_modal_output_block: bool = False
    energy_scale_layout: AffineLayout = "atomic_number"
    atomic_energy_bias_layout: AffineLayout = "atomic_number"
    energy_scale: AffineParameters | None = None
    atomic_energy_bias: AffineParameters | None = None
    train_energy_scale: StrictBool = False
    train_atomic_energy_bias: StrictBool = False
    conv_denominators: tuple[PositiveFloat, ...] | None = None
    train_denominator: bool = False

    @model_validator(mode="after")
    def _validate_and_normalize(self) -> Self:
        """Validate coupled SevenNet fields and resolve implicit representations.

        Returns
        -------
        SevenNetConfig
            This normalized configuration.

        Raises
        ------
        ValueError
            If atomic-number, representation, task, cutoff, or affine settings are
            incompatible.
        """
        if not self.atomic_numbers:
            raise ValueError("atomic_numbers must be non-empty")
        if len(set(self.atomic_numbers)) != len(self.atomic_numbers):
            raise ValueError("atomic_numbers must be unique")
        if self.lmax < 0 or self.lmax > 3:
            raise ValueError("lmax must be in [0, 3]")

        if self.lmax_node < -1 or self.lmax_node > 3:
            raise ValueError("lmax_node must be -1 or in [0, 3]")
        if self.lmax_edge < -1 or self.lmax_edge > 3:
            raise ValueError("lmax_edge must be -1 or in [0, 3]")
        resolved_node = self.lmax if self.lmax_node == -1 else self.lmax_node
        resolved_edge = self.lmax if self.lmax_edge == -1 else self.lmax_edge
        if len(set(self.task_names)) != len(self.task_names):
            raise ValueError("task_names must be unique")
        if any(not task_name for task_name in self.task_names):
            raise ValueError("task_names must not contain empty names")
        if (
            self.use_modal_self_inter_intro
            or self.use_modal_self_inter_outro
            or self.use_modal_output_block
        ) and not self.task_names:
            raise ValueError("modal injection requires multimodal task_names")
        if self.manual_irreps and len(self.manual_irreps) != self.num_interactions + 1:
            raise ValueError("manual_irreps length must match num_interactions + 1")
        scale = self._validate_affine(
            "energy_scale",
            self.energy_scale,
            self.energy_scale_layout,
            default_value=1.0,
        )
        bias = self._validate_affine(
            "atomic_energy_bias",
            self.atomic_energy_bias,
            self.atomic_energy_bias_layout,
            default_value=0.0,
        )
        conv_denominators = self.conv_denominators
        if conv_denominators is None:
            conv_denominators = (1.0,) * self.num_interactions
        if len(conv_denominators) != self.num_interactions:
            raise ValueError("conv_denominators length must match num_interactions")
        self_connection_types = (
            (self.self_connection_type,) * self.num_interactions
            if isinstance(self.self_connection_type, str)
            else self.self_connection_type
        )
        if len(self_connection_types) != self.num_interactions:
            raise ValueError("self_connection_type length must match num_interactions")

        hidden_irreps = self.hidden_irreps
        if hidden_irreps is None:
            hidden_irreps = " + ".join(
                f"{self.hidden_channels}x{ell}{'e' if not self.is_parity or ell % 2 == 0 else 'o'}"
                for ell in range(resolved_node + 1)
            )
        object.__setattr__(self, "lmax_node", resolved_node)
        object.__setattr__(self, "lmax_edge", resolved_edge)
        object.__setattr__(self, "hidden_irreps", hidden_irreps)
        object.__setattr__(self, "energy_scale", scale)
        object.__setattr__(self, "atomic_energy_bias", bias)
        object.__setattr__(self, "conv_denominators", conv_denominators)
        return self

    @property
    def self_connection_types(self) -> tuple[SelfConnectionKind, ...]:
        """Return one validated self-connection choice per interaction."""
        if isinstance(self.self_connection_type, str):
            return (self.self_connection_type,) * self.num_interactions
        return self.self_connection_type

    def _validate_affine(
        self,
        name: str,
        value: AffineParameters | None,
        layout: AffineLayout,
        *,
        default_value: float,
    ) -> AffineParameters:
        """Validate one explicit affine layout without inferring or expanding it.

        Parameters
        ----------
        name : str
            Configuration field name used in validation errors.
        value : AffineParameters or None
            Scalar, species, task, or task-by-species values to validate.
        layout : AffineLayout
            Declared interpretation that determines the expected tuple shape.
        default_value : float
            Value repeated across the declared layout when ``value`` is ``None``.

        Returns
        -------
        AffineParameters
            Explicit values, or a tuple expanded to the declared layout.
        """
        num_species = len(self.atomic_numbers)
        num_tasks = self.num_tasks
        if value is None:
            if layout == "scalar":
                return default_value
            if layout == "atomic_number":
                return (default_value,) * num_species
            if layout == "task":
                return (default_value,) * num_tasks
            return tuple((default_value,) * num_species for _ in range(num_tasks))
        if layout == "scalar":
            is_valid = isinstance(value, float)
        elif layout == "atomic_number":
            is_valid = (
                isinstance(value, tuple)
                and len(value) == num_species
                and all(isinstance(item, float) for item in value)
            )
        elif layout == "task":
            is_valid = (
                isinstance(value, tuple)
                and len(value) == num_tasks
                and all(isinstance(item, float) for item in value)
            )
        else:
            is_valid = (
                isinstance(value, tuple)
                and len(value) == num_tasks
                and all(
                    isinstance(row, tuple)
                    and len(row) == num_species
                    and all(isinstance(item, float) for item in row)
                    for row in value
                )
            )
        if not is_valid:
            raise ValueError(f"{name} shape must match its declared {layout} layout")
        return value

    @property
    def num_tasks(self) -> int:
        """Return the checkpoint task count, with one implicit task when absent."""
        return len(self.task_names) if self.task_names else 1

    @property
    def is_multimodal(self) -> bool:
        """Whether calls require a scalar task index."""
        return bool(self.task_names)
