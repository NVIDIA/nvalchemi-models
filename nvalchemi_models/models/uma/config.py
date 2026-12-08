# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and checkpoint semantics for the native UMA core."""

from __future__ import annotations

__all__ = ("UMAConfig", "UMAMergeConditioning")

import math
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictInt,
    field_validator,
    model_validator,
)

DEFAULT_CONDITIONING_SLOTS = ("default",)
DEFAULT_TASK_NAMES = ("default",)
DEFAULT_PUBLIC_TO_SLOT = (0,)


class UMAMergeConditioning(BaseModel):
    """Required exemplar conditions folded into a dense UMA representation.

    All fields are required. Values are immutable, extra fields are rejected,
    and integer fields accept integers only. ``atomic_numbers`` is a sorted,
    unique tuple of positive atomic numbers below the model's
    :attr:`UMAConfig.element_table_size`; ``counts`` contains the matching
    positive counts, one per atomic number. Their normalized fractions define
    the composition route, so later structures may use different atom counts
    only when they preserve those fractions. The count tuple need not be
    reduced.

    ``charge`` is the exemplar's total charge in integer elementary-charge
    units. ``spin_multiplicity`` is the normalized integer ``2S + 1``; the
    public UMA ``spin`` input uses ``2S`` and is converted before it is stored
    here. Both must be within the corresponding ranges in :class:`UMAConfig`.
    ``task_index`` is a zero-based index into ``UMAConfig.task_names``. These
    three values must match the route used by later calls to a merged model.

    Parameters
    ----------
    atomic_numbers : tuple[int, ...]
        Required sorted, unique positive atomic numbers, with no physical
        units. Each value indexes the corresponding atomic-number tables.
    counts : tuple[int, ...]
        Required positive atom counts aligned with ``atomic_numbers``; their
        normalized ratios determine routing. Counts have no physical units.
    charge : int
        Required integer total charge in elementary-charge units.
    spin_multiplicity : int
        Required dimensionless integer spin multiplicity ``2S + 1``.
    task_index : int
        Required zero-based task row index.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    atomic_numbers: tuple[StrictInt, ...]
    counts: tuple[StrictInt, ...]
    charge: StrictInt
    spin_multiplicity: StrictInt
    task_index: StrictInt

    @field_validator("atomic_numbers", "counts", mode="before")
    @classmethod
    def _integer_tuple(cls, value: object) -> object:
        if not isinstance(value, list | tuple) or any(
            not isinstance(item, int) or isinstance(item, bool) for item in value
        ):
            raise ValueError("merge conditioning arrays must contain integers")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_counts(self) -> Self:
        if not self.atomic_numbers or len(self.atomic_numbers) != len(self.counts):
            raise ValueError("merge conditioning requires one positive count per element")
        if tuple(sorted(set(self.atomic_numbers))) != self.atomic_numbers:
            raise ValueError("merge conditioning atomic_numbers must be sorted and unique")
        if any(number <= 0 for number in self.atomic_numbers):
            raise ValueError("merge conditioning atomic numbers must be positive")
        if any(count <= 0 for count in self.counts):
            raise ValueError("merge conditioning counts must be positive")
        return self


class UMAConfig(BaseModel):
    """Validated UMA architecture, conditioning, and energy calibration.

    Every field has a default; no field is required at construction. The
    configuration keeps public task selection, internal conditioning rows,
    readout rows, and task-indexed calibration tables separate. Task-indexed
    sequences use the order of :attr:`task_names`, while element tables use
    atomic-number indices. An empty ``energy_scale`` selects identity scale;
    empty ``system_energy_offset`` and ``self_atomic_energies`` omit those
    terms. Empty ``default_charge`` and ``default_spin_multiplicity`` inputs
    are resolved from ``task_names`` as described below.

    Parameters
    ----------
    element_table_size : int, default=100
        Number of atomic-number table rows; unit: rows. Atomic number ``Z`` is
        the row index and must be less than this capacity. This is table
        capacity, not a whitelist of supported elements.
    sphere_channels : int, default=128
        Width of the spherical node feature channels; unit: channels. It is
        not task-indexed.
    hidden_channels : int, default=128
        Hidden width used by interaction blocks; unit: channels. It is not
        task-indexed.
    num_interactions : int, default=4
        Number of spectral interaction blocks; unit: blocks. It is not
        task-indexed.
    num_experts : int, default=64
        Number of experts in each MoLE-routed layer; unit: experts. It is not
        task-indexed.
    lmax : int, default=2
        Maximum spherical-harmonic degree represented by the backbone; unit:
        degree. It is not task-indexed and must satisfy ``mmax <= lmax <= 4``.
    mmax : int, default=2
        Maximum spherical-harmonic order represented by the backbone; unit:
        order. It is not task-indexed and must satisfy ``0 <= mmax <= lmax``.
    num_radial_basis : int, default=32
        Number of shifted-Gaussian radial features; unit: basis functions. It
        is not task-indexed. Including the radial endpoint requires at least
        two basis functions.
    cutoff : float, default=6.0
        Neighbor cutoff distance in Angstroms. It is not task-indexed and must
        be finite and positive.
    radial_endpoint : {``"exclude"``, ``"include"``}, default=``"include"``
        Whether the inferred radial centers exclude or include the cutoff
        endpoint. It is not task-indexed; centers are inferred from
        ``cutoff`` and ``num_radial_basis``. This choice has no physical units.
    radial_width_coefficient : float, default=0.125
        Positive dimensionless multiplier in the inverse-square radial basis
        spacing width rule. It is not task-indexed.
    radial_mlp_hidden_channels : tuple[int, ...], default=(128, 128)
        Hidden widths of the radial MLP; unit: channels. This tuple is not
        task-indexed and must contain positive widths.
    edge_degree_rescale : float, default=5.0
        Positive dimensionless rescaling applied to edge-degree features. It
        is not task-indexed.
    cutoff_exponent : int, default=5
        Positive exponent of the polynomial cutoff envelope; unit: exponent.
        It is not task-indexed.
    normalization_eps : float, default=1e-5
        Positive dimensionless numerical epsilon used by feature
        normalization. It is not task-indexed.
    charge_min : int, default=-100
        Inclusive minimum total charge accepted by the configured embedding;
        unit: elementary charges. It is not task-indexed.
    charge_max : int, default=100
        Inclusive maximum total charge accepted by the configured embedding;
        unit: elementary charges. It is not task-indexed.
    charge_index_offset : int, default=100
        Integer added to charge values to obtain non-negative embedding row
        indices; unit: rows. It is not task-indexed.
    charge_balanced_channels : tuple[int, ...], default=(0, 1, 2)
        Spherical feature channel indices adjusted to enforce the charge
        balance. The only supported values are empty or ``(0, 1, 2)``; these
        are channel indices, not task or element indices.
    spin_multiplicity_min : int, default=0
        Inclusive minimum normalized spin multiplicity; unit: dimensionless
        integer multiplicity. Public input ``spin`` is ``2S`` and is
        incremented once before lookup. It is not task-indexed.
    spin_multiplicity_max : int, default=100
        Inclusive maximum normalized spin multiplicity; unit: dimensionless
        integer multiplicity. It is not task-indexed.
    spin_multiplicity_index_offset : int, default=0
        Integer added to spin multiplicity to obtain a non-negative embedding
        row index; unit: rows. It is not task-indexed.
    coefficient_floor : float, default=0.005
        Non-negative dimensionless value added to each expert's softmax route
        coefficient. The result is not renormalized. It is not task-indexed.
    mole_dropout : float, default=0.05
        Training-time dropout probability applied to MoLE routing logits;
        unit: probability in ``[0, 1)``. It is not task-indexed.
    composition_dropout : float, default=0.1
        Training-time probability of dropping each atom embedding while
        forming the per-structure composition route; unit: probability in
        ``[0, 1)``. It is not task-indexed.
    random_gamma : bool, default=True
        Whether training and optimized inference sample a random angle around
        each edge direction for the Wigner rotation. Canonical evaluation uses
        a zero angle. It is not task-indexed, has no physical units, and is not
        inferred.
    task_names : tuple[str, ...], default=(``"default"``,)
        Unique non-empty public task names. Tuple order defines zero-based public task
        indices and the row order of task-indexed configuration and calibration tables.
        A scalar task selector chooses one task for the entire invocation; returned
        energies have no task axis. Names have no physical units and do not infer
        internal slot order.
    conditioning_slots : tuple[str, ...], default=(``"default"``,)
        Unique non-empty names for internal system-conditioning embedding
        rows. Tuple order defines zero-based conditioning-slot indices;
        ``public_to_conditioning`` maps tasks to these rows. Names have no
        physical units.
    public_to_conditioning : tuple[int, ...], default=(0,)
        One zero-based conditioning-slot index for each ``task_names`` entry,
        in task order. Values index ``conditioning_slots``; length must equal
        the number of tasks. Indices are dimensionless.
    readout_slots : tuple[str, ...], default=(``"default"``,)
        Unique non-empty names for source energy-readout rows. Tuple order
        defines readout row indices independently of task and conditioning
        order. Names have no physical units.
    public_to_readout : tuple[int, ...], default=(0,)
        One zero-based energy-readout row index for each ``task_names`` entry,
        in task order. Values index ``readout_slots``; length must equal the
        number of tasks. Indices are dimensionless.
    default_charge : tuple[int, ...], default=()
        One total-charge default per task, in ``task_names`` order and in
        elementary-charge units. An omitted or empty tuple is inferred as
        zero for every task; explicit values must lie in the configured
        charge range.
    default_spin_multiplicity : tuple[int, ...], default=()
        One normalized spin-multiplicity default per task, in
        ``task_names`` order. An omitted or empty tuple is inferred as one for
        the task named ``"omol"`` and zero for every other task. Values are
        dimensionless integer ``2S + 1`` multiplicities (not public ``2S``)
        and must lie in the configured range.
    energy_scale : tuple[float, ...], default=()
        Optional finite, dimensionless multiplicative scale for the neural
        atomic energy, with one value per task in ``task_names`` order. An
        empty tuple means identity scale; the fixed self-atomic baseline is
        added separately and is not multiplied by this scale.
    system_energy_offset : tuple[float, ...], default=()
        Optional finite graph-level energy offset in eV, with one value per
        task in ``task_names`` order. It is added once after atomic energies
        are pooled for each system; an empty tuple means no offset.
    self_atomic_energies : tuple[tuple[float, ...], ...], default=()
        Optional fixed atomic reference energies in eV, stored with one row
        per ``task_names`` entry and one column per atomic-number index from
        zero through ``element_table_size - 1``. Empty means no reference
        baseline. These values are not trainable and are added independently
        of ``energy_scale``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    element_table_size: int = 100
    sphere_channels: int = 128
    hidden_channels: int = 128
    num_interactions: int = 4
    num_experts: int = 64
    lmax: int = 2
    mmax: int = 2
    num_radial_basis: int = 32
    cutoff: float = 6.0
    radial_endpoint: Literal["exclude", "include"] = "include"
    radial_width_coefficient: float = 0.125
    radial_mlp_hidden_channels: tuple[int, ...] = (128, 128)
    edge_degree_rescale: float = 5.0
    cutoff_exponent: int = 5
    normalization_eps: float = 1e-5

    charge_min: int = -100
    charge_max: int = 100
    charge_index_offset: int = 100
    charge_balanced_channels: tuple[StrictInt, ...] = (0, 1, 2)
    spin_multiplicity_min: int = 0
    spin_multiplicity_max: int = 100
    spin_multiplicity_index_offset: int = 0

    coefficient_floor: float = 0.005
    mole_dropout: float = 0.05
    composition_dropout: float = 0.1
    random_gamma: bool = True

    task_names: tuple[str, ...] = DEFAULT_TASK_NAMES
    conditioning_slots: tuple[str, ...] = DEFAULT_CONDITIONING_SLOTS
    public_to_conditioning: tuple[int, ...] = DEFAULT_PUBLIC_TO_SLOT
    readout_slots: tuple[str, ...] = DEFAULT_CONDITIONING_SLOTS
    public_to_readout: tuple[int, ...] = DEFAULT_PUBLIC_TO_SLOT
    default_charge: tuple[StrictInt, ...] = ()
    default_spin_multiplicity: tuple[StrictInt, ...] = ()
    energy_scale: tuple[float, ...] = ()
    system_energy_offset: tuple[float, ...] = ()
    self_atomic_energies: tuple[tuple[float, ...], ...] = ()

    @field_validator("charge_balanced_channels", mode="before")
    @classmethod
    def _integer_channel_tuple(cls, value: object) -> object:
        if not isinstance(value, list | tuple) or any(
            not isinstance(item, int) or isinstance(item, bool) for item in value
        ):
            raise ValueError("charge_balanced_channels must contain integer channel indices")
        return tuple(value)

    @model_validator(mode="before")
    @classmethod
    def _resolve_task_conditioning_defaults(cls, value: Any) -> Any:
        """Resolve omitted per-task charge and spin-multiplicity defaults."""
        if not isinstance(value, dict):
            return value
        result = dict(value)
        tasks = result.get("task_names", DEFAULT_TASK_NAMES)
        if not isinstance(tasks, list | tuple):
            return result
        tasks = tuple(tasks)
        default_charge = result.get("default_charge")
        if "default_charge" not in result or (
            isinstance(default_charge, list | tuple) and not default_charge
        ):
            result["default_charge"] = (0,) * len(tasks)
        default_spin_multiplicity = result.get("default_spin_multiplicity")
        if "default_spin_multiplicity" not in result or (
            isinstance(default_spin_multiplicity, list | tuple) and not default_spin_multiplicity
        ):
            result["default_spin_multiplicity"] = tuple(
                1 if name == "omol" else 0 for name in tasks
            )
        return result

    @model_validator(mode="after")
    def _validate_config(self) -> Self:
        positive = {
            "element_table_size": self.element_table_size,
            "sphere_channels": self.sphere_channels,
            "hidden_channels": self.hidden_channels,
            "num_interactions": self.num_interactions,
            "num_experts": self.num_experts,
            "num_radial_basis": self.num_radial_basis,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"UMA dimensions must be positive: {', '.join(invalid)}")
        if self.radial_endpoint == "include" and self.num_radial_basis < 2:
            raise ValueError("radial_endpoint='include' requires at least two distance bases")
        if self.charge_balanced_channels not in ((), (0, 1, 2)):
            raise ValueError("charge_balanced_channels must be empty or (0, 1, 2)")
        if self.charge_balanced_channels and self.sphere_channels < 3:
            raise ValueError("sphere_channels must be at least 3 for charge balancing")
        if not self.radial_mlp_hidden_channels or any(
            width <= 0 for width in self.radial_mlp_hidden_channels
        ):
            raise ValueError("radial_mlp_hidden_channels must contain positive widths")
        if self.cutoff_exponent <= 0:
            raise ValueError("cutoff_exponent must be positive")
        if not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        for name, value in (
            ("radial_width_coefficient", self.radial_width_coefficient),
            ("edge_degree_rescale", self.edge_degree_rescale),
            ("normalization_eps", self.normalization_eps),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.mmax <= self.lmax <= 4:
            raise ValueError("UMA requires 0 <= mmax <= lmax <= 4")

        if self.charge_min > self.charge_max or self.charge_min + self.charge_index_offset < 0:
            raise ValueError("charge range and embedding offset are incompatible")
        if (
            self.spin_multiplicity_min > self.spin_multiplicity_max
            or self.spin_multiplicity_min + self.spin_multiplicity_index_offset < 0
        ):
            raise ValueError("spin multiplicity range and embedding offset are incompatible")
        if not math.isfinite(self.coefficient_floor) or self.coefficient_floor < 0:
            raise ValueError("coefficient_floor must be finite and non-negative")
        for name, value in (
            ("mole_dropout", self.mole_dropout),
            ("composition_dropout", self.composition_dropout),
        ):
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be finite and in [0, 1)")

        for name, values in (
            ("task_names", self.task_names),
            ("conditioning_slots", self.conditioning_slots),
            ("readout_slots", self.readout_slots),
        ):
            if not values or any(not value for value in values) or len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique non-empty names")
        for name, mapping, slots in (
            ("public_to_conditioning", self.public_to_conditioning, self.conditioning_slots),
            ("public_to_readout", self.public_to_readout, self.readout_slots),
        ):
            if len(mapping) != len(self.task_names):
                raise ValueError(f"{name} must have one entry per public task")
            if any(index < 0 or index >= len(slots) for index in mapping):
                raise ValueError(f"{name} contains an index outside its slot table")
        if len(self.default_charge) != len(self.task_names):
            raise ValueError("default_charge must contain one value per public task")
        if len(self.default_spin_multiplicity) != len(self.task_names):
            raise ValueError("default_spin_multiplicity must contain one value per public task")
        if any(not self.charge_min <= value <= self.charge_max for value in self.default_charge):
            raise ValueError("default_charge values must be within the configured charge range")
        if any(
            not self.spin_multiplicity_min <= value <= self.spin_multiplicity_max
            for value in self.default_spin_multiplicity
        ):
            raise ValueError("default_spin_multiplicity values must be within the configured range")
        if self.energy_scale and (
            len(self.energy_scale) != len(self.task_names)
            or any(not math.isfinite(value) for value in self.energy_scale)
        ):
            raise ValueError(
                "energy_scale must be omitted or contain one finite value per public task"
            )
        if self.system_energy_offset and (
            len(self.system_energy_offset) != len(self.task_names)
            or any(not math.isfinite(value) for value in self.system_energy_offset)
        ):
            raise ValueError(
                "system_energy_offset must be omitted or contain one finite value per public task"
            )
        if self.self_atomic_energies and (
            len(self.self_atomic_energies) != len(self.task_names)
            or any(len(row) != self.element_table_size for row in self.self_atomic_energies)
            or any(not math.isfinite(value) for row in self.self_atomic_energies for value in row)
        ):
            raise ValueError(
                "self_atomic_energies must be finite with shape (public tasks, elements)"
            )
        return self

    def task_index(self, name: str) -> int:
        """Return the public task index for a configured task name.

        Parameters
        ----------
        name : str
            Name from :attr:`task_names`.

        Returns
        -------
        int
            Zero-based index of ``name`` in :attr:`task_names`.

        Raises
        ------
        ValueError
            If ``name`` is not a configured public task.
        """
        try:
            return self.task_names.index(name)
        except ValueError as error:
            raise ValueError(f"unknown UMA task: {name}") from error

    @property
    def num_public_tasks(self) -> int:
        """Number of public task selectors."""
        return len(self.task_names)

    @property
    def num_conditioning_slots(self) -> int:
        """Number of dataset-conditioned system embeddings."""
        return len(self.conditioning_slots)

    @property
    def num_readout_slots(self) -> int:
        """Number of task rows in the source energy head."""
        return len(self.readout_slots)

    @property
    def num_charge_embeddings(self) -> int:
        """Number of charge embedding rows implied by the configured offset."""
        return self.charge_max + self.charge_index_offset + 1

    @property
    def num_spin_multiplicity_embeddings(self) -> int:
        """Number of spin-multiplicity rows implied by the configured offset."""
        return self.spin_multiplicity_max + self.spin_multiplicity_index_offset + 1
