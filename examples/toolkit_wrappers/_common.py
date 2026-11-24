# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private input and output adaptation shared by the Toolkit examples."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from typing import Any, cast

import torch
from nvalchemi._typing import ModelOutputs
from nvalchemi.data import AtomicData, Batch
from nvalchemi.models.base import (
    BaseModelMixin,
    ModelConfig,
    NeighborConfig,
    NeighborListFormat,
)
from torch import nn

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import validate_execution
from nvalchemi_models.geometry import coo_geometry, matrix_geometry
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import ForcesFromEnergy, ModelSpec, StressFromEnergy

_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
}
_INT32_MIN = torch.iinfo(torch.int32).min
_INT32_MAX = torch.iinfo(torch.int32).max
_CONDITIONING_FIELDS = ("charge", "spin", "task_index")


def _validate_live_execution(
    native: nn.Module,
    request: PotentialRequest,
    execution: Callable[..., Mapping[str, torch.Tensor]] | None,
    *,
    training: bool,
) -> None:
    """Check public execution capabilities and require the registered live state."""
    live = execution is None or getattr(getattr(execution, "report", None), "state", None) == "live"
    if not live:
        # Check association through the public API before rejecting ownership;
        # final derivative capabilities cannot make specialized state live.
        validate_execution(native, PotentialRequest(("energy",)), execution=execution)
        raise ValueError(
            "Toolkit wrappers require live execution; prepare_execution(native, state='live') "
            "or pass the plain native model. Specialized execution is supported by Models runners."
        )
    validate_execution(native, request, execution=execution, training=training)


class ToolkitWrapper(nn.Module, BaseModelMixin):
    """Adapt Toolkit graph containers to one native Models mapping call."""

    expected_model_type: type[nn.Module]
    expected_layout: str

    def __init__(
        self,
        native: nn.Module,
        *,
        execution: Callable[..., Mapping[str, torch.Tensor]] | None = None,
        active_outputs: Iterable[str] = ("energy", "forces"),
        create_graph: bool = False,
        training: bool = False,
        _bound_task_index: int | None = None,
    ) -> None:
        """Register a native child and configure the Toolkit-facing contract.

        Parameters
        ----------
        native : torch.nn.Module
            The Models family module whose parameters remain visible to
            optimizers and whose public ``spec`` controls input adaptation.
        execution : callable or None, optional
            Optional callable returned by ``prepare_execution(native)``. Models
            checks its native association and route support; it is invoked as
            ``execution(inputs, halo=...)``.
        active_outputs : iterable of str, optional
            Initial output selection, by default energy and forces.
        create_graph : bool, optional
            Retain differentiable force and stress graphs when requested.
        training : bool, optional
            Require parameter gradients, independently of module mode. This also
            retains derivative graphs for force and stress losses.

        Raises
        ------
        TypeError
            If the native module or execution object has an unsupported shape.
        ValueError
            If the family, layout, output recipes, or active outputs are invalid.
        """
        super().__init__()
        spec = getattr(native, "spec", None)
        if not isinstance(native, nn.Module) or not isinstance(spec, ModelSpec):
            raise TypeError("Toolkit examples require a torch module with a public ModelSpec")
        if not isinstance(native, self.expected_model_type):
            raise ValueError(
                f"{type(self).__name__} requires {self.expected_model_type.__name__}, "
                f"got {type(native).__name__}"
            )
        if len(spec.neighbors) != 1 or spec.neighbors[0].layout != self.expected_layout:
            raise ValueError(
                f"{type(self).__name__} requires one {self.expected_layout!r} neighbor relation"
            )
        self._validate_pipeline_recipes(spec)
        if execution is not None and not callable(execution):
            raise TypeError("execution must be a callable prepared mapping or None")

        selected = frozenset(active_outputs)
        self._validate_active_outputs(selected, spec)
        _validate_live_execution(native, PotentialRequest(selected), execution, training=training)
        self.native = native
        if _bound_task_index is not None:
            self.register_buffer(
                "_bound_task_index",
                torch.tensor(_bound_task_index, dtype=torch.int32, device=native.device),
                persistent=False,
            )
        # Prepared execution is a callable associated with ``native``, not a
        # second module/state owner. Keep it outside nn.Module registration.
        object.__setattr__(self, "_execution", execution)
        self.create_graph = bool(create_graph)
        self.training_intent = bool(training)

        required = frozenset(name for name in spec.conditioning if name in spec.required_inputs)
        if "task_index" in spec.required_inputs and _bound_task_index is None:
            required |= frozenset({"task_index"})
        optional = frozenset(spec.conditioning) - required
        if _bound_task_index is not None and "task_index" in spec.required_inputs:
            optional |= frozenset({"task_index"})
        optional |= frozenset({"cell", "pbc"})
        if self.expected_layout == "coo":
            optional |= frozenset({"neighbor_list_shifts", "shifts"})
        else:
            optional |= frozenset({"neighbor_matrix_shifts"})
        self.model_config = ModelConfig(
            outputs=frozenset(spec.outputs),
            autograd_outputs=frozenset({"forces", "stress"}),
            autograd_inputs=frozenset({"positions"}),
            required_inputs=required,
            optional_inputs=optional,
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=NeighborConfig(
                cutoff=spec.neighbors[0].cutoff,
                format=(
                    NeighborListFormat.COO
                    if self.expected_layout == "coo"
                    else NeighborListFormat.MATRIX
                ),
                half_list=False,
                skin=0.0,
            ),
            active_outputs=set(selected),
        )

    @staticmethod
    def _validate_pipeline_recipes(spec: ModelSpec) -> None:
        """Require pipeline force and stress recipes derived directly from energy.

        Parameters
        ----------
        spec : ModelSpec
            Public family specification inspected when the wrapper is built.

        Raises
        ------
        ValueError
            If forces or stress are direct, have contributions, or derive from a source
            other than ``energy``. The Toolkit pipeline would otherwise
            differentiate the wrong quantity or count a contribution twice.
        """
        for name, recipe in spec.outputs.items():
            if name == "forces":
                supported = isinstance(recipe, ForcesFromEnergy) and recipe.source == "energy"
            elif name == "stress":
                supported = isinstance(recipe, StressFromEnergy) and recipe.source == "energy"
            else:
                continue
            if not supported or recipe.contribution is not None:
                raise ValueError(
                    f"Toolkit pipeline examples support only uncorrected {name} "
                    "derived from energy; use CombinedCalculation and ToolkitCombinedWrapper "
                    "in a direct group for this recipe"
                )

    @staticmethod
    def _validate_active_outputs(active: Iterable[str], spec: ModelSpec) -> None:
        """Require a nonempty selection of names declared by the native model.

        Parameters
        ----------
        active : iterable of str
            Output names requested for the current wrapper call.
        spec : ModelSpec
            Specification containing the model's declared output names.

        Raises
        ------
        ValueError
            If ``active`` is empty or includes an undeclared output name.
        """
        if not active:
            raise ValueError("active_outputs must select at least one declared output")
        invalid = set(active) - spec.outputs.keys()
        if invalid:
            raise ValueError(f"unsupported active outputs: {sorted(invalid)}")

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return declared embedding output shapes.

        Returns
        -------
        dict[str, tuple[int, ...]]
            Empty mapping because these adapters expose model properties but no
            embedding outputs.
        """
        return {}

    def compute_embeddings(self, data: AtomicData | Batch, **kwargs: Any) -> None:
        """Reject Toolkit embedding requests, which these adapters do not expose.

        Parameters
        ----------
        data : AtomicData or Batch
            Toolkit graph container supplied to the embedding hook.
        **kwargs : Any
            Additional Toolkit embedding options. They are not interpreted.

        Raises
        ------
        NotImplementedError
            These wrappers expose property and derivative outputs only.
        """
        raise NotImplementedError("Models Alpha Toolkit examples do not expose embeddings")

    def direct_derivative_keys(self) -> set[str]:
        """Declare which derivative outputs the wrapped core computes directly.

        Returns
        -------
        set[str]
            Empty set because force and stress outputs are resolved from energy
            by autograd rather than emitted as direct core outputs.
        """
        return set()

    def distribution_spec(self, strategy: Any = None) -> None:
        """Declare whether this wrapper supports Toolkit distributed execution.

        Parameters
        ----------
        strategy : Any or None, optional
            Toolkit distribution strategy. It is unused because these model
            routes do not provide a distributed algorithm.

        Returns
        -------
        None
            No distribution specification is available.
        """
        return None

    def distributed_setup(self, ctx: Any) -> None:
        """Reject Toolkit distributed setup for an unsupported native route.

        Parameters
        ----------
        ctx : Any
            Toolkit distributed execution context.

        Raises
        ------
        NotImplementedError
            The wrapped native families do not implement distributed or halo
            execution through this adapter.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement Toolkit distributed execution"
        )

    def distributed_teardown(self) -> None:
        """Clear the Toolkit distribution context, if one was set.

        Returns
        -------
        None
            The distribution context is cleared. Repeated calls are safe.
        """
        self._dist_ctx = None

    def forward(self, data: AtomicData | Batch, **kwargs: Any) -> ModelOutputs:
        """Evaluate one Toolkit container and return selected native properties.

        Parameters
        ----------
        data : AtomicData or Batch
            Graph input with floating ``positions [N,3]`` in Angstrom and
            integer ``atomic_numbers [N]``. A ``Batch`` also supplies integer
            ``batch_idx [N]`` and ``batch_ptr [B+1]``. Optional cells are
            ``[B,3,3]`` in Angstrom (a single ``AtomicData`` may use ``[3,3]``);
            optional PBC flags are boolean ``[B,3]`` (or ``[3]`` for one
            system). COO models consume Toolkit ``neighbor_list [E,2]`` with
            sender then receiver, plus optional lattice or Cartesian image
            shifts ``[E,3]``. Matrix models consume ``neighbor_matrix [N,K]``,
            counts ``[N]`` and optional shifts ``[N,K,3]``; each row is a
            receiver/center with neighbor/sender entries. Required model
            conditioning follows the native specification.
        **kwargs
            Accepts only ``halo`` and forwards it unchanged to the native
            execution callable. Current native routes reject unsupported
            non-None halo contexts.

        Returns
        -------
        ModelOutputs
            Plain ``dict`` containing exactly the active output tensors, sorted
            by name. Output names, shapes and units follow the native
            specification; for example, energy is ``[B,1]`` in eV, forces are
            ``[N,3]`` in eV/Angstrom, and stress is ``[B,3,3]`` in eV/Angstrom³.

        Raises
        ------
        TypeError
            If ``data`` is not a Toolkit ``AtomicData`` or ``Batch``, or a
            supplied field is not a tensor.
        ValueError
            If required fields are missing, tensor domains or shapes are
            invalid, unsupported conditioning is supplied, or mutable active
            outputs violate the native model contract.
        """
        extra = kwargs.keys() - {"halo"}
        if extra:
            raise TypeError(f"unexpected forward arguments: {sorted(extra)}")
        halo = kwargs.get("halo")
        active = self.model_config.active_outputs
        selected = self.model_config.outputs if active is None else frozenset(active)
        self._validate_active_outputs(selected, self.native.spec)
        self._validate_pipeline_recipes(self.native.spec)

        derive_forces = "forces" in selected and isinstance(
            self.native.spec.outputs["forces"], ForcesFromEnergy
        )
        derive_stress = "stress" in selected and isinstance(
            self.native.spec.outputs["stress"], StressFromEnergy
        )
        needs_derivatives = derive_forces or derive_stress
        needs_autograd = needs_derivatives or self.training_intent
        if needs_autograd and torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Energy-derived outputs and training require autograd; "
                "use torch.no_grad() instead of torch.inference_mode()."
            )

        context = torch.enable_grad() if needs_autograd else nullcontext()
        with context:
            batch = _toolkit_inputs(
                self.native,
                data,
                self.expected_layout,
                bound_task_index=getattr(self, "_bound_task_index", None),
            )
            validate_values = bool(getattr(self.native, "validate_inputs", False))
            if self.expected_layout == "coo":
                inputs, geometry = coo_geometry(
                    batch,
                    forces=derive_forces,
                    stress=derive_stress,
                    validate_inputs=validate_values,
                )
            else:
                inputs, geometry = matrix_geometry(
                    batch,
                    forces=derive_forces,
                    stress=derive_stress,
                    validate_inputs=validate_values,
                )

            execution = self._execution
            _validate_live_execution(
                self.native,
                PotentialRequest(selected),
                execution,
                training=self.training_intent,
            )
            outputs = (
                self.native(inputs, halo=halo)
                if execution is None
                else execution(inputs, halo=halo)
            )
            if not isinstance(outputs, Mapping):
                raise TypeError("native model execution must return a tensor mapping")
            result = resolve_outputs(
                outputs,
                geometry,
                PotentialRequest(selected),
                spec=self.native.spec,
                create_graph=self.create_graph or self.training_intent,
                retain_graph=self.create_graph or self.training_intent,
                inputs=inputs,
                validate_inputs=validate_values,
            )
            return cast(ModelOutputs, result)


def _toolkit_inputs(
    native: nn.Module,
    data: AtomicData | Batch,
    layout: str,
    *,
    bound_task_index: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Translate one Toolkit container into the Models geometry input mapping.

    Parameters
    ----------
    native : torch.nn.Module
        Native module whose ``spec`` defines conditioning and input domains.
    data : AtomicData or Batch
        Input coordinates ``positions [N,3]`` in Angstrom, integer atomic
        numbers ``[N]``, and Toolkit neighbor fields. Optional cells use
        ``[B,3,3]`` in Angstrom and PBC flags use boolean ``[B,3]``; a single
        ``AtomicData`` may provide ``cell [3,3]`` and ``pbc [3]``.
    layout : {"coo", "matrix"}
        Neighbor representation selected from the native model specification.

    Returns
    -------
    dict[str, torch.Tensor]
        New mapping with Models grouping indices in int32. COO input rows
        ``neighbor_list [E,2]`` (sender, receiver) become the transposed view
        ``edge_index [2,E]``; integer lattice shifts require a cell, while
        floating Cartesian ``shifts [E,3]`` are used without one. Matrix input
        uses ``neighbor_matrix [N,K]`` with receiver/center rows, sender/neighbor
        entries, and counts ``num_neighbors [N]``; valid-prefix padding remains
        for ``matrix_geometry`` to mask. The position graph is preserved and
        output vectors are prepared later by the public geometry functions.

    Raises
    ------
    TypeError
        If the container or a supplied field is not a tensor of the expected
        Toolkit container type.
    ValueError
        If required fields, shapes, index ranges, shifts, or conditioning
        violate the selected native contract.
    """
    if isinstance(data, AtomicData):
        positions = _tensor_field(data, "positions", required=True)
        atomic_numbers = _tensor_field(data, "atomic_numbers", required=True)
        batch_idx = torch.zeros(
            atomic_numbers.shape[0], dtype=torch.int32, device=atomic_numbers.device
        )
        batch_ptr = torch.tensor(
            (0, atomic_numbers.shape[0]), dtype=torch.int32, device=atomic_numbers.device
        )
        batch_size = 1
    elif isinstance(data, Batch):
        positions = _tensor_field(data, "positions", required=True)
        atomic_numbers = _tensor_field(data, "atomic_numbers", required=True)
        batch_idx = _index_tensor(_tensor_field(data, "batch_idx", required=True), "batch_idx")
        batch_ptr = _index_tensor(_tensor_field(data, "batch_ptr", required=True), "batch_ptr")
        batch_size = batch_ptr.shape[0] - 1
    else:
        raise TypeError("data must be a Toolkit AtomicData or Batch")

    atomic_numbers32 = _index_tensor(atomic_numbers, "atomic_numbers")
    _validate_atomic_number_shape(atomic_numbers)

    result = {
        "positions": positions,
        "atomic_numbers": atomic_numbers32,
        "batch_idx": _index_tensor(batch_idx, "batch_idx"),
        "batch_ptr": _index_tensor(batch_ptr, "batch_ptr"),
    }

    cell = _tensor_field(data, "cell")
    if cell is not None:
        if isinstance(data, AtomicData) and cell.shape == (3, 3):
            cell = cell.unsqueeze(0)
        result["cell"] = cell
    pbc = _tensor_field(data, "pbc")
    if pbc is not None:
        if isinstance(data, AtomicData) and pbc.shape == (3,):
            pbc = pbc.unsqueeze(0)
        result["pbc"] = pbc

    _copy_conditioning(native, data, batch_size, result, bound_task_index=bound_task_index)
    if layout == "coo":
        edge_rows = _tensor_field(data, "neighbor_list", required=True)
        edge_rows = _index_tensor(edge_rows, "neighbor_list")
        if edge_rows.ndim != 2 or edge_rows.shape[1] != 2:
            raise ValueError("neighbor_list must have shape [E,2] with sender then receiver")
        # Toolkit stores [E,2]; Models consumes [2,E]. Keep this as one view.
        result["edge_index"] = edge_rows.transpose(0, 1)
        lattice_shifts = _tensor_field(data, "neighbor_list_shifts")
        cartesian_shifts = _tensor_field(data, "shifts")
        _copy_coo_shifts(
            data,
            result,
            edge_rows,
            lattice_shifts,
            cartesian_shifts,
            validate_values=bool(getattr(native, "validate_inputs", False)),
        )
    elif layout == "matrix":
        matrix = _index_tensor(
            _tensor_field(data, "neighbor_matrix", required=True), "neighbor_matrix"
        )
        counts = _index_tensor(_tensor_field(data, "num_neighbors", required=True), "num_neighbors")
        result["neighbor_matrix"] = matrix
        result["num_neighbors"] = counts
        shifts = _tensor_field(data, "neighbor_matrix_shifts")
        if shifts is not None:
            result["neighbor_matrix_shifts"] = shifts
    else:  # The wrapper constructor fixes this from the model's spec.
        raise ValueError(f"unsupported Toolkit neighbor layout {layout!r}")
    return result


def _tensor_field(
    data: AtomicData | Batch, name: str, *, required: bool = False
) -> torch.Tensor | None:
    """Read one optional Toolkit tensor field with a focused missing-field error."""
    value = getattr(data, name, None)
    if value is None:
        if required:
            raise ValueError(f"Toolkit input is missing required tensor {name!r}")
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Toolkit field {name!r} must be a tensor or None")
    return value


def _index_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
    """Validate int32 representability before converting a Toolkit index.

    Parameters
    ----------
    value : torch.Tensor
        Original signed or unsigned integer tensor.
    name : str
        Field name used in any validation error.

    Returns
    -------
    torch.Tensor
        The same values represented as int32 after checking the original
        values against the int32 range.

    Raises
    ------
    ValueError
        If ``value`` is not integer or any value cannot be represented in
        int32 without wrapping.
    """
    if value.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"{name} must have an integer dtype")
    if value.dtype == torch.int32:
        return value
    if value.dtype == torch.uint64:
        # The int32 boundary is exact in float64; every larger uint64 remains
        # above it, even when the uint64 value itself is not exactly representable.
        too_large = value.to(torch.float64) > _INT32_MAX
    elif value.dtype in {torch.uint8, torch.uint16, torch.uint32}:
        too_large = value.to(torch.int64) > _INT32_MAX
    else:
        comparable = value.to(torch.int64) if value.dtype in {torch.int8, torch.int16} else value
        too_large = (comparable < _INT32_MIN) | (comparable > _INT32_MAX)
    if bool(too_large.any()):
        raise ValueError(f"{name} values must fit in int32 before conversion")
    return value.to(torch.int32)


def _validate_atomic_number_shape(original: torch.Tensor) -> None:
    """Validate the Toolkit atomic-number shape after its integer check.

    Parameters
    ----------
    original : torch.Tensor
        Toolkit atomic numbers with required shape ``[N]``. Integer dtype and
        int32 representability are checked by ``_index_tensor`` first.

    Raises
    ------
    ValueError
        If the tensor is not one-dimensional.
    """
    if original.ndim != 1:
        raise ValueError("atomic_numbers must be a one-dimensional integer tensor")


def _copy_conditioning(
    native: nn.Module,
    data: AtomicData | Batch,
    batch_size: int,
    result: dict[str, torch.Tensor],
    *,
    bound_task_index: torch.Tensor | None = None,
) -> None:
    """Copy only accepted conditioning and preserve the meaning of omission.

    Parameters
    ----------
    native : torch.nn.Module
        Native module whose public specification declares accepted conditioning.
    data : AtomicData or Batch
        Toolkit container with optional ``charge``, ``spin`` and
        ``task_index`` fields.
    batch_size : int
        Number of systems, used to normalize graph values to ``[B]``.
    result : dict[str, torch.Tensor]
        Models input mapping updated in place with accepted conditioning.

    Raises
    ------
    ValueError
        If required conditioning is missing, an undeclared field is supplied,
        or a graph field has the wrong shape or unsafe declared conversion.
    """
    spec: ModelSpec = native.spec
    for name in _CONDITIONING_FIELDS:
        value = _tensor_field(data, name)
        if value is None:
            if name == "task_index" and bound_task_index is not None:
                result[name] = bound_task_index
            elif name in spec.required_inputs:
                raise ValueError(f"Toolkit input requires conditioning field {name!r}")
            continue
        if name not in spec.conditioning and name not in spec.required_inputs:
            raise ValueError(f"{type(native).__name__} does not accept conditioning field {name!r}")
        if name == "task_index":
            selected = _task_tensor(native, value, batch_size)
            if bound_task_index is not None:
                if int(selected.item()) != int(bound_task_index.item()):
                    raise ValueError("task_index conflicts with the wrapper-bound task_name")
                result[name] = bound_task_index
            else:
                result[name] = selected
            continue
        normalized = _graph_tensor(value, name, batch_size)
        if normalized.dtype != spec.tensors[name].native_dtype:
            normalized = prepare_inputs(native, {name: normalized}, auto_convert_inputs=True)[name]
        result[name] = normalized


def _graph_tensor(value: torch.Tensor, name: str, batch_size: int) -> torch.Tensor:
    """Normalize scalar or graph-column conditioning to shape ``[B]``.

    Parameters
    ----------
    value : torch.Tensor
        Conditioning as a scalar, ``[B]`` vector or ``[B,1]`` column.
    name : str
        Conditioning field name used in any validation error.
    batch_size : int
        Number of systems in the graph input.

    Returns
    -------
    torch.Tensor
        One value per system, using reshape/squeeze views where possible.

    Raises
    ------
    ValueError
        If a scalar is used for more than one system or the shape is not one
        of the supported forms.
    """
    if value.ndim == 0:
        if batch_size != 1:
            raise ValueError(f"{name} scalar is valid only for a single-system input")
        return value.reshape(1)
    if value.shape == (batch_size, 1):
        return value.squeeze(-1)
    if value.shape == (batch_size,):
        return value
    raise ValueError(f"{name} must have shape [B] or [B,1]")


def _task_tensor(native: nn.Module, value: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Validate a Toolkit task selector and normalize it to one int32 scalar.

    Parameters
    ----------
    native : torch.nn.Module
        Native task-conditioned model with a public task count in its config.
    value : torch.Tensor
        Integer task selector as a scalar or one value per system ``[B]``.
    batch_size : int
        Number of systems represented by the input container.

    Returns
    -------
    torch.Tensor
        Scalar int32 selector. Per-system selectors must all select the same
        task; a uniform selector is reduced to its first scalar value.

    Raises
    ------
    ValueError
        If the selector is not integer, has the wrong shape, exceeds int32,
        selects outside ``[0, num_tasks)``, is mixed across systems, or the
        native config declares no task domain.
    """
    if value.dtype not in _INTEGER_DTYPES:
        raise ValueError("task_index must have an integer dtype")
    if value.ndim == 0:
        scalar = _index_tensor(value, "task_index")
        selectors32 = scalar.reshape(1)
    elif value.shape == (batch_size,):
        scalar = None
        selectors32 = _index_tensor(value, "task_index")
    else:
        raise ValueError("task_index must be a scalar or one selector per system [B]")
    limit = _task_limit(native)
    if limit is None:
        raise ValueError("task_index is present but the native model declares no task domain")
    if selectors32.numel() == 0:
        raise ValueError("task_index cannot select an empty batch")
    if bool(((selectors32 < 0) | (selectors32 >= limit)).any()):
        raise ValueError(f"task_index values must lie in [0, {limit})")
    if selectors32.numel() > 1 and bool((selectors32 != selectors32[0]).any()):
        raise ValueError("mixed task_index values in one Toolkit batch are unsupported")
    return scalar if scalar is not None else selectors32[0]


def _task_limit(native: nn.Module) -> int | None:
    """Read the native config's public scalar task count, if declared.

    Parameters
    ----------
    native : torch.nn.Module
        Task-conditioned native model.

    Returns
    -------
    int or None
        First integer count among ``num_tasks`` and ``num_public_tasks``, or
        ``None`` when neither config field is an integer.
    """
    config = getattr(native, "config", None)
    for name in ("num_tasks", "num_public_tasks"):
        limit = getattr(config, name, None)
        if isinstance(limit, int):
            return limit
    return None


def _copy_coo_shifts(
    data: AtomicData | Batch,
    result: dict[str, torch.Tensor],
    edge_rows: torch.Tensor,
    lattice: torch.Tensor | None,
    cartesian: torch.Tensor | None,
    *,
    validate_values: bool,
) -> None:
    """Select one COO image-shift representation for the edge list.

    Parameters
    ----------
    data : AtomicData or Batch
        Toolkit container associated with the supplied edge and shift fields.
    result : dict[str, torch.Tensor]
        Adapted mapping. Its optional ``cell [B,3,3]`` and ``batch_idx [N]``
        provide lattice conversion geometry; the selected shifts are written
        to ``edge_shifts``.
    edge_rows : torch.Tensor
        Integer Toolkit edges ``[E,2]`` with sender then receiver columns.
    lattice : torch.Tensor or None
        Integer lattice offsets ``[E,3]`` paired row-wise with edges. These
        require a cell and take precedence over Cartesian shifts.
    cartesian : torch.Tensor or None
        Floating Cartesian image translations ``[E,3]`` in Angstrom, allowed
        only when no cell is supplied.
    validate_values : bool
        When true and both forms are supplied, compare Cartesian translations
        against the lattice offsets transformed by each edge's system cell.

    Raises
    ------
    ValueError
        If a selected representation has the wrong dtype, needs a missing
        cell, uses Cartesian shifts with a cell, or enabled dual-field values
        disagree. The two representations are never added together.
    """
    cell = result.get("cell")
    if lattice is not None:
        if lattice.dtype not in _INTEGER_DTYPES:
            raise ValueError("neighbor_list_shifts must contain integer lattice offsets")
        if cell is None:
            raise ValueError("neighbor_list_shifts require a cell")
        result["edge_shifts"] = lattice
        if cartesian is not None and validate_values:
            batch_idx = result["batch_idx"]
            edge_system = batch_idx[edge_rows[:, 0].long()].long()
            selected_cell = cell.index_select(0, edge_system)
            expected = torch.einsum(
                "ei,eij->ej", lattice.to(torch.float32), selected_cell.to(torch.float32)
            )
            if cartesian.shape != expected.shape or not cartesian.is_floating_point():
                raise ValueError("shifts must be floating [E,3] when checked with lattice shifts")
            if not torch.allclose(cartesian.to(torch.float32), expected, rtol=1e-5, atol=1e-6):
                raise ValueError("shifts disagree with neighbor_list_shifts and cell")
        return
    if cartesian is not None:
        if cell is not None:
            raise ValueError(
                "Cartesian shifts require omission of cell; use lattice shifts with cell"
            )
        if not cartesian.is_floating_point():
            raise ValueError("shifts without a cell must be floating Cartesian displacements")
        result["edge_shifts"] = cartesian
