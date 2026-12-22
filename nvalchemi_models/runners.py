# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared spec-driven prediction and parameter-training runners."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn
from torch._dynamo.exc import Unsupported
from torch._functorch import config as functorch_config

from nvalchemi_models._runtime.compile import _preserve_rng_state, create_compiled_runner
from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models._runtime.graph_runtime import resolve_graph_batch_ptr
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import (
    _bind_optimized_execution,
    _execution_parts,
    _ExecutionReport,
    _optimized_graph_inputs,
    _optimized_rng_devices,
    _prepared_executions,
    _PreparedExecution,
    _specialized_execution_for_compilation,
    _state_signature,
    _validate_prepared_operations,
    _validate_request_report,
)
from nvalchemi_models.geometry import (
    GeometryContext,
    _coo_geometry,
    _position_geometry,
    _validate_common,
    coo_geometry,
    matrix_geometry,
)
from nvalchemi_models.inputs import _prepare_inputs
from nvalchemi_models.nn._geometry import deform_positions_and_cell
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.specs import DirectOutput, ForcesFromEnergy, ModelSpec

__all__ = ("make_predictor", "make_training_runner")

_GEOMETRY_INPUTS = frozenset(
    {
        "positions",
        "cell",
        "pbc",
        "edge_shifts",
        "neighbor_matrix_shifts",
        "edge_vectors",
        "edge_distances",
        "matrix_vectors",
        "matrix_distances",
    }
)
_INDEX_FIELDS = frozenset(
    {"edge_index", "batch_idx", "batch_ptr", "neighbor_matrix", "num_neighbors"}
)
_INT32_MAX = torch.iinfo(torch.int32).max


@dataclass(frozen=True)
class _DerivativeScale:
    """Frozen task scale and its FP64 seed for differentiating raw energy."""

    value: torch.Tensor
    seed: torch.Tensor
    source: torch.Tensor
    version: int

    def validate(self) -> None:
        if self.source._version != self.version:
            raise RuntimeError("derivative scale changed after predictor preparation")


def _prepare_derivative_scale(source: torch.Tensor | None) -> _DerivativeScale | None:
    """Cancel task scaling in the VJP only when its reciprocal is exact."""
    if source is None:
        return None
    if source.ndim != 0 or source.dtype != torch.float32:
        raise ValueError("derivative scale must be a scalar FP32 task normalizer")
    value = source.detach().clone()
    scale64 = value.double()
    seed = scale64.reciprocal()
    if not bool(torch.isfinite(scale64)):
        raise ValueError("derivative scale must be finite")
    # Both scalar reads are at preparation, before compilation.
    if not bool((scale64 != 0) & (seed * scale64 == 1)):
        return None
    return _DerivativeScale(value, seed, source, source._version)


def _with_derivative_scale(
    geometry: GeometryContext, scale: torch.Tensor | None, seed: torch.Tensor | None
) -> GeometryContext:
    if scale is None:
        return geometry
    return replace(geometry, _derivative_scale=scale, _derivative_seed=seed)


def _prepare_optimized_batch(
    model: nn.Module, batch: Mapping[str, torch.Tensor | int | None]
) -> Mapping[str, torch.Tensor | int | None]:
    """Apply the family's registered tensor-only transform before geometry.

    Raw tensor identity is preserved on intake, notably species bindings and
    wide indices. The hook must not mutate caller tensors or cache topology.
    """
    transform = getattr(model, "_prepare_optimized_batch", None)
    if transform is None:
        return batch
    transformed = transform(batch)
    if not isinstance(transformed, Mapping):
        raise TypeError("_prepare_optimized_batch must return a tensor mapping")
    if any(not isinstance(key, str) for key in transformed):
        raise TypeError("_prepare_optimized_batch mapping keys must be strings")
    if any(
        not isinstance(value, torch.Tensor)
        and value is not None
        and not (name == "num_systems" and type(value) is int)
        for name, value in transformed.items()
    ):
        raise TypeError("_prepare_optimized_batch must return tensor batch values")
    return transformed


def _validate_optimized_batch(
    model: nn.Module, batch: Mapping[str, torch.Tensor | int | None]
) -> None:
    """Run mandatory raw binding checks outside every compiled calculation."""
    validator = getattr(model, "_validate_optimized_batch", None)
    if validator is not None and validator(batch) is not None:
        raise TypeError("_validate_optimized_batch must return None")


def _diagnose_optimized_raw_inputs(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor | int | None],
    *,
    omitted_pointer: torch.Tensor | None = None,
) -> bool:
    """Run the family raw diagnostic, if it owns the value-checking contract."""
    validator = getattr(model, "_validate_optimized_raw_inputs", None)
    if validator is None:
        return False
    if not skip_eager_validation():
        # This hook runs before general input preparation. Reject malformed
        # graph metadata explicitly before sizing accesses tensor attributes.
        for name in ("atomic_numbers", "batch_idx", "batch_ptr"):
            if name not in batch:
                continue
            value = batch[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a tensor")
            if value.ndim != 1:
                raise ValueError(f"{name} must be rank one for graph sizing")
        if omitted_pointer is not None and "batch_ptr" not in batch:
            batch = {**batch, "batch_ptr": omitted_pointer}
        if validator(_normalize_batch_sizing(batch)) is not None:
            raise TypeError("_validate_optimized_raw_inputs must return None")
    return True


def _state_metadata_signature(signature: tuple[Any, ...]) -> tuple[Any, ...]:
    """Drop tensor identities while retaining module and tensor semantics."""
    modules, state = signature
    return modules, tuple((kind, name, *metadata) for kind, name, _identity, *metadata in state)


def _state_changed_error(model_name: str) -> RuntimeError:
    """Construct the shared error for state changes that invalidate a runner."""
    return RuntimeError(
        f"{model_name} module modes changed or state structure, metadata, or trainability changed "
        "after runner construction; rebuild the predictor or training runner"
    )


def _check_state(model: nn.Module, expected: tuple[Any, ...], *, model_name: str) -> None:
    """Require module and tensor identities plus metadata to match the snapshot."""
    if _state_signature(model) != expected:
        raise _state_changed_error(model_name)


def _check_predictor_state(model: nn.Module, expected: tuple[Any, ...], *, model_name: str) -> bool:
    """Check a predictor's fixed metadata and report compatible tensor replacement."""
    current = _state_signature(model)
    if _state_metadata_signature(current) != _state_metadata_signature(expected):
        raise _state_changed_error(model_name)
    return current != expected


def _geometry_layout(spec: ModelSpec) -> str | None:
    """Return the sole declared neighbor layout, or ``None`` for direct-only models.

    Raises
    ------
    ValueError
        If multiple neighbor relations are declared or the layout is unsupported.
    """
    if not spec.neighbors:
        return None
    if len(spec.neighbors) != 1:
        raise ValueError("shared runners currently require one declared neighbor relation")
    layout = spec.neighbors[0].layout
    if layout not in {"coo", "matrix"}:
        raise ValueError(f"unsupported model neighbor layout {layout!r}")
    return layout


def _core_inputs(
    model: nn.Module,
    spec: ModelSpec,
    batch: Mapping[str, torch.Tensor | int | None],
    *,
    forces: bool,
    stress: bool,
    diagnostics: bool,
    layout: str | None,
    geometry_mode: str | None,
    detach_geometry: bool = True,
    optimized: bool = False,
    optimized_geometry: bool = False,
    raw_diagnostics_done: bool = False,
    position_cell_stress: bool = False,
) -> tuple[dict[str, torch.Tensor], GeometryContext]:
    """Normalize a raw batch to core tensors and derivative geometry.

    ``num_systems`` may be a Python integer at this runner boundary and is
    resolved to tensor ``batch_ptr``. Layout helpers remove geometry-only inputs
    from the core mapping. Owned-target routes detach caller geometry, except
    the default independent-COO supplied-distance derivative route, which
    preserves that caller graph.

    Parameters
    ----------
    model : torch.nn.Module
        Model that consumes the prepared core mapping.
    spec : ModelSpec
        Accepted keys and declared neighbor layout.
    batch : mapping of str to torch.Tensor, int, or None
        Raw family inputs; Python integers are accepted only for graph sizing.
        Conditioning follows native declarations after shared preparation.
    forces, stress, diagnostics : bool
        Requested energy-derived targets and opt-in eager value checks.
    layout : str or None
        Declared ``"coo"`` or ``"matrix"`` layout, or no-neighbor execution.
    geometry_mode : str or None
        Constructor-selected COO geometry mode when fixed.
    detach_geometry : bool, default True
        Detach caller geometry before creating owned targets. Internal forward
        calculations disable this for targets already owned by the runner.
    optimized : bool, default False
        Apply a selected optimized owner's private raw-batch transformation
        before any geometry preparation. Canonical execution never uses it.
    optimized_geometry : bool, default False
        Allow the private registered geometry hook on generated optimized
        calculations. Complete first-order calculations may own specialized
        targets; forward-only calculations retain caller-owned position/strain
        targets by disabling forces, stress and geometry detachment here.
        Public composition never enables the hook.
    raw_diagnostics_done : bool, default False
        Runner intake already diagnosed the original caller tensors, so value
        checks must not be reapplied to its normalized or rewritten graph.

    Returns
    -------
    inputs : dict of str to torch.Tensor
        Validated tensor-only mapping for the numerical model.
    geometry : GeometryContext
        Prepared derivative targets and forward geometry.

    Raises
    ------
    TypeError
        If ``batch`` is not a mapping.
    ValueError
        If sizing, keys, indices, geometry, or prepared inputs are unsupported.
    """
    if not isinstance(batch, Mapping):
        raise TypeError("runner batch must be a tensor mapping")
    if optimized:
        if diagnostics and (raw_diagnostics_done or _diagnose_optimized_raw_inputs(model, batch)):
            # The authenticated owner may change the graph's internal layout.
            # Its raw ordering requirements do not apply after this transform.
            diagnostics = False
        batch = _prepare_optimized_batch(model, batch)
    batch = dict(batch)
    if "atomic_numbers" in batch and "batch_idx" in batch:
        _num_systems, batch_ptr = resolve_graph_batch_ptr(
            batch["batch_idx"],
            batch.get("num_systems"),
            batch.get("batch_ptr"),
            num_atoms=batch["atomic_numbers"].shape[0],
        )
        batch["batch_ptr"] = batch_ptr
        batch.pop("num_systems", None)
    if layout is None:
        unknown = batch.keys() - (spec.required_inputs | spec.optional_inputs)
        if unknown:
            raise ValueError(f"model inputs contain undeclared keys: {sorted(unknown)}")
        missing_context = {"batch_idx", "batch_ptr"} - batch.keys()
        if missing_context:
            raise ValueError(
                "direct-only runner requires batch_idx and batch_ptr for reporting geometry"
            )
        accepted = spec.required_inputs | (spec.optional_inputs & batch.keys())
        missing = spec.required_inputs - batch.keys()
        if missing:
            raise ValueError(f"model inputs are missing required keys: {sorted(missing)}")
        inputs = {name: batch[name] for name in accepted}
        geometry = GeometryContext._reporting(
            batch["batch_idx"], batch["batch_ptr"], pbc=batch.get("pbc")
        )
    elif layout == "coo":
        observed_mode = "independent_edges" if "edge_vectors" in batch else "positions"
        if geometry_mode is not None and observed_mode != geometry_mode:
            raise ValueError(f"batch geometry mode must match constructor mode {geometry_mode}")
        geometry_mode = observed_mode
        detached = dict(batch)
        preserve_distance_graph = (
            geometry_mode == "independent_edges"
            and "edge_distances" in batch
            and (forces or stress)
        )
        for name in _GEOMETRY_INPUTS:
            if preserve_distance_graph and name in {"edge_vectors", "edge_distances"}:
                continue
            value = detached.get(name)
            if detach_geometry and isinstance(value, torch.Tensor) and value.requires_grad:
                detached[name] = value.detach()
        geometry_hook = (
            getattr(model, "_prepare_optimized_geometry", None) if optimized_geometry else None
        )
        if position_cell_stress:
            inputs, geometry = _coo_geometry(
                detached,
                mode=geometry_mode,
                forces=forces,
                stress=stress,
                validate_inputs=diagnostics,
                single_system=False,
                edge_derivatives=False,
                position_cell_stress=True,
            )
        elif geometry_hook is None:
            inputs, geometry = coo_geometry(
                detached,
                mode=geometry_mode,
                forces=forces,
                stress=stress,
                validate_inputs=diagnostics,
            )
        else:
            result = geometry_hook(detached, forces=forces, stress=stress, diagnostics=diagnostics)
            if (
                not isinstance(result, tuple)
                or len(result) != 2
                or not isinstance(result[0], Mapping)
                or not isinstance(result[1], GeometryContext)
            ):
                raise TypeError(
                    "_prepare_optimized_geometry must return (input mapping, GeometryContext)"
                )
            inputs, geometry = dict(result[0]), result[1]
    else:
        if "matrix_vectors" in batch or "matrix_distances" in batch:
            raise ValueError("matrix runners currently accept position geometry only")
        detached = dict(batch)
        for name in _GEOMETRY_INPUTS:
            value = detached.get(name)
            if detach_geometry and isinstance(value, torch.Tensor) and value.requires_grad:
                detached[name] = value.detach()
        inputs, geometry = matrix_geometry(
            detached,
            forces=forces,
            stress=stress,
            validate_inputs=diagnostics,
        )

    missing = spec.required_inputs - inputs.keys()
    unknown = inputs.keys() - (spec.required_inputs | spec.optional_inputs)
    if missing:
        raise ValueError(f"prepared model inputs are missing required keys: {sorted(missing)}")
    if unknown:
        raise ValueError(f"prepared model inputs contain undeclared keys: {sorted(unknown)}")
    for name in _INDEX_FIELDS & inputs.keys():
        value = inputs[name]
        if value.ndim and value.shape[0] > _INT32_MAX:
            raise ValueError(f"{name} capacity exceeds int32 index range")
    validator = getattr(model, "validate_prepared_inputs")
    validator(inputs, check_values=diagnostics)
    return inputs, geometry


def _normalize_batch_sizing(
    batch: Mapping[str, torch.Tensor | int | None],
    *,
    known_num_systems: int | None = None,
) -> dict[str, torch.Tensor | int | None]:
    """Resolve Python graph sizing to a tensor pointer and remove its scalar field."""
    if not isinstance(batch, Mapping):
        raise TypeError("runner batch must be a tensor mapping")
    normalized = dict(batch)
    if "atomic_numbers" in normalized and "batch_idx" in normalized:
        num_systems = normalized.get("num_systems")
        if num_systems is None and normalized.get("batch_ptr") is None:
            num_systems = known_num_systems
        _, batch_ptr = resolve_graph_batch_ptr(
            normalized["batch_idx"],
            num_systems,
            normalized.get("batch_ptr"),
            num_atoms=normalized["atomic_numbers"].shape[0],
        )
        normalized["batch_ptr"] = batch_ptr
        normalized.pop("num_systems", None)
    return normalized


def _with_fixed_graph_buffers(
    model: nn.Module, batch: Mapping[str, torch.Tensor], names: tuple[str, ...]
) -> Mapping[str, torch.Tensor]:
    """Read fixed metadata as registered state, not as compiled input aliases."""
    if not names:
        return batch
    return {**batch, **{name: getattr(model, name) for name in names}}


def _run_calculation(
    model: nn.Module,
    execution: Callable[..., Any] | None,
    spec: ModelSpec,
    request: PotentialRequest,
    batch: Mapping[str, torch.Tensor | int | None],
    *,
    forces: bool,
    stress: bool,
    create_graph: bool,
    diagnostics: bool,
    layout: str | None,
    geometry_mode: str | None,
    halo: object | None,
    optimized_geometry: bool = False,
    raw_diagnostics_done: bool = False,
    position_cell_stress: bool = False,
    derivative_scale: torch.Tensor | None = None,
    derivative_seed: torch.Tensor | None = None,
) -> PotentialOutputs:
    """Run geometry preparation, the model, and output-recipe resolution eagerly.

    This whole-calculation path also handles supported halo execution. Results
    remain connected; the predictor boundary detaches them when required.

    Parameters
    ----------
    model : torch.nn.Module
        Canonical mapping-core model to evaluate.
    spec : ModelSpec
        Prepared-input and output-recipe contract for ``model``.
    request : PotentialRequest
        Selected direct and derived outputs.
    batch : mapping of str to torch.Tensor, int, or None
        Raw family inputs. A Python integer is accepted for ``num_systems``.
    forces, stress, create_graph, diagnostics : bool
        Selected derivatives, graph-retention policy, and opt-in value checks.
    layout, geometry_mode : str or None
        Declared neighbor layout and selected raw geometry form.
    halo : object or None
        Optional halo context forwarded to the model.

    Returns
    -------
    PotentialOutputs
        Requested values in a plain dictionary, preserving resolver order and
        any enabled graph connections.

    Raises
    ------
    ValueError
        If geometry, the model input contract, or a requested recipe is
        invalid, or if the model rejects the halo context.
    """
    inputs, geometry = _core_inputs(
        model,
        spec,
        batch,
        forces=forces,
        stress=stress,
        diagnostics=diagnostics,
        layout=layout,
        geometry_mode=geometry_mode,
        optimized=(
            isinstance(execution, _PreparedExecution) and execution._report.mode == "optimized"
        ),
        optimized_geometry=optimized_geometry,
        raw_diagnostics_done=raw_diagnostics_done,
        position_cell_stress=position_cell_stress,
    )
    raw = model(inputs, halo=halo) if execution is None else execution(inputs, halo=halo)
    retain_supplied_geometry_graph = (
        geometry.mode == "independent_edges" and "edge_distances" in inputs and (forces or stress)
    )
    return resolve_outputs(
        raw,
        _with_derivative_scale(geometry, derivative_scale, derivative_seed),
        request,
        spec=spec,
        create_graph=create_graph,
        retain_graph=True if retain_supplied_geometry_graph else None,
        inputs=inputs if diagnostics and (forces or stress) else None,
        validate_inputs=diagnostics,
    )


class _ResolvedCalculation(nn.Module):
    """Trace one complete public geometry, model, and output-resolution path.

    Parameters
    ----------
    model : torch.nn.Module
        Live or specialized model registered and invoked by the calculation.
    execution : prepared execution or None
        Private execution binding used for model evaluation. Generated specialized
        calculations bind this to their already-owned registered snapshot.
    spec : ModelSpec
        Canonical prepared-input and output-recipe contract.
    request : PotentialRequest
        Exact direct and derived outputs to return.
    forces, stress, create_graph, diagnostics : bool
        Derivative selection, graph policy, and opt-in input diagnostics.
    layout, geometry_mode : str or None
        Declared neighbor layout and fixed COO geometry mode.
    """

    def __init__(
        self,
        model: nn.Module,
        execution: Callable[..., Any] | None,
        spec: ModelSpec,
        request: PotentialRequest,
        *,
        forces: bool,
        stress: bool,
        create_graph: bool,
        diagnostics: bool,
        layout: str | None,
        geometry_mode: str | None,
        optimized_geometry: bool = False,
        fixed_graph_buffers: tuple[str, ...] = (),
        raw_diagnostics_done: bool = False,
        position_cell_stress: bool = False,
        derivative_scale: _DerivativeScale | None = None,
    ) -> None:
        """Store the complete route configuration around the live model."""
        super().__init__()
        self.model = model
        self.execution = execution
        self._spec = spec
        self._request = request
        self._forces = forces
        self._stress = stress
        self._create_graph = create_graph
        self._diagnostics = diagnostics
        self._layout = layout
        self._geometry_mode = geometry_mode
        self._optimized_geometry = optimized_geometry
        self._fixed_graph_buffers = fixed_graph_buffers
        self._raw_diagnostics_done = raw_diagnostics_done
        self._position_cell_stress = position_cell_stress
        self.register_buffer(
            "_derivative_scale",
            None if derivative_scale is None else derivative_scale.value,
            persistent=False,
        )
        self.register_buffer(
            "_derivative_seed",
            None if derivative_scale is None else derivative_scale.seed,
            persistent=False,
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> PotentialOutputs:
        """Evaluate one normalized tensor batch through the full calculation."""
        return _run_calculation(
            self.model,
            self.execution,
            self._spec,
            self._request,
            _with_fixed_graph_buffers(self.model, batch, self._fixed_graph_buffers),
            forces=self._forces,
            stress=self._stress,
            create_graph=self._create_graph,
            diagnostics=self._diagnostics,
            layout=self._layout,
            geometry_mode=self._geometry_mode,
            halo=None,
            optimized_geometry=self._optimized_geometry,
            raw_diagnostics_done=self._raw_diagnostics_done,
            position_cell_stress=self._position_cell_stress,
            derivative_scale=self._derivative_scale,
            derivative_seed=self._derivative_seed,
        )


class _GeometryCalculation(nn.Module):
    """Compile raw geometry and model outputs against externally owned targets.

    Coordinate and optional strain leaves enter as calculation inputs so the
    caller can differentiate energy after the compiled forward returns. The
    calculation itself contains no derivative evaluation.

    Parameters
    ----------
    model : torch.nn.Module
        Registered model whose live or independently specialized state is compiled.
    execution : callable or None
        Prepared execution bound to that model, or canonical model execution.
    spec : ModelSpec
        Prepared model input and output contract.
    layout : {"coo", "matrix"}
        Neighbor layout whose geometry is formed inside the compiled forward.
    geometry_mode : str or None
        Constructor-selected COO position or independent-edge convention.
    optimized_geometry : bool, default False
        Use the registered owner's geometry hook only for forward construction,
        retaining the externally owned position and optional strain graph.
    """

    def __init__(
        self,
        model: nn.Module,
        execution: Callable[..., Any] | None,
        spec: ModelSpec,
        *,
        layout: str,
        geometry_mode: str | None,
        optimized_geometry: bool = False,
        fixed_graph_buffers: tuple[str, ...] = (),
    ) -> None:
        """Register live model state and the selected raw geometry convention."""
        super().__init__()
        self.model = model
        self.execution = execution
        self._spec = spec
        self._layout = layout
        self._geometry_mode = geometry_mode
        self._optimized_geometry = optimized_geometry
        self._fixed_graph_buffers = fixed_graph_buffers

    def forward(
        self, batch: Mapping[str, torch.Tensor], strain: torch.Tensor | None = None
    ) -> Mapping[str, torch.Tensor]:
        """Build geometry and evaluate the model without creating gradient leaves.

        Parameters
        ----------
        batch : mapping of str to torch.Tensor
            Normalized raw inputs containing any externally owned target leaves.
        strain : torch.Tensor or None, optional
            Independent zero-strain leaf ``[B,3,3]`` for position-based stress.

        Returns
        -------
        mapping of str to torch.Tensor
            Raw model outputs connected to the supplied geometry target leaves.
        """
        batch = _with_fixed_graph_buffers(self.model, batch, self._fixed_graph_buffers)
        if (
            isinstance(self.execution, _PreparedExecution)
            and self.execution._report.mode == "optimized"
        ):
            batch = _prepare_optimized_batch(self.model, batch)
        batch = dict(batch)
        if strain is not None:
            # Check original metadata before a cast or deformation can obscure
            # an invalid coordinate/cell shape or dtype during symbolic tracing.
            _validate_common(batch, check_values=False)
            positions, cell, _, _, _ = _position_geometry(batch, forces=False, stress=False)
            if cell is None:
                raise ValueError("derived stress requires cell, including nonperiodic systems")
            batch["positions"], batch["cell"] = deform_positions_and_cell(
                positions, cell, batch["batch_idx"], strain
            )
        inputs, _geometry = _core_inputs(
            self.model,
            self._spec,
            batch,
            forces=False,
            stress=False,
            diagnostics=False,
            layout=self._layout,
            geometry_mode=self._geometry_mode,
            detach_geometry=False,
            optimized_geometry=self._optimized_geometry,
        )
        return (
            self.model(inputs, halo=None)
            if self.execution is None
            else self.execution(inputs, halo=None)
        )


def _geometry_calculation_inputs(
    batch: Mapping[str, torch.Tensor],
    spec: ModelSpec,
    *,
    forces: bool,
    stress: bool,
    geometry_mode: str | None,
    position_cell_stress: bool = False,
) -> tuple[dict[str, torch.Tensor], GeometryContext]:
    """Own derivative leaves and reporting metadata without constructing vectors.

    All displacement, lattice-shift and strain arithmetic stays inside the
    geometry calculation. The returned context binds the same input leaves for
    derivative evaluation after its compiled forward. Its unstrained coordinate
    and cell fields supply reporting metadata only; it does not escape the
    runner or expose the compiled forward geometry to callers.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Normalized raw geometry and model inputs for this call.
    spec : ModelSpec
        Model contract used to reject missing or undeclared prepared keys.
    forces, stress : bool
        Select the independent gradient leaves required by output resolution.
    geometry_mode : str or None
        Geometry mode fixed by the runner's example inputs.

    Returns
    -------
    dict of str to torch.Tensor
        Inputs whose owned coordinate or edge leaves feed the compiled forward.
    GeometryContext
        Derivative targets and reference metadata consumed after that forward.
    """
    if spec.neighbors[0].layout == "coo":
        observed_mode = "independent_edges" if "edge_vectors" in batch else "positions"
        if geometry_mode is not None and observed_mode != geometry_mode:
            raise ValueError(f"batch geometry mode must match constructor mode {geometry_mode}")
    _validate_common(batch, check_values=False)
    prepared_keys = batch.keys() - _GEOMETRY_INPUTS
    prepared_keys |= {"matrix_vectors" if spec.neighbors[0].layout == "matrix" else "edge_vectors"}
    if geometry_mode == "independent_edges" and "edge_distances" in batch:
        prepared_keys |= {"edge_distances"}
    missing = spec.required_inputs - prepared_keys
    unknown = prepared_keys - (spec.required_inputs | spec.optional_inputs)
    if missing:
        raise ValueError(f"prepared model inputs are missing required keys: {sorted(missing)}")
    if unknown:
        raise ValueError(f"prepared model inputs contain undeclared keys: {sorted(unknown)}")
    owned = dict(batch)
    for name in _GEOMETRY_INPUTS & owned.keys():
        if owned[name].requires_grad:
            owned[name] = owned[name].detach()
    independent = geometry_mode == "independent_edges"
    cell_stress = position_cell_stress and stress and not independent
    name = "edge_vectors" if independent else "positions"
    if name not in owned:
        raise ValueError(f"geometry inputs are missing required keys: {[name]}")
    target = None
    if forces or (stress and independent) or cell_stress:
        original = owned[name]
        if not original.is_floating_point():
            expected = (
                "edge_vectors must be floating [E,3]"
                if independent
                else "positions must be floating [N,3]"
            )
            raise ValueError(expected)
        target = original.to(dtype=torch.float32, copy=True).requires_grad_(True)
        owned[name] = target
    cell = owned.get("cell")
    reference = None if cell is None else cell.to(torch.float32)
    strain = None
    cell_target = None
    if stress and not independent:
        if reference is None:
            raise ValueError("derived stress requires cell, including nonperiodic systems")
        if cell_stress:
            cell_target = reference.to(copy=True).requires_grad_(True)
            owned["cell"] = cell_target
        else:
            strain = torch.zeros_like(reference, requires_grad=True)
    geometry = GeometryContext(
        mode="independent_edges" if independent else "positions",
        positions=None if independent else owned.get("positions"),
        cell=reference if cell_target is None else cell_target,
        _position_target=None if independent else target,
        _strain_target=strain,
        _edge_target=target if independent else None,
        edge_index=owned.get("edge_index"),
        edge_vectors=target if independent else None,
        matrix_vectors=None,
        batch_idx=owned["batch_idx"],
        batch_ptr=owned["batch_ptr"],
        _reference_cell=reference,
        pbc=owned.get("pbc"),
        _cell_target=cell_target,
    )
    return owned, geometry


class _PreparedExecutionCore(nn.Module):
    """Register a prepared model while retaining its private call binding."""

    def __init__(self, execution: Callable[..., Any]) -> None:
        """Register the call target and require an actual prepared callable."""
        super().__init__()
        _canonical, call_model, _report, prepared = _execution_parts(execution)
        if not prepared:
            raise TypeError("prepared execution core requires a prepared callable")
        self.model = call_model
        self.execution = execution

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> Mapping[str, torch.Tensor]:
        """Invoke the prepared operation table against its registered model."""
        return self.execution(inputs, halo=halo)


class _ModelRunner:
    """Private callable returned by the public predictor/training factories.

    Predictor outputs are detached; training outputs retain parameter graphs.
    Neither role changes module modes or parameter trainability. Predictors over
    plain models can rebuild after compatible state-tensor identity replacement;
    live prepared callables reject such replacement and mode/structure changes.
    Specialized prepared callables guard their independent snapshot. Training
    runners reject changes to module identity/structure, mode, registered-state
    identity or metadata, and trainability; in-place numerical updates remain
    live for live routes.

    Notes
    -----
    The runner's training role controls graph retention and route requirements,
    independently of the model's mode. It does not call ``train()`` or alter
    parameter ``requires_grad`` flags.
    """

    def __init__(
        self,
        model: nn.Module | _PreparedExecution,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        training: bool,
        compile_derivatives: bool,
        auto_convert_inputs: bool,
        check_index_values: bool = True,
    ) -> None:
        """Validate the request and construct its eager or compiled route.

        Parameters
        ----------
        model : torch.nn.Module or prepared execution
            Canonical mapping-core module or callable returned by
            :func:`nvalchemi_models.execution.prepare_execution`.
        example_batch : mapping of str to torch.Tensor, int, or None
            Initial raw inputs that select geometry and compilation variants.
        request : PotentialRequest
            Requested direct and recipe-derived outputs.
        training, compile_derivatives : bool
            Select parameter-graph retention or a complete compiled derivative
            path, independently of ``model.training``.

        Raises
        ------
        TypeError
            If ``model`` is neither a mapping-core module nor a prepared
            execution, or if ``request`` is not a ``PotentialRequest``.
        ValueError
            If the model route or example inputs are unsupported, including
            supplied distances on a training or compiled-derived route.
        RuntimeError
            If prepared state is stale or training/derivative construction is
            attempted in ``torch.inference_mode()``.
        """
        if not isinstance(request, PotentialRequest):
            raise TypeError("request must be a PotentialRequest")
        if not training:
            model = _bind_optimized_execution(model, example_batch=example_batch, request=request)
        canonical_model, execution_model, report, prepared = _execution_parts(model)
        self._report = report
        self._optimized = prepared and report.mode == "optimized"
        self._canonical_model = canonical_model
        self._model = execution_model
        self._execution = model if prepared else None
        self._prepared_execution = self._execution
        self._prepared = prepared
        self._executions = ((model,) if prepared else ()) + _prepared_executions(self._model)
        self._spec, self._transforms = self._model.spec, report.transforms
        self._training = training
        self._request = request
        self._model_name = type(self._model).__name__
        if training and report.state == "specialized":
            raise ValueError("training runners do not support specialized execution")
        self._auto_convert_inputs = auto_convert_inputs
        self._check_index_values = check_index_values
        graph_inputs = _optimized_graph_inputs(self._model) if self._optimized else None
        self._wide_indices = graph_inputs.wide_indices if graph_inputs else frozenset()
        self._fixed_graph_buffers = graph_inputs.fixed_buffers if graph_inputs else ()
        self._fixed_graph_values = (
            {name: self._model.get_buffer(name) for name in self._fixed_graph_buffers}
            if self._fixed_graph_buffers
            else None
        )
        self._forces, self._stress = _validate_request_report(
            request,
            self._spec,
            report,
            training=training,
            compile_derivatives=compile_derivatives,
        )
        self._layout = _geometry_layout(self._spec)
        if self._layout is None and (self._forces or self._stress):
            raise ValueError("no-neighbor direct models do not support runner geometry derivatives")
        self._geometry_mode = None
        if self._layout == "coo":
            self._geometry_mode = (
                "independent_edges" if "edge_vectors" in example_batch else "positions"
            )
        diagnostics = bool(getattr(self._model, "validate_inputs", False))
        self._diagnostics = diagnostics
        self._family_raw_diagnostics = (
            diagnostics
            and self._optimized
            and callable(getattr(self._model, "_validate_optimized_raw_inputs", None))
        )
        self._derivatives_together = (self._forces or self._stress) and (
            training or compile_derivatives
        )
        self._reject_supplied_distance_derivatives(example_batch)
        self._fullgraph = self._transforms.fullgraph_derivatives_required
        self._validate_grad_context()
        self._complete = None
        self._geometry_calculation: _GeometryCalculation | None = None
        self._compiled_geometry: Callable[..., Any] | None = None
        self._compiled_core: Callable[[Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]]
        self._signature = _state_signature(self._model)
        self._rebuild_execution(example_batch)
        self._direct = self._direct_route()

    def _direct_route(self) -> Callable[..., PotentialOutputs | None] | None:
        """An optimized owner's whole-call route for plain predictor calls, if it offers one.

        Owners may implement ``_direct_predictor(request, *, forces, stress)`` returning a callable
        that evaluates a prepared position-mode batch end to end (or ``None`` for a batch outside
        its contract). It is used only where the generic route adds nothing the owner could not
        reproduce: inference, position geometry, no input diagnostics, no derivative scaling.
        """
        if (
            self._training
            or not self._optimized
            or self._geometry_mode != "positions"
            or self._diagnostics
            or self._derivative_scale is not None
        ):
            return None
        factory = getattr(self._model, "_direct_predictor", None)
        if not callable(factory):
            return None
        return factory(self._request, forces=self._forces, stress=self._stress)

    @property
    def report(self) -> _ExecutionReport:
        """Describe the numerical execution actually selected for this runner."""
        return self._report

    def validate_state(self) -> None:
        """Audit this runner's bound owner, never an independent source model."""
        if self._derivative_scale is not None:
            self._derivative_scale.validate()
        if not self._prepared and not self._training:
            replacement = _check_predictor_state(
                self._model, self._signature, model_name=self._model_name
            )
            if replacement or self._complete is None:
                # A plain predictor rebuilds stale compiler state lazily on the
                # next call. Nested explicitly prepared bindings remain strict.
                for execution in self._executions:
                    execution.validate_state()
                return
        if self._complete is not None:
            self._complete.validate_state()
        elif self._prepared:
            self._prepared_execution.validate_state()
        elif self._training:
            _check_state(self._model, self._signature, model_name=self._model_name)

    def _validate_grad_context(self) -> None:
        """Reject inference mode for routes that require autograd."""
        if not torch.is_inference_mode_enabled():
            return
        if self._training:
            raise RuntimeError(
                f"{self._model_name} training runners do not support torch.inference_mode"
            )
        if self._forces or self._stress:
            raise RuntimeError(
                f"{self._model_name} derivative requests do not support torch.inference_mode; "
                "use torch.no_grad instead"
            )

    def _prepare_batch(
        self, batch: Mapping[str, torch.Tensor | int | None]
    ) -> dict[str, torch.Tensor | int | None]:
        """Validate caller metadata and resolve the actual numerical inputs."""
        if self._family_raw_diagnostics and (
            self._fixed_graph_values is None
            or all(name == "batch_ptr" or name in batch for name in self._fixed_graph_values)
        ):
            omitted_pointer = (
                self._fixed_graph_values.get("batch_ptr")
                if self._fixed_graph_values is not None
                else None
            )
            with torch.no_grad():
                _diagnose_optimized_raw_inputs(self._model, batch, omitted_pointer=omitted_pointer)
        prepared = _prepare_inputs(
            self._model,
            batch,
            auto_convert_inputs=self._auto_convert_inputs,
            check_index_values=self._check_index_values,
            wide_indices=self._wide_indices,
            fixed_values=self._fixed_graph_values,
        )
        known_num_systems = (
            getattr(self._model, "_optimized_num_systems", None)
            if prepared.get("batch_ptr") is None and prepared.get("num_systems") is None
            else None
        )
        return _normalize_batch_sizing(prepared, known_num_systems=known_num_systems)

    def _compiler_batch(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """Exclude fixed state from user inputs to generated calculations."""
        if self._fixed_graph_values is None:
            return batch
        return {
            name: value for name, value in batch.items() if name not in self._fixed_graph_values
        }

    def _rebuild_execution(self, example_batch: Mapping[str, torch.Tensor | int | None]) -> None:
        """Build execution against live state and install it only after success.

        Complete routes normalize graph sizing before capture. The model's state
        signature is checked again after compilation so a failed or state-mutating
        build cannot replace the previously installed runner.

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor, int, or None
            Raw inputs used to validate or compile replacement execution.

        Raises
        ------
        TypeError
            If the batch cannot be normalized to supported tensor inputs.
        ValueError
            If geometry or the model input contract rejects the batch.
        RuntimeError
            If a prepared binding is stale, model state changes while
            replacement execution is built, or construction enters inference
            mode. The previously installed execution remains in place.

        Notes
        -----
        Predictors backed by plain models use this path after compatible
        tensor-identity replacement. Live prepared callables reject replacement
        and mode changes instead of rebuilding; specialized callables guard only
        their independent snapshot.
        """
        for execution in self._executions:
            execution._validate_current_state()
        if self._optimized:
            _validate_optimized_batch(self._model, example_batch)
        initial_signature = _state_signature(self._model)
        complete = None
        complete_example = self._prepare_batch(example_batch)
        scale_provider = (
            getattr(self._model, "_inference_derivative_scale", None)
            if self._optimized and (self._forces or self._stress)
            else None
        )
        position_cell_stress = self._geometry_mode == "positions" and callable(scale_provider)
        derivative_scale = (
            _prepare_derivative_scale(scale_provider()) if callable(scale_provider) else None
        )
        optimized_geometry = (
            self._optimized
            and self._derivatives_together
            and self._transforms.compilation
            and not self._training
            and callable(getattr(self._model, "_prepare_optimized_geometry", None))
        )
        with torch.enable_grad():
            _, example_geometry = _core_inputs(
                self._model,
                self._spec,
                complete_example,
                forces=self._forces,
                stress=self._stress,
                diagnostics=self._diagnostics,
                layout=self._layout,
                geometry_mode=self._geometry_mode,
                optimized=self._optimized,
                optimized_geometry=optimized_geometry,
                raw_diagnostics_done=self._family_raw_diagnostics,
                position_cell_stress=position_cell_stress,
            )
        if self._derivatives_together and self._transforms.compilation:
            # Generated specialized calculations register and call the same
            # independently owned snapshot. A shallow private binding preserves
            # the caller's original association and specialized signature.
            calculation_model = self._model
            calculation_execution = _specialized_execution_for_compilation(self._execution)
            calculation = _ResolvedCalculation(
                calculation_model,
                calculation_execution,
                self._spec,
                self._request,
                forces=self._forces,
                stress=self._stress,
                create_graph=self._training,
                diagnostics=self._diagnostics,
                layout=self._layout,
                geometry_mode=self._geometry_mode,
                optimized_geometry=optimized_geometry,
                fixed_graph_buffers=self._fixed_graph_buffers,
                raw_diagnostics_done=self._family_raw_diagnostics,
                position_cell_stress=position_cell_stress,
                derivative_scale=derivative_scale,
            )
            complete = compile_calculation(
                calculation, self._compiler_batch(complete_example), fullgraph=self._fullgraph
            )
            compiled_core = self._model
        elif self._transforms.compilation:
            if self._execution is not None:
                _validate_prepared_operations((self._execution,))
            compiled_core = create_compiled_runner(
                _PreparedExecutionCore(self._execution) if self._prepared else self._model,
                fullgraph=self._transforms.fullgraph_forward_required,
                **({"preserve_setup_rng": True} if self._optimized else {}),
            )
        else:
            compiled_core = (
                _PreparedExecutionCore(self._execution) if self._prepared else self._model
            )
        signature = _state_signature(self._model)
        if signature != initial_signature:
            raise RuntimeError(
                f"{self._model_name} state changed while rebuilding predictor execution"
            )
        self._compiled_core = compiled_core
        self._complete = complete
        if position_cell_stress and self._stress:
            self._report = replace(
                self._report,
                restrictions=(
                    *self._report.restrictions,
                    "derivative geometry: FP32 position/cell targets with FP64 virial reduction",
                ),
            )
        elif self._optimized and callable(
            getattr(self._model, "_prepare_optimized_geometry", None)
        ):
            route = (
                example_geometry.mode
                if optimized_geometry
                else "positions/strain (ordinary compiled-forward/eager-derivative targets)"
            )
            if optimized_geometry and self._stress and route == "positions":
                route = "positions/strain"
            self._report = replace(
                self._report,
                restrictions=(*self._report.restrictions, f"derivative geometry: {route}"),
            )
        self._geometry_calculation = (
            _GeometryCalculation(
                self._model,
                _specialized_execution_for_compilation(self._execution),
                self._spec,
                layout=self._layout,
                geometry_mode=self._geometry_mode,
                optimized_geometry=self._optimized,
                fixed_graph_buffers=self._fixed_graph_buffers,
            )
            if complete is None
            and self._transforms.compilation
            and not self._training
            and not self._diagnostics
            and self._layout is not None
            else None
        )
        self._compiled_geometry = None
        self._position_cell_stress = position_cell_stress
        self._derivative_scale = derivative_scale
        self._signature = signature

    def _reject_supplied_distance_derivatives(
        self, batch: Mapping[str, torch.Tensor | int | None]
    ) -> None:
        """Reject supplied distances for complete energy-derived force/stress routes.

        Such callers should compute distances inside the ``forward`` passed to
        :func:`compile_calculation`, keeping distance formation in the captured
        geometry graph.

        Parameters
        ----------
        batch : mapping of str to torch.Tensor, int, or None
            Raw batch checked for precomputed ``edge_distances``.

        Raises
        ------
        ValueError
            If a training or complete compiled energy-derived derivative route
            receives caller-supplied edge distances.
        """
        if self._derivatives_together and "edge_distances" in batch:
            raise ValueError(
                "training and compile_derivatives runners do not accept supplied edge_distances "
                "for energy-derived forces or stress; compute distances inside the "
                "forward passed to compile_calculation"
            )

    def run(
        self,
        batch: Mapping[str, torch.Tensor | int | None],
        *,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate this runner's request for one compatible geometry batch.

        Parameters
        ----------
        batch : mapping of str to torch.Tensor, int, or None
            Raw inputs using the geometry layout selected at construction.
            For built-in UMA, ``None`` for optional charge/spin means omission.
        halo : object or None, optional
            Halo context forwarded to the model when supported.

        Returns
        -------
        PotentialOutputs
            Requested tensors. Predictor outputs are detached; training
            outputs retain parameter-gradient graphs.

        Raises
        ------
        ValueError
            If the batch violates the selected geometry or supplied-distance
            route, or if the model does not support the requested halo.
        RuntimeError
            If guarded module state is incompatible or execution occurs in
            unsupported inference mode.
        """
        if halo is not None and not self._transforms.halo:
            raise ValueError(f"{self._model_name} execution does not support halo contexts")
        self._reject_supplied_distance_derivatives(batch)
        if not isinstance(batch, Mapping):
            raise TypeError("runner batch must be a tensor mapping")
        self._validate_grad_context()
        for execution in self._executions:
            execution._validate_call_state()
        if self._optimized:
            _validate_optimized_batch(self._model, batch)
        with torch.enable_grad() if self._training else nullcontext():
            runner_batch = self._prepare_batch(batch)
        for execution in self._executions:
            execution._validate_call_state()
        if not self._prepared and self._training:
            _check_state(self._model, self._signature, model_name=self._model_name)
        elif not self._prepared and _check_predictor_state(
            self._model, self._signature, model_name=self._model_name
        ):
            # assign=True can replace tensor identities without changing module
            # structure or metadata. Recompile from the live model and this call's
            # batch so aliases and compiler state are rediscovered together.
            self._rebuild_execution(batch)
        if self._direct is not None and halo is None:
            outputs = self._direct(runner_batch)
            if outputs is not None:
                return outputs
        normalization = self._derivative_scale
        if normalization is not None:
            normalization.validate()
        scale = None if normalization is None else normalization.value
        seed = None if normalization is None else normalization.seed
        if halo is not None:
            context = (
                torch.enable_grad
                if self._training or self._forces or self._stress
                else torch.no_grad
            )
            with context():
                outputs = _run_calculation(
                    self._model,
                    self._execution,
                    self._spec,
                    self._request,
                    runner_batch,
                    forces=self._forces,
                    stress=self._stress,
                    create_graph=self._training,
                    diagnostics=self._diagnostics,
                    layout=self._layout,
                    geometry_mode=self._geometry_mode,
                    halo=halo,
                    raw_diagnostics_done=self._family_raw_diagnostics,
                    position_cell_stress=self._position_cell_stress,
                    derivative_scale=scale,
                    derivative_seed=seed,
                )
            return outputs if self._training else _detach_outputs(outputs)
        context = (
            torch.enable_grad if self._training or self._forces or self._stress else torch.no_grad
        )
        if self._complete is not None:
            complete_batch = runner_batch
            if self._diagnostics:
                # The traced calculation skips data-dependent eager checks. Run
                # those opt-in checks on each real batch before graph replay.
                if self._stress and "cell" not in complete_batch:
                    raise ValueError("derived stress requires cell, including nonperiodic systems")
                if not self._family_raw_diagnostics:
                    with torch.no_grad():
                        _core_inputs(
                            self._model,
                            self._spec,
                            complete_batch,
                            forces=False,
                            stress=False,
                            diagnostics=True,
                            layout=self._layout,
                            geometry_mode=self._geometry_mode,
                        )
            with context():
                outputs = self._complete(self._compiler_batch(complete_batch))
            return outputs if self._training else _detach_outputs(outputs)

        if self._geometry_calculation is not None and not (
            "edge_distances" in runner_batch and (self._forces or self._stress)
        ):
            with context():
                geometry_batch, geometry = _geometry_calculation_inputs(
                    runner_batch,
                    self._spec,
                    forces=self._forces,
                    stress=self._stress,
                    geometry_mode=self._geometry_mode,
                    position_cell_stress=self._position_cell_stress,
                )
                if self._compiled_geometry is None:
                    setup_context = (
                        _preserve_optimized_rng(self._model, runner_batch, always_restore=True)
                        if self._optimized
                        else nullcontext()
                    )
                    with setup_context:
                        self._compiled_geometry = create_compiled_runner(
                            self._geometry_calculation,
                            fullgraph=self._transforms.fullgraph_forward_required,
                            **({"preserve_setup_rng": True} if self._optimized else {}),
                        )
                try:
                    raw = self._compiled_geometry(
                        self._compiler_batch(geometry_batch), geometry._strain_target
                    )
                except Unsupported:
                    # Dynamo wraps validation exceptions discovered during
                    # capture. Reuse eager validation only on this error path
                    # to preserve the public input error; valid inputs retain
                    # the original compiler failure without an eager forward.
                    _core_inputs(
                        self._model,
                        self._spec,
                        runner_batch,
                        forces=self._forces,
                        stress=self._stress,
                        diagnostics=self._diagnostics,
                        layout=self._layout,
                        geometry_mode=self._geometry_mode,
                    )
                    raise
                outputs = resolve_outputs(
                    raw,
                    _with_derivative_scale(geometry, scale, seed),
                    self._request,
                    spec=self._spec,
                    create_graph=False,
                )
            return _detach_outputs(outputs)

        with context():
            inputs, geometry = _core_inputs(
                self._model,
                self._spec,
                runner_batch,
                forces=self._forces,
                stress=self._stress,
                diagnostics=self._diagnostics,
                layout=self._layout,
                geometry_mode=self._geometry_mode,
                optimized=self._optimized,
                raw_diagnostics_done=self._family_raw_diagnostics,
                position_cell_stress=self._position_cell_stress,
            )
            preserve_caller_graph = (
                geometry.mode == "independent_edges"
                and "edge_distances" in inputs
                and (self._forces or self._stress)
            )
            compiler_context = (
                functorch_config.patch(donated_buffer=False)
                if preserve_caller_graph
                else nullcontext()
            )
            with compiler_context:
                raw = self._compiled_core(inputs, halo=None)
                outputs = resolve_outputs(
                    raw,
                    _with_derivative_scale(geometry, scale, seed),
                    self._request,
                    spec=self._spec,
                    create_graph=self._training,
                    retain_graph=True if preserve_caller_graph else None,
                    inputs=inputs if self._diagnostics and (self._forces or self._stress) else None,
                    validate_inputs=self._diagnostics,
                )
        return outputs if self._training else _detach_outputs(outputs)

    __call__ = run


def _requires_optimized_rebind(
    runner: _ModelRunner, batch: Mapping[str, torch.Tensor | int | None]
) -> bool:
    """Ask the opted-in owner to classify a validated raw batch without mutation.

    The family query must reject invalid/missing conditioning and index values
    before any cast or binding comparison. It must not update binding state or
    consume RNG. Existing-bound input validation runs after a false result;
    replacement-bound validation runs during staging after a true result.
    """
    if not isinstance(batch, Mapping):
        raise TypeError("runner batch must be a tensor mapping")
    runner._prepared_execution._validate_call_state()
    query = getattr(runner._model, "_requires_optimized_rebind", None)
    if not callable(query):
        raise TypeError("rebindable optimized owners require _requires_optimized_rebind")
    result = query(batch)
    if type(result) is not bool:
        raise TypeError("_requires_optimized_rebind must return a bool")
    return result


@contextmanager
def _preserve_optimized_rng(
    owner: nn.Module,
    batch: Mapping[str, torch.Tensor | int | None],
    *,
    always_restore: bool,
) -> Iterator[None]:
    """Isolate setup RNG, or roll back failed setup-plus-prediction transactions.

    Only already-used CUDA devices and the already-imported NumPy global RNG
    are observed. Successful numerical prediction retains its normal advances;
    setup alone restores all observed streams on both success and failure.
    """
    if not isinstance(batch, Mapping):
        raise TypeError("runner batch must be a tensor mapping")
    devices = set(_optimized_rng_devices(owner))
    devices.update(
        value.device.index
        for value in batch.values()
        if isinstance(value, torch.Tensor)
        and value.device.type == "cuda"
        and value.device.index is not None
    )
    with _preserve_rng_state(devices=devices, always_restore=always_restore):
        yield


def _validate_rebound_outputs(
    outputs: PotentialOutputs,
    batch: Mapping[str, torch.Tensor | int | None],
    spec: ModelSpec,
    request: PotentialRequest,
    *,
    fixed_values: Mapping[str, torch.Tensor] | None,
) -> None:
    """Validate the first replacement result before publishing its owner.

    Direct shape declarations currently support brackets containing N, B and
    nonnegative integer dimensions, including scalar []. This applies only to
    opted-in automatic rebinding; other runner routes retain their contracts.
    """
    if not isinstance(outputs, Mapping) or outputs.keys() != request.outputs:
        raise ValueError("optimized rebind result must contain exactly the requested output keys")
    normalized = _normalize_batch_sizing(
        batch if fixed_values is None else {**batch, **fixed_values}
    )
    sizes = {
        "N": normalized["batch_idx"].shape[0],
        "B": normalized["batch_ptr"].shape[0] - 1,
    }
    for name in sorted(request.outputs):
        value = outputs[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"optimized rebind output {name!r} must be a tensor")
        recipe = spec.outputs[name]
        if isinstance(recipe, DirectOutput):
            shape = recipe.tensor.shape.replace(" ", "")
            if not shape.startswith("[") or not shape.endswith("]"):
                raise ValueError(f"optimized rebind cannot validate output shape {shape!r}")
            dimensions = shape[1:-1].split(",") if shape != "[]" else []
            expected = []
            for dimension in dimensions:
                if dimension in sizes:
                    expected.append(sizes[dimension])
                elif dimension.isdecimal():
                    expected.append(int(dimension))
                else:
                    raise ValueError(f"optimized rebind cannot validate output shape {shape!r}")
            expected_shape = tuple(expected)
        elif isinstance(recipe, ForcesFromEnergy):
            expected_shape = (sizes["N"], 3)
        else:
            expected_shape = (sizes["B"], 3, 3)
        if value.shape != expected_shape:
            raise ValueError(
                f"optimized rebind output {name!r} must have shape {expected_shape}, "
                f"got {tuple(value.shape)}"
            )
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"optimized rebind output {name!r} must be finite")


class _RebindingPredictor:
    """Privately stage and publish opt-in binding changes at the public factory.

    Publication replaces only this wrapper's active-runner reference. Existing
    runners, model owners and outstanding autograd graphs are never modified.
    Calls on the same wrapper must be serialized by the caller; no global lock,
    retry loop or cached neighbor topology is introduced.
    """

    def __init__(
        self,
        preparation: _PreparedExecution,
        active: _ModelRunner,
        example_batch: Mapping[str, torch.Tensor | int | None],
        request: PotentialRequest,
        *,
        compile_derivatives: bool,
        auto_convert_inputs: bool,
        check_index_values: bool,
    ) -> None:
        if not callable(getattr(preparation._call_model, "_bind_optimized_execution", None)):
            raise ValueError("automatic optimized rebinding requires the original static execution")
        if _requires_optimized_rebind(active, example_batch):
            raise RuntimeError("new optimized owner still requires rebind for its example batch")
        self._preparation = preparation
        self._active = active
        self._request = request
        self._compile_derivatives = compile_derivatives
        self._auto_convert_inputs = auto_convert_inputs
        self._check_index_values = check_index_values

    @property
    def report(self) -> _ExecutionReport:
        """Return the execution report of the currently published owner."""
        return self._active.report

    def validate_state(self) -> None:
        """Audit only the currently published bound prediction owner."""
        self._active.validate_state()

    def run(
        self,
        batch: Mapping[str, torch.Tensor | int | None],
        *,
        halo: object | None = None,
    ) -> PotentialOutputs:
        """Evaluate once, replacing a binding only after its first valid result."""
        active = self._active
        active._validate_grad_context()
        if not _requires_optimized_rebind(active, batch):
            return active(batch, halo=halo)
        if active._layout == "coo":
            # Conditioning may select new packs/schedules, but cannot change
            # the caller's constructor-selected derivative geometry contract.
            observed_mode = "independent_edges" if "edge_vectors" in batch else "positions"
            if observed_mode != active._geometry_mode:
                raise ValueError(
                    f"batch geometry mode must match constructor mode {active._geometry_mode}"
                )
        with _preserve_optimized_rng(self._preparation._call_model, batch, always_restore=False):
            with _preserve_optimized_rng(self._preparation._call_model, batch, always_restore=True):
                candidate = _ModelRunner(
                    self._preparation,
                    batch,
                    self._request,
                    training=False,
                    compile_derivatives=self._compile_derivatives,
                    auto_convert_inputs=self._auto_convert_inputs,
                    check_index_values=self._check_index_values,
                )
                if candidate._model is active._model:
                    raise RuntimeError("optimized rebinding must create a distinct owner")
                if _requires_optimized_rebind(candidate, batch):
                    raise RuntimeError("new optimized owner still requires rebind for its batch")
            outputs = candidate(batch, halo=halo)
            _validate_rebound_outputs(
                outputs,
                batch,
                candidate._spec,
                self._request,
                fixed_values=candidate._fixed_graph_values,
            )
            self._active = candidate
            return outputs

    __call__ = run


def _detach_outputs(outputs: Mapping[str, torch.Tensor]) -> PotentialOutputs:
    """Return a plain output dictionary with each value detached from autograd."""
    return {name: value.detach() for name, value in outputs.items()}


def make_predictor(
    model_or_execution: nn.Module | _PreparedExecution,
    example_batch: Mapping[str, torch.Tensor | int | None],
    request: PotentialRequest,
    *,
    compile_derivatives: bool = False,
    freeze_parameters: bool = True,
    auto_convert_inputs: bool = False,
    check_index_values: bool = True,
) -> Callable[..., PotentialOutputs]:
    """Build a predictor returning only requested outputs as detached tensors.

    The returned callable accepts ``predictor(batch, *, halo=None)``. Plain-model
    parameters are frozen in place by default; module modes are preserved.
    Pass ``freeze_parameters=False`` to preserve parameter trainability. If
    freezing or execution setup fails, each parameter recovers its original
    ``requires_grad`` flag.
    The model is called once per invocation. Geometry and derivative recipes
    come from the public model specification, and requested derivatives are
    formed with owned targets. For independent COO geometry, a supplied
    ``edge_distances`` tensor is used as provided; if it participates in a
    caller graph connected to ``edge_vectors``, that graph is retained so
    repeated derivative calls remain valid. Training runners and predictors
    using ``compile_derivatives=True`` reject supplied distances for
    energy-derived forces or stress; compute those distances inside the
    forward passed to ``compile_calculation`` instead. Shared geometry handling
    supports models with zero or one declared neighbor relation; multiple
    relations may still be described by ``ModelSpec`` and consumed by raw
    calculations.

    Optimized MACE requires a full reciprocal COO neighbor list on every
    call. Each edge must have a reverse edge with a negated image shift and
    matching multiplicity. With ``validate_inputs=False``, the caller guarantees
    reciprocity and that indices and both signs of integer shifts fit int32.
    Reusing the original versioned species and partition tensors keeps the
    fixed-system fast path. Fresh metadata uses a live per-batch schedule.
    Do not mutate the original bound tensors in place. Trusted live inputs
    must use supported atomic numbers and valid graph indices.

    Parameters
    ----------
    model_or_execution : torch.nn.Module or prepared execution
        Either a model exposing canonical declarations or the callable returned
        by :func:`nvalchemi_models.execution.prepare_execution`.
    example_batch : mapping of str to torch.Tensor, int, or None
        Example inputs used to select geometry layout and compilation.
        Optimized execution may also bind model-specific input properties from
        this batch. Later batches must satisfy the model's binding requirements.
        Conversion-enabled, omission-permitted conditioning may use ``None``.
        The optional
        ``num_systems`` sizing value may be a Python integer; complete compiled
        execution resolves it to tensor ``batch_ptr`` before tracing.
    request : PotentialRequest
        Outputs to calculate and return.
    compile_derivatives : bool, optional
        Whether requested input derivatives are compiled with the model call.
    freeze_parameters : bool, default True
        Freeze plain-model parameters in place. Prepared executions must already
        be frozen, or callers must explicitly pass ``False`` to preserve flags.
    auto_convert_inputs : bool, default False
        Enable only declared input shape and dtype conversions before capture
        and every call. Scientific defaults remain model-owned.
    check_index_values : bool, default True
        Check representability before explicit int64-to-int32 graph index
        conversions. With ``auto_convert_inputs=True``, trusted callers may
        disable that scan while leaving structural and model checks intact.

    Returns
    -------
    Callable
        ``(batch, *, halo=None) -> PotentialOutputs``. Returns detached tensors
        for only the requested output names. Standard shapes are energy
        ``[B,1]``, forces ``[N,3]``, and stress ``[B,3,3]``; families may also
        expose direct outputs such as SevenNet ``atomic_energies`` ``[N]``.
        Units follow the model specification; standard atomistic outputs use
        eV for energy, eV/Angstrom for forces, and eV/Angstrom^3 for stress.

    Raises
    ------
    TypeError
        If the model lacks the required public specification or support
        declarations, if ``request`` is not a ``PotentialRequest``, or if a
        selected prepared operation does not meet the compiled binding contract.
    ValueError
        If a prepared execution has trainable parameters while freezing is
        requested, an output or requested derivative is unsupported, or the example
        batch does not satisfy the model input contract, including supplied
        distances on a complete compiled derivative route. Compute distances
        inside the forward passed to ``compile_calculation`` for those routes.
    RuntimeError
        If a live or specialized prepared state is stale, or derivative execution
        is attempted in ``torch.inference_mode()``.

    Notes
    -----
    Every call checks module modes and state metadata. For a plain model,
    compatible replacement of parameter or buffer tensor identities rebuilds
    execution against the live model and current batch; changes to module
    structure, modes, tensor metadata, or trainability require constructing a
    new predictor. The explicit state audit accepts compatible replacement
    without rebuilding; the next call still rebuilds against its own batch.
    A live prepared execution rejects any registered-state
    identity, metadata, trainability, or mode change and must be prepared again;
    it does not use the plain-model replacement rebuild path. In-place numeric
    updates remain live. A specialized prepared execution uses its frozen model
    snapshot regardless of subsequent changes to the original source module.
    Compiled convenience routes require selected prepared operations to use
    bound methods of the call model or a registered submodule with no closure
    or default state and supported direct global bindings; direct eager calls
    to the prepared execution are unaffected.

    Examples
    --------
    Given a supported ``model`` and its compatible raw ``batch`` mapping, pass
    either the model or a prepared callable to the factory:

        from nvalchemi_models.execution import prepare_execution
        from nvalchemi_models.potentials import PotentialRequest
        from nvalchemi_models.runners import make_predictor

        execution = prepare_execution(model, state="live")
        predictor = make_predictor(
            execution, batch, PotentialRequest(("energy", "forces")),
            freeze_parameters=False,
        )
        prediction = predictor(batch)
        energy = prediction["energy"]
    """
    if type(freeze_parameters) is not bool:
        raise TypeError("freeze_parameters must be boolean")
    if freeze_parameters:
        if isinstance(model_or_execution, _PreparedExecution):
            model_or_execution._validate_current_state()
            if any(
                parameter.requires_grad for parameter in model_or_execution._call_model.parameters()
            ):
                raise ValueError(
                    "prepared execution has trainable parameters; pass freeze_parameters=False "
                    "to preserve them, or freeze the model and call prepare_execution again"
                )
        elif isinstance(model_or_execution, nn.Module):
            parameters = tuple(model_or_execution.parameters())
            trainability = tuple(parameter.requires_grad for parameter in parameters)
            try:
                model_or_execution.requires_grad_(False)
                return _ModelRunner(
                    model_or_execution,
                    example_batch,
                    request,
                    training=False,
                    compile_derivatives=compile_derivatives,
                    auto_convert_inputs=auto_convert_inputs,
                    check_index_values=check_index_values,
                )
            except BaseException:
                for parameter, requires_grad in zip(parameters, trainability, strict=True):
                    parameter.requires_grad_(requires_grad)
                raise
    optimized = (
        isinstance(model_or_execution, _PreparedExecution)
        and model_or_execution._report.mode == "optimized"
    )
    context = (
        _preserve_optimized_rng(model_or_execution._call_model, example_batch, always_restore=True)
        if optimized
        else nullcontext()
    )
    with context:
        runner = _ModelRunner(
            model_or_execution,
            example_batch,
            request,
            training=False,
            compile_derivatives=compile_derivatives,
            auto_convert_inputs=auto_convert_inputs,
            check_index_values=check_index_values,
        )
        if (
            runner._optimized
            and getattr(runner._model, "_requires_optimized_rebind", None) is not None
        ):
            return _RebindingPredictor(
                model_or_execution,
                runner,
                example_batch,
                request,
                compile_derivatives=compile_derivatives,
                auto_convert_inputs=auto_convert_inputs,
                check_index_values=check_index_values,
            )
        if optimized:
            wrap = getattr(model_or_execution._call_model, "_wrap_optimized_predictor", None)
            if wrap is not None:
                return wrap(
                    model_or_execution,
                    runner,
                    request,
                    compile_derivatives=compile_derivatives,
                    auto_convert_inputs=auto_convert_inputs,
                    check_index_values=check_index_values,
                )
        return runner


def make_training_runner(
    model_or_execution: nn.Module | _PreparedExecution,
    example_batch: Mapping[str, torch.Tensor | int | None],
    request: PotentialRequest,
    *,
    auto_convert_inputs: bool = False,
    check_index_values: bool = True,
) -> Callable[..., PotentialOutputs]:
    """Build a runner that retains parameter-gradient graphs.

    The factory does not change module modes or parameter trainability. It
    enables autograd for the requested calculation independently of
    ``model.training``. Shared geometry handling supports models with zero or
    one declared neighbor relation; multiple relations may still be described
    by ``ModelSpec`` and consumed by raw calculations.

    Parameters
    ----------
    model_or_execution : torch.nn.Module or prepared execution
        Either a model exposing canonical declarations or the callable returned
        by :func:`nvalchemi_models.execution.prepare_execution`.
    example_batch : mapping of str to torch.Tensor, int, or None
        Example inputs used to select geometry layout and compilation.
        Conversion-enabled, omission-permitted conditioning may use ``None``.
        The optional
        ``num_systems`` sizing value may be a Python integer; complete compiled
        execution resolves it to tensor ``batch_ptr`` before tracing.
    request : PotentialRequest
        Outputs to calculate and return.
    auto_convert_inputs : bool, default False
        Enable only declared input shape and dtype conversions before capture
        and every call. Floating casts preserve input gradients.
    check_index_values : bool, default True
        Check representability before explicit int64-to-int32 graph index
        conversions. With ``auto_convert_inputs=True``, trusted callers may
        disable that scan while leaving structural and model checks intact.

    Returns
    -------
    Callable
        ``(batch, *, halo=None) -> PotentialOutputs``. Returns tensors with
        parameter-gradient graphs retained for only the requested output names.
        Standard shapes are energy ``[B,1]``, forces ``[N,3]``, and stress
        ``[B,3,3]``; families may also expose direct outputs such as SevenNet
        ``atomic_energies`` ``[N]``. Units follow the model specification;
        standard atomistic outputs use eV for energy, eV/Angstrom for forces,
        and eV/Angstrom^3 for stress.

    Raises
    ------
    TypeError
        If the model lacks the required public specification or support
        declarations, if ``request`` is not a ``PotentialRequest``, or if a
        selected prepared operation does not meet the compiled binding contract.
    ValueError
        If an output or requested derivative is unsupported, if the example
        batch does not satisfy the model input contract, or if supplied
        distances accompany energy-derived forces or stress.
        Compute distances inside the forward passed to ``compile_calculation``
        for those derived routes.
        A specialized prepared execution is rejected because its frozen parameters
        do not support parameter-gradient training.
    RuntimeError
        If training execution is requested from ``torch.inference_mode()`` or
        guarded module state changes after construction.

    Notes
    -----
    Calls enable parameter-gradient graphs independently of ``model.training``.
    Plain models allow compatible identity replacement only for predictors;
    training runners require stable parameter and buffer identities. Live
    prepared executions also reject replacement, mode, structure, metadata, and
    trainability changes. Specialized prepared executions cannot be used for
    parameter-gradient training. In-place numeric parameter and buffer updates
    remain live for live executions. Compiled convenience routes require
    selected prepared operations to use bound methods of the call model or a
    registered submodule with no closure or default state and supported direct
    global bindings; direct eager calls to the prepared execution are unaffected.

    Examples
    --------
    Given a supported ``model`` and compatible raw ``batch``:

        from nvalchemi_models.potentials import PotentialRequest
        from nvalchemi_models.runners import make_training_runner

        runner = make_training_runner(model, batch, PotentialRequest(("energy",)))
        runner(batch)["energy"].sum().backward()
    """
    return _ModelRunner(
        model_or_execution,
        example_batch,
        request,
        training=True,
        compile_derivatives=False,
        auto_convert_inputs=auto_convert_inputs,
        check_index_values=check_index_values,
    )
