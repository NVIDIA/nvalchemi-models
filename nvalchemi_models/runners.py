# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared spec-driven prediction and parameter-training runners."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn
from torch._dynamo.exc import Unsupported
from torch._functorch import config as functorch_config

from nvalchemi_models._runtime.compile import create_compiled_runner
from nvalchemi_models._runtime.graph_runtime import resolve_graph_batch_ptr
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import (
    _execution_parts,
    _prepared_executions,
    _PreparedExecution,
    _specialized_execution_for_compilation,
    _state_signature,
    _validate_prepared_operations,
    _validate_request_report,
)
from nvalchemi_models.geometry import (
    GeometryContext,
    _position_geometry,
    _validate_common,
    coo_geometry,
    matrix_geometry,
)
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.nn._geometry import deform_positions_and_cell
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.specs import ModelSpec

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
        inputs, geometry = coo_geometry(
            detached,
            mode=geometry_mode,
            forces=forces,
            stress=stress,
            validate_inputs=diagnostics,
        )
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
) -> dict[str, torch.Tensor | int | None]:
    """Resolve Python graph sizing to a tensor pointer and remove its scalar field."""
    if not isinstance(batch, Mapping):
        raise TypeError("runner batch must be a tensor mapping")
    normalized = dict(batch)
    if "atomic_numbers" in normalized and "batch_idx" in normalized:
        _, batch_ptr = resolve_graph_batch_ptr(
            normalized["batch_idx"],
            normalized.get("num_systems"),
            normalized.get("batch_ptr"),
            num_atoms=normalized["atomic_numbers"].shape[0],
        )
        normalized["batch_ptr"] = batch_ptr
        normalized.pop("num_systems", None)
    return normalized


def _prepare_runner_batch(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor | int | None],
    *,
    auto_convert_inputs: bool,
) -> dict[str, torch.Tensor | int | None]:
    """Prepare declared fields before graph sizing and compiled variant selection."""
    prepared = prepare_inputs(model, batch, auto_convert_inputs=auto_convert_inputs)
    return _normalize_batch_sizing(prepared)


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
    )
    raw = model(inputs, halo=halo) if execution is None else execution(inputs, halo=halo)
    retain_supplied_geometry_graph = (
        geometry.mode == "independent_edges" and "edge_distances" in inputs and (forces or stress)
    )
    return resolve_outputs(
        raw,
        geometry,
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

    def forward(self, batch: Mapping[str, torch.Tensor]) -> PotentialOutputs:
        """Evaluate one normalized tensor batch through the full calculation."""
        return _run_calculation(
            self.model,
            self.execution,
            self._spec,
            self._request,
            batch,
            forces=self._forces,
            stress=self._stress,
            create_graph=self._create_graph,
            diagnostics=self._diagnostics,
            layout=self._layout,
            geometry_mode=self._geometry_mode,
            halo=None,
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
    """

    def __init__(
        self,
        model: nn.Module,
        execution: Callable[..., Any] | None,
        spec: ModelSpec,
        *,
        layout: str,
        geometry_mode: str | None,
    ) -> None:
        """Register live model state and the selected raw geometry convention."""
        super().__init__()
        self.model = model
        self.execution = execution
        self._spec = spec
        self._layout = layout
        self._geometry_mode = geometry_mode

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
    name = "edge_vectors" if independent else "positions"
    if name not in owned:
        raise ValueError(f"geometry inputs are missing required keys: {[name]}")
    target = None
    if forces or (stress and independent):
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
    if stress and not independent:
        if reference is None:
            raise ValueError("derived stress requires cell, including nonperiodic systems")
        strain = torch.zeros_like(reference, requires_grad=True)
    geometry = GeometryContext(
        mode="independent_edges" if independent else "positions",
        positions=None if independent else owned.get("positions"),
        cell=reference,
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
        _, execution_model, report, prepared = _execution_parts(model)
        self._model = execution_model
        self._execution = model if prepared else None
        self._prepared = prepared
        self._executions = ((model,) if prepared else ()) + _prepared_executions(self._model)
        self._spec, self._transforms = self._model.spec, report.transforms
        self._training = training
        self._request = request
        self._model_name = type(self._model).__name__
        if training and report.state == "specialized":
            raise ValueError("training runners do not support specialized execution")
        self._auto_convert_inputs = auto_convert_inputs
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
        self._derivatives_together = (self._forces or self._stress) and (
            training or compile_derivatives
        )
        self._reject_supplied_distance_derivatives(example_batch)
        self._fullgraph = self._transforms.fullgraph_derivatives_required
        if training and torch.is_inference_mode_enabled():
            raise RuntimeError(
                f"{self._model_name} training runners do not support torch.inference_mode"
            )
        if not training and (self._forces or self._stress) and torch.is_inference_mode_enabled():
            raise RuntimeError(
                f"{self._model_name} derivative requests do not support torch.inference_mode; "
                "use torch.no_grad instead"
            )
        self._complete = None
        self._geometry_calculation: _GeometryCalculation | None = None
        self._compiled_geometry: Callable[..., Any] | None = None
        self._compiled_core: Callable[[Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]]
        self._signature = _state_signature(self._model)
        self._rebuild_execution(example_batch)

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
        initial_signature = _state_signature(self._model)
        complete = None
        complete_example = _prepare_runner_batch(
            self._model,
            example_batch,
            auto_convert_inputs=self._auto_convert_inputs,
        )
        with torch.enable_grad():
            _core_inputs(
                self._model,
                self._spec,
                complete_example,
                forces=self._forces,
                stress=self._stress,
                diagnostics=self._diagnostics,
                layout=self._layout,
                geometry_mode=self._geometry_mode,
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
            )
            complete = compile_calculation(calculation, complete_example, fullgraph=self._fullgraph)
            compiled_core = self._model
        elif self._transforms.compilation:
            if self._execution is not None:
                _validate_prepared_operations((self._execution,))
            compiled_core = create_compiled_runner(
                _PreparedExecutionCore(self._execution) if self._prepared else self._model,
                fullgraph=self._transforms.fullgraph_forward_required,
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
        self._geometry_calculation = (
            _GeometryCalculation(
                self._model,
                _specialized_execution_for_compilation(self._execution),
                self._spec,
                layout=self._layout,
                geometry_mode=self._geometry_mode,
            )
            if complete is None
            and self._transforms.compilation
            and not self._training
            and not self._diagnostics
            and self._layout is not None
            else None
        )
        self._compiled_geometry = None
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
        for execution in self._executions:
            execution._validate_current_state()
        with torch.enable_grad() if self._training else nullcontext():
            runner_batch = _prepare_runner_batch(
                self._model,
                batch,
                auto_convert_inputs=self._auto_convert_inputs,
            )
        if torch.is_inference_mode_enabled() and (self._training or self._forces or self._stress):
            raise RuntimeError(
                f"{self._model_name} derivative/training runners do not support torch.inference_mode"
            )
        for execution in self._executions:
            execution._validate_current_state()
        if not self._prepared and self._training:
            _check_state(self._model, self._signature, model_name=self._model_name)
        elif not self._prepared and _check_predictor_state(
            self._model, self._signature, model_name=self._model_name
        ):
            # assign=True can replace tensor identities without changing module
            # structure or metadata. Recompile from the live model and this call's
            # batch so aliases and compiler state are rediscovered together.
            self._rebuild_execution(batch)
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
                outputs = self._complete(complete_batch)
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
                )
                if self._compiled_geometry is None:
                    self._compiled_geometry = create_compiled_runner(
                        self._geometry_calculation,
                        fullgraph=self._transforms.fullgraph_forward_required,
                    )
                try:
                    raw = self._compiled_geometry(geometry_batch, geometry._strain_target)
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
                    geometry,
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
                    geometry,
                    self._request,
                    spec=self._spec,
                    create_graph=self._training,
                    retain_graph=True if preserve_caller_graph else None,
                    inputs=inputs if self._diagnostics and (self._forces or self._stress) else None,
                    validate_inputs=self._diagnostics,
                )
        return outputs if self._training else _detach_outputs(outputs)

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
    compile_derivatives : bool, optional
        Whether requested input derivatives are compiled with the model call.
    freeze_parameters : bool, default True
        Freeze plain-model parameters in place. Prepared executions must already
        be frozen, or callers must explicitly pass ``False`` to preserve flags.
    auto_convert_inputs : bool, default False
        Enable only declared input shape and dtype conversions before capture
        and every call. Scientific defaults remain model-owned.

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
    new predictor. A live prepared execution rejects any registered-state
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
                )
            except BaseException:
                for parameter, requires_grad in zip(parameters, trainability, strict=True):
                    parameter.requires_grad_(requires_grad)
                raise
    return _ModelRunner(
        model_or_execution,
        example_batch,
        request,
        training=False,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=auto_convert_inputs,
    )


def make_training_runner(
    model_or_execution: nn.Module | _PreparedExecution,
    example_batch: Mapping[str, torch.Tensor | int | None],
    request: PotentialRequest,
    *,
    auto_convert_inputs: bool = False,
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
    )
