# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared numerical execution and declarative support records."""

from __future__ import annotations

import copy
import inspect
import numbers
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models._runtime.state_guard import _PreparedStateGuard
from nvalchemi_models.inputs import _GRAPH_INDEX_FIELDS
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.specs import ForcesFromEnergy, ModelSpec, StressFromEnergy

__all__ = (
    "DerivativeSupport",
    "OperationBinding",
    "OperationCandidate",
    "OptimizedGraphInputs",
    "TransformSupport",
    "prepare_execution",
    "validate_execution",
)

_ExecutionState = Literal["live", "specialized"]
_Eligibility = Literal["eligible", "ineligible", "needs_example"]
_COMPILER_VISIBLE_OPTIMIZED_HOOKS = (
    "_prepare_optimized_batch",
    "_prepare_optimized_geometry",
    "_validate_optimized_raw_inputs",
    "_validate_optimized_context",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizedGraphInputs:
    """Declare optional normalization and fixed metadata for a bound family.

    Declared native int32 fields listed in ``wide_indices`` accept valid int64
    values even without general input conversion. An explicit general conversion
    still checks representability by default. Family raw hooks receive caller
    data first and own any requested scientific value checks.

    Fields listed in ``fixed_buffers`` are same-named registered native int32
    buffers. After caller metadata is structurally validated, runners use those
    buffers for reporting, sizing and geometry; they are not compiler input
    aliases. A missing pointer may be supplied by the fixed buffer, while
    required atom numbers and labels still have to be provided by the caller.
    """

    wide_indices: frozenset[str] = frozenset()
    fixed_buffers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "wide_indices", frozenset(self.wide_indices))
        object.__setattr__(self, "fixed_buffers", tuple(self.fixed_buffers))
        if self.wide_indices - _GRAPH_INDEX_FIELDS:
            raise ValueError("optimized wide indices must name declared graph index fields")
        if set(self.fixed_buffers) - {"atomic_numbers", "batch_idx", "batch_ptr"} or len(
            set(self.fixed_buffers)
        ) != len(self.fixed_buffers):
            raise ValueError("optimized fixed buffers must name distinct fixed graph metadata")


def _boolean_fields(record: object, names: tuple[str, ...]) -> None:
    """Require named support declarations to use actual booleans."""
    if any(type(getattr(record, name)) is not bool for name in names):
        raise TypeError("execution support fields must be boolean")


@dataclass(frozen=True, slots=True, kw_only=True)
class DerivativeSupport:
    """Declare tested forward and derivative capabilities of a model route.

    Parameters
    ----------
    forward : bool
        Whether the canonical numerical forward is supported.
    input_adjoints : bool
        Whether input derivatives are supported.
    parameter_gradients : bool
        Whether gradients for trainable parameters are supported.
    force_stress_parameter_gradients : bool
        Whether parameter gradients through energy-derived forces or stress
        are supported.

    Raises
    ------
    TypeError
        If a capability is not boolean.
    ValueError
        If derivative capabilities lack the required forward or gradient support.

    Notes
    -----
    Any derivative or parameter-gradient capability requires ``forward``.
    Parameter gradients through energy-derived forces or stress also require
    input adjoints and ordinary parameter gradients.
    """

    forward: bool
    input_adjoints: bool
    parameter_gradients: bool
    force_stress_parameter_gradients: bool

    def __post_init__(self) -> None:
        """Validate boolean fields and derivative-capability dependencies."""
        names = (
            "forward",
            "input_adjoints",
            "parameter_gradients",
            "force_stress_parameter_gradients",
        )
        _boolean_fields(self, names)
        if any(getattr(self, name) for name in names[1:]) and not self.forward:
            raise ValueError("derivative support requires forward support")
        if self.force_stress_parameter_gradients and not (
            self.input_adjoints and self.parameter_gradients
        ):
            raise ValueError(
                "force/stress parameter gradients require input adjoints and parameter gradients"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class TransformSupport:
    """Declare tested symbolic tracing and compilation capabilities.

    Parameters
    ----------
    dynamic_fx : bool
        Whether dynamic-shape FX capture is supported.
    compilation : bool
        Whether compiled execution is supported.
    halo : bool
        Whether the route accepts the declared halo execution path.
    fullgraph_forward_required : bool
        Whether the canonical forward must compile as one graph.
    fullgraph_derivatives_required : bool
        Whether canonical derivative capture must compile as one graph.

    Raises
    ------
    TypeError
        If a capability is not boolean.
    ValueError
        If a fullgraph requirement is declared without compilation support.

    Notes
    -----
    Fullgraph requirements are meaningful only when compiled execution is
    declared supported.
    """

    dynamic_fx: bool
    compilation: bool
    halo: bool
    fullgraph_forward_required: bool
    fullgraph_derivatives_required: bool

    def __post_init__(self) -> None:
        """Validate boolean fields and fullgraph/compilation consistency."""
        names = (
            "dynamic_fx",
            "compilation",
            "halo",
            "fullgraph_forward_required",
            "fullgraph_derivatives_required",
        )
        _boolean_fields(self, names)
        if (
            self.fullgraph_forward_required or self.fullgraph_derivatives_required
        ) and not self.compilation:
            raise ValueError("fullgraph requirements need compilation support")


@dataclass(frozen=True, slots=True, kw_only=True)
class _OperationAlternative:
    """Describe the observed eligibility and fallback reason of one operation.

    Parameters
    ----------
    name : str
        Canonical or candidate implementation name included in the report.
    eligibility : {"eligible", "ineligible", "needs_example"}
        Whether selection may use the operation with the supplied evidence.
    reason : str or None, optional
        Required explanation when the operation is ineligible or needs examples;
        may also explain why an eligible member of a disabled group was skipped.

    Raises
    ------
    ValueError
        If the name or eligibility is invalid, or an unavailable operation has
        no reason.
    """

    name: str
    eligibility: _Eligibility
    reason: str | None = None

    def __post_init__(self) -> None:
        """Validate eligibility and require reasons for unavailable operations."""
        if not self.name:
            raise ValueError("operation alternative names must be non-empty")
        if self.eligibility not in {"eligible", "ineligible", "needs_example"}:
            raise ValueError("invalid operation eligibility")
        if self.eligibility != "eligible" and not self.reason:
            raise ValueError("ineligible operation alternatives require a reason")


@dataclass(frozen=True, slots=True, kw_only=True)
class _OperationSelection:
    """Report a selected operation path and every considered alternative.

    Parameters
    ----------
    path : str
        Unique private path threaded to the numerical call site.
    selected : str
        Name of the canonical or candidate operation actually selected.
    alternatives : sequence of _OperationAlternative
        Immutable report entries considered for this path.

    Raises
    ------
    ValueError
        If the path or selected name is empty or the selected name has no entry.
    """

    path: str
    selected: str
    alternatives: tuple[_OperationAlternative, ...]

    def __post_init__(self) -> None:
        """Freeze alternatives and require the selected name to be reported."""
        object.__setattr__(self, "alternatives", tuple(self.alternatives))
        if not self.path or not self.selected:
            raise ValueError("operation selection path and name must be non-empty")
        if not any(option.name == self.selected for option in self.alternatives):
            raise ValueError("selected operation must appear among its alternatives")


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExecutionReport:
    """Expose truthful capabilities, operation selections, and route restrictions.

    Attributes
    ----------
    mode : str
        Requested mode, ``canonical`` or model-supported ``optimized``.
    state : {"live", "specialized"}
        Ownership policy for the state observed by calls.
    operations : tuple of _OperationSelection
        Actual selected callables and per-path alternative eligibility reports.
    selected_implementations : tuple of str
        Selected implementation names in operation report order, empty when
        no operation was selected.
    numerical_policy : str
        Selected candidate policy, or ``canonical`` when none was selected.
    restrictions : tuple of str
        Explicit limits on the selected execution.
    assumptions : tuple of str
        Conditions associated with the selected numerical policy.
    derivatives : DerivativeSupport
        Supported forward, input-adjoint, parameter-gradient and second-
        derivative capabilities for this state and selection.
    transforms : TransformSupport
        Supported FX, compilation, halo and fullgraph behavior.

    Raises
    ------
    TypeError
        If derivative or transform guarantees use the wrong record type.
    ValueError
        If the state, mode, or numerical policy is invalid.
    """

    mode: str
    state: _ExecutionState
    operations: tuple[_OperationSelection, ...]
    numerical_policy: str
    restrictions: tuple[str, ...]
    assumptions: tuple[str, ...]
    derivatives: DerivativeSupport
    transforms: TransformSupport
    selected_implementations: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Freeze report tuples and validate mode, state, and support records."""
        object.__setattr__(self, "operations", tuple(self.operations))
        object.__setattr__(
            self, "selected_implementations", tuple(entry.selected for entry in self.operations)
        )
        object.__setattr__(self, "restrictions", tuple(self.restrictions))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        if not self.mode or not self.numerical_policy:
            raise ValueError("execution mode and numerical policy must be non-empty")
        if not isinstance(self.state, str) or self.state not in {"live", "specialized"}:
            raise ValueError("execution state must be 'live' or 'specialized'")
        if not isinstance(self.derivatives, DerivativeSupport):
            raise TypeError("execution report derivatives must be DerivativeSupport")
        if not isinstance(self.transforms, TransformSupport):
            raise TypeError("execution report transforms must be TransformSupport")


@dataclass(frozen=True, slots=True, kw_only=True)
class _OperationCandidate:
    """Declare an optional callable, its eligibility, and truthful guarantees.

    Parameters
    ----------
    name : str
        Stable report name for the candidate operation.
    operation : callable or None
        Callable for eligible candidates; unavailable candidates use ``None``.
    eligibility : {"eligible", "ineligible", "needs_example"}
        Selection status established by the private builder.
    reason : str or None, optional
        Required explanation when eligibility is not ``eligible``; an eligible
        member skipped by a failed coordinated group also receives a reason.
    group : str or None, optional
        Atomic selection group; one unavailable member disables candidates in
        the same group.
    derivatives : DerivativeSupport or None, optional
        Tested guarantees required for an eligible callable.
    transforms : TransformSupport or None, optional
        Tested transform guarantees required for an eligible callable.
    restrictions, assumptions : sequence of str, optional
        Route constraints and conditions copied into the final report.
    numerical_policy : str, default="canonical"
        Policy identifier included in the execution report.

    Raises
    ------
    TypeError
        If an eligible candidate lacks a callable or valid support records.
    ValueError
        If its name, policy, eligibility, or unavailable reason is invalid.

    Notes
    -----
    Eligible callables are available to prepared execution. When a candidate is
    selected by a compiled prepared execution, the compiler additionally
    requires a bound method of the call model or one of its registered
    submodules, with no closure/default state and supported direct globals.
    """

    name: str
    operation: Callable[..., Any] | None
    eligibility: _Eligibility
    reason: str | None = None
    group: str | None = None
    derivatives: DerivativeSupport | None = None
    transforms: TransformSupport | None = None
    restrictions: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    numerical_policy: str = "canonical"

    def __post_init__(self) -> None:
        """Freeze metadata and enforce callable/support requirements for candidates."""
        object.__setattr__(self, "restrictions", tuple(self.restrictions))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        if not self.name or not self.numerical_policy:
            raise ValueError("operation candidate names and policies must be non-empty")
        if self.eligibility not in {"eligible", "ineligible", "needs_example"}:
            raise ValueError("invalid operation eligibility")
        if self.eligibility != "eligible" and not self.reason:
            raise ValueError("ineligible operation candidates require a reason")
        if self.eligibility == "eligible":
            if not callable(self.operation):
                raise TypeError("eligible operation candidates require a callable")
            if not isinstance(self.derivatives, DerivativeSupport):
                raise TypeError("eligible operation candidates require DerivativeSupport")
            if not isinstance(self.transforms, TransformSupport):
                raise TypeError("eligible operation candidates require TransformSupport")


@dataclass(frozen=True, slots=True, kw_only=True)
class _OperationBinding:
    """Bind a canonical callable and optional candidates at one operation path.

    Parameters
    ----------
    path : str
        Unique private call-site path for the invocation-local table.
    canonical_name : str
        Report name of the existing fused implementation.
    canonical : callable
        Existing operation that remains the fallback.
    alternatives : sequence of OperationCandidate, optional
        Ordered private candidates; coordinated groups are resolved together.

    Raises
    ------
    ValueError
        If the path/name/canonical callable is invalid or candidate names repeat.

    Notes
    -----
    The canonical callable remains the existing call-site fallback. A selected
    candidate used by compiled prepared execution is subject to the narrower
    compiler binding contract documented on ``OperationCandidate``.
    """

    path: str
    canonical_name: str
    canonical: Callable[..., Any]
    alternatives: tuple[_OperationCandidate, ...] = ()

    def __post_init__(self) -> None:
        """Freeze candidates and validate the canonical call-site binding."""
        object.__setattr__(self, "alternatives", tuple(self.alternatives))
        if not self.path or not self.canonical_name or not callable(self.canonical):
            raise ValueError("operation bindings require a path, name, and canonical callable")
        if len({alternative.name for alternative in self.alternatives}) != len(self.alternatives):
            raise ValueError(f"operation alternatives must have unique names at {self.path}")


# Preserve the existing classes for legacy imports and prepared-record identity.
OperationBinding = _OperationBinding
OperationCandidate = _OperationCandidate


def _state_signature(model: nn.Module) -> tuple[Any, ...]:
    """Capture module and registered-state identities plus compatibility metadata.

    Tensor values and version counters are excluded. This signature therefore
    permits supported in-place live updates while rejecting replacement,
    structure, mode, device, dtype, layout, shape, stride, storage, offset, or trainability
    changes.

    Parameters
    ----------
    model : torch.nn.Module
        Native module whose identity and registered state define one execution.

    Returns
    -------
    tuple
        Module names/identities/modes and every parameter and buffer name,
        identity, device, dtype, layout, shape, stride, storage identity and size,
        storage offset, and trainability flag.

    Notes
    -----
    ``remove_duplicate=False`` keeps tied registrations visible by name. Tensor
    values are intentionally omitted so live optimizer updates do not stale the
    execution; specialized-copy coherence is checked separately with versions.
    """
    modules = tuple(
        (name, id(module), module.training)
        for name, module in model.named_modules(remove_duplicate=False)
    )
    state = tuple(
        (
            kind,
            name,
            (
                id(value),
                value.untyped_storage()._cdata if value.layout == torch.strided else None,
            ),
            value.device,
            value.dtype,
            value.layout,
            tuple(value.shape),
            tuple(value.stride()) if value.layout == torch.strided else None,
            (
                value.untyped_storage().nbytes(),
                value.storage_offset(),
            )
            if value.layout == torch.strided
            else None,
            value.requires_grad,
        )
        for kind, values in (
            ("parameter", model.named_parameters(remove_duplicate=False)),
            ("buffer", model.named_buffers(remove_duplicate=False)),
        )
        for name, value in values
    )
    return modules, state


def _state_versions(model: nn.Module) -> tuple[tuple[str, str, int, int], ...]:
    """Snapshot parameter and buffer versions before specialized-state copying.

    Parameters
    ----------
    model : torch.nn.Module
        Canonical source model being reconstructed and copied.

    Returns
    -------
    tuple of (kind, name, identity, version)
        Ordered entries for all named parameters and buffers, including
        nonpersistent buffers and duplicate aliases.

    Raises
    ------
    RuntimeError
        If a registered tensor does not expose a version counter, so a
        concurrent in-place update could not be detected reliably.
    """
    versions = []
    for kind, values in (
        ("parameter", model.named_parameters(remove_duplicate=False)),
        ("buffer", model.named_buffers(remove_duplicate=False)),
    ):
        for name, tensor in values:
            try:
                version = tensor._version
            except RuntimeError as error:
                raise RuntimeError(
                    "specialized execution requires versioned registered tensors"
                ) from error
            versions.append((kind, name, id(tensor), version))
    return tuple(versions)


def _state_changed_error(model_name: str) -> RuntimeError:
    """Build the actionable stale-live-execution error."""
    return RuntimeError(
        f"{model_name} module modes or registered state changed after prepare_execution; "
        "call prepare_execution again and rebuild dependent compiled callables or runners"
    )


def _execution_parts(value: object) -> tuple[nn.Module, nn.Module, _ExecutionReport, bool]:
    """Resolve the private canonical/call-target association for a factory.

    Parameters
    ----------
    value : object
        Either a native ``nn.Module`` or a prepared callable returned by
        :func:`prepare_execution`.

    Returns
    -------
    tuple
        Canonical associated model, model used for forward calls, immutable
        route report, and a flag identifying the prepared-callable path.

    Raises
    ------
    TypeError
        If a plain module lacks the public specification, canonical support
        records, or prepared-input validation required by shared factories.

    Notes
    -----
    Plain external modules use canonical live execution without private family
    hooks. The association is kept private and is not written onto the model.
    """
    if isinstance(value, _PreparedExecution):
        return value._canonical_model, value._call_model, value._report, True
    if not isinstance(value, nn.Module):
        raise TypeError("execution requires a torch.nn.Module or prepared execution")
    spec, derivatives, transforms = _model_declarations(value)
    del spec
    report = _ExecutionReport(
        mode="canonical",
        state="live",
        operations=(),
        numerical_policy="canonical",
        restrictions=(),
        assumptions=(),
        derivatives=derivatives,
        transforms=transforms,
    )
    return value, value, report, False


def _model_declarations(model: nn.Module) -> tuple[ModelSpec, DerivativeSupport, TransformSupport]:
    """Read and validate the declarations required by the public model protocol.

    Parameters
    ----------
    model : torch.nn.Module
        Candidate canonical native model.

    Returns
    -------
    tuple of ModelSpec, DerivativeSupport, TransformSupport
        The immutable input/output contract and tested canonical capabilities.

    Raises
    ------
    TypeError
        If the model is missing a valid specification, support records, or
        ``validate_prepared_inputs(inputs, check_values=...)``.
    """
    spec = getattr(model, "spec", None)
    derivatives = getattr(model, "canonical_derivatives", None)
    transforms = getattr(model, "canonical_transforms", None)
    if not isinstance(spec, ModelSpec):
        raise TypeError("prepared execution requires a public ModelSpec mapping contract")
    if not isinstance(derivatives, DerivativeSupport) or not isinstance(
        transforms, TransformSupport
    ):
        raise TypeError(
            "prepared execution requires canonical derivative and transform declarations"
        )
    if not callable(getattr(model, "validate_prepared_inputs", None)):
        raise TypeError(
            "prepared execution requires validate_prepared_inputs(inputs, check_values=...)"
        )
    return spec, derivatives, transforms


def _prepared_executions(module: nn.Module) -> tuple[_PreparedExecution, ...]:
    """Find prepared callables retained by a calculation tree.

    Parameters
    ----------
    module : torch.nn.Module
        Caller-owned calculation whose ordinary attributes may retain prepared
        callables alongside registered native child modules.

    Returns
    -------
    tuple of _PreparedExecution
        Distinct wrappers found in module attributes and supported containers.

    Notes
    -----
    The scan follows mapping values and tuple, list, set and frozenset elements.
    Object identity prevents cycles and deduplicates repeated references.
    """
    found: list[_PreparedExecution] = []
    seen: set[int] = set()
    for owner in module.modules():
        pending = list(reversed(tuple(vars(owner).values())))
        while pending:
            value = pending.pop()
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            if isinstance(value, _PreparedExecution):
                found.append(value)
            elif isinstance(value, Mapping):
                pending.extend(reversed(tuple(value.values())))
            elif isinstance(value, (tuple, list, set, frozenset)):
                pending.extend(reversed(tuple(value)))
    return tuple(found)


def _supported_derivatives(
    canonical: DerivativeSupport,
    selected: Sequence[DerivativeSupport],
    *,
    specialized: bool,
) -> DerivativeSupport:
    """Intersect selected-operation guarantees and apply specialized-state limits.

    Parameters
    ----------
    canonical : DerivativeSupport
        Guarantees tested for the model's ordinary canonical implementation.
    selected : sequence of DerivativeSupport
        Guarantees for selected optional operations only.
    specialized : bool
        Whether model parameters are frozen in an independently owned snapshot.

    Returns
    -------
    DerivativeSupport
        Fieldwise intersection; specialized execution preserves input adjoints but
        never advertises gradients through its frozen parameters.
    """
    values = (canonical, *selected)
    input_adjoints = all(value.input_adjoints for value in values)
    parameter_gradients = all(value.parameter_gradients for value in values) and not specialized
    mixed_gradients = (
        all(value.force_stress_parameter_gradients for value in values)
        and input_adjoints
        and parameter_gradients
        and not specialized
    )
    return DerivativeSupport(
        forward=all(value.forward for value in values),
        input_adjoints=input_adjoints,
        parameter_gradients=parameter_gradients,
        force_stress_parameter_gradients=mixed_gradients,
    )


def _supported_transforms(
    canonical: TransformSupport,
    selected: Sequence[TransformSupport],
) -> TransformSupport:
    """Intersect transform guarantees and retain selected fullgraph requirements.

    Parameters
    ----------
    canonical : TransformSupport
        Transform guarantees of the canonical model implementation.
    selected : sequence of TransformSupport
        Guarantees of selected optional operations.

    Returns
    -------
    TransformSupport
        Fieldwise support intersection. A fullgraph requirement survives only
        when the complete route remains compilable.
    """
    values = (canonical, *selected)
    compilation = all(value.compilation for value in values)
    return TransformSupport(
        dynamic_fx=all(value.dynamic_fx for value in values),
        compilation=compilation,
        halo=all(value.halo for value in values),
        fullgraph_forward_required=compilation
        and any(value.fullgraph_forward_required for value in values),
        fullgraph_derivatives_required=compilation
        and any(value.fullgraph_derivatives_required for value in values),
    )


def _operation_bindings(
    model: nn.Module,
    *,
    mode: str,
    state: _ExecutionState,
    example_inputs: Mapping[str, torch.Tensor] | None,
) -> tuple[
    Mapping[str, Callable[..., Any]],
    tuple[_OperationSelection, ...],
    tuple[_OperationCandidate, ...],
]:
    """Build immutable operation bindings for one execution invocation.

    Parameters
    ----------
    model : torch.nn.Module
        Canonical or specialized model whose optional private builder reports
        actual operation paths and candidate implementations.
    mode : str
        The already validated production mode; current delivery supplies only
        ``"canonical"``.
    state : {"live", "specialized"}
        State ownership selected for this prepared callable.
    example_inputs : mapping of str to torch.Tensor or None
        Optional examples for private shape-dependent eligibility inspection.

    Returns
    -------
    tuple
        Read-only path-to-callable table, report selections for every operation
        path, and selected candidate metadata used to compute route guarantees.

    Raises
    ------
    TypeError
        If a builder is not callable or returns values other than operation
        bindings.
    ValueError
        If paths/names are duplicated or a candidate declaration is malformed.

    Notes
    -----
    Candidates sharing a group are disabled together when any member declares
    ineligibility or needs an example. An eligible group is selected only when
    its first eligible candidate is preferred at every member path; otherwise
    the group is skipped and each path falls back to its next eligible
    candidate. The builder never mutates modules.
    """
    builder = getattr(model, "_build_execution_operations", None)
    if builder is None:
        return MappingProxyType({}), (), ()
    if not callable(builder):
        raise TypeError("_build_execution_operations must be callable")
    bindings = builder(mode=mode, state=state, example_inputs=example_inputs)
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        raise TypeError("execution operation builder must return a sequence of bindings")
    if any(not isinstance(binding, _OperationBinding) for binding in bindings):
        raise TypeError("execution operation builder returned an invalid binding")
    paths = tuple(binding.path for binding in bindings)
    if len(set(paths)) != len(paths):
        raise ValueError("execution operation paths must be unique")

    failed_groups: dict[str, list[str]] = {}
    group_paths: dict[str, set[str]] = {}
    for binding in bindings:
        for candidate in binding.alternatives:
            if candidate.group is not None:
                group_paths.setdefault(candidate.group, set()).add(binding.path)
                if candidate.eligibility != "eligible":
                    failed_groups.setdefault(candidate.group, []).append(
                        f"{candidate.name}: {candidate.reason}"
                    )

    first_eligible: dict[str, _OperationCandidate | None] = {}
    for binding in bindings:
        first_eligible[binding.path] = next(
            (
                candidate
                for candidate in binding.alternatives
                if candidate.eligibility == "eligible" and candidate.group not in failed_groups
            ),
            None,
        )
    preference_blockers: dict[str, list[str]] = {}
    for group, paths in group_paths.items():
        if group in failed_groups:
            continue
        for path in sorted(paths):
            preferred = first_eligible[path]
            if preferred is not None and preferred.group != group:
                preference_blockers.setdefault(group, []).append(
                    f"member path {path!r} prefers {preferred.name!r}"
                )

    table: dict[str, Callable[..., Any]] = {}
    selections: list[_OperationSelection] = []
    selected_candidates: list[_OperationCandidate] = []
    for binding in bindings:
        alternatives = [_OperationAlternative(name=binding.canonical_name, eligibility="eligible")]
        for candidate in binding.alternatives:
            reason = candidate.reason
            if candidate.group is not None and candidate.eligibility == "eligible":
                if candidate.group in failed_groups:
                    failures = "; ".join(failed_groups[candidate.group])
                    reason = f"coordinated group {candidate.group!r} disabled by {failures}"
                elif candidate.group in preference_blockers:
                    blockers = "; ".join(preference_blockers[candidate.group])
                    reason = (
                        f"coordinated group {candidate.group!r} not selected atomically: {blockers}"
                    )
            alternatives.append(
                _OperationAlternative(
                    name=candidate.name,
                    eligibility=candidate.eligibility,
                    reason=reason,
                )
            )
        selected = binding.canonical_name
        for candidate in binding.alternatives:
            if candidate.eligibility != "eligible":
                continue
            if candidate.group is not None and (
                candidate.group in failed_groups or candidate.group in preference_blockers
            ):
                continue
            operation = candidate.operation
            if operation is None:
                raise RuntimeError("eligible operation candidate lost its callable")
            selected = candidate.name
            table[binding.path] = operation
            selected_candidates.append(candidate)
            break
        selections.append(
            _OperationSelection(
                path=binding.path,
                selected=selected,
                alternatives=tuple(alternatives),
            )
        )
    return MappingProxyType(table), tuple(selections), tuple(selected_candidates)


def _specialize_native_model(model: nn.Module) -> nn.Module:
    """Rebuild an independent typed model and coherently copy all registered state.

    Parameters
    ----------
    model : torch.nn.Module
        Canonical source with versioned parameters/buffers and the public typed
        ``export_construction`` / ``from_construction`` methods.

    Returns
    -------
    torch.nn.Module
        Separately allocated model with matching construction, registered
        tensor values (including nonpersistent defaults), aliases, and per-module
        training flags. Snapshot parameters have ``requires_grad=False``.

    Raises
    ------
    TypeError
        If typed construction methods are absent or reconstruction does not
        return an independent module.
    ValueError
        If reconstruction changes registered names, aliases, tensor metadata,
        module structure/types, construction semantics, or the public spec.
    RuntimeError
        If construction semantics or source signature/version counters change
        while the snapshot is assembled, or a tensor has no usable version.

    Notes
    -----
    Construction occurs off to the side. The source is never frozen, moved,
    loaded, or mode-mutated. Storage independence is checked before values are
    copied; publication occurs only after the final coherence checks succeed.
    """
    export = getattr(model, "export_construction", None)
    reconstruct = getattr(type(model), "from_construction", None)
    if not callable(export) or not callable(reconstruct):
        raise TypeError("specialized execution requires export_construction and from_construction")
    before_signature = _state_signature(model)
    before_versions = _state_versions(model)
    construction = export()
    device = getattr(model, "device", None)
    if device is not None:
        device = torch.device(device)
    validate_inputs = getattr(model, "validate_inputs", False)
    if type(validate_inputs) is not bool:
        raise TypeError("model validate_inputs must be boolean for specialized execution")
    snapshot = reconstruct(
        construction,
        device=device,
        validate_inputs=validate_inputs,
    )
    if not isinstance(snapshot, nn.Module) or snapshot is model:
        raise TypeError("from_construction must return an independent torch.nn.Module")
    _copy_registered_state(model, snapshot)
    _copy_module_modes(model, snapshot)
    for parameter in snapshot.parameters():
        parameter.requires_grad_(False)

    snapshot_export = getattr(snapshot, "export_construction", None)
    if not callable(snapshot_export) or snapshot_export() != construction:
        raise ValueError("typed reconstruction did not preserve native construction semantics")
    if getattr(model, "spec", None) != getattr(snapshot, "spec", None):
        raise ValueError("typed reconstruction changed the model input/output specification")
    after_construction = export()
    if construction != after_construction:
        raise RuntimeError(
            "canonical construction semantics changed during specialized preparation"
        )
    if _state_signature(model) != before_signature or _state_versions(model) != before_versions:
        raise RuntimeError("canonical model state changed during specialized preparation")
    return snapshot


def _registered_tensors(model: nn.Module) -> tuple[tuple[str, str, torch.Tensor], ...]:
    """List every named parameter and buffer without dropping aliases.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose registered state is being compared.

    Returns
    -------
    tuple of (kind, name, tensor)
        Parameters first, followed by buffers; nonpersistent buffers and tied
        names remain present for exact construction-state correspondence.
    """
    return tuple(
        (kind, name, tensor)
        for kind, values in (
            ("parameter", model.named_parameters(remove_duplicate=False)),
            ("buffer", model.named_buffers(remove_duplicate=False)),
        )
        for name, tensor in values
    )


def _alias_partition(tensors: Sequence[tuple[str, str, torch.Tensor]]) -> tuple[int, ...]:
    """Encode identity-based ties for an ordered registered tensor sequence.

    Parameters
    ----------
    tensors : sequence of (kind, name, tensor)
        Ordered registrations from one model.

    Returns
    -------
    tuple of int
        First-seen group number for each tensor object; equal partitions mean
        the exact same names are object aliases in both models.
    """
    groups: dict[int, int] = {}
    result = []
    for _, _, tensor in tensors:
        result.append(groups.setdefault(id(tensor), len(groups)))
    return tuple(result)


def _copy_registered_state(source: nn.Module, target: nn.Module) -> None:
    """Copy all registered source values into validated independent target storage.

    Parameters
    ----------
    source : torch.nn.Module
        Canonical model supplying live parameter and buffer values.
    target : torch.nn.Module
        Typed reconstruction receiving those values.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If registered names, object-alias partitions, device/dtype/layout/shape/
        stride, or storage independence differ between the source and target.

    Notes
    -----
    Nonpersistent buffers are included. Each registered name is copied under
    ``no_grad`` into its corresponding reconstruction tensor; tied names retain
    the same destination object. No source tensor or model-sized state
    dictionary is cloned.
    """
    source_tensors = _registered_tensors(source)
    target_tensors = _registered_tensors(target)
    if tuple((kind, name) for kind, name, _ in source_tensors) != tuple(
        (kind, name) for kind, name, _ in target_tensors
    ):
        raise ValueError("typed reconstruction changed registered parameter or buffer names")
    if _alias_partition(source_tensors) != _alias_partition(target_tensors):
        raise ValueError("typed reconstruction changed registered tensor aliasing")

    source_storage = {
        (tensor.device, tensor.untyped_storage().data_ptr())
        for _, _, tensor in source_tensors
        if tensor.layout == torch.strided and tensor.numel()
    }
    for (kind, name, original), (_, _, destination) in zip(
        source_tensors, target_tensors, strict=True
    ):
        metadata_matches = (
            original.device == destination.device
            and original.dtype == destination.dtype
            and original.layout == destination.layout
            and tuple(original.shape) == tuple(destination.shape)
            and (
                original.layout != torch.strided
                or tuple(original.stride()) == tuple(destination.stride())
            )
        )
        if not metadata_matches:
            raise ValueError(f"typed reconstruction changed {kind} metadata for {name!r}")
        if (
            destination.layout == torch.strided
            and destination.numel()
            and (destination.device, destination.untyped_storage().data_ptr()) in source_storage
        ):
            raise ValueError(f"specialized {kind} storage aliases canonical state for {name!r}")
        with torch.no_grad():
            destination.copy_(original)


def _copy_module_modes(source: nn.Module, target: nn.Module) -> None:
    """Copy per-module training flags without recursively changing child modes.

    Parameters
    ----------
    source : torch.nn.Module
        Canonical source with the modes to preserve.
    target : torch.nn.Module
        Typed reconstruction whose modes are set directly.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If module names/structure or concrete module types differ.

    Notes
    -----
    Directly assigning ``training`` per corresponding module preserves mixed
    train/eval subtrees that a recursive ``train()`` call would overwrite.
    """
    source_modules = tuple(source.named_modules(remove_duplicate=False))
    target_modules = tuple(target.named_modules(remove_duplicate=False))
    if tuple(name for name, _ in source_modules) != tuple(name for name, _ in target_modules):
        raise ValueError("typed reconstruction changed module structure")
    if tuple(type(module) for _, module in source_modules) != tuple(
        type(module) for _, module in target_modules
    ):
        raise ValueError("typed reconstruction changed module types")
    for (_, original), (_, snapshot) in zip(source_modules, target_modules, strict=True):
        snapshot.training = original.training


def _combine_policy(selected: Sequence[_OperationCandidate]) -> str:
    """Join selected numerical policy names in first-use order.

    Parameters
    ----------
    selected : sequence of _OperationCandidate
        Chosen optional operations; canonical fallbacks are omitted.

    Returns
    -------
    str
        Unique policy names joined by ``+``, or ``"canonical"`` when no
        optional candidate was selected.
    """
    policies = tuple(dict.fromkeys(candidate.numerical_policy for candidate in selected))
    return "+".join(policies) if policies else "canonical"


@dataclass(frozen=True, slots=True)
class _ExecutionSummary:
    """Read-only public state and capability report."""

    state: _ExecutionState
    derivatives: DerivativeSupport
    transforms: TransformSupport
    selected_implementations: tuple[str, ...]


class _PreparedExecution:
    """Private callable binding for one selected model, state owner, and report.

    Attributes
    ----------
    spec : ModelSpec
        Read-only canonical input/output specification used by factories.
    report : object
        Read-only state, derivative support, and transform support.

    Notes
    -----
    The read-only ``spec`` and ``report`` attributes and explicit
    ``validate_state()`` audit are the supported observable protocol. Canonical
    association, call target, and operation table remain private.
    """

    __slots__ = (
        "_canonical_model",
        "_call_model",
        "_report",
        "_operations",
        "_signature",
        "_versions",
        "_flat_guard",
        "_model_name",
    )

    def __init__(
        self,
        canonical_model: nn.Module,
        call_model: nn.Module,
        report: _ExecutionReport,
        operations: Mapping[str, Callable[..., Any]],
    ) -> None:
        """Bind the selected call model and snapshot its structural guard.

        Parameters
        ----------
        canonical_model : torch.nn.Module
            Original model associated with this execution.
        call_model : torch.nn.Module
            Live canonical model or independently reconstructed specialized model.
        report : _ExecutionReport
            Immutable support, selection, and state report.
        operations : mapping of str to callable
            Invocation-local private replacements keyed by actual operation path.

        Notes
        -----
        Live guards observe the canonical model; specialized guards observe the
        privately owned snapshot. Numeric values are not hashed on each call.
        """
        self._canonical_model = canonical_model
        self._call_model = call_model
        self._report = report
        self._operations = MappingProxyType(dict(operations))
        guarded_model = canonical_model if report.state == "live" else call_model
        self._signature = _state_signature(guarded_model)
        self._versions = (
            _state_versions(call_model)
            if report.mode == "optimized" and report.state == "specialized"
            else None
        )
        self._flat_guard = _PreparedStateGuard(call_model) if self._versions is not None else None
        self._model_name = type(canonical_model).__name__

    @property
    def spec(self) -> ModelSpec:
        """Return the canonical input and output contract."""
        return self._call_model.spec

    @property
    def report(self) -> _ExecutionSummary:
        """Return the selected state and declared capabilities."""
        return _ExecutionSummary(
            self._report.state,
            self._report.derivatives,
            self._report.transforms,
            self._report.selected_implementations,
        )

    def validate_state(self) -> None:
        """Audit the current owned state, raising if preparation is stale.

        Optimized specialized state is fixed after preparation. Normal calls do
        not audit unsupported private mutations; use this diagnostic explicitly
        or prepare a new execution after changing weights or plans.
        """
        self._validate_current_state(full=True)

    def _validate_call_state(self) -> None:
        """Keep live guards and cheap context checks outside numerical capture."""
        if self._report.mode != "optimized" or self._report.state != "specialized":
            self._validate_current_state()
        elif not skip_eager_validation():
            validator = getattr(self._call_model, "_validate_optimized_context", None)
            if validator is not None:
                if not callable(validator):
                    raise TypeError("_validate_optimized_context must be callable")
                if validator() is not None:
                    raise TypeError("_validate_optimized_context must return None")

    def _validate_current_state(self, *, full: bool = False) -> None:
        """Reject metadata/mode changes to the state owner without hashing values.

        Raises
        ------
        RuntimeError
            If live canonical structure is stale or the private specialized model
            has been structurally changed through unsupported internal access.
        """
        guarded_model = self._canonical_model if self._report.state == "live" else self._call_model
        flat_guard = self._flat_guard if not skip_eager_validation() else None
        metadata_matches = (
            flat_guard.metadata_matches(guarded_model)
            if flat_guard is not None
            else _state_signature(guarded_model) == self._signature
        )
        if not metadata_matches:
            if self._report.state == "live":
                raise _state_changed_error(self._model_name)
            raise RuntimeError("specialized execution state changed after preparation")
        if self._report.mode == "optimized" and not skip_eager_validation():
            # Extra-state hooks cover family-only invariants (for example pack
            # pointers or unregistered plans) between the mandatory generic
            # metadata and version checks. Public diagnostics select the full
            # family hook inside those same generic guard boundaries.
            extra = getattr(self._call_model, "_validate_optimized_extra_state", None)
            if extra is not None and not callable(
                getattr(self._call_model, "_validate_optimized_state", None)
            ):
                raise TypeError(
                    "_validate_optimized_extra_state requires _validate_optimized_state"
                )
            hook_name = (
                "_validate_optimized_extra_state"
                if extra is not None and not full
                else "_validate_optimized_state"
            )
            validator = getattr(self._call_model, hook_name, None)
            if validator is not None and not callable(validator):
                raise TypeError(f"{hook_name} must be callable")
            if validator is not None and validator() is not None:
                raise TypeError(f"{hook_name} must return None")
            if full and not (
                flat_guard.metadata_matches(guarded_model)
                if flat_guard is not None
                else _state_signature(guarded_model) == self._signature
            ):
                raise RuntimeError("specialized execution state changed during validation")
            if self._versions is not None and not (
                flat_guard.versions_match(self._call_model)
                if flat_guard is not None
                else _state_versions(self._call_model) == self._versions
            ):
                raise RuntimeError(
                    "optimized specialized execution values changed after preparation"
                )

    def __call__(self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None) -> Any:
        """Evaluate one prepared tensor mapping using the selected state.

        Parameters
        ----------
        inputs : mapping of str to torch.Tensor
            Canonical prepared inputs accepted by :attr:`spec`.
        halo : object or None, keyword-only
            Optional distributed context. It is accepted only when reported by
            the selected route.

        Returns
        -------
        Mapping
            The selected model's direct output mapping.

        Raises
        ------
        TypeError
            If ``inputs`` is not a mapping.
        ValueError
            If a non-``None`` halo context is unsupported.
        RuntimeError
            If live canonical structure, mode, or registered-state metadata is stale.
        """
        if not isinstance(inputs, Mapping):
            raise TypeError("prepared execution inputs must be a tensor mapping")
        if self._report.mode == "optimized" and self._report.numerical_policy == "unbound":
            raise RuntimeError("optimized execution requires predictor binding; use make_predictor")
        if halo is not None and not self.report.transforms.halo:
            raise ValueError("selected model execution does not support halo execution")
        if not torch.compiler.is_compiling():
            self._validate_call_state()
        if len(self._operations) == 0:
            return self._call_model(inputs, halo=halo)
        execute = getattr(self._call_model, "_forward_with_operations", None)
        if not callable(execute):
            raise RuntimeError(
                "selected operation bindings require the model's private "
                "_forward_with_operations path"
            )
        return execute(inputs, operation_table=self._operations, halo=halo)

    def __deepcopy__(self, memo: dict[int, Any]) -> _PreparedExecution:
        """Preserve association while a compiler makes its private trace copy.

        Parameters
        ----------
        memo : dict
            Standard ``copy.deepcopy`` identity map for already copied children.

        Returns
        -------
        _PreparedExecution
            Trace wrapper whose target and operation callables follow the same
            memoized registered or independently specialized model copy.

        Notes
        -----
        The target model and operation callables are copied through the same
        memo so bound module references follow the trace model. Copies isolate
        tracing mutations from the caller-owned frozen snapshot. Compiled
        optimized variants retain their independent owners for the lifetime of
        pointer-bound plans, including allocations not read explicitly by FX.
        The original source model is not rebound as specialized state.
        """
        found = memo.get(id(self))
        if found is not None:
            return found
        # ModelSpec contains immutable mapping proxies and is shared semantic
        # metadata rather than numerical state. Live children are already
        # covered by the compiler's declaration memo; specialized reconstruction
        # introduces a separate but equally immutable spec object.
        spec = getattr(self._call_model, "spec", None)
        if spec is not None:
            memo.setdefault(id(spec), spec)
        duplicate = type(self).__new__(type(self))
        memo[id(self)] = duplicate
        duplicate._call_model = copy.deepcopy(self._call_model, memo)
        duplicate._canonical_model = duplicate._call_model
        duplicate._operations = MappingProxyType(copy.deepcopy(dict(self._operations), memo))
        duplicate._signature = _state_signature(duplicate._call_model)
        duplicate._versions = (
            _state_versions(duplicate._call_model) if self._versions is not None else None
        )
        duplicate._flat_guard = (
            _PreparedStateGuard(duplicate._call_model) if self._flat_guard is not None else None
        )
        duplicate._report = self._report
        duplicate._model_name = self._model_name
        return duplicate


def _supported_operation_global(value: Any) -> bool:
    """Check one direct global binding for hidden mutable operation state."""
    if isinstance(value, (types.ModuleType, type)) or inspect.isbuiltin(value):
        return True
    if value is None or isinstance(value, (bool, numbers.Number, str, bytes)):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_supported_operation_global(item) for item in value)
    if inspect.isfunction(value):
        return not value.__closure__ and not value.__defaults__ and not value.__kwdefaults__
    return False


def _validate_prepared_operations(executions: tuple[Any, ...]) -> None:
    """Require compiled prepared operations to use bounded registered bindings.

    Parameters
    ----------
    executions : tuple
        Prepared callables whose selected private operation tables will be
        compiled by a complete calculation or convenience runner.

    Raises
    ------
    TypeError
        If a selected operation is not a bound method of its call model or a
        registered submodule, carries closure/default state, or references a
        direct global binding outside the supported immutable set.

    Notes
    -----
    This check inspects selected operations without invoking them. Raw prepared
    calls remain unrestricted. The check covers direct function globals only
    and makes no purity claim for arbitrary function graphs or mutable state
    reachable through allowed modules.
    """
    for execution in executions:
        owners = {id(module) for module in execution._call_model.modules()}
        operations = dict(execution._operations)
        if execution._report.mode == "optimized":
            for name in _COMPILER_VISIBLE_OPTIMIZED_HOOKS:
                operation = getattr(execution._call_model, name, None)
                if operation is not None:
                    operations[name] = operation
        for path, operation in operations.items():
            if not inspect.ismethod(operation):
                raise TypeError(
                    f"prepared operation {path!r} has an unsupported binding; "
                    "expected a Python bound method of its call model or a registered submodule"
                )
            owner = operation.__self__
            if not isinstance(owner, nn.Module) or id(owner) not in owners:
                raise TypeError(
                    f"prepared operation {path!r} has an unsupported binding; "
                    "its bound module is not the call model or a registered submodule"
                )
            function = operation.__func__
            if function.__closure__:
                raise TypeError(
                    f"prepared operation {path!r} has an unsupported binding; "
                    "its method closes over local state"
                )
            if function.__defaults__ or function.__kwdefaults__:
                raise TypeError(
                    f"prepared operation {path!r} has an unsupported binding; "
                    "its method declares positional or keyword defaults"
                )
            try:
                global_bindings = inspect.getclosurevars(function).globals
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"prepared operation {path!r} has unsupported global bindings"
                ) from error
            for name, value in global_bindings.items():
                if not _supported_operation_global(value):
                    raise TypeError(
                        f"prepared operation {path!r} has unsupported global binding "
                        f"{name!r} ({type(value).__name__}); use a bound method with no "
                        "closure/default state and immutable direct globals"
                    )


def _validate_external_composition(execution: _PreparedExecution) -> None:
    """Reject an optimized execution that still requires predictor binding."""
    if execution._report.mode == "optimized" and execution._report.numerical_policy == "unbound":
        raise ValueError(
            "unbound optimized execution does not support external composition; "
            "use make_predictor to bind and run it"
        )


def _specialized_execution_for_compilation(value: object) -> object:
    """Make a shallow specialized binding associated with its registered snapshot.

    Parameters
    ----------
    value : object
        A model or prepared execution supplied to a generated complete-call
        calculation.

    Returns
    -------
    object
        The original value for canonical/live execution, or a shallow private
        prepared wrapper whose canonical association and call target are the
        already-owned specialized snapshot.

    Raises
    ------
    RuntimeError
        If the prepared execution's guarded state changed before the wrapper
        was made.

    Notes
    -----
    This helper does not reconstruct state, rerun operation selection, or refresh
    the specialized signature. It preserves the caller's original execution and
    gives only the generated complete-call wrapper an association to the same
    frozen snapshot it registers as a child module.
    """
    if not isinstance(value, _PreparedExecution) or value.report.state != "specialized":
        return value
    value._validate_current_state()
    associated = type(value).__new__(type(value))
    associated._canonical_model = value._call_model
    associated._call_model = value._call_model
    associated._report = value._report
    associated._operations = value._operations
    associated._signature = value._signature
    associated._versions = value._versions
    associated._flat_guard = value._flat_guard
    associated._model_name = value._model_name
    return associated


def _validate_request_report(
    request: PotentialRequest | None,
    spec: ModelSpec,
    report: _ExecutionReport,
    *,
    training: bool = False,
    compile_derivatives: bool = False,
    require_input_adjoints: bool = False,
    require_compilation: bool = False,
) -> tuple[bool, bool]:
    """Check a request or compiler route against its selected execution report.

    Parameters
    ----------
    request : PotentialRequest or None
        Requested outputs. ``None`` is used by compilers that discover an
        energy-derivative route while tracing.
    spec : ModelSpec
        Output recipes used to classify energy-derived forces and stress.
    report : _ExecutionReport
        Selected capabilities and transform restrictions.
    training : bool, default=False
        Whether parameter-gradient graphs are required.
    compile_derivatives : bool, default=False
        Whether the request explicitly requires compiled derivative execution.
    require_input_adjoints : bool, default=False
        Whether a compiler-discovered route requires input derivatives.
    require_compilation : bool, default=False
        Whether compiled dynamic FX execution is required.

    Returns
    -------
    tuple of bool
        Whether the requested force and stress recipes derive from energy.

    Raises
    ------
    TypeError
        If a supplied request or report has the wrong type.
    ValueError
        If the requested route is not declared by the selected execution.

    Notes
    -----
    The returned booleans identify only requested outputs whose recipes derive
    from energy. Direct force or stress outputs do not imply input adjoints;
    compiler-discovered derivative paths communicate that requirement through
    ``require_input_adjoints`` while passing ``request=None``.
    """
    if request is not None and not isinstance(request, PotentialRequest):
        raise TypeError("request must be a PotentialRequest")
    if not isinstance(report, _ExecutionReport):
        raise TypeError("report must be an execution report")
    if request is None:
        forces = False
        stress = False
    else:
        unknown = request.outputs - spec.outputs.keys()
        if unknown:
            raise ValueError(
                f"selected model execution does not support requested outputs: {sorted(unknown)}"
            )
        forces = any(isinstance(spec.outputs[name], ForcesFromEnergy) for name in request.outputs)
        stress = any(isinstance(spec.outputs[name], StressFromEnergy) for name in request.outputs)
    derivatives = report.derivatives
    transforms = report.transforms
    if not derivatives.forward:
        raise ValueError("selected model execution does not support canonical forward")
    if training and not derivatives.parameter_gradients:
        raise ValueError("selected model execution does not support parameter gradients")
    if (forces or stress or require_input_adjoints) and not derivatives.input_adjoints:
        raise ValueError("selected model execution does not support requested input derivatives")
    if training and (forces or stress) and not derivatives.force_stress_parameter_gradients:
        raise ValueError(
            "selected model execution does not support parameter gradients through "
            "energy-derived forces or stress"
        )
    if (compile_derivatives or require_compilation) and not transforms.compilation:
        raise ValueError("selected model execution does not support derivative compilation")
    if require_compilation and not transforms.dynamic_fx:
        raise ValueError("selected model execution does not support dynamic FX compilation")
    return forces, stress


def prepare_execution(
    model: nn.Module,
    *,
    mode: str = "canonical",
    state: _ExecutionState = "specialized",
) -> _PreparedExecution:
    """Prepare a callable over a native model's selected numerical route.

    Parameters
    ----------
    model : torch.nn.Module
        Native mapping-core model with a public specification and canonical
        support declarations. Specialized preparation requires
        ``export_construction`` and ``from_construction`` methods; live
        preparation does not.
    mode : str, default="canonical"
        ``"canonical"`` preserves native numerics. ``"optimized"`` delegates
        to a model-owned implementation and requires specialized state.
    state : {"live", "specialized"}, default="specialized"
        ``"live"`` observes in-place parameter and buffer value updates.
        ``"specialized"`` reconstructs an independent frozen-parameter snapshot.

    Returns
    -------
    _PreparedExecution
        Callable accepting ``(inputs, *, halo=None)`` with read-only ``spec``
        and ``report`` attributes. The report exposes ``state``, ``derivatives``
        and ``transforms``. Concrete report and callable classes remain private.

    Raises
    ------
    TypeError
        If the model or state has an invalid type, or specialized preparation
        lacks either construction method.
    ValueError
        If the mode is unknown or the selected route is unavailable.
    RuntimeError
        If specialized reconstruction detects source-state changes.

    Notes
    -----
    The returned object does not own optimizer or checkpoint state. Live calls
    reject module, mode, registered-state identity, metadata, or trainability
    changes and direct the caller to prepare again. Specialized calls use
    independent registered tensors, preserve per-module modes and construction
    semantics, and allow gradients with respect to inputs. Specialized parameters
    are frozen,
    so the report removes parameter and mixed force/stress parameter-gradient
    guarantees without disabling input adjoints. Unsupported optimized families
    and unknown mode strings fail explicitly. Optional
    family builders can select eligible invocation-local operations or report
    canonical fallback with reasons, but cannot mutate the model or broaden
    canonical support.

    Examples
    --------
    >>> execution = prepare_execution(model, state="live")
    >>> result = execution(prepared_inputs)
    >>> execution.report.state
    'live'
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(mode, str):
        raise TypeError("mode must be a string")
    if mode not in {"canonical", "optimized"}:
        raise ValueError(
            f"unknown or unavailable execution mode {mode!r}; available modes are "
            "'canonical' and family-supported 'optimized'"
        )
    if not isinstance(state, str):
        raise TypeError("state must be a string")
    if state not in {"live", "specialized"}:
        raise ValueError("state must be 'live' or 'specialized'")
    if mode == "optimized" and state != "specialized":
        raise ValueError("optimized execution currently requires state='specialized'")
    spec, canonical_derivatives, canonical_transforms = _model_declarations(model)
    if not canonical_derivatives.forward:
        raise ValueError("canonical model execution does not support forward")
    if mode == "optimized":
        hook = getattr(model, "_prepare_optimized_execution", None)
        if hook is None:
            raise ValueError(f"{type(model).__name__} does not support optimized execution")
        if not callable(hook):
            raise TypeError("_prepare_optimized_execution must be callable")
        # Private construction may initialize temporary modules. Do not consume
        # the application's CPU or already-used CUDA random streams on success
        # or failure, and do not initialize unrelated devices.
        with (
            _versioned_optimized_setup(),
            torch.random.fork_rng(devices=_optimized_rng_devices(model)),
        ):
            snapshot = _specialize_native_model(model)
            owner = snapshot._prepare_optimized_execution(example_inputs=None)
            _validate_optimized_owner(owner, spec=spec)
            return _assemble_execution(
                model,
                owner,
                mode=mode,
                state="specialized",
                example_inputs=None,
                support_ceiling=(canonical_derivatives, canonical_transforms),
            )
    if state == "specialized":
        call_model = _specialize_native_model(model)
        report_state: _ExecutionState = "specialized"
    else:
        call_model = model
        report_state = "live"

    return _assemble_execution(
        model, call_model, mode=mode, state=report_state, example_inputs=None
    )


@contextmanager
def _versioned_optimized_setup() -> Iterator[None]:
    """Keep newly owned state versioned without changing numerical call context."""
    if torch.is_inference_mode_enabled():
        # Disabling inference also enables grad. Optimized packing and binding
        # remain non-differentiable under the caller's inference context.
        with torch.inference_mode(False), torch.no_grad():
            yield
    else:
        yield


def _optimized_rng_devices(model: nn.Module) -> list[int]:
    """Limit setup RNG preservation to CUDA devices used by registered state."""
    return sorted(
        {
            tensor.device.index
            for _, _, tensor in _registered_tensors(model)
            if tensor.device.type == "cuda" and tensor.device.index is not None
        }
    )


def _validate_optimized_owner(owner: object, *, spec: ModelSpec) -> OptimizedGraphInputs | None:
    """Require registered, frozen numerical owners with the native contract."""
    if not isinstance(owner, nn.Module):
        raise TypeError("optimized hooks must return a torch.nn.Module owner")
    owner_spec, _, _ = _model_declarations(owner)
    if owner_spec != spec:
        raise ValueError("optimized owner must preserve the native ModelSpec")
    if any(parameter.requires_grad for parameter in owner.parameters()):
        raise ValueError("optimized specialized owner parameters must be frozen")
    graph_inputs = _optimized_graph_inputs(owner)
    for name in (
        "_bind_optimized_execution",
        "_prepare_optimized_batch",
        "_prepare_optimized_geometry",
        "_validate_optimized_batch",
        "_validate_optimized_raw_inputs",
        "_validate_optimized_context",
        "_validate_optimized_state",
        "_validate_optimized_extra_state",
        "_requires_optimized_rebind",
    ):
        hook = getattr(owner, name, None)
        if hook is not None and not callable(hook):
            raise TypeError(f"{name} must be callable")
    if getattr(owner, "_validate_optimized_extra_state", None) is not None and not callable(
        getattr(owner, "_validate_optimized_state", None)
    ):
        raise TypeError("_validate_optimized_extra_state requires _validate_optimized_state")
    owners = {id(module) for module in owner.modules()}
    for name in _COMPILER_VISIBLE_OPTIMIZED_HOOKS:
        hook = getattr(owner, name, None)
        if hook is not None and (not inspect.ismethod(hook) or id(hook.__self__) not in owners):
            raise TypeError(f"{name} must be a registered module bound method")
    return graph_inputs


def _optimized_graph_inputs(owner: nn.Module) -> OptimizedGraphInputs | None:
    """Validate an opted-in graph policy without traversing registered state."""
    policy = getattr(owner, "_optimized_graph_inputs", None)
    if policy is None:
        return None
    if not isinstance(policy, OptimizedGraphInputs):
        raise TypeError("_optimized_graph_inputs must be OptimizedGraphInputs")
    if not callable(getattr(owner, "_validate_optimized_batch", None)):
        raise TypeError("optimized graph input policy requires _validate_optimized_batch")
    for name in policy.wide_indices | set(policy.fixed_buffers):
        declaration = owner.spec.tensors.get(name)
        if declaration is None or declaration.native_dtype != torch.int32:
            raise ValueError(f"optimized graph input {name!r} must declare native int32 storage")
        if name in policy.wide_indices and not (
            torch.int64 in declaration.convertible_dtypes or "int" in declaration.convertible_dtypes
        ):
            raise ValueError(f"optimized graph input {name!r} must declare int64 conversion")
    for name in policy.fixed_buffers:
        try:
            value = owner.get_buffer(name)
        except AttributeError as error:
            raise ValueError(f"optimized fixed graph buffer {name!r} must be registered") from error
        if value.dtype != torch.int32 or value.layout != torch.strided:
            raise ValueError(f"optimized fixed graph buffer {name!r} must be strided int32")
    return policy


def _storage_byte_interval(tensor: torch.Tensor) -> tuple[torch.device, int, int] | None:
    """Read an address interval from storage metadata, without reading values."""
    if tensor.layout != torch.strided or tensor.is_meta:
        return None
    storage = tensor.untyped_storage()
    size = storage.nbytes()
    if not size:
        return None
    start = storage.data_ptr()
    return (tensor.device, start, start + size) if start else None


def _bind_optimized_execution(
    execution: object,
    *,
    example_batch: Mapping[str, torch.Tensor | int | None],
    request: PotentialRequest,
) -> object:
    """Stage a predictor-local owner without changing the shared preparation.

    Family binding hooks must treat static packs as read-only and return a new
    module. Sharing registered pack children is permitted; mutable system state
    belongs to the new module. No binding is installed onto the static owner.
    """
    if not isinstance(execution, _PreparedExecution) or execution._report.mode != "optimized":
        return execution
    execution._validate_current_state()
    owner = execution._call_model
    binder = getattr(owner, "_bind_optimized_execution", None)
    if binder is None:
        return execution
    if not isinstance(example_batch, Mapping):
        raise TypeError("runner batch must be a tensor mapping")
    caller_tensors = tuple(
        (name, value) for name, value in example_batch.items() if isinstance(value, torch.Tensor)
    )
    versions = _state_versions(owner)
    with (
        _versioned_optimized_setup(),
        torch.random.fork_rng(devices=_optimized_rng_devices(owner)),
    ):
        bound = binder(example_batch=example_batch, request=request)
        if bound is owner:
            raise TypeError("optimized binding must return a distinct module owner")
        graph_inputs = _validate_optimized_owner(bound, spec=execution.spec)
        if graph_inputs is not None and graph_inputs.fixed_buffers:
            caller_storage = tuple(
                (name, tensor, _storage_byte_interval(tensor)) for name, tensor in caller_tensors
            )
            for name in graph_inputs.fixed_buffers:
                fixed = bound.get_buffer(name)
                owned = _storage_byte_interval(fixed)
                for caller_name, caller_tensor, caller in caller_storage:
                    # DLPack and similar imports can share memory without
                    # sharing a StorageImpl or the same start address.
                    overlaps = (
                        owned is not None
                        and caller is not None
                        and owned[0] == caller[0]
                        and owned[1] < caller[2]
                        and caller[1] < owned[2]
                    )
                    if overlaps or torch._C._is_alias_of(fixed, caller_tensor):
                        raise ValueError(
                            f"optimized fixed graph buffer {name!r} aliases caller input "
                            f"{caller_name!r}; bind independent owned storage"
                        )
        if getattr(bound, "_bind_optimized_execution", None) is not None:
            raise TypeError("optimized binding must return a bound owner, not another preparation")
        result = _assemble_execution(
            execution._canonical_model,
            bound,
            mode="optimized",
            state="specialized",
            example_inputs=None,
            support_ceiling=(execution.report.derivatives, execution.report.transforms),
        )
        execution._validate_current_state()
        if _state_versions(owner) != versions:
            raise RuntimeError("optimized binding modified shared packed state")
        result._validate_current_state()
        return result


def _assemble_execution(
    model: nn.Module,
    call_model: nn.Module,
    *,
    mode: str,
    state: _ExecutionState,
    example_inputs: Mapping[str, torch.Tensor] | None,
    support_ceiling: tuple[DerivativeSupport, TransformSupport] | None = None,
) -> _PreparedExecution:
    """Select operations and publish a fully validated private call binding."""
    _, canonical_derivatives, canonical_transforms = _model_declarations(call_model)
    if support_ceiling is not None:
        # Use immutable preparation-time declarations, never the mutable source
        # model's current capabilities when creating another system binding.
        canonical_derivatives = _supported_derivatives(
            canonical_derivatives, (support_ceiling[0],), specialized=state == "specialized"
        )
        canonical_transforms = _supported_transforms(canonical_transforms, (support_ceiling[1],))
    report_state = state
    unbound = (
        mode == "optimized" and getattr(call_model, "_bind_optimized_execution", None) is not None
    )
    if unbound:
        operation_table, selections, selected_candidates = MappingProxyType({}), (), ()
    else:
        operation_table, selections, selected_candidates = _operation_bindings(
            call_model,
            mode=mode,
            state=report_state,
            example_inputs=example_inputs,
        )
    derivatives = _supported_derivatives(
        canonical_derivatives,
        tuple(
            candidate.derivatives
            for candidate in selected_candidates
            if candidate.derivatives is not None
        ),
        specialized=report_state == "specialized",
    )
    transforms = _supported_transforms(
        canonical_transforms,
        tuple(
            candidate.transforms
            for candidate in selected_candidates
            if candidate.transforms is not None
        ),
    )
    restrictions = tuple(
        dict.fromkeys(
            restriction
            for candidate in selected_candidates
            for restriction in candidate.restrictions
        )
    )
    assumptions = tuple(
        dict.fromkeys(
            assumption for candidate in selected_candidates for assumption in candidate.assumptions
        )
    )
    if report_state == "specialized":
        restrictions = (*restrictions, "specialized parameters are frozen")
        assumptions = (*assumptions, "specialized values come from typed native reconstruction")
    if unbound:
        restrictions = (
            *restrictions,
            "system binding required through make_predictor; no numerical route selected",
        )
    report = _ExecutionReport(
        mode=mode,
        state=report_state,
        operations=selections,
        numerical_policy="unbound" if unbound else _combine_policy(selected_candidates),
        restrictions=restrictions,
        assumptions=assumptions,
        derivatives=derivatives,
        transforms=transforms,
    )
    # The callable is published only after reconstruction, operation selection,
    # and report validation have all succeeded.
    execution = _PreparedExecution(model, call_model, report, operation_table)
    if mode == "optimized":
        # Optimized numerical hooks are always registered methods. Enforce this
        # before eager example preparation too, not only when a compiler runs.
        _validate_prepared_operations((execution,))
        execution._validate_current_state()
    return execution


def validate_execution(
    model: nn.Module,
    request: PotentialRequest,
    *,
    execution: _PreparedExecution | None = None,
    training: bool = False,
    require_direct_callable: bool = False,
) -> None:
    """Validate a request against a model or its prepared execution.

    ``training`` requests parameter-gradient support independently of module
    modes and autograd settings. Validation checks the exact model association
    and freshness of prepared state without rebuilding or changing that state.

    Parameters
    ----------
    model : torch.nn.Module
        Canonical model whose route will evaluate the requested outputs.
    request : PotentialRequest
        Requested direct or energy-derived outputs.
    execution : prepared execution or None, optional
        Prepared execution associated with this exact model.
        ``None`` checks the model's canonical declarations directly.
    training : bool, default=False
        Whether the request must retain parameter-gradient graphs.
    require_direct_callable : bool, default=False
        Whether the caller will invoke the prepared execution directly. Use
        ``make_predictor`` to run a preparation that requires binding.

    Returns
    -------
    None
        Successful validation does not change model or execution state.

    Raises
    ------
    TypeError
        If arguments or required model declarations have invalid types.
    ValueError
        If the model association or requested capabilities are unsupported, or
        direct invocation was required for a preparation that needs binding.
    RuntimeError
        If the prepared execution's guarded state has changed.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(request, PotentialRequest):
        raise TypeError("request must be a PotentialRequest")
    if type(training) is not bool:
        raise TypeError("training must be boolean")
    if type(require_direct_callable) is not bool:
        raise TypeError("require_direct_callable must be boolean")
    if execution is None:
        _, _, report, _ = _execution_parts(model)
        spec = model.spec
    else:
        if not isinstance(execution, _PreparedExecution):
            raise TypeError("execution must be a prepared execution")
        if execution._canonical_model is not model:
            raise ValueError("execution is not associated with this exact model")
        if require_direct_callable:
            _validate_external_composition(execution)
        execution._validate_current_state()
        report = execution._report
        spec = execution.spec
    _validate_request_report(request, spec, report, training=training)
