# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile complete caller-owned numerical calculations with live state."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import sympy
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import GraphModule, Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)
from torch.utils._sympy import functions as _sympy_functions

from nvalchemi_models._runtime.compilation_context import (
    capture_derivative_route,
    use_validated_trace_modules,
)
from nvalchemi_models._runtime.compile import _preserve_rng_state, create_compiled_runner
from nvalchemi_models._runtime.module_guard import _class_attribute
from nvalchemi_models.execution import (
    DerivativeSupport,
    TransformSupport,
    _optimized_rng_devices,
    _prepared_executions,
    _state_signature,
    _validate_prepared_operations,
    _validate_request_report,
)

__all__ = ("compile_calculation",)

# Deliberately bounded: unknown expression types keep the original evaluator.
# Exact library classes, not a class's self-declared namespace, authorize reuse.
_SHAPE_EXPRESSION_TYPES = frozenset(
    [
        getattr(sympy, name)
        for name in (
            "Symbol",
            "Dummy",
            "Integer",
            "Rational",
            "Float",
            "Add",
            "Mul",
            "Pow",
            "Mod",
            "Min",
            "Max",
            "Equality",
            "Unequality",
            "StrictLessThan",
            "LessThan",
            "StrictGreaterThan",
            "GreaterThan",
            "And",
            "Or",
            "Not",
            "Xor",
        )
    ]
    + [
        type(value)
        for value in (
            sympy.S.Zero,
            sympy.S.One,
            sympy.S.NegativeOne,
            sympy.S.Half,
            sympy.true,
            sympy.false,
        )
    ]
    + [
        getattr(_sympy_functions, name)
        for name in (
            "FloorDiv",
            "CleanDiv",
            "ModularIndexing",
            "PythonMod",
            "Mod",
            "Min",
            "Max",
            "CeilToInt",
            "FloorToInt",
            "CeilDiv",
            "TruncToInt",
            "IntTrueDiv",
            "IsNonOverlappingAndDenseIndicator",
        )
        if hasattr(_sympy_functions, name)
    ]
)
_SHAPE_EVALUATORS = {
    kind: tuple((kind, name, getattr(kind, name)) for name in ("subs", "_subs", "_eval_subs"))
    for kind in _SHAPE_EXPRESSION_TYPES
}


@dataclass(frozen=True)
class _SpecializedPlanRunner:
    """Keep independent pointer-bound plans alive with one compiled variant.

    The owners are deliberately outside the numerical GraphModule. An opaque
    descriptor may reference registered allocations absent from FX tensor
    reads; retaining only get_attr tensors would release those allocations.
    """

    runner: Callable[..., Any]
    owners: tuple[nn.Module, ...]

    def __call__(self, *args: torch.Tensor) -> Any:
        return self.runner(*args)


@dataclass(frozen=True)
class _ShapeGuard:
    """Bind one symbolic metadata predicate to the input metadata that controls it.

    Attributes
    ----------
    expression : Any
        SymPy-compatible predicate recorded by Torch's ``ShapeEnv``.
    bindings : tuple
        Symbol-to-input name, metadata property, and axis locations used to
        evaluate ``expression`` for each invocation.
    expected : bool
        Truth value observed for the example inputs used to trace this variant.
    """

    expression: Any
    bindings: tuple[tuple[Any, str, str, int], ...]
    expected: bool
    _cache_expression: Any = field(default=None, init=False, compare=False, hash=False, repr=False)
    _cache_observers: tuple[Any, ...] = field(
        default=(), init=False, compare=False, hash=False, repr=False
    )
    _evaluations: list[Any] = field(
        default_factory=lambda: [None], init=False, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.expression, sympy.Basic):
            return
        kinds = frozenset(type(node) for node in sympy.preorder_traversal(self.expression))
        if not kinds <= _SHAPE_EXPRESSION_TYPES or any(
            type(symbol) not in (sympy.Symbol, sympy.Dummy) for symbol, _, _, _ in self.bindings
        ):
            return
        observers = tuple(observer for kind in kinds for observer in _SHAPE_EVALUATORS[kind])
        if all(getattr(kind, name) is original for kind, name, original in observers):
            object.__setattr__(self, "_cache_expression", self.expression)
            object.__setattr__(self, "_cache_observers", observers)


# Host observation batching has a fixed safety-preflight cost. This measured
# strategy cutover counts predicates only, never tensor sizes or input values.
_MIN_PREPARED_SHAPE_GUARDS = 16


class _PreparedShapeGuards(tuple):
    """Variant-owned observation sharing for an entirely trusted guard set.

    Only pure symbolic results survive calls. Metadata is collected lazily in
    an invocation-local dictionary; custom observers use the ordered reference
    evaluator instead. No batch/tensor objects enter the prepared plan.
    """

    def __new__(cls, guards):
        self = super().__new__(cls, guards)
        self._plan = None
        records = []
        observers = {}
        names = set()
        properties = {}
        locations = {}
        location_specs = []
        for guard in self:
            if (
                type(guard) is not _ShapeGuard
                or type(guard.expected) is not bool
                or guard._cache_expression is None
                or guard.expression is not guard._cache_expression
                or type(guard.bindings) is not tuple
                or type(guard._cache_observers) is not tuple
                or type(guard._evaluations) is not list
                or len(guard._evaluations) != 1
            ):
                return self
            bindings = []
            for binding in guard.bindings:
                if (
                    type(binding) is not tuple
                    or len(binding) != 4
                    or type(binding[0]) not in (sympy.Symbol, sympy.Dummy)
                    or type(binding[1]) is not str
                    or type(binding[2]) is not str
                    or binding[2] not in ("shape", "stride")
                    or type(binding[3]) is not int
                ):
                    return self
                symbol, name, kind, axis = binding
                property_slot = properties.setdefault((name, kind), len(properties))
                location = name, kind, axis
                if location not in locations:
                    locations[location] = len(locations)
                    location_specs.append((property_slot, axis))
                bindings.append((symbol, locations[location]))
                names.add(name)
            for kind, name, original in guard._cache_observers:
                observers[kind, name] = original
            records.append(
                (
                    guard,
                    guard.expression,
                    guard.bindings,
                    guard.expected,
                    guard._cache_observers,
                    guard._evaluations,
                    tuple(bindings),
                    [None],
                )
            )
        # Never bless preexisting user metadata descriptors as a baseline.
        for name in ("shape", "stride", "__getattribute__"):
            original = _class_attribute(torch._C.TensorBase, name)
            if _class_attribute(torch.Tensor, name) is not original:
                return self
            observers[torch.Tensor, name] = original
        for name in ("__torch_function__", "__torch_dispatch__"):
            observers[torch.Tensor, name] = _class_attribute(torch.Tensor, name)
        # Resolve every exact (kind, name), including ABSENT entries in every
        # preceding MRO class. Sharing these raw reads avoids repeated Python
        # MRO searches while still detecting a new subclass override/descriptor.
        absent = object()
        mros = {}
        namespaces = {}
        metaclass_names = {}
        for (kind, name), original in observers.items():
            if _class_attribute(kind, name) is not original:
                return self
            mro = type.__getattribute__(kind, "__mro__")
            mros[kind] = (mro, type(kind))
            metaclass_names.setdefault(type(kind), set()).add(name)
            for base in mro:
                value = type.__getattribute__(base, "__dict__").get(name, absent)
                namespaces.setdefault(base, {})[name] = value
                if value is not absent:
                    break
        # Ordinary class getattr also consults its metaclass. Reject custom
        # lookup hooks/observer slots rather than blessing their current return
        # value; record ABSENT slots so later descriptors cannot be missed.
        for meta, names_in_meta in metaclass_names.items():
            if _class_attribute(meta, "__getattribute__") is not type.__getattribute__:
                return self
            mro = type.__getattribute__(meta, "__mro__")
            mros[meta] = (mro, type(meta))
            for base in mro:
                namespace = type.__getattribute__(base, "__dict__")
                watched = namespaces.setdefault(base, {})
                for name in ("__getattribute__", "__getattr__", *names_in_meta):
                    value = namespace.get(name, absent)
                    if name == "__getattribute__":
                        if (
                            value is not absent
                            and value is not type.__getattribute__
                            and value is not object.__getattribute__
                        ):
                            return self
                    elif value is not absent:
                        return self
                    watched[name] = value
        self._plan = (
            tuple(records),
            tuple(observers.items()),
            tuple(names),
            tuple(mros.items()),
            tuple((kind, tuple(attributes.items())) for kind, attributes in namespaces.items()),
            absent,
            tuple(properties),
            tuple(location_specs),
        )
        return self

    def _match(self, batch):
        """Return None for whole-set fallback, otherwise an ordered match."""
        if (
            self._plan is None
            or type(batch) is not dict
            or any(type(key) is not str for key in batch)
        ):
            return None
        records, _, names, mros, namespaces, absent, properties, locations = self._plan
        if any(name not in batch or type(batch[name]) is not torch.Tensor for name in names):
            return None
        # Metadata interception can make repeated reads observable or mutate a
        # later predicate. Missing optional inspection APIs disable grouping.
        checks = (
            "_is_torch_function_mode_enabled",
            "_len_torch_dispatch_stack",
            "_are_functorch_transforms_active",
        )
        try:
            if any(
                getattr(torch._C, name, None) is None or getattr(torch._C, name)()
                for name in checks
            ):
                return None
            pre_dispatch = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)
            is_included = getattr(torch._C, "_dispatch_tls_is_dispatch_key_included", None)
            if pre_dispatch is None or is_included is None or is_included(pre_dispatch):
                return None
            mode_key = getattr(torch._C, "_TorchDispatchModeKey", None)
            mode_getter = getattr(torch._C, "_get_dispatch_mode", None)
            if (
                mode_key is None
                or mode_getter is None
                or any(mode_getter(key) is not None for key in mode_key.__members__.values())
            ):
                return None
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
        for guard, expression, bindings, expected, cached_observers, evaluations, _, _ in records:
            if (
                guard.expression is not expression
                or guard.bindings is not bindings
                or guard.expected is not expected
                or guard._cache_expression is not expression
                or guard._cache_observers is not cached_observers
                or guard._evaluations is not evaluations
                or len(evaluations) != 1
            ):
                return None
        for kind, (original_mro, original_meta) in mros:
            if (
                type(kind) is not original_meta
                or type.__getattribute__(kind, "__mro__") is not original_mro
            ):
                return None
        for kind, attributes in namespaces:
            namespace = type.__getattribute__(kind, "__dict__")
            for name, original in attributes:
                if namespace.get(name, absent) is not original:
                    return None
        metadata = [None] * len(properties)
        values = [None] * len(locations)
        for guard, expression, _, _, _, evaluations, bindings, recent in records:
            current = []
            for symbol, location in bindings:
                if values[location] is None:
                    property_slot, axis = locations[location]
                    if metadata[property_slot] is None:
                        name, kind = properties[property_slot]
                        tensor = batch[name]
                        metadata[property_slot] = (
                            tensor.shape if kind == "shape" else tensor.stride()
                        )
                    # Keep metadata errors outside the symbolic try/except and
                    # first-use ordered, just as in the reference evaluator.
                    values[location] = int(metadata[property_slot][axis])
                current.append(values[location])
            current = tuple(current)
            try:
                cached = evaluations[0]
                previous = recent[0]
                if previous is not None and previous[0] == current and previous[1] is cached:
                    observed = cached[1]
                else:
                    substitutions = {
                        symbol: value for (symbol, _), value in zip(bindings, current, strict=True)
                    }
                    key = tuple(substitutions.items())
                    if cached is not None and cached[0] == key:
                        observed = cached[1]
                    else:
                        observed = bool(expression.subs(substitutions))
                        evaluations[0] = (key, observed)
                    recent[0] = (current, evaluations[0])
            except (AttributeError, TypeError, ValueError):
                return False
            if observed != guard.expected:
                return False
        return True


def _attribute(root: nn.Module, target: str) -> Any:
    """Resolve an FX ``get_attr`` target through nested module attributes."""
    value: Any = root
    for name in target.split("."):
        value = getattr(value, name)
    return value


def _participants(calculation: nn.Module) -> tuple[tuple[DerivativeSupport, TransformSupport], ...]:
    """Collect and validate execution declarations for modules with a ModelSpec.

    Parameters
    ----------
    calculation : torch.nn.Module
        Complete module tree whose numerical route will be traced.

    Returns
    -------
    tuple of (DerivativeSupport, TransformSupport)
        Declarations found on modules that expose a ``ModelSpec``. Modules may
        share the same spec object; one declaration pair for that spec object is
        sufficient for modules that omit the pair.

    Raises
    ------
    TypeError
        If a unique spec object has no declaration pair, or a present pair uses
        values other than the public support record types.
    """
    declarations: list[tuple[DerivativeSupport, TransformSupport]] = []
    declared_specs: set[int] = set()
    missing: dict[int, tuple[str, ...]] = {}
    for name, module in calculation.named_modules(remove_duplicate=False):
        spec = getattr(module, "spec", None)
        if spec is None:
            continue
        derivatives = getattr(module, "canonical_derivatives", None)
        transforms = getattr(module, "canonical_transforms", None)
        missing_fields = tuple(
            field
            for field, value in (
                ("canonical_derivatives", derivatives),
                ("canonical_transforms", transforms),
            )
            if value is None
        )
        identity = id(spec)
        if missing_fields:
            missing.setdefault(identity, (name or "<calculation>", *missing_fields))
            continue
        if not isinstance(derivatives, DerivativeSupport) or not isinstance(
            transforms, TransformSupport
        ):
            raise TypeError(
                "modules with a ModelSpec must declare canonical_derivatives and "
                "canonical_transforms using the public support records"
            )
        declarations.append((derivatives, transforms))
        declared_specs.add(identity)
    for identity, fields in missing.items():
        if identity not in declared_specs:
            path, *properties = fields
            raise TypeError(
                f"{path} is missing required execution declarations: {', '.join(properties)}"
            )
    return tuple(declarations)


def _validate_prepared_associations(calculation: nn.Module) -> tuple[Any, ...]:
    """Validate and snapshot prepared callables stored on a calculation module.

    Parameters
    ----------
    calculation : torch.nn.Module
        Caller-owned calculation whose registered tree supplies canonical model
        associations for any prepared callables it retains.

    Returns
    -------
    tuple
        Distinct prepared callables found on the calculation tree, in traversal
        order.

    Raises
    ------
    ValueError
        If a prepared callable's canonical model is not registered on the
        calculation.
    TypeError
        If a prepared callable declares an invalid support report.

    Notes
    -----
    A prepared callable's associated model must be registered on the caller-owned
    calculation. Ordinary specialized calculations retain their source association
    and therefore remain subject to that registered source's compiler guards.
    Generated specialized convenience calculations use a shallow private binding
    to their already-owned snapshot and register that same snapshot. Specialized
    state is validated independently across tracing and replay.
    """
    registered = {id(module) for module in calculation.modules()}
    prepared = _prepared_executions(calculation)
    _validate_prepared_operations(prepared)
    for execution in prepared:
        if (
            execution._report.mode == "optimized"
            and execution._report.numerical_policy == "unbound"
        ):
            raise ValueError(
                "unbound optimized execution does not support external composition; "
                "use make_predictor to bind and run it"
            )
        execution._validate_current_state()
        canonical = execution._canonical_model
        if id(canonical) not in registered:
            raise ValueError(
                "prepared execution must be associated with a model registered on "
                "the caller-owned calculation"
            )
        _validate_request_report(
            None,
            execution.spec,
            execution._report,
            require_compilation=True,
        )
    return prepared


def _state_names_and_values(
    module: nn.Module,
) -> tuple[tuple[str, ...], tuple[torch.Tensor, ...], dict[int, int]]:
    """Return registered state names, identity-deduplicated tensors, and indices.

    Parameters
    ----------
    module : torch.nn.Module
        Module whose parameters and buffers are lifted into a graph.

    Returns
    -------
    names : tuple of str
        First registered name for each state tensor identity.
    values : tuple of torch.Tensor
        Live tensors in the same order as ``names``.
    indices : dict of int to int
        Map from each tensor identity to its deduplicated state index.

    Notes
    -----
    Aliased parameters and buffers share one returned tensor index, while all
    registrations remain available to the caller for alias rediscovery.
    """
    names: list[str] = []
    values: list[torch.Tensor] = []
    indices: dict[int, int] = {}
    for name, tensor in list(module.named_parameters(remove_duplicate=False)) + list(
        module.named_buffers(remove_duplicate=False)
    ):
        index = indices.get(id(tensor))
        if index is None:
            index = len(values)
            indices[id(tensor)] = index
            names.append(name)
            values.append(tensor)
    return tuple(names), tuple(values), indices


def _capture_prepared_parameter_sources(
    calculation: nn.Module, state_indices: dict[int, int], frozen_modules: frozenset[int]
) -> tuple[frozenset[int], tuple[tuple[torch.Tensor, int, int], ...]]:
    """Keep one replay check per registered parameter backing prepared state.

    An adapter opts in through ``_prepared_parameter_sources()``, which first
    checks its bindings against the state it prepared. The existing replay
    signature guards registration identity. The checks here cover values and
    storage pointers. Private optimized owners are already validated at setup.
    """
    managed_modules = set(frozen_modules)
    parameters: dict[int, tuple[torch.Tensor, int, int]] = {}
    for module in calculation.modules():
        if id(module) in frozen_modules:
            continue
        sources = getattr(module, "_prepared_parameter_sources", None)
        if not callable(sources):
            continue
        tensors = tuple(sources())
        if not all(id(tensor) in state_indices for tensor in tensors):
            continue
        managed_modules.add(id(module))
        for tensor in tensors:
            identity = id(tensor)
            if identity not in parameters:
                parameters[identity] = tensor, tensor._version, tensor.data_ptr()
    return frozenset(managed_modules), tuple(parameters.values())


def _check_prepared_parameter_sources(
    parameters: tuple[tuple[torch.Tensor, int, int], ...],
) -> None:
    """Reject stale prepared state before replaying a managed graph."""
    for tensor, version, pointer in parameters:
        if tensor._version != version or tensor.data_ptr() != pointer:
            raise RuntimeError(
                "packed parameters changed after preparation; rebuild the prepared model "
                "and compiled calculation"
            )


def _replay_state_signature(
    module: nn.Module, frozen_modules: frozenset[int]
) -> tuple[Any, ...] | None:
    """Observe caller-owned state without entering fixed optimized owners.

    Container modes, direct registered state and child registration identities
    remain live contracts, including for mixed calculations. Private optimized
    descendants are intentionally opaque during replay; full diagnostic and
    variant-setup audits still use the ordinary complete signature.
    """
    if id(module) in frozen_modules:
        return (id(module),)
    # Arbitrary caller-owned enumeration overrides retain their original full
    # metadata contract. This rare fallback does not invoke family plan/version
    # audits. Overrides inside fixed private owners are intentionally ignored.
    if any(
        getattr(getattr(module, name), "__func__", None) is not getattr(nn.Module, name)
        for name in ("named_modules", "named_parameters", "named_buffers")
    ):
        return None
    children = []
    for name, child in module._modules.items():
        if child is not None:
            signature = _replay_state_signature(child, frozen_modules)
            if signature is None:
                return None
            children.append((name, signature))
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
            (value.untyped_storage().nbytes(), value.storage_offset())
            if value.layout == torch.strided
            else None,
            value.requires_grad,
        )
        for kind, values in (
            ("parameter", module.named_parameters(recurse=False, remove_duplicate=False)),
            ("buffer", module.named_buffers(recurse=False, remove_duplicate=False)),
        )
        for name, value in values
    )
    return id(module), module.training, state, tuple(children)


def _registered_state_identity(module: nn.Module) -> tuple[tuple[str, str, int], ...]:
    """Record every parameter and buffer registration without deduplicating aliases."""
    return tuple(
        (kind, name, id(tensor))
        for kind, values in (
            ("parameter", module.named_parameters(remove_duplicate=False)),
            ("buffer", module.named_buffers(remove_duplicate=False)),
        )
        for name, tensor in values
    )


def _storage_identity(tensor: torch.Tensor) -> tuple[Any, ...] | None:
    """Identify a storage allocation without conflating independent empty tensors."""
    try:
        storage = tensor.untyped_storage()
        use_storage_handle = storage.nbytes() == 0 or tensor.device.type == "meta"
        return (
            tensor.device,
            use_storage_handle,
            storage._cdata if use_storage_handle else storage.data_ptr(),
        )
    except RuntimeError:
        return None


def _same_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Report whether two tensors share storage on the same device."""
    identity = _storage_identity(left)
    return identity is not None and identity == _storage_identity(right)


def _validate_input_aliases(
    batch: Mapping[str, torch.Tensor],
    state_owners: tuple[nn.Module, ...] = (),
    *,
    state_storage: frozenset[tuple[Any, ...] | None] | None = None,
) -> None:
    """Reject distinct inputs sharing storage and inputs aliasing registered state."""
    if state_storage is None:
        state_storage = frozenset(
            _storage_identity(tensor)
            for owner in state_owners
            for tensor in _state_names_and_values(owner)[1]
        )
    inputs: dict[tuple[Any, ...], str] = {}
    seen: set[int] = set()
    for name, value in sorted(batch.items()):
        if id(value) in seen:
            continue
        storage = _storage_identity(value)
        if storage is not None and storage in state_storage:
            raise ValueError(f"input {name!r} shares storage with registered model state")
        if storage is not None:
            if storage in inputs:
                raise ValueError(
                    f"distinct inputs {inputs[storage]!r} and {name!r} share storage; "
                    "use independent tensors or repeat the same tensor object"
                )
            inputs[storage] = name
        seen.add(id(value))


def _copy_trace_state(roots: tuple[nn.Module, ...], memo: dict[int, Any]) -> None:
    """Seed deepcopy with isolated registered tensors preserving storage and layout.

    Each strided allocation is cloned once. Distinct storage handles retain
    their sizes as views of that backing copy, and tensors retain their dtype,
    shape, strides, offset, and gradient requirement. Memoizing tensor objects
    preserves tied registrations and keeps prepared call targets and bound
    operations attached to the same copied state.
    """
    tensors: dict[int, torch.Tensor] = {}
    for root in roots:
        for tensor in _state_names_and_values(root)[1]:
            if id(tensor) not in memo and tensor.layout == torch.strided:
                tensors[id(tensor)] = tensor
    sources: dict[tuple[Any, ...] | None, Any] = {}
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        key = _storage_identity(tensor)
        if key not in sources or storage.nbytes() > sources[key].nbytes():
            sources[key] = storage
    storages = {key: storage.clone() for key, storage in sources.items()}
    handles: dict[int, Any] = {}
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        key = _storage_identity(tensor)
        if storage._cdata not in handles:
            backing = storages[key]
            handles[storage._cdata] = (
                backing if storage._cdata == sources[key]._cdata else backing[: storage.nbytes()]
            )
        value = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            handles[storage._cdata], tensor.storage_offset(), tensor.shape, tensor.stride()
        )
        if tensor.is_conj():
            value = value.conj()
        if tensor.is_neg():
            value = torch._neg_view(value)
        if isinstance(tensor, nn.Parameter):
            value = nn.Parameter(value, requires_grad=tensor.requires_grad)
        else:
            value.requires_grad_(tensor.requires_grad)
        memo[id(tensor)] = value


def _check_unregistered_tensor_aliases(calculation: nn.Module) -> None:
    """Reject trainable unregistered tensors and cached aliases of registered state.

    Parameters
    ----------
    calculation : torch.nn.Module
        Complete module tree whose attributes will be inspected.

    Raises
    ------
    ValueError
        If a trainable tensor is unregistered or an attribute caches a view or
        detached alias of registered state.

    Notes
    -----
    The scan visits ordinary attributes and supported mapping/sequence
    containers. It ignores PyTorch registration and hook bookkeeping.
    """
    _, registered, registered_ids = _state_names_and_values(calculation)
    known_ids = set(registered_ids)
    seen: set[int] = set()
    ignored = {
        "_parameters",
        "_buffers",
        "_modules",
        "_non_persistent_buffers_set",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_compiled_call_impl",
        "training",
    }

    def visit(value: Any) -> None:
        """Validate one tensor leaf and recurse through supported containers."""
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, torch.Tensor):
            if identity in known_ids:
                return
            if value.requires_grad:
                raise ValueError(
                    "calculation contains trainable tensor state that is not registered "
                    "on the calculation module"
                )
            if any(_same_storage(value, tensor) for tensor in registered):
                raise ValueError(
                    "calculation caches a view or detached alias of registered state; "
                    "recompute it inside forward"
                )
            return
        if isinstance(value, Mapping):
            for nested in value.values():
                visit(nested)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for nested in value:
                visit(nested)

    for _, module in calculation.named_modules(remove_duplicate=False):
        for name, value in vars(module).items():
            if name not in ignored:
                visit(value)


def _lift_state(graph: GraphModule, trace_module: nn.Module) -> tuple[GraphModule, tuple[int, ...]]:
    """Lift live state while retaining independently prepared specialized packs.

    Parameters
    ----------
    graph : torch.fx.GraphModule
        Symbolic graph traced from the private module copy.
    trace_module : torch.nn.Module
        Copy whose registered tensors supplied FX ``get_attr`` nodes.

    Returns
    -------
    graph : torch.fx.GraphModule
        Graph with state reads replaced by live-state placeholders.
    state_indices : tuple of int
        Identity-deduplicated state indices consumed by the rewritten graph.

    Raises
    ------
    ValueError
        If the graph captures a view, detached alias, or unregistered trainable
        tensor rather than reading registered state directly.

    Notes
    -----
    Optimized specialized owners may prepare pointer-bound device plans on the
    private trace copy. Their source weights, packs, guards and schedules must
    stay together: substituting original tensors would invalidate the copied
    plan's pointer metadata. Retain those tensors as frozen graph constants.
    Ordinary/canonical/live state is lifted unchanged, and unused attributes
    from lifted state are removed. Mutations of either form remain forbidden
    by the graph write audit; runtime still validates the original execution.
    """
    _, state, state_indices = _state_names_and_values(trace_module)
    specialized_ids = {
        id(tensor)
        for execution in _prepared_executions(trace_module)
        if execution._report.mode == "optimized" and execution.report.state == "specialized"
        for tensor in (
            *execution._call_model.parameters(),
            *execution._call_model.buffers(),
        )
    }
    used: list[int] = []
    placeholder_by_index: dict[int, Node] = {}
    graph_nodes = list(graph.graph.nodes)
    lifted_targets: set[str] = set()
    last_placeholder = next(node for node in graph_nodes if node.op == "placeholder")
    # All input placeholders precede computation; state placeholders are inserted
    # after the final one to retain the traced function's positional signature.
    for node in graph_nodes:
        if node.op != "placeholder":
            break
        last_placeholder = node
    for node in graph_nodes:
        if node.op != "get_attr":
            continue
        value = _attribute(graph, str(node.target))
        index = state_indices.get(id(value))
        if id(value) in specialized_ids:
            if value.requires_grad:
                raise ValueError("optimized specialized compiler state must be frozen")
            continue
        if index is None:
            aliases = (
                [
                    candidate
                    for candidate, tensor in enumerate(state)
                    if _same_storage(value, tensor)
                ]
                if isinstance(value, torch.Tensor)
                else []
            )
            if aliases:
                raise ValueError(
                    "calculation captures a view or detached alias of registered state; "
                    "recompute it inside forward"
                )
            if isinstance(value, torch.Tensor) and value.requires_grad:
                raise ValueError(
                    "calculation captures trainable tensor state that is not registered "
                    "on the calculation module"
                )
            continue
        if index not in placeholder_by_index:
            with graph.graph.inserting_after(last_placeholder):
                placeholder = graph.graph.placeholder(f"live_state_{index}")
            placeholder.meta.update(node.meta)
            placeholder_by_index[index] = placeholder
            used.append(index)
            last_placeholder = placeholder
        lifted_targets.add(str(node.target))
        node.replace_all_uses_with(placeholder_by_index[index])
        graph.graph.erase_node(node)

    live_targets = {str(node.target) for node in graph.graph.nodes if node.op == "get_attr"}
    for target in lifted_targets - live_targets:
        parent: nn.Module = graph
        path = target.split(".")
        for name in path[:-1]:
            parent = getattr(parent, name)
        name = path[-1]
        if name in parent._parameters:
            del parent._parameters[name]
        elif name in parent._buffers:
            del parent._buffers[name]
        elif name in parent._modules:
            del parent._modules[name]
        elif hasattr(parent, name):
            delattr(parent, name)

    state_index_for_inputs = tuple(used)
    graph.graph.lint()
    graph.recompile()
    return graph, state_index_for_inputs


def _has_mutable_state_write(graph: GraphModule) -> bool:
    """Detect FX writes to lifted state or tensor attributes retained as constants.

    Parameters
    ----------
    graph : torch.fx.GraphModule
        Rewritten graph with registered state represented by placeholders.

    Returns
    -------
    bool
        Whether a schema-marked mutable operator writes to a live-state
        placeholder, tensor-valued ``get_attr`` root, or a value whose FX
        metadata aliases one. Input and scratch tensors remain eligible for
        in-place operations.
    """
    state_placeholders = {
        node
        for node in graph.graph.nodes
        if node.op == "placeholder" and str(node.target).startswith("live_state_")
    }
    tensor_attributes = {
        node
        for node in graph.graph.nodes
        if node.op == "get_attr"
        and (
            isinstance(node.meta.get("val"), torch.Tensor)
            or isinstance(_attribute(graph, str(node.target)), torch.Tensor)
        )
    }
    protected_roots = state_placeholders | tensor_attributes
    if not protected_roots:
        return False

    state_values = tuple(
        value
        for node in protected_roots
        for value in (
            node.meta.get("val"),
            _attribute(graph, str(node.target)) if node.op == "get_attr" else None,
        )
        if isinstance(value, torch.Tensor)
    )

    def references_state(value: Any) -> bool:
        """Check nested FX arguments and aliases against protected state roots."""
        if isinstance(value, Node):
            if value in protected_roots:
                return True
            candidate = value.meta.get("val")
            if not isinstance(candidate, torch.Tensor):
                return False
            for state_value in state_values:
                if not isinstance(state_value, torch.Tensor):
                    continue
                try:
                    if torch._C._is_alias_of(candidate, state_value):
                        return True
                except RuntimeError:
                    continue
            return False
        if isinstance(value, Mapping):
            return any(
                references_state(key) or references_state(nested) for key, nested in value.items()
            )
        if isinstance(value, (tuple, list, set, frozenset)):
            return any(references_state(nested) for nested in value)
        return False

    for node in graph.graph.nodes:
        if node.op != "call_function":
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None or not schema.is_mutable:
            continue
        write_arguments = {
            index
            for index, argument in enumerate(schema.arguments)
            if argument.alias_info is not None and argument.alias_info.is_write
        }
        for index in write_arguments:
            argument_name = schema.arguments[index].name
            mutated = node.args[index] if index < len(node.args) else node.kwargs.get(argument_name)
            if references_state(mutated):
                return True
    return False


def _input_shape_symbols(
    keys: tuple[str, ...], fake_values: tuple[torch.Tensor, ...]
) -> dict[Any, tuple[str, str, int]]:
    """Map symbolic input dimensions and strides to observable batch metadata.

    Parameters
    ----------
    keys : tuple of str
        Sorted input names corresponding positionally to ``fake_values``.
    fake_values : tuple of torch.Tensor
        FX fake inputs whose symbolic shape or stride values need bindings.

    Returns
    -------
    dict
        Symbolic expressions mapped to the concrete input name, metadata kind
        (``"shape"`` or ``"stride"``), and axis index.
    """
    symbol_locations: dict[Any, tuple[str, str, int]] = {}
    for name, value in zip(keys, fake_values, strict=True):
        for property_name, dimensions in (("shape", value.shape), ("stride", value.stride())):
            for axis, dimension in enumerate(dimensions):
                expression = getattr(getattr(dimension, "node", None), "expr", None)
                if getattr(expression, "is_Symbol", False):
                    symbol_locations.setdefault(expression, (name, property_name, axis))
    return symbol_locations


def _shape_guards(
    shape_env: ShapeEnv,
    symbol_locations: Mapping[Any, tuple[str, str, int]],
    example_batch: Mapping[str, torch.Tensor],
) -> tuple[_ShapeGuard, ...]:
    """Capture evaluable Torch shape guards using input shape or stride bindings.

    Parameters
    ----------
    shape_env : ShapeEnv
        Symbolic environment populated by FX tracing.
    symbol_locations : mapping
        Mapping from each symbolic expression to an input name, ``"shape"`` or
        ``"stride"``, and dimension index.
    example_batch : mapping of str to torch.Tensor
        Example tensors used to evaluate each guard's expected truth value.

    Returns
    -------
    tuple of _ShapeGuard
        Predicates and input-metadata bindings checked on each invocation.

    Raises
    ------
    ValueError
        If a guard depends on a symbol without an observable tensor-metadata
        source or cannot be evaluated.
    """
    result: list[_ShapeGuard] = []
    for guard in shape_env.guards:
        bindings: list[tuple[Any, str, str, int]] = []
        substitutions: dict[Any, int] = {}
        for symbol in guard.expr.free_symbols:
            location = symbol_locations.get(symbol)
            if location is None:
                raise ValueError(
                    "compiled calculation produced a symbolic metadata guard that "
                    "cannot be checked against tensor inputs"
                )
            name, property_name, axis = location
            bindings.append((symbol, name, property_name, axis))
            tensor = example_batch[name]
            metadata = tensor.shape if property_name == "shape" else tensor.stride()
            substitutions[symbol] = int(metadata[axis])
        try:
            expected = bool(guard.expr.subs(substitutions))
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(
                "compiled calculation produced a shape guard that cannot be evaluated"
            ) from error
        result.append(_ShapeGuard(guard.expr, tuple(bindings), expected))
    guards = tuple(result)
    if len(guards) < _MIN_PREPARED_SHAPE_GUARDS:
        return guards
    prepared = _PreparedShapeGuards(guards)
    if prepared._plan is None:
        return guards
    # Without observations shared by different guards there is no work for
    # grouping to remove. This is structural, not a size/cost threshold.
    seen = set()
    for guard in guards:
        observations = {("metadata", name, kind) for _, name, kind, _ in guard.bindings}
        observations.update(("evaluator", kind, name) for kind, name, _ in guard._cache_observers)
        if seen.intersection(observations):
            return prepared
        seen.update(observations)
    return guards


def _shape_guards_match(guards: tuple[_ShapeGuard, ...], batch: Mapping[str, torch.Tensor]) -> bool:
    """Check whether a batch satisfies every symbolic metadata guard.

    Parameters
    ----------
    guards : tuple of _ShapeGuard
        Predicates recorded for one traced variant.
    batch : mapping of str to torch.Tensor
        Candidate inputs supplying the current sizes and strides.

    Returns
    -------
    bool
        Whether every bound predicate retains its traced truth value.
    """
    if type(guards) is _PreparedShapeGuards:
        matched = guards._match(batch)
        if matched is not None:
            return matched
    for guard in guards:
        substitutions = {
            symbol: int(
                batch[name].shape[axis] if property_name == "shape" else batch[name].stride()[axis]
            )
            for symbol, name, property_name, axis in guard.bindings
        }
        try:
            cacheable = (
                guard._cache_expression is not None
                and guard.expression is guard._cache_expression
                and all(
                    getattr(kind, name) is original
                    for kind, name, original in guard._cache_observers
                )
            )
            key = tuple(substitutions.items())
            cached = guard._evaluations[0] if cacheable else None
            if cached is not None and cached[0] == key:
                observed = cached[1]
            else:
                observed = bool(guard.expression.subs(substitutions))
                if cacheable:
                    # One immutable entry bounds memory and publishes the key
                    # and result together. Every binding was reread above.
                    guard._evaluations[0] = (key, observed)
        except (AttributeError, TypeError, ValueError):
            return False
        if observed != guard.expected:
            return False
    return True


def _variant_key(batch: Mapping[str, torch.Tensor]) -> tuple[Any, ...]:
    """Key a compiled variant by tensor structure and layout metadata.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Tensor mapping whose structural variant is selected.

    Returns
    -------
    tuple
        Sorted names, dtypes, devices, layouts, ranks, input gradient requirements,
        structural size/stride facts, strided storage offsets, and same-object
        input equivalence labels in sorted name order.

    Notes
    -----
    Symbolic sizes and strides remain eligible for same-graph replay; singleton
    dimensions, nonpositive strides, and storage offsets distinguish layouts
    that affect tracing or address semantics.
    """
    identities: dict[int, int] = {}
    identity_pattern = tuple(
        identities.setdefault(id(batch[name]), len(identities)) for name in sorted(batch)
    )
    metadata = tuple(
        (
            name,
            tensor.dtype,
            tensor.device,
            tensor.layout,
            tensor.ndim,
            tensor.requires_grad,
            tuple((axis, size) for axis, size in enumerate(tensor.shape) if size <= 1),
            (
                tuple((axis, stride) for axis, stride in enumerate(tensor.stride()) if stride <= 1),
                tensor.storage_offset(),
            )
            if tensor.layout == torch.strided
            else None,
        )
        for name, tensor in sorted(batch.items())
    )
    return metadata, identity_pattern


def _trace_variant(
    calculation: nn.Module,
    example_batch: Mapping[str, torch.Tensor],
    participants: tuple[tuple[DerivativeSupport, TransformSupport], ...],
    requested_fullgraph: bool,
    managed_modules: frozenset[int],
) -> tuple[Callable[..., Any], tuple[str, ...], tuple[int, ...], bool, tuple[_ShapeGuard, ...]]:
    """Symbolically capture, validate, and compile one tensor-key variant.

    Parameters
    ----------
    calculation : torch.nn.Module
        Complete numerical module to trace and compile.
    example_batch : mapping of str to torch.Tensor
        Tensor example for the requested input-key variant.
    participants : tuple of (DerivativeSupport, TransformSupport)
        Declarations used to validate the route and required graph mode.
    requested_fullgraph : bool
        Whether the caller additionally requires a single compiled graph.
    managed_modules : frozenset of int
        Module identities whose prepared state is checked outside FX.

    Returns
    -------
    runner : callable
        Backend callable accepting input tensors followed by live state tensors.
    keys : tuple of str
        Input names in the positional order used by the runner.
    state_inputs : tuple of int
        Identity-deduplicated current model-state indices consumed by the graph.
    derivative_route : bool
        Whether tracing entered an energy-derived output route.
    shape_guards : tuple of _ShapeGuard
        Observable size/stride predicates required for this variant.

    Raises
    ------
    TypeError
        If the input mapping violates the tensor-only batch contract.
    ValueError
        If state is hidden or mutated, metadata guards cannot be observed, or a
        participating route lacks required support declarations.

    Notes
    -----
    The trace runs on a private module copy and lifts registered state to live
    arguments before backend compilation. Prepared call targets and their
    operation bindings are copied through the same memo, isolating specialized
    snapshots during tracing while keeping bound operations attached to the
    copied target. Live registered state is lifted into inputs. Optimized
    specialized state remains independent frozen graph constants; its owners
    are retained by the variant so opaque pointer-bound allocations stay live.
    New variants trace isolated copies rather than sharing state with an
    already compiled variant or with the original preparation.
    """
    keys = tuple(sorted(example_batch))
    _validate_batch(example_batch)
    if not keys:
        raise ValueError("example_batch must contain at least one tensor")
    immutable_declarations = {
        id(value): value
        for _, module in calculation.named_modules(remove_duplicate=False)
        for value in (
            getattr(module, "spec", None),
            getattr(module, "canonical_derivatives", None),
            getattr(module, "canonical_transforms", None),
        )
        if value is not None
    }
    prepared_executions = _prepared_executions(calculation)
    _validate_prepared_operations(prepared_executions)
    for execution in prepared_executions:
        execution._validate_current_state()
    _copy_trace_state(
        (calculation, *(execution._call_model for execution in prepared_executions)),
        immutable_declarations,
    )
    trace_module = copy.deepcopy(calculation, immutable_declarations)
    validated_trace_modules = frozenset(
        id(clone)
        for identity in managed_modules
        if (clone := immutable_declarations.get(identity)) is not None and id(clone) != identity
    )
    original_trace_state = _registered_state_identity(trace_module)
    original_trace_signature = _state_signature(trace_module)
    trace_executions = _prepared_executions(trace_module)
    trace_execution_signatures = tuple(
        _state_signature(execution._call_model) for execution in trace_executions
    )
    example_values = tuple(example_batch[key] for key in keys)
    shape_env = ShapeEnv(duck_shape=False)
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=shape_env)
    fake_values = tuple(
        fake_mode.from_tensor(
            value,
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC] * value.ndim,
                dynamic_strides=[DimDynamic.DYNAMIC] * value.ndim,
            ),
        )
        for value in example_values
    )
    input_symbols = _input_shape_symbols(keys, fake_values)

    def numerical(*values: torch.Tensor) -> Any:
        """Invoke the trace copy with tensors in sorted input-key order."""
        return trace_module(dict(zip(keys, values, strict=True)))

    with capture_derivative_route() as route, use_validated_trace_modules(validated_trace_modules):
        with torch.enable_grad():
            graph = make_fx(
                numerical,
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
                _error_on_data_dependent_ops=True,
            )(*fake_values)
    if _registered_state_identity(trace_module) != original_trace_state:
        raise ValueError(
            "compiled calculations cannot replace registered parameter or buffer state"
        )
    if _state_signature(trace_module) != original_trace_signature:
        raise ValueError("compiled calculation state, structure or mode changed during tracing")
    current_trace_executions = _prepared_executions(trace_module)
    if tuple(map(id, current_trace_executions)) != tuple(map(id, trace_executions)):
        raise ValueError(
            "compiled calculation changed its prepared execution bindings during tracing"
        )
    for execution, signature in zip(trace_executions, trace_execution_signatures, strict=True):
        if _state_signature(execution._call_model) != signature:
            raise ValueError("prepared execution state, structure or mode changed during tracing")
        execution._validate_current_state()
    shape_guards = _shape_guards(shape_env, input_symbols, example_batch)
    graph, state_inputs = _lift_state(graph, trace_module)
    if _has_mutable_state_write(graph):
        raise ValueError("compiled calculations cannot mutate registered parameter or buffer state")

    derivative_route = route.used
    for derivative_support, transform_support in participants:
        if not transform_support.dynamic_fx or not transform_support.compilation:
            raise ValueError("a participating model route does not support dynamic FX compilation")
        if derivative_route and not derivative_support.input_adjoints:
            raise ValueError("a participating model route does not support input adjoints")
    for execution in prepared_executions:
        _validate_request_report(
            None,
            execution.spec,
            execution._report,
            require_input_adjoints=derivative_route,
            require_compilation=True,
        )
    requires_fullgraph = any(
        transforms.fullgraph_derivatives_required
        if derivative_route
        else transforms.fullgraph_forward_required
        for _, transforms in participants
    ) or any(
        execution.report.transforms.fullgraph_derivatives_required
        if derivative_route
        else execution.report.transforms.fullgraph_forward_required
        for execution in prepared_executions
    )
    for execution in prepared_executions:
        execution._validate_current_state()
    specialized_owners = tuple(
        execution._call_model
        for execution in trace_executions
        if execution._report.mode == "optimized" and execution.report.state == "specialized"
    )
    runner = create_compiled_runner(
        graph,
        fullgraph=requested_fullgraph or requires_fullgraph,
        **({"preserve_setup_rng": True} if specialized_owners else {}),
    )
    if specialized_owners:
        runner = _SpecializedPlanRunner(runner, specialized_owners)
    return runner, keys, state_inputs, derivative_route, shape_guards


def _validate_batch(batch: Mapping[str, torch.Tensor]) -> None:
    """Require nonempty string keys and tensor-only values for compiled calls.

    Parameters
    ----------
    batch : mapping of str to torch.Tensor
        Candidate complete-calculation inputs.

    Raises
    ------
    TypeError
        If a key is not a nonempty string or a value is not a tensor.
    """
    if any(not isinstance(key, str) or not key for key in batch):
        raise TypeError("calculation input keys must be nonempty strings")
    if any(not isinstance(value, torch.Tensor) for value in batch.values()):
        raise TypeError("calculation inputs must be tensors")


def compile_calculation(
    calculation: nn.Module,
    example_batch: Mapping[str, torch.Tensor],
    *,
    fullgraph: bool = False,
) -> Callable[[Mapping[str, torch.Tensor]], Any]:
    """Compile a complete caller-owned calculation with live registered state.

    Parameters
    ----------
    calculation : torch.nn.Module
        Module whose ``forward`` maps the complete tensor batch to numerical
        outputs. All trainable and mutable numerical state must be registered.
    example_batch : mapping of str to torch.Tensor
        Initial tensor inputs used for symbolic FX tracing. Its keys define the
        first optional-input variant.
    fullgraph : bool, default False
        Require one compiled graph. Participating model declarations or selected
        prepared-execution reports may require this for the active forward or
        derivative route regardless of this argument.

    Returns
    -------
    Callable[[Mapping[str, torch.Tensor]], Any]
        A checked callable that reuses symbolic variants and reads current live
        module state on each invocation.

    Raises
    ------
    TypeError
        If ``calculation`` is not a module, batch keys/values are unsupported,
        or ``fullgraph`` is not boolean.
    ValueError
        If trainable state is unregistered, an attribute caches a view or
        detached alias of registered state, the calculation mutates registered
        state, distinct inputs share storage, an input shares storage with
        registered model state, a participating route does not support canonical
        forward execution, or a participating route does not declare dynamic
        compilation support. Distinct registered names may refer to the same
        tensor. These tied aliases are supported.
    RuntimeError
        If a later invocation observes module structure, mode, registered-state
        identity, or tensor-metadata changes. Unlike ``make_predictor``, this
        callable does not rebuild itself after a compatible state-tensor
        replacement. Build a new one.

    Notes
    -----
    Input variant selection checks same-object relationships and shape and stride
    predicates observed during symbolic tracing. Structural variants build separate
    graphs; matching variants reuse their graph with current registered parameters and buffers.
    In-place numeric state updates remain live for ordinary state. Adapters
    with prepared weights can require their source parameters to stay fixed.
    The complete calculation, including geometry construction, model execution,
    external terms, and requested derivatives, belongs inside ``forward``.
    Inputs are tensor-only; normalize Python batch sizing at the caller boundary.

    Examples
    --------
    Define a complete numerical calculation as a module, then call the returned
    runner with a compatible tensor mapping:

    >>> import torch
    >>> from torch import nn
    >>> from nvalchemi_models.compilation import compile_calculation
    >>> class TotalEnergy(nn.Module):
    ...     def forward(self, batch):
    ...         return {"energy": batch["positions"].square().sum().reshape(1, 1)}
    >>> runner = compile_calculation(
    ...     TotalEnergy(), {"positions": torch.zeros((2, 3))}
    ... )
    >>> runner({"positions": torch.ones((2, 3))})["energy"]
    tensor([[6.]])

    """
    if not isinstance(calculation, nn.Module):
        raise TypeError("calculation must be a torch.nn.Module")
    if not isinstance(example_batch, Mapping):
        raise TypeError("example_batch must be a tensor mapping")
    _validate_batch(example_batch)
    if not isinstance(fullgraph, bool):
        raise TypeError("fullgraph must be boolean")
    _check_unregistered_tensor_aliases(calculation)
    participants = _participants(calculation)
    if any(not derivatives.forward for derivatives, _ in participants):
        raise ValueError("a participating model route does not support canonical forward execution")
    prepared_executions = _validate_prepared_associations(calculation)
    state_owners = (calculation, *(execution._call_model for execution in prepared_executions))
    _validate_input_aliases(example_batch, state_owners)
    specialized_signatures = tuple(
        (execution, _state_signature(execution._call_model))
        for execution in prepared_executions
        if execution.report.state == "specialized"
    )
    expected_signature = _state_signature(calculation)
    optimized_executions = tuple(
        execution
        for execution, _ in specialized_signatures
        if execution._report.mode == "optimized"
    )
    frozen_modules = frozenset(
        id(module)
        for execution in optimized_executions
        for module in execution._call_model.modules()
    )
    replay_signature = (
        _replay_state_signature(calculation, frozen_modules) if frozen_modules else None
    )
    _, state_values, state_indices = _state_names_and_values(calculation)
    managed_modules, prepared_sources = _capture_prepared_parameter_sources(
        calculation, state_indices, frozen_modules
    )
    # Frozen owners are sealed at setup, so retain their allocation identities
    # without rereading every private tensor on replay. The remaining raw live
    # tensors retain identity under the replay metadata guard; read their
    # current allocation pointers without applying custom attribute getters.
    alias_values = {
        id(tensor): tensor for owner in state_owners for tensor in _state_names_and_values(owner)[1]
    }
    frozen_tensor_ids = {
        id(tensor)
        for execution in optimized_executions
        for tensor in _state_names_and_values(execution._call_model)[1]
    }
    frozen_storage = frozenset(
        _storage_identity(tensor)
        for identity, tensor in alias_values.items()
        if identity in frozen_tensor_ids
    )
    live_alias_values = tuple(
        tensor for identity, tensor in alias_values.items() if identity not in frozen_tensor_ids
    )
    runners: dict[
        tuple[Any, ...],
        list[tuple[Callable[..., Any], tuple[str, ...], tuple[int, ...], tuple[_ShapeGuard, ...]]],
    ] = {}

    def build(
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[Callable[..., Any], tuple[str, ...], tuple[int, ...], tuple[_ShapeGuard, ...]]:
        """Trace and compile one variant from the supplied tensor batch."""
        optimized = optimized_executions
        if optimized:
            devices = set(_optimized_rng_devices(calculation))
            for execution in optimized:
                devices.update(_optimized_rng_devices(execution._call_model))
            devices.update(value.device.index for value in batch.values() if value.is_cuda)
            # Tracing a new shape variant may clone and prepare device plans.
            # This setup must not consume the caller's numerical RNG stream.
            with _preserve_rng_state(devices=sorted(devices), always_restore=True):
                runner, keys, state_inputs, _, shape_guards = _trace_variant(
                    calculation, batch, participants, fullgraph, managed_modules
                )
        else:
            runner, keys, state_inputs, _, shape_guards = _trace_variant(
                calculation, batch, participants, fullgraph, managed_modules
            )
        _check_prepared_parameter_sources(prepared_sources)
        return runner, keys, state_inputs, shape_guards

    initial_key = _variant_key(example_batch)
    initial_variant = build(example_batch)
    if any(
        _state_signature(execution._call_model) != signature
        for execution, signature in specialized_signatures
    ):
        raise RuntimeError("specialized prepared execution state changed while compiling")
    runners[initial_key] = [initial_variant]

    def validate_state() -> None:
        """Explicitly audit the complete calculation and its prepared owners."""
        if _state_signature(calculation) != expected_signature:
            raise RuntimeError(
                "calculation state, module structure or mode changed; rebuild the compiler"
            )
        _check_prepared_parameter_sources(prepared_sources)
        for execution in prepared_executions:
            execution.validate_state()

    def run(batch: Mapping[str, torch.Tensor]) -> Any:
        """Validate, select or build a matching variant, and replay live state."""
        if not isinstance(batch, Mapping):
            raise TypeError("compiled calculation input must be a tensor mapping")
        _validate_batch(batch)
        current_replay_signature = (
            _replay_state_signature(calculation, frozen_modules) if frozen_modules else None
        )
        metadata_matches = (
            current_replay_signature == replay_signature
            if current_replay_signature is not None and replay_signature is not None
            else _state_signature(calculation) == expected_signature
        )
        if not metadata_matches:
            raise RuntimeError(
                "calculation state, module structure or mode changed; rebuild the compiler"
            )
        _check_prepared_parameter_sources(prepared_sources)
        for execution, signature in specialized_signatures:
            if execution._report.mode == "optimized":
                # Context restrictions remain live even though immutable state
                # audits are confined to setup and explicit diagnostics.
                execution._validate_call_state()
            elif _state_signature(execution._call_model) != signature:
                raise RuntimeError(
                    "specialized prepared execution state changed; rebuild the compiler"
                )
        if current_replay_signature is not None and replay_signature is not None:
            _validate_input_aliases(
                batch,
                state_storage=frozen_storage
                | frozenset(_storage_identity(tensor) for tensor in live_alias_values),
            )
        else:
            # Nonstandard enumeration may have names unrelated to attribute
            # paths; retain its original traversal-based compatibility checks.
            _validate_input_aliases(batch, state_owners)
        key = _variant_key(batch)
        variants = runners.setdefault(key, [])
        variant = next(
            (candidate for candidate in variants if _shape_guards_match(candidate[3], batch)),
            None,
        )
        if variant is None:
            variant = build(batch)
            if not _shape_guards_match(variant[3], batch):
                raise RuntimeError("compiled shape variant does not match its example inputs")
            variants.append(variant)
        runner, keys, state_inputs, _ = variant
        if set(batch) != set(keys):
            raise ValueError("compiled calculation input keys differ from the selected variant")
        values = tuple(batch[name] for name in keys)
        if not state_inputs:
            # Specialized optimized variants retain their private state constants.
            return runner(*values)
        if current_replay_signature is not None and replay_signature is not None:
            # Replay guards preserve identity, so cached raw tensors stay live.
            # Attribute getters may already have transformed them in the graph.
            live_values = tuple(state_values[index] for index in state_inputs)
        else:
            # Custom enumeration names need not be attribute paths.
            _, live_state, _ = _state_names_and_values(calculation)
            live_values = tuple(live_state[index] for index in state_inputs)
        return runner(*values, *live_values)

    run.validate_state = validate_state
    return run
