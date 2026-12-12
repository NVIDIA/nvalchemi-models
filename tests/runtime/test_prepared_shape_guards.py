# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared guard groups share observations, never predicates or input truth."""

import sys
from types import SimpleNamespace

import pytest
import sympy
import torch

import nvalchemi_models.compilation as compilation


def _guard(symbol, name="x", kind="shape", axis=0):
    return compilation._ShapeGuard(
        sympy.Eq(sympy.Mod(symbol, 2), 0), ((symbol, name, kind, axis),), True
    )


def _prepare(guards):
    assert hasattr(compilation, "_PreparedShapeGuards"), "prepared observation sharing is absent"
    guards = tuple(guards)
    guards += tuple(
        compilation._ShapeGuard(sympy.true, (), True) for _ in range(max(0, 16 - len(guards)))
    )
    return compilation._PreparedShapeGuards(guards)


def _trusted(guards):
    prepared = _prepare(guards)
    assert prepared._plan is not None, "test must exercise the prepared path"
    return prepared


def test_shape_env_guards_prepare_the_grouped_path():
    symbol = sympy.Symbol("extent", integer=True)
    env = SimpleNamespace(guards=[SimpleNamespace(expr=sympy.Eq(sympy.Mod(symbol, 2), 0))] * 16)
    guards = compilation._shape_guards(env, {symbol: ("x", "shape", 0)}, {"x": torch.ones(4)})
    assert type(guards) is not tuple, "traced variants must retain their prepared observations"
    assert compilation._shape_guards_match(guards, {"x": torch.ones(6)})
    assert not compilation._shape_guards_match(guards, {"x": torch.ones(5)})


def test_warm_many_guards_share_each_observer_and_stride_read(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted(tuple(_guard(symbol, kind="stride") for _ in range(40)))
    batch = {"x": torch.ones(8, 2)}
    assert compilation._shape_guards_match(guards, batch)
    observers = []
    original = compilation._class_attribute

    def observe(kind, name):
        if kind not in (torch.Tensor, torch._C.TensorBase):
            observers.append((kind, name))
        return original(kind, name)

    monkeypatch.setattr(compilation, "_class_attribute", observe)
    stride_reads = []

    def profile(frame, event, function):
        if event == "c_call" and getattr(function, "__name__", None) == "stride":
            if type(getattr(function, "__self__", None)) is torch.Tensor:
                stride_reads.append(function)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        assert compilation._shape_guards_match(guards, batch)
    finally:
        sys.setprofile(previous)
    assert len(stride_reads) == 1
    planned = guards._plan[1]
    assert len(planned) == len({key for key, _ in planned})
    assert len(planned) < 40 * len(guards[0]._cache_observers)
    assert len(observers) == len(set(observers))


def test_namespace_preflight_does_not_create_per_class_generator_frames():
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)
    namespace_frames = []

    def profile(frame, event, argument):
        if (
            event == "call"
            and frame.f_code.co_filename == compilation.__file__
            and frame.f_code.co_name == "<genexpr>"
            and "namespace" in frame.f_code.co_freevars
            and "absent" in frame.f_code.co_freevars
        ):
            namespace_frames.append(frame.f_code)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        assert guards._match(batch) is True
    finally:
        sys.setprofile(previous)
    assert not namespace_frames


def test_shared_bindings_observe_changed_shapes_and_strides():
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol, kind="stride")))
    for rows, strides, expected in (
        (4, (2, 1), True),
        (6, (2, 1), True),
        (5, (2, 1), False),
        (4, (1, 4), False),
        (8, (2, 1), True),
    ):
        assert (
            compilation._shape_guards_match(guards, {"x": torch.empty_strided((rows, 2), strides)})
            is expected
        )


def test_equal_looking_symbols_keep_distinct_input_bindings():
    left, right = sympy.Dummy("extent", integer=True), sympy.Dummy("extent", integer=True)
    guard = compilation._ShapeGuard(
        sympy.Eq(left, right), ((left, "x", "shape", 0), (right, "y", "shape", 0)), True
    )
    guards = _trusted((guard,))
    assert compilation._shape_guards_match(guards, {"x": torch.ones(4), "y": torch.ones(4)})
    assert not compilation._shape_guards_match(guards, {"x": torch.ones(4), "y": torch.ones(6)})


@pytest.mark.parametrize("field", ("bindings", "expression", "expected"))
def test_warm_record_replacement_does_not_hide_current_truth(field):
    symbol = sympy.Symbol("extent", integer=True)
    guard = _guard(symbol)
    guards = _trusted((guard, _guard(symbol)))
    batch = {"x": torch.ones(4), "y": torch.ones(3)}
    assert compilation._shape_guards_match(guards, batch)
    replacements = {
        "bindings": ((symbol, "y", "shape", 0),),
        "expression": sympy.false,
        "expected": False,
    }
    object.__setattr__(guard, field, replacements[field])
    assert not compilation._shape_guards_match(guards, batch)


def test_subclass_specific_evaluator_override_invalidates_the_union(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)
    calls = []

    def changed(expression, substitutions):
        calls.append(expression)
        return False

    monkeypatch.setattr(sympy.Equality, "subs", changed)
    assert not compilation._shape_guards_match(guards, batch)
    assert len(calls) == 1


@pytest.mark.parametrize("effect", ("metadata", "evaluator"))
def test_custom_middle_predicate_keeps_ordered_mutation_effects(monkeypatch, effect):
    symbol = sympy.Symbol("extent", integer=True)
    batch = {"x": torch.ones(4), "y": torch.ones(4)}
    calls = []

    class Expression:
        def subs(self, substitutions):
            calls.append("custom")
            if effect == "metadata":
                batch["y"] = torch.ones(3)
            else:
                monkeypatch.setattr(sympy.Equality, "subs", lambda *args: False)
            return True

    guards = _prepare(
        (_guard(symbol), compilation._ShapeGuard(Expression(), (), True), _guard(symbol, "y"))
    )
    assert guards._plan is None
    assert not compilation._shape_guards_match(guards, batch)
    assert calls == ["custom"]


@pytest.mark.parametrize("later", ("missing", "invalid_axis"))
def test_early_false_never_observes_later_invalid_metadata(later):
    symbol = sympy.Symbol("extent", integer=True)
    first = compilation._ShapeGuard(sympy.false, (), True)
    second = _guard(
        symbol, "missing" if later == "missing" else "x", axis=9 if later == "invalid_axis" else 0
    )
    guards = _trusted((first, second))
    assert not compilation._shape_guards_match(guards, {"x": torch.ones(4)})
    object.__setattr__(first, "expected", False)
    with pytest.raises(KeyError if later == "missing" else IndexError):
        compilation._shape_guards_match(guards, {"x": torch.ones(4)})


def test_custom_mapping_retains_all_ordered_reads():
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))

    class Observed(dict):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    batch = Observed(x=torch.ones(4))
    assert compilation._shape_guards_match(guards, batch)
    assert compilation._shape_guards_match(guards, batch)
    assert batch.reads == 4


def test_replaced_evaluator_descriptor_has_no_extra_preflight_effects(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guard = _guard(symbol)
    guards = _trusted((guard,))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)
    calls = []

    class Descriptor:
        def __get__(self, instance, owner):
            calls.append(instance is None)
            return lambda *args: False

    monkeypatch.setattr(sympy.Basic, "subs", Descriptor())
    assert not compilation._shape_guards_match(tuple(guards), batch)
    reference = list(calls)
    calls.clear()
    assert not compilation._shape_guards_match(guards, batch)
    assert calls == reference


def test_tensor_metadata_override_uses_reference_reads(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)
    calls = []
    native = torch._C.TensorBase.shape

    def shape(tensor):
        calls.append(tensor)
        return native.__get__(tensor)

    monkeypatch.setattr(torch.Tensor, "shape", property(shape))
    assert compilation._shape_guards_match(guards, batch)
    assert len(calls) == 2


def test_active_torch_function_mode_keeps_reference_observations():
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    calls = []

    class Mode(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            calls.append(function)
            return function(*args, **(kwargs or {}))

    with Mode():
        assert compilation._shape_guards_match(tuple(guards), batch)
    reference = list(calls)
    calls.clear()
    with Mode():
        assert compilation._shape_guards_match(guards, batch)
    assert calls == reference


def test_prepared_false_cache_does_not_turn_evaluation_errors_into_truth(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guard = _guard(symbol)
    object.__setattr__(guard, "expected", False)
    guards = _trusted((guard,))
    batch = {"x": torch.ones(5)}
    assert compilation._shape_guards_match(guards, batch)

    def fail(*args):
        raise ValueError("cannot evaluate")

    monkeypatch.setattr(sympy.Basic, "subs", fail)
    assert not compilation._shape_guards_match(guards, batch)


@pytest.mark.parametrize("pre_dispatch", (False, True))
def test_active_torch_dispatch_mode_uses_whole_reference_path(pre_dispatch):
    from torch._subclasses.schema_check_mode import SchemaCheckMode
    from torch.utils._python_dispatch import TorchDispatchMode

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            return function(*args, **(kwargs or {}))

    if pre_dispatch:
        mode = SchemaCheckMode()
        mode._dispatch_key = torch._C.DispatchKey.PreDispatch
    else:
        mode = Mode()
    with mode:
        assert guards._match(batch) is None, (
            "active metadata modes must disable observation sharing"
        )
        assert compilation._shape_guards_match(guards, batch)


def test_fake_tensor_and_proxy_modes_keep_reference_path():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(batch["x"])
        assert guards._match({"x": fake}) is None
        assert compilation._shape_guards_match(guards, {"x": fake})

    def calculate(value):
        # Ordinary tensors under a proxy mode must also disable sharing.
        assert guards._match(batch) is None
        return value + 1

    graph = make_fx(calculate)(batch["x"])
    torch.testing.assert_close(graph(batch["x"]), torch.full((4,), 2.0))


def test_same_tensor_metadata_replacement_is_observed():
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    value = torch.ones(4)
    batch = {"x": value}
    assert compilation._shape_guards_match(guards, batch)
    value.resize_(5)
    assert not compilation._shape_guards_match(guards, batch)
    value.resize_(6)
    assert compilation._shape_guards_match(guards, batch)


def test_prepared_plan_retains_no_input_tensors():
    import gc
    from weakref import ref

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    value = torch.ones(4)
    observed = ref(value)
    assert compilation._shape_guards_match(guards, {"x": value})
    del value
    gc.collect()
    assert observed() is None


def test_preexisting_tensor_metadata_override_disables_preparation(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guard = _guard(symbol)
    batch = {"x": torch.ones(4)}
    reads = []
    native = torch._C.TensorBase.shape

    def shape(value):
        reads.append(value)
        return native.__get__(value)

    monkeypatch.setattr(torch.Tensor, "shape", property(shape))
    guards = _prepare((guard, guard))
    assert guards._plan is None
    assert not reads
    assert compilation._shape_guards_match(guards, batch)
    assert len(reads) == 2


@pytest.mark.parametrize("owner,attribute", ((sympy.Mod, "subs"), (sympy.Basic, "_eval_subs")))
def test_new_shadow_or_inherited_observer_replacement_falls_back(monkeypatch, owner, attribute):
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)
    monkeypatch.setattr(owner, attribute, lambda *args: False)
    assert guards._match(batch) is None
    reference = compilation._shape_guards_match(tuple(guards), batch)
    assert compilation._shape_guards_match(guards, batch) is reference


def test_observer_mro_replacement_falls_back():
    from sympy.core.relational import Relational

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)

    class ChangedBase(Relational):
        __slots__ = ()

        def subs(self, *args):
            return False

    original_bases = sympy.Equality.__bases__
    try:
        sympy.Equality.__bases__ = (ChangedBase,)
        assert guards._match(batch) is None
        assert not compilation._shape_guards_match(guards, batch)
    finally:
        sympy.Equality.__bases__ = original_bases


@pytest.mark.parametrize(
    "replacement", (None, lambda: (_ for _ in ()).throw(TypeError("unsupported")))
)
def test_optional_mode_inspection_failure_uses_legacy(monkeypatch, replacement):
    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    monkeypatch.setattr(torch._C, "_len_torch_dispatch_stack", replacement)
    assert guards._match(batch) is None
    assert compilation._shape_guards_match(guards, batch)


@pytest.mark.parametrize("case", ("empty", "single", "disjoint", "unpreparable"))
def test_no_cross_guard_sharing_retains_plain_tuple(case):
    symbol = sympy.Symbol("extent", integer=True)
    expressions = {
        "empty": (),
        "single": (sympy.Eq(sympy.Mod(symbol, 2), 0),),
        "disjoint": (sympy.true, sympy.false),
    }

    class Custom:
        free_symbols = frozenset()

        def subs(self, substitutions):
            return True

    values = (Custom(), Custom()) if case == "unpreparable" else expressions[case]
    env = SimpleNamespace(guards=[SimpleNamespace(expr=value) for value in values])
    batch = {"x": torch.ones(4)}
    guards = compilation._shape_guards(env, {symbol: ("x", "shape", 0)}, batch)
    assert type(guards) is tuple, (
        "groups without available cross-guard sharing need no warm wrapper"
    )
    assert compilation._shape_guards_match(guards, batch)


@pytest.mark.parametrize("count,prepared", ((15, False), (16, True), (17, True)))
def test_factory_host_strategy_cutover_preserves_every_guard(count, prepared):
    symbol = sympy.Symbol("extent", integer=True)
    env = SimpleNamespace(guards=[SimpleNamespace(expr=sympy.Eq(sympy.Mod(symbol, 2), 0))] * count)
    guards = compilation._shape_guards(env, {symbol: ("x", "shape", 0)}, {"x": torch.ones(4)})
    assert (type(guards) is compilation._PreparedShapeGuards) is prepared
    assert len(guards) == count
    assert compilation._shape_guards_match(guards, {"x": torch.ones(6)})
    assert not compilation._shape_guards_match(guards, {"x": torch.ones(5)})
    object.__setattr__(guards[-1], "expected", False)
    assert not compilation._shape_guards_match(guards, {"x": torch.ones(6)})


@pytest.mark.parametrize("replacement", ("hook", "descriptor"))
def test_metaclass_observer_effects_match_ordered_legacy(monkeypatch, replacement):
    from sympy.core.function import FunctionClass

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol, "y")))
    batch = {"x": torch.ones(4), "y": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)
    original_lookup = type.__getattribute__
    original_subs = original_lookup(sympy.Mod, "subs")
    calls = []

    def observe(kind):
        if kind is sympy.Mod:
            calls.append("Mod.subs")
            batch["y"] = torch.ones(3)

    if replacement == "hook":

        def lookup(kind, name):
            if name == "subs":
                observe(kind)
            return original_lookup(kind, name)

        monkeypatch.setattr(FunctionClass, "__getattribute__", lookup)
    else:

        def getter(kind):
            observe(kind)
            return original_subs

        monkeypatch.setattr(FunctionClass, "subs", property(getter), raising=False)
    assert not compilation._shape_guards_match(tuple(guards), batch)
    reference_calls = list(calls)
    assert reference_calls
    calls.clear()
    batch["y"] = torch.ones(4)
    assert not compilation._shape_guards_match(guards, batch)
    assert calls == reference_calls


@pytest.mark.parametrize("replacement", ("getattribute", "getattr", "descriptor"))
def test_preexisting_metaclass_observers_disable_preparation(monkeypatch, replacement):
    from sympy.core.function import FunctionClass

    symbol = sympy.Symbol("extent", integer=True)
    guard = _guard(symbol)
    batch = {"x": torch.ones(4)}
    calls = []
    original_lookup = type.__getattribute__
    original_subs = original_lookup(sympy.Mod, "subs")

    if replacement == "getattribute":

        def lookup(kind, name):
            if kind is sympy.Mod and name == "subs":
                calls.append("lookup")
            return original_lookup(kind, name)

        monkeypatch.setattr(FunctionClass, "__getattribute__", lookup)
    elif replacement == "getattr":

        def absent(kind, name):
            calls.append("absent")
            raise AttributeError(name)

        monkeypatch.setattr(FunctionClass, "__getattr__", absent, raising=False)
    else:

        def getter(kind):
            calls.append("descriptor")
            return original_subs

        monkeypatch.setattr(FunctionClass, "subs", property(getter), raising=False)
    guards = _prepare((guard, guard))
    assert guards._plan is None
    assert not calls, "preparation must not invoke custom metaclass observers"
    assert compilation._shape_guards_match(guards, batch)


def test_later_metaclass_getattr_insertion_uses_whole_fallback(monkeypatch):
    from sympy.core.function import FunctionClass

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)

    def absent(kind, name):
        raise AttributeError(name)

    monkeypatch.setattr(FunctionClass, "__getattr__", absent, raising=False)
    assert guards._match(batch) is None
    assert compilation._shape_guards_match(guards, batch)


def test_metaclass_mro_change_uses_whole_fallback():
    from sympy.core.function import FunctionClass

    symbol = sympy.Symbol("extent", integer=True)
    guards = _trusted((_guard(symbol), _guard(symbol)))
    batch = {"x": torch.ones(4)}
    assert compilation._shape_guards_match(guards, batch)

    class ChangedMetaBase(type):
        __slots__ = ()

    original_bases = FunctionClass.__bases__
    try:
        FunctionClass.__bases__ = (ChangedMetaBase,)
        assert guards._match(batch) is None
        assert compilation._shape_guards_match(guards, batch)
    finally:
        FunctionClass.__bases__ = original_bases
