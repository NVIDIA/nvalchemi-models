# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse pure shape arithmetic, never reuse observations of current inputs."""

import pytest
import sympy
import torch

from nvalchemi_models.compilation import _shape_guards_match, _ShapeGuard


def _case(*, property_name="shape", expected=True):
    symbol = sympy.Symbol("extent", integer=True)
    expression = sympy.Eq(sympy.Mod(symbol, 2), 0)
    guard = _ShapeGuard(expression, ((symbol, "x", property_name, 0),), expected)
    return guard


def _batch(rows):
    return {"x": torch.ones(rows, 2)}


def test_same_extents_reuse_only_symbolic_evaluation():
    guard = _case()
    entries = []
    for value in (1, 2, 3):
        batch = _batch(4)
        batch["x"].fill_(value)
        assert _shape_guards_match((guard,), batch)
        entries.append(guard._evaluations[0])
    assert entries[0] is not None
    assert all(entry is entries[0] for entry in entries)


def test_changed_extents_and_cached_false_are_checked():
    guard = _case()
    entries = []
    for rows, expected in ((4, True), (6, True), (5, False), (5, False)):
        assert _shape_guards_match((guard,), _batch(rows)) is expected
        entries.append(guard._evaluations[0])
    assert entries[0] is not entries[1]
    assert entries[1] is not entries[2]
    assert entries[2] is entries[3]


def test_stride_bindings_are_read_even_when_shapes_match():
    guard = _case(property_name="stride")
    entries = []
    for strides, expected in (((2, 1), True), ((1, 4), False), ((1, 4), False)):
        batch = {"x": torch.empty_strided((4, 2), strides)}
        assert _shape_guards_match((guard,), batch) is expected
        entries.append(guard._evaluations[0])
    assert entries[0] is not entries[1]
    assert entries[1] is entries[2]


def test_cache_hit_does_not_skip_mapping_reads_or_errors():
    guard = _case()

    class Observed(dict):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    batch = Observed(_batch(4))
    assert _shape_guards_match((guard,), batch)
    entry = guard._evaluations[0]
    assert _shape_guards_match((guard,), batch)
    assert batch.reads == 2
    assert guard._evaluations[0] is entry
    del batch["x"]
    with pytest.raises(KeyError):
        _shape_guards_match((guard,), batch)


def test_expected_truth_is_not_cached():
    guard = _case()
    assert _shape_guards_match((guard,), _batch(4))
    entry = guard._evaluations[0]
    object.__setattr__(guard, "expected", False)
    assert not _shape_guards_match((guard,), _batch(4))
    assert guard._evaluations[0] is entry


def test_one_recent_binding_set_bounds_memory():
    guard = _case()
    entries = []
    for rows in range(2, 34, 2):
        assert _shape_guards_match((guard,), _batch(rows))
        entries.append(guard._evaluations[0])
    assert len({id(entry) for entry in entries}) == 16
    assert len(vars(guard).get("_evaluations", {})) == 1


def test_custom_mutable_expression_is_not_cached():
    class Expression:
        result = True

        def subs(self, values):
            return self.result

    expression = Expression()
    guard = _ShapeGuard(expression, (), True)
    assert _shape_guards_match((guard,), {})
    expression.result = False
    assert not _shape_guards_match((guard,), {})


def test_custom_sympy_expression_is_not_cached():
    class Expression(sympy.Basic):
        result = True

        def subs(self, values):
            return self.result

    expression = Expression()
    guard = _ShapeGuard(expression, (), True)
    assert _shape_guards_match((guard,), {})
    expression.result = False
    assert not _shape_guards_match((guard,), {})


def test_undefined_sympy_function_retains_uncached_behavior():
    symbol = sympy.Symbol("n", integer=True)
    expression = sympy.Function("external_function")(symbol)
    guard = _ShapeGuard(expression, ((symbol, "x", "shape", 0),), True)
    assert _shape_guards_match((guard,), _batch(4))
    assert guard._cache_expression is None


def test_replaced_expression_cannot_reuse_old_evaluation():
    guard = _case()
    assert _shape_guards_match((guard,), _batch(4))
    object.__setattr__(guard, "expression", sympy.false)
    assert not _shape_guards_match((guard,), _batch(4))


def test_evaluation_error_is_not_a_cached_false(monkeypatch):
    guard = _case(expected=False)
    original = sympy.Basic.subs

    def fail(self, *args, **kwargs):
        raise ValueError("cannot evaluate")

    monkeypatch.setattr(sympy.Basic, "subs", fail)
    assert not _shape_guards_match((guard,), _batch(5))
    monkeypatch.setattr(sympy.Basic, "subs", original)
    assert _shape_guards_match((guard,), _batch(5))


def test_cache_does_not_affect_record_equality_hash_or_repr():
    guard = _case()
    other = _ShapeGuard(guard.expression, guard.bindings, guard.expected)
    before = (hash(guard), repr(guard))
    assert _shape_guards_match((guard,), _batch(4))
    assert guard == other
    assert before == (hash(guard), repr(guard))


def test_later_evaluator_replacement_cannot_reuse_cached_success(monkeypatch):
    symbol = sympy.Symbol("extent", integer=True)
    guard = _ShapeGuard(sympy.Eq(sympy.Mod(symbol, 2), 0), ((symbol, "x", "shape", 0),), True)
    assert _shape_guards_match((guard,), _batch(4))

    def changed(self, *args, **kwargs):
        raise ValueError("replacement evaluator")

    monkeypatch.setattr(sympy.Basic, "subs", changed)
    assert not _shape_guards_match((guard,), _batch(4))


def test_spoofed_library_namespace_is_not_a_known_expression_type():
    class Expression(sympy.Basic):
        __module__ = "torch.utils._sympy.extensions"
        result = True

        def subs(self, values):
            return self.result

    expression = Expression()
    guard = _ShapeGuard(expression, (), True)
    assert _shape_guards_match((guard,), {})
    expression.result = False
    assert not _shape_guards_match((guard,), {})


def test_preexisting_stateful_evaluator_is_not_cached(monkeypatch):
    result = [True]

    def changed(self, *args, **kwargs):
        return result[0]

    monkeypatch.setattr(sympy.Basic, "subs", changed)
    symbol = sympy.Symbol("extent", integer=True)
    guard = _ShapeGuard(sympy.Eq(sympy.Mod(symbol, 2), 0), ((symbol, "x", "shape", 0),), True)
    assert _shape_guards_match((guard,), _batch(4))
    result[0] = False
    assert not _shape_guards_match((guard,), _batch(4))
