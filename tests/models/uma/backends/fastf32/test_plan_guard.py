# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU differential checks against the production plan_objects walker."""

import abc
import copy
import subprocess
import sys
import unittest
from dataclasses import field, fields, make_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import torch

from nvalchemi_models.models.uma._backends.fastf32 import ownership, plan_guard


def graph():
    Record = make_dataclass("Record", [("tensor", object), ("count", int, field(default=0))])
    tensor = torch.zeros(3)
    record = Record(tensor)
    root = SimpleNamespace(record=record, routes=[record, {"tensor": tensor}], counter=0)
    root.cycle = root
    return root


class PlanIdentityChecks(unittest.TestCase):
    prototype = plan_guard
    Guard = plan_guard.PlanIdentityGuard
    reference = ownership

    def compare_mutation(self, mutate, *, expected=None):
        root = graph()
        guard = self.Guard(root, self.reference.plan_objects)
        snapshot = tuple(self.reference.plan_objects(root))
        mutate(root)
        try:
            observed = tuple(self.reference.plan_objects(root))
            accepted = len(observed) == len(snapshot) and all(
                path == old_path and value is old_value
                for (path, value), (old_path, old_value) in zip(observed, snapshot)
            )
        except (TypeError, AttributeError):
            accepted = False
        try:
            result = guard.check(root)
            actual = True
            self.assertIs(result, guard.snapshot)
        except (RuntimeError, TypeError, AttributeError):
            actual = False
        self.assertEqual(actual, accepted)
        if expected is not None:
            self.assertEqual(accepted, expected)

    def test_unchanged_uses_recipe_and_returns_original_snapshot(self):
        root = graph()
        calls = []

        def walker(value):
            calls.append(value)
            return self.reference.plan_objects(value)

        guard = self.Guard(root, walker)
        self.assertTrue(guard.fast_supported, guard.fallback_types)
        for _ in range(3):
            self.assertIs(guard.check(root), guard.snapshot)
        self.assertEqual(len(calls), 1)
        root.counter += 1
        root.record.count += 1
        guard.check(root)
        self.assertEqual(len(calls), 1)

    def test_mutations_match_reference(self):
        cases = {
            "counter": (lambda r: setattr(r, "counter", 99), True),
            "scalar_type": (lambda r: setattr(r, "counter", "running"), True),
            "new_scalar": (lambda r: setattr(r, "new_count", 1), True),
            "record_replacement": (lambda r: setattr(r, "record", copy.copy(r.record)), False),
            "tensor_replacement": (lambda r: setattr(r.record, "tensor", torch.ones(3)), False),
            "container_replacement": (lambda r: setattr(r, "routes", list(r.routes)), True),
            "append_scalar": (lambda r: r.routes.append(5), True),
            "append_tensor": (lambda r: r.routes.append(torch.ones(3)), False),
            "append_record": (lambda r: r.routes.append(SimpleNamespace()), False),
            "new_tensor": (lambda r: setattr(r, "extra", torch.ones(3)), False),
            "existing_alias": (lambda r: setattr(r, "alias", r.record.tensor), True),
            "cycle_removed": (lambda r: setattr(r, "cycle", None), True),
            "cycle_replaced": (lambda r: setattr(r, "cycle", SimpleNamespace()), False),
            "class_change": (
                lambda r: setattr(
                    r.record,
                    "__class__",
                    make_dataclass("Other", [("tensor", object), ("count", int)]),
                ),
                True,
            ),
        }
        for name, (mutation, expected) in cases.items():
            with self.subTest(name=name):
                self.compare_mutation(mutation, expected=expected)

    def test_mapping_order_keys_and_list_alias_topology(self):
        for mutation in (
            lambda r: setattr(r, "record", {"a": r.record.tensor}),
            lambda r: r.routes.insert(0, torch.ones(1)),
            lambda r: r.routes.reverse(),
            lambda r: r.routes.append(r.routes),
        ):
            self.compare_mutation(mutation)
        tensor = torch.zeros(1)
        root = {1: tensor}
        guard = self.Guard(root, self.reference.plan_objects)
        root.clear()
        root[True] = tensor
        with self.assertRaises(RuntimeError):
            guard.check(root)  # Equal Python keys have different walker paths.
        root = {"a": torch.zeros(1), "b": torch.zeros(1)}
        guard = self.Guard(root, self.reference.plan_objects)
        root["a"] = root.pop("a")
        with self.assertRaises(RuntimeError):
            guard.check(root)

    def test_dataclass_schema_in_place_mutations(self):
        def add_field(root, value):
            new = copy.copy(fields(root.record)[0])
            new.name = "added"
            type(root.record).__dataclass_fields__["added"] = new
            root.record.added = value

        def hide_field(root):
            record = make_dataclass("ClassOnly", [("tensor", ClassVar[object])])
            type(root.record).__dataclass_fields__["tensor"] = record.__dataclass_fields__["tensor"]

        cases = (
            (lambda r: type(r.record).__dataclass_fields__.clear(), False),
            (hide_field, False),
            (lambda r: add_field(r, 8), True),
            (lambda r: add_field(r, torch.zeros(1)), False),
            (
                lambda r: type(r.record).__dataclass_fields__.__setitem__(
                    "renamed_key", type(r.record).__dataclass_fields__.pop("tensor")
                ),
                True,
            ),
        )
        for mutation, expected in cases:
            with self.subTest(mutation=mutation):
                self.compare_mutation(mutation, expected=expected)

        def rename(root):
            root.record.alias = root.record.tensor
            fields(root.record)[0].name = "alias"

        self.compare_mutation(rename, expected=False)

    def test_unusual_objects_fallback_and_closures(self):
        class CustomDict(dict):
            pass

        root = SimpleNamespace(values=CustomDict(a=torch.zeros(1)))
        guard = self.Guard(root, self.reference.plan_objects)
        self.assertFalse(guard.fast_supported)
        self.assertIs(guard.check(root), guard.snapshot)
        root.values["a"] = torch.ones(1)
        with self.assertRaises(RuntimeError):
            guard.check(root)

        def with_closure(root):
            value = root.record.tensor
            root.counter = lambda: value

        self.compare_mutation(with_closure, expected=False)
        self.compare_mutation(lambda r: setattr(r, "counter", lambda: None), expected=True)

    def test_unrelated_abc_registration_restores_recipe_use(self):
        root = graph()
        calls = []

        def walker(value):
            calls.append(value)
            return self.reference.plan_objects(value)

        guard = self.Guard(root, walker)

        class ExampleABC(metaclass=abc.ABCMeta):
            pass

        class Example:
            pass

        ExampleABC.register(Example)
        guard.check(root)
        guard.check(root)
        self.assertEqual(len(calls), 1)
        self.assertEqual(guard._abc_token, abc.get_cache_token())

    def test_deepcopy_requires_rebuilt_snapshot(self):
        root = graph()
        guard = self.Guard(root, self.reference.plan_objects)
        duplicate = copy.deepcopy(root)
        with self.assertRaises(RuntimeError):
            guard.check(duplicate)
        rebuilt = self.Guard(duplicate, self.reference.plan_objects)
        self.assertIs(rebuilt.check(duplicate), rebuilt.snapshot)
        self.assertIs(duplicate.cycle, duplicate)
        duplicate.record.tensor.add_(1)  # Identity guard leaves numeric versions to TensorGuard.
        rebuilt.check(duplicate)

    def test_terminal_module_ancestry_mutation_matches_reference(self):
        class Plain:
            pass

        class Child(torch.nn.Module):
            pass

        child = Child()
        child.register_buffer("value", torch.empty(0))
        root = SimpleNamespace(child=child)
        guard = self.Guard(root, self.reference.plan_objects)
        Child.__bases__ = (Plain,)
        self.assertNotEqual(
            [path for path, _ in self.reference.plan_objects(root)],
            [path for path, _ in guard.snapshot],
        )
        with self.assertRaises(RuntimeError):
            guard.check(root)

    def test_shared_dataclass_schema_checked_once_and_instance_override_observed(self):
        root = graph()
        root.more = [type(root.record)(torch.empty(0)) for _ in range(3)]
        guard = self.Guard(root, self.reference.plan_objects)
        schema = type(root.record).__dataclass_fields__
        original = self.prototype._same_items
        calls = []

        def counted(current, previous, **kwargs):
            if current is schema:
                calls.append(current)
            return original(current, previous, **kwargs)

        self.prototype._same_items = counted
        try:
            guard.check(root)
        finally:
            self.prototype._same_items = original
        self.assertEqual(len(calls), 1)
        self.compare_mutation(
            lambda r: setattr(
                r.record, "__dataclass_fields__", dict(type(r.record).__dataclass_fields__)
            ),
            expected=True,
        )
        self.compare_mutation(
            lambda r: setattr(r.record, "__dataclass_fields__", {}), expected=False
        )

    def test_relevant_mapping_registration_keeps_original_walker_fallback(self):
        from collections.abc import Mapping

        class Child(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.contents = {}

            def items(self):
                return self.contents.items()

        root = SimpleNamespace(child=Child())
        guard = self.Guard(root, self.reference.plan_objects)
        captured = guard._abc_token
        Mapping.register(Child)
        guard.check(root)  # Newly mapped empty child emits nothing, as before.
        self.assertEqual(guard._abc_token, captured)
        self.assertFalse(guard._matches_recipe(root))
        root.child.contents["new"] = torch.empty(0)
        with self.assertRaises(RuntimeError):
            guard.check(root)

    def test_scalar_type_change_and_new_mapping_registration(self):
        # Registering a builtin must not contaminate this test process.
        code = f"""import importlib.util
from types import SimpleNamespace
from collections.abc import Mapping
spec=importlib.util.spec_from_file_location("checks", {str(Path(__file__).resolve())!r})
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
module.PlanIdentityChecks.setUpClass()
checks=module.PlanIdentityChecks
root=SimpleNamespace(counter=1)
guard=checks.Guard(root, checks.reference.plan_objects)
Mapping.register(str)
root.counter="changed type"
try: guard.check(root)
except (RuntimeError, AttributeError): pass
else: raise AssertionError("new atom type bypassed original Mapping classification")
"""
        result = subprocess.run(  # noqa: S603 - Fixed test code isolates global ABC registration.
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_custom_class_descriptor_is_always_unsupported(self):
        class Spoof:
            def __init__(self):
                self.changed = False
                self.tensor = torch.empty(0)

            @property
            def __class__(self):
                return dict if self.changed else type(self)

            def items(self):
                return {"tensor": self.tensor}.items()

        root = SimpleNamespace(value=Spoof())
        guard = self.Guard(root, self.reference.plan_objects)
        self.assertFalse(guard.fast_supported)
        root.value.changed = True
        with self.assertRaises(RuntimeError):
            guard.check(root)

    def test_terminal_accessor_replacement_is_not_hidden(self):
        class Child(torch.nn.Module):
            def items(self):
                return {"new": torch.empty(0)}.items()

        root = SimpleNamespace(value=Child())
        guard = self.Guard(root, self.reference.plan_objects)
        original = Child.__getattribute__

        def spoof(self, name):
            return dict if name == "__class__" else original(self, name)

        Child.__getattribute__ = spoof
        with self.assertRaises(RuntimeError):
            guard.check(root)

    def test_unstable_abc_token_is_not_refreshed(self):
        root = graph()
        guard = self.Guard(root, self.reference.plan_objects)
        captured = guard._abc_token
        original = abc.get_cache_token
        tokens = iter((captured + 1, captured + 2))
        abc.get_cache_token = lambda: next(tokens, captured + 2)
        try:
            self.assertFalse(guard._matches_recipe(root))
            self.assertEqual(guard._abc_token, captured)
        finally:
            abc.get_cache_token = original


if __name__ == "__main__":
    unittest.main()
