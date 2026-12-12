# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Flat plan-identity recipe; the supplied walker remains the authority."""

from __future__ import annotations

import abc
import inspect
from collections.abc import Mapping
from dataclasses import Field, fields, is_dataclass
from types import GetSetDescriptorType, MemberDescriptorType, SimpleNamespace

import torch
from torch import nn

_ATOMS = frozenset(
    (
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        bytearray,
        range,
        slice,
        set,
        frozenset,
        type,
        type(Ellipsis),
        type(NotImplemented),
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
    )
)
_KEYS = frozenset((type(None), bool, int, float, complex, str, bytes))


def _same_edge(current, previous):
    return current is previous or (
        type(current) is type(previous) and type(current) in _ATOMS and type(current) is not type
    )


def _same_items(current, previous, *, scalar_changes=False):
    if type(current) is not dict or len(current) != len(previous):
        return False
    return all(
        key is old_key and (_same_edge(value, old_value) if scalar_changes else value is old_value)
        for (key, value), (old_key, old_value) in zip(current.items(), previous)
    )


class PlanIdentityGuard:
    """Return the original ordered snapshot only when the original walker agrees.

    Construction records structural edges once. Unchanged ordinary graphs use
    flat checks without path formatting or recursive object classification.
    Any discrepancy or unsupported object uses the exact original walker and
    snapshot comparison; accepted fallback results never refresh the recipe.
    Rebuild explicitly for a deep-copied owner, alongside its other guards.
    """

    def __init__(self, root, walker=None):
        if walker is None:
            from nvalchemi_models.models.uma._backends.fastf32.ownership import plan_objects

            walker = plan_objects
        self.snapshot = tuple(walker(root))
        self._root, self._walker = root, walker
        self._abc_token = abc.get_cache_token()
        self._nodes, self._classes, self._schemas = [], {}, {}
        self._mapping_types, self._terminal_accessors = {}, {}
        unsupported, seen = set(), set()

        def visit(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            cls = type(value)
            self._mapping_types.setdefault(cls, issubclass(cls, Mapping))
            if inspect.getattr_static(value, "__class__", None) is not object.__dict__["__class__"]:
                unsupported.add(cls)
                return
            if (
                cls not in _ATOMS
                and cls not in (dict, list, tuple, torch.Size)
                and cls.__getattribute__ is not object.__getattribute__
            ):
                unsupported.add(cls)
                return
            if isinstance(value, Mapping) and cls is not dict:
                unsupported.add(cls)
                return
            if isinstance(value, (tuple, list)) and cls not in (tuple, list, torch.Size):
                unsupported.add(cls)
                return
            if cls in _ATOMS:
                return
            if (
                isinstance(value, torch.Tensor)
                or isinstance(value, nn.Module)
                or inspect.isfunction(value)
            ):
                self._nodes.append((value, cls, "terminal", cls.__mro__, None))
                self._terminal_accessors.setdefault(cls, cls.__getattribute__)
                return
            if cls is dict:
                items = tuple(value.items())
                if any(type(key) not in _KEYS for key, _ in items):
                    unsupported.add(cls)
                    return
                self._nodes.append((value, cls, "dict", items, None))
                children = [child for _, child in items]
            elif cls in (list, tuple, torch.Size):
                children = tuple(value)
                self._nodes.append((value, cls, "sequence", children, None))
            elif (
                isinstance(value, Mapping)
                or type(cls) is not type
                or (
                    cls is not SimpleNamespace
                    and (
                        cls.__getattribute__ is not object.__getattribute__
                        or hasattr(cls, "__getattr__")
                    )
                )
            ):
                unsupported.add(cls)
                return
            elif is_dataclass(value):
                schema = value.__dataclass_fields__
                if type(schema) is not dict or any(
                    type(item) is not Field for item in schema.values()
                ):
                    unsupported.add(cls)
                    return
                active_fields = fields(value)
                names = tuple(item.name for item in active_fields)
                if any(type(name) is not str for name in names):
                    unsupported.add(cls)
                    return
                descriptors = [
                    vars(base)[name] for name in names for base in cls.__mro__ if name in vars(base)
                ]
                if any(
                    hasattr(type(item), "__get__") and type(item) is not MemberDescriptorType
                    for item in descriptors
                ):
                    unsupported.add(cls)
                    return
                children = tuple(getattr(value, name) for name in names)
                if id(schema) not in self._schemas:
                    self._schemas[id(schema)] = (
                        value,
                        schema,
                        tuple(schema.items()),
                        tuple((item, item.name) for item in active_fields),
                    )
                self._nodes.append((value, cls, "dataclass", tuple(zip(names, children)), schema))
            elif hasattr(value, "__dict__"):
                items = tuple(vars(value).items())
                descriptor = next(
                    (vars(base)["__dict__"] for base in cls.__mro__ if "__dict__" in vars(base)),
                    None,
                )
                if type(descriptor) not in (GetSetDescriptorType, MemberDescriptorType) or any(
                    type(key) not in _KEYS for key, _ in items
                ):
                    unsupported.add(cls)
                    return
                self._nodes.append((value, cls, "record", items, None))
                children = [child for _, child in items]
            else:
                unsupported.add(cls)
                return
            if cls not in (dict, list, tuple, torch.Size):
                for base in cls.__mro__:
                    self._classes.setdefault(base, (base.__mro__, tuple(vars(base).items())))
            for child in children:
                visit(child)

        visit(root)
        self.fast_supported = not unsupported and abc.get_cache_token() == self._abc_token
        self.fallback_types = tuple(
            sorted(f"{cls.__module__}.{cls.__qualname__}" for cls in unsupported)
        )

    def _matches_recipe(self, root):
        if root is not self._root or not self.fast_supported:
            return False
        token = abc.get_cache_token()
        if token != self._abc_token:
            if any(
                issubclass(cls, Mapping) != previous
                for cls, previous in self._mapping_types.items()
            ):
                return False
            if abc.get_cache_token() != token:
                return False
            self._abc_token = token  # Classification epoch only; never cache state validity.
        if any(
            cls.__getattribute__ is not getter for cls, getter in self._terminal_accessors.items()
        ):
            return False
        for cls, (mro, items) in self._classes.items():
            # Class mutation can change record/dataclass dispatch or accessors.
            current = vars(cls)
            if (
                cls.__mro__ is not mro
                or len(current) != len(items)
                or any(
                    key is not old_key or value is not old_value
                    for (key, value), (old_key, old_value) in zip(current.items(), items)
                )
            ):
                return False
        for owner, schema, items, field_state in self._schemas.values():
            if owner.__dataclass_fields__ is not schema or not _same_items(schema, items):
                return False
            # Public fields() excludes ClassVar/InitVar entries and observes
            # membership changes without depending on Field's private flags.
            active_fields = fields(owner)
            if len(active_fields) != len(field_state) or any(
                current is not item or current.name is not name
                for current, (item, name) in zip(active_fields, field_state)
            ):
                return False
        for value, cls, kind, edges, schema in self._nodes:
            if type(value) is not cls:
                return False
            if kind == "terminal":
                if cls.__mro__ is not edges:
                    return False
                continue
            if kind in ("dict", "record"):
                if not _same_items(
                    value if kind == "dict" else vars(value), edges, scalar_changes=True
                ):
                    return False
            elif kind == "sequence":
                if len(value) != len(edges) or any(
                    not _same_edge(a, b) for a, b in zip(value, edges)
                ):
                    return False
            else:
                if value.__dataclass_fields__ is not schema:
                    return False
                if any(not _same_edge(getattr(value, name), previous) for name, previous in edges):
                    return False
        return abc.get_cache_token() == self._abc_token

    def check(self, root):
        if not self._matches_recipe(root):
            observed = tuple(self._walker(root))
            if len(observed) != len(self.snapshot) or any(
                path != old_path or value is not old_value
                for (path, value), (old_path, old_value) in zip(observed, self.snapshot)
            ):
                raise RuntimeError("UMA optimized prepared plan identity changed; prepare again")
        return self.snapshot
