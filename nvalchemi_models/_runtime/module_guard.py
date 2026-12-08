# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional batched traversal/topology checks; negative checks use Python.

Only weak module references are passed to Torch's existing guard engine. Dict
versions prove unchanged registration traversal, never unchanged tensor state.
Equivalent registry replacements and absent slots are handled by the reference
checker rather than changing its effective-registration semantics.
"""

from __future__ import annotations

from torch import nn

__all__ = ()

_ABSENT = object()
_REGISTRIES = ("_modules", "_parameters", "_buffers")
_FIELDS = (*_REGISTRIES, "training")
_OBSERVERS = (*_FIELDS, "__dict__", "__getattribute__", "__getattr__")


def _class_attribute(kind, name):
    """Inspect class observers without executing a descriptor's __get__."""
    for base in type.__getattribute__(kind, "__mro__"):
        namespace = type.__getattribute__(base, "__dict__")
        if name in namespace:
            return namespace[name]
    return _ABSENT


_MODULE_OBSERVERS = {
    "__dict__": _class_attribute(nn.Module, "__dict__"),
    "__getattribute__": object.__getattribute__,
    "__getattr__": _class_attribute(nn.Module, "__getattr__"),
}


class _NativeModuleGuard:
    def __init__(self, records, traversals):
        from torch._C._dynamo.guards import RootGuardManager
        from torch._dynamo.guards import GuardManagerType

        enum = GuardManagerType.GUARD_MANAGER
        self._refs = tuple(record[0] for record in records)
        self._classes = tuple(
            dict.fromkeys(
                base
                for module_ref in self._refs
                for base in type.__getattribute__(type(module_ref()), "__mro__")
            )
        )
        self._class_root = RootGuardManager()
        # MRO tuples can be replaced by __bases__ assignment. Keep the original
        # tuple alive so an identity guard cannot accept a reused allocation.
        self._mros = tuple(type.__getattribute__(kind, "__mro__") for kind in self._classes)
        # Check raw class namespaces, not getattr(class, name): a later
        # descriptor override must be detected without invoking that observer.
        for index, (kind, mro) in enumerate(zip(self._classes, self._mros, strict=True)):
            source = f"classes[{index}]"
            manager = self._class_root.getitem_manager(
                key=index, source=source, example_value=kind, guard_manager_enum=enum
            )
            manager.type_mro_manager(
                source=f"{source}.__mro__", example_value=mro, guard_manager_enum=enum
            ).add_id_match_guard(id(mro), [], None)
            namespace = type.__getattribute__(kind, "__dict__")
            attributes = manager.type_dict_manager(
                source=f"{source}.__dict__", example_value=dict(namespace), guard_manager_enum=enum
            )
            for name in (*_OBSERVERS, *traversals):
                if name not in namespace:
                    attributes.add_dict_contains_guard(False, name, [], None)
                else:
                    value = namespace[name]
                    attributes.dict_getitem_manager(
                        key=name,
                        source=f"{source}.{name}",
                        example_value=value,
                        guard_manager_enum=enum,
                    ).add_id_match_guard(id(value), [], None)
        self._roots = {}
        for modes in (False, True):
            root = RootGuardManager()
            for index, module_ref in enumerate(self._refs):
                module = module_ref()
                source = f"modules[{index}]"
                manager = root.getitem_manager(
                    key=index, source=source, example_value=module_ref, guard_manager_enum=enum
                ).call_function_no_args_manager(
                    source=f"{source}()", example_value=module, guard_manager_enum=enum
                )
                manager.add_type_match_guard(id(type(module)), [], None)
                attributes = manager.get_generic_dict_manager(
                    source=f"{source}.__dict__", example_value=vars(module), guard_manager_enum=enum
                )
                for name in traversals:
                    attributes.add_dict_contains_guard(False, name, [], None)
                for name in _REGISTRIES:
                    registry = getattr(module, name)
                    child = manager.getattr_manager(
                        attr=name,
                        source=f"{source}.{name}",
                        example_value=registry,
                        guard_manager_enum=enum,
                    )
                    child.add_type_match_guard(id(dict), [], None)
                    child.add_id_match_guard(id(registry), [], None)
                    child.add_dict_version_guard(registry, [], None)
                if modes:
                    manager.getattr_manager(
                        attr="training",
                        source=f"{source}.training",
                        example_value=module.training,
                        guard_manager_enum=enum,
                    ).add_equals_match_guard(module.training, [], None)
            self._roots[modes] = root

    def check(self, *, modes):
        try:
            if not self._class_root.check(self._classes):
                return False
            return self._roots[modes].check(self._refs)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return False


def _build_native_module_guard(records, traversals):
    """Return an accelerator only for ordinary attribute and dict semantics."""
    try:
        for module_ref, *_ in records:
            module = module_ref()
            kind = type(module)
            if (
                module is None
                or type(kind) is not type
                or any(_class_attribute(kind, name) is not _ABSENT for name in _FIELDS)
                or any(
                    _class_attribute(kind, name) is not original
                    for name, original in _MODULE_OBSERVERS.items()
                )
                or any(
                    _class_attribute(kind, name) is not original
                    for name, original in traversals.items()
                )
                or any(name in vars(module) for name in traversals)
                or any(name not in vars(module) for name in _FIELDS)
                or type(module.training) is not bool
                or any(type(getattr(module, name)) is not dict for name in _REGISTRIES)
            ):
                return None
        return _NativeModuleGuard(records, traversals)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return None
