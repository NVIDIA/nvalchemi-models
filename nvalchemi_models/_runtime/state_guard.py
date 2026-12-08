# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Invocation-local checks of prepared state using a cached registration topology.

Only traversal is cached, never validation: current registration edges, module
modes, tensor metadata and versions are reread on every call. This private
helper is for frozen optimized owners, not live canonical execution.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from weakref import ref

import torch
from torch import nn

from nvalchemi_models._runtime.module_guard import _build_native_module_guard
from nvalchemi_models._runtime.tensor_guard import _build_native_tensor_guards

__all__ = ()

_TRAVERSALS = {
    name: getattr(nn.Module, name)
    for name in ("named_modules", "named_parameters", "named_buffers")
}


def _entries(registry: Mapping[str, Any]) -> tuple[tuple[str, int], ...]:
    """Keep effective registration order and aliases, ignoring absent slots."""
    return tuple((name, id(value)) for name, value in registry.items() if value is not None)


def _registry_recipe(registry, expected, dict_version):
    """Cache only a plain dict's traversal identity, not tensor state."""
    if dict_version is None or type(registry) is not dict:
        return None
    try:
        before = dict_version(registry)
        if _entries(registry) == expected and before == dict_version(registry):
            return id(registry), before
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    return None


def _metadata(tensor: torch.Tensor, check_storage: bool) -> tuple[Any, ...]:
    """Read the existing registered-state compatibility fields without values."""
    storage = tensor.untyped_storage() if tensor.layout == torch.strided else None
    return (
        tensor.device,
        tensor.dtype,
        tensor.layout,
        tuple(tensor.shape),
        tuple(tensor.stride()) if tensor.layout == torch.strided else None,
        tensor.requires_grad,
        (storage._cdata, storage.nbytes(), tensor.storage_offset())
        if storage is not None
        else None,
        tensor.data_ptr() if check_storage else None,
    )


def _recursive_metadata(model: nn.Module, check_storage: bool) -> tuple[Any, ...]:
    """Honor nonstandard named traversal overrides on the compatibility path."""
    return (
        tuple(
            (name, id(module), module.training)
            for name, module in model.named_modules(remove_duplicate=False)
        ),
        tuple(
            (kind, name, id(tensor), _metadata(tensor, check_storage))
            for kind, values in (
                ("parameter", model.named_parameters(remove_duplicate=False)),
                ("buffer", model.named_buffers(remove_duplicate=False)),
            )
            for name, tensor in values
        ),
    )


def _recursive_versions(model: nn.Module) -> tuple[Any, ...]:
    """Retain custom named parameter/buffer enumeration semantics."""
    return tuple(
        (kind, name, id(tensor), tensor._version)
        for kind, values in (
            ("parameter", model.named_parameters(remove_duplicate=False)),
            ("buffer", model.named_buffers(remove_duplicate=False)),
        )
        for name, tensor in values
    )


def _recursive_storage(model: nn.Module) -> tuple[Any, ...]:
    """Read only registration identity, module modes and storage pointers."""
    return (
        tuple(
            (name, id(module), module.training)
            for name, module in model.named_modules(remove_duplicate=False)
        ),
        tuple(
            (kind, name, id(tensor), tensor.data_ptr())
            for kind, values in (
                ("parameter", model.named_parameters(remove_duplicate=False)),
                ("buffer", model.named_buffers(remove_duplicate=False)),
            )
            for name, tensor in values
        ),
    )


class _PreparedStateGuard:
    """Snapshot frozen-owner topology once and validate its current state cheaply.

    ``check_storage=True`` additionally retains family pointer checks. Aliases
    are checked through every registration edge, while metadata is checked only
    once per physical module/tensor. Replacing a registry with an equivalent
    mapping is valid; replacing any effective registered object is not.

    Construct a new guard after deepcopy. A guard may be shared by wrappers only
    when they refer to exactly the same owner. It is an eager-only primitive;
    compiler tracing must retain its existing compiler-visible checks.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        check_storage: bool = False,
        check_versions: bool = True,
    ) -> None:
        self._owner = ref(model)
        self._check_storage = check_storage
        self._check_versions = check_versions
        native_guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
        self._dict_version = getattr(native_guards, "dict_version", None)
        # Discover physical children independently of overrides which can omit
        # their entire subtree (including the overriding child itself).
        modules = []
        pending = [model]
        seen = set()
        while pending:
            module = pending.pop()
            if id(module) in seen:
                continue
            seen.add(id(module))
            modules.append(module)
            pending.extend(child for child in module._modules.values() if child is not None)
        self._module_types = tuple((ref(module), type(module)) for module in modules)
        self._types = tuple(dict.fromkeys(type(module) for module in modules))
        # Retain legacy snapshots even on the flat path: a later class/instance
        # traversal override must be evaluated against the original contract.
        self._recursive_signature = _recursive_metadata(model, check_storage)
        self._recursive_version_signature = _recursive_versions(model) if check_versions else None
        self._recursive_storage_signature = (
            (
                self._recursive_signature[0],
                tuple(
                    (kind, name, identity, metadata[-1])
                    for kind, name, identity, metadata in self._recursive_signature[1]
                ),
            )
            if check_storage
            else None
        )
        self._fallback = not self._standard_traversal()
        self._native_tensor_guards = None
        self._native_module_guard = None
        if self._fallback:
            return
        module_records = []
        tensors = {}
        for module in modules:
            module_records.append(
                (
                    ref(module),
                    module.training,
                    _entries(module._modules),
                    _entries(module._parameters),
                    _entries(module._buffers),
                )
            )
            for registry in (module._parameters, module._buffers):
                for tensor in registry.values():
                    if tensor is not None:
                        tensors[id(tensor)] = tensor
        self._modules = tuple(module_records)
        self._registry_recipes = tuple(
            tuple(
                _registry_recipe(registry, expected, self._dict_version)
                for registry, expected in zip(
                    (module._modules, module._parameters, module._buffers),
                    (children, parameters, buffers),
                    strict=True,
                )
            )
            for module_ref, _, children, parameters, buffers in self._modules
            if (module := module_ref()) is not None
        )
        self._tensors = tuple(
            (tensor, _metadata(tensor, check_storage), tensor._version if check_versions else None)
            for tensor in tensors.values()
        )
        module_guard = _build_native_module_guard(self._modules, _TRAVERSALS)
        if (
            module_guard is not None
            and self._standard_traversal()
            and self._topology_matches(model, modes=True)
            and module_guard.check(modes=True)
        ):
            self._native_module_guard = module_guard
        native = _build_native_tensor_guards(
            self._tensors, check_storage=check_storage, check_versions=check_versions
        )
        # Native guards derive some properties from the live tensor objects.
        # Publish only if both implementations agree with this original snapshot;
        # otherwise keep the reference checker, including its stale-state result.
        if (
            native is not None
            and all(
                _metadata(tensor, check_storage) == metadata
                and (not check_versions or tensor._version == version)
                for tensor, metadata, version in self._tensors
            )
            and native.check("all" if check_versions else "metadata")
        ):
            self._native_tensor_guards = native

    def _standard_traversal(self) -> bool:
        """Detect initial or later traversal overrides without invoking them."""
        for module_type in self._types:
            if module_type.__getattribute__ is not nn.Module.__getattribute__:
                return False
            for name, original in _TRAVERSALS.items():
                if getattr(module_type, name) is not original:
                    return False
        for module_ref, module_type in self._module_types:
            module = module_ref()
            if module is None:
                return False
            if type(module) is not module_type:
                return False
            attributes = vars(module)
            if any(name in attributes for name in _TRAVERSALS):
                return False
        return True

    def _topology_matches(self, model: nn.Module, *, modes: bool) -> bool:
        if model is not self._owner():
            return False
        for (module_ref, training, children, parameters, buffers), recipes in zip(
            self._modules, self._registry_recipes, strict=True
        ):
            module = module_ref()
            if module is None:
                return False
            if (
                (modes and module.training != training)
                or not self._registry_matches(module._modules, children, recipes[0])
                or not self._registry_matches(module._parameters, parameters, recipes[1])
                or not self._registry_matches(module._buffers, buffers, recipes[2])
            ):
                return False
        return True

    def _registry_matches(self, registry, expected, recipe):
        if recipe is not None and type(registry) is dict and id(registry) == recipe[0]:
            try:
                if self._dict_version(registry) == recipe[1]:
                    return True
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        return _entries(registry) == expected

    def _flat_topology_matches(self, model: nn.Module, *, modes: bool) -> bool | None:
        """Check the flat path, or return None to preserve recursive semantics."""
        if self._native_module_guard is not None and self._native_module_guard.check(modes=modes):
            return True
        if self._fallback or not self._standard_traversal():
            return None
        return self._topology_matches(model, modes=modes)

    def metadata_matches(self, model: nn.Module) -> bool:
        """Check identity, effective structure/order, modes and tensor metadata."""
        if model is not self._owner():
            return False
        topology = self._flat_topology_matches(model, modes=True)
        if topology is None:
            return _recursive_metadata(model, self._check_storage) == self._recursive_signature
        return topology and (
            (
                self._native_tensor_guards is not None
                and self._native_tensor_guards.check("metadata")
            )
            or all(
                _metadata(tensor, self._check_storage) == metadata
                for tensor, metadata, _ in self._tensors
            )
        )

    def versions_match(self, model: nn.Module) -> bool:
        """Recheck current registrations and versions, including after a family hook."""
        if not self._check_versions:
            raise ValueError("versions_match requires check_versions=True")
        if model is not self._owner():
            return False
        topology = self._flat_topology_matches(model, modes=False)
        if topology is None:
            return _recursive_versions(model) == self._recursive_version_signature
        return topology and (
            (
                self._native_tensor_guards is not None
                and self._native_tensor_guards.check("versions")
            )
            or all(tensor._version == version for tensor, _, version in self._tensors)
        )

    def matches(self, model: nn.Module) -> bool:
        """Check metadata and versions without repeating flat topology traversal."""
        if not self._check_versions:
            raise ValueError("matches requires check_versions=True")
        if model is not self._owner():
            return False
        topology = self._flat_topology_matches(model, modes=True)
        if topology is None:
            return (
                _recursive_metadata(model, self._check_storage) == self._recursive_signature
                and _recursive_versions(model) == self._recursive_version_signature
            )
        return topology and (
            (self._native_tensor_guards is not None and self._native_tensor_guards.check("all"))
            or all(
                _metadata(tensor, self._check_storage) == metadata and tensor._version == version
                for tensor, metadata, version in self._tensors
            )
        )

    def storage_matches(self, model: nn.Module) -> bool:
        """Check current ownership/topology and pointers, not tensor metadata/versions.

        This complements the generic metadata and post-hook version checks in
        an optimized owner's extra-state hook; it is not a full state guard.
        Requires a ``check_storage=True`` snapshot, otherwise raises ValueError.
        """
        if not self._check_storage:
            raise ValueError("storage_matches requires check_storage=True")
        if model is not self._owner():
            return False
        topology = self._flat_topology_matches(model, modes=True)
        if topology is None:
            return _recursive_storage(model) == self._recursive_storage_signature
        return topology and (
            (self._native_tensor_guards is not None and self._native_tensor_guards.check("storage"))
            or all(tensor.data_ptr() == metadata[-1] for tensor, metadata, _ in self._tensors)
        )
