# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Registered ownership of UMA's existing frozen numerical plan records."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import torch
from torch import nn

from .plan_guard import PlanIdentityGuard


def plan_objects(value, path="runtime", seen=None):
    """Visit tensors and records without following methods or module internals."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield from plan_objects(item, f"{path}.{name}", seen)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from plan_objects(item, f"{path}.{index}", seen)
    elif isinstance(value, nn.Module):
        return
    elif inspect.isfunction(value):
        if value.__closure__:
            raise TypeError("UMA optimized plans must expose tensor state, not closures")
    elif is_dataclass(value) and not isinstance(value, type):
        yield path, value
        for item in fields(value):
            yield from plan_objects(getattr(value, item.name), f"{path}.{item.name}", seen)
    elif hasattr(value, "__dict__") and not isinstance(value, type):
        yield path, value
        for name, item in vars(value).items():
            yield from plan_objects(item, f"{path}.{name}", seen)


class RegisteredPlans(nn.Module):
    """Register the exact tensor objects consumed by frozen UMA plan records."""

    def __init__(self, runtime, *, registered):
        super().__init__()
        known = {id(tensor) for tensor in registered}
        for _, value in plan_objects(runtime):
            if isinstance(value, torch.Tensor) and id(value) not in known:
                self.register_buffer(f"tensor_{len(self._buffers)}", value, persistent=False)
                known.add(id(value))


def _copy_tensor(tensor, memo):
    """Keep plan views attached to the copied registered root/version counter."""
    if id(tensor) in memo:
        return memo[id(tensor)]
    if isinstance(tensor._base, torch.Tensor):
        root = _copy_tensor(tensor._base, memo)
        duplicate = root.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
        memo[id(tensor)] = duplicate
        return duplicate
    return copy.deepcopy(tensor, memo)


class OptimizedOwner(nn.Module):
    """Guard captured model state and rebase plan guards on compiler copies."""

    def _snapshot_state(self):
        from nvalchemi_models._kernels.fastf32.validation import (
            parameter_binding_metadata as _parameter_binding_metadata,
        )

        self._tensor_state = tuple(
            (
                name,
                value,
                value._version,
                value.device,
                value.dtype,
                value.requires_grad,
                _parameter_binding_metadata(value),
            )
            for name, value in (*self.named_parameters(), *self.named_buffers())
        )
        self._module_state = tuple(self.named_modules())
        self._plan_guard = PlanIdentityGuard(self.runtime, plan_objects)
        self._plan_state = self._plan_guard.snapshot

    def _validate_optimized_state(self):
        """Keep standalone validation complete when no shared guard precedes it."""
        if any(module.training for module in self.modules()):
            raise RuntimeError("UMA optimized execution requires evaluation mode")
        if any(parameter.requires_grad for parameter in self.parameters()):
            raise RuntimeError("UMA optimized execution requires frozen parameters")
        if tuple(self.named_modules()) != self._module_state:
            raise RuntimeError("UMA optimized captured module structure changed; prepare again")
        current = dict(self.named_parameters()) | dict(self.named_buffers())
        if current.keys() != {entry[0] for entry in self._tensor_state}:
            raise RuntimeError("UMA optimized captured tensor inventory changed; prepare again")
        for name, source, version, device, dtype, requires_grad, _metadata in self._tensor_state:
            value = current.get(name)
            if (
                value is not source
                or value._version != version
                or value.device != device
                or value.dtype != dtype
                or value.requires_grad != requires_grad
            ):
                raise RuntimeError(f"UMA optimized captured tensor {name} changed; prepare again")
        self._validate_optimized_extra_state()

    def _validate_optimized_context(self):
        """Check the current call context without auditing fixed model state."""
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("CUDA autocast is unsupported for UMA optimized execution")

    def _validate_optimized_extra_state(self):
        """Check family state after shared registered-state metadata validation."""
        from nvalchemi_models._kernels.fastf32.validation import (
            parameter_binding_metadata as _parameter_binding_metadata,
        )
        from nvalchemi_models.models.uma._kernels._prepared import (
            TensorGuard as _TensorGuard,
        )

        self._validate_optimized_context()
        # Shared registration checks do not identify every TensorImpl/storage
        # replacement that keeps its data pointer and version. Retain this
        # direct binding check and UMA's separate plan-identity guard.
        for name, source, _version, _device, _dtype, _requires_grad, metadata in self._tensor_state:
            if _parameter_binding_metadata(source) != metadata:
                raise RuntimeError(f"UMA optimized captured tensor {name} changed; prepare again")
        observed = self._plan_guard.check(self.runtime)
        for _, value in observed:
            if isinstance(value, _TensorGuard):
                value.check()

    def __deepcopy__(self, memo):
        from nvalchemi_models.models.uma._kernels._prepared import (
            TensorGuard as _TensorGuard,
        )

        duplicate = type(self).__new__(type(self))
        memo[id(self)] = duplicate
        for module in self.modules():
            for name in ("spec", "canonical_derivatives", "canonical_transforms"):
                declaration = getattr(module, name, None)
                if declaration is not None:
                    memo.setdefault(id(declaration), declaration)
        for tensor in (*self.parameters(), *self.buffers()):
            _copy_tensor(tensor, memo)
        # Plans retain references to guard sentinels in several flattened lists.
        # Map those identities before copying so every alias gets the new guard.
        for _, value in plan_objects(self.runtime):
            if isinstance(value, _TensorGuard) and id(value) not in memo:
                source = _copy_tensor(value.source, memo)
                guard = _TensorGuard.capture(value.name, source)
                memo[id(value)] = guard
                memo[id(value.version_sentinel)] = guard.version_sentinel
        # Recipes retain class descriptors and must be rebuilt for the new owner.
        state = {name: value for name, value in self.__dict__.items() if name != "_plan_guard"}
        duplicate.__dict__.update(copy.deepcopy(state, memo))
        if hasattr(duplicate, "_metadata_key"):
            duplicate._metadata_key = None
            duplicate._metadata_refs = ()
        duplicate._snapshot_state()
        return duplicate
