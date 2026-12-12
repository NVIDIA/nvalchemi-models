# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional batched tensor-state checks using PyTorch's existing guard engine.

No extension is built and no GPU work is launched. The Python state checker
remains authoritative: unavailable APIs, unsupported tensors and negative native
checks all select that existing implementation. Nothing caches a check result.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ()

_FIELDS = (
    "device",
    "dtype",
    "layout",
    "shape",
    "stride",
    "requires_grad",
    "untyped_storage",
    "storage_offset",
    "data_ptr",
    "_version",
)
_OBSERVERS = (*_FIELDS, "__getattribute__")


class _NativeTensorGuards:
    def __init__(self, records, *, check_storage, check_versions):
        # Keep private, version-sensitive Torch imports off package import and
        # canonical execution paths. Construction is optional and may fall back.
        from torch._C._dynamo.guards import RootGuardManager
        from torch._dynamo.guards import GuardManagerType

        enum = GuardManagerType.GUARD_MANAGER
        self._tensors = tuple(tensor for tensor, _, _ in records)
        self._descriptors = tuple(
            (kind, name, getattr(kind, name))
            for kind in dict.fromkeys(type(tensor) for tensor in self._tensors)
            for name in _OBSERVERS
        )
        self._roots = {}
        for mode in ("metadata", "storage", "versions", "all"):
            if mode == "storage" and not check_storage:
                continue
            if mode in ("versions", "all") and not check_versions:
                continue
            root = RootGuardManager()
            for index, (tensor, metadata, version) in enumerate(records):
                source = f"state[{index}]"
                manager = root.getitem_manager(
                    key=index, source=source, example_value=tensor, guard_manager_enum=enum
                )
                # TENSOR_MATCH reads C-level metadata. If Python overrides a
                # descriptor/method, the reference checker must observe it.
                attributes = manager.get_generic_dict_manager(
                    source=f"{source}.__dict__",
                    example_value=vars(tensor),
                    guard_manager_enum=enum,
                )
                for name in _FIELDS:
                    attributes.add_dict_contains_guard(False, name, [], None)
                if mode in ("metadata", "all"):
                    manager.add_tensor_match_guard(
                        tensor,
                        list(metadata[3]),
                        list(metadata[4]),
                        source,
                        [],
                        None,
                        type(tensor),
                        torch._C._dispatch_keys(tensor),
                    )
                    storage = tensor.untyped_storage()
                    storage_source = f"{source}.untyped_storage()"
                    storage_manager = manager.getattr_manager(
                        attr="untyped_storage",
                        source=f"{source}.untyped_storage",
                        example_value=tensor.untyped_storage,
                        guard_manager_enum=enum,
                    ).call_function_no_args_manager(
                        source=storage_source,
                        example_value=storage,
                        guard_manager_enum=enum,
                    )
                    handle, size, offset = metadata[6]
                    storage_manager.getattr_manager(
                        attr="_cdata",
                        source=f"{storage_source}._cdata",
                        example_value=handle,
                        guard_manager_enum=enum,
                    ).add_equals_match_guard(handle, [], None)
                    storage_manager.getattr_manager(
                        attr="nbytes",
                        source=f"{storage_source}.nbytes",
                        example_value=storage.nbytes,
                        guard_manager_enum=enum,
                    ).call_function_no_args_manager(
                        source=f"{storage_source}.nbytes()",
                        example_value=size,
                        guard_manager_enum=enum,
                    ).add_equals_match_guard(size, [], None)
                    manager.getattr_manager(
                        attr="storage_offset",
                        source=f"{source}.storage_offset",
                        example_value=tensor.storage_offset,
                        guard_manager_enum=enum,
                    ).call_function_no_args_manager(
                        source=f"{source}.storage_offset()",
                        example_value=offset,
                        guard_manager_enum=enum,
                    ).add_equals_match_guard(offset, [], None)
                if mode in ("versions", "all"):
                    child = manager.getattr_manager(
                        attr="_version",
                        source=f"{source}._version",
                        example_value=version,
                        guard_manager_enum=enum,
                    )
                    child.add_equals_match_guard(version, [], None)
                if check_storage and mode in ("metadata", "storage", "all"):
                    pointer = manager.getattr_manager(
                        attr="data_ptr",
                        source=f"{source}.data_ptr",
                        example_value=tensor.data_ptr,
                        guard_manager_enum=enum,
                    ).call_function_no_args_manager(
                        source=f"{source}.data_ptr()",
                        example_value=metadata[-1],
                        guard_manager_enum=enum,
                    )
                    pointer.add_equals_match_guard(metadata[-1], [], None)
            self._roots[mode] = root

    def check(self, mode):
        try:
            if torch._C._is_torch_function_mode_enabled():
                return False
            if any(
                getattr(kind, name) is not original for kind, name, original in self._descriptors
            ):
                return False
            return self._roots[mode].check(self._tensors)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return False


def _build_native_tensor_guards(records, *, check_storage, check_versions):
    """Return an optional accelerator, never replace the reference contract."""
    try:
        function_mode_enabled = getattr(torch._C, "_is_torch_function_mode_enabled", None)
        if function_mode_enabled is None or function_mode_enabled():
            return None
        if any(
            type(tensor) not in (torch.Tensor, nn.Parameter)
            or tensor.layout != torch.strided
            or any(name in vars(tensor) for name in _FIELDS)
            or any(
                getattr(type(tensor), name) is not getattr(torch._C.TensorBase, name)
                for name in _OBSERVERS
            )
            for tensor, _, _ in records
        ):
            return None
        return _NativeTensorGuards(
            records, check_storage=check_storage, check_versions=check_versions
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        # The private Torch guard API is not a mandatory package dependency.
        return None
