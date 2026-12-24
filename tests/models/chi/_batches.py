# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test input builders: one system as a mapping of tensors (:func:`system_data`), several stacked into the model's batch view
(:func:`stack_systems` -> ``TensorBatch``).

Conventions (the ones the packer reads): per-atom fields ``positions [N, 3]``, ``atomic_numbers [N]`` (+ ``forces``, ``fixed`` ...);
per-system fields with a leading system axis: ``cell [1, 3, 3]``, ``pbc [1, 3]``, ``charge`` / ``spin`` / ``dataset_id`` /
``energy`` ``[1]`` or ``[1, 1]``; ``spin`` is the multiplicity.
"""

from __future__ import annotations

from typing import Any

import torch

from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch

__all__ = ["SystemData", "stack_systems", "system_data"]

ATOM_FIELDS = frozenset(
    {
        "positions",
        "atomic_numbers",
        "forces",
        "fixed",
        "atom_charge",
        "atom_spin",
        "velocities",
        "masses",
    }
)


class SystemData(dict):
    """One system: a ``dict`` of tensors with attribute access (``data.positions``) and ``.to``."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def to(self, *args: Any, **kwargs: Any) -> SystemData:
        """``.to(device)`` moves every tensor; ``.to(dtype)`` casts the floating-point ones."""
        dtype = kwargs.get("dtype") or next((a for a in args if isinstance(a, torch.dtype)), None)
        device = kwargs.get("device") or next(
            (a for a in args if isinstance(a, (str, torch.device))), None
        )
        out = SystemData()
        for k, v in self.items():
            if torch.is_tensor(v):
                if dtype is not None and v.is_floating_point():
                    v = v.to(dtype)
                if device is not None:
                    v = v.to(device)
            out[k] = v
        return out

    def add_system_property(self, name: str, value: Any) -> None:
        """Add a per-system field (given its system axis like the others: ``[1, ...]``)."""
        self[name] = _system_field(name, value)

    def add_node_property(self, name: str, value: Any) -> None:
        """Add a per-atom field (``[N, ...]``)."""
        self[name] = value if torch.is_tensor(value) else torch.as_tensor(value)

    @property
    def num_nodes(self) -> int:
        return int(self["positions"].shape[0])


def _system_field(name: str, value: Any) -> torch.Tensor:
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    if name == "cell" and t.dim() == 2:
        return t.unsqueeze(0)
    if name == "pbc" and t.dim() == 1:
        return t.unsqueeze(0)
    if t.dim() == 0:
        return t.reshape(1)
    return t


def system_data(**fields: Any) -> SystemData:
    """One system from keyword fields (tensors or values); per-system fields get their leading system axis."""
    if "positions" not in fields or "atomic_numbers" not in fields:
        raise ValueError("system_data needs positions and atomic_numbers")
    out = SystemData()
    for k, v in fields.items():
        if v is None:
            continue
        out[k] = (
            (v if torch.is_tensor(v) else torch.as_tensor(v))
            if k in ATOM_FIELDS
            else _system_field(k, v)
        )
    return out


def stack_systems(
    systems: list[SystemData] | tuple[SystemData, ...], device: Any = None
) -> TensorBatch:
    """Concatenate systems into a ``TensorBatch`` (per-atom fields along atoms, per-system fields along systems; ``batch_idx`` /
    ``batch_ptr`` added). Every system must carry the same field names."""
    if not systems:
        raise ValueError("stack_systems needs at least one system")
    keys = list(systems[0])
    for s in systems[1:]:
        if set(s) != set(keys):
            raise ValueError(f"stack_systems: field names differ: {sorted(set(s) ^ set(keys))}")
    counts = [int(s["positions"].shape[0]) for s in systems]
    dev = torch.device(device) if device is not None else systems[0]["positions"].device
    fields = {k: torch.cat([s[k].to(dev) for s in systems], 0) for k in keys}
    fields["batch_idx"] = torch.repeat_interleave(
        torch.arange(len(systems), device=dev), torch.tensor(counts, device=dev)
    )
    fields["batch_ptr"] = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device=dev)
    return TensorBatch(fields)
