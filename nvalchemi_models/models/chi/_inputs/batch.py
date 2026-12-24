# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Typed all-tensor batch container for Chi packed batches — the canonical
training/eval input.

Invariants:
- Every field the compile region reads is a fixed-shape ``torch.Tensor`` (no
  ``Optional``: missing fields use a sentinel zero tensor).
- Python sidecar data lives in ``meta``, read only outside the compile region.
- Per-task ``targets`` are keyed by task name; the compile region iterates a
  trace-time ``tasks`` list so each lookup specialises to a constant string.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class ChiBatch:
    # === Atom-level (P, N, …) ===
    atomic_numbers: torch.Tensor  # (P, N) long
    pos: torch.Tensor  # (P, N, 3) float
    atom_mask: torch.Tensor  # (P, N) bool — True at valid atoms
    sample_id: torch.Tensor  # (P, N) long — sample idx, -1 padding
    fixed: torch.Tensor  # (P, N) bool/long — 0 = free atom
    batch: torch.Tensor  # (P, N) long — pack index per atom

    # === Per-sample (S, …) ===
    natoms: torch.Tensor  # (S,) long
    sample_mask: torch.Tensor  # (S,) bool — True at non-padded samples
    cell: torch.Tensor  # (S, 3, 3) float — identity for padded
    pbc: torch.Tensor  # (S, 3) bool — False for padded
    charge: torch.Tensor  # (S,) float
    spin: torch.Tensor  # (S,) float
    dataset_id: torch.Tensor  # (S,) long — 0 for padded

    # === Per-task targets ===
    # Atom-level (P, N, *) or system-level (S, *), keyed by task name.
    targets: dict[str, torch.Tensor] = field(default_factory=dict)

    # === Trace-time-constant ints ===
    num_packs: int = 0
    num_samples: int = 0  # = max_num_samples after flat-pad

    # === Sidecar (eager-only; never read inside the compile region) ===
    meta: dict[str, Any] = field(default_factory=dict)

    # === Optional per-atom charge / spin INPUTS (P, N) float ===
    # Each atom's own fragment charge / spin multiplicity; when set they replace the broadcast of the per-sample
    # ``charge`` / ``spin`` in ``geometry.preprocess`` (None, the default: today's broadcast, bitwise).
    atom_charge: torch.Tensor | None = None
    atom_spin: torch.Tensor | None = None

    # Mapping access: ``batch[key]`` / ``key in batch`` / attribute access also reach the per-task targets (dataclass
    # attrs work natively).

    def __getitem__(self, key: str) -> torch.Tensor:
        if key in self.targets:
            return self.targets[key]
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __getattr__(self, key: str) -> Any:
        targets = self.__dict__.get("targets", {})
        if key in targets:
            return targets[key]
        raise AttributeError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        # In-place mutation (e.g. grad-stress path replacing ``data["pos"]``).
        if hasattr(self, key) and key not in ("targets", "meta"):
            setattr(self, key, value)
            return
        # Treat unknown keys as task targets.
        self.targets[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self.targets or (hasattr(self, key) and key not in ("targets", "meta"))

    @property
    def dataset_name(self) -> list[str] | None:
        """Per-sample dataset names (sidecar). Used by ``compute_metrics`` and the
        transform membership builder; not read inside the compile region."""
        return self.meta.get("dataset_name")

    @property
    def eval_group(self) -> list[str] | None:
        """Per-sample ``"{dataset}_{split}"`` reporting label, parallel to
        ``dataset_name`` (``None`` when unstamped). Eager-only, one per real sample."""
        return self.meta.get("eval_group")

    @property
    def sid(self) -> list[str] | None:
        return self.meta.get("sid")

    @property
    def num_samples_dropped(self) -> int:
        """Number of samples dropped due to overflow (logging-only)."""
        return self.meta.get("num_samples_dropped", 0)

    @property
    def num_samples_dropped_fmax(self) -> int:
        """Samples dropped by the per-dataset force-max filter (logging-only)."""
        return self.meta.get("num_samples_dropped_fmax", 0)

    @property
    def packed_to_flat_index(self) -> torch.Tensor:
        return self.meta["packed_to_flat_index"]

    @property
    def flat_to_packed_index(self) -> torch.Tensor:
        return self.meta["flat_to_packed_index"]

    @property
    def num_nodes(self) -> int:
        return int(self.meta["num_nodes"])

    @property
    def max_atoms_per_pack(self) -> int:
        return int(self.meta["max_atoms_per_pack"])

    @property
    def batch_idx(self) -> torch.Tensor:
        return self.meta["batch_idx"]

    def pin_memory(self) -> ChiBatch:
        """Pin tensor fields so async host-to-device copies can use pinned memory."""

        def pin(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.contiguous().pin_memory()

        pinned: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                pinned[f.name] = pin(value)
            elif f.name == "targets":
                pinned[f.name] = {
                    k: (pin(v) if isinstance(v, torch.Tensor) else v) for k, v in value.items()
                }
            else:
                pinned[f.name] = value
        return ChiBatch(**pinned)

    def scatter_nodes_to_flat(
        self,
        packed_values: torch.Tensor,
        *,
        fill_value: float | int | bool = 0,
    ) -> torch.Tensor:
        """Scatter packed node values back to the original atom order."""
        from nvalchemi_models.models.chi._inputs.packing import scatter_packed_nodes

        return scatter_packed_nodes(
            packed_values,
            self.packed_to_flat_index,
            atom_mask=self.atom_mask,
            num_nodes=self.num_nodes,
            fill_value=fill_value,
        )

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> ChiBatch:
        """Move all tensor fields (and per-task targets) to ``device``.
        Sidecar ``meta`` is preserved as-is."""
        moved: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                moved[f.name] = value.to(device, non_blocking=non_blocking)
            elif f.name == "targets":
                moved[f.name] = {
                    k: (
                        v.to(device, non_blocking=non_blocking)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in value.items()
                }
            else:
                moved[f.name] = value
        return ChiBatch(**moved)

    def keys(self) -> list[str]:
        """All field names (atom/per-sample/targets); eager-only."""
        tensor_fields = [
            f.name
            for f in dataclasses.fields(self)
            if f.name not in ("targets", "meta")
            and not (f.name in _OPTIONAL_FIELDS and getattr(self, f.name) is None)
        ]
        return tensor_fields + list(self.targets.keys())

    def values(self):
        return [self[key] for key in self.keys()]

    def items(self):
        return [(key, self[key]) for key in self.keys()]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


_OPTIONAL_FIELDS = frozenset({"atom_charge", "atom_spin"})

__all__ = ["ChiBatch"]
