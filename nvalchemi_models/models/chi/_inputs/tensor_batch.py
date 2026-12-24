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
"""A read-only view of a flat batch of systems: the batch surface the Chi packers read.

``pack_batch`` / ``adapt_chi_input`` and the serving packer (``nvalchemi_models.models.chi._serving.packer``) read a batch through:

- the attributes ``positions``, ``atomic_numbers``, ``batch_idx``, ``batch_ptr``, ``num_graphs``, ``num_nodes`` and
  ``num_nodes_per_graph``;
- ``name in batch``, ``batch[name]`` and ``for name, value in batch`` for every other field (``cell``, ``pbc``, ``charge``,
  ``spin``, ``dataset_id``, ``fixed``, the targets, ...).

:class:`TensorBatch` offers exactly that over a mapping of tensors (``ChiModel`` builds one from its prepared mapping; another
batch type with the same surface packs through the same code). The fields are taken as given: the caller
provides the packer's conventions (spin = multiplicity, system fields ``[B]`` or ``[B, 1]``, ``cell`` ``[B, 3, 3]``,
``pbc`` ``[B, 3]`` bool). The view holds the tensors themselves (no copy): an in-place edit of a field is seen, and the release packer's structure fingerprint (``data_ptr`` + ``_version``) tracks it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import torch

__all__ = ["TensorBatch"]

REQUIRED = ("positions", "atomic_numbers", "batch_idx", "batch_ptr")


class TensorBatch:
    """Read-only batch view over ``fields`` (see the module docstring).

    Args:
        fields: ``positions [N, 3]``, ``atomic_numbers [N]``, ``batch_idx [N]`` (sample of each atom, sorted) and
            ``batch_ptr [B + 1]`` (atom offsets) are required; every other entry is a field of the batch.
    """

    __slots__ = ("_fields", "num_nodes_per_graph")

    def __init__(self, fields: Mapping[str, torch.Tensor]) -> None:
        missing = [k for k in REQUIRED if k not in fields]
        if missing:
            raise ValueError(f"TensorBatch needs the field(s) {', '.join(missing)}")
        object.__setattr__(self, "_fields", dict(fields))
        ptr = self._fields["batch_ptr"]
        object.__setattr__(self, "num_nodes_per_graph", (ptr[1:] - ptr[:-1]).to(torch.long))

    @property
    def positions(self) -> torch.Tensor:
        return self._fields["positions"]

    @property
    def atomic_numbers(self) -> torch.Tensor:
        return self._fields["atomic_numbers"]

    @property
    def batch_idx(self) -> torch.Tensor:
        return self._fields["batch_idx"]

    @property
    def batch_ptr(self) -> torch.Tensor:
        return self._fields["batch_ptr"]

    @property
    def num_graphs(self) -> int:
        return int(self._fields["batch_ptr"].shape[0]) - 1

    @property
    def num_nodes(self) -> int:
        return int(self._fields["positions"].shape[0])

    @property
    def device(self) -> torch.device:
        return self._fields["positions"].device

    def __contains__(self, key: object) -> bool:
        return key in self._fields

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._fields[key]

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        yield from self._fields.items()

    def __getattr__(
        self, name: str
    ) -> Any:  # a field by attribute (``getattr(batch, "fixed", None)``)
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._fields[name]
        except KeyError:
            raise AttributeError(f"TensorBatch has no field {name!r}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("TensorBatch is read-only")

    def __len__(self) -> int:
        return self.num_graphs

    def __repr__(self) -> str:
        return f"TensorBatch(num_graphs={self.num_graphs}, num_nodes={self.num_nodes}, fields={sorted(self._fields)})"
