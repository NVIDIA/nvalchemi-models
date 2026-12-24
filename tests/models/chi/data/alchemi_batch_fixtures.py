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

"""Batch fixtures: small multi-system ``TensorBatch`` inputs with numeric custom fields and labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch
from tests.models.chi._batches import SystemData, stack_systems, system_data

__all__ = [
    "make_nan_label_batch",
    "make_system_data",
    "make_batch",
    "make_variable_size_batch",
]


def make_system_data(
    num_nodes: int = 2,
    *,
    system_index: int = 0,
    dataset_id: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    include_optional: bool = True,
    nan_labels: bool = False,
) -> SystemData:
    """One system with numeric custom fields (``local_node_id`` per atom, ``dataset_id`` per system)."""

    if num_nodes <= 0:
        raise ValueError(f"num_nodes must be positive; got {num_nodes}.")

    node_index = torch.arange(num_nodes, device=device, dtype=torch.long)
    atomic_numbers = (node_index % 8) + 1
    positions = torch.arange(num_nodes * 3, device=device, dtype=dtype).reshape(
        num_nodes, 3
    ) / 10.0 + float(system_index)
    cell = torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * float(system_index + 1)
    pbc = torch.tensor([[True, True, False]], device=device)
    charge = torch.tensor([[float(system_index)]], device=device, dtype=dtype)
    spin = torch.tensor([[float(system_index) * 0.5]], device=device, dtype=dtype)

    fields: dict[str, torch.Tensor] = {
        "atomic_numbers": atomic_numbers,
        "positions": positions,
        "cell": cell,
        "pbc": pbc,
        "charge": charge,
        "spin": spin,
    }

    if include_optional:
        energy = torch.tensor([[float(system_index) - 1.0]], device=device, dtype=dtype)
        forces = torch.arange(num_nodes * 3, device=device, dtype=dtype).reshape(
            num_nodes, 3
        ) / 100.0 + float(system_index)
        stress = torch.arange(9, device=device, dtype=dtype).reshape(1, 3, 3) / 1000.0 + float(
            system_index
        )

        if nan_labels:
            energy.fill_(torch.nan)
            forces[0, :] = torch.nan
            stress.fill_(torch.nan)

        fields.update(
            {
                "energy": energy,
                "forces": forces,
                "stress": stress,
            }
        )

    data = system_data(**fields)
    data["local_node_id"] = node_index
    data["dataset_id"] = torch.tensor(
        [[system_index if dataset_id is None else dataset_id]], device=device, dtype=torch.long
    )
    return data


def make_batch(
    num_nodes_per_graph: Sequence[int] = (2, 3),
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    include_optional: bool = True,
    nan_labels: bool = False,
    dataset_ids: Sequence[int] | None = None,
) -> TensorBatch:
    """A ``TensorBatch`` of systems with ``num_nodes_per_graph`` atoms."""

    counts = tuple(int(count) for count in num_nodes_per_graph)
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("num_nodes_per_graph must contain positive counts.")
    if dataset_ids is not None and len(dataset_ids) != len(counts):
        raise ValueError(
            "dataset_ids must have the same length as num_nodes_per_graph; "
            f"got {len(dataset_ids)} ids for {len(counts)} graphs."
        )

    data_list = [
        make_system_data(
            count,
            system_index=system_index,
            dataset_id=None if dataset_ids is None else int(dataset_ids[system_index]),
            device=device,
            dtype=dtype,
            include_optional=include_optional,
            nan_labels=nan_labels,
        )
        for system_index, count in enumerate(counts)
    ]
    return stack_systems(data_list, device=device)


def make_variable_size_batch(**kwargs: Any) -> TensorBatch:
    """Create a three-system batch with nonuniform atom counts."""

    return make_batch((1, 4, 2), **kwargs)


def make_nan_label_batch(**kwargs: Any) -> TensorBatch:
    """Create a batch containing ``nan`` numeric labels."""

    return make_batch((2, 3), nan_labels=True, **kwargs)
