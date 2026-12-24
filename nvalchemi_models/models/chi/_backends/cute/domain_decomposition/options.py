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

"""Options of the domain-decomposition path: one validated, immutable record of every knob the step, the geometry, the chunked gradient and the
molecular-dynamics driver read. No knob comes from outside this record; a caller changes a knob with ``options.model_copy(update={...})``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

__all__ = ["DomainDecompositionOptions"]

GradSave = Literal["auto", "full", "recompute"]


class DomainDecompositionOptions(BaseModel):
    """How a system is split over the ranks of a process group and how each rank runs its share.

    Image lists and chunks
        ``neighbor_slots``: image-list slots per atom (the list capacity). ``row_chunk_size``: direct heads, owned atoms per layer chunk (a multiple of 128; 0 =
        unchunked). ``gradient_row_chunk_size``: gradient heads, 0 = the unchunked step (saved state per ``gradient_activations``), a value in ``(0, owned atoms)`` =
        the row-chunked step, which always recomputes layer inputs.

    Gradient step
        ``gradient_activations``: ``"full"`` keeps every layer's saved state, ``"recompute"`` keeps each layer's input and re-runs the layer in the backward, ``"auto"``
        takes full where every rank fits the workspace budget (agreed over the ranks). ``gradient_layers_kept``: with ``"recompute"``, the last k layers keep full
        saved sets (the unchunked step only). ``gradient_checkpoint_every_layers`` k > 1 keeps the input of every k-th layer (row-chunked step). ``gradient_inputs_owned_only`` keeps only
        the owned atoms of a kept input and rebuilds its halo with the forward's exchange. ``gradient_inputs_on_host`` holds the kept inputs in pinned host
        memory. ``max_atoms_per_rank_gradient``: the most owned atoms per rank the gradient step accepts (a bound of the layer and embedding backward kernels).

    Halo
        ``halo_exchange_groups``: row groups of every key-side exchange (scratch and message size). ``column_capacity_rounding``: dynamic layouts round the halo column counts up
        to this fraction of the owned atoms (0 = exact), so the column count changes only when the halo crosses a bucket edge. ``halo_capacity_lower`` /
        ``halo_capacity_upper``: set both for the static key-column layout (fixed-shape point-to-point exchange, array shapes a function of owned atoms, the
        capacities and ``neighbor_slots`` only: the precondition of a captured graph); an overflow raises ``HaloCapacityExceeded``.

    Capacity budgets
        ``ranks_per_node``, ``host_memory_fraction`` (share of the node's usable host bytes), ``gpu_memory_fraction`` (share of the device a predicted peak
        may take) and ``gpu_memory_limit_gib`` (an explicit per-process cap; the tighter of it and the device applies) feed ``capacity.auto_limits``.
        ``check_memory_budget=False`` switches the budget checks off.

    Molecular dynamics
        ``neighbor_skin``: A added to the reach so the halo of an
        epoch stays complete while atoms move. ``halo_capacity_margin``: a static capacity that overflowed grows to the overflowing halo times this plus one tile.

    Diagnostics
        ``record_exchange_time`` records the wall time of the key-side exchanges.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    neighbor_slots: int = 256
    row_chunk_size: int = 16384
    gradient_row_chunk_size: int = 0

    gradient_activations: GradSave = "auto"
    gradient_layers_kept: int = 0
    gradient_checkpoint_every_layers: int = 0
    gradient_inputs_owned_only: bool = False
    gradient_inputs_on_host: bool = False
    max_atoms_per_rank_gradient: int = 131_072

    halo_exchange_groups: int = 4
    column_capacity_rounding: float = 0.02
    halo_capacity_lower: int | None = None
    halo_capacity_upper: int | None = None

    ranks_per_node: int = 4
    host_memory_fraction: float = 0.85
    gpu_memory_fraction: float = 0.98
    gpu_memory_limit_gib: float | None = None
    check_memory_budget: bool = True

    neighbor_skin: float = 1.0
    halo_capacity_margin: float = 1.5

    record_exchange_time: bool = False

    @model_validator(mode="after")
    def _check(self) -> DomainDecompositionOptions:
        if self.neighbor_slots < 1:
            raise ValueError("neighbor_slots must be >= 1")
        for name in ("row_chunk_size", "gradient_row_chunk_size"):
            v = getattr(self, name)
            if v < 0 or v % 128:
                raise ValueError(f"{name} must be a non-negative multiple of 128, got {v}")
        if self.gradient_checkpoint_every_layers < 0 or self.gradient_layers_kept < 0:
            raise ValueError(
                "gradient_checkpoint_every_layers and gradient_layers_kept must be >= 0"
            )
        if (
            self.max_atoms_per_rank_gradient < 1
            or self.halo_exchange_groups < 1
            or self.ranks_per_node < 1
        ):
            raise ValueError(
                "max_atoms_per_rank_gradient, halo_exchange_groups and ranks_per_node must be >= 1"
            )
        if self.column_capacity_rounding < 0 or self.neighbor_skin < 0:
            raise ValueError("column_capacity_rounding and neighbor_skin must be >= 0")
        if (self.halo_capacity_lower is None) != (self.halo_capacity_upper is None):
            raise ValueError("halo_capacity_lower and halo_capacity_upper go together")
        if self.static_halo is not None and min(self.static_halo) < 0:
            raise ValueError("static halo capacities must be >= 0")
        return self

    @property
    def static_halo(self) -> tuple[int, int] | None:
        """``(below, above)`` capacities of the static layout, ``None`` for the dynamic one."""
        if self.halo_capacity_lower is None or self.halo_capacity_upper is None:
            return None
        return int(self.halo_capacity_lower), int(self.halo_capacity_upper)

    def row_chunk_size_for(self, gradient: bool) -> int:
        """The layer chunk of a direct (``row_chunk_size``) or gradient (``gradient_row_chunk_size``) head."""
        return self.gradient_row_chunk_size if gradient else self.row_chunk_size

    def with_static_halo(self, below: int, above: int) -> DomainDecompositionOptions:
        """A copy with the static key-column layout capacities ``(below, above)`` set."""
        return self.model_copy(
            update={"halo_capacity_lower": int(below), "halo_capacity_upper": int(above)}
        )
