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

"""Typed refusals of the domain-decomposition path.

Every class subclasses :class:`~.._backends.cute.planning.route_report.Refusal` (a machine-readable ``code`` and the ``entry`` that refused) next to the
built-in exception the caller already catches. A refusal is recorded with ``record_refusal`` before it is raised and is never a fallback. The decomposition
refusals are raised on EVERY rank alike (their inputs are host numbers every rank holds, or are all-reduced first): one rank raising alone would leave the
others in the next collective.

The refusals the periodic dense step already defines (:class:`ColumnCapacityExceeded`, :class:`WideCutoffRefused`, :class:`ListCapacityExceeded`) live in
``periodic_dense.step`` and are re-exported here.
"""

from __future__ import annotations

from ..periodic_dense.step import (
    ColumnCapacityExceeded,
    ListCapacityExceeded,
    WideCutoffRefused,
)
from ..planning.route_report import Refusal, record_refusal

__all__ = [
    "MemoryBudgetRefused",
    "ColumnCapacityExceeded",
    "DenseAttentionHeadsRequired",
    "DenseEmbeddingGroupRefused",
    "ArchitectureRefused",
    "DomainPresetRefused",
    "EmptyRankRefused",
    "ListCapacityExceeded",
    "AtomsPerRankRefused",
    "HaloCapacityExceeded",
    "WideCutoffRefused",
]


class MemoryBudgetRefused(Refusal, RuntimeError):
    """The decomposition does not fit a budget of the step (the device memory or the host's pinned memory) and the step refuses it up front instead of
    crashing mid-run (an out-of-memory error, the host's OOM killer taking the node). Raised on every rank alike (the inputs are all-reduced first).
    ``code="memory_budget"``. ``bound`` names the budget (``gpu_memory`` / ``host_memory``), ``need`` and ``limit`` its two sides (GiB), ``remedy`` what to
    change."""

    def __init__(
        self,
        bound: str,
        need: float,
        limit: float,
        detail: str,
        remedy: str,
        *,
        entry: str = "DomainStep",
        message: str | None = None,
    ) -> None:
        super().__init__(
            message or f"DomainStep refuses this decomposition ({bound}): {detail}; {remedy}",
            code="memory_budget", entry=entry, bound=bound, need=float(need), limit=float(limit), remedy=remedy,
        )  # fmt: skip
        self.bound, self.need, self.limit, self.remedy = bound, float(need), float(limit), remedy


class EmptyRankRefused(Refusal, ValueError):
    """The system is too small for this many ranks: the 128-atom-aligned partition (``context.partition_rows``) leaves a rank with no owned atoms
    (``n < 128 x (world - 1) + 1``), which the step's geometry and kernels do not serve (the owned block's ``row0`` contract, the domain boxes). Decided from
    ``(n, world)`` alone, so every rank raises it at the same point, before any collective. ``code="empty_rank"``."""

    code = "empty_rank"


class DomainPresetRefused(Refusal, ValueError):
    """The preset (or the dataset of a call) is not what this domain-decomposed system runs. ``code``: ``preset_variant_not_loaded`` (a LoRA-variant preset on
    a model that was not loaded for that variant: the step would run the base weights), ``preset_routed`` (a preset that picks the dataset per structure),
    ``preset_dataset_mismatch`` (a call whose dataset id is not the one the predictor resolved from its preset). Decided from host values every rank holds,
    so every rank raises alike."""

    code = "preset_refused"

    def __init__(self, message: str, *, code: str, entry: str = "DomainPredictor") -> None:
        super().__init__(message, code=code, entry=entry)


class AtomsPerRankRefused(Refusal, NotImplementedError):
    """A rank would own more atoms than the gradient step's validated range (``DomainDecompositionOptions.max_atoms_per_rank_gradient``). Decided from
    ``(n, world)``, so every rank raises alike. ``code="atoms_per_rank_limit"``."""

    code = "atoms_per_rank_limit"

    def __init__(
        self, owned: int, cap: int, n: int, world: int, *, entry: str = "DomainStep"
    ) -> None:
        need = -(-int(n) // int(cap))
        super().__init__(
            f"gradient forces: {owned} owned atoms per rank > {cap} ({n} atoms on {world} ranks); use at least {need} ranks or a direct-head export",
            code=None, entry=entry, owned=int(owned), cap=int(cap), n=int(n), world=int(world), ranks_needed=need,
        )  # fmt: skip


class DenseAttentionHeadsRequired(Refusal, NotImplementedError):
    """A non-periodic or partially periodic cell needs live dense attention heads (a molecule / cluster); without them only fully periodic crystals are
    served. ``code="dense_heads_required"``."""

    code = "dense_heads_required"

    def __init__(self, *, entry: str = "DomainStep") -> None:
        super().__init__(
            "a non-periodic or partially periodic cell needs live dense attention heads (a molecule / cluster); without them only fully periodic crystals are supported",
            entry=entry,
        )


class DenseEmbeddingGroupRefused(Refusal, NotImplementedError):
    """The dense embedding group is live for this dataset in a configuration the step does not serve: a periodic cell, or no live dense attention heads (its
    halo reach and plain distances), or a gradient step whose group is not admitted by the list-math shortcut. ``code="dense_embedding_group"``."""

    code = "dense_embedding_group"

    def __init__(self, message: str, *, entry: str = "DomainStep") -> None:
        super().__init__(message, entry=entry)


class HaloCapacityExceeded(RuntimeError):
    """The static key-column layout cannot hold this decomposition's halo. Raised on every rank (the halo sizes are all-reduced first), so a collective
    caller can grow the capacities and retry instead of one rank raising while the others wait in the next collective."""

    def __init__(self, below: int, above: int, below_cap: int, above_cap: int) -> None:
        super().__init__(
            f"halo below / above the owned block ({below} / {above}) exceeds the static capacity ({below_cap} / {above_cap}) on some rank"
        )
        self.below, self.above = int(below), int(above)


class ArchitectureRefused(Refusal, NotImplementedError):
    """The domain-decomposition path is refused on this GPU architecture: an internal it calls still runs on torch there.

    ``code="architecture_unsupported"`` (``cute_dsl_unavailable`` where the CuTe DSL does not import); ``arch`` and ``gpu`` name the device."""

    code = "architecture_unsupported"

    def __init__(
        self,
        message: str,
        *,
        entry: str = "DomainStep",
        arch: str | None = None,
        gpu: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message, code=code, entry=entry, arch=arch, gpu=gpu)
        self.arch, self.gpu = arch, gpu


class StressRefused(Refusal, ValueError):
    """The stress was asked for and this model, step or system cannot give it. ``code``: ``stress_needs_gradient_head`` (a direct head has no
    one energy to differentiate), ``stress_not_in_spec`` (the pipeline spec has ``with_stress=False``), ``stress_needs_periodic_cell`` (the cell is
    not periodic on every axis)."""

    code = "stress_refused"

    def __init__(self, message: str, *, code: str, entry: str = "DomainForceModel") -> None:
        super().__init__(message, code=code, entry=entry)


def refuse_stress(message: str, code: str) -> StressRefused:
    exc = StressRefused(message, code=code)
    record_refusal(exc)
    return exc
