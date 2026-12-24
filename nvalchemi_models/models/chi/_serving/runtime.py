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

"""The canonical runtime: a packed batch -> the torch reference model (``ChiForAtomisticsBase.predict``) -> each sample's owning-slot
energy / forces / stress.

:class:`ServingRuntime` is the runtime of the canonical execution (``ChiModel``'s call, ``nvalchemi_models.models.chi.model``):
``predict`` checks spin 0 once per structure, answers lone atoms from the file's isolated-atom table (``nvalchemi_models.models.chi._iso_atoms``)
and runs :meth:`ServingRuntime.predict_torch` on the rest. Build it with :func:`nvalchemi_models.models.chi._serving.loader.load_reference`.

An optimized backend subclasses it; the two hooks it overrides are :meth:`ServingRuntime._predict_model` (the model's route of a batch:
here the torch reference) and :meth:`ServingRuntime._non_release` (the packed positions a route reads: here the packer's, as they are).
This module imports no kernel package.

Runs under ``torch.no_grad``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._serving.spec import HeadFacts

__all__ = [
    "OptimizedNotWarm",
    "OptimizedOptions",
    "OptimizedResult",
    "ServingRuntime",
]


def _layout_ok(t: torch.Tensor, dtype: torch.dtype) -> bool:
    return t.dtype == dtype and t.is_contiguous()


def _capturing() -> bool:
    """Is the current CUDA stream being captured into an outer graph (a caller's ``torch.cuda.graph``)?"""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class OptimizedNotWarm(RuntimeError):
    """A call inside an outer CUDA-graph capture that the runtime cannot serve without host work.

    Under ``torch.cuda.is_current_stream_capturing()`` the runtime re-issues an already planned and captured bucket's
    stage DAG on the capture stream; it cannot plan, measure, compile, capture or read flags there. Warm up first: call
    the model eagerly (``OptimizedOptions.capture_on_call`` = 2 times by default) with the SAME structure (species, sample
    membership, pbc, charge, spin, dataset id, pack shape) before the outer capture, and pass a ``structure_key``.
    """


@dataclass
class OptimizedOptions:
    """Run-time options of the path-2 runtime (none is part of the model).

       Attributes:
           high_precision: ``False`` (bf16) or ``True`` (three_term linears + six_term activations).
           slots: ``None`` (default): size the image-list capacity from the live maximum of the system (see the module
               docstring). An int: that initial capacity per row (multiple of 32, <= ``RELEASE_MAX_SLOTS`` = 1024), no measurement. Either way an
               overflow re-plans at a larger capacity (up to 1024; beyond it the typed ``slots_above_max`` refusal).
           slots_margin / slots_headroom: ``auto`` capacity = ``round_up(max(margin x live, live + headroom), 32)``.
           overflow_check_every: Host read of the image-list overflow flags. ``1`` (default): every call (one host sync; an
               overflowing call is re-planned and re-run transparently). ``N > 1`` / ``0``: the flags ACCUMULATE on the device
               (one tiny launch per call, no sync) and are read every ``N`` calls (``0`` = only on :meth:`OptimizedRuntime.check_overflow`),
               always at the first call after a (re)plan. An overflow found late re-plans and raises
               :class:`LateCapacityOverflow`. ChiModel (``ChiModel``) defaults to 10: an eager MD step
               makes no host sync.
           cuda_graph: Capture the whole step once per bucket and replay it (positions-only refill).
           capture_on_call: The call of a bucket that captures the graph: 2 (default) = the second call of the same
               structure, so single-point workloads (every call a new structure) never pay for a capture while
               relaxations / MD (positions-only calls) replay from their second step; 1 = capture at the first call.
           release_bundles: ``auto`` (optimized execution where its plan admits the batch) or ``reference`` (always canonical execution; no kernel
               package is loaded).
           compile: ``None`` (off) or a ``torch.compile`` mode (``"default"``, ``"reduce-overhead"``...): the bucket's step
               runs as ONE ``torch.compile(fullgraph=True, dynamic=False)`` region over the opaque ``chi_release:*`` ops
               (``nvalchemi_models.models.chi._backends.cute.planning.compiled_ops``). Takes precedence over ``cuda_graph`` (our own capture is off inside a
               compiled region; ``"reduce-overhead"`` brings torch's cudagraphs). Plan lookup, the list-capacity overflow
               read and re-plans stay here, outside the compiled region.
           workspace_budget_mb: Arena budget of the pipeline (default half the device memory).
           allow_reference_stages: ``False`` (default): a plan whose stages are not ALL native (a phase outside a bundle's gated shapes, a
               missing registry row) is refused like a plan with no native stage at all (the "plan has no native route" refusal, code
               ``native``, naming the plan's skip reasons): raised; never
               run silently with torch twins inside optimized execution. ``True`` is an explicit OPT-IN for tests and reference / A-B tools
               only: such a plan runs its reference stages on the pipeline (logged once per bucket at INFO, ``partial_reasons``). Release
               callers keep the default.
           slice_to_preset: ``True`` (default): a runtime loaded for a preset (``load_release(preset=)``) builds the head tables of only the
               slot(s) that preset routes to: the packed 7-slot file is unchanged,
               the head MLP / normaliser / reference tables are sliced at load. A dataset owned by another slot is refused (``slot_not_loaded``);
               another preset = another load. ``False``: every slot (the unsliced reference of the A/B and the parity tests).
           max_cached_buckets: Buckets (plans / graphs / arenas) kept; a new one beyond it evicts the least recently used (its graph is destroyed, then its session).
               The pipeline's own LRU memory budget (``session_budget_mb``) bounds the arenas of the buckets inside this count.
           spatial_sort: Place every system's atoms along a 3-D Hilbert curve of the system inside the pack (ChiModel, once per
               structure: ``nvalchemi_models.models.chi._backends.cute.spatial_sort``); the release tiles are compact only for a spatially ordered input and a
               random order is 12.7x (20k atoms) to 124x (200k) slower. Positions go in and forces come out in the CALLER's order; energy / stress
               are invariant. Systems of at most one tile (128 atoms) are never sorted. ``False`` for callers that already sort (logged once).
           spatial_resort_every: ``> 0``: re-sort from the current positions every that many calls (an MD run whose atoms drift; each re-sort is a
               repack, i.e. a re-plan and a new capture, so use thousands of calls). ``0`` (default): only when the structure changes.
           dense_periodic: The dense head group on a periodic sample: ``None`` (default) = the model's ``dense_periodic`` (``plain`` | ``image_sum``).
               ``image_sum`` serves one periodic system per call with live dense heads on the exact image-sum route
    and falls back to canonical execution (the
               HF ``image_sum``) where it cannot; ``plain`` keeps the release refusal of such samples.
           periodic_route: The periodic dense (``image_sum``) route: ``auto`` (default) / ``tiles`` = the TILES route, the only one (sm100 / sm90
               / sm80; any other value raises ValueError). With ``cuda_graph`` each structure's whole gradient step is captured at its
               ``capture_on_call``-th call (``CapturedTableStep``) and replayed with the new positions and cell. Outside the tiles' validated rows / dense
               heads, the device memory, or where the tiles bundles do not load (CPU) a call is REFUSED, typed
               (``PeriodicDenseRouteRefused``: ``periodic_tiles_size``, ``periodic_tiles_heads``, ``periodic_route_tiles_unavailable``,
               ``periodic_dense_arch``), never served on another route silently (canonical execution serves only under ``release_bundles='reference'``). The route taken and its
               counters: ``OptimizedRuntime.pd_stats`` / ``last_path``.
           canonical_weights: The weights of the torch model canonical execution serves (``release_bundles='reference'``, the explicit reference run). The ONE
               rule, for any model (an export ``load_release`` loads or a caller's ``model=``): ``class`` (``None`` = the default) REPLACES the model's
               decoder-linear weights IN PLACE by their class-rounded (bf16) values (``_serving.class_weights``; the caller's model is mutated), the function
               optimized execution's bf16 layer pack computes, so the two executions agree within the class's error; ``stored`` keeps them untouched, at the
               cost of canonical execution computing a different function than optimized execution (the explicit opt-in for A/B work; the load then warns once,
               ``ClassWeightsWarning``, naming the max relative rounding, when the weights are not bf16 values). Shipped checkpoints store the fp32 masters:
               a LoRA preset's adapter is folded into them BEFORE the rounding (the trained function), so fold first, then load.
    """

    high_precision: bool = False
    slots: int | None = None
    slots_margin: float = 1.25
    slots_headroom: int = 32
    cuda_graph: bool = True
    capture_on_call: int = 2
    overflow_check_every: int = 1
    release_bundles: str = "auto"
    compile: str | None = None
    workspace_budget_mb: int | None = None
    allow_reference_stages: bool = False
    slice_to_preset: bool = True
    max_cached_buckets: int = 3
    spatial_sort: bool = True
    spatial_resort_every: int = 0
    dense_periodic: str | None = None
    periodic_route: str = "auto"
    canonical_weights: str | None = None


@dataclass
class OptimizedResult:
    """Physical result of one packed batch. ``energy`` ``(S,)`` fp64; ``forces`` ``(P, N, 3)`` (padding zero);
    ``stress`` ``(S, 6)`` Voigt (``xx, yy, zz, yz, xz, xy``, ASE sign, eV / A^3) or ``None``; ``path`` says who ran."""

    energy: Tensor
    forces: Tensor
    stress: Tensor | None
    path: str  # "release" | "torch"


@dataclass
class ServingRuntime:
    """The canonical runtime (see the module docstring): the loaded torch model, its head facts and the run-time options; ``pipeline`` is
    ``None`` (an optimized backend's subclass carries its own). Build with :func:`nvalchemi_models.models.chi._serving.loader.load_reference`."""

    model: Any
    spec: Any
    facts: HeadFacts
    pipeline: Any | None
    options: OptimizedOptions
    unavailable_reason: str | None = None
    last_path: str | None = None
    _d2s: Tensor | None = field(default=None, repr=False)
    # serve this head slot for every sample instead of each dataset's owning slot (direct heads; set_slot_override)
    slot_override: int | None = None
    last_iso_atom_hits: tuple[
        int, ...
    ] = ()  # samples of the last predict answered by the isolated-atom table (nvalchemi_models.models.chi._iso_atoms)
    _iso: Any = field(
        default=False, repr=False
    )  # the IsoAtomTable (None: the file has none; False: not read yet)
    _iso_key: Any = field(default=None, repr=False)
    _iso_hits: list = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------------------------------ helpers
    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def gradient(self) -> bool:
        return self.facts.gradient

    def dataset_id_of(self, name_or_id: str | int | None) -> int:
        """``dataset_id`` of a dataset name (``sorted(dataset_list)`` namespace), an int as is, ``None`` -> 0."""
        if name_or_id is None:
            return 0
        if isinstance(name_or_id, int):
            return name_or_id
        return self.facts.dataset_names.index(str(name_or_id))

    def _slot_table(self) -> Tensor:
        """dataset id -> the head slot whose outputs are returned: the owning slot (``facts.dataset_to_slot``), or ``slot_override`` for
        every dataset. Every result path reads it (``_owned`` / ``_owned_fused``, the MD bucket's ``slot_s``, periodic dense)."""
        if self._d2s is None or self._d2s.device != self.device:
            d2s = self.facts.dataset_to_slot
            if self.slot_override is not None:
                d2s = tuple(self.slot_override for _ in d2s)
            self._d2s = torch.tensor(d2s, dtype=torch.long, device=self.device)
        return self._d2s

    # ------------------------------------------------------------------------------------------ results
    def _owned_index(self, batch, n_samples: int, per_slot_forces: bool, dtype):
        """The index tensors of :meth:`_owned` (owning slot per sample / atom, the atom mask in the force dtype). They depend only on the batch's
        ``dataset_id`` / ``sample_id`` / ``atom_mask`` and the slot table, i.e. on the structure: built once per structure (the cache holds the tensors, which
        pins their storage), not per step. Inside a CUDA-graph capture a missing entry is built uncached (the capture must not store graph-pool tensors)."""
        ts = (batch.dataset_id, batch.sample_id, batch.atom_mask)
        key = (
            per_slot_forces,
            n_samples,
            dtype,
            *((t.data_ptr(), t._version, tuple(t.shape)) for t in ts),
        )
        c = getattr(self, "_owned_cache", None)
        if c is not None and c[0] == key:
            return c[1]
        slot_s = self._slot_table()[batch.dataset_id.clamp(min=0)]  # (S,)
        s_idx = torch.arange(n_samples, device=slot_s.device)
        mask = batch.atom_mask
        idx = {"slot_s": slot_s, "s_idx": s_idx, "mask": mask.unsqueeze(-1).to(dtype)}
        if per_slot_forces:
            p, n = mask.shape
            idx["slot_a"] = slot_s[batch.sample_id.clamp(min=0)]  # (P, N)
            idx["pi"] = torch.arange(p, device=mask.device)[:, None].expand(p, n)
            idx["ni"] = torch.arange(n, device=mask.device)[None, :].expand(p, n)
        if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            self._owned_cache = (key, idx, ts)
        return idx

    def _owned(
        self, batch, energy: Tensor, forces: Tensor, stress: Tensor | None, *, per_slot_forces: bool
    ):
        """Each sample's / atom's owning-slot values from the stacked outputs (``energy (S, K)``, ``forces (P, N, K, 3)``
        or the gradient pipeline's owner-slot ``(P, N, 3)``, ``stress (K, S, 6)`` or ``(S, 6)``)."""
        ix = self._owned_index(batch, int(energy.shape[0]), per_slot_forces, forces.dtype)
        e = energy[ix["s_idx"], ix["slot_s"]].double()
        f = forces[ix["pi"], ix["ni"], ix["slot_a"]] if per_slot_forces else forces
        f = f * ix["mask"]
        st = None
        if stress is not None:
            st = stress[ix["slot_s"], ix["s_idx"]] if stress.dim() == 3 else stress.clone()
        return e, f, st

    # ------------------------------------------------------------------------------------------ canonical execution
    def predict_torch(self, batch) -> OptimizedResult:
        """Path 1: ``ChiForAtomisticsBase.predict`` (the torch reference, fp32 math) on the packed batch, owner-slot selected. Its decoder
        weights follow ``OptimizedOptions.canonical_weights`` (default ``'class'``: the load REPLACED them in place by their class-rounded bf16 values, the
        function optimized execution computes; ``'stored'`` keeps them, and canonical execution then computes a different function)."""
        slots = self.facts.slots
        with torch.no_grad():
            out = self.model.predict(batch)
        e = torch.stack([out[s["energy_task"]]["energy"].double().reshape(-1) for s in slots], 1)
        f = torch.stack([out[s["forces_task"]]["forces"] for s in slots], 2)
        st = None
        if self.spec.with_stress:
            st = torch.stack([out[s["stress_task"]]["stress"] for s in slots], 0)
        e, f, st = self._owned(batch, e, f, st, per_slot_forces=True)
        self.last_path = "torch"
        return OptimizedResult(e, f, st, "torch")

    def _warn_spin_zero(self, batch) -> None:
        """ONE warning per dataset per runtime when a real sample of a packed batch carries spin 0 (a pack built outside the packer
        wrapper / ``adapt_input``, which warn at pack time; ``nvalchemi_models.models.chi._inputs.packing.warn_spin_zero``)."""
        from nvalchemi_models.models.chi._inputs.packing import warn_spin_zero

        present = batch.sample_id[batch.sample_id >= 0]
        if present.numel() == 0:
            return
        ids = torch.unique(present)
        warn_spin_zero(
            batch.spin.reshape(-1)[ids],
            batch.dataset_id.reshape(-1)[ids],
            num_real_samples=int(ids.numel()),
            dataset_id_to_name=dict(enumerate(self.facts.dataset_names)),
            scope=id(
                getattr(self.model, "config", self)
            ),  # the model's scope: one warning per dataset per model
            where="OptimizedRuntime",
        )

    # ------------------------------------------------------------------------------------------ entry
    def predict(
        self,
        batch,
        structure_key: Any = None,
        md_io: dict | None = None,
        *,
        stress_3x3: bool = False,
    ) -> OptimizedResult:
        """Physical energy / forces / stress of a packed ``ChiBatch`` (on this runtime's device).

        ``structure_key``: an optional host hashable that changes whenever anything but ``pos`` / ``cell`` of ``batch``
        changes (ChiModel passes its pack counter); without it the static fields are compared on device
        (one small sync) before a captured graph is replayed.

        ``md_io`` (ChiModel's MD binding): on a release step (gradient or direct heads) the result's ``energy`` / ``forces`` ARE
        ``md_io["energy_out"]`` / ``md_io["forces_out"]`` (caller layout, written in place every call), so the next call with the same
        ``md_io`` overwrites them; ``stress`` is a fresh tensor. Without ``md_io`` the outputs are fresh tensors.

        ``stress_3x3``: the release step returns the stress as the symmetric ``(S, 3, 3)`` (the 3 x 3 layout, written by the output
        launch) instead of Voigt ``(S, 6)``; so does the periodic dense route (one launch, ``geom_glue``); the other routes (canonical execution)
        keep ``(S, 6)``, so a caller that asks converts by shape.

        A lone non-periodic atom of a dataset the file's isolated-atom table maps is answered from the table (energy = table, zero
        forces / stress; ``nvalchemi_models.models.chi._iso_atoms``), per sample: ``last_iso_atom_hits`` lists the samples of the last call it served.
        """
        # spin 0 check once per STRUCTURE, never per MD step, on every route (release, fallback): keyed by the wrapper's pack counter,
        # else by a host fingerprint of the spin / dataset-id tensors (no device read unless they changed)
        spin_key = (
            structure_key
            if structure_key is not None
            else (
                batch.spin.data_ptr(),
                batch.spin._version,
                batch.dataset_id.data_ptr(),
                batch.dataset_id._version,
            )
        )
        if spin_key != getattr(self, "_spin_checked_key", None):
            self._warn_spin_zero(batch)
            self._spin_checked_key = spin_key
        hits = self._iso_atom_hits(batch, structure_key)
        if hits:
            return self._predict_iso(batch, structure_key, md_io, hits, stress_3x3=stress_3x3)
        return self._predict_model(batch, structure_key, md_io, stress_3x3=stress_3x3)

    def _predict_model(
        self, batch, structure_key: Any, md_io: dict | None, *, stress_3x3: bool = False
    ) -> OptimizedResult:
        """:meth:`predict` past the spin check and the isolated-atom table: the model's routes. HOOK: the canonical runtime has one route, the
        torch reference (:meth:`predict_torch`); an optimized backend overrides it with its own routes."""
        del structure_key, stress_3x3
        return self._non_release(batch, md_io, self.predict_torch)

    # ------------------------------------------------------------------------------------------ isolated atoms
    def _iso_table(self):
        """The file's ``IsoAtomTable`` (read once), or ``None``: no table, or a slot override (the outputs are another slot's)."""
        if self._iso is False:
            from nvalchemi_models.models.chi._iso_atoms import IsoAtomTable

            self._iso = IsoAtomTable.from_config(
                getattr(self.model, "config", None) or {}, self.facts.dataset_names
            )
        return None if self.slot_override is not None else self._iso

    def iso_atom_energy(self, dataset_id: int, z: int, charge: float) -> float | None:
        """The isolated-atom table's energy of a lone ``(Z, charge)`` atom of ``dataset_id`` (eV), or ``None`` (the model's)."""
        tab = self._iso_table()
        return None if tab is None else tab.lookup(dataset_id, z, charge)

    def _iso_atom_hits(self, batch, structure_key: Any) -> list:
        """The samples of ``batch`` the file's isolated-atom table answers (``nvalchemi_models.models.chi._iso_atoms``): found on the host once per
        structure (``structure_key``, else a fingerprint of the static fields), none without a table or under a slot override."""
        if self._iso_table() is None:
            self.last_iso_atom_hits = ()
            return []
        if structure_key is not None:
            key = ("k", structure_key)
        else:
            ts = (batch.natoms, batch.sample_mask, batch.pbc, batch.dataset_id, batch.charge, batch.atomic_numbers, batch.sample_id,
                  getattr(batch, "atom_charge", None))  # fmt: skip
            key = (
                "f",
                tuple(
                    None if t is None else (t.data_ptr(), t._version, tuple(t.shape)) for t in ts
                ),
            )
        if key != self._iso_key:
            self._iso_hits = self._iso.hits(batch)
            self._iso_key = key
        self.last_iso_atom_hits = tuple(h.sample for h in self._iso_hits)
        return self._iso_hits

    def _predict_iso(
        self, batch, structure_key: Any, md_io: dict | None, hits: list, *, stress_3x3: bool
    ) -> OptimizedResult:
        """A batch holding table hits: all hits -> no model run; else the model on the PACKED layout (the caller's rows scattered in, as
        the non-release routes) and the hits overwritten. The result is packed-layout (the wrapper copies it to its own buffers)."""
        from nvalchemi_models.models.chi._iso_atoms import (
            apply_hits,
            table_only_result,
        )

        n_real = int(batch.sample_mask.reshape(-1).sum())
        if len(hits) == n_real:
            self.last_path = "iso_atom_table"
            return table_only_result(batch, hits, with_stress=bool(self.spec.with_stress))

        # the caller's rows go in through _non_release (E4: one CuTe gather on CUDA when the wrapper binds src_map)
        def route(b):
            return self._predict_model(b, structure_key, None, stress_3x3=stress_3x3)

        return apply_hits(self._non_release(batch, md_io, route), hits)

    @staticmethod
    def _non_release(batch, md_io, route):
        """A route other than an optimized backend's bound path: ``route(batch)`` on the packed batch. HOOK: the canonical packer binds no
        caller positions (``md_io`` is always ``None`` here); an optimized backend overrides it to scatter its bound rows in first."""
        del md_io
        return route(batch)
