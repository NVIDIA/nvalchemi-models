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

"""The composed release inference pipeline (design doc section 4 step 5): the three bundles as ONE step.

    direct    embedding_fwd -> layer_fwd x L -> head_fwd                      -> energy, forces, stress (from the head)
    gradient  embedding_fwd -> layer_fwd x L -> head_fwd (+ the fused unit seed dE/dx_last)
              -> layer_bwd x L (reverse) -> layer-0 input-norm backward -> embedding_bwd
                                                                              -> energy, forces = -dE/dpos, stress = virial / V

Takes a :class:`~.contracts.ModelSpec`, the three plain weight packs (the existing state-dict helpers build them:
``embedding_weights_from_state_dict``, ``layer_weight_pack``, ``head_tables_from_state_dict`` + ``prepare_head_weights``)
and plain tensors (:class:`~.contracts.EmbeddingFwdInputs`). No model config / batch type appears here.

* :meth:`OptimizedPipeline.plan` (host only) plans the bundles and sizes ONE shared arena (every bundle's workspace as a
  prefixed slice of one allocation; the embedding forward / backward scratch overlay each other) against one budget; the
  layer saved-state policy (``full`` / ``recompute``) is resolved against what is left of the budget.
* :meth:`OptimizedPipeline.run` runs the step eagerly (the stage DAG, one stream) and returns the plan's output buffers
  (overwritten by the next run: clone what you keep). :meth:`OptimizedPipeline.capture` records the SAME DAG into one CUDA
  graph (``capture_dag``: the backward's geometry accumulation on a side stream), so replay == eager by construction.
* The layers' geometry cotangents accumulate into ONE ``d_nbr_disp`` / ``dpos`` buffer across layers (``+=``, the layer
  contract); ``embedding_bwd`` adds the moments' own part and reduces the per-sample virial.
* Forces / stress of a gradient head: ``forces = -dpos`` (``(P, N, 3)``, the owning slot's energy), ``stress = virial / V``
  in Voigt order ``xx, yy, zz, yz, xz, xy`` (ASE sign), ``V = |det(cell)|`` (crystals; a non-periodic cell has no stress).

Imports only stdlib, torch and ``nvalchemi_models.models.chi._cute`` (relative).
"""

from __future__ import annotations

import dataclasses
import math
import re
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
    embedding_bwd_outputs,
    embedding_bwd_plan,
    embedding_bwd_run,
    embedding_fwd_dag,
    embedding_fwd_outputs,
    embedding_fwd_plan,
)
from nvalchemi_models.models.chi._backends.cute.geometry import prep as geometry_prep
from nvalchemi_models.models.chi._backends.cute.layers.stage import (
    PREP_NODE,
    LayerConsts,
    LayerPlan,
    LayerWeights,
    bwd_accumulates_in_kernel,
    layer_bwd_dag,
    layer_bwd_plan,
    layer_fwd_dag,
    layer_fwd_plan,
)
from nvalchemi_models.models.chi._backends.cute.layers.stage import _bound as _bound_layer
from nvalchemi_models.models.chi._backends.cute.output_heads.stage import (
    HeadPlan,
    head_fwd_plan,
    head_fwd_run,
    head_outputs_alloc,
)
from nvalchemi_models.models.chi._backends.cute.output_heads.weights import (
    HeadWeights,
    prepare_head_weights,
)
from nvalchemi_models.models.chi._backends.cute.planning.arena import (
    Arena,
    ArenaLayout,
    _round_up,
    arena_available_bytes,
    device_available_bytes,
    largest_requests,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    ArenaCapacityError,
    BundleUnsupported,
    CapacityOverflow,
    DeviceOutOfMemory,
    EmbeddingBwdInputs,
    EmbeddingFwdInputs,
    EmbeddingFwdOutputs,
    HeadFwdInputs,
    LayerBwdInputs,
    LayerBwdOutputs,
    LayerFwdInputs,
    LayerFwdOutputs,
    LayerPending,
    LayerSaved,
    MemoryBudgetExceeded,
    ModelSpec,
    Plan,
    PrecisionClass,
    SaveMode,
    check_release_envelope,
)
from nvalchemi_models.models.chi._backends.cute.planning.dag import (
    CapturedDag,
    Dag,
    capture_dag,
    check_stage_order,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import device_arch

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._backends.cute.planning.compiled_ops import CompiledStep

__all__ = [
    "CapturedPipeline",
    "PipelineOutputs",
    "PipelinePlan",
    "PipelineWeights",
    "OptimizedPipeline",
]

_F32 = torch.float32
SESSION_BUDGET_FRAC = (
    0.6  # default share of the device memory the cached bucket sessions' arenas may hold together
)


def _bundle_workspace_bytes() -> int:
    """CUDA bytes the loaded kernel bundles hold at module level (``bundle_state.held_cuda``: live ``_ARENA`` buffers, ``_retired``
    ones, other cached workspaces), counted against the session budget."""
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import held_cuda

    return sum(held_cuda().values())


_VOIGT = (0, 4, 8, 5, 2, 1)  # xx, yy, zz, yz, xz, xy of a row-major 3 x 3


# ============================================================================================ weights / outputs
@dataclass(frozen=True)
class PipelineWeights:
    """The three plain packs of one model.

    Attributes:
        embedding: The dict of ``weights.embedding_weights_from_state_dict`` (device tensors).
        layers: One :class:`~.layer.LayerWeights` per layer (``layer_weight_pack``).
        head: :class:`~.head_weights.HeadWeights`, or the table dict of ``head_tables_from_state_dict`` (prepared here).
    """

    embedding: Mapping[str, Tensor]
    layers: Sequence[LayerWeights]
    head: HeadWeights | Mapping[str, Any]


@dataclass(frozen=True)
class PipelineOutputs:
    """Output buffers of a plan (stable storage: a later ``run`` / ``replay`` overwrites them).

    Attributes:
        energy: ``(S, K)`` fp64, every head slot (the model's ``predict`` energy).
        forces: direct ``(1, M, K, 3)`` (the head layout, every slot); gradient ``(P, N, 3)`` (owning slot, ``-dE/dpos``).
        stress: direct EFS ``(K, S, 6)``; gradient ``(S, 6)`` Voigt (``virial / V``); ``None`` without ``with_stress``.
        virial: gradient only: ``(S, 3, 3)`` strain cotangent (``dE/d eps``), else ``None``.
        overflow: ``int32`` per-sample slot-capacity overflow bitmask words (check with :meth:`OptimizedPipeline.check_overflow`).
    """

    energy: Tensor
    forces: Tensor
    stress: Tensor | None
    virial: Tensor | None
    overflow: Tensor


# ====================================================================================================== plan
@dataclass(frozen=True)
class PipelinePlan:
    """Host-only plan of one bucket: the bundle plans, the one shared arena layout and its budget.

    ``workspace`` is the merged arena request (``emb.*`` scratch of the embedding forward and backward overlaid, ``layer.*``,
    ``head.*``, ``pipe.*`` activations / cotangents); ``workspace_bytes`` its total. ``save`` is the resolved layer
    saved-state mode (``None`` for a direct step).
    """

    rows: int
    packs: int
    samples: int
    slots: int
    gradient: bool
    dense_dead: bool
    embedding_fwd: Plan
    embedding_bwd: Plan | None
    layer_fwd: LayerPlan
    layer_bwd: LayerPlan | None
    head_fwd: HeadPlan
    save: SaveMode | None
    workspace: Mapping[str, int]
    budget_bytes: int
    notes: tuple[str, ...] = ()
    cols: int = 0  # graph parallelism: key columns of the single pack when they differ from ``rows`` (0 = square)
    layer_chunk: int = 0  # row-chunked layer stack (inference): the layers run in chunks of this many rows (the layer plans are rows = chunk, cols = rows)
    overlay: tuple[
        tuple[str, ...], ...
    ] = ()  # stage-lifetime aliasing groups of ``workspace`` (see ``ArenaLayout.from_requests``)

    @property
    def workspace_bytes(self) -> int:
        return ArenaLayout.from_requests(self.workspace, overlay=self.overlay).total_bytes

    @property
    def key(self) -> tuple:
        base = (self.rows, self.packs, self.samples, self.slots, self.gradient, self.dense_dead)
        base = base + (self.cols,) if self.cols else base
        return base + ("chunk", self.layer_chunk) if self.layer_chunk else base

    @property
    def stage_plans(self) -> dict[str, Plan]:
        d: dict[str, Plan | None] = {
            "embedding_fwd": self.embedding_fwd, "layer_fwd": self.layer_fwd, "head_fwd": self.head_fwd,
            "layer_bwd": self.layer_bwd, "embedding_bwd": self.embedding_bwd,
        }  # fmt: skip
        return {k: v for k, v in d.items() if v is not None}

    @property
    def native(self) -> bool:
        """True iff every stage of every bundle runs a native kernel."""
        return all(p.native for p in self.stage_plans.values())

    @property
    def skip_reasons(self) -> dict[str, str]:
        """``bundle -> first reason a stage fell to the reference`` (empty = fully native)."""
        return {k: r for k, p in self.stage_plans.items() if (r := p.skip_reason)}


def _stage_overlay(ws: Mapping[str, int]) -> tuple[tuple[str, ...], ...]:
    """The stage-lifetime groups of a DIRECT (no backward) plan: the embedding's moments / readout scratch (dead once the readout
    wrote ``x0`` / ``xn0``), the layers' scratch, and the head's scratch run one after the other on the stream-ordered DAG, so
    their slices share one region (the geometry scratch ``emb.geom_*`` and the pipeline activations ``pipe.*`` stay disjoint)."""
    emb = tuple(n for n in ws if n.startswith(("emb.mo_", "emb.rd_")))
    layer = tuple(n for n in ws if n.startswith("layer."))
    head = tuple(n for n in ws if n.startswith("head."))
    return tuple(g for g in (emb, layer, head) if g)


class _View:
    """A prefixed window onto one :class:`Arena` with the arena's run-time API (what every bundle's ``run`` reads)."""

    def __init__(self, parent: Arena, prefix: str) -> None:
        self.parent, self.prefix = parent, prefix

    @property
    def device(self) -> torch.device:
        return self.parent.device

    @property
    def released(self) -> bool:
        return self.parent.released

    @property
    def keepalive(self) -> dict:
        """The parent arena's keep-alive set (kernel workspaces a captured graph of the session reads; dropped with the arena)."""
        return self.parent.keepalive

    def tensor(self, name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        return self.parent.tensor(self.prefix + name, dtype, shape)

    def raw(self, name: str) -> Tensor:
        return self.parent.raw(self.prefix + name)


def _forbid_in_compile(what: str) -> None:
    """Host-driven entry points (eager DAG run, our own CUDA-graph capture, the overflow read) never run inside a
    ``torch.compile`` region: raise with the pointer to the right tool (design: ``ops`` module docstring)."""
    if torch.compiler.is_compiling():
        raise RuntimeError(f"{what} is host-side and must stay outside the compiled region")


def _nb(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    return math.prod(shape) * torch.empty((), dtype=dtype).element_size()


def _prefixed(prefix: str, ws: Mapping[str, int]) -> dict[str, int]:
    return {prefix + k: int(v) for k, v in ws.items()}


# ================================================================================================== the pipeline
def check_dense_not_periodic(
    dense_live: Tensor, dataset_id: Tensor, pbc: Tensor, present: Tensor | None = None
) -> None:
    """Raise ``ValueError`` when a periodic sample belongs to a dataset whose dense head group is on. ``dense_live (num_datasets,)`` bool, ``dataset_id (S,)``,
    ``pbc (S, 3)``, ``present (S,)`` bool (samples with atoms; None = all). The dense group is a min-image, molecular-only attention, so on a periodic
    system the model is not a periodic function (wrapped and unwrapped copies of one frame differ by eV). One host read. Single source of the refusal: the
    pipeline's entries and ``OptimizedRuntime`` both call it."""
    periodic = pbc.reshape(-1, 3).to(torch.bool).any(-1)
    ids = dataset_id.reshape(-1).long().clamp(min=0)
    bad = periodic & dense_live.to(periodic.device)[ids]
    if present is not None:
        bad = bad & present.reshape(-1).to(bad.device)
    n_bad = int(bad.sum())
    if n_bad:
        raise ValueError(
            f"{n_bad} periodic sample(s) belong to a dataset with the dense head group on (head_group_datasets): the dense group is "
            "molecular-only (min-image); list its datasets only for non-periodic systems, or serve them with dense_periodic: image_sum (the exact "
            "image-sum route: OptimizedOptions.dense_periodic / model.dense_periodic)"
        )


# BundleUnsupported.code: the plan-time live-slot probe of a native pipeline on a shape geom_prep cannot serve (``measure_live_slots``)
MEASURE_NOT_NATIVE = "measure_live_slots_not_native"


class OptimizedPipeline:
    """The composed release inference pipeline of one model and precision class.

    Args:
        spec: The model.
        precision: ``default`` or ``high_precision`` (fixed here: it selects kernels, a captured graph never sees a switch).
        weights: :class:`PipelineWeights` (or a mapping with keys ``embedding`` / ``layers`` / ``head``).
        consts: Layer scalars (:class:`~.layer.LayerConsts`; ``eps`` is also the embedding's).
        arch: ``"auto"`` (the weights' device), ``None`` (torch references everywhere) or ``(major, minor)``.
        native: False forces the torch references.
        workspace_budget_mb: Budget of the whole arena (default half the device memory).
        session_budget_mb: Budget of ALL the cached bucket sessions' arenas together (default ``SESSION_BUDGET_FRAC`` of the device
            memory; CPU: unbounded). Beyond it the least recently used sessions are evicted before a new one is built; a session
            a captured graph / compiled step still uses is pinned and never evicted (see :meth:`_session`).
        embedding / layer / head: Default option dicts of the three bundle plans (see :meth:`plan`).
    """

    def __init__(
        self,
        spec: ModelSpec,
        precision: PrecisionClass | str,
        weights: PipelineWeights | Mapping[str, Any],
        consts: LayerConsts | None = None,
        *,
        arch: Any = "auto",
        native: bool = True,
        workspace_budget_mb: int | None = None,
        session_budget_mb: int | None = None,
        embedding: Mapping[str, Any] | None = None,
        layer: Mapping[str, Any] | None = None,
        head: Mapping[str, Any] | None = None,
    ) -> None:
        self.spec = spec
        self.precision = PrecisionClass(precision)
        if isinstance(weights, Mapping):
            weights = PipelineWeights(weights["embedding"], weights["layers"], weights["head"])
        if len(weights.layers) != spec.layers:
            raise BundleUnsupported(
                f"{len(weights.layers)} layers of weights for a {spec.layers}-layer spec",
                "model_outside_contract",
            )
        self.consts = consts or LayerConsts()
        self.layers: list[LayerWeights] = list(weights.layers)
        self.device = self.layers[0].w_qkv.device
        self.embedding_w: dict[str, Tensor] = dict(weights.embedding)
        hw = weights.head
        self.head_w: HeadWeights = (
            hw
            if isinstance(hw, HeadWeights)
            else prepare_head_weights(hw, spec, device=self.device)
        )
        self.native = bool(native) and self.device.type == "cuda"
        self.arch = (device_arch(self.device) if arch == "auto" else arch) if self.native else None
        self.workspace_budget_mb = workspace_budget_mb
        self.session_budget_mb = session_budget_mb
        self.evictions = 0
        self._opts = {
            "embedding": dict(embedding or {}),
            "layer": dict(layer or {}),
            "head": dict(head or {}),
        }
        self._plans: dict[tuple, PipelinePlan] = {}
        # (num_datasets,) bool: the datasets that run the dense head group, set by the model loader when the model declares ``head_group_datasets`` (None: no
        # table, e.g. a synthetic pipeline -- nothing to refuse)
        self.dense_live_datasets: Tensor | None = None
        self._dense_checked: dict[
            tuple, tuple
        ] = {}  # plan key -> the (pbc, dataset ids, sample ids) identity the dense / periodic refusal last passed for
        self._sessions: dict[tuple, _Session] = {}
        # when the pipeline is freed (refcount: no session refers back to it), break each unpinned session's own cycles (session -> _dag ->
        # node lambdas -> session; plan -> _bound -> _Bound(plan, arena view) -> plan) so its arena is freed by refcount too. The finalizer
        # holds the sessions dict only, never the pipeline. A pinned session (a captured graph a caller still holds) is left to that graph.
        weakref.finalize(self, _release_unpinned_sessions, self._sessions)
        self._last: tuple | None = None

    # ------------------------------------------------------------------------------------------------ plan
    def _budget(self) -> int:
        if self.workspace_budget_mb is not None:
            return int(self.workspace_budget_mb) << 20
        if self.device.type == "cuda" and torch.cuda.is_available():
            return int(0.5 * torch.cuda.get_device_properties(self.device).total_memory)
        return 8 << 30

    def _embedding_options(self) -> dict[str, Any]:
        w = self.embedding_w
        centers = w["rbf_centers"]
        return {
            "embed_groups": int(centers.shape[0]), "rbf_count": int(centers.shape[1]),
            "readout_hidden": int(w["disp_basis.occ_linears.0.weight"].shape[0]),
            "list_cutoff": float(self.spec.cutoff_caps[0]), "eps": float(self.consts.eps),
        }  # fmt: skip

    def plan(
        self,
        rows: int,
        packs: int = 1,
        samples: int = 1,
        slots: int = 1024,
        gradient: bool = False,
        hidden_only: bool = False,
        *,
        dense_dead: bool = False,
        save: SaveMode | str = "auto",
        save_full_layers: int | str = 0,
        cols: int | None = None,
        layer_chunk_rows: int = 0,
        embedding: Mapping[str, Any] | None = None,
        layer: Mapping[str, Any] | None = None,
        head: Mapping[str, Any] | None = None,
    ) -> PipelinePlan:
        """Plan one bucket (host only, nothing allocated). The plan is remembered: :meth:`run` finds it by input shape.

        Args:
            rows: Padded atoms ``M = P * N``.
            packs: ``P``.
            samples: ``S_max`` output slots.
            slots: Image-list slot capacity ``C`` (multiple of 32, at most ``contracts.RELEASE_MAX_SLOTS`` = 1024: ``plan`` refuses
            above it).
            gradient: Forces / stress by the backward chain (the spec's ``head_kind`` must be ``gradient``); a direct
                head takes forces / stress from the head and has no backward.
            hidden_only: With a gradient-head spec, ``gradient=False`` is refused unless this is set: the forward-only plan whose
                consumer reads the hidden states only (the distillation teacher).
            dense_dead: The dense head group is off for every atom (crystals: a host fact of the datasets).
            save: Layer saved-state policy of a grad step: ``auto`` / ``full`` / ``recompute``.
            save_full_layers: Hybrid policy for a plan that resolves to ``recompute`` (the whole-layer forward re-run in the
                backward: at 131072 rows ~30 % of an high_precision grad step): the LAST k layers (the first the backward reaches) keep
                a full saved set and skip the re-run. ``0`` = off (default), an int = exactly k (``MemoryBudgetExceeded``
                when it does not fit), ``"auto"`` = the largest k that fits the budget. A host-level policy: no kernel
                changes, removes launches.
            embedding / layer / head: Extra options of the bundle plans (``require_native``,
                ``attention_terms``, ``workspace_budget_mb`` is not accepted: the pipeline owns it).

        Raises:
            BundleUnsupported: Out-of-contract bucket (any bundle).
            MemoryBudgetExceeded: The shared arena does not fit the budget.
            ValueError: ``gradient`` disagrees with the spec's head kind.
        """
        spec = self.spec
        check_release_envelope(rows, slots)
        # ``hidden_only``: the forward-only plan of a GRADIENT-head spec (energy + the layers' hidden states, no saved state, no
        # backward chain, no forces / stress) for hidden-state consumers (the distillation teacher). An explicit opt-in: without
        # it ``gradient`` must still agree with the spec's head kind.
        if gradient != (spec.head_kind == "gradient") and not (
            hidden_only and spec.head_kind == "gradient" and not gradient
        ):
            raise ValueError(f"gradient={gradient} but the spec's head is {spec.head_kind!r}")
        dev = self.device
        arch = self.arch
        eo = {**self._embedding_options(), **self._opts["embedding"], **(embedding or {})}
        lo = {**self._opts["layer"], **(layer or {})}
        ho = {**self._opts["head"], **(head or {})}
        ho.setdefault("head_intermediate", self.head_w.inter)
        if "workspace_budget_mb" in lo:
            raise ValueError(
                "workspace_budget_mb belongs to the pipeline (constructor), not the layer options"
            )
        common = {"rows": rows, "packs": packs, "samples": samples}
        eo = dict(eo)
        notes: list[str] = []

        def embedding_plans(opts):
            f_plan = embedding_fwd_plan(
                spec, self.precision, arch, slots=slots, want_saved=gradient, device=dev, **common, **opts
            )  # fmt: skip
            b_plan = (
                embedding_bwd_plan(
                    spec, self.precision, arch, slots=slots, device=dev, **common, **opts
                )
                if gradient
                else None
            )
            return f_plan, b_plan

        emb_f, emb_b = embedding_plans(eo)
        if (
            emb_b is not None
            and self.native
            and arch is not None
            and "fused_embedding_bwd" not in emb_b.options.get("impl", {})
        ) and not eo.get("reference_readout"):
            # the unfused embedding backward (torch readout dgrads, the strain chain, the torch finish) is not a release route on any arch: no
            # shipped export reaches it; the oracle / A-B opt-in
            # ``reference_readout`` keeps it, reference pipelines (``arch`` None) are the torch reference by construction
            raise BundleUnsupported(
                f"gradient plan off the fused FUSED_EMBEDDING backward ({emb_b.options.get('fused_embedding_miss') or 'fused_embedding_bwd not planned'}): no torch route inside a native plan",
                "non_fused_embedding_gradient",
            )
        head_f = head_fwd_plan(spec, self.precision, arch, want_saved=gradient, **common, **ho)
        m, d = rows, spec.hidden
        a_bytes = 2 if self.precision is PrecisionClass.DEFAULT else 4
        # pipeline-owned activations / cotangents (the layers' own arena slices are in the layer plans)
        pipe: dict[str, int] = {"x_a": _nb((m, d), _F32), "x_b": _nb((m, d), _F32), "xn_a": m * d * a_bytes,
                                "xn_b": m * d * a_bytes, "xn_last": _nb((m, d), _F32)}  # fmt: skip
        pipe["geom_amask"] = _nb((packs, rows // packs), torch.int32)
        pipe["geom_hm"] = _nb((packs, rows // packs, spec.heads), _F32)
        if gradient:
            for n in ("dxn_a", "dxn_b", "dn_zero"):
                pipe[n] = _nb((m, d), _F32)
            pipe["dx_b"] = _nb((m, d), _F32)
            # d_acc | p_acc: ONE slice (one memset per step zeroes both cotangent accumulators)
            pipe["geom_acc"] = _round_up(
                _nb((packs, rows // packs, int(slots), 3), _F32), 256
            ) + _nb((packs, rows // packs, 3), _F32)
            if (
                self.native
            ):  # the never-written zero twin the first backward layer reads (see ``zero_free``)
                pipe["geom_zero"] = pipe["geom_acc"]
        emb_ws = dict(emb_f.workspace)
        if emb_b is not None:
            for k, v in emb_b.workspace.items():
                emb_ws[k] = max(emb_ws.get(k, 0), int(v))
        budget = self._budget()
        base = (
            sum(_prefixed("emb.", emb_ws).values())
            + sum(head_f.workspace.values())
            + sum(pipe.values())
        )
        lay_kw = {
            "rows": rows, "packs": packs, "samples": samples, "slots": slots, "dense_dead": dense_dead,
            "native": self.native, "device": dev, "eps": self.consts.eps, **lo,
        }  # fmt: skip
        chunk = int(layer_chunk_rows or 0)
        if chunk:
            if gradient or cols or packs != 1 or chunk % 128 or rows % chunk or chunk >= rows:
                raise BundleUnsupported(
                    f"layer_chunk_rows={chunk}: forward only (no gradient / rectangular cols), one pack, a multiple of 128 dividing rows={rows} (chunk < rows)",
                    "layer_chunk",
                )
            lay_kw["rows"] = (
                chunk  # the layer plans are chunk-sized; the keys / values of ALL rows are the columns
            )
            lay_kw["cols"] = int(rows)
            pipe["pend_x1"] = pipe["pend_ym"] = _nb(
                (m, d), _F32
            )  # the inter-layer pending residual of every row (the chunk arena only holds one chunk)
        elif cols:
            lay_kw["cols"] = int(cols)

        per_layer_x = _nb((m, d), _F32)

        def layer_plans(
            mode: str, extra: int, k: int = 0, unbounded: bool = False
        ) -> tuple[LayerPlan, LayerPlan | None]:
            mb = max(
                (budget - base - extra - k * per_layer_x) >> 20, 1
            )  # the hybrid's persistent x_out of its k layers
            if unbounded:
                mb = (
                    1 << 40
                )  # the leanest mode over the budget still runs: a real device OOM surfaces as torch's own
            f = layer_fwd_plan(
                spec,
                self.precision,
                arch,
                want_saved=gradient,
                save=mode,
                workspace_budget_mb=mb,
                full_layers=k,
                **lay_kw,
            )
            b = None
            if gradient:
                b = layer_bwd_plan(
                    spec,
                    self.precision,
                    arch,
                    save=f.resolved_save,
                    workspace_budget_mb=mb,
                    full_layers=k,
                    **lay_kw,
                )
            return f, b

        def leanest_plans() -> tuple[LayerPlan, LayerPlan | None, int]:
            # save=recompute with no persistent layer set does not fit the budget: it is still the leanest plan there is (canonical execution needs more
            # memory), so it RUNS and a real device OOM is the error the caller sees (no refusal, no fallback)
            return (*layer_plans("recompute", 0, 0, unbounded=True), 0)

        def recompute_plans() -> tuple[LayerPlan, LayerPlan | None, int]:
            want = save_full_layers
            try:
                if want in (0, "0", None, False) or not gradient:
                    return (*layer_plans("recompute", 0), 0)
                if want != "auto":
                    k = int(want)
                    return (*layer_plans("recompute", 0, k), k)
                lo, hi, best = (
                    0,
                    spec.layers - 1,
                    None,
                )  # monotone in k: binary search the largest that fits
                while lo <= hi:
                    mid = (lo + hi) // 2
                    try:
                        best = (*layer_plans("recompute", 0, mid), mid)
                        lo = mid + 1
                    except MemoryBudgetExceeded:
                        hi = mid - 1
                if best is None:
                    raise MemoryBudgetExceeded("save=recompute does not fit the budget")
                return best
            except MemoryBudgetExceeded:
                return leanest_plans()

        k_full = 0

        if gradient and SaveMode(save) in (SaveMode.AUTO, SaveMode.FULL):
            try:  # full needs a persistent x_out per layer on top of the saved sets
                lay_f, lay_b = layer_plans("full", spec.layers * per_layer_x)
                if lay_f.resolved_save is not SaveMode.FULL:
                    raise MemoryBudgetExceeded("full does not fit")
            except MemoryBudgetExceeded:
                lay_f, lay_b, k_full = recompute_plans()
        elif gradient:
            if SaveMode(save) is SaveMode.RECOMPUTE:
                lay_f, lay_b, k_full = recompute_plans()
            else:
                lay_f, lay_b = layer_plans(SaveMode(save).value, 0)
        else:
            lay_f, lay_b = layer_plans("auto", 0)
        resolved = lay_f.resolved_save if gradient else None
        if gradient and lay_f.resolved_save is SaveMode.FULL:
            for layer_i in range(spec.layers):
                pipe[f"xo{layer_i}"] = per_layer_x
        elif k_full:
            for layer_i in range(spec.layers - k_full, spec.layers):
                pipe[f"xo{layer_i}"] = per_layer_x
        lay_ws = dict(lay_f.workspace)
        if lay_b is not None:
            lay_ws.update(lay_b.workspace)
        ws: dict[str, int] = {}
        ws.update(_prefixed("emb.", emb_ws))
        ws.update(_prefixed("layer.", lay_ws))
        ws.update(_prefixed("head.", head_f.workspace))
        ws.update(_prefixed("pipe.", pipe))
        overlay = _stage_overlay(ws) if not gradient else ()  # stage-lifetime arena aliasing
        total = ArenaLayout.from_requests(ws, overlay=overlay).total_bytes
        if (
            total > budget
        ):  # not a refusal: the budget only picks the save mode; the arena is allocated and a real OOM surfaces as torch's
            notes.append(
                f"arena {total / 2**30:.2f} GiB is over the workspace budget {budget / 2**30:.2f} GiB (leanest plan)"
            )
        for name, p in (("embedding_fwd", emb_f), ("embedding_bwd", emb_b), ("layer_fwd", lay_f), ("layer_bwd", lay_b),
                        ("head_fwd", head_f)):  # fmt: skip
            if p is not None and p.skip_reason:
                notes.append(f"{name}: {p.skip_reason}")
        plan = PipelinePlan(
            rows=rows, packs=packs, samples=samples, slots=int(slots), gradient=gradient, dense_dead=dense_dead,
            embedding_fwd=emb_f, embedding_bwd=emb_b, layer_fwd=lay_f, layer_bwd=lay_b, head_fwd=head_f, save=resolved,
            workspace=ws, budget_bytes=budget, notes=tuple(notes), cols=int(cols or 0),
            layer_chunk=chunk, overlay=overlay,
        )  # fmt: skip
        self._plans[plan.key] = plan
        self._last = plan.key
        return plan

    # ------------------------------------------------------------------------------------------------ sessions
    def _find(self, inputs: EmbeddingFwdInputs, plan: PipelinePlan | None) -> PipelinePlan:
        plan = self._find_plan(inputs, plan)
        self._check_dense_not_periodic(inputs, plan)
        return plan

    def _find_plan(self, inputs: EmbeddingFwdInputs, plan: PipelinePlan | None) -> PipelinePlan:
        if plan is not None:
            return plan
        p, n = inputs.pos.shape[:2]
        s = int(inputs.cell.shape[0])
        hits = [pl for k, pl in self._plans.items() if (k[0], k[1], k[2]) == (p * n, p, s)]
        if not hits:
            raise RuntimeError(f"no plan for rows={p * n} packs={p} samples={s}: call plan() first")
        if len(hits) > 1:
            last = [pl for pl in hits if pl.key == self._last]
            return last[0] if last else hits[-1]
        return hits[0]

    def _check_dense_not_periodic(self, inputs: EmbeddingFwdInputs, plan: PipelinePlan) -> None:
        """Refuse a periodic sample whose dataset has the dense head group on (:func:`check_dense_not_periodic`), for EVERY entry that reaches the pipeline
        (``run`` / ``capture`` / ``compiled_step``; the runtime's plan-time check calls the same function). A plan with the dense group dead for every
        atom (``dense_dead``) has nothing to refuse. The host read happens once per (plan, pbc, dataset ids): re-checked only when either tensor is replaced
        or written in place."""
        if self.dense_live_datasets is None:
            return
        # NOT skipped for a ``dense_dead`` plan: ``_find_plan`` matches plans by shape only, so a bare ``run`` / ``capture`` of a dense-live sample can land
        # on a dense-dead plan of the same shape
        key = (
            plan.key, inputs.pbc.data_ptr(), inputs.pbc._version, inputs.dataset_id.data_ptr(), inputs.dataset_id._version,
            inputs.sample_id.data_ptr(), inputs.sample_id._version,
        )  # fmt: skip
        if self._dense_checked.get(plan.key) == key:
            return
        dense_live = self.dense_live_datasets
        present = torch.zeros(inputs.pbc.shape[0], dtype=torch.bool, device=inputs.pbc.device)
        sid = inputs.sample_id.reshape(-1)
        smax = (
            int(sid.max()) if sid.numel() else -1
        )  # one host sync per cached key (this check runs once per key)
        if smax >= present.shape[0]:
            raise ValueError(
                f"sample_id max {smax} indexes beyond the {present.shape[0]} per-sample entries (pbc / cell / dataset_id): the per-sample arrays were "
                "likely truncated (e.g. to a bucket) while the batch's sample_id was kept; a CUDA index would fault asynchronously"
            )
        present[sid[sid >= 0].long()] = True
        check_dense_not_periodic(dense_live, inputs.dataset_id, inputs.pbc, present)
        if plan.dense_dead:  # a plan with the dense group off must not serve a sample of a dense-live dataset (its dense heads would be dropped)
            ids = inputs.dataset_id.reshape(-1).long().clamp(min=0)
            live = dense_live.to(ids.device)[ids] & present.reshape(-1).to(ids.device)
            if bool(live.any()):
                raise ValueError(
                    f"{int(live.sum())} sample(s) belong to a dataset with the dense head group on, but the plan was built with dense_dead=True "
                    "(the dense heads off): plan with dense_dead=False (OptimizedRuntime does), or serve periodic dense samples with dense_periodic: image_sum"
                )
        self._dense_checked[plan.key] = key

    def _session_budget(self) -> int | None:
        """Bytes the cached sessions' arenas may hold together (None: unbounded)."""
        if self.session_budget_mb is not None:
            return int(self.session_budget_mb) << 20
        if self.device.type == "cuda" and torch.cuda.is_available():
            return int(
                SESSION_BUDGET_FRAC * torch.cuda.get_device_properties(self.device).total_memory
            )
        return None

    def session_bytes(self) -> int:
        """Device bytes held by the cached sessions: arena + output buffers."""
        return sum(s.nbytes for s in self._sessions.values())

    def _evict(self, need: int, keep: tuple) -> None:
        """Evict least-recently-used UNPINNED sessions (never ``keep``) until ``need`` more bytes fit the budget. Pinned sessions
        (a live :class:`CapturedPipeline` / :class:`~.ops.CompiledStep` reads their arena without a Python reference) stay, so the
        budget is soft by their size and by the one session being built."""
        # a new session is a new shape bucket, where the bundles' arenas grow: hand back what growth retired (a no-op while a counted
        # graph is live; with graphs off nothing else would,
        from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import release_retired

        release_retired()
        budget = self._session_budget()
        if budget is None:
            return
        # the kernel bundles' module-level workspaces (live grow-only buffers + retired ones, every runtime of the process) count too:
        # they are device memory the sessions do not own. When they alone exceed the budget, every unpinned session is evicted and the
        # new one is still built (the budget stays soft); the bundles' buffers are bounded by their own growth rule, not by this LRU.
        used = self.session_bytes() + _bundle_workspace_bytes()
        for key in list(self._sessions):  # dict order = least recently used first
            if used + need <= budget:
                return
            sess = self._sessions[key]
            if key == keep or sess.pins:
                continue
            used -= sess.nbytes
            self._drop_session(key)
            self.evictions += 1

    def evict(self, key: tuple) -> bool:
        """Drop the bucket's session now (its plan stays cached). False when it is absent or pinned by a live graph."""
        sess = self._sessions.get(key)
        if sess is None or sess.pins:
            return False
        self._drop_session(key)
        self.evictions += 1
        return True

    def _check_arena_fit(self, plan: PipelinePlan) -> None:
        """Typed refusal (:class:`ArenaCapacityError`) when the plan's arena, one allocation of ``plan.workspace_bytes``, does not fit
        the memory the device can still give (:func:`~.arena.device_available_bytes`), instead of torch's raw OutOfMemoryError from the
        allocation. Runs after the LRU eviction, so freed sessions count; sessions that stay (pinned, in use) are already allocated."""
        need = plan.workspace_bytes
        avail = arena_available_bytes(self.device, need)
        if avail is None or need <= avail:
            return
        top = largest_requests(plan.workspace)
        names = ", ".join(f"{n} {b / 2**30:.2f} GiB" for n, b in top)
        raise ArenaCapacityError(
            f"workspace arena of {plan.rows} rows x {plan.slots} slots ({'gradient' if plan.gradient else 'direct'}) needs "
            f"{need / 2**30:.2f} GiB in one allocation, the device can give {avail / 2**30:.2f} GiB; largest requests: {names}",
            need,
            avail,
            top,
        )

    def _drop_session(self, key: tuple) -> None:
        sess = self._sessions.pop(key)
        sess.arena.release()
        sess._dag = None
        _drop_bound(
            sess.plan
        )  # break plan -> _bound -> _Bound(plan, arena view) -> plan: the storage frees by refcount

    def _session(self, plan: PipelinePlan) -> _Session:
        """The bucket's session, built on first use. LRU: a hit moves it to the most-recent end; a build first evicts old
        unpinned sessions to fit the memory budget. An evicted key re-builds on its next call (its plan stays cached)."""
        sess = self._sessions.pop(plan.key, None)
        if sess is not None and sess.plan is plan:
            self._sessions[plan.key] = sess
            return sess
        if (
            sess is not None
        ):  # a re-planned bucket replaces its session: break the old plan's ``_bound`` cycle (plan -> _bound -> _Bound(plan, arena) -> plan)
            # so the old arena is freed by refcount as soon as nothing else (a pin of a CapturedPipeline) holds the old session, not at Python's next cyclic GC
            _drop_bound(sess.plan)
            sess._dag = None  # and session -> _dag -> node lambdas -> session
        self._evict(plan.workspace_bytes, plan.key)
        self._check_arena_fit(plan)
        try:
            sess = _Session(self, plan)
        except torch.OutOfMemoryError as exc:  # the fit passed but the one allocation did not (fragmented reserve, another process): typed, not raw
            torch.cuda.empty_cache()
            avail = device_available_bytes(self.device) or 0
            raise ArenaCapacityError(
                f"workspace arena of {plan.rows} rows x {plan.slots} slots ({'gradient' if plan.gradient else 'direct'}) needs "
                f"{plan.workspace_bytes / 2**30:.2f} GiB in one allocation and the allocation failed ({str(exc).splitlines()[0][:120]})",
                plan.workspace_bytes,
                avail,
                largest_requests(plan.workspace),
            ) from exc
        self._sessions[plan.key] = sess
        return sess

    def run(self, inputs: EmbeddingFwdInputs, plan: PipelinePlan | None = None) -> PipelineOutputs:
        """One eager step: the stage DAG on the current stream (no host sync). The result tensors are the plan's output
        buffers (stable; overwritten by the next run / replay)."""
        _forbid_in_compile(
            "OptimizedPipeline.run (a compiled region calls CompiledStep, i.e. the chi_release ops)"
        )
        sess = self._session(self._find(inputs, plan))
        try:
            sess.dag(inputs).run()
        except torch.OutOfMemoryError as exc:
            raise self._oom_refusal(sess.plan, exc) from exc
        return sess.outputs

    def _oom_refusal(self, plan: PipelinePlan, exc: BaseException) -> DeviceOutOfMemory:
        """A device out-of-memory inside a stage, as the TYPED refusal (:class:`DeviceOutOfMemory`, code ``stage_oom``, an
        :class:`ArenaCapacityError`) instead of torch's raw error: the kernels allocate per-call workspaces of their own outside the plan's
        arena (the list-attention backward's ``wsf`` on sm80 / sm90, N = 131072 on an A100: 5.9 GiB with 76 GiB in use), which
        :meth:`_check_arena_fit` cannot count. The failed bucket's session is dropped (unless a live graph pins it) and the caching allocator's
        unused blocks are returned, so the process can serve the next (smaller) structure."""
        self.evict(plan.key)
        torch.cuda.empty_cache()
        stage = getattr(exc, "stage", "?")
        avail = device_available_bytes(self.device) or 0
        return DeviceOutOfMemory(
            f"device out of memory inside stage {stage} at {plan.rows} rows x {plan.slots} slots "
            f"({'gradient' if plan.gradient else 'direct'}; a kernel's own per-call workspace, outside the plan's "
            f"{plan.workspace_bytes / 2**30:.2f} GiB arena; the device can give {avail / 2**30:.2f} GiB now): "
            f"{str(exc).splitlines()[0][:160]}",
            stage,
            plan.rows,
            plan.workspace_bytes,
            avail,
            largest_requests(plan.workspace),
        )

    def capture(
        self, inputs: EmbeddingFwdInputs, plan: PipelinePlan | None = None, *, warmup: int = 1
    ) -> CapturedPipeline:
        """Capture the whole step into one CUDA graph (``capture_dag``; ``warmup`` eager steps first compile the kernels).
        ``inputs`` are the STATIC input buffers: refill them in place before :meth:`CapturedPipeline.replay`."""
        _forbid_in_compile(
            "OptimizedPipeline.capture (torch.compile's own cudagraphs handle graphs inside a region)"
        )
        if not (self.native and self.device.type == "cuda"):
            raise RuntimeError("graph capture needs a CUDA device")
        sess = self._session(self._find(inputs, plan))
        cap = capture_dag(sess.dag(inputs), warmup=warmup)
        sess.pin(
            cap
        )  # the graph reads the arena by address: the session lives (and is not evicted) as long as the graph
        return CapturedPipeline(cap, sess.outputs, inputs, sess.plan)

    def measure_live_slots(self, inputs: EmbeddingFwdInputs) -> int:
        """The largest image count of any live row of ``inputs`` (periodic images inside the list cutoff): the capacity the
        list needs; size ``plan(slots=)`` with :func:`~.contracts.slots_for_live`. One kernel launch and ONE host sync: a
        plan-time probe (never per step). Same list builder as the step: native kernels where its route is native; a native pipeline on a
        shape ``geom_prep`` cannot serve is the typed refusal ``measure_live_slots_not_native`` except in an explicit reference run
        (``route_report.strict`` False: ``allow_reference_stages``, ``kernel_impl=reference``, training), which takes the torch reference."""
        _forbid_in_compile("OptimizedPipeline.measure_live_slots (host sync: call it at plan time)")
        p, n = inputs.pos.shape[:2]
        s = int(inputs.cell.shape[0])
        why = geometry_prep.native_reason(self.device, p * n, p, s, 32) if self.native else None
        if (
            why is not None
        ):  # no torch list build behind a native pipeline outside an explicit reference run
            from nvalchemi_models.models.chi._backends.cute.planning.route_report import strict

            if strict(self.device):
                raise BundleUnsupported(
                    f"measure_live_slots: no native list build for {p} x {n} rows, {s} samples on {self.device}: {why}",
                    MEASURE_NOT_NATIVE,
                )
        native = self.native and why is None
        with torch.no_grad():
            return geometry_prep.measure_live_images(
                inputs.pos,
                inputs.cell,
                inputs.pbc,
                inputs.sample_id,
                float(self.spec.cutoff_caps[0]),
                native=native,
            )

    def check_overflow(self, outputs: PipelineOutputs) -> None:
        """Host sync: raise :class:`~.contracts.CapacityOverflow` naming every sample whose image list overflowed its
        slot capacity (re-plan with a larger ``slots``)."""
        _forbid_in_compile(
            "OptimizedPipeline.check_overflow (host sync: call it at the call boundary)"
        )
        CapacityOverflow.check(outputs.overflow, outputs.energy.shape[0])

    def compiled_step(
        self, inputs: EmbeddingFwdInputs, plan: PipelinePlan | None = None
    ) -> CompiledStep:
        """The ``torch.compile``-friendly form of :meth:`run`: a :class:`~.ops.CompiledStep` whose ``__call__(pos, cell)``
        is a chain of opaque ``chi_release::*`` custom ops over the bucket's static buffers (see :mod:`.ops`).
        ``inputs`` are the bucket's STATIC input buffers, as for :meth:`capture`."""
        from nvalchemi_models.models.chi._backends.cute.planning.compiled_ops import CompiledStep

        sess = self._session(self._find(inputs, plan))
        return CompiledStep(sess, inputs)

    def release(self) -> None:
        """Drop every arena (after the graphs that captured them are destroyed)."""
        for s in self._sessions.values():
            s.arena.release()
            s._dag = None
            _drop_bound(s.plan)
        self._sessions.clear()


@dataclass
class CapturedPipeline:
    """A captured step: :meth:`replay` it after refilling ``inputs`` in place; results land in ``outputs``."""

    graph: CapturedDag
    outputs: PipelineOutputs
    inputs: EmbeddingFwdInputs
    plan: PipelinePlan = field(repr=False, default=None)  # type: ignore[assignment]

    def replay(self) -> PipelineOutputs:
        self.graph.replay()
        return self.outputs


class PipelineDropped(RuntimeError):
    """A session asked for its :class:`OptimizedPipeline` after the pipeline was freed (``code = "pipeline_dropped"``)."""

    code = "pipeline_dropped"


def _release_unpinned_sessions(sessions: dict) -> None:
    """``weakref.finalize`` of a :class:`OptimizedPipeline`: release every UNPINNED session of the dead pipeline (arena, DAG, the plan's
    arena bindings), so nothing waits for Python's cyclic GC. A pinned session stays whole: a caller's live captured graph reads its arena."""
    for key, s in list(sessions.items()):
        if s.pins:
            continue
        s.arena.release()
        s._dag = None
        _drop_bound(s.plan)
        del sessions[key]


def _drop_bound(plan: PipelinePlan) -> None:
    """Forget the layer plans' per-arena binding caches (``layer._bound``): they hold VIEWS of a session's arena, which keep
    its storage alive after ``Arena.release``. Called when a session is released and before a new one is built."""
    for p in (plan.layer_fwd, plan.layer_bwd):
        if p is not None:
            p.__dict__.pop("_bound", None)


class _StageIO:
    """The session buffers each stage reads / writes, recorded while the DAG is built (read by :mod:`.ops`)."""

    def __init__(self) -> None:
        self.x0 = self.xn0 = self.x_last = self.dx0 = self.dxn0 = self.dxres = None
        self.fwd: list[
            tuple
        ] = []  # (x_in, pending (x1, y_mlp) | None, x_out, xn_next | None) per layer
        self.bwd: list[
            tuple[int, Tensor, Tensor, Tensor, Tensor]
        ] = []  # (layer, dx_in, dn_in, dx_new, dxn_new)


_VOL_EPS = 1e-12


def cell_volume(cell: Tensor, eps: Tensor) -> Tensor:
    """``(S,)`` cell volumes ``|a . (b x c)|`` floored at ``eps`` (a ``(1,)`` device tensor): ``hypot(|.|, eps)`` is ONE launch where
    ``abs`` + ``clamp_min_`` were two (``sqrt(x^2 + eps^2)``: equal to ``|x|`` in fp32 for any real cell, ``eps`` for a degenerate one)."""
    a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
    return torch.hypot((a * torch.linalg.cross(b, c)).sum(-1), eps)


class _Session:
    """Arena, output buffers and the stage DAG of one planned bucket."""

    def pin(self, owner: Any) -> None:
        """Keep this session alive and un-evictable while ``owner`` (a captured graph, a compiled step) lives. The finalizer
        holds the session itself, so even a session replaced by a re-plan keeps its arena under a live graph."""
        self.pins += 1
        weakref.finalize(owner, _Session._unpin, self)

    def _unpin(self) -> None:
        self.pins -= 1
        if self.pins == 0 and self._pipe() is None:
            # the last graph of a session whose pipeline is already gone: release it now (its own DAG / _bound cycles would otherwise keep
            # the arena until Python's cyclic GC)
            self.arena.release()
            self._dag = None
            _drop_bound(self.plan)

    @property
    def pipe(self) -> OptimizedPipeline:
        p = self._pipe()
        if p is None:
            raise PipelineDropped(
                "this session's OptimizedPipeline was dropped: a session builds its stage DAG only while its pipeline lives (a captured graph "
                "of it still replays; re-plan on a live pipeline to run it eagerly)"
            )
        return p

    @property
    def nbytes(self) -> int:
        """Device bytes of the session: its arena plus the output buffers allocated outside it (slices of the arena are not counted twice)."""
        seen: set[int] = set()
        total = self.arena.nbytes
        base = self.arena.data_ptr
        stack = [
            getattr(self, name, None) for name in ("emb_out", "head_out", "emb_bwd_out", "outputs")
        ]  # iterative: no closure cycle
        while stack:
            obj = stack.pop()
            if isinstance(obj, Tensor):
                st = obj.untyped_storage()
                ptr = st.data_ptr()
                if ptr not in seen and not base <= ptr < base + self.arena.nbytes:
                    seen.add(ptr)
                    total += st.nbytes()
            elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                stack.extend(getattr(obj, f.name) for f in dataclasses.fields(obj))
            elif isinstance(obj, dict):
                stack.extend(obj.values())
            elif isinstance(obj, (tuple, list)):
                stack.extend(obj)
        return total

    def __init__(self, pipe: OptimizedPipeline, plan: PipelinePlan) -> None:
        # a WEAK reference to the pipeline (``.pipe``): the pipeline holds its sessions (``_sessions``), so a strong one is a cycle that keeps
        # the arena until Python's cyclic GC. The session needs it only to build its DAG.
        self._pipe, self.plan = weakref.ref(pipe), plan
        self.pins = 0
        _drop_bound(plan)
        spec, dev = pipe.spec, pipe.device
        self.arena = Arena(
            ArenaLayout.from_requests(plan.workspace, overlay=plan.overlay), dev, zero=True
        )
        a = self.arena
        self.v_emb, self.v_layer, self.v_head = (
            _View(a, "emb."),
            _View(a, "layer."),
            _View(a, "head."),
        )
        self.emb_out: EmbeddingFwdOutputs = embedding_fwd_outputs(plan.embedding_fwd, dev)
        self.head_out = head_outputs_alloc(plan.head_fwd, dev)
        self.emb_bwd_out = (
            embedding_bwd_outputs(plan.embedding_bwd, dev)
            if plan.embedding_bwd is not None
            else None
        )
        p, n, m, d, s = plan.packs, plan.rows // plan.packs, plan.rows, spec.hidden, plan.samples
        t = lambda name, dt, shape: a.tensor("pipe." + name, dt, shape)  # noqa: E731
        adt = torch.bfloat16 if pipe.precision is PrecisionClass.DEFAULT else _F32
        self.x_pp = (t("x_a", _F32, (m, d)), t("x_b", _F32, (m, d)))
        self.xn_pp = (t("xn_a", adt, (m, d)), t("xn_b", adt, (m, d)))
        self.xn_last = t("xn_last", _F32, (m, d))
        if plan.layer_chunk:
            self.pend_x1, self.pend_ym = t("pend_x1", _F32, (m, d)), t("pend_ym", _F32, (m, d))
        self.amask32 = t("geom_amask", torch.int32, (p, n))
        self.hm = t("geom_hm", _F32, (p, n, spec.heads))
        g = self.emb_out.geom
        self.geom = {
            k: g[k]
            for k in ("nbr_disp", "nbr_dist", "nbr_col", "tile_rowptr", "tile_cols", "pos", "sid")
        }
        self.geom.update(
            amask=self.amask32, hm=self.hm, head_mask=self.hm, row_mask=self.amask32.reshape(-1)
        )
        self.xo = (
            {  # persistent layer outputs: every layer of save=full, the last k of a hybrid recompute plan
                i: t(f"xo{i}", _F32, (m, d))
                for i in range(spec.layers)
                if plan.layer_fwd.full_for(i)
            }
            if plan.gradient
            else None
        )
        self.fused_embedding_finish = False
        if plan.gradient:
            self.dxn_pp = (t("dxn_a", _F32, (m, d)), t("dxn_b", _F32, (m, d)))
            self.dn_zero = t("dn_zero", _F32, (m, d))
            self.dx_b = t("dx_b", _F32, (m, d))
            self.geom_acc = a.raw("pipe.geom_acc")
            nd = _nb((p, n, plan.slots, 3), _F32)
            self.d_acc = self.geom_acc[:nd].view(_F32).view(p, n, plan.slots, 3)
            off = _round_up(nd, 256)
            self.p_acc = self.geom_acc[off : off + _nb((p, n, 3), _F32)].view(_F32).view(p, n, 3)
            # chain route with the accumulating attention backward: the first layer reads a zero twin of (d_acc, p_acc) and WRITES
            # the accumulators (acc + gradient, every cell): no per-step memset. The twin is zero from the arena's construction and
            # nothing ever writes it.
            self.zero_free = bool(
                "pipe.geom_zero" in a.layout and bwd_accumulates_in_kernel(plan.layer_bwd)
            )
            self.d_zero = self.p_zero = None
            if self.zero_free:
                gz = a.raw("pipe.geom_zero")
                self.d_zero = gz[:nd].view(_F32).view(p, n, plan.slots, 3)
                self.p_zero = gz[off : off + _nb((p, n, 3), _F32)].view(_F32).view(p, n, 3)
            self.forces = torch.empty((p, n, 3), dtype=_F32, device=dev)
            self.virial = self.emb_bwd_out.virial
            self.stress = torch.empty((s, 6), dtype=_F32, device=dev) if spec.with_stress else None
            self._voigt = torch.tensor(_VOIGT, dtype=torch.int64, device=dev)
            self._vol_eps = torch.tensor(
                [_VOL_EPS], dtype=_F32, device=dev
            )  # a device scalar: no host-to-device copy per step
            self.fused_embedding_finish = (
                self.emb_bwd_out is not None
                and "fused_embedding_bwd" in plan.embedding_bwd.options.get("impl", {})
            )
            if self.fused_embedding_finish:  # the FUSED_EMBEDDING backward writes forces / stress itself (its tail kernels fold the finish in): no finish torch ops
                self.emb_bwd_out = dataclasses.replace(
                    self.emb_bwd_out, forces=self.forces, stress=self.stress
                )
            self.outputs = PipelineOutputs(
                self.head_out.energy, self.forces, self.stress, self.virial, self.emb_out.overflow
            )
        else:
            self.outputs = PipelineOutputs(
                self.head_out.energy,
                self.head_out.forces,
                self.head_out.stress,
                None,
                self.emb_out.overflow,
            )
        self._dag: tuple[tuple, Dag] | None = None

    # -------------------------------------------------------------------------------------------- row-chunked layers
    def _chunk_geom(self, r0: int, nr: int) -> dict:
        """The layer geometry of the rows ``[r0, r0 + nr)`` against ALL columns (no host sync): row slices of the lists and masks, the full column arrays,
        and the square tile CSR passed as ABSOLUTE offsets (``tile_rowptr`` slice, the full ``tile_cols``: the attention kernels read ``rp0 = rp[ta]``)."""
        g = self.geom
        rs = slice(r0, r0 + nr)
        a0, tr = r0 // 128, -(-nr // 128)
        out = {
            "nbr_disp": g["nbr_disp"][:, rs], "nbr_dist": g["nbr_dist"][:, rs], "nbr_col": g["nbr_col"][:, rs], "amask": g["amask"][:, rs],
            "col_amask": g["amask"], "pos": g["pos"], "sid": g["sid"], "hm": g["hm"][:, rs], "head_mask": g["hm"][:, rs],
            "row_mask": g["row_mask"][r0 : r0 + nr], "tile_rowptr": g["tile_rowptr"][:, a0 : a0 + tr + 1], "tile_cols": g["tile_cols"],
        }  # fmt: skip
        return out

    def _chunk_layer(
        self,
        dag: Dag,
        prev: tuple[str, ...],
        i: int,
        last: bool,
        x_in: Tensor,
        x_out: Tensor,
        xn_next: Tensor,
    ) -> tuple[str, ...]:
        """Layer ``i`` in row chunks: phase A (S1 of every chunk -> its rows of the shared key-side buffer), phase B (each chunk's whole layer through the
        rect plan; its exchange is a no-op because phase A already filled every column), the pending residual persisted per chunk."""
        plan, pipe = self.plan, self.pipe
        lp, rt = plan.layer_fwd, plan.layer_fwd.runtime
        R = lp.dims.M
        d = lp.dims
        n = plan.rows
        chunks = [(r0, R) for r0 in range(0, n, R)]
        rt.exchange = (
            lambda local, out: None
        )  # phase A filled bound.kvg (shared by every chunk of this plan)
        bound = _bound_layer(lp, self.v_layer)
        off = d.H * d.DH + d.GW
        names_a = []
        for c, (r0, nr) in enumerate(chunks):
            g = self._chunk_geom(r0, nr)
            pend = (
                None
                if i == 0
                else LayerPending(self.pend_x1[r0 : r0 + nr], self.pend_ym[r0 : r0 + nr])
            )
            rt.row0 = r0
            sub, _sv, _pn = layer_fwd_dag(
                lp, LayerFwdInputs(i, x_in[r0 : r0 + nr], g, None, pend), LayerFwdOutputs(None, None, None, x_out[r0 : r0 + nr]), pipe.layers, self.v_layer,
            )  # fmt: skip
            s1 = next(nd for nd in sub.nodes if nd.name == "s1")
            qkv = self.v_layer.tensor("s.qkv", d.A, (d.M, d.W))
            kvg = bound.kvg

            def phase_a(s1=s1, qkv=qkv, kvg=kvg, r0=r0, nr=nr):
                s1.fn()
                kvg[r0 : r0 + nr].copy_(qkv[:, off:])

            nm = f"l{i}.a{c}"
            dag.add(nm, phase_a, deps=prev if c == 0 else (names_a[-1],))
            names_a.append(nm)
        prev = (names_a[-1],)
        for c, (r0, nr) in enumerate(chunks):
            g = self._chunk_geom(r0, nr)
            pend = (
                None
                if i == 0
                else LayerPending(self.pend_x1[r0 : r0 + nr], self.pend_ym[r0 : r0 + nr])
            )
            rt.row0 = r0
            sub, _sv, pend_next = layer_fwd_dag(
                lp, LayerFwdInputs(i, x_in[r0 : r0 + nr], g, None, pend),
                LayerFwdOutputs(x_out[r0 : r0 + nr] if last else None, xn_next[r0 : r0 + nr] if last else None, None, x_out[r0 : r0 + nr]),
                pipe.layers, self.v_layer,
            )  # fmt: skip
            prev = tuple(dag.extend(sub, prefix=f"l{i}.b{c}.", after=prev))

            def persist(pn=pend_next, r0=r0, nr=nr):
                self.pend_x1[r0 : r0 + nr].copy_(pn.x1)
                self.pend_ym[r0 : r0 + nr].copy_(pn.y_mlp)

            nm = f"l{i}.p{c}"
            dag.add(nm, persist, deps=prev)
            prev = (nm,)
        return prev

    # -------------------------------------------------------------------------------------------- DAG
    def dag(self, inputs: EmbeddingFwdInputs) -> Dag:
        key = tuple(id(getattr(inputs, f.name)) for f in dataclasses.fields(inputs))
        if self._dag is not None and self._dag[0] == key:
            return self._dag[1]
        dag = self._build(inputs)
        self._dag = (key, dag)
        return dag

    def _build(self, inputs: EmbeddingFwdInputs) -> Dag:
        pipe, plan = self.pipe, self.plan
        # the node lambdas close over the WEIGHTS, never over ``pipe``: a captured DAG keeps the weights it reads alive, and the pipeline
        # (session -> _dag -> lambdas -> pipe -> _sessions -> session would be a cycle) is freed by refcount
        head_w, emb_w = pipe.head_w, pipe.embedding_w
        L = pipe.spec.layers
        dag = Dag()
        emb_sinks = dag.extend(  # geometry branches (``emb.geom.*``) + moments / readout / FUSED_EMBEDDING; the glue writes amask32 / hm
            embedding_fwd_dag(
                plan.embedding_fwd, inputs, self.emb_out, pipe.embedding_w, self.v_emb, am32_out=self.amask32,
                hm_masked_out=self.hm,
            ),
            prefix="emb.",
        )  # fmt: skip
        prev: tuple[str, ...] = emb_sinks
        x, xn = self.emb_out.x0, self.emb_out.xn0
        saved: list[LayerSaved | None] = []
        x_outs: list[Tensor] = []
        io = self.stage_io = (
            _StageIO()
        )  # the buffers each stage reads / writes (what the compiled step's ops declare)
        io.x0, io.xn0 = x, xn
        pend: LayerPending | None = None
        m, d_ = plan.rows, pipe.spec.hidden

        def x_buf(j: int) -> Tensor:
            """Where x_j (the input of layer j >= 1, written by its P2 prologue) lives: the persistent output slot of layer j - 1
            when that layer keeps a full set (its backward reads it), the recompute slot ``x{j}`` of a recomputed layer j, else
            the ping-pong pair."""
            if self.xo and (j - 1) in self.xo:
                return self.xo[j - 1]
            if plan.gradient and not plan.layer_fwd.full_for(j) and j < L:
                return self.v_layer.tensor(f"x{j}", _F32, (m, d_))
            return self.x_pp[(j - 1) % 2]

        geom_ready = tuple(
            prev
        )  # every layer's input-only attention prep (side stream) roots here, not on the layer before it
        for i in range(L):
            last = i == L - 1
            x_in = self.emb_out.x0 if i == 0 else x_buf(i)
            x_out = (
                x_buf(i + 1)
                if not last
                else (self.xo[i] if (self.xo and i in self.xo) else self.x_pp[i % 2])
            )
            xn_next = self.xn_last if last else self.xn_pp[i % 2]
            if plan.layer_chunk:
                prev = self._chunk_layer(dag, prev, i, last, x_in, x_out, xn_next)
                io.fwd.append((x_in, None, x_out, xn_next if last else None))
                saved.append(None)
                x_outs.append(x_out)
                x = x_out
                continue
            sub, sv, pend_next = layer_fwd_dag(
                plan.layer_fwd,
                LayerFwdInputs(i, x_in, self.geom, None, pend),
                LayerFwdOutputs(x_out if last else None, xn_next if last else None, None, x_out),
                pipe.layers, self.v_layer,
            )  # fmt: skip
            prev = dag.extend(sub, prefix=f"l{i}.", after=prev, roots={PREP_NODE: geom_ready})
            io.fwd.append((x_in, pend, x_out, xn_next if last else None))
            saved.append(sv)
            x_outs.append(x_out)
            pend = pend_next
            x = x_out
        x_last = x
        io.x_last = x_last
        hin = HeadFwdInputs(x_last, inputs.sample_id, inputs.atomic_numbers, inputs.dataset_id)
        dag.add(
            "head_fwd",
            lambda: head_fwd_run(plan.head_fwd, hin, self.head_out, head_w, self.v_head),
            deps=prev,
        )
        if not plan.gradient:
            if plan.overlay:  # stage-lifetime aliasing is valid only if the DAG orders the stages by dependency paths
                names = dag.names
                check_stage_order(
                    dag,
                    [
                        [n for n in names if n.startswith("emb.")],
                        [n for n in names if re.match(r"l\d+\.", n)],
                        [n for n in names if n.startswith("head")],
                    ],
                )
            return dag
        # ------------------------------------------------------------------------------------ backward
        if self.zero_free:
            prev = ("head_fwd",)  # nothing to initialise: the first layer writes the accumulators
        else:
            dag.add("bwd_init", self._bwd_init, deps=("head_fwd",))
            prev = ("bwd_init",)
        # cotangent ping-pong: the seed (head output) and ``dx_b`` alternate as the layers' dx buffers (a layer never writes
        # the buffer it reads); ``dxn`` alternates between its own two; the first layer's ``dn`` is the zero buffer
        seed = self.head_out.d_energy_d_h
        dx_in, dn_in = seed, self.dn_zero
        dx_read = seed
        # deferred split-K reduce of attention_qkv_backward (``plan.layer_bwd.defer``): layer i > 0 leaves its ``dxn`` partials in the plan's
        # ``b.dxn_ws`` and layer i - 1's mlp_down_backward sums them (bitwise the reduced ``dxn``); layer 0's ``dxn`` feeds the embedding backward
        defer_b4 = "attention_qkv_backward" in getattr(plan.layer_bwd, "defer", {})
        dn_deferred = False
        for j, i in enumerate(reversed(range(L))):
            dx_new = self.dx_b if j % 2 == 0 else seed
            dxn_new = self.dxn_pp[j % 2]
            sub = layer_bwd_dag(
                plan.layer_bwd, plan.layer_fwd,
                LayerBwdInputs(
                    i, dx_in, dn_in, saved[i], self.geom, self.d_acc, self.p_acc,
                    self.d_zero if (self.zero_free and j == 0) else None,
                    self.p_zero if (self.zero_free and j == 0) else None,
                    dn_deferred,
                ),
                LayerBwdOutputs(dx_new, dxn_new, defer_b4 and i > 0), pipe.layers, self.v_layer,
            )  # fmt: skip
            dn_deferred = defer_b4 and i > 0
            prev = dag.extend(sub, prefix=f"b{i}.", after=prev)
            io.bwd.append((i, dx_in, dn_in, dx_new, dxn_new))
            dx_read = dx_in
            dx_in, dn_in = dx_new, dxn_new
        # layer-0 input norm backward: dx0 = dx_res + rms_bwd(x0, g_in, dxn0), into the buffer layer 0 read as its dx_out
        gpb = plan.layer_bwd.runtime.plans["first_layer_input_norm_backward"]
        w0 = pipe.layers[0]
        mask = self.geom["row_mask"]
        dx0 = dx_read
        x0 = self.emb_out.x0
        dxn0, dxres = dn_in, dx_in
        io.dx0, io.dxn0, io.dxres = dx0, dxn0, dxres
        if "fused_embedding_bwd" in plan.embedding_bwd.options.get("impl", {}):
            # the fused FUSED_EMBEDDING backward folds layer 0's input-norm backward in (B0): it takes the residual cotangent and dxn0
            eb = EmbeddingBwdInputs(
                dx0=dxres, d_nbr_disp_acc=self.d_acc, saved=self.emb_out.saved, geom=self.emb_out.geom,
                dpos_acc=self.p_acc, x0=self.emb_out.x0, cell=inputs.cell, dxn0=dxn0, am32=self.amask32,
            )  # fmt: skip
            emb_deps = prev
        else:
            dag.add(
                "norm0_bwd",
                lambda: gc.run(
                    gpb, {"dn": dxn0, "v": x0, "dx_res": dxres}, None, {"g_b": w0.g_in, "row_mask": mask},
                    {"dt_out": dx0, "a_norm": dx0}, None, pdl=False, part="pre",
                ),
                deps=prev,
            )  # fmt: skip
            eb = EmbeddingBwdInputs(
                dx0=dx0, d_nbr_disp_acc=self.d_acc, saved=self.emb_out.saved, geom=self.emb_out.geom,
                dpos_acc=self.p_acc, x0=self.emb_out.x0, cell=inputs.cell,
            )  # fmt: skip
            emb_deps = ("norm0_bwd",)
        dag.add(
            "emb_bwd",
            lambda: embedding_bwd_run(plan.embedding_bwd, eb, self.emb_bwd_out, emb_w, self.v_emb),
            deps=emb_deps,
        )
        if (
            not self.fused_embedding_finish
        ):  # (the FUSED_EMBEDDING backward folds the finish into its tail kernels)
            dag.add("finish", lambda: self._finish(inputs.cell), deps=("emb_bwd",))
        return dag

    def _bwd_init(self) -> None:
        # one memset for both accumulators; ``dn_zero`` (the first layer's all-zero ``dn``, never written) is zero from the
        # arena's construction (gradient plans have no stage overlay)
        self.geom_acc.zero_()

    def _finish(self, cell: Tensor) -> None:
        torch.neg(self.emb_bwd_out.dpos, out=self.forces)
        if self.stress is None:
            return
        vol = cell_volume(cell, self._vol_eps)
        v6 = torch.index_select(self.virial.reshape(-1, 9), 1, self._voigt)
        torch.div(v6, vol.unsqueeze(1), out=self.stress)
