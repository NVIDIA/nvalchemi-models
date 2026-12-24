# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step machinery of the periodic dense route (``periodic_dense.PeriodicDenseStep``): one periodic system on one GPU, one call over its rows.

The caller (:class:`~.periodic_dense.PeriodicDenseStep`) builds the SQUARE geometry of the system (rows = key columns = the ``N`` home atoms,
``N`` a multiple of 128, ``sid = -1`` padding) and hands it in as a :class:`PeriodicGeometry`; :class:`ExternalGeometryStep` runs, from that
geometry:

1. the embedding of the rows (``embedding_fwd_dag(external_geom=)``: the list group over the image list; a live wide group as list math over the
   same list, inside the fused FUSED_EMBEDDING rows where they take the shape);
2. the layer stack through the layer session of the bucket (``LayerBundle.session``);
3. the head (direct heads: energy / forces / stress) or, for a gradient head, the head with its unit seed, the reverse layer chain and the
   embedding backward (forces = -dE/dpos, the embedding's strain virial).

The geometry dict ``PeriodicGeometry.g`` (the keys the layer plan and the embedding read):

    nbr_disp (1, N, C, 3) / nbr_dist (1, N, C)   the rows' image list (``list_images`` window against all N atoms)
    nbr_col (1, N, C) int32                      column ids of the live slots (dead slots 0)
    pos (1, N, 3) / sid (1, N) / col_amask (1, N) per key column
    amask (1, N) bool / head_mask (1, N, H)       per row
    tile_rowptr (1, TR + 1) / tile_cols (1, W)    the tile CSR of the dense heads (:func:`local_rect_tile_csr`)

Also here: the image-list builders of that geometry (:func:`image_lists`, :func:`image_lists_live`, :func:`list_call_rows`), the tile CSR
builder (:func:`local_rect_tile_csr`), the list cutoff the step builds at (:func:`list_cutoff_eff`) and the step's typed refusals.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
    embedding_arena,
    embedding_bwd_outputs,
    embedding_bwd_plan,
    embedding_bwd_run,
    embedding_fwd_dag,
    embedding_fwd_outputs,
    embedding_fwd_plan,
)
from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
    lattice_neighbors_reference,
)
from nvalchemi_models.models.chi._backends.cute.layers.stage import (
    LayerBundle,
    SaveNeeds,
    resolve_save,
)
from nvalchemi_models.models.chi._backends.cute.output_heads.stage import (
    head_fwd_plan,
    head_fwd_run,
    head_outputs_alloc,
    make_arena,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    BundleUnsupported,
    EmbeddingBwdInputs,
    EmbeddingFwdInputs,
    HeadFwdInputs,
)
from nvalchemi_models.models.chi._backends.cute.planning.route_report import (
    Refusal,
    RouteReport,
    note_plan_stages,
    record_refusal,
)
from nvalchemi_models.models.chi._backends.cute.planning.route_report import strict as _route_strict
from nvalchemi_models.models.chi._geometry.lattice_geom import wrap_positions
from nvalchemi_models.models.chi._geometry.tiles.boxes import box_gap_dist, tile_boxes

__all__ = [
    "FUSED_EMBEDDING_LONG_RANGE_FROM_LIST",
    "LONG_RANGE_LIST_MARGIN",
    "ColumnCapacityExceeded",
    "ExternalGeometryStep",
    "ListCapacityExceeded",
    "PeriodicGeometry",
    "StepOutputs",
    "WideCutoffRefused",
    "image_lists",
    "image_lists_live",
    "list_call_rows",
    "list_cutoff_eff",
    "list_width",
    "local_rect_tile_csr",
]

_log = logging.getLogger(__name__)

TILE = 128


# ============================================================================================ outputs, geometry
@dataclass
class StepOutputs:
    """One step's outputs. Direct heads: ``energy (K, S)``, ``forces (N, K, 3)``, ``stress (K, S, 6)`` or ``None``. Gradient heads:
    ``energy (S, K)`` fp64, ``forces (N, 3)`` (-dE/dpos of the owning slot), ``stress (S, 6)`` Voigt or ``None`` (a ``raw_outputs`` call: the
    raw ``dpos`` and the raw embedding virial instead, the caller finishes them)."""

    energy: Tensor
    forces: Tensor | None
    stress: Tensor | None


@dataclass
class PeriodicGeometry:
    """The square geometry dict ``g`` of one periodic system (module docstring keys) plus the true list counts (``(N,)``, for the overflow check)."""

    g: dict[str, Tensor]
    nbr_cnt: Tensor


def list_width(g: dict) -> int:
    """The list width ``C`` of a geometry."""
    return int(g["nbr_dist"].shape[-1])


# ============================================================================================ the tile CSR
# The CuTe rect builder (_kernels/<arch>/tile_csr/kernel/common/tile_csr_rect.py) writes a DENSE (TR x TC) int32 table per call and keeps P3's ballot words in
# shared memory (``P3_WMAX``: TC <= 4096 column tiles = 524,288 columns). Past that bound the problem is cut into (row block) x (column chunk) launches of
# the same kernel (``tile_csr.rect_tile_csr_native_blocked``); the torch builder (the reference the kernel is bitwise to) runs over row blocks of
# <= RECT_TCSR_BLOCK_ENTRIES (rows x columns) tile pairs, packed into ONE compact table (the consumers read ``tile_rowptr`` only; W >= the pair count).
RECT_TCSR_KERNEL_MAX_TC = 4096
RECT_TCSR_KERNEL_MAX_ENTRIES = 1 << 28
RECT_TCSR_BLOCK_ENTRIES = 1 << 24
# BundleUnsupported.code: a kernel-mode CUDA tile-CSR call the installed builder does not take
RECT_TILE_CSR_NOT_NATIVE = "rect_tile_csr_not_native"


def _rect_tile_csr_torch(pos, live, sid, cutoff, n_rows, row_start, tile, boxes_c=None):
    """The torch tile-CSR builder of rows ``[row_start, row_start + n_rows)`` against every column: ``(rowptr (TR + 1,) int64 from 0, packed cols
    (count,) int32)``. ``boxes_c``: the column tile boxes (shared by every row block)."""
    rs = slice(row_start, row_start + n_rows)
    lo_r, hi_r, smin_r, smax_r = tile_boxes(pos[rs], live[rs], sid[rs], tile)
    lo_c, hi_c, smin_c, smax_c = (
        boxes_c if boxes_c is not None else tile_boxes(pos, live, sid, tile)
    )
    dist = box_gap_dist(lo_r[:, None, :], hi_r[:, None, :], lo_c[None, :, :], hi_c[None, :, :])
    share = (smin_r[:, None] <= smax_c[None, :]) & (smin_c[None, :] <= smax_r[:, None])
    keep = share & (dist < float(cutoff))
    rp = torch.zeros(int(lo_r.shape[0]) + 1, dtype=torch.int64, device=pos.device)
    rp[1:] = torch.cumsum(keep.sum(-1), 0)
    cols = keep.nonzero()[:, 1].to(torch.int32)  # row-major: each row's column tiles ascend
    return rp, cols


def local_rect_tile_csr(
    pos: Tensor,
    amask: Tensor,
    sid: Tensor,
    dense_live: Tensor,
    cutoff: float,
    n_rows: int,
    tile: int = TILE,
    row_start: int = 0,
) -> tuple[Tensor, Tensor]:
    """The tile CSR of the dense heads for the ``n_rows`` rows ``[row_start, row_start + n_rows)`` against the ``NC`` columns ``pos``.

    Rows are tiled in 128 consecutive rows (``TR = ceil(n_rows / 128)``), columns in 128 consecutive columns (``TC = ceil(NC / 128)``). A pair (row tile
    a, column tile b) is listed iff both tiles hold a dense-live atom (``amask`` and ``dense_live``) of a common sample AND the plain distance between the
    bounding boxes of those atoms is below ``cutoff`` (``tile_csr.box_gap_dist``). ``tile_rowptr (1, TR + 1)`` int32 starts at 0, entry ``a`` .. ``a + 1``
    delimits row tile ``a``'s column tiles in ``tile_cols``; each row's tiles ascend; ``tile_cols (1, W)`` int32 is -1 padded. ``W = TR * TC`` from the
    CuTe kernel and from the torch builder in one block; a compact ``W`` (the pair count rounded up to the tile, >= one tile) when the torch builder runs in
    row blocks (``TR * TC > RECT_TCSR_BLOCK_ENTRIES``). The square call (rows = columns, ``row_start`` 0) reproduces ``tile_csr_reference`` bitwise.

    ``pos (NC, 3)``, ``amask / sid / dense_live (NC,)``. CUDA tensors run the installed CuTe builder (``tile_csr.rect_tile_csr_native_blocked``, any
    column count); where it does not take the call (no kernel for the arch, a ``row_start`` that is not tile-aligned) the TYPED refusal
    ``BundleUnsupported(code="rect_tile_csr_not_native")`` is raised, never the torch builder behind a kernel-mode call. The torch builder serves CPU
    tensors (the tests' oracle) and ``kernel_impl: reference`` (``tile_csr`` mode ``torch``)."""
    nc = int(pos.shape[0])
    if not 0 < n_rows <= nc - row_start or row_start % tile:
        raise ValueError(
            f"rows [{row_start}, {row_start + n_rows}) outside (0, {nc}] or row_start not a multiple of {tile}"
        )
    tr, tc = -(-n_rows // tile), -(-nc // tile)
    if pos.is_cuda:
        # _kernels/<arch>/tile_csr, bitwise the torch builder; beyond the installed kernel's bound (TC / TR * TC) the problem is cut into
        # (row block) x (column chunk) launches of the SAME kernel (tile_csr.rect_tile_csr_native_blocked); None = not available
        from nvalchemi_models.models.chi._backends.cute.geometry.tile_csr import (
            rect_tile_csr_native_blocked,
        )

        nat = rect_tile_csr_native_blocked(
            pos,
            amask,
            sid,
            dense_live,
            cutoff,
            n_rows,
            row_start,
            tile,
            RECT_TCSR_KERNEL_MAX_TC,
            RECT_TCSR_KERNEL_MAX_ENTRIES,
        )
        if nat is not None:
            return nat
        from nvalchemi_models.models.chi._backends.cute.geometry.tile_csr import _tile_csr_mode

        if (
            _tile_csr_mode() != "torch"
        ):  # kernel mode: the torch row-block builder never serves silently
            raise BundleUnsupported(
                f"the rect tile-CSR kernel did not take the call (rows [{row_start}, {row_start + n_rows}) x {nc} columns, tile {tile}: no kernel "
                "for this arch, or a row_start that is not tile-aligned); no torch builder behind a kernel-mode call",
                RECT_TILE_CSR_NOT_NATIVE,
            )
    dev = pos.device
    live = amask.bool() & (dense_live > 0)
    boxes_c = tile_boxes(pos, live, sid, tile)
    rb = max(1, RECT_TCSR_BLOCK_ENTRIES // max(tc, 1))
    rows_b, cols_b, off = [], [], 0
    for t0 in range(0, tr, rb):
        nr_b = min(rb * tile, n_rows - t0 * tile)
        rp, cl = _rect_tile_csr_torch(
            pos, live, sid, cutoff, nr_b, row_start + t0 * tile, tile, boxes_c
        )
        rows_b.append(rp[1:] + off)
        cols_b.append(cl)
        off += int(rp[-1])
    rowptr = torch.zeros(1, tr + 1, dtype=torch.int32, device=dev)
    rowptr[0, 1:] = torch.cat(rows_b).to(torch.int32)
    w = (
        tr * tc if rb >= tr else max(tile, -(-off // tile) * tile)
    )  # one block: the contract's TR * TC width; blocked: compact
    cols = torch.full((1, w), -1, dtype=torch.int32, device=dev)
    cols[0, :off] = torch.cat(cols_b)
    return rowptr, cols


# ============================================================================================ the image lists
def list_call_rows(device: torch.device, slots: int) -> tuple[int | None, str | None]:
    """``(rows per native list_images call, None)`` on this device, or ``(None, reason)`` when no native build serves (:func:`image_lists` then refuses
    a native request, typed ``owned_lists_not_native``): the arch's ``geom_prep`` row decides (``available``, ``max_slots``, ``max_pack_rows`` = rows per
    call of the ported routes; no cap on Blackwell)."""
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
        Internal,
        device_arch,
        internal_spec,
        native_ok,
    )

    if not native_ok(Internal.GEOM_PREP, device):
        return None, "no native list_images for this device (arch / DSL)"
    spec = internal_spec(Internal.GEOM_PREP, device_arch(device))
    if spec is not None and spec.max_slots is not None and slots > spec.max_slots:
        return (
            None,
            f"slots={slots} exceeds the {spec.arch} limit {spec.max_slots} of the ported list_images routes",
        )
    return (spec.max_pack_rows if spec is not None else None), None


# BundleUnsupported.code: a native image-list build asked for and not available on the device
OWNED_LISTS_NOT_NATIVE = "owned_lists_not_native"


def image_lists(pos, cell_pa, inv_pa, pbc_pa, am32, sid, list_cutoff, slots, row0, nr, native):
    """The image list of rows ``[row0, row0 + nr)`` against ALL atoms: ``native`` -> the ``list_images`` window builder (in calls of at most the arch's
    rows per call, :func:`list_call_rows`); ``native=False`` (asked: a reference pipeline, the tests) -> the torch reference sliced. A native build that
    the device cannot serve (slots above the arch's ``geom_prep`` cap, e.g. 2048 on sm_90 / sm_80, or no native ``list_images``) is the typed refusal
    ``BundleUnsupported(code="owned_lists_not_native")``, never a silent torch build inside a release step."""
    dev, f32, i32 = pos.device, torch.float32, torch.int32
    per_call = None
    if native:
        per_call, why = list_call_rows(dev, slots)
        if why is not None:
            raise BundleUnsupported(
                f"image lists: the native list_images build cannot serve {nr} rows x {slots} slots on {dev}: {why}",
                OWNED_LISTS_NOT_NATIVE,
            )
    if native:
        from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import registry_module

        nd = torch.empty((nr, slots, 3), dtype=f32, device=dev)
        ndist = torch.empty((nr, slots), dtype=f32, device=dev)
        ncol = torch.empty((nr, slots), dtype=i32, device=dev)
        cnt = torch.empty((nr,), dtype=i32, device=dev)
        run = registry_module("list_images", dev).run
        step = nr if per_call is None else int(per_call)
        for b0 in range(
            0, nr, max(1, step)
        ):  # contiguous row blocks of the (nr, ...) outputs: one call each
            nb = min(step, nr - b0)
            run(pos, cell_pa, inv_pa, pbc_pa, am32, sid, float(list_cutoff), slots, int(row0) + b0, nb,
                nd[b0 : b0 + nb], ndist[b0 : b0 + nb], ncol[b0 : b0 + nb], cnt[b0 : b0 + nb])  # fmt: skip
        return nd, ndist, ncol, cnt
    nd, ndist, ncol, cnt = lattice_neighbors_reference(
        pos[None],
        cell_pa[None],
        inv_pa[None],
        pbc_pa[None],
        am32[None].to(pos.dtype),
        sid[None],
        slots,
        float(list_cutoff),
    )
    sl = slice(row0, row0 + nr)
    return nd[0, sl], ndist[0, sl], ncol[0, sl], cnt[0, sl]


LIST_BUILD_BLOCK_ROWS = 262144  # rows per native list build call of a live-capacity geometry: the slot-wide scratch is bounded by the block


def image_lists_live(
    pos,
    cell_pa,
    inv_pa,
    pbc_pa,
    am32,
    sid,
    list_cutoff,
    slots,
    row0,
    nr,
    native,
    live_capacity,
    live_margin=0,
    cols_only=False,
):
    """:func:`image_lists` and, with ``live_capacity``, the shrink of ``C`` to the live maximum (+ ``live_margin`` slots of headroom) rounded up to 32 (one
    host sync per block). Native and above :data:`LIST_BUILD_BLOCK_ROWS` rows the lists are built per row block into a slot-wide scratch and kept at the
    block's live width, then assembled at the overall one (dead slots: disp 0, dist ``2 cutoff``, col 0 -- the builder's own padding): the ``(NR, slots)``
    slot-wide arrays (20 B per slot and row) never exist. With ``cols_only`` only the column indices are kept and ``nd`` / ``ndist`` come back as
    ``None`` (a caller that needs just the columns avoids 16 B per slot and row). Returns ``(nd, ndist, ncol, cnt, C)``."""

    def width(cnt):
        return min(
            slots, max(32, -(-(int(cnt.clamp(max=slots).max()) + int(live_margin)) // 32) * 32)
        )

    if not (live_capacity and native and nr > LIST_BUILD_BLOCK_ROWS):
        nd, ndist, ncol, cnt = image_lists(
            pos, cell_pa, inv_pa, pbc_pa, am32, sid, list_cutoff, slots, row0, nr, native
        )
        if cols_only:
            nd = ndist = None
        if live_capacity:
            c = width(cnt)
            if c < slots:
                ncol = ncol[:, :c].contiguous()
                if not cols_only:
                    nd, ndist = nd[:, :c].contiguous(), ndist[:, :c].contiguous()
            return nd, ndist, ncol, cnt, c
        return nd, ndist, ncol, cnt, slots
    # two passes over the row blocks: the live width of every block first (scratch only), then each block built again straight into the final arrays at
    # the overall width -- no set of compacted blocks alive next to the assembled arrays. The second pass reproduces the first bit for bit (a
    # deterministic builder), so the result equals the one-pass assembly.
    dev = pos.device
    far = float(torch.tensor(2.0 * float(list_cutoff), dtype=torch.float32))
    spans = [
        (b0, min(LIST_BUILD_BLOCK_ROWS, nr - b0)) for b0 in range(0, nr, LIST_BUILD_BLOCK_ROWS)
    ]
    c_all = 0
    for b0, nb in spans:
        _, _, _, bcnt = image_lists(
            pos, cell_pa, inv_pa, pbc_pa, am32, sid, list_cutoff, slots, row0 + b0, nb, native
        )
        c_all = max(c_all, width(bcnt))
    nd = None if cols_only else torch.zeros((nr, c_all, 3), dtype=torch.float32, device=dev)
    ndist = None if cols_only else torch.full((nr, c_all), far, dtype=torch.float32, device=dev)
    ncol = torch.zeros((nr, c_all), dtype=torch.int32, device=dev)
    cnts = []
    for b0, nb in spans:
        bd, bdist, bcol, bcnt = image_lists(
            pos, cell_pa, inv_pa, pbc_pa, am32, sid, list_cutoff, slots, row0 + b0, nb, native
        )
        c = width(bcnt)
        rs = slice(b0, b0 + nb)
        if not cols_only:
            nd[rs, :c] = bd[:, :c]
            ndist[rs, :c] = bdist[:, :c]
        ncol[rs, :c] = bcol[:, :c]
        cnts.append(bcnt)
        del bd, bdist, bcol
    return nd, ndist, ncol, torch.cat(cnts), c_all


# ============================================================================================ cutoffs, refusals, small helpers
_LONG_RANGE_CUTOFF_CACHE: dict = {}


def _long_range_cutoffs(w: dict) -> list[float]:
    """The clamped cutoffs of the embedding groups past 0 (``env_params[g, 0]``), read to the host ONCE per table (keyed on the tensor's storage and version: a host sync
    only on the first call or after the table changed, never inside a CUDA-graph capture that follows an eager warm-up)."""
    ep = w["env_params"]
    key = (ep.data_ptr(), ep._version, tuple(ep.shape))
    capturing = ep.is_cuda and torch.cuda.is_current_stream_capturing()
    hit = _LONG_RANGE_CUTOFF_CACHE.get(key) if capturing else None
    cuts = (
        hit[1] if (hit is not None and hit[0] is ep) else None
    )  # identity: under capture too a new table can reuse a freed one's address
    if cuts is None:
        # eager: always read (one small host sync per call). A cache hit outside capture can be STALE: a new table allocated at a freed one's address
        # has the same (data_ptr, version 0, shape).
        if len(_LONG_RANGE_CUTOFF_CACHE) > 16:
            _LONG_RANGE_CUTOFF_CACHE.clear()
        cuts = [float(c) for c in ep[1:, 0].tolist()]
        _LONG_RANGE_CUTOFF_CACHE[key] = (ep, cuts)
    return cuts


LONG_RANGE_LIST_MARGIN = 0.01  # A above the widest wide-group clamped cutoff: the list holds every pair the group sums, strictly inside


def list_cutoff_eff(pipe) -> float:
    """The cutoff the periodic dense step builds its image list at: the spec's list cutoff, or, when a wide embedding group's learned clamped cutoff lies
    at or above it (for example a learned cutoff of 6.244 A over the 6.0 A list), that cutoff plus :data:`LONG_RANGE_LIST_MARGIN`, so the wide group's list math
    (the shortcut) stays exact. The list-attention heads keep the spec cutoff (their own gate / envelope is zero for the extra slots). Equal to the spec
    cutoff for every other model: their lists and results are unchanged."""
    base = float(pipe.layers[0].list_cutoff)
    cuts = [c for c in _long_range_cutoffs(pipe.embedding_w) if math.isfinite(c)]
    top = max(cuts, default=0.0)
    return base if top < base else top + LONG_RANGE_LIST_MARGIN


# BundleUnsupported.code: the FUSED_EMBEDDING rows refused ``fused_embedding_long_range_from_list`` on a native CUDA call: never the ``long_range_via_list`` torch shortcut.
# One code for the direct and the gradient embedding of the periodic dense route (``periodic_dense`` re-exports it).
FUSED_EMBEDDING_LONG_RANGE_FROM_LIST = "fused_embedding_long_range_from_list"


class ListCapacityExceeded(RuntimeError):
    """A row has more images within the list cutoff than the list capacity ``slots``: the builder would keep the first ``slots`` and drop the rest (a
    silently wrong energy / force). Raised, never truncated; the periodic dense session grows ``slots`` and retries."""

    def __init__(self, count: int, slots: int) -> None:
        super().__init__(
            f"a row has {count} images within the list cutoff, more than the list capacity slots={slots}: raise PeriodicDenseStep(slots=...)"
        )
        self.count, self.slots = int(count), int(slots)


class ColumnCapacityExceeded(Refusal, RuntimeError):
    """The attention column count is beyond the kernels' validated range (``list_fused_attention.list_cols_limit``, the one source of the bound),
    refused before any launch. A :class:`~.route_report.Refusal` (``code="column_capacity"``)."""

    def __init__(self, cols: int, limit: int, what: str) -> None:
        super().__init__(
            f"{cols} attention columns > {limit} ({what}): beyond the attention kernels' validated range",
            code="column_capacity", entry="ExternalGeometryStep", bound="columns", need=float(cols), limit=float(limit),
        )  # fmt: skip
        self.cols, self.limit = int(cols), int(limit)


class WideCutoffRefused(Refusal, NotImplementedError):
    """The wide (dense) embedding group is live for this dataset and the wide-group shortcut (the group as list math over the image list) is not admitted:
    a wide clamped cutoff that is not finite and strictly below the list cutoff (:func:`list_cutoff_eff` lifts the list above every FINITE wide cutoff, so
    only a non-finite one reaches here). A :class:`~.route_report.Refusal` (``code="wide_cutoff_nonfinite"``), recorded by ``record_refusal`` before it is
    raised; a ``NotImplementedError``."""

    def __init__(self, cutoffs, list_cutoff, *, entry: str = "ExternalGeometryStep") -> None:
        super().__init__(
            f"the wide embedding group is live and not admitted by the wide-group shortcut (every wide clamped cutoff must be finite and < the list "
            f"cutoff {list_cutoff} A; wide cutoffs {list(cutoffs)} A)",
            code="wide_cutoff_nonfinite", entry=entry, cutoffs=list(cutoffs), list_cutoff=list_cutoff,
        )  # fmt: skip


def _refuse_long_range_cutoff(w: dict, list_cutoff) -> None:
    """Record and raise :class:`WideCutoffRefused` (the wide group is live and the shortcut is not admitted)."""
    exc = WideCutoffRefused(_long_range_cutoffs(w), list_cutoff)
    record_refusal(exc)
    raise exc


def _ds1(dataset_id: Tensor) -> Tensor:
    """The one-sample ``(1,)`` dataset id, the SAME tensor object when it already is one: the embedding's capture-time group-mask check
    (``embedding._groups_past_0_live_for``) finds the eager warm-up's cached answer by tensor identity, and a fresh ``reshape(1)`` view per call is a new
    object (a graphed gradient step raised at its first captured call)."""
    return (
        dataset_id if (dataset_id.dim() == 1 and dataset_id.numel() == 1) else dataset_id.reshape(1)
    )


def _sid64(P) -> Tensor:
    """The rows' int64 sample ids: a caller's persistent buffer (``P.owned_sid64``, CapturedTableStep) or a cast."""
    s64 = getattr(P, "owned_sid64", None)
    return s64 if s64 is not None else P.owned_sid.to(torch.int64).contiguous()


def _wrapped(pos: Tensor, cell: Tensor, pbc: Tensor) -> Tensor:
    """``pos`` translated by lattice vectors into the home cell in fp64 (an internal copy; ``lattice_geom.wrap_positions``): a one-shot step builds its whole
    geometry from it, so the fp32 list builders never see ``|x|`` of many cells. A non-periodic system (``pbc`` all False) is returned as is."""
    if not bool(pbc.any()):
        return pos
    return wrap_positions(pos, cell.to(pos.device).reshape(3, 3), pbc.to(pos.device).reshape(3))


# ============================================================================================ the step
class ExternalGeometryStep:
    """Embedding -> layer stack -> head (and, for a gradient head, the backward chain) of ONE system over a geometry its subclass builds
    (:class:`PeriodicGeometry`; module docstring). The subclass (``periodic_dense.PeriodicDenseStep``) prepares the call (``P``: ``geo``, ``nr``,
    ``owned_pos`` / ``owned_z`` / ``owned_sid`` of the rows, optional persistent buffers of a captured caller) and provides ``_long_range_shortcut``.

    ``slots``: the list capacity; ``live_capacity``: lists / arenas at the live neighbour maximum (a multiple of 32), not the padded ``slots``.
    ``grad_save`` (gradient heads): ``full`` keeps every layer's saved set; ``recompute`` keeps only each layer's input and re-runs the layer forward in
    the backward (``grad_full_layers`` = k keeps full sets for the last k layers); ``auto`` = ``full`` where the saved state + workspace fit the
    workspace budget, else ``recompute`` (over budget either way: the typed ``MemoryBudgetExceeded``; ``layer.resolve_save``)."""

    def __init__(
        self,
        pipe,
        *,
        slots: int = 256,
        grad_save: str | None = None,
        grad_full_layers: int = 0,
        live_capacity: bool = True,
    ) -> None:
        if grad_save not in (None, "full", "recompute", "auto"):
            raise ValueError("grad_save must be 'full', 'recompute' or 'auto'")
        self.grad_save, self.grad_full_layers = grad_save or "full", int(grad_full_layers)
        self.route_report = RouteReport(
            "periodic_dense_step", getattr(pipe, "device", None)
        )  # per-call route / fallback report (route_report.py); an unexpected fallback on a CUDA step raises (strict)
        self.live_capacity = bool(live_capacity)
        self._emb_plans: dict = {}
        self._live_sess: dict = {}  # role -> the layer session of the last call (``_session``)
        # CUDA-graph pins (``periodic_dense.CapturedTableStep``): a graph captured on this step bakes in the layer-session arena and the
        # gradient workspaces it ran on; ``_pins`` counts the captures holding each (``("sess", id)`` / ``(dict name, key)``) and the
        # bucket-change eviction (``_session``, ``_ws_get``) skips pinned entries. ``_pin_rec``: the set a capture in progress records into.
        self._pins: dict = {}
        self._pinned_sess: dict = {}  # id -> pinned session (dropped when its last pin goes, unless it is the live one)
        self._pin_rec: set | None = None
        self._voigt_idx = torch.tensor(
            [0, 4, 8, 5, 2, 1], device=pipe.device
        )  # a device index: a python-list index copies host -> device (not capturable)
        self._emb_ws: dict = {}
        self.slots_eff = int(slots)
        self.pipe, self.slots = pipe, int(slots)
        self.bundle = LayerBundle(
            pipe.precision,
            pipe.spec,
            pipe.consts,
            weights=pipe.layers,
            arch=pipe.arch,
            native=pipe.native,
            device=pipe.device,
            # the pipeline's budget (OptimizedOptions.workspace_budget_mb; None: half the device memory, the layer plan's default)
            workspace_budget_mb=getattr(pipe, "workspace_budget_mb", None),
        )

    def _long_range_shortcut(self, pbc: Tensor) -> bool:
        """Whether the wide embedding group runs as the list group's math over the image list for this cell (the subclass's rule)."""
        raise NotImplementedError

    def _check_columns(self, n_cols: int, dense: bool, will_backward: bool = False) -> None:
        """Refuse a column count outside the attention kernels' validated range BEFORE any launch: the bound is
        ``list_fused_attention.list_cols_limit`` (the one source; dense-live forwards capped, list-only forwards unlimited, backwards at their validated
        counts). Eager only: a captured step replays the shapes its eager preparation already checked."""
        from nvalchemi_models.models.chi._backends.cute.attention.list_attention import (
            list_cols_limit,
        )

        prec = "bf16" if self.pipe.precision.value == "default" else "six_term"
        lim = list_cols_limit(prec, will_backward, bool(dense))
        if lim is None:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        if int(n_cols) > lim:
            what = f"the {prec} reach {'forward + backward' if will_backward else 'forward'}{' with dense heads live' if dense else ''}"
            raise ColumnCapacityExceeded(int(n_cols), lim, what)

    def _resolve_save(self, bucket: dict) -> str:
        """The gradient session's save mode (``layer.resolve_save``, the layer planner's own rule) from this step's saved-state need and budget for
        ``bucket``, memoised per (mode, bucket) on this step object: a later change of the workspace budget on the SAME step does not re-resolve (build a
        new step). A captured call re-uses the mode its eager warm-up resolved."""
        asked = self.grad_save
        key = (asked, *sorted(bucket.items()))
        memo = self.__dict__.setdefault("_resolved_save", {})
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            if key not in memo:
                raise RuntimeError(
                    "gradient step captured before its save mode was resolved (run one eager call first)"
                )
            return memo[key]
        if key not in memo:
            memo[key] = resolve_save(asked, self._save_needs(bucket)).value
        return memo[key]

    def _save_needs(self, bucket: dict) -> SaveNeeds:
        """This step's needs for ``bucket``, memoised per bucket (host-only plan sizing)."""
        key = tuple(sorted(bucket.items()))
        memo = self.__dict__.setdefault("_save_needs_memo", {})
        if key not in memo:
            memo[key] = self.bundle.save_needs(
                **bucket,
                **({"full_layers": self.grad_full_layers} if self.grad_full_layers else {}),
            )
        return memo[key]

    def _check_lists(self, geo: PeriodicGeometry) -> None:
        """After every list build: record the built width (``slots_eff``) and refuse a truncated list -- a row counting more images than ``slots`` raises
        :class:`ListCapacityExceeded` (one host read; ``list_cnt_max`` keeps the count). A captured step cannot host-read and skips the check (its eager
        warm-up call ran it)."""
        self.slots_eff = list_width(geo.g)
        cnt = geo.nbr_cnt
        if cnt.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        t = (cnt.max() if cnt.numel() else cnt.new_zeros(())).reshape(1).to(torch.long)
        self.list_cnt_max = int(t[0])
        if self.list_cnt_max > int(self.slots):
            raise ListCapacityExceeded(self.list_cnt_max, int(self.slots))

    def close(self) -> None:
        """Free the step's device state now: every layer-session arena (breaking the plans' arena-view cycles, which would otherwise keep a discarded
        step's arenas allocated until a cyclic GC) and the embedding workspaces. The step stays usable (the next call re-plans). Also run when the
        step is collected."""
        self.bundle.release()
        self._live_sess.clear()
        self._emb_ws.clear()
        self.__dict__.get("_pins", {}).clear()
        self.__dict__.get("_pinned_sess", {}).clear()

    def __del__(self) -> None:
        # interpreter teardown: module globals (``torch``, ...) may already be None, so no module-level name is read here
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110
            pass

    def _session(self, role: str, **kw):
        """The layer session of this call; the previous one of the same ``role`` is dropped when the bucket changed (a new row count or list width), so
        a per-step driver does not keep one arena per bucket. Not under capture: a captured graph keeps its arena."""
        prev = self._live_sess.get(role)
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if prev is not None and not capturing and not self.bundle.has_session(**kw):
            # a new bucket: drop the previous arena BEFORE allocating the new one (after it, both were alive at once: +1 arena); a session a captured
            # graph runs on stays
            if ("sess", id(prev)) not in self._pins:
                self.bundle.drop(prev)
            prev = None
            self._live_sess.pop(role, None)
        sess = self.bundle.session(**kw)
        with self.route_report.active():  # a layer stage on its torch reference is reported (refused on a CUDA kernel call: route_report.strict)
            for pl in (getattr(sess, "fwd_plan", None), getattr(sess, "bwd_plan", None)):
                if pl is not None:
                    note_plan_stages(f"step_{role}", pl, getattr(self.pipe, "device", None))
        if (
            prev is not None
            and prev is not sess
            and not capturing
            and ("sess", id(prev)) not in self._pins
        ):
            self.bundle.drop(prev)
        self._live_sess[role] = sess
        if self._pin_rec is not None:
            self._pin_rec.add(("sess", id(sess)))
            self._pinned_sess[id(sess)] = sess
        return sess

    def _ws_get(self, name: str, key, build, keep: int):
        """The workspace ``key`` of the dict ``name`` (built on a miss); a miss with ``keep`` or more entries first evicts the UNPINNED ones."""
        ws = self.__dict__.setdefault(name, {})
        hit = ws.get(key)
        if hit is None:
            if len(ws) >= keep:
                for k in [k for k in ws if (name, k) not in self._pins]:
                    del ws[k]
            hit = ws[key] = build()
        if self._pin_rec is not None:
            self._pin_rec.add((name, key))
        return hit

    def pin(self, keys: set) -> None:
        """A captured graph runs on these sessions / workspaces (``_pin_rec`` of its capture): keep them until :meth:`unpin`."""
        for k in keys:
            self._pins[k] = self._pins.get(k, 0) + 1

    def unpin(self, keys: set) -> None:
        """The graph that pinned ``keys`` is destroyed: release its pins; a session nobody pins and no role holds is dropped now."""
        live = {id(s) for s in self._live_sess.values()}
        for k in keys:
            c = self._pins.get(k, 0) - 1
            if c > 0:
                self._pins[k] = c
                continue
            self._pins.pop(k, None)
            if k[0] == "sess":
                sess = self._pinned_sess.pop(k[1], None)
                if sess is not None and k[1] not in live:
                    self.bundle.drop(sess)

    def route_summary(self) -> dict:
        """What this step reported: unexpected fallbacks (counted per reason; they raise unless the run is an explicit reference run), by-design routes with their
        reason, refusals, and the process-global kernel route counters (``route_report.RouteReport.summary``)."""
        return self.route_report.summary()

    # ------------------------------------------------------------------------------------------------------------------ direct heads
    def _forward(
        self, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> StepOutputs:
        """Direct heads, from a PREPARED call ``P`` (class docstring) to the outputs, inside this step's route report."""
        with self.route_report.active():
            return self._forward_impl(P, cell, pbc, dataset_id, charge, spin)

    def _forward_impl(
        self, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> StepOutputs:
        spec, dev = self.pipe.spec, self.pipe.device
        geo, nr = P.geo, P.nr
        self._check_columns(nr, True)  # the key columns are the rows; the dense heads are live
        # ---- embedding of the rows from the geometry
        x0 = self._embed(
            geo.g, P.owned_pos, P.owned_z, P.owned_sid, cell, pbc, dataset_id, charge, spin
        )
        self._emb_ws.clear()
        # ---- layers
        sess = self._session(
            "fwd", rows=nr, packs=1, samples=1, slots=self.slots_eff, dense_dead=False, cols=0
        )
        rt = sess.fwd_plan.runtime
        rt.row0 = 0
        g = sess.geom(geo.g)
        layers = spec.layers
        bufs = [torch.empty(nr, spec.hidden, device=dev) for _ in range(layers)]
        xn_last = torch.empty(nr, spec.hidden, device=dev)
        prev = None
        for layer in range(layers):
            last = layer == layers - 1
            dag, _, prev = sess.fwd_dag(
                layer, x0 if layer == 0 else bufs[layer - 1], g, bufs[layer] if last else None, xn_last if last else None, prev=prev, x_next=bufs[layer]
            )  # fmt: skip
            dag.run()
        x_last = bufs[-1]
        # ---- head
        energy, forces, s_c = self._head(x_last, P.owned_sid, P.owned_z, dataset_id)
        stress = self._pool_stress([(s_c, (P.owned_sid >= 0).sum(dtype=torch.float64))], dataset_id)
        return StepOutputs(energy, forces, stress)

    def _long_range_fused_embedding_options(self, opts: dict, m: int) -> dict | None:
        """The direct embedding's options with the wide group inside the FUSED FUSED_EMBEDDING forward (``fused_embedding_long_range_from_list``: groups past 0 summed over the same image
        list with their own grid / widths / envelope -- the shortcut's math, exact while every wide clamped cutoff is inside the list cutoff, which
        ``_long_range_shortcut`` admitted), instead of the unfused ``long_range_via_list`` route whose readout is torch glue. ``None`` when the FUSED_EMBEDDING forward row refuses
        this shape / arch (plan-time ``ValueError``): the shortcut then serves, logged; a strict release raises (the shortcut is a torch path)."""
        pipe = self.pipe
        alt = {k: v for k, v in opts.items() if k != "long_range_via_list"} | {
            "fused_embedding": True,
            "fused_embedding_long_range_from_list": True,
        }
        try:
            embedding_fwd_plan(
                pipe.spec, pipe.precision, pipe.arch, rows=m, packs=1, samples=1, slots=self.slots_eff, want_saved=False,
                device=pipe.device, **alt,
            )  # fmt: skip
        except ValueError as exc:
            if _route_strict(getattr(pipe, "device", None)):
                # a typed plan refusal (the runtime maps it to RuntimeRefused(code=fused_embedding_long_range_from_list)), as the gradient embedding raises for the
                # same rows; a bare RuntimeError escaped predict untyped
                raise BundleUnsupported(
                    f"the FUSED_EMBEDDING rows refused long_range_from_list ({exc}); no torch fallback: the long_range_via_list torch shortcut would serve "
                    "(run the torch reference explicitly: kernel_impl='reference')",
                    FUSED_EMBEDDING_LONG_RANGE_FROM_LIST,
                ) from exc
            _log.warning(
                "periodic dense embedding: FUSED_EMBEDDING long_range_from_list refused (%s): the long_range_via_list shortcut serves",
                exc,
            )
            return None
        return alt

    def _embedding_options(self) -> dict:
        """The embedding plan options of this step: the embedding kernels' list cutoff = the list's own (:func:`list_cutoff_eff`; the spec value, and the
        options untouched, unless a wide group's cutoff is at or past it)."""
        opts = dict(self.pipe._embedding_options())
        lc = list_cutoff_eff(self.pipe)
        if lc != float(self.pipe.layers[0].list_cutoff):
            opts["list_cutoff"] = lc
        return opts

    def _embed(
        self, geo_g, pos_rows, z_rows, sid_rows, cell, pbc, dataset_id, charge, spin
    ) -> Tensor:
        pipe, dev = self.pipe, self.pipe.device
        nr = int(pos_rows.shape[0])
        m = max(16, -(-nr // 16) * 16)
        pad = m - nr
        from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
            _groups_past_0_live_for,
        )

        gmt = pipe.embedding_w["dataset_embed_group_mask"]
        wide = gmt.shape[-1] > 1 and _groups_past_0_live_for(
            gmt, dataset_id
        )  # capture-safe (cached under capture)
        shortcut = wide and self._long_range_shortcut(
            pbc
        )  # the wide group as list math over the image list
        if wide and not shortcut:  # a non-finite wide cutoff
            _refuse_long_range_cutoff(pipe.embedding_w, list_cutoff_eff(pipe))

        def padded(t, fill=0):
            return (
                torch.cat([t, torch.full((pad, *t.shape[1:]), fill, dtype=t.dtype, device=dev)])
                if pad
                else t
            )

        inp = EmbeddingFwdInputs(
            pos=padded(pos_rows.float())[None].contiguous(), cell=cell.float()[None].contiguous(), pbc=pbc.bool()[None].contiguous(),
            atomic_numbers=padded(z_rows)[None].contiguous(), sample_id=padded(sid_rows.to(torch.int64), -1)[None].contiguous(),
            dataset_id=_ds1(dataset_id), charge=torch.zeros(1, device=dev) if charge is None else charge.reshape(1),
            spin=torch.ones(1, device=dev) if spin is None else spin.reshape(1),
        )  # fmt: skip
        key = (m, self.slots_eff, shortcut)
        plan = self._emb_plans.get(
            key
        )  # one plan per (rows, width, shortcut): planning is host work
        if plan is None:
            opts = self._embedding_options()
            fused_embedding_opts = (
                self._long_range_fused_embedding_options(opts, m) if shortcut else None
            )
            if (
                fused_embedding_opts is not None
            ):  # the wide group inside the fused FUSED_EMBEDDING rows: moments + readout + norm in one bundle call, no torch ops
                opts = fused_embedding_opts
            elif shortcut:  # the fused FUSED_EMBEDDING forward takes the square group-1 geometry: the wide group runs as list math (moments + readout)
                opts["fused_embedding"] = False
                self.route_report.note_by_design("embedding.fused_embedding_off.wide_shortcut")
                opts["long_range_via_list"] = True
            plan = self._emb_plans[key] = embedding_fwd_plan(
                pipe.spec, pipe.precision, pipe.arch, rows=m, packs=1, samples=1, slots=self.slots_eff, want_saved=False, device=dev,
                **opts,
            )  # fmt: skip
            self.route_report.note_plan(
                "embedding", plan, fused_embedding_requested=bool(opts.get("fused_embedding", True))
            )
        pg = {k: geo_g[k] for k in ("nbr_disp", "nbr_dist", "nbr_col")}
        for k in pg:
            v = pg[k]
            pg[k] = (
                torch.cat([v, torch.zeros(1, pad, *v.shape[2:], dtype=v.dtype, device=dev)], 1)
                if pad
                else v
            )
        am = geo_g["amask"]
        pg["amask"] = (
            torch.cat([am, torch.zeros(1, pad, dtype=am.dtype, device=dev)], 1) if pad else am
        )
        hmr = geo_g["head_mask"]
        pg["head_mask"] = (
            torch.cat([hmr, torch.zeros(1, pad, hmr.shape[-1], device=dev)], 1) if pad else hmr
        )
        pg["pos"], pg["sid"] = inp.pos, inp.sample_id.to(torch.int32)
        ws = self._emb_ws.get(
            key
        )  # the arena / outputs of this call (dropped after the embedding: no resident workspace)
        if ws is None:
            self._emb_ws.clear()
            ws = self._emb_ws[key] = (embedding_arena(plan, dev), embedding_fwd_outputs(plan, dev))
        arena, outs = ws
        embedding_fwd_dag(plan, inp, outs, pipe.embedding_w, arena, external_geom=pg).run()
        return outs.x0.reshape(m, -1)[:nr].clone()

    def _head(self, x: Tensor, sid: Tensor, z: Tensor, dataset_id: Tensor):
        pipe, dev = self.pipe, self.pipe.device
        nr = int(x.shape[0])
        plan = head_fwd_plan(pipe.spec, pipe.precision, pipe.arch, rows=nr, packs=1, samples=1)
        self.route_report.note_plan("head", plan)
        outs = head_outputs_alloc(plan, dev)
        arena = make_arena(plan, dev) if plan.route != "reference" else None
        head_fwd_run(
            plan,
            HeadFwdInputs(x.contiguous(), sid.to(torch.int64)[None], z[None], _ds1(dataset_id)),
            outs,
            pipe.head_w,
            arena,
        )
        return (
            outs.energy.clone(),
            (outs.forces[0].clone() if outs.forces is not None else None),
            (outs.stress.clone() if outs.stress is not None else None),
        )

    def _pool_stress(self, parts: list, dataset_id: Tensor) -> Tensor | None:
        """The direct head's stress over the whole system from the per-call head outputs ``[(stress (K, 1, 6), live atom count)]``. The head reports
        ``undo(mean over its atoms of the raw output)`` (``undo`` = optional ``sinh``, then ``* std + mean`` of the sample's dataset), so the calls are
        brought back to the raw mean, averaged with their live-atom counts and undone once: exact for the linear and the arcsinh transform alike."""
        if not parts or parts[0][0] is None:
            return None
        w = self.pipe.head_w
        d = dataset_id.reshape(-1)[:1].long()
        mu = w.s_mean32[:, d].unsqueeze(-1).to(parts[0][0].device)  # (K, 1, 1)
        sg = w.s_std32[:, d].unsqueeze(-1).to(parts[0][0].device)
        arc = w.s_transform == "arcsinh"
        acc = torch.zeros_like(parts[0][0], dtype=torch.float64)
        cnt = torch.zeros(1, dtype=torch.float64, device=acc.device)
        for st, nat in parts:
            raw = (st - mu) / sg
            raw = torch.asinh(raw) if arc else raw
            acc += raw.double() * nat
            cnt += nat
        raw = (acc / cnt.clamp_min(1.0)).float()
        out = (torch.sinh(raw) if arc else raw) * sg + mu
        return out.masked_fill(cnt == 0, 0.0)

    # ------------------------------------------------------------------------------------------------------------------ gradient heads
    def _grad_embedding_ws(self, m: int, eopts: dict):
        """The gradient step's embedding forward ``(plan, arena, outputs)`` for ``m`` rows at the current list width, built ONCE per (rows, width,
        options) and reused (a plan owns its arena for its life; no per-call workspace allocation / zero-fill, and a caller may build its geometry
        straight into ``outputs.geom`` -- the external-geometry copy then skips: destination passing)."""
        pipe, dev = self.pipe, self.pipe.device
        key = (int(m), int(self.slots_eff), repr(sorted(eopts.items())))

        def build():
            plan = embedding_fwd_plan(
                pipe.spec, pipe.precision, pipe.arch, rows=m, packs=1, samples=1, slots=self.slots_eff, want_saved=True,
                device=dev, **eopts,
            )  # fmt: skip
            return plan, embedding_arena(plan, dev), embedding_fwd_outputs(plan, dev)

        return self._ws_get("_grad_emb_ws", key, build, 4)

    def _grad_embedding_options(self, dataset_id: Tensor) -> dict:
        """The embedding plan options of the gradient step: with the wide group live the plan takes ``long_range_via_list`` and the unfused moments route (the
        fused FUSED_EMBEDDING rows are square-group-1); the subclass may move the wide group into the fused FUSED_EMBEDDING rows (``fused_embedding_long_range_from_list``)."""
        from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
            _groups_past_0_live_for,
        )

        opts = self._embedding_options()
        gmt = self.pipe.embedding_w["dataset_embed_group_mask"]
        if gmt.shape[-1] > 1 and _groups_past_0_live_for(gmt, dataset_id):
            opts["fused_embedding"] = False
            opts["long_range_via_list"] = True
            self.route_report.note_by_design("embedding.fused_embedding_off.wide_shortcut")
        return opts

    def _forward_grad(
        self, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> StepOutputs:
        """Gradient heads, from a PREPARED call ``P`` (class docstring) to the outputs, inside this step's route report."""
        with self.route_report.active():
            return self._forward_grad_impl(P, cell, pbc, dataset_id, charge, spin)

    def _forward_grad_impl(
        self, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> StepOutputs:
        """Forward with the saved sets, the head's unit seed, the reverse layer chain, the layer-0 input-norm backward and the embedding backward.
        ``P.raw_outputs`` (CapturedTableStep): the outputs are the raw ``dpos`` and the raw embedding virial (the caller finishes forces / stress)."""
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        geo, nr = P.geo, P.nr
        self._check_columns(nr, True, will_backward=True)
        w = pipe.embedding_w
        # ---- embedding forward with the saved state
        m = nr  # nr is a multiple of 128
        inp = EmbeddingFwdInputs(
            pos=P.owned_pos[None].float().contiguous(), cell=cell.float()[None].contiguous(), pbc=pbc.bool()[None].contiguous(),
            atomic_numbers=P.owned_z[None].contiguous(), sample_id=_sid64(P)[None], dataset_id=_ds1(dataset_id),
            charge=torch.zeros(1, device=dev) if charge is None else charge.reshape(1), spin=torch.ones(1, device=dev) if spin is None else spin.reshape(1),
        )  # fmt: skip
        eopts = self._grad_embedding_options(dataset_id)
        eplan, earena, eouts = self._grad_embedding_ws(m, eopts)
        self.route_report.note_plan(
            "embedding", eplan, fused_embedding_requested=bool(eopts.get("fused_embedding", True))
        )
        pg = {k: geo.g[k] for k in ("nbr_disp", "nbr_dist", "amask", "head_mask", "nbr_col")}
        sid32 = getattr(
            P, "owned_sid32", None
        )  # a caller's int32 sid (CapturedTableStep: the plan's own geom buffer, no copy)
        pg["pos"], pg["sid"] = (
            inp.pos,
            (sid32 if sid32 is not None else inp.sample_id.to(torch.int32)),
        )
        pg["static_tail"] = bool(getattr(P, "emb_static_tail", False))
        pg["glue"] = getattr(P, "emb_glue", None)
        embedding_fwd_dag(eplan, inp, eouts, w, earena, external_geom=pg).run()
        x0 = eouts.x0.reshape(m, -1)
        # ---- layers forward (saved sets)
        bucket = {"rows": nr, "packs": 1, "samples": 1, "slots": self.slots_eff, "dense_dead": False, "cols": 0}  # fmt: skip
        save = self._resolve_save(bucket)
        sess = self._session(
            "grad",
            gradient=True,
            save=save,
            **bucket,
            **(
                {"full_layers": self.grad_full_layers}
                if save == "recompute" and self.grad_full_layers
                else {}
            ),
        )
        if self.grad_save == "auto" and (nr, sess.fwd_plan.resolved_save) != getattr(
            self, "_auto_save_logged", None
        ):
            self._auto_save_logged = (nr, sess.fwd_plan.resolved_save)
            _log.info(
                "gradient step: grad_save=auto resolved to %s at %d rows",
                sess.fwd_plan.resolved_save.value,
                nr,
            )
        rt, rtb = sess.fwd_plan.runtime, sess.bwd_plan.runtime
        rt.row0 = rtb.row0 = 0
        g = sess.geom(geo.g)
        layers = spec.layers
        bufs = [torch.empty(nr, spec.hidden, device=dev) for _ in range(layers)]
        xn_last = torch.empty(nr, spec.hidden, device=dev)
        saved, prev = [], None
        for layer in range(layers):
            last = layer == layers - 1
            dag, sv, prev = sess.fwd_dag(layer, x0 if layer == 0 else bufs[layer - 1], g, bufs[layer] if last else None, xn_last if last else None, prev=prev, x_next=bufs[layer])  # fmt: skip
            dag.run()
            saved.append(sv)
        x_last = bufs[-1]

        # ---- head with the unit seed dE/dx_last (the owning slot)
        def _head_ws():  # one head plan / outputs / arena per row count (no per-call allocation)
            plan = head_fwd_plan(
                spec, pipe.precision, pipe.arch, rows=nr, packs=1, samples=1, want_saved=True
            )
            return (
                plan,
                head_outputs_alloc(plan, dev),
                make_arena(plan, dev) if plan.route != "reference" else None,
            )

        hplan, houts, harena = self._ws_get("_grad_head_ws", nr, _head_ws, 1)
        self.route_report.note_plan("head", hplan)
        head_fwd_run(
            hplan,
            HeadFwdInputs(x_last.contiguous(), _sid64(P)[None], P.owned_z[None], _ds1(dataset_id)),
            houts,
            pipe.head_w,
            harena,
        )
        raw = bool(
            getattr(P, "raw_outputs", False)
        )  # the caller finishes forces / stress (CapturedTableStep: one glue launch)
        energy = houts.energy if raw else houts.energy.clone()
        # ---- reverse layer chain
        # the accumulators / zero cotangent are inputs only: one set per (row count, slots), re-zeroed per call by a same-dtype D2D copy from a zero block (a memcpy node in the graph;
        # torch.zeros and zero_() are fill KERNELS in the captured step)
        shapes = ((1, nr, self.slots_eff, 3), (1, nr, 3), (nr, spec.hidden))
        acc = self._ws_get(
            "_grad_acc_ws", (nr, int(self.slots_eff)),
            lambda: tuple((torch.empty(sh, device=dev), torch.zeros(sh, device=dev)) for sh in shapes), 1,
        )  # fmt: skip
        d_acc, p_acc, dn_zero = (buf.copy_(zero) for buf, zero in acc)
        dx_in, dn_in = (houts.d_energy_d_h if raw else houts.d_energy_d_h.clone()), dn_zero
        for layer in reversed(range(layers)):
            dx_new, dxn_new = (
                torch.empty(nr, spec.hidden, device=dev),
                torch.empty(nr, spec.hidden, device=dev),
            )
            sess.bwd_dag(layer, dx_in, dn_in, saved[layer], g, d_acc, p_acc, dx_new, dxn_new).run()
            dx_in, dn_in = dx_new, dxn_new
        # ---- layer-0 input-norm backward (dx0 = dx_res + rms_bwd(x0, g_in, dxn0)), then the embedding backward (the fused FUSED_EMBEDDING backward where installed);
        # the backward plan takes the gradient options of this call (the forward's fused_embedding_long_range_from_list options when the subclass moved the wide group
        # there, which the FUSED_EMBEDDING backward rows take too)
        bopts = self._grad_embedding_options(dataset_id)
        bkey = (int(m), int(self.slots_eff), 0, repr(sorted(bopts.items())))

        def _bwd_ws():  # one backward plan / arena / outputs per (rows, width, options)
            _bp = embedding_bwd_plan(spec, pipe.precision, pipe.arch, rows=m, packs=1, samples=1, slots=self.slots_eff, n_cols=0, device=dev, **bopts)  # fmt: skip
            return _bp, embedding_arena(_bp, dev), embedding_bwd_outputs(_bp, dev)

        bplan, barena, bouts = self._ws_get("_grad_embbwd_ws", bkey, _bwd_ws, 4)
        self.route_report.note_plan("embedding_bwd", bplan)
        # engagement proof (the gate's route line): the embedding implementations this call's fwd / bwd plans actually took
        self.emb_impl = {
            "fwd": sorted((eplan.options.get("impl") or {}).values()) if isinstance(eplan.options.get("impl"), dict) else None,
            "bwd": sorted((bplan.options.get("impl") or {}).keys()) if isinstance(bplan.options.get("impl"), dict) else None,
            "fwd_fused_embedding": "fused_embedding" in (eplan.options.get("impl") or {}), "bwd_fused_embedding": "fused_embedding_bwd" in (bplan.options.get("impl") or {}),
            "long_range_from_list": bool(eplan.options.get("fused_embedding_long_range_from_list")) and bool(bplan.options.get("fused_embedding_long_range_from_list")),
        }  # fmt: skip
        if "fused_embedding_bwd" in bplan.options.get("impl", {}):
            # the fused FUSED_EMBEDDING backward folds layer 0's input-norm backward in: it takes the residual cotangent and dxn0 (the single-GPU pipeline does the same)
            dx0, dxn0 = dx_in, dn_in
        else:
            dx0, dxn0 = torch.empty(nr, spec.hidden, device=dev), None
            gpb = rtb.plans["first_layer_input_norm_backward"]
            gc.run(gpb, {"dn": dn_in, "v": x0, "dx_res": dx_in}, None, {"g_b": pipe.layers[0].g_in, "row_mask": g["row_mask"]}, {"dt_out": dx0, "a_norm": dx0}, None, pdl=False, part="pre")  # fmt: skip
        binp = EmbeddingBwdInputs(
            dx0=dx0,
            d_nbr_disp_acc=d_acc,
            saved=eouts.saved,
            geom=eouts.geom,
            dpos_acc=p_acc,
            x0=x0,
            cell=cell.float()[None],
            dxn0=dxn0,
            am32=(getattr(P, "emb_glue", None) or {}).get("am32"),
        )
        embedding_bwd_run(bplan, binp, bouts, w, barena)
        if raw:  # the RAW dpos (forces = -dpos) and the raw embedding virial (stress = Voigt(vir) / V): the caller finishes
            return StepOutputs(
                energy,
                bouts.dpos.reshape(nr, 3),
                bouts.virial if spec.with_stress else None,
            )
        dpos = bouts.dpos.reshape(nr, 3).clone()
        forces = -dpos
        stress = None
        if spec.with_stress:
            vir = bouts.virial.clone()
            cl = cell.float()
            vol = (cl[0] * torch.linalg.cross(cl[1], cl[2])).sum().abs().clamp_min(1e-12)
            stress = vir.reshape(-1, 9).index_select(1, self._voigt_idx) / vol
        return StepOutputs(energy, forces, stress)
