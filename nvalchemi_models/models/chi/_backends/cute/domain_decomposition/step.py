# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One REAL multi-rank step of a domain-decomposed system (one process per rank).

``DomainStep(pipe, rank, world, group, options=...)`` takes either the FULL system (:meth:`DomainStep.run` / :meth:`DomainStep.run_gradient`: every rank
holds the same positions, ownership is ``context.partition_rows``) or only the rank's own atoms (:meth:`DomainStep.run_local` /
:meth:`DomainStep.run_gradient_local`: the halo arrives by neighbor exchange), and does, on this rank's owned atoms only:

1. the owned-atom geometry against the halo columns (``geometry.build_rank_geometry`` / ``build_local_geometry``) and the halo exchange plan;
2. the embedding of the owned atoms from that geometry (``embedding_fwd_dag(external_geom=)``: the list group);
3. the layer stack through the rect layer plans (``cols = NC``): the key side ``[k | v | gk]`` of the halo columns arrives through the halo exchange
   (``runtime.exchange``), or, row-chunked, the hidden rows are exchanged once per layer and every chunk stages its own key side;
4. the head on the owned atoms; the per-sample energy is all-reduced, direct forces / stress are atom-local.

A gradient head adds the backward chain: the head's unit seed, the reverse layer chain (the neighbors' key-side cotangents come back through the reverse
halo exchange), the layer-0 input-norm backward, the owned-atom embedding backward and the halo part of ``dpos`` reversed to its owners. The row-chunked
variant lives in :mod:`.chunked_gradient`.

A decomposition epoch (:meth:`DomainStep.prepare_halo`) does everything that needs host reads once (the halo selection with a skin, the exchange plan,
the support checks); a step inside the epoch (:meth:`DomainStep.predict_direct` / :meth:`DomainStep.predict_gradient`) is device-only up to the list
rebuild on the current positions.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import Tensor

from ...._geometry.lattice_geom import wrap_shift
from ...._kernels._operations import bundle_arch_refusal, cute_available
from .. import gemm as gc
from ..attention.list_attention import dense_heads_off, list_cols_limit
from ..embedding.stage import (
    embedding_arena,
    embedding_bwd_outputs,
    embedding_bwd_plan,
    embedding_bwd_run,
    embedding_fwd_dag,
    embedding_fwd_plan,
)
from ..geometry.tile_csr import TILE_CSR_RECT_FILE
from ..layers.stage import (
    SaveNeeds,
    layer_fwd_dag,
    layer_s1,
    layer_s1_kvg_window,
    resolve_save,
)
from ..layers.stage import _bound as _bound_layer
from ..output_heads.stage import (
    head_fwd_plan,
    head_fwd_run,
    head_outputs_alloc,
    make_arena,
)
from ..periodic_dense.step import (
    FUSED_EMBEDDING_LONG_RANGE_FROM_LIST,
    ExternalGeometryStep,
    _ds1,
    _long_range_cutoffs,
    _refuse_long_range_cutoff,
    _sid64,
    _wrapped,
    list_cutoff_eff,
)
from ..planning import contracts as _contracts
from ..planning.contracts import (
    MAX_ROWS,
    BundleUnsupported,
    EmbeddingBwdInputs,
    EmbeddingFwdInputs,
    HeadFwdInputs,
    LayerFwdInputs,
    LayerFwdOutputs,
)
from ..planning.kernel_table import BUNDLE_INTERNALS, Internal, device_arch
from ..planning.route_report import (
    RouteReport,
    record_refusal,
)
from ..planning.route_report import strict as _route_strict
from .capacity import auto_limits, host_snapshot_gib, pinned_gib_per_rank, predict_gpu_peak_gib
from .context import DomainContext, check_no_empty_rank, rank_columns
from .geometry import (
    build_chunk_set,
    build_local_geometry,
    build_rank_geometry,
    chunk_caps,
    chunk_frontier,
    chunk_marks,
    chunk_starts,
    frontier_reads,
    layer_geometry,
    local_list_width,
    owned_first_columns,
    stored_list_width,
)
from .halo_exchange import HaloExchange, StaticHaloExchange
from .options import DomainDecompositionOptions
from .partition import DomainDescriptor, LocalHalo, halo_exchange_of, neighbor_halo
from .refusals import (
    ArchitectureRefused,
    ColumnCapacityExceeded,
    DenseAttentionHeadsRequired,
    DenseEmbeddingGroupRefused,
    HaloCapacityExceeded,
    ListCapacityExceeded,
    MemoryBudgetRefused,
)

__all__ = [
    "CHUNK_ROWS_CAP_BY_ARCH",
    "CUTE_DSL_GAP",
    "DomainGradientOutputs",
    "DomainOutputs",
    "DomainStep",
    "KeyStagePlan",
    "arch_error",
    "check_supported_scope",
    "chunk_key_positions",
    "chunk_rows_cap",
    "gather_forces",
    "key_stage_layout",
    "make_key_stage_plan",
    "served_gaps",
    "stage_chunk_keys",
]

_log = logging.getLogger(__name__)


@dataclass
class DomainGradientOutputs:
    energy: Tensor  # (S, K) fp64, summed over the ranks
    forces: Tensor  # (NR, 3) this rank's owned atoms (-dE/dpos of the owning slot)
    stress: Tensor | None  # (S, 6) Voigt, identical on every rank (the virial is all-reduced)
    ctx: DomainContext
    n_cols: int
    n_halo: int

    @property
    def gids(self) -> Tensor:
        """Global ids of the owned atoms (the outputs stay distributed: row ``i`` of ``forces`` is atom ``ctx.row0 + i``)."""
        return self.ctx.row0 + torch.arange(
            self.ctx.nr, device=self.forces.device, dtype=torch.long
        )


@dataclass
class DomainOutputs:
    energy: Tensor  # (S, K) fp64, summed over the ranks
    forces: Tensor | None  # (NR, K, 3) direct heads: this rank's owned atoms
    x_last: Tensor  # (NR, D) the last layer's residual rows
    ctx: DomainContext
    n_cols: int
    n_halo: int
    exch_ms: float  # mean wall time of one key-side exchange after the first call (host time; synchronised only under ``options.record_exchange_time``)
    exch_first_ms: float  # the first call's time (it includes the communicator's connection setup)
    exch_mb: float  # bytes one rank receives per layer
    stress: Tensor | None = (
        None  # (K, S, 6) direct stress heads: the head's stress (mean over ALL atoms, identical on every rank); None for energy+forces heads
    )

    @property
    def gids(self) -> Tensor:
        """Global ids of the owned atoms (the outputs stay distributed: row ``i`` of ``forces`` is atom ``ctx.row0 + i``)."""
        return self.ctx.row0 + torch.arange(
            self.ctx.nr, device=self.x_last.device, dtype=torch.long
        )


def gather_forces(out, group=None, dst: int = 0):
    """OPTIONAL gather of the per-rank outputs to rank ``dst`` for small systems (the default is distributed: no rank ever holds more than its owned atoms).
    Returns ``(gids, forces)`` ordered by gid on ``dst``, ``None`` elsewhere. Host round trip: not for large N."""
    mine = (out.gids.cpu(), out.forces.detach().cpu())
    world = dist.get_world_size(group) if dist.is_initialized() else 1
    if world == 1:
        return mine
    parts = [None] * world
    dist.all_gather_object(parts, mine, group=group)
    if dist.get_rank() != dst:
        return None
    g = torch.cat([p[0] for p in parts])
    f = torch.cat([p[1] for p in parts])
    order = torch.argsort(g)
    return g[order], f[order]


EPOCH_LIST_MARGIN = (
    32  # list slots of headroom above an epoch's first live width (an epoch step rebuilds past it)
)
S1_ROWS = 4096  # rows of one first-stage call of the chunk-local key staging (its own small layer session): bounds the padding of the last window per chunk
S1_ROWS_LARGE = 16384  # ... when the mean chunk shell is >= 8 x this (dense long-reach chunks: fewer launches, the padding stays <= 1/8)
S1_GATHER_ROWS = 16384  # rows one index_select of the key staging gathers (a whole number of M-row windows): one (this, D) fp32 buffer per call
_KVG_LIVE: dict = {}  # key buffer (data_ptr, shape) -> the chunk-layout live range its last staging wrote (stage_chunk_keys zeroes only the stale part)


def chunk_key_positions(cg, skip_block: bool = False) -> Tensor:
    """The chunk-layout columns :func:`stage_chunk_keys` runs the first layer stage on, ascending: the live range ``[lo, hi)`` of the chunk layout (minus
    the block ``[row0, row0 + rows)`` when ``skip_block``)."""
    dev = cg.src.device
    lo = 0 if cg.lo is None else int(cg.lo)
    hi = int(cg.ncols) if cg.hi is None else int(cg.hi)
    if not skip_block:
        return torch.arange(lo, hi, device=dev)
    return torch.cat(
        [torch.arange(lo, cg.row0, device=dev), torch.arange(cg.row0 + cg.rows, hi, device=dev)]
    )


class KeyStagePlan:
    """The layer-invariant index vectors of :func:`stage_chunk_keys` for one chunk (built once per chunk set, reused by every layer). ``direct`` windows
    (``starts``: the chunk-layout row each M-row window stores at, the stage writing straight into the key buffer) come first in ``sidx`` / ``lidx``
    (``(len(starts) * M,)``), then the copy-path ``groups`` (:func:`_groups_of` over the runs not taken by the direct path, each padded to M rows by repeating
    its last column) at ``(len(starts) + g) * M``."""

    __slots__ = ("m", "direct", "skip_block", "starts", "groups", "sidx", "lidx")

    def __init__(self, m, direct, skip_block, starts, groups, sidx, lidx):
        self.m, self.direct, self.skip_block = m, direct, skip_block
        self.starts, self.groups, self.sidx, self.lidx = starts, groups, sidx, lidx


def key_stage_layout(runs: list[tuple[int, int]], m: int, direct: bool):
    """``(starts, groups, pieces)``: the direct windows' chunk-layout start rows, the copy-path groups, the ``(a, b)`` column ranges whose concatenation
    (a group's padding, rows repeating its last column, after its runs) is the column of every row of ``sidx``."""
    long_runs = [(a, b) for a, b in runs if direct and b - a >= m]
    short = [(a, b) for a, b in runs if not (direct and b - a >= m)]
    starts: list[int] = []
    pieces: list[tuple[int, int]] = []
    for a, b in long_runs:
        nfull = (b - a) // m
        starts += list(range(a, a + nfull * m, m))
        if nfull:
            pieces.append((a, a + nfull * m))
        if (
            (b - a) % m
        ):  # the run's last window moved back to end at the run's end (its overlap rows are recomputed, identical values)
            starts.append(b - m)
            pieces.append((b - m, b))
    groups = list(_groups_of(short, m))
    return starts, groups, pieces


def make_key_stage_plan(
    lp, device, cg, src: Tensor | None, skip_block: bool, direct: bool
) -> KeyStagePlan:
    """The :class:`KeyStagePlan` of chunk ``cg`` (``src``: the gather index per chunk-layout column, default ``cg.src``; ``direct``: the first layer stage
    stores straight into the key buffer for runs >= M columns, i.e. ``layer_s1_kvg_window`` and a key buffer of the plan's activation dtype). A handful of
    device ops per chunk."""
    src = cg.src if src is None else src
    m = int(lp.dims.M)
    runs = _chunk_key_runs(cg, skip_block)
    starts, groups, pieces = key_stage_layout(runs, m, direct)
    dev = src.device
    nitem = len(starts) + len(groups)
    if not nitem:
        return KeyStagePlan(
            m,
            direct,
            skip_block,
            starts,
            groups,
            src[:0],
            torch.empty(0, dtype=torch.int32, device=dev),
        )
    parts = [torch.arange(a, b, device=dev) for a, b in pieces]
    for g in groups:
        parts += [torch.arange(a, b, device=dev) for a, b, _o in g]
        n = g[-1][2] + g[-1][1] - g[-1][0]
        if n < m:  # pad by repeating the last column (identical rows; never written back)
            parts.append(torch.full((m - n,), g[-1][1] - 1, dtype=torch.int64, device=dev))
    pos = torch.cat(parts) if len(parts) > 1 else parts[0]
    if pos.numel() != nitem * m:
        raise AssertionError(f"key stage plan: {pos.numel()} rows != {nitem} windows x {m}")
    return KeyStagePlan(
        m,
        direct,
        skip_block,
        starts,
        groups,
        src.index_select(0, pos),
        cg.live.index_select(0, pos).to(torch.int32),
    )


def stage_chunk_keys(
    lp, arena, weights, layer: int, cg, X_in: Tensor, kvg_out: Tensor, *, skip_block: bool = False, qk_out: Tensor | None = None,
    src: Tensor | None = None, plan: KeyStagePlan | None = None,
) -> None:  # fmt: skip
    """The chunk's key side ``[k | v | gk]`` of layer ``layer`` into ``kvg_out (cg.ncols, WK)`` (the chunk layout): the first layer stage (``layer_s1`` of
    the plan ``lp``, any row count M: the step uses a small session of :data:`S1_ROWS` rows for it) over the rank hidden rows ``X_in (rank columns, D)`` fp32
    of the chunk's columns (:func:`chunk_key_positions`), gathered M at a time (the last group padded by repeating its last column: identical rows); dead
    columns zero. ``skip_block``: leave the block rows to the layer DAG's own first stage (its key-side exchange hook copies them). ``qk_out (cg.ncols, hq
    DH)`` fp32: also the k half of the ``qk`` output of every staged column. ``src``: the gather index into ``X_in`` per chunk-layout column (default
    ``cg.src``; the in-place forward points the columns of already-overwritten owned rows at their frontier slots of a combined ``[rank columns | frontier]``
    buffer). ``plan``: the chunk's :class:`KeyStagePlan` (layer-invariant: build it once per chunk set, with the same ``src``); default: built here. The rows
    of up to :data:`S1_GATHER_ROWS` staged columns are gathered by ONE ``index_select`` into a buffer the windows read as contiguous M-row slices."""
    d = lp.dims
    m = int(d.M)
    off = d.H * d.DH + d.GW
    lo = 0 if cg.lo is None else int(cg.lo)
    hi = int(cg.ncols) if cg.hi is None else int(cg.hi)
    direct = bool(layer_s1_kvg_window(lp, X_in.device) and kvg_out.dtype == d.A)
    if plan is None or plan.m != m or plan.direct != direct or plan.skip_block != skip_block:
        plan = make_key_stage_plan(lp, X_in.device, cg, src, skip_block, direct)
    nwin = len(plan.starts)
    nitem = nwin + len(plan.groups)
    # ``qk_out (cg.ncols, hq DH)``: the k half only (the column backward's non-own pieces carry dq = 0: their q half is never read)
    qk = qk_src = None
    if qk_out is not None:
        hd = int(d.hq) * int(d.DH)
        if qk_out.shape[1] != hd:
            raise ValueError(
                f"stage_chunk_keys: qk_out width {qk_out.shape[1]} != hq DH = {hd} (the k half only)"
            )
        qk = torch.empty(
            m, 2 * hd, dtype=qk_out.dtype, device=qk_out.device
        )  # the stage's q | k output; the window keeps k
        qk_src = qk[:, hd:]
    rf = (
        _ks_range if torch.autograd.profiler._is_profiler_enabled else _no_range
    )  # sub-ranges only under a profiler
    g_items = max(1, S1_GATHER_ROWS // m)
    xsg = (
        torch.empty(min(g_items, nitem) * m, d.D, dtype=torch.float32, device=X_in.device)
        if nitem
        else None
    )
    for i0 in range(0, nitem, g_items):
        i1 = min(nitem, i0 + g_items)
        with rf("key_stage.gather"):
            torch.index_select(X_in, 0, plan.sidx[i0 * m : i1 * m], out=xsg[: (i1 - i0) * m])
        for i in range(i0, i1):
            xs = xsg[(i - i0) * m : (i - i0 + 1) * m]
            lidx = plan.lidx[i * m : (i + 1) * m]
            if i < nwin:  # the stage stores the key side straight into the key buffer rows
                s0 = plan.starts[i]
                with rf("key_stage.layer_s1"):
                    layer_s1(lp, arena, weights, layer, xs, lidx, qk=qk, kvg=kvg_out[s0 : s0 + m])
                if qk_out is not None:
                    with rf("key_stage.write"):
                        _copy16(qk_out[s0 : s0 + m], qk_src)
            else:
                with rf("key_stage.layer_s1"):
                    qkv = layer_s1(lp, arena, weights, layer, xs, lidx, qk=qk)
                with rf("key_stage.write"):
                    for a, b, o in plan.groups[i - nwin]:
                        _copy16(kvg_out[a:b], qkv[o : o + b - a, off:])
                        if qk_out is not None:
                            _copy16(qk_out[a:b], qk_src[o : o + b - a])
    # dead columns outside the live range: only what an earlier call of this buffer wrote there (the key buffer is reused chunk to chunk; zeroing the whole
    # dead range per chunk is up to cols_cap - live rows of WK each). Unknown history -> the whole dead range.
    with rf("key_stage.zero"):
        _zero_dead(kvg_out, cg, lo, hi)


def _chunk_key_runs(cg, skip_block: bool) -> list[tuple[int, int]]:
    """:func:`chunk_key_positions` as contiguous ``[a, b)`` ranges (empty ones dropped)."""
    lo = 0 if cg.lo is None else int(cg.lo)
    hi = int(cg.ncols) if cg.hi is None else int(cg.hi)
    runs = [(lo, hi)] if not skip_block else [(lo, int(cg.row0)), (int(cg.row0) + int(cg.rows), hi)]
    return [(a, b) for a, b in runs if b > a]


def _groups_of(runs: list[tuple[int, int]], m: int):
    """Split the concatenated ``runs`` into groups of <= ``m`` columns: per group ``[(a, b, o)]`` (columns ``[a, b)`` at group rows ``o..``)."""
    group: list = []
    o = 0
    for a, b in runs:
        while a < b:
            t = min(b, a + m - o)
            group.append((a, t, o))
            o += t - a
            a = t
            if o == m:
                yield group
                group, o = [], 0
    if group:
        yield group


def _copy16(dst: Tensor, src: Tensor) -> None:
    """``dst.copy_(src)`` for 2-D views with contiguous rows, as 16-byte (complex128) elements when the width, the row strides and the storage offsets
    allow it (the elementwise copy of a row-strided fp32 view runs at about half the memcpy rate); else plain."""
    es = src.element_size()
    k = 16 // es if (16 % es == 0 and src.dtype == dst.dtype) else 1
    if k > 1 and all(
        t.dim() == 2 and t.stride(1) == 1 and t.shape[1] % k == 0 and t.stride(0) % k == 0 and t.storage_offset() % k == 0
        and t.data_ptr() % 16 == 0 for t in (src, dst)
    ):  # fmt: skip
        dst.view(torch.complex128).copy_(src.view(torch.complex128))
    else:
        dst.copy_(src)


def _no_range(_name):
    return contextlib.nullcontext()


def _ks_range(name):
    return torch.profiler.record_function(name)


def _zero_dead(kvg_out: Tensor, cg, lo: int, hi: int) -> None:
    key = (kvg_out.data_ptr(), tuple(kvg_out.shape))
    plo, phi = _KVG_LIVE.get(key, (0, int(cg.ncols)))
    if plo < lo:
        kvg_out[plo:lo].zero_()
    if phi > hi:
        kvg_out[hi:phi].zero_()
    _KVG_LIVE[key] = (lo, hi)
    if (
        cg.dead_inside is None or cg.dead_inside.numel()
    ):  # the dead columns inside the live range (the block's padding rows)
        dead = (
            (~cg.live[lo:hi]).nonzero().squeeze(1) + lo
            if cg.dead_inside is None
            else cg.dead_inside
        )
        kvg_out.index_fill_(0, dead, 0)


def _att_row0(geo, world: int) -> int:
    """The attention's ``row0`` of a rank geometry: its owned block's position in the globally ordered key columns (0 without a halo)."""
    if world > 1 and geo.att_row0 is None:
        raise NotImplementedError("DomainStep: no attention layout for this rank")
    return int(geo.att_row0 or 0)


def _long_range_embedding_live(w: dict, dataset_id: Tensor) -> bool:
    """Whether the long-range (dense, 30 A) EMBEDDING group is live for this call's dataset (one host read of a constant table row)."""
    gm = w.get("dataset_embed_group_mask")
    return gm is not None and bool((gm[dataset_id.reshape(-1)[0]][..., 1:] != 0).any())


def _list_only(P):
    """``dense_heads_off`` for a rank whose dense heads are dead (``P.dense`` False), else a no-op context."""
    return contextlib.nullcontext() if getattr(P, "dense", True) else dense_heads_off()


# The internals the step calls, per bundle (``kernel_table.BUNDLE_INTERNALS``) minus the optional whole-stage kernels, whose absence is a by-design unfused
# native route, never a torch stage. The attention internals are the pipeline's precision class only.
_OPTIONAL_INTERNALS = ("fused_embedding_embed_fwd", "fused_embedding_embed_bwd", "postlayer_mid")

# The most rows one layer chunk of the row-chunked step may hold, per architecture (the rows kernel's validated per-call range); Blackwell has no cap.
CHUNK_ROWS_CAP_BY_ARCH: dict[tuple[int, int], int] = {(9, 0): 16384, (8, 0): 16384}


def chunk_rows_cap(arch) -> int | None:
    """The most rows one layer chunk of the row-chunked step may hold on ``arch``, ``None`` where there is no such limit."""
    return CHUNK_ROWS_CAP_BY_ARCH.get((int(arch[0]), int(arch[1]))) if arch is not None else None


CUTE_DSL_GAP = "cute_dsl: the CuTe DSL (cutlass.cute) does not import in this process, so every internal would run its torch reference"
_DSL_PROBE: list[
    bool
] = []  # the cached result of the one import probe (the DSL cannot appear later in a process)


def _cute_dsl_ok() -> bool:
    """Whether ``cutlass.cute`` imports here, probed once per process."""
    if not _DSL_PROBE:
        _DSL_PROBE.append(bool(cute_available()))
    return _DSL_PROBE[0]


def served_gaps(arch, precision) -> list[str]:
    """What the step would still run on torch on ``arch`` (empty = fully served), read from the ROUTE DATA the dispatch reads, with no architecture branch:

    * every ``(bundle, internal)`` of ``kernel_table.BUNDLE_INTERNALS`` the step calls goes through ``contracts._stage`` (the planner's own rule: the row
      exists, ``available``, the bundle is in the row's ``bundles``, a per-op row is all-native) -> a ``reference`` / ``native-partial`` stage is a gap, named
      with the planner's reason;
    * the rect tile-CSR builder: ``tile_csr_rect.py`` must declare the arch (``bundle_arch_refusal``).

    A native row or an installed bundle closes its gap by itself: nothing here lists an arch. A process where the CuTe DSL does not import is ONE gap
    (:data:`CUTE_DSL_GAP`) whatever the route data says: the rows say what is ported, not what can load here."""
    if not _cute_dsl_ok():
        return [CUTE_DSL_GAP]

    arch = (int(arch[0]), int(arch[1]))
    gaps: list[str] = []
    default = str(getattr(precision, "value", precision)) == "default"
    skip = (
        {Internal.ATTN_FWD_HIGH_PRECISION, Internal.ATTN_BWD_HIGH_PRECISION}
        if default
        else {Internal.ATTN_FWD, Internal.ATTN_BWD}
    )
    for bundle, internals in BUNDLE_INTERNALS.items():
        for internal in internals:
            if internal in skip or internal.value in _OPTIONAL_INTERNALS:
                continue
            st = _contracts._stage(internal, arch, {}, bundle)
            if st.impl != "native":
                gaps.append(f"{bundle.value}/{st.reason}")
    why = bundle_arch_refusal(TILE_CSR_RECT_FILE, cap=arch)
    if why is not None:
        gaps.append(f"tile_csr_rect: {why}")
    return gaps


def arch_error(pipe, entry: str = "DomainStep") -> ArchitectureRefused | None:
    """``None`` where the domain-decomposed path may run, else the :class:`ArchitectureRefused` to raise. The path runs on an architecture iff every internal the
    step calls is served there (:func:`served_gaps`, read from the route rows and the bundles' declared archs, no architecture branch); the refusal says that the optimized kernels are not available
    for the device. ``pipe.arch`` is the native pipeline's device capability; a pipeline without one (the torch reference) is judged by its device,
    and a CPU pipeline is never refused (the CPU / gloo reference runs of the tests)."""
    dev = torch.device(pipe.device)
    arch = pipe.arch
    if arch is None and dev.type == "cuda":
        arch = device_arch(dev)
    if arch is None:
        return None
    gaps = served_gaps(arch, pipe.precision)
    if not gaps:
        return None
    major, minor = int(arch[0]), int(arch[1])
    name, mem = f"a compute-capability {major}.{minor} GPU", ""
    gpu = None
    if dev.type == "cuda" and torch.cuda.is_available():
        gpu = name = torch.cuda.get_device_name(dev)
        mem = f", {torch.cuda.get_device_properties(dev).total_memory / 2**30:.0f} GiB"
    msg = (
        f"{entry}: domain-decomposed large-system inference is not served on {name} (compute capability {major}.{minor}{mem}): "
        "the optimized kernels it needs are not available for this device (an unsupported GPU architecture, or the CuTe DSL, nvidia-cutlass-dsl, cannot be imported in this process). "
        f"Use the single-GPU serving runtime: it serves the systems that fit one GPU (gradient-head forces up to {MAX_ROWS:,} atoms per call)"
    )
    code = "cute_dsl_unavailable" if gaps == [CUTE_DSL_GAP] else None
    return ArchitectureRefused(msg, entry=entry, arch=f"sm_{major}{minor}", gpu=gpu, code=code)


def _long_range_shortcut_admitted(w: dict, pbc: Tensor, list_cutoff: float) -> bool:
    """Whether the long-range embedding group(s) may run as the list group's math over the image list: a NON-periodic cell and every long-range clamped
    cutoff strictly inside the list cutoff (the list then holds every pair the group sums)."""
    cuts = _long_range_cutoffs(w)
    return (
        bool(cuts)
        and not bool(pbc.bool().any())
        and all(math.isfinite(c) and c < float(list_cutoff) for c in cuts)
    )


def check_supported_scope(
    spec,
    w: dict,
    pbc: Tensor,
    dataset_id: Tensor,
    hm: Tensor,
    allow_long_range: bool = False,
    list_cutoff: float | None = None,
) -> bool:
    """The step's supported scope; everything else is refused loudly here rather than run on kernels that were never validated for it. Returns whether the
    DENSE attention heads are live.

    * a periodic crystal, list heads only;
    * live dense attention heads (molecules / clusters / slabs: rect attention + the rect tile CSR), periodic or not, with the dense (long-range) EMBEDDING
      group masked off for the dataset or served by the list-math shortcut.
    Refused: the long-range embedding group outside the list-math shortcut, a non-periodic cell without live dense heads."""
    hl = spec.group_heads[0]
    dense = bool((hm[:, hl:] != 0).any())
    if _long_range_embedding_live(w, dataset_id):
        # the long-range group runs only through the shortcut (list math over the image list): a non-periodic cell, every clamped cutoff finite and < the list
        # cutoff. A non-finite cutoff on a non-periodic cell is the typed ``WideCutoffRefused``.
        if not allow_long_range:
            # the gradient step: only the shortcut (list math, installed kernels) -- non-periodic, every long-range clamped cutoff < the list cutoff
            if list_cutoff is not None and _long_range_shortcut_admitted(w, pbc, list_cutoff):
                return dense
            raise DenseEmbeddingGroupRefused(
                f"the dense embedding group is live for this dataset and the gradient step supports it only through the list-math shortcut "
                f"(a non-periodic cell and every long-range clamped cutoff {_long_range_cutoffs(w)} A < the list cutoff {list_cutoff} A)"
            )
        if not dense or bool(pbc.bool().any()):
            raise DenseEmbeddingGroupRefused(
                "the dense embedding group needs a non-periodic cell with live dense attention heads (its halo reach and plain distances)"
            )
        if list_cutoff is not None and not _long_range_shortcut_admitted(w, pbc, list_cutoff):
            _refuse_long_range_cutoff(w, list_cutoff)
    if not dense and not bool(pbc.bool().all()):
        raise DenseAttentionHeadsRequired()
    return dense


class DomainStep(ExternalGeometryStep):
    """The embedding -> layer stack -> head (and, for a gradient head, the backward chain) of one system split over the ranks of a process group.

    A subclass of :class:`~.._backends.cute.periodic_dense.step.ExternalGeometryStep`, which supplies the layer sessions, the workspaces, the pins of a
    captured graph, the head call and the embedding of a row range; this class adds the rank geometry, the halo exchanges, the agreement of every host
    decision over the ranks, the row-chunked forward / backward and the decomposition epoch. Every knob is a field of ``options``
    (:class:`~.options.DomainDecompositionOptions`)."""

    def __init__(
        self,
        pipe,
        rank: int,
        world: int,
        group=None,
        *,
        options: DomainDecompositionOptions | None = None,
    ) -> None:
        err = arch_error(pipe, "DomainStep.__init__")
        if err is not None:
            raise err
        o = options if options is not None else DomainDecompositionOptions()
        gradient = pipe.spec.head_kind == "gradient"
        # live lists / arenas at the live neighbor maximum (a multiple of 32), not the padded ``slots``
        super().__init__(
            pipe,
            slots=o.neighbor_slots,
            grad_save=o.gradient_activations,
            grad_full_layers=o.gradient_layers_kept,
            live_capacity=True,
        )
        self.options = o
        self.rank, self.world, self.group = rank, world, group
        self.route_report = RouteReport(
            "domain_step", getattr(pipe, "device", None)
        )  # per-call route / fallback report; an unexpected fallback on a CUDA step raises (strict)
        self.atom_energy_hook = None  # gradient steps: callable(x_last (nr, D), owned_z (nr,)) -> per-atom energies, run right after the forward (before the backward frees x_last)
        self.last_atom_energy = None  # the hook's result of the last gradient step
        self.mem: dict = {"marks": []}
        # the row-chunked gradient step's saved layer inputs: ``gradient_checkpoint_every_layers`` k > 1 keeps the input of every k-th layer and recomputes a segment's inputs
        # when the backward enters it; ``gradient_inputs_owned_only`` keeps the owned atoms of a kept input and rebuilds its halo rows with the forward's exchange;
        # ``gradient_inputs_on_host`` holds the kept inputs' owned atoms in persistent pinned HOST buffers (copied out on a side stream after each layer's forward
        # and prefetched for the backward)
        self.gradient_checkpoint_every_layers, self.gradient_inputs_owned_only = (
            int(o.gradient_checkpoint_every_layers),
            bool(o.gradient_inputs_owned_only),
        )
        self.gradient_inputs_on_host = bool(o.gradient_inputs_on_host)
        self._capacity_limits = (
            None  # read this device / node on the first check (capacity.auto_limits)
        )
        self._host_checked = (
            False  # the host budget is checked once: later RSS already holds the pinned buffers
        )
        self._deferred: dict[
            str, Tensor
        ] = {}  # defer_check counters (read by check_deferred at epoch boundaries)
        self.row_chunk_size = int(o.row_chunk_size_for(gradient))
        self._gradient_activations_asked = o.gradient_activations
        # static key-column layout: the layout is ``R | owned | above_cap`` columns whatever the halo size (``R`` = ``below_cap`` rounded up to a tile; the
        # slack columns are dead), the neighbor slots are the fixed ``slots`` (no live-capacity shrink), the key-side exchange is a fixed-shape
        # point-to-point message (``StaticHaloExchange``: per-peer capacities, no host read per call): every array shape of the step is then a function of
        # (owned atoms, capacities, slots) only -- the precondition of a captured graph. Overflow raises.
        static = o.static_halo
        self.below_cap, self.above_cap = static if static is not None else (None, None)
        self.static_exchange = static is not None
        self.column_capacity_rounding = float(
            o.column_capacity_rounding
        )  # dynamic layouts: halo column counts rounded up to this fraction of the owned atoms (0 = exact)
        self.halo_exchange_groups = int(
            o.halo_exchange_groups
        )  # row groups of every key-side exchange (scratch / message size; more when a message would pass 2^30 elements)
        self.record_exchange_time = bool(o.record_exchange_time)
        self.chunk_set = (
            None  # the last chunked forward's ChunkSet, for the gradient step / diagnostics
        )
        self.chunk_spans: list = []
        self.list_cnt_max = 0

    # ------------------------------------------------------------------------------------------------------------------ agreement over the ranks
    def _rect_columns(self) -> bool:
        """Whether the layer plans carry their own key-column set (``cols`` != rows) fed by ``runtime.exchange`` / ``runtime.reverse_exchange``: more than
        one rank, or the static layout."""
        return self.world > 1 or self.below_cap is not None

    def _long_range_shortcut(self, pbc: Tensor) -> bool:
        """Whether the long-range embedding group runs as the list group's math over the image list for this cell (cached per cell periodicity: host
        arithmetic only)."""
        key = bool(pbc.bool().any())
        cache = self.__dict__.setdefault("_shortcut_cache", {})
        if key not in cache:
            cache[key] = _long_range_shortcut_admitted(
                self.pipe.embedding_w, pbc, list_cutoff_eff(self.pipe)
            )
        return cache[key]

    def _layout_caps(self, lh, ctx) -> tuple[int | None, int | None]:
        """The key-column layout capacities of an owned-input step: the static ones when set; else (multi-rank, ``column_capacity_rounding`` > 0) the halo sizes rounded UP
        to a bucket of ``column_capacity_rounding`` x the owned atoms (a multiple of 128), so the column count -- and with it the layer session's bucket -- changes only
        when the halo crosses a bucket edge; the slack columns are dead (masked, zero key rows), as in the static layout."""
        if self.below_cap is not None or self.world == 1 or self.column_capacity_rounding <= 0:
            return self.below_cap, self.above_cap
        q = max(128, -(-int(self.column_capacity_rounding * ctx.nr) // 128) * 128)
        nb = int((lh.gid < ctx.row0).sum())
        na = int(lh.gid.numel()) - nb
        return (nb // q + 1) * q, -(-na // q) * q if na else q

    def _agree_columns(self, n_cols: int, dense: bool, will_backward: bool = False) -> None:
        """Refuse a column count outside the attention kernels' validated range on every rank alike, BEFORE any launch: the bound is
        ``list_attention.list_cols_limit`` (the one source; dense-live forwards capped, list-only forwards unlimited, backwards at their validated counts),
        compared with the all-reduced MAX over the ranks so every rank raises together. Eager only: a captured epoch replays the shapes its eager
        preparation already checked."""
        prec = "bf16" if self.pipe.precision.value == "default" else "six_term"
        lim = list_cols_limit(prec, will_backward, bool(dense))
        if lim is None:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        t = torch.tensor([int(n_cols)], dtype=torch.long, device=self.pipe.device)
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        if int(t[0]) > lim:
            what = f"the {prec} reach {'forward + backward' if will_backward else 'forward'}{' with dense heads live' if dense else ''}"
            raise ColumnCapacityExceeded(int(t[0]), lim, what)

    def _agree_save(self, bucket: dict) -> str:
        """The gradient session's save mode, resolved ONCE for all ranks (``layer.resolve_save``, the layer planner's own rule) from the MAX over ranks of
        each rank's saved-state need and the MIN budget; a mode that fits no rank raises the typed ``MemoryBudgetExceeded`` on every rank alike. Each rank
        plans its layer session alone and its need depends on its own halo columns, so a per-rank choice would let one rank enter the exchange while the
        others left the call. One all-reduce per eager call (host read); a replay under capture re-uses the mode agreed for its bucket when it was planned.
        World 1: the resolved mode is memoised per (mode, bucket) on this step object."""
        asked = self.grad_save
        key = (asked, *sorted(bucket.items()))
        memo = self.__dict__.setdefault("_agreed_save", {})
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            if key not in memo:
                raise RuntimeError(
                    "gradient step captured before its save mode was agreed (run one eager call first)"
                )
            return memo[key]
        if self.world == 1:  # nothing to agree: the host rule alone, memoised
            if key not in memo:
                memo[key] = resolve_save(asked, self._save_needs(bucket)).value
            return memo[key]
        n = self._save_needs(bucket)
        t = torch.tensor(
            [float(n.full), float(n.recompute), -float(n.budget)],
            dtype=torch.float64,
            device=self.pipe.device,
        )
        dist.all_reduce(
            t, op=dist.ReduceOp.MAX, group=self.group
        )  # every eager call: a per-rank memo could hit on one rank only
        agreed = SaveNeeds(
            full=int(t[0]), recompute=int(t[1]), budget=int(-t[2]), set_bytes=n.set_bytes
        )
        memo[key] = mode = resolve_save(
            asked, agreed
        ).value  # the typed refusal on every rank alike: the same agreed numbers
        return mode

    def _agree_capacity(self, n_below: int, n_above: int) -> None:
        """Static layout only: the largest halo below / above the owned block over the ranks against the capacities (one all-reduce MAX at the epoch, host
        time); raises :class:`HaloCapacityExceeded` on every rank alike when any rank's halo does not fit."""
        if self.below_cap is None:
            return
        t = torch.tensor([int(n_below), int(n_above)], dtype=torch.long, device=self.pipe.device)
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        nb, na = int(t[0]), int(t[1])
        r = -(-int(self.below_cap) // 128) * 128
        if nb >= r or na > int(
            self.above_cap
        ):  # below: the static exchange needs one dead front column (pad >= 1)
            raise HaloCapacityExceeded(nb, na, self.below_cap, self.above_cap)

    def _refuse(self, exc) -> None:
        """Record the refusal (``route_report.record_refusal``: the process list and the active step report) and raise it."""
        record_refusal(exc)
        raise exc

    def _agree_budget(self, n_below: int, n_above: int, nr: int, dense: bool | None = None) -> None:
        """The capacity budgets of this decomposition, checked BEFORE the first launch of an epoch / call and all-reduced so every rank raises together (one
        rank raising alone leaves the others in the next collective): (1) the attention column count against the kernels' validated bound
        (:meth:`_agree_columns`), (2) the predicted GPU peak against the device memory (modelled configuration only, ``capacity``), (3) once per step object, this
        node's RSS plus the offload's pinned bytes against the node's usable host memory. Remedy in every message: more ranks or a smaller chunk."""
        spec = self.pipe.spec
        if self._capacity_limits is None:
            # ``options.ranks_per_node`` describes a full node; a run on fewer ranks has fewer ranks sharing the host
            self._capacity_limits = replace(
                auto_limits(self.pipe.device, self.options),
                ranks_per_node=min(self.options.ranks_per_node, self.world),
            )
        lim = self._capacity_limits
        n_c = int(n_below) + int(nr) + int(n_above) + 1
        grad = getattr(spec, "head_kind", "") == "gradient"
        if (
            not 0 < self.row_chunk_size < nr
        ):  # a row-chunked step runs the kernels on the chunk's window: its columns are checked per chunk in the step
            try:
                self._agree_columns(
                    n_c, bool(dense) if dense is not None else False, will_backward=grad
                )
            except ColumnCapacityExceeded as e:
                self._refuse(e)
        pin = pinned_gib_per_rank(
            spec, nr, self.gradient_checkpoint_every_layers, self.gradient_inputs_on_host and grad
        )
        check_host = lim.host_limit_gib is not None and not self._host_checked
        rss = host_snapshot_gib().rss_gib if check_host else 0.0
        t = torch.tensor(
            [
                float(n_c),
                float(rss) if rss == rss else 0.0,
                float(pin),
                -float(lim.host_limit_gib or 0.0),
            ],
            dtype=torch.float64,
        )
        t = t.to(self.pipe.device)
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        n_c, rss, pin, host_lim = int(t[0]), float(t[1]), float(t[2]), -float(t[3])
        pred = predict_gpu_peak_gib(
            spec,
            n_c,
            row_chunk_size=self.row_chunk_size,
            ckpt_every=self.gradient_checkpoint_every_layers,
            owned_inputs=self.gradient_inputs_owned_only,
            offload=self.gradient_inputs_on_host,
        )
        gpu_lim = lim.gpu_limit_gib()
        if pred is not None and gpu_lim is not None and pred[1] > gpu_lim:
            what = (
                f"the explicit cap of {lim.cap_gib:.0f} GiB"
                if lim.cap_gib is not None and gpu_lim == lim.cap_gib
                else f"{lim.gpu_frac:.0%} of the device's {lim.device_gib:.0f} GiB"
            )
            self._refuse(
                MemoryBudgetRefused(
                    "gpu_memory",
                    pred[1],
                    gpu_lim,
                    f"predicted need {pred[1]:.0f} GiB ({pred[0]:.0f} GiB allocated peak + margin) for {n_c} key columns on the largest rank "
                    f"exceeds {what}",
                    "use more ranks (fewer owned atoms per rank)",
                )
            )
        if check_host:
            self._host_checked = True
            need = lim.ranks_per_node * (rss + pin)
            if need > host_lim:
                self._refuse(
                    MemoryBudgetRefused(
                        "host_memory",
                        need,
                        host_lim,
                        f"{lim.ranks_per_node} ranks per node need {need:.0f} GiB of host memory (RSS {rss:.0f} + pinned offload {pin:.0f} GiB per rank), "
                        f"over the node's usable {host_lim:.0f} GiB",
                        "use more ranks (fewer owned atoms per rank) or set gradient_inputs_on_host=False",
                    )
                )

    def defer_check(self, what: str, count: Tensor) -> None:
        """A DEFERRED device-side guard (no host read on the step's path, capture-safe): ``count`` (a device scalar) is added in place to a persistent
        per-``what`` counter, read by :meth:`check_deferred` at the next epoch boundary / re-halo / single-point call. The counter is allocated by the
        first (eager) call."""
        acc = self._deferred.get(what)
        if acc is None:
            acc = self._deferred[what] = torch.zeros((), dtype=torch.long, device=count.device)
        acc.add_(count.to(torch.long))

    def check_deferred(self) -> None:
        """Raise on every rank alike (one all-reduce MAX) if a :meth:`defer_check` counter is non-zero; a host read, so never inside a capture."""
        for what, acc in self._deferred.items():
            n = acc.clone()
            if self.world > 1:
                dist.all_reduce(n, op=dist.ReduceOp.MAX, group=self.group)
            if int(n):
                raise RuntimeError(
                    f"DomainStep deferred check failed ({int(n)} on some rank): {what}"
                )

    def _compact_lists(self, nr: int) -> bool:
        """A compact rank geometry (the lists' columns + counts only; ``nbr_disp`` / ``nbr_dist`` are rebuilt per chunk and use by the same builder call,
        bitwise): only for the row-chunked gradient step, every other step reads the rank-wide lists."""
        return self.pipe.spec.head_kind == "gradient" and 0 < self.row_chunk_size < nr

    def _agree_lists(self, geo) -> None:
        """After every list build: record the built width (``slots_eff``) and refuse a truncated list -- a row counting more images than ``slots`` raises
        :class:`ListCapacityExceeded` on every rank alike (one all-reduce MAX, one host read; ``list_cnt_max`` keeps the count). A captured step cannot
        host-read and skips the check (its eager warm-up call ran it)."""
        self.slots_eff = stored_list_width(geo.g)
        cnt = geo.nbr_cnt
        if cnt.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        t = (cnt.max() if cnt.numel() else cnt.new_zeros(())).reshape(1).to(torch.long)
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        self.list_cnt_max = int(t[0])
        if self.list_cnt_max > int(self.slots):
            raise ListCapacityExceeded(self.list_cnt_max, int(self.slots))

    def close(self) -> None:
        """Free the step's device state now (:meth:`ExternalGeometryStep.close`) and the chunk set. The step stays usable (the next call re-plans)."""
        super().close()
        self.chunk_set = None

    # ------------------------------------------------------------------------------------------------------------------ direct heads, full system
    def run(
        self,
        pos: Tensor,
        cell: Tensor,
        pbc: Tensor,
        z: Tensor,
        dataset_id: Tensor,
        charge=None,
        spin=None,
        sid: Tensor | None = None,
    ) -> DomainOutputs:
        """``sid (n,)``: the sample id of every row, ``-1`` = padding (a system whose atom count is not a multiple of 128 is padded to one: the padding rows get
        no neighbors, are nobody's neighbor and add nothing to the energy); ``None`` = every row is a real atom of the one sample."""
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        pos = _wrapped(
            pos, cell, pbc
        )  # fp64 lattice wrap on an internal copy (the caller's positions are never moved)
        n = int(pos.shape[0])
        if n % 128:
            raise ValueError("DomainStep: n must be a multiple of 128 (tile-aligned ownership)")
        self.mem = {"marks": []}
        self.chunk_set = None  # the previous step's chunk layouts (they view its rank geometry) must not live into this step
        mark = self._mark_fn(torch.device(dev).type == "cuda")
        mark("start")
        sid = (
            torch.zeros(n, dtype=torch.int32, device=dev)
            if sid is None
            else sid.reshape(n).to(device=dev, dtype=torch.int32)
        )
        w = pipe.embedding_w
        hm = (
            w["dataset_head_mask"][dataset_id.reshape(-1)[0]].reshape(1, -1).expand(n, -1).float()
        )  # an expanded VIEW: no (N, H) array
        lc = list_cutoff_eff(pipe)
        dense = check_supported_scope(
            spec,
            w,
            pbc,
            dataset_id,
            hm,
            allow_long_range=spec.head_kind != "gradient",
            list_cutoff=lc,
        )
        check_no_empty_rank(
            n, self.world, "DomainStep.run"
        )  # every rank alike, before any collective
        ctx = DomainContext.build(self.rank, self.world, n)
        dense_cut = float(spec.cutoff_caps[-1])
        # list heads: the halo reach is the list cutoff; live dense heads: the dense cutoff (12 / 30 A) and every atom has a live dense head (one sample, one dataset)
        rc = rank_columns(pos, cell, pbc, ctx, lc, max(lc, dense_cut) if dense else None)
        geo = self._reported(
            build_rank_geometry,
            rc, pos=pos, cell=cell, pbc=pbc, sid=sid, head_mask=hm, dense_live=torch.ones(n, dtype=torch.int32, device=dev) if dense else None, list_cutoff=lc,
            dense_cutoff=dense_cut, slots=self.slots, native=pipe.native, live_capacity=self.live_capacity,
        )  # fmt: skip
        self._agree_lists(geo)
        halo = HaloExchange.build(ctx, rc.cols[ctx.nr :].to(dev), self.group)
        nr = ctx.nr
        cols = rc.cols.to(dev)
        mark("geometry+halo")
        P = SimpleNamespace(
            ctx=ctx, geo=geo, halo=halo, nr=nr, nc=rc.n_cols, owned_pos=pos[cols][:nr], owned_z=z[cols][:nr].long(),
            owned_sid=sid[cols][:nr], dense=dense,
        )  # fmt: skip
        return self._forward_direct(P, mark, cell, pbc, dataset_id, charge, spin)

    def _mark_fn(self, on_gpu: bool):
        """The step's memory profile: ``mark(stage)`` records the allocated / peak-since-the-last-mark GB at a stage boundary (eager GPU steps only)."""
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()

        def mark(stage: str) -> None:
            if on_gpu:
                rec = (
                    stage,
                    torch.cuda.memory_allocated() / 2**30,
                    torch.cuda.max_memory_allocated() / 2**30,
                )
                self.mem["marks"].append(rec)
                self.mem["step_peak_gib"] = max(self.mem.get("step_peak_gib", 0.0), rec[2])
                torch.cuda.reset_peak_memory_stats()

        return mark

    # ------------------------------------------------------------------------------------------------------------------ direct heads, owned atoms only
    def _local_input(self, owned_pos: Tensor, owned_z: Tensor, n_total: int):
        """The owned-atoms input of a ``*_local`` step for ANY ``n_total``. The partition of ``n_total`` ends at ``n_total`` (only the last non-empty rank owns a
        ragged block); the step runs on the 128-padded block: returns ``(ctx, nr_real, pos, z, sid)`` with ``ctx`` of the padded total, and the ragged block
        padded to a tile with ``sid = -1`` rows (copies of the last real atom: inside the rank's box, no neighbors, nobody's neighbor, zero energy). The halo
        and the domain boxes are built from the REAL rows (``owned_pos``), so a padding row is never sent to a neighbor."""
        n_total = int(n_total)
        real = DomainContext.build(self.rank, self.world, n_total)
        ctx = DomainContext.build(self.rank, self.world, -(-n_total // 128) * 128)
        if int(owned_pos.shape[0]) != real.nr:
            raise ValueError(
                f"owned_pos has {int(owned_pos.shape[0])} rows, this rank owns {real.nr}"
            )
        npad = ctx.nr - real.nr
        sid = torch.zeros(ctx.nr, dtype=torch.int32, device=owned_pos.device)
        pos, z = owned_pos, owned_z
        if npad:
            sid[real.nr :] = -1
            pos = torch.cat([owned_pos, owned_pos[-1:].expand(npad, -1)])
            z = torch.cat([owned_z, owned_z[-1:].expand(npad)])
        return ctx, real.nr, pos, z, sid

    def _local_prepared(self, owned_pos, owned_z, n_total, cell, pbc, dataset_id, mark=None):
        """The prepared rank (``P``) of an owned-atoms-only call: the descriptor, the neighbor-exchange halo, the capacity agreement, the geometry from the
        local columns and the halo exchange. Returns ``(P, nr_real)``."""
        pipe, spec = self.pipe, self.pipe.spec
        mark = mark or (lambda _stage: None)
        owned_pos = _wrapped(owned_pos, cell, pbc)
        ctx, nr_real, opos, oz, osid = self._local_input(owned_pos, owned_z, n_total)
        nr = ctx.nr
        w = pipe.embedding_w
        hm = w["dataset_head_mask"][dataset_id.reshape(-1)[0]].reshape(1, -1).expand(nr, -1).float()
        lc = list_cutoff_eff(pipe)
        dense = check_supported_scope(
            spec,
            w,
            pbc,
            dataset_id,
            hm,
            allow_long_range=spec.head_kind != "gradient",
            list_cutoff=lc,
        )
        desc = DomainDescriptor.from_owned(
            owned_pos, cell, pbc, int(n_total), self.rank, self.world, self.group
        )
        mark("descriptor")
        lh = neighbor_halo(
            owned_pos,
            owned_z,
            ctx,
            desc,
            max(lc, float(spec.cutoff_caps[-1])) if dense else lc,
            self.group,
        )
        nb_ = int((lh.gid < ctx.row0).sum())
        if (
            self.below_cap is not None
        ):  # static layout: all ranks agree before any rank's layout check can raise alone
            self._agree_capacity(nb_, int(lh.gid.numel()) - nb_)
        self._agree_budget(nb_, int(lh.gid.numel()) - nb_, ctx.nr, dense)
        bcap, acap = self._layout_caps(lh, ctx)
        mark("halo_select+exchange")
        geo = self._reported(
            build_local_geometry,
            opos, lh, ctx, cell=cell, pbc=pbc, head_mask=hm, list_cutoff=lc, dense_cutoff=float(spec.cutoff_caps[-1]),
            slots=self.slots, native=pipe.native, live_capacity=self.live_capacity, below_cap=bcap, above_cap=acap, dense=dense, owned_sid=osid,
            dense_csr=not 0 < self.row_chunk_size < nr, compact_lists=self._compact_lists(nr),
        )  # fmt: skip
        self._agree_lists(geo)
        mark("local_geometry")
        halo = halo_exchange_of(lh, ctx, self.group, bcap, acap)
        if self.static_exchange:
            halo = StaticHaloExchange(halo)
        mark("geometry+halo")
        P = SimpleNamespace(
            ctx=ctx, geo=geo, halo=halo, nr=nr, nc=nr + halo.n_halo, owned_pos=opos, owned_z=oz.long(),
            owned_sid=osid, dense=dense,
        )  # fmt: skip
        return P, nr_real

    def run_local(
        self,
        owned_pos: Tensor,
        owned_z: Tensor,
        n_total: int,
        cell: Tensor,
        pbc: Tensor,
        dataset_id: Tensor,
        charge=None,
        spin=None,
    ) -> DomainOutputs:
        """The step with NO per-total-atom state. The rank is handed ONLY its owned atoms (``owned_pos (nr, 3)``, ``owned_z (nr,)`` in ascending-gid order, gids
        ``[row0, row0 + nr)`` of the 128-aligned partition of ``n_total``) plus the cell; the global description is O(world), the halo arrives by neighbor
        exchange, the geometry is built from the local columns only. Forces come back per owned atom (row ``i`` = gid ``ctx.row0 + i``)."""
        self.mem = {"marks": []}
        self.chunk_set = None  # the previous step's chunk layouts (they view its rank geometry) must not live into this step
        mark = self._mark_fn(torch.device(self.pipe.device).type == "cuda")
        mark("start")
        P, nr_real = self._local_prepared(owned_pos, owned_z, n_total, cell, pbc, dataset_id, mark)
        out = self._forward_direct(P, mark, cell, pbc, dataset_id, charge, spin)
        if nr_real != P.nr:  # the ragged last block: drop the padding rows' (zero) forces
            out.forces = out.forces[:nr_real] if out.forces is not None else None
            out.x_last = out.x_last[:nr_real]  # per-row fields follow gids
            out.ctx = DomainContext.build(
                self.rank, self.world, int(n_total)
            )  # gids of the REAL rows
        return out

    def _reported(self, fn, *a, **k):
        """Run a geometry builder inside this step's RouteReport, so a torch builder choice inside it (``local_rect_tile_csr``) is a recorded fallback
        (counted in ``route_summary``; it raises unless the run is an explicit reference run, ``route_report.strict``) instead of silent."""
        with self.route_report.active():
            return fn(*a, **k)

    def _forward_direct(
        self, P, mark, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> DomainOutputs:
        """:meth:`_forward_direct_impl` with the list-attention column bound told whether the dense heads are live (host-checked in
        ``check_supported_scope``): a list-only rank is not held to the dense-live cap (``list_cols_limit``)."""
        with self.route_report.active(), _list_only(P):
            return self._forward_direct_impl(P, mark, cell, pbc, dataset_id, charge, spin)

    def _forward_direct_impl(
        self, P, mark, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> DomainOutputs:
        """The step from a PREPARED rank (``P``: ctx, geo, halo, owned atoms' positions / element numbers / sample ids, column count) to the outputs."""
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        ctx, geo, halo, nr = P.ctx, P.geo, P.halo, P.nr
        # ---- embedding of the owned atoms from the rank geometry
        chunk = self.row_chunk_size if 0 < self.row_chunk_size < nr else 0
        if not chunk:
            self._agree_columns(P.nc + halo.pad + halo.tail, bool(getattr(P, "dense", False)))
        spans = [(r0, min(chunk, nr - r0)) for r0 in range(0, nr, chunk)] if chunk else [(0, nr)]
        x0 = None
        if chunk and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise NotImplementedError(
                "the row-chunked forward sizes its chunk layouts with host reads: not capturable (run graphed steps unchunked)"
            )
        if chunk:  # the hidden rows of every rank column (attention layout), updated in place per layer; the embedding writes the owned block of the first
            ncr, R0 = int(geo.g.get("att_pos", geo.g["pos"]).shape[1]), _att_row0(geo, self.world)
            dense_ = bool(getattr(P, "dense", False))
            mark("emb:pre_chunk")
            dcut = float(spec.cutoff_caps[-1])
            c_starts = chunk_starts(nr, chunk, self._chunk_cuts(geo, nr, chunk))
            mark("emb:chunk_starts")
            c_marks = chunk_marks(
                geo.g, nr, chunk, c_starts, dense=dense_, dense_cutoff=dcut
            )  # once per step: the frontier, the capacities and the chunk set share them
            c_row0, c_above, c_counts = chunk_caps(
                geo.g, nr, chunk, dense=dense_, dense_cutoff=dcut, starts=c_starts, marks=c_marks
            )
            frontier = chunk_frontier(
                geo.g, nr, chunk, c_starts, dense=dense_, dense_cutoff=dcut, marks=c_marks
            )
            # ONE hidden buffer over the rank columns, updated in place, plus the frontier slots (rows a later chunk still reads at their old value)
            mark("emb:frontier")
            xf = torch.zeros(ncr + frontier.nf, spec.hidden, device=dev)
            x0 = xf[R0 : R0 + nr]
            mark("emb:xf")
            self._agree_columns(
                c_row0 + chunk + c_above, dense_
            )  # the kernels see the chunk's columns
            mark("emb:caps")
        for (
            r0,
            rn,
        ) in spans:  # the embedding of the owned atoms (row-chunked when asked: its workspace is sized by the rows of one call)
            rs = slice(r0, r0 + rn)
            gsl = (
                {
                    k: (
                        v[:, rs]
                        if k in ("nbr_disp", "nbr_dist", "nbr_col", "amask", "head_mask")
                        else v
                    )
                    for k, v in geo.g.items()
                }
                | {
                    "nbr_col": owned_first_columns(geo.g, rs)
                }  # the owned-first ids of these rows (derived per chunk: not stored by a local geometry)
                if chunk
                else {**geo.g, "nbr_col": owned_first_columns(geo.g)}
            )
            xr = self._embed(
                gsl,
                P.owned_pos[rs],
                P.owned_z[rs],
                P.owned_sid[rs],
                cell,
                pbc,
                dataset_id,
                charge,
                spin,
            )
            if chunk:
                x0[rs] = xr
            else:
                x0 = xr
            if chunk and r0 in (spans[0][0], spans[1][0] if len(spans) > 1 else -1, spans[-1][0]):
                mark(f"emb:chunk@{r0}")
        self._emb_ws.clear()
        mark("embedding")
        # ---- layers with the real exchange
        sess = self._session(
            "fwd",
            rows=chunk or nr,
            packs=1,
            samples=1,
            slots=self.slots_eff,
            dense_dead=not getattr(P, "dense", False),
            cols=(c_row0 + chunk + c_above)
            if chunk
            else ((P.nc + halo.pad + halo.tail) if self._rect_columns() else 0),
        )
        rt = sess.fwd_plan.runtime
        rt.row0 = _att_row0(geo, self.world)
        halo.sync_extent()  # every rank must pick the same number of exchange groups
        halo_att = halo.as_global()
        halo_att.min_groups = self.halo_exchange_groups
        stats = {"t": 0.0, "n": 0, "first": 0.0, "calls": 0}

        def exchange(local, out):
            timed = (
                out.is_cuda and self.record_exchange_time
            )  # host-synchronised timing (a launch bubble per layer): only when asked
            if timed:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.profiler.record_function("halo_exchange"):
                halo_att.forward(local, out)
            if timed:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if stats["calls"] == 0:
                stats["first"] = dt
            else:
                stats["t"] += dt
                stats["n"] += 1
            stats["calls"] += 1

        if self._rect_columns():
            rt.exchange = exchange
        g = sess.geom(layer_geometry(geo.g))
        layers = spec.layers
        mark("session")
        self.mem["arena_gb"] = sess.arena.layout.total_bytes / 2**30
        if chunk:
            self.chunk_set = build_chunk_set(
                g, nr, chunk, dense=bool(getattr(P, "dense", False)), dense_cutoff=float(spec.cutoff_caps[-1]), row0=c_row0, above_cap=c_above,
                counts=c_counts, starts=c_starts, marks=c_marks,
            )  # fmt: skip
            self.chunk_set.fresh_rows()  # asserts the fresh spans partition the owned rows
            mark("chunk_geometry")
            x_last = self._layers_chunked(
                sess,
                self.chunk_set,
                xf,
                ncr,
                frontier,
                R0,
                nr,
                exchange if self.world > 1 else None,
            )
        else:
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
        mark("layers")
        # ---- head on the owned atoms (row-chunked when asked: the head scope is <= MAX_ROWS rows per call)
        zr = P.owned_z
        stress_parts = []  # (stress (K, 1, 6), live atom count) per head call
        if chunk:
            energy, fparts = None, []
            for r0, rn in spans:
                e_c, f_c, s_c = self._head(
                    x_last[r0 : r0 + rn], P.owned_sid[r0 : r0 + rn], zr[r0 : r0 + rn], dataset_id
                )
                energy = e_c if energy is None else energy + e_c
                fparts.append(f_c)
                stress_parts.append(
                    (s_c, (P.owned_sid[r0 : r0 + rn] >= 0).sum(dtype=torch.float64))
                )  # device count: no host sync (a graphed step captures this body)
            forces = torch.cat(fparts, dim=0) if fparts[0] is not None else None
        else:
            energy, forces, s_c = self._head(x_last, P.owned_sid, zr, dataset_id)
            stress_parts.append((s_c, (P.owned_sid >= 0).sum(dtype=torch.float64)))
        mark("head")
        if chunk and not (
            torch.device(dev).type == "cuda" and torch.cuda.is_current_stream_capturing()
        ):
            # the ChunkSet views the rank geometry (lists, columns): kept past the step it would pin device memory between steps; only its spans stay
            self.chunk_spans = [(c.r0, c.rows, c.fresh0) for c in self.chunk_set.chunks]
            self.chunk_set = None
        if self.world > 1:
            dist.all_reduce(energy, group=self.group)
        stress = self._pool_stress(stress_parts, dataset_id)
        exch_ms = 1e3 * stats["t"] / max(1, stats["n"])
        wk = 2 * spec.heads * spec.head_dim + spec.group_heads[0] * 64
        el = x_last.element_size() if pipe.precision.value != "default" else 2
        if chunk:  # the chunked forward exchanges the fp32 hidden rows
            wk, el = spec.hidden, 4
        return DomainOutputs(
            energy, forces, x_last, ctx, P.nc, halo.n_halo, exch_ms, 1e3 * stats["first"],
            halo.n_halo * wk * el / 1e6, stress,
        )  # fmt: skip

    def _chunk_cuts(self, geo, nr: int, chunk: int) -> list[int]:
        """Rows at which a row chunk must end (``geometry.chunk_starts``' ``cuts``): none by default; the rows are in one Z-order per rank box
        (the MD driver's re-decomposition). A hook for a row order with jumps (and the interior-overlap tests)."""
        return []

    def _layers_chunked(
        self, sess, cs, xf: Tensor, ncr: int, fr, R0: int, nr: int, exchange
    ) -> Tensor:
        """The chunk-local key side: the layer stack of the owned atoms in row chunks, each chunk a VIRTUAL rank. ``xf``: ONE fp32 hidden buffer,
        ``[rank columns (ncr, D) in the attention layout (owned block at R0) | frontier slots (fr.nf, D)]``, updated IN PLACE layer by layer (``fr``:
        :class:`~.geometry.ChunkFrontier`): before a chunk overwrites its fresh rows it saves the ones a later chunk still reads at their old value into
        their frontier slots, and the later chunks gather those rows from there (the key staging's ``src`` and a moved-back chunk's overlap rows), so every
        read sees exactly the value a two-buffer (ping-pong) forward read: bitwise the same step at one buffer less. Halo rows are only written by the
        exchange after the layer. Per layer and chunk (``cs``: :class:`~.geometry.ChunkSet`): the first layer stage over the chunk's shell columns into the
        chunk-sized key buffer (``stage_chunk_keys``), then the chunk's whole layer through the rect plan (rows = chunk, cols = ``cs.cols_cap``; its exchange
        hook copies the block's own key rows), writing the chunk's output rows; then ONE halo exchange of the layer's OUTPUT hidden rows (``D`` fp32 per
        column instead of ``[k | v | gk]``). The moved-back last chunk recomputes rows of its neighbor from the same inputs (identical math)."""
        pipe, dev, spec = self.pipe, self.pipe.device, self.pipe.spec
        lp = sess.fwd_plan
        rt, d = lp.runtime, lp.dims
        arena = sess.arena
        bound = _bound_layer(lp, arena)
        kvg = bound.kvg
        chunk = int(cs.chunks[0].rows)
        shell = [(c.hi - c.lo - chunk) for c in cs.chunks if c.lo is not None]
        s1_rows = (
            S1_ROWS_LARGE if shell and sum(shell) / len(shell) >= 8 * S1_ROWS_LARGE else S1_ROWS
        )
        _KVG_LIVE.pop(
            (kvg.data_ptr(), tuple(kvg.shape)), None
        )  # a fresh (or re-planned) key buffer: unknown contents
        s1sess = self._session(
            "key_stage",
            rows=min(chunk, s1_rows),
            packs=1,
            samples=1,
            slots=self.slots_eff,
            dense_dead=bool(d.dead),
            cols=0,
        )  # the key staging's calls (small M: the shell is staged in groups of S1_ROWS columns, not whole chunks)
        s1p = s1sess.fwd_plan
        xn_scr = torch.empty(chunk, spec.hidden, device=dev, dtype=d.A)
        xn_last = torch.empty(chunk, spec.hidden, device=dev)
        overlapping = any(c.fresh0 for c in cs.chunks)
        xo_scr = torch.empty(chunk, spec.hidden, device=dev) if overlapping else None
        xi_scr = torch.empty(chunk, spec.hidden, device=dev) if overlapping else None
        X = xf[:ncr]
        reads = [frontier_reads(cg, ci, fr, R0, nr, ncr) for ci, cg in enumerate(cs.chunks)]
        # the key staging's gather index and index plan per chunk are layer-invariant (only the values of xf change): built once, not per layer
        srcs, kplans = [], []
        direct_ks = bool(layer_s1_kvg_window(s1p, dev) and kvg.dtype == s1p.dims.A)
        for ci, cg in enumerate(cs.chunks):
            pos, idx, _blk = reads[ci]
            src = cg.src if not pos.numel() else cg.src.index_put((pos,), idx)
            srcs.append(src)
            kplans.append(make_key_stage_plan(s1p, dev, cg, src, True, direct_ks))
        if exchange is not None:
            exchange(X[R0 : R0 + nr], X)  # the halo rows of the embedding output (layer 0's input)
        for layer in range(spec.layers):
            last = layer == spec.layers - 1
            for ci, cg in enumerate(cs.chunks):
                rows_s, slots_s = fr.saves[ci]
                if rows_s.numel():  # the fresh rows a later chunk still reads: save their old value before this chunk overwrites them
                    xf.index_copy_(0, ncr + slots_s, X.index_select(0, R0 + rows_s))
                blk = reads[ci][2]
                f0 = int(cg.fresh0)
                with torch.profiler.record_function("key_stage"):
                    stage_chunk_keys(
                        s1p,
                        s1sess.arena,
                        pipe.layers,
                        layer,
                        cg,
                        xf,
                        kvg,
                        skip_block=True,
                        src=srcs[ci],
                        plan=kplans[ci],
                    )
                b0, c0 = R0 + cg.r0, cg.row0
                rt.row0 = c0
                rt.exchange = (
                    lambda local, out, c0=c0: _copy16(out[c0 : c0 + chunk], local)
                )  # the block's own key rows (16-B elements: the strided qkv view copies at about half the memcpy rate elementwise)
                # an overlapping chunk writes only its FRESH rows: a row's value comes from exactly one chunk (the first that covers it), as the gradient
                # step's row seeds do (the recomputed overlap differs from the earlier chunk's rows in the last bits: other columns / M position).
                # A disjoint chunk: the block's input and output rows are the same rows of X (the final rows stage writes x2 after the layer's last read
                # of its input); a moved-back chunk reads its overlap rows (already overwritten by its predecessor) from the frontier via a scratch tile
                if f0 == 0:
                    xi = xo = X[b0 : b0 + chunk]
                else:
                    xi, xo = xi_scr, xo_scr
                    xi[f0:].copy_(X[b0 + f0 : b0 + chunk])
                    torch.index_select(xf, 0, blk[:f0], out=xi[:f0])
                outs = LayerFwdOutputs(xo, xn_last if last else xn_scr, None, None)
                ldag, _sv, _pn = layer_fwd_dag(
                    lp, LayerFwdInputs(layer, xi, cg.g, None, None), outs, pipe.layers, arena
                )
                ldag.run()
                if f0:
                    X[b0 + f0 : b0 + chunk].copy_(xo_scr[f0:])
            if exchange is not None and not last:
                exchange(X[R0 : R0 + nr], X)  # the halo rows of the next layer's input
        return X[R0 : R0 + nr]

    # ------------------------------------------------------------------------------------------------------------------ embedding options and heads
    def _grad_embedding_fwd_options(self, dataset_id: Tensor, m: int) -> dict:
        """The gradient step's embedding FORWARD options for ``m`` rows: :meth:`_grad_embedding_options`, with the long-range group inside the fused embedding
        forward (``fused_embedding_long_range_from_list``, saved state written) when that row accepts the shape. The BACKWARD plan is
        :meth:`_grad_embedding_bwd_options` (the fused owned-row mode or the shortcut's unfused backward); both read only the saved state + the list
        geometry, which the fused forward produces too. Decided once per (rows, width, options)."""
        opts = self._grad_embedding_options(dataset_id)
        if not opts.get("long_range_via_list"):
            return opts
        key = (int(m), int(self.slots_eff), repr(sorted(opts.items())))
        cache = self.__dict__.setdefault("_grad_fused_embedding_long_range", {})
        if key not in cache:
            cache[key] = (
                self._long_range_fused_embedding_options(opts, int(m), want_saved=True) or opts
            )
        return cache[key]

    def _grad_embedding_bwd_options(self, dataset_id: Tensor, m: int, nc: int) -> dict:
        """The gradient step's embedding BACKWARD options for ``m`` owned rows over ``nc`` local columns: the fused backward's owned-row mode (both groups
        over the image list: exact while every group past 0 is dead or admitted by the shortcut, which ``check_supported_scope`` guarantees) where that row
        is installed, else :meth:`_grad_embedding_options` (the unfused route). An M-row call (``nc`` 0) keeps the latter. Decided once per (rows, width,
        columns, options)."""
        opts = self._grad_embedding_options(dataset_id)
        if not nc:
            return opts
        key = (int(m), int(self.slots_eff), int(nc), repr(sorted(opts.items())))
        cache = self.__dict__.setdefault("_grad_fused_embedding_owned", {})
        if key not in cache:
            pipe = self.pipe
            alt = opts | {"fused_embedding": True, "long_range_via_list": True}
            bp = embedding_bwd_plan(pipe.spec, pipe.precision, pipe.arch, rows=int(m), packs=1, samples=1, slots=self.slots_eff, n_cols=int(nc), device=pipe.device, **alt)  # fmt: skip
            cache[key] = alt if "fused_embedding_bwd" in (bp.options.get("impl") or {}) else opts
        return cache[key]

    def _long_range_fused_embedding_options(
        self, opts: dict, m: int, want_saved: bool = False
    ) -> dict | None:
        """The direct embedding's options with the long-range group inside the FUSED embedding forward (``fused_embedding_long_range_from_list``: groups past
        0 summed over the same image list with their own grid / widths / envelope -- the shortcut's math, exact while every clamped cutoff is inside the
        list cutoff, which ``_long_range_shortcut`` admitted), instead of the unfused ``long_range_via_list`` route whose readout is torch glue. ``None``
        when the forward row refuses this shape / arch (plan-time ``ValueError``): a strict (CUDA kernel) step raises the typed ``BundleUnsupported`` (the
        shortcut is a torch path); a reference pipeline / CPU keeps the shortcut, logged once."""
        pipe = self.pipe
        alt = {k: v for k, v in opts.items() if k != "long_range_via_list"} | {
            "fused_embedding": True,
            "fused_embedding_long_range_from_list": True,
        }
        try:
            embedding_fwd_plan(
                pipe.spec, pipe.precision, pipe.arch, rows=m, packs=1, samples=1, slots=self.slots_eff, want_saved=want_saved, device=pipe.device, **alt,
            )  # fmt: skip
        except ValueError as exc:
            native = (
                getattr(pipe, "arch", None) is not None and torch.device(pipe.device).type == "cuda"
            )
            if native or _route_strict(
                getattr(pipe, "device", None)
            ):  # a native CUDA step never falls back to the torch shortcut
                raise BundleUnsupported(
                    f"the fused embedding rows refused long_range_from_list ({exc}); no torch fallback: the long_range_via_list torch shortcut would serve "
                    "(run the torch reference explicitly: kernel_impl='reference')",
                    FUSED_EMBEDDING_LONG_RANGE_FROM_LIST,
                ) from exc
            _log.warning(
                "domain embedding: fused long_range_from_list refused (%s): the long_range_via_list shortcut serves",
                exc,
            )
            return None
        return alt

    def _pool_stress(self, parts: list, dataset_id: Tensor) -> Tensor | None:
        """The direct head's stress over the whole system from the per-call (row chunk / rank) head outputs. The head reports ``undo(mean over its atoms of the
        raw output)`` (``undo`` = optional ``sinh``, then ``* std + mean`` of the sample's dataset), so the calls are brought back to the raw mean, averaged
        with their live-atom counts (summed over the ranks), and undone once: exact for the linear and the arcsinh transform alike."""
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
        if self.world > 1:
            dist.all_reduce(acc, group=self.group)
            dist.all_reduce(cnt, group=self.group)
        raw = (acc / cnt.clamp_min(1.0)).float()
        out = (torch.sinh(raw) if arc else raw) * sg + mu
        return out.masked_fill(cnt == 0, 0.0)

    # ------------------------------------------------------------------------------------------------------------------ gradient heads
    def run_gradient(
        self,
        pos: Tensor,
        cell: Tensor,
        pbc: Tensor,
        z: Tensor,
        dataset_id: Tensor,
        charge=None,
        spin=None,
        *,
        want_stress: bool = False,
    ) -> DomainGradientOutputs:
        """Forces / stress by the backward chain of a GRADIENT head: forward with the saved sets, the head's unit seed, the reverse layer chain (the
        neighbors' key-side cotangents come back through ``HaloExchange.reverse`` once per layer), the layer-0 input-norm backward, the owned-atom embedding
        backward (``n_cols``), the halo part of ``dpos`` reversed to its owners, and the per-sample virial all-reduced."""
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        pos = _wrapped(
            pos, cell, pbc
        )  # fp64 lattice wrap on an internal copy (the caller's positions are never moved)
        n = int(pos.shape[0])
        if n % 128:
            raise ValueError("DomainStep: n must be a multiple of 128 (tile-aligned ownership)")
        if spec.head_kind != "gradient":
            raise ValueError(
                "run_gradient needs a gradient head (direct heads: forces are row-local, see run)"
            )
        if want_stress and not spec.with_stress:
            raise NotImplementedError(
                "DomainStep.run_gradient: stress requested but this spec has no stress output (with_stress=False)"
            )
        sid = torch.zeros(n, dtype=torch.int32, device=dev)
        w = pipe.embedding_w
        hm = w["dataset_head_mask"][dataset_id.reshape(-1)[0]].reshape(1, -1).expand(n, -1).float()
        lc = list_cutoff_eff(pipe)
        dense = check_supported_scope(
            spec, w, pbc, dataset_id, hm, allow_long_range=False, list_cutoff=lc
        )
        check_no_empty_rank(
            n, self.world, "DomainStep.run_gradient"
        )  # every rank alike, before any collective
        ctx = DomainContext.build(self.rank, self.world, n)
        dense_cut = float(spec.cutoff_caps[-1])
        rc = rank_columns(
            pos, cell, pbc, ctx, lc, max(lc, dense_cut) if dense else None
        )  # live dense heads: the halo reach is the dense cutoff
        geo = self._reported(
            build_rank_geometry,
            rc, pos=pos, cell=cell, pbc=pbc, sid=sid, head_mask=hm, dense_live=torch.ones(n, dtype=torch.int32, device=dev) if dense else None, list_cutoff=lc,
            dense_cutoff=dense_cut, slots=self.slots, native=pipe.native, live_capacity=self.live_capacity,
        )  # fmt: skip
        self._agree_lists(geo)
        halo = HaloExchange.build(ctx, rc.cols[ctx.nr :].to(dev), self.group)
        nr, nc = ctx.nr, rc.n_cols
        cols = rc.cols.to(dev)
        P = SimpleNamespace(
            ctx=ctx, geo=geo, halo=halo, nr=nr, nc=nc, owned_pos=pos[cols][:nr], owned_z=z[cols][:nr].long(), owned_sid=sid[cols][:nr], dense=dense
        )  # fmt: skip
        return self._forward_gradient(P, cell, pbc, dataset_id, charge, spin)

    def _forward_gradient(
        self, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> DomainGradientOutputs:
        """:meth:`_forward_gradient_impl` under the same list-only declaration as :meth:`_forward_direct`."""
        with self.route_report.active(), _list_only(P):
            return self._forward_gradient_impl(P, cell, pbc, dataset_id, charge, spin)

    def _forward_gradient_impl(
        self, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin
    ) -> DomainGradientOutputs:
        """The gradient step from a PREPARED rank (``P``: ctx, geo, halo, owned atoms' positions / element numbers / sample ids, column count)."""
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        ctx, geo, halo, nr, nc = P.ctx, P.geo, P.halo, P.nr, P.nc
        # the row-chunked gradient step: every chunk a virtual rank; its calls see cols_cap columns
        if 0 < self.row_chunk_size < nr:
            if self._gradient_activations_asked == "full":
                raise ValueError(
                    "gradient_activations='full' with a gradient row chunk: the row-chunked step keeps every layer input and recomputes; "
                    "gradient_activations='full' applies only to the unchunked step"
                )
            from .chunked_gradient import forward_chunked_gradient

            return forward_chunked_gradient(self, P, cell, pbc, dataset_id, charge, spin)
        self._agree_columns(
            nc + halo.pad + halo.tail, bool(getattr(P, "dense", False)), will_backward=True
        )
        w = pipe.embedding_w
        # ---- embedding forward with the saved state
        m = nr  # nr is a multiple of 128
        inp = EmbeddingFwdInputs(
            pos=P.owned_pos[None].float().contiguous(), cell=cell.float()[None].contiguous(), pbc=pbc.bool()[None].contiguous(),
            atomic_numbers=P.owned_z[None].contiguous(), sample_id=_sid64(P)[None], dataset_id=_ds1(dataset_id),
            charge=torch.zeros(1, device=dev) if charge is None else charge.reshape(1), spin=torch.ones(1, device=dev) if spin is None else spin.reshape(1),
        )  # fmt: skip
        eopts = self._grad_embedding_fwd_options(dataset_id, m)
        eplan, earena, eouts = self._grad_embedding_ws(m, eopts)
        self.route_report.note_plan(
            "embedding", eplan, fused_embedding_requested=bool(eopts.get("fused_embedding", True))
        )
        pg = {k: geo.g[k] for k in ("nbr_disp", "nbr_dist", "amask", "head_mask")} | {
            "nbr_col": owned_first_columns(geo.g)
        }
        sid32 = getattr(
            P, "owned_sid32", None
        )  # a caller's int32 sid (the plan's own geom buffer, no copy)
        pg["pos"], pg["sid"] = (
            inp.pos,
            (sid32 if sid32 is not None else inp.sample_id.to(torch.int32)),
        )
        pg["static_tail"] = bool(getattr(P, "emb_static_tail", False))
        pg["glue"] = getattr(P, "emb_glue", None)
        embedding_fwd_dag(eplan, inp, eouts, w, earena, external_geom=pg).run()
        x0 = eouts.x0.reshape(m, -1)
        # ---- layers forward (saved sets), exchange forward
        bucket = {"rows": nr, "packs": 1, "samples": 1, "slots": self.slots_eff, "dense_dead": not getattr(P, "dense", False),
                  "cols": (nc + halo.pad + halo.tail) if self._rect_columns() else 0}  # fmt: skip
        save = self._agree_save(bucket)  # the same mode on every rank, or the same typed refusal
        sess = self._session(
            "gradient",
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
                "gradient step: gradient_activations=auto resolved to %s at %d rows",
                sess.fwd_plan.resolved_save.value,
                nr,
            )
        rt, rtb = sess.fwd_plan.runtime, sess.bwd_plan.runtime
        rt.row0 = rtb.row0 = _att_row0(geo, self.world)
        if self._rect_columns():
            halo.sync_extent()  # every rank must pick the same number of exchange groups
            halo_att = halo.as_global()
            halo_att.min_groups = self.halo_exchange_groups  # the attention's key columns are in global order (the embedding's dpos_col reverse below stays owned-first)
            rt.exchange = halo_att.forward
            rtb.reverse_exchange = halo_att.reverse
        g = sess.geom(layer_geometry(geo.g))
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
        if self.atom_energy_hook is not None:
            self.last_atom_energy = self.atom_energy_hook(x_last, P.owned_z)

        # ---- head with the unit seed dE/dx_last (the owning slot), energy summed over the ranks
        def _head_ws():  # one head plan / outputs / arena per row count (no per-call allocation)
            _hp = head_fwd_plan(
                spec, pipe.precision, pipe.arch, rows=nr, packs=1, samples=1, want_saved=True
            )
            return (
                _hp,
                head_outputs_alloc(_hp, dev),
                make_arena(_hp, dev) if _hp.route != "reference" else None,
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
        raw = (
            bool(getattr(P, "raw_outputs", False)) and self.world == 1
        )  # the caller finishes forces / stress (one glue launch)
        energy = houts.energy if raw else houts.energy.clone()
        if self.world > 1:
            dist.all_reduce(energy, group=self.group)
        # ---- reverse layer chain
        # the accumulators / zero cotangent are inputs only: one set per (row count, slots), re-zeroed per call by a same-dtype D2D copy from a zero block (a memcpy node in the graph;
        # torch.zeros and zero_() are fill KERNELS in a captured step)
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
        # ---- layer-0 input-norm backward (dx0 = dx_res + rms_bwd(x0, g_in, dxn0)), then the owned-atom embedding backward with column-sized dpos (the fused
        # backward's owned-row mode where installed, :meth:`_grad_embedding_bwd_options`); the forward's long-range-from-list options must not reach
        # embedding_bwd_plan
        bopts = self._grad_embedding_bwd_options(dataset_id, m, nc if self.world > 1 else 0)
        bkey = (
            int(m),
            int(self.slots_eff),
            int(nc if self.world > 1 else 0),
            repr(sorted(bopts.items())),
        )

        def _bwd_ws():  # one backward plan / arena / outputs per (rows, width, columns, options)
            _bp = embedding_bwd_plan(spec, pipe.precision, pipe.arch, rows=m, packs=1, samples=1, slots=self.slots_eff, n_cols=nc if self.world > 1 else 0, device=dev, **bopts)  # fmt: skip
            return _bp, embedding_arena(_bp, dev), embedding_bwd_outputs(_bp, dev)

        bplan, barena, bouts = self._ws_get("_grad_embbwd_ws", bkey, _bwd_ws, 4)
        self.route_report.note_plan("embedding_bwd", bplan)
        # engagement proof: the embedding implementations this call's fwd / bwd plans actually took
        self.emb_impl = {
            "fwd": sorted((eplan.options.get("impl") or {}).values()) if isinstance(eplan.options.get("impl"), dict) else None,
            "bwd": sorted((bplan.options.get("impl") or {}).keys()) if isinstance(bplan.options.get("impl"), dict) else None,
            "fwd_fused_embedding": "fused_embedding" in (eplan.options.get("impl") or {}), "bwd_fused_embedding": "fused_embedding_bwd" in (bplan.options.get("impl") or {}),
            "long_range_from_list": bool(eplan.options.get("fused_embedding_long_range_from_list")) and bool(bplan.options.get("fused_embedding_long_range_from_list")),
        }  # fmt: skip
        if "fused_embedding_bwd" in bplan.options.get("impl", {}):
            # the fused backward folds layer 0's input-norm backward in: it takes the residual cotangent and dxn0 (the single-GPU pipeline does the same)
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
            return DomainGradientOutputs(
                energy,
                bouts.dpos.reshape(nr, 3),
                bouts.virial if spec.with_stress else None,
                ctx,
                nc,
                halo.n_halo,
            )
        dpos = bouts.dpos.reshape(nr, 3).clone()
        if self.world > 1:  # the halo columns' cotangent goes back to the owners
            (halo.reverse_owned_first if self.static_exchange else halo.reverse)(
                bouts.dpos_col, dpos
            )
        forces = -dpos
        stress = None
        if spec.with_stress:
            vir = bouts.virial.clone()
            if self.world > 1:
                dist.all_reduce(vir, group=self.group)
            cl = cell.float()
            vol = (cl[0] * torch.linalg.cross(cl[1], cl[2])).sum().abs().clamp_min(1e-12)
            stress = vir.reshape(-1, 9).index_select(1, self._voigt_idx) / vol
        return DomainGradientOutputs(energy, forces, stress, ctx, nc, halo.n_halo)

    def run_gradient_local(
        self,
        owned_pos: Tensor,
        owned_z: Tensor,
        n_total: int,
        cell: Tensor,
        pbc: Tensor,
        dataset_id: Tensor,
        charge=None,
        spin=None,
        *,
        want_stress: bool = False,
    ) -> DomainGradientOutputs:
        """The gradient step of the owned-atoms-only input of :meth:`run_local` (no per-total-atom array, neighbor-exchange halo, geometry from the local
        columns) with the backward chain, forces per owned atom (row ``i`` = gid ``ctx.row0 + i``) and the all-reduced virial / stress."""
        self.check_deferred()  # the previous call's deferred guards
        spec = self.pipe.spec
        if spec.head_kind != "gradient":
            raise ValueError(
                "run_gradient_local needs a gradient head (direct heads: use run_local)"
            )
        if want_stress and not spec.with_stress:
            raise NotImplementedError(
                "DomainStep.run_gradient_local: stress requested but this spec has no stress output (with_stress=False)"
            )
        P, nr_real = self._local_prepared(owned_pos, owned_z, n_total, cell, pbc, dataset_id)
        out = self._forward_gradient(P, cell, pbc, dataset_id, charge, spin)
        if nr_real != P.nr:
            out.forces = out.forces[:nr_real]
            out.ctx = DomainContext.build(self.rank, self.world, int(n_total))
        return out

    # ------------------------------------------------------------------------------------------------------------------ the decomposition epoch
    # Everything that needs host reads (the halo selection with a skin, the exchange plan, the support checks) is done once per epoch; a step inside the
    # epoch is device-only (halo positions by the fixed exchange, lists on the current positions, embedding, layers, head, backward) -- the unit a CUDA
    # graph can capture.
    def prepare_halo(
        self,
        owned_pos: Tensor,
        owned_z: Tensor,
        n_total: int,
        cell: Tensor,
        pbc: Tensor,
        dataset_id: Tensor,
        skin: float = 0.0,
    ) -> SimpleNamespace:
        pipe, spec = self.pipe, self.pipe.spec
        self.check_deferred()  # the previous epoch's deferred guards (an epoch boundary or a re-halo: host reads are fine here)
        if n_total % 128:
            raise ValueError("DomainStep: n must be a multiple of 128 (tile-aligned ownership)")
        if self.below_cap is None:
            raise ValueError(
                "prepare_halo needs the static layout (options.halo_capacity_lower / halo_capacity_upper)"
            )
        check_no_empty_rank(
            int(n_total), self.world, "DomainStep.prepare_halo"
        )  # every rank alike, before any collective
        ctx = DomainContext.build(self.rank, self.world, int(n_total))
        nr = ctx.nr
        if int(owned_pos.shape[0]) != nr:
            raise ValueError(f"owned_pos has {int(owned_pos.shape[0])} rows, this rank owns {nr}")
        raw_pos = owned_pos
        wrap = None  # the epoch's lattice shift of the owned rows (fp64, (nr, 3)): held fixed until the next prepare (the lists are built on the wrapped positions)
        if bool(pbc.any()):
            wrap = wrap_shift(
                owned_pos,
                cell.to(owned_pos.device).reshape(3, 3),
                pbc.to(owned_pos.device).reshape(3),
            )
            owned_pos = (owned_pos.double() - wrap).to(owned_pos.dtype)
        w = pipe.embedding_w
        hm = w["dataset_head_mask"][dataset_id.reshape(-1)[0]].reshape(1, -1).expand(nr, -1).float()
        lc = list_cutoff_eff(pipe)
        dense = check_supported_scope(
            spec,
            w,
            pbc,
            dataset_id,
            hm,
            allow_long_range=spec.head_kind != "gradient",
            list_cutoff=lc,
        )
        desc = DomainDescriptor.from_owned(
            owned_pos, cell, pbc, int(n_total), self.rank, self.world, self.group
        )
        reach = (
            max(lc, float(spec.cutoff_caps[-1])) if dense else lc
        )  # the interaction reach the halo must keep complete (without the skin)
        lh = neighbor_halo(
            owned_pos, owned_z, ctx, desc, reach + float(skin), self.group
        )  # the halo reaches a skin further: it stays valid while atoms move < skin / 2 (and, with a moving cell, while halo_budget() holds)
        lh.n_below = int((lh.gid < ctx.row0).sum())
        self._agree_capacity(lh.n_below, int(lh.gid.numel()) - lh.n_below)
        self._agree_budget(lh.n_below, int(lh.gid.numel()) - lh.n_below, nr, dense)
        halo = halo_exchange_of(lh, ctx, self.group, self.below_cap, self.above_cap)
        if self.static_exchange:
            halo = StaticHaloExchange(halo)
        # the epoch's list width (host reads allowed here): the live width at the epoch's positions + EPOCH_LIST_MARGIN, the same on every rank (all-reduced
        # MAX) and never below the previous epoch's (``epoch_list_width``): a captured driver keeps its shapes and re-warms only when it grew
        lw, _ = local_list_width(
            owned_pos, lh, ctx, cell=cell, pbc=pbc, list_cutoff=lc, slots=self.slots, native=pipe.native, below_cap=self.below_cap,
            above_cap=self.above_cap, live_margin=EPOCH_LIST_MARGIN,
        )  # fmt: skip
        t = torch.tensor(
            [max(lw, int(getattr(self, "epoch_list_width", 0) or 0))],
            dtype=torch.long,
            device=owned_pos.device,
        )
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.group)
        self.epoch_list_width = int(t[0])
        return SimpleNamespace(
            ctx=ctx, nr=nr, lh=lh, halo=halo, hm=hm, lc=lc, skin=float(skin), cell=cell, pbc=pbc, dataset_id=_ds1(dataset_id),
            owned_z=owned_z.long(), ref_pos=raw_pos.detach().clone(), wrap_shift=wrap, dense=dense, list_width=self.epoch_list_width,
            reach=reach, sigma_min=1.0, strain_F=None,
        )  # fmt: skip

    @staticmethod
    def halo_budget(E: SimpleNamespace) -> float:
        """The residual displacement (A) an atom may have from its (affinely strained) epoch position before the epoch's halo may miss a pair: ``(skin - (1 - s)(reach + skin)) / 2`` with
        ``s = E.sigma_min`` in (0, 1], the shrink factor of the cell since the epoch was bound (an NPT / NPH run: ``E.sigma_min = min_a w_a(now) / w_a(epoch)`` over the perpendicular
        cell widths, set every step by the MD model; a fixed cell: ``s = 1`` and the budget is ``skin / 2``). The halo was selected at ``reach + skin`` in the epoch cell; a pair that was
        out of it can be at distance ``s (reach + skin) - 2 d`` in the strained cell, which must stay >= ``reach``."""
        s = float(E.sigma_min)
        return 0.5 * (float(E.skin) - (1.0 - s) * (float(E.reach) + float(E.skin)))

    def halo_drift(self, E: SimpleNamespace, owned_pos: Tensor) -> float:
        """The largest displacement (A) of an atom of ANY rank from its epoch position (one all-reduce MAX and one host read). With a moving cell (``E.strain_F``, the deformation gradient of
        the cell since the epoch was bound) the reference is the epoch position carried along by the strain, ``ref_pos @ F``: the AFFINE part of the displacement is accounted for by
        ``E.sigma_min`` in :meth:`halo_budget`, only the residual counts here."""
        if int(owned_pos.shape[0]):
            ref = (
                E.ref_pos
                if getattr(E, "strain_F", None) is None
                else (E.ref_pos.double() @ E.strain_F).to(owned_pos.dtype)
            )
            d = (owned_pos - ref).norm(dim=1).max().reshape(1).double()
        else:
            d = torch.zeros(1, dtype=torch.float64, device=owned_pos.device)
        if self.world > 1:
            dist.all_reduce(d, op=dist.ReduceOp.MAX, group=self.group)
        return float(d.item())

    def halo_expired(self, E: SimpleNamespace, owned_pos: Tensor) -> bool:
        """True when an atom of ANY rank moved more than ``skin / 2`` from its epoch position: the epoch's halo may miss a pair (one all-reduce MAX and one host read)."""
        return self.halo_drift(E, owned_pos) > self.halo_budget(E)

    def _ensure_epoch_halo(self, E: SimpleNamespace, owned_pos: Tensor) -> None:
        """The exactness guard of an epoch step: when an atom of any rank moved more than the epoch budget (``skin / 2`` at a fixed cell, :meth:`halo_budget`) since the epoch was prepared, the epoch's halo
        (selected a skin beyond the reach) may miss a pair, so the halo plan is re-selected IN PLACE on the current positions (``prepare_halo`` on the same
        decomposition; the caller's ``E`` stays the bound object) before the step runs. Every rank takes the same branch (the drift is all-reduced). A
        CAPTURED step cannot host-read: its driver checks :meth:`halo_expired` between replays (a per-step driver every step)."""
        if owned_pos.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        d = self.halo_drift(E, owned_pos)
        budget = self.halo_budget(E)
        if d <= budget:
            return
        fresh = self.prepare_halo(
            owned_pos, E.owned_z, E.ctx.n, E.cell, E.pbc, E.dataset_id, E.skin
        )
        rehalos = getattr(E, "rehalos", 0) + 1
        E.__dict__.update(vars(fresh))
        E.rehalos = rehalos
        self.rehalos = getattr(self, "rehalos", 0) + 1
        if self.rank == 0:
            _log.warning(
                "domain epoch: an atom moved %.3f A > the epoch budget %.3f A (skin / 2, less the cell strain's share) since the epoch was prepared: halo re-selected (re-halo %d of this epoch)",
                d, budget, rehalos,
            )  # fmt: skip

    def _epoch_prepared(self, E: SimpleNamespace, owned_pos: Tensor) -> SimpleNamespace:
        """The device-only half of a step: halo positions refreshed by the epoch's exchange, then the geometry on the current positions (the halo first
        re-selected when an atom left ``skin / 2``: :meth:`_ensure_epoch_halo`)."""
        self._ensure_epoch_halo(
            E, owned_pos
        )  # (the drift is measured on the raw positions: ``E.ref_pos`` holds the raw epoch positions)
        if (
            E.wrap_shift is not None
        ):  # the epoch's fixed lattice shift: n is held until the next rebuild, so no atom jumps between reused lists
            owned_pos = (owned_pos.double() - E.wrap_shift).to(owned_pos.dtype)
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        halo_g, nr, lh = E.halo.as_global(), E.nr, E.lh
        rows = halo_g.pad + nr + halo_g.n_halo + halo_g.tail
        buf = torch.empty(rows, 3, dtype=owned_pos.dtype, device=dev)
        halo_g.forward(owned_pos.contiguous(), buf)
        nb, pd = lh.n_below, halo_g.pad
        hp = torch.cat([buf[pd : pd + nb], buf[pd + nb + nr : pd + nb + nr + halo_g.n_above]])
        cur = LocalHalo(lh.gid, hp, lh.z, lh.send_idx, lh.send_splits, lh.recv_splits, lh.n_below)

        def build(width: int | None):
            # width None: the live width + EPOCH_LIST_MARGIN (rounded to 32, <= slots); else that fixed width (the epoch's shapes stay put)
            return build_local_geometry(
                owned_pos, cur, E.ctx, cell=E.cell, pbc=E.pbc, head_mask=E.hm, list_cutoff=E.lc, dense_cutoff=float(spec.cutoff_caps[-1]),
                slots=self.slots if width is None else width, native=pipe.native, live_capacity=width is None, below_cap=self.below_cap,
                above_cap=self.above_cap, dense=E.dense, live_margin=EPOCH_LIST_MARGIN,
                dense_csr=not 0 < self.row_chunk_size < nr, compact_lists=self._compact_lists(nr),
            )  # fmt: skip

        # The epoch's list width (C of every per-slot array: 20 B per slot and owned row in the lists alone): set by prepare_halo (the live width at the
        # epoch's positions plus headroom) and kept by every step (fixed shapes: the captured step). A step whose live count passed it rebuilds at a new live
        # width (eager: one host read of the max count; a captured step cannot, so it sets ``E.list_over`` and its driver re-prepares the epoch).
        w = getattr(E, "list_width", None)
        geo = build(w)
        capturing = owned_pos.is_cuda and torch.cuda.is_current_stream_capturing()
        if w is None:
            E.list_width = stored_list_width(geo.g)
        elif not capturing:
            cmax = int(geo.nbr_cnt.max()) if nr else 0
            if cmax > w and w < self.slots:
                del geo
                geo = build(None)
                E.list_width = stored_list_width(geo.g)
                self.epoch_list_width = max(
                    int(getattr(self, "epoch_list_width", 0) or 0), E.list_width
                )
                E.list_regrows = getattr(E, "list_regrows", 0) + 1
                _log.warning(
                    "domain epoch (rank %d): a list count %d passed the epoch's list width %d: rebuilt at width %d",
                    self.rank, cmax, w, E.list_width,
                )  # fmt: skip
        else:
            E.list_over = geo.nbr_cnt.max() > w  # device flag for the captured step's driver
        self._agree_lists(geo)
        return SimpleNamespace(
            ctx=E.ctx, geo=geo, halo=E.halo, nr=nr, nc=nr + E.halo.n_halo, owned_pos=owned_pos, owned_z=E.owned_z,
            owned_sid=torch.zeros(nr, dtype=torch.int32, device=dev), dense=E.dense,
        )  # fmt: skip

    def predict_direct(
        self, E: SimpleNamespace, owned_pos: Tensor, charge=None, spin=None
    ) -> DomainOutputs:
        """The DIRECT-head step of an epoch (:meth:`prepare_halo`): same outputs as :meth:`run_local` at these positions (while no atom left the skin); row-chunked
        when ``options.row_chunk_size`` is set (direct forces have no backward, so the owned atoms per rank are not bounded by the gradient step's single-call scope)."""
        if self.pipe.spec.head_kind == "gradient":
            raise ValueError(
                "predict_direct needs a direct head (gradient heads: predict_gradient)"
            )
        self.mem = {"marks": []}
        self.chunk_set = None  # the previous step's chunk layouts (they view its rank geometry) must not live into this step
        mark = self._mark_fn(
            owned_pos.is_cuda and not torch.cuda.is_current_stream_capturing()
        )  # eager only: a captured step must not touch the allocator stats
        mark("start")
        P = self._epoch_prepared(E, owned_pos)
        mark("epoch_geometry")
        return self._forward_direct(P, mark, E.cell, E.pbc, E.dataset_id, charge, spin)

    def predict_gradient(
        self, E: SimpleNamespace, owned_pos: Tensor, charge=None, spin=None
    ) -> DomainGradientOutputs:
        """The gradient step of an epoch (:meth:`prepare_halo`): same outputs as :meth:`run_gradient_local` at these positions (while no atom left the skin)."""
        P = self._epoch_prepared(E, owned_pos)
        return self._forward_gradient(P, E.cell, E.pbc, E.dataset_id, charge, spin)
