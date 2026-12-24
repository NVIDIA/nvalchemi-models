# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ROW-CHUNKED gradient step of :class:`~.step.DomainStep` (a gradient head with ``options.gradient_row_chunk_size`` > 0).

Every row chunk is a VIRTUAL rank (``geometry.ChunkGeometry``: the chunk's rows plus the key columns its attention reaches, in a chunk-local layout of
``cols_cap`` columns), so no bundle call sees more than ``chunk`` rows and the owned atoms per rank are not bounded by the bundles' single-call row scope.

* Forward: the embedding per chunk; per layer, the first layer stage over every chunk's columns into the chunk key buffer (``stage_chunk_keys``) and the
  chunk's layer; the layer outputs of the owned atoms land in a rank-column hidden buffer ``X[l + 1] (n_cols_rank, D)`` whose halo rows ONE hidden-width
  exchange fills. Every layer input ``X[l]`` is kept (save = recompute): ``4 D`` bytes per rank column and layer.
* Backward, per layer from the last to the first, per chunk: the key buffer again (``stage_chunk_keys`` with the window's pre-norm k), the chunk's layer forward
  recomputed from ``X[l]``, the layer backward with :class:`~.._backends.cute.layers.stage.ColumnBwd`: the attention backward's column cotangents stay
  chunk-local (the rect backward overwrites its column outputs per call), the qkv backward runs over the chunk's column window and the cotangent of every
  window column's normalised input (plus the column-sized ``dpos``) is scatter-ADDED into one rank buffer ``G (n_cols_rank, D + 3)``. After the layer's
  chunks ONE reverse halo exchange of ``G`` hands the owners their rows: the next (lower) layer's ``dn`` and the geometry accumulator ``dpos_acc``.
* The layer-0 input-norm backward and the embedding (forward recomputed with the saved state, then backward with ``n_cols``) per chunk; the column-sized
  ``dpos_col`` and the virial are summed over the chunks, then reversed to the owners / all-reduced as in the one-call step.

A moved-back last chunk (``nr % chunk != 0``: ``fresh0`` rows already belong to the previous chunk) runs with ZERO seeds on those rows (every backward
output is linear in the seeds, so they contribute exactly nothing) and hands back only its fresh rows.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import Tensor

from .. import gemm as gc
from ..attention.list_column_gradient import col_scatter_add
from ..embedding.stage import (
    embedding_arena,
    embedding_bwd_outputs,
    embedding_bwd_plan,
    embedding_bwd_run,
    embedding_fwd_dag,
    embedding_fwd_outputs,
    embedding_fwd_plan,
)
from ..layers.stage import (
    ColumnBwd,
    column_bwd_scratch,
    layer_bwd_dag,
    layer_fwd_dag,
)
from ..layers.stage import _bound as _bound_layer
from ..output_heads.stage import (
    head_fwd_plan,
    head_fwd_run,
    head_outputs_alloc,
    make_arena,
)
from ..periodic_dense.step import _ds1
from ..planning.contracts import (
    EmbeddingBwdInputs,
    EmbeddingFwdInputs,
    HeadFwdInputs,
    LayerBwdInputs,
    LayerBwdOutputs,
    LayerFwdInputs,
    LayerFwdOutputs,
    LayerSaved,
    SaveMode,
)
from ..planning.kernel_state import side_stream
from .geometry import (
    build_chunk_set,
    chunk_caps,
    chunk_marks,
    chunk_starts,
    layer_geometry,
    owned_first_columns,
    with_lists,
)
from .step import _KVG_LIVE, DomainGradientOutputs, _att_row0, stage_chunk_keys

__all__ = ["UNORDERED_WINDOW_FRACTION", "forward_chunked_gradient", "warn_if_unordered"]


def _rows_geom(g: dict, rs: slice) -> dict:
    """The embedding's external geometry of owned rows ``rs`` (owned-first column space: ``nbr_col`` indexes the rank's columns); a compact rank
    geometry's lists rebuilt for these rows."""
    if "nbr_dist" not in g:
        nd, ndist = g["_lists"].rows(rs.start, rs.stop - rs.start)
        return (
            {"nbr_disp": nd[None], "nbr_dist": ndist[None]}
            | {k: g[k][:, rs] for k in ("amask", "head_mask")}
            | {"nbr_col": owned_first_columns(g, rs)}
        )
    return {k: g[k][:, rs] for k in ("nbr_disp", "nbr_dist", "amask", "head_mask")} | {
        "nbr_col": owned_first_columns(g, rs)
    }


_log = logging.getLogger(__name__)
_UNORDERED_WARNED = False
UNORDERED_WINDOW_FRACTION = 0.9  # one chunk's column window above this share of the rank's columns (with nr > 4 chunks) means the rows are not spatially ordered


def warn_if_unordered(window_cols: int, rank_cols: int, nr: int, chunk: int) -> bool:
    """Log ONCE (never raise: the step is legal, just slow) when one chunk's attention column window spans ~all of the rank's columns although the rank owns more than 4 chunks:
    the owned rows are not in a spatial order (the decomposition's domain order, ``context.domain_order``), every chunk is scattered over the whole system and the dense attention
    cost scales ~N^2. Returns whether the condition holds (the log is once per process)."""
    global _UNORDERED_WARNED
    bad = int(nr) > 4 * int(chunk) and int(window_cols) > UNORDERED_WINDOW_FRACTION * int(rank_cols)
    if bad and not _UNORDERED_WARNED:
        _UNORDERED_WARNED = True
        _log.warning(
            "chunked gradient: a chunk's column window is %d of the rank's %d columns (%d owned rows, chunk %d): rows are not spatially ordered; dense attention cost scales "
            "~N^2; order rows spatially (context.domain_order) before the step",
            int(window_cols),
            int(rank_cols),
            int(nr),
            int(chunk),
        )
    return bad


def _copy_async(side, dst: Tensor, src: Tensor):
    """``dst.copy_(src)`` on the side stream after the current stream's queued work (``src`` must stay alive until the returned event); returns the completion
    event, or None for a synchronous copy (no side stream: CPU)."""
    if side is None:
        dst.copy_(src)
        return None
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        dst.copy_(src, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record(side)
    return ev


def _embed_rows(
    step,
    geo,
    P,
    cell,
    pbc,
    dataset_id,
    charge,
    spin,
    *,
    n_c: int,
    D: int,
    a0: int,
    chunk: int,
    own: slice,
    halo_att,
) -> Tensor:
    """The layer-0 input ``X[0] (n_c, D)``: the owned rows' embedding chunk by chunk into a fresh rank-column buffer, then its halo rows by the forward
    exchange (the step's start; the offloaded backward rebuilds ``X[0]`` the same way: bitwise)."""
    nr, dev = int(P.nr), P.owned_pos.device
    x0 = torch.zeros(n_c, D, device=dev)
    for r0 in range(0, nr, chunk):
        rs = slice(r0, min(nr, r0 + chunk))
        x0[a0 + r0 : a0 + rs.stop] = step._embed(
            {**geo.g, **_rows_geom(geo.g, rs)}, P.owned_pos[rs], P.owned_z[rs], P.owned_sid[rs], cell, pbc, dataset_id, charge, spin,
        )  # fmt: skip
    step._emb_ws.clear()
    if halo_att is not None:
        halo_att.forward(x0[own], x0)
    return x0


class _HostPinned:
    """EXACT-size pinned host buffers: a pageable tensor page-locked with cudaHostRegister. ``torch.empty(..., pin_memory=True)`` goes through the
    caching host allocator, which rounds every block up to the next power of two: a large layer buffer takes up to twice its size, and several of them
    can exhaust the node's host memory. Registered memory is pinned for the
    copy engines (non_blocking copies stay asynchronous); a buffer is unregistered when replaced."""

    _registered: dict[int, int] = {}

    @classmethod
    def alloc(cls, shape) -> Tensor:
        t = torch.empty(shape)
        nbytes = t.numel() * t.element_size()
        rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)
        if int(rc) != 0:  # registration refused: the caching allocator (rounded, but pinned)
            return torch.empty(shape, pin_memory=True)
        cls._registered[t.data_ptr()] = nbytes
        return t

    @classmethod
    def release(cls, t: Tensor | None) -> None:
        if t is not None and cls._registered.pop(t.data_ptr(), None) is not None:
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())


def _ensure(X: list, i: int, build) -> None:
    """``build()`` (which sets ``X[i]``) unless ``X[i]`` is resident."""
    if X[i] is None:
        build()


def _dn_host_for(hostbuf: dict, host_buf, kept, L: int):
    """Where the streamed dn of layer ``layer``'s reverse goes, WITHOUT a host buffer of its own (each pinned layer is large on a large rank;
    one more can exhaust the node's host memory): above the top kept input K (> 0), the ``"stage"`` buffer (free between the recompute chains: a chain's stage D2H runs
    on the side stream after the current stream's dn reads); from K down, ``hostbuf[K]`` (dead once X[K] is resident for its backward)."""
    _HostPinned.release(
        hostbuf.pop("dn", None)
    )  # an older step's / code path's own dn buffer: released
    tops = [k for k in range(1, L) if kept(k)]
    if not tops:
        return lambda layer: host_buf("dn")
    top = max(tops)
    return lambda layer: host_buf("stage") if layer > top else host_buf(top)


class _DnBuffer:
    """The owned rows' previous-layer input-norm cotangent ``dn`` of the chunked backward: the ``[:, :D]`` view of ONE persistent device reverse buffer
    ``locb (nr, D + 3)``, or, streamed (``host`` given: the offload on CUDA, the pinned offload), a pinned HOST buffer between the reverse
    exchanges. Every chunk reads only its own rows of dn, once, at its start, and nothing writes it during the chunk loop (the new cotangents go to G),
    so the device buffer exists only from a reverse until its D2H: one nr x D fp32 less at the backward-layer peak. Same values through host memory: bitwise."""

    def __init__(self, nr: int, D: int, chunk: int, dev, host) -> None:
        # ``host``: a callable layer -> the pinned (nr, D) buffer that holds the dn layer ``layer``'s reverse produces (a buffer already dead at that
        # point: no host buffer of its own), or None (the device buffer)
        self.nr, self.D, self.chunk, self.dev, self.host_for = nr, D, chunk, dev, host
        self.host: Tensor | None = None
        self.valid = False  # streamed: the top layer's dn is zero (no layer above it)
        self.locb = None if host is not None else torch.zeros(nr, D + 3, device=dev)
        self.streamed = host is not None

    def rows(self, out: Tensor, rows: slice) -> Tensor:
        """``out`` = these rows of dn (from the host when streamed; ordered on the current stream after the D2H that wrote them)."""
        if not self.streamed:
            return out.copy_(self.locb[rows, : self.D])
        if not self.valid:
            return out.zero_()
        return out.copy_(self.host[rows], non_blocking=True)

    def reverse_target(self) -> Tensor:
        """The device buffer a layer's reverse exchange writes (streamed: a fresh one)."""
        return self.locb if not self.streamed else torch.zeros(self.nr, self.D + 3, device=self.dev)

    def reverse_done(self, locb: Tensor, layer: int) -> Tensor | None:
        """After the reverse (and the dpos part's use): streamed, dn to the host in row blocks (a strided (nr, D) view would need a full contiguous
        temporary) and the device buffer released."""
        if not self.streamed:
            return locb
        self.host = self.host_for(
            layer
        )  # written on the current stream: after this layer's chunk reads of the previous dn
        for b0 in range(0, self.nr, self.chunk):
            b1 = min(self.nr, b0 + self.chunk)
            self.host[b0:b1].copy_(locb[b0:b1, : self.D], non_blocking=True)
        self.valid = True
        return None


def forward_chunked_gradient(step, P, cell: Tensor, pbc: Tensor, dataset_id: Tensor, charge, spin):
    """The row-chunked gradient step from a PREPARED rank (``P`` as in ``DomainStep._forward_gradient``)."""
    pipe, spec, dev = step.pipe, step.pipe.spec, step.pipe.device
    ctx, geo, halo, nr, nc = P.ctx, P.geo, P.halo, P.nr, P.nc
    chunk, D, L = int(step.row_chunk_size), int(spec.hidden), int(spec.layers)
    if step.grad_full_layers:
        raise NotImplementedError(
            "the row-chunked gradient step keeps layer inputs only (gradient_layers_kept must be 0)"
        )
    w = pipe.embedding_w
    multi = step.world > 1 or step.below_cap is not None
    # the rank attention layout: [pad | below | owned | above | tail]
    n_lay = int(geo.g.get("att_pos", geo.g["pos"]).shape[1])
    att_row0 = _att_row0(geo, step.world)
    # the chunk layout's capacities first: the per-call column count the attention kernels see is refused on every rank alike before any launch
    dense = bool(getattr(P, "dense", False))
    c_starts = chunk_starts(
        nr, chunk, step._chunk_cuts(geo, nr, chunk)
    )  # the forward's chunk starts (cuts: interior overlaps, fresh0 > 0)
    c_marks = chunk_marks(
        geo.g, nr, chunk, c_starts, dense=dense, dense_cutoff=float(spec.cutoff_caps[-1])
    )
    c_row0, c_above, c_counts = chunk_caps(
        geo.g,
        nr,
        chunk,
        dense=dense,
        dense_cutoff=float(spec.cutoff_caps[-1]),
        starts=c_starts,
        marks=c_marks,
    )
    step._agree_columns(int(c_row0) + chunk + int(c_above), dense, will_backward=True)
    halo_att = None
    # the rank-column buffers (X[l], G) hold the REAL columns only, ``[below | owned | above | dump]`` (``col_off`` = the layout's dead front columns;
    # the static caps' pad / tail columns are never allocated): (n_lay - n_c) x (2 X + G) rows less, bitwise the same
    col_off, n_c = 0, n_lay
    if multi:
        halo.sync_extent()  # every rank must pick the same number of exchange groups
        halo_att = halo.as_global()
        col_off = int(halo_att.pad)
        halo_att = halo_att.compact()
        n_c = int(halo_att.n_below) + nr + int(halo_att.n_above) + 1
        halo_att.min_groups = step.halo_exchange_groups
    a0 = att_row0 - col_off  # the owned block's first row in the rank-column buffers
    if col_off and a0 != int(halo_att.n_below):
        raise RuntimeError(
            f"compact columns: the layout's owned row {att_row0} - pad {col_off} != the halo below {halo_att.n_below}"
        )
    own = slice(a0, a0 + nr)
    # the rank's REAL columns: the compact buffers without the dump row, else the layout's (compact mode's n_lay includes the static caps' dead pad / tail columns)
    warn_if_unordered(
        int(c_row0) + chunk + int(c_above), n_c - 1 if col_off or n_c != n_lay else n_lay, nr, chunk
    )

    # ---- embedding of the owned rows, chunk by chunk (no saved state: the backward recomputes it per chunk)
    # layer inputs over the rank columns (dead pad / tail rows stay zero)
    # segment checkpointing (``step.gradient_checkpoint_every_layers`` = k > 1): only the inputs of layers l % k == 0 are kept; the backward recomputes a segment's
    # inputs from its checkpoint (the same forward calls in the same order: bitwise) when it enters the segment. k <= 1: every input kept.
    kseg = int(step.gradient_checkpoint_every_layers)
    owned_only = bool(
        step.gradient_inputs_owned_only
    )  # kept inputs as OWNED rows only, halo rows re-exchanged in the backward

    # host offload (``options.gradient_inputs_on_host``): a kept input's owned rows go to a persistent PINNED host buffer (one per layer, kept across steps) on a
    # side stream right after the layer's forward, and come back (prefetched on the side stream while the layer above finishes) for the backward: the
    # copies are exact, so bitwise equal to the default. Without CUDA (the CPU / gloo tests) the "host" buffer is a plain tensor and the copies are synchronous.
    offload = bool(step.gradient_inputs_on_host)
    cuda = dev.type == "cuda"
    side = side_stream(dev) if (offload and cuda) else None
    hostbuf: dict = getattr(step, "_xo_host", None) if offload else None
    if offload and hostbuf is None:
        hostbuf = step._xo_host = {}
    out_ev: dict = {}  # layer -> event of its copy-out
    pre: dict = {}  # layer -> (device buffer, event) of its prefetch
    # Streamed forward (with the offload): a layer's OUTPUT rows go chunk by chunk to the pinned host buffer of the next layer (``hostbuf[l + 1]`` when that input is kept,
    # else the one ``"stage"`` buffer), and the next layer's full rank-column input is materialized from the host only AFTER the layer's own full input is released: the forward /
    # the recompute chain never holds two full (n_c, D) buffers (two full buffers are large on a large rank). The values pass through host memory: bitwise the same.
    stream = offload
    host_valid: set = (
        set()
    )  # layers whose kept input is already in hostbuf (so the device copy is rebuildable)
    oscr = (
        [torch.empty(chunk, D, device=dev) for _ in range(2)] if stream else None
    )  # the chunk outputs on their way to the host (double buffer)
    o_ev: list = [None, None]

    def host_buf(key):
        h = hostbuf.get(key)
        if h is None or h.shape != (nr, D):
            _HostPinned.release(hostbuf.pop(key, None))  # free the old size first
            h = hostbuf[key] = _HostPinned.alloc((nr, D)) if cuda else torch.empty(nr, D)
        return h

    def kept(layer: int) -> bool:
        return kseg <= 1 or layer % kseg == 0

    X: list = [None] * L  # full rank-column inputs (n_lay, D) currently resident
    Xo: list = [None] * L  # owned-row copies (nr, D) of kept inputs (``owned_only``)
    # with the offload, X[0] (the embedding output) has NO host copy: the backward rebuilds it by the same per-chunk embedding calls and the same exchange
    # as here (bitwise), one pinned (nr, D) host buffer less per rank
    x0_rebuild = offload
    if x0_rebuild:
        _HostPinned.release(
            hostbuf.pop(0, None)
        )  # a host copy from an older step / code path: never read, released

    def embed_x0() -> None:
        X[0] = _embed_rows(
            step,
            geo,
            P,
            cell,
            pbc,
            dataset_id,
            charge,
            spin,
            n_c=n_c,
            D=D,
            a0=a0,
            chunk=chunk,
            own=own,
            halo_att=halo_att,
        )

    embed_x0()

    # ---- the chunk set and ONE gradient session (rows = chunk, cols = the chunk layout's capacity)
    sess = step._session(
        "gradient_chunk", rows=chunk, packs=1, samples=1, slots=step.slots_eff, gradient=True, save="recompute",
        dense_dead=not dense, cols=int(c_row0) + chunk + int(c_above), column_bwd=True,
    )  # fmt: skip
    cs = build_chunk_set(
        sess.geom(layer_geometry(geo.g)), nr, chunk, dense=dense, dense_cutoff=float(spec.cutoff_caps[-1]), row0=c_row0, above_cap=c_above,
        counts=c_counts, starts=c_starts, marks=c_marks,
    )  # fmt: skip
    cs.fresh_rows()  # asserts the fresh spans partition the owned rows
    c_marks = (
        None  # (one bool per rank column per chunk; the compact chunk set keeps them bit-packed)
    )
    if (
        col_off or n_c != n_lay
    ):  # the chunks' gather / sink rows in the compact rank-column buffers (dead / pad / tail columns -> the dump row)
        lost = torch.zeros((), dtype=torch.long, device=dev)
        for cg in cs.chunks:
            inside = (cg.src >= col_off) & (cg.src < col_off + n_c - 1)
            ok = cg.live & inside
            lost += (
                cg.live & ~inside
            ).sum()  # a LIVE column outside the real columns would vanish into the dump row
            cg.src = torch.where(ok, cg.src - col_off, torch.full_like(cg.src, n_c - 1))
            if (
                (cgeo := cg.g.get("_colgeom")) is not None
            ):  # its rebuild reads the remapped index (+ col_off), not a second copy of the old one
                cgeo.src, cgeo.off = cg.src, int(col_off)
        step.defer_check(
            "compact columns: live chunk columns outside the rank's real columns (C's dump row would hide them)",
            lost,
        )
    step.chunk_set = cs
    g = [cg.g for cg in cs.chunks]  # per chunk: the normalised layer geometry in the chunk layout
    fp, bp, arena = sess.fwd_plan, sess.bwd_plan, sess.arena
    rt, rtb = fp.runtime, bp.runtime

    # the chunk's own key rows go to the block of the chunk layout; the rest was staged
    def block_exchange(local, out):
        out[int(rt.row0) : int(rt.row0) + local.shape[0]].copy_(local)

    rt.exchange = block_exchange
    kvg_f = _bound_layer(fp, arena).kvg
    # unknown contents: the first staging zeroes the whole dead range
    _KVG_LIVE.pop((kvg_f.data_ptr(), tuple(kvg_f.shape)), None)
    xn_scr = torch.empty(chunk, D, device=dev, dtype=fp.dims.A)
    xn_last = torch.empty(chunk, D, device=dev)
    x_last = torch.empty(nr, D, device=dev)
    xo_scr = torch.empty(chunk, D, device=dev)

    def fwd_layer(layer: int, drop: bool = False) -> None:
        """Layer ``layer``'s forward over every chunk: ``X[layer]`` -> ``X[layer + 1]`` (a fresh zeroed rank-column buffer + its halo rows) or, for
        the last layer, ``x_last``. Streamed (offload): the outputs go to the host chunk by chunk and ``X[layer + 1]`` is built from the host once ``X[layer]``
        (``drop``, or rebuildable from its own host copy) is released."""
        last = layer == L - 1
        streamed = stream and not last
        nxt = layer + 1
        hd = host_buf(nxt if kept(nxt) else "stage") if streamed else None
        if not last and not streamed:
            X[nxt] = torch.zeros(n_c, D, device=dev)
        for ci, cg in enumerate(cs.chunks):
            stage_chunk_keys(fp, arena, pipe.layers, layer, cg, X[layer], kvg_f, skip_block=True)
            rt.row0 = int(cg.row0)
            r0 = int(cg.r0)
            xin = X[layer][a0 + r0 : a0 + r0 + chunk]
            f = int(cg.fresh0)
            if streamed:
                slot = ci % 2
                if (
                    o_ev[slot] is not None
                ):  # this scratch's previous copy-out must be done before it is overwritten
                    torch.cuda.current_stream().wait_event(o_ev[slot])
                xo = oscr[slot]
            else:
                xdst = x_last[r0 : r0 + chunk] if last else X[nxt][a0 + r0 : a0 + r0 + chunk]
                # an overlapping chunk writes only its fresh rows (a row's value and its gradient come from one chunk)
                xo = xo_scr if f else xdst
            dag, _, _ = layer_fwd_dag(
                fp, LayerFwdInputs(layer, xin, with_lists(g[ci], r0, chunk), LayerSaved(SaveMode.RECOMPUTE, x=xin), None),
                LayerFwdOutputs(xo, xn_last if last else xn_scr, None, None), pipe.layers, arena,
            )  # fmt: skip
            dag.run()
            if streamed:  # only the fresh rows of an overlapping chunk
                o_ev[slot] = _copy_async(side, hd[r0 + f : r0 + chunk], xo[f:])
            elif f:
                xdst[f:].copy_(xo_scr[f:])
        if streamed:
            done = o_ev[
                (len(cs.chunks) - 1) % 2
            ]  # the last chunk's copy-out (the side stream runs in order)
            if kept(nxt):
                host_valid.add(nxt)
                if done is not None:
                    out_ev[nxt] = done
            # the last chunk's ``xin`` view and its DAG (whose inputs hold that view) would pin X[layer]'s storage past ``X[layer] = None``: one full X
            # too many would be held when the next full input is allocated
            xin = dag = None
            if (
                drop or (kept(layer) and (layer in host_valid or (layer == 0 and x0_rebuild)))
            ):  # dead / rebuildable (its host copy, or X[0] by the embedding): released BEFORE the next full input is allocated
                X[layer] = None
            X[nxt] = torch.zeros(n_c, D, device=dev)
            if done is not None:
                torch.cuda.current_stream().wait_event(done)
            X[nxt][own].copy_(hd)
        if not last and halo_att is not None:
            halo_att.forward(X[nxt][own], X[nxt])

    def store(layer: int) -> None:
        """After layer ``layer``'s forward consumed ``X[layer]``: drop it (recomputed from its segment's checkpoint), keep its owned rows only (the
        halo rows come back by the same exchange), or keep it whole."""
        if not kept(layer) or stream:  # (streamed: every kept input is already in its host buffer)
            X[layer] = None
        elif owned_only and halo_att is not None:
            Xo[layer] = X[layer][own].clone()
            X[layer] = None

    def resident(layer: int) -> None:
        """Make ``X[layer]`` (full) resident for the backward: rebuild it from its owned rows + the forward's halo exchange, or recompute its
        segment from the checkpoint (the same calls in the same order as the forward: bitwise)."""
        # NOT recursive: a self-referencing closure is a reference cycle that pins this call's whole frame (the layer-session arena via
        # ``fwd_layer``, ``kvg_f``, ``x_last``, ...) until a gen-2 GC: stale arenas of large size accumulate when the bucket changes
        if X[layer] is not None:
            return
        s0 = layer if (Xo[layer] is not None or (offload and kept(layer))) else layer - layer % kseg
        if X[s0] is None and s0 == 0 and x0_rebuild:  # X[0] again by the embedding (no host copy)
            embed_x0()
        elif (
            X[s0] is None
        ):  # a kept input: whole, or its owned rows (+ the halo rows by the forward's exchange)
            if s0 in pre:  # host-offloaded and already prefetched
                X[s0], ev = pre.pop(s0)
                if ev is not None:
                    torch.cuda.current_stream().wait_event(ev)
            else:
                X[s0] = torch.zeros(n_c, D, device=dev)
                if offload:
                    if s0 in out_ev:
                        torch.cuda.current_stream().wait_event(out_ev[s0])
                    X[s0][own].copy_(hostbuf[s0])
                else:
                    X[s0][own].copy_(Xo[s0])
                    Xo[s0] = None
            if halo_att is not None:
                halo_att.forward(X[s0][own], X[s0])
        for j in range(s0, layer):
            if X[j + 1] is None:
                fwd_layer(j)
        if offload and s0 < layer and X[s0] is not None:
            # the recompute chain is done: the checkpoint's full buffer is not read until its own layer's backward, and its owned rows are on the host
            # (store), so drop it now (prefetch() / resident() rebuild it: one full X column buffer less at the layers above)
            X[s0] = None

    def prefetch(layer: int) -> None:
        """After layer ``layer``'s halo reverse (and, with segment checkpointing, the drop of ``G``): start the host -> device copy of the next layer's input. Not
        before: its full (n_c, D) buffer would be live together with ``G``, ``locb`` and ``dx`` at the reverse exchange, the backward's
        peak."""
        t = layer - 1
        if (
            not offload or t < 0 or not kept(t) or X[t] is not None or t in pre or t not in hostbuf
        ):  # (X[0] under x0_rebuild: never in hostbuf)
            return
        buf = torch.zeros(n_c, D, device=dev)
        if side is None:
            buf[own].copy_(hostbuf[t])
            pre[t] = (buf, None)
            return
        side.wait_stream(torch.cuda.current_stream())  # the zero fill
        with torch.cuda.stream(side):
            if t in out_ev:
                side.wait_event(out_ev[t])
            buf[own].copy_(hostbuf[t], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(side)
        pre[t] = (buf, ev)

    if (
        stream and not x0_rebuild
    ):  # X[0] (the embedding) is the one kept input not produced by a streamed layer: its host copy goes out now
        if (ev0 := _copy_async(side, host_buf(0), X[0][own])) is not None:
            out_ev[0] = ev0
        host_valid.add(0)

    for layer in range(L):
        fwd_layer(layer, drop=True)
        store(layer)

    if step.atom_energy_hook is not None:
        step.last_atom_energy = step.atom_energy_hook(x_last, P.owned_z)
    # ---- gradient head over disjoint row spans: energy and the unit seed dE / dx_last
    seed = torch.empty(nr, D, device=dev)
    energy = None
    for r0 in range(0, nr, chunk):
        rn = min(chunk, nr - r0)
        hplan = head_fwd_plan(
            spec, pipe.precision, pipe.arch, rows=rn, packs=1, samples=1, want_saved=True
        )
        step.route_report.note_plan("head", hplan)
        houts = head_outputs_alloc(hplan, dev)
        harena = make_arena(hplan, dev) if hplan.route != "reference" else None
        head_fwd_run(
            hplan, HeadFwdInputs(x_last[r0 : r0 + rn].contiguous(), P.owned_sid[r0 : r0 + rn].to(torch.int64)[None],
                                 P.owned_z[r0 : r0 + rn][None], _ds1(dataset_id)), houts, pipe.head_w, harena,
        )  # fmt: skip
        energy = houts.energy.clone() if energy is None else energy + houts.energy
        seed[r0 : r0 + rn].copy_(houts.d_energy_d_h.reshape(rn, D))
    x_last = houts = harena = (
        None  # the head's input / outputs: not read by the backward (nr x D fp32 less at the backward peak)
    )
    if step.world > 1:
        dist.all_reduce(energy, group=step.group)

    # ---- reverse layer chain, chunk by chunk
    bb = _bound_layer(bp, arena)
    kvg_rc = bb.saved_set("rcs", qk_gu=True).kvg
    _KVG_LIVE.pop((kvg_rc.data_ptr(), tuple(kvg_rc.shape)), None)
    d = bp.dims
    scratch = column_bwd_scratch(bp, dev)
    # the window columns' pre-norm k only: the qkv backward's non-own pieces run with dq = 0, so their q half is never read (half the (cols_cap, 2 hq DH) fp32)
    qk_win = torch.zeros(int(cs.cols_cap), d.hq * d.DH, device=dev)
    G = torch.zeros(n_c, D + 3, device=dev)
    slots = int(step.slots_eff)
    p_acc = torch.zeros(1, nr, 3, device=dev)
    # the layers' list cotangent (d nbr_disp) is turned into position / column / virial terms PER CHUNK, right after each chunk's layer backward (it is
    # linear): no (nr, C, 3) fp32 accumulator over the layers (C x 12 B / owned row: 1.9 KiB at C 160). The same maths as the embedding backward's
    # (live slots: nbr_dist < 2 r_c; dpos_i += sum_c g, the column scatter -g, the virial sum_c disp (x) g symmetrised, per sample in fp64).
    lc2 = 2.0 * float(
        step._grad_embedding_options(dataset_id).get("list_cutoff", spec.cutoff_caps[0])
    )
    dpos_list = torch.zeros(nr, 3, device=dev)
    dcol = torch.zeros(nc, 3, device=dev)
    vir_list = torch.zeros(
        2, 9, dtype=torch.float64, device=dev
    )  # (samples = 1) + the padding dump row

    def list_cotangent_to_pos(gl: Tensor, rs: slice, disp: Tensor, dist: Tensor) -> None:
        """Fold one chunk's list cotangent ``gl (1, n, C, 3)`` of owned rows ``rs`` (their lists ``disp`` / ``dist``) into ``dpos_list`` / ``dcol`` /
        ``vir_list``."""
        live = (dist < lc2).unsqueeze(-1)
        gml = (gl * live)[0]  # (n, C, 3)
        dpos_list[rs].add_(gml.sum(1))
        dcol.index_add_(
            0, owned_first_columns(geo.g, rs)[0].reshape(-1).long(), gml.reshape(-1, 3), alpha=-1.0
        )
        vi = (disp[0].unsqueeze(-1) * gml.unsqueeze(-2)).sum(
            1
        )  # (n, 3, 3): sum_c disp_a g_b (exact fp32, no TF32 GEMM)
        vsym = 0.5 * (vi + vi.transpose(1, 2))
        sid = P.owned_sid[rs].to(torch.int64)
        sid = torch.where(sid < 0, torch.ones_like(sid), sid.clamp(max=1))
        vir_list.index_add_(0, sid, vsym.reshape(-1, 9).double())

    S = SimpleNamespace(
        dxo=torch.empty(chunk, D, device=dev), dn=torch.empty(chunk, D, device=dev), dx=torch.empty(chunk, D, device=dev),
        dxn=torch.empty(chunk, D, device=dev), dacc=torch.empty(1, chunk, slots, 3, device=dev), pacc=torch.zeros(1, chunk, 3, device=dev),
    )  # fmt: skip
    dpos_cols = G[:, D:]

    def col_bufs() -> None:
        """The column backward's (n_c, D + 3) cotangent accumulator ``G`` and pre-norm k window ``qk_win``, zero at each layer's start. With segment
        checkpointing (k > 1) both are dropped after each layer's reverse exchange and re-created here, so the next layer's recompute chain (two
        full rank-column X buffers) does not stack on them (G's content is in ``locb`` by then)."""
        nonlocal G, dpos_cols, qk_win
        if G is None:
            G = torch.zeros(n_c, D + 3, device=dev)
            dpos_cols = G[:, D:]
            qk_win = torch.zeros(int(cs.cols_cap), d.hq * d.DH, device=dev)
        else:
            G.zero_()

    if kseg > 1:
        G = dpos_cols = qk_win = None  # created per layer, after its recompute chain
    # the owned rows' cotangents in TWO persistent nr-row buffers: dx, updated IN PLACE (seed = the first dx), + the reverse buffer holding dn (a
    # dx ping-pong would need one nr x D fp32 more). In place is exact: a chunk's layer backward last reads its dx_out rows in the
    # mlp down backward and writes its dx rows in the attention-output backward (after the gate-up backward in the DAG), chunks own disjoint rows, and an overlapping chunk (fresh0 > 0) reads
    # its rows into scratch before the layer runs and writes back only its fresh rows.
    # dn: the owned rows' input-norm cotangent = the [:, :D] view of ONE persistent (nr, D + 3) reverse-exchange buffer (``locb``; [:, D:] = the
    # owned rows' dpos part), rewritten after each layer's chunk loop; each chunk copies its rows into ``S.dn``
    dnb = _DnBuffer(
        nr,
        D,
        chunk,
        dev,
        _dn_host_for(hostbuf, host_buf, kept, L) if (stream and cuda) else None,
    )
    locb = dnb.locb
    dx_in = seed
    for layer in reversed(range(L)):
        resident(
            layer
        )  # entering a segment from the top: its inputs again from the checkpoint / the owned rows
        col_bufs()  # after resident(): the recompute chain above ran without G / qk_win
        for ci, cg in enumerate(cs.chunks):
            stage_chunk_keys(
                fp, arena, pipe.layers, layer, cg, X[layer], kvg_rc, skip_block=True, qk_out=qk_win
            )
            rt.row0 = rtb.row0 = int(cg.row0)
            r0, f = int(cg.r0), int(cg.fresh0)
            rows = slice(r0, r0 + chunk)
            if f:  # the moved-back last chunk: zero seeds on the rows the previous chunk owns
                dx_out, dn = S.dxo.copy_(dx_in[rows]), dnb.rows(S.dn, rows)
                dx_out[:f].zero_()
                dn[:f].zero_()
                dxc, dac = S.dx, S.dacc.zero_()
            else:
                dx_out, dn, dac = dx_in[rows], dnb.rows(S.dn, rows), S.dacc.zero_()
                dxc = dx_out  # in place (see above)
            src, live = cg.src, cg.live

            def sink(a, n, dxn, _src=src, _live=live):
                col_scatter_add(
                    G, dxn, _src[a : a + n], _live[a : a + n]
                )  # G[idx, :D] += dxn at the live slots (G (n_c, D + 3) in compact mode: the dpos columns untouched)

            def dpos_sink(dp, c0=0, _src=src, _live=live):
                dpos_cols.index_add_(
                    0,
                    _src[c0 : c0 + dp.shape[0]],
                    dp.masked_fill(~_live[c0 : c0 + dp.shape[0], None], 0.0),
                )

            rtb.col_bwd = ColumnBwd(
                int(cg.row0), int(cg.ncols), qk_win, live.to(torch.int32), sink, dpos_sink, scratch,
                None if cg.lo is None else int(cg.lo), None if cg.hi is None else int(cg.hi),
            )  # fmt: skip
            saved = LayerSaved(SaveMode.RECOMPUTE, x=X[layer][a0 + r0 : a0 + r0 + chunk])
            gci = with_lists(
                g[ci], r0, chunk
            )  # a compact geometry: the chunk's lists once for the layer backward and the fold
            layer_bwd_dag(
                bp, fp, LayerBwdInputs(layer, dx_out, dn, saved, gci, dac, S.pacc), LayerBwdOutputs(dxc, S.dxn),
                pipe.layers, arena,
            ).run()  # fmt: skip
            if f:
                dx_in[r0 + f : r0 + chunk].copy_(S.dx[f:])
            list_cotangent_to_pos(
                S.dacc[:, f:],
                slice(r0 + f, r0 + chunk),
                gci["nbr_disp"][:, f:],
                gci["nbr_dist"][:, f:],
            )  # the fresh rows only (an overlap's rows belong to the previous chunk)
            gci = None
        rtb.col_bwd = None
        saved = None
        if layer > 0 or x0_rebuild:
            # read only by this layer's backward; X[0] also feeds the embedding backward, so under x0_rebuild it is dropped here too (it would be live at layer
            # 0's reverse together with G, dx and the reverse target) and rebuilt by the embedding after the layers
            X[layer] = None
        locb = dnb.reverse_target()
        if (
            halo_att is not None
        ):  # the halo columns' cotangents go to their owners (one hidden-width reverse exchange per layer)
            locb.zero_()
            halo_att.reverse(G, locb)
        else:
            locb.copy_(
                G[own]
            )  # the previous layer's dn (dn_in = locb[:, :D]) is dead once the chunk loop is done
        p_acc[0].add_(locb[:, D:])
        locb = dnb.reverse_done(locb, layer)
        if kseg > 1:
            G = dpos_cols = qk_win = None
        saved = None  # its view pins X[layer]
        prefetch(layer)

    # the column backward's buffers (the (n_lay, D + 3) cotangent accumulator, the pre-norm k window, the column backward's scratch) are dead for the embedding backward
    G = dpos_cols = qk_win = scratch = None
    _ensure(
        X, 0, embed_x0
    )  # (x0_rebuild) X[0] again by the same embedding calls as the step's start: bitwise
    # ---- layer-0 input-norm backward + the owned-row embedding backward, chunk by chunk (forward recomputed with the saved state)
    bopts = step._grad_embedding_bwd_options(
        dataset_id, chunk, nc
    )  # the fused owned-row backward where installed, else the unfused one (the long-range group through the list shortcut when live)
    eopts = step._grad_embedding_fwd_options(
        dataset_id, chunk
    )  # the forward: the long-range group inside the fused embedding rows when they accept the shape
    eplan = embedding_fwd_plan(
        spec, pipe.precision, pipe.arch, rows=chunk, packs=1, samples=1, slots=slots, want_saved=True, device=dev,
        **eopts,
    )  # fmt: skip
    step.route_report.note_plan(
        "embedding", eplan, fused_embedding_requested=bool(eopts.get("fused_embedding", True))
    )
    earena, eouts = embedding_arena(eplan, dev), embedding_fwd_outputs(eplan, dev)
    bplan = embedding_bwd_plan(
        spec, pipe.precision, pipe.arch, rows=chunk, packs=1, samples=1, slots=slots, n_cols=nc, device=dev, **bopts
    )  # fmt: skip
    step.route_report.note_plan("embedding_bwd", bplan)
    barena, bouts = embedding_arena(bplan, dev), embedding_bwd_outputs(bplan, dev)
    fused_bwd = "fused_embedding_bwd" in bplan.options.get("impl", {})
    dpos = torch.empty(nr, 3, device=dev)
    vir = None
    dx0 = torch.empty(chunk, D, device=dev)
    for ci, cg in enumerate(cs.chunks):
        r0, f = int(cg.r0), int(cg.fresh0)
        rows = slice(r0, r0 + chunk)
        dxr, dnr = dx_in[rows], dnb.rows(S.dn, rows)
        dac, pac = (
            S.dacc.zero_(),
            p_acc[:, rows],
        )  # the layers' list part is already in dpos_list / dcol / vir_list: the embedding's own part only
        if f:
            dxr = S.dxo.copy_(dxr)
            dxr[:f].zero_()
            dnr[:f].zero_()
            pac = S.pacc.copy_(pac)
            pac[:, :f].zero_()
        inp = EmbeddingFwdInputs(
            pos=P.owned_pos[rows][None].float().contiguous(), cell=cell.float()[None].contiguous(), pbc=pbc.bool()[None].contiguous(),
            atomic_numbers=P.owned_z[rows][None].contiguous(), sample_id=P.owned_sid[rows].to(torch.int64)[None].contiguous(),
            dataset_id=_ds1(dataset_id), charge=torch.zeros(1, device=dev) if charge is None else charge.reshape(1),
            spin=torch.ones(1, device=dev) if spin is None else spin.reshape(1),
        )  # fmt: skip
        pg = _rows_geom(geo.g, rows)
        pg["pos"], pg["sid"] = inp.pos, inp.sample_id.to(torch.int32)
        embedding_fwd_dag(eplan, inp, eouts, w, earena, external_geom=pg).run()
        x0r = X[0][a0 + r0 : a0 + r0 + chunk]
        if fused_bwd:  # the fused backward folds layer 0's input-norm backward in
            dxa, dxn0 = dxr, dnr
        else:
            dxa, dxn0 = dx0, None
            gc.run(
                rtb.plans["first_layer_input_norm_backward"], {"dn": dnr, "v": x0r, "dx_res": dxr}, None,
                {"g_b": pipe.layers[0].g_in, "row_mask": g[ci]["row_mask"]}, {"dt_out": dx0, "a_norm": dx0}, None,
                pdl=False, part="pre",
            )  # fmt: skip
        binp = EmbeddingBwdInputs(
            dx0=dxa,
            d_nbr_disp_acc=dac,
            saved=eouts.saved,
            geom=eouts.geom,
            dpos_acc=pac,
            x0=x0r,
            cell=cell.float()[None],
            dxn0=dxn0,
        )
        embedding_bwd_run(bplan, binp, bouts, w, barena)
        dpos[r0 + f : r0 + chunk].copy_(bouts.dpos.reshape(chunk, 3)[f:])
        dcol.add_(bouts.dpos_col)
        vir = bouts.virial.clone() if vir is None else vir + bouts.virial
    dpos.add_(dpos_list)
    vir = vir + vir_list[:1].view(1, 3, 3).to(vir.dtype)
    if multi:  # the halo columns' cotangent goes back to the owners (owned-first column space)
        (halo.reverse_owned_first if step.static_exchange else halo.reverse)(dcol, dpos)
    else:
        dpos.add_(dcol)
    forces = -dpos
    stress = None
    if spec.with_stress:
        if step.world > 1:
            dist.all_reduce(vir, group=step.group)
        cl = cell.float()
        vol = (cl[0] * torch.linalg.cross(cl[1], cl[2])).sum().abs().clamp_min(1e-12)
        stress = vir.reshape(-1, 9).index_select(1, step._voigt_idx) / vol
    return DomainGradientOutputs(energy, forces, stress, ctx, nc, halo.n_halo)
