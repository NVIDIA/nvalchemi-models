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

"""Lattice-invariant pair geometry: every periodic image inside the cutoff.

The minimum-image geometry keeps ONE image per pair, which makes the
layer-0 geometry both *discontinuous* and *incomplete* on periodic cells:

* **Discontinuous.** ``argmin`` over the 27 shifts is a selection, and the
  selected vector jumps when two images tie.  Measured on OMat24: a 3e-5 A step
  moves ``disp`` by 8.55 A while ``dist`` moves 6.3e-5 A, so the l=1 moment —
  which consumes the *vector* — steps, and the energy with it.  No continuous
  single-vector encoding of a pair on a torus exists (T^3 does not embed in R^3),
  so the fix cannot be a smarter ``argmin``: it has to be a function of the whole
  image SET.
* **Incomplete.** At r_c = 6 A on OMat24 a pair has a median of 6 images inside
  the cutoff and up to 28; keeping one discards 60-84% of the in-cutoff
  interaction.  Graph models never hit this because they never form a minimum
  image — fairchem's ``radius_graph_pbc`` sizes its shift range as
  ``ceil(radius / min_dist)`` per direction and emits one EDGE per image, and
  MACE's ``neighborhood.py`` takes ASE's ``"ijS"`` triples for the same reason.

This module is that edge list, kept in the DENSE per-row layout the rest of the
model already consumes.  For every row atom ``i`` it emits a compacted list of
the ``(j, T)`` images with ``|r_i - r_j + T| < r_c``::

    nbr_disp (P, N, C, 3)   the image displacement  r_i - r_j + T
    nbr_dist (P, N, C)      its norm; FAR in unused slots so env() -> exactly 0
    nbr_col  (P, N, C)      the column atom j (0 in unused slots)
    nbr_cnt  (P, N)         the TRUE count, which may exceed C -- see below

Why compaction pays for the expansion
-------------------------------------
The naive shape for "keep every image" is ``(P, N, N, K, 3)``, which is
unaffordable: K must cover the worst pair (28 at r_c = 6 A) while the median
pair needs 6, and the tensor is K times the one that already dominates
allocation.  Compacting over the PAIR axis instead of padding an image axis
inverts that.  Measured on OMat24 at r_c = 6 A, neighbours per atom *including
images* run p50 41 / p99 94 / max 149 — so ``C = 256`` is **narrower than
today's N = 350 dense columns**.  The moment reduction gets cheaper, not more
expensive, because the padding and cross-sample columns that today's ``(P,N,N)``
pays full price for are simply not in the list.

That is also why this returns a ``(P, N, C, 3)`` list in the rank of a dense
``(P, N, N, 3)`` geometry: the moment reductions reduce over the last pair axis, so
the list takes the dense columns' place.  Flattening to a
fairchem/MACE-style ``(2, E)`` edge list would have meant rewriting every consumer.

Smoothness
----------
Every kept term is multiplied by ``env(d)``, which vanishes with >= 2 derivatives
at the cutoff (beta >= 3).  An image entering or leaving the list therefore
arrives with zero value AND zero slope, so the aggregate is C^2 even though the
list membership is not.  The list ORDER is irrelevant — every consumer sums.

Capacity
--------
``nbr_cnt`` is the true count, written even when it exceeds ``C``, so overflow is
detectable rather than silent: ``lattice_neighbors`` checks it and raises.  On
overflow the kept images are the first ``C`` in enumeration order (j ascending),
which is NOT the nearest ``C`` — there is no useful degraded mode here, hence the
hard failure.

Cutoff and cost
---------------
The shift range is derived per (pair, direction) from the exact bound
``|f_d + n_d| < r_c / h_d`` with ``h_d`` the interplanar spacing, recovered from
the inverse cell as ``1 / ||C^-1[:, d]||``.  This is the same ``ceil(r_c/h)``
sizing fairchem uses, tightened by the pair's own fractional offset, so it is
exact: no in-cutoff image is missed and the loop is as short as the geometry
allows (median box 27 shifts on OMat24, against 125 for a fixed +-2 window).

Cost scales as ``r_c^3 / V_cell``, so this design REQUIRES a physical cutoff.
At the ``[1, 30]`` clamp ceiling the layer-0 envelope currently sits at, a pair
would have 300-1000 images and the list would not fit in any capacity worth
allocating.  ``envelope_cutoff_max`` is what makes it tractable.
"""

from __future__ import annotations

import contextlib

import torch

__all__ = [
    "LatticeOverflowError",
    "flush_deferred_overflow_check",
    "lattice_neighbors",
    "lattice_neighbors_dense",
    "watch_captured_counts",
]


# Same zero-distance rule as the min-image reference (``preprocess._pairwise_disp_dist_dense``): at or below this the pair is
# reported at EXACT zero, so the self image (j == i, T == 0) lands on d = 0 with
# no live sqrt derivative -- byte-for-byte the contract today's occ self-term
# already has.
_EPS = 1e-12

# Hard ceiling on |n_d| regardless of what the bound computes. A pathological
# cell (near-singular, or a slab whose short axis is a fraction of r_c) would
# otherwise ask for thousands of shifts and hang the kernel. At r_c = 6 A the
# measured OMat24 requirement is |n_d| <= 2, so 4 is a safety valve, not a
# tuning knob -- when it binds, the list is incomplete and the capacity check
# is what surfaces it.
_N_CAP = 8  # a 12 A clamp on a ~3 A slab axis needs |n| up to 4-5


class LatticeOverflowError(RuntimeError):
    """A row needed more in-cutoff images than ``lattice_max_neighbors`` allows."""


def lattice_neighbors_dense(pos, cell, inv, pbc, amask, sid, capacity: int, cutoff: float):
    """Torch reference builder: the path :func:`lattice_neighbors` takes wherever the CuTe builders do not
    load (CPU, fp64, non-B300 GPUs, no CuTe DSL); also the builders' parity target. O(N^2 x images) with a Python loop
    over rows: test / small-system scale only.

    Enumerates the per-ROW shift box (the Warp builder it replaced used a per-pair range; both keep the identical SET,
    the per-pair range only ever pruned shifts that fail ``d < r_c``) in the order j ascending, then n0/n1/n2
    ascending.
    """
    device, dt = pos.device, pos.dtype
    P, N = pos.shape[0], pos.shape[1]
    C = int(capacity)
    far = 2.0 * cutoff

    disp_raw = pos[:, :, None, :] - pos[:, None, :, :]  # (P,N,N,3) = pos_i - pos_j
    frac = torch.einsum("bijd,bidk->bijk", disp_raw, inv)
    fw = frac - torch.round(frac) * pbc[:, :, None, :]
    base = torch.einsum("bijk,bikd->bijd", fw, cell)  # (P,N,N,3)

    # Per-ROW shift box from the same bound the kernel uses, taken over the whole
    # row (|fw| <= 1/2 after wrapping, hence the + 0.5).
    recip = inv.norm(dim=2)  # (P,N,3) = ||C^-1[:, d]|| (column d is inv[..., :, d])
    nmax = torch.floor(cutoff * recip + 0.5).clamp(max=float(_N_CAP))
    nmax = (nmax * pbc).to(torch.int64)  # non-periodic dims pinned to 0

    valid = (
        (amask[:, None, :].bool() & amask[:, :, None].bool())
        & (sid[:, :, None] == sid[:, None, :])
        & (sid[:, :, None] >= 0)
    )

    out_disp = torch.zeros((P, N, C, 3), dtype=dt, device=device)
    out_dist = torch.full((P, N, C), far, dtype=dt, device=device)
    out_col = torch.zeros((P, N, C), dtype=torch.int32, device=device)
    out_cnt = torch.zeros((P, N), dtype=torch.int32, device=device)

    for p in range(P):
        for i in range(N):
            if not bool(amask[p, i]) or int(sid[p, i]) < 0:
                continue
            n0, n1, n2 = (int(x) for x in nmax[p, i])
            shifts = torch.cartesian_prod(
                torch.arange(-n0, n0 + 1, device=device),
                torch.arange(-n1, n1 + 1, device=device),
                torch.arange(-n2, n2 + 1, device=device),
            ).to(dt)  # (S,3) in n0-major order, matching the kernel's loop nesting
            tvec = shifts @ (cell[p, i] * pbc[p, i, :, None])  # (S,3)
            u = base[p, i][:, None, :] + tvec[None, :, :]  # (N,S,3), every column at once
            d2 = (u * u).sum(-1)  # (N,S)
            # row-major nonzero: j ascending, then the shift index -- the enumeration order above
            jj, ss = torch.nonzero((d2 < cutoff * cutoff) & valid[p, i][:, None], as_tuple=True)
            kept = int(jj.numel())
            k = min(kept, C)
            jj, ss = jj[:k], ss[:k]
            d2k = d2[jj, ss]
            out_disp[p, i, :k] = u[jj, ss]
            out_dist[p, i, :k] = torch.where(
                d2k <= _EPS, torch.zeros_like(d2k), d2k.clamp_min(_EPS).sqrt()
            )
            out_col[p, i, :k] = jj.to(torch.int32)
            out_cnt[p, i] = kept
    return out_disp, out_dist, out_col, out_cnt


def lattice_neighbors(
    pos: torch.Tensor,
    cell: torch.Tensor,
    inv: torch.Tensor,
    pbc: torch.Tensor,
    amask: torch.Tensor,
    sid: torch.Tensor,
    *,
    capacity: int,
    cutoff: float,
    deferred_overflow: bool = False,
    row_range: tuple[int, int] | None = None,
    auto_capacity: bool = False,
):
    """Per-row list of every periodic image inside ``cutoff``.

    Args:
        pos: ``(P,N,3)`` positions.
        cell / inv: ``(P,N,3,3)`` per-atom cell and its inverse.
        pbc: ``(P,N,3)`` per-atom periodic flags (0/1, ``pos``'s dtype).
        amask: ``(P,N)`` atom mask (0/1).
        sid: ``(P,N)`` sample id (-1 at padding).
        capacity: ``C``, the per-row list width.
        cutoff: list radius; must be >= every consumer envelope's cutoff.
        deferred_overflow: CUDA only -- run the overflow test without a host sync and raise for an
            overflowing step on a LATER call (:class:`_DeferredOverflowCheck`); CPU tensors keep the
            synchronous test.
        row_range: ``(row0, n_rows)`` -- build the lists of the ROWS ``[row0, row0 + n_rows)`` only (every
            atom stays a column); the outputs then have ``n_rows`` rows. Graph parallelism's owned rows.
        auto_capacity: ``capacity`` is the CEILING and the list width is chosen per call from the batch's maximum
            row count (``model.list_slots: auto``, :mod:`list_capacity`): the outputs are ``C <= capacity`` wide.

    Returns:
        ``(nbr_disp (P,N,C,3), nbr_dist (P,N,C), nbr_col (P,N,C) int64)``.

    Raises:
        LatticeOverflowError: some row has more in-cutoff images than ``capacity``.

    The builder is :func:`lattice_neighbors_dense`.

    The geometry carries NO gradient: it is built under ``no_grad`` because the
    only consumers of a *gradient* here are conservative heads, which recover it
    by differentiating the kept images in torch rather than through the builder.
    """
    if auto_capacity:
        return _lattice_neighbors_auto(
            pos, cell, inv, pbc, amask, sid, ceiling=int(capacity), cutoff=float(cutoff),
            deferred_overflow=deferred_overflow, row_range=row_range,
        )  # fmt: skip
    with torch.no_grad():
        nbr_disp, nbr_dist, nbr_col, nbr_cnt = _build_lists(
            pos, cell, inv, pbc, amask, sid, int(capacity), float(cutoff), row_range=row_range
        )
        if nbr_cnt.is_cuda and torch.cuda.is_current_stream_capturing():
            # CUDA-graph capture (inference replay on a fixed system): no host-side overflow test can run inside the
            # capture; the eager warm-up on the same system validated the capacity, and a replay on moved positions is
            # checked by a CUDA-graph replay of the torch path through the counts registered here.
            _note_captured_counts(nbr_cnt, int(capacity), float(cutoff))
            return nbr_disp, nbr_dist, nbr_col.long()
        if deferred_overflow and nbr_cnt.is_cuda:
            _DEFERRED_OVERFLOW.push(nbr_cnt, int(capacity), float(cutoff))
            return nbr_disp, nbr_dist, nbr_col.long()
        overflow = int((nbr_cnt > int(capacity)).sum().item())
    if overflow:
        worst = int(nbr_cnt.max().item())
        raise LatticeOverflowError(_overflow_message(overflow, worst, int(capacity), float(cutoff)))
    return nbr_disp, nbr_dist, nbr_col.long()


def _lattice_neighbors_auto(
    pos, cell, inv, pbc, amask, sid, *, ceiling, cutoff, deferred_overflow, row_range
):
    """:func:`lattice_neighbors` with the per-call capacity of ``model.list_slots: auto`` (:mod:`list_capacity`): build
    at the stored capacity (first call: ``AUTO_INITIAL_SLOTS``), read the batch's maximum TRUE row count (the builders
    count past ``C``; this one host read is also the overflow test), rebuild once at ``max(2 C, need)`` on an overflow,
    keep the live prefix when ``need < C``, store the capacity for the next call. Deferred overflow mode: no host read
    -- the stored capacity, the deferred test (raised a step late), the stored capacity doubled when it fires."""
    from nvalchemi_models.models.chi._layers.attention.capacity import (
        auto_initial,
        auto_slots_for,
        auto_state_key,
        auto_store,
        round_slots,
    )

    key = auto_state_key(pos.device, cutoff, ceiling)
    with torch.no_grad():
        c_try = auto_initial(key, ceiling)
        nbr_disp, nbr_dist, nbr_col, nbr_cnt = _build_lists(
            pos, cell, inv, pbc, amask, sid, c_try, cutoff, row_range=row_range
        )
        c_built = int(nbr_dist.shape[-1])
        if nbr_cnt.is_cuda and torch.cuda.is_current_stream_capturing():
            _note_captured_counts(
                nbr_cnt, c_built, float(cutoff)
            )  # a replay past the built width must recapture
            return nbr_disp, nbr_dist, nbr_col.long()
        if deferred_overflow and nbr_cnt.is_cuda:
            try:
                _DEFERRED_OVERFLOW.push(nbr_cnt, c_built, float(cutoff))
            except LatticeOverflowError:
                auto_store(key, round_slots(2 * c_built, ceiling))
                raise
            return nbr_disp, nbr_dist, nbr_col.long()
        worst = int(nbr_cnt.max().item()) if nbr_cnt.numel() else 0
        if worst > ceiling:
            n_over = int((nbr_cnt > ceiling).sum().item())
            raise LatticeOverflowError(_overflow_message(n_over, worst, ceiling, cutoff))
        need = auto_slots_for(worst, ceiling)
        if worst > c_built:
            # an overflow at the tried capacity: rebuild once, at least doubled (the true count is known)
            nbr_disp, nbr_dist, nbr_col, nbr_cnt = _build_lists(
                pos,
                cell,
                inv,
                pbc,
                amask,
                sid,
                round_slots(max(2 * c_built, need), ceiling),
                cutoff,
                row_range=row_range,
            )
            c_built = int(nbr_dist.shape[-1])
            if worst > c_built:  # defensive: the builders never narrow the request
                n_over = int((nbr_cnt > c_built).sum().item())
                raise LatticeOverflowError(_overflow_message(n_over, worst, c_built, cutoff))
        elif need < c_built:
            # every row fits a narrower list: the builders write live slots first, so the prefix IS the list
            nbr_disp = nbr_disp[..., :need, :].contiguous()
            nbr_dist = nbr_dist[..., :need].contiguous()
            nbr_col = nbr_col[..., :need].contiguous()
            c_built = need
        auto_store(key, c_built)
    return nbr_disp, nbr_dist, nbr_col.long()


# Set this to a callable with ``_build_lists``'s signature and return to replace the builder below; a callable that returns None for a call leaves that call to the builder below. Process-wide: ``lattice_neighbors`` takes no model argument, so every model in the process sees the same callable.
image_list_builder_fn = None


# Opaque to Dynamo: the list carries no gradient (a compiled forward graph-breaks here)
@torch._dynamo.disable
def _build_lists(pos, cell, inv, pbc, amask, sid, capacity: int, cutoff: float, *, row_range):
    """The builder of :func:`lattice_neighbors`: ``(nbr_disp, nbr_dist, nbr_col int32, nbr_cnt)``, no checks."""
    if row_range is not None:
        r0, nr, n_all = int(row_range[0]), int(row_range[1]), int(pos.shape[1])
        if r0 < 0 or nr < 1 or r0 + nr > n_all:
            raise ValueError(f"lattice_neighbors: rows [{r0}, {r0 + nr}) outside the {n_all} atoms")
    if image_list_builder_fn is not None:
        routed = image_list_builder_fn(
            pos, cell, inv, pbc, amask, sid, capacity, cutoff, row_range=row_range
        )
        if routed is not None:
            return routed
    with torch.no_grad():
        nbr_disp, nbr_dist, nbr_col, nbr_cnt = lattice_neighbors_dense(
            pos, cell, inv, pbc, amask, sid, int(capacity), float(cutoff)
        )
        if row_range is not None:
            # the reference builds every row; keep the requested ones. COPY them (``.contiguous()`` is a no-op on a
            # dim-1 slice when P = 1 and kept the whole all-rows build alive through the forward)
            r0, nr = int(row_range[0]), int(row_range[1])
            nbr_disp, nbr_dist = (
                nbr_disp[:, r0 : r0 + nr].clone(),
                nbr_dist[:, r0 : r0 + nr].clone(),
            )
            nbr_col, nbr_cnt = nbr_col[:, r0 : r0 + nr].clone(), nbr_cnt[:, r0 : r0 + nr].clone()
    return nbr_disp, nbr_dist, nbr_col, nbr_cnt


# CUDA-graph capture: the true per-row counts of every list built inside a capture (graph-pool tensors, rewritten by
# each replay), so the replay of a captured forward on MOVED positions can test the capacity the eager path tests on
# every call (a CUDA-graph replay of the torch path). None outside :func:`watch_captured_counts`.
_CAPTURED_COUNTS: list | None = None


def _note_captured_counts(nbr_cnt: torch.Tensor, capacity: int, cutoff: float) -> None:
    if _CAPTURED_COUNTS is not None:
        _CAPTURED_COUNTS.append((nbr_cnt, int(capacity), float(cutoff)))


@contextlib.contextmanager
def watch_captured_counts():
    """Collect ``(nbr_cnt, capacity, cutoff)`` of every image list built inside the ``with`` block while a CUDA graph
    is being captured; yields the (growing) list."""
    global _CAPTURED_COUNTS
    prev, _CAPTURED_COUNTS = _CAPTURED_COUNTS, []
    try:
        yield _CAPTURED_COUNTS
    finally:
        _CAPTURED_COUNTS = prev


def _overflow_message(
    overflow: int, worst: int, capacity: int, cutoff: float, late: str = ""
) -> str:
    return (
        f"{overflow} atom(s) have more than lattice_max_neighbors={capacity} periodic images "
        f"inside cutoff={cutoff} A (worst row needs {worst}){late}. Raise "
        f"`model.lattice_max_neighbors` to at least {worst}, or lower the cutoff: the list "
        f"grows as r_c^3 / V_cell."
    )


class _DeferredOverflowCheck:
    """The overflow test WITHOUT a host sync (``deferred_overflow=True``).

    The sync form reads ``(nbr_cnt > C).sum()`` on the host right after the list kernel, which drains the
    stream every step (and -- worse under an async step boundary / CUDA
    graphs -- the point where the host stops running ahead of the device). Here the two statistics
    ``(overflow count, worst row)`` go to a PINNED host buffer with a non-blocking copy and a CUDA event;
    the next call polls completed events and raises :class:`LatticeOverflowError` for a step that
    overflowed -- one or two steps late, after that step trained on the first ``C`` images of the
    overflowing rows (the kernel keeps enumeration order, so the dropped images are the farthest
    neighbours of those rows). ``flush`` waits for everything outstanding (tests, end of training).
    """

    RING = 8

    def __init__(self) -> None:
        self._pending: list[tuple[torch.cuda.Event, torch.Tensor, int, float]] = []
        self._free: list[torch.Tensor] = []

    def _buffer(self) -> torch.Tensor:
        if self._free:
            return self._free.pop()
        return torch.empty(2, dtype=torch.int64, pin_memory=True)

    @torch._dynamo.disable  # host bookkeeping (pinned copy + CUDA event): never traced; a graph break, off the hot path
    def push(self, nbr_cnt: torch.Tensor, capacity: int, cutoff: float) -> None:
        self.poll()
        if len(self._pending) >= self.RING:
            self.poll(wait=True)  # the host is >= RING steps ahead of the device; bound the queue
        stats = torch.stack([(nbr_cnt > capacity).sum(), nbr_cnt.amax()]).to(torch.int64)
        host = self._buffer()
        host.copy_(stats, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._pending.append((event, host, capacity, cutoff))

    def poll(self, *, wait: bool = False) -> None:
        # Events complete in stream order, so the queue is polled FIFO and stops at the first pending one.
        while self._pending:
            event, host, capacity, cutoff = self._pending[0]
            if wait:
                event.synchronize()
            elif not event.query():
                break
            self._pending.pop(0)
            overflow, worst = int(host[0]), int(host[1])
            self._free.append(host)
            if overflow:
                raise LatticeOverflowError(
                    _overflow_message(
                        overflow,
                        worst,
                        capacity,
                        cutoff,
                        late=" -- deferred check, raised a step late",
                    )
                )

    def flush(self) -> None:
        self.poll(wait=True)


_DEFERRED_OVERFLOW = _DeferredOverflowCheck()


def flush_deferred_overflow_check() -> None:
    """Wait for every outstanding deferred overflow check (raises if one overflowed)."""
    _DEFERRED_OVERFLOW.flush()
