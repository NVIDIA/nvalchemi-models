# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The halo exchange of the key side ``[k | v | gk]`` between the ranks of a domain decomposition, and its adjoint.

A rank owns the global rows ``[row0, row0 + nr)`` (:func:`~.context.partition_rows`) and its key columns are ``cols = [owned | halo]`` with
the halo ids ascending. Because ownership is a contiguous ascending range per rank, the halo ids grouped by owner rank (in rank order) ARE
the halo in order: the receive buffer of one ``all_to_all_single`` lands in the halo slots without a permutation.

``HaloExchange.build`` runs ONE setup collective (the requested ids go to their owners); afterwards

* ``forward(local, out)``: ``out[:nr] = local``, ``out[nr:]`` = the halo rows received from their owners (one ``all_to_all_single`` of
  exactly the rows the neighbors need);
* ``reverse(grad_cols, grad_local)``: the adjoint: ``grad_local += grad_cols[:nr]`` and the halo rows' gradients travel back to their
  owners and are scatter-added into the owner's rows.

``<forward(x), y> == <x, reverse(y)>`` is the test of both. Shapes ``(rows, W)``, any dtype the backend moves (bf16 / fp32).

:class:`StaticHaloExchange` is the same exchange with fixed shapes and no host read per call (point-to-point messages with per-peer
capacities): the form a captured CUDA graph can hold.
"""

from __future__ import annotations

import copy

import torch
import torch.distributed as dist
from torch import Tensor

from .context import DomainContext, attention_pad, partition_rows

__all__ = ["HaloExchange", "StaticHaloExchange"]

TILE = 128
# every all_to_all_single message stays well under 2^31 elements: a larger exchange is cut into row groups
MAX_MESSAGE_ELEMS = 1 << 30
# a static per-peer capacity = the pair's larger direction x this margin (+ 1), rounded up to this alignment
STATIC_CAPACITY_MARGIN = 1.15
STATIC_CAPACITY_ALIGN = 8


class HaloExchange:
    def __init__(
        self,
        ctx: DomainContext,
        halo: Tensor,
        send_idx: Tensor,
        recv_splits: list[int],
        send_splits: list[int],
        group=None,
        below_cap: int | None = None,
        above_cap: int | None = None,
    ) -> None:
        self.ctx, self.halo, self.send_idx = ctx, halo, send_idx
        self.recv_splits, self.send_splits, self.group = recv_splits, send_splits, group
        self.global_layout = False
        # halo ids below the owned block (ascending halo: the first ``n_below`` entries)
        self.n_below = int((halo < ctx.row0).sum())
        self.n_above = int(halo.numel()) - self.n_below
        # static capacities: with ``below_cap`` / ``above_cap`` the attention layout is ``R dead+below | owned | above + dead`` with ``R`` =
        # ``below_cap`` rounded up to a tile and a fixed tail of ``above_cap`` columns, so the column count never changes with the halo
        # size; the slack columns are dead (zero key rows, amask 0).
        self.below_cap, self.above_cap = below_cap, above_cap
        if below_cap is None:
            self.pad = attention_pad(self.n_below)  # dead columns in front of the attention layout
        else:
            r = -(-int(below_cap) // TILE) * TILE
            if self.n_below > r:
                raise RuntimeError(
                    f"halo below the owned block ({self.n_below}) exceeds the static capacity ({r})"
                )
            self.pad = r - self.n_below
        if above_cap is None:
            self.tail = 0
        else:
            if self.n_above > int(above_cap):
                raise RuntimeError(
                    f"halo above the owned block ({self.n_above}) exceeds the static capacity ({above_cap})"
                )
            self.tail = int(above_cap) - self.n_above
        self.global_rows = None  # set by sync_extent(): the group count must agree across ranks
        # row groups per exchange (>= this; more when a message would pass ``MAX_MESSAGE_ELEMS`` elements): cuts the send / receive scratch
        self.min_groups = 1
        self._plans: dict[int, list] = {}

    def as_global(self) -> HaloExchange:
        """The same exchange in the ATTENTION layout: ``out`` / ``grad_cols`` hold the columns in increasing global order ``[halo below |
        owned | halo above]`` behind ``pad`` zero (dead) rows, so the owned block starts on a 128 boundary, instead of ``[owned | halo]``;
        ``out`` has ``pad + nr + n_halo`` rows. The list attention's high-precision backward needs that order."""
        c = copy.copy(self)
        c.global_layout = True
        return c

    def compact(self) -> HaloExchange:
        """The attention layout WITHOUT the static capacities' dead columns (the row-chunked gradient step's rank buffers): ``[halo below |
        owned | halo above | dump]``, ``n_below + nr + n_above + 1`` rows (the last one a zeroed dump row, as the static exchange's)."""
        c = copy.copy(self)
        c.global_layout, c.pad, c.tail = True, 0, 1
        return c

    @property
    def n_halo(self) -> int:
        return int(self.halo.numel())

    @classmethod
    def build(cls, ctx: DomainContext, halo: Tensor, group=None) -> HaloExchange:
        """``halo``: this rank's ascending global halo ids (``rank_columns(...).cols[ctx.nr:]``). One ``all_to_all_single`` of the requested ids."""
        world = ctx.world
        bounds = torch.tensor(partition_rows(ctx.n, world), device=halo.device)
        owner = torch.bucketize(
            halo, bounds[1:], right=True
        )  # rank q owns [bounds[q], bounds[q + 1])
        counts = torch.bincount(owner, minlength=world)
        recv_splits = [int(c) for c in counts.tolist()]
        if (
            world == 1
        ):  # one rank: it owns every row, there is no peer to ask (and no process group needed)
            return cls(
                ctx, halo, (halo - ctx.row0).to(torch.long), recv_splits, list(recv_splits), group
            )
        send_counts = torch.empty_like(counts)
        dist.all_to_all_single(send_counts, counts, group=group)
        send_splits = [int(c) for c in send_counts.tolist()]
        req = torch.empty(sum(send_splits), dtype=halo.dtype, device=halo.device)
        dist.all_to_all_single(
            req,
            halo.contiguous(),
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
            group=group,
        )
        return cls(ctx, halo, (req - ctx.row0).to(torch.long), recv_splits, send_splits, group)

    # ----------------------------------------------------------------------------------------------- row-grouped exchange
    def sync_extent(self) -> None:
        """Agree on the largest per-rank row count over the ranks (one all-reduce MAX): the number of row groups of an exchange must be the
        SAME on every rank (the collectives of one exchange are matched in order), and it depends on the message size, which differs per
        rank -- ranks that picked 4 and 5 groups deadlock at the first key-side all_to_all."""
        rows = torch.tensor(
            [max(self.n_halo, int(self.send_idx.numel()))],
            dtype=torch.long,
            device=self.send_idx.device,
        )
        if len(self.send_splits) > 1:
            dist.all_reduce(rows, op=dist.ReduceOp.MAX, group=self.group)
        self.global_rows = int(rows)

    def _groups_for(self, width: int) -> int:
        local = max(self.n_halo, int(self.send_idx.numel()))
        rows = self.global_rows if self.global_rows is not None else local
        return max(int(self.min_groups), -(-rows * int(width) // MAX_MESSAGE_ELEMS), 1)

    def _plan(self, g_count: int) -> list:
        """``g_count`` row groups: group ``g`` takes the g-th slice of EVERY peer's rows (the sender and the receiver compute the same slice
        from the same count). Per group: ``(send_sel, send_splits, recv_halo, recv_splits)`` -- the owned rows to send, the halo rows
        (indices into ``self.halo``) received."""
        hit = self._plans.get(g_count)
        if hit is not None:
            return hit
        dev = self.send_idx.device
        r_off = [0]
        s_off = [0]
        for c in self.recv_splits:
            r_off.append(r_off[-1] + c)
        for c in self.send_splits:
            s_off.append(s_off[-1] + c)
        plans = []
        for g in range(g_count):
            sel, ssp, rh, rsp = [], [], [], []
            for q, (rq, sq) in enumerate(zip(self.recv_splits, self.send_splits, strict=True)):
                lo, hi = rq * g // g_count, rq * (g + 1) // g_count
                slo, shi = sq * g // g_count, sq * (g + 1) // g_count
                rh.append(torch.arange(r_off[q] + lo, r_off[q] + hi, device=dev, dtype=torch.long))
                rsp.append(hi - lo)
                sel.append(self.send_idx[s_off[q] + slo : s_off[q] + shi])
                ssp.append(shi - slo)
            plans.append((torch.cat(sel), ssp, torch.cat(rh), rsp))
        self._plans[g_count] = plans
        return plans

    def _out_rows(self, halo_idx: Tensor) -> Tensor:
        """Row of the column buffer holding halo entry ``i`` (``[owned | halo]``, or the attention layout ``pad | below | owned | above``)."""
        nr = self.ctx.nr
        if not self.global_layout:
            return nr + halo_idx
        return self.pad + torch.where(halo_idx < self.n_below, halo_idx, halo_idx + nr)

    def _forward_grouped(self, local: Tensor, out: Tensor, g_count: int) -> None:
        nr, w = self.ctx.nr, out.shape[1]
        if self.global_layout:
            nb, pd = self.n_below, self.pad
            out[:pd].zero_()
            if self.tail:
                out[pd + nb + nr + self.n_above :].zero_()
            own = out[pd + nb : pd + nb + nr]
        else:
            own = out[:nr]
        if own.data_ptr() != local.data_ptr():
            own.copy_(local)
        for send_sel, ssp, recv_halo, rsp in self._plan(g_count):
            send = local.index_select(0, send_sel).contiguous()
            recv = torch.empty((int(recv_halo.numel()), w), dtype=out.dtype, device=out.device)
            dist.all_to_all_single(
                recv, send, output_split_sizes=rsp, input_split_sizes=ssp, group=self.group
            )
            out.index_copy_(0, self._out_rows(recv_halo), recv)

    def _reverse_grouped(self, grad_cols: Tensor, grad_local: Tensor, g_count: int) -> None:
        nr, w = self.ctx.nr, grad_cols.shape[1]
        if self.global_layout:
            grad_local.add_(grad_cols[self.pad + self.n_below : self.pad + self.n_below + nr])
        else:
            grad_local.add_(grad_cols[:nr])
        for send_sel, ssp, recv_halo, rsp in self._plan(g_count):
            halo_g = grad_cols.index_select(0, self._out_rows(recv_halo)).contiguous()
            back = torch.empty(
                (int(send_sel.numel()), w), dtype=grad_cols.dtype, device=grad_cols.device
            )
            dist.all_to_all_single(
                back, halo_g, output_split_sizes=ssp, input_split_sizes=rsp, group=self.group
            )
            grad_local.index_add_(0, send_sel, back)

    def forward(self, local: Tensor, out: Tensor) -> None:
        """``local (nr, W)`` -> ``out (nr + n_halo, W)``: owned rows, then the halo rows from their owners (``global_layout``: halo below,
        owned, halo above)."""
        nr = self.ctx.nr
        g_count = self._groups_for(out.shape[1])
        if g_count > 1:
            self._forward_grouped(local, out, g_count)
            return
        send = local.index_select(0, self.send_idx).contiguous()
        if self.global_layout:
            nb, pd = self.n_below, self.pad
            tmp = torch.empty((self.n_halo, out.shape[1]), dtype=out.dtype, device=out.device)
            dist.all_to_all_single(
                tmp,
                send,
                output_split_sizes=self.recv_splits,
                input_split_sizes=self.send_splits,
                group=self.group,
            )
            out[:pd].zero_()
            out[pd : pd + nb].copy_(tmp[:nb])
            own = out[pd + nb : pd + nb + nr]
            # the row-chunked step stages its first-stage output directly in the owned block of ``out``: nothing to copy
            if own.data_ptr() != local.data_ptr():
                own.copy_(local)
            out[pd + nb + nr : pd + nb + nr + self.n_above].copy_(tmp[nb:])
            if self.tail:
                out[pd + nb + nr + self.n_above :].zero_()
            return
        out[:nr].copy_(local)
        recv = out[nr : nr + self.n_halo]
        dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=self.recv_splits,
            input_split_sizes=self.send_splits,
            group=self.group,
        )

    def reverse(self, grad_cols: Tensor, grad_local: Tensor) -> None:
        """The adjoint: ``grad_cols (nr + n_halo, W)`` -> ``grad_local (nr, W) += ...`` (own rows + the gradients the neighbors computed for
        my rows)."""
        nr = self.ctx.nr
        g_count = self._groups_for(grad_cols.shape[1])
        if g_count > 1:
            self._reverse_grouped(grad_cols, grad_local, g_count)
            return
        if self.global_layout:
            nb, pd = self.n_below, self.pad
            grad_local.add_(grad_cols[pd + nb : pd + nb + nr])
            halo_g = torch.cat(
                [grad_cols[pd : pd + nb], grad_cols[pd + nb + nr : pd + nb + nr + self.n_above]]
            ).contiguous()
        else:
            grad_local.add_(grad_cols[:nr])
            halo_g = grad_cols[nr : nr + self.n_halo].contiguous()
        back = torch.empty(
            (int(self.send_idx.numel()), grad_cols.shape[1]),
            dtype=grad_cols.dtype,
            device=grad_cols.device,
        )
        dist.all_to_all_single(
            back,
            halo_g,
            output_split_sizes=self.send_splits,
            input_split_sizes=self.recv_splits,
            group=self.group,
        )
        grad_local.index_add_(0, self.send_idx, back)


class StaticHaloExchange:
    """The key-side exchange with FIXED shapes and no host reads per call -- the form a captured CUDA graph can hold.

    Built once per decomposition epoch from the dynamic :class:`HaloExchange` (host reads allowed then): the peer set (ranks with traffic in
    either direction) and, per peer, one capacity ``cap_q = round_up(max(send_q, recv_q) * STATIC_CAPACITY_MARGIN)`` that BOTH ends compute
    identically (the pair's larger direction), so a sender's padded message always matches the receiver's slot. Per call (device-only):
    ``index_select`` of the padded send rows, ONE ``batch_isend_irecv`` of ``(cap_q, W)`` blocks, ``index_copy_`` into the column buffer with
    the padding slots aimed at row 0 (a dead row of the attention layout, zeroed again afterwards) and masked to zero in the adjoint. The
    attention layout only (``as_global``). Overflow of a capacity is an epoch-time error; the caller re-decomposes on it."""

    def __init__(self, ex: HaloExchange) -> None:
        if ex.below_cap is None or ex.above_cap is None:
            raise ValueError(
                "StaticHaloExchange needs the static key-column layout (below_cap / above_cap)"
            )
        if ex.pad < 1:
            raise ValueError(
                "StaticHaloExchange needs at least one dead front column (below_cap rounded > halo below)"
            )
        ctx = ex.ctx
        self.ctx, self.group, self.global_layout = ctx, ex.group, True
        self.pad, self.tail, self.n_below, self.n_above = ex.pad, ex.tail, ex.n_below, ex.n_above
        self.n_halo = ex.n_halo
        # row groups per exchange (set by the step from the options): the scratch is 1 / G of the halo, fixed shapes per group
        self.min_groups = 1
        dev = ex.send_idx.device
        send, recv = list(ex.send_splits), list(ex.recv_splits)
        self.peers = [q for q in range(ctx.world) if q != ctx.rank and (send[q] > 0 or recv[q] > 0)]
        align = STATIC_CAPACITY_ALIGN
        caps = [
            max(align, -(-int(max(send[q], recv[q]) * STATIC_CAPACITY_MARGIN + 1) // align) * align)
            for q in self.peers
        ]
        self.caps = caps
        offs = [0]
        for c in caps:
            offs.append(offs[-1] + c)
        self.offs, total = offs, offs[-1]
        s_off, r_off = [0], [0]
        for q in range(ctx.world):
            s_off.append(s_off[-1] + send[q])
            r_off.append(r_off[-1] + recv[q])
        send_rows = torch.zeros(total, dtype=torch.long, device=dev)
        valid = torch.zeros(total, dtype=torch.bool, device=dev)
        # halo index (ascending gid) of every receive slot (pad: 0, masked)
        recv_halo = torch.zeros(total, dtype=torch.long, device=dev)
        for j, q in enumerate(self.peers):
            if send[q]:
                send_rows[offs[j] : offs[j] + send[q]] = ex.send_idx[s_off[q] : s_off[q + 1]]
            if recv[q]:
                valid[offs[j] : offs[j] + recv[q]] = True
                recv_halo[offs[j] : offs[j] + recv[q]] = torch.arange(
                    r_off[q], r_off[q + 1], device=dev
                )
        send_valid = torch.zeros(total, dtype=torch.bool, device=dev)
        for j, q in enumerate(self.peers):
            send_valid[offs[j] : offs[j] + send[q]] = True
        nr, nb = ctx.nr, ex.n_below
        self.send_rows, self.send_valid, self.recv_valid = send_rows, send_valid, valid
        # attention-layout row of every receive slot
        rows = self.pad + torch.where(recv_halo < nb, recv_halo, recv_halo + nr)
        self.recv_rows = torch.where(valid, rows, torch.zeros_like(rows))
        # the owned-first layout ([owned | halo]) rows, for the embedding's reverse
        self.recv_rows_of = torch.where(valid, nr + recv_halo, torch.zeros_like(rows))
        self._send_keep = send_valid.unsqueeze(1)
        self._group_plans: dict[int, list] = {}
        self._scratch = None

    def as_global(self) -> StaticHaloExchange:
        return self

    def compact(self) -> StaticHaloExchange:
        """:meth:`HaloExchange.compact`: no dead front / tail columns, the padding receive slots aimed at the dump row ``n_below + nr +
        n_above`` (zeroed again after each forward)."""
        c = copy.copy(self)
        dump = self.n_below + self.ctx.nr + self.n_above
        c.recv_rows = torch.where(
            self.recv_valid, self.recv_rows - self.pad, torch.full_like(self.recv_rows, dump)
        )
        c.pad, c.tail = 0, 1
        return c

    def sync_extent(self) -> None:  # no group count to agree on
        return None

    def _group_plan(self, g_count: int) -> list:
        """``g_count`` row groups of the fixed per-peer slots (group ``g`` takes the g-th slice of EVERY peer's capacity; both ends derive it
        from the same capacity, so the messages match). Per group: ``(slot_idx, [(peer, lo, hi)])`` -- the global slot indices of the group
        and each peer's slice of the group buffer. Built once per group count (host work at the epoch, never inside a captured step)."""
        hit = self._group_plans.get(g_count)
        if hit is not None:
            return hit
        dev = self.send_rows.device
        plans = []
        for g in range(g_count):
            idx, seg, pos = [], [], 0
            for j, q in enumerate(self.peers):
                c = self.caps[j]
                lo = self.offs[j] + (c * g) // g_count
                hi = self.offs[j] + (c * (g + 1)) // g_count
                if hi > lo:
                    idx.append(torch.arange(lo, hi, device=dev))
                    seg.append((q, pos, pos + hi - lo))
                    pos += hi - lo
            plans.append(
                (torch.cat(idx) if idx else torch.empty(0, dtype=torch.long, device=dev), seg)
            )
        self._group_plans[g_count] = plans
        return plans

    def _groups(self) -> list:
        return self._group_plan(max(1, int(self.min_groups)))

    def _p2p_seg(self, send: Tensor, recv: Tensor, seg: list) -> None:
        ops = []
        for q, lo, hi in seg:
            ops.append(dist.P2POp(dist.isend, send[lo:hi].contiguous(), q, self.group))
            ops.append(dist.P2POp(dist.irecv, recv[lo:hi], q, self.group))
        if ops:
            for r in dist.batch_isend_irecv(ops):
                r.wait()

    def forward(self, local: Tensor, out: Tensor) -> None:
        """Row-grouped (``min_groups``): the send / receive scratch is 1 / G of the halo, fixed shapes per group."""
        nr, nb, pd = self.ctx.nr, self.n_below, self.pad
        own = out[pd + nb : pd + nb + nr]
        if own.data_ptr() != local.data_ptr():
            own.copy_(local)
        sbuf, rbuf = self._group_scratch(out.shape[1], out.dtype, out.device, 2)
        for slot_idx, seg in self._groups():
            n = int(slot_idx.numel())
            if n == 0:
                continue
            send, recv = sbuf[:n], rbuf[:n]
            torch.index_select(local, 0, self.send_rows.index_select(0, slot_idx), out=send)
            self._p2p_seg(send, recv, seg)
            out.index_copy_(
                0, self.recv_rows.index_select(0, slot_idx), recv
            )  # padding slots land on row 0 ...
        del sbuf, rbuf
        # released after the call: kept, it would be live at the backward-layer peak (no exchange in flight there)
        self._scratch = None
        out[:pd].zero_()  # ... which (with the rest of the dead front rows) is zeroed again
        if self.tail:
            out[pd + nb + nr + self.n_above :].zero_()

    def _group_scratch(self, width: int, dtype: torch.dtype, device, count: int) -> list[Tensor]:
        """``count`` scratch buffers of the largest group's slot count, reused by every group of one exchange: the process group stashes a
        P2P's tensors until its watchdog sees the work done, so fresh per-group buffers were ALL live at once (the whole halo twice) instead
        of one group's. Reuse is ordered: each group's ``wait`` joins the communication stream into the current one. One flat buffer per
        exchange CALL, shared by all its groups (a ``(rows, width)`` view of the flat storage is contiguous, so the P2P slices stay
        contiguous) and dropped at the call's end."""
        mx = max((int(si.numel()) for si, _ in self._groups()), default=0)
        need = mx * int(width)
        cache = self._scratch
        if (
            cache is None
            or cache[0].dtype != dtype
            or cache[0].device != torch.device(device)
            or cache[0].numel() < need
            or len(cache) < count
        ):
            # +8 columns of slack: the forward (width D) and the column reverse (D + 3) then share one allocation
            cache = self._scratch = [
                torch.empty(max(mx * (int(width) + 8), 1), dtype=dtype, device=device)
                for _ in range(count)
            ]
        return [c[:need].view(mx, int(width)) for c in cache[:count]]

    def _reverse_into(self, grad_cols: Tensor, grad_local: Tensor, rows: Tensor) -> None:
        hbuf, bbuf = self._group_scratch(grad_cols.shape[1], grad_cols.dtype, grad_cols.device, 2)
        for slot_idx, seg in self._groups():
            n = int(slot_idx.numel())
            if n == 0:
                continue
            halo_g, back = hbuf[:n], bbuf[:n]
            torch.index_select(grad_cols, 0, rows.index_select(0, slot_idx), out=halo_g)
            halo_g.mul_(self.recv_valid.index_select(0, slot_idx).unsqueeze(1).to(grad_cols.dtype))
            self._p2p_seg(halo_g, back, seg)
            back.mul_(
                self._send_keep.index_select(0, slot_idx).to(back.dtype)
            )  # padded send slots add nothing
            grad_local.index_add_(0, self.send_rows.index_select(0, slot_idx), back)
        del hbuf, bbuf
        # released after the call: kept, it would be live at the backward-layer peak (no exchange in flight there)
        self._scratch = None

    def reverse(self, grad_cols: Tensor, grad_local: Tensor) -> None:
        nr, nb, pd = self.ctx.nr, self.n_below, self.pad
        grad_local.add_(grad_cols[pd + nb : pd + nb + nr])
        self._reverse_into(grad_cols, grad_local, self.recv_rows)

    def reverse_owned_first(self, grad_cols: Tensor, grad_local: Tensor) -> None:
        """The adjoint on the OWNED-FIRST column buffer ``[owned | halo]`` (the embedding backward's ``dpos_col``): same fixed-shape P2P, the
        halo rows read at ``nr + halo index``."""
        nr = self.ctx.nr
        grad_local.add_(grad_cols[:nr])
        self._reverse_into(grad_cols, grad_local, self.recv_rows_of)
