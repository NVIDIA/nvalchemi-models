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

"""Reach attention for the layer bundle: the native kernels and the torch reference.

Attention is REACH-ONLY: ``default`` runs the bf16 reach forward /
backward, ``high_precision`` the six_term reach forward / backward (six attention terms; three is reserved and refused at plan time). The
kernels take the image list at ITS capacity (any multiple of 32: up to 8192 at kernel scope, 1024 in the release envelope), raw sample ids and empty packs. Both groups
(the gated image-list heads and the dense group) are ONE launch in the installed kernels; the DAG helper
(:mod:`.dag`) already carries them as two concurrent branches (ready for split kernels).

Operand layouts (the kernels' contract): ``q / k / v (P, H, N, DH)`` and ``gq / gk (P, N, HL, 64)`` are strided VIEWS of the
packed ``(M, W)`` qkv buffer (unit last stride, the other strides multiples of 8 / 4 elements); outputs ``o (P, N, H, DH)``
(bf16, default: the o_dv operand), ``o32`` fp32 (saved), ``dmom (P, N, HL, 24)`` fp32 dir-value moments, ``lse (P, H, N)``.

The reference is :func:`..list_attention_reference.rect_list_attention_reference` (gather form, any device, differentiable);
its backward is the vjp of that forward. Imports only ``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.attention.list_attention import (
    LIST_ATTN_BWD_BUNDLE,
    LIST_ATTN_BWD_REACH_MAX_COLS,
    LIST_ATTN_BWD_SIX_TERM_MAX_COLS,
    LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE,
    LIST_ATTN_FWD_BUNDLE,
    LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE,
    check_list_columns,
    list_cols_limit,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import ModelSpec, PrecisionClass
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import Arch
from nvalchemi_models.models.chi._kernels._operations import kernel, kernel_impl, kernel_usable
from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode
from nvalchemi_models.models.chi._layers.attention.list_attention import (
    rect_list_attention_reference,
)

__all__ = ["AttnImpl", "AttnOperands", "select_attention"]


TAIL_CAPTURE_MISSES = [0]  # raw (untailed) params tables handed to a kernel DURING a graph capture
_TAILED: dict = {}  # (device, delta, params ptr) -> (params, version, the [params (8), delta, 0 x 7] buffer)


def _pretailed_params(params: Tensor) -> Tensor:
    """The ``params`` of every native attention call as the 16-float ``[params (8), delta, 0 x 7]`` buffer the bundle otherwise builds
    with a device-side cat on EVERY call (the four reach bundles accept the tailed form as is). The buffer is built once per (params tensor,
    version, delta) OUTSIDE a graph capture and reused; during a capture without a cached buffer the raw table is returned
    (the bundle appends the tail itself: correct, just one launch more). ``delta`` is the bundle's own knob
    (the process ``attn_cutoff_delta``, :func:`cutoff_mode.attn_cutoff_delta`, read on every call; default 0.5, must be > 0)."""
    dl = float(cutoff_mode.attn_cutoff_delta())
    key = (params.device, dl, params.data_ptr())
    hit = _TAILED.get(key)
    if hit is not None and hit[0] is params and hit[1] == params._version:
        return hit[2]
    if not params.is_cuda or torch.cuda.is_current_stream_capturing() or not dl > 0.0:
        if params.is_cuda and torch.cuda.is_current_stream_capturing():
            TAIL_CAPTURE_MISSES[0] += (
                1  # the raw 8-float table recorded into a graph (audit: the gate's route proof reads it)
            )
        return params
    tail = torch.zeros(8, dtype=torch.float32, device=params.device)
    tail[0] = dl
    out = torch.cat((params.reshape(-1).to(torch.float32), tail))
    _TAILED[key] = (params, params._version, out)
    return out


@dataclass(frozen=True)
class AttnOperands:
    """The attention call's per-layer inputs (views, no copies). ``g`` is the layer geometry dict."""

    q: Tensor
    k: Tensor
    v: Tensor
    gq: Tensor
    gk: Tensor
    g: dict
    params: Tensor  # (2, 4) fp32
    scale: float
    list_cutoff: float
    dv_cubic_scale: float
    row0: int = 0  # first owned row of the call in the key columns (graph parallelism: q / o / lists cover rows [row0, row0 + NR) of the N columns of k / v / gk)


HOIST_PREP_MAX_ROWS = 2048  # the hoisted forward prep: small systems only (one prep state per layer: ~36 B per row x list slot)


def _ag(g: dict, name: str):
    """The attention's per-column geometry: the ``att_*`` (globally ordered key columns, graph parallelism) entry when present, else the plain one."""
    return g.get("att_" + name, g[name])


def _check_layout(a: AttnOperands, native_bwd: bool = False) -> None:
    """Loud layout guard for rectangular calls: a rectangular geometry carries its attention layout (``att_*``), and the row0 handed in must be its row0.
    The native reach BACKWARD requires globally ordered key columns (its forward tolerates any order)."""
    g = a.g
    if "att_row0" in g and int(g["att_row0"]) != int(a.row0):
        raise RuntimeError(
            f"attention row0 {int(a.row0)} != the geometry's attention-layout row0 {int(g['att_row0'])} (set runtime.row0 = the geometry's att_row0)"
        )


class AttnImpl:
    """One attention implementation (forward + backward) of one precision class."""

    def __init__(self, precision: PrecisionClass, native: bool) -> None:
        self.precision = precision
        self.native = native
        self.is_high_precision = precision is PrecisionClass.HIGH_PRECISION
        self.name = ("kernel-reach-" if native else "torch-reference-") + precision.value
        self.fwd_bundle = (
            LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE if self.is_high_precision else LIST_ATTN_FWD_BUNDLE
        )
        self.bwd_bundle = (
            LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE if self.is_high_precision else LIST_ATTN_BWD_BUNDLE
        )
        # both reach backwards accumulate the geometry cotangents in-kernel (default-class: the accumulators sit before ``dq``; the
        # high-precision one takes them as trailing arguments)
        self.acc_in_kernel = bool(native)
        # the hoisted forward preparation (high_precision, rows <= HOIST_PREP_MAX_ROWS): one state per layer key, filled by ``fwd_prep`` (a
        # side-stream DAG node issued after the geometry) and read by that layer's ``fwd``
        self._prep: dict = {}

    def _engine(self):
        """The high_precision forward engine with the ``stage`` split: the six_term reach bundle's entry (``entry.run`` forwards ``stage`` / ``state`` to
        ``kernel.run``). default has none: the bf16 forward bundle has no hoistable split."""
        if not self.is_high_precision:
            return None
        mod = getattr(
            kernel(self.fwd_bundle, torch.device("cuda", torch.cuda.current_device())),
            "module",
            None,
        )
        return mod if getattr(mod, "HOIST_STAGES", False) else None

    def _engine_run(self, a: AttnOperands, hm: Tensor, outs: tuple, gen_code, **kw):
        eng = self._engine()
        return eng.run(*self._lrx_ops(a, hm), gen_code, *outs, **kw)

    def hoist_prep_ok(self, rows: int, cols: int) -> bool:
        """Whether the forward's input-only preparation (the reach forward's prep grid: windows from the image list and the
        layer's envelope) can run as a separate, early node: high-precision, native, square calls up to HOIST_PREP_MAX_ROWS rows,
        and an engine with the ``stage`` split. Shapes the engine does not split (its one-launch tiny classes, multi-pass lists)
        make the prep node a no-op and the attention a plain call."""
        if not (self.native and rows == cols and rows <= HOIST_PREP_MAX_ROWS):
            return False
        return self._engine() is not None

    def prep_splits(
        self,
        a: AttnOperands,
        hm: Tensor,
        o: Tensor,
        o32: Tensor,
        dmom: Tensor,
        lse: Tensor,
        gen_code=None,
    ) -> bool:
        """Whether this layer call's forward splits into a hoistable prep (host-only check; the one-launch tiny classes and the
        dense-first / multi-pass shapes do not): the DAG adds the side-stream prep node only then (an empty node still costs
        its fork / join in the graph)."""
        return bool(self._engine_run(a, hm, (o32, dmom, lse), gen_code, stage="check"))

    def _lrx_ops(self, a: AttnOperands, hm: Tensor):
        g = a.g
        return (
            a.q, a.k, a.v, g["nbr_disp"], g["nbr_dist"], _ag(g, "nbr_col"), a.gq, a.gk, _ag(g, "pos"),
            g.get("att_col_amask", g.get("col_amask", g["amask"])), _ag(g, "sid"), _pretailed_params(a.params), hm,
            float(a.scale), float(a.list_cutoff), float(a.dv_cubic_scale), 0, 0, _ag(g, "tile_rowptr"), _ag(g, "tile_cols"),
            int(a.row0),
        )  # fmt: skip

    def fwd_prep(
        self,
        a: AttnOperands,
        hm: Tensor,
        o: Tensor,
        o32: Tensor,
        dmom: Tensor,
        lse: Tensor,
        key,
        gen_code=None,
    ) -> None:
        """The input-only half of layer ``key``'s forward (launches the prep grid only; reads no q / k / v): issue it as soon as
        the geometry is final. ``fwd(..., prep_key=key)`` runs the other half."""
        st = self._prep.setdefault(key, {})
        self._engine_run(a, hm, (o32, dmom, lse), gen_code, stage="prep", state=st)

    # ------------------------------------------------------------------------------------------------ forward
    def fwd(
        self,
        a: AttnOperands,
        hm: Tensor,
        o: Tensor | None,
        o32: Tensor,
        dmom: Tensor,
        lse: Tensor,
        gen_code: Tensor,
        will_backward: bool = False,
        prep_key=None,
        dense_dead: bool = False,
    ) -> None:
        """``o`` (default: bf16 (P,N,H,DH); high_precision: the unread bf16 slot), ``o32`` / ``dmom`` / ``lse`` fp32, written in place.
        ``prep_key``: the layer key of a :meth:`fwd_prep` issued earlier (its state is consumed here). ``dense_dead`` (the plan's
        host-known fact: every dense head of the call masked) is accepted for the shared signature and unused here: the dense launches
        run and write the masked heads' values."""
        g = a.g
        _check_layout(a, False)
        if self.native:
            # the column bound (list_cols_limit): the reach forwards' dense-live cap (unless the caller declared
            # the call list-only: dense_heads_off), and a call with a backward the backward's count
            lim = list_cols_limit("six_term" if self.is_high_precision else "bf16", will_backward)
            if lim is not None:
                check_list_columns(int(a.k.shape[2]), "release list_attn", limit=lim)
            params = _pretailed_params(a.params)
            outs = (
                (o32, dmom, lse) if self.is_high_precision else (o, o32, dmom, lse)
            )  # the high_precision reach forward has no bf16 ``o``
            kern = kernel(self.fwd_bundle, a.q.device)
            ops_ = (
                a.q, a.k, a.v, g["nbr_disp"], g["nbr_dist"], _ag(g, "nbr_col"), a.gq, a.gk, _ag(g, "pos"), g.get("att_col_amask", g.get("col_amask", g["amask"])), _ag(g, "sid"),
                params, hm, a.scale, a.list_cutoff, a.dv_cubic_scale, 0, 0, _ag(g, "tile_rowptr"), _ag(g, "tile_cols"), a.row0,
            )  # fmt: skip
            if prep_key is not None and self._engine() is not None:
                self._engine_run(
                    a, hm, outs, gen_code, stage="rest", state=self._prep.get(prep_key)
                )
                return
            kern.run(*ops_, gen_code, *outs)
            return
        with torch.no_grad():
            o32_, d_, lse_ = rect_list_attention_reference(
                a.q, a.k, a.v, g["nbr_disp"], g["nbr_dist"], _ag(g, "nbr_col"), a.gq, a.gk, _ag(g, "pos"), g.get("att_col_amask", g.get("col_amask", g["amask"])), _ag(g, "sid"),
                a.params, hm, a.scale, a.list_cutoff, a.dv_cubic_scale, _ag(g, "tile_rowptr"), _ag(g, "tile_cols"), a.row0,
                round_bf16=False if self.is_high_precision else None,  # high_precision: fp32 operands
                default_round=None if self.is_high_precision else True,  # default: bf16 operands like its kernels unless forced
                delta=float(cutoff_mode.attn_cutoff_delta()),
            )  # fmt: skip
        o32.copy_(o32_)
        if o is not None:
            o.copy_(
                o32_
            )  # default: rounded to bf16 once by the copy (high_precision: no bf16 ``o``)
        dmom.copy_(d_)
        lse.copy_(lse_)

    # ----------------------------------------------------------------------------------------------- backward
    def bwd(
        self, a: AttnOperands, hm: Tensor, o32: Tensor, lse: Tensor, go: Tensor, ddmom: Tensor,
        dq: Tensor, dk: Tensor, dv: Tensor, dgq: Tensor, dgk: Tensor, dparams: Tensor, d_nbr_disp: Tensor, dpos: Tensor,
        d_nbr_disp_acc: Tensor | None = None, dpos_acc: Tensor | None = None,
    ) -> None:  # fmt: skip
        """Geometry gradients always on (``want_geom`` = 1). ``go (P,N,H,DH)`` (default bf16 / high_precision fp32), ``ddmom (P,N,HL,24)``
        fp32. Outputs ``dq (P,H,N,DH)``, ``dk``, ``dv`` (default bf16 / high_precision fp32), ``dgq (P,N,HL,64)`` ..., written in place.
        The installed reach backwards write every cell of every output (NaN-poison gate; ``dq/dk/dv`` may be strided
        views, e.g. the permuted head-major buffers of P > 1): the caller does not zero-fill them. ``acc_in_kernel`` (native):
        ``d_nbr_disp_acc`` / ``dpos_acc`` are given and the outputs ``d_nbr_disp`` / ``dpos`` are ``acc + gradient`` (they may be
        the accumulators themselves); otherwise the outputs are the plain gradients."""
        g = a.g
        _check_layout(a, self.native)
        if self.native:
            lim = (
                LIST_ATTN_BWD_SIX_TERM_MAX_COLS
                if self.is_high_precision
                else LIST_ATTN_BWD_REACH_MAX_COLS
            )
            if int(a.k.shape[2]) > lim:
                raise NotImplementedError(
                    f"the reach backward is validated up to {lim} columns (got {int(a.k.shape[2])})"
                )
            # the default backward reads the delta from the process env, except the sm80 port, which takes the tailed buffer (else it cats the tail per call)
            params = (
                a.params
                if (
                    not self.is_high_precision
                    and not (a.q.is_cuda and torch.cuda.get_device_capability(a.q.device)[0] == 8)
                )
                else _pretailed_params(a.params)
            )
            if (d_nbr_disp_acc is None) != (dpos_acc is None):
                raise ValueError(
                    "the accumulating backward takes d_nbr_disp_acc and dpos_acc together"
                )
            # without accumulators the kernels' PLAIN call: the outputs are the plain gradients. That is the graph-parallel layer backward (cols != rows: the row sums come from the
            # reverse-exchange block, ``layer._bwd_dag`` passes no accumulators) and the training reach route.
            accs = (
                (d_nbr_disp_acc, dpos_acc)
                if (self.acc_in_kernel and d_nbr_disp_acc is not None)
                else ()
            )
            acc_pre, acc_post = ((), accs) if self.is_high_precision else (accs, ())
            kernel(self.bwd_bundle, a.q.device).run(
                a.q, a.k, a.v, g["nbr_disp"], g["nbr_dist"], _ag(g, "nbr_col"), a.gq, a.gk, _ag(g, "pos"), g.get("att_col_amask", g.get("col_amask", g["amask"])), _ag(g, "sid"),
                params, hm, a.scale, a.list_cutoff, a.dv_cubic_scale, 1, 0, _ag(g, "tile_rowptr"), _ag(g, "tile_cols"), a.row0,
                o32, lse, go, ddmom, *acc_pre, dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos, *acc_post,
            )  # fmt: skip
            return
        leaves = [t.detach().float().requires_grad_(True) for t in (a.q, a.k, a.v, a.gq, a.gk)]
        disp = g["nbr_disp"].detach().float().requires_grad_(True)
        pos = _ag(g, "pos").detach().float().requires_grad_(True)
        with torch.enable_grad():
            o32_, d_, _ = rect_list_attention_reference(
                *leaves[:3], disp, g["nbr_dist"], _ag(g, "nbr_col"), leaves[3], leaves[4], pos, g.get("att_col_amask", g.get("col_amask", g["amask"])), _ag(g, "sid"),
                a.params, hm, a.scale, a.list_cutoff, a.dv_cubic_scale, _ag(g, "tile_rowptr"), _ag(g, "tile_cols"), a.row0,
                round_bf16=False if self.is_high_precision else None,  # high_precision: fp32 operands
                default_round=None if self.is_high_precision else True,  # default: bf16 operands like its kernels unless forced
                delta=float(cutoff_mode.attn_cutoff_delta()),
            )  # fmt: skip
            grads = torch.autograd.grad(
                (o32_, d_),
                [*leaves, disp, pos],
                grad_outputs=(go.float(), ddmom.float()),
                allow_unused=True,
            )
        outs = (dq, dk, dv, dgq, dgk, d_nbr_disp, dpos)
        for dst, gr in zip(outs, grads, strict=True):
            dst.copy_(gr if gr is not None else torch.zeros_like(dst))
        dparams.zero_()


def select_attention(
    spec: ModelSpec,
    precision: PrecisionClass,
    arch: Arch | None,
    rows: int,
    slots: int,
    *,
    native: bool = True,
) -> tuple[AttnImpl, list[str]]:
    """The reach attention of ``precision``: the native kernels where the (internal, arch) row is usable and the bundles
    load on a CUDA device, else the torch reference (with the reasons)."""
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
        Internal,
        arch_name,
        internal_spec,
    )

    skipped: list[str] = []
    is_high_precision = precision is PrecisionClass.HIGH_PRECISION
    internal = Internal.ATTN_FWD_HIGH_PRECISION if is_high_precision else Internal.ATTN_FWD
    row = internal_spec(internal, arch) if arch is not None else None
    bwd_row = (
        internal_spec(
            Internal.ATTN_BWD_HIGH_PRECISION if is_high_precision else Internal.ATTN_BWD, arch
        )
        if arch is not None
        else None
    )
    # the rows' list-capacity scope gate (registry data): a list wider than the gated capacity runs the reference
    caps = [
        r.max_slots
        for r in (row, bwd_row)
        if r is not None and r.available and r.max_slots is not None
    ]
    why = None
    if not native:
        why = "native kernels not requested"
    elif row is None or not row.available:
        why = "no native kernel for this arch"
    elif spec is not None and (shape_why := spec.shape_table_reason()) is not None:
        # the model's shape-table scope (contracts.SUPPORTED_HEADS, D % 128): route_plan's override of the stages is replaced by the layer's
        # own resolution, so the attention honours it here
        why = f"outside the kernel shape table: {shape_why}"
    elif caps and int(slots) > min(caps):
        why = f"slots={int(slots)} exceeds the {arch_name(arch)} attention limit {min(caps)}"
    elif not torch.cuda.is_available():
        why = "no CUDA device"
    else:
        impl = AttnImpl(precision, True)
        if kernel_usable(impl.fwd_bundle) and kernel_usable(impl.bwd_bundle):
            return impl, skipped
        why = f"{impl.fwd_bundle} / {impl.bwd_bundle} do not load"
        if kernel_impl() == "reference":
            # the process-global switch, not the install: a later model build with kernel_impl=reference turned every kernel off
            # for the whole process ("the last model built wins");
            why += (
                " (the process-global kernel_impl is 'reference': a later model build with kernel_impl=reference switched every"
                " kernel off for this process; reload with kernel_impl='auto' or build the reference model in its own process)"
            )
    skipped.append(f"attention native: {why}")
    return AttnImpl(precision, False), skipped
