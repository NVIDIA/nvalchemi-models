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

"""``layer_fwd`` / ``layer_bwd`` and :class:`LayerBundle` (contracts: design doc 1.3 / 1.4).

One decoder layer as a hand-wired stage DAG (design 2b / 2c) over :mod:`..gemm` instances (S1 = attention_qkv, S3a = attention_output, gate_up = mlp_gate_up,
down = mlp_down, and their backward attention_qkv_backward - mlp_down_backward), the per-phase chain as v1:

    forward S1 qkv_norm GEMM [P2: previous layer's residual + input norm] -> [dead-head scatter] -> reach attention
              -> S3a o_dv GEMM -> gate_up GEMM [P2: residual + 2 norms] (+ SwiGLU) -> down GEMM
              (the last layer / a standalone layer: + the final rows stage ``x_out`` / ``xn_next``)
    backward down' [P3: rows2'] -> gate_up' -> o_dv' [P3: rows1'] -> attention' -> qkv_norm' (+ geometry accumulation branch)

Both precision classes read ONE resident bf16 weight pack (``_weights``, :func:`.layer_packs`). ``default``: bf16 activations, bf16
reach attention; ``high_precision``: fp32 activations, three_term linears, six_term reach attention (six terms; three is reserved and refused).
Every GEMM stage is a :func:`..gemm.plan` of its instance and the attention an implementation row (``_attention``), chosen
at plan time from the model, the rows and the arch; a stage with no native row runs its torch reference WITH a reason in the plan
(``require_native`` refuses instead). The residual + norm row phases are the FUSED P2 / P3 prologues of the instances, the ONLY path
(``gc.plan(..., prologue="fused")``): mlp_gate_up forms ``x1`` and its norms, the NEXT layer's attention_qkv forms ``x`` (+ the input norm) from
the layer boundary ``(x1, y_mlp)`` (:class:`.contracts.LayerPending`, no ``xn`` crosses), and the backward folds P3 into mlp_down_backward / attention_output_backward.
The shared row kernels (``rows_shared``) remains only for the final residual of the last layer / a standalone layer / the recompute
``x_out``.

All workspace comes from ONE :class:`~.arena.Arena` sized by the plans (no allocation inside the native stages; the torch
reference stages allocate temporaries). Saved state of a grad step: ``save = full`` keeps one set per layer in the arena
(``x1, y_attn, y_mlp, qkv, qk, o32, lse, gu`` + a reference to the layer's ``x_out``), ``recompute`` keeps only the layer input
``x`` per layer and re-runs the layer forward into scratch inside ``layer_bwd``, ``auto`` picks ``full`` while the sets fit
the workspace budget. P >= 1, raw sample ids with -1 padding, empty packs: the kernels take them, there is no host-side
fact to give. The dense-heads-dead fact of crystals (host-known from the datasets) is a plan option ``dense_dead``.

Geometry: the contract dict of ``contracts.GEOM_BASE_KEYS`` plus ``pos (P, N, 3)`` and ``sid (P, N)`` (the attention reads
both), normalised ONCE per step by :func:`normalize_layer_geom` (dtypes, the head mask times the atom mask, the row mask).

Imports only stdlib, torch and ``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.attention.stage import (
    AttnImpl,
    AttnOperands,
    select_attention,
)
from nvalchemi_models.models.chi._backends.cute.gemm.spec import CD, NB
from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as _SC
from nvalchemi_models.models.chi._backends.cute.layers.weights import (
    LAYER_KEYS,
    LayerConsts,
    LayerWeights,
    layer_packs,
    layer_state_dict,
    layer_weight_pack,
    layer_weights_from_state_dict,
    prepare_layer_weights,
)
from nvalchemi_models.models.chi._backends.cute.planning.arena import Arena, ArenaLayout
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    GEOM_BASE_KEYS,
    Bundle,
    BundleUnsupported,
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
    StagePlan,
    partial_ops_reason,
    route_plan,
)
from nvalchemi_models.models.chi._backends.cute.planning.dag import Dag, Node
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    Arch,
    Internal,
    device_arch,
)

__all__ = [
    "LAYER_GEOM_KEYS",
    "LAYER_KEYS",
    "LayerBundle",
    "LayerConsts",
    "LayerPlan",
    "LayerSession",
    "LayerWeights",
    "layer_bwd_plan",
    "layer_fwd_plan",
    "layer_s1",
    "layer_state_dict",
    "layer_weight_pack",
    "layer_weights_from_state_dict",
    "normalize_layer_geom",
    "prepare_layer_weights",
]

LAYER_GEOM_KEYS = GEOM_BASE_KEYS + ("pos", "sid")
_BF16, _F32 = torch.bfloat16, torch.float32


# ====================================================================================================== geometry
def normalize_layer_geom(
    geom: Mapping[str, Tensor], spec: ModelSpec, *, packs: int, slots: int
) -> dict[str, Tensor]:
    """The layer geometry in the kernels' dtypes, ONCE per step (outside the layer loop).

    In: ``nbr_disp (P,N,C,3)`` / ``nbr_dist (P,N,C)`` fp32, ``nbr_col (P,N,C)`` int, ``amask (P,N)`` bool / int,
    ``head_mask (P,N,H)`` (per-atom head-group mask), ``tile_rowptr`` / ``tile_cols`` int, ``pos (P,N,3)``, ``sid (P,N)``.
    Out: the same keys in kernel dtypes plus ``hm`` = ``head_mask * amask`` (the kernels' invariant: zero on padding rows)
    and ``row_mask (M,)`` int32. Already-normalised inputs pass through without copies except ``hm``."""
    compact = (
        "nbr_dist" not in geom and "_lists" in geom
    )  # a compact geometry (no stored lists, the removed row-chunked step's): the lists were rebuilt per row span
    missing = [
        k
        for k in LAYER_GEOM_KEYS
        if k not in geom and not (compact and k in ("nbr_disp", "nbr_dist"))
    ]
    if missing:
        raise KeyError(f"layer geometry is missing {missing}")
    c = int(geom["_lists"].width) if compact else geom["nbr_dist"].shape[-1]
    if c != slots:
        raise ValueError(f"list capacity {c} != the plan's slots {slots}")
    p, n = geom["amask"].shape
    if p != packs:
        raise ValueError(f"packs {p} != the plan's {packs}")

    def cvt(t: Tensor, dtype: torch.dtype) -> Tensor:
        t = t.detach()
        return t if (t.dtype == dtype and t.is_contiguous()) else t.to(dtype).contiguous()

    hm_in = geom["head_mask"].detach()
    if tuple(hm_in.shape) != (p, n, spec.heads):
        raise ValueError(
            f"head_mask {tuple(hm_in.shape)}, the layer takes the per-atom mask (P, N, H) = {(p, n, spec.heads)}"
        )
    if (
        "amask32" in geom and "hm_masked" in geom
    ):  # a caller's per-structure precomputed masks (CapturedTableStep): no cast / product per call
        amask, hm = geom["amask32"], geom["hm_masked"]
    else:
        amask = cvt(geom["amask"], torch.int32)
        hm = (hm_in.to(_F32) * amask.to(_F32).unsqueeze(-1)).contiguous()
    lists = (
        {"_lists": geom["_lists"]}
        if compact
        else {"nbr_disp": cvt(geom["nbr_disp"], _F32), "nbr_dist": cvt(geom["nbr_dist"], _F32)}
    )
    out = {
        **lists,
        "nbr_col": cvt(geom["nbr_col"], torch.int32),
        "amask": amask,
        "tile_rowptr": cvt(geom["tile_rowptr"], torch.int32),
        "tile_cols": cvt(geom["tile_cols"], torch.int32),
        "pos": cvt(geom["pos"], _F32),
        "sid": cvt(geom["sid"], torch.int32),
        "hm": hm,
        "row_mask": amask.reshape(-1),
    }
    out["head_mask"] = out["hm"]
    if (
        "col_amask" in geom
    ):  # graph parallelism: the attention's column-side atom mask (``amask`` is the owned rows')
        out["col_amask"] = cvt(geom["col_amask"], torch.int32)
    if (
        "att_nbr_col" in geom
    ):  # a rectangular geometry's attention-side layout (key columns in increasing global order; the removed multi-rank step built it)
        for key, dt in (("att_nbr_col", torch.int32), ("att_pos", _F32), ("att_sid", torch.int32), ("att_col_amask", torch.int32),
                        ("att_tile_rowptr", torch.int32), ("att_tile_cols", torch.int32)):  # fmt: skip
            out[key] = cvt(geom[key], dt)
        out["att_row0"] = int(geom["att_row0"])
    return out


# ========================================================================================================= plan
@dataclass(frozen=True)
class LayerPlan(Plan):
    """A :class:`Plan` of ``layer_fwd`` / ``layer_bwd`` with the layer-specific facts and the resolved implementations.

    ``workspace`` is the arena request of THIS plan (names are disjoint across the fwd / bwd plans of a session except the
    shared forward scratch, which the bwd plan reuses by name). ``impls`` records ``stage -> implementation row name``."""

    direction: str = "fwd"
    eps: float = 1e-6
    dense_dead: bool = False
    first_pdl: bool = False
    resolved_save: SaveMode = SaveMode.FULL
    set_bytes: int = 0  # one saved set (full: with qk / gu)
    full_layers: int = 0  # resolved_save == recompute: the LAST ``full_layers`` layers keep a full saved set (hybrid policy)
    impls: Mapping[str, str] = field(default_factory=dict)
    runtime: Any = field(
        default=None, compare=False, repr=False
    )  # resolved implementation objects (host only)
    # graph parallelism: key columns of the (single) pack when they differ from the owned rows (rows = owned rows ``NR``,
    # ``cols`` = ``N`` columns of k / v / gk, supplied by the runtime's ``exchange``); 0 = square (the columns are the rows)
    cols: int = 0
    # cols != rows, the backward ALWAYS run with a ``ColumnBwd`` (the row-chunked gradient step): no reverse-exchange block buffers
    # (``g_blk`` (cols, WK + 3) fp32 + the owner-row ``l_blk`` / ``dkr`` / ``dvr`` / ``dgkr``: 5.7 GiB at 2M rows / rank on the droplet)
    column_bwd: bool = False
    # deferred split-K reduces (bwd): producer instance (mlp_gate_up_backward / attention_qkv_backward) -> (ns, sliced, T, cols) of the fp32 workspace it leaves for
    # its consumer's P3 rows (attention_output_backward / the next layer's mlp_down_backward) instead of launching the reduce (``_defer_specs``)
    defer: Mapping[str, tuple] = field(default_factory=dict, compare=False)

    @property
    def dims(self) -> SimpleNamespace:
        return _dims(self)

    def full_for(self, layer: int) -> bool:
        """Whether ``layer`` keeps a full saved set (``save=full``, or one of the last ``full_layers`` of a hybrid plan)."""
        if self.resolved_save is SaveMode.FULL:
            return True
        return int(layer) >= self.spec.layers - int(self.full_layers)


def _dims(plan: Plan) -> SimpleNamespace:
    s = plan.spec
    m, p = plan.max_rows, plan.max_packs
    hl = s.group_heads[0]
    dead = bool(getattr(plan, "dense_dead", False))
    is_high_precision = plan.precision is PrecisionClass.HIGH_PRECISION
    nc = int(getattr(plan, "cols", 0) or 0) or m // p
    if nc != m // p and p != 1:
        raise BundleUnsupported(
            "key columns different from the owned rows need packs == 1", "layout"
        )
    return SimpleNamespace(
        NC=nc, WK=2 * s.heads * s.head_dim + hl * NB, M=m, P=p, N=m // p, D=s.hidden, I=s.mlp_dim, H=s.heads, DH=s.head_dim, HL=hl, GW=hl * NB,
        W=3 * s.heads * s.head_dim + 2 * hl * NB, Wl=3 * hl * s.head_dim + 2 * hl * NB, C=int(plan.slots),
        column_bwd=bool(getattr(plan, "column_bwd", False)), hq=hl if dead else s.heads, dead=dead, is_high_precision=is_high_precision, a=4 if is_high_precision else 2, A=_F32 if is_high_precision else _BF16, L=s.layers,
    )  # fmt: skip


def _nb(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    return math.prod(shape) * torch.empty((), dtype=dtype).element_size()


def _set_requests(prefix: str, d: SimpleNamespace, *, qk_gu: bool) -> dict[str, int]:
    r = {
        f"{prefix}.qkv": _nb((d.M, d.W), d.A),
        f"{prefix}.o32": _nb((d.P, d.N, d.H, d.DH), _F32),
        f"{prefix}.lse": _nb((d.P, d.H, d.N), _F32),
        f"{prefix}.x1": _nb((d.M, d.D), _F32),
        f"{prefix}.y_attn": _nb((d.M, d.D), _F32),
        f"{prefix}.y_mlp": _nb((d.M, d.D), _F32),
    }
    if qk_gu:
        r[f"{prefix}.qk"] = _nb((d.M, 2 * d.hq * d.DH), _F32)
        r[f"{prefix}.gu"] = _nb((d.M, 2 * d.I), d.A)
        if (
            d.NC != d.N
        ):  # graph parallelism: the backward reads the exchanged key side of every column
            # (the recompute set's key side IS the forward's ``f.kvg`` slice, :data:`_KVG_ALIAS`: the same request merges into one slice)
            r[_KVG_ALIAS.get(prefix, f"{prefix}.kvg")] = _nb((d.NC, d.WK), d.A)
    return r


# saved sets whose key side IS the forward scratch's ``f.kvg`` slice: the backward's recompute stages the layer's keys into it after the forward
# (and every recompute of a later layer) is done with it -- never both live -- so one (NC, WK) buffer instead of two (5.6 GiB at 2M rows / rank, G1)
_KVG_ALIAS = {"rcs": "f.kvg"}


def _scratch_requests(plan: Plan, d: SimpleNamespace) -> dict[str, int]:
    r = {
        **(
            {} if d.is_high_precision else {"f.o": _nb((d.M, d.H * d.DH), _BF16)}
        ),  # the high_precision reach forward has no bf16 ``o`` (it reads o32 only)
        "f.dmom": _nb((d.M, d.HL * CD), _F32),
        "f.h": _nb((d.M, d.I), d.A),
        "f.gen": 256,
    }
    if d.NC != d.N:  # graph parallelism: the exchanged key side [k | v | gk] of every column
        r["f.kvg"] = _nb((d.NC, d.WK), d.A)
    rt = getattr(plan, "runtime", None)
    if rt is None:
        if d.dead:  # before the instances resolve: the worst case (the live-layout scratch of a scatter-less attention_qkv)
            r["f.ws.attention_qkv"] = _nb((d.M, d.Wl), d.A)
    else:
        r.update({f"f.ws.{k}": gp.ws_bytes for k, gp in rt.plans.items() if gp.ws_bytes})
    return r


def _attn_bwd_layout(d: SimpleNamespace) -> list[tuple[str, torch.dtype, tuple[int, ...]]]:
    ab = _F32 if d.is_high_precision else _BF16
    nc = d.NC  # the key-side gradients (dk / dv / dgk) and the dense heads' dpos are COLUMN-sized (graph parallelism: owned rows + halo)
    # P > 1 with cols == rows: dq / dk / dv live in the head-major (H, M, DH) buffers ``b.{dq,dk,dv}h`` and the kernel writes them
    # through the permuted (P, H, N, DH) views (no head-major copy); otherwise they are carved here
    qkv_out = (
        []
        if (d.P > 1 and nc == d.N)
        else [
            ("dq", ab, (d.P, d.H, d.N, d.DH)),
            ("dk", ab, (d.P, d.H, nc, d.DH)),
            ("dv", ab, (d.P, d.H, nc, d.DH)),
        ]
    )
    r = [
        *qkv_out,
        ("dgq", _F32, (d.P, d.N, d.HL, NB)),
        ("dgk", _F32, (d.P, nc, d.HL, NB)),
        ("dparams", _F32, (d.P, 2, 3)),
        ("d_nbr_disp", _F32, (d.P, d.N, d.C, 3)),
        ("dpos", _F32, (d.P, nc, 3)),
    ]
    if (
        nc != d.N and not d.column_bwd
    ):  # reverse exchange: the column block [dk | dv | dgk | dpos], its owner-row sum, and the row-sized gradients attention_qkv_backward reads
        r += [
            ("g_blk", _F32, (nc, d.WK + 3)),
            ("l_blk", _F32, (d.N, d.WK + 3)),
            ("dkr", ab, (d.P, d.H, d.N, d.DH)),
            ("dvr", ab, (d.P, d.H, d.N, d.DH)),
            ("dgkr", _F32, (d.P, d.N, d.HL, NB)),
        ]
    return r


def _carve_bytes(layout) -> tuple[list[int], int]:
    offs, off = [], 0
    for _, dt, shape in layout:
        off = (off + 255) // 256 * 256
        offs.append(off)
        off += _nb(shape, dt)
    return offs, off


# test / A/B hook only (the control arms): a False entry plans that split-K backward row with its own reduce launch
_MERGE = {"mlp_gate_up_backward": True, "attention_qkv_backward": True}
_DEFER_WS = {"mlp_gate_up_backward": "b.dxn2_ws", "attention_qkv_backward": "b.dxn_ws"}


def _defer_specs(plan: LayerPlan) -> dict[str, tuple]:
    """Which backward split-K reduces the consumers absorb: mlp_gate_up_backward -> attention_output_backward (``dxn2``) and attention_qkv_backward -> the next layer's mlp_down_backward (``dxn``), each only
    when the producer row reports a deferrable route (``defer_spec``) and the consumer's fused P3 rows take a ``DeferredDn``.
    Square plans only (graph parallelism keeps the reduces). The summation order is the reduce's, so ``dn`` is bitwise unchanged."""
    rt = getattr(plan, "runtime", None)
    if rt is None or plan.direction != "bwd" or plan.cols or not any(_MERGE.values()):
        return {}
    gp = rt.plans
    out = {}
    for prod, cons in (
        ("mlp_gate_up_backward", "attention_output_backward"),
        ("attention_qkv_backward", "mlp_down_backward"),
    ):
        p, c = gp.get(prod), gp.get(cons)
        if (
            p is None
            or c is None
            or not hasattr(p.runner, "defer_spec")
            or not hasattr(c.runner, "takes_deferred_dn")
        ):
            continue
        if (
            not _MERGE.get(prod, True)
            or c.prologue != "fused"
            or not c.runner.takes_deferred_dn(c.spec)
        ):  # a split pre-pass reads ``dn`` as a tensor
            continue
        sp = p.runner.defer_spec(p, pdl=True)
        if sp is not None:
            out[prod] = tuple(sp)
    return out


def _bwd_requests(plan: Plan, d: SimpleNamespace, resolved: SaveMode) -> dict[str, int]:
    r = {
        "b.dx1": _nb((d.M, d.D), _F32),
        "b.dxn2": _nb((d.M, d.D), _F32),
        "b.dh": _nb((d.M, d.I), d.A),
        "b.go": _nb((d.M, d.H * d.DH), d.A),
        "b.ddmom": _nb((d.M, d.HL * CD), _F32),
        "b.attn": _carve_bytes(_attn_bwd_layout(d))[1],
    }
    if d.P > 1:  # head-major (H, M, DH) copies for the GEMM backward (a view for P = 1)
        # ONE storage [dq; dk; dv] (3, H, M, DH): the consecutive head-major blocks the Hopper / Ampere GEMM backward entries read as one cotangent tensor
        r["b.dqkvh"] = _nb((3, d.H, d.M, d.DH), _F32 if d.is_high_precision else _BF16)
    rt = getattr(plan, "runtime", None)
    if (
        rt is not None
    ):  # the composed prologues' normed A (a row without the fused entry), the scatter scratch
        r.update({f"b.ws.{k}": gp.ws_bytes for k, gp in rt.plans.items() if gp.ws_bytes})
    for prod, (ns, _, t, cols) in getattr(
        plan, "defer", {}
    ).items():  # the deferred split-K partials (one buffer each)
        r[_DEFER_WS[prod]] = _nb((ns, t, cols), _F32)
    if resolved is SaveMode.RECOMPUTE:
        r["rc.x_out"] = _nb((d.M, d.D), _F32)
        r["rc.xn_next"] = _nb((d.M, d.D), _F32)
        r.update(_set_requests("rcs", d, qk_gu=True))
    return r


def _default_budget(device: torch.device | None) -> int:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        return int(0.5 * torch.cuda.get_device_properties(device).total_memory)
    return 8 << 30


def _arch_of(arch: Arch | str | None) -> Arch | None:
    return device_arch() if isinstance(arch, str) and arch == "auto" else arch  # type: ignore[return-value]


@dataclass
class _Runtime:
    """Host-resolved implementation objects of one plan (never part of a graph)."""

    attn: AttnImpl
    plans: dict  # instance key ("attention_qkv", "attention_qkv_first_layer", "attention_output", ...) -> gemm.GemmPlan
    scatter: bool
    strided_o: bool  # the o_dv instance takes row-strided activations (the live-head slice)
    rows_impl: Any = (
        None  # the rows kernel of the stages the fused prologues do not absorb (final residual)
    )
    rows: Any = None
    # a row chunk's backward as a VIRTUAL graph-parallel rank (``ColumnBwd``, bwd plans with cols != rows): set per chunk by the caller
    col_bwd: Any = None


@dataclass
class ColumnBwd:
    """The column side of ONE row chunk's layer backward when the chunk is a virtual rank of its own (the row-chunked gradient step, removed with the
    multi-rank step): instead of reverse-exchanging the column block ``[dk | dv | dgk | dpos]`` to row owners and running attention_qkv_backward over the rows,
    attention_qkv_backward (head-norm backward + the transposed qkv GEMM) runs over the chunk's COLUMN WINDOW in pieces of ``M`` rows, and the cotangent of every
    window column's normalised input comes out through ``sink`` (attention_qkv_backward is linear in its cotangents, so the chunks' column contributions add up to the
    rank-level result; the caller scatter-adds them into its rank buffer and reverse-exchanges that once per layer). The chunk's rows are the window
    columns ``[row0, row0 + M)``: their dq / dgq join the piece that starts at ``row0``; the other pieces carry zero dq / dgq. The layer's
    ``outs.dxn`` is NOT written (its rows arrive through the rank buffer); ``outs.dx`` (the residual cotangent) is, as usual. The geometry
    accumulators get the row-local list cotangent only; the column-sized ``dpos`` goes to ``dpos_sink``.

    ``qk (ncols, hq DH)`` fp32: the pre-norm k of every window column (the k half of the S1 ``qk`` output; the pieces other than the chunk's
    own carry dq = dgq = 0, so the head-norm backward never needs their q); ``col_mask (ncols,)`` int32:
    live window columns (dead pad / slack columns 0); ``sink(c0, n, dxn)``: ``dxn (n, D)`` fp32 of window columns ``[c0, c0 + n)`` (a view of
    scratch, consumed before the next piece); ``dpos_sink(dpos (n, 3), c0)``: the window columns ``[c0, c0 + n)``. ``lo`` / ``hi``: the live range of the window; the pieces and the dpos hand-off stop at it
    (every column outside is dead: its ``sink`` / ``dpos_sink`` contribution is exactly zero). Scratch: :func:`column_bwd_scratch`."""

    row0: int
    ncols: int
    qk: Tensor
    col_mask: Tensor
    sink: Any
    dpos_sink: Any
    scratch: SimpleNamespace
    lo: int | None = (
        None  # the live range [lo, hi) of the window (a chunk's columns outside it are slack against the shared caps: dead, zero cotangent)
    )
    hi: int | None = None


def column_bwd_scratch(plan: LayerPlan, device) -> SimpleNamespace:
    """Piece buffers of :class:`ColumnBwd` (``M`` rows each, allocated once per session)."""
    d = plan.dims
    ab = _F32 if d.is_high_precision else _BF16
    z = functools.partial(torch.zeros, device=device)
    return SimpleNamespace(
        dq0=z((d.H, d.M, d.DH), dtype=ab), dgq0=z((d.M, d.HL * NB), dtype=_F32), dk=z((d.H, d.M, d.DH), dtype=ab),
        dv=z((d.H, d.M, d.DH), dtype=ab), dgk=z((d.M, d.HL * NB), dtype=_F32), qk=z((d.M, 2 * d.hq * d.DH), dtype=_F32),
        mask=z((d.M,), dtype=torch.int32), dxn=z((d.M, d.D), dtype=_F32),
    )  # fmt: skip


def column_pieces(row0: int, ncols: int, m: int) -> list[int]:
    """The piece starts of a :class:`ColumnBwd` window: every multiple of ``m`` away from ``row0`` whose piece meets ``[0, ncols)``."""
    lo = -(-int(row0) // m)
    return [int(row0) - j * m for j in range(lo, 0, -1)] + list(range(int(row0), int(ncols), m))


def _instances(plan: Plan, direction: str) -> dict[str, gc.GemmSpec]:
    """The :mod:`..gemm` instances of one direction at the plan's dimensions. The layer's inter-layer data flow carries
    ``xn``: P2 / P3 are the split pre-pass, E5 stats are not requested (the split consumer recomputes them)."""
    s, prec = (
        plan.spec,
        gc.Precision.BF16 if plan.precision is PrecisionClass.DEFAULT else gc.Precision.THREE_TERM,
    )
    hl = s.group_heads[0]
    dead = bool(getattr(plan, "dense_dead", False))
    hq = hl if dead else s.heads
    d, i, h, dh = s.hidden, s.mlp_dim, s.heads, s.head_dim
    eps = float(getattr(plan, "eps", 1e-6))
    if direction == "fwd":
        save = bool(plan.want_saved)
        return {
            "attention_qkv": gc.instances.attention_qkv(
                prec, d, h, hl, hq, scatter=dead, want_save=save, eps=eps, dh=dh
            ),
            "attention_qkv_first_layer": gc.instances.attention_qkv(
                prec, d, h, hl, hq, scatter=dead, branch=False, want_save=save, eps=eps, dh=dh
            ),
            "attention_output": gc.instances.attention_output(
                prec, d, h, hl, hq, stats=False, dh=dh
            ),
            "mlp_gate_up": gc.instances.mlp_gate_up(prec, d, i, want_save=save, eps=eps),
            "mlp_down": gc.instances.mlp_down(prec, d, i, stats=False),
        }
    return {
        "first_layer_input_norm_backward": gc.instances.embedding_node_linear_backward(
            d, stats=False, branch=False, act_pre=False
        ),
        "attention_qkv_backward": gc.instances.attention_qkv_backward(
            prec, d, h, hl, hq, stats=False, eps=eps, dh=dh
        ),
        "attention_output_backward": gc.instances.attention_output_backward(
            prec, d, h, hl, hq, eps=eps, dh=dh
        ),
        "mlp_gate_up_backward": gc.instances.mlp_gate_up_backward(prec, d, i, stats=False),
        "mlp_down_backward": gc.instances.mlp_down_backward(prec, d, i, eps=eps),
    }


def _resolve(
    plan: Plan, direction: str, arch: Arch | None, native: bool, only: Mapping[str, str] | None
) -> tuple[_Runtime, list[StagePlan], dict[str, str], list[str]]:
    spec, prec, rows = plan.spec, plan.precision, plan.max_rows
    notes: list[str] = []
    # the model's shape-table scope (contracts.SUPPORTED_HEADS, D % 128): route_plan routed every stage of such a model to the reference, and the
    # stages below replace route_plan's, so the GEMM / rows choice honours it here (the attention: select_attention)
    shape_why = spec.shape_table_reason()
    shape_note = None if shape_why is None else f"outside the kernel shape table: {shape_why}"
    if shape_note is not None:
        notes.append(shape_note)
    gnative = native and shape_note is None
    plans: dict[str, gc.GemmPlan] = {}
    phase = {"attention_qkv": "qkv_norm", "attention_qkv_first_layer": "qkv_norm", "attention_output": "o_dv", "mlp_gate_up": "gate_up", "mlp_down": "down",
             "first_layer_input_norm_backward": "qkv_norm", "attention_qkv_backward": "qkv_norm", "attention_output_backward": "o_dv", "mlp_gate_up_backward": "gate_up", "mlp_down_backward": "down"}  # fmt: skip
    for key, inst in _instances(plan, direction).items():
        plans[key] = gc.plan(
            inst, rows, None, plan_device(arch), arch=arch, native=gnative, only=(only or {}).get(phase[key]), model=spec,
            prologue="split" if key == "first_layer_input_norm_backward" else "fused",  # first_layer_input_norm_backward: the embedding side's norm0_bwd, an x6-class split stage
        )  # fmt: skip
        notes += [f"gemm {key}: {n}" for n in plans[key].notes[1:] if n.startswith("skipped")]
    attn, askipped = select_attention(spec, prec, arch, rows, int(plan.slots), native=native)
    notes += askipped
    rows_impl, rows_run = gc.rows_for(spec.hidden, arch, gnative)
    f4 = plans.get("attention_qkv")
    scatter = bool(
        direction == "fwd"
        and getattr(plan, "dense_dead", False)
        and f4 is not None
        and f4.scatter_native
    )
    rt = _Runtime(
        attn, plans, scatter, bool(plans["attention_output" if direction == "fwd" else "attention_output_backward"].strided_a), rows_impl, rows_run,
    )  # fmt: skip
    pre = {
        "fwd": ("attention_qkv", "attention_output", "mlp_gate_up", "mlp_down"),
        "bwd": (
            "attention_qkv_backward",
            "attention_output_backward",
            "mlp_gate_up_backward",
            "mlp_down_backward",
        ),
    }[direction]
    impls = {f"{phase[k]}.{direction}": plans[k].name for k in pre}
    impls["attention"] = attn.name
    impls["rows"] = rows_impl.name
    for k in pre:
        if plans[k].prologue != "fused":
            raise RuntimeError(
                f"{k}: the layer runs the fused prologue only (planned {plans[k].prologue})"
            )
    notes += [
        f"hooks {k}: {n}" for k in pre for n in plans[k].notes if "SPLIT" in n or "fused" in n
    ]
    gemm_native = all(plans[k].native for k in pre)
    g = Internal.GEMM_CORE
    stages = []
    for s in plan.stages:
        if s.internal is Internal.GEMM_CORE:
            bad = next((n for n in notes if n.startswith("gemm")), None)
            stages.append(
                StagePlan(
                    g,
                    "native" if gemm_native else "reference",
                    None if gemm_native else (shape_note or bad or "torch reference rows"),
                )
            )
        elif s.internal.value.startswith("attn_"):
            stages.append(
                StagePlan(
                    s.internal,
                    "native" if attn.native else "reference",
                    None if attn.native else (askipped[0] if askipped else "reference"),
                )
            )
        elif s.internal is Internal.ROWS:
            rn = rows_impl.native
            partial = partial_ops_reason(s.internal, arch) if rn else None
            stages.append(
                StagePlan(
                    s.internal,
                    "reference" if not rn else ("native-partial" if partial else "native"),
                    partial if rn else (shape_note or "torch row phases"),
                )
            )
        else:
            stages.append(s)
    return rt, stages, impls, notes


def plan_device(arch: Arch | None):
    """The device handle for ``gemm.plan``: the arch is passed explicitly, so only ``None`` / a CUDA device matter."""
    return torch.device("cuda") if arch is not None and torch.cuda.is_available() else None


def _check_layer_spec(spec: ModelSpec) -> None:
    if spec.num_groups != 2:
        raise BundleUnsupported(
            f"the layer bundle needs two head groups (list + dense), got {spec.num_groups}",
            "groups",
        )
    d = spec.group_heads[0] * NB
    w = 3 * spec.heads * spec.head_dim + 2 * d
    if w % 8 or (spec.heads * spec.head_dim) % 8 or d % 8:
        raise BundleUnsupported(
            "the packed qkv row's blocks must be multiples of 8 elements (16 bytes)", "layout"
        )
    if spec.mlp_dim % 128:
        raise BundleUnsupported(
            f"mlp_dim={spec.mlp_dim} is not a multiple of 128 (the gate / up interleave)", "mlp_dim"
        )


@dataclass(frozen=True)
class SaveNeeds:
    """The saved state + workspace bytes of one gradient layer plan under each save mode, and the workspace budget they are compared with.
    ``recompute`` includes the hybrid's ``full_layers`` sets. A graph-parallel step all-reduces these (MAX) so every rank resolves the same mode."""

    full: int
    recompute: int
    budget: int
    set_bytes: int


def resolve_save(save: SaveMode | str, needs: SaveNeeds) -> SaveMode:
    """THE save-mode rule of a gradient layer plan (one rule for every caller: the layer planner, ``PeriodicDenseStep`` and the graph-parallel step's
    rank-agreed resolution): ``auto`` = ``full`` where its saved state fits the budget, else ``recompute``; an explicit mode is kept. Raises
    :class:`MemoryBudgetExceeded` when the resolved mode does not fit."""
    save = SaveMode(save)
    resolved = (
        save
        if save is not SaveMode.AUTO
        else (SaveMode.FULL if needs.full <= needs.budget else SaveMode.RECOMPUTE)
    )
    need = needs.full if resolved is SaveMode.FULL else needs.recompute
    if need > needs.budget:
        raise MemoryBudgetExceeded(
            f"save={resolved.value}: {need / 2**30:.2f} GiB of saved state + workspace exceed the budget {needs.budget / 2**30:.2f} GiB"
        )
    return resolved


def _base_plan(
    direction: str, spec: ModelSpec, precision: PrecisionClass, arch, *, rows: int, packs: int, samples: int, slots: int,
    want_saved: bool, save, dense_dead: bool, first_pdl: bool, eps: float, cols: int, column_bwd: bool, **options: Any,
):  # fmt: skip
    """The routed plan and its dims before the save policy and the implementation resolve (host-only, no allocation)."""
    bundle = Bundle.LAYER_FWD if direction == "fwd" else Bundle.LAYER_BWD
    base = route_plan(
        bundle, spec, precision, arch, rows=rows, packs=packs, samples=samples, slots=slots, want_saved=want_saved,
        save=save, **options,
    )  # fmt: skip
    _check_layer_spec(spec)
    plan = LayerPlan(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(Plan)}, direction=direction
    )
    plan = _with(
        plan,
        dense_dead=bool(dense_dead),
        first_pdl=bool(first_pdl),
        eps=float(eps),
        cols=int(cols),
        column_bwd=bool(column_bwd),
    )
    return plan, _dims(plan)


def _save_needs(plan, d, full_layers: int, workspace_budget_mb, device) -> SaveNeeds:
    """The sets of ``full`` vs the layer inputs of ``recompute`` (plus the hybrid's last ``full_layers`` full sets) against the budget."""
    set_b = sum(_set_requests("s", d, qk_gu=True).values())
    scratch = sum(_scratch_requests(plan, d).values())
    bwd_scratch = sum(_bwd_requests(plan, d, SaveMode.FULL).values())
    dev = torch.device(device) if device is not None else None
    budget = (
        int(workspace_budget_mb) << 20 if workspace_budget_mb is not None else _default_budget(dev)
    )
    full_total = d.L * set_b + scratch + bwd_scratch
    rc_total = (
        d.L * _nb((d.M, d.D), _F32) + scratch + bwd_scratch + set_b + 3 * _nb((d.M, d.D), _F32)
    )
    k = int(full_layers)
    if 0 < k <= d.L:  # hybrid: the last k layers keep a full set instead of the layer input
        rc_total += k * (set_b - _nb((d.M, d.D), _F32))
    return SaveNeeds(
        full=int(full_total), recompute=int(rc_total), budget=int(budget), set_bytes=int(set_b)
    )


def layer_save_needs(
    spec: ModelSpec, precision: PrecisionClass | str, arch: Arch | str | None, *, rows: int, packs: int = 1, samples: int = 1, slots: int,
    dense_dead: bool = False, first_pdl: bool = False, eps: float = 1e-6, workspace_budget_mb: int | None = None, device=None,
    full_layers: int = 0, cols: int = 0, column_bwd: bool = False, native: bool = True, impl_override=None, **options: Any,
) -> SaveNeeds:  # fmt: skip
    """:class:`SaveNeeds` of the gradient layer plan :func:`layer_fwd_plan` would build with these arguments (host-only: no implementation
    resolve, no allocation). ``native`` / ``impl_override`` are accepted for call symmetry and do not change the sizes."""
    precision = PrecisionClass(precision)
    plan, d = _base_plan(
        "fwd", spec, precision, _arch_of(arch), rows=rows, packs=packs, samples=samples, slots=slots, want_saved=True,
        save=SaveMode.AUTO, dense_dead=dense_dead, first_pdl=first_pdl, eps=eps, cols=cols, column_bwd=column_bwd, **options,
    )  # fmt: skip
    return _save_needs(plan, d, full_layers, workspace_budget_mb, device)


def _plan(
    direction: str,
    spec: ModelSpec,
    precision: PrecisionClass | str,
    arch: Arch | str | None,
    *,
    rows: int,
    packs: int,
    samples: int,
    slots: int,
    want_saved: bool = False,
    save: SaveMode | str = SaveMode.AUTO,
    dense_dead: bool = False,
    first_pdl: bool = False,
    eps: float = 1e-6,
    native: bool = True,
    workspace_budget_mb: int | None = None,
    device: torch.device | str | None = None,
    impl_override: Mapping[str, str] | None = None,
    full_layers: int = 0,
    cols: int = 0,
    column_bwd: bool = False,
    **options: Any,
) -> LayerPlan:
    precision = PrecisionClass(precision)
    arch = _arch_of(arch)
    plan, d = _base_plan(
        direction, spec, precision, arch, rows=rows, packs=packs, samples=samples, slots=slots, want_saved=want_saved,
        save=save, dense_dead=dense_dead, first_pdl=first_pdl, eps=eps, cols=cols, column_bwd=column_bwd, **options,
    )  # fmt: skip
    gradient = want_saved or direction == "bwd"
    needs = _save_needs(plan, d, full_layers, workspace_budget_mb, device)
    resolved = SaveMode(save) if SaveMode(save) is not SaveMode.AUTO else SaveMode.FULL
    k_full = 0
    if gradient:
        resolved = resolve_save(save, needs)
        k_full = int(full_layers) if resolved is SaveMode.RECOMPUTE else 0
        if not 0 <= k_full <= d.L:
            raise ValueError(f"full_layers={full_layers} outside [0, {d.L}]")
    plan = _with(plan, resolved_save=resolved, set_bytes=needs.set_bytes, full_layers=k_full)
    rt, stages, impls, notes = _resolve(plan, direction, arch, native, impl_override)
    if options.get("require_native") and not all(s.impl == "native" for s in stages):
        bad = next(s for s in stages if s.impl != "native")
        raise BundleUnsupported(bad.reason or "no native kernel", "native")
    plan = _with(
        plan,
        runtime=rt,
        stages=tuple(stages),
        impls=impls,
        notes=tuple(plan.notes) + tuple(notes),
    )
    if direction == "bwd":
        dfr = _defer_specs(plan)
        if dfr:
            plan = _with(
                plan,
                defer=dfr,
                notes=tuple(plan.notes)
                + tuple(f"defer split-K reduce: {k} {v}" for k, v in dfr.items()),
            )
    d = _dims(plan)
    ws: dict[str, int] = {}
    if direction == "fwd":
        ws.update(_scratch_requests(plan, d))
        if want_saved and resolved is SaveMode.FULL:
            for layer in range(d.L):
                ws.update(_set_requests(f"s{layer}", d, qk_gu=True))
        elif want_saved:  # recompute: only the layer inputs (hybrid: a full set for each of the last ``full_layers``)
            for layer in range(d.L):
                if plan.full_for(layer):
                    ws.update(_set_requests(f"s{layer}", d, qk_gu=True))
                else:
                    ws[f"x{layer}"] = _nb((d.M, d.D), _F32)
            ws.update(_set_requests("s", d, qk_gu=False))
        else:
            ws.update(_set_requests("s", d, qk_gu=False))
    else:
        ws.update(_bwd_requests(plan, d, resolved))
    return _with(plan, workspace=ws)


def _with(plan: LayerPlan, **kw: Any) -> LayerPlan:
    return dataclasses.replace(plan, **kw)


def layer_fwd_plan(
    spec: ModelSpec,
    precision: PrecisionClass | str,
    arch: Arch | str | None,
    *,
    rows: int,
    packs: int = 1,
    samples: int = 1,
    slots: int,
    want_saved: bool = False,
    save: SaveMode | str = "auto",
    **options: Any,
) -> LayerPlan:
    """Plan ``layer_fwd`` (one decoder layer; ``layer_idx`` is a run-time argument).

    Args:
        spec: The model (two head groups, list + dense).
        precision: default or high_precision.
        arch: Compute capability ``(major, minor)``, ``None`` = no device (torch references), ``"auto"`` = the current device.
        rows: Padded atoms ``M = P * N`` of the bucket.
        packs: ``P``.
        samples: ``S_max`` output slots.
        slots: List slot capacity ``C`` (multiple of 32; 8192 at module scope, the release pipeline refuses above
            ``contracts.RELEASE_MAX_SLOTS`` = 1024).
        want_saved: Grad step: write the saved state.
        save: ``auto`` / ``full`` / ``recompute`` (resolved against the workspace budget).
        **options: ``dense_dead`` (the dense heads are off for every atom: crystals), ``first_pdl`` (launch S1 as a PDL
            dependent of the caller's previous kernel; default off: the first launch of a bundle is non-PDL),
            ``native`` (False: force the torch references), ``workspace_budget_mb``, ``device``, ``impl_override``
            (``{phase: row name}``, an A/B arm), and ``contracts.route_plan`` options (``attention_terms``,
            ``require_native``).

    Raises:
        BundleUnsupported: Out-of-contract request (rows, slots, attention terms, groups, ...).
        MemoryBudgetExceeded: The saved state does not fit the budget under the requested ``save`` mode.
    """
    return _plan("fwd", spec, precision, arch, rows=rows, packs=packs, samples=samples, slots=slots,
                 want_saved=want_saved, save=save, **options)  # fmt: skip


def layer_bwd_plan(
    spec: ModelSpec,
    precision: PrecisionClass | str,
    arch: Arch | str | None,
    *,
    rows: int,
    packs: int = 1,
    samples: int = 1,
    slots: int,
    save: SaveMode | str = "auto",
    **options: Any,
) -> LayerPlan:
    """Plan ``layer_bwd`` (exact reverse chain; no weight gradients). Same arguments as :func:`layer_fwd_plan`; ``save`` must
    resolve to the same mode as the forward's (a :class:`LayerBundle` session guarantees it)."""
    return _plan(
        "bwd",
        spec,
        precision,
        arch,
        rows=rows,
        packs=packs,
        samples=samples,
        slots=slots,
        save=save,
        **options,
    )


# ======================================================================================================= binding
def _carve(raw: Tensor, layout) -> dict[str, Tensor]:
    offs, _ = _carve_bytes(layout)
    out = {}
    for (name, dt, shape), off in zip(layout, offs, strict=True):
        n = _nb(shape, dt)
        out[name] = raw[off : off + n].view(dt).view(shape)
    return out


class _Bound:
    """Arena views of one plan (created once per (plan, arena); views only). It keeps NO reference to the plan: the plan caches it
    (``plan._bound``), and a back reference made a plan <-> views cycle that held the arena's storage until Python's cyclic GC."""

    def __init__(self, plan: LayerPlan, arena: Arena) -> None:
        self.arena = arena
        d = self.d = plan.dims
        t = arena.tensor
        self.sets: dict[Any, SimpleNamespace] = {}
        if plan.direction == "fwd":
            self.o = None if d.is_high_precision else t("f.o", _BF16, (d.P, d.N, d.H, d.DH))
            self.dmom = t("f.dmom", _F32, (d.P, d.N, d.HL, CD))
            self.h = t("f.h", d.A, (d.M, d.I))
            self.gen = t("f.gen", torch.int32, (1, 1))
            self.kvg = t("f.kvg", d.A, (d.NC, d.WK)) if d.NC != d.N else None
            self.ws = {
                k: t(f"f.ws.{k}", torch.uint8, (gp.ws_bytes,))
                for k, gp in plan.runtime.plans.items()
                if gp.ws_bytes and f"f.ws.{k}" in plan.workspace
            }
        else:
            self.ws = {
                k: t(f"b.ws.{k}", torch.uint8, (gp.ws_bytes,))
                for k, gp in plan.runtime.plans.items()
                if gp.ws_bytes and f"b.ws.{k}" in plan.workspace
            }
            for n in ("dx1", "dxn2"):
                setattr(self, n, t(f"b.{n}", _F32, (d.M, d.D)))
            self.defer_ws = {
                prod: t(_DEFER_WS[prod], _F32, (sp[0], sp[2], sp[3])) for prod, sp in plan.defer.items()
            }  # fmt: skip
            self.dh = t("b.dh", d.A, (d.M, d.I))
            self.go = t("b.go", d.A, (d.M, d.H * d.DH))
            self.ddmom = t("b.ddmom", _F32, (d.M, d.HL * CD))
            self.attn_raw = arena.raw("b.attn")
            self.attn = _carve(self.attn_raw, _attn_bwd_layout(d))
            ab = _F32 if d.is_high_precision else _BF16
            self.heads = None
            if d.P > 1:
                dqkv = t("b.dqkvh", ab, (3, d.H, d.M, d.DH))
                self.heads = {n: dqkv[i] for i, n in enumerate(("dq", "dk", "dv"))}
                if (
                    d.NC == d.N
                ):  # the kernel's (P, H, N, DH) outputs: strided views of the head-major buffers
                    for n, hb in self.heads.items():
                        self.attn[n] = hb.view(d.H, d.P, d.N, d.DH).permute(1, 0, 2, 3)
            if plan.resolved_save is SaveMode.RECOMPUTE:
                self.rc_x_out = t("rc.x_out", _F32, (d.M, d.D))
                self.rc_xn_next = t("rc.xn_next", _F32, (d.M, d.D))

    def saved_set(self, prefix: str, *, qk_gu: bool) -> SimpleNamespace:
        key = (prefix, qk_gu)
        hit = self.sets.get(key)
        if hit is None:
            d, t = self.d, self.arena.tensor
            hit = SimpleNamespace(
                qkv=t(f"{prefix}.qkv", d.A, (d.M, d.W)),
                o32=t(f"{prefix}.o32", _F32, (d.P, d.N, d.H, d.DH)),
                lse=t(f"{prefix}.lse", _F32, (d.P, d.H, d.N)),
                x1=t(f"{prefix}.x1", _F32, (d.M, d.D)),
                y_attn=t(f"{prefix}.y_attn", _F32, (d.M, d.D)),
                y_mlp=t(f"{prefix}.y_mlp", _F32, (d.M, d.D)),
                qk=t(f"{prefix}.qk", _F32, (d.M, 2 * d.hq * d.DH)) if qk_gu else None,
                gu=t(f"{prefix}.gu", d.A, (d.M, 2 * d.I)) if qk_gu else None,
                kvg=t(_KVG_ALIAS.get(prefix, f"{prefix}.kvg"), d.A, (d.NC, d.WK))
                if (qk_gu and d.NC != d.N)
                else None,
            )
            self.sets[key] = hit
        return hit


def _bound(plan: LayerPlan, arena: Arena) -> _Bound:
    cache = plan.__dict__.setdefault("_bound", {})
    hit = cache.get(id(arena))
    if hit is None or hit[0] is not arena:
        hit = cache[id(arena)] = (arena, _Bound(plan, arena))
    return hit[1]


def _operand_views(
    qkv: Tensor, d: SimpleNamespace, kvg: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``q / k / v (P, H, N, DH)`` and ``gq / gk (P, N, HL, 64)``: strided views of the packed ``(M, W)`` buffer. ``kvg``
    (graph parallelism): the exchanged key side ``(NC, 2 H DH + HL 64)`` = ``[k | v | gk]`` of every column; ``k / v / gk``
    then cover ``NC`` columns (``q / gq`` stay the owned rows)."""
    p, n, h, dh, hl = d.P, d.N, d.H, d.DH, d.HL
    qd, gw = h * dh, d.GW
    q = qkv[:, :qd].view(p, n, h, dh).transpose(1, 2)
    gq = qkv[:, qd : qd + gw].view(p, n, hl, NB)
    if kvg is not None:
        nc = d.NC
        k = kvg[:, :qd].view(p, nc, h, dh).transpose(1, 2)
        v = kvg[:, qd : 2 * qd].view(p, nc, h, dh).transpose(1, 2)
        gk = kvg[:, 2 * qd :].view(p, nc, hl, NB)
        return q, k, v, gq, gk
    k = qkv[:, qd + gw : 2 * qd + gw].view(p, n, h, dh).transpose(1, 2)
    v = qkv[:, 2 * qd + gw : 3 * qd + gw].view(p, n, h, dh).transpose(1, 2)
    gk = qkv[:, 3 * qd + gw :].view(p, n, hl, NB)
    return q, k, v, gq, gk


def _check_geom(g: Mapping[str, Tensor], d: SimpleNamespace) -> None:
    need = {"nbr_disp": _F32, "nbr_dist": _F32, "nbr_col": torch.int32, "amask": torch.int32, "pos": _F32,
            "sid": torch.int32, "hm": _F32, "row_mask": torch.int32, "tile_rowptr": torch.int32, "tile_cols": torch.int32}  # fmt: skip
    for k, dt in need.items():
        if k not in g or g[k].dtype != dt:
            raise ValueError(
                f"layer geometry {k!r}: run normalize_layer_geom() once per step (need {dt})"
            )
    if g["nbr_dist"].shape != (d.P, d.N, d.C):
        raise ValueError(f"nbr_dist {tuple(g['nbr_dist'].shape)} != the plan's {(d.P, d.N, d.C)}")


# ============================================================================================ forward stage DAG
PREP_NODE = "attn_prep"  # the hoisted attention prep of a layer forward (no dependency inside the layer: rooted by the caller)
PREP_BRANCH = "attn_prep"  # its side stream (every layer's prep on one stream, in layer order)


def _geom_side(g: Mapping[str, Tensor], **gains: Tensor) -> dict[str, Tensor]:
    return {"row_mask": g["row_mask"], **gains}


def layer_s1_kvg_window(plan: LayerPlan, device) -> bool:
    """Whether :func:`layer_s1` can store the key side ``[k | v | gk]`` straight into ``kvg=`` rows on this plan (the attention_qkv row's column-window
    store; else the caller copies ``qkv[:, H DH + GW:]``)."""
    f4 = plan.runtime.plans["attention_qkv_first_layer"]
    fn = getattr(f4.runner, "kvg_window", None)
    return bool(fn is not None and fn(f4, device) == plan.dims.H * plan.dims.DH + plan.dims.GW)


def layer_s1(
    plan: LayerPlan, arena: Arena, weights: Sequence[LayerWeights], layer: int, x: Tensor, row_mask: Tensor,
    qkv: Tensor | None = None, qk: Tensor | None = None, kvg: Tensor | None = None,
) -> Tensor | None:  # fmt: skip
    """S1 of layer ``layer`` alone (attention_qkv: PRO 1 input norm + the QKV projection + the q / k head norms) on ``x (M, D)`` fp32 rows with ``row_mask (M,)``
    int32, into ``qkv (M, W)`` (default: the plan's scratch ``s.qkv``, which the layer DAG's own S1 overwrites later) and, when given, the pre-norm
    ``qk (M, 2 hq DH)`` fp32. The chunk-local key side of the removed row-chunked step ran it over the key columns of a row chunk in windows of M rows."""
    bound = _bound(plan, arena)
    d, w = bound.d, weights[layer]
    if tuple(x.shape) != (d.M, d.D) or x.dtype != _F32 or not x.is_contiguous():
        raise ValueError(
            f"layer_s1 x: expected a contiguous fp32 {(d.M, d.D)}, got {x.dtype} {tuple(x.shape)}"
        )
    packs = layer_packs(w)
    pq = packs.qkv_live if d.dead else packs.qkv
    if pq is None:
        raise RuntimeError(
            "dense-head skip without the list-head weights (the pack was built with live_heads=False)"
        )
    if (
        kvg is not None
    ):  # (layer_s1_kvg_window) the key side alone into ``kvg (M, WK)`` rows: no qkv output
        if tuple(kvg.shape) != (d.M, d.WK) or kvg.stride(1) != 1:
            raise ValueError(
                f"layer_s1 kvg: expected a row-strided {(d.M, d.WK)} view, got {tuple(kvg.shape)}"
            )
        outs = {"kvg": kvg}
    else:
        outs = {"qkv": bound.saved_set("s", qk_gu=False).qkv if qkv is None else qkv}
    if qk is not None:
        outs["qk"] = qk
    side = {"g_q": w.g_q, "g_k": w.g_k, "g_b": w.g_in, "row_mask": row_mask}
    gc.run(
        plan.runtime.plans["attention_qkv_first_layer"],
        {"x_res": x},
        pq,
        side,
        outs,
        bound.ws.get("attention_qkv_first_layer"),
        pdl=False,
    )
    return outs.get("qkv")


def _fwd_dag(
    plan: LayerPlan, bound: _Bound, w: LayerWeights, g: Mapping[str, Tensor], x: Tensor, prev: LayerPending | None,
    prev_w: LayerWeights | None, S: SimpleNamespace, x_out: Tensor | None, xn_next: Tensor | None, *, want_saved: bool,
    on_x: Any = None,
) -> Dag:  # fmt: skip
    """One layer forward. ``prev`` None: ``x`` is the given input (S1 = PRO 1 on it). ``prev`` set: S1 = PRO 2 on the previous
    layer's ``(x1, y_mlp)`` (gain ``prev_w.g_ff``), writing ``x`` (``v_out``) and the input norm. ``on_x``: a hook run right after
    S1 (``x`` is final). ``x_out`` given: the final rows stage ``x_out = x1 + rms(y_mlp) g_ff`` + ``xn_next``."""
    d, rt = bound.d, plan.runtime
    dag = Dag()
    dead = d.dead
    packs = layer_packs(w)
    pq = packs.qkv_live if dead else packs.qkv
    if pq is None:
        raise RuntimeError(
            "dense-head skip without the list-head weights (the pack was built with live_heads=False)"
        )
    p_o = packs.o_dv_live if (dead and packs.o_dv_live is not None and rt.strided_o) else packs.o_dv
    qkv = S.qkv
    gp = rt.plans
    mask = _geom_side(g)

    def s1():  # attention_qkv: P2 (PRO 2 on the previous layer's pending residual, or PRO 1 on ``x``) + FUSED_EMBEDDING + the (dead-head) scatter
        outs = {"qkv": qkv}
        if want_saved:
            outs["qk"] = S.qk
        side = {"g_q": w.g_q, "g_k": w.g_k, "g_b": w.g_in, **mask}
        if prev is None:
            gc.run(
                gp["attention_qkv_first_layer"],
                {"x_res": x},
                pq,
                side,
                outs,
                bound.ws.get("attention_qkv_first_layer"),
                pdl=True,
            )
        else:
            outs["v_out"] = x
            side["g_a"] = prev_w.g_ff
            gc.run(
                gp["attention_qkv"],
                {"x_res": prev.x1, "y_br": prev.y_mlp},
                pq,
                side,
                outs,
                bound.ws.get("attention_qkv"),
                pdl=True,
            )
        if on_x is not None:
            on_x()

    dag.add("s1", s1)
    kvg = None
    attn_deps = ("s1",)
    if (
        d.NC != d.N
    ):  # graph parallelism: one exchange of the key side [k | v | gk] between S1 and the attention
        exchange = getattr(rt, "exchange", None)
        if exchange is None:
            raise RuntimeError(
                "a plan with cols != rows needs the runtime's key-side exchange (runtime.exchange)"
            )
        kvg = getattr(S, "kvg", None)
        if kvg is None:
            kvg = bound.kvg
        local_kvg = qkv[
            :, d.H * d.DH + d.GW :
        ]  # the owned rows' [k | v | gk] (qkv = [q | gq | k | v | gk])

        def kv_exchange():
            exchange(local_kvg, kvg)

        dag.add("kv_exchange", kv_exchange, deps=("s1",))
        attn_deps = ("kv_exchange",)
    q, k, v, gq, gk = _operand_views(qkv, d, kvg)
    ops = AttnOperands(
        q,
        k,
        v,
        gq,
        gk,
        dict(g),
        w.params,
        w.scale,
        w.list_cutoff,
        w.dv_cubic_scale,
        int(getattr(rt, "row0", 0)),
    )

    hoist = (
        hasattr(rt.attn, "hoist_prep_ok")
        and rt.attn.hoist_prep_ok(d.M, d.NC)
        and rt.attn.prep_splits(ops, g["hm"], bound.o, S.o32, bound.dmom, S.lse, bound.gen)
    )
    pkey = (id(w), d.P, d.N, d.C) if hoist else None
    if hoist:  # the input-only prep grid as its own side-stream node: the pipeline roots it on the geometry (``PREP_ROOT``)
        dag.nodes.insert(
            0,
            Node(
                PREP_NODE,
                lambda: rt.attn.fwd_prep(
                    ops, g["hm"], bound.o, S.o32, bound.dmom, S.lse, pkey, bound.gen
                ),
                (),
                PREP_BRANCH,
            ),
        )
        attn_deps = (*attn_deps, PREP_NODE)

    def attn():
        rt.attn.fwd(
            ops,
            g["hm"],
            bound.o,
            S.o32,
            bound.dmom,
            S.lse,
            bound.gen,
            plan.want_saved or want_saved,
            prep_key=pkey,
            # passed only when set: the AttnImpl wrappers (gate shims) keep the plain signature
            **({"dense_dead": True} if dead else {}),
        )

    dag.add("attn", attn, deps=attn_deps)
    o_in = (S.o32 if d.is_high_precision else bound.o).view(d.M, d.H * d.DH)
    dm2 = bound.dmom.view(d.M, d.HL * CD)

    def s3a():  # attention_output
        gc.run(
            gp["attention_output"],
            {"o": o_in, "dmom": dm2},
            p_o,
            mask,
            {"y_attn": S.y_attn},
            None,
            pdl=True,
        )

    dag.add("s3a", s3a, deps=("attn",))

    # mlp_gate_up + mlp_down as the bundle's ONE chain entry where it serves the shape and no gu save is wanted: the gate_up node runs the chain, the down node is a no-op
    chained = (not want_saved) and gc.chain_ok(gp["mlp_gate_up"], gp["mlp_down"])

    def gate_up():  # mlp_gate_up with P2: x1 = x + rms(y_attn) g_pa, xn2 = rms(x1) g_pf in the prologue
        outs = {"h": bound.h, "v_out": S.x1}
        if want_saved:
            outs["gu"] = S.gu
        if chained:
            gc.run_chain(
                gp["mlp_gate_up"], gp["mlp_down"], {"x_res": x, "y_br": S.y_attn}, packs.gu, _geom_side(g, g_a=w.g_pa, g_b=w.g_pf), outs,
                packs.down, {"y_mlp": S.y_mlp}, pdl=True,
            )  # fmt: skip
            return
        gc.run(
            gp["mlp_gate_up"], {"x_res": x, "y_br": S.y_attn}, packs.gu, _geom_side(g, g_a=w.g_pa, g_b=w.g_pf), outs,
            bound.ws.get("mlp_gate_up"), pdl=True,
        )  # fmt: skip

    dag.add("gate_up", gate_up, deps=("s3a",))
    dag.add(
        "down",
        (lambda: None)
        if chained
        else (
            lambda: gc.run(
                gp["mlp_down"], {"h": bound.h}, packs.down, mask, {"y_mlp": S.y_mlp}, None, pdl=True
            )
        ),
        deps=("gate_up",),
    )
    if x_out is not None:

        def rows_last():  # the final residual (+ the next norm): the stage no fused prologue absorbs
            rt.rows.run_residual_norms(
                S.y_mlp, S.x1, w.g_ff, w.g_next, plan.eps, g["row_mask"], x_out, xn_next, scalar=None, pdl=True,
            )  # fmt: skip

        dag.add("rows_last", rows_last, deps=("down",))
    return dag


def _check_fwd_io(plan: LayerPlan, inp: LayerFwdInputs, outs: LayerFwdOutputs) -> None:
    d = plan.dims
    layer_idx = inp.layer_idx
    last = layer_idx == plan.spec.layers - 1
    checks = [("x", inp.x, _F32)]
    if inp.prev is not None:
        checks += [("prev.x1", inp.prev.x1, _F32), ("prev.y_mlp", inp.prev.y_mlp, _F32)]
        if layer_idx == 0:
            raise ValueError("layer 0 has no previous layer (prev must be None)")
    if outs.x_out is not None:
        if outs.xn_next is None:
            raise ValueError("x_out given without xn_next (the final rows stage writes both)")
        checks += [("x_out", outs.x_out, _F32), ("xn_next", outs.xn_next, _F32 if last else d.A)]
    for name, t, dt in checks:
        if tuple(t.shape) != (d.M, d.D) or t.dtype != dt or not t.is_contiguous():
            raise ValueError(
                f"{name}: expected a contiguous {dt} {(d.M, d.D)}, got {t.dtype} {tuple(t.shape)}"
            )
    if not 0 <= layer_idx < plan.spec.layers:
        raise ValueError(f"layer_idx {layer_idx} outside [0, {plan.spec.layers})")


def layer_fwd_dag(
    plan: LayerPlan, inputs: LayerFwdInputs, outs: LayerFwdOutputs, weights: Sequence[LayerWeights], arena: Arena,
) -> tuple[Dag, LayerSaved | None, LayerPending]:  # fmt: skip
    """The forward stage DAG of one layer bound to its buffers (nothing is launched), the saved state it will write, and the
    layer's :class:`LayerPending` residual (what the NEXT layer's ``prev`` takes)."""
    bound = _bound(plan, arena)
    d = bound.d
    _check_fwd_io(plan, inputs, outs)
    _check_geom(inputs.geom, d)
    layer = inputs.layer_idx
    w = weights[layer]
    prev_w = weights[layer - 1] if inputs.prev is not None else None
    want = plan.want_saved
    sv = inputs.save_slot if inputs.save_slot is not None else outs.saved
    x_ref = outs.x_out if outs.x_out is not None else outs.x_next
    if want and plan.full_for(layer):
        if sv is not None and sv.qkv is not None:
            S = SimpleNamespace(
                qkv=sv.qkv,
                o32=sv.o32,
                lse=sv.lse,
                x1=sv.x1,
                y_attn=sv.y_attn,
                y_mlp=sv.y_mlp,
                qk=sv.qk,
                gu=sv.gu,
                kvg=sv.kvg,
            )
        else:
            S = bound.saved_set(f"s{layer}", qk_gu=True)
        saved = LayerSaved(SaveMode.FULL, x=None, x1=S.x1, y_attn=S.y_attn, y_mlp=S.y_mlp, qkv=S.qkv, qk=S.qk, o32=S.o32,
                           lse=S.lse, gu=S.gu, x_out=x_ref, kvg=S.kvg)  # fmt: skip
        main = _fwd_dag(plan, bound, w, inputs.geom, inputs.x, inputs.prev, prev_w, S, outs.x_out, outs.xn_next,
                        want_saved=True)  # fmt: skip
        return main, saved, LayerPending(S.x1, S.y_mlp)
    pre = Dag()
    saved: LayerSaved | None = None
    on_x = None
    if want:  # recompute: keep the layer input only; the scratch set is the ordinary direct one
        xs = (
            sv.x
            if (sv is not None and sv.x is not None)
            else arena.tensor(f"x{layer}", _F32, (d.M, d.D))
        )
        # the CuTe copy, not Tensor.copy_ (a torch memcpy node in the captured step: zops high_precision_grad_crystal_16384 on H100)
        if inputs.prev is None:
            pre.add("save_x", lambda: _SC.copy_(xs, inputs.x))
        elif (
            xs.data_ptr() != inputs.x.data_ptr()
        ):  # the pipeline passes ``xs`` itself as the destination: no copy
            on_x = lambda: _SC.copy_(xs, inputs.x)  # noqa: E731
        saved = LayerSaved(SaveMode.RECOMPUTE, x=xs)
    S = bound.saved_set("s", qk_gu=False)
    main = _fwd_dag(plan, bound, w, inputs.geom, inputs.x, inputs.prev, prev_w, S, outs.x_out, outs.xn_next,
                    want_saved=False, on_x=on_x)  # fmt: skip
    pend = LayerPending(S.x1, S.y_mlp)
    if pre.nodes:
        pre.extend(main, after="save_x")
        return pre, saved, pend
    return main, saved, pend


def bwd_accumulates_in_kernel(plan: LayerPlan) -> bool:
    """Whether the layer backward of ``plan`` accumulates the geometry cotangents INSIDE the attention kernel (no ``acc_geom`` add):
    then its ``d_nbr_disp`` / ``dpos`` outputs are fully written (``acc + gradient``) and the first layer of a step may read a zero
    buffer instead of an accumulator zeroed by a memset (the chain route with the native reach backward and cols == rows)."""
    rt = getattr(plan, "runtime", None)
    return (
        bool(getattr(getattr(rt, "attn", None), "acc_in_kernel", False))
        and plan.dims.NC == plan.dims.N
    )


# =========================================================================================== backward stage DAG
def _add_column_bwd(
    dag: Dag, d: SimpleNamespace, b4, pq, w: LayerWeights, A: dict, cb: ColumnBwd, qk_rows: Tensor
) -> None:
    """The ``ColumnBwd`` tail of a chunk's backward: attention_qkv_backward over the column window in pieces of ``M`` rows (after ``attn_bwd``). ``qk_rows``: the
    chunk rows' own pre-norm q | k (the saved / recomputed set), used for the piece at ``row0`` (``cb.qk`` covers the other window columns)."""
    m, nw, row0, S = d.M, int(cb.ncols), int(cb.row0), cb.scratch
    if row0 % 128 or row0 + m > nw or nw > d.NC:
        raise ValueError(
            f"ColumnBwd: row0 {row0} (128-aligned), rows {m}, window {nw} <= plan columns {d.NC}"
        )
    lo_w = 0 if cb.lo is None else max(0, min(int(cb.lo), row0))
    hi_w = nw if cb.hi is None else min(nw, max(int(cb.hi), row0 + m))
    dk_all, dv_all = A["dk"][0], A["dv"][0]  # (H, NC, DH)
    dgk_all = A["dgk"][0].reshape(d.NC, -1)
    hd = d.hq * d.DH
    if cb.qk.shape[1] != hd:
        raise ValueError(
            f"ColumnBwd: qk width {cb.qk.shape[1]} != hq DH = {hd} (the window's pre-norm k only)"
        )
    # the k half of the piece; the q half stays zero (scratch zeroed at allocation and on tails, never written otherwise)
    qk_dst = S.qk[:, hd:]

    def col_qkv_bwd():
        for s in column_pieces(row0, nw, m):
            if (
                s + m <= lo_w or s >= hi_w
            ):  # a piece wholly in the slack: dead columns, a zero cotangent
                continue
            a, b = max(s, 0), min(s + m, nw)
            lo, n = a - s, b - a
            if n < m:
                for t in (S.dk, S.dv, S.dgk, S.qk, S.mask):
                    t.zero_()
            S.dk[:, lo : lo + n].copy_(dk_all[:, a:b])
            S.dv[:, lo : lo + n].copy_(dv_all[:, a:b])
            S.dgk[lo : lo + n].copy_(dgk_all[a:b])
            own = s == row0
            if not own:
                qk_dst[lo : lo + n].copy_(cb.qk[a:b])
            S.mask[lo : lo + n].copy_(cb.col_mask[a:b])
            dq = A["dq"][0] if own else S.dq0
            dgq = A["dgq"].reshape(m, -1) if own else S.dgq0
            gc.run(
                b4, {"dq": dq[: d.hq], "dk": S.dk[: d.hq], "dv": S.dv[: d.hq], "dgq": dgq, "dgk": S.dgk, "qk": qk_rows if own else S.qk},
                pq, {"g_q": w.g_q, "g_k": w.g_k, "row_mask": S.mask}, {"dxn": S.dxn}, None, pdl=True,
            )  # fmt: skip
            cb.sink(a, n, S.dxn[lo : lo + n])
        cb.dpos_sink(A["dpos"][0, lo_w:hi_w], lo_w)

    dag.add("col_qkv_bwd", col_qkv_bwd, deps=("attn_bwd",))


def _bwd_dag(
    plan: LayerPlan, bound: _Bound, w: LayerWeights, g: Mapping[str, Tensor], saved: SimpleNamespace, dx_out: Tensor,
    dn: Tensor, dx: Tensor, dxn: Tensor, d_acc: Tensor, p_acc: Tensor,
    d_in: Tensor | None = None, p_in: Tensor | None = None, dn_deferred: bool = False, defer_dxn: bool = False,
) -> Dag:  # fmt: skip
    d, rt = bound.d, plan.runtime
    gp = rt.plans
    dfr = plan.defer
    if (dn_deferred or defer_dxn) and "attention_qkv_backward" not in dfr:
        raise ValueError(
            "a deferred dxn hand-off needs a plan whose attention_qkv_backward defers its split-K reduce (plan.defer)"
        )
    # the deferred split-K reduces: the producer leaves its partials in ``bound.defer_ws``; the consumer's P3 rows sum them
    dn_b7 = (
        gp["mlp_down_backward"].runner.deferred_dn(
            bound.defer_ws["attention_qkv_backward"], dfr["attention_qkv_backward"], dn
        )
        if dn_deferred
        else dn
    )
    dn_b5 = (
        gp["attention_output_backward"].runner.deferred_dn(
            bound.defer_ws["mlp_gate_up_backward"], dfr["mlp_gate_up_backward"], bound.dxn2
        )
        if "mlp_gate_up_backward" in dfr
        else bound.dxn2
    )
    o_b6 = {
        "dxn2": bound.dxn2,
        **(
            {"defer_ws": bound.defer_ws["mlp_gate_up_backward"]}
            if "mlp_gate_up_backward" in dfr
            else {}
        ),
    }
    o_b4 = {
        "dxn": dxn,
        **({"defer_ws": bound.defer_ws["attention_qkv_backward"]} if defer_dxn else {}),
    }
    dead, hq = d.dead, d.hq
    packs = layer_packs(w)
    pq = packs.qkv_live if dead else packs.qkv
    p_o = packs.o_dv_live if (dead and packs.o_dv_live is not None and rt.strided_o) else packs.o_dv
    mask = _geom_side(g)
    dag = Dag()
    dag.add(  # mlp_down_backward with P3: dy_mlp = the norm backward through rows2 (x_out, y_mlp) in the prologue, dx1 = the residual cotangent
        "down_bwd",
        lambda: gc.run(
            gp["mlp_down_backward"], {"dn": dn_b7, "dx_res": dx_out, "v": saved.x_out, "y_br": saved.y_mlp}, packs.down,
            _geom_side(g, g_a=w.g_ff, g_b=w.g_next), {"dh": bound.dh, "dt_out": bound.dx1}, bound.ws.get("mlp_down_backward"), pdl=True,
        ),
    )  # fmt: skip
    dag.add(
        "gate_up_bwd",
        lambda: gc.run(
            gp["mlp_gate_up_backward"],
            {"dh": bound.dh, "gu": saved.gu},
            packs.gu,
            mask,
            o_b6,
            None,
            pdl=True,
        ),
        deps=("down_bwd",),
    )
    go2 = bound.go
    ddm = bound.ddmom

    def o_dv_bwd():  # attention_output_backward with P3 through rows1 (x1, y_attn): dy_attn in the prologue, the layer's residual cotangent ``dx``
        gc.run(
            gp["attention_output_backward"], {"dn": dn_b5, "dx_res": bound.dx1, "v": saved.x1, "y_br": saved.y_attn}, p_o,
            _geom_side(g, g_a=w.g_pa, g_b=w.g_pf), {"go": go2, "gd": ddm, "dt_out": dx}, bound.ws.get("attention_output_backward"), pdl=True,
        )  # fmt: skip

    dag.add("o_dv_bwd", o_dv_bwd, deps=("gate_up_bwd",))
    prev = "o_dv_bwd"
    # the installed backwards write every output cell
    q, k, v, gq, gk = _operand_views(saved.qkv, d, getattr(saved, "kvg", None))
    ops = AttnOperands(
        q,
        k,
        v,
        gq,
        gk,
        dict(g),
        w.params,
        w.scale,
        w.list_cutoff,
        w.dv_cubic_scale,
        int(getattr(rt, "row0", 0)),
    )
    A = bound.attn

    # the native reach backward (both classes) accumulates the geometry cotangents itself (``acc + gradient``, the accumulators ARE the
    # outputs): no ``acc_geom`` node. Not with a reverse exchange (cols != rows: the row sums come from the exchange block).
    acc_in_kernel = bool(getattr(rt.attn, "acc_in_kernel", False)) and d.NC == d.N

    def attn_bwd():
        if acc_in_kernel:
            rt.attn.bwd(
                ops, g["hm"], saved.o32, saved.lse, go2.view(d.P, d.N, d.H, d.DH), ddm.view(d.P, d.N, d.HL, CD),
                A["dq"], A["dk"], A["dv"], A["dgq"], A["dgk"], A["dparams"], d_acc, p_acc,
                d_nbr_disp_acc=d_acc if d_in is None else d_in, dpos_acc=p_acc if p_in is None else p_in,
            )  # fmt: skip
            return
        rt.attn.bwd(
            ops, g["hm"], saved.o32, saved.lse, go2.view(d.P, d.N, d.H, d.DH), ddm.view(d.P, d.N, d.HL, CD),
            A["dq"], A["dk"], A["dv"], A["dgq"], A["dgk"], A["dparams"], A["d_nbr_disp"], A["dpos"],
        )  # fmt: skip

    dag.add("attn_bwd", attn_bwd, deps=(prev,))
    cb = getattr(rt, "col_bwd", None)
    if (
        cb is not None and d.NC != d.N
    ):  # a row chunk as a virtual graph-parallel rank: attention_qkv_backward over the chunk's column window (``ColumnBwd``)
        if acc_in_kernel or d.P != 1 or dn_deferred or defer_dxn:
            raise ValueError("ColumnBwd: one pack, no in-kernel accumulation, no deferred dxn")
        _add_column_bwd(dag, d, gp["attention_qkv_backward"], pq, w, A, cb, saved.qk)
        dag.add("acc_geom", lambda: d_acc.add_(A["d_nbr_disp"]), deps=("attn_bwd",), branch="geom")
        return dag
    if d.column_bwd and d.NC != d.N:
        raise ValueError(
            "a column_bwd plan (no reverse-exchange buffers) needs runtime.col_bwd (a ColumnBwd) for every backward call"
        )
    p_rows = A["dpos"].view(d.P, d.N, 3) if d.NC == d.N else None
    Ak = A
    if (
        d.NC != d.N
    ):  # graph parallelism: dk / dv / dgk / dpos cover the NC columns; their halo part belongs to the neighbours' rows
        reverse = getattr(rt, "reverse_exchange", None)
        if reverse is None:
            raise RuntimeError(
                "a backward plan with cols != rows needs the runtime's reverse exchange (runtime.reverse_exchange)"
            )
        qd = d.H * d.DH

        def rev_pack():  # the column block [dk | dv | dgk | dpos] of every column
            blk = A["g_blk"]
            blk[:, :qd].copy_(A["dk"].permute(0, 2, 1, 3).reshape(d.NC, qd))
            blk[:, qd : 2 * qd].copy_(A["dv"].permute(0, 2, 1, 3).reshape(d.NC, qd))
            blk[:, 2 * qd : d.WK].copy_(A["dgk"].reshape(d.NC, d.HL * NB))
            blk[:, d.WK :].copy_(A["dpos"].view(d.NC, 3))

        def rev_exchange():  # the adjoint of the key-side exchange: one all_to_all of the block; the owner rows get own columns + the neighbours' parts
            A["l_blk"].zero_()
            reverse(A["g_blk"], A["l_blk"])

        def rev_unpack():
            loc = A["l_blk"]
            A["dkr"].copy_(loc[:, :qd].view(d.P, d.N, d.H, d.DH).permute(0, 2, 1, 3))
            A["dvr"].copy_(loc[:, qd : 2 * qd].view(d.P, d.N, d.H, d.DH).permute(0, 2, 1, 3))
            A["dgkr"].copy_(loc[:, 2 * qd : d.WK].reshape(d.P, d.N, d.HL, NB))

        dag.add("rev_pack", rev_pack, deps=("attn_bwd",))
        dag.add("rev_exchange", rev_exchange, deps=("rev_pack",))
        dag.add("rev_unpack", rev_unpack, deps=("rev_exchange",))
        p_rows = A["l_blk"][:, d.WK :].view(d.P, d.N, 3)
        Ak = {
            **A,
            "dk": A["dkr"],
            "dv": A["dvr"],
            "dgk": A["dgkr"],
        }  # what attention_qkv_backward reads (row-sized; ``A`` stays what attn_bwd writes)
        attn_done = "rev_unpack"
    else:
        attn_done = "attn_bwd"
    if (
        bound.heads is not None and d.NC == d.N
    ):  # P > 1: the kernel wrote the head-major buffers through views (no copy)
        h_deps = (attn_done,)
        dqh, dkh, dvh = (bound.heads[n] for n in ("dq", "dk", "dv"))
    elif (
        bound.heads is not None
    ):  # P > 1 with a reverse exchange: head-major (H, M, DH) copies of the row-sized gradients

        def heads():
            for n, src in (("dq", Ak["dq"]), ("dk", Ak["dk"]), ("dv", Ak["dv"])):
                bound.heads[n].copy_(src.transpose(0, 1).reshape(d.H, d.M, d.DH))

        dag.add("heads", heads, deps=(attn_done,))
        h_deps = ("heads",)
        dqh, dkh, dvh = (bound.heads[n] for n in ("dq", "dk", "dv"))
    else:
        h_deps = (attn_done,)
        dqh, dkh, dvh = (Ak[n].view(d.H, d.M, d.DH) for n in ("dq", "dk", "dv"))

    def qkv_bwd():  # attention_qkv_backward: P5 (head-norm backward) + the transposed GEMM in the row
        gc.run(
            gp["attention_qkv_backward"],
            {"dq": dqh[:hq], "dk": dkh[:hq], "dv": dvh[:hq], "dgq": Ak["dgq"].reshape(d.M, -1), "dgk": Ak["dgk"].reshape(d.M, -1),
             "qk": saved.qk},
            pq, {"g_q": w.g_q, "g_k": w.g_k, **mask}, o_b4, None, pdl=True,
        )  # fmt: skip

    dag.add("qkv_bwd", qkv_bwd, deps=h_deps)

    def acc():  # beta = 1: the geometry cotangents sum across layers into one buffer
        d_acc.add_(A["d_nbr_disp"])
        p_acc.add_(p_rows)

    if not acc_in_kernel:
        dag.add(
            "acc_geom", acc, deps=(attn_done,), branch="geom"
        )  # concurrent with the qkv backward GEMM
    return dag


def _check_bwd_io(plan: LayerPlan, inp: LayerBwdInputs, outs: LayerBwdOutputs) -> None:
    d = plan.dims
    for name, t in (("dx_out", inp.dx_out), ("dn", inp.dn), ("dx", outs.dx), ("dxn", outs.dxn)):
        if tuple(t.shape) != (d.M, d.D) or t.dtype != _F32 or not t.is_contiguous():
            raise ValueError(
                f"{name}: expected a contiguous fp32 {(d.M, d.D)}, got {t.dtype} {tuple(t.shape)}"
            )
    if tuple(inp.d_nbr_disp_acc.shape) != (d.P, d.N, d.C, 3) or inp.d_nbr_disp_acc.dtype != _F32:
        raise ValueError(
            f"d_nbr_disp_acc: expected fp32 {(d.P, d.N, d.C, 3)}, got {tuple(inp.d_nbr_disp_acc.shape)}"
        )
    if tuple(inp.dpos_acc.shape) != (d.P, d.N, 3) or inp.dpos_acc.dtype != _F32:
        raise ValueError(
            f"dpos_acc: expected fp32 {(d.P, d.N, 3)}, got {tuple(inp.dpos_acc.shape)}"
        )


def layer_bwd_dag(
    plan: LayerPlan, fwd_plan: LayerPlan | None, inputs: LayerBwdInputs, outs: LayerBwdOutputs,
    weights: Sequence[LayerWeights], arena: Arena,
) -> Dag:  # fmt: skip
    """The backward stage DAG of one layer bound to its buffers. ``fwd_plan``: the matching forward plan, required for
    ``save=recompute`` (the backward first re-runs the layer forward into the scratch set)."""
    bound = _bound(plan, arena)
    d = bound.d
    _check_bwd_io(plan, inputs, outs)
    _check_geom(inputs.geom, d)
    layer = inputs.layer_idx
    w = weights[layer]
    sv = inputs.saved
    if sv.mode is SaveMode.RECOMPUTE or (
        plan.resolved_save is SaveMode.RECOMPUTE and not plan.full_for(layer)
    ):
        if fwd_plan is None:
            raise ValueError(
                "save=recompute: layer_bwd needs the forward plan (a LayerBundle session passes it)"
            )
        if sv.x is None:
            raise ValueError("save=recompute: LayerSaved.x (the layer input) is missing")
        fb = _bound(fwd_plan, arena)
        rcs = bound.saved_set("rcs", qk_gu=True)
        xs = arena.tensor("rc.x_out", _F32, (d.M, d.D))
        last = layer == plan.spec.layers - 1
        xnext = arena.tensor("rc.xn_next", _F32 if last else d.A, (d.M, d.D))
        pre = _fwd_dag(
            fwd_plan, fb, w, inputs.geom, sv.x, None, None, rcs, xs, xnext, want_saved=True
        )  # PRO 1 on sv.x
        saved = SimpleNamespace(qkv=rcs.qkv, qk=rcs.qk, o32=rcs.o32, lse=rcs.lse, x1=rcs.x1, y_attn=rcs.y_attn,
                                y_mlp=rcs.y_mlp, gu=rcs.gu, x_out=xs, kvg=rcs.kvg)  # fmt: skip
        main = _bwd_dag(plan, bound, w, inputs.geom, saved, inputs.dx_out, inputs.dn, outs.dx, outs.dxn,
                        inputs.d_nbr_disp_acc, inputs.dpos_acc, inputs.d_nbr_disp_acc_in, inputs.dpos_acc_in,
                        inputs.dn_deferred, outs.defer_dxn)  # fmt: skip
        pre.extend(main, after=pre.names[-1])
        return pre
    for name in ("x1", "y_attn", "y_mlp", "qkv", "qk", "o32", "lse", "gu", "x_out"):
        if getattr(sv, name) is None:
            raise ValueError(f"LayerSaved.{name} is missing (save=full needs the whole set)")
    return _bwd_dag(plan, bound, w, inputs.geom, sv, inputs.dx_out, inputs.dn, outs.dx, outs.dxn, inputs.d_nbr_disp_acc,
                    inputs.dpos_acc, inputs.d_nbr_disp_acc_in, inputs.dpos_acc_in, inputs.dn_deferred, outs.defer_dxn)  # fmt: skip


# ======================================================================================================= bundle
@dataclass
class LayerSession:
    """The plans, arena and run entries of one bucket (shape) of a :class:`LayerBundle`."""

    bundle: LayerBundle
    fwd_plan: LayerPlan
    bwd_plan: LayerPlan | None
    arena: Arena
    _gen: int = 0  # forward generation: bumped by every layer-0 forward DAG; the saved sets live in the shared arena

    @property
    def save_mode(self) -> SaveMode:
        return self.fwd_plan.resolved_save

    def geom(self, geom: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """:func:`normalize_layer_geom` for this bucket (once per step)."""
        return normalize_layer_geom(
            geom, self.bundle.spec, packs=self.fwd_plan.max_packs, slots=int(self.fwd_plan.slots)
        )

    def fwd_dag(
        self,
        layer_idx: int,
        x,
        geom,
        x_out=None,
        xn_next=None,
        save_slot: LayerSaved | None = None,
        prev: LayerPending | None = None,
        x_next=None,
    ) -> tuple[Dag, LayerSaved | None, LayerPending]:
        """The forward DAG of one layer (for :func:`~.dag.capture_dag`, or chained across layers with ``Dag.extend``): the
        saved state and the :class:`LayerPending` residual for the next layer's ``prev``."""
        if int(layer_idx) == 0:  # a new forward pass: the arena's saved sets now belong to it
            self._gen += 1
        dag, saved, pend = layer_fwd_dag(
            self.fwd_plan, LayerFwdInputs(layer_idx, x, geom, save_slot, prev), LayerFwdOutputs(x_out, xn_next, None, x_next),
            self.bundle.weights, self.arena,
        )  # fmt: skip
        if saved is not None:
            saved = dataclasses.replace(saved, gen=self._gen)
        return dag, saved, pend

    def fwd(
        self,
        layer_idx: int,
        x,
        geom,
        x_out=None,
        xn_next=None,
        save_slot: LayerSaved | None = None,
        prev: LayerPending | None = None,
        x_next=None,
    ) -> LayerSaved | None:
        """Run one layer forward (eager). Returns the saved state of a grad step."""
        dag, saved, _ = self.fwd_dag(layer_idx, x, geom, x_out, xn_next, save_slot, prev, x_next)
        dag.run()
        return saved

    def bwd_dag(
        self, layer_idx: int, dx_out, dn, saved: LayerSaved, geom, d_nbr_disp_acc, dpos_acc, dx, dxn
    ) -> Dag:
        if self.bwd_plan is None:
            raise RuntimeError("this session was planned without gradient (gradient=False)")
        if saved.gen is not None and saved.gen != self._gen:
            raise RuntimeError(
                "layer_bwd: the saved state belongs to an earlier forward pass of this session (sessions are cached per shape bucket, one arena: a later forward "
                f"of the same shape overwrote it; generation {saved.gen} vs {self._gen}). Run each backward before the next forward, or give each in-flight "
                "forward its own session (LayerBundle.session(..., tag=...))."
            )
        return layer_bwd_dag(
            self.bwd_plan, self.fwd_plan,
            LayerBwdInputs(layer_idx, dx_out, dn, saved, geom, d_nbr_disp_acc, dpos_acc), LayerBwdOutputs(dx, dxn),
            self.bundle.weights, self.arena,
        )  # fmt: skip

    def bwd(
        self, layer_idx: int, dx_out, dn, saved: LayerSaved, geom, d_nbr_disp_acc, dpos_acc, dx, dxn
    ) -> None:
        """Run one layer backward (eager, serial)."""
        self.bwd_dag(layer_idx, dx_out, dn, saved, geom, d_nbr_disp_acc, dpos_acc, dx, dxn).run()


class LayerBundle:
    """The release layer bundle (``layer_fwd`` + ``layer_bwd``) of one precision class.

    Args:
        precision: ``default`` or ``high_precision`` (fixed at construction: it selects the kernels, a captured graph never sees a switch).
        spec: The model.
        consts: Config scalars (:class:`LayerConsts`).
        weights: The resident pack, one :class:`LayerWeights` per layer (:func:`layer_weight_pack`); may be set later.
        arch: ``"auto"`` (the current CUDA device), ``None`` (no device: torch references) or ``(major, minor)``.
        native: False forces the torch references everywhere.
        workspace_budget_mb: Budget of the saved state + workspace (``save=auto``); default half the device memory.
    """

    def __init__(
        self, precision: PrecisionClass | str, spec: ModelSpec, consts: LayerConsts | None = None, *,
        weights: Sequence[LayerWeights] | None = None, arch: Arch | str | None = "auto", native: bool = True,
        workspace_budget_mb: int | None = None, device: torch.device | str | None = None,
    ) -> None:  # fmt: skip
        self.precision = PrecisionClass(precision)
        self.spec = spec
        self.consts = consts or LayerConsts()
        self.arch = _arch_of(arch)
        self.native = bool(native)
        self.workspace_budget_mb = workspace_budget_mb
        self.device = torch.device(device) if device is not None else None
        self.weights: list[LayerWeights] = list(weights) if weights is not None else []
        self._sessions: dict[tuple, LayerSession] = {}

    @classmethod
    def from_state_dict(
        cls,
        precision: PrecisionClass | str,
        spec: ModelSpec,
        consts: LayerConsts,
        sd: Mapping[str, Tensor],
        **kw: Any,
    ) -> LayerBundle:
        """A bundle with the resident pack built from an HF state dict (:func:`layer_weight_pack`)."""
        dev = kw.get("device")
        live = kw.pop("live_heads", True)
        pack = layer_weight_pack(
            sd, spec, consts, layers_prefix=kw.pop("layers_prefix", None), final_norm_key=kw.pop("final_norm_key", None),
            device=dev, live_heads=live,
        )  # fmt: skip
        return cls(precision, spec, consts, weights=pack, **kw)

    def session(
        self, *, rows: int, packs: int = 1, samples: int = 1, slots: int, gradient: bool = False,
        save: SaveMode | str = "auto", dense_dead: bool = False, tag: Any = None, **options: Any,
    ) -> LayerSession:  # fmt: skip
        """Plan (fwd, plus bwd when ``gradient``) one bucket and allocate its arena. Cached per bucket (shape) AND ``tag``: the arena holds the saved state of
        the last forward, so two forwards of equal shape whose backwards are both still pending need different ``tag`` s (a stale backward raises)."""
        key = self.session_key(
            rows=rows,
            packs=packs,
            samples=samples,
            slots=slots,
            gradient=gradient,
            save=save,
            dense_dead=dense_dead,
            tag=tag,
            **options,
        )
        hit = self._sessions.get(key)
        if hit is not None:
            return hit
        kw = {
            "rows": rows, "packs": packs, "samples": samples, "slots": slots, "dense_dead": dense_dead,
            "native": self.native, "workspace_budget_mb": self.workspace_budget_mb, "device": self.device,
            "eps": self.consts.eps,
        }  # fmt: skip
        kw.update(options)
        fwd = layer_fwd_plan(
            self.spec, self.precision, self.arch, want_saved=gradient, save=save, **kw
        )
        bwd = None
        if gradient:
            bwd = layer_bwd_plan(self.spec, self.precision, self.arch, save=fwd.resolved_save, **kw)
        ws = dict(fwd.workspace)
        if bwd is not None:
            ws.update(bwd.workspace)
        dev = self.device or (self.weights[0].w_qkv.device if self.weights else torch.device("cpu"))
        arena = Arena(ArenaLayout.from_requests(ws), dev, zero=True)
        sess = self._sessions[key] = LayerSession(self, fwd, bwd, arena)
        return sess

    def save_needs(
        self,
        *,
        rows: int,
        packs: int = 1,
        samples: int = 1,
        slots: int,
        dense_dead: bool = False,
        **options: Any,
    ) -> SaveNeeds:
        """:class:`SaveNeeds` of the gradient session :meth:`session` would plan with these arguments (host-only, nothing allocated)."""
        kw = {"rows": rows, "packs": packs, "samples": samples, "slots": slots, "dense_dead": dense_dead,
              "workspace_budget_mb": self.workspace_budget_mb, "device": self.device, "eps": self.consts.eps}  # fmt: skip
        kw.update(options)
        return layer_save_needs(self.spec, self.precision, self.arch, **kw)

    @staticmethod
    def session_key(
        *, rows: int, packs: int = 1, samples: int = 1, slots: int, gradient: bool = False, save: SaveMode | str = "auto",
        dense_dead: bool = False, tag: Any = None, **options: Any,
    ) -> tuple:  # fmt: skip
        """The cache key of :meth:`session` (the bucket): a caller can tell a cached session from a new one before allocating its arena."""
        return (
            tag,
            rows,
            packs,
            samples,
            slots,
            gradient,
            str(save),
            dense_dead,
            tuple(sorted((k, str(v)) for k, v in options.items())),
        )

    def has_session(self, **kw: Any) -> bool:
        """Whether :meth:`session` with these arguments would return a cached session (no new arena)."""
        return self.session_key(**kw) in self._sessions

    def drop(self, sess: LayerSession) -> None:
        """Drop ONE cached session and its arena (call after every graph that captured it is destroyed): a caller whose bucket changes every call (the
        graph-parallel step's column count follows the halo) keeps one live arena instead of one per column count."""
        for k, v in list(self._sessions.items()):
            if v is sess:
                del self._sessions[k]
                sess.arena.release()
        # break the plan <-> arena-view cycle (``plan._bound[id(arena)] = (arena, _Bound(plan, arena))``): without it the dropped arena's storage stays
        # allocated until Python's cyclic GC runs (per-step MD: +9.5 GB per step at 262k rows per rank, freed only by a gen-2 collection)
        for plan in (sess.fwd_plan, sess.bwd_plan):
            if plan is not None:
                plan.__dict__.pop("_bound", None)
                rt = getattr(plan, "runtime", None)
                if rt is not None and hasattr(rt, "exchange"):
                    rt.exchange = None

    def release(self) -> None:
        """Drop every arena (call after the graphs that captured them are destroyed), breaking each plan's ``_bound`` cycle as :meth:`drop` does:
        released arenas whose views a plan still binds stay allocated until a cyclic GC."""
        for s in list(self._sessions.values()):
            self.drop(s)
        self._sessions.clear()
