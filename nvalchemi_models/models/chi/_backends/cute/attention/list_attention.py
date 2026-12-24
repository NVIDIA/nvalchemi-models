# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused v3 LIST attention on a generated kernel CuTe DSL kernels (``cute_kernels: [list_attn]``): THE list line.

One attention layer of the list-gated model in one forward and one backward
kernel: over the compacted periodic-image list the kernels evaluate the per-image radial gate ``s_L[h] = clamp(gq_i.
(gk_j * phi(L)), +-10)`` for the 12 LIST heads, the image weights ``w_L[h] = exp(m (1 - env(d_L)) + s_L[h])``, the
log-sum-exp pair bias (hard mask ``-1e4`` where a pair has no in-window image), the EXACT per-head image-averaged
dir-value monomials ``g_ij[h]``, the dense group's capped-envelope bias on the plain distance for the 12 DENSE heads
(hard-masked beyond its learned cutoff, over the tile-pair CSR of ``tile_csr.build_tile_csr``), then the softmax,
``o = a v``, the moments ``D = a g`` and the exact ``lse``, everything times the per-atom head mask.

The RECTANGULAR contract (rows = a 128-aligned slice ``[row0, row0 + NR)`` of the ``N`` columns; ``row0 = 0, NR = N``
is the square call; graph parallelism hands the kernel this rank's owned rows):

    fwd run(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
            dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o, o32, D, lse)
    bwd run(<the same 21 inputs>, o32, lse, go, dD, dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos)

Two precision lines, one forward and one backward each:

* bf16 (default): the forward ``list_attn_fwd_bf16`` and the backward ``LIST_ATTN_BWD_BUNDLE``, bf16 MMA operands, fp32 ``o32 / D / lse``. Its
  backward is itself an autograd function (:class:`_ListFusedAttentionR7Bwd`), differentiable once more for
  gradient-force TRAINING: the double-backward kernel when one is registered (:func:`register_double_backward`), else the torch
  reference (double autograd through ``list_attention_reference``).
* six_term (``model.kernel_precision=six_term`` / :func:`set_kernel_precision`): the fp32-class REACH pair ``LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE`` /
  ``LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE`` at any shape and slot count. Its backward is the autograd
  function :class:`_ListFusedAttentionR9Bwd`, differentiable once more (rows ``[row0, row0 + NR)`` of ``N`` columns, no ``N`` cap, raw sample ids): the registered double-backward kernel, else
  the torch reference.

``model.kernel_impl=reference`` (or the tests' ``set_list_attn_reference(True)``) runs the torch reference of the same contract
(``list_attention_reference.rect_list_attention_reference``: any device, autograd) instead of the kernels.

``q / k / v (P, 24, NR|N, 128)`` (QK-normed; the kernels' operand copies are made here), ``nbr_disp (P, NR, 1024, 3)`` /
``nbr_dist (P, NR, 1024)`` fp32 / ``nbr_col (P, NR, 1024)`` int32 (live slots first, padding ``dist = 12, col = 0``);
``gq (P, NR, 12, 64)`` / ``gk (P, N, 12, 64)``; ``pos (P, N, 3)`` fp32, ``amask / sid (P, N)`` int32
(``lattice_geom.LatticeGeom``); ``params (2, 4)`` fp32 ``[cutoff, alpha, beta, m]`` of the list group and the dense
group; ``head_mask (P, NR, 24)`` fp32 0 / 1; outputs ``o32 (P, NR, 24, 128)``, ``D (P, NR, 12, 24)`` (19 monomials +
zero pad), ``lse (P, 24, NR)`` fp32. The kernels are specialised to the v3 layer shape
(``ChiSettings._validate_list_attn_kernel``). DSL only: ``nvidia-cutlass-dsl`` 4.9.x must be importable
.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph, tracing
from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
from nvalchemi_models.models.chi._kernels._operations import kernel
from nvalchemi_models.models.chi._layers.attention.capacity import (
    SLOT_GRANULE,
    ListCapacityOverflow,
    check_kernel_capacity,
    list_far,
    pad_kernel_list,
)
from nvalchemi_models.models.chi._layers.attention.state import (
    LIST_ATTN_BASIS,
    LIST_ATTN_FAR,
    LIST_ATTN_HEAD_DIM,
    LIST_ATTN_MAX_LIST_HEADS,
    LIST_ATTN_MIN_LIST_HEADS,
    LIST_ATTN_SLOTS,
    list_head_geometry_reason,
    pad_list_to_capacity,
)
from nvalchemi_models.models.chi._layers.attention.state import tile_cols_rect as _tile_cols_rect

__all__ = [
    "DISPATCH",
    "LIST_ATTN_FWD_BUNDLE",
    "LIST_ATTN_BWD_MAX_COLS",
    "LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE",
    "LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE",
    "LIST_ATTN_REACH_MAX_COLS",
    "LIST_ATTN_FWD_REACH_DENSE_MAX_COLS",
    "dense_heads_off",
    "check_list_columns",
    "list_cols_guard_applies",
    "list_cols_limit",
    "LIST_ATTN_REACH_MAX_SLOTS",
    "LIST_ATTN_CHANNELS",
    "LIST_ATTN_FAR",
    "LIST_ATTN_MIN_LIST_HEADS",
    "LIST_ATTN_MAX_LIST_HEADS",
    "list_head_geometry_reason",
    "LIST_ATTN_SLOTS",
    "fused_list_attention",
    "list_attention_inputs",
    "register_class_bundles",
    "register_double_backward",
    "pad_list_to_capacity",
    "reach_slots_for_live",
    "reach_slots_for_width",
]

# The head geometry is a PARAMETER of the kernels (module key (H, HL, C), shape-derived): H = 2 HL total heads, HL list heads =
# HL dense heads, HL % 4 == 0, HL in [LIST_ATTN_MIN_LIST_HEADS, LIST_ATTN_MAX_LIST_HEADS]. The bounds are the MINIMUM over
# the training kernels (forward <= 24, first-order backward <= 16, double backward <= 16); the constants below are the
# DEFAULT configuration (H 24 / HL 12) the tests and docs quote, not a contract.


#  HL, C), shape-derived
# from the list tensors): ``model.list_attn_capacity``, a multiple of 256 up to 1024. At the default (1024) a list wider than C
# routes to the reach pair as before; at a NARROWER C it is the overflow check: a width > C RAISES (ListCapacityOverflow).
_LIST_CAPACITY = LIST_ATTN_SLOTS


def set_list_capacity(capacity: int) -> None:
    """The list kernels' capacity C for this process (both precision lines) (``model.list_attn_capacity``; a multiple of 256 in [256, 1024])."""
    global _LIST_CAPACITY
    _LIST_CAPACITY = check_kernel_capacity(capacity)


def list_capacity() -> int:
    """The configured kernel list capacity C (default 1024)."""
    return _LIST_CAPACITY


# The list group's pair-bias floor m (``model.linear_bias_min_value``; -23 in every shipped config), set at model init. ``None`` =
# no model set it (direct callers): the double-backward kernel's safety net does not apply.
_LIST_FLOOR_MIN: float | None = None


def set_list_floor_min(m: float | None) -> None:
    """The list group's pair-bias floor m for this process (``model.linear_bias_min_value``; ``None`` = unknown)."""
    global _LIST_FLOOR_MIN
    _LIST_FLOOR_MIN = None if m is None else float(m)


def list_floor_min() -> float | None:
    """The process' list-group pair-bias floor m (``None`` = unknown)."""
    return _LIST_FLOOR_MIN


LIST_ATTN_CHANNELS = 24  # 19 monomials + 5 zero pad (== lattice_geom.dir_value_channels_padded(3))


# ------------------------------------------------------------------------------- the bf16 FORWARD
# ONE forward on the bf16 line:
# : the f3a reach forward plus the training-shape class ``mid_n_long_list``, dispatched inside the bundle. Slot
# capacity any multiple of 32 in [32, 8192], no column cap (64-bit offsets), P > 1 packs with non-monotone sample ids and empty packs,
# rectangular rows. No route, no dispatcher, no knob.
# The backward is ``LIST_ATTN_BWD_BUNDLE`` (1024 slots; the reach backward past its limits).
LIST_ATTN_FWD_BUNDLE = "list_attention_forward"
# The backward's column limit (the prep column bitmap covers ``32 * UW = 524288`` columns) and the kernels' 1024 list slots
# (``LIST_ATTN_SLOTS``): the backward's plan-time limits (:func:`check_list_bwd_limits`).
LIST_ATTN_BWD_MAX_COLS = 524288
# The six_term backward's workspace scales with the list's WIDTH (prec: P * 12 heads * rows * 1024 slots * 16 B = 96 GiB at 524288 rows, the
# the 4-rank 1M-atom gradient cell = 262144 owned rows per rank allocated 96 GiB and OOMed); above this many
# rows an unset ``model.list_slots`` is built at the live width (``list_capacity.list_auto_for_route``) instead of the kernel capacity.
# The reach forward's prep window: the per-tile column bitmap is ``UW_M = 8192`` words of 512 columns (``list_fwd_general.UW_M`` x
# ``2 ** CW_WORD_SHIFT``) for N > 1048576 columns, i.e. ``2^22`` columns of SPAN per row tile (the six_term forward carries the same
# constants, ``kernel.UW_M``). A row tile whose image columns span more (rank column count above 2^22: result 238, 18M atoms on 16
# ranks, rank 13 with 4,437,760 columns) falls to the non-union fallback, which no gate ever ran (reach was validated to
# 1,048,576 local columns, Until that
# path is gated, a column count past the window RAISES instead of running (:func:`check_list_columns`).
# Both reach forwards carry the paged union prep, so the guard is LIFTED for forward-only calls (:func:`list_cols_guard_applies`) and kept for calls with a backward.
LIST_ATTN_REACH_MAX_COLS = 2**22
#  water droplets on 4 GB300, dense heads + wide group live): the shipped default reach forward (``list_fwd_general.py`` list_pass)
# faults (illegal address) with the DENSE heads live: largest pass 6.31M key-side columns per rank (20M atoms), first fail ~6.9M
# (22M atoms; also ~9.4M), The paged-prep validation above passed 37.7M columns on CRYSTAL /
# list-only geometry (list-only crystals ran exact at 15.4M default / 11M high_precision), so the fault is not a pure column count and may move with
# geometry. Cap for dense-live calls of BOTH reach forwards: 1.5 x 2^22 (the high_precision forward passed at 6.31M, its first fail not found below
# its memory limit; the high_precision 64M droplet ran at ~6.0M), so a call past it REFUSES instead of faulting; list-only calls stay unlimited.
# Lift when the default kernel is fixed.
LIST_ATTN_FWD_REACH_DENSE_MAX_COLS = 6_291_456
LIST_ATTN_REACH_MAX_SLOTS = (
    8192  # the reach forward's tested capacity (contract: any multiple of 32 up to it)
)
LIST_ATTN_REACH_HEADROOM = (
    0.15  # the contract's auto rule from a measured live count (README: max live x 1.15)
)

_LOG = logging.getLogger(__name__)


def reach_slots_for_width(width: int) -> int:
    """The reach forward's list capacity for a list handed in ``width`` slots wide: ``width`` rounded up to the
    32-slot granule, at least 32; above :data:`LIST_ATTN_REACH_MAX_SLOTS` there is no forward (``ValueError``)."""
    w = int(width)
    if w > LIST_ATTN_REACH_MAX_SLOTS:
        raise ValueError(
            f"list_attn: an image list of {w} slots per row; the forward ({LIST_ATTN_FWD_BUNDLE}) takes at "
            f"most {LIST_ATTN_REACH_MAX_SLOTS}"
        )
    return max(SLOT_GRANULE, -(-w // SLOT_GRANULE) * SLOT_GRANULE)


def reach_slots_for_live(max_live: int, headroom: float = LIST_ATTN_REACH_HEADROOM) -> int:
    """The contract's auto capacity from a MEASURED live count (a host-side number the caller already has, e.g. the
    builder's): ``ceil(max_live * (1 + headroom))`` rounded up to 32, in ``[32, 8192]``; a live count above 8192 raises."""
    n = int(max_live)
    if n > LIST_ATTN_REACH_MAX_SLOTS:
        raise ValueError(
            f"list_attn: {n} live images in a row; the reach forward takes at most {LIST_ATTN_REACH_MAX_SLOTS}"
        )
    want = int(math.ceil(n * (1.0 + float(headroom))))
    return min(
        LIST_ATTN_REACH_MAX_SLOTS, reach_slots_for_width(min(want, LIST_ATTN_REACH_MAX_SLOTS))
    )


# Calls known to run with the dense heads dead (list-only crystals): :func:`dense_heads_off` (the graph-parallel step enters it once
# it has checked the head mask on the host). Unknown = dense (the conservative side of the cap).
_DENSE_OFF_DEPTH = 0


@contextlib.contextmanager
def dense_heads_off():
    """Declare the list-attention calls inside the block list-only (dense heads dead): :func:`list_cols_limit` lifts the
    reach forwards' dense-live cap for them. For callers that checked the head mask on the host (the graph-parallel step)."""
    global _DENSE_OFF_DEPTH
    _DENSE_OFF_DEPTH += 1
    try:
        yield
    finally:
        _DENSE_OFF_DEPTH -= 1


def list_cols_limit(precision: str, will_backward: bool, dense: bool | None = None) -> int | None:
    """The key-side column count (per rank) a call may carry, or None = no limit. The one source of the column bound for the
    model wrapper, the release pipeline and the graph-parallel planner.

    * Dense heads live (``dense`` True, or None = unknown outside :func:`dense_heads_off`): the reach forwards' cap
      :data:`LIST_ATTN_FWD_REACH_DENSE_MAX_COLS` (both precisions; the default forward faulted at ~9.4M columns on a droplet).
    * List-only (``dense`` False, or inside :func:`dense_heads_off`): no forward limit.
    * A call with a backward: also the reach backward's validated count (:data:`LIST_ATTN_BWD_REACH_MAX_COLS` for bf16,
      :data:`LIST_ATTN_BWD_SIX_TERM_MAX_COLS` for six_term), the smaller of the two applies (the call runs the forward too)."""
    if dense is None:
        dense = _DENSE_OFF_DEPTH == 0
    lims = [LIST_ATTN_FWD_REACH_DENSE_MAX_COLS] if dense else []
    if will_backward:
        lims.append(
            LIST_ATTN_BWD_SIX_TERM_MAX_COLS
            if str(precision) == "six_term"
            else LIST_ATTN_BWD_REACH_MAX_COLS
        )
    return min(lims) if lims else None


def list_cols_guard_applies(precision: str, will_backward: bool) -> bool:
    """Whether a column limit applies to a call (:func:`list_cols_limit` is not None)."""
    return list_cols_limit(precision, will_backward) is not None


def check_list_columns(n_cols: int, where: str = "list_attn", limit: int | None = None) -> None:
    """Refuse a list-attention call whose key-side column count passes ``limit`` (default the old 2^22 prep window,
    ``LIST_ATTN_REACH_MAX_COLS``; the wrapper passes :func:`list_cols_limit`). Raises ``NotImplementedError`` (never a silent NaN or a
    fault); use more graph-parallel ranks so every rank holds at most ``limit`` local columns, or run the call without gradients."""
    lim = LIST_ATTN_REACH_MAX_COLS if limit is None else int(limit)
    if int(n_cols) > lim:
        raise NotImplementedError(
            f"{where}: {int(n_cols)} key-side columns on this rank, past the {lim} the list-attention call is validated for "
            "(dense heads live: the reach forwards' cap; a call with a backward: the reach backward's validated count); "
            ""
            "use more graph-parallel ranks so every rank holds at most that many local columns, or run the call "
            "without gradients"
        )


def _will_backward(*tensors) -> bool:
    """Whether autograd will run a backward through this call (host-side: grad mode + ``requires_grad``)."""
    return torch.is_grad_enabled() and any(torch.is_tensor(t) and t.requires_grad for t in tensors)


# Host-side route counter of :func:`fused_list_attention`: one increment per call at Python dispatch time, keyed by the route
# (``bf16`` / ``six_term``: the kernel line; ``reference``: the torch reference of the contract). CUDA-graph replays do not re-enter Python, so under graphs it counts captures.
# Read by the tests.
DISPATCH: collections.Counter[str] = collections.Counter()


# Operand warnings of :func:`_strided_operand` / :func:`_six_term_operand`, once per operand name.
_OPERAND_WARNED: set[str] = set()

# The ONE backward of the bf16 line: The bf16 BACKWARD: ONE kernel for every shape -- square and rectangular rows, any
# column count up to ``LIST_ATTN_BWD_REACH_MAX_COLS``, any slot capacity up to ``LIST_ATTN_REACH_MAX_SLOTS`` -- with no
# route switch. Same signature as the bwd_full; it writes EVERY output cell itself (no zero-prefilled buffers assumed).
# The forward runs 0.6-0.7x the speed on large rows and is not installed.
LIST_ATTN_BWD_BUNDLE = "list_attention_backward"
#  Probe cols_scale_bwd_probe.py: parity vs the fp64 smooth reference, no time cliff,
# exact-bounds memcheck clean): the bf16 backward to 16,777,184 columns (past 16,777,215 the wrapper's Int32 head-stride guard raises: N * 128
# elements must stay below 2^31), the six_term reach backward to 8,388,608 (16.8M does not fit a B300: fp32 k / v / dk / dv are 64 GiB each). A call
# with a backward past its count REFUSES at plan time (a crash must never be reachable silently).
LIST_ATTN_BWD_REACH_MAX_COLS = 16_777_184
LIST_ATTN_BWD_SIX_TERM_MAX_COLS = 8_388_608


def check_list_bwd_limits(n_cols: int, slots: int) -> None:
    """Host-side refusal of a bf16 backward call no kernel takes: more than ``LIST_ATTN_REACH_MAX_SLOTS`` list slots per row (``ValueError``) or
    more than ``LIST_ATTN_BWD_REACH_MAX_COLS`` key-side columns on this rank (``NotImplementedError``)."""
    if int(slots) > LIST_ATTN_REACH_MAX_SLOTS:
        raise ValueError(
            f"list_attn backward: {int(slots)} list slots per row; no backward takes more than {LIST_ATTN_REACH_MAX_SLOTS}"
        )
    if int(n_cols) > LIST_ATTN_BWD_REACH_MAX_COLS:
        raise NotImplementedError(
            f"list_attn backward: {int(n_cols)} key-side columns on this rank; the bf16 backward ({LIST_ATTN_BWD_BUNDLE}) is "
            f"validated up to {LIST_ATTN_BWD_REACH_MAX_COLS} columns; run this call without gradients (inference, direct "
            f"heads) or use more graph-parallel ranks so every rank holds at most {LIST_ATTN_BWD_REACH_MAX_COLS} local columns"
        )


# The DOUBLE BACKWARD of the path (gradient-force training: the force loss differentiates the forces, which come out
# of the backward):
# hds1r29aqs1c912bkkscpzh88g). Any geometry: square or rectangular rows (``row0``), any N (row-chunked inside its ``run``), so
# like the six_term line the wrapper no longer gates on the call's shape.
@dataclass(frozen=True)
class DoubleBackwardKernel:
    """The double-backward kernel of one precision line, registered by the training package (process-wide).

    ``launch(args, row0, dd)`` returns the ten second-order outputs (called at run time, never while tracing); ``impl(device, hl)``
    says ``"kernel"`` or ``"reference"`` for one call; ``check(nbr_dist)`` raises when the call is outside the kernel's contract.
    """

    launch: Callable[[tuple, int, tuple], tuple]
    impl: Callable[[torch.device, int | None], str]
    check: Callable[[Tensor], None]


# precision line ("bf16" / "six_term") -> its registered double-backward kernel; nothing registered = the torch reference
_DOUBLE_BACKWARD: dict[str, DoubleBackwardKernel | None] = {"bf16": None, "six_term": None}


def register_double_backward(precision: str, kernel_: DoubleBackwardKernel | None) -> None:
    """Register (or, with ``None``, remove) the double-backward kernel of a precision line for this process."""
    if precision not in _DOUBLE_BACKWARD:
        raise ValueError(f"precision must be one of {tuple(_DOUBLE_BACKWARD)}, got {precision!r}")
    _DOUBLE_BACKWARD[precision] = kernel_


def _check_dbl_width(precision: str, nbr_dist: Tensor) -> None:
    """The registered kernel's contract check on a double-backward call (nothing registered: the torch reference, which has no width limit)."""
    reg = _DOUBLE_BACKWARD[precision]
    if reg is not None:
        reg.check(nbr_dist)


# Operand / buffer dtypes of the bf16 path: bf16 MMA operands, go and dq / dk / dv (``_BF16_LINE_ACT``), fp32 for the
# rest (``_BF16_LINE_F32``). Production never changes them; the CPU plumbing tests (``test_list_attn_dbl_bwd.py``)
# swap both for fp64 with reference-math stand-ins of the three bundles, so the wrapper's first AND second derivatives can
# be checked against the torch reference at fp64 precision.
_BF16_LINE_ACT = torch.bfloat16
_BF16_LINE_F32 = torch.float32


# The kernel PRECISION: ``bf16`` = the forward / backward; ``six_term`` = the fp32-class TWINS of the contract -- fp32 q /
# k / v / gq / gk / go / dq / dk / dv, six-term six_term contractions; One forward and one backward (and one double
# backward) per precision line.
KERNEL_PRECISIONS = ("bf16", "six_term")
_PRECISION = "bf16"
# The six_term line's pair: the REACH forward and
# backward, at every shape and slot count.
LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE = "list_attention_forward_high_precision"
LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE = "list_attention_backward_high_precision"
# The DOUBLE BACKWARD of the six_term line (gradient-force training at fp32-class precision;
# 64 REPLACE): the ONE six_term dbl bundle.
# Rectangular rows ``[row0, row0 + NR)`` of ``N`` columns, no size cap, raw sample ids (no relabel), every geometry: under
# fp32 operand / buffer dtype of the six_term path; the CPU plumbing tests swap it for fp64 (as ``_BF16_LINE_F32``).
_SIX_TERM_F32 = torch.float32


def kernel_precision() -> str:
    """The list-attention (and mega-layer) kernel precision of this process: ``bf16`` or ``six_term``."""
    return _PRECISION


def check_kernel_precision(precision: str) -> str:
    """The normalised precision line name; ``ValueError`` outside :data:`KERNEL_PRECISIONS`."""
    precision = str(precision).strip().lower()
    if precision not in KERNEL_PRECISIONS:
        raise ValueError(f"kernel_precision must be one of {KERNEL_PRECISIONS}, got {precision!r}")
    return precision


def set_kernel_precision(precision: str) -> None:
    """Select the kernel precision for this process (the model init applies ``model.kernel_precision``)."""
    global _PRECISION
    _PRECISION = check_kernel_precision(precision)


def _six_term_operand(x: Tensor, name: str) -> Tensor:
    """fp32 view of ``x`` in ITS layout for the kernels (unit last-dim stride, other strides multiples of 4
    fp32 elements = 16 bytes, 16-byte base); a bf16 operand is widened (exactly) to fp32, a layout outside the contract
    gets ONE contiguous copy per call, warned once per operand."""
    if x.dtype != _SIX_TERM_F32:
        x = x.to(_SIX_TERM_F32)
    st = x.stride()
    if st[-1] != 1 or any(s % 4 for s in st[:-1]) or _misaligned(x):
        if name not in _OPERAND_WARNED:
            _OPERAND_WARNED.add(name)
            warnings.warn(
                f"list_attn six_term: {name} strides {tuple(st)} are outside the kernel contract (unit last dim, multiples "
                "of 4 elements elsewhere, 16-byte base); copying it contiguous on every call",
                stacklevel=3,
            )
        x = x.contiguous()
    return x


def _six_term_f32(x: Tensor) -> Tensor:
    """:func:`_f32_contig` at the six_term path's fp32 dtype (``_SIX_TERM_F32``)."""
    return x if (x.dtype == _SIX_TERM_F32 and x.is_contiguous()) else _cast_contig(x, _SIX_TERM_F32)


# Torch REFERENCE of the contract instead of the kernels (``list_attention_reference``: gather form, any device, autograd):
# ``model.kernel_impl=reference`` (every kernel's reference) or, for this module alone, :func:`set_list_attn_reference`
# (the tests' private hook: the graph-parallel decomposition's CPU / gloo tests run the whole model path through it).
_REFERENCE = False


def _reference_route(precision: str | None = None) -> bool:
    """The switches themselves: ``_REFERENCE`` or ``kernel_impl=reference``. :func:`fused_list_attention` reads this,
    not :func:`list_attn_reference`, so the plumbing tests can patch the latter (the model's CPU / fp64 routing onto
    this function) while the function still runs the kernel path on stand-in bundles."""
    if _REFERENCE:
        return True
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    if kernel_impl() == "reference":
        return True
    return _unsupported_gpu(precision)


# the bundles canonical execution (``fused_list_attention``) can launch: the bf16 line's backward and forward, and the six_term (high-precision) line's reach pair.
# ONE process-wide decision covers both precision lines (``_reference_route`` is read before the precision split), so the set is the union.
CANONICAL_BF16_BUNDLES = (
    LIST_ATTN_BWD_BUNDLE,
    LIST_ATTN_FWD_BUNDLE,
)
CANONICAL_SIX_TERM_BUNDLES = (
    LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE,
    LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE,
)
CANONICAL_BUNDLES = CANONICAL_BF16_BUNDLES + CANONICAL_SIX_TERM_BUNDLES
_LOGGED_UNSUPPORTED = False
# the process-wide decision of :func:`_unsupported_gpu`, once a CUDA process has made it
_UNSUPPORTED_DECIDED: list[bool] = []


# the process-wide decision of :func:`_hopper_pair_serves`, per precision line (one GPU architecture)
_HOPPER_PAIR: dict[str, bool] = {}
# the (major, minor) capabilities the sm_80 / sm_90 ports were gated on (A100, H100 / H200); sm_86 / sm_89 stay on the torch reference
_HA_SERVED_CAPS = frozenset({(8, 0), (9, 0)})
# the bundle SET each precision line needs on sm_90 / sm_80 (per class, all or nothing): fwd + bwd, and the double backward once
# training registers it (:func:`register_class_bundles`), so a gradient model never runs native fwd / bwd next to a torch double backward
_HA_CLASS_SETS: dict[str, tuple[str, ...]] = {
    "six_term": (
        LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE,
        LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE,
    ),
    "bf16": (LIST_ATTN_FWD_BUNDLE, LIST_ATTN_BWD_BUNDLE),
}


def register_class_bundles(line: str, names: tuple[str, ...]) -> None:
    """Add bundles (the training package's double backwards) to the set a precision line needs on sm_90 / sm_80 and to the
    bundles canonical execution can launch. Process-wide; names already present are not repeated."""
    global CANONICAL_BUNDLES
    if line not in _HA_CLASS_SETS:
        raise ValueError(f"line must be one of {tuple(_HA_CLASS_SETS)}, got {line!r}")
    _HA_CLASS_SETS[line] += tuple(n for n in names if n not in _HA_CLASS_SETS[line])
    CANONICAL_BUNDLES += tuple(n for n in names if n not in CANONICAL_BUNDLES)
    _HOPPER_PAIR.pop(line, None)
    _UNSUPPORTED_DECIDED.clear()


def _hopper_pair_serves(precision: str | None = None) -> bool:
    """Whether this process runs on a compute-capability 9.x or 8.x GPU where EVERY bundle of the precision line's set
        (:data:`_HA_CLASS_SETS`: fwd and bwd, plus the double backward once registered) loads; the split is per class
    : the high-precision line needs only the x6 set (reach fwd / bwd + the six_term double backward), the default line only the
        default set (the fwd, the and reach bwds, the high_precision fwd passes the training capacities (A set with a bundle that does not
        load (e.g. the default line's Blackwell-only backwards today) keeps the torch reference for that line."""
    line = _PRECISION if precision is None else precision
    if line in _HOPPER_PAIR:
        return _HOPPER_PAIR[line]
    if not torch.cuda.is_available():
        return False
    try:
        ok = (
            line in _HA_CLASS_SETS and tuple(torch.cuda.get_device_capability()) in _HA_SERVED_CAPS
        )  # exact: Ada (8, 9) shares the sm_80 entry by major but was never gated
        if ok:
            for name in _HA_CLASS_SETS[line]:
                kernel(name)
    except Exception:  # noqa: BLE001 -- any load failure keeps the torch reference
        ok = False
    _HOPPER_PAIR[line] = ok
    return ok


def _unsupported_gpu(precision: str | None = None) -> bool:
    """``kernel_impl=auto`` on a GPU the bundles do not run on (sm_86 / sm_89 / sm_120...): in TRAINING
    (``route_report.set_torch_fallback_allowed``) the torch reference serves with a one-line log; anywhere else the typed
    ``registry.KernelUnavailable``. Decided by the bundle loader itself (``kernel`` raises its "Blackwell"
    device error), so stand-in bundles patched into ``kernel`` (the plumbing tests) and every Blackwell / CPU-only run are unchanged. The six_term
    or default line on a cc-9 / cc-8 device whose whole bundle set loads is served natively (:func:`_hopper_pair_serves`, per class)."""
    global _LOGGED_UNSUPPORTED
    if _hopper_pair_serves(precision):
        return False
    # decided once per process (one GPU architecture): cheap and traceable on every later call, read before any CUDA query
    if _UNSUPPORTED_DECIDED:
        return _UNSUPPORTED_DECIDED[0]
    if not torch.cuda.is_available():
        return False
    try:
        # EVERY bundle canonical execution can launch must load on this GPU: the forward, the backward and, once training registers it, the double
        # backward of the gradient heads are arch-fronted separately, and a half-served set would launch one bundle and raise from another.
        for bundle in CANONICAL_BUNDLES:
            kernel(bundle)
    except RuntimeError as e:
        if "Blackwell" not in str(e):
            return False
    except Exception:  # noqa: BLE001 -- a missing DSL / load failure keeps its own error path
        return False
    else:
        _UNSUPPORTED_DECIDED.append(False)
        return False
    from nvalchemi_models.models.chi._kernels._operations import refuse_unavailable

    # no eager fallback: on a CUDA GPU without the bundle set the torch reference serves only an explicit reference run
    # (kernel_impl=reference) or training (route_report.set_torch_fallback_allowed); otherwise the typed KernelUnavailable
    refuse_unavailable(
        "list attention (canonical execution)",
        "the list-attention kernel bundles do not load on this GPU",
    )
    _UNSUPPORTED_DECIDED.append(True)
    if not _LOGGED_UNSUPPORTED:
        _LOGGED_UNSUPPORTED = True
        cap = torch.cuda.get_device_capability()
        _LOG.info(
            "list attention: no kernel for sm_%d%d, running the torch reference", cap[0], cap[1]
        )
    return True


def list_attn_reference(kernel_precision: str | None = None) -> bool:
    """Whether the list attention runs the torch reference (``list_attention_reference``) instead of the kernels (``kernel_precision``: the calling model's line, default the process one)."""
    return _reference_route(kernel_precision)


def set_list_attn_reference(on: bool) -> None:
    """Tests: route the list attention to the torch reference (and nothing else; ``kernel_impl=reference`` routes every
    kernel)."""
    global _REFERENCE
    _REFERENCE = bool(on)


def _strided_operand(x: Tensor, name: str, dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """bf16 view of ``x`` in ITS layout for the bf16 kernels (unit last-dim stride, other strides multiples of 8
    elements, 16-byte base). A dtype cast keeps the layout of a dense tensor (a slice of a bigger buffer comes back
    contiguous); a layout outside the contract gets ONE contiguous copy per call, warned once per operand."""
    if x.dtype != dtype:
        x = x.to(dtype)
    st = x.stride()
    if st[-1] != 1 or any(s % 8 for s in st[:-1]) or _misaligned(x):
        if name not in _OPERAND_WARNED:
            _OPERAND_WARNED.add(name)
            warnings.warn(
                f"list_attn: {name} strides {tuple(st)} are outside the kernel contract (unit last dim, multiples "
                "of 8 elements elsewhere, 16-byte base); copying it contiguous on every call",
                stacklevel=3,
            )
        x = x.contiguous()
    return x


def _misaligned(x: Tensor) -> bool:
    """A base off the kernels' 16 bytes. Unknowable while tracing (fake tensors): the compiled graph's launch re-checks
    the real buffers (``opaque.OpaqueKernel``)."""
    if tracing(x):
        return False
    while torch._C._functorch.is_functorch_wrapped_tensor(
        x
    ):  # torch.func (the eager vjp split): the wrapped value
        x = torch._C._functorch.get_unwrapped(x)
    return x.data_ptr() % 16 != 0


def _cast_contig(x: Tensor, dtype: torch.dtype) -> Tensor:
    """``x.to(dtype).contiguous()`` in one kernel at most: a dtype change copies straight into the contiguous layout; a
    same-dtype tensor is only made contiguous (``.to`` would return a stride-0 / transposed one as is)."""
    return (
        x.contiguous() if x.dtype == dtype else x.to(dtype, memory_format=torch.contiguous_format)
    )


def _i32c(x: Tensor) -> Tensor:
    """``x.to(int32).contiguous()`` as one kernel at most (nothing for a contiguous int32 tensor)."""
    return x if (x.dtype == torch.int32 and x.is_contiguous()) else _cast_contig(x, torch.int32)


def _f32_contig(x: Tensor) -> Tensor:
    return x if (x.dtype == torch.float32 and x.is_contiguous()) else _cast_contig(x, torch.float32)


def _bf16_line_operand(x: Tensor, name: str) -> Tensor:
    """:func:`_strided_operand` at the bf16 line's operand dtype (``_BF16_LINE_ACT``)."""
    return _strided_operand(x, name, _BF16_LINE_ACT)


def _bf16_line_f32(x: Tensor) -> Tensor:
    """:func:`_f32_contig` at the path's fp32 dtype (``_BF16_LINE_F32``)."""
    return (
        x if (x.dtype == _BF16_LINE_F32 and x.is_contiguous()) else _cast_contig(x, _BF16_LINE_F32)
    )


def _list_1024(
    nbr_disp: Tensor,
    nbr_dist: Tensor,
    nbr_col: Tensor,
    own_row0: int | None,
    dtype: torch.dtype,
    capacity: int = LIST_ATTN_SLOTS,
) -> tuple[Tensor, Tensor, Tensor]:
    """The 1024-slot list (forward, the backward, six_term, reference): a narrow list padded by
    :func:`list_capacity.pad_kernel_list` (dead slots on the row's own column ``own_row0 + r`` under the halo exchange,
    else column 0; its backward hands back the narrow slots' gradient as its own buffer), then cast to the kernels'
    layout. A list already 1024 wide passes through; a wider one raises (:func:`pad_list_to_capacity`)."""
    if int(nbr_dist.shape[-1]) > capacity and capacity < LIST_ATTN_SLOTS:
        raise ListCapacityOverflow(
            f"list_attn: the image list is {int(nbr_dist.shape[-1])} slots wide, wider than the configured kernel capacity "
            f"C = {capacity} (model.list_attn_capacity); build the list at <= {capacity} slots (model.list_slots) or raise C"
        )
    if int(nbr_dist.shape[-1]) < capacity:
        nbr_disp, nbr_dist, nbr_col = pad_kernel_list(
            nbr_disp, nbr_dist, nbr_col, capacity, far=LIST_ATTN_FAR, own_row0=own_row0
        )
    return pad_list_to_capacity(nbr_disp, nbr_dist, nbr_col, capacity, dtype=dtype)


def list_attention_inputs(
    lattice: LatticeGeom, head_mask: Tensor | None, num_heads: int
) -> tuple[Tensor, ...]:
    """``(pos, cell, inv, pbc, amask, sid, head_mask)`` in the kernels' dtype / layout. The head mask is zeroed
    on padding atoms (``amask == 0``) -- a kernel invariant, and what keeps a padding row's outputs at 0."""
    p_, n_ = lattice.amask.shape
    amask = lattice.amask.to(torch.int32).contiguous()
    if head_mask is None:
        hm = amask.to(torch.float32).unsqueeze(-1).expand(p_, n_, num_heads).contiguous()
    else:
        hm = (_f32_contig(head_mask) * amask.to(torch.float32).unsqueeze(-1)).contiguous()
    return (
        _f32_contig(lattice.pos),
        _f32_contig(lattice.cell),
        _f32_contig(lattice.inv),
        _f32_contig(lattice.pbc),
        amask,
        lattice.sid.to(torch.int32).contiguous(),
        hm,
    )


# ------------------------------------------------------------------------------------------------ the kernel launches
# One launcher per bundle call, each an :class:`opaque.OpaqueKernel`: called directly in eager (the code below is the
# launch exactly as the autograd functions always made it), a ``torch.library`` custom op with a shape-only fake while
# ``torch.compile`` traces the functions (a compiled force-vjp split of gradient-force training).


def _fwd_buffers(
    q: Tensor, gq: Tensor, bundle: str, zero: bool = False
) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
    """``(o, o32, D, lse)`` (``o`` None on the six_term reach route) output buffers of one forward bundle call (uninitialised; also the fake's outputs)."""
    P, H, NR, DH = q.shape
    HL, dev = gq.shape[2], q.device
    six_term = bundle == LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE
    f32 = _SIX_TERM_F32 if six_term else _BF16_LINE_F32
    # the six_term reach forward's dead dense heads must read as exact zeros whatever the kernel's schedule did:
    # zero-filled on that route, in the real launch only (the fake's buffers are shapes)
    alloc = torch.zeros if (zero and bundle == LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE) else torch.empty
    # the six_term REACH forward has no bf16 ``o``: ``o`` is None
    o = (
        None
        if bundle == LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE
        else alloc((P, NR, H, DH), dtype=torch.bfloat16 if six_term else _BF16_LINE_ACT, device=dev)
    )
    o32 = alloc((P, NR, H, DH), dtype=f32, device=dev)
    D = torch.empty((P, NR, HL, LIST_ATTN_CHANNELS), dtype=f32, device=dev)
    lse = alloc((P, H, NR), dtype=f32, device=dev)
    return o, o32, D, lse


def _fwd_launch(
    q: Tensor, k: Tensor, v: Tensor, nbr_disp: Tensor, nbr_dist: Tensor, nbr_col: Tensor, gq: Tensor, gk: Tensor,
    pos: Tensor, amask: Tensor, sid: Tensor, params: Tensor, head_mask: Tensor, scale: float, list_cutoff: float,
    dv_cubic_scale: float, tile_rowptr: Tensor, tile_cols: Tensor, row0: int, bundle: str,
) -> tuple[Tensor, Tensor, Tensor]:  # fmt: skip
    """One forward bundle call (``bundle``: the bf16 forward or the six_term forward) on operands already in the kernels'
    layout: ``(o32, D, lse)``. Both contracts take the never-read ``gen_code`` before the outputs."""
    o, o32, D, lse = _fwd_buffers(q, gq, bundle, zero=True)
    args = (
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, float(scale),
        float(list_cutoff), float(dv_cubic_scale), 0, 0, tile_rowptr, tile_cols, int(row0),
    )  # fmt: skip
    if o is None:  # the six_term reach forward: no bf16 ``o``
        gen_code = torch.zeros((1, 1), dtype=torch.int32, device=q.device)
        kernel(bundle, q.device).run(*args, gen_code, o32, D, lse)
    else:
        gen_code = torch.zeros(
            (1, 1), dtype=torch.int32, device=q.device
        )  # the contract's bookkeeping: never read
        kernel(bundle, q.device).run(*args, gen_code, o, o32, D, lse)
    return o32, D, lse


def _fwd_fake(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
              dv_cubic_scale, tile_rowptr, tile_cols, row0, bundle):  # fmt: skip
    return _fwd_buffers(q, gq, bundle)[1:]


_FWD = OpaqueKernel("list_attn_fwd", _fwd_launch, _fwd_fake)


def _bwd_buffers(
    q: Tensor, k: Tensor, gq: Tensor, nbr_dist: Tensor, precision: str, v: Tensor | None = None
) -> tuple[Tensor, ...]:
    """``(dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos)`` output buffers of one backward bundle call: the bf16 backward writes every cell of
    them itself (``torch.empty``); the six_term line is always on the reach pair (which does not: zero-filled), fp32 and contiguous."""
    P, H, NR, DH = q.shape
    N, HL, C, dev = k.shape[2], gq.shape[2], nbr_dist.shape[2], q.device
    if precision == "six_term":
        z = partial(torch.zeros, dtype=_SIX_TERM_F32, device=dev)
        return (
            z((P, H, NR, DH)), z((P, H, N, DH)), z((P, H, N, DH)), z((P, NR, HL, LIST_ATTN_BASIS)),
            z((P, N, HL, LIST_ATTN_BASIS)), z((P, 2, 3)), z((P, NR, C, 3)), z((P, N, 3)),
        )  # fmt: skip
    alloc = torch.empty
    dq = alloc((P, H, NR, DH), dtype=_BF16_LINE_ACT, device=dev)
    dk = alloc((P, H, N, DH), dtype=_BF16_LINE_ACT, device=dev)
    dv = alloc((P, H, N, DH), dtype=_BF16_LINE_ACT, device=dev)
    dgq = alloc((P, NR, HL, LIST_ATTN_BASIS), dtype=_BF16_LINE_F32, device=dev)
    dgk = alloc((P, N, HL, LIST_ATTN_BASIS), dtype=_BF16_LINE_F32, device=dev)
    dparams = alloc((P, 2, 3), dtype=_BF16_LINE_F32, device=dev)
    d_nbr_disp = alloc((P, NR, C, 3), dtype=_BF16_LINE_F32, device=dev)
    dpos = alloc((P, N, 3), dtype=_BF16_LINE_F32, device=dev)
    return dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos


def _bwd_launch(
    q: Tensor, k: Tensor, v: Tensor, nbr_disp: Tensor, nbr_dist: Tensor, nbr_col: Tensor, gq: Tensor, gk: Tensor,
    pos: Tensor, amask: Tensor, sid: Tensor, params: Tensor, head_mask: Tensor, scale: float, list_cutoff: float,
    dv_cubic_scale: float, want_geom: int, want_params: int, tile_rowptr: Tensor, tile_cols: Tensor, row0: int,
    o32: Tensor, lse: Tensor, go: Tensor, gD: Tensor, precision: str, route: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:  # fmt: skip
    """One backward bundle call (``precision``: the bf16 ``LIST_ATTN_BWD_BUNDLE`` -- one kernel for every shape -- or the six_term line's reach
    backward ``LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE``; both take raw sample ids) on the cotangents in the kernels' layout (``route`` is kept
    for the saved-context plumbing)."""
    if precision != "six_term":
        check_list_bwd_limits(int(k.shape[2]), int(nbr_dist.shape[2]))
    outs = _bwd_buffers(q, k, gq, nbr_dist, precision, v=v)
    bundle = (
        LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE if precision == "six_term" else LIST_ATTN_BWD_BUNDLE
    )
    kernel(bundle, q.device).run(
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, gD, *outs,
    )  # fmt: skip
    return outs


def _bwd_fake(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
              dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, gD, precision, route):  # fmt: skip
    P, H, NR, DH = q.shape
    N, HL, C = k.shape[2], gq.shape[2], nbr_dist.shape[2]
    f32 = _SIX_TERM_F32 if precision == "six_term" else _BF16_LINE_F32
    act = _SIX_TERM_F32 if precision == "six_term" else _BF16_LINE_ACT
    e = q.new_empty
    dq, dk, dv = (
        e((P, H, NR, DH), dtype=act),
        e((P, H, N, DH), dtype=act),
        e((P, H, N, DH), dtype=act),
    )
    return (
        dq, dk, dv,
        e((P, NR, HL, LIST_ATTN_BASIS), dtype=f32), e((P, N, HL, LIST_ATTN_BASIS), dtype=f32), e((P, 2, 3), dtype=f32),
        e((P, NR, C, 3), dtype=f32), e((P, N, 3), dtype=f32),
    )  # fmt: skip


_BWD = OpaqueKernel("list_attn_bwd", _bwd_launch, _bwd_fake)


def _dbl_launch(
    q: Tensor, k: Tensor, v: Tensor, nbr_disp: Tensor, nbr_dist: Tensor, nbr_col: Tensor, gq: Tensor, gk: Tensor,
    pos: Tensor, amask: Tensor, sid: Tensor, params: Tensor, head_mask: Tensor, scale: float, list_cutoff: float,
    dv_cubic_scale: float, want_geom: int, want_params: int, tile_rowptr: Tensor, tile_cols: Tensor, o32: Tensor,
    lse: Tensor, go: Tensor, gD: Tensor, dd_q: Tensor, dd_k: Tensor, dd_v: Tensor, dd_gq: Tensor, dd_gk: Tensor,
    dd_params: Tensor, dd_nbr_disp: Tensor, dd_pos: Tensor, row0: int, precision: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:  # fmt: skip
    """One registered double-backward kernel call (``precision``: ``bf16`` or ``six_term``): the ten second-order outputs."""
    args = (
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, o32, lse, go, gD,
    )  # fmt: skip
    dd = (dd_q, dd_k, dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos)
    reg = _DOUBLE_BACKWARD[precision]
    if reg is None:
        raise RuntimeError(
            f"list_attn double backward: no kernel is registered for the {precision} line"
        )
    return reg.launch(args, row0, dd)


def _dbl_fake(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
              dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, o32, lse, go, gD, dd_q, dd_k, dd_v,
              dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos, row0, precision):  # fmt: skip
    P, H, NR, DH = q.shape
    N, HL, C = k.shape[2], gq.shape[2], nbr_dist.shape[2]
    f32 = _SIX_TERM_F32 if precision == "six_term" else _BF16_LINE_F32
    e = q.new_empty
    return (
        e((P, H, NR, DH), dtype=f32), e((P, H, N, DH), dtype=f32), e((P, H, N, DH), dtype=f32),
        e((P, NR, HL, LIST_ATTN_BASIS), dtype=f32), e((P, N, HL, LIST_ATTN_BASIS), dtype=f32), e((P, 2, 3), dtype=f32),
        e((P, NR, C, 3), dtype=f32), e((P, N, 3), dtype=f32), e((P, NR, H, DH), dtype=f32),
        e((P, NR, HL, LIST_ATTN_CHANNELS), dtype=f32),
    )  # fmt: skip


_DBL_LAUNCH = OpaqueKernel("list_attn_dbl_bwd", _dbl_launch, _dbl_fake)


def _second_order(args: tuple, dd: tuple, row0: int, precision: str, impl: str) -> tuple:
    """The ten second-order outputs: the double-backward bundle, or the torch reference's HVP (``impl``)."""
    if impl == "kernel":
        return _DBL_LAUNCH(*args, *dd, int(row0), precision)
    if tracing(*args):
        raise NotImplementedError(
            "list_attn double backward: the torch-reference double backward is not traceable; a traced force backward needs "
            "the double-backward kernel (register one), or run the split eagerly"
        )
    if precision == "six_term":
        return _dbl_bwd_reference(args, dd, row0, out_dtype=_SIX_TERM_F32, round_bf16=False)
    return _dbl_bwd_reference(args, dd, row0)


def _pad_shadows(rest: tuple) -> tuple:
    """The optional shadow operands ``qb .. gkb`` of an ``apply`` call (absent ones None)."""
    sh = tuple(rest[:5])
    return sh + (None,) * (5 - len(sh))


def _operands(xs: tuple, shadows: tuple, cast) -> tuple[tuple, tuple]:
    """The kernels' operand copies of ``q / k / v / gq / gk`` (the shadow where given, else ``cast``) and which of them
    are copies made here (no autograd history for a double backward)."""
    ops, copied = [], []
    for (name, x), sh in zip(
        zip(("q", "k", "v", "gq", "gk"), xs, strict=True), shadows, strict=True
    ):
        op = cast(x, name) if sh is None else sh
        ops.append(op)
        copied.append(sh is None and op is not x)
    return tuple(ops), tuple(copied)


class _ListFusedAttentionR7(torch.autograd.Function):
    """The rows are ``[row0, row0 + NR)`` of the ``N`` columns. ``q (P, H, NR, DH)``, ``gq``,
    the image list, ``head_mask`` and ``tile_rowptr`` (over the ``ceil(NR / 128)`` row tiles) are the rows'; ``k / v / gk /
    pos / amask / sid`` are every column's. Returns ``(o32, D, lse)`` with ``NR`` rows. The backward runs the rectangular
    ``bwd_full`` bundle ``LIST_ATTN_BWD_BUNDLE``
    -- the GEOMETRY gradients ``d_nbr_disp`` / ``dpos`` (``want_geom``) feed the gradient heads' forces; under graph
    parallelism the column partials are summed by the key side's reduce-scatter adjoint and by the heads' all-reduce of
    dpos. The backward is the autograd function :class:`_ListFusedAttentionR7Bwd`, so it is differentiable once more (the
    force loss of gradient-force TRAINING); a first-order backward runs exactly the call.

    SHADOW operands ``qb / kb / vb / gqb / gkb`` (optional trailing inputs, :func:`fused_list_attention` passes them): the
    kernel-dtype copies of ``q / k / v / gq / gk`` made by the CALLER under autograd. The function computes with them and
    saves them, so a double backward reaches ``q ... gk`` through the caller's casts; the first-order gradients are still
    returned for ``q ... gk`` themselves (the shadows get none), so ``dgq / dgk`` stay fp32 and every first-order gradient
    is bitwise what it was. Without shadows the copies are made here (no autograd history): fine for first order, and a
    double backward that would need them raises instead of silently dropping their second-order terms."""

    @staticmethod
    def forward(
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, tile_rowptr, tile_cols, row0, qb=None, kb=None, vb=None, gqb=None, gkb=None,
    ):  # fmt: skip
        (qb, kb, vb, gqb, gkb), _ = _operands(
            (q, k, v, gq, gk), (qb, kb, vb, gqb, gkb), _bf16_line_operand
        )
        tile_cols = _tile_cols_rect(tile_cols, q.shape[2], k.shape[2])  #  TR * T) strictly
        return _FWD(
            qb, kb, vb, nbr_disp, nbr_dist, nbr_col, gqb, gkb, pos, amask, sid, _bf16_line_f32(params), head_mask, float(scale), float(list_cutoff),
            float(dv_cubic_scale), _i32c(tile_rowptr), _i32c(tile_cols),
            int(row0), LIST_ATTN_FWD_BUNDLE,
        )  # fmt: skip

    @staticmethod
    def setup_context(ctx, inputs, output):
        # the setup_context form (functorch / the compiled vjp split): the operand copies the forward launched with are
        # rebuilt here -- no-ops for the shadows fused_list_attention passes and for operands already in the layout
        (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
         dv_cubic_scale, tile_rowptr, tile_cols, row0, *rest) = inputs  # fmt: skip
        (qb, kb, vb, gqb, gkb), copied = _operands(
            (q, k, v, gq, gk), _pad_shadows(rest), _bf16_line_operand
        )
        ctx.copied_ops = copied
        tile_cols = _tile_cols_rect(tile_cols, q.shape[2], k.shape[2])
        o32, _D, lse = output
        ctx.scalars = (float(scale), float(list_cutoff), float(dv_cubic_scale), int(row0))
        ctx.save_for_backward(
            qb, kb, vb, nbr_disp, nbr_dist, nbr_col, gqb, gkb, pos, amask, sid, _bf16_line_f32(params), head_mask,
            _i32c(tile_rowptr), _i32c(tile_cols), o32, lse,
        )  # fmt: skip

    @staticmethod
    def backward(ctx, go, gD, glse):  # type: ignore[override]
        # ``ctx`` may be the mega path's ``_SavedCtx`` (``saved_tensors`` / ``scalars`` / ``needs_input_grad`` only)
        need = ctx.needs_input_grad
        if (
            torch.is_grad_enabled()
        ):  # create_graph: the caller will differentiate these gradients again
            _check_dbl_width("bf16", ctx.saved_tensors[4])  # nbr_dist
            names, idx = ("q", "k", "v", "gq", "gk"), (0, 1, 2, 6, 7)
            lost = [
                n
                for n, c, i in zip(names, getattr(ctx, "copied_ops", ()), idx, strict=False)
                if c and need[i]
            ]
            if lost:
                raise NotImplementedError(
                    f"list_attn double backward: {lost} reached the kernel as copies made inside the autograd "
                    "function (no autograd history); pass their kernel-dtype shadows (qb=..., gkb=...) as "
                    "fused_list_attention does"
                )
        (qb, kb, vb, nbr_disp, nbr_dist, nbr_col, gqb, gkb, pos, amask, sid, prm, head_mask, tile_rowptr, tile_cols,
         o32, lse) = ctx.saved_tensors  # fmt: skip
        scale, list_cutoff, dv_cubic_scale, row0 = ctx.scalars
        want_geom = int(bool(need[3] or need[8]))
        want_params = int(bool(need[11]))
        # ``glse`` is ignored (no lse cotangent in the contract; the model has no lse readout). First order
        # (grad mode off): the function's forward is the call and no graph is recorded -- the gradients are the
        # bundle's outputs, as before the double backward existed.
        # o32 / lse go in DETACHED: recompute material only (the dbl_bwd differentiates through the forward itself), and
        # an edge back to this node would make autograd re-run this backward with zero cotangents in a double backward
        dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos = _ListFusedAttentionR7Bwd.apply(
            qb, kb, vb, nbr_disp, nbr_dist, nbr_col, gqb, gkb, pos, amask, sid, prm, head_mask, tile_rowptr, tile_cols,
            o32.detach(), lse.detach(), go, gD, scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params,
            torch.is_grad_enabled(),
        )  # fmt: skip
        gparams = (
            torch.nn.functional.pad(dparams.sum(dim=0), (0, 1)) if want_params else None
        )  # (2, 4): m is constant
        return (
            dq if need[0] else None,
            dk if need[1] else None,
            dv if need[2] else None,
            d_nbr_disp
            if need[3]
            else None,  # the distance dependence is folded in: nbr_dist gets no gradient
            None,  # nbr_dist
            None,  # nbr_col
            dgq if need[6] else None,
            dgk if need[7] else None,
            dpos
            if need[8]
            else None,  # dense group's plain distances (column partial under graph parallelism)
            None,  # amask
            None,  # sid
            gparams,
            None,  # head_mask
            None,  # scale
            None,  # list_cutoff
            None,  # dv_cubic_scale
            None,  # tile_rowptr
            None,  # tile_cols
            None,  # row0
            None,  # qb .. gkb: the shadows carry no first-order gradient (q .. gk get it, as before)
            None,
            None,
            None,
            None,
        )


def _dbl_impl(dev: torch.device, hl: int | None = None) -> str:
    """``kernel`` or ``reference`` for one bf16 double-backward call: the registered kernel decides (nothing registered: the reference)."""
    reg = _DOUBLE_BACKWARD["bf16"]
    return "reference" if reg is None else reg.impl(dev, hl)


def _cotangent(g: Tensor | None, shape: tuple, dev: torch.device) -> Tensor:
    """A second cotangent in the dbl_bwd layout: fp32 contiguous, zeros for an unused first-order output."""
    return torch.zeros(shape, dtype=_BF16_LINE_F32, device=dev) if g is None else _bf16_line_f32(g)


def _dbl_bwd_reference(
    args: tuple,
    dd: tuple,
    row0: int,
    out_dtype: torch.dtype | None = None,
    round_bf16: bool | None = None,
) -> tuple:
    """The same ten outputs from the torch reference (``list_attention_reference``): per pack, the gradient of ``<dd,
    vjp(x; go, dD)>`` by double autograd -- the Hessian-vector product the kernel computes, in the reference's math
    (fp64 for fp64 operands, else fp32). Any device, any rows; slow (the A/B anchor and the non-kernel fallback).
    The HVP carries the soft gate clamp's second derivative (exact autograd through tanh). ``out_dtype`` (default ``_BF16_LINE_F32``) is the outputs'
    dtype; ``round_bf16`` overrides the reference's bf16 operand rounding for the call (``False`` on the six_term line:
    fp32 operands)."""
    from nvalchemi_models.models.chi._layers.attention.list_attention import (
        rect_list_attention_reference,
    )

    (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, prm, head_mask, scale, list_cutoff, dv_cubic_scale,
     _want_geom, _want_params, tile_rowptr, tile_cols, _o32, _lse, go, dD) = args  # fmt: skip
    dd_q, dd_k, dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos = dd
    P = int(q.shape[0])
    dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    names = ("q", "k", "v", "gq", "gk", "nd", "pos", "par", "go", "dD")  # the leaves' order below
    out: dict[str, list] = {n: [] for n in names}
    for b in range(P):
        s = slice(b, b + 1)
        with torch.enable_grad():
            leaves = [
                t[s].detach().to(dt).requires_grad_(True) for t in (q, k, v, gq, gk, nbr_disp, pos)
            ]
            par = prm.detach().to(dt).requires_grad_(True)
            go_l = go[s].detach().to(dt).requires_grad_(True)
            dD_l = dD[s].detach().to(dt).requires_grad_(True)
            ql, kl, vl, gql, gkl, ndl, posl = leaves
            o, D, _ = rect_list_attention_reference(
                ql, kl, vl, ndl, nbr_dist[s], nbr_col[s], gql, gkl, posl, amask[s], sid[s], par, head_mask[s], scale,
                list_cutoff, dv_cubic_scale, tile_rowptr[s], tile_cols[s], row0, delta=_process_delta(), round_bf16=round_bf16,
                default_round=True,
            )  # fmt: skip
            l1 = (o * go_l).sum() + (D * dD_l).sum()
            wrt = [ql, kl, vl, gql, gkl, ndl, posl, par]
            firsts = torch.autograd.grad(l1, wrt, create_graph=True, allow_unused=True)
            cots = (dd_q[s], dd_k[s], dd_v[s], dd_gq[s], dd_gk[s], dd_nbr_disp[s], dd_pos[s], None)
            l2 = l1.new_zeros(())
            for f, c in zip(firsts, cots, strict=True):
                if f is None:
                    continue
                l2 = l2 + (
                    (f[:, :3] * dd_params[b].to(dt)).sum() if c is None else (f * c.to(dt)).sum()
                )
            g = (
                torch.autograd.grad(l2, [*wrt, go_l, dD_l], allow_unused=True)
                if l2.requires_grad
                else [None] * 10
            )
        for n, gi, t in zip(
            names, g, (ql, kl, vl, gql, gkl, ndl, posl, par, go_l, dD_l), strict=True
        ):
            gi = torch.zeros_like(t) if gi is None else gi.detach()
            out[n].append(gi[:, :3].unsqueeze(0) if n == "par" else gi)
    order = ("q", "k", "v", "gq", "gk", "par", "nd", "pos", "go", "dD")  # the bundle's g2_* order
    odt = _BF16_LINE_F32 if out_dtype is None else out_dtype
    return tuple(torch.cat(out[n]).to(odt).contiguous() for n in order)


# The cotangent copies a backward function's forward launched with, handed to its ``setup_context`` (called right after
# it, in the same ``apply``) so the double backward reads the SAME buffers as before the setup_context form (no second
# cast). Eager autograd only: under tracing / a functorch transform ``setup_context`` rebuilds them (Inductor merges the
# duplicate cast).
_COTANGENT_STASH: list = []


def _stash_cotangents(go: Tensor | None, gD: Tensor | None, copies: tuple) -> None:
    _COTANGENT_STASH.clear()
    if not (
        tracing(*(t for t in (go, gD) if t is not None))
        or torch._C._are_functorch_transforms_active()
    ):
        _COTANGENT_STASH.append((go, gD, copies))


def _take_cotangents(go: Tensor | None, gD: Tensor | None) -> tuple | None:
    if not _COTANGENT_STASH:
        return None
    sgo, sgD, copies = _COTANGENT_STASH.pop()
    return copies if (sgo is go and sgD is gD) else None


def _bf16_line_cotangents(
    q: Tensor, gq: Tensor, go: Tensor | None, gD: Tensor | None
) -> tuple[Tensor, Tensor]:
    """The first cotangents in the bf16 backward's layout: ``go`` rounded to bf16 (``_BF16_LINE_ACT``), ``gD`` fp32 contiguous,
    zeros for an unused output."""
    P, H, NR, DH = q.shape
    HL, dev = gq.shape[2], q.device
    go_b = (
        torch.zeros((P, NR, H, DH), dtype=_BF16_LINE_ACT, device=dev)
        if go is None
        else _bf16_line_operand(go, "go")
    )
    gD_f = (
        torch.zeros((P, NR, HL, LIST_ATTN_CHANNELS), dtype=_BF16_LINE_F32, device=dev)
        if gD is None
        else _bf16_line_f32(gD)
    )
    return go_b, gD_f


class _ListFusedAttentionR7Bwd(torch.autograd.Function):
    """The path's BACKWARD as an autograd function. Forward = the ``LIST_ATTN_BWD_BUNDLE``
    call exactly as the first-order backward always made it: ``(dq, dk, dv, dgq, dgk, dparams (P, 2, 3) per pack,
    d_nbr_disp, dpos)``. Backward = the double backward (the registered kernel, else the torch reference): given the second
    cotangents of those eight outputs, the gradients w.r.t. ``q / k / v / gq / gk / nbr_disp / pos / params`` and the first
    cotangents ``go / gD``.

    Both bundles follow the bwd_full contract (same 20 inputs, ``o32 / lse / go / dD``; ``tile_cols`` at the
    forward's ``TR * T`` width, which the call reads at its own width and the dbl_bwd does not read). The
    dbl_bwd is SQUARE (no ``row0``: rows == columns) -- the single-GPU training call; a rectangular call (graph
    parallelism) goes to the reference under ``auto`` and raises under ``kernel``. ``go`` is taken in the caller's dtype
    (fp32 cotangent of ``o32``) and rounded to bf16 here, so its second-order gradient comes back fp32; the second
    cotangents of ``d_nbr_disp`` / ``dpos`` are zeroed where the first-order outputs are identically zero (padding / self
    slots, padding atoms: the bundle's tested input class), which changes nothing mathematically. The second-order
    gradients of the bf16 operands ``q / k / v / gq / gk`` are rounded to bf16 where autograd hands them to those
    operands (the oracle's semantics: its leaves are bf16 too); every other output stays fp32."""

    @staticmethod
    def forward(
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, tile_rowptr, tile_cols,
        o32, lse, go, gD, scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params, keep=True,
    ):  # fmt: skip
        go_b, gD_f = _bf16_line_cotangents(q, gq, go, gD)
        _stash_cotangents(go, gD, (go_b, gD_f))
        return _BWD(
            q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
            dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go_b, gD_f, "bf16", "r8",
        )  # fmt: skip

    @staticmethod
    def setup_context(ctx, inputs, output):
        # what the double backward reads. ``keep`` (``_ListFusedAttentionR7.backward``: the grad mode of the backward
        # call) False = a first-order backward, which records no graph: nothing is saved and the cotangent copies are
        # not rebuilt
        (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, tile_rowptr, tile_cols, o32,
         lse, go, gD, scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params, *rest) = inputs  # fmt: skip
        ctx.scalars = (scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params)
        copies = _take_cotangents(
            go, gD
        )  # always taken: a first-order call must not leave its copies stashed
        if rest and not rest[0]:
            return
        go_b, gD_f = copies or _bf16_line_cotangents(q, gq, go, gD)
        ctx.save_for_backward(
            q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, tile_rowptr, tile_cols,
            o32, lse, go_b, gD_f,
        )  # fmt: skip

    @staticmethod
    def backward(ctx, gdq, gdk, gdv, gdgq, gdgk, gdparams, gd_nbr_disp, gdpos):  # type: ignore[override]
        (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, prm, head_mask, tile_rowptr, tile_cols, o32, lse,
         go_b, gD_f) = ctx.saved_tensors  # fmt: skip
        scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params = ctx.scalars
        need = ctx.needs_input_grad
        P, H, NR, DH = q.shape
        N, HL, C, dev = k.shape[2], gq.shape[2], nbr_dist.shape[2], q.device
        # d_nbr_disp is identically 0 on padding slots and on the self image, dpos on padding atoms: their second
        # cotangents cannot contribute, and zeroing them keeps the bundle inside its tested inputs (the generator's)
        live = (nbr_dist > 0) & (nbr_dist < list_far(list_cutoff))
        dd_nd = _cotangent(gd_nbr_disp, (P, NR, C, 3), dev)
        dd_nd = torch.where(
            live.unsqueeze(-1), dd_nd, torch.zeros((), dtype=dd_nd.dtype, device=dev)
        )
        dd_pos = _cotangent(gdpos, (P, N, 3), dev) * (amask > 0).unsqueeze(-1).to(_BF16_LINE_F32)
        dd = (
            _cotangent(gdq, (P, H, NR, DH), dev),
            _cotangent(gdk, (P, H, N, DH), dev),
            _cotangent(gdv, (P, H, N, DH), dev),
            _cotangent(gdgq, (P, NR, HL, LIST_ATTN_BASIS), dev),
            _cotangent(gdgk, (P, N, HL, LIST_ATTN_BASIS), dev),
            _cotangent(gdparams, (P, 2, 3), dev),
            dd_nd.contiguous(),
            dd_pos.contiguous(),
        )
        args = (
            q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, prm, head_mask, scale, list_cutoff,
            dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, o32, lse, go_b, gD_f,
        )  # fmt: skip
        g2 = _second_order(args, dd, row0, "bf16", _dbl_impl(q.device, int(gq.shape[2])))
        g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params, g2_nd, g2_pos, g2_go, g2_dD = g2
        gparams = (
            torch.nn.functional.pad(g2_params.sum(dim=0), (0, 1)) if need[11] else None
        )  # (2, 4): m constant
        return (
            g2_q if need[0] else None,
            g2_k if need[1] else None,
            g2_v if need[2] else None,
            g2_nd if need[3] else None,
            None,  # nbr_dist
            None,  # nbr_col
            g2_gq if need[6] else None,
            g2_gk if need[7] else None,
            g2_pos if need[8] else None,
            None,  # amask
            None,  # sid
            gparams,
            None,  # head_mask
            None,  # tile_rowptr
            None,  # tile_cols
            None,  # o32: recompute material (the dbl_bwd differentiates through the forward itself)
            None,  # lse
            g2_go if need[17] else None,
            g2_dD if need[18] else None,
            None,  # scale
            None,  # list_cutoff
            None,  # dv_cubic_scale
            None,  # row0
            None,  # want_geom
            None,  # want_params
            None,  # keep
        )


class _ListFusedAttentionR9(torch.autograd.Function):
    """The rectangular path on the six_term line's REACH kernels (the class name is historic: it was the pair's): same
    arguments and outputs as :class:`_ListFusedAttentionR7` (``(o32, D, lse)`` with ``NR`` rows), but fp32 operands into the forward
    (``list_attn_fwd_six_term_reach``: + the never-read ``gen_code``) and an fp32 cotangent / fp32 ``dq / dk / dv`` out of the
    backward (``list_attn_bwd_six_term_reach``, the bwd_full signature; geometry gradients as on the bf16 path).

    The backward is the autograd function :class:`_ListFusedAttentionR9Bwd`, so it is differentiable once more (the force
    loss of gradient-force training on the six_term line); a first-order backward runs exactly
    the backward call. SHADOW operands ``qb / kb / vb / gqb / gkb`` as on the function: the fp32 copies of
    ``q ... gk`` made by the caller under autograd (no-ops for fp32 operands in the kernels' layout), so a double backward
    reaches ``q ... gk`` through the caller's casts; without them a copy made here raises under a double backward."""

    @staticmethod
    def forward(
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, tile_rowptr, tile_cols, row0, qb=None, kb=None, vb=None, gqb=None, gkb=None,
        route="reach",
    ):  # fmt: skip
        (qf, kf, vf, gqf, gkf), _ = _operands(
            (q, k, v, gq, gk), (qb, kb, vb, gqb, gkb), _six_term_operand
        )
        tile_cols = _tile_cols_rect(
            tile_cols, q.shape[2], k.shape[2]
        )  # a valid width (>= the count)
        return _FWD(
            qf, kf, vf, nbr_disp, nbr_dist, nbr_col, gqf, gkf, pos, amask, sid, _six_term_f32(params), head_mask,
            float(scale), float(list_cutoff), float(dv_cubic_scale), tile_rowptr.to(torch.int32).contiguous(),
            tile_cols.to(torch.int32).contiguous(), int(row0),
            LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE,
        )  # fmt: skip

    @staticmethod
    def setup_context(ctx, inputs, output):
        # as on the function: the operand copies rebuilt (no-ops for the shadows and in-layout operands)
        (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
         dv_cubic_scale, tile_rowptr, tile_cols, row0, *rest) = inputs  # fmt: skip
        (qf, kf, vf, gqf, gkf), copied = _operands(
            (q, k, v, gq, gk), _pad_shadows(rest), _six_term_operand
        )
        ctx.copied_ops = copied
        ctx.route = (
            rest[5] if len(rest) > 5 else "reach"
        )  # a plain attribute (always "reach" on the six_term line; kept for the opaque-kernel / saved-context signatures)
        tile_cols = _tile_cols_rect(tile_cols, q.shape[2], k.shape[2])
        o32, _D, lse = output
        ctx.scalars = (float(scale), float(list_cutoff), float(dv_cubic_scale), int(row0))
        ctx.save_for_backward(
            qf, kf, vf, nbr_disp, nbr_dist, nbr_col, gqf, gkf, pos, amask, sid, _six_term_f32(params), head_mask,
            _i32c(tile_rowptr), _i32c(tile_cols), o32, lse,
        )  # fmt: skip

    @staticmethod
    def backward(ctx, go, gD, glse):  # type: ignore[override]
        # ``ctx`` may be the mega path's ``_SavedCtx`` (``saved_tensors`` / ``scalars`` / ``needs_input_grad`` only)
        need = ctx.needs_input_grad
        route = getattr(ctx, "route", "reach")  # the mega path's _SavedCtx carries no route
        if (
            torch.is_grad_enabled()
        ):  # create_graph: the caller will differentiate these gradients again
            if route == "reach":
                _check_dbl_width("six_term", ctx.saved_tensors[4])  # nbr_dist
            names, idx = ("q", "k", "v", "gq", "gk"), (0, 1, 2, 6, 7)
            lost = [
                n
                for n, c, i in zip(names, getattr(ctx, "copied_ops", ()), idx, strict=False)
                if c and need[i]
            ]
            if lost:
                raise NotImplementedError(
                    f"list_attn six_term double backward: {lost} reached the kernel as copies made inside the autograd "
                    "function (no autograd history); pass their fp32 shadows (qb=..., gkb=...) as "
                    "fused_list_attention does"
                )
        (qf, kf, vf, nbr_disp, nbr_dist, nbr_col, gqf, gkf, pos, amask, sid, prm, head_mask, tile_rowptr, tile_cols,
         o32, lse) = ctx.saved_tensors  # fmt: skip
        scale, list_cutoff, dv_cubic_scale, row0 = ctx.scalars
        want_geom = int(bool(need[3] or need[8]))
        want_params = int(bool(need[11]))
        # ``glse`` is ignored (no lse cotangent in the contract). o32 / lse go in DETACHED: recompute material only (the
        # dbl_bwd differentiates through the forward itself); an edge back to this node would re-run this backward
        dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos = _ListFusedAttentionR9Bwd.apply(
            qf, kf, vf, nbr_disp, nbr_dist, nbr_col, gqf, gkf, pos, amask, sid, prm, head_mask, tile_rowptr, tile_cols,
            o32.detach(), lse.detach(), go, gD, scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params,
            torch.is_grad_enabled(), route,
        )  # fmt: skip
        gparams = torch.nn.functional.pad(dparams.sum(dim=0), (0, 1)) if want_params else None
        return (
            dq if need[0] else None, dk if need[1] else None, dv if need[2] else None,
            d_nbr_disp if need[3] else None, None, None, dgq if need[6] else None, dgk if need[7] else None,
            dpos if need[8] else None, None, None, gparams, None, None, None, None, None, None, None,
            None, None, None, None, None,  # qb .. gkb: the shadows carry no first-order gradient (q .. gk get it)
            None,  # route
        )  # fmt: skip


def _dbl6_impl(dev: torch.device, hl: int | None = None) -> str:
    """``kernel`` or ``reference`` for one six_term double-backward call: the registered kernel decides (nothing registered: the reference)."""
    reg = _DOUBLE_BACKWARD["six_term"]
    return "reference" if reg is None else reg.impl(dev, hl)


def _cotangent6(g: Tensor | None, shape: tuple, dev: torch.device) -> Tensor:
    """A second cotangent in the six_term dbl_bwd layout: ``_SIX_TERM_F32`` contiguous, zeros for an unused first-order output."""
    return torch.zeros(shape, dtype=_SIX_TERM_F32, device=dev) if g is None else _six_term_f32(g)


def _six_term_cotangents(
    q: Tensor, gq: Tensor, go: Tensor | None, gD: Tensor | None
) -> tuple[Tensor, Tensor]:
    """The first cotangents in the six_term backward's layout (fp32, ``_SIX_TERM_F32``), zeros for an unused output. ``go`` keeps its own
    strides: the reach backward reads any pack-vs-atom order (the backward needed ``go`` in ``q``'s order)."""
    P, H, NR, DH = q.shape
    HL, dev = gq.shape[2], q.device
    go_f = (
        torch.zeros((P, NR, H, DH), dtype=_SIX_TERM_F32, device=dev)
        if go is None
        else _six_term_operand(go, "go")
    )
    gD_f = (
        torch.zeros((P, NR, HL, LIST_ATTN_CHANNELS), dtype=_SIX_TERM_F32, device=dev)
        if gD is None
        else _six_term_f32(gD)
    )
    return go_f, gD_f


class _ListFusedAttentionR9Bwd(torch.autograd.Function):
    """The six_term line's BACKWARD as an autograd function. Forward = the ``list_attn_bwd_six_term_reach`` call exactly
    as the first-order backward always made it (raw sample ids; zero-filled outputs):
    ``(dq, dk, dv, dgq, dgk, dparams (P, 2, 3) per pack, d_nbr_disp, dpos)``, all fp32. Backward = the
    double backward (the registered kernel, else the torch reference's HVP in
    fp32 operands): given the second cotangents of those eight outputs, the gradients w.r.t. ``q / k / v / gq /
    gk / nbr_disp / pos / params`` and the first cotangents ``go / gD``.

    Unlike the bf16 line's square-only dbl_bwd, the call is the RECTANGULAR one of the contract: rows ``[row0,
    row0 + NR)`` of ``N`` columns, ``row0`` passed through, column outputs are partials over the call's rows (graph-parallel
    ranks reduce them as they reduce ``dk / dv / dgk / dpos``), no ``N`` cap, and the RAW sample ids (the bundle handles
    any order and empty packs; the relabel is the first-order bundle's workaround only). The second cotangents of
    ``d_nbr_disp`` / ``dpos`` are zeroed where the first-order outputs are identically zero (dead / self slots, padding
    atoms), as on the bf16 line: the bundle's tested input class, no change mathematically."""

    @staticmethod
    def forward(
        q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, tile_rowptr, tile_cols,
        o32, lse, go, gD, scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params, keep=True, route="reach",
    ):  # fmt: skip
        # the reach backward takes raw sample ids (any order, empty packs); it reads the forward only through o32 / lse
        go_f, gD_f = _six_term_cotangents(q, gq, go, gD)
        _stash_cotangents(go, gD, (go_f, gD_f))
        return _BWD(
            q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
            dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go_f, gD_f, "six_term", route,
        )  # fmt: skip

    @staticmethod
    def setup_context(ctx, inputs, output):
        # what the double backward reads (``keep`` as on the function). The RAW ``sid``: the dbl bundle takes any
        # id order
        (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, tile_rowptr, tile_cols, o32,
         lse, go, gD, scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params, *rest) = inputs  # fmt: skip
        ctx.scalars = (scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params)
        ctx.route = rest[1] if len(rest) > 1 else "reach"  # "reach" = the six_term line's pair;
        copies = _take_cotangents(
            go, gD
        )  # always taken: a first-order call must not leave its copies stashed
        if rest and not rest[0]:
            return
        go_f, gD_f = copies or _six_term_cotangents(q, gq, go, gD)
        ctx.save_for_backward(
            q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, tile_rowptr, tile_cols,
            o32, lse, go_f, gD_f,
        )  # fmt: skip

    @staticmethod
    def backward(ctx, gdq, gdk, gdv, gdgq, gdgk, gdparams, gd_nbr_disp, gdpos):  # type: ignore[override]
        (q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, prm, head_mask, tile_rowptr, tile_cols, o32, lse,
         go_f, gD_f) = ctx.saved_tensors  # fmt: skip
        _check_dbl_width("six_term", nbr_dist)
        scale, list_cutoff, dv_cubic_scale, row0, want_geom, want_params = ctx.scalars
        need = ctx.needs_input_grad
        P, H, NR, DH = q.shape
        N, HL, C, dev = k.shape[2], gq.shape[2], nbr_dist.shape[2], q.device
        live = (nbr_dist > 0) & (nbr_dist < list_far(list_cutoff))
        dd_nd = _cotangent6(gd_nbr_disp, (P, NR, C, 3), dev)
        dd_nd = torch.where(
            live.unsqueeze(-1), dd_nd, torch.zeros((), dtype=dd_nd.dtype, device=dev)
        )
        dd_pos = _cotangent6(gdpos, (P, N, 3), dev) * (amask > 0).unsqueeze(-1).to(_SIX_TERM_F32)
        dd = (
            _cotangent6(gdq, (P, H, NR, DH), dev),
            _cotangent6(gdk, (P, H, N, DH), dev),
            _cotangent6(gdv, (P, H, N, DH), dev),
            _cotangent6(gdgq, (P, NR, HL, LIST_ATTN_BASIS), dev),
            _cotangent6(gdgk, (P, N, HL, LIST_ATTN_BASIS), dev),
            _cotangent6(gdparams, (P, 2, 3), dev),
            dd_nd.contiguous(),
            dd_pos.contiguous(),
        )
        args = (
            q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, prm, head_mask, scale, list_cutoff,
            dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, o32, lse, go_f, gD_f,
        )  # fmt: skip
        g2 = _second_order(args, dd, row0, "six_term", _dbl6_impl(dev, int(gq.shape[2])))
        g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params, g2_nd, g2_pos, g2_go, g2_dD = g2
        gparams = (
            torch.nn.functional.pad(g2_params.sum(dim=0), (0, 1)) if need[11] else None
        )  # (2, 4): m constant
        return (
            g2_q if need[0] else None,
            g2_k if need[1] else None,
            g2_v if need[2] else None,
            g2_nd if need[3] else None,
            None,  # nbr_dist
            None,  # nbr_col
            g2_gq if need[6] else None,
            g2_gk if need[7] else None,
            g2_pos if need[8] else None,
            None,  # amask
            None,  # sid
            gparams,
            None,  # head_mask
            None,  # tile_rowptr
            None,  # tile_cols
            None,  # o32: recompute material (the dbl_bwd differentiates through the forward itself)
            None,  # lse
            g2_go if need[17] else None,
            g2_dD if need[18] else None,
            None,  # scale
            None,  # list_cutoff
            None,  # dv_cubic_scale
            None,  # row0
            None,  # want_geom
            None,  # want_params
            None,  # keep
            None,  # route
        )


def _process_delta() -> float:
    """The process taper width the kernels run under (``cutoff_mode.attn_cutoff_delta``; the optimized load binds the model's)."""
    from nvalchemi_models.models.chi._layers.attention.cutoff import attn_cutoff_delta

    return float(attn_cutoff_delta())


class UnsupportedKnob(ValueError):
    """A per-call knob value the kernel route does not implement (a ``delta`` that differs from the process value the kernels
    run under): raised, never silently ignored."""


def _check_call_knobs(delta: float | None) -> None:
    """The kernels take the process taper width: a call that names another value is refused."""
    from nvalchemi_models.models.chi._layers.attention.cutoff import attn_cutoff_delta

    if delta is not None and float(delta) != float(attn_cutoff_delta()):
        raise UnsupportedKnob(
            f"list_attn kernels run the process attn_cutoff_delta={float(attn_cutoff_delta())!r}, the call asks for {float(delta)!r}; "
            "use kernel_impl=reference for a per-model taper width"
        )


def fused_list_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    nbr_disp: Tensor,
    nbr_dist: Tensor,
    nbr_col: Tensor,
    gq: Tensor,
    gk: Tensor,
    lattice: LatticeGeom,
    params: Tensor,
    head_mask: Tensor | None,
    scale: float,
    *,
    list_cutoff: float,
    dv_cubic_scale: float,
    tile_csr: tuple[Tensor, Tensor],
    row0: int = 0,
    list_own_row0: int | None = None,
    delta: float | None = None,
    kernel_precision: str | None = None,
    list_capacity: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """``(o (P,NR,H,128), D (P,NR,HL,24), lse (P,H,NR))`` -- all fp32 -- of one v3 list layer (H = 2 HL heads, HL list + HL dense; 24 / 12 for H = 24).

    The RECTANGULAR contract: ``q / gq / nbr_* / head_mask`` carry only the rows ``[row0, row0 + NR)`` and ``tile_csr``
    is the rows' (``tile_csr.rect_tile_csr``); ``k / v / gk`` and the lattice are every column's; the outputs have
    ``NR`` rows. ``row0 = 0`` with ``NR = N`` is the square call. The bf16 line runs by
    default, the six_term line under :func:`kernel_precision` == ``six_term``, the torch reference under :func:`list_attn_reference`.

    Args:
        q, k, v: ``(P, H, NR|N, 128)`` any float dtype / layout after QK-norm (the kernels' operand copies are made
            here; the gradients come back in the caller's dtype).
        nbr_disp, nbr_dist, nbr_col: the rows' compacted image list at the caller's width (live slots first). A call with a
            backward and the reference route take it padded to the kernel capacity here (the per-step padded copies from
            ``list_attention.compute_list_features`` avoid repeating the pad); a forward-only call takes it at its own
            capacity (the width rounded up to 32, <= 8192).
        gq, gk: ``(P, NR, HL, 64)`` / ``(P, N, HL, 64)`` the radial-gate projections ``rad_q(x) / rad_k(x)`` of the
            normalised layer input (autograd reaches both).
        lattice: the per-atom geometry of every column (``pos / amask / sid``); fp32.
        params: ``(2, 4)`` ``[cutoff, alpha, beta, m]`` of the list group (row 0) and the dense group (row 1);
            autograd reaches the first three columns of both rows.
        head_mask: ``(P, NR, H)`` 0/1 per-atom head mask (dense heads off on periodic datasets), or None.
        scale: the softmax scale (``head_dim ** -0.5``).
        list_cutoff: the list group's radius (the gate shells); dv_cubic_scale: the dir-value cubic scale.
        tile_csr: ``(tile_rowptr, tile_cols)`` of the dense group (``tile_csr.build_tile_csr`` over the GLOBAL
            dense-live atoms, once per step; the rows' tiles under graph parallelism).
        row0: the first row (a multiple of 128).
        delta: the calling model's smooth-cutoff taper width (None = the process value). The torch reference honours any
            value; the kernels run the process value (a runtime scalar they read at launch), so a different value RAISES
            :class:`UnsupportedKnob` rather than running under the wrong one.
        kernel_precision, list_capacity: the calling model's precision line (``bf16`` | ``six_term``) and list capacity C (None = the process
            value, ``set_kernel_precision`` / ``set_list_capacity``). The precision picks the forward / backward / double-backward bundles of this
            call (each autograd function carries it into its backward), so two models of different lines can share a process.
        list_own_row0: the dead-slot column of the 1024-slot pad: the row's OWN local column ``list_own_row0 + r``
            under the halo exchange (``list_capacity.pad_kernel_list``), else 0.
    """
    P, H, N, DH = q.shape  # N = the rows of this call (NR)
    precision = _PRECISION if kernel_precision is None else check_kernel_precision(kernel_precision)
    capacity = _LIST_CAPACITY if list_capacity is None else check_kernel_capacity(list_capacity)
    if DH != LIST_ATTN_HEAD_DIM:
        raise ValueError(
            f"list_attn kernels take (P, H, N, {LIST_ATTN_HEAD_DIM}) heads, got {tuple(q.shape)}"
        )
    HL_ = int(gq.shape[-2])
    if (why := list_head_geometry_reason(int(H), HL_)) is not None:
        raise ValueError(f"list_attn kernels: {why}")
    if gq.shape[-2:] != (HL_, LIST_ATTN_BASIS) or gk.shape[-2:] != gq.shape[-2:]:
        raise ValueError(
            f"list_attn kernels take gq / gk (P, N, {H // 2}, 64), got {tuple(gq.shape)} / {tuple(gk.shape)}"
        )
    if params.shape != (2, 4):
        raise ValueError(
            f"params must be (2, 4) [cutoff, alpha, beta, m] x (list, dense), got {tuple(params.shape)}"
        )
    if tile_csr is None or list_cutoff is None or dv_cubic_scale is None:
        raise ValueError(
            "list_attn needs tile_csr, list_cutoff and dv_cubic_scale (ChiBackbone.forward builds them)"
        )
    # fp32 geometry (the fp64 plumbing tests switch ``_BF16_LINE_F32``); an fp64 model on the torch reference (the fp64
    # precision anchor) keeps the list geometry and positions in fp64: the fp32 casts are the kernels' operand layout,
    # not the model's arithmetic
    reference = _reference_route(precision)
    if lattice.pos.dtype != _BF16_LINE_F32 and not reference:
        raise TypeError(f"list_attn kernels need an fp32 lattice geometry, got {lattice.pos.dtype}")
    fp64_ref = reference and q.dtype == torch.float64
    ldt = torch.float64 if fp64_ref else _BF16_LINE_F32
    r0 = int(row0)
    n_cols = int(lattice.amask.shape[1])
    col_limit = (
        None
        if reference
        else list_cols_limit(
            precision, _will_backward(q, k, v, nbr_disp, gq, gk, params, lattice.pos)
        )
    )
    if col_limit is not None:
        check_list_columns(n_cols, limit=col_limit)
    if r0 % 128 or r0 + N > n_cols or k.shape[2] != n_cols:
        raise ValueError(
            f"list_attn: rows [{r0}, {r0 + N}) must be a 128-aligned slice of the {n_cols} columns (k has {k.shape[2]})"
        )
    six_term = precision == "six_term"
    c_in = int(nbr_dist.shape[-1])
    if (
        not reference
        and not six_term
        and _will_backward(q, k, v, nbr_disp, gq, gk, params, lattice.pos)
    ):
        check_list_bwd_limits(
            n_cols, c_in
        )  # PLAN-time refusal: the backward's validated column count (``LIST_ATTN_BWD_REACH_MAX_COLS``)
    if not reference and capacity < LIST_ATTN_SLOTS:
        # a narrower C has no fallback route (either precision line): the reach pair would take the list at its own width,
        # which is exactly the silent change of layout the capacity parameter rules out; the overflow check RAISES
        if c_in > capacity:
            raise ListCapacityOverflow(
                f"list_attn: the image list is {c_in} slots wide, wider than the configured kernel capacity C = {capacity} "
                f"(model.list_attn_capacity); build the list at <= {capacity} slots (model.list_slots) or raise C"
            )
    if not six_term:
        # the bf16 line: ONE forward (``list_attn_fwd_bf16``) for every shape, slots any multiple of 32 up to 8192. A call with a
        # backward (training) hands the forward the SAME list the backward takes (the C-wide layout of ``model.list_attn_capacity``;
        # past the backward's 1024 slots, the width the reach backward takes); a forward-only call (inference, canonical execution) the list
        # at its own capacity (the width rounded up to 32), so a 1024-slot pad never costs a forward that does not need it
        if reference or (
            _will_backward(q, k, v, nbr_disp, gq, gk, params, lattice.pos)
            and c_in <= LIST_ATTN_SLOTS
        ):
            disp, dist, col = _list_1024(nbr_disp, nbr_dist, nbr_col, list_own_row0, ldt, capacity)
        else:
            disp, dist, col = pad_list_to_capacity(
                nbr_disp, nbr_dist, nbr_col, reach_slots_for_width(c_in), dtype=ldt
            )
    else:
        # the six_term line's ONLY pair is the REACH pair (``list_attn_fwd_six_term_reach`` + ``list_attn_bwd_six_term_reach``): slots any
        # multiple of 32 up to 8192, dead slots skipped, so the capacity C does not cost (C 768 vs 1024: 2.02 vs 2.06 ms bwd, B300).
        # A call with a backward (training: the double backward needs the C-wide layout of ``model.list_attn_capacity``) takes the
        # list at that capacity; a forward-only call (inference, 1M-row graph-parallel cells) at its own width: a 1024-slot pad at 1M
        # rows is 20 GB of list while the live width is ~100-250.
        if _will_backward(q, k, v, nbr_disp, gq, gk, params, lattice.pos) and c_in <= capacity:
            disp, dist, col = _list_1024(nbr_disp, nbr_dist, nbr_col, list_own_row0, ldt, capacity)
        else:
            disp, dist, col = pad_list_to_capacity(
                nbr_disp, nbr_dist, nbr_col, reach_slots_for_width(c_in), dtype=ldt
            )
    pos, _cell, _inv, _pbc, amask, sid, _hm_full = list_attention_inputs(lattice, None, H)
    am_rows = amask[:, r0 : r0 + N].to(torch.float32).unsqueeze(-1)
    hm = (
        am_rows.expand(P, N, H) if head_mask is None else _f32_contig(head_mask) * am_rows
    ).contiguous()
    if reference:
        from nvalchemi_models.models.chi._layers.attention.list_attention import (
            rect_list_attention_reference,
        )

        if not torch.compiler.is_compiling():
            DISPATCH["reference"] += 1
        if fp64_ref:
            pos = lattice.pos.to(torch.float64).contiguous()
        # the high-precision (six_term) line's reference takes fp32 operands (the x6 class of activation x activation products);
        # the bf16 line's rounds them to bf16 like its kernels
        # high_precision: fp32 operands (strong); bf16 line: the class default (True) unless forced
        rnd = False if six_term else None
        return rect_list_attention_reference(
            q, k, v, disp, dist, col, gq, gk, pos, amask, sid, params, hm, scale, list_cutoff, dv_cubic_scale,
            tile_csr[0], tile_csr[1], r0, round_bf16=rnd, default_round=True,
            delta=_process_delta() if delta is None else delta,
        )  # fmt: skip
    _check_call_knobs(delta)
    shadows: tuple = ()
    if (
        not torch.compiler.is_compiling()
    ):  # host bookkeeping (a traced call is counted where the graph runs it: never)
        DISPATCH["six_term" if six_term else "bf16"] += 1
    if six_term:
        fn = _ListFusedAttentionR9
        # fp32 operands made HERE under autograd (no-ops for fp32 operands in the kernels' layout) and handed in as
        # SHADOWS, as on the bf16 line: a double backward (gradient-force training on the six_term line) reaches
        # q / k / v / gq / gk through these casts; the first-order gradients are still returned for q ... gk
        shadows = tuple(
            _six_term_operand(x, n)
            for x, n in ((q, "q"), (k, "k"), (v, "v"), (gq, "gq"), (gk, "gk"))
        )
        params = _six_term_f32(params)
        if pos.dtype != _SIX_TERM_F32:
            pos = lattice.pos.to(_SIX_TERM_F32).contiguous()
    else:
        fn = _ListFusedAttentionR7
        # the kernels' operands made HERE, under autograd (no-ops for operands already in the kernels' dtype and
        # layout) and handed in as SHADOWS: the function saves them, so a double backward (gradient-force training)
        # reaches q / k / v / gq / gk through these casts, while the first-order gradients are still returned for
        # q ... gk themselves (fp32 dgq / dgk, as before); params / pos are fp32 already (no-op casts)
        shadows = tuple(
            _bf16_line_operand(x, n)
            for x, n in ((q, "q"), (k, "k"), (v, "v"), (gq, "gq"), (gk, "gk"))
        )
        params = _bf16_line_f32(params)
        if pos.dtype != _BF16_LINE_F32:
            pos = lattice.pos.to(_BF16_LINE_F32).contiguous()
    if six_term:
        return fn.apply(
            q, k, v, disp, dist, col, gq, gk, pos, amask, sid, params, hm, scale, list_cutoff, dv_cubic_scale,
            tile_csr[0], tile_csr[1], r0, *shadows, "reach",
        )  # fmt: skip
    return fn.apply(
        q, k, v, disp, dist, col, gq, gk, pos, amask, sid, params, hm, scale, list_cutoff, dv_cubic_scale,
        tile_csr[0], tile_csr[1], r0, *shadows,
    )  # fmt: skip


# The compiled vjp split (``opaque``): Dynamo places these functions in the graph instead of inlining them, so their
# double backward is traced (inlined, it is silently dropped).
for _fn in (
    _ListFusedAttentionR7,
    _ListFusedAttentionR7Bwd,
    _ListFusedAttentionR9,
    _ListFusedAttentionR9Bwd,
):
    allow_in_graph(_fn)
del _fn
